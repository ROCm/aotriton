# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The forward's softmax hooks, on the S^T accumulators of a `flex_gemm` ab GEMM.

A lane holds one Q row and, per accumulator, 8 consecutive KV columns; the
row's other 8-column halves are on lane ^ 16 (the gfx120x WMMA's C layout). So
a row reduces serially over the lane's values, then once across `EXCHANGE`.
The hooks that place a score (`scores`: bias and mask; `dropout`) take each
value's KV column from `ctx.s_cols(qt, kv_start)[i]`: the accumulator's A row
from `flex_gemm.acc_coords` (S^T's rows are the KV columns) in the tile at
`kv_start`, in the type of the `kv_start` passed. Within a group of eight only
the last three bits vary, so the eight are contiguous and one v8 load (bias)
or one Philox span (dropout) covers them.

Per Q row sub-tile and KV tile the body calls, in this order: `scores` (scale,
bias, mask), `head` (running max and the correction), `tail` (P and the running
sum), `rescale` (O *= corr; `skip_unit_rescale` skips it when every lane's
corr is 1.0), `dropout`; then `packs` (P as the PV GEMM's B
operand). `reduce` is the slot for a cross-wave S reduction between the QK GEMM
and `scores` (head-dim shards): identity unless the body set `ctx.reduce_s`.
`epilogue` writes LSE and O / l.

Scaling comes first, so the running max lives in the base-2 scaled domain and
each exponent is a plain subtract (AOTriton's ROCm/aotriton#54 lesson). The max
starts at a finite floor, so a fully masked tile gives exp2(0) = 1 for the
correction and exact zeros for P. l sums P before dropout; 1/(1-p) joins 1/l at
the store.

Hooks with run-time ternaries are `@flyc.jit` (inlined while the kernel traces),
so a ternary stays an `scf.if`. They read the kernel's run-time values from
`ctx`.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from . import flex_gemm
from . import tensor_io
from . import utils

LOG2E = math.log2(math.e)
LN2 = 0.6931471824645996        # matches AOTriton's literal exactly
M_INIT = -3.40282e38            # the running max's finite floor
EXCHANGE = (16,)                # peer lane distances of a row


def reduce(ctx, s_accs):
    """The cross-wave S reduction slot: `ctx.reduce_s(accs)` per row sub-tile,
    if the body set one (head-dim shards sum partial S through LDS)."""
    fn = getattr(ctx, 'reduce_s', None)
    if fn is None:
        return s_accs
    return [fn(accs) for accs in s_accs]


def peer(x, lane_xor):
    """`x` of lane ^ `lane_xor`: another part of the row."""
    return gpu.shuffle_xor(fx.Float32(x), fx.Int32(lane_xor), fx.Int32(flex_gemm.WAVE))


@flyc.jit
def scores(ctx, s_accs, kv_start, masked, qt, bias=None):
    """Row sub-tile `qt`'s scores of the KV tile at `kv_start`, flattened: scaled
    to base 2, bias added (as bias * log2(e)), masked to -inf where `masked`.
    `bias` is the tile's `load_bias`, if the body read it already
    (`bias_pair_read`); else it is loaded here."""
    fm = ctx.fastmath
    s = []
    for o in range_constexpr(len(s_accs)):
        for r in range_constexpr(8):
            s.append(Vec(s_accs[o])[r])
    s = [fm.mul(v, ctx.c_scale) for v in s]
    if const_expr(ctx.traits.bias):
        if const_expr(bias is None):
            bias = load_bias(ctx, kv_start, qt, len(s_accs), masked)
        s = add_bias(ctx, s, bias, kv_start, masked, qt)
    if const_expr(masked):
        s = mask(ctx, s, kv_start, qt)
    return s


@flyc.jit
def load_bias(ctx, kv_start, qt, groups, clamp):
    """Row sub-tile `qt`'s bias over the KV tile at `kv_start`, raw: one v8 per
    accumulator group, `groups` of them (`bias_groups`; `clamp` in a tile
    that may reach past seqlen_k). Rows and columns are local to the sequence
    (`ctx.b_base` is its slot), the row clamped: a block's dead rows still run
    this load."""
    bq = ctx.q_rows[qt] if (ctx.q_row_i32s[qt] < ctx.seqlen_q) else fx.Index(0)
    b_row = ctx.b_base + bq * fx.Index(ctx.stride_b_seq_q)
    return bias_groups(ctx, b_row, kv_start, qt, groups, clamp)


@flyc.jit
def bias_pair_read(ctx, kv_start, qt, groups, carry):
    """Row sub-tile `qt`'s bias of the KV tile at `kv_start` read in tile pairs:
    an even tile (in BLOCK_N steps from column 0) reads its own groups and the
    next tile's, a whole 128-byte line of each row at BLOCK_N 32, and carries
    the next tile's; an odd tile takes the carry and reads nothing. Returns
    the tile's `groups` v8s, then the new carry's.

    Why: a tile uses half of each bias row's line, and when the row pitch is
    a multiple of 4 KiB (Sk a power of two) the block's rows all fall in one
    cache set and one memory channel, so the line is gone before the next
    tile wants its other half and is fetched twice (README, "The bias's
    memory layout"). Reading both halves at once needs no reuse.

    The values added are `load_bias`'s for each tile, bit for bit; only when
    they are read moves. Both reads clamp (`bias_groups`): the tile past the
    last lies past seqlen_k. The walk must step by BLOCK_N from column 0, as
    the non-causal walk does (a bias build is never banded)."""
    bn = ctx.traits.block_n
    odd = (fx.Int32(kv_start) // fx.Int32(bn)) % fx.Int32(2)
    loaded = flex_gemm.first_tile(lambda: list(load_bias(ctx, kv_start, qt, groups, True))
                                  + list(load_bias(ctx, kv_start + fx.Index(bn), qt, groups, True)),
                                  fx.Index(fx.Int32(1) - odd),
                                  list(carry) + list(carry))
    even = odd == fx.Int32(0)
    bias = [even.select(Vec(loaded[g]), Vec(carry[g])).ir_value() for g in range_constexpr(groups)]
    return bias + list(loaded[groups:])


@flyc.jit
def bias_groups(ctx, b_row, kv_start, qt, groups, clamp):
    """One v8 per group of 8 contiguous columns of the bias row at element
    `b_row`, the group's first column `ctx.s_cols(qt, kv_start)[8 * o]`: the
    accumulators' groups, in every tile.

    A full tile's columns all lie below seqlen_k. Otherwise (`clamp`, trace
    time) a group may not: the row pitch covers ceil8(seqlen_k) (the 8xD
    contract, `host._check_score_pitch`), so a group starting below seqlen_k
    still lies in its row, up to 7 columns of it in the slack; one starting
    at or past seqlen_k (in the tail tile, or dQ's prefetch past the last
    tile) reads the row's first group instead. `add_bias` drops both."""
    out = []
    if const_expr(clamp):
        cols = ctx.s_cols(qt, fx.Int32(kv_start))
    else:
        cols = ctx.s_cols(qt, fx.Index(kv_start))
    for o in range_constexpr(groups):
        if const_expr(clamp):
            c0 = cols[o * 8]
            col = fx.Index(fx.Int32(c0) if c0 < ctx.seqlen_k else fx.Int32(0))
        else:
            col = cols[o * 8]
        out.append(tensor_io.load_vec(ctx.b_ptr, b_row + col, fx.Index(0), 8, ctx.elem))
    return out


@flyc.jit
def add_bias(ctx, s, bias, kv_start, masked, qt):
    """After the scale, before the mask: s + bias * log2(e), the bias `bias`
    (`load_bias`'s v8s). In a masked tile a column at or past seqlen_k adds 0
    (its score becomes -inf anyway; the read value may be another column's or
    the row's slack)."""
    fm = ctx.fastmath
    if const_expr(masked):
        cols = ctx.s_cols(qt, fx.Int32(kv_start))
    for o in range_constexpr(len(s) // 8):
        for r in range_constexpr(8):
            i = o * 8 + r
            bs = fx.Float32(Vec(bias[o])[r].to(fx.Float32))
            if const_expr(masked):
                bs = fx.Float32(bs if cols[i] < ctx.seqlen_k else fx.Float32(0.0))
            s[i] = fm.add(s[i], fm.mul(bs, fx.Float32(LOG2E)))
    return s


@flyc.jit
def mask(ctx, s, kv_start, qt):
    """KV tail and band, one select per value: dead if past seqlen_k, or
    (banded) outside [row - window_left, row + window_right]."""
    cols = ctx.s_cols(qt, fx.Int32(kv_start))
    seq = ctx.seqlen_k
    row = ctx.q_row_i32s[qt]
    for i in range_constexpr(len(s)):
        col = cols[i]
        dead = col >= seq
        if const_expr(ctx.traits.causal):
            dead = dead | (col > row + ctx.window_right)
            dead = dead | (col < row - ctx.window_left)
        s[i] = ctx.c_neg_inf if dead else s[i]
    return s


def head(ctx, s, m_old):
    """The running max over the row's lanes, and the correction exp2(m_old - m_new)."""
    fm = ctx.fastmath
    local = s[0]
    for r in range_constexpr(len(s) - 1):
        local = fm.max(local, s[r + 1])
    for lane_xor in EXCHANGE:
        local = fm.max(local, peer(local, lane_xor))
    m_new = fm.max(m_old, local)
    corr = rocdl.exp2(ir.F32Type.get(), fx.as_ir_value(fm.sub(m_old, m_new)))
    return m_new, corr


def tail(ctx, s, m_new, corr, l_old):
    """P = exp2(s - m_new), and the running sum l * corr + sum(P) over the row."""
    fm = ctx.fastmath
    neg_m = fm.sub(fx.Float32(0.0), m_new)
    p = []
    local = fx.as_ir_value(fx.Float32(0.0))
    for r in range_constexpr(len(s)):
        e = rocdl.exp2(ir.F32Type.get(), fx.as_ir_value(fm.add(s[r], neg_m)))
        p.append(e)
        local = fm.add(local, e)
    for lane_xor in EXCHANGE:
        local = fm.add(local, peer(local, lane_xor))
    l_new = fm.add(fm.mul(corr, l_old), local)
    return p, l_new


def rescale(ctx, o_accs, corr):
    """O *= corr for one row sub-tile; `rescale_rows`."""
    return rescale_rows(ctx, [o_accs], [corr])[0]


def rescale_rows(ctx, o_rows, corrs):
    """O *= corr for each row sub-tile's O and corr; with `skip_unit_rescale`,
    all of them or none, behind one ballot (`rescale_unless_unit`)."""
    if const_expr(ctx.traits.skip_unit_rescale):
        return rescale_unless_unit(ctx.fastmath, o_rows, corrs)
    return [scale_accs(ctx.fastmath, o, c) for o, c in zip(o_rows, corrs)]


def scale_accs(fm, o_accs, corr):
    """Every O accumulator times corr."""
    corr_v = Vec.from_elements([corr], fx.Float32).broadcast_to(8).ir_value()
    return [fm.mul(o, corr_v) for o in o_accs]


def scale_rows(fm, o_rows, corrs):
    """`scale_accs` of each row sub-tile, flattened."""
    return [a for o, c in zip(o_rows, corrs) for a in scale_accs(fm, o, c)]


def any_not_unit(corrs):
    """Whether this lane has a corr that is not exactly 1.0 (NaN included):
    one compare per row sub-tile, ORed, so the wave ballots once."""
    moved = fx.Float32(corrs[0]) != fx.Float32(1.0)
    for c in corrs[1:]:
        moved = moved | (fx.Float32(c) != fx.Float32(1.0))
    return moved


def wave_any(pred):
    """Whether `pred` holds on any lane of the wave: one ballot (i32, wave32),
    wave-uniform."""
    return fx.Int32(rocdl.ballot(fx.Int32.ir_type, fx.as_ir_value(pred))) != fx.Int32(0)


@flyc.jit
def rescale_unless_unit(fm, o_rows, corrs):
    """O *= corr for every row sub-tile, skipped when every corr is exactly
    1.0 on every lane of the wave.

    Exact, not a threshold (gfx950's `lazy_rescale` skips below one and moves
    numerics): the running max is exact, so a row whose max did not move gets
    exp2(m - m) = exp2(0) = 1.0 bit for bit, and x * 1.0 == x for every float,
    ±0, inf and NaN included; a NaN corr compares unequal and rescales. One
    wave-uniform branch around the multiplies only, before the PV GEMM: a
    run-time branch splits LLVM's scheduling region, so nothing else goes in
    it. l's `corr * l` stays unconditional (one FMA a row, exact either way).
    The O values cross the branch flattened."""
    n = len(o_rows[0])
    out = [a for o in o_rows for a in o]
    if wave_any(any_not_unit(corrs)):
        out = scale_rows(fm, o_rows, corrs)
    return [out[i * n:(i + 1) * n] for i in range_constexpr(len(o_rows))]


@flyc.jit
def dropout(ctx, p, kv_start, qt):
    """P's dropped entries zeroed: each 8-column group is one Philox span at
    the group's global (row, column)."""
    out = list(p)
    cols = ctx.s_cols(qt, fx.Int64(kv_start))
    for o in range_constexpr(len(p) // 8):
        bcol = cols[o * 8]
        first = ctx.philox.grid_offset(ctx.ph_base, ctx.ph_stride, ctx.q_rows[qt], bcol)
        keep = ctx.philox.keep_span(ctx.ph_seed, first, 8, ctx.idropout_p)
        for r in range_constexpr(8):
            i = o * 8 + r
            out[i] = fx.as_ir_value(fx.Float32(out[i]) if keep[r] else fx.Float32(0.0))
    return out


def packs(ctx, p):
    """P as the PV GEMM's B operand, one v8 per k-step (16 KV columns): the
    accumulator layout is already the operand layout. bf16 rounds to nearest
    (ties away), never truncates: P is one-signed (`utils.bf16_round_nonan_pack_v8`)."""
    elem = ctx.elem
    out = []
    for o in range_constexpr(len(p) // 8):
        vals = [p[o * 8 + j] for j in range(8)]
        if const_expr(ctx.traits.dtype == 'bf16'):
            out.append(utils.bf16_round_nonan_pack_v8(vals, elem))
        else:
            out.append(Vec.from_elements([fx.Float32(vals[j]).to(elem) for j in range_constexpr(8)], elem).ir_value())
    return out


def epilogue(ctx, pv, lse_ptr, *, lse_writer, store_o):
    """LSE, then O / l, per row sub-tile, from ctx.m, ctx.l, ctx.o.

    LSE = (m + log2 l) * ln2, +inf for a row that saw no key (l bit-exactly 0:
    exp(qk - inf) then zeroes it in the backward), written by `lse_writer`
    lanes of in-bounds rows, all of it inside the guard (hoisted, its values
    lengthen every wave's epilogue: 8% at hd 256). O is scaled by 1/max(l, 1e-30)
    (a row with no key has O = 0 and l = 0) and dropout's 1/(1-p);
    `store_o(qt, accs)` writes it."""
    tensor_io.store_lse(ctx.fastmath,
                        lse_ptr,
                        lse_writer,
                        ctx.q_in_bounds,
                        ctx.m,
                        ctx.l,
                        ctx.q_rows,
                        ctx.lse_rows)
    fm = ctx.fastmath
    for qt in range_constexpr(pv.b_tiles):
        inv_l = fm.div(fx.Float32(1.0), fm.max(ctx.l[qt], fx.Float32(1e-30)))
        if const_expr(ctx.traits.dropout):
            inv_l = fx.as_ir_value(fm.mul(fx.Float32(inv_l), ctx.dropout_scale))
        inv_l_v = Vec.from_elements([inv_l], fx.Float32).broadcast_to(8).ir_value()
        store_o(qt, ctx.o[qt], inv_l_v)

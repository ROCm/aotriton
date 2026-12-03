# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The forward's softmax hooks, on the S^T accumulators of a `flex_gemm` ab GEMM.

A lane holds one Q row (lane % 16) and, per accumulator, 8 consecutive KV
columns (8 * (lane // 16) + i); the row's other 8-column halves are on lane ^ 16.
So a row reduces serially over the lane's values, then once across `EXCHANGE`.
Flattened value i of a lane's accumulators is KV column 16 * (i // 8) + i % 8
(+ 8 * klane): within a group of eight only i % 8 varies, so the eight are
contiguous and one v8 load (bias) or one Philox span (dropout) covers them.

Per Q row sub-tile and KV tile the body calls, in this order: `scores` (scale,
bias, mask), `head` (running max and the correction), `tail` (P and the running
sum), `rescale` (O *= corr), `dropout`; then `packs` (P as the PV GEMM's B
operand). `reduce` is the slot for a cross-wave S reduction between the QK GEMM
and `scores` (head-dim shards): identity unless the body set `ctx.reduce_s`.
`epilogue` writes LSE and O / l.

Scaling comes first, so the running max lives in the base-2 scaled domain and
each exponent is a plain subtract (AOTriton's ROCm/aotriton#54 lesson). The max
starts at a finite floor, so a fully masked tile gives exp2(0) = 1 for the
correction and exact zeros for P. l sums P before dropout; 1/(1-p) joins 1/l at
the store.

Hooks with run-time ternaries are `@flyc.jit` (inlined while the kernel traces),
so a ternary stays an `scf.if`, as in the hand-written kernel this replaced.
They read the kernel's run-time values from `ctx`.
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
def scores(ctx, s_accs, kv_start, masked, qt):
    """Row sub-tile `qt`'s scores of the KV tile at `kv_start`, flattened: scaled
    to base 2, bias added (as bias * log2(e)), masked to -inf where `masked`."""
    fm = ctx.fastmath
    s = []
    for o in range_constexpr(len(s_accs)):
        for r in range_constexpr(8):
            s.append(Vec(s_accs[o])[r])
    s = [fm.mul(v, ctx.c_scale) for v in s]
    if const_expr(ctx.traits.bias):
        s = _bias(ctx, s, kv_start, masked, qt)
    if const_expr(masked):
        s = mask(ctx, s, kv_start, qt)
    return s


@flyc.jit
def _bias(ctx, s, kv_start, masked, qt):
    """After the scale (the max lives in base 2) and before the mask (a column
    past seqlen_k stays -inf rather than -inf + bias). Rows and columns are
    local to the sequence (`ctx.b_base` is its slot). The row is clamped: a
    block's dead rows still run this load."""
    fm = ctx.fastmath
    elem = ctx.elem
    bq = ctx.q_rows[qt] if (ctx.q_row_i32s[qt] < ctx.seqlen_q) else fx.Index(0)
    b_row = ctx.b_base + bq * fx.Index(ctx.stride_b_seq_q)
    if const_expr(masked):
        # A masked tile reads one element at a time, its address clamped: a
        # group's eight columns can run past seqlen_k, and a v8 would issue the
        # whole 16 bytes anyway (a real fault at seqlen_k 1063, hdim 24).
        kv_i32 = fx.Int32(kv_start)
        klane_off = fx.Int32(ctx.klane) * fx.Int32(8)
        for i in range_constexpr(len(s)):
            bcol = kv_i32 + fx.Int32(utils.acc_elem_column(i)) + klane_off
            bin_ = bcol < ctx.seqlen_k
            bsafe = fx.Index(fx.Int32(bcol) if bin_ else fx.Int32(0))
            braw = fx.Float32(fx.as_dsl_value(tensor_io.load_elem(ctx.b_ptr, b_row + bsafe, elem)).to(fx.Float32))
            bs = fx.Float32(braw if bin_ else fx.Float32(0.0))
            s[i] = fm.add(s[i], fm.mul(bs, fx.Float32(LOG2E)))
    else:
        # Full tiles: every column exists, one v8 per accumulator.
        for o in range_constexpr(len(s) // 8):
            c0 = (o // 2) * 32 + (o % 2) * 16
            bv = tensor_io.load_vec(ctx.b_ptr,
                                    b_row + fx.Index(kv_start) + fx.Index(c0) + ctx.klane * fx.Index(8),
                                    fx.Index(0),
                                    8,
                                    elem)
            for r in range_constexpr(8):
                bs = fx.Float32(Vec(bv)[r].to(fx.Float32))
                s[o * 8 + r] = fm.add(s[o * 8 + r], fm.mul(bs, fx.Float32(LOG2E)))
    return s


@flyc.jit
def mask(ctx, s, kv_start, qt):
    """KV tail and band, fused into one select per value: dead if past seqlen_k,
    or (banded) outside [row - window_left, row + window_right]. After the scale:
    the build keeps nnan but not ninf, so -inf survives arithmetic."""
    kv_i32 = fx.Int32(kv_start)
    klane_off = fx.Int32(ctx.klane) * fx.Int32(8)
    seq = ctx.seqlen_k
    row = ctx.q_row_i32s[qt]
    for i in range_constexpr(len(s)):
        col = kv_i32 + fx.Int32(utils.acc_elem_column(i)) + klane_off
        dead = col >= seq
        if const_expr(ctx.traits.causal):
            # Signed throughout: row - window_left is negative for every row
            # when the left bound is unbounded (plain causal).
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
    """O *= corr."""
    corr_v = Vec.from_elements([corr], fx.Float32).broadcast_to(8).ir_value()
    return [ctx.fastmath.mul(o, corr_v) for o in o_accs]


@flyc.jit
def dropout(ctx, p, kv_start, qt):
    """P's dropped entries zeroed: each 8-column group is one Philox span at
    the group's global (row, column), so the mask does not move with tiling."""
    out = list(p)
    for o in range_constexpr(len(p) // 8):
        c0 = (o // 2) * 32 + (o % 2) * 16
        bcol = fx.Int64(kv_start) + c0 + fx.Int64(fx.Int32(ctx.klane) * 8)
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

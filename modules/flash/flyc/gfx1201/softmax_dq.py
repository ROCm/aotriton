# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""dQ's softmax hooks, on the S^T and dP^T accumulators of two `flex_gemm` ab GEMMs.

The lane map is the forward's (`softmax.py`): a lane holds one Q row and, per
accumulator, 8 consecutive KV columns. S^T and dP^T share it, so P, dP and dS
are flat lists side by side. The hooks that place a score (`scores`: bias and
mask; `dropout`; `store_db`) take each value's KV column from
`ctx.s_cols(0, kv_start)[i]`, the S^T accumulator's A row from
`flex_gemm.acc_coords` in the tile at `kv_start`, in the type of the
`kv_start` passed. The mask is `softmax.mask` (row sub-tile 0: a dQ wave holds
one).

There is no row reduction: P comes from the forward's logsumexp, read once per
row (`lse_delta`), so a lane's values are independent. Per KV tile the body
calls, in this order: `reduce` (the slot for the cross-wave S + dP reduction of
head-dim shards: identity unless the body set `ctx.reduce_sdp`), `flatten`,
`scores` (scale, bias, mask), `p_from_lse`, `dropout` (on dP: P stays the
undropped probability its LSE came from), `ds`, `store_db` (bias builds),
`packs` (dS as the dQ GEMM's B operand).

Hooks with run-time ternaries or guards are `@flyc.jit` (inlined while the
kernel traces), so a ternary stays an `scf.if`. They read the kernel's
run-time values from `ctx`.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Vector as Vec
from kernels.common import buffer_ops

from . import softmax
from . import tensor_io
from . import utils

LOG2E = math.log2(math.e)


def reduce(ctx, s_accs, dp_accs):
    """The cross-wave reduction slot: S and dP summed across head-dim shards in
    one `ctx.reduce_sdp(s_accs + dp_accs)` call (they share its barriers), if
    the body set one."""
    fn = getattr(ctx, 'reduce_sdp', None)
    if fn is None:
        return s_accs, dp_accs
    red = fn(s_accs + dp_accs)
    return red[:len(s_accs)], red[len(s_accs):]


def flatten(s_accs, dp_accs):
    """(S, dP) as flat value lists, element by element of each accumulator."""
    s = []
    dp = []
    for o in range_constexpr(len(s_accs)):
        for r in range_constexpr(8):
            s.append(Vec(s_accs[o])[r])
            dp.append(Vec(dp_accs[o])[r])
    return s, dp


@flyc.jit
def scores(ctx, s, kv_start, masked, bias=None):
    """S of the KV tile at `kv_start`: scaled to base 2 (`ctx.sm_log2e`), bias
    added (as bias * log2(e)), masked to -inf where `masked` (the forward's
    mask: KV tail and band). `bias` is the tile's `load_bias`, if the body
    issued it ahead; else it is loaded here."""
    fm = ctx.fastmath
    s = [fm.mul(v, ctx.sm_log2e) for v in s]
    if const_expr(ctx.traits.bias):
        if const_expr(bias is None):
            bias = load_bias(ctx, kv_start, len(s) // 8, masked)
        s = softmax.add_bias(ctx, s, bias, kv_start, masked, 0)
    if const_expr(masked):
        s = softmax.mask(ctx, s, kv_start, 0)
    return s


def load_bias(ctx, kv_start, groups, clamp):
    """The bias of the KV tile at `kv_start`, raw: one v8 per accumulator group
    (`softmax.bias_groups`; `clamp` in a tile that may reach past seqlen_k).
    `ctx.b_row` is the row's element offset (its row clamped: a block's dead
    rows still run this load); columns count from the bias row's start."""
    return softmax.bias_groups(ctx, ctx.b_row, kv_start, 0, groups, clamp)


def bias_prefetch(ctx, kv_start, t):
    """`load_bias` of the KV tile at `kv_start`, the S GEMM `t`'s groups,
    clamped: the body issues it a tile ahead (`bias_prefetch_dist=1`) and
    carries it (`ctx.b_regs`), and the tile ahead of the last is past
    seqlen_k."""
    return load_bias(ctx, kv_start, t.out_tiles, True)


def bias_first(ctx, kv_start, live, t, elem):
    """The first tile's `bias_prefetch` if `live` (an Index 0 or 1), else zeros."""
    zeros = [Vec.filled(8, 0.0, elem).ir_value() for _ in range(t.out_tiles)]
    return ctx.first_tile(lambda: bias_prefetch(ctx, kv_start, t), live, zeros)


@flyc.jit
def p_carried_bias(ctx, s, kv_start, masked, bias):
    """`scores` then `p_from_lse` for the bias prefetch arm (`bias`: the tile's
    carried `load_bias`), with the fused multiply-adds spelled out in the order
    the compiler gives the bias loaded in its tile:

        full tile:    fma(b, log2(e), fma(s, c, -lse2))
        masked tile:  fma(b, log2(e), s * c), masked, - lse2

    Written as `scores` does, s * c + b * log2(e) - lse2 under `reassoc` and
    `contract` is the compiler's to associate and fuse. LLVM's Reassociate
    ranks each operand by where it is defined: a bias loaded in the tile comes
    after the S GEMM and outranks s * c, so -lse2 joins s * c; a bias carried
    in from the loop header ranks below it, and -lse2 joined b * log2(e)
    instead, a different rounding (1 ulp in some exponents, hence in P, dB and
    dQ). Explicit `fma`s are not reassociated, so the prefetch arm computes
    the other arm's values bit for bit."""
    fm = ctx.fastmath
    c = ctx.sm_log2e
    log2e = fx.Float32(LOG2E)
    if const_expr(masked):
        cols = ctx.s_cols(0, fx.Int32(kv_start))
    else:
        neg_lse2 = fm.sub(fx.Float32(0.0), ctx.lse2)
    out = list(s)
    for o in range_constexpr(len(s) // 8):
        for r in range_constexpr(8):
            i = o * 8 + r
            b = fx.Float32(Vec(bias[o])[r].to(fx.Float32))
            if const_expr(masked):
                # A column at or past seqlen_k adds 0, as in `softmax.add_bias`.
                b = fx.Float32(b if cols[i] < ctx.seqlen_k else fx.Float32(0.0))
                out[i] = fx.Float32(fmath.fma(b, log2e, fm.mul(fx.Float32(s[i]), c)))
            else:
                out[i] = fx.Float32(fmath.fma(b, log2e, fmath.fma(fx.Float32(s[i]), c, neg_lse2)))
    if const_expr(masked):
        return p_from_lse(ctx, softmax.mask(ctx, out, kv_start, 0))
    f32 = ir.F32Type.get()
    return [rocdl.exp2(f32, fx.as_ir_value(v)) for v in out]


def p_from_lse(ctx, s):
    """P = exp2(s - lse2), lse2 the row's LSE in base 2 (`ctx.lse2`): a masked
    column (-inf) and a row with no key (+inf LSE) both give exactly 0."""
    fm = ctx.fastmath
    f32 = ir.F32Type.get()
    return [rocdl.exp2(f32, fx.as_ir_value(fm.sub(fx.Float32(v), ctx.lse2))) for v in s]


@flyc.jit
def dropout(ctx, dp, kv_start):
    """dP's dropped entries zeroed, the kept ones scaled by 1/(1-p). Each
    8-column group is one Philox span at the group's global (row, column): the
    forward's mask, bit for bit."""
    fm = ctx.fastmath
    out = list(dp)
    cols = ctx.s_cols(0, fx.Int64(kv_start))
    for o in range_constexpr(len(dp) // 8):
        first = ctx.philox.grid_offset(ctx.ph_base, ctx.ph_stride, ctx.q_row, cols[o * 8])
        keep = ctx.philox.keep_span(ctx.ph_seed, first, 8, ctx.idropout_p)
        for r in range_constexpr(8):
            i = o * 8 + r
            out[i] = fx.as_ir_value(fm.mul(fx.Float32(out[i]), ctx.dropout_scale) if keep[r] else fx.Float32(0.0))
    return out


def ds(ctx, p, dp):
    """dS = P * (dP - delta), delta the row's (`ctx.delta`)."""
    fm = ctx.fastmath
    return [fm.mul(fx.Float32(p[i]), fm.sub(fx.Float32(dp[i]), ctx.delta)) for i in range_constexpr(len(p))]


@flyc.jit
def store_db(ctx, ds_vals, kv_start, masked):
    """dB = dS, one v8 per group of 8 columns (non-temporal under the
    `db_nontemporal` knob). Guarded by the row (`ctx.q_in`)
    and the caller wanting dB (`ctx.store_db`: nonzero dB strides). In a masked
    tile a group past seqlen_k is skipped, and the group holding seqlen_k is
    stored element by element up to it: dB's columns at or past seqlen_k (the
    row's slack under the 8xD pitch) are never written."""
    s_cols = ctx.s_cols
    seq = ctx.seqlen_k
    db_ptr = ctx.db_ptr
    db_row = ctx.db_row
    elem = ctx.elem
    nt = ctx.traits.db_nontemporal
    if ctx.q_in & ctx.store_db:
        _store_db(s_cols, ds_vals, kv_start, seq, db_ptr, db_row, elem, masked, nt)


@flyc.jit
def _store_db(s_cols, ds_vals, kv_start, seq, db_ptr, db_row, elem, masked, nt):
    cols = s_cols(0, fx.Int32(kv_start))
    for o in range_constexpr(len(ds_vals) // 8):
        c0 = cols[o * 8]
        vals = [_db_value(ds_vals[o * 8 + r], elem) for r in range_constexpr(8)]
        if const_expr(masked):
            if c0 + fx.Int32(8) <= seq:
                _db_group(db_ptr, db_row, c0, vals, elem, nt)
            if (c0 < seq) & (c0 + fx.Int32(8) > seq):
                _db_tail(db_ptr, db_row, c0, vals, seq, elem)
        else:
            _db_group(db_ptr, db_row, c0, vals, elem, nt)


def _db_value(v, elem):
    """dS rounded to f32 and then converted, behind an arithmetic fence: with
    the store beside `packs`, the backend would otherwise fuse dS's multiply
    and the f16 conversion (`v_fma_mix*_f16`, one rounding instead of two)
    for dB as it does for the dQ GEMM's operand, changing dB's bits."""
    return fx.Float32(_llvm.intr_arithmetic_fence(fx.as_ir_value(fx.Float32(v)))).to(elem)


def _db_group(db_ptr, db_row, c0, vals, elem, nt):
    # `nt` (the `db_nontemporal` knob): a streaming store. dB is written once
    # and never read here, while the bias rows it would evict are (a 128-byte
    # line serves two tiles).
    tensor_io.store_vec(db_ptr,
                        db_row + fx.Index(c0),
                        fx.Index(0),
                        Vec.from_elements(vals, elem).ir_value(),
                        elem,
                        nontemporal=True if nt else None)


@flyc.jit
def _db_tail(db_ptr, db_row, c0, vals, seq, elem):
    for r in range_constexpr(8):
        col = c0 + fx.Int32(r)
        if col < seq:
            tensor_io.store_elem(db_ptr, db_row + fx.Index(col), vals[r], elem)


def packs(ctx, ds_vals):
    """dS as the dQ GEMM's B operand, one v8 per k-step (16 KV columns). bf16
    truncates (`utils.bf16_trunc_pack_v8`); f16 converts."""
    elem = ctx.elem
    out = []
    for o in range_constexpr(len(ds_vals) // 8):
        vals = [ds_vals[o * 8 + j] for j in range(8)]
        if const_expr(ctx.traits.dtype == 'bf16'):
            out.append(utils.bf16_trunc_pack_v8(vals, elem))
        else:
            out.append(Vec.from_elements([fx.Float32(vals[j]).to(elem) for j in range_constexpr(8)], elem).ir_value())
    return out


def _load_f32(ptr, off):
    f32 = ir.F32Type.get()
    return tensor_io.pointer_load(f32,
                                  buffer_ops.get_element_ptr(utils.pointer_to_llvm_ptr(ptr),
                                                             fx.Int64(off),
                                                             elem_type=f32))


@flyc.jit
def lse_delta(fm, lse_ptr, delta_ptr, off, ok):
    """(LSE in base 2, delta) of a row at element `off` of both (they share the
    LSE layout), 0 where not `ok` (a row past seqlen_q reads a clamped slot)."""
    lse = fx.Float32(fx.Float32(_load_f32(lse_ptr, off)) if ok else fx.Float32(0.0))
    delta = fx.Float32(fx.Float32(_load_f32(delta_ptr, off)) if ok else fx.Float32(0.0))
    return fm.mul(lse, fx.Float32(LOG2E)), delta

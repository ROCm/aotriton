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
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from kernels.common import buffer_ops

from . import softmax_layout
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
def scores(ctx, s, kv_start, masked):
    """S of the KV tile at `kv_start`: scaled to base 2 (`ctx.sm_log2e`), bias
    added (as bias * log2(e)), masked to -inf where `masked` (the forward's
    mask: KV tail and band)."""
    fm = ctx.fastmath
    s = [fm.mul(v, ctx.sm_log2e) for v in s]
    if const_expr(ctx.traits.bias):
        s = _bias(ctx, s, kv_start, masked)
    if const_expr(masked):
        s = softmax_layout.mask(ctx, s, kv_start, 0)
    return s


@flyc.jit
def _bias(ctx, s, kv_start, masked):
    """After the scale, before the mask (a column past seqlen_k stays -inf).
    `ctx.b_row` is the row's element offset (its row clamped: a block's dead
    rows still run this load); columns count from the bias row's start."""
    fm = ctx.fastmath
    elem = ctx.elem
    if const_expr(masked):
        # One element at a time, its address clamped: a group's eight columns
        # can run past seqlen_k, and a v8 would issue the whole 16 bytes anyway.
        cols = ctx.s_cols(0, fx.Int32(kv_start))
        for i in range_constexpr(len(s)):
            bcol = cols[i]
            bin_ = bcol < ctx.seqlen_k
            bsafe = fx.Index(fx.Int32(bcol) if bin_ else fx.Int32(0))
            braw = fx.Float32(fx.as_dsl_value(tensor_io.load_elem(ctx.b_ptr, ctx.b_row + bsafe, elem)).to(fx.Float32))
            bs = fx.Float32(braw if bin_ else fx.Float32(0.0))
            s[i] = fm.add(s[i], fm.mul(bs, fx.Float32(LOG2E)))
    else:
        # Full tiles: every column exists, one v8 per accumulator.
        cols = ctx.s_cols(0, fx.Index(kv_start))
        for o in range_constexpr(len(s) // 8):
            bv = tensor_io.load_vec(ctx.b_ptr, ctx.b_row + cols[o * 8], fx.Index(0), 8, elem)
            for r in range_constexpr(8):
                bs = fx.Float32(Vec(bv)[r].to(fx.Float32))
                s[o * 8 + r] = fm.add(s[o * 8 + r], fm.mul(bs, fx.Float32(LOG2E)))
    return s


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
def store_db(ctx, ds_vals, kv_start):
    """dB = dS, one element at a time: dB's KV pitch is exactly seqlen_k, so a
    v8 straddling the end would land in the next row. Guarded by the row
    (`ctx.q_in`), the caller wanting dB (`ctx.store_db`: nonzero dB strides)
    and, per element, the column."""
    s_cols = ctx.s_cols
    seq = ctx.seqlen_k
    db_ptr = ctx.db_ptr
    db_row = ctx.db_row
    elem = ctx.elem
    if ctx.q_in & ctx.store_db:
        _store_db(s_cols, ds_vals, kv_start, seq, db_ptr, db_row, elem)


@flyc.jit
def _store_db(s_cols, ds_vals, kv_start, seq, db_ptr, db_row, elem):
    cols = s_cols(0, fx.Int32(kv_start))
    for i in range_constexpr(len(ds_vals)):
        col = cols[i]
        if col < seq:
            tensor_io.store_elem(db_ptr, db_row + fx.Index(col), fx.Float32(ds_vals[i]).to(elem), elem)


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

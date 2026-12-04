# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`softmax_dq`'s hooks that place a score, on `flex_gemm_layout`'s coordinates
(phase 4).

`scores` (bias, mask), `dropout` and `store_db` need each value's KV column.
`softmax_dq` derives it from the lane (`utils.acc_elem_column(i) + 8 * klane`);
here it is `ctx.s_cols(0, kv_start)[i]`, the S^T accumulator's A row from
`flex_gemm_layout.acc_coords` in the tile at `kv_start`, in the type of the
`kv_start` passed. The mask is `softmax_layout.mask` (row sub-tile 0: a dQ wave
holds one). Every other hook is `softmax_dq`'s.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import softmax_layout
from . import tensor_io
from .softmax_dq import (  # noqa: F401  (re-exported: the hooks that need no column)
    LOG2E,
    ds,
    flatten,
    lse_delta,
    p_from_lse,
    packs,
    reduce,
)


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

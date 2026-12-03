# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`softmax`'s hooks that place a score, on `flex_gemm_layout`'s coordinates
(phase 4 pilot).

`scores` (bias, mask) and `dropout` need each value's KV column. `softmax`
derives it from the lane (`utils.acc_elem_column(i) + 8 * klane`); here it is
`ctx.s_cols(qt, kv_start)[i]`, the accumulator's A row from
`flex_gemm_layout.acc_coords` (S^T's rows are the KV columns) in the tile at
`kv_start`, in the type of the `kv_start` passed. Every other hook is
`softmax`'s.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import tensor_io
from .softmax import (  # noqa: F401  (re-exported: the hooks that need no column)
    EXCHANGE,
    LN2,
    LOG2E,
    M_INIT,
    epilogue,
    head,
    packs,
    peer,
    reduce,
    rescale,
    tail,
)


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
    """After the scale, before the mask; rows and columns local to the sequence
    (`ctx.b_base` is its slot), the row clamped: a block's dead rows still run
    this load."""
    fm = ctx.fastmath
    elem = ctx.elem
    bq = ctx.q_rows[qt] if (ctx.q_row_i32s[qt] < ctx.seqlen_q) else fx.Index(0)
    b_row = ctx.b_base + bq * fx.Index(ctx.stride_b_seq_q)
    if const_expr(masked):
        # One element at a time, its address clamped: a group's eight columns
        # can run past seqlen_k (a v8 faulted at seqlen_k 1063, hdim 24).
        cols = ctx.s_cols(qt, fx.Int32(kv_start))
        for i in range_constexpr(len(s)):
            bcol = cols[i]
            bin_ = bcol < ctx.seqlen_k
            bsafe = fx.Index(fx.Int32(bcol) if bin_ else fx.Int32(0))
            braw = fx.Float32(fx.as_dsl_value(tensor_io.load_elem(ctx.b_ptr, b_row + bsafe, elem)).to(fx.Float32))
            bs = fx.Float32(braw if bin_ else fx.Float32(0.0))
            s[i] = fm.add(s[i], fm.mul(bs, fx.Float32(LOG2E)))
    else:
        # Full tiles: a value's 8 columns are contiguous, one v8 each.
        cols = ctx.s_cols(qt, fx.Index(kv_start))
        for o in range_constexpr(len(s) // 8):
            bv = tensor_io.load_vec(ctx.b_ptr,
                                    b_row + cols[o * 8],
                                    fx.Index(0),
                                    8,
                                    elem)
            for r in range_constexpr(8):
                bs = fx.Float32(Vec(bv)[r].to(fx.Float32))
                s[o * 8 + r] = fm.add(s[o * 8 + r], fm.mul(bs, fx.Float32(LOG2E)))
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

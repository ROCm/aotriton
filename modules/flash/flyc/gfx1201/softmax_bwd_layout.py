# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`softmax_bwd`'s `p_ds` hook on `flex_gemm_layout`'s coordinates (phase 4).

`p_ds` needs each value's Q row: its global row (the mask, bias, dropout) and
its row in the block (LSE and Delta in LDS). `softmax_bwd` derives both from
the lane (`8 * klane + i`); here they are `ctx.q_rows(qs)` and
`ctx.l_rows(qs)`, the S accumulator's A rows from `flex_gemm_layout.acc_coords`
in the sub-tile at `qs`, Int32. The KV column is the lane's resident B row
(`ctx.kv_row`, from `b_coords`), as in `softmax_bwd`. Every other hook, and the
per-element bias and dropout, are `softmax_bwd`'s.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, range_constexpr, rocdl

from . import utils
from .softmax_bwd import (  # noqa: F401  (re-exported: the hooks that need no row)
    LOG2E,
    packs,
    stage_rows,
)
from .softmax_bwd import _bias, _dropout


@flyc.jit
def p_ds(ctx, qs, operands):
    """P (for dV) and dS (for dK) of the Q sub-tile at row `qs` of the block,
    8 values each: value i is Q row `ctx.q_rows(qs)[i]` at the lane's KV
    column. `operands(i)` returns (S_i, a thunk giving dP_i), called where
    `softmax_bwd.p_ds` reads them (a team selects them by role)."""
    fm = ctx.fastmath
    f32 = ir.F32Type.get()
    q_rows = ctx.q_rows(qs)
    l_rows = ctx.l_rows(qs)
    kv_dead = ctx.kv_row_i32 >= ctx.seqlen_k
    p_vals = []
    ds_vals = []
    for si in range_constexpr(8):
        q_row = q_rows[si]
        q_ok = q_row < ctx.seqlen_q
        # The row within the block: 32-bit LDS indexing, no global load.
        lrow = l_rows[si]
        lse = utils.lds_f32_load(ctx.lds_byte_base, ctx.rowq_byte0, lrow)
        di = utils.lds_f32_load(ctx.lds_byte_base, ctx.rowq_byte0, lrow + fx.Int32(ctx.traits.block_m))
        sv, dp_of = operands(si)
        s = fm.mul(sv, ctx.sm_log2e)
        if const_expr(ctx.traits.bias):
            s = _bias(ctx, s, q_row, q_ok)
        e = fm.sub(s, fm.mul(fx.Float32(lse), fx.Float32(LOG2E)))
        p = rocdl.exp2(f32, fx.as_ir_value(e))
        # One select for every reason the pair is not real: rows and columns
        # past the ends read clamped duplicates (finite garbage), and the band.
        dead = kv_dead | (q_ok == fx.Boolean(False))
        if const_expr(ctx.traits.causal):
            # Signed: for plain causal window_left is seqlen_q (inert).
            dead = dead | (ctx.kv_row_i32 > q_row + ctx.window_right)
            dead = dead | (ctx.kv_row_i32 < q_row - ctx.window_left)
        p = fx.as_ir_value(fx.Float32(0.0) if dead else fx.Float32(p))
        dpv = dp_of()
        if const_expr(ctx.traits.dropout):
            p_drop, dpv = _dropout(ctx, p, dpv, q_row)
        else:
            p_drop = p
        p_vals.append(p_drop)
        ds_vals.append(fx.as_ir_value(fm.mul(fx.Float32(p), fm.sub(dpv, fx.Float32(di)))))
    return p_vals, ds_vals

# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""dK/dV's softmax-backward hooks, in the transposed layout of its S and dP.

dK/dV computes S[q][kv] = Q . K^T with q on the accumulator's M axis, so a lane
holds one KV column and 8 consecutive Q rows of a 16-row Q sub-tile: the B
layout the dV and dK GEMMs consume, so P and dS need no exchange. `p_ds` takes
each value's Q row, global (the mask, bias, dropout) and within the block (LSE
and Delta in LDS), from `ctx.q_rows(qs)` and `ctx.l_rows(qs)`: the S
accumulator's A rows from `flex_gemm.acc_coords` in the sub-tile at `qs`,
Int32. The KV column is the lane's resident B row (`ctx.kv_row`, from
`flex_gemm.b_coords`). Everything per Q row is per element here:

- LSE and Delta: staged once per Q block into LDS as f32 (`stage_rows`), read
  per element (`p_ds`);
- bias: one `global_load_tr_b128` per sub-tile (a lane's 8 rows are a row
  pitch apart; an 8x8 transpose across 8 lanes gathers them, `_bias_tr`);
- the mask: one predicate per element, applied to P after exp2 (P = 0);
- dropout: one Philox call per element, its slot within the 32-bit span picked
  by a run-time select chain on kv % randoms_per_offset.

Per Q sub-tile the body calls `p_ds` (P for dV, dS for dK, both unpacked) and
`packs`. P = exp2(s * scale * log2(e) + bias * log2(e) - LSE * log2(e)): a row
the forward saw no key for carries LSE = +inf, so P = 0 exactly. dV takes P
dropped and scaled by 1/(1-p); dS = P (dP' - Delta) takes the undropped P and
dP' = dP dropped and scaled (AOTriton's "CAVEAT: do NOT update p").

Hooks with run-time ternaries are `@flyc.jit` (inlined while the kernel
traces), so each ternary stays an `scf.if`. They read the kernel's run-time
values from `ctx`; method calls inside a ternary go through the free functions
below, so no local becomes branch state.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from . import tensor_io
from . import utils

LOG2E = math.log2(math.e)


def _fmul(fm, a, b):
    return fm.mul(a, b)


@flyc.jit
def stage_rows(lse_ptr, delta_ptr, lds_byte_base, byte0, tid, row0, seqlen_q, addressing, *, block_m, block_size):
    """LSE and Delta of the Q block at `row0` -> LDS, f32: LSE at [0, block_m),
    Delta after it. `addressing` is `fmha.lse_row_addressing`'s (base, pitch);
    a row past seqlen_q reads row 0 (its P is masked)."""
    base, pitch = addressing
    for rb in range_constexpr((block_m + block_size - 1) // block_size):
        r = fx.Int32(tid) + fx.Int32(rb * block_size)
        if r < fx.Int32(block_m):
            _stage_row(lse_ptr, delta_ptr, lds_byte_base, byte0, r, row0, seqlen_q, base, pitch, block_m)


@flyc.jit
def _stage_row(lse_ptr, delta_ptr, lds_byte_base, byte0, r, row0, seqlen_q, base, pitch, block_m):
    rr = row0 + r
    ok = rr < seqlen_q
    off = base + fx.Index(fx.Index(rr) if ok else fx.Index(0)) * pitch
    utils.lds_f32_store(lds_byte_base, byte0, r, _load_f32(lse_ptr, off))
    utils.lds_f32_store(lds_byte_base, byte0, r + fx.Int32(block_m), _load_f32(delta_ptr, off))


@flyc.jit
def load_rows(lse_ptr, delta_ptr, tid, row0, seqlen_q, addressing, *, block_m):
    """`stage_rows`' loads alone, for a prefetch: [LSE, Delta] of row
    min(tid, block_m - 1) of the Q block at `row0` (every thread loads: the
    values cross the back edge), `publish_rows` stores them. Needs a block of
    at least `block_m` threads."""
    base, pitch = addressing
    r = fx.Int32(tid) if fx.Int32(tid) < fx.Int32(block_m) else fx.Int32(block_m - 1)
    rr = row0 + r
    ok = rr < seqlen_q
    off = base + fx.Index(fx.Index(rr) if ok else fx.Index(0)) * pitch
    return [fx.as_ir_value(_load_f32(lse_ptr, off)), fx.as_ir_value(_load_f32(delta_ptr, off))]


@flyc.jit
def publish_rows(lds_byte_base, byte0, tid, rows, *, block_m):
    """`load_rows`' values -> LDS, where `stage_rows` puts them."""
    if fx.Int32(tid) < fx.Int32(block_m):
        _publish_row(lds_byte_base, byte0, fx.Int32(tid), rows[0], rows[1], block_m)


def _publish_row(lds_byte_base, byte0, r, lse, delta, block_m):
    utils.lds_f32_store(lds_byte_base, byte0, r, fx.Float32(lse))
    utils.lds_f32_store(lds_byte_base, byte0, r + fx.Int32(block_m), fx.Float32(delta))


def _load_f32(ptr, off):
    """One f32 of a rank-2 row tensor: scalar, the row pitch promises no vector alignment."""
    return tensor_io.load_elem(ptr, off, fx.Float32)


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
    if const_expr(ctx.traits.bias):
        bias = _bias_tr(ctx, q_rows)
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
            s = fm.add(s, fm.mul(fx.Float32(Vec(bias)[si].to(fx.Float32)), fx.Float32(LOG2E)))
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


@flyc.jit
def _bias_tr(ctx, q_rows):
    """The lane's 8 bias values, Q rows `q_rows` at its KV column, in one
    `global_load_tr_b128`: within a group of 8 lanes the KV columns are 8
    consecutive ones (c0 + i at lane i, the WMMA's N axis) and the Q rows the
    same 8, so lane i supplies the address of row q_rows[0] + i at column c0,
    8 contiguous columns, and the 8x8 transpose hands lane j column c0 + j of
    every row. Added after the scale, before exp2, as in the forward
    (bias * log2(e)). BHSS: slot z, local row and column (`ctx.b_head` is the
    slot and head).

    The 8 columns from c0 lie inside the row while c0 < seqlen_k: the row
    pitch covers ceil8(seqlen_k) (the 8xD contract, `host._check_score_pitch`).
    Clamped like the rest: a row past seqlen_q reads row 0, a group past
    seqlen_k column 0, and a column in [seqlen_k, c0 + 8) reads the row's
    slack; the mask removes all of them (P = 0 by a select)."""
    i = ctx.kv_row_i32 & fx.Int32(7)
    c0 = ctx.kv_row_i32 - i
    row = q_rows[0] + i
    bq = fx.Index(row) if row < ctx.seqlen_q else fx.Index(0)
    bk = fx.Index(c0) if c0 < ctx.seqlen_k else fx.Index(0)
    return utils.global_load_tr_v8(ctx.b_ptr_i64,
                                   ctx.b_head,
                                   bq * fx.Index(ctx.stride_b_seq_q) + bk,
                                   Vec.make_type(8, ctx.elem))


@flyc.jit
def _dropout(ctx, p, dpv, q_row):
    """(P dropped and scaled, dP dropped and scaled). The stream packs
    randoms_per_offset values along kv, and a lane holds one kv column: one
    Philox call per element, the slot `kv % randoms_per_offset` a run-time
    select chain."""
    fm = ctx.fastmath
    philox = ctx.philox
    scale = ctx.dropout_scale
    rn = philox.randoms_per_offset
    plane = ctx.ph_plane()
    poff = philox.grid_offset(plane, ctx.ph_stride, q_row, ctx.kv_row_i32)
    keeps = philox.keep_span(ctx.ph_seed, poff, rn, ctx.idropout_p)
    slot = fx.Int32(ctx.kv_row_i32) % fx.Int32(rn)
    keep = keeps[0]
    for r in range_constexpr(rn - 1):
        keep = keeps[r + 1] if slot == fx.Int32(r + 1) else keep
    p_drop = fx.as_ir_value(_fmul(fm, fx.Float32(p), scale) if keep else fx.Float32(0.0))
    dpv = fx.Float32(_fmul(fm, dpv, scale) if keep else fx.Float32(0.0))
    return p_drop, dpv


def packs(ctx, p_vals, ds_vals):
    """(P, dS) as the dV and dK GEMMs' B operands. bf16: P rounds to nearest (it
    is one-signed; truncation would bias dV low), dS truncates (signed, the
    errors cancel in the products). f16: a plain convert."""
    return _pack_v8(ctx, p_vals, False), _pack_v8(ctx, ds_vals, True)


def _pack_v8(ctx, vals, signed):
    elem = ctx.elem
    if const_expr(ctx.traits.dtype == "bf16"):
        if const_expr(signed):
            return utils.bf16_trunc_pack_v8(vals, elem)
        return utils.bf16_round_nonan_pack_v8(vals, elem)
    return Vec.from_elements([fx.Float32(v).to(elem) for v in vals], elem).ir_value()

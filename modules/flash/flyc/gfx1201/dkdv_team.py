# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""dK/dV backward for gfx1201, FlyDSL: the team body (`split_head_dim`; the
policy's head dims 192-512) on `flex_gemm` and the `softmax_bwd` hooks.

The narrow body's schedule (`dkdv.py`), with a team of 2C waves sharing
16 KV rows so each wave holds a quarter of the operands and accumulators the
narrow body would:

- role: wave r = slot % 2 of a team holds K (role 0, computes S) or V (role 1,
  computes dP), over its contraction shard c = slot // 2 (1/C of the head
  dim). The A tile, B pointer, strides and column bound are the role's,
  selected at run time; the GEMM itself is branch-free.
- exchange: each wave writes its 16x16 partial to its own LDS slot, barrier,
  then reads what it lacks: at C = 1 the partner's slot ("split", the relay),
  at C > 1 every slot of the team, summing the even ones to S and the odd ones
  to dP ("wide", the reduction). Then every wave of the team holds S and dP.
- the wave accumulates its own 1/(2C) slice of dK^T's and dV^T's head-dim
  columns, so the stores are disjoint and need no reduction.

    iteration (query head of the GQA group, Q block):
        Q, dO -> LDS row-major; [Q^T, dO^T -> LDS]; LSE, Delta -> LDS
        barrier
        per Q sub-tile: role's S or dP -> slot, barrier, exchange;
                        P, dS (`softmax_bwd`); dV, dK of the wave's slice
        barrier

`q_prefetch_dist` 1 splits the first line: the block's global loads were
issued one iteration earlier and are only stored here, and the next block's
(`run_q_blocks(..., with_next=True)`) are issued right after the barrier, in
flight over this block's GEMMs; the vectors ride the back edge in VGPRs (a
handful per thread: the whole workgroup stages a block). At distance 0 every
iteration waits out a global load before its first barrier, which only
another workgroup on the WGP can hide.

Split and wide are one body: their schedule, roles, hooks and stores are the
same, and they differ only in the exchange read (C = 1 or C > 1) and in a
shard's first column, a few lines each.

On FlyDSL's layout API (`flex_gemm`): the lane's place in the WMMA comes from
coordinate partitions; the role GEMM (S or dP over the wave's shard), dV and
dK are tiled copies and `fx.gemm`; P and dS read their Q rows as
`ctx.q_rows` / `ctx.l_rows`. The team's run-time role operands are the
origins of the GEMMs' views (the role's A tile as an LDS offset, its shard's
first contraction column, the wave's first dK/dV output row), so the layouts
and traits are static and the GEMM is branch-free; the role's K or V pointer,
strides and column bound are selected on plain values before the resident
loads. The layout copies read the 8-byte-aligned padded rows as
`ds_load_2addr_b64`; the hand-written body this replaced got LLVM-fused
misaligned `ds_load_b128` there instead (the wide team is 58-86% faster).

Hand-written: the exchange (each lane writes its 8 f32 partials to its wave's
slot at lane * 8 and reads the same lane of the partner's or of every slot: a
lane-to-same-lane relay that never crosses the WMMA map, so a layout would
only restate `lane * 8 + i`), its barriers, and what `dkdv.py` keeps
hand-written.

This body is the kernel with `split_head_dim` on, with the kernel name, launch
ABI and call interface of `dkdv.py`. Knobs: `contraction_shards`,
`transposed_source` (the policy pairs C = 2 with "derived" at 320 and above,
C = 1 with "tile" below; either combination builds), `q_prefetch_dist` (0 or
1, above), and the narrow body's.

With more than one Q sub-tile per block (block_m 32: the policy never picks it
here) a barrier orders a partner's read of a slot before the next sub-tile's
write to it, which an earlier version of this body lacked: see `exchange`
(`test_team_race`).
"""

import math
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

import fmha_utils as fmha
import flyc_polyfill as common_utils
from philox import Philox

from . import flex_gemm
from . import host
from . import softmax_bwd
from . import tensor_io
from . import utils
from .flex_gemm import (
    gemm_ab_tile,
    gemm_load,
    gemm_load_plan,
    gemm_load_stage,
    gemm_prefetch,
    gemm_read_plan,
    gemm_stage,
    gemm_tb_step,
)

KERNEL_NAME = "fmha_bwd_dkdv_gfx1201_kernel"
WAVE = flex_gemm.WAVE
MMA = flex_gemm.MMA
SLOT_F32 = WAVE * 8          # one exchange slot: a wave's 16x16 f32 partial


@dataclass(frozen=True)
class DkdvTeamTraits:
    """Everything one build fixes. Frozen Python values; the GEMMs derive from it."""
    head_dim: int            # Q/K and V/dO alike: the roles share one tile shape
    padded: bool
    causal: bool             # a band (causal types 1-3: the kernel sees 3)
    bias: bool
    dropout: bool
    dtype: str
    block_m: int             # Q rows per block: block_m / 16 sub-tiles
    num_waves: int
    shards: int              # C: contraction shards; a team is 2C waves
    transposed: str          # Q^T / dO^T source: "tile" or "derived"
    q_prefetch: bool         # the next Q block's loads ride the back edge
    waves_per_eu: int        # 0: the compiler's occupancy
    addr_hoist: bool
    lpt_tile_order: bool
    fp_mode: str
    sched_strategy: str
    philox_width: int
    sm_scale: float

    @property
    def team_waves(self):
        return 2 * self.shards

    @property
    def block_size(self):
        return self.num_waves * WAVE

    @property
    def block_n(self):
        return MMA * (self.num_waves // self.team_waves)

    def gemms(self):
        """(role, dO staging, dV, dK). The role GEMM is S (A = Q, at LDS 0) or
        dP (A = dO, `dO staging`'s tile, same shape) over the wave's shard, one
        16-row sub-tile per call. dV and dK cover the wave's slice of the head
        dim. LDS: Q, [Q^T], dO, [dO^T], LSE and Delta, the exchange slots."""
        hd = self.head_dim
        role = flex_gemm.trait_ab(self.dtype,
                                  rows=self.block_m,
                                  width=hd,
                                  k=hd // self.shards,
                                  lds_base=0,
                                  threads=self.block_size)
        role = replace(role, out=MMA)
        dk = self._transposed(rows=role.a, lds_base=role.a.tile_elems)
        do_base = role.a.tile_elems + (dk.a.tile_elems if self.transposed == "tile" else 0)
        do_stage = flex_gemm.trait_ab(self.dtype,
                                      rows=self.block_m,
                                      width=hd,
                                      k=hd,
                                      lds_base=do_base,
                                      threads=self.block_size)
        dv = self._transposed(rows=do_stage.a, lds_base=do_base + do_stage.a.tile_elems)
        return role, do_stage, dv, dk

    def _transposed(self, *, rows, lds_base):
        own = self.head_dim // self.team_waves
        if self.transposed == "tile":
            return flex_gemm.trait_tb(self.dtype,
                                      rows=self.block_m,
                                      cols=self.head_dim,
                                      out=own,
                                      lds_base=lds_base,
                                      waves=self.num_waves)
        return flex_gemm.trait_tb(self.dtype, rows=self.block_m, cols=self.head_dim, out=own, derived_from=rows)

    @property
    def lds_elems(self):
        """(LSE/Delta base, exchange base, total), in 16-bit elements, each
        region 16-byte aligned."""
        _, do_stage, dv, _ = self.gemms()
        end = do_stage.a.lds_base + do_stage.a.tile_elems
        if self.transposed == "tile":
            end = dv.a.lds_base + dv.a.tile_elems
        rowq = (end + 7) // 8 * 8
        pds = (rowq + 4 * self.block_m + 7) // 8 * 8
        return rowq, pds, pds + self.num_waves * SLOT_F32 * 2


def dkdv_team_traits(meta, knobs):
    """The team body's traits for a resolved (meta, knobs) pair; asserts the
    knobs select this body."""
    hd = meta.block_dmodel
    c = knobs.contraction_shards
    assert knobs.split_head_dim, "split_head_dim off: the narrow body"
    assert hd == meta.block_dmodel_v, (
        f"the team's roles share one tile shape: head_dim == head_dim_v, got {hd} and {meta.block_dmodel_v}")
    assert c >= 1 and c & (c - 1) == 0, f"contraction_shards must be a power of two, got {c}"
    assert knobs.num_waves % (2 * c) == 0, f"num_waves {knobs.num_waves}: not a multiple of the {2 * c}-wave team"
    assert (hd // 16) % (2 * c) == 0, f"a {2 * c}-wave team needs head_dim / 16 divisible by {2 * c}"
    assert knobs.transposed_source in ("tile", "derived"), knobs.transposed_source
    assert knobs.q_prefetch_dist in (0, 1), knobs.q_prefetch_dist
    assert hd % 16 == 0 and hd > 0, hd
    assert knobs.block_m % MMA == 0 and knobs.block_m > 0, knobs.block_m
    assert meta.dtype_str in ("f16", "bf16"), meta.dtype_str
    assert not (meta.bias and meta.causal), "bias and causal are mutually exclusive, as in the forward"
    return DkdvTeamTraits(head_dim=hd,
                          padded=bool(meta.padded_head),
                          causal=bool(meta.causal_type),
                          bias=bool(meta.bias),
                          dropout=bool(meta.dropout),
                          dtype=meta.dtype_str,
                          block_m=knobs.block_m,
                          num_waves=knobs.num_waves,
                          shards=c,
                          transposed=knobs.transposed_source,
                          q_prefetch=knobs.q_prefetch_dist == 1,
                          waves_per_eu=knobs.waves_per_eu,
                          addr_hoist=bool(knobs.addr_hoist),
                          lpt_tile_order=bool(knobs.lpt_tile_order),
                          fp_mode=knobs.fp_mode,
                          sched_strategy=knobs.sched_strategy,
                          philox_width=knobs.philox_width,
                          sm_scale=1.0 / math.sqrt(hd) if meta.sm_scale is None else meta.sm_scale)


@flyc.jit
def _pick(cond, a, b):
    """`a` if `cond` else `b`, as the `scf.if` the hand-written kernel emitted."""
    return a if cond else b



def build_dkdv_team_module_primary(meta, knobs):
    """The team body's `@flyc.jit` launch and call interface
    (`host.make_bwd_dkdv_launch`, `dkdv.py`'s) for a resolved (meta, knobs) pair."""
    tr = dkdv_team_traits(meta, knobs)
    role_gemm, do_gemm, dv_gemm, dk_gemm = tr.gemms()
    tag = 'dkdv_team_' + flex_gemm.cache_tag(tr, flex_gemm, softmax_bwd, tensor_io, utils)
    elem = flex_gemm.elem_type(tr.dtype)
    block_m = tr.block_m
    block_n = tr.block_n
    shards = tr.shards
    team = tr.team_waves
    q_subtiles = block_m // MMA
    rowq_base, pds_base, lds_total = tr.lds_elems
    # The role's A tile: Q's for S, dO's (same shape and stride) for dP.
    dorm_off = do_gemm.a.lds_base - role_gemm.a.lds_base
    # Python objects the kernel captures: built here, not in the kernel, where
    # an assignment would make the AST rewriter treat them as loop state.
    fastmath = utils.FastMath(tr.fp_mode)
    philox = Philox(width=tr.philox_width)
    host_causal_type, causal_type = host.fwd_causal_types(meta.causal_type)

    @fx.struct
    class SharedStorage:
        qdo: fx.Array[elem, lds_total, 16]

    @flyc.kernel(known_block_size=[tr.block_size, 1, 1])
    def bwd_dkdv_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
    ):
        _ = tag                     # puts every traits field in the JIT cache key
        # ctx: the frozen traits plus the run-time state. `carried` crosses the
        # Q-block loop's back edge: the wave's dK^T, then dV^T accumulators.
        ctx = flex_gemm.Ctx(tr, carried=('dk', 'dv', 'pf') if tr.q_prefetch else ('dk', 'dv'))
        ctx.fastmath = fastmath
        ctx.elem = elem

        # ---- prelude (the order the ISA was tuned in) ----
        # Flat pointers; Q's and dO's as i64 too, for the transposed loads.
        q_ptr = utils.pointer_to_llvm_ptr(Q)
        q_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(Q)))
        do_ptr = utils.pointer_to_llvm_ptr(DO)
        do_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(DO)))
        if const_expr(tr.bias):
            # The bias is read by `global_load_tr_b128` (`softmax_bwd._bias_tr`).
            ctx.b_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(B)))
        dk_ptr = utils.pointer_to_llvm_ptr(DK)
        dv_ptr = utils.pointer_to_llvm_ptr(DV)
        l_ptr = utils.pointer_to_llvm_ptr(LSE)
        delta_ptr = utils.pointer_to_llvm_ptr(Delta)
        v8_type = Vec.make_type(8, elem)

        # Varlen: VarlenBits -> each side's length, row offset and batch;
        # scalar loads, once.
        z_i32 = fx.Int32(gpu.block_idx.z)
        seqlen_q_i32, q_row_off, q_batch = fmha.decode_addressing(varlen_bits,
                                                                  0,
                                                                  max_seqlen_q,
                                                                  seqinfo_q0,
                                                                  seqinfo_q1,
                                                                  z_i32)
        seqlen_k_i32, k_row_off, k_batch = fmha.decode_addressing(varlen_bits,
                                                                  8,
                                                                  max_seqlen_k,
                                                                  seqinfo_k0,
                                                                  seqinfo_k1,
                                                                  z_i32)
        lse_tokens = fmha.lse_token_pitch(varlen_bits, 0, max_seqlen_q, seqinfo_q0, seqinfo_q1, num_seqlens)
        seqlen_q_v = fx.Index(seqlen_q_i32)
        seqlen_k_v = fx.Index(seqlen_k_i32)

        # LDS: the Q/dO tiles, then LSE and Delta and the exchange slots as f32
        # (indexed in bytes from the shared pointer's 32-bit offset).
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_qdo = lds.qdo.ptr
        ctx.lds_byte_base = fx.as_ir_value(fx.ptrtoint(lds_qdo))
        ctx.rowq_byte0 = rowq_base * 2

        # A team owns 16 KV rows; within a wave, the lane's place in the WMMA
        # is the atom's (`flex_gemm.Lane`).
        tid, wave_id, lane, _, _ = utils.wave_lanes(WAVE)
        lanes = flex_gemm.Lane(tr.dtype, lane)

        # Grid (kv tile, head_k, batch), the KV tile fastest: a low KV tile is
        # visited by nearly every Q block under causal, a high one by few, so
        # a scheduling group gets mixed durations. LPT reverses the tile index.
        if const_expr(tr.lpt_tile_order):
            # Max_seqlen_k: the reversal permutes the grid, sized from it.
            _nkvt = (fx.Index(max_seqlen_k) + (block_n - 1)) // block_n
            kv_tile_idx = _nkvt - fx.Index(1) - fx.Index(gpu.block_idx.x)
        else:
            kv_tile_idx = fx.Index(gpu.block_idx.x)
        head_k = fx.Index(gpu.block_idx.y)
        start_k_i32 = fx.Int32(kv_tile_idx) * fx.Int32(block_n)
        start_k = fx.Index(start_k_i32)

        # Under varlen the grid's KV extent is Max_seqlen_k's, so whole blocks
        # land past a short sequence; their base is clamped (packed tensors).
        _alive = start_k_i32 < seqlen_k_i32
        _k_start_addr = fx.Index(start_k if _alive else fx.Index(0))

        # max(seqlen - 1, 0): fx.Index is unsigned, a bare - 1 wraps at 0.
        q_seq_last = fx.Index(common_utils.smax(seqlen_q_i32 - fx.Int32(1), fx.Int32(0)))
        k_seq_last = fx.Index(common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0)))

        # GQA: dK/dV sum over the query heads sharing this KV head.
        group_i32 = num_head_q // num_head_k

        # Strides: run-time BHSD triples.
        q_st = (fx.Index(stride_q_batch), fx.Index(stride_q_head), fx.Index(stride_q_seq))
        k_st = (fx.Index(stride_k_batch), fx.Index(stride_k_head), fx.Index(stride_k_seq))
        v_st = (fx.Index(stride_v_batch), fx.Index(stride_v_head), fx.Index(stride_v_seq))
        do_st = (fx.Index(stride_do_batch), fx.Index(stride_do_head), fx.Index(stride_do_seq))
        dk_st = (fx.Index(stride_dk_batch), fx.Index(stride_dk_head), fx.Index(stride_dk_seq))
        dv_st = (fx.Index(stride_dv_batch), fx.Index(stride_dv_head), fx.Index(stride_dv_seq))

        _q_batch_v = fx.Index(q_batch)
        _k_batch_v = fx.Index(k_batch)
        ctx.q_row_off = fx.Index(q_row_off)
        _k_row_off_v = fx.Index(k_row_off)
        ctx.sm_log2e = fastmath.mul(sm_scale, fx.Float32(softmax_bwd.LOG2E))

        # Padded head: a column is valid iff < hdim. Unpadded builds emit no masking.
        qk_cols = utils.HeadCols(hdim_qk, active=tr.padded, elem_dtype=elem)
        vo_cols = utils.HeadCols(hdim_vo, active=tr.padded, elem_dtype=elem)

        # dK, dV: this KV head's.
        _addr_kw_k = dict(seqlen_k=seqlen_k_v, seq_last=k_seq_last, hoist=tr.addr_hoist, clamp=True)
        dk_tbase, dk_toff, _ = utils.make_addr_pair(dk_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)
        dv_tbase, dv_toff, _ = utils.make_addr_pair(dv_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)

        kv_rows = fmha.MaskedAxis(seqlen_k_v)
        k_ap = utils.Aperture(qk_cols, rows=kv_rows)

        # wave -> (team, slot), slot -> (shard, role): the team owns 16 KV
        # rows; role 0 holds K and computes S, role 1 V and dP, over shard
        # slot // 2's 1/C of the contraction; the slot is also the wave's
        # 1/(2C) slice of dK and dV columns (its first output row, `_own_row0`).
        # The lane's KV row is its resident B row, its columns per k-step.
        team_of_wave = wave_id // fx.Index(team)
        _slot = wave_id % fx.Index(team)
        role = fx.Int32(_slot % fx.Index(2))
        _own_row0 = _slot * fx.Index(dk_gemm.out)
        kv_n, my_cols = flex_gemm.b_coords(role_gemm, lanes)
        kv_row_in_tile = team_of_wave * fx.Index(MMA) + kv_n[0]
        ctx.kv_row = start_k + kv_row_in_tile
        ctx.kv_row_i32 = start_k_i32 + fx.Int32(team_of_wave) * fx.Int32(MMA) + fx.Int32(kv_n[0])
        # The exchange: one slot per wave, this lane's 8 values at lane * 8.
        _pds_team = fx.Int32(team_of_wave) * fx.Int32(team * SLOT_F32) + fx.Int32(lane) * fx.Int32(8)
        _pds_mine = _pds_team + fx.Int32(_slot) * fx.Int32(SLOT_F32)
        _pds_theirs = _pds_team + (fx.Int32(1) - role) * fx.Int32(SLOT_F32)
        _role_lds_off = fx.Index(role) * fx.Index(dorm_off)
        # The shard's first contraction column; constant columns at C = 1.
        _shard_col0 = None
        if const_expr(shards > 1):
            _shard_col0 = (_slot // fx.Index(2)) * fx.Index(role_gemm.k)

        # The Index-typed row for the bound, once (an early i32 copy measured 6%).
        _kv_in, _kv_safe = k_ap.rows.gate(ctx.kv_row, kv_row_in_tile)

        # ---- the role's operand: K or V, chosen once, on plain values ----
        # A method call inside a ternary arm would make its object branch
        # state, and an !llvm.ptr cannot cross an scf.if: the pointer is
        # chosen as an i64 and rebuilt, the strides and column bound as values.
        _role0 = role == fx.Int32(0)
        _my_addr = fx.Int64(fx.ptrtoint(K)) if _role0 else fx.Int64(fx.ptrtoint(V))
        my_ptr = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(_my_addr)).result
        _my_st = tuple(_a if _role0 else _b for _a, _b in zip(k_st, v_st))
        my_tbase, my_toff, _ = utils.make_addr_pair(_my_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)
        my_tile_base = my_tbase(_k_start_addr)
        if const_expr(tr.padded):
            # V's columns end at hdim_vo, not hdim_qk: dO is live up to it.
            _my_hdim = fx.Int32(hdim_qk) if _role0 else fx.Int32(hdim_vo)
            my_ap = utils.Aperture(utils.HeadCols(_my_hdim, elem_dtype=elem), rows=kv_rows)
        else:
            my_ap = k_ap

        def fetch_my(row, col):
            return tensor_io.load_vec(my_ptr, my_tile_base, my_toff(row, col), 8, elem)

        # ---- Q and dO: staging plans (transposed: which 16x16 block a wave loads) ----
        if const_expr(tr.transposed == "tile"):
            qt_plan = gemm_load_plan(dk_gemm, lanes=lanes, wave=wave_id)
            dot_plan = gemm_load_plan(dv_gemm, lanes=lanes, wave=wave_id)
        q_plan = gemm_load_plan(role_gemm, tid)
        do_plan = gemm_load_plan(do_gemm, tid)

        # ---- the band, and the visited Q-block range ----
        if const_expr(tr.causal):
            # Resolved per sequence (causal sentinels, VarlenBits bit 18
            # `principal_diagonal_choice`); i32 throughout, bounds go negative.
            ctx.window_left, ctx.window_right = fmha.resolve_window(window_left,
                                                                    window_right,
                                                                    seqlen_q_i32,
                                                                    seqlen_k_i32,
                                                                    varlen_bits)
            _wl_i32, _wr_i32 = ctx.window_left, ctx.window_right
        else:
            # A window admitting everything: one decomposition serves both.
            _wide = common_utils.smax(seqlen_q_i32, seqlen_k_i32)
            _wl_i32, _wr_i32 = _wide, _wide

        # `decompose_causal_regions` transposed (axes, bounds and blocks
        # swapped): the runs are contiguous, so their union is the visited range.
        _regions = fmha.decompose_causal_regions(start_k_i32,
                                                 seqlen_k_i32,
                                                 seqlen_q_i32,
                                                 _wr_i32,
                                                 _wl_i32,
                                                 block_n,
                                                 block_m,
                                                 _alive)
        _n_blocks_i32 = _regions.n_left + _regions.n_full + _regions.n_right
        _first_row_i32 = _regions.left_col0
        # The range comes before the resident loads: a KV block no query row
        # sees (above the band when Sk > Sq, left of a window, an empty
        # sequence) loads neither K nor V, and stores its dK = dV = 0.
        _sees_q = _n_blocks_i32 > fx.Int32(0)
        # Clamped only against a zero divisor; with no block the loop has no trip.
        _nb_safe_i32 = common_utils.smax(_n_blocks_i32, fx.Int32(1))
        # The GQA group folds into the loop index: one division, one scf.for.
        _total_i32 = group_i32 * _n_blocks_i32

        # Resident B packs of the wave's shard; constant columns at C = 1.
        _my_in, _my_safe = flex_gemm.gate_live((_kv_in, _kv_safe), _sees_q)
        my_packs = flex_gemm.resident_row(role_gemm, my_ap, fetch_my, _my_in, _my_safe, my_cols, col0=_shard_col0)

        # Dropout: the Triton kernels' stream; the plane moves with the query head.
        if const_expr(tr.dropout):
            ctx.ph_seed = fmha.philox_seed_value(philox_seed_ptr)
            _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
            ctx.ph_stride = philox.grid_plane(_ph_off, fx.Int32(0), max_seqlen_q, max_seqlen_k)[1]
            ctx.philox = philox
            ctx.idropout_p = idropout_p
            ctx.dropout_scale = dropout_scale

        # ---- carried: the wave's dK^T and dV^T ----
        ctx.dk = [fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(dk_gemm.out_tiles)]
        ctx.dv = [fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(dv_gemm.out_tiles)]

        # The hooks' run-time values.
        ctx.seqlen_q = seqlen_q_i32
        ctx.seqlen_k = seqlen_k_i32
        # The Q rows of S's values in the sub-tile at `qs` (S's A rows), Int32:
        # global, and within the block (LSE, Delta in LDS).
        ctx.q_rows = lambda qs: flex_gemm.acc_coords(role_gemm, lanes, 0, ctx.q_row0 + fx.Int32(qs))[0]
        ctx.l_rows = lambda qs: flex_gemm.acc_coords(role_gemm, lanes, 0, fx.Int32(qs))[0]
        role_read = gemm_read_plan(role_gemm, lanes)
        dv_read = gemm_read_plan(dv_gemm, lanes)
        dk_read = gemm_read_plan(dk_gemm, lanes)
        pds_byte0 = pds_base * 2

        def exchange(mine, qt):
            """The team's S and dP of sub-tile `qt` from each wave's partial
            `mine`: write it to the wave's slot, barrier, read. Returns the
            `softmax_bwd.p_ds` operands."""
            if const_expr(qt > 0):
                # The previous sub-tile's reads of these slots must be done
                # before they are rewritten. Without this barrier (the old kernel)
                # it races at block_m 32 (two sub-tiles), which the policy never
                # picks for a team; at one sub-tile per block the block's
                # trailing barrier orders it.
                gpu.barrier()
            for si in range_constexpr(8):
                utils.lds_f32_store(ctx.lds_byte_base,
                                    pds_byte0,
                                    _pds_mine + fx.Int32(si),
                                    fx.Float32(Vec(mine)[si]))
            gpu.barrier()
            if const_expr(shards == 1):
                # The relay: the partner's slot. Every wave then holds both,
                # and picks S and dP by role (its own `mine` stays in VGPRs).
                other = [utils.lds_f32_load(ctx.lds_byte_base, pds_byte0, _pds_theirs + fx.Int32(si))
                         for si in range_constexpr(8)]

                def relayed(si):
                    mv = fx.Float32(Vec(mine)[si])
                    ov = fx.Float32(other[si])
                    return _pick(_role0, mv, ov), lambda: _pick(_role0, ov, mv)

                return relayed
            # The reduction: slot 2c + r, so the even slots sum to S, the odd
            # ones to dP; the own slot is read back, so every wave does the same.
            s_vals = []
            dp_vals = []
            for si in range_constexpr(8):
                s_sum = None
                dp_sum = None
                for c in range_constexpr(shards):
                    sv = utils.lds_f32_load(ctx.lds_byte_base, pds_byte0, _pds_team + fx.Int32(2 * c * SLOT_F32 + si))
                    dv = utils.lds_f32_load(ctx.lds_byte_base,
                                            pds_byte0,
                                            _pds_team + fx.Int32((2 * c + 1) * SLOT_F32 + si))
                    s_sum = sv if c == 0 else fastmath.add(s_sum, sv)
                    dp_sum = dv if c == 0 else fastmath.add(dp_sum, dv)
                s_vals.append(s_sum)
                dp_vals.append(dp_sum)

            def reduced(si):
                return fx.Float32(s_vals[si]), lambda: fx.Float32(dp_vals[si])

            return reduced

        # ---- one Q block of one query head; `group` and `block` are Int32 ----
        def q_head(group):
            return fx.Index(fx.Int32(head_k) * group_i32 + group)

        def q_reads(head_q):
            """Q's and dO's readers (row-major, transposed) and LSE/Delta's row
            addressing (a thunk) for this query head (uniform: SGPR arithmetic). Rows past
            seqlen_q are clamped by the address: LDS gets duplicates of a real
            row, and the P mask keeps them out."""
            _addr_kw_q = dict(seqlen_k=seqlen_q_v, seq_last=q_seq_last, hoist=tr.addr_hoist, clamp=True)
            _, _, q_addr = utils.make_addr_pair(q_st, head_q, _q_batch_v, ctx.q_row_off, **_addr_kw_q)
            _, _, do_addr = utils.make_addr_pair(do_st, head_q, _q_batch_v, ctx.q_row_off, **_addr_kw_q)
            fetch_q = utils.reader(q_addr, lambda b, o: tensor_io.load_vec(q_ptr, b, o, flex_gemm.VEC, elem))
            fetch_do = utils.reader(do_addr, lambda b, o: tensor_io.load_vec(do_ptr, b, o, flex_gemm.VEC, elem))
            fetch_qt = utils.reader(q_addr, lambda b, o: utils.global_load_tr_v8(q_ptr_i64, b, o, v8_type))
            fetch_dot = utils.reader(do_addr, lambda b, o: utils.global_load_tr_v8(do_ptr_i64, b, o, v8_type))
            rows = lambda: fmha.lse_row_addressing(varlen_bits,
                                                   _q_batch_v,
                                                   head_q,
                                                   num_head_q,
                                                   lse_tokens,
                                                   ctx.q_row_off)
            return fetch_q, fetch_do, fetch_qt, fetch_dot, rows

        # The prefetch's vectors per thread: Q, dO, [Q^T, dO^T]; then LSE, Delta.
        _pf_counts = [flex_gemm.n_load(role_gemm), flex_gemm.n_load(do_gemm)]
        if const_expr(tr.transposed == "tile"):
            _pf_counts += [flex_gemm.n_load(dk_gemm), flex_gemm.n_load(dv_gemm)]

        def load_block(group, block):
            """The Q block's global loads (`q_prefetch`), unguarded: they cross
            the back edge. `stage_block` stores them."""
            fetch_q, fetch_do, fetch_qt, fetch_dot, rows = q_reads(q_head(group))
            row0 = _first_row_i32 + block * fx.Int32(block_m)
            start = fx.Index(row0)
            vecs = gemm_prefetch(role_gemm, q_plan, qk_cols, fetch_q(start))
            vecs = vecs + gemm_prefetch(do_gemm, do_plan, vo_cols, fetch_do(start))
            if const_expr(tr.transposed == "tile"):
                vecs = vecs + gemm_prefetch(dk_gemm, qt_plan, qk_cols, fetch_qt(start))
                vecs = vecs + gemm_prefetch(dv_gemm, dot_plan, vo_cols, fetch_dot(start))
            return vecs + softmax_bwd.load_rows(l_ptr, delta_ptr, tid, row0, seqlen_q_i32, rows(), block_m=block_m)

        def stage_block(vecs):
            """`load_block`'s vectors -> LDS, where distance 0 stages them."""
            parts = []
            i = 0
            for n in _pf_counts:
                parts.append(vecs[i:i + n])
                i += n
            gemm_stage(role_gemm, q_plan, qk_cols, lds_qdo, parts[0], prefetched=True)
            gemm_stage(do_gemm, do_plan, vo_cols, lds_qdo, parts[1], prefetched=True)
            if const_expr(tr.transposed == "tile"):
                gemm_stage(dk_gemm, qt_plan, qk_cols, lds_qdo, parts[2], prefetched=True)
                gemm_stage(dv_gemm, dot_plan, vo_cols, lds_qdo, parts[3], prefetched=True)
            softmax_bwd.publish_rows(ctx.lds_byte_base, ctx.rowq_byte0, tid, vecs[i:], block_m=block_m)

        def iteration(group, block, next_group=None, next_block=None):
            head_q = q_head(group)
            ctx.q_row0 = _first_row_i32 + block * fx.Int32(block_m)
            _q_row_start = fx.Index(ctx.q_row0)
            if const_expr(tr.bias):
                ctx.b_head = fx.Index(z_i32) * fx.Index(stride_b_batch) + head_q * fx.Index(stride_b_head)
                ctx.stride_b_seq_q = stride_b_seq_q
            if const_expr(tr.dropout):
                # The (batch, query head) plane's first offset, taken per
                # element where the hand-written kernel computed it.
                ctx.ph_plane = lambda: philox.grid_plane(_ph_off,
                                                         fx.Int32(z_i32) * fx.Int32(num_head_q) + fx.Int32(head_q),
                                                         max_seqlen_q,
                                                         max_seqlen_k)[0]

            if const_expr(tr.q_prefetch):
                # This block's loads, issued one iteration ago -> LDS; then the
                # next block's, in flight over this one's GEMMs.
                stage_block(ctx.pf)
                gpu.barrier()
                ctx.pf = load_block(next_group, next_block)
            else:
                fetch_q, fetch_do, fetch_qt, fetch_dot, rows = q_reads(head_q)
                gemm_load_stage(role_gemm, q_plan, qk_cols, lds_qdo, fetch_q(_q_row_start))
                gemm_load_stage(do_gemm, do_plan, vo_cols, lds_qdo, fetch_do(_q_row_start))
                if const_expr(tr.transposed == "tile"):
                    gemm_stage(dk_gemm,
                               qt_plan,
                               qk_cols,
                               lds_qdo,
                               gemm_load(dk_gemm, qt_plan, qk_cols, fetch_qt(_q_row_start)))
                    gemm_stage(dv_gemm,
                               dot_plan,
                               vo_cols,
                               lds_qdo,
                               gemm_load(dv_gemm, dot_plan, vo_cols, fetch_dot(_q_row_start)))
                softmax_bwd.stage_rows(l_ptr,
                                       delta_ptr,
                                       ctx.lds_byte_base,
                                       ctx.rowq_byte0,
                                       tid,
                                       ctx.q_row0,
                                       seqlen_q_i32,
                                       rows(),
                                       block_m=block_m,
                                       block_size=tr.block_size)
                gpu.barrier()

            for qt in range_constexpr(q_subtiles):
                qs = qt * MMA
                # The role's partial S or dP of this sub-tile, then the team's
                # whole S and dP through the exchange.
                mine = gemm_ab_tile(role_gemm,
                                    role_read,
                                    lds_qdo,
                                    my_packs,
                                    row0=qs,
                                    col0=_shard_col0,
                                    lds_off=_role_lds_off)
                operands = exchange(mine, qt)
                p_vals, ds_vals = softmax_bwd.p_ds(ctx, qs, operands)
                p_pack, ds_pack = softmax_bwd.packs(ctx, p_vals, ds_vals)
                ctx.dv = gemm_tb_step(dv_gemm, dv_read, lds_qdo, p_pack, ctx.dv, k0=qs, row0=_own_row0)
                ctx.dk = gemm_tb_step(dk_gemm, dk_read, lds_qdo, ds_pack, ctx.dk, k0=qs, row0=_own_row0)
            # Every wave is done with this block before the next overwrites it.
            gpu.barrier()

        if const_expr(tr.q_prefetch):
            # The first block's loads, if a block is walked: block 0 of query
            # head 0 of the group.
            _live = fx.Index(fx.Int32(1) if _total_i32 > fx.Int32(0) else fx.Int32(0))
            _zeros = [Vec.filled(flex_gemm.VEC, 0.0, elem).ir_value() for _ in range(sum(_pf_counts))]
            _zeros += [fx.as_ir_value(fx.Float32(0.0)) for _ in range(2)]
            ctx.pf = ctx.first_tile(lambda: load_block(fx.Int32(0), fx.Int32(0)), _live, _zeros)
        ctx.restore(flex_gemm.run_q_blocks(ctx, iteration, _total_i32, _nb_safe_i32, tr.q_prefetch))

        # ---- epilogue: the wave's slices of dK * sm_scale and dV, live rows ----
        dk_base = dk_tbase(_k_start_addr)
        dv_base = dv_tbase(_k_start_addr)

        def write_dk(row, col, val):
            tensor_io.store_vec(dk_ptr, dk_base, dk_toff(row, col), val, elem)

        def write_dv(row, col, val):
            tensor_io.store_vec(dv_ptr, dv_base, dv_toff(row, col), val, elem)

        # dK^T's and dV^T's A rows from the wave's slice: each output tile's
        # first head-dim column.
        flex_gemm.store_kv_grads(fastmath,
                           ctx.dk,
                           ctx.dv,
                           ctx.kv_row_i32 < seqlen_k_i32,
                           sm_scale,
                           (utils.Aperture(qk_cols), write_dk),
                           (utils.Aperture(vo_cols), write_dv),
                           kv_row_in_tile,
                           [o[0] for o in flex_gemm.acc_coords(dk_gemm, lanes, 0, _own_row0)],
                           [o[0] for o in flex_gemm.acc_coords(dv_gemm, lanes, 0, _own_row0)],
                           elem=elem)

    @flyc.jit
    def launch_bwd_dkdv(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        varlen_bits: fx.Int32,
        batch_size: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        # Every sequence gets Max_seqlen_k's worth of KV tiles; short ones walk
        # zero Q blocks.
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_kv_tiles = (fx.Index(max_seqlen_k) + (block_n - 1)) // block_n
        launcher = bwd_dkdv_kernel(Q,
                                   K,
                                   V,
                                   B,
                                   DO,
                                   DK,
                                   DV,
                                   LSE,
                                   Delta,
                                   seqinfo_q0,
                                   seqinfo_q1,
                                   seqinfo_k0,
                                   seqinfo_k1,
                                   varlen_bits,
                                   num_seqlens,
                                   max_seqlen_q,
                                   max_seqlen_k,
                                   window_left,
                                   window_right,
                                   philox_seed_ptr,
                                   philox_offset1,
                                   philox_offset2,
                                   idropout_p,
                                   dropout_scale,
                                   num_head_q,
                                   num_head_k,
                                   hdim_qk,
                                   hdim_vo,
                                   sm_scale,
                                   stride_q_batch,
                                   stride_q_head,
                                   stride_q_seq,
                                   stride_k_batch,
                                   stride_k_head,
                                   stride_k_seq,
                                   stride_v_batch,
                                   stride_v_head,
                                   stride_v_seq,
                                   stride_do_batch,
                                   stride_do_head,
                                   stride_do_seq,
                                   stride_dk_batch,
                                   stride_dk_head,
                                   stride_dk_seq,
                                   stride_dv_batch,
                                   stride_dv_head,
                                   stride_dv_seq,
                                   stride_b_batch,
                                   stride_b_head,
                                   stride_b_seq_q,
                                   value_attrs=fmha.kernel_attrs(tr.block_size,
                                                                 waves_per_eu=tr.waves_per_eu,
                                                                 sched_strategy=tr.sched_strategy))
        launcher.launch(grid=(num_kv_tiles, fx.Index(num_head_k), nseq_idx),
                        block=(tr.block_size, 1, 1),
                        stream=stream)

    return host.make_bwd_dkdv_launch(launch_bwd_dkdv,
                                     causal_type=causal_type,
                                     host_causal_type=host_causal_type,
                                     bias_type=1 if tr.bias else 0,
                                     dropout=tr.dropout,
                                     padded_head=tr.padded,
                                     sm_scale=tr.sm_scale)

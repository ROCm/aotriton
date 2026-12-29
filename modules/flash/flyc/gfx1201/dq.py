# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attention backward dQ for gfx1201, FlyDSL: one body for every head dim of the
ladder (16-512) on `flex_gemm` and the `softmax_dq` hooks.

    dQ = sm_scale * dS.K,  dS = P * (dP - delta),  dP = dO.V^T,  P = exp2(S * c - lse2)

Three GEMMs per KV tile on 16x16x16 WMMAs, Q and dO resident in VGPRs:

    S^T  = K.Q^T     over the head dim; A = K, row-major in LDS (`RowA`)
    dP^T = V.dO^T    over the head dim; A = V, row-major in LDS (`RowA`)
    dQ^T += K^T.dS^T over the tile; A = K^T, derived from the K tile on read
                     (`DerivedA`), or the knob arm `kt_lds_layout='transposed'`:
                     a second copy loaded by `global_load_tr_b128` (`TrLoadA`)

S^T's and dP^T's accumulators are dS^T's operand layout, and dQ^T's is the
forward's O layout: no lane exchange anywhere.

    iteration j:  barrier
                  K(j), V(j) -> LDS            [K^T(j) -> LDS]
                  barrier
                  S(j), dP(j)                  [shards: S + dP summed across them]
                  P, dropout on dP, dS         [dB = dS]
                  dQ += K^T(j).dS(j)

Distance 0: each tile is loaded and stored under one guard. `kv_prefetch_dist=1`
carries K(j+1), V(j+1) in VGPRs across the back edge instead, issued right
after tile j is stored (the policy picks it at head dim 192 only).
`bias_prefetch_dist=1` carries a bias build's B(j+1) the same way, issued
first thing in tile j (`softmax_dq.bias_prefetch`; the policy picks it at
48-128 and 256-512).

One body, not narrow + sharded. Head-dim shards (256-512: `shards` waves
share a Q row sub-tile, each owning a slice of the head dim) change two things
only: a column offset, which one value carries for all three GEMMs and the
store (the S/dP contraction axis is dQ's output axis), and the S + dP reduction,
which is a hook slot between the GEMMs and the softmax (`softmax_dq.reduce`).
The schedule, staging and hooks are the same, so two bodies would be one body
twice. (gfx942 split its dQ because the wide body's schedule differs.)

On FlyDSL's layout API (`flex_gemm`): the lane's place in the WMMA (its Q row,
its columns of Q, dO, S, dP and dQ) comes from coordinate partitions; the K, V
and K^T operand reads and the WMMAs are tiled copies and `fx.gemm` (K^T
derived from the K tile: a tiled copy on the tile's transposed view; under
`kt_lds_layout='transposed'` its LDS store is the A copy run backwards); the
scores' columns reach the hooks as `ctx.s_cols`. Hand-written: the shards'
S + dP reduction through LDS (`utils.reduce_s_across_shards`: a per-value
scratch exchange in a fixed summation order, no WMMA layout in it), the LSE
and delta loads, global loads and the schedule.

The dQ kernel's only body, hence its entry (`build_dq_module_primary`) and
`knobs.FLYC_SOURCE`. It takes every knob of `BwdDqKnobs`: `num_waves`,
`shards`, `block_n`, `kv_addr_hoist`, `sched_strategy`, `fp_mode`,
`lpt_tile_order`, `flat_work_group_size`, `kt_lds_layout`, `kv_prefetch_dist`,
`tile_fastest_kv_bytes` (the grid order), and a bias build's
`bias_prefetch_dist` and `db_nontemporal`, and a padded build's
`zero_dq_slack` (0 in dQ's slack columns under the transposed K^T).
"""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import Vector as Vec

import fmha_utils as fmha
import flyc_polyfill as common_utils
from philox import Philox

from . import flex_gemm
from . import host
from . import softmax
from . import softmax_dq
from . import tensor_io
from . import utils
from .flex_gemm import (
    gemm_load,
    gemm_load_plan,
    gemm_load_stage,
    gemm_prefetch,
    gemm_read_plan,
    gemm_stage,
    gemm_stream,
    gemm_stream_plain,
)

KERNEL_NAME = "fmha_bwd_dq_gfx1201_kernel"
WAVE = flex_gemm.WAVE
MMA = flex_gemm.MMA
LDS_BYTES = 65536


@dataclass(frozen=True)
class DqTraits:
    """Everything one build fixes. Frozen Python values; the GEMMs derive from it."""
    head_dim: int            # BLOCK_DMODEL: one tile serves QK and V/O
    padded: bool
    causal: bool             # a band (causal types 1-3: the kernel sees 3)
    bias: bool
    dropout: bool
    dtype: str
    block_n: int
    num_waves: int
    shards: int              # waves sharing a Q row sub-tile, a head-dim slice each
    block_size: int
    kt_transposed: bool      # K^T loaded transposed (knob arm) or derived from K
    kv_prefetch_dist: int    # 0, or 1 (knob arm): K/V(j+1) carried across the back edge
    bias_prefetch: bool      # a bias build's B(j+1) carried across the back edge
    db_nontemporal: bool     # dB's v8 stores non-temporal
    zero_dq_slack: bool      # padded, transposed K^T: its rows past hdim zeroed (dQ's slack 0)
    kv_addr_hoist: bool
    lpt_tile_order: bool
    tile_fastest_kv_bytes: int  # renumber the grid tile-fastest past this much K/V (`utils.kv_over`)
    fp_mode: str
    sched_strategy: str
    philox_width: int
    sm_scale: float
    q_heads: int             # GQA head packing: query heads per block, `head_rows` rows each

    @property
    def slice(self):
        """Head-dim columns a wave owns: its contraction in S and dP, its dQ columns."""
        return self.head_dim // self.shards

    @property
    def block_m(self):
        return MMA * (self.num_waves // self.shards)

    @property
    def head_rows(self):
        """Q rows per head: the row tile the grid, the KV regions and the masks see."""
        return self.block_m // self.q_heads

    @property
    def tiles_per_head(self):
        """Q row sub-tiles (of `shards` waves each) per head."""
        return self.num_waves // self.shards // self.q_heads

    def gemms(self):
        """(S, dP, dQ): K at LDS 0, V after it, then K^T if loaded transposed."""
        s = flex_gemm.trait_ab(self.dtype,
                               rows=self.block_n,
                               width=self.head_dim,
                               k=self.slice,
                               lds_base=0,
                               threads=self.block_size)
        dp = flex_gemm.trait_ab(self.dtype,
                                rows=self.block_n,
                                width=self.head_dim,
                                k=self.slice,
                                lds_base=s.a.tile_elems,
                                threads=self.block_size)
        if self.kt_transposed:
            dq = flex_gemm.trait_tb(self.dtype,
                                    rows=self.block_n,
                                    cols=self.head_dim,
                                    out=self.slice,
                                    lds_base=dp.a.lds_base + dp.a.tile_elems,
                                    waves=self.num_waves)
        else:
            dq = flex_gemm.trait_tb(self.dtype,
                                    rows=self.block_n,
                                    cols=self.head_dim,
                                    out=self.slice,
                                    derived_from=s.a)
        return s, dp, dq

    def reduction(self):
        """(f32 per wave, aliases V, byte offset, LDS elements of its own): the
        shards' S + dP scratch, one private slot per wave. It aliases V's tile
        when it fits (V is dead after the dP GEMM; K is not), at the price of a
        barrier before it."""
        s, dp, dq = self.gemms()
        f32_per_wave = 2 * (self.block_n // MMA) * 8 * WAVE
        total = self.num_waves * f32_per_wave
        aliases_v = self.shards == 1 or total * 4 <= dp.a.tile_elems * 2
        end = dp.a.lds_base + dp.a.tile_elems + (dq.a.tile_elems if self.kt_transposed else 0)
        own = 0 if aliases_v else (total * 4 + 1) // 2
        byte0 = (dp.a.lds_base if aliases_v else end) * 2
        return f32_per_wave, aliases_v, byte0, own

    @property
    def lds_elems(self):
        s, dp, dq = self.gemms()
        end = dp.a.lds_base + dp.a.tile_elems + (dq.a.tile_elems if self.kt_transposed else 0)
        return end + self.reduction()[3]


def dq_traits(meta, knobs):
    """The body's traits for a resolved (meta, knobs) pair."""
    hd = meta.block_dmodel
    shards = knobs.shards
    num_waves = knobs.num_waves
    block_n = knobs.block_n
    assert hd % 16 == 0 and 16 <= hd <= 512, f"dQ serves head dims 16-512 in steps of 16, got {hd}"
    assert meta.dtype_str in ("f16", "bf16"), meta.dtype_str
    assert block_n in (16, 32), f"dQ supports BLOCK_N 16 or 32, got {block_n}"
    # A slice that is not a multiple of 16 would silently drop part of the
    # contraction.
    assert num_waves % shards == 0, f"num_waves ({num_waves}) must be a multiple of shards ({shards})"
    assert hd % shards == 0 and (hd // shards) % MMA == 0, (hd, shards)
    assert knobs.block_m == MMA * (num_waves // shards), (knobs.block_m, num_waves, shards)
    assert knobs.kt_lds_layout in ("scalar", "transposed"), knobs.kt_lds_layout
    assert knobs.kv_prefetch_dist in (0, 1), knobs.kv_prefetch_dist
    assert knobs.bias_prefetch_dist in (0, 1), knobs.bias_prefetch_dist
    q_heads = knobs.q_heads_per_block
    assert q_heads >= 1 and q_heads & (q_heads - 1) == 0 and (num_waves // shards) % q_heads == 0, (
        f"q_heads_per_block {q_heads} must be a power of two dividing the {num_waves // shards} Q row sub-tiles")
    block_size = knobs.flat_work_group_size or num_waves * WAVE
    assert block_size == num_waves * WAVE, f"flat_work_group_size {block_size} contradicts {num_waves} waves"
    assert not (meta.bias and meta.causal), "bias and causal are mutually exclusive, as in the forward"
    sm_scale = 1.0 / math.sqrt(hd) if meta.sm_scale is None else meta.sm_scale
    tr = DqTraits(head_dim=hd,
                  padded=bool(meta.padded_head),
                  causal=meta.causal,
                  bias=bool(meta.bias),
                  dropout=bool(meta.dropout),
                  dtype=meta.dtype_str,
                  block_n=block_n,
                  num_waves=num_waves,
                  shards=shards,
                  block_size=block_size,
                  kt_transposed=knobs.kt_lds_layout == "transposed",
                  kv_prefetch_dist=knobs.kv_prefetch_dist,
                  bias_prefetch=bool(meta.bias) and knobs.bias_prefetch_dist == 1,
                  db_nontemporal=bool(meta.bias) and bool(knobs.db_nontemporal),
                  # The derived K^T zeroes K's slack itself (`gemm_load`).
                  zero_dq_slack=(bool(meta.padded_head)
                                 and knobs.kt_lds_layout == "transposed"
                                 and bool(knobs.zero_dq_slack)),
                  kv_addr_hoist=bool(knobs.kv_addr_hoist),
                  lpt_tile_order=bool(meta.causal and knobs.lpt_tile_order),
                  tile_fastest_kv_bytes=knobs.tile_fastest_kv_bytes,
                  fp_mode=knobs.fp_mode,
                  sched_strategy="" if knobs.sched_strategy is None else knobs.sched_strategy,
                  philox_width=knobs.philox_width,
                  sm_scale=sm_scale,
                  q_heads=q_heads)
    assert tr.lds_elems * 2 <= LDS_BYTES, (f"LDS tile is {tr.lds_elems * 2} B, over the 64 KiB workgroup cap "
                                           f"(head dim {hd}, BLOCK_N {block_n}, {num_waves} waves, "
                                           f"{shards} shards, kt_lds_layout {knobs.kt_lds_layout!r})")
    return tr



def build_dq_module_primary(meta, knobs):
    """The dQ kernel's `@flyc.jit` launch and call interface (`host.make_dq_launch`)
    for a resolved (meta, knobs) pair."""
    tr = dq_traits(meta, knobs)
    sg, dpg, dqg = tr.gemms()
    red_f32_per_wave, red_aliases_v, red_byte0, _ = tr.reduction()
    tag = 'dq_' + flex_gemm.cache_tag(tr, flex_gemm, softmax, softmax_dq, tensor_io, utils)
    elem = flex_gemm.elem_type(tr.dtype)
    block_n = tr.block_n
    block_m = tr.block_m
    head_rows = tr.head_rows
    shards = tr.shards
    lds_elems = tr.lds_elems
    # Python objects the kernel captures: built here, not in the kernel, where
    # an assignment would make the AST rewriter treat them as loop state.
    fastmath = utils.FastMath(tr.fp_mode)
    philox = Philox(width=tr.philox_width)
    host_causal_type, causal_type = host.fwd_causal_types(meta.causal_type)
    carried = ('dq', 'k_regs', 'v_regs') if tr.kv_prefetch_dist else ('dq',)
    # The bias prefetch carries the next tile's bias too (`softmax_dq.bias_prefetch`).
    carried = carried + (('b_regs',) if tr.bias_prefetch else ())

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem, lds_elems, 16]

    @flyc.kernel(known_block_size=[tr.block_size, 1, 1])
    def bwd_dq_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        DO: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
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
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
    ):
        _ = tag                     # puts every traits field in the JIT cache key
        # ctx: the frozen traits plus the run-time state. `carried` crosses the
        # tile loop's back edge: the dQ accumulators, then (prefetch arm) the
        # loaded K(j+1) and V(j+1) vectors, and a bias build's B(j+1).
        ctx = flex_gemm.Ctx(tr, carried=carried)
        ctx.fastmath = fastmath
        ctx.elem = elem

        # ---- prelude (the order the ISA was tuned in) ----
        # Flat pointers; K's as an i64 for the transposed-load arm.
        q_ptr = utils.pointer_to_llvm_ptr(Q)
        k_ptr = utils.pointer_to_llvm_ptr(K)
        v_ptr = utils.pointer_to_llvm_ptr(V)
        do_ptr = utils.pointer_to_llvm_ptr(DO)
        dq_ptr = utils.pointer_to_llvm_ptr(DQ)
        k_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(K)))
        v8_type = Vec.make_type(8, elem)

        # Varlen: VarlenBits -> each side's length, row offset and batch (the
        # only place the layout is examined); scalar loads, once.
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
        seqlen_k_v = fx.Index(seqlen_k_i32)

        # LDS: K(j) row-major at 0, V(j) after it, [K^T(j)], [the shards' own
        # reduction scratch]; its f32 view goes through the byte offset.
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr
        lds_byte_base = fx.as_ir_value(fx.ptrtoint(lds_kv))

        # Lane geometry: wave = (Q row sub-tile, shard); within it, the lane's
        # place in the WMMA is the atom's (`flex_gemm.Lane`).
        tid, wave_id, lane, _, _ = utils.wave_lanes(WAVE)
        lanes = flex_gemm.Lane(tr.dtype, lane)
        q_tile_in_block = wave_id // shards
        shard_id = wave_id % shards
        if const_expr(tr.q_heads > 1):
            # GQA head packing: Q row sub-tile t serves head slot t //
            # tiles_per_head of the block's heads (head-major), its rows from
            # (t % tiles_per_head) * 16 of that head's row tile. The slot is
            # wave-uniform: readfirstlane keeps the head's addresses scalar.
            _slot = rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(q_tile_in_block // tr.tiles_per_head))
            head_slot = fx.Index(fx.Int32(_slot))
            wave_q_offset = (q_tile_in_block % tr.tiles_per_head) * MMA
        else:
            wave_q_offset = q_tile_in_block * MMA
        # The wave's head-dim slice: S's and dP's contraction columns (Q, dO,
        # K, V) and dQ's output columns (K^T, the store) alike.
        shard_off = shard_id * fx.Index(tr.slice)

        # Grid (head, q tile, batch), head fastest; renumbered so consecutive
        # blocks are q tiles of one head, which share its K and V in the cache,
        # where those outgrow it (`tile_fastest_kv_bytes`). LPT reverses the
        # tile index: costly causal tiles first.
        _renumber = utils.kv_over(tr.tile_fastest_kv_bytes,
                                  num_head_k,
                                  max_seqlen_k,
                                  2 * tr.head_dim * 2)
        if const_expr(tr.q_heads > 1):
            # The grid's head axis counts groups of q_heads heads (of one KV
            # head: the host checks that the GQA ratio is a multiple), and its
            # tiles are head_rows rows of each.
            _head_grp, q_tile_idx = utils.grid_q_tile(fx.Int32(num_head_q) >> fx.Int32(tr.q_heads.bit_length() - 1),
                                                      max_seqlen_q,
                                                      head_rows,
                                                      lpt=tr.lpt_tile_order,
                                                      renumber=_renumber)
            _head0 = _head_grp * tr.q_heads
            head_q = _head0 + head_slot
        else:
            head_q, q_tile_idx = utils.grid_q_tile(num_head_q,
                                                   max_seqlen_q,
                                                   block_m,
                                                   lpt=tr.lpt_tile_order,
                                                   renumber=_renumber)
        start_q = q_tile_idx * head_rows

        # Under varlen the grid's Q extent is Max_seqlen_q's, so whole blocks
        # land past a short sequence. Their Q base is clamped too: it folds into
        # the 64-bit base, past the allocation for a packed tensor.
        _alive = fx.Int32(start_q) < seqlen_q_i32
        _q_start_addr = fx.Index(start_q if _alive else fx.Index(0))

        # GQA: query heads share a KV head in groups of num_head_q / num_head_k.
        if const_expr(tr.q_heads > 1):
            # From the block's first head: block-uniform, as the K/V tiles are.
            head_k = _head0 // (fx.Index(num_head_q) // fx.Index(num_head_k))
        else:
            head_k = head_q // (fx.Index(num_head_q) // fx.Index(num_head_k))

        # K's and V's cooperative-load plans: this thread's first (row, column).
        k_load_plan = gemm_load_plan(sg, tid)
        v_load_plan = gemm_load_plan(dpg, tid)

        # max(seqlen_k - 1, 0): fx.Index is unsigned, a bare - 1 wraps at 0.
        _slast_i32 = common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))
        seq_last = fx.Index(_slast_i32)

        # Strides: run-time BHSD triples, one per tensor.
        q_st = (fx.Index(stride_q_batch), fx.Index(stride_q_head), fx.Index(stride_q_seq))
        k_st = (fx.Index(stride_k_batch), fx.Index(stride_k_head), fx.Index(stride_k_seq))
        v_st = (fx.Index(stride_v_batch), fx.Index(stride_v_head), fx.Index(stride_v_seq))
        do_st = (fx.Index(stride_do_batch), fx.Index(stride_do_head), fx.Index(stride_do_seq))
        dq_st = (fx.Index(stride_dq_batch), fx.Index(stride_dq_head), fx.Index(stride_dq_seq))
        ctx.sm_log2e = fastmath.mul(sm_scale, fx.Float32(softmax_dq.LOG2E))

        # Q, dO and dQ are indexed by the query head, K and V by their KV head.
        _q_batch_v = fx.Index(q_batch)
        _k_batch_v = fx.Index(k_batch)
        _q_row_off_v = fx.Index(q_row_off)
        _k_row_off_v = fx.Index(k_row_off)

        # Address builders, 64-bit uniform base + divergent offset. A KV row past
        # seqlen_k is clamped in bounds (its scores are masked; the clamp is
        # unconditional here).
        _addr_kw = dict(seqlen_k=seqlen_k_v, seq_last=seq_last, hoist=tr.kv_addr_hoist, clamp=True)
        q_tbase, q_toff, _ = utils.make_addr_pair(q_st, head_q, _q_batch_v, _q_row_off_v, **_addr_kw)
        do_tbase, do_toff, _ = utils.make_addr_pair(do_st, head_q, _q_batch_v, _q_row_off_v, **_addr_kw)
        dq_tbase, dq_toff, _ = utils.make_addr_pair(dq_st, head_q, _q_batch_v, _q_row_off_v, **_addr_kw)
        _, _, k_addr = utils.make_addr_pair(k_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw)
        _, _, v_addr = utils.make_addr_pair(v_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw)

        # Padded head: a column is valid iff < hdim (QK columns: hdim_qk; V/O:
        # hdim_vo). Unpadded builds emit no masking.
        qk_cols = utils.HeadCols(hdim_qk, active=tr.padded, elem_dtype=elem)
        vo_cols = utils.HeadCols(hdim_vo, active=tr.padded, elem_dtype=elem)

        # K^T's transposed-load plan (knob arm): which 16x16 block each wave loads.
        if const_expr(tr.kt_transposed):
            kt_load_plan = gemm_load_plan(dqg, lanes=lanes, wave=wave_id)

        # How K, V and K^T are read: their address split and load instruction,
        # `start -> (row, col) -> vector`.
        fetch_k = utils.reader(k_addr, lambda b, o: tensor_io.load_vec(k_ptr, b, o, flex_gemm.VEC, elem))
        fetch_v = utils.reader(v_addr, lambda b, o: tensor_io.load_vec(v_ptr, b, o, flex_gemm.VEC, elem))
        fetch_kt = utils.reader(k_addr, lambda b, o: utils.global_load_tr_v8(k_ptr_i64, b, o, v8_type))

        # The band, resolved per sequence (causal sentinels, VarlenBits bit 18
        # `principal_diagonal_choice`); i32 throughout, bounds go negative.
        if const_expr(tr.causal):
            ctx.window_left, ctx.window_right = fmha.resolve_window(window_left,
                                                                    window_right,
                                                                    seqlen_q_i32,
                                                                    seqlen_k_i32,
                                                                    varlen_bits)

        # ---- KV regions: masks only in the masked loop ----
        # Banded: [left-masked][full][right-masked], cut from one visited range.
        # Otherwise: full tiles, then the ragged tail. A dead block walks none.
        # They come before Q: a block that sees no key (a causal or windowed
        # block above the band when Sq > Sk, an empty sequence) loads no Q,
        # dO, LSE or Delta, and stores its dQ = 0.
        if const_expr(tr.causal):
            _r = fmha.decompose_causal_regions(start_q,
                                               seqlen_q_i32,
                                               seqlen_k_i32,
                                               ctx.window_left,
                                               ctx.window_right,
                                               head_rows,
                                               block_n,
                                               _alive)
            regions = flex_gemm.KvRegions.band(_r, fx.Index(_r.n_left + _r.n_right))
            _kv_tiles_i32 = _r.n_full + _r.n_left + _r.n_right
        else:
            _full_end = (seqlen_k_v // fx.Index(block_n)) * fx.Index(block_n)
            _kv_upper = fx.Index(((seqlen_k_v + fx.Index(block_n - 1)) // fx.Index(block_n)) * fx.Index(block_n))
            _full_end = fx.Index(_full_end if _alive else fx.Index(0))
            _kv_upper = fx.Index(_kv_upper if _alive else fx.Index(0))
            regions = flex_gemm.KvRegions.tail(_full_end, _kv_upper)
            _kv_tiles_i32 = fx.Int32(_kv_upper)
        _sees_kv = _kv_tiles_i32 > fx.Int32(0)

        # ---- Q and dO: resident B packs of the wave's slice, one Q row a lane ----
        # The lane's Q row and its columns per k-step (dO's are the same).
        q_n, q_k = flex_gemm.b_coords(sg, lanes)
        q_row = start_q + wave_q_offset + q_n[0]
        q_row_i32 = fx.Int32(q_row)
        # Rows within the tile: the 64-bit offset stays small.
        q_row_in_tile = wave_q_offset + q_n[0]
        q_rows_axis = fmha.MaskedAxis(fx.Index(seqlen_q_i32))
        q_ap = utils.Aperture(qk_cols, rows=q_rows_axis)
        do_ap = utils.Aperture(vo_cols, rows=q_rows_axis)
        q_tile_base = q_tbase(_q_start_addr)
        do_tile_base = do_tbase(_q_start_addr)

        def fetch_q(row, col):
            return tensor_io.load_vec(q_ptr, q_tile_base, q_toff(row, col), 8, elem)

        def fetch_do(row, col):
            return tensor_io.load_vec(do_ptr, do_tile_base, do_toff(row, col), 8, elem)

        # The row gate, once per row: Q and dO share it, and the bias rows need it.
        _q_gate = q_ap.rows.gate(q_row, q_row_in_tile)
        _q_in = _q_gate[0]
        # The loads' gate: none in a block that sees no key.
        _q_load_gate = flex_gemm.gate_live(_q_gate, _sees_kv)

        # Bias and dB (Z, Hq, Max_seqlen_q, Max_seqlen_k), the BHSS contract:
        # slot z is the grid's sequence index, and the row (clamped: a dead row
        # still runs the loads) and the columns are local to the sequence. One
        # row per lane. dB is wanted iff its strides are not all zero (a null DB).
        if const_expr(tr.bias):
            _bq = fx.Index(q_row) if _q_in else fx.Index(0)
            _seq_v = fx.Index(z_i32)
            ctx.b_ptr = utils.pointer_to_llvm_ptr(B)
            ctx.b_row = (_seq_v * fx.Index(stride_b_batch)
                         + head_q * fx.Index(stride_b_head)
                         + _bq * fx.Index(stride_b_seq_q))
            ctx.db_row = (_seq_v * fx.Index(stride_db_batch)
                          + head_q * fx.Index(stride_db_head)
                          + _bq * fx.Index(stride_db_seq_q))
            ctx.db_ptr = utils.pointer_to_llvm_ptr(DB)
            ctx.store_db = ((fx.Int64(stride_db_batch) != fx.Int64(0))
                            | (fx.Int64(stride_db_head) != fx.Int64(0))
                            | (fx.Int64(stride_db_seq_q) != fx.Int64(0)))
        q_packs, _ = flex_gemm.resident_packs(sg,
                                        q_ap,
                                        fetch_q,
                                        None,
                                        None,
                                        q_k,
                                        col0=shard_off,
                                        gates=[_q_load_gate])
        do_packs, _ = flex_gemm.resident_packs(dpg,
                                         do_ap,
                                         fetch_do,
                                         None,
                                         None,
                                         q_k,
                                         col0=shard_off,
                                         gates=[_q_load_gate])

        # ---- LSE and delta, one scalar per Q row (the LSE layout) ----
        # The token is clamped in bounds (a trailing empty sequence puts row_off
        # at the tensor's end); a row past seqlen_q reads 0 instead.
        _lse_tok = common_utils.smin(q_row_off + q_row_i32, lse_tokens - fx.Int32(1))
        _tok_row = fx.Index(common_utils.smax(_lse_tok, fx.Int32(0)))
        _lse_off, _ = fmha.lse_row_addressing(varlen_bits, _q_batch_v, head_q, num_head_q, lse_tokens, _tok_row)
        ctx.lse2, ctx.delta = softmax_dq.lse_delta(fastmath, LSE, Delta, _lse_off, _q_load_gate[0])

        # Dropout: the Triton kernels' stream; this block's plane (philox.py).
        if const_expr(tr.dropout):
            _off_zh = fx.Int32(z_i32) * fx.Int32(num_head_q) + fx.Int32(head_q)
            ctx.ph_seed = fmha.philox_seed_value(philox_seed_ptr)
            _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
            ctx.ph_base, ctx.ph_stride = philox.grid_plane(_ph_off, _off_zh, max_seqlen_q, max_seqlen_k)
            ctx.philox = philox
            ctx.idropout_p = idropout_p
            ctx.dropout_scale = dropout_scale

        # Hook constants; the hooks read the rest from ctx.
        ctx.c_neg_inf = fx.Float32(float("-inf"))
        sm_scale_v = Vec.from_elements([sm_scale], fx.Float32).broadcast_to(8).ir_value()
        # The KV column of each S value in the tile at `kv` (S^T's A rows),
        # flattened, in kv's type; emitted where the hooks ask.
        ctx.s_cols = lambda qt, kv: [c for o in flex_gemm.acc_coords(sg, lanes, qt, kv) for c in o]
        ctx.seqlen_k = seqlen_k_i32
        ctx.q_row = q_row
        ctx.q_row_i32s = [q_row_i32]
        ctx.q_in = _q_in

        ctx.dq = [fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(dqg.out_tiles)]

        # ---- prologue (prefetch arm, bias): the first walked tile's K and V,
        # and B, -> VGPRs ----
        if const_expr(tr.kv_prefetch_dist or tr.bias_prefetch):
            _live = fx.Index(fx.Int32(1) if _sees_kv else fx.Int32(0))
            # The first tile walked: with no full tiles the masked run goes first.
            if const_expr(tr.causal):
                _first_col = fx.Index(_r.full_col0 if _r.n_full > fx.Int32(0) else _r.masked_col0)
            else:
                _first_col = fx.Index(0)
        if const_expr(tr.bias_prefetch):
            ctx.b_regs = softmax_dq.bias_first(ctx, _first_col, _live, sg, elem)
        if const_expr(tr.kv_prefetch_dist):
            _nk = flex_gemm.n_load(sg)
            _zeros = [Vec.filled(flex_gemm.VEC, 0.0, elem).ir_value() for _ in range(_nk + flex_gemm.n_load(dpg))]

            # V's columns past the head dim are zeroed like K's: dP = dO.V^T
            # contracts over the head dim, so V's slack meets dO's.
            def load_first():
                return (gemm_prefetch(sg, k_load_plan, qk_cols, fetch_k(_first_col))
                        + gemm_prefetch(dpg, v_load_plan, vo_cols, fetch_v(_first_col)))

            _first = ctx.first_tile(load_first, _live, _zeros)
            ctx.k_regs = _first[:_nk]
            ctx.v_regs = _first[_nk:]

        # The shards' S + dP reduction through LDS. Aliasing V's tile, it waits
        # for every wave to be past its dP reads first.
        def reduce_sdp(accs):
            if const_expr(red_aliases_v):
                gpu.barrier()
            return utils.reduce_s_across_shards(accs,
                                                lds_byte_base=lds_byte_base,
                                                byte0=red_byte0,
                                                wave_id=wave_id,
                                                lane=lane,
                                                shard_id=shard_id,
                                                q_tile_in_block=q_tile_in_block,
                                                num_shards=shards,
                                                f32_per_wave=red_f32_per_wave,
                                                warp_size=WAVE,
                                                fastmath=fastmath,
                                                # 2 shards: `reassoc` would let a shard
                                                # fold its own partial into dP - delta
                                                in_order_pair=True)

        if const_expr(shards > 1):
            ctx.reduce_sdp = reduce_sdp

        kv_read_plan = gemm_read_plan(sg, lanes)
        kt_read_plan = gemm_read_plan(dqg, lanes)

        # ---- one KV tile: `masked` (trace time) emits the masks; `kv_next` is
        # the tile the prefetch fetches (None: the adjacent one) ----
        def iteration(kv_start, masked, kv_next):
            if const_expr(kv_next is None):
                kv_next = kv_start + fx.Index(block_n)
            if const_expr(tr.bias_prefetch):
                # B(j) arrived over the last iteration; B(j+1)'s loads go first.
                b_regs = ctx.b_regs
                ctx.b_regs = softmax_dq.bias_prefetch(ctx, kv_next, sg)
            # Every wave is done with the previous tile before it is overwritten.
            gpu.barrier()
            if const_expr(tr.kv_prefetch_dist):
                # K(j), V(j) from VGPRs; K(j+1), V(j+1) issued now, in flight
                # over all three GEMMs.
                gemm_stage(sg, k_load_plan, qk_cols, lds_kv, ctx.k_regs, prefetched=True)
                gemm_stage(dpg, v_load_plan, vo_cols, lds_kv, ctx.v_regs, prefetched=True)
                ctx.k_regs = gemm_prefetch(sg, k_load_plan, qk_cols, fetch_k(kv_next))
                ctx.v_regs = gemm_prefetch(dpg, v_load_plan, vo_cols, fetch_v(kv_next))
            else:
                gemm_load_stage(sg, k_load_plan, qk_cols, lds_kv, fetch_k(kv_start))
                gemm_load_stage(dpg, v_load_plan, vo_cols, lds_kv, fetch_v(kv_start))
            if const_expr(tr.kt_transposed):
                kt_regs = gemm_load(dqg, kt_load_plan, qk_cols, fetch_kt(kv_start))
                if const_expr(tr.zero_dq_slack):
                    # K^T's rows past hdim (K's slack, as the caller left it) -> 0.
                    kt_regs = flex_gemm.gemm_zero_rows(dqg, kt_load_plan, qk_cols, kt_regs)
                gemm_stage(dqg, kt_load_plan, qk_cols, lds_kv, kt_regs)
            gpu.barrier()
            # S(j) and dP(j) over the wave's slice; then summed across shards.
            s_accs = gemm_stream(sg, kv_read_plan, qk_cols, lds_kv, q_packs, col0=shard_off)[0]
            dp_accs = gemm_stream(dpg, kv_read_plan, vo_cols, lds_kv, do_packs, col0=shard_off)[0]
            s_accs, dp_accs = softmax_dq.reduce(ctx, s_accs, dp_accs)
            # dS = P * (dP - delta), P from the LSE; dropout masks dP.
            s, dp = softmax_dq.flatten(s_accs, dp_accs)
            if const_expr(tr.bias_prefetch):
                # The carried bias, with the other arm's rounding spelled out.
                p = softmax_dq.p_carried_bias(ctx, s, kv_start, masked, b_regs)
            else:
                s = softmax_dq.scores(ctx, s, kv_start, masked)
                p = softmax_dq.p_from_lse(ctx, s)
            if const_expr(tr.dropout):
                dp = softmax_dq.dropout(ctx, dp, kv_start)
            ds = softmax_dq.ds(ctx, p, dp)
            if const_expr(tr.bias):
                softmax_dq.store_db(ctx, ds, kv_start, masked)
            ds_packs = softmax_dq.packs(ctx, ds)
            # dQ(j): K^T over the tile, the wave's slice of output columns.
            ctx.dq = gemm_stream_plain(dqg, kt_read_plan, qk_cols, lds_kv, [ds_packs], [ctx.dq], col0=shard_off)[0]

        ctx.tiles(iteration, regions, block_n)

        # ---- epilogue: dQ * sm_scale; each shard stores its own columns ----
        dq_ap = utils.Aperture(qk_cols, rows=q_rows_axis)
        dq_tile_base = dq_tbase(start_q)

        def write_dq(row, col, val):
            tensor_io.store_vec(dq_ptr, dq_tile_base, dq_toff(row, col), val, elem)

        flex_gemm.store_acc(fastmath,
                      ctx.dq,
                      sm_scale_v,
                      _q_in,
                      dq_ap,
                      write_dq,
                      q_row_in_tile,
                      # dQ^T's A rows: each output tile's first head-dim column.
                      [o[0] for o in flex_gemm.acc_coords(dqg, lanes, 0, shard_off)],
                      elem=elem)

    @flyc.jit
    def launch_bwd_dq(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        DO: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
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
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        # Every sequence gets Max_seqlen_q's worth of Q tiles; short ones exit empty.
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_q_tiles = (fx.Index(max_seqlen_q) + head_rows - 1) // head_rows
        if const_expr(tr.q_heads > 1):
            grid_heads = fx.Index(num_head_q) // tr.q_heads
        else:
            grid_heads = fx.Index(num_head_q)
        launcher = bwd_dq_kernel(Q,
                                 K,
                                 V,
                                 B,
                                 DO,
                                 DQ,
                                 DB,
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
                                 stride_dq_batch,
                                 stride_dq_head,
                                 stride_dq_seq,
                                 stride_b_batch,
                                 stride_b_head,
                                 stride_b_seq_q,
                                 stride_db_batch,
                                 stride_db_head,
                                 stride_db_seq_q,
                                 value_attrs=fmha.kernel_attrs(tr.block_size, sched_strategy=tr.sched_strategy))
        launcher.launch(grid=(grid_heads, num_q_tiles, nseq_idx),
                        block=(tr.block_size, 1, 1),
                        stream=stream)

    return host.make_dq_launch(launch_bwd_dq,
                               causal_type=causal_type,
                               host_causal_type=host_causal_type,
                               bias_type=1 if tr.bias else 0,
                               dropout=tr.dropout,
                               padded_head=tr.padded,
                               sm_scale=tr.sm_scale,
                               block_m=block_m,
                               q_heads_per_block=tr.q_heads)

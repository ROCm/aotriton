# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""dK/dV backward for gfx1201, FlyDSL: the narrow body (one wave per 16 KV
rows, no team; the policy's head dims 16-160, and any head dim with
head_dim != head_dim_v) on `flex_gemm` and the `softmax_bwd` hooks.

The forward's loop transposed: a wave's 16 K and V rows stay in VGPRs as B
operands, and Q blocks stream past through LDS. Four GEMMs per 16-row Q
sub-tile, all 16x16x16 WMMAs:

    S    [q][kv]  = Q . K^T       A = Q   row-major (`RowA`)     B = K, resident
    dP   [q][kv]  = dO . V^T      A = dO  row-major (`RowA`)     B = V, resident
    dV^T [d][kv] += dO^T . P      A = dO^T (`TrLoadA` or `DerivedA`)   B = P
    dK^T [d][kv] += Q^T . dS      A = Q^T  (same)                      B = dS

S's accumulator is P's operand layout, so no exchange; dK^T and dV^T come out
with 8 contiguous d per lane, one v8 store each. Q and dO are each read along d
and along q, hence two LDS orientations: the transposed tile loaded by
`global_load_tr_b128` ("tile"), or 8 strided reads out of the row-major one
("derived").

    iteration (query head of the GQA group, Q block):
        Q, dO -> LDS row-major; [Q^T, dO^T -> LDS]; LSE, Delta -> LDS
        barrier
        per Q sub-tile: S, dP; P, dS (`softmax_bwd`); dV; dK
        barrier

On FlyDSL's layout API (`flex_gemm`): the lane's place in the WMMA (its
resident K and V row and columns, the Q rows and head-dim columns of its
accumulators) comes from coordinate partitions; the S, dP, dV and dK operand
reads and WMMAs are tiled copies and `fx.gemm`; Q^T's and dO^T's LDS stores
are the A copy run backwards; P and dS read their Q rows as `ctx.q_rows` /
`ctx.l_rows`. Hand-written: the global loads (clamped rows, per-element
zeroing), `global_load_tr_b128`, `RowA` staging, LSE and Delta staging (one
f32 per thread, not a WMMA map), the Q-block runner and the schedule.

Distance 0, one buffer, every iteration masked: the loop has one body. This
body is the kernel with `split_head_dim` off. Knobs: `block_m` (16 or 32: Q
sub-tiles per block), `num_waves`, `transposed_source`, `addr_hoist`,
`sched_strategy`, `waves_per_eu`, `fp_mode`, `lpt_tile_order`
(`q_prefetch_dist` is the team body's).

This file is also the dK/dV kernel's entry: `build_dkdv_module_primary` builds
the body `tuning_dkdv.body` selects, this one or `dkdv_team.py` (under
`split_head_dim`). Both bodies' kernels have this file's name and parameter
list, which is where AOT reads the launch arguments (`knobs.FLYC_SOURCE`).
"""

import math
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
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
    gemm_read_plan,
    gemm_stage,
    gemm_tb_step,
)

KERNEL_NAME = "fmha_bwd_dkdv_gfx1201_kernel"
WAVE = flex_gemm.WAVE
MMA = flex_gemm.MMA


@dataclass(frozen=True)
class DkdvNarrowTraits:
    """Everything one build fixes. Frozen Python values; the GEMMs derive from it."""
    head_dim: int
    head_dim_v: int
    padded: bool
    causal: bool             # a band (causal types 1-3: the kernel sees 3)
    bias: bool
    dropout: bool
    dtype: str
    block_m: int             # Q rows per block: block_m / 16 sub-tiles
    num_waves: int           # one per 16 KV rows
    transposed: str          # Q^T / dO^T source: "tile" or "derived"
    waves_per_eu: int        # 0: the compiler's occupancy
    addr_hoist: bool
    lpt_tile_order: bool
    fp_mode: str
    sched_strategy: str
    philox_width: int
    sm_scale: float

    @property
    def block_size(self):
        return self.num_waves * WAVE

    @property
    def block_n(self):
        return MMA * self.num_waves

    def gemms(self):
        """(S, dP, dV, dK). LDS: Q, [Q^T], dO, [dO^T], then LSE and Delta.
        S and dP compute one 16-row sub-tile per call."""
        s = flex_gemm.trait_ab(self.dtype,
                               rows=self.block_m,
                               width=self.head_dim,
                               k=self.head_dim,
                               lds_base=0,
                               threads=self.block_size)
        s = replace(s, out=MMA)
        qt = _transposed(self, rows=s.a, cols=self.head_dim, lds_base=s.a.tile_elems)
        dp_base = qt.a.tile_elems if self.transposed == "tile" else 0
        dp = flex_gemm.trait_ab(self.dtype,
                                rows=self.block_m,
                                width=self.head_dim_v,
                                k=self.head_dim_v,
                                lds_base=s.a.tile_elems + dp_base,
                                threads=self.block_size)
        dp = replace(dp, out=MMA)
        dv = _transposed(self, rows=dp.a, cols=self.head_dim_v, lds_base=dp.a.lds_base + dp.a.tile_elems)
        return s, dp, dv, qt

    @property
    def lds_elems(self):
        """(LSE/Delta base, total), in 16-bit elements: the f32 rows 16-byte aligned."""
        s, dp, dv, _ = self.gemms()
        end = dv.a.lds_base + dv.a.tile_elems if self.transposed == "tile" else dp.a.lds_base + dp.a.tile_elems
        rowq = (end + 7) // 8 * 8
        return rowq, (rowq + 4 * self.block_m + 7) // 8 * 8


def _transposed(tr, *, rows, cols, lds_base):
    """A^T of a row-major tile `rows` (a `RowA`): tr-loaded into its own LDS tile,
    or derived on read from `rows`."""
    if tr.transposed == "tile":
        return flex_gemm.trait_tb(tr.dtype,
                                  rows=tr.block_m,
                                  cols=cols,
                                  out=cols,
                                  lds_base=lds_base,
                                  waves=tr.num_waves)
    return flex_gemm.trait_tb(tr.dtype, rows=tr.block_m, cols=cols, out=cols, derived_from=rows)


def dkdv_narrow_traits(meta, knobs):
    """The narrow body's traits for a resolved (meta, knobs) pair; asserts the
    knobs select this body."""
    hd = meta.block_dmodel
    hdv = meta.block_dmodel_v
    assert not knobs.split_head_dim, "split_head_dim: the team body, not the narrow one"
    assert knobs.contraction_shards == 1, knobs.contraction_shards
    assert knobs.transposed_source in ("tile", "derived"), knobs.transposed_source
    assert knobs.q_prefetch_dist == 0, f"q_prefetch_dist {knobs.q_prefetch_dist}: the team body only"
    assert hd % 16 == 0 and hd > 0 and hdv % 16 == 0 and hdv > 0, (hd, hdv)
    assert knobs.block_m % MMA == 0 and knobs.block_m > 0, knobs.block_m
    assert knobs.num_waves >= 1, knobs.num_waves
    assert meta.dtype_str in ("f16", "bf16"), meta.dtype_str
    assert not (meta.bias and meta.causal), "bias and causal are mutually exclusive, as in the forward"
    return DkdvNarrowTraits(head_dim=hd,
                            head_dim_v=hdv,
                            padded=bool(meta.padded_head),
                            causal=bool(meta.causal_type),
                            bias=bool(meta.bias),
                            dropout=bool(meta.dropout),
                            dtype=meta.dtype_str,
                            block_m=knobs.block_m,
                            num_waves=knobs.num_waves,
                            transposed=knobs.transposed_source,
                            waves_per_eu=knobs.waves_per_eu,
                            addr_hoist=bool(knobs.addr_hoist),
                            lpt_tile_order=bool(knobs.lpt_tile_order),
                            fp_mode=knobs.fp_mode,
                            sched_strategy=knobs.sched_strategy,
                            philox_width=knobs.philox_width,
                            sm_scale=1.0 / math.sqrt(hd) if meta.sm_scale is None else meta.sm_scale)



def build_dkdv_narrow_module_primary(meta, knobs):
    """The narrow body's `@flyc.jit` launch and call interface
    (`host.make_bwd_dkdv_launch`) for a resolved (meta, knobs) pair."""
    tr = dkdv_narrow_traits(meta, knobs)
    s_gemm, dp_gemm, dv_gemm, dk_gemm = tr.gemms()
    tag = 'dkdv_narrow_' + flex_gemm.cache_tag(tr, flex_gemm, softmax_bwd, tensor_io, utils)
    elem = flex_gemm.elem_type(tr.dtype)
    block_m = tr.block_m
    block_n = tr.block_n
    q_subtiles = block_m // MMA
    rowq_base, lds_total = tr.lds_elems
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
        # Q-block loop's back edge: the dK^T, then the dV^T accumulators.
        ctx = flex_gemm.Ctx(tr, carried=('dk', 'dv'))
        ctx.fastmath = fastmath
        ctx.elem = elem

        # ---- prelude (the order the ISA was tuned in) ----
        # Flat pointers; Q's and dO's as i64 too, for the transposed loads.
        q_ptr = utils.pointer_to_llvm_ptr(Q)
        q_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(Q)))
        k_ptr = utils.pointer_to_llvm_ptr(K)
        v_ptr = utils.pointer_to_llvm_ptr(V)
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

        # LDS: the Q/dO tiles, then LSE and Delta as f32 (indexed in bytes from
        # the shared pointer's 32-bit offset).
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_qdo = lds.qdo.ptr
        ctx.lds_byte_base = fx.as_ir_value(fx.ptrtoint(lds_qdo))
        ctx.rowq_byte0 = rowq_base * 2

        # A wave owns 16 KV rows; within it, the lane's place in the WMMA is
        # the atom's (`flex_gemm.Lane`).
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
        qk_cols = fmha.MaskedAxis(fx.Index(hdim_qk), active=tr.padded, elem_dtype=elem)
        vo_cols = fmha.MaskedAxis(fx.Index(hdim_vo), active=tr.padded, elem_dtype=elem)

        # K, V, dK, dV: this KV head's.
        _addr_kw_k = dict(seqlen_k=seqlen_k_v, seq_last=k_seq_last, hoist=tr.addr_hoist, clamp=True)
        k_tbase, k_toff, _ = utils.make_addr_pair(k_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)
        v_tbase, v_toff, _ = utils.make_addr_pair(v_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)
        dk_tbase, dk_toff, _ = utils.make_addr_pair(dk_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)
        dv_tbase, dv_toff, _ = utils.make_addr_pair(dv_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw_k)

        kv_rows = fmha.MaskedAxis(seqlen_k_v)
        k_ap = utils.Aperture(qk_cols, rows=kv_rows)
        v_ap = utils.Aperture(vo_cols, rows=kv_rows)

        # This wave's 16 KV rows: the lane's is its resident B row, and its
        # K (V) columns per k-step. The wave owns every head-dim column of its
        # dK and dV.
        kv_n, k_cols = flex_gemm.b_coords(s_gemm, lanes)
        _, v_cols = flex_gemm.b_coords(dp_gemm, lanes)
        kv_row_in_tile = wave_id * fx.Index(MMA) + kv_n[0]
        ctx.kv_row = start_k + kv_row_in_tile
        ctx.kv_row_i32 = start_k_i32 + fx.Int32(wave_id) * fx.Int32(MMA) + fx.Int32(kv_n[0])

        k_tile_base = k_tbase(_k_start_addr)
        v_tile_base = v_tbase(_k_start_addr)

        def fetch_k(row, col):
            return tensor_io.load_vec(k_ptr, k_tile_base, k_toff(row, col), 8, elem)

        def fetch_v(row, col):
            return tensor_io.load_vec(v_ptr, v_tile_base, v_toff(row, col), 8, elem)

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
        # The range comes before K and V: a KV block no query row sees (above
        # the band when Sk > Sq, left of a window, an empty sequence) loads
        # neither, and stores its dK = dV = 0.
        _sees_q = _n_blocks_i32 > fx.Int32(0)
        # Clamped only against a zero divisor; with no block the loop has no trip.
        _nb_safe_i32 = common_utils.smax(_n_blocks_i32, fx.Int32(1))
        # The GQA group folds into the loop index: one division, one scf.for.
        _total_i32 = group_i32 * _n_blocks_i32

        # ---- K and V: resident B packs, read as the forward reads Q ----
        # The Index-typed row for the bound, once (an early i32 copy measured 6%).
        _kv_in, _kv_safe = flex_gemm.gate_live(k_ap.rows.gate(ctx.kv_row, kv_row_in_tile), _sees_q)
        k_packs = flex_gemm.resident_row(s_gemm, k_ap, fetch_k, _kv_in, _kv_safe, k_cols)
        v_packs = flex_gemm.resident_row(dp_gemm, v_ap, fetch_v, _kv_in, _kv_safe, v_cols)

        # ---- Q and dO: staging plans (transposed: which 16x16 block a wave loads) ----
        if const_expr(tr.transposed == "tile"):
            qt_plan = gemm_load_plan(dk_gemm, lanes=lanes, wave=wave_id)
            dot_plan = gemm_load_plan(dv_gemm, lanes=lanes, wave=wave_id)
        q_plan = gemm_load_plan(s_gemm, tid)
        do_plan = gemm_load_plan(dp_gemm, tid)

        # Dropout: the Triton kernels' stream; the plane moves with the query head.
        if const_expr(tr.dropout):
            ctx.ph_seed = fmha.philox_seed_value(philox_seed_ptr)
            _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
            ctx.ph_stride = philox.grid_plane(_ph_off, fx.Int32(0), max_seqlen_q, max_seqlen_k)[1]
            ctx.philox = philox
            ctx.idropout_p = idropout_p
            ctx.dropout_scale = dropout_scale

        # ---- carried: dK^T and dV^T ----
        ctx.dk = [fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(dk_gemm.out_tiles)]
        ctx.dv = [fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(dv_gemm.out_tiles)]

        # The hooks' run-time values.
        ctx.seqlen_q = seqlen_q_i32
        ctx.seqlen_k = seqlen_k_i32
        # The Q rows of S's values in the sub-tile at `qs` (S's A rows), Int32:
        # global, and within the block (LSE, Delta in LDS).
        ctx.q_rows = lambda qs: flex_gemm.acc_coords(s_gemm, lanes, 0, ctx.q_row0 + fx.Int32(qs))[0]
        ctx.l_rows = lambda qs: flex_gemm.acc_coords(s_gemm, lanes, 0, fx.Int32(qs))[0]
        s_read = gemm_read_plan(s_gemm, lanes)
        dp_read = gemm_read_plan(dp_gemm, lanes)
        dv_read = gemm_read_plan(dv_gemm, lanes)
        dk_read = gemm_read_plan(dk_gemm, lanes)

        # ---- one Q block of one query head; `group` and `block` are Int32 ----
        def iteration(group, block):
            head_q = fx.Index(fx.Int32(head_k) * group_i32 + group)
            ctx.q_row0 = _first_row_i32 + block * fx.Int32(block_m)
            _q_row_start = fx.Index(ctx.q_row0)

            # Q and dO addressing for this query head (uniform: SGPR arithmetic).
            _addr_kw_q = dict(seqlen_k=seqlen_q_v, seq_last=q_seq_last, hoist=tr.addr_hoist, clamp=True)
            _, _, q_addr = utils.make_addr_pair(q_st, head_q, _q_batch_v, ctx.q_row_off, **_addr_kw_q)
            _, _, do_addr = utils.make_addr_pair(do_st, head_q, _q_batch_v, ctx.q_row_off, **_addr_kw_q)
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

            # Rows past seqlen_q are clamped by the address: LDS gets duplicates
            # of a real row, and the P mask keeps them out.
            fetch_q = utils.reader(q_addr, lambda b, o: tensor_io.load_vec(q_ptr, b, o, flex_gemm.VEC, elem))
            fetch_do = utils.reader(do_addr, lambda b, o: tensor_io.load_vec(do_ptr, b, o, flex_gemm.VEC, elem))
            gemm_load_stage(s_gemm, q_plan, qk_cols, lds_qdo, fetch_q(_q_row_start))
            gemm_load_stage(dp_gemm, do_plan, vo_cols, lds_qdo, fetch_do(_q_row_start))
            if const_expr(tr.transposed == "tile"):
                fetch_qt = utils.reader(q_addr, lambda b, o: utils.global_load_tr_v8(q_ptr_i64, b, o, v8_type))
                fetch_dot = utils.reader(do_addr, lambda b, o: utils.global_load_tr_v8(do_ptr_i64, b, o, v8_type))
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
                                   fmha.lse_row_addressing(varlen_bits,
                                                           _q_batch_v,
                                                           head_q,
                                                           num_head_q,
                                                           lse_tokens,
                                                           ctx.q_row_off),
                                   block_m=block_m,
                                   block_size=tr.block_size)
            gpu.barrier()

            for qt in range_constexpr(q_subtiles):
                qs = qt * MMA
                # S and dP of this sub-tile: a lane holds one kv column, 8 q rows.
                s_acc = gemm_ab_tile(s_gemm, s_read, lds_qdo, k_packs, row0=qs)
                dp_acc = gemm_ab_tile(dp_gemm, dp_read, lds_qdo, v_packs, row0=qs)

                def operands(si):
                    return fx.Float32(Vec(s_acc)[si]), lambda: fx.Float32(Vec(dp_acc)[si])

                p_vals, ds_vals = softmax_bwd.p_ds(ctx, qs, operands)
                p_pack, ds_pack = softmax_bwd.packs(ctx, p_vals, ds_vals)
                ctx.dv = gemm_tb_step(dv_gemm, dv_read, lds_qdo, p_pack, ctx.dv, k0=qs)
                ctx.dk = gemm_tb_step(dk_gemm, dk_read, lds_qdo, ds_pack, ctx.dk, k0=qs)
            # Every wave is done with this block before the next overwrites it.
            gpu.barrier()

        ctx.restore(flex_gemm.run_q_blocks(ctx, iteration, _total_i32, _nb_safe_i32))

        # ---- epilogue: dK * sm_scale and dV, one v8 per accumulator, live rows ----
        dk_base = dk_tbase(_k_start_addr)
        dv_base = dv_tbase(_k_start_addr)

        def write_dk(row, col, val):
            tensor_io.store_vec(dk_ptr, dk_base, dk_toff(row, col), val, elem)

        def write_dv(row, col, val):
            tensor_io.store_vec(dv_ptr, dv_base, dv_toff(row, col), val, elem)

        # dK^T's and dV^T's A rows: each output tile's first head-dim column.
        flex_gemm.store_kv_grads(fastmath,
                           ctx.dk,
                           ctx.dv,
                           ctx.kv_row_i32 < seqlen_k_i32,
                           sm_scale,
                           (utils.Aperture(qk_cols), write_dk),
                           (utils.Aperture(vo_cols), write_dv),
                           kv_row_in_tile,
                           [o[0] for o in flex_gemm.acc_coords(dk_gemm, lanes, 0)],
                           [o[0] for o in flex_gemm.acc_coords(dv_gemm, lanes, 0)],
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


# The bodies of the dK/dV kernel, by `tuning_dkdv.body`: module and builder.
# Both kernels have this file's name and parameter list (AOT reads the launch
# arguments from this file only).
_BODIES = {
    "narrow": (__name__, "build_dkdv_narrow_module_primary"),
    "team": (f"{__package__}.dkdv_team", "build_dkdv_team_module_primary"),
}


def build_dkdv_module_primary(meta, knobs):
    """The dK/dV body `tuning_dkdv.body` selects, built for a resolved
    (meta, knobs) pair."""
    import importlib

    from .tuning_dkdv import body
    module, builder = _BODIES[body(knobs)]
    return getattr(importlib.import_module(module), builder)(meta, knobs)

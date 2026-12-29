# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Flash attention forward for gfx1201, FlyDSL: the main body (head dims 48-256)
on `flex_gemm` and the `softmax` hooks.

S^T = K.Q^T and O^T += V^T.P^T on 16x16x16 WMMAs: S^T's accumulator is P^T's
operand layout, so no lane exchange. Q stays in VGPRs; K is staged row-major
(`RowA`), V transposed by `global_load_tr_b128` (`TrLoadA`). gfx1201 has no
global->LDS copy, so latency hiding is a binding prefetch: tile j+1's K and V
global loads are issued right after the barrier that publishes tile j's, and
ride the back edge in VGPRs.

    prologue: K(first), V(first) -> VGPRs
    iteration j:  K(j) -> LDS, barrier, K(j+1) -> VGPRs     (flies over QK + softmax)
                  QK(j); softmax(j)
                  V(j) -> LDS, barrier, V(j+1) -> VGPRs     (flies over PV)
                  PV(j)

Single-buffered: the K store at the top of j+1 needs no trailing barrier, since
K and V regions are disjoint and iteration j's V barrier orders it.

On FlyDSL's layout API (`flex_gemm`): the lane's place in the WMMA (the Q rows
it holds, its columns of Q, S and O) comes from coordinate partitions; the K
and V^T operand reads and the WMMAs are tiled copies and `fx.gemm`; the
scores' columns reach the hooks as `ctx.s_cols`. Global loads, the V^T
staging's `global_load_tr_b128` and the schedule stay hand-written (see
`flex_gemm`).

This body is the forward at K prefetch distance 1, transposed V, unsharded and
unchunked: the policy's head dims 48-256. Its knobs: `row_subtiles` (one A read
feeds 2 WMMAs; hd 80), `block_n` (32; non-causal may take a larger power of
two), `block_m`, `kv_addr_hoist`, `sched_strategy`, `fp_mode`,
`lpt_tile_order`, `tile_fastest_kv_bytes` and `bias_pitch_head_fastest` (the
grid order), `flat_work_group_size`, `d_offset` (a V/O column window),
`strides_constexpr` (folded strides), `unsafe_no_kv_clamp`, `bias_pair_read`
(a bias build reads two tiles' bias at once, `softmax.bias_pair_read`) and
`skip_unit_rescale` (every body's: `softmax.rescale`).

This file is also the forward kernel's entry: `build_fwd_module_primary` builds
the body `tuning_fwd.body` selects, this one, `fwd_narrow.py` (distance 0: 16
and 32) or `fwd_sharded.py` (shards or V chunks: 384 and 512). Every body's
kernel has this file's name and parameter list, which is where AOT reads the
launch arguments (`knobs.FLYC_SOURCE`).
"""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

import fmha_utils as fmha
import flyc_polyfill as common_utils
from philox import Philox

from . import flex_gemm
from . import host
from . import softmax
from . import tensor_io
from . import utils
from .flex_gemm import (
    gemm_load_plan,
    gemm_prefetch,
    gemm_read_plan,
    gemm_stage,
    gemm_stream,
)
from .tuning_fwd import resolve_shards, vo_chunks

KERNEL_NAME = "flash_attn_func_aiw_kernel"
WAVE = flex_gemm.WAVE
MMA = flex_gemm.MMA


@dataclass(frozen=True)
class FwdTraits:
    """Everything one build fixes. Frozen Python values; the GEMMs derive from it."""
    head_dim: int            # BLOCK_DMODEL: the QK tile width
    vo_width: int            # BLOCK_DMODEL_V: the V/O window width
    d_offset: int            # the window's first V/O column
    padded: bool
    causal: bool             # a band (causal types 1-3: the kernel sees 3)
    bias: bool
    dropout: bool
    dtype: str
    block_n: int
    row_subtiles: int        # Q row sub-tiles per wave: one A read feeds this many WMMAs
    num_waves: int
    block_size: int
    kv_addr_hoist: bool
    kv_clamp: bool
    strides_constexpr: bool
    stride_token: int        # num_heads * head_dim, read only by strides_constexpr
    lpt_tile_order: bool
    tile_fastest_kv_bytes: int
    bias_pitch_head_fastest: bool  # a bias build at a 4 KiB-multiple pitch keeps the grid head-fastest
    fp_mode: str
    sched_strategy: str
    philox_width: int
    sm_scale: float
    bias_pair_read: bool     # a bias build reads its bias in tile pairs (`softmax.bias_pair_read`)
    q_heads: int             # GQA head packing: query heads per block, `head_rows` rows each
    skip_unit_rescale: bool  # O *= corr skipped when corr is 1.0 on every lane (`softmax.rescale`)

    @property
    def rows_per_wave(self):
        return MMA * self.row_subtiles

    @property
    def block_m(self):
        return self.rows_per_wave * self.num_waves

    @property
    def head_rows(self):
        """Q rows per head: the row tile the grid, the KV regions and the masks see."""
        return self.block_m // self.q_heads

    @property
    def waves_per_head(self):
        return self.num_waves // self.q_heads

    def gemms(self):
        """(QK, PV): S^T = K.Q^T over the head dim, O^T += V^T.P^T over the tile;
        K at LDS 0, V^T after it."""
        qk = flex_gemm.trait_ab(self.dtype,
                                rows=self.block_n,
                                width=self.head_dim,
                                k=self.head_dim,
                                lds_base=0,
                                threads=self.block_size,
                                b_tiles=self.row_subtiles,
                                read_group=2)
        pv = flex_gemm.trait_tb(self.dtype,
                                rows=self.block_n,
                                cols=self.vo_width,
                                out=self.vo_width,
                                lds_base=qk.a.tile_elems,
                                waves=self.num_waves,
                                b_tiles=self.row_subtiles)
        return qk, pv


def fwd_traits(meta, knobs):
    """The main body's traits for a resolved (meta, knobs) pair; asserts the
    knobs select this body."""
    hd = meta.block_dmodel
    vo_width = meta.block_dmodel_v
    rs = knobs.row_subtiles
    block_n = knobs.block_n
    v_layout = knobs.v_lds_layout
    if v_layout is None:
        v_layout = "transposed" if knobs.k_prefetch_dist else "row"
    assert knobs.k_prefetch_dist == 1 and knobs.v_prefetch_dist == 1 and v_layout == "transposed", (
        f"the main body is the prefetching, transposed-V schedule: k_prefetch_dist="
        f"{knobs.k_prefetch_dist} v_prefetch_dist={knobs.v_prefetch_dist} v_lds_layout={v_layout}")
    if knobs.shards is not None:
        shards = knobs.shards
    elif rs > 1:
        shards = 1
    else:
        shards = resolve_shards(hd, vo_width, block_n)
    assert shards == 1, f"head dim {hd} shards {shards} ways: not the main body"
    assert vo_chunks(vo_width, block_n, 1) == 1, f"V/O width {vo_width} stages in chunks: not the main body"
    assert hd % 16 == 0 and 48 <= hd <= 256, f"the main body serves head dims 48-256, got {hd}"
    assert meta.dtype_str in ("f16", "bf16"), meta.dtype_str
    assert rs in (1, 2), rs
    # A power of two: the KV loop's bounds are shifts.
    assert block_n % 32 == 0 and block_n & (block_n - 1) == 0, block_n
    assert vo_width % 16 == 0 and 0 < vo_width <= hd, vo_width
    assert knobs.d_offset % 16 == 0 and knobs.d_offset + vo_width <= hd, (knobs.d_offset, vo_width, hd)
    if meta.causal:
        # The band mask indexes 16 values per row.
        assert block_n == 32, f"causal masking requires block_n 32, got {block_n}"
    if meta.bias and meta.causal:
        raise ValueError("bias and causal masking are mutually exclusive: bias already is "
                         "an attention mask, so combining it with a causal one has no "
                         "defined meaning. Fold the causal pattern into the bias tensor, "
                         "or drop the bias")
    # BLOCK_M (the policy's `q_tiles_per_block` Q tiles, or a pinned value) is
    # invariant to row_subtiles: the same rows on half the waves.
    assert knobs.block_m % (MMA * rs) == 0, f"block_m {knobs.block_m} over {rs} row sub-tiles"
    num_waves = knobs.block_m // (MMA * rs)
    q_heads = knobs.q_heads_per_block
    assert q_heads >= 1 and q_heads & (q_heads - 1) == 0 and num_waves % q_heads == 0, (
        f"q_heads_per_block {q_heads} must be a power of two dividing the {num_waves} waves")
    block_size = knobs.flat_work_group_size or num_waves * WAVE
    sched = "max-memory-clause" if knobs.sched_strategy is None else knobs.sched_strategy
    sm_scale = 1.0 / math.sqrt(hd) if meta.sm_scale is None else meta.sm_scale
    # Inert without a bias: False, so a bias-free build's traits do not move.
    # The pairs count tiles from column 0, the non-causal walk (bias excludes a band).
    bias_pair_read = bool(meta.bias) and bool(knobs.bias_pair_read)
    return FwdTraits(head_dim=hd,
                     vo_width=vo_width,
                     d_offset=knobs.d_offset,
                     padded=bool(meta.padded_head),
                     causal=meta.causal,
                     bias=bool(meta.bias),
                     dropout=bool(meta.dropout),
                     dtype=meta.dtype_str,
                     block_n=block_n,
                     row_subtiles=rs,
                     num_waves=num_waves,
                     block_size=block_size,
                     kv_addr_hoist=bool(knobs.kv_addr_hoist),
                     kv_clamp=not knobs.unsafe_no_kv_clamp,
                     strides_constexpr=bool(knobs.strides_constexpr),
                     stride_token=meta.num_heads * hd if knobs.strides_constexpr else 0,
                     lpt_tile_order=bool(meta.causal and knobs.lpt_tile_order),
                     tile_fastest_kv_bytes=knobs.tile_fastest_kv_bytes,
                     bias_pitch_head_fastest=bool(meta.bias) and bool(knobs.bias_pitch_head_fastest),
                     fp_mode=knobs.fp_mode,
                     sched_strategy=sched,
                     philox_width=knobs.philox_width,
                     sm_scale=sm_scale,
                     bias_pair_read=bias_pair_read,
                     q_heads=q_heads,
                     skip_unit_rescale=bool(knobs.skip_unit_rescale))



def build_fwd_main_module_primary(meta, knobs):
    """The main body's `@flyc.jit` launch and call interface (`host.make_fwd_launch`)
    for a resolved (meta, knobs) pair."""
    tr = fwd_traits(meta, knobs)
    qk, pv = tr.gemms()
    tag = 'fwd_' + flex_gemm.cache_tag(tr, flex_gemm, softmax, tensor_io, utils)
    elem = flex_gemm.elem_type(tr.dtype)
    rs = tr.row_subtiles
    block_n = tr.block_n
    block_m = tr.block_m
    head_rows = tr.head_rows
    lds_elems = qk.a.tile_elems + pv.a.tile_elems
    # Past 64 KiB the launch fails without an error and leaves O unwritten.
    assert lds_elems * 2 <= flex_gemm.LDS_BYTES, f"LDS {lds_elems * 2} B over {flex_gemm.LDS_BYTES}"
    # Python objects the kernel captures: built here, not in the kernel, where
    # an assignment would make the AST rewriter treat them as loop state.
    fastmath = utils.FastMath(tr.fp_mode)
    philox = Philox(width=tr.philox_width)
    host_causal_type, causal_type = host.fwd_causal_types(meta.causal_type)

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem, lds_elems, 16]

    @flyc.kernel(known_block_size=[tr.block_size, 1, 1])
    def flash_attn_func_aiw_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,  # noqa: E741
        LSE: fx.Pointer,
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
        philox_seed_output: fx.Pointer,
        philox_offset_output: fx.Pointer,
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
        stride_o_batch: fx.Int64,
        stride_o_head: fx.Int64,
        stride_o_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
    ):
        _ = tag                     # puts every traits field in the JIT cache key
        # ctx: the frozen traits plus the run-time state. `carried` crosses the
        # tile loop's back edge: per-row (m, l) interleaved, O, then the
        # prefetched K(j+1) and V(j+1) vectors; with `bias_pair_read`, the
        # next tile's bias, read with this one's.
        carried = (('m', 'l'), 'o', 'k_regs', 'v_regs') + (('b_next',) if tr.bias_pair_read else ())
        ctx = flex_gemm.Ctx(tr, carried=carried)
        ctx.fastmath = fastmath
        ctx.elem = elem

        # ---- prelude (the order the ISA was tuned in) ----
        # Flat pointers; V's as an i64 for the transposed loads.
        q_ptr = utils.pointer_to_llvm_ptr(Q)
        k_ptr = utils.pointer_to_llvm_ptr(K)
        v_ptr_i64 = fx.as_ir_value(fx.Int64(fx.ptrtoint(V)))
        o_ptr = utils.pointer_to_llvm_ptr(O)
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

        # LDS: K(j) row-major at 0, V^T(j) after it; one buffer each.
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr

        # A wave owns rows_per_wave Q rows; within it, the lane's place in the
        # WMMA is the atom's (`flex_gemm.Lane`).
        tid, wave_id, lane, _, _ = utils.wave_lanes(WAVE)
        if const_expr(tr.q_heads > 1):
            # GQA head packing: wave w serves head slot w // waves_per_head of
            # the block's heads (head-major), its rows from (w % waves_per_head)
            # * rows_per_wave of that head's row tile. The slot is wave-uniform:
            # readfirstlane keeps the head's addresses scalar.
            _slot = rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(wave_id // tr.waves_per_head))
            head_slot = fx.Index(fx.Int32(_slot))
            wave_q_offset = (wave_id % tr.waves_per_head) * tr.rows_per_wave
        else:
            wave_q_offset = wave_id * tr.rows_per_wave
        lanes = flex_gemm.Lane(tr.dtype, lane)

        # Grid (head, q tile, batch), head fastest; renumbered so consecutive
        # blocks share a head's K and V where those outgrow the cache
        # (`tile_fastest_kv_bytes`). LPT reverses the tile index: costly
        # causal tiles first.
        _renumber = utils.kv_over(tr.tile_fastest_kv_bytes,
                                  num_head_k,
                                  max_seqlen_k,
                                  (tr.head_dim + tr.vo_width) * 2)
        if const_expr(tr.bias_pitch_head_fastest):
            # Not at a bias pitch that aliases (`utils.unless_bias_pitch_aliases`).
            _renumber = utils.unless_bias_pitch_aliases(_renumber, stride_b_seq_q)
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

        # K's cooperative-load plan: this thread's first (row, column).
        k_load_plan = gemm_load_plan(qk, tid)

        # max(seqlen_k - 1, 0): fx.Index is unsigned, a bare - 1 wraps at 0.
        _slast_i32 = common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))
        seq_last = fx.Index(_slast_i32)

        # Strides: run-time BHSD triples (one binary serves every layout), or
        # folded for the strides_constexpr arm (dense, Sq == Sk only).
        if const_expr(tr.strides_constexpr):
            _stq = (fx.Index(max_seqlen_q) * tr.stride_token, fx.Index(max_seqlen_q) * tr.head_dim, tr.head_dim)
            _stk = (fx.Index(max_seqlen_k) * tr.stride_token, fx.Index(max_seqlen_k) * tr.head_dim, tr.head_dim)
            q_st = o_st = _stq
            k_st = v_st = _stk
            ctx.c_scale = fx.Float32(sm_scale * softmax.LOG2E)
        else:
            q_st = (fx.Index(stride_q_batch), fx.Index(stride_q_head), fx.Index(stride_q_seq))
            k_st = (fx.Index(stride_k_batch), fx.Index(stride_k_head), fx.Index(stride_k_seq))
            v_st = (fx.Index(stride_v_batch), fx.Index(stride_v_head), fx.Index(stride_v_seq))
            o_st = (fx.Index(stride_o_batch), fx.Index(stride_o_head), fx.Index(stride_o_seq))
            ctx.c_scale = fastmath.mul(sm_scale, fx.Float32(softmax.LOG2E))

        # Q and O are indexed by the query head, K and V by their KV head.
        _q_batch_v = fx.Index(q_batch)
        _k_batch_v = fx.Index(k_batch)
        _q_row_off_v = fx.Index(q_row_off)
        _k_row_off_v = fx.Index(k_row_off)
        # Bias (Z, Hq, Max_seqlen_q, Max_seqlen_k), the BHSS contract: slot z is
        # the grid's sequence index, not either side's batch decode, and the rows
        # and columns are local to the sequence (no Q or K token offset). Any
        # stride on the first two axes, 0 included (a broadcast).
        if const_expr(tr.bias):
            ctx.b_ptr = utils.pointer_to_llvm_ptr(B)
            ctx.b_base = fx.Index(z_i32) * fx.Index(stride_b_batch) + head_q * fx.Index(stride_b_head)
            ctx.stride_b_seq_q = stride_b_seq_q

        # Dropout: the Triton kernels' stream; this block's plane (philox.py).
        if const_expr(tr.dropout):
            _off_zh = fx.Int32(z_i32) * fx.Int32(num_head_q) + fx.Int32(head_q)
            ctx.ph_seed = fmha.philox_seed_value(philox_seed_ptr)
            _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
            fmha.philox_report(philox_seed_output, philox_offset_output, ctx.ph_seed, _ph_off)
            ctx.ph_base, ctx.ph_stride = philox.grid_plane(_ph_off, _off_zh, max_seqlen_q, max_seqlen_k)
            ctx.philox = philox
            ctx.idropout_p = idropout_p
            ctx.dropout_scale = dropout_scale

        # Address builders, 64-bit uniform base + divergent offset. A KV row past
        # seqlen_k is clamped in bounds (its scores are masked); the prefetch
        # past the last tile reads the last row.
        _addr_kw = dict(seqlen_k=seqlen_k_v,
                        seq_last=seq_last,
                        hoist=tr.kv_addr_hoist,
                        clamp=tr.kv_clamp,
                        tile_rows=tr.block_n)
        q_tbase, q_toff, _ = utils.make_addr_pair(q_st, head_q, _q_batch_v, _q_row_off_v, **_addr_kw)
        _, _, k_addr = utils.make_addr_pair(k_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw)
        _, _, v_addr = utils.make_addr_pair(v_st, head_k, _k_batch_v, _k_row_off_v, **_addr_kw)
        o_tbase, o_toff, _ = utils.make_addr_pair(o_st, head_q, _q_batch_v, _q_row_off_v, **_addr_kw)

        # Padded head: a column is valid iff < hdim (QK columns: hdim_qk; V/O:
        # hdim_vo). Unpadded builds emit no masking.
        qk_cols = utils.HeadCols(hdim_qk, active=tr.padded, elem_dtype=elem)
        vo_cols = utils.HeadCols(hdim_vo, active=tr.padded, elem_dtype=elem)

        # How K and V^T are read: their address split and load instruction,
        # `start -> (row, col) -> vector`.
        fetch_k = utils.reader(k_addr, lambda b, o: tensor_io.load_vec(k_ptr, b, o, flex_gemm.VEC, elem))
        fetch_vt = utils.reader(v_addr, lambda b, o: utils.global_load_tr_v8(v_ptr_i64, b, o, v8_type))

        # V^T's transposed-load plan: which 16x16 block each wave loads, where.
        v_load_plan = gemm_load_plan(pv, lanes=lanes, wave=wave_id)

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
        # block above the band when Sq > Sk, an empty sequence) loads no Q.
        if const_expr(tr.causal):
            _r = fmha.decompose_causal_regions(start_q,
                                               seqlen_q_i32,
                                               seqlen_k_i32,
                                               ctx.window_left,
                                               ctx.window_right,
                                               head_rows,
                                               block_n,
                                               _alive)
            _bn_i32 = fx.Int32(block_n)
            regions = flex_gemm.KvRegions.band(_r, fx.Index(_r.n_left + _r.n_right))
            _kv_tiles_i32 = _r.n_full + _r.n_left + _r.n_right
            # The first visited tile: a left window can make it any block.
            _first_col = fx.Index(common_utils.smax(_r.full_col0 if _r.n_full > fx.Int32(0) else _r.masked_col0,
                                                    fx.Int32(0)))
        else:
            _full_end = (seqlen_k_v // fx.Index(block_n)) * fx.Index(block_n)
            _kv_upper = fx.Index(((seqlen_k_v + fx.Index(block_n - 1)) // fx.Index(block_n)) * fx.Index(block_n))
            _full_end = fx.Index(_full_end if _alive else fx.Index(0))
            _kv_upper = fx.Index(_kv_upper if _alive else fx.Index(0))
            regions = flex_gemm.KvRegions.tail(_full_end, _kv_upper)
            _kv_tiles_i32 = fx.Int32(_kv_upper)
            _first_col = fx.Index(0)
        _sees_kv = _kv_tiles_i32 > fx.Int32(0)

        # ---- Q: resident B packs, one row per row sub-tile ----
        # The lane's Q row in each row sub-tile and its columns per k-step.
        q_n, q_k = flex_gemm.b_coords(qk, lanes)
        ctx.q_rows = [start_q + wave_q_offset + q_n[qt] for qt in range_constexpr(rs)]
        ctx.q_row_i32s = [fx.Int32(r) for r in ctx.q_rows]
        # Rows within the tile: the 64-bit offset stays small.
        q_rows_in_tile = [wave_q_offset + q_n[qt] for qt in range_constexpr(rs)]
        q_ap = utils.Aperture(qk_cols, rows=fmha.MaskedAxis(fx.Index(seqlen_q_i32)))
        q_tile_base = q_tbase(_q_start_addr)

        def fetch_q(row, col):
            return tensor_io.load_vec(q_ptr, q_tile_base, q_toff(row, col), 8, elem)

        q_packs, ctx.q_in_bounds = flex_gemm.resident_packs(qk,
                                                      q_ap,
                                                      fetch_q,
                                                      ctx.q_rows,
                                                      q_rows_in_tile,
                                                      q_k,
                                                      col0=0,
                                                      live=_sees_kv)

        # Softmax constants; the hooks read the rest from ctx.
        ctx.c_neg_inf = fx.Float32(float("-inf"))
        # The KV column of each S value of row sub-tile qt in the tile at
        # `kv` (S^T's A rows), flattened, in kv's type; emitted where the hooks ask.
        ctx.s_cols = lambda qt, kv: [c for o in flex_gemm.acc_coords(qk, lanes, qt, kv) for c in o]
        ctx.seqlen_q = seqlen_q_i32
        ctx.seqlen_k = seqlen_k_i32

        # ---- prologue: the first tile's K and V -> VGPRs, if a tile is walked ----
        _live = fx.Index(fx.Int32(1) if _sees_kv else fx.Int32(0))
        _nk = flex_gemm.n_load(qk)
        _zeros = [Vec.filled(flex_gemm.VEC, 0.0, elem).ir_value() for _ in range(_nk + flex_gemm.n_load(pv))]

        def load_first():
            return (gemm_prefetch(qk, k_load_plan, qk_cols, fetch_k(_first_col))
                    + gemm_prefetch(pv, v_load_plan, vo_cols, fetch_vt(_first_col), tr.d_offset))

        _first = ctx.first_tile(load_first, _live, _zeros)
        ctx.k_regs = _first[:_nk]
        ctx.v_regs = _first[_nk:]
        ctx.m = [fx.as_ir_value(fx.Float32(softmax.M_INIT)) for _ in range(rs)]
        ctx.l = [fx.as_ir_value(fx.Float32(0.0)) for _ in range(rs)]
        ctx.o = [[fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(pv.out_tiles)] for _ in range(rs)]
        if const_expr(tr.bias_pair_read):
            # Tile 0 is even: it reads its own bias, so nothing is carried in.
            ctx.b_next = [[Vec.filled(8, 0.0, elem).ir_value() for _ in range(qk.out_tiles)] for _ in range(rs)]

        k_read_plan = gemm_read_plan(qk, lanes)
        vt_read_plan = gemm_read_plan(pv, lanes)

        # ---- one KV tile: `masked` (trace time) emits the masks; `kv_next` is
        # the tile the prefetch fetches (None: the adjacent one) ----
        def iteration(kv_start, masked, kv_next):
            if const_expr(kv_next is None):
                kv_next = kv_start + fx.Index(block_n)
            # K(j) -> LDS, then K(j+1)'s loads, in flight over QK and softmax.
            gemm_stage(qk, k_load_plan, qk_cols, lds_kv, ctx.k_regs, prefetched=True)
            gpu.barrier()
            ctx.k_regs = gemm_prefetch(qk, k_load_plan, qk_cols, fetch_k(kv_next))
            # QK(j): one K read feeds every row sub-tile's WMMA.
            s_accs = gemm_stream(qk, k_read_plan, qk_cols, lds_kv, q_packs)
            s_accs = softmax.reduce(ctx, s_accs)
            # Online softmax per row sub-tile: each keeps its own m, l and O.
            p_vals = []
            corrs = []
            for qt in range_constexpr(rs):
                bias = None
                if const_expr(tr.bias_pair_read):
                    _b = softmax.bias_pair_read(ctx, kv_start, qt, qk.out_tiles, ctx.b_next[qt])
                    bias, ctx.b_next[qt] = _b[:qk.out_tiles], _b[qk.out_tiles:]
                s = softmax.scores(ctx, s_accs[qt], kv_start, masked, qt, bias)
                m_new, corr = softmax.head(ctx, s, ctx.m[qt])
                p, ctx.l[qt] = softmax.tail(ctx, s, m_new, corr, ctx.l[qt])
                ctx.m[qt] = m_new
                corrs.append(corr)
                if const_expr(not tr.skip_unit_rescale):
                    ctx.o[qt] = softmax.rescale(ctx, ctx.o[qt], corr)
                if const_expr(tr.dropout):
                    # After l (the undropped sum, which LSE needs), before PV.
                    p = softmax.dropout(ctx, p, kv_start, qt)
                p_vals.append(p)
            if const_expr(tr.skip_unit_rescale):
                # Every row sub-tile's O under one ballot, before PV.
                ctx.o = softmax.rescale_rows(ctx, ctx.o, corrs)
            p_packs = [softmax.packs(ctx, p) for p in p_vals]
            # V(j) -> LDS, then V(j+1)'s loads, in flight over PV (not only over
            # the back edge).
            gemm_stage(pv, v_load_plan, vo_cols, lds_kv, ctx.v_regs, prefetched=True)
            gpu.barrier()
            ctx.v_regs = gemm_prefetch(pv, v_load_plan, vo_cols, fetch_vt(kv_next), tr.d_offset)
            # PV(j): one V^T read feeds every row sub-tile's WMMA.
            ctx.o = gemm_stream(pv, vt_read_plan, vo_cols, lds_kv, p_packs, ctx.o)

        ctx.tiles(iteration, regions, block_n)

        # ---- epilogue: LSE (of a row's two lanes, the one holding its first
        # columns; in-bounds rows, if LSE is not null), O / l ----
        _lse_writer = (fx.Int64(fx.ptrtoint(LSE)) != fx.Int64(0)) & (q_k[0] == fx.Index(0))
        ctx.lse_rows = lambda row: fmha.lse_row_addressing(varlen_bits,
                                                           _q_batch_v,
                                                           head_q,
                                                           num_head_q,
                                                           lse_tokens,
                                                           _q_row_off_v + row)[0]
        # O's aperture: V's columns, Q's rows; never staged.
        o_ap = utils.Aperture(vo_cols, rows=q_ap.rows)

        def write_o(row, col, val):
            tensor_io.store_vec(o_ptr, o_tbase(start_q), o_toff(row, col), val, elem)

        def store_o(qt, accs, inv_l_v):
            flex_gemm.store_acc(fastmath,
                          accs,
                          inv_l_v,
                          ctx.q_in_bounds[qt],
                          o_ap,
                          write_o,
                          q_rows_in_tile[qt],
                          # O^T's A rows: each output tile's first head-dim column.
                          [o[0] for o in flex_gemm.acc_coords(pv, lanes, qt)],
                          elem=elem,
                          d_offset=tr.d_offset)

        softmax.epilogue(ctx, pv, LSE, lse_writer=_lse_writer, store_o=store_o)

    @flyc.jit
    def launch_flash_attn_aiw(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,  # noqa: E741
        LSE: fx.Pointer,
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
        philox_seed_output: fx.Pointer,
        philox_offset_output: fx.Pointer,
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
        stride_o_batch: fx.Int64,
        stride_o_head: fx.Int64,
        stride_o_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        # Every sequence gets Max_seqlen_q's worth of Q tiles; short ones exit empty.
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_q_tiles = (fx.Index(max_seqlen_q) + head_rows - 1) // head_rows
        if const_expr(tr.q_heads > 1):
            grid_heads = fx.Index(num_head_q) // tr.q_heads
        else:
            grid_heads = fx.Index(num_head_q)
        launcher = flash_attn_func_aiw_kernel(Q,
                                              K,
                                              V,
                                              B,
                                              O,
                                              LSE,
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
                                              philox_seed_output,
                                              philox_offset_output,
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
                                              stride_o_batch,
                                              stride_o_head,
                                              stride_o_seq,
                                              stride_b_batch,
                                              stride_b_head,
                                              stride_b_seq_q,
                                              value_attrs=fmha.kernel_attrs(tr.block_size,
                                                                            sched_strategy=tr.sched_strategy))
        launcher.launch(grid=(grid_heads, num_q_tiles, nseq_idx),
                        block=(tr.block_size, 1, 1),
                        stream=stream)

    return host.make_fwd_launch(launch_flash_attn_aiw,
                                causal_type=causal_type,
                                host_causal_type=host_causal_type,
                                bias_type=1 if tr.bias else 0,
                                dropout=tr.dropout,
                                padded_head=tr.padded,
                                sm_scale=tr.sm_scale,
                                strides_constexpr=tr.strides_constexpr,
                                q_heads_per_block=tr.q_heads)


# The bodies of the forward kernel, by `tuning_fwd.body`: module and builder.
# Every body's kernel has this file's name and parameter list (AOT
# reads the launch arguments from this file only).
_BODIES = {
    "narrow": (f"{__package__}.fwd_narrow", "build_fwd_narrow_module_primary"),
    "main": (__name__, "build_fwd_main_module_primary"),
    "sharded": (f"{__package__}.fwd_sharded", "build_fwd_sharded_module_primary"),
}


def build_fwd_module_primary(meta, knobs):
    """The forward body `tuning_fwd.body` selects, built for a resolved
    (meta, knobs) pair: `fmha_meta.FmhaInputMetadata` and
    `tuning_fwd.entry_resolve(meta)`."""
    import importlib

    from .tuning_fwd import body
    module, builder = _BODIES[body(meta, knobs)]
    return getattr(importlib.import_module(module), builder)(meta, knobs)

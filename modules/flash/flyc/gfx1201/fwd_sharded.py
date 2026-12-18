# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Flash attention forward for gfx1201, FlyDSL: the sharded body (head dims 384
and 512) on `flex_gemm` and the `softmax` hooks.

The main body's schedule (`fwd.py`) with the head dim split over waves.
`shards` waves share one 16-row Q tile: in QK each contracts its own slice of
the head dim, and the partial S^T are summed through LDS (`softmax.reduce`,
`utils.reduce_s_across_shards`: a private slot per wave, a barrier, the
peers' slots read back, a barrier) into the S each wave runs the softmax on;
in PV each owns a slice of the V/O columns. Splitting the head dim spreads the
resident Q and O over the waves, which is what keeps a wide head in registers.

Where V^T would not fit LDS beside K (hd 512), it is staged in `vo_chunks`
column passes within one iteration; the reduction scratch aliases the V^T
region, which holds nothing live between the K barrier and the V store.

    prologue: K(first), V(first, chunk 0) -> VGPRs
    iteration j:  K(j) -> LDS, barrier, K(j+1) -> VGPRs     (flies over QK + softmax)
                  QK(j) over this wave's slice; S(j) summed over the shards
                  softmax(j)
                  per V chunk c:  V(j, c) -> LDS, barrier,
                                  V(j, c+1) -> VGPRs (V(j+1, 0) after the last)
                                  PV(j, c) over this wave's columns
                                  [barrier before the next chunk overwrites V]

On FlyDSL's layout API (`flex_gemm`): the lane's place in the WMMA (its Q row,
its columns of Q, S and O) comes from coordinate partitions; the K and V^T
operand reads and the WMMAs are tiled copies and `fx.gemm`, on views whose
origin is the shard's slice (its head-dim columns of K in QK, its V/O columns
of the chunk in PV); the scores' columns reach the hooks as `ctx.s_cols`.

Hand-written: the cross-wave S reduction. It moves each lane's own
accumulator values through a private LDS slot and back, value e of lane l at
e * WAVE + l, so no lane map enters it: the WMMA's layout is the same on every
shard, and the reduction sums like positions. And V^T's LDS store
(`store_by_copy=False`: a v8 store at the A copy's coordinates, not the copy:
the copy's per-block views cost 54 more spilled VGPRs at hd 512, -20%).

This body is the forward at K prefetch distance 1, transposed V, with more
than one shard or V chunk (the policy's head dims 384 and 512), with the kernel
name, launch ABI and call interface of `fwd.py`. Its knobs: `shards`,
`block_m`, `block_n`, `kv_addr_hoist`, `sched_strategy`, `fp_mode`,
`lpt_tile_order`, `tile_fastest_kv_bytes` and `bias_pitch_head_fastest` (the
grid order), `flat_work_group_size`, `d_offset` (a V/O column window),
`strides_constexpr` (folded strides) and `unsafe_no_kv_clamp`.
"""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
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
class ShardedTraits:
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
    shards: int              # waves per Q tile, each on a slice of the head dim
    vo_chunks: int           # V staging passes per KV tile
    q_tiles: int             # 16-row Q tiles per block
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
    skip_unit_rescale: bool  # O *= corr skipped when corr is 1.0 on every lane (`softmax.rescale`)

    @property
    def block_m(self):
        return MMA * self.q_tiles

    @property
    def num_waves(self):
        return self.q_tiles * self.shards

    @property
    def qk_slice(self):
        """Head-dim columns a wave contracts in QK."""
        return self.head_dim // self.shards

    @property
    def chunk_cols(self):
        """V/O columns resident in LDS per staging pass."""
        return self.vo_width // self.vo_chunks

    @property
    def vo_slice(self):
        """V/O columns a wave owns per pass."""
        return self.chunk_cols // self.shards

    @property
    def red_f32_per_wave(self):
        """The S reduction's private slot: a lane's S values, wave-interleaved."""
        return (self.block_n // MMA) * 8 * WAVE

    def gemms(self):
        """(QK, PV): S^T = K.Q^T over this wave's head-dim slice, O^T += V^T.P^T
        over the tile for its column slice of one chunk; K at LDS 0, V^T after."""
        qk = flex_gemm.trait_ab(self.dtype,
                                rows=self.block_n,
                                width=self.head_dim,
                                k=self.qk_slice,
                                lds_base=0,
                                threads=self.block_size,
                                read_group=2)
        pv = flex_gemm.trait_tb(self.dtype,
                                rows=self.block_n,
                                cols=self.chunk_cols,
                                out=self.vo_slice,
                                lds_base=qk.a.tile_elems,
                                waves=self.num_waves)
        return qk, pv


def sharded_traits(meta, knobs):
    """The sharded body's traits for a resolved (meta, knobs) pair; asserts the
    knobs select this body."""
    hd = meta.block_dmodel
    vo_width = meta.block_dmodel_v
    block_n = knobs.block_n
    v_layout = knobs.v_lds_layout
    if v_layout is None:
        v_layout = "transposed" if knobs.k_prefetch_dist else "row"
    assert knobs.k_prefetch_dist == 1 and knobs.v_prefetch_dist == 1 and v_layout == "transposed", (
        f"the sharded body is the prefetching, transposed-V schedule: k_prefetch_dist="
        f"{knobs.k_prefetch_dist} v_prefetch_dist={knobs.v_prefetch_dist} v_lds_layout={v_layout}")
    assert knobs.q_heads_per_block in (None, 1), (
        f"GQA head packing is the main body's: the sharded body serves one head, got "
        f"q_heads_per_block={knobs.q_heads_per_block}")
    assert knobs.row_subtiles == 1, f"the sharded body runs one row sub-tile per wave, got {knobs.row_subtiles}"
    shards = resolve_shards(hd, vo_width, block_n) if knobs.shards is None else knobs.shards
    chunks = vo_chunks(vo_width, block_n, shards)
    assert shards > 1 or chunks > 1, f"head dim {hd}: no shards and no V chunks, not the sharded body"
    assert hd % 16 == 0 and 16 <= hd <= 512, f"head dim {hd}"
    assert meta.dtype_str in ("f16", "bf16"), meta.dtype_str
    # A power of two: the KV loop's bounds are shifts.
    assert block_n % 32 == 0 and block_n & (block_n - 1) == 0, block_n
    assert vo_width % 16 == 0 and 0 < vo_width <= hd, vo_width
    assert knobs.d_offset % 16 == 0 and knobs.d_offset + vo_width <= hd, (knobs.d_offset, vo_width, hd)
    # A slice not a multiple of 16 would drop part of the contraction.
    assert hd % shards == 0 and (hd // shards) % MMA == 0, f"head dim {hd} over {shards} shards"
    assert (vo_width // chunks) % (shards * MMA) == 0, f"V/O width {vo_width} over {chunks} chunks, {shards} shards"
    if meta.causal:
        # The band mask indexes 16 values per row.
        assert block_n == 32, f"causal masking requires block_n 32, got {block_n}"
    if meta.bias and meta.causal:
        raise ValueError("bias and causal masking are mutually exclusive: bias already is "
                         "an attention mask, so combining it with a causal one has no "
                         "defined meaning. Fold the causal pattern into the bias tensor, "
                         "or drop the bias")
    # BLOCK_M: the policy's `q_tiles_per_block` Q tiles, or a pinned value;
    # each Q tile takes `shards` waves.
    assert knobs.block_m % MMA == 0, f"block_m {knobs.block_m}"
    q_tiles = knobs.block_m // MMA
    block_size = knobs.flat_work_group_size or q_tiles * shards * WAVE
    sched = "max-memory-clause" if knobs.sched_strategy is None else knobs.sched_strategy
    sm_scale = 1.0 / math.sqrt(hd) if meta.sm_scale is None else meta.sm_scale
    return ShardedTraits(head_dim=hd,
                         vo_width=vo_width,
                         d_offset=knobs.d_offset,
                         padded=bool(meta.padded_head),
                         causal=meta.causal,
                         bias=bool(meta.bias),
                         dropout=bool(meta.dropout),
                         dtype=meta.dtype_str,
                         block_n=block_n,
                         shards=shards,
                         vo_chunks=chunks,
                         q_tiles=q_tiles,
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
                         skip_unit_rescale=bool(knobs.skip_unit_rescale))



def chunk_columns(cols, chunks, chunk_cols):
    """O's first column per accumulator over V chunks: accumulator i is tile
    i % len(cols) of chunk i // len(cols), whose columns start chunk_cols
    further on than chunk 0's `cols`."""
    out = list(cols)
    for c in range(1, chunks):
        out += [fx.Index(c * chunk_cols) + d for d in cols]
    return out


def build_fwd_sharded_module_primary(meta, knobs):
    """The sharded body's `@flyc.jit` launch and call interface
    (`host.make_fwd_launch`, `fwd.py`'s) for a resolved (meta, knobs) pair."""
    tr = sharded_traits(meta, knobs)
    qk, pv = tr.gemms()
    tag = 'fwd_sharded_' + flex_gemm.cache_tag(tr, flex_gemm, softmax, tensor_io, utils)
    elem = flex_gemm.elem_type(tr.dtype)
    block_n = tr.block_n
    block_m = tr.block_m
    shards = tr.shards
    chunks = tr.vo_chunks
    per_chunk = pv.out_tiles
    lds_elems = qk.a.tile_elems + pv.a.tile_elems
    # The S reduction's scratch (f32, one slot per wave) aliases V^T when it
    # fits: V^T is stored only after the softmax, and the K barrier has
    # retired the last tile's PV reads; a barrier after the peers' slots are
    # read keeps them from the V^T store. Else it aliases K, which is dead
    # once every wave is done with QK: a barrier before the slots are written,
    # and none after, since a V barrier comes between the reads and the next
    # K store. That fits 12 and 16 waves at hd 512, whose scratch (24, 32 KiB)
    # outgrows a V^T chunk (18 KiB) but not K (33 KiB). Otherwise the scratch
    # follows K and V^T.
    red_bytes = tr.num_waves * tr.red_f32_per_wave * 4
    red_elems = (red_bytes + 1) // 2
    red_aliases_v = shards == 1 or red_bytes <= pv.a.tile_elems * 2
    red_aliases_k = not red_aliases_v and red_bytes <= qk.a.tile_elems * 2
    if red_aliases_v:
        red_byte0 = qk.a.tile_elems * 2
    elif red_aliases_k:
        red_byte0 = 0
    else:
        lds_elems += red_elems
        red_byte0 = (lds_elems - red_elems) * 2
    # Past 64 KiB the launch fails without an error and leaves O unwritten.
    assert lds_elems * 2 <= flex_gemm.LDS_BYTES, (f"LDS {lds_elems * 2} B over {flex_gemm.LDS_BYTES}: "
                                                  f"block_m {block_m}, {shards} shards, {chunks} V chunks")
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
        # tile loop's back edge: (m, l), O (every chunk's), then the
        # prefetched K(j+1) and V(j+1, chunk 0) vectors.
        ctx = flex_gemm.Ctx(tr, carried=(('m', 'l'), 'o', 'k_regs', 'v_regs'))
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

        # LDS: K(j) row-major at 0, V^T(j, chunk) after it; one buffer each.
        # The S reduction's f32 scratch is addressed by byte (`ptrtoint` of a
        # shared pointer is its LDS offset).
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr
        lds_bytes = fx.as_ir_value(fx.ptrtoint(lds_kv))

        # Wave = (Q tile, shard); within it, the lane's place in the WMMA is the
        # atom's (`flex_gemm.Lane`). The shard picks the wave's head-dim slice in QK
        # and its V/O columns in PV.
        tid, wave_id, lane, _, _ = utils.wave_lanes(WAVE)
        lanes = flex_gemm.Lane(tr.dtype, lane)
        q_tile_in_block = wave_id // shards
        shard_id = wave_id % shards
        wave_q_offset = q_tile_in_block * MMA
        shard_qk_off = shard_id * fx.Index(tr.qk_slice)
        shard_vo_off = shard_id * fx.Index(tr.vo_slice)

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
        head_q, q_tile_idx = utils.grid_q_tile(num_head_q,
                                               max_seqlen_q,
                                               block_m,
                                               lpt=tr.lpt_tile_order,
                                               renumber=_renumber)
        start_q = q_tile_idx * block_m

        # Under varlen the grid's Q extent is Max_seqlen_q's, so whole blocks
        # land past a short sequence. Their Q base is clamped too: it folds into
        # the 64-bit base, past the allocation for a packed tensor.
        _alive = fx.Int32(start_q) < seqlen_q_i32
        _q_start_addr = fx.Index(start_q if _alive else fx.Index(0))

        # GQA: query heads share a KV head in groups of num_head_q / num_head_k.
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
        # Stored at the A copy's coordinates, not by the copy: its block views
        # spill 54 more VGPRs at hd 512 (`flex_gemm.TrLoadPlan`).
        v_load_plan = gemm_load_plan(pv, lanes=lanes, wave=wave_id, store_by_copy=False)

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
                                               block_m,
                                               block_n,
                                               _alive)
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

        # ---- Q: resident B packs of this wave's head-dim slice ----
        # The lane's Q row and its columns per k-step, within the slice.
        q_n, q_k = flex_gemm.b_coords(qk, lanes)
        ctx.q_rows = [start_q + wave_q_offset + q_n[0]]
        ctx.q_row_i32s = [fx.Int32(r) for r in ctx.q_rows]
        # Rows within the tile: the 64-bit offset stays small.
        q_rows_in_tile = [wave_q_offset + q_n[0]]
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
                                                      col0=shard_qk_off,
                                                      live=_sees_kv)

        # Softmax constants; the hooks read the rest from ctx.
        ctx.c_neg_inf = fx.Float32(float("-inf"))
        # The KV column of each S value in the tile at `kv` (S^T's A rows),
        # flattened, in kv's type; emitted where the hooks ask.
        ctx.s_cols = lambda qt, kv: [c for o in flex_gemm.acc_coords(qk, lanes, qt, kv) for c in o]
        ctx.seqlen_q = seqlen_q_i32
        ctx.seqlen_k = seqlen_k_i32

        # The cross-wave S reduction, run by `softmax.reduce` between QK and the
        # softmax: every shard of a Q tile ends up with the summed S.
        ctx.reduce_s = lambda accs: utils.reduce_s_across_shards(accs,
                                                                 lds_byte_base=lds_bytes,
                                                                 byte0=red_byte0,
                                                                 wave_id=wave_id,
                                                                 lane=lane,
                                                                 shard_id=shard_id,
                                                                 q_tile_in_block=q_tile_in_block,
                                                                 num_shards=shards,
                                                                 f32_per_wave=tr.red_f32_per_wave,
                                                                 warp_size=WAVE,
                                                                 fastmath=fastmath,
                                                                 barrier_before=red_aliases_k,
                                                                 barrier_after=not red_aliases_k,
                                                                 # 2 shards: no `reassoc` on the pair,
                                                                 # or the shards' S may round apart
                                                                 in_order_pair=True)

        # ---- prologue: the first tile's K and V (chunk 0) -> VGPRs, if a tile is walked ----
        _live = fx.Index(fx.Int32(1) if _sees_kv else fx.Int32(0))
        _nk = flex_gemm.n_load(qk)
        _zeros = [Vec.filled(flex_gemm.VEC, 0.0, elem).ir_value() for _ in range(_nk + flex_gemm.n_load(pv))]

        def load_first():
            return (gemm_prefetch(qk, k_load_plan, qk_cols, fetch_k(_first_col))
                    + gemm_prefetch(pv, v_load_plan, vo_cols, fetch_vt(_first_col), tr.d_offset))

        _first = ctx.first_tile(load_first, _live, _zeros)
        ctx.k_regs = _first[:_nk]
        ctx.v_regs = _first[_nk:]
        ctx.m = [fx.as_ir_value(fx.Float32(softmax.M_INIT))]
        ctx.l = [fx.as_ir_value(fx.Float32(0.0))]
        ctx.o = [[fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) for _ in range(chunks * per_chunk)]]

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
            # QK(j) over this wave's slice, then S summed over the shards.
            s_accs = gemm_stream(qk, k_read_plan, qk_cols, lds_kv, q_packs, col0=shard_qk_off)
            s_accs = softmax.reduce(ctx, s_accs)
            # The online softmax; every chunk's O is rescaled.
            s = softmax.scores(ctx, s_accs[0], kv_start, masked, 0)
            m_new, corr = softmax.head(ctx, s, ctx.m[0])
            p, ctx.l[0] = softmax.tail(ctx, s, m_new, corr, ctx.l[0])
            ctx.m[0] = m_new
            o = softmax.rescale(ctx, ctx.o[0], corr)
            if const_expr(tr.dropout):
                # After l (the undropped sum, which LSE needs), before PV.
                p = softmax.dropout(ctx, p, kv_start, 0)
            p_packs = [softmax.packs(ctx, p)]
            # PV(j) chunk by chunk: V(j, c) -> LDS, then the next chunk's loads
            # (V(j+1, 0) after the last), in flight over PV(j, c).
            v_regs = ctx.v_regs
            for c in range_constexpr(chunks):
                gemm_stage(pv, v_load_plan, vo_cols, lds_kv, v_regs, prefetched=True)
                gpu.barrier()
                if const_expr(c + 1 < chunks):
                    v_regs = gemm_prefetch(pv,
                                       v_load_plan,
                                       vo_cols,
                                       fetch_vt(kv_start),
                                       (c + 1) * tr.chunk_cols + tr.d_offset)
                else:
                    ctx.v_regs = gemm_prefetch(pv, v_load_plan, vo_cols, fetch_vt(kv_next), tr.d_offset)
                o_c = o[c * per_chunk:(c + 1) * per_chunk]
                o_c = gemm_stream(pv, vt_read_plan, vo_cols, lds_kv, p_packs, [o_c], col0=shard_vo_off)[0]
                o = o[:c * per_chunk] + o_c + o[(c + 1) * per_chunk:]
                if const_expr(c + 1 < chunks):
                    # Every wave is done reading this chunk before the next overwrites it.
                    gpu.barrier()
            ctx.o = [o]

        ctx.tiles(iteration, regions, block_n)

        # ---- epilogue: LSE (shard 0's lane holding a row's first columns, of
        # in-bounds rows, if LSE is not null), O / l ----
        _lse_writer = ((fx.Int64(fx.ptrtoint(LSE)) != fx.Int64(0))
                       & (q_k[0] == fx.Index(0))
                       & (shard_id == fx.Index(0)))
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
            # O^T's A rows: each output tile's first head-dim column in this
            # wave's slice; chunk c's tiles chunk_cols further on per chunk.
            cols = [o[0] for o in flex_gemm.acc_coords(pv, lanes, qt, shard_vo_off)]
            d_cols = chunk_columns(cols, chunks, tr.chunk_cols)
            flex_gemm.store_acc(fastmath,
                          accs,
                          inv_l_v,
                          ctx.q_in_bounds[qt],
                          o_ap,
                          write_o,
                          q_rows_in_tile[qt],
                          d_cols,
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
        num_q_tiles = (fx.Index(max_seqlen_q) + block_m - 1) // block_m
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
        launcher.launch(grid=(fx.Index(num_head_q), num_q_tiles, nseq_idx),
                        block=(tr.block_size, 1, 1),
                        stream=stream)

    return host.make_fwd_launch(launch_flash_attn_aiw,
                                causal_type=causal_type,
                                host_causal_type=host_causal_type,
                                bias_type=1 if tr.bias else 0,
                                dropout=tr.dropout,
                                padded_head=tr.padded,
                                sm_scale=tr.sm_scale,
                                strides_constexpr=tr.strides_constexpr)

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Tuning policy for the gfx1201 backward-dQ kernel: which knobs, for which shape.

Apart from the kernel (``dq.py``, one body for every head dim) the
way ``tuning_fwd.py`` is apart from the forward bodies, and for the same
reason: the kernel file is about correctness and this one is about speed. They
change on different evidence -- a number here moves when a sweep says so, and
nothing here can make a build *wrong*, only slow.

It imports nothing from ``flydsl``, so it is trivially stable-only and can be
read (or edited) without a GPU in the room. The forward tuning module has the
same property; keep it.

**Two rounds of tuning.** The first swept four knobs at B=1 H=8 N=4096 f16
in both masking modes, under the head-fastest grid: the wave count and
``kt_lds_layout`` on a single un-interleaved run, and ``shards`` and
``sched_strategy`` interleaved over 3 reps at the two sharded widths. The
second (stage 2, long sequences) re-swept every knob at B=2 H=32 N=8192 bf16
under the grid order it introduced, interleaved in one process, 3-5 reps,
medians, FlyDSL 0.4.2: it rewrote the grid order, and the head dims 192 and
up. Its tables say "stage 2"; the older ones describe the head-fastest grid
and the shapes they were measured at.

One caveat on the un-interleaved numbers: they come from one run each, and
``sdpa_lore_gfx1201.md`` records that this board drifts about 5% -- measured
here at up to 15% between whole-script runs of the *same* build -- so
alternatives closer than that are not separated. The effects kept below are
much larger than that where they matter at all.
"""

from dataclasses import dataclass, replace

from fmha_knobs import knobs_of, pinned
from fmha_meta import FmhaInputMetadata
import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import aotriton.template_instantiation as ati
from .knobs import BwdDqKnobs

# ---------------------------------------------------------------------------
# The compiled tile widths.
#
# The ladder now matches the forward's top. A dQ wave carries, per lane and per
# head-dim shard:
#
#   q packs    slice / 4  VGPRs   (slice/16 operands of v8f16)
#   dO packs   slice / 4  VGPRs
#   dq accs    slice / 2  VGPRs   (slice/16 accumulators of v8f32)
#
# with `slice = head_dim / shards`, i.e. `slice` VGPRs before the S and dP
# accumulators, the addressing, and the LDS staging registers. Unsharded that
# is `head_dim`, which is why 256 already sits exactly on the 256-VGPR wall
# (measured: 256 VGPRs, 132 bytes of scratch, 133 spill instructions) and why
# 512 -- which would need 544 -- is not merely slow but inexpressible.
#
# `shards` is the whole answer. It is the same mechanism the forward uses and
# it applies more cleanly here, because GEMM1's reduction axis and GEMM3's
# output axis are *the same axis*: a wave that reduces over head-dim columns
# [s*slice, (s+1)*slice) also owns exactly those columns of dQ, so one offset
# drives Q, dO, K, V, K^T and the output store, and the shards' output stores
# are disjoint. The price is a cross-shard LDS reduction of the partial S and
# dP -- twice the forward's, which reduces S only.
# ---------------------------------------------------------------------------

_BLOCK_DMODEL_LADDER = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)

MAX_HEAD_DIM = _BLOCK_DMODEL_LADDER[-1]


def _round_to_ladder(head_dim: int) -> int:
    """Smallest compiled tile width covering `head_dim`."""
    for w in _BLOCK_DMODEL_LADDER:
        if w >= head_dim:
            return w
    raise ValueError(f"head_dim {head_dim} exceeds the largest compiled tile ({MAX_HEAD_DIM})")


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

# Q rows a single wave owns. Fixed by the WMMA tile, not a choice: one 16x16
# WMMA per (Q row block, KV column block), and this kernel does not implement
# the forward's ROW_SUBTILES knob.
_ROWS_PER_WAVE = 16

# Which workgroups run side by side (`tile_fastest_kv_bytes`, the forward's
# knob and `utils.grid_q_tile`). The grid is (head, q tile, batch), head
# fastest, so the workgroups resident at once are one q tile of many heads,
# each streaming its own head's K and V. Every workgroup reads the whole KV
# sequence: 2 * seqlen_k * head_dim elements per BLOCK_M rows of work, 1.5 *
# BLOCK_M flops per byte, so where the K and V do not fit the cache the
# narrow-BLOCK_M builds sit on DRAM bandwidth (hd 384/512, BLOCK_M 32 at the
# time: 28-31 TFLOPS, 0.6 TB/s). Renumbering the blocks so consecutive ones
# are q tiles of one head lets them read the same K and V nearly in step,
# from the cache. The lanes and the arithmetic do not change: bitwise the
# same.
#
# Stage 2, TFLOPS head-fastest -> renumbered, B2 H32 S8192 (5 reps up to 224,
# 3 above; 256-512 on the builds of the time: 256 unsharded at 16 waves,
# 384/512 at 4 shards), non-causal / causal, with one batch entry's K and V:
#
#   head_dim  K+V MiB  non-causal       causal
#   16          16     70.6 ->  70.9   71.0 -> 68.8
#   32          32     87.0 ->  88.0   84.9 -> 83.2
#   48          48     90.0 ->  92.1   88.4 -> 87.9
#   64          64     96.1 ->  99.0   96.4 -> 96.4
#   80          80     88.5 ->  92.8   87.7 -> 89.6
#   96          96     86.7 ->  96.0   87.8 -> 91.7
#   128        128     91.7 -> 100.5   92.0 -> 96.4
#   160        160     71.2 ->  69.4   70.0 -> 74.3
#   192        192     75.0 ->  74.6   74.3 -> 78.4
#   224        224     47.1 ->  52.4   46.0 -> 51.3
#   256        256     55.6 ->  57.6   60.7 -> 64.7
#   384        384     28.3 ->  54.7   30.0 -> 54.9
#   512        512     30.8 ->  58.7   42.6 -> 59.2
#
# Where the K and V fit the cache there is nothing to gain, and the order
# costs: B16 H32 S1024 (8-64 MiB) non-causal, 64/128/192/256/384 lose 1-5%
# renumbered (192: 87.4 -> 83.1); B8 H32 S2048 (16-128 MiB), 64-256 lose
# up to 2%, while 512 (128 MiB) gains 10% (48.6 -> 53.7). Causal at hd 48/64
# loses up to 3% at S8192 (48/64 MiB) and gains 2-4% at S16384 (96/128 MiB:
# 86.5 -> 88.5, 93.4 -> 97.1). So it is the forward's run-time test, one
# batch entry's K and V (num_head_k * max_seqlen_k * 2 * head_dim * 2 bytes)
# over the last-level cache, 64 MiB, with one exception: 160 non-causal
# loses 7.6% renumbered at S8192 (160 MiB; 68.9 -> 63.7) and gains 6% at
# S16384 (320 MiB; 65.9 -> 70.0), a register-allocation cliff of a build,
# so its threshold was 256 MiB while it ran 8 waves.
#
# Under the renumbering the two masking modes of 384 and 512 agree; under
# head-fastest hd 512 causal ran 38% faster than non-causal, which is how the
# layout-API port could move one mode (+12.5%) and not the other: the build
# was bound by K/V traffic, whose cache behaviour the schedule's timing moves.
#
# The 160 exception went with its 8-wave build. At 4 waves (`_NUM_WAVES_BY_HEAD_DIM`)
# the 64 MiB test is the better one at every shape measured, and 256 MiB
# would cost 4 waves 20% at B2 H32 S8192 (non-causal TFLOPS, 4 waves: 256 MiB
# -> 64 MiB): B2 H32 S8192 59.4 -> 94.0, B1 H16 S8192 86.4 -> 93.0, B4 H32
# S4096 79.3 -> 87.7, B8 H32 S2048 84.4 -> 84.3, B1 H16 S16384 83.8 -> 92.8.
_TILE_FASTEST_KV_BYTES = 64 << 20
_TILE_FASTEST_KV_BYTES_BY_BUILD: dict[tuple[int, bool], int] = {}


def default_tile_fastest_kv_bytes(head_dim: int, causal: bool) -> int:
    """K and V bytes of one batch entry past which the grid is renumbered."""
    return _TILE_FASTEST_KV_BYTES_BY_BUILD.get((head_dim, causal), _TILE_FASTEST_KV_BYTES)

# Waves per workgroup, i.e. BLOCK_M / 16.
#
# The trade is *not* the forward's. Here a wave's register cost does not depend
# on the wave count at all -- every wave owns 16 Q rows whatever BLOCK_M is --
# so more waves is purely: fewer workgroups, hence less K/V global traffic and
# fewer LDS stagings per KV tile, against more waves sharing one workgroup's
# LDS bandwidth and a coarser Q tail. The measured curve is accordingly much
# flatter than the forward's, with two cliffs.
#
# TFLOPS, B=1 H=8 N=4096 f16, non-causal / causal:
#
#   head_dim    w2           w4           w8           w16          chosen
#   16       51.3/34.5    48.6/38.9    53.9/45.5    54.0/51.2       16
#   32       62.7/62.4    70.6/60.7    75.5/78.5    70.2/66.8        8
#   48          --        79.6/71.7    82.9/83.3    77.2/65.8        8
#   64       75.6/74.5    85.6/89.9    89.8/88.0    83.2/74.3        8
#   80          --        86.1/80.5    92.8/86.5    94.4/86.4        8
#   96          --        86.6/83.9    90.2/87.4    85.6/78.3        8
#   128      35.8/39.2    93.9/90.8    99.5/93.2    94.5/83.7        8
#   160         --        50.0/52.2    90.5/84.1    87.3/76.8        8
#   192      41.4/42.0    75.3/81.8    26.7/23.1    92.8/83.6       16
#   224         --        46.4/44.4    26.0/20.8    91.2/44.8       16
#   256      13.9/15.2    39.9/40.6    65.0/58.8    72.0/60.9       16
#
# The two collapses -- 128 at w2, and 192/224 at w8 -- are three to four times
# slower than their neighbours, far outside the board's drift, and they are the
# reason this is a table rather than a constant. They are almost certainly
# spills (the 192/224 pair spills at 8 waves and *recovers* at 16, which is the
# same non-monotone shape the forward's `_KV_ADDR_HOIST_HEAD_DIMS` comment
# describes: whether a hoist or a wider tile survives is decided by the
# register allocator one width at a time). Not confirmed against an ISA dump.
#
# 80 is a coin toss (w16 is +1.7% non-causal and -0.1% causal, inside the
# drift) and stays at the default rather than gaining an entry for noise.
#
# 384 and 512 are the sharded widths, where `num_waves` no longer means
# BLOCK_M: a workgroup is `num_waves / shards` Q row sub-tiles, so 8 waves at
# 4 shards is BLOCK_M 32. Interleaved, 3 reps, same shape, TFLOPS non-causal /
# causal:
#
#   head_dim   4 waves (m16)   8 waves (m32)   16 waves (m64)
#   384             --          35.1/36.1       31.8/31.9
#   512        10.8/11.9        24.1/28.5       LDS: 65792 B
#
# The 4-wave collapse at 512 is 2.2x, far outside the drift, and it is not a
# register effect -- per-wave pressure is identical at every wave count. It is
# K/V global traffic: BLOCK_M 16 quadruples the workgroup count over BLOCK_M
# 64 and every workgroup re-reads the whole KV sequence. 16 waves does not
# help either (measured at 384, -10%) and at 512 does not fit: the reduction
# buffer scales with the wave count and stops aliasing V.
#
# 8 waves was therefore the answer at both, from opposite directions.
#
# Stage 2 moved 256 and 384 to 2 shards (see `_SHARDS_BY_HEAD_DIM`), where the
# wave count was swept again, renumbered, BLOCK_N 16, TFLOPS non-causal /
# causal:
#
#   head_dim   w4 (m32)    w6 (m48)    w8 (m64)    w10 (m80)   w12 (m96)   w16 (m128)
#   256       72.5/70.9   64.8/57.9   81.9/80.5   66.2/61.0   70.3/--     69.9/--
#   384          --          --       58.3/58.5   45.7/44.1   61.5/59.4   49.7/--
#
# (384: w12 with `kv_addr_hoist` off, the setting that ships, the others
# with it on; w12 with the policy's scheduler attribute too is 71.0/70.7.)
# Not monotone, so a table: the winners keep their registers (256 at w8: 235
# VGPRs, no spill; 384 at w12: 256 VGPRs, 0-8 bytes of scratch).
#
# 160 at 4 waves (BLOCK_M 64), from the short-sequence sweep (2026-12-09,
# B*H*pairs fixed, Sq x Sk 16..8192, bf16): 4 against 8 waves is 1.08-1.58x
# on every cell, non-causal and causal (geomean 1.33 / 1.28), and at long
# lengths with the 64 MiB tile-fastest test (`_TILE_FASTEST_KV_BYTES`),
# interleaved, 0.4.2, TFLOPS 8 -> 4 waves non-causal / causal: B2 H32 S8192
# 74.5 -> 94.0 / 75.8 -> 91.3, B1 H16 S16384 77.1 -> 92.8 / 77.1 -> 92.9,
# B1 H4 S32768 77.8 -> 91.4 / 80.0 -> 94.0. Bitwise the same: a wave owns 16
# Q rows whatever the count.
_NUM_WAVES_BY_HEAD_DIM: dict[int, int] = {16: 16, 160: 4, 192: 16, 224: 16, 256: 8, 384: 12, 512: 8}
_DEFAULT_NUM_WAVES = 8

# Head-dim shards: waves cooperating on one Q row sub-tile, each holding only
# `head_dim / shards` columns of Q, dO and the dQ accumulator.
#
# 1 everywhere it fits, because sharding is not free: it buys registers with
# two cross-shard LDS reductions per KV tile and three extra barriers. It is
# switched on only where the unsharded form does not exist -- 384 would need
# 384 VGPRs of operands and 512 would need 512, against a 256-VGPR file.
#
# 4 and not 2 at both widths: 2 shards leave a 192-wide slice at 384 and a
# 256-wide one at 512, which are the register profiles of the unsharded 192 and
# 256 builds -- and 256 unsharded already spills 132 bytes. 4 shards give
# 96- and 128-wide slices, and unsharded 128 measures 221 VGPRs with no spill.
# Measured, 4 shards: 384 comes out at 217 VGPRs and 512 at 254, both with
# **zero** spill.
#
# 8 is worse, and not for the reason the register table would suggest. It
# halves the slice again (512 would be 64 wide) but it also halves BLOCK_M at
# a fixed wave count, and BLOCK_M is what this kernel is sensitive to: 8
# shards at 8 waves measured 13.8/14.0 TFLOPS at 512 against 24.1/28.5 for 4.
# Going to 16 waves to recover BLOCK_M does not fit -- the reduction buffer
# scales with the wave count.
#
# Stage 2 (renumbered grid) turned two of these around. 256 unsharded sits
# on the register wall (256 VGPRs, 135-205 spilled, 544-616 bytes of
# scratch, about 20 scratch accesses per KV tile); 2 shards make it the 128
# profile (235 VGPRs, no spill). And 384 at 2 shards (a 192-wide slice) beats
# 4 (96 wide), against the expectation above: 4 shards spend 18 WMMAs per
# wave per KV tile against about 390 instructions and 8 barriers, so the
# fixed per-tile cost (the reduction, the softmax, the barriers) dominates.
# TFLOPS, non-causal / causal:
#
#   head_dim   before                       after
#   256        57.6/64.7 (1 shard, w16)     81.9/80.5 (2 shards, w8, BLOCK_N 16)
#   384        54.7/54.9 (4 shards, w8)     71.0/70.7 (2 shards, w12, BLOCK_N 16)
#
# 192 at 2 shards loses (59.1 at w8, 77.4 at w16, against 90.0 unsharded with
# the transposed K^T and the prefetch) and 128 too (75.3 against 100.4). 512
# stays at 4: 2 shards would be the 256-wide slice, the wall again.
#
# Numerics: sharding changes the S and dP summation (two partial sums over
# the head dim, added across waves in the fixed `add_in_order` tree), so 256
# and 384 round differently from their previous builds; every shard of a row
# still holds the same bits (`tests/test_head_dim_slices.py`).
_SHARDS_BY_HEAD_DIM: dict[int, int] = {256: 2, 384: 2, 512: 4}
_DEFAULT_SHARDS = 1

# KV columns per tile.
#
# 32 everywhere except 512, and the exception is arithmetic rather than
# tuning. K and V are both staged row-major and padded by 4 elements, so the
# pair costs `2 * BLOCK_N * (head_dim + 4) * 2` bytes: at head_dim 512 and
# BLOCK_N 32 that is 66048, over the 64 KiB workgroup cap, and even removing
# the padding entirely lands on exactly 65536 with no room for the reduction
# buffer. BLOCK_N 16 halves it to 33024 and leaves the padding intact.
#
# The sharded widths take it too, for their reduction scratch: one f32 slot
# per S and dP value per wave, `num_waves * 2 * BLOCK_N * 16 * 4` bytes, which
# at BLOCK_N 32 and 8 waves is another 32 KiB. 256 at 2 shards, 8 waves, would
# need 33280 + 32768 bytes; 384 at 12 waves already uses 49408 at BLOCK_N 16.
#
# Everywhere else 32 stands. BLOCK_N is the width of the S and dP
# accumulators, which are *dead* register pressure in this kernel -- unlike the
# forward, where a wider tile amortises the per-tile softmax. Widening it would
# add 2 * BLOCK_N/16 * 8 VGPRs against a head_dim-proportional budget that is
# already the binding constraint. Revisit only at head_dim <= 32.
#
# 224 is that constraint made visible: at BLOCK_N 32 (16 waves) it spills 113
# VGPRs, and 16 frees the S and dP accumulators that tip it. Short-sequence
# sweep (2026-12-09, Sq x Sk 16..8192, bf16, BLOCK_N 32 -> 16): 1.23-2.40x on
# every cell, non-causal. Long, interleaved, 0.4.2, TFLOPS non-causal / causal:
# B2 H32 S8192 54.5 -> 71.1 / 52.5 -> 81.4, B1 H16 S16384 53.4 -> 72.6 / 54.6 -> 83.4,
# B1 H4 S32768 52.6 -> 73.1 / 54.3 -> 85.5. A numerics change: dQ sums over
# KV tiles of 16 columns instead of 32, a different order.
_BLOCK_N_BY_HEAD_DIM: dict[int, int] = {224: 16, 256: 16, 384: 16, 512: 16}
_DEFAULT_BLOCK_N = 32

# How K reaches GEMM3 (`dq += K^T @ dS^T`).
#
#   "scalar"      read K^T out of the row-major K tile with 8 strided 16-bit
#                 LDS loads per operand. No extra LDS, no extra global traffic,
#                 head_dim scalar LDS reads per KV tile per wave.
#   "transposed"  stage a second, transposed copy K^T[d][kv] with
#                 `global_load_tr_b128`, exactly as the forward stages V^T, and
#                 read one vector per operand. Costs a second full K global
#                 load and `head_dim * (BLOCK_N + 4)` more elements of LDS.
#
# The forward measured the equivalent choice for V at +2.7% at N >= 4096, on a
# loop that reads V *once* per operand, and the expectation here was a larger
# win because GEMM3 does 8 scalar reads per operand. **The opposite happened.**
# TFLOPS, B=1 H=8 N=4096 f16, scalar -> transposed:
#
#   head_dim   non-causal        causal        ratio (nc / c)
#   64        86.7 -> 87.7    90.6 -> 88.4     1.01 / 0.98
#   128       93.5 -> 56.4    91.0 -> 55.9     0.60 / 0.61
#   256       39.9 -> 23.3    40.4 -> 20.5     0.59 / 0.51
#
# So the transposed arm is a wash at 64 and loses 40-50% from 128 up. The
# forward's V^T pays for itself because V is loaded once either way; here K^T
# is a **second** full K tile -- a second global load and
# `head_dim * (BLOCK_N + 4)` more LDS -- to serve a GEMM that already had the
# data resident. The LDS reads it saves are cheaper than the traffic it adds,
# and the gap grows with head_dim exactly as the extra tile does.
#
# Kept as a knob rather than deleted: the two arms are bitwise identical, so
# it is a free A/B for anything that changes the LDS or traffic budget (a KV
# prefetch, a wider BLOCK_N, a fused dK/dV that has K^T resident anyway).
#
# Stage 2: the renumbered grid did change that budget. The second K load
# now comes mostly from the cache, and the arm pays where the scalar reads
# are the bulk of the LDS work. TFLOPS, renumbered, non-causal / causal,
# scalar -> transposed (and both arms with the prefetch):
#
#   head_dim   scalar       transposed    prefetch     both
#   64         99.5/--      97.8/--       97.8/--        --
#   128       101.0/--      95.4/--       96.0/--        --
#   160        69.8/73.8    43.5/47.1     47.9/49.4    39.1/37.8
#   192        75.6/77.4    81.5/83.4     88.0/87.1    90.3/91.6
#   224        52.2/50.2    36.2/49.2     42.8/41.3    41.3/39.5
#   256        56.9/63.2    67.0/70.6     53.8/52.6    56.8/56.6  (unsharded)
#
# So 192 takes both arms (+19%), and only 192: its neighbours collapse
# (160 and 224 by a third, the register-allocator cliffs again; hd192 with
# both is at 256 VGPRs and 20 bytes of scratch). 256 gains from the
# transposed arm unsharded but not at 2 shards (74.6 against 79.5 scalar),
# nor at 384 2 shards (54.7 against 57.7) or 512 (58.5 against 58.9 under
# max-memory-clause, 29.2 against 60.2 under the default scheduler).
# A third arm was tried and dropped: K^T stored transposed from K's own
# registers (sixteen 16-bit LDS stores per thread at hd 128, no second
# load), 83.3 against 101.6 at 128 and 60.8 against 67.8 (transposed) at 256
# unsharded: the scattered 16-bit stores conflict on the banks.
_KT_LDS_LAYOUT_BY_HEAD_DIM: dict[int, str] = {192: "transposed"}
_DEFAULT_KT_LDS_LAYOUT = "scalar"

# Distance-1 K/V prefetch, as the forward's `k_prefetch_dist`/`v_prefetch_dist`.
#
# 0 until measured. The loop today issues both global reads inside the barrier
# pair and waits on them immediately: at head_dim 128 the ISA puts 0..4
# instructions and **zero** WMMA between each `global_load` and the
# `s_wait_loadcnt` that consumes it, where the forward gets 35-36 instructions
# and 7 WMMA, plus two loads it does not wait on at all. So the latency is
# fully exposed here and there are three GEMMs per tile to hide it behind --
# one more than the forward has.
#
# The carry is cheap: 1-2 batches each for K and V at every head_dim on the
# ladder, so 8-16 VGPRs. dQ measures 150/221/231/256 VGPRs at head_dim
# 64/128/192/256, so it fits everywhere except 256, which already spills 132.
#
# Stage 2 measured it at every width under the renumbered grid (table at
# `_KT_LDS_LAYOUT_BY_HEAD_DIM`, and at the sharded widths: 75.5 against 79.5
# at 256, 50.7 against 57.7 at 384, 60.1 against 60.2 at 512). With K and V
# mostly in the cache the exposed latency is short, and the carry's registers
# cost more than it hides, except at 192, where it takes the whole gain with
# the transposed K^T.
_KV_PREFETCH_DIST_BY_HEAD_DIM: dict[int, int] = {192: 1}
_DEFAULT_KV_PREFETCH_DIST = 0

# Distance-1 bias prefetch: a bias build loads B(j+1) at the top of tile j and
# carries it, so the bias's DRAM latency hides behind a whole iteration rather
# than the S and dP GEMMs alone. The bias is a (B, H, Sq, Sk) stream read once,
# and with dB written once it is most of this kernel's traffic.
#
# Bitwise against distance 0 (`ab.py`, every bias case, 0.4.2 and 0.5.4):
# the arm computes the exponent with explicit `fma`s in distance 0's order
# (`softmax_dq.p_carried_bias`). Written as one reassociable expression it
# was not: LLVM's Reassociate ranked the carried bias (a loop-header phi)
# below s * scale, so -lse2 joined bias * log2(e) instead of s * scale, a
# different rounding (the README, "Under `reassoc`").
#
# Interleaved in one process, 5 rounds per run, medians, bf16 bias, pitch Sk,
# FlyDSL 0.4.2, navi48-3, TFLOPS 0 -> 1 (the first of three runs at S8192 and
# of two at S16384; the others agree within 0.6 TFLOPS, except 192 with the
# prefetch, 26.8-29.8, and 384 at S16384, 19.1-20.7 without):
#
#   head_dim        48    64    80    96    128   160   192   224   256   384   512
#   B2 H32 S8192   24.7  30.9  30.3  17.6  61.7  39.2  30.5  31.2  52.9  28.6  12.2
#               -> 25.8  31.8  31.5  35.4  62.4  38.9  26.8  30.8  56.5  32.1  18.6
#   B1 H16 S16384  21.8  26.9  25.1  15.0  55.3  37.4    -   29.2  40.0  20.7   9.7
#               -> 23.0  28.5  25.4  28.4  56.2  35.2    -   29.8  44.7  25.9  14.3
#   B1 H4 S32768     -   24.3    -   19.6  43.6    -     -     -   42.3  21.8   5.1
#               ->   -   24.4    -   26.4  43.5    -     -     -   44.1  26.3  16.3
#
# FlyDSL 0.5.4 (B2 H32 S8192): 64 30.9 -> 32.5, 96 18.1 -> 35.4, 256 52.9 ->
# 57.7, 384 26.3 -> 31.8, but 512 21.9 -> 18.8: there distance 0 does not
# collapse as it does on 0.4.2 (12.2). Revisit 512 when the pin moves.
#
# On where it gains at both lengths. 160 and 192 lose (the carry's registers:
# 192 is the transposed-K^T build at 256 VGPRs), 224 is within noise either
# way. 16 and 32 lost in the first measurement (16 waves, 32's spills) and stay
# off. 96 at distance 0 is an outlier of its own (17.6 against 64's 30.9 at
# S8192); the prefetch build does not have it.
_BIAS_PREFETCH_HEAD_DIMS: frozenset[int] = frozenset({48, 64, 80, 96, 128, 256, 384, 512})


def default_bias_prefetch_dist(head_dim: int, bias: bool) -> int:
    """0 or 1: a bias build's next-tile bias carried in VGPRs; 0 without a bias."""
    return int(bool(bias) and head_dim in _BIAS_PREFETCH_HEAD_DIMS)


# dB's v8 stores non-temporal (a streaming hint; the values are the same).
#
# Interleaved, B1 bf16 bias, FlyDSL 0.4.2, TFLOPS, temporal -> non-temporal:
#
#   head_dim  shape        pitch 8192 (Sk)    pitch Sk + 64
#   64        H32 S8192    26.0 -> 31.8       28.4 -> 29.9
#   128       H32 S8192    42.8 -> 49.7       -
#   256       H8  S16384   33.9 -> 29.3       -
#
# At 64 and 128 it keeps the bias rows dB would evict (a 128-byte bias line
# serves two tiles); at 256, which spills, it loses. Larger head dims are
# unmeasured and stay temporal.
_DB_NONTEMPORAL_MAX_HEAD_DIM = 128


def default_db_nontemporal(head_dim: int) -> bool:
    """Whether a bias build stores dB non-temporal at this head_dim."""
    return head_dim <= _DB_NONTEMPORAL_MAX_HEAD_DIM


# Zeros in dQ's head-dim slack. Under the 8xD contract the caller owns
# ceil8(hdim) columns, so dQ's columns [hdim, ceil8(hdim)) may hold anything;
# the derived K^T zeroes K's slack on its masked loads and so writes 0 there,
# the transposed K^T (192: `global_load_tr_b128`, whose lane holds 8 KV rows
# of one head-dim column, so no per-element column mask) reads the caller's
# K slack and writes dS.K^T of it. On, a padded transposed build zeroes the
# K^T rows past hdim as they arrive: a lane's v8 is one row, so one compare
# and a whole-vector select per block (`flex_gemm.gemm_zero_rows`).
#
# Off: it is not free at the one width that uses it. The padded 192 build
# already spills (126 VGPRs spilled at hd 187 non-causal) and every extra live
# value moves its allocation. Interleaved, 7 rounds, B2 H32 S8192 bf16, 0.4.2,
# TFLOPS off -> on (unpadded builds emit no code: ISA identical):
#
#   where the 0 is made                 hd 187 non-causal   causal
#   at the K^T load (this one)           64.6 -> 63.0 (-2.6%)  86.3 -> 86.3
#   in the epilogue, f32 or bf16 select  64.1 -> 53.8 (-16%)   85.9 -> 80.2 (-7%)
#   hd 192 unpadded                      89.8 -> 89.6          91.7 -> 91.7
#
# The epilogue form runs once per kernel, yet it costs more: it lengthens no
# loop, but its selects change the whole kernel's register allocation
# (spilled VGPRs 126 -> 149 with the bf16 select; 134 at the load). A caller
# that wants zeros pins the knob on.
_ZERO_DQ_SLACK = False


def default_zero_dq_slack(head_dim: int) -> bool:
    """Whether a padded build writes 0 into dQ's head-dim slack."""
    return _ZERO_DQ_SLACK


# LLVM's `amdgpu-sched-strategy` function attribute. Unset ("" -> the default
# GCN scheduler) everywhere except head_dim 512.
#
# Interleaved, 3 reps, B=1 H=8 N=4096 f16, TFLOPS default -> max-memory-clause:
#
#   head_dim   non-causal        causal
#   384       35.1 -> 35.0    36.1 -> 35.0
#   512       23.8 -> 36.1    27.8 -> 35.9
#
# So it is worth +52% / +29% at 512 and nothing at 384, on two builds that
# differ only in width -- same 4 shards, same BLOCK_N 16, same 8 waves. The
# forward's copy of this knob is gated the same way and its comment gives the
# mechanism: the default scheduler sinks each `ds_load` next to its consuming
# WMMA and the WAR dependency then forces a full `s_wait_dscnt` drain between
# every pair. 512 is the width where this kernel's LDS reads per KV tile are
# densest, so it is where the drains cost the most.
#
# `kv_prefetch_dist=1` reaches the same place from the other side (36.2 / 34.3
# at 512, measured in the same run) and the two do not compose -- together they
# give 36.0 / 36.2, i.e. neither adds to the other. That is the signature of
# both fixing one bottleneck: exposed load latency. The scheduler attribute is
# preferred because it costs no registers and no loop-carried values.
#
# Stage 2, renumbered: with the loads mostly cache hits that bottleneck is
# gone, and at 512 the default scheduler is now ahead (60.2/59.7 against
# 59.0/58.7, 5 reps). The attribute moves to 384 at 2 shards, 12 waves,
# where it is worth +15% with `kv_addr_hoist` off (71.0/70.7 against
# 61.5/59.4) and is erratic with it on (64.4/55.1): a build at the register
# wall, where both settings move the allocation.
_SCHED_STRATEGY_BY_HEAD_DIM: dict[int, str] = {384: "max-memory-clause"}


def default_sched_strategy(head_dim: int) -> str:
    """LLVM scheduling strategy at this head_dim; "" is the default scheduler."""
    return _SCHED_STRATEGY_BY_HEAD_DIM.get(head_dim, "")


def default_num_waves(head_dim: int) -> int:
    """Waves per workgroup at this head_dim."""
    return _NUM_WAVES_BY_HEAD_DIM.get(head_dim, _DEFAULT_NUM_WAVES)


def default_shards(head_dim: int) -> int:
    """Waves cooperating on one Q row sub-tile at this head_dim."""
    return _SHARDS_BY_HEAD_DIM.get(head_dim, _DEFAULT_SHARDS)


def default_block_m(head_dim: int) -> int:
    """Q rows per workgroup at this head_dim."""
    return _ROWS_PER_WAVE * (default_num_waves(head_dim) // default_shards(head_dim))


def default_block_n(head_dim: int, causal: bool) -> int:
    """KV columns per tile at this head_dim."""
    return _BLOCK_N_BY_HEAD_DIM.get(head_dim, _DEFAULT_BLOCK_N)


# Whether the KV address hoists `row * stride_seq` out of the loop; see
# `kv_off` in `utils.make_addr_pair` for the two forms.
#
# The forward keys this off head_dim from a measured table. Copying its table
# would be borrowing a conclusion rather than a fact -- the two kernels have
# different loop bodies -- so this one was swept where it was needed, which is
# the two sharded widths. Interleaved, 4 reps, B=1 H=8 N=4096 f16, TFLOPS
# off -> on:
#
#   head_dim   non-causal        causal
#   384       35.0 -> 36.3    35.3 -> 36.3
#   512       36.3 -> 37.6    35.8 -> 37.5
#
# +3 to +5%, which is inside this board's between-run drift and would not be
# believable from one run. It is kept because it is *flat*: every rep after the
# warmup reads 37.6/37.5 against 36.3/35.8 to within 0.1 TFLOPS, which is the
# lore's stated signature of a real effect against drift. 16 to 256 remain
# unswept and off.
#
# Stage 2, renumbered: still on at 512 (60.2/59.7 against 57.4/57.0 off, 5
# reps). Off at 384, whose build changed (2 shards, 12 waves): with the
# scheduler attribute, 71.0/70.7 off against 64.4/55.1 on.
_KV_ADDR_HOIST_HEAD_DIMS: frozenset[int] = frozenset({512})


def _kv_addr_hoist(head_dim: int, causal: bool) -> bool:
    return head_dim in _KV_ADDR_HOIST_HEAD_DIMS


# ---------------------------------------------------------------------------
# The two halves of a build request, `fmha_meta.FmhaInputMetadata` and the
# knobs. Same split as the forward's, for the same reason: a caller states a
# problem, the tuning policy answers with a schedule.
#
# There is only one compiled tile here (`block_dmodel_v` is not read), so it
# covers the wider of `head_dim` and `head_dim_v` and the narrower rides as a
# masked runtime extent, which `padded_head` has to reflect.
# ---------------------------------------------------------------------------


_KNOBS_FALLBACK = BwdDqKnobs(
    fp_mode="noninf",
    lpt_tile_order=True,
)


def resolve_knobs(meta: FmhaInputMetadata, overrides: "BwdDqKnobs | None" = None) -> BwdDqKnobs:
    """The complete configuration for `meta`.

    `overrides` is applied *first*, so a pinned knob participates in deriving
    the ones downstream of it rather than being stamped on afterwards --
    pinning `num_waves` therefore also moves `block_m`.
    """
    s = _KNOBS_FALLBACK.merge(overrides)
    hd = meta.block_dmodel

    if s.shards is None:
        s = replace(s, shards=default_shards(hd))
    if s.sched_strategy is None:
        s = replace(s, sched_strategy=default_sched_strategy(hd))
    if s.num_waves is None:
        s = replace(s, num_waves=default_num_waves(hd))
    if s.block_m is None:
        s = replace(s, block_m=_ROWS_PER_WAVE * (s.num_waves // s.shards))
    if s.block_n is None:
        s = replace(s, block_n=default_block_n(hd, meta.causal))
    if s.kv_addr_hoist is None:
        s = replace(s, kv_addr_hoist=_kv_addr_hoist(hd, meta.causal))
    if s.kt_lds_layout is None:
        s = replace(s, kt_lds_layout=_KT_LDS_LAYOUT_BY_HEAD_DIM.get(hd, _DEFAULT_KT_LDS_LAYOUT))
    if s.kv_prefetch_dist is None:
        s = replace(s, kv_prefetch_dist=_KV_PREFETCH_DIST_BY_HEAD_DIM.get(hd, _DEFAULT_KV_PREFETCH_DIST))
    if s.tile_fastest_kv_bytes is None:
        s = replace(s, tile_fastest_kv_bytes=default_tile_fastest_kv_bytes(hd, meta.causal))
    if s.bias_prefetch_dist is None:
        s = replace(s, bias_prefetch_dist=default_bias_prefetch_dist(hd, meta.bias))
    if s.db_nontemporal is None:
        s = replace(s, db_nontemporal=default_db_nontemporal(hd))
    if s.zero_dq_slack is None:
        s = replace(s, zero_dq_slack=default_zero_dq_slack(hd))
    if s.flat_work_group_size is None:
        s = replace(s, flat_work_group_size=32 * s.num_waves)
    if s.q_heads_per_block is None:
        s = replace(s, q_heads_per_block=1)
    # `block_m`, `num_waves` and `shards` state one fact twice over, so they
    # must agree. A caller who pins only `block_m` gets the wave count that
    # goes with it, at whatever shard count is in force.
    if s.block_m * s.shards != _ROWS_PER_WAVE * s.num_waves:
        if overrides is not None and overrides.num_waves is None:
            _nw = (s.block_m // _ROWS_PER_WAVE) * s.shards
            s = replace(s, num_waves=_nw, flat_work_group_size=32 * _nw)
        else:
            raise ValueError(
                f"block_m ({s.block_m}) must be {_ROWS_PER_WAVE} * num_waves "
                f"({s.num_waves}) / shards ({s.shards}); one wave owns 16 rows "
                f"of one head-dim shard"
            )
    # GQA head packing: whole Q row sub-tiles per head (the forward's check).
    from .tuning_fwd import check_head_packing
    check_head_packing(s.q_heads_per_block, s.block_m, _ROWS_PER_WAVE)
    return s.with_flyc_fields()


@dataclass(frozen=True)
class BwdDqPlan:
    """Everything a host needs for one build, from one call."""

    meta: FmhaInputMetadata
    knobs: BwdDqKnobs


def plan(request: FmhaInputMetadata, overrides: BwdDqKnobs | None = None) -> BwdDqPlan:
    """The one entry point into tuning: the caller's inputs in, a full plan out.

    The rounding up to a compiled tile lands in `BwdDqPlan.meta.block_dmodel`,
    and `meta.padded_head` records whether the real extents differ from it. Both
    overwrite whatever `request` carried.
    """
    if request.bias and (request.causal or request.causal_type):
        raise ValueError(
            "bias and causal masking are mutually exclusive, as in the forward: a bias "
            "already is an additive mask, so the pair has no defined meaning. Fold the "
            "causal pattern into the bias tensor, or drop the bias"
        )
    head_dim = request.head_dim
    head_dim_v = request.head_dim_v
    # One tile serves both axes, so it has to cover the wider one; whichever
    # axis is narrower than the tile is then a masked runtime extent.
    wide = max(head_dim, head_dim_v)
    if wide < 1 or wide > MAX_HEAD_DIM:
        raise ValueError(f"kernel requires 1 <= head_dim <= {MAX_HEAD_DIM}, got ({head_dim}, {head_dim_v})")
    block_dmodel = _round_to_ladder(wide)
    meta = replace(request,
                   block_dmodel=block_dmodel,
                   padded_head=(block_dmodel != head_dim) or (block_dmodel != head_dim_v))
    return BwdDqPlan(meta, resolve_knobs(meta, overrides))


# ---------------------------------------------------------------------------
# Per-call rules (`ati.derives` yielded by `variants`, `ir/runtime_rules.py`),
# as the forward's (`tuning_fwd.variants`): keyed on `meta.causal`, since AOT
# builds every causal mask on the window build; bias and dropout functionals
# keep their one build.
# ---------------------------------------------------------------------------

# The wave count (BLOCK_M = 16 * waves / shards) by `max_seqlen_q`:
# (head_dim, causal) -> (largest max_seqlen_q, num_waves).
#
# A workgroup's waves own 16 Q rows each, so past Sq the extra waves idle
# while the workgroup still streams the whole K and V. Short-sequence sweep
# (2026-12-09, bf16, fixed B*H*pairs, Sq x Sk 16..8192), geomean / worst cell
# of the rule's cells (every Sk) against the per-functional wave count:
#
#   head_dim  causal  waves  rule             geomean  worst
#   16        no      16     Sq <= 128: 4      2.44    1.08
#   16        yes     16     Sq <= 128: 4      2.51    1.09
#   80        no       8     Sq <= 128: 4      1.18    0.99
#   80        yes      8     Sq <= 512: 4      1.13    0.98
#   96        no       8     Sq <= 64:  2      1.15    1.00
#   96        yes      8     Sq <= 32:  2      1.15    1.01
#
# (causal: bottom-right causal and a 128-wide window together.) The causal
# bounds are the before/after run's (policy against the per-functional
# build, interleaved): 16 at Sq 256 lost 4% at Sk 8192, 96 at Sq 64 lost
# 3-8% under the window from Sk 1024.
#
# Fewer waves pay at the other widths too (`_SHORT_Q_NUM_WAVES_BY_SK`). Bias
# at 64, 128 and 256 gains nothing.
_SHORT_Q_NUM_WAVES: dict[tuple[int, bool], tuple[int, int]] = {
    (16, False): (128, 4),
    (16, True): (128, 4),
    (80, False): (128, 4),
    (80, True): (512, 4),
    (96, False): (64, 2),
    (96, True): (32, 2),
}

# The same lever at 32, 48, 64, 128 and 224, in tiers: (head_dim, causal) ->
# ((largest max_seqlen_q, smallest max_seqlen_k, num_waves), ...), each tier
# taking the calls past the previous tier's Sq bound. All tiers of a key pin
# the same wave count, so a key adds one build however many tiers it has.
#
# Chosen on a sweep of the half and quarter wave counts (2026-12-10, bf16,
# fixed B*H*pairs, Sq x Sk 16..8192), then kept on the before/after run
# (policy against the per-functional build, every knob pinned, interleaved
# per cell, FlyDSL 0.4.2). Geomean / worst cell of the rule's cells (causal:
# bottom-right causal and a 128-wide window together; fp16 at 64 and 128,
# causal_br only):
#
#   head_dim  causal  waves  rule                                  bf16        fp16
#   32        no       8     Sq <= 64*: 4                          1.18  0.99    -
#   32        yes      8     Sq <= 64*: 4                          1.16  0.99    -
#   48        no       8     Sq <= 64*: 2                          1.12  0.99    -
#   48        yes      8     Sq <= 64*: 2                          1.11  0.98    -
#   64        no       8     Sq <= 64*: 4                          1.08  1.00    1.07  1.00
#   64        yes      8     Sq <= 64*: 4                          1.05  0.99    1.04  0.99
#   128       no       8     Sq <= 64*: 4                          1.08  0.99    1.07  0.99
#   128       yes      8     Sq <= 64*: 4                          1.06  0.99    1.07  0.99
#   224       no      16     Sq <= 64*: 4; Sq <= 128, Sk >= 128: 4 2.19  1.11    -
#   224       yes     16     Sq <= 128: 4                          1.72  1.00    -
#
# *: Sq 33-64 only from Sk 32: at Sq 64 x Sk 16 the fewer waves lost 1-3%
# at 48 and 64, and 12% at 224 non-causal. 224 non-causal at Sq 128 loses
# below Sk 128 (0.92-0.96 in the sweep) and gains 1.2-1.9x from there.
# 48 takes 2 waves, not 4: 4 lost 7-11% at Sq 32 x Sk 16-32. Fewer waves at
# Sq 128 lose 2-8% at long Sk (32, 48, 64, 128) and are not taken.
#
# Numerics: per rule, the rule's build against the functional's own, bitwise
# (B2 Hq4 Hk2, Sq 61 or 125 x Sk 211, bf16 and f16, padded and not, each
# mask): 58 of 60 cases equal. Under bottom-right causal, 48 (bf16, unpadded)
# differs in 1 element (1.2e-4) and 224 (f16, padded) in 12 (up to 4.9e-4),
# deterministic: BLOCK_M moves Q tiles between the masked and full paths.
_SHORT_Q_NUM_WAVES_BY_SK: dict[tuple[int, bool], tuple[tuple[int, int, int], ...]] = {
    (32, False): ((32, 0, 4), (64, 32, 4)),
    (32, True): ((32, 0, 4), (64, 32, 4)),
    (48, False): ((32, 0, 2), (64, 32, 2)),
    (48, True): ((32, 0, 2), (64, 32, 2)),
    (64, False): ((32, 0, 4), (64, 32, 4)),
    (64, True): ((32, 0, 4), (64, 32, 4)),
    (128, False): ((32, 0, 4), (64, 32, 4)),
    (128, True): ((32, 0, 4), (64, 32, 4)),
    (224, False): ((32, 0, 4), (64, 32, 4), (128, 128, 4)),
    (224, True): ((128, 0, 4),),
}


def _short_q_tiers(key, packing=None):
    """`_SHORT_Q_NUM_WAVES_BY_SK[key]` as `ati.derives` rules, one per tier.

    `packing` is the functional's `_GQA_PACKING` row. A packed call keeps the
    functional's wave count (the packing tiers were measured at it, and fewer
    waves would leave fewer rows per head than a wave's tile), and two rules
    on one knob must not overlap. So the tiers are cut by GQA ratio: ratios
    with no packing take them as they are; a packed ratio takes them only
    above its largest packing bound, where its calls are no longer packed.
    """
    if not packing:
        yield from _short_q_tier_rules(key, ())
        return
    ratios = sorted(packing)
    # The GQA ratios no packing rule names, as intervals.
    lo = 1
    for r in ratios + [None]:
        hi = None if r is None else r - 1
        if hi is None or hi >= lo:
            when = (ati.ge('gqa_group', lo),) + ((ati.le('gqa_group', hi),) if hi is not None else ())
            yield from _short_q_tier_rules(key, when)
        if r is not None:
            lo = r + 1
    for r in ratios:
        floor = max(bound for bound, _ in packing[r])
        yield from _short_q_tier_rules(key, (ati.eq('gqa_group', r),), floor)


def _short_q_tier_rules(key, extra, packed_floor=0):
    floor = 0
    for bound, min_sk, waves in _SHORT_Q_NUM_WAVES_BY_SK.get(key, ()):
        lo = max(floor, packed_floor)
        if bound > lo:
            when = [ati.le('max_seqlen_q', bound)]
            if lo:
                when.append(ati.gt('max_seqlen_q', lo))
            if min_sk:
                when.append(ati.ge('max_seqlen_k', min_sk))
            yield ati.derives('num_waves', to=waves, when=tuple(when) + tuple(extra))
        floor = bound


# GQA head packing (`q_heads_per_block`) by `max_seqlen_q` and the GQA ratio:
# (head_dim, causal) -> {ratio: ((largest max_seqlen_q, q heads per block),
# ...)}, the forward's `_GQA_PACKING` form, from the same sweep by the same
# tier rule. The wave count stays the per-functional one (no short-Q wave rule
# at these head dims). Geomean / worst cell at Sq 16 and at the last bound:
#
#   head_dim causal ratio  tiers (Sq <= bound: q heads)   Sq 16        bound
#   64       no     2/4/8  64: 2/4/8                      1.76-4.51    1.43-1.57 / 0.99
#   64       yes    2      1024: 2                        1.79 / 1.38  1.04 / 1.00
#   64       yes    4      128: 4, 2048: 2                2.93 / 1.70  1.03 / 1.00
#   64       yes    8      128: 8, 1024: 2                4.49 / 1.88  1.04 / 1.00
#   128      no     2/4/8  64: 2/4/8                      1.76-4.37    1.42-1.55 / 0.99
#   128      yes    2/4/8  128: 2/4/8                     1.76-4.43    1.11-1.21 / 1.00
#   192      no     2/4/8  128: 2/4/8                     1.82-5.78    1.74-1.78 / 1.31
#   192      yes    2/4    4096: 2/4                      1.82-3.31    1.04-1.07 / 0.99
#   192      yes    8      2048: 8, 4096: 4               5.68 / 3.31  1.07 / 1.01
#   224      no     2      32: 2                          1.84 / 1.44  1.82 / 1.43
#   224      no     4/8    128: 4/8                       3.39-6.03    1.62-1.74 / 0.98
#   224      yes    2      8192: 2                        1.80 / 1.31  1.05 / 1.02
#   224      yes    4      4096: 4                        3.39 / 2.31  1.07 / 1.01
#   224      yes    8      2048: 8, 4096: 4               5.77 / 2.39  1.07 / 1.04
#   256      no     2/4/8  32: 2/4/4                      1.22-2.60    1.19-1.58 / 0.99
#   256      yes    2/4/8  64: 2/4/4                      1.22-2.60    1.06-1.12 / 0.99
#
# The before/after run (interleaved, the 128-wide window too) cut the 192
# and 224 tiers that reached 8192 at 4096, where 8192 measured 1.00 (224 at
# ratio 2 stays: 1.04). Over its 2480 changed dQ cells: 18 under 0.99, none
# under 0.983, at Sk <= 256 (Sq 64 at 256, Sq >= 4096 rows that see no key)
# or Sk 128 at Sq 256-1024 (hd 64 causal).
#
# 256 (8 waves over 2 head-dim shards: 4 Q row sub-tiles) packs at most 4
# heads. Banded blocks keep gaining past a short Sq (192 and 224 to 4096-8192):
# a smaller per-head row tile at the same wave count.
_GQA_PACKING: dict[tuple[int, bool], dict[int, tuple[tuple[int, int], ...]]] = {
    (64, False): {2: ((64, 2),), 4: ((64, 4),), 8: ((64, 8),)},
    (64, True): {2: ((1024, 2),), 4: ((128, 4), (2048, 2)), 8: ((128, 8), (1024, 2))},
    (128, False): {2: ((64, 2),), 4: ((64, 4),), 8: ((64, 8),)},
    (128, True): {2: ((128, 2),), 4: ((128, 4),), 8: ((128, 8),)},
    (192, False): {2: ((128, 2),), 4: ((128, 4),), 8: ((128, 8),)},
    (192, True): {2: ((4096, 2),), 4: ((4096, 4),), 8: ((2048, 8), (4096, 4))},
    (224, False): {2: ((32, 2),), 4: ((128, 4),), 8: ((128, 8),)},
    (224, True): {2: ((8192, 2),), 4: ((4096, 4),), 8: ((2048, 8), (4096, 4))},
    (256, False): {2: ((32, 2),), 4: ((32, 4),), 8: ((32, 4),)},
    (256, True): {2: ((64, 2),), 4: ((64, 4),), 8: ((64, 4),)},
}


# The forward's `RULE_GEOMETRY`: a call that pins the block's rows, waves or
# shards keeps one head per block.
RULE_GEOMETRY = {'q_heads_per_block': frozenset({'block_m', 'num_waves', 'shards'})}


def variants(meta: FmhaInputMetadata):
    """The per-call rules of `meta`'s functional."""
    if meta.bias or meta.dropout:
        return
    key = (meta.block_dmodel, meta.causal)
    rule = _SHORT_Q_NUM_WAVES.get(key)
    if rule:
        bound, waves = rule
        yield ati.derives('num_waves', to=waves, when=ati.le('max_seqlen_q', bound))
    packing = _GQA_PACKING.get((meta.block_dmodel, meta.causal))
    yield from _short_q_tiers(key, packing)
    if packing:
        from .tuning_fwd import gqa_packing_rules
        yield from gqa_packing_rules(packing)


# Unified entry (flyc/tuning_dq.py): the shared metadata.


def entry_resolve(meta, *, overrides=None) -> BwdDqKnobs:
    return resolve_knobs(meta, pinned(BwdDqKnobs, overrides))


def entry_plan(meta, *, overrides=None):
    p = plan(meta, knobs_of(BwdDqKnobs, overrides))
    return p.meta, p.knobs


def entry_build(meta, knobs: BwdDqKnobs):
    from .dq import build_dq_module_primary
    return build_dq_module_primary(meta, knobs)

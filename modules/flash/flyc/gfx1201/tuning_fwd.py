# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Tuning policy for the gfx1201 attention forward: which knobs, for which
shape, and which body builds them.

Apart from the kernel files so that those are about correctness and this one
is about speed. They change for different reasons and on different evidence --
a number here moves when a sweep says so, and nothing here can make the kernel
*wrong*, only slow. It imports nothing from flydsl: the code generator calls
it, and the bodies import its geometry helpers (`q_tiles_per_block`,
`vo_chunks`, `resolve_shards`), which take values -- the V/O width, `block_n`
-- that a body derives on the way.

`body` maps resolved knobs onto the three forward bodies (`fwd.py`,
`fwd_narrow.py`, `fwd_sharded.py`), and `entry_resolve` / `entry_plan` /
`entry_build` are the unified entry's arch row (`flyc/tuning_fwd.py`).

Two kinds of thing live here, and the distinction is worth keeping when
deciding whether a change needs a benchmark or a correctness argument:

- **Policy** -- `default_prefetch_dist`, `qk_shards`, `default_block_m`,
  `default_block_n`, and the tables they read. Measured *choices*. Any of them
  could be changed without making a build incorrect.
- **Geometry** -- `q_tiles_per_block`, `vo_chunks`, `resolve_shards`. These
  compute what is *legal* given a choice, out of LDS capacity and divisibility
  constraints. Changing one can make a build invalid, and they are here only
  because the policy functions call them.
"""

from dataclasses import dataclass, replace

from fmha_knobs import knobs_of, pinned
from fmha_meta import FmhaInputMetadata
import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import aotriton.template_instantiation as ati
from .knobs import FmhaKnobs

# ---------------------------------------------------------------------------
# Tuning policy
#
# These tables come from measured sweeps, not from a formula; see the comments
# on each. They are the *default* knob settings for a given head_dim -- every
# one can be overridden per build.
# ---------------------------------------------------------------------------

# The binding-prefetch schedule wins from head_dim 48 up; 16 and 32 still prefer
# distance 0 (35.4/60.7 with prefetch against 37.3/61.2 without). Measured
# B=1 H=8 N=4096 f16 non-causal.
_PREFETCH_MIN_HEAD_DIM = 48

_TARGET_WAVES = 8
_ROWS_PER_Q_TILE = 16

# Measured (shards, q_tiles) per head_dim. There is no clean formula: more
# waves helps while registers and LDS allow, and hurts the moment it pushes
# either over. Both effects are only visible after compiling, so these come
# from a sweep (B=1 H=8 N=4096 f16 non-causal, TFLOPS at 8 vs 16 waves):
#
#   hdim   8 waves  16 waves           chosen         why not more
#    48      79.5     76.3             8 waves
#    64      84.3     90.1            16 waves
#    80      91.4     95.7            16 waves
#    96      98.4    100.3            16 waves
#   128      97.5    102.0            16 waves
#   160      92.9     94.2            16 waves
#   192      99.5     90.6             8 waves        16 spills 8 registers
#   224      62.2     79.7 (2 shards) 16 waves        1 shard spills at any count
#   256      81.9      rej             8 waves        reduction buffer over LDS
#   384      53.9     63.8 (12 waves) 12 waves        16 waves rejected
#   512      53.3      rej             8 waves        reduction buffer over LDS
#
# The 16-wave rejections are LDS: the cross-shard reduction buffer scales with
# NUM_WAVES, and past 8 waves it no longer fits inside the V window it aliases.
#
# head_dim 256 re-swept after the softmax correction and LSE moved the budget.
# The old entry (2 shards, 4 q_tiles -> BLOCK_M 64, 8 waves) came from a sweep
# whose note reads "16 waves rejected: reduction buffer over LDS" -- true only
# *with* sharding, since that buffer exists only when QK_SHARDS > 1. Unsharded
# 16 waves was therefore never tried, and it is much better:
#
#   (shards, q_tiles)   BLOCK_M  waves | non-causal  causal
#   (2, 4)  <- old         64       8  |    74.1      71.8
#   (1, 16) <- new        256      16  |    92.6      74.9
#
# i.e. 1.25x non-causal and 1.05x causal, despite spilling 3 registers where
# the old config spilled none (241 -> 256 VGPRs). BLOCK_M 64 -> 256 quarters
# the workgroup count and the K/V traffic with it, which outweighs the spills
# by a wide margin -- a reminder that spill count is not a proxy for speed.
#
# 384 and 512 were swept the same way and are already at their optimum
# (384: 61.4/60.9 at (3,4), best alternative 54.2; 512: 52.2/44.6 at (4,2),
# best alternative 36.7). Only 256 was mistuned.
#
# Re-swept in full after gSWA and varlen, both of which moved register
# pressure. Nine of eleven entries were confirmed unchanged. Two were not, and
# **both were mistuned the same way head_dim 256 had been**: a configuration
# rejected on spills or LDS was never retried after the surrounding budget
# changed, so the table kept a choice whose reason had expired.
#
#   head_dim  was      now      non-causal  causal   (interleaved, 5 reps)
#   224       (2, 8)   (1, 16)     1.269     1.230
#   384       (3, 4)   (2, 4)      1.089     1.062
#
# head_dim 224's old note reads "1 shard spills at any count" -- true, and
# irrelevant: unsharded 16 waves is 27% faster despite the spills. That is the
# third time this file has recorded that spill count is not a proxy for speed,
# and the second time the lesson was written down and then not applied to a
# neighbouring entry.
#
# head_dim 160 screened as a win for (1, 8) and is *not* one: interleaved it
# is 0.948 non-causal and 1.000 causal. Kept at (1, 16). Recorded because the
# screen and the confirmation disagreed by more than the effect being measured
# -- a single undrifted measurement cannot resolve a 1% difference on this
# board, and two of the three candidates it produced were real.
#
# head_dim 128 re-swept after the P2 region split, which duplicates the loop
# body and pushed its VGPR count 149 -> 212. 16 q_tiles (BLOCK_M 256, 16 waves)
# no longer fits; 8 is 92.5/92.0 against 84.4/81.2 TFLOPS non-causal/causal.
# 48/80/96/160 were swept at the same time and are unchanged; 192 is already
# at its optimum.
#
# Re-swept on the layout-API bodies, tile-fastest (B2 H32 S8192 bf16,
# 0.4.2, interleaved medians, non-causal/causal TFLOPS). With the K/V re-reads
# served by the cache, BLOCK_M no longer buys bandwidth, and no entry moved:
#
#   hd   (shards, BLOCK_M): TFLOPS
#    64  (1, 256) 88.5/82.6   (1, 128) 88.3/84.0
#    96  (1, 256) 97.1/91.1   (1, 128) 94.1/88.7
#   128  (1, 128) 97.4/92.2   (1, 256) 80.0/79.8   (1, 64) 88.3/84.4
#   192  (1, 128) 98.1/93.0   (1, 256) 98.3/92.6
#   256  (1, 256) 95.0/90.9   (1, 128) 35.7/46.8
#   384  (2, 64)  77.0/75.6   (2, 96) 78.9/75.1   (3, 64) 63.5/61.8   (4, 48) 64.8/63.2
#   512  (4, 32)  54.0/54.2   (4, 64) 53.3/53.4   (4, 48) 45.9/36.6   (2, 64) 30.8/29.6
#
# hd 512 at (4, 48) and (4, 64) fit LDS only since the S reduction's scratch
# may alias K (`fwd_sharded.py`); (4, 64) spills nothing where (4, 32) spills
# 24 VGPRs, and is no faster: hd 512 is bound by the per-tile barriers and the
# shards' duplicated softmax, not by spills or bandwidth. On FlyDSL 0.5.4 it
# is 53.6/60.0 against 56.2/50.1 at (4, 32): revisit at the pin bump. More V
# passes (`vo_chunks` 4 at hd 512, 2 at hd 384) cost 8-20%: two barriers each.
_SHARDS_BY_HEAD_DIM = {224: 1, 256: 1, 384: 2}
_Q_TILES_BY_HEAD_DIM = {48: 8, 64: 16, 80: 16, 96: 16, 128: 8, 160: 16, 192: 8, 224: 16, 256: 16, 384: 4, 512: 2}

# BLOCK_M for the distance-0 schedule. Per-wave register use is dominated by
# two head_dim-proportional terms -- o_accs = VO_WIDTH/2 VGPRs and
# q_b_packs = head_dim/4 -- neither of which depends on BLOCK_M or BLOCK_N, so
# tile size is a weak lever on spilling. It is not a null one, though, because
# it changes the cooperative-load geometry. Measured spills / TFLOPS at
# B=1 H=8 N=4096 f16 non-causal:
#
#   head_dim  BM=128        BM=64        BM=32
#   160       0sp / 80.8    - / 74.4     - / 48.7
#   192      24sp / 67.2    - / 59.0     - / 37.9
#   224     101sp / 33.5   64sp / 50.9   38sp / compile-fail
#   256      36sp / 67.2   20sp / 46.9   53sp / 19.9
#
# BLOCK_M=128 wins everywhere except head_dim=224, whose awkward
# THREADS_PER_ROW_LOAD=14 spills 101 registers and loses ~40%.
_DIST0_BLOCK_M_BY_HEAD_DIM = {224: 64}

# Small head_dim is softmax-bound, not saturation-bound: the per-(row, KV tile)
# softmax cost does not scale with head_dim, so at head_dim 16 a wave does only
# 4 WMMA against 17 v_exp_f32 plus 2 barriers. A wider KV tile amortises the
# per-tile part of that -- the correction exp, the m/l update, the O rescale and
# the barriers -- across more KV columns. Measured B=1 H=8 N=4096 f16
# non-causal:
#
#   head_dim   BN=32   BN=64   BN=128
#   16          37.4    44.6    48.2
#   32          61.4    72.5    70.7
#
# Causal is excluded: its mask is unrolled into 16 explicitly named scalars, so
# it requires NUM_S_VALS == 16, i.e. BLOCK_N == 32. Widening it would mean
# rewriting that unroll (planned for the interval-decomposition work).
_DIST0_BLOCK_N_BY_HEAD_DIM_NONCAUSAL = {16: 128, 32: 64}


# Which blocks run side by side (`tile_fastest_kv_bytes`, `utils.grid_q_tile`).
# The launch grid is head-fastest, so the blocks resident at once are Q tiles of
# *different* heads, each streaming its own K and V. Where those do not fit the
# cache, every block reads every KV tile from DRAM: at S8192, TFLOPS / BLOCK_M
# (flops per K/V byte) put hd 384 (BLOCK_M 64, 41.0 TFLOPS) and 512 (BLOCK_M 32,
# 21.0) both at ~650 GB/s, the card's DRAM bandwidth. Renumbering the grid so
# consecutive blocks are Q tiles of one head lets them share each KV tile
# through the cache. Interleaved medians, B2 H32 S8192 bf16, 0.4.2,
# head-fastest -> tile-fastest:
#
#   hd   non-causal      causal        |  hd   non-causal      causal
#   16   55.7 ->  55.7   51.0 ->  49.9 |  128  79.7 ->  96.8   86.5 ->  93.3
#   32   71.5 ->  72.4   69.3 ->  67.2 |  160  91.0 ->  95.6   81.8 ->  85.8
#   48   76.1 ->  76.5   74.2 ->  73.1 |  192  79.5 ->  98.2   79.8 ->  95.0
#   64   85.8 ->  86.4   82.0 ->  80.5 |  224  94.6 ->  99.9   90.9 ->  95.6
#   80   90.8 ->  95.2   87.1 ->  86.9 |  256  91.1 ->  95.8   88.0 ->  92.4
#   96   91.5 ->  95.7   89.1 ->  90.4 |  384  41.0 ->  75.8   53.6 ->  74.4
#                                      |  512  21.0 ->  53.9   26.5 ->  53.8
#
# Where the K and V fit the cache, there is nothing to gain and causal loses:
# a head's tiles cost 1..n KV tiles each, and head-fastest keeps the resident
# blocks on one tile index, hence of one duration (why the grid is
# head-fastest). Causal, head-fastest -> tile-fastest, at shorter sequences:
#
#   B2 H16 S2048:  hd 128  91.3 -> 82.0   192  87.9 -> 82.9   256  80.8 -> 76.9
#   B1 H8  S4096:  hd 128  94.9 -> 80.4   192  97.2 -> 86.7   256  92.2 -> 81.3
#
# (non-causal there: within +-4%, noise at these durations). So the kernel
# renumbers at run time, when one batch entry's K and V (num_head_k *
# max_seqlen_k * (hd + hd_v) * 2 bytes) exceed the last-level cache (64 MiB).
# At S8192 H32 that is from hd 80 up (80 MiB); hd 64 (64 MiB) stays head-fastest,
# which it prefers causal (82.0 vs 80.5) and barely loses non-causal (85.8 vs
# 86.4). The threshold does not depend on the build, so it is one value.
_TILE_FASTEST_KV_BYTES = 64 << 20


# A bias build's bias read in tile pairs (`bias_pair_read`, `softmax.bias_pair_read`):
# an even tile reads its bias and the next tile's, a whole 128-byte line of each
# row, so the second half is not fetched again. It is for a row pitch that is a
# multiple of 4 KiB (Sk a power of two, the 8xD minimum `ceil8(Sk)`), where a
# block's bias rows all land in one cache set and one memory channel and the
# line is evicted before the next tile wants its other half; the README's bias
# section has the measurements. Interleaved medians, B2 H32 S8192 bf16, 0.4.2,
# TFLOPS at pitch 8192 / 8256, off -> on:
#
#   hd   pitch 8192     pitch 8256  |  hd   pitch 8192     pitch 8256
#   48   28.3 -> 30.3   39.7 -> 36.8 |  160  45.0 -> 28.0   83.7 -> 59.8
#   64   35.0 -> 37.8   55.0 -> 53.1 |  192  44.9 -> 27.4   55.6 -> 44.2
#   80   41.1 -> 26.6   80.6 -> 62.8 |  224  56.1 -> 37.6   75.7 -> 74.9
#   96   52.0 -> 54.8   83.6 -> 81.0 |  256  54.2 -> 27.0   87.2 -> 62.4
#   128  42.0 -> 63.9   79.6 -> 84.8 |
#
# Only 128 wins, at both pitches, and at longer sequences too (B1 H16 S16384:
# 41.2 -> 64.8, 79.8 -> 85.1; B1 H4 S32768: 34.6 -> 51.2, 80.7 -> 83.9). The
# carried tile costs 8 VGPRs per row sub-tile (hd 128: 222 -> 234), which the
# builds from 160 up, and hd 80 (two row sub-tiles), cannot spare: they slow
# down at either pitch. Carrying it in LDS instead (a private slot per thread)
# measured the same at 128 and no better elsewhere (hd 80: 41.9 / 74.7; 160:
# 25.2 / 67.3), so the VGPR carry is the one kept. hd 48-96 look bound by the
# channel, not the refetch, by that measure: pairing barely moves them.
_BIAS_PAIR_READ_HEAD_DIMS = frozenset({128})


def default_bias_pair_read(head_dim, bias):
    """Whether a bias build reads its bias in tile pairs at this head_dim."""
    return bool(bias) and head_dim in _BIAS_PAIR_READ_HEAD_DIMS


# A bias build at a row pitch that is a multiple of 4 KiB keeps the grid
# head-fastest where `tile_fastest_kv_bytes` would renumber it
# (`bias_pitch_head_fastest`, `utils.unless_bias_pitch_aliases`; a run-time
# test of the pitch, so a padded bias keeps the renumbered grid). Renumbered,
# the resident blocks are consecutive Q tiles of one head, and their bias
# rows in one KV tile share a memory channel; head-fastest, they are rows of
# different heads. Whether that beats the K/V reuse the renumbering buys
# depends on the build. Interleaved medians, B2 H32 S8192 bf16 bias at pitch
# 8192, 0.4.2, renumbered (forced at 16-64) -> head-fastest:
#
#   hd   TFLOPS         |  hd   TFLOPS         |  hd   TFLOPS
#   16   17.4 -> 16.7   |  80   41.1 -> 40.5   |  192  44.5 -> 40.3
#   32   26.4 -> 23.5   |  96   52.2 -> 47.1   |  224  56.2 -> 59.3
#   48   33.2 -> 28.3   |  128  64.0 -> 49.0   |  256  54.4 -> 66.6
#   64   36.6 -> 34.9   |  160  44.7 -> 56.1   |  384  53.9 -> 36.8
#                       |                      |  512  33.0 -> 19.5
#
# (hd 128 with `bias_pair_read`.) At pitch 8256 the knob does nothing (hd
# 256: 87.3 -> 87.5).
_BIAS_PITCH_HEAD_FASTEST_HEAD_DIMS = frozenset({160, 224, 256})


def default_bias_pitch_head_fastest(head_dim, bias):
    """Whether a bias build at an aliasing pitch keeps the grid head-fastest."""
    return bool(bias) and head_dim in _BIAS_PITCH_HEAD_FASTEST_HEAD_DIMS


# `skip_unit_rescale` (`softmax.rescale_unless_unit`): `O *= corr` behind one
# ballot per wave and tile, skipped when every lane's corr is exactly 1.0 (no
# row max of the wave moved). Bit-identical (ab.py: 376/376 forward cases, every
# body and feature). The branch is `v_cmp_neq_f32 vcc` + `s_cbranch_vccz`
# around the in-place multiplies (hd 128: 32 `v_dual_mul_f32`); how often it
# fires depends on the data. Per 16-row wave group and KV tile, on random
# normal inputs (the tests' and the sweep's): ~30% at S1024, ~50% at S2048,
# 80% at S8192, 88% at S16384 (causal a little less); with an attention sink
# (key 0 large along a direction all queries share) 94-100% everywhere.
#
# Interleaved medians, off -> on, bf16, 0.4.2, randn / sink, non-causal |
# causal (B2 H32 S8192, B1 H32 S16384, B4 H32 S2048, B8 H32 S1024):
#
#   hd 128 randn  +5.8 +5.9 +9.1 +4.8 | +4.7 +5.4 +4.1 +3.3
#          sink   +6.5 +6.5 +6.6 +5.8 | +5.9 +6.1 +6.4 +5.8
#          (bias +0.4..+1.4 at five cells, dropout +4.2..+5.3: on for all)
#   hd 224 randn  +4.2 +3.8 +1.9 +1.3 | +1.6 +2.1 -0.1 -1.1
#          sink   +5.0 +4.3 +4.3 +3.8 | +2.8 +2.9 +1.9 +1.0
#          (bias -2.0..-3.1, dropout -4.3 / -2.7 non-causal: plain only)
#
# Elsewhere it is not taken:
#   - 16, 32, 48, 64, 80, 96: mostly +1-3% (randn and sink alike; 80 up to
#     +5% on sink), a few cells -1..-3%: below the 3% bar. The user's call.
#   - 160, 192, 256, 384, 512 lose (-1..-9%, -30%, -4..-12%, -21..-49%,
#     -32%): these sit at 256 VGPRs, and the run-time branch splits the
#     scheduling region around O, so the allocator spills more (hd 192:
#     12 -> 75 VGPRs spilled, 384: 18 -> 90, 512: 24 -> 87, 256: 5 -> 27).
#     hd 224 spills 6 -> 11 and still wins.
# 128 drops 232 -> 222 VGPRs (and its padded build's 4 spills go away).
# f16 was not timed; its ISA moves as bf16's does.
_SKIP_UNIT_RESCALE_HEAD_DIMS = frozenset({128})
_SKIP_UNIT_RESCALE_PLAIN_NON_CAUSAL_HEAD_DIMS = frozenset({224})


def default_skip_unit_rescale(head_dim, causal, bias, dropout):
    """Whether the forward skips a rescale by 1.0 at this head_dim."""
    if head_dim in _SKIP_UNIT_RESCALE_HEAD_DIMS:
        return True
    plain = not (causal or bias or dropout)
    return plain and head_dim in _SKIP_UNIT_RESCALE_PLAIN_NON_CAUSAL_HEAD_DIMS


def default_prefetch_dist(head_dim):
    """K/V prefetch distance for this head_dim."""
    return 1 if head_dim >= _PREFETCH_MIN_HEAD_DIM else 0


def qk_shards(head_dim):
    """Waves cooperating on one Q row sub-tile at this head_dim."""
    return _SHARDS_BY_HEAD_DIM.get(head_dim, max(1, head_dim // 128))


def q_tiles_per_block(head_dim, shards=None):
    """Q row sub-tiles per workgroup: TARGET_WAVES traded against the shard count.

    The V transpose tiling does not have to divide evenly across the waves --
    tail tiles are guarded at the LDS store -- so this is otherwise free.
    """
    shards = qk_shards(head_dim) if shards is None else shards
    return _Q_TILES_BY_HEAD_DIM.get(head_dim, max(1, _TARGET_WAVES // shards))


def vo_chunks(vo_width, block_n, shards, pad=4):
    """V staging passes needed to keep the *padded* K+V tile inside 64 KiB.

    Sharding V/O across waves means every wave's slice is live at once, so the
    full width of V^T would have to be resident -- 69888 B at 512 columns, over
    the cap. Staging V in `nc` passes makes only vo_width/nc columns resident,
    which restores the padding and with it conflict-free LDS. Costs one extra
    barrier pair per extra pass. Returns 1 whenever one pass fits.
    """
    for nc in (1, 2, 4, 8):
        if vo_width % nc:
            continue
        cols = vo_width // nc
        if cols % (shards * 16):  # each wave needs whole 16-col chunks
            continue
        if block_n * (vo_width + pad) * 2 + cols * (block_n + pad) * 2 <= 65536:
            return nc
    return 1


def resolve_shards(head_dim, vo_width, block_n, want=None):
    """Largest valid shard count no greater than the policy's preference.

    The policy table keys off head_dim alone, but the shard count also has to
    divide the *V/O window* into whole 16-column chunks. Those two constraints
    only diverge when the window is narrower than head_dim: head_dim 384 wants
    3 shards, which splits a 128-wide window into 42-column slices and is
    rejected downstream. Walk down from the preference to the first count that
    satisfies both, rather than failing the build.
    """
    want = qk_shards(head_dim) if want is None else want
    for s in range(want, 0, -1):
        if head_dim % s or (head_dim // s) % 16:
            continue
        cols = vo_width // vo_chunks(vo_width, block_n, s)
        if cols % s or (cols // s) % 16:
            continue
        return s
    return 1


def default_block_m(head_dim, prefetch_dist=None):
    """BLOCK_M for this head_dim under the default schedule."""
    dist = default_prefetch_dist(head_dim) if prefetch_dist is None else prefetch_dist
    if dist == 0:
        return _DIST0_BLOCK_M_BY_HEAD_DIM.get(head_dim, 128)
    return _ROWS_PER_Q_TILE * q_tiles_per_block(head_dim)


def default_block_n(head_dim, causal, prefetch_dist=None):
    """BLOCK_N for this head_dim under the default schedule."""
    dist = default_prefetch_dist(head_dim) if prefetch_dist is None else prefetch_dist
    if dist == 0 and not causal:
        return _DIST0_BLOCK_N_BY_HEAD_DIM_NONCAUSAL.get(head_dim, 32)
    return 32


# ---------------------------------------------------------------------------
# Interface-side policy: how the public options map onto the builder's knobs.
#
# Moved here from `flash_attn_func_gfx1201_interface.py` so that all tuning
# lives in one file. These differ from the block above in *who* they answer
# for: the functions above pick a default when the caller said nothing, these
# turn what the caller did say into a knob dict.
# ---------------------------------------------------------------------------

# The binding-prefetch kernel wins from head_dim 48 up; 16 and 32 still prefer
# the baseline (bp 35.4/60.7 against 37.3/61.2). Measured B=1 H=8 N=4096 f16
# non-causal. Below the threshold the tiles are small enough that bp's extra
# register-carried prefetch buys nothing.
_BP_MIN_HEAD_DIM = 48


# Q row sub-tiles per wave. At 2, each wave owns two of them, so one K or V
# operand feeds two WMMAs. BLOCK_M is *unchanged* -- the kernel divides
# Q_TILES_PER_BLOCK by this knob, see its comment -- so the grid is identical
# and what halves is the wave count per workgroup. The trade is therefore
# operand reuse per wave against waves available to hide latency with, which is
# why the answer depends on the shape and not only on the width.
#
# Ratio of row_subtiles=2 over 1, f16, B=1 H=8 across N in {512, 1024, 2048,
# 4096, 8192} plus (B=4, N=512) and (B=2, N=1024), best of 5 alternating reps:
#
#   head_dim  causal    worst   best  |  head_dim  causal    worst   best
#   --------  ------    -----  -----  |  --------  ------    -----  -----
#   16        yes        0.96   1.29  |  64        either     0.78   1.20
#   16        no         0.90   1.10  |  80        yes        0.98   1.07
#   32        yes        0.92   1.33  |  80        no         0.99   1.05
#   32        no         0.72   1.24  |  96        either     0.79   1.00
#   48        either     0.94   1.06  |
#
# head_dim 80 is the only width that wins at *every* shape measured, so it is
# the only one that takes two row sub-tiles by default. The rest are not left on
# the table by oversight. Their gains are real but jagged in N -- head_dim 32
# causal is 0.92 at N=2048 and 1.33 at N=4096 -- and that is not a threshold to
# key on: a policy fitted to that curve at one (B, H) would regress on every
# shape it was not fitted to. The knob `row_subtiles=2` remains for callers who have
# measured their own shape. The full table is in `sdpa_lore_gfx1201.md`.
_ROW_SUBTILES_2_HEAD_DIMS = frozenset({80})

# Two row sub-tiles double the per-wave o_accs + q_b_packs + s_accs. Past this
# width that crosses the 256-VGPR cap and spills (-27% measured at head_dim 128).
_ROW_SUBTILES_2_MAX_HEAD_DIM = 80


# How the kernel forms the clamped KV address: hoist `row * stride_seq` out of
# the KV loop, or recompute it per access. See `kv_off` in the builder for the
# two forms.
#
# It is a pure hoist-versus-rematerialise trade, and it exists as a knob only
# because the answer is not monotone in the width. Hoisting removes a 64-bit
# multiply per load per iteration -- at BLOCK_DMODEL 192 the loop body drops
# from 648 instructions to 585 -- but it keeps one 64-bit value live per
# cooperative load for the whole loop.
#
# Full ladder, hoisted over recomputed, f16, B=1 H=8, N in {1024, 4096}, both
# masking modes, best of 5 alternating reps:
#
#   BLOCK_DMODEL   worst   best  |  BLOCK_DMODEL   worst   best
#   ------------   -----  -----  |  ------------   -----  -----
#   16              0.99   1.03  |  160 non-causal  1.03   1.05
#   32              1.02   1.04  |  160 causal      0.85   0.85
#   48 at N=1024    1.02   1.03  |  192             1.01   1.41
#   48 at N=4096    0.95   0.98  |  224             0.89   0.93
#   64              1.00   1.05  |  256             0.89   0.91
#   80              1.03   1.05  |  384             0.59   0.67
#   96              1.01   1.04  |  512             1.14   1.24
#   128             1.03   1.05  |
#
# So: hoist up to 192 and again at 512, with two exceptions below.
#
# 48 is the one width that splits on N rather than on the build: it gains 2-3%
# at N=1024 and loses 3-4% at N=4096, reproduced over three ladder runs. N is a
# runtime extent, so no knob can separate them, and the loss lands where the
# kernel spends sixteen times as long. It recomputes.
#
# 512 looks anomalous and is not. Scratch per lane, recomputed then hoisted:
#
#   BLOCK_DMODEL   192      256      384      512
#   scratch (B)    164->44  104->160 164->328 140->124
#   ratio          1.35     0.89     0.59     1.19
#
# The sign of the scratch change predicts the sign of the ratio at every width
# on the ladder, 512 included. Fewer instructions in the loop is what the hoist
# buys; whether that survives the extra live values is decided by the register
# allocator, one width at a time. Re-measure rather than extending this set by
# analogy -- and dump the ISA against the *recomputed* build, not against a
# pre-64-bit one, which spills differently for unrelated reasons.
_KV_ADDR_HOIST_HEAD_DIMS = frozenset({16, 32, 64, 80, 96, 128, 160, 192, 512})

# BLOCK_DMODEL 160 is the one width where the two masking modes disagree:
# +2 to +4% non-causal, -15% causal. Causal builds take a different BLOCK_N
# (`default_block_n` keys on it), so they are a different register problem
# wearing the same width, and this is the same kind of exception that function
# already makes. No other width on the ladder needs one.
_KV_ADDR_HOIST_CAUSAL_EXCLUDED = frozenset({160})


def _kv_addr_hoist(head_dim: int, causal: bool) -> bool:
    """Whether the KV address hoists `row * stride_seq` out of the loop."""
    if causal and head_dim in _KV_ADDR_HOIST_CAUSAL_EXCLUDED:
        return False
    return head_dim in _KV_ADDR_HOIST_HEAD_DIMS


# ---------------------------------------------------------------------------
# Which tile widths exist at all.
#
# Also tuning: the ladder decides how many kernels get compiled and how much
# a head_dim between rungs over-computes. `_MAX_HEAD_DIM` is derived from it
# rather than written twice -- they were both 512 in two files, which is one
# edit away from disagreeing.
# ---------------------------------------------------------------------------

# The compiled tile widths. `head_dim` is rounded up to the smallest of these
# that covers it; the real extent then rides along as a runtime argument and the
# kernel masks the difference. Mirrors AOTriton's `block_dmodel_values()`, which
# is the same list minus 384.
_BLOCK_DMODEL_LADDER = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)


def _round_to_ladder(head_dim: int) -> int:
    """Smallest compiled tile width covering `head_dim`."""
    for w in _BLOCK_DMODEL_LADDER:
        if w >= head_dim:
            return w
    raise ValueError(f"head_dim {head_dim} exceeds the largest compiled tile " f"({_BLOCK_DMODEL_LADDER[-1]})")


MAX_HEAD_DIM = _BLOCK_DMODEL_LADDER[-1]


# ---------------------------------------------------------------------------
# The two halves of a build request: `fmha_meta.FmhaInputMetadata` and the knobs.
#
# Split on *who decides*, which is the distinction the 26-parameter signature
# they replace could not express: a caller states a problem, the tuning policy
# answers with a schedule. Keeping them apart is what makes "the tuning module
# is the only producer of a schedule" a checkable property rather than a
# convention -- a single blob would let a caller set `block_m` while claiming
# to have asked for a default, and nothing would notice.
#
# Both frozen: a schedule is used as part of a build-cache key, and a mutable
# key is a bug waiting for a second caller.
# ---------------------------------------------------------------------------


_KNOBS_FALLBACK = FmhaKnobs(
    v_prefetch_dist=1,
    fp_mode="noninf",
    strides_constexpr=False,
    d_offset=0,
    lpt_tile_order=True,
    unsafe_no_kv_clamp=False,
)


def resolve_knobs(meta: FmhaInputMetadata, overrides: "FmhaKnobs | None" = None) -> FmhaKnobs:
    """The complete measured configuration for `meta`.

    The ordering below is the reason this function exists. `k_prefetch_dist`
    feeds `block_n`, and `row_subtiles` feeds `k_prefetch_dist`, so a caller
    assembling a schedule by hand has to know the dependency order to get the
    same answer -- and until now the interface was the thing that knew it.

    `overrides` is applied *first*, so a pinned knob participates in deriving
    the ones downstream of it rather than being stamped on afterwards. Pinning
    `row_subtiles=2` therefore also forces the prefetch distance it requires,
    which is what a caller asking for two row sub-tiles means.
    """
    s = _KNOBS_FALLBACK.merge(overrides)
    # Everything below is keyed on the width baked into the binary, not on the
    # caller's real extent. They coincide for a direct builder call and differ
    # whenever `plan` has rounded one up.
    hd = meta.block_dmodel

    if s.row_subtiles is None:
        s = replace(s, row_subtiles=2 if hd in _ROW_SUBTILES_2_HEAD_DIMS else 1)
    if s.row_subtiles == 2 and hd > _ROW_SUBTILES_2_MAX_HEAD_DIM:
        raise ValueError(f"row_subtiles=2 requires head_dim <= {_ROW_SUBTILES_2_MAX_HEAD_DIM}, " f"got {hd}")
    if s.kv_addr_hoist is None:
        s = replace(s, kv_addr_hoist=_kv_addr_hoist(hd, meta.causal))
    if s.tile_fastest_kv_bytes is None:
        s = replace(s, tile_fastest_kv_bytes=_TILE_FASTEST_KV_BYTES)
    if s.k_prefetch_dist is None:
        # Two row sub-tiles require the prefetched, transposed V layout.
        s = replace(
            s,
            k_prefetch_dist=(1 if s.row_subtiles == 2 or hd >= _BP_MIN_HEAD_DIM else default_prefetch_dist(hd)),
        )
    if s.v_lds_layout is None:
        s = replace(s, v_lds_layout="transposed" if s.k_prefetch_dist else "row")
    if s.block_n is None:
        s = replace(s, block_n=default_block_n(hd, meta.causal, s.k_prefetch_dist))
    if s.block_m is None:
        # Always resolved, so there is exactly one BLOCK_M in the system. It
        # used to be filled only on the distance-0 path, with the host
        # separately computing its own copy for sequence padding and the grid
        # -- two values that agreed only because `default_block_m` happens not
        # to depend on the prefetch distance at any current head_dim.
        # BLOCK_M is invariant to row_subtiles by construction; see the
        # Q_TILES_PER_BLOCK comment in the kernel.
        s = replace(s, block_m=default_block_m(hd, s.k_prefetch_dist))
    if s.bias_pair_read is None:
        s = replace(s, bias_pair_read=default_bias_pair_read(hd, meta.bias))
    if s.bias_pitch_head_fastest is None:
        s = replace(s, bias_pitch_head_fastest=default_bias_pitch_head_fastest(hd, meta.bias))
    if s.q_heads_per_block is None:
        s = replace(s, q_heads_per_block=1)
    check_head_packing(s.q_heads_per_block, s.block_m, _ROWS_PER_Q_TILE * s.row_subtiles)
    if s.skip_unit_rescale is None:
        s = replace(s,
                    skip_unit_rescale=default_skip_unit_rescale(hd,
                                                                meta.causal,
                                                                bool(meta.bias),
                                                                bool(meta.dropout)))
    return s.with_flyc_fields()


def check_head_packing(q_heads, block_m, rows_per_wave):
    """GQA head packing's geometry: `q_heads` (a power of two) heads of
    `block_m / q_heads` rows each, every wave (`rows_per_wave` rows) inside one
    head. Raises ValueError otherwise."""
    if q_heads < 1 or q_heads & (q_heads - 1):
        raise ValueError(f"q_heads_per_block must be a power of two, got {q_heads}")
    if block_m % (q_heads * rows_per_wave):
        raise ValueError(f"q_heads_per_block {q_heads} splits block_m {block_m} into rows that are not "
                         f"whole waves of {rows_per_wave} rows")


@dataclass(frozen=True)
class FmhaPlan:
    """Everything a host needs for one build, from one call.

    The two are not independent -- the knobs follow from the metadata by way
    of the ladder -- which is why they are produced together and why a caller
    should never assemble them separately.
    """

    meta: FmhaInputMetadata
    knobs: FmhaKnobs


def plan(request: FmhaInputMetadata, overrides: FmhaKnobs | None = None) -> FmhaPlan:
    """The one entry point into tuning: the caller's inputs in, a full plan out.

    The rounding up to a compiled tile lands in `FmhaPlan.meta.block_dmodel`,
    which is the width baked into the binary and therefore the maximum head_dim
    it can serve; `meta.padded_head` records whether the two differ. Both
    overwrite whatever `request` carried. No caller needs the ladder, the
    maximum, or the block-size tables -- every one of those used to be imported
    by the interface, which meant the ordering between them lived at the call
    site.

    Raises for a head_dim past the largest compiled tile.
    """
    head_dim = request.head_dim
    if head_dim < 1 or head_dim > MAX_HEAD_DIM:
        raise ValueError(f"kernel requires 1 <= head_dim <= {MAX_HEAD_DIM}, got {head_dim}")
    block_dmodel = _round_to_ladder(head_dim)
    # A V extent equal to QK's (the filled default) shares the rounded tile.
    block_dmodel_v = block_dmodel if request.head_dim_v == head_dim else request.head_dim_v
    meta = replace(request,
                   block_dmodel=block_dmodel,
                   block_dmodel_v=block_dmodel_v,
                   padded_head=block_dmodel != head_dim)
    return FmhaPlan(meta, resolve_knobs(meta, overrides))


# ---------------------------------------------------------------------------
# Per-call rules (`ati.derives` yielded by `variants`, `ir/runtime_rules.py`):
# JIT applies the ones holding for a call, AOT builds one image per distinct
# override set and its selector picks one per call.
#
# AOT builds the masks as CAUSAL_TYPE 0 or 3: causal rides the window build,
# fed the sentinel bounds (`host.fwd_causal_types`). So the rules key on
# `meta.causal`, and JIT's causal types 1 and 2 take the window build's rules.
# Bias and dropout functionals keep one build unless a table names them: the
# sweep measured bias at three head dims and dropout not at all.
# ---------------------------------------------------------------------------

# BLOCK_M by `max_seqlen_q`: (head_dim, mask) -> (largest max_seqlen_q, BLOCK_M),
# mask "none", "causal" (the window build) or "bias" (non-causal).
#
# A query block of BLOCK_M rows over fewer rows idles most of its waves and
# still streams all of K and V, and BLOCK_M 256 (`_Q_TILES_BY_HEAD_DIM` 16)
# does so up to Sq 256. From the short-sequence sweep (2026-12-09, bf16, fixed
# B*H*pairs, Sq x Sk 16..8192 with the rows below the bound, every Sk), the
# geomean / worst cell of the rule's cells against the per-functional BLOCK_M;
# causal is bottom-right causal and the 128-wide window together:
#
#   head_dim  mask    BLOCK_M  rule              geomean  worst
#   16        none    128      Sq <= 64:   32     1.60    1.23
#   16        causal  128      Sq <= 512:  32     1.30    0.98
#   64        none    256      Sq <= 128: 128     1.60    0.97   (fp16 the same)
#   64        causal  256      Sq <= 128: 128     1.62    0.98   (fp16 the same)
#   64        bias    256      Sq <= 64:  128     1.43    1.04   (Sq 128 loses 5%)
#   80        none    256      Sq <= 64:  128     1.44    0.97
#   80        causal  256      Sq <= 64:   64     1.56    1.08
#   96        none    256      Sq <= 128: 128     1.44    0.98
#   96        causal  256      Sq <= 128: 128     1.42    0.97
#   160       none    256      Sq <= 32:   64     1.41    1.07
#   160       causal  256      Sq <= 128: 128     1.55    0.98
#
# The bound is where the gain stops: past it BLOCK_M 256 is ahead again, and
# from Sq 256 the smaller blocks lose up to 25% (160, non-causal: 0.76). The
# BLOCK_M 128 builds (128, 192) and the sharded ones gain nothing; 224 and 256
# lose at every Sq, their registers set by the 16-wave block.
_SHORT_Q_BLOCK_M: dict[tuple[int, str], tuple[int, int]] = {
    (16, "none"): (64, 32),
    (16, "causal"): (512, 32),
    (64, "none"): (128, 128),
    (64, "causal"): (128, 128),
    (64, "bias"): (64, 128),
    (80, "none"): (64, 128),
    (80, "causal"): (64, 64),
    (96, "none"): (128, 128),
    (96, "causal"): (128, 128),
    (160, "none"): (32, 64),
    (160, "causal"): (128, 128),
}

# BLOCK_N by `max_seqlen_k`: (head_dim, mask) -> (largest max_seqlen_k, BLOCK_N).
#
# The narrow body's wide KV tile (`_DIST0_BLOCK_N_BY_HEAD_DIM_NONCAUSAL`, 128
# at head_dim 16) amortises the per-tile softmax over keys a short sequence
# does not have: at Sk <= 64 a 128-column tile is mostly padding. BLOCK_N 64
# there, same sweep: 1.16-1.72x on every Sq (geomean 1.53). A numerics change
# for those calls: the KV loop sums 64-column tiles instead of one.
_SHORT_K_BLOCK_N: dict[tuple[int, str], tuple[int, int]] = {
    (16, "none"): (64, 64),
}

# BLOCK_M of the window build by the window's width: head_dim -> (widest
# `window_left` and `window_right`, BLOCK_M), for calls past the short-Q rule
# with `max_seqlen_k` >= `_WINDOW_MIN_SEQLEN_K`.
#
# A 256-row block under a band of W keys walks 256 + W key columns for W per
# row; 64 or 128 rows waste less of each tile. Causal (the sentinels, `ge(...,
# 0)` fails) keeps 256: there the long-sequence tables chose it. Bottom-right
# windows (L, 0), Sq x Sk over {256..8192} x {1024..8192}, bf16, fixed
# B*H*pairs, interleaved, geomean / worst cell against BLOCK_M 256:
#
#   head_dim  BLOCK_M  L=128          L=512          L=2048         causal
#   64        128      1.233 / 1.076  1.255 / 1.154  1.094 / 1.044  1.058 / 0.978
#   80         64      1.180 / 1.059  1.077 / 0.984  0.841 / 0.765
#   96         64      1.245 / 1.027  1.171 / 0.979  1.016 / 0.969
#   160       128      1.232 / 1.031  1.167 / 1.035  1.071 / 1.036  1.045 / 0.982
#
# Hence the widths: 2048 where 2048 still gains 6-9%, 512 where it stops.
# Short Sk is left out: with Sq well past Sk most rows are dead and the smaller
# block lost up to 5% (Sk 256-512 at Sq >= 2048).
_WINDOW_MIN_SEQLEN_K = 1024
_WINDOW_BLOCK_M: dict[int, tuple[int, int]] = {
    64: (2048, 128),
    80: (512, 64),
    96: (512, 64),
    160: (2048, 128),
}


# GQA head packing (`q_heads_per_block`) by `max_seqlen_q` and the GQA ratio
# (`gqa_group`): (head_dim, mask) -> {ratio: ((largest max_seqlen_q, q heads
# per block), ...)}, tiers in Sq order. BLOCK_M stays what the other rules
# make it (`_SHORT_Q_BLOCK_M`), so the wave count does not move: a block packs
# q heads of BLOCK_M / q rows each and reads each K/V tile once for them.
#
# At short Sq a one-head block idles most of its rows; packing fills them. It
# is the only short-Sq route at 224 and 256, whose smaller blocks spill (BLOCK_M
# 256, 16 waves: each thread's share of the cooperative K/V loads). From the
# GQA sweep (2026-12-09, `coverage_space.gqa_groups`: bf16, Hq 16, Sq x Sk
# 16..8192, packed and unpacked interleaved): per Sq, the packing with the best
# geomean over Sk, kept while it clears 3% with no cell under 0.98 (the
# previous tier's packing kept where within 3% of the best). Geomean / worst
# cell at Sq 16 and at the last tier's bound, packed over unpacked:
#
#   head_dim mask   ratio  tiers (Sq <= bound: q heads)   Sq 16        bound
#   64       none   2/4/8  64: 2/4/8                      1.69-4.49    1.37-1.56 / 0.98
#   64       causal 2/4/8  1024: 2/4/8                    1.72-4.60    1.05-1.10 / 0.98
#   128      none   2      64: 2                          1.54 / 1.28  1.31 / 0.98
#   128      none   4/8    32: 4/8                        2.57-4.10    2.14-2.59 / 1.07
#   128      causal 2/4    128: 2/4                       1.56-2.65    1.09-1.16 / 1.01
#   128      causal 8      256: 8                         4.16 / 2.08  1.08 / 1.00
#   192      none   2/4/8  32: 2/4/8                      1.54-4.05    1.37-2.61 / 1.03
#   192      causal 2      32: 2                          1.55 / 1.46  1.38 / 1.03
#   192      causal 4      512: 4, 1024: 2                2.63 / 1.89  1.04 / 1.00
#   192      causal 8      256: 8, 512: 4, 1024: 2        4.06 / 2.15  1.04 / 1.01
#   224      none   2/8    64: 2/8                        1.84-6.20    1.70-2.92 / 1.24
#   224      none   4      128: 4                         3.49 / 2.89  1.62 / 0.99
#   224      causal 2      4096: 2                        1.87 / 1.69  1.04 / 1.00
#   224      causal 4      4096: 4                        3.54 / 3.04  1.05 / 0.99
#   224      causal 8      2048: 8, 4096: 4               6.15 / 4.00  1.05 / 0.99
#   256      none   2      32: 2                          1.87 / 1.66  1.92 / 1.54
#   256      none   4/8    128: 4/8                       3.52-6.32    1.63-1.67 / 0.99
#   256      causal 2      32: 2                          1.86 / 1.61  1.94 / 1.79
#   256      causal 4      2048: 4                        3.52 / 2.89  1.06 / 0.98
#   256      causal 8      512: 8, 2048: 4                6.41 / 4.08  1.07 / 1.00
#
# The before/after run (packed against `q_heads_per_block` 1, interleaved, the
# 128-wide window too) cut the 224 causal tiers at 4096: at 8192 they were
# 1.00-1.02. Over its 2380 changed forward cells: 24 under 0.99, none under
# 0.976, all Sk <= 32 at Sq 64 (ratio 2, 64 and 128) or Sk 256 under Sq >=
# 2048 (rows that see no key).
#
# (causal: bottom-right; the window build shares the rules.) Banded blocks keep
# gaining past a short Sq, as from the smaller per-head row tile a BLOCK_M rule
# would give, without the spills of fewer waves. Head dims not swept (48, 80,
# 96, 160) do not pack, nor do the narrow and sharded bodies (16, 32, 384,
# 512), which build no packing.
_GQA_PACKING: dict[tuple[int, str], dict[int, tuple[tuple[int, int], ...]]] = {
    (64, "none"): {2: ((64, 2),), 4: ((64, 4),), 8: ((64, 8),)},
    (64, "causal"): {2: ((1024, 2),), 4: ((1024, 4),), 8: ((1024, 8),)},
    (128, "none"): {2: ((64, 2),), 4: ((32, 4),), 8: ((32, 8),)},
    (128, "causal"): {2: ((128, 2),), 4: ((128, 4),), 8: ((256, 8),)},
    (192, "none"): {2: ((32, 2),), 4: ((32, 4),), 8: ((32, 8),)},
    (192, "causal"): {2: ((32, 2),), 4: ((512, 4), (1024, 2)), 8: ((256, 8), (512, 4), (1024, 2))},
    (224, "none"): {2: ((64, 2),), 4: ((128, 4),), 8: ((64, 8),)},
    (224, "causal"): {2: ((4096, 2),), 4: ((4096, 4),), 8: ((2048, 8), (4096, 4))},
    (256, "none"): {2: ((32, 2),), 4: ((128, 4),), 8: ((128, 8),)},
    (256, "causal"): {2: ((32, 2),), 4: ((2048, 4),), 8: ((512, 8), (2048, 4))},
}


# GQA head packing splits the block's waves over its heads, so its rules hold
# on the geometry they were measured with: a call that pins the block's rows,
# row sub-tiles or shards keeps one head per block (`tuning_fwd.plan_in`).
RULE_GEOMETRY = {'q_heads_per_block': frozenset({'block_m', 'row_subtiles', 'shards'})}


def gqa_packing_rules(table):
    """The `ati.derives` rules of a `_GQA_PACKING` row: `q_heads_per_block` by
    the GQA ratio (exactly: a block's heads must share a KV head) and
    `max_seqlen_q`, one per tier."""
    for ratio, tiers in sorted(table.items()):
        lo = 0
        for bound, q_heads in tiers:
            when = (ati.eq('gqa_group', ratio), ati.le('max_seqlen_q', bound))
            if lo:
                when = when + (ati.gt('max_seqlen_q', lo),)
            yield ati.derives('q_heads_per_block', to=q_heads, when=when)
            lo = bound


def _mask(meta: FmhaInputMetadata) -> str | None:
    """The rule tables' mask key; None for a functional the tables do not cover."""
    if meta.dropout:
        return None
    if meta.causal:
        return None if meta.bias else "causal"
    return "bias" if meta.bias else "none"


def variants(meta: FmhaInputMetadata):
    """The per-call rules of `meta`'s functional."""
    key = (meta.block_dmodel, _mask(meta))
    short_q = 0
    if key in _SHORT_Q_BLOCK_M:
        short_q, block_m = _SHORT_Q_BLOCK_M[key]
        yield ati.derives('block_m', to=block_m, when=ati.le('max_seqlen_q', short_q))
    if key[1] == "causal" and meta.block_dmodel in _WINDOW_BLOCK_M:
        width, block_m = _WINDOW_BLOCK_M[meta.block_dmodel]
        yield ati.derives('block_m',
                          to=block_m,
                          when=(ati.gt('max_seqlen_q', short_q),
                                ati.ge('max_seqlen_k', _WINDOW_MIN_SEQLEN_K),
                                ati.ge('window_left', 0),
                                ati.le('window_left', width),
                                ati.ge('window_right', 0),
                                ati.le('window_right', width)))
    if key in _SHORT_K_BLOCK_N:
        bound, block_n = _SHORT_K_BLOCK_N[key]
        yield ati.derives('block_n', to=block_n, when=ati.le('max_seqlen_k', bound))
    if key in _GQA_PACKING:
        yield from gqa_packing_rules(_GQA_PACKING[key])


# Unified entry (flyc/tuning_fwd.py): the shared metadata, pinned.


def entry_resolve(meta, *, overrides=None) -> FmhaKnobs:
    # Strides are runtime arguments: one binary serves every layout, which is
    # also what keeps `num_heads` out of the emitted code.
    knobs = resolve_knobs(meta, pinned(FmhaKnobs, overrides, strides_constexpr=False))
    assert not knobs.strides_constexpr, \
        'num_heads is only safe to ignore while STRIDE_TOKEN stays behind strides_constexpr'
    return knobs


def entry_plan(meta, *, overrides=None):
    p = plan(meta, knobs_of(FmhaKnobs, overrides))
    return p.meta, p.knobs


def body(meta: FmhaInputMetadata, knobs: FmhaKnobs) -> str:
    """Which forward body builds a resolved (meta, knobs) pair.

    'narrow' stages K at prefetch distance 0 (the policy's head dims 16 and
    32); 'sharded' splits the head dim over waves or stages V^T in column
    chunks (384 and 512); 'main' is everything else (48-256). The shard count
    and the chunk count are derived as the bodies derive them: a pinned
    `shards`, else 1 under two row sub-tiles, else `resolve_shards`.

    Each body asserts the knobs it does not build. Combinations no body builds,
    never shipped and dropped at the switch-over: `v_prefetch_dist=0`, a
    `v_lds_layout` other than the prefetch distance's ('row' at distance 0,
    'transposed' at 1), `row_subtiles=2` outside 'main', and distance 0 with
    shards.
    """
    if knobs.k_prefetch_dist == 0:
        return "narrow"
    hd = meta.block_dmodel
    vo_width = meta.block_dmodel_v
    if knobs.shards is not None:
        shards = knobs.shards
    elif knobs.row_subtiles > 1:
        shards = 1
    else:
        shards = resolve_shards(hd, vo_width, knobs.block_n)
    if shards > 1 or vo_chunks(vo_width, knobs.block_n, shards) > 1:
        return "sharded"
    return "main"


def entry_build(meta, knobs: FmhaKnobs):
    from .fwd import build_fwd_module_primary
    return build_fwd_module_primary(meta, knobs)

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Knob classes of the gfx1201 attention kernels (forward, dQ, dK/dV).

Plain data and flydsl-free: the code generator imports them to record the
resolved knobs. The policy that fills them is in `tuning_fwd.py`,
`tuning_dq.py` and `tuning_dkdv.py`, which also pick the body that builds them.
"""

from dataclasses import dataclass

from fmha_knobs import (
    GRID_AXIS_HEAD_FASTEST,
    GRID_AXIS_TILE_FASTEST,
    FlycKVKnobs,
    FlycQKnobs,
)

__all__ = ["BwdDkDvKnobs", "BwdDqKnobs", "FmhaKnobs"]


@dataclass(frozen=True)
class FmhaKnobs(FlycQKnobs):
    """How to compute it. Every field `None` means "policy decides".

    `None` rather than a literal default on purpose: it is the only way
    `resolve_knobs` can tell "the caller wants 1" from "the caller did not
    say", and that difference is the whole point of the overrides argument.
    """

    d_offset: int | None = None

    block_n: int | None = None
    # K's prefetch distance selects the body (`tuning_fwd.body`): 0 is the
    # narrow body, 1 the main or sharded one. V is always prefetched one tile
    # ahead, and staged row-major at K distance 0, transposed at 1: those are
    # the only values of `v_prefetch_dist` (1) and `v_lds_layout` any body
    # builds. `v_prefetch_dist=0` and a layout that does not match the
    # distance were never shipped, and were dropped at the switch-over to the
    # flex_gemm bodies; so were `row_subtiles=2` outside the main body (head
    # dims 48-256, unsharded) and distance 0 together with `shards` > 1. The
    # bodies assert against all four.
    k_prefetch_dist: int | None = None
    v_prefetch_dist: int | None = None
    v_lds_layout: str | None = None
    row_subtiles: int | None = None
    kv_addr_hoist: bool | None = None

    # The two knobs `resolve_knobs` cannot fill. Both are derived from
    # NUM_WAVES, which the builder computes from the shard count and the tile
    # geometry, so filling them here would mean duplicating that derivation.
    # `None` means "derive it"; every other field is guaranteed resolved.
    flat_work_group_size: int | None = None
    shards: int | None = None
    sched_strategy: str | None = None

    # The explicit `arith.FastMathFlags` set put on the *softmax* operations
    # -- "fast", "noninf" or "safe". "fast" includes `ninf`, which silently
    # deleted the KV tail mask once. The whole-compilation options are build
    # options, not knobs: `fmha_utils.COMPILE_HINTS`.
    fp_mode: str | None = None
    strides_constexpr: bool | None = None

    lpt_tile_order: bool | None = None
    # Renumber the (head, Q tile) grid so consecutive blocks are Q tiles of
    # one head, which share its K and V in the cache (`utils.grid_q_tile`),
    # when one batch entry's K and V (num_head_k * max_seqlen_k rows of K and
    # V, a run-time test) exceed this many bytes; 0 always, negative never.
    tile_fastest_kv_bytes: int | None = None
    unsafe_no_kv_clamp: bool | None = None
    # A bias build reads its bias in tile pairs: an even KV tile reads its
    # own and the next tile's (a whole line of each row), and carries the
    # next's (`softmax.bias_pair_read`). The main body only; inert without a
    # bias. The same values: only when they are read moves.
    bias_pair_read: bool | None = None
    # A bias build whose bias row pitch is a multiple of 4 KiB (a run-time
    # test) keeps the grid head-fastest even where `tile_fastest_kv_bytes`
    # would renumber it (`utils.unless_bias_pitch_aliases`). Inert without a
    # bias.
    bias_pitch_head_fastest: bool | None = None
    # GQA head packing: a block serves this many query heads of one KV group,
    # `block_m / q_heads_per_block` rows each (wave w on head w // (waves / q_heads_per_block)),
    # and the grid has `num_head_q / q_heads_per_block` head slots. `block_m` stays
    # the block's rows, so the wave count does not move. The main body only;
    # a call's GQA ratio must be a multiple (`host.check_head_packing`).
    q_heads_per_block: int | None = None
    # Skip `O *= corr` when corr is exactly 1.0 on every lane of the wave (no
    # row's max moved), behind one ballot (`softmax.rescale_unless_unit`).
    # Every body. Bit-identical: the running max is exact, so such a corr is
    # exp2(0) = 1.0, and x * 1.0 == x. Not gfx950's `lazy_rescale`, which
    # skips below a threshold and moves numerics.
    skip_unit_rescale: bool | None = None

    # Every body of the kernel (`fwd.py`, `fwd_narrow.py`, `fwd_sharded.py`)
    # has this name and parameter list; AOT reads the launch arguments from
    # FLYC_SOURCE alone.
    FLYC_SOURCE = "gfx1201/fwd.py"
    FLYC_KERNEL_NAME = "flash_attn_func_aiw_kernel"
    FLYC_GRID_AXIS_ORDER = GRID_AXIS_HEAD_FASTEST


@dataclass(frozen=True)
class BwdDqKnobs(FlycQKnobs):
    """How to compute it. Every field `None` means "policy decides"."""

    block_n: int | None = None
    num_waves: int | None = None
    # Waves cooperating on one Q row sub-tile. `num_waves // shards` Q row
    # sub-tiles per workgroup, hence `block_m = 16 * num_waves // shards`.
    shards: int | None = None
    kt_lds_layout: str | None = None
    kv_addr_hoist: bool | None = None
    kv_prefetch_dist: int | None = None
    # A bias build's B(j+1) carried in VGPRs (1), or B(j) loaded in its own
    # tile (0). Inert without a bias.
    bias_prefetch_dist: int | None = None
    # A bias build's dB stores non-temporal (streaming). Inert without a bias.
    db_nontemporal: bool | None = None
    # A padded build writes 0 into dQ's head-dim slack, the columns
    # [hdim, ceil8(hdim)) of the 8-column store that straddles hdim. Only the
    # transposed K^T (`kt_lds_layout='transposed'`) needs code for it, a
    # whole-vector select per loaded block; the derived K^T reads K's slack as
    # 0 already. Inert unpadded.
    #
    # Off by default: the slack is the caller's under the 8xD contract
    # (docs/attention-kernel-numerical-error-lessons/README.md), so finite
    # values there are allowed, and zeroing costs -2.6% at hd 187 non-causal.
    # Measurements and the reason it is not free: `tuning_dq._ZERO_DQ_SLACK`.
    zero_dq_slack: bool | None = None

    flat_work_group_size: int | None = None
    sched_strategy: str | None = None

    # Per-op fastmath flags; see `FmhaKnobs.fp_mode`.
    #
    # "noninf" is load-bearing here for the same reason it is there and one
    # more: this kernel writes -inf into the scores of masked columns *and*
    # reads a +inf logsumexp for rows the forward found no keys for. `ninf`
    # licenses the compiler to assume neither exists.
    fp_mode: str | None = None

    lpt_tile_order: bool | None = None
    # The forward's: renumber the (head, Q tile) grid so consecutive blocks
    # are Q tiles of one head (`utils.grid_q_tile`) when one batch entry's K
    # and V exceed this many bytes (a run-time test); 0 always, negative never.
    tile_fastest_kv_bytes: int | None = None
    # GQA head packing, the forward's (`FmhaKnobs.q_heads_per_block`): a block
    # serves this many query heads of one KV group, `block_m / q_heads_per_block`
    # rows each.
    q_heads_per_block: int | None = None

    FLYC_SOURCE = "gfx1201/dq.py"
    FLYC_KERNEL_NAME = "bwd_dq_kernel"
    FLYC_GRID_AXIS_ORDER = GRID_AXIS_HEAD_FASTEST


@dataclass(frozen=True)
class BwdDkDvKnobs(FlycKVKnobs):
    """How to compute it. Every field `None` means "policy decides"."""

    block_m: int | None = None
    num_waves: int | None = None
    lpt_tile_order: bool | None = None
    split_head_dim: bool | None = None

    # `split_head_dim` selects the body (`tuning_dkdv.body`): the team body
    # under it, the narrow one otherwise.
    #
    #   contraction_shards  ways the S / dP contraction is split across a team
    #                       (team body only; the narrow body asserts 1). 1 is
    #                       the role-only pair ("split"), more is "wide".
    #   transposed_source   "tile" stages Q^T/dO^T in LDS; "derived" reads the
    #                       same operands strided out of the row-major tiles and
    #                       does not allocate them. Both bodies build both.
    contraction_shards: int | None = None
    transposed_source: str | None = None

    # Q-block prefetch distance. 0: each block's Q, dO (and Q^T, dO^T, LSE,
    # Delta) are loaded and staged at its start. 1: the next block's are
    # loaded right after this one's are staged, and ride the back edge in
    # VGPRs.
    q_prefetch_dist: int | None = None

    # `rocdl.waves_per_eu`: the waves per SIMD the register allocator keeps
    # room for. 0 leaves it to the compiler.
    waves_per_eu: int | None = None

    # Function attributes and floating-point latitude. `fp_mode` is the
    # forward's: the explicit flag set on the softmax-ish arithmetic.
    sched_strategy: str | None = None
    fp_mode: str | None = None

    # Whether the Q/dO address hoists `row * stride_seq` out of the loop. See
    # `kv_off` in `utils.make_addr_pair`.
    addr_hoist: bool | None = None

    # Both bodies of the kernel (`dkdv.py`, `dkdv_team.py`) have this name and
    # parameter list; AOT reads the launch arguments from FLYC_SOURCE alone.
    FLYC_SOURCE = "gfx1201/dkdv.py"
    FLYC_KERNEL_NAME = "bwd_dkdv_kernel"
    FLYC_GRID_AXIS_ORDER = GRID_AXIS_TILE_FASTEST

# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx942's candidates for the shared coverage sweep (`flyc/devtools/coverage_worker.py`)."""

from gfx942 import tuning_dkdv, tuning_dq, tuning_fwd

# No fused backward on gfx942: the split backward serves every call.
FUSED_KV_LADDER = ()


def prefer_fused(**kwargs):
    return False


# dQ skips the dB store at run time when given no dB; no knob to pin.
DQ_NO_DB = {}


def dq_no_db_args(bias):
    """dQ launch arguments for no dB: a bias build takes a dB, and all-zero
    strides ask it to store nothing."""
    if bias is None:
        return {}
    return {"dbias": bias.new_zeros(bias.shape[3]).as_strided(bias.shape, (0, 0, 0, 1))}


# Per body, the wave counts and KV tiles to sweep. Fewer waves shrink
# `block_m` (rows per grid block), the lever for short Q. Past 128 the wide
# body asserts on 2 waves, and xwide runs 8 only.
_WAVES = {'narrow': (2, 4, 8), 'wide': (2, 4), 'xwide': (8,)}
_WIDE_W2_MAX_D = 128
_BLOCK_N = {'narrow': (32, 64), 'wide': (32,), 'xwide': (16,)}
# Narrow 64-key tiles outgrow the 64 KB LDS past this head dim.
_NARROW_N64_MAX_D = 64
# Rungs a neighbouring body also serves.
_ALSO = {128: ('wide',), 256: ('xwide',)}


def fwd_variants(meta, floor, cross_exact):
    """Forward candidates beyond the policy's builds, as `[(name, overrides)]`:
    every wave count and KV tile of the rung's body (and of a neighbour body
    that also serves it). `floor` is empty: gfx942 has no per-call D floor."""
    if cross_exact:
        raise ValueError('--fwd_cross_exact sweeps the exact KV walk, which gfx942 lacks')
    out = []
    tile = meta.block_dmodel
    for body in (tuning_fwd.body(tile), *_ALSO.get(tile, ())):
        for w in _WAVES[body]:
            for bn in _BLOCK_N[body]:
                if body == 'narrow' and bn == 64 and tile > _NARROW_N64_MAX_D:
                    continue
                if body == 'wide' and w == 2 and tile > _WIDE_W2_MAX_D:
                    continue
                out.append((f'{body}_w{w}_n{bn}', dict(floor, body=body, num_waves=w, block_n=bn)))
    return out


def split_variants(meta):
    """Split-backward variants, each changing one kernel's grid block: smaller
    dK/dV key blocks (`block_kv`) for short K, smaller dQ query blocks
    (`block_m`) for short Q. `[{label, dkdv or dq: overrides}]`."""
    tile = meta.block_dmodel
    out = []
    dkdv_body = tuning_dkdv.body(tile)
    if dkdv_body == 'narrow':
        for w in (2, 4):
            for kvb in (1, 2):
                out.append(dict(label=f'dkdv_w{w}_kvb{kvb}', dkdv=dict(num_waves=w, kv_blocks=kvb)))
    else:
        # The wide bodies build only 2 key columns per owner or the rung's default.
        out.append(dict(label='dkdv_subs2', dkdv=dict(kv_subs=2)))
    # The wide dQ body runs 4 waves only.
    if tuning_dq.body(tile) == 'narrow':
        for w in (2, 4, 8):
            out.append(dict(label=f'dq_w{w}', dq=dict(num_waves=w)))
    return out

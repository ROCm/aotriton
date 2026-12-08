# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tuning policy of the gfx942 dK/dV backward (`dkdv.py`): bodies narrow
(head dims 32-128), wide (160-192), xwide (224-256) and xxwide (384-512).

flydsl-free: the code generator imports it. The body builders take their
defaults from here, so the two cannot drift.
"""

from fmha_knobs import GRID_AXIS_HEAD_FASTEST, GRID_AXIS_TILE_FASTEST, knobs_of  # noqa: F401  (the kernels read the grid axes here)
from fmha_meta import FmhaInputMetadata
import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import aotriton.template_instantiation as ati
from .knobs import MASK_PROB, MASK_SCORE, P_DROP_AT_STORE, P_DROP_PER_ELEM, BwdDkDvKnobs
from .tuning_fwd import LADDER, check_tile, derive, plan, resolve_fields, rung  # noqa: F401  (re-exported for the kernels and benches)

# Rows of one 16x16x16 MFMA block: the q tile per loop step and the kv unit.
BLOCK_ROWS = 16


def default_num_waves(head_dim):
    return 4


def default_kv_blocks(head_dim):
    """16-row kv blocks each wave keeps resident: K, V, dK^T and dV^T cost
    3 * 16 * kv_blocks * head_dim / 64 registers. 2 is best or tied at every rung
    (B2 H32 S8k); 3 and 4 run out of registers at d128 and lose at d64 too."""
    return 2


def default_waves_per_eu(head_dim, bias=False):
    """One wave per SIMD: at d128 the resident set alone is 192 of 256 registers,
    and two waves per SIMD at d64 measured the same. d96 takes two except with bias.
    B2 H32 d96, ms, one vs two waves:
        dense S4k 2.01 / 1.74, S8k 7.82 / 6.52; dropout 0.2 S8k 11.0 / 9.0
        causal S2k 0.32 / 0.40, S4k 1.08 / 1.17, S8k 3.84 / 3.61, S16k 14.9 / 13.1
        bias S4k 2.64 / 6.64, S8k 10.2 / 26.4
    Causal flips with seqlen (an input-time choice); two win where time is spent."""
    return 2 if head_dim == 96 and not bias else 1


def default_interleave_valu(head_dim):
    """VALU ops the scheduler is asked to place after each S/dP MFMA; 0 leaves it free."""
    return 3


def default_grid_axis_order(causal):
    """Causal: head-fastest launches every head's long low-kv tiles first (B2 H32 S8k
    d128: 434 vs 331 TFLOPS, d192: 431 vs 336); otherwise tile-fastest shares Q/dO
    in L2 (448 vs 438)."""
    return GRID_AXIS_HEAD_FASTEST if causal else GRID_AXIS_TILE_FASTEST


def body(head_dim):
    """Which body serves a compiled head dim. xwide's role-split teams win from 224
    (B2 H32 S8k dense/causal TFLOPS, wide -> xwide): 224 333/328 -> 448/438,
    256 371/366 -> 464/444; they lose at 192 (446 -> 423) and 160 (418 -> 403).
    xxwide's teams also shard the contraction and win from 384 (xwide -> xxwide,
    dense/causal/dropout/bias): 384 436/417/398/412 -> 452/420/405/414,
    512 341/226/217/369 -> 423/390/372/382."""
    if head_dim <= 128:
        return 'narrow'
    if head_dim <= 192:
        return 'wide'
    return 'xwide' if head_dim <= 256 else 'xxwide'


def default_kv_subs(head_dim):
    """16-key columns per wave (wide) or per team (xwide, xxwide).
    xwide: a wave holds 0.375 * D * kv_subs registers of state; 4 at 256 (B2 H32
    S8k: 464 vs 397 at 2). xxwide: 0.1875 * D * kv_subs; the most that does not
    spill: 4 at 384 (452 vs 418 at 3), 3 at 512 (4 spills 462; 3: 423, 2: 390)."""
    if body(head_dim) == 'xwide':
        return 4
    if body(head_dim) == 'xxwide':
        return 4 if head_dim <= 384 else 3
    return 2


def body_kv_subs(body_name, head_dim):
    """kv_subs of a `body_name` build by default: the policy's on its own rungs, else 2.
    wide keeps 2: 32 keys halve the LDS and global traffic per FLOP, at 1.5 * D
    registers (which spills past 224)."""
    return default_kv_subs(head_dim) if body(head_dim) == body_name else 2


# Per body; dropout_scale_at by A/B at B4 H32 bf16, dropout 0.2.
_MASK_AT = {'narrow': MASK_SCORE, 'wide': MASK_PROB, 'xwide': MASK_PROB, 'xxwide': MASK_SCORE}
_DROPOUT_SCALE_AT = {'narrow': P_DROP_AT_STORE,
                     'wide': P_DROP_AT_STORE,
                     'xwide': P_DROP_AT_STORE,
                     'xxwide': P_DROP_PER_ELEM}


def default_mask_at(body_name):
    """Where `body_name`'s band mask lands: the score before exp2 or P after it."""
    return _MASK_AT[body_name]


def default_dropout_scale_at(body_name):
    """Where `body_name` applies dropout's 1/(1-p) to P for dV: per element or at the dV store."""
    return _DROPOUT_SCALE_AT[body_name]


# The wide bodies' key owners, each holding 16 * kv_subs keys: wide's waves,
# xwide's two-wave teams, xxwide's one four-wave team.
_KV_OWNERS = {'wide': 4, 'xwide': 2, 'xxwide': 1}


def block_kv(body_name, *, num_waves=None, kv_blocks=None, kv_subs=None):
    """KV rows per workgroup: what the grid's tile axis divides max_seqlen_k by.
    narrow: `num_waves` waves of `kv_blocks` blocks; the others: `kv_subs` per owner."""
    if body_name == 'narrow':
        return num_waves * kv_blocks * BLOCK_ROWS
    return _KV_OWNERS[body_name] * kv_subs * BLOCK_ROWS


def policy(head_dim, causal, bias=False, body_name=None):
    """The build of one functional by `body_name` (default: the head dim's), as a
    dict of knobs: the builder's keyword arguments plus `block_kv` and
    `GRID_AXIS_ORDER`, which the C++ grid_calculator reads. `GRID_AXIS_ORDER` is
    passed to the builder as `grid_axis_order`."""
    if head_dim not in LADDER:
        raise ValueError(f'head_dim {head_dim} is not on the gfx942 dK/dV ladder {LADDER}')
    name = body_name or body(head_dim)
    return dict(_body_policy(name, head_dim, causal, bias),
                mask_at=default_mask_at(name),
                dropout_scale_at=default_dropout_scale_at(name))


def _body_policy(name, head_dim, causal, bias):
    """`policy`'s body-specific knobs."""
    if name != 'narrow':
        subs = body_kv_subs(name, head_dim)
        return dict(kv_subs=subs,
                    waves_per_eu=1,
                    block_kv=block_kv(name, kv_subs=subs),
                    GRID_AXIS_ORDER=default_grid_axis_order(causal))
    nw = default_num_waves(head_dim)
    kvb = default_kv_blocks(head_dim)
    return dict(num_waves=nw,
                kv_blocks=kvb,
                waves_per_eu=default_waves_per_eu(head_dim, bias),
                interleave_valu=default_interleave_valu(head_dim),
                block_kv=block_kv(name, num_waves=nw, kv_blocks=kvb),
                GRID_AXIS_ORDER=default_grid_axis_order(causal))


def resolve_knobs(meta: FmhaInputMetadata, overrides: BwdDkDvKnobs | None = None) -> BwdDkDvKnobs:
    """The complete configuration for `meta`'s tile; `overrides`' fields win.
    `block_kv` follows from the resolved body and geometry; an explicit one must agree."""
    check_tile(meta)
    k = overrides or BwdDkDvKnobs()
    name = k.body or body(meta.block_dmodel)
    defaults = dict(policy(meta.block_dmodel, meta.causal, meta.bias, name), body=name, block_kv=None)
    k = resolve_fields(k, defaults)
    extent = block_kv(name, num_waves=k.num_waves, kv_blocks=k.kv_blocks, kv_subs=k.kv_subs)
    return derive(k, 'block_kv', extent).with_flyc_fields()


# Per-call rules (`ati.derives` yielded, `ir/runtime_rules.py`; the unified
# entry `flyc/tuning_dkdv.py` applies them for JIT and AOT alike).
def variants(meta: FmhaInputMetadata):
    """`_SHORT_SEQ`'s geometries for the calls in their boxes; the others keep the policy's."""
    for pins, preds in _SHORT_SEQ.get((meta.block_dmodel, meta.padded_head, meta.causal), ()):
        when = tuple(getattr(ati, op)(name, value) for name, op, value in preds)
        when = when[0] if len(when) == 1 else when
        for knob, value in pins.items():
            yield ati.derives(knob, to=value, when=when)


# Per-sequence-length geometries per (tile, padded, causal): knob pins and the
# box, an AND of `max_seqlen_q`/`max_seqlen_k` bounds, they hold for. Fewer key
# rows per block (narrow: waves x kv_blocks; wide bodies: kv_subs) for short K,
# where a 128-key block walks padding; at 512 also the grid order.
#
# Fitted as the forward's `_SHORT_SEQ` (gfx942/tuning_fwd.py), on the split
# backward of the coverage sweep (2026-12-03; Sq x Sk 1..8192, bf16 and fp16,
# features none/dropout/bias, every mask; each variant changes dK/dV only, so
# the times are the whole split backward and the dK/dV share gains more).
# Kept where the scope gains >= 3% in geomean and no cell is > 3% slower; padded
# scopes were swept at hd40 (64), 100 (128), 200 (224) and 240 (256). The wide
# bodies' rungs (160-512) were re-swept with the grid order too (2026-12-07):
# 160, 192 and padded 160 keep the policy's build.
_SHORT_SEQ = {
    # hd32: geomean 1.056x, worst cell 1.000, within 3% of best 16% -> 28% (600 cells)
    (32, False, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd32: geomean 1.040x, worst cell 1.018, within 3% of best 7% -> 15% (1600 cells)
    (32, False, True): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2, 'kv_blocks': 2}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 256))),
        ({'num_waves': 2, 'kv_blocks': 2}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 1024))),
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 64))),
    ],
    # hd64: geomean 1.049x, worst cell 1.024, within 3% of best 34% -> 54% (600 cells)
    (64, False, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd64: geomean 1.031x, worst cell 1.003, within 3% of best 38% -> 56% (1600 cells)
    (64, False, True): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd96: geomean 1.139x, worst cell 1.026, within 3% of best 30% -> 62% (600 cells)
    (96, False, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_k', 'le', 64))),
    ],
    # hd96: geomean 1.437x, worst cell 1.029, within 3% of best 4% -> 78% (1600 cells)
    (96, False, True): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 1024))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 128))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 64))),
    ],
    # hd128: geomean 1.073x, worst cell 1.030, within 3% of best 20% -> 43% (600 cells)
    (128, False, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_k', 'le', 64))),
    ],
    # hd128: geomean 1.060x, worst cell 1.029, within 3% of best 23% -> 57% (1600 cells)
    (128, False, True): [
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 256))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 1024))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 100))),
        ({'num_waves': 2, 'kv_blocks': 2}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 64))),
    ],
    # hd224: geomean 1.056x, worst cell 1.000, within 3% of best 39% -> 66% (600 cells)
    (224, False, False): [
        ({'kv_subs': 2}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd224: geomean 1.034x, worst cell 1.009, within 3% of best 20% -> 39% (1600 cells)
    (224, False, True): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'gt', 100))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_k', 'le', 64))),
    ],
    # hd256: geomean 1.128x, worst cell 1.005, within 3% of best 34% -> 91% (600 cells)
    (256, False, False): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 100),)),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_k', 'le', 64))),
    ],
    # hd256: geomean 1.124x, worst cell 1.030, within 3% of best 22% -> 92% (1600 cells)
    (256, False, True): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 128),)),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 4096))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 1024))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 100))),
    ],
    # hd40: geomean 1.062x, worst cell 1.009, within 3% of best 26% -> 46% (600 cells)
    (64, True, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd40: geomean 1.075x, worst cell 1.024, within 3% of best 16% -> 60% (1600 cells)
    (64, True, True): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 256))),
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 64))),
    ],
    # hd100: geomean 1.104x, worst cell 1.000, within 3% of best 22% -> 42% (600 cells)
    (128, True, False): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd100: geomean 1.058x, worst cell 1.020, within 3% of best 33% -> 55% (1600 cells)
    (128, True, True): [
        ({'num_waves': 2, 'kv_blocks': 1}, (('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 256))),
        ({'num_waves': 4, 'kv_blocks': 1}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 100))),
    ],
    # hd200: geomean 1.040x, worst cell 1.000, within 3% of best 38% -> 62% (600 cells)
    (224, True, False): [
        ({'kv_subs': 2}, (('max_seqlen_k', 'le', 64),)),
    ],
    # hd240: geomean 1.178x, worst cell 1.026, within 3% of best 39% -> 96% (600 cells)
    (256, True, False): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 100),)),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_k', 'le', 64))),
    ],
    # hd240: geomean 1.094x, worst cell 1.026, within 3% of best 29% -> 86% (1600 cells)
    (256, True, True): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 100),)),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 4096))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 256))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 16))),
    ],
    # hd512: geomean 1.037x, worst cell 1.027, within 3% of best 36% -> 88% (600 cells)
    (512, False, False): [
        ({'kv_subs': 2}, (('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'gt', 16))),
        ({'kv_subs': 2}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 1024))),
    ],
}


# Unified entry (flyc/tuning_dkdv.py): the shared metadata.


def entry_resolve(meta, *, overrides=None) -> BwdDkDvKnobs:
    return resolve_knobs(meta, knobs_of(BwdDkDvKnobs, overrides))


def entry_plan(meta, *, overrides=None):
    meta = plan(meta)
    return meta, resolve_knobs(meta, knobs_of(BwdDkDvKnobs, overrides))


def entry_build(meta, knobs: BwdDkDvKnobs):
    from .dkdv import build_fmha_bwd_dkdv_gfx942_module_primary
    return build_fmha_bwd_dkdv_gfx942_module_primary(meta, knobs)

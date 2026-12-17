# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tuning policy of the gfx942 backward dQ/dB kernel (`dq.py`): a narrow body
for head dims 32-128 and a wide one for 160-512.

flydsl-free, like `tuning_fwd.py`: the code generator imports it. The body
builders take their defaults from here, so the two cannot drift.
"""

from fmha_knobs import GRID_AXIS_HEAD_FASTEST, GRID_AXIS_TILE_FASTEST, knobs_of  # noqa: F401  (the kernels read the grid axes here)
from fmha_meta import FmhaInputMetadata
import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import aotriton.template_instantiation as ati
from .knobs import BwdDqKnobs
from .tuning_fwd import LADDER, check_tile, derive, plan, resolve_fields, rung  # noqa: F401  (re-exported for the kernels and benches)


def default_block_n(head_dim):
    """KV rows per tile: 48 MFMAs per tile at 64 and 128."""
    return 64 if head_dim <= 64 else 32


def default_grid_axis_order(causal):
    """Head-fastest: tile-fastest measured no better (B2 H32 S8k d128: 518 either
    way; causal 315 vs 444)."""
    return GRID_AXIS_HEAD_FASTEST


def default_lpt(causal):
    """Longest q tiles first under causal masks (B2 H32 S8k causal: d128 444 -> 471,
    d64 367 -> 418 TFLOPS)."""
    return causal


def body(head_dim):
    """Which body serves a compiled head dim."""
    return 'narrow' if head_dim <= 128 else 'wide'


# The narrow body's query rows per wave: the N of its 32x32x8 MFMA.
NARROW_WAVE_M = 32


def block_m(body_name, num_waves, causal, wave_m=None):
    """Query rows per grid block: what the C++ grid divides max_seqlen_q by. A
    causal wide block runs q tiles g and T-1-g, so it covers two."""
    if body_name == 'wide':
        return num_waves * wave_m * (2 if causal else 1)
    return num_waves * NARROW_WAVE_M


def wide_block_n(wave_m):
    """The wide body's KV rows per tile: one S^T MFMA tile."""
    return wave_m


def policy(head_dim, causal, body_name=None):
    """The build of one functional by `body_name` (default: the head dim's), as a
    dict of knobs. `block_m` (rows per grid block) and `GRID_AXIS_ORDER` are what
    the C++ grid_calculator reads."""
    if head_dim not in LADDER:
        raise ValueError(f'head_dim {head_dim} is not on the gfx942 dQ ladder {LADDER}')
    if (body_name or body(head_dim)) == 'wide':
        # 32 query rows per wave up to 256, 16 above.
        wave_m = 32 if head_dim <= 256 else 16
        return dict(block_m=block_m('wide', 4, causal, wave_m),
                    wave_m=wave_m,
                    num_waves=4,
                    block_n=wide_block_n(wave_m),
                    waves_per_eu=1,
                    GRID_AXIS_ORDER=GRID_AXIS_TILE_FASTEST)
    return dict(block_m=block_m('narrow', 8, causal),
                num_waves=8,
                block_n=default_block_n(head_dim),
                waves_per_eu=2,
                lpt=default_lpt(causal),
                GRID_AXIS_ORDER=default_grid_axis_order(causal))


def resolve_knobs(meta: FmhaInputMetadata, overrides: BwdDqKnobs | None = None) -> BwdDqKnobs:
    """The complete configuration for `meta`'s tile; `overrides`' fields win.
    `block_m` (and the wide body's `block_n`) follow from the resolved body and
    geometry; explicit ones must agree."""
    check_tile(meta)
    k = overrides or BwdDqKnobs()
    name = k.body or body(meta.block_dmodel)
    defaults = dict(policy(meta.block_dmodel, meta.causal, name), body=name, block_m=None)
    if name == 'wide':
        defaults['block_n'] = None
    k = resolve_fields(k, defaults)
    if name == 'wide':
        k = derive(k, 'block_n', wide_block_n(k.wave_m))
    return derive(k, 'block_m', block_m(name, k.num_waves, meta.causal, k.wave_m)).with_flyc_fields()


# Per-call rules (`ati.derives` yielded, `ir/runtime_rules.py`; the unified
# entry `flyc/tuning_dq.py` applies them for JIT and AOT alike).
def variants(meta: FmhaInputMetadata):
    """`_SHORT_SEQ`'s wave counts for the calls in their boxes; the others keep the policy's."""
    for pins, preds in _SHORT_SEQ.get((meta.block_dmodel, meta.padded_head, meta.causal), ()):
        when = tuple(getattr(ati, op)(name, value) for name, op, value in preds)
        when = when[0] if len(when) == 1 else when
        for knob, value in pins.items():
            yield ati.derives(knob, to=value, when=when)


# Per-sequence-length geometries per (tile, padded, causal): knob pins and the
# box, an AND of `max_seqlen_q`/`max_seqlen_k` bounds, they hold for. Fewer query
# rows per block for short Q, where a 256-row block walks padding: narrow fewer
# waves (block_m 64/128); wide, 4 waves only, 16 rows per wave (wave_m), and the
# grid order at longer Q (swept 2026-12-07, 256 on 2026-12-08; 512 keeps the
# policy's build).
#
# Fitted as the forward's `_SHORT_SEQ` (gfx942/tuning_fwd.py), on the split
# backward of the coverage sweep (2026-12-03; Sq x Sk 1..8192, bf16 and fp16,
# features none/dropout/bias, every mask; each variant changes dQ only, so
# the times are the whole split backward and the dQ share gains more).
# Kept where the scope gains >= 3% in geomean and no cell is > 3% slower; padded
# scopes were swept at hd40 (64), 100 (128), 200 (224) and 240 (256).
_SHORT_SEQ = {
    # hd32: geomean 1.226x, worst cell 1.000, within 3% of best 16% -> 64% (600 cells)
    (32, False, False): [
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 64),)),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd32: geomean 1.176x, worst cell 1.027, within 3% of best 7% -> 62% (1600 cells)
    (32, False, True): [
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 64),)),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 16))),
    ],
    # hd64: geomean 1.077x, worst cell 1.000, within 3% of best 34% -> 73% (600 cells)
    (64, False, False): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'le', 128))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'gt', 128))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'gt', 64))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 128))),
    ],
    # hd64: geomean 1.044x, worst cell 1.013, within 3% of best 38% -> 69% (1600 cells)
    (64, False, True): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 1024))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 1024))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd96: geomean 1.062x, worst cell 1.000, within 3% of best 30% -> 51% (600 cells)
    (96, False, False): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'gt', 64))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 1024))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 1024))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd128: geomean 1.069x, worst cell 1.000, within 3% of best 20% -> 56% (600 cells)
    (128, False, False): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 4096))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 4096))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd128: geomean 1.039x, worst cell 1.021, within 3% of best 23% -> 48% (1600 cells)
    (128, False, True): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 128),)),
    ],
    # hd40: geomean 1.056x, worst cell 1.000, within 3% of best 26% -> 63% (600 cells)
    (64, True, False): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 128))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'gt', 128))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 64))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd40: geomean 1.037x, worst cell 1.025, within 3% of best 16% -> 38% (1600 cells)
    (64, True, True): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'le', 256))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 16), ('max_seqlen_k', 'gt', 256))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 16), ('max_seqlen_q', 'le', 128))),
    ],
    # hd100: geomean 1.052x, worst cell 1.000, within 3% of best 22% -> 52% (600 cells)
    (128, True, False): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'le', 64))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'gt', 64))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd100: geomean 1.032x, worst cell 1.000, within 3% of best 33% -> 57% (1600 cells)
    (128, True, True): [
        ({'num_waves': 4}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'le', 100))),
        ({'num_waves': 2}, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'gt', 100))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 16))),
        ({'num_waves': 2}, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'gt', 16))),
        ({'num_waves': 4}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd160: geomean 1.052x, worst cell 1.018, within 3% of best 37% -> 92% (600 cells)
    (160, False, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 1024))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'gt', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 16))),
    ],
    # hd160: geomean 1.078x, worst cell 1.024, within 3% of best 37% -> 93% (1600 cells)
    (160, False, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 1024))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'gt', 16))),
    ],
    # hd192: geomean 1.043x, worst cell 1.020, within 3% of best 48% -> 97% (600 cells)
    (192, False, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'gt', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 16))),
    ],
    # hd192: geomean 1.072x, worst cell 1.030, within 3% of best 42% -> 99% (1600 cells)
    (192, False, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'gt', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'le', 1))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'gt', 1))),
    ],
    # hd224: geomean 1.050x, worst cell 1.030, within 3% of best 39% -> 69% (600 cells)
    (224, False, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'gt', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'le', 16))),
    ],
    # hd224: geomean 1.080x, worst cell 1.030, within 3% of best 20% -> 68% (1600 cells)
    (224, False, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 1000))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'gt', 16))),
    ],
    # hd136: geomean 1.038x, worst cell 1.014, within 3% of best 42% -> 76% (600 cells)
    (160, True, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 16))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_k', 'le', 100))),
    ],
    # hd136: geomean 1.060x, worst cell 1.027, within 3% of best 39% -> 88% (1600 cells)
    (160, True, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 256))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 64))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'gt', 100))),
    ],
    # hd200: geomean 1.065x, worst cell 1.007, within 3% of best 38% -> 77% (600 cells)
    (224, True, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 100), ('max_seqlen_k', 'le', 128))),
    ],
    # hd200: geomean 1.159x, worst cell 1.022, within 3% of best 15% -> 82% (1600 cells)
    (224, True, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 128))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'gt', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 128))),
    ],
    # hd256: geomean 1.084x, worst cell 1.019, within 3% of best 27% -> 80% (600 cells)
    (256, False, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'gt', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 128))),
    ],
    # hd256: geomean 1.103x, worst cell 1.021, within 3% of best 23% -> 81% (1600 cells)
    (256, False, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 100))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 64))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 100))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'gt', 100))),
    ],
    # hd240: geomean 1.040x, worst cell 1.028, within 3% of best 24% -> 32% (600 cells)
    (256, True, False): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 16))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'gt', 128))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 16))),
    ],
    # hd240: geomean 1.537x, worst cell 1.020, within 3% of best 5% -> 76% (1600 cells)
    (256, True, True): [
        ({'wave_m': 16}, (('max_seqlen_q', 'le', 64),)),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 1024))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 256))),
        ({'wave_m': 16}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'le', 256))),
        ({'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'gt', 256))),
    ],
}


# Unified entry (flyc/tuning_dq.py): the shared metadata.


def entry_resolve(meta, *, overrides=None) -> BwdDqKnobs:
    return resolve_knobs(meta, knobs_of(BwdDqKnobs, overrides))


def entry_plan(meta, *, overrides=None):
    meta = plan(meta)
    return meta, resolve_knobs(meta, knobs_of(BwdDqKnobs, overrides))


def entry_build(meta, knobs: BwdDqKnobs):
    from .dq import build_fmha_bwd_dq_gfx942_module_primary
    return build_fmha_bwd_dq_gfx942_module_primary(meta, knobs)

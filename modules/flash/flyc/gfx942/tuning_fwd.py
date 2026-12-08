# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tuning policy of the gfx942 forward (`fwd.py`): which body serves a rung,
and with which knobs.

flydsl-free: the code generator calls it through `flyc/tuning_fwd.py`, and it
runs with no flydsl. The body builders take their defaults from here, so the
two cannot drift.

Also the head-dim ladder, tile checks and `plan` that the dQ and dK/dV
policies share.
"""

from dataclasses import fields, replace

from fmha_knobs import GRID_AXIS_HEAD_FASTEST, GRID_AXIS_TILE_FASTEST, knobs_of  # noqa: F401  (the kernels read the grid axes here)
from fmha_meta import FmhaInputMetadata
import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
import aotriton.template_instantiation as ati
from .knobs import FmhaKnobs

# The compiled head dims, served by three bodies with different register plans
# (fwd.py maps a body to its source):
#   narrow  <= 128: 8 waves x 32 rows, 2 waves/SIMD
#   wide    <= 256: 4 waves x 32 rows, 1 wave/SIMD
#   xwide   > 256:  8 waves x 16 rows, 16x16x16 MFMA
# AOT builds the shared ladder in aot/_flyc_common.py.
LADDER = (32, 64, 96, 128, 160, 192, 224, 256, 384, 512)


def rung_below(tile):
    """The widest rung under `tile`, or 0: a call reaching a padded `tile` build
    has max(hdim_qk, hdim_vo) above it."""
    return max((r for r in LADDER if r < tile), default=0)


def rung(hdim_qk, hdim_vo):
    """The compiled head dim serving a call, or None past the ladder."""
    h = max(hdim_qk, hdim_vo)
    return next((r for r in LADDER if r >= h), None)


def check_tile(meta: FmhaInputMetadata):
    """Raise unless `meta`'s tile is a gfx942 rung that serves its head dims."""
    tile = meta.block_dmodel
    if tile not in LADDER:
        raise ValueError(f'block_dmodel {tile} is not on the gfx942 ladder {LADDER}')
    if meta.block_dmodel_v != tile:
        raise ValueError(f'gfx942 serves block_dmodel_v == block_dmodel only, '
                         f'got {meta.block_dmodel_v} != {tile}')
    if meta.head_dim is not None and not meta.padded_head:
        if meta.head_dim != tile or meta.head_dim_v != tile:
            raise ValueError(f'head dims ({meta.head_dim}, {meta.head_dim_v}) on an unpadded {tile} build')


def plan(request: FmhaInputMetadata) -> FmhaInputMetadata:
    """JIT: `request` with the tile serving its real head dims and `padded_head`."""
    tile = rung(request.head_dim, request.head_dim_v)
    if tile is None:
        raise ValueError(f'head dims ({request.head_dim}, {request.head_dim_v}) exceed '
                         f'the gfx942 ladder {LADDER}')
    padded = request.head_dim != tile or request.head_dim_v != tile
    return replace(request, block_dmodel=tile, block_dmodel_v=tile, padded_head=padded)


def resolve_fields(knobs, defaults):
    """`knobs` with every None field taken from the `defaults` dict."""
    return replace(knobs, **{f.name: defaults[f.name] for f in fields(knobs)
                             if getattr(knobs, f.name) is None and f.name in defaults})


def derive(knobs, field, value):
    """`knobs` with `field`, derived from the resolved geometry, set to `value`;
    an explicit `field` must agree."""
    given = getattr(knobs, field)
    if given is not None and given != value:
        raise ValueError(f'{field}={given} conflicts with the build, which covers {value}')
    return replace(knobs, **{field: value})


def default_block_n(head_dim):
    """Keep 32 MFMAs per KV tile: small heads take a longer tile."""
    return 64 if head_dim <= 64 else 32


def default_grid_axis_order(causal):
    """Tile-fastest shares K/V in L2 across a head's q tiles; causal needs
    head-fastest to spread its uneven tiles, longest first (B2 H64 S32k d128: 523
    vs 495 TFLOPS non-causal; causal d128, head- vs tile-fastest: B4 H32 S8k 407
    vs 294, B1 H32 S32k 457 vs 419)."""
    return GRID_AXIS_HEAD_FASTEST if causal else GRID_AXIS_TILE_FASTEST


def body(head_dim):
    """Which body serves a compiled head dim."""
    if head_dim <= 128:
        return 'narrow'
    return 'wide' if head_dim <= 256 else 'xwide'


# Query rows per wave: the N of each body's MFMA (32x32x8; xwide 16x16x16).
_WAVE_M = {'narrow': 32, 'wide': 32, 'xwide': 16}


def block_m(body_name, num_waves, causal):
    """Query rows per grid block: what the C++ grid divides max_seqlen_q by. A
    causal wide block runs q tiles g and T-1-g, so it covers two."""
    rows = num_waves * _WAVE_M[body_name]
    return 2 * rows if body_name == 'wide' and causal else rows


def policy(head_dim, causal, body_name=None):
    """The build of one functional by `body_name` (default: the head dim's), as a
    dict of knobs. `block_m` (rows per grid block) and `GRID_AXIS_ORDER` are what
    the C++ grid_calculator reads."""
    if head_dim not in LADDER:
        raise ValueError(f'head_dim {head_dim} is not on the gfx942 ladder {LADDER}')
    name = body_name or body(head_dim)
    if name == 'wide':
        # Causal blocks pair q tiles (`block_m`): with the tile-fastest grid, K/V
        # stay in L2 and block lengths even out.
        return dict(block_m=block_m(name, 4, causal),
                    num_waves=4,
                    block_n=32,
                    waves_per_eu=1,
                    rescale_threshold=0.0,
                    GRID_AXIS_ORDER=GRID_AXIS_TILE_FASTEST)
    if name == 'xwide':
        return dict(block_m=block_m(name, 8, causal),
                    num_waves=8,
                    block_n=16,
                    waves_per_eu=2,
                    rescale_threshold=0.0,
                    GRID_AXIS_ORDER=default_grid_axis_order(causal))
    return dict(block_m=block_m(name, 8, causal),
                num_waves=8,
                block_n=default_block_n(head_dim),
                waves_per_eu=2,
                rescale_threshold=0.0,
                GRID_AXIS_ORDER=default_grid_axis_order(causal))


def resolve_knobs(meta: FmhaInputMetadata, overrides: FmhaKnobs | None = None) -> FmhaKnobs:
    """The complete configuration for `meta`'s tile; `overrides`' fields win.
    `block_m` follows from the resolved body and waves; an explicit one must agree."""
    check_tile(meta)
    k = overrides or FmhaKnobs()
    name = k.body or body(meta.block_dmodel)
    defaults = dict(policy(meta.block_dmodel, meta.causal, name), body=name, block_m=None, hdim_qk_floor=0)
    k = resolve_fields(k, defaults)
    if not 0 <= k.hdim_qk_floor < meta.block_dmodel or (k.hdim_qk_floor and not meta.padded_head):
        raise ValueError(f'hdim_qk_floor {k.hdim_qk_floor} needs a padded build and must be in '
                         f'[0, {meta.block_dmodel})')
    if meta.head_dim is not None and k.hdim_qk_floor and meta.head_dim <= k.hdim_qk_floor:
        raise ValueError(f'head_dim {meta.head_dim} is at or below hdim_qk_floor {k.hdim_qk_floor}')
    return derive(k, 'block_m', block_m(name, k.num_waves, meta.causal)).with_flyc_fields()


# Per-call rules (`ati.derives` yielded, `ir/runtime_rules.py`).
#
# BLOCK_DMODEL 384 (2026-12-04 sweep, MI325X: head dims 384 and 320, both dtypes,
# every mask and feature, Sq x Sk over 1..65536, candidates waves_per_eu {1, 2} x
# grid order; one full run, then two racing runs). Unpadded, without mask or bias,
# Sq 256..1024 takes the head-fastest grid: per functional +3.1..4.9% geomean in
# all three runs, worst cell -1.7%. Elsewhere it is within noise, or 2% behind at
# Sq, Sk >= 14352; padded (320) it gains 1.7..3.2%, under the 3% bar.
#
# The padded-head floor and the per-sequence-length builds (`_SHORT_SEQ`) are
# described where they are yielded.
def variants(meta: FmhaInputMetadata):
    """The per-call rules of `meta`'s functional (`ati.derives`; see flyc/tuning_fwd.py).

    Padded builds skip the Q/K padding mask below the rung beneath: a call
    reaching this build has max(hdim_qk, hdim_vo) above it, and hdim_qk too
    unless the V head is the wider one. hd104 on the 128 rung, B4 H32 S8k:
    213 -> 383 TFLOPS (bitwise identical)."""
    if meta.padded_head:
        floor = rung_below(meta.block_dmodel)
        if floor:
            yield ati.derives('hdim_qk_floor', to=floor, when=ati.gt('hdim_qk', floor))
    if meta.block_dmodel == 384 and not meta.padded_head and not meta.causal and not meta.bias:
        yield ati.derives('GRID_AXIS_ORDER',
                          to=GRID_AXIS_HEAD_FASTEST,
                          when=(ati.ge('max_seqlen_q', 256), ati.le('max_seqlen_q', 1024)))
    yield from _seqlen_rules(meta)


def _seqlen_rules(meta: FmhaInputMetadata):
    """`_SHORT_SEQ`'s builds for the calls in their boxes; the others keep the policy's."""
    for entry in _SHORT_SEQ.get((meta.block_dmodel, meta.padded_head, meta.causal), ()):
        *head, preds = entry
        pins = head[0] if len(head) == 1 else dict(zip(('body', 'num_waves', 'block_n'), head))
        when = tuple(getattr(ati, op)(name, value) for name, op, value in preds)
        when = when[0] if len(when) == 1 else when
        for knob, value in pins.items():
            yield ati.derives(knob, to=value, when=when)


# Per-sequence-length builds per (tile, padded, causal): (body, num_waves,
# block_n, box), or (pins, box) where more knobs move; the box is an AND of
# `max_seqlen_q`/`max_seqlen_k` bounds. Fewer waves mean fewer query rows per
# block (`block_m`), which short Q needs.
#
# Fitted on the coverage sweep (flyc/devtools/coverage_sweep.py --arch gfx942,
# 2026-12-03; Sq x Sk over 1..8192, bf16 and fp16, features none/dropout/bias,
# causal = causal_br/causal_tl and both windows; every candidate checked first):
# per scope, Sq split into up to four bands, each split once by Sk, the best
# build per box (~/fa942/tune/gen_rules.py). Kept where the scope gains >= 3% in
# geomean over its cells and no cell is > 3% slower than the policy's build;
# comments give the geomean, the worst cell and the cells within 3% of the
# fastest candidate (policy -> rules), at the head dim swept (padded: hd40 on 64,
# 100 on 128, 240 on 256). The wide/xwide rungs build no other wave count:
# there the grid order and (xwide) waves per EU were swept (2026-12-07; padded
# at hd136 on 160, 200 on 224, 240 on 256). Only causal 160 and 192 cleared the
# bar; at 224, 256, 512, padded 160, 224 and 256 and non-causal 160 and 192 the
# policy's builds are within 3% of the fastest on 75-99% of cells. 384 was not in these sweeps and
# keeps #285's grid-order rule above.
_SHORT_SEQ = {
    # hd32: geomean 1.853x, worst cell 1.024, within 3% of best 15% -> 87% (600 cells)
    (32, False, False): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 128),)),
        ('narrow', 2, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 256))),
        ('narrow', 2, 32, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 128))),
        ('narrow', 2, 32, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'le', 256))),
    ],
    # hd32: geomean 2.122x, worst cell 1.027, within 3% of best 4% -> 92% (1600 cells)
    (32, False, True): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 128),)),
        ('narrow', 2, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 1024))),
        ('narrow', 2, 32, (('max_seqlen_q', 'gt', 4096), ('max_seqlen_k', 'le', 1000))),
    ],
    # hd64: geomean 1.634x, worst cell 1.029, within 3% of best 18% -> 80% (600 cells)
    (64, False, False): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ('narrow', 8, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 1024))),
        ('narrow', 8, 32, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 256))),
    ],
    # hd64: geomean 1.600x, worst cell 1.027, within 3% of best 10% -> 72% (1600 cells)
    (64, False, True): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 16))),
        ('narrow', 8, 32, (('max_seqlen_q', 'gt', 256), ('max_seqlen_k', 'le', 256))),
    ],
    # hd96: geomean 1.356x, worst cell 1.000, within 3% of best 35% -> 85% (600 cells)
    (96, False, False): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
    ],
    # hd96: geomean 1.402x, worst cell 1.023, within 3% of best 18% -> 76% (1600 cells)
    (96, False, True): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_k', 'le', 64))),
    ],
    # hd128: geomean 1.406x, worst cell 1.000, within 3% of best 38% -> 85% (600 cells)
    (128, False, False): [
        ('wide', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 256))),
        ('wide', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'gt', 256))),
    ],
    # hd128: geomean 1.230x, worst cell 1.000, within 3% of best 41% -> 85% (1600 cells)
    (128, False, True): [
        ('wide', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('wide', 2, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 1000))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'gt', 1000))),
    ],
    # hd256: geomean 1.103x, worst cell 1.027, within 3% of best 32% -> 80% (600 cells)
    (256, False, False): [
        ('xwide', 8, 16, (('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 128))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 16))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 128))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 1024),)),
    ],
    # hd256: geomean 1.497x, worst cell 1.029, within 3% of best 2% -> 96% (1600 cells)
    (256, False, True): [
        ('xwide', 8, 16, (('max_seqlen_q', 'le', 1), ('max_seqlen_k', 'le', 4096))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 1), ('max_seqlen_q', 'le', 100))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 1024))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 256),)),
    ],
    # hd40: geomean 1.619x, worst cell 1.000, within 3% of best 24% -> 81% (600 cells)
    (64, True, False): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_k', 'le', 16))),
    ],
    # hd40: geomean 1.585x, worst cell 1.000, within 3% of best 13% -> 70% (1600 cells)
    (64, True, True): [
        ('narrow', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 128))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 128), ('max_seqlen_k', 'le', 16))),
    ],
    # hd100: geomean 1.563x, worst cell 1.000, within 3% of best 29% -> 74% (600 cells)
    (128, True, False): [
        ('wide', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('wide', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100))),
        ('wide', 2, 32, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 1000))),
        ('wide', 4, 32, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'gt', 1000))),
    ],
    # hd100: geomean 1.381x, worst cell 1.000, within 3% of best 25% -> 73% (1600 cells)
    (128, True, True): [
        ('wide', 2, 32, (('max_seqlen_q', 'le', 64),)),
        ('wide', 2, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'le', 1024))),
        ('narrow', 4, 32, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 100), ('max_seqlen_k', 'gt', 1024))),
        ('wide', 2, 32, (('max_seqlen_q', 'gt', 100), ('max_seqlen_q', 'le', 128))),
    ],
    # hd240: geomean 1.074x, worst cell 1.023, within 3% of best 51% -> 84% (600 cells)
    (256, True, False): [
        ('xwide', 8, 16, (('max_seqlen_q', 'le', 64), ('max_seqlen_k', 'le', 128))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 64), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 16))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 128))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 1000), ('max_seqlen_k', 'le', 100))),
    ],
    # hd240: geomean 1.380x, worst cell 1.022, within 3% of best 7% -> 80% (1600 cells)
    (256, True, True): [
        ('xwide', 8, 16, (('max_seqlen_q', 'le', 128), ('max_seqlen_k', 'le', 1024))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 128), ('max_seqlen_q', 'le', 256), ('max_seqlen_k', 'le', 16))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1024), ('max_seqlen_k', 'le', 4096))),
        ('xwide', 8, 16, (('max_seqlen_q', 'gt', 1024), ('max_seqlen_k', 'gt', 64))),
    ],
    # hd160: geomean 1.044x, worst cell 1.020, within 3% of best 76% -> 99% (1600 cells)
    (160, False, True): [
        ({'body': 'wide', 'num_waves': 4, 'block_n': 32, 'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 4096), ('max_seqlen_k', 'le', 4096))),
        ({'body': 'wide', 'num_waves': 4, 'block_n': 32, 'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 4096),)),
    ],
    # hd192: geomean 1.044x, worst cell 1.026, within 3% of best 76% -> 99% (1600 cells)
    (192, False, True): [
        ({'body': 'wide', 'num_waves': 4, 'block_n': 32, 'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 256), ('max_seqlen_q', 'le', 1000), ('max_seqlen_k', 'le', 1024))),
        ({'body': 'wide', 'num_waves': 4, 'block_n': 32, 'GRID_AXIS_ORDER': 0}, (('max_seqlen_q', 'gt', 1000),)),
    ],
}



# Unified entry (flyc/tuning_fwd.py): the shared metadata.


def entry_resolve(meta, *, overrides=None) -> FmhaKnobs:
    return resolve_knobs(meta, knobs_of(FmhaKnobs, overrides))


def entry_plan(meta, *, overrides=None):
    meta = plan(meta)
    return meta, resolve_knobs(meta, knobs_of(FmhaKnobs, overrides))


def entry_build(meta, knobs: FmhaKnobs):
    from .fwd import build_fmha_fwd_gfx942_module_primary
    return build_fmha_fwd_gfx942_module_primary(meta, knobs)

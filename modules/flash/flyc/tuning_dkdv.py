# SPDX-License-Identifier: Apache-2.0

"""Unified entry for every arch's flyc attention dK/dV kernel.

Same contract as `tuning_fwd`.
"""

from tuning_fwd import aot_builds_in, arch_module, plan_in, require_tile, variants_in

_ARCH_MODULES = {
    'gfx942': 'gfx942.tuning_dkdv',
    'gfx950': 'gfx950.tuning_dkdv',
    'gfx1201': 'gfx1201.tuning_dkdv',
}


def resolve_knobs(arch, meta, *, overrides=None):
    """The arch's knobs for `meta`; `overrides` (dict or knobs) passes through."""
    require_tile(meta)
    return arch_module(_ARCH_MODULES, arch).entry_resolve(meta, overrides=overrides)


def variants(arch, meta):
    """The per-call rules of `meta`'s functional (none for an arch without them)."""
    return variants_in(_ARCH_MODULES, arch, meta)


def aot_builds(arch, meta):
    """AOT: what a description's builder returns for `meta` (`tuning_fwd.aot_builds`)."""
    return aot_builds_in(_ARCH_MODULES, arch, meta)


def plan(arch,
         meta,
         *,
         overrides=None,
         max_seqlen_q=None,
         max_seqlen_k=None,
         window_left=None,
         window_right=None,
         gqa_group=None):
    """JIT: `(meta, knobs)`, with `meta`'s real head dims rounded up the ladder
    and the per-call rules matching these runtime values applied (`tuning_fwd.plan`).

    Sets the tiles and `padded_head` that AOT takes from the functional.
    """
    return plan_in(_ARCH_MODULES,
                   arch,
                   meta,
                   overrides=overrides,
                   max_seqlen_q=max_seqlen_q,
                   max_seqlen_k=max_seqlen_k,
                   window_left=window_left,
                   window_right=window_right,
                   gqa_group=gqa_group)


def arches():
    """The arches this kernel has a row for."""
    return tuple(_ARCH_MODULES)


def builder(arch, meta, knobs):
    """Construct the FlyDSL module; imports flydsl."""
    require_tile(meta)
    return arch_module(_ARCH_MODULES, arch).entry_build(meta, knobs)

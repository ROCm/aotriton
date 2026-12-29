# SPDX-License-Identifier: Apache-2.0

"""Unified entry for every arch's flyc attention forward.

Every caller describes the problem with `fmha_meta.FmhaInputMetadata`, and
each arch's tuning module takes it as is and owns its pins. Its schedule has
two layers: per functional, `resolve` (inside `entry_resolve`/`entry_plan`);
per call, the `ati.derives` rules its optional `variants(meta)` yields
(`ir/runtime_rules.py`). Both paths read both layers:

- AOT: `aot_builds` (the functional fixes the tiles), one build per distinct
  override set of the rules;
- JIT: `plan` derives the tiles from the real head dims and applies the rules
  that match the call's runtime values;
- both: `builder` constructs the module. It imports flydsl, so the code
  generator never calls it.

Everything here but `builder` is flydsl-free.
"""

import importlib
from dataclasses import asdict, fields

import ati_bootstrap  # noqa: F401  (aotriton from this checkout)
from aotriton.template_instantiation.ir import runtime_rules
from fmha_meta import CAUSAL_WINDOW_BOUNDS, RUNTIME_VALUES

_ARCH_MODULES = {
    'gfx942': 'gfx942.tuning_fwd',
    'gfx950': 'gfx950.tuning_fwd',
    'gfx1201': 'gfx1201.tuning_fwd',
}


def arch_module(table, arch):
    """The tuning module `table` names for `arch`."""
    if arch not in table:
        raise ValueError(f'no flyc kernel for arch {arch!r}; known: {sorted(table)}')
    return importlib.import_module(table[arch])


def require_tile(meta):
    """`resolve_knobs` and `builder` take a tile: AOT's, or the one `plan` chose."""
    if meta.block_dmodel is None or meta.padded_head is None:
        raise ValueError("meta has no tile: AOT sets block_dmodel and padded_head, JIT gets them from plan()")


def require_head_dim(meta):
    """`plan` derives the tile from the caller's real head dim."""
    if meta.head_dim is None:
        raise ValueError("plan derives the tile from the caller's head_dim: set it")


def variants_in(table, arch, meta):
    """The per-call rules of `meta`'s functional in `table`'s arch module (none
    for an arch without them)."""
    rules = getattr(arch_module(table, arch), 'variants', None)
    return list(rules(meta)) if rules else []


def variants(arch, meta):
    """The per-call rules of `meta`'s functional (none for an arch without them)."""
    return variants_in(_ARCH_MODULES, arch, meta)


def resolve_knobs(arch, meta, *, overrides=None):
    """The arch's per-functional knobs for `meta`, without the per-call rules.

    For sweeps and tools pinning a build; AOT goes through `aot_builds`.
    """
    require_tile(meta)
    return arch_module(_ARCH_MODULES, arch).entry_resolve(meta, overrides=overrides)


def aot_builds(arch, meta):
    """AOT: what a description's builder function returns for `meta`.

    `(build, knobs)` when one build serves every call, as before the rules
    existed; otherwise a generator of `(boxes, build, knobs)`, one per distinct
    override set, `boxes` being the calls it serves (`runtime_rules.builds`).
    `knobs` is the `asdict` the code generator records beside the hsaco;
    `build` is deferred because it imports flydsl.
    """
    return aot_builds_in(_ARCH_MODULES, arch, meta)


def aot_builds_in(table, arch, meta):
    """`aot_builds` for the kernel whose arch modules `table` names."""
    require_tile(meta)
    entry = arch_module(table, arch)

    def one(overrides):
        knobs = entry.entry_resolve(meta, overrides=overrides or None)

        def build(knobs=knobs):
            return entry.entry_build(meta, knobs)
        return build, asdict(knobs)

    # `verify`, not just `builds`: the code generator's selector relies on the
    # boxes partitioning every call, and on each build being what JIT applies.
    found = runtime_rules.verify(variants_in(table, arch, meta), RUNTIME_VALUES)
    if len(found) == 1 and found[0][0] == [{}]:
        return one(found[0][1])
    return ((boxes, *one(overrides)) for boxes, overrides in found)


def plan(arch,
         meta,
         *,
         overrides=None,
         max_seqlen_q=None,
         max_seqlen_k=None,
         window_left=None,
         window_right=None,
         gqa_group=None):
    """JIT: `(meta, knobs)` for calls with these runtime values.

    Rounds `meta`'s real head dims up the ladder (setting the tiles and
    `padded_head` AOT takes from the functional), then applies the rules
    matching the call: `hdim_qk` is `meta.head_dim`, the sequence lengths are
    the call's maxima, `window_left` / `window_right` the window bounds the
    kernel receives (filled for causal types 0-2, whose bounds the type
    fixes: `fmha_meta.CAUSAL_WINDOW_BOUNDS`), `gqa_group` the GQA ratio
    (default: `meta.num_heads // meta.num_kv_heads`). `overrides` (dict or knobs) wins
    over the rules, so a rule whose targets it pins is moot; any other rule
    reading a value not passed raises.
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


def contains_value(found_box, name, value):
    """Whether a rule's box admits `value` for runtime value `name` (any, if it
    does not read it)."""
    lo, hi = found_box.get(name, (value, value))
    return lo <= value <= hi


def plan_in(table,
            arch,
            meta,
            *,
            overrides=None,
            max_seqlen_q=None,
            max_seqlen_k=None,
            window_left=None,
            window_right=None,
            gqa_group=None):
    """`plan` for the kernel whose arch modules `table` names."""
    require_head_dim(meta)
    entry = arch_module(table, arch)
    if isinstance(overrides, dict) or overrides is None:
        given = dict(overrides or {})
    else:
        given = {f.name: getattr(overrides, f.name) for f in fields(overrides)}
    # `None` is "the policy decides", in a dict as in a knobs object: it pins
    # nothing, so it must not silence the rules on its knob either.
    user = {k: v for k, v in given.items() if v is not None}
    meta, _ = entry.entry_plan(meta, overrides=user or None)
    rules = [r for r in variants_in(table, arch, meta) if not runtime_rules.overrides(r).keys() <= user.keys()]
    # A knob some rules set may hold only on the geometry they were measured
    # with (the arch module's `RULE_GEOMETRY`: knob -> the knobs it needs left
    # to the policy): a caller who pins any of those gets no rule on it.
    geometry = getattr(entry, 'RULE_GEOMETRY', {})
    rules = [r for r in rules
             if not any(user.keys() & geometry.get(k, frozenset()) for k in runtime_rules.overrides(r))]
    values = {
        'hdim_qk': meta.head_dim,
        'max_seqlen_q': max_seqlen_q,
        'max_seqlen_k': max_seqlen_k,
        'window_left': window_left,
        'window_right': window_right,
        # The GQA ratio, from the metadata's head counts unless the call gives it.
        'gqa_group': meta.num_heads // meta.num_kv_heads if gqa_group is None else gqa_group,
    }
    # A rule for another GQA ratio holds for no call with this one: dropped, it
    # asks for no other value (an MHA call needs no sequence length for the
    # packing rules).
    rules = [r for r in rules
             if contains_value(runtime_rules.box(r, RUNTIME_VALUES), 'gqa_group', values['gqa_group'])]
    # A call of causal type 0-2 hands the kernel bounds its type fixes.
    if meta.causal_type in CAUSAL_WINDOW_BOUNDS:
        for name, bound in zip(('window_left', 'window_right'), CAUSAL_WINDOW_BOUNDS[meta.causal_type]):
            if values[name] is None:
                values[name] = bound
    pins = runtime_rules.overrides_at(rules, values, RUNTIME_VALUES) | user
    return entry.entry_plan(meta, overrides=pins or None)


def arches():
    """The arches this kernel has a row for."""
    return tuple(_ARCH_MODULES)


def builder(arch, meta, knobs):
    """Construct the FlyDSL module; imports flydsl."""
    require_tile(meta)
    return arch_module(_ARCH_MODULES, arch).entry_build(meta, knobs)

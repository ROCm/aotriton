# Writing a new FlyDSL kernel and making it tunable

> The text uses the flash attention kernels (`modules/flash/`) as concrete
> examples. Replace their names (`fmha_meta`, `hdim_qk`, `max_seqlen_*`,
> `BLOCK_DMODEL`, the dK/dV builds, ...) with the corresponding terms of
> your kernel family.

For a person adding a flyc kernel, or a new architecture of one, who wants it
to ship with a schedule that is fast across its problem sizes (flash: head
dims and sequence lengths) instead of one fixed configuration. [`docs/FlyDSL.md`](../FlyDSL.md) covers getting the
kernel vendored, described and built at all. This document starts where that
one ends: the kernel builds; now give it a policy.

The worked example throughout is the gfx950 attention forward,
`modules/flash/flyc/gfx950/tuning_fwd.py`.

## 1. Separate the kernel from its policy

A kernel file (`modules/<family>/flyc/<arch>/<kernel>.py`) takes one resolved
knobs object and builds one module. It makes no decisions. The decisions live
in its **tuning module**, `<arch>/tuning_<kernel>.py`, and nowhere else.

That split matters for three reasons:

- AOT, JIT and every sweep tool call the same resolution, so they build the
  same kernel for the same problem.
- The code generator must never import FlyDSL. Knob classes are plain
  dataclasses in `<arch>/knobs.py`, importable without it.
- A tuning change is then a diff to one table, reviewable on its own.

## 2. Define the knobs

Each kernel gets a frozen dataclass of knob fields in `<arch>/knobs.py`,
deriving from the family's knobs base (flash: `FlycKnobs` in `fmha_knobs.py`,
with `FlycQKnobs`/`FlycKVKnobs` for kernels tiled over Q or K/V). A new family
copies that base: it supplies `flyc_source`/`flyc_kernel_name`, `merge` and
`with_flyc_fields`, which every flyc kernel needs. Rules for fields:

- **`None` means "the policy decides".** A caller pins a field by setting it;
  `merge` lets set fields win. A field left `None` after `resolve` means "not
  applicable to this build". It is recorded as `None`, and `Pon` reads it back
  as a missing key.
- **Every value must render as PON.** Knobs travel in the image name and are
  read back at runtime by `Pon`, so a value is an int, a bool, `None`, or a
  string `repr()` can write with no quote, backslash or space inside
  (`render_pon` refuses anything else).
- **Set `FLYC_SOURCE` and `FLYC_KERNEL_NAME`** on the class. `with_flyc_fields`
  copies them into the knobs, and that is how the build finds the kernel.
- **Add a field for anything you will want to vary on its own,** even if it
  is derived today. `tight_registers` and `sched_strategy` on the dK/dV knobs
  exist because a sweep needed to move them independently.

The tuning module subclasses the fields with the policy: a `resolve(meta)`
chain of small, idempotent steps:

```python
return (_FALLBACK.merge(self)
        ._checked_scope(meta)
        ._with_geometry(meta)
        ._with_register_pressure(meta)
        ._checked_against_traits(meta))
```

Each step fills only fields still `None`, so a pinned field always survives.
The last step builds the kernel's traits and fails with a message naming the
knob to move. A bad combination is rejected at resolve time, not at a kernel
address.

## 3. Write the per-functional policy

Most of a policy is tables keyed on what the functional fixes (flash: the
tile rung, causal, bias, dropout, dtype). See `_GEOMETRY` and `_FEATURE_OVERRIDES` in
`gfx950/tuning_dkdv.py`. Keep each table's key as coarse as the measurements
allow, and give every entry a comment saying what was measured. A table entry
nobody can trace to a number will never be removed.

When an effect really is per build (a register spill is the outcome of one
build's register allocation, not of its rung), key it on the whole build. The
dK/dV `_BUILD_OVERRIDES` table is the example.

## 4. Add per-call rules when one build cannot serve every call

A functional serves every value of the arguments it does not fix, and the best
build for a small problem is rarely the best for a large one (flash: seqlen 16
against 8192). Instead of compromising, the tuning module can
**yield rules** from `variants(meta)`:

```python
# (num_waves, block_m, block_n, head_dim_granule)
_BLOCK_M_64 = (4, 64, 64, 64)

def _geometry(geometry, *, when):
    """One rule per geometry knob, all under the same `when`: the four are
    pinned together or not at all."""
    for knob, value in zip(('num_waves', 'block_m', 'block_n', 'head_dim_granule'), geometry):
        yield ati.derives(knob, to=value, when=when)

def variants(meta):
    yield ati.derives('hdim_qk_floor', to=0)
    # Short Q over short K: the BLOCK_M 64 geometry, four rules sharing one box.
    yield from _geometry(_BLOCK_M_64, when=(ati.le('max_seqlen_q', 64), ati.le('max_seqlen_k', 128)))
```

A helper like `_geometry` is only a convenience for knobs that must move
together. What the generator sees is still plain `ati.derives` rules, here
five of them.

- A rule pins literal knob values (`to=`) where its `when` holds; a string
  `to=` is the string (in a compile-time `ati.derives` it would name another
  choice variable, but a call has none), so one functional can switch between
  kernel bodies per call, e.g. gfx942's forward bodies. `when` is
  one predicate, or a tuple of them (AND), over runtime values, compared with
  integers: `ati.eq/lt/le/gt/ge`.
- **Runtime values are the kernel's own `i32` arguments**, declared with their
  domains in the family's `RUNTIME_VALUES` (flash: `fmha_meta.py`). A rule cannot read anything the
  kernel does not receive, which is what lets the C++ selector evaluate it.
- Rules on the same knob must not overlap. Where none of a knob's rules
  holds, the knob keeps its per-functional value, so every call has a build.

Each distinct set of overrides becomes one build. AOT compiles all of them,
and the generated C++ picks one per call with an if-chain over their boxes.
JIT applies the same rules to the call's values. One policy, two consumers, no
drift.

Use rules sparingly. Every distinct override set is another image in the
package and another compile in the build.

## 5. Wire the unified entry and the description

`modules/<family>/flyc/tuning_<kernel>.py` is the arch-neutral entry: a table
from arch to tuning module, and four functions everyone calls:

| function | who calls it |
|---|---|
| `aot_builds(arch, meta)` | the ATI description's builder; returns `(build, knobs)` or a generator of `(boxes, build, knobs)` |
| `plan(arch, meta, <runtime values>)` | JIT callers and tests (flash: `max_seqlen_q=`, `max_seqlen_k=`, `window_left=`, `window_right=`, `gqa_group=`; `fmha_utils.plan_runtime` derives them from a call) |
| `resolve_knobs(arch, meta, overrides=...)` | sweeps and tools pinning a build |
| `builder(arch, meta, knobs)` | the deferred build; the only one that imports FlyDSL |

Each arch module provides `entry_resolve`, `entry_plan` and `entry_build`,
plus `variants` if it has per-call rules. `aot_builds` runs
`runtime_rules.verify`, so a rule set that fails to partition the calls fails
the code generator, not a user's launch.

## 6. Measure before you write a rule

Every number in a policy table should come from a sweep. The flash family's is
`modules/flash/flyc/devtools/coverage_sweep.py`, shared by every arch (each
arch lists its own candidate builds in `<arch>/devtools/coverage_arch.py`); a
new family writes its own on the same pattern. It enumerates groups (flash: kernel, head dim, dtype,
mask, feature) and a grid of runtime values (flash: seqlen_q x seqlen_k). For each group it
compiles every candidate build, checks each against a reference, and times
each.

- **Candidates** are the policy's own builds plus whatever you add:
  `--fwd_cross_exact` for the forward, `--dkdv_variants` for dK/dV knob
  overrides. Every candidate is correctness-checked before it is timed.
- **Do a full run before racing.** `--contenders` limits a racing run to the
  candidates close to each cell's best. That is cheap and good for confirming
  a pick, but its data is biased toward near-ties, so never fit a rule to it
  alone.
- **The acceptance bar used so far:** keep a change only if it is at least 3%
  faster in geomean over the group's cells and no cell is more than 3%
  slower. Write the geomean and the worst cell next to the table entry.
- **Sweep every group, then record the ones that got no rule.** The gfx950
  forward sweep covered every `BLOCK_DMODEL` rung. Only 64/128/192/256 cleared
  the bar; at the others the one build was already within 3% of the best on
  96-99.5% of cells. The comment above `_SEQLEN_OPTIMA` gives the per-rung
  numbers, so a missing table entry reads as "measured, not needed" rather
  than "never measured".
- **Compare like with like.** Within one process, interleave the arms and
  alternate their order: a fixed slot in a round carries its own bias.
- **Accuracy first.** The default configuration never trades precision for
  speed.

The policy then gets checked from the user's side. Build the library, run
`.ci/run-test.sh <pass> <level> flyc`, and measure against the last release
with perfmon ([How To Generate Performance Database](../How%20To%20Generate%20Performance%20Database.md)).
Perfmon times the operator unforced (what users get) and forced to each
backend. A kernel can be much faster forced and not at all faster unforced,
when the operator's backend choice does not pick it for those shapes.

## 7. Pitfalls that cost days

- **The disk cache does not see kernel edits.** FlyDSL's cache key does not
  hash `modules/<family>/flyc/*.py`. Set `FLYDSL_EXTRA_SOURCE_DIRS` to that
  directory, or give each experiment arm its own `HOME`, or an edit silently
  reruns the old binary.
- **Editing a kernel rebuilds nothing in an AOT build tree.** The hsaco rules
  do not depend on the `.py` sources, and the shim and manifests are written
  at configure time. Delete the flyc hsacos, aks2 and zips (both the build and
  the install copies), or reconfigure, then `ninja install`.
- **A spill is not a slowdown until timed.** Two builds with the same scratch
  size can differ by 1.6× in time or by nothing. Scratch counts choose
  candidates; timings choose winners.
- **Builds are not bit-reproducible.** About 2 in 216 images differ across
  rebuilds at unchanged settings. A few differing binaries prove nothing on
  their own.

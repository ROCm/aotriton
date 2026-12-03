# Improving the flyc tuning compiler and code generator

> The text uses the flash attention kernels (`modules/flash/`) as concrete
> examples. Replace their names (`fmha_meta`, `hdim_qk`, `max_seqlen_*`,
> `BLOCK_DMODEL`, the dK/dV builds, ...) with the corresponding terms of
> your kernel family.

For a person changing how a flyc policy becomes C++: the per-call rule
algebra, the build naming, the generated selector, the knob storage, or the
runtime that reads them. Read the index's [design summary](README.md#the-design-in-one-page) first.

## 1. The path from a policy to a launch

```
description builder ── aot_builds(arch, meta) ─────────────────────────────┐
                                                                            v
ir/flyc/builds.py        flyc_builds(result) -> [(boxes, build, knobs)], one or many
ir/flyc/ksignature.py    KernelSignature(functional, psels=knobs, boxes=boxes)
codegen/flytune.py       per functional: register knobs, emit meta rows + selector
codegen/flyc.py          per kernel, after every functional: compress knobs, name images,
                         emit pon_indirect_table + packed string into flyc.<k>.cc
codegen/root.py          Fly.compile row per build; aks2 manifests keyed by image name
flyc_compile.py          ninja: re-run aot_builds, pick the build by --build_knobs, compile
runtime                  entry selects index -> FlycKernel builds the aks2 name -> Pon reads knobs
```

### Per-call rules (`ir/runtime_rules.py`)

A rule is an ATI `Override` (`ati.derives`) whose predicates are comparisons
of runtime values with integers. Each rule is turned into a **box**, one
inclusive interval per runtime value it reads, clipped to the value's
`int32` domain:

- `check`: rules on the same target must be disjoint.
- `overrides_at(rules, values)`: what JIT applies to one call.
- `builds(rules)`: AOT. Take the common refinement of every rule's box along
  each runtime value, compute the overrides per cell, and merge the cells that
  share an override set. The result is a list of `(boxes, overrides)` whose
  boxes partition the whole domain.
- `verify`: `builds` plus the checks the generator relies on (a partition,
  and agreement with `overrides_at` at every cell).

Predicates are `ati.eq/lt/le/gt/ge` only. That restriction is what makes a
rule a box, and a box is what C++ can test with two comparisons per value.

### Naming a build (`ir/flyc/builds.py`)

When a functional has more than one build, its `Fly.compile` rows must say
which one each row compiles. `build_knobs` keeps only the knobs that differ
among the functional's builds, and the 7th `Fly.compile` field carries them as
space-separated PON (`render_build_knobs`). The driver re-runs the
description, which is deterministic, and picks the build with
`flyc_build_for`.

### The selector (`codegen/flytune.py`)

Each `flytune.<k>/<functional>.cc` gets one `FlycKernelCompactMeta` row per
build and a selector:

```cpp
const int64_t hdim_qk = context.params->Hdim_qk;
const int64_t max_seqlen_k = context.params->Max_seqlen_k;
const int64_t max_seqlen_q = context.params->Max_seqlen_q;
int kernel_index;
if (hdim_qk <= 224 && max_seqlen_k <= 128 && max_seqlen_q <= 32)
    kernel_index = 0;
else if ((hdim_qk <= 224 && max_seqlen_q > 32) || (hdim_qk <= 224 && max_seqlen_k > 128 && max_seqlen_q <= 32))
    kernel_index = 1;
else if (hdim_qk > 224 && max_seqlen_k <= 128 && max_seqlen_q <= 32)
    kernel_index = 2;
else  // (hdim_qk > 224 && max_seqlen_q > 32) || (hdim_qk > 224 && max_seqlen_k > 128 && max_seqlen_q <= 32)
    kernel_index = 3;
```

(A real flash entry: a head-dim floor split times a short-sequence split, four
builds.) The boxes partition every call, so the last build is the `else` and
there is no "no kernel" path. Each bound is spelled with whichever constant has
more trailing zero bits (`<= 64` rather than `< 65`, `> 96` rather than
`>= 97`, `< 1024` rather than `<= 1023`), because people read these files.

#### Why this form: rule conditions in, OR of ANDs out

Each build's branch condition is an OR of ANDs (`Σ_OR Π_AND`, disjunctive
normal form), and every comparison in it traces back to one `ati.derives`: its
`when`, or the negation of its `when`. In the example above, `hdim_qk <= 224`
is the head-dim floor rule's `when`. `max_seqlen_q > 32` and `max_seqlen_k >
128 && max_seqlen_q <= 32` are the two disjoint pieces of the negated
short-sequence rule, "NOT (`max_seqlen_q <= 32` AND `max_seqlen_k <= 128`)".
`builds` produces these conditions by cutting every runtime value at every
bound any rule mentions. Each cell of that grid is a conjunction, cells with
the same override set are merged, and the branch for a build is the
disjunction of its cells.

That is the reason to trust the design's expressiveness:

- Any Boolean combination of the rules' conditions, with AND, OR and NOT,
  can be written in this form. A policy is therefore never limited by what
  the selector can say. It is limited only by its atoms, which are interval
  comparisons on one runtime value each.
- A policy author never writes the OR of ANDs. They write independent rules,
  one knob and one `when` each. The generator does the Boolean algebra, and
  `verify` proves that the result partitions every call and agrees with JIT.
- Richer `when` grammars (an OR inside one rule, or the CNF "3-SAT" rules
  under [Common extensions](#3-common-extensions)) leave the selector
  unchanged. They change which cells a rule holds on, not the shape of the
  output.

A runtime value's C++ expression comes from the kernel's own argument wiring
(`kdesc.runtime_value_cxx`): a params field or a context helper's cached
result. In `AOTRITON_BUILD_FOR_TUNING` builds, a tuner's Manual
`hsaco_index` overrides the selector, and the caller owns that choice.

### Storing knobs (`utils/registry.py`, `codegen/flyc.py`)

A kernel's knob sets are mostly identical across its builds on an arch.
`DedupPonRegistry` stores them compressed:

1. `register(arch, knobs)` returns an index into the kernel's
   `pon_indirect_table`; equal knob sets of an arch share one. An arch's first
   registration reserves the index of its **arch-common** part, so an entry
   can name it before the split exists.
2. `finalize()`, run by `FlycShimGenerator.after_sub_generators` once every
   functional is generated, splits each arch's knob sets. The pairs all of
   them share are the arch-common part; the rest is **hsaco-specific**.
3. `psel_section(index)` is the image's `#P` section:
   `<arch-common>;<hsaco-specific>`, keys sorted in each part, an empty part
   left out together with its `;`.

`KernelSignature.psel_section` is assigned from step 3 and raises if read
earlier. That ordering is why image names are only known late, and why
`root.py` writes `Fly.compile` and the manifests after all generation.

### The runtime (`include/aotriton/_internal/flyc_kernel.h`, `pon.h`)

`FlycKernelCluster` receives the meta rows, the arch-common index, the table
and the packed string. Each `FlycKernel` keeps two views:

- `invoke` builds the aks2 stem as
  `;;#F;<func>;;#P;<arch-common>;<hsaco-specific>;;#CO;;;arch=<arch>`, the
  exact spelling `psel_section` produces, because the archive lookup is an
  exact string match.
- `perf()` returns `Pon::cat(arch_common, hsaco_specific)`: a view of both
  pieces that never allocates, read by the shim's `grid_calculator()`.

## 2. Invariants a change must keep

- **The generator never calls `build`.** It reads `knobs` and discards the
  deferred callable. Calling it puts every kernel compile inside configure.
- **The boxes partition every call**, or the selector's `else` serves calls
  no rule was written for. `verify` enforces it at generation.
- **One spelling of `#P`.** `DedupPonRegistry.psel_section` writes it and
  `construct_flyc_stem_name` rebuilds it. Change one and you must change the
  other.
- **Determinism.** Indices and table layout follow `gen_functionals` order.
  Generating twice must give identical files.
- **A changed name recompiles everything.** The image file name hashes the
  entry name, so any knob added to a kernel's knobs renames, and rebuilds,
  every image of that kernel.
- **AOT and JIT read the same rules.** A rule only one of them sees is a bug,
  not a feature.

## 3. Common extensions

- **A new runtime value.** Declare its domain in the family's
  `RUNTIME_VALUES`. It must be one of the kernel's `i32` `@ati.scalar`
  arguments, so `runtime_value_cxx` can wire it. Pass it in `plan`.
- **A new predicate shape.** Each atomic predicate must still be an interval
  on one runtime value, or the selector can no longer be an if-chain of
  comparisons. A predicate over two values at once (say `max_seqlen_k >= 4 *
  max_seqlen_q`) needs a different partition algorithm and selector.
- **Boolean formulas over predicates ("3-SAT rules").** Not needed for any
  current policy. Today a rule's `when` is a conjunction, so it holds on one
  box, and an OR takes several rules. A rule could instead take a formula of
  interval predicates in CNF (spelled, hypothetically,
  `ati.all_of(ati.any_of(p, q, r), ...)`: three literals per clause, or any
  number), which is more expressive and easier to
  read. It fits the current design without a solver: `_segments` already cuts
  every runtime value at every predicate bound, every predicate is constant on
  each cell of that refinement, and a formula is therefore decided by
  evaluating it at one point per cell. What would change:
  - `box(rule)` becomes "the cells where the formula holds", a set of boxes;
    `builds` and `_merge` already deal in sets of boxes.
  - `check` (rules on one knob must be disjoint) intersects cell sets instead
    of two intervals.
  - `overrides_at` (JIT) evaluates the formula on the call's values.
  - The selector needs nothing new: it already prints a build's boxes as
    `(... && ...) || (...)`.

  The cost is the refinement's size: the product, over runtime values, of the
  number of distinct bounds plus one. That is small at three runtime values
  and grows with each new one.
- **A third knob tier** (shared across arches, per arch, per image). That
  takes a deeper split in `DedupPonRegistry`, a second index in the entry,
  `FlycKernel` and its stem builder, and a three-piece `Pon::cat`. The
  `Pon` side is the easy part.

## 4. How to check a generator change

1. Unit tests: `python/test/test_runtime_rules.py`, `test_flyc_builds.py`,
   `test_override_predicate_tuple.py`, `test_dedup_pon_registry.py`,
   `test_pon.py`, and then the whole of `python/test`.
2. Generate twice into empty directories and diff them, for determinism.
3. Rebuild every image name from the generated C++ (meta rows, arch-common
   index, table, packed string) and compare with the names in the aks2
   manifests. They must match exactly, or the runtime finds no image.
4. Compare the knob sets against the previous commit's generated names: a
   storage change must not change any build's knobs.
5. `g++ -fsyntax-only` every generated flyc `.cc`, with
   `AOTRITON_BUILD_FOR_TUNING=0` and `=1`.
6. A flyc-only AOT build (`-D AOTRITON_DEBUG_SKIP_TRITON_KERNELS=ON`) and
   `.ci/run-test.sh <pass> 0 flyc`.

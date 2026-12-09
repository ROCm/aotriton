# FlyDSL backends in AOTriton

FlyDSL is a third kernel language AOTriton can build a backend from, alongside
Triton (`@ati.source`) and aiter (`@ati.affine.*`). This document describes the
*mechanism* — how a FlyDSL backend is pinned, vendored, compiled, generated and
dispatched — and is deliberately kernel-family agnostic. Flash attention is used only as the worked
example, because it is the family that exists; nothing here is specific to it,
and a reader wiring up the next family should not have to read that one's head
dimension ladders to find the machinery.

## How a FlyDSL backend differs from the other two

|  | Triton (`@ati.source`) | aiter (`@ati.affine.*`) | FlyDSL (`@ati.flyc.*`) |
|---|---|---|---|
| kernel source | a `.py` in `modules/<family>/kernel/` | prebuilt, external | a `.py` in `modules/<family>/flyc/`, vendored |
| when compiled | during the AOTriton build | never (linked) | during the AOTriton build |
| functional space | the operator's, filtered | n/a | **inherits** the operator's and filters it |
| kernel arguments | the operator's params struct | n/a | **its own**, unrelated to the params struct |

The last two rows are the whole of what makes FlyDSL a separate concept rather
than a second flavour of Triton.

A flyc kernel **has no functional space of its own**, with one exception. It
inherits the operator's axes and narrows them. The exception is an axis it
redirects through a helper (below): there the backend's own rungs replace the
operator's, so it can build a head dimension the operator has no rung for (384),
and the dispatcher maps a request onto the nearest rung the backend has.

A flyc kernel's **kernel-argument list is not the operator's params struct.**
A Triton kernel is written against AOTriton's own argument names, so a launch
argument is usually the same name on both sides. A FlyDSL kernel is written
elsewhere and vendored, so its argument list is whatever upstream chose. The
description therefore declares each kernel argument explicitly, with its type
and pointer alignment, and says where the value comes from — an operator
operand under a different name, or a host-side helper that computes something
the operator has no field for.

## The pins

Three files, deliberately independent, because FlyDSL enters a build through
three channels that version separately.

| file | pins | used for |
|---|---|---|
| `third_party/flydsl-compiler.txt` | a PEP 508 requirement, `flydsl @ git+<url>@<ref>#<sha>` | the wheel: the compiler itself |
| `third_party/flydsl-kernel.txt` | a PEP 508 requirement at a git tag, `flydsl @ git+<url>@<tag>` | a source tree supplying FlyDSL's shared kernel libraries (not pip-installed) |
| `third_party/flydsl-llvm.txt` | `llvm @ git+<url>@<ref>#<sha>`, or nothing | the LLVM that wheel must be built against (`llvm` is a label, not an installable distribution) |

Every pin under `third_party/` (these, `triton.txt`, `aiter.txt`) uses the same
PEP 508 direct-reference syntax, parsed by `python/altwheel.py`.

**The compiler is a wheel, not a source tree,** because FlyDSL bundles its own
LLVM/MLIR: its `setup.py` wants a prebuilt bundled MLIR, so
`pip install third_party/flydsl` would not be self-contained the way a Triton
build from source is. Two ways to move off the pinned wheel, for two different
situations: edit `flydsl-compiler.txt` once a build is published and every
build should use it; set `AOTRITON_FLYDSL_PEP508` (a PEP 508 requirement, or the
absolute path of a wheel) for a wheel that exists only on local disk. The
former name, `AOTRITON_USE_LOCAL_FLYDSL_WHEEL`, is a deprecated alias.

**The kernel tree is a second pin because the wheel ships no `kernels/` at
all,** and vendored kernels are written against FlyDSL's shared kernel
libraries — buffer operations, common helpers, and whatever family-specific
utility module the kernels derive from. CMake shallow-clones the tag into the
build directory, and the CMake cache variable `AOTRITON_FLYDSL_KERNEL_ROOT`
points there by default. The *environment variable* of the same name — which is
what `flyc_bootstrap` actually reads, and what CMake passes down to each compile
rule — has no default at all: outside a CMake build you must set it yourself.
Setting it to a local checkout is supported and is how you build against
in-progress kernel changes — but note that **one root serves every
architecture**, so moving it moves them all, and a regression on one can
present as a regression on another.

**The LLVM pin is a tripwire and is normally empty.** Fill it only while
upstream LLVM is known to miscompile something the released wheel depends on.
While it is non-empty, a build that has not been given a locally built wheel
fails at configure time, naming how to produce one. That is deliberate: a wheel
built against a broken LLVM produces kernels that are *wrong* rather than
absent, and no gate short of a numerical test would catch it.

## The vendoring contract

`modules/<family>/flyc/` holds the modules every architecture shares at its
root, and one package per architecture (`gfx942/`, `gfx950/`, `gfx1201/`).
Anything that imports from it puts `flyc/` on `sys.path` first, the same
contract the Triton kernel directory uses. Shared modules are imported by bare
name; an arch package's modules import each other relatively. Keep the arch
packages' `__init__.py` empty: the code generator imports their tuning modules.

Rules that make a re-sync cheap, and that a re-syncer must keep:

* **Copy files verbatim, then reapply the local edits as a separate step,** so
  that a diff against upstream is exactly the recorded set and nothing else.
  The commits that added each architecture's files are the record of where they
  came from — repo, branch, commit and file list — and the commits after them
  are the complete list of what differs. `git log modules/<family>/flyc/`
  answers both questions.
* **Never copy FlyDSL's shared libraries into this directory** to unblock an
  import error. That is the fork the strategy exists to avoid. If a symbol is
  missing because it is branch-local and not in the released tree, add a
  fallback to the family's polyfill module; if the *path* is wrong, fix
  `python/flyc_bootstrap.py`.
* **Prefer authoring a compatibility module to rewriting import lines.** Where
  upstream has a small `sys.path` shim beside the kernels, replacing it with a
  local module of the same name and interface keeps every vendored file's
  imports verbatim, which means a re-sync diff for those files is empty.
  Rewriting the import lines instead costs the same edits on every re-sync.
* **Keep the tuning-policy modules free of any `flydsl` import.** The code
  generator calls them to resolve knobs and must never import flydsl; a flydsl
  import appearing in one breaks generation, not just the build.
* **Keep torch out of module scope.** The build virtual environment
  deliberately has no torch. A vendored file that imports it at module scope
  fails at generate time, far from the edit.
* **Leave a comment at every local edit.** `git log` is not where anyone reads
  a kernel, and a *deletion* has no line to notice.

## Cross-compiling with no GPU

`python/flyc_compile.py` compiles one vendored kernel to a `.hsaco` for a
named architecture, from a signature and a set of hints, with **no device
present and no kernel ever launched**. Two non-obvious things make that work,
both of which cost an investigation to find:

* **`ROCM_PATH` must name the directory containing `llvm/bin/ld.lld` at
  exactly that relative path.** Getting it wrong produces
  `error: lld invocation failed` and nothing else — no lld output, no mention
  of a path. `flyc_bootstrap.resolve_rocm_path()` exists to avoid rediscovering
  this, and hunts the usual locations, including the one inside an installed
  ROCm SDK wheel.
* **`flyc.compile()` cannot be used.** Its tail builds an `ExecutionEngine`,
  which needs HIP, so the documented GPU-less compile mode is unusable through
  that entry point. The driver invokes the traced `JitFunction` directly under
  `COMPILE_ONLY=1` and reads the artifact back out of it.

Nothing about this needs the target architecture to be present, or any
architecture at all — the build host is typically neither of the targets.

## Adding a FlyDSL backend for a new family

1. **Pin.** If this is the first FlyDSL backend, add the three
   `third_party/flydsl-*.txt` files. Otherwise reuse them: the pins are
   repository-wide, not per family.
2. **Vendor.** Copy the kernel sources into `modules/<family>/flyc/`, one
   commit per architecture, each recording repo, branch, commit and file list
   in its message. Do not copy interface or test modules — those are the
   language's own JIT entry points, and AOTriton's generated shim replaces
   them.
3. **Make them importable,** in a separate commit: the import rewrites, the
   compatibility module, the torch-laziness edits. This commit is the
   specification a re-syncer reapplies.
4. **Polyfill what the released pin lacks**, in `modules/<family>/flyc/`, with
   every entry preferring the installed package's own definition and falling
   back only when it is absent — so the module empties itself out as helpers
   land upstream.
5. **Describe the kernel** in `modules/<family>/aot/`: mark the builder with
   `@ati.flyc.kernel` and `@ati.flyc.hints`, declare the kernel arguments with
   their types and alignments, and have the builder return the FlyDSL module
   and the knobs it resolved. The description holds no arch branch: it builds
   the family's one input metadata class from the functional (attention:
   `fmha_meta.FmhaInputMetadata`) and returns the family's unified entry,
   `aot_builds(arch, meta)`: `(build, knobs)`, or one `(boxes, build, knobs)`
   per build when the tuning module has per-call rules (see
   [flyc-kernel-tuning](flyc-kernel-tuning/README.md)). The knobs must carry
   `flyc_source` (the kernel file, relative to `modules/<family>/flyc/`, e.g.
   `gfx950/fwd.py`) and `flyc_kernel_name` (the `@flyc.kernel` def); derive the
   knobs class from `FlycKnobs` (`fmha_knobs.py`), whose `resolve` fills both.
6. **Compile one, by hand,** before wiring anything into the build:
   `AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl source tree> python -m
   aotriton.flyc_compile <description> --kernel_name <name> --target <arch>
   --out_path <path without extension> --signature ... --build_knobs ...` should
   produce a `.hsaco` whose ELF flags name the architecture you asked for. The
   environment variable is required, not optional: `flyc_bootstrap` raises
   without it and there is no default outside CMake. That check needs no GPU
   and no AOTriton build, and it is the cheapest place to find out that a
   kernel argument is misdeclared.
7. **Put development tools in `modules/<family>/flyc/<arch>/devtools/`,** not in
   `modules/<family>/tests/`. The latter is reserved for tests of the built
   library; a harness that imports the vendored kernels directly and times them
   is a different thing and should not need an AOTriton build to run.

## Adding an architecture to a family

The attention family's descriptions (`flyc_attn_fwd.py`, `flyc_bwd_dq.py`,
`flyc_bwd_dkdv.py`) know no architecture. Each calls a unified entry in
`modules/flash/flyc/` (`tuning_fwd.py`, `tuning_dq.py`,
`tuning_dkdv.py`), which looks the arch up in its `_ARCH_MODULES` table and
hands `fmha_meta.FmhaInputMetadata` to that arch's tuning module as is. That
class is the only input metadata: there is no per-arch one, and every caller
(descriptions, JIT tests, devtools) builds it. Masking is its `causal_type`
(AOTriton's CAUSAL_TYPE); `causal` and `window` are properties derived from it.

The unified entries serve two callers:

- **AOT**: `resolve_knobs(arch, meta, *, overrides=None)`. Only the compiled
  tile and the padding flag are known: the functional fixes `block_dmodel` and
  `padded_head` (`BLOCK_DMODEL`, `PADDED_HEAD`), and `head_dim`/`head_dim_v`
  are None. The real head dims arrive at run time, and a padded binary serves
  any that fit the tile, so an arch's tuner must not read `meta.head_dim` on
  this path.
- **JIT**: `plan(arch, meta, *, overrides=None)` returns `(meta, knobs)`, with
  the caller's real head dims rounded up the arch's ladder into `block_dmodel`
  (and `block_dmodel_v`) and `padded_head` set.
- **Both**: `builder(arch, meta, knobs)` constructs the module; `arches()` lists
  the rows.

A new architecture therefore needs:

1. **A package `modules/flash/flyc/<arch>/`** with an empty `__init__.py` and
   its kernels under short names (`fwd.py`, `dq.py`, `dkdv.py`, ...). A kernel
   may have several bodies (gfx942: `fwd.py`, `fwd_wide.py`, `fwd_xwide.py`;
   gfx1201: `fwd.py`, `fwd_narrow.py`, `fwd_sharded.py`). Every body's
   `@flyc.kernel` then has the same name and parameter list, and the entry
   file `FLYC_SOURCE` names holds the builder that picks a body from the
   resolved knobs: AOT reads the launch-argument vector from that one file
   (`kdesc.ensure_stub_resolved`), and `flyc_compile.kernel_function_of`
   finds the kernel by name in whichever body was built. `<arch>/README.md`
   describes an arch's bodies and how they are selected. gfx1201's bodies
   take their WMMA lane maps from FlyDSL's layout API (the gfx120x WMMA atom,
   tiled copies, coordinate partitions); `gfx1201/README.md` lists what that
   covers, what stays hand-written and why, and the API's pitfalls (a
   `fx.copy` without `retile` silently emits a misaligned 16-byte LDS store).
2. **`<arch>/knobs.py`**: the knobs classes, deriving from `FlycQKnobs` (forward,
   dQ) or `FlycKVKnobs` (dK/dV), flydsl-free, with the `FLYC_SOURCE`,
   `FLYC_KERNEL_NAME` and `FLYC_GRID_AXIS_ORDER` class constants.
3. **`<arch>/tuning_fwd.py`, `tuning_dq.py`, `tuning_dkdv.py`**, each defining
   `entry_resolve(meta, *, overrides=None)` (AOT: apply the arch's pins with
   `fmha_knobs.pinned`, so pins win over `overrides`, and assert them),
   `entry_plan(meta, *, overrides=None)` (JIT: round the head dims up the
   ladder, then resolve; return `(meta, knobs)`) and `entry_build(meta, knobs)`.
   They read `FmhaInputMetadata` directly and refuse a `causal_type` the arch
   cannot build. `BLOCK_DMODEL` and `PADDED_HEAD` arrive as metadata, never as
   knobs.
4. **One row per unified entry** in its `_ARCH_MODULES` table, naming
   `<arch>.tuning_fwd` and so on.
5. **The arch's head-dim ladder** in the descriptions' disable predicates, so
   functionals off the ladder are not built.
6. **Nothing in `modules/flash/flyc/tests/`**, which is arch-neutral: its suites
   build through `plan` and `builder` for the first GPU's arch
   (`gcnArchName` without feature suffixes) and skip an arch a dispatcher has no
   row for. The built module must take the shared host ABI (`fmha_utils.py`)
   the suites call it with; a difference between arches belongs behind the
   dispatcher, not in a test. A case only some arch can run (a head dim one
   ladder lacks, a knob only one arch has) is a skip with the reason. Only a
   test of something genuinely arch-specific goes in `<arch>/test_*.py`, with a
   `conftest.py` there that turns FlyDSL's JIT cache off.

Helpers more than one architecture uses live at the `flyc/` root
(`fmha_utils.py`, `philox.py`, `flyc_polyfill.py`) and are imported by bare name;
modules inside an arch package import each other relatively.

## Code generation: what the description turns into

Everything above stops at "a signature and a set of hints produce one
`.hsaco`". The build has to do that for every functional the backend serves,
package the results, and emit C++ that picks the right one at runtime. That is
the code generator's half, and it starts with one line on the operator.

### Becoming a backend

A flyc kernel reaches the generator by being an `@ati.backend` of an operator:

```python
@ati.backend(2, metro_fwd_flyc, 'flyc')
```

The index is an ABI — it is what a caller passes to force a backend — and the
name is the vocabulary a caller selects through. Both are published as generated
constants; see "Dispatch" below.

The backend object may be the flyc kernel itself, or a metro containing it. A
metro is the right answer whenever the backend needs a step FlyDSL has no
equivalent for: a metro's steps are bound by kind, so a launcher may mix
languages, and one metro can hold a FlyDSL kernel and a Triton one and run both
on one stream.

Linking then binds the operator into the flyc kernel, which is where its
functional space comes from. A flyc kernel that is not any operator's backend
fails linking with a message saying so, rather than surviving with no functional
space and failing later at whichever generated file first asks it a question.

### Narrowing the inherited space

`@ati.disable(when=...)` says which of the operator's functionals this backend
serves. Put every exclusion in one predicate — architecture included — rather
than splitting architecture into a separate declaration: when a functional
unexpectedly has no flyc kernel, one predicate is one place to look.

`@ati.cite('<op>.<backend>.<kernel>')` fills the gaps. Any argument the
description does not fully claim — a dtype variable, an operand with no strides
declared — is cloned from the cited kernel by name, so two backends reading the
same tensor cannot drift on what is in it.

A flyc kernel does not inherit the cited kernel's `tune`. It has no perf space
of its own to receive one.

### Kernel arguments that are not operands

`wires_to=` on `@ati.tensor` / `@ati.scalar` normally names an operator operand:
this kernel argument IS that operand, under another name. When the value has to
be COMPUTED instead, name a host-side function:

```python
@ati.scalar('num_seqlens', 'i32', wires_to=ati.context_helper('flyc_num_seqlens'))
```

That declares `int32_t flyc_num_seqlens() const;` on the generated context class
and leaves the body to the author, in `modules/<family>/csrc/`. It is the same
generator-declares / author-implements split `grid_calculator()` has always
used; `ati.context_helper` only lets a description declare more of them.

A helper takes no arguments, because the context already carries everything it
could need: the operator's params struct, and the GPU `lookup_optimal` was
called with. Its return type comes from the `@ati.scalar` type on the same line.

Three rules govern them:

* **A rename stays a rename.** If the argument IS an operand under another name,
  spell it `wires_to='<Operand>'`. A helper for it would be a function whose
  body is a field read.
* **A helper must be a pure function of the params struct and the current GPU,
  and helpers must be mutually independent.** They are all evaluated once, in
  declaration order, at the top of `lookup_optimal`, before anything else. A
  helper that read the selected kernel's knobs would get a default-constructed
  value; one that read another helper's result would get a zero. Neither raises.
* **The result is cached, not recomputed.** Each helper writes into a `mutable`
  scratch member on the context, and the launch-argument vector holds that
  member's address for the duration of the launch. A function's return value has
  no address, which is why the indirection exists.

### Redirecting a functional axis through a helper

A backend whose rungs differ from an operator's axis has a dispatch problem:
the caller's value is binned against the OPERATOR's ladder before a backend is
chosen, and the resulting digit can name a rung this backend never built, or
skip one it did.

Declaring the axis as a MARKER fixes it:

```python
@ati.scalar('BLOCK_DMODEL', options=[...],
            wires_to=ati.context_helper('flyc_block_dmodel'))
```

`options=` and an explicit type are mutually exclusive, so a marker can never be
mistaken for a real kernel argument; it is only ever found by axis name. It
does two things: `godel_number()` reads the value the helper computes instead
of the raw choice, and `options=` replaces the operator's choices for that axis
in this backend's functionals. List every rung any arch compiles; the disable
predicate narrows it per arch.

The generator emits, per architecture, the set of rungs this backend actually
compiled — derived from the same surviving-functional list that fills the
dispatch table, never hand-maintained — so the helper rounds against what was
built rather than against a list that can drift. An arch that compiles nothing
for this kernel gets an empty row, which is correct: the helper returns a
sentinel, the digit is rejected, and the launch fails with "unsupported" rather
than reaching a kernel that does not exist.

Any axis whose value another axis depends on must be derived from the SAME
decision, not re-derived. A "padded head" flag that disagreed with the rung
actually selected would be a silently wrong answer rather than a build error.

### What the build emits

Per flyc kernel, per functional it serves:

| artifact | what it is |
|---|---|
| `<family>/flyc.<kernel>.{h,cc}` | the C++ shim: context class, helper declarations, launch-argument builders, the dispatch table |
| `<family>/flytune.<kernel>/<functional>.cc` | one table entry: the functional's builds and the selector that picks one per call |
| a row in `Fly.compile` | the command line that compiles that image, run by ninja |
| an entry in the existing `.aks2` / flatzip rules | packaging, shared with every other backend |

`Fly.compile` is the only rule file a FlyDSL backend adds. Its images are
clustered and archived by the same rules Triton's are, so a FlyDSL backend costs
one new compile rule and no new packaging.

**Nothing in the generator ever invokes the FlyDSL compiler.** A description's
builder returns `(build, knobs)`: `knobs` is a plain dict, already resolved, and
`build` is a deferred callable that would construct the FlyDSL module. The
generator reads `knobs` (which include the two plain strings `flyc_source` and
`flyc_kernel_name`, like every other knob) and discards `build` without calling
it. Only `flyc_compile`, run by ninja, calls it. Getting that
wrong would put every kernel compile inside `cmake` configure.

**A flyc kernel has no autotune LUT.** A functional resolves to one build, or
to several that its tuning module's per-call rules choose between by the
call's runtime values. Each image is named by its full knob set, carried in the
entry name's `#P` section as `k=v;k=v` text (stored in the shim split into an
arch-common and an image-specific part) and read back at runtime by `Pon`
rather than a generated struct, so adding a knob does not change any C++ type.
[flyc-kernel-tuning](flyc-kernel-tuning/README.md) documents the design.

### Iterating without paying for Triton

`AOTRITON_DEBUG_SKIP_TRITON_KERNELS=1`, settable by `-D` or from the
environment, makes the generator emit the Triton C++ shims but no Triton image
rules. A configure+build then compiles only the other backends' kernels, which
turns "does this backend reach the image archive at all" from an hours-long
question into a short one.

It produces an INCOMPLETE image set and must never be shipped; the build says so
at configure time. Triton kernels that another backend's metro borrows are kept
regardless, by name, because skipping them would not give "Triton operators do
not work, everything else does" — it would give a metro with a missing step.

## Moving to a new FlyDSL release

The 0.3.1 -> 0.4.2 move passed every test and lost up to 17% of forward
throughput on gfx950. None of the loss was the compiler. This list is what
caught it, and what to check before the next move.

### What breaks without a test failing

- **Helper behaviour, not only helper APIs.** Our kernels subclass or alias
  about 50 names from `kernels/attention/flash_attn_utils.py`. Read
  `git log <old>..<new> -- kernels/attention/` in full, including fp8 and
  "consolidate" commits. 826efd04 (an fp8 change) moved the stagger split from
  wave 4 to `num_waves // 2`. Every 4-wave forward build then staggered for
  the first time and lost 7-22%. The fix was a knob policy (`_with_stagger`),
  not a vendored helper.
- **Removed helpers and new trait fields.** 0.4.2 removed
  `_fadd/_fsub/_fmul/_fmax` and `kernels_common._if_then`, added
  `DualwaveSwpTraits.HEAD_DIM_V`, and changed `lds_kv_base_ptr` from an LLVM
  pointer to a fly pointer. The drift guard in `gfx950/standalone.py` catches
  trait fields only. The others surface as trace errors, or as different code.
- **Compile hints.** FlyDSL reads lower-case keys only (`fast_fp_math`,
  `unsafe_fp_math`, `llvm_options`). Set them on the JitFunction
  (`launch.compile_hints = ...`). `aotriton.flyc_compile` calls the
  JitFunction directly, so hints set in a `CompilationContext.compile_hints`
  block around a JIT call never reach a library build. Moving hints from JIT
  to AOT is a performance change: measure every option one at a time.
  `enable-post-misched: False` cost the forward 2-8%
  (`fmha_utils.compile_hints`).
- **Function attributes.** `value_attrs` keys for LLVM function attributes
  need the `llvm.` prefix (`llvm.passthrough`, `llvm.denormal_fpenv`). The
  gpu.func lowering drops a bare `passthrough` without an error. LLVM no longer
  reads the `denormal-fp-math-f32` string, so DAZ goes through
  `llvm.denormal_fpenv` (`fmha_utils.kernel_attrs`).
- **Fastmath.** A plain operator (`a - b`, `a * b`) takes the ambient fastmath,
  which is `fast` only under `fast_fp_math`. `fx.maxnumf` ignores the ambient
  flags; pass `fastmath=` when it matters. Upstream replaced its explicit-flag
  wrappers with plain operators, so check the flags in the IR, not the source.

### Checking that options reach LLVM

- JIT with `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir>` and
  `FLYDSL_RUNTIME_ENABLE_CACHE=0` writes `NN_llvm_ir.ll` and
  `NN_final_isa.s` per kernel. NN follows the release's pass list: 21 and 22
  on 0.4.2, 16 and 17 on 0.5.4, so find the dumps by suffix
  (`gfx1201/devtools/isa.py` does). `NN_final_isa.s` comes from a second
  compile pass, not necessarily the binary that ran: rebuild before calling
  an ISA difference real, and prefer bitwise outputs
  (`gfx1201/devtools/ab.py`) as evidence that two trees compute the same.
- In the IR, check the function attributes (`"amdgpu-waves-per-eu"`,
  `"amdgpu-flat-work-group-size"`, `denormal_fpenv`, `passthrough` entries)
  and the `fast`/`contract` flags on `fmul`/`fadd`/`fma`/`maxnum`.
- In the ISA or a library hsaco, check `.amdhsa_float_denorm_mode_32` (0 is
  DAZ, 3 keeps denormals), `.vgpr_count`, `.agpr_count`,
  `.vgpr_spill_count`, `.private_segment_fixed_size` and
  `.group_segment_fixed_size`. For a library hsaco use `llvm-objdump -D
  --disassemble-symbols=<kernel>.kd` and `llvm-readelf --notes`. The hsaco
  of a configuration is listed in `<build>/v3src/Fly.compile`. Its knobs are
  in the `.json` beside it and in `v3src/flash/flyc.<kernel>.cc`.
- `llvm_options` leave no mark in the IR. Check them with an ISA diff with
  and without the option.
- Diff the ISA with operands, not only opcodes. The stagger change was one
  immediate (`s_lshr_b32 ..., 7` against `8` on the thread id) in
  otherwise near-identical hsacos, and those hsacos were 15% apart.

### Measuring

- Use the benchmark's own dtype and scale. `performance_forward.py` runs
  fp16 at `sm_scale = 1.3`, B4 H48.
- Library A/B: run each build on each GPU in rotation in the same session.
  Report medians with min-max. Run the test scripts from one worktree, so
  that only the library differs. Before a run, check `amd-smi metric -u -m`
  for busy GPUs. mi355-large GPUs differ by up to ~3%, and a neighbour's job
  or a running build makes a sample worthless.
- JIT A/B: build all arms in one process, then interleave them and rotate
  their order each round. Order alone is worth ~5%
  (`devtools/bench_fwd_wpe_sweep.py`). Compare across processes, such as a
  different wheel or kernel tree, only on one GPU, with two passes in opposite
  orders. Expect ~2% noise.
- `rocprofv3 --kernel-trace --stats` separates kernel time from host time.
  Its grid, scratch and VGPR columns confirm which image ran.

### Bisecting a regression

1. **Compiler or kernels.** Trace the old port against the old kernel tree
   with the new wheel. An old wheel overlays the new one through `PYTHONPATH`
   (a directory holding only `flydsl/` and its dist-info). If it fails to load
   `libmlir_apfloat_wrappers`, put ROCm's `lib/llvm/lib` copy on
   `LD_LIBRARY_PATH`. For 0.4.2, old code with the v0.3.1 tree ran at the same
   speed under both wheels.
2. **Helpers.** Extract `git archive <commit> kernels` for each upstream
   commit that touches `kernels/attention/` and point
   `AOTRITON_FLYDSL_KERNEL_ROOT` at it. Where the port cannot trace an
   intermediate tree, use the port commit that matches it. Keep port commits
   that follow an API change separate from behaviour changes, so each one can
   pair with a tree.
3. **Options.** Patch `fmha_utils.COMPILE_HINTS`, `compile_hints` and
   `kernel_attrs` before the first call, and drop one option per arm.
4. **Our port.** Compare the hsaco of the exact configuration across our
   commits. The refactors claimed to be hsaco-identical should be.

## Dispatch: choosing the backend at runtime

The backend index is public ABI. It is generated, per family, into
`<build>/include/aotriton/<family>/backends.h` from the same list that assigns
the internal enum, and installed alongside the hand-written headers:

```cpp
struct OpAttnFwdBackend {
  static constexpr int32_t kTriton = 0;
  static constexpr int32_t kAiter  = 1;
  static constexpr int32_t kFlyc   = 2;
  static constexpr int32_t Max     = 3;
};
```

Named from what `@ati.backend` declared, not from the internal enum name: the
internal name carries a prefix saying how the backend is assembled, which is the
generator's business and would change under a caller if a bare kernel were
re-shaped into a metro. Each struct also gets an X-macro, so a language binding
lists the two struct names and nothing else — the constant names expand from the
generator. That is deliberate: three constants in this repository have been
hand-copied into a second file and drifted.

`Max` is how many backends the LIBRARY was generated with. It is not how many
are available on the machine in hand — a backend may be architecture-restricted —
so a tool that probes backends should ask the runtime, not `Max`.

At runtime the dispatch order per launch is fixed:

1. `lookup_optimal(gpu)` captures the GPU, then evaluates every context helper
   once into the scratch members.
2. `godel_number()` runs, reading helper-wired axes from those scratch members
   and everything else off the params struct.
3. The table entry for `(arch, godel number)` selects the build for the call's
   runtime values (most functionals have one), and its knobs are read once
   through `Pon`.
4. `launch()` builds the launch-argument vector — operands from the params
   struct, computed values from the scratch members — and invokes the kernel
   with the grid `grid_calculator()` returns.

Steps 1 and 2 are why helper independence matters: everything in step 1 runs
before anything in steps 2 to 4 exists.

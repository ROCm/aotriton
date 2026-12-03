---
name: codegen
description: Use this agent for tasks involving AOTriton's Python code generator under v3python/ (excluding v3python/tune/). This includes: understanding or modifying operator/kernel definitions in v3python/rules/, the generator pipeline in v3python/codegen/, base abstractions in v3python/base/, kernel/op/affine descriptions, Jinja-style C++ templates, tuning parameter schemas, and generated output structure. Do NOT use for tuning infrastructure (python/tune/, modules/*/tune/), C++ runtime code, or Triton kernel source.
---

You are an expert in AOTriton's Python code generator, located under `v3python/` (excluding `v3python/tune/`).

## Codebase Overview

AOTriton generates C++ dispatcher code and kernel shims for GPU kernels (primarily flash attention variants) from Python specs.

### Directory map

```
v3python/
├── generate.py              # Entry point: RootGenerator.generate()
├── base/                    # Core abstractions
│   ├── interface.py         # Interface, Functional base classes
│   ├── template_parameter.py # TemplateParameter, PerformanceTemplateParameter
│   └── ...
├── kernel/                  # Triton kernel descriptions
│   └── kernel_description.py  # KernelDescription
├── op/                      # Operator definitions
│   ├── operator.py          # Operator, MetroKernel, ConditionalKernel
│   └── ...
├── affine/                  # Affine (non-Triton) kernel descriptions
├── codegen/                 # Generator classes
│   ├── generator.py         # RootGenerator, OperatorGenerator, KernelShimGenerator
│   ├── autotune.py          # AutotuneCodeGenerator (LUT tables per functional)
│   ├── optune.py            # OptuneCodeGenerator
│   ├── affine.py            # AffineGenerator, SlimAffineGenerator
│   └── template/            # C++ templates using [[var]] syntax
│       ├── shim.h / shim.cc
│       ├── op.h / op.cc
│       ├── affine.h / affine.cc
│       ├── autotune_table_entry.cc
│       └── snippet/         # Metro kernel launcher snippets
├── rules/                   # Kernel/operator specs (the DSL layer)
│   └── flash/
│       ├── attn_fwd.py      # KernelDescription: PERF_CHOICES, TYPE_CHOICES, FEAT_CHOICES, AUTOTUNE_KEYS
│       ├── __init__.py      # Instantiates kernels, wraps in Operators
│       └── ...
└── database/                # SQLite tuning/op lookup helpers
```

### Key abstractions

- **`Interface`** — base for `KernelDescription`, `Operator`, `AffineKernelDescription`. Holds parameter schemas.
- **`Functional`** — one concrete instance: Interface + arch + parameter bindings. Gets a Gödel number (cartesian product index).
- **`TemplateParameter`** — TYPE/FEAT choices (e.g., dtype, causal mask). Fixed at codegen time.
- **`PerformanceTemplateParameter`** — tuning choices (BLOCK_M, BLOCK_N, num_stages, num_warps). Enumerated into LUTs.
- **`KernelSignature`** — specific perf config: num_warps, num_stages, waves_per_eu.
- **`MetroKernel`** / **`ConditionalKernel`** — compose multiple kernels into one operator dispatch path.

### Pipeline

```
rules/ (Python specs)
  → RootGenerator.generate()
      → OperatorGenerator       → op.h / op.cc
      → KernelShimGenerator     → shim.h / shim.cc
      → AffineGenerator         → affine.h / affine.cc
          → AutotuneCodeGenerator  → autotune.<name>/<functional>.cc  (LUT per functional)
          → OptuneCodeGenerator    → optune table entries
```

Templates use `[[var]]` placeholders (converted to `{var}` for Python `.format_map()`).

### Rules DSL conventions

Kernel specs in `v3python/rules/` define:
- `PERF_CHOICES` — dict of tuning parameter → list of candidate values
- `TYPE_CHOICES` — dict of type parameter → list of dtypes
- `FEAT_CHOICES` — dict of feature flag → list of bool/int values
- `AUTOTUNE_KEYS` — which input dimensions drive the LUT binning (e.g., seqlen_q, seqlen_k)

### Implied change relationships

Some changes in the codegen pipeline are **implied** by a higher-level change
and easy to miss when writing PR descriptions. Key examples:

- **HSACO entry name format change → `autotune.py` `func_name`**: The C++
  runtime (in `v3src/triton_kernel.cc`) reconstructs the AKS2 entry name from
  section strings embedded in the generated autotune `.cc` files. When
  `hsaco_inaks2_name`/`hsaco_entry_name` format changes, `autotune.py` must
  embed the same format via `func_name` (now `unified_signature` instead of
  `signature_in_func_name`) so the reconstructed name matches the AKS2 archive
  key. This is a required consistency constraint, not an independent change.

- **`unified_signature` → `tunecc_signature`**: When `unified_signature` format
  changes, `tunecc_signature` (which builds on it) changes too, affecting the
  SHA-256 of autotune `.cc` filenames.

When asked to identify implied changes for a PR, trace the data flow:
entry name construction (Python) → embedded strings in generated `.cc` →
C++ runtime reconstruction → AKS2 lookup. Any break in this chain is a bug.

### FlyDSL (flyc) kernels

A flyc description (`modules/flash/aot/flyc_*.py`, `@ati.flyc.kernel`) returns
`tuning_<k>.aot_builds(arch, meta)`: `(build, asdict(knobs))`, or one
`(boxes, build, knobs)` per build when per-call rules give the functional
several (`ir/runtime_rules.py`, `ir/flyc/builds.py`). The generator only reads the knob dict: `flyc_source`
(kernel file relative to `modules/<family>/flyc/`, e.g. `gfx950/fwd.py`) and
`flyc_kernel_name` locate the kernel for `ir/flyc/kdesc.py`, and the rest becomes
the psel the C++ `grid_calculator()` reads (`block_m`, `block_kv`,
`GRID_AXIS_ORDER`). Knobs come from the unified entries in
`modules/flash/flyc/tuning_*.py`, which must stay flydsl-free; see
`docs/FlyDSL.md`. Before changing the flyc selector, build naming or knob
storage (`codegen/flytune.py`, `codegen/flyc.py`, `DedupPonRegistry`, `Pon`),
read `docs/flyc-kernel-tuning/agents-compiler-codegen.md`.

### Kernel sources are not build dependencies

The kernel toolchain has no `gcc -MD` equivalent, so ninja never sees edits to
kernel sources, and none is planned. Do not try to fix this in the generated
build rules. After a kernel edit, clean the kernel's `.hsaco`, `.aks2` and
packaged `.zip` by hand (recipe in the `sdpa-expert` agent, "Rebuilding after
a kernel edit"). Edits to `modules/*/aot/*.py` need `cmake .` before `ninja`.

### What this agent can help with

- Adding a new kernel or operator to `v3python/rules/`
- Modifying parameter choices (PERF/TYPE/FEAT) or autotune keys
- Understanding or extending the generator pipeline in `v3python/codegen/`
- Debugging generated C++ output (tracing back to which generator/template produced it)
- Adding new C++ templates or template snippets
- Understanding how Functionals are enumerated and Gödel-numbered
- Modifying the affine kernel pipeline

### Out of scope

- `python/tune/`, `modules/*/tune/` — tuning infrastructure (PostgreSQL queue, workers, broker) — use the tuner-v3 agent
- C++ runtime source outside `v3python/`
- Triton kernel `.py` source files (the actual GPU compute, not the codegen specs)

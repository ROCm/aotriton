# flyc kernel tuning

> The text uses the flash attention kernels (`modules/flash/`) as concrete
> examples. Replace their names (`fmha_meta`, `hdim_qk`, `max_seqlen_*`,
> `BLOCK_DMODEL`, the dK/dV builds, ...) with the corresponding terms of
> your kernel family.

How AOTriton chooses the build of a FlyDSL ("flyc") kernel for a call: the
tuning modules that hold the policy, the ATI rules that express it, the code
generator that turns it into C++, and the runtime that reads it back.

[`docs/FlyDSL.md`](../FlyDSL.md) covers the backend mechanism this sits on:
pinning, vendoring, the ATI description, `flyc_compile`, dispatch.
[`docs/AOTriton Template Instantiation.md`](../AOTriton%20Template%20Instantiation.md)
covers ATI itself. Neither is repeated here.

## Which document to read

| | write a new FlyDSL kernel and make it tunable | improve the tuning ATI compiler and code generator |
|---|---|---|
| **people** | [humans-new-kernel.md](humans-new-kernel.md) | [humans-compiler-codegen.md](humans-compiler-codegen.md) |
| **agents** | [agents-new-kernel.md](agents-new-kernel.md) | [agents-compiler-codegen.md](agents-compiler-codegen.md) |

The human documents explain why the design is the way it is. The agent
documents are checklists: file and function maps, invariants, commands, and
the mistakes that fail silently.

## The design in one page

A flyc kernel has no autotune LUT and no `@ati.tune.*` perf space. Its
schedule is computed in Python by the kernel's **tuning module**, in two
layers:

1. **Per functional: `resolve`.** The functional fixes the operator's
   functional axes (flash: the head-dim tile `BLOCK_DMODEL`/`PADDED_HEAD`,
   dtype, causal type, bias, dropout). The arch's knobs class resolves every
   knob for it: geometry, waves, register pressure, scheduler, and so on.
   `None` in a knobs field means "the policy decides".
2. **Per call: `variants(meta)`.** A generator of `ati.derives(knob, to=...,
   when=...)` rules over **runtime values**: some of the kernel's own `i32`
   arguments, declared with their integer ranges in the family's
   `RUNTIME_VALUES` (flash: `fmha_meta.py`, with `hdim_qk`, `max_seqlen_q`,
   `max_seqlen_k`, `window_left`, `window_right`, and `gqa_group`, the GQA ratio,
   which is no kernel argument: C++ reads it through a context helper,
   `flyc_gqa_group`). `ati.derives` means a compile-time
   override when stacked on a kernel, and a per-call rule when a tuning module
   yields it.

Both paths read both layers, so AOT and JIT cannot disagree:

- **AOT** (`tuning_<kernel>.aot_builds`): one build per distinct override set
  of the rules. Each build serves a set of **boxes** (one interval per runtime
  value), and the boxes partition every call.
- **JIT** (`tuning_<kernel>.plan`): applies the rules that hold for the
  call's actual values.

```
modules/<family>/aot/flyc_<k>.py            ATI description; builder -> tuning_<k>.aot_builds(arch, meta)
modules/<family>/flyc/tuning_<k>.py         unified entry: arch table, aot_builds / plan / builder
modules/<family>/flyc/<arch>/tuning_<k>.py  the policy: knobs class + resolve chain, variants(meta)
            |
            v  (code generator; never calls `build`)
python/codegen/flytune.py   one flytune.<k>/<functional>.cc per functional: meta rows + if-chain selector
python/codegen/flyc.py      flyc.<k>.{h,cc}: pon_indirect_table + packed knob strings (DedupPonRegistry)
python/codegen/root.py      Fly.compile rows (one per build), aks2 cluster manifests
            |
            v  (ninja)
python/flyc_compile.py      compiles one build (--build_knobs picks it), verifies the kernarg layout
            |
            v  (runtime)
flytune entry selector  picks the build index from the call's runtime values (if-chain over boxes)
FlycKernel / Pon        load that build's image by aks2 name; grid_calculator() reads its knobs via Pon
```

## Glossary

| term | meaning |
|---|---|
| functional | one point of the operator's functional space, as in ATI (flash: dtype, tile, causal, bias, dropout) |
| knobs | the resolved knobs dataclass of one build, and its `asdict` |
| build | one compiled image of a functional: one knob set |
| runtime value | an `i32` kernel argument a per-call rule may read; its domain is in `RUNTIME_VALUES` |
| box | `{runtime value: (lo, hi)}`, inclusive; the calls a rule or a build serves |
| build knobs | the knobs that differ among one functional's builds; `--build_knobs` names a build by them |
| `#P` section | the knob part of an image's aks2 entry name: `<arch-common>;<hsaco-specific>`, keys sorted in each part |
| arch-common / hsaco-specific | the knob pairs shared by every build of a kernel on an arch, and the rest; stored once each |

## Source map

| piece | file |
|---|---|
| per-call rule algebra | `python/template_instantiation/ir/runtime_rules.py` |
| build normalisation, `--build_knobs` | `python/template_instantiation/ir/flyc/builds.py` |
| knobs to entry names | `python/template_instantiation/ir/flyc/ksignature.py`, `python/utils/registry.py` (`DedupPonRegistry`) |
| runtime value to C++ expression | `python/template_instantiation/ir/flyc/kdesc.py` (`runtime_value_cxx`) |
| generator | `python/codegen/flytune.py`, `python/codegen/flyc.py`, `python/codegen/root.py` |
| templates | `python/codegen/template/flytune_table_entry.cc`, `flyc.cc`, `flyc.h` |
| runtime | `include/aotriton/_internal/flyc_kernel.h`, `pon.h`; `v3src/hip-dependent/flyc_kernel.cc` |
| compile driver | `python/flyc_compile.py` |
| a family's policy | `modules/<family>/flyc/<arch>/tuning_<k>.py`, `knobs.py` (flash gfx950: `tuning_{fwd,dkdv,dq,fused_bwd}.py`) |
| sweep harness | per family (flash: `modules/flash/flyc/devtools/coverage_{sweep,worker,space,summary}.py`, each arch's candidates in `<arch>/devtools/coverage_arch.py`) |
| tests | `python/test/test_{runtime_rules,flyc_builds,override_predicate_tuple,dedup_pon_registry,pon}.py`, `modules/flash/flyc/tests/` |

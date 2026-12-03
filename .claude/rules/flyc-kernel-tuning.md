# flyc kernel tuning: read the docs first

`docs/flyc-kernel-tuning/` documents how a FlyDSL ("flyc") kernel's schedule
is chosen: knobs and `resolve`, per-call `ati.derives` rules from
`variants(meta)`, the AOT builds and generated selector, compressed knob
storage (`DedupPonRegistry`, `Pon`), and how tuning changes are measured.

Before working on any of the following, read the matching agent document:

| task | read |
|---|---|
| a new flyc kernel or arch, a knobs class, `modules/*/flyc/**/tuning_*.py`, a coverage sweep | `docs/flyc-kernel-tuning/agents-new-kernel.md` |
| `python/template_instantiation/ir/runtime_rules.py`, `ir/flyc/*`, `python/codegen/flyc.py`, `flytune.py`, the flyc templates, `DedupPonRegistry`, `flyc_kernel.h`, `pon.h`, `flyc_compile.py` | `docs/flyc-kernel-tuning/agents-compiler-codegen.md` |

`docs/flyc-kernel-tuning/README.md` has the one-page design and glossary;
the `humans-*.md` documents give the rationale.

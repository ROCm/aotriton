# Agents: changing the flyc tuning compiler and code generator

> The text uses the flash attention kernels (`modules/flash/`) as concrete
> examples. Replace their names (`fmha_meta`, `hdim_qk`, `max_seqlen_*`,
> `BLOCK_DMODEL`, the dK/dV builds, ...) with the corresponding terms of
> your kernel family.

Map and checklist for an agent changing the per-call rule algebra, build
naming, the generated selector, knob storage, or the runtime that reads them.
Rationale is in [humans-compiler-codegen.md](humans-compiler-codegen.md).

## Function map

| stage | file | functions |
|---|---|---|
| rule algebra | `python/template_instantiation/ir/runtime_rules.py` | `box`, `check`, `overrides_at` (JIT), `builds` (AOT), `verify`, `_segments`, `_merge` |
| rule objects | `python/template_instantiation/ir/override.py` | `Override`, `Predicate` (`ati.derives`, `ati.eq/lt/le/gt/ge`) |
| builds | `python/template_instantiation/ir/flyc/builds.py` | `flyc_builds`, `build_knobs`, `render_build_knobs`, `flyc_build_for` |
| signature | `python/template_instantiation/ir/flyc/ksignature.py` | `KernelSignature` (`psels`, `boxes`, `build_knobs`, `pon_index`, late `psel_section`, `hsaco_entry_name`) |
| C++ wiring | `python/template_instantiation/ir/flyc/kdesc.py` | `runtime_value_cxx` |
| entry | `python/codegen/flytune.py` | `FlycTuneCodeGenerator._gen_signatures`, `codegen_compact_kernels`, `codegen_kernel_selection`, `_cxx_boxes`, `_cxx_bound`, `_rounder` |
| shim | `python/codegen/flyc.py` | `FlycShimGenerator.after_sub_generators`, `codegen_pon_tables` |
| hook | `python/codegen/interface.py` | `InterfaceGenerator.after_sub_generators` (runs after every functional) |
| storage | `python/utils/registry.py` | `DedupPonRegistry.register/finalize/psel_section/get_data/arch_common_index` |
| rows | `python/codegen/root.py` | `write_flyc_hsaco` (7 fields, last is BUILD_KNOBS), `write_cluster` |
| names | `python/codegen/common.py`, `ir/lib/naming.py` | `hsaco_ondisk_name` (sha256 of entry name), `entry_name` |
| templates | `python/codegen/template/` | `flytune_table_entry.cc`, `flyc.cc`, `flyc.h` |
| runtime | `include/aotriton/_internal/flyc_kernel.h`, `v3src/hip-dependent/flyc_kernel.cc` | `FlycKernelCompactMeta {uint16_t pon_index}`, `FlycKernelCluster`, `FlycKernel::invoke/perf`, `construct_flyc_stem_name` |
| knob reader | `include/aotriton/_internal/pon.h`, `v3src/common/pon.cc` | `Pon`, `Pon::cat`, `lookup`, `find_value` |
| launch path | `include/aotriton/_internal/on_device_kernel.h` | `OnDeviceKernel::load_and_launch` |
| driver | `python/flyc_compile.py` | `--build_knobs`, `--verify` (explicit kernargs only) |

## Coupled edits: change one, change the others

| if you change | also change |
|---|---|
| the `#P` spelling or part order (`DedupPonRegistry.psel_section`) | `construct_flyc_stem_name` in `flyc_kernel.cc`; the name check in step 4 below |
| the number of knob tiers | `DedupPonRegistry`, the entry template's cluster call, `FlycKernelCluster`, `FlycKernel`, `Pon::cat` |
| `FlycKernelCompactMeta` | `codegen_compact_kernels` (and its `< 2**16` assert) |
| the runtime value set | the family's `RUNTIME_VALUES`, the kernel's `i32` scalars, `plan(...)`'s `values` |
| predicate shapes | `box`, `_segments`, `_cxx_bound`; keep every atomic predicate an interval on one value |
| `when` grammar (e.g. CNF / "3-SAT" formulas; not needed today) | `predicates`, `box` (to a cell set), `check`, `overrides_at`; `builds`/`verify`/`_merge` already work on sets of boxes; see humans-compiler-codegen.md "Common extensions" |
| `Fly.compile` columns | `v3src/CMakeLists.txt`'s `list(POP_FRONT ...)` loop and `flyc_compile.py` arguments; never put `;` in a payload |
| knob storage | nothing in csrc: grid calculators only see `Pon` through `perf()` |

## Invariants (check each one)

- The generator never calls a description's `build`.
- `runtime_rules.verify` passes, so the boxes partition the domain and AOT's
  pick equals JIT's at every refinement cell.
- Each build's selector branch stays an OR of ANDs of single-value bounds,
  each bound a rule's `when` or its negation. That form is what lets any
  Boolean combination of rule conditions reach C++ (rationale:
  humans-compiler-codegen.md, "Why this form").
- `KernelSignature.psel_section` is read only after
  `DedupPonRegistry.finalize` (it raises otherwise).
- Generation is deterministic: indices follow `gen_functionals` order.
- No allocation in `Pon` or `FlycKernel::perf`.
- Python call layout: one argument per line when a call wraps (CLAUDE.md).

## Verification recipe

```bash
python -m pytest -q python/test
# 1. determinism
python -m aotriton.generate --build_dir /tmp/g1 --target_gpus gfx950_mod0
python -m aotriton.generate --build_dir /tmp/g2 --target_gpus gfx950_mod0
diff -r /tmp/g1/<family> /tmp/g2/<family>
# 2. multi-arch
python -m aotriton.generate --build_dir /tmp/gm --target_gpus gfx950_mod0 gfx1201_mod0
# 3. C++ syntax, both tuning modes
g++ -std=c++20 -fsyntax-only -D__HIP_PLATFORM_AMD__ -DAOTRITON_BUILD_FOR_TUNING={0,1} \
    -I include -I <build>/include -I /tmp/g1 -isystem $ROCM_PATH/include <each flyc .cc>
```

4. **Name check.** For each `flytune.<k>/*.cc`, rebuild every image name
   from the meta rows, the arch-common index, `<k>_pon_indirect_table` and
   `<k>_packed_string`, exactly as `construct_flyc_stem_name` does. Compare
   with the entry names in the aks2 `.nsv` manifests (NUL-separated). They
   must be equal sets.
5. **Knob check.** Parse every `#P` with `parse_pon` and compare
   `(functional, knob dict)` sets with the previous commit's generation; a
   storage or naming change must not change any build's knobs.
6. Flyc-only AOT build (`-D AOTRITON_DEBUG_SKIP_TRITON_KERNELS=ON`), then
   `.ci/run-test.sh <pass> 0 flyc`.

## Pitfalls

- An installed non-editable `aotriton`, `aotriton_perfmon` or `aotriton_tune`
  in the venv shadows the checkout even with `PYTHONPATH` set (a regular
  package beats a namespace path). Check `<module>.__file__` before trusting
  any test or generation result.
- Image file names hash the entry name, so any naming change rebuilds every
  flyc image; flyc hsaco rules do not track `.py` edits either (see
  [agents-new-kernel.md](agents-new-kernel.md#silent-failure-modes)).
- `.nsv` manifests are NUL-separated; `grep` on them silently finds nothing.

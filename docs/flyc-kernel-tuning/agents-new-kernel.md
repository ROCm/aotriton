# Agents: adding or tuning a flyc kernel

> The text uses the flash attention kernels (`modules/flash/`) as concrete
> examples. Replace their names (`fmha_meta`, `hdim_qk`, `max_seqlen_*`,
> `BLOCK_DMODEL`, the dK/dV builds, ...) with the corresponding terms of
> your kernel family.

Checklist for an agent adding a FlyDSL kernel (or an arch of one) to
AOTriton and giving it a tuned schedule. Rationale is in
[humans-new-kernel.md](humans-new-kernel.md); backend wiring is in
[docs/FlyDSL.md](../FlyDSL.md). Follow the repository's CLAUDE.md as well
(Python call layout, the naming rules, explicit `git add` paths).

## Files you create or touch

| path | contents | rule |
|---|---|---|
| `modules/<family>/flyc/<arch>/<k>.py` | the vendored kernel and a module builder taking `(meta, knobs)` | takes resolved knobs; decides nothing |
| `modules/<family>/flyc/<arch>/knobs.py` | `<K>KnobFields(<family knobs base>)`, frozen (flash: `FlycQKnobs\|FlycKVKnobs`) | flydsl-free; set `FLYC_SOURCE`, `FLYC_KERNEL_NAME`; `None` = policy decides |
| `modules/<family>/flyc/<arch>/tuning_<k>.py` | knobs subclass with `resolve`; `entry_resolve`, `entry_plan`, `entry_build`; optional `variants(meta)` | all policy lives here |
| `modules/<family>/flyc/tuning_<k>.py` | arch table; `aot_builds`, `plan`, `resolve_knobs`, `builder` | copy `flash/flyc/tuning_fwd.py`'s shape |
| `modules/<family>/aot/flyc_<k>.py` | ATI description; builder returns `tuning_<k>.aot_builds(arch, meta)` | no arch branches |
| `modules/<family>/flyc/<arch>/devtools/` | sweeps, A/B harnesses | never in `modules/<family>/tests/` |
| `modules/<family>/flyc/tests/` | JIT tests via `plan` + `builder` | one GPU per suite |

## Knob rules

- Values must render as PON: an int, a bool, `None`, or a `str` whose `repr`
  is `'...'` with no quote, backslash or space. Otherwise `render_pon` raises
  at generation.
- `resolve` is a chain of steps, each filling only `None` fields and ending
  with a traits check that names the knob to move. Keep it idempotent.
- Adding a field renames every image of the kernel (the name hashes the
  knobs), so the whole kernel recompiles. Expected; just budget the time.

## Per-call rules (`variants(meta)`)

- Yield `ati.derives('<knob>', to=<literal>, when=<pred or tuple of preds>)`.
  Predicates are `ati.eq/lt/le/gt/ge('<runtime value>', <int>)` only.
- `to` is any PON literal, a string included: `to='wide'` pins the string
  (a call has no choice variables, so it is not a `VarRef` here). A rule can
  therefore switch a string knob such as a body, as long as every value builds
  through the same `FLYC_SOURCE`/`FLYC_KERNEL_NAME` and kernel ABI.
- `when` forms: one predicate; a tuple of predicates (AND, including two on
  the same value for a range); `None` (every call of the functional). An OR is
  several rules with the same knob and value, each excluding the others' calls.
- Runtime values: only names in the family's `RUNTIME_VALUES` (flash:
  `fmha_meta.py`; `hdim_qk`, `max_seqlen_q`, `max_seqlen_k`, `window_left`,
  `window_right`, `gqa_group`). Each must be an `i32` `@ati.scalar` of every
  kernel that reads it, or, like `gqa_group` (the GQA ratio, no kernel
  argument), wired to a C++ context helper (`flyc_gqa_group`); adding one adds
  no build until a rule reads it.
- Rules on the same knob must be disjoint; uncovered calls keep the
  per-functional value.
- `aot_builds` runs `runtime_rules.verify`: overlapping or non-partitioning
  rules fail generation. Run `python -m aotriton.generate` after each change.
- Each distinct override set is one more image per functional. Keep the
  count small.

## Measuring a change

1. Environment (FlyDSL JIT): `AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl tree>`,
   `FLYDSL_EXTRA_SOURCE_DIRS=<checkout>/modules/<family>/flyc`, a fresh
   `FLYDSL_RUNTIME_CACHE_DIR`, `ROCM_PATH` with `llvm/bin/ld.lld`, `ulimit -c 0`.
2. Sweep, one GPU per shard (`HIP_VISIBLE_DEVICES=<n>`). Flash's harness:
   `python modules/flash/flyc/devtools/coverage_sweep.py --arch <arch> --out_dir <d> --kernels ... --head_dims ... --seqlens ...`,
   with `--dkdv_variants '<json>'` or `--fwd_cross_exact` (gfx950) for extra
   candidates and `--contenders <json>` for a racing run. A new arch lists its
   candidate builds in `<arch>/devtools/coverage_arch.py` (copy gfx942's). A
   family without a harness copies its structure: compile, check and time passes per group, candidates
   checked against a reference before timing, JSONL records. Records are JSONL under
   `<d>/records-*.jsonl`; `pass` is `compile`/`check`/`time`.
3. Accept a rule or table entry only if it is >= 3% faster in geomean over
   the group's cells, no cell is > 3% slower, and every candidate passed
   `check`. Put the geomean and worst cell in a comment on the entry.
4. Never fit rules on racing-only data; confirm with a full run.
5. Never trade accuracy for speed in the default configuration.

## Acceptance commands

```bash
python -m pytest -q python/test                                   # rule algebra, builds, PON
python -m aotriton.flyc_compile <aot desc> --kernel_name <k> --target <arch> \
    --signature "<sig>" --build_knobs "<knobs or empty>" --out_path <p> --verify
bash .ci/build-test.sh ... -D AOTRITON_DEBUG_SKIP_TRITON_KERNELS=ON <arch> <triton wheel>
bash .ci/run-test.sh <pass> 0 flyc                                # level 0; then level 3
```

Then measure against the last release with perfmon, unforced and forced
(`docs/How To Generate Performance Database.md`).

## Silent failure modes

| symptom | cause | fix |
|---|---|---|
| a kernel edit has no effect in a JIT run | the FlyDSL disk cache key ignores vendored sources | `FLYDSL_EXTRA_SOURCE_DIRS`, or a fresh `HOME` per arm |
| a kernel edit has no effect after `ninja install` | flyc hsaco rules do not depend on `.py` files | delete flyc `*.hsaco`, `*.aks2`, `flyc_*.zip` in the build **and** install trees, or reconfigure |
| `grep` finds nothing in a `.nsv` manifest | it is NUL-separated | `tr '\0' '\n'` first |
| a GPU fault looks like a bare SIGABRT in pytest | ROCr's message is captured | rerun with `pytest -s` |
| an A/B shows a stable 5% difference between identical binaries | slot bias inside an interleaved round | alternate the order of arms, or compare same-predecessor slots |
| 1–2 images differ across rebuilds of unchanged code | builds are not bit-reproducible | treat a few differences as noise |
| a fix lowers scratch but the kernel is not faster | spills do not always cost time | choose by timing, never by scratch alone |
| `python -c 'import aotriton...'` runs old code | an installed (non-editable) `aotriton*` in the venv shadows the checkout | check `module.__file__`; editable-install or uninstall |

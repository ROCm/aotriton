# gfx1201 flyc attention: the flex_gemm model

How the gfx1201 forward, dQ and dK/dV kernels are built. The model, its
conventions and the process are gfx942's (`../gfx942/README.md`; read it
first): one GEMM template with hooks, GEMM phases rather than a GEMM loop, a
short schedule per body, traits plus a `Ctx`. This file records how gfx1201
applies it and what is different here. The rewrite replaced three hand-written
kernels with six bodies that were bitwise identical to them, with the same ISA
and the same TFLOPS, before the switch-over deleted the originals.

| Module | Holds |
|---|---|
| `flex_gemm.py` | the GEMM template: A sources, `GemmTraits`, `trait_ab`/`trait_tb`, the `gemm_*` phases, `Ctx`, the tile runners (`run_tiles`, `run_q_blocks`), `cache_tag` |
| `softmax.py` | forward hooks: `scores` (scale, bias, `mask`), `head`, `tail`, `rescale`, `dropout`, `packs`, the `reduce` slot, `epilogue` |
| `softmax_dq.py` | dQ hooks: the `reduce` slot, `scores`, `p_from_lse`, `dropout` on dP, `ds`, `store_db`, `packs` |
| `softmax_bwd.py` | dK/dV hooks in the transposed layout: `stage_rows` (LSE, Delta into LDS), `p_ds`, `packs` |
| `tensor_io.py` | flat-pointer loads and stores; accumulator and LSE stores |
| `utils.py` | device helpers: WMMA, LDS staging, apertures and the clamped address pair, transposed loads, bf16 packing, the shard reduction |
| `host.py` | the `_launch` callables, one per kernel, shared by its bodies |
| `fwd*.py`, `dq.py`, `dkdv*.py` | the bodies: traits, kernel signature, prelude, tile loop, epilogue |
| `knobs.py`, `tuning_*.py` | knob classes; policy, body selection and the dispatcher entries (flydsl-free) |

## Bodies per kernel

A kernel's bodies share its `@flyc.kernel` name and parameter list, and `host.py`'s
call interface. Its entry file (`FLYC_SOURCE` in `knobs.py`) holds the first body
and the builder that picks one; AOT reads the launch arguments from that file
alone, so a body with a different signature would break the library build.

| Kernel | Entry | Bodies | Selected by |
|---|---|---|---|
| forward `flash_attn_func_aiw_kernel` | `fwd.py` `build_fwd_module_primary` | `fwd.py` main (hd 48-256), `fwd_narrow.py` (16, 32), `fwd_sharded.py` (384, 512) | `tuning_fwd.body`: K prefetch distance 0 is narrow; more than one shard or V/O chunk is sharded; else main |
| dQ `bwd_dq_kernel` | `dq.py` `build_dq_module_primary` | `dq.py` (all, 16-512) | one body |
| dK/dV `bwd_dkdv_kernel` | `dkdv.py` `build_dkdv_module_primary` | `dkdv.py` narrow (16-160, or hd != hd_v), `dkdv_team.py` (192-512) | `tuning_dkdv.body`: the team under `split_head_dim` |

The selection reads resolved knobs, not the head dim, so a pinned knob moves a
build to the body that builds it (`k_prefetch_dist=0` at hd 128 is the narrow
body). Each body asserts against the knobs it does not build.

- **Forward main**: Q resident; K row-major, V^T by transposed loads; tile j+1's
  K and V global loads issued after the barrier that publishes tile j's, riding
  the back edge in VGPRs (a binding prefetch: gfx1201 has no global->LDS copy).
  `row_subtiles=2` (hd 80) feeds one A read to two WMMAs.
- **Forward narrow**: K at distance 0 (loaded and stored under one guard), V
  row-major and read through `DerivedA`; wide KV tiles (BLOCK_N 64/128)
  non-causal to spread the per-tile softmax cost.
- **Forward sharded**: `shards` waves share a Q tile, each contracting its
  slice of the head dim; S is summed through LDS in the `reduce` slot. V^T is
  staged in column chunks where it would not fit LDS beside K (hd 512).
- **dQ**: S^T, dP^T over the head dim, dQ^T over the tile; distance 0. Head-dim
  shards (384, 512) only add a column offset and the S + dP reduction in the
  `reduce` slot, so one body serves all head dims (gfx942 split its dQ because
  the wide schedule differs; here it does not).
- **dK/dV narrow**: one wave per 16 KV rows, K and V resident, Q/dO blocks
  streamed through LDS; Q^T and dO^T loaded transposed (`transposed_source`
  'tile') or derived from the row-major tiles ('derived').
- **dK/dV team**: 2C waves share 16 KV rows; wave r holds K (computes S) or V
  (dP) over contraction shard c, exchanges partials through private LDS slots
  (C = 1 "split": the partner's slot; C > 1 "wide": every slot, reduced), then
  accumulates its own slice of dK^T/dV^T. Split and wide differ only in the
  exchange read and the first k-step, so they are one body.

## The model on gfx1201

**WMMA, wave32.** Every GEMM is 16x16x16, v8 operands, v8f32 accumulators. An
operand lane holds A[m = lane % 16][k = 8 * (lane // 16) + j]; accumulator
element i is D[m = 8 * (lane // 16) + i][n = lane % 16]. The bodies compute the
transposes (S^T = K.Q^T, O^T += V^T.P^T, and so on) so that an accumulator is
bit for bit the next GEMM's B operand: no lane exchange between GEMMs.
gfx942's presets carry over: `trait_ab` (forward QK; dQ S, dP; dK/dV S, dP)
and `trait_tb` (forward PV; dQ dQ; dK/dV dV, dK).

**Three A sources** (`flex_gemm`):

- `RowA`: row-major in LDS, padded by 4, staged global -> VGPRs -> LDS by the
  whole block. `gemm_load` and `gemm_stage` are separate phases so a schedule
  can carry a loaded tile across the back edge; `gemm_load_stage` does both
  under one guard (distance 0).
- `TrLoadA`: A^T in LDS filled by `global_load_tr_b128`, whose 8x8 transposes
  give each wave-load a 16x16 block in operand order. The blocks are spread over
  the waves; the tail is guarded at the store.
- `DerivedA`: A^T read out of a `RowA` tile, 8 strided `ds_read_u16` per
  operand, no LDS of its own (gfx1201 has no `ds_load_tr16`).

**Flat pointers, clamped.** No buffer resources: every global address is a
64-bit uniform base plus a divergent offset (`utils.split_ptr`, so the base
stays in SGPRs), and KV rows are clamped in bounds (`utils.make_addr_pair`)
rather than predicated. `unsafe_no_kv_clamp` drops the clamp.

**The tile runner** (`flex_gemm.run_tiles`). Without a band: full tiles, then
the masked tail. With a band: full tiles first, then one masked loop over the
left run and the right run through a piecewise index: two emitted bodies, not
three (a third spills the wide builds). The order is load-bearing: full first
makes an unbounded-left window bit-identical to plain causal, which is what
lets causal types 1/2 be served as windows. Each iteration is handed its
successor through the same piecewise map, so a prefetch fetches the tile the
next iteration walks. dK/dV walks Q blocks instead (`run_q_blocks`).

**Hook slots.** Besides gfx942's hooks, a slot between a GEMM and the softmax
takes a cross-wave LDS reduction: `softmax.reduce` (forward shards: S),
`softmax_dq.reduce` (dQ shards: S + dP). Identity unless the body sets
`ctx.reduce_s` / `ctx.reduce_sdp`. The dK/dV team exchange stays in its body,
since it depends on the team's lane layout.

## Numerics

Where the bodies compute the same thing differently, it is what the
hand-written kernels did; the switch-over changed no result.

| What | Forward | dQ | dK/dV |
|---|---|---|---|
| mask point | score -> -inf before exp2 | score -> -inf | P -> 0 after exp2 |
| bf16 packing of the B operand | P rounds to nearest, ties away (`bf16_round_nonan_pack_v8`) | dS truncates (`bf16_trunc_pack_v8`) | P rounds, dS truncates |
| dropout's 1/(1-p) | with 1/l at the O store | on dP | on P and dP per element |
| `fp_mode` (softmax arithmetic) | `noninf` by default; `fast` (adds `ninf`) and `safe` | same | same |

The head-dim shards (forward 384/512, dQ 384/512) sum their partial S (and dP)
in one pairwise tree over XOR-ordered peers (`utils.reduce_s_across_shards`),
the same on every shard, so all shards of a row hold bitwise-equal S; the
hand-written kernels' rotated order left them a last bit apart at 4 shards
(`../tests/test_head_dim_slices.py`).

`noninf` is load-bearing: the kernels write -inf into masked scores and read a
+inf LSE for rows that see no key, and `ninf` once deleted the forward's KV tail
mask. f16 converts with a plain `cvt` everywhere.

Knobs kept though the policy does not pick them, all held to the fp64 tests:
forward `d_offset` (a V/O column window), `strides_constexpr` (folded strides;
dense, Sq == Sk), `unsafe_no_kv_clamp` (precondition `seqlen_k % BLOCK_N ==
0`; the prefetch past the last tile and loads that overshoot a tile stay in
bounds without the per-lane clamp); dQ `kv_prefetch_dist=1` (K, V of tile
j+1 carried in VGPRs) and `kt_lds_layout='transposed'` (K^T loaded transposed
instead of derived). Forward combinations no body builds were dropped at the
switch-over: `v_prefetch_dist=0`, a `v_lds_layout` that does not match the
prefetch distance, `row_subtiles=2` outside the main body, and K distance 0
with shards.

A bias, under varlen too, follows the BHSS contract (`include/aotriton/flash.h`,
at `attn_fwd_params::B`; Triton's and gfx950's kernels): bias and dB are
`(Z, Hq, Max_seqlen_q, Max_seqlen_k)`, Z the grid's sequence count (the batch
of a dense call), and sequence z reads `B[z, h, i, j]` with `i` and `j` local to
it. The forward, dQ (bias and dB) and dK/dV base the bias at slot z, the grid's
sequence index rather than either side's batch decode, and add no Q or K token
offset. A broadcast (1HSS, B1SS, 11SS) is a zero stride on axis 0 or 1, which
the kernels honour as is. The JIT launch glue checks the shape, dtype and
contiguous last axis, and refuses a dB whose zero stride on axis 0 or 1 is
shared by more than one sequence or head (`fmha_utils.check_score_tensor`,
shared with gfx950); a dB with all three leading strides zero is the null dB
and is never stored. `../tests/test_varlen_bias.py` holds the contract.

## Lessons from the gfx1201 rewrite

gfx942's lessons hold (emit ops in the caller's order; never hoist into the
prelude; rebuild the baseline 3x before calling an ISA diff real; NaN-fill
outputs). Added here:

- A ternary in a kernel or `@flyc.jit` body becomes `scf.if`, not `select`.
  Helpers that hold one are `@flyc.jit` and inline while tracing, so the
  branch structure (and the ISA) matches hand-written code.
- Under a run-time `if`, a method call on a local or parameter turns that name
  into branch state and the trace fails. Guarded regions call free functions
  that receive what they need (`tensor_io`, `softmax_bwd`).
- `run_tiles` must re-wrap a single carried value as a list on the way out, or
  a one-value carry (dQ at distance 0) loses its structure.
- Run-time role operands (dK/dV team): select the A tile, B pointer, strides
  and column bound per role at run time and keep the GEMM branch-free.
- Identical IR with a different ISA is a register-allocation flip or a debug
  location (source lines reach the backend), not a code change: compare
  debug-stripped IR (`devtools/isa.py diff` reports both).
- A barrier the policy never needs can still be missing: the hand-written
  dK/dV team at block_m 32 raced between a partner's slot read and the next
  sub-tile's write. The team body adds the barrier; a test pins it.

## Testing and tools

- `test_fwd_bodies.py`, `test_bwd_dq_bodies.py`, `test_bwd_dkdv_bodies.py`:
  every body over the feature cross product and every value of every kept
  knob, against fp64, outputs NaN-filled first; key-less rows with both +inf
  and finite LSE. Cases an inherited issue makes wrong are strict `xfail`
  with the reason; `test_team_race` pins the team's exchange barrier. `test_bwd_dq_launcher.py`: VarlenBits bit 18 reaches the dQ kernel
  argument (no GPU).
- `../tests/`: the arch-neutral suites, built through the dispatchers.
- `devtools/isa.py`: dump the final ISA and IR of the whole matrix through the
  dispatchers, for this tree or another (`--flyc`), and diff two dumps.
- `devtools/bench.py`: TFLOPS through the dispatcher, or one body
  (`--builder`); interleave old and new runs and take medians.

Run from `modules/flash/flyc` with `AOTRITON_FLYDSL_KERNEL_ROOT` set; `conftest.py`
turns FlyDSL's JIT cache off.

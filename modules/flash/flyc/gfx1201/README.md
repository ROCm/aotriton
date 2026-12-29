# gfx1201 flyc attention: the flex_gemm model on FlyDSL's layout API

How the gfx1201 forward, dQ and dK/dV kernels are built. The model, its
conventions and the process are gfx942's (`../gfx942/README.md`; read it
first): one GEMM template with hooks, GEMM phases rather than a GEMM loop, a
short schedule per body, traits plus a `Ctx`. This file records how gfx1201
applies it and what is different here.

Two rewrites got the kernels here, each switched over only after every body
was bitwise identical to what it replaced. The first replaced three
hand-written kernels with six `flex_gemm` bodies (same ISA, same TFLOPS). The
second (phase 4) moved those bodies' WMMA lane maps from lane arithmetic onto
FlyDSL's layout API: the same schedules and hooks, bit for bit the same
results through the dispatchers, per-build TFLOPS within about +-2.5% except
where noted below (`The layout API`).

| Module | Holds |
|---|---|
| `flex_gemm.py` | the GEMM template on the layout API: A sources, `GemmTraits`, `trait_ab`/`trait_tb`, the lane (`Lane`: the gfx120x WMMA atom, one per wave) and its coordinates (`acc_coords`, `b_coords`), the `gemm_*` phases, `store_acc`, `store_kv_grads`, `Ctx`, the tile runners (`run_tiles`, `run_q_blocks`), `cache_tag` |
| `softmax.py` | forward hooks: `scores` (scale, bias, `mask`), `head`, `tail`, `rescale` (`rescale_rows`; `skip_unit_rescale`), `dropout`, `packs`, the `reduce` slot, `epilogue`; a score's column is `ctx.s_cols` |
| `softmax_dq.py` | dQ hooks: the `reduce` slot, `scores`, `p_from_lse`, `dropout` on dP, `ds`, `store_db`, `packs` |
| `softmax_bwd.py` | dK/dV hooks in the transposed layout: `stage_rows` (LSE, Delta into LDS), `p_ds`, `packs` |
| `tensor_io.py` | flat-pointer loads and stores; the LSE store |
| `utils.py` | device helpers: LDS staging, apertures and the clamped address pair, transposed loads, bf16 packing, the shard reduction |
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

### Per-call rules

Each `tuning_*.py` has a `variants(meta)`: `ati.derives` rules that pick knobs
by the call's runtime values (`fmha_meta.RUNTIME_VALUES`: `max_seqlen_q`,
`max_seqlen_k`, `window_left`, `window_right`, `hdim_qk`, `gqa_group`), as gfx950's
forward does (`docs/flyc-kernel-tuning/`). AOT compiles one image per distinct
override set of a functional and the C++ selector picks one per call; JIT's
`tuning_<k>.plan(..., max_seqlen_q=..., ...)` applies the same rules
(`fmha_utils.plan_runtime` derives the values from a call). gfx1201's rules
are short-sequence tables: BLOCK_M (forward) and the dQ wave count by
`max_seqlen_q`, the dK/dV wave count by `max_seqlen_k`, the narrow forward's
BLOCK_N by `max_seqlen_k`; AOT builds causal on the window build, so they key
on `meta.causal`. A body-selecting knob is a target like any other.

- **Forward main**: Q resident; K row-major, V^T by transposed loads; tile j+1's
  K and V global loads issued after the barrier that publishes tile j's, riding
  the back edge in VGPRs (a binding prefetch: gfx1201 has no global->LDS copy).
  `row_subtiles=2` (hd 80) feeds one A read to two WMMAs.
- **Forward narrow**: K at distance 0 (loaded and stored under one guard), V
  row-major and read through `DerivedA`; wide KV tiles (BLOCK_N 64/128)
  non-causal to spread the per-tile softmax cost.
- **Forward sharded**: `shards` waves share a Q tile, each contracting its
  slice of the head dim; S is summed through LDS in the `reduce` slot. V^T is
  staged in column chunks where it would not fit LDS beside K (hd 512). The
  reduction's scratch aliases V^T, or K where V^T is too small for it (hd 512
  at 12 or 16 waves; then the barrier comes before the slots are written).
- **Grid order (forward)**: the launch grid is (head, Q tile, batch), head
  fastest, fixed by the C++ shim. The kernel renumbers the blocks
  (`utils.grid_q_tile`) so consecutive blocks are Q tiles of one head and
  share its K and V through the cache, when a batch entry's K and V outgrow
  the cache (`tile_fastest_kv_bytes`, a run-time test: 64 MiB). Head-fastest,
  every resident block streamed a different head's K and V from DRAM: hd 384
  and 512 were bound at ~650 GB/s (41 and 21 TFLOPS at S8192). Where K and V
  fit, head-fastest stays: it keeps causal blocks of one duration together.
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
  exchange read and the first k-step, so they are one body. `q_prefetch_dist`
  1 issues the next Q block's loads right after the barrier that publishes
  this one's (the vectors ride the back edge, like the forward's K and V).
  Its long-sequence speed is a matter of occupancy: a SIMD holds a second
  16-wave workgroup only at <= 192 VGPRs, so the policy picks the prefetch,
  `waves_per_eu` 8 (the allocation capped at 192) and the scheduler per head
  dim (`tuning_dkdv._TEAM_SCHEDULE`).

## The model on gfx1201

**WMMA, wave32.** Every GEMM is 16x16x16, v8 operands, v8f32 accumulators. An
operand lane holds A[m = lane % 16][k = 8 * (lane // 16) + j]; accumulator
element i is D[m = 8 * (lane // 16) + i][n = lane % 16]. The bodies compute the
transposes (S^T = K.Q^T, O^T += V^T.P^T, and so on) so that an accumulator is
bit for bit the next GEMM's B operand: no lane exchange between GEMMs.
gfx942's presets carry over: `trait_ab` (forward QK; dQ S, dP; dK/dV S, dP)
and `trait_tb` (forward PV; dQ dQ; dK/dV dV, dK). The code no longer spells
this map: it comes from the WMMA atom (next section).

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

**Padded head dims** (`padded_head`: the call's head dim below the rung). The
head-dim column axis is `utils.HeadCols`. Loads of Q, K, V, dO zero the
columns past the head dim; an access starting past it is clamped to
`ceil8(hdim) - 8` (in bounds under the 8xD contract) and what it reads is
zeroed or lands in output columns no store writes; a store skips a chunk past
it. A padded build should cost its masks and nothing more. Four forms each
made LLVM keep values live across the KV loop (hd 192 forward: 99 spilled
VGPRs against 12 unpadded; dQ 160: 93 against 1), and are avoided:

- a redirect `col < hdim ? col : 0` folded into the 64-bit offsets it feeds,
  the compare sunk into the loop per load: the clamp is a 32-bit `min`;
- a store guard `col < hdim`, merged with element 0 of Q's mask on the same
  column, so one column per output tile lived across the loop: the guard is
  the lane's first column against a scalar bound per tile;
- mask elements `col + j < hdim`, a lane value each: `col < hdim - j`;
- a prefetch zeroed at the load, its zeroed copy carried beside the loads in
  flight: `gemm_prefetch` loads raw and `gemm_stage(..., prefetched=True)`
  zeroes as it stores, per dword (keep, keep the low half, zero).

**The tile runner** (`flex_gemm.run_tiles`). Without a band: full tiles, then
the masked tail. With a band: full tiles first, then one masked loop over the
left run and the right run through a piecewise index: two emitted bodies, not
three (a third spills the wide builds). The order is load-bearing: full first
makes an unbounded-left window bit-identical to plain causal, which is what
lets causal types 1/2 be served as windows. Each iteration is handed its
successor through the same piecewise map, so a prefetch fetches the tile the
next iteration walks. dK/dV walks Q blocks instead (`run_q_blocks`).

**Blocks that see nothing.** A block whose visited range is empty walks no
tile and loads no resident operand: a forward or dQ Q block above the band
(bottom-right causal or a window with Sq > Sk), a dK/dV KV block no query row
sees (Sk > Sq top-left, left of a window), an empty sequence. The bodies cut
the KV regions (dK/dV: the Q-block range) before the resident loads, and gate
those loads on it (`flex_gemm.gate_live`): every lane's row falls to the
tile's first one and reads as zeros, so a block fetches one row instead of
BLOCK_M (dQ also skips LSE and Delta). The outputs keep the plain row gate:
O = 0 and LSE = +inf, dQ = 0, dK = dV = 0. A gate rather than a branch keeps
the prelude one scheduling region; the tile loops' ISA moves by a wait or a
dual-issue pairing at most. Same results bit for bit; the dead Sq > Sk cells
of the forward went from about 53% to 72-80% of attainable, dQ's from about
42% to 66-78% (hd 224: 28 -> 46%). The dK/dV mirror measured flat, most likely
because at the sweep's sizes the K and V rows it skips were served from the
cache.

**GQA head packing** (`q_heads_per_block` g; forward main body and dQ; gfx950's
`q_heads_per_wg`). At short Sq a block of BLOCK_M rows over one head idles
most of its waves and still streams all of K and V. Packed, a block serves g
consecutive query heads of one KV group, `BLOCK_M / g` rows each, and reads
each K/V tile once for all of them. BLOCK_M stays the block's rows, so the
wave count (and the registers each thread spends on the cooperative K/V
loads) does not move; the grid has `num_head_q / g` head slots and
`cdiv(max_seqlen_q, BLOCK_M / g)` Q tiles.

- Row map: wave w (dQ: Q row sub-tile w // shards) serves head slot
  `w // (waves / g)`, head-major, at rows `(w % (waves / g)) * rows_per_wave`
  of that head's row tile. The slot is wave-uniform (`readfirstlane`), so a
  head's addresses stay scalar. K and V come from the block's first head's KV
  head, which every slot shares: the host requires a GQA ratio that is a
  multiple of g (`host.check_head_packing`; the C++ grid calculator throws too).
- Every head of a block has the same rows `[start_q, start_q + BLOCK_M / g)`,
  so the KV regions (`decompose_causal_regions`), the causal/window masks and
  the dead-block gate are cut for that head-row tile, as in an unpacked build
  of `BLOCK_M / g` rows. Q, O, LSE (forward), Q, dO, LSE, Delta, dQ (dQ), the
  BHSS bias and dB rows and the dropout plane `z * Hq + h` take the wave's
  head.
- Numerics: a packed build is bit for bit the unpacked build at `BLOCK_M / g`
  (`test_head_packing`, `devtools/ab.py --pack`): each row walks the same KV
  tiles in the same order. Against the unpacked policy build at BLOCK_M it is
  the change any BLOCK_M rule is: bitwise without a band; under one, rows can
  move between the masked and the full loop.
- AOT picks packed images by the call's GQA ratio, the runtime value
  `gqa_group` (`num_head_q / num_head_k`): not a kernel argument, but an i32
  scalar the descriptions declare with a context helper (`flyc_gqa_group`) for
  the selector to read. The C++ grid calculators read `q_heads_per_block`
  from the image's knobs (absent: 1). JIT takes it from the metadata's head
  counts (`num_heads // num_kv_heads`) unless the call passes `gqa_group`.

**Hook slots.** Besides gfx942's hooks, a slot between a GEMM and the softmax
takes a cross-wave LDS reduction: `softmax.reduce` (forward shards: S),
`softmax_dq.reduce` (dQ shards: S + dP). Identity unless the body sets
`ctx.reduce_s` / `ctx.reduce_sdp`. The dK/dV team exchange stays in its body,
since it depends on the team's lane layout.

## The layout API

Every body takes its WMMA lane map from FlyDSL's gfx120x WMMA atom
(`fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem, fx.Float32))`, one atom per
wave: `flex_gemm.Lane`):

- **GEMMs**: `fx.gemm` on one atom's fragments.
- **A operand reads**: a tiled copy matched to A (`make_tiled_copy_A`) on a
  view of A's padded LDS tile, through an 8-byte copy atom (`DerivedA`: the
  same copy on the tile's transposed view, a 16-bit atom: 8 strided
  `ds_load_u16` per operand). The view is the wave's slice of the tile, its
  origin the slice's first element.
- **Lane coordinates**: `partition_C` / `partition_B` of coordinate views
  (`make_view(0, layout)`) give each accumulator value's row and column
  (`acc_coords`) and the resident B operand's (`b_coords`). The mask, bias,
  dropout, O/dQ/dK/dV stores, LSE and the dK/dV rows of P and dS read them
  (`ctx.s_cols`, `ctx.q_rows`, `ctx.l_rows`).
- **`TrLoadA`'s LDS store**: the hardware transpose of `global_load_tr_b128`
  leaves each lane holding its A operand, so the store is the A copy run
  backwards into the 16x16 block's view. Its load addresses (which row and
  8-column half each lane supplies) are layouts too (`TR_LOAD_KV`, `TR_LOAD_D`).

What stays hand-written, and why:

| Piece | Why |
|---|---|
| global loads (`utils.make_addr_pair`, `Aperture`) | flat pointers with a uniform 64-bit base, KV rows clamped in bounds, columns past the head dim zeroed per element: no copy atom clamps an address or zeroes part of a vector |
| `global_load_tr_b128` | FlyDSL has no gfx120x copy atom for it |
| `RowA` staging (`gemm_load`, `gemm_stage`, `gemm_load_stage`) | its block geometry (ceil batches, threads past the last full row, the row guard; `utils.load_geom`) has no tiled-copy form |
| the schedule (`Ctx`, `run_tiles`, `run_q_blocks`, the binding prefetch) | phases take and return SSA values; a fragment lives inside one phase |
| the shard reductions (`utils.reduce_s_across_shards`; the dK/dV team exchange) | each lane moves its own values through a private LDS slot and back (value e of lane l at e * WAVE + l): no lane map enters them, and a layout would only restate `lane * 8 + i`. The fixed summation order keeps dB and the shards' S bitwise deterministic |
| LSE and Delta loads and dK/dV's LDS staging of them | one f32 per thread, not a WMMA map |
| the sharded forward's V^T LDS store (`gemm_load_plan(..., store_by_copy=False)`) | a v8 store at the A copy's destination coordinates instead of the copy: the copy's per-block views cost 54 more spilled VGPRs at hd 512 (38 -> 92, -20%) |

**Performance against the `flex_gemm` lane-arithmetic bodies** (B2 H32 S8192
bf16, interleaved medians): within about +-2.5% per build (mean about 0),
except:

- the wide dK/dV team (hd 320-512) is 55-86% faster (hd 384: 26.8 -> 41.6
  TFLOPS; hd 512: 31.9 -> 59.4). The old team's 8-byte reads of
  8-byte-aligned padded rows were fused by LLVM into misaligned
  `ds_load_b128`; the layout copies keep `ds_load_2addr_b64`, and the spills
  at hd 512 drop.
  On a navi48-2 device whose warm runs of the old wide team miscomputed
  (83/1500 launches), the layout build gave 0/1500 in the same session.
- forward hd 512 causal is 6% slower (22.7 -> 21.3 TFLOPS): both builds sit
  at 256 VGPRs with about 45 spills, so it is register-allocation luck. Reading
  K with hand-written addresses and `fx.gemm` would give +12%; the plain
  layout form was kept because it reads better. Stage 2's grid order then
  took it to 54 TFLOPS (it was DRAM-bound, not register-bound), and at 16
  waves it spills nothing and is no faster (`tuning_fwd.py`).
- dQ hd 512 causal is about 12% faster (37.6 -> 42.3 TFLOPS).

### Pitfalls of the layout API

- **`retile` before `fx.copy`.** A copy whose source and destination value
  modes differ silently emits a v8 LDS store with no alignment attribute: a
  16-byte store on an 8-byte-aligned padded row. FlyDSL does not check it.
  `retile` the register fragment into the copy's layout (it needs a rank of 3
  or more: `flex_gemm._store_block` passes `(8, 1, 1)`).
- **Coordinates are 64-bit.** Coordinate-view arithmetic is `index`; cast back
  to `Int32` where a mask compares, or the compare is 64-bit.
- **View origins are tile origins.** Give a coordinate view the tile's origin
  as its start. An origin folded in afterwards lets LLVM hoist per-sub-tile
  values out of the loop (+17 VGPRs at hd 128 causal). Run-time operands (a
  team role's A tile, a shard's first column) are view origins too, so the
  layouts and traits stay static and the GEMM branch-free.
- **Views are the wave's slice.** A's view spans what the wave reads, not the
  whole tile: a head-dim shard's fragment of the whole tile is a 512-value
  vector at hd 512, of which it reads 128.
- **`store_by_copy` costs registers.** The A copy run backwards (one block
  view per step) is the default for `TrLoadA`; where registers are tight, the
  v8 store at the copy's coordinates is cheaper (see the table above).
- **Guarded stores call jitted free functions.** Under a run-time `if`, a
  method call on a local makes it branch state and the trace fails;
  `store_acc`, `store_kv_grads` and `softmax_dq.store_db` put the guarded part
  in a `@flyc.jit` free function.
- `fx.copy`'s LDS accesses cannot carry alias-scope metadata. gfx1201 uses
  none; do not introduce a dependency on it.
- FlyDSL 0.5.4 names its dumps `17_final_isa.s` / `16_llvm_ir.ll` (0.4.2:
  22/21); `devtools/isa.py` finds them by suffix.

## Numerics

Where the bodies compute the same thing differently, it is what the
hand-written kernels did; the switch-over changed no result.

| What | Forward | dQ | dK/dV |
|---|---|---|---|
| mask point | score -> -inf before exp2 | score -> -inf | P -> 0 after exp2 |
| bf16 packing of the B operand | P rounds to nearest, ties away (`bf16_round_nonan_pack_v8`) | dS truncates (`bf16_trunc_pack_v8`) | P rounds, dS truncates |
| dropout's 1/(1-p) | with 1/l at the O store | on dP | on P and dP per element |
| `fp_mode` (softmax arithmetic) | `noninf` by default; `fast` (adds `ninf`) and `safe` | same | same |

The head-dim shards (forward 384/512, dQ 256-512) sum their partial S (and dP)
in one pairwise tree over XOR-ordered peers (`utils.reduce_s_across_shards`),
the same on every shard, so all shards of a row hold bitwise-equal S; the
hand-written kernels' rotated order left them a last bit apart at 4 shards
(`../tests/test_head_dim_slices.py`). The adds carry no `reassoc`, the single
add of 2 shards included for dQ (`in_order_pair`): with it the backend
rewrote `(own + peer) - delta` as `(own - delta) + peer`, and dQ's two shards
disagreed on dS.

`noninf` is load-bearing: the kernels write -inf into masked scores and read a
+inf LSE for rows that see no key, and `ninf` once deleted the forward's KV tail
mask. f16 converts with a plain `cvt` everywhere.

Under `reassoc`, *where a value is defined* can change a result. LLVM's
Reassociate ranks the operands of an add chain by their definition's place in
the function (a loop-header phi below a load in the body) and pairs the
lowest-ranked first. dQ's exponent `s * c + b * log2(e) - lse2` with the bias
loaded in its tile becomes `(s * c - lse2) + b * log2(e)`, fused as
`fma(b, log2e, fma(s, c, -lse2))`; with the bias carried in from the loop header
(`bias_prefetch_dist=1`) it became `fma(s, c, fma(b, log2e, -lse2))`: the same
instructions, another rounding. The prefetch arm spells the first order out in
explicit `fma`s, which nothing reassociates (`softmax_dq.p_carried_bias`).

Knobs kept though the policy does not pick them, all held to the fp64 tests:
forward `d_offset` (a V/O column window), `strides_constexpr` (folded strides;
dense, Sq == Sk), `unsafe_no_kv_clamp` (precondition `seqlen_k % BLOCK_N ==
0`; the prefetch past the last tile and loads that overshoot a tile stay in
bounds without the per-lane clamp); dQ `kv_prefetch_dist=1` (K, V of tile
j+1 carried in VGPRs) and `kt_lds_layout='transposed'` (K^T loaded transposed
instead of derived) everywhere but hd 192, which takes both, and
`zero_dq_slack` (a padded build's K^T rows past hdim zeroed at the transposed
load, so dQ's slack columns hold 0 as under the derived K^T; off, -2.6% at hd
187); dK/dV
`q_prefetch_dist` and `waves_per_eu` where `tuning_dkdv._TEAM_SCHEDULE`
leaves them off (the prefetch is the team body's only, and moves no result:
the same loads, staged one iteration later). Forward combinations no body
builds were dropped at the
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

**The bias's memory layout: the 8xD contract, Sk as D.** A bias or dB has its
logical shape (above), a contiguous last axis, and free batch and head strides
(0 included). Its row pitch follows the 8xD input contract
(`../../../../docs/attention-kernel-numerical-error-lessons/README.md`, "The
8xD input contract", under "11. Padding") with the bias's last axis as "D",
even though a BHSS bias's last axis is a sequence: the kernels touch
`ceil8(Sk)` columns of every row (`ceil8(max_seqlen_k)` under varlen).

Why: a lane's bias values are 8 consecutive KV columns of one Q row (forward
and dQ), and dQ's dB values likewise, so the natural access is one 8-wide load
or store per group. The group holding the last live column runs to
`ceil8(Sk)`; at a tighter pitch it lands in the next row, and on the final row
it leaves the tensor. With the rule, a kernel may read a bias, and store dB
masked within the row, 8 columns at a time in every KV tile, the ragged tail
included; columns at or past Sk are read and discarded (the mask), never
written. The JIT launch glue refuses a tighter pitch with a `ValueError`
(`host._check_score_pitch`, after `fmha_utils.check_score_tensor`); a null dB
(all three leading strides zero, never stored) is exempt. The rule is
gfx1201's: `check_score_tensor` serves gfx950 too, whose kernels need no bias
pitch, and the C++ API states no pitch (`include/aotriton/flash.h`).

| Kernel | bias read | dB store |
|---|---|---|
| forward (main, narrow, sharded) | one v8 per accumulator group (8 columns of a row), in every KV tile; in a masked one a group starting at or past seqlen_k reads column 0 instead and a column past it adds 0 (`softmax.load_bias`, `add_bias`). Main body at hd 128 (`bias_pair_read`): an even tile reads its groups and the next tile's, the odd tile uses the carry (`softmax.bias_pair_read`) | - |
| dQ | the same (`softmax_dq.load_bias`); `bias_prefetch_dist=1` carries B(j+1) (at 48-128, 256-512; bitwise with distance 0, `softmax_dq.p_carried_bias`) | one v8 per group (non-temporal up to head_dim 128, `db_nontemporal`); in a masked tile a group past seqlen_k is skipped and the one holding seqlen_k is stored element by element up to it (`softmax_dq.store_db`) |
| dK/dV (narrow, team) | one `global_load_tr_b128` per Q sub-tile: a lane's 8 values are 8 Q rows at its KV column, and 8 lanes hold 8 consecutive columns, so each lane addresses 8 columns of one row and the 8x8 transpose hands every lane its column (`softmax_bwd._bias_tr`) | - |

**A row pitch that is a multiple of 4 KiB is slow.** At the contract's
minimum pitch, `ceil8(Sk)`, that is Sk a multiple of 2048: every power of two
from 2048 up, and 12288 too. In
one KV tile, every block of the forward and dQ reads (dQ: and writes) the
same 64 bytes of each of its rows, BLOCK_N 32 bf16 columns, and all blocks
walk the KV tiles nearly in step. At such a pitch all those rows share their
low 12+ address bits, and two things go wrong, both measured:

- **One memory channel.** A plain strided read of 64 bytes per row (bf16,
  every row of a `(rows, pitch)` tensor) runs at 15 GB/s at pitch 8192 and
  87 GB/s at 8200; 7 and 76 GB/s at 16384 and 16392. Giving groups of 128
  rows (a block's) different 64-byte windows restores the rate only once
  the windows span more than 256 bytes: 2, 3 or 4 windows change nothing,
  8 double it, all-distinct restore it. The channel is picked from address
  bits above the 256-byte boundary, and the rows agree on those.
- **The second half of each line is fetched again.** A tile reads half a
  128-byte line per row and the next tile reads the other half, which at a
  padded pitch is still cached: non-temporal bias loads, which keep no line,
  drop the padded hd 128 forward from 79.7 to 47.1 TFLOPS. At a pitch that
  is a multiple of 4 KiB the block's rows also share a cache set, and the
  half is gone before the next tile asks.

Q, K, V and O have no such problem (their D pitch padded by 8 or 64
elements: no gain): a tile of them is one contiguous run. dK/dV neither: its
tiles walk Q rows, so the blocks beside it read different bias columns.

What the kernel does about it, all numerics-neutral (the same values added
in the same order; only when they are read, or which block takes which tile,
moves):

- **Tile pairs** (`bias_pair_read`, forward hd 128): an even tile reads both
  halves of each line and carries the odd tile's (the second bullet). It
  costs 8 VGPRs per row sub-tile, which the other head dims cannot spare.
- **Head-fastest at an aliasing pitch** (`bias_pitch_head_fastest`, forward
  hd 160, 224, 256): where the grid would be renumbered tile-fastest, a run-
  time test of the pitch keeps it head-fastest, so the resident blocks read
  rows of different heads rather than consecutive rows of one (the first
  bullet). Elsewhere the K/V reuse the renumbering buys is worth more.

Within a block the first bullet has no numerics-neutral fix: the rows it
reads at once are fixed by its rows and the tile, and spreading them over
channels would take buffering 4+ tiles of bias per wave. Starting
each block's KV walk at a different tile would fix it (hd 128, rotated by 8
tiles per block, with the pair read: 78.3 against 83.8 padded) but changes
the online softmax's order, so it is not done. The policy tables are in
`tuning_fwd`. TFLOPS, pitch Sk / Sk + 64, FlyDSL 0.4.2, bf16 (forward B2 H32,
dQ B1 H16; S8192):

| Kernel | before | now |
|---|---|---|
| forward hd 64 | 35.0 / 55.4 | unchanged |
| forward hd 128 | 42.2 / 79.8 | 63.9 / 85.4 |
| forward hd 160 | 44.9 / 84.1 | 56.1 / 84.1 |
| forward hd 224 | 56.1 / 76.0 | 59.5 / 76.0 |
| forward hd 256 | 54.1 / 87.8 | 66.6 / 87.9 |
| dQ hd 64 | 32.6 / 33.1 | unchanged |
| dQ hd 128 | 51.0 / 61.5 | unchanged |

At S16384 and S32768 the forward's gains hold (hd 128: 41.1 -> 64.8 and
35.1 -> 51.5 at pitch Sk; hd 256: 55.9 -> 67.3 and 42.8 -> 49.7).

So a pitch padded past the multiple of 4 KiB (64 elements more) is still
faster, by the margins above.

`../tests/test_bias_pitch.py` holds the rule: a tight bias, or dB, is refused
on every kernel; a padded one (pitch `ceil8(Sk)`, NaN slack) ending at an
unmapped guard page is correct on every body and leaves dB's slack untouched.
(The 8-wide reads of a pitch that is not a multiple of 8 are not 16-byte
aligned; the global loads tolerate it, as they do for such a Q/K/V pitch.)

## Lessons from the gfx1201 rewrite

gfx942's lessons hold (emit ops in the caller's order; never hoist into the
prelude; rebuild the baseline 3x before calling an ISA diff real; NaN-fill
outputs). Added here:

- A skip branch around O pays only where the build has registers to spare
  (`skip_unit_rescale`: `O *= corr` behind one ballot, skipped when every
  lane's corr is exactly 1.0, so bit-identical). The branch splits the
  scheduling region around O: hd 128 (232 VGPRs) gains 4-9%, but the builds
  at 256 VGPRs spill more (hd 192: 12 -> 75 spilled VGPRs, -30%). With row
  sub-tiles, OR their compares and ballot once. The policy table:
  `tuning_fwd._SKIP_UNIT_RESCALE_HEAD_DIMS`.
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
- An honest `align 8` in the source does not survive LLVM: the `flex_gemm`
  team's two 8-byte LDS reads per operand were fused into one misaligned
  `ds_load_b128`. Count the LDS instructions in the ISA (`devtools/isa.py`)
  after any change to how padded rows are read.

## Testing and tools

- `test_fwd_bodies.py`, `test_bwd_dq_bodies.py`, `test_bwd_dkdv_bodies.py`:
  every body over the feature cross product and every value of every kept
  knob, against fp64, outputs NaN-filled first; key-less rows with both +inf
  and finite LSE. Cases an inherited issue makes wrong are strict `xfail`
  with the reason; `test_team_race` pins the team's exchange barrier. `test_bwd_dq_launcher.py`: VarlenBits bit 18 reaches the dQ kernel
  argument (no GPU).
- `../tests/`: the arch-neutral suites, built through the dispatchers.
- `../tests/test_bias_pitch.py`: the bias and dB layout rule above (gfx1201).
- `devtools/isa.py`: dump the final ISA and IR of the whole matrix through the
  dispatchers, for this tree or another (`--flyc`), and diff two dumps.
- `devtools/ab.py`: run the matrix (plus causal types, windows and varlen)
  through the dispatchers of this tree or another, and compare the outputs bit
  for bit. The switch-over to the layout API was 0 mismatches against the
  `flex_gemm` bodies; use it for any change claimed not to move numerics.
- `devtools/bench.py`: TFLOPS through the dispatcher, or one body
  (`--builder`); interleave old and new runs and take medians.
- `devtools/coverage_sweep.py`: gfx950's coverage sweep for these kernels.
  Per (kernel, head dim, dtype, mask, feature) and Sq x Sk cell, it checks the
  policy's build and a few one-step alternatives (`coverage_worker.alternatives`)
  against fp32, dense and packed varlen, then times them interleaved at fixed
  FLOPs. One driver per GPU (`--gpu`, `--shard`, `--lease` for gpulease); a
  faulting launch is recorded, not fatal, and a rerun resumes. The JIT disk
  cache stays on, keyed by `FLYDSL_EXTRA_SOURCE_DIRS=modules/flash/flyc` and a
  fresh `FLYDSL_RUNTIME_CACHE_DIR`. `coverage_summary.py` reports correctness
  first, then per cell the policy's TFLOPS against the best candidate, the long
  reference, and the roofline the cell's own intensity allows. Every candidate
  is planned per cell with the cell's runtime values, so the policy is the
  build the per-call rules pick there; `--before <json>` adds an earlier
  tree's policy (`{group tag: knobs}`, every knob pinned) as candidate
  `before`, timed interleaved with it, for before/after evidence.

Run from `modules/flash/flyc` with `AOTRITON_FLYDSL_KERNEL_ROOT` set; `conftest.py`
turns FlyDSL's JIT cache off.

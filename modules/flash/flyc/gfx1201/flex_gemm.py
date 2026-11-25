# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GEMM components of the gfx1201 attention kernels, and the `Ctx` a schedule drives them with.

The model is gfx942's (`gfx942/README.md`, `gfx942/flex_gemm.py`): one GEMM
template, acc += A.B on 16x16x16 WMMAs (wave32, v8 operands, v8f32
accumulators), with B a register operand passed in (resident Q, K, V, dO, or
P/dS from the previous GEMM) and the accumulator passed in or fresh. What
differs between the GEMMs is A's source, which the traits name:

- `RowA`: A row-major in LDS, [rows][width + 4], staged global -> VGPRs -> LDS
  by the whole block (gfx1201 has no global->LDS copy). `gemm_load` issues the
  global loads and `gemm_stage` writes them, so a schedule can carry the loaded
  tile across the loop's back edge (a binding prefetch); `gemm_load_stage` does
  both under one guard (distance 0). Forward QK; dQ S, dP; dK/dV S, dP.
- `TrLoadA`: A^T in LDS, [cols][rows + 4], filled by `global_load_tr_b128`,
  whose 8x8 transposes give each wave-load one 16x16 block already in operand
  order; the blocks are spread over the waves, the tail guarded at the store.
  Forward PV (V^T); dK/dV dV, dK (dO^T, Q^T tiles); dQ's K^T (knob arm).
- `DerivedA`: A^T read out of a `RowA` tile, 8 strided 16-bit reads per
  operand, no LDS of its own (no `ds_load_tr16` on gfx1201). The narrow
  forward's row-major V; dQ's K^T; dK/dV's derived transposes.

The lane map is fixed by the WMMA: an operand lane holds A[m = lane % 16][k =
8 * (lane // 16) + j], j < 8; accumulator element i is D[m = 8 * (lane // 16)
+ i][n = lane % 16]. So an accumulator is bit for bit the next GEMM's B operand
(after 16-bit packing): no lane exchange between GEMMs, ever.

`trait_ab` and `trait_tb` are the presets: contract over the head dim with A
row-major (`trait_ab`), or over the tile with A transposed (`trait_tb`). A GEMM
is frozen traits (Python values only) plus stateless phases. Phases take
explicit tile origins and run-time column axes, and never barrier: the schedule
places them and owns the barriers. The global->VGPR phases leave the address
math to the body's `fetch(row, col)` closure (flat pointers, 64-bit uniform
base plus divergent offset, KV rows clamped in bounds; `utils.make_addr_pair`).

`Ctx` holds the traits and the run-time state; `ctx.tiles` runs a body's
iteration over gfx1201's tile order (`run_tiles`).

Kernels import the `gemm_*` phases by name; everything else is called through
the module. FlyDSL's JIT cache does not see module-prefixed calls, so
`cache_tag` folds in a digest of the modules' source.
"""

import hashlib
from dataclasses import astuple, dataclass, fields

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import utils

WAVE = 32
MMA = 16        # WMMA M = N = K
LANE_K = 8      # K elements a lane holds of an operand: MMA / (WAVE / MMA)
PAD = 4         # LDS row padding (elements): 8-byte aligned rows, no swizzle
VEC = 8         # cooperative-load vector (elements): the 16-byte alignment contract


def elem_type(dtype):
    return fx.BFloat16 if dtype == 'bf16' else fx.Float16


def cache_tag(traits, *modules):
    """Every traits field, plus a digest of `modules`' source: the JIT cache hashes
    this string, but neither the traits object nor module-prefixed calls."""
    tag = '_'.join(f'{f.name}={v}' for f, v in zip(fields(traits), astuple(traits)))
    digest = hashlib.sha256()
    for m in modules:
        with open(m.__file__, 'rb') as f:
            digest.update(f.read())
    return f'{tag}_src={digest.hexdigest()[:16]}'


# ---------------------------------------------------------------- A sources

@dataclass(frozen=True)
class RowA:
    """A row-major in LDS: `rows` rows of `width` columns, padded by PAD; staged
    by `threads` threads in VEC-wide vectors (`utils.load_geom`)."""
    rows: int            # tile rows: the accumulators' rows (ab), the contraction (DerivedA)
    width: int           # columns staged per row
    lds_base: int        # elements
    threads: int

    @property
    def stride(self):
        return self.width + PAD

    @property
    def tile_elems(self):
        return self.rows * self.stride

    @property
    def geometry(self):
        """(threads per row, rows per batch, batches, needs guard)."""
        return utils.load_geom(self.width, VEC, self.threads, self.rows)


@dataclass(frozen=True)
class TrLoadA:
    """A^T in LDS: `cols` rows of `rows` columns, padded by PAD (+4 makes a 32-row
    pitch 18 dwords: 16 lanes on 16 banks); filled in 16x16 blocks by
    `global_load_tr_b128`, block t on wave t % waves."""
    rows: int            # the contraction: the tile's rows in the source tensor
    cols: int            # source columns resident: A^T's rows
    lds_base: int
    waves: int

    @property
    def stride(self):
        return self.rows + PAD

    @property
    def tile_elems(self):
        return self.cols * self.stride

    @property
    def d_blocks(self):
        return self.cols // MMA

    @property
    def blocks(self):
        return self.d_blocks * (self.rows // MMA)

    @property
    def loads(self):
        """Block loads per wave; the last may overshoot (`needs_guard`)."""
        return -(-self.blocks // self.waves)

    @property
    def needs_guard(self):
        return self.loads * self.waves != self.blocks


@dataclass(frozen=True)
class DerivedA:
    """A^T read out of the `RowA` tile `src`: one operand is 8 16-bit reads down a column."""
    src: RowA


# ---------------------------------------------------------------- gemm traits

@dataclass(frozen=True)
class GemmTraits:
    """One attention GEMM: acc[b][o] += A[o] . B[b] over `k`, o over 16-row output
    tiles, b over resident B blocks (`b_tiles`: one A read feeds each)."""
    dtype: str
    a: RowA | TrLoadA | DerivedA
    k: int               # this wave's contraction
    out: int             # this wave's accumulator rows
    b_tiles: int = 1
    read_group: int = 1  # ab: A reads issued together before their WMMAs

    @property
    def out_tiles(self):
        return self.out // MMA

    @property
    def k_steps(self):
        return self.k // MMA

    @property
    def n_acc(self):
        return self.out_tiles * self.b_tiles


def trait_ab(dtype, *, rows, width, k, lds_base, threads, b_tiles=1, read_group=1):
    """acc^T = A.B^T over `k` columns of A (a slice of its `width`): A row-major,
    staged; B resident (`b_tiles` blocks: one accumulator set each)."""
    return GemmTraits(dtype,
                      RowA(rows, width, lds_base, threads),
                      k=k,
                      out=rows,
                      b_tiles=b_tiles,
                      read_group=read_group)


def trait_tb(dtype, *, rows, cols, out, lds_base=0, waves=0, b_tiles=1, derived_from=None):
    """acc^T += A^T.B over `rows` (the tile): A^T loaded transposed, or derived
    on read from the `RowA` tile `derived_from`; B the previous GEMM's output.
    `out` of A^T's `cols` rows are this wave's."""
    if derived_from is not None:
        return GemmTraits(dtype, DerivedA(derived_from), k=rows, out=out, b_tiles=b_tiles)
    return GemmTraits(dtype, TrLoadA(rows, cols, lds_base, waves), k=rows, out=out, b_tiles=b_tiles)


def aperture(t, cols):
    """The `utils.Aperture` of A's LDS tile: placement from the traits, the
    run-time column axis `cols` (a `fmha.MaskedAxis`). No IR."""
    a = t.a.src if isinstance(t.a, DerivedA) else t.a
    if isinstance(a, TrLoadA):
        return utils.Aperture(cols, lds_base=a.lds_base, lds_stride=a.stride, vec_width=VEC)
    tpr, rpb, nb, guard = a.geometry
    return utils.Aperture(cols,
                          lds_base=a.lds_base,
                          lds_stride=a.stride,
                          vec_width=VEC,
                          threads_per_row=tpr,
                          rows_per_batch=rpb,
                          num_batches=nb,
                          needs_guard=guard)


def n_load(t):
    """Vectors one `gemm_load` returns per thread: what a prefetch carries."""
    if isinstance(t.a, TrLoadA):
        return t.a.loads
    return t.a.geometry[2]


# ---------------------------------------------------------------- B resident

def resident_packs(t, ap, fetch, rows, rows_in_tile, *, col0, klane, gates=None):
    """B packs from global for a `RowA` GEMM: per B block b (row `rows[b]`, at
    `rows_in_tile[b]` of the tile `fetch` reads), one v8 per k-step, columns
    past the head dim zeroed, a row past the end zeroed. Returns (packs[b][ks],
    in-bounds flag per block). `ap` bounds the rows (`ap.rows`) and columns.
    `gates`: per block, an `ap.rows.gate` result the caller already holds (two
    tensors on one row, or the gate needed earlier); None gates here."""
    in_bounds = []
    packs = []
    for b in range_constexpr(t.b_tiles):
        if const_expr(gates is not None):
            ok, safe = gates[b]
            row = []
            for ks in range_constexpr(t.k_steps):
                col = col0 + fx.Index(ks * MMA) + klane * LANE_K
                row.append(ap.read_v8(fetch, safe, col, ok))
            in_bounds.append(ok)
            packs.append(row)
            continue
        # Index-typed row, once per row: an i32 copy gated here would start a
        # live range early (6% at the widest causal build).
        ok, safe = ap.rows.gate(rows[b], rows_in_tile[b])
        row = []
        for ks in range_constexpr(t.k_steps):
            col = col0 + fx.Index(ks * MMA) + klane * LANE_K
            row.append(ap.read_v8(fetch, safe, col, ok))
        in_bounds.append(ok)
        packs.append(row)
    return packs, in_bounds


# ---------------------------------------------------------------- staging phases

def gemm_load_plan(t, tid=None, *, wave=None, lane=None, lane16=None, klane=None):
    """Per-thread addressing of `gemm_load` / `gemm_stage`. `RowA`: (row, column)
    of this thread's first vector, from `tid`. `TrLoadA`: a `utils.TransposedTiling`
    from `wave` and the lane split: the address each lane supplies so the
    hardware transpose lands its block in operand order (within a group of 8
    lanes the lane picks the row and the group the 8-column half), and where
    the lane's transposed result belongs."""
    a = t.a
    if isinstance(a, TrLoadA):
        return utils.TransposedTiling(d_blocks=a.d_blocks,
                                      tiles=a.blocks,
                                      loads=a.loads,
                                      needs_guard=a.needs_guard,
                                      num_waves=a.waves,
                                      d_step=MMA,
                                      kv_step=MMA,
                                      wave_id=wave,
                                      load_d_off=((lane // 8) % 2) * LANE_K,
                                      load_kv_off=(lane // 16) * LANE_K + (lane % 8),
                                      store_d_off=lane16,
                                      store_kv_off=klane * LANE_K)
    tpr = a.geometry[0]
    row = tid // tpr
    lane_in_row = tid % tpr
    return row, lane_in_row * VEC


def gemm_load(t, plan, cols, fetch, col=0):
    """Global -> VGPRs: this thread's share of A's tile, `fetch(row, col)` reading
    at the tile's origin. `RowA`: columns past the head dim zeroed; `TrLoadA`:
    column addresses made safe, not zeroed (after the transpose a lane's 8 run
    along the rows), `col` the first source column (a window offset)."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        return utils.read_transposed(ap, plan, fetch, col)
    return utils.read_batches(ap, fetch, plan[0], plan[1])


def gemm_load_unmasked(t, plan, cols, fetch, col=None):
    """`gemm_load` of a `RowA` tile without zeroing columns past the head dim
    (addresses still safe): for a tensor whose slack reaches nothing (V)."""
    ap = aperture(t, cols)
    return utils.read_batches_unmasked(ap, fetch, plan[0], plan[1] if col is None else col)


def gemm_stage(t, plan, cols, lds, vecs):
    """VGPRs -> LDS: `vecs` from `gemm_load` into A's tile, guarded where the
    tiling overshoots the tile."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        utils.publish_transposed(ap, plan, lds, vecs)
        return
    utils.publish(ap, lds, vecs, plan[0], plan[1], fx.Index(t.a.rows))


def gemm_load_stage(t, plan, cols, lds, fetch):
    """Distance 0, `RowA`: load and store under one guard (lanes past the tile
    issue no load at all)."""
    utils.stage(aperture(t, cols), lds, fetch, plan[0], plan[1], fx.Index(t.a.rows))


# ---------------------------------------------------------------- read, mma

def gemm_read_plan(t, lane16, klane):
    """Per-lane LDS coordinates of A's reads: (A row within an output tile, the
    lane's 8-element k offset). Index values; reads add the tile origins."""
    return lane16, klane * LANE_K


def gemm_read_at(t, plan, cols, lds, o, kstep, col0=0):
    """One A operand: output tile `o`, k-step `kstep`. `col0` is the wave's
    first contraction column (`RowA`) or first A^T row (`TrLoadA`, `DerivedA`)."""
    lane16, k_off = plan
    a = t.a
    ap = aperture(t, cols)
    if isinstance(a, RowA):
        col = col0 + fx.Index(kstep * MMA) + k_off
        return ap.from_lds(lds, lane16 + fx.Index(o * MMA), col)
    d = col0 + fx.Index(o * MMA) + lane16
    k0 = fx.Index(kstep * MMA) + k_off
    if isinstance(a, TrLoadA):
        # A^T[d][k]: the lane's 8 contiguous: one vector read.
        return ap.from_lds(lds, d, k0)
    # DerivedA: 8 strided reads down column d of the row-major tile.
    elems = [fx.ptr_load(lds + fx.Int32(ap.lds_index(k0 + fx.Index(j), d))) for j in range_constexpr(LANE_K)]
    return Vec.from_elements(elems, elem_type(t.dtype)).ir_value()


def _zero_accs(t):
    zero = Vec.filled(8, 0.0, fx.Float32)
    return [[fx.as_ir_value(zero) for _ in range(t.out_tiles)] for _ in range_constexpr(t.b_tiles)]


def gemm_stream(t, plan, cols, lds, b_packs, accs=None, *, col0=0):
    """acc[b][o] += A[o] . B[b] with A read from LDS as the WMMAs go; `accs` None
    starts from zero. `b_packs[b][ks]` is block b's operand at k-step ks.
    `col0`: see `gemm_read_at`. Returns accs[b][o].

    `RowA`, k-step outer: per group of `read_group` output tiles, their A reads,
    then each B block's WMMAs (one A read feeds `b_tiles`).

    `TrLoadA` / `DerivedA`, software-pipelined one step ahead: k-steps in pairs
    (the 32 rows of one ab accumulator pair, k = 2g + h); h outer, output tile,
    then g; the reads of the next (h, o) issued before this one's WMMAs."""
    accs = _zero_accs(t) if accs is None else [list(a) for a in accs]
    if isinstance(t.a, RowA):
        lane16, k_off = plan
        ap = aperture(t, cols)
        rg = t.read_group
        for ks in range_constexpr(t.k_steps):
            col = col0 + fx.Index(ks * MMA) + k_off
            for g in range_constexpr(t.out_tiles // rg):
                reads = []
                for r in range_constexpr(rg):
                    row = lane16 + fx.Index((g * rg + r) * MMA)
                    reads.append(ap.from_lds(lds, row, col))
                for b in range_constexpr(t.b_tiles):
                    for r in range_constexpr(rg):
                        o = g * rg + r
                        accs[b][o] = utils.wmma_acc(reads[r], b_packs[b][ks], accs[b][o])
        return accs
    groups = t.k_steps // 2

    def read(h, o):
        return [gemm_read_at(t, plan, cols, lds, o, 2 * g + h, col0) for g in range(groups)]

    cur = read(0, 0)
    for h in range_constexpr(2):
        for o in range_constexpr(t.out_tiles):
            nh, no = (h, o + 1) if o + 1 < t.out_tiles else (h + 1, 0)
            nxt = read(nh, no) if nh < 2 else None
            for g in range_constexpr(groups):
                for b in range_constexpr(t.b_tiles):
                    accs[b][o] = utils.wmma_acc(cur[g], b_packs[b][2 * g + h], accs[b][o])
            if const_expr(nxt is not None):
                cur = nxt
    return accs


def gemm_stream_plain(t, plan, cols, lds, b_packs, accs=None, *, col0=0):
    """`gemm_stream` of a `TrLoadA` / `DerivedA` GEMM in plain order: output tile
    outer, k-step inner, each A read right before its WMMAs, no software
    pipelining (dQ's dQ GEMM). Returns accs[b][o]."""
    accs = _zero_accs(t) if accs is None else [list(a) for a in accs]
    for o in range_constexpr(t.out_tiles):
        for ks in range_constexpr(t.k_steps):
            a = gemm_read_at(t, plan, cols, lds, o, ks, col0)
            for b in range_constexpr(t.b_tiles):
                accs[b][o] = utils.wmma_acc(a, b_packs[b][ks], accs[b][o])
    return accs


# ---------------------------------------------------------------- Ctx

class Ctx:
    """One kernel's trace-time state: frozen traits, plus the run-time values its
    phases and hooks pass around. `carried` names the values that cross the
    tile loop's back edge, in iter-arg order; a tuple of names crosses
    interleaved, element by element (per-row m and l: m0, l0, m1, l1).
    `carry`/`restore` move them through the loop's iter args."""

    def __init__(self, traits, carried):
        self.traits = traits
        self.carried = carried
        self._sizes = None

    def _groups(self):
        for entry in self.carried:
            yield entry if isinstance(entry, tuple) else (entry,)

    def carry(self):
        out = []
        sizes = []
        for names in self._groups():
            if len(names) > 1:
                cols = [getattr(self, n) for n in names]
                for vals in zip(*cols):
                    out.extend(vals)
                sizes.append(len(cols[0]))
                continue
            v = getattr(self, names[0])
            if isinstance(v, list) and v and isinstance(v[0], list):
                for row in v:
                    out.extend(row)
                sizes.append(tuple(len(row) for row in v))
            elif isinstance(v, list):
                out.extend(v)
                sizes.append(len(v))
            else:
                out.append(v)
                sizes.append(None)
        self._sizes = sizes
        return out

    def restore(self, values):
        values = _as_list(values)
        i = 0
        for names, n in zip(self._groups(), self._sizes):
            if len(names) > 1:
                for k, name in enumerate(names):
                    setattr(self, name, [values[i + len(names) * e + k] for e in range(n)])
                i += len(names) * n
            elif n is None:
                setattr(self, names[0], values[i])
                i += 1
            elif isinstance(n, tuple):
                rows = []
                for k in n:
                    rows.append(values[i:i + k])
                    i += k
                setattr(self, names[0], rows)
            else:
                setattr(self, names[0], values[i:i + n])
                i += n
        return self

    def tiles(self, iteration, regions, block_n):
        """Run `iteration(kv_start, masked, kv_next)` over `regions`' tiles in
        gfx1201's order (`run_tiles`), carrying `carried`."""
        self.restore(run_tiles(self, iteration, regions, block_n))

    def first_tile(self, load, live, init):
        """`load()` (the first tile's prefetch, a list of vectors) if `live`
        (an Index 0 or 1), else `init`: a 0-or-1-trip loop, since FlyDSL's
        dynamic `if` merges scalars only. Returns the vectors."""
        return first_tile(load, live, init)


def _as_list(x):
    # A loop carrying one value yields it bare.
    return list(x) if isinstance(x, (list, tuple)) else [x]


class KvRegions:
    """Where a Q block's KV tiles lie, as the tile runner walks them.

    `tail(full_end, upper)`: no band; full tiles [0, full_end), then the ragged
    tail [full_end, upper) masked. `band(r, n_masked)`: a causal or windowed
    band (`fmha.decompose_causal_regions`' result `r`): left-masked, full and
    right-masked runs. Fields are run-time values; `banded` is not."""

    def __init__(self, banded, **values):
        self.banded = banded
        for k, v in values.items():
            setattr(self, k, v)

    @classmethod
    def tail(cls, full_end, upper):
        return cls(False, full_end=full_end, upper=upper)

    @classmethod
    def band(cls, r, n_masked):
        return cls(True,
                   n_left=r.n_left,
                   n_full=r.n_full,
                   n_right=r.n_right,
                   left_col0=r.left_col0,
                   full_col0=r.full_col0,
                   right_col0=r.right_col0,
                   masked_col0=r.masked_col0,
                   n_masked=n_masked)


def _step(ctx, iteration, kv_start, carried, masked, kv_next):
    ctx.restore(carried)
    iteration(kv_start, masked, kv_next)
    return ctx.carry()


@flyc.jit
def run_tiles(ctx, iteration, rg, block_n):
    """The tile loops. Without a band: full tiles, then the masked tail; the
    iteration derives the next tile as kv_start + block_n (`kv_next` None).

    With one: full tiles first, then one masked loop over the left run and the
    right run through a piecewise index. Two emitted bodies, not three (one
    more copy spills the wide builds). The order is load-bearing: full first
    makes an unbounded-left window bit-identical to plain causal (the left run
    is empty and the order collapses to full-then-tail), which is what licensed
    serving causal types 1/2 as windows. Each iteration is handed its successor
    explicitly, through the same piecewise map, so the prefetch fetches the
    tile the next iteration walks."""
    init = ctx.carry()
    if const_expr(rg.banded):
        bn = fx.Int32(block_n)
        res0 = init
        for kv_start, carried in range(fx.Index(rg.full_col0),
                                       fx.Index(rg.full_col0 + rg.n_full * bn),
                                       block_n,
                                       init=init):
            # The last full tile's successor is the first masked one, adjacent
            # only when the left run is empty.
            nxt = fx.Index(fx.Int32(kv_start) + bn
                           if fx.Int32(kv_start) + bn < rg.full_col0 + rg.n_full * bn
                           else rg.masked_col0)
            res0 = yield _step(ctx, iteration, kv_start, carried, False, nxt)

        def masked_col(i_idx):
            """Tile column of masked iteration i: the left run, then the right."""
            i = fx.Int32(i_idx)
            return rg.left_col0 + i * bn if i < rg.n_left else rg.right_col0 + (i - rg.n_left) * bn

        res1 = res0
        for mi, carried in range(fx.Index(0), rg.n_masked, 1, init=_as_list(res0)):
            res1 = yield _step(ctx,
                               iteration,
                               fx.Index(masked_col(mi)),
                               carried,
                               True,
                               fx.Index(masked_col(fx.Int32(mi) + fx.Int32(1))))
        return _as_list(res1)
    res0 = init
    for kv_start, carried in range(fx.Index(0), rg.full_end, block_n, init=init):
        res0 = yield _step(ctx, iteration, kv_start, carried, False, None)
    res1 = res0
    for kv_start, carried in range(rg.full_end, rg.upper, block_n, init=_as_list(res0)):
        res1 = yield _step(ctx, iteration, kv_start, carried, True, None)
    return _as_list(res1)


@flyc.jit
def first_tile(load, live, init):
    out = init
    for _, _args in range(fx.Index(0), live, 1, init=init):
        out = yield load()
    return _as_list(out)


# ---------------------------------------------------------------- dK/dV phases
#
# The dK/dV bodies hold a KV tile and stream Q blocks past it, and walk each Q
# block one 16-row sub-tile at a time: S and dP of one sub-tile (one output
# tile of a `RowA` GEMM at a row origin), then its dV and dK (one k-step of a
# tb GEMM). Under a team the wave's operands depend on its run-time role and
# shard: an LDS offset to the role's A tile, a first k-step, a first output
# tile. Run-time values, so arguments, never traits.


def resident_row(t, ap, fetch, ok, safe, *, klane, kstep0=None):
    """B packs of one resident row for a `RowA` GEMM, one v8 per k-step: (`ok`,
    `safe`) from `ap.rows.gate` (taken once per row, before any column),
    columns past the head dim zeroed. `kstep0`: the first k-step, an Int32
    (a contraction shard's), or None for 0, which keeps the columns constant."""
    packs = []
    for ks in range_constexpr(t.k_steps):
        if kstep0 is None:
            col = fx.Index(ks * MMA) + klane * LANE_K
        else:
            col = fx.Index((kstep0 + fx.Int32(ks)) * fx.Int32(MMA)) + klane * LANE_K
        packs.append(ap.read_v8(fetch, safe, col, ok))
    return packs


def gemm_ab_tile(t, plan, cols, lds, b_packs, acc=None, *, row0, klane, kstep0=None, lds_off=None):
    """One 16-row output tile of a `RowA` GEMM: acc += A[row0 + lane16][k] . B
    over `t.k_steps`, k-step outer; `acc` None starts from zero. `kstep0`: see
    `resident_row`. `lds_off`: a run-time element offset to another tile of
    the same placement (a role's A tile), added to every read's index."""
    lane16, _ = plan
    ap = aperture(t, cols)
    v4 = Vec.make_type(4, ap.cols.elem_dtype)
    acc = fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) if acc is None else acc
    for ks in range_constexpr(t.k_steps):
        row = fx.Index(row0) + lane16
        if kstep0 is None:
            col = fx.Index(ks * MMA) + klane * LANE_K
        else:
            col = fx.Index((kstep0 + fx.Int32(ks)) * fx.Int32(MMA)) + klane * LANE_K
        idx = ap.lds_index(row, col)
        if lds_off is not None:
            idx = idx + lds_off
        acc = utils.wmma_acc(utils.lds_load_v8(lds, idx, v4), b_packs[ks], acc)
    return acc


def gemm_tb_step(t, plan, cols, lds, b_pack, accs, *, tile0, k0, klane):
    """One k-step of a `TrLoadA` / `DerivedA` GEMM: acc[o] += A^T[d][k0 + k] . B
    for each output tile o, d = 16 (tile0 + o) + lane16. `tile0`: the wave's
    first output tile, an Int32 (a team member's slice of the head dim); `k0`:
    the k-step's first A^T column (the Q sub-tile's row), a Python int."""
    lane16, _ = plan
    a = t.a
    ap = aperture(t, cols)
    q0 = fx.Index(k0) + klane * LANE_K
    out = list(accs)
    for o in range_constexpr(t.out_tiles):
        d = fx.Index((fx.Int32(o) + tile0) * fx.Int32(MMA)) + lane16
        if isinstance(a, TrLoadA):
            a_op = ap.from_lds(lds, d, q0)
        else:
            elems = [fx.ptr_load(lds + fx.Int32(ap.lds_index(q0 + fx.Index(j), d))) for j in range_constexpr(LANE_K)]
            a_op = Vec.from_elements(elems, elem_type(t.dtype)).ir_value()
        out[o] = utils.wmma_acc(a_op, b_pack, out[o])
    return out


def _block_step(ctx, iteration, it, carried, per_group):
    ctx.restore(carried)
    it_i32 = fx.Int32(it)
    group = it_i32 // per_group
    iteration(group, it_i32 - group * per_group)
    return ctx.carry()


@flyc.jit
def run_q_blocks(ctx, iteration, total, per_group):
    """The dK/dV loop: `total` iterations over Q blocks with the query heads of
    a GQA group folded into the index (`it -> (it // per_group, it %
    per_group)`, Int32s, handed to `iteration(group, block)`), every one
    masked: one emitted body. Carries `ctx.carried`; returns the values."""
    init = ctx.carry()
    res = init
    for it, carried in range(fx.Index(0), fx.Index(total), 1, init=init):
        res = yield _block_step(ctx, iteration, it, carried, per_group)
    return _as_list(res)

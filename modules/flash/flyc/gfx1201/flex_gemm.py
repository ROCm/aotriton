# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GEMM components of the gfx1201 attention kernels on FlyDSL's layout API,
and the `Ctx` a schedule drives them with.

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

The lane maps come from the gfx120x WMMA atom (FlyDSL's `GFX120X/MmaAtom.cpp`),
through a tiled MMA of one atom per wave (`Lane`):

- A's LDS tile is a view with its padded layout, its origin at the wave's
  slice; the operand reads are a tiled copy matched to A (`make_tiled_copy_A`),
  and the WMMAs are `fx.gemm` on one atom's fragments. `DerivedA` is the same
  copy on a transposed view (column stride 1, row stride the tile's pitch),
  with a 16-bit copy atom.
- Per-lane coordinates of the accumulators (`acc_coords`) and of the resident
  B operand (`b_coords`) are `partition_C` / `partition_B` of coordinate
  views, `make_view(0, layout)`.
- `TrLoadA`'s LDS store is a tiled copy matched to A on one 16x16 block: the
  hardware transpose leaves each lane holding its A operand, so publishing it
  is the inverse of the operand read. Its load addresses (which row and
  8-column half each lane supplies) are layouts too (`TR_LOAD_KV`, `TR_LOAD_D`).

An accumulator is bit for bit the next GEMM's B operand (after 16-bit
packing): no lane exchange between GEMMs, ever.

What stays hand-written, and why:

- The schedule: which reads go with which WMMAs, in what order, and the
  values that cross the loop's back edge. Phases take and return SSA values
  (`v8` lists), so `Ctx`, `run_tiles` and the binding prefetch are plain
  Python; a fragment lives only inside one phase.
- Global memory: flat pointers with a 64-bit uniform base, KV rows clamped in
  bounds and head-dim columns zeroed per element (`utils.make_addr_pair`,
  `Aperture`). No copy atom clamps an address or zeroes part of a vector.
- `global_load_tr_b128`: FlyDSL has no copy atom for it on gfx120x.
- `RowA` staging (`gemm_load`, `gemm_stage`): its block geometry (ceil
  batches, threads past the last full row, the row guard; `utils.load_geom`)
  has no tiled-copy form, and its global side is the clamped fetch above.

`trait_ab` and `trait_tb` are the presets: contract over the head dim with A
row-major (`trait_ab`), or over the tile with A transposed (`trait_tb`). A GEMM
is frozen traits (Python values only) plus stateless phases. Phases take
explicit tile origins and run-time column axes, and never barrier: the schedule
places them and owns the barriers. The global->VGPR phases leave the address
math to the body's `fetch(row, col)` closure.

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

import flyc_polyfill as common_utils

from . import utils

WAVE = 32
MMA = 16        # WMMA M = N = K
LANE_K = 8      # K elements a lane holds of an operand: MMA / (WAVE / MMA)
PAD = 4         # LDS row padding (elements): 8-byte aligned rows, no swizzle
VEC = 8         # cooperative-load vector (elements): the 16-byte alignment contract
LDS_BYTES = 65536  # LDS a workgroup may allocate on gfx120x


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


# ---------------------------------------------------------------- lanes

# Where each lane's `global_load_tr_b128` address points inside a 16(kv) x
# 16(d) block, lane -> kv and lane -> d: within a group of 8 lanes the lane
# picks the kv row, the group's parity the 8-column d half, the upper 16 lanes
# the second 8 kv rows. The hardware's 8x8 transposes then leave each lane
# with its A operand (A = V^T, m = d, k = kv).
TR_LOAD_KV = ((8, 2, 2), (1, 0, 8))
TR_LOAD_D = ((8, 2, 2), (0, 8, 0))


class Lane:
    """One lane of a wave's tiled MMA: the gfx120x WMMA atom (16x16x16, f32
    accumulator), alone. The schedule places the waves (a wave owns its rows),
    so the tiled MMA is per wave and the slice is by lane."""

    def __init__(self, dtype, lane):
        self.elem = elem_type(dtype)
        self.atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, self.elem, fx.Float32))
        self.mma = fx.make_tiled_mma(self.atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        self.lane = lane
        self.thr = self.mma.thr_slice(lane)


def _coord(tensor, crd):
    return fx.Index(fx.get_scalar(tensor[crd]))


def acc_coords(t, lanes, b, origin=0):
    """This lane's accumulator values of B block b, as A rows of the wave's
    output tile (t.out rows of A by 16 * t.b_tiles rows of B) offset by
    `origin`: m[o][r] for value r of output tile o (an S^T row is a KV column,
    an O^T row a head-dim column). Values of `origin`'s type (Index for an
    int; the layout arithmetic is 64-bit, so an Int32 origin is cast back, or
    the masks compare in 64 bits).

    The origin is the coordinate view's iterator, so the lane's part joins it
    before each value's constant: (kv + lane part) + r, one add per value.
    Adding kv to origin-0 coordinates instead leaves lane part + r
    loop-invariant, and LLVM hoists all of them out of the tile loop (16
    VGPRs per row sub-tile live across it: +17 VGPRs at hd 128 causal).
    Emitted where called."""
    shape = (t.out, MMA * t.b_tiles)
    rows = lanes.thr.partition_C(fx.make_view(origin, fx.make_layout(shape, (1, 0))))
    cast = fx.Index if isinstance(origin, int) else type(origin)
    return [[cast(fx.get_scalar(rows[(r, o, b)])) for r in range_constexpr(8)] for o in range_constexpr(t.out_tiles)]


def b_coords(t, lanes):
    """Coordinates of this lane's resident B operand (16 * t.b_tiles rows by
    t.k contraction columns): (n[b], k[ks]), the row of block b and the first
    of the lane's 8 columns at k-step ks. Index values."""
    shape = (MMA * t.b_tiles, t.k)
    rows = lanes.thr.partition_B(fx.make_view(0, fx.make_layout(shape, (1, 0))))
    cols = lanes.thr.partition_B(fx.make_view(0, fx.make_layout(shape, (0, 1))))
    n = [_coord(rows, (0, b, 0)) for b in range_constexpr(t.b_tiles)]
    k = [_coord(cols, (0, 0, ks)) for ks in range_constexpr(t.k_steps)]
    return n, k


# ---------------------------------------------------------------- B resident

def gate_live(gate, live):
    """A row gate `(ok, safe)` (`ap.rows.gate`) narrowed to a block that is
    `live`, a uniform run-time flag: where it is false (a block that sees no
    key, or no query) every row reads as out of bounds, zeroed, and its address
    falls to the tile's first row. Loads that nothing will use then fetch one
    row per tile instead of all of them; the outputs the block owes are written
    under the plain gate."""
    ok, safe = gate
    return ok & live, fx.Index(live.select(safe, fx.Index(0)))


def resident_packs(t, ap, fetch, rows, rows_in_tile, k_cols, *, col0, gates=None, live=None):
    """B packs from global for a `RowA` GEMM, the lane's columns from
    `b_coords` (`k_cols[ks]`): per B block b (row `rows[b]`, at
    `rows_in_tile[b]` of the tile `fetch` reads), one v8 per k-step, columns
    past the head dim zeroed, a row past the end zeroed. Returns (packs[b][ks], in-bounds
    flag per block). `gates`: per block, an `ap.rows.gate` result the caller
    already holds (two tensors on one row: dQ's Q and dO); None gates here.
    `live`: None, or a uniform run-time flag that gates the loads off
    (`gate_live`); the in-bounds flags returned are the plain gate's."""
    in_bounds = []
    packs = []
    for b in range_constexpr(t.b_tiles):
        if const_expr(gates is not None):
            ok, safe = gates[b]
        else:
            ok, safe = ap.rows.gate(rows[b], rows_in_tile[b])
        load_ok, load_safe = ok, safe
        if const_expr(live is not None):
            load_ok, load_safe = gate_live((ok, safe), live)
        row = []
        for ks in range_constexpr(t.k_steps):
            row.append(ap.read_v8(fetch, load_safe, col0 + k_cols[ks], load_ok))
        in_bounds.append(ok)
        packs.append(row)
    return packs, in_bounds


# ---------------------------------------------------------------- A in LDS

def _a_view(t, lds, col0):
    """A's LDS tile as a view of the wave's A (`t.out` rows by `t.k` columns),
    its origin at `col0`: the wave's first contraction column (`RowA`) or
    first A row (`TrLoadA`, `DerivedA`). `DerivedA` is the source tile
    transposed. The view is the wave's slice, not the whole tile (they
    differ under head-dim shards): A's fragment spans the view, and a shard's
    fragment of the whole tile is a 512-value vector at hd 512, of which it
    reads 128."""
    a = t.a
    if isinstance(a, RowA):
        layout = fx.make_layout((t.out, t.k), (a.stride, 1))
        return fx.make_view(lds + fx.Int32(fx.Index(a.lds_base) + fx.Index(col0)), layout)
    if isinstance(a, TrLoadA):
        layout = fx.make_layout((t.out, t.k), (a.stride, 1))
        return fx.make_view(lds + fx.Int32(fx.Index(a.lds_base) + fx.Index(col0) * a.stride), layout)
    src = a.src
    layout = fx.make_layout((t.out, t.k), (1, src.stride))
    return fx.make_view(lds + fx.Int32(fx.Index(src.lds_base) + fx.Index(col0)), layout)


class ReadPlan:
    """A's operand reads for one lane: the tiled copy matched to A. 64-bit
    accesses (two per operand: a padded row is only 8-byte aligned), or 16-bit
    ones for `DerivedA`, whose operand runs down a column."""

    def __init__(self, t, lanes):
        bits = 16 if isinstance(t.a, DerivedA) else 64
        self.lanes = lanes
        self.copy_atom = fx.make_copy_atom(fx.UniversalCopy(bits), lanes.elem)
        self.copy = fx.make_tiled_copy_A(self.copy_atom, lanes.mma).get_slice(lanes.lane)


def gemm_read_plan(t, lanes):
    return ReadPlan(t, lanes)


class _Operands:
    """A's fragment over the view, and the source partition its reads copy
    from: `read(o, ks)` issues one operand's reads, `a(o, ks)` is that
    operand (fragments are promoted to SSA by FlyDSL's passes)."""

    def __init__(self, t, plan, lds, col0):
        view = _a_view(t, lds, col0)
        self.plan = plan
        self.src = plan.copy.partition_S(view)
        self.frag = plan.lanes.thr.make_fragment_A(view)
        self.dst = plan.copy.retile(self.frag)

    def read(self, o, ks):
        fx.copy(self.plan.copy_atom, self.src[None, o, ks], self.dst[None, o, ks])

    def a(self, o, ks):
        return self.frag[None, o, ks]


def _fragment(value, n, dtype):
    frag = fx.make_rmem_tensor(n, dtype)
    frag.store(Vec(value))
    return frag


def mma(lanes, a, b_v8, acc):
    """acc + A.B on the atom: `a` an A fragment, `b_v8` and `acc` SSA values;
    returns the accumulator as an SSA value."""
    b = _fragment(b_v8, 8, lanes.elem)
    d = _fragment(acc, 8, fx.Float32)
    fx.gemm(lanes.atom, d, a, b, d)
    return d.load().ir_value()


def _zero_accs(t):
    zero = Vec.filled(8, 0.0, fx.Float32)
    return [[fx.as_ir_value(zero) for _ in range(t.out_tiles)] for _ in range_constexpr(t.b_tiles)]


def gemm_stream(t, plan, cols, lds, b_packs, accs=None, *, col0=0):
    """acc[b][o] += A[o] . B[b], A read
    from LDS as the WMMAs go; `accs` None starts from zero. `cols` is unused
    (the view carries A's placement). Returns accs[b][o].

    `RowA`, k-step outer: per group of `read_group` output tiles, their A
    reads, then each B block's WMMAs. `TrLoadA` / `DerivedA`, software
    pipelined one step ahead: k-steps in pairs (k = 2g + h), h outer, output
    tile, then g; the reads of the next (h, o) issued before this one's WMMAs."""
    accs = _zero_accs(t) if accs is None else [list(a) for a in accs]
    ops = _Operands(t, plan, lds, col0)
    lanes = plan.lanes
    if isinstance(t.a, RowA):
        rg = t.read_group
        for ks in range_constexpr(t.k_steps):
            for g in range_constexpr(t.out_tiles // rg):
                for r in range_constexpr(rg):
                    ops.read(g * rg + r, ks)
                for b in range_constexpr(t.b_tiles):
                    for r in range_constexpr(rg):
                        o = g * rg + r
                        accs[b][o] = mma(lanes, ops.a(o, ks), b_packs[b][ks], accs[b][o])
        return accs
    groups = t.k_steps // 2

    def read(h, o):
        for g in range(groups):
            ops.read(o, 2 * g + h)

    read(0, 0)
    for h in range_constexpr(2):
        for o in range_constexpr(t.out_tiles):
            nh, no = (h, o + 1) if o + 1 < t.out_tiles else (h + 1, 0)
            if const_expr(nh < 2):
                read(nh, no)
            for g in range_constexpr(groups):
                for b in range_constexpr(t.b_tiles):
                    accs[b][o] = mma(lanes, ops.a(o, 2 * g + h), b_packs[b][2 * g + h], accs[b][o])
    return accs


def gemm_stream_plain(t, plan, cols, lds, b_packs, accs=None, *, col0=0):
    """A `TrLoadA` / `DerivedA` GEMM in plain
    order, output tile outer, k-step inner, each A read right before its WMMAs,
    no software pipelining (dQ's dQ GEMM). Returns accs[b][o]."""
    accs = _zero_accs(t) if accs is None else [list(a) for a in accs]
    ops = _Operands(t, plan, lds, col0)
    lanes = plan.lanes
    for o in range_constexpr(t.out_tiles):
        for ks in range_constexpr(t.k_steps):
            ops.read(o, ks)
            for b in range_constexpr(t.b_tiles):
                accs[b][o] = mma(lanes, ops.a(o, ks), b_packs[b][ks], accs[b][o])
    return accs


# ---------------------------------------------------------------- staging

class TrLoadPlan:
    """`TrLoadA`'s staging for one lane: which 16x16 block a wave loads on
    each step (`utils.TransposedTiling`, hand-written: a schedule decision),
    the lane's load address in it (`TR_LOAD_KV`, `TR_LOAD_D`), and the store of its result,
    a tiled copy matched to A on the block.

    `store_by_copy` False keeps the copy's placement but not the copy: the
    lane's (d, kv) in the block are the A copy's destination coordinates
    (`_store_coords`), and `gemm_stage` writes the v8 there with
    `utils.publish_transposed`. The sharded forward at hd 512 needs it: the
    copy's stores, one block view per step, cost it 54 more spilled VGPRs
    (38 -> 92, -20% TFLOPS); its own address arithmetic does not."""

    def __init__(self, t, lanes, wave, store_by_copy=True):
        a = t.a
        kv, d = _tr_load_coords(lanes.lane)
        self.tiling = utils.TransposedTiling(d_blocks=a.d_blocks,
                                             tiles=a.blocks,
                                             loads=a.loads,
                                             needs_guard=a.needs_guard,
                                             num_waves=a.waves,
                                             d_step=MMA,
                                             kv_step=MMA,
                                             wave_id=wave,
                                             load_d_off=d,
                                             load_kv_off=kv,
                                             store_d_off=None,
                                             store_kv_off=None)
        self.lanes = lanes
        self.copy_atom = fx.make_copy_atom(fx.UniversalCopy64b(), lanes.elem)
        self.copy = fx.make_tiled_copy_A(self.copy_atom, lanes.mma).get_slice(lanes.lane)
        self.store_by_copy = store_by_copy
        if not store_by_copy:
            self.tiling.store_d_off, self.tiling.store_kv_off = _store_coords(self.copy)


def _store_coords(copy):
    """(d, kv) of the lane's first value in a 16x16 block, as the A copy's
    destination partition places it (its 8 run along kv)."""
    shape = (MMA, MMA)
    d = copy.partition_D(fx.make_view(0, fx.make_layout(shape, (1, 0))))
    kv = copy.partition_D(fx.make_view(0, fx.make_layout(shape, (0, 1))))
    return _coord(d, 0), _coord(kv, 0)


def _tr_load_coords(lane):
    """(kv, d) of the lane's transposed-load address in its block."""
    kv = fx.make_view(0, fx.make_layout(*TR_LOAD_KV))
    d = fx.make_view(0, fx.make_layout(*TR_LOAD_D))
    return _coord(kv, lane), _coord(d, lane)


def gemm_load_plan(t, tid=None, *, lanes=None, wave=None, store_by_copy=True):
    """`RowA`: (row, column) of this thread's first vector, from `tid`
    (`RowA.geometry`). `TrLoadA`: a `TrLoadPlan` (`store_by_copy`: see
    there)."""
    a = t.a
    if isinstance(a, TrLoadA):
        return TrLoadPlan(t, lanes, wave, store_by_copy)
    tpr = a.geometry[0]
    return tid // tpr, (tid % tpr) * VEC


def gemm_load(t, plan, cols, fetch, col=0):
    """Global -> VGPRs: this thread's share of A's tile, `fetch(row, col)` reading
    at the tile's origin. `RowA`: columns past the head dim zeroed; `TrLoadA`:
    column addresses made safe, not zeroed (after the transpose a lane's 8 run
    along the rows), `col` the first source column (a window offset)."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        return utils.read_transposed(ap, plan.tiling, fetch, col)
    return utils.read_batches(ap, fetch, plan[0], plan[1])


def gemm_prefetch(t, plan, cols, fetch, col=0):
    """`gemm_load` for vectors that cross the back edge (a binding prefetch):
    `RowA` columns past the head dim are not zeroed here but where they are
    stored, `gemm_stage(..., prefetched=True)`. Zeroed at the load, the loop
    carried the zeroed copies and the loads in flight beside them: 45 more
    spilled VGPRs at hd 512 (the sharded forward's K). `TrLoadA`: `gemm_load`."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        return utils.read_transposed(ap, plan.tiling, fetch, col)
    return utils.read_batches_unmasked(ap, fetch, plan[0], plan[1])


def gemm_zero_rows(t, plan, cols, vecs):
    """`TrLoadA`: `gemm_load`'s vectors with those of A^T rows (source columns)
    at or past `cols`' extent zeroed. A lane's v8 runs along the tile at one
    A^T row (`_store_coords`), so it is one compare per block and a whole-vector
    select, its lane mask loop-invariant."""
    if not cols.active:
        return vecs
    d_lane, _ = _store_coords(plan.copy)
    zeros = Vec.filled(8, 0.0, plan.lanes.elem)
    out = []
    for step in range_constexpr(len(vecs)):
        d0, _ = plan.tiling.origin(step)
        out.append(fx.as_ir_value(cols.valid(d0 + d_lane).select(Vec(vecs[step]), zeros)))
    return out


def gemm_stage(t, plan, cols, lds, vecs, *, prefetched=False):
    """VGPRs -> LDS, guarded where the tiling overshoots the tile. `TrLoadA`:
    each block's v8 is the lane's A operand, so the store is the A copy run
    backwards, into the block's view (or, without `store_by_copy`, a v8
    store at the copy's coordinates). `prefetched`: `vecs` came from
    `gemm_prefetch`, and `RowA` columns past the head dim are zeroed as they
    are stored."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        if plan.store_by_copy:
            _publish_blocks(t, plan, lds, vecs)
        else:
            utils.publish_transposed(ap, plan.tiling, lds, vecs)
        return
    utils.publish(ap, lds, vecs, plan[0], plan[1], fx.Index(t.a.rows), zero_slack=prefetched)


@flyc.jit
def _publish_blocks(t, plan, lds, vecs):
    tiling = plan.tiling
    for step in range_constexpr(tiling.loads):
        if const_expr(tiling.overshoots(step)):
            if tiling.tile(step) < fx.Index(tiling.tiles):
                _store_block(t, plan, lds, vecs[step], step)
        else:
            _store_block(t, plan, lds, vecs[step], step)


def _store_block(t, plan, lds, vec, step):
    a = t.a
    d0, kv0 = plan.tiling.origin(step)
    block = fx.make_view(lds + fx.Int32(fx.Index(a.lds_base) + d0 * a.stride + kv0),
                         fx.make_layout((MMA, MMA), (a.stride, 1)))
    # One atom's A fragment, (8, 1, 1): `retile` takes a (value, rest...) shape.
    src = _fragment(vec, (8, 1, 1), plan.lanes.elem)
    fx.copy(plan.copy_atom, plan.copy.retile(src), plan.copy.partition_D(block))


def gemm_load_unmasked(t, plan, cols, fetch, col=None):
    """`gemm_load` of a `RowA` tile without zeroing columns past the head dim
    (addresses still safe): for a tensor whose slack reaches nothing (V)."""
    ap = aperture(t, cols)
    return utils.read_batches_unmasked(ap, fetch, plan[0], plan[1] if col is None else col)


def gemm_load_stage(t, plan, cols, lds, fetch):
    """Distance 0, `RowA`: load and store under one guard (lanes past the tile
    issue no load at all)."""
    utils.stage(aperture(t, cols), lds, fetch, plan[0], plan[1], fx.Index(t.a.rows))


# ---------------------------------------------------------------- C to global

@flyc.jit
def store_acc(fm, accs, scale_v, ok, ap, write, row, d_cols, *, elem, d_offset=0):
    """`tensor_io.store_acc` with the columns from `acc_coords`: tile o's v8
    (times `scale_v`) goes to columns d_cols[o] + [0, 8) of `row`, if `ok`; a
    tile past the head dim is skipped whole (`utils.write_v8`)."""
    if ok:
        _store_tiles(fm, accs, scale_v, ap, write, row, d_cols, elem, d_offset)


def _store_tiles(fm, accs, scale_v, ap, write, row, d_cols, elem, d_offset):
    # The guard compares the lane's first column with a bound per tile.
    base = d_cols[0]
    for o in range_constexpr(len(accs)):
        v16 = Vec(fm.mul(accs[o], scale_v)).to(elem).ir_value()
        d = d_cols[o]
        if const_expr(d_offset):
            d = fx.Index(d_offset) + d
            base = fx.Index(d_offset) + d_cols[0]
        utils.write_v8(ap, write, row, d, v16, base)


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
# tile of a `RowA` GEMM at a row origin, `gemm_ab_tile`), then its dV and dK
# (one k-step of a `TrLoadA` / `DerivedA` GEMM, `gemm_tb_step`). Under a
# team the wave's operands depend on its run-time role and shard: an LDS offset
# to the role's A tile, a first contraction column, a first output tile. They
# are view origins, passed as arguments; layouts and traits stay static, so one
# GEMM serves every role, branch-free.


class _ViewOperands(_Operands):
    """`_Operands` over a view the caller built (its origin may be run-time)."""

    def __init__(self, plan, view):
        self.plan = plan
        self.src = plan.copy.partition_S(view)
        self.frag = plan.lanes.thr.make_fragment_A(view)
        self.dst = plan.copy.retile(self.frag)


def resident_row(t, ap, fetch, ok, safe, k_cols, *, col0=None):
    """B packs of one resident row for a `RowA` GEMM, one v8 per
    k-step, the lane's columns from `b_coords` (`k_cols[ks]`), columns past
    the head dim zeroed. (`ok`, `safe`) from
    `ap.rows.gate`, taken once per row. `col0`: the first column, run-time (a
    contraction shard's), or None for 0, which keeps the columns constant."""
    packs = []
    for ks in range_constexpr(t.k_steps):
        col = k_cols[ks] if col0 is None else col0 + k_cols[ks]
        packs.append(ap.read_v8(fetch, safe, col, ok))
    return packs


def gemm_ab_tile(t, plan, lds, b_packs, acc=None, *, row0, col0=None, lds_off=None):
    """One 16-row output tile of a `RowA` GEMM, acc +=
    A[row0 + m][col0 + k] . B over `t.k_steps`, k-step outer; `acc` None starts
    from zero. The view is A's tile from row `row0` (a Python int) and column
    `col0` (run-time Index: a contraction shard's first column; None for 0),
    moved by `lds_off` (run-time Index: a role's A tile of the same placement)."""
    a = t.a
    off = fx.Index(a.lds_base + row0 * a.stride)
    if col0 is not None:
        off = off + col0
    if lds_off is not None:
        off = off + lds_off
    view = fx.make_view(lds + fx.Int32(off), fx.make_layout((t.out, t.k), (a.stride, 1)))
    ops = _ViewOperands(plan, view)
    acc = fx.as_ir_value(Vec.filled(8, 0.0, fx.Float32)) if acc is None else acc
    for ks in range_constexpr(t.k_steps):
        ops.read(0, ks)
        acc = mma(plan.lanes, ops.a(0, ks), b_packs[ks], acc)
    return acc


def gemm_tb_step(t, plan, lds, b_pack, accs, *, k0, row0=None):
    """One k-step of a `TrLoadA` / `DerivedA` GEMM,
    acc[o] += A^T[row0 + 16 o + m][k0 + k] . B per output tile o. The view is
    the wave's output tiles at this k-step: from A^T row `row0` (run-time Index:
    a team member's slice of the head dim; None for 0) and column `k0` (the Q
    sub-tile's first row, a Python int). `DerivedA` views its source tile
    transposed (column stride 1, row stride the source's pitch)."""
    a = t.a
    if isinstance(a, TrLoadA):
        off = fx.Index(a.lds_base + k0)
        if row0 is not None:
            off = off + row0 * fx.Index(a.stride)
        layout = fx.make_layout((t.out, MMA), (a.stride, 1))
    else:
        src = a.src
        off = fx.Index(src.lds_base + k0 * src.stride)
        if row0 is not None:
            off = off + row0
        layout = fx.make_layout((t.out, MMA), (1, src.stride))
    ops = _ViewOperands(plan, fx.make_view(lds + fx.Int32(off), layout))
    out = list(accs)
    for o in range_constexpr(t.out_tiles):
        ops.read(o, 0)
        out[o] = mma(plan.lanes, ops.a(o, 0), b_pack, out[o])
    return out


@flyc.jit
def store_kv_grads(fm, dk, dv, ok, sm_scale, dk_out, dv_out, row, dk_cols, dv_cols, *, elem):
    """`tensor_io.store_kv_grads` with the columns from `acc_coords`: the dK^T
    and dV^T accumulators of one KV row, if `ok`; dK times `sm_scale` (dS was
    taken against the unscaled score), dV as is. Tile o's v8 goes to columns
    dk_cols[o] + [0, 8) (dV: dv_cols[o]) through `(aperture, write)` =
    `dk_out` / `dv_out`, a tile past the head dim skipped (`utils.write_v8`)."""
    if ok:
        _store_kv_grads(fm, dk, dv, sm_scale, dk_out, dv_out, row, dk_cols, dv_cols, elem)


def _store_kv_grads(fm, dk, dv, sm_scale, dk_out, dv_out, row, dk_cols, dv_cols, elem):
    scale_v = Vec.from_elements([fx.Float32(sm_scale)], fx.Float32).broadcast_to(8).ir_value()
    for o in range_constexpr(len(dk)):
        v16 = Vec(fm.mul(dk[o], scale_v)).to(elem).ir_value()
        utils.write_v8(dk_out[0], dk_out[1], row, fx.Index(dk_cols[o]), v16, fx.Index(dk_cols[0]))
    for o in range_constexpr(len(dv)):
        v16 = Vec(dv[o]).to(elem).ir_value()
        utils.write_v8(dv_out[0], dv_out[1], row, fx.Index(dv_cols[o]), v16, fx.Index(dv_cols[0]))


def _block_step(ctx, iteration, it, carried, per_group, total, with_next):
    ctx.restore(carried)
    it_i32 = fx.Int32(it)
    group = it_i32 // per_group
    if const_expr(with_next):
        # The last iteration's successor is itself: a prefetch past the end
        # stays on a real query head and block.
        nxt = common_utils.smin(it_i32 + fx.Int32(1), fx.Int32(total) - fx.Int32(1))
        ngroup = nxt // per_group
        iteration(group, it_i32 - group * per_group, ngroup, nxt - ngroup * per_group)
    else:
        iteration(group, it_i32 - group * per_group)
    return ctx.carry()


@flyc.jit
def run_q_blocks(ctx, iteration, total, per_group, with_next=False):
    """The dK/dV loop: `total` iterations over Q blocks with the query heads of
    a GQA group folded into the index (`it -> (it // per_group, it %
    per_group)`, Int32s, handed to `iteration(group, block)`), every one
    masked: one emitted body. `with_next`: `iteration(group, block,
    next_group, next_block)`, the successor (the last one's is itself) for a
    prefetch. Carries `ctx.carried`; returns the values."""
    init = ctx.carry()
    res = init
    for it, carried in range(fx.Index(0), fx.Index(total), 1, init=init):
        res = yield _block_step(ctx, iteration, it, carried, per_group, total, with_next)
    return _as_list(res)

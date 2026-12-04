# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`flex_gemm`'s GEMM phases on FlyDSL's layout API (phase 4 pilot).

The same template, traits and schedule controls as `flex_gemm`; what changes
is where the lane maps come from. `flex_gemm` spells the WMMA's register ABI
as lane arithmetic (`lane16`, `klane * LANE_K`, `acc_elem_column`); here it
comes from the gfx120x WMMA atom (FlyDSL's `GFX120X/MmaAtom.cpp`), through a
tiled MMA of one atom per wave:

- A's LDS tile is a view with its padded layout; the operand reads are a
  tiled copy matched to A (`make_tiled_copy_A`), and the WMMAs are `fx.gemm`
  on one atom's fragments. `DerivedA` is the same copy on a transposed view
  (column stride 1, row stride the tile's pitch), with a 16-bit copy atom.
- Per-lane coordinates of the accumulators (`acc_coords`) and of the
  resident B operand (`b_coords`) are `partition_C` / `partition_B` of
  coordinate views, `make_view(0, layout)`.
- `TrLoadA`'s LDS store is a tiled copy matched to A on one 16x16 block: the
  hardware transpose leaves each lane holding its A operand, so publishing it
  is the inverse of the operand read. Its load addresses (which row and
  8-column half each lane supplies) are layouts too (`TR_LOAD_KV`, `TR_LOAD_D`).

What stays hand-written, and why:

- The schedule: which reads go with which WMMAs, in what order, and the
  values that cross the loop's back edge. Phases take and return SSA values
  (`v8` lists), so `Ctx`, `run_tiles` and the binding prefetch are
  `flex_gemm`'s; a fragment lives only inside one phase.
- Global memory: flat pointers with a 64-bit uniform base, KV rows clamped in
  bounds and head-dim columns zeroed per element (`utils.make_addr_pair`,
  `Aperture`). No copy atom clamps an address or zeroes part of a vector.
- `global_load_tr_b128`: FlyDSL has no copy atom for it on gfx120x.
- `RowA` staging (`gemm_load`, `gemm_stage`): its block geometry (ceil
  batches, threads past the last full row, the row guard; `utils.load_geom`)
  has no tiled-copy form, and its global side is the clamped fetch above.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from . import utils
from .flex_gemm import (  # noqa: F401  (re-exported: the template's unchanged half)
    LANE_K,
    MMA,
    PAD,
    VEC,
    WAVE,
    Ctx,
    DerivedA,
    GemmTraits,
    KvRegions,
    RowA,
    TrLoadA,
    aperture,
    cache_tag,
    elem_type,
    first_tile,
    gemm_load_stage,
    gemm_load_unmasked,
    n_load,
    run_tiles,
    trait_ab,
    trait_tb,
)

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

def resident_packs(t, ap, fetch, rows, rows_in_tile, k_cols, *, col0, gates=None):
    """`flex_gemm.resident_packs` with the lane's columns from `b_coords`
    (`k_cols[ks]`): B packs from global, one v8 per k-step, columns past the
    head dim zeroed, a row past the end zeroed. Returns (packs[b][ks], in-bounds
    flag per block). `gates`: per block, an `ap.rows.gate` result the caller
    already holds (two tensors on one row: dQ's Q and dO); None gates here."""
    in_bounds = []
    packs = []
    for b in range_constexpr(t.b_tiles):
        if const_expr(gates is not None):
            ok, safe = gates[b]
        else:
            ok, safe = ap.rows.gate(rows[b], rows_in_tile[b])
        row = []
        for ks in range_constexpr(t.k_steps):
            row.append(ap.read_v8(fetch, safe, col0 + k_cols[ks], ok))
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
    """`flex_gemm.gemm_stream`, same order: acc[b][o] += A[o] . B[b], A read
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
    """`flex_gemm.gemm_stream_plain`: a `TrLoadA` / `DerivedA` GEMM in plain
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
    (`flex_gemm`'s geometry). `TrLoadA`: a `TrLoadPlan` (`store_by_copy`: see
    there)."""
    a = t.a
    if isinstance(a, TrLoadA):
        return TrLoadPlan(t, lanes, wave, store_by_copy)
    tpr = a.geometry[0]
    return tid // tpr, (tid % tpr) * VEC


def gemm_load(t, plan, cols, fetch, col=0):
    """`flex_gemm.gemm_load`: global -> VGPRs, this thread's share of A's tile."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        return utils.read_transposed(ap, plan.tiling, fetch, col)
    return utils.read_batches(ap, fetch, plan[0], plan[1])


def gemm_stage(t, plan, cols, lds, vecs):
    """VGPRs -> LDS, guarded where the tiling overshoots the tile. `TrLoadA`:
    each block's v8 is the lane's A operand, so the store is the A copy run
    backwards, into the block's view (or, without `store_by_copy`, a v8
    store at the copy's coordinates)."""
    ap = aperture(t, cols)
    if isinstance(t.a, TrLoadA):
        if plan.store_by_copy:
            _publish_blocks(t, plan, lds, vecs)
        else:
            utils.publish_transposed(ap, plan.tiling, lds, vecs)
        return
    utils.publish(ap, lds, vecs, plan[0], plan[1], fx.Index(t.a.rows))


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


# ---------------------------------------------------------------- C to global

@flyc.jit
def store_acc(fm, accs, scale_v, ok, ap, write, row, d_cols, *, elem, d_offset=0):
    """`tensor_io.store_acc` with the columns from `acc_coords`: tile o's v8
    (times `scale_v`) goes to columns d_cols[o] + [0, 8) of `row`, if `ok`; a
    tile past the head dim is skipped whole (`utils.write_v8`)."""
    if ok:
        _store_tiles(fm, accs, scale_v, ap, write, row, d_cols, elem, d_offset)


def _store_tiles(fm, accs, scale_v, ap, write, row, d_cols, elem, d_offset):
    for o in range_constexpr(len(accs)):
        v16 = Vec(fm.mul(accs[o], scale_v)).to(elem).ir_value()
        d = d_cols[o]
        if const_expr(d_offset):
            d = fx.Index(d_offset) + d
        utils.write_v8(ap, write, row, d, v16)


# ---------------------------------------------------------------- dK/dV phases
#
# `flex_gemm`'s dK/dV phases on the atom: one 16-row output tile of a `RowA`
# GEMM (S, dP), one k-step of a `TrLoadA` / `DerivedA` GEMM (dV, dK). Under a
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
    """`flex_gemm.resident_row` with the lane's columns from `b_coords`
    (`k_cols[ks]`): B packs of one resident row for a `RowA` GEMM, one v8 per
    k-step, columns past the head dim zeroed. (`ok`, `safe`) from
    `ap.rows.gate`, taken once per row. `col0`: the first column, run-time (a
    contraction shard's), or None for 0, which keeps the columns constant."""
    packs = []
    for ks in range_constexpr(t.k_steps):
        col = k_cols[ks] if col0 is None else col0 + k_cols[ks]
        packs.append(ap.read_v8(fetch, safe, col, ok))
    return packs


def gemm_ab_tile(t, plan, lds, b_packs, acc=None, *, row0, col0=None, lds_off=None):
    """`flex_gemm.gemm_ab_tile`: one 16-row output tile of a `RowA` GEMM, acc +=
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
    """`flex_gemm.gemm_tb_step`: one k-step of a `TrLoadA` / `DerivedA` GEMM,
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
        utils.write_v8(dk_out[0], dk_out[1], row, fx.Index(dk_cols[o]), v16)
    for o in range_constexpr(len(dv)):
        v16 = Vec(dv[o]).to(elem).ir_value()
        utils.write_v8(dv_out[0], dv_out[1], row, fx.Index(dv_cols[o]), v16)

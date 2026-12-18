# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Device helpers only the gfx1201 attention kernels use.

The helpers gfx950 shares (masking, varlen addressing, windows, Philox
plumbing) are in `fmha_utils.py`; this module keeps the WMMA, LDS staging and
transposed-V machinery that only gfx1201's schedules use.


Why the branching helpers are free functions
--------------------------------------------

`_over_batches` (behind `stage` and `publish`), `publish_transposed` and
`write_v8` branch at run time. They are `@flyc.jit`, so FlyDSL rewrites their
Python `if` into `scf.if`, as it does in a kernel. Each branch only calls a
function it was handed (`body`, `write`) and assigns nothing, which keeps
objects out of the branch state. That state has to be MLIR-backed:

    fastmath = FastMath(FP_MODE)
    -> TypeError: state variable 'fastmath' is FastMath, not an MLIR Value

An aperture referenced only inside `body` is a closure variable, and the IR
values it holds were materialised before the branch, so they dominate it.
(`flydsl.compiler.protocol`'s carry protocol -- `__get_ir_types__` and
friends -- is the way to let an object cross a rewritten `if` as state; reach
for it only if code has to method-call one of these objects under a dynamic
`if`.)

The guarded and unguarded arms are also written once: the guard is a
`const_expr` test around a single call, which kernel code would have to spell
twice.

One trap remains, in kernel code and in these helpers alike. `ast_rewriter._collect_assigned_vars`
counts `name.method(...)` under a dynamic `if` as a use of carried state and
assigns `name` back after the region. If `name` came from an *enclosing*
scope, that makes it a local of the inner function, unbound on any sibling
path that skips the `if` -- a `const_expr` arm, typically:

    UnboundLocalError: cannot access local variable 'qk_cols'

Three ways out, best first: put the code in a module-level function; call a
free function so the base name is a module rather than the object
(`utils.write_v8(ap, ...)` rather than `ap.write_v8(...)`); or bind a local
alias before the branch, which is what `_check_local_var` recommends in its
own warning.
"""

from kernels.common import buffer_ops

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from fmha_utils import MaskedAxis, bitcast_i32

__all__ = [
    "wave_lanes",
    "llvm_value",
    "split_ptr",
    "pointer_to_llvm_ptr",
    "load_geom",
    "lds_store_vx",
    "global_load_tr_v8",
    "pack_bf16_pair",
    "bf16_trunc_pack_v8",
    "bf16_round_nonan_pack_v8",
    "FastMath",
    "HeadCols",
    "Aperture",
    "stage",
    "publish",
    "write_v8",
    "read_batches",
    "read_batches_unmasked",
    "TransposedTiling",
    "read_transposed",
    "publish_transposed",
    "lds_f32_ptr",
    "lds_f32_store",
    "lds_f32_load",
    "reduce_s_across_shards",
    "make_addr_pair",
    "unless_bias_pitch_aliases",
]


def wave_lanes(warp_size):
    """`(tid, wave_id, lane, lane16, klane)` -- this thread's place in the block.

    The same five lines opened all four kernels. `lane16` and `klane` are the
    WMMA operand split rather than anything general: a 16x16x16 fragment puts
    the row/column in `lane % 16` and the K offset in `lane // 16`, which is
    why they belong together with the wave decomposition and not with the
    caller's tiling.

    **Emission order is load-bearing** and matches what the four kernels had
    line for line: `//` before `%`, then the two lane splits. Reordering the
    first two is behaviour-preserving but moves the SSA definitions, which at
    head_dim 384 -- where the kernel is pinned at 256 VGPRs -- was enough to
    reschedule the whole body. Same instruction mix and same count, different
    order; not a regression, but not something to change by accident either.
    """
    tid = fx.Index(gpu.thread_idx.x)
    wave_id = tid // warp_size
    lane = tid % warp_size
    return tid, wave_id, lane, lane % 16, lane // 16


def grid_q_tile(num_heads, max_seqlen_q, block_m, *, lpt, renumber=False):
    """`(head, q_tile)` of this block on a (head, Q tile, batch) grid.

    The launch grid is head-fastest (`FLYC_GRID_AXIS_ORDER`, fixed by the C++
    shim), so consecutive blocks are different heads, which share no K or V.
    `renumber` renumbers the blocks of one batch entry so that consecutive
    blocks are Q tiles of one head instead: the blocks resident at a time walk
    the same K and V, nearly in step, and the second and later reads of a KV
    tile hit the cache rather than DRAM. The grid and every block's work are
    unchanged; only which block takes which (head, tile) moves. It is False
    (never: the ops the bodies had, in their order), True (always) or a
    run-time bool.

    `lpt` reverses the tile index (longest causal tiles first), within a head
    where renumbered.
    """
    head = fx.Index(gpu.block_idx.x)
    if const_expr(lpt or renumber is not False):
        # Max_seqlen_q: the reversal and the renumbering permute the grid,
        # sized from it.
        ntiles = (fx.Index(max_seqlen_q) + (block_m - 1)) // block_m
    tile = fx.Index(gpu.block_idx.y)
    if const_expr(renumber is not False):
        # One 32-bit division (heads * tiles of a batch entry fit 32 bits);
        # the remainder from it.
        linear = fx.Int32(head) + fx.Int32(num_heads) * fx.Int32(tile)
        n32 = fx.Int32(ntiles)
        quot = linear // n32
        head_r, tile_r = fx.Index(quot), fx.Index(linear - quot * n32)
        if const_expr(renumber is True):
            head, tile = head_r, tile_r
        else:
            head = fx.Index(renumber.select(head_r, head))
            tile = fx.Index(renumber.select(tile_r, tile))
    if const_expr(lpt):
        tile = ntiles - fx.Index(1) - tile
    return head, tile


def kv_over(threshold, num_head_k, max_seqlen_k, row_bytes):
    """Whether one batch entry's K and V exceed `threshold` bytes:
    `num_head_k * max_seqlen_k * row_bytes` (a K row plus a V row). `grid_q_tile`'s
    `renumber`: False for a negative threshold (never), True for 0 (always),
    else a run-time bool."""
    if const_expr(threshold < 0):
        return False
    if const_expr(threshold == 0):
        return True
    return fx.Index(num_head_k) * fx.Index(max_seqlen_k) * row_bytes > fx.Index(threshold)


# A score row pitch that is a multiple of this many bytes puts the rows a block
# reads in one KV tile in one memory channel (the README's bias section).
SCORE_PITCH_ALIAS_BYTES = 4096


def unless_bias_pitch_aliases(renumber, stride_b_seq_q, elem_bytes=2):
    """`grid_q_tile`'s `renumber` (False, True or a run-time bool), turned off at
    run time when the bias row pitch `stride_b_seq_q` (elements) is a multiple
    of 4 KiB.

    Renumbered, the blocks resident at once are consecutive Q tiles of one
    head, so in a KV tile they read bias rows that are all a multiple of the
    pitch apart, and at such a pitch those rows sit in one memory channel;
    head-fastest, they are rows of different heads. Forward hd 256 bias, B2
    H32 S8192 bf16, 0.4.2, pitch 8192: 54.0 TFLOPS renumbered, 70.5
    head-fastest; at pitch 8256 renumbering wins (87.5 against 81.5). Which
    builds gain is the forward's policy (`bias_pitch_head_fastest`). Only
    which block takes which tile moves."""
    if const_expr(renumber is False):
        return False
    spread = (fx.Int64(stride_b_seq_q) * fx.Int64(elem_bytes)) % fx.Int64(SCORE_PITCH_ALIAS_BYTES) != fx.Int64(0)
    if const_expr(renumber is True):
        return spread
    return renumber & spread


def llvm_value(value):
    """Unwrap a FlyDSL scalar/vector wrapper for a raw LLVM pointer op."""
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    return value


def split_ptr(ptr, base64, off, elem_type):
    """`ptr + base64 + off`, both 64-bit, added as two element steps.

    The split is for the addressing mode, not for arithmetic: `base64` is
    uniform across the wave and `off` is divergent, and keeping them separate
    is what lets `SelectGlobalSAddr` hold the base in SGPRs instead of forcing
    a 64-bit VGPR address pair.

    **`off` must not be narrowed to i32.** It carries `row_in_tile * s_seq`,
    and a view keeps the strides of the tensor it was taken from rather than
    of the shape the kernel sees: eight heads sliced out of a 1 GiB
    `(1, 64, 16384, 512)` f16 tensor give `s_seq = 8388608`, whose 256th row
    is exactly 2**31. The truncation wrapped and the kernel read another
    allocation. `s_seq` is already `fx.Index`, so the product was always
    computed in 64 bits; only the cast threw the high half away.
    """
    p = buffer_ops.get_element_ptr(ptr, fx.Int64(base64), elem_type=elem_type)
    return buffer_ops.get_element_ptr(p, fx.Int64(off), elem_type=elem_type)


def pointer_to_llvm_ptr(ptr) -> ir.Value:
    """A `!fly.ptr` kernel argument as an LLVM pointer, for raw load/store.

    Thin wrapper over `fx.to_llvm_ptr`, which resolves the pointer's semantic
    address space through the active backend rather than hardcoding a number.
    Kept as a named function because the reason the arguments are pointers at
    all is not local to any one call site:

    **Why the attention kernels take pointers and not tensors.** Every other
    kernel in the tree declares `fx.Tensor`, which would reach `get_llvm_ptr`
    directly and make this function unnecessary. It was measured on the
    gfx1201 SDPA kernel and rejected: each `fx.Tensor` argument adds a 40-byte
    `by_value` memref descriptor *interleaved immediately after its pointer*,
    growing the kernarg segment from 268 to 428 bytes and shifting the offset
    of every argument after the first. AOTriton dispatches that hsaco
    directly rather than through the Python wrapper, so the kernarg layout is
    an ABI, and rearranging it to delete one four-line helper is a bad trade.

    The switch would not even remove the helper: `L`, `Bias` and the four
    `seqinfo_*` arguments are optional, signalled by a null pointer the host
    builds with `flyc.from_c_void_p(..., 0)`, and there is no tensor to pass
    for a thing that is not there. They would stay pointers and keep needing
    this.
    """
    return fx.to_llvm_ptr(ptr)


def load_geom(width, vec_width, block_size, rows):
    """Cooperative-load geometry: `(threads_per_row, rows_per_batch, batches, needs_guard)`.

    `block_size` threads cooperate to fill `rows` rows of `width` elements,
    `vec_width` elements per thread per access.

    **`ceil` and not `floor` on the batch count.** Flooring silently drops rows
    whenever rows-per-batch neither reaches `rows` nor divides it: at
    BLOCK_DMODEL 160/192/224 the forward gets 25/21/18, so `rows // that == 1`
    and only 25/21/18 of the 32 KV rows reached LDS. The rest was stale, which
    surfaced as NaN.

    **Two independent reasons for the row guard, and both must be checked.**
    This is the whole reason the function is shared rather than copied:

    1. `nb * rpb != rows` -- the ceil() batches overshoot the tile, so the last
       batch leaves some lanes with no row.
    2. `tpr * rpb != block_size` -- when threads-per-row does not divide the
       workgroup, the leftover threads get `tid // tpr == rpb`, one row *past*
       their batch's share. Those are harmless duplicates of the next batch's
       row except on the *final* batch, where the row is past `rows` and the
       store lands in whatever tile follows.

    Reason 2 is the one that was missing, and it is not hypothetical. Three
    kernels grew a private copy of this function testing only reason 1:

    - the forward is safe, but by coincidence rather than construction. Eight
      of its thirty configs (the non-power-of-two widths 48/80/96/160/192/224/
      384) do have leftover threads, and in every one reason 1 happens to fire
      anyway; in every config where the guard is absent, `tpr` divides the
      workgroup exactly.
    - `bwd_dq` hit it and fixed it locally.
    - `bwd_dkdv` hit it and did **not**: at head_dim 224 its shipped default
      (block_m 16, 4 waves -> tpr 28, rpb 4, nb 4) gives `nb * rpb == rows`
      exactly, so no guard was emitted while 16 of 128 threads wrote one row
      past the tile. Measured 0.90 relative error on dK, silent because the
      store is in bounds for the LDS allocation as a whole, and invisible
      because that kernel's test ladder stopped at 128.

    That is three independent derivations of one fact and two of them wrong,
    which is the argument for one copy.
    """
    tpr = max(1, width // vec_width)
    rpb = max(1, block_size // tpr)
    nb = (rows + rpb - 1) // rpb
    return tpr, rpb, nb, (nb * rpb != rows) or (tpr * rpb != block_size)


# --------------------------------------------------------------------------
# LDS access, split for honest alignment
# --------------------------------------------------------------------------
#
# The function below exists only to avoid over-promising alignment, which is
# a property of RDNA's LDS instruction selection rather than of attention, and
# is why it lives in the arch module.


def lds_store_vx(lds_ptr, vec, lds_idx, vec_width):
    """Store `vec_width` half elements to LDS in 8-byte pieces.

    **Not one wide store.** Padded LDS rows are `(width + 4) * 2` bytes apart,
    so these addresses are only guaranteed 8-byte aligned. `fly.ptr_store`
    emits no alignment attribute, so LLVM falls back to the vector type's ABI
    alignment -- 16 B for v8f16 -- and that over-promise makes the backend
    select a 16-byte LDS access on addresses that are not 16-byte aligned:
    undefined behaviour, and 2.2x slower when it happened to a read. v4f16
    pieces carry a truthful `align 8`. (The layout-API copies keep the same
    promise: `flex_gemm` reads A through an 8-byte copy atom, and `fx.copy`
    needs `retile`, see `flex_gemm._store_block`.)"""
    v = Vec(vec)
    for _i in range_constexpr(vec_width // 4):
        part = v.shuffle(v, [_i * 4, _i * 4 + 1, _i * 4 + 2, _i * 4 + 3])
        fx.ptr_store(part, lds_ptr + fx.Int32(lds_idx + _i * 4))


def global_load_tr_v8(base_i64, base64, off32, v8_type):
    """One `global_load_tr_b128`: an 8x8 16-bit transpose per lane-group.

    Lane g_i supplies an address; the 8 contiguous elements there become
    column i of the group's output, so lane g_j receives [M_0[j] .. M_7[j]].
    Verified empirically on gfx1201. The instruction is RDNA-only, which is
    what puts this in the arch module.

    Address is split the same way the rest of the kernel splits one: the
    (batch, head, tile) origin and the intra-tile part, added in 64 bits.
    Feeding LLVM `uniform_i64 + divergent` is what lets `SelectGlobalSAddr`
    keep the base in SGPRs instead of forcing a 64-bit VGPR address pair.

    The divergent half is deliberately *not* narrowed to i32 on the way. It
    carries `row_in_tile * stride_seq`, and a view's sequence stride is bounded
    by the tensor it was taken from rather than by the shape here -- eight
    heads sliced out of a 1 GiB (1, 64, 16384, 512) f16 tensor give
    `stride_seq = 8388608`, whose 256th row is exactly 2**31. Narrowing it
    wrapped and read another allocation.
    """
    base_bytes = fx.Int64(fx.Index(base64) * 2)
    off_bytes = fx.Int64(fx.Index(off32) * 2)
    addr = fx.as_ir_value(fx.Int64(base_i64) + base_bytes + off_bytes)
    p = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), addr).result
    return rocdl.global_load_tr_b128(v8_type, p)


def pack_bf16_pair(lo, hi, shift, mask):
    lo_i32 = bitcast_i32(lo)
    hi_i32 = bitcast_i32(hi)
    return (hi_i32 & mask) | arith.shrui(lo_i32, shift)


def bf16_trunc_pack_v8(f32_vals, elem_dtype):
    """Pack 8 f32 values into v8bf16 via bitwise truncation (upper 16 bits).

    On P precision, before anyone tries to raise it here:

    **There is no way to keep P in f32 through GEMM2 on gfx1201.** RDNA4
    WMMA has no F32xF32 form (ISA manual Table 41); A/B operands are
    f16/bf16/iu8/iu4/fp8 only. LLVM does define
    `v_wmma_f32_16x16x4_f32`, but it is real-ized under
    `VOP3P_Real_WMMA_gfx1250` -- gfx1250 only, not gfx12/gfx1201. The
    AOTriton idiom `acc += tl.dot(p, v.to(p.type.element_ty))` works on
    CDNA because that has `v_mfma_f32_16x16x4f32`; it has no gfx1201
    equivalent. Doing PV in f32 here would mean dropping to VALU FMA and
    giving up the matrix cores for GEMM2.

    Note also that V is *not* downcast: it reaches GEMM2 at the input
    tensor's native 16-bit width, so only P loses precision.

    Truncation is round-toward-zero, so it is only safe for operands whose
    sign varies, such as dS: the error of each element points toward zero,
    and a signed operand's products cancel. **Do not use it for P.** P is
    non-negative, so every truncation lowers it, and `O = P @ V` inherits a
    bias of about -2**-8.5 relative whenever V does not have zero mean. The
    original measurement (`accuracy_probe.py`, B=1 H=4 N=1024 d=128) used a
    zero-mean V, which hides exactly that. With V in [0, 1) the bf16 O
    comes out 1.5e-3 low on average, and the backward's
    `Delta = rowsum(dO * O)` sums that bias over head_dim, which made dQ
    6x less accurate than the Triton backend (AOTriton issue #259). P goes
    through `bf16_round_nonan_pack_v8` instead.
    """
    _c16 = fx.Int32(16)
    _cmask = fx.Int32(0xFFFF0000)
    pairs = []
    for j in range_constexpr(4):
        pairs.append(pack_bf16_pair(f32_vals[j * 2], f32_vals[j * 2 + 1], _c16, _cmask))
    return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype).ir_value()


def bf16_round_nonan_pack_v8(f32_vals, elem_dtype):
    """Pack 8 f32 values into v8bf16, rounding to nearest, ties away from zero.

    **Not for values that can be NaN**, which is what `nonan` in the name
    warns about. A NaN whose dropped half is >= 0x8000 and whose kept
    mantissa is all ones carries out of the exponent: 0x7FFFFFFF comes out
    as -0.0 and 0xFFFFFFFF as +0.0, so the NaN silently becomes a zero. P is
    in [0, 1] and is safe; for anything else use a convert that preserves NaN.
    Everything else is right: +-inf stays +-inf, values beyond the bf16
    maximum round to inf as round-to-nearest-even does, and subnormals and
    -0.0 come out as torch's rounding gives them.

    RDNA4 has no f32 -> bf16 convert (`v_cvt_pk_bf16_f32` is gfx950 and
    gfx1250 only), so the rounding is done on the bits: add 0x8000, then keep
    the upper 16. A carry out of the mantissa steps into the exponent, which
    is exactly the next representable value, since floats order like their
    bit patterns within each sign.

    Unbiased for operands of one sign, which is what P needs, see
    `bf16_trunc_pack_v8`. It differs from round-to-nearest-even only at exact
    ties, 8128 of the 1.07e9 fp32 values in [0, 1], where it rounds up by half
    an ulp: a bias around 2**-25, far below anything a test can see.

    Round-to-nearest-even would cost two dependent VOP3 ops per element
    (`v_bfe_u32`, `v_add3_u32`), this costs one add, and `v_perm_b32` packs a
    pair in one op where the shift and and_or took two. On the head_dim-16
    forward, which is VALU-bound (32 WMMA to ~1000 VALU per loop iteration),
    measured against truncation: RNE +16%, this +3%; at head_dim 128 both are
    within noise.
    """
    _chalf = fx.Int32(0x8000)
    # v_perm_b32 selects bytes 2-3 of `lo` and bytes 2-3 of `hi`: the two
    # upper halves, as (hi & 0xFFFF0000) | (lo >> 16).
    _sel = fx.Int32(0x07060302)
    pairs = []
    for j in range_constexpr(4):
        lo = bitcast_i32(f32_vals[j * 2]) + _chalf
        hi = bitcast_i32(f32_vals[j * 2 + 1]) + _chalf
        pairs.append(fx.Int32(rocdl.perm_b32(hi, lo, _sel)))
    return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype).ir_value()


class FastMath:
    """The softmax's float ops, with one `arith.FastMathFlags` set bound once.

    A class rather than four free functions taking the flags, because the flag
    set is the thing worth making visible. It is a *knob* -- `fp_mode` selects
    between "fast", "noninf" and "safe" -- and the choice is load-bearing:
    "fast" includes `ninf`, which once silently deleted the KV tail mask,
    because `exp2(-inf - m)` folds to something the flag says cannot happen.

    Takes the mode rather than a flag set, so the mapping from knob to flags
    lives here and not at each kernel that uses it. Construct it on the **host**
    side of the builder, not in the kernel body: `fp_mode` is `const_expr`, so
    this is a plain Python object the traced code captures, and assigning it
    inside the body makes the AST rewriter treat it as `scf` loop/if state
    ("state variable 'fastmath' is FastMath, not an MLIR Value").
    """

    __slots__ = ("flags", "in_order")

    def __init__(self, fp_mode: str):
        _F = arith.FastMathFlags
        if fp_mode == "fast":
            self.flags = _F.fast
            self.in_order = _F.nnan | _F.ninf | _F.nsz | _F.arcp | _F.contract | _F.afn
        elif fp_mode == "noninf":
            self.flags = _F.reassoc | _F.nnan | _F.nsz | _F.arcp | _F.contract | _F.afn
            self.in_order = _F.nnan | _F.nsz | _F.arcp | _F.contract | _F.afn
        elif fp_mode == "safe":  # as "noninf", also dropping nnan
            self.flags = _F.reassoc | _F.nsz | _F.arcp | _F.contract | _F.afn
            self.in_order = _F.nsz | _F.arcp | _F.contract | _F.afn
        else:
            raise ValueError(f"unknown fp_mode {fp_mode!r}; expected fast/noninf/safe")

    # The four operators go through `arith.fastmath`, a stable context manager,
    # rather than `arith.addf` / `subf` / `mulf` / `divf`, none of which is in
    # `arith.__all__`. It ends in the same call: `ArithValue._binary_op` reads
    # `current_fastmath()` and passes it as the `fastmath=` this class used to
    # pass by hand.
    #
    # Operands may be `ArithValue`, `Float32` or `Vector`, and all three reach
    # that path -- `Vector` because it subclasses `ArithValue`. Which is why
    # these take an operator rather than a scalar builder: `mul` is called on
    # v8f32 accumulators as well as on scalars.

    def div(self, a, b):
        with arith.fastmath(self.flags):
            return a / b

    def add(self, a, b):
        with arith.fastmath(self.flags):
            return a + b

    def add_in_order(self, a, b):
        """`add` without `reassoc`: a sum whose association is the point (the
        shard reduction's tree) must not be re-associated by the compiler."""
        with arith.fastmath(self.in_order):
            return a + b

    def sub(self, a, b):
        with arith.fastmath(self.flags):
            return a - b

    def mul(self, a, b):
        with arith.fastmath(self.flags):
            return a * b

    def max(self, a, b):
        # `arith.maxnumf` is stable and takes the flags directly. No context
        # around it: the raw builders do not consult one -- only the operators
        # do, via `_binary_op`.
        return arith.maxnumf(a, b, fastmath=self.flags)


class HeadCols(MaskedAxis):
    """The head-dim column axis of a padded build: `MaskedAxis` with its
    redirect as a clamp.

    An access past the extent goes to `ceil8(extent) - 8` instead of column
    0: `min(col, ceil8(extent) - 8)`, in 32 bits. It is in bounds (the 8xD
    contract gives a row ceil8(hdim) columns), and an access starting below
    the extent is never moved by it (its column is a multiple of 8, so at most
    `ceil8(extent) - 8`). What a redirected access reads is zeroed (`discard`)
    or lands in output columns at or past ceil8(extent), which no store
    writes.

    Why a clamp: `MaskedAxis.safe`'s select, `col < hdim ? col : 0`, is
    folded by LLVM into the addresses it feeds (`row * pitch + select(...)`
    becomes a select of two offsets), and the compare is sunk into the KV
    loop with its 64-bit column kept live, per load. At hd 192 that is
    about 4 VGPRs for each of the forward's 7 KV loads: the padded build spilt
    99 VGPRs against 12. A min is not distributed over the add.

    The validity compares are 32-bit as well (`valid`); the extent is a
    head dim, far from 2**31.
    """

    __slots__ = ("last_vec",)

    def __init__(self, extent, active=True, elem_dtype=None, bitmask=False):
        super().__init__(fx.Index(extent), active=active, elem_dtype=elem_dtype, bitmask=bitmask)
        self.last_vec = None
        if active:
            # ceil8(extent) - 8: the last whole vector of a row.
            self.last_vec = ((fx.Int32(extent) + fx.Int32(7)) & fx.Int32(-8)) - fx.Int32(8)

    def valid(self, idx):
        return fx.Int32(idx) < fx.Int32(self.extent)

    def mask(self, idx, width):
        """`MaskedAxis.mask`, element j as `idx < extent - j`: a scalar bound
        per element against the one lane value, where `idx + j < extent`
        materialises a lane value per element (8 VGPRs per resident operand
        while its loads are in flight)."""
        _idx = fx.Int32(idx)
        _extent = fx.Int32(self.extent)
        return Vec.from_elements([_idx < _extent - fx.Int32(j) for j in range_constexpr(width)], fx.Boolean)

    def discard(self, vec, idx, width):
        """`MaskedAxis.discard` per dword: a pair of 16-bit elements is zeroed
        if its low element is out (`lo_ok`), then its high half cleared if
        that one is (`& 0xFFFF`): two selects on the elements' lane masks,
        each consuming the last, so the backend reuses the loaded register.
        The same bits as the per-element select, which the backend spells as
        a shift per high half and a 16-bit select per element into new
        registers (the loaded and the zeroed vectors both live while a
        tile's loads land); the bit-mask form (`bitmask`) keeps 4 mask VGPRs
        per column live across the loop. The other order (the low half first,
        then the pair) spilled 87, 16 and 29 VGPRs at hd 160, 384 and 512 dQ
        causal; this one 0, 21 and 21."""
        if not self.active:
            return vec
        if self.elem_dtype is None or self.elem_dtype.width != 16 or width % 2:
            return super().discard(vec, idx, width)
        _idx = fx.Int32(idx)
        _extent = fx.Int32(self.extent)
        words = Vec(vec).bitcast(fx.Int32)
        out = []
        for d in range_constexpr(width // 2):
            w = fx.Int32(words[d])
            lo_ok = _idx < _extent - fx.Int32(2 * d)
            hi_ok = _idx < _extent - fx.Int32(2 * d + 1)
            kept = fx.Int32(lo_ok.select(w, fx.Int32(0)))
            out.append(fx.Int32(hi_ok.select(kept, kept & fx.Int32(0xFFFF))))
        return Vec.from_elements(out, fx.Int32).bitcast(self.elem_dtype).ir_value()

    def chunk_valid(self, col, base=None):
        """Does the 8-wide chunk at `col` (a multiple of 8) hold a column
        below the extent? The same answer as `valid(col)`, asked as `col <=
        ceil8(extent) - 8`, or, given `base` (the lane's first output
        column, `col - base` a constant), as `base <= ceil8(extent) - 8 -
        (col - base)`: a scalar bound per output tile against one lane value.

        Not `valid(col)`: that is also element 0 of the resident operand's
        mask on the same column (Q's, at the forward's O and dQ's stores), so
        LLVM merges the two, and each output tile's column (or its flag) stays
        live across the KV loop: 12 VGPRs at hd 192."""
        if base is None:
            return fx.Int32(col) <= self.last_vec
        _base = fx.Int32(base)
        return _base <= self.last_vec - (fx.Int32(col) - _base)

    def safe(self, idx, addressed=None):
        assert addressed is None, "HeadCols is a column axis: the tested and the addressed index agree"
        if not self.active:
            return idx
        _i = fx.Int32(idx)
        return fx.Index(fx.Int32((_i < self.last_vec).select(_i, self.last_vec)))


class Aperture:
    """The bounded region of one tensor this kernel may touch, and where it
    lands on chip.

    An aperture is the opening, not the light through it: it says which rows
    and columns exist and where a staged copy goes, never what was read. One
    instance per tensor, built once and handed to the movement helpers, so an
    access cannot be spelled without also naming its bounds.

    Fields are optional because the tensors are not staged the same way, and an
    absent field is a statement rather than a gap:

    `rows=None`      the row bound is inside the address closure instead. K and
                     V are like this: `make_addr_pair` was given `seqlen_k` and
                     redirects an out-of-range row itself, so a `rows` axis
                     here would be the same bound stated twice. It would also
                     not be free -- an IR-backed field crosses every dynamic
                     `if` this object is live across, and this kernel has
                     measured 6% swings from one extra value's live range.
    `lds_base=None`  never staged through LDS. Q and O go straight between VRAM
                     and registers.
    `num_batches=0`  not read cooperatively. Same two.

    The address closures are deliberately *not* fields; see `reader`. Only the
    axes hold IR values at all -- every other field is `const_expr`, which is
    what keeps an aperture free to pass around.
    """

    __slots__ = (
        "cols",
        "rows",
        "lds_base",
        "lds_stride",
        "vec_width",
        "threads_per_row",
        "rows_per_batch",
        "num_batches",
        "needs_guard",
    )

    def __init__(
        self,
        cols,
        rows=None,
        lds_base=None,
        lds_stride=None,
        vec_width=0,
        threads_per_row=0,
        rows_per_batch=0,
        num_batches=0,
        needs_guard=False,
    ):
        self.cols = cols
        self.rows = rows
        self.lds_base = lds_base
        self.lds_stride = lds_stride
        # The cooperative-load geometry, from `_load_geom` on *this* tensor's
        # width. K's and V's are computed from different widths and are not
        # interchangeable; holding each on its owner is what stops one
        # tensor's flag being read for the other.
        self.vec_width = vec_width
        self.threads_per_row = threads_per_row
        self.rows_per_batch = rows_per_batch
        self.num_batches = num_batches
        self.needs_guard = needs_guard

    def lds_index(self, row, col):
        """Element index of (row, col) within the LDS tile."""
        return self.lds_base + row * self.lds_stride + col

    def batch_row(self, base_row, batch):
        """The row `base_row` maps to in cooperative-load batch `batch`."""
        return base_row + batch * self.rows_per_batch

    def to_lds(self, lds_ptr, vec, row, col, width):
        """Publish `width` elements of `vec` at (row, col) of the LDS tile.

        `width` is the access's, not the aperture's: the staged vector is
        `vec_width` wide for a cooperative load but 8 wide for a transposed
        one, and those two are equal today only by coincidence.
        """
        lds_store_vx(lds_ptr, vec, self.lds_index(row, col), width)

    def read_v8(self, fetch, row, col, row_ok):
        """One WMMA operand from VRAM at (row, col), fully masked.

        All three of the maskings this kernel needs, and none of them
        optional: the columns past `hdim` are zeroed per element, a row past
        `seqlen` is replaced wholesale, and `col` is redirected before the
        access so the address stays legal either way.

        `row` must already be the *safe* row and `row_ok` its gate flag -- take
        both from `rows.gate(...)`, once per row rather than once per column,
        because starting that compare early has measured 6% at the widest
        causal build.

        `fetch(row, col)` issues the access, and stays the caller's because
        the 64-bit-base / 32-bit-offset split is per tensor. `reader` builds
        one.
        """
        raw = self.cols.discard(fetch(row, self.cols.safe(col)), col, 8)
        zeros = Vec.filled(8, 0.0, self.cols.elem_dtype).ir_value()
        return row_ok.select(raw, zeros)

    def read_vec(self, fetch, row, col):
        """One cooperative-load vector at (row, col), columns masked.

        No row gate, unlike `read_v8`: for a tensor staged through LDS the
        row bound lives in the address closure, which redirects an
        out-of-range row to a live one rather than discarding it. What lands
        in LDS is then garbage from a real row, and the S mask -- not this --
        is what keeps it out of the answer.
        """
        return self.cols.discard(fetch(row, self.cols.safe(col)), col, self.vec_width)


# --------------------------------------------------------------------------
# Cooperative staging: VRAM -> LDS
# --------------------------------------------------------------------------


@flyc.jit
def _over_batches(aperture, base_row, block_rows, body):
    """`body(batch, row)` for each cooperative-load batch, under the row guard.

    The guard exists because `_load_geom` covers BLOCK_N rows with `ceil()`
    batches, so the last one can overshoot and leave some lanes with no row.
    Whether it is needed is `aperture.needs_guard`, a `const_expr`, so the
    unguarded configs emit no branch at all.
    """
    for batch in range_constexpr(aperture.num_batches):
        row = aperture.batch_row(base_row, batch)
        if const_expr(aperture.needs_guard):
            if row < block_rows:
                body(batch, row)
        else:
            body(batch, row)


def stage(aperture, lds_ptr, read, base_row, col, block_rows):
    """VRAM -> LDS for this thread's share of one tile.

    gfx1201 has no direct global->LDS instruction, so this is load-then-store
    through VGPRs; gfx950 and gfx1250 have one. Naming the operation puts the
    seam where that ISA difference falls, rather than leaving each caller to
    open-code a pair.

    Load and store sit inside the *same* guard, which matters: when the last
    batch overshoots BLOCK_N those lanes have no row, and issuing their
    clamped, redundant global loads anyway measured -9.6%. Only a distance-0
    schedule can do this -- at distance 1 the loaded value is loop-carried, so
    it has to exist unconditionally, and the load and the store are guarded
    separately by `read_batches` and `publish`.
    """

    def body(_batch, row):
        aperture.to_lds(
            lds_ptr,
            aperture.read_vec(read, row, col),
            row,
            col,
            aperture.vec_width,
        )

    _over_batches(aperture, base_row, block_rows, body)


def publish(aperture, lds_ptr, vecs, base_row, col, block_rows, zero_slack=False):
    """Registers -> LDS: the store half, for a tile already in flight.
    `zero_slack`: `vecs` were read unmasked (`read_batches_unmasked`), and
    their columns past the extent are zeroed here, as they are stored."""

    def body(batch, row):
        vec = vecs[batch]
        if const_expr(zero_slack):
            vec = aperture.cols.discard(vec, col, aperture.vec_width)
        aperture.to_lds(lds_ptr, vec, row, col, aperture.vec_width)

    _over_batches(aperture, base_row, block_rows, body)


def reader(addr, load):
    """Bind a tensor's address split to its load: `start -> (row, col) -> value`.

    Curried on `start` because the tile origin moves every KV iteration while
    the address closure and the load instruction do not. What comes out is the
    `read` argument every movement helper here takes, so the helpers never
    need to know how a tensor is addressed or which load it uses.

    Not an `Aperture` field: an aperture is placement, which is the same on
    every iteration, while this closes over the tile origin, which is not.
    """

    def at(start):
        def read(row, col):
            base64, off32 = addr(start, row, col)
            return load(base64, off32)

        return read

    return at


def read_batches(aperture, read, base_row, col):
    """VRAM -> registers: this thread's share of one tile, columns masked.

    No row guard, unlike `stage`. A distance-1 schedule carries the loaded
    vectors through the loop, so every batch has to produce a value whether
    or not its row exists; `publish` guards the store instead.
    """
    return [
        aperture.read_vec(read, aperture.batch_row(base_row, batch), col)
        for batch in range_constexpr(aperture.num_batches)
    ]


def read_batches_unmasked(aperture, read, base_row, col):
    """`read_batches` without the column zeroing. Addresses are still safe.

    For a tensor whose out-of-range columns reach nothing. That is the narrow
    forward's V: its garbage lands in O columns past `hdim_vo`, which the
    epilogue store drops, so zeroing it would be work with no reader -- and
    the configs that would pay are exactly the small padded ones (7-in-16,
    8-in-16, 40-in-48) where V is row-major. And a prefetch
    (`flex_gemm.gemm_prefetch`), whose columns `publish(..., zero_slack=True)`
    zeroes as it stores them.

    Named rather than a `mask_cols=False` argument, so the unusual case has to
    be spelled out at the call site instead of hiding in a keyword.
    """
    return [
        read(aperture.batch_row(base_row, batch), aperture.cols.safe(col))
        for batch in range_constexpr(aperture.num_batches)
    ]


# --------------------------------------------------------------------------
# The transposed V layout
# --------------------------------------------------------------------------


class TransposedTiling:
    """How V^T's 16(d) x 16(kv) blocks are spread over the waves.

    `global_load_tr_b128` transposes an 8x8 block of 16-bit elements across
    each group of 8 lanes, so one wave-wide load produces a 16(d) x 16(kv)
    block already in WMMA-operand order. This object owns the resulting
    tiling: how many blocks there are, how they map onto `l` and `wave_id`,
    and where this lane sits inside one.

    It is separate from `Aperture` for the reason §9.5 gives about K and V --
    per-tensor geometry belongs with its tensor -- taken one level further:
    this is per-*layout* geometry, live only when `V_LDS_LAYOUT` is
    "transposed", and folding it into the aperture would put fields on V that
    half the configs never read.

    The four lane offsets are two different mappings and must not be
    interchanged. The load pair says which address this lane supplies so the
    hardware transpose lands the right block; the store pair says where the
    lane's transposed result belongs in LDS.
    """

    __slots__ = (
        "d_blocks",
        "tiles",
        "loads",
        "needs_guard",
        "num_waves",
        "d_step",
        "kv_step",
        "wave_id",
        "load_d_off",
        "load_kv_off",
        "store_d_off",
        "store_kv_off",
    )

    def __init__(
        self,
        d_blocks,
        tiles,
        loads,
        needs_guard,
        num_waves,
        d_step,
        kv_step,
        wave_id,
        load_d_off,
        load_kv_off,
        store_d_off,
        store_kv_off,
    ):
        self.d_blocks = d_blocks
        self.tiles = tiles
        self.loads = loads
        self.needs_guard = needs_guard
        self.num_waves = num_waves
        self.d_step = d_step
        self.kv_step = kv_step
        self.wave_id = wave_id
        self.load_d_off = load_d_off
        self.load_kv_off = load_kv_off
        self.store_d_off = store_d_off
        self.store_kv_off = store_kv_off

    def tile(self, step):
        """Which V^T block this wave handles on step `l`."""
        return self.wave_id + fx.Index(step * self.num_waves)

    def origin(self, step):
        """`(d, kv)` of that block's top-left corner."""
        t = self.tile(step)
        return (t % self.d_blocks) * self.d_step, (t // self.d_blocks) * self.kv_step

    def overshoots(self, step):
        """const_expr: can step `l` leave some waves with no block?

        The tiling need not divide evenly across the waves; requiring it once
        forced BLOCK_DMODEL 160 down to 4 waves and cost it 89.1 -> 70.0
        TFLOPS. Only the final step or two can overshoot, so the earlier ones
        emit no branch.
        """
        return self.needs_guard and (step + 1) * self.num_waves > self.tiles


def read_transposed(aperture, tiling, read, col_extra=0):
    """VRAM -> registers through the hardware transpose, one vector per block.

    `col_extra` is the window offset (`chunk * VO_CHUNK_COLS` plus
    `D_OFFSET`); LDS indices stay window-relative, so it is added here and
    nowhere else.

    Columns are made safe but not zeroed, for the `read_batches_unmasked`
    reason -- and here there is a second one: after the transpose a lane's 8
    elements run along kv at a single d, so a column mask could only be
    whole-vector, not per element.
    """
    out = []
    for step in range_constexpr(tiling.loads):
        d_base, kv_base = tiling.origin(step)
        col = d_base + tiling.load_d_off
        if col_extra:
            col = fx.Index(col_extra) + col
        out.append(read(kv_base + tiling.load_kv_off, aperture.cols.safe(col)))
    return out


@flyc.jit
def publish_transposed(aperture, tiling, lds_ptr, vecs):
    """Registers -> LDS for the transposed layout.

    A tail wave with no block has still run its global load -- the address
    closure clamped the row, so it read in bounds -- and is simply not
    published.

    8 wide because that is what the transposed load returns, the WMMA operand
    shape, not because it is the cooperative-load width (§9.3).
    """

    def body(step):
        d_base, kv_base = tiling.origin(step)
        aperture.to_lds(
            lds_ptr,
            vecs[step],
            d_base + tiling.store_d_off,
            kv_base + tiling.store_kv_off,
            8,
        )

    for step in range_constexpr(tiling.loads):
        if const_expr(tiling.overshoots(step)):
            if tiling.tile(step) < fx.Index(tiling.tiles):
                body(step)
        else:
            body(step)


@flyc.jit
def write_v8(aperture, write, row, col, val, base=None):
    """Store one 8-wide chunk at (row, col), skipped if `col` is past `hdim`.

    Whole-chunk skipping rather than per-element masking, and that is exact
    rather than a compromise: the output's D pitch is a 16-byte multiple, so
    a chunk that straddles `hdim` lies entirely inside the tensor's own
    allocation. Columns in [hdim, ceil8(hdim)) receive computed-but-unused
    values, mirroring the pad region of the inputs, which the caller slices
    off. `col` is therefore *not* redirected the way a load's is -- inside the
    guard it is already in range.

    A free function and not an `Aperture` method, like `stage` and `publish`
    and unlike `read_v8`: writing `utils.write_v8(ap, ...)` keeps `ap` out of
    `_collect_assigned_vars` -- `ap.write_v8(...)` inside a dynamic `if`
    would be collected as region state and make the enclosing `scf.if` yield
    the aperture back.
    """
    if const_expr(not aperture.cols.active):
        write(row, col, val)
    else:
        if aperture.cols.chunk_valid(col, base):
            write(row, col, val)


# --------------------------------------------------------------------------
# f32 scratch aliased over the 16-bit LDS tile
# --------------------------------------------------------------------------
#
# The cross-shard S reduction needs f32 scratch, and the KV tile it borrows
# space from is `elem_dtype` (16-bit). There is no retyped view of a shared
# pointer, so the address is built by hand: `ptrtoint` on a shared pointer
# yields the 32-bit LDS offset, and the f32 element index is scaled into it.
#
# Plain functions taking both halves of the base, rather than an object: these
# are read inside the reduction's dynamic branches, and an object could not be
# live there (see "How to hand a helper object to kernel code" above). Both
# arguments are safe to hold in kernel-body variables -- one is an MLIR value,
# the other a `const_expr` int.


def lds_f32_ptr(lds_byte_base, byte0, index):
    """`!llvm.ptr<3>` at f32 element `index` of the scratch starting at `byte0`."""
    off = fx.Int32(byte0) + fx.Int32(index) * fx.Int32(4)
    addr = arith.addi(lds_byte_base, fx.as_ir_value(off))
    return _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), addr).result


def lds_f32_store(lds_byte_base, byte0, index, value):
    _llvm.StoreOp(fx.as_ir_value(value), lds_f32_ptr(lds_byte_base, byte0, index))


def lds_f32_load(lds_byte_base, byte0, index):
    return _llvm.LoadOp(ir.F32Type.get(), lds_f32_ptr(lds_byte_base, byte0, index)).result


def reduce_s_across_shards(
    s_accs,
    *,
    lds_byte_base,
    byte0,
    wave_id,
    lane,
    shard_id,
    q_tile_in_block,
    num_shards,
    f32_per_wave,
    warp_size,
    fastmath,
    barrier_before=False,
    barrier_after=True,
    in_order_pair=False,
):
    """Sum one Q row sub-tile's S accumulators across the QK shards, through LDS.

    Each shard-wave holds a partial sum over its own slice of BLOCK_DMODEL;
    the full S is their sum. Returns the reduced accumulators, same shape in.

    **Explicit partials, not `ds_add_f32`.** The atomic form measured 1055
    WMMA-equivalents against 54 for this, because every lane contends on the
    same address -- see `kernels/microbench/lds_reduce.py`. So each wave writes
    its own partials to a private slot, and then every wave reads the others'
    and adds them locally: two barriers and no contention.

    **One summation tree, the same on every shard.** All shards of a row must
    hold bitwise-equal S: each runs the softmax on its own copy, and their
    slices of the output (O, dQ) and the elements several of them store (dB)
    are only consistent if the copies agree. A shard reads its peers in XOR
    order, `shard_id ^ k`, and adds pairwise: offsets (0, 1), (2, 3), ..., then
    the pairs, and so on. Under the XOR map every level adds the same two
    aligned groups of shards on every shard, only with the operands swapped,
    and IEEE addition commutes, so all shards get the same bits. (The kernels
    this replaced added the peers in a rotated order, `shard_id + k`, which at
    4 shards gave one row's shards S a last bit apart.) A shard count that is
    not a power of two (the forward's `shards=3` arm, never shipped) reads
    every slot, its own too, and adds them in slot order: one load more. Both
    use adds the compiler may not re-associate
    (`FastMath.add_in_order`). At 2 shards the tree is the one add it always
    was, and the peer is spelled `(shard_id + 1) % 2`, as it was.

    **`in_order_pair`: the 2-shard add without `reassoc` too.** One add has no
    tree to re-associate, but with `reassoc` it can still be re-associated
    with what *follows* it, and there the operand order matters: each shard
    adds `own + peer`, so `(own + peer) - x` may become `(own - x) + peer`,
    which rounds differently on the two shards. dQ hits it (its S and dP sums
    feed `dP - delta` and the scale): at 2 shards dQ's shards disagreed on dS
    in the last bit and dB came out non-deterministic
    (`tests/test_head_dim_slices.py`). dQ and the forward pass True. (In the
    forward the sum feeds the scale and the bias add, and its 2-shard builds
    came out bitwise unchanged: the backend only commuted the pair there.
    True keeps a later schedule from doing more.)

    Called only when `num_shards > 1`, which on the current ladder is
    BLOCK_DMODEL 384 (forward: 2 shards; dQ: 4) and 512 (4). Every other width
    reduces nothing and never reaches here -- worth knowing when gating a change
    to it, since the usual 128 build does not execute a line of this.

    `barrier_before` and `barrier_after` place the scratch's guards for the
    region it aliases: a barrier before the slots are written (the region's
    last readers are done) and one after the peers are read (before the region
    is next written). The default suits scratch written into right after the
    caller's own barrier and rewritten right after the reduction.
    """
    s_flat = [fx.as_ir_value(Vec(a)[r]) for a in s_accs for r in range_constexpr(8)]

    if barrier_before:
        gpu.barrier()
    own = wave_id * fx.Index(f32_per_wave)
    for e in range_constexpr(len(s_flat)):
        lds_f32_store(lds_byte_base, byte0, own + fx.Index(e * warp_size) + lane, s_flat[e])
    gpu.barrier()

    base_group = q_tile_in_block * fx.Index(num_shards * f32_per_wave)

    # Without `reassoc`, or the compiler may re-associate the tree, and differently
    # on each shard's operand order. One add (2 shards) has no tree, but see
    # `in_order_pair`.
    add = fastmath.add if num_shards == 2 and not in_order_pair else fastmath.add_in_order

    def peer(k):
        if num_shards == 2:
            return base_group + ((shard_id + fx.Index(1)) % fx.Index(2)) * fx.Index(f32_per_wave)
        return base_group + (shard_id ^ fx.Index(k)) * fx.Index(f32_per_wave)

    pow2 = num_shards & (num_shards - 1) == 0
    for e in range_constexpr(len(s_flat)):
        if pow2:
            parts = [s_flat[e]] + [lds_f32_load(lds_byte_base, byte0, peer(k) + fx.Index(e * warp_size) + lane)
                                   for k in range(1, num_shards)]
            while len(parts) > 1:
                parts = [add(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]
            s_flat[e] = parts[0]
        else:
            # No XOR tree: every slot, the wave's own included, in slot order.
            acc = lds_f32_load(lds_byte_base, byte0, base_group + fx.Index(e * warp_size) + lane)
            for k in range(1, num_shards):
                slot = base_group + fx.Index(k * f32_per_wave + e * warp_size) + lane
                acc = add(acc, lds_f32_load(lds_byte_base, byte0, slot))
            s_flat[e] = acc
    if barrier_after:
        gpu.barrier()

    return [
        Vec.from_elements([fx.Float32(s_flat[st * 8 + r]) for r in range_constexpr(8)], fx.Float32).ir_value()
        for st in range_constexpr(len(s_accs))
    ]


def make_addr_pair(strides, head, batch_index, row_off, *, seqlen_k, seq_last, hoist, clamp, tile_rows=None):
    """Address builders for one tensor: `(tbase, toff, kv_addr)`.

    Q, K, V and O each get their own. They genuinely differ: K and V are
    whatever the caller allocated, and under MQA/GQA they carry `num_head_k`
    rather than `num_head_q`, so their head stride differs from Q's by
    construction. Assuming one shared layout is not a simplification, it is
    wrong.

    `hoist` and `clamp` are `const_expr` -- they select which code is emitted,
    not which branch runs. `tile_rows` (BLOCK_N, a power of two) is read only
    without the clamp.
    """
    # `row_off` is the varlen row offset, and it belongs in the
    # **64-bit base** rather than the 32-bit per-lane offset: on a
    # packed tensor it is a whole-batch quantity and overflows 32 bits
    # at realistic token counts (sdpa-varlen-plan.md section 5).
    # BHSD slot order: batch, head, sequence. See `_strides_of` in the kernel
    # for why the order is the ABI rather than a convenience.
    s_batch, s_head, s_seq = strides
    bh = batch_index * s_batch + head * s_head + row_off * s_seq

    def tbase(seq_start):
        """Uniform 64-bit element base for (batch, head, seq_start).

        `seq_start` is a position on whichever sequence axis this
        tensor is indexed by -- rows for Q/O, KV columns for K/V --
        since `make_addr_pair` builds one of these per tensor.
        """
        return bh + seq_start * s_seq

    def toff(row_in_tile, col):
        """Divergent 64-bit element offset inside the tile.

        64-bit because `row_in_tile * s_seq` genuinely does not fit in
        32: nothing requires the caller's tensor to be compact, and a
        view keeps its source's strides -- slicing `(1, 64, 16384,
        512)` f16, a 1 GiB tensor, down to eight heads leaves
        `s_seq = 8388608`, and 256 rows of that is exactly 2**31.

        It is worth keeping separate from `tbase` for callers outside
        the KV loop, where it is loop-invariant and LICM pays the
        64-bit width once. Inside the loop it is `kv_off` that decides
        whether that stays true.
        """
        return row_in_tile * s_seq + col

    def kv_off(ts, row_in_tile, col):
        """`toff` for a KV row, with the out-of-range row folded in.

        Two forms of the same value, and the whole difference is
        whether `row_in_tile * s_seq` stays loop-invariant.

        Recomputed (KV_ADDR_HOIST off) clamps the row first, so `row`
        depends on `ts`, which moves every KV iteration: the 64-bit
        multiply is loop-carried and re-emitted per load per
        iteration. At BLOCK_DMODEL 192 that is 14 `v_mul_lo_u32` and
        21 `v_add_co_u32` in the loop body, against 3 and 11 for the
        pre-64-bit kernel.

        Hoisted selects between two whole offsets instead, so both
        arms are loop-invariant per-lane values and the one uniform
        term is factored out of the select: the loop pays two adds and
        the select, and the multiply leaves it entirely. What it costs
        is one more 64-bit value live per cooperative load, which is
        why this is a knob and not simply the better form -- see
        `_KV_ADDR_HOIST_HEAD_DIMS` in the tuning module for where each
        one wins.

        The hoisted out-of-range arm sends the lane to its own column
        in row `ts`, the tile's first row, rather than to the last row
        of the sequence: any in-bounds address will do, since the
        value is discarded, and this one shares `ts * s_seq` with the
        in-range arm. `col` and not the literal `0`, which is equally
        in bounds and needs no register of its own -- the 0 arm holds
        one value fewer live and still spills *more*, 272 bytes of
        scratch against 44 at BLOCK_DMODEL 192, for 0.863 against
        1.172 on the same baseline. Re-measure before changing it.

        Each form states the bounds predicate its own way, and that is
        deliberate rather than untidy. `row_in_tile < seqlen_k - ts`
        puts the whole uniform half on one side, so it is one compare
        against an SGPR instead of a divergent 64-bit add and compare
        -- but only the hoisted form is free to use it, because the
        recomputed one needs `seq_last - ts` for its clamp anyway and
        because keeping it verbatim is what makes a knob-off build
        bitwise identical to the kernel before this knob existed.
        """
        if not hoist:
            in_range = (ts + row_in_tile) < seqlen_k
            row = fx.Index(in_range.select(row_in_tile, seq_last - ts))
            return toff(row, col)
        # `ts < seqlen_k` always -- it is either start_k, which the
        # caller's branch tested, or seq_last -- so this cannot wrap.
        in_range = row_in_tile < (seqlen_k - ts)
        return fx.Index(in_range.select(toff(row_in_tile, col), col))

    def kv_addr(start_k, row_in_tile, col):
        """(uniform base, divergent offset) for a KV row, clamped in bounds.

        At K_PREFETCH_DIST == 1 the loop runs one tile ahead, so the final
        iteration addresses a tile past the end of the sequence; the unguarded
        cooperative load also addresses rows past BLOCK_N. Clamp start_k
        first, then send any row still past the end to the last row of the
        sequence. The values are never consumed; the clamp exists only so the
        address stays inside the allocation.

        With both prefetch distances 0 and no load guard there is no over-read
        -- BLOCK_N divides BLOCK_M and the tail is masked -- so `clamp` is
        false and this is pure VALU saved.

        `clamp` false is also the forward's `unsafe_no_kv_clamp`, whose
        precondition is `seqlen_k % BLOCK_N == 0`, and nothing more: every
        tile the loop walks is then whole, so no row of it needs the clamp.
        Two reads still leave the tile, and each gets a fix that costs no VALU
        in the loop:
        - the prefetch past the last tile: a tile starting at or past seqlen_k
          is sent to the first one (a uniform select);
        - a cooperative load whose batches overshoot BLOCK_N rows (widths such
          as 80 and 384, or 16 with more threads than the tile has elements),
          and a transposed load's tail wave: the row wraps into the tile,
          `row_in_tile % BLOCK_N`, which depends on the lane alone and is
          hoisted out of the loop.
        Both read rows nobody consumes; they only keep the address inside the
        sequence, and so inside the allocation.
        """
        if not clamp:
            assert tile_rows and tile_rows & (tile_rows - 1) == 0, tile_rows
            ts = fx.Index((start_k < seqlen_k).select(start_k, fx.Index(0)))
            return tbase(ts), toff(row_in_tile % fx.Index(tile_rows), col)
        ts = fx.Index((start_k < seqlen_k).select(start_k, seq_last))
        return tbase(ts), kv_off(ts, row_in_tile, col)

    return tbase, toff, kv_addr

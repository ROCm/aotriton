# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tensor I/O of the gfx1201 attention kernels: global loads and stores through
flat pointers, and a `flex_gemm` accumulator or an LSE row to global memory.

Addresses are split as the rest of the kernels split them: a 64-bit base
uniform across the wave plus a divergent 64-bit offset (`utils.split_ptr`), so
`SelectGlobalSAddr` keeps the base in SGPRs. Stores with a run-time guard are
`@flyc.jit` with the guarded part in a free function: under a run-time `if` a
method call on a local would make it branch state.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from kernels.common import buffer_ops

from fmha_utils import bitcast_i32

from . import utils

LN2 = 0.6931471824645996    # matches AOTriton's literal exactly


def pointer_load(result_type, ptr):
    return _llvm.LoadOp(result_type, utils.llvm_value(ptr)).result


def pointer_store(value, ptr):
    return _llvm.StoreOp(utils.llvm_value(value), utils.llvm_value(ptr))


def load_vec(ptr, base64, off, width, elem):
    """`width` elements at `ptr + base64 + off` (elements of `elem`)."""
    return pointer_load(Vec.make_type(width, elem), utils.split_ptr(ptr, base64, off, elem.ir_type))


def store_vec(ptr, base64, off, val, elem):
    pointer_store(val, utils.split_ptr(ptr, base64, off, elem.ir_type))


def load_elem(ptr, index, elem):
    """One element at `ptr + index`."""
    return pointer_load(elem.ir_type, buffer_ops.get_element_ptr(ptr, fx.Int64(index), elem_type=elem.ir_type))


def store_elem(ptr, index, val, elem):
    """One element at `ptr + index`."""
    pointer_store(val, buffer_ops.get_element_ptr(ptr, fx.Int64(index), elem_type=elem.ir_type))


@flyc.jit
def store_acc(fm, accs, scale_v, ok, ap, write, row, *, col0, klane, elem, d_offset=0):
    """Accumulators `accs` (output tiles of 16 columns: a lane holds columns
    col0 + 16 o + 8 klane + [0, 8) of `row`) times `scale_v`, as one v8 store
    per tile through `write(row, col, val)`, if `ok`; a tile past the head dim
    (`ap.cols`) is skipped whole (`utils.write_v8`). `d_offset`: the V/O window's
    first column."""
    if ok:
        _store_tiles(fm, accs, scale_v, ap, write, row, col0, klane, elem, d_offset)


def _store_tiles(fm, accs, scale_v, ap, write, row, col0, klane, elem, d_offset):
    for o in range_constexpr(len(accs)):
        v = fm.mul(accs[o], scale_v)
        v16 = Vec(v).to(elem).ir_value()
        d = col0 + fx.Index(o * 16) + klane * 8
        if const_expr(d_offset):
            d = fx.Index(d_offset) + d
        utils.write_v8(ap, write, row, d, v16)


@flyc.jit
def store_lse(fm, lse_ptr, writer, in_bounds, m, l, rows, addressing):  # noqa: E741
    """LSE of each row sub-tile's running (m, l), stored where `writer &
    in_bounds[qt]`; `addressing(row)` gives the element offset of `rows[qt]`."""
    for qt in range_constexpr(len(m)):
        do_store = writer & in_bounds[qt]
        if do_store:
            _lse_row(fm, lse_ptr, m[qt], l[qt], rows[qt], addressing)


@flyc.jit
def _lse_row(fm, lse_ptr, m, l, row, addressing):  # noqa: E741
    f32 = ir.F32Type.get()
    lse = fm.mul(fm.add(m, rocdl.log(f32, fx.as_ir_value(l))), fx.Float32(LN2))
    # l is bit-exactly 0 on a row with no key: test the bits, integer compares
    # lower predictably.
    lse = fx.Float32(lse) if bitcast_i32(fx.Float32(l)) != fx.Int32(0) else fx.Float32(float('inf'))
    off = addressing(row)
    pointer_store(lse, buffer_ops.get_element_ptr(utils.pointer_to_llvm_ptr(lse_ptr), fx.Int64(off), elem_type=f32))

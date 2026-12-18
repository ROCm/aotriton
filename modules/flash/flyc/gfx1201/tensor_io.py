# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tensor I/O of the gfx1201 attention kernels: global loads and stores through
flat pointers, and an LSE row to global memory.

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
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec
from kernels.common import buffer_ops

from fmha_utils import bitcast_i32

from . import utils

LN2 = 0.6931471824645996    # matches AOTriton's literal exactly


def pointer_load(result_type, ptr):
    return _llvm.LoadOp(result_type, utils.llvm_value(ptr)).result


def pointer_store(value, ptr, nontemporal=None):
    """`nontemporal`: a streaming store, written once and not read back soon."""
    return _llvm.StoreOp(utils.llvm_value(value), utils.llvm_value(ptr), nontemporal=nontemporal)


def load_vec(ptr, base64, off, width, elem):
    """`width` elements at `ptr + base64 + off` (elements of `elem`)."""
    return pointer_load(Vec.make_type(width, elem), utils.split_ptr(ptr, base64, off, elem.ir_type))


def store_vec(ptr, base64, off, val, elem, nontemporal=None):
    pointer_store(val, utils.split_ptr(ptr, base64, off, elem.ir_type), nontemporal)


def load_elem(ptr, index, elem):
    """One element at `ptr + index`."""
    return pointer_load(elem.ir_type, buffer_ops.get_element_ptr(ptr, fx.Int64(index), elem_type=elem.ir_type))


def store_elem(ptr, index, val, elem):
    """One element at `ptr + index`."""
    pointer_store(val, buffer_ops.get_element_ptr(ptr, fx.Int64(index), elem_type=elem.ir_type))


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



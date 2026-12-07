#!/usr/bin/env python
# Copyright © 2023-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
bwd_inner_dq's loop with dS (in dQ = dS K) and P (in Y = P K) entering their dots as
hi = rnd(x) and lo = rnd(x - hi), plus the row sums of dS and P. bwd_kernel_dq_exact
uses Y and the sums to correct Delta.
"""

import triton
import triton.language as tl
from dropout import fast_dropout_mask
from triton.language.extra import libdevice
from composed_tensors import (
    composed_load_with_offset,
    composed_dot_both,
    composed_dot_rhs,
)


@triton.jit
def _hi_lo(x, dtype: tl.constexpr):
    hi = x.to(dtype)
    lo = (x - hi.to(tl.float32)).to(dtype)
    return hi, lo


@triton.jit
def bwd_inner_dq_exact(
    dq0, dq1, dq2,
    y0, y1, y2,
    rsum, psum,
    qk_scale,
    q0, q1, q2,
    kt_ptrs0, kt_ptrs1, kt_ptrs2,
    k_stride,
    vt_ptrs0, vt_ptrs1, vt_ptrs2,
    v_stride,
    do0, do1, do2,
    Di, l_i,
    seqlen_q, seqlen_k, hdim_qk, hdim_vo,
    start_q, nblocks_1, nblocks_2, Block_range_1, Block_range_2,
    idropout_p, dropout_scale, philox_seed, batch_philox_offset, philox_offset_stride,
    window_left : 'i32',
    window_right : 'i32',
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL0: tl.constexpr,
    BLOCK_DMODEL1: tl.constexpr,
    BLOCK_DMODEL2: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FULL_BLOCKS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    ENABLE_DROPOUT: tl.constexpr,
    PADDED_HEAD: tl.constexpr,
):
    tl.static_assert(BLOCK_M > 1, 'bwd_inner_dq_exact needs BLOCK_M > 1')
    NUM_STAGES: tl.constexpr = None if FULL_BLOCKS else 1
    T_io: tl.constexpr = q0.type.element_ty

    offs_q = start_q + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_N)

    for block_index in range(nblocks_1+nblocks_2, num_stages=NUM_STAGES):
        if Block_range_2 is None:
            start_ki = block_index + Block_range_1
        else:
            start_ki = block_index + Block_range_1 if block_index < nblocks_1 else (block_index - nblocks_1 + Block_range_2)
        start_k = start_ki * BLOCK_N
        PADDED_SEQ : tl.constexpr = not FULL_BLOCKS

        kt0, kt1, kt2 = composed_load_with_offset(kt_ptrs0, kt_ptrs1, kt_ptrs2,
                                                  start_k, k_stride, offs_k,
                                                  BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                  seqlen_k, hdim_qk,
                                                  other=0.0,
                                                  PADDED_ROW=PADDED_SEQ,
                                                  PADDED_COL=PADDED_HEAD,
                                                  TRANSPOSED=True)
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        if not FULL_BLOCKS or IS_CAUSAL:
            mask = tl.full([BLOCK_M, BLOCK_N], True, dtype=tl.int1)
            MS = offs_q
            NS = offs_k + start_k
            if not FULL_BLOCKS: # Potentially for all blocks in the loop
                q_mask = (MS[:, None] < seqlen_q)
                mask = mask & q_mask
            if start_k + BLOCK_N > seqlen_k: # Only one block at most
                k_mask = (NS[None, :] < seqlen_k)
                mask = mask & k_mask
            if IS_CAUSAL:
                right_mask = MS[:, None] + window_right >= NS[None, :]
                mask = mask & right_mask
                left_mask = MS[:, None] - window_left <= NS[None, :]
                mask = mask & left_mask
            qk = tl.where(mask, qk, float("-inf"))

        qk += (qk_scale * tl.dot(q0, kt0))
        if BLOCK_DMODEL1 > 0 : qk += (qk_scale * tl.dot(q1, kt1))
        if BLOCK_DMODEL2 > 0 : qk += (qk_scale * tl.dot(q2, kt2))
        p = tl.math.exp2(qk - l_i[:, None])

        if not FULL_BLOCKS or IS_CAUSAL:
            if qk_scale == 0.0:
                p = tl.where(libdevice.isnan(p), 0.0, p)

        vt0, vt1, vt2 = composed_load_with_offset(vt_ptrs0, vt_ptrs1, vt_ptrs2,
                                                  start_k, v_stride, offs_k,
                                                  BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                  seqlen_k, hdim_vo,
                                                  other=0.0,
                                                  PADDED_ROW=PADDED_SEQ,
                                                  PADDED_COL=PADDED_HEAD,
                                                  TRANSPOSED=True)
        dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        dp = composed_dot_both(do0, do1, do2,
                               vt0, vt1, vt2,
                               dp,
                               BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
        if ENABLE_DROPOUT:
            keep = fast_dropout_mask(philox_seed, idropout_p,
                                     batch_philox_offset,
                                     start_q, start_k,
                                     BLOCK_M, BLOCK_N, philox_offset_stride)
            dp = tl.where(keep, dp * dropout_scale, 0)
        ds = p * (dp - Di[:, None])
        k0 = tl.trans(kt0)
        k1 = tl.trans(kt1) if BLOCK_DMODEL1 > 0 else kt1
        k2 = tl.trans(kt2) if BLOCK_DMODEL2 > 0 else kt2
        rsum += tl.sum(ds, axis=1)
        psum += tl.sum(p, axis=1)
        ds_hi, ds_lo = _hi_lo(ds, T_io)
        dq0, dq1, dq2 = composed_dot_rhs(ds_hi,
                                         k0, k1, k2,
                                         dq0, dq1, dq2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
        dq0, dq1, dq2 = composed_dot_rhs(ds_lo,
                                         k0, k1, k2,
                                         dq0, dq1, dq2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
        p_hi, p_lo = _hi_lo(p, T_io)
        y0, y1, y2 = composed_dot_rhs(p_hi,
                                      k0, k1, k2,
                                      y0, y1, y2,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
        y0, y1, y2 = composed_dot_rhs(p_lo,
                                      k0, k1, k2,
                                      y0, y1, y2,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    return dq0, dq1, dq2, y0, y1, y2, rsum, psum

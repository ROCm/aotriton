#!/usr/bin/env python
# Copyright © 2023-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
bwd_inner_dk_dv's loop with P (in dV = P^T dO) and dS (in dK = dS^T Q) entering their
dots as hi = rnd(x) and lo = rnd(x - hi).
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
def bwd_inner_dk_dv_exact(
    dk0, dk1, dk2,
    dv0, dv1, dv2,
    qk_scale,
    q_ptrs0, q_ptrs1, q_ptrs2,
    q_stride,
    kt0, kt1, kt2, vt0, vt1, vt2,
    do_ptrs0, do_ptrs1, do_ptrs2,
    do_stride,
    l_ptrs,
    D_ptrs,
    lse_pitch,
    seqlen_q, seqlen_k, hdim_qk, hdim_vo,
    start_k, nblocks_1, nblocks_2, Block_range_1, Block_range_2,
    idropout_p, dropout_scale, philox_seed, batch_philox_offset, philox_offset_stride,
    window_left,
    window_right,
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
    NUM_STAGES: tl.constexpr = None if FULL_BLOCKS else 1
    tl.static_assert(BLOCK_M > 1, 'bwd_inner_dk_dv_exact needs BLOCK_M > 1')
    T_io: tl.constexpr = q_ptrs0.dtype.element_ty

    offs_k = start_k + tl.arange(0, BLOCK_N)
    offs_q = tl.arange(0, BLOCK_M)

    for block_index in range(nblocks_1+nblocks_2, num_stages=NUM_STAGES):
        if Block_range_2 is None:
            start_qi = block_index + Block_range_1
        else:
            start_qi = block_index + Block_range_1 if block_index < nblocks_1 else (block_index - nblocks_1 + Block_range_2)
        start_q = start_qi * BLOCK_M

        offs_q_curr = offs_q[:, None] + start_q # (BLOCK_M, 1)
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        PADDED_SEQ : tl.constexpr = not FULL_BLOCKS
        q0, q1, q2 = composed_load_with_offset(q_ptrs0, q_ptrs1, q_ptrs2,
                                               start_q, q_stride, offs_q,
                                               BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                               seqlen_q, hdim_qk,
                                               other=0.0,
                                               PADDED_ROW=PADDED_SEQ,
                                               PADDED_COL=PADDED_HEAD,
                                               TRANSPOSED=False)

        if not FULL_BLOCKS or IS_CAUSAL:
            mask = tl.full([BLOCK_M, BLOCK_N], True, dtype=tl.int1)
            MS = offs_q + start_q
            NS = offs_k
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

        # Check for OOB accesses on D and LSE
        if FULL_BLOCKS:
            Di = tl.load(D_ptrs + offs_q_curr * lse_pitch)
            l_i = tl.load(l_ptrs + offs_q_curr * lse_pitch)
        else:
            d_lse_ptrs_mask = offs_q_curr < seqlen_q
            Di = tl.load(D_ptrs + offs_q_curr * lse_pitch,
                         mask=d_lse_ptrs_mask,
                         other=0.0)
            l_i = tl.load(l_ptrs + offs_q_curr * lse_pitch,
                          mask=d_lse_ptrs_mask,
                          other=0.0)
        RCP_LN2: tl.constexpr = 1.4426950408889634
        l_i *= RCP_LN2
        p = tl.math.exp2(qk - l_i) # (BLOCK_M, BLOCK_N)

        if not FULL_BLOCKS or IS_CAUSAL:
            if qk_scale == 0.0:
                p = tl.where(libdevice.isnan(p), 0.0, p)
        if ENABLE_DROPOUT:
            keep = fast_dropout_mask(philox_seed, idropout_p,
                                     batch_philox_offset,
                                     start_q, start_k,
                                     BLOCK_M, BLOCK_N, philox_offset_stride)
            # CAVEAT: do NOT update p, ds needs the original p
            p_dropped = tl.where(keep, p * dropout_scale, 0.0)
        else:
            p_dropped = p

        do0, do1, do2 = composed_load_with_offset(do_ptrs0, do_ptrs1, do_ptrs2,
                                                  start_q, do_stride, offs_q,
                                                  BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                  seqlen_q, hdim_vo,
                                                  other=0.0,
                                                  PADDED_ROW=PADDED_SEQ,
                                                  PADDED_COL=PADDED_HEAD,
                                                  TRANSPOSED=False)

        # composed_dot_rhs rounds its lhs to T_io, so each pair of dots takes hi and lo.
        dv0, dv1, dv2 = composed_dot_rhs(p_dropped,
                                         do0, do1, do2,
                                         dv0, dv1, dv2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                         TRANSPOSE_LHS=True)
        p_lo = p_dropped - p_dropped.to(T_io).to(tl.float32)
        dv0, dv1, dv2 = composed_dot_rhs(p_lo,
                                         do0, do1, do2,
                                         dv0, dv1, dv2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                         TRANSPOSE_LHS=True)

        dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        dp += composed_dot_both(do0, do1, do2,
                                vt0, vt1, vt2,
                                dp,
                                BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
        if ENABLE_DROPOUT:
            dp = tl.where(keep, dp * dropout_scale, 0)
        ds = p * (dp - Di) # (BLOCK_M, BLOCK_N)
        dk0, dk1, dk2 = composed_dot_rhs(ds,
                                         q0, q1, q2,
                                         dk0, dk1, dk2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                         TRANSPOSE_LHS=True)
        ds_lo = ds - ds.to(T_io).to(tl.float32)
        dk0, dk1, dk2 = composed_dot_rhs(ds_lo,
                                         q0, q1, q2,
                                         dk0, dk1, dk2,
                                         BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                         TRANSPOSE_LHS=True)
    return dk0, dk1, dk2, dv0, dv1, dv2

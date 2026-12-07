#!/usr/bin/env python
# Copyright © 2023-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
bwd_kernel_dq for the exact backward (triton_split_exact). It runs before
bwd_kernel_dk_dv_exact. With D' = rowsum(dO * Out) from bwd_preprocess and
dS' = P (dP - D'), sum_j dS_ij = 0 gives c = sum_j dS'_ij / sum_j P_ij = D - D'.
The kernel stores dQ = sm_scale (sum_j dS'_ij K_j - c sum_j P_ij K_j) and writes
D' + c back to D for bwd_kernel_dk_dv_exact (ROCm/aotriton#253).
"""

import triton
import triton.language as tl
from bwd_inner_dq_exact import bwd_inner_dq_exact
from fwd_kernel import remap_xcd
from dropout import PHILOX_RN_PER_OFFSET
from varlen_bits import (
    decode_addressing,
    lse_token_pitch,
    lse_row_addressing,
)
from masked_load_store import (
    is_closed_interval_empty,
    parse_window,
    calculate_intervals,
    closed_interval_size,
)
from composed_tensors import (
    composed_zeros_2d,
    composed_ptrs,
    composed_load,
    composed_to,
    composed_store,
    composed_mul_lhs,
    composed_mul_acc,
)

@triton.jit
def bwd_kernel_dq_exact(
    Q, K, V, sm_scale, DO,
    DQ,
    L,
    D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_doz, stride_doh, stride_dom, stride_dok,
    stride_dqz, stride_dqh, stride_dqm, stride_dqk,
    num_head_q : 'i32',
    num_head_k : 'i32',
    seqinfo_q0,
    seqinfo_k0,
    varlen_bits,   # see varlen_bits.py; 0 means dense on both sides
    max_seqlen_q,
    max_seqlen_k,
    seqinfo_q1,
    seqinfo_k1,
    hdim_qk : 'i32',
    hdim_vo : 'i32',
    dropout_p : tl.float32,
    philox_seed_ptr,
    philox_offset1 : '*u64',
    philox_offset2 : 'u64',
    # Windowed Attention
    Window_left : 'i32',
    Window_right : 'i32',
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL_TYPE: tl.constexpr,
    ENABLE_DROPOUT: tl.constexpr,
    PADDED_HEAD: tl.constexpr,
    BIAS_TYPE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    RCP_LN2: tl.constexpr = 1.4426950408889634
    tl.static_assert(BLOCK_DMODEL > 0, 'BLOCK_DMODEL must be greater than 0')
    BLOCK_DMODEL_R0 : tl.constexpr = BLOCK_DMODEL
    BLOCK_DMODEL0 : tl.constexpr = 2 ** (BLOCK_DMODEL_R0.bit_length() - 1)
    BLOCK_DMODEL_R1 : tl.constexpr = BLOCK_DMODEL_R0 - BLOCK_DMODEL0
    BLOCK_DMODEL1 : tl.constexpr = 2 ** (BLOCK_DMODEL_R1.bit_length() - 1) if BLOCK_DMODEL_R1 > 0 else 0
    BLOCK_DMODEL_R2 : tl.constexpr = BLOCK_DMODEL_R1 - BLOCK_DMODEL1
    BLOCK_DMODEL2 : tl.constexpr = 2 ** (BLOCK_DMODEL_R2.bit_length() - 1) if BLOCK_DMODEL_R2 > 0 else 0
    BLOCK_DMODEL_R3 : tl.constexpr = BLOCK_DMODEL_R2 - BLOCK_DMODEL2

    tl.static_assert(BLOCK_DMODEL_R3 == 0, f'BLOCK_DMODEL = {BLOCK_DMODEL} = 0b{BLOCK_DMODEL:b} cannot be factored into <= 3 power of two values')
    tl.static_assert(BLOCK_DMODEL1 > 0 or BLOCK_DMODEL2 == 0, 'Only trailing BLOCK_DMODELx can be 0')
    # BIAS_TYPE stays a functional so that a call with a bias finds no image.
    tl.static_assert(BIAS_TYPE == 0, 'bwd_kernel_dq_exact is compiled without bias')
    IS_CAUSAL : tl.constexpr = CAUSAL_TYPE != 0

    philox_seed = 0
    philox_offset_base = philox_offset2
    philox_offset_stride = tl.cdiv(max_seqlen_k, PHILOX_RN_PER_OFFSET)
    if ENABLE_DROPOUT:
        philox_seed = tl.load(philox_seed_ptr)
        philox_offset_base += tl.load(philox_offset1)
    off_h_q = remap_xcd(tl.program_id(0), num_head_q, NUM_XCDS=NUM_XCDS)
    start_q = tl.program_id(1) * BLOCK_M
    off_h_k = off_h_q if num_head_q == num_head_k else off_h_q // (num_head_q // num_head_k)
    off_z = tl.program_id(2) # batch index
    num_z = tl.num_programs(2)
    off_zh = off_z * num_head_q + off_h_q * 1
    offs_q = start_q + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Q and K decode independently: batch_index covers Q, DO, DQ, L and D,
    # while k_batch_index covers K and V. num_z is N, the sequence count.
    seqlen_q, q_row_off, batch_index = decode_addressing(
            varlen_bits, 0, max_seqlen_q, seqinfo_q0, seqinfo_q1, off_z)
    seqlen_k, k_row_off, k_batch_index = decode_addressing(
            varlen_bits, 8, max_seqlen_k, seqinfo_k0, seqinfo_k1, off_z)
    lse_tokens = lse_token_pitch(varlen_bits, max_seqlen_q,
                                 seqinfo_q0, seqinfo_q1, num_z)
    # Inert for dense, where the grid is exactly cdiv(max_seqlen_q, BLOCK_M).
    if start_q >= seqlen_q:
        return

    q_ptrs0, q_ptrs1, q_ptrs2 = composed_ptrs(Q,
                                              stride_qz, stride_qh, stride_qm, stride_qk,
                                              batch_index, off_h_q, q_row_off + offs_q,
                                              BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    if start_q + BLOCK_M <= seqlen_q:
        q0, q1, q2 = composed_load(q_ptrs0, q_ptrs1, q_ptrs2,
                                   offs_q,
                                   BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                   seqlen_q, hdim_qk,
                                   other=0.0,
                                   PADDED_ROW=False,
                                   PADDED_COL=PADDED_HEAD,
                                   TRANSPOSED=False)
    else:
        q0, q1, q2 = composed_load(q_ptrs0, q_ptrs1, q_ptrs2,
                                   offs_q,
                                   BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                   seqlen_q, hdim_qk,
                                   other=0.0,
                                   PADDED_ROW=True,
                                   PADDED_COL=PADDED_HEAD,
                                   TRANSPOSED=False)
    qk_scale = sm_scale * RCP_LN2
    kt_ptrs0, kt_ptrs1, kt_ptrs2 = composed_ptrs(K,
                                                 stride_kz, stride_kh, stride_kn, stride_kk,
                                                 k_batch_index, off_h_k, k_row_off + offs_n,
                                                 BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                 TRANSPOSED=True)
    vt_ptrs0, vt_ptrs1, vt_ptrs2 = composed_ptrs(V,
                                                 stride_vz, stride_vh, stride_vk, stride_vn,
                                                 k_batch_index, off_h_k, k_row_off + offs_n,
                                                 BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                                 TRANSPOSED=True)

    do_ptrs0, do_ptrs1, do_ptrs2 = composed_ptrs(DO,
                                                 stride_doz, stride_doh, stride_dom, stride_dok,
                                                 batch_index, off_h_q, q_row_off + offs_q,
                                                 BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    if start_q + BLOCK_M <= seqlen_q:
        do0, do1, do2 = composed_load(do_ptrs0, do_ptrs1, do_ptrs2,
                                      offs_q,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_q, hdim_vo,
                                      other=0.0,
                                      PADDED_ROW=False,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=False)
    else:
        do0, do1, do2 = composed_load(do_ptrs0, do_ptrs1, do_ptrs2,
                                      offs_q,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_q, hdim_vo,
                                      other=0.0,
                                      PADDED_ROW=True,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=False)
    lse_base, lse_pitch = lse_row_addressing(varlen_bits, batch_index, off_h_q,
                                             num_head_q, lse_tokens, q_row_off)
    D_ptrs = D + lse_base
    l_ptrs = L + lse_base
    if ENABLE_DROPOUT:
        batch_philox_offset = philox_offset_base + off_zh * max_seqlen_q * philox_offset_stride
    else:
        batch_philox_offset = 0

    dq_offset = batch_index * stride_dqz + off_h_q * stride_dqh + q_row_off * stride_dqm
    DQ += dq_offset

    window_left, window_right = parse_window(IS_CAUSAL,
                                             CAUSAL_TYPE,
                                             Window_left,
                                             Window_right,
                                             seqlen_q,
                                             seqlen_k,
                                             varlen_bits)
    mask_on_seq_q = (start_q + BLOCK_M > seqlen_q)
    lb_lo, lb_hi, fb_lo, fb_hi, rb_lo, rb_hi = \
            calculate_intervals(IS_CAUSAL,
                                CAUSAL_TYPE,
                                window_left,
                                window_right,
                                start_q,
                                seqlen_q,
                                seqlen_k,
                                mask_on_seq_q,
                                BLOCK_M,
                                BLOCK_N)
    lb_empty = is_closed_interval_empty(lb_lo, lb_hi)
    rb_empty = is_closed_interval_empty(rb_lo, rb_hi)
    fb_empty = is_closed_interval_empty(fb_lo, fb_hi)

    d_lse_ptrs_mask = offs_q < seqlen_q
    Di = tl.load(D_ptrs + offs_q * lse_pitch, mask=d_lse_ptrs_mask, other=0.0)
    l_i = tl.load(l_ptrs + offs_q * lse_pitch, mask=d_lse_ptrs_mask, other=0.0) * RCP_LN2

    idropout_p = ((dropout_p - 0.5) * 0xFFFFFFFF).to(tl.int32) if ENABLE_DROPOUT else 0
    dropout_scale = 1.0 / (1.0 - dropout_p) if ENABLE_DROPOUT else 1.0
    dq0, dq1, dq2 = composed_zeros_2d(BLOCK_M, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    y0, y1, y2 = composed_zeros_2d(BLOCK_M, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    rsum = tl.zeros([BLOCK_M], dtype=tl.float32)
    psum = tl.zeros([BLOCK_M], dtype=tl.float32)
    if not fb_empty:
        nblocks_1 = closed_interval_size(fb_lo, fb_hi)
        dq0, dq1, dq2, y0, y1, y2, rsum, psum = bwd_inner_dq_exact(
            dq0, dq1, dq2,
            y0, y1, y2,
            rsum, psum,
            qk_scale,
            q0, q1, q2,
            kt_ptrs0, kt_ptrs1, kt_ptrs2,
            stride_kn,
            vt_ptrs0, vt_ptrs1, vt_ptrs2,
            stride_vk,
            do0, do1, do2,
            Di, l_i,
            seqlen_q, seqlen_k, hdim_qk, hdim_vo,
            start_q, nblocks_1, 0, fb_lo, None,
            idropout_p, dropout_scale, philox_seed, batch_philox_offset, philox_offset_stride,
            window_left,
            window_right,
            BLOCK_M,
            BLOCK_DMODEL0,
            BLOCK_DMODEL1,
            BLOCK_DMODEL2,
            BLOCK_N,
            True,  # FULL_BLOCKS
            False,  # CAUSAL_TYPE has zero effect for full blocks
            ENABLE_DROPOUT,
            PADDED_HEAD)

    if not (lb_empty and rb_empty):
        tl.debug_barrier()
        nblocks_1 = closed_interval_size(lb_lo, lb_hi)
        nblocks_2 = closed_interval_size(rb_lo, rb_hi)
        dq0, dq1, dq2, y0, y1, y2, rsum, psum = bwd_inner_dq_exact(
            dq0, dq1, dq2,
            y0, y1, y2,
            rsum, psum,
            qk_scale,
            q0, q1, q2,
            kt_ptrs0, kt_ptrs1, kt_ptrs2,
            stride_kn,
            vt_ptrs0, vt_ptrs1, vt_ptrs2,
            stride_vk,
            do0, do1, do2,
            Di, l_i,
            seqlen_q, seqlen_k, hdim_qk, hdim_vo,
            start_q, nblocks_1, nblocks_2, lb_lo, rb_lo,
            idropout_p, dropout_scale, philox_seed, batch_philox_offset, philox_offset_stride,
            window_left,
            window_right,
            BLOCK_M,
            BLOCK_DMODEL0,
            BLOCK_DMODEL1,
            BLOCK_DMODEL2,
            BLOCK_N,
            False,  # FULL_BLOCKS
            CAUSAL_TYPE,
            ENABLE_DROPOUT,
            PADDED_HEAD)
    # c = D - D', the error of bwd_preprocess's Delta (0 on rows without a live key)
    corr = tl.where(psum > 0.0, rsum / psum, 0.0)
    dq0, dq1, dq2 = composed_mul_acc(y0, y1, y2,
                                     -corr[:, None],
                                     dq0, dq1, dq2,
                                     BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    Di = Di + corr
    tl.store(D_ptrs + offs_q * lse_pitch, Di, mask=d_lse_ptrs_mask)
    dq0, dq1, dq2 = composed_mul_lhs(dq0, dq1, dq2,
                                     sm_scale,
                                     BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    dq0, dq1, dq2 = composed_to(dq0, dq1, dq2, dq0.type.element_ty)
    composed_store(dq0, dq1, dq2,
                   BLOCK_M,
                   BLOCK_DMODEL0,
                   BLOCK_DMODEL1,
                   BLOCK_DMODEL2,
                   o_base=DQ,
                   o_start_row=start_q,
                   o_start_col=0,
                   o_rows=seqlen_q,
                   o_cols=hdim_qk,
                   stride_row=stride_dqm,
                   stride_col=stride_dqk)

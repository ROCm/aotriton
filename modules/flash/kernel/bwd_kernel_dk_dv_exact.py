#!/usr/bin/env python
# Copyright © 2023-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
bwd_kernel_dk_dv for the exact backward (triton_split_exact). It reads the Delta
that bwd_kernel_dq_exact corrected, and carries dS and P into their dots as hi + lo.
"""

import triton
import triton.language as tl
from bwd_inner_dk_dv_exact import bwd_inner_dk_dv_exact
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
)

@triton.jit
def bwd_kernel_dk_dv_exact(
    Q, K, V, sm_scale, DO,
    DK, DV,
    L,
    D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_doz, stride_doh, stride_dom, stride_dok,
    stride_dkz, stride_dkh, stride_dkn, stride_dkk,
    stride_dvz, stride_dvh, stride_dvk, stride_dvn,
    num_head_q : 'i32',
    num_head_k : 'i32',
    seqinfo_q0,
    seqinfo_k0,
    varlen_bits : 'i32',    # see varlen_bits.py; 0 means dense on both sides
    max_seqlen_q : 'i32',
    max_seqlen_k : 'i32',
    seqinfo_q1,
    seqinfo_k1,
    hdim_qk : 'i32',
    hdim_vo : 'i32',
    dropout_p : tl.float32,
    philox_seed_ptr,
    philox_offset1 : '*u64',
    philox_offset2 : 'u64',
    ## Sliding Window Attention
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
    tl.static_assert(BIAS_TYPE == 0, 'bwd_kernel_dk_dv_exact is compiled without bias')
    IS_CAUSAL : tl.constexpr = CAUSAL_TYPE != 0

    idropout_p = ((dropout_p - 0.5) * 0xFFFFFFFF).to(tl.int32) if ENABLE_DROPOUT else 0
    philox_seed = 0
    philox_offset_base = philox_offset2
    philox_offset_stride = tl.cdiv(max_seqlen_k, PHILOX_RN_PER_OFFSET)
    if ENABLE_DROPOUT:
        philox_seed = tl.load(philox_seed_ptr)
        philox_offset_base += tl.load(philox_offset1)
    off_h_k = remap_xcd(tl.program_id(0), num_head_k, NUM_XCDS=NUM_XCDS)
    start_k = tl.program_id(1) * BLOCK_N
    off_z = tl.program_id(2) # sequence index z, decoded by varlen_bits
    num_z = tl.num_programs(2)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = start_k + tl.arange(0, BLOCK_N)

    # Q and K decode independently: batch_index covers Q, DO, L and D, while
    # k_batch_index covers K, V, DK and DV. num_z is N, the sequence count.
    seqlen_q, q_row_off, batch_index = decode_addressing(
            varlen_bits, 0, max_seqlen_q, seqinfo_q0, seqinfo_q1, off_z)
    seqlen_k, k_row_off, k_batch_index = decode_addressing(
            varlen_bits, 8, max_seqlen_k, seqinfo_k0, seqinfo_k1, off_z)
    lse_tokens = lse_token_pitch(varlen_bits, max_seqlen_q,
                                 seqinfo_q0, seqinfo_q1, num_z)
    # This grid is one-size-fits-all over max_seqlen_k, so a short sequence has
    # workgroups with nothing to do. Inert for dense, where the grid is exactly
    # cdiv(max_seqlen_k, BLOCK_N).
    if start_k >= seqlen_k:
        return

    k_ptrs0, k_ptrs1, k_ptrs2 = composed_ptrs(K,
                                              stride_kz, stride_kh, stride_kn, stride_kk,
                                              k_batch_index, off_h_k, k_row_off + offs_n,
                                              BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                              TRANSPOSED=True)
    v_ptrs0, v_ptrs1, v_ptrs2 = composed_ptrs(V,
                                              stride_vz, stride_vh, stride_vk, stride_vn,
                                              k_batch_index, off_h_k, k_row_off + offs_n,
                                              BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                              TRANSPOSED=True)

    if start_k + BLOCK_N <= seqlen_k:
        kt0, kt1, kt2 = composed_load(k_ptrs0, k_ptrs1, k_ptrs2,
                                      offs_n,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_k, hdim_qk,
                                      other=0.0,
                                      PADDED_ROW=False,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=True)
        vt0, vt1, vt2 = composed_load(v_ptrs0, v_ptrs1, v_ptrs2,
                                      offs_n,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_k, hdim_vo,
                                      other=0.0,
                                      PADDED_ROW=False,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=True)
    else:
        kt0, kt1, kt2 = composed_load(k_ptrs0, k_ptrs1, k_ptrs2,
                                      offs_n,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_k, hdim_qk,
                                      other=0.0,
                                      PADDED_ROW=True,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=True)
        vt0, vt1, vt2 = composed_load(v_ptrs0, v_ptrs1, v_ptrs2,
                                      offs_n,
                                      BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2,
                                      seqlen_k, hdim_vo,
                                      other=0.0,
                                      PADDED_ROW=True,
                                      PADDED_COL=PADDED_HEAD,
                                      TRANSPOSED=True)

    dk_offset = off_h_k * stride_dkh + k_batch_index * stride_dkz + k_row_off * stride_dkn
    DK += dk_offset
    dv_offset = off_h_k * stride_dvh + k_batch_index * stride_dvz + k_row_off * stride_dvk
    DV += dv_offset

    dv0, dv1, dv2 = composed_zeros_2d(BLOCK_N, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    dk0, dk1, dk2 = composed_zeros_2d(BLOCK_N, BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    qk_scale = sm_scale * 1.44269504089
    group_size = num_head_q // num_head_k

    mask_on_seq_k = (start_k + BLOCK_N > seqlen_k)

    '''
    Notes:
    1. dk dv calculation goes a different direction, perform a transpose when passing parameters.
    2. the block size is still (BLOCK_M, BLOCK_N) and hence the BLOCK_*
       parameters should also be flipped
    3. The returned values must also be flipped
    '''
    window_left, window_right = parse_window(IS_CAUSAL,
                                             CAUSAL_TYPE,
                                             Window_left,
                                             Window_right,
                                             seqlen_q,
                                             seqlen_k,
                                             varlen_bits)
    lb_lo, lb_hi, fb_lo, fb_hi, rb_lo, rb_hi = \
            calculate_intervals(IS_CAUSAL,
                                CAUSAL_TYPE,
                                window_right,
                                window_left,
                                start_k,
                                seqlen_k,
                                seqlen_q,
                                mask_on_seq_k,
                                BLOCK_N,
                                BLOCK_M)
    lb_empty = is_closed_interval_empty(lb_lo, lb_hi)
    rb_empty = is_closed_interval_empty(rb_lo, rb_hi)
    fb_empty = is_closed_interval_empty(fb_lo, fb_hi)

    dropout_scale = 1.0 / (1.0 - dropout_p) if ENABLE_DROPOUT else 1.0
    for off_h_q in range(off_h_k * group_size, off_h_k * group_size + group_size):
        off_zh = off_z * num_head_q + off_h_q * 1
        if ENABLE_DROPOUT:
            batch_philox_offset = philox_offset_base + off_zh * max_seqlen_q * philox_offset_stride
        else:
            batch_philox_offset = 0
        # Shape and pitch both come from the bits; see varlen_bits.py.
        lse_base, lse_pitch = lse_row_addressing(varlen_bits, batch_index, off_h_q,
                                                 num_head_q, lse_tokens, q_row_off)
        D_ptrs = D + lse_base
        l_ptrs = L + lse_base

        q_ptrs0, q_ptrs1, q_ptrs2 = composed_ptrs(Q,
                                                  stride_qz, stride_qh, stride_qm, stride_qk,
                                                  batch_index, off_h_q, q_row_off + offs_m,
                                                  BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)

        do_ptrs0, do_ptrs1, do_ptrs2 = composed_ptrs(DO,
                                                     stride_doz, stride_doh, stride_dom, stride_dok,
                                                     batch_index, off_h_q, q_row_off + offs_m,
                                                     BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)

        # dkdk kernel is a little tricky, its masked blocks can be found in both ends
        # leading masked: by causal
        # trailing: by irregular seqlen_q

        if not fb_empty:
            nblocks_1 = closed_interval_size(fb_lo, fb_hi)
            dk0, dk1, dk2, dv0, dv1, dv2 = bwd_inner_dk_dv_exact(
                dk0, dk1, dk2,
                dv0, dv1, dv2,
                qk_scale,
                q_ptrs0, q_ptrs1, q_ptrs2,
                stride_qm,
                kt0, kt1, kt2, vt0, vt1, vt2,
                do_ptrs0, do_ptrs1, do_ptrs2,
                stride_dom,
                l_ptrs,
                D_ptrs,
                lse_pitch,
                seqlen_q, seqlen_k, hdim_qk, hdim_vo,
                start_k, nblocks_1, 0, fb_lo, None,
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
            dk0, dk1, dk2, dv0, dv1, dv2 = bwd_inner_dk_dv_exact(
                dk0, dk1, dk2,
                dv0, dv1, dv2,
                qk_scale,
                q_ptrs0, q_ptrs1, q_ptrs2,
                stride_qm,
                kt0, kt1, kt2, vt0, vt1, vt2,
                do_ptrs0, do_ptrs1, do_ptrs2,
                stride_dom,
                l_ptrs,
                D_ptrs,
                lse_pitch,
                seqlen_q, seqlen_k, hdim_qk, hdim_vo,
                start_k, nblocks_1, nblocks_2, lb_lo, rb_lo,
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

    dk0, dk1, dk2 = composed_mul_lhs(dk0, dk1, dk2,
                                     sm_scale,
                                     BLOCK_DMODEL0, BLOCK_DMODEL1, BLOCK_DMODEL2)
    dk0, dk1, dk2 = composed_to(dk0, dk1, dk2, kt0.type.element_ty)
    dv0, dv1, dv2 = composed_to(dv0, dv1, dv2, vt0.type.element_ty)

    composed_store(dk0, dk1, dk2,
                   BLOCK_N,
                   BLOCK_DMODEL0,
                   BLOCK_DMODEL1,
                   BLOCK_DMODEL2,
                   o_base=DK,
                   o_start_row=start_k,
                   o_start_col=0,
                   o_rows=seqlen_k,
                   o_cols=hdim_qk,
                   stride_row=stride_dkn,
                   stride_col=stride_dkk)

    composed_store(dv0, dv1, dv2,
                   BLOCK_N,
                   BLOCK_DMODEL0,
                   BLOCK_DMODEL1,
                   BLOCK_DMODEL2,
                   o_base=DV,
                   o_start_row=start_k,
                   o_start_col=0,
                   o_rows=seqlen_k,
                   o_cols=hdim_vo,
                   stride_row=stride_dvk,
                   stride_col=stride_dvn)

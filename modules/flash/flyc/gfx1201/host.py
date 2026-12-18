# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host-side launch glue of the gfx1201 kernels on `flex_gemm`: the `_launch`
callables wrapping each `@flyc.jit` launcher in the kernels' ABI.

Every body of a kernel returns the same callable, so the kernel ABI and the call
interface the tests and the AOT path drive do not depend on the body. Called
through the module (`host.make_fwd_launch(...)`). No device code here.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

import fmha_utils as fmha


def fwd_causal_types(causal_type):
    """`(host_causal_type, kernel causal_type)`: the kernel only ever sees 0 or 3;
    1/2 are host sentinels resolved to a window per sequence in the kernel."""
    return causal_type, (0 if causal_type == 0 else 3)


def _bias_args(bias_type, bias):
    """(pointer, stride_b_batch, stride_b_head, stride_b_seq_q) for a (B, H, Sq, Sk)
    bias; its last axis must be contiguous (one v8 per accumulator group)."""
    if not bias_type:
        return fmha.NULL_PTR, 0, 0, 0
    if bias is None:
        raise ValueError("this build has BIAS_TYPE=1 and requires bias=")
    if bias.dim() != 4:
        raise ValueError(f"bias must be rank 4 (B, H, Sq, Sk), got {tuple(bias.shape)}")
    if bias.stride(3) != 1:
        raise ValueError(f"bias must have a contiguous last (Sk) dimension, got " f"stride(3)={bias.stride(3)}")
    return (fmha.ptr_arg(bias), bias.stride(0), bias.stride(1), bias.stride(2))


def _check_bias(name, t, Q, batch_size, num_seqlens, max_seqlen_q, max_seqlen_k, gradient=False, accessed=True):
    """The BHSS check (`fmha.check_score_tensor`) of a bias or dB, under any
    VarlenBits word: `(Z, Hq, max_seqlen_q, max_seqlen_k)`, Z the grid's
    sequence count (`num_seqlens` for a packed Q side, else `batch_size`), and
    the max lengths the decode's. Sequence z reads slot z at rows and columns
    local to it; a broadcast is a zero stride on axis 0 or 1.

    Plus gfx1201's row pitch rule (`_check_score_pitch`), unless the kernel
    never touches `t` (`accessed=False`: the null dB)."""
    num_seqs = int(num_seqlens) or int(batch_size)
    fmha.check_score_tensor(name, t, num_seqs, Q.shape[1], max_seqlen_q, max_seqlen_k, Q.dtype, gradient=gradient)
    if accessed:
        _check_score_pitch(name, t)


def _check_score_pitch(name, t):
    """A bias or dB row pitch, `stride(2)`, of at least `ceil8(shape[3])`."""
    # **The Sk-axis pitch must cover a whole 8-element chunk**: the 8xD
    # contract of Q/K/V (`fmha.strides_of`), with the bias's last axis as D.
    #
    # A lane's bias values are 8 consecutive KV columns of one Q row (forward
    # and dQ), and dQ's dB values likewise, so the natural access is one v8 per
    # group, in every KV tile. The chunk holding the last live column runs to
    # `ceil8(seqlen_k)`, so a masked tile (the ragged tail) reads, and stores
    # masked within the row, up to there. That is in bounds only while the
    # allocation reaches that far: at a tighter pitch the chunk lands in the
    # next row, and on the final row it leaves the tensor. Columns at or past
    # seqlen_k are read and discarded (the mask), never written.
    #
    # Stated against `shape[3]`, the max_seqlen_k of the BHSS contract: every
    # sequence's seqlen_k is at most that. A zero pitch (one row shared by
    # every Q row) is refused like any other pitch under ceil8.
    #
    # gfx1201's rule only: `fmha.check_score_tensor` serves gfx950 too, whose
    # kernels need no bias pitch.
    _pitch_needed = (t.shape[3] + 7) // 8 * 8
    if t.stride(2) < _pitch_needed:
        raise ValueError(
            f"{name} has a row pitch of {t.stride(2)} elements, under the "
            f"{_pitch_needed} that seqlen_k {t.shape[3]} needs. Accesses on this axis are 8 "
            f"columns wide, so the chunk holding the last column runs to ceil8({t.shape[3]})"
            f"={_pitch_needed} and would otherwise read -- and for dB, write -- past "
            f"the row. Allocate the last dimension padded to {_pitch_needed} and slice."
        )


def check_head_packing(q_heads_per_block, num_head_q, num_head_k):
    """GQA head packing (`q_heads_per_block` > 1): a block serves that many
    consecutive query heads, which must share a KV head, so the call's GQA
    ratio must be a multiple of it (AOT's selector picks packed builds by the
    ratio, `gqa_group`)."""
    if q_heads_per_block > 1 and (num_head_q // num_head_k) % q_heads_per_block:
        raise ValueError(f"this build packs {q_heads_per_block} query heads per block, which needs a GQA "
                         f"ratio (num_heads_q / num_heads_k = {num_head_q} / {num_head_k}) that is a "
                         f"multiple of {q_heads_per_block}")


def make_fwd_launch(launch,
                    *,
                    causal_type,
                    host_causal_type,
                    bias_type,
                    dropout,
                    padded_head,
                    sm_scale,
                    strides_constexpr,
                    q_heads_per_block=1):
    """The forward's call interface for the `@flyc.jit` forward `launch`.

    The diagonal a numeric `window=` is measured from is VarlenBits bit 18
    (`principal_diagonal_choice`), carried by `varlen["bits"]`; a dense call sets
    it with `varlen=fmha.varlen_dense(principal_diagonal=...)`."""
    compiled = fmha.new_compiled_cache()
    launch.compile_hints = dict(fmha.COMPILE_HINTS)

    def _args(Q,
              K,
              V,
              O,  # noqa: E741
              batch_size,
              seqlen_q,
              seqlen_k=None,
              num_seqlens=0,
              scale=None,
              stream=None,
              lse=None,
              window=None,
              varlen=None,
              bias=None,
              dropout_p=None,
              philox_seed=0,
              philox_offset1=None,
              philox_offset2=0,
              philox_seed_output=None,
              philox_offset_output=None):
        """Every kernel argument but the stream, in launch order."""
        seqlen_k = seqlen_q if seqlen_k is None else seqlen_k
        ptrs, meta, st = fmha.prep_tensors([("Q", Q), ("K", K), ("V", V), ("O", O)], q_heads=("O",))
        check_head_packing(q_heads_per_block, meta[0], meta[1])
        lse_p = fmha.lse_args(lse, seqlen_q, varlen, meta[0])
        wl, wr = fmha.window_args(causal_type, host_causal_type, window, seqlen_q, seqlen_k)
        vb, sq0, sq1, sk0, sk1, mq, mk = fmha.varlen_args(strides_constexpr,
                                                          varlen,
                                                          seqlen_q,
                                                          seqlen_k,
                                                          Q,
                                                          batch_size,
                                                          num_seqlens)
        bp, sb0, sb1, sb2 = _bias_args(bias_type, bias)
        if bias_type:
            _check_bias("bias", bias, Q, batch_size, num_seqlens, mq, mk)
        # `hold` keeps a materialised philox scalar alive across the launch;
        # see `fmha.u64_scalar`. Returned so the caller's frame owns it.
        ps, po1, po2, ip, dsc, hold = fmha.dropout_args(dropout,
                                                        dropout_p,
                                                        philox_seed,
                                                        philox_offset1,
                                                        philox_offset2,
                                                        Q.device,
                                                        stream)
        so, oo = fmha.dropout_outputs(dropout, philox_seed_output, philox_offset_output)
        # Q, K, V, B, O, LSE: `ptrs` is (Q, K, V, O), so the bias splices in
        # ahead of O and the LSE follows it as the second output.
        return ((*ptrs[:3],
                 bp,
                 ptrs[3],
                 lse_p,
                 sq0,
                 sq1,
                 sk0,
                 sk1,
                 vb,
                 batch_size,
                 num_seqlens,
                 mq,
                 mk,
                 wl,
                 wr,
                 ps,
                 po1,
                 po2,
                 so,
                 oo,
                 ip,
                 dsc,
                 *meta,
                 fmha.resolve_scale(Q, scale, padded_head, sm_scale),
                 *st,
                 sb0,
                 sb1,
                 sb2),
                hold,
                stream)

    def _launch(*args, **kwargs):
        """Dispatch one forward pass. Signature is `_args`'s, which binds it."""
        packed, _hold, stream = _args(*args, **kwargs)
        fmha.run_compiled(compiled, launch, *packed, stream if stream is not None else fx.Stream(None))

    def _compile(*args, **kwargs):
        """AOT-compile the same call `_launch` would dispatch."""
        packed, _hold, stream = _args(*args, **kwargs)
        return flyc.compile(launch, *packed, fx.Stream(stream))

    _launch.compile = _compile
    _launch.varlen_bits = fmha.varlen_bits
    _launch.varlen_dense = fmha.varlen_dense
    _launch.varlen_compact = fmha.varlen_compact
    _launch.varlen_padded = fmha.varlen_padded
    _launch.varlen_strided = fmha.varlen_strided
    _launch.varlen_seqused_k = fmha.varlen_seqused_k
    return _launch


def make_dq_launch(launch,
                   *,
                   causal_type,
                   host_causal_type,
                   bias_type,
                   dropout,
                   padded_head,
                   sm_scale,
                   block_m,
                   q_heads_per_block=1):
    """The dQ kernel's call interface for the `@flyc.jit` dQ `launch`.

    The diagonal a numeric `window=` is measured from is VarlenBits bit 18
    (`principal_diagonal_choice`), carried by `varlen["bits"]`; a dense call sets
    it with `varlen=fmha.varlen_dense(principal_diagonal=...)`. A forward and its
    backward must agree on it. The dB strides say whether the caller wants dB:
    all zero over a null `dbias` is no dB."""
    compiled = fmha.new_compiled_cache()
    launch.compile_hints = dict(fmha.COMPILE_HINTS)

    def _args(Q,
              K,
              V,
              DO,
              DQ,
              lse,
              delta,
              batch_size,
              seqlen_q,
              seqlen_k=None,
              num_seqlens=0,
              scale=None,
              stream=None,
              window=None,
              varlen=None,
              dropout_p=None,
              philox_seed=0,
              philox_offset1=None,
              philox_offset2=0,
              bias=None,
              dbias=None):
        """Every kernel argument but the stream, in launch order."""
        seqlen_k = seqlen_q if seqlen_k is None else seqlen_k
        ptrs, meta, st = fmha.prep_tensors([("Q", Q), ("K", K), ("V", V), ("DO", DO), ("DQ", DQ)],
                                           q_heads=("DO", "DQ"))
        check_head_packing(q_heads_per_block, meta[0], meta[1])
        lse_p = fmha.row_tensor_arg(lse, "logsumexp", meta[0], seqlen_q, varlen)
        delta_p = fmha.row_tensor_arg(delta, "delta", meta[0], seqlen_q, varlen)
        wl, wr = fmha.window_args(causal_type, host_causal_type, window, seqlen_q, seqlen_k)
        vb, sq0, sq1, sk0, sk1, mq, mk = fmha.varlen_args(False,
                                                          varlen,
                                                          seqlen_q,
                                                          seqlen_k,
                                                          Q,
                                                          batch_size,
                                                          num_seqlens)
        # `hold` keeps a materialised philox scalar alive across the launch;
        # see `fmha.u64_scalar`. Returned so the caller's frame owns it.
        ps, po1, po2, ip, dsc, hold = fmha.dropout_args(dropout,
                                                        dropout_p,
                                                        philox_seed,
                                                        philox_offset1,
                                                        philox_offset2,
                                                        Q.device,
                                                        stream)
        bp, dbp, bs, dbs = fmha.bias_args(bias_type, True, bias, dbias, Q)
        if bias_type:
            _check_bias("bias", bias, Q, batch_size, num_seqlens, mq, mk)
            # All three leading strides zero is the null dB, which the kernel
            # never stores (`store_db`): no slot is shared, so it is not refused,
            # and no row is touched, so it has no pitch to check.
            _check_bias("dB",
                        dbias,
                        Q,
                        batch_size,
                        num_seqlens,
                        mq,
                        mk,
                        gradient=any(dbs),
                        accessed=any(dbs))
        # Q, K, V, B, DO, DQ, DB, LSE, Delta: `ptrs` is (Q, K, V, DO, DQ), so the
        # bias splices in ahead of DO and dB joins DQ as the second output.
        return ((*ptrs[:3],
                 bp,
                 ptrs[3],
                 ptrs[4],
                 dbp,
                 lse_p,
                 delta_p,
                 sq0,
                 sq1,
                 sk0,
                 sk1,
                 vb,
                 batch_size,
                 num_seqlens,
                 mq,
                 mk,
                 wl,
                 wr,
                 ps,
                 po1,
                 po2,
                 ip,
                 dsc,
                 *meta,
                 fmha.resolve_scale(Q, scale, padded_head, sm_scale),
                 *st,
                 *bs,
                 *dbs),
                hold,
                stream)

    def _launch(*args, **kwargs):
        """Dispatch one dQ pass. Signature is `_args`'s, which binds it."""
        packed, _hold, stream = _args(*args, **kwargs)
        fmha.run_compiled(compiled, launch, *packed, stream if stream is not None else fx.Stream(None))

    def _compile(*args, **kwargs):
        """AOT-compile the same call `_launch` would dispatch."""
        packed, _hold, stream = _args(*args, **kwargs)
        return flyc.compile(launch, *packed, fx.Stream(stream))

    _launch.compile = _compile
    _launch.varlen_bits = fmha.varlen_bits
    _launch.varlen_dense = fmha.varlen_dense
    _launch.varlen_compact = fmha.varlen_compact
    _launch.varlen_padded = fmha.varlen_padded
    _launch.varlen_strided = fmha.varlen_strided
    _launch.varlen_seqused_k = fmha.varlen_seqused_k
    _launch.block_m = block_m
    return _launch


def make_bwd_dkdv_launch(launch,
                         *,
                         causal_type,
                         host_causal_type,
                         bias_type,
                         dropout,
                         padded_head,
                         sm_scale):
    """The dK/dV kernel's call interface for the `@flyc.jit` dK/dV `launch`.

    The diagonal a numeric `window=` is measured from is VarlenBits bit 18
    (`principal_diagonal_choice`), carried by `varlen["bits"]`; `varlen=None`
    is word 0 (top-left)."""
    compiled = fmha.new_compiled_cache()
    launch.compile_hints = dict(fmha.COMPILE_HINTS)

    def _args(Q,
              K,
              V,
              DO,
              DK,
              DV,
              L,
              Delta,
              batch_size,
              seqlen_q,
              seqlen_k=None,
              num_seqlens=0,
              scale=None,
              stream=None,
              window=None,
              varlen=None,
              dropout_p=None,
              philox_seed=0,
              philox_offset1=None,
              philox_offset2=0,
              bias=None):
        """Every kernel argument but the stream, in launch order."""
        seqlen_k = seqlen_q if seqlen_k is None else seqlen_k
        ptrs, meta, st = fmha.prep_tensors([("Q", Q), ("K", K), ("V", V), ("DO", DO), ("DK", DK), ("DV", DV)],
                                           q_heads=("DO",),
                                           k_heads=("DK", "DV"))
        lp = fmha.row_tensor_arg(L, "logsumexp", meta[0], seqlen_q, varlen)
        dp = fmha.row_tensor_arg(Delta, "delta", meta[0], seqlen_q, varlen)
        wl, wr = fmha.window_args(causal_type, host_causal_type, window, seqlen_q, seqlen_k)
        vb, sq0, sq1, sk0, sk1, mq, mk = fmha.varlen_args(False, varlen, seqlen_q, seqlen_k, Q, batch_size, num_seqlens)
        # `hold` keeps a materialised philox scalar alive across the launch.
        ps, po1, po2, ip, dsc, hold = fmha.dropout_args(dropout,
                                                        dropout_p,
                                                        philox_seed,
                                                        philox_offset1,
                                                        philox_offset2,
                                                        Q.device,
                                                        stream)
        # No dB here (the dQ kernel's): the DB slot is discarded.
        bp, _, bs, _ = fmha.bias_args(bias_type, False, bias, None, Q)
        if bias_type:
            _check_bias("bias", bias, Q, batch_size, num_seqlens, mq, mk)
        # Q, K, V, B, DO, DK, DV, LSE, Delta.
        return ((*ptrs[:3],
                 bp,
                 *ptrs[3:],
                 lp,
                 dp,
                 sq0,
                 sq1,
                 sk0,
                 sk1,
                 vb,
                 batch_size,
                 num_seqlens,
                 mq,
                 mk,
                 wl,
                 wr,
                 ps,
                 po1,
                 po2,
                 ip,
                 dsc,
                 *meta,
                 fmha.resolve_scale(Q, scale, padded_head, sm_scale),
                 *st,
                 *bs),
                hold,
                stream)

    def _launch(*args, **kwargs):
        """Dispatch one dK/dV pass. Signature is `_args`'s, which binds it."""
        packed, _hold, stream = _args(*args, **kwargs)
        fmha.run_compiled(compiled, launch, *packed, stream if stream is not None else fx.Stream(None))

    def _compile(*args, **kwargs):
        """AOT-compile the same call `_launch` would dispatch."""
        packed, _hold, stream = _args(*args, **kwargs)
        return flyc.compile(launch, *packed, fx.Stream(stream))

    _launch.compile = _compile
    _launch.varlen_bits = fmha.varlen_bits
    _launch.varlen_dense = fmha.varlen_dense
    _launch.varlen_compact = fmha.varlen_compact
    _launch.varlen_padded = fmha.varlen_padded
    _launch.varlen_strided = fmha.varlen_strided
    return _launch

# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host-side launch glue of the gfx1201 kernels on `flex_gemm`: the `_launch`
callables wrapping each `@flyc.jit` launcher in the kernels' ABI.

The forward's is `fwd.py`'s `_args` / `_launch` / `_compile`, unchanged: the
kernel ABI and the call interface are what the tests and the AOT path drive.
Called through the module (`host.make_fwd_launch(...)`). No device code here.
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


def make_fwd_launch(launch,
                    *,
                    causal_type,
                    host_causal_type,
                    bias_type,
                    dropout,
                    padded_head,
                    sm_scale,
                    strides_constexpr):
    """`fwd.py`'s call interface for the `@flyc.jit` forward `launch`.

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

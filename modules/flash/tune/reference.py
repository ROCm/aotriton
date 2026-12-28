# Copyright © 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
import math
from argparse import Namespace
from dataclasses import dataclass, astuple
from aotriton.tune.kftdesc import KernelForTuneDescription as KFTDesc
import torch
from torch.backends.cuda import allow_fp16_bf16_reduction_math_sdp
from torch.ops import aten
from .sdpa_math import (
    round_to_8x,
    sdpa_logsumexp,
    sdpa_odo,
)
from .causal import WindowValue
from aotriton.tune.gpu_utils import (
    elike,
    adiff2,
    strip_grad_l1,
    mk_aotensor,
    detach_member_tensors,
    Stream,
    default_device_string,
)
from pyaotriton.v2.flash import (
    debug_simulate_encoded_softmax as fa_debug_simulate_encoded_softmax,
)

sdpa_math = aten._scaled_dot_product_attention_math

DEFAULT_PHILOX_SEED = 0x1BF52
DEFAULT_PHILOX_OFFSET_1 = 0x1D4000
DEFAULT_PHILOX_OFFSET_2 = 0x000B42
DEFAULT_PHILOX_OFFSET = DEFAULT_PHILOX_OFFSET_1 + DEFAULT_PHILOX_OFFSET_2

'''
Note the order is different from Triton Kernel, to follow @dataclass
requirements about non-default arguments
'''
@dataclass
class SdpaBidiInputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    sm_scale: float
    # BWD inputs are also included here, even if they are outputs of FWD
    out: torch.Tensor
    logsumexp: torch.Tensor
    dout: torch.Tensor
    delta: torch.Tensor | None = None
    b: torch.Tensor | None = None
    dropout_p: float = 0.0
    seed: torch.Tensor | None = None
    offset1: torch.Tensor | None = None
    offset2: int = 0
    seedout: torch.Tensor | None = None
    offsetout: torch.Tensor | None = None
    encoded_softmax: torch.Tensor | None  = None    # Unused by attn_fwd, but others needs it
    window_sizes: tuple[int, int] | None = 0        # GENERALIZED SWA
    atomic: torch.Tensor|None = None                # Do we need to keep it?

# Note this class captures "golden" outputs, e.g.,
#   fp32 for fp16/bf16 inputs,
#   fp64 for fp32 inputs
@dataclass
class SdpaGoldenOutputs:
    out: tuple[torch.Tensor, float]
    dq: tuple[torch.Tensor, float] | None  # Can be fwd only profiling
    dk: tuple[torch.Tensor, float] | None  # Can be fwd only profiling
    dv: tuple[torch.Tensor, float] | None  # Can be fwd only profiling
    db: tuple[torch.Tensor, float] | None

# ret = attn_bwd(q, k, v, b, sm_scale, o, do, dq, dk, dv, db, dq_acc, L, delta,
#                dropout_p, philox_seed, philox_offset, 0, causal,
#                extargs=extargs, call_operator=V3_API)

'''
Always use default device.
If caller wants to specify device, use torch.device (NOT torch.cuda.device) ctx mananger
'''
class SdpaReference(KFTDesc):

    PT_INPUT_CLASS = SdpaBidiInputs
    PT_REF_CLASS = SdpaGoldenOutputs

    # dtype accepted and ignored, as in level_kernel.py: one call site in
    # desc.py serves every level, and only the op level filters on it.
    def create_extargs(self, *, which_impl=None, probe=False, dtype=None):
        return None

    def generate_inputs(self, im: 'FlashInputMetadata'):
        torch.cuda.empty_cache()
        dtype_str, D_HEAD, seqlen_q, seqlen_k, causal, dropout_p, bias_type, N_HEADS, BATCH, sm_scale, storage_flip, prng_seed = astuple(im)
        dtype = getattr(torch, dtype_str)
        if isinstance(N_HEADS, int):
            Q_HEADS = K_HEADS = N_HEADS
        else:
            Q_HEADS, K_HEADS = N_HEADS
        if isinstance(D_HEAD, int):
            D_HEAD_V = D_HEAD
        else:
            D_HEAD, D_HEAD_V = D_HEAD
        qdims = (BATCH, Q_HEADS, seqlen_q, D_HEAD)
        kdims = (BATCH, K_HEADS, seqlen_k, D_HEAD)
        vdims = (BATCH, K_HEADS, seqlen_k, D_HEAD_V)
        bdims = (BATCH, Q_HEADS, seqlen_q, round_to_8x(seqlen_k))
        odims = (BATCH, Q_HEADS, seqlen_q, D_HEAD_V)
        if storage_flip:
            order = [0,1,2,3]
            x, y = storage_flip if isinstance(storage_flip, tuple) else [1, 2]
            assert x != 3 and y != 3, 'Cannot storage_flip last dimension. Last dimension must be continuous'
            order[x], order[y] = order[y], order[x]
            i, j, k, l = order
            qdims = (qdims[i], qdims[j], qdims[k], qdims[l])
            kdims = (kdims[i], kdims[j], kdims[k], kdims[l])
            vdims = (vdims[i], vdims[j], vdims[k], vdims[l])
            bdims = (bdims[i], bdims[j], bdims[k], bdims[l])
        g = torch.Generator(device=default_device_string())
        g.manual_seed(prng_seed)
        def rng(dims):
            return torch.rand(*dims, generator=g, dtype=dtype)
        q = rng(qdims)
        k = rng(kdims)
        v = rng(vdims)
        b = None
        if bias_type == 'matrix' or bias_type == 1:
            b = rng(bdims)
            b = b[:, :, :, :seqlen_k]
        if storage_flip:
            x, y = storage_flip if isinstance(storage_flip, tuple) else [1, 2]
            def tt(t):
                return torch.transpose(t, x, y) if t is not None else None
            q = tt(q)
            k = tt(k)
            v = tt(v)
            b = tt(b)
        if sm_scale == 'l1':
            sm_scale = 1.0 / D_HEAD
        elif sm_scale == 'l2':
            sm_scale = 1.0 / math.sqrt(D_HEAD)
        L = torch.empty((q.shape[0], q.shape[1], q.shape[2]), dtype=torch.float32)
        out = torch.empty(odims, dtype=q.dtype)
        delta = torch.empty_like(L)
        dout = rng(odims)
        philox_null = torch.empty([0], dtype=torch.uint64)
        philox_seed = philox_null
        philox_offset1 = philox_null
        philox_offset2 = 0
        philox_seed_output = philox_null
        philox_offset_output = philox_null
        encoded_softmax = None
        if dropout_p > 0.0:
            philox_seed = torch.tensor([DEFAULT_PHILOX_SEED], dtype=torch.uint64)
            philox_offset1 = torch.tensor([DEFAULT_PHILOX_OFFSET_1], dtype=torch.uint64)
            philox_offset2 = DEFAULT_PHILOX_OFFSET_2
            philox_seed_output = torch.tensor([DEFAULT_PHILOX_SEED], dtype=torch.uint64)
            philox_offset_output = torch.tensor([DEFAULT_PHILOX_OFFSET], dtype=torch.uint64)

        if causal:
            window_sizes = (WindowValue.BOTTOM_RIGHT_ALIGNED, WindowValue.BOTTOM_RIGHT_ALIGNED)
            atomic = torch.zeros([1], dtype=torch.int32)
        else:
            window_sizes = None
            atomic = torch.empty([0], dtype=torch.int32)

        inputs = SdpaBidiInputs(q=q,
                                k=k,
                                v=v,
                                sm_scale=sm_scale,
                                out=out,
                                logsumexp=L,
                                dout=dout,
                                delta=delta,
                                b=b,
                                dropout_p=dropout_p,
                                seed=philox_seed,
                                offset1=philox_offset1,
                                offset2=philox_offset2,
                                seedout=philox_seed_output,
                                offsetout=philox_offset_output,
                                encoded_softmax=encoded_softmax,
                                window_sizes=window_sizes,
                                atomic=atomic)
        return inputs

    def prepare_directs(self, im, inputs):
        return im, inputs

    def fill_nan_to_outputs(self, direct_inputs):
        pass

    def direct_call(self, direct_inputs, extargs):
        im, inputs = direct_inputs
        assert extargs is None
        q = inputs.q
        k = inputs.k
        v = inputs.v
        b = inputs.b
        hp_dtype = torch.float64 if q.dtype == torch.float32 else torch.float32
        def clone_hp(t):
            if t is None:
                return None
            t.requires_grad_()
            return t.clone().detach().to(dtype=hp_dtype).requires_grad_()
        hpq = clone_hp(q)
        hpk = clone_hp(k)
        hpv = clone_hp(v)
        hpb = clone_hp(b)
        enable_gqa = q.shape[1] != k.shape[1]
        is_causal = inputs.window_sizes is not None
        # LSE is a tuning input. Compute it before either attention graph is live.
        with torch.no_grad():
            logsumexp = sdpa_logsumexp(hpq,
                                       hpk,
                                       hpv,
                                       attn_mask=hpb,
                                       scale=inputs.sm_scale,
                                       is_causal=is_causal,
                                       enable_gqa=enable_gqa)
            inputs.logsumexp = logsumexp.to(torch.float32)
        if inputs.dropout_p > 0.0:
            encoded_softmax = torch.zeros((q.shape[0], q.shape[1], q.shape[2], k.shape[2]), dtype=q.dtype)
            view = Namespace()
            devm = Namespace()
            view.R, devm.R = mk_aotensor(encoded_softmax)
            view.seed, devm.seed = mk_aotensor(inputs.seed)
            view.offset1, devm.offset1 = mk_aotensor(inputs.offset1)
            fa_debug_simulate_encoded_softmax(view.R,
                                              inputs.dropout_p,
                                              view.seed,
                                              view.offset1,
                                              inputs.offset2,
                                              Stream())
            dropout_mask = encoded_softmax > 0.0
        else:
            dropout_mask = None
        forward_only = False  # Debugging, keep it for selective tuning
        out = sdpa_math(q,
                        k,
                        v,
                        attn_mask=b,
                        scale=inputs.sm_scale,
                        is_causal=is_causal,
                        dropout_p=inputs.dropout_p,
                        dropout_mask=dropout_mask,
                        enable_gqa=enable_gqa)[0]
        # Release the saved tensors before building the high-precision graph.
        if not forward_only:
            out.backward(inputs.dout)
        hpout = sdpa_math(hpq,
                          hpk,
                          hpv,
                          attn_mask=hpb,
                          scale=inputs.sm_scale,
                          is_causal=is_causal,
                          dropout_p=inputs.dropout_p,
                          dropout_mask=dropout_mask,
                          enable_gqa=enable_gqa)[0]
        with torch.no_grad():
            delta = sdpa_odo(hpout.to(torch.float32), inputs.dout.to(torch.float32))
            inputs.delta = delta.reshape(delta.shape[0] * delta.shape[1], delta.shape[2])
            inputs.out = hpout.to(inputs.q.dtype)
        if forward_only:
            outputs = SdpaGoldenOutputs(out=adiff2(hpout, out), dq=None, dk=None, dv=None, db=None)
            return SdpaBidiInputs(**detach_member_tensors(inputs)), SdpaGoldenOutputs(**detach_member_tensors(outputs))
        hpout.backward(inputs.dout.to(dtype=hpout.dtype))
        outputs = SdpaGoldenOutputs(out=adiff2(hpout, out),
                                    dq=strip_grad_l1(hpq, q),
                                    dk=strip_grad_l1(hpk, k),
                                    dv=strip_grad_l1(hpv, v),
                                    db=strip_grad_l1(hpb, b))
        return SdpaBidiInputs(**detach_member_tensors(inputs)), SdpaGoldenOutputs(**detach_member_tensors(outputs))

    def compare(self, outputs, refs) -> list[float]:    # L1 error
        raise RuntimeError("Should not call SdpaReference.compare. Call compare() with attn_fwd/etc. objects")

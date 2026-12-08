#!/usr/bin/env python
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import pytest
import torch

from aotriton_flash import attn_fwd, attn_bwd, attn_options, hipError_t, lazy_dq_acc, lazy_delta
from attn_torch_function import (
    attention,
    AttentionExtraArgs,
    BWD_IMPL,
    FWD_IMPL,
    OpAttnFwdBackend,
    OpAttnBwdBackend,
)
from _core_test_backward import SKIP_BWD
from _core_test_common_mistakes import (
    COMMON_MISTAKES_FLOOR_MULT,
    _common_mistakes_mask,
    _common_mistakes_reference,
)

# ---------------------------------------------------------------------------
# attn_fwd_params kVersion 6: an fp32 Out for fp16/bf16 inputs, read by the
# backward's Delta = rowsum(dO * O) (ROCm/aotriton#253). Every backward case forces
# its backend per call, so a pass's BWD_IMPL cannot change what it tests.
# ---------------------------------------------------------------------------

_FWD_INDEX = {name: index for index, name in OpAttnFwdBackend.by_index.items()}
_BWD_INDEX = {name: index for index, name in OpAttnBwdBackend.by_index.items()}
_FP32_OUT_ARCHES = ('gfx942', 'gfx950')
_FLYC_BWD_ARCHES = ('gfx942', 'gfx950', 'gfx1201')

# (forced backward or None for the operator's pick, fp32_out). The first is the
# negative control: it must show the #253 error.
FP32_OUT_CASES = [('triton_split', False),
                  ('triton_split', True),
                  ('flyc', True),
                  (None, True)]
FP32_OUT_IDS = ['SplitBf16Out', 'SplitFp32Out', 'FlycFp32Out', 'OperatorFp32Out']


def _arch():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]


def _skip_unreachable(backend, fp32_out):
    if SKIP_BWD:
        pytest.skip('SKIP_BWD=1 excludes backward checks')
    if fp32_out and _arch() not in _FP32_OUT_ARCHES:
        pytest.skip('fp32 Out is built for gfx942/gfx950 only')
    if fp32_out and FWD_IMPL not in (None, 'triton'):
        pytest.skip(f'FWD_IMPL={FWD_IMPL} cannot write an fp32 Out')
    if backend is None and BWD_IMPL is not None:
        pytest.skip(f'BWD_IMPL={BWD_IMPL} pins the backend for the process')
    if backend == 'flyc' and _arch() not in _FLYC_BWD_ARCHES:
        pytest.skip('no flyc backward on this arch')


def _ext(backend, fp32_out, fwd_backend=None):
    return AttentionExtraArgs(fillnan=True,
                              force_fwd_backend_index=None if fwd_backend is None else _FWD_INDEX[fwd_backend],
                              force_bwd_backend_index=None if backend is None else _BWD_INDEX[backend],
                              fp32_out=fp32_out)


def core_test_fp32_out_witness(backend, fp32_out, dtype, device_str='cuda'):
    '''#253: one query, two identical keys, so dQ is exactly 0 and dB exactly
    -/+ D_HEAD * ulp / 4. The exact O = 1 + ulp/2 is a tie the stored bf16/fp16 O
    rounds away; an fp32 O keeps it, and every fp32 step of Delta and dS is exact.'''
    _skip_unreachable(backend, fp32_out)
    D_HEAD = 32  # the smallest head dim every backend, flyc's MFMA ladder included, compiles
    ulp = torch.finfo(dtype).eps
    q = torch.zeros((1, 1, 1, D_HEAD), device=device_str, dtype=dtype, requires_grad=True)
    k = torch.ones((1, 1, 2, D_HEAD), device=device_str, dtype=dtype, requires_grad=True)
    v = torch.ones((1, 1, 2, D_HEAD), device=device_str, dtype=dtype)
    v[:, :, 1, :] += ulp
    v.requires_grad_()
    # Bias rows get 8 columns of slack, as the suite allocates them.
    b = torch.zeros((1, 1, 1, 8), device=device_str, dtype=dtype)[..., :2].requires_grad_()
    out, _, _ = attention(q, k, v, b, False, 0.25, 0.0, _ext(backend, fp32_out))
    assert out.flatten()[0].item() == 1.0, 'O = 1 + ulp/2 must round to 1.0 for the witness to bite'
    dq, dv, db = torch.autograd.grad(out, (q, v, b), torch.ones_like(out))
    assert torch.equal(dv, torch.full_like(dv, 0.5)), f'dV should be 0.5 * dO, got {dv.flatten()[:4].tolist()}'
    if fp32_out:
        assert dq.abs().max().item() == 0.0, f'dQ should be exactly 0, got {dq.abs().max().item()}'
        expected_db = torch.tensor([-1.0, 1.0], device=device_str, dtype=torch.float32) * (D_HEAD * ulp / 4)
        assert torch.equal(db.float().flatten(), expected_db), \
            f'dB should be {expected_db.tolist()}, got {db.float().flatten().tolist()}'
    else:
        assert dq.abs().max().item() > 0.0, 'the negative control no longer shows #253; the witness is broken'


def core_test_fp32_out_accuracy(backend, fp32_out, dtype, device_str='cuda'):
    '''Values with a nonzero mean, where dP - Delta cancels: Delta from an fp32 O
    is held to the floor of a backward that reads one; the rounded O fails it.'''
    _skip_unreachable(backend, fp32_out)
    BATCH, N_HEADS, D_HEAD = 2, 3, 64
    seqlen_q, seqlen_k = 257, 519
    sm_scale = D_HEAD ** -0.5
    torch.manual_seed(0)
    def rand(seqlen, mean, std):
        return (mean + std * torch.randn(BATCH, N_HEADS, seqlen, D_HEAD, device=device_str)).to(dtype)
    q = rand(seqlen_q, 0.0, 1.0).requires_grad_()
    k = rand(seqlen_k, 0.0, 1.0).requires_grad_()
    v = rand(seqlen_k, 1.0, 0.05).requires_grad_()
    # Scaled so fp16 dS stays out of the subnormals, whose flushing would dominate the floor.
    dout = rand(seqlen_q, 0.0, 64.0)
    out, _, _ = attention(q, k, v, None, False, sm_scale, 0.0, _ext(backend, fp32_out))
    tri = torch.autograd.grad(out, (q, k), dout)

    mask = _common_mistakes_mask(False, seqlen_q, seqlen_k, device_str)
    exact = _common_mistakes_reference(q, k, v, dout, sm_scale, mask)
    floor_refs = [_common_mistakes_reference(q,
                                             k,
                                             v,
                                             dout,
                                             sm_scale,
                                             mask,
                                             round_to=dtype,
                                             flush_subnormals=ftz,
                                             round_stored_out=False)
                  for ftz in (False, True)]
    def relrms(x, ref):
        return ((x.double() - ref).norm() / ref.norm()).item()
    ctx = f'{backend=} {fp32_out=} {dtype=}'
    for name, t, i in (('dq', tri[0], 2), ('dk', tri[1], 3)):
        err = relrms(t, exact[i])
        floor = max(relrms(f[i], exact[i]) for f in floor_refs)
        bound = COMMON_MISTAKES_FLOOR_MULT * floor
        if fp32_out:
            assert err <= bound, f'{ctx}: {name} error {err:.3e} is {err / floor:.1f}x the floor {floor:.3e}'
        elif dtype == torch.bfloat16:
            # fp16's rounded O lands at ~2x the floor here, too close to the bound to
            # separate; its control is the witness's dQ.
            assert err > bound, \
                f'{ctx}: {name} error {err:.3e} is only {err / floor:.1f}x the floor; the control no longer bites'


def core_test_fp32_out_forward_rounds_alike(causal, dropout_p, dtype, device_str='cuda'):
    '''The fp32 O rounded to the input dtype is the O a bf16/fp16 Out stores, to
    within one ulp on a few elements (fp16 on gfx942 codegens the epilogue apart).
    Both runs are forced to Triton.'''
    _skip_unreachable('triton_split', True)
    torch.manual_seed(0)
    q, k, v = (torch.randn((2, 3, n, 72), device=device_str, dtype=dtype) for n in (129, 257, 257))
    outs = []
    for fp32_out in (False, True):
        out, _, _ = attention(q,
                              k,
                              v,
                              None,
                              causal,
                              0.125,
                              dropout_p,
                              _ext(None, fp32_out, fwd_backend='triton'))
        outs.append(out)
    assert outs[1].dtype == dtype
    a, b = (o.float() for o in outs)
    ulps = (a - b).abs() / (torch.finfo(dtype).eps * torch.maximum(a.abs(), b.abs()).clamp_min(torch.finfo(dtype).tiny))
    mismatched = int((a != b).sum())
    assert ulps.max().item() <= 1.0 and mismatched <= a.numel() // 1000, \
        f'fp32 Out rounded differs from the {dtype} Out on {mismatched}/{a.numel()}, up to {ulps.max().item():.2f} ulp'


def _call_fwd(q, k, v, o, extargs=None):
    L = torch.empty((q.shape[0] * q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
    null = torch.empty([0], device=q.device, dtype=torch.uint64)
    atomic = torch.empty([0], device=q.device, dtype=torch.int32)
    ret = attn_fwd(q,
                   k,
                   v,
                   None,
                   0.125,
                   L,
                   o,
                   0.0,
                   null,
                   null,
                   0,
                   null,
                   null,
                   None,
                   False,
                   atomic,
                   extargs=extargs)
    return ret, L


def core_test_fp32_out_refused(dtype, device_str='cuda'):
    '''Every Out/DO dtype the contract excludes is refused, not computed on.'''
    if SKIP_BWD:
        pytest.skip('SKIP_BWD=1 excludes backward checks')
    supported = _arch() in _FP32_OUT_ARCHES
    q, k, v = (torch.randn((1, 2, 64, 64), device=device_str, dtype=dtype) for _ in range(3))
    other = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
    ret, _ = _call_fwd(q, k, v, torch.empty_like(q, dtype=other))
    assert ret == hipError_t.hipErrorInvalidValue, f'Out {other} with Q {dtype}: {ret}'
    o32 = torch.empty_like(q, dtype=torch.float32)
    ret, L = _call_fwd(q, k, v, o32)
    if not supported:
        assert ret == hipError_t.hipErrorInvalidValue, f'fp32 Out on {_arch()}: {ret}'
        return
    assert ret == hipError_t.hipSuccess, ret
    for fwd_backend in ('aiter', 'flyc'):
        if fwd_backend in _FWD_INDEX:
            ext = attn_options()
            ext.force_backend_index = _FWD_INDEX[fwd_backend]
            ret, _ = _call_fwd(q, k, v, torch.empty_like(o32), ext)
            assert ret == hipError_t.hipErrorInvalidValue, f'forced {fwd_backend} with fp32 Out: {ret}'
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    def bwd(do, backend=None):
        ext = None
        if backend is not None:
            ext = attn_options()
            ext.force_backend_index = _BWD_INDEX[backend]
        null = torch.empty([0], device=q.device, dtype=torch.uint64)
        return attn_bwd(q,
                        k,
                        v,
                        None,
                        0.125,
                        o32,
                        do,
                        dq,
                        dk,
                        dv,
                        None,
                        lazy_dq_acc(q),
                        L,
                        lazy_delta(L),
                        0.0,
                        null,
                        null,
                        0,
                        False,
                        extargs=ext)
    ret = bwd(torch.randn_like(o32))
    assert ret == hipError_t.hipErrorInvalidValue, f'DO fp32 with Q {dtype}: {ret}'
    for backend in ('triton_fuse', 'aiter'):
        ret = bwd(torch.randn_like(q), backend)
        assert ret == hipError_t.hipErrorInvalidValue, f'forced {backend} with fp32 Out: {ret}'
    ret = bwd(torch.randn_like(q), 'triton_split')
    assert ret == hipError_t.hipSuccess, f'forced triton_split with fp32 Out: {ret}'

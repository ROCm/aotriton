#!/usr/bin/env python
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
Precision of the opt-in exact backward (triton_split_exact, or AOTRITON_BWD_EXACT=1 for bf16).

Row error: ||g - g_ref|| / ||g_ref|| over the head dimension, against a float64 reference.
The floor is the same error for an fp32 backward from the same bf16 inputs (the math backend's computation).
"""
import os
import subprocess
import sys

import pytest
import torch

from attn_torch_function import attention, AttentionExtraArgs
from pyaotriton.v3.flash import OpAttnBwdBackend

_BY_NAME = {v: k for k, v in OpAttnBwdBackend.by_index.items()}
EXACT = 'triton_split_exact'


class RowPrecisionError(AssertionError):
    pass


BACKENDS = [pytest.param('triton_split', marks=pytest.mark.xfail(raises=RowPrecisionError, strict=True,
                                                                  reason='bf16 Delta, dS and P in triton_split (#253)')),
            EXACT]


def _rnd(g, *shape):
    return torch.randn(*shape, device=g.device, generator=g)


def sink_case(device, dtype=torch.bfloat16):
    """Key 0 is an attention sink: its logit is raised by about 14 for every query."""
    B, Hq, Hk, S, D = 1, 8, 2, 1023, 128
    g = torch.Generator(device=device).manual_seed(0)
    q, k, v, do = _rnd(g, B, Hq, S, D), _rnd(g, B, Hk, S, D), _rnd(g, B, Hk, S, D), _rnd(g, B, Hq, S, D)
    u = _rnd(g, D)
    u /= u.norm()
    c = (14.0 * D ** 0.5) ** 0.5
    q = q + c * u
    k[:, :, 0] += c * u
    v[:, :, 0] *= 0.1
    return [t.to(dtype) for t in (q, k, v, do)]


def bound_case(device, S):
    """A sink, a key with a large value that every third query also attends to, and rows with a large dO."""
    B, Hq, Hk, D = 1, 4, 1, 128
    g = torch.Generator(device=device).manual_seed(0)
    q, k, v, do = _rnd(g, B, Hq, S, D), _rnd(g, B, Hk, S, D), _rnd(g, B, Hk, S, D), _rnd(g, B, Hq, S, D)
    u = _rnd(g, D)
    u /= u.norm()
    w = _rnd(g, D)
    w -= (w @ u) * u
    w /= w.norm()
    c = (12.0 * D ** 0.5) ** 0.5
    q = q + c * u
    k[:, :, 0] += c * u
    v[:, :, 0] *= 0.1
    a = (9.0 * D ** 0.5) ** 0.5
    every3 = (torch.arange(S, device=device) % 3 == 0).float()[None, None, :, None]
    q = q + a * w * every3
    k[:, :, 7] += a * w
    v[:, :, 7] *= 8.0
    do[:, :, ::17] *= 30.0
    return [t.to(torch.bfloat16) for t in (q, k, v, do)]


def run_bwd(q, k, v, do, backend, bias=None):
    """Causal without a bias, non-causal with one (causal with a matrix bias is unsupported)."""
    q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
    ext = AttentionExtraArgs(fillnan=True, force_bwd_backend_index=None if backend is None else _BY_NAME[backend])
    out, _, _ = attention(q, k, v, bias, bias is None, q.shape[-1] ** -0.5, 0.0, ext)
    out.backward(do)
    torch.cuda.synchronize()
    return q.grad, k.grad, v.grad


def reference(q, k, v, do):
    """float64 dq, dk, dv; the fp32 backward's (rounded to bf16); 1 - max_j P_ij per row"""
    B, Hq, S, D = q.shape
    Hk = k.shape[1]
    g = Hq // Hk
    mask = torch.ones(S, S, dtype=torch.bool, device=q.device).tril()
    res = {}
    for name, dt in (('ref', torch.float64), ('floor', torch.float32)):
        qd, kd, vd, dod = (t.to(dt) for t in (q, k, v, do))
        kr, vr = kd.repeat_interleave(g, 1), vd.repeat_interleave(g, 1)
        sc = torch.tensor(D ** -0.5, dtype=dt, device=q.device)
        p = torch.softmax((qd @ kr.transpose(-1, -2) * sc).masked_fill(~mask, float('-inf')), -1)
        dp = dod @ vr.transpose(-1, -2)
        ds = p * (dp - (p * dp).sum(-1, keepdim=True))
        res[name] = [ds @ kr * sc, ((ds.transpose(-1, -2) @ qd) * sc).reshape(B, Hk, g, S, D).sum(2),
                     (p.transpose(-1, -2) @ dod).reshape(B, Hk, g, S, D).sum(2)]
        if name == 'ref':
            res['one_m'] = 1 - p.max(-1).values
    res['floor'] = [t.to(torch.bfloat16) for t in res['floor']]
    return res


def row_err(g, ref):
    n = ref.norm(dim=-1)
    return (g.double() - ref).norm(dim=-1) / n, n


@pytest.mark.parametrize('backend', BACKENDS)
def test_dterm_rows_fixed(gpu_id, backend):
    """On rows with 1 - P_max in [1e-4, 1e-2), Delta from the stored Out gives a median dQ error of 0.1 to 0.8."""
    with torch.cuda.device(gpu_id):
        q, k, v, do = sink_case(f'cuda:{gpu_id}')
        dq, _, _ = run_bwd(q, k, v, do, backend)
        r = reference(q, k, v, do)
    e, _ = row_err(dq, r['ref'][0])
    rows = (r['one_m'] >= 1e-4) & (r['one_m'] < 1e-2)
    assert rows.sum() >= 100
    median = e[rows].median().item()
    if not (torch.isfinite(dq).all() and median < 1e-2):
        raise RowPrecisionError(f'{backend}: median per-row dq error {median:.3g} where 1 - P_max is in [1e-4, 1e-2)')


@pytest.mark.parametrize('S', [200, 512, 1023])
@pytest.mark.parametrize('backend', BACKENDS)
def test_bf16_bound(gpu_id, backend, S):
    """Every row with a nonzero reference is within 2x of the fp32 backward and of the bf16 rounding of the
    float64 gradient."""
    with torch.cuda.device(gpu_id):
        q, k, v, do = bound_case(f'cuda:{gpu_id}', S=S)
        grads = run_bwd(q, k, v, do, backend)
        r = reference(q, k, v, do)
    msg = []
    for name, g, ref, fl in zip(('dq', 'dk', 'dv'), grads, r['ref'], r['floor']):
        e, n = row_err(g, ref)
        ok = n > 0
        bad = 0
        for bound in (fl, ref.to(torch.bfloat16)):
            eb, _ = row_err(bound, ref)
            ratio = torch.where(eb[ok] > 0, e[ok] / eb[ok], torch.where(e[ok] == 0, 1.0, float('inf')))
            bad += int((~(ratio <= 2)).sum())
        if bad or not torch.isfinite(g).all():
            msg.append(f'{name}: {bad} row bounds exceeded, finite={bool(torch.isfinite(g).all())}')
    if msg:
        raise RowPrecisionError(f'{backend} S={S}: ' + '; '.join(msg))


_CHILD = r'''
import sys, torch
sys.path.insert(0, sys.argv[1])
import test_bwd_exact as T
gpu = int(sys.argv[5])
dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[sys.argv[2]]
with torch.cuda.device(gpu):
    q, k, v, do = T.sink_case(f"cuda:{gpu}", dtype=dt)
    b = None
    if sys.argv[6] == "bias":
        gen = torch.Generator(device=q.device).manual_seed(1)
        b = torch.randn(*q.shape[:3], k.shape[2], device=q.device, generator=gen).to(dt)
    try:
        g = T.run_bwd(q, k, v, do, None if sys.argv[3] == "default" else sys.argv[3], b)
    except AssertionError as e:
        print("RESULT no_image" if "InvalidImage" in str(e) else "RESULT error")
        sys.exit(0)
torch.save([t.detach().cpu() for t in g], sys.argv[4])
print("RESULT ok")
'''


def _child(tmp_path, gpu_id, tag, dtype, backend, env_value, case='sink'):
    env = {k: v for k, v in os.environ.items() if k not in ('AOTRITON_BWD_EXACT', 'BWD_IMPL')}
    if env_value is not None:
        env['AOTRITON_BWD_EXACT'] = env_value
    out = tmp_path / f'{tag}.pt'
    p = subprocess.run([sys.executable, '-c', _CHILD, os.path.dirname(os.path.abspath(__file__)), dtype, backend, str(out), str(gpu_id),
                        case],
                       env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith('RESULT')]
    assert line, f'{tag}: child failed: {p.stderr[-2000:]}'
    status = line[-1].split()[1]
    assert status in ('ok', 'no_image'), f'{tag}: the backward failed'
    return torch.load(out) if status == 'ok' else None


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_env_scope(gpu_id, tmp_path):
    """AOTRITON_BWD_EXACT=1 selects the exact backend for bf16, and the default is unchanged without it."""
    on = _child(tmp_path, gpu_id, 'bf16_on', 'bf16', 'default', '1')
    forced = _child(tmp_path, gpu_id, 'bf16_forced', 'bf16', EXACT, None)
    off = _child(tmp_path, gpu_id, 'bf16_off', 'bf16', 'default', None)
    zero = _child(tmp_path, gpu_id, 'bf16_zero', 'bf16', 'default', '0')
    assert on is not None and forced is not None and off is not None and zero is not None
    assert _same(on, forced)
    assert _same(off, zero)
    assert not _same(off, forced)


def test_env_scope_fp16(gpu_id, tmp_path):
    """Under AOTRITON_BWD_EXACT=1, fp16 keeps its default backend."""
    f16_on = _child(tmp_path, gpu_id, 'fp16_on', 'fp16', 'default', '1')
    f16_off = _child(tmp_path, gpu_id, 'fp16_off', 'fp16', 'default', None)
    if f16_on is None or f16_off is None:
        pytest.skip('this build has no fp16 images')
    assert _same(f16_on, f16_off)


def test_env_fallback(gpu_id, tmp_path):
    """Under AOTRITON_BWD_EXACT=1, a bf16 call the exact kernels have no image for (here, one with a bias) takes
    the default path."""
    on = _child(tmp_path, gpu_id, 'bias_on', 'bf16', 'default', '1', 'bias')
    off = _child(tmp_path, gpu_id, 'bias_off', 'bf16', 'default', None, 'bias')
    assert on is not None and off is not None
    assert _same(on, off)

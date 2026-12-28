# SPDX-License-Identifier: MIT

"""Check the independent attention passes in the flash tuning reference."""

import importlib
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('causal, use_bias, kv_heads',
                         [(False, False, 4), (True, False, 2), (False, True, 2)])
def test_tuning_reference(causal, use_bias, kv_heads):
    pytest.importorskip('aotriton.tune')
    pytest.importorskip('amdsmi')
    pytest.importorskip('pyaotriton')
    from aotriton.tune.registry import load_family_tune

    family = load_family_tune('flash', modules_dir=Path(__file__).resolve().parents[2])
    ref = importlib.import_module('.reference', family.__name__)
    torch.manual_seed(0)
    # Use a square causal mask to avoid an alignment convention for unequal lengths.
    length = 7 if causal else 11
    q = torch.randn(1, 4, 7, 8, dtype=torch.float32)
    k = torch.randn(1, kv_heads, length, 8, dtype=q.dtype)
    v = torch.randn(1, kv_heads, length, 6, dtype=q.dtype)
    bias = torch.randn(1, 4, 7, length, dtype=q.dtype) if use_bias else None
    dout = torch.randn(1, 4, 7, 6, dtype=q.dtype)
    window = (ref.WindowValue.TOP_LEFT_ALIGNED,) * 2 if causal else None
    inputs = ref.SdpaBidiInputs(q=q,
                                k=k,
                                v=v,
                                sm_scale=0.25,
                                out=torch.empty_like(dout),
                                logsumexp=torch.empty(4, 7, dtype=q.dtype),
                                dout=dout,
                                b=bias,
                                window_sizes=window)
    actual, golden = ref.SdpaReference().direct_call((None, inputs), None)

    leaves = [t.detach().double().requires_grad_() for t in (q, k, v)]
    query, key, value = leaves
    scores = query @ key.repeat_interleave(4 // kv_heads, 1).transpose(-1, -2) * 0.25
    if causal:
        scores.masked_fill_(torch.ones(7, length, dtype=torch.bool).triu(1), -torch.inf)
    if use_bias:
        leaves.append(bias.detach().double().requires_grad_())
        scores = scores + leaves[-1]
    expected = scores.softmax(dim=-1) @ value.repeat_interleave(4 // kv_heads, 1)
    grads = torch.autograd.grad(expected, leaves, dout.double())
    torch.testing.assert_close(golden.out[0], expected)
    # The second value is the maximum error of the input-precision pass.
    assert golden.out[1] < 1e-5
    if not use_bias:
        assert golden.db is None
    for result, grad in zip((golden.dq, golden.dk, golden.dv, golden.db), grads):
        torch.testing.assert_close(result[0], grad)
        assert result[1] < 1e-5
    torch.testing.assert_close(actual.out, expected.float())
    torch.testing.assert_close(actual.logsumexp, scores.logsumexp(-1).float().view(4, 7))
    torch.testing.assert_close(actual.delta, (expected.float() * dout).sum(-1).view(4, 7))

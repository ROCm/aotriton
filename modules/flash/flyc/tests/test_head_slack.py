#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""NaN in the head-dim slack of padded operands reaches no output, JIT.

The 8xD contract (`modules/flash/tests/_common_test.py`, `narrow_to_prime`):
a kernel loads 8 columns at a time, so it touches `ceil8(head_dim)` columns of
every row, and a caller with a padded buffer passes a `[..., :head_dim]` view
of it. The columns between `head_dim` and the row pitch are the caller's and
hold anything; here they hold NaN, which `0 * x` cannot cancel. A padded
build (`head_dim` off the ladder, rounded up by `plan`) must zero or mask
every slack column that a contraction over the head dim reads:

- forward: Q and K in S = Q.K^T; V's slack only reaches O's slack columns,
  which are not stored;
- dQ: Q and K in S, dO and V in dP = dO.V^T.

So Q, K, V and dO all carry NaN slack, and O and dQ must match a float32
reference built from the narrowed views.

Variants: the policy's build on every arch, and gfx1201 dQ at
`kv_prefetch_dist=1` (K and V of the next tile carried in VGPRs, loaded by a
different path than distance 0's).

Builds for the first GPU's arch through the dispatchers; skips on an arch
without a row, or without `AOTRITON_FLYDSL_KERNEL_ROOT`.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest modules/flash/flyc/tests/test_head_slack.py
"""

import functools
import math
import sys
from pathlib import Path

import pytest

import jit_arch
import tuning_dq
import tuning_fwd
from fmha_meta import FmhaInputMetadata

torch = pytest.importorskip("torch")
ARCH = jit_arch.require(tuning_fwd)

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16}
# Off every ladder, each a few columns short of its 8-multiple (the slack) and
# of its rung: 13 -> 16, 27 -> 32, 59 -> 64, 123 -> 128, 250 -> 256, 507 -> 512
# (gfx1201: the narrow, main and sharded forward bodies).
HEAD_DIMS = (13, 27, 59, 123, 250, 507)
BATCH = 2
NUM_HEADS = 4
SEQLEN_Q = 200
SEQLEN_K = 300

FWD_MAX_ABS_ERR = 0.035
DQ_REL_TOL = 2e-2

DQ_VARIANTS = {
    "policy": None,
    "kv_prefetch_dist1": ("gfx1201", {"kv_prefetch_dist": 1}),
}


def _nan_slack(shape, dtype, gen):
    """A random `shape` view of a `ceil8(shape[-1])`-wide tensor whose slack is NaN."""
    *lead, d = shape
    full = torch.full((*lead, -(-d // 8) * 8), float("nan"), device="cuda", dtype=dtype)
    view = full[..., :d]
    view.copy_(torch.randn(*shape, device="cuda", dtype=dtype, generator=gen))
    return view


@functools.cache
def _build(dispatcher, head_dim, dtype_str, variant=None):
    """`variant` names a `DQ_VARIANTS` entry (a dict is not a cache key)."""
    meta = FmhaInputMetadata(num_heads=NUM_HEADS,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             causal_type=0)
    fn, _ = jit_arch.build(dispatcher, ARCH, meta, DQ_VARIANTS[variant] if variant else None)
    return fn


def _operands(head_dim, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = _nan_slack((BATCH, NUM_HEADS, SEQLEN_Q, head_dim), dtype, gen)
    k = _nan_slack((BATCH, NUM_HEADS, SEQLEN_K, head_dim), dtype, gen)
    v = _nan_slack((BATCH, NUM_HEADS, SEQLEN_K, head_dim), dtype, gen)
    do = _nan_slack((BATCH, NUM_HEADS, SEQLEN_Q, head_dim), dtype, gen)
    return q, k, v, do


@pytest.mark.parametrize("dtype_str", list(DTYPES))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_fwd(head_dim, dtype_str):
    fn = _build(tuning_fwd, head_dim, dtype_str)
    q, k, v, _ = _operands(head_dim, DTYPES[dtype_str], head_dim)
    out = _nan_slack(q.shape, q.dtype, None)
    out.fill_(float("nan"))
    lse = torch.empty((BATCH * NUM_HEADS, SEQLEN_Q), device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(head_dim)
    fn(q, k, v, out, BATCH, SEQLEN_Q, seqlen_k=SEQLEN_K, scale=scale, lse=lse)
    torch.cuda.synchronize()
    ref = torch.softmax(q.float() @ k.float().transpose(-1, -2) * scale, dim=-1) @ v.float()
    assert bool(torch.isfinite(out).all()), f"{int((~torch.isfinite(out)).sum())} non-finite O elements"
    err = (out.float() - ref).abs().max().item()
    assert err <= FWD_MAX_ABS_ERR, f"O off by {err:.4f}"


@pytest.mark.parametrize("variant", list(DQ_VARIANTS))
@pytest.mark.parametrize("dtype_str", list(DTYPES))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_dq(request, head_dim, dtype_str, variant):
    jit_arch.overrides(ARCH, DQ_VARIANTS[variant])
    if variant == "kv_prefetch_dist1" and ARCH == "gfx1201":
        request.applymarker(pytest.mark.xfail(reason="gfx1201 dQ kv_prefetch_dist=1 loads V without zeroing its "
                                                     "columns past the head dim, so V's NaN slack meets dO's "
                                                     "zeroed slack in dP = dO.V^T",
                                              strict=True))
    fn = _build(tuning_dq, head_dim, dtype_str, variant)
    q, k, v, do = _operands(head_dim, DTYPES[dtype_str], head_dim + 1)
    scale = 1.0 / math.sqrt(head_dim)
    qf = q.float().requires_grad_(True)
    s = qf @ k.float().transpose(-1, -2) * scale
    lse = torch.logsumexp(s, dim=-1)
    o = torch.exp(s - lse.unsqueeze(-1)) @ v.float()
    (ref,) = torch.autograd.grad((o * do.float()).sum(), qf)
    delta = (o.detach() * do.float()).sum(-1)
    rows = (BATCH * NUM_HEADS, SEQLEN_Q)
    dq = _nan_slack(q.shape, q.dtype, None)
    dq.fill_(float("nan"))
    fn(q,
       k,
       v,
       do,
       dq,
       lse.detach().reshape(rows).contiguous(),
       delta.reshape(rows).contiguous(),
       BATCH,
       SEQLEN_Q,
       seqlen_k=SEQLEN_K,
       scale=scale)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(dq).all()), f"{int((~torch.isfinite(dq)).sum())} non-finite dQ elements"
    worst = (dq.float() - ref).abs().max().item() / max(1.0, ref.abs().max().item())
    assert worst <= DQ_REL_TOL, f"dQ off by {worst:.3e} relative"


if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-v"]))

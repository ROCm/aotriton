#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every head-dim slice of a row sees the same softmax, JIT.

A wide head is split over waves: each wave contracts its slice of the head
dim for S (and dP), the partial sums are added across the waves, and each
wave then owns a slice of the output columns. If the waves add the partials
in different orders, the waves of one row hold S values that differ in the
last bit, so the columns of one output row are computed from different P (and
l, and dS). An fp64-tolerance test cannot see that; these can:

- **forward**: V with all columns equal. Every column of a row of O is then
  the same dot product of the row's P with one vector, so O's row must be
  bitwise periodic along the head dim (`PERIOD` says why not constant).
  Plain, causal and under a bias: what follows the S reduction differs, and
  with it what the compiler may fold the reduction's add into.
- **dQ**: K with all columns equal. dQ = dS.K, so a row of dQ must be bitwise
  periodic along the head dim.
- **dB is deterministic.** Under bias, dQ writes dB = dS; when several waves
  hold one row of dS, more than one may store the same element, and if they
  disagree the result depends on which store lands last. Several runs must
  give the same dB, bit for bit.

The head dims are the wide ones every ladder has (384, 512), 256 (sharded
in gfx1201's dQ) and 128, one wave per row slice everywhere, as a control.
Knob variants: gfx1201 dQ at 8 shards; the gfx1201 forward at 3 shards (hd
384 only; not a power of two, so the reduction adds every slot in slot
order).

Builds for the first GPU's arch through the dispatchers; skips on an arch
without a row, or without `AOTRITON_FLYDSL_KERNEL_ROOT`.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest modules/flash/flyc/tests/test_head_dim_slices.py
"""

import functools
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
HEAD_DIMS = (128, 256, 384, 512)
BATCH = 2
NUM_HEADS = 4
SEQLEN_Q = 1000
SEQLEN_K = 517
DB_RUNS = 5
# gfx950 names the dB argument `db`; the others `dbias` (see test_infinite_masks.py).
DB_ARG = {"gfx950": "db"}.get(ARCH, "dbias")

FWD_FEATURES = {
    "plain": dict(causal_type=0, bias=False),
    "causal": dict(causal_type=2, bias=False),
    "bias": dict(causal_type=0, bias=True),
}
FWD_VARIANTS = {
    "policy": None,
    "shards3": ("gfx1201", {"shards": 3}),
}
# The head dims a variant builds at (default: all of HEAD_DIMS).
FWD_VARIANT_HEAD_DIMS = {"shards3": (384,)}

DQ_VARIANTS = {
    "policy": None,
    "shards8": ("gfx1201", {"shards": 8}),
}

def _equal_columns(shape, dtype, gen):
    """Random rows, every column of a row the same value."""
    return torch.randn(*shape[:-1], 1, device="cuda", dtype=dtype, generator=gen).expand(shape).contiguous()


# Columns are compared PERIOD apart, not all with column 0. A matrix core need
# not round the same sum identically in every row of its output tile: gfx1201's
# f16 WMMA gives O^T rows 0-7 and 8-15 (head-dim columns 8 apart) results one
# f16 ulp apart on about one row in 8000, with no sharding involved. Columns a
# multiple of the widest tile (32, the 32x32 MFMA) apart take the same path
# through the hardware, so they differ only if their inputs (P, l, dS) did.
PERIOD = 32


def _ragged_rows(t):
    """How many rows of `t` have two columns PERIOD apart that differ."""
    tiles = t.unflatten(-1, (t.shape[-1] // PERIOD, PERIOD))
    return int((tiles != tiles[..., :1, :]).flatten(-2).any(dim=-1).sum())


@functools.cache
def _build_fwd(head_dim, dtype_str, feature, variant):
    meta = FmhaInputMetadata(num_heads=NUM_HEADS,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             **FWD_FEATURES[feature])
    # The forward's per-call rules read the lengths (gfx950 has several
    # builds per functional); this file's are fixed.
    return jit_arch.build(tuning_fwd,
                          ARCH,
                          meta,
                          FWD_VARIANTS[variant],
                          max_seqlen_q=SEQLEN_Q,
                          max_seqlen_k=SEQLEN_K)[0]


@functools.cache
def _build_dq(head_dim, dtype_str, variant):
    meta = FmhaInputMetadata(num_heads=NUM_HEADS,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             causal_type=0,
                             bias=True)
    return jit_arch.build(tuning_dq, ARCH, meta, DQ_VARIANTS[variant])[0]


@pytest.mark.parametrize("variant", list(FWD_VARIANTS))
@pytest.mark.parametrize("feature", list(FWD_FEATURES))
@pytest.mark.parametrize("dtype_str", list(DTYPES))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_fwd_rows_agree(head_dim, dtype_str, feature, variant):
    """V's columns all equal: each row of O is periodic along the head dim."""
    if head_dim not in FWD_VARIANT_HEAD_DIMS.get(variant, HEAD_DIMS):
        pytest.skip(f"{variant} does not build at head_dim {head_dim}")
    jit_arch.overrides(ARCH, FWD_VARIANTS[variant])
    fn = _build_fwd(head_dim, dtype_str, feature, variant)
    dtype = DTYPES[dtype_str]
    gen = torch.Generator(device="cuda").manual_seed(head_dim)
    q = torch.randn(BATCH, NUM_HEADS, SEQLEN_Q, head_dim, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(BATCH, NUM_HEADS, SEQLEN_K, head_dim, device="cuda", dtype=dtype, generator=gen)
    v = _equal_columns((BATCH, NUM_HEADS, SEQLEN_K, head_dim), dtype, gen)
    out = torch.full_like(q, float("nan"))
    lse = torch.empty((BATCH * NUM_HEADS, SEQLEN_Q), device="cuda", dtype=torch.float32)
    extra = {}
    if FWD_FEATURES[feature]["bias"]:
        bias = torch.randn(BATCH, NUM_HEADS, SEQLEN_Q, SEQLEN_K, device="cuda", dtype=dtype, generator=gen)
        extra["bias"] = jit_arch.score_tensor(bias)
    fn(q, k, v, out, BATCH, SEQLEN_Q, seqlen_k=SEQLEN_K, scale=head_dim ** -0.5, lse=lse, **extra)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out).all()), "non-finite O"
    bad = _ragged_rows(out)
    assert bad == 0, f"{bad} of {BATCH * NUM_HEADS * SEQLEN_Q} rows of O differ along the head dim"


def _dq_problem(head_dim, dtype, k_equal_columns, seed):
    """Inputs, bias, and torch's LSE and Delta (dQ is tested alone)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape_q = (BATCH, NUM_HEADS, SEQLEN_Q, head_dim)
    shape_k = (BATCH, NUM_HEADS, SEQLEN_K, head_dim)
    q = torch.randn(shape_q, device="cuda", dtype=dtype, generator=gen)
    if k_equal_columns:
        k = _equal_columns(shape_k, dtype, gen)
    else:
        k = torch.randn(shape_k, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(shape_k, device="cuda", dtype=dtype, generator=gen)
    do = torch.randn(shape_q, device="cuda", dtype=dtype, generator=gen)
    bias = torch.randn(BATCH, NUM_HEADS, SEQLEN_Q, SEQLEN_K, device="cuda", dtype=dtype, generator=gen)
    bias = jit_arch.score_tensor(bias)
    scale = head_dim ** -0.5
    s = q.float() @ k.float().transpose(-1, -2) * scale + bias.float()
    lse = torch.logsumexp(s, dim=-1)
    o = torch.softmax(s, dim=-1) @ v.float()
    delta = (o * do.float()).sum(-1)
    rows = (BATCH * NUM_HEADS, SEQLEN_Q)
    return q, k, v, do, bias, lse.reshape(rows).contiguous(), delta.reshape(rows).contiguous(), scale


def _run_dq(fn, problem):
    q, k, v, do, bias, lse, delta, scale = problem
    dq = torch.full_like(q, float("nan"))
    db = jit_arch.score_tensor(torch.full_like(bias, float("nan")))
    fn(q,
       k,
       v,
       do,
       dq,
       lse,
       delta,
       BATCH,
       SEQLEN_Q,
       seqlen_k=SEQLEN_K,
       scale=scale,
       bias=bias,
       **{DB_ARG: db})
    torch.cuda.synchronize()
    return dq, db


@pytest.mark.parametrize("variant", list(DQ_VARIANTS))
@pytest.mark.parametrize("dtype_str", list(DTYPES))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_dq_rows_agree(head_dim, dtype_str, variant):
    """K's columns all equal: each row of dQ is periodic along the head dim."""
    jit_arch.overrides(ARCH, DQ_VARIANTS[variant])
    fn = _build_dq(head_dim, dtype_str, variant)
    dq, _ = _run_dq(fn, _dq_problem(head_dim, DTYPES[dtype_str], True, head_dim + 1))
    assert bool(torch.isfinite(dq).all()), "non-finite dQ"
    bad = _ragged_rows(dq)
    assert bad == 0, f"{bad} of {BATCH * NUM_HEADS * SEQLEN_Q} rows of dQ differ along the head dim"


@pytest.mark.parametrize("variant", list(DQ_VARIANTS))
@pytest.mark.parametrize("dtype_str", list(DTYPES))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_db_deterministic(head_dim, dtype_str, variant):
    """The same dQ launch `DB_RUNS` times: dB (and dQ) bitwise identical."""
    jit_arch.overrides(ARCH, DQ_VARIANTS[variant])
    fn = _build_dq(head_dim, dtype_str, variant)
    problem = _dq_problem(head_dim, DTYPES[dtype_str], False, head_dim + 2)
    first_dq, first_db = _run_dq(fn, problem)
    assert bool(torch.isfinite(first_db).all()), "non-finite or unwritten dB"
    for run in range(1, DB_RUNS):
        dq, db = _run_dq(fn, problem)
        ndb = int((db.view(torch.int16) != first_db.view(torch.int16)).sum())
        ndq = int((dq.view(torch.int16) != first_dq.view(torch.int16)).sum())
        assert ndb == 0 and ndq == 0, f"run {run}: {ndb} dB and {ndq} dQ elements differ from run 0"


if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-v"]))

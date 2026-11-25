#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The dK/dV bodies (`dkdv_narrow.py`, `dkdv_team.py`) against `dkdv.py`, bit
for bit.

Both are built from one plan (`tuning_dkdv.entry_plan`, plus a case's knob
overrides) and run on the same inputs; dK and dV start NaN-filled and must come
out with identical bit patterns, and every element the kernel owns must be
written. The matrix: every head dim of the ladder (narrow 16-160, split
192-256, wide 320-512), causal types 0-3 with numeric windows, Sq > Sk (rows
that see no key, and KV columns no row sees), bias, dropout, padded heads with
NaN slack, GQA, f16 and bf16; rows with LSE = +inf; varlen; VarlenBits bit 18
(`principal_diagonal_choice`) over dense and varlen shapes; both LSE layouts;
head_dim != head_dim_v; and the knob arms the policy does not pick.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 6 modules/flash/flyc/gfx1201/test_dkdv_ab.py

Under pytest-xdist each worker takes GPU (worker index % device count).
"""

import functools
import os
import sys

import pytest

_KERNEL_ROOT = os.environ.get("AOTRITON_FLYDSL_KERNEL_ROOT")
if _KERNEL_ROOT and _KERNEL_ROOT not in sys.path:
    sys.path.append(_KERNEL_ROOT)

torch = pytest.importorskip("torch")

if (not _KERNEL_ROOT
        or not torch.cuda.is_available()
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201")):
    pytest.skip("needs a gfx1201 device and AOTRITON_FLYDSL_KERNEL_ROOT", allow_module_level=True)

_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER:
    torch.cuda.set_device(int(_WORKER[2:]) % torch.cuda.device_count())

import fmha_utils as fmha  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from . import dkdv  # noqa: E402
from . import dkdv_narrow  # noqa: E402
from . import tuning_dkdv  # noqa: E402

HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
SEED, OFF1, OFF2, DROP_P = 1234, 1000, 5, 0.2
TL = fmha.WINDOW_TOPLEFT
BR = fmha.WINDOW_BOTRIGHT
PRINCIPAL_DIAGONAL = (fmha.VARLEN_PRINCIPAL_DIAGONAL_TOP_LEFT, fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT)
TH = fmha.VARLEN_LSE_LAYOUT_TH


@functools.cache
def _builds(head_dim,
            dtype,
            causal_type,
            bias,
            dropout,
            padded,
            num_heads,
            overrides=(),
            head_dim_v=None,
            ref_overrides=None):
    """(dkdv.py's launcher, the body's) for one plan; dkdv.py's from
    `ref_overrides` instead, if given."""
    meta, knobs = _plan(head_dim, dtype, causal_type, bias, dropout, padded, num_heads, overrides, head_dim_v)
    ref_meta, ref_knobs = meta, knobs
    if ref_overrides is not None:
        ref_meta, ref_knobs = _plan(head_dim,
                                    dtype,
                                    causal_type,
                                    bias,
                                    dropout,
                                    padded,
                                    num_heads,
                                    ref_overrides,
                                    head_dim_v)
    return (dkdv.build_bwd_dkdv_module_primary(ref_meta, ref_knobs), dkdv_narrow.build_dkdv_module_primary(meta, knobs))


def _plan(head_dim, dtype, causal_type, bias, dropout, padded, num_heads, overrides, head_dim_v):
    hdv = head_dim_v or head_dim
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=head_dim - 5 if padded else head_dim,
                             head_dim_v=hdv - 5 if padded else hdv,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_dkdv.entry_plan(meta, overrides=dict(overrides) or None)
    assert meta.block_dmodel == head_dim, (meta.block_dmodel, head_dim)
    return meta, knobs


def _bits(t):
    return t.view(torch.int16)


def _ab(tag, key, args, dk, dv, owned=None, runs=1, **kwargs):
    """Run both builds of `key` on `args` (dK, dV spliced in) and compare dK and
    dV bit for bit; the body `runs` times, each against the original."""
    fns = _builds(*key)
    got = []
    for fn in (fns[0],) + (fns[1],) * runs:
        dk.fill_(float("nan"))
        dv.fill_(float("nan"))
        fn(*args[:4], dk, dv, *args[4:], **kwargs)
        torch.cuda.synchronize()
        got.append((dk.clone(), dv.clone()))
    (k0, v0) = got[0]
    for r, (k1, v1) in enumerate(got[1:]):
        assert torch.equal(_bits(k0), _bits(k1)), f"{tag} run {r}: dK differs in {int((_bits(k0) != _bits(k1)).sum())}"
        assert torch.equal(_bits(v0), _bits(v1)), f"{tag} run {r}: dV differs in {int((_bits(v0) != _bits(v1)).sum())}"
    for name, t in (("dK", got[-1][0]), ("dV", got[-1][1])):
        view = t if owned is None else owned(t)
        n = int(torch.isnan(view).sum())
        assert n == 0, f"{tag}: {name} keeps {n} NaN (unwritten elements)"


def _tensor(*shape, dt, nan_slack=False):
    """`shape`, its D pitch ceil8(D) (the 8xD contract); the slack NaN if `nan_slack`."""
    *lead, d = shape
    full = torch.full((*lead, -(-d // 8) * 8), float("nan"), device="cuda", dtype=dt)
    view = full[..., :d]
    view.copy_(torch.randn(*shape, device="cuda", dtype=dt))
    if not nan_slack:
        full[..., d:] = 0
    return view


def _rows(q, k, scale, inf_every=7):
    """Plausible LSE (the unmasked logsumexp, so P <= 1 under any mask) and
    Delta, (B*H, Sq) f32; every `inf_every`-th row's LSE +inf (a row the forward
    found no key for: its P must come out exactly 0)."""
    b, h, sq, _ = q.shape
    hk = k.shape[1]
    kk = k.float().nan_to_num(0.0).repeat_interleave(h // hk, dim=1)
    s = torch.einsum("bhqd,bhkd->bhqk", q.float().nan_to_num(0.0), kk) * scale
    lse = torch.logsumexp(s, dim=-1).reshape(b * h, sq).contiguous()
    lse[:, ::inf_every] = float("inf")
    delta = (torch.randn(b * h, sq, device="cuda") * 0.1).contiguous()
    return lse, delta


def _dropout_kwargs():
    return dict(dropout_p=DROP_P,
                philox_seed=SEED,
                philox_offset1=torch.tensor([OFF1], dtype=torch.int64, device="cuda"),
                philox_offset2=OFF2)


# (causal_type, window): none, top-left, bottom-right, two numeric bands.
WINDOWS = ((0, None), (1, None), (2, None), (3, (100, 37)), (3, (-1, 3)))
# Sq > Sk: under a band some rows see no key; Sq < Sk: columns no row sees.
SHAPES = ((333, 517), (517, 333))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("padded", (False, True))
@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("dtype", ("bf16", "f16"))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_dense(head_dim, dtype, window, bias, dropout, padded, shape):
    causal_type, win = window
    if bias and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    if shape != SHAPES[0] and not causal_type:
        pytest.skip("Sq > Sk only matters to banded rows")
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    b, h, hk = 2, 4, 2
    sq, sk = shape
    d = head_dim - 5 if padded else head_dim
    torch.manual_seed(head_dim * 7 + causal_type)
    q = _tensor(b, h, sq, d, dt=dt, nan_slack=padded)
    k = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    v = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    do = _tensor(b, h, sq, d, dt=dt, nan_slack=padded)
    dk = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    dv = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    lse, delta = _rows(q, k, d ** -0.5)
    kw = dict(seqlen_k=sk, scale=d ** -0.5)
    if bias:
        kw["bias"] = torch.randn(b, h, sq, sk, device="cuda", dtype=dt)
    if dropout:
        kw.update(_dropout_kwargs())
    if win is not None:
        kw["window"] = win
    key = (head_dim, dtype, causal_type, bias, dropout, padded, h)
    _ab(f"{key} w={win} {shape}", key, (q, k, v, do, lse, delta, b, sq), dk, dv, **kw)


def _varlen(seqs, p=0, lse_layout=fmha.VARLEN_LSE_LAYOUT_HT):
    """(cu_q, cu_k, varlen) of a compact batch; numeric windows from diagonal `p`."""
    lq = [a for a, _ in seqs]
    lk = [c for _, c in seqs]
    cu_q = [0]
    cu_k = [0]
    for a, c in seqs:
        cu_q.append(cu_q[-1] + a)
        cu_k.append(cu_k[-1] + c)
    varlen = fmha.varlen_compact(torch.tensor(cu_q, device="cuda", dtype=torch.int32),
                                 torch.tensor(cu_k, device="cuda", dtype=torch.int32),
                                 max(lq),
                                 max(lk),
                                 lse_tokens=sum(lq),
                                 lse_layout=lse_layout)
    varlen["bits"] |= PRINCIPAL_DIAGONAL[p]
    return cu_q, cu_k, varlen


def _varlen_rows(h, tokens, lse_layout):
    """LSE, Delta of a compact batch: (H, T) or (T, H); some rows +inf."""
    lse = torch.randn(h, tokens, device="cuda") + 6.0
    lse[:, ::7] = float("inf")
    delta = torch.randn(h, tokens, device="cuda") * 0.1
    if lse_layout == TH:
        return lse.t().contiguous(), delta.t().contiguous()
    return lse.contiguous(), delta.contiguous()


# (seqlen_q, seqlen_k) per sequence: decode, shorter and longer K, ragged tiles.
SEQS = ((1, 300), (64, 320), (130, 130), (300, 37), (37, 200))


def _run_varlen(key, seqs, p, lse_layout, tag, window=None, bias=False, gqa=True):
    h, hk = (4, 2) if gqa else (2, 2)
    head_dim = key[0]
    cu_q, cu_k, varlen = _varlen(seqs, p, lse_layout)
    torch.manual_seed(head_dim + cu_q[-1])
    q = torch.randn(1, h, cu_q[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, cu_k[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    lse, delta = _varlen_rows(h, cu_q[-1], lse_layout)
    kw = dict(seqlen_k=max(c for _, c in seqs), num_seqlens=len(seqs), varlen=varlen)
    if bias:
        kw["bias"] = torch.randn(1, h, cu_q[-1], cu_k[-1], device="cuda", dtype=torch.bfloat16)
    if window is not None:
        kw["window"] = window
    _ab(tag, key, (q, k, v, do, lse, delta, 1, max(a for a, _ in seqs)), dk, dv, **kw)


@pytest.mark.parametrize("lse_layout", (fmha.VARLEN_LSE_LAYOUT_HT, TH), ids=("ht", "th"))
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_varlen(head_dim, causal_type, bias, lse_layout):
    if bias and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    key = (head_dim, "bf16", causal_type, bias, False, False, 4)
    _run_varlen(key, SEQS, 0, lse_layout, f"{key} varlen layout={lse_layout >> 16}", bias=bias)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", (32, 64, 128, 256, 384))
def test_lse_layout_th_dense(head_dim, causal_type, dropout):
    """(B*Sq, H) LSE and Delta on a dense call, through the VarlenBits word."""
    b, h, hk, sq, sk = 2, 4, 2, 200, 300
    torch.manual_seed(head_dim)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, hk, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    lse, delta = _rows(q, k, head_dim ** -0.5)
    lse = lse.reshape(b, h, sq).transpose(1, 2).reshape(b * sq, h).contiguous()
    delta = delta.reshape(b, h, sq).transpose(1, 2).reshape(b * sq, h).contiguous()
    kw = dict(seqlen_k=sk, varlen=fmha.varlen_dense(lse_layout=TH))
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, "bf16", causal_type, False, dropout, False, h)
    _ab(f"{key} th", key, (q, k, v, do, lse, delta, b, sq), dk, dv, **kw)


# Numeric windows under both principal diagonals: L below 0, R past seqlen_k, a
# band off the diagonal, bands that miss every key of some rows.
PD_WINDOWS = ((BR, 0), (8, 0), (0, 8), (4, 4), (-1, 3))
PD_SHAPES = ((1, 200), (48, 200), (150, 150), (200, 70), "varlen")
PD_SEQS = ((1, 130), (37, 160), (96, 96), (150, 40), (20, 3))


@pytest.mark.parametrize("shape", PD_SHAPES)
@pytest.mark.parametrize("window", PD_WINDOWS)
@pytest.mark.parametrize("p", (0, 1))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_principal_diagonal(head_dim, p, window, shape):
    h = 2
    key = (head_dim, "bf16", 3, False, False, False, h)
    if shape == "varlen":
        _run_varlen(key, PD_SEQS, p, fmha.VARLEN_LSE_LAYOUT_HT, f"{key} w={window} p={p} varlen", window, gqa=False)
        return
    sq, sk = shape
    torch.manual_seed(head_dim + sq)
    q = torch.randn(2, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    lse, delta = _rows(q, k, head_dim ** -0.5)
    _ab(f"{key} w={window} p={p} {shape}",
        key,
        (q, k, v, do, lse, delta, 2, sq),
        dk,
        dv,
        seqlen_k=sk,
        window=window,
        varlen=fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p]))


def _knob_case(head_dim,
               causal_type,
               overrides,
               dropout,
               shape,
               head_dim_v=None,
               runs=1,
               dtype="bf16",
               ref_overrides=None):
    h, hk = 4, 2
    sq, sk = shape
    hdv = head_dim_v or head_dim
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    torch.manual_seed(head_dim + sq)
    q = torch.randn(2, h, sq, head_dim, device="cuda", dtype=dt)
    k = torch.randn(2, hk, sk, head_dim, device="cuda", dtype=dt)
    v = torch.randn(2, hk, sk, hdv, device="cuda", dtype=dt)
    do = torch.randn(2, h, sq, hdv, device="cuda", dtype=dt)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    lse, delta = _rows(q, k, head_dim ** -0.5)
    kw = dict(seqlen_k=sk)
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, dtype, causal_type, False, dropout, False, h, tuple(sorted(overrides.items())), head_dim_v)
    if ref_overrides is not None:
        key += (tuple(sorted(ref_overrides.items())),)
    _ab(f"{key} {shape}", key, (q, k, v, do, lse, delta, 2, sq), dk, dv, runs=runs, **kw)


# Knob arms: (head dim, causal type, overrides, shape). The policy picks none of
# these; each must still match dkdv.py at the same pin.
KNOB_ARMS = (
    (64, 0, {"block_m": 16}, (333, 517)),
    (32, 2, {"block_m": 16}, (517, 333)),
    (128, 1, {"block_m": 32}, (333, 517)),
    (80, 0, {"block_m": 32}, (333, 517)),
    (128, 0, {"transposed_source": "derived"}, (333, 517)),
    (64, 2, {"transposed_source": "derived"}, (517, 333)),
    (96, 0, {"num_waves": 4}, (333, 517)),
    (160, 1, {"num_waves": 8}, (333, 517)),
    (128, 1, {"lpt_tile_order": True}, (333, 517)),
    (256, 2, {"lpt_tile_order": True}, (517, 333)),
    (448, 1, {"lpt_tile_order": True}, (333, 517)),
    (128, 0, {"addr_hoist": True}, (333, 517)),
    (256, 1, {"addr_hoist": True}, (333, 517)),
    (384, 0, {"addr_hoist": True}, (333, 517)),
    (128, 0, {"fp_mode": "fast"}, (333, 517)),
    (96, 2, {"fp_mode": "safe"}, (517, 333)),
    (320, 1, {"fp_mode": "safe"}, (333, 517)),
    (128, 0, {"sched_strategy": ""}, (333, 517)),
    (224, 1, {"sched_strategy": ""}, (333, 517)),
    (192, 0, {"transposed_source": "derived"}, (333, 517)),
    (256, 1, {"transposed_source": "derived"}, (333, 517)),
    (256, 0, {"num_waves": 8}, (333, 517)),
    (320, 0, {"transposed_source": "tile"}, (333, 517)),
    (384, 1, {"contraction_shards": 1}, (333, 517)),
    (512, 0, {"contraction_shards": 4}, (333, 517)),
    (256, 0, {"contraction_shards": 2}, (333, 517)),
    (192, 2, {"split_head_dim": False}, (517, 333)),
    (256, 0, {"split_head_dim": False}, (333, 517)),
)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=lambda a: f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}")
def test_knobs(arm, dropout):
    head_dim, causal_type, overrides, shape = arm
    _knob_case(head_dim, causal_type, overrides, dropout, shape)


# head_dim != head_dim_v: always the narrow body (the team's roles share a shape).
HDV = ((128, 64), (64, 128), (192, 128), (256, 160), (96, 32))


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("dims", HDV, ids=lambda d: f"{d[0]}x{d[1]}")
def test_head_dim_v(dims, causal_type, dropout):
    _knob_case(dims[0], causal_type, {}, dropout, (333, 517), head_dim_v=dims[1], dtype="f16")


# A team with two Q sub-tiles per block (block_m 32), which the policy never
# picks. dkdv.py has a race there: nothing orders a partner's read of an
# exchange slot before the next sub-tile rewrites it, and at C = 2 (four waves
# reading every slot) it corrupts dK and dV on every run. The body adds the
# barrier, so it is held to dkdv.py at block_m 16 (the same Q rows in the same
# order: bitwise equal), over repeated runs.
TEAM_BM32 = (
    (192, 0, {"block_m": 32, "transposed_source": "derived"}),
    (192, 1, {"block_m": 32, "num_waves": 8}),
    (256, 0, {"block_m": 32, "transposed_source": "derived"}),
    (320, 0, {"block_m": 32}),
    (384, 1, {"block_m": 32, "num_waves": 8}),
)


@pytest.mark.parametrize("arm", TEAM_BM32, ids=lambda a: f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}")
@pytest.mark.parametrize("dropout", (False, True))
def test_team_block_m32(arm, dropout):
    head_dim, causal_type, overrides = arm
    ref = {k: v for k, v in overrides.items() if k != "block_m"}
    _knob_case(head_dim, causal_type, overrides, dropout, (1000, 1000), runs=5, ref_overrides=ref)

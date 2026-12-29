#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Both dK/dV bodies over the feature cross product, against fp64: the narrow
body (`dkdv.py`: head dims 16-160, and head_dim != head_dim_v) and the team body
(`dkdv_team.py`, under `split_head_dim`: "split", one contraction shard, at
192-256; "wide", two, at 320-512). Causal types 0-3 with numeric windows, Sq > Sk
(rows that see no key) and Sq < Sk (keys no row sees), bias, dropout, padded heads
with NaN slack, GQA, f16 and bf16; varlen with both LSE layouts, and the TH layout
on a dense call; VarlenBits bit 18 (`principal_diagonal_choice`) over dense and
varlen shapes; head_dim != head_dim_v; and the knob arms the policy does not pick
(block_m, transposed_source, num_waves, lpt_tile_order, addr_hoist, fp_mode,
sched_strategy, contraction_shards, split_head_dim, q_prefetch_dist,
waves_per_eu). `test_team_race` pins the fix of the team's exchange race at two
Q sub-tiles per block.

Each build comes from the dispatcher (`tuning_dkdv.plan` / `builder`, plus the
case's knob overrides) and asserts the body (`tuning_dkdv.body`) and team width
it gets, so a policy change cannot move a case off the regime it covers. Rows
that see no key run twice, with the forward's +inf LSE and with a finite one, so
the mask alone must keep them out of dK and dV; keys no row sees must come back
exactly 0. dK and dV start NaN-filled, so each run also checks that every element
the body owns is written. Tolerances are gfx942's (`jit_common.py`).

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 8 modules/flash/flyc/gfx1201/test_bwd_dkdv_bodies.py

Under pytest-xdist each worker takes GPU (worker index % device count).
"""

import functools

import pytest

from .jit_common import (  # noqa: F401
    LSE_LAYOUTS,
    PD_SEQS,
    PD_SHAPES,
    PD_WINDOWS,
    PRINCIPAL_DIAGONAL,
    SEQS,
    SHAPES,
    WINDOWS,
    assert_written,
    band,
    bwd_reference,
    check_dkdv,
    dead_lse_variants,
    dense_keep,
    dropout_keep,
    dropout_kwargs,
    dtype_of,
    np,
    operand,
    pytestmark,
    torch,
    varlen_batch,
)

import fmha_utils as fmha  # noqa: E402
import tuning_dkdv  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from . import tuning_dkdv as gfx1201_tuning_dkdv  # noqa: E402

# regime -> head dims: narrow (one wave per 16 KV rows), split (a team of two
# waves, one contraction shard), wide (a team of four, two shards).
HEAD_DIMS = {
    "narrow": (16, 32, 48, 64, 80, 96, 128, 160),
    "split": (192, 224, 256),
    "wide": (320, 384, 448, 512),
}
REGIME_OF = {hd: regime for regime, dims in HEAD_DIMS.items() for hd in dims}
ALL_HEAD_DIMS = tuple(REGIME_OF)


def _regime(head_dim, head_dim_v, overrides):
    """The regime a case is meant to cover: its head dims and pinned knobs."""
    ov = dict(overrides)
    if head_dim != head_dim_v or not ov.get("split_head_dim", head_dim >= 192):
        return "narrow"
    shards = ov.get("contraction_shards", 2 if head_dim >= 320 else 1)
    return "wide" if shards > 1 else "split"


@functools.cache
def _build(d, dv, dtype, causal_type, bias, dropout, num_heads, overrides=(), **runtime):
    """(launcher, regime) of the plan for real head dims (`d`, `dv`), `overrides`
    pinned, for a call with these runtime values (`fmha.plan_runtime`)."""
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=d,
                             head_dim_v=dv,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_dkdv.plan("gfx1201", meta, overrides=dict(overrides) or None, **runtime)
    if gfx1201_tuning_dkdv.body(knobs) == "narrow":
        regime = "narrow"
    else:
        regime = "wide" if knobs.contraction_shards > 1 else "split"
    return tuning_dkdv.builder("gfx1201", meta, knobs), regime, knobs


def _run(tag, key, regime, args, dk, dv, kwargs):
    """One launch of `key`'s build on NaN-filled dK and dV: the plan must have
    picked `regime`, and every owned element must be written."""
    runtime = fmha.plan_runtime(key[3],
                                args[-1],
                                kwargs.get("seqlen_k"),
                                kwargs.get("window"))
    fn, got, _ = _build(*key, **runtime)
    assert got == regime, f"{tag}: the plan builds the {got} regime, not {regime}"
    dk.fill_(float("nan"))
    dv.fill_(float("nan"))
    fn(*args, **kwargs)
    torch.cuda.synchronize()
    assert_written(tag, dK=dk, dV=dv)


def _dense_case(head_dim,
                shape,
                causal_type=0,
                window=None,
                p=0,
                bias=False,
                dropout=False,
                padded=False,
                dtype="bf16",
                overrides=(),
                head_dim_v=None,
                lse_layout="ht",
                b=2,
                h=4,
                hk=2):
    """B2 H4 Hk2 (GQA) on `shape`, against fp64, with each LSE variant of rows that
    see no key. Returns (dK, dV) of the last launch."""
    dt = dtype_of(dtype)
    sq, sk = shape
    hdv = head_dim if head_dim_v is None else head_dim_v
    regime = _regime(head_dim, hdv, overrides)
    d = head_dim - 5 if padded else head_dim     # NaN in the slack up to ceil8(d)
    dv_ = hdv - 5 if padded else hdv
    torch.manual_seed(head_dim * 7 + hdv + causal_type + sq)
    q = operand(b, h, sq, d, dt=dt, nan_slack=padded)
    k = operand(b, hk, sk, d, dt=dt, nan_slack=padded)
    v = operand(b, hk, sk, dv_, dt=dt, nan_slack=padded)
    do = operand(b, h, sq, dv_, dt=dt, nan_slack=padded)
    dk = operand(b, hk, sk, d, dt=dt, nan_slack=padded)
    dv = operand(b, hk, sk, dv_, dt=dt, nan_slack=padded)
    scale = d ** -0.5
    bias_t = operand(b, h, sq, sk, dt=dt, nan_slack=True) if bias else None
    keep = dense_keep(b, h, sq, sk) if dropout else None
    r = bwd_reference(q, k, v, do, scale, mask=band(causal_type, window, p, sq, sk), bias=bias_t, keep=keep)
    kw = dict(seqlen_k=sk,
              scale=scale,
              varlen=fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p], lse_layout=LSE_LAYOUTS[lse_layout]))
    if window is not None:
        kw["window"] = window
    if bias:
        kw["bias"] = bias_t
    if dropout:
        kw.update(dropout_kwargs())
    key = (d, dv_, dtype, causal_type, bias, dropout, h, tuple(sorted(overrides)))
    for lse_name, lse in dead_lse_variants(r["lse"], r["live"]):
        rows = (lse, r["delta"])
        if lse_layout == "th":      # (B, H, Sq) -> (B * Sq, H)
            rows = tuple(t.transpose(1, 2).reshape(b * sq, h).contiguous() for t in rows)
        else:
            rows = tuple(t.reshape(b * h, sq).contiguous() for t in rows)
        tag = f"{regime} {key} w={window} p={p} {shape} lse={lse_name} {lse_layout}"
        _run(tag, key, regime, (q, k, v, do, dk, dv, *rows, b, sq), dk, dv, kw)
        check_dkdv(f"dV {tag}", dv, r["dv"], r["unseen"])
        check_dkdv(f"dK {tag}", dk, r["dk"], r["unseen"])
    return dk, dv


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("padded", (False, True))
@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("dtype", ("bf16", "f16"))
@pytest.mark.parametrize("head_dim", ALL_HEAD_DIMS)
def test_dense(head_dim, dtype, window, bias, dropout, padded, shape):
    causal_type, win = window
    if bias and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    if shape != SHAPES[0] and (not causal_type or dtype != "bf16"):
        pytest.skip("Sq > Sk only matters to banded rows")
    _dense_case(head_dim,
                shape,
                causal_type=causal_type,
                window=win,
                bias=bias,
                dropout=dropout,
                padded=padded,
                dtype=dtype)


def _varlen_case(head_dim, seqs, p=0, causal_type=0, window=None, bias=False, dropout=False, lse_layout="ht"):
    """A compact batch of `seqs` (H4 Hk2), each sequence against its own fp64
    reference, with each LSE variant of rows that see no key. The bias (and dB) is
    BHSS, (sequences, H, max_sq, max_sk) with rows and columns local to each
    sequence. The dropout stream's planes are (sequence, head), its rows and
    columns local, pitched by the max lengths."""
    h, hk = 4, 2
    cu_q, cu_k, varlen = varlen_batch(seqs, p, LSE_LAYOUTS[lse_layout])
    tq, tk = cu_q[-1], cu_k[-1]
    mq, mk = max(a for a, _ in seqs), max(c for _, c in seqs)
    torch.manual_seed(head_dim + len(seqs) + tq)
    q = torch.randn(1, h, tq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, tk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    bias_t = operand(len(seqs), h, mq, mk, dt=torch.bfloat16, nan_slack=True) if bias else None
    keep_all = dropout_keep(len(seqs) * h, mq, mk).view(len(seqs), h, mq, mk) if dropout else None
    scale = head_dim ** -0.5
    lse = torch.empty(h, tq, device="cuda")
    delta = torch.empty(h, tq, device="cuda")
    live = torch.empty(h, tq, dtype=torch.bool, device="cuda")
    refs = []
    for z, (sq, sk) in enumerate(seqs):
        qs, ks = slice(cu_q[z], cu_q[z + 1]), slice(cu_k[z], cu_k[z + 1])
        r = bwd_reference(q[0, :, qs],
                          k[0, :, ks],
                          v[0, :, ks],
                          do[0, :, qs],
                          scale,
                          mask=band(causal_type, window, p, sq, sk),
                          bias=None if bias_t is None else bias_t[z, :, :sq, :sk],
                          keep=None if keep_all is None else keep_all[z, :, :sq, :sk])
        lse[:, qs], delta[:, qs], live[:, qs] = r["lse"], r["delta"], r["live"]
        refs.append((ks, r))
    kw = dict(seqlen_k=mk, num_seqlens=len(seqs), varlen=varlen, scale=scale)
    if window is not None:
        kw["window"] = window
    if bias:
        kw["bias"] = bias_t
    if dropout:
        kw.update(dropout_kwargs())
    key = (head_dim, head_dim, "bf16", causal_type, bias, dropout, h, ())
    regime = REGIME_OF[head_dim]
    for lse_name, lse_in in dead_lse_variants(lse, live):
        rows = (lse_in, delta)
        if lse_layout == "th":
            rows = tuple(t.t().contiguous() for t in rows)
        tag = f"{regime} {key} w={window} p={p} varlen lse={lse_name} {lse_layout}"
        _run(tag, key, regime, (q, k, v, do, dk, dv, *rows, 1, mq), dk, dv, kw)
        for z, (ks, r) in enumerate(refs):
            check_dkdv(f"dV {tag} seq{z}", dv[0, :, ks], r["dv"], r["unseen"])
            check_dkdv(f"dK {tag} seq{z}", dk[0, :, ks], r["dk"], r["unseen"])


@pytest.mark.parametrize("lse_layout", tuple(LSE_LAYOUTS))
@pytest.mark.parametrize("feature", ("plain", "dropout", "bias"))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", ALL_HEAD_DIMS)
def test_varlen(head_dim, causal_type, feature, lse_layout):
    if feature == "bias" and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    _varlen_case(head_dim,
                 SEQS,
                 causal_type=causal_type,
                 bias=feature == "bias",
                 dropout=feature == "dropout",
                 lse_layout=lse_layout)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", (32, 64, 128, 256, 384))
def test_lse_th(head_dim, causal_type, dropout):
    """(B*Sq, H) LSE and Delta on a dense call, through the VarlenBits word."""
    _dense_case(head_dim, SHAPES[causal_type == 2], causal_type=causal_type, dropout=dropout, lse_layout="th")


@pytest.mark.parametrize("shape", PD_SHAPES)
@pytest.mark.parametrize("window", PD_WINDOWS)
@pytest.mark.parametrize("p", (0, 1))
@pytest.mark.parametrize("head_dim", ALL_HEAD_DIMS)
def test_principal_diagonal(head_dim, p, window, shape):
    """Numeric windows under both principal diagonals against fp64; keys no row
    sees get dK = dV = 0, rows that see no key run with a +inf and a finite LSE."""
    if shape == "varlen":
        _varlen_case(head_dim, PD_SEQS, p=p, causal_type=3, window=window)
    else:
        _dense_case(head_dim, shape, causal_type=3, window=window, p=p)


# Knob arms: (head dim, causal type, overrides, shape). Each pins a knob off its
# policy value.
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
    (192, 0, {"q_prefetch_dist": 1}, (333, 517)),
    (224, 2, {"q_prefetch_dist": 0, "transposed_source": "derived"}, (517, 333)),
    (320, 0, {"q_prefetch_dist": 0}, (333, 517)),
    (192, 1, {"q_prefetch_dist": 1, "block_m": 32, "transposed_source": "derived"}, (333, 517)),
    (384, 1, {"q_prefetch_dist": 0, "waves_per_eu": 0}, (333, 517)),
    (448, 2, {"q_prefetch_dist": 0, "sched_strategy": ""}, (517, 333)),
    (512, 0, {"q_prefetch_dist": 1, "num_waves": 8}, (333, 517)),
    (128, 1, {"waves_per_eu": 8}, (333, 517)),
    (256, 0, {"waves_per_eu": 8}, (333, 517)),
)


def _arm_id(a):
    return f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}"


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=_arm_id)
def test_knobs(arm, dropout):
    head_dim, causal_type, overrides, shape = arm
    _dense_case(head_dim, shape, causal_type=causal_type, dropout=dropout, overrides=tuple(overrides.items()))


# head_dim != head_dim_v: always the narrow body (the team's roles share a shape).
HDV = ((128, 64), (64, 128), (192, 128), (256, 160), (96, 32))


@pytest.mark.parametrize("padded", (False, True))
@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("dims", HDV, ids=lambda d: f"{d[0]}x{d[1]}")
def test_head_dim_v(dims, causal_type, dropout, padded):
    _dense_case(dims[0],
                (333, 517),
                causal_type=causal_type,
                dropout=dropout,
                padded=padded,
                dtype="f16",
                head_dim_v=dims[1])


# A team with two Q sub-tiles per block (block_m 32), which the policy never picks.
# The hand-written kernel raced there (nothing ordered a partner's read of an
# exchange slot before the next sub-tile rewrote it); the team body adds the
# barrier. block_m 32 and 16 accumulate the same Q rows in the same order, so the
# two builds must agree bit for bit, on every run.
TEAM_BM32 = (
    (192, 0, {"block_m": 32, "transposed_source": "derived"}),
    (192, 1, {"block_m": 32, "num_waves": 8}),
    (256, 0, {"block_m": 32, "transposed_source": "derived"}),
    (320, 0, {"block_m": 32}),
    (384, 1, {"block_m": 32, "num_waves": 8}),
)


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("arm", TEAM_BM32, ids=_arm_id)
def test_team_block_m32(arm, dropout):
    """Against fp64, then five more runs each bitwise equal to the block_m 16 build."""
    head_dim, causal_type, overrides = arm
    ov = tuple(overrides.items())
    ref_ov = tuple((k, v) for k, v in ov if k != "block_m")
    want = [t.clone() for t in _dense_case(head_dim, (1000, 1000), causal_type, dropout=dropout, overrides=ref_ov)]
    for run in range(5):
        got = _dense_case(head_dim, (1000, 1000), causal_type, dropout=dropout, overrides=ov)
        for name, g, w in zip(("dK", "dV"), got, want):
            n = int((_bits(g) != _bits(w)).sum())
            assert n == 0, f"{arm} run {run}: {name} differs from block_m 16 in {n} elements"


RACE_RUNS = 40


def test_team_race():
    """The race fix, where it bit: hd 320, the wide team (two contraction shards,
    the plan's other knobs), block_m 32, at B2 H8 S4096 bf16, the size at which
    the hand-written kernel's dK and dV came out wrong on every run. Each of
    RACE_RUNS runs must equal the block_m 16 build bit for bit, and fp64."""
    b, h, s, hd = 2, 8, 4096, 320
    torch.manual_seed(0)
    q, k, v, do = (torch.randn(b, h, s, hd, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    scale = hd ** -0.5
    lse = torch.empty(b, h, s, device="cuda")
    delta = torch.empty(b, h, s, device="cuda")
    refs = []
    for z in range(b):
        for i in range(h):
            r = bwd_reference(q[z, i:i + 1], k[z, i:i + 1], v[z, i:i + 1], do[z, i:i + 1], scale)
            lse[z, i], delta[z, i] = r["lse"][0], r["delta"][0]
            refs.append((r["dk"][0].float(), r["dv"][0].float()))
            del r
    lse, delta = lse.view(b * h, s), delta.view(b * h, s)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    args = (q, k, v, do, dk, dv, lse, delta, b, s)

    def run(overrides):
        key = (hd, hd, "bf16", 0, False, False, h, overrides)
        _run(f"race {overrides}", key, "wide", args, dk, dv, dict(seqlen_k=s, scale=scale))
        return _bits(dk).clone(), _bits(dv).clone()

    want = run(())
    runtime = fmha.plan_runtime(0, s)
    knobs = _build(hd, hd, "bf16", 0, False, False, h, (("block_m", 32),), **runtime)[2]
    assert knobs.block_m == 32 and _build(hd, hd, "bf16", 0, False, False, h, (), **runtime)[2].block_m == 16
    for z in range(b):
        for i in range(h):
            ref_dk, ref_dv = refs[z * h + i]
            check_dkdv(f"race block_m 16 dK b{z} h{i}", dk[z, i], ref_dk.double())
            check_dkdv(f"race block_m 16 dV b{z} h{i}", dv[z, i], ref_dv.double())
    bad = []
    for n in range(RACE_RUNS):
        got = run((("block_m", 32),))
        diff = sum(int((g != w).sum()) for g, w in zip(got, want))
        if diff:
            bad.append((n, diff))
    assert not bad, f"block_m 32 differs from block_m 16 on {len(bad)}/{RACE_RUNS} runs: {bad[:5]}"

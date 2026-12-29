#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The dQ body (`dq.py`, every head dim of the ladder 16-512, unsharded and
sharded) over the feature cross product, against fp64: causal types 0-3 with
numeric windows, Sq > Sk (rows that see no key), bias with dB and without it
(zero dB strides), dropout, padded heads with NaN slack, GQA, f16 and bf16;
varlen with both LSE layouts, and the TH layout on a dense call; VarlenBits bit 18
(`principal_diagonal_choice`) over dense and varlen shapes; and every value of
the knobs: `kv_prefetch_dist` (0, 1) and `kt_lds_layout` ('scalar', i.e. K^T
derived from the K tile, and 'transposed') at every head dim, plus fp_mode,
lpt_tile_order, kv_addr_hoist, sched_strategy, block_n, num_waves, shards and
tile_fastest_kv_bytes (the grid order).

Each build comes from the dispatcher (`tuning_dq.plan` / `builder`, plus the
case's knob overrides). Rows that see no key run twice, with the forward's +inf
LSE and with a finite one, so the mask alone must zero them (dQ = 0 there). dQ and
dB start NaN-filled, so each run also checks that every element the body owns is
written. Tolerances are gfx942's (`jit_common.py`).

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 8 modules/flash/flyc/gfx1201/test_bwd_dq_bodies.py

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
    check_dq,
    dead_lse_variants,
    dense_keep,
    dropout_keep,
    dropout_kwargs,
    dtype_of,
    keep_mask,
    np,
    operand,
    pytestmark,
    torch,
    varlen_batch,
)

import fmha_utils as fmha  # noqa: E402
import tuning_dq  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)


@functools.cache
def _build(d, dtype, causal_type, bias, dropout, num_heads, overrides=(), **runtime):
    """(launcher, knobs) of the plan for real head dim `d`, `overrides` pinned,
    for a call with these runtime values (`fmha.plan_runtime`)."""
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=d,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_dq.plan("gfx1201", meta, overrides=dict(overrides) or None, **runtime)
    return tuning_dq.builder("gfx1201", meta, knobs), knobs, meta.block_dmodel


def _run(tag, key, args, dq, dbias, kwargs, db_owned=None):
    """One launch on NaN-filled dQ and dB; every owned element written. `db_owned`
    lists the blocks of dB (index tuples) a varlen launch owns: each sequence's
    slot, its local rows and columns."""
    runtime = fmha.plan_runtime(key[2],
                                args[-1],
                                kwargs.get("seqlen_k"),
                                kwargs.get("window"))
    fn = _build(*key, **runtime)[0]
    dq.fill_(float("nan"))
    if dbias is not None:
        dbias.fill_(float("nan"))
        kwargs = dict(kwargs, dbias=dbias)
    fn(*args, **kwargs)
    torch.cuda.synchronize()
    assert_written(tag, dQ=dq)
    if dbias is not None:
        for block in db_owned or [(...,)]:
            assert_written(tag, dB=dbias[block])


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
                nan_slack=None,
                lse_layout="ht",
                heads=(4, 2)):
    """B2 H4 Hk2 (GQA; `heads`: (H, Hk)) on `shape`, against fp64, with each LSE
    variant of rows that see no key. `nan_slack` (default: `padded`) NaN-fills
    the padded slack. Returns (dQ, dB or None) per LSE variant."""
    dt = dtype_of(dtype)
    b, (h, hk) = 2, heads
    sq, sk = shape
    d = head_dim - 5 if padded else head_dim     # slack up to ceil8(d)
    nan_slack = padded if nan_slack is None else nan_slack
    torch.manual_seed(head_dim * 7 + causal_type + sq)
    if padded and not nan_slack:
        q, k, v, do = (torch.randn(*s, -(-d // 8) * 8, device="cuda", dtype=dt) for s in
                       ((b, h, sq), (b, hk, sk), (b, hk, sk), (b, h, sq)))
        for t in (q, k, v, do):
            t[..., d:] = 0
        q, k, v, do = (t[..., :d] for t in (q, k, v, do))
    else:
        q = operand(b, h, sq, d, dt=dt, nan_slack=nan_slack)
        k = operand(b, hk, sk, d, dt=dt, nan_slack=nan_slack)
        v = operand(b, hk, sk, d, dt=dt, nan_slack=nan_slack)
        do = operand(b, h, sq, d, dt=dt, nan_slack=nan_slack)
    dq = operand(b, h, sq, d, dt=dt, nan_slack=padded)
    scale = d ** -0.5
    mask = band(causal_type, window, p, sq, sk)
    bias_t = operand(b, h, sq, sk, dt=dt, nan_slack=True) if bias else None
    keep = dense_keep(b, h, sq, sk) if dropout else None
    r = bwd_reference(q, k, v, do, scale, mask=mask, bias=bias_t, keep=keep)
    kw = dict(seqlen_k=sk, scale=scale)
    if window is not None:
        kw["window"] = window
    kw["varlen"] = fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p], lse_layout=LSE_LAYOUTS[lse_layout])
    dbias = None
    if bias:
        dbias = operand(b, h, sq, sk, dt=dt, nan_slack=True)
        kw["bias"] = bias_t
    if dropout:
        kw.update(dropout_kwargs())
    key = (d, dtype, causal_type, bias, dropout, h, tuple(sorted(overrides)))
    outs = []
    for lse_name, lse in dead_lse_variants(r["lse"], r["live"]):
        rows = (lse, r["delta"])
        if lse_layout == "th":      # (B, H, Sq) -> (B * Sq, H)
            rows = tuple(t.transpose(1, 2).reshape(b * sq, h).contiguous() for t in rows)
        else:
            rows = tuple(t.reshape(b * h, sq).contiguous() for t in rows)
        tag = f"{key} w={window} p={p} {shape} lse={lse_name} {lse_layout} heads={heads}"
        _run(tag, key, (q, k, v, do, dq, *rows, b, sq), dq, dbias, kw)
        check_dq(f"dQ {tag}", dq, r["dq"], r["live"])
        if bias:
            check_dq(f"dB {tag}", dbias, r["ds"])
        outs.append((dq.clone(), None if dbias is None else dbias.clone()))
    return outs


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


@pytest.mark.parametrize("head_dim", (32, 128, 512))
def test_bias_no_db(head_dim):
    """A bias whose gradient is not wanted: zero dB strides (one expanded row),
    so the body must write no dB at all."""
    b, h, sq, sk = 2, 4, 200, 300
    torch.manual_seed(head_dim)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq = torch.empty_like(q)
    bias = operand(b, h, sq, sk, dt=torch.bfloat16, nan_slack=True)
    scale = head_dim ** -0.5
    r = bwd_reference(q, k, v, do, scale, bias=bias)
    db_row = torch.full((1, 1, 1, sk), float("nan"), device="cuda", dtype=torch.bfloat16)
    key = (head_dim, "bf16", 0, True, False, h, ())
    tag = f"{key} no dB"
    _run(tag,
         key,
         (q, k, v, do, dq, r["lse"].reshape(b * h, sq), r["delta"].reshape(b * h, sq), b, sq),
         dq,
         None,
         dict(seqlen_k=sk, scale=scale, bias=bias, dbias=db_row.expand(b, h, sq, sk)))
    assert int(torch.isnan(db_row).sum()) == sk, f"{tag}: dB written although its strides are zero"
    check_dq(f"dQ {tag}", dq, r["dq"], r["live"])


def _varlen_case(head_dim,
                 seqs,
                 p=0,
                 causal_type=0,
                 window=None,
                 bias=False,
                 dropout=False,
                 lse_layout="ht",
                 overrides=(),
                 heads=(4, 2)):
    """A compact batch of `seqs` (H4 Hk2; `heads`: (H, Hk)), each sequence against
    its own fp64 reference, with each LSE variant of rows that see no key. The
    bias (and dB) is BHSS, (sequences, H, max_sq, max_sk) with rows and columns
    local to each sequence. The dropout stream's planes are (sequence, head), its
    rows and columns local, pitched by the max lengths. Returns (dQ, dB or None)
    per LSE variant."""
    h, hk = heads
    cu_q, cu_k, varlen = varlen_batch(seqs, p, LSE_LAYOUTS[lse_layout])
    tq, tk = cu_q[-1], cu_k[-1]
    mq, mk = max(a for a, _ in seqs), max(c for _, c in seqs)
    torch.manual_seed(head_dim + tq)
    q = torch.randn(1, h, tq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, tk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq = torch.empty_like(q)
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
        refs.append((qs, ks, r))
    kw = dict(seqlen_k=mk, num_seqlens=len(seqs), varlen=varlen, scale=scale)
    if window is not None:
        kw["window"] = window
    dbias = None
    if bias:
        dbias = operand(len(seqs), h, mq, mk, dt=torch.bfloat16, nan_slack=True)
        kw["bias"] = bias_t
    if dropout:
        kw.update(dropout_kwargs())
    key = (head_dim, "bf16", causal_type, bias, dropout, h, overrides)
    owned = [(z, slice(None), slice(0, sq), slice(0, sk)) for z, (sq, sk) in enumerate(seqs)]
    outs = []
    for lse_name, lse_in in dead_lse_variants(lse, live):
        rows = (lse_in, delta)
        if lse_layout == "th":
            rows = tuple(t.t().contiguous() for t in rows)
        tag = f"{key} w={window} p={p} varlen lse={lse_name} {lse_layout} heads={heads}"
        _run(tag, key, (q, k, v, do, dq, *rows, 1, mq), dq, dbias, kw, owned)
        for z, (qs, ks, r) in enumerate(refs):
            check_dq(f"dQ {tag} seq{z}", dq[0, :, qs], r["dq"], r["live"])
            if bias:
                check_dq(f"dB {tag} seq{z}", dbias[owned[z]], r["ds"])
        outs.append((dq.clone(), None if dbias is None else dbias.clone()))
    return outs


@pytest.mark.parametrize("lse_layout", tuple(LSE_LAYOUTS))
@pytest.mark.parametrize("feature", ("plain", "dropout", "bias"))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_varlen(head_dim, causal_type, feature, lse_layout):
    if feature == "bias" and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    _varlen_case(head_dim,
                 SEQS,
                 causal_type=causal_type,
                 bias=feature == "bias",
                 dropout=feature == "dropout",
                 lse_layout=lse_layout)


@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", (64, 256, 512))
def test_varlen_renumbered(head_dim, causal_type):
    """The grid renumbered tile-fastest (`tile_fastest_kv_bytes=0`) on a compact
    batch: each sequence's blocks are renumbered within its grid slot."""
    _varlen_case(head_dim,
                 SEQS,
                 causal_type=causal_type,
                 dropout=True,
                 overrides=(("tile_fastest_kv_bytes", 0),))


# GQA head packing (`q_heads_per_block`): (head dim, q heads per block, waves,
# GQA ratio). Each packed build is bitwise the unpacked build at BLOCK_M /
# q_heads (the same rows, KV regions and order per row), and right against
# fp64. Unsharded at 4, 8 and 16 waves, 16 rows per head, the K/V prefetch
# (192), the 16-wide KV tile (224) and head-dim shards (256, 512); a ratio
# twice the packing puts two blocks on one KV head.
DQ_PACKING = (
    (32, 4, 8, 4),
    (64, 2, 8, 4),
    (128, 8, 8, 8),
    (160, 2, 4, 2),
    (192, 4, 16, 4),
    (192, 8, 16, 8),
    (224, 8, 16, 8),
    (256, 2, 8, 2),
    (512, 2, 8, 4),
)
# (causal type, window, bias, dropout, padded, shape or "varlen")
DQ_PACK_FEATURES = (
    (0, None, False, False, False, (333, 517)),
    (1, None, False, False, False, (333, 517)),
    (2, None, False, False, False, (517, 333)),
    (3, (100, 37), False, False, False, (333, 517)),
    (0, None, True, False, False, (333, 517)),
    (2, None, False, True, False, (333, 517)),
    (0, None, True, True, True, (40, 517)),
    (2, None, False, False, True, (16, 700)),
    (0, None, True, False, False, "varlen"),
    (2, None, False, True, False, "varlen"),
)


def _pack_feature_id(f):
    ct, win, bias, dropout, padded, shape = f
    shape = shape if isinstance(shape, str) else "x".join(map(str, shape))
    w = f"w{win[0]}.{win[1]}" if win else ""
    return f"c{ct}{w}-b{int(bias)}-d{int(dropout)}-p{int(padded)}-{shape}"


@pytest.mark.parametrize("feature", DQ_PACK_FEATURES, ids=_pack_feature_id)
@pytest.mark.parametrize("arm", DQ_PACKING, ids=lambda a: f"{a[0]}-g{a[1]}-w{a[2]}-r{a[3]}")
def test_head_packing(arm, feature):
    head_dim, q_heads, waves, ratio = arm
    causal_type, window, bias, dropout, padded, shape = feature
    heads = (16, 16 // ratio)
    packed = (("num_waves", waves), ("q_heads_per_block", q_heads))
    unpacked = (("num_waves", waves // q_heads),)
    if shape == "varlen":
        got = [_varlen_case(head_dim,
                            SEQS,
                            causal_type=causal_type,
                            bias=bias,
                            dropout=dropout,
                            overrides=o,
                            heads=heads) for o in (packed, unpacked)]
    else:
        got = [_dense_case(head_dim,
                           shape,
                           causal_type=causal_type,
                           window=window,
                           bias=bias,
                           dropout=dropout,
                           padded=padded,
                           overrides=o,
                           heads=heads) for o in (packed, unpacked)]
    for (dq1, db1), (dq0, db0) in zip(*got):
        assert torch.equal(dq1.view(torch.int16), dq0.view(torch.int16)), "packed dQ differs from the unpacked build"
        if db1 is not None:
            assert torch.equal(db1.view(torch.int16), db0.view(torch.int16)), "packed dB differs from the unpacked build"


def test_head_packing_refuses_ratio():
    """A packed build refuses a call whose GQA ratio is not a multiple of its heads."""
    with pytest.raises(ValueError, match="GQA ratio"):
        _dense_case(128, (64, 64), overrides=(("q_heads_per_block", 4),), heads=(4, 2))


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", (64, 128, 512))
def test_lse_th(head_dim, causal_type, dropout):
    """A dense call with the TH LSE layout (bits 17:16 of a dense word)."""
    _dense_case(head_dim, SHAPES[causal_type == 2], causal_type=causal_type, dropout=dropout, lse_layout="th")


@pytest.mark.parametrize("shape", PD_SHAPES)
@pytest.mark.parametrize("window", PD_WINDOWS)
@pytest.mark.parametrize("p", (0, 1))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_principal_diagonal(head_dim, p, window, shape):
    """Numeric windows under both principal diagonals against fp64; rows that see
    no key get dQ = 0 under a +inf and a finite LSE."""
    if shape == "varlen":
        _varlen_case(head_dim, PD_SEQS, p=p, causal_type=3, window=window)
    else:
        _dense_case(head_dim, shape, causal_type=3, window=window, p=p)


# The two schedule arms, alone and together, at every head dim: K/V(j+1)
# carried in VGPRs (`kv_prefetch_dist=1`) and K^T loaded transposed
# (`kt_lds_layout='transposed'`). The policy picks both at 192 only; (0,
# 'scalar': K^T derived from the K tile) is every other width's.
_PF = (("kv_prefetch_dist", 1),)
_KT = (("kt_lds_layout", "transposed"),)
SCHEDULES = {"pf1": _PF, "kt_tr": _KT, "pf1_kt_tr": _PF + _KT}


def _feature_params():
    out = []
    for sched, ov in SCHEDULES.items():
        for feature in ("plain", "bias_drop_pad", "bias_drop_pad_zero_slack"):
            pf = sched.startswith("pf1")
            if feature.endswith("zero_slack") and not pf:
                continue     # NaN slack already covers it
            out.append(pytest.param(ov, feature, id=f"{sched}-{feature}"))
    return out


@pytest.mark.parametrize("overrides,feature", _feature_params())
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_schedule_arms(head_dim, causal_type, overrides, feature):
    """Each arm plain, and with bias (non-causal), dropout and a padded head; the
    prefetch arm also with zero slack, which it handles."""
    rich = feature != "plain"
    _dense_case(head_dim,
                SHAPES[causal_type == 2],
                causal_type=causal_type,
                bias=rich and not causal_type,
                dropout=rich,
                padded=rich,
                overrides=overrides,
                nan_slack=rich and not feature.endswith("zero_slack"))


# Knob arms: (head dim, causal type, overrides). Each pins a knob off its policy value.
KNOB_ARMS = (
    (128, 0, {"fp_mode": "fast"}),
    (128, 1, {"fp_mode": "fast"}),
    (96, 0, {"fp_mode": "safe"}),
    (96, 2, {"fp_mode": "safe"}),
    (128, 1, {"lpt_tile_order": False}),
    (384, 2, {"lpt_tile_order": False}),
    (128, 0, {"kv_addr_hoist": True}),
    (256, 1, {"kv_addr_hoist": True}),
    (384, 0, {"kv_addr_hoist": True}),
    (512, 1, {"kv_addr_hoist": False}),
    (512, 0, {"sched_strategy": "max-memory-clause"}),
    (384, 2, {"sched_strategy": ""}),
    (128, 0, {"sched_strategy": "max-memory-clause"}),
    (64, 0, {"block_n": 16}),
    (256, 1, {"shards": 1, "num_waves": 16, "block_n": 32}),
    (128, 0, {"num_waves": 4}),
    (192, 1, {"num_waves": 8}),
    (384, 0, {"shards": 2, "num_waves": 8}),
    (192, 1, {"shards": 2, "num_waves": 8, "block_n": 16}),
    (128, 0, {"shards": 2, "num_waves": 8}),
    # The reduction scratch past K and V (16 waves), and 8 shards aliasing V.
    (384, 2, {"shards": 4, "num_waves": 16}),
    (512, 1, {"shards": 8}),
    # The grid renumbered tile-fastest (`tile_fastest_kv_bytes`): always (0),
    # by the run-time test, true here (1 byte), and never (negative).
    (128, 0, {"tile_fastest_kv_bytes": 0}),
    (512, 2, {"tile_fastest_kv_bytes": 0}),
    (16, 2, {"tile_fastest_kv_bytes": 0}),
    (384, 1, {"tile_fastest_kv_bytes": 1}),
    (96, 0, {"tile_fastest_kv_bytes": 1}),
    (256, 2, {"tile_fastest_kv_bytes": -1}),
    # The bias prefetch (B(j+1) carried; inert in "plain") off where the
    # policy carries it, unsharded and sharded, and on at 192 (16 waves, the
    # transposed K^T), where it does not.
    (64, 0, {"bias_prefetch_dist": 0}),
    (384, 0, {"bias_prefetch_dist": 0}),
    (192, 0, {"bias_prefetch_dist": 1}),
    # dB's stores temporal where the policy streams them, and the reverse.
    (64, 0, {"db_nontemporal": False}),
    (256, 0, {"db_nontemporal": True}),
    # dQ's slack zeroed under the transposed K^T (the policy leaves it).
    (192, 0, {"zero_dq_slack": True}),
)


def _arm_id(a):
    return f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}"


@pytest.mark.parametrize("feature", ("plain", "bias_drop_pad"))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=_arm_id)
def test_knobs(arm, feature):
    head_dim, causal_type, overrides = arm
    rich = feature != "plain"
    _dense_case(head_dim,
                SHAPES[causal_type == 2],
                causal_type=causal_type,
                bias=rich and not causal_type,
                dropout=rich,
                padded=rich,
                overrides=tuple(overrides.items()))

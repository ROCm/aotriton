#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The dQ body on the layout API (`dq_layout.py`, head dims 16-512) against
`dq.py`, bit for bit (phase 4).

Both are built from one plan (`tuning_dq.plan`, plus a case's knob overrides)
and run on the same inputs; dQ and dB start NaN-filled and must come out with
identical bit patterns (NaN slack columns included), and every element the
kernel owns must be written. dB is bitwise at every head dim: the shards' S + dP
reduction sums in one fixed order on every shard (`utils.reduce_s_across_shards`),
so the shards of a row store the same bits. The matrix: the whole head-dim
ladder (unsharded and sharded), causal types 0-3 with numeric windows, Sq > Sk
(rows that see no key), bias with dB, without it (zero dB strides) and
broadcast, dropout, padded heads with NaN slack, GQA, f16 and bf16; LSE rows at
+inf; varlen with both LSE layouts and a BHSS bias and dB; VarlenBits bit 18
(`principal_diagonal_choice`) over dense and varlen shapes; the TH LSE layout
on a dense call; the host's refusal of a shared dB slot; and the knob arms,
including the two the policy never picks (`kv_prefetch_dist=1`,
`kt_lds_layout='transposed'`), alone and together at every head dim.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 4 modules/flash/flyc/gfx1201/test_dq_layout_ab.py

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
import tuning_dq  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from . import dq  # noqa: E402
from . import dq_layout  # noqa: E402

HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)
SEED, OFF1, OFF2, DROP_P = 1234, 1000, 5, 0.2
TL = fmha.WINDOW_TOPLEFT
BR = fmha.WINDOW_BOTRIGHT
PRINCIPAL_DIAGONAL = (fmha.VARLEN_PRINCIPAL_DIAGONAL_TOP_LEFT, fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT)


@functools.cache
def _builds(head_dim, dtype, causal_type, bias, dropout, padded, num_heads, overrides=()):
    """(dq.py's launcher, dq_layout.py's) for one plan."""
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=head_dim - 5 if padded else head_dim,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_dq.plan("gfx1201", meta, overrides=dict(overrides) or None)
    assert meta.block_dmodel == head_dim, (meta.block_dmodel, head_dim)
    return (dq.build_dq_module_primary(meta, knobs),
            dq_layout.build_dq_layout_module_primary(meta, knobs))


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _ab(tag, key, args, dq_out, db=None, db_owned=None, **kwargs):
    """Run both builds of `key` on `args` (Q, K, V, dO, LSE, Delta, batch, Sq)
    with outputs dQ (and dB) and compare them bit for bit. `db_owned`: the blocks
    of dB (index tuples) the kernel writes (default: all of it)."""
    q, k, v, do, lse, delta, *rest = args
    if db is not None:
        kwargs["dbias"] = db
    got = []
    for fn in _builds(*key):
        dq_out.fill_(float("nan"))
        if db is not None:
            db.fill_(float("nan"))
        fn(q, k, v, do, dq_out, lse, delta, *rest, **kwargs)
        torch.cuda.synchronize()
        got.append((dq_out.clone(), None if db is None else db.clone()))
    (a0, b0), (a1, b1) = got
    assert torch.equal(_bits(a0), _bits(a1)), f"{tag}: dQ differs in {int((_bits(a0) != _bits(a1)).sum())} elements"
    n = int(torch.isnan(a1).sum())
    assert n == 0, f"{tag}: dQ keeps {n} NaN (unwritten elements)"
    if db is not None:
        nd = int((_bits(b0) != _bits(b1)).sum())
        assert nd == 0, f"{tag}: dB differs in {nd} elements"
        for block in db_owned or [(...,)]:
            n = int(torch.isnan(b1[block]).sum())
            assert n == 0, f"{tag}: dB keeps {n} NaN in {block} (unwritten elements)"


def _tensor(*shape, dt, nan_slack=False):
    """`shape`, its D pitch ceil8(D) (the 8xD contract); the slack NaN if `nan_slack`."""
    *lead, d = shape
    full = torch.full((*lead, -(-d // 8) * 8), float("nan"), device="cuda", dtype=dt)
    view = full[..., :d]
    view.copy_(torch.randn(*shape, device="cuda", dtype=dt))
    if not nan_slack:
        full[..., d:] = 0
    return view


def _rows(q, k, scale, rows_shape, h):
    """(LSE, Delta) of plausible magnitude, in `rows_shape`: the logsumexp of the
    unmasked scores (GQA-expanded), every seventh row +inf (a row the forward
    found no key for); Delta small and random."""
    kk = k.float().repeat_interleave(h // k.shape[1], dim=1)
    s = torch.einsum("bhqd,bhkd->bhqk", torch.nan_to_num(q.float()), torch.nan_to_num(kk)) * scale
    lse = torch.logsumexp(s, dim=-1).reshape(rows_shape).contiguous()
    lse.view(-1)[::7] = float("inf")
    delta = torch.randn(rows_shape, device="cuda") * 0.1
    return lse, delta


def _dropout_kwargs():
    return dict(dropout_p=DROP_P,
                philox_seed=SEED,
                philox_offset1=torch.tensor([OFF1], dtype=torch.int64, device="cuda"),
                philox_offset2=OFF2)


# (causal_type, window): none, top-left, bottom-right, two numeric bands.
WINDOWS = ((0, None), (1, None), (2, None), (3, (100, 37)), (3, (-1, 3)))
# Sq > Sk: under a band some rows see no key.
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
    dq_out = _tensor(b, h, sq, d, dt=dt, nan_slack=padded)
    lse, delta = _rows(q, k, d ** -0.5, (b * h, sq), h)
    kw = dict(seqlen_k=sk, scale=d ** -0.5)
    db = None
    if bias:
        kw["bias"] = torch.randn(b, h, sq, sk, device="cuda", dtype=dt)
        db = torch.empty_like(kw["bias"])
    if dropout:
        kw.update(_dropout_kwargs())
    if win is not None:
        kw["window"] = win
    key = (head_dim, dtype, causal_type, bias, dropout, padded, h)
    _ab(f"{key} w={win} {shape}", key, (q, k, v, do, lse, delta, b, sq), dq_out, db, **kw)


def _bias_case(head_dim):
    b, h, sq, sk = 2, 4, 200, 300
    torch.manual_seed(head_dim)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq_out = torch.empty_like(q)
    lse, delta = _rows(q, k, head_dim ** -0.5, (b * h, sq), h)
    key = (head_dim, "bf16", 0, True, False, False, h)
    return key, (q, k, v, do, lse, delta, b, sq), dq_out, sk


@pytest.mark.parametrize("head_dim", (32, 128, 384, 512))
def test_bias_no_db(head_dim):
    """A bias whose gradient is not wanted: zero dB strides (one expanded row),
    so the kernel must write no dB at all."""
    key, args, dq_out, sk = _bias_case(head_dim)
    b, h, sq = args[6], args[0].shape[1], args[7]
    bias = torch.randn(b, h, sq, sk, device="cuda", dtype=torch.bfloat16)
    db_row = torch.empty(1, 1, 1, sk, device="cuda", dtype=torch.bfloat16)
    # Filled through the expanded view, compared through the real row.
    got = []
    for fn in _builds(*key):
        dq_out.fill_(float("nan"))
        db_row.fill_(float("nan"))
        fn(*args[:4], dq_out, *args[4:], seqlen_k=sk, bias=bias, dbias=db_row.expand(b, h, sq, sk))
        torch.cuda.synchronize()
        got.append(dq_out.clone())
        assert int(torch.isnan(db_row).sum()) == sk, "dB written although its strides are zero"
    assert torch.equal(_bits(got[0]), _bits(got[1])), "dQ differs"
    assert int(torch.isnan(got[1]).sum()) == 0


@pytest.mark.parametrize("head_dim", (64, 512))
def test_bias_broadcast(head_dim):
    """A bias broadcast over sequences and heads (zero strides on axes 0 and 1),
    with a full dB."""
    key, args, dq_out, sk = _bias_case(head_dim)
    b, h, sq = args[6], args[0].shape[1], args[7]
    bias = torch.randn(1, 1, sq, sk, device="cuda", dtype=torch.bfloat16).expand(b, h, sq, sk)
    db = torch.empty(b, h, sq, sk, device="cuda", dtype=torch.bfloat16)
    _ab(f"{key} broadcast bias", key, args, dq_out, db, seqlen_k=sk, bias=bias)


@pytest.mark.parametrize("axis", (0, 1))
def test_db_shared_slot_refused(axis):
    """A dB with a zero stride on the sequence or head axis would be stored by
    several sequences (heads) at once: the host refuses it, in both builds."""
    key, args, dq_out, sk = _bias_case(128)
    b, h, sq = args[6], args[0].shape[1], args[7]
    bias = torch.randn(b, h, sq, sk, device="cuda", dtype=torch.bfloat16)
    shape = [b, h, sq, sk]
    shape[axis] = 1
    db = torch.empty(*shape, device="cuda", dtype=torch.bfloat16).expand(b, h, sq, sk)
    for fn in _builds(*key):
        with pytest.raises(ValueError):
            fn(*args[:4], dq_out, *args[4:], seqlen_k=sk, bias=bias, dbias=db)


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


def _varlen_rows(h, tokens, layout):
    """(LSE, Delta) of a packed batch in `layout`, every seventh entry +inf."""
    shape = (h, tokens) if layout == fmha.VARLEN_LSE_LAYOUT_HT else (tokens, h)
    lse = torch.rand(shape, device="cuda") * 4 + 4
    lse.view(-1)[::7] = float("inf")
    return lse, torch.randn(shape, device="cuda") * 0.1


# (seqlen_q, seqlen_k) per sequence: decode, shorter and longer K, ragged tiles.
SEQS = ((1, 300), (64, 320), (130, 130), (300, 37), (37, 200))
LSE_LAYOUTS = {"ht": fmha.VARLEN_LSE_LAYOUT_HT, "th": fmha.VARLEN_LSE_LAYOUT_TH}


@pytest.mark.parametrize("lse_layout", LSE_LAYOUTS)
@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_varlen(head_dim, causal_type, bias, dropout, lse_layout):
    if bias and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    layout = LSE_LAYOUTS[lse_layout]
    h, hk = 4, 2
    cu_q, cu_k, varlen = _varlen(SEQS, lse_layout=layout)
    mq, mk = max(a for a, _ in SEQS), max(c for _, c in SEQS)
    torch.manual_seed(head_dim)
    q = torch.randn(1, h, cu_q[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, cu_k[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq_out = torch.empty_like(q)
    lse, delta = _varlen_rows(h, cu_q[-1], layout)
    kw = dict(seqlen_k=mk, num_seqlens=len(SEQS), varlen=varlen)
    db = None
    if bias:
        # BHSS: (Z, Hq, max_seqlen_q, max_seqlen_k), local rows and columns.
        kw["bias"] = torch.randn(len(SEQS), h, mq, mk, device="cuda", dtype=torch.bfloat16)
        db = torch.empty_like(kw["bias"])
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, "bf16", causal_type, bias, dropout, False, h)
    # Each sequence owns its slot's local (sq, sk) block of dB.
    owned = [(z, slice(None), slice(0, a), slice(0, c)) for z, (a, c) in enumerate(SEQS)]
    _ab(f"{key} varlen {lse_layout}", key, (q, k, v, do, lse, delta, 1, mq), dq_out, db, owned, **kw)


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
        cu_q, cu_k, varlen = _varlen(PD_SEQS, p)
        torch.manual_seed(head_dim + cu_q[-1])
        q = torch.randn(1, h, cu_q[-1], head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, h, cu_k[-1], head_dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        do = torch.randn_like(q)
        dq_out = torch.empty_like(q)
        lse, delta = _varlen_rows(h, cu_q[-1], fmha.VARLEN_LSE_LAYOUT_HT)
        _ab(f"{key} w={window} p={p} varlen",
            key,
            (q, k, v, do, lse, delta, 1, max(a for a, _ in PD_SEQS)),
            dq_out,
            seqlen_k=max(c for _, c in PD_SEQS),
            num_seqlens=len(PD_SEQS),
            varlen=varlen,
            window=window)
        return
    sq, sk = shape
    torch.manual_seed(head_dim + sq)
    q = torch.randn(2, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq_out = torch.empty_like(q)
    lse, delta = _rows(q, k, head_dim ** -0.5, (2 * h, sq), h)
    _ab(f"{key} w={window} p={p} {shape}",
        key,
        (q, k, v, do, lse, delta, 2, sq),
        dq_out,
        seqlen_k=sk,
        window=window,
        varlen=fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p]))


@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", (64, 128, 512))
def test_lse_th(head_dim, causal_type):
    """A dense call with the TH LSE layout (bits 17:16 of a dense word)."""
    b, h, sq, sk = 2, 4, 200, 300
    torch.manual_seed(head_dim)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    dq_out = torch.empty_like(q)
    lse, delta = _rows(q, k, head_dim ** -0.5, (b * h, sq), h)
    # (B, H, Sq) -> (B * Sq, H)
    lse = lse.view(b, h, sq).transpose(1, 2).reshape(b * sq, h).contiguous()
    delta = delta.view(b, h, sq).transpose(1, 2).reshape(b * sq, h).contiguous()
    key = (head_dim, "bf16", causal_type, False, False, False, h)
    _ab(f"{key} lse=TH",
        key,
        (q, k, v, do, lse, delta, b, sq),
        dq_out,
        seqlen_k=sk,
        varlen=fmha.varlen_dense(lse_layout=fmha.VARLEN_LSE_LAYOUT_TH))


# Knob arms: (head dim, causal type, overrides, shape). Every head dim takes the
# two arms the policy never picks (`kv_prefetch_dist=1`, `kt_lds_layout=
# 'transposed'`), alone and together; the rest pin a knob off its policy value.
_PF = {"kv_prefetch_dist": 1}
_KT = {"kt_lds_layout": "transposed"}
KNOB_ARMS = tuple((hd, ct, ov, (333, 517) if ct != 2 else (517, 333))
                  for hd in HEAD_DIMS
                  for ov in (_PF, _KT, {**_PF, **_KT})
                  for ct in (0, 2)) + (
    (128, 0, {"fp_mode": "fast"}, (333, 517)),
    (128, 1, {"fp_mode": "fast"}, (333, 517)),
    (96, 0, {"fp_mode": "safe"}, (333, 517)),
    (96, 2, {"fp_mode": "safe"}, (517, 333)),
    (128, 1, {"lpt_tile_order": False}, (333, 517)),
    (384, 2, {"lpt_tile_order": False}, (517, 333)),
    (128, 0, {"kv_addr_hoist": True}, (333, 517)),
    (256, 1, {"kv_addr_hoist": True}, (333, 517)),
    (384, 0, {"kv_addr_hoist": False}, (333, 517)),
    (512, 1, {"kv_addr_hoist": False}, (333, 517)),
    (512, 0, {"sched_strategy": ""}, (333, 517)),
    (128, 0, {"sched_strategy": "max-memory-clause"}, (333, 517)),
    (64, 0, {"block_n": 16}, (333, 517)),
    (256, 1, {"block_n": 16}, (333, 517)),
    (128, 0, {"num_waves": 4}, (333, 517)),
    (192, 1, {"num_waves": 8}, (333, 517)),
    (384, 0, {"shards": 2, "num_waves": 8}, (333, 517)),
    (192, 1, {"shards": 2, "num_waves": 8, "block_n": 16}, (333, 517)),
    (128, 0, {"shards": 2, "num_waves": 8}, (333, 517)),
    # The reduction scratch past K and V (16 waves), and 8 shards aliasing V.
    (384, 2, {"shards": 4, "num_waves": 16}, (517, 333)),
    (512, 1, {"shards": 8}, (333, 517)),
)


def _arm_id(a):
    return f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}"


@pytest.mark.parametrize("feature", ("plain", "bias_drop_pad"))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=_arm_id)
def test_knobs(arm, feature):
    head_dim, causal_type, overrides, (sq, sk) = arm
    if feature != "plain" and causal_type:
        bias, dropout, padded = False, True, True
    else:
        bias = dropout = padded = feature != "plain"
    h, hk = 4, 2
    d = head_dim - 5 if padded else head_dim
    torch.manual_seed(head_dim + sq)
    q = _tensor(2, h, sq, d, dt=torch.bfloat16, nan_slack=padded)
    k = _tensor(2, hk, sk, d, dt=torch.bfloat16, nan_slack=padded)
    v = _tensor(2, hk, sk, d, dt=torch.bfloat16, nan_slack=padded)
    do = _tensor(2, h, sq, d, dt=torch.bfloat16, nan_slack=padded)
    dq_out = _tensor(2, h, sq, d, dt=torch.bfloat16, nan_slack=padded)
    lse, delta = _rows(q, k, d ** -0.5, (2 * h, sq), h)
    kw = dict(seqlen_k=sk)
    db = None
    if bias:
        kw["bias"] = torch.randn(2, h, sq, sk, device="cuda", dtype=torch.bfloat16)
        db = torch.empty_like(kw["bias"])
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, "bf16", causal_type, bias, dropout, padded, h, tuple(sorted(overrides.items())))
    _ab(f"{key} {(sq, sk)}", key, (q, k, v, do, lse, delta, 2, sq), dq_out, db, **kw)

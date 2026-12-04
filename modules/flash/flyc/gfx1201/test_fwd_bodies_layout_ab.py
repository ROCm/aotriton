#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The narrow and sharded forward bodies on the layout API
(`fwd_narrow_layout.py`, head dims 16 and 32; `fwd_sharded_layout.py`, 384 and
512) against their hand-written bodies (`fwd_narrow.py`, `fwd_sharded.py`), bit
for bit.

As `test_fwd_layout_ab.py`: both are built from one plan (`tuning_fwd.plan`,
plus a case's knob overrides) and run on the same inputs; O and LSE start
NaN-filled and must come out with identical bit patterns (NaN slack columns
included), and every element the kernel owns must be written. The plan's knobs
pick the body (`tuning_fwd.body`): narrow or sharded.
The matrix: causal types 0-3 with numeric windows, Sq > Sk (rows that see no
key), bias, dropout, padded heads with NaN slack, GQA, f16 and bf16; varlen;
VarlenBits bit 18 (`principal_diagonal_choice`) over dense and varlen shapes; a
null LSE; head dims off the ladder, padded up to these tiles; and the knob arms
the policy does not pick, `d_offset`, `strides_constexpr` and
`unsafe_no_kv_clamp` among them.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 4 modules/flash/flyc/gfx1201/test_fwd_bodies_layout_ab.py

Under pytest-xdist each worker takes GPU (worker index % device count).
"""

import functools
import importlib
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
import tuning_fwd  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from .tuning_fwd import body  # noqa: E402

HEAD_DIMS = (16, 32, 384, 512)
SEED, OFF1, OFF2, DROP_P = 1234, 1000, 5, 0.2
TL = fmha.WINDOW_TOPLEFT
BR = fmha.WINDOW_BOTRIGHT
PRINCIPAL_DIAGONAL = (fmha.VARLEN_PRINCIPAL_DIAGONAL_TOP_LEFT, fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT)


# By `tuning_fwd.body`: (module, hand-written builder, layout-API builder).
BODIES = {
    "narrow": ("fwd_narrow", "build_fwd_narrow_module_primary", "build_fwd_narrow_layout_module_primary"),
    "sharded": ("fwd_sharded", "build_fwd_sharded_module_primary", "build_fwd_sharded_layout_module_primary"),
}


def _builders(meta, knobs):
    module, old, new = BODIES[body(meta, knobs)]
    old_mod = importlib.import_module(f"{__package__}.{module}")
    new_mod = importlib.import_module(f"{__package__}.{module}_layout")
    return getattr(old_mod, old), getattr(new_mod, new)


@functools.cache
def _builds(head_dim, dtype, causal_type, bias, dropout, padded, num_heads, overrides=(), head_dim_v=None):
    """(the hand-written body, the layout-API one) for one plan."""
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=head_dim - 5 if padded else head_dim,
                             head_dim_v=head_dim_v,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_fwd.plan("gfx1201", meta, overrides=dict(overrides) or None)
    assert meta.block_dmodel == head_dim, (meta.block_dmodel, head_dim)
    return tuple(build(meta, knobs) for build in _builders(meta, knobs))


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _ab(tag, key, args, o, lse, owned_o=None, **kwargs):
    """Run both builds of `key` on `args` + (O, ...) and compare O and LSE bit for bit."""
    got = []
    for fn in _builds(*key):
        o.fill_(float("nan"))
        if lse is not None:
            lse.fill_(float("nan"))
        fn(*args[:3], o, *args[3:], lse=lse, **kwargs)
        torch.cuda.synchronize()
        got.append((o.clone(), None if lse is None else lse.clone()))
    (o0, l0), (o1, l1) = got
    assert torch.equal(_bits(o0), _bits(o1)), f"{tag}: O differs in {int((_bits(o0) != _bits(o1)).sum())} elements"
    if lse is not None:
        assert torch.equal(_bits(l0), _bits(l1)), f"{tag}: LSE differs in {int((_bits(l0) != _bits(l1)).sum())} rows"
        n = int(torch.isnan(l1).sum())
        assert n == 0, f"{tag}: LSE keeps {n} NaN (unwritten rows)"
    view = o1 if owned_o is None else owned_o(o1)
    n = int(torch.isnan(view).sum())
    assert n == 0, f"{tag}: O keeps {n} NaN (unwritten elements)"


def _tensor(*shape, dt, nan_slack=False):
    """`shape`, its D pitch ceil8(D) (the 8xD contract); the slack NaN if `nan_slack`."""
    *lead, d = shape
    full = torch.full((*lead, -(-d // 8) * 8), float("nan"), device="cuda", dtype=dt)
    view = full[..., :d]
    view.copy_(torch.randn(*shape, device="cuda", dtype=dt))
    if not nan_slack:
        full[..., d:] = 0
    return view


def _dropout_kwargs():
    return dict(dropout_p=DROP_P,
                philox_seed=SEED,
                philox_offset1=torch.tensor([OFF1], dtype=torch.int64, device="cuda"),
                philox_offset2=OFF2)


# (causal_type, window): none, top-left, bottom-right, two numeric bands.
WINDOWS = ((0, None), (1, None), (2, None), (3, (100, 37)), (3, (-1, 3)))
# Sq > Sk: under a band some rows see no key.
SHAPES = ((333, 517), (517, 333))


def _dense(head_dim, d, dtype, causal_type, win, bias, dropout, padded, shape):
    """One dense case: `d` the real head dim, `head_dim` the tile it pads up to."""
    dt = torch.bfloat16 if dtype == "bf16" else torch.float16
    b, h, hk = 2, 4, 2
    sq, sk = shape
    torch.manual_seed(d * 7 + causal_type)
    q = _tensor(b, h, sq, d, dt=dt, nan_slack=padded)
    k = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    v = _tensor(b, hk, sk, d, dt=dt, nan_slack=padded)
    o = _tensor(b, h, sq, d, dt=dt, nan_slack=padded)
    lse = torch.empty(b * h, sq, device="cuda")
    kw = dict(seqlen_k=sk, scale=d ** -0.5)
    if bias:
        kw["bias"] = torch.randn(b, h, sq, sk, device="cuda", dtype=dt)
    if dropout:
        kw.update(_dropout_kwargs())
    if win is not None:
        kw["window"] = win
    key = (head_dim, dtype, causal_type, bias, dropout, padded, h)
    _ab(f"{key} d={d} w={win} {shape}", key, (q, k, v, b, sq), o, lse, **kw)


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
    d = head_dim - 5 if padded else head_dim
    _dense(head_dim, d, dtype, causal_type, win, bias, dropout, padded, shape)


# Head dims off the ladder, by the tile they pad up to: odd, not a multiple of 8,
# a multiple of 8 or 16 short of the tile, the ladder's missing rungs (320, 448).
OFF_LADDER = {16: (1, 8, 12), 32: (20, 24, 30), 384: (260, 300, 320, 376), 512: (392, 448, 500)}
# (causal type, bias, dropout)
OFF_LADDER_FEATURES = ((0, False, False), (2, False, False), (0, True, False), (1, False, True))


@pytest.mark.parametrize("feature", OFF_LADDER_FEATURES, ids=lambda f: f"c{f[0]}-b{int(f[1])}-d{int(f[2])}")
@pytest.mark.parametrize("d", [d for ds in OFF_LADDER.values() for d in ds])
def test_off_ladder(d, feature):
    """Real head dims padded up to a narrow or sharded tile: the padded build
    (hdim is a run-time argument), NaN slack, several shapes of masking."""
    causal_type, bias, dropout = feature
    head_dim = next(hd for hd, ds in OFF_LADDER.items() if d in ds)
    _dense(head_dim, d, "bf16", causal_type, None, bias, dropout, True, SHAPES[causal_type == 2])


def _varlen(seqs, p=0):
    """(cu_q, cu_k, varlen) of a compact HT batch; numeric windows from diagonal `p`."""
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
                                 lse_layout=fmha.VARLEN_LSE_LAYOUT_HT)
    varlen["bits"] |= PRINCIPAL_DIAGONAL[p]
    return cu_q, cu_k, varlen


# (seqlen_q, seqlen_k) per sequence: decode, shorter and longer K, ragged tiles.
SEQS = ((1, 300), (64, 320), (130, 130), (300, 37), (37, 200))


@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_varlen(head_dim, causal_type, bias):
    if bias and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    h, hk = 4, 2
    cu_q, cu_k, varlen = _varlen(SEQS)
    torch.manual_seed(head_dim)
    q = torch.randn(1, h, cu_q[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, cu_k[-1], head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    o = torch.empty_like(q)
    lse = torch.empty(h, cu_q[-1], device="cuda")
    kw = dict(seqlen_k=max(c for _, c in SEQS), num_seqlens=len(SEQS), varlen=varlen)
    if bias:
        # BHSS: (Z, Hq, max_seqlen_q, max_seqlen_k), local rows and columns.
        kw["bias"] = torch.randn(len(SEQS),
                                 h,
                                 max(a for a, _ in SEQS),
                                 max(c for _, c in SEQS),
                                 device="cuda",
                                 dtype=torch.bfloat16)
    key = (head_dim, "bf16", causal_type, bias, False, False, h)
    _ab(f"{key} varlen", key, (q, k, v, 1, max(a for a, _ in SEQS)), o, lse, **kw)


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
        o = torch.empty_like(q)
        lse = torch.empty(h, cu_q[-1], device="cuda")
        _ab(f"{key} w={window} p={p} varlen",
            key,
            (q, k, v, 1, max(a for a, _ in PD_SEQS)),
            o,
            lse,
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
    o = torch.empty_like(q)
    lse = torch.empty(2 * h, sq, device="cuda")
    _ab(f"{key} w={window} p={p} {shape}",
        key,
        (q, k, v, 2, sq),
        o,
        lse,
        seqlen_k=sk,
        window=window,
        varlen=fmha.varlen_dense(principal_diagonal=PRINCIPAL_DIAGONAL[p]))


@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_lse_null(head_dim, causal_type):
    """No LSE pointer: O alone."""
    h = 2
    torch.manual_seed(head_dim)
    q = torch.randn(2, h, 200, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, h, 300, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    o = torch.empty_like(q)
    key = (head_dim, "bf16", causal_type, False, False, False, h)
    _ab(f"{key} lse=None", key, (q, k, v, 2, 200), o, None, seqlen_k=300)


# Knob arms: (head dim, causal type, overrides, shape). The policy picks none of
# these; each must still match the hand-written body at the same pin. `unsafe_no_kv_clamp`
# needs seqlen_k a multiple of BLOCK_N, and memory for one more KV tile: the
# prefetch past the last tile reads it (unclamped, it faults at hd 512).
KNOB_ARMS = (
    # narrow
    (16, 0, {"fp_mode": "fast"}, (333, 517)),
    (32, 1, {"fp_mode": "safe"}, (333, 517)),
    (16, 2, {"lpt_tile_order": False}, (517, 333)),
    (32, 0, {"kv_addr_hoist": False}, (333, 517)),
    (16, 1, {"kv_addr_hoist": False}, (333, 517)),
    (16, 0, {"block_n": 32}, (333, 517)),
    (16, 0, {"block_n": 64}, (333, 517)),
    (32, 0, {"block_n": 128}, (333, 517)),
    (16, 0, {"block_m": 64}, (333, 517)),
    (32, 1, {"block_m": 256}, (333, 517)),
    (32, 0, {"sched_strategy": "max-memory-clause"}, (333, 517)),
    (16, 1, {"sched_strategy": ""}, (333, 517)),
    (32, 0, {"unsafe_no_kv_clamp": True}, (200, 256)),
    (16, 1, {"unsafe_no_kv_clamp": True}, (256, 256)),
    # sharded
    (384, 0, {"fp_mode": "fast"}, (333, 517)),
    (512, 1, {"fp_mode": "safe"}, (333, 517)),
    (512, 2, {"lpt_tile_order": False}, (517, 333)),
    (384, 0, {"kv_addr_hoist": True}, (333, 517)),
    (512, 1, {"kv_addr_hoist": False}, (333, 517)),
    (512, 0, {"sched_strategy": ""}, (333, 517)),
    (384, 0, {"shards": 3}, (333, 517)),
    (384, 2, {"shards": 3}, (517, 333)),
    (512, 0, {"shards": 2}, (333, 517)),
    (512, 1, {"shards": 2}, (333, 517)),
    (512, 0, {"unsafe_no_kv_clamp": True}, (200, 256)),
    (384, 1, {"unsafe_no_kv_clamp": True}, (256, 256)),
)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=lambda a: f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}")
def test_knobs(arm, dropout):
    head_dim, causal_type, overrides, (sq, sk) = arm
    h, hk = 4, 2
    torch.manual_seed(head_dim + sq)
    q = torch.randn(2, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    slack = 128 if overrides.get("unsafe_no_kv_clamp") else 0
    k = torch.randn(2, hk, sk + slack, head_dim, device="cuda", dtype=torch.bfloat16)[:, :, :sk]
    v = torch.randn(2, hk, sk + slack, head_dim, device="cuda", dtype=torch.bfloat16)[:, :, :sk]
    o = torch.empty_like(q)
    lse = torch.empty(2 * h, sq, device="cuda")
    kw = dict(seqlen_k=sk)
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, "bf16", causal_type, False, dropout, False, h, tuple(sorted(overrides.items())))
    _ab(f"{key} {(sq, sk)}", key, (q, k, v, 2, sq), o, lse, **kw)


@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_strides_constexpr(head_dim, causal_type):
    """Folded strides: dense compact BHSD, seqlen_q == seqlen_k, no GQA."""
    h, s = 3, 300
    torch.manual_seed(head_dim)
    q = torch.randn(2, h, s, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    o = torch.empty_like(q)
    lse = torch.empty(2 * h, s, device="cuda")
    key = (head_dim, "bf16", causal_type, False, False, False, h, (("strides_constexpr", True),))
    _ab(f"{key}", key, (q, k, v, 2, s), o, lse, seqlen_k=s)


# (head dim, V/O window width, its offsets)
D_OFFSET_WINDOWS = ((32, 16, (0, 16)), (384, 128, (0, 256)), (512, 256, (0, 256)))


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("window", [(hd, w, off) for hd, w, offs in D_OFFSET_WINDOWS for off in offs],
                         ids=lambda x: f"{x[0]}-v{x[1]}-off{x[2]}")
def test_d_offset(window, causal_type, dropout):
    """A V/O window of `width` columns at `d_offset` of a wider head: O outside
    the window is not the kernel's (it stays NaN in both)."""
    head_dim, width, d_offset = window
    h, sq, sk = 2, 200, 300
    torch.manual_seed(d_offset + causal_type)
    q = torch.randn(2, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    o = torch.empty_like(q)
    lse = torch.empty(2 * h, sq, device="cuda")
    kw = dict(seqlen_k=sk)
    if dropout:
        kw.update(_dropout_kwargs())
    key = (head_dim, "bf16", causal_type, False, dropout, False, h, (("d_offset", d_offset),), width)
    _ab(f"{key}", key, (q, k, v, 2, sq), o, lse, owned_o=lambda t: t[..., d_offset:d_offset + width], **kw)

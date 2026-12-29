#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every forward body (narrow: head dims 16 and 32; main: 48-256; sharded: 384
and 512) over the feature cross product, against fp64: causal types 0-3 with
numeric windows, Sq > Sk (rows that see no key), bias, dropout, padded heads with
NaN slack, GQA, f16 and bf16; head dims off the ladder; varlen; VarlenBits bit 18
(`principal_diagonal_choice`) over dense and varlen shapes; a null LSE; and every
value of the knobs the policy does not pick (`d_offset`, `strides_constexpr`,
`unsafe_no_kv_clamp`, fp_mode, lpt_tile_order, kv_addr_hoist, row_subtiles,
block_n, block_m, sched_strategy, shards).

Every case is built through the dispatcher (`tuning_fwd.plan` / `builder`, plus
the case's knob overrides) and asserts the body `tuning_fwd.body` picks for it,
so a policy change cannot move a case off the body it covers. O and LSE start
NaN-filled, so each run also checks that every element the body owns is written
(O = 0, LSE = +inf on rows that see no key).

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest -n 8 modules/flash/flyc/gfx1201/test_fwd_bodies.py

Under pytest-xdist each worker takes GPU (worker index % device count).
"""

import functools

import pytest

from .jit_common import (  # noqa: F401
    PD_SEQS,
    PD_SHAPES,
    PD_WINDOWS,
    SEQS,
    SHAPES,
    WINDOWS,
    assert_written,
    band,
    check_fwd,
    dense_keep,
    dense_varlen,
    dropout_keep,
    dropout_kwargs,
    dtype_of,
    fwd_reference,
    keep_mask,
    np,
    operand,
    pytestmark,
    torch,
    varlen_batch,
)

import fmha_utils as fmha  # noqa: E402
import tuning_fwd  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from . import tuning_fwd as gfx1201_tuning_fwd  # noqa: E402

# body -> the head dims (compiled tiles) the policy gives it.
HEAD_DIMS = {
    "narrow": (16, 32),
    "main": (48, 64, 80, 96, 128, 160, 192, 224, 256),
    "sharded": (384, 512),
}
BODY_OF = {hd: body for body, dims in HEAD_DIMS.items() for hd in dims}
ALL_HEAD_DIMS = tuple(BODY_OF)


@functools.cache
def _build(d, dtype, causal_type, bias, dropout, num_heads, overrides=(), head_dim_v=None, **runtime):
    """(launcher, body, tile) of the plan for real head dim `d` (and V/O width
    `head_dim_v`), with `overrides` pinned, for a call with these runtime
    values (`fmha.plan_runtime`)."""
    meta = FmhaInputMetadata(num_heads=num_heads,
                             block_dmodel=None,
                             head_dim=d,
                             head_dim_v=head_dim_v,
                             dtype_str=dtype,
                             causal_type=causal_type,
                             bias=bias,
                             dropout=dropout)
    meta, knobs = tuning_fwd.plan("gfx1201", meta, overrides=dict(overrides) or None, **runtime)
    return (tuning_fwd.builder("gfx1201", meta, knobs),
            gfx1201_tuning_fwd.body(meta, knobs),
            meta.block_dmodel)


def _run(tag, key, body, args, out, lse, owned_o=None, **kwargs):
    """One launch of `key`'s build on NaN-filled O and LSE: the plan must have
    picked `body`, and every owned element must be written."""
    runtime = fmha.plan_runtime(key[2],
                                args[-1],
                                kwargs.get("seqlen_k"),
                                kwargs.get("window"))
    fn, got_body, _ = _build(*key, **runtime)
    assert got_body == body, f"{tag}: the plan picks the {got_body} body, not {body}"
    out.fill_(float("nan"))
    if lse is not None:
        lse.fill_(float("nan"))
    q, k, v, *rest = args
    fn(q, k, v, out, *rest, lse=lse, **kwargs)
    torch.cuda.synchronize()
    assert_written(tag, O=out if owned_o is None else owned_o(out))
    if lse is not None:
        assert_written(tag, LSE=lse)


def _dense(body, d, dtype, causal_type, win, bias, dropout, padded, shape, overrides=(), heads=(4, 2)):
    """B2 H4 Hk2 (GQA; `heads`: (H, Hk)) on `shape`, real head dim `d`, against
    fp64, with knob `overrides` pinned. Returns O and LSE."""
    dt = dtype_of(dtype)
    b, (h, hk) = 2, heads
    sq, sk = shape
    torch.manual_seed(d * 7 + causal_type)
    q = operand(b, h, sq, d, dt=dt, nan_slack=padded)
    k = operand(b, hk, sk, d, dt=dt, nan_slack=padded)
    v = operand(b, hk, sk, d, dt=dt, nan_slack=padded)
    out = operand(b, h, sq, d, dt=dt, nan_slack=padded)
    lse = torch.empty(b * h, sq, device="cuda")
    scale = d ** -0.5
    kw = dict(seqlen_k=sk, scale=scale)
    bias_t = operand(b, h, sq, sk, dt=dt, nan_slack=True) if bias else None
    if bias:
        kw["bias"] = bias_t
    keep = None
    if dropout:
        kw.update(dropout_kwargs())
        keep = dense_keep(b, h, sq, sk)
    if win is not None:
        kw["window"] = win
    key = (d, dtype, causal_type, bias, dropout, h, overrides)
    tag = f"{body} {key} w={win} {shape} heads={heads}"
    _run(tag, key, body, (q, k, v, b, sq), out, lse, **kw)
    ref, ref_lse = fwd_reference(q,
                                 k.repeat_interleave(h // hk, 1),
                                 v.repeat_interleave(h // hk, 1),
                                 scale,
                                 bias=bias_t,
                                 keep=keep,
                                 mask=band(causal_type, win, 0, sq, sk))
    check_fwd(tag, out, lse.view(b, h, sq), ref, ref_lse)
    return out, lse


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
    d = head_dim - 5 if padded else head_dim     # NaN in the slack up to ceil8(d)
    _dense(BODY_OF[head_dim], d, dtype, causal_type, win, bias, dropout, padded, shape)


# Head dims off the ladder, by the tile they pad up to: odd, not a multiple of 8,
# a multiple of 8 or 16 short of the tile, the ladder's missing rungs (320, 448).
OFF_LADDER = {16: (1, 8, 12), 32: (20, 24, 30), 64: (50, 56), 256: (232, 248), 384: (260, 300, 320, 376),
              512: (392, 448, 500)}
# (causal type, bias, dropout)
OFF_LADDER_FEATURES = ((0, False, False), (2, False, False), (0, True, False), (1, False, True))


@pytest.mark.parametrize("feature", OFF_LADDER_FEATURES, ids=lambda f: f"c{f[0]}-b{int(f[1])}-d{int(f[2])}")
@pytest.mark.parametrize("d", [d for ds in OFF_LADDER.values() for d in ds])
def test_off_ladder(d, feature):
    """Real head dims padded up to a tile: the padded build (hdim is a run-time
    argument), NaN slack, several shapes of masking."""
    causal_type, bias, dropout = feature
    head_dim = next(hd for hd, ds in OFF_LADDER.items() if d in ds)
    runtime = fmha.plan_runtime(causal_type, 128)
    assert _build(d, "bf16", causal_type, bias, dropout, 4, **runtime)[2] == head_dim
    _dense(BODY_OF[head_dim], d, "bf16", causal_type, None, bias, dropout, True, SHAPES[causal_type == 2])


# The bias read in tile pairs (`bias_pair_read`) off the policy: on where it is
# off (each kind of build: hd 64 one row sub-tile, 80 two, 256 the widest), off
# where it is on (128). Sk 517: an even tail tile, whose pair lies past
# seqlen_k; 512: whole tiles, an even count; 37: the tail is the odd tile, its
# bias the carry read in tile 0.
@pytest.mark.parametrize("shape", ((333, 517), (200, 512), (150, 37)))
@pytest.mark.parametrize("arm", ((64, True), (80, True), (256, True), (128, False)))
def test_bias_pair_read(arm, shape):
    head_dim, on = arm
    _dense("main", head_dim, "bf16", 0, None, True, False, False, shape, overrides=(("bias_pair_read", on),))


# `bias_pitch_head_fastest`: at a bias pitch that is a multiple of 4 KiB (Sk
# 2048, the contract's minimum pitch) the renumbered grid (forced here) turns
# head-fastest at run time; at 2056 it stays renumbered. Either way only which
# block takes which tile moves: O and LSE match the knob off bit for bit, and
# fp64.
@pytest.mark.parametrize("sk", (2048, 2056))
@pytest.mark.parametrize("head_dim", (32, 64, 256, 384))
def test_bias_pitch_head_fastest(head_dim, sk):
    b, h, hk, sq = 1, 4, 2, 200
    torch.manual_seed(head_dim + sk)
    q = operand(b, h, sq, head_dim)
    k = operand(b, hk, sk, head_dim)
    v = operand(b, hk, sk, head_dim)
    bias = operand(b, h, sq, sk, nan_slack=True)
    outs = []
    for gate in (False, True):
        overrides = (("bias_pitch_head_fastest", gate), ("tile_fastest_kv_bytes", 0))
        key = (head_dim, "bf16", 0, True, False, h, overrides)
        out = torch.empty_like(q)
        lse = torch.empty(b * h, sq, device="cuda")
        _run(f"{key} sk={sk}",
             key,
             BODY_OF[head_dim],
             (q, k, v, b, sq),
             out,
             lse,
             seqlen_k=sk,
             scale=head_dim ** -0.5,
             bias=bias)
        outs.append((out, lse))
    (o0, l0), (o1, l1) = outs
    assert torch.equal(o0.view(torch.int16), o1.view(torch.int16)), "O moved with the grid order"
    assert torch.equal(l0.view(torch.int32), l1.view(torch.int32)), "LSE moved with the grid order"
    ref, ref_lse = fwd_reference(q,
                                 k.repeat_interleave(h // hk, 1),
                                 v.repeat_interleave(h // hk, 1),
                                 head_dim ** -0.5,
                                 bias=bias)
    check_fwd(f"hd{head_dim} sk={sk}", o1, l1.view(b, h, sq), ref, ref_lse)


# `skip_unit_rescale` on and off, each body (hd 80: two row sub-tiles, two
# ballots per tile): O and LSE bit for bit, and fp64. Key 0 is an attention
# sink (a shared direction in Q and K), so the row maxima settle in the first
# tile and later tiles take the skip; causal adds tiles no row of a wave sees.
@pytest.mark.parametrize("feature", ((0, False, False), (2, False, False), (0, True, False), (1, False, True)),
                         ids=lambda f: f"c{f[0]}-b{int(f[1])}-d{int(f[2])}")
@pytest.mark.parametrize("head_dim", (32, 64, 80, 256, 512))
def test_skip_unit_rescale(head_dim, feature):
    causal_type, bias, dropout = feature
    b, h, hk, sq, sk = 1, 4, 2, 300, 333
    torch.manual_seed(head_dim + causal_type)
    q = operand(b, h, sq, head_dim)
    k = operand(b, hk, sk, head_dim)
    v = operand(b, hk, sk, head_dim)
    u = torch.randn(head_dim, device="cuda")
    q += (0.5 * u).to(q.dtype)
    k[:, :, 0] += (2.0 * u).to(k.dtype)
    scale = head_dim ** -0.5
    kw = dict(seqlen_k=sk, scale=scale)
    bias_t = operand(b, h, sq, sk, nan_slack=True) if bias else None
    if bias:
        kw["bias"] = bias_t
    keep = None
    if dropout:
        kw.update(dropout_kwargs())
        keep = dense_keep(b, h, sq, sk)
    outs = []
    for on in (False, True):
        key = (head_dim, "bf16", causal_type, bias, dropout, h, (("skip_unit_rescale", on),))
        out = torch.empty_like(q)
        lse = torch.empty(b * h, sq, device="cuda")
        _run(f"{key}", key, BODY_OF[head_dim], (q, k, v, b, sq), out, lse, **kw)
        outs.append((out, lse))
    (o0, l0), (o1, l1) = outs
    assert torch.equal(o0.view(torch.int16), o1.view(torch.int16)), "O moved with skip_unit_rescale"
    assert torch.equal(l0.view(torch.int32), l1.view(torch.int32)), "LSE moved with skip_unit_rescale"
    ref, ref_lse = fwd_reference(q,
                                 k.repeat_interleave(h // hk, 1),
                                 v.repeat_interleave(h // hk, 1),
                                 scale,
                                 bias=bias_t,
                                 keep=keep,
                                 mask=band(causal_type, None, 0, sq, sk))
    check_fwd(f"hd{head_dim} {feature}", o1, l1.view(b, h, sq), ref, ref_lse)


def _check_varlen(tag, q, k, v, out, lse, cu_q, cu_k, scale, bias=None, mask_of=None, keep_of=None):
    """Each sequence of a compact batch (HT LSE) against its own fp64 reference;
    `bias` is BHSS, sequence z's slot at local rows and columns."""
    h, hk = q.shape[1], k.shape[1]
    for z in range(len(cu_q) - 1):
        qs, ks = slice(cu_q[z], cu_q[z + 1]), slice(cu_k[z], cu_k[z + 1])
        sq, sk = qs.stop - qs.start, ks.stop - ks.start
        ref, ref_lse = fwd_reference(q[0, :, qs],
                                     k[0, :, ks].repeat_interleave(h // hk, 0),
                                     v[0, :, ks].repeat_interleave(h // hk, 0),
                                     scale,
                                     bias=None if bias is None else bias[z, :, :sq, :sk],
                                     keep=None if keep_of is None else keep_of(z, sq, sk),
                                     mask=None if mask_of is None else mask_of(sq, sk))
        check_fwd(f"{tag} seq{z}", out[0, :, qs], lse[:, qs], ref, ref_lse)


@pytest.mark.parametrize("renumber", (False, True))
@pytest.mark.parametrize("feature", ("plain", "bias", "dropout"))
@pytest.mark.parametrize("causal_type", (0, 2))
@pytest.mark.parametrize("head_dim", ALL_HEAD_DIMS)
def test_varlen(head_dim, causal_type, feature, renumber):
    """A compact batch (H4 Hk2): the bias is BHSS, (sequences, H, max_sq, max_sk)
    with rows and columns local to each sequence; the dropout stream's planes are
    (sequence, head), its rows and columns local, pitched by the max lengths.
    `renumber`: the grid renumbered tile-fastest (`tile_fastest_kv_bytes` 0)."""
    if feature == "bias" and causal_type:
        pytest.skip("bias and causal are mutually exclusive")
    overrides = (("tile_fastest_kv_bytes", 0),) if renumber else ()
    _varlen(head_dim, causal_type, feature, overrides)


def _varlen(head_dim, causal_type, feature, overrides, heads=(4, 2)):
    """`test_varlen`'s compact batch (`heads`: (H, Hk)) with knob `overrides`,
    against fp64. Returns O and LSE."""
    bias, dropout = feature == "bias", feature == "dropout"
    h, hk = heads
    cu_q, cu_k, varlen = varlen_batch(SEQS)
    tq, tk = cu_q[-1], cu_k[-1]
    mq, mk = max(a for a, _ in SEQS), max(c for _, c in SEQS)
    torch.manual_seed(head_dim)
    q = torch.randn(1, h, tq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hk, tk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    lse = torch.empty(h, tq, device="cuda")
    bias_t = operand(len(SEQS), h, mq, mk, dt=torch.bfloat16, nan_slack=True) if bias else None
    kw = dict(seqlen_k=mk, num_seqlens=len(SEQS), varlen=varlen, scale=head_dim ** -0.5)
    keep_of = None
    if bias:
        kw["bias"] = bias_t
    if dropout:
        kw.update(dropout_kwargs())
        keep_all = dropout_keep(len(SEQS) * h, mq, mk).view(len(SEQS), h, mq, mk)

        def keep_of(z, sq, sk):
            return keep_all[z, :, :sq, :sk]
    key = (head_dim, "bf16", causal_type, bias, dropout, h, overrides)
    tag = f"{key} varlen heads={heads}"
    _run(tag, key, BODY_OF[head_dim], (q, k, v, 1, mq), out, lse, **kw)
    _check_varlen(tag,
                  q,
                  k,
                  v,
                  out,
                  lse,
                  cu_q,
                  cu_k,
                  head_dim ** -0.5,
                  bias=bias_t,
                  mask_of=(lambda sq, sk: band(2, None, 0, sq, sk)) if causal_type else None,
                  keep_of=keep_of)
    return out, lse


# GQA head packing (`q_heads_per_block`): (head dim, q heads per block, BLOCK_M,
# GQA ratio). Each packed build is bitwise the unpacked build at BLOCK_M /
# q_heads (the same rows, KV regions and order per row), and right against
# fp64. Every main-body build kind: one and two row sub-tiles (80), 4, 8 and 16
# waves, 16 rows per head; a ratio twice the packing puts two blocks on one KV
# head.
PACKING = (
    (48, 2, 128, 2),
    (64, 4, 128, 4),
    (80, 2, 128, 4),
    (96, 8, 128, 8),
    (128, 8, 128, 8),
    (160, 2, 64, 2),
    (192, 4, 128, 8),
    (224, 8, 256, 8),
    (256, 8, 256, 8),
    (256, 2, 64, 2),
)
# (causal type, window, bias, dropout, padded, shape or "varlen")
PACK_FEATURES = (
    (0, None, False, False, False, (333, 517)),
    (1, None, False, False, False, (333, 517)),
    (2, None, False, False, False, (517, 333)),
    (3, (100, 37), False, False, False, (333, 517)),
    (3, (-1, 3), False, False, False, (517, 333)),
    (0, None, True, False, False, (333, 517)),
    (2, None, False, True, False, (333, 517)),
    (0, None, True, True, True, (40, 517)),
    (2, None, False, False, True, (16, 700)),
    (0, None, False, False, False, "varlen"),
    (2, None, False, True, False, "varlen"),
    (0, None, True, False, False, "varlen"),
)


def pack_feature_id(f):
    ct, win, bias, dropout, padded, shape = f
    shape = shape if isinstance(shape, str) else "x".join(map(str, shape))
    w = f"w{win[0]}.{win[1]}" if win else ""
    return f"c{ct}{w}-b{int(bias)}-d{int(dropout)}-p{int(padded)}-{shape}"


@pytest.mark.parametrize("feature", PACK_FEATURES, ids=pack_feature_id)
@pytest.mark.parametrize("arm", PACKING, ids=lambda a: f"{a[0]}-g{a[1]}-bm{a[2]}-r{a[3]}")
def test_head_packing(arm, feature):
    head_dim, q_heads, block_m, ratio = arm
    causal_type, win, bias, dropout, padded, shape = feature
    heads = (16, 16 // ratio)
    packed = (("block_m", block_m), ("q_heads_per_block", q_heads))
    unpacked = (("block_m", block_m // q_heads),)
    if shape == "varlen":
        feat = "bias" if bias else "dropout" if dropout else "plain"
        got = [_varlen(head_dim, causal_type, feat, o, heads=heads) for o in (packed, unpacked)]
    else:
        d = head_dim - 5 if padded else head_dim
        got = [_dense("main", d, "bf16", causal_type, win, bias, dropout, padded, shape, overrides=o, heads=heads)
               for o in (packed, unpacked)]
    (o1, l1), (o0, l0) = got
    assert torch.equal(o1.view(torch.int16), o0.view(torch.int16)), "packed O differs from the unpacked build"
    assert torch.equal(l1.view(torch.int32), l0.view(torch.int32)), "packed LSE differs from the unpacked build"


def test_head_packing_refuses_ratio():
    """A packed build refuses a call whose GQA ratio is not a multiple of its heads."""
    with pytest.raises(ValueError, match="GQA ratio"):
        _dense("main",
               128,
               "bf16",
               0,
               None,
               False,
               False,
               False,
               (64, 64),
               overrides=(("q_heads_per_block", 4),),
               heads=(4, 2))


@pytest.mark.parametrize("shape", PD_SHAPES)
@pytest.mark.parametrize("window", PD_WINDOWS)
@pytest.mark.parametrize("p", (0, 1))
@pytest.mark.parametrize("head_dim", ALL_HEAD_DIMS)
def test_principal_diagonal(head_dim, p, window, shape):
    """Numeric windows under both principal diagonals against fp64; rows that see
    no key get O = 0 and LSE = +inf."""
    h = 2
    key = (head_dim, "bf16", 3, False, False, h)
    scale = head_dim ** -0.5
    tag = f"{key} w={window} p={p} {shape}"
    if shape == "varlen":
        cu_q, cu_k, varlen = varlen_batch(PD_SEQS, p)
        torch.manual_seed(head_dim + cu_q[-1])
        q = torch.randn(1, h, cu_q[-1], head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, h, cu_k[-1], head_dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        out = torch.empty_like(q)
        lse = torch.empty(h, cu_q[-1], device="cuda")
        _run(tag,
             key,
             BODY_OF[head_dim],
             (q, k, v, 1, max(a for a, _ in PD_SEQS)),
             out,
             lse,
             seqlen_k=max(c for _, c in PD_SEQS),
             num_seqlens=len(PD_SEQS),
             varlen=varlen,
             window=window,
             scale=scale)
        _check_varlen(tag, q, k, v, out, lse, cu_q, cu_k, scale, mask_of=lambda sq, sk: keep_mask(window, p, sq, sk))
        return
    sq, sk = shape
    b = 2
    torch.manual_seed(head_dim + sq)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, sk, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    lse = torch.empty(b * h, sq, device="cuda")
    _run(tag,
         key,
         BODY_OF[head_dim],
         (q, k, v, b, sq),
         out,
         lse,
         seqlen_k=sk,
         window=window,
         varlen=dense_varlen(p),
         scale=scale)
    ref, ref_lse = fwd_reference(q, k, v, scale, mask=keep_mask(window, p, sq, sk))
    check_fwd(tag, out, lse.view(b, h, sq), ref, ref_lse)


def _plain(head_dim,
           causal_type,
           shape,
           overrides=(),
           dropout=False,
           h=4,
           hk=2,
           kv_slack=0,
           head_dim_v=None,
           d_offset=0,
           with_lse=True):
    """B2 bf16 on `shape` with knob `overrides`, against fp64. `kv_slack` rows of
    K/V memory past seqlen_k; `head_dim_v` a V/O window at `d_offset` of the head
    (O outside it is not the kernel's, and stays NaN)."""
    b = 2
    sq, sk = shape
    torch.manual_seed(head_dim + sq + causal_type)
    q = torch.randn(b, h, sq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, hk, sk + kv_slack, head_dim, device="cuda", dtype=torch.bfloat16)[:, :, :sk]
    v = torch.randn(b, hk, sk + kv_slack, head_dim, device="cuda", dtype=torch.bfloat16)[:, :, :sk]
    out = torch.empty_like(q)
    lse = torch.empty(b * h, sq, device="cuda") if with_lse else None
    scale = head_dim ** -0.5
    kw = dict(seqlen_k=sk, scale=scale)
    keep = None
    if dropout:
        kw.update(dropout_kwargs())
        keep = dense_keep(b, h, sq, sk)
    width = head_dim if head_dim_v is None else head_dim_v
    window = slice(d_offset, d_offset + width)
    key = (head_dim, "bf16", causal_type, False, dropout, h, tuple(sorted(overrides)), head_dim_v)
    tag = f"{key} {shape}"
    _run(tag,
         key,
         BODY_OF[head_dim],
         (q, k, v, b, sq),
         out,
         lse,
         owned_o=lambda t: t[..., window],
         **kw)
    ref, ref_lse = fwd_reference(q,
                                 k.repeat_interleave(h // hk, 1),
                                 v[..., window].repeat_interleave(h // hk, 1),
                                 scale,
                                 keep=keep,
                                 mask=band(causal_type, None, 0, sq, sk))
    check_fwd(tag, out[..., window], None if lse is None else lse.view(b, h, sq), ref, ref_lse)
    if head_dim_v is not None:
        outside = torch.ones(head_dim, dtype=torch.bool, device="cuda")
        outside[window] = False
        assert bool(torch.isnan(out[..., outside]).all()), f"{tag}: O written outside the V/O window"


@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", (16, 32, 64, 128, 256, 384, 512))
def test_lse_null(head_dim, causal_type):
    """No LSE pointer: O alone."""
    _plain(head_dim, causal_type, (200, 300), h=2, hk=2, with_lse=False)


# Knob arms: (head dim, causal type, overrides, shape). Each value of each knob the
# policy does not pick, on the body it reaches; `fp_mode` "noninf",
# `lpt_tile_order` True and the policy's own values run everywhere else.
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
    # main
    (128, 0, {"fp_mode": "fast"}, (333, 517)),
    (128, 1, {"fp_mode": "fast"}, (333, 517)),
    (96, 0, {"fp_mode": "safe"}, (333, 517)),
    (96, 2, {"fp_mode": "safe"}, (517, 333)),
    (128, 1, {"lpt_tile_order": False}, (333, 517)),
    (64, 2, {"lpt_tile_order": False}, (517, 333)),
    (224, 0, {"kv_addr_hoist": True}, (333, 517)),
    (256, 1, {"kv_addr_hoist": True}, (333, 517)),
    (128, 0, {"kv_addr_hoist": False}, (333, 517)),
    (160, 0, {"kv_addr_hoist": False}, (333, 517)),
    (160, 1, {"kv_addr_hoist": True}, (333, 517)),
    (80, 0, {"row_subtiles": 1}, (333, 517)),
    (80, 2, {"row_subtiles": 1}, (517, 333)),
    (48, 0, {"row_subtiles": 2}, (333, 517)),
    (64, 1, {"row_subtiles": 2}, (333, 517)),
    (64, 0, {"block_n": 64}, (333, 517)),
    (128, 0, {"block_n": 64}, (333, 517)),
    (128, 0, {"sched_strategy": ""}, (333, 517)),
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
    # BLOCK_M off the policy (hd 512 at 12 and 16 waves: the S reduction's
    # scratch aliases K)
    (512, 0, {"block_m": 64}, (333, 517)),
    (512, 2, {"block_m": 48}, (517, 333)),
    (384, 1, {"block_m": 96}, (333, 517)),
    # the grid order: renumbered always (0), by the run-time test (1: true,
    # 1 << 40: false) and never (-1), on each body; the policy's own value
    # never renumbers shapes this small
    (16, 0, {"tile_fastest_kv_bytes": 0}, (333, 517)),
    (32, 1, {"tile_fastest_kv_bytes": 1}, (333, 517)),
    (64, 2, {"tile_fastest_kv_bytes": 0}, (517, 333)),
    (128, 0, {"tile_fastest_kv_bytes": 1}, (333, 517)),
    (128, 1, {"tile_fastest_kv_bytes": -1}, (333, 517)),
    (256, 1, {"tile_fastest_kv_bytes": 0}, (333, 517)),
    (192, 0, {"tile_fastest_kv_bytes": 1 << 40}, (333, 517)),
    (384, 2, {"tile_fastest_kv_bytes": 0}, (517, 333)),
    (512, 0, {"tile_fastest_kv_bytes": 1}, (333, 517)),
    (512, 1, {"tile_fastest_kv_bytes": 0}, (333, 517)),
    (192, 1, {"block_m": 64}, (333, 517)),
)


def _arm_id(a):
    return f"{a[0]}-c{a[1]}-{'-'.join(f'{k}={v}' for k, v in a[2].items())}"


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("arm", KNOB_ARMS, ids=_arm_id)
def test_knobs(arm, dropout):
    head_dim, causal_type, overrides, shape = arm
    _plain(head_dim, causal_type, shape, tuple(overrides.items()), dropout=dropout)


@pytest.mark.parametrize("strides_constexpr", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("head_dim", (16, 32, 64, 128, 192, 384, 512))
def test_strides_constexpr(head_dim, causal_type, strides_constexpr):
    """Folded and run-time strides: dense compact BHSD, seqlen_q == seqlen_k, no GQA."""
    _plain(head_dim, causal_type, (300, 300), (("strides_constexpr", strides_constexpr),), h=3, hk=3)


# (head dim, V/O window width, its offsets): one per body.
D_OFFSET_WINDOWS = ((32, 16, (0, 16)), (128, 64, (0, 64)), (384, 128, (0, 256)), (512, 256, (0, 256)))


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("causal_type", (0, 1))
@pytest.mark.parametrize("window", [(hd, w, off) for hd, w, offs in D_OFFSET_WINDOWS for off in offs],
                         ids=lambda x: f"{x[0]}-v{x[1]}-off{x[2]}")
def test_d_offset(window, causal_type, dropout):
    """A V/O window of `width` columns at `d_offset` of a wider head: O there is
    P.V[:, window]; O outside the window is not the kernel's (it stays NaN)."""
    head_dim, width, d_offset = window
    _plain(head_dim,
           causal_type,
           (200, 300),
           (("d_offset", d_offset),),
           dropout=dropout,
           h=2,
           hk=2,
           head_dim_v=width,
           d_offset=d_offset)


# `unsafe_no_kv_clamp`: (head dim, causal type, shape). The arm needs seqlen_k a
# multiple of BLOCK_N, and nothing past it: `../tests/test_kv_bounds.py` puts K and
# V before a guard page.
NO_CLAMP = (
    (32, 0, (200, 256)),
    (16, 1, (256, 256)),
    (128, 0, (200, 256)),
    (80, 1, (256, 256)),
    (512, 0, (200, 256)),
    (384, 1, (256, 256)),
)


@pytest.mark.parametrize("dropout", (False, True))
@pytest.mark.parametrize("unsafe_no_kv_clamp", (False, True))
@pytest.mark.parametrize("arm", NO_CLAMP, ids=lambda a: f"{a[0]}-c{a[1]}-{a[2][0]}x{a[2][1]}")
def test_no_kv_clamp(arm, unsafe_no_kv_clamp, dropout):
    head_dim, causal_type, shape = arm
    _plain(head_dim,
           causal_type,
           shape,
           (("unsafe_no_kv_clamp", unsafe_no_kv_clamp),),
           dropout=dropout)

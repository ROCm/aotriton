#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A bias under varlen follows the BHSS contract, JIT: forward, dQ (and dB),
dK/dV.

The contract (`include/aotriton/flash.h`, at `attn_fwd_params::B`):

- the bias, and its gradient dB, are `(Z, Hq, Max_seqlen_q, Max_seqlen_k)`,
  where Z is the batch, or the number of sequences under varlen
  (TransformerEngine/cuDNN's `bhss`);
- sequence z reads `B[z, h, i, j]` with `i` and `j` local to the sequence: no
  Q or K token offset;
- a bias shared by sequences or heads (1HSS, B1SS, 11SS) is a zero batch or
  head stride (`expand()`), never a size-1 axis, and the kernels honour any
  stride on axes 0 and 1, 0 included;
- dB refuses a zero stride shared by more than one sequence or head: the
  sequences sharing it would race on the same rows, where the answer is a sum.

Each sequence is checked against an fp64 reference over its own tokens and
`B[z, :, :sq_z, :sk_z]`. Every slot of the bias differs, so a kernel reading
the wrong slot, or the packed rows and columns, fails; outputs start as NaN, so
a dB slot that is never written fails too. Layouts: packed (compact) batches,
among them `Sq=[16, 32], Sk=[32, 48]`; a padded BHSD batch of short
sequences; a dense call; and the packed batch with a bias broadcast over
sequences, or over heads, by a zero stride. GQA (H4 Hk2) throughout, so the
bias is indexed by the query head.

The bias tensors are followed by slack, so a kernel that addresses past the
slot reads the slack rather than faulting the process; its result is still
wrong.

Builds for the first GPU's arch through the dispatchers; skips on an arch
without a row, or without `AOTRITON_FLYDSL_KERNEL_ROOT`.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest modules/flash/flyc/tests/test_varlen_bias.py
"""

import functools
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

import jit_arch
import tuning_dkdv
import tuning_dq
import tuning_fwd
from fmha_meta import CAUSAL_NONE, FmhaInputMetadata

torch = pytest.importorskip("torch")
ARCH = jit_arch.require(tuning_fwd)
for _dispatcher in (tuning_dq, tuning_dkdv):
    if ARCH not in _dispatcher.arches():
        pytest.skip(f"{_dispatcher.__name__} has no {ARCH} row", allow_module_level=True)

import fmha_utils as abi  # noqa: E402

PASSES = {"fwd": tuning_fwd, "dq": tuning_dq, "dkdv": tuning_dkdv}
# The dQ kernel's dB argument; the name differs by arch.
DB_ARG = {"gfx950": "db"}.get(ARCH, "dbias")

# `(head_dim, dtype)`. Between them every gfx1201 body: forward narrow (32),
# main (64-256) and sharded (512); dQ unsharded and sharded (512); dK/dV
# narrow (<= 160), split (256) and wide (512). 120 does not fill its tile.
BUILDS = {
    "d32_bf16": (32, "bf16"),
    "d64_bf16": (64, "bf16"),
    "d120_f16": (120, "f16"),
    "d128_bf16": (128, "bf16"),
    "d256_bf16": (256, "bf16"),
    "d512_bf16": (512, "bf16"),
}
DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16}
# Max abs error over the reference's max magnitude, floored at 1.
TOL = {"bf16": 2e-2, "f16": 5e-3}
LSE_ATOL = 1e-2
NUM_HEADS = 4
NUM_KV_HEADS = 2

# `(seqlen_q, seqlen_k)` per sequence.
SEQS = {
    # The contract's worked example.
    "example": ((16, 32), (32, 48)),
    # gfx1201's varlen mix: decode, Sq < Sk, square, Sq > Sk, ragged tails.
    "mixed": ((1, 300), (64, 320), (130, 130), (300, 37), (37, 200)),
}
DENSE_BATCH = 2
DENSE_SHAPE = (100, 77)


@dataclass(frozen=True)
class Case:
    """`layout`: 'compact' (1HTD), 'padded' (BHSD, short sequences) or 'dense'.
    `broadcast`: None, or the bias axis (0 sequences, 1 heads) given a zero
    stride."""

    layout: str
    seqs: tuple
    broadcast: int | None = None


CASES = {
    "example": Case("compact", SEQS["example"]),
    "mixed": Case("compact", SEQS["mixed"]),
    "padded": Case("padded", SEQS["mixed"]),
    "dense": Case("dense", (DENSE_SHAPE,) * DENSE_BATCH),
    "bcast_seqs": Case("compact", SEQS["mixed"], broadcast=0),
    "bcast_heads": Case("compact", SEQS["mixed"], broadcast=1),
}


# Known failures, per arch: `predicate(test, case_name, pass_name) -> reason or
# None`, `test` one of 'bias', 'refusal'. Strict, so a fix shows up as an XPASS.
def _gfx1201(test, case, pass_name):
    if test == "refusal":
        return "gfx1201 flyc has no BHSS shape or dB stride check yet"
    if CASES[case].layout != "dense":
        return ("gfx1201 flyc refuses a bias under varlen (host._refuse_varlen_bias), pending the "
                "BHSS contract of https://github.com/ROCm/aotriton/pull/282")
    return None


def _gfx942(test, case, pass_name):
    if test == "refusal":
        return "gfx942 flyc has no BHSS shape or dB stride check"
    if CASES[case].layout == "compact":
        return ("gfx942 flyc reads a packed batch's bias at its packed block, B[0, h, q_row_off + i, "
                "k_row_off + j] (the decoded batch and both token offsets), not at slot z with local rows "
                "and columns; padded and dense calls are unaffected")
    return None


KNOWN = {"gfx942": _gfx942, "gfx1201": _gfx1201}


def _expect(request, test, case, pass_name):
    known = KNOWN.get(ARCH)
    reason = known(test, case, pass_name) if known is not None else None
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))


@functools.cache
def _build(pass_name, build, runtime=()):
    """`runtime`: the call's `(name, value)` runtime values, for the forward's
    per-call rules (a tuple, so the build cache can key on it)."""
    head_dim, dtype_str = BUILDS[build]
    meta = FmhaInputMetadata(num_heads=NUM_HEADS,
                             num_kv_heads=NUM_KV_HEADS,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             causal_type=CAUSAL_NONE,
                             bias=True,
                             dropout=False)
    return jit_arch.build(PASSES[pass_name], ARCH, meta, **dict(runtime))[0]


def _with_slack(shape, dtype, gen):
    """Random `shape`, contiguous, followed by as many elements of slack."""
    numel = math.prod(shape)
    buf = torch.randn(2 * numel, device="cuda", dtype=dtype, generator=gen)
    return buf[:numel].view(shape)


def _zeros_in(shape, room, dtype):
    """Zeros of `shape`, contiguous, at the front of a zeroed buffer of `room`
    elements: a dB an arch fails to refuse is written in bounds, not past them."""
    return torch.zeros(max(room, math.prod(shape)), device="cuda", dtype=dtype)[:math.prod(shape)].view(shape)


@dataclass
class Problem:
    """One call's tensors and how to split them into sequences."""

    case: Case
    q: object
    k: object
    v: object
    do: object
    bias: object  # (Z, Hq, max_sq, max_sk), possibly expanded
    cu_q: list
    cu_k: list

    @property
    def num_seqs(self):
        return len(self.case.seqs)

    @property
    def max_q(self):
        return max(a for a, _ in self.case.seqs)

    @property
    def max_k(self):
        return max(b for _, b in self.case.seqs)

    def seq(self, t, z, k_side=False):
        """Sequence `z`'s live rows of a `(Z|1, H, S|T, ...)` tensor, as `(H, S, ...)`."""
        sq, sk = self.case.seqs[z]
        if self.case.layout == "compact":
            cu = self.cu_k if k_side else self.cu_q
            return t[0, :, cu[z]:cu[z + 1]]
        return t[z, :, :(sk if k_side else sq)]

    def rows(self, t, z):
        """Sequence `z` of an HT row tensor (LSE, Delta), as `(H, S)`."""
        sq, _ = self.case.seqs[z]
        if self.case.layout == "compact":
            return t[:, self.cu_q[z]:self.cu_q[z + 1]]
        return t.view(self.num_seqs, NUM_HEADS, -1)[z, :, :sq]

    def row_tensor(self, fill):
        if self.case.layout == "compact":
            shape = (NUM_HEADS, self.cu_q[-1])
        else:
            shape = (self.num_seqs * NUM_HEADS, self.q.shape[2])
        return torch.full(shape, fill, device="cuda", dtype=torch.float32)

    def call_args(self):
        """`(batch, seqlen_q, kwargs)` shared by the three launchers."""
        if self.case.layout == "dense":
            return self.q.shape[0], self.q.shape[2], dict(seqlen_k=self.k.shape[2])
        cu_q = torch.tensor(self.cu_q, device="cuda", dtype=torch.int32)
        cu_k = torch.tensor(self.cu_k, device="cuda", dtype=torch.int32)
        if self.case.layout == "compact":
            varlen = abi.varlen_compact(cu_q, cu_k, self.max_q, self.max_k, lse_tokens=self.cu_q[-1])
            return 1, self.max_q, dict(seqlen_k=self.max_k, varlen=varlen, num_seqlens=self.num_seqs)
        varlen = abi.varlen_padded(cu_q, cu_k, self.max_q, self.max_k)
        return self.num_seqs, self.max_q, dict(seqlen_k=self.max_k, varlen=varlen)


def _cumulative(lens):
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    return cu


def _problem(case_name, dtype_str, head_dim):
    case = CASES[case_name]
    dtype = DTYPES[dtype_str]
    gen = torch.Generator(device="cuda").manual_seed(head_dim * 31 + len(case_name))
    lens_q = [a for a, _ in case.seqs]
    lens_k = [b for _, b in case.seqs]
    n, mq, mk = len(case.seqs), max(lens_q), max(lens_k)
    cu_q, cu_k = _cumulative(lens_q), _cumulative(lens_k)
    if case.layout == "compact":
        shape_q, shape_k = (1, NUM_HEADS, cu_q[-1], head_dim), (1, NUM_KV_HEADS, cu_k[-1], head_dim)
    else:
        shape_q, shape_k = (n, NUM_HEADS, mq, head_dim), (n, NUM_KV_HEADS, mk, head_dim)
    q, k, v, do = (torch.randn(s, device="cuda", dtype=dtype, generator=gen)
                   for s in (shape_q, shape_k, shape_k, shape_q))
    full = (n, NUM_HEADS, mq, mk)
    if case.broadcast is None:
        bias = _with_slack(full, dtype, gen)
    else:
        leaf = list(full)
        leaf[case.broadcast] = 1
        bias = _with_slack(tuple(leaf), dtype, gen).expand(full)
    return Problem(case, q, k, v, do, bias, cu_q, cu_k)


@dataclass
class Reference:
    """fp64 forward and backward of one sequence, `(H, ...)` throughout."""

    o: object
    lse: object
    delta: object
    dq: object
    dk: object
    dv: object
    ds: object


def _reference(pb, z, sm_scale):
    sq, sk = pb.case.seqs[z]
    group = NUM_HEADS // NUM_KV_HEADS
    q, do = pb.seq(pb.q, z).double(), pb.seq(pb.do, z).double()
    k = pb.seq(pb.k, z, k_side=True).double().repeat_interleave(group, dim=0)
    v = pb.seq(pb.v, z, k_side=True).double().repeat_interleave(group, dim=0)
    s = torch.einsum("hqd,hkd->hqk", q, k) * sm_scale + pb.bias[z, :, :sq, :sk].double()
    lse = torch.logsumexp(s, dim=-1)
    p = torch.exp(s - lse[..., None])
    o = torch.einsum("hqk,hkd->hqd", p, v)
    dp = torch.einsum("hqd,hkd->hqk", do, v)
    delta = (do * o).sum(-1)
    ds = p * (dp - delta[..., None])
    dq = torch.einsum("hqk,hkd->hqd", ds, k) * sm_scale
    dk = torch.einsum("hqk,hqd->hkd", ds, q) * sm_scale
    dv = torch.einsum("hqk,hqd->hkd", p, do)

    def per_kv_head(t):
        return t.view(NUM_KV_HEADS, group, *t.shape[1:]).sum(1)

    return Reference(o, lse, delta, dq, per_kv_head(dk), per_kv_head(dv), ds)


def _close(got, want, dtype_str, what, floor=1.0):
    """Max abs error within TOL of the reference's max magnitude, floored at
    `floor`. dB passes 0: dS is small, and a floor of 1 would hide a wrong bias."""
    assert not bool(torch.isnan(got).any()), f"{what}: {int(torch.isnan(got).sum())} NaN"
    scale = max(floor, want.abs().max().item())
    err = (got.double() - want).abs().max().item()
    assert err <= TOL[dtype_str] * scale, f"{what}: max abs error {err:.3e} against scale {scale:.3e}"


def _forward_fn(build, pb):
    _, max_seqlen_q, kw = pb.call_args()
    return _build("fwd", build, runtime=(("max_seqlen_q", max_seqlen_q), ("max_seqlen_k", kw["seqlen_k"])))


def _run_fwd(fn, pb, sm_scale, bias):
    batch, seqlen_q, kw = pb.call_args()
    out = torch.full_like(pb.q, float("nan"))
    lse = pb.row_tensor(float("nan"))
    fn(pb.q,
       pb.k,
       pb.v,
       out,
       batch,
       seqlen_q,
       scale=sm_scale,
       lse=lse,
       bias=bias,
       **kw)
    torch.cuda.synchronize()
    return out, lse


def _row_inputs(pb, refs):
    lse = pb.row_tensor(0.0)
    delta = pb.row_tensor(0.0)
    for z, ref in enumerate(refs):
        pb.rows(lse, z).copy_(ref.lse)
        pb.rows(delta, z).copy_(ref.delta)
    return lse, delta


def _run_dq(fn, pb, sm_scale, bias, dbias, lse, delta):
    batch, seqlen_q, kw = pb.call_args()
    dq = torch.full_like(pb.q, float("nan"))
    fn(pb.q,
       pb.k,
       pb.v,
       pb.do,
       dq,
       lse,
       delta,
       batch,
       seqlen_q,
       scale=sm_scale,
       bias=bias,
       **{DB_ARG: dbias},
       **kw)
    torch.cuda.synchronize()
    return dq


def _run_dkdv(fn, pb, sm_scale, bias, lse, delta):
    batch, seqlen_q, kw = pb.call_args()
    dk = torch.full_like(pb.k, float("nan"))
    dv = torch.full_like(pb.v, float("nan"))
    fn(pb.q,
       pb.k,
       pb.v,
       pb.do,
       dk,
       dv,
       lse,
       delta,
       batch,
       seqlen_q,
       scale=sm_scale,
       bias=bias,
       **kw)
    torch.cuda.synchronize()
    return dk, dv


def _dbias_like(pb):
    """A per-sequence dB, NaN-filled: (Z, Hq, max_sq, max_sk), no zero stride."""
    return torch.full((pb.num_seqs, NUM_HEADS, pb.max_q, pb.max_k), float("nan"), device="cuda", dtype=pb.q.dtype)


@pytest.mark.parametrize("pass_name", list(PASSES))
@pytest.mark.parametrize("build", list(BUILDS))
@pytest.mark.parametrize("case", list(CASES))
def test_bias(request, pass_name, build, case):
    _expect(request, "bias", case, pass_name)
    head_dim, dtype_str = BUILDS[build]
    sm_scale = 1.0 / math.sqrt(head_dim)
    pb = _problem(case, dtype_str, head_dim)
    refs = [_reference(pb, z, sm_scale) for z in range(pb.num_seqs)]
    label = f"{pass_name} {build} {case}"

    if pass_name == "fwd":
        out, lse = _run_fwd(_forward_fn(build, pb), pb, sm_scale, pb.bias)
        for z, ref in enumerate(refs):
            _close(pb.seq(out, z), ref.o, dtype_str, f"{label} seq {z} O")
            err = (pb.rows(lse, z).double() - ref.lse).abs().max().item()
            assert err <= LSE_ATOL, f"{label} seq {z}: LSE off by {err:.3e}"
        return

    lse, delta = _row_inputs(pb, refs)
    fn = _build(pass_name, build)
    if pass_name == "dq":
        dbias = _dbias_like(pb)
        dq = _run_dq(fn, pb, sm_scale, pb.bias, dbias, lse, delta)
        for z, ref in enumerate(refs):
            sq, sk = pb.case.seqs[z]
            _close(pb.seq(dq, z), ref.dq, dtype_str, f"{label} seq {z} dQ")
            _close(dbias[z, :, :sq, :sk], ref.ds, dtype_str, f"{label} seq {z} dB", floor=0.0)
        return

    dk, dv = _run_dkdv(fn, pb, sm_scale, pb.bias, lse, delta)
    for z, ref in enumerate(refs):
        _close(pb.seq(dk, z, k_side=True), ref.dk, dtype_str, f"{label} seq {z} dK")
        _close(pb.seq(dv, z, k_side=True), ref.dv, dtype_str, f"{label} seq {z} dV")


@pytest.mark.parametrize("axis", (0, 1))
@pytest.mark.parametrize("layout", ("compact", "dense"))
def test_db_shared_zero_stride_refused(request, layout, axis):
    """A dB with a zero stride over more than one sequence (axis 0) or head
    (axis 1) is refused: its sharers would race, where the answer is a sum."""
    case = "mixed" if layout == "compact" else "dense"
    _expect(request, "refusal", case, "dq")
    build = "d64_bf16"
    head_dim, dtype_str = BUILDS[build]
    pb = _problem(case, dtype_str, head_dim)
    lse, delta = pb.row_tensor(0.0), pb.row_tensor(0.0)
    full = (pb.num_seqs, NUM_HEADS, pb.max_q, pb.max_k)
    leaf = list(full)
    leaf[axis] = 1
    dbias = _zeros_in(leaf, 2 * math.prod(full), pb.q.dtype).expand(full)
    with pytest.raises(ValueError, match=f"stride 0 on axis {axis}"):
        _run_dq(_build("dq", build), pb, 1.0 / math.sqrt(head_dim), pb.bias, dbias, lse, delta)


@pytest.mark.parametrize("pass_name", list(PASSES))
@pytest.mark.parametrize("shape", ("size1", "packed"))
def test_bias_shape_refused(request, shape, pass_name):
    """A packed batch's bias is (num_seqs, Hq, max_sq, max_sk): a size-1
    sequence axis (broadcast is a zero stride) and the old packed
    (1, Hq, T_q, T_k) are refused."""
    _expect(request, "refusal", "mixed", pass_name)
    build = "d64_bf16"
    head_dim, dtype_str = BUILDS[build]
    sm_scale = 1.0 / math.sqrt(head_dim)
    pb = _problem("mixed", dtype_str, head_dim)
    if shape == "size1":
        bad = pb.bias[:1]
    else:
        bad = torch.zeros((1, NUM_HEADS, pb.cu_q[-1], pb.cu_k[-1]), device="cuda", dtype=pb.q.dtype)
    lse, delta = pb.row_tensor(0.0), pb.row_tensor(0.0)
    with pytest.raises(ValueError, match="num_seqs"):
        if pass_name == "fwd":
            _run_fwd(_forward_fn(build, pb), pb, sm_scale, bad)
        elif pass_name == "dq":
            room = 2 * pb.num_seqs * NUM_HEADS * pb.max_q * pb.max_k
            _run_dq(_build("dq", build), pb, sm_scale, bad, _zeros_in(bad.shape, room, bad.dtype), lse, delta)
        else:
            _run_dkdv(_build("dkdv", build), pb, sm_scale, bad, lse, delta)


if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-v"]))

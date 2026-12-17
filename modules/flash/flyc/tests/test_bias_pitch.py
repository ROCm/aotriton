#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1201's bias and dB memory layout: any row pitch from seqlen_k up, JIT.

A bias (and dB) has the logical shape `(B, Hq, Sq, Sk)` (`fmha.check_score_tensor`)
with a contiguous last axis; batch and head strides are free (0 included). Its
row pitch need not cover `ceil8(Sk)`, unlike Q/K/V's head-dim pitch
(`fmha.strides_of`): no gfx1201 kernel touches a bias or dB column at or past
seqlen_k.

- The forward (all three bodies) and dQ read the bias 8 columns at a time only
  in full KV tiles, whose columns all lie below seqlen_k; a masked tile (the
  ragged tail, a band edge) reads one element at a time, its column clamped
  (`softmax._bias`, `softmax_dq._bias`).
- dQ stores dB one element at a time, each column guarded (`softmax_dq.store_db`).
- dK/dV reads the bias one element at a time (a lane's 8 values are 8 Q rows,
  a row pitch apart: `softmax_bwd._bias`).

So the pitch rule of the 8xD protocol applies to none of them. The cases here
hold the kernels to it:

- "tight": a contiguous bias (pitch = Sk, odd) ending exactly at an unmapped
  guard (`guard_page.py`), so a read of one element past the last row's
  seqlen_k faults; dB likewise, so a store past it faults. The rows start
  2-byte aligned, so the full-tile 8-wide reads are misaligned too.
- "padded": pitch ceil8(Sk) + 8, the slack NaN: a read of it would reach the
  output, and dB's slack must stay NaN.

Each case runs in a child process (a fault kills the process that launched
the kernel) and checks O, dQ, dB, dK and dV against a float32 reference.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest modules/flash/flyc/tests/test_bias_pitch.py
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    # A child (see `_child`): the parent's conftest.py did not run here.
    _flyc = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, _flyc)
    if os.environ.get("AOTRITON_FLYDSL_KERNEL_ROOT"):
        sys.path.append(os.environ["AOTRITON_FLYDSL_KERNEL_ROOT"])

import pytest

import jit_arch
import tuning_dkdv
import tuning_dq
import tuning_fwd
from fmha_meta import FmhaInputMetadata

torch = pytest.importorskip("torch")
ARCH = jit_arch.require(tuning_fwd)
if ARCH != "gfx1201":
    pytest.skip(f"the bias layout rule tested here is gfx1201's, not {ARCH}'s", allow_module_level=True)

B, H, SQ, SK = 1, 2, 133, 211
# Per kernel, a head dim of each body: forward narrow, main, sharded; dQ
# unsharded and sharded; dK/dV narrow, split team, wide team.
HEAD_DIMS = {"fwd": (16, 128, 512), "dq": (64, 512), "dkdv": (64, 256, 384)}
PITCHES = ("tight", "padded")
REL_TOL = 2e-2

EXIT_UNSUPPORTED = 77
EXIT_WRONG = 3


def _score_tensor(pitch, src, hold):
    """`src` (B, H, SQ, SK) laid out with `pitch`: tight and ending at a guard,
    or padded with NaN slack. `hold` keeps a guard buffer alive."""
    if pitch == "tight":
        import guard_page
        t, buf = guard_page.guarded_copy(src)
        hold.append(buf)
        assert t.stride(2) == SK
        return t
    width = (SK + 7) // 8 * 8 + 8
    t = torch.full((B, H, SQ, width), float("nan"), device="cuda", dtype=src.dtype)
    t[..., :SK] = src
    return t[..., :SK]


def _slack_untouched(t):
    """dB's padded slack still NaN (the store wrote nothing past seqlen_k)."""
    if t.stride(2) == SK:
        return True
    full = t.as_strided((B, H, SQ, t.stride(2)), t.stride())
    return bool(full[..., SK:].isnan().all())


def _close(got, want, what):
    err = (got.float() - want).abs().max().item() / max(1.0, want.abs().max().item())
    if not math.isfinite(err) or err > REL_TOL:
        print(f"{what} off by {err} relative (> {REL_TOL})", file=sys.stderr)
        sys.exit(EXIT_WRONG)


def _child_case(case):
    kernel, head_dim, pitch = case["kernel"], case["head_dim"], case["pitch"]
    dispatcher = {"fwd": tuning_fwd, "dq": tuning_dq, "dkdv": tuning_dkdv}[kernel]
    meta = FmhaInputMetadata(num_heads=H,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str="bf16",
                             causal_type=0,
                             bias=True)
    # The forward's per-call rules read the lengths; the backward's take none.
    runtime = dict(max_seqlen_q=SQ, max_seqlen_k=SK) if kernel == "fwd" else {}
    fn, _ = jit_arch.build(dispatcher, ARCH, meta, **runtime)
    gen = torch.Generator(device="cuda").manual_seed(head_dim)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    q, do = randn(B, H, SQ, head_dim), randn(B, H, SQ, head_dim)
    k, v = randn(B, H, SK, head_dim), randn(B, H, SK, head_dim)
    hold = []
    bias = _score_tensor(pitch, randn(B, H, SQ, SK), hold)
    scale = 1.0 / math.sqrt(head_dim)

    qf, kf, vf, bf = (t.float().requires_grad_(True) for t in (q, k, v, bias))
    s = qf @ kf.transpose(-1, -2) * scale + bf
    lse = torch.logsumexp(s, dim=-1)
    o = torch.exp(s - lse.unsqueeze(-1)) @ vf
    dq_ref, dk_ref, dv_ref, db_ref = torch.autograd.grad((o * do.float()).sum(), (qf, kf, vf, bf))
    lse_k = lse.detach().reshape(B * H, SQ).contiguous()
    delta = (o.detach() * do.float()).sum(-1).reshape(B * H, SQ).contiguous()
    torch.cuda.synchronize()
    if kernel == "fwd":
        out = torch.full_like(q, float("nan"))
        lse_out = torch.empty(B * H, SQ, device="cuda")
        fn(q, k, v, out, B, SQ, seqlen_k=SK, scale=scale, lse=lse_out, bias=bias)
        torch.cuda.synchronize()
        _close(out, o.detach(), "O")
    elif kernel == "dq":
        dq = torch.full_like(q, float("nan"))
        db = _score_tensor(pitch, torch.full((B, H, SQ, SK), float("nan"), device="cuda", dtype=q.dtype), hold)
        fn(q, k, v, do, dq, lse_k, delta, B, SQ, seqlen_k=SK, scale=scale, bias=bias, dbias=db)
        torch.cuda.synchronize()
        _close(dq, dq_ref, "dQ")
        _close(db, db_ref, "dB")
        if not _slack_untouched(db):
            print("dB written past seqlen_k", file=sys.stderr)
            sys.exit(EXIT_WRONG)
    else:
        dk = torch.full_like(k, float("nan"))
        dv = torch.full_like(v, float("nan"))
        fn(q, k, v, do, dk, dv, lse_k, delta, B, SQ, seqlen_k=SK, scale=scale, bias=bias)
        torch.cuda.synchronize()
        _close(dk, dk_ref, "dK")
        _close(dv, dv_ref, "dV")


def _child(case):
    import guard_page
    try:
        guard_page.GuardedBuffer(1)
    except guard_page.Unsupported as e:
        print(f"no guard pages here: {e}", file=sys.stderr)
        sys.exit(EXIT_UNSUPPORTED)
    _child_case(case)
    sys.exit(0)


def _run_child(case):
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps(case)],
                          capture_output=True,
                          text=True,
                          timeout=1800)
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-6:])
    if proc.returncode == EXIT_UNSUPPORTED:
        pytest.skip(tail)
    assert proc.returncode == 0, f"{case}: child exited {proc.returncode} (a fault is -6 or 134):\n{tail}"


CASES = [(kernel, hd) for kernel, dims in HEAD_DIMS.items() for hd in dims]


@pytest.mark.parametrize("pitch", PITCHES)
@pytest.mark.parametrize("kernel,head_dim", CASES)
def test_bias_pitch(kernel, head_dim, pitch):
    _run_child(dict(kernel=kernel, head_dim=head_dim, pitch=pitch))


if __name__ == "__main__":
    _child(json.loads(sys.argv[1]))

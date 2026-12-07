#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1201's bias and dB memory layout: the row pitch covers ceil8(seqlen_k), JIT.

A bias (and dB) has the logical shape `(B, Hq, Sq, Sk)` (`fmha.check_score_tensor`)
with a contiguous last axis; batch and head strides are free (0 included). On
gfx1201 it also follows the 8xD contract of Q/K/V's head-dim pitch
(`fmha.strides_of`), with the last axis, Sk, as "D": the row pitch,
`stride(2)`, must be at least `ceil8(Sk)` (under varlen, `ceil8(max_seqlen_k)`),
so a kernel may read the bias, and mask-store dB, 8 columns at a time up to
`ceil8(Sk)` in any KV tile, the ragged tail included (`host._check_bias`).

- "tight": pitch Sk (odd), under ceil8(Sk): gfx1201's host refuses it with a
  `ValueError`, for the bias of every kernel and for dQ's dB ("tight_db": the
  bias padded, dB tight). The refusal comes before any launch.
- "padded": pitch exactly ceil8(Sk), the slack NaN, the tensor ending at an
  unmapped guard (`guard_page.py`): an access past the last row's ceil8(Sk)
  faults, a read of the slack would reach the output as NaN, and dB's slack
  must stay NaN (the 8-wide store masks the columns at or past Sk).

The rule is gfx1201's: gfx950 and gfx942 check no bias pitch, and the head
dims here are gfx1201's bodies, so the module runs on gfx1201 only
(`jit_arch.SCORE_PITCH_ARCHES` lists the arches with the rule).

Each case runs in a child process (a fault kills the process that launched
the kernel) and checks O, dQ, dB, dK and dV against a float32 reference, or
the refusal.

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
# The head dims below are gfx1201's bodies, and the arches outside
# `jit_arch.SCORE_PITCH_ARCHES` check no bias pitch.
if ARCH != "gfx1201" or ARCH not in jit_arch.SCORE_PITCH_ARCHES:
    pytest.skip(f"the bias layout rule tested here is gfx1201's, not {ARCH}'s", allow_module_level=True)

B, H, SQ, SK = 1, 2, 133, 211
PITCH = (SK + 7) // 8 * 8
# Per kernel, a head dim of each body: forward narrow, main, sharded; dQ
# unsharded and sharded; dK/dV narrow, split team, wide team.
HEAD_DIMS = {"fwd": (16, 128, 512), "dq": (64, 512), "dkdv": (64, 256, 384)}
# Layout -> (bias pitch, dB pitch): "tight" is SK (refused), "padded" PITCH.
LAYOUTS = {"tight": ("tight", "padded"), "padded": ("padded", "padded"), "tight_db": ("padded", "tight")}
REL_TOL = 2e-2

EXIT_UNSUPPORTED = 77
EXIT_WRONG = 3


def _score_tensor(pitch, src, hold):
    """`src` (B, H, SQ, SK) with row pitch SK ("tight") or PITCH ("padded",
    the slack NaN), ending at an unmapped guard. `hold` keeps the guard buffer
    alive."""
    import guard_page
    width = SK if pitch == "tight" else PITCH
    full = torch.full((B, H, SQ, width), float("nan"), device="cuda", dtype=src.dtype)
    full[..., :SK] = src
    t, buf = guard_page.guarded_copy(full)
    hold.append(buf)
    t = t[..., :SK]
    assert t.stride(2) == width
    return t


def _slack_untouched(t):
    """dB's padded slack still NaN (the store wrote nothing past seqlen_k)."""
    full = t.as_strided((B, H, SQ, t.stride(2)), t.stride())
    return bool(full[..., SK:].isnan().all())


def _close(got, want, what):
    err = (got.float() - want).abs().max().item() / max(1.0, want.abs().max().item())
    if not math.isfinite(err) or err > REL_TOL:
        print(f"{what} off by {err} relative (> {REL_TOL})", file=sys.stderr)
        sys.exit(EXIT_WRONG)


def _refused(launch, name):
    """`launch()` refused by the pitch rule, naming `name`, before it launched."""
    try:
        launch()
    except ValueError as e:
        if f"{name} has a row pitch of {SK} elements" in str(e) and f"ceil8({SK})={PITCH}" in str(e):
            return
        print(f"refused for another reason: {e}", file=sys.stderr)
        sys.exit(EXIT_WRONG)
    torch.cuda.synchronize()
    print(f"a {name} row pitch of {SK}, under ceil8({SK})={PITCH}, was accepted", file=sys.stderr)
    sys.exit(EXIT_WRONG)


def _child_case(case):
    kernel, head_dim, layout = case["kernel"], case["head_dim"], case["layout"]
    bias_pitch, db_pitch = LAYOUTS[layout]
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
    bias = _score_tensor(bias_pitch, randn(B, H, SQ, SK), hold)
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

        def launch():
            fn(q, k, v, out, B, SQ, seqlen_k=SK, scale=scale, lse=lse_out, bias=bias)
    elif kernel == "dq":
        dq = torch.full_like(q, float("nan"))
        db = _score_tensor(db_pitch, torch.full((B, H, SQ, SK), float("nan"), device="cuda", dtype=q.dtype), hold)

        def launch():
            fn(q, k, v, do, dq, lse_k, delta, B, SQ, seqlen_k=SK, scale=scale, bias=bias, dbias=db)
    else:
        dk = torch.full_like(k, float("nan"))
        dv = torch.full_like(v, float("nan"))

        def launch():
            fn(q, k, v, do, dk, dv, lse_k, delta, B, SQ, seqlen_k=SK, scale=scale, bias=bias)

    if bias_pitch == "tight":
        _refused(launch, "bias")
        return
    if db_pitch == "tight":
        _refused(launch, "dB")
        return
    launch()
    torch.cuda.synchronize()
    if kernel == "fwd":
        _close(out, o.detach(), "O")
    elif kernel == "dq":
        _close(dq, dq_ref, "dQ")
        _close(db, db_ref, "dB")
        if not _slack_untouched(db):
            print("dB written past seqlen_k", file=sys.stderr)
            sys.exit(EXIT_WRONG)
    else:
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


# dB is dQ's: "tight_db" is a dQ case only.
CASES = [(kernel, hd, layout)
         for kernel, dims in HEAD_DIMS.items()
         for hd in dims
         for layout in LAYOUTS
         if layout != "tight_db" or kernel == "dq"]


@pytest.mark.parametrize("kernel,head_dim,layout", CASES)
def test_bias_pitch(kernel, head_dim, layout):
    _run_child(dict(kernel=kernel, head_dim=head_dim, layout=layout))


if __name__ == "__main__":
    _child(json.loads(sys.argv[1]))

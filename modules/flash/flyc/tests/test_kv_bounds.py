#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""No flyc kernel reads K or V past the end of their memory, JIT.

K and V end exactly at an unmapped guard (`guard_page.py`), so a read of one
byte past either faults instead of returning a neighbour's garbage. Every
read a kernel issues past seqlen_k -- a ragged tail tile, a cooperative load
that overshoots its tile, a prefetch of the tile after the last -- has to be
clamped or skipped, or this faults. One (batch, head) and a contiguous layout,
so the last KV row of the only sequence is the last byte of the tensor.

Each case runs in a child process: a fault kills the process that launched
the kernel, and the parent reads its exit status. The child also checks the
output against a float32 reference, so a kernel that avoids the fault by
reading the wrong rows does not pass either.

Variants: the policy's build on every arch, ragged and tile-multiple
seqlen_k, and two gfx1201 knobs.

- forward `unsafe_no_kv_clamp` drops the KV row clamp. Its precondition is
  `seqlen_k % BLOCK_N == 0`; it must not need memory past seqlen_k on top of
  that. Cases off the precondition are skipped.
- dQ `kv_prefetch_dist=1` carries K and V of the next tile in VGPRs, so it too
  fetches past the last tile.

Builds for the first GPU's arch through the dispatchers; skips on an arch
without a row, or without `AOTRITON_FLYDSL_KERNEL_ROOT`, or where HIP has no
virtual memory management.

    AOTRITON_FLYDSL_KERNEL_ROOT=<flydsl-checkout> \\
        python -m pytest modules/flash/flyc/tests/test_kv_bounds.py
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
import tuning_dq
import tuning_fwd
from fmha_meta import FmhaInputMetadata

torch = pytest.importorskip("torch")
ARCH = jit_arch.require(tuning_fwd)

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16}
SEQLEN_Q = 200
# 256 is a multiple of every arch's BLOCK_N; 250 leaves a ragged tail tile.
SEQLEN_K = (256, 250)
# The forward's bodies on gfx1201 (narrow 16/32, main 80/128, sharded 384/512)
# and the other ladders' rounding of the same real head dims.
FWD_HEAD_DIMS = (16, 32, 80, 128, 384, 512)
DQ_HEAD_DIMS = (64, 128, 512)

FWD_VARIANTS = {
    "policy": None,
    "no_kv_clamp": ("gfx1201", {"unsafe_no_kv_clamp": True}),
}
DQ_VARIANTS = {
    "policy": None,
    "kv_prefetch_dist1": ("gfx1201", {"kv_prefetch_dist": 1}),
}

# The tolerances of `test_fwd_qk_scale.py` and `test_bwd_dq_principal_diagonal.py`.
FWD_MAX_ABS_ERR = 0.035
DQ_REL_TOL = 2e-2

EXIT_UNSUPPORTED = 77
EXIT_WRONG = 3
# A GPU memory fault: the HIP runtime prints FAULT_MESSAGE and aborts (SIGABRT,
# or 134 through a shell).
FAULT_EXITS = (-6, 134)
FAULT_MESSAGE = "Memory access fault by GPU"
# What ROCr prints first, from its queue error handler. After it, the faulting
# process can hang in teardown instead of aborting, intermittently, when other
# processes use the same GPU: seen in parallel suite runs on gfx1201.
QUEUE_FAULT_MESSAGE = "HSA_STATUS_ERROR_MEMORY_FAULT"


def _mask(sq, sk, causal, device):
    """Bottom-right causal keep mask, or None."""
    if not causal:
        return None
    i = torch.arange(sq, device=device).view(-1, 1)
    j = torch.arange(sk, device=device).view(1, -1)
    return j <= i + (sk - sq)


def _scores(q, k, scale, keep):
    s = q.float() @ k.float().transpose(-1, -2) * scale
    return s if keep is None else s.masked_fill(~keep, float("-inf"))


def _guarded_kv(sk, head_dim, dtype, seed):
    """K and V, (1, 1, sk, head_dim), each ending at an unmapped guard."""
    import guard_page
    gen = torch.Generator(device="cuda").manual_seed(seed)
    k, kbuf = guard_page.guarded_copy(torch.randn(1, 1, sk, head_dim, device="cuda", dtype=dtype, generator=gen))
    v, vbuf = guard_page.guarded_copy(torch.randn(1, 1, sk, head_dim, device="cuda", dtype=dtype, generator=gen))
    return k, v, (kbuf, vbuf)


def _child_fwd(case):
    head_dim, causal, sk, dtype_str = case["head_dim"], case["causal"], case["seqlen_k"], case["dtype"]
    meta = FmhaInputMetadata(num_heads=1,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             causal_type=2 if causal else 0)
    fn, knobs = jit_arch.build(tuning_fwd,
                               ARCH,
                               meta,
                               FWD_VARIANTS[case["variant"]],
                               max_seqlen_q=SEQLEN_Q,
                               max_seqlen_k=sk)
    _require_precondition(case, knobs, sk)
    dtype = DTYPES[dtype_str]
    k, v, _hold = _guarded_kv(sk, head_dim, dtype, head_dim + sk)
    q = torch.randn(1, 1, SEQLEN_Q, head_dim, device="cuda", dtype=dtype)
    out = torch.full_like(q, float("nan"))
    lse = torch.empty((1, SEQLEN_Q), device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(head_dim)
    torch.cuda.synchronize()
    fn(q, k, v, out, 1, SEQLEN_Q, seqlen_k=sk, scale=scale, lse=lse)
    torch.cuda.synchronize()
    s = _scores(q, k, scale, _mask(SEQLEN_Q, sk, causal, "cuda"))
    ref = s.softmax(-1) @ v.float()
    err = (out.float() - ref).abs().max().item()
    if not math.isfinite(err) or err > FWD_MAX_ABS_ERR:
        print(f"O off by {err} (> {FWD_MAX_ABS_ERR})", file=sys.stderr)
        sys.exit(EXIT_WRONG)


def _child_dq(case):
    head_dim, sk, dtype_str = case["head_dim"], case["seqlen_k"], case["dtype"]
    meta = FmhaInputMetadata(num_heads=1,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=dtype_str,
                             causal_type=0)
    fn, _ = jit_arch.build(tuning_dq,
                           ARCH,
                           meta,
                           DQ_VARIANTS[case["variant"]],
                           max_seqlen_q=SEQLEN_Q,
                           max_seqlen_k=sk)
    dtype = DTYPES[dtype_str]
    k, v, _hold = _guarded_kv(sk, head_dim, dtype, head_dim + sk)
    q = torch.randn(1, 1, SEQLEN_Q, head_dim, device="cuda", dtype=dtype)
    do = torch.randn_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    qf = q.float().requires_grad_(True)
    s = _scores(qf, k, scale, None)
    lse = torch.logsumexp(s, dim=-1)
    o = torch.exp(s - lse.unsqueeze(-1)) @ v.float()
    (ref,) = torch.autograd.grad((o * do.float()).sum(), qf)
    delta = (o.detach() * do.float()).sum(-1)
    dq = torch.full_like(q, float("nan"))
    torch.cuda.synchronize()
    fn(q,
       k,
       v,
       do,
       dq,
       lse.detach().reshape(1, SEQLEN_Q).contiguous(),
       delta.reshape(1, SEQLEN_Q).contiguous(),
       1,
       SEQLEN_Q,
       seqlen_k=sk,
       scale=scale)
    torch.cuda.synchronize()
    worst = (dq.float() - ref).abs().max().item() / max(1.0, ref.abs().max().item())
    if not math.isfinite(worst) or worst > DQ_REL_TOL:
        print(f"dQ off by {worst} relative (> {DQ_REL_TOL})", file=sys.stderr)
        sys.exit(EXIT_WRONG)


def _require_precondition(case, knobs, sk):
    """`unsafe_no_kv_clamp` promises nothing off `seqlen_k % BLOCK_N == 0`."""
    if case["variant"] == "no_kv_clamp" and sk % knobs.block_n:
        print(f"seqlen_k {sk} is not a multiple of BLOCK_N {knobs.block_n}", file=sys.stderr)
        sys.exit(EXIT_UNSUPPORTED)


def _child(case):
    import guard_page
    try:
        guard_page.GuardedBuffer(1)
    except guard_page.Unsupported as e:
        print(f"no guard pages here: {e}", file=sys.stderr)
        sys.exit(EXIT_UNSUPPORTED)
    {"fwd": _child_fwd, "dq": _child_dq}[case["kernel"]](case)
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


@pytest.mark.parametrize("variant", list(FWD_VARIANTS))
@pytest.mark.parametrize("seqlen_k", SEQLEN_K)
@pytest.mark.parametrize("causal", (False, True), ids=("noncausal", "causal"))
@pytest.mark.parametrize("head_dim", FWD_HEAD_DIMS)
def test_fwd(head_dim, causal, seqlen_k, variant):
    jit_arch.overrides(ARCH, FWD_VARIANTS[variant])
    if variant == "no_kv_clamp" and seqlen_k != SEQLEN_K[0]:
        pytest.skip("unsafe_no_kv_clamp needs seqlen_k % BLOCK_N == 0")
    _run_child(dict(kernel="fwd",
                    head_dim=head_dim,
                    causal=causal,
                    seqlen_k=seqlen_k,
                    dtype="bf16",
                    variant=variant))


@pytest.mark.parametrize("variant", list(DQ_VARIANTS))
@pytest.mark.parametrize("seqlen_k", SEQLEN_K)
@pytest.mark.parametrize("head_dim", DQ_HEAD_DIMS)
def test_dq(head_dim, seqlen_k, variant):
    jit_arch.overrides(ARCH, DQ_VARIANTS[variant])
    _run_child(dict(kernel="dq",
                    head_dim=head_dim,
                    causal=False,
                    seqlen_k=seqlen_k,
                    dtype="bf16",
                    variant=variant))


def test_guard_faults():
    """The guard is real: a kernel reading one tile past K faults in the child.

    Without this, a host whose HIP maps the guard anyway would pass every case
    above for the wrong reason.
    """
    # This fault is expected: no GPU core dump (about 160 MB, in the cwd).
    try:
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps({"kernel": "poke"})],
                              capture_output=True,
                              text=True,
                              timeout=120,
                              env=dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1"))
    except subprocess.TimeoutExpired as e:
        # The child faulted and then hung in the runtime's teardown, which it
        # can do when other processes use the GPU: the fault itself is what
        # this test asks for. Still alive without a fault message, it fails.
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        assert QUEUE_FAULT_MESSAGE in err or FAULT_MESSAGE in err, \
            f"reading past a guarded tensor hung without faulting:\n{err[-2000:]}"
        return
    if proc.returncode == EXIT_UNSUPPORTED:
        pytest.skip(proc.stderr.strip())
    # The fault the cases above guard against: the HIP runtime reports it and
    # aborts. Any other exit (an import error, a Python exception, a clean
    # run) means the guard was not shown to work.
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-12:])
    assert proc.returncode in FAULT_EXITS and FAULT_MESSAGE in proc.stderr, \
        f"reading past a guarded tensor did not fault: child exited {proc.returncode}:\n{tail}"


def _child_poke(_case):
    """Read a guarded tensor and 1 KiB past its end; must fault.

    The view starts inside the mapping: torch asks HIP which device a
    `__cuda_array_interface__` pointer is on, and an address in the guard
    is on none ("-2 is not a valid device"), which raises before any read.
    """
    import guard_page
    try:
        t, _buf = guard_page.guarded_copy(torch.zeros(4096, device="cuda", dtype=torch.float16))
    except guard_page.Unsupported as e:
        print(f"no guard pages here: {e}", file=sys.stderr)
        sys.exit(EXIT_UNSUPPORTED)
    past = torch.as_tensor(guard_page._ArrayInterface(t.data_ptr(), t.numel() + 512), device="cuda")
    print(int(past.sum()))
    torch.cuda.synchronize()
    sys.exit(0)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].startswith("{"):
        _case = json.loads(sys.argv[1])
        if _case["kernel"] == "poke":
            _child_poke(_case)
        _child(_case)
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-v"]))

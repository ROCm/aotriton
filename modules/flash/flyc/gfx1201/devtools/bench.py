# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""TFLOPS of a flyc attention kernel built through its dispatcher, on this GPU's arch.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python bench.py fwd \
        --batch 4 --heads 32 --seqlen 8192 --head_dim 128 --causal

`--builder module:function` times another builder of the same ABI, fed the
dispatcher's plan: one body directly (`gfx1201.fwd_sharded:
build_fwd_sharded_module_primary`), or a candidate next to the shipped one. `--save f.pt`
stores the outputs; `--compare f.pt` reports whether they are bitwise equal.
`--bias` times a bias build on a dense (B, H, Sq, Sk) bias (and dB for dQ); mind
its size, B * H * Sq * Sk elements.
Interleave old and new runs and take medians: the GPU is power-capped.
"""

import argparse
import importlib
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])

import torch  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

# GEMMs per (query, key) pair and head-dim column: fwd QK, PV; dQ S, dP, dQ;
# dK/dV S, dP, dV, dK. Two flops each.
GEMMS = {'fwd': 2, 'dq': 3, 'dkdv': 4}


def causal_pairs(sq, sk):
    """Live (query, key) pairs under bottom-right causal (causal_type 2)."""
    d = sk - sq
    return sum(max(0, min(sk, i + d + 1)) for i in range(sq))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kernel', choices=sorted(GEMMS))
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--heads', type=int, default=32)
    p.add_argument('--seqlen', type=int, default=8192)
    p.add_argument('--seqlen_k', type=int, default=None)
    p.add_argument('--head_dim', type=int, default=128)
    p.add_argument('--causal', action='store_true')
    p.add_argument('--dtype', default='bf16', choices=['bf16', 'f16'])
    p.add_argument('--bias', action='store_true', help='a bias build, with a dense (B, H, Sq, Sk) bias')
    p.add_argument('--builder', default=None, help='module:function with the dispatcher builder ABI')
    p.add_argument('--overrides', default=None, help='knob overrides for the plan, as JSON: {"block_n": 64}')
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--reps', type=int, default=5, help='timed repetitions; the median is reported')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save', default=None)
    p.add_argument('--compare', default=None)
    a = p.parse_args()

    dispatcher = importlib.import_module(f'tuning_{a.kernel}')
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    sk = a.seqlen_k or a.seqlen
    meta = FmhaInputMetadata(num_heads=a.heads,
                             block_dmodel=None,
                             head_dim=a.head_dim,
                             dtype_str=a.dtype,
                             causal_type=2 if a.causal else 0,
                             bias=a.bias)
    # The forward's per-call rules read the lengths; the backward's take none.
    runtime = dict(max_seqlen_q=a.seqlen, max_seqlen_k=sk) if a.kernel == 'fwd' else {}
    meta, knobs = dispatcher.plan(arch,
                                  meta,
                                  overrides=json.loads(a.overrides) if a.overrides else None,
                                  **runtime)
    if a.overrides:
        print(knobs)
    if a.builder:
        module, func = a.builder.split(':')
        fn = getattr(importlib.import_module(module), func)(meta, knobs)
    else:
        fn = dispatcher.builder(arch, meta, knobs)

    dt = torch.bfloat16 if a.dtype == 'bf16' else torch.float16
    torch.manual_seed(a.seed)
    q = torch.randn(a.batch, a.heads, a.seqlen, a.head_dim, device='cuda', dtype=dt)
    k = torch.randn(a.batch, a.heads, sk, a.head_dim, device='cuda', dtype=dt)
    v = torch.randn_like(k)
    scale = a.head_dim ** -0.5
    common = dict(seqlen_k=sk, scale=scale)
    # gfx1201's bias and dB row pitch covers ceil8(seqlen_k) (the 8xD contract).
    pitch = -(-sk // 8) * 8
    if a.bias:
        common['bias'] = torch.randn(a.batch, a.heads, a.seqlen, pitch, device='cuda', dtype=dt)[..., :sk]
    if a.kernel == 'fwd':
        o = torch.full_like(q, float('nan'))
        lse = torch.full((a.batch * a.heads, a.seqlen), float('nan'), device='cuda')
        outs = (o, lse)

        def run():
            fn(q, k, v, o, a.batch, a.seqlen, lse=lse, **common)
    else:
        do = torch.randn_like(q)
        # Plausible LSE/Delta: the timing does not depend on their values.
        s = torch.einsum('bhqd,bhkd->bhq', q.float(), k.float()[:, :, :1]) * scale
        lse = (s + torch.log(torch.tensor(float(sk)))).reshape(a.batch * a.heads, a.seqlen).contiguous()
        delta = torch.randn(a.batch * a.heads, a.seqlen, device='cuda') * 0.1
        if a.kernel == 'dq':
            dq = torch.full_like(q, float('nan'))
            outs = (dq,)
            if a.bias:
                # The dQ kernel's dB argument; gfx950 names it `db`.
                db = torch.full((a.batch, a.heads, a.seqlen, pitch), float('nan'), device='cuda', dtype=dt)[..., :sk]
                common['db' if arch == 'gfx950' else 'dbias'] = db
                outs = (dq, db)

            def run():
                fn(q, k, v, do, dq, lse, delta, a.batch, a.seqlen, **common)
        else:
            dk = torch.full_like(k, float('nan'))
            dv = torch.full_like(v, float('nan'))
            outs = (dk, dv)

            def run():
                fn(q, k, v, do, dk, dv, lse, delta, a.batch, a.seqlen, **common)

    run()
    torch.cuda.synchronize()
    nonfinite = sum(int((~torch.isfinite(x)).sum()) for x in outs)
    if a.save:
        torch.save([x.cpu() for x in outs], a.save)
    if a.compare:
        ref = torch.load(a.compare)
        same = all(torch.equal(x.cpu(), r) for x, r in zip(outs, ref))
        print(f'bitwise {"EQUAL" if same else "DIFFERENT"} to {a.compare}')

    for _ in range(3):
        run()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(a.reps):
        e0.record()
        for _ in range(a.iters):
            run()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) / a.iters)
    ms = statistics.median(times)
    pairs = causal_pairs(a.seqlen, sk) if a.causal else a.seqlen * sk
    flops = 2 * GEMMS[a.kernel] * a.batch * a.heads * pairs * a.head_dim
    print(f'{a.kernel} {arch} B{a.batch} H{a.heads} S{a.seqlen}/{sk} D{a.head_dim} causal={int(a.causal)} '
          f'{a.dtype}{" bias" if a.bias else ""} nonfinite={nonfinite}: {ms:.3f} ms {flops / ms / 1e9:.1f} TFLOPS')


if __name__ == '__main__':
    main()

# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""TFLOPS of `dq.py` and `dq_main.py` interleaved in one process, on the same inputs.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python gfx1201/devtools/ab_bench_dq.py \\
        --head_dims 64 128 192 256 384 512 --reps 15

Run from `modules/flash/flyc`. Both builds come from one `tuning_dq.plan`
(`--overrides k=v,...` pins knobs); each repetition times old and new back to
back, alternating which goes first, and the medians are reported (the GPU is
power-capped). Also reports whether the two dQ are bitwise equal.
"""

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.getcwd())
sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])

import torch  # noqa: E402
import tuning_dq  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from gfx1201 import dq, dq_main  # noqa: E402


def causal_pairs(sq, sk):
    """Live (query, key) pairs under bottom-right causal (causal_type 2)."""
    d = sk - sq
    return sum(max(0, min(sk, i + d + 1)) for i in range(sq))


def _value(v):
    return int(v) if v.isdigit() else v


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--head_dims', type=int, nargs='+', default=[64, 128, 192, 256, 384, 512])
    p.add_argument('--causal', type=int, nargs='+', default=[0, 1])
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--heads', type=int, default=32)
    p.add_argument('--seqlen', type=int, default=8192)
    p.add_argument('--dtype', default='bf16', choices=['bf16', 'f16'])
    p.add_argument('--iters', type=int, default=10)
    p.add_argument('--reps', type=int, default=15)
    p.add_argument('--overrides', default='', help='knob pins, k=v,...')
    a = p.parse_args()
    overrides = {k: _value(v) for k, v in (kv.split('=') for kv in a.overrides.split(',') if kv)}
    dt = torch.bfloat16 if a.dtype == 'bf16' else torch.float16
    for hd in a.head_dims:
        for c in a.causal:
            meta = FmhaInputMetadata(num_heads=a.heads,
                                     block_dmodel=None,
                                     head_dim=hd,
                                     dtype_str=a.dtype,
                                     causal_type=2 if c else 0)
            meta, knobs = tuning_dq.plan('gfx1201', meta, overrides=overrides or None)
            fns = {'old': dq.build_bwd_dq_module_primary(meta, knobs),
                   'new': dq_main.build_dq_main_module_primary(meta, knobs)}
            torch.manual_seed(0)
            q = torch.randn(a.batch, a.heads, a.seqlen, hd, device='cuda', dtype=dt)
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            do = torch.randn_like(q)
            dq_out = torch.empty_like(q)
            scale = hd ** -0.5
            # Plausible LSE/Delta: the timing does not depend on their values.
            s = torch.einsum('bhqd,bhkd->bhq', q.float(), k.float()[:, :, :1]) * scale
            lse = (s + torch.log(torch.tensor(float(a.seqlen)))).reshape(a.batch * a.heads, a.seqlen).contiguous()
            delta = torch.randn(a.batch * a.heads, a.seqlen, device='cuda') * 0.1

            def run(fn):
                fn(q, k, v, do, dq_out, lse, delta, a.batch, a.seqlen, seqlen_k=a.seqlen, scale=scale)

            outs = {}
            for n, fn in fns.items():
                dq_out.fill_(float('nan'))
                run(fn)
                torch.cuda.synchronize()
                outs[n] = dq_out.clone()
                for _ in range(3):
                    run(fn)
            same = torch.equal(outs['old'].view(torch.int16), outs['new'].view(torch.int16))
            torch.cuda.synchronize()
            times = {n: [] for n in fns}
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            for r in range(a.reps):
                order = list(fns) if r % 2 == 0 else list(fns)[::-1]
                for n in order:
                    e0.record()
                    for _ in range(a.iters):
                        run(fns[n])
                    e1.record()
                    torch.cuda.synchronize()
                    times[n].append(e0.elapsed_time(e1) / a.iters)
            pairs = causal_pairs(a.seqlen, a.seqlen) if c else a.seqlen * a.seqlen
            # dQ's three GEMMs (S, dP, dQ), two flops each.
            flops = 6 * a.batch * a.heads * pairs * hd
            tf = {n: flops / statistics.median(t) / 1e9 for n, t in times.items()}
            print(f'hd{hd} causal={c} {a.dtype} {overrides or ""}: old {tf["old"]:.1f} new {tf["new"]:.1f} TFLOPS '
                  f'(new/old {tf["new"] / tf["old"]:.3f}) bitwise={"EQUAL" if same else "DIFFERENT"}',
                  flush=True)


if __name__ == '__main__':
    main()

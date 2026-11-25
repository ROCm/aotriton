# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Probe the dK/dV team exchange with two Q sub-tiles per block for a race.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python race_dkdv_team.py \\
        --head_dim 192 --overrides "{'block_m': 32, 'transposed_source': 'derived'}" --runs 200 --builder old

Builds the team at `block_m` 32 and at the policy's 16 (otherwise the same
knobs), runs the 32 build `--runs` times and compares each run's dK and dV bit
for bit with the 16 build's. Both accumulate the Q rows in the same order, so
any difference is a sub-tile's exchange write overtaking a partner's read of
the previous sub-tile. `--builder old` is `dkdv.py`, `new` the team body.
"""

import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])

import torch  # noqa: E402
from fmha_meta import FmhaInputMetadata  # noqa: E402

from gfx1201 import dkdv, dkdv_narrow, tuning_dkdv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--head_dim', type=int, default=192)
    p.add_argument('--overrides', default="{'block_m': 32, 'transposed_source': 'derived'}")
    p.add_argument('--runs', type=int, default=100)
    p.add_argument('--builder', choices=['old', 'new'], default='old')
    p.add_argument('--seqlen', type=int, default=4096)
    a = p.parse_args()
    ov = ast.literal_eval(a.overrides)
    build = dkdv.build_bwd_dkdv_module_primary if a.builder == 'old' else dkdv_narrow.build_dkdv_module_primary

    def make(o):
        meta = FmhaInputMetadata(num_heads=8, block_dmodel=None, head_dim=a.head_dim, dtype_str='bf16', causal_type=0)
        meta, knobs = tuning_dkdv.entry_plan(meta, overrides=o)
        return build(meta, knobs), knobs

    ref, _ = make({k: v for k, v in ov.items() if k != 'block_m'})
    f32, knobs = make(ov)
    assert knobs.split_head_dim and knobs.block_m == 32, knobs
    torch.manual_seed(0)
    b, h, s, hd = 2, 8, a.seqlen, a.head_dim
    q = torch.randn(b, h, s, hd, device='cuda', dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    do = torch.randn_like(q)
    lse = torch.randn(b * h, s, device='cuda') + 8
    delta = torch.randn(b * h, s, device='cuda') * 0.1

    def run(fn):
        dk = torch.full_like(k, float('nan'))
        dv = torch.full_like(v, float('nan'))
        fn(q, k, v, do, dk, dv, lse, delta, b, s, scale=hd ** -0.5)
        torch.cuda.synchronize()
        return dk.view(torch.int16), dv.view(torch.int16)

    want = run(ref)
    bad = 0
    for i in range(a.runs):
        got = run(f32)
        n = sum(int(torch.ne(g, w).sum()) for g, w in zip(got, want))
        if n:
            bad += 1
            print(f'run {i}: {n} elements differ')
    print(f'{a.builder} hd{hd} {ov} nw={knobs.num_waves} C={knobs.contraction_shards}: '
          f'{bad}/{a.runs} runs differ from block_m 16')


if __name__ == '__main__':
    main()

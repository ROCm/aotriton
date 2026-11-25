# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Final ISA of two dK/dV builders over a build matrix, side by side.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa_ab_dkdv.py dump \\
        --builder gfx1201.dkdv:build_bwd_dkdv_module_primary --out /tmp/old --matrix full
    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa_ab_dkdv.py dump \\
        --builder gfx1201.dkdv_team:build_dkdv_body --out /tmp/new --matrix full
    python isa_ab.py diff /tmp/old /tmp/new

`isa_ab.py`'s procedure for the dK/dV kernels: each build compiled through
`tuning_dkdv`'s plan (plus a build's overrides) in its own process with
`FLYDSL_DUMP_IR` on, `22_final_isa.s` kept as `<out>/<build>.s`. Diff with
`isa_ab.py diff`. Dump the baseline more than once before calling a difference
real: the toolchain flips some builds between two register allocations.

Each build's final LLVM IR is kept too, debug metadata stripped, as
`<out>/<build>.ll`; `diff_ir <a> <b>` compares those. Identical IR with a
different ISA is a debug-location effect (the `!dbg` source lines differ
between two files and still reach the backend) or a flip, not a code change.
"""

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FLYC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

from isa_ab import build_name  # noqa: E402

# The dK/dV ladder: narrow 16-160, split 192-256, wide 320-512.
HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)

# (name, causal_type, bias, dropout, padded).
FEATURES = (
    ('plain', 0, False, False, False),
    ('causal', 1, False, False, False),
    ('bias', 0, True, False, False),
    ('drop', 0, False, True, False),
    ('causal_drop', 1, False, True, False),
    ('pad', 0, False, False, True),
    ('pad_causal_drop', 1, False, True, True),
    ('pad_bias_drop', 0, True, True, True),
)

# Knob arms the policy does not pick: (head dim, causal, overrides).
KNOB_ARMS = (
    (64, 0, {'block_m': 16}),
    (128, 1, {'block_m': 32}),
    (128, 0, {'transposed_source': 'derived'}),
    (64, 1, {'transposed_source': 'derived'}),
    (96, 0, {'num_waves': 4}),
    (128, 1, {'lpt_tile_order': True}),
    (256, 1, {'lpt_tile_order': True}),
    (128, 0, {'addr_hoist': True}),
    (256, 1, {'addr_hoist': True}),
    (128, 0, {'fp_mode': 'fast'}),
    (96, 1, {'fp_mode': 'safe'}),
    (128, 0, {'sched_strategy': ''}),
    (192, 0, {'transposed_source': 'derived'}),
    (256, 1, {'transposed_source': 'derived'}),
    (192, 0, {'block_m': 32, 'transposed_source': 'derived'}),
    (256, 0, {'num_waves': 8}),
    (320, 0, {'transposed_source': 'tile'}),
    (384, 1, {'contraction_shards': 1}),
    (512, 0, {'contraction_shards': 4}),
    (256, 0, {'contraction_shards': 2}),
    (192, 0, {'split_head_dim': False}),
    (512, 1, {'lpt_tile_order': True}),
)


def matrix(which):
    out = []
    if which in ('quick', 'full'):
        dims = HEAD_DIMS if which == 'full' else (16, 64, 128, 160, 192, 256, 320, 512)
        feats = FEATURES if which == 'full' else FEATURES[:5]
        dtypes = ('bf16', 'f16') if which == 'full' else ('bf16',)
        for hd in dims:
            for dtype in dtypes:
                for _, ct, bias, drop, pad in feats:
                    out.append(dict(hd=hd, dtype=dtype, causal_type=ct, bias=bias, dropout=drop, padded=pad))
        # hd != hd_v: narrow at any width below the wide threshold.
        out.append(dict(hd=192, dtype='bf16', causal_type=0, bias=False, dropout=False, padded=False, head_dim_v=128))
        out.append(dict(hd=128, dtype='f16', causal_type=1, bias=False, dropout=True, padded=True, head_dim_v=64))
    if which in ('knobs', 'full'):
        for hd, ct, ov in KNOB_ARMS:
            out.append(dict(hd=hd, dtype='bf16', causal_type=ct, bias=False, dropout=False, padded=False, overrides=ov))
            out.append(dict(hd=hd, dtype='f16', causal_type=ct, bias=False, dropout=True, padded=False, overrides=ov))
    return out


def run_one(builder, b):
    """Plan, build and launch build `b` once (the dump happens at compile)."""
    sys.path.insert(0, FLYC)
    sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])
    import importlib

    import torch
    from fmha_meta import FmhaInputMetadata
    from gfx1201 import tuning_dkdv

    hd = b['hd']
    head_dim = hd - 5 if b['padded'] else hd
    hdv = b.get('head_dim_v')
    head_dim_v = (hdv - 5 if b['padded'] else hdv) if hdv else head_dim
    meta = FmhaInputMetadata(num_heads=2,
                             block_dmodel=None,
                             head_dim=head_dim,
                             head_dim_v=head_dim_v,
                             dtype_str=b['dtype'],
                             causal_type=b['causal_type'],
                             bias=b['bias'],
                             dropout=b['dropout'])
    meta, knobs = tuning_dkdv.entry_plan(meta, overrides=b.get('overrides') or None)
    module, func = builder.split(':')
    fn = getattr(importlib.import_module(module), func)(meta, knobs)
    dt = torch.bfloat16 if b['dtype'] == 'bf16' else torch.float16
    s = 64

    def tensor(d):
        return torch.randn(1, 2, s, -(-d // 8) * 8, device='cuda', dtype=dt)[..., :d]

    q = tensor(head_dim)
    k = tensor(head_dim)
    v = tensor(head_dim_v)
    do = tensor(head_dim_v)
    dk = tensor(head_dim)
    dv = tensor(head_dim_v)
    lse = torch.zeros(2, s, device='cuda')
    delta = torch.zeros(2, s, device='cuda')
    kw = dict(seqlen_k=s)
    if b['bias']:
        kw['bias'] = torch.randn(1, 2, s, s, device='cuda', dtype=dt)
    if b['dropout']:
        kw.update(dropout_p=0.2,
                  philox_seed=1,
                  philox_offset1=torch.tensor([3], dtype=torch.int64, device='cuda'),
                  philox_offset2=5)
    fn(q, k, v, do, dk, dv, lse, delta, 1, s, **kw)
    torch.cuda.synchronize()


def strip_debug(src, dst):
    """The final LLVM IR without its debug metadata (`!dbg` attachments and `!`
    lines), as `<build>.ll`. The locations are source lines, so they differ
    between two kernel files even where the IR does not; they still reach the
    backend, and a few builds' ISA differs on nothing else."""
    with open(src) as f, open(dst, 'w') as g:
        for line in f:
            if line.startswith('!'):
                continue
            g.write(re.sub(r', !dbg ![0-9]+', '', line))


def diff_ir(a, b):
    """Builds whose debug-stripped LLVM IR differs between dumps `a` and `b`."""
    names = sorted(f[:-3] for f in os.listdir(a) if f.endswith('.ll'))
    differ = [n for n in names if not filecmp.cmp(os.path.join(a, n + '.ll'), os.path.join(b, n + '.ll'), False)]
    print(f'IR identical {len(names) - len(differ)}/{len(names)}')
    for n in differ:
        print(f'IR DIFFERENT {n}')
    return not differ


def dump(builder, out, which, jobs, gpus, only=None):
    os.makedirs(out, exist_ok=True)
    builds = [b for b in matrix(which) if only is None or only in build_name(b)]
    procs = []
    failed = []

    def reap(block):
        while procs and (block or len(procs) >= jobs):
            p, name, tmp = procs.pop(0)
            rc = p.wait()
            isa = [os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f == '22_final_isa.s']
            if rc or len(isa) != 1:
                failed.append((name, rc, len(isa)))
            else:
                shutil.copy(isa[0], os.path.join(out, name + '.s'))
                strip_debug(os.path.join(os.path.dirname(isa[0]), '21_llvm_ir.ll'), os.path.join(out, name + '.ll'))
            shutil.rmtree(tmp, ignore_errors=True)
            if not block:
                break

    for i, b in enumerate(builds):
        reap(False)
        name = build_name(b)
        tmp = tempfile.mkdtemp(prefix='isa_ab_dkdv_')
        env = dict(os.environ,
                   FLYDSL_DUMP_IR='1',
                   FLYDSL_DUMP_DIR=tmp,
                   FLYDSL_RUNTIME_ENABLE_CACHE='0',
                   HIP_VISIBLE_DEVICES=gpus[i % len(gpus)])
        log = open(os.path.join(out, name + '.log'), 'w')
        p = subprocess.Popen([sys.executable, __file__, 'one', '--builder', builder, '--build', json.dumps(b)],
                             env=env,
                             stdout=log,
                             stderr=subprocess.STDOUT,
                             cwd=FLYC)
        procs.append((p, name, tmp))
    reap(True)
    print(f'{len(builds) - len(failed)}/{len(builds)} dumped to {out}')
    for name, rc, n in failed:
        print(f'FAILED {name}: rc={rc} isa_files={n} (see {out}/{name}.log)')
    return not failed


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--builder', required=True, help='module:function with the dispatcher builder ABI')
    d.add_argument('--out', required=True)
    d.add_argument('--matrix', default='quick', choices=['quick', 'full', 'knobs'])
    d.add_argument('--jobs', type=int, default=6)
    d.add_argument('--gpus', default='0,1,2', help='HIP device ids the builds launch on, round robin')
    d.add_argument('--only', default=None, help='builds whose name contains this')
    o = sub.add_parser('one')
    o.add_argument('--builder', required=True)
    o.add_argument('--build', required=True)
    f = sub.add_parser('diff_ir')
    f.add_argument('a')
    f.add_argument('b')
    a = p.parse_args()
    if a.cmd == 'one':
        run_one(a.builder, json.loads(a.build))
    elif a.cmd == 'diff_ir':
        sys.exit(0 if diff_ir(a.a, a.b) else 1)
    else:
        sys.exit(0 if dump(a.builder, a.out, a.matrix, a.jobs, a.gpus.split(','), a.only) else 1)


if __name__ == '__main__':
    main()

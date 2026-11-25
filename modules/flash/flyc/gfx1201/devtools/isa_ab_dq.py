# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Final ISA of two dQ builders over a build matrix, side by side: `isa_ab.py`
for the dQ kernel.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa_ab_dq.py dump \\
        --builder gfx1201.dq_main:build_dq_main_module_primary --out /tmp/new --matrix full
    python isa_ab.py diff /tmp/old /tmp/new

`dump` compiles every build of the matrix through `tuning_dq.plan` (the knobs
the policy ships, plus a build's overrides) and the named builder, each in its
own process with `FLYDSL_DUMP_IR` on, and keeps `22_final_isa.s` as
`<out>/<build>.s`. One tiny launch per build. `--jobs` spreads the builds over
the visible GPUs (restrict them with ROCR_VISIBLE_DEVICES). Diff with
`isa_ab.py diff`.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FLYC = os.path.dirname(os.path.dirname(HERE))

HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)

# (name, causal_type, bias, dropout, padded): the features that change a build.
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

_PF = {'kv_prefetch_dist': 1}
_KT = {'kt_lds_layout': 'transposed'}

# Knob arms: (head dim, causal, overrides). The two arms the policy never picks
# at every head dim; the rest off their policy values at a few.
KNOB_ARMS = tuple((hd, ct, ov) for hd in HEAD_DIMS for ov in (_PF, _KT, {**_PF, **_KT}) for ct in (0, 1)) + (
    (128, 1, {'fp_mode': 'fast'}),
    (96, 0, {'fp_mode': 'safe'}),
    (128, 1, {'lpt_tile_order': False}),
    (128, 0, {'kv_addr_hoist': True}),
    (512, 1, {'kv_addr_hoist': False}),
    (512, 0, {'sched_strategy': ''}),
    (64, 0, {'block_n': 16}),
    (128, 0, {'num_waves': 4}),
    (384, 0, {'shards': 2, 'num_waves': 8}),
    (128, 1, {'shards': 2, 'num_waves': 8}),
)


def build_name(b):
    hd, dtype, ct, bias, drop, pad = b['hd'], b['dtype'], b['causal_type'], b['bias'], b['dropout'], b['padded']
    name = f"hd{hd}_{dtype}_c{ct}_b{int(bias)}_d{int(drop)}_p{int(pad)}"
    for k, v in sorted(b.get('overrides', {}).items()):
        name += f'_{k}={v}'
    return name


def matrix(which):
    out = []
    if which in ('quick', 'full'):
        dims = HEAD_DIMS if which == 'full' else (64, 128, 256, 384, 512)
        feats = FEATURES if which == 'full' else FEATURES[:5]
        dtypes = ('bf16', 'f16') if which == 'full' else ('bf16',)
        for hd in dims:
            for dtype in dtypes:
                for _, ct, bias, drop, pad in feats:
                    out.append(dict(hd=hd, dtype=dtype, causal_type=ct, bias=bias, dropout=drop, padded=pad))
    if which in ('knobs', 'full'):
        for hd, ct, ov in KNOB_ARMS:
            out.append(dict(hd=hd, dtype='bf16', causal_type=ct, bias=False, dropout=False, padded=False, overrides=ov))
            # Every feature at once on the two kept arms.
            if ov in (_PF, _KT) and not ct:
                out.append(dict(hd=hd, dtype='f16', causal_type=0, bias=True, dropout=True, padded=True, overrides=ov))
    return out


def run_one(builder, b):
    """Plan, build and launch build `b` once (the dump happens at compile)."""
    sys.path.insert(0, FLYC)
    sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])
    import importlib

    import torch
    import tuning_dq
    from fmha_meta import FmhaInputMetadata

    hd = b['hd']
    head_dim = hd - 5 if b['padded'] else hd
    meta = FmhaInputMetadata(num_heads=2,
                             block_dmodel=None,
                             head_dim=head_dim,
                             dtype_str=b['dtype'],
                             causal_type=b['causal_type'],
                             bias=b['bias'],
                             dropout=b['dropout'])
    meta, knobs = tuning_dq.plan('gfx1201', meta, overrides=b.get('overrides') or None)
    module, func = builder.split(':')
    fn = getattr(importlib.import_module(module), func)(meta, knobs)
    dt = torch.bfloat16 if b['dtype'] == 'bf16' else torch.float16
    s = 64

    def tensor():
        # The D pitch must cover ceil8(d): allocate it padded and slice.
        return torch.randn(1, 2, s, -(-head_dim // 8) * 8, device='cuda', dtype=dt)[..., :head_dim]

    q, k, v, do, dq = (tensor() for _ in range(5))
    lse = torch.zeros(2, s, device='cuda')
    delta = torch.zeros(2, s, device='cuda')
    kw = dict(seqlen_k=s)
    if b['bias']:
        kw['bias'] = torch.randn(1, 2, s, s, device='cuda', dtype=dt)
        kw['dbias'] = torch.empty_like(kw['bias'])
    if b['dropout']:
        kw.update(dropout_p=0.2,
                  philox_seed=1,
                  philox_offset1=torch.tensor([3], dtype=torch.int64, device='cuda'),
                  philox_offset2=5)
    fn(q, k, v, do, dq, lse, delta, 1, s, **kw)
    torch.cuda.synchronize()


def dump(builder, out, which, jobs, only=None):
    os.makedirs(out, exist_ok=True)
    builds = [b for b in matrix(which) if only is None or only in build_name(b)]
    procs = []
    failed = []
    gpus = len(os.environ.get('ROCR_VISIBLE_DEVICES', '0').split(','))

    def reap(block):
        while procs and (block or len(procs) >= jobs):
            p, name, tmp = procs.pop(0)
            rc = p.wait()
            isa = [os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f == '22_final_isa.s']
            if rc or len(isa) != 1:
                failed.append((name, rc, len(isa)))
            else:
                shutil.copy(isa[0], os.path.join(out, name + '.s'))
            shutil.rmtree(tmp, ignore_errors=True)
            if not block:
                break

    for i, b in enumerate(builds):
        reap(False)
        name = build_name(b)
        tmp = tempfile.mkdtemp(prefix='isa_ab_dq_')
        env = dict(os.environ,
                   FLYDSL_DUMP_IR='1',
                   FLYDSL_DUMP_DIR=tmp,
                   FLYDSL_RUNTIME_ENABLE_CACHE='0',
                   HIP_VISIBLE_DEVICES=str(i % gpus))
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
    d.add_argument('--jobs', type=int, default=4)
    d.add_argument('--only', default=None, help='builds whose name contains this')
    o = sub.add_parser('one')
    o.add_argument('--builder', required=True)
    o.add_argument('--build', required=True)
    a = p.parse_args()
    if a.cmd == 'one':
        run_one(a.builder, json.loads(a.build))
    else:
        sys.exit(0 if dump(a.builder, a.out, a.matrix, a.jobs, a.only) else 1)


if __name__ == '__main__':
    main()

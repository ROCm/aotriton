# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Final ISA of two forward builders over a build matrix, side by side.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa_ab.py dump \\
        --builder gfx1201.fwd_main:build_fwd_main --out /tmp/new --matrix quick
    python isa_ab.py diff /tmp/old /tmp/new

`--body narrow|sharded` takes the matrix over that forward body's head dims
(16 and 32; 384 and 512) and its knob arms instead of the main body's.

`dump` compiles every build of the matrix through the dispatcher's plan (the
knobs the policy ships, plus a build's overrides) and the named builder, each in
its own process with `FLYDSL_DUMP_IR` on, and keeps `22_final_isa.s` as
`<out>/<build>.s`. One tiny launch per build: compiling is the point. `--jobs`
spreads the builds over the GPUs. `diff` reports which builds' ISA differ, and
with `--show` the first differing lines. The toolchain flips some builds between
two register allocations from one compile to the next: dump the baseline more
than once before calling a difference real.
"""

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FLYC = os.path.dirname(os.path.dirname(HERE))

# Head dims of the forward's main body.
MAIN_HEAD_DIMS = (48, 64, 80, 96, 128, 160, 192, 224, 256)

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

# Knob arms the policy does not pick, at a few head dims: (name, head dim, causal, overrides).
KNOB_ARMS = (
    ('strides_constexpr', 128, 0, {'strides_constexpr': True}),
    ('strides_constexpr', 64, 1, {'strides_constexpr': True}),
    ('no_kv_clamp', 128, 0, {'unsafe_no_kv_clamp': True}),
    ('no_kv_clamp', 80, 1, {'unsafe_no_kv_clamp': True}),
    ('fp_fast', 128, 1, {'fp_mode': 'fast'}),
    ('fp_safe', 96, 0, {'fp_mode': 'safe'}),
    ('lpt_off', 128, 1, {'lpt_tile_order': False}),
    ('hoist_on', 256, 0, {'kv_addr_hoist': True}),
    ('hoist_off', 128, 1, {'kv_addr_hoist': False}),
    ('hoist_on', 160, 1, {'kv_addr_hoist': True}),
    ('rs1', 80, 0, {'row_subtiles': 1}),
    ('rs2', 64, 1, {'row_subtiles': 2}),
    ('rs2', 48, 0, {'row_subtiles': 2}),
    ('bn64', 64, 0, {'block_n': 64}),
    ('bn64', 128, 0, {'block_n': 64}),
    ('sched_default', 128, 0, {'sched_strategy': ''}),
)


# The narrow body (head dims 16, 32) and the sharded one (384, 512): their arms.
NARROW_HEAD_DIMS = (16, 32)
NARROW_KNOB_ARMS = (
    ('strides_constexpr', 16, 0, {'strides_constexpr': True}),
    ('strides_constexpr', 32, 1, {'strides_constexpr': True}),
    ('no_kv_clamp', 32, 0, {'unsafe_no_kv_clamp': True}),
    ('no_kv_clamp', 16, 1, {'unsafe_no_kv_clamp': True}),
    ('fp_fast', 16, 0, {'fp_mode': 'fast'}),
    ('fp_safe', 32, 1, {'fp_mode': 'safe'}),
    ('lpt_off', 16, 1, {'lpt_tile_order': False}),
    ('hoist_off', 32, 0, {'kv_addr_hoist': False}),
    ('hoist_off', 16, 1, {'kv_addr_hoist': False}),
    ('bn32', 16, 0, {'block_n': 32}),
    ('bn64', 16, 0, {'block_n': 64}),
    ('bn128', 32, 0, {'block_n': 128}),
    ('sched_mmc', 32, 0, {'sched_strategy': 'max-memory-clause'}),
    ('sched_default', 16, 1, {'sched_strategy': ''}),
    ('bm64', 16, 0, {'block_m': 64}),
    ('bm256', 32, 1, {'block_m': 256}),
)
SHARDED_HEAD_DIMS = (384, 512)
SHARDED_KNOB_ARMS = (
    ('strides_constexpr', 384, 0, {'strides_constexpr': True}),
    ('strides_constexpr', 512, 1, {'strides_constexpr': True}),
    ('no_kv_clamp', 512, 0, {'unsafe_no_kv_clamp': True}),
    ('no_kv_clamp', 384, 1, {'unsafe_no_kv_clamp': True}),
    ('fp_fast', 512, 0, {'fp_mode': 'fast'}),
    ('fp_safe', 384, 1, {'fp_mode': 'safe'}),
    ('lpt_off', 512, 1, {'lpt_tile_order': False}),
    ('hoist_on', 384, 0, {'kv_addr_hoist': True}),
    ('hoist_off', 512, 1, {'kv_addr_hoist': False}),
    ('sched_default', 512, 0, {'sched_strategy': ''}),
    ('shards3', 384, 0, {'shards': 3}),
    ('shards2', 512, 1, {'shards': 2}),
)
# d_offset builds per body: (head dim, causal, head_dim_v, d_offset, dropout).
D_OFFSET_BUILDS = {
    'main': ((128, 0, 64, 64, False), (128, 1, 64, 0, True)),
    'narrow': ((32, 0, 16, 16, False), (32, 1, 16, 0, True)),
    'sharded': ((512, 0, 256, 256, False), (384, 1, 128, 256, True)),
}
BODIES = {
    'main': (MAIN_HEAD_DIMS, KNOB_ARMS),
    'narrow': (NARROW_HEAD_DIMS, NARROW_KNOB_ARMS),
    'sharded': (SHARDED_HEAD_DIMS, SHARDED_KNOB_ARMS),
}


def build_name(b):
    hd, dtype, ct, bias, drop, pad = b['hd'], b['dtype'], b['causal_type'], b['bias'], b['dropout'], b['padded']
    name = f"hd{hd}_{dtype}_c{ct}_b{int(bias)}_d{int(drop)}_p{int(pad)}"
    if b.get('head_dim_v'):
        name += f"_v{b['head_dim_v']}"
    for k, v in sorted(b.get('overrides', {}).items()):
        name += f'_{k}={v}'
    return name


def matrix(which, body='main'):
    head_dims, knob_arms = BODIES[body]
    out = []
    if which in ('quick', 'full'):
        dims = head_dims if which == 'full' or body != 'main' else (64, 80, 128, 160, 256)
        feats = FEATURES if which == 'full' else FEATURES[:5] + FEATURES[6:7]
        dtypes = ('bf16', 'f16') if which == 'full' else ('bf16',)
        for hd in dims:
            for dtype in dtypes:
                for _, ct, bias, drop, pad in feats:
                    out.append(dict(hd=hd, dtype=dtype, causal_type=ct, bias=bias, dropout=drop, padded=pad))
        if which == 'quick':
            out.append(dict(hd=128, dtype='f16', causal_type=1, bias=False, dropout=True, padded=False))
            out.append(dict(hd=80, dtype='f16', causal_type=0, bias=True, dropout=False, padded=True))
    if which in ('knobs', 'full'):
        for _, hd, ct, ov in knob_arms:
            out.append(dict(hd=hd, dtype='bf16', causal_type=ct, bias=False, dropout=False, padded=False, overrides=ov))
        # d_offset: a V/O window narrower than QK's tile, placed at an offset.
        for hd, ct, hdv, off, drop in D_OFFSET_BUILDS[body]:
            out.append(dict(hd=hd,
                            dtype='bf16',
                            causal_type=ct,
                            bias=False,
                            dropout=drop,
                            padded=False,
                            head_dim_v=hdv,
                            overrides={'d_offset': off}))
    return out


def run_one(builder, b):
    """Plan, build and launch build `b` once (the dump happens at compile)."""
    sys.path.insert(0, FLYC)
    sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])
    import importlib

    import torch
    import tuning_fwd
    from fmha_meta import FmhaInputMetadata

    hd = b['hd']
    head_dim = hd - 5 if b['padded'] else hd
    head_dim_v = b.get('head_dim_v') or head_dim
    meta = FmhaInputMetadata(num_heads=2,
                             block_dmodel=None,
                             head_dim=head_dim,
                             head_dim_v=head_dim_v,
                             dtype_str=b['dtype'],
                             causal_type=b['causal_type'],
                             bias=b['bias'],
                             dropout=b['dropout'])
    meta, knobs = tuning_fwd.plan('gfx1201', meta, overrides=b.get('overrides') or None)
    module, func = builder.split(':')
    fn = getattr(importlib.import_module(module), func)(meta, knobs)
    dt = torch.bfloat16 if b['dtype'] == 'bf16' else torch.float16
    s = 64

    def tensor(d, width=None):
        # The D pitch must cover ceil8(d): allocate it padded and slice.
        w = -(-max(d, width or d) // 8) * 8
        return torch.randn(1, 2, s, w, device='cuda', dtype=dt)[..., :d]

    q = tensor(head_dim)
    k = tensor(head_dim)
    v = tensor(head_dim_v, head_dim)
    o = tensor(head_dim_v)
    lse = torch.empty(2, s, device='cuda')
    kw = dict(seqlen_k=s, lse=lse)
    if b['bias']:
        kw['bias'] = torch.randn(1, 2, s, s, device='cuda', dtype=dt)
    if b['dropout']:
        kw.update(dropout_p=0.2,
                  philox_seed=1,
                  philox_offset1=torch.tensor([3], dtype=torch.int64, device='cuda'),
                  philox_offset2=5)
    fn(q, k, v, o, 1, s, **kw)
    torch.cuda.synchronize()


def dump(builder, out, which, jobs, only=None, body='main', gpus=None):
    os.makedirs(out, exist_ok=True)
    builds = [b for b in matrix(which, body) if only is None or only in build_name(b)]
    gpus = gpus or [str(g) for g in range(jobs)]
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
            shutil.rmtree(tmp, ignore_errors=True)
            if not block:
                break

    for i, b in enumerate(builds):
        reap(False)
        name = build_name(b)
        tmp = tempfile.mkdtemp(prefix='isa_ab_')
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


def diff(a, b, show):
    names = sorted(f[:-2] for f in os.listdir(a) if f.endswith('.s'))
    same = 0
    differ = []
    for n in names:
        pb = os.path.join(b, n + '.s')
        if not os.path.exists(pb):
            print(f'MISSING {n}')
            continue
        la = open(os.path.join(a, n + '.s')).read().splitlines()
        lb = open(pb).read().splitlines()
        if la == lb:
            same += 1
            continue
        d = list(difflib.unified_diff(la, lb, lineterm='', n=0))
        nd = sum(1 for x in d if x[:1] in '+-' and x[:3] not in ('+++', '---'))
        differ.append((n, nd, d))
    print(f'identical {same}/{len(names)}')
    for n, nd, d in differ:
        print(f'DIFFERENT {n}: {nd} lines')
        if show:
            for x in d[:show]:
                print('    ' + x)
    return not differ


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--builder', required=True, help='module:function with the dispatcher builder ABI')
    d.add_argument('--out', required=True)
    d.add_argument('--matrix', default='quick', choices=['quick', 'full', 'knobs'])
    d.add_argument('--jobs', type=int, default=4)
    d.add_argument('--only', default=None, help='builds whose name contains this')
    d.add_argument('--body', default='main', choices=sorted(BODIES), help="the forward body whose matrix to build")
    d.add_argument('--gpus', default=None, help='comma-separated GPU ids to spread the builds over (default: one per job)')
    o = sub.add_parser('one')
    o.add_argument('--builder', required=True)
    o.add_argument('--build', required=True)
    f = sub.add_parser('diff')
    f.add_argument('a')
    f.add_argument('b')
    f.add_argument('--show', type=int, default=0)
    a = p.parse_args()
    if a.cmd == 'one':
        run_one(a.builder, json.loads(a.build))
    elif a.cmd == 'dump':
        gpus = a.gpus.split(',') if a.gpus else None
        sys.exit(0 if dump(a.builder, a.out, a.matrix, a.jobs, a.only, a.body, gpus) else 1)
    else:
        sys.exit(0 if diff(a.a, a.b, a.show) else 1)


if __name__ == '__main__':
    main()

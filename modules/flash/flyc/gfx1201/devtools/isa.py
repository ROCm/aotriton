# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Final ISA (and LLVM IR) of the gfx1201 kernels over a build matrix, built
through the dispatchers, and a diff of two such dumps.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa.py dump \\
        --kernel fwd --out /tmp/new --matrix full
    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python isa.py dump \\
        --kernel fwd --out /tmp/old --matrix full --flyc <other tree>/modules/flash/flyc
    python isa.py diff /tmp/old /tmp/new [--show 40]

`dump` compiles every build of the matrix through `tuning_<kernel>.plan` (the
knobs the policy ships, plus a build's overrides) and `tuning_<kernel>.builder`,
each in its own process with `FLYDSL_DUMP_IR` on, and keeps `NN_final_isa.s`
as `<out>/<build>.s` and the final LLVM IR (`NN_llvm_ir.ll`), debug metadata
stripped, as `<out>/<build>.ll`. The stage number NN depends on the FlyDSL
release's pass list (22 and 21 on 0.4.2, 17 and 16 on 0.5.4). One tiny launch per build: compiling is the point. `--flyc`
builds another tree's kernels (an older commit's worktree), so two commits
compare build by build. `--jobs` builds run at once, launched round robin on
`--gpus`.

`diff` reports which builds' ISA differ (with `--show`, the first differing
lines) and which builds' IR differ. Identical IR with a different ISA is a
debug-location effect (source lines reach the backend) or a flip: the
toolchain flips some builds between two register allocations from one compile
to the next, so dump the baseline more than once before calling a difference
real.
"""

import argparse
import difflib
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

# The ladders: the forward's and dQ's, and dK/dV's (which adds 320 and 448).
HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)
DKDV_HEAD_DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
# The sequence lengths a build is planned for: long enough that no per-call
# rule for short sequences applies, so each entry is its functional's own build.
PLAN_SEQLEN = 8192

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

# Knob arms off the policy: (head dim, causal_type, overrides). The forward's
# cover each body (narrow 16/32, main 48-256, sharded 384/512).
FWD_KNOB_ARMS = (
    (128, 0, {'strides_constexpr': True}),
    (64, 1, {'strides_constexpr': True}),
    (16, 0, {'strides_constexpr': True}),
    (32, 1, {'strides_constexpr': True}),
    (384, 0, {'strides_constexpr': True}),
    (512, 1, {'strides_constexpr': True}),
    (128, 0, {'unsafe_no_kv_clamp': True}),
    (80, 1, {'unsafe_no_kv_clamp': True}),
    (32, 0, {'unsafe_no_kv_clamp': True}),
    (16, 1, {'unsafe_no_kv_clamp': True}),
    (512, 0, {'unsafe_no_kv_clamp': True}),
    (384, 1, {'unsafe_no_kv_clamp': True}),
    (128, 1, {'fp_mode': 'fast'}),
    (96, 0, {'fp_mode': 'safe'}),
    (16, 0, {'fp_mode': 'fast'}),
    (32, 1, {'fp_mode': 'safe'}),
    (512, 0, {'fp_mode': 'fast'}),
    (384, 1, {'fp_mode': 'safe'}),
    (128, 1, {'lpt_tile_order': False}),
    (16, 1, {'lpt_tile_order': False}),
    (512, 1, {'lpt_tile_order': False}),
    (256, 0, {'kv_addr_hoist': True}),
    (128, 1, {'kv_addr_hoist': False}),
    (160, 1, {'kv_addr_hoist': True}),
    (32, 0, {'kv_addr_hoist': False}),
    (16, 1, {'kv_addr_hoist': False}),
    (384, 0, {'kv_addr_hoist': True}),
    (512, 1, {'kv_addr_hoist': False}),
    (80, 0, {'row_subtiles': 1}),
    (64, 1, {'row_subtiles': 2}),
    (48, 0, {'row_subtiles': 2}),
    (64, 0, {'block_n': 64}),
    (128, 0, {'block_n': 64}),
    (16, 0, {'block_n': 32}),
    (16, 0, {'block_n': 64}),
    (32, 0, {'block_n': 128}),
    (128, 0, {'sched_strategy': ''}),
    (32, 0, {'sched_strategy': 'max-memory-clause'}),
    (16, 1, {'sched_strategy': ''}),
    (512, 0, {'sched_strategy': ''}),
    (16, 0, {'block_m': 64}),
    (32, 1, {'block_m': 256}),
    (384, 0, {'shards': 3}),
    (512, 1, {'shards': 2}),
    (128, 0, {'k_prefetch_dist': 0}),
)
# d_offset builds: (head dim, causal_type, head_dim_v, d_offset, dropout).
FWD_D_OFFSET = (
    (128, 0, 64, 64, False),
    (128, 1, 64, 0, True),
    (32, 0, 16, 16, False),
    (32, 1, 16, 0, True),
    (512, 0, 256, 256, False),
    (384, 1, 128, 256, True),
)

_PF = {'kv_prefetch_dist': 1}
_KT = {'kt_lds_layout': 'transposed'}
DQ_KNOB_ARMS = tuple((hd, ct, ov) for hd in HEAD_DIMS for ov in (_PF, _KT, {**_PF, **_KT}) for ct in (0, 1)) + (
    (128, 1, {'fp_mode': 'fast'}),
    (96, 0, {'fp_mode': 'safe'}),
    (128, 1, {'lpt_tile_order': False}),
    (128, 0, {'kv_addr_hoist': True}),
    (512, 1, {'kv_addr_hoist': False}),
    (512, 0, {'sched_strategy': 'max-memory-clause'}),
    (128, 0, {'tile_fastest_kv_bytes': 0}),
    (512, 1, {'tile_fastest_kv_bytes': -1}),
    (64, 0, {'block_n': 16}),
    (128, 0, {'num_waves': 4}),
    (384, 0, {'shards': 2, 'num_waves': 8}),
    (128, 1, {'shards': 2, 'num_waves': 8}),
)

DKDV_KNOB_ARMS = (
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
    # The team at two Q sub-tiles: the body adds the exchange barrier the
    # original lacked, so this build differs on purpose.
    (192, 0, {'block_m': 32, 'transposed_source': 'derived'}),
    (256, 0, {'num_waves': 8}),
    (320, 0, {'transposed_source': 'tile'}),
    (384, 1, {'contraction_shards': 1}),
    (512, 0, {'contraction_shards': 4}),
    (256, 0, {'contraction_shards': 2}),
    (192, 0, {'split_head_dim': False}),
    (512, 1, {'lpt_tile_order': True}),
    (192, 0, {'q_prefetch_dist': 1}),
    (384, 1, {'q_prefetch_dist': 0, 'waves_per_eu': 0}),
    (128, 0, {'waves_per_eu': 8}),
)

KERNELS = ('fwd', 'dq', 'dkdv')


def build_name(b):
    hd, dtype, ct, bias, drop, pad = b['hd'], b['dtype'], b['causal_type'], b['bias'], b['dropout'], b['padded']
    name = f"{b['kernel']}_hd{hd}_{dtype}_c{ct}_b{int(bias)}_d{int(drop)}_p{int(pad)}"
    if b.get('head_dim_v'):
        name += f"_v{b['head_dim_v']}"
    for k, v in sorted(b.get('overrides', {}).items()):
        name += f'_{k}={v}'
    return name


def matrix(kernel, which):
    """The builds of `kernel`: every feature at every head dim in both dtypes
    ('features'), the knob arms ('knobs'), or both ('full')."""
    dims = DKDV_HEAD_DIMS if kernel == 'dkdv' else HEAD_DIMS
    out = []

    def add(**b):
        out.append(dict(dict(kernel=kernel, dtype='bf16', bias=False, dropout=False, padded=False), **b))

    if which in ('features', 'full'):
        for hd in dims:
            for dtype in ('bf16', 'f16'):
                for _, ct, bias, drop, pad in FEATURES:
                    add(hd=hd, dtype=dtype, causal_type=ct, bias=bias, dropout=drop, padded=pad)
        if kernel == 'dkdv':
            # hd != hd_v: the narrow body at any width.
            add(hd=192, causal_type=0, head_dim_v=128)
            add(hd=128, dtype='f16', causal_type=1, dropout=True, padded=True, head_dim_v=64)
    if which in ('knobs', 'full'):
        if kernel == 'fwd':
            for hd, ct, ov in FWD_KNOB_ARMS:
                add(hd=hd, causal_type=ct, overrides=ov)
            for hd, ct, hdv, off, drop in FWD_D_OFFSET:
                add(hd=hd, causal_type=ct, dropout=drop, head_dim_v=hdv, overrides={'d_offset': off})
        elif kernel == 'dq':
            for hd, ct, ov in DQ_KNOB_ARMS:
                add(hd=hd, causal_type=ct, overrides=ov)
                # Every feature at once on the two A/B arms.
                if ov in (_PF, _KT) and not ct:
                    add(hd=hd, dtype='f16', causal_type=0, bias=True, dropout=True, padded=True, overrides=ov)
        else:
            for hd, ct, ov in DKDV_KNOB_ARMS:
                add(hd=hd, causal_type=ct, overrides=ov)
                add(hd=hd, dtype='f16', causal_type=ct, dropout=True, overrides=ov)
    return out


def run_one(flyc, b):
    """Plan, build and launch build `b` once (the dump happens at compile)."""
    sys.path.insert(0, flyc)
    sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])
    import importlib

    import torch
    from fmha_meta import FmhaInputMetadata

    dispatcher = importlib.import_module(f"tuning_{b['kernel']}")
    hd = b['hd']
    head_dim = hd - 5 if b['padded'] else hd
    hdv = b.get('head_dim_v')
    head_dim_v = hdv if hdv and b['kernel'] == 'fwd' else (hdv - 5 if b['padded'] else hdv) if hdv else head_dim
    meta = FmhaInputMetadata(num_heads=2,
                             block_dmodel=None,
                             head_dim=head_dim,
                             head_dim_v=head_dim_v,
                             dtype_str=b['dtype'],
                             causal_type=b['causal_type'],
                             bias=b['bias'],
                             dropout=b['dropout'])
    # Planned for long sequences (`PLAN_SEQLEN`), whatever length the launch
    # below has. An older tree's `plan` may take no runtime values.
    import inspect
    runtime = dict(max_seqlen_q=PLAN_SEQLEN, max_seqlen_k=PLAN_SEQLEN)
    takes = inspect.signature(dispatcher.plan).parameters
    meta, knobs = dispatcher.plan('gfx1201',
                                  meta,
                                  overrides=b.get('overrides') or None,
                                  **{k: v for k, v in runtime.items() if k in takes})
    fn = dispatcher.builder('gfx1201', meta, knobs)
    dt = torch.bfloat16 if b['dtype'] == 'bf16' else torch.float16
    s = 64

    def tensor(d, width=None):
        # The D pitch must cover ceil8(d): allocate it padded and slice.
        w = -(-max(d, width or d) // 8) * 8
        return torch.randn(1, 2, s, w, device='cuda', dtype=dt)[..., :d]

    kw = dict(seqlen_k=s)
    if b['bias']:
        kw['bias'] = torch.randn(1, 2, s, s, device='cuda', dtype=dt)
    if b['dropout']:
        kw.update(dropout_p=0.2,
                  philox_seed=1,
                  philox_offset1=torch.tensor([3], dtype=torch.int64, device='cuda'),
                  philox_offset2=5)
    lse = torch.zeros(2, s, device='cuda')
    if b['kernel'] == 'fwd':
        q, k = tensor(head_dim), tensor(head_dim)
        v, o = tensor(head_dim_v, head_dim), tensor(head_dim_v)
        fn(q, k, v, o, 1, s, lse=lse, **kw)
    elif b['kernel'] == 'dq':
        q, k, v, do, dq = (tensor(head_dim) for _ in range(5))
        if b['bias']:
            kw['dbias'] = torch.empty_like(kw['bias'])
        fn(q, k, v, do, dq, lse, torch.zeros(2, s, device='cuda'), 1, s, **kw)
    else:
        q, k, dk = tensor(head_dim), tensor(head_dim), tensor(head_dim)
        v, do, dv = tensor(head_dim_v), tensor(head_dim_v), tensor(head_dim_v)
        fn(q, k, v, do, dk, dv, lse, torch.zeros(2, s, device='cuda'), 1, s, **kw)
    torch.cuda.synchronize()


def strip_debug(src, dst):
    """The final LLVM IR without its debug metadata (`!dbg` attachments and `!`
    lines): the locations are source lines, which differ between two files
    even where the IR does not."""
    with open(src) as f, open(dst, 'w') as g:
        for line in f:
            if line.startswith('!'):
                continue
            g.write(re.sub(r', !dbg ![0-9]+', '', line))


def dump(flyc, kernels, out, which, jobs, gpus, only=None):
    os.makedirs(out, exist_ok=True)
    builds = [b for k in kernels for b in matrix(k, which) if only is None or only in build_name(b)]
    procs = []
    failed = []

    def reap(block):
        while procs and (block or len(procs) >= jobs):
            p, name, tmp = procs.pop(0)
            rc = p.wait()
            isa = [os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f.endswith('_final_isa.s')]
            if rc or len(isa) != 1:
                failed.append((name, rc, len(isa)))
            else:
                shutil.copy(isa[0], os.path.join(out, name + '.s'))
                ll = [f for f in os.listdir(os.path.dirname(isa[0])) if f.endswith('_llvm_ir.ll')]
                strip_debug(os.path.join(os.path.dirname(isa[0]), ll[0]), os.path.join(out, name + '.ll'))
            shutil.rmtree(tmp, ignore_errors=True)
            if not block:
                break

    for i, b in enumerate(builds):
        reap(False)
        name = build_name(b)
        tmp = tempfile.mkdtemp(prefix='isa_')
        env = dict(os.environ,
                   FLYDSL_DUMP_IR='1',
                   FLYDSL_DUMP_DIR=tmp,
                   FLYDSL_RUNTIME_ENABLE_CACHE='0',
                   HIP_VISIBLE_DEVICES=gpus[i % len(gpus)])
        log = open(os.path.join(out, name + '.log'), 'w')
        p = subprocess.Popen([sys.executable, __file__, 'one', '--flyc', flyc, '--build', json.dumps(b)],
                             env=env,
                             stdout=log,
                             stderr=subprocess.STDOUT,
                             cwd=flyc)
        procs.append((p, name, tmp))
    reap(True)
    print(f'{len(builds) - len(failed)}/{len(builds)} dumped to {out}')
    for name, rc, n in failed:
        print(f'FAILED {name}: rc={rc} isa_files={n} (see {out}/{name}.log)')
    return not failed


def diff(a, b, show):
    """Compare the dumps in `a` and `b`; true when both hold the same builds
    and every build's ISA is identical. A build present on one side only is
    a failure: a dump that lost builds must not pass as identical."""
    def builds(d):
        return {f[:-2] for f in os.listdir(d) if f.endswith('.s')}
    in_a, in_b = builds(a), builds(b)
    only_a = sorted(in_a - in_b)
    only_b = sorted(in_b - in_a)
    names = sorted(in_a & in_b)
    same = 0
    ir_same = 0
    differ = []
    for n in names:
        ia, ib = os.path.join(a, n + '.ll'), os.path.join(b, n + '.ll')
        ir = os.path.exists(ia) and os.path.exists(ib) and filecmp.cmp(ia, ib, False)
        ir_same += ir
        la = open(os.path.join(a, n + '.s')).read().splitlines()
        lb = open(os.path.join(b, n + '.s')).read().splitlines()
        if la == lb:
            same += 1
            continue
        d = list(difflib.unified_diff(la, lb, lineterm='', n=0))
        nd = sum(1 for x in d if x[:1] in '+-' and x[:3] not in ('+++', '---'))
        differ.append((n, nd, ir, d))
    total = len(in_a | in_b)
    print(f'ISA identical {same}/{total}, IR identical {ir_same}/{total}, '
          f'missing in b {len(only_a)}, missing in a {len(only_b)}')
    for n in only_a:
        print(f'MISSING in b {n}')
    for n in only_b:
        print(f'MISSING in a {n}')
    for n, nd, ir, d in differ:
        print(f'DIFFERENT {n}: {nd} lines, IR {"identical" if ir else "different"}')
        if show:
            for x in d[:show]:
                print('    ' + x)
    return not differ and not only_a and not only_b


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--kernel', default='all', choices=KERNELS + ('all',))
    d.add_argument('--out', required=True)
    d.add_argument('--matrix', default='full', choices=['features', 'knobs', 'full'])
    d.add_argument('--flyc', default=FLYC, help='the modules/flash/flyc directory whose kernels to build')
    d.add_argument('--jobs', type=int, default=8)
    d.add_argument('--gpus', default='0', help='HIP device ids the builds launch on, round robin')
    d.add_argument('--only', default=None, help='builds whose name contains this')
    o = sub.add_parser('one')
    o.add_argument('--flyc', required=True)
    o.add_argument('--build', required=True)
    f = sub.add_parser('diff')
    f.add_argument('a')
    f.add_argument('b')
    f.add_argument('--show', type=int, default=0)
    a = p.parse_args()
    if a.cmd == 'one':
        run_one(a.flyc, json.loads(a.build))
    elif a.cmd == 'dump':
        kernels = KERNELS if a.kernel == 'all' else (a.kernel,)
        flyc = os.path.abspath(a.flyc)
        sys.exit(0 if dump(flyc, kernels, a.out, a.matrix, a.jobs, a.gpus.split(','), a.only) else 1)
    else:
        sys.exit(0 if diff(a.a, a.b, a.show) else 1)


if __name__ == '__main__':
    main()

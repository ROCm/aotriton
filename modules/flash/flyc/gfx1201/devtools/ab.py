# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bit-for-bit A/B of two trees' gfx1201 kernels, built through the dispatchers.

    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python ab.py run \\
        --out /tmp/new --gpus 0,1,2,3
    AOTRITON_FLYDSL_KERNEL_ROOT=<FlyDSL tree> python ab.py run \\
        --out /tmp/old --gpus 0,1,2,3 --flyc <other tree>/modules/flash/flyc
    python ab.py compare /tmp/old /tmp/new

`run` builds every case through `tuning_<kernel>.plan` and `.builder` of the
`--flyc` tree (default: this one), launches it once on inputs that depend only
on the case's name, and saves the outputs, NaN-filled beforehand (slack
columns included, dB's too: its row pitch is ceil8(Sk)), as `<out>/<case>.pt`.
Run both trees with this file, so the inputs match. `compare` reports, per
kernel, how many cases are bit-for-bit equal (NaN payloads included) and which
differ.

The cases: `isa.py`'s build matrix (every head dim of the ladders, each
feature in bf16 and f16, the knob arms), plus, per head dim, bottom-right
causal, a numeric window under the bottom-right diagonal, and a compact
varlen batch (plain, BHSS bias, dropout). Shapes are ragged (Sq 157, Sk 211:
tails and rows without keys), plus tall and wide shapes (whole blocks that
see nothing), with GQA (Hq 4, Hk 2), except under
`strides_constexpr`, whose folded strides are a contiguous BHSD tensor with
Sq == Sk and no GQA; dQ and dK/dV take random LSE and Delta, one LSE row
+inf.

Use it to check a change that must not move numerics (a refactor, a port, a
schedule change claimed exact). The compiled ISA of the two trees may differ;
this compares what the kernels compute.

`--heads H,HK` sets the head counts (default 4,2). `--pack G` and
`--pack_reference G` compare GQA head packing within one tree: every forward
(main body) and dQ case whose planned BLOCK_M B allows it runs packed
(`q_heads_per_block` G at BLOCK_M B) under `--pack`, and unpacked at BLOCK_M
B / G under `--pack_reference`; a case that allows neither runs as planned in
both. Run both with the same `--heads` (a GQA ratio that G divides):

    python ab.py run --out /tmp/pack --heads 16,2 --pack 8 --kernel fwd
    python ab.py run --out /tmp/ref --heads 16,2 --pack_reference 8 --kernel fwd
    python ab.py compare /tmp/ref /tmp/pack
"""

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
FLYC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import isa  # noqa: E402

KERNELS = isa.KERNELS
SQ, SK, H, HK = 157, 211, 4, 2
SEQS = ((61, 97), (157, 13), (1, 211), (40, 40))
WINDOW = (37, 11)
# Tall and wide shapes: whole Q blocks (tall, bottom-right) and KV blocks
# (wide, top-left or a window) that see nothing, past any BLOCK_M or BLOCK_N.
TALL, WIDE = (700, 90), (90, 700)
# `unsafe_no_kv_clamp` promises seqlen_k % BLOCK_N == 0 (`tuning_fwd`); at SK
# the kernel reads rows past K and V, whose contents vary from run to run, so
# its cases take a seqlen_k that is a multiple of every BLOCK_N (<= 128).
NO_CLAMP_SK = 256
# Padded head dims as callers pass them, besides the matrix's rung - 5 (whose
# last vector straddles the head dim): multiples of 8 below the rung (whole
# slack vectors) and of 4 (half a vector), as (head dim, the rung the policy
# pads it to).
PADDED_HEAD_DIMS = ((120, 128), (152, 160), (176, 192), (216, 224), (360, 384), (500, 512))
DKDV_PADDED_HEAD_DIMS = PADDED_HEAD_DIMS + ((300, 320), (440, 448))


def cases(kernels, only=None):
    """Every case of `kernels`: `isa.matrix(kernel, 'full')` plus the extras;
    with `only`, those whose name contains it."""
    out = []
    for kernel in kernels:
        out.extend(isa.matrix(kernel, 'full'))
        dims = isa.DKDV_HEAD_DIMS if kernel == 'dkdv' else isa.HEAD_DIMS
        base = dict(kernel=kernel, dtype='bf16', bias=False, dropout=False, padded=False)
        for hd in dims:
            out.append(dict(base, hd=hd, causal_type=2))
            out.append(dict(base, hd=hd, causal_type=3, window=WINDOW))
            out.append(dict(base, hd=hd, causal_type=0, varlen=True))
            out.append(dict(base, hd=hd, causal_type=0, varlen=True, bias=True))
            out.append(dict(base, hd=hd, causal_type=2, varlen=True, dropout=True))
            out.append(dict(base, hd=hd, causal_type=2, shape=TALL))
            out.append(dict(base, hd=hd, causal_type=3, window=WINDOW, shape=TALL))
            out.append(dict(base, hd=hd, causal_type=1, shape=WIDE))
            out.append(dict(base, hd=hd, causal_type=3, window=WINDOW, shape=WIDE))
        padded = DKDV_PADDED_HEAD_DIMS if kernel == 'dkdv' else PADDED_HEAD_DIMS
        for head_dim, hd in padded:
            pad = dict(base, hd=hd, padded=True, head_dim=head_dim)
            out.append(dict(pad, causal_type=0))
            out.append(dict(pad, causal_type=2))
            out.append(dict(pad, causal_type=3, window=WINDOW))
            out.append(dict(pad, causal_type=0, varlen=True, bias=True))
            out.append(dict(pad, causal_type=2, varlen=True, dropout=True))
            out.append(dict(pad, dtype='f16', causal_type=1, shape=WIDE))
    for b in out:
        if (b.get('overrides') or {}).get('unsafe_no_kv_clamp') and not b.get('shape'):
            b['shape'] = (SQ, NO_CLAMP_SK)
    if only:
        out = [b for b in out if only in case_name(b)]
    return out


def case_name(b):
    name = isa.build_name(b)
    if b.get('head_dim'):
        name += f"_h{b['head_dim']}"
    if b.get('window'):
        name += '_w{}.{}'.format(*b['window'])
    if b.get('varlen'):
        name += '_varlen'
    if b.get('shape'):
        name += '_s{}x{}'.format(*b['shape'])
    return name


def pack_overrides(dispatcher, meta, knobs, given, runtime, g):
    """`(packed, reference)` overrides for GQA head packing at `g` heads, or
    None where a case allows neither (another body, a BLOCK_M too small, a
    pinned geometry, folded strides). Planned both ways, so both runs decide alike."""
    import importlib

    import tuning_fwd as root_fwd

    if 'q_heads_per_block' not in knobs.__dataclass_fields__:
        return None
    given = dict(given or {})
    if given.keys() & {'block_m', 'num_waves', 'q_heads_per_block'}:
        return None
    # A `strides_constexpr` case folds its strides as a contiguous BHSD tensor
    # without GQA (`run_case`), which no packed build takes.
    if given.get('strides_constexpr'):
        return None
    packed = dict(given, block_m=knobs.block_m, q_heads_per_block=g)
    reference = dict(given, block_m=knobs.block_m // g)
    for over in (packed, reference):
        try:
            m, k = dispatcher.plan('gfx1201', meta, overrides=over, **runtime)
            if dispatcher is root_fwd and importlib.import_module('gfx1201.tuning_fwd').body(m, k) != 'main':
                return None
        except (ValueError, AssertionError):
            return None
    return packed, reference


def run_case(b, out, pack=None):
    import torch

    import fmha_utils as fmha
    from fmha_meta import FmhaInputMetadata

    dispatcher = __import__(f"tuning_{b['kernel']}")
    hd = b['hd']
    head_dim = b.get('head_dim') or (hd - 5 if b['padded'] else hd)
    hdv = b.get('head_dim_v')
    head_dim_v = hdv if hdv and b['kernel'] == 'fwd' else (hdv - 5 if b['padded'] else hdv) if hdv else head_dim
    meta = FmhaInputMetadata(num_heads=H,
                             block_dmodel=None,
                             head_dim=head_dim,
                             head_dim_v=head_dim_v,
                             dtype_str=b['dtype'],
                             causal_type=b['causal_type'],
                             bias=b['bias'],
                             dropout=b['dropout'])
    folded = bool((b.get('overrides') or {}).get('strides_constexpr'))
    # The call's runtime values, for the per-call rules.
    if b.get('varlen'):
        plan_q, plan_k = max(a for a, _ in SEQS), max(c for _, c in SEQS)
    else:
        plan_q, plan_k = SQ, SQ if folded else SK
    # A causal type fixes its window bounds (`plan` fills them); a window case
    # has its own. An older tree's `plan` may take fewer values (`--flyc`).
    runtime = dict(max_seqlen_q=plan_q, max_seqlen_k=plan_k)
    if b.get('window'):
        runtime.update(window_left=b['window'][0], window_right=b['window'][1])
    takes = inspect.signature(dispatcher.plan).parameters
    runtime = {k: v for k, v in runtime.items() if k in takes}
    plan_meta = meta
    meta, knobs = dispatcher.plan('gfx1201',
                                  meta,
                                  overrides=b.get('overrides') or None,
                                  **runtime)
    if pack is not None and b['kernel'] != 'dkdv':
        g, reference = pack
        over = pack_overrides(dispatcher, plan_meta, knobs, b.get('overrides'), runtime, g)
        if over is not None:
            meta, knobs = dispatcher.plan('gfx1201', plan_meta, overrides=over[1 if reference else 0], **runtime)
    fn = dispatcher.builder('gfx1201', meta, knobs)
    dt = torch.bfloat16 if b['dtype'] == 'bf16' else torch.float16
    hk = H if folded else HK
    gen = torch.Generator(device='cuda')
    gen.manual_seed(int(hashlib.sha256(case_name(b).encode()).hexdigest()[:15], 16))

    def randn(*shape, dtype=dt):
        return torch.randn(*shape, device='cuda', dtype=dtype, generator=gen)

    if b.get('varlen'):
        lq = [a for a, _ in SEQS]
        lk = [c for _, c in SEQS]
        cu_q = [0]
        cu_k = [0]
        for a, c in SEQS:
            cu_q.append(cu_q[-1] + a)
            cu_k.append(cu_k[-1] + c)
        varlen = fmha.varlen_compact(torch.tensor(cu_q, device='cuda', dtype=torch.int32),
                                     torch.tensor(cu_k, device='cuda', dtype=torch.int32),
                                     max(lq),
                                     max(lk),
                                     lse_tokens=sum(lq))
        batch, nseq, sq_t, sk_t, mq, mk = 1, len(SEQS), cu_q[-1], cu_k[-1], max(lq), max(lk)
        kw = dict(num_seqlens=nseq, varlen=varlen)
        z = nseq
    else:
        sq, sk = b.get('shape') or (SQ, SK)
        batch, sq_t, sk_t, mq, mk = 2, sq, sk, sq, sk
        if folded:
            sk_t = mk = SQ
        kw = dict(varlen=fmha.varlen_dense(principal_diagonal=fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT)
                  if b.get('window') else None)
        z = batch
    kw['seqlen_k'] = mk
    if b.get('window'):
        kw['window'] = tuple(b['window'])

    def tensor(heads, rows, d, width=None):
        # The D pitch covers ceil8(d): allocate it padded and slice.
        w = max(d, width or d) if folded else -(-max(d, width or d) // 8) * 8
        return randn(batch, heads, rows, w)[..., :d]

    def nan_like(heads, rows, d):
        w = d if folded else -(-d // 8) * 8
        return torch.full((batch, heads, rows, w), float('nan'), device='cuda', dtype=dt)

    def score(src):
        # A bias or dB row pitch covers ceil8(max_seqlen_k) (the 8xD contract,
        # `host._check_score_pitch`), the slack NaN.
        full = torch.full((z, H, mq, -(-mk // 8) * 8), float('nan'), device='cuda', dtype=dt)
        full[..., :mk] = src
        return full

    if b['bias']:
        kw['bias'] = score(randn(z, H, mq, mk))[..., :mk]
    if b['dropout']:
        kw.update(dropout_p=0.2,
                  philox_seed=0x123456789ABCDEF0,
                  philox_offset1=torch.tensor([1000], dtype=torch.int64, device='cuda'),
                  philox_offset2=77)
    saved = {}
    if b['kernel'] == 'fwd':
        # A V/O window (`d_offset`) is `head_dim_v` columns of head_dim-wide V
        # and O; O outside it is not the kernel's, and stays NaN.
        q, k, v = tensor(H, sq_t, head_dim), tensor(hk, sk_t, head_dim), tensor(hk, sk_t, head_dim)
        o = nan_like(H, sq_t, head_dim)
        lse = torch.full((batch * H, sq_t), float('nan'), device='cuda')
        fn(q, k, v, o[..., :head_dim], batch, mq, lse=lse, **kw)
        saved.update(o=o, lse=lse)
    else:
        lse = randn(batch * H, sq_t, dtype=torch.float32) * 0.5 + 4.0
        lse[0, 3] = float('inf')
        delta = randn(batch * H, sq_t, dtype=torch.float32)
        q, do = tensor(H, sq_t, head_dim), tensor(H, sq_t, head_dim_v)
        k, v = tensor(hk, sk_t, head_dim), tensor(hk, sk_t, head_dim_v)
        if b['kernel'] == 'dq':
            dq = nan_like(H, sq_t, head_dim)
            if b['bias']:
                saved['dbias'] = score(float('nan'))
                kw['dbias'] = saved['dbias'][..., :mk]
            fn(q, k, v, do, dq[..., :head_dim], lse, delta, batch, mq, **kw)
            saved['dq'] = dq
        else:
            dk = nan_like(hk, sk_t, head_dim)
            dv = nan_like(hk, sk_t, head_dim_v)
            fn(q, k, v, do, dk[..., :head_dim], dv[..., :head_dim_v], lse, delta, batch, mq, **kw)
            saved.update(dk=dk, dv=dv)
    torch.cuda.synchronize()
    torch.save({n: t.cpu() for n, t in saved.items()}, os.path.join(out, case_name(b) + '.pt'))


def worker(flyc, out, kernels, shard, nshards, heads, pack, only):
    global H, HK
    H, HK = heads
    sys.path.insert(0, flyc)
    sys.path.append(os.environ['AOTRITON_FLYDSL_KERNEL_ROOT'])
    os.environ['FLYDSL_RUNTIME_ENABLE_CACHE'] = '0'
    failed = 0
    for i, b in enumerate(cases(kernels, only)):
        if i % nshards != shard:
            continue
        print(case_name(b), flush=True)
        try:
            run_case(b, out, pack)
        except Exception:
            failed += 1
            print(f'FAILED {case_name(b)}', flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)


def run(flyc, out, kernels, gpus, per_gpu, heads, pack, only):
    os.makedirs(out, exist_ok=True)
    jobs = len(gpus) * per_gpu
    procs = []
    for s in range(jobs):
        env = dict(os.environ, HIP_VISIBLE_DEVICES=gpus[s % len(gpus)])
        log = open(os.path.join(out, f'worker{s}.log'), 'w')
        cmd = [sys.executable, __file__, 'worker', '--flyc', flyc, '--out', out,
               '--kernels', json.dumps(kernels), '--shard', str(s), '--nshards', str(jobs),
               '--heads', ','.join(map(str, heads)), '--pack', json.dumps(pack), '--only', only or '']
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=flyc))
    rcs = [p.wait() for p in procs]
    n = len(cases(kernels, only))
    done = sum(1 for f in os.listdir(out) if f.endswith('.pt'))
    print(f'{done}/{n} cases saved to {out}' + ('' if not any(rcs) else ' (failures: see worker*.log)'))
    return not any(rcs)


def compare(a, b):
    import torch

    names = sorted(f[:-3] for f in os.listdir(a) if f.endswith('.pt'))
    counts = {}
    differ = []
    for n in names:
        kernel = n.split('_')[0]
        same, total = counts.get(kernel, (0, 0))
        pb = os.path.join(b, n + '.pt')
        ok = os.path.exists(pb)
        if ok:
            ta, tb = torch.load(os.path.join(a, n + '.pt')), torch.load(pb)
            ok = ta.keys() == tb.keys()
            for key in ta if ok else ():
                x, y = ta[key], tb[key]
                bits = {2: torch.int16, 4: torch.int32}[x.element_size()]
                if x.shape != y.shape or not torch.equal(x.view(bits), y.view(bits)):
                    ok = False
        counts[kernel] = (same + ok, total + 1)
        if not ok:
            differ.append(n)
    for kernel, (same, total) in sorted(counts.items()):
        print(f'{kernel}: {same}/{total} bit-for-bit')
    for n in differ:
        print(f'DIFFERENT {n}')
    missing = sorted(set(f[:-3] for f in os.listdir(b) if f.endswith('.pt')) - set(names))
    for n in missing:
        print(f'ONLY IN {b}: {n}')
    return not differ and not missing


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--out', required=True)
    r.add_argument('--kernel', default='all', choices=KERNELS + ('all',))
    r.add_argument('--flyc', default=FLYC, help='the modules/flash/flyc directory whose kernels to build')
    r.add_argument('--gpus', default='0', help='HIP device ids, one worker set per id')
    r.add_argument('--per_gpu', type=int, default=4, help='worker processes per GPU')
    r.add_argument('--heads', default=f'{H},{HK}', help='H,HK: query and KV head counts')
    r.add_argument('--pack', type=int, default=None, help='GQA head packing: G query heads per block')
    r.add_argument('--pack_reference',
                   type=int,
                   default=None,
                   help='the unpacked reference of --pack G: BLOCK_M / G rows, one head')
    r.add_argument('--only', default=None, help='the cases whose name contains this (`_p1`: padded)')
    w = sub.add_parser('worker')
    w.add_argument('--flyc', required=True)
    w.add_argument('--out', required=True)
    w.add_argument('--kernels', required=True)
    w.add_argument('--shard', type=int, required=True)
    w.add_argument('--nshards', type=int, required=True)
    w.add_argument('--heads', required=True)
    w.add_argument('--pack', required=True)
    w.add_argument('--only', default='')
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    a = p.parse_args()
    if a.cmd == 'worker':
        pack = json.loads(a.pack)
        worker(a.flyc,
               a.out,
               json.loads(a.kernels),
               a.shard,
               a.nshards,
               tuple(int(x) for x in a.heads.split(',')),
               tuple(pack) if pack else None,
               a.only or None)
    elif a.cmd == 'run':
        kernels = list(KERNELS if a.kernel == 'all' else (a.kernel,))
        if a.pack and a.pack_reference:
            sys.exit('--pack and --pack_reference are the two runs of one comparison: give one')
        pack = (a.pack, False) if a.pack else (a.pack_reference, True) if a.pack_reference else None
        heads = tuple(int(x) for x in a.heads.split(','))
        sys.exit(0 if run(os.path.abspath(a.flyc),
                          a.out,
                          kernels,
                          a.gpus.split(','),
                          a.per_gpu,
                          heads,
                          pack,
                          a.only) else 1)
    else:
        sys.exit(0 if compare(a.a, a.b) else 1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One group of the gfx1201 flyc coverage sweep, in one process. Run by `coverage_sweep.py`.

A group is `(kernel, head_dim, dtype, mask, feature)`; see `coverage_space`.
The kernel is `fwd`, `dq` or `dkdv`, each timed alone. This process builds the
group's candidates (`candidates`: the policy, optionally an earlier tree's
policy as `before`, then a few pinned alternatives), then serves one pass.
A candidate is planned per cell with the cell's runtime values, so the
tuning module's per-call rules (`variants`) pick its build there, as AOT's
selector would; records carry the cell's knobs and `build` id.

- `compile`: build every distinct build the candidates plan over the grid
  with `FLYDSL_COMPILE_ONLY=1` (set by the driver) so the JIT disk cache is
  warm before anything is timed.
- `check`: every `(layout, sq, sk)` cell, dense and packed varlen, against an
  fp32 torch reference; one record per (cell, candidate).
- `time`: every dense cell at fixed FLOPs, candidates interleaved with
  alternating order; one record per (cell, candidate). The long cells
  (`coverage_space.LONG_CELLS`) time the policy (and `before`) only.

**Fault protocol** (gfx950's, `gfx950/devtools/coverage_worker.py`). Before
each GPU launch whose fault would kill the process it prints `@@BEGIN <json
key>` and after the synchronize `@@END`, both flushed. Before building a
candidate it prints `@@COMPILE <build id>` and after `@@COMPILED`. The driver
attributes a crash to the last unmatched marker, writes the FAULT (or
BUILD_ERROR) record itself, and restarts this worker, which skips every key
already recorded.

Environment: `AOTRITON_FLYDSL_KERNEL_ROOT`, `FLYDSL_EXTRA_SOURCE_DIRS` (the JIT
cache key), `ROCM_PATH`; see `coverage_sweep.py`.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
import weakref
from dataclasses import asdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FLYC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_FLYC))
_KERNEL_ROOT = os.environ.get("AOTRITON_FLYDSL_KERNEL_ROOT")
if not _KERNEL_ROOT:
    sys.exit("AOTRITON_FLYDSL_KERNEL_ROOT is unset")
sys.path.append(_KERNEL_ROOT)

import torch  # noqa: E402

import coverage_space as space  # noqa: E402
import fmha_utils as fmha  # noqa: E402
import tuning_dkdv  # noqa: E402
import tuning_dq  # noqa: E402
import tuning_fwd  # noqa: E402
from fmha_meta import CAUSAL_BOTTOM_RIGHT, CAUSAL_NONE, CAUSAL_WINDOW, FmhaInputMetadata  # noqa: E402

ARCH = "gfx1201"
DISPATCHER = {"fwd": tuning_fwd, "dq": tuning_dq, "dkdv": tuning_dkdv}

TORCH_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}

# Correctness pass shape; every build serves any head count (strides are run
# time, `num_heads` is read only under `strides_constexpr`), so all builds are
# compiled for one head. A GQA group (`gqa` query heads per KV head) checks two
# KV heads, `2 * gqa` query heads.
CHECK_BATCH = 2
CHECK_HEADS = 2
BUILD_HEADS = 1


def check_heads(group):
    return 2 * space.gqa_of(group) if space.gqa_of(group) > 1 else CHECK_HEADS

# Tolerances, gfx950's sweep's (from the JIT tests):
#   forward O    1.5e-2 absolute, scaled by max(1, max|ref|)
#   forward LSE  1e-2 absolute on live rows
#   backward     max|err| <= 2e-2 * max|ref| per gradient, floored at 1e-3 of
#                the cell's largest gradient (`bwd_tolerance`)
FWD_O_TOL = 1.5e-2
FWD_LSE_TOL = 1e-2
BWD_TOL = 2e-2
BWD_FLOOR = 1e-3

# Fixed-FLOPs timing, gfx950's policy: B*H*live_pairs == 4*8*4096*4096 at
# H=16, B capped below. gfx1201 has 32 GiB: the inputs get 12 of it, and H
# halves (recorded per cell) where one batch entry alone would not fit.
REF_WORK = 4 * 8 * 4096 * 4096
TIME_HEADS = 16
MAX_BATCH = 65535
TIME_MEM_CAP = 12 * 2**30
TIME_ROUNDS = 7
TIME_SAMPLE_SECONDS = 2e-3
TIME_MAX_PER_SAMPLE = 100
# Keep every tensor below 2**31 elements, so no 32-bit offset question can
# turn a timing into a fault; it binds only where the memory cap nearly does.
INT32_ELEMS = 2**31

OUT = None  # records file
KERNEL = None  # the group's kernel


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------


def marker(tag, payload=""):
    sys.stdout.write(f"@@{tag} {payload}\n")
    sys.stdout.flush()


def emit(rec):
    rec.setdefault("ts", time.time())
    space.append_record(OUT, rec)


def base_record(group, layout, sq, sk, candidate, pass_name):
    return dict(group,
                layout=layout,
                sq=sq,
                sk=sk,
                candidate=candidate,
                **{"pass": pass_name})


def _short(e):
    s = f"{type(e).__name__}: {e}"
    return s if len(s) < 2000 else s[:2000] + "..."


# ---------------------------------------------------------------------------
# Compiled-kernel statistics, read off the JIT artifact (no extra launch)
# ---------------------------------------------------------------------------

_META_RE = re.compile(r"gpu\.kernel_metadata<\"([^\"]+)\".*?metadata = \{([^}]*)\}", re.S)
_STAT_KEYS = ("vgpr_count",
              "sgpr_count",
              "vgpr_spill_count",
              "sgpr_spill_count",
              "group_segment_fixed_size",
              "private_segment_fixed_size")


def compiled_stats(fn):
    """Register/LDS/scratch numbers of `fn`'s compiled kernel, or None before its first launch.

    gfx1201's launchers keep their compiled artifact in a per-launcher cache
    in the `_launch` closure (`host.make_*_launch`, `fmha.new_compiled_cache`).
    """
    for cell in fn.__closure__ or ():
        try:
            obj = cell.cell_contents
        except ValueError:
            continue
        if not isinstance(obj, (dict, weakref.WeakKeyDictionary)):
            continue
        for cf in list(obj.values()):
            text = getattr(getattr(cf, "_keepalive", None), "_ir_text", None)
            if not text:
                continue
            m = _META_RE.search(text)
            if not m:
                continue
            stats = {}
            for item in m.group(2).split(","):
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                k = k.strip()
                if k in _STAT_KEYS:
                    try:
                        stats[k] = int(v.split(":")[0].strip())
                    except ValueError:
                        pass
            return stats
    return None


# ---------------------------------------------------------------------------
# Masks and the fp32 reference
# ---------------------------------------------------------------------------


def window_args(mask):
    """`(window or None, varlen principal-diagonal word)` for the kernel call."""
    spec = space.MASK_SPEC[mask]
    w = spec["window"]
    if w is not None:
        w = tuple(fmha.WINDOW_TOPLEFT if x == "TL" else fmha.WINDOW_BOTRIGHT if x == "BR" else x for x in w)
    pd = fmha.VARLEN_PRINCIPAL_DIAGONAL_BOTTOM_RIGHT if spec["principal_br"] else fmha.VARLEN_PRINCIPAL_DIAGONAL_TOP_LEFT
    return w, pd


def attn_keep(mask, rows, sq, sk, device):
    """`[len(rows), sk]` attention keep mask of one sequence (A-2 predicate)."""
    i = rows.view(-1, 1)
    j = torch.arange(sk, device=device).view(1, -1)
    d = sk - sq
    if mask == "none":
        return torch.ones(len(rows), sk, dtype=torch.bool, device=device)
    if mask == "causal_br":
        return j <= i + d
    if space.window_left(mask) is not None:
        return (j >= i + d - space.window_left(mask)) & (j <= i + d)
    raise ValueError(mask)


def reference(q, k, v, do, mask, bias, scale, need_bwd):
    """fp32 attention forward (+ backward) of one sequence, all heads, chunked over rows.

    q/do `[H, sq, D]`, k/v `[H, sk, D]`, bias `[H, sq, sk]` or None. Returns
    (o, lse, dq, dk, dv, ds) in fp32; lse is +inf on rows with no live key, the
    forward's contract; ds (dB) only with a bias. Gradients are None unless
    `need_bwd`. Written out (not autograd) so it can be chunked:
    `delta = rowsum(dO * O)`, `dS = P * (dO V^T - delta)`, `dQ = dS K * scale`,
    `dK = dS^T Q * scale`, `dV = P^T dO`; dB is dS.
    """
    H, sq, D = q.shape
    sk = k.shape[1]
    dev = q.device
    qf, kf, vf = q.float(), k.float(), v.float()
    dof = do.float() if need_bwd else None
    o = torch.empty(H, sq, v.shape[2], device=dev)
    lse = torch.empty(H, sq, device=dev)
    dq = torch.empty(H, sq, D, device=dev) if need_bwd else None
    dk = torch.zeros(H, sk, D, device=dev) if need_bwd else None
    dv = torch.zeros(H, sk, v.shape[2], device=dev) if need_bwd else None
    dsb = torch.empty(H, sq, sk, device=dev) if need_bwd and bias is not None else None
    chunk = max(1, int(2**26 // max(1, H * sk)))
    for r0 in range(0, sq, chunk):
        r1 = min(sq, r0 + chunk)
        rows = torch.arange(r0, r1, device=dev)
        s = torch.einsum("hqd,hkd->hqk", qf[:, r0:r1], kf) * scale
        if bias is not None:
            s = s + bias[:, r0:r1].float()
        am = attn_keep(mask, rows, sq, sk, dev)
        s = s.masked_fill(~am.unsqueeze(0), float("-inf"))
        lse_c = torch.logsumexp(s, dim=-1)
        dead = torch.isinf(lse_c)
        p = torch.exp(s - torch.where(dead, torch.zeros_like(lse_c), lse_c).unsqueeze(-1))
        p = torch.where(dead.unsqueeze(-1), torch.zeros_like(p), p)
        del s
        o_c = torch.einsum("hqk,hkd->hqd", p, vf)
        o[:, r0:r1] = o_c
        lse[:, r0:r1] = torch.where(dead, torch.full_like(lse_c, float("inf")), lse_c)
        if need_bwd:
            do_c = dof[:, r0:r1]
            dp = torch.einsum("hqd,hkd->hqk", do_c, vf)
            # delta from O rounded to the input dtype: the backward is handed
            # that O, so this is the gradient the kernels are asked for.
            delta = (do_c * o_c.to(q.dtype).float()).sum(-1, keepdim=True)
            ds = p * (dp - delta)
            dq[:, r0:r1] = torch.einsum("hqk,hkd->hqd", ds, kf) * scale
            dk += torch.einsum("hqk,hqd->hkd", ds, qf[:, r0:r1]) * scale
            dv += torch.einsum("hqk,hqd->hkd", p, do_c)
            if dsb is not None:
                dsb[:, r0:r1] = ds
            del dp, ds
        del p
    return o, lse, dq, dk, dv, dsb


def padded(shape, d, dtype, device="cuda", fill=None):
    """A `[..., :d]` view of a ceil8(d)-wide allocation: the 8xD input contract.

    Also the bias and dB: gfx1201 wants a row pitch of at least ceil8(Sk)
    (`host._check_score_pitch`), and this is that minimum pitch.
    """
    dp = (d + 7) // 8 * 8
    if fill is None:
        t = torch.randn(*shape, dp, device=device, dtype=dtype)
    else:
        t = torch.full((*shape, dp), fill, device=device, dtype=dtype)
    return t[..., :d]


def like(t, fill=0.0):
    """`padded` with `t`'s shape and dtype: keeps the 8xD pitch `*_like` would drop."""
    return padded(t.shape[:-1], t.shape[-1], t.dtype, fill=fill)


# ---------------------------------------------------------------------------
# Problems: one cell's inputs, in either layout
# ---------------------------------------------------------------------------


def varlen_seqs(sq, sk):
    """Four ragged sequences whose maxima are exactly (sq, sk)."""
    return [(sq, sk),
            ((sq + 1) // 2, sk),
            (sq, max(1, (sk + 2) // 3)),
            (max(1, sq // 3), max(1, sk // 2))]


class Problem:
    """One cell's tensors and its launch-time arguments.

    `segments` is `(batch, q_row0, sq, k_row0, sk, seq_idx)` per sequence, so
    the reference loop is the same for both layouts.
    """

    def __init__(self, group, layout, sq, sk, heads, batch, need_bwd, seed):
        torch.manual_seed(seed)
        self.group = group
        self.layout = layout
        self.sq, self.sk = sq, sk
        self.H = heads
        # K and V carry one head per GQA group of `gqa` query heads.
        self.Hk = heads // space.gqa_of(group)
        hd = group["hd"]
        dt = TORCH_DTYPE[group["dtype"]]
        self.dt = dt
        self.scale = 1.0 / math.sqrt(hd)
        self.window, pdiag = window_args(group["mask"])
        if layout == "dense":
            self.B = batch
            self.segments = [(b, 0, sq, 0, sk, b) for b in range(batch)]
            Tq, Tk = sq, sk
            self.varlen = fmha.varlen_dense(principal_diagonal=pdiag)
            self.num_seqlens = 0
            self.cu_q = None
        else:
            seqs = varlen_seqs(sq, sk)
            cq, ck = [0], [0]
            for a, b in seqs:
                cq.append(cq[-1] + a)
                ck.append(ck[-1] + b)
            self.B = 1
            self.segments = [(0, cq[z], a, ck[z], b, z) for z, (a, b) in enumerate(seqs)]
            Tq, Tk = cq[-1], ck[-1]
            self.cu_q = torch.tensor(cq, device="cuda", dtype=torch.int32)
            self.cu_k = torch.tensor(ck, device="cuda", dtype=torch.int32)
            self.varlen = dict(bits=fmha.varlen_bits(fmha.VARLEN_COMPACT_SIDE,
                                                     fmha.VARLEN_COMPACT_SIDE,
                                                     principal_diagonal=pdiag),
                               seqinfo_q0=self.cu_q,
                               seqinfo_q1=None,
                               seqinfo_k0=self.cu_k,
                               seqinfo_k1=None,
                               max_seqlen_q=sq,
                               max_seqlen_k=sk,
                               lse_tokens=None)
            self.num_seqlens = len(seqs)
        self.Tq, self.Tk = Tq, Tk
        B, H = self.B, heads
        self.q = padded((B, H, Tq), hd, dt)
        self.k = padded((B, self.Hk, Tk), hd, dt)
        self.v = padded((B, self.Hk, Tk), hd, dt)
        self.do = padded((B, H, Tq), hd, dt) if need_bwd else None
        # The varlen bias contract (BHSS): sequence z owns slot z of a
        # `(num_seqs, H, max_seqlen_q, max_seqlen_k)` bias and reads its
        # top-left `seqlen_q[z] x seqlen_k[z]` corner. Random per slot, so a
        # kernel reading another sequence's slot is WRONG rather than lucky.
        # Row pitch ceil8(max_seqlen_k), the minimum gfx1201 takes.
        if group["feature"] == "bias":
            self.bias = padded((len(self.segments), H, sq), sk, dt)
        else:
            self.bias = None

    def kw(self):
        """Keyword arguments common to every kernel of this cell."""
        kw = dict(scale=self.scale, varlen=self.varlen, num_seqlens=self.num_seqlens)
        if self.window is not None:
            kw["window"] = self.window
        if self.bias is not None:
            kw["bias"] = self.bias
        return kw

    def reference(self, need_bwd):
        """Per-layout fp32 references, assembled in the kernels' tensor layout."""
        B, H, hd = self.B, self.H, self.group["hd"]
        mask = self.group["mask"]
        self.ref_o = torch.zeros(B, H, self.Tq, hd, device="cuda")
        self.ref_lse = torch.zeros(B, H, self.Tq, device="cuda")
        if need_bwd:
            self.ref_dq = torch.zeros(B, H, self.Tq, hd, device="cuda")
            self.ref_dk = torch.zeros(B, self.Hk, self.Tk, hd, device="cuda")
            self.ref_dv = torch.zeros(B, self.Hk, self.Tk, hd, device="cuda")
            if self.bias is not None:
                self.ref_db = torch.zeros(len(self.segments), H, self.sq, self.sk, device="cuda")
                # dB is written in each slot's top-left seqlen_q[z] x
                # seqlen_k[z] corner only; the rest of a varlen slot is not the
                # kernel's to write.
                self.db_live = torch.zeros(len(self.segments), 1, self.sq, self.sk, dtype=torch.bool, device="cuda")
        self.ref_live = torch.zeros(B, H, self.Tq, dtype=torch.bool, device="cuda")
        for b, q0, sq, k0, sk, z in self.segments:
            qs, ks = slice(q0, q0 + sq), slice(k0, k0 + sk)
            bias = self.bias[z, :, 0:sq, 0:sk] if self.bias is not None else None
            g = H // self.Hk
            o, lse, dq, dk, dv, ds = reference(self.q[b, :, qs],
                                               self.k[b, :, ks].repeat_interleave(g, 0),
                                               self.v[b, :, ks].repeat_interleave(g, 0),
                                               self.do[b, :, qs] if need_bwd else None,
                                               mask,
                                               bias,
                                               self.scale,
                                               need_bwd)
            self.ref_o[b, :, qs] = o
            self.ref_lse[b, :, qs] = lse
            self.ref_live[b, :, qs] = torch.isfinite(lse)
            if need_bwd:
                self.ref_dq[b, :, qs] = dq
                # A KV head's gradient sums its group's query heads.
                self.ref_dk[b, :, ks] = dk.view(self.Hk, g, *dk.shape[1:]).sum(1)
                self.ref_dv[b, :, ks] = dv.view(self.Hk, g, *dv.shape[1:]).sum(1)
                if ds is not None:
                    self.ref_db[z, :, 0:sq, 0:sk] = ds
                    self.db_live[z, :, 0:sq, 0:sk] = True

    def lse_shape(self):
        return (self.B * self.H, self.Tq)


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def group_meta(group, heads=BUILD_HEADS):
    """The group's JIT metadata: the tile is left to `plan`."""
    spec = space.MASK_SPEC[group["mask"]]
    if spec["window_build"]:
        causal_type = CAUSAL_WINDOW
    else:
        causal_type = CAUSAL_BOTTOM_RIGHT if spec["causal"] else CAUSAL_NONE
    return FmhaInputMetadata(num_heads=heads,
                             block_dmodel=None,
                             head_dim=group["hd"],
                             causal_type=causal_type,
                             bias=group["feature"] == "bias",
                             dropout=False,
                             dtype_str=space.DTYPE_STR[group["dtype"]])


def runtime_values(group, sq, sk):
    """The call's runtime values (`tuning_*.plan`'s keywords) at one cell: the
    per-call rules read the maximum sequence lengths, the window bounds the
    kernel receives (a causal mask's sentinels, a window's numbers) and the
    GQA ratio."""
    window, _ = window_args(group["mask"])
    wl, wr = window if window is not None else (0, 0)
    return dict(max_seqlen_q=sq, max_seqlen_k=sk, window_left=wl, window_right=wr, gqa_group=space.gqa_of(group))


class Build:
    """One compiled build, shared by every candidate and cell that plans it."""

    def __init__(self, meta, knobs):
        self.meta = meta
        self.knobs = knobs
        self.key = json.dumps(asdict(knobs), sort_keys=True)
        self.build_id = "b" + hashlib.sha1(self.key.encode()).hexdigest()[:10]
        self.fn = None
        self.build_error = None
        self.stats = None


class Candidate:
    """The policy's build at each cell (`policy`: its per-call rules applied),
    the policy with a few knobs pinned (an alternative), or a fixed knob set
    (`before`: the build an earlier tree's policy chose, every knob pinned).

    Planned per cell, through the dispatcher with the cell's runtime values, so
    a candidate may be several builds over the grid; `at(sq, sk)` gives the
    cell's `Build`, or `(status, error)` when the plan refuses.
    """

    def __init__(self, name, group, overrides=None):
        self.name = name
        self.group = group
        self.overrides = overrides
        self.meta = group_meta(group)
        self.cells = {}

    def at(self, sq, sk):
        if (sq, sk) not in self.cells:
            disp = DISPATCHER[self.group["kernel"]]
            try:
                m, kn = disp.plan(ARCH, self.meta, overrides=self.overrides or None, **runtime_values(self.group, sq, sk))
            except (ValueError, NotImplementedError, TypeError, AssertionError) as e:
                self.cells[(sq, sk)] = ("REFUSED", _short(e))
            else:
                b = Build(m, kn)
                self.cells[(sq, sk)] = BUILDS.setdefault(b.key, b)
        return self.cells[(sq, sk)]


# Every build planned so far, by knob set: candidates that plan the same build
# share its compiled function.
BUILDS = {}


def alternatives(kernel, knobs, causal, gqa=1):
    """`[(name, overrides)]`: the pinned alternatives to the policy's build.

    A GQA group (`gqa` > 1) of the forward or dQ takes GQA head packing instead:
    `unpacked` (`q_heads_per_block` 1, the policy before its packing rules),
    `pack<g>` (`q_heads_per_block` g, for every power of two g dividing the
    ratio; BLOCK_M from the per-call rules), and for the forward
    `pack<g>_bm<B>` at the per-functional BLOCK_M B too, which the short-Q
    rules shrink for one head.

    Bounded on purpose (at most four per group): the levers a short sequence
    plausibly wants, each one step from the policy, both ways where a step
    exists. Builds that turn out identical to an earlier one are SKIPPED.

    - forward: BLOCK_M halved and quartered (more, shorter workgroups; the
      main body's wave count is BLOCK_M / 16), BLOCK_N halved (not below 32)
      and doubled, non-causal only
      (a shorter or longer KV tile; padding at short Sk against per-tile
      cost);
    - dQ: the wave count halved and quartered (BLOCK_M follows: 16 * waves /
      shards), and the other BLOCK_N (16 <-> 32);
    - dK/dV: the wave count halved and quartered (the KV rows per workgroup
      follow), in whole teams, and the other Q staging block (16 <-> 32).
    """
    out = []
    if gqa > 1 and kernel in ("fwd", "dq"):
        # The policy without packing: where the per-call rules pack, the
        # build before them (the same BLOCK_M rules, one head per block).
        out.append(("unpacked", dict(q_heads_per_block=1)))
        for g in (2, 4, 8, 16):
            if g <= gqa and gqa % g == 0:
                out.append((f"pack{g}", dict(q_heads_per_block=g)))
                if kernel == "fwd":
                    out.append((f"pack{g}_bm{knobs.block_m}", dict(q_heads_per_block=g, block_m=knobs.block_m)))
        return out
    if kernel == "fwd":
        for f, name in ((2, "bm_half"), (4, "bm_quarter")):
            bm = knobs.block_m // f
            if bm >= 16 and bm % 16 == 0:
                out.append((name, dict(block_m=bm)))
        # BLOCK_N 16 builds nowhere (the bodies assert 32 and up), and a
        # causal or window build only at 32.
        if not causal and knobs.block_n // 2 >= 32:
            out.append(("bn_half", dict(block_n=knobs.block_n // 2)))
        if not causal and knobs.block_n * 2 <= 128:
            out.append(("bn_double", dict(block_n=knobs.block_n * 2)))
    elif kernel == "dq":
        for f, name in ((2, "nw_half"), (4, "nw_quarter")):
            nw = knobs.num_waves // f
            if nw >= knobs.shards and nw % knobs.shards == 0:
                out.append((name, dict(num_waves=nw)))
        bn = 16 if knobs.block_n == 32 else 32
        out.append((f"bn{bn}", dict(block_n=bn)))
    else:
        team = 2 * knobs.contraction_shards if knobs.split_head_dim else 1
        for f, name in ((2, "nw_half"), (4, "nw_quarter")):
            nw = knobs.num_waves // f
            if nw >= team and nw % team == 0:
                out.append((name, dict(num_waves=nw)))
        bm = 16 if knobs.block_m == 32 else 32
        out.append((f"bm{bm}", dict(block_m=bm)))
    return out



def candidates(group, with_alternatives=True, before=None):
    """The policy, the `before` knob set if given, then the alternatives to the
    policy's per-functional build (`alternatives`; each pins its knobs at every
    cell, the per-call rules still deciding the others)."""
    kernel = group["kernel"]
    out = [Candidate("policy", group)]
    if before is not None:
        out.append(Candidate("before", group, before))
    if not with_alternatives:
        return out
    try:
        _, pknobs = importlib.import_module(f"gfx1201.tuning_{kernel}").entry_plan(group_meta(group))
    except (ValueError, NotImplementedError, TypeError, AssertionError):
        return out
    for name, over in alternatives(kernel, pknobs, space.MASK_SPEC[group["mask"]]["causal"], space.gqa_of(group)):
        out.append(Candidate(name, group, over))
    return out


def cell_builds(cands, sq, sk):
    """`{candidate name: Build or (status, error)}` at one cell; a candidate
    whose build an earlier one at the cell already has is SKIPPED."""
    out, seen = {}, {}
    for c in cands:
        b = c.at(sq, sk)
        if isinstance(b, Build):
            if b.key in seen:
                b = ("SKIPPED", f"same build as {seen[b.key]}")
            else:
                seen[b.key] = c.name
        out[c.name] = b
    return out


def get_fn(b):
    if b.fn is None and b.build_error is None:
        marker("COMPILE", b.build_id)
        try:
            b.fn = DISPATCHER[KERNEL].builder(ARCH, b.meta, b.knobs)
        except Exception as e:  # noqa: BLE001
            b.build_error = _short(e)
        marker("COMPILED", b.build_id)
    return b.fn


# ---------------------------------------------------------------------------
# Launches: one closure per (candidate, problem, buffers)
# ---------------------------------------------------------------------------


class Buffers:
    """The non-input tensors of one kernel launch: outputs, and dQ/dK/dV's LSE and delta."""

    def __init__(self, kernel, pb, fill, lse=None, delta=None):
        hd = pb.group["hd"]
        self.kernel = kernel
        self.lse = lse
        self.delta = delta
        self.db = None
        if kernel == "fwd":
            self.o = padded((pb.B, pb.H, pb.Tq), hd, pb.dt, fill=fill)
            self.lse = torch.full(pb.lse_shape(), fill, device="cuda")
        elif kernel == "dq":
            self.dq = padded((pb.B, pb.H, pb.Tq), hd, pb.dt, fill=fill)
            if pb.bias is not None:
                self.db = padded(pb.bias.shape[:-1], pb.sk, pb.dt, fill=fill)
        else:
            self.dk = padded((pb.B, pb.Hk, pb.Tk), hd, pb.dt, fill=fill)
            self.dv = padded((pb.B, pb.Hk, pb.Tk), hd, pb.dt, fill=fill)


def launch(fn, pb, buf):
    kw = pb.kw()
    if buf.kernel == "fwd":
        fn(pb.q, pb.k, pb.v, buf.o, pb.B, pb.sq, seqlen_k=pb.sk, lse=buf.lse, **kw)
    elif buf.kernel == "dq":
        if buf.db is not None:
            kw["dbias"] = buf.db
        fn(pb.q, pb.k, pb.v, pb.do, buf.dq, buf.lse, buf.delta, pb.B, pb.sq, seqlen_k=pb.sk, **kw)
    else:
        fn(pb.q, pb.k, pb.v, pb.do, buf.dk, buf.dv, buf.lse, buf.delta, pb.B, pb.sq, seqlen_k=pb.sk, **kw)


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------


def err_stats(got, ref, where=None):
    """(max abs err, max |ref|, NaN count) over `where` (bool, broadcast) or everything."""
    g = got.float()
    nan = int(torch.isnan(g).sum().item()) if where is None else int((torch.isnan(g) & where).sum().item())
    diff = (g - ref).abs()
    if where is not None:
        diff = torch.where(where, diff, torch.zeros_like(diff))
        refm = torch.where(where, ref.abs(), torch.zeros_like(ref)).max().item() if ref.numel() else 0.0
    else:
        refm = ref.abs().max().item() if ref.numel() else 0.0
    e = torch.nan_to_num(diff, nan=float("inf")).max().item() if diff.numel() else 0.0
    return e, refm, nan


def judge_fwd(pb, o, lse):
    mask = pb.group["mask"]
    lse = lse.view(pb.B, pb.H, pb.Tq)
    oe, om, on = err_stats(o, pb.ref_o)
    live = pb.ref_live
    le, lm, ln = err_stats(lse, pb.ref_lse, live)
    o_tol = FWD_O_TOL * max(1.0, om)
    fails = []
    if on:
        fails.append(f"O has {on} NaN")
    if oe > o_tol:
        fails.append(f"O err {oe:.3e} > {o_tol:.3e}")
    if ln:
        fails.append(f"LSE has {ln} NaN on live rows")
    if le > FWD_LSE_TOL:
        fails.append(f"LSE err {le:.3e} > {FWD_LSE_TOL:.1e}")
    dead = ~live
    n_dead = int(dead.sum().item())
    dead_bad = 0
    if n_dead and not space.MASK_SPEC[mask]["window_build"]:
        dead_bad = int(((lse != float("inf")) & dead).sum().item())
        if dead_bad:
            fails.append(f"LSE not +inf on {dead_bad}/{n_dead} dead rows")
    return dict(status="WRONG" if fails else "OK",
                error="; ".join(fails) or None,
                errs=dict(O=oe, LSE=le),
                ref_max=dict(O=om, LSE=lm),
                nan=dict(O=on, LSE=ln),
                dead_rows=n_dead,
                dead_lse_bad=dead_bad)


def bwd_tolerance(name, refm):
    """`BWD_TOL * max|ref|`, floored at `BWD_FLOOR` of the cell's largest gradient."""
    return BWD_TOL * max(refm[name], BWD_FLOOR * max(refm.values()), 1e-6)


def judge_bwd(pb, outs):
    """`outs`: `{name: tensor}` of this kernel's gradients. The floor reads every
    gradient's reference, judged here or not."""
    refs = dict(dQ=pb.ref_dq, dK=pb.ref_dk, dV=pb.ref_dv)
    where = {}
    if getattr(pb, "ref_db", None) is not None:
        refs["dB"] = pb.ref_db
        where["dB"] = pb.db_live
    refm_all = {k: v.abs().max().item() for k, v in refs.items() if k != "dB"}
    errs, refm, nan, fails = {}, {}, {}, []
    for name, got in outs.items():
        e, m, n = err_stats(got, refs[name], where.get(name))
        errs[name], refm[name], nan[name] = e, m, n
        floor = dict(refm_all, **{name: m})
        tol = bwd_tolerance(name, floor)
        if n:
            fails.append(f"{name} has {n} NaN")
        if e > tol:
            fails.append(f"{name} err {e:.3e} > {tol:.3e} (max|ref| {m:.3e})")
    return dict(status="WRONG" if fails else "OK",
                error="; ".join(fails) or None,
                errs=errs,
                ref_max=refm,
                nan=nan)


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------


def classify_exception(e):
    """A host-side `ValueError` from a launcher's `_args` is REFUSED; a device error FAULT; else BUILD_ERROR."""
    msg = str(e)
    if isinstance(e, ValueError):
        tb = e.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_name == "_args":
                return "REFUSED"
            tb = tb.tb_next
    if "hipError" in msg or "illegal" in msg.lower() or "memory access" in msg.lower():
        return "FAULT"
    return "BUILD_ERROR"


def bwd_inputs(pb):
    """LSE and delta for a backward launch from the cell's reference."""
    o_in = padded((pb.B, pb.H, pb.Tq), pb.group["hd"], pb.dt, fill=0.0).copy_(pb.ref_o.to(pb.dt))
    lse = pb.ref_lse.reshape(pb.lse_shape()).contiguous()
    delta = (pb.do.float() * o_in.float()).sum(-1).reshape(pb.lse_shape()).contiguous()
    return lse, delta


def run_compile(group, cands, seqlens, long_cells, done):
    """Build every distinct build the candidates plan over the grid once, with
    FLYDSL_COMPILE_ONLY=1; one record per build (its id in `candidate`)."""
    kernel = group["kernel"]
    builds = {}
    for sq, sk in time_cells(seqlens, long_cells):
        for c in cands:
            b = c.at(sq, sk)
            if isinstance(b, Build):
                builds.setdefault(b.build_id, b)
    for b in builds.values():
        rec = base_record(group, None, None, None, b.build_id, "compile")
        if space.record_key(rec) in done:
            continue
        rec.update(knobs=asdict(b.knobs))
        pb = Problem(group, "dense", 64, 64, check_heads(group), 1, need_bwd=kernel != "fwd", seed=0)
        lse = delta = None
        if kernel != "fwd":
            lse = torch.zeros(pb.lse_shape(), device="cuda")
            delta = torch.zeros(pb.lse_shape(), device="cuda")
        t0 = time.time()
        try:
            fn = get_fn(b)
            if fn is None:
                raise RuntimeError(b.build_error)
            launch(fn, pb, Buffers(kernel, pb, 0.0, lse, delta))
            emit(dict(rec, status="OK", compile_s=round(time.time() - t0, 2)))
        except Exception as e:  # noqa: BLE001
            emit(dict(rec, status="BUILD_ERROR", error=_short(e), compile_s=round(time.time() - t0, 2)))
        print(f"compiled {b.build_id} in {time.time() - t0:.1f}s", flush=True)


def cell_record(group, layout, sq, sk, name, pass_name, b):
    """A record's common fields; `b` is the cell's Build or `(status, error)`."""
    rec = base_record(group, layout, sq, sk, name, pass_name)
    rec.update(policy_pick=name == "policy")
    if isinstance(b, Build):
        rec.update(knobs=asdict(b.knobs), build=b.build_id)
    return rec


def run_check(group, cands, seqlens, done):
    kernel = group["kernel"]
    is_fwd = kernel == "fwd"
    for layout in space.LAYOUTS_CHECK:
        for sq in seqlens:
            for sk in seqlens:
                pending = [c for c in cands
                           if space.record_key(base_record(group, layout, sq, sk, c.name, "check")) not in done]
                if not pending:
                    continue
                t_cell = time.time()
                at = cell_builds(cands, sq, sk)
                pb = Problem(group,
                             layout,
                             sq,
                             sk,
                             check_heads(group),
                             CHECK_BATCH,
                             need_bwd=not is_fwd,
                             seed=sq * 100003 + sk)
                pb.reference(need_bwd=not is_fwd)
                lse_in = delta_in = None
                if not is_fwd:
                    lse_in, delta_in = bwd_inputs(pb)
                for c in pending:
                    b = at[c.name]
                    rec = cell_record(group, layout, sq, sk, c.name, "check", b)
                    if not isinstance(b, Build):
                        emit(dict(rec, status=b[0], error=b[1]))
                        continue
                    t0 = time.time()
                    key = json.dumps(space.record_key(rec))
                    try:
                        fn = get_fn(b)
                        if fn is None:
                            emit(dict(rec, status="BUILD_ERROR", error=b.build_error))
                            continue
                        buf = Buffers(kernel, pb, float("nan"), lse_in, delta_in)
                        marker("BEGIN", key)
                        launch(fn, pb, buf)
                        torch.cuda.synchronize()
                        marker("END", key)
                        if b.stats is None:
                            b.stats = compiled_stats(fn)
                        if is_fwd:
                            res = judge_fwd(pb, buf.o, buf.lse)
                        elif kernel == "dq":
                            outs = dict(dQ=buf.dq)
                            if buf.db is not None:
                                outs["dB"] = buf.db
                            res = judge_bwd(pb, outs)
                        else:
                            res = judge_bwd(pb, dict(dK=buf.dk, dV=buf.dv))
                    except Exception as e:  # noqa: BLE001
                        status = classify_exception(e)
                        marker("END", key)
                        emit(dict(rec, status=status, error=_short(e), traceback=traceback.format_exc()[-3000:]))
                        if status == "FAULT":
                            os._exit(3)  # the context is gone; skip teardown, which can hang
                        continue
                    emit(dict(rec, **res, stats=b.stats, run_s=round(time.time() - t0, 3)))
                print(f"check {layout} {sq}x{sk} {time.time() - t_cell:.1f}s", flush=True)
                del pb
                torch.cuda.empty_cache()


def bytes_per_batch(group, sq, sk, heads):
    """Device bytes one batch entry of a timed cell takes (inputs, outputs, LSE/delta, bias, dB)."""
    dp = (group["hd"] + 7) // 8 * 8
    kernel = group["kernel"]
    hk = heads // space.gqa_of(group)
    if kernel == "fwd":
        n = (heads * 2 * sq + hk * 2 * sk) * dp * 2 + heads * sq * 4
    elif kernel == "dq":
        n = (heads * 3 * sq + hk * 2 * sk) * dp * 2 + heads * sq * 8
    else:
        n = (heads * 2 * sq + hk * 4 * sk) * dp * 2 + heads * sq * 8
    if group["feature"] == "bias":
        skp = (sk + 7) // 8 * 8
        n += heads * sq * skp * 2 * (2 if kernel == "dq" else 1)
    return n


def choose_shape(group, sq, sk):
    """`(B, H, live pairs per sequence)` of a timed cell: fixed FLOPs at H=16,
    H halved while one batch entry alone exceeds the memory cap."""
    pairs = max(1, space.live_pairs(sq, sk, group["mask"]))
    heads = TIME_HEADS
    while heads > space.gqa_of(group) and bytes_per_batch(group, sq, sk, heads) > TIME_MEM_CAP:
        heads //= 2
    B = max(1, round(REF_WORK / (heads * pairs)))
    B = min(B, MAX_BATCH, max(1, TIME_MEM_CAP // bytes_per_batch(group, sq, sk, heads)))
    dp = (group["hd"] + 7) // 8 * 8
    B = min(B, max(1, (INT32_ELEMS - 1) // (heads * max(sq, sk) * dp)))
    return B, heads, pairs


def time_cells(seqlens, long_cells):
    cells = [(sq, sk) for sq in seqlens for sk in seqlens]
    return cells + [tuple(c) for c in long_cells]


def run_time(group, cands, seqlens, long_cells, done, check_status):
    kernel = group["kernel"]
    is_fwd = kernel == "fwd"
    long_set = {tuple(c) for c in long_cells}
    for sq, sk in time_cells(seqlens, long_cells):
        # The long cells time the policy (and `before`) only: continuity, not a search.
        pool = [c for c in cands if c.name in ("policy", "before")] if (sq, sk) in long_set else cands
        pending = [c for c in pool if space.record_key(base_record(group, "dense", sq, sk, c.name, "time")) not in done]
        if not pending:
            continue
        t_cell = time.time()
        at = cell_builds(pool, sq, sk)
        B, H, pairs = choose_shape(group, sq, sk)
        flops = 2.0 * space.GEMMS[kernel] * B * H * pairs * group["hd"]
        pb = Problem(group, "dense", sq, sk, H, B, need_bwd=not is_fwd, seed=1)
        lse = delta = None
        if not is_fwd:
            # Plausible values: the timing does not depend on them.
            lse = torch.full(pb.lse_shape(), math.sqrt(sk) + 3.0, device="cuda")
            delta = torch.randn(pb.lse_shape(), device="cuda") * 0.1
        # One set of outputs for every candidate: they run one after another
        # and nothing reads them.
        buf = Buffers(kernel, pb, 0.0, lse, delta)
        calls, recs = {}, {}
        builds = {}
        for c in pending:
            b = at[c.name]
            rec = cell_record(group, "dense", sq, sk, c.name, "time", b)
            rec.update(B=B, H=H, flops=flops, live_pairs=pairs)
            if not isinstance(b, Build):
                emit(dict(rec, status=b[0], error=b[1]))
                continue
            if check_status.get((sq, sk, c.name)) == "FAULT":
                emit(dict(rec, status="SKIPPED", error="FAULT in the check pass at this cell"))
                continue
            fn = get_fn(b)
            if fn is None:
                emit(dict(rec, status="BUILD_ERROR", error=b.build_error))
                continue
            recs[c.name] = rec
            builds[c.name] = b
            calls[c.name] = (lambda fn=fn: launch(fn, pb, buf))
        # Warm up each candidate; a host-side refusal surfaces here.
        single = {}
        for name in list(calls):
            key = json.dumps(space.record_key(recs[name]))
            try:
                marker("BEGIN", key)
                for _ in range(2):
                    calls[name]()
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                calls[name]()
                e.record()
                e.synchronize()
                marker("END", key)
                single[name] = s.elapsed_time(e) * 1e-3
            except Exception as ex:  # noqa: BLE001
                marker("END", key)
                status = classify_exception(ex)
                emit(dict(recs.pop(name), status=status, error=_short(ex)))
                calls.pop(name)
                if status == "FAULT":
                    os._exit(3)
        if calls:
            per = max(1, min(TIME_MAX_PER_SAMPLE, math.ceil(TIME_SAMPLE_SECONDS / max(1e-7, min(single.values())))))
            names = list(calls)
            samples = {n: [] for n in names}
            for r in range(TIME_ROUNDS):
                for n in (names if r % 2 == 0 else names[::-1]):
                    key = json.dumps(space.record_key(recs[n]))
                    marker("BEGIN", key)
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(per):
                        calls[n]()
                    e.record()
                    e.synchronize()
                    marker("END", key)
                    samples[n].append(s.elapsed_time(e) * 1e-3 / per)
            for n in names:
                med = statistics.median(samples[n])
                sp = (max(samples[n]) - min(samples[n])) / med if med else 0.0
                b = builds[n]
                if b.stats is None:
                    b.stats = compiled_stats(b.fn)
                emit(dict(recs[n],
                          status="OK",
                          us=med * 1e6,
                          tf=flops / med * 1e-12,
                          per_sample=per,
                          rounds=TIME_ROUNDS,
                          spread=sp,
                          stats=b.stats,
                          check_status=check_status.get((sq, sk, n))))
        print(f"time {sq}x{sk} B={B} H={H} {time.time() - t_cell:.1f}s", flush=True)
        del pb, calls, buf
        torch.cuda.empty_cache()


def main():
    global OUT, KERNEL
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", required=True, help="JSON object: kernel, hd, dtype, mask, feature")
    p.add_argument("--pass_name", choices=space.PASSES, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--out", required=True, help="records file to append to")
    p.add_argument("--seqlens", type=int, nargs="+", default=list(space.SEQLENS))
    p.add_argument("--long_cells",
                   default=json.dumps(space.LONG_CELLS),
                   help="time pass: JSON list of [sq, sk] cells timed for the policy only")
    p.add_argument("--policy_only", action="store_true", help="no alternative candidates")
    p.add_argument("--before",
                   default=None,
                   help="JSON file {group tag: knob dict}: a `before` candidate with every knob pinned "
                   "(`coverage_sweep.py --before`)")
    p.add_argument("--crashed_builds", default="[]", help="JSON list of build ids that crashed this worker")
    args = p.parse_args()
    OUT = args.out
    group = json.loads(args.group)
    KERNEL = group["kernel"]
    torch.cuda.init()
    done = space.done_keys(args.out_dir)
    before = None
    if args.before:
        with open(args.before) as f:
            before = json.load(f).get(space.group_tag(group))
    cands = candidates(group, with_alternatives=not args.policy_only, before=before)
    long_cells = json.loads(args.long_cells)
    crashed = set(json.loads(args.crashed_builds))
    for sq, sk in time_cells(args.seqlens, long_cells):
        for c in cands:
            b = c.at(sq, sk)
            if isinstance(b, Build) and b.build_id in crashed:
                b.build_error = "the build crashed the worker process"
    if args.pass_name == "compile":
        run_compile(group, cands, args.seqlens, long_cells, done)
    elif args.pass_name == "check":
        run_check(group, cands, args.seqlens, done)
    else:
        check_status = {}
        for r in space.load_records(args.out_dir):
            if (r.get("pass") == "check" and r.get("layout") == "dense"
                    and all(r.get(k) == group[k] for k in ("kernel", "hd", "dtype", "mask", "feature"))
                    and space.gqa_of(r) == space.gqa_of(group)):
                check_status[(r["sq"], r["sk"], r["candidate"])] = r["status"]
        run_time(group, cands, args.seqlens, long_cells, done, check_status)


if __name__ == "__main__":
    main()

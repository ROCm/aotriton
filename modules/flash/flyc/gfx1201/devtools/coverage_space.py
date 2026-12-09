# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sweep space of the gfx1201 flyc coverage sweep, and the record format.

Pure Python, no torch and no FlyDSL, so the driver and the summarizer can
enumerate and read records without paying for either import.

The shape of gfx950's sweep (`gfx950/devtools/coverage_space.py`), with
gfx1201's kernels: the forward, dQ and dK/dV are three groups, each timed on
its own (gfx950 times its backward as one split or fused call).

A **group** is everything one worker process serves: `(kernel, head_dim,
dtype, mask, feature)`, plus a GQA ratio `gqa` (query heads per KV head; 1,
MHA, when absent). Every candidate build of the group, and every
`(layout, seqlen_q, seqlen_k)` cell, run in that one process, so compile cost
amortizes over the shapes and timing can interleave the candidates.

A **record** is one `(group, layout, seqlen_q, seqlen_k, candidate, pass)`.
`record_key` is its identity; the driver and the workers skip any key already
present in the output directory, which is what makes a sweep resumable.
"""

import glob
import json
import os

KERNELS = ("fwd", "dq", "dkdv")

# The rungs of gfx1201's ladders. The forward and dQ share one; dK/dV's has
# two more (320, 448), which the others serve padded to 384 and 512.
LADDER_FWD_DQ = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 384, 512)
LADDER_DKDV = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
HEAD_DIMS = LADDER_DKDV


def ladder(kernel):
    return LADDER_DKDV if kernel == "dkdv" else LADDER_FWD_DQ


DTYPES = ("bf16", "fp16")
# The knob/metadata spelling of each dtype.
DTYPE_STR = {"bf16": "bf16", "fp16": "f16"}

# The grid every group sweeps, Sq x Sk.
SEQLENS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
# Square long cells, timed only (an fp32 reference at these lengths costs more
# than the timing): continuity with the long-sequence (S >= 8192) tuning.
LONG_CELLS = ((16384, 16384), (32768, 32768))

# mask -> (causal, window build, runtime window or None, principal diagonal)
#
# The causal and window builds are the ones AOT builds: CAUSAL_TYPE 3 (the
# window build) fed the bottom-right sentinel for causal, a numeric window for
# the sliding one. gfx1201's kernels only ever see 0 or 3 (`host.fwd_causal_types`).
#
#   causal_br      row i keeps j <= i + (sk - sq)
#   win_br_128_0   flash-attention's local causal window: j in [i+d-128, i+d]
#
# with d = sk - sq of the sequence. The sentinel values are resolved by the
# worker, which imports `fmha_utils`. Wider windows of the same form
# (`EXTRA_MASKS`, `win_br_<L>_0`) are not in the baseline; they measure where a
# window stops behaving like a band (the forward's window-width rule).
MASKS = ("none", "causal_br", "win_br_128_0")
EXTRA_MASKS = ("win_br_512_0", "win_br_2048_0")
MASK_SPEC = {
    "none": dict(causal=False, window_build=False, window=None, principal_br=False),
    "causal_br": dict(causal=True, window_build=True, window=("BR", "BR"), principal_br=False),
}
for _m in MASKS[2:] + EXTRA_MASKS:
    MASK_SPEC[_m] = dict(causal=True, window_build=True, window=(int(_m.split("_")[2]), 0), principal_br=True)


def window_left(mask):
    """A numeric window mask's left extent (`win_br_<L>_0`), else None."""
    w = MASK_SPEC[mask]["window"]
    return w[0] if w is not None and isinstance(w[0], int) else None

# Dropout is not swept on gfx1201 yet: its cost is per element and does not
# move with the sequence lengths this sweep is about.
FEATURES = ("none", "bias")

LAYOUTS_CHECK = ("dense", "varlen")
LAYOUTS_TIME = ("dense",)

PASSES = ("compile", "check", "time")

STATUSES = ("OK", "WRONG", "FAULT", "BUILD_ERROR", "REFUSED", "NOT_BUILDABLE", "SKIPPED")

# The baseline campaign's plan (stage 2): what `groups(plan="baseline")` yields.
# Every rung, bf16, the three masks, no feature; plus bias at a few head dims
# (non-causal: bias and causal are exclusive), plus an fp16 spot check.
BASELINE_BIAS_HEAD_DIMS = (64, 128, 256)
BASELINE_FP16_HEAD_DIMS = (64, 128)


# The GQA campaign (`gqa_groups`): GQA head packing (`q_heads_per_block`) in
# the forward and dQ, at GQA ratios 2, 4 and 8 (Hq 16: Hk 8, 4, 2).
GQA_RATIOS = (2, 4, 8)
GQA_HEAD_DIMS = (64, 128, 192, 224, 256)
GQA_KERNELS = ("fwd", "dq")
GQA_MASKS = ("none", "causal_br")


def combo_valid(mask, feature):
    """Bias excludes causal and windows by construction (`make_traits`)."""
    return not (feature == "bias" and mask != "none")


def group(kernel, hd, dtype, mask, feature, gqa=1):
    g = dict(kernel=kernel, hd=int(hd), dtype=dtype, mask=mask, feature=feature)
    if gqa > 1:
        g["gqa"] = int(gqa)
    return g


def gqa_of(g):
    """A group's (or record's) GQA ratio: 1 (MHA) unless it names one."""
    return int(g.get("gqa") or 1)


def groups(kernels=KERNELS, head_dims=HEAD_DIMS, dtypes=DTYPES, masks=MASKS, features=FEATURES):
    """Every valid group of the cross product; a head dim off a kernel's ladder is skipped."""
    out = []
    for kernel in kernels:
        for hd in head_dims:
            if hd not in ladder(kernel):
                continue
            for dtype in dtypes:
                for mask in masks:
                    for feature in features:
                        if combo_valid(mask, feature):
                            out.append(group(kernel, hd, dtype, mask, feature))
    return out


def baseline_groups(kernels=KERNELS, head_dims=HEAD_DIMS):
    """The stage-2 baseline: bf16 everywhere, bias and fp16 at a few head dims."""
    out = groups(kernels, head_dims, ("bf16",), MASKS, ("none",))
    out += groups(kernels, [h for h in head_dims if h in BASELINE_BIAS_HEAD_DIMS], ("bf16",), ("none",), ("bias",))
    out += groups(kernels, [h for h in head_dims if h in BASELINE_FP16_HEAD_DIMS], ("fp16",), ("none", "causal_br"),
                  ("none",))
    return out


def gqa_groups(kernels=GQA_KERNELS, head_dims=GQA_HEAD_DIMS, masks=GQA_MASKS, ratios=GQA_RATIOS):
    """The GQA campaign: bf16, no feature, every ratio."""
    out = []
    for g in groups(kernels, head_dims, ("bf16",), masks, ("none",)):
        out += [dict(g, gqa=r) for r in ratios]
    return out


def group_tag(g):
    tag = f"{g['kernel']}-hd{g['hd']}-{g['dtype']}-{g['mask']}-{g['feature']}"
    return tag + (f"-gqa{gqa_of(g)}" if gqa_of(g) > 1 else "")


def record_key(r):
    """Identity of a record. `layout/sq/sk` are None for compile records."""
    return (r["kernel"],
            r["hd"],
            r["dtype"],
            r["mask"],
            r["feature"],
            gqa_of(r),
            r.get("layout"),
            r.get("sq"),
            r.get("sk"),
            r["candidate"],
            r["pass"])


def load_records(out_dir):
    """Every record in `out_dir/records*.jsonl`, skipping torn lines."""
    recs = []
    for path in sorted(glob.glob(os.path.join(out_dir, "records*.jsonl"))):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def done_keys(out_dir):
    return {record_key(r) for r in load_records(out_dir)}


def append_record(path, rec):
    """One line, one `write`, O_APPEND: safe against concurrent appenders."""
    line = json.dumps(rec, sort_keys=True, default=str, separators=(",", ":")) + "\n"
    # Owner-only: the records are this sweep's own scratch data.
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)


def live_pairs(sq, sk, mask):
    """Live (row, col) pairs of one sequence under `mask`; the FLOP count's unit."""
    d = sk - sq
    if mask == "none":
        return sq * sk
    n = 0
    for i in range(sq):
        lo, hi = 0, sk - 1
        if mask == "causal_br":
            hi = min(hi, i + d)
        elif window_left(mask) is not None:
            lo, hi = max(lo, i + d - window_left(mask)), min(hi, i + d)
        n += max(0, hi - lo + 1)
    return n


# GEMMs per live (query, key) pair and head-dim column, two flops each: fwd
# QK, PV; dQ S, dP, dQ; dK/dV S, dP, dV, dK (`devtools/bench.py`).
GEMMS = {"fwd": 2, "dq": 3, "dkdv": 4}


def live_keys(sq, sk, mask):
    """KV rows some query row of one sequence attends to under `mask`."""
    d = sk - sq
    if window_left(mask) is not None:
        return max(0, min(sk - 1, sq - 1 + d) - max(0, d - window_left(mask)) + 1)
    return sk


def live_queries(sq, sk, mask):
    """Query rows of one sequence that attend to at least one key under `mask`
    (bottom-right causal or window with Sq > Sk leaves the first Sq - Sk dead)."""
    if mask == "none":
        return sq
    return min(sq, sk)


def min_bytes(kernel, hd, sq, sk, feature, mask="none", gqa=1):
    """DRAM bytes one (batch, query head) of a cell must move at least.

    Every input row some live pair needs is read once (Q and dO only the
    live query rows, K and V only the live key rows), every output written
    once: O, LSE and dQ for every query row (a dead row still gets its O = 0
    and LSE = +inf), dK and dV for every key row. 2-byte elements, f32
    LSE/delta. Under GQA a query head's share of K and V (and dK, dV) is
    1 / `gqa`. With the FLOP count it gives the intensity a cell cannot beat,
    whatever the kernel does (`coverage_summary`'s attainable figure).
    """
    e = 2 * hd
    lq = live_queries(sq, sk, mask)
    lk = live_keys(sq, sk, mask)
    if kernel == "fwd":
        n = lq * e + 2 * lk * e / gqa + sq * e + 4 * sq
    elif kernel == "dq":
        n = 2 * lq * e + 2 * lk * e / gqa + sq * e + 8 * lq
    else:
        n = 2 * lq * e + (2 * lk * e + 2 * sk * e) / gqa + 8 * lq
    if feature == "bias":
        n += 2 * sq * sk * (2 if kernel == "dq" else 1)
    return n

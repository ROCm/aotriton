#!/usr/bin/env python3
# Copyright © 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Summarize a gfx1201 flyc coverage sweep (`coverage_sweep.py`): failures, then speed.

Prints, in this order:

1. **Correctness.** Every non-OK check record, grouped by (kernel, candidate,
   symptom), with the cells. WRONG and FAULT come first: they outrank any
   performance item.
2. **Overview**, one line per (kernel, head_dim, dtype, mask, feature): the
   long reference (the policy's TFLOPS at the largest square cell timed), the
   geometric mean of the policy's efficiency against it over the short region
   (`--short`: Sq or Sk at most this), the worst cell, and how often and by how
   much the best correct alternative beats the policy.
3. Per group (`--groups` filters by substring of the tag), four Sq x Sk
   matrices: the policy's TFLOPS, its percentage of the best correct
   candidate at that cell, of the long reference, and of the *attainable*
   figure: min(long reference, minimum DRAM bytes x `--bw_gbs`), the roofline
   with the long reference as the compute roof. A cell low against the long
   reference but high against the attainable figure is bound by its own
   arithmetic intensity (a tiny Sk), not by the kernel. Plus the winning
   candidate per cell.
4. Wins per candidate, per kernel.

`--csv f` also writes one row per timed record (compact: the raw records keep
knobs and stats). A candidate is *correct* at a cell when its dense and varlen
check records are OK; the long cells have no check and count as correct when
the policy's are.

    python coverage_summary.py ~/wt/sweep-out/run1 [--groups fwd-hd128] [--csv t.csv]
"""

import argparse
import collections
import csv
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage_space as space  # noqa: E402

GKEYS = ("kernel", "hd", "dtype", "mask", "feature", "gqa")


def latest(recs):
    """One record per key, the last one written."""
    out = {}
    for r in sorted(recs, key=lambda r: r.get("ts", 0)):
        out[space.record_key(r)] = r
    return list(out.values())


def gkey(r):
    return tuple(space.gqa_of(r) if k == "gqa" else r[k] for k in GKEYS)


def tag(g):
    return space.group_tag(dict(zip(GKEYS, g)))


def symptom(r):
    """A short, shape-independent description of why a record is not OK."""
    st = r["status"]
    err = r.get("error") or ""
    if st == "WRONG":
        parts = sorted(set(re.findall(r"(\w+) (?:has \d+ NaN|err)", err)))
        nan = "NaN " if any((r.get("nan") or {}).values()) else ""
        return f"WRONG {nan}" + ",".join(parts) + (" dead-row LSE" if "dead rows" in err else "")
    if st == "FAULT":
        tail = (r.get("stderr") or "") + " " + err
        for pat in ("Memory access fault", "hipErrorIllegalAddress", "illegal memory", "hang", "page not present",
                    "Segmentation fault", "Aborted"):
            if pat.lower() in tail.lower():
                return f"FAULT: {pat}"
        return "FAULT: " + err[:60]
    msg = re.sub(r"\d+", "#", err.splitlines()[0] if err else "")
    return f"{st}: {msg[:140]}"


def matrix(rows, cols, cell_fn, width=6):
    lines = ["   Sq\\Sk " + "".join(f"{s:>{width}}" for s in cols)]
    for sq in rows:
        lines.append(f"  {sq:>6} " + "".join(f"{cell_fn(sq, sk):>{width}}" for sk in cols))
    return "\n".join(lines)


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[1:]))
    p.add_argument("out_dir")
    p.add_argument("--groups", nargs="*", default=None, help="matrices only for groups whose tag contains one of these")
    p.add_argument("--no_matrices", action="store_true")
    p.add_argument("--short", type=int, default=512, help="the short region: Sq <= this or Sk <= this")
    p.add_argument("--noise", type=float, default=0.03, help="speedups within this fraction are ties")
    p.add_argument("--max_cells", type=int, default=16, help="cells listed per failure symptom")
    p.add_argument("--csv", default=None)
    p.add_argument("--bw_gbs", type=float, default=640.0, help="DRAM bandwidth for the attainable figure")
    args = p.parse_args()

    recs = latest(space.load_records(args.out_dir))
    if not recs:
        sys.exit(f"no records in {args.out_dir}")

    chk = [r for r in recs if r["pass"] == "check"]
    tim = [r for r in recs if r["pass"] == "time"]

    # 1. correctness
    print("=" * 100 + "\n1. CORRECTNESS (check pass)\n" + "=" * 100)
    n_ok = sum(r["status"] == "OK" for r in chk)
    print(f"check records: {len(chk)}, OK {n_ok}; by status: "
          + ", ".join(f"{s} {n}" for s, n in collections.Counter(r["status"] for r in chk).most_common()))
    comp = [r for r in recs if r["pass"] == "compile"]
    print(f"compile records: {len(comp)}; by status: "
          + ", ".join(f"{s} {n}" for s, n in collections.Counter(r["status"] for r in comp).most_common()))
    bad = [r for r in recs if r["status"] not in ("OK", "SKIPPED") and r["pass"] in ("check", "compile", "time")]
    grp = collections.defaultdict(list)
    for r in bad:
        grp[(r["status"] not in ("WRONG", "FAULT"), r["kernel"], r["candidate"], r["pass"], symptom(r))].append(r)
    for (_, kernel, cand, ps, sym), lst in sorted(grp.items(), key=lambda kv: (kv[0][0], kv[0][1], -len(kv[1]))):
        hds = sorted({r["hd"] for r in lst})
        print(f"\n  [{kernel} {cand}] {ps} {sym} -- {len(lst)} records, hd {hds}")
        for r in sorted(lst, key=lambda r: (r["hd"], r["dtype"], r["mask"], r["feature"], r.get("layout") or "",
                                            r.get("sq") or 0, r.get("sk") or 0))[:args.max_cells]:
            detail = r.get("error") or ""
            if r["status"] == "WRONG" and r.get("errs"):
                detail = " ".join(f"{k}={v:.2e}/{(r.get('ref_max') or {}).get(k, 0):.1e}" for k, v in r["errs"].items())
            print(f"     hd{r['hd']} {r['dtype']}/{r['mask']}/{r['feature']}/{r.get('layout')} "
                  f"{r.get('sq')}x{r.get('sk')}  {detail[:150]}")
        if len(lst) > args.max_cells:
            print(f"     ... {len(lst) - args.max_cells} more")

    # correctness per (group, cell, candidate) over both layouts
    ok_check = collections.defaultdict(set)
    for r in chk:
        ok_check[(gkey(r), r["sq"], r["sk"], r["candidate"])].add(r["status"])

    by_group = collections.defaultdict(list)
    for r in tim:
        if r["status"] == "OK" and r.get("us"):
            by_group[gkey(r)].append(r)

    rows_csv = []
    overview = []
    wins = collections.defaultdict(collections.Counter)
    detail = {}
    # The compute roof of a group: its own policy TFLOPS at its largest square
    # cell, or the unmasked (and featureless) group's of the same kernel, head
    # dim and dtype if that is higher -- a window's long cell is bound by the
    # window's own intensity, and a bias's long cell by the bias traffic (and,
    # at a 4 KiB-multiple pitch, by its channel aliasing), not by the kernel's
    # compute rate. The bias bytes are in the memory side.
    own_ref = {}
    for g, rs in by_group.items():
        sq_cells = [r for r in rs if r["sq"] == r["sk"] and r["candidate"] == "policy"]
        if sq_cells:
            own_ref[g] = max(sq_cells, key=lambda r: r["sq"])["tf"]

    def compute_roof(g):
        unmasked = (g[0], g[1], g[2], "none", g[4], g[5])
        plain = (g[0], g[1], g[2], "none", "none", g[5])
        return max(own_ref.get(g, 0.0), own_ref.get(unmasked, 0.0), own_ref.get(plain, 0.0))

    for g, rs in sorted(by_group.items()):
        cells = collections.defaultdict(dict)
        for r in rs:
            cells[(r["sq"], r["sk"])][r["candidate"]] = r
        squares = sorted(c for c in cells if c[0] == c[1] and "policy" in cells[c])
        if not squares:
            continue
        ref_cell = squares[-1]
        ref_tf = compute_roof(g)
        eff_best, eff_long, best_of, pol_tf, eff_att = {}, {}, {}, {}, {}
        for c, cand in cells.items():
            pol = cand.get("policy")
            policy_ok = ok_check.get((g, *c, "policy"), {"OK"}) == {"OK"}
            good = [r for n, r in cand.items() if ok_check.get((g, *c, n), {"OK"} if policy_ok else set()) == {"OK"}]
            for n, r in cand.items():
                rows_csv.append([*g, c[0], c[1], n, round(r["tf"], 3), round(r["us"], 2), r["B"], r["H"],
                                 "/".join(sorted(ok_check.get((g, *c, n), {"-"}))),
                                 (r.get("stats") or {}).get("vgpr_count"),
                                 (r.get("stats") or {}).get("vgpr_spill_count")])
            if not pol:
                continue
            pol_tf[c] = pol["tf"]
            eff_long[c] = pol["tf"] / ref_tf
            # TFLOPS the memory side allows: flops / (bytes / bandwidth).
            mem_tf = pol["flops"] * args.bw_gbs * 1e-3 / (pol["B"] * pol["H"] * space.min_bytes(g[0], g[1], *c, g[4], g[3], g[5]))
            eff_att[c] = pol["tf"] / min(ref_tf, mem_tf)
            if good:
                best = min(good, key=lambda r: r["us"])
                best_of[c] = best["candidate"]
                eff_best[c] = pol["us"] and best["us"] / pol["us"]
                wins[g[0]][best["candidate"]] += 1
        short = [c for c in pol_tf if (c[0] <= args.short or c[1] <= args.short) and c not in squares[-1:]]
        worst = min(short, key=lambda c: eff_long[c]) if short else None
        beaten = [c for c in short if eff_best.get(c, 1) < 1 / (1 + args.noise)]
        overview.append((g,
                         ref_cell,
                         ref_tf,
                         geomean([eff_long[c] for c in short]),
                         geomean([eff_att[c] for c in short]),
                         worst,
                         eff_long.get(worst),
                         len(beaten),
                         len(short),
                         geomean([1 / eff_best[c] for c in short if c in eff_best])))
        detail[g] = (cells, pol_tf, eff_best, eff_long, best_of, ref_cell, ref_tf, eff_att)

    print("\n" + "=" * 100 + "\n2. OVERVIEW (policy build; efficiency = policy TF / long reference TF)\n" + "=" * 100)
    print("   long reference: the policy at the largest square cell, or the unmasked featureless group's if higher")
    print(f"   short region: Sq <= {args.short} or Sk <= {args.short}. 'beaten': cells where the best correct "
          f"alternative is > {args.noise:.0%} faster; 'gain': geomean best/policy over the short region")
    print("   'short att': the same geomean against the attainable figure (see 3.)")
    print(f"   {'group':<36} {'ref cell':>12} {'ref TF':>7} {'short eff':>9} {'short att':>9} {'worst cell':>12} "
          f"{'eff':>5} {'beaten':>8} {'gain':>6}")
    for g, rc, rtf, ge, ga, wc, we, nb, ns, gain in overview:
        print(f"   {tag(g):<36} {f'{rc[0]}x{rc[1]}':>12} {rtf:>7.1f} {ge:>9.1%} {ga:>9.1%} "
              f"{(f'{wc[0]}x{wc[1]}' if wc else '-'):>12} {(we or 0):>5.0%} {f'{nb}/{ns}':>8} {gain:>6.3f}")

    print("\n" + "=" * 100 + "\n4. WINS per candidate (fastest correct, every cell)\n" + "=" * 100)
    for k, c in sorted(wins.items()):
        print(f"   {k:<6} " + ", ".join(f"{n} {v}" for n, v in c.most_common()))

    if not args.no_matrices:
        print("\n" + "=" * 100 + "\n3. MATRICES per group\n" + "=" * 100)
        for g, (cells, pol_tf, eff_best, eff_long, best_of, ref_cell, ref_tf, eff_att) in sorted(detail.items()):
            t = tag(g)
            if args.groups and not any(s in t for s in args.groups):
                continue
            long = {tuple(c) for c in space.LONG_CELLS}
            grid = sorted({c[0] for c in pol_tf if c not in long} | {c[1] for c in pol_tf if c not in long})
            print(f"\n### {t}   (long ref {ref_cell[0]}x{ref_cell[1]}: {ref_tf:.1f} TF; long cells: "
                  + ", ".join(f"{c[0]}: {pol_tf[c]:.1f}" for c in sorted(pol_tf) if c in long)
                  + ")")
            print("  policy TFLOPS")
            print(matrix(grid, grid, lambda a, b: f"{pol_tf[(a, b)]:.1f}" if (a, b) in pol_tf else "-"))
            print("  policy % of the best correct candidate")
            print(matrix(grid, grid, lambda a, b: f"{eff_best[(a, b)]:.0%}" if (a, b) in eff_best else "-"))
            print("  policy % of the long reference")
            print(matrix(grid, grid, lambda a, b: f"{eff_long[(a, b)]:.0%}" if (a, b) in eff_long else "-"))
            print(f"  policy % of attainable (min(long ref, {args.bw_gbs:.0f} GB/s x intensity))")
            print(matrix(grid, grid, lambda a, b: f"{eff_att[(a, b)]:.0%}" if (a, b) in eff_att else "-"))
            names = sorted({n for c in cells.values() for n in c})
            ab = {n: "PABCDEFGHIJ"[i] for i, n in enumerate(["policy"] + [n for n in names if n != "policy"])}
            print("  fastest correct candidate (" + ", ".join(f"{v}={k}" for k, v in ab.items()) + ")")
            print(matrix(grid, grid, lambda a, b: ab.get(best_of.get((a, b)), "-")))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([*GKEYS, "sq", "sk", "candidate", "tf", "us", "B", "H", "check", "vgpr", "vgpr_spill"])
            w.writerows(rows_csv)


if __name__ == "__main__":
    main()

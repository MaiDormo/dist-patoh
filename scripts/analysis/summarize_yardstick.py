#!/usr/bin/env python3
"""Summarize eval_yardstick.sbatch: median cut per matrix and variant,
ratio to Mt-KaHyPar k=2 (results_hpc_k2.csv mtkahypar_cut), geometric mean.

A full KaHyPar baseline is deferred until the algorithm choice is settled.
The FM block is the refiner comparison on the same hierarchy.

  summarize_yardstick.py --csv results_pipeline/yardstick_k2.csv [--ref ...]
"""

import argparse
import csv
import math
import os
import statistics
from collections import defaultdict

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VARIANTS = ["classic", "classic+fm", "classic+jetref", "classic+lfm",
            "ref", "ref+fm", "ref+jetref", "ref+lfm"]
WEB = {"webbase-1M", "web-Google"}
# Each variant is compared with the FM column of the same hierarchy.
FM_OF = {
    "classic": "classic+fm",
    "classic+jetref": "classic+fm",
    "classic+lfm": "classic+fm",
    "ref": "ref+fm",
    "ref+jetref": "ref+fm",
    "ref+lfm": "ref+fm",
}


def load_mtkahypar(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                d[r["matrix"]] = int(r["mtkahypar_cut"])
            except (KeyError, ValueError):
                pass
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ref", default=os.path.join(
        TESTDIR, "results_full_comparison", "results_hpc_k2.csv"))
    ap.add_argument("--eps", type=float, default=0.05)
    args = ap.parse_args()

    mt = load_mtkahypar(args.ref)
    cuts = defaultdict(list)
    fails = []
    imb_bad = []
    order = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            m, v = r["matrix"], r["mode"]
            if m not in order:
                order.append(m)
            cut = int(r["cut"])
            if cut < 0:
                fails.append(f"{m} seed {r['seed']} {v}")
                continue
            if float(r["imbalance"]) > args.eps + 1e-9:
                imb_bad.append(f"{m} seed {r['seed']} {v} imb={float(r['imbalance']):.4f}")
            cuts[(m, v)].append(cut)

    variants = [v for v in VARIANTS if any(k[1] == v for k in cuts)]
    print("median cut over seeds; ratio = median / Mt-KaHyPar")
    head = f"{'matrix':12s} {'Mt-KaHyPar':>10s}" + "".join(f" {v:>18s}" for v in variants)
    print(head)
    logs = defaultdict(list)
    nw_logs = defaultdict(list)
    beats_classic = defaultdict(int)
    for m in order:
        d = mt.get(m)
        line = f"{m:12s} {d if d is not None else '-':>10}"
        base = cuts.get((m, "classic"))
        base_med = statistics.median(base) if base else None
        for v in variants:
            c = cuts.get((m, v))
            if not c:
                line += f" {'n/a':>18s}"
                continue
            med = statistics.median(c)
            if d and d > 0:
                ratio = med / d
                logs[v].append(math.log(ratio))
                if m not in WEB:
                    nw_logs[v].append(math.log(ratio))
                line += f" {med:>9.0f} ({ratio:5.2f}x)"
            else:
                line += f" {med:>9.0f}        "
            if base_med is not None and v != "classic" and med < base_med:
                beats_classic[v] += 1
        print(line)
    print()
    for v in variants:
        if logs[v]:
            gm = math.exp(sum(logs[v]) / len(logs[v]))
            nw = ""
            if nw_logs[v]:
                gnw = math.exp(sum(nw_logs[v]) / len(nw_logs[v]))
                nw = f"; non-web {gnw:.3f} over {len(nw_logs[v])}"
            print(f"{v:12s} geomean vs Mt-KaHyPar {gm:.3f} over {len(logs[v])} matrices"
                  f"{nw}; better median than classic on {beats_classic[v]}")
    print()
    print("geomean of (median cut / median FM cut) on the same hierarchy")
    print(f"{'variant':16s} {'vs FM':>10s} {'n':>4s}  {'non-web':>10s} {'n':>4s}  within 2%")
    for v in variants:
        fm_name = FM_OF.get(v)
        if not fm_name:
            continue
        def ratio_logs(skip_web):
            logs = []
            for m in order:
                if skip_web and m in WEB:
                    continue
                num = cuts.get((m, v))
                den = cuts.get((m, fm_name))
                if not num or not den:
                    continue
                dmed = statistics.median(den)
                if dmed <= 0:
                    continue
                logs.append(math.log(statistics.median(num) / dmed))
            return logs
        all_logs = ratio_logs(False)
        nw_logs = ratio_logs(True)
        def fmt(logs):
            if not logs:
                return "     n/a", 0
            gm = math.exp(sum(logs) / len(logs))
            return f"{gm:10.3f}", len(logs)
        all_s, all_n = fmt(all_logs)
        nw_s, nw_n = fmt(nw_logs)
        hit = "yes" if nw_logs and math.exp(sum(nw_logs) / len(nw_logs)) <= 1.02 else "no"
        if v == fm_name:
            hit = "baseline"
        print(f"{v:16s} {all_s} {all_n:4d}  {nw_s} {nw_n:4d}  {hit}")

    if imb_bad:
        print("\nimbalance above eps:")
        for s in imb_bad:
            print("  " + s)
    if fails:
        print("\nfailed or timed-out runs:")
        for s in fails:
            print("  " + s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Minimal CSV summary: best ordering per matrix/partition + amortization.
Usage: python3 plot_results.py results_spmv.csv
"""
import csv, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results_spmv.csv"
rows = list(csv.DictReader(open(path)))
# group by (matrix, partition, threads)
groups = defaultdict(list)
for r in rows:
    groups[(r["matrix"], r["partition"], r["nthreads"])].append(r)

print(f"{'matrix':<12}{'part':<5}{'thr':<4}{'best':<9}{'speedup':<9}{'reord_ms':<10}amort_iters")
for key in sorted(groups):
    g = groups[key]
    nat = [x for x in g if x["ordering"] == "natural"]
    if not nat:
        continue
    nat_med = float(nat[0]["median_ms"])
    # Recompute speedup from the same CSV medians used for amortization,
    # so ranking and break-even can't disagree (the old code mixed the
    # bench-time baseline from speedup_vs_natural_samecfg with the CSV
    # natural median, which jittered ~20-40% on 1ms kernels).
    def csv_speedup(r):
        med = float(r["median_ms"])
        return nat_med / med if med > 0 else 0.0

    best = max(g, key=csv_speedup)
    sp = csv_speedup(best)
    rm = float(best["reorder_ms"])
    med = float(best["median_ms"])
    # Break-even: N * nat_med = reorder + N * med  =>  N = reorder / (nat - med).
    # If med >= nat (speedup <= 1) the denominator is <= 0: each iteration
    # adds cost, total diverges, so amort is inf by definition.
    saved = nat_med - med
    amort = f"{rm / saved:.0f}" if saved > 0 else "inf (no win)"
    print(f"{key[0]:<12}{key[1]:<5}{key[2]:<4}{best['ordering']:<9}{sp:<9.2f}{rm:<10.0f}{amort}")

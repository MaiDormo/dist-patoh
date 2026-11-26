#!/usr/bin/env python3
"""Size-vs-trust test: proves small/fast kernels give inflated, noisy speedups.
Runs bench_spmv on rmat at several N (same avg_nnz), parses CV, working-set,
min- vs median-speedup, and flags cache-resident / noisy configs.

Usage: python3 scripts/test_size_effect.py [--avg_nnz 12] [--reps 21]
Requires: build/bench_spmv, OMP_PROC_BIND set outside for pinning.
"""
import argparse
import csv
import os
import subprocess
import sys

L3_MB = 12.0  # Ultra 7 258V
STREAM_1T = 18.2  # measured triad GB/s, 1 thread
STREAM_8T = 54.3  # measured triad GB/s, 8 threads

ap = argparse.ArgumentParser()
ap.add_argument("--avg_nnz", type=int, default=12)
ap.add_argument("--reps", type=int, default=21)
ap.add_argument("--warmup", type=int, default=5)
args = ap.parse_args()

NS = [30000, 100000, 300000, 600000]
THREADS = [1, 8]

print(f"# L3={L3_MB:.0f}MB STREAM_1t={STREAM_1T}GB/s STREAM_8t={STREAM_8T}GB/s")
print(f"# {'N':>7} {'thr':>3} {'ws_MB':>7} {'nat_med':>9} {'CVnat':>7} "
      f"{'deg_med':>9} {'CVdeg':>7} {'sp_med':>7} {'sp_min':>7}  flag")

for n in NS:
    cmd = (["./build/bench_spmv", "--matrices", "rmat",
             "--orderings", "natural,degree", "--partitions", "1d",
             "--threads", ",".join(map(str, THREADS)),
             "--n", str(n), "--avg_nnz", str(args.avg_nnz),
             "--warmup", str(args.warmup), "--reps", str(args.reps),
             "--out", f"/tmp/sizefx_{n}.csv"])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"N={n} FAILED\n{r.stderr[-2000:]}", file=sys.stderr)
        continue
    rows = { (row["ordering"], row["nthreads"]): row
             for row in csv.DictReader(open(f"/tmp/sizefx_{n}.csv")) }
    for t in map(str, THREADS):
        nat, deg = rows[("natural", t)], rows[("degree", t)]
        nnz, nrows = int(nat["nnz"]), int(nat["nrows"])
        ws = (nnz * 12 + nrows * 16) / 1e6
        cv_nat = float(nat["stdev_ms"]) / float(nat["mean_ms"])
        cv_deg = float(deg["stdev_ms"]) / float(deg["mean_ms"])
        sp_med = float(nat["median_ms"]) / float(deg["median_ms"])
        sp_min = float(nat["min_ms"]) / float(deg["min_ms"])
        flags = []
        if ws < 3 * L3_MB:
            flags.append(f"CACHE-RESIDENT(ws/L3={ws / L3_MB:.1f}x)")
        if max(cv_nat, cv_deg) > 0.20:
            flags.append(f"NOISY(CV={max(cv_nat, cv_deg):.0%})")
        if float(nat["median_ms"]) < (0.5 if t == "8" else 2.0):
            flags.append("TOO-FAST")
        print(f"# {n:>7} {t:>3} {ws:>7.1f} {float(nat['median_ms']):>9.3f} "
              f"{cv_nat:>6.0%} {float(deg['median_ms']):>9.3f} {cv_deg:>6.0%} "
              f"{sp_med:>7.2f} {sp_min:>7.2f}  {';'.join(flags)}")

print("# rule: trust only ws>3xL3, kernel>2ms(1t)/0.5ms(8t), CV<20%, "
      "report min-based within-run speedup, repeat outer x3.")

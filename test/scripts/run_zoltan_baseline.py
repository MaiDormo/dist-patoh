#!/usr/bin/env python3
"""Run Zoltan PHG as a distributed baseline and score it with `score_part`.

`zoltan_part` (built from ``test/apps/zoltan_part.cpp``) loads the same
Matrix Market matrix, exposes it to Zoltan as a compressed-vertex hypergraph,
and writes one 0-based part label per line.  The partition is then re-scored
with ``score_part`` so the numbers are directly comparable with Parkway,
KaHyPar, Mt-KaHyPar, PaToH and Dist-GPU-PaToH.

Usage:
  run_zoltan_baseline.py --mtx f.mtx --k 2 --part /tmp/f.part [--np 4]
  run_zoltan_baseline.py --csv results.csv --out results.csv --k 2
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTDIR)
import baseline_config as config  # noqa: E402
from run_kahypar_baseline import (  # noqa: E402
    matrix_path, score_partition, write_part,
)

ZOLTAN_PART = config.ZOLTAN_PART
DEFAULT_NP = int(os.environ.get("ZOLTAN_NP", "4"))


def run_zoltan(mtx_path, k, part_path, np=DEFAULT_NP, eps=0.05,
               timeout=3600):
    """Run ``mpirun -np np zoltan_part`` and return cut/imb/ms."""
    if not os.path.exists(ZOLTAN_PART):
        raise FileNotFoundError(
            f"zoltan_part not found at {ZOLTAN_PART}; build it with "
            f"-DUSE_ZOLTAN=ON or set ZOLTAN_PART")

    cmd = ["mpirun", "-np", str(np), ZOLTAN_PART,
           "--mtx", os.path.abspath(mtx_path),
           "--k", str(k), "--part", os.path.abspath(part_path),
           "--eps", str(eps)]

    t0 = time.time()
    rc, out, err, timed_out = config.run_command(cmd, timeout)
    if timed_out:
        raise TimeoutError(f"zoltan_part timed out after {timeout}s")
    ms = (time.time() - t0) * 1000.0

    if rc != 0:
        tail = (out or "")[-2000:] + (err or "")[-2000:]
        raise RuntimeError(f"zoltan_part failed ({rc}): {tail}")
    if not os.path.exists(part_path):
        raise RuntimeError(f"zoltan_part did not write {part_path}")

    m = re.search(r"RES:\s+zoltan_cut=(\d+)\s+imb=([\d.eE+-]+)\s+ms=([\d.]+)",
                  out or "")
    self_cut = int(m.group(1)) if m else -1
    self_imb = float(m.group(2)) if m else 0.0
    if m:
        ms = float(m.group(3))

    with open(part_path) as f:
        labels = [int(x) for x in f.read().split()]
    if not labels:
        raise RuntimeError("zoltan_part wrote an empty partition file")

    scored = score_partition(mtx_path, k, part_path)
    return {
        "labels": labels,
        "ms": ms,
        "self_cut": self_cut,
        "self_imb": self_imb,
        "cut": scored["conn"] if scored else -1,
        "imb": scored["imb"] if scored else self_imb,
    }


def update_csv(csv_path, out_path, k, np=DEFAULT_NP, timeout=3600,
               only=None):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)

    only = set(only) if only else None
    for suffix in ("cut", "imb", "ms"):
        name = f"zoltan_{suffix}"
        if name not in fields:
            fields.append(name)

    os.makedirs("/tmp/opencode/parts", exist_ok=True)
    for row in rows:
        name = row["matrix"]
        if only is not None and name not in only:
            continue
        mtx = matrix_path(name)
        if not mtx:
            print(f"skip {name}: matrix not found", flush=True)
            continue
        part = f"/tmp/opencode/parts/{name}.zoltan.k{k}.part"
        print(f"{name} k={k} zoltan: running ...", flush=True)
        try:
            res = run_zoltan(mtx, k, part, np=np, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
            row["zoltan_cut"] = -1
            row["zoltan_imb"] = "0"
            row["zoltan_ms"] = -1
            continue
        row["zoltan_cut"] = res["cut"]
        row["zoltan_imb"] = f"{res['imb']:.4f}"
        row["zoltan_ms"] = f"{res['ms']:.0f}"
        print(f"  cut={res['cut']} (self={res['self_cut']}) "
              f"imb={res['imb']:.3f} ms={res['ms']:.0f}", flush=True)

        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="existing results CSV")
    ap.add_argument("--out", default=None, help="output CSV")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--np", type=int, default=DEFAULT_NP,
                    help="number of MPI ranks")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--only", default=None,
                    help="comma-separated matrix names to run")
    ap.add_argument("--mtx", default=None, help="single-matrix mode")
    ap.add_argument("--part", default=None, help="output part file")
    args = ap.parse_args()

    if args.mtx:
        if not args.part:
            ap.error("--mtx requires --part")
        res = run_zoltan(args.mtx, args.k, args.part, np=args.np,
                         timeout=args.timeout)
        print(f"zoltan: cut={res['cut']} self={res['self_cut']} "
              f"imb={res['imb']:.4f} ms={res['ms']:.0f}")
        return

    if not args.csv:
        ap.error("provide --csv or --mtx")
    only = [x.strip() for x in args.only.split(",")] if args.only else None
    update_csv(args.csv, args.out or args.csv, args.k, np=args.np,
               timeout=args.timeout, only=only)


if __name__ == "__main__":
    main()

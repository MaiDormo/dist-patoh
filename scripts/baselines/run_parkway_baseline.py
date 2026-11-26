#!/usr/bin/env python3
"""Run the Parkway distributed hypergraph partitioner as a baseline.

Parkway is a distributed-memory hypergraph partitioner written in C++/MPI
(Trifunovic, 2004).  This script mirrors what `run_kahypar_baseline.py` does
for KaHyPar: the Matrix Market matrix is symmetrized exactly like
`mm_loader.cpp`, converted to Parkway's binary format, partitioned with `np`
MPI ranks, and the resulting partition is scored with `score_part` on the
same symmetrized column-net hypergraph.

The checked-out Parkway version is the last pre-`dynamic_array`-refactor
commit (1c73375), because the later rewrite silently changed the semantics of
`assign`/`reserve` in the converters and in the partitioner and produces
degenerate partitions.

Usage:
  run_parkway_baseline.py --mtx f.mtx --k 2 --part /tmp/f.part [--np 4]
  run_parkway_baseline.py --csv results.csv --out results.csv --k 2
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTDIR)
import baseline_config as config  # noqa: E402
from run_kahypar_baseline import (  # noqa: E402
    load_symmetric_hypergraph, matrix_path, score_partition, write_part,
)

TESTDIR = config.TESTDIR
PARKWAY_DRIVER = config.PARKWAY_DRIVER
PARKWAY_CONVERTER = config.PARKWAY_CONVERTER
DEFAULT_NP = int(os.environ.get("PARKWAY_NP", "4"))


def write_hmetis(mtx_path, path):
    """Write the symmetrized column-net hypergraph in hMetis format."""
    nverts, nets = load_symmetric_hypergraph(mtx_path)
    with open(path, "w") as f:
        f.write(f"{len(nets)} {nverts} 0\n")
        for net in nets:
            f.write(" ".join(str(v + 1) for v in net))
            f.write("\n")
    return nverts


def run_parkway(mtx_path, k, part_path, np=DEFAULT_NP, eps=0.05, timeout=1800,
                keep_workdir=None):
    """Partition `mtx_path` with Parkway and return (labels, ms, cut).

    Parkway's own cut is recorded for reference only; the returned cut is the
    result of scoring the partition with `score_part`.
    """
    if not os.path.exists(PARKWAY_DRIVER):
        raise RuntimeError(f"Parkway is not built: {PARKWAY_DRIVER}")

    workdir = keep_workdir or tempfile.mkdtemp(prefix="parkway-")
    os.makedirs(workdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(mtx_path))[0]
    hgr = os.path.join(workdir, f"{name}.hgr")
    binfile = hgr + ".bin"
    partfile = f"{binfile}.part.{k}"

    t0 = time.time()
    nverts = write_hmetis(mtx_path, hgr)

    subprocess.run([PARKWAY_CONVERTER, "-form", "1", hgr],
                   cwd=workdir, check=True, capture_output=True, timeout=600)
    subprocess.run([PARKWAY_CONVERTER, "-form", "9", "-np", str(np), binfile],
                   cwd=workdir, check=True, capture_output=True, timeout=600)

    cmd = ["mpirun", "-np", str(np), PARKWAY_DRIVER,
           "-nParts", str(k), "-c", str(eps), binfile]
    rc, out, err, timed_out = config.run_command(cmd, timeout, cwd=workdir)
    if timed_out:
        if keep_workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)
        raise TimeoutError(f"parkway_driver timed out after {timeout}s")
    proc_stdout = out or ""
    if rc != 0:
        tail = proc_stdout[-2000:] + (err or "")[-2000:]
        raise RuntimeError(f"parkway_driver failed ({rc}): {tail}")

    ms = (time.time() - t0) * 1000.0

    if not os.path.exists(partfile):
        raise RuntimeError(f"Parkway did not write {partfile}")

    import array
    with open(partfile, "rb") as f:
        raw = array.array("i")
        raw.fromfile(f, os.path.getsize(partfile) // raw.itemsize)
    labels = raw.tolist()
    if raw.itemsize != 4:
        raise RuntimeError("this platform does not use 32-bit C ints")
    if len(labels) != nverts:
        raise RuntimeError(
            f"Parkway returned {len(labels)} labels for {nverts} vertices")
    if min(labels) < 0 or max(labels) >= k:
        raise RuntimeError(f"Parkway labels outside [0, {k})")

    m = re.search(r"best cut = (\d+)", proc_stdout)
    self_cut = int(m.group(1)) if m else -1

    write_part(labels, part_path)
    scored = score_partition(mtx_path, k, part_path)
    if keep_workdir is None:
        shutil.rmtree(workdir, ignore_errors=True)
    return {
        "labels": labels,
        "ms": ms,
        "self_cut": self_cut,
        "cut": scored["conn"] if scored else -1,
        "imb": scored["imb"] if scored else 0.0,
    }


def update_csv(csv_path, out_path, k, np=DEFAULT_NP, timeout=1800, limit=None,
               only=None):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)

    only = set(only) if only else None

    for suffix in ("cut", "imb", "ms"):
        name = f"parkway_{suffix}"
        if name not in fields:
            fields.append(name)

    os.makedirs("/tmp/opencode/parts", exist_ok=True)
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        name = row["matrix"]
        if only is not None and name not in only:
            continue
        mtx = matrix_path(name)
        if not mtx or not os.path.exists(mtx):
            print(f"skip {name}: matrix not found", flush=True)
            continue
        part = f"/tmp/opencode/parts/{name}.parkway.k{k}.part"
        print(f"{name} k={k} parkway: running ...", flush=True)
        try:
            res = run_parkway(mtx, k, part, np=np, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
            row["parkway_cut"] = -1
            row["parkway_imb"] = "0"
            row["parkway_ms"] = -1
            continue
        row["parkway_cut"] = res["cut"]
        row["parkway_imb"] = f"{res['imb']:.4f}"
        row["parkway_ms"] = f"{res['ms']:.0f}"
        print(f"  cut={res['cut']} (self={res['self_cut']}) "
              f"imb={res['imb']:.3f} ms={res['ms']:.0f}", flush=True)

        # Write after every matrix so a long batch can be interrupted.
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
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-matrix timeout in seconds")
    ap.add_argument("--limit", type=int, default=None,
                    help="only process the first N rows")
    ap.add_argument("--only", default=None,
                    help="comma-separated matrix names to run")
    ap.add_argument("--mtx", default=None, help="single-matrix mode")
    ap.add_argument("--part", default=None, help="output part file")
    args = ap.parse_args()

    if args.mtx:
        if not args.part:
            ap.error("--mtx requires --part")
        res = run_parkway(args.mtx, args.k, args.part, np=args.np,
                          timeout=args.timeout)
        print(f"parkway: cut={res['cut']} self={res['self_cut']} "
              f"imb={res['imb']:.4f} ms={res['ms']:.0f}")
        return

    if not args.csv:
        ap.error("provide --csv or --mtx")
    update_csv(args.csv, args.out or args.csv, args.k, np=args.np,
               timeout=args.timeout, limit=args.limit,
               only=[x.strip() for x in args.only.split(",")] if args.only else None)


if __name__ == "__main__":
    main()

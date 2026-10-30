#!/usr/bin/env python3
"""Add KaHyPar (and re-run Mt-KaHyPar) to the baseline comparison.

Both tools are run on the *same* column-net hypergraph that `score_part` uses:
the Matrix Market matrix is symmetrized exactly like `mm_loader.cpp` does, and
every partition is scored with the unified scorer (`score_part`).  This makes
the numbers comparable with PaToH, METIS, Zoltan and Dist-GPU-PaToH.

The wall-clock time is recorded for reproducibility, but it is not the point
of the comparison (the GPU timings are emulated and only meaningful on the
real HPC centre).

Usage:
  run_kahypar_baseline.py --csv results.csv [--k 2] [--tools kahypar,mtkahypar]
  run_kahypar_baseline.py --mtx f.mtx --k 2 --part /tmp/f.part
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

TESTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE = os.path.join(TESTDIR, "build", "score_part")
PYTHON_BIN = os.path.join(TESTDIR, "python312", "bin", "python3")
SITE_PACKAGES = os.path.join(TESTDIR, "venv_baselines", "lib",
                             "python3.12", "site-packages")
KAHYPAR_CONFIG = os.path.join(TESTDIR, "third_party", "kahypar_config",
                              "km1_kKaHyPar_sea20.ini")
if SITE_PACKAGES not in sys.path:
    sys.path.insert(0, SITE_PACKAGES)

# matrix name -> path (matches results_baselines_vs_dist_patoh.csv)
MATRIX_PATHS = {
    "bcsstk13": os.path.join(TESTDIR, "..", "reorder", "datasets",
                             "bcsstk13", "bcsstk13.mtx"),
    "bcsstk15": os.path.join(TESTDIR, "third_party", "matrices",
                             "bcsstk15.mtx"),
    "bcsstk16": os.path.join(TESTDIR, "third_party", "matrices",
                             "bcsstk16.mtx"),
    "bcsstk17": os.path.join(TESTDIR, "third_party", "matrices",
                             "bcsstk17.mtx"),
    "bcsstk25": os.path.join(TESTDIR, "third_party", "matrices",
                             "bcsstk25.mtx"),
    "bcspwr10": os.path.join(TESTDIR, "..", "reorder", "datasets",
                             "bcspwr10", "bcspwr10.mtx"),
    "sherman5": os.path.join(TESTDIR, "third_party", "matrices",
                             "sherman5.mtx"),
    "psmigr_1": os.path.join(TESTDIR, "third_party", "matrices",
                             "psmigr_1.mtx"),
    "cant": os.path.join(TESTDIR, "..", "reorder", "datasets",
                         "cant", "cant.mtx"),
    "consph": os.path.join(TESTDIR, "third_party", "matrices", "consph.mtx"),
    "torso1": os.path.join(TESTDIR, "third_party", "matrices", "torso1.mtx"),
    "bcsstk30": os.path.join(TESTDIR, "..", "reorder", "datasets",
                             "bcsstk30", "bcsstk30.mtx"),
    "shipsec1": os.path.join(TESTDIR, "..", "reorder", "datasets",
                             "shipsec1", "shipsec1.mtx"),
    "web-Google": os.path.join(TESTDIR, "third_party", "matrices",
                               "web-Google.mtx"),
    "webbase-1M": os.path.join(TESTDIR, "..", "reorder", "datasets",
                               "webbase-1M", "webbase-1M.mtx"),
    "com-youtube": os.path.join(TESTDIR, "third_party", "matrices",
                                "com-youtube.mtx"),
}


def load_symmetric_hypergraph(mtx_path):
    """Return (nverts, nets) where nets[c] = sorted rows in column c.

    Symmetric matrices are expanded to both triangles, matching
    `load_matrix_market` in src/mm_loader.cpp (the scorer's view).
    """
    nverts = nnets = 0
    symmetric = False
    with open(mtx_path) as f:
        for line in f:
            low = line.lower()
            if "symmetric" in low:
                symmetric = True
            if line.startswith("%"):
                continue
            nverts, nnets, _ = [int(x) for x in line.split()[:3]]
            break
        nets = {}
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            r, c = int(p[0]) - 1, int(p[1]) - 1
            if not (0 <= r < nverts and 0 <= c < nnets):
                continue
            nets.setdefault(c, set()).add(r)
            if symmetric and r != c:
                nets.setdefault(r, set()).add(c)
    # A singleton is neutral for the connectivity metric and keeps every net
    # addressable (KaHyPar rejects empty hyperedges).
    return nverts, [sorted(nets.get(c, {c % nverts})) for c in range(nnets)]


def flatten(nets):
    indices = [0]
    pins = []
    for net in nets:
        pins.extend(net)
        indices.append(len(pins))
    return indices, pins


def score_partition(mtx_path, k, part_path):
    p = subprocess.run([SCORE, "--mtx", mtx_path, "--k", str(k),
                        "--part", part_path],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        return None
    m = re.search(r"connectivity=(\d+).*imbalance=([\d.]+)", p.stdout)
    if not m:
        return None
    return {"conn": int(m.group(1)), "imb": float(m.group(2))}


def run_kahypar(mtx_path, k, eps=0.05, seed=42, timeout=3600):
    """Run sequential KaHyPar (direct k-way, km1 objective)."""
    import kahypar

    t0 = time.time()
    nverts, nets = load_symmetric_hypergraph(mtx_path)
    indices, pins = flatten(nets)
    hg = kahypar.Hypergraph(nverts, len(nets), indices, pins, k, [], [])
    ctx = kahypar.Context()
    ctx.loadINIconfiguration(KAHYPAR_CONFIG)
    ctx.setK(k)
    ctx.setEpsilon(eps)
    ctx.setSeed(seed)
    ctx.suppressOutput(True)
    kahypar.partition(hg, ctx)
    ms = (time.time() - t0) * 1000.0
    labels = [hg.blockID(v) for v in range(nverts)]
    return labels, ms, kahypar.connectivityMinusOne(hg)


_MTK_INIT = None


def run_mtkahypar(mtx_path, k, eps=0.05, seed=42, threads=4, timeout=3600):
    """Run Mt-KaHyPar on the same symmetrized column-net hypergraph."""
    global _MTK_INIT
    import mtkahypar

    t0 = time.time()
    nverts, nets = load_symmetric_hypergraph(mtx_path)
    if _MTK_INIT is None:
        _MTK_INIT = mtkahypar.initialize(threads)
    init = _MTK_INIT
    mtkahypar.set_seed(seed)
    ctx = init.context_from_preset(mtkahypar.PresetType.DEFAULT)
    ctx.set_partitioning_parameters(k, eps, mtkahypar.Objective.KM1)
    hg = init.create_hypergraph(ctx, nverts, len(nets), nets)
    phg = hg.partition(ctx)
    ms = (time.time() - t0) * 1000.0
    labels = [phg.block_id(v) for v in range(nverts)]
    return labels, ms, phg.km1()


def write_part(labels, path):
    with open(path, "w") as f:
        f.write("\n".join(str(x) for x in labels))
        f.write("\n")


def run_one(mtx_path, k, tool, part_path):
    if tool == "kahypar":
        labels, ms, self_conn = run_kahypar(mtx_path, k)
    elif tool == "mtkahypar":
        labels, ms, self_conn = run_mtkahypar(mtx_path, k)
    elif tool == "parkway":
        # Imported lazily to avoid a circular module dependency.
        from run_parkway_baseline import run_parkway
        res = run_parkway(mtx_path, k, part_path, np=4)
        return {
            "cut": res["cut"],
            "imb": res["imb"],
            "ms": res["ms"],
            "self_conn": res["self_cut"],
        }
    else:
        raise ValueError(tool)
    write_part(labels, part_path)
    scored = score_partition(mtx_path, k, part_path)
    return {
        "cut": scored["conn"] if scored else -1,
        "imb": scored["imb"] if scored else 0.0,
        "ms": ms,
        "self_conn": self_conn,
    }


def _run_tool_subprocess(mtx_path, k, tool, part_path, timeout):
    """Run one partitioner in a child process so a slow tool can be killed."""
    cmd = [PYTHON_BIN, os.path.abspath(__file__),
           "--mtx", mtx_path, "--k", str(k),
           "--tools", tool, "--part", part_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-500:] + (proc.stderr or "")[-500:]
        raise RuntimeError(f"exit {proc.returncode}: {tail}")
    m = re.search(rf"{re.escape(tool)}: cut=(-?\d+) self=(-?\d+) "
                  rf"imb=([\d.]+) ms=(\d+)", proc.stdout)
    if not m:
        raise RuntimeError(f"could not parse output: {proc.stdout[-500:]}")
    return {
        "cut": int(m.group(1)),
        "self_conn": int(m.group(2)),
        "imb": float(m.group(3)),
        "ms": int(m.group(4)),
    }


def update_csv(csv_path, out_path, k, tools, timeout=900, only=None):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)

    only = set(only) if only else None

    new_fields = []
    for tool in tools:
        for suffix in ("cut", "imb", "ms"):
            name = f"{tool}_{suffix}"
            if name not in fields:
                new_fields.append(name)
    fields = fields + new_fields

    os.makedirs("/tmp/opencode/parts", exist_ok=True)
    for row in rows:
        name = row["matrix"]
        if only is not None and name not in only:
            continue
        mtx = MATRIX_PATHS.get(name)
        if not mtx or not os.path.exists(mtx):
            print(f"skip {name}: matrix not found", flush=True)
            continue
        for tool in tools:
            part = f"/tmp/opencode/parts/{name}.{tool}.k{k}.part"
            print(f"{name} k={k} {tool}: running ...", flush=True)
            try:
                res = _run_tool_subprocess(mtx, k, tool, part, timeout)
            except subprocess.TimeoutExpired:
                print(f"  TIMEOUT after {timeout}s", flush=True)
                row[f"{tool}_cut"] = -1
                row[f"{tool}_imb"] = "0"
                row[f"{tool}_ms"] = -1
                continue
            except Exception as exc:  # noqa: BLE001 - keep the batch alive
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                row[f"{tool}_cut"] = -1
                row[f"{tool}_imb"] = "0"
                row[f"{tool}_ms"] = -1
                continue
            row[f"{tool}_cut"] = res["cut"]
            row[f"{tool}_imb"] = f"{res['imb']:.4f}"
            row[f"{tool}_ms"] = f"{res['ms']:.0f}"
            print(f"  cut={res['cut']} (self={res['self_conn']}) "
                  f"imb={res['imb']:.3f} ms={res['ms']:.0f}", flush=True)

        # Flush after every matrix so a long batch can be interrupted.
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
    ap.add_argument("--csv", default=None,
                    help="existing results CSV to extend")
    ap.add_argument("--out", default=None, help="output CSV")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--tools", default="kahypar,mtkahypar")
    ap.add_argument("--timeout", type=int, default=900,
                    help="per-tool timeout in seconds")
    ap.add_argument("--mtx", default=None, help="single-matrix mode")
    ap.add_argument("--only", default=None,
                    help="comma-separated matrix names to run")
    ap.add_argument("--part", default=None, help="output part file")
    args = ap.parse_args()

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]

    if args.mtx:
        if not args.part:
            ap.error("--mtx requires --part")
        for tool in tools:
            res = run_one(args.mtx, args.k, tool, args.part)
            print(f"{tool}: cut={res['cut']} self={res['self_conn']} "
                  f"imb={res['imb']:.4f} ms={res['ms']:.0f}")
        return

    if not args.csv:
        ap.error("provide --csv or --mtx")
    out = args.out or args.csv
    only = [x.strip() for x in args.only.split(",")] if args.only else None
    update_csv(args.csv, out, args.k, tools, timeout=args.timeout, only=only)


if __name__ == "__main__":
    main()

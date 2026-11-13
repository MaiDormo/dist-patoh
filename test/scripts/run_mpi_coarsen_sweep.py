#!/usr/bin/env python3
"""Run the MPI coarsening-schema sweep and write one CSV row per run.

The sweep is intentionally a screen, not a quality gate: one seed by default.
Use --seeds 3/5 for a confirmation run. The refiner is FM and flow is off so
the comparison isolates the coarsener; switch --refine to impulse to include
the distributed refiner.

Example:
  python3 test/scripts/run_mpi_coarsen_sweep.py \
    --bin test/build/eval_dist_mpi --ranks 4,8 \
    --graphs consph,web-Google --schemas central,owner --modes agg --taus 64
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import time

MATRIX_DIRS = [
    "test/third_party/matrices",
    "/home/elia/university/thesis/test/third_party/matrices",
    "/home/elia/university/thesis/reorder/datasets",
]

DEFAULT_GRAPHS = ["consph", "web-Google", "com-youtube", "torso1", "cant", "shipsec1"]

FIELDS = [
    "name", "np", "schema", "mode", "tau", "seed", "cut", "imb", "balanced",
    "coarse_n", "ms_total", "ms_coarsen", "ms_fold", "ms_local", "ms_refine",
    "migrate", "ints_sent", "comm_ints", "ghost_msgs", "max_pins", "max_net_stored",
    "proj_cut_fine", "fold_cut", "hub_only", "unmatched", "intra_node",
    "inter_node", "max_cluster_w", "wall_s", "rc",
]


def find_matrix(name):
    for d in MATRIX_DIRS:
        for cand in (os.path.join(d, name + ".mtx"),
                     os.path.join(d, name, name + ".mtx")):
            if os.path.exists(cand):
                return cand
    return None


def kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_one(args, name, path, np, schema, mode, tau, seed):
    cmd = [
        "mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(np),
        args.bin, "--mtx", path, "--name", name, "--k", str(args.k),
        "--eps", str(args.eps), "--seed", str(seed), "--seeds", "1",
        "--v-fold", str(args.v_fold), "--coarsen", mode, "--schema", schema,
        "--refine", args.refine, "--tau-net", str(tau), "--hub-cap", str(tau),
        "--cmax-mode", "level", "--merge-frac", "0.6",
        "--node-size", str(args.node_size),
        "--node-local-rounds", str(args.node_local_rounds),
    ]
    if args.refine == "fm":
        cmd += ["--flow", "0"]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout, env=env)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = e.stderr or ""
        rc = 124
    wall = time.monotonic() - t0
    rec = {k: "" for k in FIELDS}
    rec.update(name=name, np=np, schema=schema, mode=mode, tau=tau,
               seed=seed, wall_s=f"{wall:.1f}", rc=rc)
    for line in out.splitlines():
        if line.startswith("RESULT "):
            d = kv(line)
            for k in ("cut", "imb", "balanced", "coarse_n", "ms_total",
                      "ms_coarsen", "ms_fold", "ms_local", "ms_refine",
                      "migrate", "ints_sent", "comm_ints", "ghost_msgs", "max_pins",
                      "max_net_stored"):
                rec[k] = d.get(k, "")
        elif line.startswith("LEVEL "):
            d = kv(line)
            if d.get("phase") == "coarsen":
                for k in ("hub_only", "unmatched", "intra_node", "inter_node"):
                    try:
                        rec[k] = int(rec[k] or 0) + int(d.get(k, 0))
                    except ValueError:
                        pass
                try:
                    rec["max_cluster_w"] = max(int(rec["max_cluster_w"] or 0),
                                               int(d.get("max_cluster_w", 0)))
                except ValueError:
                    pass
            elif d.get("phase") == "fold":
                rec["fold_cut"] = d.get("cut", "")
            elif d.get("phase") == "refine" and d.get("level") == "0":
                rec["proj_cut_fine"] = d.get("proj_cut", "")
    if rc != 0:
        tail = err.strip().splitlines()[-2:] if err.strip() else []
        print(f"FAIL {name} np={np} {schema} {mode} tau={tau} seed={seed} "
              f"rc={rc} {tail}", flush=True)
    else:
        print(f"{name:12s} np={np} {schema:7s} {mode:5s} tau={tau:4d} "
              f"cut={rec['cut']:>8s} coarse={rec['coarse_n']:>6s} "
              f"tot={rec['ms_total']:>7s} coarsen={rec['ms_coarsen']:>7s} "
              f"mig={rec['migrate']:>8s} wall={wall:.0f}s", flush=True)
    return rec


def summarize(path, baseline_schema="central", baseline_mode="agg"):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("rc") == "0" and r.get("cut"):
                rows.append(r)
    if not rows:
        print("no successful rows", file=sys.stderr)
        return
    base = {}
    for r in rows:
        if r["schema"] == baseline_schema and r["mode"] == baseline_mode:
            key = (r["name"], r["np"], r["tau"])
            base[key] = int(r["cut"])
    ratios, times = [], []
    for r in rows:
        key = (r["name"], r["np"], r["tau"])
        if r["schema"] == baseline_schema and r["mode"] == baseline_mode:
            continue
        if key in base and base[key] > 0:
            ratios.append(int(r["cut"]) / base[key])
            print(f"{r['name']:12s} np={r['np']} {r['schema']:7s} "
                  f"{r['mode']:5s} tau={r['tau']:4d} "
                  f"cut_ratio={ratios[-1]:.3f}")
        if r.get("ms_total"):
            times.append(int(r["ms_total"]))
    if ratios:
        geomean = statistics.geometric_mean(ratios)
        print(f"cut geomean vs {baseline_schema}/{baseline_mode}: {geomean:.3f}")
    if times:
        print(f"median ms_total: {statistics.median(times):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="test/build/eval_dist_mpi")
    ap.add_argument("--graphs", default=",".join(DEFAULT_GRAPHS))
    ap.add_argument("--ranks", default="4,8")
    ap.add_argument("--schemas", default="central,owner")
    ap.add_argument("--modes", default="agg")
    ap.add_argument("--taus", default="64")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--v-fold", type=int, default=320)
    ap.add_argument("--refine", default="fm", choices=["fm", "impulse", "hybrid"])
    ap.add_argument("--node-size", type=int, default=4)
    ap.add_argument("--node-local-rounds", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--out", default="test/results_pipeline/mpi_coarsen_sweep.csv")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summarize(args.out)
        return

    ranks = [int(x) for x in args.ranks.split(",") if x]
    schemas = [x for x in args.schemas.split(",") if x]
    modes = [x for x in args.modes.split(",") if x]
    taus = [int(x) for x in args.taus.split(",") if x]
    graphs = [x for x in args.graphs.split(",") if x]

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                done.add((r["name"], r["np"], r["schema"], r["mode"],
                          r["tau"], r["seed"]))
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name in graphs:
            path = find_matrix(name)
            if not path:
                print(f"NOTRUN name={name} reason=absent", flush=True)
                continue
            for np in ranks:
                for schema in schemas:
                    for mode in modes:
                        for tau in taus:
                            for seed in range(1, args.seeds + 1):
                                key = (name, str(np), schema, mode,
                                       str(tau), str(seed))
                                if key in done:
                                    print("SKIP", key, flush=True)
                                    continue
                                rec = run_one(args, name, path, np, schema,
                                              mode, tau, seed)
                                w.writerow(rec)
                                f.flush()


if __name__ == "__main__":
    main()

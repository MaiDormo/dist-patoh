#!/usr/bin/env python3
"""Baseline comparison table: METIS vs our CPU reference (workstream B).

For each matrix x k in {2,8}: convert .mtx to METIS graph (cached), run
gpmetis (ufactor matches our eps: 1.05 for k=2, 1.10 for k=8, objtype=vol,
seed=42), run our bench with --dump_part, score BOTH partitions with
score_part (workstream A fairness rule). Thermal protocol: medians are the
caller's job; per-run wall time recorded here.
Usage: run_baseline_table.py <out_csv> [mtx ...]  (defaults to S+M tiers)
"""
import os
import re
import subprocess
import sys

TESTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPM = os.path.join(TESTDIR, "third_party", "metis", "build-local",
                   "programs", "gpmetis")
BENCH = os.path.join(TESTDIR, "build", "bench_dist_patoh")
SCORE = os.path.join(TESTDIR, "build", "score_part")
CONV = os.path.join(TESTDIR, "scripts", "mtx_to_metis.py")
VENVPY = "/home/elia/university/thesis/reorder/.venv/bin/python"

DEFAULT_MATS = [
    "../reorder/datasets/bcspwr10/bcspwr10.mtx",
    "../reorder/datasets/bcsstk08/bcsstk08.mtx",
    "../reorder/datasets/bcsstk09/bcsstk09.mtx",
    "../reorder/datasets/bcsstk10/bcsstk10.mtx",
    "../reorder/datasets/bcsstk11/bcsstk11.mtx",
    "../reorder/datasets/bcsstk12/bcsstk12.mtx",
    "../reorder/datasets/bcsstk13/bcsstk13.mtx",
    "../reorder/datasets/bcsstk30/bcsstk30.mtx",
    "../reorder/datasets/cant/cant.mtx",
    "third_party/matrices/consph.mtx",
]


def run(cmd, timeout=1200, cwd="/tmp/opencode"):
    import time
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=cwd)
    except subprocess.TimeoutExpired:
        return None, None
    return p, (time.time() - t0) * 1000


def parse_score(out):
    d = {}
    for line in out.splitlines():
        m = re.match(r"cut_net=(\d+) connectivity=(\d+) edge_cut2=(\d+) "
                     r"imbalance=([\d.]+)", line)
        if m:
            d = {"cutnet": int(m.group(1)), "conn": int(m.group(2)),
                 "edge": int(m.group(3)), "imb": float(m.group(4))}
    return d


def main():
    out_csv = sys.argv[1]
    raw = sys.argv[2:] or [os.path.join(TESTDIR, m) for m in DEFAULT_MATS]
    mats = [m if os.path.isabs(m) else os.path.join(TESTDIR, m) for m in raw]
    os.makedirs("/tmp/opencode/parts", exist_ok=True)
    with open(out_csv, "w") as f:
        f.write("matrix,k,metis_ms,metis_cutnet,metis_conn,metis_edge,"
                "metis_imb,ours_ms,ours_cutnet,ours_conn,ours_edge,ours_imb\n")
        for mtx in mats:
            name = os.path.basename(mtx)
            graph = f"/tmp/opencode/parts/{name}.graph"
            if not os.path.exists(graph):
                p, _ = run([VENVPY, CONV, mtx, graph], timeout=300)
                if p is None or p.returncode != 0:
                    print(f"convert FAILED {name}", flush=True)
                    continue
            for k in (2, 8):
                ub = 50 if k == 2 else 100
                row = {"matrix": name, "k": k}
                p, ms = run([GPM, graph, str(k), f"-ufactor={ub}",
                               "-seed=42", "-objtype=vol"], timeout=600)
                part = f"{graph}.part.{k}"
                if p is not None and os.path.exists(part):
                    row["metis_ms"] = f"{ms:.0f}"
                    ps, _ = run([SCORE, "--mtx", mtx, "--k", str(k),
                                   "--part", part], timeout=300)
                    if ps and ps.returncode == 0:
                        for kk, vv in parse_score(ps.stdout).items():
                            row["metis_" + kk] = vv
                ours = f"/tmp/opencode/parts/{name}.k{k}.ours"
                pb, bms = run([BENCH, "--mat", "none", "--mtx", mtx,
                                "--k", str(k), "--dump_part", ours],
                               timeout=1200)
                row["ours_ms"] = f"{bms:.0f}" if bms else "timeout"
                if pb is not None and os.path.exists(ours):
                    ps, _ = run([SCORE, "--mtx", mtx, "--k", str(k),
                                   "--part", ours], timeout=300)
                    if ps and ps.returncode == 0:
                        for kk, vv in parse_score(ps.stdout).items():
                            row["ours_" + kk] = vv
                f.write(",".join(str(row.get(c, "")) for c in
                                 ["matrix", "k", "metis_ms", "metis_cutnet",
                                  "metis_conn", "metis_edge", "metis_imb",
                                  "ours_ms", "ours_cutnet", "ours_conn",
                                  "ours_edge", "ours_imb"]) + "\n")
                f.flush()
                print(f"{name} k={k}: metis={row.get('metis_conn', '?')} "
                      f"({row.get('metis_ms', '?')}ms) "
                      f"ours={row.get('ours_conn', '?')} "
                      f"({row.get('ours_ms', '?')}ms)", flush=True)


if __name__ == "__main__":
    main()

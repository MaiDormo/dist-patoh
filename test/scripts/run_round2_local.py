#!/usr/bin/env python3
"""Run Round 2 local benchmarks: ablation/tight-eps, k-way topology mapping & HBM, comm dedup."""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/elia/university/dist-patoh")
BIN = ROOT / "test/build-local-mpi/eval_dist_mpi"
DOCS = ROOT / "docs"

MATRICES = {
    "bcsstk15": Path("/home/elia/university/thesis/test/third_party/matrices/bcsstk15.mtx"),
    "bcsstk16": Path("/home/elia/university/thesis/test/third_party/matrices/bcsstk16.mtx"),
    "bcsstk18": Path("/home/elia/university/thesis/test/third_party/matrices/bcsstk18.mtx"),
    "bcsstk30": Path("/home/elia/university/thesis/reorder/datasets/bcsstk30/bcsstk30.mtx"),
    "psmigr_1": Path("/home/elia/university/thesis/test/third_party/matrices/psmigr_1.mtx"),
    "sherman5": Path("/home/elia/university/thesis/test/third_party/matrices/sherman5.mtx"),
    "shipsec1": Path("/home/elia/university/thesis/reorder/datasets/shipsec1/shipsec1.mtx"),
    "cant": Path("/home/elia/university/thesis/reorder/datasets/cant/cant.mtx"),
    "consph": Path("/home/elia/university/thesis/test/third_party/matrices/consph.mtx"),
    "com-youtube": Path("/home/elia/university/thesis/test/third_party/matrices/com-youtube.mtx"),
    "web-Google": Path("/home/elia/university/thesis/test/third_party/matrices/web-Google.mtx"),
    "webbase-1M": Path("/home/elia/university/thesis/reorder/datasets/webbase-1M/webbase-1M.mtx"),
}


def parse_result(stdout: str):
    rows = []
    for line in stdout.splitlines():
        if not line.startswith("RESULT "):
            continue
        d = {}
        for tok in line[7:].split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                d[k] = v
        rows.append(d)
    return rows


def run_cmd(np: int, args: list, timeout_s: int = 180):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(np), str(BIN)] + args
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        dt = time.monotonic() - t0
        return proc.returncode, dt, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, time.monotonic() - t0, "", "timeout"


def write_csv(path: Path, rows: list):
    if not rows:
        return
    keys = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_suite_a():
    print("=== Suite A: Round 2 Quality, Net-Dedup, Det-Jet & Ejection Chains (k=2, P=4) ===")
    fast_graphs = ["bcsstk15", "bcsstk16", "bcsstk18", "bcsstk30", "psmigr_1", "sherman5", "com-youtube", "web-Google"]
    big_graphs = ["cant", "consph", "shipsec1", "webbase-1M"]

    r1_best = [
        "--schema", "owner", "--refine", "jet_par", "--fanout", "1",
        "--twohop-dist", "1", "--hub-chunk", "1",
        "--eff-res", "8", "--flow-corridor", "1", "--vcycles", "2", "--deep-mgp", "1",
    ]
    variants = [
        ("r1_base", ["--schema", "owner", "--refine", "hybrid", "--fanout", "1", "--twohop-dist", "1", "--hub-chunk", "1"]),
        ("r1_best", r1_best),
        ("r2_net_dedup", r1_best + ["--net-dedup", "1"]),
        ("r2_det_jet", r1_best + ["--net-dedup", "1", "--det-jet", "1", "--eject-chain", "1"]),
        ("r2_twin_mh", r1_best + ["--net-dedup", "1", "--twin-contract", "1", "--minhash-chunk", "4"]),
        ("r2_combo", r1_best + ["--net-dedup", "1", "--det-jet", "1", "--eject-chain", "1", "--twin-contract", "1", "--minhash-chunk", "4", "--topo-dedup", "1"]),
    ]

    rows = []
    for gname in fast_graphs + big_graphs:
        seeds = [1, 2, 3] if gname in fast_graphs else [1]
        mtx = MATRICES[gname]
        for vname, vargs in variants:
            for sd in seeds:
                rc, dt, out, _ = run_cmd(4, ["--mtx", str(mtx), "--name", gname, "--k", "2", "--eps", "0.05", "--seed", str(sd)] + vargs, timeout_s=180)
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["suite"] = "eps05"
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                    print(
                        f"  [eps=0.05] {gname:11s} s={sd} {vname:13s}: cut={r.get('cut'):>7s} bal={r.get('balanced')} "
                        f"cn={r.get('coarse_n'):>5s} pins={r.get('max_pins'):>7s} t_loc={r.get('ms_local')}ms wall={dt:.2f}s",
                        flush=True,
                    )
                else:
                    rows.append({"suite": "eps05", "name": gname, "seed": str(sd), "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
                    print(f"  [eps=0.05] {gname:11s} s={sd} {vname:13s}: rc={rc} NO RESULT wall={dt:.2f}s", flush=True)

    # Tight balance eps=0.01 check for ejection chains + det_jet
    tight_graphs = ["bcsstk15", "bcsstk18", "psmigr_1", "com-youtube"]
    for gname in tight_graphs:
        mtx = MATRICES[gname]
        for vname, vargs in [("r1_best", r1_best), ("r2_det_jet", r1_best + ["--net-dedup", "1", "--det-jet", "1", "--eject-chain", "1"])]:
            for sd in [1, 2]:
                rc, dt, out, _ = run_cmd(4, ["--mtx", str(mtx), "--name", gname, "--k", "2", "--eps", "0.01", "--seed", str(sd)] + vargs, timeout_s=180)
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["suite"] = "eps01"
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                    print(
                        f"  [eps=0.01] {gname:11s} s={sd} {vname:13s}: cut={r.get('cut'):>7s} imb={r.get('imb')} bal={r.get('balanced')} wall={dt:.2f}s",
                        flush=True,
                    )

    write_csv(DOCS / "round2_ablation_local.csv", rows)


def run_suite_b():
    print("\n=== Suite B: High-k Topology Mapping, Alpha Penalty & 2-Bit HBM Polish (P=8, node_size=4) ===")
    graphs = ["bcsstk30", "cant", "com-youtube", "web-Google"]
    base = [
        "--schema", "owner", "--refine", "jet_par", "--fanout", "1",
        "--twohop-dist", "1", "--hub-chunk", "1", "--net-dedup", "1",
        "--deep-mgp", "1", "--kway-vol-polish", "1", "--node-size", "4", "--seed", "1",
    ]
    variants = [
        ("kway_flat", base + ["--topo-map", "0", "--topo-alpha", "1.0"]),
        ("kway_topo_map", base + ["--topo-map", "1", "--topo-alpha", "1.0"]),
        ("kway_topo_a4", base + ["--topo-map", "1", "--topo-alpha", "4.0"]),
    ]
    rows = []
    for gname in graphs:
        mtx = MATRICES[gname]
        for k in [8, 32, 64]:
            for vname, vargs in variants:
                rc, dt, out, _ = run_cmd(8, ["--mtx", str(mtx), "--name", gname, "--k", str(k), "--eps", "0.05"] + vargs, timeout_s=180)
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                    dev_mb = int(r.get("peak_device_bytes", "0")) / (1024 * 1024)
                    print(
                        f"  {gname:11s} k={k:>2d} {vname:14s}: cut={r.get('cut'):>7s} soed={r.get('comm_vol'):>8s} "
                        f"node_soed={r.get('inter_node_soed'):>7s} dev={dev_mb:.1f}MB ok={r.get('ok')} wall={dt:.2f}s",
                        flush=True,
                    )
                else:
                    rows.append({"name": gname, "k": str(k), "ranks": "8", "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
                    print(f"  {gname:11s} k={k:>2d} {vname:14s}: rc={rc} NO RESULT wall={dt:.2f}s", flush=True)
    write_csv(DOCS / "round2_topo_kway_local.csv", rows)


def run_suite_c():
    print("\n=== Suite C: Network Deduplication & Wire Compression Scaling (P=4,8, node_size=4) ===")
    cases = [
        ("rmat18", ["--synthetic", "rmat", "--scale", "18", "--avg", "8", "--name", "rmat18"]),
        ("cant", ["--mtx", str(MATRICES["cant"]), "--name", "cant"]),
        ("web-Google", ["--mtx", str(MATRICES["web-Google"]), "--name", "web-Google"]),
    ]
    base = [
        "--schema", "owner", "--refine", "jet_par", "--fanout", "1",
        "--twohop-dist", "1", "--hub-chunk", "1", "--net-dedup", "1",
        "--node-size", "4", "--seed", "1", "--eps", "0.05",
    ]
    variants = [
        ("comm_flat", ["--topo-agg", "0", "--topo-dedup", "0"]),
        ("comm_topo_agg", ["--topo-agg", "1", "--topo-dedup", "0"]),
        ("comm_topo_dedup", ["--topo-agg", "0", "--topo-dedup", "1"]),
    ]
    rows = []
    for gname, gargs in cases:
        for np in [4, 8]:
            for k in [2, 8]:
                for vname, vargs in variants:
                    kflags = ["--k", str(k)] + (["--kway-vol-polish", "1"] if k > 2 else [])
                    rc, dt, out, _ = run_cmd(np, gargs + base + kflags + vargs, timeout_s=180)
                    parsed = parse_result(out)
                    if parsed:
                        r = parsed[0]
                        r["variant"] = vname
                        r["rc"] = str(rc)
                        r["wall_s"] = f"{dt:.2f}"
                        rows.append(r)
                        print(
                            f"  {gname:10s} P={np} k={k} {vname:15s}: cut={r.get('cut'):>7s} hash={r.get('hash')} "
                            f"tot_ints={r.get('total_inter_node_ints')} wire_B={r.get('inter_node_bytes')} "
                            f"tot_msgs={r.get('total_inter_node_msgs')} ok={r.get('ok')} wall={dt:.2f}s",
                            flush=True,
                        )
                    else:
                        rows.append({"name": gname, "ranks": str(np), "k": str(k), "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
    write_csv(DOCS / "round2_comm_dedup_local.csv", rows)


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "a"):
        run_suite_a()
    if which in ("all", "b"):
        run_suite_b()
    if which in ("all", "c"):
        run_suite_c()


if __name__ == "__main__":
    main()

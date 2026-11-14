#!/usr/bin/env python3
"""Run clean local ablation, hub-stall, and topology/memory scaling benchmarks."""

import csv
import os
import subprocess
import sys
import time
from collections import defaultdict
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


def run_cmd(np: int, args: list, timeout_s: int = 120):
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


def run_hub_suite():
    print("=== Suite 1: Hub-Stall & Hub-Chunk Ablation ===")
    cases = [
        ("hub20k", 4, ["--synthetic", "hub", "--hub-pins", "20000", "--degree", "2000", "--hub-cap", "64"]),
        ("hub200k", 8, ["--synthetic", "hub", "--hub-pins", "200000", "--degree", "20000", "--hub-cap", "64"]),
    ]
    variants = [
        ("base_owner", ["--schema", "owner", "--refine", "hybrid", "--fanout", "1"]),
        ("base_twostage", ["--schema", "twostage", "--refine", "hybrid", "--fanout", "1"]),
        ("twohop_owner", ["--schema", "owner", "--refine", "hybrid", "--fanout", "1", "--twohop-dist", "1", "--hub-chunk", "1"]),
        ("twohop_jet_par", ["--schema", "owner", "--refine", "jet_par", "--fanout", "1", "--twohop-dist", "1", "--hub-chunk", "1"]),
        ("nofb_owner", ["--schema", "owner", "--refine", "hybrid", "--fanout", "1", "--fallback", "0"]),
        ("nofb_twohop_owner", ["--schema", "owner", "--refine", "hybrid", "--fanout", "1", "--fallback", "0", "--twohop-dist", "1", "--hub-chunk", "1"]),
    ]
    rows = []
    for gname, np, gargs in cases:
        for vname, vargs in variants:
            # Give stalled no-fallback/owner baseline on hub200k a 45s cap so stall is bounded.
            tmo = 45 if (gname == "hub200k" and (vname.startswith("base_") or vname == "nofb_owner")) else 120
            rc, dt, out, _ = run_cmd(np, gargs + vargs + ["--seed", "42", "--name", gname], timeout_s=tmo)
            parsed = parse_result(out)
            if parsed:
                r = parsed[0]
                r["variant"] = vname
                r["rc"] = str(rc)
                r["wall_s"] = f"{dt:.2f}"
                rows.append(r)
                print(
                    f"  {gname} P={np} {vname}: rc={rc} wall={dt:.2f}s cut={r.get('cut')} "
                    f"coarse_n={r.get('coarse_n')} bal={r.get('balanced')} cta_bins={r.get('bins_cta')} max_cta={r.get('max_cta_pins')}",
                    flush=True,
                )
            else:
                rows.append({"name": gname, "ranks": str(np), "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
                print(f"  {gname} P={np} {vname}: rc={rc} wall={dt:.2f}s (no RESULT)", flush=True)
    write_csv(DOCS / "novel_hub_local.csv", rows)


def run_ablation_suite():
    print("\n=== Suite 2: Novel Algorithmic Ablation Matrix ===")
    # Representative small/mid matrices (3 seeds) + larger matrices (1 seed for quick thorough coverage)
    fast_graphs = ["bcsstk15", "bcsstk16", "bcsstk18", "bcsstk30", "psmigr_1", "com-youtube", "web-Google"]
    big_graphs = ["cant", "consph", "webbase-1M"]

    variants_k2 = [
        ("base_twostage", ["--schema", "twostage", "--refine", "hybrid"]),
        ("eff_res", ["--schema", "twostage", "--refine", "hybrid", "--eff-res", "4"]),
        ("jet_par", ["--schema", "twostage", "--refine", "jet_par"]),
        ("flow_corr", ["--schema", "twostage", "--refine", "hybrid", "--flow-corridor", "1"]),
        ("vcycles2", ["--schema", "twostage", "--refine", "hybrid", "--vcycles", "2"]),
        ("overlay3", ["--schema", "twostage", "--refine", "hybrid", "--overlay", "3"]),
        ("combo_k2", [
            "--schema", "twostage", "--twohop-dist", "1", "--hub-chunk", "1",
            "--eff-res", "4", "--refine", "jet_par", "--flow-corridor", "1",
            "--vcycles", "2", "--topo-agg", "1", "--node-size", "4",
        ]),
    ]
    variants_k8 = [
        ("base_twostage", ["--schema", "twostage", "--refine", "hybrid"]),
        ("deep_mgp", ["--schema", "twostage", "--refine", "hybrid", "--deep-mgp", "1"]),
        ("kway_polish", ["--schema", "twostage", "--refine", "hybrid", "--kway-vol-polish", "1"]),
        ("jet_par_k8", ["--schema", "twostage", "--refine", "jet_par", "--kway-vol-polish", "1"]),
        ("combo_k8", [
            "--schema", "twostage", "--twohop-dist", "1", "--hub-chunk", "1",
            "--eff-res", "4", "--refine", "jet_par", "--flow-corridor", "1",
            "--deep-mgp", "1", "--kway-vol-polish", "1", "--topo-agg", "1", "--node-size", "4",
        ]),
    ]

    rows = []
    # k=2, P=4 on fast_graphs with 3 seeds
    for gname in fast_graphs:
        mtx = str(MATRICES[gname])
        for vname, vargs in variants_k2:
            for seed in [42, 43, 44]:
                rc, dt, out, _ = run_cmd(
                    4, ["--mtx", mtx, "--k", "2", "--seed", str(seed), "--name", gname] + vargs, timeout_s=240
                )
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                else:
                    rows.append({"name": gname, "k": "2", "seed": str(seed), "ranks": "4", "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
            sub = [x for x in rows if x["name"] == gname and x["variant"] == vname and x.get("k") == "2"]
            cuts = [int(x["cut"]) for x in sub if x.get("cut") and x.get("ok") == "1"]
            print(f"  k=2 P=4 {gname:11s} {vname:14s}: cuts={cuts}", flush=True)

    # k=2, P=4 on big_graphs (seed 42) comparing base vs combo + jet_par + flow_corr + eff_res
    for gname in big_graphs:
        mtx = str(MATRICES[gname])
        for vname, vargs in variants_k2:
            if vname == "overlay3":
                continue  # 3x trials covered cleanly on fast suite
            rc, dt, out, _ = run_cmd(
                4, ["--mtx", mtx, "--k", "2", "--seed", "42", "--name", gname] + vargs, timeout_s=240
            )
            parsed = parse_result(out)
            if parsed:
                r = parsed[0]
                r["variant"] = vname
                r["rc"] = str(rc)
                r["wall_s"] = f"{dt:.2f}"
                rows.append(r)
                print(
                    f"  k=2 P=4 {gname:11s} {vname:14s}: cut={r.get('cut')} vol={r.get('comm_vol')} wall={dt:.2f}s ok={r.get('ok')}",
                    flush=True,
                )
            else:
                rows.append({"name": gname, "k": "2", "seed": "42", "ranks": "4", "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
                print(f"  k=2 P=4 {gname:11s} {vname:14s}: rc={rc} wall={dt:.2f}s (timeout/no RESULT)", flush=True)

    # k=8, P=8 on representative graphs (3 FEM + 2 Web)
    k8_graphs = ["bcsstk16", "bcsstk30", "cant", "com-youtube", "web-Google"]
    for gname in k8_graphs:
        mtx = str(MATRICES[gname])
        seeds = [42, 43] if gname in ("bcsstk16", "bcsstk30", "com-youtube") else [42]
        for vname, vargs in variants_k8:
            for seed in seeds:
                rc, dt, out, _ = run_cmd(
                    8, ["--mtx", mtx, "--k", "8", "--seed", str(seed), "--name", gname] + vargs, timeout_s=450
                )
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                else:
                    rows.append({"name": gname, "k": "8", "seed": str(seed), "ranks": "8", "variant": vname, "rc": str(rc), "wall_s": f"{dt:.2f}", "ok": "0"})
            sub = [x for x in rows if x["name"] == gname and x["variant"] == vname and x.get("k") == "8"]
            cuts = [int(x["cut"]) for x in sub if x.get("cut") and x.get("ok") == "1"]
            vols = [int(x["comm_vol"]) for x in sub if x.get("comm_vol") and x.get("ok") == "1"]
            print(f"  k=8 P=8 {gname:11s} {vname:14s}: cuts={cuts} soed={vols}", flush=True)

    write_csv(DOCS / "novel_ablation_local.csv", rows)


def run_scaling_suite():
    print("\n=== Suite 3: Virtual Topology, Strong Memory Scaling & HBM Offload Sim ===")
    rows = []
    # P = 1, 2, 4, 8 on rmat18 and cant/web-Google measuring VmHWM, inter/intra-node msgs, topo_agg, sim-hbm-mb
    targets = [
        ("rmat18", ["--synthetic", "rmat", "--scale", "18", "--avg", "8"]),
        ("cant", ["--mtx", str(MATRICES["cant"])]),
        ("web-Google", ["--mtx", str(MATRICES["web-Google"])]),
    ]
    for gname, gargs in targets:
        for np in [1, 2, 4, 8]:
            for vname, extra in [
                ("flat", ["--schema", "twostage", "--node-size", "4", "--topo-agg", "0", "--sim-hbm-mb", "0"]),
                ("topo_agg", ["--schema", "twostage", "--node-size", "4", "--topo-agg", "1", "--sim-hbm-mb", "0"]),
                ("hbm16_offload", ["--schema", "twostage", "--node-size", "4", "--topo-agg", "1", "--sim-hbm-mb", "16"]),
            ]:
                rc, dt, out, _ = run_cmd(np, gargs + extra + ["--k", "2", "--seed", "42", "--name", gname], timeout_s=180)
                parsed = parse_result(out)
                if parsed:
                    r = parsed[0]
                    r["variant"] = vname
                    r["rc"] = str(rc)
                    r["wall_s"] = f"{dt:.2f}"
                    rows.append(r)
                    print(
                        f"  {gname:11s} P={np} {vname:14s}: cut={r.get('cut')} rss_mb={int(r.get('peak_rss_bytes',0))/1e6:.1f} "
                        f"dev_mb={int(r.get('peak_device_bytes',0))/1e6:.2f} off_mb={int(r.get('offload_bytes',0))/1e6:.2f} "
                        f"inter_msg={r.get('inter_node_msgs')} inter_int={r.get('inter_node_ints')} hash={r.get('hash')}",
                        flush=True,
                    )
    write_csv(DOCS / "novel_scaling_local.csv", rows)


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
    print(f"Wrote {len(rows)} rows to {path}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "hub"):
        run_hub_suite()
    if mode in ("all", "ablation"):
        run_ablation_suite()
    if mode in ("all", "scaling"):
        run_scaling_suite()


if __name__ == "__main__":
    main()

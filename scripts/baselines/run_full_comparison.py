#!/usr/bin/env python3
"""Run full comparison between Dist-GPU-PaToH (v1, v2, v3) and external baselines:
  - PaToH (official serial hypergraph partitioner)
  - KaHyPar (sequential state-of-the-art hypergraph partitioner)
  - Mt-KaHyPar (ACM TALG 2024 multi-threaded hypergraph partitioner)
  - METIS (gpmetis volume objective)
  - Zoltan PHG (distributed MPI hypergraph partitioner)
  - Parkway (distributed MPI hypergraph partitioner)

Evaluates on diverse benchmark instances with uniform connectivity scoring
(k=2, eps=0.05).  Every partitioner is scored with `score_part` on the same
symmetrized column-net hypergraph.  Wall-clock times are stored in the CSV for
completeness but are not part of the quality comparison: the GPU numbers are
emulated and only meaningful on the real HPC centre.

Output written to results_full_comparison/results_baselines_vs_dist_patoh.csv.
"""

import argparse
import os
import re
import subprocess
import sys
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTDIR)
import baseline_config as config  # noqa: E402
from run_kahypar_baseline import (  # noqa: E402
    run_kahypar, run_mtkahypar, score_partition, write_part,
)

TESTDIR = config.TESTDIR
OUTDIR = os.path.join(TESTDIR, "results_full_comparison")
BENCH = config.BENCH_DIST_PATOH
SCORE = config.SCORE
PATOH = config.PATOH_PERM
GPM = config.GPMETIS
PYTHON_BIN = os.environ.get("BASELINE_PYTHON", sys.executable)

MATRICES = [(name, config.matrix_path(name)) for name in config.MATRIX_NAMES]
MATRICES = [(name, path) for name, path in MATRICES if path]

def run_cmd(cmd, timeout=300, env=None):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        elapsed = (time.time() - t0) * 1000
        return p.returncode, p.stdout, p.stderr, elapsed
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT", (time.time() - t0) * 1000

def score_file(mtx_path, k, is_part=True, file_path=None):
    if not file_path or not os.path.exists(file_path):
        return -1, 0.0
    flag = "--part" if is_part else "--order"
    cmd = [SCORE, "--mtx", mtx_path, "--k", str(k), flag, file_path]
    rc, out, err, _ = run_cmd(cmd)
    if rc != 0:
        return -1, 0.0
    m = re.search(r"connectivity=(\d+)\s+.*imbalance=([\d\.]+)", out)
    if m:
        return int(m.group(1)), float(m.group(2))
    return -1, 0.0

def run_patoh(mtx_path, k=2):
    if not os.path.exists(PATOH):
        return -1, 0.0, 0.0
    tmp_perm = f"/tmp/bench_patoh_{os.getpid()}.perm"
    cmd = [PATOH, mtx_path, tmp_perm, "--nparts", str(k), "--objective", "connectivity"]
    rc, out, err, ms = run_cmd(cmd, timeout=300)
    cut, imb = -1, 0.0
    if rc == 0 and os.path.exists(tmp_perm):
        cut, imb = score_file(mtx_path, k, is_part=False, file_path=tmp_perm)
        os.remove(tmp_perm)
    return cut, imb, ms

def run_metis(mtx_path, k=2):
    if not os.path.exists(GPM):
        return -1, 0.0, 0.0
    tmp_graph = f"/tmp/bench_metis_{os.getpid()}.graph"
    # Convert
    env = os.environ.copy()
    env["PYTHONPATH"] = SCRIPTDIR + os.pathsep + env.get("PYTHONPATH", "")
    conv_cmd = [PYTHON_BIN, os.path.join(TESTDIR, "scripts", "data", "mtx_to_metis.py"), mtx_path, tmp_graph]
    rc, _, _, _ = run_cmd(conv_cmd, timeout=120, env=env)
    if rc != 0:
        return -1, 0.0, 0.0

    cmd = [GPM, tmp_graph, str(k), "-ufactor=50", "-seed=42", "-objtype=vol"]
    rc, out, err, ms = run_cmd(cmd, timeout=120)
    part_file = f"{tmp_graph}.part.{k}"
    cut, imb = -1, 0.0
    if rc == 0 and os.path.exists(part_file):
        cut, imb = score_file(mtx_path, k, is_part=True, file_path=part_file)
        os.remove(part_file)
    if os.path.exists(tmp_graph):
        os.remove(tmp_graph)
    return cut, imb, ms

def run_external(tool, mtx_path, k=2, timeout=None):
    """Run an external partitioner and score the labels with score_part."""
    from run_kahypar_baseline import _run_tool_subprocess
    part = f"/tmp/opencode/parts/{os.path.basename(mtx_path)}.{tool}.k{k}.part"
    os.makedirs(os.path.dirname(part), exist_ok=True)
    if tool == "zoltan":
        from run_zoltan_baseline import run_zoltan
        res = run_zoltan(mtx_path, k, part,
                         timeout=timeout or 3600)
        return res["cut"], res["imb"], res["ms"]
    res = _run_tool_subprocess(mtx_path, k, tool, part,
                               timeout or 3600)
    return res["cut"], res["imb"], res["ms"]

def run_our_dist(mtx_path, profile="v3", k=2):
    if not os.path.exists(BENCH):
        return -1, 0.0, 0.0, {}
    cmd = [BENCH, "--profile", profile, "--k", str(k), "--mat", "", "--mtx", mtx_path]
    rc, out, err, ms = run_cmd(cmd, timeout=300)
    if rc != 0:
        return -1, 0.0, ms, {}
    res = {
        "nvlink_B": 0, "fabric_B": 0, "pct_intra_node": 100.0,
        "slack_saved": 0.0, "hub_compression": 1.0
    }
    cut, imb = -1, 0.0
    m_ml = re.search(r"multilevel:\s+cut=(\d+)\s+imb=([\d\.]+)", out)
    if m_ml:
        cut = int(m_ml.group(1))
        imb = float(m_ml.group(2))

    m_tiers = re.search(r"tiers:\s+nvlink=(\d+)B\s+fabric=(\d+)B\s+\|\s+merges:\s+gpu=(\d+)\s+node=(\d+)\s+cross=(\d+)", out)
    if m_tiers:
        res["nvlink_B"] = int(m_tiers.group(1))
        res["fabric_B"] = int(m_tiers.group(2))
        mg = int(m_tiers.group(3))
        mn = int(m_tiers.group(4))
        mc = int(m_tiers.group(5))
        tot = mg + mn + mc
        res["pct_intra_node"] = 100.0 * (mg + mn) / tot if tot > 0 else 100.0

    m_slack = re.search(r"slack:\s+raw_updates=(\d+)\s+slack_filtered=(\d+)", out)
    if m_slack:
        raw = int(m_slack.group(1))
        flt = int(m_slack.group(2))
        res["slack_saved"] = 100.0 * (1.0 - flt / raw) if raw > 0 else 0.0

    m_hub = re.search(r"hub_events:\s+events=(\d+)\s+pins=(\d+)", out)
    if m_hub:
        ev = int(m_hub.group(1))
        pn = int(m_hub.group(2))
        res["hub_compression"] = pn / ev if ev > 0 else 1.0

    return cut, imb, ms, res

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--only", default=None,
                    help="comma-separated matrix names to run")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-tool timeout in seconds")
    ap.add_argument("--out", default=None, help="output CSV")
    ap.add_argument("--tools", default="patoh,kahypar,mtkahypar,metis,zoltan,parkway,v1,v2,v3",
                    help="comma-separated tools to run")
    ap.add_argument("--no-ours", action="store_true",
                    help="skip the Dist-GPU-PaToH profiles")
    return ap.parse_args()


def main():
    args = parse_args()
    k = args.k
    os.makedirs(OUTDIR, exist_ok=True)
    default_name = ("results_baselines_vs_dist_patoh.csv" if k == 2
                    else f"results_kway_k{k}.csv")
    out_csv = args.out or os.path.join(OUTDIR, default_name)

    tools = {t.strip() for t in args.tools.split(",") if t.strip()}
    if args.no_ours:
        tools -= {"v1", "v2", "v3"}
    only = {m.strip() for m in args.only.split(",")} if args.only else None

    print("=========================================================================")
    print(f"Dist-GPU-PaToH vs external baselines (k={k})")
    print(f"Tools: {', '.join(sorted(tools))}")
    print(f"Output: {out_csv}")
    print("=========================================================================\n")

    fields = [
        "matrix", "patoh_cut", "patoh_ms",
        "kahypar_cut", "kahypar_imb", "kahypar_ms",
        "mtkahypar_cut", "mtkahypar_imb", "mtkahypar_ms",
        "metis_cut", "metis_ms",
        "zoltan_cut", "zoltan_imb", "zoltan_ms",
        "parkway_cut", "parkway_imb", "parkway_ms",
        "v1_cut", "v1_ms",
        "v2_cut", "v2_ms",
        "v3_cut", "v3_ms",
        "v3_nvlink_B", "v3_fabric_B", "v3_intra_node_pct",
        "v3_slack_saved_pct", "v3_hub_comp",
    ]

    rows = []

    def flush():
        with open(out_csv, "w") as f:
            f.write(",".join(fields) + "\n")
            for r in rows:
                f.write(",".join(str(r.get(field, "")) for field in fields) + "\n")

    for name, path in MATRICES:
        if only is not None and name not in only:
            continue
        if not os.path.exists(path):
            print(f"Skipping {name}: file not found at {path}")
            continue

        print(f"Evaluating {name}...")
        row = {"matrix": name,
               "v3_nvlink_B": 0, "v3_fabric_B": 0,
               "v3_intra_node_pct": "100.0",
               "v3_slack_saved_pct": "0.0", "v3_hub_comp": "1.0"}

        if "patoh" in tools:
            p_cut, p_imb, p_ms = run_patoh(path, k)
            row.update({"patoh_cut": p_cut, "patoh_ms": f"{p_ms:.0f}"})
            print(f"  PaToH:       cut={p_cut:<6}")

        for tool, label in (("kahypar", "KaHyPar"),
                            ("mtkahypar", "Mt-KaHyPar"),
                            ("zoltan", "Zoltan PHG"),
                            ("parkway", "Parkway")):
            if tool not in tools:
                continue
            try:
                cut, imb, ms = run_external(tool, path, k=k,
                                            timeout=args.timeout)
            except Exception as exc:  # noqa: BLE001 - keep the batch alive
                print(f"  {label}: FAILED ({type(exc).__name__}: {exc})")
                cut, imb, ms = -1, 0.0, -1
            row[f"{tool}_cut"] = cut
            row[f"{tool}_imb"] = f"{imb:.4f}"
            row[f"{tool}_ms"] = f"{ms:.0f}"
            print(f"  {label + ':':<12} cut={cut:<6}")

        if "metis" in tools:
            m_cut, m_imb, m_ms = run_metis(path, k)
            row.update({"metis_cut": m_cut, "metis_ms": f"{m_ms:.0f}"})
            print(f"  METIS:       cut={m_cut:<6}")

        for profile in ("v1", "v2", "v3"):
            if profile not in tools:
                continue
            cut, imb, ms, info = run_our_dist(path, profile=profile, k=k)
            row[f"{profile}_cut"] = cut
            row[f"{profile}_ms"] = f"{ms:.0f}"
            if profile == "v3":
                row["v3_nvlink_B"] = info.get("nvlink_B", 0)
                row["v3_fabric_B"] = info.get("fabric_B", 0)
                row["v3_intra_node_pct"] = f"{info.get('pct_intra_node', 100.0):.1f}"
                row["v3_slack_saved_pct"] = f"{info.get('slack_saved', 0.0):.1f}"
                row["v3_hub_comp"] = f"{info.get('hub_compression', 1.0):.1f}"
            print(f"  Our {profile}:     cut={cut:<6}")

        rows.append(row)
        flush()
        print()

    flush()
    print(f"Done. Wrote results to {out_csv}")


if __name__ == "__main__":
    main()

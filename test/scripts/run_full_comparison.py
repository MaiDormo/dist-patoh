#!/usr/bin/env python3
"""Run full comparison between Dist-GPU-PaToH (v1, v2, v3) and external baselines:
  - PaToH (official serial hypergraph partitioner)
  - KaHyPar (sequential state-of-the-art hypergraph partitioner)
  - Mt-KaHyPar (ACM TALG 2024 multi-threaded hypergraph partitioner)
  - METIS (gpmetis volume objective)
  - Parkway (distributed MPI hypergraph partitioner)

Evaluates on diverse benchmark instances with uniform connectivity scoring
(k=2, eps=0.05).  Every partitioner is scored with `score_part` on the same
symmetrized column-net hypergraph.  Wall-clock times are stored in the CSV for
completeness but are not part of the quality comparison: the GPU numbers are
emulated and only meaningful on the real HPC centre.

Output written to test/results_full_comparison/results_baselines_vs_dist_patoh.csv.
"""

import os
import re
import subprocess
import sys
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTDIR)
from run_kahypar_baseline import (  # noqa: E402
    MATRIX_PATHS, run_kahypar, run_mtkahypar, score_partition, write_part,
)

TESTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(TESTDIR, "results_full_comparison")
BENCH = os.path.join(TESTDIR, "build", "bench_dist_patoh")
SCORE = os.path.join(TESTDIR, "build", "score_part")
PATOH = os.path.join(TESTDIR, "..", "reorder", "include", "external", "Reordering-for-blocks", "MtxPerm", "SPARSEBASE", "build", "patoh_perm")
GPM = os.path.join(TESTDIR, "third_party", "metis", "build-local", "programs", "gpmetis")
PYTHON_BIN = os.path.join(TESTDIR, "python312", "bin", "python3")
SITE_PACKAGES = os.path.join(TESTDIR, "venv_baselines", "lib", "python3.12", "site-packages")

MATRICES = [
    # (display_name, path)
    ("bcsstk13", MATRIX_PATHS["bcsstk13"]),
    ("bcsstk15", MATRIX_PATHS["bcsstk15"]),
    ("bcsstk16", MATRIX_PATHS["bcsstk16"]),
    ("bcsstk17", MATRIX_PATHS["bcsstk17"]),
    ("bcsstk25", MATRIX_PATHS["bcsstk25"]),
    ("bcspwr10", MATRIX_PATHS["bcspwr10"]),
    ("sherman5", MATRIX_PATHS["sherman5"]),
    ("psmigr_1", MATRIX_PATHS["psmigr_1"]),
    ("cant", MATRIX_PATHS["cant"]),
    ("consph", MATRIX_PATHS["consph"]),
    ("torso1", MATRIX_PATHS["torso1"]),
    ("bcsstk30", MATRIX_PATHS["bcsstk30"]),
    ("shipsec1", MATRIX_PATHS["shipsec1"]),
    ("web-Google", MATRIX_PATHS["web-Google"]),
    ("webbase-1M", MATRIX_PATHS["webbase-1M"]),
    ("com-youtube", MATRIX_PATHS["com-youtube"]),
]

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
    tmp_perm = f"/tmp/bench_patoh_{os.getpid()}.perm"
    cmd = [PATOH, mtx_path, tmp_perm, "--nparts", str(k), "--objective", "connectivity"]
    rc, out, err, ms = run_cmd(cmd, timeout=300)
    cut, imb = -1, 0.0
    if rc == 0 and os.path.exists(tmp_perm):
        cut, imb = score_file(mtx_path, k, is_part=False, file_path=tmp_perm)
        os.remove(tmp_perm)
    return cut, imb, ms

def run_metis(mtx_path, k=2):
    tmp_graph = f"/tmp/bench_metis_{os.getpid()}.graph"
    # Convert
    env = os.environ.copy()
    env["PYTHONPATH"] = SITE_PACKAGES
    conv_cmd = [PYTHON_BIN, os.path.join(TESTDIR, "scripts", "mtx_to_metis.py"), mtx_path, tmp_graph]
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

def run_external(tool, mtx_path, k=2):
    """Run an external partitioner and score the labels with score_part."""
    part = f"/tmp/opencode/parts/{os.path.basename(mtx_path)}.{tool}.k{k}.part"
    os.makedirs(os.path.dirname(part), exist_ok=True)
    if tool == "parkway":
        from run_parkway_baseline import run_parkway
        res = run_parkway(mtx_path, k, part, np=4)
        return res["cut"], res["imb"], res["ms"]
    runner = run_kahypar if tool == "kahypar" else run_mtkahypar
    labels, ms, self_conn = runner(mtx_path, k)
    write_part(labels, part)
    scored = score_partition(mtx_path, k, part)
    if scored is None:
        return -1, 0.0, ms
    return scored["conn"], scored["imb"], ms

def run_our_dist(mtx_path, profile="v3", k=2):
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

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    out_csv = os.path.join(OUTDIR, "results_baselines_vs_dist_patoh.csv")

    print(f"=========================================================================")
    print(f"Benchmarking Dist-GPU-PaToH against PaToH, KaHyPar, Mt-KaHyPar, METIS, Parkway")
    print(f"Output: {out_csv}")
    print(f"=========================================================================\n")

    fields = [
        "matrix", "patoh_cut", "patoh_ms",
        "kahypar_cut", "kahypar_imb", "kahypar_ms",
        "mtkahypar_cut", "mtkahypar_imb", "mtkahypar_ms",
        "metis_cut", "metis_ms",
        "parkway_cut", "parkway_imb", "parkway_ms",
        "v1_cut", "v1_ms",
        "v2_cut", "v2_ms",
        "v3_cut", "v3_ms",
        "v3_nvlink_B", "v3_fabric_B", "v3_intra_node_pct", "v3_slack_saved_pct", "v3_hub_comp"
    ]

    rows = []

    for name, path in MATRICES:
        if not os.path.exists(path):
            print(f"Skipping {name}: file not found at {path}")
            continue

        print(f"Evaluating {name}...")

        # 1. PaToH
        p_cut, p_imb, p_ms = run_patoh(path)
        print(f"  PaToH:       cut={p_cut:<6}")

        # 2. KaHyPar
        kh_cut, kh_imb, kh_ms = run_external("kahypar", path)
        print(f"  KaHyPar:     cut={kh_cut:<6}")

        # 3. Mt-KaHyPar
        mk_cut, mk_imb, mk_ms = run_external("mtkahypar", path)
        print(f"  Mt-KaHyPar:  cut={mk_cut:<6}")

        # 4. METIS
        m_cut, m_imb, m_ms = run_metis(path)
        print(f"  METIS:       cut={m_cut:<6}")

        # 5. Parkway (distributed MPI)
        pk_cut, pk_imb, pk_ms = run_external("parkway", path)
        print(f"  Parkway:     cut={pk_cut:<6}")

        # 5. v1
        v1_cut, v1_imb, v1_ms, _ = run_our_dist(path, profile="v1")
        print(f"  Our v1:      cut={v1_cut:<6}")

        # 6. v2
        v2_cut, v2_imb, v2_ms, _ = run_our_dist(path, profile="v2")
        print(f"  Our v2:      cut={v2_cut:<6}")

        # 7. v3
        v3_cut, v3_imb, v3_ms, v3_info = run_our_dist(path, profile="v3")
        print(f"  Our v3:      cut={v3_cut:<6} | intra-node={v3_info.get('pct_intra_node', 0):.1f}% | slack_saved={v3_info.get('slack_saved', 0):.1f}%\n")

        row = {
            "matrix": name,
            "patoh_cut": p_cut, "patoh_ms": f"{p_ms:.0f}",
            "kahypar_cut": kh_cut, "kahypar_imb": f"{kh_imb:.4f}", "kahypar_ms": f"{kh_ms:.0f}",
            "mtkahypar_cut": mk_cut, "mtkahypar_imb": f"{mk_imb:.4f}", "mtkahypar_ms": f"{mk_ms:.0f}",
            "metis_cut": m_cut, "metis_ms": f"{m_ms:.0f}",
            "parkway_cut": pk_cut, "parkway_imb": f"{pk_imb:.4f}", "parkway_ms": f"{pk_ms:.0f}",
            "v1_cut": v1_cut, "v1_ms": f"{v1_ms:.0f}",
            "v2_cut": v2_cut, "v2_ms": f"{v2_ms:.0f}",
            "v3_cut": v3_cut, "v3_ms": f"{v3_ms:.0f}",
            "v3_nvlink_B": v3_info.get("nvlink_B", 0),
            "v3_fabric_B": v3_info.get("fabric_B", 0),
            "v3_intra_node_pct": f"{v3_info.get('pct_intra_node', 100.0):.1f}",
            "v3_slack_saved_pct": f"{v3_info.get('slack_saved', 0.0):.1f}",
            "v3_hub_comp": f"{v3_info.get('hub_compression', 1.0):.1f}",
        }
        rows.append(row)

    # Save CSV
    with open(out_csv, "w") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in fields) + "\n")

    print(f"Done. Wrote results to {out_csv}")

if __name__ == "__main__":
    main()

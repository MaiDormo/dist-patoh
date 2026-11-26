#!/usr/bin/env python3
"""Architecture Validation: Comparative evaluation of v1, v2, and v3 Distributed GPU PaToH.

Evaluates synthetic and local Matrix Market benchmarks across:
  - Cut quality and balance constraint satisfaction
  - Execution runtime (ms)
  - Hierarchical communication distribution (NVLink vs Fabric)
  - Locality-first coarsening merge distribution (Intra-GPU, Intra-Node, Cross-Node)
  - 3-state slack filtering update elimination rate (%)
  - Sharded hub coordinator event compression factor (x)
"""

import os
import re
import subprocess
import sys
import time

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(TESTDIR, "build", "bench_dist_patoh")
OUTDIR = os.path.join(TESTDIR, "results_architecture_validation")

BENCHMARKS = [
    # (name, args)
    ("block-20k", ["--mat", "block", "--n", "20000"]),
    ("rmat-20k", ["--mat", "rmat", "--n", "20000"]),
    ("mesh-20k", ["--mat", "mesh", "--n", "20000"]),
    ("bcspwr10", ["--mat", "", "--mtx", os.path.join(TESTDIR, "..", "reorder", "datasets", "bcspwr10", "bcspwr10.mtx")]),
    ("bcsstk13", ["--mat", "", "--mtx", os.path.join(TESTDIR, "..", "reorder", "datasets", "bcsstk13", "bcsstk13.mtx")]),
    ("cant", ["--mat", "", "--mtx", os.path.join(TESTDIR, "..", "reorder", "datasets", "cant", "cant.mtx")]),
    ("consph", ["--mat", "", "--mtx", os.path.join(TESTDIR, "third_party", "matrices", "consph.mtx")]),
    ("torso1", ["--mat", "", "--mtx", os.path.join(TESTDIR, "third_party", "matrices", "torso1.mtx")]),
    ("webbase-1M", ["--mat", "", "--mtx", os.path.join(TESTDIR, "..", "reorder", "datasets", "webbase-1M", "webbase-1M.mtx")]),
]

PROFILES = ["v1", "v2", "v3"]

def run_cmd(cmd, timeout=300):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        elapsed = (time.time() - t0) * 1000
        return p.returncode, p.stdout, p.stderr, elapsed
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT", (time.time() - t0) * 1000

def parse_output(stdout):
    res = {
        "cut": -1,
        "imbalance": 0.0,
        "balanced": 0,
        "time_ms": 0.0,
        "nvlink_B": 0,
        "fabric_B": 0,
        "merges_gpu": 0,
        "merges_node": 0,
        "merges_cross": 0,
        "raw_updates": 0,
        "filtered_updates": 0,
        "hub_events": 0,
        "hub_pins": 0,
    }
    m_ml = re.search(r"multilevel:\s+cut=(\d+)\s+imb=([\d\.]+)\s+bal=(\d+)\s+total=([\d\.]+)ms", stdout)
    if m_ml:
        res["cut"] = int(m_ml.group(1))
        res["imbalance"] = float(m_ml.group(2))
        res["balanced"] = int(m_ml.group(3))
        res["time_ms"] = float(m_ml.group(4))

    m_tiers = re.search(r"tiers:\s+nvlink=(\d+)B\s+fabric=(\d+)B\s+\|\s+merges:\s+gpu=(\d+)\s+node=(\d+)\s+cross=(\d+)", stdout)
    if m_tiers:
        res["nvlink_B"] = int(m_tiers.group(1))
        res["fabric_B"] = int(m_tiers.group(2))
        res["merges_gpu"] = int(m_tiers.group(3))
        res["merges_node"] = int(m_tiers.group(4))
        res["merges_cross"] = int(m_tiers.group(5))

    m_slack = re.search(r"slack:\s+raw_updates=(\d+)\s+slack_filtered=(\d+)", stdout)
    if m_slack:
        res["raw_updates"] = int(m_slack.group(1))
        res["filtered_updates"] = int(m_slack.group(2))

    m_hub = re.search(r"hub_events:\s+events=(\d+)\s+pins=(\d+)", stdout)
    if m_hub:
        res["hub_events"] = int(m_hub.group(1))
        res["hub_pins"] = int(m_hub.group(2))

    return res

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    csv_file = os.path.join(OUTDIR, "architecture_validation_results.csv")
    md_file = os.path.join(OUTDIR, "architecture_validation_summary.md")

    print(f"Starting architecture validation across {len(BENCHMARKS)} benchmarks and {len(PROFILES)} profiles...")
    print(f"Results will be written to {csv_file} and {md_file}\n")

    records = []

    for bname, bargs in BENCHMARKS:
        # Check if file exists if mtx is in bargs
        if "--mtx" in bargs:
            mtx_idx = bargs.index("--mtx") + 1
            if not os.path.exists(bargs[mtx_idx]):
                print(f"Skipping {bname}: file not found at {bargs[mtx_idx]}")
                continue

        for prof in PROFILES:
            cmd = [BENCH, "--profile", prof, "--k", "2"] + bargs
            code, out, err, wall_ms = run_cmd(cmd)
            if code != 0:
                print(f"[{prof}] {bname}: FAILED (code={code}, err={err.strip()})")
                continue

            parsed = parse_output(out)
            total_merges = parsed["merges_gpu"] + parsed["merges_node"] + parsed["merges_cross"]
            intra_node_merges = parsed["merges_gpu"] + parsed["merges_node"]
            pct_intra_node = (100.0 * intra_node_merges / total_merges) if total_merges > 0 else 100.0
            slack_saved = (100.0 * (1.0 - parsed["filtered_updates"] / parsed["raw_updates"])) if parsed["raw_updates"] > 0 else 0.0
            hub_comp = (parsed["hub_pins"] / parsed["hub_events"]) if parsed["hub_events"] > 0 else 1.0

            rec = {
                "benchmark": bname,
                "profile": prof,
                "cut": parsed["cut"],
                "imbalance": parsed["imbalance"],
                "balanced": parsed["balanced"],
                "time_ms": parsed["time_ms"],
                "nvlink_B": parsed["nvlink_B"],
                "fabric_B": parsed["fabric_B"],
                "merges_gpu": parsed["merges_gpu"],
                "merges_node": parsed["merges_node"],
                "merges_cross": parsed["merges_cross"],
                "pct_intra_node": pct_intra_node,
                "raw_updates": parsed["raw_updates"],
                "filtered_updates": parsed["filtered_updates"],
                "slack_saved": slack_saved,
                "hub_events": parsed["hub_events"],
                "hub_pins": parsed["hub_pins"],
                "hub_compression": hub_comp,
            }
            records.append(rec)
            print(f"[{prof:>2}] {bname:<12} | cut={rec['cut']:<6} bal={rec['balanced']} time={rec['time_ms']:>6.0f}ms | "
                  f"intra-node={rec['pct_intra_node']:>5.1f}% | slack_saved={rec['slack_saved']:>5.1f}% | "
                  f"hub_comp={rec['hub_compression']:>5.1f}x")

    # Write CSV
    with open(csv_file, "w") as f:
        keys = list(records[0].keys())
        f.write(",".join(keys) + "\n")
        for r in records:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    # Generate Markdown Summary
    md_lines = []
    md_lines.append("# Distributed GPU PaToH: Architecture Validation Results\n")
    md_lines.append("Comparison of **v1 (Baseline LSH)**, **v2 (Adaptive Fallback)**, and **v3 (Locality-First + Slack Filtered + Sharded Hubs)**.\n")

    # Table 1: Partitioning Quality and Speed
    md_lines.append("## 1. Partitioning Quality and Runtime (k=2, eps=0.05)\n")
    md_lines.append("| Benchmark | Metric | v1 | v2 | v3 | v3 vs v1 Drop |")
    md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")

    benchmarks_present = sorted(list(set(r["benchmark"] for r in records)))
    for b in benchmarks_present:
        recs = {r["profile"]: r for r in records if r["benchmark"] == b}
        v1_cut = recs.get("v1", {}).get("cut", "-")
        v2_cut = recs.get("v2", {}).get("cut", "-")
        v3_cut = recs.get("v3", {}).get("cut", "-")
        diff = ""
        if isinstance(v1_cut, int) and isinstance(v3_cut, int):
            d = ((v3_cut - v1_cut) / v1_cut) * 100.0
            diff = f"{d:+.1f}%"
        md_lines.append(f"| {b} | Cut | {v1_cut} | {v2_cut} | **{v3_cut}** | {diff} |")

        v1_time = recs.get("v1", {}).get("time_ms", 0)
        v2_time = recs.get("v2", {}).get("time_ms", 0)
        v3_time = recs.get("v3", {}).get("time_ms", 0)
        md_lines.append(f"| | Time (ms) | {v1_time:.0f}ms | {v2_time:.0f}ms | {v3_time:.0f}ms | - |")

    # Table 2: Locality and Communication Efficiency in v3
    md_lines.append("\n## 2. Locality and Hardware Tiering in v3 Architecture\n")
    md_lines.append("| Benchmark | Intra-Node Merges (%) | NVLink Bytes | Fabric Bytes | NVLink Share (%) | Slack Saved (%) | Hub Compression |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for b in benchmarks_present:
        r = next((x for x in records if x["benchmark"] == b and x["profile"] == "v3"), None)
        if not r:
            continue
        tot_bytes = r["nvlink_B"] + r["fabric_B"]
        pct_nvlink = (100.0 * r["nvlink_B"] / tot_bytes) if tot_bytes > 0 else 0.0
        hub_str = f"{r['hub_compression']:.1f}x" if r["hub_events"] > 0 else "N/A"
        md_lines.append(f"| {b} | **{r['pct_intra_node']:.1f}%** | {r['nvlink_B']:,} B | {r['fabric_B']:,} B | {pct_nvlink:.1f}% | **{r['slack_saved']:.1f}%** | {hub_str} |")

    with open(md_file, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSummary successfully written to {md_file}")
    print("\n" + "\n".join(md_lines))

if __name__ == "__main__":
    main()

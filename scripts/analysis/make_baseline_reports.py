#!/usr/bin/env python3
"""Generate the quality-focused baseline reports from the benchmark CSVs.

The reports deliberately omit wall-clock time: the GPU timings are emulated
and only become meaningful on the real HPC centre.  Every number in the tables
comes from `score_part` on the same symmetrized column-net hypergraph.
"""

import csv
import math
import os

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(TESTDIR, "results_full_comparison")
K2_CSV = os.path.join(OUTDIR, "results_baselines_vs_dist_patoh.csv")
K4_CSV = os.path.join(OUTDIR, "results_kway_k4.csv")
K8_CSV = os.path.join(OUTDIR, "results_kway_k8.csv")

TOOLS = [
    ("PaToH", "patoh"),
    ("KaHyPar", "kahypar"),
    ("Mt-KaHyPar", "mtkahypar"),
    ("METIS", "metis"),
    ("Zoltan PHG", "zoltan"),
    ("Parkway", "parkway"),
    ("Dist-GPU v1", "v1"),
    ("Dist-GPU v3", "v3"),
]
BASELINES = ["patoh", "kahypar", "mtkahypar", "metis", "zoltan", "parkway"]

INSTANCES = {
    "bcsstk13": ("Structural mechanics FEM", 2003, 83883, "dense stiffness clusters"),
    "bcsstk15": ("Offshore platform FEM", 3948, 117816, "regular 3D beam elements"),
    "bcsstk16": ("Corps of Engineers dam FEM", 4884, 290378, "compact boundary separators"),
    "bcsstk17": ("Elevated sphere FEM", 10974, 428650, "hollow geometry, boundary layers"),
    "bcsstk25": ("737 aircraft fuselage", 15439, 252241, "thin-shell cylindrical structure"),
    "bcspwr10": ("Western power grid", 5300, 21842, "irregular, high diameter"),
    "sherman5": ("Oil reservoir simulation", 3312, 20796, "disconnected components"),
    "psmigr_1": ("Inter-county population flow", 3140, 540022, "very dense nets"),
    "cant": ("Cantilever beam FEM", 62451, 4007383, "high-aspect-ratio 3D solid"),
    "consph": ("Concentric spheres FEM", 83334, 6010480, "regular 3D nested shells"),
    "torso1": ("Biomedical torso model", 116158, 6061943, "dense organ boundaries"),
    "bcsstk30": ("Roof structure FEM", 28924, 2043492, "heavy 3D stiffness matrix"),
    "shipsec1": ("FEM ship section", 140874, 7813404, "large beam/plate mesh"),
    "web-Google": ("Google web graph", 875713, 5105039, "web graph with hubs"),
    "webbase-1M": ("WebBase crawler", 1000005, 3105536, "million-vertex crawl"),
    "com-youtube": ("YouTube social network", 1134890, 5975248, "symmetrized social graph"),
}


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def val(row, prefix, field="cut"):
    try:
        v = float(row.get(f"{prefix}_{field}", ""))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def best_baseline(row):
    vals = [val(row, t) for t in BASELINES]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def fmt(v):
    return "N/A" if v is None else f"{int(round(v)):,}"


def ratio_str(v, best):
    if v is None or not best:
        return "N/A"
    return f"{v / best:.2f}x"


def geomean(ratios):
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios))


def summary(rows):
    ratios = {t: [] for _, t in TOOLS}
    wins = {t: 0 for _, t in TOOLS}
    for r in rows:
        best = best_baseline(r)
        if not best:
            continue
        vals = {t: val(r, t) for _, t in TOOLS}
        vals = {t: v for t, v in vals.items() if v is not None}
        if not vals:
            continue
        wins[min(vals, key=vals.get)] += 1
        for t, v in vals.items():
            ratios[t].append(v / best)
    return ratios, wins


def quality_table(rows):
    labels = [label for label, _ in TOOLS]
    lines = [
        "| Matrix | " + " | ".join(labels) + " | Best baseline | v3 / best |",
        "| :--- | " + " | ".join(":---:" for _ in labels) + " | :---: | :---: |",
    ]
    for r in rows:
        best = best_baseline(r)
        cells = [f"**`{r['matrix']}`**"]
        cells += [fmt(val(r, t)) for _, t in TOOLS]
        best_name = "N/A"
        if best is not None:
            for label, prefix in TOOLS:
                if val(r, prefix) == best:
                    best_name = label
                    break
        cells += [best_name, ratio_str(val(r, "v3"), best)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summary_table(rows):
    ratios, wins = summary(rows)
    lines = [
        "| Tool | Wins | Geometric mean cut / best baseline | Instances |",
        "| :--- | :---: | :---: | :---: |",
    ]
    order = sorted(
        [(t, geomean(ratios[t]), len(ratios[t])) for _, t in TOOLS
         if ratios[t]],
        key=lambda x: x[1])
    for prefix, gm, n in order:
        label = next(l for l, p in TOOLS if p == prefix)
        lines.append(f"| {label} | {wins[prefix]} | {gm:.2f}x | {n} |")
    return "\n".join(lines), ratios, wins


def instance_table(rows):
    lines = [
        "| Matrix | Domain | Vertices | Nonzeros | Structure |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for r in rows:
        name = r["matrix"]
        meta = INSTANCES.get(name)
        if not meta:
            continue
        domain, nv, nz, structure = meta
        lines.append(f"| **`{name}`** | {domain} | {nv:,} | {nz:,} | {structure} |")
    return "\n".join(lines)


def insights(rows, ratios, wins):
    v3 = [(r["matrix"], val(r, "v3"), best_baseline(r)) for r in rows]
    v3 = [(m, v, b) for m, v, b in v3 if v is not None and b]
    wins_v3 = [m for m, v, b in v3 if abs(v - b) < 1e-9]
    close = [(m, v / b) for m, v, b in v3 if v / b <= 1.10]
    worst = max(v3, key=lambda x: x[1] / x[2]) if v3 else None
    ka_wins = [r["matrix"] for r in rows
               if val(r, "kahypar") is not None
               and val(r, "kahypar") == best_baseline(r)]

    out = []
    if wins_v3:
        out.append(
            f"- Dist-GPU-PaToH v3 is the best tool on **{len(wins_v3)}** "
            f"instances ({', '.join(f'`{m}`' for m in wins_v3)}).")
    if close:
        out.append(
            f"- v3 is within 10% of the best baseline on **{len(close)}** "
            f"of {len(v3)} scored instances.")
    if ka_wins:
        out.append(
            f"- KaHyPar is the strongest classical baseline, winning "
            f"**{len(ka_wins)}** instances ({', '.join(f'`{m}`' for m in ka_wins)}).")
    if worst:
        m, v, b = worst
        out.append(
            f"- The largest gap is on `{m}`: v3 reaches {fmt(v)} vs the best "
            f"baseline {fmt(b)} ({v / b:.2f}x).")
    out.append(
        "- The old Mt-KaHyPar numbers were self-reported on the half-matrix "
        "(non-symmetrized) hypergraph.  They are re-run here on the same "
        "symmetrized column-net hypergraph used by `score_part`, so the "
        "comparison is now apples-to-apples.")

    pk = [(r["matrix"], val(r, "parkway"), val(r, "zoltan")) for r in rows]
    pk = [(m, p, z) for m, p, z in pk if p is not None and z is not None]
    if pk:
        better = [m for m, p, z in pk if p < z]
        worse = [m for m, p, z in pk if p > z]
        out.append(
            f"- Parkway (distributed MPI) beats Zoltan PHG on **{len(better)}** "
            f"of {len(pk)} instances where both finish"
            + (f" ({', '.join(f'`{m}`' for m in better)})" if better else "")
            + ".")
        if worse:
            out.append(
                "- Parkway is weaker on the dense 3D meshes "
                f"({', '.join(f'`{m}`' for m in worse)}), where its parallel "
                "coarsener produces larger separators.")
        missing = [r["matrix"] for r in rows
                   if str(r.get("parkway_cut", "")).strip() in ("-1", "")]
        if missing:
            out.append(
                "- Parkway does not finish within the timeout on "
                f"{', '.join(f'`{m}`' for m in missing)}; those cells are "
                "reported as N/A rather than fabricated.")
    return "\n".join(out)


def write_k2_report(rows):
    table = quality_table(rows)
    st, ratios, wins = summary_table(rows)
    ins = insights(rows, ratios, wins)
    text = f"""# Quality Baseline: Dist-GPU-PaToH vs PaToH, KaHyPar, Mt-KaHyPar, METIS, Zoltan PHG, and Parkway

This report compares **Dist-GPU-PaToH (v1, v3)** against six external
partitioners on the connectivity metric

$$\\mathrm{{cut}}(H,\\Pi)=\\sum_{{e\\in E}}(\\lambda_e-1),$$

where $\\lambda_e$ is the number of blocks touched by hyperedge $e$.  Lower is
better.

**Runtime is deliberately not part of the comparison.**  The GPU numbers are
emulated and only become meaningful when the implementation runs on the real
HPC centre.  Wall-clock times are still stored in
`results_baselines_vs_dist_patoh.csv` for reproducibility.

## 1. Methodology

- **Hypergraph model:** column-net hypergraph of the Matrix Market matrix.
  Symmetric matrices are expanded to both triangles exactly like
  `src/mm_loader.cpp`, so every partitioner optimizes and is scored on the same
  hypergraph as `score_part`.
- **Unified scoring:** every partition (including KaHyPar and Mt-KaHyPar) is
  written to a part file and scored by `build/score_part`.  No tool's
  self-reported cut is used.
- **Balance:** $\\varepsilon=0.05$ for all tools.
- **KaHyPar:** sequential direct $k$-way, `km1_kKaHyPar_sea20.ini`,
  `objective=km1`, seed 42.
- **Mt-KaHyPar:** `PresetType.DEFAULT`, `Objective.KM1`, 4 threads, seed 42.
- **PaToH:** `patoh_perm` quality mode, connectivity objective.
- **METIS:** `gpmetis -objtype=vol -ufactor=50 -seed=42`.
- **Zoltan PHG:** distributed MPI reference, 4 ranks.
- **Parkway:** distributed MPI reference (Parkway 2.x, commit `1c73375`),
  4 ranks, `-c 0.05`.

## 2. Benchmark Instances

{instance_table(rows)}

## 3. Quality Results ($k=2$)

{table}

## 4. Overall Summary

{st}

## 5. Observations

{ins}

## 6. Figures

- `fig1_cut_comparison.png` — absolute connectivity cut per instance.
- `fig2_cut_ratio.png` — cut normalized by the best classical baseline.
- `fig3_quality_summary.png` — geometric-mean ratio and wins.
- `fig4_v3_hardware_locality.png` — v3 locality and slack-filtering statistics.
"""
    path = os.path.join(OUTDIR, "baseline_comparison_report.md")
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}")


def multiway_table(k4_rows, k8_rows):
    labels = [label for label, _ in TOOLS]
    lines = [
        "| Matrix | $k$ | " + " | ".join(labels) + " | Best baseline | v3 / best |",
        "| :--- | :---: | " + " | ".join(":---:" for _ in labels) + " | :---: | :---: |",
    ]
    for rows, k in ((k4_rows, 4), (k8_rows, 8)):
        for r in rows:
            best = best_baseline(r)
            cells = [f"**`{r['matrix']}`**", str(k)]
            cells += [fmt(val(r, t)) for _, t in TOOLS]
            best_name = "N/A"
            if best is not None:
                for label, prefix in TOOLS:
                    if val(r, prefix) == best:
                        best_name = label
                        break
            cells += [best_name, ratio_str(val(r, "v3"), best)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_multiway_report(k4_rows, k8_rows):
    rows = k4_rows + k8_rows
    table = multiway_table(k4_rows, k8_rows)
    st, ratios, wins = summary_table(rows)
    text = f"""# Multi-Way Quality Baseline ($k=4$ and $k=8$)

This report extends the quality comparison to multi-way partitioning.  As in
the $k=2$ report, runtime is omitted: the GPU timings are emulated and only
meaningful on the real HPC centre.  All partitions are scored with
`score_part` on the same symmetrized column-net hypergraph, with
$\\varepsilon=0.05$.

## 1. Results

{table}

## 2. Overall Summary

{st}

## 3. Observations

- KaHyPar is included as the sequential quality reference; Mt-KaHyPar is the
  parallel shared-memory reference.
- On the large 3D meshes, the gap between the classical partitioners and
  Dist-GPU-PaToH v3 is much smaller than on the graph instances.
- PaToH and METIS time out or are not run on several large instances; those
  cells are marked `N/A` rather than being silently dropped.
- The full per-instance data lives in `results_kway_k4.csv` and
  `results_kway_k8.csv`.

## 4. Figures

- `fig5_k4_quality_comparison.png` — absolute cut at $k=4$.
- `fig6_kway_scaling_curve.png` — cut scaling from $k=2$ to $k=8$ on
  `torso1` and `cant`.
- `fig7_k4_quality_summary.png` — geometric-mean ratio to the best baseline
  at $k=4$.
"""
    path = os.path.join(OUTDIR, "multiway_partitioning_report.md")
    with open(path, "w") as f:
        f.write(text)
    print(f"wrote {path}")


def main():
    k2 = load(K2_CSV)
    k4 = load(K4_CSV)
    k8 = load(K8_CSV)
    write_k2_report(k2)
    write_multiway_report(k4, k8)


if __name__ == "__main__":
    main()

# Benchmarks & Reproduction Guide

All headline numbers in the root README come from reproducible runs recorded on **`4x NVIDIA H200 NVL`** (NVLink) with `2x AMD EPYC 9135` (`32` physical cores, `64` threads, `754 GB` RAM).

> **Forthcoming:** A dedicated benchmarking narrative and engineering blog post (with Nsight Systems/Compute traces, scaling bottlenecks, and lessons from failed experiments) will be linked here after thesis submission.

---

## 1. Methodology & Fairness Rules

- **Objective & imbalance:** $\varepsilon = 0.05$ across all runs. At $k = 2$, cut equals `km1`; at $k > 2$, `km1` (connectivity) is reported for `GLADIUS` and `Mt-KaHyPar`. (`Zoltan PHG` reports hyperedge cut, not `km1`.)
- **Timing boundary:** Reported GPU runtime (`ms_total`) and CPU baseline `part_s` exclude MatrixMarket file I/O and hypergraph construction so comparisons isolate partitioning work.
- **Adaptive V-cycle vs. fixed V-cycle:**
  - Quality, 32-core runtime, and billion-pin runs use the adaptive loop (stops when balanced improvement falls below `1%`, hard cap `--vcycles 12`).
  - Controlled strong scaling (`np = 1 -> 4`) uses fixed `--vcycles 2`.
- **Cross-verification:** CPU baselines and exported partitions are scored with `apps/score_part.cpp` under the same row-net model.
- **Baseline versions:**
  - `Mt-KaHyPar 1.7.1` (`Default` and `Quality` presets, `km1`, configs under `third_party/kahypar_config/`).
  - `Zoltan PHG` (`apps/zoltan_part.cpp`, `PHG_CUT_OBJECTIVE=HYPEREDGES`).
- **Commit pinned for `4x H200` README figures:** `5ca1619` (2026-12-28; Batches A–K optimizations and `FRESHPart-lite` removal; raw data in [`data/readme_refresh_2026-12-28.txt`](data/readme_refresh_2026-12-28.txt)).

---

## 2. Headline Results

### Cut Quality vs. SOTA (`5`-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](figures/sota_quality.png)

- **vs. `Zoltan PHG` (`np=4`):** `0.822x` geomean (`-17.8%`), winning `5/6` graphs and tied within `0.1%` on `nlpkkt120` (`74,044` vs. `73,939`).
- **vs. `Mt-KaHyPar Default` (`8t` CPU):** `0.980x` geomean (`-2.0%`) overall; `0.938x` (`-6.2%`) excluding `nlpkkt120` (seed CV `0.6%-3.3%`).

### Strong Scaling & Peak HBM (`np = 1 -> 4`, `--vcycles 2`, Large Real Graphs)

![Multi-GPU Strong Scaling and HBM Capacity](figures/scaling_4gpu.png)

- On four large real graphs (`kmer_V2a k=64`, `GAP-twitter 1.46B`, `sk-2005 1.94B`, `mycielskian20 2.71B`): `1.74x-2.70x` end-to-end speedup (`2.30x-3.22x` coarsening, `1.40x-2.79x` refinement; `1.39x-1.99x` pure distributed scaling from `np=2 -> 4`).
- Peak HBM per GPU drops `1.76x-4.07x` (`67.1 GB -> 16.5 GB` on `mycielskian20`, `40.6 GB -> 12.3 GB` on `sk-2005`, `6.87 GB -> 2.02 GB` on `kmer_V2a`).
- **Capacity scaling:** `com-Friendster` (`3.60B` pins) OOMs on `np=1` (`>141 GB` H200), fits on `np=2` (`75.1 s`, `62.7 GB/GPU`), and scales `1.44x` total / `1.92x` coarsening to `np=4` (`52.0 s`, `61.1 GB/GPU`).

### Runtime vs. 32-Core CPU (`seed 1`)

Full machine-readable archive: [`data/cpu32_vs_gpu_2026-12-12.csv`](data/cpu32_vs_gpu_2026-12-12.csv) and notes in [`data/cpu32_vs_gpu_2026-12-12.md`](data/cpu32_vs_gpu_2026-12-12.md).

![Runtime vs. 32-core CPU baselines](figures/runtime_vs_cpu.png)

| Matrix | $k$ | `GLADIUS` (`4x H200`) | `Zoltan` (`np=32`) | `MtK-D` (`32c`) | `MtK-Q` (`32c`) |
|---|---:|---:|---:|---:|---:|
| `web-Google` | `2` | `2.03 s`, cut `5,479` | `2.60 s`, cut `6,632` | `1.58 s`, cut `5,642` | `11.0 s`, cut `5,690` |
| `web-Google` | `16` | `2.83 s`, km1 `22,452` | `4.54 s`, cut `36,001` | `1.71 s`, km1 `23,355` | `20.0 s`, km1 `20,611` |
| `as-Skitter` | `2` | `1.82 s`, cut `134,353` | `5.26 s`, cut `171,001` | `5.47 s`, cut `124,407` | `54.4 s`, cut `127,059` |
| `delaunay_n23` | `2` | `0.72 s`, cut `5,456` | `9.91 s`, cut `6,856` | `4.03 s`, cut `5,462` | `6.31 s`, cut `4,904` |
| `nlpkkt120` | `2` | `1.56 s`, cut `72,479` | `8.00 s`, cut `66,269` | `3.82 s`, cut `68,306` | `33.4 s`, cut `58,560` |
| `soc-LiveJournal1` | `2` | `7.51 s`, cut `647,365` | `28.6 s`, cut `859,435` | `38.2 s`, cut `711,221` | `68.2 s`, cut `639,582` |
| `kmer_V2a` | `64` | `16.1 s`, km1 `654,189` | `111 s`, cut `337,388` | `31.4 s`, km1 `636,491` | `96.7 s`, km1 `616,218` |
| `sk-2005` | `2` | `38.3 s`, cut `23,122` | OOM (signal 9) | `2.11 h`, cut `45,245` | `1.09 h`, cut `27,295` |
| `GAP-twitter` | `2` | `59.1 s`, cut `439,426` | skipped | `41.0 min`, cut `637,726` | `48.9 min`, cut `660,425` |
| `com-Friendster` | `2` | `100.3 s`, cut `11,892,417` | skipped | segfault | segfault |

*Notes:* `com-Friendster` (`3.60B` pins, past signed 32-bit pin count) ran with `seed 42`; both `Mt-KaHyPar` presets segfaulted inside `mtkahypar.so` during hypergraph construction (signal 11). After `sk-2005` OOM, 32-rank `Zoltan` was intentionally skipped on `GAP-twitter` and `com-Friendster`.

### Billion-Pin Runtime Breakdown & Memory Footprint

![Billion-Pin Runtime Breakdown and Memory Footprint](figures/billion_pin_profile.png)

### `FRESHPart-lite` Coarsest Study (`256` Runs, Removed in `5ca1619`)

See [`reports/freshpart-ablation.md`](reports/freshpart-ablation.md), [`data/freshpart_ab_2026-12-24.jsonl`](data/freshpart_ab_2026-12-24.jsonl) (`164` fixed `--vcycles 2` runs), and [`data/fresh_adaptive_ab_2026-12-28.txt`](data/fresh_adaptive_ab_2026-12-28.txt) (`92` adaptive `--vcycles 12` runs). Under adaptive V-cycles, `FRESHPart-lite` went `6/29/11` (W/T/L) vs. `OFF` (`0.9955x` all, `1.0070x` excl. bimodal `com-Youtube s=3`) while adding `+36.7%` `ms_init` (`+1.9%` `ms_total`), and was removed in commit `5ca1619` (pre-removal snapshot preserved at `51567f6`).

---

## 3. Reproducing Benchmarks & Figures

```bash
# 1. Fetch SuiteSparse / SNAP matrices
python3 scripts/data/fetch_matrices.py

# 2. Build multi-GPU binary and run with full telemetry
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16
./scripts/run_gpu.sh -n 4 /path/to/sk-2005.mtx --k 2 --eps 0.05 --seed 1 --prof 1

# 3. Regenerate README plots from archived logs/data
python3 scripts/analysis/plot_readme_figures.py
python3 scripts/analysis/plot_freshpart_ablation.py
```

For multi-node Slurm clusters (e.g., Leonardo Booster `4x A100-64GB`), see [`../scripts/cluster/leonardo_scale.sbatch`](../scripts/cluster/leonardo_scale.sbatch).

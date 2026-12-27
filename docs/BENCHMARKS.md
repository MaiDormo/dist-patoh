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
- **Commit pinned for `4x H200` README figures:** `8fcff48` (2026-12-27; Batches A–I optimizations; raw data in [`data/readme_refresh_2026-12-27.txt`](data/readme_refresh_2026-12-27.txt); bitwise-identical cuts and `km1` vs. `d79b8af` and 2026-12-15 baseline).

---

## 2. Headline Results

### Cut Quality vs. SOTA (`5`-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](figures/sota_quality.png)

- **vs. `Zoltan PHG` (`np=4`):** `0.823x` geomean (`-17.7%`), winning `6/6` graphs (`nlpkkt120`: `73,263` vs. `73,939`).
- **vs. `Mt-KaHyPar Default` (`8t` CPU):** `0.981x` geomean (`-1.9%`) overall; `0.941x` (`-5.9%`) excluding `nlpkkt120` (seed CV `0.3%-3.3%`).

### Strong Scaling & Peak HBM (`np = 1 -> 4`, `--vcycles 2`)

![Multi-GPU Strong Scaling and HBM Capacity](figures/scaling_4gpu.png)

- Above `~50M` pins: `1.43x-2.32x` end-to-end speedup (`1.86x-2.64x` coarsening, `2.40x` refinement on `sk-2005`, `1.91x` refinement on `rmat23`).
- Peak HBM per GPU drops `2.63x-3.88x` (`40.6 GB -> 12.3 GB` on `sk-2005`, `1.9 GB -> 0.5 GB` on `delaunay_n23`).

### Runtime vs. 32-Core CPU (`seed 1`)

Full machine-readable archive: [`data/cpu32_vs_gpu_2026-12-12.csv`](data/cpu32_vs_gpu_2026-12-12.csv) and notes in [`data/cpu32_vs_gpu_2026-12-12.md`](data/cpu32_vs_gpu_2026-12-12.md).

![Runtime vs. 32-core CPU baselines](figures/runtime_vs_cpu.png)

| Matrix | $k$ | `GLADIUS` (`4x H200`) | `Zoltan` (`np=32`) | `MtK-D` (`32c`) | `MtK-Q` (`32c`) |
|---|---:|---:|---:|---:|---:|
| `web-Google` | `2` | `1.89 s`, cut `5,479` | `2.60 s`, cut `6,632` | `1.58 s`, cut `5,642` | `11.0 s`, cut `5,690` |
| `web-Google` | `16` | `2.78 s`, km1 `22,441` | `4.54 s`, cut `36,001` | `1.71 s`, km1 `23,355` | `20.0 s`, km1 `20,611` |
| `as-Skitter` | `2` | `1.88 s`, cut `134,353` | `5.26 s`, cut `171,001` | `5.47 s`, cut `124,407` | `54.4 s`, cut `127,059` |
| `delaunay_n23` | `2` | `0.73 s`, cut `5,456` | `9.91 s`, cut `6,856` | `4.03 s`, cut `5,462` | `6.31 s`, cut `4,904` |
| `nlpkkt120` | `2` | `1.58 s`, cut `72,479` | `8.00 s`, cut `66,269` | `3.82 s`, cut `68,306` | `33.4 s`, cut `58,560` |
| `soc-LiveJournal1` | `2` | `7.48 s`, cut `647,365` | `28.6 s`, cut `859,435` | `38.2 s`, cut `711,221` | `68.2 s`, cut `639,582` |
| `kmer_V2a` | `64` | `16.8 s`, km1 `654,477` | `111 s`, cut `337,388` | `31.4 s`, km1 `636,491` | `96.7 s`, km1 `616,218` |
| `sk-2005` | `2` | `37.5 s`, cut `23,122` | OOM (signal 9) | `2.11 h`, cut `45,245` | `1.09 h`, cut `27,295` |
| `GAP-twitter` | `2` | `60.9 s`, cut `439,426` | skipped | `41.0 min`, cut `637,726` | `48.9 min`, cut `660,425` |
| `com-Friendster` | `2` | `101.3 s`, cut `11,892,417` | skipped | segfault | segfault |

*Notes:* `com-Friendster` (`3.60B` pins, past signed 32-bit pin count) ran with `seed 42`; both `Mt-KaHyPar` presets segfaulted inside `mtkahypar.so` during hypergraph construction (signal 11). After `sk-2005` OOM, 32-rank `Zoltan` was intentionally skipped on `GAP-twitter` and `com-Friendster`.

### Billion-Pin Runtime Breakdown & Memory Footprint

![Billion-Pin Runtime Breakdown and Memory Footprint](figures/billion_pin_profile.png)

### `FRESHPart-lite` Coarsest Ablation (`164` Runs)

See [`reports/freshpart-ablation.md`](reports/freshpart-ablation.md) and [`data/freshpart_ab_2026-12-24.jsonl`](data/freshpart_ab_2026-12-24.jsonl). Summary: `8D` default wins `29.1%` of active coarsest solves (`fr1` `16.4%`, `fr2` `12.7%`) for `+2.6%` geomean total runtime (`+46 ms` `ms_init` on `sk-2005`) and prevented a `+64%` (`58.7k -> 96.5k`) regression on `com-Youtube` `seed=3`.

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

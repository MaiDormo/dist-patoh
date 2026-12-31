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
- **Commit pinned for `4x H200` README figures:** `562e4b4` (2026-12-28; Batches A–K optimizations, `FRESHPart-lite` removal, lazy per-level incidence, parallel `k`-way coarsest tree, early single-GPU `k=2` fold, and dead-code cleanup; raw data in [`data/readme_refresh_2026-12-28.txt`](data/readme_refresh_2026-12-28.txt)).

---

## 2. Headline Results

### Cut Quality vs. SOTA (`5`-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](figures/sota_quality.png)

- **vs. `Zoltan PHG` (`np=4`):** `0.811x` geomean (`-18.9%`), winning `6/6` graphs (including `nlpkkt120` at `73,341` vs. `73,939`).
- **vs. `Mt-KaHyPar Default` (`8t` CPU):** `0.966x` geomean (`-3.4%`) overall, winning `5/6` graphs; `0.924x` (`-7.6%`) excluding `nlpkkt120` (seed CV `0.6%-4.1%`).

### Strong Scaling & Peak HBM (`np = 1 -> 4`, `--vcycles 2`, Large Real Graphs)

![Multi-GPU Strong Scaling and HBM Capacity](figures/scaling_4gpu.png)

- On four large real graphs (`kmer_V2a k=64`, `GAP-twitter 1.46B`, `sk-2005 1.94B`, `mycielskian20 2.71B`): `1.90x-2.77x` end-to-end speedup (`2.34x-3.38x` coarsening, `1.32x-2.71x` refinement; `1.37x-2.21x` pure distributed scaling from `np=2 -> 4`).
- Peak live device HBM per GPU drops `1.89x-4.02x` (`46.2 GB -> 11.5 GB` on `mycielskian20`, `30.1 GB -> 8.8 GB` on `sk-2005`, `5.53 GB -> 1.64 GB` on `kmer_V2a`).
- **Capacity scaling:** `com-Friendster` (`3.60B` pins) OOMs on `np=1` (`>141 GB` H200), fits on `np=2` (`76.2 s`, `41.4 GB/GPU`), and scales `1.49x` total / `1.96x` coarsening to `np=4` (`51.0 s`, `36.8 GB/GPU`).

### Runtime vs. 32-Core CPU (`seed 1`)

Full machine-readable archive: [`data/cpu32_vs_gpu_2026-12-12.csv`](data/cpu32_vs_gpu_2026-12-12.csv) and notes in [`data/cpu32_vs_gpu_2026-12-12.md`](data/cpu32_vs_gpu_2026-12-12.md).

![Runtime vs. 32-core CPU baselines](figures/runtime_vs_cpu.png)

| Matrix | $k$ | `GLADIUS` (`4x H200`) | `Zoltan` (`np=32`) | `MtK-D` (`32c`) | `MtK-Q` (`32c`) |
|---|---:|---:|---:|---:|---:|
| `web-Google` | `2` | `1.57 s`, cut `4,856` | `2.60 s`, cut `6,632` | `1.58 s`, cut `5,642` | `11.0 s`, cut `5,690` |
| `web-Google` | `16` | `2.56 s`, km1 `22,502` | `4.54 s`, cut `36,001` | `1.71 s`, km1 `23,355` | `20.0 s`, km1 `20,611` |
| `as-Skitter` | `2` | `2.97 s`, cut `128,620` | `5.26 s`, cut `171,001` | `5.47 s`, cut `124,407` | `54.4 s`, cut `127,059` |
| `delaunay_n23` | `2` | `0.94 s`, cut `5,529` | `9.91 s`, cut `6,856` | `4.03 s`, cut `5,462` | `6.31 s`, cut `4,904` |
| `nlpkkt120` | `2` | `1.41 s`, cut `74,866` | `8.00 s`, cut `66,269` | `3.82 s`, cut `68,306` | `33.4 s`, cut `58,560` |
| `soc-LiveJournal1` | `2` | `7.34 s`, cut `647,365` | `28.6 s`, cut `859,435` | `38.2 s`, cut `711,221` | `68.2 s`, cut `639,582` |
| `kmer_V2a` | `64` | `15.7 s`, km1 `654,532` | `111 s`, cut `337,388` | `31.4 s`, km1 `636,491` | `96.7 s`, km1 `616,218` |
| `sk-2005` | `2` | `42.9 s`, cut `21,471` | OOM (signal 9) | `2.11 h`, cut `45,245` | `1.09 h`, cut `27,295` |
| `GAP-twitter` | `2` | `64.1 s`, cut `439,426` | skipped | `41.0 min`, cut `637,726` | `48.9 min`, cut `660,425` |
| `com-Friendster` | `2` | `101.7 s`, cut `11,892,417` | skipped | segfault | segfault |

*Notes:* `com-Friendster` (`3.60B` pins, past signed 32-bit pin count) ran with `seed 42`; both `Mt-KaHyPar` presets segfaulted inside `mtkahypar.so` during hypergraph construction (signal 11). After `sk-2005` OOM, 32-rank `Zoltan` was intentionally skipped on `GAP-twitter` and `com-Friendster`.

### Speed vs. Cut Quality Pareto Frontier

![Speed vs. Cut Quality Pareto Frontier](figures/pareto_frontier.png)

- **5 common $k=2$ graphs (all 4 solvers):** `GLADIUS` (`1.00x` rel. time, `1.09x` rel. cut) and `Mt-KaHyPar-Q` (`11.4x`, `1.04x`) form the Pareto frontier; both `Mt-KaHyPar-D` (`2.57x`, `1.11x`) and `Zoltan` (`3.70x`, `1.32x`) are strictly dominated.
- **All 9 completed graphs (incl. billion-pin & high-$k$):** `GLADIUS` (`1.05x` rel. time, `1.06x` rel. cut) is the sole Pareto-optimal solver, dominating both `Mt-KaHyPar-D` (`4.87x`, `1.22x`) and `Mt-KaHyPar-Q` (`15.7x`, `1.10x`), and sits on the per-graph Pareto frontier on `9/9` graphs (`3x` sole winner: `web-Google k=2`, `sk-2005`, `GAP-twitter`).

### Billion-Pin Runtime Breakdown & Memory Footprint

![Billion-Pin Runtime Breakdown and Memory Footprint](figures/billion_pin_profile.png)

### Dolan-Moré Performance Profiles (Time & Cut Quality)

![Dolan-More Performance Profiles](figures/performance_profiles.png)

Across all 9 graphs (`562e4b4` `4× H200 NVL` vs. 32-core CPU archive), GLADIUS is fastest on `8/9` graphs (`89%` at `1.0×`) and finishes `9/9` within `1.5×` of the fastest solver. On cut/`km1` quality, GLADIUS reaches `100%` of graphs within `1.28×` of best (ahead of `Mt-KaHyPar-D`, which reaches `89%` at `1.45×` and finishes `100%` at `2.11×`, and `Mt-KaHyPar-Q`, which finishes `100%` at `1.50×`).

### Throughput & H200 NCU Kernel Memory Roofline

![Throughput and H200 NCU Kernel DRAM Utilization](figures/throughput_and_kernels.png)

### Multi-Node InfiniBand Roofline & Communication Analysis (`2+2 H200 NVL`)

To prepare for `np=4, 16, 32, 64` scaling on CINECA Leonardo Booster (`4× A100-64GB`, `4× HDR100 ≈ 12.5 GB/s` per GPU), GLADIUS was benchmarked across two physical H200 NVL nodes (`isarco01` GPU `0,1` + `isarco02` GPU `1,2`; `200 Gb/s` IB + GPUDirect RDMA, NCCL `2.29`, HPC-X OpenMPI).

![Multi-Node InfiniBand Network Roofline and alltoallv Profile](figures/ib_roofline_and_hist.png)

- **Measured Hockney $\alpha\text{–}\beta$ roofline:** P2P latency $\alpha \approx 23.1\ \mu\text{s}$, unidirectional bandwidth ceiling $\beta \approx 12.27\ \text{GB/s}$ (`18.33 GB/s` for `alltoall`), close to Leonardo's `HDR100` per-GPU link rate. The knee sits between `64 KB` and `1 MB` (`256 KB` = `46%` roof, `1 MB` = `77%` roof).
- **Two distinct traffic regimes:** `web-Google` (`k=2, 16`) sends `53%–60%` of `alltoallv` calls at `<= 64 KB` (latency-bound), whereas `kmer_V2a k=64` (`47.1% > 4 MB`) and `GAP-twitter` (`40.9% > 4 MB`) saturate the IB wire.
- **RMA count exchange (`P >= 32` auto-switch):** Verified clean and bitwise-identical over real IB/OpenMPI (`--rma-counts 0` vs `1`).

![Multi-Node IB Breakdown and Cumulative Optimization Gains](figures/multinode_ib_impact.png)

| Workload (`2+2 IB flat`, seed 1) | `dc4148e` | `9847dea` | Time $\Delta$ | Cut / `km1` $\Delta$ | VRAM $\Delta$ |
|---|---:|---:|---:|---:|---:|
| **`soc-LiveJournal1`** (`k=2 v2`) | `6.84 s` | **`5.38 s`** | **`-21.3%`** | `+0.2%` *(2-seed `-0.6%`)* | **`-39 MB`** |
| **`GAP-twitter`** (`k=2 v2`) | `51.78 s` | **`45.50 s`** | **`-12.1%`** | **`-63.2%`** *(3-seed `-34.9%`)* | **`-1.08 GB`** |
| **`sk-2005`** (`k=2 adapt`) | `52.13 s` | **`48.88 s`** | **`-6.2%`** | **`-19.3%`** (`21,471 → 17,333`) | `+23 MB` |
| **`kmer_V2a`** (`k=64 v2`) | `11.30 s` | **`10.74 s`** | **`-4.9%`** | **`0.0%`** *(exact hash)* | **`+0.0 MB`** |

*Note:* All lossless optimizations (`u8` halo, `4B` prio-free gain pull, dirty-only k-way masks `64e8168`, coarse wire-packing `dc4148e`, and dirty-only 2-way sigs/halos `a976e07`) preserve **100% bitwise-exact `part_hash`** across `4× NVLink`, `2+2 IB flat`, and `2+2 IB two-tier`.

### SpMM (`k=4`, `2+2 IB`, `cuSPARSE`) & Multi-Node Topology (`k=16, S=4`) vs. Mt-KaHyPar & Zoltan

Generated from [`data/spmm_and_multinode_2026-12-31.csv`](data/spmm_and_multinode_2026-12-31.csv) by [`scripts/analysis/plot_spmm_and_topo.py`](../scripts/analysis/plot_spmm_and_topo.py) (commit `a502302`, `bench_spmm_gpu` with `cuSPARSE 32I/32I`). Both `GLADIUS --mode spmm` and `Mt-KaHyPar (deg+diag)` use identical degree weights and diagonal self-pins.

![cuSPARSE SpMM F=64 vs. Block (k=4, 2+2 IB)](figures/spmm_k4_ib_latency.png)

![Multi-Node Inter-Node Traffic (k=16, 4 Nodes x 4 GPUs)](figures/multinode_k16_topo.png)

![Partition Runtime: GLADIUS --mode spmm vs. Mt-KaHyPar and Zoltan](figures/spmm_part_time_vs_speed.png)

- **`k=4` `cuSPARSE SpMM F=64` (`2+2 IB`):** `GLADIUS --mode spmm` delivers **`13.0×` geomean speedup over block** (`web-Google`: `0.26 ms` / `13.9×`, `soc-LiveJournal1`: `8.16 ms` / `4.0×`, `kmer_V2a`: `6.60 ms` / `39.7×`), matches `Mt-KaHyPar (deg+diag, 32t)` (`13.2×` geomean), and auto-skips `sk-2005` in **`0.21 s`** (keeping `28.9 ms` vs `76.4 ms` for `GLADIUS unit`).
- **`k=16, S=4` (`4` nodes × `4` GPUs):** `GLADIUS --mode spmm` (auto `topo_beta = min(node_size, 4) = 4`) beats `Mt-KaHyPar (deg+diag, 32t)` on **`3/3` graphs** — **`−4.4%` geomean `node_km1`** and **`−14.3%` geomean `max_s_inter`** (`−25.6%` on `soc-LiveJournal1`, `1.58×` faster to partition).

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

# 3. Regenerate README & BENCHMARKS figures (shared theme in plot_theme.py)
python3 scripts/analysis/plot_readme_figures.py
python3 scripts/analysis/plot_pareto_frontier.py
python3 scripts/analysis/plot_hpc_profiles.py
python3 scripts/analysis/plot_multinode_comm.py
python3 scripts/analysis/plot_freshpart_ablation.py
```

For multi-node Slurm clusters (e.g., Leonardo Booster `4x A100-64GB`), see [`../scripts/cluster/leonardo_scale.sbatch`](../scripts/cluster/leonardo_scale.sbatch).

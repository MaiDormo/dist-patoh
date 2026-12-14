# dist-patoh

**A GPU-resident distributed-memory multilevel hypergraph partitioner in C++20, CUDA, NCCL, and MPI** designed for irregular and billion-pin hypergraphs that exceed single-GPU memory.

> *M.S. thesis codebase (University of Trento, expected March 2027). Private during thesis writing; public release follows submission.*

---

## Core Architecture

- **Zero-`[n]` / Zero-`[nnets]` GPU Data Model (`src/gpu/`):** Vertices are distributed in 1D contiguous blocks, small hyperedges ($\le 64$ pins) are owned by a single rank, and hub hyperedges ($> 64$ pins) are sharded across incident ranks with sparse peer-to-peer vertex halos — bounding base per-GPU memory to $O((n + m + \text{pins})/P)$.
- **Bitwise-Deterministic Distributed Coarsening (`device_coarsen.cu`, `device_community.cu`):** Weight-normalized heavy-edge affinity ($\text{score} / (w_r + w_c)$), mutual heavy-edge pair acceptance, pair-symmetric tie-breaking, deterministic 64-bit `atomicMax` hub anchors, 2-pass stable arbitration, Top-2 sink candidate retry, `4096`-slot dynamic shared-memory CTA hashing, and exact warp-parallel global sort-and-reduce overflow (`k_ovf2`).
- **GPU Coarsest Solver & Hub-Aware Multi-Pocket Localized FM (`device_coarsest_gpu.cu`, `device_refine_kway.cu`, `device_refine_fm.cu`):** Batched GPU spectral + `FRESHPart-lite` bipartite-Laplacian embedding with geometry/search feedback and Hamming-diverse top-$K$ selection at the coarsest level, followed by degree-bucketed Jet refinement, gain-per-weight rebalancing, and incremental shared-memory multi-pocket localized FM passes scaling to $k = 64$.
- **Scalable Multi-GPU Transport (`device_comm.cu`):** Grow-only device memory pool, direct GPU-to-GPU NCCL `alltoallv`, one-sided MPI-3 RMA count exchange (`P >= 32`), and factorized two-tier intra-node/inter-node rail collectives (`node_comm` + `bridge_comm`).

---

## Benchmarks & Scaling (`4× NVIDIA H200 NVL`, $\varepsilon = 0.05$)

*All GPU benchmarks (cut quality, strong scaling, runtime comparison, speed/quality quadrants, and billion-pin bars) were remeasured on 2026-12-15 on `4× NVIDIA H200 NVL`. Quality, runtime, and billion-pin runs use the adaptive V-cycle loop (a balanced cycle continues while the cut falls by at least 1%, with 12 as the hard cap); strong scaling uses controlled two-cycle runs (`--vcycles 2`). Partitioning runtimes exclude file I/O. Multi-node InfiniBand and physical 8-GPU runs are not yet executed; two-tier multi-node collectives are verified in single-node emulated lanes (`test_device_comm_scalable`).*

### Cut Quality vs. SOTA (5-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](docs/figures/sota_quality.png)

- **vs. Zoltan PHG (`np=4`):** **`0.823×` geomean (−17.7%, mean cut better on all 6/6 graphs)**, including 3D FEM `nlpkkt120` (`73,263` vs. `73,939`).
- **vs. Mt-KaHyPar Default (8t CPU):** **`0.981×` geomean (−1.9%)**, and **`0.941×` (−5.9%)** excluding `nlpkkt120`. Seed CV is `0.3%–3.3%` across all six graphs. On `delaunay_n23` (`5,528` vs. `5,532`) and `soc-LiveJournal1` (`650,340` vs. `688,002`, −5.5%), the 5-seed GPU mean beats 8-thread Mt-KaHyPar Quality.

### Controlled Strong Scaling & Per-GPU HBM Capacity (`np = 1 → 4`)

![Multi-GPU Strong Scaling and HBM Capacity](docs/figures/scaling_4gpu.png)

- Above `~50M` pins (`--vcycles 2`), `np=1 → 4` achieves **`1.60×–2.59×`** end-to-end speedup (**`1.56×–2.48×`** coarsening, **`3.58×`** refinement on `1.94B`-pin `sk-2005`) and **`2.63×–3.87×`** lower peak HBM per GPU (`40.5 GB → 12.3 GB` on `sk-2005`, `1.9 GB → 0.5 GB` on `delaunay_n23`).

### Runtime vs. 32-core CPU (`seed 1`)

![Runtime vs. 32-core CPU baselines](docs/figures/runtime_vs_cpu.png)

Each CPU dot is labeled with its partition time and how many times faster 4× H200 was. A faint line runs from the dist-patoh time to that dot. Times exclude matrix load. The cut-quality figure above is a different configuration: Zoltan `np=4` and Mt-KaHyPar at 8 threads, five GPU seeds. The finished 32-core CPU rows, including the sk-2005 out-of-memory result, are archived in `docs/data/cpu32_vs_gpu_2026-12-12.md` so they do not have to be rerun.

On the smaller graphs the GPU is **`5.1×–23.6×`** faster than Quality. `web-Google` is where Default is faster: **1.58 s** against **2.09 s** at `k=2`, and **1.71 s** against **2.94 s** at `k=16`. `sk-2005` Quality took **1.09 h** against **104.8 s** (**37.5×**); the GPU cut **23,122** is below Quality’s **27,295** (−15.3%) and Default’s **45,245** (−48.9%), and Default took **2.11 h** (**72.4×**). `GAP-twitter` Quality took **48.9 min** against **159.6 s** (**18.4×**), and Default took **41.0 min** (**15.4×**); the GPU cut **439,426** is **31.1%** below Default’s **637,726** and **33.5%** below Quality’s **660,425**. Zoltan at 32 ranks ran out of memory on `sk-2005` and was skipped on `GAP-twitter`.

### Speed and cut quality (`seed 1`, 32 cores)

![Speed and cut quality quadrants](docs/figures/speed_quality_quadrants.png)

Each point is one solver. Both axes are relative to the best solver on each graph, then averaged with a geometric mean. The lower left is best: time 1 and cut 1. Panel A is the five `k=2` graphs where Zoltan and both Mt-KaHyPar presets finished. Panel B adds `web-Google k=16`, `kmer_V2a`, `sk-2005`, and `GAP-twitter`, and drops Zoltan because that binary does not report km1 (and did not finish `sk-2005` or `GAP-twitter`); across all nine graphs, `dist-patoh` sits at **`1.10×` time / `1.06×` quality**, ahead of both `Mt-KaHyPar-D` (`3.61×` / `1.19×`) and `Mt-KaHyPar-Q` (`11.65×` / `1.07×`).

### Billion-Pin & High-$k$ Footprint (`np=4`)

![Billion-Pin Runtime Breakdown and Memory Footprint](docs/figures/billion_pin_profile.png)

| Hypergraph ($k$) | Vertices | Pins | Cut / $\text{km1}$ | Runtime (4× H200) | Peak HBM / GPU |
|---|---:|---:|---:|---:|---:|
| `kmer_V2a` ($k=64$) | `55.0M` | `116.9M` | **`654,477`** (`km1`) | `19.0 s` | `2.0 GB` |
| `sk-2005` ($k=2$) | `50.6M` | `1.94B` | **`23,122`** | `104.8 s` | `12.3 GB` |
| `GAP-twitter` ($k=2$) | `61.6M` | `1.46B` | **`439,426`** | `159.6 s` | `34.7 GB` |
| `com-Friendster` ($k=2$, seed 42) | `65.6M` | `3.60B` | **`11,892,417`** | `245.4 s` | `60.7 GB` |

*Regenerate all figures from verified logs via `python3 scripts/analysis/plot_readme_figures.py`.*

---

## Quick Start

### Build

```bash
# Multi-GPU CUDA + NCCL + MPI build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16

# CPU-only serial reference & unit tests
cmake --preset local-serial && cmake --build --preset local-serial -j 8
```

### Run & Test

```bash
# Partition a MatrixMarket hypergraph on 4 GPUs (sets OMP/NCCL defaults automatically)
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1

# Synthetic RMAT benchmark with phase profiling
./scripts/run_gpu.sh -n 4 --rmat 23 --avg 80 --k 2 --prof 1

# Run full CTest suite (serial + np=1..4 GPU self-check & bitwise determinism; 9/9 on 4 GPUs)
./scripts/run_gpu.sh --ctest
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/gpu/` | Pure-GPU distributed multilevel engine (`device_dist_graph`, `device_comm`, `device_halo`, `device_community`, `device_coarsen`, `device_contract`, `device_dedup`, `device_init_bisect`, `device_coarsest_gpu`, `device_refine`, `device_refine_fm`, `device_refine_kway`, `device_vcycle`) |
| `src/mpi/` | Host-side distributed `DistGraph` and parallel MatrixMarket/RMAT loaders (`mpi_dist`, shared with CPU-only `zoltan_part`) |
| `src/serial/`, `src/io/` | Serial multilevel reference partitioner, MatrixMarket/CSR utilities, and synthetic generators |
| `apps/` | `eval_gpu` (main multi-GPU partitioner CLI driver), `bench_dist_patoh`, `score_part`, optional `zoltan_part` |
| `tests/` | Serial unit & parity suite (`check_dist_patoh`, 58 checks) and GPU self-check/determinism harness (`gpu_self_check`) |
| `scripts/` | Unified launcher (`run_gpu.sh`), Slurm template (`cluster/eval_gpu.sbatch`), baselines, figure generation (`analysis/plot_readme_figures.py`), and data utilities |
| `docs/` | Architecture guides (`docs/architecture/`), experimental reports (`docs/reports/23-quality-determinism-and-billion-pin-upgrades.md`, `19-pruned-experiments-graveyard.md`), and figures (`docs/figures/`) |

---

## Pre-Release Checklist

Before making the repository public after thesis submission:
- Strip internal cluster identifiers (`vella.edu`, hostnames, `/home/elia` paths) from `AGENTS.md` and historical reports.
- Add a `LICENSE` and verify a clean-checkout public build.

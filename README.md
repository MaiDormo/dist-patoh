# dist-patoh

**A GPU-resident distributed-memory multilevel hypergraph partitioner in C++20, CUDA, NCCL, and MPI** designed for irregular and billion-pin hypergraphs that exceed single-GPU memory.

> *M.S. thesis codebase (University of Trento, expected March 2027). Private during thesis writing; public release follows submission.*

---

## Core Architecture

- **Zero-`[n]` / Zero-`[nnets]` GPU Data Model (`src/gpu/`):** Vertices are distributed in 1D contiguous blocks, small hyperedges ($\le 64$ pins) are owned by a single rank, and hub hyperedges ($> 64$ pins) are sharded across incident ranks with sparse peer-to-peer vertex halos — bounding base per-GPU memory to $O((n + m + \text{pins})/P)$.
- **Bitwise-Deterministic Distributed Coarsening (`device_coarsen.cu`, `device_community.cu`):** Weight-normalized heavy-edge affinity ($\text{score} / (w_r + w_c)$), pair-symmetric tie-breaking, deterministic 64-bit `atomicMax` hub anchors, 2-pass stable arbitration, Top-2 sink candidate retry, `4096`-slot dynamic shared-memory CTA hashing, and exact warp-parallel global sort-and-reduce overflow (`k_ovf2`).
- **GPU Coarsest Solver & Hub-Aware Multi-Pocket Localized FM (`device_coarsest_gpu.cu`, `device_refine_fm.cu`):** Batched GPU spectral + `FRESHPart-lite` bipartite-Laplacian embedding with geometry/search feedback at the coarsest level, followed by Jet refinement and strictly monotonic, conflict-free multi-pocket localized FM passes scaling to $k = 64$.
- **Scalable Multi-GPU Transport (`device_comm.cu`):** Grow-only device memory pool, direct GPU-to-GPU NCCL `alltoallv`, one-sided MPI-3 RMA count exchange (`P >= 32`), and factorized two-tier intra-node/inter-node rail collectives (`node_comm` + `bridge_comm`).

---

## Benchmarks & Scaling (`4× NVIDIA H200 NVL`, $\varepsilon = 0.05$)

*Quality, scaling, and the `kmer_V2a`, `sk-2005`, and `com-Friendster` rows were measured on a single 4× H200 NVL node (`main` @ `5b59098`, `--vcycles 2`). The `GAP-twitter` row is the same setup on `0dccfbc`: the cut is unchanged and the runtime is `60.4 s`. Partitioning runtimes exclude file I/O. Multi-node InfiniBand and physical 8-GPU runs are not yet executed; two-tier multi-node collectives are verified in single-node emulated lanes (`test_device_comm_scalable`).*

### Cut Quality vs. SOTA (5-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](docs/figures/sota_quality.png)

- **vs. Zoltan PHG (`np=4`):** **`0.851×` geomean (-14.9%, winning 5/6 graphs)**.
- **vs. Mt-KaHyPar Default (8t CPU):** **`1.014×` geomean** (**`0.974×` / -2.6%** excluding 3D FEM `nlpkkt120`), with `1.4%–2.6%` seed CV on 5/6 graphs and best cuts beating **Mt-KaHyPar Quality** on `web-Google k=2` (`4,812` vs. `4,884`), `soc-LiveJournal1` (`683,558` vs. `688,002`), and `sk-2005` (`34,071` vs. `~39,900`).

### Controlled Strong Scaling & Per-GPU HBM Capacity (`np = 1 → 4`)

![Multi-GPU Strong Scaling and HBM Capacity](docs/figures/scaling_4gpu.png)

- Above `~50M` pins, `np=1 → 4` achieves **`1.50×–2.06×`** end-to-end speedup (**`1.82×–2.32×`** coarsening, **`3.33×`** refinement on `1.94B`-pin `sk-2005`) and **`2.35×–3.57×`** lower peak HBM per GPU (`45.6 GB → 12.8 GB` on `sk-2005`).

### Billion-Pin & High-$k$ Footprint (`np=4`)

![Billion-Pin Runtime Breakdown and Memory Footprint](docs/figures/billion_pin_profile.png)

| Hypergraph ($k$) | Vertices | Pins | Cut / $\text{km1}$ | Runtime (4× H200) | Peak HBM / GPU |
|---|---:|---:|---:|---:|---:|
| `kmer_V2a` ($k=64$) | `55.0M` | `116.9M` | **`740,656`** (`km1`) | `12.5 s` | `2.6 GB` |
| `sk-2005` ($k=2$) | `50.6M` | `1.94B` | **`34,071`** | `34.2 s` | `12.8 GB` |
| `GAP-twitter` ($k=2$) | `61.6M` | `1.46B` | **`1,902,786`** | `60.4 s` | `42.7 GB` |
| `com-Friendster` ($k=2$) | `65.6M` | `3.60B` | **`12,457,106`** | `161.9 s` | `59.0 GB` |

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
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1 --vcycles 2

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

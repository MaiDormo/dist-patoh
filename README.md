# dist-patoh

GPU-resident distributed-memory multilevel hypergraph partitioner written in **C++17, CUDA, NCCL, and MPI**, designed for irregular and billion-pin hypergraphs that exceed single-GPU memory.

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%7C%20sm__89%20%7C%20sm__90-76b900?style=flat-square)
![NCCL](https://img.shields.io/badge/NCCL-multi--GPU-76b900?style=flat-square)
![MPI](https://img.shields.io/badge/MPI-OpenMPI%20%2F%20HPC--X-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)
![Thesis](https://img.shields.io/badge/M.Sc.%20Thesis-University%20of%20Trento-lightgrey?style=flat-square)

> M.Sc. thesis codebase (University of Trento, expected March 2027). A full benchmarking write-up and blog post covering profiling traces, ablations, and failure cases will follow submission.

---

## Highlights (`4x NVIDIA H200 NVL`, $\varepsilon = 0.05$)

- **Beats CPU & MPI baselines at scale:** On `sk-2005` (`1.94B` pins, `k=2`), finishes in **`57.3 s`** vs. **`1.09 h`** (`68.5x` faster) for 32-core `Mt-KaHyPar-Q` and **`2.11 h`** (`132.4x` faster) for `Mt-KaHyPar-D`, with a **lower cut** (`23,122` vs. `27,295` / `45,245`). `Zoltan PHG` (`np=32`) ran out of memory.
- **Handles `3.6B`-pin graphs on 4 GPUs:** Partitions `com-Friendster` (`65.6M` vertices, `3.60B` pins, `k=2`) in **`114.9 s`** at `60.7 GB` peak HBM per GPU, where 32-core `Mt-KaHyPar` segfaulted during graph construction.
- **Competitive cut quality:** Across 6 benchmark graphs (`5`-seed mean, `np=4`), achieves **`0.823x`** geomean cut vs. `Zoltan PHG` (`-17.7%`, winning `6/6`) and **`0.981x`** geomean cut vs. 8-thread `Mt-KaHyPar Default` (`-1.9%`).
- **Deterministic multi-GPU execution:** Bitwise-reproducible cuts and `part_hash` across repeated runs (`ctest` determinism suite at `np=1, 2, 4, 8`).

---

## Pipeline Overview

```mermaid
flowchart TD
    A["Parallel MatrixMarket / RMAT Loader (src/mpi/)"] --> B["GPU Upload + Build Incidence CSR (free host DistGraph)"]
    B --> C{"k > 2?"}
    C -- "k = 2 or direct k-way (k <= 64)" --> D["Distributed GPU Coarsening\n(heavy-edge + 3-tier hash + hub anchors)"]
    C -- "recursive bisection fallback" --> E["Communicator Split (deep_mgp)\nrecurse on sub-communicators"]
    E --> D
    D --> F["Coarsest Solver\n(spectral + FRESHPart-lite 8D + Hamming top-K)"]
    F --> G["Uncoarsening + Refinement\n(uint16 Jet, rebalance, multi-pocket FM)"]
    G --> H{"Adaptive V-Cycle\n(gain >= 1%, max 12)"}
    H -- "continue" --> D
    H -- "converged" --> I["Cut / km1 / Imbalance + 64-bit part_hash"]
```

Key design choices (full walkthrough in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)):

- **Zero-`[n]` / zero-`[nnets]` distributed model:** 1D contiguous vertex blocks, majority-pin single-owner small hyperedges ($\le 64$ pins), sharded hub hyperedges ($> 64$ pins), and sparse vertex halos keep base per-GPU memory at $O((n + m + \text{pins}) / P)$.
- **3-tier deterministic coarsening:** Per-warp `256`-slot hash table, block-level `2048`/`4096`-slot dynamic shared-memory fallback (`64 KiB`), and exact sort-and-reduce overflow (`k_ovf2`), with weight-normalized heavy-edge affinity, mutual pairing, and 64-bit `atomicMax` hub anchors.
- **Coarsest solver (`FRESHPart-lite`):** Batched GPU spectral + `8D` bipartite-Laplacian embeddings (`32` projections) with Hamming-diverse top-$K$ selection (`device_coarsest_*.cu`).
- **Multi-pocket GPU refinement:** Degree-bucketed Jet refinement with compact `uint16_t` net signatures, gain-per-weight rebalancing, and conflict-free colored shared-memory multi-pocket localized FM scaling to $k = 64$.
- **Scalable transport & memory pool:** Grow-only device memory pool, direct NCCL `alltoallv`, MPI-3 RMA count exchange (`P >= 32`), hierarchical two-tier collectives (`node_comm` + `bridge_comm`), optional `--bridge-mpi 1` for Ethernet/non-RDMA clusters, and constant-SMEM fallbacks above `256` ranks.

---

## Benchmarks (`4x NVIDIA H200 NVL`, $\varepsilon = 0.05$)

Measured on a single `4x NVIDIA H200 NVL` node (NVLink, commit `d79b8af`, excluding file I/O). Full methodology, commands, raw CSV/JSONL data, and caveats live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Cut Quality vs. SOTA (5-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](docs/figures/sota_quality.png)

- **vs. `Zoltan PHG` (`np=4`):** `0.823x` geomean (`-17.7%`), beating Zoltan on `6/6` graphs (including 3D FEM `nlpkkt120`: `73,263` vs. `73,939`).
- **vs. `Mt-KaHyPar Default` (`8t` CPU):** `0.981x` geomean (`-1.9%`) overall, `0.941x` (`-5.9%`) excluding `nlpkkt120` (seed CV `0.3%-3.3%`). Beats 8-thread `Mt-KaHyPar Quality` on `delaunay_n23` (`5,528` vs. `5,532`) and `soc-LiveJournal1` (`650,340` vs. `688,002`).

### Strong Scaling & Per-GPU HBM (`np = 1 -> 4`, `--vcycles 2`)

![Multi-GPU Strong Scaling and HBM Capacity](docs/figures/scaling_4gpu.png)

- Above `~50M` pins, `np=1 -> 4` delivers **`1.46x-2.40x`** end-to-end speedup (`1.84x-2.73x` coarsening, `2.39x` refinement on `sk-2005`, `2.00x` refinement on `rmat23`) and **`2.63x-3.88x`** lower peak HBM per GPU (`40.6 GB -> 12.3 GB` on `sk-2005`).

### Runtime vs. 32-Core CPU (`seed 1`)

![Runtime vs. 32-core CPU baselines](docs/figures/runtime_vs_cpu.png)

| Hypergraph ($k$) | Vertices | Pins | Cut / `km1` | Runtime (`4x H200`) | Peak HBM / GPU | 32-core `MtK-Q` |
|---|---:|---:|---:|---:|---:|---:|
| `web-Google` ($k=2$) | `916K` | `5.1M` | `5,479` | `2.00 s` | — | `11.0 s` |
| `web-Google` ($k=16$) | `916K` | `5.1M` | `22,441` (`km1`) | `2.90 s` | — | `20.0 s` |
| `soc-LiveJournal1` ($k=2$) | `4.85M` | `68.5M` | `647,365` | `7.90 s` | — | `68.2 s` |
| `kmer_V2a` ($k=64$) | `55.0M` | `116.9M` | `654,477` (`km1`) | `17.8 s` | `2.0 GB` | `96.7 s` |
| `sk-2005` ($k=2$) | `50.6M` | `1.94B` | `23,122` | `57.3 s` | `12.3 GB` | `1.09 h` (`68.5x` slower) |
| `GAP-twitter` ($k=2$) | `61.6M` | `1.46B` | `439,426` | `73.6 s` | `34.7 GB` | `48.9 min` (`39.9x` slower) |
| `com-Friendster` ($k=2$, `seed 42`) | `65.6M` | `3.60B` | `11,892,417` | `114.9 s` | `60.7 GB` | segfault |

![Speed and cut quality quadrants](docs/figures/speed_quality_quadrants.png)

*Current scope note:* Multi-node InfiniBand and physical 8-GPU runs have not been executed yet; two-tier and `--bridge-mpi` collectives are tested in single-node emulated lanes (`test_gpu`).

---

## Quick Start

### Requirements

- **GPU build (`eval_gpu`, `test_gpu`):** CMake >= 3.16, C++17 compiler with OpenMP, MPI (OpenMPI / HPC-X), CUDA Toolkit (`sm_80`, `sm_89`, `sm_90` by default), and NCCL.
- **CPU-only build (`score_part`):** CMake >= 3.16, C++17 compiler with OpenMP.

### Build

```bash
# Multi-GPU engine (CUDA + NCCL + MPI)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16

# CPU-only unified scorer (no GPU required)
cmake --preset local-serial
cmake --build --preset local-serial -j 8
```

Override target GPU architectures if needed:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DDIST_PATOH_CUDA_ARCHES="90"
```

### Run & Test

```bash
# Partition a MatrixMarket file on 4 GPUs (sets OMP/NCCL defaults automatically)
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1

# Synthetic RMAT hypergraph (scale 23, avg degree 80)
./scripts/run_gpu.sh -n 4 --rmat 23 --avg 80 --k 2 --prof 1

# Score an exported partition with the baseline-agnostic scorer
./build/score_part --mtx /path/to/graph.mtx --k 2 --part out.part

# Full GPU self-check + bitwise determinism suite (CTest)
./scripts/run_gpu.sh --ctest
```

### Common `eval_gpu` Flags

| Flag | Default | Description |
|---|---:|---|
| `--mtx <path>` / `--rmat <scale>` | required | Input MatrixMarket hypergraph or synthetic RMAT generator (`--avg <d>`) |
| `--k <parts>` | `2` | Number of target partitions (`2 < k <= 64` uses direct k-way V-cycle) |
| `--eps <tol>` | `0.05` | Maximum allowed imbalance tolerance |
| `--seed <s>` | `1` | Deterministic PRNG seed |
| `--vcycles <n>` | `12` | Hard cap on adaptive V-cycle loop (stops early when improvement < 1%) |
| `--prof 0\|1` | `0` | Emit per-rank skew, phase timing, collective bytes, and per-level stats |
| `--part-out <path>` | none | Gather final 0-based labels to rank 0 and write one label per line |
| `--two-tier -1\|0\|1` | `-1` (auto) | Enable hierarchical intra-node / inter-node bridge collectives |
| `--bridge-mpi 0\|1` | `0` | Use NVLink NCCL intra-node + non-blocking host MPI inter-node (non-RDMA) |
| `--rma-counts -1\|0\|1` | `-1` (auto) | One-sided MPI-3 RMA count exchange (`P >= 32`) |
| `--deep-mgp 0\|1` | `1` | Split MPI/NCCL communicators across recursive bisection branches |
| `--rec 0\|1` | `0` | Force recursive bisection instead of direct k-way |

Optional environment variables: `DIST_PATOH_MEMPOOL_MB` (override CUDA pool cap), `DIST_PATOH_NODE_COARSEST=1` (keep coarsest/FM replication on Node 0).

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/gpu/` | Pure-GPU distributed multilevel engine (graph container, collectives, coarsening, coarsest solver, refinement, V-cycle) |
| `src/mpi/` | Host-side parallel MatrixMarket/RMAT loaders (`DistGraph`) used only for Level-0 ingestion |
| `src/io/` | MatrixMarket/CSR loaders, synthetic generators, and unified `score_part` metrics |
| `apps/` | `eval_gpu` (multi-GPU CLI), `score_part` (unified scorer), optional `zoltan_part` (`-DUSE_ZOLTAN=ON`) |
| `tests/` | `gpu_self_check.cpp` (`test_gpu`): multi-GPU correctness and bitwise determinism suite |
| `scripts/` | Launcher (`run_gpu.sh`), Slurm templates (`cluster/`), baseline runners (`baselines/`), plotting (`analysis/`) |
| `docs/` | [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`BENCHMARKS.md`](docs/BENCHMARKS.md), figures, raw CSV/JSONL data, and current pure-GPU reports (`21`–`26`) |
| `third_party/kahypar_config/` | KaHyPar `.ini` presets used by baseline comparison scripts |

---

## Documentation

- [`docs/README.md`](docs/README.md): Documentation hub.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): Deep dive into data layout, coarsening, `FRESHPart-lite`, refinement, and multi-node transport.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Full benchmark methodology, hardware notes, reproduction commands, and raw result tables.
- [`docs/reports/26-freshpart-lite-ablation.md`](docs/reports/26-freshpart-lite-ablation.md): Ablation log and dimension sweep (`4D` to `32D_64`) for `FRESHPart-lite`.
- [`docs/reports/25-billion-pin-gpu-profiling-and-kernel-optimizations.md`](docs/reports/25-billion-pin-gpu-profiling-and-kernel-optimizations.md): Billion-pin GPU profiling and kernel optimizations.

**Planned:**
- Benchmarking narrative and engineering blog post (profiling traces, bottleneck fixes, failed experiments, and multi-node scaling on Leonardo Booster).
- Physical multi-node InfiniBand + GPUDirect RDMA measurements.

---

## Citation

If you reference this codebase or benchmark methodology:

```bibtex
@mastersthesis{gatti2027distpatoh,
  author = {Elia Gatti},
  title  = {dist-patoh: GPU-Resident Distributed-Memory Multilevel Hypergraph Partitioning},
  school = {University of Trento},
  year   = {2027},
  note   = {Expected March 2027. Code: https://github.com/MaiDormo/dist-patoh}
}
```

## License

This project is licensed under the [MIT License](LICENSE).

# GLADIUS

GPU-resident distributed-memory multilevel hypergraph partitioner in **C++17, CUDA, NCCL, and MPI**, built for irregular and billion-pin hypergraphs that outgrow a single GPU.

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%7C%20sm__89%20%7C%20sm__90-76b900?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

> M.Sc. thesis codebase (University of Trento, expected March 2027). Full benchmarking write-up and blog post will follow submission.

## Results

On **`4× NVIDIA H200 NVL`** ($\varepsilon = 0.05$), GLADIUS partitions hypergraphs up to **`3.60B` pins** (`com-Friendster`, `101.7 s`, `36.6 GB/GPU` peak live HBM) with bitwise-deterministic coarsening. It beats `Zoltan PHG` on cut quality (`0.811×` geomean, 6/6 wins), outperforms 8-thread `Mt-KaHyPar Default` (`0.966×` geomean, 5/6 wins), and runs **`91.6×` faster** than 32-core `Mt-KaHyPar-Q` on `sk-2005` (`1.94B` pins, `-21.3%` lower cut).

Over **physical multi-node InfiniBand** (`2+2` H200 NVL, 200 Gb/s IB + GPUDirect RDMA), lossless dirty-only delta exchanges, coarse wire-packing, expanded `k=2` early folding, and dense-hairball coarsening cut `kmer_V2a k=64` wire traffic by **`-70.7%`** (`94.6 → 27.7 GB/rank`, exact `part_hash`), `soc-LiveJournal1` runtime by **`-21.3%`**, and `GAP-twitter` runtime by **`-12.1%`** with **`-34.9%` better 3-seed cut**. Full tables, scaling plots, and InfiniBand roofline analysis live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

![Distributed GPU SpMM / SpMV Latency](docs/figures/spmm_k4_ib_latency.png)

![Multi-Node Inter-Node Traffic (k=16, S=4)](docs/figures/multinode_k16_topo.png)

![Partitioning Time vs. SpMM Iteration Time](docs/figures/spmm_part_time_vs_speed.png)

![GLADIUS vs. Mt-KaHyPar and Zoltan Summary](docs/figures/solver_summary_k4_k16.png)

## How It Works

- **No global `[n]` or `[nnets]` arrays:** Vertices are sliced into 1D blocks; small nets ($\le 64$ pins) stay whole on their majority-pin owner; giant hub nets ($> 64$ pins) are sharded across owning GPUs; halos track only referenced ghosts. Intermediate V-cycle levels build incidence CSR lazily and reuse memory from a grow-only device pool.
- **Deterministic GPU multilevel engine:** Community-guided heavy-edge coarsening with a 3-tier shared-memory hash (`256`-slot warp, `2048`/`4096`-slot CTA, exact sort-reduce overflow) and adaptive dense-hairball coarsening, paired with a batched 1D-spectral + GGGP + diverse deep-FM coarsest solver and early single-GPU `k=2` folding (`256K` verts / `1M` nets / `8M` pins).
- **Bandwidth-aware multi-node transport:** Compact 1-byte `loc_sig_pk8` Jet refinement, multi-pocket colored FM up to `k=64`, lossless wire-packing (`u8` meta, `u16` pins, `6B` hub routes), dirty-only delta exchanges for k-way masks, 2-way signatures, and vertex halos, MPI-3 RMA count exchange (`P >= 32`), and optional two-tier hierarchical collectives.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design walkthrough, Mermaid diagrams, and source map.

## Quick Start

```bash
# Build GPU engine (CMake >= 3.16, C++17, OpenMP, MPI, CUDA, NCCL)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16

# Build CPU-only scorer (no GPU required)
cmake --preset local-serial && cmake --build --preset local-serial -j 8

# Run on 4 GPUs (add --prof 1 for telemetry, --cache-dir <dir> to cache parsed CSR)
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1

# Run self-check + bitwise determinism suite
./scripts/run_gpu.sh --ctest
```

Key flags: `--mtx` / `--rmat`, `--k`, `--eps`, `--seed`, `--vcycles` (default `12`, stops at `< 1%` gain), `--cache-dir <dir>`, `--prof 0|1`, `--two-tier -1|0|1`, `--rma-counts -1|0|1`.

## Docs & Layout

- [`docs/README.md`](docs/README.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- `src/gpu/` (CUDA/NCCL engine) · `src/mpi/` (parallel loader) · `src/io/` (CSR & scorer) · `apps/` (`eval_gpu`, `score_part`, optional `zoltan_part`) · `tests/` (`gpu_self_check.cpp`) · `scripts/` (launcher, Slurm templates, plotting)

## Citation & License

```bibtex
@mastersthesis{gatti2027gladius,
  author = {Elia Gatti},
  title  = {GLADIUS: GPU-Resident Distributed-Memory Multilevel Hypergraph Partitioning},
  school = {University of Trento},
  year   = {2027},
  note   = {Expected March 2027. Code: https://github.com/MaiDormo/gladius}
}
```

[MIT License](LICENSE)

# GLADIUS

GPU-resident distributed-memory multilevel hypergraph partitioner in **C++17, CUDA, NCCL, and MPI**, built for irregular and billion-pin hypergraphs that exceed single-GPU memory.

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%7C%20sm__89%20%7C%20sm__90-76b900?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

> M.Sc. thesis codebase (University of Trento, expected March 2027). Full benchmarking write-up and blog post will follow submission.

## Results (`4x NVIDIA H200 NVL`, $\varepsilon = 0.05$)

On 4× H200 NVL, GLADIUS cuts hypergraphs up to `3.60B` pins (`com-Friendster`, `101.7 s`, `36.6 GB/GPU` live graph peak) with bitwise-deterministic coarsening, beating `Zoltan PHG` on cut quality (`0.811x` geomean, 6/6 wins), outperforming 8-thread `Mt-KaHyPar Default` (`0.966x` geomean, 5/6 wins), and running `91.6x` faster than 32-core `Mt-KaHyPar-Q` on `sk-2005` (`1.94B` pins, `-21.3%` lower cut). Full tables, scaling plots, methodology, and limitations live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

![Cut Quality vs. SOTA Baselines](docs/figures/sota_quality.png)

![Runtime vs. 32-core CPU baselines](docs/figures/runtime_vs_cpu.png)

![Speed vs. Cut Quality Pareto Frontier](docs/figures/pareto_frontier.png)

## Design

- **Zero-`[n]` / zero-`[nnets]` layout:** 1D vertex blocks, majority-owner small nets ($\le 64$ pins), sharded hub nets ($> 64$ pins), sparse vertex halos, lazy per-level incidence materialization during uncoarsening, and a grow-only device memory pool.
- **GPU multilevel pipeline:** 3-tier heavy-edge coarsening (`256`-slot persistent 4-warp hash, `2048`/`4096`-slot CTA fallback, exact `k_ovf2` overflow), parallel replicated `k`-way / batched 1D spectral + GGGP + deep-FM coarsest solver, early single-GPU folding for small `k=2` sub-V-cycles, 1-byte `loc_sig_pk8` Jet refinement, gain-per-weight rebalancing, and colored multi-pocket FM up to `k=64`.
- **Multi-node transport:** NCCL `alltoallv`, MPI-3 RMA count exchange (`P >= 32`), two-tier hierarchical collectives, and `--bridge-mpi 1` for non-RDMA clusters. *(Physical multi-node IB runs not yet executed; emulated lanes tested in `test_gpu`.)*

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for diagrams and the source module map.

## Quick Start

```bash
# Build GPU engine (CMake >= 3.16, C++17, OpenMP, MPI, CUDA, NCCL)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16

# Build CPU-only scorer (no GPU required)
cmake --preset local-serial && cmake --build --preset local-serial -j 8

# Run on 4 GPUs (add --prof 1 for telemetry, --part-out <file> to export labels)
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1

# Run self-check + bitwise determinism suite
./scripts/run_gpu.sh --ctest
```

Key flags: `--mtx` / `--rmat`, `--k`, `--eps`, `--seed`, `--vcycles` (default `12`, stops at `< 1%` gain), `--prof 0|1`, `--two-tier -1|0|1`, `--bridge-mpi 0|1`, `--rma-counts -1|0|1`.

## Docs & Layout

- [`docs/README.md`](docs/README.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- `src/gpu/` (CUDA/NCCL multilevel engine) · `src/mpi/` (parallel loader) · `src/io/` (CSR & scorer) · `apps/` (`eval_gpu`, `score_part`, optional `zoltan_part`) · `tests/` (`gpu_self_check.cpp`) · `scripts/` (launcher, Slurm templates, plotting)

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

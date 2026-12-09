# dist-patoh

Distributed multilevel hypergraph partitioning in C++20, MPI and CUDA.

The partitioner splits a hypergraph into `k` balanced parts while minimising the nets cut between
parts. It implements distributed coarsening, FM/Jet refinement and recursive-bisection k-way
partitioning, with GPU kernels for the coarsening phases. The target workload is irregular sparse
graphs that do not fit on one rank.

This is my M.S. thesis code (University of Trento, expected March 2027). It is private while the
thesis is being written; a public release follows submission.

## Verified results

| Experiment | Measured result |
|---|---|
| Pure-GPU `eval_gpu` vs. Zoltan PHG (`np=4`, 6 SOTA graphs, 5-seed mean) | **0.851× geomean (-14.9%, winning 5/6)** |
| Pure-GPU `eval_gpu` vs. Mt-KaHyPar Default (8t, 6 SOTA graphs, 5-seed mean) | **1.014× geomean** (`0.974×` excl. 3D FEM); beats **Mt-KaHyPar Quality** on `web-Google k=2` (best `4,812`), `soc-LiveJournal1` (best `683.6k`), and `sk-2005` (`34.1k`) |
| Controlled 1→4 GPU scaling on `4× H200 NVL` (`68M–1.94B` pins) | **`1.88×–2.06×`** end-to-end (`1.82×–2.32×` coarsen, **`3.33×`** refine & **`3.57×`** HBM reduction on `1.94B`-pin `sk-2005`) |
| Billion-pin capacity & determinism (`com-Friendster`, `sk-2005`, `GAP-twitter`, `kmer_V2a k=64`) | Up to **65.6M vertices / 3.60B pins** (`59.0 GB/GPU`), **100% bitwise-deterministic coarsening**, **-37.7 s** `com-Friendster` coarsening via 4096-slot CTA hash |
| Multi-GPU CTest suite (`np=1..4` self-check + bitwise determinism) | **9/9** runnable tests passing (`np=8` auto-skips on 4-GPU nodes) |
| Cluster validation (2× A30, L40S; P=4–8; k=2–64) | **126/126** runs passed correctness and balance |

The failed experiments are documented in `findings.txt` and `docs/10-13`. They are part of the
result: 4×A30 PCIe fabric, rank-local FM rollback, Bloom-filter neighbour selection, isolate
peeling.

## Repository layout

- `CMakeLists.txt`, `CMakePresets.json`: Top-level build and CTest configuration (`cmake --preset local-mpi`).
- `src/io/`: MatrixMarket/RMAT readers and CSR/graph utilities.
- `src/serial/`: Core serial/OpenMP multilevel hypergraph partitioner and baselines.
- `src/gpu/`: Pure-GPU zero-`[n]` distributed multilevel engine (`device_dist_graph`, `device_comm`, `device_halo`, `device_community`, `device_coarsen`, `device_contract`, `device_dedup`, `device_init_bisect`, `device_coarsest_gpu`, `device_refine`, `device_refine_fm`, `device_refine_kway`, `device_vcycle`).
- `src/mpi/`: Host-side distributed graph representation and parallel MatrixMarket/RMAT loaders (`mpi_dist`).
- `apps/`: Main CLI binaries (`eval_gpu`, `bench_dist_patoh`, `score_part`, optional `zoltan_part`).
- `tests/`: Unit & parity test suite (`check_dist_patoh`, CTest MPI/GPU self-checks & bitwise determinism tests).
- `scripts/`: Unified GPU launcher (`scripts/run_gpu.sh`), `cluster/` (`eval_gpu.sbatch`), `baselines/`, `data/`, `analysis/`, and `legacy/`.
- `docs/`: `architecture/`, `reports/` (including `18-gpu-resident-optimization-findings.md`, `19-pruned-experiments-graveyard.md`, `22-point1-point2-profiling-and-scaling.md`, and `23-quality-determinism-and-billion-pin-upgrades.md`), and `data/` CSVs.

## Build and run

The cluster build and run instructions are in:

- `docs/reports/BASELINES_HPC.md`

- `docs/architecture/14-architecture-and-algorithm-guide.md`

- `docs/architecture/15-vertex-and-edge-oracles-guide.md`

- `docs/reports/18-gpu-resident-optimization-findings.md` & `docs/reports/19-pruned-experiments-graveyard.md`

- `docs/reports/23-quality-determinism-and-billion-pin-upgrades.md`

Active cluster job scripts live in `scripts/cluster/` and use Slurm. Build with `USE_CUDA=ON` for the
GPU paths (`cmake -S . -B build -DUSE_CUDA=ON`).

## Publication checklist

The repository is **private until the thesis is submitted**. Before making it public:

- Remove the Slurm account (`vella.edu`), hostnames (`edu01`, `edu02`), job IDs and absolute
  `/home/elia` paths from `AGENTS.md`, `docs/reports/BASELINES_HPC.md`, `docs/reports/findings.txt` and `docs/reports/12-13`.
- Curate `docs/reports/findings.txt` into a public `RESULTS.md` or prune internal run identifiers.
- Add a `LICENSE`.
- Re-run the public build from a clean checkout.

## Status

Code private during thesis writing. I can walk through the architecture, the MPI decomposition or
the CUDA kernels in an interview.

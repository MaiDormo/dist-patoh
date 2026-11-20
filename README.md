# dist-patoh

Distributed multilevel hypergraph partitioning in C++20, MPI and CUDA.

The partitioner splits a hypergraph into `k` balanced parts while minimising the nets cut between
parts. It implements distributed coarsening, FM/Jet refinement and recursive-bisection k-way
partitioning, with GPU kernels for the coarsening phases. The target workload is irregular sparse
graphs that do not fit on one rank.

This is my M.S. thesis code (University of Trento, expected March 2027). The public case study is
at [MaiDormo/dist-patoh-case-study](https://github.com/MaiDormo/dist-patoh-case-study).

## Verified results

| Experiment | Measured result |
|---|---|
| Cluster validation (2× A30, L40S; P=4–8; k=2–64) | **126/126** runs passed correctness and balance |
| GPU coarsening vs CPU, bit-exact | **5.03×** on `shipsec1`, **3.60×** on `web-Google` |
| CTA hash kernel | `com-youtube` coarsening **28.9 s → 6.0 s** (4.84×) |
| Lossless net dedup | **10/10** identical cuts; local refine **up to 1,143×** faster; **10.4%** lower device memory |
| Cut quality (P=4, k=2, 4-graph overlap) | **1.003× Zoltan** (tied), 1.140× Parkway |

The failed experiments are documented in `findings.txt` and `docs/10-13`. They are part of the
result: 4×A30 PCIe fabric, rank-local FM rollback, Bloom-filter neighbour selection, isolate
peeling.

## Build and run

The cluster build and run instructions are in:

- `test/BASELINES_HPC.md`

- `docs/14-architecture-and-algorithm-guide.md`

- `docs/15-vertex-and-edge-oracles-guide.md`

The cluster job scripts live in `test/scripts/` and use Slurm. Build with `USE_CUDA=ON` for the
GPU paths.

## Publication checklist

The repository is **private until the thesis is submitted**. Before making it public:

- Remove the Slurm account (`vella.edu`), hostnames (`edu01`, `edu02`), job IDs and absolute
  `/home/elia` paths from `AGENTS.md`, `test/BASELINES_HPC.md`, `findings.txt` and `docs/12-13`.
- Move `findings.txt` to a curated `RESULTS.md` or keep it as a lab notebook; it is honest, but it
  contains internal run identifiers.
- Add a `LICENSE`.
- Re-run the public build from a clean checkout.

## Status

Code private during thesis writing. I can walk through the architecture, the MPI decomposition or
the CUDA kernels in an interview.

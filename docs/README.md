# Documentation

This directory contains the documentation, figures, raw benchmark data, and pure-GPU engineering reports for `main`.

## Start Here

- **[`ARCHITECTURE.md`](ARCHITECTURE.md)**: Up-to-date design guide for `src/gpu/`, `src/mpi/`, and `src/io/`. Covers the row-net hypergraph model, zero-`[n]` / zero-`[nnets]` distribution, 3-tier coarsening hash, batched GPU coarsest solver, multi-pocket FM refinement, and multi-node collective transport.
- **[`BENCHMARKS.md`](BENCHMARKS.md)**: Verified `4x H200 NVL` benchmark suite, comparison methodology, raw data index, reproduction commands, and known limitations.

## Recent Technical Reports (Pure-GPU Engine)

- [`reports/freshpart-ablation.md`](reports/freshpart-ablation.md): `FRESHPart-lite` coarsest solver dimension sweep, adaptive V-cycle ablation, and removal rationale (`256` runs).
- [`reports/kernel-optimization-batches.md`](reports/kernel-optimization-batches.md): Billion-pin GPU kernel profiling and L2/mempool optimizations (batches A-C).
- [`reports/billion-pin-vram-and-mpi-fixes.md`](reports/billion-pin-vram-and-mpi-fixes.md): Eliminating billion-pin VRAM spikes and `> INT_MAX` `alltoallv` deadlock.
- [`reports/determinism-and-quality.md`](reports/determinism-and-quality.md): Coarsening determinism, localized FM, and `4x H200` scaling runs.
- [`reports/profiling-and-scaling.md`](reports/profiling-and-scaling.md): Early `nsys` profiling, scaling sweep, and coarsest bottleneck fixes.
- [`reports/gpu-engine-and-pruning.md`](reports/gpu-engine-and-pruning.md): Transition to the pure-GPU engine and removed legacy code.

## Raw Data & Figures

- **`figures/`**: PNG figures rendered into the root README, `BENCHMARKS.md`, and reports (`plot_theme.py`, `plot_readme_figures.py`, `plot_pareto_frontier.py`, `plot_hpc_profiles.py`, `plot_multinode_comm.py`, `plot_freshpart_ablation.py`), plus an interactive host-comm view (`host_comm.html`).
- **`data/`**: CSV, JSONL, and text measurement archives, including [`data/cpu32_vs_gpu_2026-12-12.md`](data/cpu32_vs_gpu_2026-12-12.md), [`data/freshpart_ab_2026-12-24.jsonl`](data/freshpart_ab_2026-12-24.jsonl), and [`data/fresh_adaptive_ab_2026-12-28.txt`](data/fresh_adaptive_ab_2026-12-28.txt).

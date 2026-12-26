# Documentation

This directory contains the documentation, figures, raw benchmark data, and pure-GPU engineering reports for `main`.

## Start Here

- **[`ARCHITECTURE.md`](ARCHITECTURE.md)**: Up-to-date design guide for `src/gpu/`, `src/mpi/`, and `src/io/`. Covers the row-net hypergraph model, zero-`[n]` / zero-`[nnets]` distribution, 3-tier coarsening hash, `FRESHPart-lite` coarsest solver, multi-pocket FM refinement, and multi-node collective transport.
- **[`BENCHMARKS.md`](BENCHMARKS.md)**: Verified `4x H200 NVL` benchmark suite, comparison methodology, raw data index, reproduction commands, and known limitations.

## Recent Technical Reports (Pure-GPU Engine)

- [`reports/26-freshpart-lite-ablation.md`](reports/26-freshpart-lite-ablation.md): `FRESHPart-lite` coarsest solver dimension sweep and winner attribution (`164` runs).
- [`reports/25-billion-pin-gpu-profiling-and-kernel-optimizations.md`](reports/25-billion-pin-gpu-profiling-and-kernel-optimizations.md): Billion-pin GPU kernel profiling and L2/mempool optimizations (Batches A–C).
- [`reports/24-vram-spikes-and-billion-pin-upgrades.md`](reports/24-vram-spikes-and-billion-pin-upgrades.md): Eliminating billion-pin VRAM spikes and `> INT_MAX` `alltoallv` deadlock.
- [`reports/23-quality-determinism-and-billion-pin-upgrades.md`](reports/23-quality-determinism-and-billion-pin-upgrades.md): Quality, determinism, and early `4x H200` verification.
- [`reports/22-point1-point2-profiling-and-scaling.md`](reports/22-point1-point2-profiling-and-scaling.md): Profiling and scaling analysis.
- [`reports/21-pure-gpu-upgrades-and-code-pruning.md`](reports/21-pure-gpu-upgrades-and-code-pruning.md): Transition to the pure-GPU engine and dead-code pruning.

## Raw Data & Figures

- **`figures/`**: PNG figures rendered into the root README and reports (`plot_readme_figures.py`, `plot_freshpart_ablation.py`), plus an interactive host-comm view (`host_comm.html`).
- **`data/`**: CSV and JSONL measurement archives, including [`data/cpu32_vs_gpu_2026-12-12.md`](data/cpu32_vs_gpu_2026-12-12.md) and [`data/freshpart_ab_2026-12-24.jsonl`](data/freshpart_ab_2026-12-24.jsonl).

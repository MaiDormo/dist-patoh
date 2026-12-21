# dist-patoh

**GPU-resident distributed-memory multilevel hypergraph partitioner in C++20, CUDA, NCCL, and MPI**, built for irregular and billion-pin hypergraphs that exceed single-GPU memory.

> *M.S. thesis codebase (University of Trento, expected March 2027). Private during thesis writing; public release follows submission.*

---

## Core Architecture

- **Zero-`[n]` / Zero-`[nnets]` Distributed Model (`src/mpi/`, `src/gpu/`):** Contiguous 1D vertex blocks, single-owner small hyperedges ($\le 64$ pins), and sharded hub hyperedges ($> 64$ pins) with sparse vertex halos keep base per-GPU memory at $O((n + m + \text{pins})/P)$. The host loader skips global `[nnets]` arrays (`compact_gpu_meta`), builds vertex incidence on GPU, and frees host `DistGraph` immediately after upload.
- **Deterministic GPU Coarsening (`device_coarsen.cu`, `device_community.cu`):** Weight-normalized heavy-edge affinity ($\text{score} / (w_r + w_c)$), mutual heavy-edge pairing, pair-symmetric tie-breaking, deterministic 64-bit `atomicMax` hub anchors, Top-2 sink retry, `4096`-slot CTA hashing, and exact sort-and-reduce overflow (`k_ovf2`).
- **GPU Coarsest Solver & Multi-Pocket Refinement (`device_coarsest_gpu.cu`, `device_refine_kway.cu`, `device_refine_fm.cu`):** Batched GPU spectral + `FRESHPart-lite` bipartite-Laplacian embedding with Hamming-diverse top-$K$ selection at the coarsest level, followed by degree-bucketed Jet refinement, gain-per-weight rebalancing, and shared-memory multi-pocket localized FM scaling to $k = 64$.
- **Multi-Node Transport & Large-$P$ Scaling (`device_comm.cu`, `device_contract.cu`):** Grow-only device memory pool, direct NCCL `alltoallv`, one-sided MPI-3 RMA count exchange (`P >= 32`), hierarchical two-tier collectives (`node_comm` + `bridge_comm`) with persistent staging slabs, optional `--bridge-mpi 1` (NVLink intra-node + non-blocking pinned-host MPI inter-node for Ethernet/non-RDMA clusters), and constant-SMEM kernel fallbacks above `256` ranks.

---

## Benchmarks & Scaling (`4× NVIDIA H200 NVL`, $\varepsilon = 0.05$)

*Measured on `4× NVIDIA H200 NVL` (2026-12-21, commit `d79b8af`; excluding file I/O). Quality, runtime, and billion-pin runs use the adaptive V-cycle loop (stops when balanced improvement falls below 1%, capped at 12 cycles); strong scaling uses `--vcycles 2`. Multi-node InfiniBand and physical 8-GPU runs are not yet executed; two-tier and `--bridge-mpi` collectives are verified in single-node emulated lanes (`test_device_comm_scalable`).*

### Cut Quality vs. SOTA (5-Seed Mean, `np=4`)

![Cut Quality vs. SOTA Baselines](docs/figures/sota_quality.png)

- **vs. Zoltan PHG (`np=4`):** **`0.823×` geomean (−17.7%)**, beating Zoltan on **6/6** graphs (including 3D FEM `nlpkkt120`: `73,263` vs. `73,939`).
- **vs. Mt-KaHyPar Default (`8t` CPU):** **`0.981×` geomean (−1.9%)** overall, and **`0.941×` (−5.9%)** excluding `nlpkkt120` (seed CV `0.3%–3.3%`). Beats 8-thread Mt-KaHyPar Quality on `delaunay_n23` (`5,528` vs. `5,532`) and `soc-LiveJournal1` (`650,340` vs. `688,002`, −5.5%).

### Strong Scaling & Per-GPU HBM (`np = 1 → 4`)

![Multi-GPU Strong Scaling and HBM Capacity](docs/figures/scaling_4gpu.png)

- Above `~50M` pins (`--vcycles 2`), `np=1 → 4` delivers **`1.46×–2.40×`** end-to-end speedup (**`1.84×–2.73×`** coarsening, **`2.39×`** refinement on `1.94B`-pin `sk-2005`, **`2.00×`** refinement on `627M`-pin `rmat23`) and **`2.63×–3.88×`** lower peak HBM per GPU (`40.6 GB → 12.3 GB` on `sk-2005`, `1.9 GB → 0.5 GB` on `delaunay_n23`).

### Runtime vs. 32-Core CPU (`seed 1`)

![Runtime vs. 32-core CPU baselines](docs/figures/runtime_vs_cpu.png)

- **Small/medium graphs:** **`5.4×–27.7×`** faster than `Mt-KaHyPar-Q` (32 cores); `Mt-KaHyPar-D` is faster only on `web-Google` (`1.58 s` vs. `2.00 s` at `k=2`, `1.71 s` vs. `2.90 s` at `k=16`).
- **`sk-2005` (`1.94B` pins, `k=2`):** **`57.3 s`** on 4× H200 vs. **`1.09 h`** (`68.5×` faster) for `Mt-KaHyPar-Q` and **`2.11 h`** (`132.4×` faster) for `Mt-KaHyPar-D`, while achieving a lower cut (`23,122` vs. `27,295` / `45,245`). Zoltan (`np=32`) ran out of memory.
- **`GAP-twitter` (`1.46B` pins, `k=2`):** **`73.6 s`** vs. **`48.9 min`** (`39.9×`) for `Mt-KaHyPar-Q` and **`41.0 min`** (`33.5×`) for `Mt-KaHyPar-D`, with **`31.1%–33.5%` lower cut** (`439,426` vs. `637,726` / `660,425`). Full 32-core CSV/logs: [`docs/data/cpu32_vs_gpu_2026-12-12.md`](docs/data/cpu32_vs_gpu_2026-12-12.md).

### Speed–Quality Pareto (`seed 1`, 32 Cores)

![Speed and cut quality quadrants](docs/figures/speed_quality_quadrants.png)

- Across all 9 graphs in Panel B (`k=2`, `web-Google k=16`, `kmer_V2a`, `sk-2005`, `GAP-twitter`), `dist-patoh` averages **`1.09×` time / `1.06×` quality** relative to per-graph best, ahead of both `Mt-KaHyPar-D` (`4.78×` / `1.19×`) and `Mt-KaHyPar-Q` (`15.41×` / `1.07×`).

### Billion-Pin & High-$k$ Footprint (`np=4`)

![Billion-Pin Runtime Breakdown and Memory Footprint](docs/figures/billion_pin_profile.png)

| Hypergraph ($k$) | Vertices | Pins | Cut / $\text{km1}$ | Runtime (4× H200) | Peak HBM / GPU |
|---|---:|---:|---:|---:|---:|
| `kmer_V2a` ($k=64$) | `55.0M` | `116.9M` | **`654,477`** (`km1`) | `17.8 s` | `2.0 GB` |
| `sk-2005` ($k=2$) | `50.6M` | `1.94B` | **`23,122`** | `57.3 s` | `12.3 GB` |
| `GAP-twitter` ($k=2$) | `61.6M` | `1.46B` | **`439,426`** | `73.6 s` | `34.7 GB` |
| `com-Friendster` ($k=2$, seed 42) | `65.6M` | `3.60B` | **`11,892,417`** | `114.9 s` | `60.7 GB` |

*Regenerate figures from verified logs with `python3 scripts/analysis/plot_readme_figures.py`.*

---

## Quick Start

```bash
# Build (CUDA + NCCL + MPI)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build build -j 16

# Build (CPU-only serial reference & unit tests)
cmake --preset local-serial && cmake --build --preset local-serial -j 8

# Run on 4 GPUs (sets OMP/NCCL defaults automatically; add --bridge-mpi 1 on Ethernet clusters)
./scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1

# Run full CTest suite (serial + np=1..4 GPU self-check & bitwise determinism)
./scripts/run_gpu.sh --ctest
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/gpu/` | Pure-GPU distributed multilevel engine (`device_dist_graph`, `device_comm`, `device_halo`, `device_community`, `device_coarsen`, `device_contract`, `device_dedup`, `device_init_bisect`, `device_coarsest_gpu`, `device_refine`, `device_refine_fm`, `device_refine_kway`, `device_vcycle`) |
| `src/mpi/` | Host-side distributed `DistGraph` and parallel MatrixMarket/RMAT loaders (`mpi_dist`) |
| `src/serial/`, `src/io/` | Serial multilevel reference partitioner, MatrixMarket/CSR utilities, and synthetic generators |
| `apps/` | `eval_gpu` (multi-GPU CLI), `bench_dist_patoh`, `score_part`, optional `zoltan_part` |
| `tests/` | Serial unit/parity suite (`check_dist_patoh`) and GPU self-check/determinism harness (`gpu_self_check`) |
| `scripts/` | Launcher (`run_gpu.sh`), Slurm template (`cluster/eval_gpu.sbatch`), baselines, and plotting (`analysis/plot_readme_figures.py`) |
| `docs/` | Architecture docs, experimental reports, data tables, and figures |

---

*Pre-release note: before public release after thesis submission, strip internal cluster identifiers from `AGENTS.md` and historical reports, add a `LICENSE`, and verify a clean-checkout build.*

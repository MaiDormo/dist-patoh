# Architectural Decisions, Code Pruning Ledger, and Next Opportunities (V2 Pure-GPU Architecture)

This report documents the architectural decisions behind the pure-GPU V2 partitioner (`eval_gpu` / `src/gpu/`), catalogs all pruned prototypes and dead CPU utilities across `src/`, records verified build and H200 (`isarco1`) measurements, and outlines concrete next engineering opportunities.

---

## 1. Architectural Decisions (Pure-GPU Upgrades 1–4)

| # | Decision | Implementation (`src/gpu/`) | Replaced Alternative | Measured Effect & Rationale |
|---|---|---|---|---|
| **U1** | **Zero-CPU Batched GPU Coarsest Solver & `ncclBroadcast`** | `src/gpu/device_coarsest_gpu.{hpp,cu}` (`solve_coarsest_batched_gpu`), `device_init_bisect_replicated` (`device_refine.cu:2587`), `device_broadcast` (`device_comm.cu:267`) | Single-threaded CPU coarsest FM solver (~795 lines) + host `MPI_Bcast` | Eliminates CPU graph downloads and 1-thread CPU contention on `rep->n <= 2048` coarsest graphs (`hub_ids.len == 0`, `owned_ids.len <= 500000`). Runs batched GPU Spectral (Dipole + Fiedler) with parallel difference-array sweep cuts, CTA-batched shared-memory GGGP + exact 2-way FM, top-$K$ pair-swap 2-opt polish, and relaxed-cap escape kicks; winner broadcasts via `ncclBroadcast`. |
| **U2** | **Zero-Sync Host-Cached Metadata (`has_v_range`, `ghost_bins`)** | `DeviceDistGraph::{v_lo, v_hi, has_v_range, ghost_bins}` (`device_dist_graph.hpp:107-112`), `graph_v_range` (`device_util.cuh:206`), `device_refresh_ghosts` (`device_refine.cu:771-1111`) | Per-call `cudaMemcpyAsync` + `cudaStreamSynchronize` on `v0` and unconditional full ghost rebuilds | Eliminates dozens of tiny host-device stream stalls per V-cycle by caching local `[v_lo, v_hi)` at graph upload/remap/replicate time and tracking allocated ghost bin width (`2` vs. `8`) on the host struct. |
| **U3** | **Block-Cooperative Tile CSR Segment Lookup** | `dev_upper_bound_seg` & `dev_block_find_seg` (`device_util.cuh:111-166`) across 15 flat-pin kernels in `device_refine.cu`, `device_vcycle.cu`, `device_contract.cu`, `device_coarsen.cu` | Per-thread $O(\log m)$ global binary searches into `owned_ptr` / `hub_ptr` | Each thread block caches `min(kTileSegBlock, ...)` contiguous segment boundaries in `__shared__` memory once per tile (`kTileSegBlock = 64`), turning random global pointer searches into register/shared comparisons. |
| **U4** | **Direct $k$-Way Multilevel V-Cycle & Exact $(\lambda - 1)$ GPU Jet/Rebalance** | `kway_direct_vcycle_impl` (`device_vcycle.cu:878`), `device_partition_kway` (`device_vcycle.cu:1057`), `device_kway_jet_refine` / `device_kway_rebalance` (`device_refine.cu:1283-2395`) | Pure recursive bisection with single-pass post-hoc bit-plane polish | For `2 < k <= 64`, executes one coarsening hierarchy, recursive coarsest init + coarsest polish (`device_init_kway_replicated`), and direct $k$-way uncoarsening with warp-per-vertex `(has_mask, two_mask)` (`uint64_t`) gain evaluation (`k_kway_eval_gains_warp`, `k_kway_rebal_eval_warp`). Falls back cleanly to `partition_kway_rec` when `k == 2` or `k > 64`. |
| **U5** | **Promote Active Binaries & Tighten CMake Target Scope** | Promoted `apps/eval_gpu.cpp` and `apps/score_part.cpp`; minimal `eval_gpu` link list in `CMakeLists.txt:195-215` | `apps/prototypes/` staging + monolithic `${COMMON_SOURCES}` dependency on `eval_gpu` | Separates V2 pure-GPU partitioner cleanly from V1 host-staged `eval_dist_mpi` and serial simulation (`bench_dist_patoh`). `eval_gpu` links only `${IO_SOURCES}`, `hypergraph.cpp`, `experiments.cpp`, `mpi_dist.cpp`, `mpi_cuda_kernels.cu`, and `src/gpu/*.cu`. |

---

## 2. Pruned Code & Dead Utilities Ledger

All deletions below were statically verified to have zero active callers across production binaries (`eval_gpu`, `eval_dist_mpi`, `eval_dist_mpi_bench`, `bench_dist_patoh`, `score_part`, `zoltan_part`) and CTest targets (`check_dist_patoh`).

### 2.1 Deleted Prototype Subsystems & Applications
- **`src/prototypes/` (entire directory removed):**
  - `refine_gpu.hpp`, `refine_gpu.cu`, `refine_gpu_stub.cpp` (early experimental GPU wrapper superseded by `src/gpu/`)
  - `refine_owned.hpp`, `refine_owned.cpp` (`owned_refine_bisection`, `group_refine_bisection`, `owned_refine`)
  - `refine_resident.hpp`, `refine_resident.cu` (`resident_refine_bisection` dual CPU-twin verifier)
  - `refine_scale.hpp`, `refine_scale.cu` (early synthetic scaling probe)
- **`apps/prototypes/` (removed/promoted):**
  - Promoted: `eval_gpu.cpp` -> `apps/eval_gpu.cpp`, `score_part.cpp` -> `apps/score_part.cpp`.
  - Removed unused prototype executables & CMake targets: `dist_census.cpp`, `eval_owned.cpp`, `eval_pipeline.cpp`, `eval_refine_scale.cpp`, `eval_resident.cpp`, `hw_probe.cu`, `hw_nvshmem.cu`.
- **`src/serial/multilevel.{hpp,cpp}` & `tests/check_dist_patoh.cpp`:**
  - Removed `MlParams::{owned_gpus, resident_gpus, resident_topk, refine_groups}`, matching `MlStats` telemetry fields (`owned_*`, `resident_*`, `group_*`), dead `v_core` local variable, `#include "prototypes/..."` headers, and dispatch branches in `multilevel.cpp`.
  - Removed prototype unit tests `T51` and `T53` in `tests/check_dist_patoh.cpp` that tested `owned_refine_bisection` / `group_refine_bisection`.
- **`src/gpu/device_refine.cu` (~795 lines removed earlier in U1):**
  - Removed the temporary single-threaded CPU coarsest solver (`HostCoarseGraph`, `solve_coarsest_cpu_hybrid`, `cpu_spectral_sweep`, `cpu_gggp_seed`, `fm_polish_host`, `pair_swap_polish_host`, `deep_polish_host`).

### 2.2 Pruned Dead CPU Utilities (`src/io/` & `src/serial/`)
- **`src/io/csr.{hpp,cpp}`:**
  - Removed unused reordering/SpMV helper functions left over from early matrix exploration: `natural_perm`, `edge_cut_1d`, `bandwidth`, `imbalance_1d_rows`, `imbalance_2d_nnz`, and `csr_equal_pattern`.
  - Eliminated duplicate inline per-row column sorting inside `permute_csr` by calling `csr_sort_columns(b)`.
- **`src/io/bench_common.{hpp,cpp}`:**
  - Removed unused SpMV/microbenchmark helpers: `median_of`, `mean_of`, `stdev_of`, `bench_fn`, `spmv_bytes`, `spmm_bytes`, and `cpu_info_brief` (along with unused `<functional>`, `<algorithm>`, `<cmath>`, `<numeric>`, `<vector>`, `<string>` includes); retained `now_sec()` and `print_env_header()`.
- **`src/serial/init_partition.cpp`:**
  - Removed unused `heap_push` and `heap_pop_valid` static helpers left over from older priority-queue code.
- **`src/serial/experiments.{hpp,cpp}`:**
  - Removed unused `trans_report(FILE* out)` (callers use `trans_snapshot()`).

### 2.3 Comment Cleanup
- Audited comments across `src/gpu/*`, `apps/eval_gpu.cpp`, `src/io/*`, and `src/serial/init_partition.cpp` so comments concisely describe **what** functions, kernels, and parameters do (e.g., fixing stale comment on `device_partition_kway` in `src/gpu/device_vcycle.hpp` and stale cut count in `device_refine.cu`), moving design rationale and lessons here and into `typst-doc/`.

---

## 3. Verified Post-Pruning Build & H200 (`isarco1`) Results

### 3.1 Regression & Build Verification (Post-Final-Edit)
- **Local MPI/CPU suite (`build/local-mpi`, `ctest --output-on-failure`):** **5/5 passed** (`serial_check_dist_patoh`, `mpi_self_check_np1/2/4/8`).
- **`isarco1` CUDA clean build (`NVHPC 26.1 / NCCL 13.1`, `DIST_PATOH_CUDA_ARCHES="80;89;90"`):** Clean build of `eval_gpu`, `eval_dist_mpi`, `score_part`, `bench_dist_patoh`, `check_dist_patoh`.
- **`isarco1` verification runs (`CUDA_VISIBLE_DEVICES=0,2,3`, `OMP_NUM_THREADS=1`):**
  - `check_dist_patoh`: `ALL TESTS PASSED`.
  - `eval_gpu --self-check` (`np=1, 2, 3`): **66/66 `[PASS]`** (`22/22` per rank count).
  - `eval_dist_mpi --self-check` (`np=3`): `SELFCHECK ranks=3 ... ok=1`.
  - `eval_gpu` post-pruning spot checks on `/data/matrices/web-Google/web-Google.mtx` (`np=3, --eps 0.05 --seed 1`):
    - `k=2`: `ms_total=1658.2 ms` (`coarsen=629.4`, `init=158.0`, `refine=570.0`), `coarse_n=597`, `cut=7350`, `imb=0.04393`, `balanced=1`, `peak_dev_mb=86.19`, `ok=1`.
    - `k=16`: `ms_total=2484.1 ms` (`coarsen=691.7`, `init=601.9`, `refine=884.4`), `coarse_n=683`, `cut=16936`, `km1=27670`, `imb=0.04531`, `balanced=1`, `peak_dev_mb=91.32`, `ok=1`.

### 3.2 `eval_gpu` H200 Benchmark Suite (`np=3`, GPUs `0,2,3`, `--eps 0.05 --seed 1`)

| Matrix ($P=3, k$) | Vertices $n$ | Pins | `ms_total` | `ms_coarsen` | `ms_init` | `ms_refine` | `coarse_n` | Cut $\chi$ | `km1` ($\Lambda$) | Imb. $\epsilon$ | `peak_dev_mb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `web-Google` ($k=2$) | 916,428 | 4,818,144 | 1,786.0 | 667.4 | 161.6 | 582.7 | 626 | 8,060 | 8,060 | 0.04895 | 90.32 |
| `web-Google` ($k=16$) | 916,428 | 4,818,144 | 2,486.0 | 680.9 | 570.7 | 921.1 | 610 | 16,477 | 26,953 | 0.04988 | 84.20 |
| `delaunay_n23` ($k=2$) | 8,388,608 | 50,331,568 | 1,824.7 | 752.3 | 20.9 | 742.0 | 644 | 5,895 | 5,895 | 0.04952 | 974.21 |
| `nlpkkt120` ($k=2$) | 3,542,400 | 96,845,792 | 2,119.4 | 962.9 | 76.7 | 767.2 | 641 | 77,056 | 77,056 | 0.03771 | 1,109.27 |
| `as-Skitter` ($k=2$) | 1,696,415 | 21,972,197 | 6,899.8 | 1,641.9 | 2,018.1 | 2,920.0 | 688 | 124,484 | 124,484 | 0.05000 | 906.22 |
| `soc-LiveJournal1` ($k=2$) | 4,847,571 | 67,979,381 | 7,694.9 | 4,349.8 | 425.3 | 2,564.6 | 725 | 842,429 | 842,429 | 0.05000 | 2,463.70 |
| `rmat23` ($k=2$) | 8,388,608 | 130,068,321 | 19,213.9 | 10,887.5 | 1,903.6 | 5,803.9 | 628 | 148,966 | 148,966 | 0.05000 | 5,759.37 |

*(Measured on `isarco1` GPUs `0,2,3` with tuned pure-GPU Upgrades 1–4; `ok=1, balanced=1` on all runs.)*

---

## 4. Next Opportunities

1. **Warp-Parallel Coarsest Net Updates (`ms_init` on Expander Hubs):** In `solve_coarsest_batched_gpu` (`src/gpu/device_coarsest_gpu.cu`), dense coarsest expanders like `as-Skitter` (`ms_init = 2,018.1 ms`) still spend substantial time walking wide nets sequentially inside a single thread of each CTA pass. Parallelizing wide-net pin updates across warps within the CTA polish block (keeping narrow nets scalar) directly targets that `ms_init` hotspot.
2. **Direct Coarsest Exact $(\lambda - 1)$ GPU $k$-Way FM Polish:** Currently `kway_direct_vcycle_impl` initializes the direct $k$-way coarsest graph via recursive replicated bisection (`device_init_kway_replicated` + `device_kway_jet_refine`). Extending `solve_coarsest_batched_gpu` to run CTA-batched exact $(\lambda - 1)$ $k$-way FM directly on replicated coarse graphs (`k <= 64`) can eliminate bisection-tree artifacts at the bottom of direct $k$-way V-cycles.
3. **Fused Two-Hop Coarsening & Kernel Launch Consolidation (`ms_coarsen`):** On power-law crawls (`soc-LiveJournal1`: `4,349.8 ms` coarsening out of `7,694.9 ms`) and `rmat23` (`10,887.5 ms` out of `19,213.9 ms`), multiple arbitration rounds and separate pin-remap/dedup kernels dominate runtime. Fusing small-net mirroring with warp/CTA scoring or overlapping inter-GPU hub exchanges via persistent NCCL streams can cut coarsening time substantially.
4. **64-Bit Collective Counts Beyond `INT_MAX`:** Supporting hypergraphs exceeding `2.14B` pins per rank requires upgrading `int` displacement arrays in `device_alltoallv` (`src/gpu/device_comm.cu`) to chunked `int64_t` transfers.

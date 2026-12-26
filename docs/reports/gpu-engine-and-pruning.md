# Moving to a pure-GPU engine and cleaning up old code

Notes from the transition to the GPU-resident engine (`eval_gpu` / `src/gpu/`), the code that was removed along the way, and the first H200 verification runs.

## Key design changes

- **Batched GPU coarsest solver (`src/gpu/device_coarsest_gpu.{hpp,cu}`):** Replaced the ~795-line single-threaded CPU coarsest FM solver and host `MPI_Bcast` with a GPU solver for replicated coarse graphs (`n <= 2048`, `hub_ids.len == 0`, `owned_ids.len <= 500000`). Runs batched spectral (Dipole + Fiedler) sweeps, CTA-batched shared-memory GGGP with exact 2-way FM, and top-K pair-swap polish, then broadcasts the winner via `ncclBroadcast`.
- **Host-cached vertex ranges and ghost width (`device_dist_graph.hpp`):** Cached `[v_lo, v_hi)` and `ghost_bins` (2 vs. 8) on `DeviceDistGraph` at upload, remap, and replicate time. That removed dozens of small `cudaMemcpyAsync` + `cudaStreamSynchronize` stalls per V-cycle.
- **Block-cooperative CSR lookup (`device_util.cuh`):** Added `dev_upper_bound_seg` and `dev_block_find_seg` across 15 flat-pin kernels in `device_refine.cu`, `device_vcycle.cu`, `device_contract.cu`, and `device_coarsen.cu`. Each block loads up to 64 contiguous segment boundaries into shared memory per tile instead of having every thread binary-search global memory.
- **Direct k-way V-cycle (`device_vcycle.cu`, `device_refine.cu`):** For `2 < k <= 64`, `device_partition_kway` runs a single coarsening hierarchy and direct k-way uncoarsening with warp-per-vertex `uint64_t` `(has_mask, two_mask)` gain evaluation for exact `(lambda - 1)` Jet refinement and rebalancing. Falls back to recursive bisection for `k == 2` or `k > 64`.
- **Tighter CMake layout (`CMakeLists.txt`):** Moved `eval_gpu.cpp` and `score_part.cpp` out of `apps/prototypes/` into `apps/` and kept their link dependencies separate from the old host-staged `eval_dist_mpi` and serial binaries.

## Removed code

Everything below had zero remaining callers across `eval_gpu`, `eval_dist_mpi`, `eval_dist_mpi_bench`, `bench_dist_patoh`, `score_part`, `zoltan_part`, and `check_dist_patoh`.

- **Deleted `src/prototypes/`:** `refine_gpu.{hpp,cu}`, `refine_gpu_stub.cpp`, `refine_owned.{hpp,cpp}`, `refine_resident.{hpp,cpp}`, and `refine_scale.{hpp,cpp}`.
- **Deleted unused apps in `apps/prototypes/`:** `dist_census.cpp`, `eval_owned.cpp`, `eval_pipeline.cpp`, `eval_refine_scale.cpp`, `eval_resident.cpp`, `hw_probe.cu`, and `hw_nvshmem.cu`.
- **Cleaned `src/serial/multilevel.{hpp,cpp}` and `tests/check_dist_patoh.cpp`:** Dropped `MlParams::{owned_gpus, resident_gpus, resident_topk, refine_groups}`, matching `MlStats` fields, prototype includes, and tests `T51`/`T53`.
- **Removed CPU coarsest solver from `src/gpu/device_refine.cu`:** ~795 lines (`HostCoarseGraph`, `solve_coarsest_cpu_hybrid`, `cpu_spectral_sweep`, `cpu_gggp_seed`, `fm_polish_host`, `pair_swap_polish_host`, `deep_polish_host`).
- **Removed dead helpers in `src/io/` and `src/serial/`:** unused SpMV/reordering functions in `csr.{hpp,cpp}` (also switched `permute_csr` to reuse `csr_sort_columns`), unused stats helpers in `bench_common.{hpp,cpp}`, `heap_push`/`heap_pop_valid` in `init_partition.cpp`, and `trans_report` in `experiments.{hpp,cpp}`.

## Verification after cleanup

- Local CPU/MPI suite (`build/local-mpi`, `ctest`): 5/5 passed (`serial_check_dist_patoh`, `mpi_self_check_np1/2/4/8`).
- `isarco1` CUDA clean build (NVHPC 26.1 / NCCL 13.1, `sm_80;89;90`): `eval_gpu`, `eval_dist_mpi`, `score_part`, `bench_dist_patoh`, and `check_dist_patoh` built cleanly.
- `check_dist_patoh`: passed. `eval_gpu --self-check` (`np=1,2,3`, `CUDA_VISIBLE_DEVICES=0,2,3`, `OMP_NUM_THREADS=1`): 66/66 passed (22 per rank count). `eval_dist_mpi --self-check` (`np=3`): `ok=1`.
- Spot check on `web-Google.mtx` (`np=3`, `--eps 0.05 --seed 1`):
  - `k=2`: `1658.2 ms` total (`coarsen=629.4`, `init=158.0`, `refine=570.0`), `coarse_n=597`, `cut=7350`, `imb=0.04393`, `peak_dev_mb=86.19`.
  - `k=16`: `2484.1 ms` total (`coarsen=691.7`, `init=601.9`, `refine=884.4`), `coarse_n=683`, `cut=16936`, `km1=27670`, `imb=0.04531`, `peak_dev_mb=91.32`.

## Initial H200 benchmark (`np=3`, GPUs `0,2,3`, `--eps 0.05 --seed 1`)

All runs completed with `ok=1` and `balanced=1`.

| Matrix (k) | Vertices | Pins | ms_total | ms_coarsen | ms_init | ms_refine | coarse_n | Cut | km1 | Imb | peak_dev_mb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `web-Google` (2) | 916,428 | 4,818,144 | 1,786.0 | 667.4 | 161.6 | 582.7 | 626 | 8,060 | 8,060 | 0.04895 | 90.32 |
| `web-Google` (16) | 916,428 | 4,818,144 | 2,486.0 | 680.9 | 570.7 | 921.1 | 610 | 16,477 | 26,953 | 0.04988 | 84.20 |
| `delaunay_n23` (2) | 8,388,608 | 50,331,568 | 1,824.7 | 752.3 | 20.9 | 742.0 | 644 | 5,895 | 5,895 | 0.04952 | 974.21 |
| `nlpkkt120` (2) | 3,542,400 | 96,845,792 | 2,119.4 | 962.9 | 76.7 | 767.2 | 641 | 77,056 | 77,056 | 0.03771 | 1,109.27 |
| `as-Skitter` (2) | 1,696,415 | 21,972,197 | 6,899.8 | 1,641.9 | 2,018.1 | 2,920.0 | 688 | 124,484 | 124,484 | 0.05000 | 906.22 |
| `soc-LiveJournal1` (2) | 4,847,571 | 67,979,381 | 7,694.9 | 4,349.8 | 425.3 | 2,564.6 | 725 | 842,429 | 842,429 | 0.05000 | 2,463.70 |
| `rmat23` (2) | 8,388,608 | 130,068,321 | 19,213.9 | 10,887.5 | 1,903.6 | 5,803.9 | 628 | 148,966 | 148,966 | 0.05000 | 5,759.37 |

## Follow-ups identified at this stage

1. Parallelize wide-net pin updates inside `solve_coarsest_batched_gpu` to cut `ms_init` on dense expanders (`as-Skitter` took `2,018.1 ms`).
2. Add direct coarsest exact `(lambda - 1)` k-way FM polish instead of falling back to recursive bisection at the bottom of direct k-way V-cycles.
3. Reduce coarsening kernel/exchange overhead on power-law graphs (`soc-LiveJournal1` and `rmat23` spent over half of runtime in `ms_coarsen`).
4. Upgrade `int` displacement arrays in `device_alltoallv` to handle graphs over `INT_MAX` pins per rank.

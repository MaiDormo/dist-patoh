# Early `nsys` profiling, multi-GPU scaling, and coarsest bottlenecks

Notes from profiling the pure-GPU engine with Nsight Systems (`nsys`) on `isarco1` (up to 4x NVIDIA H200 NVL), scaling from 4.8M to 1.27B pins, and diagnosing the coarsest-level and atomic-contention bottlenecks on irregular graphs.

## First round of `nsys` fixes

Initial `np=4` vs. `np=1` profiles turned up four straightforward implementation bottlenecks behind poor 1->4 GPU scaling:

1. **`cudaMalloc`/`cudaFree` churn in `DevBuf`:** 15,038 to 43,080 calls per run (2.1-6.4 s host API time across 4 ranks) plus transient buffer swaps in `sync_loc_part_to_graph`. Switching to a best-fit grow-only `free_pool` on `DeviceComm` and gathering straight into persistent `g->part` cut malloc/free calls by 83-85% (`15,038 -> 2,580` on `delaunay_n23`, `42,877 -> 6,164` on `as-Skitter`, `43,076 -> 6,411` on `web-Google`).
2. **Global atomic contention in weight sums:** `k_sum_part_weights` was the top kernel on `delaunay_n23` (`20.2%`, `415.1 ms`), and `k_kway_sum_pw` spent `126.4 ms` (`8,318` calls) on `web-Google` (`k=16`). Adding warp-shuffle + shared-memory reductions dropped `k_sum_part_weights` below `0.8%` (`< 12 ms`) and `k_kway_sum_pw` to `44.2 ms`.
3. **Warp stalls in Jet gain evaluation:** On power-law graphs with low `avg_deg`, dispatching hubs to `k_jet_eval_gains_thread` cost `1,858 ms` (`11.8%`, up to `17.97 ms` per call) on `as-Skitter`. Building per-vertex `JetDegBuckets` once per level (`<32` thread, `32..511` warp, `>=512` CTA block) cut hub gain evaluation to `202.3 ms` across 4 GPUs (9.2x faster).
4. **Cold NCCL IPC setup inside timed `ms_total`:** The first 8-byte `ncclAllReduce` blocked for `731 ms` in lazy CUDA handle export/import (`cuMemExportToShareableHandle`/`cuMemImportFromShareableHandle`). Warming up one 1-int `ncclAllReduce` and a ring send/recv in `init_device_comm` removed the fixed ~605-755 ms cold-start gap.

Effect at `np=4` (`--eps 0.05 --seed 1`):
- `delaunay_n23` (`k=2`, 50.33M pins): `2366.4 -> 1025.9 ms` (2.31x faster, `cut=5564`, `peak_dev_mb=840.02`).
- `web-Google` (`k=16`, 4.82M pins): `3051.2 -> 1790.6 ms` (1.70x faster, `km1=27289`, `peak_dev_mb=78.03`).
- `as-Skitter` (`k=2`, 21.97M pins): `7421.2 -> 4354.2 ms` (1.70x faster, `cut=135606`, `peak_dev_mb=775.09`).

## Scaling sweep (4.8M to 627.3M pins)

Measured on 4x H200 NVL (`--eps 0.05 --seed 1`):

| Matrix (k) | Vertices | Pins | np=1 ms (c/i/r) | np=2 ms (c/i/r) | np=4 ms (c/i/r) | Speedup 1->4 | HBM np=1 -> np=4 (MB) |
|---|---:|---:|---|---|---|---:|---:|
| `web-Google` (16) | 916K | 4.82M | 1395.5 (262.5 / 631.5 / 496.5) | - | 1790.6 (671.7 / 568.6 / 544.7) | 0.78x | 156.5 -> 78.0 |
| `as-Skitter` (2) | 1.70M | 21.97M | 4318.1 (1234.3 / 2225.6 / 844.2) | - | 4354.2 (1417.9 / 2140.4 / 775.7) | 0.99x | 1277.7 -> 775.1 |
| `delaunay_n23` (2) | 8.39M | 50.33M | 1163.3 (786.4 / 19.6 / 276.9) | 907.4 (473.5 / 20.1 / 387.9) | 1025.9 (776.0 / 19.6 / 226.8) | 1.13x | 1888.7 -> 840.0 |
| `soc-LiveJournal1` (2) | 4.85M | 67.98M | 7157.8 (4698.5 / 583.4 / 1493.1) | 6793.9 (4742.2 / 310.2 / 1684.5) | 5558.6 (3775.1 / 317.1 / 1389.3) | 1.29x | 3593.3 -> 2253.5 |
| `nlpkkt120` (2) | 3.54M | 96.85M | 2089.3 (1479.1 / 61.5 / 539.4) | 1376.7 (920.6 / 59.4 / 391.7) | 1287.4 (934.8 / 60.4 / 284.8) | 1.62x | 2671.6 -> 905.4 |
| `rmat23` avg 80 (2) | 8.39M | 627.3M | 79566.7 (40438.2 / 4959.9 / 32536.6) | 92050.5 (64008.2 / 2540.8 / 24327.8) | 60011.0 (40770.7 / 2025.3 / 16598.4) | 1.33x | 41855.0 -> 19751.7 |

Below roughly 25M pins, per-level NCCL latency and replicated `ms_init` outweigh compute savings on H200. Above 68M-97M pins, 4 GPUs beat 1 GPU end-to-end. On `rmat23`, refine scaled 1.96x and init scaled 2.45x, while coarsening stalled (`40.44 s` vs `40.77 s`) because RMAT concentrates high-degree vertices near vertex ID 0 (giving GPU 0 32,631 MiB vs. 11,487-20,259 MiB on GPUs 1-3).

## Structural checks

**`as-Skitter` late-level stall (`np=4`):** At `lvl=14`, 98.4% of the 302,493 remaining nets had size <= 64 (`2.70M` pins, `max_deg=32,676`). Levels 15 to 20 kept collapsing isolated singletons (`1416 -> 1041 -> 854 -> 760 -> 713 -> 690 -> 678`) while net counts and pins did not change at all, before handing the dense core to `ms_init` (`~2.03-2.14 s`).

**Direct vs. recursive k-way on `web-Google` (`k=16`, `--eps 0.05 --seed 1`):**

| Ranks | Mode | ms_total | ms_coarsen | ms_init | ms_refine | Cut | km1 | Imb |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Direct (`--rec 0`) | 1,395.5 | 262.5 | 631.5 | 496.5 | 17,040 | 27,672 | 0.04988 |
| 1 | Recursive (`--rec 1`) | 5,831.2 | 2,096.1 | 1,020.8 | 2,368.1 | 15,929 | 24,977 | 0.04948 |
| 4 | Direct (`--rec 0`) | 1,790.6 | 671.7 | 568.6 | 544.7 | 16,568 | 27,289 | 0.04028 |
| 4 | Recursive (`--rec 1`) | 6,701.7 | 3,220.6 | 1,151.9 | 2,168.0 | 15,418 | 24,416 | 0.04948 |

Direct k-way was 3.74x-4.18x faster; recursive bisection reduced `km1` by 9.7-10.5%.

## Multi-node observations from the code audit

Moving from single-node NVLink to multiple nodes over InfiniBand or RoCE exposes four ceilings:
- `g->part` and candidate arrays in `device_refine.cu` use dense `O(n)` exchanges per wave instead of sparse delta packets.
- Ghost/boundary signature refreshes issue dense `O(nnets)` allreduces over the full communicator.
- `device_alltoallv` starts flat across all ranks from level 0 without intra-node coalescing (addressed later by two-tier collectives and `--bridge-mpi`).
- Replicating a 300K-net core across 32-64 GPUs over IB wastes bandwidth; restricting replication to one node (`DIST_PATOH_NODE_COARSEST=1`) avoids that.

## Dense-core and frozen-stall fixes

Two shortcuts on `as-Skitter` (`np=4`) were tested and rejected because they hurt cut quality:
- Skipping `solve_coarsest_batched_gpu` cut `ms_init` to ~128 ms but raised 3-seed mean cut from `131,466` to `134,413` (1M-pin cutoff) / `141,247` (500K).
- Running `device_init_bisect_impl` plus a locked 1-seed polish cut `ms_init` to `283-290 ms` but raised 6-trial mean cut from `131,377` to `134,919`.

What worked without changing search quality parameters:
1. Collapsing isolated vertices in groups up to 32 inside `k_pair_iso_local`, plus stopping coarsening after two passes with `n <= 2048` and `< 0.5%` net reduction.
2. Adding `dev_cta_bfs_farthest` for hubs with `deg > 128` inside `device_coarsest_gpu.cu`, cutting `k_batched_coarsest_solve` 3.2x (`954.7 -> 297.7 ms`).
3. Splitting the spectral sweep across 32 CTAs per candidate for `tot_pins > 500K` (`k_batched_spectral_{init,accum,step,finish}`), keeping `sweeps=32`, `b_cap=16`, `fm_passes_gggp=2`, `deep_fm_passes=4`, and `pair_iters=12`.

This brought `as-Skitter` `ms_init` down from `~2.22 s` to `~0.84 s` average across 5 seeds (`cut` `127,582-140,217`, mean `134,750`). Multi-seed quality (`seeds 1..3`, `np=4`) also improved on `web-Google k=16` (`27,289 -> 26,871` mean), `nlpkkt120` (`79,429 -> 78,536` mean), and `soc-LiveJournal1` (`825,897 -> 757,661` mean).

Extended runs (`np=4`, `k=2`, `--eps 0.05 --seed 1`) also passed on 9 additional real matrices (22.3M-85.4M pins, 0.65-1.11 s on meshes/FEM/CFD/OPF and 4.97 s on `sx-stackoverflow`) and pushed synthetic RMAT up to 1.27B pins:
- `rmat23 --avg 80` (627.3M pins): `57.67 s` (`load=69.23 s`, `cut=109,237`, `20.13 GB` avg HBM).
- `rmat24 --avg 60` (959.5M pins): `105.91 s` (`load=107.86 s`, `cut=3,661,383`, `33.92 GB` avg HBM).
- `rmat24 --avg 80` (1.27B pins): `137.80 s` (`load=144.83 s`, `cut=6,922,832`, `43.71 GB` avg HBM).

At 1.27B pins, single-core host RMAT generation exceeded GPU partitioning time.

## Static `v0` rebalance experiment (reverted)

Three level-0 `v0` / tie-hash layouts were tried to reduce GPU 0 skew on `rmat23` (`[32631, 20259, 15295, 11487]` MiB):
- Pure pin-prefix `v0` + hashed ties flattened level-0 upload (`158-163 MB` on `rmat20`), but gave GPU 0 15x fewer vertices, migrating nets to GPU 3 (`69,607 MiB`, `cut=124,321`) and slowing `kway_rmat14/16` 4-5x.
- Hashed ties alone broke locality and pushed `rmat23` to `48,827 MiB` max (`72.11 s`, `cut=114,264`).
- Blended `v0` (`row_deg + avg_w`, original ties) flattened real graphs nicely (`soc-LiveJournal1` `5733-5791 MiB`) but still pushed `rmat23` GPU 3 to `60,677 MiB` (`68.86 s`, `cut=122,626`).

Reverted `src/mpi/mpi_dist.cpp` to `block_starts(n, nranks)` with co-located lower-rank ties.

## Atomic aggregation fix (`device_contract.cu`, `device_refine.cu`)

Inspecting `nsys` per `deviceId` showed GPU 0 spending `2.64-2.77x` longer than GPUs 1-3 (`3,751.5` vs `1,422.1 ms` on `soc-LiveJournal1`), made worse by global `atomicAdd` serialization. Adding shared-memory CTA counter aggregation in `k_inc_{count_pins,pack_csr}` and `k_hub_asm_{count,pack}` cut `k_inc_count_pins` 45.2x (`256.56 -> 5.67 ms`) and `k_inc_pack_csr` 10.1x (`262.84 -> 26.08 ms`). Adding warp run-length voting in `k_count_owned_sig_pins` and `k_accum_hub_sig_pins` cut `k_accum_hub_sig_pins` 1.91x on `soc-LiveJournal1` and 3.82x on `as-Skitter`.

| Matrix (k) | Before (ms) | After (ms) | c / i / r (ms) | Cut (km1) |
|---|---:|---:|---|---:|
| `rmat23` 627.3M (2) | 57,670.3 | 30,524.8 | 23,071.7 / 1,606.6 / 5,340.9 | 130,658 |
| `kron_g500-logn20` 89.1M (2) | 6,343.9 | 4,144.5 | 2,578.1 / 487.2 / 826.9 | 106,189 |
| `soc-LiveJournal1` 68.0M (2) | 5,419.7 | 4,652.1 | 3,166.7 / 300.2 / 1,044.6 | 737,486 |
| `as-Skitter` 22.0M (2) | 3,086-3,381 | 2,808.3 | 1,273.8 / 737.7 / 790.0 | 133,446 |
| `web-Google` 4.82M (2) | 1,330.6 | 1,263.8 | 718.8 / 180.1 / 359.3 | 7,534 |
| `web-Google` 4.82M (16) | 2,157.7 | 2,063.7 | 913.7 / 538.4 / 602.8 | 16,370 (26,698) |
| `delaunay_n23` 50.3M (2) | 1,028.9 | 1,044.7 | 793.1 / 30.6 / 217.6 | 5,668 |
| `nlpkkt120` 96.8M (2) | 1,277.7 | 1,259.2 | 922.7 / 54.9 / 270.2 | 77,942 |

Verification at this checkpoint: clean build with 0 warnings, `check_dist_patoh` 58/58 passed, `eval_gpu --test` 22/22 passed at `np=1` and `np=4`.

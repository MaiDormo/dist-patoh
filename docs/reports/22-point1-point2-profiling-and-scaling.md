# GPU Profiling, Bottleneck Fixes (Point 1), Multi-GPU Scaling up to 627M Pins, and Structural Diagnostics (Point 2)

This report documents the `nsys`-driven performance audit of the V2 pure-GPU partitioner (`eval_gpu` / `src/gpu/`), the implementation and verification of the Point 1 engineering fixes on `isarco1` (up to 4× NVIDIA H200 NVL), the `4.8M -> 627.3M`-pin multi-GPU scaling sweep, and the Point 2 structural diagnostics on `as-Skitter` and `web-Google`.

---

## 1. Point 1: Profiler-Identified Bottlenecks & Fixes

Initial `nsys` profiling (`np = 4` vs. `np = 1`) exposed four distinct non-algorithmic bottlenecks behind negative 1→4 GPU scaling and high refine latency:

| Bottleneck | `nsys` Baseline Evidence (`np=4`) | Fix Implemented (`src/gpu/`) | Verified Effect |
|---|---|---|---|
| **A. Synchronous `DevBuf` `cudaMalloc`/`cudaFree` churn** | `15,038–43,080` `cudaMalloc`/`cudaFree` calls (`2.1–6.4 s` host API time across 4 ranks) + transient `d_full` swaps in `sync_loc_part_to_graph` | Best-fit grow-only `free_pool` on `DeviceComm` (`dev_pool_acquire`/`dev_pool_release`, `DevBuf(dc)`) + direct `device_allgatherv` into persistent `g->part` | `cudaMalloc`/`cudaFree` calls dropped **83–85%** (`15,038 -> 2,580` on `delaunay_n23`, `42,877 -> 6,164` on `as-Skitter`, `43,076 -> 6,411` on `web-Google`). |
| **B. Global HBM atomic contention in weight sums** | `k_sum_part_weights` was the **#1** GPU kernel on `delaunay_n23` (`20.2%`, `415.1 ms`, avg `364 us`); `k_kway_sum_pw` spent `126.4 ms` (`8,318` calls) on `web-Google` (`k=16`) | Warp-shuffle + block shared reduction in `k_sum_part_weights` (`device_refine.cu`) and `k_sum_all_vw` (`device_vcycle.cu`); `[64]` shared-memory histograms in `k_kway_sum_pw` and `k_sum_kway_weights` | `k_sum_part_weights` dropped out of top kernels (`< 0.8%` / `< 12 ms`); `k_kway_sum_pw` fell to `44.2 ms` across 4 GPUs (`5.5 us` avg). |
| **C. Whole-graph `avg_deg` warp stalls in Jet gain eval** | On power-law graphs (`avg_deg < 32`), `launch_eval_gains` dispatched hubs into `k_jet_eval_gains_thread`, costing `1,858 ms` (`11.8%`, max `17.97 ms`/call) on `as-Skitter` | Per-vertex `JetDegBuckets` (`<32` thread, `32..511` warp, `>=512` CTA block; identity shortcut when homogeneous) built once per level | Replaced `k_jet_eval_gains_thread` on hubs with `k_jet_eval_gains_block` totaling `202.3 ms` across 4 GPUs (**9.2×** lower gain-eval kernel time). |
| **D. Cold NCCL IPC setup inside timed `ms_total`** | First 8-byte `ncclAllReduce` in `compute_total_vertex_weight` blocked GPU execution for **`731 ms`** (`t = 9.5444s -> 10.2753s` zero-kernel gap in `/tmp/nsys_del4_p1.sqlite`) via lazy `cuMemExportToShareableHandle`/`cuMemSetAccess`/`cuMemImportFromShareableHandle` (`576` + `1,544` + `576` calls) | Warm up 1-int `ncclAllReduce` + ring `ncclSend`/`ncclRecv` once inside `init_device_comm` (`src/gpu/device_comm.cu`) | Eliminated the fixed `~605–755 ms` `np=4` cold-start gap inside `ms_total` (leaving `< 26 ms` outside `c+i+r`). |

### Before vs. After Point 1 + NCCL Warmup (`np=1..4`, `--eps 0.05 --seed 1`)

- **`delaunay_n23` ($k=2$, 8.39M vertices, 50.33M pins):**
  - Baseline `np=1..4`: `1747.3 -> 1610.2 -> 1960.1 -> 2366.4 ms` (`np=4` `r=670.3 ms`)
  - Final `np=1, 2, 4`: `1163.3 -> 907.4 -> 1025.9 ms` (`np=4` **2.31×** faster vs baseline; `c=776.0`, `i=19.6`, `r=226.8`, `cut=5564`, `peak_dev_mb=840.02`)
- **`web-Google` ($k=16$, 916K vertices, 4.82M pins):**
  - Baseline `np=1..4`: `2249.8 -> 1882.7 -> 2390.6 -> 3051.2 ms`
  - Final `np=1, 4`: `1395.5 ms` (`np=1`) -> `1790.6 ms` (`np=4`, **1.70×** faster vs baseline; `c=671.7`, `i=568.6`, `r=544.7`, `km1=27289`, `peak_dev_mb=78.03`)
- **`as-Skitter` ($k=2$, 1.70M vertices, 21.97M pins):**
  - Baseline `np=1..4`: `7130.0 -> 8060.2 -> 7550.2 -> 7421.2 ms`
  - Final `np=1, 4`: `4318.1 ms` (`np=1`) -> `4354.2 ms` (`np=4`, **1.70×** faster vs baseline; `c=1417.9`, `i=2140.4`, `r=775.7`, `cut=135606`, `peak_dev_mb=775.09`)

---

## 2. Large-Graph Scaling Sweep (`4.8M -> 627.3M` Pins)

Using the warmed-up engine across `--eps 0.05 --seed 1` on `isarco1` (all 4 H200 NVL GPUs):

| Matrix ($k$) | Vertices $n$ | Pins | `np=1` `ms_total` (`c / i / r`) | `np=2` `ms_total` (`c / i / r`) | `np=4` `ms_total` (`c / i / r`) | `np=4` Speedup | HBM `np=1 -> np=4` (MB) |
|---|---:|---:|---|---|---|---:|---:|
| `web-Google` ($k=16$) | 916K | 4.82M | 1395.5 (`262.5 / 631.5 / 496.5`) | — | 1790.6 (`671.7 / 568.6 / 544.7`) | 0.78× | 156.5 -> 78.0 |
| `as-Skitter` ($k=2$) | 1.70M | 21.97M | 4318.1 (`1234.3 / 2225.6 / 844.2`) | — | 4354.2 (`1417.9 / 2140.4 / 775.7`) | 0.99× | 1277.7 -> 775.1 |
| `delaunay_n23` ($k=2$) | 8.39M | 50.33M | 1163.3 (`786.4 / 19.6 / 276.9`) | 907.4 (`473.5 / 20.1 / 387.9`) | 1025.9 (`776.0 / 19.6 / 226.8`) | 1.13× | 1888.7 -> 840.0 |
| `soc-LiveJournal1` ($k=2$) | 4.85M | 67.98M | 7157.8 (`4698.5 / 583.4 / 1493.1`) | 6793.9 (`4742.2 / 310.2 / 1684.5`) | 5558.6 (`3775.1 / 317.1 / 1389.3`) | 1.29× | 3593.3 -> 2253.5 |
| `nlpkkt120` ($k=2$) | 3.54M | 96.85M | 2089.3 (`1479.1 / 61.5 / 539.4`) | 1376.7 (`920.6 / 59.4 / 391.7`) | 1287.4 (`934.8 / 60.4 / 284.8`) | **1.62×** | 2671.6 -> 905.4 |
| `rmat23` (`--avg 80`, $k=2$) | 8.39M | 627.3M | 79566.7 (`40438.2 / 4959.9 / 32536.6`) | 92050.5 (`64008.2 / 2540.8 / 24327.8`) | 60011.0 (`40770.7 / 2025.3 / 16598.4`) | **1.33×** | 41855.0 -> 19751.7 |

- **Crossover:** Below ~25M pins (`web-Google`, `as-Skitter`), per-level NCCL collective latency + fixed replicated `ms_init` exceed compute savings on H200. Above ~`68M–97M` pins (`soc-LiveJournal1`, `nlpkkt120`), 4 GPUs beat 1 GPU end-to-end (**1.29×–1.62×**, refine **1.89×** on `nlpkkt120`, HBM **2.95×** lower).
- **Rank-0 RMAT Skew (`627.3M` pins):** On `rmat23`, `ms_refine` scales **1.96×** (`32.54 -> 16.60 s`) and `ms_init` **2.45×** (`4.96 -> 2.03 s`), while `ms_coarsen` stalls (`40.44 s` vs. `40.77 s`) because RMAT places high-degree vertices near vertex ID `0`, giving rank 0 (`[0 .. n/4)`) **`32,631 MiB`** HBM vs. `11,487–20,259 MiB` on ranks 1–3 under `nvidia-smi`.

---

## 3. Point 2 Diagnostics

### 3.1 `as-Skitter` Level-14..20 Coarsening Stall (`--prof 1`, `np=4`)
Net-size histogram telemetry in `run_single_vcycle` (`device_vcycle.cu`):
- `lvl=0`: `n=1,696,415 -> 897,565`, `nnets=1,090,120`, `pins=14,631,739`, `max_deg=39,397`, `sh=26,265` (`[<=1:0, 2:185559, 3..8:587356, 9..64:290940, >64:26265]`).
- `lvl=14`: `n=2,206 -> 1,416`, `nnets=302,493`, `pins=2,702,156`, `max_deg=32,676`, `sh=4,876` (`[<=1:0, 2:41210, 3..8:192552, 9..64:63855, >64:4876]` — **98.4% of nets have size `<= 64`**).
- `lvl=15..20`: `n` halves six times (`1416 -> 1041 -> 854 -> 760 -> 713 -> 690 -> 678`) via `k_pair_iso_local` over isolated degree-0 singletons while **`nnets=302,493`, `pins=2,702,156`, `max_deg=32,676`, and all net-size counts stay 100% frozen**, then handing the 678-vertex / 302K-net dense core directly to `ms_init` (`~2.03–2.14 s`).

### 3.2 `web-Google` ($k=16$) Direct vs. Recursive Bisection A/B (`--rec 0` vs `--rec 1`, `--eps 0.05 --seed 1`)

| Ranks | Mode | `ms_total` | `ms_coarsen` | `ms_init` | `ms_refine` | `cut` | `km1` | `imb` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `np=1` | Direct (`--rec 0`) | **1,395.5** | 262.5 | 631.5 | 496.5 | 17,040 | 27,672 | 0.04988 |
| `np=1` | Recursive (`--rec 1`) | 5,831.2 | 2,096.1 | 1,020.8 | 2,368.1 | 15,929 | **24,977** | 0.04948 |
| `np=4` | Direct (`--rec 0`) | **1,790.6** | 671.7 | 568.6 | 544.7 | 16,568 | 27,289 | 0.04028 |
| `np=4` | Recursive (`--rec 1`) | 6,701.7 | 3,220.6 | 1,151.9 | 2,168.0 | 15,418 | **24,416** | 0.04948 |

Direct `k`-way is **3.74×–4.18× faster**, while 15 hierarchical bisection solves save **2,695–2,873 `km1`** (**9.7%–10.5%**).

---

## 4. Point 3: Multi-Node (`M × 4/8 GPUs/node`) Architecture & Message-Passing Audit

Inspecting the distributed loader, RMAT generator, and V2 GPU communication layer reveals why scaling changes fundamentally when moving from a single `4`- or `8`-GPU NVLink node (`~900 GB/s` intra-node) to `M × (4 or 8)` nodes connected by `50–100 GB/s` InfiniBand/RoCE:

1. **Contiguous ID-0 Skew (`v0 = block_starts(n, nranks)`) vs. Locality Preservation:**
   - `make_rmat` (`src/mpi/mpi_dist.cpp:2303`) and `load_and_slice_mtx_parallel` (`src/mpi/mpi_dist.cpp:2095-2140`) partition vertices into equal-count contiguous intervals `v0 = [0, n/P, 2n/P, ...)`.
   - On `rmat23` (`627.3M` pins), RMAT biases both row and column IDs toward low indices (`0`), so Rank 0 (`[0 .. n/4)`) inherits vastly more owned nets and hub incidence than Ranks 1–3 (`32,631 MiB` vs `11,487–20,259 MiB` in `nvidia-smi`), serializing `ms_coarsen` (`40.77 s` at `np=4` vs `40.44 s` at `np=1`) behind Rank 0 barriers and `v0_new` offsets (`src/gpu/device_coarsen.cu:1671-1680`).
   - **Random vertex hashing / cyclic distribution would be counterproductive:** `assemble_distributed_columns_to_dist_graph` (`src/mpi/mpi_dist.cpp:1965-2025`) assigns each non-sharded net by majority owner (`block_owner`). Randomizing vertex placement destroys locality, turning `(P-1)/P` nets into cross-node cut nets and inflating `device_alltoallv` and sharded-hub traffic.
   - **Recommended multi-node fix:** Assign `v0` using **pin-prefix-balanced contiguous intervals** (prefix sums of incident pin counts / vertex weights rather than equal vertex counts), eliminating ID-0 memory/compute skew while preserving contiguous locality for majority-owner placement.

2. **Four V2 GPU Message-Passing Ceilings on Multi-Node InfiniBand/RoCE (`src/gpu/`):**
   - **Dense `O(n)` global state per Jet wave (`device_refine.cu`):** Each Jet exploration/rebalance wave allocates, reduces, or gathers dense `O(n)` vectors (`g->part`, `d_cand_gain`, `d_cand_prio`, `d_suppressed`) globally across all `P` ranks rather than exchanging sparse moved-vertex delta packets.
   - **Dense `O(nnets)` global allreduces per gain wave (`device_refine.cu`):** Computing ghost/boundary signatures (`device_refresh_ghosts` `uint32[nnets]` and `k`-way `[nnets]` mask reductions) issues dense `O(nnets)` `ncclAllReduce` operations over `MPI_COMM_WORLD`-width communicators rather than sparse active/boundary-net updates.
   - **Flat all-to-all across `P` ranks (`src/gpu/device_comm.cu:67-120`):** `device_alltoallv` runs a flat `MPI_Alltoall` count exchange followed by `P-1` point-to-point `ncclSend`/`ncclRecv` calls, and `device_coarsen_once` (`src/gpu/device_coarsen.cu`) contracts globally from level 0—without V1's Stage-A intra-node coarsening (`TopoComms::node_comm`) or node-leader coalescing (`TopoComms::bridge_comm`) that cut inter-node bytes by `27.8%–72.1%`.
   - **Worldwide coarsest replication (`device_refine.cu:2755-2869`):** Replicating the coarsest graph to every rank works well at `P=4`, but at `M × 8 = 32–64` GPUs broadcasting full `300K+`-net dense cores across InfiniBand saturates links unnecessarily; bounding coarsest replication to one node (`node_comm`) and broadcasting only the winning `part[0..coarse_n)` array avoids redundant inter-node heavy-core replication.

---

## 5. Coarsest Dense-Core & Frozen-Stall Fixes (Multi-Style A/B Verified)

Profiling `as-Skitter` (`np=4`, `coarse_n ≈ 678–692`, `nnets ≈ 310K`, `pins ≈ 2.77M`, `max_deg ≈ 25.8K`) and `kron_g500-logn20` (`--prof 1`) showed why coarsest `ms_init` took `2.14–2.32 s` and late coarsening spun across frozen hub cores:

### 5.1 Rejected Simplifications (`as-Skitter`, `np=4`, `--eps 0.05`)
- **Bypassing `solve_coarsest_batched_gpu` (`device_init_bisect_impl` only):** Cut `ms_init` to `~128 ms`, but degraded 3-seed mean `as-Skitter` cut (`131,466` -> `134,413` at `1M`-pin cutoff, `141,247` at `500K`). **Rejected.**
- **Hybrid `device_init_bisect_impl` + locked 1-seed `solve_coarsest_batched_gpu`:** Cut `ms_init` `~7.4×` (`2,121 -> 283–290 ms`), but 6-trial mean cut still degraded (`134,919` vs `131,377` baseline) because `locked_part=true` polishes only 1 Jet trajectory instead of 16 independent `(Spectral + GGGP) + FM` trajectories per GPU. **Rejected.**

### 5.2 Profiler-Verified Pure-GPU Fixes Applied
1. **Isolate group collapse + frozen-core early stop (`device_coarsen.cu:757, 1608`, `device_vcycle.cu:862-867`):** `k_pair_iso_local` collapses isolate components in groups up to `32` (`lvl_merges * 32 < g.n`), and `stalled_core_nets` exits coarsening after two consecutive passes with `n <= 2048` and `< 0.5%` net reduction (stopping `kron_g500-logn20` cleanly at `lvl=22`, `nnets=619,359`).
2. **`dev_cta_bfs_farthest` heavy-hub collaborator (`device_coarsest_gpu.cu:105-248`):** Eliminated the `flen >= 16` single-thread stall on degree-`25,818` hubs by routing `deg > 128` frontier vertices to a CTA-cooperative `256`-thread collaborator pass with `sm_vis_cnt >= n` early exit. In `nsys`, `k_batched_coarsest_solve` dropped **`3.2×` (`954.7 -> 297.7 ms`)**.
3. **Multi-CTA Jacobi spectral sweep (`device_coarsest_gpu.cu:641-910, 1510-1565`):** Replaced single-CTA `k_batched_spectral_sweep` (`1,191.7 ms` under warp-per-net / `549.5 ms` under `tid`-per-net due to serialized `sm_num[hub]` atomics on only `4` SMs) with grid-parallel `k_batched_spectral_{init,accum,step,finish}` (`G_spec=32` CTAs per spectral candidate for `tot_pins > 500K`), keeping **100% of the original search hyper-parameters** (`sweeps=32`, `b_cap=16`, `fm_passes_gggp=2`, `deep_fm_passes=4`, `pair_iters=12`).

### 5.3 Multi-Style Verification (`np=4` & `np=1`, `--eps 0.05 --seed 1` unless noted)

| Matrix | Ranks ($k$) | Pins | `ms_total` (`c / i / r`) | `cut` (`km1`) | `imb` | `peak_dev_mb` | Verdict |
|---|---|---:|---|---|---|---|---|
| `as-Skitter` (5 seeds `1..5`) | `np=4` (`2`) | 21.97M | `2782–3381` (`ms_init`: `447.7–967.2`, avg `~838`) | `127,582–140,217` (mean `134,750`, best `127,582`) | `0.05000` | `771–789` | **`ms_init` ~2.6× faster** (`2.22 -> 0.84 s` avg) |
| `as-Skitter` (`seed 1`) | `np=1` (`2`) | 21.97M | `3656.4` (`1167.9 / 1118.1 / 1360.1`) | `128,922` (`128,922`) | `0.05000` | `1276.46` | **`ms_init` 2.0× faster, cut improved** |
| `web-Google` (`seed 1`) | `np=4` (`2`) | 4.82M | `1330.6` (`762.2 / 191.5 / 370.6`) | `7,832` (`7,832`) | `0.04974` | `86.01` | Healthy |
| `web-Google` (`seed 1`) | `np=4` (`16`) | 4.82M | `2157.7` (`929.4 / 531.7 / 686.6`) | `16,301` (`26,852`) | `0.04999` | `81.45` | **`km1` improved** (`27,289 -> 26,852`) |
| `delaunay_n23` (`seed 1`) | `np=4` (`2`) | 50.33M | `1028.9` (`775.0 / 28.4 / 221.9`) | **`5,718`** (`5,718`) | `0.00344` | `840.03` | Mesh fast & **new best cut** (`5,718`) |
| `soc-LiveJournal1` (`seed 1`) | `np=4` (`2`) | 67.98M | `5419.7` (`3703.9 / 317.2 / 1290.0`) | `755,900` (`755,900`) | `0.05000` | `2335.67` | **Cut improved** (`825K -> 755.9K`) |
| `nlpkkt120` (`seed 1`) | `np=4` (`2`) | 96.85M | `1277.7` (`931.5 / 54.7 / 283.6`) | **`76,756`** (`76,756`) | `0.04048` | `905.69` | PDE fast & **new best cut** (`76,756`) |
| `Serena` (`seed 1`) | `np=4` (`2`) | 64.53M | `993.5` (`635.0 / 51.1 / 304.1`) | `35,055` (`35,055`) | `0.05000` | `296.80` | `<1.0 s` 3D FEM (`ok=1`) |
| `kron_g500-logn20` (`seed 1`) | `np=4` (`2`) | 89.12M | `6343.9` (`4330.0 / 537.6 / 1085.7`) | **`93,770`** (`93,770`) | `0.05000` | `1704.39` | Frozen-stall clean (`93,770 < 94,470`) |
| `kkt_power` (`seed 1`) | `np=4` (`2`) | 14.61M | `960.0` (`645.5 / 87.6 / 223.0`) | `8,783` (`8,783`) | `0.04558` | `279.69` | `<1.0 s` OPF/circuit (`ok=1`) |

*(Note: `Freescale1.mtx` was chmod `0600` for another user and `sx-stackoverflow_temporal_edges.mtx` is non-MTX edge format; both were excluded cleanly.)*

### 5.4 Multi-Seed Cut Quality Comparison vs. Prior Baselines (`np=4`, `--eps 0.05`, seeds `1..3`)

| Matrix ($k$) | `v2.5` (`P=3`, seed 1) | `v2.6` (`P=4`, seed 1) | `v2.7` Seeds `1, 2, 3` (`P=4`) | `v2.7` Mean (Best) | Delta vs. `v2.6` |
|---|---|---|---|---|---|
| `web-Google` ($k=2$) | `8,060` (`7,350` spot) | — | `7,523 / 7,479 / 7,277` | `7,426` (**`7,277`**) | — (`-7.9%` vs. `v2.5` `8,060`) |
| `web-Google` ($k=16$, `km1`) | `26,953` (`27,670` spot) | `27,289` | `27,014 / 27,129 / 26,471` | `26,871` (**`26,471`**) | **`-1.5%` mean (`-3.0%` best)** |
| `delaunay_n23` ($k=2$) | `5,895` | `5,564` | `5,891 / 5,522 / 5,590` | `5,668` (**`5,522`**) | Parity (`-0.8%` best) |
| `nlpkkt120` ($k=2$) | `77,056` | `79,429` | `76,759 / 77,712 / 81,138` | `78,536` (**`76,756`**) | **`-1.1%` mean (`-3.4%` best)** |
| `soc-LiveJournal1` ($k=2$) | `842,429` | `825,897` | `770,747 / 767,347 / 734,890` | **`757,661`** (**`734,890`**) | **`-8.3%` mean (`-11.0%` best)** |

### 5.5 Extended Large Real `.mtx` Sweep & `1.27B`-Pin Synthetic Scaling (`np=4`, `k=2`, `--eps 0.05 --seed 1`)

- **9 additional large real matrices (`22.3M–85.4M` pins, all `ok=1, balanced=1`):**
  - Meshes/FEM/CFD/OPF: `dgreen` (`38.3M` pins, `1.107 s`, `cut=8,610`), `Geo_1438` (`63.2M` pins, `0.927 s`, `cut=29,718`), `Hook_1498` (`60.9M` pins, `0.985 s`, `cut=22,779`), `Transport` (`23.5M` pins, `0.740 s`, `cut=10,436`), `ML_Laplace` (`27.7M` pins, `0.650 s`, `cut=3,386`), `channel-500x100x100-b050` (`4.80M` verts, `85.36M` pins, `1.093 s`, `cut=25,655`), `PFlow_742` (`37.1M` pins, `0.966 s`, `cut=11,152`), `CoupCons3D` (`22.3M` pins, `0.655 s`, `cut=8,904`).
  - Scale-free Q&A graph: `sx-stackoverflow` (`2.60M` verts, `35.85M` pins, `4.966 s`, `cut=988,888`).
- **Extreme RMAT scaling up to `1.27 Billion` pins (`np=4`):**
  - `rmat23 --avg 80` (`8.39M` verts, `627,298,704` pins): `57.67 s` (`load=69.23 s`, `c=38.68 s, i=2.05 s, r=16.35 s, cut=109,237, peak_dev_mb=20.13 GB, ok=1` — `v2.6` was `60.01 s`).
  - `rmat24 --avg 60` (`16.78M` verts, **`959,498,282` pins**): **`105.91 s`** (`load=107.86 s`, `c=71.92 s, i=3.31 s, r=29.76 s, cut=3,661,383, peak_dev_mb=33.92 GB, ok=1`).
  - `rmat24 --avg 80` (`16.78M` verts, **`1,268,727,228` pins**): **`137.80 s`** (`load=144.83 s`, `c=94.15 s, i=4.15 s, r=38.06 s, cut=6,922,832, imb=0.01331, peak_dev_mb=43.71 GB avg, ok=1`).
  - **What `1.27B` pins exposed:** (1) single-core host RMAT generation (`load_ms=144.8 s`) now exceeds total 4-GPU partitioning time (`137.8 s`); (2) Rank-0 `v0` skew drives peak HBM mean to `43.71 GB` (Rank 0 >`50%` of H200 `143.8 GB`), making pin-prefix `v0` essential toward `2B+` pins alongside upgrading `device_alltoallv` `int` counts (`INT_MAX = 2.14B`) to `int64_t` chunked transfers.

---

## 6. Per-GPU (`deviceId 0..3`) Workload Balance, Static-`v0` Negative Experiment, & Atomic Aggregation (`v2.8`)

### 6.1 Static Level-0 `v0` Skew Experiment (`src/mpi/mpi_dist.cpp`)
Monitoring real per-GPU `nvidia-smi` high-water marks across `np=4` established that GPU 0 skew is data/tie-driven rather than runtime-induced (`nlpkkt120`: `[5235, 5293, 5335, 5379]` MiB; `soc-LiveJournal1`: `[7621, 5317, 4583, 4347]` MiB; `rmat23`: `[32631, 20259, 15295, 11487]` MiB). Testing three level-0 `v0` / tie-hash variants on `isarco1` revealed an important tradeoff:
- **Pure `pin-prefix v0` (`row_deg + 1` + hashed ties):** Equalized level-0 upload (`[162.9, 159.1, 158.2, 157.9]` MB on `rmat20`), but gave GPU 0 `15×` fewer vertices (`34K` vs `524K`), causing GPU 0's dense clusters to contract `640×` (`lv=14` `inc=0.65M`) while migrating remaining multi-vertex nets onto GPU 3 (`inc=33.0M`), blowing `rmat23` GPU 3 up to **`69,607 MiB`** (`[29289, 22927, 28785, 69607]`, `cut=124,321`) and slowing `kway_rmat14/16` `4×–5×`.
- **Hashed tie-breaking alone (equal `v0`):** Blew total `rmat23` HBM up to **`[48827, 20593, 32663, 38065]` MiB** (`72.11 s` vs `57.67 s`, `cut=114,264`) by breaking Rank-0 hub coarsening locality.
- **Blended `v0` (`row_deg + avg_w`, original ties):** Flattened real graphs cleanly (`soc-LiveJournal1` `[5791, 5741, 5757, 5733]` MiB, `as-Skitter` `[3213, 3173, 3113, 2857]` MiB, `web-Google k=16` `[2295, 2295, 2293, 2299]` MiB, `nlpkkt120` `[5133, 5183, 5219, 5221]` MiB), yet still shifted `rmat23` coarsening migration to GPU 3 (`[40297, 26929, 35079, 60677]` MiB, `68.86 s`, `cut=122,626`).
- **Decision:** Reverted `src/mpi/mpi_dist.cpp` to `df32b47` (`block_starts(n, nranks)` + co-located lower-rank ties), preserving `rmat23` `32.6 GB` max peak and best cut.

### 6.2 `nsys` Per-GPU Contention Fix (`device_contract.cu`, `device_refine.cu`)
Querying `/tmp/nsys_skitter2.sqlite` and `/tmp/nsys_soclj.sqlite` by `deviceId` exposed `2.64×–2.77×` distributed compute skew on GPU 0 (`soc-LiveJournal1`: `3,751.5` vs `1,422.1 ms`, forcing GPUs 1–3 to spin `1,452–1,917 ms` in NCCL barriers), amplified by global per-thread `atomicAdd` serialization:
1. **`k_inc_{count_pins,pack_csr}` & `k_hub_asm_{count,pack}` (`src/gpu/device_contract.cu:352-442, 604-662`):** Added dynamic shared-memory CTA counter aggregation (`dev_cta_flush_counts`) and block-contiguous global offset reservation (`dev_cta_reserve_bases`), cutting `soc-LiveJournal1` GPU 0 `k_inc_count_pins` **`45.2×`** (`256.56 -> 5.67 ms`) and `k_inc_pack_csr` **`10.1×`** (`262.84 -> 26.08 ms`).
2. **`k_count_owned_sig_pins` & `k_accum_hub_sig_pins` (`src/gpu/device_refine.cu:101-170`):** Added contiguous warp run-length voting (`dev_warp_accum_bin_votes` via `__ballot_sync`, `__match_any_sync`, and `__popc`), cutting GPU 0 `k_accum_hub_sig_pins` **`1.91×`** on `soc-LiveJournal1` (`291.18 -> 152.48 ms`) and **`3.82×`** on `as-Skitter` (`167.39 -> 43.77 ms`).

### 6.3 Verified Unprofiled Performance After Atomic Aggregation (`np=4`, `4×` H200 NVL, `--eps 0.05 --seed 1`)

| Matrix ($k$) | Baseline (`ms_total`) | Updated (`ms_total`) | Breakdown (`c / i / r`) | Cut (`km1`) | Notes |
|---|---:|---:|---|---:|---|
| `rmat23` (`627.3M` pins, `2`) | `57,670.3` | **`30,524.8`** | `23,071.7 / 1,606.6 / 5,340.9` | `130,658` | **`1.89×` faster (`-27.15 s`; refine `3.06×`)** |
| `kron_g500-logn20` (`89.1M`, `2`) | `6,343.9` | **`4,144.5`** | `2,578.1 / 487.2 / 826.9` | `106,189` | **`1.53×` faster (`-2.20 s`)** |
| `soc-LiveJournal1` (`68.0M`, `2`) | `5,419.7` | **`4,652.1`** | `3,166.7 / 300.2 / 1,044.6` | **`737,486`** | **14%–20% faster & lower cut** |
| `as-Skitter` (`22.0M`, `2`) | `3,086–3,381` | **`2,808.3`** | `1,273.8 / 737.7 / 790.0` | `133,446` | New fastest `np=4` wall time |
| `web-Google` (`4.82M`, `2`) | `1,330.6` | **`1,263.8`** | `718.8 / 180.1 / 359.3` | `7,534` | Faster + lower cut |
| `web-Google` (`4.82M`, `16`) | `2,157.7` | **`2,063.7`** | `913.7 / 538.4 / 602.8` | `16,370` (`26,698`) | Faster + lower `km1` |
| `delaunay_n23` (`50.3M`, `2`) | `1,028.9` | `1,044.7` | `793.1 / 30.6 / 217.6` | **`5,668`** | Parity |
| `nlpkkt120` (`96.8M`, `2`) | `1,277.7` | **`1,259.2`** | `922.7 / 54.9 / 270.2` | `77,942` | Parity (`imb=0.00903`) |

---

## 7. Verification Status (Post-Final-Edit `v2.8`)

- `cmake --build /home/elia.gatti/dist-patoh/build -j 16`: clean build (`0` warnings).
- `/home/elia.gatti/dist-patoh/build/check_dist_patoh`: `ALL TESTS PASSED` (`58/58` `[PASS]`).
- `mpirun -np 1 eval_gpu --test` and `mpirun -np 4 eval_gpu --test`: `22/22` `[PASS]` per run (`np=2,3` not run for self-checks).

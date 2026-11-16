# Round 3 CUDA Kernel & Multilevel Speed/Quality Report (`baldo` `edu02` L40S + Local AC)

**Date:** 2026-11-16  
**Cluster Hardware:** Node `edu02` (`--partition=edu-medium --account=vella.edu --gres=gpu:1`), `NVIDIA L40S (48 GB)`, `CUDA/12.5.0`, OpenMPI `4.1.5-GCC-12.3.0`, GCCcore `13.3.0`.  
**Verification Gates:** `check_dist_patoh` (`ALL TESTS PASSED`, `T1..T58`) and `mpirun -np 4,8 eval_dist_mpi --self-check` (`ok=1`, `parity=1`, `determinism=1`) passed on both cluster (`USE_CUDA=ON`) and local builds.

---

## 1. Key Algorithmic & GPU Kernel Upgrades

1. **3-Tier Bit-Exact GPU Coarsening (`mpi_cuda_kernels.cu` + `mpi_coarsen.cpp`):**
   - Compacted uploaded nets on each rank to locally-incident small nets (`loc_nnets`), avoiding $O(\text{global nnets})$ empty CSR uploads on sparse levels.
   - Added 3-tier candidate scoring on GPU with exact 64-bit integer accumulation (`net_add`) and deterministic `dev_mix_net` tie-breaking:
     - `k_cluster_propose_small` ($\le 16$ 2-hop pins): 1 thread/vertex in registers.
     - `k_cluster_propose_warp` ($17 \dots 192$ 2-hop pins): 1 warp/vertex in a 256-slot shared-memory open-addressed hash table ($\le 75\%$ max load).
     - `k_cluster_propose_cta` ($193 \dots 16384$ 2-hop pins): 1 CTA (8 warps, 256 threads)/vertex in a 2048-slot shared-memory hash table with volatile early-exit on overflow (`> 1600` distinct neighbor clusters), eliminating the 256-slot warp hash table overflow storm on scale-free graphs (`com-youtube`).
   - Bound each local MPI rank to `lrank % ndev` via `cudaSetDevice` (`OMPI_COMM_WORLD_LOCAL_RANK` / `MPI_LOCALRANKID` / `SLURM_LOCALID`).
   - Added rank-independent `< 1%` pass early-stop after pass 2 in `cluster_rounds` (`!opt.preserve_part && n > 65536`).
2. **Coarsest `fold_solve` & Band-FM Polish (`mpi_refine.cpp`, `lsh_cluster.cpp`, `init_partition.cpp`):**
   - Added `big_net_sample` (`esz > 2048`) and single-round LP (`lpr = 1`) when `hier.back().nverts > 32768`, plus pairwise isolate-packing fallback when `phg_cluster_level` stalls.
   - Added parallel MPI seed evaluation (`--parallel-fold-seeds 1`) across ranks and capped `nseeds <= 16` when coarsest `nverts > 4096 || pins > 200000`.
   - Added `patience` early-stopping to `serial_fm_refine` (`fm_pat` in `fold_solve` when `nverts > 16384 || pins > 1000000`, and `bp_mp = 3, bp_pat` in `band_fm_polish` when `band_pins > 200000`).
3. **Distributed Boundary Band-FM Polish & Refinement Scheduling (`mpi_refine.cpp`, `mpi_fold.cpp`):**
   - Added `band_fm_polish` (`--band-polish-max-v`), `--skip-jet-on-polish`, `--min-shrink-pct`, `--jet-patience`, and `--jet-fine-rounds`.

---

## 2. Cluster `NVIDIA L40S` CUDA A/B Results (`np=4`, Slurm Job `1541748`, [round3_cuda_ab_l40s.csv](file:///home/elia/university/dist-patoh/docs/round3_cuda_ab_l40s.csv))

Across all 9 benchmarked configurations, `--cuda 0` and `--cuda 1` produce **100% bit-exact cuts, imbalances, and partition hashes**:

| Graph | Variant | Cut | `--cuda 0` `ms_coarsen` / `ms_total` | `--cuda 1` `ms_coarsen` / `ms_total` | Coarsen Speedup | Total Speedup | Partition Hash (`cu0 == cu1`) |
|---|---|---:|---:|---:|---:|---:|---|
| `shipsec1` | `agg_r3_fast` | **2,604** | `1183ms` / `1720ms` | **`235ms` / `776ms`** | **5.03x** | **2.22x** | `5456017822958289117` |
| `web-Google` | `agg_r3_fast` | **5,836** | `6580ms` / `9024ms` | **`1830ms` / `4255ms`** | **3.60x** | **2.12x** | `14226822174954206212` |
| `cant` | `agg_r3_fast` | **486** | `525ms` / `937ms` | **`250ms` / `663ms`** | **2.10x** | **1.41x** | `16272415528277908714` |
| `consph` | `agg_r3_fast` | **4,704** | `963ms` / `2179ms` | **`468ms` / `1690ms`** | **2.06x** | **1.29x** | `9529145215158312165` |
| `com-youtube` | `agg_r3_fast` | **101,972** | `10852ms` / `21579ms` | **`5968ms` / `16753ms`** | **1.82x** | **1.29x** | `4858425218299964000` |
| `com-youtube` | `agg_r3_qual` | **67,351** | `29734ms` / `50709ms` | **`16012ms` / `37011ms`** | **1.86x** | **1.37x** | `1132168126899677404` |
| `webbase-1M` | `agg_r3_fast` | **396** | `1353ms` / `3499ms` | **`1370ms` / `3513ms`** | 0.99x | 1.00x | `16838095316173847957` |
| `torso1` | `agg_r3_fast` | **1,911** | `1708ms` / `8304ms` | **`1668ms` / `8359ms`** | 1.02x | 0.99x | `344355025351730616` |
| `torso1` | `msp=0.08` | **2,020** | `1115ms` / `7611ms` | **`1114ms` / `7800ms`** | 1.00x | 0.98x | `16332921786585345121` |

- Notably, adding the 3-tier CTA hash kernel (`k_cluster_propose_cta`) reduced `com-youtube` GPU coarsening time from `28,883ms -> 5,968ms` (**4.84x** faster) on `agg_r3_fast` and `75,356ms -> 16,012ms` (**4.71x** faster) on `agg_r3_qual`.

---

## 3. Local Equal-Footing AC Benchmark vs Zoltan (`np=4`, [vs_zoltan_r5_ac.csv](file:///home/elia/university/dist-patoh/docs/vs_zoltan_r5_ac.csv))

| Graph | Zoltan (`cut` / `ms`) | `agg_r3_fast` (`0.04`) (`cut` / `ms`) | `agg_r5_fast` (`0.08`) (`cut` / `ms`) | `agg_r3_qual` (`cut` / `ms`) |
|---|---:|---:|---:|---:|
| `bcsstk13` | `479` / `9.0` | **454** / `282` | **454** / `296` | **454** / `677` |
| `bcsstk17` | `558` / `28.3` | **426** / `202` | **426** / `127` | **414** / `250` |
| `bcsstk25` | `356` / `27.4` | **324** / `396` | **342** / `182` | **330** / `1071` |
| `bcsstk30` | `716` / `110.5` | **598** / `680` | **586** / `416` | **535** / `1156` |
| `sherman5` | `0` / `9.7` | **0** / `22` | **0** / `22` | **0** / `45` |
| `cant` | `1212` / `269.1` | **486** / `805` | **486** / `761` | **486** / `1605` |
| `psmigr_1` | `3084` / `68.3` | **2896** / `1081` | **2904** / `951` | **2896** / `2144` |
| `consph` | `5137` / `411.4` | **4704** / `1845` | **4704** / `1676` | **4704** / `3833` |
| `shipsec1` | `3306` / `388.8` | **2604** / `1433` | **3090** / `1268` | **2604** / `3427` |
| `torso1` | `1418` / `608.6` | **1411** / `4323` | **1401** / `3292` | **1333** / `9488` |
| `web-Google` | `7124` / `1939.1` | **6487** / `6016` | **6881** / `5394` | **6896** / `13413` |
| `webbase-1M` | `1709` / `1204.4` | **396** / `3012` | **396** / `3014` | **389** / `6841` |
| `com-youtube` | `63745` / `4266.3` | `101972` / `18622` | `110122` / `16570` | `67351` / `44475` |

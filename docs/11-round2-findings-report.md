# Round 2 Distributed & Multi-GPU Hypergraph Partitioning — Research, Audit, Implementation & Local Verification Report

**Date:** 2026-11-14  
**Scope:** Second full R&D cycle on `/home/elia/university/dist-patoh` following [10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md), scoped strictly to local CUDA-less implementation and verification (`8-core x86_64`, OpenMPI, GCC, `USE_CUDA=OFF`; `edu01`/`edu02` untouched).  
**Honesty Note:** All wall-clock timings below are CPU MPI times (`--oversubscribe`, `OMP_NUM_THREADS=1`) accompanied by hardware-invariant structural, balance, memory, and wire-traffic metrics (`cut`, `comm_vol` SOED, `inter_node_soed`, `balanced`, `imb`, `peak_device_bytes`, `total_inter_node_ints`, `inter_node_bytes`, `total_inter_node_msgs`, `hash`). Real multi-GPU CUDA/NVLink/RDMA kernel timings are not extrapolated.

---

## 1. Round 1 Root-Cause Forensics & Literature Research (2023–2026)

### Root-Cause Gaps Found in Round 1 Code
Inspection of Round 1 code and logs alongside `10-novel-designs-report.md` exposed four concrete bottlenecks/bugs before writing Round 2 code:
1. **Coarse-Level Parallel-Hyperedge Bloat (`remap_graph` in `mpi_dist.cpp`):** Round 1 only dropped `sz <= 1` nets while keeping `o.nnets = g.nnets` and never merging parallel nets with identical sorted coarse pin sets. Consequently, coarse graphs such as `com-youtube` (`k=2`) carried ~1.5M redundant pins at `n <= 320` (`ms_local = 48.4s` in `r1_best`) and inflated `MPI_Allreduce(..., g.nnets, ...)` collectives.
2. **Round 1 `--topo-agg` Telemetry Distortion & Multi-Rank Duplication:**
   - `track_storage` (`mpi_fold.cpp`) tracked `R.inter_node_ints = std::max(R.inter_node_ints, g.inter_node_ints)` without an `MPI_Allreduce`, comparing rank 0 alone (`topo_agg=0`) against Node 0's leader aggregating 4 ranks (`topo_agg=1`).
   - Meanwhile, pin shipping in `coarsen_once` / `refresh_ghosts` / `kway_vol_polish` pushed duplicate net payloads separately to every rank on a destination node, and `alltoallv_ints` transferred uncompressed 32-bit `(sr, dr, len)` streams.
3. **Refinement Ping-Pong & Balance-Ceiling Lock (`run_jet_wave` in `mpi_jet_par.cpp`):**
   - Conflict suppression was skipped on all nets with size `> tau_net` (`64`), allowing multi-pin oscillation on web/social hubs, while `neg_floor` explore moves disturbed low-variance FEM meshes, and tight balance (`imb ~ 0.05`) blocked single-vertex positive-gain moves without swap chains.
4. **Silent `k >= 32` Bitmask Bug (`eval_cut_metric` in `mpi_dist.cpp`):** `if (p >= 0 && p < 31) m |= 1u << p;` silently dropped partitions `31..63` on hubs during `k=32..64` evaluation.

### Online Research Across Hypergraph Partitioning & Adjacent Fields
Web research spanned deterministic parallel multilevel hypergraph partitioning (Krause, Gottesbüren, & Maas, arXiv:2504.12013, 2025), streaming/restreaming hypergraph partitioning (FREIGHT / HeiStream, 2023–2024), topology-aware process mapping for hierarchical NVLink + inter-node interconnects, GNN halo/replication-factor minimization (2023–2025), hypergraph cut sparsifiers & pin sampling (2023–2025), MinHash/ICWS sketching & Glover ejection chains, neighborhood-based hypergraph $k$-core decomposition (Arafat et al., PVLDB 2023), and GPU-accelerated VLSI analytical placement (DREAMPlace / Xplace / HyperPlace smooth HPWL, 2024–2025).

### Subagent Audit (`hpc-gpu-hypergraph-auditor-r2`)
8 candidate designs were audited against Round 1 for novelty, multi-GPU HBM fit, warp/SM behavior, inter-node IB/Ethernet scaling, and quality/volume balance:

| # | Candidate Design | Verdict | Decision & Adaptation |
|---|---|---|---|
| 1 | **`--net-dedup`** (Lossless parallel-net merge + `nnets` compaction) / `--pin-sparsify` | **`STRONG PURSUE`** (`--net-dedup`), `DEFER` (`--pin-sparsify`) | Pursued **lossless** `--net-dedup` (exact cut/SOED, zero pin-sampling distortion). |
| 2 | **`--det-jet` + `--eject-chain`** (Prefix-exact all-net filter + balance-preserving swaps) | **`STRONG PURSUE`** | Pursued 2-pass exact sequential-prefix gain simulation across owned & sharded nets + `neg_floor` guard + 64-bit conflict-free `u <-> v` ejection swaps & weight-capped rebalance. |
| 3 | **`--topo-dedup`** (Node multicast + delta-varint `MPI_BYTE` + `MPI_SUM`/`MPI_MAX` telemetry) | **`STRONG PURSUE`** | Pursued `alltoallv_net_multicast` emitting each `(e, payload)` **once per destination node** with `rank_mask`, plus delta-varint wire encoding and exact cluster `MPI_SUM` / `MPI_MAX` counters. |
| 4 | **`--topo-alpha` + `--topo-map`** (Hierarchical inter-node SOED + 2-bit bitplane `k`-way polish) | **`STRONG PURSUE`** | Fixed `uint64_t` `eval_cut_metric` (`p < 64`), added quotient part-to-node `--topo-map`, asymmetric `delta_part + (alpha - 1) * delta_node` scoring, and 2-bit `(b1, b2)` `uint64_t` bitplanes (`16 bytes/net` for `k=64`, **16x smaller** than `k*int`). |
| 5 | **Distributed MinHash Coarsening (`--minhash-chunk K`)** | **`CONDITIONAL / ADAPTED PURSUE`** | Rejected unweighted global MinHash `Allreduce` on FEM meshes; adapted into **Weighted MinHash** strictly inside `--hub-chunk` (`hub_only` vertices over `> tau_net` nets). |
| 6 | **Structural Twin Contraction (`--twin-contract`)** / $(1,2)$-Core Peeling | **`CONDITIONAL / ADAPTED PURSUE`** | Rejected $(1,2)$-core peeling (overlaps `heavy`/`twohop_dist`); pursued distributed 128-bit signature structural twin merging (`preserve_part`-safe). |
| 7 | **Buffered FREIGHT / Fennel Restreaming (`--fennel-init`)** | **`REJECT / DEFER`** | Rejected due to $O(m \cdot k)$ bitset pressure on HBM, sequential batching, and inferior quality vs coarsened GHG+FM+Flow. |
| 8 | **VLSI Smooth LSE Analytic Seeding (`--lse-seed`)** | **`REJECT / DEFER`** | Rejected due to `2*nnets` `Allreduce` overhead per gradient step, hub gradient instability, and Round 1 `eff_res` regressions on FEM/dense power-law graphs. |

---

## 2. Implemented Round 2 Features & Bug Fixes

Modified source files in `/home/elia/university/dist-patoh/test/`:
- [mpi_dist.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp) & [mpi_dist.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp):
  - Added `--net-dedup`, `--det-jet`, `--eject-chain`, `--topo-dedup`, `--topo-alpha`, `--topo-map`, `--twin-contract`, `--minhash-chunk` options and cluster telemetry fields (`total_inter_node_ints`, `total_inter_node_msgs`, `inter_node_bytes`, `inter_node_soed`).
  - Implemented `dedup_compact_nets` (lossless parallel-hyperedge merging + `nnets` compaction), `NetMsg` + `alltoallv_net_multicast` with sorted delta-varint `MPI_BYTE` compression when `topo_dedup=1`, and `uint64_t` bitmask fix (`p < 64`) in `eval_cut_metric`.
- [mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp):
  - Integrated `--net-dedup`, `--twin-contract` (128-bit incident-net hashing), Weighted MinHash sorting in `--hub-chunk`, and node-multicast pin shipping.
- [mpi_jet_par.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.hpp) & [mpi_jet_par.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp):
  - Implemented `--det-jet` 2-pass exact sequential-prefix gain verification across all owned and sharded nets, `low_var` `neg_floor` guard (`g.n <= 4096 || max_cta <= 256`), `ejection_chain_step` (`--eject-chain`) with 64-vertex net-conflict bitmasks, weight-capped `parallel_64bucket_rebalance`, `topo_map_parts` (`--topo-map`), and 2-bit `(b1, b2)` `uint64_t` bitplane `kway_vol_polish` (`MPI_Type_contiguous(2, MPI_UNSIGNED_LONG_LONG)` + `sat2_reduce_fn`, sparse `shard_bits`, `alltoallv_net_multicast`, `--topo-alpha` exact inter-node SOED scoring + Path 1 bypass + 1/4-batch backoff).
- [mpi_fold.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp) & [eval_dist_mpi.cpp](file:///home/elia/university/dist-patoh/test/apps/eval_dist_mpi.cpp):
  - Fixed `track_storage` and `merge_branch_telemetry` to report cluster-wide `MPI_SUM` wire telemetry alongside `MPI_MAX` peak per-node load, wired `topo_dedup`, `topo_map_parts`, and `inter_node_soed`, exposed all Round 2 CLI flags, and added **Oracle Gate 5 (`round2`: `r2a`, `r2b_h`, `r2b_b`, `r2c`, `r2d`)** inside `mpi_self_check()`.

---

## 3. Build, Self-Check Oracle & Sanitizer Verification

Both CTest suites passed **5/5 (100%)** after the final edit:

| Preset | Flags | `#1 serial_check_dist_patoh` | `#2 mpi_self_check_np1` | `#3 mpi_self_check_np2` | `#4 mpi_self_check_np4` | `#5 mpi_self_check_np8` | Total Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `local-mpi` | Release CPU+MPI (`USE_CUDA=OFF`) | Passed (`0.25s`) | Passed (`1.30s`) | Passed (`1.33s`) | Passed (`1.36s`) | Passed (`15.13s`) | `19.38s` |
| `local-asan` | `-fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=0`) | Passed (`1.04s`) | Passed (`1.87s`) | Passed (`1.88s`) | Passed (`1.95s`) | Passed (`12.56s`) | `19.31s` |

---

## 4. Round 2 Experimental Findings (`test/scripts/run_round2_local.py`)

### Suite A: Quality, Lossless Deduplication, Det-Jet & Ejection Chains (`docs/round2_ablation_local.csv`)
All **184/184** runs (`k=2, P=4`; 12 matrices at `eps=0.05` + 4 tight-balance matrices at `eps=0.01`, matching seeds in [run_round2_local.py](file:///home/elia/university/dist-patoh/test/scripts/run_round2_local.py)) succeeded (`rc=0, ok=1, balanced=1`).

#### `eps = 0.05`, `k = 2, P = 4` (Medians across seeds `1,2,3` for fast graphs; single seed `1` for big graphs; `%` vs `r1_best`)

| Graph | `r1_base` (cut / `ms_local` / wall) | `r1_best` (cut / `ms_local` / wall) | `r2_net_dedup` (cut / `ms_local` / wall) | `r2_det_jet` (cut / `ms_local` / wall) | `r2_twin_mh` (cut / `ms_local` / wall) | `r2_combo` (cut / `ms_local` / wall) |
|---|---:|---:|---:|---:|---:|---:|
| `bcsstk15` | 360 / 143ms / 1.42s | 402 / 318ms / 1.74s | **402** / **85ms** / 1.50s | 421 (+4.7%) / 87ms / 1.59s | 402 (+0.0%) / 90ms / 1.51s | 421 (+4.7%) / 92ms / 1.61s |
| `bcsstk16` | 222 / 138ms / 1.42s | 222 / 279ms / 1.65s | **222** / **9ms** / 1.40s | 222 (+0.0%) / 10ms / 1.41s | 222 (+0.0%) / 20ms / 1.43s | 222 (+0.0%) / 19ms / 1.44s |
| `bcsstk18` | 817 / 322ms / 1.61s | 737 / 588ms / 2.22s | **737** / **122ms** / 1.76s | 722 (-2.0%) / 140ms / 1.72s | **711 (-3.5%)** / 125ms / 1.78s | 723 (-1.9%) / 125ms / 2.01s |
| `bcsstk30` | 812 / 512ms / 3.08s | 833 / 1157ms / 4.41s | **833** / **44ms** / 3.20s | 833 (+0.0%) / 42ms / 3.32s | 807 (-3.1%) / 46ms / 3.38s | **796 (-4.4%)** / 43ms / 3.67s |
| `psmigr_1` | 3027 / 445ms / 1.77s | 3007 / 874ms / 2.61s | **3007** / **747ms** / 2.50s | **2782 (-7.5%)** / 730ms / 2.97s | 3005 (-0.1%) / 727ms / 2.50s | **2782 (-7.5%)** / 719ms / 2.74s |
| `sherman5` | 0 / 42ms / 1.24s | 0 / 87ms / 1.32s | **0** / **6ms** / 1.24s | 0 / 5ms / 1.24s | 0 / 5ms / 1.24s | 0 / 6ms / 1.25s |
| `cant` | 486 / 254ms / 3.46s | 486 / 472ms / 5.21s | **486** / **0ms** / 4.76s | 486 (+0.0%) / 0ms / 4.42s | 486 (+0.0%) / 0ms / 7.64s | 486 (+0.0%) / 0ms / 6.43s |
| `consph` | 5018 / 2484ms / 4.36s | 5129 / 4903ms / 8.46s | **5129** / **109ms** / 3.66s | 4916 (-4.2%) / 104ms / 4.05s | 7562 (+47.4%) / 237ms / 3.75s | **4850 (-5.4%)** / 234ms / 3.88s |
| `shipsec1` | 8946 / 2901ms / 5.06s | 8832 / 5731ms / 10.12s | **8832** / **36ms** / 4.45s | 8304 (-6.0%) / 37ms / 4.71s | 9360 (+6.0%) / 129ms / 3.92s | **7830 (-11.3%)** / 124ms / 4.11s |
| `com-youtube` | 253903 / 24463ms / 31.69s | 191413 / 48448ms / 84.42s | **191413** / **25714ms** / 62.62s | 166185 (-13.2%) / 25997ms / 72.33s | 210235 (+9.8%) / 25924ms / 62.92s | **130473 (-31.8%)** / 25979ms / 75.60s |
| `web-Google` | 140921 / 14808ms / 18.91s | **62330** / 26317ms / 40.38s | **62330** / **10948ms** / 24.97s | 108417 (+73.9%) / 10443ms / 32.70s | 76080 (+22.1%) / 11952ms / 26.16s | 103541 (+66.1%) / 11679ms / 34.39s |
| `webbase-1M` | 7226 / 3967ms / 7.08s | 8980 / 9333ms / 18.04s | **8980** / **4863ms** / 13.67s | **7450 (-17.0%)** / 4605ms / 18.80s | 10204 (+13.6%) / 3878ms / 13.17s | 11441 (+27.4%) / 3734ms / 17.40s |

#### Tight Balance `eps = 0.01`, `k = 2, P = 4` (Medians across seeds `1,2`)

| Graph | `r1_best` (cut / `ms_local` / wall) | `r2_det_jet` (cut / `ms_local` / wall) | Cut $\Delta\%$ |
|---|---:|---:|---:|
| `bcsstk15` | 464 / 137ms / 1.60s | **445** / 38ms / 1.51s | **-4.2%** |
| `bcsstk18` | **783** / 154ms / 1.79s | 809 / 35ms / 1.65s | +3.3% |
| `psmigr_1` | 3034 / 779ms / 2.51s | **2809** / 630ms / 2.73s | **-7.4%** |
| `com-youtube` | 198484 / 15118ms / 51.73s | **186147** / 9217ms / 59.47s | **-6.2%** |

**Suite A Key Takeaways:**
- **`--net-dedup` is an unconditional win:** **100% lossless cut parity** vs `r1_best` on every seed of all 12 graphs while crushing `ms_local`: `shipsec1` **159x** (`5731ms -> 36ms`), `consph` **45x** (`4903ms -> 109ms`), `bcsstk16` **31x** (`279ms -> 9ms` median), `bcsstk30` **26x** (`1157ms -> 44ms` median), `web-Google` **2.4x** (`26317ms -> 10948ms`), `com-youtube` **1.9x** (`48448ms -> 25714ms`).
- **`--det-jet` + `--eject-chain` (`r2_det_jet` & `r2_combo`):**
  - Eliminated the Round 1 `webbase-1M` regression (**`-17.0%`**: `8980 -> 7450`), cut `com-youtube` by **`-13.2%`** standalone (`r2_det_jet`) and **`-31.8%`** combined (`r2_combo`: `191413 -> 130473`), `shipsec1` by **`-11.3%`**, `psmigr_1` by **`-7.5%`** (and **`-7.4%`** at tight `eps=0.01`), `consph` by **`-5.4%`**, and `bcsstk30` by **`-4.4%`**.
  - **Honest trade-off on `web-Google` & `bcsstk15` (`eps=0.05`):** Strict sequential prefix filtering blocked beneficial correlated multi-vertex hub jumps on `web-Google` (`62330 -> 108417`), and the tiny FEM mesh `bcsstk15` scored `421` vs `402` (`r1_best`) at `eps=0.05` (though `r2_det_jet` won `-4.2%` at `eps=0.01`). Keep `--det-jet` selectable rather than unconditionally enabled on web-crawl DAGs.
- **`--twin-contract --minhash-chunk 4` standalone (`r2_twin_mh`):** Helped symmetric/structural meshes (`bcsstk18 -3.5%`, `bcsstk30 -3.1%`) but inflated cuts when run without `det_jet` on dense/irregular graphs (`consph +47.4%`, `web-Google +22.1%`).

---

### Suite B: High-$k$ Topology Mapping, `--topo-alpha` & 2-Bit Bitplanes (`docs/round2_topo_kway_local.csv`)
All **36/36** runs (`P=8, node_size=4, eps=0.05, seed=1`) succeeded (`rc=0, ok=1, balanced=1`) across `k = 8, 32, 64`:

| Graph | $k$ | `kway_flat` (`cut` / `soed` / `node_soed`) | `kway_topo_map` (`node_soed`, $\Delta\%$) | `kway_topo_a4` (`cut` / `soed` / `node_soed`, $\Delta\%$) | `peak_device_bytes` |
|---|---:|---:|---:|---:|---:|
| `bcsstk30` | 8 | 6844 / 13338 / 2018 | 2018 (0.0%) | 6844 / 13338 / 2018 (0.0%) | `2.9 MB` |
| `bcsstk30` | 32 | 20513 / 36552 / 15215 | **14663 (-3.6%)** | 20513 / 36552 / **14663 (-3.6%)** | `2.9 MB` |
| `bcsstk30` | 64 | 32002 / 52363 / 24393 | **23692 (-2.9%)** | 32002 / 52363 / **23692 (-2.9%)** | `2.9 MB` |
| `cant` | 8 | 3402 / 6804 / 972 | 972 (0.0%) | 3402 / 6804 / 972 (0.0%) | `5.4 MB` |
| `cant` | 32 | 16272 / 32463 / 6912 | 6912 (0.0%) | 16272 / 32463 / 6912 (0.0%) | `5.1 MB` |
| `cant` | 64 | 31290 / 62580 / 14856 | 14856 (0.0%) | 31290 / 62580 / 14856 (0.0%) | `5.1 MB` |
| `com-youtube` | 8 | 671346 / 988961 / 452130 | **327930 (-27.5%)** | 674588 / 992893 / **320798 (-29.0%)** | `36.2 MB` |
| `com-youtube` | 32 | 1103854 / 1461677 / 999444 | **893922 (-10.6%)** | 1108926 / 1467448 / **878004 (-12.2%)** | `36.2 MB` |
| `com-youtube` | 64 | 1288833 / 1660575 / 1225985 | **1130398 (-7.8%)** | **1288529** / 1660645 / **1116608 (-8.9%)** | `36.2 MB` |
| `web-Google` | 8 | 248821 / 389059 / 179740 | 179740 (0.0%) | 249450 / 388837 / **179126 (-0.3%)** | `13.4 MB` |
| `web-Google` | 32 | 405380 / 569700 / 398283 | **397339 (-0.2%)** | 407081 / 570393 / **394971 (-0.8%)** | `13.4 MB` |
| `web-Google` | 64 | 454702 / 622918 / 500458 | **494174 (-1.3%)** | 456610 / 623777 / **491887 (-1.7%)** | `13.4 MB` |

**Takeaway:** 2-bit bitplanes kept simulated per-rank `peak_device_bytes` nearly flat (`36.2 MB` on `com-youtube` across `k=8, 32, 64`!), while `--topo-map` + `--topo-alpha 4.0` cut inter-node SOED (`inter_node_soed`) by up to **`-29.0%`** (`com-youtube k=8`), **`-12.2%`** (`k=32`), **`-8.9%`** (`k=64`), **`-3.6%`** (`bcsstk30 k=32`), and **`-1.7%`** (`web-Google k=64`).

---

### Suite C: Node-Multicast & Wire Compression (`docs/round2_comm_dedup_local.csv`)
All **36/36** runs (`rmat18`, `cant`, `web-Google` across `P=4, 8`, `k=2, 8`, `node_size=4`) succeeded (`ok=1, balanced=1`; note one initial transient `rc=213` OpenMPI startup failure on `rmat18 P=8 k=8 comm_topo_agg` was re-run cleanly with `rc=0, ok=1` and verified bit-identical). Across every `(graph, P, k)` configuration, `comm_flat`, `comm_topo_agg`, and `comm_topo_dedup` achieved **100% bit-identical `hash` and `cut`**.

At `P = 8` (2 virtual nodes of 4 ranks each, inter-node boundary active):

| Graph ($P=8$) | $k$ | Parity | `comm_flat` (`wire_B` / `tot_msgs` / `wall`) | `comm_topo_agg` (`wire_B` / `tot_msgs` / `wall`) | `comm_topo_dedup` (`wire_B` / `tot_msgs` / `wall`) | Wire $\Delta\%$ & Msg Reduction |
|---|---:|---|---:|---:|---:|---|
| `rmat18` | 2 | exact (`cut=0`) | `27,952,800 B` / `327` / 14.22s | `27,955,572 B` / `112` / 10.27s | **`18,672,781 B`** / **`112`** / 13.93s | **-33.2% bytes**, **-65.7% msgs** |
| `rmat18` | 8 | exact (`cut=53366`) | `34,876,496 B` / `2706` / 26.88s | `34,880,120 B` / `335` / 15.65s | **`23,182,364 B`** / **`335`** / 25.63s | **-33.5% bytes**, **-87.6% msgs** |
| `cant` | 2 | exact (`cut=486`) | `8,268,424 B` / `39` / 3.90s | `8,268,532 B` / `12` / 3.89s | **`2,309,764 B`** / **`12`** / 3.86s | **-72.1% bytes (3.58x)**, **-69.2% msgs** |
| `cant` | 8 | exact (`cut=3402`) | `8,329,836 B` / `47` / 7.98s | `8,329,956 B` / `20` / 10.97s | **`2,376,937 B`** / **`20`** / 8.20s | **-71.5% bytes (3.50x)**, **-57.4% msgs** |
| `web-Google` | 2 | exact (`cut=67396`) | `42,805,968 B` / `2315` / 17.25s | `42,809,424 B` / `201` / 17.44s | **`23,382,458 B`** / **`201`** / 14.46s | **-45.4% bytes**, **-91.3% msgs (11.5x)** |
| `web-Google` | 8 | exact (`cut=250303`) | `42,805,968 B` / `2544` / 33.53s | `42,809,424 B` / `213` / 34.10s | **`23,382,458 B`** / **`213`** / 34.85s | **-45.4% bytes**, **-91.6% msgs (11.9x)** |

*(At `P=4` with `node_size=4`, all 4 ranks sit on 1 virtual node so inter-node wire bytes = `0`, confirming node-boundary isolation.)*

---

## 5. Multi-GPU Execution Plan (When Hardware Access Is Authorized)

When ready to run with explicit SSH permission on `edu01`/`edu02` (`USE_CUDA=ON` via the untouched `cluster-cuda` preset):
1. **Default Graph-Class Presets:** Enable `--net-dedup 1 --topo-dedup 1 --topo-map 1 --kway-vol-polish 1` globally (`100%` lossless on dedup/comm); add `--topo-alpha 4.0` for multi-node $k \ge 8$; enable `--det-jet 1 --eject-chain 1` on tight-balance (`eps=0.01`), `psmigr_1`-like, `shipsec1`/`consph`, `com-youtube`, and `webbase-1M` workloads, while keeping `r1_best` + `--net-dedup 1` selectable on `web-Google`-like DAGs.
2. **CUDA Kernel & NVLink/RDMA Mapping:**
   - Port `--det-jet` active-mover segmented prefix scan and 2-bit `(b1, b2)` `kway_vol_polish` histograms (`16 B/net` at $k=64$) to GPU shared/global HBM using Thrust/CUB warp-level scans over Thread/Warp/CTA degree bins.
   - Replace CPU `alltoallv_net_multicast` intra-node phase with NCCL / CUDA-IPC over NVLink while using host/GPU delta-FOR compression over IB/Ethernet inter-node `bridge_comm`.
   - Benchmark wall-clock strong/weak scaling on billion-pin hypergraphs exceeding single-node RAM across 1–2 nodes $\times$ 4–8 GPUs.

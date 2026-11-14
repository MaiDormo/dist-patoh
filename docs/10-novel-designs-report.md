# Novel Distributed Hypergraph Partitioning Designs — Local Verification & Benchmark Report

**Date:** 2026-11-14  
**Scope:** Local CUDA-less workstation implementation, correctness/ASan verification, and CPU+MPI algorithmic validation on `/home/elia/university/dist-patoh` (with `edu01`/`edu02` intentionally left untouched).  
**Important Hardware Note:** All timings below are CPU MPI wall-clock times (`--oversubscribe` under OpenMPI with `OMP_NUM_THREADS=1`) and hardware-invariant structural/memory/communication metrics (`cut`, `comm_vol` SOED, `balanced`, `imb`, `VmHWM`, `peak_device_bytes`, `offload_bytes`, intra/inter-node traffic, bipartite degree-bin counts, `hash` bit-parity). GPU kernel wall-clock speedups cannot be measured without a CUDA device and are not extrapolated.

---

## 1. Build, Self-Check & Sanitizer Verification

CMake presets in `/home/elia/university/dist-patoh/test/CMakePresets.json` separate local CPU+MPI development (`local-mpi`, `local-asan`) from the untouched cluster CUDA build (`cluster-cuda`), guarding `find_package(CUDAToolkit)` behind `if(USE_CUDA)` in `/home/elia/university/dist-patoh/test/CMakeLists.txt`.

After the final code edits, both CTest suites passed **5/5 (100%)**:

| Preset | Flags | Test #1 `serial_check_dist_patoh` | Test #2 `mpi_self_check_np1` | Test #3 `mpi_self_check_np2` | Test #4 `mpi_self_check_np4` | Test #5 `mpi_self_check_np8` |
|---|---|---|---|---|---|---|
| `local-mpi` | Release CPU+MPI (`USE_CUDA=OFF`) | Passed (0.26s) | Passed (1.19s) | Passed (1.23s) | Passed (1.23s) | Passed (7.37s) |
| `local-asan` | `-fsanitize=address,undefined` (`OMPI_MCA_memory=^patcher;ASAN_OPTIONS=detect_leaks=0`) | Passed (1.07s) | Passed (1.27s) | Passed (1.33s) | Passed (1.35s) | Passed (7.25s) |

`mpi_self_check` exercises: baseline partitioner invariants (`ok=1`, `balanced=1`), `--topo-agg 1` hash/cut bit-parity vs `--topo-agg 0`, `--flow-corridor 1` exact max-flow/min-cut oracle check against brute-force enumeration, `--twohop-dist 1` hub-star collapse (`coarse_n <= 64`), and `--refine jet_par --eff-res 2 --vcycles 2 --overlay 2 --deep-mgp 1 --kway-vol-polish 1 --sim-hbm-mb 1` (`novel`).

---

## 2. Implemented Novel Designs & Telemetry

1. **Zero-Replication `g.comm` Parameterization & Virtual 2-Level Topology (`mpi_dist.hpp` / `mpi_dist.cpp`):**
   - Replaced remaining `MPI_COMM_WORLD` calls across distributed structures/coarsening/refinement with `g.comm` and added `TopoComms` (`init_topo_comms`), `alltoallv_ints`, `extract_subhypergraph_comm`, and `distributed_comm_volume` (exact SOED connectivity metric).
   - `--topo-agg 1 --node-size 4` implements a 2-level intra-node gather / single-leader inter-node exchange / intra-node scatter protocol while tracking exact virtual intra-node vs inter-node message and integer counts.
2. **2-Hop Degree-1 Pairing & `HyperG` Affinity-Sorted Hub Chunking (`mpi_coarsen.cpp`):**
   - `--twohop-dist 1` pairs degree-1 leaf vertices sharing heavy hub nets locally without requiring explicit all-to-all neighbor edges.
   - `--hub-chunk 1` restricts chunking strictly to `hub_only` vertices sorted by secondary net affinity so high-degree hubs coarsen smoothly without corrupting small-net vertices.
   - Added `opt.preserve_part` (`same_part` guard across matching, clustering, fallback, and spoke contraction) to enable cut-preserving iterated V-cycles.
3. **Effective-Resistance Algebraic Coarsening Stretch (`mpi_spectral.hpp` / `mpi_spectral.cpp`):**
   - `--eff-res K` runs `K` distributed Chebyshev/Jacobi smoothing vectors (`compute_eff_res_multipliers`) and computes `eff_net_add` log-stretch multipliers for coarsening affinity weights.
4. **Bulk-Synchronous Parallel Jet + 64-Bucket Rebalancer + Afterburner (`mpi_jet_par.hpp` / `mpi_jet_par.cpp`):**
   - `--refine jet_par` executes lock-free multi-round parallel gain moves (`run_jet_wave` with sparse `Allgatherv` vertex suppression instead of dense $O(n)$ reduction), afterburner gain-to-0 passes, and `parallel_64bucket_rebalance` via distributed 64-bucket prefix counts, plus local boundary `serial_polish` when `band_bytes <= localize_mb` (`mpi_fold.cpp`).
5. **Hub-Capped Sync Push-Relabel & WHFC Corridor Flow (`mpi_whfc_flow.hpp` / `mpi_whfc_flow.cpp`):**
   - `--flow-corridor 1` builds bounded boundary corridors (`<= 16384` vertices), collapses 1-corridor-pin terminal nets directly into `S`/`T` capacities, caps multi-pin corridor nets at 4096 pins, and runs synchronous active-queue push-relabel (`sync_push_relabel_maxflow`) with Phase-I reverse-BFS `t_side` extraction and bounded most-balanced piercing (`pierce < 10`).
6. **Cut-Preserving V-Cycles, Cut-Overlay Ensembling, Deep-MGP & Direct $k$-Way Polish (`mpi_fold.cpp`, `mpi_jet_par.cpp`):**
   - `--vcycles M`: iterated multilevel V-cycles with `preserve_part = true`.
   - `--overlay T`: $K$-SpecPart style consensus partitioning across `T` independent coarsening seeds followed by consensus contraction + refinement.
   - `--deep-mgp 1`: splits `g.comm` concurrently across left/right recursive bisection subtrees (`MPI_Comm_split`) via `extract_subhypergraph_comm`.
   - `--kway-vol-polish 1`: post-RB direct $k$-way zero-replication move polish optimizing `SOED` connectivity volume using hoisted O(1) `small_hist` arrays for small nets.
7. **Host-RAM Stack Offload Simulator & GPU Kernel Dispatch Telemetry (`mpi_dist.cpp`, `mpi_fold.cpp`, `eval_dist_mpi.cpp`):**
   - `--sim-hbm-mb M`: offloads inactive coarsening stack levels to compressed host buffers when active simulated HBM footprint exceeds `M` MiB, reporting `peak_device_bytes` and `offload_bytes`.
   - `bipartite_bin_stats`: classifies vertex degrees / net sizes into Thread (`<= 4`), Warp (`5..32`), and CTA (`> 32`) bins (`bins_thread`, `bins_warp`, `bins_cta`, `max_cta_pins`).

---

## 3. Experimental Findings

### Suite 1: Hub-Stall & Hub-Chunk Ablation (`docs/novel_hub_local.csv`)

Synthetic hub graphs (`hub20k` at $P=4$, `hub200k` at $P=8$) with `--hub-cap 64 --fanout 1 --seed 42`:

| Graph ($P$) | Variant | `rc` / `ok` | Wall (s) | Cut | `coarse_n` | `alltoall_rounds` |
|---|---|---|---:|---:|---:|---:|
| `hub20k` ($P=4$) | `base_owner` | `0 / 1` | 1.20 | 1 | 50 | 6 |
| `hub20k` ($P=4$) | `base_twostage` | `0 / 1` | 1.25 | 1 | 309 | 21 |
| `hub20k` ($P=4$) | `twohop_owner` | `0 / 1` | 1.24 | 1 | 51 | 8 |
| `hub20k` ($P=4$) | `twohop_jet_par` | `0 / 1` | 1.25 | 1 | 51 | 76 |
| `hub20k` ($P=4$) | `nofb_owner` (`--fallback 0`) | `0 / 1` | **35.58** | 1 | **19601** (stalled) | **201** |
| `hub20k` ($P=4$) | `nofb_twohop_owner` (`--fallback 0`) | `0 / 1` | **1.23** | 1 | **194** | **29** |
| `hub200k` ($P=8$) | `base_owner` | `0 / 1` | 1.54 | 1 | 50 | 6 |
| `hub200k` ($P=8$) | `base_twostage` | `0 / 1` | 1.90 | 1 | 194 | 33 |
| `hub200k` ($P=8$) | `twohop_owner` | `0 / 1` | 1.53 | 1 | 50 | 8 |
| `hub200k` ($P=8$) | `twohop_jet_par` | `0 / 1` | 3.11 | 1 | 50 | 74 |
| `hub200k` ($P=8$) | `nofb_owner` (`--fallback 0`) | `124 / 0` | **45.05 (timeout)** | — | — | — |
| `hub200k` ($P=8$) | `nofb_twohop_owner` (`--fallback 0`) | `0 / 1` | **3.46** | 1 | **242** | **50** |

**Takeaway:** Without fallback (`--fallback 0`), `owner` coarsening stalls completely on star hubs (`coarse_n=19601` after 201 rounds on `hub20k`, timing out at 45s on `hub200k`). Adding `--twohop-dist 1 --hub-chunk 1` collapses hubs cleanly (`coarse_n=194` in 1.23s on `hub20k`; `coarse_n=242` in 3.46s on `hub200k`).

---

### Suite 2: Novel Algorithmic Ablation Matrix (`docs/novel_ablation_local.csv`)

205/205 benchmark runs completed cleanly (`ok=1`, `balanced=1`, zero timeouts). Values below report medians across seeds (`[42,43,44]` for small/mid `k=2`; `[42]` for large `k=2`; `[42,43]` for `bcsstk16`/`bcsstk30`/`com-youtube` at `k=8`, `[42]` for `cant`/`web-Google` at `k=8`).

#### $k = 2, P = 4$ (Cut & $\Delta\%$ vs `base_twostage`)

| Graph | `base_twostage` | `eff_res` | `jet_par` | `flow_corr` | `vcycles2` | `overlay3` | `combo_k2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bcsstk15` | 380 | 380 (+0.0%) | 440 (+15.8%) | 380 (+0.0%) | 380 (+0.0%) | 380 (+0.0%) | 380 (+0.0%) |
| `bcsstk16` | 222 | 222 (+0.0%) | 222 (+0.0%) | 222 (+0.0%) | 222 (+0.0%) | 222 (+0.0%) | 222 (+0.0%) |
| `bcsstk18` | 592 | 621 (+4.9%) | **561 (-5.2%)** | 592 (+0.0%) | 569 (-3.9%) | 590 (-0.3%) | 569 (-3.9%) |
| `bcsstk30` | 561 | 732 (+30.5%) | 561 (+0.0%) | 586 (+4.5%) | **536 (-4.5%)** | 561 (+0.0%) | 757 (+34.9%) |
| `cant` | 486 | 486 (+0.0%) | 486 (+0.0%) | 486 (+0.0%) | 486 (+0.0%) | — | 486 (+0.0%) |
| `psmigr_1` | 2950 | 2951 (+0.0%) | 2933 (-0.6%) | 2950 (+0.0%) | 2943 (-0.2%) | 2950 (+0.0%) | **2920 (-1.0%)** |
| `consph` | 10206 | 11997 (+17.5%) | 9754 (-4.4%) | 10206 (+0.0%) | 9558 (-6.3%) | — | **4704 (-53.9%)** |
| `com-youtube` | 166794 | 178010 (+6.7%) | **130605 (-21.7%)** | 166794 (+0.0%) | 166794 (+0.0%) | 166794 (+0.0%) | **94196 (-43.5%)** |
| `web-Google` | 41543 | 45201 (+8.8%) | **32606 (-21.5%)** | 41543 (+0.0%) | 39237 (-5.6%) | 41438 (-0.3%) | **24006 (-42.2%)** |
| `webbase-1M` | 3051 | **2711 (-11.1%)** | 3330 (+9.1%) | 3051 (+0.0%) | 2831 (-7.2%) | — | **2558 (-16.2%)** |

**Targeted Attribution Check (`seed=42, k=2, P=4`):**
- On `consph` (`base=10206`), `--twohop-dist 1 --hub-chunk 1` alone gives `cut=5254` (-48.5%), `--refine jet_par --vcycles 2` alone gives `9754`, and combining `--twohop-dist 1 --hub-chunk 1 --refine jet_par --vcycles 2` reaches **`4704`** (-53.9%).
- On `com-youtube` (`base=166794`) and `web-Google` (`base=41543`), `--twohop-dist 1 --hub-chunk 1` alone gives `171364` and `34937`, whereas combining `--twohop-dist 1 --hub-chunk 1 --refine jet_par --vcycles 2` (**without** `--eff-res 4`) reaches **`90200`** (-45.9%) and **`23025`** (-44.6%), outperforming `combo_k2` (`94196` and `24006`) because `--eff-res 4` hurts regular/web coarsening outside sparse web graphs like `webbase-1M`.

#### $k = 8, P = 8$ (Cut, SOED Volume & Wall Time)

| Graph | `base_twostage` (cut / SOED / wall) | `deep_mgp` (cut / SOED / wall) | `kway_polish` (cut / SOED / wall) | `jet_par_k8` (cut / SOED / wall) | `combo_k8` (cut / SOED / wall) |
|---|---|---|---|---|---|
| `bcsstk16` | 1656 / 3312 / 2.31s | 1656 / 3312 / **1.90s** | 1656 / 3312 / 2.33s | 1665 / 3330 / 2.56s | 1672 / 3345 / 2.34s |
| `bcsstk30` | 4768 / 9484 / 5.83s | 4623 (-3.0%) / 9198 / **4.43s** | 4749 (-0.4%) / 9447 / 5.79s | **4584 (-3.9%)** / 9112 / 7.39s | 4751 (-0.3%) / 9415 / 4.62s |
| `cant` | 3546 / 7092 / 13.88s | 3546 / 7092 / **8.69s** | 3546 / 7092 / 14.28s | **3402 (-4.1%)** / **6804 (-4.1%)** / 13.46s | **3402 (-4.1%)** / **6804 (-4.1%)** / **7.31s** |
| `com-youtube` | 572814 / 846246 / 52.86s | 572040 (-0.1%) / 845632 / **42.98s** | 567060 (-1.0%) / 839320 / 55.30s | **446574 (-22.0%)** / **679850 (-19.7%)** / 218.12s | 467436 (-18.4%) / 705912 / 175.72s |
| `web-Google` | 104166 / 173324 / 18.37s | 102770 (-1.3%) / 171318 / **10.92s** | 100663 (-3.4%) / 168140 / 19.36s | 90758 (-12.9%) / 152530 / 51.39s | **87474 (-16.0%)** / **146244 (-15.6%)** / 38.01s |

**Key Takeaways from Ablation:**
- **`jet_par` + `twohop-dist` + `vcycles2`:** Massive breakthrough on irregular power-law social/web/asymmetric graphs (`-43.5%` to `-53.9%` in `combo_k2`, and `-16%` to `-22%` at `k=8`). With local `serial_polish` enabled for bounded FEM bands, `jet_par` also retains exact FEM parity on `bcsstk16`, `bcsstk30`, and `cant`.
- **`deep_mgp`:** Consistently reduces runtime (`-19%` to `-41%` CPU wall time even under oversubscribed `P=8`) while improving or preserving cut (`-3.0%` on `bcsstk30`, `-1.3%` on `web-Google`).
- **`kway_polish`:** Consistently trims cut/SOED across irregular $k=8$ partitions (`-1.0%` on `com-youtube`, `-3.4%` on `web-Google`, `-0.4%` on `bcsstk30`) at small runtime cost (+0.02s to +2.4s).
- **Where designs did NOT win uniformly:**
  - `eff_res` helped sparse `webbase-1M` (`-11.1%`) but hurt mesh/FEM `bcsstk30` (`+30.5%`) and dense/power-law `consph`/`web-Google`/`com-youtube`; therefore it should remain off by default on FEM meshes.
  - `flow_corr` was neutral (`0.0%`) on most `k=2` tests (and `+4.5%` on `bcsstk30`) because boundary bands at small $P$ were already converged by `serial_polish` + serial coarsest-level flow, while 1-pin terminal net collapsing eliminated the earlier >120s timeout on `com-youtube`/`web-Google`.
  - `overlay3` gave modest refinements (`-0.3%` on `bcsstk18` and `web-Google`) at ~2-3x runtime cost.

---

### Suite 3: Topology Aggregation, Memory Scaling & HBM Offload (`docs/novel_scaling_local.csv`)

Measured on `rmat18`, `cant`, and `web-Google` (`k=2, seed=42`) across `P = 1, 2, 4, 8` (`--node-size 4`):

1. **Deterministic Bit-Parity (`hash` & `cut`):** For all 12 `(graph, P)` configurations, `flat`, `topo_agg`, and `hbm16_offload` produced **100% bit-identical partition `hash` and `cut`**.
2. **Strong Memory Scaling ($P=1 \to 8$):**
   - `cant`: `peak_device_bytes` drops **7.6x**: `48.01 MB` ($P=1$) $\to$ `24.10 MB` ($P=2$) $\to$ `12.35 MB` ($P=4$) $\to$ `6.28 MB` ($P=8$).
   - `web-Google`: `peak_device_bytes` drops **4.5x**: `77.79 MB` ($P=1$) $\to$ `51.24 MB` ($P=2$) $\to$ `30.62 MB` ($P=4$) $\to$ `17.47 MB` ($P=8$), while process `VmHWM` (`peak_rss_bytes`) drops from `658.8 MB` to `303.9 MB`.
3. **16 MiB HBM Offload Simulator (`hbm16_offload`):** Strictly caps `peak_device_bytes <= 16.78 MB` ($16 \text{ MiB}$) across every run (`cant P=1`: `48.01 -> 16.78 MB` with `68.10 MB` offloaded; `web-Google P=1`: `77.79 -> 16.78 MB` with `128.75 MB` offloaded; `web-Google P=8`: `17.47 -> 16.10 MB` with `3.09 MB` offloaded) with exact `hash`/`cut` preservation.
4. **2-Level Virtual Topology Aggregation (`topo_agg` at $P=8$, `node_size=4`):**
   - Cuts latency-bound **`inter_node_msgs`** sharply on irregular workloads: `rmat18`: `52 -> 22` (**-57.7%**); `web-Google`: `40 -> 13` (**-67.5%**).
   - **Trade-off observed:** `inter_node_ints` increases (`rmat18`: `9.10M -> 9.74M`; `web-Google`: `2.78M -> 7.01M`; `cant`: `0 -> 15.5k`) because the prototype aggregates full rank payloads at node leaders rather than deduplicating overlapping ghost/net entries per node before inter-node exchange.

### Bipartite GPU Dispatch Degree-Bin Distribution (`base_twostage, k=2, P=4, seed=42`)

- **FEM (`cant`, `consph`, `bcsstk30`, `bcsstk16`):** `84.4%`–`98.0%` CTA-bin vertices/nets (`max_cta_pins <= 219`).
- **Web/Social (`com-youtube`, `web-Google`, `webbase-1M`):** `43.0%`–`79.3%` Thread-bin (`<= 4` pins), `15.9%`–`34.7%` Warp-bin (`5..32` pins), and `4.7%`–`22.3%` CTA-bin outliers reaching **`max_cta_pins = 28,754`** (`com-youtube`) and **`20,225`** (`webbase-1M`). This bimodal distribution directly motivates separate Thread/Warp/CTA kernels when porting the novel operators (`jet_par`, `twohop-dist`) to CUDA.

---

## 4. Recommended Next Steps (Deferred for Future GPU Cluster Evaluation)

When moving onto CUDA multi-GPU hardware (`edu01`/`edu02` with explicit permission):
1. **Default Flag Recipe by Graph Class:** Use `--twohop-dist 1 --hub-chunk 1 --refine jet_par --vcycles 2 --deep-mgp 1 --kway-vol-polish 1` (without `--eff-res`) as the default high-quality irregular/power-law recipe, while keeping `twostage + hybrid` or `jet_par + vcycles2` without `--eff-res` for FEM meshes.
2. **Deduplicate Node-Level Ghost Buffers in `--topo-agg`:** Merge duplicate net/vertex IDs inside the intra-node leader gather before inter-node `Alltoallv` to retain the `-58%` to `-68%` message count reduction without inflating `inter_node_ints`.
3. **Port Binned CUDA Kernels for `jet_par` and `sync_push_relabel`:** Implement Thread/Warp/CTA degree-binned CUDA gain/push kernels using the verified zero-replication `g.comm` + NCCL/MPI paths and `sim-hbm-mb` stack staging.

# GPU-Resident V2 Audit, Pruned Features, Implications & Test Plan

This document records the code audit and simplification pass across the GPU-resident V2 implementation (`src/gpu/*` and `apps/prototypes/eval_gpu.cpp`) following the introduction of the replicated coarsest-level hybrid solver (`device_replicate_graph` + multi-rank parallel spectral/GGGP + exact sequential 2-way FM / 2-opt polish).

It serves three purposes:
1. **Pruned Features & Refactored Code Ledger** — every removed flag, overload, parameter, debug hook, and duplicate kernel is documented with its prior location and replacement/invariant.
2. **Architectural & Systems Implications** — memory, communication, determinism, and scaling trade-offs of the current V2 design.
3. **Deferred Test Matrix** — exact checks and benchmarks to run next on `isarco1` (`4× H200 NVL`) when resuming cluster testing.

---

## 1. Removed & Simplified Features Ledger

| Removed Item | Former Location | Reason for Removal | Replacement / Invariant |
|---|---|---|---|
| `--compare-v1` CLI flag, `BenchCfg::compare_v1`, `make_v1_cluster_gpu_opts()`, `#include "mpi/mpi_fold.hpp"` | `apps/prototypes/eval_gpu.cpp` | Legacy V1 side-by-side wrapper carrying ~45 stale V1 `RunOpts` fields (`louvain_comm`, `jet_oracle`, `cuda_mpi`, `dist_fold_mode`, etc.). Decoupling keeps `eval_gpu` focused on V2. | Run V1 comparisons directly via the dedicated `eval_dist_mpi` / `eval_dist_mpi_bench` binaries. |
| `DIST_PATOH_NO_REP` and `DIST_PATOH_COARSEST_PROF` environment variables (`<chrono>`, `<cstdio>`, `<cstdlib>` debug prints) | `src/gpu/device_refine.cu` (`device_init_bisect_replicated`) | Temporary A/B instrumentation left in library code (previously caused a rank-0-only collective deadlock before being fixed). Core library code should not read undocumented env vars or write to `stdout`. | None; `device_init_bisect_replicated` uses `device_can_replicate_coarsest` directly. |
| `device_alltoallv(dc, const DevBuf<int64_t>&, ...)` overload | `src/gpu/device_comm.hpp`, `src/gpu/device_comm.cu` | Zero callers anywhere in the repository; all `alltoallv` transfers pack 32-bit `DevBuf<int>`. | Retained `DevBuf<int>` overload for `alltoallv` and `int`/`int64_t`/`uint32_t` overloads for `allgatherv`. |
| `CoarsenParams::star_absorb` (`bool`) and `if (!star_absorb) break;` branch | `src/gpu/device_coarsen.hpp`, `src/gpu/device_coarsen.cu` (`k_arb_accept_count`, `arbitrate_round_gpu`), `src/gpu/device_vcycle.cu` | Always `true` everywhere in V2; strict pairwise matching (`star_absorb = false`) stalls at ~12–14% shrinkage/level on hub-heavy graphs (see `docs/reports/19-pruned-experiments-graveyard.md`). | Star absorption is an unconditional invariant of GPU coarsening arbitration. |
| `CoarsenParams::fanout`, `VCycleParams::fanout` (`bool`) | `src/gpu/device_coarsen.hpp`, `src/gpu/device_coarsen.cu`, `src/gpu/device_vcycle.hpp`, `src/gpu/device_vcycle.cu` | Always `true` in V2; disabling sharded hubs causes OOM on high-degree nets. | Hub sharding is always enabled during V-cycle coarsening and k-way subgraph extraction. `device_remap_graph(..., bool fanout, ...)` retains the parameter only for CPU parity tests (`test_remap_and_dedup_parity`). |
| `CoarsenParams::dedup`, `CoarsenParams::majority_owner`, `VCycleParams::dedup`, `VCycleParams::majority_owner`, and `--dedup` / `--maj` CLI flags | `src/gpu/device_coarsen.{hpp,cu}`, `src/gpu/device_vcycle.{hpp,cu}`, `apps/prototypes/eval_gpu.cpp` | Always `true` in production runs; skipping net deduplication causes net explosion on social/RMAT graphs (`soc-LiveJournal1`, `rmat23+`). | Coarsening and k-way extraction unconditionally call `device_dedup_compact_nets(dc, ..., /*majority_owner=*/true)`. `device_dedup_compact_nets` keeps `bool majority_owner = true` for `test_remap_and_dedup_parity` (`maj1` & `maj0`). |
| `RefineParams::bins` and `VCycleParams::bins` (`int`, always `2`) | `src/gpu/device_refine.{hpp,cu}`, `src/gpu/device_vcycle.{hpp,cu}` | Never exposed on CLI or changed from `2`; `pfanout` internally elevates ghost bins to `8` during explore waves regardless of the struct field. | Replaced by internal `kDefaultGhostBins = 2` in `src/gpu/device_refine.cu`; `device_refresh_ghosts(dc, g, int bins = 2)` keeps `bins` with default `2`. |
| `int* moved_out = nullptr` output parameter on `device_jet_refine` | `src/gpu/device_refine.hpp`, `src/gpu/device_refine.cu` | Zero callers read `moved_out` from `device_jet_refine` (only `device_rebalance` uses `moved_out` internally). | Removed from `device_jet_refine`; retained on `device_rebalance`. |
| Duplicate kernel `k_i32_to_i64` | `src/gpu/device_contract.cu` | Exact duplicate of `gpu::detail::k_i32_to_i64_util` in the same translation unit. | Replaced the single call site in `device_dedup_compact_nets` with `k_i32_to_i64_util`. |
| 8 duplicated `v0` rank-range D2H fetch blocks | `src/gpu/device_contract.cu`, `src/gpu/device_coarsen.cu`, `src/gpu/device_refine.cu`, `src/gpu/device_vcycle.cu` | Copy-pasted 8-line `cudaMemcpyAsync` + `cudaStreamSynchronize` boilerplate across 4 files. | Consolidated into `gpu::detail::fetch_v_range` in `src/gpu/device_util.cuh`. |
| 4 duplicated `kInvalidKey` tail-trim D2H blocks | `src/gpu/device_contract.cu`, `src/gpu/device_coarsen.cu` | Copy-pasted trailing-sentinel check after `cub_sort_unique_u64`. | Folded into `cub_sort_unique_u64(..., bool trim_invalid = false)` in `src/gpu/device_util.cuh` / `src/gpu/device_contract.cu`. |
| Redundant graph replication on `np == 1` with zero hubs | `src/gpu/device_refine.cu` (`device_init_bisect_replicated`) | On single-rank runs with `hub_ids.len == 0`, `g` is already a unified single-rank graph; copying `g -> rep` and rebuilding incidence was unnecessary overhead. | Short-circuits directly onto `g` when `dc.nranks == 1 && g->hub_ids.len == 0`. |
| Unused `part[u] = 0` write + unstable tie-break in `cpu_spectral_sweep` | `src/gpu/device_refine.cu` | `part` was overwritten inside the prefix scan loop without being read and re-filled right after; sort tie-break now uses vertex ID `a < b` for cross-stdlib determinism. | Removed dead write; deterministic `(x[a], a)` comparator. |

### Safety Hardening Added During Audit
- **32-bit `int` displacement overflow guards** in `src/gpu/device_comm.cu` (`exclusive_scan_counts`, `alltoallv_raw`, `allgatherv_raw`): returns `false` cleanly if any rank sends `> INT_MAX` elements or the gathered total overflows `int32_t`, instead of silently truncating `size_t` to `int`.

---

## 2. Architectural Implications of the Current Design

### 2.1 Three-Tier Coarsest-Level Dispatch (`device_init_bisect_replicated`)
1. **Small/Medium Coarsest (`n <= 2048`, total pins `<= 2M`, passes HBM headroom check):**
   - Replicated once via GPU+NCCL (`~0.4–1.1 ms`), downloaded once to `HostCoarseGraph`, solved in parallel on all `nranks` CPUs via `solve_coarsest_cpu_hybrid` (Dipole + Fiedler linear all-prefix sweep cuts + rank-sharded sequential single-vertex GGGP + exact 2-way FM + 1-for-1 boundary 2-opt swaps + relaxed-cap escape kicks).
   - **Implication:** Eliminates all NCCL/CUDA launch latency at the coarsest level and unlocks true sequential local search (which delivered `-4.7%` to `-9.7%` final cuts on `web-Google`, `delaunay_n23`, and `nlpkkt120`).
   - **CPU contention sensitivity:** Because `solve_coarsest_cpu_hybrid` runs on host CPU cores (1 thread per MPI rank), heavy external CPU contention on a shared node directly affects `ms_init`. Keeping per-rank CPU work sharded (`max(8, 24 / nranks)` GGGP starts, `3` FM passes per seed, full deep polish only on each rank's best) is important to keep `ms_init` low for `k=16` (15 bisections).

2. **Dense Expander Coarsest (`n <= 8192`, `2M < pins <= 60M`, `nnets <= 2.5M`, passes HBM headroom check):**
   - Examples: `as-Skitter` (`~2.7M` coarsest pins) and `soc-LiveJournal1` (`~23.4M` coarsest pins).
   - Replicated across all GPUs so every rank runs independent GPU multi-start seeds (`3–4` seeds/rank = `12–16` diverse Dipole/Fiedler/GGGP+Jet runs across 4 GPUs with zero collectives), plus 6-pass CPU FM polish on each rank's GPU winner when `n <= 2048 && pins <= 16M`.
   - **Implication:** Every rank must preserve spectral diversity (at least 1 Dipole + 1 Fiedler with its rank-shifted seed); dropping per-rank spectral diversity in an earlier test regressed `soc-LiveJournal1` by `+85K` cut (`747K -> 832K`). Each GPU processes `100%` of coarsest pins rather than `1/nranks`, so HBM headroom (`est_bytes <= min_free / 6`) is enforced via global `MPI_MIN` consensus.

3. **Extreme Coarsest Fallback (`n > 8192` or `nnets > 2.5M` or `pins > 60M` or insufficient HBM):**
   - Examples: `rmat23` (`~100M+` coarsest pins), `rmat24`, `rmat25`, and `locked=1` V-cycle 2 coarsest graphs exceeding `n > 2048` or `pins > 4M`.
   - Falls back cleanly to distributed GPU `device_init_bisect` / `device_jet_refine` with zero replication memory overhead.

### 2.2 Stream Semantics & Memory Reporting
- `DevBuf::upload`/`download` use synchronous default-stream `cudaMemcpy`, which implicitly synchronizes with blocking streams (`cudaStreamCreate`), preventing data races between `dc.stream` and `self_dc.stream` at the cost of minor device-wide syncs on small transfers.
- `peak_dev_mb` reported by `eval_gpu` measures persistent `DeviceDistGraph` HBM bytes only; actual `nvidia-smi` footprint is higher because `gpu_set_device_for_rank` sets `cudaMemPoolAttrReleaseThreshold = UINT64_MAX` to keep transient `ScratchBuf` / CUB workspaces resident across levels without driver reallocation stalls.

### 2.3 Determinism & Scaling Limits
- **Benign GPU nondeterminism:** `atomicCAS` anchor races in `k_anchor_large_owned` / `k_hub_apply_anchors` (`device_coarsen.cu`) and floating-point `atomicAdd` order in GPU spectral sweeps (`device_refine.cu`) cause small run-to-run variance in `coarse_n` and final cut for the same `--seed`. Balance constraints and exact cut parity always hold.
- **32-bit collective count ceiling:** `device_comm.cu` uses `int` counts/displacements (`MPI_Alltoall`/`MPI_Allgather` + `exclusive_scan_counts`). Graphs exceeding `2.14B` elements in a single collective buffer will now fail cleanly instead of overflowing; supporting `> 2.14B` elements per collective would require `int64_t` count/displacement paths.

---

## 3. What Needs to Be Tested Next (Deferred Cluster Test Plan)

Because testing was stopped before benchmarking the refactored and tuned code on `isarco1`, the following checks must be run before committing or reporting final numbers:

1. **CUDA + NCCL Clean Build (`isarco1`):**
   - Sync updated `src/gpu/*` and `apps/prototypes/eval_gpu.cpp` to `isarco1:/home/elia.gatti/dist-patoh/`.
   - Build `eval_gpu` under `module load nvhpc-hpcx-cuda13/26.1` and verify **zero errors and zero warnings** across all 6 `.cu` files and `eval_gpu.cpp` (especially after removing `k_i32_to_i64`, `params.bins`, `star_absorb`, `fanout`, `dedup`, `majority_owner`, `moved_out`, and `device_alltoallv(int64_t)`).

2. **Full Parity & Self-Check Suite (`np = 1, 2, 4`):**
   - Run 0-arg `mpirun -np {1,2,4} ./build/eval_gpu` and confirm **66/66 `[PASS]`** (`22` checks per `np`), specifically covering:
     - `np = 1` zero-copy shortcut (`replicated_copy == false` when `hub_ids.len == 0`) AND hub-merge path (`hub512` has `hubs = 1` even at `np = 1`).
     - `np = 2, 4` full replicated parity + multi-rank winner broadcast (`replicate_fm_rmat14`, `replicate_fm_hub512`) and k-way bisection (`k = 2, 4, 8`).

3. **Tuned SuiteSparse Benchmarks (`np = 4, --eps 0.05 --seed 1`):**
   - Re-benchmark on an idle node (check `uptime` / CPU load first, since prior runs overlapped with a 20-core external job):
     - `web-Google` (`k = 2` and `k = 16`) — verify `ms_init` dropped from `304 ms` (`k=2`) / `2,266 ms` (`k=16`) back down to `~60–90 ms` / `~500–700 ms` while preserving `~7,200` (`k=2`) and `~24,300 km1` (`k=16`).
     - `delaunay_n23` (`k = 2`) — verify `~5,500–6,200` cut and `< 25 ms` `ms_init`.
     - `nlpkkt120` (`k = 2`) — verify `~78,000` cut and `ms_init` dropped from `210 ms` down to `< 60 ms`.
     - `as-Skitter` (`k = 2`) — verify `~139K–141K` cut with 4 GPU seeds/rank + 6-pass CPU FM.
     - `soc-LiveJournal1` (`k = 2`) — verify restoring per-rank Dipole+Fiedler (`rank_seeds = 3`) recovers the `~745K–755K` cut range instead of `~832K`.
   - Multi-seed stability check (`--seed 1, 2, 3`) on `web-Google`, `delaunay_n23`, `nlpkkt120`, and `soc-LiveJournal1` to separate algorithmic gains from GPU coarsening variance.

4. **Large-Graph Fallback & Memory Guard Verification (`np = 4`):**
   - Run `rmat23` (`--rmat 23 --avg 16 --k 2 --eps 0.05 --seed 1`) and `rmat24` to confirm clean fallback to distributed coarsest solving (`device_can_replicate_coarsest == false`), balanced partitions, and no HBM regressions.

---

## 4. Follow-Up Pruning (Pure-GPU Upgrades 1–4)

- **Removed temporary single-threaded CPU coarsest solver** (`HostCoarseGraph`, `build_host_coarse_graph`, `eval_host_part`, `init_fm_state`, `fm_move_update`, `fm_polish_host`, `pair_swap_polish_host`, `deep_polish_host`, `cpu_bfs_farthest`, `cpu_spectral_sweep`, `cpu_gggp_seed`, `solve_coarsest_cpu_hybrid`, ~795 lines in `src/gpu/device_refine.cu`) and host `MPI_Bcast` winner staging.
  - **Replaced by:** 100% GPU-resident CTA-per-seed batched coarsest solver (`src/gpu/device_coarsest_gpu.{hpp,cu}`: batched GPU Dipole/Fiedler with exact parallel difference-array sweep cuts, CTA-batched GGGP + exact 2-way FM in shared memory, top-K 2-opt boundary swap + escape kicks) + NVLink `device_broadcast` (`ncclBroadcast`).
  - **Also added:** Host-cached vertex ranges (`v_lo, v_hi, has_v_range`) and `ghost_bins` caching (eliminating host–GPU sync stalls), block-cooperative tile CSR lookup (`dev_block_find_seg`), and direct `k`-way multilevel V-cycles + direct `k`-way GPU Jet refinement (`device_kway_jet_refine` / `device_kway_rebalance` for `2 < k <= 64`).

See [`21-pure-gpu-upgrades-and-code-pruning.md`](21-pure-gpu-upgrades-and-code-pruning.md) for the complete architectural decision log, removed CPU/prototype ledger, verified `isarco1` H200 measurements, and next engineering opportunities.

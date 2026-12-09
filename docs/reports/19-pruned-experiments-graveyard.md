# Pruned Experiments & Negative Results ("Graveyard")

This document catalogs every architectural optimization, heuristic, and systems toggle evaluated on `baldo` (`edu01`, `2× NVIDIA A30`, OpenMPI `4.1.5`) across the `feat/louvain-and-2src-init` development arc that was **reverted or pruned before merging into `main`**, alongside the **hypothesis**, **implementation mechanism**, **measured empirical results**, and **hardware/algorithmic root cause**. It serves as the negative-results engineering record for the thesis so rejected ideas are neither forgotten nor silently re-introduced.

---

## Summary Table

| Experiment / Toggle | Origin Commit(s) | Cluster Job(s) | Key Regression / Limitation | Disposition |
|---|---|---|---|---|
| `ml` v4 `O(k²)` owned-net pairs + tentative GPU step | `7e04100` | `1543063` | `uk-2002` `+31.1%` cut (`42.5K -> 55.8K`), `np=8` & `aff-orkut` timeout | Reverted (`29d25cb`) |
| Weighted 4-hash MinHash LSH coarsening (`ml_mh`), `ml_cfm`, `ml_sketch` | `037e761` | `1543067` | Stalled `levels=20` (`uk-2002` `67.4K`, `arabic` `69.3K`), `aff-orkut` timeout | Reverted (`8bcdf91`) |
| `SampledHubPins` + `whfc_corridor_flow` inside `dist_fold` | `d5bd1a2` | `1543116` | `+2.9 GiB/rank` RSS (`aff-orkut` `4.75 -> 7.55 GiB`), `8×` slower locally | Reverted (`99ff381`) |
| Option A on outer coarsening (`--star-sink-role 1 --spoke-contract 1 --star-absorb 1`) | `2f5e078`, `283622d` | `1543049`, `1543052` | `uk-2002` `+81.0%` cut (`31.1K -> 56.3K`), `arabic-2005` timeout `>600s` | Prune `--star-sink-role` outer exposure *(keep internal stall-only sink helper in `dist_fold`)* |
| Soft Louvain defaults (`--louvain-penalty 0.25`, `--louvain-delay 1`) | `9f4f64e` | `1543132` | `uk-2002` `+14.1%` cut (`35.2K -> 40.1K`), `arabic` `+11.1%`, no speedup | Off by default (`0.0`/`0`); keep Hard Louvain |
| `--gpu-persist 1` (`PinnedBuf` staging) & `--cuda-mpi 1` (UCX PCIe wrapper) | `fe6b481`, `52a1cb2` | `1543134`, `1543628` | `+27–45s` (`PinnedBuf`), `+300–413 MB/rank`, `+2.4–6.4s/level` (`--cuda-mpi 1` on `nlpkkt240`) | Pruned from codebase *(internal GPU `d_parent`/`d_weight` residency kept directly inside `use_gpu_arb`)* |
| `--dedup-skip-pct 0.05` (WS4b lazy net dedup) | `cb67fe4` | `1543625` | `nlpkkt240` cut regressed `493,361 -> 534,443` (`w4`) | Pruned from codebase |
| `--deg-owner 1` (WS7a pin-degree coarse vertex ownership) | `cb67fe4` | `1543625` | `uk-2002 np=4` `+36.4s` (`109.0s -> 145.4s`) & `+728` cut; `nlpkkt240` `551K -> 559K` | Pruned from codebase |
| `--local-net-ids 1` (WS11 3-zone `LocalNetMeta` global->local remap) | `ac33295` | `1543633` | `arabic-2005` `+51.1s` / `+123.5 MB`; `uk-2002 np=8` `+14.0s` / `+279.7 MB` | Pruned from codebase |

---

## 1. Local `32K` Synthetic Proxy Overfitting (`ml` v4, `ml_mh`, `ml_cfm`, `ml_sketch`)

### 1a. `O(k²)` Pairwise Emission & Tentative Hub Step (`ml` v4, `7e04100`, Job `1543063`)
- **Hypothesis & How It Worked:** Emitted `O(k²)` all-pairs `(!is_sink(r) && is_sink(u))` neighbor score triplets across nets of size `2 <= |roots| <= 32` inside `dist_linear_phg_coarsen_once`, tentatively invoked `coarsen_once(gpu_hub_sample=64)` (rolling back if contraction `< 15%`), and ran intermediate `band_fm_polish`. Locally on `rmat14`/`rmat16`, cut dropped `99 -> 89`.
- **Empirical Failure (`1543063`):** `uk-2002 np=4` cut regressed **`42,566 -> 55,791` (`+31.1%`)** and stalled at `coarse_n = 8,664`; `uk-2002 np=8` timed out at `500s`; `aff-orkut np=4` timed out at `600s`; `arabic-2005 np=4` slowed `+49%` (`224.2s -> 333.9s`).
- **Why It Failed:** On real social/web crawls with millions of size `10..32` nets, `(k/2)²` pair generation multiplies `MPI_Alltoallv` traffic by up to `~256×`. Rejecting `!is_sink` partners under-contracted clusters into early `<2%` stalls, and rolling back tentative GPU hub passes wasted memory-copy setup overhead. **Lesson:** Distributed coarsening scoring must remain strictly **`O(pins)`**.

### 1b. Weighted 4-Hash MinHash LSH Matching (`ml_mh`, `037e761`, Job `1543067`)
- **Hypothesis & How It Worked:** Built `dist_minhash_coarsen_once` sorting vertices by `K = 4` weighted MinHash signatures (`min(-ln(u)/w_eff)`) inside hash buckets to pair nearby hypergraph neighborhoods in `O(n log n)` without all-pairs scoring. Locally beat Rank-0 on `32K` benchmarks (`mesh3d_32` `2,095`, `web_32k` `2,446`, `bipart_8k` `-36%` RSS).
- **Empirical Failure (`1543067`):** Every giant cluster run hit `levels = 20` and stalled early: `uk-2002 np=4` `coarse_n=359,470, cut=67,422` (`240.0s`), `uk-2002 np=8` `coarse_n=359,275, cut=72,090` (`209.3s`), `arabic-2005` `coarse_n=721,284, cut=69,346`, and `aff-orkut` timed out at `600s`.
- **Why It Failed:** Strictly pairwise 1-to-1 bucket matching yields only `~12–14%` vertex reduction per level, whereas star-contraction in `owner_pair_round` achieves `~3.5×/level` shrinkage on hub-heavy graphs. Across `20` levels, `0.86^20 ~ 4.9%`, stranding hundreds of thousands of vertices above the fold threshold.

---

## 2. Intra-Fold Hub Replication & Corridor Flow (`d5bd1a2`, Job `1543116`)
- **Hypothesis & How It Worked:** Added sampled (`<=128`-pin) >64-pin hub lists (`SampledHubPins`) inside `dist_linear_phg_coarsen_once` and enabled `whfc_corridor_flow_refine` on coarse distributed fold levels.
- **Empirical Failure (`1543116`):** Replicated hub lists added **`+2.9 GiB/rank`** host RSS on `aff-orkut` (`4.75 -> 7.55 GiB`) with zero cut gain (`80,468` vs `80,068` without `shubs`), while corridor flow inside `dist_fold_bisect` slowed `web_32k` local execution by `8×` (`70ms -> 563ms`).
- **Why It Failed:** High-degree hub sampling inside already coarsened residual nets replicates redundant pin lists across all ranks, whereas the residual cut gap on `aff-orkut` comes from sequential boundary FM / flow on the coarsest `320`-vertex graph rather than coarse hub rating.

---

## 3. Option A Outer Star Sink-Role / Spoke Pre-Contraction (`2f5e078`, Jobs `1543049`, `1543052`)
- **Hypothesis & How It Worked:** Forced alternating deterministic sink roles (`--star-sink-role 1`, `--spoke-contract 1`, `--star-absorb 1`) during outer multilevel coarsening so vertices either proposed only or absorbed many-to-1 stars uniformly across ranks.
- **Empirical Failure (`1543049`, `1543052`):** Degraded `uk-2002` cut by **`+81.0%`** (`31,090 -> 56,264`), timed out (`>600s`) on `arabic-2005`, and still stalled with `3.03M–3.49M` vertices entering serial fold.
- **Why It Failed (and What Was Kept):** Unconditional sink partitioning cuts vertices off from their highest-affinity neighbors whenever both endpoints are assigned the same role (`sink` or `seeker`). Removing `--star-sink-role` from outer coarsening while retaining an **internal conditional fallback inside `dist_linear_phg_coarsen_once`** (activated only on `pass >= 2` when Passes `0..1` stall `<5%`, `5370378`) recovered `nlpkkt240` shrinkage (`493,361` in `fix25`) without harming `uk-2002` (`35,174`).

---

## 4. Soft Louvain Defaults (`9f4f64e`, Job `1543132`)
- **Hypothesis & How It Worked:** Replaced hard same-community blocking (`same_part` / `comm_id[c] != my_comm`) during coarsening with a soft `0.25×` score penalty (`--louvain-penalty 0.25`) or 1-level delay (`--louvain-delay 1`) across CPU and CUDA scoring kernels.
- **Empirical Failure (`1543132`):** Cut degraded across every benchmark (`uk-2002` `35,174 -> 40,147` (`+14.1%`) / `39,324` (`+11.8%`), `arabic-2005` `8,418 -> 9,351` (`+11.1%`), `aff-orkut` `80,324 -> 81,808`) with zero meaningful speedup (`195.6s` vs `200.0s`).
- **Why:** Once GPU `agg` + `dist_fold_exact` are active, hard Louvain boundary preservation cleanly protects modular web/social clusters at negligible runtime cost.

---

## 5. Host-Wrapped Pinned Staging & CUDA-Aware UCX MPI (`--gpu-persist`, `--cuda-mpi`, `fe6b481`, Jobs `1543134`, `1543628`)
- **Hypothesis & How It Worked:**
  - `--gpu-persist 1`: Allocated persistent page-locked host arrays (`PinnedBuf` via `cudaHostAlloc`) in `GpuClusterGraph`/`GpuJetGraph` and added `cudaStreamNonBlocking` async transfers to eliminate `H2D`/`D2H` copies of `parent`/`weight` across passes `1..5` of `cluster_rounds` and `gpu_jet`.
  - `--cuda-mpi 1`: Routed `alltoallv_ints` and `alltoallv_device_counts_and_exchange` through temporary GPU communication slabs (`d_sb`, `d_rb`) via `cudaMemcpy` + device-pointer `MPI_Alltoallv` over UCX.
- **Empirical Failure (`1543134`, `1543628`):**
  - On `1543134`: `--gpu-persist 1` slowed **`uk-2002` by `+27.0s`** (`147.0s -> 174.0s`) and **`aff-orkut` by `+44.9s`** (`300.4s -> 345.3s`) while adding **`+300 to +413 MB/rank` RSS** (with bit-exact hashes `13791985654420568116` and `4160474785515026735`).
  - On `1543628` (`nlpkkt240` `w2c_cmpi_np4` vs `w2b_con_np4`): enabling `--cuda-mpi 1` on top of GPU arbitration inflated `pass=0` `gpu_arb` latency from **`31–229 ms` (`w2b`) to `2,412–6,455 ms` (`w2c`)**, inflating level `impl` times (`23.9s -> 29.4s`) and `dedup` times (`4.96s -> 6.36s`).
- **Hardware Root Cause:**
  1. `PinnedBuf` forced two host-side `std::memcpy` passes + expensive `cudaHostAlloc` kernel pinning overhead to save only `~45 ms/pass` (`~225 ms` total) of `parent/weight` PCIe transfer — dwarfed by `1.7s` arbitration and `2.3s` dedup.
  2. On `edu01` (`2× A30` connected over **PCIe Gen4 without NVLink** and shared by `4–8` MPI ranks), passing device buffers into `MPI_Alltoallv` triggers UCX first-touch IPC handle registration and PCIe/host bounce copies that take seconds on pass 0.
  - **Clean Design on `main`:** Removing `PinnedBuf` (`--gpu-persist`) and UCX host-buffer wrapping (`--cuda-mpi`) deletes dead PCIe latency traps while **retaining direct internal GPU residency** (`d_parent`, `d_weight`, and device-side arbitration kernels inside `use_gpu_arb`, where `gpu_arb` itself executes in `9–68 ms`).

---

## 6. Lazy Dedup Skipping (`--dedup-skip-pct`, `cb67fe4`, Job `1543625`)
- **Hypothesis & How It Worked:** When the previous coarsening level deduplicated `< 5%` of nets (`--dedup-skip-pct 0.05`), `bisect_vcycle_impl` skipped `dedup_compact_nets` on the next level (`skip=1`), hoping to amortize hash/sort dedup cost across regular meshes like `nlpkkt240`.
- **Empirical Failure (`1543625`):** `nlpkkt240__w4_np4_k2` cut regressed from **`493,361` (`ws0`, `1543145`) to `534,443` (`+8.3%`)** (and `551,160` with `--stack-stride 1.8`). Disabling `--dedup-skip-pct` in `Wave 1b` (`1543628`) restored `nlpkkt240` to **`487,211`** (better than `ws0`).
- **Why:** Duplicate collapsed hyperedges skew pin weights and adjacency multiplicity in subsequent scoring rounds; even on FEM meshes where global dedup ratio is `<5%`, keeping identical duplicate nets distorts vertex similarity rankings. **Majority-owner dedup on every level (accelerated via GPU CUB radix sort)** is strictly superior.

---

## 7. Pin-Degree-Proportional Coarse Ownership (`--deg-owner 1`, `cb67fe4`, Job `1543625`)
- **Hypothesis & How It Worked:** Following Dist-Jet Eq. 1 vertex-balance load balancing, partitioned coarse vertex contiguous ranges `v0[0..nranks]` inside `contract_parents` by equalizing `sum_v deg(v)` (`inc_ptr` pin count) rather than vertex count `n / nranks`.
- **Empirical Failure (`1543625`):**
  - `uk-2002 np=4`: Cut worsened `39,905 -> 40,633` (`+728`), and wall time regressed **`109.0s -> 145.4s` (`+33.4%`)**, `ms_coarsen 62.6s -> 81.3s`, `ms_local 38.2s -> 52.6s`.
  - `nlpkkt240 np=4`: Cut worsened `551,160 -> 559,315`, wall time worsened `431.2s -> 448.5s`.
- **Why:** On skewed graphs (`uk-2002`), pin-degree balancing concentrates many low-degree vertices on one rank (`> 2× loc`), overloading per-vertex host/GPU kernel loops (`loc >= 2048` thresholds, `v_ptr` scans, local balance tracking) and destabilizing deterministic tie-breaking/merge sizes across ranks. Equal-vertex-count slicing (`n / nranks`) remains cleaner and faster.

---

## 8. 3-Zone Rank-Local Net Remapping (`--local-net-ids 1` / `LocalNetMeta`, `ac33295`, Job `1543633`)
- **Hypothesis & How It Worked:** Built `LocalNetMeta` per `DistGraph` mapping only rank-referenced nets (`owned_ids` ∪ `inc_data` small remote ∪ sharded hubs) into dense `[0..n_loc)` indices via an open-addressed `gid -> le` hash table (`rebuild_local_net_meta`) and remapping `inc_loc`, aiming to eliminate `DistNetDir` lookups (`net_sz`, `net_wt`) during coarsening and refinement.
- **Empirical Failure (`1543633`):** Produced bit-exact hashes on both matrices, **but lost on both runtime and host RSS** when tested cleanly against `dnm1`:
  - `arabic-2005` (`np=4`): Cut identical (`6,768`), **runtime regressed `+51.1s`** (`272.9s -> 324.0s`, `ms_coarsen 139.2s -> 165.4s`) and **HWM RSS increased `+123.5 MB`** (`5,905.3 -> 6,028.8 MB`).
  - `uk-2002` (`np=8`): Cut identical (`38,653`), **runtime regressed `+14.0s`** (`112.7s -> 126.7s`) and **HWM RSS increased `+279.7 MB`** (`2,189.2 -> 2,468.9 MB`).
  - *(Exception only when coupled with `--dist-net-meta 1` on dense `nlpkkt240`: `loc1` finished in `678.1s / 11.23 GB` vs `loc0` `800s` timeout — yet `w1b` without `--dist-net-meta 1` already solved `nlpkkt240` in `477.4s / 8.29 GiB`!)*
- **Why:** With compact `6B/net` flat metadata (`ws0`) or `DistNetDir` (`E = 34–76 MB/rank`), net metadata is already tiny compared to `pins` (`230–960 MB`). Rebuilding open-addressed `gid -> le` hash maps and remapped `inc_loc` vectors across every coarsening/contraction/restore step adds dynamic allocation churn and hash-build CPU time that exceeds any lookup savings at `np = 4–8`.

---

## 9. Scope Boundary Observed: `--gpu-arb 1` on High-Diameter Regular 3D FEM Meshes (`nlpkkt240`, Jobs `1543628`, `1543632`, `1543633`)
- **Measured Contrast:**
  - On **web crawls & social graphs**, `--gpu-arb 1` (`+ --gpu-contract 1` + `--gpu-fold-handoff-pins 3M`) delivered massive cut and scaling wins: **`uk-2002 np=4`** `-30.2%` cut (`37,813 -> 26,392`, `102.9s`), **`uk-2002 np=8`** `-32.4%` cut (`36,073 -> 24,395`, `82.0s`, `2.28 GiB/rank`), **`arabic-2005`** `-25.1%` cut (`7,941 -> 5,947`), and **`aff-orkut`** `79,147 -> 77,841`.
  - On **`nlpkkt240` (3D 27-pt FEM mesh)**, `gpu_arb` itself took only `9–68 ms/level` (after fixing missing `gpu_cg_ok` `MPI_Allreduce` consensus from `89e9258` -> `ac33295`), **but** its higher merge acceptance prevented early `stall_levels` termination at `n = 1.89M`, driving coarsening through **`36` small-shrink levels down to `n = 5,347`**. Each extra level incurred `~15s` of host `collect_small_pins_for_level` / `dedup` + distributed uncoarsening across `50.8%` cut-touching FEM nets, pushing total wall time from `477.4s` (`w1b` `--gpu-arb 0`) to `678s–800s+` (`w2b_diag` / `dnm1_loc0`).
- **Architectural Implication for Thesis:** Accelerating *arbitration* alone (`gpu_arb`) exposes the remaining CPU/MPI pin-exchange phase (`collect_small_pins_for_level`) as the bottleneck whenever coarsening iterates across dozens of shallow-shrink FEM levels. Keeping `--gpu-arb` available (and fast on crawls) while leaving it opt-in (or keeping `w1b` fast on uniform FEM meshes) captures the best of both graph classes.


---

## 10. Pure-GPU Coarsening Heuristics Pruned on 4× H200 (`src/gpu/device_coarsen.cu`, `device_community.cu`, `device_vcycle.cu`)
- **Mid-Level Community Refresh (`MID_COMM`):** Re-running `device_detect_communities` once at mid-levels (`n ~ 50k–200k`) regressed `sx-stackoverflow` by **`+79.5%`** (`429k -> 770k`) and regressed `kmer_V2a`. At mid-levels of power-law graphs, true cluster structure lives in `> 64`-pin hubs that small-net modularity LP ignores. **Pruned.**
- **Target-Weight-Only Normalization (`WNORM=2`, `sc / wc`):** Outperformed `sc / (wr + wc)` slightly on `web-Google k=2`, but regressed `GAP-twitter` (`4.50M` vs `1.65M`), `sk-2005` (`43.5k` vs `33.5k`), and `kmer_V2a` (`241k` vs `224k`). Symmetric `sc / (wr + wc)` (`WNORM=1`) was strictly better across large power-law graphs. **Pruned.**
- **75/25 Hybrid Net Sampling & Per-Vertex `(li, m)` Hash Tie-Breaking in `TOPNETS`:** Attempting to mix 75% top-`e_add` prefix with 25% strided tail regressed `com-Friendster` (`13.09M` vs `12.46M`), and breaking equal-`e_add` ties by per-vertex hash `(li, m)` broke consistent neighbor sampling across vertices sharing equal-`e_add` nets and regressed 9 of 11 benchmarks (`sx-stackoverflow` `746.9k`, `GAP-twitter` `2.62M`, `com-Friendster` `12.95M`, `soc-LiveJournal1` `709.7k`). **Pruned** in favor of canonical `~e_add` ordering plus pure systems speedups (`4096`-slot dynamic-smem CTA hash + warp-parallel `k_ovf2`).

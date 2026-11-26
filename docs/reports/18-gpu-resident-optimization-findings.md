# GPU-Resident Coarsening, Stack Reduction, & K-Way Scaling Results (Jobs `1543625`–`1543641`)

This document records the verified positive architectural improvements evaluated on `baldo` (`edu01`, `2× NVIDIA A30`, OpenMPI `4.1.5`) beyond Workstreams 1–3 (`ws0`, [§15 of `16-louvain-gpu-and-dist-fold-findings.md`](../architecture/16-louvain-gpu-and-dist-fold-findings.md)). Reverted and net-negative experiments from this arc are cataloged separately in [`19-pruned-experiments-graveyard.md`](19-pruned-experiments-graveyard.md).

---

## 1. Summary of Verified Architectural Improvements

1. **Coarsening Dedup & Uncoarsening Memory/Quality Stack (`Wave 1b`, Job `1543628`):**
   - **Majority-Owner Net Dedup (`--dedup-majority 1`):** Hashes sorted collapsed pin signatures and routes each candidate net to `majority_owner(pins)` via deterministic rank voting, maximizing local net co-location during `dedup_compact_nets`, paired with sparse hub-remap synchronization.
   - **Geometric Milestone Stack Retention (`--stack-stride 1.45`):** Drops intermediate coarsening stack frames whose vertex reduction ratio is below `1.45×` relative to the previous retained milestone by composing `info.coarse_of` maps directly into `prev_up`, keeping Level 0 and the coarsest level intact. On `nlpkkt240` (`28M` V, `np=4`), peak RSS fell **`-51.2%`** (`17,408 -> 8,491 MiB`) and total time fell **`-30.4%`** (`685.9s -> 477.4s`) while **improving** cut (`493,361 -> 487,211`).
   - **Zero-Allgatherv Exscan Rebalancing (`--rebal-exscan 1`):** Replaces heavy boundary move gathering during rebalance with distributed critical-bucket `MPI_Exscan` prefix selection.
   - **Probabilistic Fanout Jet Gain (`--pfanout 1`):** Uses a zero-RAM piecewise-linear 8-entry LUT weighting early Jet refinement passes to improve multi-pin move prioritization without dynamic tables.

2. **GPU-Resident Coarsening Arbitration, Contraction & Fold Handoff (`Wave 2`, Jobs `1543628` & `1543632`):**
   - **Device-Resident Arbitration (`--gpu-arb 1`):** Keeps `d_parent` / `d_weight` live on GPU across `cluster_rounds` passes, filters seekers (`k_arb_filter_and_count`), arbitrates highest-score incoming proposals using atomic packed score/tie-break kernels (`k_arb_max_score_*`, `k_arb_min_tie_*`), collects accepted pairs (`k_arb_pack_winners`), and applies merges + weight flattening directly on GPU (`k_apply_pair_parent`, `k_flatten_parent_step`, `k_apply_pair_weight`). Guarded by `MPI_Allreduce(..., MPI_MIN)` consensus on `gpu_cg_ok` and `ok_arb` (`ac33295` fix for `np=8` & tail levels).
   - **GPU CUB Radix-Sort Contraction (`--gpu-contract 1`):** Offloads per-rank `uint64` net-hash sorting (`dist_cuda_sort_u64_u32`), small-net remap + dedup hashing (`k_remap_hash_small_nets`, `k_pack_remapped_pins`), and 2-pass flat CSR incidence extraction (`k_extract_inc_deg_and_data`) using split scratch `PoolBuf`. Halved `nlpkkt240` outer coarsening time per level vs CPU (`dedup` drops `~3×`, `impl` `~2×`).
   - **Multilevel Fold GPU Handoff (`--gpu-fold-handoff-pins`):** Switches distributed `dist_fold_bisect` to fast serial GPU/Rank-0 refinement once coarsened active pins drop below threshold.
   - **Impact on Web & Social Crawls (`k=2`):**
     - `uk-2002 np=4`: Cut dropped **`-29.3%`** (`37,319 -> 26,392`, `-30.2%` vs `w1b` `37,813`), runtime `102.9s`, RSS `3,213 MiB`.
     - `uk-2002 np=8`: Cut dropped **`-32.4%`** (`36,073 -> 24,395`), runtime **`82.0s`** (`-38.3%` vs `ws0` `132.9s`), RSS **`2,336 MiB` (`2.28 GiB`/rank)**.
     - `arabic-2005 np=4`: Cut dropped **`-24.7%`** (`7,894 -> 5,947`).
     - `aff-orkut np=4`: Cut improved `80,215 -> 77,841`.

3. **SHP Multi-Weight K-Way Polish & RMA Count Exchange (`Wave 3`, Jobs `1543633` & `1543641`):**
   - **SHP K-Way Swap Polish (`--shp-kway 1`):** Replaces serial frontier selection with an exponential `32`-bucket `k × k × 32` candidate weight histogram reduced globally via `MPI_Allreduce`, executing slack-bounded positive moves followed by balanced pairwise `(s, t)` swap quota selection via compact `MPI_Exscan`, backed by CUDA bitplane evaluation (`k_shp_kway_best_moves`, `k <= 256`).
     - On `uk-2002 np=4 k=16`: Achieved **`cut = 328,377` (`-6,059` vs `k16_base` `334,436`)**, `comm_vol = 516,875` (`-7,576`), `inter_node_soed = 228,331` in **`381.4s`** (`balanced=1`, `ok=1`), where `--kway-vol-polish 1` timed out at `500s`.
   - **One-Sided RMA Alltoall Count Exchange (`--rma-a2a -1|0|1`):** Exposes persistent per-communicator `MPI_Win_create` (`MPI_Win_fence` + `MPI_Put`) count exchange for large collectives (`-1` auto at `nr >= 32`, `0` off, `1` force). Verified **100% bit-exact** at `np=8, k=16` on `uk-2002` (`hash = 16175887034547242623`, `cut = 328,054`, `324.5s` vs `326.8s`).

---

## 2. End-to-End Cluster Comparison (`baldo`, `edu01`, `2× A30`)

### 2a. `k = 2` Scaling & Quality Progression (`ws0` -> `Wave 1b` -> `Wave 2`, `--preset cluster-gpu --dist-fold-exact 1`)

| Matrix (`np`, fold mode) | `ws0` Baseline (`1543136`/`1543145`) | `Wave 1b` (`1543628`) | `Wave 2` (`1543628` / `1543632`) | Best Cut / Time / RAM Delta vs `ws0` |
|---|---|---|---|---|
| **`nlpkkt240`** (`4`, `ml_diff`) | `493,361` \| `685.9s` \| `17,408 MiB` | **`487,211`** \| **`477.4s`** \| **`8,491 MiB`** | *(stay with `w1b` on 3D FEM; see [Graveyard §9](19-pruned-experiments-graveyard.md))* | **`-6,150` cut \| `-30.4%` time \| `-51.2%` RAM** |
| **`uk-2002`** (`4`, `ml`) | `37,319` \| `188.3s` \| `4,097 MiB` | `37,813` \| `108.9s` \| `3,305 MiB` | **`26,392`** \| **`102.9s`** \| **`3,213 MiB`** | **`-29.3%` cut \| `-45.4%` time \| `-21.6%` RAM** |
| **`uk-2002`** (`8`, `ml`) | `36,073` \| `132.9s` \| `2,961 MiB` | — | **`24,395`** \| **`82.0s`** \| **`2,336 MiB`** | **`-32.4%` cut \| `-38.3%` time \| `-21.1%` RAM** |
| **`arabic-2005`** (`4`, `ml_diff`) | `7,894` \| `211.3s` \| `7,537 MiB` | `7,941` \| **`174.1s`** \| **`5,165 MiB`** | **`5,947`** \| `226.3s` \| `5,564 MiB` | **`-24.7%` cut** (`w2`) \| **`-17.6%` time / `-31.5%` RAM** (`w1b`) |
| **`aff-orkut`** (`4`, `ml_diff`) | `80,215` \| `209.7s` \| `3,816 MiB` | `79,147` \| **`209.9s`** \| **`2,715 MiB`** | **`77,841`** \| `279.7s` \| `2,987 MiB` | **`-2,374` cut** (`w2`) \| **`-28.9%` RAM** (`w1b`) |

### 2b. Direct `k`-Way Polish & RMA Count Exchange (`k = 16`, `uk-2002`, Jobs `1543633` & `1543641`)

| Run (`np`, `k`, Job) | Polish / Comm Mode | Cut | Comm Vol | Inter-Node SOED | Wall / Total (`s`) | Balance / Hash Match |
|---|---|---:|---:|---:|---:|---|
| `uk-2002` (`4`, `16`, `1543633`) | `kway_vol_polish=0, shp_kway=0` | `334,436` | `524,451` | `231,532` | `472.2s` total (`493.6s` wall) | `balanced=1` |
| `uk-2002` (`4`, `16`, `1543633`) | `kway_vol_polish=1, shp_kway=0` | — | — | — | `>500s` timeout (`rc=124`) | — |
| `uk-2002` (`4`, `16`, `1543633`) | **`shp_kway=1`** | **`328,377`** (`-6,059`) | **`516,875`** (`-7,576`) | **`228,331`** | **`381.4s`** total (`395.6s` wall) | `balanced=1`, `ok=1` |
| `uk-2002` (`8`, `16`, `1543641`) | `shp_kway=1, rma_a2a=0` | `328,054` | `521,514` | `258,787` | `326.8s` total (`340.1s` wall) | `balanced=1`, `hash=16175887...` |
| `uk-2002` (`8`, `16`, `1543641`) | `shp_kway=1, rma_a2a=1` | **`328,054`** | `521,514` | `258,787` | **`324.5s`** total (`337.9s` wall) | **100% bit-exact** |

*(At `k=64` on `uk-2002`, `k64_polish` without `handoff_pins` finished in `563.8s` at `cut=551,024` in `1543633`, while `k64` with `gpu-fold-handoff-pins 3M` hit the `700s` timeout across `63` bisections in `1543641`.)*

# Pure-GPU Quality, Coarsening Determinism, and Billion-Pin Scaling Upgrades

This report documents the architectural upgrades landed in the pure-GPU multi-GPU partitioner (`eval_gpu` / `src/gpu/`), verified on up to 4× NVIDIA H200 NVL GPUs (`isarco1`) across standard SOTA benchmarks and billion-pin hypergraphs (up to `134M` vertices / `3.60B` pins).

---

## 1. Summary of Upgrades

### 1.1 Uncoarsening Frame Retention & Refinement Budget (`src/gpu/device_vcycle.cu`)
- **Denser uncoarsening stack retention:** Relaxed the frame-drop vertex stride (`v_stride` lowered to `1.75–2.5` based on graph byte footprint) and expanded the HBM stack budget so power-law hierarchies (`GAP-twitter`, `sk-2005`, `com-Friendster`) refine across intermediate levels instead of jumping 50×–4,000× in a single uncoarsening step.
- **Uncapped Jet refinement on intermediate levels:** Relaxed the `nnets > 3M` cap on kept coarse/mid frames so refinement receives adequate passes where vertex counts are small relative to the finest level.

### 1.2 Hub-Aware Multi-Pocket Localized FM Refiner (`src/gpu/device_refine_fm.{cu,hpp}`)
- Added a dedicated GPU localized FM refiner (`device_refine_fm.cu`) integrated into uncoarsening (`device_vcycle.cu`, toggleable via `DIST_PATOH_LOC_FM=0|1`, enabled by default).
- Extracts active boundary vertices and constructs disjoint bounded-diameter local pockets (`<= 255` vertices per pocket), excluding massive internal/un-cut cores and handling high-degree hubs cleanly.
- Runs parallel CUDA localized FM passes with live gain updates, strict balance enforcement, and prefix-best rollback per pocket, scaling cleanly to multi-GPU `k`-way (`k <= 64`).

### 1.3 Coarsest Initial Partitioner (`src/gpu/device_init_bisect.cu`, `src/gpu/device_coarsest_gpu.cu`)
- **17-point spectral prefix sweep (`device_init_bisect.cu`):** Expanded `run_spectral_bisect_gpu` from 5 to 17 balance-feasible cut fractions to eliminate coarse seed/epsilon alignment swings on power-law graphs.
- **GPU `FRESHPart-lite` (`device_coarsest_gpu.cu`, `DIST_PATOH_FRESHPART=0|1`, enabled by default):** Added bipartite-Laplacian low-dimensional spectral embedding with Geometry & Search Feedback and batched projection search inside `solve_coarsest_batched_gpu`.

### 1.4 100% Bitwise-Deterministic Coarsening (`src/gpu/device_coarsen.cu`, `src/gpu/device_community.cu`)
Eliminated all 6 GPU thread-arrival race conditions in distributed star contraction:
1. **Hub-anchor fallback (`k_anchor_large_owned`, `k_hub_apply_anchors`, `k_commit_hub_anchors`):** Replaced racy `atomicCAS(&out_target[li], -1, t)` (first-thread-wins regardless of hub size) with 64-bit `atomicMax` on `(norm_score_u32 << 32) | (~target_id)`, deterministically selecting the tightest/highest-affinity hub anchor.
2. **Multi-way sink arbitration (`arbitrate_round_gpu`):** Upgraded proposal sorting to a 2-pass stable radix sort breaking score ties deterministically by source vertex ID instead of atomic send-buffer arrival order.
3. **Deterministic isolated fallback (`k_pair_iso_local`):** Replaced index-adjacent blind grouping (`<= 32`) with deterministic `(comm_id, weight, li)` sorting and bounded `group_sz <= 8`.
4. **Canonical net & member ordering (`build_local_small_nets`, `k_fill_root_member_keys`):** Sorted local/shipped small nets and root member lists canonically to eliminate `atomicAdd` arrival-order drift.
5. **Pair-symmetric tie-breaking (`dev_pair_hash64`):** Replaced target-only `dev_mix64(t)` with symmetric `hash(min(r, t), max(r, t))` in `dev_better_cand` to prevent symmetric vertices from collapsing onto one lowest-ID sink.
6. **Tier-3 exact overflow fallback (`k_ovf2_*`):** Any root overflowing both the warp (`128`-slot) and CTA (`4096`-slot) shared-memory hash tables is reduced via an exact batched global sort-and-reduce path rather than silently dropping neighbors.

### 1.5 Coarsening Quality & Dense-Level Throughput (`src/gpu/device_coarsen.cu`, `src/gpu/device_community.cu`)
- **Weight-normalized heavy-edge affinity (`DIST_PATOH_COARSEN_WNORM=1`, default):** Ranks candidates using exact `__uint128_t` cross-multiplied `score / (wr + wc)` (preventing rich-get-richer expander snowballing on `sk-2005` and `GAP-twitter`).
- **Top-2 sink candidate retry (`DIST_PATOH_COARSEN_TOP2=1`, default):** Retains both primary and secondary valid sink targets (subject to a 50% normalized affinity floor) from the same hash pass; sources rejected during `c_max` arbitration retry their secondary sink in a micro-round before falling back to hub anchors.
- **Pass-2 early stop (`DIST_PATOH_COARSEN_EARLYSTOP=1`, default):** Skips Pass 2 when Passes 0–1 already contracted `>= 40%` of vertices.
- **Selective descending-`e_add` net ordering (`DIST_PATOH_COARSEN_TOPNETS=1`, default):** Sorts incident small nets by descending `e_add` selectively for vertices with `deg > min_sort_deg` (`min_sort_deg = 128` during coarsening, where `deg <= 128` is strictly order-invariant; `min_sort_deg = 1` in `device_detect_communities` so `k_lp_sweep_warp`'s 128-slot table prioritizes tight 2-pin nets).
- **4096-slot dynamic-smem CTA hash + warp-parallel `k_ovf2`:**
  - `k_propose_root_cta` dynamically opts into `4096` hash slots (`64 KiB` dynamic shared memory, `probe < 64`) on GPUs supporting `>= 80 KiB` opt-in shared memory (H200/A100/L40S), with automatic `2048`-slot fallback.
  - Unconstrained roots (`!pcomm_ext && tot_deg > 96`) pre-route straight to CTA, avoiding wasted warp overflow work.
  - `k_ovf2_reduce_roots` upgraded to 32× warp-parallel run-length reduction with `kMaxBatchPins = 32M`.
  - **Measured speedup on `com-Friendster` (`3.60B` pins, `np=4`):** `ms_coarsen` dropped **`152.1 s -> 114.4 s`** (**-37.7 s / -25%**), with bit-for-bit identical `coarse_n = 728` and `cut = 12,457,106`.

---

## 2. Verified 4-GPU SOTA, 5-Seed Variance, and Controlled Strong-Scaling Results (`isarco1`, 4× H200 NVL, `main` @ `5b59098`)

All GPU runs were executed on a single 4× NVIDIA H200 NVL node (`isarco1`, NVLink) with `--eps 0.05 --vcycles 2`, `OMP_NUM_THREADS=1`, `NCCL_IB_DISABLE=1`, `NCCL_NET_GDR_DISABLE=1`. CPU baselines (Zoltan PHG `np=4` MPI, Mt-KaHyPar Default/Quality 8 CPU threads) were scored on the same host via `score_part`. Partitioning runtime (`ms_total`) is reported separately from host file loading / synthetic generation (`load_ms`).

### 2.1 Multi-Seed SOTA Cut Quality (`np=4`, 5 seeds: `seed = 1..5`)

| Matrix ($k$) | `dist-patoh` Mean (5 seeds) | Best | Std (CV) | Avg `ms_total` (4× H200) | Zoltan PHG (`np=4`) | Mt-KaHyPar Default (8t) | Mt-KaHyPar Quality (8t) | Mean vs. Zoltan | Mean vs. MtK Default |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `web-Google` ($k=2$) | **`5,463.0`** | **`4,812`** | `337.2` (6.2%) | `1.36 s` | `6,431` | `6,547` | `4,884` | **0.849×** | **0.834×** |
| `web-Google` ($k=16$, `km1`) | **`23,517.0`** | **`23,190`** | `317.7` (1.4%) | `2.56 s` | `34,234` | `23,020` | `21,679` | **0.687×** | 1.022× |
| `as-Skitter` ($k=2$) | **`130,380.2`** | **`125,089`** | `3,046.6` (2.3%) | `3.69 s` | `147,037` | `129,886` | `121,123` | **0.887×** | 1.004× |
| `delaunay_n23` ($k=2$) | **`5,699.0`** | **`5,538`** | `147.2` (2.6%) | `1.14 s` | `6,113` | `5,617` | `5,532` | **0.932×** | 1.015× |
| `nlpkkt120` ($k=2$) | `75,189.8` | `73,175` | `1,196.3` (1.6%) | `1.76 s` | `73,939` | `60,566` | `58,560` | 1.017× | 1.241× |
| `soc-LiveJournal1` ($k=2$) | **`701,178.4`** | **`683,558`** | `14,693.7` (2.1%) | `5.52 s` | `907,248` | `694,900` | `688,002` | **0.773×** | 1.009× (2/5 seeds beat Quality) |
| **Geomean (6 SOTA)** | — | — | — | — | — | — | — | **0.851× (-14.9%)** | **1.014× (`0.974×` excl. 3D FEM)** |

*(Quality comparisons are apples-to-apples on identical hypergraphs and $\varepsilon = 0.05$; wall-clock times reflect 4× H200 NVL GPUs vs. 8-thread CPU baselines and should be interpreted as time-to-quality on their respective hardware platforms.)*

### 2.2 Controlled Strong Scaling & HBM Capacity (`np = 1, 2, 4` on `main` @ `5b59098`, `seed = 1`)

| Matrix ($k$) | Pins | `np=1` `ms_total` (`c / i / r`) | `np=2` `ms_total` (`c / i / r`) | `np=4` `ms_total` (`c / i / r`) | Total 1→4× | Coarsen 1→4× | Refine 1→4× | Peak HBM/GPU `np=1 → np=4` |
|---|---:|---|---|---|---:|---:|---:|---|
| `web-Google` ($k=16$) | `4.8M` | `2,524.0` (`229 / 757 / 1,529`) | `2,755.0` (`336 / 793 / 1,612`) | `2,574.1` (`319 / 731 / 1,506`) | `0.98×` | `0.72×` | `1.02×` | `156.6 → 52.5 MB` (**2.98×**) |
| `as-Skitter` ($k=2$) | `22.0M` | `3,547.9` (`1,022 / 703 / 1,796`) | `4,661.8` (`1,215 / 1,192 / 2,185`) | `3,773.0` (`755 / 1,188 / 1,794`) | `0.94×` | **`1.35×`** | `1.00×` | `1,251 → 462 MB` (**2.71×**) |
| `delaunay_n23` ($k=2$) | `50.3M` | `1,686.8` (`905 / 53 / 715`) | `1,526.2` (`668 / 57 / 663`) | **`1,127.4`** (`550 / 52 / 518`) | **`1.50×`** | **`1.65×`** | `1.38×` | `2,504 → 733 MB` (**3.42×**) |
| `soc-LiveJournal1` ($k=2$) | `68.0M` | `10,563.3` (`4,557 / 577 / 5,128`) | `8,124.3` (`3,864 / 406 / 3,765`) | **`5,610.4`** (`2,503 / 299 / 2,747`) | **`1.88×`** | **`1.82×`** | **`1.87×`** | `5,314 → 2,266 MB` (**2.35×**) |
| `nlpkkt120` ($k=2$) | `96.8M` | `3,461.4` (`1,477 / 101 / 1,864`) | `2,559.9` (`1,119 / 129 / 1,205`) | **`1,757.8`** (`638 / 117 / 999`) | **`1.97×`** | **`2.32×`** | **`1.87×`** | `2,898 → 893 MB` (**3.25×**) |
| `rmat23` (`--avg 80`, $k=2$) | `627.3M` | `57,433.2` (`33,384 / 4,559 / 18,430`) | `47,528.4` (`29,275 / 3,480 / 13,677`) | **`29,012.2`** (`16,730 / 2,682 / 8,992`) | **`1.98×`** | **`2.00×`** | **`2.05×`** | `37.1 → 13.9 GB` (**2.67×**) |
| **`sk-2005`** ($k=2$) | **`1,935M`** | `70,394.4` (`42,008 / 1,827 / 23,042`) | `50,343.4` (`33,456 / 1,763 / 11,850`) | **`34,219.1`** (`22,998 / 1,590 / 6,915`) | **`2.06×`** | **`1.83×`** | **`3.33×`** | **`45.6 → 12.8 GB` (`3.57×`)** |

- **Key scaling findings:** Above `~50M` pins, `main` achieves **`1.50×–2.06×`** end-to-end 1→4 GPU speedup (**47–51% parallel efficiency** on `68M–1.94B` pins), with **`1.82×–2.32×` coarsening speedup** (fixing the `0.99×` `rmat23` coarsening stall from earlier Report 22!), **`3.33×` refinement speedup** on `sk-2005`, and **`2.35×–3.57×` per-GPU HBM reduction**.
- **Scope boundary:** All measurements above are single-node (`4× H200 NVL`, NVLink). Physical 8-GPU single-node and multi-node InfiniBand runs have not been executed yet; multi-node two-tier (`node_comm` + `bridge_comm`) transport is verified in single-node emulated lanes (`test_device_comm_scalable`) and treated as architectural design + projection pending multi-node hardware access.

### 2.3 Billion-Pin Hypergraphs (`np=4`)

| Matrix ($k$, seed) | Vertices $n$ | Pins | `cut` / `km1` | `ms_total` | `ms_coarsen` | Peak HBM / GPU | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `sk-2005` ($k=2$, `s=1`) | `50.6M` | `1.94B` | **`34,071`** | `34.2 s` | `23.0 s` | `12.8 GB` | **-60% vs. prior** (`~85k`), beats Mt-KaHyPar (`~39.9k`); **`2.06×`** faster & **`3.57×`** less HBM than `np=1` |
| `kmer_V2a` ($k=64$, `s=1`) | `55.0M` | `116.9M` | **`740,656`** (`km1`) | `12.5 s` | `2.03 s` | `2.57 GB` | High-$k$ (`k=64`) multi-pocket FM + direct $k$-way |
| `GAP-twitter` ($k=2$, `s=1`) | `61.6M` | `1.46B` | **`1,902,786`** | `112.3 s` | `60.7 s` | `42.7 GB` | Replaced `3M–6.2M` non-deterministic lottery (`1.44M` on `np=3, s=42`) |
| `com-Friendster` ($k=2$, `s=42`) | `65.6M` | `3.60B` | **`12,457,106`** | `161.9 s` | `114.4 s` | `59.0 GB` | **`-37.7 s`** coarsening vs. `2048`-slot CTA (`11.90M` in `157.2 s` w/ `TOPNETS=0`) |

---

## 3. Regression & Determinism Test Suite (`CTest`)

Added multi-rank CTest coverage in `CMakeLists.txt` and `apps/eval_gpu.cpp`:
- `serial_check_dist_patoh`, `serial_selftest_wire`
- `gpu_self_check_np{1,2,3,4,8}` (automatic `SKIP_RETURN_CODE 77` when fewer distinct GPUs are present)
- `gpu_determinism_np{1,2,4,8}` — includes `test_coarsen_bitwise_determinism` verifying bit-for-bit identical `coarse_of`, `ncoarse`, `nnets`, and `pins` across repeated runs on `rmat14` and `hub1024`, plus `hub1024` `k=2,4` end-to-end repeatability.
- Verified on 4× H200 (`isarco1`): **9/9 runnable tests PASSED, 0 FAILED** (`np8` cleanly skipped).

---

## 4. Runtime Environment Controls

| Variable | Default | Purpose |
|---|---:|---|
| `DIST_PATOH_COARSEN_WNORM` | `1` | `1` = weight-normalized affinity `sc / (wr + wc)`; `0` = legacy raw `sc`. |
| `DIST_PATOH_COARSEN_TOP2` | `1` | `1` = retain secondary sink candidate (50% affinity floor) for `c_max` retry; `0` = single candidate. |
| `DIST_PATOH_COARSEN_EARLYSTOP` | `1` | `1` = skip coarsening Pass 2 when Passes 0–1 shrink `>= 40%`; `0` = always run 3 passes. |
| `DIST_PATOH_COARSEN_TOPNETS` | `1` | `1` = descending-`e_add` small-net ordering (`min_sort_deg=128` coarsen, `1` LP); `0` = uniform strided sampling. |
| `DIST_PATOH_LOC_FM` | `1` | `1` = enable GPU multi-pocket localized FM refiner; `0` = Jet-only refinement. |
| `DIST_PATOH_FRESHPART` | `1` | `1` = enable GPU `FRESHPart-lite` coarsest solver; `0` = legacy coarsest solver. |
| `DIST_PATOH_REFINE_TRACE` | unset | Emit per-level coarsest/refinement cut diagnostics to `stderr`. |
| `DIST_PATOH_MEM_TRACE` | unset | Emit per-level HBM stack diagnostics to `stderr`. |

---

## 5. Pruned / Rejected Experiments

To avoid heuristic debt, the following experiments were evaluated on 3–4 GPUs and removed from the codebase:
- **Mid-level community refresh (`MID_COMM`):** Regressed `sx-stackoverflow` by `+79.5%` (`429k -> 770k`) and hurt `kmer_V2a` because small-net (`<= 64`-pin) modularity misses mid-level `> 64`-pin hub structure.
- **`sc / wc` weight normalization (`WNORM=2`):** Regressed `GAP-twitter` (`4.50M` vs `1.65M`), `sk-2005` (`43.5k` vs `33.5k`), and `kmer_V2a`.
- **75/25 hybrid net sampling & per-vertex `(li, m)` hash tie-breaking inside `TOPNETS`:** Hybrid 75/25 regressed `com-Friendster` (`13.09M` vs `12.46M`), and per-vertex hash tie-breaking broke consistent neighbor sampling and regressed 9/11 graphs (`sx-stackoverflow` `747k`, `GAP-twitter` `2.62M`, `com-Friendster` `12.95M`).

# Billion-Pin Multi-GPU Profiling & Kernel Optimization Report (Batches A–C)

**Date:** 2026-12-21  
**Base Commit:** `5ee6dd9` (post-Report 24 `u12_bitmap` state)  
**Host:** `isarco01` (`4× NVIDIA H200 NVL`, `143,771 MiB` HBM3e/GPU, `4.8 TB/s`, `50 MiB` L2, `228 KiB` max SMEM/SM, NV6 full-mesh NVLink; `2× AMD EPYC 9135`, `754 GiB` host RAM)  
**Settings:** `np=4`, `k=2`, `--eps 0.05 --seed 1 --vcycles 12` (adaptive V-cycle loop). Real per-GPU VRAM peaks (`smi_max`) polled every `0.25 s` via `nvidia-smi`.

---

## 1. Executive Summary

End-to-end **Nsight Systems (`nsys`)**, **Nsight Compute (`ncu`)** (28 hardware-counter metrics on `sm_90`), and **`cuobjdump -res-usage`** (all 345 custom kernels) profiling on four billion-pin graphs (`MOLIERE_2016`, `GAP-urand`, `mycielskian20`, `sk-2005`) exposed five recurring GPU resource pathologies where top hotspots ran at **`0.0%–12.2%` DRAM throughput** and **`0.5%–6.2%` SM utilization**:

1. **`dev_block_find_seg` 256-pin tile stalls** (`193.9 GPU-s` on `MOLIERE_2016`, `155.5 GPU-s` on `GAP-urand`; `BARR = 25.5–50.0 cyc/issue`).
2. **SMEM hash-table overflow spinning, bank conflicts & low occupancy** in `k_lp_modularity_warp` (`127.4 GPU-s`, `414.5M` SMEM atomic bank conflicts, 50% dead warps) and `k_propose_root_{warp,cta}` (`123.8 GPU-s`).
3. **Coarsest-level diffusion global atomic collisions** (`k_diff_step_hubs` `48.0 GPU-s`, `DRAM = 0.8%`, `BARR = 162.1`: `1.71B` threads colliding on `841` vertices).
4. **`kJetMaxChunks` overflow (`9.56×` GPU skew) & `k_fill_ghost_slots` L2 thrashing** (`82.8 GPU-s` combined across `MOLIERE_2016` and `GAP-urand`).
5. **Allocator thrashing & unaggregated atomics / local-memory spills** (`107 GPU-s` `cudaMallocAsync` OS `munmap`/`mmap` stalls + `42 GPU-s` synchronous `cudaFree`, `131.1M` local-memory spill sectors in `k_remap_owned_small`, `559M` SMEM atomic bank conflicts in `k_frag_{count,pack}_owner`).

Across three incremental, A/B-tested optimization batches (**Batch A**, **Batch B**, **Batch C**) plus dead-code pruning:
- **End-to-end speedups vs. pre-Batch-A `main` (`5ee6dd9`):** **`2.62×`** on `MOLIERE_2016` (`202.2 s → 77.2 s`), **`2.66×`** on `mycielskian20` (`18.1 s → 6.81 s`), **`2.00×`** on `GAP-urand` (`298.9 s → 149.1 s`), **`1.84×`** on `sk-2005` (`113.0 s → 61.6 s`), **`1.54×`** on `soc-LiveJournal1` (`12.4 s → 8.04 s`), and **`1.50×`** on `nlpkkt120` (`2.76 s → 1.84 s`).
- **Peak VRAM / OOM safety:** Zero OOM; **lower peak `nvidia-smi` VRAM on 5/6 matrices** (`-0.9` to `-5.3 GiB`) and `30 GiB` headroom on `GAP-urand` (`113.8 / 143.8 GiB`).
- **Bitwise exactness:** **100% bit-for-bit identical `cut`, `km1`, `coarse_n`, and `part_hash`** on **6/6** benchmarked matrices, plus **51/51** unit tests and **12/12** determinism tests passing on 4 GPUs with `0` compiler warnings.

---

## 2. Baseline Profiling Findings (`nsys` + `ncu` + `cuobjdump`, Commit `5ee6dd9`)

| Matrix (Regime) | Vertices | Post-Sym Pins | Primary `nsys` / `ncu` Bottlenecks (4-GPU Sum) |
|---|---:|---:|---|
| `MOLIERE_2016` (hub-dominated, `99.9%` hub pins) | `30.2M` | `6.68B` | `k_accum_hub_sig_local` (`80.4 s`, `BARR=37.6`, `DRAM=4.1%`); `k_diff_step_hubs` (`48.0 s`, `DRAM=0.8%`, `BARR=162.1`); `k_jet_eval_gains_block` (`29.9 s`, **`9.56×` skew** from `kJetMaxChunks` overflow); `k_fill_ghost_slots` (`29.2 s`, `L1H=17.4%`); `k_hub_{local,apply}_anchors` (`48.3 s`); 6 hub-contraction `dev_block_find_seg` kernels (`33.8 s`); `k_hub_{count,pack}_send` (`17.4 s`, `SM=0.5–1.6%`, `LGT=6232`); `k_extract_hub_frag_pins` (`10.5 s`, `SM=1.8%`); `cudaMallocAsync`/`cudaFree` (`94.8 s` API) |
| `GAP-urand` (small-net-dominated, `100%` owned pins) | `134.2M` | `4.29B` | `k_lp_modularity_warp` (`127.4 s`, `414.5M` SMEM atomic bank conflicts, `OCC=39%`, `DRAM=1.9%`); `k_propose_root_{warp,cta}` (`123.8 s`, `OCC=35.8–39.5%`, no `sm_ovf` exit, `74.9 KB` SMEM); `k_count_owned_sig_pins` (`107.2 s`, `BARR=29.8`, `DRAM=2.1%`); `k_ovf2_{emit,reduce,count}` (`59.7 s`); `k_fill_ghost_slots` (`53.6 s`); `k_remap_pins_to_ext` (`31.3 s`, 27-step global bsearch); `k_pack_subset_pins_util` (`31.0 s`); `k_count/collect_small_ship` (`23.9 s`, `WEFF=6.5/32`); `k_remap_owned_small` (`13.8 s`, `STACK=256 B`, **`131.1M` local-mem sectors**) |
| `mycielskian20` (dense combinatorial hubs) | `786K` | `2.71B` | `ncu` confirmed `558.6M–559.0M` SMEM atomic bank conflicts in `k_frag_{count,pack}_owner`, `L_SCB=865–2488` in `k_extract_hub_frag_pins` and `k_hub_count_send`, `DRAM=0.0%` in `k_unsh_count_owner` |
| `sk-2005` (mixed web graph) | `50.6M` | `1.94B` | `ncu` confirmed `414.5M` SMEM atomic bank conflicts in `k_lp_modularity_warp`, `131.1M` local-memory spill sectors (`4.2 GB`) in `k_remap_owned_small`, `L_SCB=171.3` in `k_dedup_classify_owned` |

---

## 3. Implemented Optimizations (Batches A, B, and C)

| File (`src/gpu/`) | Batch | Changes Implemented | Bottleneck Addressed |
|---|:-:|---|---|
| [`device_comm_pool.cu`](../../src/gpu/device_comm_pool.cu), [`device_dist_graph.hpp`](../../src/gpu/device_dist_graph.hpp), [`device_dist_graph.cu`](../../src/gpu/device_dist_graph.cu) | A, C | Unified `DevBuf` onto `cudaMallocAsync`/`cudaFreeAsync` sharing CUDA's default `cudaMemPool` with `ScratchBuf` (retaining `dc->free_pool` slab reuse and OOM `trim_all_gpu_pools()`); raised `cudaMemPoolAttrReleaseThreshold` to `total_vram - max(4 GiB, total_vram / 8)` (`~125.8 GiB` on H200, overridable via `DIST_PATOH_MEMPOOL_MB`); updated `download_to_host` to download valid `owned_sig0/1` & `hub_sig0/1` independent of `has_ghosts`. | Eliminates `42.1 GPU-s` synchronous `cudaFree` stalls and `62–107 GPU-s` `cudaMallocAsync` OS `munmap`/`mmap` thrashing on every `cudaStreamSynchronize`; eliminates cross-pool fragmentation. |
| [`device_init_bisect.cu`](../../src/gpu/device_init_bisect.cu) | A, B | SMEM-privatized persistent-CTA kernels `k_diff_step_{hubs,owned}_smem` and `k_diff_init_deg_{hubs,owned}_smem` (`n <= kDiffSmemMaxN`); `4096`-pin tiled `k_diff_hub_local_sums_tiled` with warp-segmented reduction. | Eliminates `1.71B` global 64-bit atomic collisions on `841` vertices (`MOLIERE` init **`5.91×`**, `mycielskian20` init **`3.56×`**, `GAP-urand` init **`2.70×`**). |
| [`device_refine.cu`](../../src/gpu/device_refine.cu), [`device_refine_internal.cuh`](../../src/gpu/device_refine_internal.cuh) | A, B, C | Dynamically hoisted non-overflowing monster chunks inside `build_jet_deg_buckets_impl`; `4096`-pin tiled `k_accum_hub_sig_local`; 3-tier `k_count_owned_sig_pins` (block / warp / thread-per-net) + bucketed `k_build_owned_ext` & `device_cut_gpu`; fused `ScratchBuf<uint16_t> d_pk16` in `device_jet_refine` with `dev_accum_slot_gain<kPfanout, kUsePk16>` (`__ldg` + 4× unroll), skipping `k_fill_ghost_slots16` and `g0_flat`/`g1_flat` in JET (and skipping redundant refreshes when `round_moved == 0` or `part_is_best`); `uint16_t` `loc_sig_pk16`; block-reduced `k_sum_cut_owned_hubs`. | Eliminates `9.56×` monster skew & `10.3 s` NCCL stalls, eliminates `67.6 GPU-s` of `k_fill_ghost_slots16`, saves `2.1–3.3 GiB` VRAM (`mycielskian20` refine **`3.33×`**, `GAP-urand` refine **`1.97×`**, `sk-2005` refine **`1.92×`**). |
| [`device_coarsen.cu`](../../src/gpu/device_coarsen.cu) | A, B, C | Exact lower-bound L2-resident `uint32_t d_sink_key[loc]` (`30 MB`, packing `(!is_sink, min(wr, 32767), hr>>48)` with bottom 16 bits zeroed for `wr >= 32767`) + `16K`-pin tiled `k_hub_local_anchors_tiled` (pruning `>98%` of hub pins); `0.94 MB` L2-resident 1-bit `d_elig_bits` + `1K`-pin tiled `k_hub_apply_anchors`; warp/SMEM-aggregated `k_hub_{count,pack}_send`; volatile read-first + early `sm_ovf` exit in `k_propose_root_warp`; warp-shuffle reduction in `k_propose_root_cta` (`SHARED: 9232 → 1296 B`); warp-ballot `k_ovf2_emit_pins` + `sort_end_bit_hi32`. | Eliminates `48.3 GPU-s` of hub-anchor L2 thrashing (`MOLIERE` coarsen **`2.49×`**), global atomic storms in `k_hub_{count,pack}_send`, and Tier-1/2 overflow thrashing. |
| [`device_community.cu`](../../src/gpu/device_community.cu) | A, B, C | Zero-fill-overhead post-overflow 1024-bit Bloom filter in `k_lp_modularity_warp` (preserves exact `atomicCAS` insertion order during fill, builds `sm_bloom` once after `__any_sync` confirms all 256 slots are full, then runs 100% read-only Bloom + scan); `k_lp_compact_active` + lane-0 `cur_vol_val` broadcast; shared `SortedI32Buckets` in `k_remap_pins_to_ext` & `k_lp_modularity_warp`; bitmask + warp-ballot `k_count_small_ship` & `k_collect_small_ship_keys`; `4096`-pin tiled `k_pack_small_local_inc_keys`. | Cuts `127.4 GPU-s` `k_lp_modularity_warp` overflow probing & `414.5M` SMEM atomic bank conflicts on `GAP-urand` with **100% bitwise `part_hash` parity**. |
| [`device_contract.cu`](../../src/gpu/device_contract.cu) | A, B, C | Warp-per-net SMEM bitonic sort `k_remap_owned_small` with adaptive `P ∈ {2,4,8,16,32,64}` + shared `SortedI32Buckets` (`STACK: 256 → 0 B`, `REG: 32 → 28`); `1024`-pin tiled `k_frag_pack_owner` & per-hub-reserved `k_unsh_pack_owner` (zero per-pin atomics); warp-aggregated `k_extract_hub_frag_pins` & `k_frag_count_owner`; `O(n_hubs)` `k_unsh_count_owner`; skip `k_unsh_pack_owner` when `tot_usend == 0`; `4096`-pin tiled `k_map_hub_pins` & `k_copy_span_pins`. | Eliminates `131.1M` local-memory spill sectors (`4.2 GB`), `559M` SMEM atomic bank conflicts, and `dev_block_find_seg` stalls. |
| [`device_util.cuh`](../../src/gpu/device_util.cuh), [`device_util.cu`](../../src/gpu/device_util.cu) | A, B, C | Centralized adaptive `SortedI32Buckets` (`64K / 256K / 1M` buckets, `<= 4 MB` L2-resident) wired into `k_lookup_sorted_i32_util`, `k_build_owned_ext`, `k_remap_pins_to_ext`, `k_lp_modularity_warp`, `k_remap_owned_small`, and `k_count_owned_sig_pins`; `O(1)` `k_mark_u64_hi32_runs_util` + `k_emit_u64_hi32_ptr_util` (drops `d_rsz`); `4096`-pin tiled `k_pack_subset_pins_util`. | Cuts 27-step global binary searches on `100M`-element arrays to `~6` L2-hit steps; removes mega-hub linear scan (`115.5 ms`) and saves `~6.8 GiB` temporary VRAM on `MOLIERE_2016`. |
| [`device_dedup.cu`](../../src/gpu/device_dedup.cu) | A | Warp-aggregated `k_dedup_classify_owned`. | Reduces global atomic contention in dedup (`L_SCB = 171.3`). |

---

## 4. Complete A/B Benchmark Results (`4× H200 NVL`, `np=4`, `k=2`, `seed=1`, `--vcycles 12`)

Every `base` row below is the exact pre-Batch-A codebase at commit **`5ee6dd9`** (Report 24 final `u12_bitmap`). Baselines were saved once and reused without unnecessary re-execution.

| Matrix | Pins / Vertices | Variant | `ms_total` | `ms_coarsen` | `ms_init` | `ms_refine` | Speedup vs `5ee6dd9` | `smi_max` (MiB) `[g0,g1,g2,g3]` | `cut` | `part_hash` | Parity / OOM |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **MOLIERE_2016** | `6.68B / 30.2M` | `base` (`5ee6dd9`) | `202,237.7` | `115,669.6` | `48,799.8` | `27,592.6` | `1.00×` | `132,301` `[132k,112k,103k,106k]` | `27,636,459` | `6d317bebd83ca846` | baseline |
| | | `batchA` | `142,443.1` | `83,149.7` | `21,643.3` | `28,809.6` | `1.42×` | `131,933` `[132k,105k,97k,103k]` | `27,636,459` | `6d317bebd83ca846` | Bitwise / OK |
| | | `batchAB` | `130,292.7` | `91,508.6` | `10,267.7` | `18,371.9` | `1.55×` | `125,377` `[125k,107k,100k,107k]` | `27,636,459` | `6d317bebd83ca846` | Bitwise / OK |
| | | **`batchC`** | **`77,158.8`** | **`46,477.8`** | **`8,257.6`** | **`17,381.8`** | **`2.62×`** | **`126,991`** `[127k,106k,110k,101k]` (**`-5.3 GiB`**) | **`27,636,459`** | `6d317bebd83ca846` | **Bitwise / OK** |
| **mycielskian20** | `2.71B / 786K` | `base` (`5ee6dd9`) | `18,091.8` | `10,378.9` | `989.9` | `5,765.8` | `1.00×` | `30,675` `[25k,30k,30k,31k]` | `375,603` | `0ea25f1d7ca43764` | baseline |
| | | `batchA` | `11,637.4` | `4,796.8` | `506.5` | `5,564.1` | `1.55×` | `33,681` `[33k,33k,33k,34k]` | `375,603` | `0ea25f1d7ca43764` | Bitwise / OK |
| | | `batchAB` | `9,021.0` | `4,982.2` | `420.5` | `3,147.1` | `2.01×` | `33,681` `[33k,33k,33k,34k]` | `375,603` | `0ea25f1d7ca43764` | Bitwise / OK |
| | | **`batchC`** | **`6,807.7`** | **`4,058.0`** | **`278.0`** | **`1,732.0`** | **`2.66×`** | **`29,711`** `[27k,29k,29k,30k]` (**`-1.0 GiB`**) | **`375,603`** | `0ea25f1d7ca43764` | **Bitwise / OK** |
| **GAP-urand** | `4.29B / 134.2M` | `base` (`5ee6dd9`)* | `298,864.0` | `195,034.0` | `37,336.0` | `56,800.0` | `1.00×` | `105,859` `[106k,83k,78k,72k]` | `130,972,177` | `24c3039418d395c3` | baseline |
| | | `batchA` | `247,099.2` | `168,058.5` | `23,362.7` | `48,793.1` | `1.21×` | `111,535` `[112k,86k,75k,74k]` | `130,972,177` | `24c3039418d395c3` | Bitwise / OK |
| | | `batchAB` | `219,406.5` | `154,783.8` | `15,337.1` | `42,252.0` | `1.36×` | `100,651` `[101k,81k,75k,74k]` | `130,972,177` | `24c3039418d395c3` | Bitwise / OK |
| | | **`batchC`** | **`149,106.4`** | **`101,942.7`** | **`13,638.3`** | **`28,703.2`** | **`2.00×`** | **`113,775`** `[114k,86k,79k,73k]` (`30 GiB` free) | **`130,972,177`** | `24c3039418d395c3` | **Bitwise / OK** |
| **sk-2005** | `1.94B / 50.6M` | `base` (`5ee6dd9`) | `112,987.1` | `72,651.7` | `474.1` | `32,472.1` | `1.00×` | `29,069` `[29k,29k,29k,28k]` | `23,122` | `2d26b64723eb11c6` | baseline |
| | | `batchAB` | `88,020.5` | `55,649.7` | `468.6` | `26,793.3` | `1.28×` | `35,845` `[36k,33k,33k,33k]` | `23,122` | `2d26b64723eb11c6` | Bitwise / OK |
| | | **`batchC`** | **`61,550.5`** | **`38,830.6`** | **`467.3`** | **`16,922.0`** | **`1.84×`** | **`27,569`** `[28k,28k,27k,27k]` (**`-1.5 GiB`**) | **`23,122`** | `2d26b64723eb11c6` | **Bitwise / OK** |
| **soc-LiveJournal1** | `68.0M / 4.85M` | `base` (`5ee6dd9`) | `12,377.0` | `4,476.7` | `214.8` | `6,937.7` | `1.00×` | `6,021` `[5.6k,5.5k,5.8k,6.0k]` | `647,365` | `8685556776273d75` | baseline |
| | | **`batchC`** | **`8,039.6`** | **`2,705.1`** | **`172.3`** | **`4,617.7`** | **`1.54×`** | **`4,975`** `[4.7k,4.7k,4.8k,5.0k]` (**`-1.0 GiB`**) | **`647,365`** | `8685556776273d75` | **Bitwise / OK** |
| **nlpkkt120** | `96.8M / 3.54M` | `base` (`5ee6dd9`) | `2,764.2` | `887.9` | `79.8` | `1,604.9` | `1.00×` | `4,491` `[4.5k,4.4k,4.5k,4.4k]` | `72,479` | `808c5e630f193410` | baseline |
| | | **`batchC`** | **`1,838.7`** | **`761.1`** | **`70.7`** | **`889.5`** | **`1.50×`** | **`3,567`** `[3.5k,3.6k,3.5k,3.6k]` (**`-0.9 GiB`**) | **`72,479`** | `808c5e630f193410` | **Bitwise / OK** |

\*`GAP-urand` `base` uses the exact `u12_bitmap` (`5ee6dd9`) measurement from [Report 24](24-vram-spikes-and-billion-pin-upgrades.md) (`298.9 s`, `105.9 GiB`), not the older pre-U1/U2 `344.9 s` baseline. Note also that Batch C's incremental speedup over `batchAB` alone is **`1.69×`** on `MOLIERE_2016` (`130.3 s → 77.2 s`), **`1.47×`** on `GAP-urand` (`219.4 s → 149.1 s`), **`1.43×`** on `sk-2005` (`88.0 s → 61.6 s`), and **`1.33×`** on `mycielskian20` (`9.02 s → 6.81 s`).

---

## 5. Critical Engineering Gotchas Caught During A/B Audits

1. **`cudaMemPoolAttrReleaseThreshold` compares against *total reserved*, not *free* bytes:** Moving `DevBuf` (`~95 GiB` live on `MOLIERE_2016`) into CUDA's default `cudaMemPool` with a `24–48 GiB` threshold caused CUDA to `munmap` all cached slabs on every `cudaStreamSynchronize` (`+107 GPU-s` of `cudaMallocAsync` stalls). Raising the threshold to `total_vram - max(4 GiB, total_vram / 8)` (`~125.8 GiB` on H200, with OOM `trim_all_gpu_pools()` fallback) dropped `MOLIERE_2016` from `157.4 s → 77.2 s` and `GAP-urand` from `228.6 s → 149.1 s`.
2. **SMEM race in `k_pack_small_local_inc_keys` (`device_community.cu`):** Checking `if (sm_cnt == 0) return;` raced with `tid == 0` resetting `sm_cnt = 0`; fixed by caching `const int tile_cnt = sm_cnt;` before `__syncthreads()` and guarding `if (eb >= ee) continue;`.
3. **Bitwise-exact LP Bloom filter (`device_community.cu`):** Inserting Bloom updates inside the `old == -1` fill loop changed warp `atomicCAS` race order on `>256`-community vertices (`soc-LiveJournal1` `+1.5%`, `sk-2005` `-11.7%`). Leaving the fill loop completely untouched and building `sm_bloom` only after `__any_sync(0xffffffffu, lane_ovf)` confirms all 256 slots are permanently full preserved **100% bitwise `part_hash` parity** across all 6 graphs.
4. **Exact lower-bound key packing in `dev_pack_anchor_key` (`device_coarsen.cu`):** Zeroing the bottom 16 hash-prefix bits whenever `wr >= 32767` guarantees `key(r) > key(a1) => a1 strictly better than r` for all 32-bit vertex weights with zero false prunes.
5. **Host oracle `hub_sig0/1` download (`device_dist_graph.cu`):** Updated `download_to_host` to download populated `owned_sig0/1` and `hub_sig0/1` independent of `has_ghosts` so host-side connectivity verification passes while JET skips `g0_flat`/`g1_flat`.
6. **Three microarchitectural regressions caught by `nsys`:** Restored Hopper default SMEM/L1 carveout and direct `atomicCAS` in `k_propose_root_cta` (`551 → 390 ms`); switched `k_remap_owned_small` from fixed `P=32` to adaptive `P ∈ {2,4,8,16,32,64}` (`98.9 → 66.5 ms`); tuned `k_hub_apply_anchors` to `1024`-pin tiles with `0.94 MB` L2 `d_elig_bits`.

---

## 6. Dead Code Pruned & Final Verification

### Dead Code Pruned
- **`src/gpu/device_init_bisect.cu`:** Removed superseded `k_diff_hub_local_sums` (replaced by `k_diff_hub_local_sums_tiled`).
- **`src/gpu/device_refine.cu`:** Removed unused helper `dev_warp_accum_bin_votes`.
- **`src/gpu/device_contract.cu`:** Removed superseded `k_unsh_count_owner_nosmem` (replaced by `k_unsh_count_owner_by_hub_nosmem`).
- **`src/gpu/device_coarsen_internal.cuh`:** Removed dead template `dev_lookup_attr` (0 remaining callers; replaced by `dev_lookup_attr_bkt` in `src/gpu/device_util.cuh`).
- **16 unused `using detail::...;` imports removed:**
  - `src/gpu/device_community.cu`: `dev_block_find_seg`, `dev_lower_bound_i32`, `dev_lookup_attr`, `dev_vtx_to_ext`, `kInvalidKey`.
  - `src/gpu/device_refine_fm.cu`: `build_jet_deg_buckets`, `JetDegBuckets`.
  - `src/gpu/device_refine_fm_kway.cu`: `cub_sort_pairs_u64_i32`, `cub_sort_u64_endbit`, `cub_sort_unique_u64`, `dev_block_find_seg`, `fill_const_i32`, `kDefaultGhostBins`, `sort_end_bit_hi32`.
  - `src/gpu/device_refine_kway.cu`: `dev_bucket_for_loss`, `dev_mix64`.
- **`src/gpu/device_comm_pool.cu`:** Updated stale `cudaMalloc(` OOM stderr messages to `cudaMallocAsync(`.

*(Live multi-node and small-graph fallback paths—such as `nranks > max_smem_ranks()` `*_nosmem` kernels, `n > kDiffSmemMaxN`, `tot_hp < 65536` `k_hub_local_anchors`, and `cap > 254` `uint32_t` `loc_sig_pk` for pocket FM—were audited and intentionally retained.)*

### Final Build & Test Verification (`isarco01`, `4× H200`)
- **Build:** `cmake --build build -j 16` — clean build across all targets (`score_part`, `dist_patoh_gpu_core`, `eval_gpu`, `test_gpu`), **`0` warnings**.
- **Register/Stack Audit (`cuobjdump -res-usage`):** `0 B` `STACK` and `0 B` `LOCAL` across all modified hot kernels.
- **4-GPU Unit Suite (`test_gpu --test`):** **51 PASS / 0 FAIL**.
- **4-GPU Determinism Suite (`test_gpu --determinism`):** **12 PASS / 0 FAIL**.

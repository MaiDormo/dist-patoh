# Billion-pin profiling and kernel optimizations (batches A-C)

Profiling and optimization pass on `isarco01` (4x NVIDIA H200 NVL, 143,771 MiB HBM3e, 50 MiB L2, 2x EPYC 9135, 754 GiB RAM) starting from commit `5ee6dd9` (`u12_bitmap`). All runs used `np=4`, `k=2`, `--eps 0.05 --seed 1 --vcycles 12`, with `nvidia-smi` polled every 0.25 s.

## What `nsys`, `ncu`, and `cuobjdump` showed

Profiling `MOLIERE_2016`, `GAP-urand`, `mycielskian20`, and `sk-2005` (with 28 `ncu` metrics on `sm_90` and `cuobjdump -res-usage` across all 345 kernels) pointed to five bottlenecks where top kernels ran at 0.0-12.2% DRAM throughput and 0.5-6.2% SM utilization:

1. **`dev_block_find_seg` stalls on 256-pin tiles:** `193.9 GPU-s` on `MOLIERE_2016` and `155.5 GPU-s` on `GAP-urand` (`BARR=25.5-50.0` cycles/issue).
2. **SMEM hash overflow and bank conflicts:** `k_lp_modularity_warp` spent `127.4 GPU-s` with 414.5M SMEM atomic bank conflicts; `k_propose_root_{warp,cta}` spent `123.8 GPU-s` at 35.8-39.5% occupancy without an early overflow exit.
3. **Coarsest diffusion atomics:** `k_diff_step_hubs` spent `48.0 GPU-s` (`DRAM=0.8%`, `BARR=162.1`) because 1.71B threads collided on 841 vertices.
4. **Jet chunk skew and ghost-slot L2 thrashing:** `k_jet_eval_gains_block` showed 9.56x GPU skew from `kJetMaxChunks` overflow (`29.9 s` on `MOLIERE_2016`), and `k_fill_ghost_slots` spent `82.8 GPU-s` combined across `MOLIERE_2016` and `GAP-urand`.
5. **Allocator churn and spills:** `cudaMallocAsync` triggered 107 GPU-s of OS `munmap`/`mmap` stalls plus 42 GPU-s of synchronous `cudaFree`; `k_remap_owned_small` spilled 131.1M local-memory sectors (`STACK=256 B`); `k_frag_{count,pack}_owner` hit 559M SMEM atomic bank conflicts.

## Changes across batches A, B, and C

- **Unified CUDA mempool (`device_comm_pool.cu`, `device_dist_graph.{hpp,cu}`):** Moved `DevBuf` onto `cudaMallocAsync`/`cudaFreeAsync` sharing the default `cudaMemPool` with `ScratchBuf`, kept slab reuse and OOM trimming, and raised `cudaMemPoolAttrReleaseThreshold` to `total_vram - max(4 GiB, total_vram / 8)` (~125.8 GiB on H200, overridable via `DIST_PATOH_MEMPOOL_MB`).
- **Coarsest diffusion (`device_init_bisect.cu`):** Added SMEM-privatized persistent-CTA kernels (`k_diff_step_{hubs,owned}_smem`, `k_diff_init_deg_{hubs,owned}_smem`) and 4096-pin tiled `k_diff_hub_local_sums_tiled`. Init sped up 5.91x on `MOLIERE_2016`, 3.56x on `mycielskian20`, and 2.70x on `GAP-urand`.
- **Refinement (`device_refine.cu`, `device_refine_internal.cuh`):** Hoisted non-overflowing monster chunks in `build_jet_deg_buckets_impl`, tiled `k_accum_hub_sig_local` to 4096 pins, split `k_count_owned_sig_pins` into block/warp/thread tiers, and fused packed `uint16_t` signatures (`loc_sig_pk16`) directly into Jet gain accumulation (skipping `k_fill_ghost_slots16` and `g0_flat`/`g1_flat` in Jet). Refine sped up 3.33x on `mycielskian20`, 1.97x on `GAP-urand`, and 1.92x on `sk-2005`.
- **Coarsening (`device_coarsen.cu`):** Added an L2-resident `uint32_t` lower-bound anchor key (`d_sink_key`) plus 16K-pin tiled `k_hub_local_anchors_tiled` (pruning >98% of hub pins), 1-bit `d_elig_bits` with 1K-pin tiled `k_hub_apply_anchors`, warp/SMEM-aggregated `k_hub_{count,pack}_send`, early `sm_ovf` exit in `k_propose_root_warp`, warp-shuffle reduction in `k_propose_root_cta` (`SHARED: 9232 -> 1296 B`), and warp-ballot `k_ovf2_emit_pins`.
- **Community LP (`device_community.cu`):** Added a post-overflow 1024-bit Bloom filter in `k_lp_modularity_warp` (built only after all 256 slots are full, leaving fill order untouched for exact parity), compacted active vertices, shared `SortedI32Buckets`, and bitmask/ballot `k_count_small_ship`/`k_collect_small_ship_keys`.
- **Contraction and utils (`device_contract.cu`, `device_util.{cuh,cu}`, `device_dedup.cu`):** Replaced `k_remap_owned_small` with warp-per-net SMEM bitonic sort (`STACK: 256 -> 0 B`, `REG: 32 -> 28`, adaptive `P` in `{2,4,8,16,32,64}`), tiled `k_frag_pack_owner` and `k_unsh_pack_owner`, centralized L2-resident `SortedI32Buckets` (64K/256K/1M buckets, <= 4 MB), replaced mega-hub linear scans with `O(1)` `k_mark_u64_hi32_runs_util`, and warp-aggregated `k_dedup_classify_owned`.

## A/B results (4x H200 NVL, `np=4`, `k=2`, `seed=1`, `--vcycles 12`)

Every run matched the baseline `cut` and `part_hash` bit-for-bit.

| Matrix | Pins / verts | Variant | ms_total | ms_coarsen | ms_init | ms_refine | Speedup | smi_max (MiB) | Cut | Hash |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MOLIERE_2016` | 6.68B / 30.2M | `base` (`5ee6dd9`) | 202,237.7 | 115,669.6 | 48,799.8 | 27,592.6 | 1.00x | 132,301 | 27,636,459 | `6d317bebd83ca846` |
| | | `batchA` | 142,443.1 | 83,149.7 | 21,643.3 | 28,809.6 | 1.42x | 131,933 | 27,636,459 | `6d317bebd83ca846` |
| | | `batchAB` | 130,292.7 | 91,508.6 | 10,267.7 | 18,371.9 | 1.55x | 125,377 | 27,636,459 | `6d317bebd83ca846` |
| | | `batchC` | 77,158.8 | 46,477.8 | 8,257.6 | 17,381.8 | 2.62x | 126,991 | 27,636,459 | `6d317bebd83ca846` |
| `mycielskian20` | 2.71B / 786K | `base` (`5ee6dd9`) | 18,091.8 | 10,378.9 | 989.9 | 5,765.8 | 1.00x | 30,675 | 375,603 | `0ea25f1d7ca43764` |
| | | `batchA` | 11,637.4 | 4,796.8 | 506.5 | 5,564.1 | 1.55x | 33,681 | 375,603 | `0ea25f1d7ca43764` |
| | | `batchAB` | 9,021.0 | 4,982.2 | 420.5 | 3,147.1 | 2.01x | 33,681 | 375,603 | `0ea25f1d7ca43764` |
| | | `batchC` | 6,807.7 | 4,058.0 | 278.0 | 1,732.0 | 2.66x | 29,711 | 375,603 | `0ea25f1d7ca43764` |
| `GAP-urand` | 4.29B / 134.2M | `base` (`5ee6dd9`)* | 298,864.0 | 195,034.0 | 37,336.0 | 56,800.0 | 1.00x | 105,859 | 130,972,177 | `24c3039418d395c3` |
| | | `batchA` | 247,099.2 | 168,058.5 | 23,362.7 | 48,793.1 | 1.21x | 111,535 | 130,972,177 | `24c3039418d395c3` |
| | | `batchAB` | 219,406.5 | 154,783.8 | 15,337.1 | 42,252.0 | 1.36x | 100,651 | 130,972,177 | `24c3039418d395c3` |
| | | `batchC` | 149,106.4 | 101,942.7 | 13,638.3 | 28,703.2 | 2.00x | 113,775 | 130,972,177 | `24c3039418d395c3` |
| `sk-2005` | 1.94B / 50.6M | `base` (`5ee6dd9`) | 112,987.1 | 72,651.7 | 474.1 | 32,472.1 | 1.00x | 29,069 | 23,122 | `2d26b64723eb11c6` |
| | | `batchAB` | 88,020.5 | 55,649.7 | 468.6 | 26,793.3 | 1.28x | 35,845 | 23,122 | `2d26b64723eb11c6` |
| | | `batchC` | 61,550.5 | 38,830.6 | 467.3 | 16,922.0 | 1.84x | 27,569 | 23,122 | `2d26b64723eb11c6` |
| `soc-LiveJournal1` | 68.0M / 4.85M | `base` (`5ee6dd9`) | 12,377.0 | 4,476.7 | 214.8 | 6,937.7 | 1.00x | 6,021 | 647,365 | `8685556776273d75` |
| | | `batchC` | 8,039.6 | 2,705.1 | 172.3 | 4,617.7 | 1.54x | 4,975 | 647,365 | `8685556776273d75` |
| `nlpkkt120` | 96.8M / 3.54M | `base` (`5ee6dd9`) | 2,764.2 | 887.9 | 79.8 | 1,604.9 | 1.00x | 4,491 | 72,479 | `808c5e630f193410` |
| | | `batchC` | 1,838.7 | 761.1 | 70.7 | 889.5 | 1.50x | 3,567 | 72,479 | `808c5e630f193410` |

*`GAP-urand` `base` is the `u12_bitmap` run from [`billion-pin-vram-and-mpi-fixes.md`](billion-pin-vram-and-mpi-fixes.md). Peak `nvidia-smi` VRAM dropped on 5/6 graphs (-0.9 to -5.3 GiB), leaving 30 GiB free on `GAP-urand` (`113.8 / 143.8 GiB`).

## Subtle bugs caught along the way

- **`cudaMemPoolAttrReleaseThreshold` checks total reserved bytes, not free bytes.** A 24-48 GiB threshold caused CUDA to `munmap` slabs on every sync once live allocations hit ~95 GiB on `MOLIERE_2016`. Raising it to `total_vram - max(4 GiB, total_vram / 8)` dropped `MOLIERE_2016` from `157.4 s` to `77.2 s` and `GAP-urand` from `228.6 s` to `149.1 s`.
- **SMEM race in `k_pack_small_local_inc_keys`:** Reading `sm_cnt == 0` raced with thread 0 resetting it; fixed by caching `const int tile_cnt = sm_cnt;` before `__syncthreads()`.
- **LP Bloom parity:** Updating the Bloom filter during the `old == -1` fill loop changed warp `atomicCAS` order on high-degree vertices. Building `sm_bloom` only after `__any_sync` confirms all 256 slots are full kept exact `part_hash` parity across all 6 graphs.
- **Anchor key lower bound:** Zeroing the bottom 16 hash-prefix bits whenever `wr >= 32767` guarantees no false prunes for any 32-bit vertex weight.
- **Host oracle download:** Updated `download_to_host` so `owned_sig0/1` and `hub_sig0/1` download even when `has_ghosts` is false.
- **Three small regressions caught in `nsys`:** Kept default Hopper SMEM/L1 carveout and direct `atomicCAS` in `k_propose_root_cta` (`551 -> 390 ms`), switched `k_remap_owned_small` to adaptive `P` (`98.9 -> 66.5 ms`), and tuned `k_hub_apply_anchors` to 1024-pin tiles.

## Cleanup and verification

Removed superseded kernels (`k_diff_hub_local_sums`, `dev_warp_accum_bin_votes`, `k_unsh_count_owner_nosmem`, `dev_lookup_attr`) and 16 unused `using detail::...;` imports across `device_community.cu`, `device_refine_fm.cu`, `device_refine_fm_kway.cu`, and `device_refine_kway.cu`. Updated stale `cudaMalloc(` error strings in `device_comm_pool.cu`.

On `isarco01` (4x H200): clean build (0 warnings), `0 B` `STACK`/`LOCAL` across all hot kernels via `cuobjdump -res-usage`, `test_gpu --test` 51/51 passed, `test_gpu --determinism` 12/12 passed.

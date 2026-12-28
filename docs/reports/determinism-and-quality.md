# Coarsening determinism, localized FM, and billion-pin scaling

Summary of the quality, determinism, and scaling changes verified on `isarco1` (4x NVIDIA H200 NVL, commit `5b59098`). Note that later adaptive V-cycle runs on `d79b8af` superseded the `--vcycles 2` headline numbers here; see [`docs/BENCHMARKS.md`](../BENCHMARKS.md) for the latest suite.

## What changed

- **Denser uncoarsening stack (`device_vcycle.cu`):** Lowered the vertex stride used to decide which coarse frames to keep (1.75-2.5 based on graph byte footprint) and relaxed the `nnets > 3M` cap on intermediate frames so power-law hierarchies (`GAP-twitter`, `sk-2005`, `com-Friendster`) refine across more intermediate levels instead of jumping 50x-4,000x at once.
- **Multi-pocket localized FM (`device_refine_fm.{cu,hpp}`):** Extracts active boundary vertices into disjoint bounded pockets (<= 255 vertices), runs parallel localized FM with live gain updates and prefix-best rollback, and scales to k <= 64. Controlled via `DIST_PATOH_LOC_FM` (default 1).
- **Coarsest solver (`device_init_bisect.cu`, `device_coarsest_gpu.cu`):** Expanded `run_spectral_bisect_gpu` from 5 to 17 balance-feasible cut fractions, and added GPU `FRESHPart-lite` (`DIST_PATOH_FRESHPART`, default 1 — subsequently removed in `5ca1619` after adaptive V-cycle ablation; see [`freshpart-ablation.md`](freshpart-ablation.md)).
- **Bitwise-deterministic coarsening (`device_coarsen.cu`, `device_community.cu`):** Fixed six arrival-order races:
  1. Hub-anchor fallback now uses 64-bit `atomicMax` on `(norm_score_u32 << 32) | (~target_id)` instead of racy `atomicCAS`.
  2. Multi-way sink arbitration uses a 2-pass stable radix sort breaking ties by source vertex ID.
  3. Isolated-vertex fallback (`k_pair_iso_local`) sorts by `(comm_id, weight, li)` with bounded `group_sz <= 8`.
  4. Canonical sorting of local/shipped small nets and root member lists.
  5. Pair-symmetric tie-breaking (`hash(min(r, t), max(r, t))`) instead of target-only hashing.
  6. Exact sort-and-reduce overflow (`k_ovf2_*`) when a root overflows both warp and CTA hash tables.
- **Coarsening quality and CTA hash sizing:** Added weight-normalized heavy-edge affinity (`score / (wr + wc)` via `__uint128_t`), top-2 sink retry (50% affinity floor), pass-2 early stop when passes 0-1 contract >= 40%, and descending-`e_add` small-net ordering (`min_sort_deg=128` during coarsening, `1` in LP). Upgraded `k_propose_root_cta` to 4096 slots (`64 KiB` dynamic shared memory, `2048` fallback), routed unconstrained `deg > 96` roots straight to CTA, and warp-parallelized `k_ovf2_reduce_roots`. On `com-Friendster` (3.60B pins, `np=4`), `ms_coarsen` dropped from `152.1 s` to `114.4 s` with identical `coarse_n=728` and `cut=12,457,106`.

## Results on 4x H200 NVL (`5b59098`, `--eps 0.05 --vcycles 2`)

GPU runs used a single 4x H200 NVL node (`OMP_NUM_THREADS=1`, `NCCL_IB_DISABLE=1`, `NCCL_NET_GDR_DISABLE=1`). Baselines (Zoltan PHG `np=4` and Mt-KaHyPar 8 threads) were scored with `score_part`.

### 5-seed cut quality (`np=4`, seeds 1-5)

| Matrix (k) | Mean cut | Best | Std (CV) | Avg ms_total | Zoltan (np=4) | MtK-D (8t) | MtK-Q (8t) | vs. Zoltan | vs. MtK-D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `web-Google` (2) | 5,463.0 | 4,812 | 337.2 (6.2%) | 1.36 s | 6,431 | 6,547 | 4,884 | 0.849x | 0.834x |
| `web-Google` (16, km1) | 23,517.0 | 23,190 | 317.7 (1.4%) | 2.56 s | 34,234 | 23,020 | 21,679 | 0.687x | 1.022x |
| `as-Skitter` (2) | 130,380.2 | 125,089 | 3,046.6 (2.3%) | 3.69 s | 147,037 | 129,886 | 121,123 | 0.887x | 1.004x |
| `delaunay_n23` (2) | 5,699.0 | 5,538 | 147.2 (2.6%) | 1.14 s | 6,113 | 5,617 | 5,532 | 0.932x | 1.015x |
| `nlpkkt120` (2) | 75,189.8 | 73,175 | 1,196.3 (1.6%) | 1.76 s | 73,939 | 60,566 | 58,560 | 1.017x | 1.241x |
| `soc-LiveJournal1` (2) | 701,178.4 | 683,558 | 14,693.7 (2.1%) | 5.52 s | 907,248 | 694,900 | 688,002 | 0.773x | 1.009x |
| Geomean (all 6) | - | - | - | - | - | - | - | 0.851x (-14.9%) | 1.014x (0.974x excl. `nlpkkt120`) |

### Strong scaling (`np=1, 2, 4`, seed 1)

| Matrix (k) | Pins | np=1 ms (c/i/r) | np=2 ms (c/i/r) | np=4 ms (c/i/r) | Total 1->4 | Coarsen | Refine | Peak HBM/GPU 1->4 |
|---|---:|---|---|---|---:|---:|---:|---:|
| `web-Google` (16) | 4.8M | 2,524.0 (229/757/1,529) | 2,755.0 (336/793/1,612) | 2,574.1 (319/731/1,506) | 0.98x | 0.72x | 1.02x | 156.6 -> 52.5 MB (2.98x) |
| `as-Skitter` (2) | 22.0M | 3,547.9 (1,022/703/1,796) | 4,661.8 (1,215/1,192/2,185) | 3,773.0 (755/1,188/1,794) | 0.94x | 1.35x | 1.00x | 1,251 -> 462 MB (2.71x) |
| `delaunay_n23` (2) | 50.3M | 1,686.8 (905/53/715) | 1,526.2 (668/57/663) | 1,127.4 (550/52/518) | 1.50x | 1.65x | 1.38x | 2,504 -> 733 MB (3.42x) |
| `soc-LiveJournal1` (2) | 68.0M | 10,563.3 (4,557/577/5,128) | 8,124.3 (3,864/406/3,765) | 5,610.4 (2,503/299/2,747) | 1.88x | 1.82x | 1.87x | 5,314 -> 2,266 MB (2.35x) |
| `nlpkkt120` (2) | 96.8M | 3,461.4 (1,477/101/1,864) | 2,559.9 (1,119/129/1,205) | 1,757.8 (638/117/999) | 1.97x | 2.32x | 1.87x | 2,898 -> 893 MB (3.25x) |
| `rmat23` avg 80 (2) | 627.3M | 57,433.2 (33,384/4,559/18,430) | 47,528.4 (29,275/3,480/13,677) | 29,012.2 (16,730/2,682/8,992) | 1.98x | 2.00x | 2.05x | 37.1 -> 13.9 GB (2.67x) |
| `sk-2005` (2) | 1.94B | 70,394.4 (42,008/1,827/23,042) | 50,343.4 (33,456/1,763/11,850) | 34,219.1 (22,998/1,590/6,915) | 2.06x | 1.83x | 3.33x | 45.6 -> 12.8 GB (3.57x) |

Above ~50M pins, 1->4 GPU scaling reached 1.50x-2.06x end-to-end (47-51% efficiency at 68M-1.94B pins) with 2.35x-3.57x lower HBM per GPU. The `rmat23` coarsening stall from earlier runs disappeared (2.00x coarsen speedup). Multi-node InfiniBand and physical 8-GPU runs are not yet executed; two-tier transport is tested in single-node emulated lanes.

### Billion-pin and high-k runs (`np=4`)

| Matrix (k, seed) | Vertices | Pins | Cut / km1 | ms_total | ms_coarsen | Peak HBM/GPU |
|---|---:|---:|---:|---:|---:|---:|
| `sk-2005` (2, s=1) | 50.6M | 1.94B | 34,071 | 34.2 s | 23.0 s | 12.8 GB |
| `kmer_V2a` (64, s=1) | 55.0M | 116.9M | 740,656 (km1) | 12.5 s | 2.03 s | 2.57 GB |
| `GAP-twitter` (2, s=1) | 61.6M | 1.46B | 1,902,786 | 112.3 s | 60.7 s | 42.7 GB |
| `com-Friendster` (2, s=42) | 65.6M | 3.60B | 12,457,106 | 161.9 s | 114.4 s | 59.0 GB |

## Tests and environment flags

Added `gpu_self_check_np{1,2,3,4,8}` and `gpu_determinism_np{1,2,4,8}` (including `test_coarsen_bitwise_determinism` on `rmat14` and `hub1024`) to CTest with exit code 77 skip when fewer distinct GPUs exist. On 4x H200, 9/9 runnable tests passed (`np8` skipped).

Flags kept for ablations: `DIST_PATOH_COARSEN_WNORM` (1), `DIST_PATOH_COARSEN_TOP2` (1), `DIST_PATOH_COARSEN_EARLYSTOP` (1), `DIST_PATOH_COARSEN_TOPNETS` (1), `DIST_PATOH_LOC_FM` (1), `DIST_PATOH_FRESHPART` (1), `DIST_PATOH_REFINE_TRACE`, and `DIST_PATOH_MEM_TRACE`.

## Rejected ideas

- Mid-level community refresh (`MID_COMM`): regressed `sx-stackoverflow` by +79.5% (`429k -> 770k`) because small-net modularity misses `>64`-pin hubs.
- `sc / wc` normalization (`WNORM=2`): regressed `GAP-twitter` (`4.50M` vs `1.65M`), `sk-2005` (`43.5k` vs `33.5k`), and `kmer_V2a`.
- 75/25 hybrid net sampling and per-vertex hash tie-breaking inside `TOPNETS`: regressed `com-Friendster` (`13.09M` vs `12.46M`) and 9/11 graphs under per-vertex hashing.

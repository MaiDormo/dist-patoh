# Billion-Pin Dataset Expansion, `> INT_MAX` MPI Deadlock Fix, and GPU VRAM Spike A/B Evaluation

**Date:** 2026-12-20  
**Host:** `isarco01` (`4× NVIDIA H200 NVL`, `143,771 MiB` HBM/GPU, `754 GiB` host RAM, 64 CPU threads)  
**Settings:** `np=4`, `k=2`, `--eps 0.05 --seed 1 --vcycles 12` (adaptive V-cycle loop). Real per-GPU VRAM peaks (`smi_max`) sampled via `nvidia-smi` at `0.5–1.0 s` intervals alongside internal coarsening-stack `peak_dev_mb`.

---

## 1. New Billion-Pin Matrices Added to `/data/matrices/billion/`

Previously `/data/matrices/billion/` contained only 4 graphs (`sk-2005`, `GAP-twitter`, `com-Friendster`, and the untested `GAP-kron`), all square power-law/social/web/Kronecker topologies. To test structurally distinct workloads at or above the `1.5B–4.2B`-pin bar, three new SuiteSparse matrices were added:

| Matrix | Family / Structure | Vertices (`n`) | Stored `nnz` (Banner) | Post-Sym Pins | `.mtx` Size | Why Added |
|---|---|---:|---:|---:|---:|---|
| `Mycielski/mycielskian20` | Dense-small combinatorial (triangle-free, avg deg `~3,446`) | `786,431` | `1.36B` (`pattern symmetric`) | `2.71B` | `17 GB` | Opposite aspect ratio from sparse web/social; stresses hub sharding & dense coarsening |
| `GAP/GAP-urand` | Erdős–Rényi uniform random (flat deg `~32`, zero communities/hubs) | `134,217,728` | `2.15B` (`integer symmetric`) | `4.29B` | `44 GB` | Worst-case cross-rank fanout & cut; same scale as `GAP-kron` (`4.21B` pins) |
| `Sybrandt/MOLIERE_2016` | Biomedical term/document co-occurrence (avg deg `~221`, heavy hubs) | `30,239,687` | `3.34B` (`real symmetric`) | `6.68B` | `83 GB` | `~1.6–1.85×` larger than `GAP-kron` / `com-Friendster`; pushes single-node `4× H200` HBM |

*(Note on `GAP-kron`: tested at `k=2`, `4.21B` pins; finished in `91.2 ms` with `cut = 0`, `imb = 0.00000`, `smi_max = 21.5 GiB` because Graph500 Kronecker scale-27 has `>50%` isolated degree-0 vertices, resolved immediately by the isolate-peeling fast path.)*

---

## 2. Bugs Uncovered & Changes Evaluated

### 2.1 Accepted Bug Fixes & Memory/Performance Upgrades

| ID | Change | Files | Why It Was Changed | Disposition |
|---|---|---|---|---|
| **Fix 0a** | `alltoallv_ints` `> INT_MAX` chunked `MPI_Sendrecv` deadlock fix (`MPI_PROC_NULL` when `sch==0`/`rch==0`, `tag = 910 + step`) | [`src/mpi/mpi_dist.cpp`](../../src/mpi/mpi_dist.cpp#L412-L426) | `MOLIERE_2016` (`6.68B` pins) was the first matrix to exceed `INT_MAX` ints on a host `alltoallv_ints`, hitting the 64-bit fallback loop `while (soff < scnt \|\| roff < rcnt)`. Because asymmetric send/recv chunk counts around the ring posted unmatched `0`-byte sends/recvs, all 4 MPI ranks deadlocked permanently at 99% CPU. | **ACCEPTED** |
| **Fix 0b** | Early `.reset()` of dead temporaries + local-pin filtering before CUB sort in `build_local_small_nets` (`k_count_small_local_pins`, `k_pack_small_local_inc_keys`) + donating `cub_sort_unique_i32` | [`src/gpu/device_community.cu`](../../src/gpu/device_community.cu), [`src/gpu/device_util.{cu,cuh}`](../../src/gpu/device_util.cu) | On `GAP-urand` (`np=4`), `~99.99%` of `32`-pin nets touch all 4 ranks, replicating `4.295B` pins onto every GPU. Unreleased `d_loc_pins`/`d_recv_pins`/`d_all_*` (`~22.3 GiB`) stayed live while `k_small_emit_inc_keys` fed all `4.295B` pins (`75%` remote `kInvalidKey`!) into a `3 × 32 GiB = 96 GiB` 64-bit CUB sort, causing `cudaMallocAsync(32805.6 MiB)` OOM (`~147.5 GiB` demanded vs. `139.8 GiB` usable HBM). Freeing dead buffers + packing only local pins (`v_lo <= v < v_hi`, `1/P` of pins) cut `build_local_small_nets` peak by `~94 GiB`/GPU with exact `(lv, m)` canonical parity. | **ACCEPTED** |
| **U1 (`dbuf`)** | Switch donating CUB radix sorts (`cub_sort_unique_i32`, `cub_sort_unique_u64`, `cub_sort_pairs_u64_i32_endbit`) to `cub::DoubleBuffer` and reuse the inactive buffer for `DeviceSelect::Unique`; donate `loc_own`/`loc_w`/`d_ovf_keys` in contraction | [`src/gpu/device_util.{cu,cuh}`](../../src/gpu/device_util.cu), [`src/gpu/device_community.cu`](../../src/gpu/device_community.cu), [`src/gpu/device_contract.cu`](../../src/gpu/device_contract.cu) | Raw-pointer `cub::DeviceRadixSort::SortKeys(d_tmp, ..., d_in, d_out)` cannot overwrite `const d_in`, so CUB allocates a hidden 3rd full-size ping-pong copy inside `d_tmp` (`+33%` VRAM waste on every large sort). `cub::DoubleBuffer` ping-pongs directly between `d_in` and `d_alt`, shrinking `d_tmp` from tens of GiB to `~37 MiB` of histogram metadata. | **ACCEPTED** |
| **U2 (`bitmap`)** | Hybrid `n`-bit bitmap in `extract_unique_remote_gids` (`tot_in > n / 4` → `k_mark_remote_bits_util` + `k_word_popcnt_util` + `build_csr_ptr_from_i32` + `k_extract_bits_to_gids_util`; sparse fallback keeps `DoubleBuffer` sort) | [`src/gpu/device_util.cu`](../../src/gpu/device_util.cu) | On `GAP-urand`, `sn.e_pins` contains `3.22B` remote pin occurrences drawn from `<= 100.6M` unique remote vertices (`~32×` duplication). Sorting all `3.22B` ints used `~36 GiB` to output `400 MiB`. A temporary `n/8`-byte bitmap (`16 MiB` at `n=134M`, `3.6 MiB` at `n=30M`) marks remote vertices in 1 pass and compacts set bits directly into ascending `ghost_gid` with zero sorting. | **ACCEPTED** |

### 2.2 Rejected & Pruned Upgrades (Failed A/B Testing)

| ID | Change Tested | Why It Was Hypothesized | Why It Failed A/B | Disposition |
|---|---|---|---|---|
| **U3 (`eadd`)** | Promote `min_sort_deg` from `1` → `128` in `build_local_small_nets` when `< 1%` of small nets have `e_add >= 256` (`len <= 5`) | On `GAP-urand` (Poisson `32` degree, zero `<= 5`-pin nets), sorting `1.07B` `(u64, i32)` pairs for LP `min_sort_deg=1` allocates `~24 GiB` (`DoubleBuffer`). Skipping it was hypothesized to save VRAM & time with negligible cut impact. | On `GAP-urand`, **cut regressed `+1.35%`** (`130,972,177 → 132,735,583`, `+1.76M` cut), `coarse_n` worsened (`663 → 826`), **coarsening got `+7.8 s` slower** (`195.0 → 202.9 s`), and VRAM savings were modest and inconsistent (`-7.9 GiB` on GPU 0, `+3.4 GiB` on GPU 1). Even under Poisson(`32`), net sizes span `~12–58` (`e_add ≈ 18–93`), so descending-`e_add` ordering still helps LP prioritize tighter nets in its 128-slot warp hash table. | **REJECTED & PRUNED** |
| **U4 (`fanout`)** | Replication-gated cross-rank fanout cap (`max_fanout = 2`) in `build_local_small_nets` when `glob_n_ship > 2 * glob_loc_cnt` | Bounding `LocalSmallNets` shipping when cross-rank replication exceeds `2×` was hypothesized to cap `GAP-urand` `out->e_pins` at `O(pins/P)` (`4 GiB` vs. `16 GiB`) without touching localized graphs. | **Regressed cut on 5 of 6 tested graphs**: `GAP-urand` `+1.34%`, `sk-2005` `+1.13%` (and `+6.7%` slower), `soc-LiveJournal1` `+1.53%` (and `+726 MiB` worse VRAM), `delaunay_n23` `+3.10%`, `mycielskian20` `+0.94%` (and **`+4.4 GiB` worse VRAM**, `+6.7%` slower). Only `nlpkkt120` saw `-0.16%` cut at `+27%` slower runtime. Because late coarse levels of localized graphs naturally have nets spanning all 4 ranks (`n_ship > 2 * loc_cnt`), the ratio gate fired on tiny coarse levels, blinding remote vertices to `~(P-1)/P` of incident nets. | **REJECTED & PRUNED** |

*(Note: Two other earlier brainstormed candidates — MinHash/LSH sketch coarsening and default host-RAM stack offloading — were excluded before implementation because [`19-pruned-experiments-graveyard.md`](19-pruned-experiments-graveyard.md) already documented their failure modes on `dist-patoh` (`ml_mh` 12–14%/level stall and `PinnedBuf` `+27–45 s` regressions), and [`device_net_plan.cu`](../../src/gpu/device_net_plan.cu#L643) already defers `inc_loc_net` on coarse stack frames.)*

---

## 3. Complete A/B Benchmark Results (`4× H200 NVL`, `np=4`, `k=2`, `seed=1`)

In all tables below, **`base`** already includes **Fix 0a + Fix 0b** (without Fix 0a `MOLIERE_2016` deadlocked indefinitely; without Fix 0b `GAP-urand` OOM'd at `147.5 GiB` demanded).

### 3.1 Billion-Pin Suite (Primary VRAM & Runtime Signal)

#### `GAP-urand` (`134.2M` verts, `4.29B` pins — Erdős–Rényi uniform random)

| Config | `smi_max` Max / `[GPU 0..3]` (MiB) | `peak_dev_mb` | `ms_total` | `ms_coarsen` | `ms_init` | `ms_refine` | `cut` | Cut Δ vs `base` | `part_hash` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Pre-Fix 0b* | **OOM** (`>147.5 GiB` demanded) | — | — | — | — | — | — | — | — |
| `base` (Fix 0b) | `135,695` `[135.7, 99.1, 107.0, 107.8]G` | `68,279` | `344.9 s` | `239.4 s` | `36.3 s` | `57.0 s` | `130,972,177` | `0.00%` | `24c3039418d395c3` |
| `u1_dbuf` | **`111,017`** `[111.0, 89.8, 91.1, 89.5]G` (**`-24.7 GiB`**) | `68,279` | **`321.1 s`** (`-6.9%`) | `217.9 s` | `36.8 s` | `56.6 s` | `130,972,177` | **`0.00%`** | `24c3039418d395c3` |
| **`u12_bitmap` (FINAL)** | **`105,859`** `[105.9, 82.5, 78.2, 71.9]G` (**`-29.8` to `-35.8 GiB`**) | `68,279` | **`298.9 s`** (**`-13.3%`**) | **`195.0 s`** (**`-18.5%`**) | `37.3 s` | `56.8 s` | `130,972,177` | **`0.00%`** | **`24c3039418d395c3`** |
| ~~`u123_eadd`~~ *(pruned)* | `97,927` `[97.9, 85.9, 78.1, 73.9]G` | `67,975` | `299.2 s` | `202.9 s` | `36.5 s` | `50.2 s` | `132,735,583` | **`+1.35%`** | `bafc1a420d3def8b` |
| ~~`u1234_fanout`~~ *(pruned)* | `89,521` `[89.5, 74.2, 72.1, 71.4]G` | `68,977` | `181.7 s` | `91.2 s` | `32.7 s` | `47.9 s` | `132,721,652` | **`+1.34%`** | `92117b7ae517144d` |

#### `MOLIERE_2016` (`30.2M` verts, `6.68B` pins — biomedical co-occurrence)

| Config | `smi_max` Max / `[GPU 0..3]` (MiB) | `peak_dev_mb` | `ms_total` | `ms_coarsen` | `ms_init` | `ms_refine` | `cut` | Cut Δ vs `base` | `part_hash` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Pre-Fix 0a* | **MPI deadlock** (hung `>24 min` in `alltoallv_ints`) | — | — | — | — | — | — | — | — |
| `base` (Fix 0a+0b) | `132,717` `[132.7, 107.4, 107.9, 106.0]G` | `69,870` | `206.4 s` | `119.0 s` | `48.7 s` | `27.7 s` | `27,636,459` | `0.00%` | `6d317bebd83ca846` |
| `u1_dbuf` | `132,301` `[132.3, 111.8, 103.1, 106.0]G` | `69,870` | **`202.2 s`** (`-2.0%`) | `115.7 s` | `48.8 s` | `27.6 s` | `27,636,459` | **`0.00%`** | `6d317bebd83ca846` |
| **`u12_bitmap` (FINAL)** | **`131,707`** `[131.7, 114.6, 103.1, 102.0]G` | `69,870` | **`202.9 s`** (`-1.7%`) | `116.0 s` | `48.7 s` | `27.6 s` | `27,636,459` | **`0.00%`** | **`6d317bebd83ca846`** |

*(Diagnostic takeaway on `MOLIERE_2016`: GPU 0 stays near `~131.7 GiB` because `MOLIERE_2016` has `avg_deg ≈ 221 > 64`, so peak VRAM is dominated by sharded-hub contraction `alltoallv` buffers + the `69.9 GiB` kept coarsening stack rather than `build_local_small_nets` or halo dedup.)*

#### `mycielskian20` (`786K` verts, `2.71B` pins — dense-small combinatorial) & `sk-2005` (`50.6M` verts, `1.94B` pins — web crawl)

| Matrix | Config | `smi_max` Max / `[GPU 0..3]` (MiB) | `ms_total` | `ms_coarsen` | `cut` | Cut Δ vs `base` | `part_hash` |
|---|---|---:|---:|---:|---:|---:|---|
| `mycielskian20` | `base` | `24,659` `[24.1, 24.6, 24.6, 24.7]G` | `20.00 s` | `12.24 s` | `375,603` | `0.00%` | `0ea25f1d7ca43764` |
| `mycielskian20` | `u1_dbuf` | `27,005` `[23.9, 24.9, 25.3, 27.0]G` | **`18.75 s`** (`-6.3%`) | **`11.09 s`** (`-9.4%`) | `375,603` | **`0.00%`** | `0ea25f1d7ca43764` |
| `mycielskian20` | **`u12_bitmap` (FINAL)** | `26,167` `[23.9, 24.9, 25.3, 26.2]G` | **`18.75 s`** (`-6.3%`) | **`11.16 s`** (`-8.8%`) | `375,603` | **`0.00%`** | **`0ea25f1d7ca43764`** |
| `mycielskian20` | ~~`u123_eadd`~~ *(pruned)* | `27,005` `[23.9, 24.9, 24.4, 27.0]G` | `18.97 s` | `11.28 s` | `375,603` | `0.00%` | `0ea25f1d7ca43764` |
| `mycielskian20` | ~~`u1234_fanout`~~ *(pruned)* | `30,581` `[28.2, 28.6, 29.4, 30.6]G` | `20.00 s` | `11.62 s` | `379,142` | **`+0.94%`** | `826bb42ca6dfe1e3` |
| `sk-2005` | `base` | `29,069` `[29.1, 28.9, 28.7, 28.3]G` | `119.32 s` | `78.66 s` | `23,122` | `0.00%` | `2d26b64723eb11c6` |
| `sk-2005` | **`u12_bitmap` (FINAL)** | **`26,471`** `[26.5, 22.6, 25.7, 21.7]G` (**`-2.6` to `-6.6 GiB`**) | **`117.11 s`** (`-1.9%`) | **`76.61 s`** | `23,122` | **`0.00%`** | **`2d26b64723eb11c6`** |
| `sk-2005` | ~~`u1234_fanout`~~ *(pruned)* | `26,485` `[26.5, 23.9, 26.1, 23.5]G` | `124.94 s` (`+6.7%`) | `80.51 s` | `23,384` | **`+1.13%`** | `80c265ff19d65d1c` |

### 3.2 Medium SOTA Regression Gate (Cut Quality & Bit-Parity Verification)

*(Runtime/VRAM deltas at `50M–97M` pins are within run-to-run variance; these runs verify cut-quality and bitwise-hash invariance across FEM, social, and geometric meshes.)*

| Matrix | `base` Cut (`hash`) | `u12_bitmap` Cut (`hash`) | ~~`u123_eadd`~~ Cut | ~~`u1234_fanout`~~ Cut (Δ) |
|---|---:|---:|---:|---:|
| `nlpkkt120` (`96.8M` pins) | `72,479` (`808c5e630f193410`) | **`72,479` (exact)** | `72,479` (exact) | `72,363` (`-0.16%`, `+27%` slower) |
| `soc-LiveJournal1` (`68.0M` pins) | `647,365` (`8685556776273d75`) | **`647,365` (exact)** | `647,365` (exact) | **`657,268` (`+1.53%`)** |
| `delaunay_n23` (`50.3M` pins) | `5,456` (`b07d1adf53990569`) | **`5,456` (exact)** | `5,456` (exact) | **`5,625` (`+3.10%`)** |

---

## 4. Final Codebase State & Verification

- **Kept in final codebase:** Fix 0a (`MPI_PROC_NULL` chunked `alltoallv_ints`), Fix 0b (`build_local_small_nets` early `.reset()` + local-pin filter-before-sort + donating `cub_sort_unique_i32`), Upgrade 1 (`cub::DoubleBuffer` radix sorts), Upgrade 2 (hybrid `n`-bit bitmap in `extract_unique_remote_gids`).
- **Pruned from final codebase:** Upgrade 3 (`DIST_PATOH_SKIP_UNIFORM_EADD`), Upgrade 4 (`DIST_PATOH_SMALL_FANOUT_CAP`), and temporary A/B environment switches.
- **Bitwise invariance:** **7/7** tested graphs (`nlpkkt120`, `soc-LiveJournal1`, `delaunay_n23`, `sk-2005`, `mycielskian20`, `GAP-urand`, `MOLIERE_2016`) produce **100% bit-for-bit identical `cut` and `part_hash`** between `base` and the final pruned build (`u12_bitmap`).
- **CTest (`./scripts/run_gpu.sh --ctest` on `isarco01`):** verified clean build (`0` warnings) and **9/9 runnable tests PASSED** (`serial_check_dist_patoh`, `serial_selftest_wire`, `gpu_self_check_np{1,2,3,4}`, `gpu_determinism_np{1,2,4}`; `np8` skipped on 4-GPU node).

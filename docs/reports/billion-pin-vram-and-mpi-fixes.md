# Billion-pin VRAM spikes and `> INT_MAX` MPI deadlock fix

Measured on 2026-12-20 on `isarco01` (4x NVIDIA H200 NVL, 143,771 MiB HBM/GPU, 754 GiB RAM) with `np=4`, `k=2`, `--eps 0.05 --seed 1 --vcycles 12`. Per-GPU VRAM peaks (`smi_max`) were polled every 0.5-1.0 s via `nvidia-smi`.

## New billion-pin test matrices

Added three SuiteSparse matrices with different topologies from the existing web/social graphs (`sk-2005`, `GAP-twitter`, `com-Friendster`, `GAP-kron`):

| Matrix | Structure | Vertices | Stored nnz | Post-sym pins | .mtx size |
|---|---|---:|---:|---:|---:|
| `mycielskian20` | Dense-small combinatorial (avg deg ~3,446) | 786,431 | 1.36B | 2.71B | 17 GB |
| `GAP-urand` | Uniform random (flat deg ~32, no communities) | 134,217,728 | 2.15B | 4.29B | 44 GB |
| `MOLIERE_2016` | Biomedical co-occurrence (avg deg ~221, heavy hubs) | 30,239,687 | 3.34B | 6.68B | 83 GB |

`GAP-kron` (4.21B pins) also ran in `91.2 ms` (`cut=0`, `imb=0.00000`, `smi_max=21.5 GiB`) because Graph500 scale-27 has >50% isolated degree-0 vertices handled by the isolate-peeling path.

## Fixes kept

- **Fix 0a (`src/mpi/mpi_dist.cpp`):** `MOLIERE_2016` was the first matrix to hit `> INT_MAX` elements inside host `alltoallv_ints`. Asymmetric send/recv chunk counts around the ring posted unmatched 0-byte sends/recvs and deadlocked all 4 MPI ranks. Fixed by passing `MPI_PROC_NULL` when a rank's chunk size is 0 and giving each step a unique tag (`910 + step`).
- **Fix 0b (`src/gpu/device_community.cu`, `device_util.{cu,cuh}`):** On `GAP-urand` (`np=4`), nearly all 32-pin nets touch all 4 ranks, replicating 4.295B pins per GPU. Dead temporaries (~22.3 GiB) stayed live while 75% remote `kInvalidKey` pins were fed into a 96 GiB 64-bit CUB sort, causing OOM (~147.5 GiB demanded). Resetting dead buffers early and filtering to local pins before sorting cut `build_local_small_nets` peak by ~94 GiB per GPU.
- **U1 `dbuf` (`device_util.{cu,cuh}`, `device_community.cu`, `device_contract.cu`):** Switched donating CUB radix sorts to `cub::DoubleBuffer` so CUB ping-pongs between the two existing buffers instead of allocating a hidden third copy (~37 MiB metadata vs. tens of GiB).
- **U2 `bitmap` (`device_util.cu`):** In `extract_unique_remote_gids`, when `tot_in > n / 4`, replaced sorting billions of duplicate remote vertex IDs with an `n/8`-byte bitmap (16 MiB at `n=134M`, 3.6 MiB at `n=30M`), compacting set bits directly into ascending `ghost_gid`.

## A/B ideas tested and dropped

- **U3 `eadd`:** Skipping the descending-`e_add` sort when `< 1%` of nets had size <= 5 regressed `GAP-urand` cut by +1.35% (`130,972,177 -> 132,735,583`) and slowed coarsening by 7.8 s (`195.0 -> 202.9 s`). Even in Poisson(32), net sizes span ~12-58, so sorting still helps LP.
- **U4 `fanout`:** Capping `LocalSmallNets` shipping at `max_fanout=2` when replication exceeded 2x hurt cut on 5 of 6 graphs (`GAP-urand` +1.34%, `sk-2005` +1.13%, `soc-LiveJournal1` +1.53%, `delaunay_n23` +3.10%, `mycielskian20` +0.94% and +4.4 GiB VRAM). Late coarse levels naturally span all 4 ranks, so the ratio gate fired on small levels and blinded remote vertices.

Both toggles were removed.

## Results (4x H200 NVL, `np=4`, `k=2`, `seed=1`)

`base` includes Fix 0a and Fix 0b.

### `GAP-urand` (134.2M vertices, 4.29B pins)

| Config | smi_max max [g0..g3] (MiB) | peak_dev_mb | ms_total | ms_coarsen | Cut | Hash |
|---|---:|---:|---:|---:|---:|---|
| Pre-Fix 0b | OOM (>147.5 GiB) | - | - | - | - | - |
| `base` | 135,695 [135.7, 99.1, 107.0, 107.8]G | 68,279 | 344.9 s | 239.4 s | 130,972,177 | `24c3039418d395c3` |
| `u1_dbuf` | 111,017 [111.0, 89.8, 91.1, 89.5]G | 68,279 | 321.1 s | 217.9 s | 130,972,177 | `24c3039418d395c3` |
| `u12_bitmap` (kept) | 105,859 [105.9, 82.5, 78.2, 71.9]G | 68,279 | 298.9 s | 195.0 s | 130,972,177 | `24c3039418d395c3` |
| `u123_eadd` (dropped) | 97,927 [97.9, 85.9, 78.1, 73.9]G | 67,975 | 299.2 s | 202.9 s | 132,735,583 (+1.35%) | `bafc1a420d3def8b` |
| `u1234_fanout` (dropped) | 89,521 [89.5, 74.2, 72.1, 71.4]G | 68,977 | 181.7 s | 91.2 s | 132,721,652 (+1.34%) | `92117b7ae517144d` |

### `MOLIERE_2016` (30.2M vertices, 6.68B pins)

| Config | smi_max max [g0..g3] (MiB) | peak_dev_mb | ms_total | ms_coarsen | Cut | Hash |
|---|---:|---:|---:|---:|---:|---|
| Pre-Fix 0a | Deadlock (>24 min) | - | - | - | - | - |
| `base` | 132,717 [132.7, 107.4, 107.9, 106.0]G | 69,870 | 206.4 s | 119.0 s | 27,636,459 | `6d317bebd83ca846` |
| `u1_dbuf` | 132,301 [132.3, 111.8, 103.1, 106.0]G | 69,870 | 202.2 s | 115.7 s | 27,636,459 | `6d317bebd83ca846` |
| `u12_bitmap` (kept) | 131,707 [131.7, 114.6, 103.1, 102.0]G | 69,870 | 202.9 s | 116.0 s | 27,636,459 | `6d317bebd83ca846` |

GPU 0 stays near 131.7 GiB on `MOLIERE_2016` because `avg_deg ~ 221 > 64`, so peak memory comes from sharded-hub contraction buffers and the 69.9 GiB coarsening stack rather than small-net sorting.

### `mycielskian20` and `sk-2005`

| Matrix | Config | smi_max max (MiB) | ms_total | ms_coarsen | Cut | Hash |
|---|---|---:|---:|---:|---:|---|
| `mycielskian20` | `base` | 24,659 | 20.00 s | 12.24 s | 375,603 | `0ea25f1d7ca43764` |
| `mycielskian20` | `u1_dbuf` | 27,005 | 18.75 s | 11.09 s | 375,603 | `0ea25f1d7ca43764` |
| `mycielskian20` | `u12_bitmap` (kept) | 26,167 | 18.75 s | 11.16 s | 375,603 | `0ea25f1d7ca43764` |
| `mycielskian20` | `u1234_fanout` (dropped) | 30,581 | 20.00 s | 11.62 s | 379,142 (+0.94%) | `826bb42ca6dfe1e3` |
| `sk-2005` | `base` | 29,069 | 119.32 s | 78.66 s | 23,122 | `2d26b64723eb11c6` |
| `sk-2005` | `u12_bitmap` (kept) | 26,471 | 117.11 s | 76.61 s | 23,122 | `2d26b64723eb11c6` |
| `sk-2005` | `u1234_fanout` (dropped) | 26,485 | 124.94 s | 80.51 s | 23,384 (+1.13%) | `80c265ff19d65d1c` |

### Medium regression check (bit-parity)

`u12_bitmap` matched `base` bit-for-bit on `nlpkkt120` (`72,479`, `808c5e630f193410`), `soc-LiveJournal1` (`647,365`, `8685556776273d75`), and `delaunay_n23` (`5,456`, `b07d1adf53990569`). Overall, 7/7 tested graphs matched `cut` and `part_hash` exactly.

CTest on `isarco01`: clean build (0 warnings), 9/9 runnable tests passed (`np8` skipped).

# GLADIUS Architecture

This document describes the **current pure-GPU distributed-memory engine** on `main` (`src/gpu/`, `src/mpi/`, `src/io/`).

---

## 1. Problem Formulation

GLADIUS partitions a hypergraph $H = (V, E)$ into $k$ balanced parts using the **row-net model** on MatrixMarket (`.mtx`) inputs:

- Each matrix **row** is a vertex $v \in V$ ($n = \text{nrows}$).
- Each matrix **column** is a hyperedge (net) $e \in E$ ($m = \text{ncols}$).
- Each nonzero $(r, c)$ is a **pin** connecting vertex $r$ to net $c$.

For a symmetric matrix, the transpose yields an equivalent partition with rows and columns swapped.

**Objectives:**

- **Cut ($k = 2$):** $\sum_{e \in E:\, \lambda(e) > 1} w(e)$, where $\lambda(e)$ is the number of distinct parts touched by net $e$.
- **Connectivity / `km1` ($k > 2$):** $\sum_{e \in E} \max(0, \lambda(e) - 1)\, w(e)$.
- **Balance constraint:** every part $p$ satisfies $W(p) \le (1 + \varepsilon) \cdot W_{\text{total}} / k$.

All baseline comparisons are cross-checked with the standalone scorer `apps/score_part.cpp` (`cut_net`, `connectivity`, `edge_cut2`, `volume`, `imbalance`).

---

## 2. End-to-End Execution Flow

```mermaid
flowchart LR
    subgraph Host["Host (Level 0 only)"]
        L["load_and_slice_mtx_parallel\nor make_rmat (compact_gpu_meta)"]
    end
    subgraph GPU["GPU-Resident Multilevel Engine (src/gpu/)"]
        U["upload_from_host\n+ free host DistGraph"]
        INC["device_build_incidence"]
        VC["device_partition_kway\n(direct k<=64 or deep_mgp)"]
        C["Coarsen\n(community + heavy-edge + 3-tier hash)"]
        CS["Coarsest Solver\n(1D spectral + GGGP + deep FM)"]
        R["Uncoarsen + Refine\n(Jet 1-byte sig + rebal + multi-pocket FM)"]
    end
    L --> U --> INC --> VC
    VC --> C --> CS --> R
    R -. "adaptive V-cycle\n(gain >= 1%, max 12)" .-> C
```

1. **Ingest (`apps/eval_gpu.cpp`, `src/mpi/`):** Loads the MatrixMarket file in parallel (or generates a distributed RMAT graph) with `compact_gpu_meta=true`, skipping global `[nnets]` arrays on host.
2. **Upload & drop host copy:** `gpu::upload_from_host()` moves the compact local slice onto device memory inside a grow-only pool (`DevBuf`), then immediately releases the host `DistGraph` so host RAM does not stay pinned during partitioning.
3. **GPU incidence build:** `gpu::device_build_incidence()` constructs the vertex-to-net CSR directly on the GPU.
4. **Multilevel V-cycle (`src/gpu/device_vcycle.cu`):** Runs direct $k$-way partitioning for $2 < k \le 64$ (or recursive bisection with optional communicator splitting via `--deep-mgp 1` when `--rec 1` or $k > 64$). Adaptive V-cycles continue while balanced cut/connectivity drops by at least `1%`, capped by `--vcycles` (default `12`).
5. **Metrics & optional export:** `device_kway_metrics()` computes global cut, `km1`, and imbalance on GPU; `eval_gpu` also computes a 64-bit FNV-style `part_hash` across ranks to verify bitwise determinism.

---

## 3. Distributed Graph Layout (Zero-`[n]` / Zero-`[nnets]`)

Each MPI rank binds to one distinct physical GPU (`bind_and_check_local_cuda_devices`). Base per-GPU storage scales as $O((n + m + \text{pins}) / P)$:

```mermaid
flowchart TB
    subgraph R0["Rank 0: vertices v0[0]..v0[1)-1"]
        O0["owned_ids / owned_ptr / owned_data\n(small nets <= 64 pins, majority owner)"]
        H0["hub_ids / hub_ptr / hub_data\n(only rank 0's local pins of nets > 64)"]
        I0["inc_ptr / inc_data\n(local vertex -> net CSR)"]
    end
    subgraph R1["Rank 1: vertices v0[1]..v0[2)-1"]
        O1["owned_ids / owned_ptr / owned_data\n(small nets <= 64 pins, majority owner)"]
        H1["hub_ids / hub_ptr / hub_data\n(only rank 1's local pins of nets > 64)"]
        I1["inc_ptr / inc_data\n(local vertex -> net CSR)"]
    end
    H0 <-. "NCCL / two-tier\nhub reduction" .-> H1
    O0 <-. "sparse vertex halo\n(ghost_gid)" .-> O1
```

- **Vertices:** Contiguous 1D block partitioning (`v0[r] <= v < v0[r+1]`).
- **Small nets (`size <= 64`):** Assigned whole to the single **majority-pin owner** rank (`owned_*`). Minimizes cross-rank traffic for the vast majority of hyperedges.
- **Hub nets (`size > 64`):** Marked sharded (`hub_*`). Each rank stores only the subset of pins whose vertices it owns, preventing power-law hubs from exhausting a single GPU's HBM.
- **Sparse vertex halo (`device_halo.cu`):** Only external vertices referenced by local owned nets are fetched into the ghost table (`ghost_gid`), avoiding any global `[n]` state arrays.
- **Memory pool & lazy incidence (`DevBuf`, `device_comm_pool.cu`, `device_vcycle.cu`):** Move-only RAII GPU buffers backed by a grow-only per-`DeviceComm` pool reuse allocated HBM across V-cycle levels without repeated `cudaMalloc`/`cudaFree` stalls (cap defaults to ~87.5% of device VRAM, override via `DIST_PATOH_MEMPOOL_MB`). Stacked intermediate levels defer vertex-to-net `inc_ptr`/`inc_data` construction until their exact uncoarsening step and release it immediately after refinement, cutting peak live device HBM by up to `~40%` on billion-pin graphs (`36.6 GB/GPU` on `com-Friendster`).

---

## 4. Deterministic GPU Coarsening (`device_coarsen.cu`, `device_community.cu`)

Coarsening shrinks the hypergraph level by level while preserving balance and minimizing edge cuts across coarse super-vertices:

1. **Optional community pre-grouping (`--comm 1`):** Label-based GPU community detection (`device_community.cu`) runs on graphs with `n >= 4096` to guide heavy-edge merging away from unrelated communities.
2. **Weight-normalized heavy-edge affinity:** Scores candidate neighbor pairs by $\text{score} / (w_r + w_c)$ using per-net inverse-size contributions (`e_add = max(1, 1024 * w_e / (sz - 1))`).
3. **3-tier hash aggregation for 2-hop rating:**
   - **Tier 1 (Warp):** `256`-slot per-warp shared-memory hash table (`kCoarsenWarpHashSlots = 256`, 4 warps/CTA persistent work-stealing).
   - **Tier 2 (CTA):** `2048`/`4096`-slot dynamic shared-memory hash table per block (`4096 * 16 B = 64 KiB`). Roots with degree `> 96` and no community IDs route directly to the 4096-slot CTA kernel.
   - **Tier 3 (Exact overflow):** Deterministic sort-and-reduce overflow kernels (`k_ovf2_count_pins`, `k_ovf2_emit_pins`, `k_ovf2_reduce_roots`).
4. **Deterministic pairing & hub anchors:** Mutual heavy-edge pairing with pair-symmetric tie-breaking, deterministic 64-bit `atomicMax` hub anchors, and Top-2 sink retry.
5. **Distributed contraction (`device_contract.cu`, `device_dedup.cu`):** Re-indexes local/ghost vertices, removes duplicate and singleton nets, and optionally composes intermediate vertex maps (`--stack-stride 1.5`) so refinement skips near-identical levels.

---

## 5. Coarsest Solver (`device_coarsest_*.cu`)

When the coarse graph fits the GPU coarsest replication and solver guards (`device_can_replicate_coarsest`: `nnets <= 2.5M`, `pins <= 16M`; solver guard: `nranks == 1`, `hub_ids.len == 0`, `2 <= n <= 2048`, `m <= 2,000,000`), `solve_coarsest_batched_gpu` evaluates a diverse candidate portfolio in parallel across up to `B = 128` CTAs:

- **1D Spectral (`spec`):** Batched Dipole + Fiedler normalized hypergraph Laplacian Jacobi iteration with exact parallel difference-array prefix sweeps.
- **Greedy Graph Growing (`gggp`):** Multi-start BFS-farthest growing with exact sequential 2-way FM in shared memory.
- **Hamming-diverse top-$K$ deep polish (`device_coarsest_polish.cu`):** Selects structurally diverse candidates rather than near-duplicates for deeper FM, 1-for-1 2-opt swaps, and relaxed-cap escape kicks.

For $k > 2$ on replicated coarse graphs, `coarsest_kway_init_parallel_rep` (`src/gpu/device_vcycle.cu`) distributes independent nodes of the recursive bisection tree across all $P$ GPUs in lockstep (`MPI_Allgatherv` per tree depth), eliminating serial coarsest-tree bottlenecks as $k$ grows (`1.86x` faster `ms_init` on `kmer_V2a k=64`). For graphs that exceed the `16M`-pin replication guard or remain distributed, `device_init_bisect.cu` runs distributed diffusion / 2-source initialization. An earlier two-stage bipartite-Laplacian stage (`FRESHPart-lite`, `8D`) was evaluated across `256` runs (`164` fixed + `92` adaptive V-cycle) and removed in commit `5ca1619` (`6/29/11` W/T/L under adaptive V-cycles, `+36.7%` `ms_init` overhead); see [`reports/freshpart-ablation.md`](reports/freshpart-ablation.md).

---

## 6. Uncoarsening & Refinement (`device_refine*.cu`)

Each uncoarsening step projects coarse labels to fine vertices and runs three coordinated refinement mechanisms:

1. **Jet parallel refinement (`device_refine.cu`, `device_refine_kway.cu`):** Degree-bucketed parallel move evaluation using compact **1-byte packed net signatures** (`loc_sig_pk8`, 4+4-bit counts) and L2-resident 1-bit partition bitsets (`part_ext_bits`) to minimize HBM traffic and halve boundary/hub signature exchange (`ElemKind::U8`).
2. **Gain-per-weight rebalancing (`device_refine_internal.cuh`):** 64-bucket priority mapping (`0..15` positive gain/weight, `16` zero gain, `17..63` negative loss/weight) repairs imbalance with minimal cut degradation.
3. **Multi-pocket localized FM (`device_refine_fm.cu`, `device_refine_fm_kway.cu`):** Builds bounded boundary pockets (`kFmMaxPocketV = 255`, up to `2048` pockets/rank for `k=2` and `1024` for `k>2`), schedules conflict-free color waves (up to `8` waves), and executes exact move-gain sequences in shared memory. Below `n <= 65,536`, `nnets <= 500k`, and `pins <= 4M` during `k=2` coarsening, the remaining sub-V-cycle folds directly onto single-GPU execution (racing distinct seeds across all $P$ GPUs with zero collectives before broadcasting the best partition), while larger coarse graphs up to `n <= 65,536` and `pins <= 16M` (Regime A) can still replicate for global visibility (or stay restricted to Node 0 via `DIST_PATOH_NODE_COARSEST=1`).

---

## 7. Multi-Node Transport (`device_comm*.cu`)

`DeviceComm` encapsulates the MPI communicator, CUDA stream, NCCL communicators, optional RMA count windows, and collective routing policy:

- **Default intra-node / RDMA path:** Direct NCCL `alltoallv` on GPU buffers over NVLink or InfiniBand / GPUDirect RDMA.
- **Large-$P$ count exchange (`--rma-counts`):** Switches to one-sided MPI-3 RMA count exchange automatically at `P >= 32`.
- **Two-tier hierarchical collectives (`--two-tier`, `device_comm_twotier.cu`):** Splits homogeneous multi-node jobs into `node_comm` (intra-node NVLink) and `bridge_comm` (inter-node NCCL) with persistent device staging slabs to reduce cross-node `alltoallv` fan-out.
- **Host-comm simulation (`--host-comm 1`):** Moves payloads through host memory + MPI so >4 logical ranks can share one node's GPUs for traffic/topology testing.
- **Above 256 ranks:** Automatically selects constant-SMEM fallbacks for $O(P)$ histogram/pack kernels.
- **Large payload safety:** Handles `> INT_MAX` element counts without `alltoallv` integer overflow deadlock.

---

## 8. Source Module Map

| File(s) | Responsibility |
|---|---|
| `src/mpi/mpi_dist.{hpp,cpp}`, `mpi_io.cpp`, `mpi_generators.cpp` | Parallel MatrixMarket / RMAT host loader and compact `DistGraph` slicing |
| `src/gpu/device_dist_graph.{hpp,cu}` | `DevBuf` RAII wrapper, `DeviceDistGraph`, host upload, GPU incidence builder |
| `src/gpu/device_comm.{hpp,cu}`, `device_comm_pool.cu`, `device_comm_twotier.cu` | NCCL/MPI communicator management, mempool, RMA counts, two-tier & `--host-comm` routing |
| `src/gpu/device_halo.cu`, `device_net_plan.cu` | Sparse vertex halo exchange and net communication plans |
| `src/gpu/device_community.cu`, `device_coarsen.cu`, `device_contract.cu`, `device_dedup.cu` | Community pre-grouping, 3-tier heavy-edge rating, hub anchors, contraction, deduplication |
| `src/gpu/device_init_bisect.cu`, `device_coarsest_{gpu,polish}.cu` | Distributed initial bisection and batched GPU coarsest solver (`spec`, `gggp`, top-$K$ deep FM/2-opt) |
| `src/gpu/device_refine{,_kway,_fm,_fm_kway}.cu` | Jet refinement (1-byte `loc_sig_pk8` signatures), 64-bucket rebalance, multi-pocket FM |
| `src/gpu/device_vcycle{,_extract,_metrics}.cu` | Multilevel V-cycle driver, recursive bisection (`deep_mgp`), GPU cut/`km1`/imbalance metrics |
| `src/io/{csr,mm_loader,hypergraph,generators,score}.{hpp,cpp}` | Standalone CPU MatrixMarket/CSR helpers and `score_part` metrics |
| `apps/eval_gpu.cpp`, `apps/score_part.cpp`, `apps/zoltan_part.cpp` | Multi-GPU CLI, baseline-agnostic scorer, optional Zoltan wrapper |
| `tests/gpu_self_check.cpp` | End-to-end GPU correctness, emulated multi-node lanes, and bitwise determinism tests |

---

## 9. Known Limitations & Open Work

- **Multi-node hardware validation:** Verified on 2 physical H200 NVL nodes (`isarco01` GPU 0,1 + `isarco02` GPU 1,2) over 200 Gb/s InfiniBand + GPUDirect RDMA (DMABUF) with 6/6 exact `part_hash` parity vs. single-node 4× NVLink. Larger node counts (`np=16,32,64`) on Leonardo Booster (`scripts/cluster/leonardo_scale.sbatch`) are prepared but not yet executed. *(An earlier non-RDMA `--bridge-mpi 1` path was pruned after failing multi-node testing; IB/GDR uses native NCCL.)*
- **Coarsest replication cap on dense coarse graphs:** `device_can_replicate_coarsest` (`src/gpu/device_dedup.cu:700`) caps coarsest replication at `tot_pins <= 16M` (and `nnets <= 2.5M`), so graphs with dense coarse representations (`soc-LiveJournal1` at `21.2M` coarse pins, `sx-stackoverflow` at `25.6M`, `GAP-twitter`, `com-Friendster`, `MOLIERE_2016`) use distributed `device_init_bisect.cu` rather than `solve_coarsest_batched_gpu`. Raising the cap to `64M` slowed `soc-LiveJournal1` and `sx-stackoverflow` by `2.0x-2.3x` for `-0.28% / +0.62%` cut.
- **Single-GPU / small-graph high-$k$ overhead:** Early single-GPU folding now brings `web-Google k=2` (`4.8M` pins) to `1.57 s` (`cut 4,856`), matching 32-core `Mt-KaHyPar Default` (`1.58 s`, `cut 5,642`), while `web-Google k=16` (`2.56 s` vs. `1.71 s`) still spends noticeable time in small-graph kernel/collective launches.

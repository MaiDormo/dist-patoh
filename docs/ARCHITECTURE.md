# How GLADIUS Works

GLADIUS is a distributed, GPU-resident multilevel hypergraph partitioner written in **C++17, CUDA, NCCL, and MPI**. It targets large web, social, and scientific hypergraphs that do not fit on a single GPU, where moving edges over the network often costs more than local GPU compute.

The design follows directly from those limits: keep data compact in HBM, avoid global arrays of size `n` or `nnets`, keep inner loops on-device, and send bytes across InfiniBand only when they change.

---

## 1. The Problem GLADIUS Solves

Given a MatrixMarket matrix representing a hypergraph $H = (V, E)$ in the **row-net model**:

- Each **row** is a vertex $v \in V$ ($n$ vertices).
- Each **column** is a hyperedge (net) $e \in E$ ($m$ nets).
- Each nonzero $(r, c)$ is a **pin** connecting vertex $r$ to net $c$.

The goal is to split the vertices into $k$ balanced parts so that no part exceeds $(1 + \varepsilon) \cdot W_{\text{total}} / k$ total vertex weight while cutting as few connections as possible:

- **Hyperedge cut ($k = 2$):** weight of nets that touch both sides.
- **Connectivity / `km1` ($k > 2$):** $\sum_{e \in E} \max(0, \lambda(e) - 1)\,w(e)$, where $\lambda(e)$ is how many distinct parts net $e$ touches. This directly models total cross-rank communication volume in parallel sparse matrix-vector multiply.

All baseline comparisons are cross-checked by a standalone scorer (`apps/score_part.cpp`) under this exact same model.

---

## 2. The Big Picture: A GPU-Resident Multilevel Loop

Once the initial MatrixMarket slice lands on GPU memory, GLADIUS drops the host copy completely and never moves the graph back to CPU RAM until you ask to export labels.

```mermaid
flowchart LR
    subgraph Host["Host (Level 0 only)"]
        L["Parallel MTX loader<br/>or RMAT generator"]
    end

    subgraph GPU["GPU-Resident Multilevel Engine"]
        direction LR
        U["Upload slice &<br/>free host copy"]
        INC["Build vertex-to-net<br/>CSR on GPU"]
        C["Coarsen<br/>(community, 3-tier hash,<br/>hairball rules)"]
        S["Coarsest Solver<br/>(1D spectral, GGGP,<br/>deep FM/2-opt)"]
        R["Uncoarsen & Refine<br/>(Jet 1-byte sigs, delta sync,<br/>multi-pocket FM)"]
    end

    L --> U --> INC --> C --> S --> R
    R -. "Adaptive V-cycle<br/>(gain >= 1%, cap 12)" .-> C
```

Why this works so well:

1. **Compact ingest:** `load_and_slice_mtx_parallel()` reads only each rank's slice (with optional on-disk CSR caching via `DIST_PATOH_CSR_CACHE`, which turns a 30-second ASCII parse of `sk-2005` into a 0.5-second binary read).
2. **One graph in memory:** Right after `upload_from_host()`, the host `DistGraph` is freed. Inside the V-cycle stack, intermediate levels **defer** building their vertex-to-net incidence CSR until uncoarsening actually reaches them, cutting peak live HBM by up to ~40% on billion-pin graphs (`36.6 GB/GPU` on 3.60B-pin `com-Friendster`).
3. **Adaptive V-cycles:** By default GLADIUS runs direct $k$-way partitioning up to $k = 64$ (switching to recursive bisection with optional communicator splitting via `--deep-mgp 1` for $k > 64$ or `--rec 1`). Extra V-cycles keep running only while balanced quality improves by at least 1%, up to `--vcycles` (default 12).
4. **Determinism by construction:** Coarsening tie-breaks use pair-symmetric hashes, and `eval_gpu` emits a 64-bit `part_hash` across all ranks so you can verify bitwise parity across NVLink, flat IB, and two-tier runs.

---

## 3. How the Graph Lives Across GPUs (No Global `[n]` or `[nnets]` Arrays)

Real power-law graphs break naive partitioning layouts. A single high-degree vertex in `GAP-twitter` or `sk-2005` can connect to hundreds of thousands of others, so placing that entire net on one GPU blows up memory and compute balance. GLADIUS splits nets into two categories:

```mermaid
flowchart TB
    subgraph R0["GPU 0: owns vertex range 0"]
        O0["Owned small nets (<= 64 pins)<br/>stored whole on majority owner"]
        H0["Hub net shards (> 64 pins)<br/>only GPU 0's local pins"]
        I0["Local incidence CSR<br/>vertex -> net"]
    end

    subgraph R1["GPU 1: owns vertex range 1"]
        O1["Owned small nets (<= 64 pins)<br/>stored whole on majority owner"]
        H1["Hub net shards (> 64 pins)<br/>only GPU 1's local pins"]
        I1["Local incidence CSR<br/>vertex -> net"]
    end

    O0 <-. "Sparse vertex halo<br/>(ghost_gid only)" .-> O1
    H0 <-. "NCCL hub reduction<br/>(compact wire counts)" .-> H1
```

- **Vertices** are sliced into contiguous 1D blocks (`v0[r] <= v < v0[r+1]`).
- **Small nets ($\le 64$ pins)** stay **whole** on the single rank that owns the most of their pins. Most hyperedges fall here, so computing their side counts stays local and fast.
- **Hub nets ($> 64$ pins)** are **sharded**: each GPU keeps only the pins belonging to its own local vertices. During refinement, GPUs exchange compact per-hub pin counts rather than moving giant pin lists around.
- **Sparse vertex halos (`device_halo.cu`):** A GPU only caches remote vertex IDs (`ghost_gid`) that actually touch one of its local owned nets. Nothing scales as $O(n)$ per GPU.
- **Grow-only device memory pool (`device_comm_pool.cu`):** `DevBuf` wraps HBM allocations in a move-only pool capped at ~87.5% of device VRAM (`DIST_PATOH_MEMPOOL_MB` overrides it), eliminating repeated `cudaMalloc` / `cudaFree` stalls across V-cycle levels.

---

## 4. Coarsening: Shrinking Billion-Pin Graphs Without Losing Structure

Coarsening merges tightly connected vertices into super-vertices level by level until the graph is small enough to solve globally. The main parts are:

1. **Optional community guidance (`--comm 1`):** On fine graphs ($n \ge 4096$), a fast GPU label-propagation pass tags rough communities so early heavy-edge merges avoid gluing unrelated regions together.
2. **3-tier hash aggregation (`device_coarsen.cu`):** Rating 2-hop neighbors of a vertex with degree 10 vs. degree 100,000 needs very different hardware strategies:
   - **Tier 1 (Warp):** 256-slot shared-memory hash per warp, 4 warps/CTA with persistent work-stealing. Handles the common case at high occupancy.
   - **Tier 2 (Block):** 2048- or 4096-slot dynamic shared-memory hash per CTA (up to 64 KiB) for higher-degree super-vertices.
   - **Tier 3 (Exact overflow):** Deterministic sort-and-reduce overflow kernels so no candidate is ever silently dropped.
   
   Merges are normalized by combined weight ($w_r + w_c$) and resolved with deterministic mutual pairing, hub-anchor `atomicMax`, and a secondary sink retry so graphs shrink cleanly without creating bloated giant clusters.
3. **Dense-hairball adaptation (`9847dea`):** Social graphs like `GAP-twitter` can collapse from 40M vertices down to roughly 1,200 super-vertices while still carrying 700M+ pins. At that point almost every vertex touches thousands of nets, well past the top-256 nets inspected per member (`kMaxNetsPerMember`). On these dense cores (`total_pins >= 15M` and `avg_deg >= 512`), GLADIUS applies two changes together:
   - Caps `max_small` to `16` (or `8` above `avg_owned_deg >= 2048`) so millions of noisy, truncated size `9..64` nets stop being shipped across IB and sorted on every level.
   - Allows up to **6 matching passes** per level (when $n \le 524,288$) instead of 3, packing far tighter clusters before contracting.
   
   Together, on 3-seed `GAP-twitter` (`2+2 IB`), they cut runtime by **6.7%**, improved cut quality by **34.9%**, and dropped peak VRAM by **470 MB**, while leaving non-hairball graphs like `kmer_V2a` bitwise unchanged.

During contraction (`device_contract.cu`, `device_dedup.cu`), coarse small-net metadata and pins are wire-packed (`uint8_t` lengths when unit-weighted and `<= 255`, `uint16_t` pins and 6-byte hub routes once `n <= 65,536`) before crossing the network.

---

## 5. Solving the Coarsest Problem

When coarsening finishes, the graph is small enough to inspect globally, so the solver runs multiple candidate methods rather than relying on a single greedy pass.

- **Single-GPU batched portfolio (`device_coarsest_gpu.cu`):** When the coarse graph fits the replication guard (`nnets <= 2.5M`, `pins <= 16M`) and is unsharded (`n <= 2048`), one GPU evaluates up to **128 candidates in parallel** across CTAs:
  - **1D spectral (`spec`):** Dipole and Fiedler normalized hypergraph Laplacian iterations.
  - **Greedy graph growing (`gggp`):** Multi-start BFS-farthest growing followed by exact shared-memory FM.
  - **Diverse top-$K$ polish (`device_coarsest_polish.cu`):** Picks Hamming-diverse winners (so it doesn't waste time polishing clones) and runs deeper FM, 2-opt swaps, and relaxed-balance escape kicks.
- **Parallel $k$-way tree init:** For $k > 2$, `coarsest_kway_init_parallel_rep()` assigns independent branches of the recursive bisection tree to different GPUs in lockstep (`MPI_Allgatherv` per tree depth), cutting `ms_init` by `1.86x` on `kmer_V2a k=64`.
- **Early single-GPU folding for $k = 2$ (`073232e`):** Once a `k=2` graph drops below **`256K` vertices, `1M` nets, and `8M` pins** (and fits within `total_vram / 12` for 64 GB A100 safety), the cost of InfiniBand barriers beats the cost of math. Each GPU replicates the small graph, runs the rest of the V-cycle locally with a distinct share of seeds (`init_seeds / nranks`), and broadcasts the best balanced cut across all ranks. *(We tested folding `k > 2` and `32M`-pin cores too, and pruned both: `k > 2` lost tree-parallel init, and `32M` pins threw away too much HBM bandwidth.)*
- **Dense coarse fallback:** Graphs whose coarsest core still exceeds `16M` pins (such as `soc-LiveJournal1` or `GAP-twitter`) stay distributed and run `device_init_bisect.cu` instead of copying tens of millions of pins onto one GPU.

---

## 6. Refinement & Dirty-Only Delta Sync

Unpacking back up the hierarchy, each level projects the coarse partition onto its fine vertices and applies three layers of refinement:

1. **Jet parallel refinement (`device_refine.cu`, `device_refine_kway.cu`):** Evaluates candidate moves in degree buckets using **1-byte packed 2-way signatures** (`loc_sig_pk8`, 4+4-bit counts) and L2-resident 1-bit partition bitsets so HBM traffic stays minimal.
2. **Gain-per-weight rebalancing:** A 64-bucket priority scheme repairs any imbalance above $\varepsilon$ by moving the highest-gain (or lowest-loss-per-weight) boundary vertices first.
3. **Multi-pocket localized FM (`device_refine_fm*.cu`):** Grows bounded boundary pockets (up to 255 vertices per pocket), colors conflicting pockets into waves, and runs exact move-gain sequences in shared memory.

### Why Multi-Node Refinement Stopped Being Wire-Bound

During iterative refinement, typically less than 1% of boundary entries change between rounds, yet earlier versions resent full halo and net-signature arrays on every pass.

```mermaid
sequenceDiagram
    participant G0 as GPU 0 (sender)
    participant G1 as GPU 1 (receiver)

    Note over G0,G1: Round 0 (prime cache)
    G0->>G1: Full snapshot (all boundary entries)
    Note over G0,G1: Both store copy in HBM

    Note over G0,G1: Round 1+ (dirty-only delta, ~0.6% changed)
    G0->>G1: Only changed (slot, new_value) pairs
    Note over G1: Overwrite dirty slots in place (exact same bytes!)

    Note over G0,G1: On FM rollback
    G0-->>G0: Invalidate cache -> next round re-primes cleanly
```

Sending only changed `(slot, value)` pairs keeps the receiver state bitwise identical (`part_hash` unchanged) and gave the largest multi-node InfiniBand speedups:

- **K-way boundary net masks (`64e8168`):** Only `0.62%` of entries changed per delta call on `kmer_V2a k=64`, cutting wire traffic from **`81.7 GB → 27.9 GB/rank` (`-65.8%`)** and total IB runtime by **`-22.8%`**.
- **2-way net signatures & vertex partition halos (`a976e07`):** Packs changed `u8` values as `(slot << 8) | val` in one `int32` (and `i32` signatures in one `int64`), gated to halos with `max_rank_n_send >= 4096` so tiny coarse pulls stay on zero-`MPI_Alltoall` `device_alltoallv_known`. Cut `2+2 IB` refinement time by **`-23.5%` on `soc-LiveJournal1`** and **`-18.1%` on `GAP-twitter`**.
- **1-byte halo & 4-byte prio-free gain pulls:** Shrinks partition halo pulls to `uint8_t` and drops the redundant 4-byte priority hash from Jet `cgp` pulls (reconstructed cheaply on the receiver).

---

## 7. Multi-Node Transport (`device_comm*.cu`)

`DeviceComm` hides topology differences behind one collective interface:

- **Flat NCCL over NVLink or IB/GDR (default):** Direct GPU-to-GPU `alltoallv`. Verified on 2 physical H200 nodes (`isarco01` + `isarco02`, 200 Gb/s IB + GPUDirect RDMA) with exact `part_hash` parity vs. single-node `4× NVLink`.
- **Two-tier hierarchical collectives (`--two-tier 1`):** Splits homogeneous multi-node jobs into intra-node NVLink (`node_comm`) and inter-node IB (`bridge_comm`). At `S=2` GPUs/node, flat IB consistently beat two-tier because extra packing plus the Hop 1 NVLink staging cost outweighed fan-out savings. Always benchmark both `0` and `1` at `S=4` (`np=16, 32, 64` on Leonardo).
- **MPI-3 RMA count exchange (`--rma-counts`):** Switches automatically from `MPI_Alltoall` to one-sided `MPI_Win_fence` + `MPI_Put` at `P >= 32`. Verified clean and deterministic over real IB/OpenMPI.
- **Large-scale safeguards:** Constant-SMEM fallbacks above 256 ranks and chunking for payloads exceeding signed 32-bit `INT_MAX`.
- **Traffic simulation (`--host-comm 1`):** Routes payloads through host MPI so >4 logical ranks can share one node's GPUs when testing collective patterns.

---

## 8. Source Map

| Path | What it owns |
|---|---|
| `src/mpi/` | Parallel MatrixMarket / RMAT host loader and compact `DistGraph` slicing |
| `src/gpu/device_dist_graph.{hpp,cu}` | `DevBuf` RAII pool wrapper, `DeviceDistGraph`, host upload, GPU incidence CSR |
| `src/gpu/device_comm*.{hpp,cu}` | NCCL/MPI setup, grow-only mempool, RMA count exchange, flat & two-tier routing |
| `src/gpu/device_halo.cu`, `device_net_plan.cu` | Sparse vertex halos (with dirty-delta `u8` pulls) and net communication plans |
| `src/gpu/device_community.cu`, `device_coarsen.cu`, `device_contract.cu`, `device_dedup.cu` | Community detection, 3-tier hash rating, hairball coarsening, wire-packed contraction, dedup |
| `src/gpu/device_init_bisect.cu`, `device_coarsest_{gpu,polish}.cu` | Distributed initial bisection and batched GPU coarsest solver (`spec`, `gggp`, deep polish) |
| `src/gpu/device_refine*.{hpp,cu}` | Jet refinement, 64-bucket rebalancing, dirty-delta masks/sigs, multi-pocket FM |
| `src/gpu/device_vcycle*.{hpp,cu}` | Adaptive V-cycle loop, early `k=2` fold, parallel $k$-way coarsest tree, GPU metrics |
| `src/io/` | Standalone CPU MatrixMarket/CSR helpers and `score_part` metrics |
| `apps/` | `eval_gpu` (multi-GPU CLI), `score_part` (baseline-agnostic scorer), optional `zoltan_part` |
| `tests/gpu_self_check.cpp` | End-to-end correctness, emulated multi-node lanes, and bitwise determinism suite |

---

## 9. Known Limitations & Next Milestones

- **Physical scaling beyond 2 nodes:** Verified on `2+2` H200 NVL over 200 Gb/s IB + GDR (and `4× NVLink`). Multi-node scaling at `np=4, 16, 32, 64` on CINECA Leonardo Booster (`4× A100-64GB` + `4× HDR100` per node) is scripted in [`scripts/cluster/leonardo_scale.sbatch`](../scripts/cluster/leonardo_scale.sbatch) and ready to run.
- **Dense coarsest cores:** Graphs whose coarsest core remains above `16M` pins (`soc-LiveJournal1`, `GAP-twitter`, `com-Friendster`, `MOLIERE_2016`) use distributed `device_init_bisect.cu` rather than single-GPU replication.
- **Small-graph high-$k$ launch overhead:** At `web-Google k=16` (`4.8M` pins), GLADIUS (`2.56 s`) still trails 32-core `Mt-KaHyPar Default` (`1.71 s`) due to small-graph kernel and collective launch latency.
- **Straggler wait & compute–comm overlap:** On skewed web graphs like `sk-2005`, one heavy rank can hold peers idle at collective barriers. Overlapping interior local computation with boundary IB transfers on separate CUDA streams is the next major architectural opportunity.

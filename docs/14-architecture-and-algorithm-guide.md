# `dist-patoh`: Plain-English Architecture & A-to-Z Algorithm Guide

This guide explains **everything `dist-patoh` does from A to Z** without assuming you already know hypergraph theory, MPI programming, or GPU kernels. Every technical term is defined when it first appears, illustrated with a small concrete example, linked directly to the exact line in the source code, and credited to the research papers and project reports behind it.

---

## Quick Map of the System

At the highest level, `dist-patoh` cuts a huge network of objects ("vertices") and multi-way connections ("nets" or "hyperedges") into $k$ balanced groups across multiple machines (**MPI ranks**) and optional **NVIDIA GPUs (CUDA)** so that as few connections as possible cross between different groups.

```mermaid
flowchart TD
    A["1. Load MatrixMarket File on Rank 0"] --> B["2. Build CSR Graph and Slice Across MPI Ranks"]
    B --> C["3. Top-Level k-Way Driver"]
    C --> D["Recursive Bisection: Split Into 2 Halves Repeatedly"]
    D --> E["V-Cycle Loop and Cut-Overlay Ensemble"]
    E --> F["Coarsening: Merge Tightly Connected Vertices"]
    F --> G{"Small Enough for One Machine?"}
    G -- "No" --> F
    G -- "Yes" --> H["Base Case: Gather to Ranks and Solve Exactly"]
    H --> I["Uncoarsening: Unpack Groups Level by Level"]
    I --> J["Parallel Jet Refinement and Boundary Polish"]
    J --> K["WHFC Max-Flow Cut Improvement"]
    K --> L{"More Coarse Levels?"}
    L -- "Yes" --> I
    L -- "No" --> M["k-Way Topology Mapping and Volume Polish"]
```

---

## Before We Start: Plain-English Glossary & A 6-Vertex Toy Example

Imagine 6 friends (`0, 1, 2, 3, 4, 5`) who belong to 4 group chats (`Chat A, Chat B, Chat C, Chat D`):

- **Chat A:** `{0, 1, 2}`
- **Chat B:** `{1, 2}`
- **Chat C:** `{2, 3}`
- **Chat D:** `{3, 4, 5}`

We want to split the 6 friends onto **2 servers** (Part `0` and Part `1`), ideally 3 friends per server, so that as few group chats as possible get split across both servers.

```mermaid
flowchart LR
    subgraph "Part 0 (Friends 0, 1, 2)"
        v0((0)) --- netA["Chat A: weight 1"]
        v1((1)) --- netA
        v2((2)) --- netA
        v1 --- netB["Chat B: weight 1"]
        v2 --- netB
    end
    v2 --- netC["Chat C (CUT!): weight 1"]
    netC --- v3((3))
    subgraph "Part 1 (Friends 3, 4, 5)"
        v3 --- netD["Chat D: weight 1"]
        v4((4)) --- netD
        v5((5)) --- netD
    end
```

Notice what happens here:
- `Chat A` and `Chat B` stay completely inside Part `0`.
- `Chat D` stays completely inside Part `1`.
- Only `Chat C` has members in both Part `0` (friend `2`) and Part `1` (friend `3`). So the **cut** is `1`.

Here are the terms our codebase uses for every piece of that picture:

| Term in Code                            | Plain-English Meaning                                                                                                                                                         | In Our 6-Friend Example                                                                                           |
| :-------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- |
| **Vertex** (`v`)                        | An item being assigned to a group (graph node, sparse matrix row, circuit cell).                                                                                              | Friends `0` through `5` ($n = 6$).                                                                                |
| **Vertex weight** (`vw`)                | How "heavy" or expensive a vertex is (used to keep partitions balanced).                                                                                                      | Each friend has weight `1` (total `6`).                                                                           |
| **Net / Hyperedge** (`e`)               | A connection that can link **2 or more** vertices at once (unlike an ordinary graph edge, which only links 2).                                                                | Chats `A, B, C, D` ($m = 4$).                                                                                     |
| **Net weight** (`hw`)                   | How costly it is to split that net across multiple groups.                                                                                                                    | Each chat has weight `1`.                                                                                         |
| **Pin**                                 | One vertex's membership inside one net. A net of size `3` has `3` pins.                                                                                                       | Chat `A` has `3` pins (`0, 1, 2`). Total pins = `10`.                                                             |
| **Pin count / Net size**                | Total number of vertices inside a net. Written `size(e)`.                                                                                                                     | `size(A) = 3`, `size(B) = 2`, `size(C) = 2`, `size(D) = 3`.                                                       |
| **Hub / Power-law net**                 | A giant net connected to thousands of vertices (e.g., an admin group or a matrix column with many nonzeros).                                                                  | Imagine a company-wide chat with 50,000 people.                                                                   |
| **Cut** (Cutsize)                       | Total weight of all nets that touch **more than 1 part**.                                                                                                                     | `1` (only Chat `C` spans Parts `0` and `1`).                                                                      |
| **SOED / Connectivity ($\lambda - 1$)** | When splitting into $k > 2$ parts, if a net touches $\lambda$ different parts, it pays $(\lambda - 1) \times w(e)$. Captures total communication volume better than pure cut. | For $k = 2$ parts, $\lambda - 1$ is identical to cut (`1`).                                                       |
| **Imbalance ($\varepsilon$)**           | How far the largest part is allowed to exceed the ideal average weight $(W_{\text{total}} / k) \times (1 + \varepsilon)$.                                                     | Ideal is `3`; with $\varepsilon = 0.03$, max allowed is `3.09`.                                                   |
| **Gain** (`gain(v)`)                    | How much the cut (or SOED) drops if we move vertex `v` to another part. Positive gain = good move!                                                                            | Moving friend `2` from Part `0` to `1` fixes Chat `C` (`+1`) but splits Chats `A` and `B` (`-2`), so `gain = -1`. |
| **CSR (Compressed Sparse Row)**         | Packing jagged lists into two flat arrays (`offsets` + `data`) so CPUs/GPUs read contiguous memory fast.                                                                      | Described in Section B.                                                                                           |
| **MPI Rank**                            | One independent worker process (on one CPU socket or one cluster node) communicating over MPI messages.                                                                       | e.g., `4` ranks splitting a big graph across machines.                                                            |

> [!NOTE]
> **Why hypergraphs instead of ordinary graphs?**
> In a sparse matrix or circuit, one column/wire connects many vertices at once. Turning a 5-vertex net into an ordinary graph creates 10 pairwise edges (a "clique") and distorts the true communication cost—splitting a 5-pin net into two sides only crosses the boundary **once** in reality, not 4 or 6 times. See [docs/02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md) for a side-by-side comparison of PaToH, KaHyPar, Zoltan PHG, and Parkway.

---

## Section A: The Multilevel Framework (Big Picture)

**What problem does this solve?**
Trying to directly optimize a graph with 10 million vertices by moving one vertex at a time is like trying to sort a pile of sand with tweezers—you get trapped in tiny local dead ends and never see the big picture.

**Plain-English intuition (Zoom Out, Solve, Zoom Back In):**
Every modern partitioner—from **PaToH** (`patoh_manual.pdf`) and **KaHyPar** to `dist-patoh`—uses the **Multilevel Paradigm**:
1. **Coarsening (Zoom Out):** Repeatedly glue strongly connected vertices into bigger "super-vertices" (clusters), shrinking a 10-million-vertex graph down until only a few hundred super-vertices remain.
2. **Initial / Base Partitioning (Solve the Small Map):** Because the shrunken graph is tiny, we can split it carefully on a single machine (or small subset) using slower, higher-quality heuristics.
3. **Uncoarsening & Refinement (Zoom Back In & Polish):** Step backward through every saved shrinkage level. Break each super-vertex back into its original pieces (inheriting the parent's group assignment), then nudge boundary vertices back and forth to clean up any rough edges exposed at the finer resolution.

In [eval_dist_mpi.cpp](file:///home/elia/university/dist-patoh/test/apps/eval_dist_mpi.cpp#L318) (`main`), execution runs through [run_partition](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L630), which drives recursive 2-way splits (`bisect` / `label_rec`) followed by a final $k$-way cleanup.

**References:**
- *PaToH User Manual (`patoh_manual.pdf` §2–3)* — original multilevel hypergraph partitioning pipeline.
- Schlag et al. (*arXiv:1511.03137*), *KaHyPar* — high-quality n-level/multilevel hypergraph partitioning (summarized in [docs/02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md)).

---

## Section B: Loading & CSR Representation (`hypergraph.cpp`)

**What problem does this solve?**
A MatrixMarket (`.mtx`) file stores nonzeros as `(row, col)` pairs. This code uses the **column-net model**: each matrix **row** is a vertex, each matrix **column** is a net, and a nonzero at `(r, c)` means vertex `r` is a pin of net `c`. `build_hypergraph` (`hypergraph.cpp:4`) sets `nverts = nrows` and `nnets = ncols`, and [docs/09-test-matrices.md](file:///home/elia/university/dist-patoh/docs/09-test-matrices.md) uses the same mapping. For a symmetric matrix the transpose yields the same partition with rows and columns swapped, so the distinction only matters for non-symmetric input. Storing a separate C++ `std::vector` for every vertex and net would waste huge amounts of memory and scatter data across RAM.

**Plain-English intuition:**
Instead of thousands of tiny dynamic arrays, **Compressed Sparse Row (CSR)** glues all lists end-to-end into one giant array and keeps a tiny second "index bookmark" array saying where each item's slice begins and ends.

Using our 6-friend example (`Chat A = {0,1,2}`, `Chat B = {1,2}`, `Chat C = {2,3}`, `Chat D = {3,4,5}`):
- Flat pin list `pins`: `[0, 1, 2,  1, 2,  2, 3,  3, 4, 5]`
- Net start bookmarks `hstarts`: `[0, 3, 5, 7, 10]`
  So Chat `0` owns positions `0..2`, Chat `1` owns `3..4`, Chat `2` owns `5..6`, Chat `3` owns `7..9`.

**How our code implements it:**
1. **Distributed MPI loader ([load_and_slice_mtx](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1051) called by [build_initial_graph](file:///home/elia/university/dist-patoh/test/apps/eval_dist_mpi.cpp#L303)):** Only Rank `0` opens and parses the `.mtx` file (`FastLineReader` + `parse_next_int`) directly into column-oriented CSC (`e_ptr`, `e_pins`), skipping unused `double` values and row-CSR copies, deduplicating column pins in place, scattering each rank's net slices via `MPI_Scatterv`, and freeing the full-graph CSC immediately before building local incidence lists.
2. **Serial dual-CSR builder ([load_matrix_market](file:///home/elia/university/dist-patoh/test/src/mm_loader.cpp#L9), [build_hypergraph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/hypergraph.cpp#L4), [build_hypergraph_csr](file:///home/elia/university/dist-patoh/test/src/dist_patoh/hypergraph.cpp#L90)):** Used by single-process utilities and coarsest-level `gather_graph` to store both views at once:
   - **Net-to-Vertex CSR:** Given a net, list all its vertices ("pins").
   - **Vertex-to-Net CSR:** Given a vertex, list all nets touching it ("incidents").

---

## Section C: Distributed Graph Layout & MPI Communication (`mpi_dist.*`)

**What problem does this solve?**
A 100-million-pin hypergraph may not fit in one machine's memory, and copying every net onto every machine explodes RAM and network traffic whenever a giant "hub" net touches half the graph.

### 1. Ownership Model: Majority-Owner Small Nets + Sharded Hubs

**Plain-English intuition:**
Suppose we split the vertices into contiguous ranges across `nranks` machines, stored in an array `v0` of length `nranks + 1`: rank `r` owns every vertex `v` where `v0[r] <= v < v0[r+1]`.

How should we store nets? There are two extremes in prior systems:
- **2D / Full sharding (Zoltan PHG / Parkway):** Split every net everywhere. Great for giant hubs, noisy for small 2- or 3-pin nets because even tiny nets require cross-machine coordination.
- **Pure owner-based storage:** Store each net whole on one machine. Great for small nets, disastrous when a 100,000-pin hub forces one rank to hold 100,000 non-local entries.

In [load_and_slice_mtx](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1051) (and [slice_hypergraph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L745) for in-memory graphs), `DistGraph` ([mpi_dist.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L180-L222)) uses a **hybrid design**:
- **Small Owned Nets (`size(e) <= hub_cap`, default `64`):** Placed whole (`owned_ids` / `owned_pins`) on **one owner rank** chosen as whichever rank already owns the *most* vertices of that net ("majority-pin owner"). That maximizes the chance a small net stays mostly local!
- **Sharded Hub Nets (`fanout && size(e) > hub_cap`):** Marked `sharded[e] = 1`. Rank `r` *only* stores the subset of `e`'s pins that live in its own range `v0[r] .. v0[r+1] - 1` inside `hub_ids` / `hub_pins`. No single rank ever gets overloaded by a giant hub.
- **Vertex Incidence (`inc`):** Each rank stores the list of net IDs touching its own vertices.

```mermaid
flowchart LR
    subgraph "Small Net e1: pins 1, 2, 10 (Majority on Rank 0)"
        R0S["Rank 0 owned_pins: stores ALL pins 1, 2, 10"]
        R1S["Rank 1: stores nothing for e1 pins"]
    end
    subgraph "Hub Net e2: size > 64 (Sharded across ranks)"
        R0H["Rank 0 hub_pins: stores only e2 pins in Rank 0"]
        R1H["Rank 1 hub_pins: stores only e2 pins in Rank 1"]
    end
```

### 2. Saturated Ghost Cache (`g0`, `g1`) & Exact $O(1)$ Local Gain

**What problem does this solve?**
When Rank `0` considers moving vertex `v` from Part `0` to Part `1`, how does it know whether moving `v` will cut or uncut a net `e` that also has pins on Ranks `1, 2, 3`—without sending an MPI message over the network for every single candidate vertex?

**Plain-English intuition (You Only Need to Count `0, 1, 2+`!):**
Think back to our 6-friend example. Suppose friend `2` (currently on Server `0`) wants to move to Server `1`, and is connected to `Chat A`. To know whether moving friend `2` changes whether `Chat A` is cut, do we need to know if `Chat A` has `500` people or `501` people on Server `0`? **No!** We only need to know three possibilities for each side: **`0` pins**, **`1` pin** (meaning *this vertex is the very last pin keeping this side alive!*), or **`2+` pins** (meaning even if this vertex leaves, that side still has someone left).

Therefore, in [DistGraph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L180-L222), alongside every local incidence slot `(li, j)`, Rank `r` caches two single-byte numbers `(g0, g1)`:
- `g0`: pin count of net `e` in Part `0`, **saturated (capped) at `cap = max(2, bins)`** (`255` means uninitialized).
- `g1`: pin count of net `e` in Part `1`, capped at `cap`.

With `g0` and `g1` cached right beside the vertex, [ghost_gain](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1927) computes the **exact** 2-way gain in $O(1)$ time with zero network calls:
- Moving `v` out of Part `0` into Part `1`:
  - Net becomes **uncut** (saves `+w(e)`) if and only if `g0 == 1` and `g1 > 0` (`v` was the sole remaining pin on side `0`!).
  - Net becomes **newly cut** (loses `-w(e)`) if and only if `g1 == 0` (and net has $\ge 2$ pins total, because side `1` used to be empty!).

Whenever a batch of vertices actually moves, [refresh_ghosts](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1859) skips nets whose state cannot possibly have changed (`slack_filter`), sums up hub fragment counts with `MPI_Allreduce`, multicasts owned-net updates, and patches `g0`/`g1` using a cached [LocalNetSlotIndex](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L180-L191) (`g.slot_idx`): instead of rescanning the full local `inc` table to map net IDs back to `(li, j)` slots on every Jet wave, `DistGraph` caches that inverse index once across waves and only invalidates it when `inc` changes (`finish_slice` or `rebuild_incidence_from_nets`).

### 3. Two-Level Bridge Collectives & ZigZag Delta-Varint Compression

**What problem does this solve?**
On a cluster with 4 nodes and 8 ranks per node (32 ranks total), naive `MPI_Alltoallv` sends $32 \times 32 = 1024$ tiny messages across the network switch, mostly between ranks sitting on the exact same node or sharing empty payloads.

**Plain-English intuition (`TopoComms` + Wire Compression):**
Instead of 32 people across 4 buildings mailing individual postcards to all 32 people, each building picks **1 mailroom clerk** (`bridge_comm` connecting Rank `0` of each node).
1. **Gather locally:** Ranks inside each node drop their messages in shared node memory (`intra_comm`).
2. **Cross-node send:** Only the mailroom clerks exchange combined bundles across nodes (`bridge_comm`).
3. **Deliver locally:** Each clerk hands received bundles to local ranks (`intra_comm`).

Additionally, inside [alltoallv_net_multicast](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L476), sorted net-ID lists transmitted during `--topo-dedup` (multi-version pin deduplication) are compressed with **ZigZag + Delta-Varint encoding**: instead of sending `[100000, 100002, 100005]` as three 4-byte or 8-byte integers, we send the differences `[100000, +2, +3]` in 1–2 bytes each! General integer shuffles go through [alltoallv_ints](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L340).

**References:**
- Trifunovic (2004), *Parkway*, and Devine et al. (IPDPS 2006), *Zoltan PHG* — distributed pin/hyperedge partitioning strategies (compared in [docs/02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md)).
- Project architecture notes on `TopoComms` and `--topo-dedup`: [docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md), [docs/11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md).

---

## Section D: Coarsening & Hub-Skew Protections (`mpi_coarsen.cpp`, `mpi_spectral.cpp`)

**What problem does this solve?**
Real-world hypergraphs (especially web graphs, social networks, and circuit power networks) are **power-law skewed**: 99% of vertices touch small nets, while a few massive "hub" nets touch 100,000 vertices. Naive coarsening creates "snowballs" (one giant super-vertex swallows everything else) or spends 90% of runtime scanning giant nets over and over.

### 1. Heavy-Edge Rating & Distributed Owner-Pair Coarsening

**Plain-English intuition:**
Which two vertices should we glue together first? Two vertices that share many heavy, **small** nets! Sharing a 2-person chat is strong evidence two vertices belong together; sharing a 50,000-person company chat tells us almost nothing. So the standard **heavy-edge inner product** gives each net `e` a score proportional to `w(e) / (size(e) - 1)` (the classic PaToH heavy-edge metric).

In our distributed code ([coarsen_once_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L2181) via [coarsen_once](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L2390)), coarsening runs across ranks using two complementary matchers:

1. **Cluster / Rating Rounds ([cluster_rounds](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1373)):** Every vertex scores neighbor candidates via shared nets (accelerated on GPU by `pass_gpu` when CUDA is enabled) and proposes merges up to a per-cluster weight cap (`vw` limit) so no snowball forms.
2. **Owner-Pair Handshake ([owner_pair_round](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L561)):** Because vertex `u` might live on Rank `0` while its best match `v` lives on Rank `1`, ranks exchange lightweight merge proposals across MPI:

```mermaid
sequenceDiagram
    participant R0 as Rank 0 (owns vertex u)
    participant R1 as Rank 1 (owns vertex v)
    R0->>R1: Propose merge (u -> v, score, weight)
    R1->>R1: Pick best legal proposal per owned target v
    R1-->>R0: Acknowledge accepted (u, v) merges
    R0->>R0: Contract parents and assign coarse IDs
```

Options inside `owner_pair_round`:
- `--locality-boost`: Slightly prefers matching a vertex with a neighbor on the **same rank** when scores are close, keeping future communication lower.
- `--star-absorb`: Absorbs degree-1 pendant vertices ("leaves" hanging off a single neighbor) directly into their partner instead of wasting extra rounds on them.

### 2. Spectral Effective Resistance (`--eff-res` in `mpi_spectral.cpp`)

**What problem does this solve?**
Plain heavy-edge scoring treats all small nets equally: it cannot tell whether a net is a **redundant local triangle edge** (easy to recover if cut) or a **critical narrow bridge** holding two big regions together (expensive to recover if cut).

**Plain-English intuition (Elastic Rubber Bands):**
Imagine turning every hyperedge into a physical network of resistors (or rubber bands) and pulling gently in random directions. Two endpoints of a **redundant local triangle** wiggle together closely (low stretch = **low effective resistance**), whereas a **narrow bridge** gets pulled far apart across the two sides (high stretch = **high effective resistance**). Coarsening *across* a narrow bridge early would lock both sides into one cluster blindly, or conversely, penalizing high-stretch nets steers merges away from fragile bridges and toward dense clusters!

In [compute_eff_res_multipliers](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L23):
1. Initializes $D = 4$ random **Rademacher probes** (`+1` or `-1` vector coordinates per vertex).
2. Runs **Jacobi smoothing** iterations across hyperedges (averaging vertex potentials through incident nets).
3. For each net `e`, computes its `span2` (mean squared difference between the maximum and minimum probe values across `e`'s pins).
4. Scales the net's coarsening attraction by `1.0 / (0.15 + span2)`, clamped to `[0.25, 4.0]`. High-stretch bridges (`large span2`) get down-weighted!

### 3. Four Specialized Hub & Skew Protections

Real graphs trigger specific slowdowns that ordinary matching cannot clean up alone. `dist-patoh` handles each one explicitly:

1. **Structural Identical Twins (`--twin-contract` — [twin_contract_level](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1758)):**
   *Problem:* Two vertices connected to the **exact same set of nets** are functionally clones—any cut putting them in different parts can never help, and keeping both doubles work.
   *Solution:* Hash every vertex's sorted incident net list into a **128-bit signature**, verify exact equality of incident lists across ranks, and pre-contract identical twins before heavy rounds start.

2. **Degree-1 Spoke Folding ([spoke_contract_level](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1714)):**
   *Problem:* Vertices touching only **one** net (`degree = 1`) act like leaves dangling off a hub. Pairwise matching misses them whenever huge nets dominate.
   *Solution:* Fold degree-1 vertices touching the same net cleanly together right at the start of a level.

3. **2-Hop Sibling & Chunked Hub Leaf Pairing (`--twohop-dist` & `--hub-chunk` — [apply_twohop_dist](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L973)):**
   *Problem:* What if two vertices `A` and `B` are not connected by any small 2-pin net, *only* by sharing multiple giant hubs? Skipping hubs makes `A` and `B` blind to each other; expanding hubs naively takes $O(\text{size}(e)^2)$ time!
   *Solution:*
   - **Pivot-sibling 2-hop:** Pick representative pivot vertices inside hubs and pair siblings that visit the same 2-hop hubs.
   - **`--hub-chunk` + Weighted MinHash:** Inside hub nets, instead of testing all pairs, use **Weighted MinHash** sketching (each vertex picks minimum weighted-hash fingerprints across its incident nets, turning shared multi-hub overlap into an $O(1)$ signature match) and chunk local degree-1 hub leaves together in linear time.

4. **Parallel Net Deduplication (`--net-dedup` — [dedup_compact_nets](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1621)):**
   *Problem:* Once vertices merge into super-vertices in [contract_parents](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L481), many formerly distinct nets collapse onto the **exact same set of coarse super-vertices** (e.g., 50 identical wires between the same two clusters). Keeping 50 identical copies makes refinement 50x slower!
   *Solution:* Merge identical coarse nets into **one net whose weight equals the sum of their weights**, discarding size-1 collapsed nets in the same pass. To avoid wasted work, `coarsen_once_impl` skips building the vertex-to-net `inc` table inside `contract_parents` (`build_inc = !opt.net_dedup`) when `--net-dedup` is active, letting `dedup_compact_nets` build `inc` once after deduplication; moreover, `dedup_compact_nets` gathers surviving owned-net metadata in a single compact `MPI_Allgatherv` (plus one conditional hub `MPI_Bcast` when hubs exist) instead of running four full-net-count `MPI_Allreduce` arrays.

**References:**
- *PaToH* (`patoh_manual.pdf` §2–3 heavy-edge scoring); Trifunovic (2004), *Parkway* (distributed coarsening, see [docs/06-mpi-coarsening-schemas.md](file:///home/elia/university/dist-patoh/docs/06-mpi-coarsening-schemas.md)).
- *HyperEF / SHyPar* — spectral effective-resistance hyperedge weighting via low-dimensional smoothed random probes ([docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md)).
- Weighted MinHash sketching, twin contraction, net dedup, and 2-hop hub chunking: [docs/11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md).

---

## Section E: CUDA GPU Acceleration & Bit-Exact Parity (`mpi_cuda_kernels.cu`)

**What problem does this solve?**
Scanning a vertex's neighbor nets during coarsening (`pass_gpu`) or recomputing exact partition gains for every vertex (`eval_gains`) has huge data parallelism—millions of independent vertex lookups—but skewed vertices can have anywhere from `2` pins to `10,000+` pins!

### 1. Three-Tier Pin Classification (Why Skew Breaks Naive GPU Kernels)

**Plain-English intuition:**
On a GPU, 32 threads move in lockstep as a **warp**, and groups of warps form a **CTA (thread block)** sharing fast on-chip **shared memory**.
- If you give **1 thread per vertex**, a `10,000`-pin hub vertex stalls the entire warp while the other 31 threads wait idly (`com-youtube` bottleneck!).
- If you give **1 whole thread block per vertex**, millions of tiny `4`-pin vertices waste 99% of threads doing nothing!

So [classify_vertices_by_pin_tier](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L652) (inside [GpuClusterGraph::upload](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L685) / [GpuClusterGraph::propose](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L759) and setup helper [try_setup_gpu_cluster_level](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1176)) sorts vertices into **four execution paths** by incident pin count:

| Vertex Tier | Pin Count Condition | GPU Execution Resource | Hash Table / Probe Budget |
| :--- | :--- | :--- | :--- |
| **Small** | $\le 16$ (`kSmallPinCap = 16`) | 1 thread per vertex | Tiny per-thread register table |
| **Warp** | $17 \dots 192$ (`kWarpPinCap = 192`) | 1 warp (`32` threads) per vertex | `256`-slot shared hash, up to `256` probes |
| **CTA** | $193 \dots 16384$ (`kCtaPinCap = 16384`) | 1 full CTA block per vertex | `2048`-slot shared hash, cap at `s_used >= 1600`; overflows push onto `d_ovf_list` |
| **Persistent Global HBM Pool** | $> 16384$ or CTA hash overflow | Work-stealing CTAs (`k_cluster_propose_global`) | Sparse-reset HBM hash pool (`4K`–`256K` slots/CTA, $O(\text{touched})$ clear) |

**Why not just fall back to the CPU on overflows?**
Previously, any vertex exceeding `16384` pins or `1600` unique neighbor clusters in CTA shared memory (`out_overflow[li] = 1`) fell back to a single-threaded CPU `TouchAcc` loop ([score_vertex_on_cpu](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1235)). On power-law graphs, thousands of overflowing CTA/hub vertices serialized on 1 CPU core at host DRAM bandwidth instead of GPU HBM. Now [k_cluster_propose_global](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L402) keeps both static mega-hubs and dynamic CTA hash overflows on the GPU using a work-stealing pool of persistent CTAs, each backed by its own global-memory hash slice and a `pool_touched` list so resetting between hubs takes $O(\text{unique clusters})$ rather than clearing the whole table. Pool buffers are only allocated and launched when `num_ovf > 0` or `max_heavy_pins >= 1600` (so dense low-degree meshes pay zero overhead), keeping CPU fallback strictly as a last-resort guard if even a `256K`-slot HBM table fills.

Similarly, during refinement, [GpuJetGraph::eval_gains](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L867) calls [k_jet_eval_gains](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L562) to recompute gains across all local vertices in parallel on the GPU using the exact same `g0`/`g1` formulas as CPU `ghost_gain`.

### 2. Why `--cuda 0` and `--cuda 1` Match Bit-for-Bit

When GPUs use floating-point atomics (`atomicAdd`), thread scheduling makes addition order nondeterministic (`a + b + c` $\ne$ `(a + c) + b`). `dist-patoh` achieves **bit-exact parity** between CPU and CUDA on deterministic presets because:
- GPU kernels compute **integer gain / exact accumulation** or write into **deterministic per-vertex slots** and canonical tie-breakers (`rank`, `global vertex id`, fixed-precision/deterministic reductions), never relying on unordered cross-thread float accumulation for final selection.

**References:**
- Round 3 3-tier warp/CTA design and L40S benchmarks (`shipsec1` 5.03x coarsening speedup, `com-youtube` CTA stall fix): [docs/13-cluster-r3-cuda-report.md](file:///home/elia/university/dist-patoh/docs/13-cluster-r3-cuda-report.md).

---

## Section F: Base Case & Refinement (`mpi_refine.cpp`, `mpi_jet_par.cpp`, `mpi_whfc_flow.cpp`)

Once coarsening shrinks the graph down to the base size, we solve the tiny graph carefully and then polish the partition at every uncoarsening step back up to full size.

### 1. Base Case on One Machine (`gather_graph` & `fold_solve`)

**What problem does this solve?**
When only a few hundred super-vertices remain, network latency across MPI ranks dominates computation—it is vastly faster and higher quality to assemble the tiny graph in one place and polish it thoroughly.

**How our code implements it:**
- [gather_graph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_refine.cpp#L44) gathers the shrunk distributed graph cleanly onto ranks (using parallel multi-seed folds across ranks so different ranks can explore independent random seeds simultaneously!).
- [fold_solve](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_refine.cpp#L743) builds multiple **Greedy Hypergraph Growing (GHG)** seeds (start from a vertex and greedily pull in best-gain neighbors until half the weight is reached), sharpens them with **serial Fiduccia-Mattheyses (FM)** (move-and-lock passes with rollback to best prefix) and small **max-flow** cleanup, and picks the lowest-cut balanced result.

### 2. Parallel Jet Refinement (`jet_par_refine` & `run_jet_wave`)

**What problem does this solve?**
Classic Fiduccia-Mattheyses (FM) is strictly **sequential**: move *one* vertex, update its neighbors' gains, move the next vertex. You cannot run serial FM across 4 MPI ranks or 10,000 GPU cores at once—and if two ranks both move adjacent vertices `u` and `v` simultaneously based on stale gains, both moves look good individually (`+1`) while together they accidentally *increase* the cut ("oscillation / conflict")!

**Plain-English intuition (Lockstep Waves + Conflict Rules + "Jump Up" Rebalancer):**
`dist-patoh` adapts the **Jet** parallel refinement algorithm (`Krause, Gottesbüren, Maas, 2025`):

1. **Wave Evaluation (`run_jet_wave`):** Every vertex looks at its current cached `g0`/`g1` (on GPU via `GpuJetGraph` or CPU) and proposes moving if `gain >= neg_floor` (note: during **afterburner waves**, `neg_floor` temporarily allows small slightly-negative exploratory moves so vertices can climb out of flat plateaus, rolling back if total cut doesn't improve!).
2. **How Two Simultaneously Moving Neighbors Avoid Colliding:**
   - **Standard mode (`!det_jet`):** Neighbor conflict suppression—if two vertices share an edge/small net and both want to move, only the higher-ranked vertex (`(gain, tie_break_hash)`) moves in this wave.
   - **Deterministic Jet mode (`--det-jet`):** Instead of suppressing neighbors timidly, perform a **2-pass deterministic sorted prefix verification**: sort candidate moves strictly by `(rank/gain, gid)`, then sweep through the ordered list tracking updated `g0`/`g1` states in exact deterministic order and *filter out any move whose actual sequential gain turned bad*! That matches serial precision while staying parallel across waves.
3. **64-Bucket Parallel Rebalancer (`parallel_64bucket_rebalance_impl`):** Moving positive-gain vertices freely can break the $\varepsilon$ weight balance limit. Instead of sorting millions of vertices globally over MPI, bucket candidate return-moves on every rank into **64 logarithmic gain-ratio buckets**, run a single small `MPI_Allreduce` over the 64 bucket weights, find the exact cutoff bucket and fraction to reach strict balance, and apply it in parallel!
4. **Ejection Chains (`--eject-chain`):** Sometimes a single vertex on the heavy side cannot move without splitting a cut, *unless* a boundary vertex on the light side swaps back at the same time. Ejection chains find compound multi-vertex swap cycles (`A -> 1`, `B -> 0`) when single moves stall.

Implemented in [run_jet_wave](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L61), [parallel_64bucket_rebalance_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L595), and [jet_par_refine](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L707).

### 3. Band-FM Boundary Polish (`band_fm_polish`)

**Plain-English intuition:**
Jet moves vertices in parallel waves, which occasionally leaves 2–3 closely intertwined vertices along a cut boundary slightly suboptimal. Checking the *entire* graph sequentially is too slow—but vertices deep inside a part never move anyway! **Band-FM** ([band_fm_polish](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_refine.cpp#L710)) extracts just a **thin strip ("band") of boundary vertices** right along the cut (`dist <= 2` from cut nets), runs exact sequential FM moves along that narrow corridor, and writes the improved boundary back.

### 4. WHFC Max-Flow Corridor Refinement (`whfc_corridor_flow_refine`)

**What problem does this solve?**
Vertex-by-vertex heuristics (FM, Jet) are *myopic*: they refuse to move vertex `u` if `gain(u) = -3`, even when moving a coordinated cluster of **20 vertices all together** drops the cut by `+15`! How can an algorithm find the globally optimal cluster of vertices to flip across a boundary all at once?

**Plain-English intuition (Pipes, Water Pressure, and Minimum Cuts):**
By the famous **Max-Flow Min-Cut Theorem**, if you build a pipe network around the boundary between Part `0` (the water Source $S$) and Part `1` (the Sink $T$), pump as much water as possible from $S$ to $T$, and look at which pipes are completely choked (saturated), those choked pipes form the **mathematically smallest possible cut** inside that region—automatically moving entire coordinated groups of vertices together!

How do you turn a *hyperedge* (which connects 3 or more vertices, not just 2) into directed water pipes?
Using **Lawler's Hyperedge Gadget** ([whfc_corridor_flow_refine](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_whfc_flow.cpp#L373)):
For each hyperedge `e` of weight `w(e)` inside a small active **corridor** around the current cut (multi-pin corridor nets are capped at `4096` pins to keep the subproblem fast):
- Create two tiny junction nodes `nin` and `nout`.
- Connect every pin `v` of `e` **into** `nin` with **infinite ($\infty$)** capacity, and from `nout` **out to** every pin `v` with **$\infty$** capacity.
- Put **one bridge pipe `nin -> nout` with capacity `w(e)`**.
Now, `e` is only separated between Source and Sink if flow saturates that exact single pipe `nin -> nout` once—never double-counting!

```mermaid
flowchart LR
    v1((Pin v1)) -- "cap inf" --> nin(("nin"))
    v2((Pin v2)) -- "cap inf" --> nin
    v3((Pin v3)) -- "cap inf" --> nin
    nin -- "cap w(e)" --> nout(("nout"))
    nout -- "cap inf" --> v1
    nout -- "cap inf" --> v2
    nout -- "cap inf" --> v3
```

Then `dist-patoh` solves it in two pieces:
1. **[sync_push_relabel_maxflow](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_whfc_flow.cpp#L23):** Pushes water greedily along downhill height labels using synchronous active queues across ranks, followed by a reverse Breadth-First Search (BFS) from the Sink to recover the exact minimum cut.
2. **WHFC Piercing (`pierce < 10`):** A pure min-cut might accidentally break balance ($\varepsilon$). Following **WHFC (Weighted Hypergraph FlowCutter)**, if one side becomes too heavy, the algorithm **pierces** (locks) a strategic vertex on the heavy side to force the next min-cut to shift into balance—repeating up to `10` piercing rounds!

**References:**
- Krause, Gottesbüren, & Maas (arXiv:2504.12013, 2025) — synchronous deterministic parallel multilevel refinement (`Jet`, `--det-jet`, 2-pass gain verification, [docs/11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md)).
- Lawler hyperedge-to-directed-graph `nin -> nout` flow network transformation.
- *WHFC / FlowCutter* — balanced hypergraph flow refinement with piercing ([docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md)).
- Glover ejection chains (`--eject-chain`, [docs/11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md)).

---

## Section G: Amplifying Quality — Recursive Bisection, V-Cycles, Cut-Overlay & Deep-MGP (`mpi_fold.cpp`)

Once we know how to split a graph cleanly into 2 parts, how do we split it into $k$ parts (e.g., $k = 16$ or $64$) and squeeze out the last few percent of cut quality?

```mermaid
flowchart TD
    Top["Full Graph + all MPI ranks"] -->|"Split into 2 parts + V-Cycles + Cut-Overlay"| S0["Subgraph Left + Half of Ranks"]
    Top -->|"Split into 2 parts + V-Cycles + Cut-Overlay"| S1["Subgraph Right + Half of Ranks"]
    S0 -->|"extract_subhypergraph_comm"| R0["Recurse until k/2 parts"]
    S1 -->|"extract_subhypergraph_comm"| R1["Recurse until k/2 parts"]
    R0 --> K["Combine to k Parts + kway_vol_polish"]
    R1 --> K
```

### 1. Recursive Bisection with Compound Imbalance Budget ([bisect](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L315) & [label_rec](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L476))

**Plain-English intuition:**
To make $k = 8$ parts, cut the graph in half (2 parts), then cut each half in half (4 parts), then cut each quarter in half (8 parts) — $\text{depth} = \log_2 k = 3$ levels!

**Why compound $\varepsilon$ matters:**
If your final $k = 8$ imbalance budget is `3%` ($\varepsilon = 0.03$) and you allow each of the 3 split levels to drift by `3%`, the worst part could end up $(1.03)^3 - 1 = 9.27\%$ overweight! So `run_partition` automatically divides the budget geometrically across recursion depth:
$$\varepsilon_{\text{step}} = (1 + \varepsilon)^{1 / \text{depth}} - 1$$
so compounding all steps stays strictly inside $1 + \varepsilon$.

### 2. Deep-MGP Communicator Splitting (`--deep-mgp` & [extract_subhypergraph_comm](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L2203))

**What problem does this solve?**
After the top 2-way split finishes on 16 MPI ranks, naive recursive bisection makes *all 16 ranks* work on the Left half (now twice as small), then *all 16 ranks* work on the Right half sequentially—doubling communication overhead per vertex!

**Plain-English intuition (`dKaMinPar` style):**
After cutting the graph in half, **split the MPI team in half too** (`MPI_Comm_split`)! Ranks `0..7` physically extract the Left sub-hypergraph and solve it on their sub-communicator **at the exact same time** that Ranks `8..15` solve the Right sub-hypergraph on theirs! That halves communication traffic at every recursion level.

### 3. Iterated V-Cycles (`--vcycles` — [bisect_vcycle](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L103))

**Plain-English intuition:**
Imagine doing a whole coarsen -> solve -> uncoarsen pass once and getting a good split. What if you **run coarsening a second time, forbidding any merge that crosses the cut you already found** ("restricted / cut-preserving coarsening")? Now you start the second cycle *already knowing* a good partition, so coarsening groups vertices strictly inside each side and lets the second uncoarsen ([refine_uncoarsened_level](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L255-L280)) discover even deeper cuts without losing the first solution! During single-pass runs (`vcycles == 1`, `overlay == 1`), `bisect` moves the finest graph straight in and pops each coarse stack frame as soon as its labels project upward so duplicate full-graph copies never stack in RAM.

To keep timing benchmarks clean without runtime `if` checks inside hot loops, [run_partition](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L630) compiles two specialized pipelines using `if constexpr (ProfileLevels)` controlled by `--profile-levels` / `--bench`: verbose runs emit per-level `LEVEL` diagnostics, while `--bench 1` (and the dedicated `eval_dist_mpi_bench` executable compiled with `-DDIST_BENCHMARK=1` in [CMakeLists.txt](file:///home/elia/university/dist-patoh/test/CMakeLists.txt#L193-L201)) strips diagnostic prints, `note_peak` sampling, and per-level telemetry completely at compile time.

### 4. Cut-Overlay Ensembling (`--overlay` inside `bisect`)

**Plain-English intuition (`K-SpecPart` style):**
Suppose you run $M$ independent randomized splits of the same graph. Split `#1` gets the top-left corner right; Split `#2` gets the bottom-right corner right. Can you combine the *best parts of all $M$ runs*?
1. Give every vertex `v` an **$M$-bit fingerprint** recording which side (`0` or `1`) it landed on in Run `1`, Run `2`, ..., Run `M`.
2. **Contract every group of vertices sharing the exact same $M$-bit fingerprint!** If all $M$ runs agreed those vertices belong together, glue them into one rigid super-vertex; only boundaries where the $M$ runs *disagreed* stay split!
3. Run one fast solve + polish on this tiny "consensus overlay" graph to merge the winning pieces of every run.

**References:**
- *dKaMinPar* — Deep Multilevel Graph Partitioning sub-communicator splitting (`--deep-mgp`, [docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md)).
- *K-SpecPart* — Cut-Overlay ensembling (`--overlay`, [docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md)).

---

## Section H: $k$-Way Finale — Quotient Mapping & 2-Bit Bitplanes (`mpi_jet_par.cpp`)

Once recursive bisection produces $k$ final parts (say $k = 16$ or $64$), [run_partition](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L630) runs two final stages tailored for $k$ parts at once:

### 1. Topology Mapping (`--topo-map` — [topo_map_parts](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L837))

**What problem does this solve?**
Not all MPI ranks are equally far apart! Two ranks on the **same CPU/node** talk over ultra-fast local memory; two ranks on **different cluster nodes** go through the network switch (`--topo-alpha` weights cross-node traffic higher). Even with an optimal cut, randomly numbering which partition ID (`0..k-1`) sits on which physical rank wastes cross-node bandwidth!

**Plain-English intuition:**
Build a tiny $k \times k$ summary matrix ("quotient graph") measuring how much traffic actually flows between Part `p` and Part `q`, then permute partition IDs `0..k-1` so heavily communicating parts sit on the **same physical node** (`topo_alpha`).

### 2. $k$-Way Volume Polish & 2-Bit Bitplanes (`--kway-vol-polish` — [kway_vol_polish](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L1293))

**What problem does this solve?**
Recursive bisection optimizes 2-way **cut** one level at a time, which is slightly different from direct $k$-way **connectivity ($\lambda - 1$ / SOED)** across all $k$ parts simultaneously. Yet storing full pin counts for $k = 64$ parts per net takes $64 \times 4 = 256$ bytes per net!

**Plain-English intuition (`(b1, b2)` 2-Bit Saturated Counters):**
Remember our `0, 1, 2+` insight from Section C2? For **exact $k$-way SOED gain**, we *still* only need to know whether part `p` has **`0`, `1`, or `2+`** pins in net `e`!
Instead of 64 full integers (`256` bytes), store **two `uint64_t` bitmasks `(b1, b2)`** (`16` bytes total for up to $k = 64$ parts—**16x smaller!**):
- Bit `p` of `b1` is `1` $\iff$ part `p` has **$\ge 1$** pin in net `e`.
- Bit `p` of `b2` is `1` $\iff$ part `p` has **$\ge 2$** pins in net `e`.

Even better, merging `(b1, b2)` bitmasks across MPI ranks reduces to **4 bitwise CPU instructions** inside a custom commutative `MPI_Op` (`Sat2OpGuard`)! With `(b1, b2)` synced, `kway_vol_polish` evaluates simultaneous moves from part `p` to *any* neighbor part `q`, cutting cross-part volume cleanly across all $k$ parts. When scoring final cut and SOED metrics in [eval_cut_metric](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L2017), up to $k \le 64$ parts likewise pack net-part membership into a single `uint64_t` bitmask counted in registers with hardware `popcount` instead of scanning heap arrays. Finally, [mpi_self_check](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L976) verifies all balance, cut, and ownership invariants before exiting.

---

## Appendix: Production Preset Flags (from `eval_dist_cuda_ab.sbatch`)

The cluster benchmark preset in [eval_dist_cuda_ab.sbatch](file:///home/elia/university/dist-patoh/test/scripts/eval_dist_cuda_ab.sbatch#L39-L49) turns on these tested features together:

| Flag | Plain-English Role | Section |
| :--- | :--- | :--- |
| `--twohop-dist --hub-chunk` | Pair hub leaves and 2-hop hub siblings using Weighted MinHash + chunking | [Section D3](#3-four-specialized-hub--skew-protections) |
| `--net-dedup --topo-dedup` | Collapse duplicate coarse nets & compress MPI IDs with delta-varint | [Section C3](#3-two-level-bridge-collectives--zigzag-delta-varint-compression), [D3](#3-four-specialized-hub--skew-protections) |
| `--twin-contract` | Pre-merge vertices with identical 128-bit incident signatures | [Section D3](#3-four-specialized-hub--skew-protections) |
| `--eff-res` | Spectral rubber-band probe multipliers to protect fragile bridges | [Section D2](#2-spectral-effective-resistance---eff-res-in-mpi_spectralcpp) |
| `--vcycles 2 --overlay` | 2 restricted refinement V-cycles + $M$-bit consensus overlay | [Section G3–G4](#3-iterated-v-cycles---vcycles--bisect_vcycle) |
| `--det-jet --eject-chain` | Deterministic sorted prefix gain verification + compound balance swaps | [Section F2](#2-parallel-jet-refinement-jet_par_refine--run_jet_wave) |
| `--jet-oracle 1` | Boundary-restricted Jet priority ordering `ord(v)` & rebalance fragility (`vo=2`) | [15-vertex-and-edge-oracles-guide.md](file:///home/elia/university/dist-patoh/docs/15-vertex-and-edge-oracles-guide.md#section-c-deep-dive-into-every-oracle-tested-vo16--combinations) |
| `--deep-mgp` | Split MPI communicators at each recursion level (`MPI_Comm_split`) | [Section G2](#2-deep-mgp-communicator-splitting---deep-mgp--extract_subhypergraph_comm) |
| `--kway-vol-polish` | Final $k$-way $(\lambda - 1)$ polish using 16-byte `(b1, b2)` bitplanes | [Section H2](#2-k-way-volume-polish--2-bit-bitplanes---kway-vol-polish--kway_vol_polish) |
| `--cuda 0` / `--cuda 1` | CPU baseline vs. 3-tier CUDA acceleration with bit-exact parity | [Section E](#section-e-cuda-gpu-acceleration--bit-exact-parity-mpi_cuda_kernelscu) |
| `--bench 1` / `--profile-levels 0` | Zero-overhead benchmark mode (`eval_dist_mpi_bench` strips all logs with `DIST_BENCHMARK=1`) | [Section G3](#3-iterated-v-cycles---vcycles--bisect_vcycle) |

---

## Index of References

### Project Internal Design Reports & Docs
1. [docs/02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md) — Plain-English comparison of PaToH, KaHyPar, Zoltan PHG, and Parkway.
2. [docs/06-mpi-coarsening-schemas.md](file:///home/elia/university/dist-patoh/docs/06-mpi-coarsening-schemas.md) — Evolution of distributed coarsening schemas in `dist-patoh`.
3. [docs/10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md) — Round 1 designs (`TopoComms`, `--eff-res`, `jet_par`, `sync_push_relabel_maxflow` + WHFC, `--vcycles`, `--overlay`, `--deep-mgp`, `--kway-vol-polish`).
4. [docs/11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md) — Round 2 findings (`--net-dedup`, `--det-jet`, `--eject-chain`, `--topo-dedup` ZigZag delta-varint, Weighted MinHash inside `--hub-chunk`, `--twin-contract`, 2-bit bitplanes).
5. [docs/13-cluster-r3-cuda-report.md](file:///home/elia/university/dist-patoh/docs/13-cluster-r3-cuda-report.md) — Round 3 CUDA 3-tier warp/CTA kernels, `band_fm_polish`, and L40S benchmarks.
6. [docs/15-vertex-and-edge-oracles-guide.md](file:///home/elia/university/dist-patoh/docs/15-vertex-and-edge-oracles-guide.md) — Plain-English guide & study of all vertex, edge, spectral, and coordination oracles (`--jet-oracle`, `vo=1..6`, and their combinations).

### External Algorithms & Literature Cited in Project Docs
- **PaToH:** *PaToH User Manual (`patoh_manual.pdf` §2–3)* — multilevel hypergraph partitioning & heavy-edge metric.
- **KaHyPar / Mt-KaHyPar:** Schlag et al. (*arXiv:1511.03137*) — n-level/multilevel hypergraph partitioning.
- **WHFC / FlowCutter:** Balanced max-flow hypergraph refinement with vertex piercing.
- **dKaMinPar:** Deep Multilevel Graph Partitioning (`MPI_Comm_split` sub-communicator recursion).
- **Jet / Deterministic Parallel Multilevel Partitioning:** Krause, Gottesbüren, & Maas (*arXiv:2504.12013*, 2025) — lockstep parallel wave refinement and deterministic sorted gain checks.
- **K-SpecPart:** $M$-bit Cut-Overlay ensembling across independent partitions.
- **Parkway & Zoltan PHG:** Trifunovic (2004); Devine et al. (IPDPS 2006) — distributed hypergraph storage & coarsening baselines.
- **HyperEF / SHyPar:** Effective-resistance hyperedge scaling via random smoothed probes.
- **Lawler Gadget:** Standard `nin -> nout` hyperedge-to-directed-flow-network transformation.
- **Ejection Chains:** Glover ejection chains — compound multi-move local search preserving balance constraints.

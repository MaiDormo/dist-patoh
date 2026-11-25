# `dist-patoh`: the full algorithm, end to end (audited walkthrough)

This is a companion to [`14-architecture-and-algorithm-guide.md`](14-architecture-and-algorithm-guide.md).
It is written for someone opening the repository for the first time and wanting to follow one
complete run from `main()` to the final cut. It is also a **correction pass**: where the older
docs and the current code disagree, this file follows the code and lists the discrepancy in
[§14](#14-corrections-to-the-older-docs).

**Audited state:** branch `feat/louvain-and-2src-init`, `HEAD d5a5b08`, plus the uncommitted
edit in `docs/14-architecture-and-algorithm-guide.md`. While this audit was being written, the
working tree also gained an **in-progress flat-CSR refactor** in `mpi_dist.hpp` and
`mpi_whfc_flow.cpp` (`owned_ptr/owned_data`, `inc_ptr/inc_data` replacing the jagged
`owned_pins`/`inc` vectors). The algorithm description below is against the committed
`d5a5b08` snapshot; the flat-CSR change is a memory-layout refactor, not an algorithm change.
If you are reading the working tree, expect the accessor names (`owned_span`, `inc_span`) to
differ, but the phases and decisions are the same.
The two oracle branches (`feat/corridor-oracle`, `feat/vertex-oracle`) are described separately
in [§13](#13-branch-map-and-what-is-not-in-this-branch); they are **not** part of this branch.

---

## 0. The 60-second version

`dist-patoh` takes a sparse matrix, treats it as a hypergraph, and splits its rows into `k`
groups of roughly equal weight while minimising the connections that cross between groups.

It does this with the classic **multilevel** recipe, but every stage is distributed over MPI
ranks and optionally CUDA GPUs:

1. **Load and slice.** The matrix becomes a distributed hypergraph. Each rank owns a contiguous
   block of vertices. A small net is stored whole on one rank; a huge net is sharded across ranks.
2. **Coarsen.** Repeatedly merge tightly connected vertices into super-vertices until the graph
   is small (or until coarsening stalls).
3. **Solve the tiny graph.** Either one rank gathers the tiny graph and runs a careful serial
   portfolio (GHG seeds + FM + flow), or the ranks keep it distributed and run a distributed
   coarsening + 2-source/diffusion initialisation (`--dist-fold`).
4. **Uncoarsen and refine.** Project the labels back level by level and polish the boundary with
   Jet (parallel waves), a 64-bucket rebalancer, band-FM, and WHFC max-flow.
5. **Recurse for `k > 2`.** Split in half, then each half in half, and so on. Split the MPI
   communicator too (`--deep-mgp`). Optionally run V-cycles and a cut-overlay ensemble.
6. **Finish `k`-way.** Permute part IDs to reduce inter-node traffic (`--topo-map`) and run a
   direct `k`-way connectivity polish using 2-bit bitplanes (`--kway-vol-polish`).
7. **Measure.** Report cut/connectivity, communication volume, balance, partition hash, and
   per-level telemetry.

The single most important structural fact is the **two-level coarsening exit**:

- If coarsening reaches `max(core, v_fold)` (default `320`), `fold_solve` runs on a genuinely
  tiny graph. The default is the Rank-0 serial portfolio; `--dist-fold` can still be used, but
  it is not triggered by the size test.
- If coarsening **stalls above** `max(4*core, dist_fold_min_n)`, the graph is still huge.
  Then `--dist-fold` is the escape hatch: it coarsens the stalled graph in a distributed way
  and avoids a multi-million-vertex Rank-0 gather.

That is why `--dist-fold` exists and why it matters on `uk-2002`, `arabic-2005`, `aff-orkut`,
and `nlpkkt240`.

---

## 1. The problem, in one picture

A **hypergraph** `H = (V, E)` has vertices `V` and **nets** (hyperedges) `E`. A net is just a
set of vertices. Unlike an ordinary graph edge, it can touch 3, 100, or 100,000 vertices.

A **partition** assigns every vertex a part `0..k-1`. A net is **cut** if it has pins in more than
one part.

For `k = 2`, the cost is the total weight of cut nets:

```
cut = sum over nets e with pins on both sides  of  w(e)
```

For `k > 2`, the code minimises **connectivity** (also called SOED in some of the docs):

```
connectivity = sum over nets e of max(0, lambda(e) - 1) * w(e)
```

where `lambda(e)` is the number of distinct parts that net `e` touches. Splitting a net across
three parts costs twice, not three times, because the first split is the one that creates the
communication; the second split adds one more destination. The code's `R.cut` is this
`lambda - 1` quantity for `k > 2` (see [§14](#14-corrections-to-the-older-docs) for the
`comm_vol` distinction).

**Balance** is a hard constraint, not a soft penalty. With total vertex weight `W`, every part
must satisfy:

```
weight(part) <= (1 + eps) * W / k
```

The ideal is `W/k`; `eps = 0.03` means the largest part may be 3% above the ideal.

### The 6-friend toy example

Six friends `0..5`, four group chats:

| Chat | Members | Weight |
|---|---|---|
| A | `{0, 1, 2}` | 1 |
| B | `{1, 2}` | 1 |
| C | `{2, 3}` | 1 |
| D | `{3, 4, 5}` | 1 |

Split into two parts `{0,1,2}` and `{3,4,5}`: chats A, B, D are internal; only C crosses.
Cut = 1. That is the whole objective in miniature.

> **Terminology check.** In hypergraph-partitioning literature the **row-net model** means
> *rows are vertices and columns are nets*; the **column-net model** means *columns are vertices
> and rows are nets*. `build_hypergraph` (`test/src/dist_patoh/hypergraph.cpp`) sets
> `nverts = nrows`, `nnets = ncols`, and makes each column a net over its rows. So this code
> implements the **row-net model**, even though older docs call it "column-net". The mapping in
> `docs/09-test-matrices.md` (row = vertex, column = net) is correct; only the name is wrong.
> For a symmetric matrix the distinction is invisible because the transpose gives the same
> partition with rows and columns swapped.

---

## 2. The shape of the program

```
eval_dist_mpi.cpp: main
  parse args / preset / seeds
  build_initial_graph
    load_and_slice_mtx  (parallel loader for nranks > 1)
    apply_weights, tau_net, hub_cap, init_topo_comms
  run_partition(Move(g), opt)
    if k == 2:  bisect_impl
    else:       label_rec_impl  (recursive bisection)
    if k > 2:   topo_map_parts, kway_vol_polish, topo_map_parts
    final metrics + hash + balance check
```

`bisect_impl` chooses between:

- a single V-cycle (`bisect_vcycle_impl`), or
- `M` independent runs whose `M`-bit signatures are combined by a cut-overlay ensemble,
  and/or `V` iterated V-cycles.

`bisect_vcycle_impl` is the actual multilevel bisection:

```
coarsen while n > max(core, v_fold):
    coarsen_once
fold_solve at the coarsest graph
uncoarsen:
    project labels
    refresh ghosts
    Jet / band-FM / serial polish / WHFC flow
```

For `k > 2`, `label_rec_impl` calls `bisect_impl` on the whole graph, then recurses into the two
halves (or into two sub-communicators when `--deep-mgp` is on), with label offsets.

| Phase | Main function | Main output |
|---|---|---|
| load + slice | `load_and_slice_mtx_parallel`, `assemble_distributed_columns_to_dist_graph` | `DistGraph` with `v0`, `owned_*`, `hub_*`, `inc` |
| top-level driver | `run_partition` | labels |
| 2-way split | `bisect_impl` → `bisect_vcycle_impl` | per-vertex 0/1 labels |
| coarsen | `coarsen_once` → `coarsen_once_impl`, `cluster_rounds`, `owner_*_round` | coarser `DistGraph` + `coarse_of` |
| coarsest solve | `fold_solve`, `fold_solve_serial`, `dist_fold_bisect` | coarse labels |
| uncoarsen | projection + `jet_par_refine` / `band_fm_polish` / `whfc_corridor_flow_refine` | refined labels |
| recursive `k`-way | `label_rec_impl` | labels `0..k-1` |
| final polish | `topo_map_parts`, `kway_vol_polish` | final labels |
| measure | `distributed_connectivity`, `distributed_comm_volume`, `part_weight_vec` | `RunResult` |

---

## 3. Phase 0: start-up

`main` in `test/apps/eval_dist_mpi.cpp`:

1. `MPI_Init`, read `rank` and `nranks`.
2. Every rank parses the same CLI. There is no rank-0 broadcast of options; `mpirun` gives the
   same `argv` to every process. A bad `k` (not a power of two, or `<2`) exits on all ranks.
3. `bind_local_cuda_device`: splits `MPI_COMM_WORLD` by shared-memory domain, takes the local
   rank, and calls `cudaSetDevice(local_rank % ndev)`. With 4 ranks and 2 GPUs, ranks 0 and 2
   share GPU 0, ranks 1 and 3 share GPU 1.
4. If `--self-check`, run `mpi_self_check()` and exit. Otherwise, loop over `--seeds` seeds;
   each seed rebuilds/loads the graph and calls `run_partition`.
5. Rank 0 prints the `RESULT` line and optionally writes `--part-out` labels.

### Presets

`--preset cluster-gpu` is the tuned recipe used by the cluster benchmark scripts. It sets
(exactly, from `apply_preset`):

| Group | Values |
|---|---|
| coarsening | `schema=owner`, `coarsen=agg`, `cmax-mode=level`, `merge-frac=0.6`, `tau-net=64`, `hub-cap=64`, `twohop-dist=1`, `hub-chunk=1`, `net-dedup=1`, `louvain-comm=1`, `init-sssp=1` |
| refinement | `refine=jet_par`, `vcycles=1`, `det_jet=0`, `jet-oracle=1`, `band-polish-max-v=10000`, `skip-jet-on-polish=1`, `flow-corridor=1`, `flow-corr-max-n=8000`, `polish-max-n=25000`, `jet-patience=2`, `jet-fine-rounds=6` |
| coarsest solve | `dist-fold=1`, `dist-fold-min-n=65536`, `dist-fold-mode=ml`, `dist-fold-exact=1`, `parallel-fold-seeds=1`, `fold-flow-max-pins=25000` |
| stack/memory | `compact-stack=1`, `min-shrink-pct=0.04` |
| topology | `deep-mgp=1`, `topo-dedup=1`, `node-size=4` |
| CUDA | `cuda=1` (with opt-in `--gpu-arb`, `--gpu-contract`, `--gpu-fold-handoff-pins`; see [docs/18](18-gpu-resident-optimization-findings.md)) |

It **does not** enable `--topo-map`, `--kway-vol-polish`, `--det-jet`, `--eject-chain`,
`--twin-contract`, `--eff-res`, `--overlay`, or `--vcycles 2`. Those are separate experiments
and must be passed explicitly. See [§14](#14-corrections-to-the-older-docs).

`--preset default` / `--preset cpu-base` resets `RunOpts` to its defaults. Without a preset,
the program runs the older "classic" path (central matching, `coarsen=heavy`, `refine=impulse`,
Rank-0 fold).

---

## 4. Phase 1: read and distribute the hypergraph

### 4.1 MatrixMarket parsing

`parse_mtx_to_csc_root` (used only for the single-rank path) and
`load_and_slice_mtx_parallel` (used for `nranks > 1`) both:

- read the header, detect `symmetric`;
- for `symmetric`, duplicate an off-diagonal entry `(r,c)` as `(c,r)`, so the pin count roughly
  doubles;
- store the matrix as **CSC over columns** (`e_ptr`, `e_pins`), because a column is a net and
  its nonzeros are its pins;
- deduplicate repeated `(row, col)` entries in place (`dedup_csc_columns`);
- ignore empty columns; a net of size 1 is never cut.

> **Correction.** `docs/14` says "only Rank 0 opens and parses the file". That is only true when
> `nranks == 1` or through the legacy `parse_mtx_to_csc_root` path. For `nranks > 1`,
> `load_and_slice_mtx` immediately calls `load_and_slice_mtx_parallel`, which is a fully parallel
> byte-window reader. Rank 0 reads only the header.

### 4.2 The parallel loader (`load_and_slice_mtx_parallel`)

1. Rank 0 reads the header: `nrows`, `ncols`, `symmetric`, data offset, file size. Broadcast.
2. Columns are block-owned: rank `r` owns column range `[c0[r], c0[r+1])`.
3. Each rank reads a disjoint byte window `[b_lo, b_hi)` of the data section. Windows are aligned
   to line starts. Entries are parsed in batches of about 64 MB per rank.
4. Each parsed entry `(row, col)` is sent to the rank that owns column `col`; for a symmetric
   matrix the mirrored entry `(col, row)` is sent to the owner of column `row`.
5. **Pass 1** counts the incoming pins per local column. **Pass 2** fills the local CSC arrays.
6. `assemble_distributed_columns_to_dist_graph` decides the global layout:
   - `net_size[e]` = number of pins;
   - `net_owner[e]` = the rank that owns the **most pins** of `e` (ties go to the lowest rank);
   - `sharded[e] = fanout && net_size[e] > hub_cap`;
   - a non-sharded net of size >= 2 is shipped **whole** to `net_owner[e]`;
   - a sharded net is shipped as one fragment per vertex-owner rank (a `~e` marker in the
     unpack buffer distinguishes a hub fragment from a whole net);
   - `finish_slice` rebuilds the local vertex-to-net incidence list (`inc`).

The driver also supports synthetic inputs: `--synthetic rmat` (`--scale`, `--avg`),
`--synthetic hub` (`--hub-pins`, `--degree`), and `--synthetic random` (`--scale`, `--avg`).
These call `make_rmat`, `make_hub`, and `make_random`, which construct the distributed graph
directly, including the same ownership/sharding rules; they are useful for targeted stress
tests (power-law hubs, one giant star, uniform random) without a matrix file.

This two-pass, batch-based design is what lets the loader run on a graph whose CSC does not fit
on one rank. The loader's own communication is deliberately excluded from the algorithm's
telemetry counters (`g.ints_sent`, etc. are saved and restored).

### 4.3 What each rank stores

`DistGraph` (`test/src/dist_patoh/mpi_dist.hpp`) is the central data structure:

| Field | Meaning |
|---|---|
| `n`, `nnets`, `rank`, `nranks` | global sizes and identity |
| `v0[nranks+1]` | rank `r` owns vertices `[v0[r], v0[r+1])` |
| `vw[v]` | vertex weight (1 by default) |
| `net_w[e]`, `net_size[e]`, `net_owner[e]`, `sharded[e]` | net metadata, replicated on every rank |
| `owned_ids`, `owned_pins` | small nets stored whole on this rank |
| `hub_ids`, `hub_pins` | sharded nets; this rank stores only its local fragment |
| `inc[li]` | nets incident to local vertex `li = v - v0[rank]` |
| `part[v]` | current 0/1 (or 0..k-1) partition labels |
| `comm_id[v]` | optional Louvain community label |
| `g_ptr`, `g0_flat`, `g1_flat` | per-incidence ghost cache (see §8.2) |
| `slot_idx` | cached inverse `net -> (li, j)` index for fast ghost refresh |

Two different thresholds are used, and this separation is essential:

- **`tau_net`** (default 64): the largest net that is **scored exactly** during coarsening.
- **`hub_cap`** (default 64): the largest net that is **stored whole** on one rank; above it,
  the net is sharded.

On an FEM mesh almost every net has 65–100 pins. If `tau_net` and `hub_cap` are the same low
number, those nets are treated as unscorable hubs and the main similarity signal disappears.
`normalize_run_opts` clamps `hub_cap >= tau_net`, so a scored net is always stored whole; the
converse is not required: a net between `tau_net` and `hub_cap` can be stored whole but scored
only through the capped hub/anchor path.

### 4.4 Topology-aware communication (`TopoComms`)

`init_topo_comms` builds:

- `node_comm`: ranks in the same simulated node (`node_size`, default 4);
- `bridge_comm`: one leader per node (`local_rank == 0`), connecting node leaders.

`alltoallv_ints` then has two modes:

- **Flat:** one `MPI_Alltoallv` over all ranks (or a chunked `MPI_Sendrecv` fallback for
  `> INT_MAX` payloads).
- **Aggregated (`--topo-agg` or `--topo-dedup`):** intra-node exchange on `node_comm`, remote
  payloads gathered to the node leader, leader-to-leader exchange on `bridge_comm`, then scatter
  back on `node_comm`. With `--topo-dedup`, the leader-to-leader payload is delta-varint encoded
  and decoded; `alltoallv_net_multicast` also deduplicates identical `(net, payload)` records
  across source ranks in the same node and replaces per-rank destination lists with a bitmask.

### 4.5 Weights and the cluster cap

`apply_weights` sets all vertex weights to 1, unless `--weights random`.

Two cap formulas exist:

```
c_max_of(W)       = max(2, max(W / 320, 0.02 * W))          // global / fixed cap
level_cap_of(g)   = max(8, 2 * W / max(n / 2, core))        // per-level cap
```

For any realistic `W`, `0.02 * W` dominates `W / 320` (`0.02 = 1/50 > 1/320`), so `c_max_of` is
effectively a **2% of total weight** cap. `level_cap_of` is roughly `4 * average vertex weight`
at the current level; it grows as `n` shrinks, so each level can merge more weight while still
targeting a roughly 2× reduction.

`c_max_of` is used by the "heavy/lsh/ldh" path and by the pre-contraction passes. `level_cap_of`
is used by `agg`, `lp`, and `match` unconditionally — `--cmax-mode fixed` does **not** affect
those modes.

---

## 5. Phase 2: the top-level driver

`run_partition` (`test/src/dist_patoh/mpi_fold.cpp`) dispatches on `k`:

### 5.1 `k == 2`

```
bisect_impl(g, use, labels, R, &g)
```

`use.eps` is unchanged (`opt.eps`). `bisect_impl` either runs one V-cycle or, if
`overlay > 1` / `vcycles > 1`, runs the ensemble/V-cycle logic described in §9.

### 5.2 `k > 2`

```
depth = ceil(log2(k))
use.eps = (1 + opt.eps)^(1/depth) - 1
label_rec_impl(g, use, k, 0, labels, R)
```

This is the **compound imbalance budget**. If the final allowed imbalance is 3% and there are
3 recursion levels, each level gets `1.03^(1/3) - 1 ≈ 0.99%`. Compounding three such steps
returns exactly `1.03`, so the final partition stays inside the original budget. The final
balance check uses the original `opt.eps`.

`label_rec_impl`:

```
bisect the current graph into side 0 / side 1
if k <= 2:
    labels[v] = shift + side[v]
else:
    left  = vertices with side == 0
    right = vertices with side == 1
    recurse(left,  k/2, shift)
    recurse(right, k/2, shift + k/2)
```

The non-deep path (`plan_side` + `remap_graph`) processes left and right sequentially on all
ranks. The deep path (`--deep-mgp`) is described in §9.3.

### 5.3 Final `k`-way stages

After `label_rec_impl` returns:

```
g.part = labels
if k > 2 and topo_map:        topo_map_parts(g, k, node_size)
if k > 2 and kway_vol_polish: kway_vol_polish(g, opt)
if k > 2 and topo_map:        topo_map_parts(g, k, node_size)   // again, after moves
```

Then final metrics: connectivity, communication volume, inter-node volume, part weights,
balance flag, partition hash, and `ok`.

---

## 6. Phase 3: coarsening (`coarsen_once`)

This is the quality ceiling of the whole partitioner. Refinement can polish a boundary; it
cannot rebuild a macro-topology that coarsening destroyed.

### 6.1 What a "level" does

One call to `coarsen_once`:

1. Optionally applies one pre-contraction pass (`twin`, `spoke`, or the other branch's
   `corridor`).
2. Runs one or more matching/clustering passes.
3. Produces:
   - `parent[]`: fine vertex -> root fine vertex;
   - `weight[]`: cluster weight;
   - `info.coarse_of[v]`: fine vertex -> coarse vertex ID;
   - a new `DistGraph` where each cluster is one vertex and each original net is rewritten
     through `coarse_of` (duplicate pins removed, nets of size <= 1 dropped).
4. Optionally runs lossless net deduplication.

The loop in `bisect_vcycle_impl` stops when:

- `n <= max(core, v_fold)` (default 320): normal exit;
- `coarsen_once` reports no shrink and no `gpu_deep` fallback is available: stall exit;
- after level 4, two consecutive levels shrink by less than `min_shrink_pct` (default 0 in
  `RunOpts`, 4% in `cluster-gpu`): stall exit;
- 40 levels have been produced (hard guard).

### 6.2 Pre-contraction passes

- **`twin_contract_level`** (`--twin-contract`): two vertices are structural twins if they have
  the same sorted list of incident nets. Each vertex gets two 64-bit hashes (128 bits total);
  vertices are shipped to `h1 % nranks`, grouped, and merged up to `c_max`. Exact full-list
  equality is checked only when `degree <= 8`; above that the 128-bit hash is the identity.
  `part` is included in the hash when `preserve_part` is active. One coarsening level per pass.
- **`spoke_contract_level`** (`--spoke-contract`): degree-1 vertices whose only incident net is
  a hub (`> tau_net`) are grouped by hub on each rank and merged under one anchor, up to
  `c_max`. Leaves of different hubs are never mixed. One coarsening level per pass. It is off
  by default because it regressed `uk-2002` and `web-Google` in the measurements.
- **`corridor_contract_level`** (`--corridor-contract`, `feat/corridor-oracle` only): degree-2
  vertices whose two incident nets are both non-hubs (`<= tau_net`) and whose best net is a
  strict 2-pin link are merged along that link. Requires at least 2% of `n` merges, otherwise
  the pass is a no-op. Not in this branch.
When both twin and spoke are enabled, they consume **separate coarsening levels**: the outer
`coarsen_once` returns after the first applicable pre-contraction, so a V-cycle spends one level
on twins and the next on spokes.

### 6.3 Louvain community wall (`--louvain-comm`)

When `opt.louvain_comm` is on and `louvain_delay <= 0`, `bisect_vcycle_impl` computes community
labels **once at the finest level**, before any coarsening:

```
g.comm_id = compute_louvain_communities(g, seed, 8)
```

The implementation (`mpi_spectral.cpp`) is a distributed bipartite Louvain:

- vertex nodes `0..n-1`, net nodes `n..n+m-1`;
- vertex weighted degree `d_v = sum_e w(e)/|e|` over non-sharded nets;
- net degree `d_e = w(e)`;
- edge weight between vertex `v` and net `e` is `w(e)/|e|`;
- alternate half-sweeps: update owned net nodes, allgather; update local vertex nodes, allgather;
- modularity gain uses community volume and `1/(2m)`;
- deterministic hash tie-breaks;
- graph-class gate: if there are no outlier sharded hubs **and** either vertex-degree CV
  `< 0.60` or net-size CV `< 0.55`, return no communities (homogeneous meshes do not need it);
- degeneracy guard: if more than 80% of vertices are singletons or more than 80% are in one
  community, return no communities.

During coarsening, `comm_id` becomes a **hard wall** when `louvain_penalty <= 0` (the default):
cross-community targets are not even added to the proposal accumulator. With
`--louvain-penalty p > 0`, cross-community scores are multiplied by `p` instead, so the wall is
soft. `--louvain-delay L > 0` computes communities at coarsening level `L` instead of level 0.

The wall is lifted when coarsening stalls (the `comm_id` vector is cleared and the level is
retried) and it is **not propagated** to the next level when the current level shrank by less
than 15% or the graph is already near `core * 4`. This avoids blocking the final collapse.

This is the feature that gave the big `uk-2002` / `arabic-2005` / `aff-orkut` wins in
`docs/16`, but it is not universal: the code's graph-class gate and the measured regressions on
homogeneous meshes are why it is opt-in in `RunOpts`. It is enabled in the `cluster-gpu` preset.

### 6.4 Scoring a merge: heavy edge + hubs

The base score is the classic PaToH heavy-edge rating:

```
net_add(e) = w(e) / (|e| - 1)
```

A vertex's score against a candidate is the sum of `net_add(e)` over all small nets (`<= tau_net`)
that contain both vertices. A 2-pin net contributes its full weight; a 100-pin net contributes
about 1%. Sharing a small chat is strong evidence; sharing a company-wide chat is weak evidence.

The CPU scorer (`score_vertex_on_cpu`) walks the vertex's incident nets and accumulates:

- **small nets** (`<= tau_net`) if their full pin list is locally available (`SmallPins`);
- **hub nets** (`> tau_net`) only through special paths:
  - `--scale-hubs`: add the globally seeded best hub pin (`seeded_best[e]`);
  - `--hub-vote`: add a capped vote for a local sampled anchor (`hub_anchor[e]`);
  - `--hub-anchor-k K`: add `K` globally agreed anchors;
  - `--twohop-dist --hub-chunk`: add the precomputed hub chunk partner;
  - if no small net exists, the proposal-loop path (`coarsen_once_impl`) falls back to the
    global min/second vertex of the best hub. `cluster_rounds` does **not** use that fallback;
    it relies on hub-chunk, hub voting, or seeded anchors instead.

`SmallPins` is a single `nnets`-entry index: `>=0` means the net is in this rank's
`owned_pins`; `<= -2` means it arrived in the transient receive arena. `SampledHubPins` is a
GPU-deep-only cache of up to K pins per hub.

`TouchAcc` replaces a `std::map<int,int64_t>` per vertex with a reusable score array, a touched
list, and a generation stamp. This is a large constant-factor win (about 490 ms -> 18 ms on a
small structural matrix in the docs).

### 6.5 Candidate proposals and arbitration

Each pass produces `Proposal {source cluster, target cluster, score, weight}`.

#### `cluster_rounds` (coarsen = `agg` or `lp`)

This is the main path of the `cluster-gpu` preset.

- `limit = ceil(0.6 * connected_count(g))` — at most 60% of connected vertices are merged in
  one level. **`--merge-frac` does not affect this path**; the 0.6 is hardcoded here. It only
  affects the central `accept_all` path for `heavy/lsh/ldh`.
- Up to 6 passes (`7` when the Spade hold-back is active in the other branch).
- Each pass:
  1. `flatten_parent`.
  2. Each owned vertex `v` considers its **current cluster root** `my = parent[v]`.
     - If `my` is already at `c_max`, skip (unless `lp` label-propagation mode).
     - Build scores toward other roots and pick the best-scoring target (the capacity check
       happens during arbitration, not here).
     - Deterministic hash tie-break.
     - Proposal source is `my` (cluster-level), or `v` in `lp` mode (label propagation).
  3. Arbitrate:
     - **`--schema owner`** (default in the preset): `owner_pair_round`, `owner_star_round`,
       or `owner_bucket_round` (see below).
     - **Central** (default in `RunOpts`): gather all proposals to rank 0, `accept_all`, broadcast
       `parent` and `weight`.
  4. `moved += proposed vertices`, `rated += accepted joins`.
  5. Stop early if no joins. After pass 2, also stop when `fold_flow_max_pins >= 0`, the run
     is not a cut-preserving V-cycle, `n > 65536`, and joins are less than 1% of `n`.
- Fallback: `pack_remaining_roots` pairs leftover roots in global id order up to `c_max`,
  stopping at `core`. In `cluster_rounds`, by default only **true isolates** are packed
  (cut-neutral); hub-only vertices are packed only with `--hub-fallback`; `--stall-fallback`
  packs all roots only when the level has stalled and the root count is small. The central
  `accept_all` fallback (`opt.fallback`, default true) is older and pairs all remaining
  non-isolate roots, which is one reason the central path can be graph-dependent.

#### Owner arbitration (`owner_pair_round`)

This avoids a rank-0 bottleneck and is the default for large graphs:

```
source cluster s -> proposal to target d
send s,d,score to owner(d)          // target owner is the bouncer
owner(d) keeps the best incoming source (score, hash, id)
send acceptance back to owner(s)
owner(s) commits only if s's own proposal still points to d
gather accepted pairs globally (O(matches), not O(proposals))
apply pairs in deterministic hash order; one target accepts one source
```

`owner_star_round` instead lets a target with **no outgoing proposal** absorb several sources
up to `c_max`; a target that still wants to move upward accepts only one source. This avoids the
"everyone proposes to the same popular hub" traffic jam. `owner_bucket_round` restricts
proposals to score buckets to reduce communication.

The other `--schema` values are variations of the same handshake:

- `twostage`: for the first `--node-local-rounds` rounds, only same-node targets are allowed
  (`node_size`); after that the restriction is lifted. This is the NVLink-first policy.
- `star`: use `owner_star_round` for every round.
- `buckets`: use `owner_bucket_round` with `--score-buckets` buckets.
- `central`: no owner arbitration; rank 0 performs the global greedy match and broadcasts
  `parent`/`weight`.

#### Other coarsening modes

| `--coarsen` | Mechanism | Notes |
|---|---|---|
| `heavy` | proposal loop + central/owner arbitration | classic; default in `RunOpts` |
| `lsh` | `heavy` + LSH min-hash neighbor filter | hash is a candidate filter, not a score |
| `ldh` | `heavy` restricted to the single best net per vertex | low-degree heuristic |
| `match` | `greedy_pairs` on rank 0 + two-hop pass | mutual-best pairs, not cluster agglomeration |
| `agg` | `cluster_rounds(label_prop=false)` | cluster-level agglomeration; preset |
| `lp` | `cluster_rounds(label_prop=true)` | label-propagation variant |

### 6.6 Two-hop and hub-chunk helpers

- **`apply_twohop_dist`** (`--twohop-dist`):
  - **Pivot siblings:** vertices that all chose the same target `p` are shipped to `p`'s owner
    and paired there. This links vertices that are not directly connected but share a strong
    two-hop neighbourhood.
  - **Degree-1 hub leaves:** leaves whose only net is a hub are paired locally in chunks of
    `max(8, min(64, hub_cap))` when `--hub-chunk` is on (otherwise one chunk of all local
    leaves), and one odd leftover per hub fragment is shipped to the hub coordinator to be
    paired across ranks.
- **`build_hub_chunk_partners`** (`--hub-chunk`):
  - for each hub (`> tau_net`), take local pins that have no small net (`hub_only`), sort them
    by Weighted MinHash signature (if `--minhash-chunk K`, up to 8 hash functions) or by hash,
    and pair them in chunks of `max(8, min(64, hub_cap))`;
  - the partner is added to `score_vertex_on_cpu` as a candidate, so hub-only vertices can merge
    even when they share only giant nets.

Both are **candidate generators for hub-only vertices**, not replacements for the heavy-edge
score. The docs/16 experiments show they are essential on `consph`, `web-Google`, and
`com-youtube`, but they do not fix a pure star graph whose leaves share only one giant net and
have no other net at all; that remains a structural stall.

### 6.7 Contraction and net deduplication

`contract_parents`:

1. `flatten_parent`.
2. Count roots per owner rank, build new `v0`.
3. Assign each root a dense coarse ID within its owner rank.
4. Build `info.coarse_of[v]` for every fine vertex.
5. `remap_graph`:
   - rewrite each owned net's pins through `coarse_of`;
   - drop pins that map to `-1`, deduplicate, drop nets of size <= 1;
   - rewrite each hub fragment;
   - `assemble_sharded_coarse_nets`: if a formerly sharded net is now small, gather all
     fragments to its owner so it can be stored whole; if it is still large, keep fragments;
   - `MPI_Allreduce` net sizes and sharded flags;
   - `prune_inactive_nets`;
   - optionally rebuild `inc`.

`dedup_compact_nets` (`--net-dedup`):

- hash each owned net's sorted coarse pin list;
- ship all owned nets to `hash % nranks`, merge nets with **identical pin sets**, summing weights;
- drop nets of size <= 1;
- renumber owned nets contiguously per rank, hubs after;
- rebuild net metadata (`net_w`, `net_size`, `net_owner`, `sharded`);
- rebuild `inc` once;
- clear ghost caches and signatures.

This is lossless for the cut: two identical nets are the same cut event, so merging them and
adding their weights preserves the objective. It is a huge refinement speedup (`ms_local` up to
1,143× in docs/12) because it removes parallel nets that otherwise make every FM/Jet pass scan
duplicate structure.

### 6.8 GPU coarsening (`GpuClusterGraph`)

`try_setup_gpu_cluster_level` uploads the local small-net incidence (`v_ptr`, `v_nets`,
`e_ptr`, `e_pins`), the `net_add` array, `parent`, `weight`, and optionally `comm_id`.
`classify_vertices_by_pin_tier` selects one of **four** execution paths by the vertex's total
incident pin count (sum of sizes of its incident nets, i.e. its 2-hop neighbourhood size), not
by its degree:

| Tier | Condition | Execution |
|---|---|---|
| Small | `<= 16` | 1 thread per vertex, tiny register hash |
| Warp | `17..192` | 1 warp (32 threads) per vertex, 256-slot shared hash, <=256 probes |
| CTA | `193..16384` | 1 CTA (256 threads) per vertex, 2048-slot shared hash, cap ~1600 used |
| Global | `> 16384` or CTA hash overflow | persistent work-stealing CTAs, 4K–256K slots per CTA in HBM, sparse reset via `pool_touched` |

The global pool is allocated only when there are overflow vertices or `max_heavy_pins >= 1600`,
so dense low-degree meshes pay nothing. The CPU fallback (`score_vertex_on_cpu`) is kept as a
last resort if even the 256K-slot HBM table overflows.

`GpuClusterGraph::propose` computes a `(target, score)` per local vertex with integer `net_add`
scores and deterministic `dev_mix_net` tie-breaking, so a GPU run and a CPU run can produce
bit-identical proposals and partitions on the tested presets. When `--gpu-arb 1` is active,
GPU-resident arbitration (`k_arb_*`, `k_apply_pair_*`) keeps `d_parent`/`d_weight` live across
rounds without host-pinned staging (`--gpu-persist` and `--cuda-mpi` were pruned as net-negative;
see [docs/19](19-pruned-experiments-graveyard.md)).

This branch does **not** use the GPU for `fold_solve`, `band_fm_polish`, or the serial `flow`;
those remain CPU (or Rank-0) work. The GPU accelerates coarsening proposals and Jet gain
evaluation.

### 6.9 Why coarsening stalls (and what the code does)

- **Hub-only vertices.** A vertex that touches only giant nets has no small-net evidence and no
  candidate under `tau_net`. `--twohop-dist`, `--hub-chunk`, `--scale-hubs`, `--hub-vote`, and
  the global min/second hub pin fallback exist for this. A pure star with one net and no other
  structure still stalls; no cap tuning fixes it (docs/06's 20k-star experiment).
- **Weight cap saturation.** Once every cluster is at `c_max`, no further merge is legal. The
  per-level cap grows as `n` shrinks, so this is usually temporary; `--cmax-mode fixed` can make
  it permanent, which is why `agg/match/lp` force the level cap.
- **Community wall.** A hard Louvain wall can block the last cross-community collapse. The code
  detects "no shrink" and clears `comm_id`, then retries.
- **GPU deep fallback.** With `--gpu-deep`, if small-net coarsening stalls above
  `max(2*fold_at, 65536)`, the code sets `gpu_hub_sample=64`, enables `star_absorb`, and retries
  with sampled hub pins and a relaxed cap. This helps 3D FEM and bipartite graphs, but docs/16
  shows it can destroy web-crawl quality; it is opt-in.
- **`--min-shrink-pct`.** Two consecutive weak levels after level 4 stop the loop. In the
  `cluster-gpu` preset this is 4%, which intentionally stops a slowly shrinking tail and hands
  the graph to `dist_fold`/the fold solver.
- **40-level guard.** A safety cap; if reached, the graph is solved at whatever size it has.

---

## 7. Phase 4: the coarsest solve (`fold_solve`)

`fold_solve` is called on the coarsest graph of the current bisection. There are two roads.

### 7.1 Road A: Rank-0 serial portfolio (default)

Trigger: `--dist-fold 0` (default) **or** the graph is not above
`max(4*core, dist_fold_min_n)` (which is true on the normal `n <= 320` exit).

`fold_solve_serial`:

1. `gather_graph(g)`: every rank ships its owned nets and hub fragments to rank 0; rank 0
   deduplicates pins, drops nets of size <= 1, and builds a serial `Hypergraph` with both
   `net -> pins` and `vertex -> nets` CSR.
2. `coarsen_fold_hierarchy`: repeatedly call `phg_cluster_level` and `contract_hypergraph`
   until `n <= core` or no shrink (max 40 levels). `phg_cluster_level` is a serial
   multi-merge coarsener:
   - exact heavy-edge matching on nets of size `2..4096`, up to 60% of connected vertices;
   - label-propagation rounds on nets up to `n/4` for the remaining vertices;
   - isolate packing;
   - a pairwise fallback if the level would otherwise not shrink.
3. Initial partition:
   - `init_partition_dist` runs `nseeds` (default 64, capped to 16/8 for large cores) seeds;
   - each seed is `ghg_seed_bisect` or, if `--init-sssp` is on, a few `sssp_2src_bisect`
     seeds as well;
   - **GHG**: put a random seed vertex in part 0, maintain a heap of frontier neighbours
     (only neighbours of part 0 are visible), repeatedly move the best-gain frontier vertex
     into part 0 until half the weight is reached; gaps (disconnected components) get fresh
     random seeds; then `serial_fm_refine`.
   - **2-source SSSP**: pick a random start, find the farthest vertex `s0` by weighted
     hyperedge distance `(|e|-1)/w(e)`, find the farthest from `s0` = `s1`, then grow two
     Dijkstra regions from `s0` and `s1`, always expanding the lighter side; then
     `serial_fm_refine`.
   - Keep the best **balanced** cut; ties by imbalance.
   - If `--parallel-fold-seeds` and there are multiple ranks, the coarsest `Hypergraph` is
     broadcast to all ranks and each rank evaluates a subset of seeds; the winner sends its
     partition to rank 0. This is the "replicate the tiny core and use all ranks" trick.
   - `--init-sssp` adds `min(4, nseeds/8)` SSSP seeds in the serial path, or one extra SSSP
     seed per rank in the parallel-seed path.
4. `uncoarsen_fold_hierarchy`: project labels down one level at a time, `recompute_sigma`,
   `serial_fm_refine` (up to 8 passes, fewer on large levels), and optionally `flow_refine`
   (serial max-flow + piercing on a bounded boundary region). Flow is gated by
   `--fold-flow-max-pins`.
5. Broadcast the final partition to all ranks; `g.part = part`; `refresh_ghosts`.

This is the quality reference. On `uk-2002` it still gives the best cut (`31,090` in docs/16),
because the full-boundary serial FM + flow sees the whole core. It is also the Rank-0 memory
spike: `gather_graph` materializes the whole graph on one rank.

### 7.2 Road B: distributed fold (`--dist-fold 1`)

Trigger: `--dist-fold 1` **and** `nranks > 1` **and** the coarsest graph is above
`max(4*core, dist_fold_min_n)`. In practice this means coarsening **stalled above the core**
(e.g. 7.3M vertices on `uk-2002`), not the normal `n <= 320` exit.

`dist_fold_bisect` supports four modes:

| Mode | What it does | When it is useful |
|---|---|---|
| `ml` | distributed multilevel linear PHG coarsening + small-core serial or GGGP init + multilevel uncoarsening | default; best general quality of the distributed roads |
| `ml_diff` | same, but the core is solved with normalized Laplacian diffusion (3 seeds) + GGGP; no Rank-0 gather | zero-Rank-0; best on web crawls, weaker on high-diameter FEM |
| `wave` | 2-sweep BFS + random-hash frontier truncation + one-level Jet | v1 prototype; fast but destroys hub-heavy cuts |
| `gggp` | 2-sweep BFS + connectivity-sorted frontier + one-level Jet | similar to `wave`; connectivity sorting alone did not change the `rmat` cut, and it is still one-level |

#### `ml` coarsening (`dist_linear_phg_coarsen_once`)

This is an O(pins) distributed net-anchor coarsener:

- `c_max = min(W/320, 0.02*W)` (the **smaller** of the two, unlike `c_max_of`), at least 2.
- Up to 20 levels; stop when `n <= small_thresh` (`max(core*8, 4096)` for `ml`,
  `max(core*2, 512)` for `ml_diff`) or when a level shrinks less than 2%.
- Each level has up to 3 passes. Each pass:
  - choose "sinks" by a deterministic hash parity per pass;
  - for each owned net of size `2..max(64, n/4)`:
    - collect the distinct **roots** of its pins;
    - if `<= 6` roots: emit all-pairs scores, but if any root is a sink, only proposals
      **toward** sinks are emitted. For a non-exact net the score is
      `1024*w/(number_of_distinct_roots - 1)`; nets with `|e| <= tau_net` under
      `--dist-fold-exact 1` are scored separately by `rate_member` and skipped here;
    - if `> 6` roots: choose two anchors `a0,a1` (prefer sink, then lighter weight, then hash);
      every non-sink root proposes to `a0` (or `a1` if it is `a0`);
  - for sharded hub nets: each rank computes its local top-2 anchors among its fragment, ships
    them to the net owner; the owner merges and broadcasts global `(a0,a1)`; every rank emits
    proposals toward them;
  - if `--dist-fold-exact 1`: for cross-rank members, compute exact partial ratings locally
    and ship `(root,target,score)` to the root owner; the root owner sums them and picks the
    best target. This is what closed most of the `uk-2002` gap (`-22.5%` cut in docs/16).
  - `owner_pair_round` with `star_absorb=1` and `star_sink_role=1` applies merges.
  - pack isolated roots, contract, optionally dedup.
- The number of levels and the shrink per level are the quality/time knob. The final `ml` uses
  the smaller `min(W/320, 0.02W)` cap **plus** lossless isolate packing. An earlier version
  used that cap without isolate packing and stalled early (docs/16 M9); loosening it to the
  loose `c_max_of` (6.4× larger) caused irreversible hub bloat and cut regressions (docs/16
  M12). The v3 recipe keeps the tight cap and packs isolates locally.

#### `ml` initial solve

- If no distributed levels were needed (`cur_is_g`), run `run_dist_gggp_init` or
  `run_dist_diffusion_init` on `g`.
- If the coarsened graph is `<= small_thresh`, call `fold_solve_serial` on it (a cheap Rank-0
  gather of at most 4K vertices).
- Otherwise `run_dist_gggp_init` on the still-large graph.
- Then uncoarsen the distributed levels in reverse:
  - project labels;
  - `jet_par_refine` at every level;
  - `band_fm_polish` at `l == 0` and every time `n` has grown by 2× since the last polish;
  - `rebalance_and_refresh`.

#### `run_dist_gggp_init`

3 seeds of:

- pick a random `r0`;
- `DistFoldCtx::farthest_vertex(r0)` = `s0` (distributed BFS);
- `farthest_vertex(s0)` = `s1`;
- `grow_2src_balanced(s0, s1)`: batched multi-tier frontier growth from two sources, always
  expanding the lighter side; when the frontier would overshoot the balance target, truncate it
  by `df_mix64` (wave) or connectivity score (gggp);
- allgather the local labels into a global partition;
- `parallel_64bucket_rebalance`, `jet_par_refine`, `band_fm_polish`;
- keep the best balanced cut.

`wave` uses random hash truncation; `gggp` uses `w/(|e|-1)` connectivity. The docs/16 result:
the difference was negligible; the real problem with both is that they are one-level and cannot
contract hubs across 65..n/4. `ml` fixes that with distributed multilevel coarsening.

#### `run_dist_diffusion_init` (`ml_diff`)

3 seeds of normalized hypergraph diffusion on the distributed graph:

- seed 0/1: random Rademacher-like vectors;
- seed 2: harmonic electrical dipole between the geodesic extrema `s0` and `s1`;
- 24 Jacobi iterations (48 if `n <= 4096`), with `Allreduce` of the vertex vector and of
  sharded-hub sums each iteration;
- sort vertices by the diffused coordinate, split at half the total weight;
- `rebalance_and_refresh`, `jet_par_refine`, `band_fm_polish`;
- include one discrete 2-source GGGP seed as a competitor;
- keep the best balanced cut.

`ml_diff` eliminates Rank-0 entirely and gave the best `arabic-2005` cut (`7,207`, `-20.5%` vs
the Rank-0 baseline in docs/16), but it is weaker on high-diameter 3D FEM (`nlpkkt240`) because
the diffusion at a 3K-vertex core cannot span the mesh. That is why `ml` remains the default
mode, not `ml_diff`.

### 7.3 Which road should you expect?

| Situation | What runs | Why |
|---|---|---|
| default `RunOpts`, any graph | Rank-0 serial fold at `n <= 320` | highest quality; core is tiny |
| `--preset cluster-gpu`, normal shrink | Rank-0 serial fold at `n <= 320` | `dist_fold` size test fails; still tiny |
| `--preset cluster-gpu`, coarsening stalls at 7M | `dist_fold` `ml` | avoids a 7M-vertex Rank-0 gather |
| `--dist-fold 1 --dist-fold-mode ml_diff`, stall | distributed diffusion | zero Rank-0 |
| `--dist-fold 1 --dist-fold-mode wave/gggp`, stall | one-level BFS+growth | fast prototype; poor hubs |

---

## 8. Phase 5: uncoarsening and refinement

### 8.1 Projection

For each level from coarsest-1 down to 0:

```
fine.part[v] = coarse.part[ info.coarse_of[v] ]
```

Every fine vertex inherits its coarse cluster's label. This preserves the cut exactly: a net
that was cut on the coarse graph remains cut on the fine graph, and a net that was uncut remains
uncut (all its fine pins inherit the same label).

### 8.2 The ghost cache: exact 2-way gain in O(1)

Every rank stores, for each local incidence `(li, j)`, two bytes:

```
g0[li][j] = min(cap, number of pins of net e in part 0)
g1[li][j] = min(cap, number of pins of net e in part 1)
cap = max(2, bins)          // 2 by default
255 = uninitialized
```

For a 2-way move, you only need `0`, `1`, or `2+` on each side:

- if `s_my == 1` and `s_other > 0`: moving `v` uncuts the net, `+w(e)`;
- if `s_other == 0`: moving `v` newly cuts the net, `-w(e)`;
- otherwise the net's cut status does not change.

`ghost_gain(v)` is exactly this sum over `v`'s incident nets. It is O(degree) and needs no
network calls. For a singleton net the two conditions cancel (`+w` then `-w`), so the formula
is exact for nets of size >= 2 and harmless for size 1.

`refresh_ghosts` recomputes the global counts:

- for owned nets, count `s0/s1` over the full pin list (exact);
- for sharded hubs, count the local fragment and `MPI_Allreduce(SUM)` the unique hub list
  (`reduce_sharded_hub_counts`), giving the global count on every rank;
- compare against the previous count; if the saturated value did not change and
  `--slack-filter` is on, **do not send**. Otherwise ship the new `(s0,s1)` to every rank that
  owns a pin of the net (`alltoallv_net_multicast` when `--topo-dedup`, else `alltoallv_ints`);
- patch the local ghost slots using `LocalNetSlotIndex` (`net -> (li,j)` slots), which is built
  once per `inc` and invalidated when `inc` changes.

The `slack_filter` is the difference between "send every pin every wave" and "send only nets
whose 0/1/2+ state crosses a boundary". It is a correctness-preserving optimisation.

### 8.3 Jet refinement (`jet_par_refine`)

Jet is a parallel Fiduccia–Mattheyses variant:

1. `refresh_ghosts`.
2. Each rank collects boundary vertices whose `gain >= gain_floor` and that touch a cut net
   (or are the last pin on their side). On GPU, `GpuJetGraph::eval_gains` computes the same
   gain vector with a CUDA kernel; on CPU, `ghost_gain`.
3. All candidates are `allgatherv`'d globally with `(v, gain, priority)`.
4. **Standard mode (`det_jet = false`):** build a candidate lookup; for every owned small net
   (`<= tau_net`), keep the best candidate by `(gain, priority, id)` and suppress all other
   candidates on that net. Then flip the surviving candidates. This prevents two neighbours on
   the same small net from both moving in the same wave based on stale gains. Note that this
   standard suppression loops over `owned_ids` only; sharded hubs are not checked, which is why
   the deterministic mode was added.
5. **Deterministic mode (`--det-jet`):**
   - sort all candidates globally by `(gain desc, priority asc, v asc)`, deduplicate by `v`;
   - build `SimNet` records: initial `s0/s1` for every owned net and every sharded hub, plus
     the sorted list of candidate indices of movers on that net;
   - for two filter passes, replay the movers in global order **within each net**, accumulating
     the exact `delta` at the point each candidate would move;
   - `MPI_Allreduce(SUM)` the per-candidate real gain across ranks (each net is simulated on
     one owner);
   - eliminate candidates whose real gain is below `gain_floor`;
   - flip the survivors.
   This is "sorted prefix verification": a move that looked good locally but becomes bad after
   an earlier higher-priority move is removed. It matches serial FM much more closely than the
   standard suppression, but it can block correlated multi-vertex jumps on web DAGs, which is
   why it is opt-in and disabled in `cluster-gpu`.
6. **Afterburner:** after each main wave and rebalance, run two more waves with `gain_floor = 1`
   (only strictly positive moves). Stop early if a wave moves nothing.
7. **Acceptance:** keep `best_part` by `(balanced, cut)`. Roll back from greedy (non-explore)
   rounds if the cut got worse; exploratory rounds are allowed to keep a temporarily worse
   state, but the final answer is always the best seen.
8. `--jet-patience K`: stop after K non-improving rounds.
9. `--jet-fine-rounds K`: cap the number of rounds on large fine levels
   (`n > core*32` or `nnets > 100000`).

### 8.4 The 64-bucket rebalancer (`parallel_64bucket_rebalance_impl`)

Positive-gain moves can break the balance cap. Instead of a global sort:

- identify the overloaded part `p` and the excess weight;
- for every vertex currently in `p`, compute its move `loss = -gain` (the cut increase if it
  moves to the other side);
- put each candidate into one of 64 buckets by loss (`bucket_for_loss`: 0 for `loss <= 0`,
  then powers of two up to 2^29 and a final bucket);
- `MPI_Allreduce(SUM)` the 64 bucket weights;
- walk the buckets in increasing loss, find the cutoff bucket where the cumulative weight
  reaches the excess;
- ship only candidates at or below the cutoff; sort them by `(loss, fragility, weight, id)` and
  apply until the overloaded side is inside the cap, without pushing the other side over;
- with `--jet-oracle`, `fragility = 3*cut_pen - 2*frag_syn - tight_save` breaks ties by
  "how much boundary structure this vertex would damage" (lower is better).
- `rebalance_and_refresh` repeats this up to 4 times until the partition is balanced.

This is a **loss** bucket, not a gain-ratio bucket. It is O(n) local work + one 64-element
reduction, which is why it scales.

### 8.5 Ejection chains (`--eject-chain`)

A single vertex on the heavy side may have no legal move, while swapping it with a vertex on
the light side is beneficial. `ejection_chain_step`:

- collect up to 32 boundary candidates per side with gain `>= -1`;
- compute the exact joint effect of swapping one from each side, including the correction for
  nets that contain both candidates (so a swap is not double-counted);
- respect balance and the weight cap;
- apply the best zero-sum swaps, up to 3 passes.

It is off by default and only helps tight-balance cases where single moves are blocked.

### 8.6 Band-FM polish (`band_fm_polish`)

Jet is parallel and can leave 2–3 intertwined boundary vertices suboptimal. Band-FM:

1. `collect_band_vertices`: select boundary vertices (on a cut net, or the last pin on their
   side) scored by potential immediate uncut (`+w`) and fresh-cut risk (`-w`). If the band is
   smaller than `max_band_v/2`, optionally expand one hop along nets of size `<= 24`.
2. `gather_band_subhypergraph_to_root`: rank 0 builds a small serial hypergraph of the band,
   with the outside world collapsed to two fixed super-anchors (index 0 = side 0, index 1 =
   side 1). Both anchors are locked during FM.
3. `serial_fm_refine` on the band, with a patience limit.
4. `broadcast_band_updates`: rank 0 broadcasts the changed labels; every rank applies them and
   refreshes ghosts.

It is cheaper than a full serial FM and more exact than Jet on the boundary strip. In the
`cluster-gpu` preset it runs on the finest level, the first uncoarsening level, and whenever
`n` has grown by 1.35× since the last band polish. `--skip-jet-on-polish 1` then **skips Jet on
those levels**; Jet only runs if band FM returns `< 0` (no band). On non-band levels, both are
skipped. This is deliberate: the band is the only place where exact sequential polishing pays
off. It is also why disabling `--det-jet` in the preset is not the same as disabling Jet
everywhere.

For very small levels (`n <= 8192` and, when `fold_flow_max_pins >= 0`, `global_pins <= 400k`),
`band_fm_polish` simply calls `serial_polish`: gather the whole level to rank 0, run serial FM
and optional serial flow, broadcast back.

### 8.7 WHFC corridor flow (`--flow-corridor`)

Vertex-by-vertex refinement is myopic: it will not move a coordinated group of 20 vertices if
each single move has negative gain. Max-flow can see the whole group.

`whfc_corridor_flow_refine`:

1. Collect a **corridor** of boundary vertices incident to small cut nets (`<= flow_corr_tau`,
   default 64). At most `flow_corr_max_v` (default 20000) vertices.
2. Gather the small nets that touch the corridor to rank 0.
3. Build the Lawler hyperedge gadget for each corridor net:
   - `nin` and `nout` nodes;
   - every pin `v` -> `nin` with infinite capacity;
   - `nout` -> every pin `v` with infinite capacity;
   - one bridge `nin -> nout` with capacity `w(e)`.
   A net is separated only if that one bridge saturates, so the cut is counted once.
4. Nets with one corridor pin and a fixed outside side become direct `S -> u` or `u -> T`
   capacities. Multi-pin corridor nets are capped at **4096 such nets** (heaviest/smallest
   first), not 4096 pins.
5. Solve with `sync_push_relabel_maxflow`: synchronous active-queue push-relabel with a
   periodic backwards BFS relabel from the sink; extract the `S` side by a reverse BFS from `T`
   on the residual graph.
6. If the min-cut is unbalanced, **pierce**: lock a vertex on the lighter side to `S` or `T`
   and solve again, up to 10 rounds, keeping the best balanced cut.
7. Broadcast the new corridor labels, refresh ghosts, and accept only if the global cut/balance
   improves; otherwise roll back.

The name "WHFC" is the Weighted Hypergraph FlowCutter idea; the implementation is a bounded
corridor version of it.

### 8.8 Refinement scheduling summary

`refine_uncoarsened_level` (inside the uncoarsening loop) decides what runs:

| Condition | What runs |
|---|---|
| `use_band_polish` (refine = hybrid/jet_par and `band_polish_max_v > 0`) | band FM on selected levels; Jet only if band returns `< 0` or `skip-jet-on-polish` is off |
| otherwise, `refine = jet_par` | Jet (unless `skip-jet-on-polish` and the level is a "polish" level) |
| otherwise, `refine = impulse` | `impulse_refine` |
| `refine = fm` or a polish level with `localize_mb >= 0` and `n <= polish_max_n` | `serial_polish` (whole level to rank 0, serial FM + optional flow) |
| `flow_corridor` and `n <= flow_corr_max_n` (0 = no limit) | WHFC corridor flow |

`localize_mb` and `polish_max_n` are guards: gathering a whole level to rank 0 is only worth it
when the level is small enough. `--skip-jet-on-polish` is a speed/quality tradeoff, not a
correctness switch.

---

## 9. Phase 6: quality amplifiers

### 9.1 V-cycles (`--vcycles V`)

A V-cycle runs coarsen -> fold -> uncoarsen, then repeats with the previous partition as a
constraint. `preserve_part` makes `same_part` forbid merges that cross the current cut, so the
second coarsening groups vertices strictly inside each side. The saved coarsest partition is
restored if the second solve is worse. The result can only improve or stay equal because
`bisect_impl` keeps the best candidate by `(balanced, cut)`.

`--vcycles 1` (preset) disables the extra cycles; `--vcycles 2` is the quality option.

### 9.2 Cut-overlay ensemble (`--overlay M`)

Run `M` independent bisections with different seeds. Each vertex gets an `M`-bit signature
recording which side it landed on in each run. Contract every group of vertices with the same
signature into one overlay vertex. Solve the tiny overlay graph, project the result back, and
polish with Jet/flow. This is the K-SpecPart idea: keep the consensus, resolve only the
disagreements.

Details:

- only the first 64 runs are encoded in the signature (`bits = min(M, 64)`);
- the overlay graph is built by `remap_graph` with `n_ov` vertices and `ov_vw` summed weights;
- two overlay candidates are checked: the solved overlay partition and the best single-run
  partition refined on the overlay; both are projected and refined on the full graph;
- the best candidate by `(balanced, cut)` wins, so the overlay cannot be worse than the best
  single run.

`--overlay` is expensive (`M` full bisections) and is not in the `cluster-gpu` preset.

### 9.3 Deep-MGP communicator splitting (`--deep-mgp`)

After the top-level bisection, `label_rec_impl` splits the communicator:

```
k_l = k/2, k_r = k - k_l
nr_l = max(1, min(nranks-1, nranks * k_l / k))
rank < nr_l -> left sub-communicator; else right
MPI_Comm_split(g.comm, bit, rank, &sub_comm)
extract_subhypergraph_comm(g, sub_comm, side, bit, sub_to_orig)
recurse on each subgraph with its own k_l/k_r
```

Each rank belongs to exactly one sub-communicator, so the two recursive calls run concurrently
in time (the code calls both sequentially, but different ranks execute different branches).
Labels from the sub-communicator's rank 0 are written back through `sub_to_orig`, then
`MPI_Allreduce(SUM)` combines them on the parent communicator. This halves the number of ranks
working on each subproblem and is why `deep_mgp` reduces wall time (`-19%` to `-41%` in
docs/10) without changing the algorithm.

The split is proportional to `k_l/k`, not exactly half for odd `k`; the code clamps to at least
one rank per side.

### 9.4 Effective-resistance weights (`--eff-res K`)

`compute_eff_res_multipliers` runs a 4-probe damped Jacobi smoothing on the hypergraph:

- each vertex gets 4 Rademacher `±1` coordinates (the probe count is fixed at 4);
- for each iteration, compute each net's mean coordinate, update each vertex's coordinate to
  a damped average of its incident net means: `x = (1-alpha) * x + alpha * neighbor_avg`;
- for each net, compute `span2 = average_d (max_pin x_d - min_pin x_d)^2`;
- multiplier `1 / (0.15 + span2)`, clamped to `[0.25, 4.0]`;
- multiply `net_add(e)` by the multiplier in the proposal-loop coarsener.

> **Where it applies.** In this branch, `eff_mult` is computed and used only by the
> `heavy/lsh/ldh` proposal-loop path in `coarsen_once_impl`. `coarsen=agg`/`lp` return
> `cluster_rounds` before the multiplier is computed, so the `cluster-gpu` preset ignores
> `--eff-res`. The `feat/corridor-oracle` branch re-adds it to `cluster_rounds`.

> **Watch the damping default.** `RunOpts::eff_res_alpha` is documented as a "stretch penalty
> multiplier" and defaults to `4.0`, but the function interprets it as the Jacobi damping
> `alpha` and replaces any value outside `(0,1)` with `0.5`. So the effective default damping
> is **0.5**, not the `0.75` used in the theory worked example in `docs/15`. If you want 0.75,
> pass `--eff-res-alpha 0.75`. Also, `--eff-res K` sets K **iterations**, not K probes; the
> probe count is always 4.

Intuition: a tight local community has a small coordinate span (high multiplier, merge
encouraged). A narrow bridge has a large span (low multiplier, merge discouraged). This is the
HyperEF/SHyPar-style effective-resistance proxy.

It is off in `cluster-gpu` because it helped `webbase-1M` (`-11.1%`) but hurt `bcsstk30`
(`+30.5%` in docs/10); it is a graph-class knob.

### 9.5 `--louvain-penalty` and `--louvain-delay`

- `--louvain-penalty 0` (default) is a hard wall: cross-community targets are excluded.
- `--louvain-penalty p > 0` multiplies cross-community scores by `p`, keeping the wall soft.
- `--louvain-delay L` computes communities at coarsening level `L` instead of at level 0.

The docs/16 Track 1 result: hard Louvain (`0`) was better on `uk-2002` and `arabic-2005`;
soft `0.25` and delay `1` were worse. The lowered `sink_first` threshold (25%) was kept.

### 9.6 `--gpu-deep`

On a stall above `max(2*fold_at, 65536)`, retry with:
- `gpu_hub_sample = 64` (sample up to 64 pins per sharded hub for the GPU scorer);
- `star_absorb = true`;
- `c_max` relaxed by up to 16× (capped at the global cap).

This helps 3D FEM (`nlpkkt240`: coarsest handoff 1.9M -> 1.05M, `ms_local 82.7s -> 23.98s`)
and bipartite (`aff-orkut` `ms_local 303s -> 131s`), but it **hurts** web crawls (`uk-2002`
cut `31,090 -> 38,349`, `arabic-2005` `9,071 -> 12,687`). It is off by default. The reason is
that random cross-hub merges lock irreversible bad boundaries into coarse supernodes.

---

## 10. Phase 7: the `k`-way finale

### 10.1 Topology mapping (`--topo-map`)

`topo_map_parts` rearranges part IDs so that heavily communicating parts sit on the same
physical node:

1. Build a `k x k` quotient matrix `q_mat`: for every net, find its distinct parts, distribute
   the net weight equally over all part pairs.
2. Build exact masks (`k <= 64`) of the parts each net touches, merge identical masks, and keep
   up to 4096 distinct masks.
3. Rank 0 evaluates a permutation `perm` of part IDs with a surrogate:
   - `mask` term: `w * (#distinct nodes touched)`;
   - `q_mat` term: sum of `q_mat[a][b]` for pairs placed on different nodes, divided by 64.
4. Greedy 2-opt: swap two part IDs that are currently on different nodes if it lowers the
   surrogate; 16 iterations.
5. Apply the permutation to `g.part`, measure the exact `inter_node_volume`, and keep the
   permutation only if it improved; otherwise roll back.

This is a pure relabelling: cut and balance are unchanged, only the mapping of part IDs to
physical nodes changes.

### 10.2 Direct `k`-way volume polish (`--kway-vol-polish`)

Recursive bisection optimises 2-way cut one split at a time, which is not exactly the same as
`k`-way connectivity. `kway_vol_polish` improves the final `k`-way objective directly.

**Path 1 (small graphs):** if `n <= 32768` and no asymmetric `topo_alpha`, gather the graph to
rank 0, build `KWayState` from the topology, run `kway_refine` (multi-round `k`-way FM with
`phi=2.5`, `maxrounds=8`), and accept only if the `k`-way cut improves and balance holds.

**Path 2 (distributed):**

1. For every net, build two bitplanes per 64-part word:
   - `b1[p] = 1` iff part `p` has at least one pin in the net;
   - `b2[p] = 1` iff part `p` has at least two pins.
   These are `2 * words * 64` bits per net; for `k=64`, 16 bytes per net.
2. Merge bitplanes across ranks with a custom commutative `MPI_Op` (`Sat2OpGuard`):
   `b1 = a1 | b1`, `b2 = a2 | b2 | (a1 & b1)`.
   For sharded hubs, the merged bitplanes are computed once and broadcast to net owners.
3. For each local vertex, evaluate a move from `from` to every `to`:
   - `lose_from` = `b1[from] && !b2[from]` (this vertex is the last pin of `from`);
   - `gain_to` = `!b1[to]` (the target part is empty in this net);
   - delta connectivity = `(lose_from ? 1 : 0) - (gain_to ? 1 : 0)`;
   - with `--topo-alpha > 1`, also compute the node-level `b1/b2` and add
     `(alpha-1) * delta_node`;
   - require `weight[to] + vw <= (1+eps)*W/k`;
   - keep the best strictly positive gain.
4. Each rank ships its top `frontier` moves; all moves are gathered, sorted by score desc,
   and applied in a batch. Evaluate the exact `(cut, comm_vol, inter_node_vol, balance)`;
   keep the batch only if the objective improves and balance holds; otherwise roll back.
5. Up to 3 passes, with a second attempt using 1/4 of the batch if the full batch fails.

The 2-bit representation is exact for connectivity because a move only changes the cut status
when it removes the last pin from a part (`1 -> 0`) or adds the first pin to a part (`0 -> 1`).
Counts above 2 are irrelevant.

---

## 11. Phase 8: measuring and verifying

### 11.1 Metrics

- **`R.cut`** = `eval_cut_metric(g, k, soed=false)`:
  `sum over nets with lambda_e > 1 of (lambda_e - 1) * w(e)`. For `k=2` this is the cut
  weight; for `k>2` it is connectivity.
- **`R.comm_vol`** = `eval_cut_metric(g, k, soed=true)`:
  `sum over nets with lambda_e > 1 of lambda_e * w(e)`. For `k=2` it equals the cut.
- **`R.inter_node_soed`** = `eval_cut_metric(g, k, soed=true, label_div=node_size)`:
  `sum over nets with lambda_node > 1 of lambda_node(e) * w(e)`, where `lambda_node` is the
  number of distinct **nodes** touched by the net. If `k <= node_size`, it is 0.
- **`R.imb`** = `max_part_weight / (W/k) - 1`.
- **`R.balanced`** = every part weight `<= (1+eps) * W/k`.
- **`R.hash`** = FNV-1a over all labels; used for bit-parity checks.
- **`R.ok`** = `fit && balanced && cut >= 0`.

### 11.2 The `RESULT` and `LEVEL` lines

`print_result` prints one `RESULT` line with:
- problem: `name`, `k`, `eps`, `seed`, `ranks`;
- quality: `cut`, `comm_vol`, `inter_node_soed`, `imb`, `balanced`;
- size: `n`, `coarse_n`;
- configuration: every knob (coarsen, schema, refine, tau, hub, vcycles, overlay, etc.);
- timing: `ms_total`, `ms_coarsen`, `ms_fold`, `ms_local`, `ms_refine`;
- memory: `max_pins`, `max_net_stored`, `peak_bytes`, `band_bytes`, `peak_rss_bytes`,
  `peak_device_bytes`, `offload_bytes`;
- communication: `ghost_msgs`, `ints_sent`, `comm_ints`, intra/inter node counts, bytes,
  alltoall rounds;
- GPU bins: `bins_thread`, `bins_warp`, `bins_cta`, `max_cta_pins`;
- `cuda`, `fit`, `hash`, `ok`.

`LEVEL` lines are emitted for each coarsen/fold/refine level when `profile_levels` is on:
`phase`, `level`, `n`, `n_out`, `max_cluster_w`, `heavy_root`, `rated/fallback` merges,
`hub_only`, `unmatched`, `intra/inter` merges, `pins`, `cut_nets`, `band_pins`, `band_bytes`,
`cut`, `proj_cut`, `ms`. `--bench 1` selects the `run_partition_impl<false>` template and strips
the telemetry (and the dedicated `eval_dist_mpi_bench` executable compiles with
`-DDIST_BENCHMARK`).

### 11.3 `mpi_self_check`

`--self-check` runs a battery of invariants:

- coarsening mapping parity vs `serial_heavy_coarse`;
- owner-arbitration validity and weight conservation;
- projection cut equality;
- impulse prefix vs brute force;
- `ghost_gain` vs exact gain on every vertex;
- balance after impulse refinement;
- determinism over 100 runs;
- `topo_agg` hash/cut parity vs flat;
- max-flow oracle against two known graphs;
- two-hop hub collapse;
- novel features (Jet, flow, eff-res, V-cycles, overlay, deep-MGP);
- net dedup, topo dedup, `k=64` bitmask, topo map, twin/minhash, MatrixMarket loader parity.

It is a correctness gate, not a benchmark. The cluster reports in docs/12–13 use it before
every suite.

---

## 12. A concrete end-to-end trace

### 12.1 The 6-friend graph, step by step

Input matrix (6 rows, 4 columns):

```
         A B C D
friend 0 1 0 0 0
friend 1 1 1 0 0
friend 2 1 1 1 0
friend 3 0 0 1 1
friend 4 0 0 0 1
friend 5 0 0 0 1
```

With 2 ranks, `v0 = [0,3,6]`. Nets: A `{0,1,2}`, B `{1,2}`, C `{2,3}`, D `{3,4,5}`.
`hub_cap=64`, so all nets are small and stored whole on their majority owner. Rank 0 owns
vertices 0–2 and therefore A and B; C ties 1–1 (vertex 2 on rank 0, vertex 3 on rank 1), and
the lowest-rank tie-break gives C to rank 0; rank 1 owns D.

Coarsening (agg, owner):

- heavy scores: 0–1 share A (1/(3-1) = .5); 0–2 share A (.5); 1–2 share A+B (.5 + 1 = 1.5);
  2–3 share C (1); 3–4 share D (1/2); 3–5 share D (.5); 4–5 share D (.5).
- best proposal for 1 is 2 (score 1.5), for 0 is 1 or 2 (.5), for 3 is 2 (1) or 4 (.5), etc.
- owner arbitration accepts 1–2 and possibly 3–4/5, under `c_max`.
- After one level, clusters might be `{0}`, `{1,2}`, `{3,4,5}` (or similar). The coarse net A
  has pins `{0, {1,2}}`, B `{{1,2}}` (size 1 -> dropped), C `{{1,2}, {3,4,5}}`, D `{{3,4,5}}`
  (size 1 -> dropped). The coarse graph has 3 vertices and 2 nets.
- Next level: cluster `{0}` and `{1,2}` share A; cluster `{1,2}` and `{3,4,5}` share C. If the
  cut target is 3/3, the solver should put `{0},{1,2}` together and `{3,4,5}` alone.

Fold at `n <= 320`: the coarse graph is already tiny. `fold_solve_serial` gathers it to rank 0,
runs the serial PHG hierarchy (probably no further levels), runs 64 GHG seeds, each followed by
FM; the best balanced cut is `{0,1,2} | {3,4,5}` with cut 1.

Uncoarsening: project `{0,1,2}` and `{3,4,5}` back. Jet/band-FM/flow see cut 1 and cannot
improve it (0 is impossible unless C is uncut, which would require 2 and 3 on the same side,
but then A/D/B balance changes). Final cut = 1, imbalance = 0.

This is exactly the toy example in `docs/14`; the code's path is the same, just with the
machinery described above.

### 12.2 A real run: `uk-2002`, `k=2`, `np=4`

From docs/16 (`1543060`, `1543069`, `1543071`):

- Rank-0 fold with compact stack (`1543049`): cut `31,090`, `261.4s`, `5.12 GiB/rank`
  (the uncompacted baseline was `244.1s`, `8.09 GiB/rank`, same cut);
- `ml` dist-fold (v3): cut `42,566`, `200.4s`, `5.33 GiB/rank` (Rank-0 gather avoided, but
  quality gap);
- `ml` + `--dist-fold-exact 1`: cut `35,814`, `130.8s`, `4.73 GiB/rank` (the exact 2-hop
  rating on owned small nets closed most of the gap and beat Mt-KaHyPar `8t`'s `40,518`);
- `ml` + conditional sink-first: cut `35,174`, `200.0s`, `4.73 GiB/rank` (best distributed
  cut);
- `ml_diff` + exact: cut `44,345`, `134.0s` (zero Rank-0, faster, worse quality than `ml`);
- `ml_diff` + conditional sink-first at `np=8`: `41,570`, `137.1s`, `3.46 GiB/rank`.

The lesson: `dist_fold` is a response to a stall, not a free quality upgrade. `ml` + exact +
sink-first is the best distributed recipe on this graph; `ml_diff` is the zero-Rank-0 memory
choice; the Rank-0 fold is still the quality reference.

---

## 13. Branch map and what is *not* in this branch

### 13.1 Branches

| Branch | Position | What it adds |
|---|---|---|
| `main` | `e942ce7` | Round 1/2/3 features: Jet oracle, 4-tier CUDA pool (small/warp/CTA/global), net dedup, det-Jet, ejection chains, topo dedup/map, 2-bit k-way polish, band-FM, compact dedup, cached slot_idx, docs 14/15 |
| `feat/louvain-and-2src-init` (current) | `d5a5b08`, 38 commits ahead of `main` | Louvain community wall, GPU-deep, distributed fold (`ml`/`ml_diff`/`wave`/`gggp`), 2-source SSSP init, exact dist-fold rating, compact stack, Track 1–4 tuning, docs 16 |
| `feat/corridor-oracle` | 4 commits off `main` | `--corridor-contract` (degree-2 non-hub corridor pre-contraction) and `--spade-oracle` (relative-tightness pass-0 hold-back + eff-res scoring; disables GPU) |
| `feat/vertex-oracle` | 4 commits off `main` | `--vertex-oracle 1..6`: H0 anchor priority, 4D Jacobi coordinates, relational edge scoring, Spade-Lite hold-back, G-kway weight tie-break, MIS-2 stationary root election |

The current branch **does not contain** `--corridor-contract`, `--spade-oracle`,
`--vertex-oracle`, `--vo-*`, `v_prio`, or `v_coord`. A grep on `test/src` and `test/apps`
confirms it. If you want to combine them, you must cherry-pick or merge; the changes touch
`mpi_coarsen.cpp`, `mpi_spectral.cpp`, `mpi_dist.hpp`, and `mpi_jet_par.cpp`, and they were
designed against `main`'s `coarsen_once`, not against the current `cluster_rounds` with
Louvain.

### 13.2 `feat/corridor-oracle` in one paragraph

- **`corridor_contract_level`**: only a degree-2 vertex whose two incident nets are both
  `<= tau_net` and whose best net is a strict 2-pin link is merged along that link. This
  contracts dead-weight chains without bridging across a giant hub. It requires at least 2% of
  `n` merges, otherwise it returns "no shrink". It runs as a pre-contraction pass in
  `coarsen_once_impl`.
- **`--spade-oracle`**: in `cluster_rounds`, compute each vertex's average tightness
  `sum w*64/|e| / degree` and degree; hold back vertices with tightness `< 2/3` of the global
  mean and degree not hub-like during pass 0. Enable only if 5%–70% of vertices hold back.
  It disables the GPU cluster path; if `--eff-res` is also set, the CPU scorer uses the
  effective-resistance multipliers. This is a topology-guarded hold-back, not the full spectral
  vertex oracle.

### 13.3 `feat/vertex-oracle` in one paragraph

`init_vertex_oracle_h0` computes:
- `v_prio[v]` (0..256): anchor priority from harmonic hyperedge tightness, log-degree penalty,
  and multilevel mass saturation;
- `v_coord[v]`: four quantized 16-bit coordinates from 3 sweeps of damped bipartite Jacobi
  (0.75), mean-centered, MAD-normalized.

`oracle_net_add` adjusts each net's heavy-edge score:
- `vo-net-mode 1` (mild): boost compact clusters, damp high-span bridges;
- `vo-net-mode 2` (relational edge): also use pin-anchor homogeneity (`ap_gap`, min/mean
  priority);
- `vo-net-mode 3` (Spade prune): strongly down-weight high-span bridges.

Other switches:
- `--vo-hold`: pass-0 hold-back for `v_prio < 120`;
- `--vo-wt-tie`: on equal score, prefer lighter target clusters (G-kway);
- `--vo-root-elect`: a target with `>=2` incoming proposals and `v_prio[target] >=
  v_prio[best source]` cancels its own outgoing proposal and becomes a stationary star center
  (MIS-2-style), so it can absorb several sources in one round.

The docs/15 verdicts: Jet ordering is the only universally safe oracle and is merged into
`main`; the coarsening oracles are graph-class dependent (strong on `torso1`/`com-youtube`,
regressions on `web-Google`, high variance).

---

## 14. Corrections to the older docs

These are the discrepancies I found while auditing the code. The current code is the source of
truth; the list is here so you do not learn a wrong mental model from the older notes.

1. **"Column-net model" naming.**
   `docs/14` and `docs/06` call the code's mapping "column-net". The code maps rows to vertices
   and columns to nets, which is the standard **row-net model**. The mapping itself (row =
   vertex, column = net) is correct; only the label is wrong.

2. **"Only Rank 0 parses the matrix".**
   For `nranks > 1`, `load_and_slice_mtx` dispatches to `load_and_slice_mtx_parallel`, which
   reads disjoint byte windows on every rank and routes entries to column owners. Rank 0 only
   reads the header before the parallel phase (it still reads its own byte window). The
   rank-0-only path is the `nranks == 1` / legacy path.

3. **`c_max` formula.**
   `docs/15` says `c_max = c(V0) / (160k)`. The code's `c_max_of` is
   `max(2, max(W/320, 0.02*W))`, which is effectively `0.02*W` for realistic `W`. The
   `dist_fold` `ml` path deliberately uses the **smaller** `min(W/320, 0.02*W)`; `c_max_of`
   is the looser global cap. These are different knobs with different effects.

4. **`--dist-fold` is a stall fallback, not the normal path.**
   It triggers only when the coarsest graph is still above
   `max(4*core, dist_fold_min_n)`, i.e. when coarsening stalled above the core. The normal
   `n <= 320` exit always uses `fold_solve_serial`, even with `--dist-fold 1`.

5. **GPU tiers are four, not three.**
   Small / warp / CTA / persistent-global. The tier is chosen by **total incident pin count**
   (sum of the sizes of the vertex's incident nets), not by vertex degree alone.
   `classify_vertices_by_pin_tier` computes `pins_deg` that way.

6. **Twin contraction is not always exact.**
   It always uses 128-bit hashes. Exact full incident-list equality is checked only for
   `degree <= 8`; above that, the 128-bit hash is the identity.

7. **WHFC corridor cap.**
   `solve_corridor_flow_on_root` caps the number of **multi-pin corridor nets** at 4096, not
   the number of pins. Single-corridor-pin terminal nets are folded into `S`/`T` capacities
   before the cap. The corridor itself is `flow_corr_max_v` vertices (default 20000) and nets
   up to `flow_corr_tau` (default 64).

8. **The 64-bucket rebalancer buckets by loss, not gain ratio.**
   `bucket_for_loss(loss)` uses `loss = -gain`; bucket 0 is `loss <= 0`, then powers of two.
   The doc's "logarithmic gain-ratio" is inaccurate.

9. **`R.cut` vs `R.comm_vol` vs `R.inter_node_soed`.**
   For `k > 2`:
   - `R.cut` = `sum (lambda_e - 1) w(e)` (connectivity);
   - `R.comm_vol` = `sum lambda_e w(e)` (total external volume);
   - `R.inter_node_soed` = `sum lambda_node(e) w(e)` (distinct nodes, not minus one).
   For `k = 2` all three equal the cut weight. The docs sometimes call all of them "SOED".

10. **The `cluster-gpu` preset is smaller than the appendix claims.**
    It does **not** enable `--topo-map`, `--kway-vol-polish`, `--det-jet`, `--eject-chain`,
    `--twin-contract`, `--eff-res`, `--overlay`, or `--vcycles 2`. Those are separate
    experiments. The preset sets `vcycles=1` and `det_jet=0`.

11. **`--merge-frac` does not affect `agg`/`lp`.**
    `cluster_rounds` hardcodes a 60% merge budget. `--merge-frac` only feeds the central
    `accept_all` path (`heavy/lsh/ldh`), and it is ignored for `match`.

12. **`--cmax-mode` does not affect `agg`/`lp`/`match`.**
    Those modes force `level_cap_of` regardless of `--cmax-mode`. `fixed` only applies to the
    `heavy/lsh/ldh` path.

13. **`--skip-jet-on-polish` can silently disable Jet.**
    With `band_polish_max_v > 0` and `skip_jet_on_polish=1`, Jet runs only when
    `band_fm_polish` returns `< 0`. On non-band levels both are skipped. This is exactly the
    `docs/16` M3 bug: `eval_gpu_deep.sbatch` copied the flag and the `--det-jet` comparison
    was skipped. It is a deliberate speed/quality tradeoff, not a no-op.

14. **Band-FM is not "distance <= 2 from cut nets".**
    It selects vertices on cut nets (or the last pin on their side), then optionally expands
    one hop along nets of size `<= 24` if the band is small. It gathers the band to rank 0 and
    runs serial FM, then broadcasts labels.

15. **`dist_fold` mode names.**
    `wave` and `gggp` are one-level BFS + 2-source growth, not multilevel. `ml` is the
    multilevel linear PHG; `ml_diff` is the zero-Rank-0 diffusion variant. `ml` is the default
    mode when `--dist-fold 1`, and `--dist-fold` itself defaults to false.

16. **`deep_mgp` split is proportional, not exactly half.**
    `nr_l = max(1, min(nranks-1, nranks*k_l/k))`; for odd `k`, the left/right rank counts are
    not equal.

17. **Overlay encodes at most 64 runs.**
    `bits = min(M, 64)`; extra runs do not contribute to the signature. The overlay graph can
    still be solved, but the ensemble information is truncated.

18. **`topo_map_parts` uses a surrogate before the exact check.**
    Rank 0 optimises an approximate quotient/mask cost with greedy 2-opt, then applies the
    permutation and accepts it only if the exact inter-node volume decreased. The surrogate
    alone is not the objective.

19. **`kway_vol_polish` path selection.**
    For `n <= 32768` and no `topo_alpha`, it runs serial `kway_refine` on rank 0. Otherwise it
    uses the distributed 2-bit bitplanes, 3 passes, and up to 2 attempts per pass (full batch,
    then 1/4 batch). It accepts only balanced objective improvements.

20. **Host-pinned staging (`--gpu-persist`) and UCX wrapper (`--cuda-mpi`) were pruned.**
    They were measured slower or higher RSS on PCIe GPUs (see [docs/16](16-louvain-gpu-and-dist-fold-findings.md) Track 3 and [docs/19](19-pruned-experiments-graveyard.md)) and replaced by direct internal GPU arbitration (`--gpu-arb`) and GPU CUB contraction (`--gpu-contract`).

21. **`bipartite_bin_stats` is telemetry, not dispatch.**
    It bins net sizes (`<= 8`, `9..32`, `> 32`) and reports `bins_thread/warp/cta`. The GPU
    dispatch uses `classify_vertices_by_pin_tier` (total pin count), not these bins. The old
    docs/10 description ("vertex degrees / net sizes into Thread <=4 ...") is stale.

22. **`--louvain-delay` is a level index, not a count of delayed coarsening passes.**
    `0` computes at the finest level before coarsening; `L > 0` computes at level `L`.

23. **`--eff-res-alpha` is damping, not a stretch multiplier.**
    `RunOpts` describes it as a "resistance stretch penalty multiplier" and defaults it to
    `4.0`, but `compute_eff_res_multipliers` uses it as the Jacobi damping `alpha` and clamps
    every value outside `(0,1)` to `0.5`. The effective default damping is therefore `0.5`, not
    the `0.75` in the `docs/15` worked example. Pass `--eff-res-alpha 0.75` to get 0.75.

24. **`--eff-res K` sets iterations, not probes.**
    The parser sets `eff_res_iters = K`; `compute_eff_res_multipliers` always uses `D = 4`
    Rademacher probes. The header comment "K pure Jacobi/Chebyshev sweeps" is the correct
    interpretation.

25. **Louvain degeneracy threshold is 80%, not 90%.**
    The header comment in `mpi_spectral.hpp` says `>90%` singletons or one mega-community; the
    code returns empty at `n_comms * 5 > n * 4` or `max_csz * 5 > n * 4`, i.e. 80%.

26. **`--eff-res` does not affect `coarsen=agg`/`lp` on this branch.**
    `coarsen_once_impl` returns `cluster_rounds(...)` before it computes `eff_mult`, and the
    current `score_vertex_on_cpu`/`cluster_rounds` do not take the multiplier vector. So the
    `cluster-gpu` preset (which uses `agg`) ignores `--eff-res`. It works on the
    `heavy/lsh/ldh` proposal-loop path. `feat/corridor-oracle` re-adds it to `cluster_rounds`,
    which is why the branch's `--spade-oracle` can use it.

27. **`ms_fold` is always zero.**
    `RunResult::ms_fold` is declared and printed, but no code accumulates it. The fold solve
    time is added to `ms_local` (`R.ms_local += mfold` in `bisect_vcycle_impl`). If you need a
    separate fold time, measure `ms_local` before/after `fold_solve` or add the accumulation.

28. **Negative-gain exploration is in the main Jet round, not the afterburner.**
    `jet_par_refine` sets `explore = (r % 2 == 0) && best_bal && r < rounds-1` and passes
    `neg_floor` only on those rounds. The two afterburner waves always use `gain_floor = 1`
    (strictly positive). `docs/14` says the afterburner allows slightly negative moves; that is
    backwards.

29. **`--star-absorb` is not degree-1 leaf folding.**
    It lets a target with no outgoing proposal absorb **several sources** up to `c_max`.
    Degree-1 leaf folding is `--spoke-contract`. `docs/14` describes `--star-absorb` as
    "absorbs degree-1 pendant vertices", which is the wrong flag.

30. **Jet only evaluates boundary vertices.**
    `run_jet_wave` skips every vertex that is not on a cut net and is not the last pin on its
    side. `docs/14` says "every vertex looks at its current cached g0/g1"; only the boundary
    subset does.

31. **`gather_graph` is rank-0; parallel seed evaluation is a separate step.**
    The gather itself collects the distributed graph onto rank 0. The "different ranks explore
    different seeds" behaviour comes from `evaluate_fold_seeds_parallel`, which broadcasts the
    already-coarsened tiny hypergraph to all ranks. `docs/14` conflates the two.

32. **Ejection chains are pair swaps, not general multi-vertex cycles.**
    `ejection_chain_step` scores up to 32 candidates per side and applies best pairs (with a
    correction for nets containing both), up to 3 passes. It does not search arbitrary cycles
    `A -> 1, B -> 0, C -> 1`. `docs/14` calls them "compound multi-vertex swap cycles"; the
    implementation is pairwise.

33. **The central fallback ignores `--hub-fallback`.**
    The `cluster_rounds` fallback (`pack_remaining_roots`) respects `packable` (true isolates by
    default, hub-only with `--hub-fallback`). The central `accept_all` fallback pairs **all**
    remaining non-isolate roots, hub-only included, whenever `opt.fallback` is true (the
    default). That is a real difference between `--schema central` and `--schema owner`, not
    just a communication difference.

---

## 15. Where to look in the code

### The distributed partitioner (`test/src/dist_patoh/`)

| File | What it owns |
|---|---|
| `mpi_dist.hpp` / `mpi_dist.cpp` | `DistGraph`, `RunOpts`, loader, slicing, ownership/sharding, topo comms, remap, net dedup, ghosts, metrics, extraction, compaction |
| `mpi_fold.cpp` | `run_partition`, `bisect_impl`, `bisect_vcycle_impl`, `label_rec_impl`, `mpi_self_check` |
| `mpi_coarsen.cpp` | all coarsening modes, owner arbitration, two-hop/hub-chunk, twin/spoke, Louvain integration, `dist_linear_phg` |
| `mpi_refine.cpp` | `fold_solve`, serial fold, parallel seeds, distributed fold, band-FM, serial polish, diffusion/GGGP init |
| `mpi_jet_par.cpp` | Jet waves, 64-bucket rebalancer, ejection chains, topo map, `k`-way bitplane polish |
| `mpi_whfc_flow.cpp` | push-relabel max-flow, corridor extraction, Lawler gadget, piercing |
| `mpi_spectral.cpp` | effective-resistance multipliers, distributed Louvain |
| `mpi_cuda_kernels.cu` / `.hpp` | GPU cluster tiers, Jet gain kernel, deterministic Jet simulation, pinned staging |
| `mpi_cuda_kernels_stub.cpp` | CPU-only stubs (no CUDA build) |

### Serial building blocks used by the MPI path

| File | What it owns |
|---|---|
| `hypergraph.cpp` | serial hypergraph build, `sigma`, gain, cut |
| `lsh_cluster.cpp` | `phg_cluster_level`, `contract_hypergraph` (serial fold hierarchy) |
| `init_partition.cpp` | GHG, 2-source SSSP, serial FM, seed portfolio |
| `refine_flow.cpp` | serial max-flow + piercing for the fold/band |
| `kway_fm.cpp` | serial `k`-way FM used by small `kway_vol_polish` |

### The rest of the repo (not on the MPI critical path)

`test/src/*.cpp` (`csr`, `generators`, `mm_loader`, `reorder_*`, `spmv`, `spmm`,
`csr_cluster`, `jaccard`, `var_cluster`, `bench_common`) and the `bench_*` / `eval_pipeline`
apps belong to the SpMV/reordering half of the thesis. `dist.cpp`, `multilevel.cpp`,
`experiments.cpp`, `bfm.cpp`, `refine_*` (non-MPI) are serial/GPU prototypes and baselines.
Do not confuse them with the MPI partitioner; they are useful for comparison and for the serial
fold's building blocks.

---

## 16. Flag cheat sheet

### Problem and balance

| Flag | Default | Meaning |
|---|---|---|
| `--k` | 2 | number of parts; must be a power of two |
| `--eps` | 0.05 | max relative imbalance |
| `--seed` | 1 | RNG seed |
| `--seeds` | 1 | repeat the whole run with seed+0.. |
| `--weights random` | off | random vertex weights |

### Graph storage and communication

| Flag | Default | Meaning |
|---|---|---|
| `--tau-net` | 64 | largest net scored exactly |
| `--hub-cap` | 64 | largest net stored whole; above it shard |
| `--fanout` | 1 | enable hub sharding |
| `--bins` | 2 | ghost saturation cap = max(2, bins) |
| `--slack-filter` | 1 | skip ghost updates when 0/1/2+ unchanged |
| `--node-size` | 4 | ranks per simulated node |
| `--topo-agg` | 0 | 2-level intra/inter collectives |
| `--topo-dedup` | 0 | dedup + delta-varint leader payloads (implies topo-agg) |
| `--cuda` | auto | 0 force CPU, 1 enable CUDA |

### Coarsening

| Flag | Default | Meaning |
|---|---|---|
| `--coarsen` | heavy | heavy/lsh/ldh/match/agg/lp |
| `--schema` | central | central/owner/twostage/buckets/star |
| `--cmax-mode` | fixed | fixed/level (level forced for agg/match/lp) |
| `--merge-frac` | 0 | central path merge budget; 0.6 in preset |
| `--core` / `--v-fold` | 320 | stop coarsening at max(core, v_fold) |
| `--rounds` | 20 | refinement rounds |
| `--min-shrink-pct` | 0 | stop after 2 weak levels (0.04 in preset) |
| `--twin-contract` | 0 | 128-bit twin pre-contraction |
| `--spoke-contract` | 0 | degree-1 hub-leaf folding |
| `--twohop-dist` | 0 | pivot-sibling and hub-leaf pairing |
| `--hub-chunk` | 0 | chunk hub-only vertices into partners |
| `--minhash-chunk` | 0 | Weighted MinHash ordering inside hub-chunk |
| `--scale-hubs` | 0 | seeded hub pin scoring |
| `--hub-vote` | 0 | capped local hub voting |
| `--hub-anchor-k` | 0 | K global hub anchors |
| `--louvain-comm` | 0 | community wall |
| `--louvain-penalty` | 0 | 0 = hard wall; >0 = soft multiplier |
| `--louvain-delay` | 0 | level index for community computation |
| `--gpu-deep` | 0 | hub-sampled GPU retry on stall |
| `--gpu-hub-sample` | 0 | pins sampled per hub in GPU-deep |
| `--net-dedup` | 0 | lossless parallel-net merge |
| `--compact-stack` | 1 | flatten inactive stack frames |

### Coarsest solve and refinement

| Flag | Default | Meaning |
|---|---|---|
| `--dist-fold` | 0 | distributed fold on a stall |
| `--dist-fold-min-n` | 32768 | minimum stalled size to trigger |
| `--dist-fold-mode` | ml | ml/ml_diff/wave/gggp |
| `--dist-fold-exact` | 1 | exact 2-hop rating inside dist-fold |
| `--parallel-fold-seeds` | 0 | distribute fold seeds across ranks |
| `--init-sssp` | 0 | add 2-source SSSP seeds |
| `--refine` | impulse | impulse/fm/hybrid/jet_par |
| `--det-jet` | 0 | deterministic prefix-exact Jet |
| `--eject-chain` | 0 | balanced swaps |
| `--jet-oracle` | 0 | boundary priority/fragility |
| `--jet-patience` | 0 | early stop |
| `--jet-fine-rounds` | 0 | cap rounds on large fine levels |
| `--vcycles` | 1 | iterated V-cycles |
| `--overlay` | 0 | cut-overlay ensemble size |
| `--deep-mgp` | 0 | split communicators per recursion |
| `--flow-corridor` | 0 | WHFC corridor flow |
| `--flow-corr-max-n` | 0 | only run flow when n <= this (0 = always) |
| `--flow-corr-max-v` | 20000 | corridor vertices |
| `--flow-corr-tau` | 64 | max net size in corridor |
| `--band-polish-max-v` | 0 | band-FM vertex budget |
| `--skip-jet-on-polish` | 0 | skip Jet on band/polish levels |
| `--polish-max-n` | -1 | serial polish gate |
| `--fold-flow-max-pins` | -1 | gate serial flow in fold |
| `--eff-res` | 0 | effective-resistance probes |

### `k`-way finale

| Flag | Default | Meaning |
|---|---|---|
| `--topo-map` | 0 | permute part IDs to reduce inter-node volume |
| `--topo-alpha` | 1.0 | inter-node weight in `k`-way polish |
| `--kway-vol-polish` | 0 | direct `k`-way connectivity polish |

---

## 17. Cost model (what is expensive)

- **Loader:** two passes over a byte window per rank; O(pins) communication to column owners.
  The dominant cost is the alltoall of `(col,row)` pairs, batched at ~64 MB/rank.
- **Coarsening:** O(pins) per pass for scoring + one `alltoallv` per arbitration round + a
  gather of accepted pairs. `agg` does up to 6 passes; `owner_pair_round` sends 4 ints per
  proposal; `owner_star_round` sends 4 ints per proposal and accepts many.
- **Ghost refresh:** O(pins) plus one multicast/alltoall of changed nets. The `slack_filter`
  makes it proportional to the number of nets whose 0/1/2+ state changed, not to all pins.
- **Jet:** O(candidates + pins of nets that own a candidate) per wave, plus an allgather of
  candidates and one `MPI_Allreduce` of candidate gains in det-jet. The afterburner adds at
  most two more waves per round.
- **Rebalance:** O(n) local + one 64-element Allreduce + one allgather of candidates.
- **Band-FM:** O(band pins) communication + serial FM on rank 0.
- **WHFC flow:** O(corridor pins) gather + push-relabel on up to 20000 vertices and 4096
  multi-nets, up to 10 piercing rounds.
- **Serial fold:** O(core pins) gather + serial PHG + seeds*FM/flow. This is the Rank-0 memory
  and time spike; it is why `dist_fold` exists for stalls.
- **`k`-way polish:** O(k/64 * nnets) bitplanes, one `MPI_Op` reduction per pass, a gather of
  candidate moves, up to 3 passes.
- **Memory:** per rank, `v0/vw/part/comm_id` are O(n); `net_w/net_size/net_owner/sharded` are
  O(nnets); `owned_pins` + `hub_pins` + `inc` are O(local pins); ghosts are O(inc) bytes.
  `compact_stack` drops the inactive frames' bulky arrays; `DIST_PATOH_MEM_AUDIT=1` prints
  `V/E/sig/pins/inc/vec_ovh/HWM/touch%` per phase.

---

## 18. Known limitations and open problems

These are measured, not hypothetical; see docs/16 for the tables.

1. **Coarsening sets the ceiling.** FM/Jet/flow can polish a boundary but cannot repair a
   macro-topology destroyed by bad merges.
2. **Hub-only vertices are the hard case.** They need a consistent destination; one anchor per
   hub starves them, random packing destroys cut quality. `twohop-dist` + `hub-chunk` help, but
   a pure star with one giant net and no other structure still stalls.
3. **Louvain helps web/social, hurts homogeneous meshes.** The hard wall is best on
   `uk-2002`/`arabic-2005`/`aff-orkut`, but it is not a universal default; the graph-class gate
   and the `--louvain-penalty` knob exist for this.
4. **`dist_fold ml` is not yet as good as the Rank-0 fold on every graph.** On `uk-2002` the
   gap is closed by `--dist-fold-exact` + sink-first, but on `aff-orkut` the ~11% gap comes from
   the missing serial FM + flow over 320..605K, not from hub sampling.
5. **`ml_diff` is a memory/speed choice, not a quality choice on high-diameter FEM.** It wins
   on crawls (`arabic-2005` `-20.5%`) but loses on `nlpkkt240`.
6. **`web-Google` remains the weak family.** Zoltan and Parkway are still ahead on
   communication volume, and Mt-KaHyPar quality is ahead on cut. The code's cut/volume
   tradeoff is not solved by the current `k`-way polish.
7. **`--det-jet` and `--twin-contract` are workload-sensitive.** They help tight-balance FEM
   and some social graphs, and hurt web DAGs; keep them selectable.
8. **Seed and rank variance is real.** Use medians and worst cases; a single run is not
   evidence. The docs/06 and docs/16 tables show 5–8% variance and occasional 2× outliers.
9. **The Rank-0 fold is the scaling bottleneck.** `gather_graph` on a stalled multi-million
   vertex graph is why `dist_fold` and `ml` exist; the remaining gap is the serial FM/flow
   quality that the distributed path has not fully replaced.
10. **Some flags are not wired into the preset or are stale.** Check the `RunOpts` defaults and
    `apply_preset`, not the appendix tables, before claiming a recipe.

---

## 19. One-paragraph summary to keep in your head

The program reads a matrix as a hypergraph, gives every rank a contiguous block of vertices,
stores small nets whole on their majority owner and shards huge nets, and caches two saturated
counts per incidence so a 2-way move's gain is O(1). It then runs multilevel bisection: merge
tightly connected vertices (heavy-edge score `w/(|e|-1)`, owner-arbitrated, hub-aware, optionally
inside Louvain communities), stop at a tiny core or at a stall, solve the core with a serial
GHG/SSSP + FM + flow portfolio (or, on a stall, with distributed `ml`/`ml_diff`), then project
back and polish with Jet waves, a 64-bucket rebalancer, band-FM, and WHFC corridor flow. For
`k > 2` it recurses with a compounded imbalance budget, splits MPI communicators to run both
halves concurrently, optionally runs V-cycles and a cut-overlay ensemble, and finishes with a
topology-aware part-ID permutation and a 2-bit-bitplane `k`-way connectivity polish. The
algorithm is deterministic for a fixed seed and preset, keeps the best balanced partition it
has seen, and reports enough telemetry to explain every level.

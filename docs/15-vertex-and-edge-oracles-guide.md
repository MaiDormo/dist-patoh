# Oracles in `dist-patoh`: Plain-English Guide, Combinations, & Deep-Dive Study

> **Where Things Live:**
> - **Merged on `main`:** `--jet-oracle` (`vo=2`, the **Boundary-Restricted Jet Refinement Oracle**) is production-ready and verified in [mpi_jet_par.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L25-L80).
> - **Kept on `feat/vertex-oracle`:** The five experimental coarsening oracles (`--vertex-oracle 1, 3, 4, 5, 6`), their orthogonal mechanism switches (`--jet-oracle`, `--vo-net-mode`, `--vo-hold`, `--vo-wt-tie`, `--vo-root-elect`), and raw ablation tables (`docs/15-vertex-scoring-oracle-study.md` on that branch).

This note is the companion to [14-architecture-and-algorithm-guide.md](file:///home/elia/university/dist-patoh/docs/14-architecture-and-algorithm-guide.md). It explains **every vertex, edge, spectral, and coordination oracle** we designed and tested on NVIDIA L40S GPUs—how each one thinks, why certain combinations help or hurt different graph families, and the academic research concepts behind them.

---

## Quick Map: Where Each Oracle Plugs Into the Pipeline

```mermaid
flowchart TD
    H0["Input Hypergraph H0 (total vertices = |V0|)"] --> Prep["One-Shot H0 Preprocessing (feat/vertex-oracle)<br/>1. Scale-normalized anchor priority pi(v)<br/>2. D=4 Bipartite Jacobi algebraic coords"]
    Prep --> Coar["Coarsening Phase: Pair/Group Vertices Into Clusters"]
    Coar --> VO3["vo=3: Vertex Target Priority + Mild Bridge Damping"]
    Coar --> VO4["vo=4: Relational Edge Contraction Oracle"]
    Coar --> VO5["vo=5: Spade-Lite Bridge Pruning + Pass-0 Hold-Back"]
    Coar --> VO6["vo=6: G-kway Weight Tie-Break + MIS-2 Root Absorption"]
    Coar --> EH["Combination: edge_hold (vo=4 Edge + Pass-0 Hold)"]
    H0 --> Base["Base Solve (fold_solve)"]
    Base --> Uncoar["Uncoarsening Phase: Jet Parallel Refinement + Rebalance"]
    Uncoar --> VO2["--jet-oracle (vo=2, on main)<br/>Boundary-only move ordering ord(v) + fragility rebalance"]
```

---

## Section A: What Is an "Oracle" Here (And Why Naive Ones Fail)?

### 1. The GPU Synchronization Problem & Propose-Then-Resolve

**What problem does this solve?**
Sequential partitioners (`PaToH`, single-threaded `KaHyPar`) get high quality because they move **one vertex at a time** and immediately update all neighbor gains before touching the next vertex. If you try that on a GPU with 10,000+ threads or across MPI ranks, threads overwrite each other's cluster weights and cut states unless you wrap every move in global locks—destroying parallelism.

**Plain-English intuition (`Vote Privately, Resolve Deterministically`):**
Instead of taking turns under a lock, parallel partitioners split every phase into two lock-free steps:
1. **Local Proposal (Zero synchronization):** Each thread looks *only* at its own vertex's immediate neighborhood and computes a score or preferred move (`vertex u wants to join v`, or `boundary vertex v wants to flip sides`).
2. **Parallel Agreement (Deterministic resolution):** A fast, ordered pass resolves collisions (`two vertices claiming the same partner`, or `adjacent vertices flipping at the same time so a net stays cut`).

An **oracle** is simply a smarter local heuristic injected into **Step 1 (what score a candidate gets)** or **Step 2 (who wins ties and priority conflicts)**—without adding expensive global locks or multi-hop message passing at every level.

---

### 2. Why Global Node Count $\lvert V_0 \rvert$ Alone Cannot Drive an Oracle

**The core trap:** Suppose you ask an oracle to output a single vertex scalar *"likelihood to move during coarsening"* using only $\lvert V_0 \rvert$ (the starting vertex count).
- **Symmetry blindness:** $\lvert V_0 \rvert$ is identical for every vertex in the graph. It cannot tell a degree-2 corner node of a 3D car mesh apart from a 28,000-pin social-network hub!
- **Wrong side of coarsening:** Even with local graph features, knowing *"how eager vertex `u` is to move"* does not answer *"which neighbor `v` should `u` merge with?"* If `u` merges eagerly with the wrong neighbor across a cut bridge, coarsening permanently locks in a bad cut.
- **Scale normalization IS the right job for $\lvert V_0 \rvert$:** Starting node count $\lvert V_0 \rvert$ and total weight $c(V_0)$ should serve strictly as **conditioning parameters** so thresholds transfer smoothly from small 2k-vertex matrices (`bcsstk13`) up to multi-million-vertex graphs (`com-youtube`, `soc-LiveJournal1`):
  - Cluster weight cap: $c_{\max} = c(V_0) / (160k)$ (adapted from `Mt-KaHyPar` / `G-kway`).
  - Normalized degree rank: $\log_2(1 + \deg(v)) / \log_2(1 + \lvert V_0 \rvert)$ instead of raw $\deg(v)$ (so a degree-20 vertex looks "moderate" on a 1M-node graph but "hub-like" on a 100-node graph).
  - Level-scaled supernode penalty: $(w(v) / c_{\max}) \cdot (\lvert V_i \rvert / \lvert V_0 \rvert)$ during uncoarsening so giant coarse clusters pay a heavier conflict penalty than single fine vertices.

> [!IMPORTANT]
> **Why Uncoarsening Is Easier for a Per-Vertex Oracle Than Coarsening:**
> During **coarsening**, a vertex has dozens or thousands of possible neighbors to merge with—so a per-vertex scalar cannot specify *where* to go.
> During **2-way uncoarsening (`jet_par`)**, every boundary vertex `v` already has **only one candidate move**: flip from its current part to the other side! That makes uncoarsening a pure per-vertex priority ordering problem (`ord(v)`), which is why `--jet-oracle` (`vo=2`) succeeded immediately with zero coarsening risk.

---

### 3. A 9-Vertex Toy Hypergraph With All Four Real-World Motifs

To see how every oracle behaves concretely, trace this tiny 9-vertex hypergraph split across an initial boundary (`Part 0` vs `Part 1`):

```mermaid
flowchart LR
    subgraph "Part 0 (Vertices 0, 1, 2, 3, 8)"
        v0((0)) --- net1["Net 1 (tight): {0,1,2}"]
        v1((1)) --- net1
        v2((2)) --- net1
        v8((8 leaf)) --- net4["Net 4 (star hub): {1,2,3,4,8}"]
        v1 --- net4
        v2 --- net4
        v3((3)) --- net4
        v2 --- net2["Net 2 (tight pair): {2,3}"]
        v3 --- net2
    end
    v3 --- net3["Net 3 (narrow bridge, CUT!): {3,4}"]
    net4 --- v4((4))
    subgraph "Part 1 (Vertices 4, 5, 6, 7)"
        v4 --- net3
        v4 --- net5["Net 5 (bridge pair): {4,5}"]
        v5((5)) --- net5
        v5 --- net6["Net 6 (tight): {5,6,7}"]
        v6((6)) --- net6
        v7((7)) --- net6
    end
```

Look at the four distinct motifs in this toy graph:
1. **Tight community cliques:** `{0, 1, 2}` (Net 1) and `{5, 6, 7}` (Net 6) — size 3 nets whose vertices mostly belong together.
2. **A narrow structural bridge (`Net 3` `{3, 4}` & `3`/`4`):** If `3` and `4` merge prematurely during coarsening, `Part 0` and `Part 1` get glued across the true cut!
3. **A power-law star hub (`Net 4` `{1, 2, 3, 4, 8}`):** Connects a dangling leaf `8`, community nodes `1, 2`, and both bridge endpoints `3, 4`.
4. **A 2-pin boundary cascade (`Net 2` `{2, 3}` + `Net 3` `{3, 4}`):** Suppose `3` is on `Part 0` (`g0 = 2` on `Net 2`, `g0 = 1` on `Net 3`). Once `3` flips to `Part 1`, `Net 3` becomes uncut AND `Net 2` drops from `g0 = 2` down to `g0 = 1`, setting up `2`!

---

## Section B: Shared Signal Engines (How Oracles See Graph Structure)

All experimental oracles reuse two lightweight signal engines—one computed **once at the finest level $H_0$** (on `feat/vertex-oracle`) and one read **directly from the boundary ghost cache** (now on `main`).

### 1. One-Shot $H_0$ Anchor Priority ($\pi_0(v)$) & Zero-MPI Propagation

**Plain-English intuition (Who Looks Like a Safe Neighborhood Center?):**
Imagine ranking vertices from `1` to `256` on the original graph $H_0$ once before coarsening starts:
- A vertex inside mostly small, tight 2-to-4-pin nets gets a **high score** (good community anchor).
- A degree-1 leaf or a giant hub touching 10% of the graph gets a **lower score** (hubs pull unrelated regions together; leaves shouldn't anchor stars).
- As clusters grow heavier across coarsening levels, their priority is damped downward so bloated super-vertices stop swallowing neighbors.

**Exact Formula (on `feat/vertex-oracle`):**
For every local vertex $v$ on $H_0$, we compute two normalized features:
$$\text{tight}(v) = \min\!\left(1, \frac{4}{\deg(v)} \sum_{e \in I(v)} \frac{w(e)}{\lvert e \rvert - 1}\right), \qquad r_{\deg}(v) = \min\!\left(1, \frac{\log_2(1 + \deg(v))}{\log_2(1 + \lvert V_0 \rvert)}\right)$$
and pack them into $\pi_0(v) \in \{1, \dots, 256\}$:
$$\pi_0(v) = \text{clamp}\!\left(\text{round}\!\left(96 + 128\,\text{tight}(v) + 48\min(0.35, r_{\deg}(v)) - 144\max(0, r_{\deg}(v) - 0.35) - 48\min\!\left(1, \frac{w(v)}{c_{\max}}\right)\right)\right)$$

**Zero-MPI Level Propagation:**
We **never** re-run the $H_0$ initializer at coarse levels. Instead, when `remap_graph` contracts clusters $c$, coarse vertex $c$ simply inherits the weight-weighted average of its children's $\pi(v)$ minus a supernode size penalty (`w_pen`). Because every rank holds its parent map already, propagation takes $O(\lvert V_i \rvert)$ local arithmetic and **zero network messages**.

### 2. One-Shot 4D Bipartite Jacobi Coordinates (`v_coord`)

**Plain-English intuition (4-Dimensional Rubber-Band Map):**
Just like [compute_eff_res_multipliers](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L23) in Section D2 of `docs/14`, initialize every vertex at 4 random `±512` coordinates (**Rademacher test vectors**), then run $T = 3$ damped neighbor-averaging sweeps (**Bipartite Jacobi relaxation**): vertices pull toward the centroid of each incident net weighted by $w(e) / \lvert e \rvert$, then recenter and normalize by mean absolute deviation (`MAD = 256`).
- Tight community pins (`{0, 1, 2}` in our toy graph) converge to **nearby 4D points** -> small hyperedge `span(e)`.
- Bridge nets (`{3, 4}` or hub `Net 4`) stretch between clusters -> **large `span(e)`**.
- Each vertex packs its 4 quantized `int16_t` coordinates into **one 64-bit integer (`uint64_t`)** (`8 bytes/vertex`) and propagates them via weight averaging down every coarse level with zero MPI!

### 3. Saturated Boundary Ghost Signals (`g0, g1`) — Zero-Setup!

For uncoarsening, `DistGraph` ([mpi_dist.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L195-L212)) already caches `(g0, g1)` saturated at `0, 1, 2+` for every incident net of every local vertex! In [eval_boundary_jet_oracle](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L25), a single $O(\deg(v))$ scan over active boundary candidates extracts three exact foresight features:
1. **`tight_save` (Immediate Uncut Leverage):** Nets where `s_my == 1` and `s_oth > 0` — moving `v` *immediately* saves this net from being cut, weighted toward tight nets $(64\,w(e)) / \min(64, \lvert e \rvert)$.
2. **`frag_syn` (2-Pin Cascade Synergy):** Nets where `s_my == 2` and `s_oth > 0` — moving `v` drops the remaining pin count on our side from `2 -> 1`, turning the neighbor vertex into an exposed boundary vertex that can cleanly follow on the next wave (`(32 * w) / sz`)!
3. **`cut_pen` (Fresh Cut Penalty):** Nets where `s_oth == 0` — moving `v` *freshly cuts* an uncut internal net (`(48 * w) / sz`).

---

## Section C: Deep Dive Into Every Oracle Tested (`vo=1..6` & Combinations)

### 1. `--jet-oracle` (`vo=2`) — Boundary-Restricted Jet Oracle [**MERGED ON `main`**]

**Research Lineage:** Langedal & Manne (*ALENEX 2025*, GNN vertex priority ordering for parallel conflict resolution) + Krause, Gottesbüren, & Maas (*Jet*, 2025, `ord(v)` lockstep wave conflict resolution).

**Plain-English intuition (Pick the Dominoes First, Not the Tie-Rods):**
Suppose two adjacent boundary vertices `u` and `v` both have raw `gain = +1` and want to flip sides during the same Jet wave.
- Under default Jet (`jet_hash(v, seed)`), a **random coin flip** decides whether `u` suppresses `v` or `v` suppresses `u`.
- With `--jet-oracle 1` ([jet_oracle_prio](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L57-L71)):
  - **Highest priority (`ord_rank`)** goes to vertices that cleanly un-cut small tight nets (`+4 * tight_save`), unlock 2-pin neighbor cascades (`+2 * frag_syn`), don't shatter internal nets (`-3 * cut_pen`), and aren't bloated coarse supernodes (`-w_pen` scaled by $\lvert V_i \rvert / \lvert V_0 \rvert$).
  - When rebalancing partition weights ([parallel_64bucket_rebalance_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L714-L726)), vertices in the same `loss` bucket are sorted by **lowest eviction fragility** (`frag = 3 * cut_pen - 2 * frag_syn - tight_save`) so rebalance evicts cheap peripheral dominoes instead of tearing tight triangles apart!

```text
Default Jet priority:     [ 64-bit random jet_hash(v, seed) ]
--jet-oracle 1 priority:  [ upper 32b: structural ord_rank | lower 32b: random hash ]
```

**Why it works & zero downsides:**
- Touches **zero coarsening code** (`0 ms` setup overhead, `0` extra MPI rounds).
- Evaluated **only on boundary candidates** already identified by GPU `k_jet_eval_gains` or CPU boundary scan.
- Under deterministic prefix Jet (`--det-jet 1`), it was the **only** oracle with **0.0% regression on `web-Google` and `webbase-1M` across every test** (`k=2` 3 seeds, `k=8` 2 seeds, Full Production), while improving `com-youtube` by `-4.7%` to `-5.6%` (`84,720 -> 80,001`) and cutting full-production `com-youtube` runtime by **`-20.4%`** (`73.5s -> 58.5s`).

---

### 2. `vo=3` & `vo=1` — $H_0$ Vertex Target Priority (`feat/vertex-oracle`)

**How it works:**
- **`vo=3` (Coarsening only):** Uses $H_0$ `v_prio[target]` to slightly bias heavy-edge score (`* (4096 + ap - 128) / 4096`), overrides 1-to-1 target tie-breaking (`h = (inv_ap << 55) | hash`), and selectively damps stretched nets (`span > 1536`) / boosts tight nets (`span < 384`) inside `oracle_net_add`.
- **`vo=1` (Full Vertex Oracle):** Combines `vo=3` in coarsening + `vo=2` in Jet uncoarsening.

**Why `vo=3` / `vo=1` failed on web graphs (`web-Google` `+14%`, `webbase-1M` `+18%`):**
Here we discovered a textbook distributed systems failure mode (**1-to-1 Star-Collision Starvation**):
- In `owner_pair_round` with `--star-absorb 0`, each target rank accepts at most **one** incoming proposal per round.
- Because `vo=3` puts `inv_ap` (deterministic target priority) in the top bits of `my_hash`, **every vertex inside our toy `Net 4` `{1, 2, 3, 4, 8}` breaks ties toward the exact same highest-priority pin**!
- Target `d` accepts `1` friend and drops all `m - 1` others -> `90%` of proposals collide and get thrown away on skewed web hyperlink nets! On uniform-degree FEM meshes (`consph`, `-12.7%`), neighbor scores rarely tie in stars, so `vo=1` looked great there while breaking on directed web graphs.

---

### 3. `vo=4` — Relational Edge Contraction Oracle (`feat/vertex-oracle`)

**Research Lineage:** Schrape, Maas, Langedal, & Seemaier (*SEA 2026*, GNN edge-scoring inside `Mt-KaHyPar` coarsening) and Tobias Fuchs (ML hyperedge rating & pruning).

**Plain-English intuition (Score the Hyperedge, Keep Vertex Tie-Breaking Symmetric):**
To cure `vo=3`'s star-collision pathology, `vo=4` removes vertex priority from target tie-breaking completely (`mix_net(target, seed)` stays 100% random/symmetric!) and moves all $H_0$ guidance into **`oracle_net_add` (one score multiplier per hyperedge $e$)**:
- Measures a hyperedge's **4D coordinate stretch** (`span`) AND its **pin-anchor homogeneity** across all pins $u \in e$: $\text{ap\_gap} = \max \pi(u) - \min \pi(u)$, $\min \pi(u)$, and $\text{mean }\pi(u)$.
- **Boosts (`+18.75%`)** hyperedges whose pins are *all* close in 4D space (`span < 640`) AND have uniformly strong anchor scores (`ap_gap <= 64`, `min_ap >= 100`, `mean_ap >= 135`) — e.g. `Net 1 {0, 1, 2}` in our toy graph!
- **Damps** stretched or mixed hub-bridging hyperedges (`span > 1280` or `ap_gap > 96 && span > 640`) — e.g. `Net 4` and `Net 3`.
- Because `oracle_net_add` runs once per level *before* GPU upload (`net_add_arr`), both CPU and GPU stay 100% bit-exact with zero kernel changes!

**Empirical Reality Check:**
- On pure GPU Jet FEM (`consph`: `[5106, 5250, 4998]`), `vo=4` delivered a rock-solid **`-18.5%` 3-seed improvement** (`6,278 -> 5,118`).
- However, **multi-seed + Full Production testing falsified `vo=4` as a general default**: `webbase-1M` turned out to be single-seed noise (`seed=1`: `394`, `seeds=2,3`: `504, 519` = `+9.6%` worse), and once Band-FM + WHFC flow ran (`Full Prod`), `base_j0` matched `consph` (`4,704`) while `vo4_j0` regressed 4 of 5 graphs (`GM_cut = 1.031`).

---

### 4. `vo=5` — Spade-Lite Spectral Sensitivity Pruning Oracle (`feat/vertex-oracle`)

**Research Lineage:** *Spade* spectral manifold pruning (mapping a hypergraph via embedding + $k$-NN manifold graph to identify and withhold vertices/edges most sensitive to noisy bridges) without the $O(\lvert N \rvert \log \lvert N \rvert)$ eigensolver overhead.

**Plain-English intuition (Build Neighborhoods First, Let Bridges Join Last):**
In power-law graphs (`com-youtube`), bridge pins and mega-hubs pull distant communities together in coarsening `pass == 0`. `vo=5` pairs **two mechanisms** inside `cluster_rounds`:
1. **Strong Manifold-Bridge Pruning (`vo_net_mode = 3`):** Hyperedges with `span > 1536` are cut to `base / 4`, and `span > 1024` are scaled down by `1024 / span`, while tight community edges stay completely untouched.
2. **Pass-0 Sensitive Vertex Hold-Back (`vo_hold = 1`):** During `pass == 0` of `cluster_rounds` (when `n > 4 * core`), any vertex with low anchor robustness (`v_prio[my] < 120` — i.e., giant hubs or vertices drowning in huge loose nets like `3` and `8` in `Net 4`) **waits silently** in pass 0. Tight core communities (`{0, 1, 2}` and `{5, 6, 7}`) contract with each other first, then in `pass = 1..5` the held-back vertices attach to an already-formed local cluster!

**Why Both Pieces Together Were Crucial (Proven by Exp 1, `Job 1542400`):**
- `hold_only` (`vo_hold=1, vo_net_mode=0`) got **`88,834`** on `com-youtube` (worse than baseline `87,035`).
- `prune_only` (`vo_hold=0, vo_net_mode=3`) got **`105,264`** on `com-youtube` (much worse!).
- **`vo5_j0` (BOTH together)** plummeted to **`63,427` (`-27.1%`)** on `seed=1` (`det-jet=1`) and **`53,483` (`-50.0%`)** under `det-jet=0`! And even **after** 2 V-cycles + Band-FM + WHFC flow (`Full Prod`), `vo5_j0` held onto **`61,799` vs. `84,720` (`-27.1%`)**, achieving the best overall 3-seed `k=2` (`GM_cut = 0.965`), `k=8` (`0.981`), and Full Production (`0.947`) cut geometric means!
- **Why not ship globally yet?** High variance on `com-youtube` (`[63427, 95026, 81218]` across seeds `1, 2, 3`), consistent regressions on directed hyperlink trees (`web-Google` `+3.4%..+7.3%`), and `+8%..+27%` slower runtime.

---

### 5. `vo=6` — G-kway Tie-Break + MIS-2 Stationary Root Star-Absorption (`feat/vertex-oracle`)

**Research Lineage:** *G-kway* (degree/weight-biased union-find tie-breaking to prevent mega-cluster chaining) + *Luby / MIS-2* (local root election where stationary hubs absorb stars in one round without extra global synchronization) + HyperG balanced group coarsening.

**Plain-English intuition (Turn Collisions Into 1-Round Stars):**
Recall why `vo=3` stalled: 10 leaves proposing to anchor `d` caused 9 rejections! `vo=6` fixes that in `owner_pair_round` with **zero extra MPI messages**:
1. **G-kway Lower-Weight Tie-Breaking (`vo_wt_tie = 1`):** When two targets have equal edge score, break ties toward **lighter** clusters (`weight[target]` in top 8 bits of `h`, randomized `mix_net` within weight tier) so heavy clusters don't snowball into one super-vertex.
2. **MIS-2 Stationary Root Election (`vo_root_elect = 1`):** When Rank `owner(d)` receives incoming proposals for target `d`, if `d` receives **$\ge 2$ proposals** AND has higher anchor priority than its top proposer (`v_prio[d] >= v_prio[v[0].src]`), `owner(d)` **locally cancels `d`'s own outgoing proposal (`my_target[d] = -1`)**, turning `d` into a stationary star center that absorbs all incoming neighbors up to $c_{\max}$ in that single round!
3. **Mild Bridge Damping (`vo_net_mode = 1`):** Keeps bridge stretches damped so stars don't absorb across weak cuts.

**Empirical Strengths & Failure Mode:**
- **Fastest coarsening oracle across the board:** Cut runtime by `-32%` to `-51%` in pure-Jet `seed=1`, **`GM_t = 0.928` (`-7.2%` faster) at `k=8`**, and **`GM_t = 0.875` (`-12.5%` faster) with `GM_cut = 0.981`** in Full Production (`coAuthorsDBLP` best of all modes at `34,911`, `torso1` `1,828`).
- **Crucial interaction discovered (`Job 1542400`):** Without `vo_net_mode=1`, `mis2_sa1_j0` regressed `torso1` by `+28%` (`2,628` vs `2,032`).
- **Why not default-safe yet?** Without Band-FM / V-cycles to clean up, un-gated star absorption on power-law hubs collapsed `com-youtube` in fast mode (`+17.8%` worse across all 3 seeds).

---

## Section D: Combinations Tested & Interaction Map

Using the orthogonal switches on `feat/vertex-oracle`, we tested **five explicit combinations** alongside the six numbered modes:

| Combination | Exact Ingredients | Synergy / Verdict Across Experiments |
| :--- | :--- | :--- |
| **`vo=1`** | `vo=3` ($H_0$ vertex tie-break) + `--jet-oracle` | **Good on meshes, harmful on web graphs:** `Jet` rescues some bad coarsening, but deterministic vertex tie-breaking causes web star collisions. |
| **`vo=4/5/6` (`+Jet`) vs. `j0` (`-Jet`)** | Coarsening oracle + `--jet-oracle 1` vs `0` | **Mostly additive, sometimes redundant:** On `consph` (`5,106`) and `coAuthorsDBLP` (`35,166`), `vo4_j0` and `vo6_j0` already achieve the win without Jet. On `com-youtube`, Jet masked `vo4_j0`'s `+3.1k` coarsening regression (`90,140 -> 82,507`). |
| **`vo=5` (`hold + prune`)** | `vo_hold=1` + `vo_net_mode=3` | **Strong positive synergy (nonlinear):** Neither `hold_only` (`88,834`) nor `prune_only` (`105,264`) beats baseline on `com-youtube`, yet together they drop cut `-27.1%` (`63,427`) and survive Full Production (`61,799`). |
| **`edge_hold`** | `vo=4` Edge Oracle + `vo_hold=1` + `--jet-oracle 1` | **Strongest on `torso1` (`1,680`, `-12.1%` Full Prod; `1,998` 3-seed) & 3-seed `com-youtube` (`74,751`, `-13.0%` every seed!):** Eliminates `vo=5`'s worst-seed spike (`85.5k` worst vs `95.0k`), at `+7%..+49%` slower time and `+9.9%..+12.4%` regression on `web-Google`. |
| **`mis2_sa1 + net_mode=1` (`vo=6`)** | `--star-absorb 1` + `vo_root_elect=1` + `vo_wt_tie=1` + `vo_net_mode=1` | **Necessary stabilization:** `mis2_sa1_j0` without `net_mode=1` broke `torso1` (`2,628`), and `wttie_only` broke `com-youtube` (`103,412`). Together with Full Production (`Band-FM + vcycles=2`), `vo6_j0` is both faster (`0.875x`) and better (`0.981` cut GM). |

---

## Section E: Complete Scientific Verdict (`edu02` L40S Benchmarks)

> [!TIP]
> **Why Multi-Seed & Full-Production Testing Saved Us From a Bad Merge:**
> Single-seed `seed=1` pure-Jet runs made `vo=4` look like a winner on `webbase-1M` (`394` vs `409`, `-3.7%`). Running 3 seeds exposed `webbase-1M` as noise (`seeds 2,3 = 504, 519`, mean `+9.6%` worse!), and running Full Production (`Band-FM + WHFC + 2 V-cycles`) revealed `vo4_j0` actually *loses* overall (`GM_cut = 1.031`) once real polishers run!

1. **Ready & Shipped on `main`: `--jet-oracle` (`vo=2`)**
   - Strictly safe across all regimes: `GM_cut = 0.995` (3-seed `k=2`), `0.992` + `0.943x` time (`k=8`), and **`0.981` (`-1.9%`) on Full Production** (`com-youtube`: `84,720 -> 80,001` cuts and **`73.5s -> 58.5s` = `-20.4%` faster**), with **zero** regression on `web-Google` or `webbase-1M`.
2. **Promising Experimental Coarsening Oracles (Stay on `feat/vertex-oracle` Until Hardened):**
   - **`vo5_j0` & `edge_hold`:** Deliver `-27.1%` (`com-youtube`) and `-12.1%` (`torso1`) even after Full Production polishers, **but** need an automatic $H_0$ topology gate so they skip directed web hyperlink trees (`web-Google`), where uninhibited pass-0 contraction is strictly better.
   - **`vo6_j0`:** Delivers `0.981` cut GM and **`0.875x` faster runtime** in Full Production (`k=2`) + **`0.928x` time** at `k=8`, **but** needs an `ap >= 120` guard inside `vo_root_elect` so giant hubs cannot elect themselves star-centers and collapse fast-mode `com-youtube`.
3. **CPU/GPU Bit-Exact Parity:** Every oracle mode (`vo=1..6` and `--jet-oracle`) maintains 100% bit-identical partition hashes between `--cuda 0` and `--cuda 1`.

---

## Section F: Reference Guide — Research Papers & Core Concepts

Use this reading index to go deeper into every mathematical and parallel systems idea behind these oracles:

### 1. Vertex, Edge, & Learned Ordering Oracles
- **Schrape, Maas, Langedal, & Seemaier (SEA 2026) — Learned Edge Scoring in Multilevel Partitioning:** Uses a pre-trained model to score edges inside `Mt-KaHyPar` coarsening, keeping classical constraint resolution intact. *Concept tested here in:* `vo=4` (`oracle_net_add`).
- **Langedal & Manne (ALENEX 2025) — Vertex Ordering for Parallel Conflict Resolution:** Demonstrates using learned/structural vertex priority ranks to govern lock-free parallel ordering instead of blocking locks. *Concept tested here in:* `--jet-oracle` / `vo=2` ([jet_oracle_prio](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L57)).
- **Tobias Fuchs — Hypergraph Pruning & Coarsening Rating Importance:** Analyzes classical heavy-edge ratings and ML hyperedge filtering. *Related to:* pin-homogeneity features in `vo=4`.
- **Spade Spectral Manifold Pruning (GNN/Spectral Robustness):** Constructs an approximate $k$-NN manifold graph + generalized eigenvalues of $L_Y^+ L_X$ to detect and prune vertices/edges most vulnerable to noisy bridges. *Adapted cleanly without $O(n \log n)$ eigensolver overhead in:* `vo=5` (`Spade-Lite`: `vo_net_mode=3` + pass-0 `vo_hold=1`).

### 2. Algebraic Distance, Effective Resistance, & One-Shot $H_0$ Embeddings
- **Chevalier & Safro / Ron, Safro, & Brandt — Algebraic Distance on Graphs & Hypergraphs:** Measures coupling strength between pins by running a handful of stationary iterative Jacobi/Gauss-Seidel relaxation sweeps over $R$ random test vectors and taking the span ($\max_{i,j \in e} \text{algdist}_{ij}$). *Implemented in:* `init_vertex_oracle_h0` (`D=4` Rademacher test vectors, $T=3$ Bipartite Jacobi sweeps) and [compute_eff_res_multipliers](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L23) (`HyperEF / SHyPar` effective-resistance analogy).
- **Karypis / Schlag et al. (KaHyPar — arXiv:1511.03137):** Uses one-shot community detection (Louvain on bipartite graph) and LSH sparsification on the input hypergraph to prevent premature cross-community merges, plus $c_{\max} = c(V_0)/(160k)$ weight bounds.

### 3. Lock-Free GPU & Parallel Coarsening / Refinement Coordination
- **Krause, Gottesbüren, & Maas (arXiv:2504.12013, 2025) — Jet & Deterministic Parallel Multilevel Partitioning:** Introduces boundary-restricted lockstep move evaluation, $\text{ord}(v)$-ordered conflict suppression, and deterministic sorted gain verification (`--det-jet 1`), which `--jet-oracle` directly enhances in [mpi_jet_par.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp).
- **G-kway & Deterministic Parallel MIS-2 / Luby-Jones Aggregation:**
  - *G-kway:* Breaks parallel union-find contraction ties toward lower-degree/weight neighbors to avoid mega-cluster chaining (`vo_wt_tie = 1`).
  - *MIS-2 / $k$-MIS / BiPart:* Elects stationary cluster roots locally from vertex rankings $\pi(v)$ so followers absorb cleanly in one round (`vo_root_elect = 1`).
- **gHyPart & HyperG (ASP-DAC 2025):** Frames balanced group coarsening and shared-memory neighborhood deduplication on GPUs to bypass `Mt-KaHyPar`'s fine-grained label-propagation synchronization bottlenecks.

### 4. Internal Project Architecture & Experiment Reports
- [14-architecture-and-algorithm-guide.md](file:///home/elia/university/dist-patoh/docs/14-architecture-and-algorithm-guide.md) — Plain-English A-to-Z system guide covering CSR, `(g0, g1)` ghost caches, `TopoComms`, 4-tier CUDA kernels (`k_cluster_propose_global`), Jet refinement, WHFC max-flow, and 2-bit bitplanes.
- [02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md) — Comparison of PaToH, KaHyPar, Zoltan PHG, and Parkway.
- [10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md) — Effective resistance (`--eff-res`), `jet_par`, and WHFC flow corridor design.
- [11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md) — `--net-dedup`, `--det-jet`, `--eject-chain`, `--twin-contract`, Weighted MinHash, and `(b1, b2)` bitplanes.
- [13-cluster-r3-cuda-report.md](file:///home/elia/university/dist-patoh/docs/13-cluster-r3-cuda-report.md) — Round 3 CUDA 3-tier warp/CTA kernels, `band_fm_polish`, and L40S benchmarks.

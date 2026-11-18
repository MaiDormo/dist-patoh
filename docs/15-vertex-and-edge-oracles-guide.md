# Hypergraph Partitioning Oracles: Theory, Combinations, & Implementation Map

This guide is organized into **two strictly separated parts** so you can master the algorithmic concepts using standard literature terminology before mapping them onto source code:
- **Part I — Theory, Canonical Naming & Scientific Findings:** Explains every oracle, signal, failure mode, and combination using plain English and standard academic terms—with zero C++ symbol names or CLI flags mixed in.
- **Part II — Implementation Reference & Branch Map:** Maps every canonical concept cleanly to the exact branches (`main` vs. `feat/vertex-oracle`), CLI options, functions, and benchmark runs in `dist-patoh`.

---

# Part I: Theory, Canonical Concepts & Combinations

## 1. Big Picture: Why Parallel Partitioners Need Oracles

**The Parallel Bottleneck (Fine-Grained Locking vs. Blind Concurrency):**
Classic sequential partitioners (**PaToH**, single-threaded **KaHyPar**, **Fiduccia–Mattheyses (FM)**) achieve high quality by moving **one vertex at a time**: every time vertex $v$ changes cluster or partition, its neighbors' gains are updated immediately before anyone moves next.

On GPUs with thousands of threads or across distributed MPI processes, taking global turns under locks destroys scalability. Modern parallel partitioners therefore adopt a two-step **Propose-Then-Resolve** pattern:
1. **Local Proposal (Synchronization-Free):** Every worker independently scores candidate moves for its own vertices using only local or cached neighborhood state.
2. **Parallel Resolution (Lock-Free Agreement):** Deterministic tie-breaking, conflict ordering, or capacity-checked handshakes reconcile conflicting proposals in parallel.

An **oracle** improves either the local scoring rule (**Step 1**) or the conflict-resolution priority order (**Step 2**) using global or structural cues—without reintroducing global locks or expensive multi-hop graph traversals at every level.

```mermaid
flowchart TD
    H0["Input Hypergraph H0"] --> Sig["Stage 1: Structural Signal Extraction<br/>Scale-normalized anchor rank & Algebraic Distance"]
    Sig --> Coar["Stage 2: Parallel Coarsening Oracles<br/>Match rating, Net attenuation, Root election, Hold-back"]
    Coar --> Base["Stage 3: Coarsest Initial Partition"]
    Base --> Uncoar["Stage 4: Parallel Uncoarsening Oracles<br/>Boundary conflict ordering & Rebalance eviction priority"]
```

---

## 2. Why Starting Vertex Count $\lvert V_0 \rvert$ Alone Cannot Predict Moves

A tempting shortcut is a lightweight oracle predicting *"how likely vertex $v$ is to move"* from global statistics such as the starting vertex count $\lvert V_0 \rvert$. Two structural facts explain why this fails on its own and what role $\lvert V_0 \rvert$ should actually play:

1. **Global Scalars Cannot Break Local Symmetry:** $\lvert V_0 \rvert$ gives every vertex the exact same number. It cannot distinguish a degree-2 corner node of a 3D finite-element mesh from a 28,000-pin social-network hub.
2. **Coarsening Is Relational, Not Unary:** During coarsening, knowing *whether* vertex $v$ should leave its cluster does not say *which neighbor $u$* it should join. Uncoordinated unary moves either chain into giant mega-clusters or miss the hyperedges that actually shrink cutsize.
3. **The Valid Role of $\lvert V_0 \rvert$ — Scale Conditioning:** Rather than scoring moves directly, $\lvert V_0 \rvert$ and total vertex weight $c(V_0)$ act as **scale-invariance parameters** so local heuristics generalize cleanly from $10^3$-node matrices to $10^7$-node hypergraphs:
   - **Cluster Weight Limit:** $c_{\max} = c(V_0) / (160k)$ keeps coarse clusters balanced relative to total graph weight and target partition count $k$ (matching **Mt-KaHyPar**).
   - **Logarithmic Degree Normalization:** $\log_2(1 + \deg(v)) / \log_2(1 + \lvert V_0 \rvert)$ places vertex degree on a scale-free `[0, 1]` spectrum regardless of graph size.
   - **Level-Ratio Supernode Penalty:** Scaling cluster weight by $\lvert V_i \rvert / \lvert V_0 \rvert$ makes conflict penalties consistent across fine and coarse hierarchy levels $H_i$.

> [!NOTE]
> **Coarsening vs. Uncoarsening Asymmetry:**
> In **coarsening**, each vertex faces many potential merge targets $u \in N(v)$, making relational (hyperedge-level or pair-level) scoring essential. In **2-way uncoarsening refinement**, each boundary vertex $v$ has only **one** candidate destination (the opposite side of the cut), turning the problem into a pure per-vertex priority ordering (`which boundary node goes first?`).

---

## 3. A Concrete 9-Vertex Toy Motif Guide

Keep this small hypergraph in mind when reading every oracle below. It contains the **four structural patterns** that decide real-world benchmarks:

```mermaid
flowchart LR
    subgraph "Part 0 (Left Region)"
        v0((0)) --- e1["Hyperedge 1 (Tight Clique): {0,1,2}"]
        v1((1)) --- e1
        v2((2)) --- e1
        v8((8: Dangling Leaf)) --- e4["Hyperedge 4 (Skewed Hub Star): {1,2,3,4,8}"]
        v1 --- e4
        v2 --- e4
        v3((3)) --- e4
        v2 --- e2["Hyperedge 2 (Tight Pair): {2,3}"]
        v3 --- e2
    end
    v3 --- e3["Hyperedge 3 (Narrow Cut Bridge): {3,4}"]
    e4 --- v4((4))
    subgraph "Part 1 (Right Region)"
        v4 --- e3
        v4 --- e5["Hyperedge 5 (Tight Pair): {4,5}"]
        v5((5)) --- e5
        v5 --- e6["Hyperedge 6 (Tight Clique): {5,6,7}"]
        v6((6)) --- e6
        v7((7)) --- e6
    end
```

- **Motif 1 — Tight Interior Communities (`Hyperedges 1 & 6`):** Vertices `{0,1,2}` and `{5,6,7}` belong inside the same region; contracting them is safe.
- **Motif 2 — Narrow Structural Bridge (`Hyperedge 3`):** Connecting `{3,4}` across the optimal cut; contracting across it early fuses the two halves prematurely.
- **Motif 3 — Power-Law Star Hub (`Hyperedge 4`):** Ties a dangling leaf (`8`), interior nodes (`1,2`), and both bridge endpoints (`3,4`) together into one large net.
- **Motif 4 — Two-Pin Refinement Cascade (`Hyperedge 2 + Hyperedge 3`):** Moving `3` from Left to Right eliminates the cut on `Hyperedge 3` AND leaves `2` as the sole remaining Left pin inside `Hyperedge 2`, unlocking `2` for a profitable move in the next parallel round!

---

## 4. Signal Primitives (How Oracles Measure Structure Without Locks)

### 4.1 One-Shot Algebraic Distance (Bipartite Jacobi Relaxation)
- **Concept:** Compute a smooth low-dimensional geometric embedding **once** on the finest hypergraph $H_0$, then propagate coordinates downward by weight averaging rather than re-running an embedding or neural network at every coarsening level.
- **Mechanism:** Initialize every vertex with $D = 4$ independent **Rademacher random vectors** ($\pm c$). Perform $T = 3$ sweeps of **damped Bipartite Jacobi relaxation**:
  1. Each hyperedge $e$ averages the coordinates of its incident pins.
  2. Each vertex pulls 75% of the way toward the hyperedge-size-weighted average of its neighboring pins, then all coordinates are recentered and normalized by Mean Absolute Deviation (MAD) so distances stay scale-invariant.
- **Geometric Meaning:** Pins trapped inside dense triangles (`Hyperedges 1, 6`) end up close in $\mathbb{R}^4$ (**small coordinate span**). Pins connected only across long narrow bridges or giant hubs (`Hyperedge 3` or `4`) stay far apart (**large coordinate span**).
- **Zero-Communication Multilevel Propagation:** When clusters contract from level $H_i$ to $H_{i+1}$, each supernode takes the weight-weighted average of its constituent vertices' quantized coordinates locally.

### 4.2 Scale-Normalized Anchor Priority ($\pi(v)$)
- **Concept:** Measure whether a vertex sits inside tight local cliques (`good stationary anchor`) versus giant loose hubs or dangling leaves (`bad stationary anchor`).
- **Inputs:** Average harmonic hyperedge tightness $\frac{1}{\deg(v)} \sum_{e \in I(v)} \frac{w(e)}{\lvert e \rvert - 1}$, logarithmic degree ratio $\log_2(1 + \deg(v)) / \log_2(1 + \lvert V_0 \rvert)$ with a penalty above threshold $0.35$, and normalized cluster weight $w(v) / c_{\max}$.
- **Multilevel Decay:** As a cluster absorbs neighbors and grows heavier than average, its anchor priority decays so mega-clusters stop acting as greedy attractors.

### 4.3 Partition Boundary Cardinality Signals ($0, 1, 2+$ Saturated Counts)
- **Concept:** During 2-way refinement, a net's cut impact under single-vertex flips depends *only* on whether each side holds **`0` pins**, **`1` pin**, or **`2+` pins** (never the exact count above 2).
- **Extracted Boundary Features (for a vertex $v$ on side `my` facing side `other`):**
  - **Immediate Uncut Leverage ($S_{\text{uncut}}$):** Weighted sum over tight nets where `my = 1` and `other >= 1` (flipping $v$ immediately removes this net from the cut).
  - **Two-Pin Cascade Synergy ($S_{\text{syn}}$):** Weighted sum over tight nets where `my = 2` and `other >= 1` (flipping $v$ reduces `my` from `2` to `1`, exposing a domino partner for the next wave).
  - **Fresh Cut Risk ($R_{\text{cut}}$):** Weighted sum over tight nets where `other = 0` (flipping $v$ creates a new cut net).

---

## 5. Catalogue of Every Tested Oracle

### Oracle A: Boundary-Restricted Refinement Priority & Rebalance Fragility [**Verified Winner**]
- **Target Phase:** Uncoarsening refinement and partition weight rebalancing.
- **Literature Lineage:** *Vertex Ordering for Parallel Conflict Resolution* (Langedal & Manne, ALENEX 2025) combined with *Jet Priority Ordering* `ord(v)` (Krause, Gottesbüren, & Maas, 2025).
- **Core Idea:**
  1. **Wave Conflict Resolution:** When two neighboring boundary vertices both appear profitable in the same parallel wave, instead of resolving ties by random vertex hash, pack a 32-bit structural rank into the upper bits of the priority key:
     $$\text{score}_{\text{ord}}(v) = 4\,S_{\text{uncut}}(v) + 2\,S_{\text{syn}}(v) - 3\,R_{\text{cut}}(v) - w_{\text{pen}}(v)$$
     Highest priority goes to vertices that cleanly un-cut small nets and unlock 2-pin cascades without tearing internal nets or moving bloated supernodes.
  2. **Eviction Rebalancing:** When rebalancing weight from an overloaded partition, vertices inside the same move-loss bucket are ordered by ascending **fragility** ($3\,R_{\text{cut}} - 2\,S_{\text{syn}} - S_{\text{uncut}}$), evicting low-damage dominoes first.
- **Why It Works Without Risk:** Evaluates strictly on boundary vertices using cached `(0, 1, 2+)` pin states—adding **zero** coarsening changes and **zero** extra network rounds.

---

### Oracle B: Deterministic Vertex-Target Priority Coarsening [**Falsified on Skewed Web Graphs**]
- **Target Phase:** Pairwise coarsening matching (step 1 proposal tie-breaking + mild coordinate-span damping).
- **Core Idea:** Bias vertex proposal acceptance slightly by the target vertex's anchor priority $\pi(u)$, and replace random target tie-breaking with deterministic priority ordering (highest $\pi(u)$ always wins ties).
- **The Discovered Failure Mode — 1-to-1 Star-Collision Starvation:**
  In 1-to-1 pairwise matching, each target vertex $u$ can accept **at most one** incoming proposal per round. Whenever many leaf vertices share a skewed directed net (`Motif 3: Hyperedge 4`), deterministic priority tie-breaking forces *every leaf* to propose to the exact same highest-$\pi$ node! That target keeps 1 partner and rejects the rest, starving coarsening progress across directed web graphs (`web-Google`, `webbase-1M`).
- **Lesson:** **Never use a unary per-vertex priority as a deterministic target tie-breaker inside 1-to-1 matching.**

---

### Oracle C: Relational Hyperedge Contraction Scoring [**Domain-Specific (FEM Only)**]
- **Target Phase:** Hyperedge contraction score computation before coarsening rounds.
- **Literature Lineage:** *Learned Edge Scoring for Multilevel Partitioning* (Schrape, Maas, Langedal, & Seemaier, SEA 2026) and *Hyperedge Rating & Pruning Analysis* (Fuchs).
- **Core Idea:** Keep vertex target tie-breaking **100% symmetric and randomized** (curing Star-Collision Starvation!) while shifting all $H_0$ structural intelligence onto **each hyperedge $e$**:
  - Combine the hyperedge's 4D **algebraic coordinate span** with its **pin-anchor homogeneity** ($\text{ap\_gap}(e) = \max_{u \in e} \pi(u) - \min_{u \in e} \pi(u)$, minimum pin priority, and mean pin priority).
  - **Boost** compact, homogeneous hyperedges (e.g., `Hyperedges 1 & 6`) by `+18.75%`.
  - **Attenuate** stretched or hub-mixed hyperedges (e.g., `Hyperedges 3 & 4`).
- **Scientific Verdict:** On unpolished pure-Jet runs of uniform 3D finite-element meshes (`consph`), it improved cut quality by **`-18.5%`** across 3 seeds. However, multi-seed testing revealed single-seed web gains were noise (`+9.6%` worse over 3 seeds on `webbase-1M`), and in the full production pipeline with Boundary Band-FM + WHFC flow, Band-FM caught up on meshes while edge reweighting ended **`+3.1%` worse overall**.

---

### Oracle D: Spade-Lite Spectral Sensitivity Pruning [**High-Gain Social Oracle, Topology-Sensitive**]
- **Target Phase:** Hyperedge scoring **and** pass-0 vertex proposal scheduling during coarsening.
- **Literature Lineage:** *Spade Spectral Manifold Pruning* (approximating vertex/edge sensitivity to misleading cross-cluster bridges without paying $O(n \log n)$ $k$-NN + generalized eigensolver cost).
- **Core Idea (Two Coupled Mechanisms):**
  1. **Manifold-Bridge Attenuation:** Strongly down-weight highly stretched bridge hyperedges (large 4D algebraic span gets attenuated down to $0.25\times$ or $1/\text{span}$), leaving compact community hyperedges completely unperturbed.
  2. **Pass-0 Sensitive Vertex Hold-Back:** During the first clustering pass of each coarse level (while $\lvert V_i \rvert$ remains above the coarsest threshold), vertices with low anchor robustness ($\pi(v) < 120$ — hubs and bridge-heavy pins) **hold back and do not propose merges**. Dense community cores contract cleanly first; held-back vertices attach to an already-formed local cluster in subsequent passes.
- **The Critical Two-Factor Discovery:** Controlled isolation proved that **neither mechanism works alone on power-law social networks (`com-youtube`)**: hold-back alone slightly worsened cuts, and bridge pruning alone worsened cuts significantly—only **together** do they drop `com-youtube` by **`-27.1%`** (which survives full V-cycles + Band-FM + WHFC flow!).
- **Limitation:** High variance across random seeds on social networks (`[63k, 95k, 81k]`) and consistent regressions (`+3.4%..+7.3%`) on directed web hyperlink trees (`web-Google`), where uninhibited pass-0 contraction is superior.

---

### Oracle E: Lower-Weight Union-Find Tie-Breaking + Local MIS-2 Root Star-Absorption [**Fastest Coordination Oracle**]
- **Target Phase:** Cross-rank proposal arbitration and multi-node star contraction during coarsening.
- **Literature Lineage:** *G-kway Union-Find Degree/Weight Tie-Breaking* (preventing heavy-cluster snowballing) + *Luby / MIS-2 Stationary Root Election* + *HyperG Balanced Group Coarsening*.
- **Core Idea (Three Coupled Mechanisms):**
  1. **Lower-Weight Tie-Breaking:** Among equal heavy-edge scores, prefer merging into **lighter** clusters (quantized target cluster weight in the top priority bits, with randomized hashing inside each weight tier) to avoid mega-cluster chaining.
  2. **Zero-Extra-MPI MIS-2 Root Election:** When a target vertex $d$ receives $\ge 2$ incoming merge proposals and outranks its strongest proposer ($\pi(d) \ge \pi(s_0)$), $d$'s owning process **cancels $d$'s own outgoing proposal locally**, turning $d$ into a stationary star center that absorbs all incoming followers up to $c_{\max}$ in a **single round** (eliminating 1-to-1 star-collision rejections!).
  3. **Selective Bridge Attenuation:** Keeps stretched bridge nets damped so stars do not absorb across weak community boundaries.
- **Scientific Verdict:** Delivered the fastest runtimes in `k=8` (`-7.2%` GM) and Full Production (`-12.5%` GM with `-1.9%` cut improvement, winning collaboration network `coAuthorsDBLP` at `-4.0%`). However, without Band-FM / V-cycles to repair coarse mistakes, un-gated star absorption on giant hubs degraded fast-mode `com-youtube` across all 3 seeds (`+17.8%`).

---

## 6. Tested Combinations & Interaction Laws

| Combination Tested | Component Oracles | Measured Interaction & Scientific Outcome |
| :--- | :--- | :--- |
| **Full Vertex Oracle** | Boundary Jet Ordering + Deterministic Vertex-Target Coarsening | **Antagonistic on web graphs:** Jet helps refinement, but deterministic 1-to-1 vertex tie-breaking causes web star collisions. |
| **Relational Edge + Hold-Back + Jet** | Relational Edge Scoring + Pass-0 Hold-Back + Boundary Jet Ordering | **Strong synergy on meshes & social:** Best-ever cut on `torso1` (`1,680`, `-12.1%` in Full Prod) and **lowest variance** `-13.0%` improvement across all 3 seeds on `com-youtube`; regresses `web-Google` (`+9.9%..+12.4%`). |
| **Spade-Lite Two-Factor** | Manifold-Bridge Attenuation + Pass-0 Hold-Back | **Strict nonlinear interaction:** Neither piece wins `com-youtube` solo; together they yield `-27.1%` cuts even after Full Production polishers. |
| **Star-Absorb + MIS-2 Root + Bridge Damp** | Capacity Star-Absorption + Local Root Election + Weight Tie-Break + Bridge Attenuation | **Stabilization dependency:** Without bridge attenuation, local root absorption breaks `torso1` (`+28%`); without root election, lower-weight tie-breaking alone hurts `com-youtube`. |
| **Coarsening Oracles with/without Boundary Jet** | Coarsening `{Edge, Spade-Lite, MIS-2}` crossed with `Jet Ordering` | **Separable:** Mesh (`consph`) and collaboration (`coAuthorsDBLP`) gains come strictly from coarsening; Boundary Jet Ordering adds independent refinement polish (and previously masked Relational Edge Scoring's regression on `com-youtube`). |

---

## 7. Regime-by-Regime Empirical Conclusions

```text
ALL-REGIME SUMMARY (Geometric Mean vs. Baseline, < 1.0 = Better Cut / Faster Time)
Oracle Configuration                | k=2 (3-seed)     | k=8 (2-seed)     | Full Prod (v2+FM+Flow)
------------------------------------+------------------+------------------+-----------------------
Boundary Jet Ordering Only          | 0.995 cut  1.05x | 0.992 cut  0.94x | 0.981 cut  1.02x
Relational Edge Scoring Only        | 1.005 cut  1.09x | 0.993 cut  1.07x | 1.031 cut  0.86x
Spade-Lite (Prune + Hold-Back)      | 0.965 cut  1.08x | 0.981 cut  1.27x | 0.947 cut  1.22x
G-kway + MIS-2 Star-Absorption      | 1.014 cut  0.97x | 0.990 cut  0.93x | 0.981 cut  0.88x
Edge Scoring + Hold-Back + Jet      | 0.981 cut  1.24x | 0.983 cut  1.49x | 0.957 cut  1.07x
```

1. **Universal Safe Promotion:** **Boundary-Restricted Jet Ordering** is the only oracle with zero regressions across directed web trees, meshes, collaboration graphs, `k=2`, `k=8`, and Full Production (`-20.4%` faster and `-5.6%` cut on Full Production `com-youtube`), and is therefore the only oracle merged into `main`.
2. **Next Algorithmic Steps Before Promoting Any Coarsening Oracle:**
   - **Topology Guard for Hold-Back & Pruning (`Spade-Lite` / `Edge+Hold`):** Detect low-reciprocity directed hyperlink trees (`web-Google` pattern) once on $H_0$ so pass-0 hold-back automatically disables where tree contraction is optimal.
   - **Hub-Center Guard for MIS-2 Star Absorption:** Restrict local stationary root election to non-hub anchors ($\pi(d) \ge 120$) so giant power-law hubs cannot absorb unconstrained cross-community stars in fast 1-V-cycle mode.

---

# Part II: Codebase & CLI Cross-Reference (`dist-patoh`)

This section maps the canonical concepts from Part I to exact branches, flags, and source locations.

## 1. Branch Ownership & CLI Mapping

| Canonical Concept (Part I) | Branch | Exact CLI Flags | Notes |
| :--- | :--- | :--- | :--- |
| **Boundary Jet Ordering & Rebalance Fragility** | `main` (`be12873`) | `--jet-oracle 1` (opt-in boolean) | Zero coarsening overhead; self-checked in `mpi_fold.cpp`. |
| **Full Vertex Oracle** ($H_0$ Vertex + Jet) | `feat/vertex-oracle` | `--vertex-oracle 1` | Combines `vo=3` + `vo=2`. |
| **Boundary Jet Ordering (`vo=2`)** | `feat/vertex-oracle` | `--vertex-oracle 2` (or `--jet-oracle 1`) | Identical algorithm to `main`'s `--jet-oracle 1`. |
| **$H_0$ Vertex-Target Coarsening Only** | `feat/vertex-oracle` | `--vertex-oracle 3` | Isolates `vo=1`'s coarsening side. |
| **Relational Edge Contraction Oracle** | `feat/vertex-oracle` | `--vertex-oracle 4 --jet-oracle {0,1}` | Set `--jet-oracle 0` to isolate edge scoring alone. |
| **Spade-Lite Spectral Sensitivity Pruning** | `feat/vertex-oracle` | `--vertex-oracle 5 --jet-oracle {0,1}` | Combines `--vo-net-mode 3` + `--vo-hold 1`. |
| **G-kway Tie-Break + MIS-2 Star-Absorption** | `feat/vertex-oracle` | `--vertex-oracle 6 --jet-oracle {0,1}` | Combines `--vo-net-mode 1` + `--vo-wt-tie 1` + `--vo-root-elect 1`. |
| **Orthogonal Mechanism Switches** | `feat/vertex-oracle` | `--vo-hold`, `--vo-net-mode`, `--vo-wt-tie`, `--vo-root-elect` | Override individual factors independently for causal ablations (`hold_only`, `prune_only`, `edge_hold`, `wttie_only`, `mis2_sa1_j0`). |

---

## 2. Exact Source Locations (`main`)

- **Boundary-Restricted Jet Oracle (`--jet-oracle`):**
  - Configuration & scale state: `RunOpts::jet_oracle` and `DistGraph::n_orig` in [mpi_dist.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L115-L188).
  - Boundary scan (`tight_save`, `frag_syn`, `cut_pen`): [eval_boundary_jet_oracle](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L25-L55).
  - Priority key packing & 64-bucket fragility sort: [jet_oracle_prio](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L57-L71) and [jet_oracle_rebalance_frag](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L73-L80), invoked inside [run_jet_wave](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L151-L166) and [parallel_64bucket_rebalance_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L714-L718).
  - Scale propagation across coarse levels & sub-hypergraphs: [remap_graph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1585) and [extract_subhypergraph_comm](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L2336).
  - Initialization & determinism self-check: [bisect_vcycle_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L111) and [mpi_self_check](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L919-L926).
  - CLI parsing & telemetry field: [eval_dist_mpi.cpp](file:///home/elia/university/dist-patoh/test/apps/eval_dist_mpi.cpp#L42-L212).
- **Experimental Coarsening Engines (`feat/vertex-oracle` only):**
  - `init_vertex_oracle_h0` (anchor priority $\pi_0(v)$ & 4D Bipartite Jacobi relaxation in `mpi_spectral.cpp`).
  - `oracle_net_add`, pass-0 hold-back inside `cluster_rounds`, G-kway weight tie-breaking, and MIS-2 `elect_root` inside `owner_pair_round` (`mpi_coarsen.cpp`).

---

## 3. Literature & Deep-Study Reading Guide

| Topic / Method | Reference | Key Concept to Study |
| :--- | :--- | :--- |
| **Multilevel Hypergraph Framework** | Karypis & Kumar, *PaToH User Manual* (`patoh_manual.pdf` §2–3); Schlag et al., *KaHyPar* (*arXiv:1511.03137*) | Heavy-edge contraction rating $w(e)/(\lvert e \rvert - 1)$, $c_{\max}$ cluster balance caps, V-cycle refinement, and community-aware coarsening. |
| **Learned Edge Scoring** | Schrape, Maas, Langedal, & Seemaier (*SEA 2026*) | Keeping classical solver constraints fixed while predicting per-edge contraction scores to guide clustering without hurting scalability. |
| **Vertex Ordering for Lock-Free Conflict Resolution** | Langedal & Manne (*ALENEX 2025*) | Replacing blocking locks in parallel graph algorithms with predicted vertex priority ranks that determine who yields during conflicts. |
| **ML Pruning & Rating Importance** | Tobias Fuchs (Bachelor's Thesis) | Feature importance of classical hyperedge ratings and pruning low-value hypergraph structure before coarsening. |
| **Spectral Manifold Pruning** | *Spade* Spectral Pruning | Using spectral embedding + $k$-NN manifold graphs and generalized eigenvalues ($L_Y^+ L_X$) to detect bridge-sensitive nodes and edges. |
| **Algebraic Distance & Effective Resistance** | Ron, Safro, & Brandt (Algebraic Distance); *HyperEF / SHyPar* | Approximating cut-bridge sensitivity via short stationary Jacobi relaxation sweeps over $R$ random Rademacher test vectors (`span` / `span2`), also used in [compute_eff_res_multipliers](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L23). |
| **Lockstep GPU Refinement** | Krause, Gottesbüren, & Maas (*Jet*, *arXiv:2504.12013*, 2025) | Parallel boundary candidate evaluation paired with $\text{ord}(v)$-ordered conflict resolution and deterministic sorted prefix gain verification. |
| **Lock-Free GPU & Parallel Coarsening** | *G-kway*; *BiPart*; *HyperG* (*ASP-DAC 2025*); *gHyPart*; Luby–Jones / *MIS-2* | Reciprocal handshaking, lower-degree union-find tie-breaking (preventing giant mega-cluster collapse), shared-memory deduplication, and local stationary root election. |
| **Project Companion Notes** | [14-architecture-and-algorithm-guide.md](file:///home/elia/university/dist-patoh/docs/14-architecture-and-algorithm-guide.md), [02-hypergraph-partitioning.md](file:///home/elia/university/dist-patoh/docs/02-hypergraph-partitioning.md), [10-novel-designs-report.md](file:///home/elia/university/dist-patoh/docs/10-novel-designs-report.md), [11-round2-findings-report.md](file:///home/elia/university/dist-patoh/docs/11-round2-findings-report.md), [13-cluster-r3-cuda-report.md](file:///home/elia/university/dist-patoh/docs/13-cluster-r3-cuda-report.md) | System-wide architecture, baseline comparisons (PaToH, KaHyPar, Zoltan PHG, Parkway, Mt-KaHyPar), and L40S benchmarks. |

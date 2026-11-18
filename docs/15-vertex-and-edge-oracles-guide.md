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

## 4. Linear-Algebraic, Spectral & Algorithmic Signal Foundations

Before comparing specific vertex and edge oracles, it helps to build the mathematical machinery underneath them. Every oracle in this guide avoids expensive global eigensolvers and dynamic locks by replacing them with local linear operators, polynomial spectral filters, submodular marginal approximations, and total-order tie breaking.

### 4.1 Hypergraph Incidence Matrices & Normalized Laplacians

Let $H = (V, E, w)$ be a weighted hypergraph with vertex count $n = \lvert V \rvert$ and hyperedge count $m = \lvert E \rvert$. We encode its topology via three fundamental matrices:

1. **Incidence Matrix** $\mathbf{B} \in \{0, 1\}^{n \times m}$, where $B_{u,e} = 1$ if vertex $u \in e$ and $0$ otherwise.
2. **Hyperedge Weight & Cardinality Matrices** $\mathbf{W}_e = \operatorname{diag}(w(e_1), \dots, w(e_m))$ and $\mathbf{D}_e = \operatorname{diag}(\lvert e_1 \rvert, \dots, \lvert e_m \rvert)$, where $\lvert e \rvert = (\mathbf{B}^T \mathbf{1})_e$ is the number of pins in $e$.
3. **Vertex Weighted Degree Matrix** $\mathbf{D}_v = \operatorname{diag}(d_v(1), \dots, d_v(n))$, where $d_v(u) = \sum_{e \in I(u)} w(e) = (\mathbf{B} \mathbf{W}_e \mathbf{1})_u$.

A two-step bipartite random walk moves from vertex $u \in e$ to an edge $e \ni u$ proportional to $w(e) / d_v(u)$, and then moves to a neighbor $v \in e$. In Bolla and Zhou's **normalized hypergraph Laplacian**, the walk allows returning to $u$ ($v = u$ with probability $1/\lvert e \rvert$). Subtracting that lazy self-transition yields a **leave-one-out walk** where each pin $u$ transitions strictly to $v \in e \setminus \{u\}$ with probability $\frac{1}{\lvert e \rvert - 1}$.

Look at what happens when we multiply out the resulting **clique-expansion adjacency matrix** $\mathbf{A}_C$ (zero diagonal, no self-loops):

$$(\mathbf{A}_C)_{uv} = \sum_{e \ni u, v,\; u \neq v} \frac{w(e)}{\lvert e \rvert - 1} \qquad \Longleftrightarrow \qquad \mathbf{A}_C = \mathbf{B}\mathbf{W}_e(\mathbf{D}_e - \mathbf{I})^{-1}\mathbf{B}^T - \operatorname{diag}\!\left(\mathbf{B}\mathbf{W}_e(\mathbf{D}_e - \mathbf{I})^{-1}\mathbf{B}^T\right)$$

Check the row sums of $\mathbf{A}_C$:

$$(\mathbf{A}_C \mathbf{1})_u = \sum_{e \in I(u)} \sum_{v \in e \setminus \{u\}} \frac{w(e)}{\lvert e \rvert - 1} = \sum_{e \in I(u)} (\lvert e \rvert - 1) \frac{w(e)}{\lvert e \rvert - 1} = \sum_{e \in I(u)} w(e) = (\mathbf{D}_v)_{uu}$$

> [!IMPORTANT]
> **Why $\frac{w(e)}{\lvert e \rvert - 1}$ is not an ad-hoc heuristic:** Dividing each hyperedge's weight by $\lvert e \rvert - 1$ is the unique normalization under which the pairwise clique expansion preserves exact vertex weighted degree $d_v(u)$ without inflating giant nets ($O(\lvert e \rvert^2)$ quadratic blow-up). Moreover, factoring the operator through $\mathbf{B}$ avoids ever constructing $\mathbf{A}_C$ explicitly: first form net sums $\mathbf{s}_e = \sum_{v \in e} \mathbf{x}_v$, then read off the leave-one-out neighbor average $\bar{\mathbf{x}}_{e \setminus u} = (\mathbf{s}_e - \mathbf{x}_u) / (\lvert e \rvert - 1)$ in $O(\text{nnz})$ total work.

From $\mathbf{A}_C$ and $\mathbf{D}_v$, we obtain the **row-stochastic transition matrix** $\mathbf{P} = \mathbf{D}_v^{-1}\mathbf{A}_C$ ($\mathbf{P}\mathbf{1} = \mathbf{1}$), the **combinatorial clique Laplacian** $\mathbf{L}_C = \mathbf{D}_v - \mathbf{A}_C$, the **random-walk Laplacian** $\mathbf{L}_{\text{rw}} = \mathbf{I} - \mathbf{P}$, and the **symmetric normalized Laplacian** $\mathbf{L}_{\text{sym}} = \mathbf{D}_v^{-1/2} \mathbf{L}_C \mathbf{D}_v^{-1/2} = \mathbf{I} - \mathbf{D}_v^{-1/2}\mathbf{A}_C\mathbf{D}_v^{-1/2}$. Because $\mathbf{L}_{\text{rw}} = \mathbf{D}_v^{-1/2}\mathbf{L}_{\text{sym}}\mathbf{D}_v^{1/2}$ is similar to a real symmetric positive semi-definite matrix, $\mathbf{L}_{\text{rw}}$ has real eigenvalues $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n \le 2$, and $\mathbf{P} = \mathbf{I} - \mathbf{L}_{\text{rw}}$ has eigenvalues $\mu_i = 1 - \lambda_i$ satisfying $-1 \le \mu_i \le 1$.

---

### 4.2 Spectral Clustering, Rayleigh Quotients & Damped Jacobi Filtering

To understand what algebraic distance actually computes, consider the **generalized Rayleigh quotient** of a coordinate vector $\mathbf{x} \in \mathbb{R}^n$:

$$R(\mathbf{x}) = \frac{\mathbf{x}^T \mathbf{L}_C \mathbf{x}}{\mathbf{x}^T \mathbf{D}_v \mathbf{x}} = \frac{\sum_{\{u, v\}} (\mathbf{A}_C)_{uv} (x_u - x_v)^2}{\sum_{u \in V} d_v(u) x_u^2}$$

Minimizing $R(\mathbf{x})$ over all vectors $\mathbf{D}_v$-orthogonal to the trivial constant eigenvector $\phi_1 = \mathbf{1}$ ($\lambda_1 = 0$) recovers the **Fiedler vector** $\phi_2$ ($\lambda_2$). Coordinates along $\phi_2$ stay close within dense clusters (so $(x_u - x_v)^2$ stays small across heavy internal edges) and separate across sparse bottleneck cuts.

Computing $\phi_2$ directly via Lanczos or LOBPCG requires global inner products and orthogonalizations across processors. Instead, **one-shot algebraic distance** acts as a fast **low-pass polynomial spectral filter** starting from random test signals on the finest hypergraph $H_0$.

One sweep of **damped Bipartite Jacobi relaxation** with damping factor $\omega = 0.75$ applies the linear operator:

$$\mathbf{x}^{(t+1)} = \big((1 - \omega)\mathbf{I} + \omega\mathbf{P}\big)\mathbf{x}^{(t)} = (\mathbf{I} - \omega \mathbf{L}_{\text{rw}})\mathbf{x}^{(t)}$$

Expand any initial vector in the $\mathbf{L}_{\text{rw}}$-eigenbasis, $\mathbf{x}^{(0)} = \sum_{i=1}^n \alpha_i \phi_i$. After $T = 3$ sweeps, every eigenmode is scaled independently by the polynomial **spectral transfer function** $g(\mu)^T$:

$$\mathbf{x}^{(T)} = \sum_{i=1}^n \alpha_i \, g(\mu_i)^T \, \phi_i, \qquad g(\mu) = (1 - \omega) + \omega \mu = 0.25 + 0.75\mu$$

Evaluating $g(\mu)^3$ across the spectrum reveals why $\omega = 0.75$ and $T = 3$ work without eigensolvers:

| Spectral Regime | Laplacian $\lambda_i$ | Walk Eigenvalue $\mu_i = 1 - \lambda_i$ | Single-Step Gain $g(\mu_i)$ | After $T=3$ Sweeps ($g(\mu_i)^3$) | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Trivial constant mode | $\lambda_1 = 0$ | $\mu_1 = +1$ | $+1.00$ | $+1.000$ | Uniform shift $\mathbf{1}$ (**removed by mean-centering**) |
| Smooth Fiedler / cluster modes | $\lambda_2 \approx 0.05$ | $\mu_2 \approx +0.95$ | $+0.9625$ | $+0.892$ | **Preserved**: dense communities stay separated cleanly |
| Mid-frequency local noise | $\lambda_i = 1.00$ | $\mu_i = 0$ | $+0.25$ | $+0.016$ | **Crushed $64\times$**: pin-level local randomness vanishes |
| High-frequency / bipartite checkerboard | $\lambda_n = 2.00$ | $\mu_n = -1$ | $-0.50$ | $-0.125$ | **Crushed $8\times$**: undamped Jacobi ($\omega=1$) would oscillate $\pm 1$ forever! |

Four design pieces complete the statistical geometry:

1. **Johnson–Lindenstrauss / Hutchinson Subspace Sketch ($D = 4$ Rademacher Probes):** Rather than smoothing a single vector (which can accidentally miss a cluster boundary if $\alpha_2 \approx 0$), we initialize $D = 4$ independent **Rademacher vectors** $X_{u,d}^{(0)} \in \{-c, +c\}$ ($\mathbb{E}[\mathbf{x}\mathbf{x}^T] = c^2 \mathbf{I}$). Because $4$ i.i.d. sub-Gaussian probes project isotropically onto $\operatorname{span}\{\phi_2, \dots, \phi_k\}$, the $4$-dimensional coordinate difference captures multiple independent community cuts simultaneously.
2. **Mean-Centering Kills $\phi_1$:** Subtracting the coordinate mean after smoothing projects out the $\lambda_1 = 0$ eigenvector $\mathbf{1}$ (whose filter response is $1.0$), preventing coordinates from drifting to a constant bias.
3. **MAD Normalization Prevents Subspace Collapse:** Because damping shrinks high-frequency variance every sweep, coordinates are rescaled by the **Mean Absolute Deviation** ($\text{MAD}(\mathbf{x}) = \frac{1}{n}\sum_u \lvert x_u - \bar{x} \rvert$) rather than standard deviation ($\ell_2$), preventing a few high-degree outlier leaves from compressing the dynamic range inside dense cores.
4. **Effective Resistance Upper Bound ($\ell_1$ Net Span):** In electrical network theory, the **effective resistance** between vertices $u$ and $v$ is:

$$R_{\text{eff}}(u, v) = (\mathbf{e}_u - \mathbf{e}_v)^T \mathbf{L}_C^+ (\mathbf{e}_u - \mathbf{e}_v) = \sum_{i=2}^n \frac{1}{\lambda_i}\big(\phi_i(u) - \phi_i(v)\big)^2$$

Compare $R_{\text{eff}}(u, v)$ directly with the filtered embedding difference $\lVert \mathbf{x}_u^{(T)} - \mathbf{x}_v^{(T)} \rVert_2^2 \approx \sum_{i=2}^n g(1 - \lambda_i)^{2T} (\phi_i(u) - \phi_i(v))^2$. Both weight low-eigenvalue eigenvectors heavily! Vertices trapped inside dense triangles (`Hyperedges 1, 6`) have low effective resistance and small coordinate difference; pins linked only by sparse bridges or huge loose hubs (`Hyperedges 3, 4`) have high effective resistance and large **$\ell_1$ hyperedge coordinate span** $\operatorname{span}(e) = \sum_{d=1}^D (\max_{u \in e} X_{u,d}^{(T)} - \min_{u \in e} X_{u,d}^{(T)})$.
5. **Zero-Communication Multilevel Propagation:** When clusters contract from level $H_i$ to $H_{i+1}$, each supernode takes the weight-weighted average of its constituent vertices' quantized coordinates locally, avoiding re-smoothing on coarse graphs.

---

### 4.3 Generalized Eigenvalues & Spectral Sensitivity (*Spade* vs. *Spade-Lite*)

Why do giant hubs and fragile bridge vertices ruin greedy coarsening? In spectral perturbation theory (**Spade**), structural fragility between two representations sharing vertex set $V$—say, the true structural hypergraph Laplacian $\mathbf{L}_X$ and a target local/coarsened similarity Laplacian $\mathbf{L}_Y$—is governed by the **generalized eigenvalue problem**:

$$\mathbf{L}_X \mathbf{x} = \lambda \mathbf{L}_Y \mathbf{x}, \qquad \lambda_{\max}\!\left(\mathbf{L}_Y^+ \mathbf{L}_X\right) = \max_{\mathbf{x} \perp \mathbf{1}} \frac{\mathbf{x}^T \mathbf{L}_X \mathbf{x}}{\mathbf{x}^T \mathbf{L}_Y \mathbf{x}}$$

A large generalized eigenvalue corresponds to a mode $\mathbf{x}$ with high energy in $X$ (cut or stretched heavily by a bridge/hub) relative to low energy in $Y$ (locally indistinguishable neighbors), identifying exactly the nodes where local merging creates severe global metric distortion.

Computing $\mathbf{L}_Y^+ \mathbf{L}_X$ requires an explicit $k$-nearest-neighbor manifold graph plus a generalized eigensolver ($O(n \log n)$ or worse). **Spade-Lite** replaces the eigensolver with two fast algebraic proxies evaluated in linear pass time:

1. **Scale-Normalized Anchor Priority ($\pi(v)$):** Measures whether a vertex sits inside tight local cliques (`high` $\pi(v)$) versus giant loose hubs or dangling bridges (`low` $\pi(v)$) using three signals:
   - *Harmonic hyperedge tightness:* $\frac{1}{\deg(v)} \sum_{e \in I(v)} \frac{w(e)}{\lvert e \rvert - 1}$, measuring average clique-conductance density per incident pin.
   - *Logarithmic hub penalty:* $\log_2(1 + \deg(v)) / \log_2(1 + \lvert V_0 \rvert)$, incurring a linear penalty once degree ratio exceeds $0.35$ so star centers cannot greedily swallow whole regions early.
   - *Multilevel mass saturation:* normalized cluster weight $w(v) / c_{\max}$, decaying $\pi(v)$ as a supernode absorbs neighbors so heavy clusters stop acting as runaway attractors.
2. **Dual-Factor Structural Suppression:** Combines **algebraic span attenuation** (hyperedges with high coordinate span $\operatorname{span}(e)$ receive steep affinity decay) with **pass-0 anchor hold-back** (low-$\pi(v)$ bridge/hub pins wait until pass 1 so tight cliques lock in locally first).

---

### 4.4 Boundary Equivalence Classes $\{0, 1, 2+\}$

During 2-way refinement on a bipartition $(V_0, V_1)$, let $\gamma_e(s) = \lvert e \cap V_s \rvert$ denote the number of pins of hyperedge $e$ currently on partition side $s \in \{0, 1\}$. If a single vertex $v \in V_{\text{my}}$ flips to $V_{\text{other}}$, the exact change in global cut weight due to net $e$ depends **only** on the saturated pair $(\min(\gamma_e(\text{my}), 2),\, \min(\gamma_e(\text{other}), 2))$—never on exact pin counts above $2$:

- **Uncut Opportunity ($\gamma_e(\text{my}) = 1,\, \gamma_e(\text{other}) \ge 1$):** Flipping $v$ immediately removes $e$ from the cut ($+w(e)$ gain). Aggregating over tight nets gives **Immediate Uncut Leverage** $S_{\text{uncut}}(v)$.
- **Domino Cascade State ($\gamma_e(\text{my}) = 2,\, \gamma_e(\text{other}) \ge 1$):** Flipping $v$ yields $0$ immediate gain, *but* transitions $\gamma_e(\text{my}) : 2 \to 1$, promoting the remaining partner on side `my` into an immediate uncut candidate on the next wave. Aggregating this gives **Two-Pin Cascade Synergy** $S_{\text{syn}}(v)$.
- **Fresh Cut Penalty ($\gamma_e(\text{other}) = 0$):** All pins of $e$ reside on `my`; flipping $v$ tears $e$ into the cut ($-w(e)$ loss). Aggregating this gives **Fresh Cut Risk** $R_{\text{cut}}(v)$.

Letting normalized inverse net weight be $\tilde{w}(e) = \frac{w(e)}{\min(\max(\lvert e \rvert, 2),\, 64)}$ and balanced cluster-mass penalty $\Pi_w(v) = \min\!\left(512,\, \lfloor 16\, w(v)\, \lvert V_i \rvert / \lvert V_0 \rvert \rfloor\right)$, boundary refinement scores each boundary vertex via a linear functional over $\{S_{\text{uncut}}, S_{\text{syn}}, R_{\text{cut}}, \Pi_w\}$:

$$\Phi_{\text{ord}}(v) = 4 S_{\text{uncut}}(v) + 2 S_{\text{syn}}(v) - 3 R_{\text{cut}}(v) - \Pi_w(v)$$

And during legal capacity rebalancing, move **fragility** ranks which vertex hurts boundary structure least if forced across:

$$\Phi_{\text{frag}}(v) = 3 R_{\text{cut}}(v) - 2 S_{\text{syn}}(v) - S_{\text{uncut}}(v)$$

---

### 4.5 Submodularity, Interference & Parallel Order Theory

Why can a shared-memory FM mover evaluate one move at a time accurately, whereas parallel distributed movers suffer negative gains when flipping many vertices at once?

1. **Symmetric Submodularity of Hypergraph Cut:** Define the cut function $f(A) = \sum_{e:\, e \cap A \neq \emptyset,\, e \cap (V\setminus A) \neq \emptyset} w(e)$ for $A \subseteq V$. Because hyperedge cut indicator $1_{\{0 < \lvert e \cap A \rvert < \lvert e \rvert\}}$ is concave in pin fraction, $f$ is **symmetric submodular** ($f(A) = f(V \setminus A)$ and diminishing marginal returns):

$$f(A \cup \{v\}) - f(A) \;\ge\; f(B \cup \{v\}) - f(B) \qquad \forall\, A \subseteq B \subseteq V \setminus \{v\}$$

As a direct consequence, single-vertex marginal gains are **non-additive** when applied concurrently:
- *Same-side collision:* If two vertices $u, v$ on a $2$-pin uncut net $\{u, v\}$ (or a $2$-pin cascade net) flip simultaneously, the actual joint delta differs sharply from $\Delta(u) + \Delta(v)$—turning predicted $0$-loss synergy into a fresh cut.
- *Opposite-side swap collision:* If $u \in V_0$ and $v \in V_1$ on $\{u, v\}$ swap sides in the same wave, both appear to gain $+w(e)$, yet the net remains cut ($0$ real gain).
2. **Distance-2 Maximal Independent Sets (MIS-2) & Chain Prevention:** During distributed coarsening, simultaneous greedy neighbor matching creates **distance-1 collisions** (two vertices targeting one partner) and **distance-2 directed chains or cycles** ($a \to b \to c \to d$). Restricting synchronous proposals to an **MIS-2** (no two active winners within 2 hops of the attraction conflict edge) or a strict **deterministic handshaking round** prevents chain collapse without global locks.
3. **64-Bit Lexicographic Total Orders (`rank | hash`):** To resolve both coarsening contention and parallel boundary wave ordering identically across every MPI rank without collective tie-breaking, keys pack a $32$-bit structural rank in the high bits and a $32$-bit deterministic vertex permutation hash in the low bits:

$$k(v) = \big(\text{rank}_{32}(v) \ll 32\big) \;\lor\; \text{hash}_{32}(v)$$

Because $\text{hash}_{32}$ is injective over active vertex IDs, $(V, \prec_k)$ is a **strict total order**, guaranteeing a unique $\arg\max$ on every hyperedge or boundary batch in zero extra communication rounds.

---

### 4.6 Worked Numerical Trace (5-Vertex Boundary Sub-Motif)

To see both linear-algebraic smoothing and boundary cascade dynamics end-to-end, trace a concrete 5-vertex bipartition slice with Side $0 = \{0, 1, 2\}$ and Side $1 = \{3, 4\}$:

- **Internal cliques:** $e_A = \{0, 1, 2\}$ ($w = 1$, inside Side $0$) and $e_D = \{3, 4\}$ ($w = 2$, inside Side $1$).
- **Boundary nets:** $e_B = \{2, 3\}$ ($w = 2$, 1 pin each side) and $e_C = \{1, 2, 3\}$ ($w = 3$, 2 pins on Side $0$, 1 on Side $1$).

#### Step A — One Sweep of Leave-One-Out Jacobi Smoothing ($\omega = 0.75$)
Start with one 1D Rademacher probe vector $\mathbf{x}^{(0)} = (+1,\; -1,\; +1,\; -1,\; +1)^T$:

1. **Leave-one-out net centroids** $\bar{x}_{e \setminus u} = \frac{s_e - x_u}{\lvert e \rvert - 1}$:
   - $e_A$ ($s = +1$, denom $2$): $\bar{x}_{e_A \setminus 0} = 0$, $\bar{x}_{e_A \setminus 1} = +1$, $\bar{x}_{e_A \setminus 2} = 0$.
   - $e_B$ ($s = 0$, denom $1$): $\bar{x}_{e_B \setminus 2} = -1$, $\bar{x}_{e_B \setminus 3} = +1$.
   - $e_C$ ($s = -1$, denom $2$): $\bar{x}_{e_C \setminus 1} = 0$, $\bar{x}_{e_C \setminus 2} = -1$, $\bar{x}_{e_C \setminus 3} = 0$.
   - $e_D$ ($s = 0$, denom $1$): $\bar{x}_{e_D \setminus 3} = +1$, $\bar{x}_{e_D \setminus 4} = -1$.
2. **Damped Jacobi update** $x_u^{(1)} = 0.25\, x_u^{(0)} + 0.75\, (\mathbf{P}\mathbf{x}^{(0)})_u$:
   - $u=0$ ($d_v = 1$): $(\mathbf{P}\mathbf{x})_0 = 0 \implies x_0^{(1)} = +0.250$.
   - $u=1$ ($d_v = 4$): $(\mathbf{P}\mathbf{x})_1 = \frac{1(+1)+3(0)}{4} = +0.250 \implies x_1^{(1)} = 0.25(-1) + 0.75(0.25) = -0.0625$.
   - $u=2$ ($d_v = 6$): $(\mathbf{P}\mathbf{x})_2 = \frac{1(0)+2(-1)+3(-1)}{6} = -\frac{5}{6} \implies x_2^{(1)} = 0.25(+1) + 0.75(-\frac{5}{6}) = -0.375$.
   - $u=3$ ($d_v = 7$): $(\mathbf{P}\mathbf{x})_3 = \frac{2(+1)+3(0)+2(+1)}{7} = +\frac{4}{7} \implies x_3^{(1)} = 0.25(-1) + 0.75(+\frac{4}{7}) \approx +0.179$.
   - $u=4$ ($d_v = 2$): $(\mathbf{P}\mathbf{x})_4 = -1 \implies x_4^{(1)} = 0.25(+1) + 0.75(-1) = -0.500$.

Already after **one** sweep, the initial $\pm 1$ checkerboard contrast between $\{3, 4\}$ collapses by nearly $3\times$ ($2.0 \to 0.679$), while $\{0, 1\}$ pulls together ($2.0 \to 0.3125$) and vertex $2$ visibly drifts negative toward its $e_B + e_C$ neighbor $3$.

#### Step B — Two-Wave Boundary Domino Cascade
Now score Side-$0$ boundary vertices $2$ and $1$ using exact normalized integers ($64\,\tilde{w}(e)$ for $S_{\text{uncut}}$, $32\,\tilde{w}(e)$ for $S_{\text{syn}}$, $48\,\tilde{w}(e)$ for $R_{\text{cut}}$, and mass penalty $\Pi_w = 16$):

1. **Wave 1 (Initial State $\{0, 1, 2\} \mid \{3, 4\}$):**
   - **Vertex $2$:** $e_B$ (`my=1, other=1`) $\implies S_{\text{uncut}} = 64$; $e_C$ (`my=2, other=1`) $\implies S_{\text{syn}} = 32$; $e_A$ (`my=3, other=0`) $\implies R_{\text{cut}} = 16$.
     $$\Phi_{\text{ord}}(2) = 4(64) + 2(32) - 3(16) - 16 = +256$$
   - **Vertex $1$:** $e_B$ not incident ($S_{\text{uncut}} = 0$); $e_C$ (`my=2, other=1`) $\implies S_{\text{syn}} = 32$; $e_A$ (`my=3, other=0`) $\implies R_{\text{cut}} = 16$.
     $$\Phi_{\text{ord}}(1) = 4(0) + 2(32) - 3(16) - 16 = 0$$
   - Result: **only Vertex $2$ flips to Side $1$**, avoiding a simultaneous double move of $\{1, 2\}$ on $e_C$.
2. **Wave 2 (After Vertex $2$ Moves to Side $1$: $\{0, 1\} \mid \{2, 3, 4\}$):**
   - **Vertex $1$ re-scored:** $e_C = \{1, 2, 3\}$ now has `my = 1, other = 2`, promoting it from $S_{\text{syn}}$ to **$S_{\text{uncut}} = 64$**! Meanwhile $e_A = \{0, 1, 2\}$ is already cut (`my = 2, other = 1`), shifting $R_{\text{cut}}$ down to $0$ and adding $S_{\text{syn}} = \lfloor 32 / 3 \rfloor = 10$:
     $$\Phi_{\text{ord}}(1) = 4(64) + 2(10) - 3(0) - 16 = +260$$
   - Result: Vertex $1$ immediately surges from $0 \to +260$ and completes the **2-pin domino cascade**, reducing total cut weight from $w(e_B) + w(e_C) = 5$ down to just $w(e_A) = 1$!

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

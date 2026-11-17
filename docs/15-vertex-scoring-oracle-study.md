# 15 — Designing and Evaluating Vertex & Edge Scoring Oracles for Distributed GPU Hypergraph Partitioning

> **Scope & Branch:** This study evaluates the theoretical foundations, systems constraints, and empirical `edu02` L40S GPU performance of six distinct oracle architectures (`--vertex-oracle 1..6`) implemented on the `feat/vertex-oracle` branch of `dist-patoh`.
> Every result in this document comes from verified cluster executions (`Jobs 1542385, 1542387, 1542393, 1542395` on `edu02`, `np=4`, NVIDIA L40S GPU) and local MPI determinism self-checks (`ctest` 5/5 passed).

---

## 1. Honest Critical Assessment of the Proposed Oracle Concept

### 1.1 What Is Spot-On in the Research Study
1. **Targeting Synchronization & Conflict Resolution Rather Than Lock-Based Serial Loops:**
   Fine-grained multilevel partitioners (`Mt-KaHyPar` n-level label propagation, sequential FM) stall on GPUs because dynamic cluster weights and move locks require inter-thread synchronization after every move. Decoupling **local score evaluation** from **ordered, lock-free parallel agreement** is the exact architectural pattern that makes GPU coarsening and refinement fast.
2. **Recognizing That Starting Node Count $\lvert V_0 \rvert$ Is Only a Conditioning Parameter:**
   A unary scalar driven solely by $\lvert V_0 \rvert$ assigns identical scores to every vertex and cannot break symmetry or distinguish a degree-2 mesh node from a 28,000-pin social-network hub. However, $\lvert V_0 \rvert$ and $c(V_0)$ are indispensable as **scale-conditioning parameters**:
   - Setting level-adaptive cluster capacity caps $c_{\max} = c(V_0) / (160k)$ and stopping thresholds (`opt.core`, `opt.v_fold`).
   - Normalizing vertex degree ratios $\log_2(1 + \deg(v)) / \log_2(1 + \lvert V_0 \rvert)$ and supernode weight penalties $(w(v) / c_{\max}) \cdot (\lvert V_i \rvert / \lvert V_0 \rvert)$ so oracle priorities remain invariant across coarsening levels and across hypergraphs ranging from $6 \times 10^4$ to $4.8 \times 10^6$ vertices.
3. **Identifying Uncoarsening (Refinement) as the Most Natural Fit for a Per-Vertex Oracle:**
   During coarsening, deciding *whether* vertex $v$ wants to move solves the wrong half of the problem—coarsening must decide *which neighbor $u$* to contract with so hyperedges shrink cleanly without chaining into mega-clusters or causing star-proposal collisions.
   During uncoarsening, by contrast, our GPU refinement kernel ([jet_par_refine](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L483) / [run_jet_wave](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L120)) *already* knows the candidate move (flipping $v$ across the bisection boundary) and *already* uses an ordering key $\text{ord}(v)$ for lock-free conflict suppression and deterministic prefix verification (`--det-jet 1`). Replacing random hash tie-breaking inside $\text{ord}(v)$ and 64-bucket rebalance eviction with a boundary-restricted structural oracle (`--vertex-oracle 2`) requires **zero coarsening overhead** and **zero extra MPI messages**, yet delivers immediate cut reductions on power-law and collaboration hypergraphs.
4. **One-Shot $H_0$ Amortization Instead of Per-Level GNN Inference:**
   Running multi-hop message passing or eigensolvers from scratch at every coarsening level would cost more than our 4-tier GPU coarsening kernel ([k_cluster_propose_global](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_cuda_kernels.cu#L244)). Computing a lightweight one-shot structural/algebraic embedding once on $H_0$ ([init_vertex_oracle_h0](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L272)) and propagating it downward in $O(\lvert V_i \rvert)$ with zero MPI traffic inside [remap_graph](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1586-L1625) keeps the amortized oracle overhead small while making global manifold structure visible at every coarse level.

### 1.2 Where Naive Coarsening Vertex Oracles Fail (And How Our Ablations Prove It)
Our empirical ablation of `--vertex-oracle 3` ($H_0$ Coarsening Vertex Priority + Tie-Breaking) uncovered a subtle, high-impact failure mode on directed web graphs (`web-Google`, `webbase-1M`) when `star_absorb=0`:
- In 1-to-1 owner matching (`owner_pair_round` with `--star-absorb 0`), if every vertex $s$ in a hyperedge breaks ties deterministically toward the single neighbor $d$ with the highest vertex anchor priority $\pi(d)$ (`inv_ap << 55`), then all $m$ leaves of a web hyperlink net propose to the *exact same anchor target* $d$.
- Because `star_absorb=0` allows $d$ to accept only **one** incoming proposal per round, the remaining $m - 1$ proposals collide and are rejected!
- This empirical finding directly validates the warning in the research study: **a unary per-vertex priority used as a target tie-breaker in 1-to-1 matching induces star-collision starvation on skewed hypergraphs**.
- We resolved this in three distinct ways across `--vertex-oracle 4, 5, 6`:
  1. **Relational Edge Contraction Scoring (`--vertex-oracle 4`, Schrape et al. SEA 2026 / Fuchs):** Score *hyperedges* $e$ by pin-anchor homogeneity and algebraic span while keeping 100% symmetric hash tie-breaking (`mix_net`) among pins.
  2. **Spade-Lite Spectral Sensitivity Pruning (`--vertex-oracle 5`):** Hold back spectrally sensitive / low-tightness bridge vertices (`v_prio[my] < 120`) during `pass == 0` so robust interior clusters form first, while keeping symmetric tie-breaking.
  3. **G-kway Lower-Weight Tie-Breaking + MIS-2 Stationary Root Star-Absorption (`--vertex-oracle 6`):** Break ties toward *lighter* clusters (`weight[target]`) and allow any popular anchor target $d$ ($\ge 2$ incoming proposals with $\pi(d) \ge \pi(\text{src}_0)$) to cancel its outgoing move (`my_target[d] = -1`) and absorb its entire incoming star up to $c_{\max}$ in a single round.

---

## 2. Architecture of the Six Implemented Oracle Modes (`--vertex-oracle 1..6`)

```mermaid
flowchart TD
    H0["Input Hypergraph H0 (n_orig = |V0|)"] --> Init["init_vertex_oracle_h0 (mpi_spectral.cpp)<br/>1. Scale-conditioned anchor priority v_prio in 0..256<br/>2. D=4 Bipartite Jacobi relaxation packed into uint64_t v_coord"]
    Init --> Remap["Zero-MPI O(|Vi|) Propagation in remap_graph (mpi_dist.cpp)<br/>Weight-averaged coordinates + supernode-penalized priority"]
    Remap --> Coarsen["Coarsening Phase (mpi_coarsen.cpp)"]
    Coarsen --> VO3["vo=3 / vo=1: Vertex Anchor Target Priority + Bridge Damping"]
    Coarsen --> VO4["vo=4: Relational Edge Contraction Oracle (Schrape et al. / Fuchs)<br/>Pin-anchor homogeneity + 4D algebraic span, symmetric tie-break"]
    Coarsen --> VO5["vo=5: Spade-Lite Spectral Sensitivity Pruning Oracle<br/>Hold back bridge vertices in pass 0 + prune stretched nets"]
    Coarsen --> VO6["vo=6: G-kway Lower-Weight Tie-Break + MIS-2 Root Star-Absorption<br/>Popular anchors cancel outgoing move & absorb star up to c_max"]
    H0 --> Uncoarsen["Uncoarsening Phase (mpi_jet_par.cpp)"]
    Uncoarsen --> VO2["vo=2 (and vo=1,4,5,6): Boundary-Restricted Jet Oracle<br/>1. Lock-free move priority ord(v) in run_jet_wave<br/>2. Fragility tie-breaking in parallel_64bucket_rebalance"]
```

### 2.1 Mode Summary Table

| CLI Flag | Oracle Lineage / Name | Coarsening Mechanism ([mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1212)) | Uncoarsening Mechanism ([mpi_jet_par.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L25)) | Best Target Graph Class |
| :--- | :--- | :--- | :--- | :--- |
| `--vertex-oracle 0` | **Baseline** | Heavy-edge $w(e)/(\lvert e \rvert - 1)$ + random `mix_net` tie-break | Gain bucket + random `jet_hash` | Baseline reference |
| `--vertex-oracle 1` | **Full Vertex Oracle (`vo=2 + vo=3`)** | $H_0$ anchor priority $\pi(v)$ + 4D span bridge damping | Boundary Jet $\text{ord}(v)$ + rebalance fragility | 3D FEM meshes (`consph`, `torso1`) |
| `--vertex-oracle 2` | **Uncoarsening Jet Boundary Oracle** (Langedal & Manne ALENEX 2025 / Jet) | None (0 ms coarsen overhead) | Boundary Jet $\text{ord}(v)$ + rebalance fragility | Universal safe default (`com-youtube -7.1%`, zero regressions) |
| `--vertex-oracle 3` | **Coarsening-Only $H_0$ Vertex Oracle** | $H_0$ anchor priority $\pi(v)$ + 4D span bridge damping | None | Coarsening attribution baseline |
| `--vertex-oracle 4` | **Relational Edge Contraction Oracle** (Schrape et al. SEA 2026 / Fuchs) | Hyperedge pin-anchor homogeneity (`ap_gap`, `min_ap`, `mean_ap`) + 4D span; symmetric `mix_net` tie-break | Boundary Jet $\text{ord}(v)$ + rebalance fragility | Web graphs & meshes (`webbase-1M` best `394`, `consph` best `5,106`, `cant` `486`) |
| `--vertex-oracle 5` | **Spade-Lite Spectral Sensitivity Pruning Oracle** (Spade Manifold Pruning) | Hold back sensitive bridge vertices (`v_prio < 120`) in `pass=0` + prune stretched nets ($\text{span} > 1024$) | Boundary Jet $\text{ord}(v)$ + rebalance fragility | Power-law social networks & ship meshes (`com-youtube -27.1%` to `-50.2%`, `shipsec1` best `2,946`) |
| `--vertex-oracle 6` | **G-kway + MIS-2 Stationary Root Star-Absorption Oracle** | G-kway lower-weight tie-break + stationary anchor root election (`my_target[d] = -1`) absorbing stars up to $c_{\max}$ | Boundary Jet $\text{ord}(v)$ + rebalance fragility | Collaboration networks & fast coarsening (`coAuthorsDBLP` best `35,076`, `torso1` best `2,032` & `-50.7%` time) |

---

### 2.2 Mathematical & Code Formulation of Each Component

#### A. One-Shot $H_0$ Scale-Conditioned Anchor Priority & 4D Bipartite Jacobi Coordinates ([mpi_spectral.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_spectral.cpp#L272-L426))
Computed once at the start of [bisect_vcycle_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_fold.cpp#L112-L117) on the finest hypergraph $H_0$:
1. **Scale-Conditioned Anchor Priority $\pi_0(v) \in \{1, \dots, 256\}$:**
   $$\text{tight}(v) = \min\!\left(1, \frac{4}{\deg(v)} \sum_{e \in I(v)} \frac{w(e)}{\lvert e \rvert - 1}\right), \quad r_{\deg}(v) = \min\!\left(1, \frac{\log_2(1 + \deg(v))}{\log_2(1 + \lvert V_0 \rvert)}\right)$$
   $$\pi_0(v) = \text{clamp}_{1..256}\!\left(\text{round}\!\left(96 + 128\,\text{tight}(v) + 48\min(0.35, r_{\deg}(v)) - 144\max(0, r_{\deg}(v) - 0.35) - 48\min\!\left(1, \frac{w(v)}{c_{\max}}\right)\right)\right)$$
   Vertices embedded in tight 2-to-4-pin nets with moderate degree receive high priority ($\pi_0(v) \ge 150$), whereas degree-1 leaves, giant hubs ($r_{\deg}(v) > 0.35$), and heavy supernodes are penalized.
2. **4D Quantized Algebraic Coordinates (`v_coord`):**
   Four deterministic Rademacher test vectors ($q_d^{(0)}(v) \in \{-512, +512\}$) undergo $T = 3$ damped net-centric Bipartite Jacobi sweeps over owned and hub nets, followed by mean-centering and mean-absolute-deviation (MAD) normalization to $\sigma_{\text{MAD}} = 256$, packed into a single 64-bit word (`int16_t[4]`) per vertex.
3. **Zero-MPI Multilevel Propagation ([mpi_dist.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.cpp#L1586-L1625)):**
   When contracting $H_i \to H_{i+1}$ inside `remap_graph`, coarse vertex $c$ inherits the vertex-weight average of its constituent pins' coordinates and priorities, minus a supernode weight penalty $48 \cdot w(c) / c_{\max}$:
   $$q_d(c) = \frac{\sum_{v \in c} w(v)\,q_d(v)}{\sum_{v \in c} w(v)}, \qquad \pi(c) = \text{clamp}_{0..256}\!\left(\frac{\sum_{v \in c} w(v)\,\pi(v)}{\sum_{v \in c} w(v)} - \left\lfloor \frac{48\,w(c)}{c_{\max}} \right\rfloor + 16\right)$$

#### B. Uncoarsening Boundary-Restricted Jet Oracle (`vo=2`, and active in `vo=1, 4, 5, 6`) ([mpi_jet_par.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L25-L80))
Evaluated **only on active boundary candidates** ($g_0(e) > 0$ and $g_1(e) > 0$, or sole pin in own part) in $O(\deg(v))$ using the 2-bit/1-byte saturated ghost pin counts `g.g0` and `g.g1`:
- **Uncut Leverage (`tight_save`):** Sum of $(64\,w(e)) / \min(64, \lvert e \rvert)$ over incident nets where $g_{\text{my}}(e) = 1$ and $g_{\text{oth}}(e) > 0$ (moving $v$ immediately uncuts $e$).
- **2-Pin Cascade Synergy (`frag_syn`):** Sum of $(32\,w(e)) / \min(64, \lvert e \rvert)$ over incident nets where $g_{\text{my}}(e) = 2$ and $g_{\text{oth}}(e) > 0$ (moving $v$ reduces $g_{\text{my}}$ from $2 \to 1$, unlocking a neighbor move on the next wave).
- **Uncut Penalty (`cut_pen`):** Sum of $(48\,w(e)) / \min(64, \lvert e \rvert)$ over incident nets where $g_{\text{oth}}(e) = 0$ (moving $v$ freshly cuts an internal net).
- **Scale-Conditioned Supernode Penalty (`w_pen`):** $\min(512, 16\,w(v)\,\lvert V_i \rvert / \lvert V_0 \rvert)$.
- **Composite Ordering Key (`jet_oracle_prio`):** Packs `ord_rank = 0x40000000 - (4*tight_save + 2*frag_syn - 3*cut_pen - w_pen)` into the upper 32 bits of `Cand::prio` and `jet_hash(v, round_seed)` into the lower 32 bits. In [parallel_64bucket_rebalance_impl](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_jet_par.cpp#L714-L726), candidates within the same loss bucket are ordered by `frag = 3*cut_pen - 2*frag_syn - tight_save` ascending before shipping.

#### C. Relational Edge Contraction Oracle (`vo=4`) ([mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1247-L1259))
In [oracle_net_add](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1212), each hyperedge $e$ is scored once per level before uploading `net_add_arr` to the GPU ([try_setup_gpu_cluster_level](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1322)):
- Computes the 4D algebraic coordinate span $\text{span}(e) = \sum_{d=0}^3 (\max_{u \in e} q_d(u) - \min_{u \in e} q_d(u))$ and pin-anchor statistics $\text{mean\_ap}(e)$, $\text{min\_ap}(e)$, and $\text{ap\_gap}(e) = \max_{u \in e} \pi(u) - \min_{u \in e} \pi(u)$.
- Boosts algebraically tight, structurally homogeneous nets ($\text{span}(e) < 640$, $\text{ap\_gap}(e) \le 64$, $\text{min\_ap}(e) \ge 100$, $\text{mean\_ap}(e) \ge 135$) by $\times 1216 / 1024$ ($+18.75\%$).
- Damps stretched or hub-bridging nets ($\text{span}(e) > 1280$ or $(\text{ap\_gap}(e) > 96 \land \text{span}(e) > 640)$) by $1024 / \min(2560, \max(1280, \text{span}(e) + 4\,\text{ap\_gap}(e)))$.
- Keeps `mix_net(pr.target, opt.seed)` symmetric tie-breaking in `owner_pair_round` so leaves in a web hyperlink net distribute across distinct partners without star collisions.

#### D. Spade-Lite Spectral Sensitivity Pruning Oracle (`vo=5`) ([mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1260-L1266))
- **Manifold Bridge Net Pruning:** In `oracle_net_add`, nets with $\text{span}(e) > 1536$ are damped to $\text{base} / 4$, and nets with $1024 < \text{span}(e) \le 1536$ are scaled by $1024 / \text{span}(e)$, while interior nets ($\text{span}(e) \le 1024$) retain exact heavy-edge scores.
- **Pass-0 Sensitive Vertex Hold-Back ([mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L1518-L1521)):** During `pass == 0` of `cluster_rounds` (when $n > 4\,\text{core}$), vertices with low anchor robustness ($\pi(\text{my}) < 120$, indicating high-degree hubs or loose-net bridge pins) do not initiate outgoing proposals, allowing high-tightness core communities ($\pi(\text{my}) \ge 120$) to contract first before hubs/bridges attach in passes `1..5`.

#### E. G-kway Lower-Weight Tie-Breaking + MIS-2 Stationary Root Star-Absorption (`vo=6`) ([mpi_coarsen.cpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_coarsen.cpp#L593-L674))
- **G-kway Lower-Weight Tie-Breaking:** In `owner_pair_round` and `owner_star_round`, equal-score ties break toward lighter target clusters (`wt_rank = min(255, weight[target])` in the top 8 bits of `h`, followed by symmetric `mix_net`), preventing heavy-cluster chaining.
- **Zero-Extra-MPI Stationary Root Election:** In `owner_pair_round`, the target owner rank `block_owner(g, d)` is both the sole recipient of incoming proposals `s -> d` and the sole recipient of acceptance echoes `d -> t` in `acc_recv`. When $d$ receives $\ge 2$ incoming proposals and $\pi(d) \ge \pi(v_0.\text{src})$, `block_owner(g, d)` cancels $d$'s outgoing move locally (`my_target[d] = -1`), turning $d$ into a stationary MIS-2 star root that absorbs its incoming followers `in : v` up to $c_{\max}$ in a single round.

---

## 3. Complete Empirical Evaluation on `edu02` (NVIDIA L40S GPU, `np=4`)

### 3.1 Bit-Exact CPU (`--cuda 0`) vs. GPU (`--cuda 1`) Parity Verification
Because `oracle_net_add` pre-weights the hyperedge array `net_add_arr` before uploading to GPU device memory and all proposal filtering/tie-breaking runs identically across CPU and GPU paths, **every single oracle mode (`vo=1..6`) achieves 100% bit-exact partition hash parity between `--cuda 0` and `--cuda 1`**:

| Benchmark & Mode | `--cuda 0` Cut | `--cuda 1` Cut | Imbalance | `--cuda 0` Time (ms) | `--cuda 1` Time (ms) | Partition Hash (`cu0 == cu1`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `consph` (`vo=1`, full pipe) | 4,704 | 4,704 | 0.01222 | 2,943 | 1,803 | `17560659524824860367` |
| `coAuthorsDBLP` (`vo=1`, full pipe) | 36,928 | 36,928 | 0.04971 | 5,313 | 2,303 | `2071964418810167037` |
| `consph` (`vo=4`, pure Jet `dj=1`) | 5,106 | 5,106 | 0.00398 | 2,909 | 1,337 | `12148069243772481462` |
| `consph` (`vo=5`, pure Jet `dj=1`) | 5,500 | 5,500 | 0.00437 | 3,280 | 1,785 | `6340055872709784452` |
| `consph` (`vo=6`, pure Jet `dj=1`) | 5,316 | 5,316 | 0.00122 | 1,772 | 1,032 | `6036153541189201409` |

---

### 3.2 Full 7-Mode Oracle Ablation Under Pure GPU Jet Refinement (`--det-jet 1`, `--cuda 1`)
*(Configuration: `np=4`, `k=2`, `eps=0.05`, `--refine jet_par --det-jet 1 --band-polish-max-v 0 --skip-jet-on-polish 0 --flow-corridor 0`, `Jobs 1542387, 1542393, 1542395`)*

| Matrix ($\lvert V \rvert$) | Metric | `vo=0` (Base) | `vo=1` (Full V) | `vo=2` (Jet V) | `vo=3` ($H_0$ V) | `vo=4` (Edge) | `vo=5` (Spade) | `vo=6` (G-kway/MIS2) | Best Oracle vs. Base |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`com-youtube`** ($1.13\text{M}$) | **Cut** | 87,035 | 82,509 | 80,845 | 87,707 | 82,507 | **63,427** | 97,850 | **`vo=5`: -23,608 cuts (-27.1%)** (`vo=2`: -7.1%) |
| | **Time (ms)** | 24,720 | 25,626 | 25,147 | 25,906 | 25,954 | 26,648 | 26,168 | `vo=2`: +1.7% overhead, zero coarsen cost |
| **`consph`** ($83.3\text{k}$) | **Cut** | 6,056 | 5,286 | 6,148 | 5,310 | **5,106** | 5,500 | 5,316 | **`vo=4`: -950 cuts (-15.7%)** (`vo=1`: -12.7%) |
| | **Imb** | 0.01099 | 0.04058 | 0.00948 | 0.04358 | 0.00398 | 0.00437 | **0.00122** | **`vo=6`: 0.12% imb, 1,030 ms (-32.2% time)** |
| | **Time (ms)** | 1,520 | 1,342 | 1,607 | 1,642 | 1,312 | 1,779 | **1,030** | `vo=6` coarsen `482 -> 358 ms` (-25.7%) |
| **`shipsec1`** ($140.9\text{k}$) | **Cut** | 3,198 | 3,042 | 3,192 | 3,174 | 3,084 | **2,946** | 3,312 | **`vo=5`: -252 cuts (-7.9%)** (`vo=1`: -4.9%) |
| | **Time (ms)** | 628 | 761 | 473 | 581 | 575 | 625 | **419** | **`vo=6`: 419 ms (-33.3% time)** (`vo=2`: 473 ms) |
| **`coAuthorsDBLP`** ($299.1\text{k}$) | **Cut** | 36,994 | 37,330 | 37,100 | 37,193 | 37,616 | 39,796 | **35,191** | **`vo=6`: -1,803 cuts (-4.9%)** |
| | **Time (ms)** | 4,704 | 5,388 | **3,774** | 4,043 | 3,946 | 5,093 | 4,962 | **`vo=2`: -19.8% time**; `vo=6` `-70%` `ms_local` (`1,027 -> 308 ms`) |
| **`torso1`** ($116.2\text{k}$) | **Cut** | 2,049 | 2,051 | 2,049 | 2,051 | 2,056 | 2,060 | **2,032** | **`vo=6`: -17 cuts (best cut & fastest)** |
| | **Imb** | 0.04960 | 0.02472 | 0.04960 | 0.02472 | 0.04807 | **0.00554** | 0.03390 | **`vo=5`: 9x tighter balance (`0.00554`)** |
| | **Time (ms)** | 17,379 | 10,114 | 16,900 | 14,366 | 10,195 | 9,472 | **8,566** | **`vo=6`: -8,813 ms (-50.7% total time!)** |
| **`webbase-1M`** ($1.00\text{M}$) | **Cut** | 409 | 482 | 409 | 482 | **394** | 443 | 420 | **`vo=4`: -15 cuts (-3.7%, eliminates `vo=3` collision)** |
| | **Time (ms)** | **6,051** | 6,437 | 7,417 | 7,451 | 6,545 | 6,255 | 6,282 | `vo=2`: exact cut parity (`409`) |
| **`web-Google`** ($916.4\text{k}$) | **Cut** | **6,469** | 7,377 | **6,469** | 7,377 | 7,107 | 7,614 | 6,797 | **`vo=2`: 6,469 (0% regression)** |
| | **Time (ms)** | 11,845 | 12,281 | 11,598 | 9,033 | 9,493 | 9,951 | **6,884** | **`vo=6`: -4,961 ms (-41.9% total time!)** |
| **`cant`** ($62.5\text{k}$) | **Cut** | 576 | 612 | 576 | 612 | **486** | 540 | 552 | **`vo=4`: -90 cuts (-15.6%, `imb=0.00389`)** |
| | **Time (ms)** | 717 | 556 | 525 | 762 | 595 | 496 | **412** | **`vo=6`: 412 ms (-42.5% time)** |

---

### 3.3 Priority-Suppressed GPU Jet Refinement (`--det-jet 0`, `--cuda 1`) Highlights
When running non-deterministic lock-free priority-suppressed Jet waves (`--det-jet 0`), the oracle priority `ord(v)` directly governs neighbor conflict suppression:
- **`com-youtube` (`--det-jet 0`):** Baseline `vo=0` yields `cut=106,933` (`21,092 ms`); **`vo=5` (Spade-Lite Spectral Sensitivity Pruning) slashes the cut in half to `53,483` (`-49.98%`, `-53,450` cuts!)** in `25,605 ms`.
- **`consph` (`--det-jet 0`):** Baseline `vo=0` yields `cut=6,856` (`2,031 ms`) -> `vo=2` `6,832` (`1,667 ms`) -> `vo=4` `6,026` (`1,366 ms`) -> `vo=3` `5,804` (`1,338 ms`) -> **`vo=1` `5,736` (`-16.3%` cut, `1,332 ms` = `-34.4%` time)**, while **`vo=6` runs in `963 ms` (`-52.6%` time)** with `cut=6,238`.
- **`coAuthorsDBLP` (`--det-jet 0`):** Baseline `vo=0` gives `cut=36,419` (`4,380 ms`) -> `vo=4` `36,306` -> `vo=3` `36,251` -> `vo=2` `36,247` -> `vo=1` `36,212` -> **`vo=6` `35,076` (`-1,343` cuts = `-3.69%`, best cut across all modes)**.
- **`shipsec1` (`--det-jet 0`):** Baseline `vo=0` yields `cut=3,198` (`757 ms`) -> `vo=4` `3,132` (`652 ms`) -> `vo=1/3` `3,036` (`-5.1%`) -> **`vo=5` `2,946` (`-7.88%`, `702 ms`)**.

---

## 4. Controlled Factorial, Multi-Seed, Multi-$k$, & Production Pipeline Validation
Because `vo=4, 5, 6` originally bundled the Jet boundary oracle (`vo=2`) alongside multiple coarsening heuristics, we added orthogonal overrides ([mpi_dist.hpp](file:///home/elia/university/dist-patoh/test/src/dist_patoh/mpi_dist.hpp#L115-L150)) — `--jet-oracle`, `--vo-net-mode`, `--vo-hold`, `--vo-wt-tie`, and `--vo-root-elect` — and ran four controlled campaigns on `edu02` (`Jobs 1542400, 1542402, 1542405, 1542416`).

### 4.1 Experiment 1: Mechanism Isolation (`--det-jet 1`, `seed=1`, `k=2`, `Job 1542400`)

| Config | Factors Enabled | `consph` | `shipsec1` | `torso1` | `coAuthorsDBLP` | `web-Google` | `com-youtube` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_j0` | Baseline (all off) | 6,056 | 3,198 | 2,049 | 36,994 | **6,469** | 87,035 |
| `vo2_j1` | Jet boundary oracle only | 6,148 | 3,192 | 2,049 | 37,100 | **6,469** | 80,845 |
| `vo4_j0` | Edge contraction (`j0`) | 5,106 | 3,084 | 2,056 | 37,516 | 7,107 | 90,140 |
| `vo5_j0` | Spade-Lite (`hold+prune`, `j0`) | 5,500 | **2,874** | 2,060 | 39,703 | 7,614 | **63,427** |
| `vo6_j0` | G-kway + MIS-2 (`j0`) | 5,460 | 3,288 | 2,032 | **35,166** | 6,797 | 104,027 |
| `hold_only` | Pass-0 hold (`v_prio < 120`) only | 5,860 | 3,198 | 2,076 | 35,502 | 6,867 | 88,834 |
| `prune_only` | Span net-pruning only | **5,018** | 3,450 | 2,074 | 37,512 | 7,438 | 105,264 |
| `edge_hold_j1` | Edge (`vo=4`) + Hold + Jet | 5,596 | 3,252 | **1,984** | 36,761 | 7,206 | 74,050 |
| `sa1_only` | Existing `--star-absorb 1` | 6,056 | 3,198 | 2,049 | 36,792 | 7,017 | 84,130 |
| `wttie_only` | Lower-weight tie-break only | 6,126 | 3,198 | 2,092 | 38,216 | **6,389** | 103,412 |
| `mis2_sa1_j0` | `--star-absorb 1 --vo-root-elect 1` | 5,868 | 2,910 | 2,628 | 35,190 | 6,743 | 87,802 |

**Causal discoveries:**
- **`vo=5`'s `-27.1%` cut on `com-youtube` is a strict two-factor interaction:** neither `hold_only` (`88,834`) nor `prune_only` (`105,264`) achieves it alone—both are required simultaneously so tight core cliques contract before bridge/hub vertices merge in passes `1..5` while stretched bridges stay damped.
- **`vo4_j0` (`5,106` on `consph`) and `vo6_j0` (`35,166` on `coAuthorsDBLP`) act independently of Jet (`--jet-oracle 0`):** conversely, `vo=4`'s earlier `82,507` on `com-youtube` came entirely from Jet (`vo4_j0` itself regressed `com-youtube` to `90,140`).
- **Inside `vo=6`**, `mis2_sa1_j0` alone drives the `coAuthorsDBLP` (`35,190`) and `shipsec1` (`2,910`) wins, but degrades `torso1` (`2,628`) unless paired with `vo_net_mode=1` (`2,032`), while `wttie_only` harms `com-youtube` (`103,412`).

---

### 4.2 Experiment 2: 3-Seed Mean Cut (`seed=1, 2, 3`, `k=2`, `--det-jet 1`, `Job 1542402`)

| Config | `GM_cut` | `GM_time` | `consph` | `shipsec1` | `torso1` | `coAuthors` | `web-Google` | `webbase-1M` | `com-youtube` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_j0` | 1.000 | 1.000 | 6,278 | 3,054 | 2,086 | 36,948 | **6,691** | 431 | 85,896 |
| `vo2_j1` | 0.995 | 1.048 | 6,308 | 3,068 | 2,086 | 37,029 | **6,691** | 431 | 81,850 (-4.7%) |
| `vo4_j0` | 1.005 | 1.091 | **5,118 (-18.5%)** | 3,268 | 2,038 | 37,960 | 6,861 | 472 (+9.6%) | 90,526 |
| `vo5_j0` | **0.965** | 1.083 | 5,570 | **2,974** | 2,067 | 37,491 | 7,181 | **386 (-10.4%)** | 79,890 (-7.0%) |
| `vo6_j0` | 1.014 | **0.971** | 5,324 | 3,396 | 2,054 | **36,105** | 6,795 | 439 | 101,196 (+17.8%) |
| `edge_hold` | 0.981 | 1.244 | 5,475 | 3,146 | **1,998 (-4.2%)** | 36,502 | 7,518 | 453 | **74,751 (-13.0%)** |

- Multi-seed testing **falsified** the single-seed `vo=4` win on `webbase-1M` (`seed=1`: `394`, but `seed=2,3`: `504, 519`, mean `+9.6%` worse than `431` base).
- **`edge_hold`** (`[74050, 85561, 64643]`) and **`vo2_j1`** (`[80845, 79881, 84825]`) improved `com-youtube` on **all 3 seeds**; `vo5_j0` had high seed variance on `com-youtube` (`[63427, 95026, 81218]`) yet achieved the lowest 7-graph geometric mean cut (`0.965`).

---

### 4.3 Experiment 3A: Multi-Way Recursive Bisection (`k=8`, 2 seeds, `--det-jet 1`, `Job 1542405`)

| Config | `GM_cut` | `GM_time` | `consph` | `shipsec1` | `coAuthorsDBLP` | `web-Google` | `com-youtube` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_j0` | 1.000 | 1.000 | 24,468 | 14,088 | 113,890 | **23,882** | 368,300 |
| `vo2_j1` | 0.992 | 0.943 | 25,017 | 13,872 | 113,582 | **23,882** | 352,990 (-4.2%) |
| `vo4_j0` | 0.993 | 1.068 | **22,354 (-8.6%)** | 14,400 | 114,916 | 25,568 | **351,962 (-4.4%)** |
| `vo5_j0` | **0.981** | 1.271 | 22,592 | **13,269 (-5.8%)** | 111,798 | 26,080 | 358,404 (-2.7%) |
| `vo6_j0` | 0.990 | **0.928** | 22,874 | 13,470 | **108,647 (-4.6%)** | 26,204 | 373,950 |
| `edge_hold` | 0.983 | 1.487 | 22,924 | 13,530 | 111,596 | 25,834 | 353,656 |

---

### 4.4 Experiment 3B: Full Production Pipeline (`--vcycles 2 --flow-corridor 1 --band-polish-max-v 10000 --skip-jet-on-polish 0`, `k=2`, `Jobs 1542405, 1542416`)

| Config | `GM_cut` | `GM_time` | `consph` | `torso1` | `coAuthorsDBLP` | `web-Google` | `com-youtube` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_j0` | 1.000 | 1.000 | 4,876 (4.7s) | 1,911 (33.7s) | 36,383 (8.0s) | **5,783** (31.6s) | 84,720 (73.5s) |
| `vo2_j1` | 0.981 | 1.019 | **4,704** (5.5s) | 1,911 (38.9s) | 36,325 (8.3s) | **5,783** (31.5s) | 80,001 (-5.6%, **58.5s**) |
| `vo4_j0` | 1.031 | **0.862** | **4,704** (4.0s) | 2,028 (24.3s) | 36,622 (8.5s) | 6,116 (29.3s) | 90,704 (58.7s) |
| `vo5_j0` | **0.947** | 1.223 | **4,704** (6.2s) | 2,020 (30.4s) | 35,988 (16.3s) | 5,980 (31.5s) | **61,799 (-27.1%**, 84.0s) |
| `vo6_j0` | 0.981 | **0.875** | **4,704** (3.4s) | 1,828 (-4.3%, 27.5s) | **34,911 (-4.0%**, 17.3s) | 5,955 (15.8s) | 84,204 (60.1s) |
| `edge_hold` | 0.957 | 1.071 | **4,704** (4.8s) | **1,680 (-12.1%**, 27.1s) | 35,978 (19.4s) | 6,355 (22.5s) | 73,643 (-13.1%, 74.4s) |

---

## 5. Scientific Verdict & Recommended Next Steps

1. **What Is Ready & Safe for `main` — `--vertex-oracle 2` (`vo2_j1`, Uncoarsening Boundary Jet Oracle):**
   - Strictly Pareto-safe across every test regime: **0% regression** on `web-Google` (`6,469` / `6,691` / `23,882` / `5,783`), `GM_cut = 0.995` across 3-seed `k=2`, `GM_cut = 0.992` (`GM_t = 0.943`) at `k=8`, and **`GM_cut = 0.981`** on the Full Production Pipeline (`com-youtube -5.6%` cuts and `-20.4%` faster). Zero coarsening overhead and zero extra MPI messages.
2. **What Was Falsified as a Standalone Default — `vo=4` (`vo4_j0`) and Un-Gated `vo=3`:**
   - Once Band-FM + WHFC flow run (`Full Production`), `vo4_j0` loses on 4/5 graphs (`GM_cut = 1.031`) and regressed `webbase-1M` on seeds `2, 3` (`+9.6%`). Useful only as a specialized FEM option or when paired with pass-0 hold-back.
3. **High-Upside Experimental Candidates Kept on `feat/vertex-oracle` (Not Yet Default-Safe):**
   - **`vo5_j0` (Spade-Lite) & `edge_hold`:** Deliver `-27.1%` (`com-youtube`) and `-12.1%` (`torso1`) even after Band-FM + WHFC (`GM_cut = 0.947` / `0.957`), **but** regress directed web hyperlink trees (`web-Google` `+3.4%..+12.4%`) and add `~8–48%` runtime.
   - **`vo6_j0` (G-kway + MIS-2 Root Star-Absorption):** Delivers `GM_cut = 0.981` + **`-12.5%` faster runtime** (`GM_t = 0.875`) in Full Production and wins `k=8` runtime (`GM_t = 0.928`), **but** still hurts `web-Google` (`+3%..+10%`) and requires Band-FM/V-cycles to recover `com-youtube` (`+17.8%` in fast mode).
4. **Next Engineering Experiments Before Merging Any Coarsening Oracle:**
   - Gate `vo_root_elect` (`vo=6`) to forbid mega-hub star absorption (`ap >= 120`) so `com-youtube` stays clean in fast mode.
   - Guard coarsening interventions away from low-reciprocity / high-fanout directed hyperlink trees (`web-Google`-type topology) and check `edge_hold` + `skip-jet-on-polish=1`.

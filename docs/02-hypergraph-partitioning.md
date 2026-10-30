# Hypergraph partitioning (PaToH, KaHyPar, Zoltan, Parkway)

Plain-English guide to multilevel hypergraph bisection and how the tools differ. Algorithms and proofs stay in the manuals / papers; this file is for intuition.

## The problem

A **hypergraph** $H=(V,E)$ has vertices and **nets** (hyperedges). A net can touch many vertices (unlike a graph edge of size 2).

**Goal:** split $V$ into $k$ parts of roughly equal weight so few nets cross parts (**balance** + **small cut**). For $k>2$, tools usually **bisect recursively** (split in two, then split each half), tightening the imbalance budget so the final $k$ parts still fit $\varepsilon$.

A net is **cut** if its pins sit in more than one part. Two common scores (unit net costs):

- **Cut-net:** count of cut nets.
- **Connectivity:** $\sum_e (\lambda_e - 1)$, where $\lambda_e$ is how many parts net $e$ touches.

In a **bisection** every cut net touches exactly two parts, so the two scores agree. They diverge for $k>2$.

**Gain** of moving a vertex = how much the cut would shrink if that vertex changed part *now*.

## Multilevel idea (all three tools)

Direct partitioning of a huge hypergraph is expensive and gets stuck. Multilevel works on a tower of smaller copies:

```mermaid
flowchart TB
  H0[H0 fine] --> H1[H1] --> Hm[Hm tiny]
  Hm --> Init[Initial bipartition]
  Init --> Um[Project + refine]
  Um --> U1[Project + refine]
  U1 --> U0[Partition on H0]
```

1. **Coarsen** — merge similar vertices until the problem is small.
2. **Initial partition** — bisect the tiny hypergraph (cheap; try many starts).
3. **Uncoarsen + refine** — undo merges level by level; at each level, improve with Fiduccia–Mattheyses-style moves and **rollback** to the best prefix of a pass.

## PaToH (serial, few-level)

Source of truth: `patoh_manual.pdf` §3.

| Phase | What happens |
|---|---|
| Coarsen | Many clusters per level (matching pairs, or agglomerative larger groups). Prefer neighbours that share many / small nets. |
| Init | **GHG:** grow Part 1 from a seed by always taking the max-gain neighbour; stop at balance. Several seeds; keep best. |
| Refine | **Boundary FM:** only vertices on cut nets; typically overloaded → underloaded; allow temporary bad moves; keep best prefix and roll back. |

**One sentence:** merge many vertices per level, bisect the tiny graph by growing from seeds, then improve the whole boundary with FM + rollback.

## KaHyPar (n-level)

Source: Schlag et al. (KaHyPar n-level recursive bisection).

| Phase | What happens |
|---|---|
| Coarsen | Contract **one best pair** at a time → almost $n$ levels. |
| Init | Large portfolio of starters (GHG variants, label propagation, …); keep best. |
| Refine | **Localized FM:** after undoing one pair, start search only at those vertices and expand. |

**One sentence:** extreme hierarchy paid for by tiny, local refinement after every uncontract.

## Zoltan PHG (parallel MPI)

Built-in Parallel Hypergraph partitioner (not the optional PaToH wrapper). Same three multilevel boxes, plus:

- **2D pin layout** on a $p_x \times p_y$ processor grid: each rank owns a rectangle of the net×vertex incidence matrix. Collectives stay on rows/columns ($\sim\sqrt{p}$ partners).
- **Parallel matching** (often the slow phase): heavy-connectivity / agglomerative variants with row+column rounds.
- **Approximate parallel FM:** movers update gains from **local** pin data — not exact serial FM.

**One sentence:** multilevel PaToH-style recipe scaled with 2D ownership and approximate refinement.

After a recursive cut, PHG often **splits the processor set** so each half works on one side in parallel.

## Parkway (parallel MPI)

Distributed-memory multilevel $k$-way hypergraph partitioner (Trifunovic, 2004). Same multilevel skeleton, but with an explicitly distributed data structure:

- **Parallel first-choice coarsening:** each rank matches its local vertices and resolves cross-rank match requests with point-to-point messages.
- **Distributed initial partitioning:** the coarsest hypergraph is partitioned by a serial recursive-bisection controller; the resulting labels are projected back through the hierarchy.
- **Parallel refinement:** greedy $k$-way refinement with local gain updates; optional V-cycle refinement when the number of parts is divisible by the number of ranks.
- **Input:** Parkway's own binary hypergraph format, pre-split into one file per MPI rank (`-form 9 -np p`).

**One sentence:** a fully distributed multilevel partitioner that trades some serial quality for MPI scalability, which makes it the closest distributed counterpart to Zoltan PHG in our comparison.

## Side-by-side

| | PaToH | KaHyPar | Zoltan PHG | Parkway |
|---|---|---|---|---|
| Target | Serial quality / speed | Serial quality ceiling | Distributed MPI | Distributed MPI |
| Levels | Few ($\sim\log n$) | Almost $n$ | Few, parallel | Few, parallel |
| Coarsen | Many merges / level | One pair / level | Parallel matching | Parallel first-choice matching |
| Refine | Full-boundary BFM | Localized FM | Approx parallel FM | Greedy $k$-way / V-cycle |
| Layout | Single memory | Single memory | 2D pins | Distributed local hypergraphs |

Shared FM DNA: gain = cut decrease; allow some bad moves in a pass; rollback to best balanced prefix; stop when a pass no longer helps.

## Tension with SpMM blocking

Min cut / connectivity $\neq$ max fixed-size **block density**. A PaToH or METIS order can still be a strong SpMM *baseline* if you report density as a separate score — do not claim it optimises tiles. See [01-spmm-reordering.md](01-spmm-reordering.md).

## Sources

| Tool | Where |
|---|---|
| PaToH | `patoh_manual.pdf` §2–3 |
| KaHyPar | arXiv:1511.03137 |
| Zoltan PHG | Devine et al., IPDPS 2006; Zoltan `PHG_*` docs |

Older long drafts: `notes/archive/`.

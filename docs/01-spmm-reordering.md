# SpMM reordering and blocking

Plain-English guide: why we reorder sparse matrices for GPU SpMM, what to measure, and which families help. Detail and citations live in Chapter 4 of the Input-awareness thesis and the archived notes.

## The problem

SpMM multiplies a sparse matrix $A$ by a dense matrix with many columns. On NVIDIA GPUs, **Tensor Cores (MMA)** run fixed-size dense products (often $32\times32$). Sparse kernels that use them pack nonzeros into those tiles, **pad empties with zeros**, and pay for every empty cell.

So the useful question is not “how close are nonzeros to the diagonal?” (classical SpMV bandwidth). It is: **how full are the tiles that actually contain work?** That fill ratio is **block density**. Chapter 4’s claim is SpMM-only: a single dense vector does not feed MMA the same way.

```mermaid
flowchart LR
  A[Sparse matrix A] --> R[Reorder rows / cols]
  R --> T[Fixed tiles e.g. 32x32]
  T --> P[Pad empties]
  P --> M[MMA / Tensor Core]
```

Three practical questions: which reorderings raise density, does that track SpMM speedup, and is a cheaper **row-only** permutation enough?

## Classical metrics vs block density

Older work packs nonzeros toward the diagonal (or reduces fill-in in factorisation). Almost all of these problems are NP-hard; practice uses heuristics.

| Metric | Intuition | Role for MMA SpMM |
|---|---|---|
| Bandwidth | Farthest nonzero from the diagonal | Secondary locality signal |
| Profile / envelope | Sum of per-row bandwidths | Secondary |
| Average bandwidth | Mean $|i-j|$ over nonzeros | Uniformity; use with bandwidth |
| Fill-in | Extra nonzeros in factorisation | AMD family; not a tile objective |
| **Block density** $\delta_W$ | Fraction of real nonzeros inside nonempty $W\times W$ tiles | **Primary** for tiled / MMA kernels |

**Block count** $B_W$ = number of nonempty tiles. Raising $\delta_W$ is exactly cutting $B_W$ for fixed $A$ and $W$. Optimal packing by permutation is NP-hard (reduction from Minimum Bisection). Heuristics + measurement are the honest path.

Bandwidth and profile still matter for CSR-style locality. Once the kernel tiles, Chapter 4’s Random Forest ranking puts **block density** first as a predictor of relative speedup.

## Reordering families (short)

- **RCM / AMD** — classical solver orderings; often raise $32\times32$ density via diagonal packing.
- **Rabbit** — community / cache locality; packs community blocks rather than a thin band.
- **METIS / PaToH** — partition for **edge-cut** or **hypergraph cut**, then sort by part ID. Score $\delta$ afterward; cut $\neq$ density.
- **SlashBurn** — recursive hub extraction for power-law “jellyfish” graphs; great for fewer nonempty tiles in MapReduce PageRank, usually **hurts** fixed MMA density on Chapter 4’s suite.
- **Degree / Gray / Random** — cheap or negative controls; often hurt fixed-tile occupancy.

SlashBurn’s design rule (shatter hubs, not cut communities) does not automatically transfer to Tensor-Core SpMM.

## What Chapter 4 found (one page)

- **Density → speedup:** on cuSPARSE-BSR $32\times32$, almost proportional (Pearson $r_{\log}\approx0.98$). Other kernels still correlate, with smaller elasticity (same density gain buys less).
- **Who helps:** RCM, AMD, Rabbit tend to raise density and time; Gray, Degree, SlashBurn, Random usually do not.
- **Row-only** captures most of the SpMM gain vs full row-and-column permutation — default cheap experimental scope.
- **Speedups exclude reorder cost.** Amortized (many SpMMs on a fixed pattern) and one-shot tables are different claims.

## Eval rules for this thesis

1. If the kernel tiles, primary structural score is $\delta_W$ (and $B_W$). Report bandwidth/profile as secondary.
2. If the method optimises cut (METIS, PaToH), say so and still score $\delta$ afterward.
3. Always label **amortized vs non-amortized**. Cheap orderings may amortize in ~5 kernel runs; heavy partitioners often need $20$–$100+$ (SC’25).
4. Reordering and clustering may **not compose** — report each alone and combined (Islam et al., SC’25).
5. No method wins everywhere. Prefer a per-matrix (or class) table over a single geomean.
6. For SpMV locality vs balance probes: 2D equal-nnz ≈ locality detector; 1D reacts to both (Trotter et al.).

**Locked baseline list (confirm with supervisor):** RCM, METIS (cut, score $\delta$), cuSPARSE kernel path, Rabbit if in scope, Degree / Gray / Random as controls. Add PaToH only on explicit ask (CPU-only, objective mismatch with $\delta$).

## Sources

| Material | Path |
|---|---|
| Input-awareness PhD, Ch. 4 | `papers/_PhD_Thesis__Input_awareness_and_data_reorganization (10)-1.pdf` |
| Bandwidth survey | `papers/Scai4AnaleUVT.pdf` |
| SlashBurn | `papers/SlashBurn_Graph_Compression_and_Mining_beyond_Caveman_Communities.pdf` |
| SC’25 SpGEMM reorder+cluster | `papers/3712285.3759885.pdf` |
| Multicore SpMV reorder | `papers/3581784.3607046.pdf` |

Older long drafts: `notes/archive/`.

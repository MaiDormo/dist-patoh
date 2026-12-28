# `FRESHPart-lite` Coarsest Solver Study (256 Runs) & Removal Rationale

> **Status:** `FRESHPart-lite` (`src/gpu/device_coarsest_bipartite.cu`) was **removed in commit `5ca1619`** (2026-12-28) after the expanded adaptive V-cycle ablation below showed that it loses more often than it wins (`6/29/11` W/T/L) while adding `+36.7%` coarsest initialization time (`+1.9%` total runtime). The pre-removal implementation is preserved in git history at commit **`51567f6`** for exact reproduction.

This report documents the full two-part empirical evaluation (`164` fixed-cycle runs + `92` adaptive-cycle runs = **`256` total runs**, `0` errors) on `isarco01` (`4x NVIDIA H200 NVL`, `OMP_NUM_THREADS=1`, `NCCL_IB_DISABLE=1`, `NCCL_NET_GDR_DISABLE=1`, $\varepsilon = 0.05$) that led to keeping `8D` initially under fixed 2-cycle testing and subsequently removing it once adaptive V-cycles were tested rigorously.

- **Part 1 raw data (fixed `--vcycles 2`, 2026-12-24, commit `60762a0`):** [`docs/data/freshpart_ab_2026-12-24.jsonl`](../data/freshpart_ab_2026-12-24.jsonl) (`164` runs)
- **Part 2 raw data (adaptive `--vcycles 12`, 2026-12-28, commit `8fcff48`):** [`docs/data/fresh_adaptive_ab_2026-12-28.txt`](../data/fresh_adaptive_ab_2026-12-28.txt) (`92` runs / `46` paired `ON`/`OFF` runs)
- **Plotting script:** [`scripts/analysis/plot_freshpart_ablation.py`](../../scripts/analysis/plot_freshpart_ablation.py)

---

## Executive Summary: Fixed vs. Adaptive V-Cycles

| Metric (`ON` vs. `OFF`, `8D` / `32` projections) | Part 1: Fixed `--vcycles 2` (`60762a0`) | Part 2: Adaptive `--vcycles 12` (`8fcff48`) |
|---|---:|---:|
| Paired runs (`ON` vs. `OFF`) | `33` (`27` active, `6` bypassed) | `46` (all active across `10` graphs) |
| Win / Tie / Loss (`ON` better / tie / `OFF` better) | `5 / 25 / 3` | **`6 / 29 / 11`** |
| Cut / `km1` geomean (`ON / OFF`, all active) | `0.9815×` (`-1.85%`) | **`0.9955×` (`-0.45%`)** |
| Cut / `km1` geomean (excl. `com-Youtube s=3`) | `0.9998×` (`-0.02%`) | **`1.0070×` (`+0.70%` worse)** |
| `ms_init` geomean (`ON / OFF`) | `1.27×` (`+27%`) | **`1.367×` (`+36.7%`)** |
| `ms_total` geomean (`ON / OFF`) | `1.026×` (`+2.6%`) | **`1.019×` (`+1.9%`)** |

**Decision:** Remove `FRESHPart-lite` completely (`-1,035` lines in `5ca1619`), keeping the batched GPU coarsest solver focused on multi-start 1D Spectral (`spec`, Dipole + Fiedler) + Greedy Graph Growing (`gggp`) + Hamming-diverse top-$K$ deep FM/2-opt polish.

![FRESHPart-lite under adaptive V-cycles](../figures/freshpart_adaptive_ab.png)

---

## Part 1: Fixed `--vcycles 2` Dimension Sweep & Winner Attribution (`164` Runs)

Measured on 2026-12-24 starting from commit `60762a0`. Isolated builds in `/tmp/fresh_ab/` patched only `device_coarsest_{internal.cuh,gpu.cu,bipartite.cu,polish.cu}`; `8D` matched stock `eval_gpu` bit-for-bit on `web-Google` (`k=2, seed=1`: `cut=5682`, `part_hash=78d636838ec192b3`).

- Command: `mpirun --oversubscribe -np 4 eval_<cfg> --mtx <path> --k <k> --eps 0.05 --vcycles 2 --seed <s>`
- Configs: `OFF` (`use_freshpart = false`), `4D` (`kFreshDim=4`, `32` projections), `8D` (`kFreshDim=8`, `32` projections), `16D` (`kFreshDim=16`, `32` projections), and `32D_64` (`kFreshDim=32`, `64` projections).
- Graphs: `com-DBLP`, `com-Youtube`, `web-Google` (`k=2` seeds 1-3, `k=16` seeds 1-2), `as-Skitter`, `cit-Patents`, `sx-stackoverflow`, `soc-LiveJournal1`, `delaunay_n23`, `nlpkkt120`, `rgg_n_2_22_s0` (all `k=2`, seeds 1-3), plus `sk-2005` (`k=2`, seed 1 on `OFF`, `4D`, `8D`, `16D`).

![FRESHPart-lite ablation overview](../figures/freshpart_ablation.png)

![FRESHPart-lite per-graph winner breakdown and ms_init overhead heatmap](../figures/freshpart_per_graph.png)

### Who won the coarsest solve (`8D`, 55 active solves)

| Candidate family | Final winner | Best pre-polish (incl. ties) | Best post-polish (incl. ties) | Deep-polish slots (of 348) |
|---|---:|---:|---:|---:|
| `spec` (1D spectral) | 26 (47.3%) | 25 | 27 | 141 (40.5%) |
| `gggp` (greedy growing) | 13 (23.6%) | 20 | 18 | 122 (35.1%) |
| `fr1` (Stage 1: base + geo feedback) | 9 (16.4%) | 12 | 10 | 39 (11.2%) |
| `fr2` (Stage 2: search feedback) | 7 (12.7%) | 12 | 8 | 46 (13.2%) |
| Combined `fr1 + fr2` | 16 (29.1%) | - | - | 85 (24.4%) |

On `sk-2005` (`seed=1`, `n=757`, `m=229,217`, `2.61M` pins), `spec` won and all four tested configs produced the exact same final cut (`31,209`).

**Bypass root cause (resolved later):** `sx-stackoverflow` and `soc-LiveJournal1` logged `0` calls to `solve_coarsest_batched_gpu` and had identical `ms_init` across all configs because `device_can_replicate_coarsest` (`src/gpu/device_dedup.cu:700`) caps coarsest replication at `g.nnets <= 2.5M && tot_pins <= 16M` (`soc-LiveJournal1` has `21.2M` coarse pins; `sx-stackoverflow` has `25.6M`; `GAP-twitter`, `com-Friendster`, and `MOLIERE_2016` also exceed `16M` pins at coarsest). A dedicated follow-up probe raising the cap from `16M` to `64M` across 5 adaptive seeds slowed `soc-LiveJournal1` by **`2.3×`** (`ms_init 0.16 -> 4.5 s`, mean cut `650,340 -> 648,517`, `-0.28%`) and `sx-stackoverflow` by **`2.0×`** (`ms_init 0.16 -> 3.9 s`, mean cut `374,162 -> 376,495`, `+0.62%` worse), confirming the `16M` cap is the right boundary.

### End-to-end cut and runtime vs. `OFF` (`--vcycles 2`)

Cut geomeans exclude the two bypassed graphs (27 active runs for `4D`/`8D`/`16D`, 26 for `32D_64`). `ms_init` and `ms_total` geomeans cover all 12 benchmark entries (11 for `32D_64`).

| Config | Better / Equal / Worse (33 runs) | Cut geomean (active) | Cut geomean (excl. `com-Youtube s=3`) | ms_init vs. OFF (med / max) | ms_total vs. OFF |
|---|---:|---:|---:|---:|---:|
| `4D` (32 projs) | 5 / 24 / 4 | 0.9980x (-0.20%) | 0.9980x (-0.20%) | 1.22x (1.22x / 1.58x) | 1.026x |
| `8D` (32 projs, former default) | 5 / 25 / 3 | 0.9815x (-1.85%) | 0.9998x (-0.02%) | 1.27x (1.27x / 1.79x) | 1.026x |
| `16D` (32 projs) | 4 / 27 / 2 | 0.9822x (-1.78%) | 1.0004x (+0.04%) | 1.42x (1.38x / 2.32x) | 1.044x |
| `32D_64` (64 projs) | 3 / 27 / 2 | 0.9796x (-2.04%) | 0.9988x (-0.12%) | 1.90x (1.79x / 4.20x) | 1.100x |

### Per-graph means across seeds (`--vcycles 2`)

| Graph | OFF cut | 4D | 8D | 16D | 32D_64 | OFF ms_init | 4D | 8D | 16D | 32D_64 | OFF ms_total | 8D ms_total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `com-DBLP` | 35,891 | 35,891 | 35,891 | 35,891 | 35,891 | 117.2 | 155.4 | 153.6 | 171.7 | 210.2 | 1,095.0 | 1,134.9 |
| `com-Youtube` | 71,240 | 71,219 | 58,593 | 58,671 | 58,486 | 386.6 | 451.4 | 463.5 | 501.6 | 588.2 | 2,332.4 | 2,416.5 |
| `web-Google` (k=2) | 5,459 | 5,560 | 5,560 | 5,394 | 5,394 | 59.5 | 77.4 | 82.2 | 94.9 | 139.4 | 924.6 | 947.9 |
| `web-Google` (k=16) | 14,611 | 14,644 | 14,603 | 14,634 | 14,694 | 388.1 | 477.4 | 521.8 | 644.1 | 1,088.0 | 1,468.8 | 1,602.6 |
| `as-Skitter` | 132,345 | 129,581 | 132,533 | 132,345 | 132,132 | 371.3 | 450.8 | 462.6 | 482.3 | 550.7 | 2,053.2 | 2,000.8 |
| `cit-Patents` | 22,085 | 22,085 | 22,085 | 22,085 | 22,085 | 699.0 | 857.7 | 866.4 | 890.9 | 970.5 | 2,567.0 | 2,711.0 |
| `sx-stackoverflow` (bypassed) | 412,685 | 412,685 | 412,685 | 412,685 | 412,685 | 164.5 | 164.1 | 164.1 | 164.0 | 163.8 | 3,180.4 | 3,175.6 |
| `soc-LiveJournal1` (bypassed) | 668,237 | 668,237 | 668,237 | 668,237 | 668,237 | 163.3 | 164.4 | 163.2 | 162.8 | 164.2 | 3,377.7 | 3,405.4 |
| `delaunay_n23` | 5,489 | 5,503 | 5,489 | 5,474 | 5,489 | 32.0 | 37.9 | 41.6 | 55.8 | 96.1 | 720.9 | 729.8 |
| `nlpkkt120` | 74,490 | 74,490 | 73,192 | 74,490 | 74,490 | 51.3 | 72.1 | 75.7 | 87.2 | 127.5 | 1,104.7 | 1,116.9 |
| `rgg_n_2_22_s0` | 4,768 | 4,683 | 4,756 | 4,852 | 4,768 | 20.8 | 32.9 | 37.2 | 48.4 | 87.6 | 560.3 | 604.4 |
| `sk-2005` (s=1) | 31,209 | 31,209 | 31,209 | 31,209 | - | 420.1 | 459.6 | 466.6 | 485.8 | - | 12,843.4 | 12,783.0 |

At the time of Part 1, `8D` appeared worth keeping purely because of a single large rescue on `com-Youtube s=3` (`96,486 -> 58,731`, `-39.13%`), while `25/33` runs were exact ties and the non-outlier geomean was `0.9998×`.

---

## Part 2: Adaptive V-Cycle A/B Ablation (`92` Runs / `46` Pairs)

Because production GLADIUS runs **adaptive V-cycles** (default `--vcycles 12`, stopping when balanced improvement falls below `1%`), we re-tested `FRESHPart-lite` (`8D` `ON` vs. `OFF`) across `10` active graphs and up to `5` seeds per graph (`46` paired runs, `92` executions) on 2026-12-28 from commit `8fcff48` using an isolated toggle build (`DIST_PATOH_NO_FRESH=0|1`) in `/tmp/fresh_adaptive_ab/`.

- Sanity check: `ON` matched stock `8fcff48` bit-for-bit on `web-Google` (`k=2, seed=1`: `cut=5,479`, `part_hash=4d18e97049c753ad`).
- Command: `mpirun --oversubscribe -np 4 eval_gpu --mtx <path> --k <k> --eps 0.05 --seed <s> --prof 1 --cache-dir /tmp/gladius_csr_cache` (default adaptive `--vcycles 12`).

### Per-graph summary under adaptive V-cycles (`ON` vs. `OFF`)

| Graph (`k`) | Seeds | W / T / L (`ON` vs. `OFF`) | `OFF` mean obj | `ON` mean obj | Obj delta (`ON/OFF`) | `OFF` `ms_init` | `ON` `ms_init` | `ms_init` ratio | `OFF` `ms_total` | `ON` `ms_total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `com-DBLP` (`k=2`) | 5 | 0 / 4 / 1 | 35,670.6 | 35,679.4 | `+0.02%` | 119.8 | 158.1 | `1.32×` | 1,579.9 | 1,607.1 |
| `com-Youtube` (`k=2`) | 5 | 2 / 2 / 1 | 72,528.2 | 64,850.2 | `-10.59%` | 382.1 | 453.0 | `1.19×` | 3,922.3 | 4,269.0 |
| `web-Google` (`k=2`) | 5 | 0 / 4 / 1 | 5,305.0 | 5,348.8 | `+0.83%` | 62.6 | 85.7 | `1.37×` | 2,042.6 | 1,972.2 |
| `web-Google` (`k=16`, `km1`) | 3 | 1 / 0 / 2 | 22,418.7 | 22,492.3 | `+0.33%` | 421.6 | 521.1 | `1.24×` | 3,123.2 | 3,335.2 |
| `as-Skitter` (`k=2`) | 5 | 0 / 3 / 2 | 130,426.2 | 130,573.0 | `+0.11%` | 369.0 | 452.7 | `1.23×` | 2,531.1 | 2,467.1 |
| `cit-Patents` (`k=2`) | 5 | 1 / 4 / 0 | 21,658.2 | 21,653.4 | `-0.02%` | 694.8 | 894.1 | `1.29×` | 4,434.3 | 4,598.9 |
| `delaunay_n23` (`k=2`) | 5 | 0 / 4 / 1 | 5,522.0 | 5,527.6 | `+0.10%` | 25.7 | 42.7 | `1.66×` | 909.9 | 908.8 |
| `nlpkkt120` (`k=2`) | 5 | 1 / 4 / 0 | 74,043.6 | 73,262.6 | `-1.05%` | 51.5 | 76.0 | `1.47×` | 1,837.6 | 1,867.1 |
| `rgg_n_2_22_s0` (`k=2`) | 5 | 1 / 2 / 2 | 4,720.8 | 4,733.2 | `+0.26%` | 22.9 | 38.3 | `1.67×` | 791.0 | 850.2 |
| `sk-2005` (`k=2`) | 3 | 0 / 2 / 1 | 20,548.0 | 22,429.3 | `+9.16%` | 411.5 | 493.9 | `1.20×` | 41,451.2 | 39,276.4 |
| **Overall / Geomean** | **46** | **6 / 29 / 11** | — | — | **`-0.45%` (`+0.70%` excl. YT s=3)** | — | — | **`1.367×`** | — | **`1.019×`** |

### All 17 non-tie seed pairs (`ON` vs. `OFF`)

29 of 46 pairs (`63.0%`) converged to the exact same cut/`km1`. Among the 17 differing pairs, `OFF` won 11 and `ON` won 6:

- **Largest `ON` wins:**
  - `com-Youtube s=3`: `OFF=96,070` vs. `ON=57,206` (`-40.45%`) — *however, see bimodal basin note below*
  - `nlpkkt120 s=2`: `OFF=73,821` vs. `ON=69,916` (`-5.29%`)
  - `rgg_n_2_22_s0 s=3`: `4,728 -> 4,716` (`-0.25%`); `com-Youtube s=2`: `57,145 -> 57,050` (`-0.17%`); `cit-Patents s=2`: `21,582 -> 21,558` (`-0.11%`); `web-Google k=16 s=1`: `22,452 -> 22,441` (`-0.05%`)
- **Largest `OFF` wins (`ON` regressions):**
  - `sk-2005 s=3`: `OFF=17,177` vs. `ON=22,821` (**`+32.86%` worse with `ON`**)
  - `web-Google k=2 s=3`: `OFF=5,325` vs. `ON=5,544` (`+4.11%`)
  - `rgg_n_2_22_s0 s=4`: `OFF=4,773` vs. `ON=4,825` (`+1.09%`)
  - `com-Youtube s=5`: `OFF=56,382` vs. `ON=56,951` (`+1.01%`)
  - `web-Google k=16 s=2`: `22,336 -> 22,489` (`+0.68%`); `delaunay_n23 s=5`: `5,450 -> 5,478` (`+0.51%`); `rgg_n_2_22_s0 s=5`: `4,633 -> 4,655` (`+0.47%`); `as-Skitter s=2`: `133,249 -> 133,814` (`+0.42%`); `web-Google k=16 s=3`: `22,468 -> 22,547` (`+0.35%`); `as-Skitter s=5`: `133,078 -> 133,247` (`+0.13%`); `com-DBLP s=5`: `35,787 -> 35,831` (`+0.12%`)

**The `com-Youtube` bimodal basin:** Across seeds `1..5`, `com-Youtube` exhibits two sharp local basins (`~57k` vs. `~96k`):

| Seed | `OFF` cut | `ON` cut | Outcome |
|---:|---:|---:|---|
| `1` | `56,776` | `56,776` | Exact bitwise tie |
| `2` | `57,145` | `57,050` | `ON` `-0.17%` |
| `3` | `96,070` | `57,206` | `ON` lands in `57k` basin (`-40.45%`) |
| `4` | `96,268` | `96,268` | **Both** land in `96k` basin (exact bitwise tie) |
| `5` | `56,382` | `56,951` | `OFF` `-1.01%` |

Because `ON` still lands in the exact same `96,268` basin on `s=4`, and `OFF` wins a symmetric massive swing on `sk-2005 s=3` (`17,177` vs. `22,821`, `-24.7%` for `OFF`), `FRESHPart-lite` acts as a noisy basin shuffler rather than a systematic basin protector.

**Impact on README SOTA benchmark suite (6 graphs):** Turning `FRESHPart-lite` `OFF` improves the mean on `4/6` SOTA graphs (`web-Google k=2`: `5,349 -> 5,305`, `web-Google k=16`: `22,492 -> 22,419`, `as-Skitter`: `130,573 -> 130,426`, `delaunay_n23`: `5,528 -> 5,522`), ties `soc-LiveJournal1` (`650,340`, bypassed), and ticks up only on `nlpkkt120` (`73,263 -> 74,044`, `+1.07%`).

---

## Part 3: Root-Cause Analysis — Why `FRESHPart-lite` Underperformed

Why did a strong spectral-feedback idea produce near-zero (or slightly negative) end-to-end gain in GLADIUS? Five structural factors compound:

1. **Lite GPU approximation vs. full multi-level FRESHPart:** To stay within tens of milliseconds per coarsest call on GPU, `device_coarsest_bipartite.cu` ran `18–36` power iterations of an `8D` normalized bipartite Laplacian with Gram-Schmidt orthogonalization, `8`-ray spherical $k$-means, and `32` fixed projection sweeps. In Part 1, scaling up to `16D` and `32D_64` increased `ms_init` to `1.42×–1.90×` (`+10%` `ms_total`) without improving non-outlier cut (`1.0004×` / `0.9988×`), showing that embedding dimension alone was not the bottleneck.
2. **Coarsest-vs-fine objective mismatch:** By the time the graph reaches `solve_coarsest_batched_gpu` (`n ≈ 600–800`), millions of vertices have been contracted into heavily weighted super-vertices with dense, high-weight multi-pin nets. A candidate that trims `0.5%–1.5%` off the coarsest bisection cut (where `FRESHPart-lite` won `29.1%` of coarsest solves in Part 1) does not reliably sit in a better fine-level basin after uncoarsening — which is why `sk-2005 s=3` and `web-Google k=2 s=3` regressed end-to-end when `FRESHPart-lite` displaced a `spec`/`gggp` winner at the coarsest level.
3. **Uncoarsening and adaptive V-cycles absorb coarsest differences:** Multi-level Jet refinement, gain-per-weight rebalancing, and colored multi-pocket FM across the entire hierarchy erase small coarsest differences (`29/46 = 63%` exact ties). Under adaptive V-cycles (`--vcycles 12`), subsequent cycles re-coarsen along the current cut and repeatedly escape minor initial local minima, eliminating the residual advantage seen at `--vcycles 2`.
4. **Already-strong base coarsest portfolio:** Without `FRESHPart-lite`, `solve_coarsest_batched_gpu` still launches up to `B = 128` parallel CTAs (`K_spec` Dipole + Fiedler 1D spectral starts plus `B - K_spec` randomized BFS-farthest GGGP starts with exact sequential 2-way FM), followed by Hamming-diverse top-$K$ selection and deep polish (1-for-1 2-opt swaps + relaxed-cap escape kicks). That portfolio already won `70.9%` of coarsest solves in Part 1 at substantially lower latency.
5. **Irrelevance on dense / billion-pin graphs:** The hardest irregular graphs in the suite (`soc-LiveJournal1`, `sx-stackoverflow`, `GAP-twitter`, `com-Friendster`, `MOLIERE_2016`) exceed the `16M` coarsest-pin replication cap and bypass `solve_coarsest_batched_gpu` altogether.

---

## Removal & Reproduction Record

- **Removal commit:** `5ca1619` (`refactor(gpu): remove FRESHPart-lite coarsest stage after adaptive V-cycle ablation`) — deleted `src/gpu/device_coarsest_bipartite.cu` (`-1,035` lines total across 5 files), `0` compiler warnings, `test_gpu` and `test_gpu --determinism` PASS, and exact bitwise `part_hash` parity verified against the `DIST_PATOH_NO_FRESH=1` ablation runs (`web-Google k=2 s=3`: `cut=5,325`, `part_hash=335b5b60070e5729`; `nlpkkt120 s=2`: `cut=73,821`, `part_hash=ece5e02787137a94`; `sk-2005 s=3`: `cut=17,177`, `part_hash=3fe053fb509d0062`).
- **Pre-removal snapshot:** Commit **`51567f6`** preserves the complete `FRESHPart-lite` implementation alongside all Batch A–K kernel optimizations if future work revisits spectral-feedback coarsest solvers.

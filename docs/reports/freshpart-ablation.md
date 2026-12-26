# `FRESHPart-lite` ablation and dimension sweep

Measured on 2026-12-24 on `isarco01` (4x NVIDIA H200 NVL, `OMP_NUM_THREADS=1`, `NCCL_IB_DISABLE=1`, `NCCL_NET_GDR_DISABLE=1`) starting from commit `60762a0`. Isolated builds in `/tmp/fresh_ab/` patched only `device_coarsest_{internal.cuh,gpu.cu,bipartite.cu,polish.cu}`; `8D` matched stock `eval_gpu` bit-for-bit on `web-Google` (`k=2, seed=1`: `cut=5682`, `part_hash=78d636838ec192b3`).

- Command: `mpirun --oversubscribe -np 4 eval_<cfg> --mtx <path> --k <k> --eps 0.05 --vcycles 2 --seed <s>`
- Raw log: [`docs/data/freshpart_ab_2026-12-24.jsonl`](../data/freshpart_ab_2026-12-24.jsonl) (164 runs, 0 errors)
- Plots: [`scripts/analysis/plot_freshpart_ablation.py`](../../scripts/analysis/plot_freshpart_ablation.py)

![FRESHPart-lite ablation overview](../figures/freshpart_ablation.png)

![FRESHPart-lite per-graph winner breakdown and ms_init overhead heatmap](../figures/freshpart_per_graph.png)

## Setup

Configs compared: `OFF` (`use_freshpart = false`), `4D` (`kFreshDim=4`, 32 projections), `8D` (`kFreshDim=8`, 32 projections, current default), `16D` (`kFreshDim=16`, 32 projections), and `32D_64` (`kFreshDim=32`, 64 projections).

Graphs: `com-DBLP`, `com-Youtube`, `web-Google` (`k=2` seeds 1-3, `k=16` seeds 1-2), `as-Skitter`, `cit-Patents`, `sx-stackoverflow`, `soc-LiveJournal1`, `delaunay_n23`, `nlpkkt120`, `rgg_n_2_22_s0` (all `k=2`, seeds 1-3), plus `sk-2005` (`k=2`, seed 1 on `OFF`, `4D`, `8D`, `16D`).

## Who won the coarsest solve (`8D`, 55 active solves)

| Candidate family | Final winner | Best pre-polish (incl. ties) | Best post-polish (incl. ties) | Deep-polish slots (of 348) |
|---|---:|---:|---:|---:|
| `spec` (1D spectral) | 26 (47.3%) | 25 | 27 | 141 (40.5%) |
| `gggp` (greedy growing) | 13 (23.6%) | 20 | 18 | 122 (35.1%) |
| `fr1` (Stage 1: base + geo feedback) | 9 (16.4%) | 12 | 10 | 39 (11.2%) |
| `fr2` (Stage 2: search feedback) | 7 (12.7%) | 12 | 8 | 46 (13.2%) |
| Combined `fr1 + fr2` | 16 (29.1%) | - | - | 85 (24.4%) |

On `sk-2005` (`seed=1`, `n=757`, `m=229,217`, `2.61M` pins), `spec` won and all four tested configs produced the exact same final cut (`31,209`).

`sx-stackoverflow` and `soc-LiveJournal1` logged 0 calls to `solve_coarsest_batched_gpu` and had identical `ms_init` across all configs, hitting one of the entry guards in `src/gpu/device_coarsest_gpu.cu:550` (`nranks != 1 || hub_ids.len != 0 || n < 2 || n > kMaxCoarseN || owned_ids.len > kMaxCoarseM`).

## End-to-end cut and runtime vs. `OFF`

Cut geomeans exclude the two bypassed graphs (27 active runs for `4D`/`8D`/`16D`, 26 for `32D_64`). `ms_init` and `ms_total` geomeans cover all 12 benchmark entries (11 for `32D_64`).

| Config | Better / Equal / Worse (33 runs) | Cut geomean (active) | Cut geomean (excl. `com-Youtube s=3`) | ms_init vs. OFF (med / max) | ms_total vs. OFF |
|---|---:|---:|---:|---:|---:|
| `4D` (32 projs) | 5 / 24 / 4 | 0.9980x (-0.20%) | 0.9980x (-0.20%) | 1.22x (1.22x / 1.58x) | 1.026x |
| `8D` (32 projs, default) | 5 / 25 / 3 | 0.9815x (-1.85%) | 0.9998x (-0.02%) | 1.27x (1.27x / 1.79x) | 1.026x |
| `16D` (32 projs) | 4 / 27 / 2 | 0.9822x (-1.78%) | 1.0004x (+0.04%) | 1.42x (1.38x / 2.32x) | 1.044x |
| `32D_64` (64 projs) | 3 / 27 / 2 | 0.9796x (-2.04%) | 0.9988x (-0.12%) | 1.90x (1.79x / 4.20x) | 1.100x |

### Per-graph means across seeds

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

### Notable single-run deltas vs. `OFF`

- `com-Youtube s=3`: `OFF=96,486`, `4D=96,486`, `8D=58,731` (-39.13%), `16D=58,859` (-39.00%), `32D_64=58,225` (-39.65%)
- `nlpkkt120 s=2`: `OFF=75,279`, `8D=71,385` (-5.17%)
- `as-Skitter s=2`: `OFF=133,249`, `4D=124,958` (-6.22%), `8D=133,814` (+0.42%), `32D_64=132,609` (-0.48%)
- `web-Google s=3`: `OFF=5,477`, `4D=5,780` (+5.53%), `8D=5,780` (+5.53%), `16D=5,282` (-3.56%), `32D_64=5,282` (-3.56%)
- `rgg_n_2_22_s0 s=1`: `OFF=4,660`, `16D=4,913` (+5.43%); `s=2`: `OFF=4,868`, `4D=4,613` (-5.24%)

## What I kept from this sweep

Keep `FRESHPart-lite` enabled at `8D`. Uncoarsening absorbs most small coarsest differences (25/33 exact ties with `OFF`), but `8D` wins 29% of active coarsest solves for +2.6% total runtime (+46 ms `ms_init` on `sk-2005`) and avoided a bad basin on `com-Youtube s=3` (58.7k vs. 96.5k). `4D` saved essentially nothing over `8D` and missed that rescue; `16D` and `32D_64` did not improve average cuts enough to justify the higher `O(d^2 n)` Gram-Schmidt cost.

Next thing to check: why `sx-stackoverflow` and `soc-LiveJournal1` hit the fallback guard at `src/gpu/device_coarsest_gpu.cu:550`.

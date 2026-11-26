# 16. Louvain, GPU-Deep, Stack Compaction, and Distributed Fold Findings

This document records the verified experimental findings, root-cause diagnoses, and past engineering mistakes from the `feat/louvain-and-2src-init` optimization phase (`Jobs 1542905, 1542909, 1542936, 1542941, 1542958, 1542959, 1542990, 1542996`, and active `1543049`) so future work builds strictly on measured evidence.

---

## 1. Current Baseline Standing (`feat/louvain-and-2src-init` / `aadaa5d`)

### Competitor Summary (`edu02`, `2× L40S`, `np=4` vs. Zoltan `np=4`, Parkway `np=4`, Mt-KaHyPar `8t`)
| Config Pair | Shared Pairs | Competitor Fails / Timeouts | Cut Geomean (`ours / comp`) | Win/Tie | Time Geomean (`ours / comp`) |
|---|---:|---:|---:|---:|---:|
| `louvain_fast` vs. **Parkway** | `12` | `11` (`webbase-1M+` crashes/timeouts) | **`0.687×`** | `11/12` | **`0.321×`** (`3.12×` faster) |
| `louvain_fast` vs. **Zoltan PHG** | `28` | `1` (`europe_osm k=8`) | **`0.983×`** (`0.863×` excl. `tech-ip`) | `19/28` | **`0.803×`** (`1.25×` faster) |
| `louvain_fast` vs. **Mt-KaHyPar `default`** | `27` | `2` (`soc-Pokec k=8`, `aff-orkut k=2`) | `1.540×` (`1.178×` excl. `tech-ip`) | `4/27` | `1.530×` |
| `louvain_fast` vs. **Mt-KaHyPar `quality`** | `23` | `5` (several large graphs + `aff-orkut k=2`) | `1.801×` (`1.312×` excl. `tech-ip`) | `2/23` | `0.902×` |
| `louvain_qual` (`k=2`) vs. **Zoltan PHG** | `11` | `0` | **`0.635×`** | `11/11` | `1.788×` |
| `louvain_qual` (`k=2`) vs. **Mt-KaHyPar `default`** | `11` | `0` | **`0.903×`** | `5/11` | `3.607×` |
| `louvain_qual` (`k=2`) vs. **Mt-KaHyPar `quality`** | `11` | `0` | **`0.973×`** | `4/11` | `2.129×` |

**Where `louvain_fast` stands today:** Wins cleanly against distributed baselines (Parkway/Zoltan) and handles massive irregular graphs where Mt-KaHyPar times out (`aff-orkut k=2`: `louvain_fast` finishes with `cut=71,645` in `404.5s`; both Mt-KaHyPar presets time out at `240.1s`). However, on medium/regular graphs `louvain_fast` trails Mt-KaHyPar on cut (`+17.8%` excl. `tech-ip`), while `louvain_qual` matches/edges Mt-KaHyPar on `k=2` cut quality at `2.1×–3.6×` higher runtime.

---

## 2. Host vs. GPU Memory & Rank-0 Serialization Diagnosis

Comparing per-rank GPU memory (`peak_device_bytes`) against host CPU RSS (`peak_rss_bytes`) across giant matrices (`edu02` L40S & `edu01` A30, `np=4`):

| Graph (`np=4`, `k=2`) | `n` (`nnets`) | GPU VRAM / rank | Host CPU RSS / rank | Host / GPU Ratio | Rank-0 `ms_local` Share |
|---|---:|---:|---:|---:|---:|
| `uk-2002` (`louvain_fast`) | `18.52M` | `937.7 MiB` | `8.04 GiB` | **~8.8×** | `188.3s / 264.0s` (**71%**) |
| `arabic-2005` (`louvain_fast`) | `22.74M` | `1.75 GiB` | `15.80 GiB` | **~9.0×** | `288.1s / 374.3s` (**77%**) |
| `aff-orkut` (`louvain_fast`) | `2.32M` (`15.30M`) | `462.7 MiB` | `9.55 GiB` | **~21.1×** | `303.4s / 404.5s` (**75%**) |
| `nlpkkt240` (`louvain_fast`) | `27.99M` | `2.04 GiB` | `38.70–40.04 GiB` | **~19–20×** | `82.7s / 685.5s` |

### Why Host RSS Reaches `40 GiB/rank`
1. **Replicated `O(|V| + |E|)` metadata per rank:** `DistGraph` replicates `vw`, `comm_id`, `part` (size `n`) and `net_w`, `net_size`, `net_owner`, `sharded`, `sig0`, `sig1`, `slot_idx->net_ptr` (size `nnets`) across all MPI ranks.
2. **Jagged `std::vector<std::vector<int>>` heap tax across ~25 stack levels:** `owned_pins`, `hub_pins`, `inc`, `g0`, `g1` remain live on every frame of the coarsening stack (`~28M`+ small heap allocations per level on `nlpkkt240`), plus `vcycles >= 2` kept duplicate `base` and `chk` copies alive simultaneously.
3. **Rank-0 `gather_graph(g)` spike:** At the bottom of coarsening, Rank 0 materializes `std::vector<std::vector<int>> pins(g.nnets)` + full `Hypergraph h` + `[PHG_LV]` hierarchy (`hier`) on top of the active coarsening stack (`174.2M` pins on `nlpkkt240`; `121M–308M` pins on web crawls).

### Why `np=4 -> np=8` Does Not Speed Up Giant Crawls
On `uk-2002` (`1542990`, `--gpu-deep`): doubling GPUs/ranks from `np=4` to `np=8` halved per-rank VRAM (`983 MB -> 519 MB`) and cut `ms_coarsen` (`134.1s -> 92.2s`), **but `ms_local` did not budge (`172.3s` vs `171.6s`)** because Rank 0 still gathers the stalled `5.16M`-vertex graph onto 1 CPU core (`[PHG_LV] g=0`).

---

## 3. Verified Engineering Mistakes & Negative Results (Do Not Repeat)

### M1. Incidence-Sum Counting (`work_pins`) vs. Deduplicated `unique_pins`
- **Symptom:** On `nlpkkt240`, `coarsen` took `423.4s` (`main_fast` timed out at `902s`) because Round 0–1 GPU setup silently fell back to CPU (`22.9s` proposal pass).
- **Root Cause:** `try_setup_gpu_cluster_level` (`mpi_coarsen.cpp`) summed net lengths across `(li, e)` incidences (`~5.3B > INT_MAX`) rather than deduplicating `touched_nets` first.
- **Fix & Verified Gain (`59d9be6`, Job `1542990`):** Deduplicating touched nets before counting `unique_pins` restored GPU execution on Round 0 (`22,900 ms -> 1,414.9 ms`, **16× speedup**).

### M2. MAWI Single-Net Degeneracy (`mawi_201512020330`)
- **Symptom:** Timed out (`900s`) at `[PHG_LV] g=11..19` with `~27–35s` per pass.
- **Root Cause:** `mawi_201512020330` (`226.2M` V) collapses to **`1` active hyperedge with `210,370,037` pins**, trapped between `has_ge2 = 1` and `lp_hi = 0.25*n` inside `phg_cluster_level`. It does **not** exercise balanced multi-net coarsest partitioning; keep `uk-2002`, `arabic-2005`, `aff-orkut`, `nlpkkt240`, `soc-Pokec`, and `com-Friendster` as the primary extreme testbed.

### M3. `--skip-jet-on-polish 1` Silently Disables `--det-jet` Evaluation
- **Symptom:** In Job `1542990` (`soc-Pokec__qual_gpu_detjet_k2`), `cut` degraded to `702,528` (`ms_refine=4,254 ms`) vs. `521,794` (`1542909`).
- **Root Cause:** `eval_gpu_deep.sbatch` copied `--skip-jet-on-polish 1` into `COMMON_QUAL`. Because `band_fm_polish` (`--band-polish-max-v 10000`) returned `bres >= 0`, `mpi_fold.cpp:308` skipped `jet_par_refine` completely.
- **Verification (`1542996`, `--skip-jet-on-polish 0`):**
  - `web-BerkStan` (`k=2`): GPU `--det-jet` (`cut=214`, `24.24s`, `ms_refine=11.22s`) and CPU `--det-jet` (`cut=214`, `21.90s`, `ms_refine=9.70s`) matched **bit-for-bit** (`hash=7896584354841752878`), showing small-graph GPU kernel transfer overhead (`685K` V) outweighs compute unless state stays GPU-resident across waves.
  - `soc-Pokec` (`k=2`): `--cuda 1` finished in `486.15s` with **`cut=520,616`** (`ms_refine=261.6s`), while `--cuda 0` timed out at `600s` (`rc=124`).

### M4. Forcing Aggressive Coarsening via Strided Hub Sampling + `16× c_max` (`--gpu-deep 1`)
- **Hypothesis tested (`1542990`):** Sampling `64` pins/hub net + `16× c_max` + `star_absorb` when small-net coarsening stalls (`>65K` vertices).
- **Verified Results (`edu01`, `2× A30`, `np=4`):**
  - **Dense 3D FEM (`nlpkkt240`):** Positive runtime tradeoff — pushed coarsest handoff from `1,896,971` (`174.2M` pins) down to `1,047,132` (`55.98M` pins), cutting `phg` `24.6s -> 4.20s` and `ms_local` `82.7s (edu02) -> 23.98s`, finishing in `684.5s` (`cut=476,137`, `+15.2%` vs `413,321` on `edu02`, `40.04 GiB` RSS).
  - **Bipartite (`aff-orkut`):** `ms_local` dropped `303.4s -> 130.9s`, net runtime improved `404.5s -> 367.3s` (`-9.2%`), cut `71,645 -> 72,354` (`+1.0%`).
  - **Power-Law Web Crawls (`uk-2002`, `arabic-2005`):** **Negative on both quality and time** — `uk-2002` cut degraded `31,090 -> 38,349` (**+23.3%**, `np=8`: `40,489`), runtime slowed `244.1s -> 337.9s`; `arabic-2005` cut degraded `9,071 -> 12,687` (**+39.9%**), runtime slowed `374.3s -> 457.1s`. Moreover, `uk-2002` still stalled at `5.16M` because `my_target[d] >= 0` (`mpi_coarsen.cpp:742`) rejected star absorption whenever target `d` also made a proposal.
  - **Lesson:** Do **not** force coarse collapse to `320` on power-law graphs via random hub sampling or bloated `c_max`; random cross-hub merges lock irreversible bad boundaries into coarse supernodes.

### M5. MPI Collectives Must Never Sit Under `if (g.rank == 0)`
- During early local testing of `dist_fold_bisect`, calling `distributed_connectivity(g, 2)` inside `if (prof && g.rank == 0)` caused `MPI_Allreduce` `MPI_ERR_TRUNCATE` on non-zero ranks. Keep all reductions unconditional across all ranks in the communicator.

### M6. `baldo` Slurm Execution Notes
- `edu02` reservation blocks allocation cleanly unless `--nodelist` omits reserved nodes (`edu01` has `2× A30`, `8` CPUs with `--cpus-per-task=8`, `170G` RAM).
- `CUDA/12.5.0` requires prepending `/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib` alongside `GCCcore/13.3.0` and `OpenMPI/4.1.5` in `LD_LIBRARY_PATH` to avoid OpenMPI MCA symbol mismatches.

### M7. `O(n²)` `total_weight(g)` Loop in `spoke_contract_level` (`mpi_coarsen.cpp:1868, 1878`)
- **Symptom (`1543049` `uk-2002__optA_star_np4_k2`):** Ran Level 0–1 in `19.4s` while `comm_id` suppressed spoke merges, then froze for `480s` (`timeout rc=124`) the instant `comm_id` cleared at `n=12,721,420`.
- **Root Cause:** `spoke_contract_level` called `c_max_of(total_weight(g))` inside both its per-vertex scan (`3.18M` iterations/rank) and `allp` commit loop — scanning `12.72M` weights on every spoke candidate (`O(n²)`). Fixed by hoisting `const int c_max = c_max_of(total_weight(g));` once at function entry.

### M8. First Verified `1543049` Result on `uk-2002` (`edu01`, `2× A30`, `np=4`)
- **`uk-2002__compact_base_np4_k2` (`--compact-stack 1`):** Reproduced **100% bit-exact parity** vs. `1542990` baseline (`cut=31,090`, `hash=1967955390865500082`, `ints_sent=300613661`), while cutting per-rank host RSS by **`36.7%`** (`8,684,814,336` -> **`5,498,343,424`** bytes; `8.09 GiB` -> **`5.12 GiB/rank`**).

---

## 4. Candidate Approaches Under Methodical Evaluation (`2f5e078`, Job `1543049`)

Three orthogonal fixes are under active A/B test (`eval_both_options.sbatch` / Job `1543049`, plus local multi-structure synthetic matrix):
1. **Option B2 (`--compact-stack 1`, default on):** Compact inactive V-cycle frames (`flat CSR` + packed net meta + drop `inc/g0/g1/sig0/sig1/slot_idx/comm_id/part/unit weights`), plus compact validation copy during `vcycles >= 2`. Locally verified **bit-exact parity** (`cut=5891`, `hash=5240588569229786327`) with lower `peak_rss`.
2. **Option B1 (`--dist-fold 1 --dist-fold-min-n 65536`):** Skip Rank-0 `gather_graph` when coarsening stalls above threshold; run 3 seeds of distributed 2-sweep BFS + multi-tier balanced 2-source growing + `parallel_64bucket_rebalance` + GPU/MPI `jet_par_refine` + bounded (`<=10K`) seam FM polish across all ranks.
3. **Option A (`--star-absorb 1 --star-sink-role 1 --spoke-contract 1`):** Alternating deterministic sink parity in `owner_pair_round` so 50% of active roots act as conflict-free star sinks per pass while keeping `c_max` strict and zero random hub sampling.

---

## 5. Local Multi-Structure Benchmark (`2f5e078`, `np=4`, CPU)

Tested all configurations across 3 distinct structural families (`random`: uniform hyperedges; `rmat`: power-law skewed hubs; `hub`: single giant 4096-pin star):

| Graph (`k=2`, `np=4`) | Mode | `coarse_n` | Cut | Time (`ms_total` / `ms_coarsen` / `ms_local` / `ms_refine`) | Host RSS (`peak_rss_bytes`) | Balanced |
|---|---|---:|---:|---|---:|---:|
| `random` (`n=16K, avg=8`) | `base_cs0` (`--compact-stack 0`) | `320` | `11,864` | `1,307` / `77` / `387` / `789` | `94.05 MB` | `1` |
| `random` (`n=16K, avg=8`) | `base_cs1` (`--compact-stack 1`) | `320` | `11,864` | `1,338` / `86` / `399` / `785` | **`85.00 MB`** (`-9.6%`) | `1` |
| `random` (`n=16K, avg=8`) | `optA` (`star-sink-role`) | `320` | **`11,852`** | **`1,204`** / `72` / `359` / `719` | `84.19 MB` | `1` |
| `random` (`n=16K, avg=8`) | `optB` (`--dist-fold-min-n 500`) | `320` | `11,864` | `1,340` / `85` / `400` / `788` | `86.45 MB` | `1` |
| `random` (`n=16K, avg=8`) | `optAB` | `320` | **`11,852`** | **`1,166`** / `60` / `332` / `719` | `83.40 MB` | `1` |
| `rmat` (`n=16,384`, power-law) | `base_cs0` | `320` | **`85`** | `753` / `115` / `405` / `218` | `71.94 MB` | `1` |
| `rmat` (`n=16,384`, power-law) | `base_cs1` | `320` | **`85`** | `746` / `117` / `388` / `218` | `70.74 MB` | `1` |
| `rmat` (`n=16,384`, power-law) | `optA` | `320` | `98` (`+15.3%`) | `664` / `115` / `323` / `204` | `66.64 MB` | `1` |
| `rmat` (`n=16,384`, power-law) | `optB` (`dist_fold`) | `4,964` | `243` (`+185.9%`) | **`496`** / `109` / **`98`** / `265` | **`35.15 MB`** (`-51.1%`) | `1` |
| `rmat` (`n=16,384`, power-law) | `optAB` | `3,482` | `255` (`+200.0%`) | **`409`** / `94` / **`66`** / `228` | **`35.39 MB`** | `1` |
| `hub` (`n=4,096`, `d=4`) | `base_cs0` | `320` | `1` | `76` / `1` / `71` / `1` | `25.76 MB` | `1` |
| `hub` (`n=4,096`, `d=4`) | `base_cs1` | `320` | `1` | `59` / `1` / `53` / `1` | `25.79 MB` | `1` |
| `hub` (`n=4,096`, `d=4`) | `optA` | `320` | `1` | `44` / `1` / `37` / `3` | `26.01 MB` | `1` |
| `hub` (`n=4,096`, `d=4`) | `optB` (`dist_fold`) | `4,092` | `1` | **`14`** / `1` / **`6`** / `3` | `24.90 MB` | `1` |
| `hub` (`n=4,096`, `d=4`) | `optAB` | `3,696` | `1` | **`19`** / `7` / **`4`** / `4` | `24.99 MB` | `1` |

### Key Analytical Findings from Local Multi-Structure Tests
1. **`--compact-stack 1` (Option B2):** Proven **bit-exact** across all 3 structures (`hash=7745176580056236939` on `random`, `909864774402276400` on `rmat`, `12037115204048445567` on `hub`), `0` quality regression, `-9.6%` to `-11%` RSS even on `8K–16K` graphs, and `-51.1%` RSS when combined with `dist_fold`. Safe unconditional upgrade.
2. **Why `optB` (`dist_fold` v1) regressed `rmat` cut (`85 -> 243`) despite `4.1×` faster `ms_local` (`405ms -> 98ms`) and `2×` less RAM:**
   - When power-law `rmat` stops at `4,964`, `grow_2src_balanced` hits huge hub-wave expansions (`glob_cand_w > take_lim`) and truncates frontier arrivals using **random hash priority (`df_mix64`)** rather than connectivity gain to the growing side.
   - Without multi-level coarsening below `4,964` across hubs (`net_size` up to `0.25*n`), 1-level `jet_par_refine` gets trapped in local minima across multi-pin hubs.
3. **`optA` (`star-sink-role` + `spoke-contract`)**: Slightly improved `random` (`11,864 -> 11,852`, faster `1338 -> 1204ms`), preserved `hub` (`cut=1`, `44ms`), but regressed `rmat` cut (`85 -> 98`, `+15.3%`). Waiting on `1543049` (`baldo`) to measure behavior on giant crawls/FEMs before deciding on default promotion.

---

## 6. Distributed Coarsest Strategy Comparison: `wave` vs. `gggp` vs. `ml` (Local Multi-Structure, `np=4`)

To understand why `dist_fold v1` (`wave`) regressed `rmat` (`85 -> 243`), we tested two additional distributed strategies across `rmat`, `random`, and `hub`:
- **`wave`:** 2-sweep BFS + random-hash wave overflow truncation + 1-level `jet_par_refine`.
- **`gggp`:** 2-sweep BFS + **connectivity-scored** (`w(e)/(|e|-1)`) wave overflow sorting + 1-level `jet_par_refine`.
- **`ml` (`dist_linear_phg_coarsen_once`):** `O(pins)` linear distributed net-anchor PHG absorption (`2 <= |e| <= max(64, n/4)`) down to `<= max(core*4, 2048)` + small-core init + distributed multilevel `jet_par_refine` uncoarsening.

| Graph (`k=2`, `np=4`) | Mode | `coarse_n` | Cut | Time (`ms_total` / `ms_local`) | Host RSS | Balanced |
|---|---|---:|---:|---|---:|---:|
| `rmat` (`n=16,384`) | `base` (Rank-0 `[PHG_LV]`) | `320` | **`85`** | `772` / `410` | `70.92 MB` | `1` |
| `rmat` (`n=16,384`) | `wave` | `4,964` | `243` (`+185.9%`) | **`495`** / **`98`** | **`35.56 MB`** | `1` |
| `rmat` (`n=16,384`) | `gggp` | `4,964` | `243` (`+185.9%`) | `516` / `100` | `35.71 MB` | `1` |
| `rmat` (`n=16,384`) | **`ml`** | `320` | **`98`** (`4964->1723->630->320`) | `828` / `429` | `71.88 MB` | `1` |
| `random` (`n=16,000`) | `base` / `wave` / `gggp` / `ml` | `320` | `11,864` (`hash` identical) | `1,344` / `1,370` / `1,414` / `1,358` | `83.1–84.4 MB` | `1` |
| `hub` (`n=4,096`) | `base` / `wave` / `gggp` / `ml` | `320` / `4,092` | `1` | `71` / `13` / `182` / `268` (`ms_local=65/5/13/33`) | `24.6–25.9 MB` | `1` |

### Findings from Comparing 3 Coarsest Strategies
1. **Why `gggp` equaled `wave` on `rmat` (`cut=243`, identical `hash=14317597005590284806`):** Connectivity sorting during BFS truncation alone did not change the `rmat` cut — proving the `85` vs `243` gap comes **from missing multilevel hub contraction (`4964 -> 320`) + multilevel refinement**, NOT from BFS tie-breaking.
2. **Why `ml` closed nearly the whole gap (`243 -> 98`):** Running `O(pins)` linear distributed net-anchor PHG (`4964 -> 1723 -> 630 -> 320`) and running distributed `jet_par_refine` at every uncoarsening level dropped `rmat` cut from `243` to **`98`** while preserving `1` on single-hub (`hub`) and `11,864` on `random`.
3. **Next test target on `baldo`:** Measure `ml` vs `wave` vs Rank-0 `[PHG_LV]` on `uk-2002` (`18.5M`), `arabic-2005` (`22.7M`), and `nlpkkt240` (`28M`) once Job `1543049` (`wave` + `compact_stack` + `optA`) completes at `~10:31`.

---

## 7. `1543049` Cluster `optB` (`wave`) on `uk-2002` + `65K` Stress Test (`ml` & Fixed `optA`)

### `uk-2002` (`18.52M` V, `edu01`, `2× A30`) — `compact_stack` + `wave` Scaling
| Config (`k=2`) | Ranks (`np`) | Cut | `ms_total` | `ms_coarsen` | `ms_local` | `ms_refine` | Host RSS / rank | GPU VRAM / rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `louvain_base` (`1542990`, `compact=0`) | `4` | **`31,090`** | `244.1s` | `64.7s` | `163.8s` | `2.83s` | `8.09 GiB` | `937.7 MiB` |
| `compact_base` (`1543049`, `compact=1`) | `4` | **`31,090`** | `261.4s` | `65.9s` | `171.8s` | `2.84s` | **`5.12 GiB`** (`-36.7%`) | `937.7 MiB` |
| `optB_distfold` (`wave`) | `4` | `325,473` (`+947%`) | **`177.2s`** | `83.7s` | **`60.8s`** (`-64.6%`) | `4.05s` | **`4.76 GiB`** (`-41.2%`) | `937.7 MiB` |
| `optB_distfold` (`wave`) | `8` | `326,560` | **`135.5s`** | `66.9s` | **`43.6s`** | `3.02s` | **`3.46 GiB`** | `494.9 MiB` |

**Diagnosis:** Eliminating Rank-0 `[PHG_LV]` via `dist_fold` unlocked **true multi-rank scaling** (`np=4 -> np=8`: `ms_local` dropped `60.8s -> 43.6s`, `ms_total` `177.2s -> 135.5s` vs. completely flat `172.3s -> 171.6s` earlier) and slashed Host RSS up to `-57.2%` (`np=8`). However, **exactly as predicted by the local `rmat` run**, flat 1-level `wave` on `7.30M` stalled vertices destroyed cut quality (`31,090 -> 325,473`) because hub-heavy crawls cannot be partitioned cleanly without multilevel contraction across `65..0.25n` hubs.

### Local `65K`-Scale Stress Test (`283622d`, `np=4`, CPU)
- **`rmat16` (`65,536` V, `avg=8`, `isolates=1`):**
  - `rmat16_base`: `cut=0`, `coarse_n=320`, `ms_total=3,622`, `ms_local=2,037`, `peak_rss=237.30 MB`.
  - `rmat16_ml` (`--dist-fold-mode ml`): `cut=0`, `coarse_n=2,202` (`4` distributed PHG levels), `ms_total=1,807` (**`2.0×` faster**), `ms_local=247` (**`8.2×` faster**), `peak_rss=71.09 MB` (**`-70.0%` RAM**).
  - `rmat16_optA` (`spoke_contract` fixed): `cut=0`, `coarse_n=320`, `ms_total=2,737`, `ms_coarsen=631` (vs `1,026`), pre-fold `g_n=10,608` (vs `15,332`).
- **`hub16` (`16,384` V, single `16K`-pin hub):** `hub16_ml` finished in `30ms` (`ms_local=11ms`, `cut=1`, `25.71 MB` RSS).

### Additional `1543049` Cluster `optB` (`wave`) Results (`arabic-2005`, `aff-orkut`, `edu01`, `np=4`)
| Graph (`k=2`, `np=4`) | Mode | Cut | `ms_total` | `ms_local` | Host RSS / rank |
|---|---|---:|---:|---:|---:|
| `arabic-2005` (`22.74M` V) | `louvain_fast` (`1542958`, L40S) | **`9,071`** | `374.3s` | `288.1s` | `15.80 GiB` |
| `arabic-2005` (`22.74M` V) | `optB` (`wave`, `1543049`, A30) | `656,224` | **`213.4s`** (`1.75×` faster) | **`58.8s`** (`4.9×` faster) | **`8.38 GiB`** (`-47.0%`) |
| `aff-orkut` (`2.32M` V) | `louvain_fast` (`1542958`, L40S) | **`71,645`** | `404.5s` | `303.4s` | `9.55 GiB` |
| `aff-orkut` (`2.32M` V) | `optB` (`wave`, `1543049`, A30) | `586,428` | **`185.5s`** (`2.18×` faster) | **`82.7s`** (`3.7×` faster) | **`3.79 GiB`** (`-60.3%`) |

- `nlpkkt240__compact_base_np4_k2`: hit `720s` step cap (`rc=124`) inside `[PHG_LV] g=0` (`25.6s`) on `edu01`.
- `nlpkkt240__optB_distfold_np4_k2` (`wave`): timed out at `720s` (`rc=124`); `[DIST_FOLD_PROF] g_n=1896971 cut=624267 total=165974.9ms refine=33370.9ms seeds=3`. On high-diameter 3D FEM meshes (`1.90M` stalled vertices), `3` seeds x (`2` BFS sweeps + balanced growing) took **`132.6s` just for synchronous wave expansions** before reaching uncoarsening (`cut=624,267` vs `413,321` baseline on L40S).
- `com-Friendster__optB_distfold_np4_k2`: timed out at `900s` (`rc=124`) before finishing `.mtx` load + Louvain/Level-0 setup on 4 ranks (`3.6B` pins on 1 node).
- Overall `1543049` conclusion across all giant graphs: `compact_stack` + `dist_fold` cuts host RSS by 41%-60% and speeds up `ms_local` 2.8x-4.9x on irregular crawls, while flat `wave` destroys cut quality — making `ml` mode + fixed `spoke_contract` (`eval_ml_and_optA.sbatch`) the critical evaluation next.

---

## 8. Job `1543052` (`opt-ml` on `edu01`, `2× A30`) — `optA_fixed` vs. `optB` (`wave` vs. `ml`)

Executed on `edu01` (`2× NVIDIA A30 24GB`, `8` CPUs, commit `283622d`) comparing fixed Option A (`--star-absorb 1 --star-sink-role 1 --spoke-contract 1 --dist-fold 0`) against Distributed Multilevel Fold (`--dist-fold 1 --dist-fold-mode ml --compact-stack 1`), alongside prior `wave` (`1543049`) and Baseline (`1542958` / `1543049`):

| Matrix (`k=2`, `np`) | Config | Cut | `ms_total` | `ms_local` | Host RSS / rank | GPU VRAM / rank | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `uk-2002` (`np=4`) | Baseline + `compact=1` (`1543049`, A30) | **`31,090`** | `261.4s` | `171.8s` | `5.12 GiB` | `937.7 MiB` | Rank-0 serial `PHG_LV` to `727` |
| `uk-2002` (`np=4`) | `optA_fixed` (`1543052`, A30) | `56,264` (`+81.0%`) | `243.6s` | `111.3s` | `5.24 GiB` | `937.7 MiB` | `phg=104.1s` at `g_n=3.03M` |
| `uk-2002` (`np=4`) | `optB_wave` (`1543049`, A30) | `325,473` (`+947%`) | `177.2s` | `60.8s` | `4.76 GiB` | `937.7 MiB` | Flat 1-level cut collapse |
| `uk-2002` (`np=4`) | **`optB_ml` (`1543052`, A30)** | **`46,077`** | **`179.6s`** | **`61.7s`** | `5.32 GiB` | `937.7 MiB` | `levels=6`, stopped at `coarse_n=346,636` |
| `uk-2002` (`np=8`) | **`optB_ml` (`1543052`, A30)** | **`43,735`** | **`139.5s`** | **`47.4s`** | **`3.49 GiB`** | **`494.9 MiB`** | `levels=5`, stopped at `coarse_n=352,896` |
| `arabic-2005` (`np=4`) | Baseline (`1542958`, L40S) | **`9,071`** | `374.3s` | `288.1s` | `15.80 GiB` | `1.75 GiB` | Rank-0 `PHG_LV`: `271.6s` |
| `arabic-2005` (`np=4`) | `optA_fixed` (`1543052`, A30) | timeout (`>600s`) | `>600s` | `277.2s` serial fold | — | — | `g_n=3.49M`, `phg=267.1s` |
| `arabic-2005` (`np=4`) | `optB_wave` (`1543049`, A30) | `656,224` | `213.4s` | `58.8s` | `8.38 GiB` | — | `72×` cut collapse |
| `arabic-2005` (`np=4`) | **`optB_ml` (`1543052`, A30)** | **`11,394`** | **`347.8s`** | **`114.8s`** | **`9.45 GiB`** | `1.75 GiB` | `57.6×` better cut vs `wave`; `-40.2%` RSS; `coarse_n=371,199` |
| `aff-orkut` (`np=4`) | Baseline (`1542958`, L40S) | **`71,645`** | `404.5s` | `303.4s` | `9.55 GiB` | `462.7 MiB` | Mt-KaHyPar timed out |
| `aff-orkut` (`np=4`) | `optB_wave` (`1543049`, A30) | `586,428` | `185.5s` | `82.7s` | `3.79 GiB` | — | `8.2×` cut collapse |
| `aff-orkut` (`np=4`) | **`optB_ml` (`1543052`, A30)** | **`81,734`** | `395.3s` | `242.1s` | **`4.80 GiB`** | `462.7 MiB` | `7.2×` better cut vs `wave`; `-49.7%` RSS; `coarse_n=320` |
| `nlpkkt240` (`np=4`) | Baseline (`1542958`, L40S) | **`413,321`** | `685.5s` | `82.7s` | `38.70 GiB` | `2.04 GiB` | Timed out at `720s` on A30 (`1543049`) |
| `nlpkkt240` (`np=4`) | `optB_wave` (`1543049`, A30) | timeout (`>720s`) | `>720s` | `166.0s` fold | — | — | `cut=624,267`; 3 BFS seeds took `132.6s` |
| `nlpkkt240` (`np=4`) | **`optB_ml` (`1543052`, A30)** | **`433,098`** | **`692.9s`** | **`69.4s`** | **`18.39 GiB`** | `2.04 GiB` | **Finished cleanly on `edu01`**; `1,014` V core took `108 ms`; **`>2.1×` less RSS** |

### Verified Decisions & Mistakes Discovered (`M9`–`M11`)
1. **Option A (`--star-sink-role 1 --spoke-contract 1 --star-absorb 1`) rejected as default:** Even after fixing the `O(n²)` loop (`M7`), Option A degraded `uk-2002` cut by **`+81.0%`** (`31,090 -> 56,264`), degraded local `rmat14` (`85 -> 98`), and timed out (`>600s`) on `arabic-2005` while still stalling with `3.03M–3.49M` vertices in serial Rank-0 `[PHG_LV]` (`104.1s–267.1s`). Keep disabled (`0`) by default.
2. **M9 — `c_max` `std::min` vs. `std::max` bug in `dist_fold_bisect` (`mpi_refine.cpp:1300`) + Missing Isolate Packing (`mpi_coarsen.cpp`):**
   - **Symptom (`1543052`):** `optB_ml` stalled early at `levels=6, coarse_n=346,636` (`uk-2002`) and `levels=6, coarse_n=371,199` (`arabic-2005`) — falling back to `run_dist_gggp_init` on `~350K` vertices instead of shrinking to `<= 2,048` and running exact SSSP+FM+flow (`fold_solve_serial`), explaining the `31,090 -> 46,077` cut gap on `uk-2002`.
   - **Root Cause:** `dist_fold_bisect` computed `min(W/320, 0.02*W)` instead of `c_max_of` (`max(W/320, 0.02*W)` — **6.4× smaller** cluster cap), AND `dist_linear_phg_coarsen_once` lacked `phg_cluster_level`'s degree-0 isolate packing (`lsh_cluster.cpp:2040`), leaving `~340K` dangling isolated supernodes unpacked while serial `[PHG_LV]` kept shrinking `609K -> 292K -> ... -> 727`.
3. **M10 — Uncapped Jet Rounds on Dense Coarse Nets (`aff-orkut` `uncoarsen=179.6s`, `init=56.3s`):**
   - **Symptom (`1543052`):** On `aff-orkut`, `ml` shrank vertices `605,693 -> 2,030 -> 320`, yet `2,030` vertices still retained `1,535,336` distinct hyperedges (`16.90M` pins). `fold_solve_serial` spent `56.3s` running `16` init seeds on Rank 0, and `uncoarsen` spent `179.6s` across `7` levels.
   - **Root Cause:** `mpi_jet_par.cpp:822` only applied `jet_fine_rounds` when `g.n > core * 32` (`10,240`), letting `2K–10K` vertex coarse levels with `1.54M–2.31M` nets run all `20` rounds across `7` levels (`ropt.jet_fine_rounds = max(8, opt.jet_fine_rounds)`), while `parallel_fold_seeds` defaulted to `false`.
4. **M11 — Local Verification of `ml` v2 Fixes (5 Graph Structures, `np=4`, CPU):**
   Fixed all three (`c_max_of` + lossless deterministic local-slice isolate packing + `jet_fine_rounds=4` for intermediate `ml` levels / `g.nnets > 100K` + parallel seed eval above `200K` core pins, `ctest` `5/5` passed `14.95s`):
   - **`random` (`16K` V):** Bit-exact `cut=11,834` (`hash=7169936605249814557`), `2,566ms` (`base=2,616ms`).
   - **`dense` (`2K` V, `avg=24`):** Bit-exact `cut=1,969` (`hash=448082817943510504`), `201ms` (`base=200ms`).
   - **`rmat14` (`16K` V):** `base=100` (`1,975ms`), `ml_v2=111` (`2,189ms`, shrank `3,776 -> 850 <= 2,048` in `1` level).
   - **`rmat16` (`65K` V):** `cut=0` (both), `ml_v2` cut `ms_local` **`1,738ms -> 1,296ms` (`-25.4%`)**, `ms_total` `8,896 -> 8,477ms`, `peak_rss` `256.4 -> 232.1 MB` (`12,603 -> 694` in `2` distributed levels).
   - **`hub16` (`16K` V, single `16K`-pin star):** **`cut=1` (`ms_total=26ms` vs `4,167ms` base -> `160×` faster!; `ms_local=9ms`, `peak_rss=26.6 MB` vs `43.3 MB`, `-38.5%`)**.
   - **Upgrade Policy:** Keep `--compact-stack 1` enabled by default (`100%` bit-exact parity, `-36.7%` to `-60%` host RSS). Keep `--star-sink-role 0` / `--spoke-contract 0` off by default. Keep `--dist-fold 0` as default until `ml` v3 is benchmarked on `baldo`.
5. **M12 — Rank-0-Only `!hier.empty()` Collective Mismatch & `0.02*W` Hub Bloat (`1543058`, `opt-ml-v2`):**
   - **Symptom (`1543058`):** `uk-2002 np=8` passed (`134.8s`, `3.46 GiB/rank`, `levels=9`, `coarse_n=2,266`), **but** regressed cut (`43,735 -> 54,409`); meanwhile all `np=4` runs that reached `fold_solve_serial` failed (`uk-2002 np=4` timed out `rc=124`; `arabic-2005`, `aff-orkut`, `nlpkkt240` exited `rc=15` right after `[PHG_LV]`!).
   - **Root Cause 1 (Collective Mismatch):** `fold_solve_serial` (`mpi_refine.cpp:1224`) guarded `evaluate_fold_seeds_parallel` with `&& !hier.empty()`, where `hier` is **only populated on Rank 0** — so Rank 0 entered `evaluate_fold_seeds_parallel` (`MPI_Bcast meta[7]`) while Ranks 1–3 skipped straight to `MPI_Bcast(part.data())`. Fixed by broadcasting `init_ctrl[2] = {par_seeds, nseeds}` unconditionally from Rank 0 (`MPI_Bcast`), and adding `eval_dist_mpi_bench --parallel-fold-seeds 1` local regression tests (5/5 `ctest` `15.80s` + 5 structures).
   - **Root Cause 2 (`0.02*W` Cap Too Loose):** Loosening `c_max` 6.4x (`W/320 -> 0.02*W`) on `uk-2002` let distributed coarsening merge hubs up to `2%` of the whole graph across 9 levels (`cut=43,735 -> 54,409`). Fixed in `ml` v3: restore `min(W/320, 0.02*W)` cluster granularity + keep lossless isolate packing (`small_thresh = max(core*8, 4096)`) + use `4` Jet rounds only when `nnets > 500K` (`6` otherwise).

---

## 9. Job `1543060` (`opt-ml-v3` on `edu01`, `2× A30`, Commit `33f3395`) — Verified End-to-End Results

With all `M9`/`M10`/`M12` fixes active (`Rank-0 MPI_Bcast init_ctrl`, `W/320` cap, lossless isolate packing to `small_thresh=4096`, `6` vs `4` Jet rounds), **all 5 giant benchmarks completed (`rc=0`, `balanced=1`, `ok=1`) reaching `coarse_n=320`**:

| Matrix (`k=2`, `np`) | Baseline (`1542958`/`1543049`) | `optB` `wave` (`1543049`) | `optB` `ml` v1 (`1543052`) | **`optB` `ml` v3 (`1543060`)** | Delta (`ml` v3 vs. Baseline) |
|---|---|---|---|---|---|
| **`uk-2002`** (`np=4`) | **`31,090`** \| `261.4s` \| `5.12 GiB` | `325,473` \| `177.2s` | `46,077` \| `179.6s` | **`42,566`** \| **`200.4s`** (`ms_local=65.5s`) \| `5.33 GiB` | `2.6×` faster `ms_local` (`-23%` total); `+36.9%` cut |
| **`uk-2002`** (`np=8`) | `ms_local ~172s` (flat) | `326,560` \| `135.5s` | `43,735` \| `139.5s` | **`45,122`** \| **`137.3s`** (`ms_local=43.8s`) \| **`3.47 GiB`** | **`1.90×` faster** than `np=4` base; `1.50×` `ms_local` scaling; `-32%` RAM |
| **`arabic-2005`** (`np=4`) | **`9,071`** \| `374.3s` \| `15.80 GiB` | `656,224` \| `213.4s` | `11,394` \| `347.8s` | **`9,470`** \| **`224.2s`** (`ms_local=71.9s`) \| **`9.45 GiB`** | **`1.67×` faster total (`4.0×` `ms_local`)**, **`-40.2%` RAM**, within **`+4.4%` cut** (`69.3×` vs `wave`) |
| **`aff-orkut`** (`np=4`) | **`71,645`** \| `404.5s` \| `9.55 GiB` | `586,428` \| `185.5s` | `81,734` \| `395.3s` | **`81,982`** \| **`340.1s`** (`ms_local=191.9s`) \| **`4.83 GiB`** | **`1.19×` faster** (`-64.4s`), **`-49.4%` RAM**, `+14.4%` cut (`7.15×` vs `wave`) |
| **`nlpkkt240`** (`np=4`) | `413,321` (L40S; A30 **timeout**) \| `38.7–40 GiB` | **timeout** (`624,267`) | `433,098` \| `692.9s` | **`430,234`** \| **`718.3s`** (`ms_local=68.7s`) \| **`18.36 GiB`** | **Completes on A30 (`18.36` vs `~40 GiB`, `>2.1×` less RAM)**, `+4.1%` cut (`-31.1%` vs `wave`) |

### Final Parameter Policy (Grounded in `1542958`–`1543060`)
1. **`compact_stack = true` (Default ON):** Proven `100%` bit-exact parity across every local & cluster run; saves `36.7%–60%` host CPU RAM with zero downside.
2. **`star_sink_role = false` / `spoke_contract = false` (Default OFF):** Rejected as default (`uk-2002` `+81.0%` cut regression, `arabic-2005` `>600s` timeout, still dumps `3M+` vertices on Rank 0).
3. **`dist_fold_mode = "ml"` (Default mode when `--dist-fold 1`), `dist_fold = false` (Quality-first default):** Whenever distributed coarsest partitioning (`--dist-fold 1`) is enabled, `"ml"` is now the default strategy (replacing `"wave"` so callers never hit `wave`'s `8×–72×` cut collapse). `dist_fold = false` stays the quality-first default because Rank-0 serial `PHG_LV` still retains a `-27%` (`31,090` vs `42,566`) cut edge on `uk-2002`, while `--dist-fold 1` is the recommended high-scale mode when memory (`~50%` RAM savings), `np=4 -> 8+` scaling, or speed on `arabic-2005`/`aff-orkut`/`nlpkkt240` are needed.

### M13. `ml` v4 Negative Result (`O(k²)` Owned-Net Shipping + Tentative GPU Hub Step, Job `1543063`, Reverted)
- **Hypothesis tested (`7e04100`):** Tried to improve `uk-2002` cut (`42,566 -> ~31K`) by: (a) emitting `O(k²)` all-pairs (`!is_sink(r) && is_sink(u)`) scores on `2 <= |roots| <= 32` `owned_pins` inside `dist_linear_phg_coarsen_once`, (b) tentatively calling `coarsen_once(gpu_hub_sample=64)` before fallback unless shrink `>= 15%`, and (c) adding intermediate `band_fm_polish`. Locally on `rmat14`/`rmat16`, cut improved (`rmat14` `99 -> 89` in `497ms`, `rmat16` `cut=0` in `1,027ms`), **proving why synthetic `rmat14` alone can mislead for `aff-orkut`/`uk-2002`!**
- **Verified Failure on `baldo` (`1543063`, `edu01`, `2× A30`):**
  - `uk-2002 np=4`: cut degraded **`42,566 -> 55,791`** (`+31.1%` worse!) and stalled early at **`coarse_n = 8,664`** (failing to reach `4,096` serial core).
  - `uk-2002 np=8`: **timed out (`rc=124` at `500s`)** vs. `137.3s` in `ml` v3.
  - `arabic-2005 np=4`: cut worsened (`9,470 -> 9,597`), stalled early at `coarse_n = 5,438` (vs. `320`), and slowed **`224.2s -> 333.9s`** (`+49%` slower!).
  - `aff-orkut np=4`: **timed out (`rc=124` at `600s`)** vs. `340.1s` in `ml` v3 (job cancelled during `nlpkkt240` once all 4 prior tests regressed).
- **Root Causes Diagnosed:**
  1. **Dense `O(k²)` triplet explosion on `owned_pins`:** On graphs with millions of size `10..32` nets (`aff-orkut`, reduced `uk-2002`), emitting `(k/2)²` `ship_scores` triplets per net multiplies `alltoallv` + sort volume by up to `~256×`, blowing the `500s–600s` budgets. Furthermore, skipping `!is_sink(u)` sinks during pairwise emission slowed contraction enough that `uk-2002` (`8,664`) and `arabic-2005` (`5,438`) hit the `<2%` stop above `small_thresh=4,096` and fell back to `run_dist_gggp_init`.
  2. **Tentative `coarsen_once` rejection tax:** Running `collect_sampled_hub_pins` + `cluster_rounds` and discarding results below `15%` shrink burnt redundant setup/communication time on `arabic-2005` and `uk-2002 np=8`.
- **Conclusion:** Reverted back to proven `ml` v3 (`29d25cb`). Future quality upgrades for `ml` must stay strictly **`O(pins)` per rank** — e.g., **global GPU Weighted MinHash coarsening** (sorting vertices by `K` MinHash buckets so `O(n log n)` replaces `O(k²)`) and **GPU 2-hop colored boundary FM** — rather than shipping `O(k²)` score pairs over MPI or retrying rejected coarsen passes.

---

## 10. Multi-Structure Local & Cluster Prototype Matrix (`1543067`, `1543069`, Commit `8bcdf91`)

To avoid overfitting to web crawls and to eliminate Rank-0 serialization across all graph topologies, we tested multiple `O(pins)` distributed coarsening and coarsest-bisection designs across **6–7 diverse structures locally** (3D 27-pt FEM `mesh3d_32`, dense overlapping `bipart_8k`, web-crawl hubs `web_32k`, sparse `100K` crawl `crawl_100k`, `rmat14`/`rmat16`, `hub16`) and validated the viable contenders on **`baldo` (`edu01`, `2× A30`)**:

### M14. Negative Prototype Results (Local Multi-Structure + Job `1543067`)
1. **`ml_cfm` (2-hop Colored Boundary FM, local `np=4`):** Matched `ml` cuts (`0` improvement) with extra graph coloring overhead; rejected and removed.
2. **`ml_sketch` (8K-Net Core Proxy, local `np=4`):** Cut `bipart_8k` time `-33.5%` and host RSS `-41%` (`53,973` cut), **but** regressed sparse `rmat16` (`cut=0 -> 40`) — rejected as a non-general dataset-specific patch and removed.
3. **`ml_mh` / `ml_mh_diff` (Weighted 4-Hash MinHash Pairwise LSH Coarsening, `037e761`, Job `1543067`):**
   - **Misleading local `32K` signal:** Locally beat Rank-0 `base` on `mesh3d_32` (`2,095` `np=4`, `2,048` optimal `np=8`) and `web_32k` (`2,446`), kept `cut=0` on `rmat16`, and reduced `bipart_8k` RSS `-36%` (`54,949`).
   - **Verified cluster failure (`1543067`):** Because 1-to-1 bucket matching shrinks slowly (`~12%–14%/level` vs. `~3.5×/level` star absorption in `owner_pair_round`), all 4 tested cluster runs hit `levels=20` and stalled early:
     - `uk-2002 np=4`: `coarse_n=359,470`, `cut=67,422`, `240.0s` (`ms_local=122.4s`, `uncoarsen=88.6s`)
     - `uk-2002 np=8`: `coarse_n=359,275`, `cut=72,090`, `209.3s` (`ms_local=116.7s`)
     - `arabic-2005 np=4`: `coarse_n=721,284`, `cut=69,346`, `308.5s` (`ms_local=156.4s`)
     - `aff-orkut np=4`: `coarse_n=55,784`, **timed out (`rc=124` at `600s`; `ms_local=456.2s`)** — job cancelled cleanly.
   - **Local reproduction & ablation (`crawl_100k`, `V=100K`, `E=83.7K`):** `crawl_100k` reproduced the exact `levels=20` stall (`cn=1,018`, `cut=6,149–6,207`). Lowering MinHash overlap threshold to `min_ov=1` on passes `2–3` still stalled (`levels=19`, `cn=989`, `6,017–6,113`) while degrading `bipart_8k` (`54,949 -> 58,044`) and `mesh3d_32` (`2,095 -> 2,250`). Removed `dist_minhash_coarsen_once` (`8bcdf91`).

### M15. Coherent Linear PHG Upgrade (`ml` v5) + Zero-Rank-0 Spectral/Dipole Diffusion (`ml_diff`, Commit `8bcdf91`, Job `1543069`)
Keeping the fast star-contraction `dist_linear_phg_coarsen_once` engine, `8bcdf91` added: (a) sink-pruning in `emit_pair_score` (`50%` fewer discarded `is_sink` sends), (b) exact heavy-edge scoring on small nets (`|roots| <= 6`) + dual anchors `(a0, a1)` for `|roots| > 6`, and (c) in `ml_diff`, **zero Rank-0 coarsest solve** using Normalized Laplacian Diffusion (2 random Fiedler seeds + 1 geodesic harmonic electrical dipole seed between `(s0, s1)` + 1 discrete 2-source GGGP seed):

- **Local Verification (`ctest 5/5` passed in `14.00s`, `np=4`, `COMMON_FAST` flags):**
  - `crawl_100k`: `base=5,904` (`686ms`), `ml` v5=`5,938` (`709ms`), `ml_diff`=`6,015` (**`573ms`**, `loc=91ms`)
  - `bipart_8k`: `base=53,930` (`643ms`, `108.7MB`), `ml` v5=`53,903`, `ml_diff`=`53,997` (**`497ms`**, **`76.7MB` `-29.4%` RAM**)
  - `mesh3d_32`: `base=2,190` (`3,547ms`), **`ml_diff=2,153` (`1,033ms`, `3.4×` faster and better cut!)**
  - `web_32k`: `base=2,466` (`1,736ms`), **`ml_diff=2,458` (`1,630ms`, `loc=61ms` vs `207ms`)**
  - `rmat16`: `base=0` (`2,497ms`, `80.4MB`), `ml_diff=0` (**`1,321ms`, `loc=182ms` vs `1,360ms`, `-30%` RAM**)

- **Cluster Results on `baldo` (`1543069`, `edu01`, `2× A30`) vs. `ml` v3 (`1543060`) & Baseline:**

| Matrix (`k=2`, `np`) | Baseline (Rank-0) | `ml` v3 (`1543060`) | `ml` v5 (`1543069`) | **`ml_diff` (`1543069`, Zero Rank-0)** |
|---|---|---|---|---|
| **`uk-2002`** (`np=4`) | **`31,090`** \| `261.4s` \| `5.12 GiB` | `42,566` \| `200.4s` (`65.5s` loc) \| `5.33 GiB` | `43,336` \| `174.0s` (`56.5s` loc) | `43,213` \| **`136.4s` (`45.5s` loc, `1.92×` faster)** \| `5.32 GiB` (`coarse_n=3,339`) |
| **`uk-2002`** (`np=8`) | `ms_local ~172s` (flat) | `45,122` \| `137.3s` (`43.8s` loc) \| `3.47 GiB` | `43,394` \| **`136.5s`** \| `3.46 GiB` | **`42,529`** \| `140.3s` (`45.9s` loc) \| **`3.46 GiB`** (`coarse_n=3,200`) |
| **`arabic-2005`** (`np=4`) | `9,071` \| `374.3s` \| `15.80 GiB` | `9,470` \| `224.2s` (`71.9s` loc) \| `9.45 GiB` | `9,083` \| `333.1s` (`105.5s` loc) | **`7,207` (`-20.5%` vs base!)** \| `225.9s` (`71.2s` loc) \| `9.45 GiB` (`coarse_n=3,487`) |
| **`aff-orkut`** (`np=4`) | **`71,645`** \| `404.5s` \| `9.55 GiB` | `81,982` \| `340.1s` (`191.9s` loc) \| `4.83 GiB` | **`80,165`** \| **`242.1s`** (`136.7s` loc, Rank-0 init `20.6s`) \| `4.82 GiB` | **`80,179`** \| `327.6s` (`184.9s` loc) \| **`4.16 GiB` (`-56.4%` vs base!)** (`coarse_n=892`) |
| **`nlpkkt240`** (`np=4`) | `413,321` (L40S; A30 timeout) | **`430,234`** \| **`718.3s`** (`68.7s` loc) \| `18.36 GiB` | timeout (`>950s`; `ms_local=103.3s`, `fold_cut=512,346`) | timeout (`>950s`*; `ms_local=105.8s`, `coarse_n=3,800`, `fold_cut=613,895`) |

*\*Note on `nlpkkt240` (`1543069`): `edu01` also experienced severe outer-coarsen `arb` slowdown vs `1543060` (`361ms -> 3,535ms` per late pass, adding `~300s` outside `dist_fold`), while inside `dist_fold` dual-anchor `(a0, a1)` increased `ms_local` (`68.6s -> 103.3s–105.8s`) and diffusion at `3,800` V on high-diameter 3D FEM raised intermediate cut (`499,112 -> 613,895`).*

### Key Lessons & Remaining Open Questions
1. **`ml_diff` eliminated Rank-0 completely and proved huge wins on irregular giant graphs:** On `arabic-2005`, `ml_diff` beat full Rank-0 baseline cut by **`-20.5%`** (`7,207` vs `9,071`) in `1.66×` less time and `-40.2%` RAM; on `uk-2002`, it cut total runtime nearly **2×** (`261.4s -> 136.4s`) at `np=4`; on `aff-orkut`, it hit `80,179` (`-1,803` vs `ml` v3) while dropping RAM **`-56.4%`** (`9.55 -> 4.16 GiB`).
2. **Why `ml` v3 remains the safer default (`--dist-fold-mode ml`) until 3D FEM & `uk-2002` cut gaps are closed:**
   - Dual-anchor `(a0, a1)` slowed `nlpkkt240` `dist_fold` (`68.6s -> 103.3s`) without helping `uk-2002` (`43.3K` vs `42.5K`).
   - `ml_diff` stopped coarsening at `~3,200–3,800` vertices because cluster weight saturation (`weight[a] + weight[b] > c_max = W/320`) froze merges — fine for crawls/bipartite, **but** 24 diffusion steps at `3,800` vertices cannot span a high-diameter 3D FEM mesh (`nlpkkt240` `fold_cut=613,895` vs `499,112`).
3. **Competitor Context Honesty (`comp-scale-1542936` + `docs/16` Section 1):**
   - Zoltan (`np=4`), Parkway (`np=4`), and Mt-KaHyPar (`8t`) have **direct measurements on the 28-pair `comp-scale-1542936` benchmark** (up to `50.9M`-V `europe_osm`, `16.8M` `delaunay_n24`, `4.8M` `soc-LiveJournal1`) plus `aff-orkut` (both Mt-KaHyPar presets timed out at `240.1s`), **not** yet on `uk-2002`, `arabic-2005`, or `nlpkkt240` (where `comp-scale-1542936` hit its time limit).
   - Where `louvain_fast` already stalls above `dist_fold_min_n = 65,536`, `ml` v3 / `ml_diff` apply cleanly without changing medium-graph behavior (`0.687×` cut / `3.12×` speed vs Parkway; `0.983×` cut / `1.25×` speed vs Zoltan; `aff-orkut` completes where Mt-KaHyPar times out).

---

## 11. Held-Out `50.9M`-V `europe_osm`, FEM Shrink Fix, & Giant Competitor Run (`30fc682`, Job `1543071`)

To address the `nlpkkt240` `ml_diff` slowdown/cut gap (`1543069`) without dataset-specific tuning and to test generalization on an unseen graph family, `30fc682`:
1. Reverted `(a0, a1)` dual-anchor emission for `|roots| > 6` back to single anchor `a0` (keeping exact `<= 6` net scoring and `is_sink` send-pruning),
2. Applied Rank-0's `c_max_of(tot_w)` cap only below `ref.n <= 8,192` inside `ml_diff` so weight variance does not stall coarsening at `~3,800` V, and
3. Increased Laplacian diffusion sweeps from `24` to `48` on compact cores (`n <= 4,096`).

### Local 6-Topology Verification (`ctest 5/5` passed in `11.95s`, `np=4`, `COMMON_FAST`)
- **`grid2d_64k`** (unseen `256×256` planar grid): Default `--min-shrink-pct 0.04`: exact tie `330` (`157ms` vs `174ms`); forced into `dist_fold` (`0.20`): shrank `4,802 -> 373`, `cut=339` vs `317` (`168ms`).
- **`mesh3d_32`**: **`2,066`** (beats Rank-0 `base=2,190`, `cn=305`, `985ms` vs `3,541ms`).
- **`bipart_8k`**: **`53,928`** (beats `base=53,930`, `cn=152`, `63.9MB` vs `106.4MB` `-40%` RAM).
- **`web_32k`**: **`2,459`** (beats `base=2,466`, `39ms` local vs `206ms`).
- **`rmat16`**: `0` (`175ms` local vs `1,369ms`, `-27%` RAM).
- **`crawl_100k`**: `ml=5,904` (exact tie with `base`), `ml_diff=6,002` (`cn=311`, `618ms`).

### Cluster Job `1543071` Results (`edu01`, `2× A30`)

#### Part 1: Direct Competitors at `np=4` / `8t` (`180s–210s` Caps from `eval_competitors_and_scaling.sbatch`)
- **`aff-orkut-user2groups` (`2.32M` V, `15.3M` nets):** Zoltan (`np=4`, `211.1s`), Parkway (`np=4`, `196.5s`), Mt-KaHyPar `default` (`8t`, `210.1s`), Mt-KaHyPar `quality` (`8t`, `210.1s`) **all timed out (`rc=124`)**.
- **`uk-2002` (`18.5M` V) & `arabic-2005` (`22.7M` V):** All four timed out (`rc=124` at `210s–244s`).
- **`nlpkkt240` (`27.99M` V):** **Mt-KaHyPar `default` (`8t`) finished in `191.3s` (`part_ms=172.3s`) with `cut=292,194` (`imb=0.00661`)**; Zoltan (`np=4`), Parkway (`np=4`), and Mt-KaHyPar `quality` (`8t`) timed out at `210s–238s`.
*(Note: `np=4 / 210s` caps reflect equal-rank CPU comparison on an `8`-CPU slice; see Job `1543086` / `1543087` below for `np=8, 16` Zoltan, `np=8` Parkway, and `600s` Mt-KaHyPar `8t` scaling results.)*

#### Part 1b: Higher-Concurrency & Extended-Timeout Competitor Benchmarks (Jobs `1543086` & `1543087`, `edu01`, `Zoltan np=8, 16` at `450s`, `Parkway np=8` at `360s`, `Mt-KaHyPar 8t` at `600s`)
| Matrix (`k=2`) | Zoltan PHG (`np=8`, `450s`) | Zoltan PHG (`np=16`, `450s`) | Parkway (`np=8`, `360s`) | Mt-KaHyPar `default` (`8t`, `600s`) | `dist-patoh` **`ml_diff`** (Zero-Rank-0) | `dist-patoh` **`ml`** (Rank-0 at `320`) |
|---|---|---|---|---|---|---|
| **`aff-orkut-user2groups`** (`2.32M` V, `15.3M` nets) | **`68,905` (`240.7s`)** | TIMEOUT (`451.1s`) | TIMEOUT (`376.2s`) | **`72,283` (`302.8s`)** | `80,072` (`276.6s`, **`4.05 GiB`**) | `80,165` (`242.1s`, `4.82 GiB`) |
| **`nlpkkt240`** (`27.99M` V, `760.6M` pins) | TIMEOUT (`452.0s`) | TIMEOUT (`451.1s`) | TIMEOUT (`418.6s`) | **`292,194` (`191.3s`)** | `446,319` (`700.2s`, `17.74 GiB`) | `430,234` (`468.9s` in `1543060`) |
| **`uk-2002`** (`18.52M` V, `298.1M` pins) | TIMEOUT (`451.0s`) | TIMEOUT (`451.1s`) | TIMEOUT (`394.7s`) | **`40,518` (`151.7s`)** | **`42,529` (`140.3s` `np=8`, `3.46 GiB`)** / `42,835` (`133.4s` `np=8`) / `43,213` (`136.4s` `np=4`) | `43,336` (`174.0s` `np=4`) |
| **`arabic-2005`** (`22.74M` V, `640.0M` pins) | TIMEOUT (`451.0s`) | TIMEOUT (`451.1s`) | `to_hgr_fail` (`rc=1`) | TIMEOUT (`600.2s`) | **`7,207` (`225.9s`, `9.45 GiB`)** / `8,094` (`315.3s`, **`8.45 GiB`**) | `9,083` (`333.1s`) |
| **`europe_osm`** (`50.91M` V, `108.1M` pins) | `429` (`147.3s` `np=4`) | — | TIMEOUT (`195.8s` `np=4`) | `588` (`65.0s`) | **`503` (`95.7s`, `9.66 GiB`)** | **`434` (`144.8s`, `9.66 GiB`)** |

#### Part 2 & 3: Held-Out `50.9M`-V `europe_osm` + Fixed `ml_diff` & `ml` (`rc=0` on all 8 runs)
| Matrix (`k=2`, `np`) | Config (`30fc682`, `1543071`) | `coarse_n` | Cut | `ms_total` | `ms_local` | Host RSS / rank | Key Comparison |
|---|---|---:|---:|---:|---:|---:|---|
| **`europe_osm`** (`50.9M` V, `np=4`) | **`ml_diff`** (Zero Rank-0) | `305` | **`503`** | **`95.7s`** | **`1.57s`** | `9.66 GiB` | **Beats Mt-KaHyPar `588` (`-14.5%`) & `1.54×` faster than Zoltan (`147.3s`, `429`)** |
| **`europe_osm`** (`50.9M` V, `np=4`) | **`ml`** (Rank-0 at `320`) | `320` | **`434`** | `144.8s` | `2.16s` | `9.66 GiB` | Within `+1.2%` of Zoltan (`429`), `-26.2%` vs Mt-KaHyPar (`588`) |
| **`uk-2002`** (`np=4`) | `ml_diff` (`c_max_of` `<8192`) | `1,466` | `48,322` | `166.4s` | `49.7s` | `4.82 GiB` | Regressed vs `1543069` `ml_diff` (`43,213` / `136.4s`) — `0.02*W` bloated coarse web hubs |
| **`uk-2002`** (`np=8`) | **`ml_diff`** | `1,400` | **`42,835`** | **`133.4s`** | **`40.2s`** | **`3.46 GiB`** | `-2,287` better cut than `ml` v3 (`45,122`), fastest `uk-2002` wall time |
| **`arabic-2005`** (`np=4`) | **`ml_diff`** | `1,303` | **`8,094`** | `315.3s` | `84.9s` | **`8.45 GiB`** | **`-10.8%` cut vs Baseline `9,071`**, **`-46.5%` RAM** |
| **`aff-orkut`** (`np=4`) | **`ml_diff`** | `443` | **`80,072`** | **`276.6s`** | `151.2s` | **`4.05 GiB`** | Best `ml` cut (`80,072` vs `81,982`), **`-57.5%` RAM**, zero Rank-0 |
| **`nlpkkt240`** (`np=4`) | **`ml_diff`** | `213` | **`446,319`** | **`700.2s`** | **`61.9s`** | **`17.74 GiB`** | **`dist_fold` cut dropped `105.8s -> 61.9s`**, `fold_cut` **`613,895 -> 518,986`**, `final 446,319 < ml` (`468,462`) |
| **`nlpkkt240`** (`np=4`) | `ml` | `320` | `468,462` | `685.7s` | `62.1s` | `17.75 GiB` | Regressed vs `ml` v3 (`430,234` in `1543060`) due to `exact <= 6` / `is_sink` changes on coarse levels |

---

## 12. Transient Flat Incident-Net CSR (`--dist-fold-exact 1`, Commit `22f117c`, Job `1543108`)

To test whether exact multi-net 2-hop heavy-edge rating (`sum w(e)/(|e|-1)` over owned nets `|e| <= tau_net` via transient `collect_small_pins_for_level(g)` + `TouchAcc` per active `dist_fold` level) closes the `uk-2002` and `aff-orkut` cut gap without extra peak RSS, commit `22f117c` added `--dist-fold-exact` (`1` vs `0`) in `dist_linear_phg_coarsen_once` (`mpi_coarsen.cpp:2626-2905`).

### Local 7-Structure Multi-Seed Verification (`np=4`, `ctest 5/5` passed in `13.86s`)
- **`crawl_100k`** (3 seeds): `ml` `ex1` improved all 3 seeds (`5,908 -> 5,903`, `5,960 -> 5,937`, `5,990 -> 5,910`) and `ml_diff` `ex1` improved all 3 seeds (`6,110 -> 5,946`, `6,096 -> 6,060`, `6,041 -> 6,014`) with faster `ms_local`.
- **`mesh3d_32`** (3 seeds): `ml` `ex1` beat `ex0` on 2 of 3 seeds (`2,126 -> 2,118`, `2,336 -> 2,112`) and `ml_diff` `ex1` cut seed 1 `3,310 -> 2,600` and seed 3 `2,816 -> 2,170`.
- **`bipart_8k`, `web_32k`, `grid2d_64k`, `rmat16`, `hub16`**: All balanced (`rmat16 cut=0`, `bipart_8k ~53,900`, `web_32k ~2,440`, `grid2d_64k ~329–352`), with peak RSS unchanged or lower (`-8%` on `bipart_8k` `ml`).

### Cluster Job `1543108` Results (`edu01`, `2× A30`)

| Matrix (`k=2`, `np`) | Mode | `--dist-fold-exact` | `levels` / `coarse_n` | Intermediate `fold_cut` | Final Cut | `ms_total` | `ms_local` | Host RSS / rank | Finding |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`uk-2002`** (`np=4`) | **`ml`** | **`1` (Exact CSR)** | `9` / `320` | **`39,433`** | **`35,814`** | **`130.8s`** | `42.4s` | **`4.73 GiB`** | **`-22.5%` cut (`-10,397`) vs `ex0` (`46,211`)! Beats Mt-KaHyPar `8t` (`40,518` in `151.7s`) by `-11.6%` cut & `-13.8%` time!** |
| **`uk-2002`** (`np=4`) | `ml` | `0` (1-anchor) | `8` / `320` | `50,214` | `46,211` | `129.4s` | `39.8s` | `4.83 GiB` | Same-job `ex0` baseline (`+100 MiB` higher RSS than `ex1`) |
| **`uk-2002`** (`np=4`) | `ml_diff` | `1` (Exact CSR) | `12` / `1,379` | `50,215` | **`44,345`** | **`134.0s`** | `42.6s` | **`4.73 GiB`** | **`-3,977` cut (`-8.2%`) & `-32.4s` faster** vs `1543071` `ml_diff` (`48,322` / `166.4s`) |
| **`uk-2002`** (`np=8`) | `ml_diff` | `1` (Exact CSR) | `13` / `1,390` | `58,401` | `54,074` | `134.2s` | `39.7s` | `3.46 GiB` | Regressed vs `ex0` (`42,835`): `c_max_of` cap relief (`<8192`) + exact sink preference created imbalanced coarse hubs at `np=8` |
| **`aff-orkut`** (`np=4`) | `ml_diff` | `1` (Exact CSR) | `11` / `467` | `111,289` | `80,313` | `327.9s` | `181.3s` | `4.34 GiB` | Unchanged vs `ex0` (`80,072`) — see root-cause diagnosis below |
| **`aff-orkut`** (`np=4`) | `ml` | `1` (Exact CSR) | `8` / `320` | `111,287` | `80,313` | `345.5s` | `203.1s` | `4.79 GiB` | Added 2 extra levels (`8` vs `6`, `+69s`) with identical cut |
| **`aff-orkut`** (`np=4`) | **`ml`** | **`0` (1-anchor)** | `6` / `320` | `111,121` | **`80,068`** | **`237.0s`** | **`134.0s`** | `4.75 GiB` | Fastest `aff-orkut` `dist-patoh` run (`237.0s`, matching Zoltan `np=8` `240.7s` and `1.28×` faster than Mt-KaHyPar `302.8s`) |
| **`arabic-2005`** (`np=4`) | `ml_diff` | `1` (Exact CSR) | `12` / `1,354` | `10,754` | **`9,058`** | `315.1s` | `88.1s` | **`8.45 GiB`** | Beats Rank-0 baseline (`9,071`, `15.80 GiB`), though higher than `ex0` (`8,094` / `7,207`) |
| **`europe_osm`** (`np=4`) | **`ml`** | **`1` (Exact CSR)** | `5` / `320` | `539` | **`480`** | **`102.9s`** | **`1.56s`** | `9.66 GiB` | **`1.41×` faster than `ex0` `ml` (`144.8s`)**, beats Mt-KaHyPar (`588`) by **`-18.4%`** |
| **`europe_osm`** (`np=4`) | `ml_diff` | `1` (Exact CSR) | `7` / `451` | `763` | `649` | `143.0s` | `2.43s` | `9.66 GiB` | Stopped at `coarse_n=451` (vs `305` / `cut=503` in `ex0`) |
| **`nlpkkt240`** (`np=4`) | `ml_diff` | `1` (Exact CSR) | `9` / `14,065` | `555,449` | timeout (`951s`) | `>950s` | `101.5s` | — | Stalled at `coarse_n=14,065` (above `8,192` `c_max_of` threshold) vs `coarse_n=213` / `cut=446,319` in `ex0` |

### Root-Cause Diagnosis of Job `1543108`
1. **Why `--dist-fold-exact 1` (`ml`) achieved a massive breakthrough on `uk-2002` (`46,211 -> 35,814`, `-22.5%` cut, `130.8s`, `4.73 GiB`, beating Mt-KaHyPar `8t`'s `40,518` / `151.7s`):**
   - At the end of outer coarsening on `uk-2002` (`g_n = 7,299,217`), most web-hyperlink nets have `< 64` pins (`<= tau_net`), so exact 2-hop rating across shared small/medium nets immediately merged true web communities into `fold_cut = 39,433` (vs `50,214` with 1-anchor voting) at **zero extra peak memory (`4.73 GiB` vs `4.83 GiB`)**.
2. **Why `aff-orkut` (`80,313`) did not improve under `--dist-fold-exact 1`:**
   - Outer coarsening on `aff-orkut` (`cluster_rounds`, `mpi_coarsen.cpp:1500-1639`) **already uses exact 2-hop `SmallPins` (`|e| <= 64`) + `SampledHubPins` (`64 < |e| <= n/4`)** and only stops at `g_n = 605,693` when two consecutive outer levels shrink `< 4%` (`--min-shrink-pct 0.04`).
   - Why did outer coarsening stall at `605,693` on `aff-orkut`? Because in `cluster_rounds`, **`c_max = level_cap_of(g, opt.core)` (`2 * W / (n/2) = 4 * avg_w`)**, whereas at `g_n = 605,693` virtually every remaining active net on `aff-orkut` is a **sharded hub net (`|e| > hub_cap = 64`)** (`g.sharded[e] == 1`, stored in `g.hub_ids` rather than `g.owned_ids`)!
   - Since `collect_small_pins_for_level(g)` only collects non-sharded `g.owned_ids` with `net_size[e] <= tau_net (64)`, `SmallPins` has almost **zero** multi-vertex nets left at `g_n = 605,693` on `aff-orkut` — nearly all remaining nets are in `g.hub_ids` (`|e| > 64`) and still went through the 1-anchor hub path (`mpi_coarsen.cpp:2743-2822`)!
3. **Why `nlpkkt240` (`ml_diff`, `ex1`) stalled at `coarse_n = 14,065` (`fold_cut = 555,449` vs `213` / `518,986` in `ex0`):**
   - In `22f117c`, the exact scorer's tie-breaker (`sk > best_sink` in `mpi_coarsen.cpp:2895`) only preferred sink targets on *exact ties* (`s == best_s`), whereas `ex0` (`mpi_coarsen.cpp:2688, 2703`) **only emitted proposals toward sink anchors (`a0` chosen with `is_sink` priority)**. On regular 3D FEM (`nlpkkt240`), where adjacent cluster weights vary slightly, `ex1` proposed to non-sink neighbors (`my_target[d] >= 0`), which `owner_pair_round` (`mpi_coarsen.cpp:749`) restricted to 1-to-1 matching instead of star absorption, slowing per-level shrink so `ref.n` stopped at `14,065` (never reaching the `<= 8,192` `c_max_of` relief threshold!).

---

## 13. Iterations v2–v4: Hub Sampling Rejected, Multi-Level `band_fm_polish`, & Conditional Sink-First (`d5bd1a2`, `99ff381`, `5370378`, Jobs `1543116` / `1543119` / `1543120`)

### 13a. Rejected Experiment: `SampledHubPins` + Unconditional Sink-First (`d5bd1a2`, Job `1543116`, Cancelled After Diagnostics)
- **`SampledHubPins` inside `dist_linear_phg_coarsen_once` (`hub_k <= 128`):** Replicated sampled >64-pin hub lists across ranks, **adding `+2.9 GiB` host RSS on `aff-orkut` (`4.75 -> 7.55 GiB`)** while `aff-orkut` cut did not improve (`80,468` `ml` / `80,355` `ml_diff`, `fold_cut = 111,241–111,292`). That proved `aff-orkut`'s `~8K` gap vs Rank-0 (`71,645`) / Mt-KaHyPar (`72,283`) comes from sequential FM + max-flow refinement (`serial_fm_refine` + `flow_refine`) across `320 -> 605K` rather than hub pin sampling.
- **Unconditional sink-first (`if (sk != best_sink) better = sk;`):** Fixed `nlpkkt240` shrinkage (`coarse_n = 503`, `cut = 481,288` in `680.6s`, `dist_fold = 56.2s`), **but** forced `uk-2002` `ml` to pick low-score sink neighbors over tight multi-net community edges (`35,814 -> 58,240`, `coarse_n = 5,406`). Job `1543116` was cancelled early and `shubs` + `whfc_corridor_flow_refine` inside `dist_fold_bisect` (which caused an `8×` local slowdown `70ms -> 563ms` on `web_32k`) were removed.

### 13b. Multi-Level `band_fm_polish` (`last_band_n * 2.0`) & Pass-2 Sink-First Ablation (`99ff381` Job `1543119` vs `5370378` Job `1543120`)
- Commit `99ff381` dropped `shubs`, kept bounded `band_fm_polish` at every `2×` uncoarsening step + `l == 0`, and enabled `sink-first` on `pass >= 2` (Job `1543119`).
- Commit `5370378` refined `sink-first` to trigger on `pass >= 2` **only when Passes `0..1` stalled (`lvl_merges * 20 < n`)** (Job `1543120`, all 8 runs `rc=0`; local `ctest 5/5` passed in `10.07s` + 6-topology suite passed).

| Matrix (`k=2`, `np`) | `99ff381` (`1543119`, Pass-2 `sink-first`) Cut \| Time \| `coarse_n` \| RSS | `5370378` (`1543120`, Conditional `sink-first`) Cut \| Time \| `coarse_n` \| RSS | Key Takeaway |
|---|---|---|---|
| **`uk-2002`** (`ml`, `np=4`) | `46,257` \| `184.5s` \| `320` \| `4.73 GiB` | **`35,174` (`fold=38,557`)** \| `200.0s` \| `320` \| **`4.73 GiB`** | **Best `uk-2002` distributed cut yet: beats Mt-KaHyPar `8t` (`40,518`) by `-13.2%` (`-5,344` cut) & `ex0` (`46,211`) by `-23.9%`!** |
| **`uk-2002`** (`ml_diff`, `np=4`) | `45,594` \| `165.2s` \| `1,462` \| `4.72 GiB` | **`43,639` (`fold=48,347`)** \| `175.1s` \| `1,379` \| **`4.74 GiB`** | Best Zero-Rank-0 `np=4` `uk-2002` cut (`48,322` in `1543071` -> `43,639`) |
| **`uk-2002`** (`ml_diff`, `np=8`) | `44,209` \| **`131.3s`** \| `1,295` \| `3.46 GiB` | **`41,570` (`fold=45,564`)** \| **`137.1s`** \| `1,387` \| **`3.46 GiB`** | **Within `+2.6%` of Mt-KaHyPar `8t` (`40,518` in `151.7s`), faster (`137.1s`), Zero Rank-0, `3.46 GiB`/rank** |
| **`arabic-2005`** (`ml_diff`, `np=4`) | **`7,760` (`fold=8,779`)** \| **`207.8s`** \| `1,183` \| **`8.45 GiB`** | `8,418` \| `325.9s` \| `1,352` \| `8.45 GiB` | **Both beat Rank-0 baseline (`9,071`, `15.80 GiB`) by `-7.2%` to `-14.5%` cut & `-46.5%` RAM** (competitors all timeout/fail) |
| **`europe_osm`** (`ml`, `np=4`) | **`421`** (`imb=0.00094`) \| `140.9s` \| `320` \| `9.66 GiB` | `480` \| `148.5s` \| `320` \| `9.66 GiB` | **`421` beats Zoltan (`429`), Rank-0 baseline (`428`), and Mt-KaHyPar (`588`, `-28.4%`)** |
| **`europe_osm`** (`ml_diff`, `np=4`) | `562` \| **`97.2s`** \| `368` \| `9.66 GiB` | **`559`** \| `142.3s` \| `451` \| `9.66 GiB` | Both Zero-Rank-0 runs beat Mt-KaHyPar (`588`) on held-out 50.9M road network |
| **`aff-orkut`** (`ml_diff`, `np=4`) | **`80,288`** \| **`272.4s`** \| `466` \| **`4.34 GiB`** | `80,324` \| `296.2s` \| `467` \| **`4.27 GiB`** | **`-55.3%` RAM vs baseline (`9.55 GiB`)**, `1.11×` faster than Mt-KaHyPar (`302.8s`), `+11%` cut gap vs Rank-0 (`71,645`) / Mt-KaHyPar (`72,283`) |
| **`nlpkkt240`** (`ml_diff`, `np=4`) | `timeout` (`951s`, `fold=546,683` at **`362`** V) | `552,427` \| `690.5s` (`67.8s` loc) \| `14,056` \| `18.29 GiB` | `5370378` finished `rc=0` in `690.5s`, though cluster-weight saturation above `8,192` under `ex1` still leaves `coarse_n=14,056` (`552,427` vs `ex0`'s `213` / `446,319`) |

---

## 14. Architectural Tracks 1–4 Evaluation (`9f4f64e`–`09af8df`, Jobs `1543132`, `1543134`, `1543135`)

### Reality-Check Before Implementation
Auditing the codebase against the out-of-core / multi-GPU critique established that four critique items were **already implemented**:
1. **Parallel MTX Ingestion:** `load_and_slice_mtx_parallel` (`mpi_dist.cpp`) already streams disjoint `[b_lo, b_hi)` byte windows per rank in `~64 MB` alltoall batches; only `--dist-fold` defaults vs. explicit flags remained.
2. **Multi-Word `k`-way Bitplanes:** `kway_vol_polish` (`mpi_jet_par.cpp`) already uses dynamic `(k + 63) / 64` word bitplanes (`W2 = 2 * words`), not a hard `k=64` cap.
3. **Degree-Bucketed CUDA Kernels:** `GpuClusterGraph` (`mpi_cuda_kernels.cu`) already dispatches across four degree tiers (`k_cluster_propose_small`, `_warp`, `_cta`, `_global`).
4. **Batched Level-Synchronous `grow_2src_balanced`:** Distributed 2-source SSSP (`mpi_refine.cpp`) already uses batched multi-tier frontier expansion rather than per-hop scalar pops.

### Track 1 — Soft Louvain Penalty, Delay & 25%-Shrink Sink-First (`9f4f64e`, Job `1543132`, `edu01`)
Added `--louvain-penalty` (`double`, default `0.0`) and `--louvain-delay` (`int`, default `0`) across CPU & CUDA clustering kernels, plus lowered `dist_linear_phg_coarsen_once` `sink_first` threshold from `< 5%` to `lvl_merges * 4 < n` (`< 25%` shrink).

| Matrix (`np=4`, `k=2`) | Hard Louvain Baseline (`1543120`) | Soft `0.25` Delay `0` (`soft0`) | Soft `0.25` Delay `1` (`soft1`) | No Louvain (`nolouv`) | Fix25 (`nlpkkt240`) |
|---|---|---|---|---|---|
| **`uk-2002`** (`ml`) | **`35,174`** \| `200.0s` | `40,147` (`+14.1%`) \| `195.6s` | `39,324` (`+11.8%`) \| `202.1s` | — | — |
| **`arabic-2005`** (`ml_diff`) | **`8,418`** \| `325.9s` | — | `9,351` (`+11.1%`) \| `338.4s` | — | — |
| **`aff-orkut`** (`ml_diff`) | **`80,324`** \| `296.2s` | `81,808` \| `215.8s` | `82,899` \| `237.2s` | `82,899` \| `293.2s` | — |
| **`nlpkkt240`** (`ml_diff`) | `552,427` (`coarse_n=14,056`) \| `690.5s` | — | — | — | **`493,361` (`-10.7%`)** \| `coarse_n=13,324` \| `725.0s` |

- **Verdict:** **KEEP `lvl_merges * 4 < n` (`fix25`, `-10.7%` cut on `nlpkkt240`)** and keep `--louvain-penalty`/`--louvain-delay` as opt-in flags, **STOP/DO NOT make soft `0.25` or delay `1` the default.** Hard Louvain (`0.0`/`0`) is *not* slow (`200.0s` vs `195.6s` on `uk-2002`) once paired with GPU `agg` + `dist_fold_exact`, and it directly protects web/social community boundaries (`35,174` vs `40,147` on `uk-2002`, `8,418` vs `9,351` on `arabic-2005`). Local `web_32k` wins (`2,459 -> 2,414`) did not transfer to giant web crawls.

### Track 2 — `--preset cluster-gpu` & CUDA Mismatch Warnings (`ab9b5bf`)
Added `--preset cluster-gpu|cpu-base|default` (keeping Hard Louvain per Track 1) and `[warn]` diagnostics when `--cuda 1` is paired with `--coarsen heavy`, `--schema central`, or `--dist-fold 0`. Verified bit-exact equivalence (`web_32k` `cut=2466`, `hash=18284163126752508742`) locally and used directly in Jobs `1543134`–`1543135`. **Verdict: KEEP.**

### Track 3 — Persistent GPU Merge Kernels, Pinned Staging & CUDA-Aware UCX MPI (`fe6b481`, Job `1543134`, `edu01`)
Implemented 3-kernel deterministic GPU merge application (`k_apply_pair_parent` + `k_flatten_parent_step` + `k_apply_pair_weight` avoiding re-uploading `parent`/`weight` on passes `1..5`), `cudaHostAlloc` pinned staging + non-blocking CUDA stream in `GpuClusterGraph`/`GpuJetGraph` (`--gpu-persist`), and UCX device-buffer `MPI_Alltoallv` staging (`--cuda-mpi`). Verified `MPI_CUDA_SUPPORT=true` on `baldo` OpenMPI 4.1.5 (no NCCL installed).

| Matrix (`np=4`, `k=2`, `--preset cluster-gpu`) | `t3_base` (`persist=0, cudampi=0`) | `t3_persist` (`persist=1, cudampi=0`) | `t3_cudampi` (`persist=1, cudampi=1`) | Bit-Exact Hash Match? |
|---|---|---|---|---|
| **`aff-orkut`** (`ml_diff`) | `cut=80,215` \| `300.4s` (`ms_coar=88.8s`, `ref=6.9s`) \| `4.27 GiB` | `cut=80,215` \| `345.3s` (`+44.9s`) \| `4.31 GiB` | `cut=80,215` \| `248.1s` (`ms_coar=73.8s`) \| `4.35 GiB` | Yes (`4160474785515026735`) |
| **`uk-2002`** (`ml`) | `cut=37,319` \| `147.0s` (`ms_coar=68.2s`, `ref=2.9s`) \| `4.73 GiB` | `cut=37,319` \| `174.0s` (`+27.0s`) \| `5.02 GiB` | `cut=37,319` \| `151.7s` (`ms_coar=68.7s`) \| `5.05 GiB` | Yes (`13791985654420568116`) |
| **`arabic-2005`** (`ml_diff`) | `cut=7,894` \| `374.8s` (`ms_coar=164.7s`, `ref=9.5s`) \| `8.45 GiB` | `cut=7,894` \| `360.0s` (`-3.9%`, `ms_coar=158.9s`) \| `8.83 GiB` | — | Yes (`12994485045386502949`) |

- **Verdict:** **STOP `--gpu-persist 1` and `--cuda-mpi 1` as defaults** (reverted `gpu_persist=false` default while keeping flags). Why: `ms_refine` is already only `1.7%–3.9%` of total time (`2.9–9.5s`), and PCIe H2D/D2H of `parent/weight` on `18.5M` vertices only took `~45 ms/pass` (`~225ms` total in `uk-2002` level 0), dwarfed by `arb` (`1.7s`), `contract`, and `dedup` (`2.3s`). Meanwhile `PinnedBuf` `cudaHostAlloc` + double `std::memcpy` added `+117ms` on `pass=0` and cost `+300 to +413 MB/rank` RSS, and wrapping host-arbitrated `alltoallv_ints` in UCX device staging adds two extra PCIe copies unless arbitration/contraction itself moves onto GPU.

### Track 4 — Out-of-Core Metadata Fixes & `[MEM_AUDIT]` (`09af8df`, Job `1543135`, `edu01`)
Eliminated `O(|E|)` replicated `sig0`/`sig1` (`owned_sig0/1` + `hub_sig0/1`), replaced `O(|E|)` Allreduce/buffer allocations in `reduce_sharded_hub_counts` & `eval_cut_metric(k>2)` with sparse sorted `uniq_hubs` (`O(#hubs)`), flattened `std::vector<std::vector<uint8_t>> g0/g1` into flat CSR `g_ptr/g0_flat/g1_flat` (zero-copy `GpuJetGraph` feed), compacted `SmallPins` from 3 `O(nnets)` arrays to 1 (`-8B * nnets`), skipped `mark_seam_nets_for_level` allocation when `seam == "full"`, and added `DIST_PATOH_MEM_AUDIT=1` per-phase profiler.

| Matrix (`k=2`, `np`) | Track 3 `t3_base` / `1543132` Cut \| Time \| RSS | Track 4 (`09af8df`, `1543135`) Cut \| Time \| RSS | `[MEM_AUDIT]` Breakdown (`max_MB/rank` & `touch_%`) |
|---|---|---|---|
| **`aff-orkut`** (`ml_diff`, `np=4`) | `80,215` \| `300.4s` \| `4.27 GiB` | **`80,215` \| `215.8s` (`-28.2%`) \| `4.12 GiB`** (`-160 MB`) | `V=17.7 E=189.7 sig=48.0 pins=390.1 inc=160.8 vec_ovh=262.4 HWM=4217.1` \| `touch=65.1%` |
| **`uk-2002`** (`ml`, `np=4`) | `37,319` \| `147.0s` \| `4.73 GiB` | **`37,319` \| `210.8s` \| `4.53 GiB`** (`-207 MB`) | `V=141.3 E=229.6 sig=23.2 pins=444.0 inc=505.0 vec_ovh=292.4 HWM=4637.6` \| **`touch=17.7%`** |
| **`uk-2002`** (`ml`, `np=8`) | `41,570` (`ml_diff`) \| `137.1s` \| `3.46 GiB` | **`36,073` \| `144.6s` \| `3.31 GiB`** (`-154 MB`) | `V=141.3 E=229.6 sig=11.9 pins=233.6 inc=262.7 vec_ovh=147.6 HWM=3387.6` \| **`touch=9.4%`** |
| **`arabic-2005`** (`ml_diff`, `np=4`) | `7,894` \| `374.8s` \| `8.45 GiB` | **`7,894` \| `264.7s` (`-29.4%`) \| `8.41 GiB`** (`HWM=8614 MB`, `-455 MB`) | `V=173.5 E=282.0 sig=30.6 pins=806.8 inc=876.6 vec_ovh=370.1 HWM=8614.2` \| **`touch=18.7%`** |
| **`nlpkkt240`** (`ml_diff`, `np=4`) | `493,361` \| `725.0s` \| `18.35 GiB` | **`493,361` \| `758.1s` \| `17.81 GiB`** (`-554 MB/rank`) | `preLouvain HWM=3050 -> postLouvain=3370 -> preFold=17725 -> postUncoarsen=18237 MB` (`vec_ovh=540.6 MB`, `touch=50.8%`) |

- **Verdict:** **KEEP all Track 4 changes** (`100%` bit-exact across all matrices, `-29.4%` runtime on `arabic-2005` & `-28.2%` on `aff-orkut`, `-154` to `-554 MB/rank` RSS, and `sig` reduced up to `12×`). Crucially, `[MEM_AUDIT]` pinpoints **where future out-of-core work must go**:
  1. **Web graphs (`uk-2002` `touch=9.4%` at `np=8`, `arabic-2005` `touch=18.7%`)** strongly justify sharding/caching `E_meta` (`net_size`, `net_w`, `net_owner`, `sharded`), whereas `aff-orkut` (`65.1%`) & `nlpkkt240` (`50.8%`) touch half to two-thirds of nets even at `np=4` (where dense `net_owner16` + `net_size_sharded` `6B/net` beats hash caches).
  2. **`vec_ovh` (`262–541 MB/rank`, `~40–48%` of `pins+inc`)** shows flattening `inc` & active `owned_pins` into CSR during coarsening is high ROI.
  3. **The `+14.0 GiB/rank` RSS jump on `nlpkkt240` (`3.37 GiB -> 17.73 GiB`) happens inside main coarsening (`coarsest_pre_fold` still retains `24.90M` of `27.99M` nets across ~18 stack levels!)**, alongside Louvain's bipartite peak (`+0.9–1.7 GiB` on `uk-2002`/`arabic-2005`) — not static `E_meta` (`347 MB`).

---

## 15. Workstreams 1–3: CSR Flattening, Compact/Sharded `E_meta`, & Coarsening Speedup (`e1c0f73`, `a7a5570`, `1a4c912`, `bd115ac`, Jobs `1543136`, `1543142`, `1543145`)

### What Was Implemented
1. **Workstream 1 (`e1c0f73`, Memory Overhead & Heap Fragmentation):**
   - Flattened jagged per-vertex/per-net vectors into CSR spans (`IntSpan`): `g.inc` (`inc_ptr/inc_data`) and `g.owned_pins` (`owned_ptr/owned_data`) with a reusable scratch buffer during construction.
   - Added early buffer release before `remap_graph` / `alltoallv` and `O(1)` `std::move` inside `compact_dist_graph` / `restore_dist_graph`, plus `trim_host_heap()` (`malloc_trim(0)` on glibc).
2. **Workstream 2 (`a7a5570`, `1a4c912`, `bd115ac`, `E_meta` Compaction & Sharded Net Directory):**
   - Replaced replicated 16B+/net metadata with compact `6B/net` (`uint32_t net_size_sharded` + `uint16_t net_owner16`) and `0B` weights when `unit_net_w == true`, behind `DistGraph` accessors (`net_wt`, `net_sz`, `is_sharded`, `net_own`).
   - Added opt-in `--dist-net-meta 0|1` (`DistNetDir`: `e % nranks` home shard + Lemire `fastrange32` open-addressed hash cache populated for `owned_ids ∪ hub_ids ∪ inc_data`).
3. **Workstream 3 (`e1c0f73`, Coarsening Speedup):**
   - Converted `owner_pair_round` local index lookups from `std::unordered_map` to dense `[0, loc)` arrays with prehashed `SortPair` keys, switched `rebuild_incidence_from_nets` to 2-pass flat CSR writing, and added a 64-CTA multi-CTA GPU hub pool (`mpi_cuda_kernels.cu`).

### Bug Diagnosis & Fix for `--dist-net-meta 1` (`dnm1`)
- **Symptom (`1543136`):** While `dnm0` matched Track 4 hashes **bit-for-bit**, `dnm1` degraded cut quality (`uk-2002 np=8`: `36,073 -> 46,339`; `arabic-2005 np=4`: `7,894 -> 10,723`).
- **Root Cause (`1543139` -> `1543142` -> `bd115ac`):**
  1. Initial fixes (`1a4c912`) resolved missing home-shard metadata copies in `remap_graph`, inactive-net weights in `mpi_spectral.cpp`, and sharded ownership checks in `topo_map_parts`, passing `DIST_PATOH_CHECK_NET_DIR=1` with zero mismatches—yet divergence persisted.
  2. `TRACE_HASH` + `TRACE_JET` (`1543142`) pinpointed exact divergence at the first `GpuJetGraph` uncoarsening level (`n=19,961`): `enable_dist_net_meta` freed `g.net_w` while keeping `g.unit_net_w == false` and `net_dir.unit_w == false`; then `compact_dist_graph` called `g.compress_net_w()` on the **empty** `g.net_w`, flipping `g.unit_net_w = true`. Consequently `jet_par_refine` passed `nw_ptr = nullptr` to `GpuJetGraph::upload` (treating all nets as weight `1`), while CPU oracle/gain code read weights `> 1` from `net_dir.weight(e)`.
  3. **Fix (`bd115ac`):** Guarded `DistGraph::compress_net_w()` (`if (unit_net_w || net_dir.active) return;`) and unified `unit_w` checks (`g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w`) across `mpi_dist.cpp`, `mpi_spectral.cpp`, and `mpi_jet_par.cpp`. Local `ctest 5/5` passed (`17.27s`), and cluster Job `1543145` passed `--self-check` (`np=4`, `np=8`) and restored **100% bit-exact cut and hash parity** on both `uk-2002` and `arabic-2005`.

### Verified Cluster Results (`edu01`, `2× A30`, `k=2`, `--preset cluster-gpu --dist-fold-exact 1`)

| Matrix (`np`, mode) | Config (`Job`) | Cut (Bit-Exact?) | Total / Coarsen / Refine (`s`) | Peak Host RSS / Rank | `E` / `vec_ovh` (`MB`) |
|---|---|---|---|---|---|
| **`aff-orkut`** (`4`, `ml_diff`) | Track 4 (`1543135`) | `80,215` | `206.7s` / `61.6s` / `4.4s` | `4,217.1 MiB` | `189.7` / `262.4` |
| **`aff-orkut`** (`4`, `ml_diff`) | **`ws0`** (`1543136`) | **`80,215`** (`Yes`) | `209.7s` / `63.5s` / `3.8s` | **`3,816.0 MiB` (`-401.1`)** | **`87.6`** / **`5.3`** |
| **`uk-2002`** (`4`, `ml`) | Track 4 (`1543135`) | `37,319` | `191.0s` / `98.7s` / `4.9s` | `4,637.6 MiB` | `229.6` / `292.4` |
| **`uk-2002`** (`4`, `ml`) | **`ws0`** (`1543136`) | **`37,319`** (`Yes`) | **`188.3s`** / `98.0s` / `4.7s` | **`4,097.4 MiB` (`-540.2`)** | **`106.0`** / **`8.8`** |
| **`uk-2002`** (`8`, `ml`) | Track 4 (`1543135`) | `36,073` | **`130.2s`** / `66.3s` / `2.7s` | `3,387.6 MiB` | `229.6` / `147.6` |
| **`uk-2002`** (`8`, `ml`) | **`ws0`** (`1543136`) | **`36,073`** (`Yes`) | `132.9s` / `67.2s` / `2.9s` | `2,961.1 MiB` (`-426.5`) | `106.0` / `5.7` |
| **`uk-2002`** (`8`, `ml`) | `dnm1` (`1543145`, `bd115ac`) | **`36,073`** (`Yes`) | `166.6s` / `93.1s` (`+38.6%`) / `3.9s` | **`2,752.0 MiB` (`-635.6`)** | **`34.0`** / `5.7` |
| **`arabic-2005`** (`4`, `ml_diff`) | Track 4 (`1543135`) | `7,894` | `224.9s` / `121.2s` / `5.1s` | `8,614.2 MiB` | `282.0` / `370.1` |
| **`arabic-2005`** (`4`, `ml_diff`) | **`ws0`** (`1543136`) | **`7,894`** (`Yes`) | **`211.3s`** / **`109.5s`** / `5.1s` | **`7,537.0 MiB` (`-1,077.2`)** | `130.1` / `11.6` |
| **`arabic-2005`** (`4`, `ml_diff`) | `dnm1` (`1543145`, `bd115ac`) | **`7,894`** (`Yes`) | `366.7s` / `236.2s` (`2.16×`) / `7.7s` | `7,572.3 MiB` (`-1,041.9`) | **`75.9`** / `11.6` |
| **`nlpkkt240`** (`4`, `ml_diff`) | Track 4 (`1543135`) | `493,361` | `723.5s` (`758.1s` wall) / `400.9s` / `18.7s` | `18,237.2 MiB` | `347` / `540.6` |
| **`nlpkkt240`** (`4`, `ml_diff`) | **`ws0`** (`1543145`, `bd115ac`) | **`493,361`** (`Yes`) | **`685.9s` (`705.6s` wall)** / `387.3s` / `18.4s` | **`17,408.1 MiB` (`-829.1`)** | **`160.2`** / **`0.0`** |

### Evaluation: Keep vs. Stop vs. Work On More
- **KEEP (`ws0` default: WS1 + Compact `6B` `E_meta` + WS3 CSR rebuild/hub CTAs):**
  - Slashed peak host RSS across every large benchmark by **`-401 MiB` to `-1,077 MiB` (`-1.05 GiB`) per rank** (`vec_ovh` virtually wiped out: `262–541 MiB -> 0–11.6 MiB`, and `E` halved via `6B/net` + `0B` unit weights) with **100% bit-exact cuts/hashes** and faster wall times on the largest meshes (`nlpkkt240`: `758.1s -> 705.6s`, `-52.6s`; `arabic-2005`: `224.9s -> 211.3s`).
- **KEEP OPT-IN ONLY / STOP AS DEFAULT (`--dist-net-meta 1`):**
  - Bug is fixed (bit-exact `cut=36,073` & `7,894`), and on sparse high-rank web crawls (`uk-2002 np=8`, `touch=9.4%`) it trims another `-209 MiB` (`E`: `106.0 -> 34.0 MB`).
  - **Why not default:** Every `inc_data` / pin access probes a non-cache-resident open-addressed hash table (`c_key`), slowing coarsening by **`+38.6%` (`uk-2002 np=8`) to `2.16×` (`arabic-2005 np=4`)** and yielding zero net peak-RSS gain on `arabic-2005` (`7,572 vs 7,537 MiB`). Hash-cached sharded metadata only pays off if `inc_data`/pins are remapped to contiguous local net indices once per level so inner loops index dense arrays instead of hashing global IDs.
- **WORK ON MORE (If Targeting Speedup on `nlpkkt240` & Sub-15 GiB Out-of-Core RAM):**
  1. **Distributed Arbitration & `dedup_compact_nets` (`nlpkkt240` `1543136` `[COARSEN_PROF]`):** At `n=6.99M`, GPU `prop` took **`212.7 ms`**, whereas CPU/MPI `arb` took **`5,759.4 ms` (`27×` larger)** and `dedup` took **`8,827.1 ms`**. Making `owner_pair_round` fully distributed (sharded `E` owner arbitration without `allgatherv_pairs` / global `SortPair`) and sorting/deduping locally or on GPU is the real path to cutting coarsening time by `2–3×`.
  2. **Compress/Drop Inactive Coarsening Stack Frames (`nlpkkt240` `coarsest_pre_fold` HWM = `16.58 GiB`):** `E` (`237.5 MB`) is now tiny; almost all of `nlpkkt240`'s `17.00 GiB` RSS comes from keeping `~20` coarsening levels' `owned_pins` + `inc_data` live simultaneously on the recursion stack. Storing only the active graph plus a compact `(parent, part_proj)` delta per level (or rebuilding/staging only needed levels) would unlock true multi-billion-edge out-of-shared-memory headroom.










# MPI coarsening schemas (local screen)

Status: local CPU screen, one seed, FM refiner, flow off. This is a screen, not
a quality gate. The point is to find the algorithmic bottleneck and the
protocols worth confirming on the HPC nodes. Absolute milliseconds are noisy
at this scale (shared 8-core box, no CPU pinning); `comm_ints`, `coarse_n`, and
the cut are the stable signals.

## Why the old MPI path stalled

`refresh_ghosts` scanned every local pin for every sharded hub and for every
received net update. That is `O(hubs * pins)` per refresh:

| graph | nets > 64 pins | pins in those nets |
|---|---:|---:|
| consph | 68,748 / 83,334 | 5.49M / 6.01M |
| cant | 37,338 / 62,451 | 2.80M / 4.01M |
| shipsec1 | 25,674 / 140,874 | 1.92M / 7.81M |
| web-Google | 8,002 / 714,545 | 1.41M / 5.11M |

On `consph` that is about `4e11` operations per refresh. The process was
inside `refresh_ghosts` for minutes and never reached a result.

The same `hub_cap = 64` also conflated two different decisions: a net can be
small enough to score exactly but still large enough to shard. FEM graphs have
almost every net in 65..100 pins, so almost every net was treated as a hub and
skipped by the heavy-connectivity score.

## What changed

- `refresh_ghosts` builds a local `net -> (vertex, pin slot)` CSR once per
  refresh. Hub state and received updates touch only the net's own pins.
- `tau_net` is the largest net scored exactly. `hub_cap` is the largest net
  stored whole on one rank; above it the net is sharded. The CLI clamps
  `hub_cap >= tau_net`.
- `TouchAcc` replaces the per-vertex `std::map` in the heavy and
  agglomerative proposal loops. This is a large speedup on million-vertex
  graphs and is independent of the matching protocol.
- `--schema owner` implements owner-arbitrated pair matching for
  `--coarsen agg`: each cluster sends its best proposal to the target owner,
  the target owner keeps one source, and the source owner commits only when
  its own proposal points back. Accepted pairs are gathered, which is
  `O(matches)`, not `O(proposals)`, and no rank runs the global matcher.
- `--schema twostage` uses owner matching but restricts the first
  `--node-local-rounds` rounds to the same logical node (`--node-size`),
  then runs unrestricted rounds. This is the NVLink-first / fabric-residue
  protocol.
- `pack_remaining_roots` is the agglomerative safety net. It packs true
  isolates by default, because merging them is cut-neutral. `--hub-fallback 1`
  also packs hub-only vertices; that is a power-law tradeoff, not a free win.
  The fallback pairs roots in global id order up to `c_max` and stops at
  `V_core`.
- `proj_cut` records the cut after projection and before refinement.
  `comm_ints` records proposal/gather/parent-broadcast integers separately
  from `ints_sent`.

## Local testbed

8 CPU cores, 30 GB RAM, OpenMPI 5.0.11, no GPU. Ranks are a proxy for GPUs;
`--node-size 4` emulates two NVLink nodes.

Real graphs used: `bcsstk13`, `consph` (83k vertices, 6.0M pins), `torso1`
(116k, 6.1M), `cant` (62k, 4.0M), `shipsec1` (141k, 7.8M), `web-Google`
(876k, 5.1M), `com-youtube` (1.13M, 5.98M), `webbase-1M` (1M, 3.1M).

## Screen results

Central is the existing rank-0 matcher. Owner is the new protocol.
`coarsen=agg`, `tau-net=64`, `cmax=level`, `merge-frac=0.6`, FM refiner.
`comm` is the proposal/gather/parent integer count; `total` is milliseconds
on the shared 8-core box and is noisy.

| graph | P | schema | cut | coarse_n | comm | total ms |
|---|---:|---|---:|---:|---:|---:|
| consph | 4 | central | 4704 | 320 | 7.83M | 16966 |
| consph | 4 | owner | 4704 | 320 | 4.19M | 16261 |
| consph | 4 | twostage | 4704 | 320 | 4.19M | 16086 |
| consph | 8 | central | 4704 | 320 | 7.79M | 36642 |
| consph | 8 | owner | 4704 | 320 | 4.20M | 38997 |
| consph | 8 | twostage | 4704 | 320 | 4.19M | 20813 |
| web-Google | 4 | central | 6304 | 320 | 140.1M | 36824 |
| web-Google | 4 | owner | 6421 | 320 | 95.4M | 46550 |
| web-Google | 4 | twostage | 6421 | 320 | 95.4M | 46671 |
| web-Google | 8 | central | 6439 | 320 | 140.2M | 61090 |
| web-Google | 8 | owner | 6320 | 320 | 96.1M | 55241 |
| web-Google | 8 | twostage | 6219 | 320 | 91.3M | 80517 |
| com-youtube | 4 | central | 48119 | 320 | 356.7M | 203430 |
| com-youtube | 4 | owner | 98195 | 803 | 234.2M | 164410 |
| com-youtube | 4 | twostage | 98195 | 803 | 234.2M | 165137 |
| com-youtube | 8 | twostage | 98536 | 818 | 233.0M | 226049 |
| torso1 | 4 | central | 1165 | 320 | 5.51M | 40689 |
| torso1 | 4 | owner | 1418 | 320 | 6.28M | 30481 |
| torso1 | 4 | twostage | 1418 | 320 | 6.28M | 30248 |
| torso1 | 8 | central | 2505 | 320 | 5.55M | 33531 |
| torso1 | 8 | owner | 1305 | 320 | 6.39M | 46665 |
| torso1 | 8 | twostage | 1384 | 320 | 6.06M | 42450 |
| cant | 4 | central | 486 | 320 | 3.47M | 4708 |
| cant | 4 | owner | 486 | 320 | 1.37M | 4487 |
| cant | 4 | twostage | 486 | 320 | 1.37M | 4483 |
| cant | 8 | central | 486 | 320 | 3.42M | 5175 |
| cant | 8 | owner | 486 | 320 | 1.31M | 6843 |
| cant | 8 | twostage | 486 | 320 | 1.29M | 5914 |
| shipsec1 | 4 | central | 2604 | 320 | 10.07M | 9727 |
| shipsec1 | 4 | owner | 2742 | 320 | 2.73M | 6375 |
| shipsec1 | 4 | twostage | 2742 | 320 | 2.73M | 6314 |
| shipsec1 | 8 | central | 2604 | 320 | 10.07M | 12894 |
| shipsec1 | 8 | owner | 2604 | 320 | 2.82M | 10385 |
| shipsec1 | 8 | twostage | 3006 | 320 | 2.77M | 8073 |

Observations:

- On `consph`, all `agg` variants reach the serial cut 4704. Owner and
  twostage cut communication by roughly 46% against central.
- On `web-Google`, `agg` is far better than the default `heavy` (6.3k against
  19.7k at P=4). Central wins at P=4, owner wins at P=8, and twostage wins at
  P=8 (6219 against 6439) with the lowest communication.
- `torso1` is the rank-stability warning: central is best at P=4 (1165) but
  degrades to 2505 at P=8; owner is worse at P=4 (1418) but stable and best
  at P=8 (1305). The global matcher is not rank-neutral on this graph.
- `cant` has identical cuts for all three schemas; owner/twostage use about
  2.5x less communication.
- `shipsec1` is the twostage warning: at P=8 twostage is 15% worse than
  central/owner. Node-local first rounds are not free on dense graphs.
- `com-youtube` is the owner warning: central reaches 320 and cut 48,119;
  owner and twostage stall at 803 and cut ~98k. The bottleneck is hub-only
  vertices with no proposal, not the cap.

### Seed variance (3-seed phase-0 screen)

The one-seed table is not enough. Medians so far:

| graph | P | central | owner | note |
|---|---:|---:|---:|---|
| web-Google | 4 | 6429 | 6421 | tie within noise |
| web-Google | 8 | **6170** | 6366 | central 3% better |
| torso1 | 4 | **1347** | 1418 | central 5% better |
| torso1 | 8 | 2505 | **1305** | central seed1 is 1284, seeds 2–3 are 2505/2634 |
| com-youtube | 4 | **48119** | 97986 | central seeds 44k/48k/97.5k; owner 48.4k/98.0k/98.2k |

The important finding is the **variance**, not the ranking. Central on
`torso1` P=8 is excellent on seed 1 and 2× worse on seeds 2–3. Owner is more
stable there but never reaches the seed-1 best. `com-youtube` is even more
seed-sensitive. A production partitioner cannot be judged on one seed; any
schema that occasionally doubles the cut is not acceptable even if its best
case is excellent.

### Star absorption (latest prototype)

`--schema star` is the owner-side star absorber: a target with no outgoing
proposal becomes a Center and absorbs many sources up to `c_max`; a target
that still has an outgoing proposal rejects incoming. This removes the strict
mutual-pair bottleneck.

| graph | P | star cut (3 seeds) | median | central median | owner median |
|---|---:|---|---:|---:|---:|
| bcsstk13 | 4 | 454 | 454 | 454 | 454 |
| web-Google | 4 | 6000, 6075, 5911 | **6000** | 6429 | 6421 |
| torso1 | 8 | 1156, 1284, 1284 | **1284** | 2505 | 1305 |
| shipsec1 | 8 | 2790 | 2790 | **2604** | 2604 |
| com-youtube | 4 | 102302, 108235, 108424 | 108235 | **48119** | 97986 |

Star coarsening is also extremely fast: 0.8 s on `web-Google` P=4 and
0.09 s on `torso1` P=8. The total times are dominated by the replicated
core solver, not by coarsening.

Star absorption is the fastest coarsener by a wide margin (`torso1` P=8:
88 ms of coarsening, 4.1 s total; central was 33–46 s total). It is the best
quality on `web-Google` P=4 and `torso1` P=8. It is **bad on `com-youtube`**
(102k against central 48k) because hub-only sinks absorb large numbers of
unrelated vertices.

`--hub-anchor-k 4` produced exactly the same cut and `comm_ints` as
`--hub-anchor-k 0` on `web-Google`, `torso1`, and `com-youtube`. The global
anchor path is compiled and the flag is parsed, but it is not affecting the
proposals in this build; that needs a debug pass before claiming the combined
anchor+star design. Star absorption itself is the real result.

### k=8 check

Recursive bisection at k=8, P=4, one seed:

| graph | schema | cut | imbalance | balanced | comm |
|---|---|---:|---:|---:|---:|
| consph | central | 19156 | 0.020 | yes | 7.81M |
| consph | owner | 19390 | 0.029 | yes | 4.17M |
| web-Google | central | 20724 | 0.046 | yes | 140.1M |

k=8 cuts are connectivity sums and are not comparable to k=2. Owner is
within 1.2% on `consph` and keeps the communication advantage; recursive
bisection keeps balance in both runs.
- The owner protocol is not uniformly better: on `com-youtube` it is 8.1%
  worse than central (59,030 against 54,619). The gap comes from the loss of
  the global score order in the pair round, not from the coarsening budget:
  both stop at 320 and have similar coarsening time. A score-bucketed owner
  sweep is the next quality fix, not another fallback.
- The fallback is graph-dependent. Packing **all** remaining roots fixes
  `com-youtube` (98k -> 54.6k, 803 -> 320) but destroys `web-Google`
  (6.3k -> 33.8k). Packing only true isolates preserves `web-Google` (6.3k)
  but leaves `com-youtube` above core. Packing only hub-only vertices is not
  enough either. Hub-only vertices need the capped voting pass; arbitrary
  packing is not cut-neutral for them.
- The old `heavy` default over-coarsens when `cmax=fixed` and
  `merge-frac=0`: `consph` reaches 76 coarse vertices and cut 6596. With
  `cmax=level` or `merge-frac=0.6`, it stops near 320 and reaches 4704. This
  is a configuration bug in the default screen, not a property of the
  coarsener.
- `tau-net=4096` removes the FEM hub problem (`consph`, `cant`, `shipsec1`,
  `bcsstk30` have zero nets above 256), but it is a time/memory trap on
  power-law graphs: `web-Google` `agg` at P=4 rose from 45 s to 577 s of
  coarsening. Use an input-adaptive tau, not one global value.

## Spoke contraction and star absorption (new tests)

These are the first direct tests of the hub-spoke idea.

**Spoke contraction** (`--spoke-contract`): before matching, contract local
degree-1 leaves that hang off the same hub net, up to `c_max`. This is the
safe SlashBurn part: a leaf touches one net, so grouping leaves of the same hub
cannot make that hub touch an extra part.

`com-youtube`, P=4, owner, three seeds:

| config | cut median | coarse_n | comm | total |
|---|---:|---:|---:|---:|
| owner, no spoke | 97,986 | 803 | 234.2M | 166–280 s |
| owner + spoke | **47,117** | 5,094–5,839 | 33.4–33.8M | 120–128 s |
| central, no spoke | 48,119 | 320 | 356.7M | 203 s |

Spoke contraction cuts the median `com-youtube` cut in half, reduces
communication about **7×**, and is faster. It does **not** reach 320: it stops
at a 5–6k core, and the cut is better there than the forced 320 path. This is
the strongest evidence so far that forcing `V_core = 320` is not always right.

Negative controls:

- `web-Google` owner + spoke: 7,266 median vs 6,421 without spoke (**13% worse**).
- `consph` owner + spoke: 4,704, identical; no effect.

So spoke contraction is a **power-law-specific** stage, not a universal one.

**Star absorption** (`--star-absorb`): a target with no outgoing proposal may
absorb many sources up to `c_max`.

- `com-youtube` owner + star: 98,257 / 880 vs 98,195 / 803. No gain.
- `web-Google` owner + star: 6,716 vs 6,421 (**4.6% worse**).

Star absorption alone is rejected. The useful effect came from **contraction**
of the leaves, not from letting them vote.

## Core-size sweep

One seed, P=4, owner schema.

`web-Google`:

| core | cut | coarse_n | total ms |
|---:|---:|---:|---:|
| **320** | **6,421** | 320 | 79,975 |
| 640 | 6,723 | 640 | 77,327 |
| 1,280 | 6,533 | 1,280 | 78,882 |
| 2,560 | 6,704 | 2,560 | 80,116 |
| 5,120 | 8,438 | 5,120 | 57,412 |
| 10,240 | 9,335 | 10,240 | 51,499 |

`consph`:

| core | cut | coarse_n | total ms |
|---:|---:|---:|---:|
| 320 | 4,704 | 320 | 16,115 |
| 640 | 4,704 | 640 | 18,092 |
| 1,280 | 4,704 | 1,280 | 18,748 |
| 2,560 | 4,704 | 2,560 | 18,350 |
| 5,120 | 4,704 | 5,120 | 21,619 |
| 10,240 | 4,704 | 9,919 | 40,878 |

`320` is a quality sweet spot on `web-Google` but irrelevant on `consph`.
The core is a graph-dependent quality/time knob, not a universal invariant.

## Soft locality boost

`--locality-boost N` multiplies the score of a same-node target by
`(1000+N)/1000`; cross-node proposals remain legal. This replaces the hard
`twostage` filter for testing.

Single-seed screen, P=8:

| graph | node_size | boost | cut | note |
|---|---:|---:|---:|---|
| web-Google | 4 | 0 | 6320 | owner |
| web-Google | 4 | 20 | 6295 | +0.4% better |
| web-Google | 4 | 50 | 6362 | +0.7% worse |
| web-Google | 4 | 100 | 6477 | +2.5% worse |
| web-Google | 2 | 50 | 6135 | best single seed |
| web-Google | 2 | 100 | 6191 | +2% better than owner |
| torso1 | 4 | 0 | 1305 | owner |
| torso1 | 4 | 20 | 1351 | +3.5% worse |
| torso1 | 4 | 50 | 1418 | +8.7% worse |
| torso1 | 2 | 50 | 1284 | best single seed |
| shipsec1 | 4 | 0 | 2604 | owner |
| shipsec1 | 4 | 20 | 2604 | equal |
| shipsec1 | 4 | 50 | 2652 | +1.8% worse |
| shipsec1 | 4 | 100 | 2604 | equal |
| shipsec1 | hard twostage | — | 3006 | +15% worse |

Three seeds at `node_size=2`, `boost=50`:

- `web-Google`: 6135, 6431, 6646, median **6431** vs owner median 6366. Slightly worse.
- `torso1`: 1284, 1362, 1418, median **1362** vs owner median 1305. Slightly worse.
- `shipsec1`: 2604 (one seed), equal to owner.

The boost does change locality: on `shipsec1`, `node_size=4`, inter-node
merges fall from **8,680** (boost 0) to **6,040** (+5%) and **5,872** (+10%),
with the cut unchanged at +10%.

Conclusion: soft boost is a **locality knob**, not a cut-quality fix. It avoids
the hard-twostage disaster on `shipsec1`, but does not consistently beat plain
owner on `web-Google`/`torso1`. Its expected benefit is latency on a real
fabric, which the single-machine test cannot measure.

## Broad local screen (13 graphs, P=4)

Seven arms: `central`, `owner`, `twostage`, `owner+locality50`,
`owner+spoke`, `owner+spoke+locality50`, `owner+buckets8`.
One seed screen, then 3 seeds on the largest effects.

| graph | family | best median | runner-up | note |
|---|---|---|---|---|
| consph | FEM | 4704 all | — | no discrimination |
| torso1 P4 | FEM | **buckets8 1284** | central 1347, owner 1418 | buckets also 2.4M comm vs 5.5M |
| torso1 P8 | FEM | **owner 1305** | twostage 1384, central 2505 | central seed 1 was 1284, seeds 2–3 2505/2634 |
| shipsec1 P4/P8 | FEM/dense | **central 2604** | owner 2742 | twostage 3006 at P8 |
| cant | economics | 486 all | — | buckets fastest, lowest comm |
| bcsstk30 P4 | structural | **owner 561** | central 604, buckets 637 | owner seed 2 was 632; single seed overstated |
| web-Google P4 | web | **central 6304** | buckets8 6360, owner 6421 | buckets close, 33% less comm |
| web-Google P8 | web | **central 6170 median** | twostage 6219 (1 seed), owner 6366 | earlier single-seed twostage win was noise |
| webbase-1M | web | **owner 339** | central 360 | owner seeds 339/407/320 |
| psmigr_1 | dense nets | **buckets8 2905** | owner 2917, central 2921 | within noise, lower comm |
| bcsstk17 | structural | **central 414** | owner 426, buckets 438 | central wins |
| bcsstk25 | structural | **owner 336** | buckets 345, central 347 | owner wins |
| sherman5 | structural | 0 all | — | buckets fastest, lowest comm |
| com-youtube | social | **owner+spoke 47,117** | central 48,119 | spoke core 5–6k, 7× less comm |

**Scalability correction.** Central rank-0 matching is a quality oracle and a
below-fold core solver, not an above-fold candidate for huge graphs. Ranking
only deployable arms on `web-Google` with 3 seeds:

| P | central (oracle) | owner | buckets8 | twostage |
|---:|---:|---:|---:|---:|
| 4 | 6429 | 6421 | **6378** | 6421 |
| 8 | 6170 | 6366 | 6400 | **6219** |

The deployable arms are within 1% of the oracle on web. `buckets8` wins P=4;
`twostage` wins P=8. The earlier “central wins” rows are oracle references,
not implementation choices.

The conclusion is a portfolio, not a winner:

- `central` is the quality oracle, and the best reference on `shipsec1`,
  `bcsstk17`, and the `web-Google` medians. It is not a deployable above-fold
  choice.
- `owner` is strongest on `bcsstk30`, `bcsstk25`, `webbase-1M`, and
  `torso1` P=8.
- `buckets8` is a real win on `torso1` P=4 and `psmigr_1`, and a cheap
  near-tie on `web-Google`.
- `spoke` is a `com-youtube`/hub-fringe tool only; it is bad on
  `web-Google` (7,290) and `webbase-1M` (1,047).
- Single-seed effects can shrink: `bcsstk30` owner 554 on seed 1 became a
  median of 561, and `web-Google` P=8 twostage 6,219 was one seed against a
  central median of 6,170.

## Same-machine Zoltan and Parkway baselines

All three partitioners were rebuilt and run on the same host (8 cores,
30 GB), same matrices, `k=2`, `P=4`, and the same 5% balance constraint.
Zoltan is PHG via `zoltan_part`; Parkway is the last pre-`dynamic_array`
checkout; our cuts are the `owner` arm (3-seed median), with `owner+spoke`
for `com-youtube`, except the portfolio column. `central` is excluded from
the candidate columns.

### P=4, k=2, 5% balance

| graph | family | ours 5% | portfolio 5% | Zoltan 5% | Parkway 5% | ours/Z | ours/P |
|---|---|---:|---:|---:|---:|---:|---:|
| `bcsstk13` | structural | 454 | 454 | 479 | 481 | 0.95 | 0.94 |
| `bcsstk17` | structural | 414 | 414 | 558 | 456 | 0.74 | 0.91 |
| `bcsstk25` | structural | 341 | 341 | 356 | 354 | 0.96 | 0.96 |
| `sherman5` | structural | 0 | 0 | 0 | 0 | — | — |
| `cant` | economics | 486 | 486 | 1212 | 533 | 0.40 | 0.91 |
| `psmigr_1` | dense nets | 2917 | 2905 | 3084 | 2945 | 0.95 | 0.99 |
| `bcsstk30` | structural | 561 | 561 | 716 | **552** | 0.78 | 1.02 |
| `consph` | FEM | 4704 | 4704 | 5137 | 7312 | 0.92 | 0.64 |
| `shipsec1` | dense FEM | 2604 | 2604 | 3306 | 4092 | 0.79 | 0.64 |
| `torso1` | FEM | 1418 | **1284** | 1418 | DNF | 1.00 | — |
| `web-Google` | web | 6421 | **6378** | 7124 | DNF | 0.90 | — |
| `webbase-1M` | web | 339 | 339 | 1709 | DNF | 0.20 | — |
| `com-youtube` | social | 47178 | **47178** | 63745 | DNF | 0.74 | — |

Machine-readable form: `docs/data/vs_zoltan_parkway_local.csv`.

Portfolio = `owner`, except `buckets8` on `torso1`, `web-Google`, and
`psmigr_1`, and `owner+spoke` on `com-youtube`. Parkway did not finish
`torso1` (1,800 s), `web-Google` (2,400 s), `webbase-1M` (900 s manual cap),
or `com-youtube` (900 s manual cap); those are marked DNF.

Geometric mean cut ratio over the 12 nonzero graphs:

- portfolio / Zoltan = **0.71**
- portfolio / Parkway = **0.86** over the 8 graphs Parkway finishes

So at the standard 5% constraint the deployable portfolio is 29% below
Zoltan and 14% below Parkway on this suite. It beats Zoltan on every
nonzero graph (only `sherman5` ties at zero cut); the only Parkway loss is
`bcsstk30` (561 vs 552, 1.6% at P=4; Parkway repeats 552 exactly).

### Balance sensitivity (matched `eps`)

Our 5% cuts use the full imbalance budget, while Zoltan often realizes 0%.
That is legal under the same constraint, but it is a real confound. Rerunning
both sides at the same tighter constraint:

| constraint | vs Zoltan | vs Parkway |
|---|---|---|
| 5% | 11W / 2T / 0L | 7W / 1T / 1L |
| 1% | 10W / 1T / 2L | 8W / 1T / 0L |
| 0.1% | 10W / 1T / 2L | 5W / 1T / 3L |

At 1% the two Zoltan losses are `torso1` (1458 vs 1418) and
`web-Google` (7565 vs 7173). At 0.1% they are `bcsstk25`
(557 vs 414) and `web-Google` (7743 vs 7413); Parkway additionally wins
`bcsstk30` and `psmigr_1` at 0.1%. Our 0.1% numbers are single-seed.

The balance budget explains part of the 5% advantage, especially on
`bcsstk30`, `webbase-1M`, and `com-youtube`. It does not explain all of it:
at 1%, our deployable arm still beats Zoltan on 10 of 12 nonzero graphs and
Parkway on all 9 it can finish. Zoltan at `eps=0.10` on `web-Google`
reaches 6568 at 4.16% imbalance, so at matched high imbalance the gap there
is about 3%, not the 10% seen against its 5% run.

### Rank and k scaling checks

`P=8`, `k=2`, 5% balance (single-seed checks, except the 3-seed
`web-Google` `twostage` median):

| graph | ours | Zoltan | Parkway |
|---|---:|---:|---:|
| `web-Google` | **6219** (`twostage`) | 7291 | DNF |
| `torso1` | **1305** (`owner`) | 1920 | DNF |
| `bcsstk30` | 561 (`core=640`; 585 median at 320) | 706 | **527** |
| `cant` | **486** | 1260 | 606 |

`k=4`, `P=4`, 5% balance:

| graph | ours | Zoltan | Parkway |
|---|---:|---:|---:|
| `web-Google` | **13690** | 15505 | not run |
| `bcsstk30` | 1734 | 1988 | **1718** |
| `cant` | **1458** | 2172 | 2949 |

The k=4 pattern is the same as k=2. At P=8 the web and FEM wins grow because
Zoltan degrades (`torso1` 1418 -> 1920, `web-Google` 7124 -> 7291), while
`bcsstk30` remains a Parkway win: Parkway improves 552 -> 527 while our
owner arm degrades 561 -> 585 median (606 on seed 1).

### Runtime and the Parkway cliff

End-to-end wall clock, P=4:

- Zoltan: 1-7 s end-to-end on every graph (internal partition time
  0.01-3.5 s).
- Parkway: 1-5 s end-to-end on the 9 graphs it finishes; DNF after
  15-40 min on the four large/hub-heavy graphs.
- Ours: 2-125 s end-to-end. The research prototype is 1.5-7x slower than
  Zoltan end-to-end, but 10-50x slower in the inner partitioner; Zoltan's
  process start and scoring hide most of that gap on these small graphs.
  It is faster only relative to Parkway's DNF cases.

Parkway's failure is structural, not just matrix size: `consph` (3.0M nnz,
83k vertices) and `shipsec1` (4.0M nnz, 141k vertices) finish in 4-5 s, while
`webbase-1M` (3.1M nnz, 1.0M vertices) and `com-youtube` (3.0M nnz,
1.1M vertices) do not finish in 15 min. Its cost grows steeply with vertex
count and hub structure. That is exactly the regime the distributed
coarsener targets.

### What the comparison supports

- At the standard 5% constraint, the scalable portfolio is the best cut
  quality on 12 of 13 graphs; Parkway wins `bcsstk30` by 1.6% at P=4 and by
  6.5% at P=8 after the `core=640` fix. At matched tight balance Parkway is
  4.5% ahead (536 vs 561).
- At a tighter 1% constraint the result survives: 10/12 vs Zoltan and
  9/9 vs Parkway. At 0.1% two Zoltan reversals appear, so the advantage is
  partly, but not entirely, balance-budget-driven.
- Parkway is competitive and much faster until its scaling cliff, then it
  cannot produce a partition at all. Zoltan always finishes, is 1.5-7x
  faster end-to-end (10-50x in the inner partitioner), but loses cut quality
  on every graph at 5% and on 10/12 at 1%.
- The remaining honest gaps are runtime (our prototype), `bcsstk30` vs
  Parkway, `web-Google` at very tight balance, and communication volume on
  web-like graphs. On `web-Google` Zoltan has 44% lower volume despite a
  10% worse cut; hub voting recovers about half of that gap but does not
  close it. Cut quality is not a substitute for a volume-aware objective.
- The portfolio margin depends on graph-class selection. Pure `owner` loses
  `com-youtube` to Zoltan (97,986 vs 63,745) and only ties `torso1`; the
  `spoke` and `buckets8` arms are what close those two. A selector that
  cannot distinguish hub-fringe social from web would not get the full
  margin.

## Pareto, communication volume, and hub voting

### Validity and baseline noise

`eval_dist_mpi --part-out` now writes the global partition labels. Scoring
those labels with `score_part` reproduces our cut exactly on `cant` (486),
`bcsstk30` (554), and `web-Google` (6421). All three partitioners are
therefore scored on the same symmetrized column-net hypergraph.

Zoltan and Parkway are deterministic here: 5 repeats at 5% on `bcsstk30`
and `cant`, and 3 repeats on `web-Google` and `torso1`, produced identical
cuts and imbalances (`docs/data/baseline_variance_local.csv`). The single-run baseline table is not hiding run-to-run
noise. Parkway also still did not finish `web-Google` or `torso1` at P=8
within 600 s, so the P=4 DNF caps are not an eight-rank artifact.

### Cut-vs-imbalance Pareto

Best cut at or below a realized imbalance budget, from the `eps` sweep:

| graph | ours <=1% | Zoltan <=1% | ours <=5% | Zoltan <=5% | Parkway best |
|---|---:|---:|---:|---:|---:|
| `bcsstk30` | **752** | 790 | 561 | 716 | **536** |
| `cant` | **486** | 1161 | **486** | 1212 | **486** |
| `torso1` | 1458 | **1418** | 1418 (hub vote 1197) | 1418 | DNF |
| `web-Google` | 7565 | **7173** | **6421** | 7124 | DNF |

The old single-point story becomes a crossover. At 1% we lose `torso1`
(2.8%) and `web-Google` (5.5%), win `bcsstk30` and `cant`, and beat Parkway
everywhere it finishes. At 5% we win or tie every graph except `bcsstk30`;
the `torso1` win needs `hub_vote` (1197) or `buckets8` (1284), otherwise it
is a 1418 tie. `bcsstk30` is Parkway's graph at every budget: 536 at 0.03%
imbalance, 552 at 5%, while our 3-seed median is 561 at 5% and 752 at 1%.

The single-seed sweep also found better individual points, e.g. `torso1`
1162 at 3.1% imbalance and `bcsstk30` 601 at 0.8%, but those are not
3-seed medians and are not used in the table. At 20% imbalance the gap
widens: `web-Google` 4343 vs Zoltan 5533, `torso1` 1088 vs 1418,
`bcsstk30` 612 vs 618, and `cant` 486 vs 570.

The Pareto also shows Zoltan's `eps` behavior is non-monotonic on
`bcsstk30` (790 at 1%, 716 at 5%, 631 at 10%) and Parkway's is strongly
non-monotonic (536 at 0.1%, 899 at 1%, 552 at 5%). Both are deterministic,
so these are algorithmic paths, not noise. Single-run comparisons at one
`eps` can therefore mis-rank either baseline.

Raw data: `docs/data/pareto_local.csv` and `docs/data/volume_pareto_local.csv`.

### Communication volume

Cut is connectivity, not communication volume. Computing
`sum_e (|e| - max_part_pins(e))` from the labels changes the web story:

| graph | ours default cut/vol | ours + hub vote cut/vol | Zoltan cut/vol | Parkway cut/vol |
|---|---:|---:|---:|---:|
| `web-Google` | 6421 / 97,205 | 6338 / 75,127 (`tau1024+vote`) | 7124 / **54,054** | DNF |
| `torso1` | 1418 / 5,801 | **1197 / 5,014** (`tau64+vote`) | 1418 / 6,018 | DNF |
| `bcsstk30` | 554 / 13,431 | 561 / 13,561 | 716 / 15,311 | **552 / 12,702** |
| `cant` | **486 / 10,564** | 486 / 10,564 | 1212 / 22,990 | 533 / 11,151 |
| `webbase-1M` | **339 / 9,864** | 347 / 10,163 | 1709 / 21,792 | DNF |
| `com-youtube` | 47,196 / 712,255 | **49,786 / 692,366** (`spoke+vote`) | 63,745 / 704,120 | DNF |

The hub-vote column is `tau64+vote` except `web-Google` (`tau1024+vote`)
and `com-youtube` (`spoke+vote`). On `web-Google` Zoltan has 10% worse cut
but **44% lower volume** than our default. Our cut nets are larger on average (117 vs 81 pins) and more evenly
split (15.1 vs 7.6 minority pins per cut net). The gap is not a slack
artifact: at 0.1% balance our volume is 85,426 against Zoltan's 42,356.
It is also not an owner-arbitration artifact: `central` cuts 6304 but has
volume 105,256, and `spoke` cuts 7290 with volume 104,692. The objective,
not the matching protocol, is responsible.
The default `hub_cap=64` treats 8,220 nets as hubs; raising it or voting
them in changes the trade:

| web variant | cut | volume | note |
|---|---:|---:|---|
| `owner` default | 6421 | 97,205 | 5% |
| `tau256` | 6320 | 71,541 | 3.6% |
| `tau1024+vote` | 6338 | 75,127 | 3-seed median |
| `tau64+vote` | 6558 | 72,053 | 3-seed median |
| `tau256+vote` | 6393 | 69,199 | one seed |
| Zoltan 5% | 7124 | 54,054 | 0% |

3-seed confirmation of the hub-vote variants:

| graph | variant | cut median | volume median |
|---|---|---:|---:|
| `torso1` | default | 1418 | 5,801 |
| `torso1` | `tau64+vote` | **1197** | **5,014** |
| `torso1` | `tau256` | 1287 | 4,636 |
| `torso1` | `buckets8+vote` | 1380 | 5,113 |
| `web-Google` | default | 6421 | 97,205 |
| `web-Google` | `tau1024+vote` | **6338** | 75,127 |
| `web-Google` | `tau64+vote` | 6558 | 72,053 |
| `web-Google` | `buckets8+vote` | 6518 | 73,294 |

The primary portfolio table above predates this result; substituting
`tau64+vote` on `torso1` and `tau1024+vote` on `web-Google` would change
those portfolio rows from 1284/6378 to 1197/6338 and lower the geomean
slightly. They are kept separate because the selector for choosing between
them is not implemented yet.

`tau1024+vote` is not safe on `torso1`: it took 277 s against 32 s for the
default and gave 1388, so exact scoring of wide FEM nets is not worth it.
On web, `tau256+vote` is the best cheap variant (6393 / 69,199, one seed);
`tau1024+vote` gives the best median cut. `star-absorb`, `hub-anchor-k`, and
`hub-fallback` do not help volume: `star` is 6716 / 96,569, `tau1024+vote+anchor`
is 6373 / 72,358, and `hub-fallback` is 9483 / 165,053 (all one seed).

Hub voting is not a universal default. It helps `torso1` on both metrics
(1418/5,801 -> 1197/5,014) and cuts web volume by 23-26% (at a 2% cut cost
for `tau64+vote`; `tau1024+vote` also improves the cut), but it hurts
`webbase-1M` (339 -> 347) and `com-youtube` (47,196 -> 49,786) on cut,
although `com-youtube` volume improves slightly (712k -> 692k). On
`bcsstk30` it is neutral-to-slightly-worse. This is another graph-class
knob, not a global default.

### `bcsstk30` P=8

The earlier P=8 regression (561 -> 606 on seed 1) is a core-size artifact.
At `--core 640`, `owner` gives 561 on all three seeds; `buckets8` also gives
561 at 0.17% imbalance. At core 320 the three seeds are 606/585/561 (median
585). `flow` refinement (665) and locality boost (586) are worse,
and `node-size` 1/2/4/8 all gave 561, so the logical topology had no effect
on this graph.
Parkway still improves with ranks on this graph: 552 at P=4, 527 at P=8,
and 536 at tight balance. The remaining gap is 6.5% at P=8 and 4.5% at
matched tight balance, not 1.6%. Full grid:
`docs/data/bcsstk30_p8_grid.csv`.

## Extended local validation

All runs below use the same build, `OMP_NUM_THREADS=1`, `k=2` unless
stated, `eps=0.05`, `agg` coarsening, `owner` unless noted, and
`--refine fm` so the coarsener is fixed. P=8 is eight ranks oversubscribed
on eight cores; the timings are proxies for rank scaling, not fabric
measurements.

Raw data: `docs/data/extended_local_results.csv`,
`docs/data/heldout_baselines_local.csv`, and `docs/data/hub_stall_local.csv`.

### P=8, k=2, three seeds

| graph | arm | cuts | median | median ms |
|---|---|---:|---:|---:|
| `web-Google` | owner | 6320 / 6366 / 6499 | 6366 | 83,135 |
| `web-Google` | twostage | 6219 / 6470 / 6186 | **6219** | 84,927 |
| `torso1` | owner | 1305 / 1418 / 1284 | **1305** | 38,874 |
| `torso1` | twostage | 1384 / 1400 / 1418 | 1400 | 39,467 |
| `bcsstk30` | owner, core 640 | 561 / 561 / 561 | **561** | 2,474 |
| `bcsstk30` | owner, core 320 | 606 / 585 / 561 | 585 | 2,427 |
| `bcsstk30` | buckets8, core 640 | 561 / 561 / 561 | **561** | 3,338 |
| `cant` | owner | 486 / 486 / 486 | **486** | 6,557 |

The earlier single-seed P=8 results are confirmed. `twostage` really is
2.3% better than `owner` on `web-Google` at P=8, and `owner` really is 7.3%
better on `torso1`. The `bcsstk30` core-size fix is stronger than the
single run suggested: core 640 is **561 on all three seeds**, while core
320 is 606/585/561 (median 585). `buckets8` matches the cut with much
tighter balance (0.2% against 1.0%).

At P=8, `webbase-1M` is 370 against 339 at P=4 (9% worse), and
`com-youtube` with spoke is 47,530 against 47,178 at P=4 (0.7% worse but
206 s). The two largest graphs are the first places where rank scaling
does not improve the cut.

### k=4 and k=8

| graph | k | cuts | median | median ms |
|---|---|---:|---:|---:|
| `web-Google` | 4 | 13690 / 13867 / 13367 | 13690 | 77,848 |
| `web-Google` | 8 | 20898 / 21175 | 21036 | 111,050 |
| `web-Google` | 8, core 640 | 21612 / 21763 | 21688 | 110,750 |
| `cant` | 4 | 1458 / 1458 / 1458 | 1458 | 9,510 |
| `cant` | 8 | 3402 / 3402 | 3402 | 14,866 |
| `bcsstk30` | 4 | 1734 / 1654 / 1592 | 1654 | 4,370 |
| `bcsstk30` | 8 | 3682 / 3396 | 3539 | 8,520 |
| `bcsstk30` | 8, core 640 | 3382 / 3420 / 3407 | 3407 | 12,887 |
| `torso1` | 4 | 2416 / 2314 / 2437 | 2416 | 60,503 |
| `torso1` | 8 | 3696 / 5250 | 4473 | 80,269 |
| `torso1` | 8, core 640 | 3566 / 3501 / 3796 | **3566** | 97,226 |

k=4 is stable. k=8 is the weak scaling axis: `torso1` has a 17% coefficient
of variation at core 320 (3696 vs 5250), and `bcsstk30` varies by 4%.
`core=640` fixes both (`torso1` median 3566, `bcsstk30` 3407), but costs
3.1% on `web-Google` (21688 against 21036). It is a graph-class fix for
recursive bisection, not a global default. `cant` k=8 is exactly 3402 at
both P=4 and P=8.

### Held-out structural graphs

New matrices not used in the primary table, 3 seeds:

| graph | ours | Zoltan | Parkway |
|---|---:|---:|---:|
| `bcsstk15` | **360** | 380 | 420 |
| `bcsstk16` | **222** | 222 | 222 |
| `bcsstk18` | **411** | 427 | 459 |

The portfolio generalizes: two wins and one tie. The margin is smaller
than on `cant`/`consph`, but there is no held-out reversal.

### Synthetic scaling

| case | P | cut | ms | peak MB | comm |
|---|---:|---:|---:|---:|---:|
| random 100k | 4 | 73,735 | 16,853 | 3.9 | 1.94M |
| random 100k | 8 | 73,910 | 18,075 | 3.1 | 1.94M |
| random 400k | 4 | 295,306 | 86,783 | 15.5 | 7.67M |
| random 400k | 8 | 295,230 | 102,759 | 12.3 | 7.72M |
| random 1M | 4 | 737,940 | 266,901 | 38.8 | 19.37M |
| random 1M | 8 | 738,234 | 419,819 | 30.8 | 19.43M |
| rmat 2^18, avg 32 | 4 | 7,486 | 116,349 | 41.9 | 43.2M |
| rmat 2^18, avg 32 | 8 | 7,419 | 148,366 | 34.1 | 41.1M |
| rmat 2^20, avg 32 | 4 | 13,109 | 957,093 | 171.6 | 172.6M |

Random graphs scale cleanly in cut and memory but not in time: P=8 is
1.1-1.6x slower than P=4 because the eight ranks share eight cores. RMAT
at `avg=8` is disconnected, so its cut is zero; only the `avg=32` rows are
meaningful for cut. The 2^20 dense case is 8.2x slower than 2^18 for 4x the
vertices, with coarsening alone taking 372 s and 172 MB at P=4.

### The star/hub failure

A synthetic hub graph with 20,000 vertices, one 20,000-pin net, and 2,000
2-pin nets exposes a structural limit. Every arm stalls:

| variant | cut | coarse n | ms |
|---|---:|---:|---:|
| default | 1 | 19,601 | 33,824 |
| `tau256`/`hub256` | 1 | 19,601 | 34,719 |
| `hub-vote` | 1 | 18,767 | 31,079 |
| `tau256` + vote | 1 | 18,767 | 31,006 |
| `star-absorb` | 1 | 19,601 | 34,292 |
| `spoke-contract` | 1 | 19,601 | 34,725 |
| `hub-fallback` / `stall-fallback` / `heavy` | 1 | 19,601 | 34,000 |

The leaves share only the giant hub net, which is above `tau_net`, plus
their individual 2-pin net to the hub. There is no scorable leaf-leaf pair,
so pair matching cannot shrink the graph. The 200,000-pin version does not
finish within 1,200 s; the stalled graph is handed to the below-fold
solver. Raising the caps does not help. `--stall-fallback` is skipped
because it only packs when unmatched roots are at most `4 * core` (1,280 at
core 320), while the 20k star leaves 19,601 roots; a 1k-vertex star does
coarsen to 320, so the mechanism works when the guard is satisfied. This is
the clearest remaining structural weakness: star-only connectivity needs
either a guard-independent deep-stall pack or an explicit star contraction
that operates on hub nets beyond `tau_net`, not more cap tuning.

### Labels, weights, sanitizers

- `--part-out` at k=4 and k=8 on `cant` writes 62,451 labels; independent
  `score_part` returns 1458 and 3402, exactly matching the driver.
- Random vertex weights: `cant` at 0.1% balance gives 486 at 0.00002
  imbalance; `cant` k=8 at 10% gives 3402 at 5.4% imbalance.
- ASAN+UBSAN build: `check_dist_patoh` 60/60 and `check_correctness` 23/23
  pass with no sanitizer report.

## Rejected prototypes

- **Score buckets (`--score-buckets 4/8`).** `web-Google` B=8 was 6360 against
  B=1 6421 (1% better), but `torso1` P=8 was 1418 against 1305 (8.7% worse).
  Communication dropped on torso (6.39M -> 2.42M), so it is a communication
  knob, not a quality fix. Do not make it the default.
- **Global K anchors (`--hub-anchor-k 2`).** `com-youtube` owner: 101,066 / 1,138
  vs 98,195 / 803; `web-Google` owner: 6,617 vs 6,421. Anchors are consistent
  and reduce communication, but they do not improve quality.
- **Hub voting as a universal default.** `com-youtube` P=4 without spoke gave
  101,845 with 1,279 coarse vertices and 417 s, worse than owner without
  voting. With spoke it costs 5.5% cut (47,196 -> 49,786) but lowers volume
  2.8%. On `torso1` and web it is a real gain. Keep it as a graph-class knob,
  not a global default.
- **`--central-below`.** Switching to rank-0 matching below 4k/20k/100k did
  not fix `com-youtube`; the bad state was already 803 roots, and central
  `cluster_rounds` stalls there too.
- **Stall fallback with all roots.** Helps `com-youtube` conceptually
  (54.6k/320 in an earlier variant) but is hard to trigger safely without
  destroying `web-Google`; the current implementation timed out on
  `com-youtube`. Keep it out of the default.

## How to run

```bash
cmake -S test -B test/build-local -DCMAKE_BUILD_TYPE=Release
cmake --build test/build-local --target check_dist_patoh eval_dist_mpi -j 8
./test/build-local/check_dist_patoh
mpirun --oversubscribe --bind-to none -np 4 \
  ./test/build-local/eval_dist_mpi \
  --mtx test/third_party/matrices/web-Google.mtx --name web-Google \
  --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320 \
  --coarsen agg --schema owner --refine fm --flow 0 \
  --tau-net 64 --hub-cap 64 --cmax-mode level --merge-frac 0.6
```

`--part-out FILE` writes the global labels for `score_part`, communication
volume, and downstream checks.

Use the sweep driver for a matrix:

```bash
python3 test/scripts/run_mpi_coarsen_sweep.py \
  --bin test/build-local/eval_dist_mpi \
  --graphs consph,web-Google --ranks 4,8 \
  --schemas central,owner,twostage --modes agg --taus 64 \
  --out test/results_pipeline/mpi_coarsen_sweep.csv
python3 test/scripts/run_mpi_coarsen_sweep.py \
  --summary --out test/results_pipeline/mpi_coarsen_sweep.csv
```

Run the extended local campaign (P=8, k=4/8, synthetic, held-out, edge
cases) stage by stage:

```bash
python3 test/scripts/run_extended_mpi_tests.py --stage a
python3 test/scripts/run_extended_mpi_tests.py --stage b
python3 test/scripts/summarize_extended_mpi_tests.py
```

Override `EVAL_DIST_MPI`, `MATRIX_DIR`, `REORDER_DIR`, or `EXTENDED_OUT`
when the binaries or matrices live elsewhere. The committed results are
`docs/data/extended_local_results.csv` and `docs/data/heldout_baselines_local.csv`.

## Techniques in plain language

**Multilevel partitioning.** Directly partitioning a million-vertex hypergraph
is expensive and gets stuck in local minima. Instead, shrink it in stages:
merge similar vertices into clusters, partition the tiny graph, then undo the
merges level by level and repair the boundary with FM. The coarsener decides
the macro-topology; refinement can only move the boundary.

**Heavy connectivity.** Two vertices are similar if they share many small
nets. The score is `sum w(e)/(|e|-1)`: a net of size 2 is worth its full
weight, a 100-pin net is worth about one percent. The denominator is the
number of communication partners a pin would have, so small nets dominate.
This is PaToH's and Mt-KaHyPar's matching score.

**Agglomerative matching.** Instead of only pairing two vertices, let each
cluster propose to its best target and accept disjoint or star-shaped merges
under a weight cap `c_max`. This shrinks faster than pair matching and gives
the refiner fewer levels to repair. The risk is over-coarsening: if `c_max`
is too loose, the coarse graph loses the topology.

**Rank-0 matching vs owner arbitration.** The existing MPI path sends every
proposal to rank 0, sorts them globally, and broadcasts the parent array.
That reproduces serial greedy order but makes rank 0 a bottleneck. Owner
arbitration sends each proposal to the owner of its target; the target owner
keeps the best source, and the source owner commits only if its own proposal
points back. It removes the global sort and the O(proposals) gather, but it
also loses global score order. That is why it wins on some graphs and loses
on others.

**Two-stage node-local coarsening.** In a real machine, a merge inside one
NVLink node is much cheaper than a merge across Ethernet. Stage A restricts
the first rounds to the same logical node; Stage B allows cross-node merges.
Hard domain restriction was measured before and was 4-8x worse; the soft
first rounds keep most of the locality without locking the hierarchy.

**`tau_net` and `hub_cap`.** These are different questions. `tau_net` asks
"which nets are small enough to score exactly?" `hub_cap` asks "which nets are
small enough to store whole on one rank?" FEM graphs have almost every net in
65-100 pins, so a single cap of 64 wrongly treats them all as unscorable hubs.
Power-law graphs have a few huge hubs, where exact scoring is expensive and a
capped vote is the right tool.

**Fallback packing.** True isolates touch no net of size >= 2. Merging them is
cut-neutral, so packing them is free. Hub-only vertices are not isolates:
they touch real, huge nets and their cut contribution is real. Packing them
arbitrarily can help one graph and destroy another. That is why the fallback
is opt-in (`--hub-fallback`) and why capped hub voting is the next real fix.

**Ghost refresh.** Each vertex owner keeps a saturating 0/1/2+ count for every
incident net. When a partition changes, only nets whose count crosses 0/1/2+
need a message. The original code searched all local pins for each update and
each hub; the new code builds a `net -> pins` index once, so an update touches
only that net's pins.

**TouchAcc.** A `std::map` per vertex allocates and frees a tree for every
vertex, every round. A reusable `score` array plus a `touched` list and a
generation stamp does the same accumulation with no allocation. On
`bcsstk13`, this cut `agg` coarsening from about 490 ms to 18 ms.

**FM refinement.** Fiduccia-Mattheyses moves one boundary vertex at a time,
records the gain, allows temporary negative moves, and rolls back to the best
balanced prefix. It is good at polishing a boundary but cannot rebuild a
macro-topology that the coarsener destroyed. That is why the coarsener
comparison uses FM as a fixed refiner.

## Next

1. Confirm the remaining families with 3 seeds at `k=4`/`k=8` and the final
   build; the P=8 and k=4 baseline checks here are single-seed.
2. Add a net-centric proposal generator: the net owner emits anchor proposals
   and only scores are shipped, so no rank stores another rank's pin list.
3. Add the pseudo-forest exact matching from the GPU work: one proposal per
   vertex, tree DP for the best pair matching, then distribute with pointer
   jumping.
4. Add rank folding at `|V| <= f * core` and measure the communication drop.
5. Run `twostage` with real two-node placement on edu01/edu02; the logical
   node boundary is only a proxy here.
6. Close the `bcsstk30` gap. `core=640` removed the 561 -> 606 P=8
   regression on seed 1 (three-seed core-320 median 585), but Parkway is
   still 4.5-6.5% ahead. Test a volume-aware refinement and the
   tight-balance path on this graph next.
7. Reduce prototype overhead: 1.5-7x slower end-to-end and 10-50x slower in
   the inner partitioner than Zoltan. Profile the ghost refresh and the
   `parent`/`weight` broadcasts before scaling to larger graphs.
8. Add a volume-aware FM gain: penalize `min(count0, count1)` on large nets
   instead of counting a cut net once. Hub voting is a stopgap; the
   `web-Google` volume gap is still 44% against Zoltan. Test on
   `web-Google`, `webbase-1M`, and `com-youtube`.

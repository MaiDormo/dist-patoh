# Reading the results

This note covers the partitioning experiments from 5 and 6 November 2026. The aim is a fully distributed hypergraph partitioner: the pins are split across ranks, no rank holds the whole graph, and the cut is still competitive.

The numbers to use are in `docs/data/vs_zoltan_parkway_mt.csv`. Every ratio is our cut divided by one of three reference codes.

| Reference | What it is | How it was run |
|---|---|---|
| Zoltan PHG | Distributed MPI. Ranks do not hold every pin. | 4 ranks, one run, 14 graphs |
| Parkway | Distributed MPI, the 2004 code at the commit that still returns real partitions. | 4 ranks, one run, 13 graphs. It did not finish `webbase-1M`. |
| Mt-KaHyPar quality | Shared memory, 8 threads, one address space. The quality preset turns on flows. | Five-seed median, 28 graphs |
| Mt-KaHyPar default | Same code, flows off. | Five-seed median, 28 graphs |

A ratio below 1 means we cut fewer nets than that code. Zoltan and Parkway are the distributed bar. Mt-KaHyPar is the parallel bar that still sees every pin, because the pins live in one memory. Beating Mt-KaHyPar is a stronger claim than beating Zoltan. It is not a distributed claim.

PaToH is not in the table. Its driver is not built in this repo. Our own serial FM run is one row among the others. It is not the target.

`sherman5` and `web-NotreDame` have a zero cut in the references we would divide by, so they stay out of the means. LiveJournal and delaunay_n23 were not in the Zoltan or Parkway file.

None of our "distributed" rows is an MPI execution. Rank-local FM and the fixed-domain runs were one process. Other ranks were frozen, or merges were forbidden to cross a wall. That is a simulation of a split, not a split.

---

## The distributed-shaped runs

These are the runs that try not to use one global view. Coarsening is kept inside a region, or FM is allowed to move only the vertices a rank owns.

| Method | / Zoltan (14) | / Parkway (13) | / Mt-KaHyPar quality (28) | / Mt-KaHyPar default (28) |
|---|---|---|---|---|
| Community bins + rank-local FM, 8 ranks | 0.795 | 0.929 | 1.202 | 1.118 |
| Community bins + rank-local FM, 32 ranks | 0.829 | 0.969 | 1.237 | 1.151 |
| 1D slices + rank-local FM, 8 ranks | 0.844 | 0.957 | 1.287 | 1.197 |
| 1D slices + rank-local FM, 32 ranks | 0.881 | 0.998 | 1.351 | 1.257 |
| 8 domains, natural order, 0 extra levels | 0.809 | 0.918 | 1.303 | 1.212 |
| 8 domains, SlashBurn order, 4 levels | 0.865 | 0.993 | 1.341 | 1.247 |
| 8 domains, prepartition, 4 levels | 0.900 | 0.983 | 1.463 | 1.361 |
| 8 domains, natural order, 4 levels | 0.931 | 1.028 | 1.485 | 1.381 |
| 8 domains, random order, 4 levels | 0.920 | 1.069 | 1.966 | 1.829 |

The best of these, on every column, is Louvain communities packed into 8 ranks, with FM allowed to move only the vertices of one rank at a time. It cuts about 20% fewer nets than Zoltan and about 7% fewer than Parkway. It cuts about 20% more nets than Mt-KaHyPar's quality preset, and about 12% more than Mt-KaHyPar's default preset.

Going from 8 ranks to 32 ranks makes the cut worse: 0.795 to 0.829 against Zoltan, and 0.929 to 0.969 against Parkway. A 1D slice of the vertex ids, instead of communities, is worse again, and at 32 ranks it is essentially tied with Parkway (0.998).

Fixed domains are the same idea with a bad region. After four levels, random regions are 7% worse than Parkway and almost twice Mt-KaHyPar quality. Natural order after four levels is also worse than Parkway. A region drawn without looking at the nets does not survive as a distributed layout.

What this 8-rank run actually did: Louvain was run on the whole bipartite vertex–net graph, communities were packed into 8 bins, and each bin ran FM while every other vertex was frozen. The sequences were merged and only the best balanced prefix was kept. About 94% of the boundary vertices sat on a net another rank had frozen, so most proposed moves were thrown away. The cut comes from the communities. The FM is barely acting. Louvain itself still saw the whole graph, and the job was one process.

---

## The serial runs

These use one global coarsening score and, unless the row says otherwise, one global FM. They are here because they beat Zoltan and Parkway on cut, and because they show what the distributed runs are giving up. They are not distributed options.

| Method | / Zoltan (14) | / Parkway (13) | / Mt-KaHyPar quality (28) | / Mt-KaHyPar default (28) |
|---|---|---|---|---|
| Community coarsening, then serial FM | 0.772 | 0.899 | 1.182 | 1.099 |
| Diffusion, 4 vectors | 0.784 | 0.904 | 1.168 | 1.086 |
| Diffusion, 8 vectors | 0.799 | 0.913 | 1.158 | 1.077 |
| Contract components under 64 | 0.794 | 0.921 | 1.211 | 1.126 |
| Synchronous proposals | 0.796 | 0.903 | 1.214 | 1.129 |
| SlashBurn coarsening | 0.802 | 0.918 | 1.200 | 1.117 |
| Contract components under 1000 | 0.803 | 0.918 | 1.206 | 1.122 |
| Flow after FM | 0.804 | 0.913 | 1.194 | 1.111 |
| Contract components under 256 | 0.807 | 0.918 | 1.215 | 1.130 |
| Peel isolated vertices | 0.802 | 0.916 | 1.289 | 1.199 |
| Serial FM, exact rating | 0.812 | 0.923 | 1.218 | 1.133 |
| Jet, only on levels under 200000 vertices | 0.813 | 0.922 | 1.221 | 1.135 |
| Jet, on levels under 10000 vertices | 0.846 | 0.960 | 1.249 | 1.161 |
| Bloom hashing instead of the rating | 0.925 | 1.052 | 1.408 | 1.310 |

A few older runs exist only on the 14-graph Zoltan set, so their Mt-KaHyPar ratios are also on 14 graphs, not 28.

| Method | / Zoltan (14) | / Parkway (13) | / Mt-KaHyPar quality (14) | / Mt-KaHyPar default (14) |
|---|---|---|---|---|
| Profile v2, one run | 0.915 | 0.965 | 1.179 | 1.086 |
| Older classic coarsener + FM | 0.934 | 0.929 | 1.203 | 1.108 |
| Reference coarsening + Jet | 0.934 | 0.981 | 1.203 | 1.107 |
| Reference coarsening, no FM | 0.943 | 0.987 | 1.215 | 1.118 |
| Profile v1, one run | 0.955 | 0.995 | 1.231 | 1.133 |
| Profile v3, one run | 0.991 | 0.994 | 1.277 | 1.176 |
| Older classic coarsener, no FM | 0.987 | 0.984 | 1.271 | 1.170 |

Diffusion with 8 vectors is the best cut we measured against Mt-KaHyPar quality (1.158 on 28 graphs). It reweights the exact rating with a short embedding and then runs serial FM. Community coarsening followed by that same serial FM is the best cut against Zoltan (0.772) and against Parkway (0.899). Both of those wins disappear as distributed designs the moment the FM has to see the whole boundary.

Bloom hashing is the serial run that loses to Parkway (1.052) and is 41% worse than Mt-KaHyPar quality. The fixed random domains are the other clear loss to Parkway.

---

## Where the average hides a loss

On `web-Google` the distributed codes and Mt-KaHyPar are ahead of every version we ran.

| Code | Cut |
|---|---|
| Mt-KaHyPar quality, five-seed median | 5220 |
| Zoltan | 6431 |
| Parkway | 6527 |
| Diffusion, 8 vectors | 9182 |
| Community bins + rank-local FM, 32 ranks | 9250 |
| Community coarsening + serial FM | 9385 |
| Community bins + rank-local FM, 8 ranks | 9409 |
| Serial FM, exact rating | 9469 |
| 1D rank-local FM, 8 ranks | 9642 |
| Bloom hashing | 16750 |

The geometric mean still favours us because Zoltan is far behind on other graphs in the same file. On `cant` the 8-rank community run cuts 486 and Zoltan cuts 1212. On `webbase-1M` we cut 425 and Zoltan cuts 1709. Parkway did not finish `webbase-1M`. A mean over 14 graphs is not a win on web graphs.

---

## What each row is doing

**Community bins and rank-local FM.** Louvain draws regions on the bipartite graph. Each rank then runs ordinary FM on its own vertices. Vertices owned by other ranks stay frozen, so a net that touches them cannot be cleaned up by this rank. The move lists are merged round-robin and rolled back to the best balanced prefix. This is the closest thing we tested to a distributed refiner. At 8 ranks it is the best distributed-shaped cut. At 32 ranks the frozen boundary covers essentially every boundary vertex on LiveJournal, and the cut moves toward Parkway.

**1D slices.** The same FM, but the ranks are contiguous blocks of vertex ids. Hubs cross those blocks more often than they cross communities, so more moves are undone. This loses to the community bins at both 8 and 32 ranks.

**Fixed domains.** Eight regions are chosen before coarsening, from file order, a random order, a SlashBurn order, or a prepartition. Merges may not cross the wall. After four levels the cut is worse than Parkway for natural and random order, and worse than Mt-KaHyPar by a large margin for all four orders.

**Community coarsening with serial FM.** The same Louvain regions, but the FM that follows can move any vertex. This is the best cut against Zoltan and Parkway. It is one process and one FM. It is the upper bound on what those communities are worth when refinement is still global.

**Diffusion.** A few random vectors are smoothed on the bipartite graph, skipping nets larger than 64 pins. The exact rating is divided by `1 + distance` between the two vectors. The neighbour is still chosen by the exact rating, and FM is still global. Best cut against Mt-KaHyPar. Not a distributed algorithm.

**SlashBurn and small-component contraction.** Large nets touching the giant component are removed while clustering, or small components are contracted, and the full graph comes back for serial FM. Both stay close to serial FM against Zoltan and Parkway. Neither removes the global FM.

**Flow after FM.** A max-flow pass (Lawler, Dinic, piercing) runs after serial FM. A small improvement on our own serial cut. Against Zoltan and Parkway it sits with the other serial FM rows. It does not replace a distributed refiner.

**Synchronous proposals, peeling isolates, Jet.** Shortcuts inside the serial pipeline. They beat Zoltan and Parkway only because the serial FM pipeline already does. Jet on more levels gives back some of that margin. Peeling isolates is the serial row that falls furthest behind Mt-KaHyPar after hashing and the bad domains.

**Bloom hashing.** The bit overlap replaces the exact rating. This is the one serial idea that loses to Parkway.

**Older profiles v1, v2, v3.** Single runs of earlier GPU-oriented coarseners on the 14-graph set. v2 is the best of the three and is still behind community bins at 8 ranks against both Zoltan and Parkway.

---

## What would count as a fully distributed option that works

It would need all three of these.

1. The pins are actually split. A rank does not hold the whole hypergraph, and the run is MPI or the equivalent, not one process with frozen arrays.
2. The cut stays ahead of Zoltan and Parkway on the graphs they already finish, including `web-Google`, where both of them currently beat every version we have.
3. The cut does not depend on a final FM that walks the whole boundary. That pass is what the serial rows are using, and it is the pass that cannot run once the graph no longer fits in one memory.

The 8-rank community run meets the third point only in part, and it does not meet the first. It is ahead of Zoltan and Parkway on the geometric mean, and behind both on `web-Google`. It is behind Mt-KaHyPar quality by about 20% on 28 graphs. Raising the rank count moves it toward Parkway, which is the wrong direction for a larger graph.

That is the best distributed-shaped result in the file. It is not yet a fully distributed partitioner.

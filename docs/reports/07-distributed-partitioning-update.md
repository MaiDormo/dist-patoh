# Distributed hypergraph partitioning: what worked, what failed

This is a plain-language summary of the local experimental campaign. The tests
ran on 8 CPU cores with 30 GB RAM, using MPI ranks as a proxy for GPUs. There
was no GPU and no real two-node fabric. Treat the numbers as trends and
algorithmic signals, not as final HPC results.

The goal is a distributed multilevel hypergraph partitioner that can scale
across nodes, improve on Zoltan, and fit the target topology: several GPUs per
node on NVLink, nodes connected by Ethernet or InfiniBand.

---

## What worked

### 1. Fixing the ghost-state refresh

Every vertex owner keeps a small saturating counter for each incident net:
0 pins, 1 pin, or 2+ pins in a part. When a vertex moves, only nets whose
counter crosses one of those boundaries need a message.

The old implementation scanned every local pin for every hub and for every
received update. On a mesh with many 65–100-pin nets this became
`O(hubs × pins)` per refresh — hundreds of billions of operations. The process
never finished.

The fix builds a `net → (local vertex, pin slot)` index once per refresh.
Updates touch only the net's own pins. A web-like graph that previously ran
for minutes without producing a result now finishes in seconds to tens of
seconds, depending on the configuration.

This is not a quality improvement. It is the change that made the MPI path
usable at all.

### 2. Separating “score exactly” from “store whole”

Two different thresholds are needed:

- the largest net that is scored exactly during coarsening;
- the largest net that is stored whole on one rank (above it, the net is
  sharded).

A single threshold of 64 was wrong for finite-element meshes, where almost
every net has 65–100 pins. Those nets were treated as unscorable hubs, so the
main similarity signal was skipped even though the nets were small enough to
compare exactly.

Separating the thresholds kept the cut on FEM meshes and reduced pin
migration at higher rank counts. On power-law graphs the exact-scoring
threshold must stay small; scoring every 65–4096-pin net made coarsening
roughly ten times slower for little quality gain.

### 3. Replacing per-vertex maps with a reusable accumulator

The agglomerative proposal loop used a `std::map` per vertex, every round.
That allocates and frees a tree per vertex. Replacing it with a reusable score
array, a touched list, and a generation stamp cut coarsening time on a small
structural matrix from about 490 ms to 18 ms. On large graphs this removes a
constant but very large allocation cost.

### 4. Agglomerative coarsening instead of star/pair-only heavy matching

Cluster-level agglomerative coarsening (merge whole clusters, not only pairs)
was clearly better on a web-like graph: cut 6.3k against 19.7k for the old
star/pair heavy coarsener at four ranks. On FEM meshes both reached the same
reference cut. The cost is more coarsening time, but the quality difference on
power-law graphs is large.

### 5. Isolates-only packing

A true isolate touches no net of size ≥ 2. Merging isolates is cut-neutral, so
packing them is safe. This is the only fallback that should be on by default.

Hub-only vertices are not isolates. They touch real, huge nets. Packing them
arbitrarily helps some graphs and destroys others.

### 6. Owner-side matching

Instead of sending every proposal to rank 0, each vertex sends its proposal to
the owner of its target. The target owner keeps the best source; the source
owner commits only when its own proposal points back.

This removed the rank-0 proposal gather and cut communication by roughly
2.5–3.6× on several graphs. Quality was competitive on FEM meshes and mixed on
power-law graphs. It is a communication win, not a universal quality win.

### 7. Two-stage node-local first rounds

In a real cluster, a merge inside one NVLink node is much cheaper than a merge
across the fabric. The first coarsening rounds were restricted to the same
logical node, then cross-node rounds were allowed.

At eight ranks on a web-like graph this gave the best cut (6.2k against 6.4k
for the central matcher) and the lowest communication. On FEM meshes it
matched the reference cut. On a dense structural graph it was 15% worse, so
the restriction must be adaptive, not always on.

### 8. Greedy growing + serial FM + flow at the core

At the coarsest level, the graph is tiny. The existing pipeline runs many
greedy hypergraph-growing seeds, polishes each with serial FM, and optionally
runs a flow pass on the boundary strip. This is where most of the final cut
quality is won. It is worth keeping.

For k > 2, recursive bisection keeps balance far better than a direct k-way
split.

---

## What failed

### 1. Approximate hashing as the main coarsener or score

LSH/MinHash and Bloom filters were tried as the main similarity signal. On
vertices of degree 32 or more, the Bloom filter picked the same neighbour as
the exact rating only about 16% of the time, and the end-to-end cut was about
16% worse. When the comparison mode still used the exact rating, it matched
the baseline, so the loss came from the filter.

Hashing is acceptable only as a candidate generator whose output is verified
by exact net overlap. It is not a score.

### 2. Removing isolated vertices and packing them back

This made the cut about 6% worse on average, and 2.6× worse on a social graph.
Two graphs that previously had cut zero picked up a real cut. Removing
vertices changes which nets collapse; repacking them changes the topology.

### 3. Small-component contraction and SlashBurn-style hub removal as the main path

Deleting the largest hubs and merging the small components that fall off gave
about 1% overall improvement, with about 9% on a web graph. It was not enough
on circuit or social graphs, and using the SlashBurn ordering to assign fixed
domains was 2.3× worse on a power graph.

The useful part is narrower: group degree-1 spokes that hang off the same hub,
under the cluster weight cap. That is not a replacement for the coarsener.

### 4. Synchronous label propagation / clustering

It kept the weight cap but did not improve the cut, and was 21% worse on a
social graph. Many vertices jump into the same cluster in the same round; the
owner then has to reject most of them, and the resulting clusters are not
cut-aware.

### 5. Hard fixed domains during coarsening

Forcing merges to stay inside a fixed number of domains was 4× worse on a web
graph, 8× worse on a road-like graph, and 2.3× worse on a power graph. A hard
boundary forbids exactly the cross-boundary merges that matter on power-law
data.

A soft locality boost or a first node-local stage is fine. A hard prohibition
is not.

### 6. Rank-local FM on arbitrary contiguous vertex slices

Each rank refined only its own contiguous slice of vertices. At eight ranks
the cut was about 5.7% worse; at 32 ranks about 10.8% worse; on a social graph
1.35× and 1.6× worse.

The reason is structural: 97–99% of boundary vertices sat on a net that also
had pins on another rank. Because those pins were frozen, the local gain was
wrong, and 60–94% of proposed moves were rolled back. Rank-local FM only works
when ranks hold well-localized communities.

### 7. One-anchor star absorption

Picking one representative per hub and letting all hub pins merge toward it
was 1.5× worse than Zoltan on a web graph. Later multi-anchor star absorption
improved the cut to about 0.80× the old baseline, but was still 1.17× Zoltan
and 1.65× Mt-KaHyPar. It is a useful component, not a complete answer.

### 8. Community-restricted coarsening

Using community detection to restrict which pairs can merge gave a cut
geomean of 0.971, missing the 0.97 bar. It improved web graphs but made a
road-like graph about 9% worse. Communities optimise modularity, not cut.

Use communities only to propose candidates, then score them with heavy
connectivity.

### 9. Flow refinement on fine distributed levels

The flow refiner improved the cut by about 2% but was about 5% slower. On a
fine level the boundary strip is essentially the whole graph. Flow belongs
below the fold line or on the coarse core, not on the finest distributed
levels.

### 10. Diffusion as the main rating weight

Diffusion improved the cut geomean to about 0.959 at four rounds and 0.951 at
eight rounds, but was 1.06–1.10× slower overall and 1.9–2.1× slower in
coarsening. It is a quality option, not a default.

### 11. Jet-style refinement switched by level size

Switching between FM and the Jet refiner by level size either saved time and
lost cut on a social graph, or kept cut and gained only about 10% end to end.
It missed FM's gain on coarse levels. It is not a robust policy.

### 12. NVSHMEM and CUDA graph launch

For the small messages actually sent, NVSHMEM was about 238 µs against 39 µs
for NCCL, and could not start a remote transfer on the available fabric. CUDA
graph launch saved about 0.2 µs. Neither justified a new code path.

### 13. New prototypes that did not pan out

- **Score buckets** (process proposals in a few global score ranges):
  on a web graph, 8 buckets gave 6,360 against 6,421 for one bucket (about 1%
  better), but on a dense mesh 8 buckets gave 1,418 against 1,305 (8.7%
  worse). Communication dropped, but quality was not consistently better.
  This is a communication knob, not a quality fix.
- **Local hub voting** (each rank picks an anchor from its own hub fragment):
  101,845 cut with 1,279 coarse vertices and 417 s, against 98,195 with 803
  coarse vertices and 164 s without voting. It was worse and slower. Each rank
  picked a different anchor, so the hub was split incoherently.
- **All-root fallback packing**: fixed a social graph at 54.6k cut with 320
  coarse vertices, but degraded a web graph from 6.3k to 33.8k. Arbitrary
  packing of vertices that still have real structure is not safe.
- **Switching to rank-0 matching below a size threshold**: did not fix the
  social stall. The bad state was already at 803 roots, and rank-0 matching
  stalled there too.
- **Stall-triggered all-root fallback**: hard to trigger safely; the current
  version timed out on the social graph.
- **Single hash anchor per hub**: no win. On the social graph it gave about
  100.5k cut; on the web graph about 6.4k. One arbitrary representative is not
  a good destination.

### 14. Owner and two-stage matching are not uniformly better

Owner matching and two-stage matching are communication wins, but not a
universal replacement for the central matcher.

- On a web-like graph at four ranks, central matching was about 1.9% better;
  at eight ranks, two-stage was best (6.2k against 6.4k central) with the
  lowest communication.
- On a social graph, owner matching stalled at 803 coarse vertices and about
  98k cut, while central reached 320 and about 48k.
- On a dense structural graph at eight ranks, two-stage was 15% worse.
- On a dense mesh at eight ranks, owner was much more rank-stable than
  central: 1,305 against 2,505 median; but central was better at four ranks.

There is no single winner. The right design is adaptive or a portfolio.

### 15. One seed is misleading

The 3-seed screen showed 5–8% variance on the same configuration. A social
graph produced 44k, 48k, and 97.5k cut on three seeds. A dense mesh at eight
ranks produced 1,284 on one seed and 2,505 / 2,634 on the others.

Any claim based on one seed is unreliable. Report median and worst case.

---

## Main lessons

1. **Coarsening sets the ceiling.** FM can polish a boundary but cannot repair
   a macro-topology destroyed by bad coarsening.
2. **Hubs must be removed from pairwise similarity but kept in the cut.**
   They are bad similarity signals and good long-range links.
3. **Hub-only vertices are not isolates.** They need scored destinations, not
   arbitrary packing.
4. **Global order matters, but it is not the only problem.** Pair-only
   matching and local capacity also reject good merges.
5. **Arbitrary packing is graph-dependent.** Only true isolates are safe.
6. **Rank-0 matching is the quality reference, not the scalable path.**
   Owner/two-stage matching are communication wins, but need hub handling and
   variance control.
7. **One seed is not evidence.** Use medians and report the worst case.

---

## Next steps

1. **Global net-owner hub voting.** The hub owner chooses a few representative
   pins once and broadcasts their IDs; every rank scores its own local pins
   against the same targets. This avoids per-rank anchors and per-pin network
   traffic.
2. **Star absorption or pseudo-forest matching** to replace strict mutual
   pairs. A target owner should be able to accept several sources under the
   weight cap, or the proposal graph should be matched exactly.
3. **A multi-seed coarse portfolio.** At the small core, run several
   coarsening/initial-partition seeds and keep the best projected cut. The core
   is cheap; the variance is not.
4. **Rank folding.** Use fewer ranks as the graph shrinks, and put the quality
   budget into the replicated FM/flow core.
5. **Two-node HPC validation.** The local `node-size` flag is only a proxy;
   the NVLink/Ethernet behavior must be measured on the real cluster.

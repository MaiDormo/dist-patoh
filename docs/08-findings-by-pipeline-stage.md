# Findings by pipeline stage

This is a summary of the main findings, organized by the part of the pipeline
that owns each decision. It deliberately leaves out the data-layer performance
bug: that bug only decided whether the program could run, not whether the
algorithm was good. The focus here is on the algorithmic principles.

A few terms are used throughout. A **vertex** is one thing being assigned to a
part. A **hyperedge** is a set of vertices that should ideally stay together;
this is the same object as a net. An **edge** is a hyperedge with exactly two
vertices. When the distinction does not matter, this document says hyperedge
for both. A **part** is one of the final buckets. A hyperedge is **cut** if it
has vertices in more than one part. A **hub** is a hyperedge with so many
members that comparing every pair is impractical. The **owner** of a vertex is
the machine responsible for it and its list of hyperedges.

---

## 1. Data layer: ownership and the two limits

The data layer is simple in principle. Each vertex belongs to one machine, and
that machine stores the vertex’s list of hyperedges. This is the one-dimensional
layout. It keeps the common operations local: a vertex’s hyperedge list is on the
same machine as the vertex.

There are two lists, and they point in opposite directions. The **vertex’s
hyperedge list** is the list of hyperedges that contain that vertex. That is what the
vertex owner needs in order to score the vertex and propose a merge. The
**hyperedge’s vertex list**, often called its **pin list**, is the list of vertices
that belong to the hyperedge. A **pin** is one entry in that list: one
vertex–hyperedge membership. The hyperedge’s vertex list is needed to update
the hyperedge’s counters and to compare all pairs inside a small hyperedge.

The data layer keeps the vertex-to-hyperedge list on the vertex owner, and a local
hyperedge-to-vertex roster on each machine. The roster is a local index: for each
hyperedge, it says which vertices on this machine belong to it. That avoids
scanning every vertex when a hyperedge counter changes. For a hyperedge that is too
large to store whole, each machine has only its local roster, not the complete
pin list.

Some hyperedges are too large to store whole on one machine. Those hyperedges are split
across machines; each machine keeps only its slice. This is sharding. It is a
storage decision, not a similarity decision.

The important finding is that there are two different limits, and they must not
be the same number. One limit answers “is this hyperedge small enough that we can
compare all of its members with each other?” The other answers “is this hyperedge
small enough to keep its entire member list on one machine?” A hyperedge can be
cheap to compare but too large for the old storage limit. If one limit is used
for both questions, such a hyperedge is wrongly treated as a hub and excluded from
the similarity score. Finite-element meshes are full of hyperedges in exactly that
range, so this mistake can remove most of the useful signal.

The principle is: **compare exactly what is cheap to compare, shard what is too
large to store, and do not let the storage limit decide what can be scored.**

---

## 2. Coarsener: the quality ceiling

Coarsening is where the final quality is mostly decided. It merges similar
vertices into clusters, and the refiner later only repairs the boundary. If the
coarsener destroys the macro-structure, no amount of local refinement can bring
it back.

The clear win was cluster-level agglomeration. Instead of only pairing two
vertices, clusters propose targets and a target can absorb several sources under a
weight cap. Pair-only matching leaves many vertices unmatched and then packs the
leftovers arbitrarily; agglomeration lets a dense neighborhood collapse into
one or a few clusters. On a web-like graph this was a large improvement, not a
small tuning difference.

The exact similarity score on small and medium hyperedges is the right signal:
sharing a small hyperedge is strong evidence, sharing a huge hyperedge is weak
evidence. The old single-limit mistake hid most of those hyperedges. Once the
scoring limit was separated from the storage limit, the score started working
as intended.

Approximate hashing, whether MinHash, LSH, or a Bloom filter, failed as the main
similarity score. The reason is simple: hashing to the same bucket is not the
same as sharing real hyperedge structure, and sharing one small hyperedge does not
guarantee the same hash. Hashing is useful only as a candidate generator; the
candidate must be verified by exact overlap. It is not a score.

Removing “isolated” vertices and packing them back failed because the definition
was too broad. A true isolate touches no hyperedge that can be cut, and removing it
is cut-neutral. A vertex that touches only one huge hyperedge is not an isolate; it
carries real cut information. Removing it and repacking it with arbitrary
partners changes the coarse topology. Only true isolates are safe to pack.

Several other coarsening ideas failed for the same broad reason: they optimize
something other than the cut, or they forbid the merges the cut needs.
SlashBurn-style hub removal and small-component contraction are compression
tools; the pieces that fall off a hub are not necessarily the pieces that
belong in the same part. Synchronous label propagation lets many vertices jump to
the same target at once, so the target owner rejects most of them. Community
detection optimizes modularity, not cut. Hard fixed domains forbid exactly the
cross-domain merges that matter on power-law graphs. Each can help as a
candidate generator or a special case, but none is a good main coarsener.

One-anchor hub handling also failed. Picking a single representative for a hub
creates a traffic jam: every leaf wants the same target, the weight cap rejects
most of them, and the leftovers are packed arbitrarily. Multiple anchors help,
but the anchor choice and the score weight matter. The principle is: hub-only
vertices need a small menu of consistent destinations, not one destination and not
arbitrary packing.

Owner-side matching and two-stage node-local matching are communication wins,
not universal quality wins. Owner matching removes the central coordinator and
lowers decision traffic, but it loses global order and can stall on power-law
graphs. Two-stage matching helps when the useful merges are local to a node, and
hurts when they are cross-node. The correct conclusion is adaptive choice or a
portfolio, not “replace central with owner.”

Local hub voting failed because each rank picked its own anchor from its own
slice. A hub is global; different ranks chose different representatives, so the
hub was split incoherently. The anchor list must be chosen once and be the same
on every rank, or computed by a collective reduction. An anchor is just an ID;
a rank does not need to hold the anchor to vote for it.

Finally, a weight cap alone is not enough. Without a per-level budget on how
much of the connected graph may be merged, the coarsener jumps to a tiny graph
too quickly and the refiner has no intermediate scale to repair. The cap
controls cluster size; the budget controls how fast the hierarchy is consumed.
They solve different problems.

---

## 3. Initial cut on the tiny coarse graph

Greedy hypergraph growing before FM is not optional. If FM starts from a random
balanced split, almost every large hyperedge has vertices on both sides. Moving one
vertex then does not change whether the hyperedge is cut, so the gain is zero and FM
has no direction. Greedy growing starts from one vertex and absorbs neighboring
hyperedges as whole units, so the initial boundary is meaningful.

The current pipeline also runs many greedy-growing seeds on the tiny core and
keeps the best after FM. This is cheap trial parallelism: the core is small
enough to replicate, and independent seeds explore different macro-topologies.
It also matters because seed variance is real.

Flow refinement on the core is worth keeping. It is exact inside a small
boundary region and can find a narrow separator that local moves miss. It is
only affordable when the region is small, which means the coarse core or below
the fold. Running it on a fine distributed level is too expensive.

Recursive bisection is the right control for k greater than two. A direct k-way
split has one global balance constraint, and small early choices can push a
part outside the allowed deviation. Recursive bisection tightens the imbalance
budget at each split and keeps the final parts inside the cap.

The initial-cut stage cannot repair a bad coarse state. Switching to central
matching below a size threshold, or packing all leftover roots when a level
stalls, did not help, because the bad state already existed by then.

---

## 4. Uncoarsening and projection

Projection is straightforward: every fine vertex inherits the label of its coarse
cluster, and the cut is preserved. The important decision is where to stop
distributing.

Below the fold line, the graph is small enough to replicate on every rank or
GPU, and each copy runs serial FM and flow with a different seed. This is not a
compromise; it is the right use of the hardware. The expensive collectives would
dominate, and independent trials explore more of the search space. Most of the
final quality is decided here.

Above the fold line, the graph is too large to replicate, so refinement must be
distributed. The open issue is rank stability: on a dense mesh at eight ranks,
the central matcher was excellent on one seed and much worse on others. The
owner matcher was more stable but did not reach the best case. This is a
consequence of early coarsening decisions changing with rank count and seed, not
a projection bug. The practical fix is a portfolio at the coarse end.

---

## 5. Refiner

The distributed refiner has one good design and several bad ones.

The good design is the batched impulse scan. Each rank proposes a small
frontier of boundary moves. The owners of the affected hyperedges replay those moves
in order against their exact hyperedge counters. When a hyperedge crosses the
zero/one/many boundary, the owner records the cut change at that position. One
small reduction and a prefix scan find the best prefix that stays balanced. It
is bulk-synchronous, uses a fixed small collective per round, and replays the
moves exactly instead of trusting a stale gain. That is why it is the default
above the fold.

Rank-local FM on arbitrary contiguous slices failed for a structural reason. A
move can only uncut a hyperedge if it changes the last pin on the source side or the
first pin on the target side. If the other pins of that hyperedge are frozen on
another rank, the local gain is wrong. In the measurements, most boundary vertices
touched a hyperedge that another rank had frozen, and most proposed moves were
rolled back. Rank-local FM only works when ranks hold well-localized
communities.

Flow refinement on fine levels failed because the boundary region is
essentially the whole graph. It improved the cut a little but cost more time
than it saved. Flow is a below-the-fold or coarse-core tool.

Diffusion improved the cut but made the run slower, especially during
coarsening. It is a quality option, not a default. Jet-style refinement
switched by level size was not robust: it either lost cut on a social graph or
gained only a small amount of time.

Per-move synchronization is the naive design and is too slow. One barrier per
move destroys the benefit of parallelism; the impulse scan exists to avoid it.

The open direction is to give the impulse scan a better tie-break when many
moves have zero gain under the exact zero/one/many metric. A probabilistic
fanout score or a logarithmic-bin count can provide a direction on a plateau
without changing the exact commit check.

---

## 6. Balance and k-way control

Balance is a control problem, not a refinement detail. A direct k-way split has
one global balance constraint and is easy to push outside the allowed
deviation. Recursive bisection tightens the budget at each split and is the
safer default.

The cluster weight cap and the per-level shrink budget work together. The cap
prevents one cluster from becoming too heavy. The budget prevents the hierarchy
from collapsing too fast. If the coarsener jumps to a tiny graph in one or two
levels, the refiner has no intermediate scale at which to repair the boundary.

The remaining open issue is the multi-seed coarse portfolio. The same
configuration can produce materially different cuts on different seeds. Since
the core is tiny, running several coarsening and initial-partition seeds and
selecting by the projected cut before refinement is affordable and is likely a
better use of compute than another local refinement heuristic.

---

## 7. Cross-cutting findings

Three things explain many stage-level failures.

First, seed variance is real. A single run is not evidence. The same
configuration varied by several percent, and on one social graph by more than a
factor of two. Any claim needs a median and a worst case, not one number.

Second, hub-only vertices are not isolates. They touch real, very large hyperedges,
and their cut contribution is real. Packing them arbitrarily is not
cut-neutral. They need a scored destination that is consistent across ranks.
This is the main algorithmic gap in the coarsener.

Third, no single matcher wins. Central matching is the quality reference at low
rank counts. Owner matching lowers communication and can be more rank-stable,
but it loses global order and can stall on power-law graphs. Two-stage matching
helps when locality matches the machine and hurts when the useful merges are
cross-node. The right conclusion is an adaptive choice or a portfolio.

---

## Practical rules

These are the concrete lessons, short enough to use as a checklist.

### Data layer

- Use one-dimensional ownership by default: one machine owns each vertex and its
  complete hyperedge list.
- Do not use a two-dimensional layout as the main layout. It is only for
  extremely skewed inputs where no single machine can hold a vertex’s hyperedge
  list; on ordinary graphs its constant cross-machine conversations cost more
  than they save.
- Keep the “cheap to compare” limit and the “small enough to store whole” limit
  separate. Do not let the storage limit decide what can be scored.
- Count decision traffic separately from data movement, so a matcher
  bottleneck is not mistaken for a refiner bottleneck.

### Coarsener

- Use cluster-level agglomeration as the main merge mechanism. Pair-only
  matching leaves too many vertices unmatched and hands the leftovers to an
  arbitrary fallback.
- Use exact similarity on small and medium hyperedges.
- Use hashing only to propose candidates. Never use a hash as the score; verify
  the candidate with the exact hyperedge overlap.
- Pack only true isolates. Do not remove and repack vertices that touch a real,
  large hyperedge; that changes the coarse topology.
- Do not use SlashBurn, small-component contraction, community detection, or
  synchronous label propagation as the main coarsener. They optimize
  compression or modularity, not cut, and they forbid or prefer the wrong
  merges. They are candidate generators or special cases at best.
- Do not use hard fixed domains. Use a soft locality preference or a first
  node-local stage.
- Do not use one anchor per hub. Use a few global anchors chosen once by the
  hyperedge owner; per-rank anchors split a global hub incoherently.
- Do not use all-root packing as a fallback. Only true isolates are safe.
- Cap cluster weight and limit how much of the connected graph may merge per
  level. The cap controls cluster size; the budget preserves intermediate
  levels for the refiner.

### Initial cut

- Run greedy growing before FM. A random balanced start gives almost every
  large hyperedge vertices on both sides, so FM sees zero gain and cannot move.
- Run several greedy-growing seeds on the tiny core and keep the best.
- Use flow on the core or below the fold, not on fine distributed levels.
- Use recursive bisection for k greater than two. Do not rely on a direct k-way
  split for balance.

### Projection and uncoarsening

- Project labels, then refine. Projection preserves the cut.
- Below the fold, replicate the level and run serial FM and flow with different
  seeds. This is the right use of the hardware; distributed collectives would
  dominate on a tiny graph.
- Do not judge a configuration on one seed. Use a median and a worst case.
- Use a multi-seed coarse portfolio to control the variance that comes from
  coarsening decisions.

### Refiner

- Use the batched impulse scan above the fold. It replays moves exactly, uses a
  fixed small collective per round, and commits a balanced prefix.
- Do not use rank-local FM on arbitrary contiguous slices. If the other pins of
  a hyperedge are frozen on another rank, the local gain is wrong and most moves
  are rolled back.
- Keep flow below the fold. On a fine level the boundary region is essentially
  the whole graph.
- Keep diffusion and Jet-style refinement as opt-in experiments, not defaults.
- Do not synchronize per move. One barrier per move destroys parallelism.

## Open directions

The two failures the experiments actually exposed are hub-only vertices with no
consistent destination, and seed/rank variance in the coarse hierarchy. The
next work should address those directly: global hub voting with anchors chosen
once by the hyperedge owner, star absorption or pseudo-forest matching to replace
strict mutual pairs, net-centric proposal generation, a multi-seed coarse
portfolio, rank folding, and a real two-node validation.

# Test matrices and their structure

The partitioner reads a square sparse matrix and treats it as a hypergraph:

- each **row** is a vertex;
- each **column** is a hyperedge (net);
- a nonzero at row `r`, column `c` means that vertex `r` belongs to hyperedge `c`.

For symmetric matrices the loader duplicates the off-diagonal entries, so the
number of hypergraph pins is roughly twice the number of stored entries. The
table below reports the pins after that conversion and after duplicate
row–column pairs are removed, which is what the code actually sees.

## Core set used in the final screen

| Matrix | Family / structure | Vertices | Pins | Hyperedges | Avg pins | Max pins | Max vertex degree | Nets > 64 pins | Why it is in the set |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bcsstk13` | small structural FEM | 2,003 | 83,883 | 2,003 | 42 | 95 | 95 | 347 | fast correctness and smoke test; not a quality benchmark |
| `consph` | 3D FEM, concentric spheres | 83,334 | 6,010,480 | 83,334 | 72 | 81 | 81 | 68,748 | nearly every net is medium-sized (65–81 pins); tests the exact-scoring vs storage threshold |
| `cant` | 3D FEM cantilever | 62,451 | 4,007,383 | 62,451 | 64 | 78 | 78 | 37,338 | another regular mesh with mostly medium nets |
| `torso1` | biomedical 2D/3D FEM | 116,158 | 6,061,943 | 87,348 non-empty | 69 | 1,224 | 2,047 | 5,706 | medium nets plus a heavy tail; tests adaptive thresholds and vertex hubs |
| `shipsec1` | ship-section structural FEM | 140,874 | 7,813,404 | 140,874 | 56 | 102 | 102 | 25,674 | many nets just above 64 pins; tests where the threshold should sit |
| `web-Google` | web graph, power-law | 875,713 | 5,105,039 | 714,545 non-empty | 7 | 6,326 | 456 | 8,002 | sparse graph with a few strong hubs and many dangling vertices |
| `webbase-1M` | web graph, extreme hubs | 1,000,005 | 3,105,536 | 1,000,005 | 3 | 28,685 | 4,700 | 9,656 | extremely sparse with very large hubs; stress for hub handling |
| `com-youtube` | social graph, power-law | 1,134,890 | 5,975,248 | 1,134,890 | 5 | 28,754 | 28,754 | 10,037 | social structure, no true isolates, many hub-only vertices |

## Optional stress cases

| Matrix | Family / structure | Vertices | Pins | Hyperedges | Avg pins | Max pins | Nets > 64 pins | Why |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `bcsstk30` | structural FEM | 28,924 | 2,043,492 | 28,924 | 71 | 219 | 19,754 | large fraction of medium-sized nets with a short tail |
| `psmigr_1` | inter-county population flow | 3,140 | 543,162 | 3,140 | 173 | 2,464 | 1,975 | very dense, small vertex set; useful for hub and flow stress |

## What the columns mean

- **Vertices** is the number of rows.
- **Pins** is the number of vertex–hyperedge memberships after symmetrization
  and duplicate removal.
- **Hyperedges** is the number of columns that actually contain at least one
  pin. A matrix can have empty columns; those do not create a hyperedge in the
  loader.
- **Avg pins** is the average hyperedge size.
- **Max pins** is the largest hyperedge, i.e. the largest matrix column.
- **Max vertex degree** is the largest number of hyperedges incident to one
  vertex. For a symmetric matrix with no empty rows it equals the largest
  column; for a general matrix it can be different.
- **Nets > 64 pins** is the number of hyperedges that an old single-threshold
  implementation would classify as “hubs.” It shows why the threshold must
  depend on the graph family.

## How to describe the families in one sentence each

- **FEM / structural matrices** have regular, medium-sized hyperedges. Almost
  every net is large enough to be expensive for all-pairs comparison, but small
  enough to be compared exactly with a proper threshold. This is the regime
  where a single low storage threshold is most damaging.
- **Web and social matrices** are sparse on average but have a long tail of very
  large hyperedges. Most vertices have degree 3–7, a few have degree thousands,
  and many vertices touch only the huge hyperedges. This is the regime where
  hub handling and global anchors matter.
- **Dense small matrices** have few vertices but very large hyperedges. They are
  useful as a stress test for hub code and for checking that a small vertex
  count does not automatically mean an easy graph.

## Note on `torso1`

The local `torso1.mtx` header reports 8,516,500 stored entries, but the file
contains about 6,061,943 usable row–column entries. The table reports what the
loader actually reads. If the header matters for a fair comparison with another
tool, verify that the file has not been truncated or rewritten.

#pragma once
#include <cstdint>
#include <vector>

struct Hypergraph;
struct CommLog;

struct BisectResult {
  std::vector<int> part;
  int cut = 0;
  double imbalance = 1.0;
  bool balanced = false;
};

// FM feasibility scan.  false (default) = the original top-of-queue check;
// true = look past heavy infeasible tops (up to 64) so a pass does not end
// while a lighter feasible move is queued.  Measured: consph k=2 5422 -> 5336,
// RMAT 548 -> 533, but consph k=8 24731 -> 26028, so it is opt-in.
void set_scan_feasible(bool on);

// One GHG trial from a seed + serial FM refine (shared-memory equivalent).
BisectResult ghg_seed_bisect(Hypergraph h, uint64_t seed, double eps);
// One 2-source farthest-pair weighted bipartite SSSP trial + serial FM refine.
BisectResult sssp_2src_bisect(Hypergraph h, uint64_t seed, double eps);
void serial_fm_refine(Hypergraph& h, double eps, int maxpasses = 5,
                      const std::vector<char>* locked = nullptr,
                      int patience = 0);

// CPU emulation of FM on P ranks. Every round each rank runs one FM pass over
// its own vertices (owner[v]; a slice of the ids when owner does not fit),
// with the others frozen and 1/P of the balance slack, and keeps its best
// balanced prefix. The prefixes are merged round-robin by local step, the
// exact cut change of the merged order comes from compute_impulse, and the
// best balanced prefix of it is committed. Stops when that prefix is empty
// or after maxrounds. P = 1 is serial_fm_refine.
struct RankFmStats {
  int rounds = 0;
  int64_t proposed = 0;  // moves in the merged sequences
  int64_t kept = 0;      // moves committed
  int boundary = 0;          // boundary vertices at the start
  int frozen_boundary = 0;   // of those, on a net with pins of another rank
};
void rank_local_fm_refine(Hypergraph& h, double eps, int P,
                          const std::vector<int>& owner, int maxrounds,
                          RankFmStats* stats = nullptr);
// One round's merged sequence. h is left as it was.
struct Frontier;
Frontier rank_local_proposals(Hypergraph& h, double eps, int P,
                              const std::vector<int>& owner);
// SM-parallel init emulation: nseeds independent trials, all-reduce best
// post-refinement (cut, imbalance) — fabric sees 2 scalars + winner labels.
// seed_offset 0 uses the historical base 0x1234. A positive offset shifts
// every trial the same way, so one seed is reproducible and distinct.
BisectResult init_partition_dist(const Hypergraph& hm, double eps, int nseeds,
                                 CommLog* comm, uint64_t seed_offset = 0,
                                 bool use_sssp = false);

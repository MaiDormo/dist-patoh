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
void serial_fm_refine(Hypergraph& h, double eps, int maxpasses = 5);
// SM-parallel init emulation: nseeds independent trials, all-reduce best
// post-refinement (cut, imbalance) — fabric sees 2 scalars + winner labels.
BisectResult init_partition_dist(const Hypergraph& hm, double eps, int nseeds,
                                 CommLog* comm);

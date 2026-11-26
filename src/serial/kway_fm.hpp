#pragma once
#include <vector>
#include "serial/bfm.hpp"  // reuse Move, Frontier

struct Hypergraph;
struct CommLog;
struct Dist;

// K-way state: per-part pin counts sigma[e*k+p] (bisection Hypergraph only
// holds 2). Built from bisection topology + assembled k-way labels.
struct KWayState {
  int nverts = 0, nnets = 0, k = 0;
  std::vector<int> v_w, e_w, v_ptr, v_nets, e_ptr, e_pins;
  std::vector<int> part;   // values in [0,k)
  std::vector<int> sigma;  // nnets*k pin counts
};

KWayState kway_from_topology(const Hypergraph& h,
                             const std::vector<int>& labels, int k);
void kway_recompute_sigma(KWayState& h);
int kway_cut(const KWayState& h);  // connectivity cost
int kway_gain(const KWayState& h, int v, int to);  // exact gain v -> to
int kway_gain_from_ghost(const KWayState& h, int v, int to); // 3-state saturating ghost evaluation
bool kway_is_boundary(const KWayState& h, int v);

// One frontier: per vertex its best destination (<=1 move per vert).
Frontier kway_propose_frontier(const KWayState& h, double phi, int nemu_gpus,
                               CommLog* comm, double gain_floor = 1.0);
// Exact per-net simulation along the prefix order (multi-transition safe).
std::vector<int> kway_compute_impulse(const KWayState& h, const Frontier& F,
                                      CommLog* comm = nullptr);

struct KWayReconcileResult {
  std::vector<int> commit_idx;  // positions into F.moves
  int delta = 0;
  int jstar = 0;
  bool repaired = false;
};
KWayReconcileResult kway_reconcile(const KWayState& h, const Frontier& F,
                                   double eps, CommLog* comm);
std::vector<int> kway_brute_prefix_deltas(KWayState h, const Frontier& F);
void kway_commit(KWayState& h, const Frontier& F,
                 const KWayReconcileResult& r, CommLog* comm,
                 const Dist* dist = nullptr);

struct KWayStats {
  int rounds = 0, moved = 0;
  std::vector<int> sizes, depths;  // |F| and committed prefix per round
};
// Final global pass over the assembled k-way partition.
KWayStats kway_refine(KWayState& h, double eps, double phi, int maxrounds,
                      int nemu_gpus, CommLog* comm, double gain_floor = 1.0,
                      const Dist* dist = nullptr);

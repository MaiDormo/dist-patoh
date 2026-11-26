#pragma once
#include <vector>

struct Hypergraph;
struct CommLog;

struct Dist;

struct Move {
  int v, to, gain, w;
};
struct Frontier {
  std::vector<Move> moves;  // sorted m_1..m_q (gain desc, lighter, smaller id)
};

// 3-state saturating ghost evaluation: only tests min(2, sigma) in {0, 1, 2+}.
int exact_gain_from_ghost(const Hypergraph& h, int v);

// A. local exact-gain filter over owned boundary verts (one bulk merge).
// `gain_floor` keeps the phi-band from degenerating on integer gains: with
// keep = -phi*gmax and gmax <= 3 the condition is exactly g >= 0, so all
// negative-gain moves (FM's only escape from local minima) are stripped.
Frontier gain_filter_frontier(const Hypergraph& h, double phi, int nemu_gpus,
                              CommLog* comm, double gain_floor = 1.0,
                              int jet_mode = 1, double afterburner_keep = 0.25,
                              int frontier_cap = 0);

// C. parallel per-net impulse + prefix scan. Exposed for the exactness test.
std::vector<int> compute_impulse(const Hypergraph& h, const Frontier& F,
                                 CommLog* comm = nullptr);

struct ReconcileResult {
  std::vector<int> commit_idx;  // positions into F.moves (prefix or repaired subset)
  int delta = 0;
  int jstar = 0;
  bool repaired = false;
};
ReconcileResult reconcile_frontier(const Hypergraph& h, const Frontier& F,
                                   double eps, CommLog* comm);
// Independent checker: re-evaluate cut after each prefix from scratch.
std::vector<int> brute_prefix_deltas(Hypergraph h, const Frontier& F);

// D. owners commit; mirrors refresh; all-reduce 2 weight scalars.
void commit_moves(Hypergraph& h, const Frontier& F, const ReconcileResult& r,
                  CommLog* comm, const Dist* dist = nullptr);

struct BfmStats {
  int rounds = 0, moved = 0;
  std::vector<int> depths;  // j* per committed round
  std::vector<int> sizes;   // |F| per round
};
BfmStats distributed_bfm(Hypergraph& h, double eps, double phi, int maxrounds,
                         int nemu_gpus, CommLog* comm, double gain_floor = 1.0,
                         int jet_mode = 1, bool jet_keepbest = false,
                         int patience = 4, double afterburner_keep = 0.25,
                         int frontier_cap = 0, const Dist* dist = nullptr);

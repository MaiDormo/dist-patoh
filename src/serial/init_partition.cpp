#include "serial/init_partition.hpp"
#include "serial/bfm.hpp"
#include "serial/experiments.hpp"
#include "serial/comm.hpp"
#include "serial/hypergraph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static bool g_scan_feasible = false;
void set_scan_feasible(bool on) { g_scan_feasible = on; }

static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Max-heap with lazy deletion. Order: gain desc, seed-tiebreak asc, id asc.
struct GainHeap {
  struct Item {
    int g;
    uint64_t tie;
    int v, ver;
  };
  struct Cmp {
    bool operator()(const Item& a, const Item& b) const {
      if (a.g != b.g) return a.g < b.g;
      if (a.tie != b.tie) return a.tie > b.tie;
      return a.v > b.v;
    }
  };
  std::priority_queue<Item, std::vector<Item>, Cmp> pq;
  std::vector<int> ver;
  std::vector<uint64_t> tieb;
};

static inline void heap_push(GainHeap& hh, int v, int g) {
  hh.ver[v]++;
  hh.pq.push({g, hh.tieb[v], v, hh.ver[v]});
}

static inline int heap_pop_valid(GainHeap& hh, const std::vector<char>& moved,
                                 const std::vector<int>& g) {
  while (!hh.pq.empty()) {
    auto it = hh.pq.top();
    hh.pq.pop();
    if (moved[it.v] || it.ver != hh.ver[it.v]) continue;
    if (it.g != g[it.v]) continue;  // extra safety
    return it.v;
  }
  return -1;
}

// Single-net gain contribution of net e to vertex u (bisection model).
static inline int contrib(const Hypergraph& h, int e, int u) {
  int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
  int w = h.e_w[e];
  if (h.part[u] == 0) return (s0 == 1 ? w : 0) + (s1 == 0 ? -w : 0);
  return (s1 == 1 ? w : 0) + (s0 == 0 ? -w : 0);
}

static inline int exact_gain_of(const Hypergraph& h, int u) {
  int g = 0;
  for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t)
    g += contrib(h, h.v_nets[t], u);
  return g;
}

// ---- Two-queue incremental FM (balance-aware) ----
// pq0 holds moves 0->1, pq1 holds 1->0. Pop only from a part whose move
// keeps weights within eps (or relieves overload when unbalanced).
struct TwoQueueFM {
  Hypergraph& h;
  std::vector<char>& moved;
  std::vector<int> g;
  GainHeap h0, h1;
  std::vector<int> scratch;

  TwoQueueFM(Hypergraph& h_, std::vector<char>& moved_,
             const std::vector<uint64_t>& ties, bool deferred = false)
      : h(h_), moved(moved_) {
    int n = h.nverts;
    g.assign(n, 0);
    h0.ver.assign(n, 0);
    h1.ver.assign(n, 0);
    h0.tieb = ties;
    h1.tieb = ties;
    if (deferred) return;
    for (int v = 0; v < n; ++v) {
      if (moved[v]) continue;
      g[v] = exact_gain_of(h, v);
      if (h.part[v] == 0)
        h0.pq.push({g[v], ties[v], v, 0});
      else
        h1.pq.push({g[v], ties[v], v, 0});
    }
  }

  // Deferred mode: empty both queues and enter only `verts`, in that order.
  // Gains of other vertices are not maintained.
  void load(const std::vector<int>& verts) {
    h0.pq = decltype(h0.pq)();
    h1.pq = decltype(h1.pq)();
    for (int v : verts) {
      g[v] = exact_gain_of(h, v);
      GainHeap& hh = h.part[v] == 0 ? h0 : h1;
      hh.pq.push({g[v], hh.tieb[v], v, hh.ver[v]});
    }
  }

  int peek_valid(GainHeap& hh) {
    while (!hh.pq.empty()) {
      auto it = hh.pq.top();
      if (moved[it.v] || it.ver != hh.ver[it.v] || it.g != g[it.v]) {
        hh.pq.pop();
        continue;
      }
      // stale part? vertex may have flipped part since push (only via
      // apply_move of itself, but then moved[]=1, so unreachable). Neighbors
      // never change part. So heap membership matches part.
      return it.v;
    }
    return -1;
  }

  // Top-of-heap infeasible entries are stashed and restored: a heavy move
  // that breaks balance must not end the pass while a lighter feasible move is
  // still queued (the old code only inspected the top of each queue).
  std::vector<GainHeap::Item> stash;
  // Returns the feasible vertex and, in *out, the exact item that was popped
  // (so the caller can push it back if the other queue wins).
  int find_feasible(GainHeap& hh, bool from0, int w0, int w1, double cap,
                    GainHeap::Item* out) {
    stash.clear();
    int found = -1;
    for (int k = 0; k < 64; ++k) {  // bounded scan keeps the pass O(n log n)
      int v = peek_valid(hh);
      if (v < 0) break;
      int nw0 = from0 ? w0 - h.v_w[v] : w0 + h.v_w[v];
      int nw1 = from0 ? w1 + h.v_w[v] : w1 - h.v_w[v];
      if (nw0 <= cap && nw1 <= cap) {
        if (out) *out = hh.pq.top();
        hh.pq.pop();
        found = v;
        break;
      }
      stash.push_back(hh.pq.top());
      hh.pq.pop();
    }
    for (auto& it : stash) hh.pq.push(it);
    return found;
  }

  // Pop highest-priority feasible move given current weights.
  int pop_feasible(int w0, int w1, int total, double eps) {
    double avg = total / 2.0, cap = (1.0 + eps) * avg;
    bool over0 = w0 > cap, over1 = w1 > cap;
    int c0 = peek_valid(h0), c1 = peek_valid(h1);
    if (over0 && !over1) {
      if (c0 < 0) return -1;
      // moving from overloaded part always relieves; allow even if it
      // slightly overloads the other side (repair mode: still progress).
      h0.pq.pop();
      return c0;
    }
    if (over1 && !over0) {
      if (c1 < 0) return -1;
      h1.pq.pop();
      return c1;
    }
    if (over0 && over1) {
      // Degenerate (single huge vertex): pick higher gain.
      if (c0 < 0) {
        if (c1 < 0) return -1;
        h1.pq.pop();
        return c1;
      }
      if (c1 < 0) {
        h0.pq.pop();
        return c0;
      }
      if (g[c0] >= g[c1]) {
        h0.pq.pop();
        return c0;
      }
      h1.pq.pop();
      return c1;
    }
    // Balanced: only moves that KEEP balance are feasible.  With
    // g_scan_feasible, look past heavy tops instead of ending the pass.
    int f0, f1;
    GainHeap::Item it0{}, it1{};
    bool has0 = false, has1 = false;
    if (g_scan_feasible) {
      f0 = find_feasible(h0, true, w0, w1, cap, &it0);
      f1 = find_feasible(h1, false, w0, w1, cap, &it1);
      has0 = f0 >= 0;
      has1 = f1 >= 0;
    } else {
      f0 = c0;
      if (f0 >= 0) {
        int nw0 = w0 - h.v_w[f0], nw1 = w1 + h.v_w[f0];
        if (nw0 > cap || nw1 > cap) f0 = -1;
      }
      f1 = c1;
      if (f1 >= 0) {
        int nw0 = w0 + h.v_w[f1], nw1 = w1 - h.v_w[f1];
        if (nw0 > cap || nw1 > cap) f1 = -1;
      }
    }
    if (f0 < 0 && f1 < 0) return -1;
    if (f1 < 0) {
      if (!g_scan_feasible) h0.pq.pop();
      return f0;
    }
    if (f0 < 0) {
      if (!g_scan_feasible) h1.pq.pop();
      return f1;
    }
    if (g[f0] > g[f1] || (g[f0] == g[f1] && f0 < f1)) {
      // f0 wins; f1 was already popped by find_feasible -> put it back.
      if (g_scan_feasible && has1) h1.pq.push(it1);
      else if (!g_scan_feasible) h0.pq.pop();
      return f0;
    }
    if (g_scan_feasible && has0) h0.pq.push(it0);
    else if (!g_scan_feasible) h1.pq.pop();
    return f1;
  }

  void apply_move(int v) {
    int p = h.part[v];
    h.part[v] ^= 1;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      // Exact slack skip: moving one pin cannot change ANY neighbour's
      // contribution when the net keeps >=3 pins on the source side and >=2
      // on the target side (no last-pin / first-pin transition).  This makes
      // hub-net moves O(1) instead of O(|e|); the gains are unchanged, so the
      // FM trajectory is bit-identical.
      int sp = h.sigma[(size_t)e * 2 + p];
      int sq = h.sigma[(size_t)e * 2 + (p ^ 1)];
      trans_observe(sp, sq, h.net_size(e));
      if (sp >= 3 && sq >= 2) {
        h.sigma[(size_t)e * 2 + p]--;
        h.sigma[(size_t)e * 2 + (p ^ 1)]++;
        continue;
      }
      int np = h.e_ptr[e + 1] - h.e_ptr[e];
      if ((int)scratch.size() < np) scratch.resize(np);
      int k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v || moved[u]) continue;
        scratch[k] = contrib(h, e, u);  // old sigma
        g[u] -= scratch[k];
        k++;
      }
      h.sigma[(size_t)e * 2 + p]--;
      h.sigma[(size_t)e * 2 + (p ^ 1)]++;
      k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v || moved[u]) continue;
        int nc = contrib(h, e, u);  // new sigma
        g[u] += nc;
        if (nc != scratch[k]) {
          if (h.part[u] == 0) {
            h0.ver[u]++;
            h0.pq.push({g[u], h0.tieb[u], u, h0.ver[u]});
          } else {
            h1.ver[u]++;
            h1.pq.push({g[u], h1.tieb[u], u, h1.ver[u]});
          }
        }
        k++;
      }
    }
  }
};

namespace {

void run_fm_passes(Hypergraph& h, double eps, int maxpasses,
                   const std::vector<char>& base_moved,
                   const std::vector<int>* band_verts, int patience) {
  int total = h.total_weight();
  std::vector<uint64_t> ties(h.nverts);
  for (int v = 0; v < h.nverts; ++v) ties[v] = (uint64_t)v;
  const int max_steps = band_verts ? (int)band_verts->size() : h.nverts;
  for (int pass = 0; pass < maxpasses; ++pass) {
    std::vector<char> moved = base_moved;
    TwoQueueFM fm(h, moved, ties, band_verts != nullptr);
    if (band_verts) fm.load(*band_verts);
    int cut0 = cut_size(h);
    int best_cut = cut0, best_k = -1;
    int w0, w1;
    h.part_weights(w0, w1);
    std::vector<int> order;
    order.reserve(patience > 0 ? std::min(max_steps, patience + 4096) : max_steps);
    int c = cut0;
    for (int step = 0; step < max_steps; ++step) {
      int bv = fm.pop_feasible(w0, w1, total, eps);
      if (bv < 0) break;
      int mv_gain = fm.g[bv];
      moved[bv] = 1;
      fm.apply_move(bv);
      if (h.part[bv] == 0) {
        w0 += h.v_w[bv];
        w1 -= h.v_w[bv];
      } else {
        w0 -= h.v_w[bv];
        w1 += h.v_w[bv];
      }
      order.push_back(bv);
      c -= mv_gain;  // incremental cut: gain == cut decrease of this move
      bool bal = balanced_parts(w0, w1, total, eps);
      if (bal && c < best_cut) {
        best_cut = c;
        best_k = (int)order.size();
      } else if (patience > 0 && bal && step - std::max(0, best_k) >= patience) {
        break;
      }
    }
    // rollback suffix after best prefix
    int keep = (best_k < 0) ? 0 : best_k;
    for (int i = (int)order.size() - 1; i >= keep; --i)
      h.part[order[i]] ^= 1;
    recompute_sigma(h);
    if (best_k < 0 || cut_size(h) >= cut0) break;
  }
}

}  // namespace

// Multi-pass serial FM refinement with rollback to best balanced prefix.
// Optional locked mask pins boundary anchor vertices; patience > 0 stops a pass
// after that many balanced non-improving steps.
void serial_fm_refine(Hypergraph& h, double eps, int maxpasses,
                      const std::vector<char>* locked, int patience) {
  std::vector<char> base_moved(h.nverts, 0);
  if (locked && (int)locked->size() == h.nverts) {
    for (int v = 0; v < h.nverts; ++v)
      if ((*locked)[v]) base_moved[v] = 1;
  }
  run_fm_passes(h, eps, maxpasses, base_moved, nullptr, patience);
}

namespace {

void flip_with_sigma(Hypergraph& h, int v) {
  int p = h.part[v];
  h.part[v] ^= 1;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    h.sigma[(size_t)e * 2 + p]--;
    h.sigma[(size_t)e * 2 + (p ^ 1)]++;
  }
}

// Per-rank FM on one shared Hypergraph. A rank's pass moves only its own
// vertices (every other vertex is marked moved, i.e. frozen), records its
// best balanced prefix, then undoes the whole pass, so every rank starts from
// the same partition.
struct RankLocal {
  Hypergraph& h;
  double eps;
  int P;
  std::vector<std::vector<int>> mine;
  std::vector<char> moved;
  std::vector<uint64_t> ties;
  TwoQueueFM fm;

  static std::vector<uint64_t> id_ties(int n) {
    std::vector<uint64_t> t(n);
    for (int v = 0; v < n; ++v) t[v] = (uint64_t)v;
    return t;
  }

  RankLocal(Hypergraph& h_, double eps_, int P_, const std::vector<int>& owner)
      : h(h_), eps(eps_), P(std::max(1, P_)), mine(P), moved(h_.nverts, 1),
        ties(id_ties(h_.nverts)), fm(h_, moved, ties, /*deferred=*/true) {
    const int n = h.nverts;
    for (int v = 0; v < n; ++v) mine[rank_of(owner, v)].push_back(v);
  }

  int rank_of(const std::vector<int>& owner, int v) const {
    const int n = h.nverts;
    if ((int)owner.size() == n && owner[v] >= 0 && owner[v] < P) return owner[v];
    int r = (int)((int64_t)v * P / std::max(1, n));
    return r >= P ? P - 1 : r;
  }

  // Merged proposal of one round, round-robin by local step index.
  Frontier propose() {
    const int total = h.total_weight();
    int w0, w1;
    h.part_weights(w0, w1);
    const double cap = (1.0 + eps) * total / 2.0;
    // Each rank sees 1/P of the slack on each side: the other ranks' share is
    // added to its starting weights.
    auto share = [&](int w) {
      double s = cap - (double)w;
      if (s <= 0.0 || P == 1) return w;
      return w + (int)std::floor(s * (double)(P - 1) / (double)P);
    };
    std::vector<std::vector<int>> seq(P);
    std::vector<int> order;
    for (int r = 0; r < P; ++r) {
      if (mine[r].empty()) continue;
      for (int v : mine[r]) moved[v] = 0;
      fm.load(mine[r]);
      int vw0 = share(w0), vw1 = share(w1);
      int c = 0, best_c = 0, best_k = -1;
      order.clear();
      for (size_t step = 0; step < mine[r].size(); ++step) {
        int bv = fm.pop_feasible(vw0, vw1, total, eps);
        if (bv < 0) break;
        int gain = fm.g[bv];
        moved[bv] = 1;
        fm.apply_move(bv);
        if (h.part[bv] == 0) {
          vw0 += h.v_w[bv];
          vw1 -= h.v_w[bv];
        } else {
          vw0 -= h.v_w[bv];
          vw1 += h.v_w[bv];
        }
        order.push_back(bv);
        c -= gain;
        if (balanced_parts(vw0, vw1, total, eps) && c < best_c) {
          best_c = c;
          best_k = (int)order.size();
        }
      }
      for (int i = (int)order.size() - 1; i >= 0; --i) flip_with_sigma(h, order[i]);
      if (best_k > 0) seq[r].assign(order.begin(), order.begin() + best_k);
      for (int v : mine[r]) moved[v] = 1;
    }
    Frontier F;
    size_t longest = 0;
    for (const auto& s : seq) longest = std::max(longest, s.size());
    for (size_t i = 0; i < longest; ++i)
      for (int r = 0; r < P; ++r)
        if (i < seq[r].size()) {
          int v = seq[r][i];
          F.moves.push_back({v, h.part[v] ^ 1, 0, h.v_w[v]});
        }
    return F;
  }
};

}  // namespace

Frontier rank_local_proposals(Hypergraph& h, double eps, int P,
                              const std::vector<int>& owner) {
  RankLocal rl(h, eps, P, owner);
  return rl.propose();
}

void rank_local_fm_refine(Hypergraph& h, double eps, int P,
                          const std::vector<int>& owner, int maxrounds,
                          RankFmStats* out) {
  RankFmStats st;
  RankLocal rl(h, eps, P, owner);
  if (out) {
    std::vector<int> rank(h.nverts);
    for (int v = 0; v < h.nverts; ++v) rank[v] = rl.rank_of(owner, v);
    std::vector<char> cross(h.nnets, 0);
    for (int e = 0; e < h.nnets; ++e) {
      if (h.net_size(e) < 2) continue;
      int r0 = rank[h.e_pins[h.e_ptr[e]]];
      for (int t = h.e_ptr[e] + 1; t < h.e_ptr[e + 1]; ++t)
        if (rank[h.e_pins[t]] != r0) {
          cross[e] = 1;
          break;
        }
    }
    for (int v = 0; v < h.nverts; ++v) {
      if (!is_boundary(h, v)) continue;
      ++st.boundary;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t)
        if (cross[h.v_nets[t]]) {
          ++st.frozen_boundary;
          break;
        }
    }
  }
  const int total = h.total_weight();
  for (int round = 0; round < maxrounds; ++round) {
    Frontier F = rl.propose();
    st.rounds = round + 1;
    const int q = (int)F.moves.size();
    if (q == 0) break;
    std::vector<int> D = compute_impulse(h, F);
    int w0, w1;
    h.part_weights(w0, w1);
    int delta = 0, best = 0, bestd = 0;
    for (int j = 1; j <= q; ++j) {
      const Move& m = F.moves[j - 1];
      delta += D[j];
      if (m.to == 0) {
        w0 += m.w;
        w1 -= m.w;
      } else {
        w0 -= m.w;
        w1 += m.w;
      }
      if (delta > bestd && balanced_parts(w0, w1, total, eps)) {
        bestd = delta;
        best = j;
      }
    }
    st.proposed += q;
    st.kept += best;
    for (int j = 0; j < best; ++j) flip_with_sigma(h, F.moves[j].v);
    if (best == 0) break;
  }
  if (out) *out = st;
}

// True frontier-only GHG: heap contains ONLY neighbors of growing Part 0.
// Non-adjacent vertices are invisible until they touch the frontier; a fresh
// random seed is drawn only when the frontier empties (disconnected comp).
// Gains maintained incrementally O(1) per pin (no full-degree recompute).
BisectResult ghg_seed_bisect(Hypergraph h, uint64_t seed, double eps) {
  int total = h.total_weight();
  std::fill(h.part.begin(), h.part.end(), 1);
  recompute_sigma(h);
  int n = h.nverts;
  int w0 = 0, w1 = total;
  int target = (total + 1) / 2;
  std::vector<char> moved(n, 0), in_heap(n, 0);
  std::vector<int> g(n, 0);
  std::vector<uint64_t> ties(n);
  for (int v = 0; v < n; ++v) ties[v] = splitmix64((uint64_t)v ^ seed);
  GainHeap hh;
  hh.ver.assign(n, 0);
  hh.tieb = ties;
  std::vector<int> olds;
  auto add_frontier = [&](int u) {
    if (moved[u] || in_heap[u]) return;
    int gg = 0;
    for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t)
      gg += contrib(h, h.v_nets[t], u);
    g[u] = gg;
    in_heap[u] = 1;
    hh.pq.push({g[u], ties[u], u, hh.ver[u]});
  };
  auto pop_frontier = [&]() -> int {
    while (!hh.pq.empty()) {
      auto it = hh.pq.top();
      hh.pq.pop();
      if (moved[it.v] || it.ver != hh.ver[it.v] || it.g != g[it.v]) continue;
      return it.v;
    }
    return -1;
  };
  // Incremental move 1->0 for frontier GHG: O(sum|e|) per move, O(1) per pin.
  // Only tracks vertices already in heap; new frontier added by caller.
  auto ghg_apply = [&](int v) {
    int p = h.part[v];  // expect 1
    // old contribs for tracked neighbors
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int sp = h.sigma[(size_t)e * 2 + p];
      int sq = h.sigma[(size_t)e * 2 + (p ^ 1)];
      if (sp >= 3 && sq >= 2) {
        h.sigma[(size_t)e * 2 + p]--;
        h.sigma[(size_t)e * 2 + (p ^ 1)]++;
        continue;
      }
      int np = h.e_ptr[e + 1] - h.e_ptr[e];
      if ((int)olds.size() < np) olds.resize(np);
      int k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v || moved[u] || !in_heap[u]) {
          olds[k++] = 0;
          continue;
        }
        int oc = contrib(h, e, u);
        olds[k++] = oc;
        g[u] -= oc;
      }
      h.sigma[(size_t)e * 2 + p]--;
      h.sigma[(size_t)e * 2 + (p ^ 1)]++;
      k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v || moved[u] || !in_heap[u]) {
          k++;
          continue;
        }
        int nc = contrib(h, e, u);
        g[u] += nc;
        if (nc != olds[k]) {
          hh.ver[u]++;
          hh.pq.push({g[u], ties[u], u, hh.ver[u]});
        }
        k++;
      }
    }
    h.part[v] ^= 1;
  };
  // deterministic RNG for seed selection
  uint64_t rng = seed ^ 0x9e3779b97f4a7c15ull;
  auto rnd_next = [&]() {
    rng = splitmix64(rng);
    return rng;
  };
  // initial seed: random vertex to Part 0
  int nplaced = 0;
  if (n > 0) {
    int v0 = (int)(rnd_next() % (uint64_t)n);
    ghg_apply(v0);
    moved[v0] = 1;
    nplaced++;
    w0 += h.v_w[v0];
    w1 -= h.v_w[v0];
    for (int t = h.v_ptr[v0]; t < h.v_ptr[v0 + 1]; ++t) {
      int e = h.v_nets[t];
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) add_frontier(h.e_pins[s]);
    }
  }
  while (w0 < target && nplaced < n) {
    int bv = pop_frontier();
    if (bv < 0) {
      // disconnected: fresh random seed among unmoved
      int v0 = -1;
      for (int tries = 0; tries < n; ++tries) {
        int cand = (int)(rnd_next() % (uint64_t)n);
        if (!moved[cand]) {
          v0 = cand;
          break;
        }
      }
      if (v0 < 0) {
        for (int v = 0; v < n; ++v)
          if (!moved[v]) {
            v0 = v;
            break;
          }
      }
      if (v0 < 0) break;
      ghg_apply(v0);
      moved[v0] = 1;
      nplaced++;
      w0 += h.v_w[v0];
      w1 -= h.v_w[v0];
      for (int t = h.v_ptr[v0]; t < h.v_ptr[v0 + 1]; ++t) {
        int e = h.v_nets[t];
        for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) add_frontier(h.e_pins[s]);
      }
      continue;
    }
    // grow: move bv 1->0 (it is in part 1 by construction)
    ghg_apply(bv);
    moved[bv] = 1;
    nplaced++;
    for (int t = h.v_ptr[bv]; t < h.v_ptr[bv + 1]; ++t) {
      int e = h.v_nets[t];
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) add_frontier(h.e_pins[s]);
    }
    w0 += h.v_w[bv];
    w1 -= h.v_w[bv];
  }
  serial_fm_refine(h, eps);
  BisectResult r;
  r.part = h.part;
  r.cut = cut_size(h);
  h.part_weights(w0, w1);
  double avg = total / 2.0;
  r.imbalance = avg > 0.0 ? std::max(w0, w1) / avg - 1.0 : 0.0;
  r.balanced = balanced_parts(w0, w1, total, eps);
  return r;
}

BisectResult sssp_2src_bisect(Hypergraph h, uint64_t seed, double eps) {
  const int n = h.nverts;
  const int m = h.nnets;
  if (n <= 1) {
    h.part.assign(n, 0);
    recompute_sigma(h);
    BisectResult r;
    r.part = h.part;
    r.cut = 0;
    r.imbalance = 0.0;
    r.balanced = true;
    return r;
  }

  // Hyperedge traversal length l(e) = (|e| - 1) / w(e): routes through tight heavy local nets.
  std::vector<double> net_len((size_t)m, 1e30);
  for (int e = 0; e < m; ++e) {
    int sz = h.e_ptr[e + 1] - h.e_ptr[e];
    if (sz >= 2) {
      double w = (double)std::max(1, e < (int)h.e_w.size() ? h.e_w[e] : 1);
      net_len[e] = (double)(sz - 1) / w;
    }
  }

  uint64_t rng = seed ^ 0xbf58476d1ce4e5b9ull;
  auto rnd_next = [&]() {
    rng = splitmix64(rng);
    return rng;
  };
  std::vector<uint64_t> tie((size_t)n);
  for (int v = 0; v < n; ++v) tie[v] = splitmix64(seed ^ ((uint64_t)(v + 1) * 0x94d049bb133111ebull));

  struct DItem {
    double d;
    uint64_t t;
    int v;
    bool operator>(const DItem& o) const {
      if (d != o.d) return d > o.d;
      if (t != o.t) return t > o.t;
      return v > o.v;
    }
  };

  auto farthest_from = [&](int src) -> int {
    constexpr double kInf = 1e300;
    std::vector<double> dist((size_t)n, kInf);
    std::vector<char> net_done((size_t)m, 0);
    std::priority_queue<DItem, std::vector<DItem>, std::greater<DItem>> pq;
    dist[src] = 0.0;
    pq.push({0.0, tie[src], src});
    int far_v = src;
    double far_d = -1.0;
    while (!pq.empty()) {
      DItem cur = pq.top();
      pq.pop();
      if (cur.d > dist[cur.v]) continue;
      if (cur.d > far_d || (cur.d == far_d && tie[cur.v] < tie[far_v])) {
        far_d = cur.d;
        far_v = cur.v;
      }
      for (int i = h.v_ptr[cur.v]; i < h.v_ptr[cur.v + 1]; ++i) {
        int e = h.v_nets[i];
        if (net_done[e] || net_len[e] >= 1e29) continue;
        net_done[e] = 1;
        double nd = cur.d + net_len[e];
        for (int j = h.e_ptr[e]; j < h.e_ptr[e + 1]; ++j) {
          int u = h.e_pins[j];
          if (nd < dist[u]) {
            dist[u] = nd;
            pq.push({nd, tie[u], u});
          }
        }
      }
    }
    return far_v;
  };

  int r0 = (int)(rnd_next() % (uint64_t)n);
  int s0 = farthest_from(r0);
  int s1 = farthest_from(s0);
  if (s1 == s0) s1 = (s0 + 1) % n;

  // Balanced 2-source weighted Dijkstra region growing from farthest pair (s0, s1).
  h.part.assign(n, -1);
  constexpr double kInf = 1e300;
  std::vector<double> dist0((size_t)n, kInf), dist1((size_t)n, kInf);
  std::vector<char> net_done0((size_t)m, 0), net_done1((size_t)m, 0);
  std::priority_queue<DItem, std::vector<DItem>, std::greater<DItem>> pq[2];
  dist0[s0] = 0.0;
  dist1[s1] = 0.0;
  pq[0].push({0.0, tie[s0], s0});
  pq[1].push({0.0, tie[s1], s1});

  double total = h.total_weight();
  double w[2] = {0.0, 0.0};
  int placed = 0;
  int scan_pos = 0;
  auto assign_and_relax = [&](int side, int v, double dcur) {
    h.part[v] = side;
    w[side] += (double)h.v_w[v];
    placed++;
    auto& dist = (side == 0) ? dist0 : dist1;
    auto& ndone = (side == 0) ? net_done0 : net_done1;
    for (int i = h.v_ptr[v]; i < h.v_ptr[v + 1]; ++i) {
      int e = h.v_nets[i];
      if (ndone[e] || net_len[e] >= 1e29) continue;
      ndone[e] = 1;
      double nd = dcur + net_len[e];
      for (int j = h.e_ptr[e]; j < h.e_ptr[e + 1]; ++j) {
        int u = h.e_pins[j];
        if (h.part[u] >= 0) continue;
        if (nd < dist[u]) {
          dist[u] = nd;
          pq[side].push({nd, tie[u], u});
        }
      }
    }
  };

  auto pop_unassigned = [&](int side, int& out_v, double& out_d) -> bool {
    auto& dist = (side == 0) ? dist0 : dist1;
    while (!pq[side].empty()) {
      DItem cur = pq[side].top();
      pq[side].pop();
      if (h.part[cur.v] >= 0 || cur.d > dist[cur.v]) continue;
      out_v = cur.v;
      out_d = cur.d;
      return true;
    }
    return false;
  };

  while (placed < n) {
    int pref = (w[0] <= w[1]) ? 0 : 1;
    int v = -1;
    double dv = 0.0;
    if (pop_unassigned(pref, v, dv)) {
      assign_and_relax(pref, v, dv);
    } else if (pop_unassigned(pref ^ 1, v, dv)) {
      assign_and_relax(pref ^ 1, v, dv);
    } else {
      // Disconnected component: pick next unassigned vertex for the lighter side.
      while (scan_pos < n && h.part[scan_pos] >= 0) scan_pos++;
      if (scan_pos >= n) break;
      int u = scan_pos++;
      auto& dist = (pref == 0) ? dist0 : dist1;
      dist[u] = 0.0;
      assign_and_relax(pref, u, 0.0);
    }
  }
  for (int v = 0; v < n; ++v)
    if (h.part[v] < 0) h.part[v] = (w[0] <= w[1]) ? 0 : 1;

  recompute_sigma(h);
  serial_fm_refine(h, eps);
  BisectResult r;
  r.part = h.part;
  r.cut = cut_size(h);
  int w0 = 0, w1 = 0;
  h.part_weights(w0, w1);
  double avg = total / 2.0;
  r.imbalance = avg > 0.0 ? (double)std::max(w0, w1) / avg - 1.0 : 0.0;
  r.balanced = balanced_parts(w0, w1, (int)total, eps);
  return r;
}

BisectResult init_partition_dist(const Hypergraph& hm, double eps, int nseeds,
                                 CommLog* comm, uint64_t seed_offset,
                                 bool use_sssp) {
  if (nseeds < 1) nseeds = 1;
  const int extra_sssp = use_sssp ? std::min(4, std::max(1, nseeds / 8)) : 0;
  const int total_seeds = nseeds + extra_sssp;
  std::vector<BisectResult> all(total_seeds);
  const uint64_t base = 0x1234ull + seed_offset;
#pragma omp parallel for schedule(static)
  for (int s = 0; s < total_seeds; ++s) {
    uint64_t sd = base + (uint64_t)s * 0x9e3779b9u;
    all[s] = (s >= nseeds) ? sssp_2src_bisect(hm, sd, eps)
                           : ghg_seed_bisect(hm, sd, eps);
  }
  int best = 0;
  for (int s = 1; s < total_seeds; ++s) {
    // best post-refinement balanced cut; prefer balanced over raw cut
    bool sb = all[s].balanced, bb = all[best].balanced;
    if ((sb && !bb) || (sb == bb && all[s].cut < all[best].cut) ||
        (sb == bb && all[s].cut == all[best].cut &&
         all[s].imbalance < all[best].imbalance))
      best = s;
  }
  if (comm) {
    comm->log_init(2 * 8);  // all-reduce best (cut, imbalance): 2 scalars
    comm->log_init((int64_t)hm.nverts * 4);  // broadcast winner coarse labels
  }
  return all[best];
}

#include "serial/refine_jet_ref.hpp"
#include "serial/hypergraph.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace {

struct Cand {
  int v, gain, w;
};

int internal_allowance(int ic, bool finest) {
  // floor(0.25 * ic) on the finest level, floor(0.75 * ic) otherwise.
  if (ic <= 0) return 0;
  return finest ? ic / 4 : (3 * ic) / 4;
}

void gains_and_boundary(const Hypergraph& h, std::vector<int>& gain,
                        std::vector<int>& internal, std::vector<char>& boundary) {
  const int n = h.nverts;
  gain.assign(n, 0);
  internal.assign(n, 0);
  boundary.assign(n, 0);
  for (int e = 0; e < h.nnets; ++e) {
    int s0 = h.sigma[(size_t)e * 2];
    int s1 = h.sigma[(size_t)e * 2 + 1];
    int w = h.e_w[e];
    int a = h.e_ptr[e], b = h.e_ptr[e + 1];
    if (s0 > 0 && s1 > 0) {
      bool uniq0 = s0 == 1, uniq1 = s1 == 1;
      for (int t = a; t < b; ++t) {
        int v = h.e_pins[t];
        boundary[v] = 1;
        if (uniq0 && h.part[v] == 0) gain[v] += w;
        if (uniq1 && h.part[v] == 1) gain[v] += w;
      }
    } else if ((s0 > 0 && s1 == 0) || (s1 > 0 && s0 == 0)) {
      for (int t = a; t < b; ++t) {
        int v = h.e_pins[t];
        gain[v] -= w;
        internal[v] += w;
      }
    }
  }
}

// Conditional gain of v under the tentative partition, then apply the move
// so later candidates see it. O(degree): only sigma counts are touched.
int conditional_gain_and_apply(int v, std::vector<int>& part, std::vector<int>& sigma,
                               const Hypergraph& h) {
  int from = part[v];
  int to = from ^ 1;
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int sf = sigma[(size_t)e * 2 + from];
    int st = sigma[(size_t)e * 2 + to];
    int w = h.e_w[e];
    if (sf == 1) g += w;
    if (st == 0) g -= w;
  }
  part[v] = to;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    sigma[(size_t)e * 2 + from]--;
    sigma[(size_t)e * 2 + to]++;
  }
  return g;
}

int contrib(const Hypergraph& h, int e, int u) {
  int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
  int w = h.e_w[e];
  if (h.part[u] == 0) return (s0 == 1 ? w : 0) + (s1 == 0 ? -w : 0);
  return (s1 == 1 ? w : 0) + (s0 == 0 ? -w : 0);
}

// Highest-gain (cheapest cut) moves off the overloaded side, each vertex at
// most once, and only when the destination stays inside the balance limit.
void rebalance(Hypergraph& h, double eps) {
  const int n = h.nverts;
  const int total = h.total_weight();
  if (n <= 0 || total <= 0) return;
  int w0, w1;
  h.part_weights(w0, w1);
  if (balanced_parts(w0, w1, total, eps)) return;

  std::vector<int> g(n, 0);
  for (int v = 0; v < n; ++v) g[v] = exact_gain(h, v);
  std::vector<char> moved(n, 0);
  std::vector<int> ver(n, 0);
  std::vector<int> scratch;

  struct Item {
    int g, w, v, ver;
  };
  struct Cmp {
    bool operator()(const Item& a, const Item& b) const {
      if (a.g != b.g) return a.g < b.g;
      if (a.w != b.w) return a.w > b.w;
      return a.v > b.v;
    }
  };
  std::priority_queue<Item, std::vector<Item>, Cmp> pq0, pq1;
  auto push = [&](int v) {
    if (moved[v] || h.v_w[v] <= 0) return;
    ver[v]++;
    Item it{g[v], h.v_w[v], v, ver[v]};
    if (h.part[v] == 0) pq0.push(it);
    else pq1.push(it);
  };
  for (int v = 0; v < n; ++v) push(v);

  auto pop_side = [&](int side) -> int {
    auto& pq = side == 0 ? pq0 : pq1;
    while (!pq.empty()) {
      Item it = pq.top();
      pq.pop();
      if (moved[it.v] || it.ver != ver[it.v]) continue;
      if (h.part[it.v] != side || it.g != g[it.v]) continue;
      return it.v;
    }
    return -1;
  };

  auto apply_move = [&](int v) {
    int p = h.part[v];
    h.part[v] ^= 1;
    if (p == 0) {
      w0 -= h.v_w[v];
      w1 += h.v_w[v];
    } else {
      w0 += h.v_w[v];
      w1 -= h.v_w[v];
    }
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
      if ((int)scratch.size() < np) scratch.resize(np);
      int k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v) continue;
        scratch[k] = contrib(h, e, u);
        g[u] -= scratch[k];
        ++k;
      }
      h.sigma[(size_t)e * 2 + p]--;
      h.sigma[(size_t)e * 2 + (p ^ 1)]++;
      k = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u == v) continue;
        int nc = contrib(h, e, u);
        g[u] += nc;
        if (nc != scratch[k] && !moved[u]) push(u);
        ++k;
      }
    }
    moved[v] = 1;
  };

  const double limit = (1.0 + eps) * (total / 2.0);
  for (int guard = 0; guard < n && !balanced_parts(w0, w1, total, eps); ++guard) {
    bool over0 = w0 > limit, over1 = w1 > limit;
    int side;
    if (over0 && !over1) side = 0;
    else if (over1 && !over0) side = 1;
    else if (over0 && over1) side = w0 >= w1 ? 0 : 1;
    else break;
    std::vector<int> skipped;
    int chosen = -1;
    while (true) {
      int v = pop_side(side);
      if (v < 0) break;
      int dest = side == 0 ? w1 + h.v_w[v] : w0 + h.v_w[v];
      if (dest <= limit) {
        chosen = v;
        break;
      }
      skipped.push_back(v);
    }
    for (int v : skipped) {
      // Put non-fitting vertices back. They stay ineligible for this
      // search but remain candidates if the limit later changes.
      if (!moved[v] && h.part[v] == side) push(v);
    }
    if (chosen < 0) break;
    apply_move(chosen);
  }
}

}  // namespace

int jet_ref_refine(Hypergraph& h, double eps, bool finest) {
  const int n = h.nverts;
  if (n <= 0) return 0;
  const int total = h.total_weight();
  std::vector<int> best = h.part;
  int w0, w1;
  h.part_weights(w0, w1);
  bool best_ok = balanced_parts(w0, w1, total, eps);
  int best_cut = best_ok ? cut_size(h) : INT_MAX;

  std::vector<int> gain, internal;
  std::vector<char> boundary;
  int stall = 0, rounds = 0;
  while (stall < 12 && rounds < 100000) {
    ++rounds;
    std::vector<int> before = h.part;
    gains_and_boundary(h, gain, internal, boundary);
    std::vector<Cand> cand;
    cand.reserve(n / 8 + 1);
    for (int v = 0; v < n; ++v) {
      if (!boundary[v]) continue;
      int allow = internal_allowance(internal[v], finest);
      if (gain[v] >= -allow)
        cand.push_back({v, gain[v], h.v_w[v]});
    }
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });

    std::vector<int> tent_part = h.part;
    std::vector<int> tent_sigma = h.sigma;
    std::vector<int> kept;
    kept.reserve(cand.size());
    for (const Cand& c : cand) {
      int cg = conditional_gain_and_apply(c.v, tent_part, tent_sigma, h);
      if (cg > 0) kept.push_back(c.v);
    }
    if (!kept.empty()) {
      for (int v : kept) h.part[v] ^= 1;
      recompute_sigma(h);
    }
    rebalance(h, eps);

    h.part_weights(w0, w1);
    if (balanced_parts(w0, w1, total, eps)) {
      int cut = cut_size(h);
      if (!best_ok || cut < best_cut) {
        best_ok = true;
        best_cut = cut;
        best = h.part;
        stall = 0;
      } else {
        ++stall;
      }
    } else {
      ++stall;
    }
    if (kept.empty() && h.part == before) break;
  }
  h.part = std::move(best);
  recompute_sigma(h);
  return rounds;
}

namespace {

int net_contrib(const Hypergraph& h, int e, int u) {
  int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
  int w = h.e_w[e];
  if (h.part[u] == 0) return (s0 == 1 ? w : 0) + (s1 == 0 ? -w : 0);
  return (s1 == 1 ? w : 0) + (s0 == 0 ? -w : 0);
}

// Flip v and refresh neighbour gains. Large nets that cannot change a
// neighbour's contribution are O(1).
void lfm_apply(Hypergraph& h, int v, std::vector<int>& g, int& w0, int& w1,
               std::vector<int>& scratch) {
  int p = h.part[v];
  h.part[v] ^= 1;
  if (p == 0) {
    w0 -= h.v_w[v];
    w1 += h.v_w[v];
  } else {
    w0 += h.v_w[v];
    w1 -= h.v_w[v];
  }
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
    if ((int)scratch.size() < np) scratch.resize(np);
    int k = 0;
    for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
      int u = h.e_pins[s];
      if (u == v) continue;
      scratch[k] = net_contrib(h, e, u);
      g[u] -= scratch[k];
      ++k;
    }
    h.sigma[(size_t)e * 2 + p]--;
    h.sigma[(size_t)e * 2 + (p ^ 1)]++;
    k = 0;
    for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
      int u = h.e_pins[s];
      if (u == v) continue;
      g[u] += net_contrib(h, e, u);
      ++k;
    }
  }
}

}  // namespace

int lfm_refine(Hypergraph& h, double eps) {
  const int n = h.nverts;
  if (n <= 0) return 0;
  const int total = h.total_weight();
  const int kMaxSeeds = 2048;
  const int kMoves = 12;
  const int kRegion = 48;
  int passes = 0;
  std::vector<int> scratch;
  for (int pass = 0; pass < 8; ++pass) {
    ++passes;
    std::vector<int> origin = h.part;
    int w0, w1;
    h.part_weights(w0, w1);
    const int cut0 = cut_size(h);
    std::vector<int> g(n, 0);
    for (int v = 0; v < n; ++v) g[v] = exact_gain(h, v);

    std::vector<int> boundary;
    boundary.reserve(n / 8 + 1);
    for (int v = 0; v < n; ++v)
      if (is_boundary(h, v)) boundary.push_back(v);
    if (boundary.empty()) break;
    std::sort(boundary.begin(), boundary.end(), [&](int a, int b) {
      if (g[a] != g[b]) return g[a] > g[b];
      return a < b;
    });
    const int ns = std::min(kMaxSeeds, (int)boundary.size());
    std::vector<std::vector<int>> region(ns);
    std::vector<int> claim(n, -1);
    std::vector<int> nmoves(ns, 0);
    std::vector<char> alive(ns, 1);
    std::vector<char> moved(n, 0);
    for (int i = 0; i < ns; ++i) {
      int v = boundary[i];
      if (claim[v] >= 0) {
        alive[i] = 0;
        continue;
      }
      claim[v] = i;
      region[i].push_back(v);
    }

    auto claim_neighbors = [&](int sid, int v) {
      auto& reg = region[sid];
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1] && (int)reg.size() < kRegion;
           ++t) {
        int e = h.v_nets[t];
        for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1] && (int)reg.size() < kRegion;
             ++s) {
          int u = h.e_pins[s];
          if (moved[u] || claim[u] >= 0) continue;
          claim[u] = sid;
          reg.push_back(u);
        }
      }
    };

    std::vector<int> seq;
    seq.reserve((size_t)ns * kMoves);
    int alive_n = 0;
    for (char a : alive)
      if (a) ++alive_n;
    while (alive_n > 0) {
      bool any = false;
      for (int i = 0; i < ns; ++i) {
        if (!alive[i]) continue;
        if (nmoves[i] >= kMoves) {
          alive[i] = 0;
          --alive_n;
          continue;
        }
        int best = -1, bestg = 0;
        for (int v : region[i]) {
          if (moved[v]) continue;
          int vw = h.v_w[v];
          int nw0 = w0, nw1 = w1;
          if (h.part[v] == 0) {
            nw0 -= vw;
            nw1 += vw;
          } else {
            nw0 += vw;
            nw1 -= vw;
          }
          if (!balanced_parts(nw0, nw1, total, eps)) continue;
          if (best < 0 || g[v] > bestg || (g[v] == bestg && v < best)) {
            best = v;
            bestg = g[v];
          }
        }
        if (best < 0) {
          alive[i] = 0;
          --alive_n;
          continue;
        }
        lfm_apply(h, best, g, w0, w1, scratch);
        moved[best] = 1;
        seq.push_back(best);
        ++nmoves[i];
        claim_neighbors(i, best);
        any = true;
        if (nmoves[i] >= kMoves) {
          alive[i] = 0;
          --alive_n;
        }
      }
      if (!any) break;
    }

    h.part = origin;
    recompute_sigma(h);
    h.part_weights(w0, w1);
    int c = cut0;
    int best_k = 0, best_c = cut0;
    for (int i = 0; i < (int)seq.size(); ++i) {
      int v = seq[i];
      int gv = exact_gain(h, v);
      int p = h.part[v];
      h.part[v] ^= 1;
      if (p == 0) {
        w0 -= h.v_w[v];
        w1 += h.v_w[v];
      } else {
        w0 += h.v_w[v];
        w1 -= h.v_w[v];
      }
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        h.sigma[(size_t)e * 2 + p]--;
        h.sigma[(size_t)e * 2 + (p ^ 1)]++;
      }
      c -= gv;
      if (balanced_parts(w0, w1, total, eps) && c < best_c) {
        best_c = c;
        best_k = i + 1;
      }
    }
    if (best_k < (int)seq.size()) {
      for (int i = (int)seq.size() - 1; i >= best_k; --i) h.part[seq[i]] ^= 1;
      recompute_sigma(h);
    }
    if (best_c >= cut0) {
      h.part = std::move(origin);
      recompute_sigma(h);
      break;
    }
  }
  return passes;
}

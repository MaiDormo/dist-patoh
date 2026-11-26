#include "serial/kway_fm.hpp"
#include "serial/comm.hpp"
#include "serial/dist.hpp"
#include "serial/hypergraph.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

int kway_gain_from_ghost(const KWayState& h, int v, int to) {
  int from = h.part[v];
  if (to == from || to < 0 || to >= h.k) return 0;
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int nb = 0;
    for (int p = 0; p < h.k; ++p) {
      int s = std::min(2, h.sigma[(size_t)e * h.k + p]);
      if (s > 0) nb++;
    }
    int na = nb;
    int s_from = std::min(2, h.sigma[(size_t)e * h.k + from]);
    int s_to = std::min(2, h.sigma[(size_t)e * h.k + to]);
    if (s_from == 1) na--;
    if (s_to == 0) na++;
    g += (nb - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
  }
  return g;
}

KWayState kway_from_topology(const Hypergraph& h,
                             const std::vector<int>& labels, int k) {
  KWayState g;
  g.nverts = h.nverts;
  g.nnets = h.nnets;
  g.k = k;
  g.v_w = h.v_w;
  g.e_w = h.e_w;
  g.v_ptr = h.v_ptr;
  g.v_nets = h.v_nets;
  g.e_ptr = h.e_ptr;
  g.e_pins = h.e_pins;
  g.part = labels;
  kway_recompute_sigma(g);
  return g;
}

void kway_recompute_sigma(KWayState& h) {
  h.sigma.assign((size_t)h.nnets * h.k, 0);
  for (int e = 0; e < h.nnets; ++e)
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      int p = h.part[v];
      if (p >= 0 && p < h.k) h.sigma[(size_t)e * h.k + p]++;
    }
}

// Incremental sigma for a single committed move v->to.
static inline void kway_sigma_apply(KWayState& h, int v, int to) {
  int from = h.part[v];
  if (from == to) return;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    h.sigma[(size_t)e * h.k + from]--;
    h.sigma[(size_t)e * h.k + to]++;
  }
  h.part[v] = to;
}

int kway_cut(const KWayState& h) {
  int cut = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int lambda = 0;
    for (int p = 0; p < h.k; ++p)
      if (h.sigma[(size_t)e * h.k + p] > 0) lambda++;
    if (lambda > 1) cut += h.e_w[e] * (lambda - 1);
  }
  return cut;
}

int kway_gain(const KWayState& h, int v, int to) {
  int from = h.part[v];
  if (to == from || to < 0 || to >= h.k) return 0;
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int nb = 0;
    for (int p = 0; p < h.k; ++p)
      if (h.sigma[(size_t)e * h.k + p] > 0) nb++;
    int na = nb;
    if (h.sigma[(size_t)e * h.k + from] == 1) na--;  // from-side empties
    if (h.sigma[(size_t)e * h.k + to] == 0) na++;    // to-side fills
    g += (nb - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
  }
  return g;
}

// Single-pass best destination: O(|I(v)|*k) once, not O(k^2|I(v)|).
// For each incident net, lambda/from_single computed once (O(k) scan),
// then contributions to all `to` derived in O(1) each.
static void kway_best_to(const KWayState& h, int v, int& bt, int& bg) {
  int from = h.part[v];
  int k = h.k;
  // gain_to[to] for all to
  // Use small stack buffer for k<=32; heap otherwise.
  int gto[32];
  int* gain_to = gto;
  std::vector<int> heap;
  if (k > 32) {
    heap.assign(k, 0);
    gain_to = heap.data();
  } else {
    for (int p = 0; p < k; ++p) gto[p] = 0;
  }
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    size_t base = (size_t)e * k;
    int lambda = 0;
    for (int p = 0; p < k; ++p)
      if (h.sigma[base + p] > 0) lambda++;
    int from_single = (h.sigma[base + from] == 1) ? 1 : 0;
    int w = h.e_w[e];
    for (int to = 0; to < k; ++to) {
      if (to == from) continue;
      int to_empty = (h.sigma[base + to] == 0) ? 1 : 0;
      int na = lambda - from_single + to_empty;
      gain_to[to] += (lambda - 1) * w - (na - 1) * w;
    }
  }
  bt = -1;
  bg = INT_MIN;
  for (int to = 0; to < k; ++to) {
    if (to == from) continue;
    if (gain_to[to] > bg || (gain_to[to] == bg && to < bt)) {
      bg = gain_to[to];
      bt = to;
    }
  }
}

bool kway_is_boundary(const KWayState& h, int v) {
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int lambda = 0;
    for (int p = 0; p < h.k; ++p)
      if (h.sigma[(size_t)e * h.k + p] > 0 && ++lambda > 1) return true;
  }
  return false;
}

// Jet conditional filter for k-way: tilde gain of v->to assuming all
// higher-priority candidates execute. Strips destructive swaps.
static Frontier kway_jet_filter(const KWayState& h, Frontier C,
                                double gain_floor) {
  if (C.moves.empty()) return C;
  std::vector<int> cur_part = h.part;
  std::vector<int> cur_sigma = h.sigma;
  struct Scored {
    Move m;
    int cg;
  };
  std::vector<Scored> sc;
  sc.reserve(C.moves.size());
  int k = h.k;
  for (auto& m : C.moves) {
    int v = m.v, to = m.to;
    int from = cur_part[v];
    int g = 0;
    if (from != to && from >= 0 && from < k && to >= 0 && to < k) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        size_t base = (size_t)e * k;
        int lambda = 0;
        for (int p = 0; p < k; ++p)
          if (cur_sigma[base + p] > 0) lambda++;
        int na = lambda;
        if (cur_sigma[base + from] == 1) na--;
        if (cur_sigma[base + to] == 0) na++;
        g += (lambda - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
      }
    }
    sc.push_back({m, g});
    if (from != to && from >= 0 && from < k && to >= 0 && to < k) {
      cur_part[v] = to;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        cur_sigma[(size_t)e * k + from]--;
        cur_sigma[(size_t)e * k + to]++;
      }
    }
  }
  Frontier F;
  int maxcg = INT_MIN;
  for (auto& s : sc) maxcg = std::max(maxcg, s.cg);
  if (maxcg <= 0) return F;
  double keep = -std::max(gain_floor, 0.25 * (double)maxcg);
  for (auto& s : sc)
    if ((double)s.cg >= keep) {
      Move m = s.m;
      m.gain = s.cg;
      F.moves.push_back(m);
    }
  std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  });
  return F;
}

Frontier kway_propose_frontier(const KWayState& h, double phi, int nemu_gpus,
                               CommLog* comm, double gain_floor) {
  std::vector<std::vector<Move>> local(nemu_gpus);
#pragma omp parallel for schedule(static)
  for (int s = 0; s < nemu_gpus; ++s) {
    int r0 = (int64_t)h.nverts * s / nemu_gpus;
    int r1 = (int64_t)h.nverts * (s + 1) / nemu_gpus;
    int gmax = INT_MIN;
    std::vector<Move>& out = local[s];
    // One pass: boundary test + best destination are each O(|I(v)|*k), so
    // computing them twice (max pass, then filter pass) doubled the cost.
    for (int v = r0; v < r1; ++v) {
      if (!kway_is_boundary(h, v)) continue;
      int bt, bg;
      kway_best_to(h, v, bt, bg);
      if (bt < 0) continue;
      if (bg > gmax) gmax = bg;
      out.push_back({v, bt, bg, h.v_w[v]});
    }
    if (gmax == INT_MIN) {
      out.clear();
      continue;
    }
    // Absolute floor: see gain_filter_frontier (integer-gain degeneracy).
    double keep = -std::max(gain_floor, phi * (double)gmax);
    size_t w = 0;
    for (size_t i = 0; i < out.size(); ++i)
      if ((double)out[i].gain >= keep) out[w++] = out[i];
    out.resize(w);
  }
  Frontier C;
  for (auto& l : local) C.moves.insert(C.moves.end(), l.begin(), l.end());
  std::sort(C.moves.begin(), C.moves.end(), [](const Move& a, const Move& b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  });
  Frontier F = kway_jet_filter(h, std::move(C), gain_floor);
  if (comm && !F.moves.empty())
    comm->log_frontier((int64_t)F.moves.size() * 16, (int64_t)F.moves.size());
  return F;
}

// INVERTED impulse: frontier-driven, per-net chains reused across calls
// (O(|F|) work per round instead of allocating O(|N|) every time).
namespace {
struct KWayImpulseScratch {
  std::vector<int> head, next, pos, vert, seen, touched, chain;
};
}  // namespace

std::vector<int> kway_compute_impulse(const KWayState& h, const Frontier& F,
                                      CommLog* comm) {
  int q = (int)F.moves.size();
  std::vector<int> D(q + 1, 0);
  if (q == 0) return D;
  if (h.nnets == 0) return D;
  static thread_local KWayImpulseScratch sc;
  if ((int)sc.head.size() < h.nnets) {
    sc.head.assign(h.nnets, -1);
    sc.seen.assign(h.nnets, 0);
  }
  sc.touched.clear();
  sc.next.clear();
  sc.pos.clear();
  sc.vert.clear();
  for (int i = 0; i < q; ++i) {
    int v = F.moves[i].v;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets) continue;
      if (!sc.seen[e]) {
        sc.seen[e] = 1;
        sc.head[e] = -1;
        sc.touched.push_back(e);
      }
      sc.next.push_back(sc.head[e]);
      sc.pos.push_back(i + 1);
      sc.vert.push_back(v);
      sc.head[e] = (int)sc.next.size() - 1;
    }
  }
  std::vector<int> side(h.k);
  for (int e : sc.touched) {
    sc.chain.clear();
    for (int x = sc.head[e]; x >= 0; x = sc.next[x]) sc.chain.push_back(x);
    if (comm && (h.e_ptr[e + 1] - h.e_ptr[e]) >= 64) {
      comm->hub_impulse_events += (int64_t)sc.chain.size();
      comm->hub_impulse_pins += (int64_t)(h.e_ptr[e + 1] - h.e_ptr[e]);
    }
    for (int p = 0; p < h.k; ++p) side[p] = h.sigma[(size_t)e * h.k + p];
    int lam = 0;
    for (int c : side) lam += (c > 0);
    int cost = (lam - 1) * h.e_w[e];
    if (cost < 0) cost = 0;  // lambda=0 net (should not happen)
    for (auto it = sc.chain.rbegin(); it != sc.chain.rend(); ++it) {
      int x = *it;
      int v = sc.vert[x];
      int dst = F.moves[sc.pos[x] - 1].to;
      side[h.part[v]]--;
      side[dst]++;
      lam = 0;
      for (int c : side) lam += (c > 0);
      int now = (lam - 1) * h.e_w[e];
      if (now < 0) now = 0;
      if (now != cost) {
        D[sc.pos[x]] += cost - now;  // cut decrease is positive Delta
        cost = now;
      }
    }
    sc.head[e] = -1;
    sc.seen[e] = 0;
  }
  return D;
}

KWayReconcileResult kway_reconcile(const KWayState& h, const Frontier& F,
                                   double eps, CommLog* comm) {
  KWayReconcileResult r;
  int q = (int)F.moves.size();
  if (q == 0) return r;
  std::vector<int> D = kway_compute_impulse(h, F, comm);
  std::vector<int> P(h.k, 0);
  for (int v = 0; v < h.nverts; ++v)
    if (h.part[v] >= 0 && h.part[v] < h.k) P[h.part[v]] += h.v_w[v];
  int total = 0;
  for (int x : P) total += x;
  double cap = (1.0 + eps) * total / h.k;
  // W[p][j]: weight of part p after prefix j — incremental columns would be
  // O(k*q) memory; q small on CPU, keep simple.
  std::vector<std::vector<int>> W(h.k, std::vector<int>(q + 1, 0));
  for (int p = 0; p < h.k; ++p) W[p][0] = P[p];
  std::vector<int> Delta(q + 1, 0);
  for (int j = 1; j <= q; ++j) {
    Delta[j] = Delta[j - 1] + D[j];
    for (int p = 0; p < h.k; ++p) W[p][j] = W[p][j - 1];
    const Move& m = F.moves[j - 1];
    int from = h.part[m.v];
    W[from][j] -= m.w;
    W[m.to][j] += m.w;
  }
  auto bal = [&](int j) {
    for (int p = 0; p < h.k; ++p)
      if (W[p][j] > cap + 1e-9) return false;
    return true;
  };
  int best = 0, bestd = 0;
  for (int j = 1; j <= q; ++j)
    if (Delta[j] > bestd && bal(j)) {
      bestd = Delta[j];
      best = j;
    }
  int argmax = 0, maxd = 0;
  for (int j = 1; j <= q; ++j)
    if (Delta[j] > maxd) {
      maxd = Delta[j];
      argmax = j;
    }
  std::vector<int> repaired;
  int repd = 0;
  if (argmax > 0 && !bal(argmax)) {
    std::vector<char> drop(q + 1, 0);
    std::vector<int> cp(h.k);
    for (int p = 0; p < h.k; ++p) cp[p] = W[p][argmax];
    auto over = [&] {
      for (int p = 0; p < h.k; ++p)
        if (cp[p] > cap + 1e-9) return p;
      return -1;
    };
    for (int j = argmax; j >= 1; --j) {
      int o = over();
      if (o < 0) break;
      if (F.moves[j - 1].to == o) {
        drop[j] = 1;
        cp[o] -= F.moves[j - 1].w;
        cp[h.part[F.moves[j - 1].v]] += F.moves[j - 1].w;
      }
    }
    if (over() < 0) {
      for (int j = 1; j <= argmax; ++j)
        if (!drop[j]) repaired.push_back(j - 1);
      // Fast exact re-evaluation via impulse on kept sub-frontier.
      Frontier Fk;
      std::vector<int> rs = repaired;
      std::sort(rs.begin(), rs.end());
      Fk.moves.reserve(rs.size());
      for (int idx : rs) Fk.moves.push_back(F.moves[idx]);
      std::vector<int> Dk = kway_compute_impulse(h, Fk, comm);
      repd = 0;
      for (size_t j = 1; j < Dk.size(); ++j) repd += Dk[j];
    }
  }
  if (!repaired.empty() && repd > bestd) {
    r.commit_idx = repaired;
    r.delta = repd;
    // subset, not a prefix: report committed count so j*/|F| stays meaningful
    r.jstar = (int)repaired.size();
    r.repaired = true;
  } else {
    r.commit_idx.resize(best);
    for (int j = 0; j < best; ++j) r.commit_idx[j] = j;
    r.delta = bestd;
    r.jstar = best;
  }
  if (comm)
    comm->log_reconcile((int64_t)(q + 1) * 4 + (int64_t)h.k * 8);
  return r;
}

std::vector<int> kway_brute_prefix_deltas(KWayState h, const Frontier& F) {
  std::vector<int> out;
  out.reserve(F.moves.size() + 1);
  int c0 = kway_cut(h);
  out.push_back(0);
  for (auto& m : F.moves) {
    h.part[m.v] = m.to;
    kway_recompute_sigma(h);
    out.push_back(c0 - kway_cut(h));
  }
  return out;
}

void kway_commit(KWayState& h, const Frontier& F,
                 const KWayReconcileResult& r, CommLog* comm,
                 const Dist* dist) {
  int64_t pin_touch = 0;
  int changed = 0;

  std::vector<int> touched_nets;
  for (int idx : r.commit_idx) {
    int v = F.moves[idx].v;
    int to = F.moves[idx].to;
    if (h.part[v] == to) continue;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      touched_nets.push_back(h.v_nets[t]);
    }
  }
  std::sort(touched_nets.begin(), touched_nets.end());
  touched_nets.erase(std::unique(touched_nets.begin(), touched_nets.end()), touched_nets.end());

  std::vector<std::vector<int>> old_sigma(touched_nets.size(), std::vector<int>(h.k));
  for (size_t i = 0; i < touched_nets.size(); ++i) {
    int e = touched_nets[i];
    for (int p = 0; p < h.k; ++p) {
      old_sigma[i][p] = h.sigma[(size_t)e * h.k + p];
    }
  }

  for (int idx : r.commit_idx) {
    int v = F.moves[idx].v;
    int to = F.moves[idx].to;
    if (h.part[v] == to) continue;
    pin_touch += h.v_ptr[v + 1] - h.v_ptr[v];
    kway_sigma_apply(h, v, to);
    changed++;
  }

  if (comm) {
    int64_t raw_updates = 0;
    int64_t slack_filtered = 0;
    for (size_t i = 0; i < touched_nets.size(); ++i) {
      int e = touched_nets[i];
      int receivers = 1;
      if (dist && e < (int)dist->net_gpu_mask.size()) {
        uint64_t mask = dist->net_gpu_mask[e];
        int pop = 0;
        while (mask) { pop += (mask & 1); mask >>= 1; }
        receivers = std::max(1, pop - 1);
      }
      for (int p = 0; p < h.k; ++p) {
        int sb = old_sigma[i][p];
        int sa = h.sigma[(size_t)e * h.k + p];
        if (sa != sb) {
          raw_updates += std::abs(sa - sb) * receivers;
          if (std::min(2, sa) != std::min(2, sb)) {
            slack_filtered += receivers;
          }
        }
      }
    }
    comm->raw_mirror_updates += raw_updates;
    comm->slack_filtered_updates += slack_filtered;
    comm->log_mirrors((int64_t)changed * 8 + pin_touch * 4);
    comm->log_reconcile((int64_t)h.k * 8);  // part-weight scalars
  }
}

static bool kway_rebalance_once(KWayState& h, double eps, CommLog* comm,
                                int* moved_out, const Dist* dist = nullptr) {
  if (moved_out) *moved_out = 0;
  std::vector<int> P(h.k, 0);
  for (int v = 0; v < h.nverts; ++v)
    if (h.part[v] >= 0 && h.part[v] < h.k) P[h.part[v]] += h.v_w[v];
  int total = 0;
  for (int x : P) total += x;
  double cap = (1.0 + eps) * total / h.k;
  int over = -1;
  for (int p = 0; p < h.k; ++p)
    if (P[p] > cap + 1e-9) {
      over = p;
      break;
    }
  if (over < 0) return false;
  // underloaded target: least-weight part
  int under = 0;
  for (int p = 1; p < h.k; ++p)
    if (P[p] < P[under]) under = p;
  Frontier F;
  for (int v = 0; v < h.nverts; ++v) {
    if (h.part[v] != over) continue;
    if (!kway_is_boundary(h, v)) continue;
    int g = kway_gain(h, v, under);
    F.moves.push_back({v, under, g, h.v_w[v]});
  }
  if (F.moves.empty()) {
    for (int v = 0; v < h.nverts; ++v) {
      if (h.part[v] != over) continue;
      int g = kway_gain(h, v, under);
      F.moves.push_back({v, under, g, h.v_w[v]});
    }
  }
  if (F.moves.empty()) return false;
  std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
    double ga = (double)a.gain / (double)std::max(1, a.w);
    double gb = (double)b.gain / (double)std::max(1, b.w);
    if (ga != gb) return ga > gb;
    return a.v < b.v;
  });
  KWayReconcileResult r = kway_reconcile(h, F, eps, comm);
  if (!r.commit_idx.empty() && r.delta > 0) {
    kway_commit(h, F, r, comm, dist);
    if (moved_out) *moved_out = (int)r.commit_idx.size();
    return true;
  }
  // Every candidate in this frontier moves onto the same light part, so a
  // vertex that does not fit can never be rescued by a longer prefix. Skip
  // it and keep looking. The old prefix stopped at the first one and left
  // the partition over the cap.
  std::vector<int> cur = P;
  std::vector<int> take;
  for (size_t j = 0; j < F.moves.size(); ++j) {
    const Move& m = F.moves[j];
    int from = (m.v >= 0 && m.v < h.nverts) ? h.part[m.v] : -1;
    int to = m.to;
    if (from < 0 || from >= h.k || to < 0 || to >= h.k || from == to) continue;
    if (cur[from] <= cap + 1e-9) continue;
    long long dest = (long long)cur[to] + m.w;
    long long src = (long long)cur[from] - m.w;
    if (dest > cap + 1e-9 || src < 0) continue;
    cur[to] = (int)dest;
    cur[from] = (int)src;
    take.push_back((int)j);
    bool all = true;
    for (int p = 0; p < h.k; ++p)
      if (cur[p] > cap + 1e-9) all = false;
    if (all) break;
  }
  if (take.empty()) return false;
  Frontier kept;
  kept.moves.reserve(take.size());
  for (int idx : take) kept.moves.push_back(F.moves[idx]);
  std::vector<int> Dk = kway_compute_impulse(h, kept, comm);
  int delta = 0;
  for (size_t j = 1; j < Dk.size(); ++j) delta += Dk[j];
  KWayReconcileResult rr;
  rr.commit_idx = std::move(take);
  rr.delta = delta;
  rr.jstar = (int)rr.commit_idx.size();
  rr.repaired = true;
  kway_commit(h, F, rr, comm, dist);
  if (moved_out) *moved_out = rr.jstar;
  return true;
}

KWayStats kway_refine(KWayState& h, double eps, double phi, int maxrounds,
                      int nemu_gpus, CommLog* comm, double gain_floor,
                      const Dist* dist) {
  KWayStats st;
  // One pass used to stop after four vertices. A part that was heavy by
  // more than that stayed over the cap, and the run was reported unbalanced.
  for (int i = 0; i < h.nverts; ++i) {
    std::vector<int> P(h.k, 0);
    for (int v = 0; v < h.nverts; ++v)
      if (h.part[v] >= 0 && h.part[v] < h.k) P[h.part[v]] += h.v_w[v];
    int total = 0;
    for (int x : P) total += x;
    double cap = (1.0 + eps) * total / h.k;
    bool bal = true;
    for (int p = 0; p < h.k; ++p)
      if (P[p] > cap + 1e-9) bal = false;
    if (bal) break;
    int nmoved = 0;
    if (!kway_rebalance_once(h, eps, comm, &nmoved, dist)) break;
    st.rounds++;
    st.moved += nmoved;
  }
  for (int rd = 0; rd < maxrounds; ++rd) {
    Frontier F = kway_propose_frontier(h, phi, nemu_gpus, comm, gain_floor);
    if (comm) comm->note_column_reduce(h.nverts);
    st.sizes.push_back((int)F.moves.size());
    if (F.moves.empty()) {
      st.depths.push_back(0);
      break;
    }
    KWayReconcileResult r = kway_reconcile(h, F, eps, comm);
    if (r.delta <= 0) {
      std::vector<int> P(h.k, 0);
      for (int v = 0; v < h.nverts; ++v)
        if (h.part[v] >= 0 && h.part[v] < h.k) P[h.part[v]] += h.v_w[v];
      int total = 0;
      for (int x : P) total += x;
      double cap = (1.0 + eps) * total / h.k;
      bool bal = true;
      for (int p = 0; p < h.k; ++p)
        if (P[p] > cap + 1e-9) bal = false;
      int nmoved = 0;
      if (!bal && kway_rebalance_once(h, eps, comm, &nmoved, dist)) {
        st.rounds++;
        st.moved += nmoved;
        st.depths.push_back(0);
        continue;
      }
      st.depths.push_back(0);
      break;
    }
    kway_commit(h, F, r, comm, dist);
    st.rounds++;
    st.moved += (int)r.commit_idx.size();
    st.depths.push_back(r.jstar);
  }
  return st;
}

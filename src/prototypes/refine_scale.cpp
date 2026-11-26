#include "prototypes/refine_scale.hpp"

#include "io/generators.hpp"
#include "serial/init_partition.hpp"
#include "serial/multilevel.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int sat2(int x) { return x > 2 ? 2 : (x < 0 ? 0 : x); }

int state_floor(uint8_t floor, int mobile) {
  if (floor >= 2) return 2;
  return sat2((int)floor + mobile);
}

int state_bool(uint8_t floor, int mobile) {
  int bit = floor > 0 ? 1 : 0;
  return sat2(bit + mobile);
}

int gain_with(const KWayState& h, int v, int to,
              int (*st)(uint8_t, int), const uint8_t* floor, const int* mobile) {
  int from = h.part[v];
  if (from == to || to < 0 || to >= h.k || from < 0 || from >= h.k) return 0;
  int k = h.k;
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (e < 0 || e >= h.nnets) continue;
    int nb = 0, s_from = 0, s_to = 0;
    size_t base = (size_t)e * (size_t)k;
    for (int p = 0; p < k; ++p) {
      int s = st(floor[base + p], mobile[base + p]);
      if (s > 0) nb++;
      if (p == from) s_from = s;
      if (p == to) s_to = s;
    }
    int na = nb;
    if (s_from == 1) na--;
    if (s_to == 0) na++;
    int w = h.e_w[e];
    g += (nb - 1) * w - (na - 1) * w;
  }
  return g;
}

int gain_from_sig(const KWayState& h, int v, int to, const int* sig) {
  int from = h.part[v];
  if (from == to || to < 0 || to >= h.k || from < 0 || from >= h.k) return 0;
  int k = h.k;
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (e < 0 || e >= h.nnets) continue;
    size_t base = (size_t)e * (size_t)k;
    int nb = 0, s_from = 0, s_to = 0;
    for (int p = 0; p < k; ++p) {
      int s = sig[base + p];
      if (s > 0) nb++;
      if (p == from) s_from = s;
      if (p == to) s_to = s;
    }
    int na = nb;
    if (s_from == 1) na--;
    if (s_to == 0) na++;
    g += (nb - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
  }
  return g;
}

void apply_move(KWayState& h, int v, int to) {
  int from = h.part[v];
  if (from == to || from < 0 || to < 0) return;
  int k = h.k;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (e < 0 || e >= h.nnets) continue;
    h.sigma[(size_t)e * k + from]--;
    h.sigma[(size_t)e * k + to]++;
  }
  h.part[v] = to;
}

void bump_mobile(std::vector<int>& mobile, const KWayState& h, int v, int from,
                 int to) {
  int k = h.k;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (e < 0 || e >= h.nnets) continue;
    mobile[(size_t)e * k + from]--;
    mobile[(size_t)e * k + to]++;
  }
}

std::vector<int> part_weights(const KWayState& h) {
  std::vector<int> w(h.k, 0);
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p >= 0 && p < h.k) w[p] += h.v_w[v];
  }
  return w;
}

int total_weight(const std::vector<int>& w) {
  int s = 0;
  for (int x : w) s += x;
  return s;
}

bool under_cap(const std::vector<int>& w, int to, int add, int total, double eps) {
  if (to < 0 || to >= (int)w.size()) return false;
  double cap = (1.0 + eps) * (double)total / (double)w.size();
  return (double)(w[to] + add) <= cap + 1e-6;
}

bool balanced(const std::vector<int>& w, double eps) {
  int total = total_weight(w);
  double cap = (1.0 + eps) * (double)total / (double)w.size();
  for (int x : w)
    if ((double)x > cap + 1e-6) return false;
  return true;
}

std::vector<int> compute_dist(const KWayState& h, int delta) {
  std::vector<int> dist(h.nverts, -1);
  std::vector<char> cut(h.nnets, 0);
  for (int e = 0; e < h.nnets; ++e) {
    int lam = 0;
    for (int p = 0; p < h.k; ++p)
      if (h.sigma[(size_t)e * h.k + p] > 0 && ++lam > 1) {
        cut[e] = 1;
        break;
      }
  }
  std::vector<int> q;
  q.reserve((size_t)h.nverts / 8 + 1);
  for (int v = 0; v < h.nverts; ++v) {
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e >= 0 && e < h.nnets && cut[e]) {
        dist[v] = 0;
        q.push_back(v);
        break;
      }
    }
  }
  if (delta <= 0) return dist;
  std::vector<char> seen(h.nnets, 0);
  for (size_t qi = 0; qi < q.size(); ++qi) {
    int v = q[qi];
    if (dist[v] >= delta) continue;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets || seen[e]) continue;
      seen[e] = 1;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u < 0 || u >= h.nverts || dist[u] >= 0) continue;
        dist[u] = dist[v] + 1;
        q.push_back(u);
      }
    }
  }
  return dist;
}

ScaleView make_view(const KWayState& h, int delta, const std::vector<int>* dist_in,
                    int only_a, int only_b) {
  ScaleView view;
  view.k = h.k;
  view.delta = delta;
  view.total_pins = (int64_t)h.e_pins.size();
  view.full_bytes = view.total_pins * 4;
  if (h.nverts == 0 || h.k <= 0) return view;
  size_t cells = (size_t)h.nnets * (size_t)h.k;
  if (cells > 500000000ull) return view;

  view.dist = dist_in ? *dist_in : compute_dist(h, delta);
  view.active.reserve(h.nverts / 10 + 1);
  for (int v = 0; v < h.nverts; ++v) {
    int d = v < (int)view.dist.size() ? view.dist[v] : -1;
    if (d < 0 || d > delta) continue;
    int p = h.part[v];
    if (only_a >= 0 && p != only_a && p != only_b) continue;
    view.active.push_back(v);
  }
  view.n_active = (int)view.active.size();
  std::vector<char> is_act(h.nverts, 0);
  for (int v : view.active) is_act[v] = 1;

  view.floor.assign(cells, 0);
  view.mobile.assign(cells, 0);
  std::vector<int> raw(cells, 0);
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p < 0 || p >= h.k) continue;
    bool act = is_act[v] != 0;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets) continue;
      if (act) {
        view.mobile[(size_t)e * h.k + p]++;
        view.mobile_pins++;
      } else {
        raw[(size_t)e * h.k + p]++;
        view.fixed_pins++;
      }
    }
  }
  for (size_t i = 0; i < cells; ++i) view.floor[i] = (uint8_t)(raw[i] >= 2 ? 2 : raw[i]);

  view.v_ptr.resize(view.n_active + 1);
  int acc = 0;
  for (int i = 0; i < view.n_active; ++i) {
    view.v_ptr[i] = acc;
    int v = view.active[i];
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      view.v_nets.push_back(h.v_nets[t]);
      acc++;
    }
  }
  view.v_ptr[view.n_active] = acc;

  int64_t touched = 0;
  for (int e = 0; e < h.nnets; ++e) {
    bool hit = false;
    for (int p = 0; p < h.k; ++p) {
      size_t i = (size_t)e * h.k + p;
      if (view.floor[i] || view.mobile[i]) {
        hit = true;
        break;
      }
    }
    if (hit) touched++;
  }
  view.ship_bytes = view.mobile_pins * 4 + touched * h.k;
  return view;
}

struct Move {
  int v, to, g;
};

struct Commit {
  int moved = 0;
  int rounds = 0;
  int predicted = 0;
  int frontier = 0;  // max positive-gain prefix offered in any round
  int cut_ok = 1;
  std::vector<std::pair<int, int>> moves;
};

// Counters for cut nets (k bytes each) plus one 16-byte record per frontier slot.
int64_t critical_ship_bytes(int64_t n_cut_nets, int k, int frontier) {
  return n_cut_nets * (int64_t)k + (int64_t)frontier * 16;
}

bool is_critical_pin(const KWayState& h, int v) {
  if (v < 0 || v >= h.nverts) return false;
  int from = h.part[v];
  if (from < 0 || from >= h.k) return false;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (e < 0 || e >= h.nnets) continue;
    if (h.sigma[(size_t)e * h.k + from] == 1) return true;
  }
  return false;
}

int64_t count_cut_nets(const KWayState& h) {
  int64_t n = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int lam = 0;
    for (int p = 0; p < h.k; ++p)
      if (h.sigma[(size_t)e * h.k + p] > 0 && ++lam > 1) {
        n++;
        break;
      }
  }
  return n;
}

ScaleView make_critical_view(const KWayState& h, int only_a, int only_b) {
  ScaleView view;
  view.k = h.k;
  view.delta = 0;
  view.total_pins = (int64_t)h.e_pins.size();
  view.full_bytes = view.total_pins * 4;
  if (h.nverts == 0 || h.k <= 0) return view;
  size_t cells = (size_t)h.nnets * (size_t)h.k;
  if (cells > 500000000ull) return view;

  view.active.reserve(h.nverts / 20 + 1);
  for (int v = 0; v < h.nverts; ++v) {
    if (!is_critical_pin(h, v)) continue;
    int p = h.part[v];
    if (only_a >= 0 && p != only_a && p != only_b) continue;
    view.active.push_back(v);
  }
  view.n_active = (int)view.active.size();
  std::vector<char> is_act(h.nverts, 0);
  for (int v : view.active) is_act[v] = 1;

  view.floor.assign(cells, 0);
  view.mobile.assign(cells, 0);
  std::vector<int> raw(cells, 0);
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p < 0 || p >= h.k) continue;
    bool act = is_act[v] != 0;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets) continue;
      if (act) {
        view.mobile[(size_t)e * h.k + p]++;
        view.mobile_pins++;
      } else {
        raw[(size_t)e * h.k + p]++;
        view.fixed_pins++;
      }
    }
  }
  for (size_t i = 0; i < cells; ++i) view.floor[i] = (uint8_t)(raw[i] >= 2 ? 2 : raw[i]);

  view.v_ptr.resize(view.n_active + 1);
  int acc = 0;
  for (int i = 0; i < view.n_active; ++i) {
    view.v_ptr[i] = acc;
    int v = view.active[i];
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      view.v_nets.push_back(h.v_nets[t]);
      acc++;
    }
  }
  view.v_ptr[view.n_active] = acc;

  // Counters only; frontier bytes are added after the gain scan.
  view.ship_bytes = critical_ship_bytes(count_cut_nets(h), h.k, 0);
  return view;
}

int gain_of(const KWayState& h, bool use_floor, const uint8_t* floor,
            const int* mobile, int v, int to) {
  if (use_floor) return gain_with(h, v, to, state_floor, floor, mobile);
  return kway_gain(h, v, to);
}

Commit refine_candidates(KWayState& h, const std::vector<int>& cand, bool use_floor,
                         const uint8_t* floor, const std::vector<int>* mobile_src,
                         int only_a, int only_b, int rounds, int prefix, double eps,
                         bool record, bool refresh_critical = false,
                         const char* locked = nullptr) {
  Commit out;
  std::vector<int> mobile;
  if (use_floor && mobile_src) mobile = *mobile_src;
  std::vector<int> w = part_weights(h);
  int total = total_weight(w);
  int cut0 = kway_cut(h);
  for (int rd = 0; rd < rounds; ++rd) {
    std::vector<int> round_cand;
    const std::vector<int>* use_cand = &cand;
    if (refresh_critical) {
      // After commits, new unique pins appear; rebuild so later rounds match
      // full-boundary refinement (only critical verts can have positive gain).
      round_cand.reserve((size_t)h.nverts / 20 + 1);
      for (int v = 0; v < h.nverts; ++v) {
        if (locked && locked[v]) continue;
        int from = h.part[v];
        if (from < 0 || from >= h.k) continue;
        if (only_b >= 0 && from != only_a && from != only_b) continue;
        if (!is_critical_pin(h, v)) continue;
        round_cand.push_back(v);
      }
      use_cand = &round_cand;
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::vector<std::vector<Move>> local(threads);
#pragma omp parallel
    {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      auto& bag = local[tid];
#pragma omp for schedule(static)
      for (int i = 0; i < (int)use_cand->size(); ++i) {
        int v = (*use_cand)[i];
        int from = h.part[v];
        if (from < 0 || from >= h.k) continue;
        int bt = -1, bg = 0;
        bool any = false;
        if (only_b >= 0) {
          if (from != only_a && from != only_b) continue;
          int to = from == only_a ? only_b : only_a;
          int g = gain_of(h, use_floor, floor, mobile.data(), v, to);
          bt = to;
          bg = g;
          any = true;
        } else {
          for (int to = 0; to < h.k; ++to) {
            if (to == from) continue;
            int g = gain_of(h, use_floor, floor, mobile.data(), v, to);
            if (!any || g > bg || (g == bg && to < bt)) {
              any = true;
              bg = g;
              bt = to;
            }
          }
        }
        if (any && bg > 0) bag.push_back({v, bt, bg});
      }
    }
    std::vector<Move> props;
    size_t nprop = 0;
    for (auto& b : local) nprop += b.size();
    props.reserve(nprop);
    for (auto& b : local) props.insert(props.end(), b.begin(), b.end());
    std::sort(props.begin(), props.end(), [](const Move& a, const Move& b) {
      if (a.g != b.g) return a.g > b.g;
      return a.v < b.v;
    });
    int tried = 0, committed = 0;
    int limit = std::min(prefix, (int)props.size());
    if (limit > out.frontier) out.frontier = limit;
    for (int i = 0; i < limit; ++i) {
      int v = props[i].v;
      int to = props[i].to;
      int from = h.part[v];
      if (from == to) continue;
      int g = gain_of(h, use_floor, floor, mobile.data(), v, to);
      tried++;
      if (g <= 0) continue;
      if (!under_cap(w, to, h.v_w[v], total, eps)) continue;
      if (use_floor) bump_mobile(mobile, h, v, from, to);
      apply_move(h, v, to);
      w[from] -= h.v_w[v];
      w[to] += h.v_w[v];
      out.predicted += g;
      out.moved++;
      committed++;
      if (record) out.moves.push_back({v, to});
    }
    out.rounds++;
    if (committed == 0) break;
    (void)tried;
  }
  int cut1 = kway_cut(h);
  if (cut0 - cut1 != out.predicted) out.cut_ok = 0;
  return out;
}

int mismatch_sample(const KWayState& h, const ScaleView& view, bool boolean_model,
                    int sample) {
  int bad = 0, seen = 0;
  int step = 1;
  if (sample > 0 && view.n_active > sample) step = view.n_active / sample;
  if (step < 1) step = 1;
  for (int i = 0; i < view.n_active; i += step) {
    int v = view.active[i];
    for (int to = 0; to < h.k; ++to) {
      if (to == h.part[v]) continue;
      int g = boolean_model
                  ? boolean_floor_gain(h, view.floor.data(), view.mobile.data(), v, to)
                  : floor_gain(h, view.floor.data(), view.mobile.data(), v, to);
      if (g != kway_gain(h, v, to)) bad++;
      seen++;
    }
  }
  (void)seen;
  return bad;
}

void restore(KWayState& h, const std::vector<int>& base) {
  h.part = base;
  kway_recompute_sigma(h);
}

ScaleResult blank(const std::string& name, int cut) {
  ScaleResult r;
  r.name = name;
  r.cut_before = cut;
  r.cut_after = cut;
  return r;
}

void adopt_view(ScaleResult& r, const ScaleView& v) {
  r.n_active = v.n_active;
  r.mobile_pins = v.mobile_pins;
  r.total_pins = v.total_pins;
  r.ship_bytes = v.ship_bytes;
  r.full_bytes = v.full_bytes;
}

struct Audit {
  int overlap_bad = 0, overlap_n = 0;
  int disjoint_bad = 0, disjoint_n = 0;
  int cross_bad = 0, cross_n = 0;
  int sat_bad = 0, sat_n = 0;
  int bool_bad = 0;
};

Audit audit_moves(KWayState& h, const ScaleView& view, const std::vector<int>& base) {
  Audit a;
  a.bool_bad = mismatch_sample(h, view, true, view.n_active > 5000 ? 400 : -1);
  std::vector<int> stamp(h.nnets, 0);
  int gen = 1;
  auto shares = [&](int u, int v) {
    if (++gen == INT_MAX) {
      std::fill(stamp.begin(), stamp.end(), 0);
      gen = 1;
    }
    for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
      int e = h.v_nets[t];
      if (e >= 0 && e < h.nnets) stamp[e] = gen;
    }
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e >= 0 && e < h.nnets && stamp[e] == gen) return true;
    }
    return false;
  };
  auto trial = [&](int u, int tu, int v, int tv, int& bad, int& n) {
    if (u == v || tu < 0 || tv < 0) return;
    int g2 = kway_gain(h, v, tv);
    int old = h.part[u];
    apply_move(h, u, tu);
    int g2_after = kway_gain(h, v, tv);
    apply_move(h, u, old);
    n++;
    if (g2 != g2_after) bad++;
  };

  for (int e = 0; e < h.nnets && a.overlap_n < 30; ++e) {
    for (int p = 0; p < h.k && a.overlap_n < 30; ++p) {
      if (h.sigma[(size_t)e * h.k + p] != 2) continue;
      int u = -1, v = -1;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int x = h.e_pins[s];
        if (x < 0 || h.part[x] != p) continue;
        if (u < 0) u = x;
        else if (x != u) {
          v = x;
          break;
        }
      }
      if (u < 0 || v < 0) continue;
      int dest = -1;
      for (int q = 0; q < h.k; ++q)
        if (q != p && h.sigma[(size_t)e * h.k + q] > 0) {
          dest = q;
          break;
        }
      if (dest < 0) dest = (p + 1) % h.k;
      trial(u, dest, v, dest, a.overlap_bad, a.overlap_n);
    }
  }

  if (h.k >= 3) {
    for (int e = 0; e < h.nnets && a.cross_n < 20; ++e) {
      int singles[4];
      int ns = 0, empty = -1;
      for (int p = 0; p < h.k; ++p) {
        int c = h.sigma[(size_t)e * h.k + p];
        if (c == 1 && ns < 4) singles[ns++] = p;
        else if (c == 0 && empty < 0) empty = p;
      }
      if (ns < 2 || empty < 0) continue;
      int u = -1, v = -1;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int x = h.e_pins[s];
        if (x < 0) continue;
        if (h.part[x] == singles[0] && u < 0) u = x;
        else if (h.part[x] == singles[1] && v < 0) v = x;
      }
      if (u < 0 || v < 0) continue;
      trial(u, empty, v, empty, a.cross_bad, a.cross_n);
    }
  }

  std::vector<int> bucket(h.k, -1);
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p >= 0 && p < h.k && bucket[p] < 0) bucket[p] = v;
  }
  if (h.k >= 4 && bucket[0] >= 0 && bucket[1] >= 0 && bucket[2] >= 0 && bucket[3] >= 0) {
    int scans = 0;
    int step = std::max(1, h.nverts / 4000);
    for (int u = 0; u < h.nverts && a.disjoint_n + a.cross_n < 40 && scans < 80; ++u) {
      if (h.part[u] != 0) continue;
      scans++;
      int vsteps = 0;
      for (int v = 0; v < h.nverts && vsteps < 40 && a.disjoint_n + a.cross_n < 40; v += step) {
        if (h.part[v] != 2) continue;
        vsteps++;
        bool sh = shares(u, v);
        if (sh && a.cross_n >= 20) continue;
        if (!sh && a.disjoint_n >= 20) continue;
        if (sh) trial(u, 1, v, 3, a.cross_bad, a.cross_n);
        else trial(u, 1, v, 3, a.disjoint_bad, a.disjoint_n);
      }
    }
  }

  std::vector<int> sat;
  int sat_guard = 0;
  for (int e = 0; e < h.nnets && a.sat_n < 12 && sat_guard < 8000; ++e, ++sat_guard) {
    int heavy = -1, cnt = 0;
    for (int p = 0; p < h.k; ++p) {
      int c = h.sigma[(size_t)e * h.k + p];
      if (c >= 3 && c > cnt) {
        cnt = c;
        heavy = p;
      }
    }
    if (heavy < 0) continue;
    int v0 = -1, v1 = -1;
    for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
      int v = h.e_pins[s];
      if (h.part[v] != heavy) continue;
      if (v0 < 0) v0 = v;
      else if (v != v0) {
        v1 = v;
        break;
      }
    }
    if (v0 < 0 || v1 < 0) continue;
    int dest = heavy == 0 ? 1 : 0;
    if (sat.empty()) sat.resize(h.sigma.size());
    for (size_t i = 0; i < h.sigma.size(); ++i) sat[i] = std::min(2, h.sigma[i]);
    int gs1 = gain_from_sig(h, v0, dest, sat.data());
    int gt1 = kway_gain(h, v0, dest);
    int k = h.k;
    int from = h.part[v0];
    for (int t = h.v_ptr[v0]; t < h.v_ptr[v0 + 1]; ++t) {
      int ee = h.v_nets[t];
      if (ee < 0 || ee >= h.nnets) continue;
      size_t b = (size_t)ee * k;
      if (sat[b + from] > 0) sat[b + from]--;
      if (sat[b + dest] < 2) sat[b + dest]++;
    }
    int old = h.part[v0];
    apply_move(h, v0, dest);
    int gt2 = kway_gain(h, v1, dest);
    int gs2 = gain_from_sig(h, v1, dest, sat.data());
    apply_move(h, v0, old);
    a.sat_n++;
    if (gs1 != gt1 || gs2 != gt2) a.sat_bad++;
  }
  restore(h, base);
  return a;
}

struct QResult {
  Commit merged;
  int pairs = 0;
  int inner = 0;
  int outer = 0;
  int64_t ship = 0;
  int64_t full = 0;
  int64_t mobile = 0;
  int eligible = 0;
  int band = 0;
};

QResult quotient_locked(KWayState& h, int delta, int rounds, int prefix, double eps) {
  QResult qr;
  qr.full = (int64_t)h.e_pins.size() * 4;
  int predicted = 0;
  for (int rot = 0; rot < rounds; ++rot) {
    std::vector<int> dist = compute_dist(h, delta);
    std::vector<int> wt(h.k * h.k, 0);
    for (int e = 0; e < h.nnets; ++e) {
      int present[16];
      int np = 0;
      for (int p = 0; p < h.k && np < 16; ++p)
        if (h.sigma[(size_t)e * h.k + p] > 0) present[np++] = p;
      for (int i = 0; i < np; ++i)
        for (int j = i + 1; j < np; ++j) wt[present[i] * h.k + present[j]]++;
    }
    struct Edge {
      int a, b, w;
    };
    std::vector<Edge> edges;
    for (int a = 0; a < h.k; ++a)
      for (int b = a + 1; b < h.k; ++b)
        if (wt[a * h.k + b] > 0) edges.push_back({a, b, wt[a * h.k + b]});
    std::sort(edges.begin(), edges.end(),
              [](const Edge& x, const Edge& y) { return x.w > y.w; });
    std::vector<int> owner(h.k, -1);
    std::vector<std::pair<int, int>> matching;
    for (const Edge& e : edges) {
      if (owner[e.a] >= 0 || owner[e.b] >= 0) continue;
      owner[e.a] = (int)matching.size();
      owner[e.b] = (int)matching.size();
      matching.push_back({e.a, e.b});
    }
    if (matching.empty()) break;
    qr.outer++;
    qr.pairs = std::max(qr.pairs, (int)matching.size());

    std::vector<int> pair_of(h.nverts, -1);
    int band = 0;
    for (int v = 0; v < h.nverts; ++v) {
      int d = dist[v];
      if (d < 0 || d > delta) continue;
      int p = h.part[v];
      if (p < 0 || p >= h.k || owner[p] < 0) continue;
      pair_of[v] = owner[p];
      band++;
    }
    // Lock a net only when it has critical pins in two matched pairs.
    // Hubs with all counts >= 2 stay as floors and do not freeze the pair.
    std::vector<char> locked(h.nverts, 0);
    for (int e = 0; e < h.nnets; ++e) {
      int seen[16];
      int ns = 0;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int v = h.e_pins[s];
        if (v < 0 || v >= h.nverts || pair_of[v] < 0) continue;
        if (!is_critical_pin(h, v)) continue;
        int id = pair_of[v];
        bool have = false;
        for (int i = 0; i < ns; ++i)
          if (seen[i] == id) have = true;
        if (!have && ns < 16) seen[ns++] = id;
      }
      if (ns >= 2) {
        for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
          int v = h.e_pins[s];
          if (v >= 0 && v < h.nverts && pair_of[v] >= 0 && is_critical_pin(h, v))
            locked[v] = 1;
        }
      }
    }
    int eligible = 0;
    for (int v = 0; v < h.nverts; ++v)
      if (pair_of[v] >= 0 && !locked[v] && is_critical_pin(h, v)) eligible++;
    qr.eligible = eligible;
    qr.band = band;

    std::vector<int> round_part = h.part;
    std::vector<std::vector<std::pair<int, int>>> recorded(matching.size());
    int round_pred = 0;
    int64_t round_ship = 0, round_mobile = 0;
    size_t round_moves = 0;
    int64_t cut_nets0 = count_cut_nets(h);
    for (size_t pi = 0; pi < matching.size(); ++pi) {
      restore(h, round_part);
      int a = matching[pi].first, b = matching[pi].second;
      std::vector<int> empty_cand;
      Commit c =
          refine_candidates(h, empty_cand, false, nullptr, nullptr, a, b,
                            std::min(rounds, 2), prefix, eps, true, true, locked.data());
      int64_t ship = critical_ship_bytes(cut_nets0, h.k, c.frontier);
      round_ship = std::max(round_ship, ship);
      round_mobile += (int64_t)c.frontier;
      round_moves += c.moves.size();
      recorded[pi] = std::move(c.moves);
      round_pred += c.predicted;
      qr.inner += c.rounds;
    }
    restore(h, round_part);
    int before_round = kway_cut(h);
    for (const auto& seq : recorded)
      for (auto mv : seq) apply_move(h, mv.first, mv.second);
    int after_round = kway_cut(h);
    if (before_round - after_round != round_pred) qr.merged.cut_ok = 0;
    predicted += round_pred;
    qr.merged.moved += (int)round_moves;
    qr.ship = std::max(qr.ship, round_ship);
    qr.mobile += round_mobile;
    (void)after_round;
    if (round_moves == 0) break;
  }
  qr.merged.predicted = predicted;
  qr.merged.rounds = qr.outer;
  return qr;
}

void cpu_best(const KWayState& h, const ScaleView& view, std::vector<int>& best_to,
              std::vector<int>& best_gain) {
  int n = view.n_active;
  best_to.assign(n, -1);
  best_gain.assign(n, 0);
  const uint8_t* floor = view.floor.data();
  const int* mobile = view.mobile.data();
  int k = h.k;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    int v = view.active[i];
    int from = h.part[v];
    int bt = -1, bg = 0;
    bool any = false;
    for (int to = 0; to < k; ++to) {
      if (to == from) continue;
      int g = 0;
      for (int t = view.v_ptr[i]; t < view.v_ptr[i + 1]; ++t) {
        int e = view.v_nets[t];
        if (e < 0 || e >= h.nnets) continue;
        int nb = 0, s_from = 0, s_to = 0;
        size_t base = (size_t)e * k;
        for (int p = 0; p < k; ++p) {
          int s = state_floor(floor[base + p], mobile[base + p]);
          if (s > 0) nb++;
          if (p == from) s_from = s;
          if (p == to) s_to = s;
        }
        int na = nb;
        if (s_from == 1) na--;
        if (s_to == 0) na++;
        g += (nb - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
      }
      if (!any || g > bg || (g == bg && to < bt)) {
        any = true;
        bg = g;
        bt = to;
      }
    }
    best_to[i] = bt;
    best_gain[i] = bg;
  }
}

}  // namespace

int floor_gain(const KWayState& h, const uint8_t* floor, const int* mobile, int v,
               int to) {
  return gain_with(h, v, to, state_floor, floor, mobile);
}

int boolean_floor_gain(const KWayState& h, const uint8_t* floor, const int* mobile,
                       int v, int to) {
  return gain_with(h, v, to, state_bool, floor, mobile);
}

std::vector<int> grow_partition(const Hypergraph& h, int k, uint32_t seed) {
  std::vector<int> part(h.nverts, -1);
  if (h.nverts == 0 || k <= 0) return part;
  if (k > h.nverts) k = h.nverts;
  std::vector<int> load(k, 0);
  int cap = (h.nverts + k - 1) / k;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  std::vector<int> q;
  std::vector<char> used(h.nverts, 0);
  for (int p = 0; p < k; ++p) {
    int v = (int)(rnd() % (uint32_t)h.nverts);
    for (int t = 0; t < 16 && used[v]; ++t) v = (int)(rnd() % (uint32_t)h.nverts);
    used[v] = 1;
    part[v] = p;
    load[p] = 1;
    q.push_back(v);
  }
  std::vector<char> net_used(h.nnets, 0);
  for (size_t qi = 0; qi < q.size(); ++qi) {
    int v = q[qi];
    int p = part[v];
    if (p < 0) continue;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets || net_used[e]) continue;
      net_used[e] = 1;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u < 0 || u >= h.nverts || part[u] >= 0) continue;
        if (load[p] >= cap) continue;
        part[u] = p;
        load[p]++;
        q.push_back(u);
      }
    }
  }
  for (int v = 0; v < h.nverts; ++v)
    if (part[v] < 0) {
      int p = 0;
      for (int i = 1; i < k; ++i)
        if (load[i] < load[p]) p = i;
      part[v] = p;
      load[p]++;
    }
  return part;
}

ScaleView build_scale_view(const KWayState& h, int delta) {
  return make_view(h, delta, nullptr, -1, -1);
}

ScaleView build_pair_view(const KWayState& h, const std::vector<int>& dist, int part_a,
                          int part_b, int delta) {
  return make_view(h, delta, &dist, part_a, part_b);
}

ScaleView build_critical_view(const KWayState& h, int only_a, int only_b) {
  return make_critical_view(h, only_a, only_b);
}

int print_gain_scale(const KWayState& h) {
  ScaleView view = make_critical_view(h, -1, -1);
  std::vector<int> part_local(view.n_active);
  for (int i = 0; i < view.n_active; ++i) part_local[i] = h.part[view.active[i]];
  std::vector<int> cpu_to, cpu_gain;
  cpu_best(h, view, cpu_to, cpu_gain);
  auto tc = std::chrono::steady_clock::now();
  cpu_best(h, view, cpu_to, cpu_gain);
  double cpu_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  if (view.n_active <= 0) {
    std::printf("gain-scale threads=%d gpus=0 n_active=0 cpu_ms=%.1f gpu_ms=0 mismatches=0 empty\n",
                threads, cpu_ms);
    return 0;
  }
  gpu_match_gains(view.n_active, h.k, h.nnets, view.v_ptr.data(), view.v_nets.data(),
                  part_local.data(), view.floor.data(), view.mobile.data(), h.e_w.data(),
                  cpu_to.data(), cpu_gain.data());
  GpuGainReport g =
      gpu_match_gains(view.n_active, h.k, h.nnets, view.v_ptr.data(), view.v_nets.data(),
                      part_local.data(), view.floor.data(), view.mobile.data(), h.e_w.data(),
                      cpu_to.data(), cpu_gain.data());
  std::printf(
      "gain-scale threads=%d gpus=%d n_active=%d cpu_ms=%.1f gpu_ms=%.1f mismatches=%d %s\n",
      threads, g.available, view.n_active, cpu_ms, g.gpu_ms, g.mismatches, g.note.c_str());
  std::fflush(stdout);
  return g.mismatches;
}

std::vector<ScaleResult> evaluate_scale(KWayState& h, const EvalConfig& cfg,
                                        GpuGainReport* gpu_out) {
  std::vector<ScaleResult> rows;
  if (h.k < 2 || h.k > 16) {
    ScaleResult r = blank("rejected", 0);
    r.note = "k must be in [2,16]";
    r.cut_ok = 0;
    rows.push_back(r);
    return rows;
  }
  std::vector<int> base = h.part;
  kway_recompute_sigma(h);
  int cut0 = kway_cut(h);
  bool sweep = h.nverts < 2000000;
  std::vector<int> deltas = sweep ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 2};

  auto run_band = [&](int delta, bool use_floor, const std::string& name) {
    fprintf(stderr, "[scale] %s n=%d\n", name.c_str(), h.nverts);
    restore(h, base);
    auto t0 = std::chrono::steady_clock::now();
    ScaleView view = make_view(h, delta, nullptr, -1, -1);
    ScaleResult r = blank(name, cut0);
    adopt_view(r, view);
    r.gain_mismatches = mismatch_sample(h, view, false, view.n_active > 8000 ? 800 : -1);
    Commit c = refine_candidates(h, view.active, use_floor, view.floor.data(), &view.mobile,
                                 -1, -1, cfg.rounds, cfg.prefix, cfg.eps, false);
    r.cut_after = kway_cut(h);
    r.moved = c.moved;
    r.rounds = c.rounds;
    r.cut_ok = c.cut_ok;
    r.balance_ok = balanced(part_weights(h), cfg.eps) ? 1 : 0;
    r.seconds = seconds_since(t0);
    if (!sweep && delta == 2) r.note = "delta 1 skipped (n>=2e6)";
    rows.push_back(r);
    return view;
  };

  run_band(0, false, "boundary-d0");

  fprintf(stderr, "[scale] critical n=%d\n", h.nverts);
  restore(h, base);
  {
    auto t0 = std::chrono::steady_clock::now();
    ScaleView view = make_critical_view(h, -1, -1);
    int64_t cut_nets = count_cut_nets(h);
    ScaleResult r = blank("critical", cut0);
    adopt_view(r, view);
    r.gain_mismatches = mismatch_sample(h, view, false, view.n_active > 8000 ? 800 : -1);
    // Exact sigma gains + per-round critical refresh: same moves as boundary,
    // while ship_bytes reports counters + frontier (not every boundary pin).
    std::vector<int> empty_cand;
    Commit c = refine_candidates(h, empty_cand, false, nullptr, nullptr, -1, -1, cfg.rounds,
                                 cfg.prefix, cfg.eps, false, true);
    r.cut_after = kway_cut(h);
    r.moved = c.moved;
    r.rounds = c.rounds;
    r.cut_ok = c.cut_ok;
    r.balance_ok = balanced(part_weights(h), cfg.eps) ? 1 : 0;
    r.ship_bytes = critical_ship_bytes(cut_nets, h.k, c.frontier);
    r.n_active = view.n_active;  // initial critical size; payload uses frontier
    r.seconds = seconds_since(t0);
    char buf[128];
    std::snprintf(buf, sizeof(buf),
                  "counters+frontier; initial critical %d; frontier %d", view.n_active,
                  c.frontier);
    r.note = buf;
    rows.push_back(r);
  }

  if (sweep) run_band(1, false, "band-d1");
  ScaleView wide = run_band(sweep ? 2 : 2, false, "band-d2");
  (void)wide;
  for (int d : deltas)
    run_band(d, true, std::string("terminal-d") + char('0' + d));

  fprintf(stderr, "[scale] audits\n");
  restore(h, base);
  ScaleView d2 = make_view(h, 2, nullptr, -1, -1);
  Audit au = audit_moves(h, d2, base);
  auto add_audit = [&](const std::string& name, int bad, int n, const std::string& note) {
    ScaleResult r = blank(name, cut0);
    adopt_view(r, d2);
    r.gain_mismatches = bad;
    r.trials = n;
    r.note = note;
    rows.push_back(r);
  };
  add_audit("boolean-floor", au.bool_bad, 0, "single-move boolean anchor vs exact gain");
  add_audit("sat-decrement", au.sat_bad, au.sat_n,
            "decrementing a 0/1/2+ counter (expected mismatches)");
  add_audit("overlap-race", au.overlap_bad, au.overlap_n,
            "two moves in one block, gains from the same snapshot");
  add_audit("disjoint-nets", au.disjoint_bad, au.disjoint_n,
            "disjoint blocks, no shared net (must be 0)");
  add_audit("cross-pair-net", au.cross_bad, au.cross_n,
            "disjoint blocks that still share a net");

  fprintf(stderr, "[scale] quotient-locked\n");
  restore(h, base);
  auto tq = std::chrono::steady_clock::now();
  QResult q = quotient_locked(h, 2, cfg.rounds, cfg.prefix, cfg.eps);
  ScaleResult rq = blank("quotient-locked", cut0);
  rq.cut_after = kway_cut(h);
  rq.moved = q.merged.moved;
  rq.rounds = q.outer;
  rq.cut_ok = q.merged.cut_ok;
  rq.balance_ok = balanced(part_weights(h), cfg.eps) ? 1 : 0;
  rq.parallel_pairs = q.pairs;
  rq.inner_rounds = q.inner;
  rq.outer_syncs = q.outer;
  rq.ship_bytes = q.ship;
  rq.full_bytes = q.full;
  rq.mobile_pins = q.mobile;
  rq.total_pins = (int64_t)h.e_pins.size();
  rq.n_active = q.eligible;
  rq.seconds = seconds_since(tq);
  char note[160];
  std::snprintf(note, sizeof(note),
                "eligible critical %d / band %d; lock only critical cross-pair pins",
                q.eligible, q.band);
  rq.note = note;
  rows.push_back(rq);

  ScaleResult rt = rq;
  rt.name = "two-speed";
  rt.note = "inner FM rounds stay on the pair; each matching rotation is one outer sync";
  rows.push_back(rt);

  fprintf(stderr, "[scale] gpu gain (critical set)\n");
  restore(h, base);
  ScaleView gpu_view = make_critical_view(h, -1, -1);
  std::vector<int> part_local(gpu_view.n_active);
  for (int i = 0; i < gpu_view.n_active; ++i) part_local[i] = h.part[gpu_view.active[i]];
  std::vector<int> cpu_to, cpu_gain;
  auto tc = std::chrono::steady_clock::now();
  cpu_best(h, gpu_view, cpu_to, cpu_gain);
  double cpu_ms = seconds_since(tc) * 1e3;
  GpuGainReport greport =
      gpu_match_gains(gpu_view.n_active, h.k, h.nnets, gpu_view.v_ptr.data(),
                      gpu_view.v_nets.data(), part_local.data(), gpu_view.floor.data(),
                      gpu_view.mobile.data(), h.e_w.data(), cpu_to.data(), cpu_gain.data());
  greport.cpu_ms = cpu_ms;
  if (gpu_out) *gpu_out = greport;
  ScaleResult rg = blank("gpu-gain", cut0);
  adopt_view(rg, gpu_view);
  rg.ship_bytes = critical_ship_bytes(count_cut_nets(h), h.k, 0);
  rg.gain_mismatches = greport.mismatches;
  rg.seconds = greport.gpu_ms / 1e3;
  rg.trials = gpu_view.n_active;
  rg.cut_ok = greport.available ? (greport.mismatches == 0 ? 1 : 0) : 1;
  std::snprintf(note, sizeof(note), "critical set cpu %.1fms gpu %.1fms %s %s", cpu_ms,
                greport.gpu_ms, greport.available ? greport.device.c_str() : "no-device",
                greport.note.c_str());
  rg.note = note;
  rows.push_back(rg);

  restore(h, base);
  return rows;
}

std::vector<ScaleResult> evaluate_window(const EvalConfig& cfg) {
  std::vector<ScaleResult> rows;
#ifdef _OPENMP
  int prev = omp_get_max_threads();
  omp_set_num_threads(1);
#endif
  auto one = [&](const char* gname, CSR csr) {
    Hypergraph h = build_hypergraph(csr);
    MlParams mp;
    mlparams_profile_v2(mp);
    mp.maxrounds = 6;
    mp.nseeds = 4;
    mp.coarsen_to = 300;
    mp.refine_stride = 1;
    fprintf(stderr, "[window] %s stride 1 n=%d\n", gname, h.nverts);
    auto t0 = std::chrono::steady_clock::now();
    MlStats s1;
    BisectResult a = multilevel_bisect_dist(h, cfg.eps, mp, nullptr, &s1);
    ScaleResult r1 = blank(std::string("window-stride1-") + gname, s1.init_cut);
    r1.cut_after = a.cut;
    r1.moved = s1.moved;
    r1.rounds = s1.levels;
    r1.seconds = seconds_since(t0);
    r1.note = "refine every uncoarsening level";
    rows.push_back(r1);

    mp.refine_stride = 3;
    fprintf(stderr, "[window] %s stride 3\n", gname);
    auto t1 = std::chrono::steady_clock::now();
    MlStats s3;
    BisectResult b = multilevel_bisect_dist(h, cfg.eps, mp, nullptr, &s3);
    ScaleResult r3 = blank(std::string("window-stride3-") + gname, s3.init_cut);
    r3.cut_after = b.cut;
    r3.moved = s3.moved;
    r3.rounds = s3.levels;
    r3.seconds = seconds_since(t1);
    char buf[120];
    std::snprintf(buf, sizeof(buf), "vs stride1 cut %d; refined levels %d vs %d", a.cut,
                  s3.levels, s1.levels);
    r3.note = buf;
    rows.push_back(r3);
  };
  one("rmat30k", gen_rmat(30000, 8, cfg.seed));
  one("block30k", gen_block_diag(30000, 16, 8, 0.002, cfg.seed));
#ifdef _OPENMP
  omp_set_num_threads(prev);
#endif
  return rows;
}

void print_scale_results(const std::string& graph, int k,
                         const std::vector<ScaleResult>& rows) {
  std::printf("\n%s  k=%d\n", graph.c_str(), k);
  std::printf("%-18s %10s %10s %8s %7s %8s %8s %8s %6s %8s  %s\n", "strategy", "cut0",
              "cut1", "moved", "rounds", "n_active", "ship%", "bad", "ok", "sec", "note");
  for (const auto& r : rows) {
    double active = r.total_pins > 0 ? 100.0 * (double)r.n_active / (double)std::max(1, r.n_active)
                                     : 0;
    (void)active;
    double ship = r.full_bytes > 0 ? 100.0 * (double)r.ship_bytes / (double)r.full_bytes : 0;
    std::printf("%-18s %10d %10d %8d %7d %8d %7.2f%% %8d %6d %8.2f  %s\n", r.name.c_str(),
                r.cut_before, r.cut_after, r.moved, r.rounds, r.n_active, ship,
                r.gain_mismatches, r.cut_ok, r.seconds, r.note.c_str());
  }
}

void append_scale_csv(const std::string& path, const std::string& graph, int k,
                      const std::vector<ScaleResult>& rows) {
  if (path.empty()) return;
  FILE* f = std::fopen(path.c_str(), "a");
  if (!f) return;
  if (std::ftell(f) == 0) {
    // ftell on append is not a reliable emptiness test. Write a header only
    // when the file was just created by checking size via a second open.
  }
  std::fclose(f);
  FILE* rd = std::fopen(path.c_str(), "rb");
  bool empty = true;
  if (rd) {
    empty = std::fgetc(rd) == EOF;
    std::fclose(rd);
  }
  f = std::fopen(path.c_str(), "a");
  if (!f) return;
  if (empty) {
    std::fprintf(f,
                 "graph,k,strategy,cut_before,cut_after,moved,rounds,n_active,mobile_pins,"
                 "total_pins,ship_bytes,full_bytes,gain_mismatches,trials,cut_ok,balance_ok,"
                 "parallel_pairs,inner_rounds,outer_syncs,seconds,note\n");
  }
  for (const auto& r : rows) {
    std::fprintf(f, "%s,%d,%s,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%d,%d,%d,%d,%d,%d,%d,%.4f,%s\n",
                 graph.c_str(), k, r.name.c_str(), r.cut_before, r.cut_after, r.moved, r.rounds,
                 r.n_active, (long long)r.mobile_pins, (long long)r.total_pins,
                 (long long)r.ship_bytes, (long long)r.full_bytes, r.gain_mismatches, r.trials,
                 r.cut_ok, r.balance_ok, r.parallel_pairs, r.inner_rounds, r.outer_syncs,
                 r.seconds, r.note.c_str());
  }
  std::fclose(f);
}

int scale_self_check() {
  int bad = 0;
  KWayState toy;
  toy.nverts = 6;
  toy.nnets = 1;
  toy.k = 2;
  toy.v_w.assign(6, 1);
  toy.e_w.assign(1, 1);
  toy.v_ptr = {0, 1, 2, 3, 4, 5, 6};
  toy.v_nets = {0, 0, 0, 0, 0, 0};
  toy.e_ptr = {0, 6};
  toy.e_pins = {0, 1, 2, 3, 4, 5};
  toy.part = {0, 0, 0, 0, 1, 1};
  kway_recompute_sigma(toy);
  ScaleView view = build_scale_view(toy, 0);
  int floor_bad = mismatch_sample(toy, view, false, -1);
  int bool_bad = mismatch_sample(toy, view, true, -1);
  if (floor_bad || bool_bad) {
    std::fprintf(stderr, "self-check single-move floor %d boolean %d\n", floor_bad, bool_bad);
    bad++;
  }
  std::vector<int> sat(toy.sigma.size());
  for (size_t i = 0; i < toy.sigma.size(); ++i) sat[i] = std::min(2, toy.sigma[i]);
  int gs1 = gain_from_sig(toy, 0, 1, sat.data());
  int gt1 = kway_gain(toy, 0, 1);
  if (sat[0] > 0) sat[0]--;
  if (sat[1] < 2) sat[1]++;
  apply_move(toy, 0, 1);
  int gt2 = kway_gain(toy, 1, 1);
  int gs2 = gain_from_sig(toy, 1, 1, sat.data());
  if (gs1 != gt1 || gs2 == gt2) {
    std::fprintf(stderr, "self-check expected a saturating-decrement miss (gs %d/%d gt %d/%d)\n",
                 gs1, gs2, gt1, gt2);
    bad++;
  }

  CSR csr = gen_rmat(500, 8, 11);
  Hypergraph hg = build_hypergraph(csr);
  EvalConfig cfg;
  cfg.k = 4;
  cfg.rounds = 2;
  cfg.prefix = 40;
  cfg.eps = 0.05;
  KWayState st = kway_from_topology(hg, grow_partition(hg, cfg.k, 11), cfg.k);
  GpuGainReport gpu;
  auto rows = evaluate_scale(st, cfg, &gpu);
  auto find = [&](const std::string& n) -> const ScaleResult* {
    for (const auto& r : rows)
      if (r.name == n) return &r;
    return nullptr;
  };
  const char* need[] = {"boundary-d0", "critical", "band-d1", "band-d2", "terminal-d0",
                        "terminal-d1", "terminal-d2", "boolean-floor", "sat-decrement",
                        "disjoint-nets", "quotient-locked", "two-speed", "gpu-gain"};
  for (const char* n : need) {
    const ScaleResult* r = find(n);
    if (!r) {
      std::fprintf(stderr, "self-check missing %s\n", n);
      bad++;
      continue;
    }
    bool exact = std::string(n).find("terminal") == 0 || std::string(n) == "boolean-floor" ||
                 std::string(n) == "disjoint-nets" || std::string(n) == "quotient-locked" ||
                 std::string(n) == "band-d1" || std::string(n) == "band-d2" ||
                 std::string(n) == "boundary-d0" || std::string(n) == "critical";
    if (exact && (r->gain_mismatches != 0 || !r->cut_ok)) {
      std::fprintf(stderr, "self-check %s mismatches %d cut_ok %d\n", n, r->gain_mismatches,
                   r->cut_ok);
      bad++;
    }
  }
  const ScaleResult* b0 = find("boundary-d0");
  const ScaleResult* crit = find("critical");
  if (b0 && crit) {
    if (crit->cut_after != b0->cut_after) {
      std::fprintf(stderr, "self-check critical cut %d vs boundary %d\n", crit->cut_after,
                   b0->cut_after);
      bad++;
    }
    if (crit->full_bytes > 0 && crit->ship_bytes >= crit->full_bytes) {
      std::fprintf(stderr, "self-check critical ship %lld not below pins %lld\n",
                   (long long)crit->ship_bytes, (long long)crit->full_bytes);
      bad++;
    }
  }
  const ScaleResult* b1 = find("band-d1");
  const ScaleResult* t1 = find("terminal-d1");
  if (b1 && t1 && b1->cut_after != t1->cut_after) {
    std::fprintf(stderr, "self-check band/terminal cut %d vs %d\n", b1->cut_after, t1->cut_after);
    bad++;
  }
  const ScaleResult* sat_row = find("sat-decrement");
  if (sat_row && sat_row->gain_mismatches <= 0 && sat_row->trials > 0) {
    std::fprintf(stderr, "self-check sat-decrement did not fire\n");
    bad++;
  }
  if (gpu.available && gpu.mismatches != 0) {
    std::fprintf(stderr, "self-check gpu mismatches %d\n", gpu.mismatches);
    bad++;
  }
  std::fprintf(stderr, "self-check %s\n", bad ? "FAILED" : "ok");
  return bad ? 1 : 0;
}

#include "serial/refine_flow.hpp"

#include "serial/hypergraph.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;

struct Edge {
  int to;
  int64_t cap;
  int rev;
};

bool side_ok(int64_t w, int64_t total, double eps) {
  if (w < 0 || w > total) return false;
  double avg = static_cast<double>(total) / 2.0;
  return static_cast<double>(w) <= (1.0 + eps) * avg;
}

// Dinic on a directed residual graph. Edges added between augmentations keep
// the flow already pushed, which is how piercing continues.
struct Dinic {
  std::vector<std::vector<Edge>> g;
  std::vector<int> level, cur;
  int64_t flow = 0;

  void add_dir(int u, int v, int64_t c) {
    if (c <= 0 || u == v) return;
    Edge a{v, c, (int)g[v].size()};
    Edge b{u, 0, (int)g[u].size()};
    g[u].push_back(a);
    g[v].push_back(b);
  }

  // Undirected capacity c is two directed edges, each with its own reverse
  // of capacity 0. Pairing them as each other's reverse inflates residual
  // capacity and the max-flow no longer matches the hypergraph cut.
  void add_undirected(int u, int v, int64_t c) {
    add_dir(u, v, c);
    add_dir(v, u, c);
  }

  int new_node() {
    g.emplace_back();
    return (int)g.size() - 1;
  }

  bool bfs(int s, int t) {
    level.assign(g.size(), -1);
    std::queue<int> q;
    level[s] = 0;
    q.push(s);
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      for (const Edge& e : g[u]) {
        if (e.cap > 0 && level[e.to] < 0) {
          level[e.to] = level[u] + 1;
          q.push(e.to);
        }
      }
    }
    return level[t] >= 0;
  }

  int64_t blocking(int s, int t) {
    cur.assign(g.size(), 0);
    int64_t pushed = 0;
    std::vector<int> st_u, st_e;
    st_u.reserve(64);
    st_e.reserve(64);
    while (true) {
      st_u.clear();
      st_e.clear();
      st_u.push_back(s);
      bool found = false;
      while (!st_u.empty()) {
        int u = st_u.back();
        if (u == t) {
          found = true;
          break;
        }
        int& i = cur[u];
        int deg = (int)g[u].size();
        while (i < deg) {
          const Edge& e = g[u][i];
          if (e.cap > 0 && level[e.to] == level[u] + 1) break;
          ++i;
        }
        if (i == deg) {
          st_u.pop_back();
          if (!st_e.empty()) st_e.pop_back();
          if (!st_u.empty()) ++cur[st_u.back()];
          continue;
        }
        st_e.push_back(i);
        st_u.push_back(g[u][i].to);
      }
      if (!found) break;
      int64_t f = kInf;
      for (size_t k = 0; k + 1 < st_u.size(); ++k)
        f = std::min(f, g[st_u[k]][st_e[k]].cap);
      if (f <= 0) break;
      for (size_t k = 0; k + 1 < st_u.size(); ++k) {
        Edge& e = g[st_u[k]][st_e[k]];
        e.cap -= f;
        g[e.to][e.rev].cap += f;
      }
      pushed += f;
    }
    return pushed;
  }

  void maxflow(int s, int t) {
    // The sink's level rises every phase, so a correct Dinic run finishes
    // within |V| phases. The cap also stops a zero-push phase from spinning.
    int phases = 0;
    int cap = (int)g.size() + 2;
    while (phases++ <= cap && bfs(s, t)) {
      int64_t got = blocking(s, t);
      if (got <= 0) break;
      flow += got;
    }
  }

  std::vector<char> reach_from(int s) const {
    std::vector<char> r(g.size(), 0);
    std::queue<int> q;
    r[s] = 1;
    q.push(s);
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      for (const Edge& e : g[u]) {
        if (e.cap > 0 && !r[e.to]) {
          r[e.to] = 1;
          q.push(e.to);
        }
      }
    }
    return r;
  }

  std::vector<char> reach_to(int t) const {
    std::vector<char> r(g.size(), 0);
    std::queue<int> q;
    r[t] = 1;
    q.push(t);
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      for (const Edge& e : g[u]) {
        if (g[e.to][e.rev].cap > 0 && !r[e.to]) {
          r[e.to] = 1;
          q.push(e.to);
        }
      }
    }
    return r;
  }
};

// Nets that touch the region. Cut and gain stay on this list so a pierce
// does not rescan pins outside the region.
struct RNet {
  int w = 0;
  int f0 = 0;
  int f1 = 0;
  std::vector<int> pins;
};

}  // namespace

bool flow_refine(Hypergraph& h, double eps) {
  const int n = h.nverts;
  const int m = h.nnets;
  if (n <= 1 || m <= 0 || (int)h.part.size() != n || (int)h.v_w.size() != n)
    return false;
  if ((int)h.e_w.size() != m) return false;
  if ((int)h.sigma.size() != m * 2) recompute_sigma(h);

  const int cut0 = cut_size(h);
  int sw0 = 0, sw1 = 0;
  h.part_weights(sw0, sw1);
  int64_t W = 0;
  for (int w : h.v_w) W += w;
  if (W <= 0) return false;
  const bool bal0 = side_ok(sw0, W, eps) && side_ok(sw1, W, eps);
  if (cut0 == 0 && bal0) return false;

  const int64_t w0 = sw0, w1 = sw1;
  int64_t used0 = 0, used1 = 0;
  std::vector<char> inreg(n, 0), seen(n, 0);
  std::vector<int> region;
  region.reserve(256);
  std::vector<int> q;
  q.reserve(256);

  auto can_take = [&](int side, int vw) {
    int64_t used = side == 0 ? used0 : used1;
    int64_t other = side == 0 ? w1 : w0;
    return side_ok(other + used + vw, W, eps);
  };
  auto try_add = [&](int v) {
    if (v < 0 || v >= n || seen[v]) return;
    seen[v] = 1;
    int side = h.part[v] == 0 ? 0 : 1;
    int vw = h.v_w[v];
    if (vw < 0 || !can_take(side, vw)) return;
    inreg[v] = 1;
    if (side == 0) used0 += vw;
    else used1 += vw;
    region.push_back(v);
    q.push_back(v);
  };

  for (int e = 0; e < m; ++e) {
    if (h.sigma[(size_t)e * 2] <= 0 || h.sigma[(size_t)e * 2 + 1] <= 0) continue;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) try_add(h.e_pins[t]);
  }
  std::vector<char> expanded(m, 0);
  for (size_t qi = 0; qi < q.size(); ++qi) {
    int v = q[qi];
    int side = h.part[v] == 0 ? 0 : 1;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= m || expanded[e]) continue;
      expanded[e] = 1;
      for (int p = h.e_ptr[e]; p < h.e_ptr[e + 1]; ++p) {
        int u = h.e_pins[p];
        if (u >= 0 && u < n && (h.part[u] == 0 ? 0 : 1) == side) try_add(u);
      }
    }
  }
  if (region.empty()) return false;

  const int R = (int)region.size();
  std::vector<int> index(n, -1);
  std::vector<int> rvw(R);
  int64_t fixed_src = 0;
  for (int v = 0; v < n; ++v) {
    if (!inreg[v] && h.part[v] == 0) fixed_src += h.v_w[v];
  }
  for (int i = 0; i < R; ++i) {
    index[region[i]] = i;
    rvw[i] = h.v_w[region[i]];
  }

  std::vector<RNet> rnets;
  std::vector<int> local(m, -1);
  int static_cut = 0;
  for (int e = 0; e < m; ++e) {
    int w = h.e_w[e];
    if (w <= 0) continue;
    int f0 = 0, f1 = 0;
    std::vector<int> pins;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      if (v < 0 || v >= n) continue;
      if (inreg[v]) pins.push_back(index[v]);
      else if (h.part[v] == 0) ++f0;
      else ++f1;
    }
    if (pins.empty()) {
      if (f0 && f1) static_cut += w;
      continue;
    }
    local[e] = (int)rnets.size();
    RNet rn;
    rn.w = w;
    rn.f0 = f0;
    rn.f1 = f1;
    rn.pins = std::move(pins);
    rnets.push_back(std::move(rn));
  }
  std::vector<std::vector<int>> inc(R);
  for (int i = 0; i < R; ++i) {
    int v = region[i];
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e >= 0 && e < m && local[e] >= 0) inc[i].push_back(local[e]);
    }
  }

  auto weight_of = [&](const std::vector<char>& on) {
    int64_t s = fixed_src;
    for (int i = 0; i < R; ++i)
      if (on[i]) s += rvw[i];
    return s;
  };
  auto cut_of = [&](const std::vector<char>& on) {
    int cut = static_cut;
    for (const RNet& rn : rnets) {
      bool s0 = rn.f0 > 0, s1 = rn.f1 > 0;
      for (int i : rn.pins) {
        if (on[i]) s0 = true;
        else s1 = true;
        if (s0 && s1) break;
      }
      if (s0 && s1) cut += rn.w;
    }
    return cut;
  };

  const int SRC = 0, SNK = 1;
  Dinic net;
  net.g.resize(2);
  std::vector<int> vnode(n, -1);
  for (int v : region) vnode[v] = net.new_node();

  std::vector<int> stamp(net.g.size(), 0);
  int tick = 0;
  std::vector<int> ends;
  ends.reserve(16);
  for (int e = 0; e < m; ++e) {
    int64_t w = h.e_w[e];
    if (w <= 0) continue;
    if (++tick == std::numeric_limits<int>::max()) {
      std::fill(stamp.begin(), stamp.end(), 0);
      tick = 1;
    }
    ends.clear();
    bool ts = false, tt = false, tr = false;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      if (v < 0 || v >= n) continue;
      if (inreg[v]) {
        tr = true;
        int id = vnode[v];
        if (stamp[id] != tick) {
          stamp[id] = tick;
          ends.push_back(id);
        }
      } else if (h.part[v] == 0) {
        ts = true;
      } else {
        tt = true;
      }
    }
    // Both terminals and no free pin: the net is cut in every assignment and
    // does not touch the region, so it stays in static_cut. A net that also
    // has free pins stays in the Lawler network; its bridge is finite, and
    // dropping it would hide paths between those pins and the terminals.
    if (!tr) continue;
    if (ts) ends.push_back(SRC);
    if (tt) ends.push_back(SNK);
    if (ends.size() < 2) continue;
    if (ends.size() == 2) net.add_undirected(ends[0], ends[1], w);
    else {
      int in = net.new_node();
      int out = net.new_node();
      net.add_dir(in, out, w);
      for (int p : ends) {
        net.add_dir(p, in, kInf);
        net.add_dir(out, p, kInf);
      }
    }
  }

  std::vector<char> forced(n, 0);
  int best_cut = cut0;
  bool have = false;
  std::vector<char> best(R, 0);

  auto consider = [&](const std::vector<char>& on) {
    int64_t s = weight_of(on);
    if (!side_ok(s, W, eps) || !side_ok(W - s, W, eps)) return;
    int c = cut_of(on);
    if (c < best_cut || (c == best_cut && !bal0 && !have)) {
      best_cut = c;
      best = on;
      have = true;
    }
  };

  auto on_from_reach = [&](const std::vector<char>& rs, const std::vector<char>& rt,
                           bool large) {
    std::vector<char> on(R, 0);
    for (int i = 0; i < R; ++i) {
      int id = vnode[region[i]];
      bool src = large ? !rt[id] : (bool)rs[id];
      if (forced[region[i]] == 1) src = true;
      if (forced[region[i]] == 2) src = false;
      on[i] = src ? 1 : 0;
    }
    return on;
  };

  auto consider_gap = [&](const std::vector<char>& rs, const std::vector<char>& rt) {
    std::vector<char> on = on_from_reach(rs, rt, false);
    std::vector<int> gap;
    for (int i = 0; i < R; ++i) {
      int id = vnode[region[i]];
      if (!rs[id] && !rt[id] && forced[region[i]] == 0) gap.push_back(i);
    }
    if (gap.empty()) return;
    std::sort(gap.begin(), gap.end(), [&](int a, int b) {
      return region[a] < region[b];
    });
    const int nr = (int)rnets.size();
    std::vector<int> s0(nr), s1(nr);
    for (int ni = 0; ni < nr; ++ni) {
      s0[ni] = rnets[ni].f0;
      s1[ni] = rnets[ni].f1;
      for (int i : rnets[ni].pins) {
        if (on[i]) ++s0[ni];
        else ++s1[ni];
      }
    }
    int64_t src_w = weight_of(on);
    bool moved = true;
    int spins = 0;
    while (moved && spins++ <= 8) {
      moved = false;
      if (side_ok(src_w, W, eps) && side_ok(W - src_w, W, eps)) break;
      for (int i : gap) {
        if (on[i]) continue;
        int vw = rvw[i];
        if (!side_ok(src_w + vw, W, eps)) continue;
        int64_t g = 0;
        for (int ni : inc[i]) {
          if (s1[ni] == 1) g += rnets[ni].w;
          if (s0[ni] == 0) g -= rnets[ni].w;
        }
        if (g != 0) continue;
        for (int ni : inc[i]) {
          --s1[ni];
          ++s0[ni];
        }
        on[i] = 1;
        src_w += vw;
        moved = true;
        if (side_ok(src_w, W, eps) && side_ok(W - src_w, W, eps)) break;
      }
    }
    consider(on);
  };

  auto border = [&](const std::vector<char>& on, bool want_src) -> int {
    const int nr = (int)rnets.size();
    std::vector<char> crossed(nr, 0);
    for (int ni = 0; ni < nr; ++ni) {
      bool s0 = rnets[ni].f0 > 0, s1 = rnets[ni].f1 > 0;
      for (int i : rnets[ni].pins) {
        if (on[i]) s0 = true;
        else s1 = true;
        if (s0 && s1) {
          crossed[ni] = 1;
          break;
        }
      }
    }
    int best_v = -1;
    int best_w = INT_MAX;
    for (int i = 0; i < R; ++i) {
      int v = region[i];
      if (forced[v]) continue;
      if ((on[i] != 0) != want_src) continue;
      bool hit = false;
      for (int ni : inc[i])
        if (crossed[ni]) {
          hit = true;
          break;
        }
      if (!hit) continue;
      int vw = rvw[i];
      if (best_v < 0 || vw < best_w || (vw == best_w && v < best_v)) {
        best_v = v;
        best_w = vw;
      }
    }
    return best_v;
  };

  int guard = R + 1;
  while (guard-- > 0) {
    net.maxflow(SRC, SNK);
    if (net.flow >= kInf / 2) break;
    std::vector<char> rs = net.reach_from(SRC);
    std::vector<char> rt = net.reach_to(SNK);
    std::vector<char> small = on_from_reach(rs, rt, false);
    std::vector<char> large = on_from_reach(rs, rt, true);
    consider(small);
    consider(large);
    consider_gap(rs, rt);
    if (have && best_cut < cut0) break;
    if (cut_of(small) >= cut0) break;

    int64_t ws = weight_of(small);
    int64_t wl = weight_of(large);
    bool grow_src = ws <= W - wl;
    int v = border(grow_src ? large : small, !grow_src);
    if (v < 0) v = border(grow_src ? small : large, !grow_src);
    if (v < 0) break;
    if (grow_src) {
      forced[v] = 1;
      net.add_dir(SRC, vnode[v], kInf);
    } else {
      forced[v] = 2;
      net.add_dir(vnode[v], SNK, kInf);
    }
  }

  if (!have) return false;
  if (bal0 && best_cut >= cut0) return false;
  if (!bal0 && best_cut > cut0) return false;

  std::vector<int> prev(R);
  bool changed = false;
  for (int i = 0; i < R; ++i) {
    prev[i] = h.part[region[i]];
    int side = best[i] ? 0 : 1;
    if (prev[i] != side) {
      h.part[region[i]] = side;
      changed = true;
    }
  }
  if (!changed) return false;
  recompute_sigma(h);
  int wA = 0, wB = 0;
  h.part_weights(wA, wB);
  int now = cut_size(h);
  if (now > cut0 || !balanced_parts(wA, wB, h.total_weight(), eps)) {
    for (int i = 0; i < R; ++i) h.part[region[i]] = prev[i];
    recompute_sigma(h);
    return false;
  }
#ifndef DIST_BENCHMARK
  if (now < cut0)
    std::fprintf(stderr, "[flow] n=%d region=%d cut %d -> %d\n", n, R, cut0, now);
#endif
  return true;
}

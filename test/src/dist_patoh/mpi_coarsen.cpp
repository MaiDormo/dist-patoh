#include "mpi_coarsen.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <utility>

namespace {

constexpr int64_t kUnit = 1000000000LL;

int64_t net_add(int esz, int w) {
  if (esz < 2 || w <= 0) return 0;
  return (int64_t)w * kUnit / (esz - 1);
}

uint64_t mix_net(int e, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)e ^ (seed * 0x9e3779b97f4a7c15ull);
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

struct Proposal {
  int v = -1;
  int target = -1;
  int64_t score = 0;
  int weight = 1;
};

int find_root(std::vector<int>& p, int v) {
  int r = v;
  while (p[r] != r) r = p[r];
  while (p[v] != r) {
    int n = p[v];
    p[v] = r;
    v = n;
  }
  return r;
}

struct Accepted {
  std::vector<int> parent;
  std::vector<int> weight;
  int rated_merges = 0;
  int fallback_merges = 0;
};

Accepted accept_all(int n, const std::vector<int>& vw, const std::vector<Proposal>& props,
                    int c_max, bool do_fallback, bool do_isolates,
                    const std::vector<char>& isolate, const std::vector<char>& seam_v,
                    const std::vector<uint64_t>& hash, const std::vector<int>& owner,
                    const std::string& seam, bool lsh, int merge_limit) {
  Accepted a;
  a.parent.resize(n);
  a.weight.resize(n);
  for (int v = 0; v < n; ++v) {
    a.parent[v] = v;
    a.weight[v] = v < (int)vw.size() ? std::max(1, vw[v]) : 1;
  }
  std::vector<Proposal> order = props;
  std::sort(order.begin(), order.end(), [](const Proposal& x, const Proposal& y) {
    if (x.score != y.score) return x.score > y.score;
    if (x.weight != y.weight) return x.weight < y.weight;
    return x.v < y.v;
  });
  for (const Proposal& pr : order) {
    if (pr.v < 0 || pr.v >= n || pr.target < 0 || pr.target >= n) continue;
    if (find_root(a.parent, pr.v) != pr.v) continue;
    int rt = find_root(a.parent, pr.target);
    if (rt == pr.v) continue;
    if ((int64_t)a.weight[rt] + a.weight[pr.v] > c_max) continue;
    if (merge_limit > 0 && a.rated_merges >= merge_limit) continue;
    a.parent[pr.v] = rt;
    a.weight[rt] += a.weight[pr.v];
    a.rated_merges++;
  }
  auto column = [&](int v) { return owner.empty() ? 0 : (owner[v] & 1); };
  if (do_fallback) {
    std::vector<int> left;
    for (int v = 0; v < n; ++v) {
      if (find_root(a.parent, v) != v) continue;
      if (!isolate.empty() && isolate[v]) continue;
      if (seam == "seam" && (seam_v.empty() || !seam_v[v])) continue;
      left.push_back(v);
    }
    for (int i = 0; i + 1 < (int)left.size(); i += 2) {
      int x = left[i], y = left[i + 1];
      if (lsh && !hash.empty() && hash[x] != hash[y]) continue;
      if (seam == "column" && column(x) != column(y)) continue;
      if (find_root(a.parent, x) != x || find_root(a.parent, y) != y) continue;
      if ((int64_t)a.weight[x] + a.weight[y] > c_max) continue;
      int keep = x < y ? x : y;
      int move = x < y ? y : x;
      a.parent[move] = keep;
      a.weight[keep] += a.weight[move];
      a.fallback_merges++;
    }
  }
  if (do_isolates && !isolate.empty()) {
    int cur = -1;
    for (int v = 0; v < n; ++v) {
      if (!isolate[v] || find_root(a.parent, v) != v) continue;
      if (cur < 0 || (int64_t)a.weight[cur] + a.weight[v] > c_max) cur = v;
      else {
        a.parent[v] = cur;
        a.weight[cur] += a.weight[v];
      }
    }
  }
  return a;
}

std::unordered_map<int, std::vector<int>> small_lists(const DistGraph& g) {
  std::unordered_map<int, std::vector<int>> pins;
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || g.net_size[e] < 2 || g.net_size[e] > g.hub_cap) continue;
    pins[e] = g.owned_pins[i];
  }
  return pins;
}

int level_cap_of(const DistGraph& g, int coarsen_to) {
  int max_vw = 1;
  for (int w : g.vw) max_vw = std::max(max_vw, std::max(1, w));
  int denom = std::max(g.n / 2, std::max(1, coarsen_to));
  int dyn = (int)(2.0 * (double)total_weight(g) / (double)denom);
  if (dyn < max_vw + 1) dyn = max_vw + 1;
  return std::max(8, dyn);
}

void flatten_parent(std::vector<int>& parent) {
  int n = (int)parent.size();
  for (int v = 0; v < n; ++v) {
    int r = v;
    while (parent[r] != r) r = parent[r];
    int x = v;
    while (parent[x] != r) {
      int nxt = parent[x];
      parent[x] = r;
      x = nxt;
    }
  }
}

void note_clusters(const std::vector<int>& parent, const std::vector<int>& weight, CoarsenInfo& info) {
  info.max_cluster_w = 0;
  info.heavy_root = -1;
  for (int v = 0; v < (int)parent.size(); ++v) {
    if (parent[v] != v) continue;
    int w = v < (int)weight.size() ? weight[v] : 1;
    if (w >= info.max_cluster_w) {
      info.max_cluster_w = w;
      info.heavy_root = v;
    }
  }
}

std::vector<Proposal> gather_proposals(DistGraph& g, const std::vector<Proposal>& mine) {
  std::vector<int> flat;
  flat.reserve(mine.size() * 5);
  for (const auto& pr : mine) {
    flat.push_back(pr.v);
    flat.push_back(pr.target);
    flat.push_back((int)(pr.score & 0xffffffff));
    flat.push_back((int)((uint64_t)pr.score >> 32));
    flat.push_back(pr.weight);
  }
  int cnt = (int)flat.size();
  int nr = g.nranks;
  std::vector<int> counts(nr), displ(nr);
  MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int r = 0; r < nr; ++r) {
    displ[r] = total;
    total += counts[r];
  }
  std::vector<int> all(std::max(1, total));
  MPI_Allgatherv(flat.empty() ? all.data() : flat.data(), cnt, MPI_INT, all.data(), counts.data(),
                 displ.data(), MPI_INT, MPI_COMM_WORLD);
  g.ints_sent += cnt;
  std::vector<Proposal> props;
  for (int i = 0; i + 4 < total; i += 5) {
    Proposal pr;
    pr.v = all[i];
    pr.target = all[i + 1];
    uint32_t lo = (uint32_t)all[i + 2];
    uint32_t hi = (uint32_t)all[i + 3];
    pr.score = (int64_t)(((uint64_t)hi << 32) | lo);
    pr.weight = all[i + 4];
    props.push_back(pr);
  }
  return props;
}

void greedy_pairs(int n, const std::vector<int>& vw, std::vector<int>& parent, std::vector<int>& weight,
                  std::vector<Proposal> props, int c_max, uint64_t seed, int& rated) {
  std::sort(props.begin(), props.end(), [&](const Proposal& x, const Proposal& y) {
    if (x.score != y.score) return x.score > y.score;
    return mix_net(x.v, seed) < mix_net(y.v, seed);
  });
  for (const Proposal& pr : props) {
    if (pr.v < 0 || pr.target < 0 || pr.v >= n || pr.target >= n || pr.v == pr.target) continue;
    if (parent[pr.v] != pr.v || parent[pr.target] != pr.target) continue;
    int wv = std::max(1, vw[pr.v]);
    int wt = std::max(1, vw[pr.target]);
    if (weight[pr.v] != wv || weight[pr.target] != wt) continue;
    if ((int64_t)weight[pr.v] + weight[pr.target] > c_max) continue;
    parent[pr.v] = pr.target;
    weight[pr.target] += weight[pr.v];
    rated++;
  }
}

void seeded_hub_pick(const DistGraph& g, uint64_t seed, std::vector<int>& best, std::vector<int>& second) {
  int nnets = std::max(1, g.nnets);
  std::vector<uint64_t> loc(nnets, ~0ull), glob(nnets, ~0ull);
  std::vector<int> loc_v(nnets, INT_MAX);
  uint64_t hs = seed ^ 0xD1B54A32D192ED03ull;
  auto consider = [&](int e, int v) {
    if (e < 0 || e >= g.nnets || v < 0 || v >= g.n) return;
    uint64_t k = mix_net(v, hs);
    if (k < loc[e] || (k == loc[e] && v < loc_v[e])) {
      loc[e] = k;
      loc_v[e] = v;
    }
  };
  auto scan = [&](const std::vector<int>& ids, const std::vector<std::vector<int>>& pins, bool only_hub) {
    for (int i = 0; i < (int)ids.size(); ++i) {
      int e = ids[i];
      if (e < 0 || e >= g.nnets) continue;
      if (only_hub && g.net_size[e] <= g.hub_cap) continue;
      if (!only_hub && g.net_size[e] <= g.hub_cap) continue;
      for (int v : pins[i]) consider(e, v);
    }
  };
  scan(g.hub_ids, g.hub_pins, false);
  scan(g.owned_ids, g.owned_pins, true);
  if (g.nnets <= 0) {
    best.clear();
    second.clear();
    return;
  }
  MPI_Allreduce(loc.data(), glob.data(), g.nnets, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  std::vector<int> send(g.nnets, INT_MAX), out(g.nnets, INT_MAX);
  for (int e = 0; e < g.nnets; ++e)
    if (loc[e] == glob[e]) send[e] = loc_v[e];
  MPI_Allreduce(send.data(), out.data(), g.nnets, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  best.swap(out);
  loc.assign(g.nnets, ~0ull);
  loc_v.assign(g.nnets, INT_MAX);
  auto consider2 = [&](int e, int v) {
    if (v == best[e]) return;
    consider(e, v);
  };
  for (int i = 0; i < (int)g.hub_ids.size(); ++i)
    for (int v : g.hub_pins[i]) consider2(g.hub_ids[i], v);
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_size[e] <= g.hub_cap) continue;
    for (int v : g.owned_pins[i]) consider2(e, v);
  }
  MPI_Allreduce(loc.data(), glob.data(), g.nnets, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  std::fill(send.begin(), send.end(), INT_MAX);
  for (int e = 0; e < g.nnets; ++e)
    if (loc[e] == glob[e] && loc_v[e] != INT_MAX) send[e] = loc_v[e];
  second.assign(g.nnets, INT_MAX);
  MPI_Allreduce(send.data(), second.data(), g.nnets, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
}

}  // namespace

std::vector<int> serial_heavy_coarse(const Hypergraph& h, int c_max, bool fallback,
                                     bool isolates) {
  int n = h.nverts;
  std::vector<std::map<int, int64_t>> score(n);
  std::vector<char> isolate(n, 1);
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz < 2 || esz > 64) continue;
    int64_t add = net_add(esz, e < (int)h.e_w.size() ? h.e_w[e] : 1);
    std::vector<int> pins;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) pins.push_back(h.e_pins[t]);
    std::sort(pins.begin(), pins.end());
    pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
    for (int v : pins) {
      if (v < 0 || v >= n) continue;
      isolate[v] = 0;
      for (int u : pins) {
        if (u == v || u < 0 || u >= n) continue;
        score[v][u] += add;
      }
    }
  }
  std::vector<Proposal> props;
  for (int v = 0; v < n; ++v) {
    int wv = v < (int)h.v_w.size() ? h.v_w[v] : 1;
    int best = -1, best_w = 0;
    int64_t best_s = 0;
    bool any = false;
    for (auto& kv : score[v]) {
      int u = kv.first;
      int wu = u < (int)h.v_w.size() ? h.v_w[u] : 1;
      if ((int64_t)wv + wu > c_max) continue;
      bool better = !any || kv.second > best_s ||
                    (kv.second == best_s && (wu < best_w || (wu == best_w && u < best)));
      if (better) {
        any = true;
        best = u;
        best_s = kv.second;
        best_w = wu;
      }
    }
    if (any) props.push_back({v, best, best_s, wv});
  }
  std::vector<int> owner(n, 0);
  std::vector<char> seam_v(n, 1);
  std::vector<uint64_t> hash;
  Accepted acc = accept_all(n, h.v_w, props, c_max, fallback, isolates, isolate, seam_v,
                            hash, owner, "full", false, 0);
  std::vector<int> cnt(1, 0);
  for (int v = 0; v < n; ++v)
    if (find_root(acc.parent, v) == v) cnt[0]++;
  std::vector<int> next(1, 0);
  std::vector<int> id(n, -1);
  int ncoarse = 0;
  for (int v = 0; v < n; ++v) {
    int r = find_root(acc.parent, v);
    if (id[r] < 0) id[r] = ncoarse++;
  }
  std::vector<int> coarse(n);
  for (int v = 0; v < n; ++v) coarse[v] = id[find_root(acc.parent, v)];
  (void)cnt;
  (void)next;
  return coarse;
}

DistGraph contract_parents(DistGraph g, std::vector<int> parent, std::vector<int> weight,
                           const std::vector<char>& seam_net, CoarsenInfo& info) {
  flatten_parent(parent);
  int n = g.n;
  int nr = g.nranks;
  std::vector<int> counts_root(nr, 0);
  int migrate = 0;
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    if (r == v) counts_root[block_owner(g, v)]++;
    if (block_owner(g, v) != block_owner(g, r)) migrate++;
  }
  info.migrate = migrate;
  note_clusters(parent, weight, info);
  std::vector<int> v0(nr + 1, 0);
  for (int r = 0; r < nr; ++r) v0[r + 1] = v0[r] + counts_root[r];
  info.ncoarse = v0[nr];
  std::vector<int> next = v0;
  std::vector<int> root_id(n, -1);
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    if (root_id[r] >= 0) continue;
    root_id[r] = next[block_owner(g, r)]++;
  }
  info.coarse_of.resize(n);
  for (int v = 0; v < n; ++v) info.coarse_of[v] = root_id[parent[v]];
  info.shrunk = info.ncoarse < n;
  int64_t seam_pins = 0, all_pins = global_pins(g);
  if (!seam_net.empty()) {
    for (int e = 0; e < g.nnets; ++e)
      if (e < (int)seam_net.size() && seam_net[e] && g.net_size[e] > 1) seam_pins += g.net_size[e];
  }
  info.seam_frac = all_pins > 0 ? (double)seam_pins / (double)all_pins : 0;
  if (!info.shrunk) return g;
  std::vector<int> vw_new(info.ncoarse, 1);
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    if (r == v) vw_new[root_id[r]] = std::max(1, weight[r]);
  }
  DistGraph out = remap_graph(g, info.coarse_of, info.ncoarse, v0, vw_new);
  out.ints_sent = g.ints_sent;
  out.ghost_msgs = g.ghost_msgs;
  out.peak_bytes = std::max(g.peak_bytes, out.peak_bytes);
  return out;
}

int connected_count(const DistGraph& g) {
  int local = 0;
  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    for (int e : g.inc[v - g.v0[g.rank]]) {
      if (e >= 0 && e < g.nnets && g.net_size[e] >= 2) {
        local++;
        break;
      }
    }
  }
  int all = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return all;
}

DistGraph cluster_rounds(DistGraph g, const RunOpts& opt, CoarsenInfo& info, int c_max,
                         const std::unordered_map<int, std::vector<int>>& pins,
                         const std::vector<char>& seam_net, bool label_prop,
                         const std::vector<int>& seeded_best) {
  const int n = g.n;
  const int rank = g.rank;
  std::vector<int> parent(n), weight(n);
  for (int v = 0; v < n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, v < (int)g.vw.size() ? g.vw[v] : 1);
  }
  const int limit = std::max(1, (int)std::ceil(0.6 * (double)std::max(1, connected_count(g))));
  int moved = 0;
  int rated = 0;
  for (int pass = 0; pass < 6 && moved < limit; ++pass) {
    flatten_parent(parent);
    std::vector<Proposal> mine;
    for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
      int my = parent[v];
      if (label_prop && my == v && weight[v] != std::max(1, g.vw[v])) continue;
      std::map<int, int64_t> acc;
      for (int e : g.inc[v - g.v0[rank]]) {
        if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > g.hub_cap) continue;
        auto it = pins.find(e);
        if (it == pins.end()) continue;
        int64_t add = net_add(g.net_size[e], g.net_w[e]);
        for (int u : it->second) {
          if (u == v || u < 0 || u >= n) continue;
          int c = parent[u];
          if (c != my) acc[c] += add;
        }
      }
      if (opt.scale_hubs) {
        for (int e : g.inc[v - g.v0[rank]]) {
          if (e < 0 || e >= g.nnets || g.net_size[e] <= g.hub_cap) continue;
          if (e >= (int)seeded_best.size()) continue;
          int u = seeded_best[e];
          if (u < 0 || u >= n || u == v) continue;
          int c = parent[u];
          if (c != my) acc[c] += net_add(g.net_size[e], g.net_w[e]);
        }
      }
      int target = -1;
      int64_t ts = 0;
      bool any = false;
      for (auto& kv : acc) {
        bool better = !any || kv.second > ts ||
                      (kv.second == ts && mix_net(kv.first, opt.seed) < mix_net(target, opt.seed));
        if (better) {
          any = true;
          target = kv.first;
          ts = kv.second;
        }
      }
      if (!any) continue;
      int src = label_prop ? v : my;
      mine.push_back({src, target, ts, std::max(1, g.vw[v])});
    }
    std::vector<Proposal> props = gather_proposals(g, mine);
    int got_vertices = 0;
    int got_joins = 0;
    if (rank == 0) {
      if (!label_prop) {
        std::vector<Proposal> best_of(n);
        std::vector<char> have(n, 0);
        for (const Proposal& pr : props) {
          if (pr.v < 0 || pr.v >= n) continue;
          int src = parent[pr.v] == pr.v ? pr.v : parent[pr.v];
          if (!have[src] || pr.score > best_of[src].score) {
            best_of[src] = pr;
            best_of[src].v = src;
            have[src] = 1;
          }
        }
        props.clear();
        for (int s = 0; s < n; ++s)
          if (have[s]) props.push_back(best_of[s]);
      }
      std::sort(props.begin(), props.end(), [&](const Proposal& a, const Proposal& b) {
        if (a.score != b.score) return a.score > b.score;
        return mix_net(a.v, opt.seed) < mix_net(b.v, opt.seed);
      });
      std::vector<char> used(n, 0);
      for (const Proposal& pr : props) {
        if (moved + got_vertices >= limit) break;
        if (pr.v < 0 || pr.target < 0 || pr.v >= n || pr.target >= n) continue;
        if (label_prop) {
          if (used[pr.v]) continue;
          int a = parent[pr.v];
          int b = pr.target;
          if (a == b || b < 0 || b >= n) continue;
          if (parent[b] != b) b = parent[b];
          if (a == b) continue;
          if (a == pr.v && weight[a] != std::max(1, g.vw[pr.v])) continue;
          int leave = std::max(1, g.vw[pr.v]);
          if (weight[a] < leave) continue;
          if ((int64_t)weight[b] + leave > c_max) continue;
          weight[a] -= leave;
          weight[b] += leave;
          parent[pr.v] = b;
          used[pr.v] = 1;
          got_vertices += 1;
          got_joins++;
        } else {
          int a = pr.v;
          int b = pr.target;
          if (parent[a] != a || parent[b] != b || a == b) continue;
          if (used[a] || used[b]) continue;
          if ((int64_t)weight[a] + weight[b] > c_max) continue;
          int take = weight[a];
          parent[a] = b;
          weight[b] += take;
          used[a] = used[b] = 1;
          got_vertices += take;
          got_joins++;
        }
      }
    }
    int pack[2] = {got_vertices, got_joins};
    MPI_Bcast(parent.data(), n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(weight.data(), n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(pack, 2, MPI_INT, 0, MPI_COMM_WORLD);
    moved += pack[0];
    rated += pack[1];
    if (pack[1] == 0) break;
  }
  info.rated_merges = rated;
  info.fallback_merges = 0;
  return contract_parents(std::move(g), std::move(parent), std::move(weight), seam_net, info);
}

DistGraph coarsen_once(const DistGraph& src, const RunOpts& opt, CoarsenInfo& info) {
  DistGraph g = src;
  info = CoarsenInfo();
  info.coarse_of.assign(g.n, 0);
  if (g.n <= 1) {
    info.ncoarse = g.n;
    return g;
  }
  const int rank = g.rank;
  const int nr = g.nranks;
  const bool lsh = opt.coarsen == "lsh";
  const bool ldh = opt.coarsen == "ldh";
  const bool do_match = opt.coarsen == "match";
  const bool do_agg = opt.coarsen == "agg";
  const bool do_lp = opt.coarsen == "lp";
  const bool seeded_tie = do_match;
  int c_max = c_max_of(total_weight(g));
  if (opt.cmax_mode == "level" || do_match || do_agg || do_lp)
    c_max = level_cap_of(g, std::max(1, opt.core));

  std::vector<uint64_t> hash(g.n, 0);
  if (lsh) {
    for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
      uint64_t h = ~0ull;
      bool any = false;
      for (int e : g.inc[v - g.v0[rank]]) {
        if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
        any = true;
        h = std::min(h, mix_net(e, opt.seed));
      }
      hash[v] = any ? h : mix_net(v + 17, opt.seed);
    }
    MPI_Allreduce(MPI_IN_PLACE, hash.data(), g.n, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
  }

  std::vector<char> seam_net(std::max(1, g.nnets), 0);
  if (opt.seam != "full") {
    std::vector<int> local_cols(g.nnets, 0);
    auto mark = [&](int e, const std::vector<int>& pins) {
      int cols = 0;
      for (int v : pins)
        if (v >= 0 && v < g.n) cols |= 1 << (block_owner(g, v) & 1);
      local_cols[e] |= cols;
    };
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) mark(g.owned_ids[i], g.owned_pins[i]);
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) mark(g.hub_ids[i], g.hub_pins[i]);
    std::vector<int> all_cols(g.nnets, 0);
    if (g.nnets > 0)
      MPI_Allreduce(local_cols.data(), all_cols.data(), g.nnets, MPI_INT, MPI_BOR,
                    MPI_COMM_WORLD);
    for (int e = 0; e < g.nnets; ++e)
      if (all_cols[e] == 3) seam_net[e] = 1;
  }

  // Ship each small pin list to the ranks that own one of its pins.
  std::vector<std::vector<int>> ship(nr);
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (g.net_size[e] < 2 || g.net_size[e] > g.hub_cap) continue;
    std::vector<char> seen(nr, 0);
    for (int v : g.owned_pins[i]) {
      if (v < 0 || v >= g.n) continue;
      int d = block_owner(g, v);
      if (d == rank || seen[d]) continue;
      seen[d] = 1;
    }
    for (int d = 0; d < nr; ++d) {
      if (!seen[d]) continue;
      ship[d].push_back(e);
      ship[d].push_back((int)g.owned_pins[i].size());
      ship[d].insert(ship[d].end(), g.owned_pins[i].begin(), g.owned_pins[i].end());
    }
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  auto pins = small_lists(g);
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i < buf.size();) {
      int e = buf[i++];
      int len = buf[i++];
      if (i + (size_t)len > buf.size()) break;
      if (!pins.count(e)) pins[e].assign(buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
      i += len;
    }
  }

  std::vector<int> loc_min(g.nnets, INT_MAX), loc_sec(g.nnets, INT_MAX);
  bool any_hub = false;
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    any_hub = true;
    int e = g.hub_ids[i];
    for (int v : g.hub_pins[i]) {
      if (v < loc_min[e]) {
        loc_sec[e] = loc_min[e];
        loc_min[e] = v;
      } else if (v < loc_sec[e] && v != loc_min[e]) loc_sec[e] = v;
    }
  }
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (g.net_size[e] <= g.hub_cap) continue;
    any_hub = true;
    for (int v : g.owned_pins[i]) {
      if (v < loc_min[e]) {
        loc_sec[e] = loc_min[e];
        loc_min[e] = v;
      } else if (v < loc_sec[e] && v != loc_min[e]) loc_sec[e] = v;
    }
  }
  int hub_flag = any_hub ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &hub_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  std::vector<int> glob_min(g.nnets, INT_MAX), glob_sec(g.nnets, INT_MAX);
  if (hub_flag && g.nnets > 0) {
    MPI_Allreduce(loc_min.data(), glob_min.data(), g.nnets, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    std::vector<int> sec_send(g.nnets, INT_MAX);
    for (int e = 0; e < g.nnets; ++e) {
      int a = loc_min[e], b = loc_sec[e];
      if (a == glob_min[e]) a = INT_MAX;
      if (b == glob_min[e]) b = INT_MAX;
      sec_send[e] = std::min(a, b);
    }
    MPI_Allreduce(sec_send.data(), glob_sec.data(), g.nnets, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  }

  std::vector<int> seeded_best, seeded_second;
  if (opt.scale_hubs || do_match || do_agg || do_lp)
    seeded_hub_pick(g, opt.seed, seeded_best, seeded_second);
  if (do_agg || do_lp)
    return cluster_rounds(std::move(g), opt, info, c_max, pins, seam_net, do_lp, seeded_best);

  std::vector<char> isolate(g.n, 0), seam_v(g.n, 0);
  std::vector<Proposal> mine;
  int64_t seam_pins_local = 0;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    int best_net = -1;
    int64_t best_add = -1;
    bool any_small = false;
    bool on_seam = false;
    int best_hub = -1;
    int64_t best_hub_add = -1;
    for (int e : g.inc[li]) {
      if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
      if (e < (int)seam_net.size() && seam_net[e]) on_seam = true;
      int64_t add = net_add(g.net_size[e], g.net_w[e]);
      if (g.net_size[e] <= g.hub_cap) {
        any_small = true;
        if (add > best_add || (add == best_add && (best_net < 0 || e < best_net))) {
          best_add = add;
          best_net = e;
        }
      } else if (add > best_hub_add || (add == best_hub_add && (best_hub < 0 || e < best_hub))) {
        best_hub_add = add;
        best_hub = e;
      }
    }
    if (!any_small && best_hub < 0) isolate[v] = 1;
    if (on_seam) seam_v[v] = 1;
    if (opt.seam == "seam" && !on_seam) continue;
    std::map<int, int64_t> acc;
    if (any_small) {
      for (int e : g.inc[li]) {
        if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > g.hub_cap) continue;
        if (ldh && e != best_net) continue;
        auto it = pins.find(e);
        if (it == pins.end()) continue;
        int64_t add = net_add(g.net_size[e], g.net_w[e]);
        for (int u : it->second) {
          if (u == v || u < 0 || u >= g.n) continue;
          acc[u] += add;
        }
      }
    }
    if (opt.scale_hubs && best_hub >= 0 && best_hub < (int)seeded_best.size()) {
      int u = seeded_best[best_hub];
      int u2 = best_hub < (int)seeded_second.size() ? seeded_second[best_hub] : INT_MAX;
      if (u == v) u = u2;
      if (u != INT_MAX && u >= 0 && u < g.n && u != v) acc[u] += best_hub_add;
    }
    int target = -1, tw = 0;
    int64_t ts = 0;
    bool any = false;
    int my_col = block_owner(g, v) & 1;
    for (auto& kv : acc) {
      int u = kv.first;
      if (lsh && hash[u] != hash[v]) continue;
      if (opt.seam == "column" && (block_owner(g, u) & 1) != my_col) continue;
      int wu = g.vw[u];
      if ((int64_t)g.vw[v] + wu > c_max) continue;
      bool better;
      if (!seeded_tie) {
        better = !any || kv.second > ts ||
                 (kv.second == ts && (wu < tw || (wu == tw && u < target)));
      } else {
        uint64_t ku = mix_net(u, opt.seed);
        uint64_t kt = any ? mix_net(target, opt.seed) : ~0ull;
        better = !any || kv.second > ts || (kv.second == ts && ku < kt);
      }
      if (better) {
        any = true;
        target = u;
        ts = kv.second;
        tw = wu;
      }
    }
    if (!any && !any_small && best_hub >= 0) {
      int u = glob_min[best_hub];
      int u2 = glob_sec[best_hub];
      if ((opt.scale_hubs || seeded_tie) && best_hub < (int)seeded_best.size()) {
        u = seeded_best[best_hub];
        u2 = best_hub < (int)seeded_second.size() ? seeded_second[best_hub] : INT_MAX;
      }
      if (u == v) u = u2;
      if (u != INT_MAX && u != v && (int64_t)g.vw[v] + g.vw[u] <= c_max) {
        if (!(lsh && hash[u] != hash[v]) &&
            !(opt.seam == "column" && (block_owner(g, u) & 1) != my_col)) {
          any = true;
          target = u;
          ts = best_hub_add;
        }
      }
    }
    if (any) mine.push_back({v, target, ts, g.vw[v]});
    (void)seam_pins_local;
  }

  std::vector<Proposal> props = gather_proposals(g, mine);

  {
    std::vector<int> iso(g.n), sm(g.n), iso_o(g.n), sm_o(g.n);
    for (int v = 0; v < g.n; ++v) {
      iso[v] = isolate[v] ? 1 : 0;
      sm[v] = seam_v[v] ? 1 : 0;
    }
    MPI_Allreduce(iso.data(), iso_o.data(), g.n, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (opt.seam != "full")
      MPI_Allreduce(sm.data(), sm_o.data(), g.n, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    for (int v = 0; v < g.n; ++v) {
      isolate[v] = (char)iso_o[v];
      if (opt.seam != "full") seam_v[v] = (char)sm_o[v];
    }
  }

  int merge_limit = 0;
  if (opt.merge_frac > 0 && !do_match) {
    int n_conn = connected_count(g);
    merge_limit = std::max(1, (int)std::ceil(opt.merge_frac * (double)n_conn));
  }

  std::vector<int> parent(g.n), weight(g.n);
  for (int v = 0; v < g.n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, g.vw[v]);
  }
  if (do_match) {
    int rated = 0;
    if (rank == 0) greedy_pairs(g.n, g.vw, parent, weight, props, c_max, opt.seed, rated);
    MPI_Bcast(parent.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(weight.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&rated, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int singletons = 0;
    for (int v = 0; v < g.n; ++v)
      if (parent[v] == v && weight[v] == std::max(1, g.vw[v])) singletons++;
    int hop = singletons * 5 > g.n * 4 ? 1 : 0;
    if (hop) {
      std::vector<char> single(g.n, 0);
      for (int v = 0; v < g.n; ++v)
        if (parent[v] == v && weight[v] == std::max(1, g.vw[v])) single[v] = 1;
      std::vector<Proposal> hop_props;
      for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
        std::vector<int> nbr;
        for (int e : g.inc[v - g.v0[rank]]) {
          if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > g.hub_cap) continue;
          auto it = pins.find(e);
          if (it == pins.end()) continue;
          for (int u : it->second)
            if (u != v && u >= 0 && u < g.n && single[u]) nbr.push_back(u);
        }
        std::sort(nbr.begin(), nbr.end());
        nbr.erase(std::unique(nbr.begin(), nbr.end()), nbr.end());
        std::sort(nbr.begin(), nbr.end(), [&](int a, int b) {
          return mix_net(a, opt.seed) < mix_net(b, opt.seed);
        });
        for (int i = 0; i + 1 < (int)nbr.size(); i += 2)
          hop_props.push_back({nbr[i], nbr[i + 1], 1, std::max(1, g.vw[nbr[i]])});
      }
      std::vector<Proposal> hop_all = gather_proposals(g, hop_props);
      int extra = 0;
      if (rank == 0) greedy_pairs(g.n, g.vw, parent, weight, hop_all, c_max, opt.seed, extra);
      MPI_Bcast(parent.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
      MPI_Bcast(weight.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
      MPI_Bcast(&extra, 1, MPI_INT, 0, MPI_COMM_WORLD);
      rated += extra;
    }
    info.rated_merges = rated;
    info.fallback_merges = 0;
  } else if (rank == 0) {
    std::vector<int> owner(g.n);
    for (int v = 0; v < g.n; ++v) owner[v] = block_owner(g, v);
    bool fb = opt.fallback && !do_match;
    Accepted acc = accept_all(g.n, g.vw, props, c_max, fb, opt.isolates, isolate, seam_v, hash,
                              owner, opt.seam, lsh, merge_limit);
    parent.swap(acc.parent);
    weight.swap(acc.weight);
    info.rated_merges = acc.rated_merges;
    info.fallback_merges = acc.fallback_merges;
  }
  if (!do_match) {
    MPI_Bcast(parent.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(weight.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
    int counts_m[2] = {info.rated_merges, info.fallback_merges};
    MPI_Bcast(counts_m, 2, MPI_INT, 0, MPI_COMM_WORLD);
    info.rated_merges = counts_m[0];
    info.fallback_merges = counts_m[1];
  }
  return contract_parents(std::move(g), std::move(parent), std::move(weight), seam_net, info);
}

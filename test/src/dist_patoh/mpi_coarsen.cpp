#include "mpi_coarsen.hpp"
#include "mpi_cuda_kernels.hpp"
#include "mpi_spectral.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <utility>

namespace {

constexpr int64_t kUnit = 1000000000LL;

int64_t net_add(int esz, int w) {
  if (esz < 2 || w <= 0) return 0;
  return (int64_t)w * kUnit / (esz - 1);
}

int64_t eff_net_add(int e, int esz, int w, const std::vector<double>& eff_mult) {
  int64_t base = net_add(esz, w);
  if (base <= 0 || e < 0 || e >= (int)eff_mult.size()) return base;
  double m = eff_mult[e];
  if (m == 1.0) return base;
  return std::max<int64_t>(1, (int64_t)std::llround((double)base * m));
}

bool same_part(const DistGraph& g, const RunOpts& opt, int u, int v) {
  const bool check_part = opt.preserve_part && (int)g.part.size() == g.n;
  const bool check_comm = opt.louvain_comm && opt.louvain_penalty <= 0.0 && (int)g.comm_id.size() == g.n;
  if (!check_part && !check_comm) return true;
  if (u < 0 || u >= g.n || v < 0 || v >= g.n) return false;
  if (check_part && g.part[u] != g.part[v]) return false;
  if (check_comm && g.comm_id[u] != g.comm_id[v]) return false;
  return true;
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

// Reusable sparse accumulator. A std::map per vertex is allocation-bound and
// dominated the agglomerative pass on million-vertex graphs. Allocated lazily
// on first CPU vertex score so GPU-handled levels pay 0 bytes for TouchAcc.
struct TouchAcc {
  int n_cap = 0;
  std::vector<int64_t> acc;
  std::vector<int> mark;
  std::vector<int> touched;
  int gen = 0;
  explicit TouchAcc(int n) : n_cap(std::max(0, n)) {}
  void begin() {
    if ((int)acc.size() < n_cap) {
      acc.assign((size_t)n_cap, 0);
      mark.assign((size_t)n_cap, -1);
    }
    if (++gen == INT_MAX) {
      std::fill(mark.begin(), mark.end(), -1);
      gen = 1;
    }
    touched.clear();
  }
  void add(int u, int64_t w) {
    if (u < 0 || u >= (int)acc.size()) return;
    if (mark[(size_t)u] != gen) {
      mark[(size_t)u] = gen;
      acc[(size_t)u] = 0;
      touched.push_back(u);
    }
    acc[(size_t)u] += w;
  }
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

Accepted accept_all(const DistGraph& g, const RunOpts& opt, int n, const std::vector<int>& vw,
                    const std::vector<Proposal>& props, int c_max, bool do_fallback,
                    bool do_isolates, const std::vector<char>& isolate,
                    const std::vector<char>& seam_v, const std::vector<uint64_t>& hash,
                    const std::vector<int>& owner, const std::string& seam, bool lsh,
                    int merge_limit) {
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
    if (!same_part(g, opt, pr.v, pr.target)) continue;
    if (find_root(a.parent, pr.v) != pr.v) continue;
    int rt = find_root(a.parent, pr.target);
    if (rt == pr.v || !same_part(g, opt, pr.v, rt)) continue;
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
    if (opt.preserve_part && (int)g.part.size() == n) {
      std::stable_sort(left.begin(), left.end(), [&](int x, int y) { return g.part[x] < g.part[y]; });
    }
    for (int i = 0; i + 1 < (int)left.size(); i += 2) {
      int x = left[i], y = left[i + 1];
      if (!same_part(g, opt, x, y)) continue;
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
      if (cur < 0 || !same_part(g, opt, cur, v) || (int64_t)a.weight[cur] + a.weight[v] > c_max)
        cur = v;
      else {
        a.parent[v] = cur;
        a.weight[cur] += a.weight[v];
      }
    }
  }
  return a;
}

struct SmallPins {
  // Dense O(n_loc) or O(nnets) index table: >=0 owned_pins index, -1 absent, <=-2 -(off+2) in recv_arena.
  bool use_loc = false;
  int max_id = 0;
  std::vector<int> slot;
  std::vector<int> recv_arena;

  void init(const DistGraph& g) {
    use_loc = g.loc_meta.active;
    max_id = use_loc ? g.loc_meta.n_loc : g.nnets;
    slot.assign(std::max(0, max_id), -1);
    recv_arena.clear();
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
      int id = use_loc ? i : g.owned_ids[i];
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= max_id || sz < 2 || sz > g.tau_net) continue;
      slot[id] = i;
    }
  }
  bool has(int id) const {
    return id >= 0 && id < (int)slot.size() && slot[id] != -1;
  }
  void add_recv(const DistGraph& g, int e, const int* p, int len) {
    int id = use_loc ? g.loc_meta.find_loc(e) : e;
    if (id < 0 || id >= (int)slot.size() || slot[id] != -1) return;
    int off = (int)recv_arena.size();
    slot[id] = -(off + 2);
    recv_arena.push_back(len);
    recv_arena.insert(recv_arena.end(), p, p + len);
  }
  void span(const DistGraph& g, int id, const int*& b, const int*& ed) const {
    int s = slot[id];
    if (s >= 0) {
      auto sp = g.owned_span(s);
      b = sp.begin();
      ed = sp.end();
    } else {
      int off = -(s + 2);
      int len = recv_arena[off];
      b = recv_arena.data() + off + 1;
      ed = b + len;
    }
  }
};

SmallPins small_lists(const DistGraph& g) {
  SmallPins pins;
  pins.init(g);
  return pins;
}

// Distributed sample cache for sharded hub nets (tau_net < net_size <= lp_hi).
// Every rank gathers up to K representative pins only for hub nets touched by
// its local vertices so coarsening can continue across distributed GPUs.
struct SampledHubPins {
  std::vector<int> map;
  std::vector<std::vector<int>> lists;

  bool active() const { return !lists.empty(); }
  bool has(int e) const {
    return e >= 0 && e < (int)map.size() && map[e] >= 0 && !lists[map[e]].empty();
  }
  size_t size_of(int e) const { return has(e) ? lists[map[e]].size() : 0; }
  void span(int e, const int*& b, const int*& ed) const {
    const auto& v = lists[map[e]];
    b = v.data();
    ed = b + v.size();
  }
};

SampledHubPins collect_sampled_hub_pins(DistGraph& g, int sample_k, int lp_hi) {
  SampledHubPins out;
  if (sample_k <= 0 || g.nnets <= 0 || g.n <= 0 || g.hub_ids.empty()) return out;
  const int loc = std::max(0, g.v0[g.rank + 1] - g.v0[g.rank]);
  std::vector<int> touched_map(g.nnets, -1);
  int num_touched = 0;
  for (int li = 0; li < loc && li < g.inc_verts(); ++li) {
    for (int e : g.inc_span(li)) {
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net || g.net_sz(e) > lp_hi) continue;
      if (touched_map[e] < 0) touched_map[e] = num_touched++;
    }
  }

  std::vector<int> loc_send;
  loc_send.reserve(g.hub_ids.size() * 4);
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net || g.net_sz(e) > lp_hi) continue;
    const auto& hp = g.hub_pins[i];
    if (hp.empty()) continue;
    int esz = std::max(1, g.net_sz(e));
    int k_loc = (int)(((int64_t)sample_k * (int64_t)hp.size() + esz - 1) / esz);
    k_loc = std::min<int>((int)hp.size(), std::max(1, k_loc));
    loc_send.push_back(e);
    loc_send.push_back(k_loc);
    for (int j = 0; j < k_loc; ++j) {
      size_t idx = (size_t)(((int64_t)j * (int64_t)hp.size()) / k_loc);
      loc_send.push_back(hp[idx]);
    }
  }

  std::vector<int> all;
  allgatherv_ints(g, loc_send, all, true);
  std::vector<int>().swap(loc_send);
  if (num_touched <= 0) return out;

  out.map = std::move(touched_map);
  out.lists.resize((size_t)num_touched);
  for (size_t i = 0; i + 1 < all.size();) {
    int e = all[i++];
    int len = all[i++];
    if (len < 0 || i + (size_t)len > all.size()) break;
    int tidx = (e >= 0 && e < g.nnets) ? out.map[e] : -1;
    if (tidx >= 0 && len > 0) {
      auto& dst = out.lists[(size_t)tidx];
      dst.insert(dst.end(), all.begin() + (ptrdiff_t)i, all.begin() + (ptrdiff_t)i + len);
    }
    i += (size_t)len;
  }
  std::vector<int>().swap(all);

  for (auto& v : out.lists) {
    if (v.size() <= 1) continue;
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if ((int)v.size() > sample_k) {
      std::vector<int> sub((size_t)sample_k);
      for (int j = 0; j < sample_k; ++j) {
        size_t idx = (size_t)(((int64_t)j * (int64_t)v.size()) / sample_k);
        sub[(size_t)j] = v[idx];
      }
      v.swap(sub);
    }
  }
  return out;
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

std::vector<std::pair<int, int>> allgatherv_pairs(
    DistGraph& g, const std::vector<std::pair<int, int>>& local_pairs) {
  std::vector<int> flat(local_pairs.size() * 2);
  for (size_t i = 0; i < local_pairs.size(); ++i) {
    flat[2 * i] = local_pairs[i].first;
    flat[2 * i + 1] = local_pairs[i].second;
  }
  std::vector<int> all;
  allgatherv_ints(g, flat, all, true);
  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(all.size() / 2);
  for (size_t i = 0; i + 1 < all.size(); i += 2) pairs.push_back({all[i], all[i + 1]});
  return pairs;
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
  std::vector<int> all;
  allgatherv_ints(g, flat, all, true);
  g.ints_sent += (int)flat.size();
  int total = (int)all.size();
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

void greedy_pairs(const DistGraph& g, const RunOpts& opt, int n, const std::vector<int>& vw,
                  std::vector<int>& parent, std::vector<int>& weight, std::vector<Proposal> props,
                  int c_max, uint64_t seed, int& rated) {
  std::sort(props.begin(), props.end(), [&](const Proposal& x, const Proposal& y) {
    if (x.score != y.score) return x.score > y.score;
    return mix_net(x.v, seed) < mix_net(y.v, seed);
  });
  for (const Proposal& pr : props) {
    if (pr.v < 0 || pr.target < 0 || pr.v >= n || pr.target >= n || pr.v == pr.target) continue;
    if (!same_part(g, opt, pr.v, pr.target)) continue;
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
  auto scan = [&](const std::vector<int>& ids, const IntSpan* spans,
                  const std::vector<std::vector<int>>* vecs) {
    for (int i = 0; i < (int)ids.size(); ++i) {
      int e = ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
      if (spans) {
        for (int v : spans[i]) consider(e, v);
      } else {
        for (int v : (*vecs)[i]) consider(e, v);
      }
    }
  };
  (void)scan;
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
    for (int v : g.hub_pins[i]) consider(e, v);
  }
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
    for (int v : g.owned_span(i)) consider(e, v);
  }
  if (g.nnets <= 0) {
    best.clear();
    second.clear();
    return;
  }
  MPI_Allreduce(loc.data(), glob.data(), g.nnets, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g.comm);
  std::vector<int> send(g.nnets, INT_MAX), out(g.nnets, INT_MAX);
  for (int e = 0; e < g.nnets; ++e)
    if (loc[e] == glob[e]) send[e] = loc_v[e];
  MPI_Allreduce(send.data(), out.data(), g.nnets, MPI_INT, MPI_MIN, g.comm);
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
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
    for (int v : g.owned_span(i)) consider2(e, v);
  }
  MPI_Allreduce(loc.data(), glob.data(), g.nnets, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g.comm);
  std::fill(send.begin(), send.end(), INT_MAX);
  for (int e = 0; e < g.nnets; ++e)
    if (loc[e] == glob[e] && loc_v[e] != INT_MAX) send[e] = loc_v[e];
  second.assign(g.nnets, INT_MAX);
  MPI_Allreduce(send.data(), second.data(), g.nnets, MPI_INT, MPI_MIN, g.comm);
}

}  // namespace

// Global K anchors per hub, agreed by all ranks through K min-reductions.
// This is the cheap version of "net owner picks anchors": every rank computes
// its local minimum and MPI_MIN makes the global choice identical everywhere.
void seeded_hub_anchors(const DistGraph& g, uint64_t seed, int K,
                        std::vector<int>& anchors) {
  anchors.clear();
  if (g.nnets <= 0 || K <= 0) return;
  anchors.assign((size_t)g.nnets * K, -1);
  for (int k = 0; k < K; ++k) {
    std::vector<uint64_t> loc((size_t)g.nnets, ~0ull), glob((size_t)g.nnets, ~0ull);
    std::vector<int> loc_id((size_t)g.nnets, INT_MAX);
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
      for (int v : g.hub_pins[i]) {
        if (v < 0 || v >= g.n) continue;
        bool used = false;
        for (int j = 0; j < k; ++j)
          if (anchors[(size_t)e * K + j] == v) { used = true; break; }
        if (used) continue;
        uint64_t key = mix_net(v, seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(k + 1)));
        if (key < loc[e] || (key == loc[e] && v < loc_id[e])) {
          loc[e] = key;
          loc_id[e] = v;
        }
      }
    }
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
      for (int v : g.owned_span(i)) {
        if (v < 0 || v >= g.n) continue;
        bool used = false;
        for (int j = 0; j < k; ++j)
          if (anchors[(size_t)e * K + j] == v) { used = true; break; }
        if (used) continue;
        uint64_t key = mix_net(v, seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(k + 1)));
        if (key < loc[e] || (key == loc[e] && v < loc_id[e])) {
          loc[e] = key;
          loc_id[e] = v;
        }
      }
    }
    MPI_Allreduce(loc.data(), glob.data(), g.nnets, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                  g.comm);
    std::vector<int> send((size_t)g.nnets, INT_MAX), out((size_t)g.nnets, INT_MAX);
    for (int e = 0; e < g.nnets; ++e)
      if (loc[e] == glob[e] && loc_id[e] != INT_MAX) send[e] = loc_id[e];
    MPI_Allreduce(send.data(), out.data(), g.nnets, MPI_INT, MPI_MIN, g.comm);
    for (int e = 0; e < g.nnets; ++e)
      if (out[e] != INT_MAX) anchors[(size_t)e * K + k] = out[e];
  }
}

std::vector<int> serial_heavy_coarse(const Hypergraph& h, int c_max, bool fallback,
                                     bool isolates, int tau_net) {
  int n = h.nverts;
  std::vector<std::map<int, int64_t>> score(n);
  std::vector<char> isolate(n, 1);
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz < 2 || esz > tau_net) continue;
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
  DistGraph empty_g;
  RunOpts empty_opt;
  Accepted acc = accept_all(empty_g, empty_opt, n, h.v_w, props, c_max, fallback, isolates,
                            isolate, seam_v, hash, owner, "full", false, 0);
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
                           const std::vector<char>& seam_net, CoarsenInfo& info,
                           bool build_inc = true, bool deg_owner = false, uint64_t seed = 1) {
  flatten_parent(parent);
  int n = g.n;
  int nr = g.nranks;
  std::vector<int> counts_root(nr, 0);
  int migrate = 0;
  int local_intra = 0, local_inter = 0;
  const int node_size = std::max(1, g.node_size);
  std::vector<int> root_owner;
  if (deg_owner && nr > 1) {
    // Distributed Jet Eq. 1 generalized to multi-vertex clusters via exact exponential racing:
    // for every cross-rank cluster r, P(owner(r) = p) = deg_p(r) / sum_q deg_q(r).
    std::vector<uint8_t> is_cross((size_t)n, 0);
    for (int v = 0; v < n; ++v) {
      int r = parent[v];
      if (block_owner(g, v) != block_owner(g, r)) is_cross[(size_t)r] = 1;
    }
    std::vector<int> cross_roots;
    std::vector<int> cross_idx((size_t)n, -1);
    for (int r = 0; r < n; ++r) {
      if (parent[r] == r && is_cross[(size_t)r]) {
        cross_idx[(size_t)r] = (int)cross_roots.size();
        cross_roots.push_back(r);
      }
    }
    root_owner.resize((size_t)n, 0);
    for (int r = 0; r < n; ++r) {
      if (parent[r] == r) root_owner[(size_t)r] = block_owner(g, r);
    }
    if (!cross_roots.empty()) {
      const int C = (int)cross_roots.size();
      std::vector<int64_t> loc_deg((size_t)C, 0);
      const int v_lo = g.v0[g.rank];
      const int v_hi = g.v0[g.rank + 1];
      for (int v = v_lo; v < v_hi; ++v) {
        int ci = cross_idx[(size_t)parent[v]];
        if (ci < 0) continue;
        int d = (v - v_lo < g.inc_verts()) ? (int)g.inc_span(v - v_lo).size() : 1;
        loc_deg[(size_t)ci] += std::max(1, d);
      }
      struct DblInt {
        double val;
        int rank;
      };
      std::vector<DblInt> loc_key((size_t)C), glob_key((size_t)C);
      for (int ci = 0; ci < C; ++ci) {
        if (loc_deg[(size_t)ci] <= 0) {
          loc_key[(size_t)ci] = {-1.0, g.rank};
        } else {
          uint64_t h = mix_net(cross_roots[(size_t)ci] ^ (g.rank * 0x9e3779b1), seed);
          double u = ((double)(h & 0xffffffffull) + 0.5) / 4294967296.0;
          loc_key[(size_t)ci] = {(double)loc_deg[(size_t)ci] / (-std::log(u)), g.rank};
        }
      }
      MPI_Allreduce(loc_key.data(), glob_key.data(), C, MPI_DOUBLE_INT, MPI_MAXLOC, g.comm);
      for (int ci = 0; ci < C; ++ci) {
        int own = glob_key[(size_t)ci].rank;
        if (own >= 0 && own < nr) root_owner[(size_t)cross_roots[(size_t)ci]] = own;
      }
    }
  }
  auto owner_of_root = [&](int r) -> int {
    return !root_owner.empty() ? root_owner[(size_t)r] : block_owner(g, r);
  };
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    int rv = block_owner(g, v);
    int rr = owner_of_root(r);
    if (r == v) counts_root[rr]++;
    if (rv != rr) migrate++;
    if (r != v) {
      if (rv / node_size == rr / node_size) local_intra++;
      else local_inter++;
    }
  }
  info.migrate = migrate;
  int intra_all = 0, inter_all = 0;
  MPI_Allreduce(&local_intra, &intra_all, 1, MPI_INT, MPI_SUM, g.comm);
  MPI_Allreduce(&local_inter, &inter_all, 1, MPI_INT, MPI_SUM, g.comm);
  info.intra_node_merges = intra_all;
  info.inter_node_merges = inter_all;
  note_clusters(parent, weight, info);
  std::vector<int> v0(nr + 1, 0);
  for (int r = 0; r < nr; ++r) v0[r + 1] = v0[r] + counts_root[r];
  info.ncoarse = v0[nr];
  std::vector<int> next = v0;
  std::vector<int> root_id(n, -1);
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    if (root_id[r] >= 0) continue;
    root_id[r] = next[owner_of_root(r)]++;
  }
  info.coarse_of.resize(n);
  for (int v = 0; v < n; ++v) info.coarse_of[v] = root_id[parent[v]];
  info.shrunk = info.ncoarse < n;
  int64_t seam_pins = 0, all_pins = global_pins(g);
  if (!seam_net.empty()) {
    if (g.net_dir.active) {
      int64_t loc_sp = 0;
      for (int e = g.rank; e < g.nnets; e += std::max(1, g.nranks))
        if (e < (int)seam_net.size() && seam_net[e] && g.net_sz(e) > 1) loc_sp += g.net_sz(e);
      MPI_Allreduce(&loc_sp, &seam_pins, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
    } else {
      for (int e = 0; e < g.nnets; ++e)
        if (e < (int)seam_net.size() && seam_net[e] && g.net_sz(e) > 1) seam_pins += g.net_sz(e);
    }
  }
  info.seam_frac = all_pins > 0 ? (double)seam_pins / (double)all_pins : 0;
  if (!info.shrunk) return g;
  std::vector<int> vw_new(info.ncoarse, 1);
  for (int v = 0; v < n; ++v) {
    int r = parent[v];
    if (r == v) vw_new[root_id[r]] = std::max(1, weight[r]);
  }
  // Free rebuildable incidence/ghost caches and transient parent/weight before remap allocates outputs.
  g.clear_inc_and_ghosts();
  std::vector<int>().swap(parent);
  std::vector<int>().swap(weight);
  std::vector<int>().swap(root_id);
  DistGraph out = remap_graph(g, info.coarse_of, info.ncoarse, v0, vw_new, build_inc);
  out.ints_sent = g.ints_sent;
  out.comm_ints = g.comm_ints;
  out.ghost_msgs = g.ghost_msgs;
  out.peak_bytes = std::max(g.peak_bytes, out.peak_bytes);
  return out;
}

int connected_count(const DistGraph& g) {
  int local = 0;
  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    for (int e : g.inc_span(v - g.v0[g.rank])) {
      if (e >= 0 && e < g.nnets && g.net_sz(e) >= 2) {
        local++;
        break;
      }
    }
  }
  int all = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_SUM, g.comm);
  return all;
}

// One owner-arbitrated pair round for agglomerative coarsening. Each source
// cluster sends its best proposal to the target owner; the target owner keeps
// one source; the source owner commits only if its own proposal points back.
// Accepted pairs are gathered (O(matches)) and applied deterministically.
int owner_pair_round(DistGraph& g, const RunOpts& opt,
                     const std::vector<Proposal>& mine, std::vector<int>& parent,
                     std::vector<int>& weight, int c_max, bool node_local,
                     int64_t score_lo, int64_t score_hi,
                     int& moved_w, int& joins, int pass_id = 0,
                     std::vector<int>* applied_mv = nullptr,
                     std::vector<int>* applied_jn = nullptr) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  const bool sink_role = opt.star_absorb && opt.star_sink_role;
  auto is_sink = [&](int v) -> bool {
    return ((mix_net(v, opt.seed + (uint64_t)pass_id * 0x9e3779b97f4a7c15ull) ^
             (uint64_t)pass_id) &
            1ull) == 0;
  };
  std::vector<int> my_target(n, -1);
  std::vector<int64_t> my_score(n, 0);
  std::vector<uint64_t> my_hash(n, ~0ull);
  for (const Proposal& pr : mine) {
    int s = pr.v;
    if (s < 0 || s >= n || pr.target < 0 || pr.target >= n) continue;
    if (parent[s] != s || s == pr.target) continue;
    if (sink_role && is_sink(s)) continue;
    if (pr.score < score_lo || pr.score > score_hi) continue;
    int ns = std::max(1, g.node_size);
    bool same_node = (rank / ns) == (block_owner(g, pr.target) / ns);
    if (node_local && !same_node) continue;
    int64_t sc = pr.score;
    if (opt.locality_boost > 0 && same_node)
      sc = sc * (1000 + opt.locality_boost) / 1000;
    uint64_t h = mix_net(pr.target, opt.seed);
    bool better = my_target[s] < 0 || sc > my_score[s] ||
                  (sc == my_score[s] && h < my_hash[s]) ||
                  (sc == my_score[s] && h == my_hash[s] && pr.target < my_target[s]);
    if (better) {
      my_target[s] = pr.target;
      my_score[s] = sc;
      my_hash[s] = h;
    }
  }

  std::vector<std::vector<int>> send(nr);
  for (int s = 0; s < n; ++s) {
    if (my_target[s] < 0) continue;
    int d = block_owner(g, my_target[s]);
    if (d < 0 || d >= nr) continue;
    send[d].push_back(s);
    send[d].push_back(my_target[s]);
    send[d].push_back((int)(my_score[s] & 0xffffffff));
    send[d].push_back((int)((uint64_t)my_score[s] >> 32));
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, send, recv);

  struct In {
    int src = -1;
    int64_t score = 0;
    uint64_t hash = ~0ull;
  };
  const int v_beg = g.v0[rank];
  const int loc = std::max(0, g.v0[rank + 1] - v_beg);
  std::vector<std::vector<int>> acc(nr);
  auto push_acc = [&](int s, int d) {
    int dest = block_owner(g, s);
    if (dest < 0 || dest >= nr) return;
    acc[dest].push_back(s);
    acc[dest].push_back(d);
  };

  if (opt.star_absorb) {
    std::vector<int> deg((size_t)loc, 0);
    for (int r = 0; r < nr; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 3 < buf.size(); i += 4) {
        int s = buf[i], d = buf[i + 1];
        if (s < 0 || s >= n || d < v_beg || d >= v_beg + loc) continue;
        if (parent[d] != d) continue;
        deg[(size_t)(d - v_beg)]++;
      }
    }
    std::vector<int> off((size_t)loc + 1, 0);
    for (int ld = 0; ld < loc; ++ld) off[(size_t)ld + 1] = off[(size_t)ld] + deg[(size_t)ld];
    std::vector<int> cur = off;
    std::vector<In> in_flat((size_t)off[loc]);
    for (int r = 0; r < nr; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 3 < buf.size(); i += 4) {
        int s = buf[i], d = buf[i + 1];
        if (s < 0 || s >= n || d < v_beg || d >= v_beg + loc) continue;
        if (parent[d] != d) continue;
        uint32_t lo = (uint32_t)buf[i + 2], hi = (uint32_t)buf[i + 3];
        int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
        in_flat[(size_t)cur[(size_t)(d - v_beg)]++] = In{s, sc, mix_net(s, opt.seed)};
      }
    }
    std::vector<std::vector<int>>().swap(recv);
    for (int ld = 0; ld < loc; ++ld) {
      int b = off[(size_t)ld], e = off[(size_t)ld + 1];
      if (b == e) continue;
      int d = v_beg + ld;
      std::sort(in_flat.begin() + b, in_flat.begin() + e, [](const In& x, const In& y) {
        if (x.score != y.score) return x.score > y.score;
        if (x.hash != y.hash) return x.hash < y.hash;
        return x.src < y.src;
      });
      // A target that still has an outgoing proposal must not both absorb
      // sources and move upward: its own target did not account for the
      // absorbed weight. Only a sink may absorb many sources.
      if (my_target[d] >= 0) {
        push_acc(in_flat[(size_t)b].src, d);
        continue;
      }
      int64_t cap_weight = weight[d];
      for (int idx = b; idx < e; ++idx) {
        const In& in = in_flat[(size_t)idx];
        if (parent[in.src] != in.src) continue;
        if (cap_weight + weight[in.src] > c_max) continue;
        push_acc(in.src, d);
        cap_weight += weight[in.src];
      }
    }
  } else {
    std::vector<uint8_t> has_best((size_t)loc, 0);
    std::vector<In> best_in((size_t)loc);
    for (int r = 0; r < nr; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 3 < buf.size(); i += 4) {
        int s = buf[i], d = buf[i + 1];
        uint32_t lo = (uint32_t)buf[i + 2], hi = (uint32_t)buf[i + 3];
        int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
        if (s < 0 || s >= n || d < v_beg || d >= v_beg + loc) continue;
        if (parent[d] != d) continue;
        int ld = d - v_beg;
        uint64_t h = mix_net(s, opt.seed);
        bool better = !has_best[(size_t)ld] || sc > best_in[(size_t)ld].score ||
                      (sc == best_in[(size_t)ld].score && h < best_in[(size_t)ld].hash) ||
                      (sc == best_in[(size_t)ld].score && h == best_in[(size_t)ld].hash &&
                       s < best_in[(size_t)ld].src);
        if (better) {
          has_best[(size_t)ld] = 1;
          best_in[(size_t)ld] = In{s, sc, h};
        }
      }
    }
    std::vector<std::vector<int>>().swap(recv);
    for (int ld = 0; ld < loc; ++ld) {
      if (has_best[(size_t)ld]) push_acc(best_in[(size_t)ld].src, v_beg + ld);
    }
  }
  std::vector<std::vector<int>> acc_recv;
  alltoallv_ints(g, acc, acc_recv);
  std::vector<std::vector<int>>().swap(acc);

  std::vector<std::pair<int, int>> local_pairs;
  for (int r = 0; r < nr; ++r) {
    const auto& buf = acc_recv[r];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int s = buf[i], d = buf[i + 1];
      if (s < 0 || s >= n || d < 0 || d >= n) continue;
      if (my_target[s] != d || parent[s] != s) continue;
      local_pairs.push_back({s, d});
    }
  }
  std::vector<std::vector<int>>().swap(acc_recv);

  std::vector<std::pair<int, int>> pairs = allgatherv_pairs(g, local_pairs);
  struct SortPair {
    uint64_t key;
    int first;
    int second;
  };
  std::vector<SortPair> spairs(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    spairs[i] = SortPair{mix_net(pairs[i].first, opt.seed), pairs[i].first, pairs[i].second};
  }
  std::sort(spairs.begin(), spairs.end(), [](const SortPair& a, const SortPair& b) {
    if (a.key != b.key) return a.key < b.key;
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });
  for (size_t i = 0; i < spairs.size(); ++i) pairs[i] = {spairs[i].first, spairs[i].second};
  moved_w = 0;
  joins = 0;
  for (const auto& e : pairs) {
    int a = find_root(parent, e.first);
    int b = find_root(parent, e.second);
    if (a == b) continue;
    if ((int64_t)weight[a] + weight[b] > c_max) continue;
    uint64_t ka = mix_net(a, opt.seed), kb = mix_net(b, opt.seed);
    int keep = (ka < kb || (ka == kb && a < b)) ? a : b;
    int move = keep == a ? b : a;
    int wm = weight[move];
    parent[move] = keep;
    weight[keep] += wm;
    moved_w += wm;
    joins++;
    if (applied_mv && applied_jn) {
      applied_mv->push_back(move);
      applied_jn->push_back(keep);
    }
  }
  flatten_parent(parent);
  return joins;
}

// Star absorption with owner-side arbitration. The target owner is the only
// authority that can accept sources, so a popular target can absorb many
// incoming vertices in one round. To keep the graph acyclic:
//   * a target with no outgoing proposal is a Center;
//   * a target whose best incoming score beats its own outgoing score is a
//     Center (ties broken by hash);
//   * every other target is a Mover and rejects incoming proposals.
// A Center never moves in the same round, so no chains or cycles can form.
int owner_star_round(DistGraph& g, const RunOpts& opt,
                     const std::vector<Proposal>& mine, std::vector<int>& parent,
                     std::vector<int>& weight, int c_max, bool node_local,
                     int& moved_w, int& joins) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  std::vector<int> my_target(n, -1);
  std::vector<int64_t> my_score(n, 0);
  std::vector<uint64_t> my_hash(n, ~0ull);
  for (const Proposal& pr : mine) {
    int s = pr.v;
    if (s < 0 || s >= n || pr.target < 0 || pr.target >= n) continue;
    if (parent[s] != s || s == pr.target) continue;
    int ns = std::max(1, g.node_size);
    bool same_node = (rank / ns) == (block_owner(g, pr.target) / ns);
    if (node_local && !same_node) continue;
    int64_t sc = pr.score;
    if (opt.locality_boost > 0 && same_node)
      sc = sc * (1000 + opt.locality_boost) / 1000;
    uint64_t h = mix_net(pr.target, opt.seed);
    bool better = my_target[s] < 0 || sc > my_score[s] ||
                  (sc == my_score[s] && h < my_hash[s]) ||
                  (sc == my_score[s] && h == my_hash[s] && pr.target < my_target[s]);
    if (better) {
      my_target[s] = pr.target;
      my_score[s] = sc;
      my_hash[s] = h;
    }
  }

  std::vector<std::vector<int>> send(nr);
  for (int s = 0; s < n; ++s) {
    if (my_target[s] < 0) continue;
    int d = block_owner(g, my_target[s]);
    if (d < 0 || d >= nr) continue;
    send[d].push_back(s);
    send[d].push_back(my_target[s]);
    send[d].push_back((int)(my_score[s] & 0xffffffff));
    send[d].push_back((int)((uint64_t)my_score[s] >> 32));
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, send, recv);

  struct In {
    int src = -1;
    int64_t score = 0;
    uint64_t hash = ~0ull;
  };
  std::unordered_map<int, std::vector<In>> inc;
  inc.reserve(recv.size() * 2 + 1);
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 3 < buf.size(); i += 4) {
      int s = buf[i], d = buf[i + 1];
      uint32_t lo = (uint32_t)buf[i + 2], hi = (uint32_t)buf[i + 3];
      int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
      if (s < 0 || s >= n || d < 0 || d >= n) continue;
      if (parent[d] != d) continue;
      inc[d].push_back(In{s, sc, mix_net(s, opt.seed)});
    }
  }

  std::vector<std::vector<int>> acc(nr);
  for (auto& kv : inc) {
    int d = kv.first;
    auto& v = kv.second;
    if (v.empty()) continue;
    std::sort(v.begin(), v.end(), [](const In& a, const In& b) {
      if (a.score != b.score) return a.score > b.score;
      if (a.hash != b.hash) return a.hash < b.hash;
      return a.src < b.src;
    });
    // Only a sink can absorb. A vertex that still has an outgoing proposal
    // must not both absorb sources and move upward, otherwise its target would
    // not have accounted for the absorbed weight.
    if (my_target[d] >= 0) continue;
    int64_t cap_weight = weight[d];
    for (const In& in : v) {
      if (parent[in.src] != in.src) continue;
      if (cap_weight + weight[in.src] > c_max) continue;
      int dest = block_owner(g, in.src);
      if (dest < 0 || dest >= nr) continue;
      acc[dest].push_back(in.src);
      acc[dest].push_back(d);
      acc[dest].push_back((int)(in.score & 0xffffffff));
      acc[dest].push_back((int)((uint64_t)in.score >> 32));
      cap_weight += weight[in.src];
    }
  }
  std::vector<std::vector<int>> acc_recv;
  alltoallv_ints(g, acc, acc_recv);

  std::vector<std::pair<int, int>> local_pairs;
  for (int r = 0; r < nr; ++r) {
    const auto& buf = acc_recv[r];
    for (size_t i = 0; i + 3 < buf.size(); i += 4) {
      int s = buf[i], d = buf[i + 1];
      uint32_t lo = (uint32_t)buf[i + 2], hi = (uint32_t)buf[i + 3];
      int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
      (void)sc;
      if (s < 0 || s >= n || d < 0 || d >= n) continue;
      if (my_target[s] != d || parent[s] != s) continue;
      local_pairs.push_back({s, d});
    }
  }

  // Scores are not gathered; capacity was already enforced by the target
  // owner. Sort by center then id for a deterministic commit.
  std::vector<std::pair<int, int>> pairs = allgatherv_pairs(g, local_pairs);
  std::sort(pairs.begin(), pairs.end(), [&](const std::pair<int, int>& a,
                                            const std::pair<int, int>& b) {
    if (a.second != b.second) return a.second < b.second;
    uint64_t ka = mix_net(a.first, opt.seed), kb = mix_net(b.first, opt.seed);
    if (ka != kb) return ka < kb;
    return a.first < b.first;
  });
  moved_w = 0;
  joins = 0;
  for (const auto& e : pairs) {
    int a = find_root(parent, e.first);
    int b = find_root(parent, e.second);
    if (a == b) continue;
    if ((int64_t)weight[b] + weight[a] > c_max) continue;
    int wm = weight[a];
    parent[a] = b;
    weight[b] += wm;
    moved_w += wm;
    joins++;
  }
  flatten_parent(parent);
  return joins;
}

// Score-bucketed owner round. A single owner round has no global score order:
// a target owner sees only its own incoming proposals. Processing a few global
// score buckets, high to low, recovers most of the central greedy order with
// B point-to-point rounds instead of one rank-0 sort.
int owner_bucket_round(DistGraph& g, const RunOpts& opt,
                       const std::vector<Proposal>& mine, std::vector<int>& parent,
                       std::vector<int>& weight, int c_max, bool node_local,
                       int buckets, int& moved_w, int& joins, int pass_id = 0) {
  int64_t local_max = 0;
  for (const Proposal& pr : mine)
    if (pr.score > local_max) local_max = pr.score;
  int64_t max_score = 0;
  MPI_Allreduce(&local_max, &max_score, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  if (buckets <= 1 || max_score <= 0) {
    moved_w = 0;
    joins = 0;
    return owner_pair_round(g, opt, mine, parent, weight, c_max, node_local,
                            LLONG_MIN, LLONG_MAX, moved_w, joins, pass_id);
  }
  int64_t width = (max_score + buckets - 1) / buckets;
  if (width < 1) width = 1;
  moved_w = 0;
  joins = 0;
  for (int b = buckets - 1; b >= 0; --b) {
    int64_t lo = (int64_t)b * width;
    int64_t hi = (b == buckets - 1) ? INT64_MAX : (int64_t)(b + 1) * width - 1;
    int mv = 0, jn = 0;
    owner_pair_round(g, opt, mine, parent, weight, c_max, node_local, lo, hi, mv, jn, pass_id);
    moved_w += mv;
    joins += jn;
  }
  return joins;
}

// Safety net for agglomerative coarsening on power-law graphs. Vertices that
// touch only hub nets never emit a proposal, so a pure proposal loop can stall
// far above V_core. Pair the remaining roots in global id order, respecting
// c_max, and apply the pairs identically on every rank. This is cut-neutral
// for true isolates and is the same arbitrary packing the heavy fallback uses
// for hub-only vertices.
int pack_remaining_roots(DistGraph& g, const RunOpts& opt, std::vector<int>& parent,
                         std::vector<int>& weight, int c_max, int stop_at,
                         const std::vector<char>& packable) {
  const int rank = g.rank;
  std::vector<int> ids, ws;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    if (find_root(parent, v) != v) continue;
    if ((int)packable.size() == g.n && !packable[v]) continue;
    ids.push_back(v);
    ws.push_back(weight[v]);
  }
  int local_pack = (int)ids.size();
  int total_pack = 0;
  MPI_Allreduce(&local_pack, &total_pack, 1, MPI_INT, MPI_SUM, g.comm);
  if (total_pack <= stop_at) return 0;
  std::vector<int> all_ids, all_w;
  allgatherv_ints(g, ids, all_ids, true);
  allgatherv_ints(g, ws, all_w, true);
  std::vector<std::pair<int, int>> roots;
  roots.reserve(all_ids.size());
  for (size_t i = 0; i < all_ids.size(); ++i)
    roots.push_back({all_ids[i], i < all_w.size() ? all_w[i] : 1});
  std::sort(roots.begin(), roots.end());
  if (opt.louvain_comm && (int)g.comm_id.size() == g.n) {
    std::stable_sort(roots.begin(), roots.end(), [&](const std::pair<int, int>& x,
                                                      const std::pair<int, int>& y) {
      return g.comm_id[x.first] < g.comm_id[y.first];
    });
  }
  if (opt.preserve_part && (int)g.part.size() == g.n) {
    std::stable_sort(roots.begin(), roots.end(), [&](const std::pair<int, int>& x,
                                                      const std::pair<int, int>& y) {
      return g.part[x.first] < g.part[y.first];
    });
  }
  const bool comm_active =
      opt.louvain_comm && opt.louvain_penalty <= 0.0 && (int)g.comm_id.size() == g.n;
  std::vector<int> accw(roots.size(), 0);
  for (size_t i = 0; i < roots.size(); ++i) accw[i] = roots[i].second;
  std::vector<std::pair<int, int>> pairs;
  int cur = -1;
  for (int i = 0; i < (int)roots.size(); ++i) {
    if ((int)roots.size() - (int)pairs.size() <= stop_at) break;
    if (cur < 0 || !same_part(g, opt, roots[cur].first, roots[i].first) ||
        (comm_active && g.comm_id[roots[cur].first] != g.comm_id[roots[i].first]) ||
        (int64_t)accw[cur] + accw[i] > c_max)
      cur = i;
    else {
      pairs.push_back({roots[i].first, roots[cur].first});
      accw[cur] += accw[i];
    }
  }
  std::sort(pairs.begin(), pairs.end(), [&](const std::pair<int, int>& a,
                                            const std::pair<int, int>& b) {
    uint64_t ka = mix_net(a.first, opt.seed), kb = mix_net(b.first, opt.seed);
    if (ka != kb) return ka < kb;
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });
  int applied = 0;
  for (const auto& e : pairs) {
    int a = find_root(parent, e.first);
    int b = find_root(parent, e.second);
    if (a == b || !same_part(g, opt, a, b)) continue;
    if ((int64_t)weight[a] + weight[b] > c_max) continue;
    uint64_t ka = mix_net(a, opt.seed), kb = mix_net(b, opt.seed);
    int keep = (ka < kb || (ka == kb && a < b)) ? a : b;
    int move = keep == a ? b : a;
    parent[move] = keep;
    weight[keep] += weight[move];
    applied++;
  }
  flatten_parent(parent);
  return applied;
}

// Distributed 2-hop sibling & degree-1 hub-leaf pairing:
// Resolves pin-degree hubs (star spokes) and giant net-size hubs in O(log n) rounds
// without hitting c_max stalls on a single hub vertex.
int apply_twohop_dist(DistGraph& g, const RunOpts& opt, int c_max,
                      std::vector<int>& parent, std::vector<int>& weight,
                      const std::vector<Proposal>& proposals,
                      const std::vector<char>& isolate, bool local_hub_pairing) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  if (n <= 1) return 0;

  std::vector<int> piv(n, -1);
  for (const Proposal& pr : proposals) {
    if (pr.v >= 0 && pr.v < n && pr.target >= 0 && pr.target < n && pr.v != pr.target)
      piv[pr.v] = pr.target;
  }

  // Pass 1: pivot-sibling 2-hop matching via pivot owner.
  std::vector<std::vector<int>> ship(nr);
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    if (find_root(parent, v) != v) continue;
    if (v < (int)isolate.size() && isolate[v]) continue;
    int p = piv[v];
    if (p < 0 || p >= n || p == v) continue;
    int d = block_owner(g, p);
    if (d < 0 || d >= nr) continue;
    ship[d].push_back(p);
    ship[d].push_back(v);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);

  std::unordered_map<int, std::vector<int>> buckets;
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int p = buf[i], v = buf[i + 1];
      if (v >= 0 && v < n && find_root(parent, v) == v) buckets[p].push_back(v);
    }
  }

  std::vector<std::pair<int, int>> local_pairs;
  std::vector<char> local_paired(n, 0);
  for (auto& kv : buckets) {
    auto& vec = kv.second;
    if (vec.size() < 2) continue;
    std::sort(vec.begin(), vec.end(), [&](int a, int b) {
      if (opt.preserve_part && (int)g.part.size() == n && g.part[a] != g.part[b])
        return g.part[a] < g.part[b];
      uint64_t ka = mix_net(a, opt.seed ^ 0x517cc1b727220a95ull);
      uint64_t kb = mix_net(b, opt.seed ^ 0x517cc1b727220a95ull);
      if (ka != kb) return ka < kb;
      return a < b;
    });
    for (size_t i = 0; i + 1 < vec.size(); i += 2) {
      int a = vec[i], b = vec[i + 1];
      if (a == b || local_paired[a] || local_paired[b]) continue;
      if (!same_part(g, opt, a, b)) continue;
      if ((int64_t)weight[a] + weight[b] > c_max) continue;
      local_paired[a] = local_paired[b] = 1;
      local_pairs.push_back({a, b});
    }
  }

  // Pass 2: local & cross-rank degree-1 hub-leaf pairing (handles giant hubs like hub20k).
  if (local_hub_pairing) {
    std::vector<std::vector<int>> odd_ship(nr);
    const int chunk_sz = opt.hub_chunk ? std::max(8, std::min(64, g.hub_cap)) : n;
    auto pair_net_leaves = [&](int e, const std::vector<int>& pins) {
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) return;
      std::vector<int> free_v;
      for (int v : pins) {
        if (v < g.v0[rank] || v >= g.v0[rank + 1]) continue;
        if (find_root(parent, v) != v || local_paired[v]) continue;
        int li = v - g.v0[rank];
        auto sp = g.inc_span(li);
        bool only_this_hub = (sp.size() == 1 && sp[0] == e);
        if (!only_this_hub) continue;
        free_v.push_back(v);
      }
      if (free_v.empty()) return;
      std::sort(free_v.begin(), free_v.end(), [&](int a, int b) {
        if (opt.preserve_part && (int)g.part.size() == n && g.part[a] != g.part[b])
          return g.part[a] < g.part[b];
        uint64_t ka = mix_net(a, opt.seed ^ (uint64_t)e);
        uint64_t kb = mix_net(b, opt.seed ^ (uint64_t)e);
        if (ka != kb) return ka < kb;
        return a < b;
      });
      // Pair adjacent unmatched leaves inside balanced chunks of size chunk_sz.
      int cs = std::max(2, chunk_sz);
      for (size_t beg = 0; beg < free_v.size(); beg += (size_t)cs) {
        size_t end = std::min(free_v.size(), beg + (size_t)cs);
        for (size_t i = beg; i + 1 < end; i += 2) {
          int a = free_v[i], b = free_v[i + 1];
          if (a == b || local_paired[a] || local_paired[b]) continue;
          if (!same_part(g, opt, a, b)) continue;
          if ((int64_t)weight[a] + weight[b] > c_max) continue;
          local_paired[a] = local_paired[b] = 1;
          local_pairs.push_back({a, b});
        }
      }
      // Forward at most one leftover odd vertex per hub fragment to hub coordinator to pair across ranks.
      for (int v : free_v) {
        if (!local_paired[v]) {
          int coord = (g.net_own(e) >= 0 && g.net_own(e) < nr) ? g.net_own(e) : (e % nr);
          odd_ship[coord].push_back(e);
          odd_ship[coord].push_back(v);
          break;
        }
      }
    };
    for (size_t i = 0; i < g.hub_ids.size(); ++i) pair_net_leaves(g.hub_ids[i], g.hub_pins[i]);
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      auto op = g.owned_span(i);
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
      std::vector<int> free_v;
      for (int v : op) {
        if (v < g.v0[rank] || v >= g.v0[rank + 1]) continue;
        if (find_root(parent, v) != v || local_paired[v]) continue;
        int li = v - g.v0[rank];
        auto sp = g.inc_span(li);
        bool only_this_hub = (sp.size() == 1 && sp[0] == e);
        if (!only_this_hub) continue;
        free_v.push_back(v);
      }
      if (free_v.empty()) continue;
      std::sort(free_v.begin(), free_v.end(), [&](int a, int b) {
        if (opt.preserve_part && (int)g.part.size() == n && g.part[a] != g.part[b])
          return g.part[a] < g.part[b];
        uint64_t ka = mix_net(a, opt.seed ^ (uint64_t)e);
        uint64_t kb = mix_net(b, opt.seed ^ (uint64_t)e);
        if (ka != kb) return ka < kb;
        return a < b;
      });
      int cs = std::max(2, chunk_sz);
      for (size_t beg = 0; beg < free_v.size(); beg += (size_t)cs) {
        size_t end = std::min(free_v.size(), beg + (size_t)cs);
        for (size_t ii = beg; ii + 1 < end; ii += 2) {
          int a = free_v[ii], b = free_v[ii + 1];
          if (a == b || local_paired[a] || local_paired[b]) continue;
          if (!same_part(g, opt, a, b)) continue;
          if ((int64_t)weight[a] + weight[b] > c_max) continue;
          local_paired[a] = local_paired[b] = 1;
          local_pairs.push_back({a, b});
        }
      }
      for (int v : free_v) {
        if (!local_paired[v]) {
          int coord = (g.net_own(e) >= 0 && g.net_own(e) < nr) ? g.net_own(e) : (e % nr);
          odd_ship[coord].push_back(e);
          odd_ship[coord].push_back(v);
          break;
        }
      }
    }

    std::vector<std::vector<int>> odd_recv;
    alltoallv_ints(g, odd_ship, odd_recv);
    std::unordered_map<int, std::vector<int>> coord_map;
    for (int r = 0; r < nr; ++r) {
      const auto& buf = odd_recv[r];
      for (size_t i = 0; i + 1 < buf.size(); i += 2)
        coord_map[buf[i]].push_back(buf[i + 1]);
    }
    for (auto& kv : coord_map) {
      auto& vec = kv.second;
      if (vec.size() < 2) continue;
      std::sort(vec.begin(), vec.end());
      for (size_t i = 0; i + 1 < vec.size(); i += 2) {
        int a = vec[i], b = vec[i + 1];
        if (a < 0 || a >= n || b < 0 || b >= n || a == b) continue;
        if (!same_part(g, opt, a, b)) continue;
        if ((int64_t)weight[a] + weight[b] > c_max) continue;
        local_pairs.push_back({a, b});
      }
    }
  }

  std::vector<std::pair<int, int>> allp = allgatherv_pairs(g, local_pairs);
  std::sort(allp.begin(), allp.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
    uint64_t ka = mix_net(a.first, opt.seed), kb = mix_net(b.first, opt.seed);
    if (ka != kb) return ka < kb;
    return a < b;
  });
  int joined = 0;
  for (const auto& pr : allp) {
    int a = find_root(parent, pr.first);
    int b = find_root(parent, pr.second);
    if (a == b || !same_part(g, opt, a, b)) continue;
    if ((int64_t)weight[a] + weight[b] > c_max) continue;
    uint64_t ka = mix_net(a, opt.seed), kb = mix_net(b, opt.seed);
    int keep = (ka < kb || (ka == kb && a < b)) ? a : b;
    int move = keep == a ? b : a;
    parent[move] = keep;
    weight[keep] += weight[move];
    joined++;
  }
  flatten_parent(parent);
  return joined;
}

std::vector<char> collect_packable_roots(const DistGraph& g, const RunOpts& opt) {
  std::vector<char> packable(g.n, 0);
  int rank = g.rank;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    bool any = false, small = false;
    for (int e : g.inc_span(v - g.v0[rank])) {
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
      any = true;
      if (g.net_sz(e) <= g.tau_net) small = true;
    }
    // True isolates are cut-neutral. Hub-only vertices are not: packing them
    // is an explicit power-law tradeoff, enabled with --hub-fallback.
    if (!any || (opt.hub_fallback && !small)) packable[v] = 1;
  }
  return packable;
}

std::vector<int> compute_local_hub_anchors(const DistGraph& g, const RunOpts& opt) {
  std::vector<int> hub_anchor(g.nnets, -1);
  if (opt.hub_vote <= 0) return hub_anchor;
  const int stride_base = std::max(1, opt.hub_sample);
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets) continue;
    const auto& hp = g.hub_pins[i];
    if (hp.empty()) continue;
    int stride = std::max(1, (int)hp.size() / stride_base);
    int best = -1;
    uint64_t best_h = ~0ull;
    for (int j = 0; j < (int)hp.size(); j += stride) {
      int v = hp[j];
      if (v < 0 || v >= g.n) continue;
      uint64_t h = mix_net(v, opt.seed);
      bool better = best < 0 || g.vw[v] < g.vw[best] ||
                    (g.vw[v] == g.vw[best] && h < best_h);
      if (better) {
        best = v;
        best_h = h;
      }
    }
    hub_anchor[e] = best;
  }
  return hub_anchor;
}

bool try_setup_gpu_cluster_level(const DistGraph& g, const RunOpts& opt, const SmallPins& pins,
                                 const SampledHubPins& shubs, bool label_prop,
                                 GpuClusterGraph& gpu_cg) {
  const int n = g.n;
  const int loc = std::max(0, g.v0[g.rank + 1] - g.v0[g.rank]);
  const int n_space = g.loc_n_nets();
  if (opt.use_cuda == 0 || !dist_cuda_available() || (label_prop && !opt.gpu_deep) ||
      opt.scale_hubs || opt.hub_vote > 0 || opt.hub_anchor_k > 0 || loc < 2048 || n_space <= 0) {
    return false;
  }
  std::vector<int> net_to_packed(n_space, -1);
  std::vector<int> touched_nets;
  size_t local_inc_cnt = 0;
  for (int li = 0; li < loc; ++li) {
    for (int id : g.loc_span(li)) {
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz < 2) continue;
      bool valid_small = (sz <= g.tau_net && pins.has(id));
      int gid = g.loc_net_gid(id);
      bool valid_hub = (!valid_small && shubs.has(gid));
      if (!valid_small && !valid_hub) continue;
      local_inc_cnt++;
      if (net_to_packed[id] < 0) {
        net_to_packed[id] = (int)touched_nets.size();
        touched_nets.push_back(id);
      }
    }
  }
  size_t unique_pins = 0;
  for (int id : touched_nets) {
    const int* pb = nullptr;
    const int* pe = nullptr;
    if (g.loc_net_sz(id) <= g.tau_net && pins.has(id)) pins.span(g, id, pb, pe);
    else {
      int gid = g.loc_net_gid(id);
      if (shubs.has(gid)) shubs.span(gid, pb, pe);
    }
    if (pb && pe && pe >= pb) unique_pins += (size_t)(pe - pb);
  }
  size_t min_inc = shubs.active() ? (size_t)std::max(1, loc / 4) : (size_t)std::max(1, loc / 2);
  if (unique_pins < (size_t)loc || local_inc_cnt < min_inc)
    return false;
  if (unique_pins > (size_t)INT_MAX || local_inc_cnt > (size_t)INT_MAX) return false;

  int loc_nnets = (int)touched_nets.size();
  std::vector<int> e_ptr(loc_nnets + 1, 0), e_pins;
  std::vector<int64_t> net_add_arr(loc_nnets, 0);
  e_pins.reserve(unique_pins);
  for (int le = 0; le < loc_nnets; ++le) {
    int id = touched_nets[le];
    e_ptr[le] = (int)e_pins.size();
    const int* pb = nullptr;
    const int* pe = nullptr;
    int sz = g.loc_net_sz(id);
    if (sz <= g.tau_net && pins.has(id)) pins.span(g, id, pb, pe);
    else shubs.span(g.loc_net_gid(id), pb, pe);
    if (pb && pe && pe > pb) e_pins.insert(e_pins.end(), pb, pe);
    net_add_arr[le] = net_add(sz, g.loc_net_wt(id));
  }
  e_ptr[loc_nnets] = (int)e_pins.size();
  std::vector<int> v_ptr(loc + 1, 0), v_nets;
  v_nets.reserve(local_inc_cnt);
  for (int li = 0; li < loc; ++li) {
    v_ptr[li] = (int)v_nets.size();
    for (int id : g.loc_span(li)) {
      int le = (id >= 0 && id < n_space) ? net_to_packed[id] : -1;
      if (le >= 0) v_nets.push_back(le);
    }
  }
  v_ptr[loc] = (int)v_nets.size();
  const int* comm_ptr = (opt.louvain_comm && (int)g.comm_id.size() == n)
                            ? g.comm_id.data()
                            : nullptr;
  return gpu_cg.upload(n, loc, loc_nnets, opt.seed, v_ptr.data(), v_nets.data(), e_ptr.data(),
                       e_pins.data(), net_add_arr.data(), comm_ptr);
}

void score_vertex_on_cpu(const DistGraph& g, const RunOpts& opt, int v, int my,
                         const SmallPins& pins, const SampledHubPins& shubs,
                         const std::vector<int>& parent, const std::vector<int>& seeded_best,
                         const std::vector<int>& hub_anchor, const std::vector<int>& hub_anchors,
                         TouchAcc& acc, int& out_target, int64_t& out_score, bool& out_any) {
  const int n = g.n;
  const int li = v - g.v0[g.rank];
  const bool check_comm = opt.louvain_comm && (int)g.comm_id.size() == n;
  const int my_comm = check_comm ? g.comm_id[my] : 0;
  const int pen_q10 =
      !check_comm ? 1024
                  : (opt.louvain_penalty <= 0.0
                         ? 0
                         : std::max(1, std::min(1024, (int)std::llround(opt.louvain_penalty * 1024.0))));
  auto comm_scaled_add = [&](int c, int64_t base_add) {
    if (check_comm && g.comm_id[c] != my_comm) {
      if (pen_q10 <= 0) return;
      acc.add(c, std::max<int64_t>(1, (base_add * (int64_t)pen_q10) >> 10));
    } else {
      acc.add(c, base_add);
    }
  };
  acc.begin();
  const int n_space = g.loc_n_nets();
  for (int id : g.loc_span(li)) {
    int sz = g.loc_net_sz(id);
    if (id < 0 || id >= n_space || sz < 2) continue;
    const int* pb = nullptr;
    const int* pe = nullptr;
    if (sz <= g.tau_net && pins.has(id)) pins.span(g, id, pb, pe);
    else {
      int gid = g.loc_net_gid(id);
      if (shubs.has(gid)) shubs.span(gid, pb, pe);
      else continue;
    }
    int64_t add = net_add(sz, g.loc_net_wt(id));
    for (const int* it_p = pb; it_p != pe; ++it_p) {
      int u = *it_p;
      if (u == v || u < 0 || u >= n) continue;
      int c = parent[u];
      if (c != my) comm_scaled_add(c, add);
    }
  }
  if (opt.scale_hubs) {
    for (int id : g.loc_span(li)) {
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz <= g.tau_net) continue;
      int e = g.loc_net_gid(id);
      if (e < 0 || e >= (int)seeded_best.size()) continue;
      int u = seeded_best[e];
      if (u < 0 || u >= n || u == v) continue;
      int c = parent[u];
      if (c != my) comm_scaled_add(c, net_add(sz, g.loc_net_wt(id)));
    }
  }
  if (opt.hub_vote > 0) {
    int sample = std::max(2, opt.hub_sample);
    for (int id : g.loc_span(li)) {
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz <= g.tau_net) continue;
      int e = g.loc_net_gid(id);
      int u = (e >= 0 && e < (int)hub_anchor.size()) ? hub_anchor[e] : -1;
      if (u < 0 || u >= n || u == v) continue;
      int c = parent[u];
      if (c == my) continue;
      int esz = std::min(sz, sample);
      comm_scaled_add(c, net_add(esz, g.loc_net_wt(id)));
    }
  }
  if (opt.hub_anchor_k > 0 && !hub_anchors.empty()) {
    int K = opt.hub_anchor_k;
    int sample = std::max(2, opt.hub_sample);
    for (int id : g.loc_span(li)) {
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz <= g.tau_net) continue;
      int e = g.loc_net_gid(id);
      int esz = std::min(sz, sample);
      int64_t add = net_add(esz, g.loc_net_wt(id)) / std::max(1, K);
      if (add <= 0) add = 1;
      for (int j = 0; j < K; ++j) {
        int idx = e * K + j;
        if (idx < 0 || idx >= (int)hub_anchors.size()) break;
        int u = hub_anchors[(size_t)idx];
        if (u < 0 || u >= n || u == v) continue;
        int c = parent[u];
        if (c != my) comm_scaled_add(c, add);
      }
    }
  }
  out_target = -1;
  out_score = 0;
  out_any = false;
  for (int c : acc.touched) {
    int64_t sc = acc.acc[(size_t)c];
    bool better = !out_any || sc > out_score ||
                  (sc == out_score && mix_net(c, opt.seed) < mix_net(out_target, opt.seed));
    if (better) {
      out_any = true;
      out_target = c;
      out_score = sc;
    }
  }
}

void arbitrate_central_proposals(const DistGraph& g, const RunOpts& opt, bool label_prop,
                                 int c_max, int moved, int limit, std::vector<Proposal> props,
                                 std::vector<int>& parent, std::vector<int>& weight,
                                 int& got_vertices, int& got_joins) {
  const int n = g.n;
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
      if (a == b || !same_part(g, opt, pr.v, b)) continue;
      if (a == pr.v && weight[a] != std::max(1, g.vw[pr.v])) continue;
      int leave = std::max(1, g.vw[pr.v]);
      if (weight[a] < leave || (int64_t)weight[b] + leave > c_max) continue;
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
      if (!same_part(g, opt, a, b) || used[a] || used[b]) continue;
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

DistGraph cluster_rounds(DistGraph g, const RunOpts& opt, CoarsenInfo& info, int c_max,
                         SmallPins pins,
                         const std::vector<char>& seam_net, bool label_prop,
                         const std::vector<int>& seeded_best,
                         const std::vector<int>& /*seeded_second*/) {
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
  int last_joins = 0;
  std::vector<char> packable = collect_packable_roots(g, opt);
  std::vector<int> hub_anchor = compute_local_hub_anchors(g, opt);
  std::vector<int> hub_anchors;
  if (opt.hub_anchor_k > 0)
    seeded_hub_anchors(g, opt.seed, opt.hub_anchor_k, hub_anchors);
  TouchAcc acc(n);
  const int loc = std::max(0, g.v0[rank + 1] - g.v0[rank]);
  const int lp_hi = std::max(g.tau_net, n / 4);
  SampledHubPins shubs = collect_sampled_hub_pins(g, opt.gpu_hub_sample, lp_hi);
  GpuClusterGraph gpu_cg;
  bool gpu_cg_ok = try_setup_gpu_cluster_level(g, opt, pins, shubs, label_prop, gpu_cg);
  if (g.nranks > 1) {
    int ok_i = gpu_cg_ok ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok_i, 1, MPI_INT, MPI_MIN, g.comm);
    gpu_cg_ok = (ok_i != 0);
  }
  bool gpu_pw_synced = false;

  std::vector<int> pass_mv, pass_jn;
  const bool use_gpu_arb = gpu_cg_ok && opt.gpu_arb && !label_prop &&
                           opt.schema == "owner" && opt.score_buckets <= 1 &&
                           !opt.star_absorb && (opt.central_below <= 0 || n > opt.central_below);

  for (int pass = 0; pass < 6 && moved < limit; ++pass) {
    const bool cprof = (rank == 0) && (std::getenv("DIST_PATOH_PROFILE_COARSEN") != nullptr);
    auto tp0 = std::chrono::steady_clock::now();
    if (!gpu_pw_synced) flatten_parent(parent);
    std::vector<Proposal> mine;
    std::vector<int> gpu_target;
    std::vector<int64_t> gpu_score;
    std::vector<uint8_t> gpu_ovf;
    const int comm_pen_q10 =
        (opt.louvain_penalty <= 0.0)
            ? 0
            : std::max(1, std::min(1024, (int)std::llround(opt.louvain_penalty * 1024.0)));
    bool pass_gpu = gpu_cg_ok &&
                    gpu_cg.propose(n, loc, g.v0[rank], c_max, parent.data(),
                                   weight.data(), gpu_target, gpu_score, gpu_ovf, comm_pen_q10,
                                   (opt.gpu_persist || use_gpu_arb) && gpu_pw_synced,
                                   opt.gpu_persist || use_gpu_arb);

    if (use_gpu_arb && pass_gpu) {
      std::vector<int> ovf_li, ovf_t;
      std::vector<int64_t> ovf_s;
      for (int li = 0; li < loc; ++li) {
        if (gpu_ovf[(size_t)li]) ovf_li.push_back(li);
      }
      if (!ovf_li.empty()) {
        if (gpu_pw_synced) {
          gpu_cg.download_pw(n, parent.data(), weight.data());
          flatten_parent(parent);
        }
        ovf_t.reserve(ovf_li.size());
        ovf_s.reserve(ovf_li.size());
        std::vector<int> keep_li;
        keep_li.reserve(ovf_li.size());
        for (int li : ovf_li) {
          int v = g.v0[rank] + li;
          int my = parent[(size_t)v];
          if (weight[(size_t)my] >= c_max) continue;
          int target = -1;
          int64_t ts = 0;
          bool any = false;
          score_vertex_on_cpu(g, opt, v, my, pins, shubs, parent, seeded_best, hub_anchor,
                              hub_anchors, acc, target, ts, any);
          if (any && target >= 0) {
            keep_li.push_back(li);
            ovf_t.push_back(target);
            ovf_s.push_back(ts);
          }
        }
        if (!keep_li.empty()) {
          gpu_cg.patch_proposals(loc, (int)keep_li.size(), keep_li.data(), ovf_t.data(),
                                 ovf_s.data());
        }
      }
      auto tp1 = std::chrono::steady_clock::now();
      std::vector<int> sc, sb, rc, rb;
      int* d_rb = nullptr;
      bool direct_dev = g.cuda_mpi && (g.nranks > 1);
      bool ok_arb = gpu_cg.arb_prepare_and_pack(
          rank, g.nranks, n, loc, g.v0[rank], c_max, g.node_size, opt.locality_boost, opt.seed,
          g.v0.data(), parent.data(), weight.data(), gpu_pw_synced,
          opt.gpu_persist || use_gpu_arb, pass, sc, sb, nullptr, direct_dev);
      if (g.nranks > 1) {
        int ok_i = ok_arb ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &ok_i, 1, MPI_INT, MPI_MIN, g.comm);
        ok_arb = (ok_i != 0);
      }
      if (ok_arb) {
        ok_arb = alltoallv_device_counts_and_exchange(
            g, sc, sb, direct_dev, rc, rb, direct_dev, &d_rb);
      }
      int rt_ints = 0;
      for (int r : rc) rt_ints += r;
      std::vector<int> acc_sc, acc_sb, acc_rc, acc_rb;
      int* d_acc_rb = nullptr;
      if (ok_arb) {
        ok_arb = gpu_cg.arb_arbitrate_incoming(
            rank, g.nranks, n, loc, g.v0[rank], opt.seed, rb.data(), rt_ints,
            (d_rb != nullptr), d_rb, acc_sc, acc_sb, nullptr, direct_dev);
      }
      if (g.nranks > 1) {
        int ok_i = ok_arb ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &ok_i, 1, MPI_INT, MPI_MIN, g.comm);
        ok_arb = (ok_i != 0);
      }
      if (ok_arb) {
        ok_arb = alltoallv_device_counts_and_exchange(
            g, acc_sc, acc_sb, direct_dev, acc_rc, acc_rb, direct_dev, &d_acc_rb);
      }
      int acc_rt = 0;
      for (int r : acc_rc) acc_rt += r;
      std::vector<int> loc_mv, loc_jn;
      if (ok_arb) {
        ok_arb = gpu_cg.arb_collect_local_pairs(
            rank, g.nranks, loc, g.v0[rank], acc_rb.data(), acc_rt,
            (d_acc_rb != nullptr), d_acc_rb, loc_mv, loc_jn);
      }
      int got_vertices = 0, got_joins = 0;
      if (ok_arb) {
        std::vector<int> loc_flat;
        loc_flat.reserve(loc_mv.size() * 2);
        for (size_t i = 0; i < loc_mv.size(); ++i) {
          loc_flat.push_back(loc_mv[i]);
          loc_flat.push_back(loc_jn[i]);
        }
        std::vector<int> all_flat;
        allgatherv_ints(g, loc_flat, all_flat, true);
        int np = (int)all_flat.size() / 2;
        std::vector<int> all_mv((size_t)np), all_jn((size_t)np);
        for (int i = 0; i < np; ++i) {
          all_mv[(size_t)i] = all_flat[(size_t)i * 2];
          all_jn[(size_t)i] = all_flat[(size_t)i * 2 + 1];
        }
        int64_t mv64 = 0;
        if (gpu_cg.apply_merges_and_stats(n, loc, g.v0[rank], np, all_mv.data(),
                                          all_jn.data(), false, nullptr, nullptr, mv64,
                                          got_joins)) {
          got_vertices = (int)std::min<int64_t>(INT_MAX, mv64);
          gpu_pw_synced = true;
        }
      }
      moved += got_vertices;
      rated += got_joins;
      last_joins = got_joins;
      if (cprof) {
        auto tp2 = std::chrono::steady_clock::now();
        double pms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double ams = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        std::fprintf(stderr, "  [CR_PASS] n=%d pass=%d prop=%.1fms gpu_arb=%.1fms mv=%d jn=%d\n",
                     n, pass, pms, ams, got_vertices, got_joins);
      }
      if (got_joins == 0) break;
      if (pass >= 2 && opt.fold_flow_max_pins >= 0 && !opt.preserve_part &&
          n > 65536 && (int64_t)got_joins * 100 < n) {
        break;
      }
      continue;
    }

    for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
      int my = parent[v];
      if (!label_prop && weight[my] >= c_max) continue;
      if (label_prop && my == v && weight[v] != std::max(1, g.vw[v])) continue;
      if (pass_gpu) {
        int li = v - g.v0[rank];
        if (!gpu_ovf[li]) {
          if (gpu_target[li] >= 0) {
            mine.push_back({my, gpu_target[li], gpu_score[li], std::max(1, g.vw[v])});
          }
          continue;
        }
      }
      int target = -1;
      int64_t ts = 0;
      bool any = false;
      score_vertex_on_cpu(g, opt, v, my, pins, shubs, parent, seeded_best, hub_anchor,
                          hub_anchors, acc, target, ts, any);
      if (!any) continue;
      int src = label_prop ? v : my;
      mine.push_back({src, target, ts, std::max(1, g.vw[v])});
    }
    auto tp1 = std::chrono::steady_clock::now();
    int got_vertices = 0;
    int got_joins = 0;
    bool used_owner = false;
    std::vector<int> pass_mv, pass_jn;
    bool did_owner_pair = false;
    if ((opt.schema == "owner" || opt.schema == "twostage" ||
         opt.schema == "buckets" || opt.schema == "star") &&
        !label_prop && (opt.central_below <= 0 || n > opt.central_below)) {
      used_owner = true;
      bool node_local = opt.schema == "twostage" && pass < opt.node_local_rounds;
      if (opt.schema == "star")
        owner_star_round(g, opt, mine, parent, weight, c_max, node_local,
                         got_vertices, got_joins);
      else if (opt.score_buckets > 1)
        owner_bucket_round(g, opt, mine, parent, weight, c_max, node_local,
                           opt.score_buckets, got_vertices, got_joins, pass);
      else {
        did_owner_pair = true;
        owner_pair_round(g, opt, mine, parent, weight, c_max, node_local, LLONG_MIN,
                         LLONG_MAX, got_vertices, got_joins, pass,
                         (opt.gpu_persist && gpu_cg_ok) ? &pass_mv : nullptr,
                         (opt.gpu_persist && gpu_cg_ok) ? &pass_jn : nullptr);
      }
    } else {
      std::vector<Proposal> props = gather_proposals(g, mine);
      if (rank == 0) {
        arbitrate_central_proposals(g, opt, label_prop, c_max, moved, limit, std::move(props),
                                    parent, weight, got_vertices, got_joins);
      }
    }
    int pack[2] = {got_vertices, got_joins};
    if (!used_owner) {
      MPI_Bcast(pack, 2, MPI_INT, 0, g.comm);
      if (pack[1] > 0) {
        MPI_Bcast(parent.data(), n, MPI_INT, 0, g.comm);
        MPI_Bcast(weight.data(), n, MPI_INT, 0, g.comm);
        g.comm_ints += 2LL * n;
      }
    }
    moved += pack[0];
    rated += pack[1];
    last_joins = pack[1];
    if (opt.gpu_persist && gpu_cg_ok && did_owner_pair && pass_gpu) {
      gpu_pw_synced =
          gpu_cg.apply_merges(n, (int)pass_mv.size(), pass_mv.data(), pass_jn.data());
    } else {
      gpu_pw_synced = false;
    }
    if (cprof) {
      auto tp2 = std::chrono::steady_clock::now();
      double pms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
      double ams = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
      std::fprintf(stderr, "  [CR_PASS] n=%d pass=%d prop=%.1fms arb=%.1fms mv=%d jn=%d\n",
                   n, pass, pms, ams, pack[0], pack[1]);
    }
    if (pack[1] == 0) break;
    if (pass >= 2 && opt.fold_flow_max_pins >= 0 && !opt.preserve_part &&
        n > 65536 && (int64_t)pack[1] * 100 < n) {
      break;
    }
  }
  if (use_gpu_arb && gpu_pw_synced) {
    gpu_cg.download_pw(n, parent.data(), weight.data());
    flatten_parent(parent);
    gpu_pw_synced = false;
  }
  const bool cprof = (rank == 0) && (std::getenv("DIST_PATOH_PROFILE_COARSEN") != nullptr);
  auto tf0 = std::chrono::steady_clock::now();
  info.rated_merges = rated;
  info.fallback_merges = 0;
  int local_roots = 0;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v)
    if (find_root(parent, v) == v) local_roots++;
  int roots = 0;
  MPI_Allreduce(&local_roots, &roots, 1, MPI_INT, MPI_SUM, g.comm);
  const bool stalled = last_joins == 0 || (int64_t)roots * 100 > (int64_t)n * 95;
  const int pack_limit = std::max(1, opt.core) * 4;
  const bool comm_active =
      opt.louvain_comm && opt.louvain_penalty <= 0.0 && (int)g.comm_id.size() == n;
  if (!comm_active && opt.stall_fallback && n > opt.core && stalled && roots <= pack_limit) {
    std::vector<char> all_roots((size_t)n, 1);
    info.fallback_merges = pack_remaining_roots(g, opt, parent, weight, c_max,
                                                std::max(1, opt.core), all_roots);
  } else if (!comm_active && opt.fallback && n > opt.core) {
    info.fallback_merges = pack_remaining_roots(g, opt, parent, weight, c_max,
                                                std::max(1, opt.core), packable);
  }
  auto tf1 = std::chrono::steady_clock::now();
  // Release heavy scoring caches before contract_parents / remap_graph builds the coarse graph.
  std::vector<int>().swap(pins.slot);
  std::vector<int>().swap(pins.recv_arena);
  std::vector<int>().swap(shubs.map);
  std::vector<std::vector<int>>().swap(shubs.lists);
  std::vector<int>().swap(hub_anchor);
  std::vector<int>().swap(hub_anchors);
  std::vector<char>().swap(packable);
  DistGraph c_out = contract_parents(std::move(g), std::move(parent), std::move(weight),
                                     seam_net, info, !opt.net_dedup, opt.deg_owner, opt.seed);
  if (cprof) {
    auto tf2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  [CR_TAIL] n=%d fb=%.1fms contract=%.1fms\n",
                 n,
                 std::chrono::duration<double, std::milli>(tf1 - tf0).count(),
                 std::chrono::duration<double, std::milli>(tf2 - tf1).count());
  }
  return c_out;
}

// Mutual-best matching with owner-side arbitration. Each vertex sends one
// proposal to the owner of its target; that owner keeps the best incoming
// source, and the source owner commits only when its own proposal and the
// target's choice agree. The accepted pairs are then gathered, which is
// O(matches), not O(proposals), and no rank runs the global matcher.
DistGraph owner_match_level(DistGraph g, const RunOpts& opt, CoarsenInfo& info,
                            int c_max, const std::vector<Proposal>& mine,
                            const std::vector<char>& isolate,
                            const std::vector<char>& seam_net) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  std::vector<int> parent(n), weight(n);
  for (int v = 0; v < n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, g.vw[v]);
  }

  // Round 1: best incoming source per target on the target owner.
  std::vector<std::vector<int>> send(nr);
  for (const Proposal& pr : mine) {
    if (pr.v < 0 || pr.v >= n || pr.target < 0 || pr.target >= n || pr.v == pr.target) continue;
    int d = block_owner(g, pr.target);
    if (d < 0 || d >= nr) continue;
    send[d].push_back(pr.v);
    send[d].push_back(pr.target);
    send[d].push_back((int)(pr.score & 0xffffffff));
    send[d].push_back((int)((uint64_t)pr.score >> 32));
    send[d].push_back(pr.weight);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, send, recv);
  std::vector<int> best_src(n, -1);
  std::vector<int64_t> best_score(n, 0);
  std::vector<uint64_t> best_hash(n, ~0ull);
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 4 < buf.size(); i += 5) {
      int src = buf[i], dst = buf[i + 1];
      uint32_t lo = (uint32_t)buf[i + 2], hi = (uint32_t)buf[i + 3];
      int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
      if (src < 0 || src >= n || dst < 0 || dst >= n) continue;
      uint64_t h = mix_net(src, opt.seed);
      bool better = best_src[dst] < 0 || sc > best_score[dst] ||
                    (sc == best_score[dst] && h < best_hash[dst]) ||
                    (sc == best_score[dst] && h == best_hash[dst] && src < best_src[dst]);
      if (better) {
        best_src[dst] = src;
        best_score[dst] = sc;
        best_hash[dst] = h;
      }
    }
  }

  // Send one acceptance per chosen target back to the source owner.
  std::vector<std::vector<int>> acc(nr);
  for (int dst = 0; dst < n; ++dst) {
    if (best_src[dst] < 0) continue;
    if (block_owner(g, dst) != rank) continue;
    int src = best_src[dst];
    int d = block_owner(g, src);
    if (d < 0 || d >= nr) continue;
    acc[d].push_back(src);
    acc[d].push_back(dst);
    acc[d].push_back(1);
  }
  std::vector<std::vector<int>> acc_recv;
  alltoallv_ints(g, acc, acc_recv);

  std::vector<int> my_target(n, -1);
  for (const Proposal& pr : mine)
    if (pr.v >= 0 && pr.v < n) my_target[pr.v] = pr.target;
  std::vector<std::pair<int, int>> pairs;
  for (int r = 0; r < nr; ++r) {
    const auto& buf = acc_recv[r];
    for (size_t i = 0; i + 2 < buf.size(); i += 3) {
      int src = buf[i], dst = buf[i + 1];
      if (src < 0 || src >= n || dst < 0 || dst >= n) continue;
      if (my_target[src] != dst) continue;  // not a mutual best pair
      pairs.push_back({src, dst});
    }
  }

  // Apply a pair list identically on every rank. The gathered list is small
  // (at most n/2 pairs) and keeps the contraction deterministic.
  auto apply_pairs = [&](const std::vector<std::pair<int, int>>& in) {
    std::vector<std::pair<int, int>> ps = in;
    std::sort(ps.begin(), ps.end(), [&](const std::pair<int, int>& a,
                                        const std::pair<int, int>& b) {
      uint64_t ka = mix_net(a.first, opt.seed), kb = mix_net(b.first, opt.seed);
      if (ka != kb) return ka < kb;
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    for (const auto& e : ps) {
      int a = find_root(parent, e.first);
      int b = find_root(parent, e.second);
      if (a == b) continue;
      if (!same_part(g, opt, a, b)) continue;
      if ((int64_t)weight[a] + weight[b] > c_max) continue;
      uint64_t ka = mix_net(a, opt.seed), kb = mix_net(b, opt.seed);
      int keep = (ka < kb || (ka == kb && a < b)) ? a : b;
      int move = keep == a ? b : a;
      parent[move] = keep;
      weight[keep] += weight[move];
      info.rated_merges++;
    }
    flatten_parent(parent);
  };
  auto gather_apply = [&](const std::vector<std::pair<int, int>>& local_pairs) {
    std::vector<std::pair<int, int>> allp = allgatherv_pairs(g, local_pairs);
    apply_pairs(allp);
    return (int)allp.size();
  };
  gather_apply(pairs);
  if (opt.twohop_dist) {
    int j2 = apply_twohop_dist(g, opt, c_max, parent, weight, mine, isolate, true);
    info.rated_merges += j2;
  }

  // Deterministic global fallback. Local fallback made the cut depend on the
  // rank count, so gather the unmatched root ids and pair them in global id
  // order exactly as the serial fallback does. The payload is one int per
  // unmatched root, not one proposal per vertex.
  auto allgather_ints = [&](const std::vector<int>& local, std::vector<int>& all) {
    allgatherv_ints(g, local, all, true);
  };
  auto pair_roots = [&](std::vector<std::pair<int, int>> roots) {
    std::sort(roots.begin(), roots.end());
    if (opt.preserve_part && (int)g.part.size() == n) {
      std::stable_sort(roots.begin(), roots.end(), [&](const std::pair<int, int>& x,
                                                        const std::pair<int, int>& y) {
        return g.part[x.first] < g.part[y.first];
      });
    }
    std::vector<int> accw(roots.size(), 0);
    for (size_t i = 0; i < roots.size(); ++i) accw[i] = roots[i].second;
    std::vector<std::pair<int, int>> out;
    int cur = -1;
    for (int i = 0; i < (int)roots.size(); ++i) {
      if (cur < 0 || !same_part(g, opt, roots[cur].first, roots[i].first) ||
          (int64_t)accw[cur] + accw[i] > c_max)
        cur = i;
      else {
        out.push_back({roots[i].first, roots[cur].first});
        accw[cur] += accw[i];
      }
    }
    return out;
  };
  std::vector<int> loc_ids, loc_w, iso_ids, iso_w;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    if (find_root(parent, v) != v) continue;
    if (isolate[v]) {
      if (opt.isolates) { iso_ids.push_back(v); iso_w.push_back(weight[v]); }
    } else if (opt.fallback) {
      loc_ids.push_back(v);
      loc_w.push_back(weight[v]);
    }
  }
  std::vector<int> all_ids, all_w, iso_all_ids, iso_all_w;
  allgather_ints(loc_ids, all_ids);
  allgather_ints(loc_w, all_w);
  allgather_ints(iso_ids, iso_all_ids);
  allgather_ints(iso_w, iso_all_w);
  std::vector<std::pair<int, int>> roots, iso_roots;
  for (size_t i = 0; i < all_ids.size(); ++i)
    roots.push_back({all_ids[i], i < all_w.size() ? all_w[i] : 1});
  for (size_t i = 0; i < iso_all_ids.size(); ++i)
    iso_roots.push_back({iso_all_ids[i], i < iso_all_w.size() ? iso_all_w[i] : 1});
  std::vector<std::pair<int, int>> fb = pair_roots(roots);
  std::vector<std::pair<int, int>> iso_fb = pair_roots(iso_roots);
  fb.insert(fb.end(), iso_fb.begin(), iso_fb.end());
  int mutual_merges = info.rated_merges;
  if (!fb.empty()) apply_pairs(fb);
  info.fallback_merges = info.rated_merges - mutual_merges;
  info.rated_merges = mutual_merges;

  int local_unmatched = 0, local_hub_only = 0;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    if (!isolate[v] && find_root(parent, v) == v) local_unmatched++;
    bool small = false, any = false;
    for (int e : g.inc_span(v - g.v0[rank])) {
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
      any = true;
      if (g.net_sz(e) <= g.tau_net) small = true;
    }
    if (!small && any) local_hub_only++;
  }
  MPI_Allreduce(&local_unmatched, &info.unmatched_connected, 1, MPI_INT, MPI_SUM,
                g.comm);
  MPI_Allreduce(&local_hub_only, &info.hub_only, 1, MPI_INT, MPI_SUM, g.comm);
  return contract_parents(std::move(g), std::move(parent), std::move(weight), seam_net, info,
                          !opt.net_dedup);
}

// Contract degree-1 leaves that hang off the same hub net. This is the safe
// part of SlashBurn: a leaf touches exactly one net, so grouping leaves of the
// same hub cannot make that hub touch an extra part. Leaves of different hubs
// are never mixed. The pass is one level and is applied once per V-cycle.
DistGraph spoke_contract_level(DistGraph g, const RunOpts& opt, CoarsenInfo& info) {
  const int rank = g.rank;
  const int n = g.n;
  const int c_max = c_max_of(total_weight(g));
  std::vector<int> parent(n), weight(n);
  for (int v = 0; v < n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, g.vw[v]);
  }
  // Local grouping: one anchor per hub net on this rank.
  std::unordered_map<int, int> anchor;
  anchor.reserve(1024);
  std::vector<int> tmp_w = weight;
  std::vector<std::pair<int, int>> local_pairs;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    auto sp = g.inc_span(li);
    if (sp.size() != 1) continue;
    int e = sp[0];
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
    auto it = anchor.find(e);
    if (it == anchor.end()) {
      anchor[e] = v;
      continue;
    }
    int a = it->second;
    if (a < 0 || a >= n || a == v || !same_part(g, opt, v, a)) continue;
    if ((int64_t)tmp_w[a] + weight[v] > c_max) continue;
    local_pairs.push_back({v, a});
    tmp_w[a] += weight[v];
  }
  // Make the local decisions global. Only the pair list travels, not the pins.
  std::vector<std::pair<int, int>> allp = allgatherv_pairs(g, local_pairs);
  for (const auto& pr : allp) {
    int v = pr.first, a = pr.second;
    if (v < 0 || v >= n || a < 0 || a >= n || v == a) continue;
    if (parent[v] != v || parent[a] != a) continue;
    if ((int64_t)weight[a] + weight[v] > c_max) continue;
    parent[v] = a;
    weight[a] += weight[v];
  }
  flatten_parent(parent);
  return contract_parents(std::move(g), std::move(parent), std::move(weight), {}, info);
}

// Contract distributed structural twin vertices sharing identical incident net lists.
DistGraph twin_contract_level(DistGraph g, const RunOpts& opt, CoarsenInfo& info) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  const int c_max = c_max_of(total_weight(g));

  std::vector<std::vector<int>> ship(nr);
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    std::vector<int> nets;
    auto sp = g.inc_span(li);
    nets.reserve((size_t)sp.size());
    for (int e : sp)
      if (e >= 0 && e < g.nnets && g.net_sz(e) >= 2) nets.push_back(e);
    if (nets.empty()) continue;
    int part_tag = (opt.preserve_part && (int)g.part.size() == n) ? g.part[v] : 0;
    uint64_t h1 = 0x9e3779b97f4a7c15ull ^ ((uint64_t)nets.size() << 32) ^ (uint64_t)part_tag;
    uint64_t h2 = 0xbf58476d1ce4e5b9ull ^ ((uint64_t)nets.size() * 0x94d049bb133111ebull) ^
                  ((uint64_t)part_tag << 16);
    for (int e : nets) {
      uint64_t x1 = mix_net(e, 0x123456789abcdef0ull);
      uint64_t x2 = mix_net(e, 0x0fedcba987654321ull);
      h1 ^= x1 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2);
      h2 ^= x2 + 0xbf58476d1ce4e5b9ull + (h2 << 7) + (h2 >> 3);
    }
    int dest = (int)(h1 % (uint64_t)nr);
    int deg = (int)nets.size();
    int embed = (deg <= 8) ? deg : 0;
    ship[dest].push_back((int)(h1 & 0xffffffffu));
    ship[dest].push_back((int)(h1 >> 32));
    ship[dest].push_back((int)(h2 & 0xffffffffu));
    ship[dest].push_back((int)(h2 >> 32));
    ship[dest].push_back(deg);
    ship[dest].push_back(part_tag);
    ship[dest].push_back(v);
    ship[dest].push_back(std::max(1, g.vw[v]));
    ship[dest].push_back(embed);
    for (int j = 0; j < embed; ++j) ship[dest].push_back(nets[j]);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);

  struct TwinRec {
    uint64_t h1, h2;
    int deg, part, v, vw;
    std::vector<int> exact;
  };
  std::vector<TwinRec> recs;
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 8 < buf.size();) {
      TwinRec rec;
      rec.h1 = ((uint64_t)(uint32_t)buf[i + 1] << 32) | (uint32_t)buf[i];
      rec.h2 = ((uint64_t)(uint32_t)buf[i + 3] << 32) | (uint32_t)buf[i + 2];
      rec.deg = buf[i + 4];
      rec.part = buf[i + 5];
      rec.v = buf[i + 6];
      rec.vw = buf[i + 7];
      int embed = buf[i + 8];
      i += 9;
      if (embed < 0 || i + (size_t)embed > buf.size()) break;
      rec.exact.assign(buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + embed);
      i += (size_t)embed;
      recs.push_back(std::move(rec));
    }
  }
  std::sort(recs.begin(), recs.end(), [](const TwinRec& a, const TwinRec& b) {
    if (a.deg != b.deg) return a.deg < b.deg;
    if (a.part != b.part) return a.part < b.part;
    if (a.h1 != b.h1) return a.h1 < b.h1;
    if (a.h2 != b.h2) return a.h2 < b.h2;
    if (a.exact != b.exact) return a.exact < b.exact;
    return a.v < b.v;
  });

  std::vector<int> local_pairs;
  for (size_t i = 0; i < recs.size();) {
    size_t j = i + 1;
    while (j < recs.size() && recs[j].deg == recs[i].deg && recs[j].part == recs[i].part &&
           recs[j].h1 == recs[i].h1 && recs[j].h2 == recs[i].h2 && recs[j].exact == recs[i].exact) {
      j++;
    }
    int anchor = recs[i].v;
    int64_t aw = recs[i].vw;
    for (size_t t = i + 1; t < j; ++t) {
      if (aw + recs[t].vw <= c_max) {
        local_pairs.push_back(recs[t].v);
        local_pairs.push_back(anchor);
        aw += recs[t].vw;
      } else {
        anchor = recs[t].v;
        aw = recs[t].vw;
      }
    }
    i = j;
  }

  std::vector<int> all;
  allgatherv_ints(g, local_pairs, all, true);
  int total = (int)all.size();

  std::vector<int> parent(n), weight(n);
  for (int v = 0; v < n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, g.vw[v]);
  }
  for (int i = 0; i + 1 < total; i += 2) {
    int v = all[i], a = all[i + 1];
    if (v < 0 || v >= n || a < 0 || a >= n || v == a) continue;
    if (parent[v] != v || parent[a] != a || !same_part(g, opt, v, a)) continue;
    if ((int64_t)weight[a] + weight[v] > c_max) continue;
    parent[v] = a;
    weight[a] += weight[v];
  }
  flatten_parent(parent);
  return contract_parents(std::move(g), std::move(parent), std::move(weight), {}, info);
}

DistGraph coarsen_once_impl(const DistGraph& src, const RunOpts& opt, CoarsenInfo& info);

template <typename LevelFn>
bool apply_pre_contraction_pass(const DistGraph& g, const RunOpts& opt, CoarsenInfo& info,
                                LevelFn&& contract_fn, bool RunOpts::*flag_ptr,
                                DistGraph& out_graph) {
  CoarsenInfo pre;
  DistGraph cg = contract_fn(g, opt, pre);
  if (!pre.shrunk || cg.n <= 0 || cg.n >= g.n) return false;

  RunOpts next = opt;
  next.*flag_ptr = false;
  CoarsenInfo ci;
  out_graph = coarsen_once_impl(cg, next, ci);
  info = ci;
  info.coarse_of.assign(g.n, 0);
  for (int v = 0; v < g.n; ++v) {
    int c = (v < (int)pre.coarse_of.size()) ? pre.coarse_of[v] : -1;
    info.coarse_of[v] = (c >= 0 && c < (int)ci.coarse_of.size()) ? ci.coarse_of[c] : 0;
  }
  info.migrate += pre.migrate;
  info.rated_merges += pre.rated_merges;
  info.fallback_merges += pre.fallback_merges;
  info.intra_node_merges += pre.intra_node_merges;
  info.inter_node_merges += pre.inter_node_merges;
  info.shrunk = info.ncoarse < g.n;
  return true;
}

std::vector<uint64_t> compute_lsh_min_hashes(const DistGraph& g, uint64_t seed) {
  std::vector<uint64_t> hash(g.n, 0);
  int rank = g.rank;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    uint64_t h = ~0ull;
    bool any = false;
    for (int e : g.inc_span(v - g.v0[rank])) {
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
      any = true;
      h = std::min(h, mix_net(e, seed));
    }
    hash[v] = any ? h : mix_net(v + 17, seed);
  }
  MPI_Allreduce(MPI_IN_PLACE, hash.data(), g.n, MPI_UNSIGNED_LONG_LONG, MPI_SUM, g.comm);
  return hash;
}

std::vector<char> mark_seam_nets_for_level(const DistGraph& g, const std::string& seam_mode) {
  if (seam_mode == "full") return {};
  std::vector<char> seam_net(std::max(1, g.nnets), 0);
  std::vector<int> local_cols(g.nnets, 0);
  auto mark = [&](int e, IntSpan pins) {
    int cols = 0;
    for (int v : pins)
      if (v >= 0 && v < g.n) cols |= 1 << (block_owner(g, v) & 1);
    local_cols[e] |= cols;
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) mark(g.owned_ids[i], g.owned_span(i));
  for (int i = 0; i < (int)g.hub_ids.size(); ++i)
    mark(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});
  std::vector<int> all_cols(g.nnets, 0);
  if (g.nnets > 0)
    MPI_Allreduce(local_cols.data(), all_cols.data(), g.nnets, MPI_INT, MPI_BOR, g.comm);
  for (int e = 0; e < g.nnets; ++e)
    if (all_cols[e] == 3) seam_net[e] = 1;
  return seam_net;
}

SmallPins collect_small_pins_for_level(DistGraph& g) {
  const int rank = g.rank;
  const int nr = g.nranks;
  std::vector<std::vector<int>> ship(nr);
  std::vector<NetMsg> mcasts;
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (g.net_sz(e) < 2 || g.net_sz(e) > g.tau_net) continue;
    auto op = g.owned_span(i);
    std::vector<char> seen(nr, 0);
    for (int v : op) {
      if (v < 0 || v >= g.n) continue;
      int d = block_owner(g, v);
      if (d == rank || seen[d]) continue;
      seen[d] = 1;
    }
    if (g.topo_dedup) {
      NetMsg msg;
      msg.key = e;
      msg.payload.reserve(2 + op.size());
      msg.payload.push_back(e);
      msg.payload.push_back(op.size());
      msg.payload.insert(msg.payload.end(), op.begin(), op.end());
      for (int d = 0; d < nr; ++d)
        if (seen[d]) msg.dest_ranks.push_back(d);
      if (!msg.dest_ranks.empty()) mcasts.push_back(std::move(msg));
    } else {
      for (int d = 0; d < nr; ++d) {
        if (!seen[d]) continue;
        ship[d].push_back(e);
        ship[d].push_back(op.size());
        ship[d].insert(ship[d].end(), op.begin(), op.end());
      }
    }
  }
  std::vector<std::vector<int>> recv;
  if (g.topo_dedup) alltoallv_net_multicast(g, mcasts, recv);
  else alltoallv_ints(g, ship, recv);
  auto pins = small_lists(g);
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i < buf.size();) {
      int e = buf[i++];
      int len = buf[i++];
      if (i + (size_t)len > buf.size()) break;
      pins.add_recv(g, e, buf.data() + i, len);
      i += len;
    }
  }
  return pins;
}

void find_global_hub_min_two(const DistGraph& g, std::vector<int>& glob_min,
                             std::vector<int>& glob_sec) {
  std::vector<int> loc_min(g.nnets, INT_MAX), loc_sec(g.nnets, INT_MAX);
  bool any_hub = false;
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    any_hub = true;
    int e = g.hub_ids[i];
    for (int v : g.hub_pins[i]) {
      if (v < loc_min[e]) {
        loc_sec[e] = loc_min[e];
        loc_min[e] = v;
      } else if (v < loc_sec[e] && v != loc_min[e]) {
        loc_sec[e] = v;
      }
    }
  }
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (g.net_sz(e) <= g.tau_net) continue;
    any_hub = true;
    for (int v : g.owned_span(i)) {
      if (v < loc_min[e]) {
        loc_sec[e] = loc_min[e];
        loc_min[e] = v;
      } else if (v < loc_sec[e] && v != loc_min[e]) {
        loc_sec[e] = v;
      }
    }
  }
  int hub_flag = any_hub ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &hub_flag, 1, MPI_INT, MPI_MAX, g.comm);
  glob_min.assign(g.nnets, INT_MAX);
  glob_sec.assign(g.nnets, INT_MAX);
  if (hub_flag && g.nnets > 0) {
    MPI_Allreduce(loc_min.data(), glob_min.data(), g.nnets, MPI_INT, MPI_MIN, g.comm);
    std::vector<int> sec_send(g.nnets, INT_MAX);
    for (int e = 0; e < g.nnets; ++e) {
      int a = loc_min[e], b = loc_sec[e];
      if (a == glob_min[e]) a = INT_MAX;
      if (b == glob_min[e]) b = INT_MAX;
      sec_send[e] = std::min(a, b);
    }
    MPI_Allreduce(sec_send.data(), glob_sec.data(), g.nnets, MPI_INT, MPI_MIN, g.comm);
  }
}

std::vector<int> build_hub_chunk_partners(const DistGraph& g, const RunOpts& opt) {
  std::vector<int> hub_chunk_partner;
  if (!opt.hub_chunk || g.hub_ids.empty()) return hub_chunk_partner;
  const int rank = g.rank;
  hub_chunk_partner.assign(g.n, -1);
  const int csz = std::max(8, std::min(64, g.hub_cap));
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= g.tau_net) continue;
    std::vector<int> loc_p;
    for (int v : g.hub_pins[i]) {
      if (v < g.v0[rank] || v >= g.v0[rank + 1]) continue;
      int li = v - g.v0[rank];
      bool has_small = false;
      for (int en : g.inc_span(li))
        if (en >= 0 && en < g.nnets && g.net_sz(en) >= 2 && g.net_sz(en) <= g.tau_net)
          has_small = true;
      if (!has_small) loc_p.push_back(v);
    }
    const int mh_k = std::min(8, std::max(0, opt.minhash_chunk));
    std::unordered_map<int, std::array<double, 8>> mh_sig;
    if (mh_k > 0) {
      mh_sig.reserve(loc_p.size() * 2 + 1);
      for (int v : loc_p) {
        std::array<double, 8> sig;
        sig.fill(1e30);
        int li = v - g.v0[rank];
        for (int en : g.inc_span(li)) {
          if (en < 0 || en >= g.nnets || g.net_sz(en) <= g.tau_net) continue;
          double w_eff = (double)std::max(1, g.net_wt(en)) / (double)std::max(1, g.net_sz(en) - 1);
          for (int k = 0; k < mh_k; ++k) {
            uint64_t rbits = mix_net(en, opt.seed ^ ((uint64_t)(k + 1) * 0x9e3779b97f4a7c15ull));
            double u = ((double)((rbits >> 11) + 1ULL)) * (1.0 / 9007199254740994.0);
            double val = -std::log(u) / w_eff;
            if (val < sig[k]) sig[k] = val;
          }
        }
        mh_sig[v] = sig;
      }
    }
    std::sort(loc_p.begin(), loc_p.end(), [&](int a, int b) {
      if (opt.preserve_part && (int)g.part.size() == g.n && g.part[a] != g.part[b])
        return g.part[a] < g.part[b];
      if (mh_k > 0) {
        const auto& sa = mh_sig[a];
        const auto& sb = mh_sig[b];
        for (int k = 0; k < mh_k; ++k) {
          if (sa[k] != sb[k]) return sa[k] < sb[k];
        }
      }
      uint64_t ka = mix_net(a, opt.seed ^ (uint64_t)e);
      uint64_t kb = mix_net(b, opt.seed ^ (uint64_t)e);
      if (ka != kb) return ka < kb;
      return a < b;
    });
    for (size_t beg = 0; beg < loc_p.size(); beg += (size_t)csz) {
      size_t end = std::min(loc_p.size(), beg + (size_t)csz);
      for (size_t j = beg; j + 1 < end; j += 2) {
        int u = loc_p[j], w = loc_p[j + 1];
        if (hub_chunk_partner[u] < 0 && hub_chunk_partner[w] < 0 && same_part(g, opt, u, w)) {
          hub_chunk_partner[u] = w;
          hub_chunk_partner[w] = u;
        }
      }
    }
  }
  return hub_chunk_partner;
}

void sync_isolate_and_seam_flags(const DistGraph& g, const std::string& seam_mode,
                                 std::vector<char>& isolate, std::vector<char>& seam_v) {
  std::vector<int> iso(g.n), sm(g.n), iso_o(g.n), sm_o(g.n);
  for (int v = 0; v < g.n; ++v) {
    iso[v] = isolate[v] ? 1 : 0;
    sm[v] = seam_v[v] ? 1 : 0;
  }
  MPI_Allreduce(iso.data(), iso_o.data(), g.n, MPI_INT, MPI_MAX, g.comm);
  if (seam_mode != "full")
    MPI_Allreduce(sm.data(), sm_o.data(), g.n, MPI_INT, MPI_MAX, g.comm);
  for (int v = 0; v < g.n; ++v) {
    isolate[v] = (char)iso_o[v];
    if (seam_mode != "full") seam_v[v] = (char)sm_o[v];
  }
}

void run_match_coarsen_arbitration(DistGraph& g, const RunOpts& opt, int c_max,
                                   const SmallPins& pins, const std::vector<Proposal>& mine,
                                   const std::vector<Proposal>& props,
                                   const std::vector<char>& isolate, std::vector<int>& parent,
                                   std::vector<int>& weight, CoarsenInfo& info) {
  const int rank = g.rank;
  int rated = 0;
  if (rank == 0) greedy_pairs(g, opt, g.n, g.vw, parent, weight, props, c_max, opt.seed, rated);
  MPI_Bcast(parent.data(), g.n, MPI_INT, 0, g.comm);
  MPI_Bcast(weight.data(), g.n, MPI_INT, 0, g.comm);
  g.comm_ints += 2LL * g.n;
  MPI_Bcast(&rated, 1, MPI_INT, 0, g.comm);
  if (opt.twohop_dist) {
    rated += apply_twohop_dist(g, opt, c_max, parent, weight, mine, isolate, true);
  }
  int singletons = 0;
  for (int v = 0; v < g.n; ++v)
    if (parent[v] == v && weight[v] == std::max(1, g.vw[v])) singletons++;
  if (singletons * 5 > g.n * 4) {
    std::vector<char> single(g.n, 0);
    for (int v = 0; v < g.n; ++v)
      if (parent[v] == v && weight[v] == std::max(1, g.vw[v])) single[v] = 1;
    std::vector<Proposal> hop_props;
    for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
      std::vector<int> nbr;
      for (int id : g.loc_span(v - g.v0[rank])) {
        int sz = g.loc_net_sz(id);
        if (id < 0 || sz < 2 || sz > g.tau_net) continue;
        if (!pins.has(id)) continue;
        const int* pb = nullptr;
        const int* pe = nullptr;
        pins.span(g, id, pb, pe);
        for (const int* it_p = pb; it_p != pe; ++it_p) {
          int u = *it_p;
          if (u != v && u >= 0 && u < g.n && single[u]) nbr.push_back(u);
        }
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
    if (rank == 0)
      greedy_pairs(g, opt, g.n, g.vw, parent, weight, hop_all, c_max, opt.seed, extra);
    MPI_Bcast(parent.data(), g.n, MPI_INT, 0, g.comm);
    MPI_Bcast(weight.data(), g.n, MPI_INT, 0, g.comm);
    g.comm_ints += 2LL * g.n;
    MPI_Bcast(&extra, 1, MPI_INT, 0, g.comm);
    rated += extra;
  }
  info.rated_merges = rated;
  info.fallback_merges = 0;
}

DistGraph coarsen_once_impl(const DistGraph& src, const RunOpts& opt, CoarsenInfo& info) {
  DistGraph g = src;
  g.cuda_mpi = opt.cuda_mpi;
  g.gpu_contract = opt.gpu_contract;
  info = CoarsenInfo();
  info.coarse_of.assign(g.n, 0);
  if (g.n <= 1) {
    info.ncoarse = g.n;
    return g;
  }
  DistGraph pre_out;
  if (opt.twin_contract && g.n > opt.core &&
      apply_pre_contraction_pass(g, opt, info, twin_contract_level, &RunOpts::twin_contract,
                                 pre_out)) {
    return pre_out;
  }
  if (opt.spoke_contract && g.n > opt.core &&
      apply_pre_contraction_pass(g, opt, info, spoke_contract_level, &RunOpts::spoke_contract,
                                 pre_out)) {
    return pre_out;
  }

  const int rank = g.rank;
  const bool lsh = opt.coarsen == "lsh";
  const bool ldh = opt.coarsen == "ldh";
  const bool do_match = opt.coarsen == "match";
  const bool do_agg = opt.coarsen == "agg";
  const bool do_lp = opt.coarsen == "lp";
  const bool seeded_tie = do_match;
  int c_max = c_max_of(total_weight(g));
  if (opt.cmax_mode == "level" || do_match || do_agg || do_lp)
    c_max = level_cap_of(g, std::max(1, opt.core));
  if (opt.gpu_hub_sample > 0) {
    int glob_cap = c_max_of(total_weight(g));
    int relaxed = (c_max > glob_cap / 16) ? glob_cap : (c_max * 16);
    c_max = std::min(glob_cap, std::max(c_max, std::max(32, relaxed)));
  }

  std::vector<uint64_t> hash = lsh ? compute_lsh_min_hashes(g, opt.seed) : std::vector<uint64_t>(g.n, 0);
  std::vector<char> seam_net = mark_seam_nets_for_level(g, opt.seam);
  SmallPins pins = collect_small_pins_for_level(g);

  std::vector<int> seeded_best, seeded_second;
  if (opt.scale_hubs || (!do_agg && !do_lp && (opt.hub_anchor_k > 0 || opt.hub_chunk || do_match)))
    seeded_hub_pick(g, opt.seed, seeded_best, seeded_second);
  if (do_agg || do_lp)
    return cluster_rounds(std::move(g), opt, info, c_max, std::move(pins), seam_net, do_lp,
                          seeded_best, seeded_second);

  std::vector<int> glob_min, glob_sec;
  find_global_hub_min_two(g, glob_min, glob_sec);

  std::vector<double> eff_mult;
  if (opt.eff_res > 0 && g.n > 2 && g.nnets > 0) {
    eff_mult = compute_eff_res_multipliers(g, std::max(1, opt.eff_res_iters), opt.eff_res_alpha,
                                           opt.seed);
  }
  std::vector<int> hub_chunk_partner = build_hub_chunk_partners(g, opt);

  std::vector<char> isolate(g.n, 0), seam_v(g.n, 0);
  std::vector<Proposal> mine;
  int local_hub_only = 0;
  TouchAcc acc(g.n);
  const int n_space = g.loc_n_nets();
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    acc.begin();
    int best_id = -1, best_hub_gid = -1;
    int64_t best_add = -1, best_hub_add = -1;
    bool any_small = false, on_seam = false;
    for (int id : g.loc_span(li)) {
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz < 2) continue;
      int gid = g.loc_net_gid(id);
      if (gid >= 0 && gid < (int)seam_net.size() && seam_net[gid]) on_seam = true;
      int64_t add = eff_net_add(gid, sz, g.loc_net_wt(id), eff_mult);
      if (sz <= g.tau_net) {
        any_small = true;
        if (add > best_add || (add == best_add && (best_id < 0 || gid < g.loc_net_gid(best_id)))) {
          best_add = add;
          best_id = id;
        }
      } else if (add > best_hub_add || (add == best_hub_add && (best_hub_gid < 0 || gid < best_hub_gid))) {
        best_hub_add = add;
        best_hub_gid = gid;
      }
    }
    int best_hub = best_hub_gid;
    if (!any_small && best_hub < 0) isolate[v] = 1;
    if (!any_small && best_hub >= 0) local_hub_only++;
    if (on_seam) seam_v[v] = 1;
    if (opt.seam == "seam" && !on_seam) continue;
    if (any_small) {
      for (int id : g.loc_span(li)) {
        int sz = g.loc_net_sz(id);
        if (id < 0 || id >= n_space || sz < 2 || sz > g.tau_net) continue;
        if (ldh && id != best_id) continue;
        if (!pins.has(id)) continue;
        int gid = g.loc_net_gid(id);
        int64_t add = eff_net_add(gid, sz, g.loc_net_wt(id), eff_mult);
        const int* pb = nullptr;
        const int* pe = nullptr;
        pins.span(g, id, pb, pe);
        for (const int* it_p = pb; it_p != pe; ++it_p) {
          int u = *it_p;
          if (u == v || u < 0 || u >= g.n) continue;
          if (!same_part(g, opt, v, u)) continue;
          acc.add(u, add);
        }
      }
    }
    if (!hub_chunk_partner.empty() && hub_chunk_partner[v] >= 0) {
      int u = hub_chunk_partner[v];
      if (u != v && same_part(g, opt, v, u)) acc.add(u, std::max<int64_t>(1, best_hub_add));
    } else if (opt.scale_hubs && best_hub >= 0 && best_hub < (int)seeded_best.size()) {
      int u = seeded_best[best_hub];
      int u2 = best_hub < (int)seeded_second.size() ? seeded_second[best_hub] : INT_MAX;
      if (u == v) u = u2;
      if (u != INT_MAX && u >= 0 && u < g.n && u != v && same_part(g, opt, v, u))
        acc.add(u, best_hub_add);
    }
    int target = -1, tw = 0;
    int64_t ts = 0;
    bool any = false;
    int my_col = block_owner(g, v) & 1;
    for (int u : acc.touched) {
      int64_t sc = acc.acc[(size_t)u];
      if (!same_part(g, opt, v, u)) continue;
      if (lsh && hash[u] != hash[v]) continue;
      if (opt.seam == "column" && (block_owner(g, u) & 1) != my_col) continue;
      int wu = g.vw[u];
      if ((int64_t)g.vw[v] + wu > c_max) continue;
      bool better;
      if (!seeded_tie) {
        better = !any || sc > ts ||
                 (sc == ts && (wu < tw || (wu == tw && u < target)));
      } else {
        uint64_t ku = mix_net(u, opt.seed);
        uint64_t kt = any ? mix_net(target, opt.seed) : ~0ull;
        better = !any || sc > ts || (sc == ts && ku < kt);
      }
      if (better) {
        any = true;
        target = u;
        ts = sc;
        tw = wu;
      }
    }
    if (!any && !any_small && best_hub >= 0) {
      int u = glob_min[best_hub];
      int u2 = glob_sec[best_hub];
      if (!hub_chunk_partner.empty() && hub_chunk_partner[v] >= 0) {
        u = hub_chunk_partner[v];
        u2 = INT_MAX;
      } else if ((opt.scale_hubs || seeded_tie) && best_hub < (int)seeded_best.size()) {
        u = seeded_best[best_hub];
        u2 = best_hub < (int)seeded_second.size() ? seeded_second[best_hub] : INT_MAX;
      }
      if (u == v) u = u2;
      if (u != INT_MAX && u != v && same_part(g, opt, v, u) && (int64_t)g.vw[v] + g.vw[u] <= c_max) {
        if (!(lsh && hash[u] != hash[v]) &&
            !(opt.seam == "column" && (block_owner(g, u) & 1) != my_col)) {
          any = true;
          target = u;
          ts = best_hub_add;
        }
      }
    }
    if (any) mine.push_back({v, target, ts, g.vw[v]});
  }

  if (opt.schema == "owner")
    return owner_match_level(std::move(g), opt, info, c_max, mine, isolate, seam_net);

  std::vector<Proposal> props = gather_proposals(g, mine);
  sync_isolate_and_seam_flags(g, opt.seam, isolate, seam_v);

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
    run_match_coarsen_arbitration(g, opt, c_max, pins, mine, props, isolate, parent, weight, info);
  } else {
    if (rank == 0) {
      std::vector<int> owner(g.n);
      for (int v = 0; v < g.n; ++v) owner[v] = block_owner(g, v);
      Accepted acc_res = accept_all(g, opt, g.n, g.vw, props, c_max, opt.fallback, opt.isolates,
                                    isolate, seam_v, hash, owner, opt.seam, lsh, merge_limit);
      parent.swap(acc_res.parent);
      weight.swap(acc_res.weight);
      info.rated_merges = acc_res.rated_merges;
      info.fallback_merges = acc_res.fallback_merges;
    }
    MPI_Bcast(parent.data(), g.n, MPI_INT, 0, g.comm);
    MPI_Bcast(weight.data(), g.n, MPI_INT, 0, g.comm);
    g.comm_ints += 2LL * g.n;
    int counts_m[2] = {info.rated_merges, info.fallback_merges};
    MPI_Bcast(counts_m, 2, MPI_INT, 0, g.comm);
    info.rated_merges = counts_m[0];
    info.fallback_merges = counts_m[1];
  }
  int hub_only_all = 0;
  MPI_Allreduce(&local_hub_only, &hub_only_all, 1, MPI_INT, MPI_SUM, g.comm);
  info.hub_only = hub_only_all;
  int local_unmatched = 0;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v)
    if (!isolate[v] && parent[v] == v) local_unmatched++;
  int unmatched_all = 0;
  MPI_Allreduce(&local_unmatched, &unmatched_all, 1, MPI_INT, MPI_SUM, g.comm);
  info.unmatched_connected = unmatched_all;
  return contract_parents(std::move(g), std::move(parent), std::move(weight), seam_net, info,
                          !opt.net_dedup, opt.deg_owner, opt.seed);
}

DistGraph coarsen_once(const DistGraph& src, const RunOpts& opt, CoarsenInfo& info,
                       bool skip_dedup) {
  const bool cprof = (src.rank == 0) && (std::getenv("DIST_PATOH_PROFILE_COARSEN") != nullptr);
  auto t0 = std::chrono::steady_clock::now();
  RunOpts eff_opt = opt;
  if (skip_dedup) eff_opt.net_dedup = false;
  DistGraph out = coarsen_once_impl(src, eff_opt, info);
  auto t1 = std::chrono::steady_clock::now();
  if (eff_opt.net_dedup && info.shrunk && out.n > 0) dedup_compact_nets(out, opt.dedup_majority);
  if (cprof) {
    auto t2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[COARSEN_PROF] n=%d->%d impl=%.1fms dedup=%.1fms skip=%d\n",
                 src.n, out.n,
                 std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count(),
                 skip_dedup ? 1 : 0);
  }
  return out;
}

namespace {

void pack_isolated_roots_dist(const DistGraph& g, std::vector<int>& parent,
                              std::vector<int>& weight, int c_max) {
  const int n = g.n;
  const int nr = g.nranks;
  std::vector<uint8_t> has_ge2(n, 0);
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    int first_r = -1;
    bool multi = false;
    auto op = g.owned_span(i);
    for (int u : op) {
      if (u < 0 || u >= n) continue;
      int r = parent[u];
      if (first_r < 0) first_r = r;
      else if (r != first_r) { multi = true; break; }
    }
    if (multi) {
      for (int u : op) {
        if (u >= 0 && u < n) has_ge2[parent[u]] = 1;
      }
    }
  }
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    for (int u : g.hub_pins[i]) {
      if (u >= 0 && u < n) has_ge2[parent[u]] = 1;
    }
  }
  if (nr > 1) MPI_Allreduce(MPI_IN_PLACE, has_ge2.data(), n, MPI_UNSIGNED_CHAR, MPI_LOR, g.comm);

  int active_roots = 0;
  int64_t tot_w = 0;
  for (int v = 0; v < n; ++v) {
    if (parent[v] == v) {
      ++active_roots;
      tot_w += weight[v];
    }
  }
  const int iso_cap =
      std::min(c_max, std::max(2, (int)std::ceil(2.5 * (double)tot_w / std::max(1, active_roots))));
  for (int rk = 0; rk < nr; ++rk) {
    int cur = -1;
    for (int v = g.v0[rk]; v < g.v0[rk + 1]; ++v) {
      if (parent[v] != v || has_ge2[v]) continue;
      if (cur < 0 || (int64_t)weight[cur] + weight[v] > iso_cap) {
        cur = v;
      } else {
        parent[v] = cur;
        weight[cur] += weight[v];
      }
    }
  }
}

}  // namespace

DistGraph dist_linear_phg_coarsen_once(const DistGraph& src, const RunOpts& opt, int c_max,
                                       CoarsenInfo& info, int pass_seed) {
  DistGraph g = src;
  g.cuda_mpi = opt.cuda_mpi;
  g.gpu_contract = opt.gpu_contract;
  info = CoarsenInfo();
  info.coarse_of.assign(g.n, 0);
  if (g.n <= 2) {
    info.ncoarse = g.n;
    return g;
  }
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  const int v_beg = g.v0[rank], v_end = g.v0[rank + 1];
  const int max_net_sz = std::max(64, n / 4);

  std::vector<int> parent(n), weight(n);
  for (int v = 0; v < n; ++v) {
    parent[v] = v;
    weight[v] = std::max(1, g.vw[v]);
  }

  RunOpts round_opt = opt;
  round_opt.star_absorb = true;
  round_opt.star_sink_role = true;
  round_opt.schema = "owner";

  struct AnchorScore {
    int src = -1;
    int target = -1;
    int64_t w = 0;
  };

  // Exact 2-hop heavy-edge rating (same rule as serial phg_cluster_level):
  // every owned net with |e| <= tau_net is shipped once per level to the ranks
  // owning its pins (transient flat arena, freed with this function). Each
  // vertex then sums w(e)/(|e|-1) over all pins of all its small nets, so
  // multi-net overlap is seen without bloating RAM on large hub nets.
  const bool exact = opt.dist_fold_exact != 0 &&
                     g.inc_verts() == v_end - v_beg;
  SmallPins pins;
  if (exact) pins = collect_small_pins_for_level(g);
  const int n_space = g.loc_n_nets();
  auto is_exact_loc = [&](int id) -> bool {
    int sz = g.loc_net_sz(id);
    return exact && id >= 0 && id < n_space && sz >= 2 && sz <= g.tau_net &&
           sz <= max_net_sz && pins.has(id);
  };
  TouchAcc acc(exact ? n : 0);
  // Adds the exact contributions of local vertex v (member of root r) to acc.
  auto rate_member = [&](int v, int r) {
    for (int id : g.loc_span(v - v_beg)) {
      if (!is_exact_loc(id)) continue;
      const int* pb = nullptr;
      const int* pe = nullptr;
      pins.span(g, id, pb, pe);
      int64_t w_add = std::max<int64_t>(
          1, (1024LL * (int64_t)std::max(1, g.loc_net_wt(id))) /
                 std::max(1, g.loc_net_sz(id) - 1));
      for (const int* p = pb; p != pe; ++p) {
        int u = *p;
        if (u < 0 || u >= n) continue;
        int t = parent[u];
        if (t != r) acc.add(t, w_add);
      }
    }
  };

  int lvl_merges = 0;
  for (int pass = 0; pass < 3; ++pass) {
    const int round_id = pass_seed * 17 + pass;
    const bool sink_first = (pass >= 1 && lvl_merges * 4 < n);
    auto is_sink = [&](int v) -> bool {
      return ((mix_net(v, opt.seed + (uint64_t)round_id * 0x9e3779b97f4a7c15ull) ^
               (uint64_t)round_id) &
              1ull) == 0;
    };
    auto better_anchor = [&](int a, int b) -> bool {
      bool sa = is_sink(a), sb = is_sink(b);
      if (sa != sb) return sa;
      if (weight[a] != weight[b]) return weight[a] < weight[b];
      uint64_t ha = mix_net(a, opt.seed + (uint64_t)round_id);
      uint64_t hb = mix_net(b, opt.seed + (uint64_t)round_id);
      if (ha != hb) return ha < hb;
      return a < b;
    };

    std::vector<std::vector<int>> ship_scores(nr);
    std::vector<AnchorScore> local_scores;

    auto emit_pair_score = [&](int r, int a, int64_t w_add) {
      if (r < 0 || a < 0 || r == a || is_sink(r)) return;
      if ((int64_t)weight[r] + weight[a] > c_max) return;
      int own = block_owner(g, r);
      if (own == rank) {
        local_scores.push_back({r, a, w_add});
      } else if (own >= 0 && own < nr) {
        ship_scores[own].push_back(r);
        ship_scores[own].push_back(a);
        ship_scores[own].push_back((int)std::min<int64_t>(INT_MAX, w_add));
      }
    };

    std::vector<int> roots;
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int id = pins.use_loc ? (int)i : g.owned_ids[i];
      int sz = g.loc_net_sz(id);
      if (id < 0 || id >= n_space || sz < 2 || sz > max_net_sz) continue;
      if (is_exact_loc(id)) continue;
      roots.clear();
      for (int u : g.owned_span(i)) {
        if (u >= 0 && u < n) roots.push_back(parent[u]);
      }
      std::sort(roots.begin(), roots.end());
      roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
      if (roots.size() < 2) continue;

      int64_t w_net = (int64_t)std::max(1, g.loc_net_wt(id));
      int64_t w_add = std::max<int64_t>(1, (1024LL * w_net) / std::max(1, (int)roots.size() - 1));
      if (roots.size() <= 6) {
        bool any_sink = false;
        for (int u : roots) {
          if (is_sink(u)) { any_sink = true; break; }
        }
        for (int r : roots) {
          if (is_sink(r)) continue;
          for (int u : roots) {
            if (u == r) continue;
            if (!any_sink || is_sink(u)) emit_pair_score(r, u, w_add);
          }
        }
      } else {
        int a0 = -1, a1 = -1;
        for (int r : roots) {
          if (a0 < 0 || better_anchor(r, a0)) {
            a1 = a0;
            a0 = r;
          } else if (a1 < 0 || better_anchor(r, a1)) {
            a1 = r;
          }
        }
        for (int r : roots) {
          if (is_sink(r)) continue;
          if (r != a0) emit_pair_score(r, a0, w_add);
          else if (a1 >= 0) emit_pair_score(r, a1, w_add);
        }
      }
    }

    if (!g.hub_ids.empty()) {
      std::vector<std::vector<int>> ship_hub(nr);
      for (size_t i = 0; i < g.hub_ids.size(); ++i) {
        int e = g.hub_ids[i];
        if (e < 0 || e >= g.nnets || g.net_sz(e) < 2 || g.net_sz(e) > max_net_sz) continue;
        int la0 = -1, la1 = -1;
        for (int u : g.hub_pins[i]) {
          if (u < 0 || u >= n) continue;
          int r = parent[u];
          if (r == la0 || r == la1) continue;
          if (la0 < 0 || better_anchor(r, la0)) {
            la1 = la0;
            la0 = r;
          } else if (la1 < 0 || better_anchor(r, la1)) {
            la1 = r;
          }
        }
        int own = g.net_own(e);
        if (own >= 0 && own < nr && la0 >= 0) {
          ship_hub[own].push_back(e);
          ship_hub[own].push_back(la0);
          ship_hub[own].push_back(la1);
        }
      }
      std::vector<std::vector<int>> recv_hub;
      alltoallv_ints(g, ship_hub, recv_hub);
      std::vector<std::tuple<int, int, int>> owned_hub_anchors;
      for (int q = 0; q < nr; ++q) {
        const auto& buf = recv_hub[q];
        for (size_t k = 0; k + 2 < buf.size(); k += 3) {
          owned_hub_anchors.push_back({buf[k], buf[k + 1], buf[k + 2]});
        }
      }
      std::sort(owned_hub_anchors.begin(), owned_hub_anchors.end());
      std::vector<int> loc_anchors;
      for (size_t p = 0; p < owned_hub_anchors.size();) {
        int e = std::get<0>(owned_hub_anchors[p]);
        int a0 = -1, a1 = -1;
        while (p < owned_hub_anchors.size() && std::get<0>(owned_hub_anchors[p]) == e) {
          int cands[2] = {std::get<1>(owned_hub_anchors[p]), std::get<2>(owned_hub_anchors[p])};
          for (int c : cands) {
            if (c < 0 || c == a0 || c == a1) continue;
            if (a0 < 0 || better_anchor(c, a0)) {
              a1 = a0;
              a0 = c;
            } else if (a1 < 0 || better_anchor(c, a1)) {
              a1 = c;
            }
          }
          p++;
        }
        if (a0 >= 0 && a1 >= 0 && a0 != a1) {
          loc_anchors.push_back(e);
          loc_anchors.push_back(a0);
          loc_anchors.push_back(a1);
        }
      }
      std::vector<int> all_anchors;
      allgatherv_ints(g, loc_anchors, all_anchors);
      std::unordered_map<int, std::pair<int, int>> hmap;
      hmap.reserve(all_anchors.size() / 3 + 1);
      for (size_t k = 0; k + 2 < all_anchors.size(); k += 3) {
        hmap[all_anchors[k]] = {all_anchors[k + 1], all_anchors[k + 2]};
      }
      for (size_t i = 0; i < g.hub_ids.size(); ++i) {
        int e = g.hub_ids[i];
        auto it = hmap.find(e);
        if (it == hmap.end()) continue;
        int a0 = it->second.first, a1 = it->second.second;
        int64_t w_net = (int64_t)std::max(1, g.net_wt(e));
        int64_t w_add = std::max<int64_t>(1, (1024LL * w_net) / std::max(1, g.net_sz(e) - 1));
        for (int u : g.hub_pins[i]) {
          if (u < 0 || u >= n) continue;
          int r = parent[u];
          if (is_sink(r)) continue;
          if (r != a0) emit_pair_score(r, a0, w_add);
          else if (a1 >= 0) emit_pair_score(r, a1, w_add);
        }
      }
    }

    // Members whose root lives on another rank ship their exact partial
    // ratings to the root owner (only clusters spanning ranks pay traffic).
    if (exact) {
      for (int v = v_beg; v < v_end; ++v) {
        int r = parent[v];
        if (r >= v_beg && r < v_end) continue;
        if (is_sink(r)) continue;
        acc.begin();
        rate_member(v, r);
        for (int t : acc.touched) emit_pair_score(r, t, acc.acc[(size_t)t]);
      }
    }

    std::vector<std::vector<int>> recv_scores;
    alltoallv_ints(g, ship_scores, recv_scores);
    for (int q = 0; q < nr; ++q) {
      const auto& buf = recv_scores[q];
      for (size_t i = 0; i + 2 < buf.size(); i += 3) {
        local_scores.push_back({buf[i], buf[i + 1], (int64_t)buf[i + 2]});
      }
    }

    std::sort(local_scores.begin(), local_scores.end(), [](const AnchorScore& a, const AnchorScore& b) {
      if (a.src != b.src) return a.src < b.src;
      return a.target < b.target;
    });

    std::vector<Proposal> mine;
    if (exact) {
      // Bucket local members by their (local, non-sink) root.
      const int nloc = v_end - v_beg;
      std::vector<int> mstart((size_t)nloc + 1, 0), mlist;
      for (int v = v_beg; v < v_end; ++v) {
        int r = parent[v];
        if (r >= v_beg && r < v_end && parent[r] == r && !is_sink(r)) mstart[r - v_beg + 1]++;
      }
      for (int k = 0; k < nloc; ++k) mstart[k + 1] += mstart[k];
      mlist.resize((size_t)mstart[nloc]);
      {
        std::vector<int> fill(mstart.begin(), mstart.end() - 1);
        for (int v = v_beg; v < v_end; ++v) {
          int r = parent[v];
          if (r >= v_beg && r < v_end && parent[r] == r && !is_sink(r))
            mlist[(size_t)fill[r - v_beg]++] = v;
        }
      }
      size_t i = 0;
      for (int r = v_beg; r < v_end; ++r) {
        while (i < local_scores.size() && local_scores[i].src < r) i++;
        const int k = r - v_beg;
        if (mstart[k + 1] == mstart[k]) {
          while (i < local_scores.size() && local_scores[i].src == r) i++;
          continue;
        }
        acc.begin();
        for (int q = mstart[k]; q < mstart[k + 1]; ++q) rate_member(mlist[(size_t)q], r);
        while (i < local_scores.size() && local_scores[i].src == r) {
          if (local_scores[i].target != r) acc.add(local_scores[i].target, local_scores[i].w);
          i++;
        }
        int best_t = -1;
        int64_t best_s = -1;
        bool best_sink = false;
        uint64_t best_h = ~0ull;
        for (int t : acc.touched) {
          if (t == r || parent[t] != t) continue;
          if ((int64_t)weight[r] + weight[t] > c_max) continue;
          int64_t s = acc.acc[(size_t)t];
          bool sk = is_sink(t);
          uint64_t h = mix_net(t, opt.seed + (uint64_t)round_id);
          // Rank by exact 2-hop heavy-edge score (breaking ties by sink) so tight
          // community merges are preserved; switch to sink-first on later passes only
          // if earlier passes shrank <25%, breaking symmetric grid stalls (e.g. 3D FEM).
          bool better = best_t < 0;
          if (!better) {
            if (sink_first && sk != best_sink) better = sk;
            else better = (s > best_s || (s == best_s && (sk > best_sink || (sk == best_sink && h < best_h))));
          }
          if (better) {
            best_t = t;
            best_s = s;
            best_sink = sk;
            best_h = h;
          }
        }
        if (best_t >= 0) mine.push_back({r, best_t, best_s});
      }
    } else {
    for (size_t i = 0; i < local_scores.size();) {
      int r = local_scores[i].src;
      int best_t = -1;
      int64_t best_s = -1;
      while (i < local_scores.size() && local_scores[i].src == r) {
        int t = local_scores[i].target;
        int64_t sum_w = 0;
        while (i < local_scores.size() && local_scores[i].src == r && local_scores[i].target == t) {
          sum_w += local_scores[i].w;
          i++;
        }
        if (r >= v_beg && r < v_end && parent[r] == r && parent[t] == t &&
            (int64_t)weight[r] + weight[t] <= c_max) {
          if (sum_w > best_s || (sum_w == best_s && (best_t < 0 || t < best_t))) {
            best_s = sum_w;
            best_t = t;
          }
        }
      }
      if (best_t >= 0) mine.push_back({r, best_t, best_s});
    }
    }

    int mv = 0, jn = 0;
    int got = owner_pair_round(g, round_opt, mine, parent, weight, c_max, false, LLONG_MIN,
                               LLONG_MAX, mv, jn, round_id);
    info.rated_merges += got;
    lvl_merges += got;
    if (got == 0 && (pass >= 2 || lvl_merges * 4 >= n)) break;
  }

  pack_isolated_roots_dist(g, parent, weight, c_max);

  DistGraph out = contract_parents(std::move(g), std::move(parent), std::move(weight), {}, info,
                                   !opt.net_dedup, opt.deg_owner, opt.seed);
  if (opt.net_dedup && info.shrunk && out.n > 0) dedup_compact_nets(out, opt.dedup_majority);
  return out;
}

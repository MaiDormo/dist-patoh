#include "serial/experiments.hpp"

#include <algorithm>
#include <numeric>
#include <queue>
#include <random>

namespace {

int sat_bucket(int s) { return s <= 0 ? 0 : (s == 1 ? 1 : 2); }

int size_bucket(int net_size) {
  if (net_size <= 2) return 0;
  if (net_size <= 8) return 1;
  if (net_size <= 64) return 2;
  return 3;
}

uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

struct Find {
  std::vector<int> parent;
  explicit Find(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  int operator()(int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void unite(int a, int b) {
    a = (*this)(a);
    b = (*this)(b);
    if (a != b) parent[b] = a;
  }
};

void build_incidence(const Hypergraph& h, Hypergraph& g,
                     const std::vector<int>& pin_of) {
  std::vector<std::vector<int>> pins;
  std::vector<int> ew;
  for (int e = 0; e < h.nnets; ++e) {
    if (h.net_size(e) < 2) continue;
    std::vector<int> p;
    p.reserve(h.net_size(e));
    bool ok = true;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int a = pin_of[h.e_pins[t]];
      if (a < 0) {
        ok = false;
        break;
      }
      p.push_back(a);
    }
    if (!ok || (int)p.size() < 2) continue;
    pins.push_back(std::move(p));
    int w = (e < (int)h.e_w.size() && h.e_w[e] > 0) ? h.e_w[e] : 1;
    ew.push_back(w);
  }
  g.nnets = (int)pins.size();
  g.e_w = std::move(ew);
  g.e_ptr.assign(g.nnets + 1, 0);
  for (int e = 0; e < g.nnets; ++e) g.e_ptr[e + 1] = (int)pins[e].size();
  for (int e = 0; e < g.nnets; ++e) g.e_ptr[e + 1] += g.e_ptr[e];
  g.e_pins.assign(g.e_ptr[g.nnets], -1);
  for (int e = 0; e < g.nnets; ++e)
    for (size_t i = 0; i < pins[e].size(); ++i)
      g.e_pins[g.e_ptr[e] + (int)i] = pins[e][i];
  int nv = g.nverts;
  g.v_ptr.assign(nv + 1, 0);
  for (int v : g.e_pins) g.v_ptr[v + 1]++;
  for (int v = 0; v < nv; ++v) g.v_ptr[v + 1] += g.v_ptr[v];
  g.v_nets.assign(g.e_pins.size(), -1);
  std::vector<int> fill = g.v_ptr;
  for (int e = 0; e < g.nnets; ++e)
    for (int t = g.e_ptr[e]; t < g.e_ptr[e + 1]; ++t)
      g.v_nets[fill[g.e_pins[t]]++] = e;
  g.part.assign(nv, 0);
  recompute_sigma(g);
}

// One pass: components of nets with 2..tau pins. Merge canonical reps whose
// combined weight fits. `only_non_giant` skips the heaviest component.
int merge_cc(const Hypergraph& h, std::vector<int>& rep, std::vector<int>& cw,
             int& nclusters, int c_max, int tau, int stop_at,
             const std::vector<char>* dead_net, bool only_non_giant) {
  const int n = h.nverts;
  if (n <= 1 || tau < 2 || nclusters <= stop_at) return 0;
  Find find(n);
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz < 2 || esz > tau) continue;
    if (dead_net && (*dead_net)[e]) continue;
    int base = h.e_pins[h.e_ptr[e]];
    for (int t = h.e_ptr[e] + 1; t < h.e_ptr[e + 1]; ++t)
      find.unite(base, h.e_pins[t]);
  }
  struct Item {
    int root, rep, v;
  };
  std::vector<Item> items;
  items.reserve(n);
  for (int v = 0; v < n; ++v) items.push_back({find(v), rep[v], v});
  std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    if (a.root != b.root) return a.root < b.root;
    if (a.rep != b.rep) return a.rep < b.rep;
    return a.v < b.v;
  });
  int giant_root = -1;
  if (only_non_giant) {
    int best = 0, run = 0, prev = -1;
    for (const Item& it : items) {
      if (it.root != prev) {
        if (run > best) {
          best = run;
          giant_root = prev;
        }
        prev = it.root;
        run = 0;
      }
      ++run;
    }
    if (run > best) giant_root = prev;
  }
  int merged = 0;
  size_t i = 0;
  while (i < items.size()) {
    size_t j = i;
    while (j < items.size() && items[j].root == items[i].root) ++j;
    // A cluster rep can have members outside this component. Moving the rep
    // itself would drag those members in, change a cut the component did not
    // touch, and charge their weight against c_max.
    if (items[i].root != giant_root && j - i >= 2) {
      int anchor = items[i].rep;
      long long extra = 0;
      int drop = 0;
      for (size_t t = i; t < j;) {
        size_t u = t;
        int r = items[t].rep;
        long long inside = 0;
        while (u < j && items[u].rep == r) {
          int v = items[u].v;
          int w = (v >= 0 && v < (int)h.v_w.size()) ? h.v_w[v] : 1;
          inside += w;
          ++u;
        }
        if (r != anchor) {
          extra += inside;
          if (r >= 0 && r < (int)cw.size() && (long long)cw[r] == inside) ++drop;
        }
        t = u;
      }
      long long have = (anchor >= 0 && anchor < (int)cw.size()) ? cw[anchor] : 0;
      if (extra > 0 && have + extra <= c_max && nclusters - drop >= stop_at) {
        for (size_t t = i; t < j; ++t) {
          int v = items[t].v;
          int r = items[t].rep;
          if (r == anchor || v < 0 || v >= n) continue;
          int w = (v < (int)h.v_w.size()) ? h.v_w[v] : 1;
          if (r >= 0 && r < (int)cw.size()) cw[r] = std::max(0, cw[r] - w);
          if (anchor >= 0 && anchor < (int)cw.size()) cw[anchor] += w;
          rep[v] = anchor;
        }
        nclusters -= drop;
        merged += drop;
      }
    }
    i = j;
  }
  return merged;
}

// Weighted undirected graph for Louvain. adj lists both directions; a self
// loop is kept in self[i], not in adj.
struct WGraph {
  int n = 0;
  std::vector<int64_t> ptr;
  std::vector<int> adj;
  std::vector<double> w;
  std::vector<double> self;
};

struct LouvainLevel {
  const WGraph& g;
  std::vector<int> comm;
  std::vector<double> k, tot, in;
  double m2 = 0;
  LouvainLevel(const WGraph& g_) : g(g_) {
    comm.resize(g.n);
    std::iota(comm.begin(), comm.end(), 0);
    k.assign(g.n, 0.0);
    for (int i = 0; i < g.n; ++i) {
      double s = g.self[i];
      for (int64_t t = g.ptr[i]; t < g.ptr[i + 1]; ++t) s += g.w[t];
      k[i] = s;
      m2 += s;
    }
    tot = k;
    in = g.self;
  }
  double modularity() const {
    if (m2 <= 0) return 0.0;
    double q = 0.0;
    for (int c = 0; c < g.n; ++c)
      if (tot[c] > 0) q += in[c] / m2 - (tot[c] / m2) * (tot[c] / m2);
    return q;
  }
  // Returns the modularity after local moving.
  double run(std::mt19937_64& rng, double min_gain) {
    if (m2 <= 0) return 0.0;
    std::vector<int> order(g.n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> nw(g.n, -1.0);
    std::vector<int> touched;
    double cur = modularity();
    for (int pass = 0; pass < 64; ++pass) {
      int moves = 0;
      for (int i : order) {
        if (k[i] <= 0) continue;
        int old = comm[i];
        touched.clear();
        nw[old] = 0.0;
        touched.push_back(old);
        for (int64_t t = g.ptr[i]; t < g.ptr[i + 1]; ++t) {
          int c = comm[g.adj[t]];
          if (nw[c] < 0) {
            nw[c] = 0.0;
            touched.push_back(c);
          }
          nw[c] += g.w[t];
        }
        tot[old] -= k[i];
        in[old] -= 2.0 * nw[old] + g.self[i];
        int best = old;
        double best_gain = nw[old] - tot[old] * k[i] / m2;
        for (int c : touched) {
          double gain = nw[c] - tot[c] * k[i] / m2;
          if (gain > best_gain) {
            best_gain = gain;
            best = c;
          }
        }
        tot[best] += k[i];
        in[best] += 2.0 * nw[best] + g.self[i];
        comm[i] = best;
        if (best != old) ++moves;
        for (int c : touched) nw[c] = -1.0;
      }
      double next = modularity();
      if (moves == 0 || next - cur < min_gain) {
        cur = next;
        break;
      }
      cur = next;
    }
    return cur;
  }
};

// Dense renumbering of comm in node order. Returns the count.
int renumber(std::vector<int>& comm) {
  int hi = 0;
  for (int c : comm) hi = std::max(hi, c + 1);
  std::vector<int> id(hi, -1);
  int nc = 0;
  for (int& c : comm) {
    if (id[c] < 0) id[c] = nc++;
    c = id[c];
  }
  return nc;
}

WGraph aggregate(const WGraph& g, const std::vector<int>& comm, int nc) {
  std::vector<int> start(nc + 1, 0), members(g.n);
  for (int i = 0; i < g.n; ++i) start[comm[i] + 1]++;
  for (int c = 0; c < nc; ++c) start[c + 1] += start[c];
  {
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < g.n; ++i) members[fill[comm[i]]++] = i;
  }
  WGraph a;
  a.n = nc;
  a.ptr.assign(nc + 1, 0);
  a.self.assign(nc, 0.0);
  std::vector<double> acc(nc, 0.0);
  std::vector<char> seen(nc, 0);
  std::vector<int> touched;
  for (int c = 0; c < nc; ++c) {
    touched.clear();
    for (int s = start[c]; s < start[c + 1]; ++s) {
      int i = members[s];
      a.self[c] += g.self[i];
      for (int64_t t = g.ptr[i]; t < g.ptr[i + 1]; ++t) {
        int d = comm[g.adj[t]];
        if (d == c) {
          a.self[c] += g.w[t];
          continue;
        }
        if (!seen[d]) {
          seen[d] = 1;
          touched.push_back(d);
        }
        acc[d] += g.w[t];
      }
    }
    std::sort(touched.begin(), touched.end());
    for (int d : touched) {
      a.adj.push_back(d);
      a.w.push_back(acc[d]);
      acc[d] = 0.0;
      seen[d] = 0;
    }
    a.ptr[c + 1] = (int64_t)a.adj.size();
  }
  return a;
}

const int* g_dom = nullptr;
int g_dom_n = 0;
int g_level = 0;
int g_local = 0;
bool g_dom_filter = false;
int64_t g_cross_rejected = 0;
int64_t g_cross_accepted = 0;

bool g_trans_on = false;
TransStats g_trans;

}  // namespace

ActiveSplit split_isolates(const Hypergraph& h) {
  ActiveSplit s;
  const int n = h.nverts;
  s.active_of.assign(n, -1);
  std::vector<char> iso(n, 1);
  for (int e = 0; e < h.nnets; ++e) {
    if (h.net_size(e) < 2) continue;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      if (v >= 0 && v < n) iso[v] = 0;
    }
  }
  for (int v = 0; v < n; ++v) {
    if (iso[v]) s.isolates.push_back(v);
    else {
      s.active_of[v] = (int)s.old_of.size();
      s.old_of.push_back(v);
    }
  }
  Hypergraph& g = s.active;
  g.nverts = (int)s.old_of.size();
  g.v_w.resize(g.nverts);
  for (int i = 0; i < g.nverts; ++i) {
    int old = s.old_of[i];
    g.v_w[i] = (old < (int)h.v_w.size() && h.v_w[old] > 0) ? h.v_w[old] : 1;
  }
  if (g.nverts > 0) build_incidence(h, g, s.active_of);
  else {
    g.nnets = 0;
    g.e_ptr.assign(1, 0);
    g.v_ptr.assign(1, 0);
  }
  return s;
}

void binpack_isolates(std::vector<int>& part, const std::vector<int>& weight,
                      const std::vector<int>& isolates) {
  if (isolates.empty() || part.empty()) return;
  std::vector<char> skip(part.size(), 0);
  for (int v : isolates)
    if (v >= 0 && v < (int)skip.size()) skip[v] = 1;
  int w0 = 0, w1 = 0;
  for (int v = 0; v < (int)part.size(); ++v) {
    if (skip[v]) continue;
    int w = (v < (int)weight.size() && weight[v] > 0) ? weight[v] : 1;
    if (part[v] == 0) w0 += w;
    else w1 += w;
  }
  std::vector<int> order = isolates;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    int wa = (a < (int)weight.size() && weight[a] > 0) ? weight[a] : 1;
    int wb = (b < (int)weight.size() && weight[b] > 0) ? weight[b] : 1;
    if (wa != wb) return wa > wb;
    return a < b;
  });
  for (int v : order) {
    if (v < 0 || v >= (int)part.size()) continue;
    int w = (v < (int)weight.size() && weight[v] > 0) ? weight[v] : 1;
    if (w0 <= w1) {
      part[v] = 0;
      w0 += w;
    } else {
      part[v] = 1;
      w1 += w;
    }
  }
}

int merge_components_into(const Hypergraph& h, std::vector<int>& rep,
                          std::vector<int>& cw, std::vector<char>& matched,
                          int& nclusters, int c_max, int tau, int stop_at) {
  int merged = merge_cc(h, rep, cw, nclusters, c_max, tau, stop_at, nullptr, false);
  if (merged) {
    for (int v = 0; v < h.nverts; ++v) matched[v] = (rep[v] != v) || cw[v] > h.v_w[v];
    for (int v = 0; v < h.nverts; ++v)
      if (rep[v] != v) matched[rep[v]] = 1;
  }
  return merged;
}

int slash_merge_into(const Hypergraph& h, std::vector<int>& rep,
                     std::vector<int>& cw, std::vector<char>& matched,
                     int& nclusters, int c_max, int hubs, int stop_at) {
  if (hubs < 1 || h.nnets <= 0) return 0;
  std::vector<char> dead(h.nnets, 0);
  std::vector<int> by_size(h.nnets);
  std::iota(by_size.begin(), by_size.end(), 0);
  std::sort(by_size.begin(), by_size.end(), [&](int a, int b) {
    int da = h.net_size(a), db = h.net_size(b);
    if (da != db) return da > db;
    return a < b;
  });
  int merged = 0;
  for (int iter = 0; iter < 8 && nclusters > stop_at; ++iter) {
    Find find(h.nverts);
    for (int e = 0; e < h.nnets; ++e) {
      if (dead[e] || h.net_size(e) < 2) continue;
      int base = h.e_pins[h.e_ptr[e]];
      for (int t = h.e_ptr[e] + 1; t < h.e_ptr[e + 1]; ++t)
        find.unite(base, h.e_pins[t]);
    }
    std::vector<int> comp_sz(h.nverts, 0);
    for (int v = 0; v < h.nverts; ++v) comp_sz[find(v)]++;
    int giant = 0, giant_n = 0;
    for (int v = 0; v < h.nverts; ++v)
      if (comp_sz[v] > giant_n) {
        giant_n = comp_sz[v];
        giant = v;
      }
    int killed = 0;
    for (int e : by_size) {
      if (killed >= hubs) break;
      if (dead[e] || h.net_size(e) < 2) continue;
      bool touch = false;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t)
        if (find(h.e_pins[t]) == giant) {
          touch = true;
          break;
        }
      if (!touch) continue;
      dead[e] = 1;
      ++killed;
    }
    if (!killed) break;
    merged += merge_cc(h, rep, cw, nclusters, c_max, /*tau=*/h.nverts + 1, stop_at,
                       &dead, true);
  }
  if (merged) {
    for (int v = 0; v < h.nverts; ++v)
      if (rep[v] != v) {
        matched[v] = 1;
        matched[rep[v]] = 1;
      }
  }
  return merged;
}

std::vector<int> slashburn_order(const Hypergraph& h, int hubs) {
  const int n = h.nverts;
  std::vector<int> order;
  order.reserve(n);
  if (n == 0) return order;
  if (hubs < 1) hubs = 1;
  std::vector<char> alive(n, 1);
  std::vector<char> dead(h.nnets, 0);
  std::vector<int> by_size(h.nnets);
  std::iota(by_size.begin(), by_size.end(), 0);
  std::sort(by_size.begin(), by_size.end(), [&](int a, int b) {
    int da = h.net_size(a), db = h.net_size(b);
    if (da != db) return da > db;
    return a < b;
  });
  int left = n;
  for (int guard = 0; guard < n && left > 0; ++guard) {
    Find find(n);
    for (int e = 0; e < h.nnets; ++e) {
      if (dead[e] || h.net_size(e) < 2) continue;
      int base = -1;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        if (!alive[v]) continue;
        if (base < 0) base = v;
        else find.unite(base, v);
      }
    }
    std::vector<int> sz(n, 0);
    for (int v = 0; v < n; ++v)
      if (alive[v]) sz[find(v)]++;
    int giant = -1, giant_n = 0;
    for (int v = 0; v < n; ++v)
      if (alive[v] && sz[v] > giant_n) {
        giant_n = sz[v];
        giant = v;
      }
    int emitted = 0;
    for (int v = 0; v < n; ++v) {
      if (!alive[v] || find(v) == giant) continue;
      order.push_back(v);
      alive[v] = 0;
      --left;
      ++emitted;
    }
    int killed = 0;
    for (int e : by_size) {
      if (killed >= hubs) break;
      if (dead[e] || h.net_size(e) < 2) continue;
      bool touch = false;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        if (alive[v] && find(v) == giant) {
          touch = true;
          break;
        }
      }
      if (!touch) continue;
      dead[e] = 1;
      ++killed;
    }
    if (!emitted && !killed) {
      for (int v = 0; v < n; ++v)
        if (alive[v]) order.push_back(v);
      break;
    }
  }
  if ((int)order.size() < n) {
    std::vector<char> seen(n, 0);
    for (int v : order)
      if (v >= 0 && v < n) seen[v] = 1;
    for (int v = 0; v < n; ++v)
      if (!seen[v]) order.push_back(v);
  }
  return order;
}

std::vector<int> louvain_communities(const Hypergraph& h, uint64_t seed,
                                     int max_net, double* modularity) {
  const int n = h.nverts;
  std::vector<int> net_node(h.nnets, -1);
  int nn = n;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz >= 2 && esz <= max_net) net_node[e] = nn++;
  }
  WGraph g;
  g.n = nn;
  g.ptr.assign(nn + 1, 0);
  g.self.assign(nn, 0.0);
  for (int v = 0; v < n; ++v) {
    int64_t d = 0;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t)
      if (net_node[h.v_nets[t]] >= 0) ++d;
    g.ptr[v + 1] = d;
  }
  for (int e = 0; e < h.nnets; ++e)
    if (net_node[e] >= 0) g.ptr[net_node[e] + 1] = h.net_size(e);
  for (int i = 0; i < nn; ++i) g.ptr[i + 1] += g.ptr[i];
  g.adj.resize(g.ptr[nn]);
  g.w.resize(g.ptr[nn]);
  for (int v = 0; v < n; ++v) {
    int64_t at = g.ptr[v];
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (net_node[e] < 0) continue;
      int ew = (e < (int)h.e_w.size() && h.e_w[e] > 0) ? h.e_w[e] : 1;
      g.adj[at] = net_node[e];
      g.w[at] = (double)ew / (double)h.net_size(e);
      ++at;
    }
  }
  for (int e = 0; e < h.nnets; ++e) {
    if (net_node[e] < 0) continue;
    int64_t at = g.ptr[net_node[e]];
    int ew = (e < (int)h.e_w.size() && h.e_w[e] > 0) ? h.e_w[e] : 1;
    double w = (double)ew / (double)h.net_size(e);
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      g.adj[at] = h.e_pins[t];
      g.w[at] = w;
      ++at;
    }
  }
  std::vector<int> node_comm(nn);
  std::iota(node_comm.begin(), node_comm.end(), 0);
  std::mt19937_64 rng(seed ^ 0x6c6f7576ull);
  const double min_gain = 1e-4;
  double q_prev = LouvainLevel(g).modularity();
  double q = q_prev;
  WGraph cur = std::move(g);
  for (int level = 0; level < 32; ++level) {
    LouvainLevel lv(cur);
    q = lv.run(rng, min_gain);
    std::vector<int> comm = lv.comm;
    int nc = renumber(comm);
    for (int& c : node_comm) c = comm[c];
    if (nc == cur.n || q - q_prev < min_gain) break;
    q_prev = q;
    cur = aggregate(cur, comm, nc);
  }
  if (modularity) *modularity = q;
  // Vertices outside the bipartite graph. Leaves of one large net share a
  // fresh id; a vertex without any net keeps its own.
  std::vector<int> out(n);
  std::vector<int> big_id(h.nnets, -1);
  int next = nn;
  for (int v = 0; v < n; ++v) {
    bool in_graph = false;
    int first_big = -1;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (net_node[e] >= 0) {
        in_graph = true;
        break;
      }
      if (h.net_size(e) > max_net && (first_big < 0 || e < first_big)) first_big = e;
    }
    if (in_graph) out[v] = node_comm[v];
    else if (first_big >= 0) {
      if (big_id[first_big] < 0) big_id[first_big] = next++;
      out[v] = big_id[first_big];
    } else {
      out[v] = next++;
    }
  }
  renumber(out);
  return out;
}

std::vector<int> binpack_communities(const Hypergraph& h,
                                     const std::vector<int>& community,
                                     int parts) {
  const int n = h.nverts;
  std::vector<int> owner(n, 0);
  if (parts <= 1 || n <= 0) return owner;
  int nc = 0;
  for (int v = 0; v < n; ++v)
    nc = std::max(nc, (v < (int)community.size() ? community[v] : 0) + 1);
  std::vector<int64_t> wc(nc, 0);
  for (int v = 0; v < n; ++v) {
    int c = v < (int)community.size() ? community[v] : 0;
    wc[c] += h.v_ptr[v + 1] - h.v_ptr[v];
  }
  std::vector<int> ids(nc);
  std::iota(ids.begin(), ids.end(), 0);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    if (wc[a] != wc[b]) return wc[a] > wc[b];
    return a < b;
  });
  using Slot = std::pair<int64_t, int>;
  std::priority_queue<Slot, std::vector<Slot>, std::greater<Slot>> pq;
  for (int p = 0; p < parts; ++p) pq.push({0, p});
  std::vector<int> part_of(nc, 0);
  for (int c : ids) {
    Slot s = pq.top();
    pq.pop();
    part_of[c] = s.second;
    s.first += wc[c];
    pq.push(s);
  }
  for (int v = 0; v < n; ++v)
    owner[v] = part_of[v < (int)community.size() ? community[v] : 0];
  return owner;
}

std::vector<int> assign_domains(const Hypergraph& h, int parts, int order,
                                uint64_t seed) {
  const int n = h.nverts;
  if (order == 4) return louvain_communities(h, seed);
  std::vector<int> domain(n, 0);
  if (parts <= 1 || n <= 0) return domain;
  if (parts > n) parts = n;
  auto chunk = [&](int rank) {
    int d = (int)((int64_t)rank * parts / n);
    return d >= parts ? parts - 1 : d;
  };
  if (order == 1) {
    for (int v = 0; v < n; ++v) domain[v] = (int)(mix64(seed ^ (uint64_t)v) % (uint64_t)parts);
    return domain;
  }
  std::vector<int> seq(n);
  std::iota(seq.begin(), seq.end(), 0);
  if (order == 2) {
    seq = slashburn_order(h, /*hubs=*/4);
  } else if (order == 3) {
    std::vector<int> key(n, h.nnets + 1);
    for (int v = 0; v < n; ++v) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        if (h.net_size(e) >= 2 && e < key[v]) key[v] = e;
      }
    }
    std::sort(seq.begin(), seq.end(), [&](int a, int b) {
      if (key[a] != key[b]) return key[a] < key[b];
      return a < b;
    });
  }
  if ((int)seq.size() != n) seq.resize(n);
  for (int rank = 0; rank < n && rank < (int)seq.size(); ++rank) {
    int v = seq[rank];
    if (v >= 0 && v < n) domain[v] = chunk(rank);
  }
  return domain;
}

void experiment_bind_domain(const int* domain, int n, int level, int local_levels) {
  g_dom = domain;
  g_dom_n = n;
  g_level = level;
  g_local = local_levels;
  g_cross_rejected = 0;
  g_cross_accepted = 0;
}

void experiment_unbind_domain() { g_dom = nullptr; }

bool experiment_domain_on() { return g_dom != nullptr; }

void experiment_set_domain_filter(bool on) { g_dom_filter = on; }

bool experiment_domain_filter() {
  return g_dom != nullptr && g_dom_filter && g_level < g_local;
}

bool experiment_same_domain(int v, int u) {
  if (!g_dom || v < 0 || u < 0 || v >= g_dom_n || u >= g_dom_n) return true;
  return g_dom[v] == g_dom[u];
}

bool experiment_reject_merge(int v, int u) {
  if (!g_dom || v < 0 || u < 0 || v >= g_dom_n || u >= g_dom_n) return false;
  if (g_dom[v] == g_dom[u]) return false;
  if (g_level < g_local) {
    ++g_cross_rejected;
    return true;
  }
  ++g_cross_accepted;
  return false;
}

void experiment_merge_counts(int64_t& cross_rejected, int64_t& cross_accepted) {
  cross_rejected = g_cross_rejected;
  cross_accepted = g_cross_accepted;
}

void domain_cross_pins(const Hypergraph& h, const std::vector<int>& domain,
                       int64_t& pins, int64_t& cross) {
  pins = 0;
  cross = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz < 2) continue;
    int seen = -1;
    bool mixed = false;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      int d = (v >= 0 && v < (int)domain.size()) ? domain[v] : 0;
      if (seen < 0) seen = d;
      else if (d != seen) mixed = true;
    }
    pins += esz;
    if (mixed) cross += esz;
  }
}

void trans_enable(bool on) { g_trans_on = on; }
void trans_reset() { g_trans = TransStats(); }

void trans_observe(int src_count, int dst_count, int net_size) {
  if (!g_trans_on) return;
  int b = size_bucket(net_size);
  g_trans.pin_updates += 2;
  g_trans.updates_bucket[b] += 2;
  int ts = 0;
  if (sat_bucket(src_count) != sat_bucket(src_count - 1)) ++ts;
  if (sat_bucket(dst_count) != sat_bucket(dst_count + 1)) ++ts;
  g_trans.transitions += ts;
  g_trans.transitions_bucket[b] += ts;
}

TransStats trans_snapshot() { return g_trans; }

void trans_report(FILE* out) {
  if (!out) return;
  std::fprintf(out,
               "[trans] pin_updates=%lld transitions=%lld ratio=%.4f"
               " b0=%lld/%lld b1=%lld/%lld b2=%lld/%lld b3=%lld/%lld\n",
               (long long)g_trans.pin_updates, (long long)g_trans.transitions,
               g_trans.pin_updates
                   ? (double)g_trans.transitions / (double)g_trans.pin_updates
                   : 0.0,
               (long long)g_trans.transitions_bucket[0],
               (long long)g_trans.updates_bucket[0],
               (long long)g_trans.transitions_bucket[1],
               (long long)g_trans.updates_bucket[1],
               (long long)g_trans.transitions_bucket[2],
               (long long)g_trans.updates_bucket[2],
               (long long)g_trans.transitions_bucket[3],
               (long long)g_trans.updates_bucket[3]);
}

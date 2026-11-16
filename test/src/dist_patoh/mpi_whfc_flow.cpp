#include "mpi_whfc_flow.hpp"
#include "mpi_refine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {

constexpr int64_t kFlowInf = 1000000000000LL;

struct PREdge {
  int to;
  int rev;
  int64_t cap;
};

}  // namespace

int64_t sync_push_relabel_maxflow(int n, int s, int t,
                                  const std::vector<std::tuple<int, int, int64_t>>& edges,
                                  std::vector<char>* out_s_side) {
  if (n <= 1 || s < 0 || t < 0 || s >= n || t >= n || s == t) return 0;

  std::vector<std::vector<PREdge>> adj(n);
  auto add_edge = [&](int u, int v, int64_t c) {
    if (c <= 0 || u == v || u < 0 || v < 0 || u >= n || v >= n) return;
    PREdge a{v, (int)adj[v].size(), c};
    PREdge b{u, (int)adj[u].size(), 0};
    adj[u].push_back(a);
    adj[v].push_back(b);
  };
  for (const auto& tp : edges) add_edge(std::get<0>(tp), std::get<1>(tp), std::get<2>(tp));

  std::vector<int> height(n, 0);
  std::vector<int64_t> excess(n, 0);

  auto global_relabel_from_t = [&]() {
    std::fill(height.begin(), height.end(), n);
    std::queue<int> q;
    height[t] = 0;
    q.push(t);
    while (!q.empty()) {
      int v = q.front();
      q.pop();
      for (const PREdge& e : adj[v]) {
        // Reverse edge from e.to -> v has positive residual capacity if adj[e.to][e.rev].cap > 0
        if (adj[e.to][e.rev].cap > 0 && height[e.to] == n && e.to != s) {
          height[e.to] = height[v] + 1;
          q.push(e.to);
        }
      }
    }
    height[s] = n;
  };

  global_relabel_from_t();
  for (PREdge& e : adj[s]) {
    if (e.cap > 0) {
      int64_t f = e.cap;
      e.cap = 0;
      adj[e.to][e.rev].cap += f;
      excess[e.to] += f;
      excess[s] -= f;
    }
  }

  // Synchronous BSP Wave Push-Relabel:
  // Every wave processes active nodes with height < n using an atomic/deterministic delta buffer,
  // recomputes new heights, and periodically invokes global backwards BFS relabeling from t.
  struct PushAct {
    int u, ei, v;
    int64_t flow;
  };
  std::vector<int> new_height(n);
  std::vector<int> active;
  active.reserve(n);
  int relabels_since_bfs = 0;
  const int max_waves = std::min(4096, std::max(64, n * 4));

  for (int wave = 0; wave < max_waves; ++wave) {
    active.clear();
    for (int u = 0; u < n; ++u)
      if (u != s && u != t && height[u] < n && excess[u] > 0) active.push_back(u);
    if (active.empty()) break;

    std::vector<PushAct> acts;
    new_height = height;
    for (int u : active) {
      int64_t rem = excess[u];
      for (int ei = 0; ei < (int)adj[u].size() && rem > 0; ++ei) {
        const PREdge& e = adj[u][ei];
        if (e.cap > 0 && height[u] == height[e.to] + 1) {
          int64_t d = std::min(rem, e.cap);
          acts.push_back({u, ei, e.to, d});
          rem -= d;
        }
      }
      if (rem > 0) {
        int mh = n;
        for (const PREdge& e : adj[u])
          if (e.cap > 0) mh = std::min(mh, height[e.to] + 1);
        new_height[u] = std::max(height[u] + 1, mh);
        relabels_since_bfs++;
      }
    }

    for (const PushAct& a : acts) {
      PREdge& e = adj[a.u][a.ei];
      int64_t actual = std::min(a.flow, e.cap);
      if (actual <= 0) continue;
      e.cap -= actual;
      adj[a.v][e.rev].cap += actual;
      excess[a.u] -= actual;
      excess[a.v] += actual;
    }
    height.swap(new_height);

    if (acts.empty() || relabels_since_bfs >= n * 2) {
      global_relabel_from_t();
      relabels_since_bfs = 0;
    }
  }

  // Exact Phase-I preflow-push min-cut extraction (Cherkassky-Goldberg):
  // Any vertex that can still reach t along forward residual arcs is on T-side;
  // all vertices unable to reach t (including trapped excess nodes at height >= n)
  // belong to S-side. By preflow-push optimality, S and T are separated by
  // saturated arcs equal to max-flow.
  std::vector<char> t_side(n, 0);
  std::queue<int> q;
  t_side[t] = 1;
  q.push(t);
  while (!q.empty()) {
    int v = q.front();
    q.pop();
    for (const PREdge& e : adj[v]) {
      // Forward edge e.to -> v has residual cap iff adj[e.to][e.rev].cap > 0
      if (!t_side[e.to] && adj[e.to][e.rev].cap > 0) {
        t_side[e.to] = 1;
        q.push(e.to);
      }
    }
  }
  std::vector<char> s_side(n, 0);
  for (int v = 0; v < n; ++v) s_side[v] = t_side[v] ? 0 : 1;

  int64_t cut_val = 0;
  for (const auto& tp : edges) {
    int u = std::get<0>(tp), v = std::get<1>(tp);
    int64_t c = std::get<2>(tp);
    if (c > 0 && u >= 0 && u < n && v >= 0 && v < n && s_side[u] && !s_side[v]) cut_val += c;
  }
  if (out_s_side) *out_s_side = std::move(s_side);
  return cut_val;
}

int whfc_corridor_flow_refine(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 4) return 0;
  if ((int)g.part.size() != g.n) return 0;
  refresh_ghosts(g, opt.bins, opt.slack_filter);

  const int64_t tot = total_weight(g);
  const double cap = (1.0 + opt.eps) * (double)tot / 2.0;
  const int before_cut = distributed_connectivity(g, 2);
  std::vector<int64_t> pw0;
  part_weight_vec(g, pw0, 2);
  const bool before_bal = weights_balanced(pw0, tot, 2, opt.eps);

  const int max_corr_v = std::max(16, opt.flow_corr_max_v);
  const int tau = std::max(4, opt.flow_corr_tau);

  // Step 1: Identify boundary vertices incident to small cut nets (<= tau) in parallel.
  // Exchange only sparse local corridor vertex IDs instead of an O(g.n) dense Allreduce.
  std::vector<int> my_corr;
  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    int li = v - g.v0[g.rank];
    bool bd = false;
    for (int j = 0; j < (int)g.inc[li].size(); ++j) {
      int e = g.inc[li][j];
      if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > tau) continue;
      if (j < (int)g.g0[li].size() && g.g0[li][j] > 0 && g.g1[li][j] > 0) {
        bd = true;
        break;
      }
    }
    if (bd) {
      my_corr.push_back(v);
      if ((int)my_corr.size() >= max_corr_v) break;
    }
  }
  int mc_cnt = (int)my_corr.size();
  std::vector<int> ccounts(g.nranks), cdispl(g.nranks);
  MPI_Allgather(&mc_cnt, 1, MPI_INT, ccounts.data(), 1, MPI_INT, g.comm);
  int ctot = 0;
  for (int r = 0; r < g.nranks; ++r) {
    cdispl[r] = ctot;
    ctot += ccounts[r];
  }
  std::vector<int> corr_v(std::max(1, ctot));
  MPI_Allgatherv(my_corr.empty() ? corr_v.data() : my_corr.data(), mc_cnt, MPI_INT,
                 corr_v.data(), ccounts.data(), cdispl.data(), MPI_INT, g.comm);
  corr_v.resize(ctot);
  if (ctot > 1 && g.nranks > 1) {
    std::sort(corr_v.begin(), corr_v.end());
    corr_v.erase(std::unique(corr_v.begin(), corr_v.end()), corr_v.end());
  }
  if ((int)corr_v.size() > max_corr_v) corr_v.resize(max_corr_v);
  if (corr_v.size() < 4) return 0;

  std::vector<int> v_to_c(g.n, -1);
  for (int i = 0; i < (int)corr_v.size(); ++i) v_to_c[corr_v[i]] = i;

  // Step 2: Gather small nets (net_size <= tau) that contain at least one corridor vertex.
  std::vector<int> flat_nets;
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > tau) continue;
    bool hits_corr = false;
    for (int v : g.owned_pins[i]) {
      if (v >= 0 && v < g.n && v_to_c[v] >= 0) {
        hits_corr = true;
        break;
      }
    }
    if (!hits_corr) continue;
    flat_nets.push_back(g.net_w[e]);
    flat_nets.push_back((int)g.owned_pins[i].size());
    flat_nets.insert(flat_nets.end(), g.owned_pins[i].begin(), g.owned_pins[i].end());
  }
  int lcnt = (int)flat_nets.size();
  std::vector<int> counts(g.nranks), displ(g.nranks);
  MPI_Gather(&lcnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, g.comm);
  int gtot = 0;
  if (g.rank == 0) {
    for (int r = 0; r < g.nranks; ++r) {
      displ[r] = gtot;
      gtot += counts[r];
    }
  }
  std::vector<int> all_nets(std::max(1, gtot));
  MPI_Gatherv(flat_nets.empty() ? all_nets.data() : flat_nets.data(), lcnt, MPI_INT,
              all_nets.data(), counts.data(), displ.data(), MPI_INT, 0, g.comm);

  // Step 3: Solve WHFC corridor flow + Most-Balanced-Cut piercing on rank 0, then verify globally.
  std::vector<int> new_part = g.part;
  int changed = 0;
  if (g.rank == 0) {
    struct CNet {
      int w;
      bool fix0 = false, fix1 = false;
      std::vector<int> cpins;
    };
    std::vector<CNet> cnets;
    for (int pos = 0; pos + 1 < gtot;) {
      int ew = all_nets[pos++];
      int len = all_nets[pos++];
      if (pos + len > gtot) break;
      CNet cn;
      cn.w = std::max(1, ew);
      for (int j = 0; j < len; ++j) {
        int v = all_nets[pos + j];
        if (v < 0 || v >= g.n) continue;
        if (v_to_c[v] >= 0) cn.cpins.push_back(v_to_c[v]);
        else if (g.part[v] == 0) cn.fix0 = true;
        else cn.fix1 = true;
      }
      // If net is pinned externally to BOTH terminals, it cannot be un-cut by corridor moves.
      if (!(cn.fix0 && cn.fix1) && (!cn.cpins.empty())) {
        std::sort(cn.cpins.begin(), cn.cpins.end());
        cn.cpins.erase(std::unique(cn.cpins.begin(), cn.cpins.end()), cn.cpins.end());
        if (cn.cpins.size() + (cn.fix0 ? 1 : 0) + (cn.fix1 ? 1 : 0) >= 2)
          cnets.push_back(std::move(cn));
      }
      pos += len;
    }

    // Weight outside corridor stays anchored to terminals S (0) and T (1).
    int64_t ext_w0 = 0, ext_w1 = 0;
    for (int v = 0; v < g.n; ++v) {
      if (v_to_c[v] >= 0) continue;
      if (g.part[v] == 0) ext_w0 += g.vw[v];
      else ext_w1 += g.vw[v];
    }

    const int nc = (int)corr_v.size();
    // Collapse 1-corridor-pin terminal nets directly into S->u / u->T weights
    // and cap multi-pin corridor nets to at most 4096 for O(ms) Push-Relabel solves.
    std::vector<int64_t> term_s(nc, 0), term_t(nc, 0);
    std::vector<CNet> multi_nets;
    multi_nets.reserve(std::min<size_t>(cnets.size(), 4096));
    for (auto& cn : cnets) {
      if (cn.cpins.size() == 1 && (cn.fix0 || cn.fix1)) {
        int ci = cn.cpins[0];
        if (cn.fix0) term_s[ci] += cn.w;
        if (cn.fix1) term_t[ci] += cn.w;
      } else {
        multi_nets.push_back(std::move(cn));
      }
    }
    if (multi_nets.size() > 4096) {
      std::sort(multi_nets.begin(), multi_nets.end(), [](const CNet& a, const CNet& b) {
        if (a.w != b.w) return a.w > b.w;
        return a.cpins.size() < b.cpins.size();
      });
      multi_nets.resize(4096);
    }

    // Keep non-corridor terminal constraints + WHFC piercing loop until balanced or infeasible.
    std::vector<int> fixed_side(nc, -1);  // -1 free, 0 pierced to S, 1 pierced to T
    std::vector<int> best_corr_side(nc, 0);
    for (int i = 0; i < nc; ++i) best_corr_side[i] = g.part[corr_v[i]] ? 1 : 0;
    int64_t best_local_cut = kFlowInf;
    bool best_local_bal = false;

    for (int pierce = 0; pierce < 10; ++pierce) {
      const int S = 0, T = 1;
      const int total_nodes = 2 + nc + 2 * (int)multi_nets.size();
      std::vector<std::tuple<int, int, int64_t>> edges;
      edges.reserve(multi_nets.size() * 6 + nc * 4);

      for (int i = 0; i < nc; ++i) {
        if (fixed_side[i] == 0) edges.emplace_back(S, 2 + i, kFlowInf);
        else if (fixed_side[i] == 1) edges.emplace_back(2 + i, T, kFlowInf);
        if (term_s[i] > 0) {
          edges.emplace_back(S, 2 + i, term_s[i]);
          edges.emplace_back(2 + i, S, term_s[i]);
        }
        if (term_t[i] > 0) {
          edges.emplace_back(2 + i, T, term_t[i]);
          edges.emplace_back(T, 2 + i, term_t[i]);
        }
      }
      for (int m = 0; m < (int)multi_nets.size(); ++m) {
        const CNet& cn = multi_nets[m];
        int nin = 2 + nc + 2 * m;
        int nout = nin + 1;
        edges.emplace_back(nin, nout, (int64_t)cn.w);
        if (cn.fix0) {
          edges.emplace_back(S, nin, kFlowInf);
          edges.emplace_back(nout, S, kFlowInf);
        }
        if (cn.fix1) {
          edges.emplace_back(T, nin, kFlowInf);
          edges.emplace_back(nout, T, kFlowInf);
        }
        for (int ci : cn.cpins) {
          int u = 2 + ci;
          edges.emplace_back(u, nin, kFlowInf);
          edges.emplace_back(nout, u, kFlowInf);
        }
      }

      std::vector<char> s_side;
      int64_t flow_cut = sync_push_relabel_maxflow(total_nodes, S, T, edges, &s_side);

      int64_t w0 = ext_w0, w1 = ext_w1;
      std::vector<int> cand_side(nc, 1);
      for (int i = 0; i < nc; ++i) {
        int s0 = (fixed_side[i] == 0) ? 0 : (fixed_side[i] == 1 ? 1 : (s_side[2 + i] ? 0 : 1));
        cand_side[i] = s0;
        if (s0 == 0) w0 += g.vw[corr_v[i]];
        else w1 += g.vw[corr_v[i]];
      }
      bool bal = (double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6;
      if ((bal && !best_local_bal) || (bal == best_local_bal && flow_cut < best_local_cut)) {
        best_local_bal = bal;
        best_local_cut = flow_cut;
        best_corr_side = cand_side;
      }
      if (bal) break;

      // WHFC piercing: lock one unpierced vertex on the lighter side (expanding toward balance)
      // that sits on the boundary of the current min-cut to pull the cut toward Most-Balanced-Cut.
      int heavy = (w0 > cap + 1e-6) ? 0 : 1;
      int light = 1 - heavy;
      int pick = -1;
      int best_w = -1;
      for (int i = 0; i < nc; ++i) {
        if (fixed_side[i] >= 0) continue;
        if (cand_side[i] != light) continue;
        int w = g.vw[corr_v[i]];
        if (pick < 0 || w > best_w) {
          pick = i;
          best_w = w;
        }
      }
      if (pick < 0) {
        // Fallback: pierce a vertex from heavy side into light side to satisfy cap.
        for (int i = 0; i < nc; ++i) {
          if (fixed_side[i] >= 0) continue;
          if (cand_side[i] == heavy) {
            pick = i;
            break;
          }
        }
        if (pick < 0) break;
        fixed_side[pick] = light;
      } else {
        fixed_side[pick] = light;
      }
    }

    if (best_local_bal || !before_bal) {
      for (int i = 0; i < nc; ++i) new_part[corr_v[i]] = best_corr_side[i];
      for (int v : corr_v)
        if (new_part[v] != g.part[v]) changed = 1;
    }
  }

  MPI_Bcast(&changed, 1, MPI_INT, 0, g.comm);
  if (!changed) return 0;

  MPI_Bcast(new_part.data(), g.n, MPI_INT, 0, g.comm);
  std::vector<int> saved = g.part;
  g.part.swap(new_part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);

  int after_cut = distributed_connectivity(g, 2);
  std::vector<int64_t> after_w;
  part_weight_vec(g, after_w, 2);
  bool after_bal = weights_balanced(after_w, tot, 2, opt.eps);

  bool accept = (after_bal && !before_bal) || (after_bal == before_bal && after_cut < before_cut);
  if (!accept) {
    g.part.swap(saved);
    refresh_ghosts(g, opt.bins, opt.slack_filter);
    return 0;
  }
  int flips = 0;
  for (int v = 0; v < g.n; ++v)
    if (g.part[v] != saved[v]) flips++;
  return flips;
}

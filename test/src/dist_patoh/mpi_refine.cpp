#include "mpi_refine.hpp"

#include "comm.hpp"
#include "init_partition.hpp"
#include "lsh_cluster.hpp"
#include "refine_flow.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_map>

namespace {

struct Imp {
  int v, gain, w, from;
};

void simulate_net(int A, int B, int w, const std::vector<std::pair<int, int>>& ev,
                  std::vector<int>& D) {
  if (A <= 0 && B <= 0) return;
  bool cut = A > 0 && B > 0;
  int a = 0, b = 0;
  for (auto [pos, from] : ev) {
    if (from == 0) a++;
    else b++;
    int side0 = A - a + b;
    int side1 = a + B - b;
    bool now = side0 > 0 && side1 > 0;
    if (now != cut && pos >= 1 && pos < (int)D.size()) {
      D[pos] += now ? -w : w;
      cut = now;
    }
  }
}

Hypergraph gather_graph(DistGraph& g) {
  std::vector<std::vector<int>> ship(g.nranks);
  auto pack = [&](int e, const std::vector<int>& pins) {
    if (g.rank == 0) return;
    ship[0].push_back(e);
    ship[0].push_back((int)pins.size());
    ship[0].insert(ship[0].end(), pins.begin(), pins.end());
  };
  if (g.rank != 0) {
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) pack(g.owned_ids[i], g.owned_pins[i]);
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) pack(g.hub_ids[i], g.hub_pins[i]);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  Hypergraph h;
  if (g.rank != 0) return h;
  std::vector<std::vector<int>> pins(g.nnets);
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) pins[g.owned_ids[i]] = g.owned_pins[i];
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    auto& d = pins[g.hub_ids[i]];
    d.insert(d.end(), g.hub_pins[i].begin(), g.hub_pins[i].end());
  }
  for (int r = 1; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i < buf.size();) {
      int e = buf[i++];
      int len = buf[i++];
      if (e < 0 || e >= g.nnets || i + (size_t)len > buf.size()) break;
      pins[e].insert(pins[e].end(), buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
      i += len;
    }
  }
  h.nverts = g.n;
  h.nnets = 0;
  h.v_w = g.vw;
  std::vector<std::vector<int>> keep;
  std::vector<int> kw;
  for (int e = 0; e < g.nnets; ++e) {
    auto& p = pins[e];
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    if ((int)p.size() <= 1) continue;
    keep.push_back(std::move(p));
    kw.push_back(g.net_w[e]);
  }
  h.nnets = (int)keep.size();
  h.e_w = kw;
  h.e_ptr.assign(h.nnets + 1, 0);
  for (int e = 0; e < h.nnets; ++e) h.e_ptr[e + 1] = h.e_ptr[e] + (int)keep[e].size();
  h.e_pins.reserve(h.e_ptr.back());
  for (auto& p : keep) h.e_pins.insert(h.e_pins.end(), p.begin(), p.end());
  h.v_ptr.assign(h.nverts + 1, 0);
  for (int u : h.e_pins)
    if (u >= 0 && u < h.nverts) h.v_ptr[u + 1]++;
  for (int v = 0; v < h.nverts; ++v) h.v_ptr[v + 1] += h.v_ptr[v];
  h.v_nets.assign(h.e_pins.size(), 0);
  std::vector<int> fill = h.v_ptr;
  for (int e = 0; e < h.nnets; ++e)
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) h.v_nets[fill[h.e_pins[t]]++] = e;
  h.part.assign(h.nverts, 0);
  recompute_sigma(h);
  return h;
}

}  // namespace

std::vector<int> impulse_prefix(DistGraph& g, const std::vector<int>& order) {
  int q = (int)order.size();
  std::vector<int> D(q + 1, 0);
  if (q == 0 || g.n == 0) return D;
  if ((int)g.part.size() != g.n) g.part.assign(g.n, 0);
  refresh_ghosts(g, 2, true);
  std::vector<int> pos(g.n, -1);
  for (int i = 0; i < q; ++i)
    if (order[i] >= 0 && order[i] < g.n) pos[order[i]] = i;

  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (g.net_size[e] <= 1) continue;
    std::vector<std::pair<int, int>> ev;
    for (int v : g.owned_pins[i]) {
      if (v < 0 || v >= g.n || pos[v] < 0) continue;
      ev.push_back({pos[v] + 1, g.part[v] ? 1 : 0});
    }
    std::sort(ev.begin(), ev.end());
    int A = e < (int)g.sig0.size() ? g.sig0[e] : 0;
    int B = e < (int)g.sig1.size() ? g.sig1[e] : 0;
    simulate_net(A, B, g.net_w[e], ev, D);
  }

  std::vector<std::vector<int>> ship(g.nranks);
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    int dest = g.net_owner[e];
    for (int v : g.hub_pins[i]) {
      if (v < 0 || v >= g.n || pos[v] < 0) continue;
      ship[dest].push_back(e);
      ship[dest].push_back(pos[v] + 1);
      ship[dest].push_back(g.part[v] ? 1 : 0);
    }
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  std::unordered_map<int, std::vector<std::pair<int, int>>> hev;
  for (int r = 0; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 2 < buf.size(); i += 3) hev[buf[i]].push_back({buf[i + 1], buf[i + 2]});
  }
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (g.net_owner[e] != g.rank) continue;
    auto& ev = hev[e];
    std::sort(ev.begin(), ev.end());
    simulate_net(g.sig0[e], g.sig1[e], g.net_w[e], ev, D);
  }
  std::vector<int> allD(q + 1, 0);
  MPI_Allreduce(D.data(), allD.data(), q + 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  for (int j = 1; j <= q; ++j) allD[j] += allD[j - 1];
  return allD;
}

int impulse_refine(DistGraph& g, const RunOpts& opt) {
  if (g.n == 0) return 0;
  if ((int)g.part.size() != g.n) g.part.assign(g.n, 0);
  int moved = 0;
  int rounds = std::max(1, opt.rounds);
  int qcap = std::max(1, opt.frontier);
  for (int round = 0; round < rounds; ++round) {
    refresh_ghosts(g, opt.bins, opt.slack_filter);
    std::vector<Imp> mine;
    for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
      int gain = ghost_gain(g, v);
      if (gain <= 0) continue;
      bool boundary = false;
      int li = v - g.v0[g.rank];
      for (int j = 0; j < (int)g.inc[li].size(); ++j) {
        if (j >= (int)g.g0[li].size()) continue;
        int s0 = g.g0[li][j], s1 = g.g1[li][j];
        if (s0 > 0 && s1 > 0) {
          boundary = true;
          break;
        }
        int p = g.part[v] ? 1 : 0;
        if ((p == 0 && s0 == 1) || (p == 1 && s1 == 1)) boundary = true;
      }
      if (!boundary) continue;
      mine.push_back({v, gain, g.vw[v], g.part[v] ? 1 : 0});
    }
    std::sort(mine.begin(), mine.end(), [](const Imp& a, const Imp& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
    if ((int)mine.size() > qcap * 4) mine.resize(qcap * 4);
    std::vector<int> flat;
    for (const auto& m : mine) {
      flat.push_back(m.v);
      flat.push_back(m.gain);
      flat.push_back(m.w);
      flat.push_back(m.from);
    }
    int cnt = (int)flat.size();
    std::vector<int> counts(g.nranks), displ(g.nranks);
    MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int total = 0;
    for (int r = 0; r < g.nranks; ++r) {
      displ[r] = total;
      total += counts[r];
    }
    std::vector<int> all(total);
    MPI_Allgatherv(flat.data(), cnt, MPI_INT, all.data(), counts.data(), displ.data(), MPI_INT,
                   MPI_COMM_WORLD);
    g.ints_sent += cnt;
    std::vector<Imp> moves;
    for (int i = 0; i + 3 < total; i += 4)
      moves.push_back({all[i], all[i + 1], all[i + 2], all[i + 3]});
    std::sort(moves.begin(), moves.end(), [](const Imp& a, const Imp& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
    if ((int)moves.size() > qcap) moves.resize(qcap);
    if (moves.empty()) break;
    std::vector<int> order;
    order.reserve(moves.size());
    for (const auto& m : moves) order.push_back(m.v);
    std::vector<int> delta = impulse_prefix(g, order);
    std::vector<int64_t> ww;
    part_weight_vec(g, ww, 2);
    int64_t total_w = ww[0] + ww[1];
    int64_t cur0 = ww[0];
    int best = 0, bestd = 0;
    for (int j = 1; j < (int)delta.size() && j <= (int)order.size(); ++j) {
      int v = order[j - 1];
      if (g.part[v] == 0) cur0 -= g.vw[v];
      else cur0 += g.vw[v];
      int64_t cur1 = total_w - cur0;
      double avg = (double)total_w / 2.0;
      double cap = (1.0 + opt.eps) * avg;
      bool bal = (double)cur0 <= cap + 1e-6 && (double)cur1 <= cap + 1e-6;
      if (delta[j] > bestd && bal) {
        bestd = delta[j];
        best = j;
      }
    }
    if (best <= 0 || bestd <= 0) break;
    for (int j = 0; j < best; ++j) {
      int v = order[j];
      g.part[v] = g.part[v] ? 0 : 1;
    }
    moved += best;
  }
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  return moved;
}

int serial_polish(DistGraph& g, const RunOpts& opt) {
  if (g.n == 0) return 0;
  Hypergraph h = gather_graph(g);
  std::vector<int> part = g.part;
  int changed = 0;
  if (g.rank == 0 && h.nverts == g.n) {
    h.part = part;
    recompute_sigma(h);
    int before = cut_size(h);
    serial_fm_refine(h, opt.eps, 8);
    if (opt.flow) flow_refine(h, opt.eps);
    part = h.part;
    changed = cut_size(h) != before ? 1 : 0;
    for (int v = 0; v < g.n; ++v)
      if (part[v] != g.part[v]) changed = 1;
  }
  if (g.n > 0) MPI_Bcast(part.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
  g.part.swap(part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  int all = 0;
  MPI_Allreduce(&changed, &all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return all;
}

void fold_solve(DistGraph& g, const RunOpts& opt, int& coarse_n) {
  coarse_n = g.n;
  Hypergraph h = gather_graph(g);
  std::vector<int> part(g.n, 0);
  if (g.rank == 0 && h.nverts == g.n && g.n > 0) {
    std::vector<Hypergraph> hier;
    std::vector<Clustering> maps;
    hier.push_back(std::move(h));
    for (int guard = 0; guard < 40 && hier.back().nverts > opt.core; ++guard) {
      int cap = c_max_of(hier.back().total_weight());
      Clustering c = phg_cluster_level(hier.back(), opt.core, cap, opt.seed + (uint64_t)guard);
      if (c.ncoarse <= 0 || c.ncoarse >= hier.back().nverts) break;
      bool bad = (int)c.fine2coarse.size() != hier.back().nverts;
      for (int x : c.fine2coarse)
        if (x < 0 || x >= c.ncoarse) bad = true;
      if (bad) break;
      maps.push_back(c);
      hier.push_back(contract_hypergraph(hier.back(), c, nullptr, nullptr));
    }
    coarse_n = hier.back().nverts;
    CommLog log;
    BisectResult init =
        init_partition_dist(hier.back(), opt.eps, std::max(1, opt.nseeds), &log, opt.seed);
    hier.back().part = init.part;
    recompute_sigma(hier.back());
    if (opt.flow) flow_refine(hier.back(), opt.eps);
    for (int l = (int)hier.size() - 2; l >= 0; --l) {
      hier[l].part.assign(hier[l].nverts, 0);
      for (int v = 0; v < hier[l].nverts; ++v) {
        int cv = maps[l].fine2coarse[v];
        if (cv >= 0 && cv < (int)hier[l + 1].part.size()) hier[l].part[v] = hier[l + 1].part[cv];
      }
      recompute_sigma(hier[l]);
      serial_fm_refine(hier[l], opt.eps, 8);
      if (opt.flow) flow_refine(hier[l], opt.eps);
    }
    part = hier[0].part;
  }
  if (g.n > 0) MPI_Bcast(part.data(), g.n, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(&coarse_n, 1, MPI_INT, 0, MPI_COMM_WORLD);
  g.part = std::move(part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);
}

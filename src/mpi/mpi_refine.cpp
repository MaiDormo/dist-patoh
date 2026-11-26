#include "mpi/mpi_refine.hpp"

#include "serial/comm.hpp"
#include "serial/init_partition.hpp"
#include "serial/lsh_cluster.hpp"
#include "mpi/mpi_coarsen.hpp"
#include "mpi/mpi_jet_par.hpp"
#include "serial/refine_flow.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

namespace {

inline bool allow_serial_flow(const Hypergraph& h, const RunOpts& opt) {
  return opt.flow && (opt.fold_flow_max_pins < 0 || (int64_t)h.e_pins.size() <= opt.fold_flow_max_pins);
}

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

}  // namespace

Hypergraph gather_graph(DistGraph& g) {
  std::vector<std::vector<int>> ship(g.nranks);
  auto pack = [&](int e, IntSpan pins) {
    if (g.rank == 0) return;
    ship[0].push_back(e);
    ship[0].push_back(g.net_wt(e));
    ship[0].push_back((int)pins.size());
    ship[0].insert(ship[0].end(), pins.begin(), pins.end());
  };
  if (g.rank != 0) {
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) pack(g.owned_ids[i], g.owned_span(i));
    for (int i = 0; i < (int)g.hub_ids.size(); ++i)
      pack(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  Hypergraph h;
  if (g.rank != 0) return h;
  std::vector<std::vector<int>> pins(g.nnets);
  std::vector<int> wt(g.nnets, 1);
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    auto sp = g.owned_span(i);
    pins[e].assign(sp.begin(), sp.end());
    wt[e] = g.net_wt(e);
  }
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    auto& d = pins[e];
    d.insert(d.end(), g.hub_pins[i].begin(), g.hub_pins[i].end());
    wt[e] = g.net_wt(e);
  }
  for (int r = 1; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 2 < buf.size();) {
      int e = buf[i++];
      int w = buf[i++];
      int len = buf[i++];
      if (e < 0 || e >= g.nnets || i + (size_t)len > buf.size()) break;
      pins[e].insert(pins[e].end(), buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
      wt[e] = w;
      i += (size_t)len;
    }
  }
  std::vector<std::vector<int>> keep;
  std::vector<int> kw;
  for (int e = 0; e < g.nnets; ++e) {
    auto& p = pins[e];
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    if ((int)p.size() <= 1) continue;
    keep.push_back(std::move(p));
    kw.push_back(wt[e]);
  }
  std::vector<std::vector<int>>().swap(pins);
  return build_hypergraph_csr(g.n, g.vw, keep, kw);
}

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
    if (g.net_sz(e) <= 1) continue;
    std::vector<std::pair<int, int>> ev;
    for (int v : g.owned_span(i)) {
      if (v < 0 || v >= g.n || pos[v] < 0) continue;
      ev.push_back({pos[v] + 1, g.part[v] ? 1 : 0});
    }
    std::sort(ev.begin(), ev.end());
    int A = i < (int)g.owned_sig0.size() ? g.owned_sig0[i] : 0;
    int B = i < (int)g.owned_sig1.size() ? g.owned_sig1[i] : 0;
    simulate_net(A, B, g.net_wt(e), ev, D);
  }

  std::vector<std::vector<int>> ship(g.nranks);
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    int dest = g.net_own(e);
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
    if (g.net_own(e) != g.rank) continue;
    auto& ev = hev[e];
    std::sort(ev.begin(), ev.end());
    int hs0 = i < (int)g.hub_sig0.size() ? g.hub_sig0[i] : 0;
    int hs1 = i < (int)g.hub_sig1.size() ? g.hub_sig1[i] : 0;
    simulate_net(hs0, hs1, g.net_wt(e), ev, D);
  }
  std::vector<int> allD(q + 1, 0);
  MPI_Allreduce(D.data(), allD.data(), q + 1, MPI_INT, MPI_SUM, g.comm);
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
      int deg = g.inc_span(li).size();
      for (int j = 0; j < deg; ++j) {
        if (!g.has_ghost_slot(li, j)) continue;
        int s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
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
    MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, g.comm);
    int total = 0;
    for (int r = 0; r < g.nranks; ++r) {
      displ[r] = total;
      total += counts[r];
    }
    std::vector<int> all(total);
    MPI_Allgatherv(flat.data(), cnt, MPI_INT, all.data(), counts.data(), displ.data(), MPI_INT,
                   g.comm);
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
    int sp_mp = (opt.fold_flow_max_pins >= 0 && (int64_t)h.e_pins.size() > 400000) ? 2 : 8;
    int sp_pat = (opt.fold_flow_max_pins >= 0 && (int64_t)h.e_pins.size() > 250000)
                     ? std::min(1024, std::max(64, h.nverts / 12))
                     : 0;
    serial_fm_refine(h, opt.eps, sp_mp, nullptr, sp_pat);
    if (allow_serial_flow(h, opt)) flow_refine(h, opt.eps);
    part = h.part;
    changed = cut_size(h) != before ? 1 : 0;
    for (int v = 0; v < g.n; ++v)
      if (part[v] != g.part[v]) changed = 1;
  }
  if (g.n > 0) MPI_Bcast(part.data(), g.n, MPI_INT, 0, g.comm);
  g.part.swap(part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  int all = 0;
  MPI_Allreduce(&changed, &all, 1, MPI_INT, MPI_MAX, g.comm);
  return all;
}

namespace {

int collect_band_vertices(DistGraph& g, int max_band_v, std::vector<int>& band_ids,
                          std::vector<int>& v_to_band, std::vector<char>& is_band) {
  const int rank = g.rank;
  struct BandCand {
    int v, score, crit;
  };
  std::vector<BandCand> local_cands;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    bool on = false;
    int gg = 0, ncrit = 0;
    int my = g.part[v] ? 1 : 0;
    auto sp = g.inc_span(li);
    for (int j = 0; j < (int)sp.size(); ++j) {
      if (!g.has_ghost_slot(li, j)) continue;
      uint8_t c0 = g.ghost0(li, j), c1 = g.ghost1(li, j);
      if (c0 == 255 || c1 == 255) continue;
      int e = sp[j];
      int w = g.net_wt(e);
      int sm = my == 0 ? c0 : c1;
      int so = my == 0 ? c1 : c0;
      if (sm == 1 && so > 0) {
        gg += w;
        ncrit++;
      } else if (so == 0 && sm > 1) {
        gg -= w;
      }
      if (c0 > 0 && c1 > 0) on = true;
    }
    if (on) local_cands.push_back({v, gg, ncrit});
  }
  int loc_cnt = (int)local_cands.size();
  int band_cnt = 0;
  MPI_Allreduce(&loc_cnt, &band_cnt, 1, MPI_INT, MPI_SUM, g.comm);
  if (band_cnt == 0) return 0;
  if (max_band_v > 0 && band_cnt > max_band_v) {
    int quota = std::max(1, (int)(((int64_t)max_band_v * loc_cnt + band_cnt - 1) / band_cnt));
    if (quota < loc_cnt) {
      std::sort(local_cands.begin(), local_cands.end(), [](const BandCand& a, const BandCand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.crit != b.crit) return a.crit > b.crit;
        return a.v < b.v;
      });
      local_cands.resize((size_t)quota);
      loc_cnt = quota;
    }
    MPI_Allreduce(&loc_cnt, &band_cnt, 1, MPI_INT, MPI_SUM, g.comm);
  }
  std::vector<int> local_band;
  local_band.reserve(local_cands.size());
  for (const auto& c : local_cands) local_band.push_back(c.v);

  is_band.assign(g.n, 0);
  std::vector<int> all_b;
  allgatherv_ints(g, local_band, all_b, false);
  for (int v : all_b)
    if (v >= 0 && v < g.n) is_band[v] = 1;

  // Optional bounded 1-hop expansion along small nets so multi-vertex clusters on
  // the cut boundary can unlock together when the boundary is compact.
  if (max_band_v <= 0 || band_cnt * 2 <= max_band_v) {
    std::vector<int> extra_loc;
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2 || g.net_sz(e) > 24) continue;
      auto op = g.owned_span(i);
      bool touches = false;
      for (int v : op)
        if (v >= 0 && v < g.n && is_band[v]) {
          touches = true;
          break;
        }
      if (!touches) continue;
      for (int v : op)
        if (v >= 0 && v < g.n && !is_band[v]) extra_loc.push_back(v);
    }
    std::sort(extra_loc.begin(), extra_loc.end());
    extra_loc.erase(std::unique(extra_loc.begin(), extra_loc.end()), extra_loc.end());
    std::vector<int> extra_all;
    allgatherv_ints(g, extra_loc, extra_all, false);
    std::sort(extra_all.begin(), extra_all.end());
    extra_all.erase(std::unique(extra_all.begin(), extra_all.end()), extra_all.end());
    if (max_band_v <= 0 || band_cnt + (int)extra_all.size() <= max_band_v) {
      for (int v : extra_all)
        if (v >= 0 && v < g.n) is_band[v] = 1;
    }
  }

  band_ids.clear();
  band_ids.reserve((size_t)band_cnt * 2);
  v_to_band.assign(g.n, -1);
  for (int v = 0; v < g.n; ++v) {
    if (!is_band[v]) continue;
    v_to_band[v] = 2 + (int)band_ids.size();
    band_ids.push_back(v);
  }
  return (int)band_ids.size();
}

bool gather_band_subhypergraph_to_root(DistGraph& g, const std::vector<int>& band_ids,
                                       const std::vector<int>& v_to_band,
                                       const std::vector<char>& is_band, Hypergraph& hb) {
  const int rank = g.rank;
  const int nr = g.nranks;
  const int nb = (int)band_ids.size();
  // Owned net record: [e, flags(0..3: bit0=anchor0, bit1=anchor1), len, bpins...]
  // Hub net record:   [e, -1, sig0, sig1, len, bpins...]
  std::vector<std::vector<int>> ship(nr);
  std::vector<std::vector<int>> r0_owned;
  std::vector<int> r0_owned_w;
  std::unordered_map<int, std::pair<std::vector<int>, std::pair<int, int>>> hub_map;
  std::unordered_map<int, int> hub_w;

  auto emit_owned = [&](int e, const std::vector<int>& pins) {
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= 1) return;
    bool any_b = false;
    for (int v : pins)
      if (v >= 0 && v < g.n && is_band[v]) {
        any_b = true;
        break;
      }
    if (!any_b) return;
    bool a0 = false, a1 = false;
    std::vector<int> bp;
    for (int v : pins) {
      if (v < 0 || v >= g.n) continue;
      if (is_band[v]) bp.push_back(v_to_band[v]);
      else if (g.part[v] == 0) a0 = true;
      else a1 = true;
    }
    std::sort(bp.begin(), bp.end());
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
    if (bp.empty() || (int)bp.size() + (a0 ? 1 : 0) + (a1 ? 1 : 0) < 2) return;
    int flags = (a0 ? 1 : 0) | (a1 ? 2 : 0);
    if (rank == 0) {
      if (a0) bp.push_back(0);
      if (a1) bp.push_back(1);
      r0_owned.push_back(std::move(bp));
      r0_owned_w.push_back(g.net_wt(e));
    } else {
      auto& out = ship[0];
      out.push_back(e);
      out.push_back(flags);
      out.push_back(g.net_wt(e));
      out.push_back((int)bp.size());
      out.insert(out.end(), bp.begin(), bp.end());
    }
  };

  auto emit_hub = [&](int hi, int e, const std::vector<int>& pins) {
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= 1) return;
    std::vector<int> bp;
    for (int v : pins)
      if (v >= 0 && v < g.n && is_band[v]) bp.push_back(v_to_band[v]);
    if (bp.empty()) return;
    int s0 = hi < (int)g.hub_sig0.size() ? g.hub_sig0[hi] : 0;
    int s1 = hi < (int)g.hub_sig1.size() ? g.hub_sig1[hi] : 0;
    if (rank == 0) {
      auto& entry = hub_map[e];
      entry.second = {s0, s1};
      entry.first.insert(entry.first.end(), bp.begin(), bp.end());
      hub_w[e] = g.net_wt(e);
    } else {
      auto& out = ship[0];
      out.push_back(e);
      out.push_back(-1);
      out.push_back(g.net_wt(e));
      out.push_back(s0);
      out.push_back(s1);
      out.push_back((int)bp.size());
      out.insert(out.end(), bp.begin(), bp.end());
    }
  };

  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    auto sp = g.owned_span(i);
    emit_owned(g.owned_ids[i], std::vector<int>(sp.begin(), sp.end()));
  }
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) emit_hub(i, g.hub_ids[i], g.hub_pins[i]);

  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  if (rank != 0) return false;

  for (int r = 1; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 3 < buf.size();) {
      int e = buf[i++];
      int flags = buf[i++];
      int w = buf[i++];
      if (flags >= 0) {
        int len = buf[i++];
        if (i + (size_t)len > buf.size()) break;
        std::vector<int> bp(buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
        i += (size_t)len;
        if (flags & 1) bp.push_back(0);
        if (flags & 2) bp.push_back(1);
        if (bp.size() >= 2 && e >= 0 && e < g.nnets) {
          r0_owned.push_back(std::move(bp));
          r0_owned_w.push_back(w);
        }
      } else {
        if (i + 3 > buf.size()) break;
        int s0 = buf[i++];
        int s1 = buf[i++];
        int len = buf[i++];
        if (i + (size_t)len > buf.size()) break;
        if (e >= 0 && e < g.nnets) {
          auto& entry = hub_map[e];
          entry.second = {s0, s1};
          entry.first.insert(entry.first.end(), buf.begin() + (ptrdiff_t)i,
                             buf.begin() + (ptrdiff_t)i + len);
          hub_w[e] = w;
        }
        i += (size_t)len;
      }
    }
  }
  for (auto& kv : hub_map) {
    int e = kv.first;
    auto& bp = kv.second.first;
    std::sort(bp.begin(), bp.end());
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
    int nb0 = 0, nb1 = 0;
    for (int bv : bp) {
      int gv = band_ids[bv - 2];
      if (g.part[gv] == 0) nb0++;
      else nb1++;
    }
    int s0 = kv.second.second.first;
    int s1 = kv.second.second.second;
    if (s0 > nb0) bp.push_back(0);
    if (s1 > nb1) bp.push_back(1);
    if (bp.size() >= 2) {
      r0_owned.push_back(std::move(bp));
      r0_owned_w.push_back(hub_w.count(e) ? hub_w[e] : g.net_wt(e));
    }
  }
  if (r0_owned.empty()) return false;

  std::vector<int> vw(nb + 2, 0), init_part(nb + 2, 0);
  int64_t w0 = 0, w1 = 0;
  for (int v = 0; v < g.n; ++v) {
    if (is_band[v]) continue;
    int w = std::max(1, g.vw[v]);
    if (g.part[v] == 0) w0 += w;
    else w1 += w;
  }
  vw[0] = (int)std::min<int64_t>(w0, INT32_MAX / 4);
  vw[1] = (int)std::min<int64_t>(w1, INT32_MAX / 4);
  init_part[0] = 0;
  init_part[1] = 1;
  for (int i = 0; i < nb; ++i) {
    vw[2 + i] = std::max(1, g.vw[band_ids[i]]);
    init_part[2 + i] = g.part[band_ids[i]] ? 1 : 0;
  }
  hb = build_hypergraph_csr(nb + 2, vw, r0_owned, r0_owned_w, &init_part);
  return true;
}

int broadcast_band_updates(DistGraph& g, const RunOpts& opt, std::vector<int>& updates) {
  int upd_sz = (int)updates.size();
  MPI_Bcast(&upd_sz, 1, MPI_INT, 0, g.comm);
  if (upd_sz <= 0) return 0;
  if (g.rank != 0) updates.resize((size_t)upd_sz);
  MPI_Bcast(updates.data(), upd_sz, MPI_INT, 0, g.comm);
  for (int i = 0; i + 1 < upd_sz; i += 2) {
    int v = updates[i];
    if (v >= 0 && v < g.n) g.part[v] = updates[i + 1];
  }
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  return 1;
}

void evaluate_fold_seeds_parallel(const DistGraph& g, const RunOpts& opt, bool valid_fold,
                                  int nseeds, std::vector<Hypergraph>& hier) {
  int meta[8] = {0, 0, 0, 0, 0, 0, 0, nseeds};
  if (valid_fold && !hier.empty() && hier.back().nverts > 0) {
    const Hypergraph& ch = hier.back();
    meta[0] = 1;
    meta[1] = ch.nverts;
    meta[2] = ch.nnets;
    meta[3] = (int)ch.v_ptr.size();
    meta[4] = (int)ch.v_nets.size();
    meta[5] = (int)ch.e_ptr.size();
    meta[6] = (int)ch.e_pins.size();
    if (opt.fold_flow_max_pins >= 0 &&
        (ch.nverts > 4096 || (int64_t)ch.e_pins.size() > 200000)) {
      meta[7] = std::min(nseeds, 16);
    }
  }
  MPI_Bcast(meta, 8, MPI_INT, 0, g.comm);
  nseeds = meta[7];
  if (meta[0] != 1) return;

  const int64_t total_ints64 = (int64_t)meta[1] + meta[2] + meta[3] + meta[4] + meta[5] + meta[6];
  std::vector<int> buf((size_t)std::max<int64_t>(1, total_ints64));
  if (g.rank == 0) {
    const Hypergraph& ch = hier.back();
    size_t pos = 0;
    auto put = [&](const std::vector<int>& src) {
      std::copy(src.begin(), src.end(), buf.begin() + (ptrdiff_t)pos);
      pos += src.size();
    };
    put(ch.v_w);
    put(ch.e_w);
    put(ch.v_ptr);
    put(ch.v_nets);
    put(ch.e_ptr);
    put(ch.e_pins);
  }
  MPI_Bcast(buf.data(), (int)total_ints64, MPI_INT, 0, g.comm);
  Hypergraph local_ch;
  if (g.rank != 0) {
    local_ch.nverts = meta[1];
    local_ch.nnets = meta[2];
    size_t pos = 0;
    auto take = [&](std::vector<int>& dst, int sz) {
      dst.assign(buf.begin() + (ptrdiff_t)pos, buf.begin() + (ptrdiff_t)(pos + (size_t)sz));
      pos += (size_t)sz;
    };
    take(local_ch.v_w, meta[1]);
    take(local_ch.e_w, meta[2]);
    take(local_ch.v_ptr, meta[3]);
    take(local_ch.v_nets, meta[4]);
    take(local_ch.e_ptr, meta[5]);
    take(local_ch.e_pins, meta[6]);
    local_ch.part.assign(local_ch.nverts, 0);
    local_ch.sigma.assign((size_t)local_ch.nnets * 2, 0);
  }
  const Hypergraph& ch = (g.rank == 0) ? hier.back() : local_ch;
  const uint64_t base = 0x1234ull + opt.seed;
  const int extra_sssp = opt.init_sssp ? g.nranks : 0;
  const int total_seeds = nseeds + extra_sssp;
  BisectResult my_best;
  bool has_best = false;
  for (int s = g.rank; s < total_seeds; s += g.nranks) {
    uint64_t sd = base + (uint64_t)s * 0x9e3779b9u;
    BisectResult cand = (s >= nseeds) ? sssp_2src_bisect(ch, sd, opt.eps)
                                      : ghg_seed_bisect(ch, sd, opt.eps);
    if (!has_best || (cand.balanced && !my_best.balanced) ||
        (cand.balanced == my_best.balanced && cand.cut < my_best.cut) ||
        (cand.balanced == my_best.balanced && cand.cut == my_best.cut &&
         cand.imbalance < my_best.imbalance)) {
      my_best = std::move(cand);
      has_best = true;
    }
  }
  int my_stat[3] = {has_best ? 1 : 0, my_best.balanced ? 1 : 0, my_best.cut};
  double my_imb = has_best ? my_best.imbalance : 1e9;
  std::vector<int> all_stat(g.nranks * 3, 0);
  std::vector<double> all_imb(g.nranks, 1e9);
  MPI_Gather(my_stat, 3, MPI_INT, all_stat.data(), 3, MPI_INT, 0, g.comm);
  MPI_Gather(&my_imb, 1, MPI_DOUBLE, all_imb.data(), 1, MPI_DOUBLE, 0, g.comm);
  int win_rank = 0;
  if (g.rank == 0) {
    bool best_set = false, best_bal = false;
    int best_cut = 0;
    double best_imb = 1e9;
    for (int r = 0; r < g.nranks; ++r) {
      if (!all_stat[r * 3]) continue;
      bool rb = all_stat[r * 3 + 1] != 0;
      int rc = all_stat[r * 3 + 2];
      double ri = all_imb[r];
      if (!best_set || (rb && !best_bal) || (rb == best_bal && rc < best_cut) ||
          (rb == best_bal && rc == best_cut && ri < best_imb)) {
        best_set = true;
        best_bal = rb;
        best_cut = rc;
        best_imb = ri;
        win_rank = r;
      }
    }
  }
  MPI_Bcast(&win_rank, 1, MPI_INT, 0, g.comm);
  if (win_rank == 0) {
    if (g.rank == 0) hier.back().part = std::move(my_best.part);
  } else if (g.rank == win_rank) {
    MPI_Send(my_best.part.data(), meta[1], MPI_INT, 0, 77, g.comm);
  } else if (g.rank == 0) {
    hier.back().part.assign(meta[1], 0);
    MPI_Recv(hier.back().part.data(), meta[1], MPI_INT, win_rank, 77, g.comm, MPI_STATUS_IGNORE);
  }
}

void coarsen_fold_hierarchy(Hypergraph h, const RunOpts& opt, bool prof,
                            std::vector<Hypergraph>& hier, std::vector<Clustering>& maps,
                            double& ms_phg, double& ms_contract) {
  auto clk = []() { return std::chrono::steady_clock::now(); };
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  hier.push_back(std::move(h));
  for (int guard = 0; guard < 40 && hier.back().nverts > opt.core; ++guard) {
    int cap = c_max_of(hier.back().total_weight());
    auto tc = clk();
    bool big_fold = opt.fold_flow_max_pins >= 0 && hier.back().nverts > 32768;
    int lpr = big_fold ? 1 : 4;
    int bns = big_fold ? 64 : 0;
    Clustering c = phg_cluster_level(hier.back(), opt.core, cap,
                                     opt.seed + (uint64_t)guard, 4096, lpr, bns);
    double cms = ms_since(tc);
    ms_phg += cms;
    if (prof && cms >= 50.0) {
      std::fprintf(stderr, "  [PHG_LV] g=%d n=%d nets=%d pins=%zu c_out=%d %.1fms\n",
                   guard, hier.back().nverts, hier.back().nnets, hier.back().e_pins.size(),
                   c.ncoarse, cms);
    }
    if (c.ncoarse <= 0 || c.ncoarse >= hier.back().nverts) break;
    bool bad = (int)c.fine2coarse.size() != hier.back().nverts;
    for (int x : c.fine2coarse)
      if (x < 0 || x >= c.ncoarse) bad = true;
    if (bad) break;
    maps.push_back(c);
    auto tk = clk();
    hier.push_back(contract_hypergraph(hier.back(), c, nullptr, nullptr));
    ms_contract += ms_since(tk);
  }
}

void uncoarsen_fold_hierarchy(const RunOpts& opt, bool prof, std::vector<Hypergraph>& hier,
                              const std::vector<Clustering>& maps) {
  auto clk = []() { return std::chrono::steady_clock::now(); };
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  recompute_sigma(hier.back());
  if (allow_serial_flow(hier.back(), opt)) flow_refine(hier.back(), opt.eps);
  for (int l = (int)hier.size() - 2; l >= 0; --l) {
    hier[l].part.assign(hier[l].nverts, 0);
    for (int v = 0; v < hier[l].nverts; ++v) {
      int cv = maps[l].fine2coarse[v];
      if (cv >= 0 && cv < (int)hier[l + 1].part.size()) hier[l].part[v] = hier[l + 1].part[cv];
    }
    bool skip_mid = opt.fold_flow_max_pins >= 0 && l > 2 && l < (int)hier.size() - 2 &&
                    hier[l].nverts > 16384 &&
                    hier[l + 1].nverts > (int)(0.92 * hier[l].nverts) && (l & 1);
    if (skip_mid) continue;
    auto tfm0 = clk();
    recompute_sigma(hier[l]);
    int mp = (opt.fold_flow_max_pins >= 0 &&
              (hier[l].nverts > 16384 || (int64_t)hier[l].e_pins.size() > 500000))
                 ? ((int64_t)hier[l].e_pins.size() > 1500000 ? 2 : 4)
                 : 8;
    int fm_pat = (opt.fold_flow_max_pins >= 0 &&
                  (hier[l].nverts > 4096 || (int64_t)hier[l].e_pins.size() > 250000))
                     ? std::min(4096, std::max(256, hier[l].nverts / 4))
                     : 0;
    serial_fm_refine(hier[l], opt.eps, mp, nullptr, fm_pat);
    if (allow_serial_flow(hier[l], opt)) flow_refine(hier[l], opt.eps);
    double fms = ms_since(tfm0);
    if (prof && fms >= 50.0) {
      std::fprintf(stderr, "  [FM_LV] l=%d n=%d pins=%zu mp=%d %.1fms\n",
                   l, hier[l].nverts, hier[l].e_pins.size(), mp, fms);
    }
  }
}

}  // namespace

int band_fm_polish(DistGraph& g, const RunOpts& opt, int max_band_v) {
  if (g.n == 0) return 0;
  const int64_t gpins = (opt.fold_flow_max_pins >= 0) ? global_pins(g) : 0;
  if (g.n <= 8192 && (opt.fold_flow_max_pins < 0 || gpins <= 400000)) {
    return serial_polish(g, opt);
  }
  if (opt.fold_flow_max_pins >= 0 && gpins > 800000) {
    max_band_v = (max_band_v > 0) ? std::min(max_band_v, 2048) : 2048;
  }
  if ((int)g.part.size() != g.n) g.part.assign(g.n, 0);

  std::vector<int> band_ids, v_to_band;
  std::vector<char> is_band;
  const int nb = collect_band_vertices(g, max_band_v, band_ids, v_to_band, is_band);
  if (nb == 0) return 0;

  std::vector<int> updates;
  Hypergraph hb;
  if (gather_band_subhypergraph_to_root(g, band_ids, v_to_band, is_band, hb)) {
    std::vector<char> locked(hb.nverts, 0);
    locked[0] = 1;
    locked[1] = 1;
    int bp_mp = (opt.fold_flow_max_pins >= 0 && (int64_t)hb.e_pins.size() > 300000)
                    ? ((int64_t)hb.e_pins.size() > 1000000 ? 2 : 4)
                    : 6;
    int bp_pat = (opt.fold_flow_max_pins >= 0 && (int64_t)hb.e_pins.size() > 300000)
                     ? std::min(2048, std::max(256, hb.nverts / 4))
                     : 0;
    serial_fm_refine(hb, opt.eps, bp_mp, &locked, bp_pat);
    for (int i = 0; i < nb; ++i) {
      int gv = band_ids[i];
      int np = hb.part[2 + i] ? 1 : 0;
      if (np != g.part[gv]) {
        updates.push_back(gv);
        updates.push_back(np);
      }
    }
  }
  return broadcast_band_updates(g, opt, updates);
}

namespace {

inline uint64_t df_mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

int lut_find(const std::vector<std::pair<int, int>>& lut, int key) {
  auto it = std::lower_bound(lut.begin(), lut.end(), key,
                             [](const std::pair<int, int>& a, int k) { return a.first < k; });
  return (it != lut.end() && it->first == key) ? it->second : -1;
}

struct DistFoldCtx {
  DistGraph& g;
  int rank = 0;
  int nr = 1;
  int n = 0;
  int v_beg = 0;
  int v_end = 0;
  int nloc = 0;
  std::vector<std::pair<int, int>> owned_lut;
  std::vector<std::pair<int, int>> hub_lut;

  explicit DistFoldCtx(DistGraph& graph)
      : g(graph),
        rank(graph.rank),
        nr(graph.nranks),
        n(graph.n),
        v_beg(graph.v0.empty() ? 0 : graph.v0[rank]),
        v_end(graph.v0.empty() ? 0 : graph.v0[rank + 1]),
        nloc(std::max(0, v_end - v_beg)) {
    owned_lut.reserve(g.owned_ids.size());
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) owned_lut.push_back({g.owned_ids[i], i});
    std::sort(owned_lut.begin(), owned_lut.end());
    hub_lut.reserve(g.hub_ids.size());
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) hub_lut.push_back({g.hub_ids[i], i});
    std::sort(hub_lut.begin(), hub_lut.end());
  }

  /// Expand one distributed hypergraph frontier wave using nets of size <= `net_cap`.
  void expand_wave(const std::vector<int>& front, int net_cap,
                   std::vector<uint8_t>& owned_done,
                   std::unordered_set<int>& hub_coord_done,
                   std::vector<uint8_t>& hub_done,
                   std::vector<int>& out_cands,
                   std::vector<int64_t>* out_scores = nullptr) const {
    out_cands.clear();
    if (out_scores) out_scores->clear();
    std::vector<int> touched_owned, touched_hub;
    for (int v : front) {
      if (v < v_beg || v >= v_end) continue;
      int li = v - v_beg;
      for (int e : g.inc_span(li)) {
        if (e < 0 || e >= g.nnets) continue;
        int esz = g.net_sz(e);
        if (esz < 2 || esz > net_cap) continue;
        if (g.is_sharded(e)) touched_hub.push_back(e);
        else touched_owned.push_back(e);
      }
    }
    std::sort(touched_owned.begin(), touched_owned.end());
    touched_owned.erase(std::unique(touched_owned.begin(), touched_owned.end()), touched_owned.end());
    std::sort(touched_hub.begin(), touched_hub.end());
    touched_hub.erase(std::unique(touched_hub.begin(), touched_hub.end()), touched_hub.end());

    std::vector<std::vector<int>> ship_net(nr);
    for (int e : touched_owned) {
      int own = g.net_own(e);
      if (own >= 0 && own < nr) ship_net[own].push_back(e);
    }
    std::vector<std::vector<int>> recv_net;
    alltoallv_ints(g, ship_net, recv_net);

    std::vector<std::vector<int>> ship_v(nr);
    std::vector<std::pair<int, int64_t>> scored_arr;
    auto push_cand = [&](int u, int64_t sc) {
      if (out_scores) scored_arr.push_back({u, sc});
      else out_cands.push_back(u);
    };

    for (int r = 0; r < nr; ++r) {
      for (int e : recv_net[r]) {
        int idx = lut_find(owned_lut, e);
        if (idx < 0 || owned_done[idx]) continue;
        owned_done[idx] = 1;
        int esz = std::max(2, g.net_sz(e));
        int sc = out_scores ? (int)std::min<int64_t>(
                                  INT_MAX, std::max<int64_t>(1, (1024LL * std::max(1, g.net_wt(e))) /
                                                                    (esz - 1)))
                            : 0;
        for (int u : g.owned_span(idx)) {
          if (u < 0 || u >= n) continue;
          int d = block_owner(g, u);
          if (d >= 0 && d < nr) {
            ship_v[d].push_back(u);
            if (out_scores) ship_v[d].push_back(sc);
          }
        }
      }
    }

    int loc_hub = touched_hub.empty() ? 0 : 1, glob_hub = 0;
    MPI_Allreduce(&loc_hub, &glob_hub, 1, MPI_INT, MPI_MAX, g.comm);
    if (glob_hub) {
      std::vector<std::vector<int>> ship_h(nr);
      for (int e : touched_hub) {
        int own = g.net_own(e);
        if (own >= 0 && own < nr) ship_h[own].push_back(e);
      }
      std::vector<std::vector<int>> recv_h;
      alltoallv_ints(g, ship_h, recv_h);
      std::vector<int> loc_new_hubs;
      for (int r = 0; r < nr; ++r) {
        for (int e : recv_h[r]) {
          if (hub_coord_done.insert(e).second) loc_new_hubs.push_back(e);
        }
      }
      std::vector<int> all_new_hubs;
      allgatherv_ints(g, loc_new_hubs, all_new_hubs);
      for (int e : all_new_hubs) {
        int hix = lut_find(hub_lut, e);
        if (hix < 0 || hub_done[hix]) continue;
        hub_done[hix] = 1;
        int esz = std::max(2, g.net_sz(e));
        int64_t sc = out_scores ? std::max<int64_t>(1, (1024LL * std::max(1, g.net_wt(e))) / (esz - 1))
                                : 0;
        for (int u : g.hub_pins[hix]) {
          if (u >= v_beg && u < v_end) push_cand(u, sc);
        }
      }
    }

    std::vector<std::vector<int>> recv_v;
    alltoallv_ints(g, ship_v, recv_v);
    for (int r = 0; r < nr; ++r) {
      const auto& buf = recv_v[r];
      if (out_scores) {
        for (size_t i = 0; i + 1 < buf.size(); i += 2) {
          int u = buf[i];
          if (u >= v_beg && u < v_end) push_cand(u, (int64_t)buf[i + 1]);
        }
      } else {
        for (int u : buf) {
          if (u >= v_beg && u < v_end) out_cands.push_back(u);
        }
      }
    }
    if (out_scores) {
      std::sort(scored_arr.begin(), scored_arr.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      for (size_t i = 0; i < scored_arr.size();) {
        int u = scored_arr[i].first;
        int64_t sum = 0;
        while (i < scored_arr.size() && scored_arr[i].first == u) {
          sum += scored_arr[i].second;
          i++;
        }
        out_cands.push_back(u);
        out_scores->push_back(sum);
      }
    } else {
      std::sort(out_cands.begin(), out_cands.end());
      out_cands.erase(std::unique(out_cands.begin(), out_cands.end()), out_cands.end());
    }
  }

  /// Distributed synchronous BFS returning a globally farthest vertex from `start_v`.
  int farthest_vertex(int start_v, uint64_t seed) const {
    std::vector<int> dist(nloc, -1);
    std::vector<int> front, next_front, cands;
    std::vector<uint8_t> owned_done(g.owned_ids.size(), 0);
    std::vector<uint8_t> hub_done(g.hub_ids.size(), 0);
    std::unordered_set<int> hub_coord_done;

    if (start_v >= v_beg && start_v < v_end) {
      dist[start_v - v_beg] = 0;
      front.push_back(start_v);
    }

    int net_cap = std::max(g.hub_cap * 4, 512);
    bool widened = false;
    int step = 0;
    int64_t reached = 1;
    while (step < 80) {
      expand_wave(front, net_cap, owned_done, hub_coord_done, hub_done, cands);
      next_front.clear();
      for (int u : cands) {
        int li = u - v_beg;
        if (dist[li] < 0) {
          dist[li] = step + 1;
          next_front.push_back(u);
        }
      }
      int64_t loc_f = (int64_t)next_front.size(), glob_f = 0;
      MPI_Allreduce(&loc_f, &glob_f, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
      reached += glob_f;
      if (glob_f == 0) {
        if (!widened && reached < std::min<int64_t>(n / 10, 4096)) {
          widened = true;
          net_cap = INT_MAX;
          front.clear();
          for (int li = 0; li < nloc; ++li) {
            if (dist[li] >= 0) front.push_back(v_beg + li);
          }
          continue;
        }
        break;
      }
      front.swap(next_front);
      step++;
    }

    int loc_far = start_v;
    int loc_d = -1;
    uint64_t loc_tie = ~0ull;
    for (int li = 0; li < nloc; ++li) {
      if (dist[li] < 0) continue;
      int gv = v_beg + li;
      uint64_t t = df_mix64(seed ^ ((uint64_t)gv * 0x94d049bb133111ebull));
      if (dist[li] > loc_d || (dist[li] == loc_d && t < loc_tie)) {
        loc_d = dist[li];
        loc_tie = t;
        loc_far = gv;
      }
    }
    struct FarMsg {
      int dist;
      int v;
      uint64_t tie;
    };
    FarMsg lmsg{loc_d, loc_far, loc_tie};
    std::vector<FarMsg> all((size_t)nr);
    MPI_Allgather(&lmsg, (int)sizeof(FarMsg), MPI_BYTE, all.data(), (int)sizeof(FarMsg), MPI_BYTE,
                  g.comm);
    FarMsg best = all[0];
    for (int r = 1; r < nr; ++r) {
      if (all[r].dist > best.dist || (all[r].dist == best.dist && all[r].tie < best.tie)) {
        best = all[r];
      }
    }
    return best.v;
  }

  /// Balanced 2-source multi-tier wave growing across MPI ranks without Rank-0 gather.
  void grow_2src_balanced(int s0, int s1, uint64_t seed, const RunOpts& opt, bool use_gggp,
                          std::vector<int>& out_loc_part) const {
    out_loc_part.assign(nloc, -1);
    std::vector<int> front[2];
    int64_t lw[2] = {0, 0};
    if (s0 >= v_beg && s0 < v_end) {
      out_loc_part[s0 - v_beg] = 0;
      lw[0] += std::max(1, g.vw[s0]);
      front[0].push_back(s0);
    }
    if (s1 >= v_beg && s1 < v_end && s1 != s0) {
      out_loc_part[s1 - v_beg] = 1;
      lw[1] += std::max(1, g.vw[s1]);
      front[1].push_back(s1);
    }
    int64_t gw[2] = {0, 0};
    MPI_Allreduce(lw, gw, 2, MPI_LONG_LONG, MPI_SUM, g.comm);

    const int64_t tot_w = total_weight(g);
    const int64_t max_side_w = (int64_t)std::floor((1.0 + opt.eps) * (double)tot_w / 2.0);
    const int tiers[] = {8, 32, std::max(64, g.tau_net), 512, 4096, INT_MAX};
    constexpr int kNumTiers = 6;
    int tier = 0;
    int prev_cap = 0;

    std::vector<uint8_t> owned_done[2] = {std::vector<uint8_t>(g.owned_ids.size(), 0),
                                          std::vector<uint8_t>(g.owned_ids.size(), 0)};
    std::vector<uint8_t> hub_done[2] = {std::vector<uint8_t>(g.hub_ids.size(), 0),
                                        std::vector<uint8_t>(g.hub_ids.size(), 0)};
    std::unordered_set<int> hub_coord_done[2];
    std::vector<int> cands;
    std::vector<int64_t> cscores;
    int disc_rounds = 0;

    while (true) {
      int64_t lf[2] = {(int64_t)front[0].size(), (int64_t)front[1].size()};
      int64_t gf[2] = {0, 0};
      MPI_Allreduce(lf, gf, 2, MPI_LONG_LONG, MPI_SUM, g.comm);

      if (gf[0] == 0 && gf[1] == 0) {
        if (tier + 1 < kNumTiers) {
          prev_cap = tiers[tier];
          tier++;
          int cap = tiers[tier];
          for (int li = 0; li < nloc; ++li) {
            int p = out_loc_part[li];
            if (p < 0 || gw[p] >= max_side_w) continue;
            bool has_new_edge = false;
            for (int e : g.inc_span(li)) {
              int esz = g.net_sz(e);
              if (esz > prev_cap && esz <= cap) {
                has_new_edge = true;
                break;
              }
            }
            if (has_new_edge) front[p].push_back(v_beg + li);
          }
          continue;
        }
        int loc_min_u = n;
        int64_t loc_rem_w = 0;
        for (int li = 0; li < nloc; ++li) {
          if (out_loc_part[li] < 0) {
            int gv = v_beg + li;
            if (gv < loc_min_u) loc_min_u = gv;
            loc_rem_w += std::max(1, g.vw[gv]);
          }
        }
        int glob_min_u = n;
        int64_t glob_rem_w = 0;
        MPI_Allreduce(&loc_min_u, &glob_min_u, 1, MPI_INT, MPI_MIN, g.comm);
        MPI_Allreduce(&loc_rem_w, &glob_rem_w, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
        if (glob_min_u >= n || glob_rem_w == 0) break;

        if (disc_rounds >= 8) {
          int64_t target0 = std::max<int64_t>(0, (tot_w + 1) / 2 - gw[0]);
          double frac0 = (glob_rem_w > 0) ? std::min(1.0, std::max(0.0, (double)target0 / glob_rem_w))
                                          : 0.5;
          int64_t loc_take0 = (int64_t)std::llround(frac0 * (double)loc_rem_w);
          int64_t acc0 = 0;
          for (int li = 0; li < nloc; ++li) {
            if (out_loc_part[li] >= 0) continue;
            int w = std::max(1, g.vw[v_beg + li]);
            if (acc0 < loc_take0) {
              out_loc_part[li] = 0;
              acc0 += w;
            } else {
              out_loc_part[li] = 1;
            }
          }
          break;
        }

        int s = (gw[0] <= gw[1]) ? 0 : 1;
        if (glob_min_u >= v_beg && glob_min_u < v_end) {
          out_loc_part[glob_min_u - v_beg] = s;
          int w = std::max(1, g.vw[glob_min_u]);
          lw[0] = (s == 0) ? w : 0;
          lw[1] = (s == 1) ? w : 0;
          front[s].push_back(glob_min_u);
        } else {
          lw[0] = lw[1] = 0;
        }
        int64_t dlw[2] = {0, 0};
        MPI_Allreduce(lw, dlw, 2, MPI_LONG_LONG, MPI_SUM, g.comm);
        gw[0] += dlw[0];
        gw[1] += dlw[1];
        disc_rounds++;
        continue;
      }

      int s = 0;
      if (gf[0] > 0 && gf[1] > 0) s = (gw[0] <= gw[1]) ? 0 : 1;
      else s = (gf[0] > 0) ? 0 : 1;

      expand_wave(front[s], tiers[tier], owned_done[s], hub_coord_done[s], hub_done[s], cands,
                  use_gggp ? &cscores : nullptr);
      front[s].clear();

      std::vector<std::pair<int, int64_t>> avail;
      avail.reserve(cands.size());
      int64_t loc_cand_w = 0;
      for (size_t i = 0; i < cands.size(); ++i) {
        int u = cands[i];
        if (u >= v_beg && u < v_end && out_loc_part[u - v_beg] < 0) {
          avail.push_back({u, use_gggp ? cscores[i] : 0});
          loc_cand_w += std::max(1, g.vw[u]);
        }
      }
      int64_t glob_cand_w = 0;
      MPI_Allreduce(&loc_cand_w, &glob_cand_w, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
      if (glob_cand_w <= 0) continue;

      int64_t budget = std::max<int64_t>(0, max_side_w - gw[s]);
      int64_t soft_cap = (gf[s ^ 1] > 0) ? std::max<int64_t>(256, max_side_w - gw[s]) : max_side_w;
      int64_t take_lim = std::min(budget, soft_cap);
      bool stop_side = false;
      if (take_lim <= 0) {
        front[s].clear();
        continue;
      }
      if (glob_cand_w > take_lim) {
        std::sort(avail.begin(), avail.end(), [&](const auto& a, const auto& b) {
          if (use_gggp && a.second != b.second) return a.second > b.second;
          if (use_gggp && g.vw[a.first] != g.vw[b.first]) return g.vw[a.first] < g.vw[b.first];
          uint64_t ha = df_mix64(seed ^ ((uint64_t)a.first * 0x9e3779b97f4a7c15ull));
          uint64_t hb = df_mix64(seed ^ ((uint64_t)b.first * 0x9e3779b97f4a7c15ull));
          if (ha != hb) return ha < hb;
          return a.first < b.first;
        });
        int64_t loc_take = std::max<int64_t>(
            1, (int64_t)std::llround((double)take_lim * ((double)loc_cand_w / (double)glob_cand_w)));
        int64_t kept_w = 0;
        size_t keep_n = 0;
        for (; keep_n < avail.size() && kept_w < loc_take; ++keep_n) {
          kept_w += std::max(1, g.vw[avail[keep_n].first]);
        }
        avail.resize(keep_n);
        stop_side = true;
      }

      int64_t my_add_w = 0;
      for (const auto& pr : avail) {
        int u = pr.first;
        out_loc_part[u - v_beg] = s;
        my_add_w += std::max(1, g.vw[u]);
        if (!stop_side) front[s].push_back(u);
      }
      int64_t glob_add_w = 0;
      MPI_Allreduce(&my_add_w, &glob_add_w, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
      gw[s] += glob_add_w;
    }
  }
};

void rebalance_and_refresh(DistGraph& g, const RunOpts& opt) {
  for (int rp = 0; rp < 4; ++rp) {
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, 2);
    if (weights_balanced(pw, total_weight(g), 2, opt.eps)) break;
    if (parallel_64bucket_rebalance(g, opt) == 0) break;
  }
  refresh_ghosts(g, opt.bins, opt.slack_filter);
}

void fold_solve_serial(DistGraph& g, const RunOpts& opt, int& coarse_n) {
  const bool prof = std::getenv("DIST_PATOH_PROFILE_FOLD") != nullptr;
  auto clk = []() { return std::chrono::steady_clock::now(); };
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  auto t_all0 = clk();
  Hypergraph h = gather_graph(g);
  double ms_gather = ms_since(t_all0), ms_phg = 0.0, ms_contract = 0.0, ms_init = 0.0, ms_fm = 0.0;
  std::vector<int> part(g.n, 0);
  const bool valid_fold = (g.rank == 0 && h.nverts == g.n && g.n > 0);
  std::vector<Hypergraph> hier;
  std::vector<Clustering> maps;
  if (valid_fold) {
    coarsen_fold_hierarchy(std::move(h), opt, prof, hier, maps, ms_phg, ms_contract);
    coarse_n = hier.back().nverts;
  }

  auto t_init0 = clk();
  // Broadcast seed-parallel decision from Rank 0 so every rank takes the exact same collective branch.
  int init_ctrl[2] = {0, std::max(1, opt.nseeds)};
  if (valid_fold) {
    const int64_t core_pins = (int64_t)hier.back().e_pins.size();
    int& nseeds = init_ctrl[1];
    if ((opt.fold_flow_max_pins >= 0 &&
         (hier.back().nverts > 4096 || core_pins > 200000)) ||
        core_pins > 2000000) {
      nseeds = std::min(nseeds, core_pins > 2000000 ? 8 : 16);
    }
    init_ctrl[0] =
        ((opt.parallel_fold_seeds || core_pins > 200000) && g.nranks > 1 && nseeds > 1) ? 1 : 0;
  }
  if (g.nranks > 1) MPI_Bcast(init_ctrl, 2, MPI_INT, 0, g.comm);
  if (init_ctrl[0]) {
    evaluate_fold_seeds_parallel(g, opt, valid_fold, init_ctrl[1], hier);
  } else if (valid_fold) {
    CommLog log;
    BisectResult init =
        init_partition_dist(hier.back(), opt.eps, init_ctrl[1], &log, opt.seed, opt.init_sssp);
    hier.back().part = std::move(init.part);
  }

  ms_init = ms_since(t_init0);
  if (valid_fold) {
    auto tf0 = clk();
    uncoarsen_fold_hierarchy(opt, prof, hier, maps);
    ms_fm = ms_since(tf0);
    part = hier[0].part;
    if (prof) {
      std::fprintf(stderr,
                   "[FOLD_PROF] g_n=%d levels=%zu coarse_n=%d coarse_nets=%d coarse_pins=%zu gather=%.1fms phg=%.1fms contract=%.1fms init=%.1fms uncoarsen_fm=%.1fms\n",
                   g.n, hier.size(), hier.back().nverts, hier.back().nnets, hier.back().e_pins.size(),
                   ms_gather, ms_phg, ms_contract, ms_init, ms_fm);
    }
  }
  if (g.n > 0) MPI_Bcast(part.data(), g.n, MPI_INT, 0, g.comm);
  MPI_Bcast(&coarse_n, 1, MPI_INT, 0, g.comm);
  g.part = std::move(part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);
}

void run_dist_gggp_init(DistGraph& g, const RunOpts& opt, bool use_gggp) {
  DistFoldCtx ctx(g);
  const int nseeds = 3;
  int best_cut = INT_MAX;
  bool best_bal = false;
  std::vector<int> best_part(g.n, 0);

  for (int s = 0; s < nseeds; ++s) {
    uint64_t sd = opt.seed + (uint64_t)s * 1009ull;
    int r0 = (int)(df_mix64(sd ^ 0xbf58476d1ce4e5b9ull) % (uint64_t)std::max(1, g.n));
    int s0 = ctx.farthest_vertex(r0, sd);
    int s1 = ctx.farthest_vertex(s0, sd + 17ull);
    if (s1 == s0) s1 = (s0 + std::max(1, g.n / 2)) % std::max(1, g.n);

    std::vector<int> loc_part;
    ctx.grow_2src_balanced(s0, s1, sd, opt, use_gggp, loc_part);
    std::vector<int> full_part;
    allgatherv_ints(g, loc_part, full_part, false);
    if ((int)full_part.size() != g.n) full_part.assign(g.n, 0);
    g.part = std::move(full_part);

    rebalance_and_refresh(g, opt);
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, 2);
    bool bal = weights_balanced(pw, total_weight(g), 2, opt.eps);
    int cut = distributed_connectivity(g, 2);
    if (s == 0 || (bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      best_bal = bal;
      best_cut = cut;
      best_part = g.part;
    }
  }
  g.part = std::move(best_part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);

  RunOpts ropt = opt;
  ropt.jet_fine_rounds = std::max(12, opt.jet_fine_rounds);
  ropt.jet_patience = std::max(3, opt.jet_patience);
  jet_par_refine(g, ropt);
  if (opt.band_polish_max_v > 0) {
    band_fm_polish(g, opt, std::min(opt.band_polish_max_v, 10000));
  }
  rebalance_and_refresh(g, opt);
}

/// Distributed normalized hypergraph diffusion bisection (immune to high BFS diameter).
void run_dist_diffusion_init(DistGraph& g, const RunOpts& opt) {
  const int n = g.n;
  const int nr = g.nranks;
  const int max_net_sz = std::max(64, n / 4);
  if (n <= 2) {
    g.part.assign(n, 0);
    if (n == 2) g.part[1] = 1;
    refresh_ghosts(g, opt.bins, opt.slack_filter);
    return;
  }

  std::vector<int> hub_idx(g.nnets, -1);
  std::vector<int> hub_glob;
  {
    std::vector<int> all_sh, net_to_sh;
    collect_global_sharded_hubs(g, all_sh, net_to_sh);
    std::vector<int> loc_keep;
    for (int e : all_sh) {
      if ((e % std::max(1, nr)) == g.rank && g.net_sz(e) >= 2 && g.net_sz(e) <= max_net_sz)
        loc_keep.push_back(e);
    }
    allgatherv_ints_comm(g.comm, loc_keep, hub_glob);
    std::sort(hub_glob.begin(), hub_glob.end());
    for (int i = 0; i < (int)hub_glob.size(); ++i) hub_idx[(size_t)hub_glob[(size_t)i]] = i;
  }
  const int n_sharded = (int)hub_glob.size();

  // Compute weighted vertex degree D[v] once across owned + sharded nets.
  std::vector<double> deg_w(n, 0.0);
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2 || g.net_sz(e) > max_net_sz) continue;
    auto op = g.owned_span(i);
    int esz = op.size();
    if (esz < 2) continue;
    double w = (double)std::max(1, g.net_wt(e)) / (double)(esz - 1);
    for (int u : op) {
      if (u >= 0 && u < n) deg_w[u] += w * (double)(esz - 1);
    }
  }
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets || hub_idx[e] < 0) continue;
    int esz = g.net_sz(e);
    double w = (double)std::max(1, g.net_wt(e)) / (double)std::max(1, esz - 1);
    for (int u : g.hub_pins[i]) {
      if (u >= 0 && u < n) deg_w[u] += w * (double)(esz - 1);
    }
  }
  if (nr > 1) MPI_Allreduce(MPI_IN_PLACE, deg_w.data(), n, MPI_DOUBLE, MPI_SUM, g.comm);

  const int nseeds = 3;
  int best_cut = INT_MAX;
  bool best_bal = false;
  std::vector<int> best_part(n, 0);
  const int64_t tot_w = total_weight(g);

  DistFoldCtx ctx(g);
  uint64_t gsd = opt.seed + 7919ull;
  int r0 = (int)(df_mix64(gsd ^ 0xbf58476d1ce4e5b9ull) % (uint64_t)std::max(1, n));
  int s0 = ctx.farthest_vertex(r0, gsd);
  int s1 = ctx.farthest_vertex(s0, gsd + 17ull);
  if (s1 == s0) s1 = (s0 + std::max(1, n / 2)) % std::max(1, n);

  std::vector<double> x(n), dx(n), hub_sums(std::max(1, n_sharded) * 2, 0.0);
  std::vector<int> order(n);
  for (int v = 0; v < n; ++v) order[v] = v;

  for (int s = 0; s < nseeds; ++s) {
    const uint64_t sd = opt.seed + (uint64_t)s * 1009ull;
    double wsum = 0.0;
    if (s == 2) {
      // Seed 2: harmonic electrical dipole diffused between geodesic extrema s0 and s1.
      for (int v = 0; v < n; ++v) {
        double r = (v == s0) ? -1.0 : ((v == s1) ? 1.0 : 0.0);
        x[v] = r;
        wsum += (double)std::max(1, g.vw[v]) * r;
      }
    } else {
      for (int v = 0; v < n; ++v) {
        int64_t vw = std::max(1, g.vw[v]);
        double r = ((double)((df_mix64(sd ^ (uint64_t)v) >> 11) + 1ULL)) / 9007199254740994.0 - 0.5;
        x[v] = r;
        wsum += (double)vw * r;
      }
    }
    double shift = wsum / (double)std::max<int64_t>(1, tot_w);
    double norm2 = 0.0;
    for (int v = 0; v < n; ++v) {
      x[v] -= shift;
      norm2 += x[v] * x[v];
    }
    double inv_n = 1.0 / std::sqrt(std::max(1e-18, norm2));
    for (int v = 0; v < n; ++v) x[v] *= inv_n;

    const int n_diff_iters = (n <= 4096) ? 48 : 24;
    for (int it = 0; it < n_diff_iters; ++it) {
      std::fill(dx.begin(), dx.end(), 0.0);
      for (size_t i = 0; i < g.owned_ids.size(); ++i) {
        int e = g.owned_ids[i];
        if (e < 0 || e >= g.nnets || g.net_sz(e) < 2 || g.net_sz(e) > max_net_sz) continue;
        auto pins = g.owned_span(i);
        int esz = pins.size();
        if (esz < 2) continue;
        double nsum = 0.0;
        for (int u : pins)
          if (u >= 0 && u < n) nsum += x[u];
        double mean = nsum / (double)esz;
        double w = (double)std::max(1, g.net_wt(e)) / (double)(esz - 1);
        for (int u : pins) {
          if (u >= 0 && u < n) dx[u] += w * ((double)esz * mean - x[u]);
        }
      }
      if (n_sharded > 0) {
        std::fill(hub_sums.begin(), hub_sums.end(), 0.0);
        for (size_t i = 0; i < g.hub_ids.size(); ++i) {
          int hi = hub_idx[g.hub_ids[i]];
          if (hi < 0) continue;
          for (int u : g.hub_pins[i]) {
            if (u >= 0 && u < n) {
              hub_sums[(size_t)hi * 2] += x[u];
              hub_sums[(size_t)hi * 2 + 1] += 1.0;
            }
          }
        }
        if (nr > 1) {
          MPI_Allreduce(MPI_IN_PLACE, hub_sums.data(), n_sharded * 2, MPI_DOUBLE, MPI_SUM, g.comm);
        }
        for (size_t i = 0; i < g.hub_ids.size(); ++i) {
          int e = g.hub_ids[i];
          int hi = hub_idx[e];
          if (hi < 0) continue;
          double cnt = std::max(2.0, hub_sums[(size_t)hi * 2 + 1]);
          double nsum = hub_sums[(size_t)hi * 2];
          double w = (double)std::max(1, g.net_wt(e)) / (cnt - 1.0);
          for (int u : g.hub_pins[i]) {
            if (u >= 0 && u < n) dx[u] += w * (nsum - x[u]);
          }
        }
      }
      if (nr > 1) MPI_Allreduce(MPI_IN_PLACE, dx.data(), n, MPI_DOUBLE, MPI_SUM, g.comm);

      double wmean = 0.0;
      for (int v = 0; v < n; ++v) {
        double avg = (deg_w[v] > 1e-12) ? (dx[v] / deg_w[v]) : x[v];
        x[v] = 0.25 * x[v] + 0.75 * avg;
        wmean += (double)std::max(1, g.vw[v]) * x[v];
      }
      wmean /= (double)std::max<int64_t>(1, tot_w);
      norm2 = 0.0;
      for (int v = 0; v < n; ++v) {
        x[v] -= wmean;
        norm2 += x[v] * x[v];
      }
      inv_n = 1.0 / std::sqrt(std::max(1e-18, norm2));
      for (int v = 0; v < n; ++v) x[v] *= inv_n;
    }

    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (x[a] != x[b]) return x[a] < x[b];
      return a < b;
    });
    g.part.assign(n, 1);
    int64_t acc_w = 0;
    const int64_t target_w = tot_w / 2;
    for (int v : order) {
      if (acc_w < target_w) {
        g.part[v] = 0;
        acc_w += std::max(1, g.vw[v]);
      } else {
        break;
      }
    }
    rebalance_and_refresh(g, opt);
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, 2);
    bool bal = weights_balanced(pw, tot_w, 2, opt.eps);
    int cut = distributed_connectivity(g, 2);
    if (s == 0 || (bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      best_bal = bal;
      best_cut = cut;
      best_part = g.part;
    }
  }
  // Include 1 fast distributed 2-source GGGP seed so disconnected/component cuts compete with diffusion.
  {
    std::vector<int> loc_part;
    ctx.grow_2src_balanced(s0, s1, gsd, opt, true, loc_part);
    std::vector<int> full_part;
    allgatherv_ints(g, loc_part, full_part, false);
    if ((int)full_part.size() == n) {
      g.part = std::move(full_part);
      rebalance_and_refresh(g, opt);
      std::vector<int64_t> pw;
      part_weight_vec(g, pw, 2);
      bool bal = weights_balanced(pw, tot_w, 2, opt.eps);
      int cut = distributed_connectivity(g, 2);
      if ((bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
        best_bal = bal;
        best_cut = cut;
        best_part = g.part;
      }
    }
  }
  g.part = std::move(best_part);
  refresh_ghosts(g, opt.bins, opt.slack_filter);

  RunOpts ropt = opt;
  ropt.jet_fine_rounds = std::max(12, opt.jet_fine_rounds);
  ropt.jet_patience = std::max(3, opt.jet_patience);
  jet_par_refine(g, ropt);
  if (opt.band_polish_max_v > 0) {
    band_fm_polish(g, opt, std::min(opt.band_polish_max_v, 10000));
  }
  rebalance_and_refresh(g, opt);
}

void dist_fold_bisect(DistGraph& g, const RunOpts& opt, int& coarse_n) {
  auto t0 = std::chrono::steady_clock::now();
  const bool prof = std::getenv("DIST_PATOH_PROFILE_FOLD") != nullptr;

  const std::string& mode = opt.dist_fold_mode;
  const bool is_ml = (mode == "ml" || mode == "ml_diff");
  if (is_ml) {
    const bool use_diff = (mode == "ml_diff");
    const int small_thresh = use_diff ? std::max(opt.core * 2, 512)
                                    : std::max(opt.core * 8, 4096);
    const int64_t tot_w = total_weight(g);
    const int c_max =
        std::max(2, (int)std::min<int64_t>(tot_w / std::max(opt.core, 320),
                                           (int64_t)(0.02 * (double)tot_w)));
    std::vector<CompactDistGraph> ml_cg;
    std::vector<std::vector<int>> ml_up;
    DistGraph cur;
    bool cur_is_g = true;

    for (int lvl = 0; lvl < 20; ++lvl) {
      const DistGraph& ref = cur_is_g ? g : cur;
      if (ref.n <= small_thresh) break;
      if (opt.gpu_fold_handoff_pins > 0 && ref.n <= 250000 &&
          global_pins(ref) <= opt.gpu_fold_handoff_pins) {
        break;
      }
      const int lvl_cap = (use_diff && ref.n <= 8192) ? c_max_of(tot_w) : c_max;
      CoarsenInfo info;
      DistGraph nxt = dist_linear_phg_coarsen_once(ref, opt, lvl_cap, info, lvl);
      if (!info.shrunk || info.ncoarse <= 0 || info.ncoarse >= (int)((double)ref.n * 0.98)) break;
      bool drop_mid = false;
      if (!cur_is_g && opt.stack_stride > 1.0 && !ml_up.empty()) {
        int prev_kept_n = ml_cg.empty() ? g.n : ml_cg.back().n;
        if ((double)prev_kept_n < (double)cur.n * opt.stack_stride) drop_mid = true;
      }
      if (drop_mid) {
        auto& prev_up = ml_up.back();
        for (size_t i = 0; i < prev_up.size(); ++i) {
          int mid = prev_up[i];
          if (mid >= 0 && mid < (int)info.coarse_of.size())
            prev_up[i] = info.coarse_of[(size_t)mid];
        }
        cur = std::move(nxt);
        trim_host_heap();
      } else {
        ml_up.push_back(std::move(info.coarse_of));
        if (!cur_is_g) ml_cg.push_back(compact_dist_graph(std::move(cur)));
        cur = std::move(nxt);
        cur_is_g = false;
      }
    }

    auto tr0 = std::chrono::steady_clock::now();
    RunOpts ropt = opt;
    ropt.jet_patience = std::max(3, opt.jet_patience);
    if (cur_is_g) {
      if (use_diff) run_dist_diffusion_init(g, opt);
      else run_dist_gggp_init(g, opt, true);
      coarse_n = g.n;
    } else {
      if (use_diff) {
        if (opt.gpu_fold_handoff_pins > 0 && cur.n <= 250000 &&
            global_pins(cur) <= opt.gpu_fold_handoff_pins) {
          fold_solve_serial(cur, opt, coarse_n);
        } else {
          run_dist_diffusion_init(cur, opt);
          coarse_n = cur.n;
        }
      } else if (cur.n <= small_thresh ||
                 (opt.gpu_fold_handoff_pins > 0 && cur.n <= 250000 &&
                  global_pins(cur) <= opt.gpu_fold_handoff_pins)) {
        fold_solve_serial(cur, opt, coarse_n);
      } else {
        run_dist_gggp_init(cur, opt, true);
        coarse_n = cur.n;
      }
      int last_band_n = -1;
      for (int l = (int)ml_up.size() - 1; l >= 0; --l) {
        DistGraph fine_buf;
        DistGraph& fine = (l == 0) ? g : fine_buf;
        if (l > 0) {
          fine_buf = restore_dist_graph(std::move(ml_cg[(size_t)l - 1]));
        }
        fine.part.assign(fine.n, 0);
        for (int v = 0; v < fine.n && v < (int)ml_up[(size_t)l].size(); ++v) {
          int c = ml_up[(size_t)l][v];
          if (c >= 0 && c < (int)cur.part.size()) fine.part[v] = cur.part[c];
        }
        refresh_ghosts(fine, opt.bins, opt.slack_filter);
        RunOpts lvl_opt = ropt;
        const int dense_cap = (fine.nnets > 500000) ? 4 : 6;
        lvl_opt.jet_fine_rounds =
            (l == 0) ? std::max(8, opt.jet_fine_rounds)
                     : (opt.jet_fine_rounds > 0 ? std::min(opt.jet_fine_rounds, dense_cap)
                                                : dense_cap);
        jet_par_refine(fine, lvl_opt);
        if (opt.band_polish_max_v > 0 &&
            (l == 0 || last_band_n < 0 || fine.n >= (int)(last_band_n * 2.0))) {
          band_fm_polish(fine, opt, std::min(opt.band_polish_max_v, 10000));
          last_band_n = fine.n;
        }
        rebalance_and_refresh(fine, opt);
        if (l > 0) cur = std::move(fine_buf);
      }
    }
    int fcut = prof ? distributed_connectivity(g, 2) : 0;
    if (prof && g.rank == 0) {
      double tot_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      double ref_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      std::fprintf(stderr,
                   "[DIST_FOLD_PROF] mode=%s g_n=%d levels=%zu coarse_n=%d cut=%d total=%.1fms uncoarsen=%.1fms\n",
                   mode.c_str(), g.n, ml_up.size(), coarse_n, fcut, tot_ms, ref_ms);
    }
    return;
  }

  auto tr0 = std::chrono::steady_clock::now();
  if (mode == "diff") {
    run_dist_diffusion_init(g, opt);
  } else {
    const bool use_gggp = (mode == "gggp");
    run_dist_gggp_init(g, opt, use_gggp);
  }
  coarse_n = g.n;
  int fcut = prof ? distributed_connectivity(g, 2) : 0;
  if (prof && g.rank == 0) {
    double tot_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double ref_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
    std::fprintf(stderr,
                 "[DIST_FOLD_PROF] mode=%s g_n=%d cut=%d total=%.1fms refine=%.1fms\n",
                 opt.dist_fold_mode.c_str(), g.n, fcut, tot_ms, ref_ms);
  }
}

}  // namespace

void fold_solve(DistGraph& g, const RunOpts& opt, int& coarse_n) {
  coarse_n = g.n;
  if (opt.dist_fold && g.nranks > 1 && g.n > std::max(opt.core * 4, opt.dist_fold_min_n)) {
    dist_fold_bisect(g, opt, coarse_n);
    return;
  }
  fold_solve_serial(g, opt, coarse_n);
}

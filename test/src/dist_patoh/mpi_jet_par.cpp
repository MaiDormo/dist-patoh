#include "mpi_jet_par.hpp"
#include "kway_fm.hpp"
#include "mpi_refine.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {

uint64_t jet_hash(int v, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)v ^ (seed * 0x9e3779b97f4a7c15ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

int bucket_for_loss(int loss) {
  if (loss <= 0) return 0;
  int b = 1;
  int th = 1;
  while (b < 63 && loss > th) {
    b++;
    th = (th < (1 << 29)) ? (th * 2) : INT_MAX;
  }
  return b;
}

// Compute priority-suppressed parallel move mask on boundary vertices using
// shared small nets (<= tau_net) as conflict cliques.
int run_jet_wave(DistGraph& g, const RunOpts& opt, int gain_floor, uint64_t round_seed) {
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  const int rank = g.rank;
  const int nr = g.nranks;
  const int n = g.n;
  if (n <= 0) return 0;

  struct Cand {
    int v = -1;
    int gain = 0;
    uint64_t prio = 0;
  };

  std::vector<Cand> mine;
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    bool boundary = false;
    for (int j = 0; j < (int)g.inc[li].size(); ++j) {
      if (j >= (int)g.g0[li].size()) break;
      int s0 = g.g0[li][j], s1 = g.g1[li][j];
      if ((s0 > 0 && s1 > 0) || (g.part[v] == 0 && s0 == 1) || (g.part[v] == 1 && s1 == 1)) {
        boundary = true;
        break;
      }
    }
    if (!boundary) continue;
    int gain = ghost_gain(g, v);
    if (gain < gain_floor) continue;
    mine.push_back({v, gain, jet_hash(v, round_seed)});
  }

  // Exchange active candidates across ranks so each small-net owner / local check resolves conflicts.
  std::vector<int> flat;
  flat.reserve(mine.size() * 4);
  for (const auto& c : mine) {
    flat.push_back(c.v);
    flat.push_back(c.gain);
    flat.push_back((int)(c.prio & 0xffffffffu));
    flat.push_back((int)(c.prio >> 32));
  }
  int cnt = (int)flat.size();
  std::vector<int> counts(nr), displ(nr);
  MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, g.comm);
  int total = 0;
  for (int r = 0; r < nr; ++r) {
    displ[r] = total;
    total += counts[r];
  }
  std::vector<int> all(std::max(1, total));
  MPI_Allgatherv(flat.empty() ? all.data() : flat.data(), cnt, MPI_INT, all.data(),
                 counts.data(), displ.data(), MPI_INT, g.comm);
  g.ints_sent += cnt;
  g.comm_ints += total;

  std::vector<int> cand_gain(n, std::numeric_limits<int>::min());
  std::vector<uint64_t> cand_prio(n, 0);
  std::vector<int> cand_list;
  cand_list.reserve((size_t)(total / 4));
  for (int i = 0; i + 3 < total; i += 4) {
    int v = all[i];
    if (v < 0 || v >= n) continue;
    int gn = all[i + 1];
    uint64_t pr = ((uint64_t)(uint32_t)all[i + 3] << 32) | (uint32_t)all[i + 2];
    cand_gain[v] = gn;
    cand_prio[v] = pr;
    cand_list.push_back(v);
  }
  if (cand_list.empty()) return 0;

  // Priority neighbor-conflict suppression over owned small nets:
  // Exchange ONLY suppressed vertex indices (sparse O(|cand|)) instead of dense O(n).
  std::vector<int> sup_send;
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_size[e] < 2 || g.net_size[e] > g.tau_net) continue;
    int best_v = -1;
    for (int u : g.owned_pins[i]) {
      if (u < 0 || u >= n || cand_gain[u] == std::numeric_limits<int>::min()) continue;
      if (best_v < 0 || cand_gain[u] > cand_gain[best_v] ||
          (cand_gain[u] == cand_gain[best_v] && cand_prio[u] < cand_prio[best_v]) ||
          (cand_gain[u] == cand_gain[best_v] && cand_prio[u] == cand_prio[best_v] && u < best_v)) {
        best_v = u;
      }
    }
    if (best_v < 0) continue;
    for (int u : g.owned_pins[i]) {
      if (u >= 0 && u < n && u != best_v && cand_gain[u] != std::numeric_limits<int>::min())
        sup_send.push_back(u);
    }
  }
  std::sort(sup_send.begin(), sup_send.end());
  sup_send.erase(std::unique(sup_send.begin(), sup_send.end()), sup_send.end());
  int scnt = (int)sup_send.size();
  std::vector<int> scounts(nr), sdispl(nr);
  MPI_Allgather(&scnt, 1, MPI_INT, scounts.data(), 1, MPI_INT, g.comm);
  int stot = 0;
  for (int r = 0; r < nr; ++r) {
    sdispl[r] = stot;
    stot += scounts[r];
  }
  std::vector<int> sall(std::max(1, stot));
  MPI_Allgatherv(sup_send.empty() ? sall.data() : sup_send.data(), scnt, MPI_INT, sall.data(),
                 scounts.data(), sdispl.data(), MPI_INT, g.comm);
  g.comm_ints += stot;

  std::vector<char> suppressed_glob(n, 0);
  for (int i = 0; i < stot; ++i)
    if (sall[i] >= 0 && sall[i] < n) suppressed_glob[sall[i]] = 1;

  int moved = 0;
  for (int v : cand_list) {
    if (suppressed_glob[v]) continue;
    g.part[v] ^= 1;
    moved++;
  }
  return moved;
}

}  // namespace

int parallel_64bucket_rebalance(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 1) return 0;
  if ((int)g.part.size() != g.n) g.part.assign(g.n, 0);
  int64_t tot = total_weight(g);
  double cap = (1.0 + opt.eps) * (double)tot / 2.0;

  std::vector<int64_t> pw;
  part_weight_vec(g, pw, 2);
  int over_p = -1;
  if ((double)pw[0] > cap + 1e-6) over_p = 0;
  else if ((double)pw[1] > cap + 1e-6) over_p = 1;
  if (over_p < 0) return 0;

  refresh_ghosts(g, opt.bins, opt.slack_filter);
  int64_t excess = pw[over_p] - (int64_t)std::floor(cap);
  if (excess <= 0) excess = 1;

  struct RebCand {
    int v = -1;
    int w = 1;
    int loss = 0;
    int bucket = 0;
  };
  std::vector<RebCand> local_cands;
  long long loc_bw[64] = {0};

  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    if (g.part[v] != over_p) continue;
    int loss = -ghost_gain(g, v);
    int b = bucket_for_loss(loss);
    int w = std::max(1, g.vw[v]);
    local_cands.push_back({v, w, loss, b});
    loc_bw[b] += w;
  }

  long long glob_bw[64] = {0};
  MPI_Allreduce(loc_bw, glob_bw, 64, MPI_LONG_LONG, MPI_SUM, g.comm);

  int64_t pref = 0;
  int cutoff_b = 63;
  for (int b = 0; b < 64; ++b) {
    pref += glob_bw[b];
    if (pref >= excess) {
      cutoff_b = b;
      break;
    }
  }

  // Filter local candidates up to cutoff_b cleanly and apply exact deterministic prefix within cutoff_b.
  std::vector<int> ship;
  for (const auto& c : local_cands) {
    if (c.bucket <= cutoff_b) {
      ship.push_back(c.v);
      ship.push_back(c.loss);
      ship.push_back(c.w);
    }
  }
  int cnt = (int)ship.size();
  std::vector<int> counts(g.nranks), displ(g.nranks);
  MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, g.comm);
  int total = 0;
  for (int r = 0; r < g.nranks; ++r) {
    displ[r] = total;
    total += counts[r];
  }
  std::vector<int> all(std::max(1, total));
  MPI_Allgatherv(ship.empty() ? all.data() : ship.data(), cnt, MPI_INT, all.data(),
                 counts.data(), displ.data(), MPI_INT, g.comm);
  g.comm_ints += total;

  struct Pick {
    int v, loss, w;
  };
  std::vector<Pick> picks;
  picks.reserve((size_t)(total / 3));
  for (int i = 0; i + 2 < total; i += 3) picks.push_back({all[i], all[i + 1], all[i + 2]});
  std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) {
    if (a.loss != b.loss) return a.loss < b.loss;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  });

  int moved = 0;
  int64_t cur_over = pw[over_p];
  int64_t cur_under = pw[1 - over_p];
  for (const auto& p : picks) {
    if (cur_over <= cap + 1e-6) break;
    if ((double)(cur_under + p.w) > cap + 1e-6 && cur_over - p.w >= (int64_t)std::floor(cap))
      continue;
    g.part[p.v] = 1 - over_p;
    cur_over -= p.w;
    cur_under += p.w;
    moved++;
  }
  return moved;
}

int jet_par_refine(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 1) return 0;
  if ((int)g.part.size() != g.n) g.part.assign(g.n, 0);

  refresh_ghosts(g, opt.bins, opt.slack_filter);
  const int64_t tot = total_weight(g);
  std::vector<int> best_part = g.part;
  std::vector<int64_t> w0;
  part_weight_vec(g, w0, 2);
  bool best_bal = weights_balanced(w0, tot, 2, opt.eps);
  int best_cut = distributed_connectivity(g, 2);
  const int init_cut = best_cut;

  const int rounds = std::max(2, opt.rounds);
  int neg_floor = -std::max(1, (int)std::ceil(std::sqrt((double)std::max(1, init_cut)) * 0.25));
  int total_moved = 0;

  for (int r = 0; r < rounds; ++r) {
    // Alternate unconstrained Jet wave (negative floor on even passes if balanced) + rebalancing + afterburner
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    int moved = run_jet_wave(g, opt, explore ? neg_floor : 1, opt.seed ^ ((uint64_t)(r + 1) * 0x9e37ull));
    total_moved += moved;
    total_moved += parallel_64bucket_rebalance(g, opt);
    // Positive-gain afterburner rounds after rebalancing
    for (int ab = 0; ab < 2; ++ab) {
      int am = run_jet_wave(g, opt, 1, opt.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull));
      total_moved += am;
      total_moved += parallel_64bucket_rebalance(g, opt);
      if (am == 0) break;
    }

    refresh_ghosts(g, opt.bins, opt.slack_filter);
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, 2);
    bool bal = weights_balanced(pw, tot, 2, opt.eps);
    int cut = distributed_connectivity(g, 2);
    if ((bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      best_bal = bal;
      best_cut = cut;
      best_part = g.part;
    } else if (!explore && cut > best_cut && best_bal) {
      // Roll back only from greedy phases when no gain remains.
      g.part = best_part;
    }
  }

  g.part = best_part;
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  return total_moved;
}

int kway_vol_polish(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 2 || opt.k <= 2) return 0;
  if ((int)g.part.size() != g.n) return 0;

  const int64_t tot = total_weight(g);
  int before_cut = distributed_connectivity(g, opt.k);
  int64_t before_vol = distributed_comm_volume(g, opt.k);
  std::vector<int64_t> before_w;
  part_weight_vec(g, before_w, opt.k);
  bool before_bal = weights_balanced(before_w, tot, opt.k, opt.eps);

  // Path 1: On mid/coarse graphs (n <= 32768), run exact KWayState multi-round FM polish on rank 0
  // keeping any strictly improved connectivity/SOED solution.
  if (g.n <= 32768) {
    Hypergraph h = gather_graph(g);
    std::vector<int> out_part = g.part;
    int accepted = 0;
    if (g.rank == 0 && h.nverts == g.n && h.nnets > 0) {
      KWayState ks = kway_from_topology(h, g.part, opt.k);
      int ks_before = kway_cut(ks);
      kway_refine(ks, opt.eps, /*phi=*/2.5, /*maxrounds=*/8, /*nemu_gpus=*/4, nullptr,
                  /*gain_floor=*/1.0, nullptr);
      int ks_after = kway_cut(ks);
      std::vector<int64_t> kw(opt.k, 0);
      for (int v = 0; v < g.n; ++v) kw[ks.part[v]] += g.vw[v];
      bool ks_bal = weights_balanced(kw, tot, opt.k, opt.eps);
      if ((ks_bal && !before_bal) || (ks_bal == before_bal && ks_after < ks_before)) {
        out_part = ks.part;
        accepted = 1;
      }
    }
    MPI_Bcast(&accepted, 1, MPI_INT, 0, g.comm);
    if (accepted) {
      MPI_Bcast(out_part.data(), g.n, MPI_INT, 0, g.comm);
      g.part.swap(out_part);
      return 1;
    }
  }

  // Path 2: Distributed k-way boundary move sweep using global hub bitmasks & local small nets.
  const int k = opt.k;
  double cap = (1.0 + opt.eps) * (double)tot / (double)k;
  int any_moved = 0;
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, k);

    // Count parts on sharded hub nets globally so each rank knows all multi-part counts.
    std::vector<int> hub_counts((size_t)g.nnets * k, 0);
    if (!g.hub_ids.empty() || g.nranks > 1) {
      int any_hub = g.hub_ids.empty() ? 0 : 1;
      MPI_Allreduce(MPI_IN_PLACE, &any_hub, 1, MPI_INT, MPI_MAX, g.comm);
      if (any_hub && g.nnets > 0) {
        for (size_t i = 0; i < g.hub_ids.size(); ++i) {
          int e = g.hub_ids[i];
          if (e < 0 || e >= g.nnets) continue;
          for (int v : g.hub_pins[i]) {
            if (v >= 0 && v < g.n) {
              int p = g.part[v];
              if (p >= 0 && p < k) hub_counts[(size_t)e * k + p]++;
            }
          }
        }
        MPI_Allreduce(MPI_IN_PLACE, hub_counts.data(), g.nnets * k, MPI_INT, MPI_SUM, g.comm);
      }
    }

    // Deliver small-net part histograms (flat O(1) lookup) to ranks holding pins.
    std::vector<int> small_hist((size_t)g.nnets * k, 0);
    std::vector<char> have_small(g.nnets, 0);
    std::vector<std::vector<int>> ship(g.nranks);
    std::vector<char> seen(g.nranks, 0);
    std::vector<int> hcnt(k, 0);
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
      std::fill(hcnt.begin(), hcnt.end(), 0);
      for (int v : g.owned_pins[i])
        if (v >= 0 && v < g.n && g.part[v] >= 0 && g.part[v] < k) hcnt[g.part[v]]++;
      std::copy(hcnt.begin(), hcnt.end(), &small_hist[(size_t)e * k]);
      have_small[e] = 1;
      std::fill(seen.begin(), seen.end(), 0);
      for (int v : g.owned_pins[i]) {
        int d = block_owner(g, v);
        if (d != g.rank && d >= 0 && d < g.nranks && !seen[d]) {
          seen[d] = 1;
          ship[d].push_back(e);
          ship[d].insert(ship[d].end(), hcnt.begin(), hcnt.end());
        }
      }
    }
    std::vector<std::vector<int>> recv;
    alltoallv_ints(g, ship, recv);
    for (int r = 0; r < g.nranks; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + (size_t)k < buf.size(); i += (size_t)(k + 1)) {
        int e = buf[i];
        if (e >= 0 && e < g.nnets && !have_small[e]) {
          std::copy(buf.begin() + (ptrdiff_t)i + 1, buf.begin() + (ptrdiff_t)i + 1 + k,
                    &small_hist[(size_t)e * k]);
          have_small[e] = 1;
        }
      }
    }

    // Evaluate best target partition per local vertex.
    struct KMove {
      int v, from, to, gain, w;
    };
    std::vector<KMove> loc_moves;
    std::vector<int> gains(k, 0);
    for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
      int from = g.part[v];
      int vw = std::max(1, g.vw[v]);
      if (from < 0 || from >= k) continue;
      std::fill(gains.begin(), gains.end(), 0);
      int li = v - g.v0[g.rank];
      for (int e : g.inc[li]) {
        if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
        int ew = g.net_w[e];
        const int* hc = nullptr;
        if (g.sharded[e]) hc = &hub_counts[(size_t)e * k];
        else if (have_small[e]) hc = &small_hist[(size_t)e * k];
        if (!hc) continue;
        bool lose_from = (hc[from] == 1);
        for (int to = 0; to < k; ++to) {
          if (to == from) continue;
          int delta = 0;
          if (lose_from) delta += ew;
          if (hc[to] == 0) delta -= ew;
          gains[to] += delta;
        }
      }
      int best_to = -1, best_g = 0;
      for (int to = 0; to < k; ++to) {
        if (to == from) continue;
        if ((double)(pw[to] + vw) > cap + 1e-6) continue;
        if (gains[to] > best_g) {
          best_g = gains[to];
          best_to = to;
        }
      }
      if (best_to >= 0 && best_g > 0) loc_moves.push_back({v, from, best_to, best_g, vw});
    }

    std::sort(loc_moves.begin(), loc_moves.end(), [](const KMove& a, const KMove& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      return a.v < b.v;
    });
    if ((int)loc_moves.size() > std::max(64, opt.frontier))
      loc_moves.resize((size_t)std::max(64, opt.frontier));

    std::vector<int> flat;
    flat.reserve(loc_moves.size() * 5);
    for (const auto& m : loc_moves) {
      flat.push_back(m.v);
      flat.push_back(m.from);
      flat.push_back(m.to);
      flat.push_back(m.gain);
      flat.push_back(m.w);
    }
    int cnt = (int)flat.size();
    std::vector<int> counts(g.nranks), displ(g.nranks);
    MPI_Allgather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, g.comm);
    int total = 0;
    for (int r = 0; r < g.nranks; ++r) {
      displ[r] = total;
      total += counts[r];
    }
    std::vector<int> all(std::max(1, total));
    MPI_Allgatherv(flat.empty() ? all.data() : flat.data(), cnt, MPI_INT, all.data(),
                   counts.data(), displ.data(), MPI_INT, g.comm);
    g.comm_ints += total;

    std::vector<KMove> allm;
    for (int i = 0; i + 4 < total; i += 5)
      allm.push_back({all[i], all[i + 1], all[i + 2], all[i + 3], all[i + 4]});
    std::sort(allm.begin(), allm.end(), [](const KMove& a, const KMove& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      return a.v < b.v;
    });

    std::vector<int> saved_part = g.part;
    int applied_pass = 0;
    for (const auto& m : allm) {
      if ((double)(pw[m.to] + m.w) > cap + 1e-6) continue;
      if (g.part[m.v] != m.from) continue;
      g.part[m.v] = m.to;
      pw[m.from] -= m.w;
      pw[m.to] += m.w;
      applied_pass++;
    }
    if (applied_pass == 0) break;

    int after_cut = distributed_connectivity(g, k);
    int64_t after_vol = distributed_comm_volume(g, k);
    std::vector<int64_t> after_w;
    part_weight_vec(g, after_w, k);
    bool after_bal = weights_balanced(after_w, tot, k, opt.eps);
    bool better = (after_bal && !before_bal) ||
                  (after_bal == before_bal &&
                   (after_cut < before_cut || (after_cut == before_cut && after_vol < before_vol)));
    if (better) {
      before_cut = after_cut;
      before_vol = after_vol;
      before_bal = after_bal;
      any_moved = 1;
    } else {
      g.part.swap(saved_part);
      break;
    }
  }
  return any_moved;
}

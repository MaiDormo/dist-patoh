#include "mpi/mpi_jet_par.hpp"
#include "serial/kway_fm.hpp"
#include "mpi/mpi_cuda_kernels.hpp"
#include "mpi/mpi_refine.hpp"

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

// Boundary-restricted uncoarsening oracle for Jet conflict ordering ord(v)
// and rebalance eviction fragility. Evaluates only on active boundary candidates in O(deg(v)).
void eval_boundary_jet_oracle(const DistGraph& g, int v, int64_t& tight_save,
                              int64_t& frag_syn, int64_t& cut_pen) {
  tight_save = 0;
  frag_syn = 0;
  cut_pen = 0;
  int li = v - g.v0[g.rank];
  if (li < 0 || li >= g.inc_verts()) return;
  int p = (v >= 0 && v < (int)g.part.size() && g.part[v]) ? 1 : 0;
  auto nets = g.loc_span(li);
  const int n_space = g.loc_n_nets();
  for (int j = 0; j < (int)nets.size(); ++j) {
    if (!g.has_ghost_slot(li, j)) break;
    uint8_t s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
    if (s0 == 255 || s1 == 255) continue;
    int le = nets[j];
    if (le < 0 || le >= n_space) continue;
    int64_t w = std::max(1, g.loc_net_wt(le));
    int64_t sz = std::max(2, std::min(64, g.loc_net_sz(le)));
    uint8_t s_my = (p == 0) ? s0 : s1;
    uint8_t s_oth = (p == 0) ? s1 : s0;
    if (s_my == 1 && s_oth > 0) {
      tight_save += (w * 64) / sz;
    } else if (s_my == 2 && s_oth > 0) {
      frag_syn += (w * 32) / sz;
    }
    if (s_oth == 0) {
      cut_pen += (w * 48) / sz;
    }
  }
}

uint64_t jet_oracle_prio(const DistGraph& g, const RunOpts& opt, int v, uint64_t round_seed) {
  uint64_t h = jet_hash(v, round_seed);
  if (!opt.jet_oracle) return h;
  int64_t tight_save = 0, frag_syn = 0, cut_pen = 0;
  eval_boundary_jet_oracle(g, v, tight_save, frag_syn, cut_pen);
  int64_t scale_num = std::max(1, g.n);
  int64_t scale_den = std::max(scale_num, (int64_t)(g.n_orig > 0 ? g.n_orig : g.n));
  // Weight penalty scaled by level ratio |V_i| / |V_0|: penalize heavy coarse supernode moves more.
  int64_t w_v = std::max(1, v < (int)g.vw.size() ? g.vw[v] : 1);
  int64_t w_pen = std::min<int64_t>(512, (w_v * 16 * scale_num) / scale_den);
  int64_t score = 4 * tight_save + 2 * frag_syn - 3 * cut_pen - w_pen;
  int64_t biased = 0x40000000LL - std::max<int64_t>(-0x3FFFFFF0LL, std::min<int64_t>(0x3FFFFFF0LL, score));
  uint32_t ord_rank = (uint32_t)biased;
  return ((uint64_t)ord_rank << 32) | (h & 0xFFFFFFFFULL);
}

int jet_oracle_rebalance_frag(const DistGraph& g, const RunOpts& opt, int v) {
  if (!opt.jet_oracle) return 0;
  int64_t tight_save = 0, frag_syn = 0, cut_pen = 0;
  eval_boundary_jet_oracle(g, v, tight_save, frag_syn, cut_pen);
  // Lower fragility score = better rebalance eviction candidate (fewer fresh cuts, higher 2-pin synergy).
  int64_t frag = 3 * cut_pen - 2 * frag_syn - tight_save;
  return (int)std::max<int64_t>(-100000000LL, std::min<int64_t>(100000000LL, frag));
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

void fill_gpu_jet_inputs(const DistGraph& g, int loc,
                         const uint8_t*& out_g0,
                         const uint8_t*& out_g1,
                         int& out_total_inc,
                         std::vector<uint8_t>& flat_g0_fallback,
                         std::vector<uint8_t>& flat_g1_fallback,
                         std::vector<uint8_t>& part_loc) {
  part_loc.resize((size_t)loc);
  int v0 = g.v0[g.rank];
  for (int li = 0; li < loc; ++li)
    part_loc[li] = ((v0 + li) < (int)g.part.size() && g.part[v0 + li]) ? 1 : 0;
  if ((int)g.g_ptr.size() == loc + 1 &&
      (int)g.g0_flat.size() == g.g_ptr[loc] &&
      (int)g.g1_flat.size() == g.g_ptr[loc]) {
    out_total_inc = g.g_ptr[loc];
    out_g0 = g.g0_flat.data();
    out_g1 = g.g1_flat.data();
    return;
  }
  int total_inc = g.inc_verts() >= loc ? (int)g.inc_ptr[loc] : 0;
  if (total_inc == 0) {
    for (int li = 0; li < loc; ++li) total_inc += g.inc_span(li).size();
  }
  flat_g0_fallback.assign((size_t)total_inc, 255);
  flat_g1_fallback.assign((size_t)total_inc, 255);
  out_total_inc = total_inc;
  out_g0 = flat_g0_fallback.data();
  out_g1 = flat_g1_fallback.data();
}

void invalidate_ghost_cache(DistGraph& g) {
  std::fill(g.g0_flat.begin(), g.g0_flat.end(), (uint8_t)255);
  std::fill(g.g1_flat.begin(), g.g1_flat.end(), (uint8_t)255);
  std::fill(g.owned_sig0.begin(), g.owned_sig0.end(), 0);
  std::fill(g.owned_sig1.begin(), g.owned_sig1.end(), 0);
}

int ghost_gain_pfanout(const DistGraph& g, int v, const int lut[9]) {
  if (v < g.v0[g.rank] || v >= g.v0[g.rank + 1]) return 0;
  int li = v - g.v0[g.rank];
  int p = (v < (int)g.part.size() && g.part[v]) ? 1 : 0;
  int64_t gain_q10 = 0;
  auto sp = g.loc_span(li);
  for (int j = 0; j < (int)sp.size(); ++j) {
    int le = sp[j];
    if (!g.has_ghost_slot(li, j)) continue;
    uint8_t s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
    if (s0 == 255 || s1 == 255) continue;
    int64_t w = std::max(1, g.loc_net_wt(le));
    int smy = (p == 0) ? (int)s0 : (int)s1;
    int soth = (p == 0) ? (int)s1 : (int)s0;
    if (smy <= 0) continue;
    int a = (smy - 1 < 9) ? lut[smy - 1] : 0;
    int b = (soth < 9) ? lut[soth] : 0;
    gain_q10 += w * (int64_t)(a - b);
  }
  if (gain_q10 > 2000000000LL) gain_q10 = 2000000000LL;
  if (gain_q10 < -2000000000LL) gain_q10 = -2000000000LL;
  return (int)gain_q10;
}

// Compute priority-suppressed or deterministic prefix-exact parallel move mask
// on boundary vertices.
int run_jet_wave(DistGraph& g, const RunOpts& opt, int gain_floor,
                 uint64_t round_seed, GpuJetGraph* gpu_jet = nullptr,
                 int p_q10 = 1024, int* io_ghost_bins = nullptr) {
  const bool use_pf = (p_q10 > 0 && p_q10 < 1024 && !opt.det_jet);
  const int target_bins = use_pf ? std::max(8, opt.bins) : opt.bins;
  if (io_ghost_bins) {
    if (*io_ghost_bins != target_bins) {
      invalidate_ghost_cache(g);
      *io_ghost_bins = target_bins;
    }
  } else if (use_pf) {
    invalidate_ghost_cache(g);
  }
  refresh_ghosts(g, target_bins, opt.slack_filter);
  int pf_lut[9] = {};
  if (use_pf) {
    double p = (double)p_q10 / 1024.0;
    double q = 1.0 - p;
    double pw = p;
    for (int c = 0; c < 9; ++c) {
      pf_lut[c] = (int)(pw * 1024.0 + 0.5);
      pw *= q;
    }
  }
  const int eff_floor =
      use_pf ? (gain_floor > 0 ? 1
                               : (int)std::max<int64_t>(-2000000000LL,
                                                        (int64_t)gain_floor * (int64_t)p_q10))
             : gain_floor;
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
  const int loc = std::max(0, g.v0[rank + 1] - g.v0[rank]);
  std::vector<int> gpu_gains;
  std::vector<uint8_t> gpu_bnd;
  bool pass_gpu = false;
  if (gpu_jet && opt.use_cuda != 0) {
    const uint8_t *fg0_ptr = nullptr, *fg1_ptr = nullptr;
    int total_inc = 0;
    std::vector<uint8_t> fg0_fb, fg1_fb, ploc;
    fill_gpu_jet_inputs(g, loc, fg0_ptr, fg1_ptr, total_inc, fg0_fb, fg1_fb, ploc);
    pass_gpu = gpu_jet->eval_gains(loc, total_inc, fg0_ptr, fg1_ptr,
                                   ploc.data(), gpu_gains, gpu_bnd,
                                   (opt.gpu_persist > 0), use_pf ? p_q10 : 1024);
  }
  for (int v = g.v0[rank]; v < g.v0[rank + 1]; ++v) {
    int li = v - g.v0[rank];
    if (pass_gpu) {
      if (!gpu_bnd[li]) continue;
      int gain = gpu_gains[li];
      if (gain < eff_floor) continue;
      mine.push_back({v, gain, jet_oracle_prio(g, opt, v, round_seed)});
      continue;
    }
    bool boundary = false;
    int deg = g.inc_span(li).size();
    for (int j = 0; j < deg; ++j) {
      if (!g.has_ghost_slot(li, j)) break;
      int s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
      if ((s0 > 0 && s1 > 0) || (g.part[v] == 0 && s0 == 1) || (g.part[v] == 1 && s1 == 1)) {
        boundary = true;
        break;
      }
    }
    if (!boundary) continue;
    int gain = use_pf ? ghost_gain_pfanout(g, v, pf_lut) : ghost_gain(g, v);
    if (gain < eff_floor) continue;
    mine.push_back({v, gain, jet_oracle_prio(g, opt, v, round_seed)});
  }
  if (!io_ghost_bins && use_pf) invalidate_ghost_cache(g);

  // Exchange active candidates across ranks.
  std::vector<int> flat;
  flat.reserve(mine.size() * 4);
  for (const auto& c : mine) {
    flat.push_back(c.v);
    flat.push_back(c.gain);
    flat.push_back((int)(c.prio & 0xffffffffu));
    flat.push_back((int)(c.prio >> 32));
  }
  std::vector<int> all;
  allgatherv_ints(g, flat, all, true);
  g.ints_sent += (int)flat.size();
  int total = (int)all.size();

  struct CandEntry {
    int v = -1;
    int gain = 0;
    uint64_t prio = 0;
  };

  struct CandLookup {
    int n = 0;
    bool dense = true;
    int mask = 0;
    std::vector<int> dense_idx;
    std::vector<int> ht_key;
    std::vector<int> ht_val;

    void build(int n_verts, const std::vector<CandEntry>& entries) {
      n = n_verts;
      dense = (n <= 4096 || (int)entries.size() * 8 >= n);
      if (dense) {
        dense_idx.assign(n, -1);
        for (int i = 0; i < (int)entries.size(); ++i) {
          int u = entries[i].v;
          if (u >= 0 && u < n) dense_idx[u] = i;
        }
        ht_key.clear();
        ht_val.clear();
      } else {
        int cap = 16;
        int need = std::max(4, (int)entries.size() * 4);
        while (cap < need) cap <<= 1;
        mask = cap - 1;
        ht_key.assign(cap, -1);
        ht_val.assign(cap, -1);
        for (int i = 0; i < (int)entries.size(); ++i) {
          int u = entries[i].v;
          uint32_t h = ((uint32_t)u * 2654435761u) & (uint32_t)mask;
          while (ht_key[h] != -1 && ht_key[h] != u) h = (h + 1u) & (uint32_t)mask;
          ht_key[h] = u;
          ht_val[h] = i;
        }
        dense_idx.clear();
      }
    }

    int find(int u) const {
      if (u < 0 || u >= n) return -1;
      if (dense) return dense_idx[u];
      uint32_t h = ((uint32_t)u * 2654435761u) & (uint32_t)mask;
      while (ht_key[h] != -1) {
        if (ht_key[h] == u) return ht_val[h];
        h = (h + 1u) & (uint32_t)mask;
      }
      return -1;
    }
  };

  std::vector<CandEntry> cands;
  cands.reserve((size_t)(total / 4));
  for (int i = 0; i + 3 < total; i += 4) {
    int v = all[i];
    if (v < 0 || v >= n) continue;
    int gn = all[i + 1];
    uint64_t pr = ((uint64_t)(uint32_t)all[i + 3] << 32) | (uint32_t)all[i + 2];
    cands.push_back({v, gn, pr});
  }
  if (cands.empty()) return 0;

  if (!opt.det_jet) {
    CandLookup clook;
    clook.build(n, cands);
    // Baseline priority neighbor-conflict suppression over owned small nets (<= tau_net).
    std::vector<int> sup_send;
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2 || g.net_sz(e) > g.tau_net) continue;
      int best_idx = -1;
      auto op = g.owned_span(i);
      for (int u : op) {
        int ui = clook.find(u);
        if (ui < 0) continue;
        if (best_idx < 0 || cands[ui].gain > cands[best_idx].gain ||
            (cands[ui].gain == cands[best_idx].gain && cands[ui].prio < cands[best_idx].prio) ||
            (cands[ui].gain == cands[best_idx].gain && cands[ui].prio == cands[best_idx].prio &&
             cands[ui].v < cands[best_idx].v)) {
          best_idx = ui;
        }
      }
      if (best_idx < 0) continue;
      int best_v = cands[best_idx].v;
      for (int u : op) {
        if (u != best_v && clook.find(u) >= 0) sup_send.push_back(u);
      }
    }
    std::sort(sup_send.begin(), sup_send.end());
    sup_send.erase(std::unique(sup_send.begin(), sup_send.end()), sup_send.end());
    std::vector<int> sall;
    allgatherv_ints(g, sup_send, sall, true);
    int stot = (int)sall.size();

    std::vector<char> suppressed_entry(cands.size(), 0);
    for (int i = 0; i < stot; ++i) {
      int ui = clook.find(sall[i]);
      if (ui >= 0) suppressed_entry[ui] = 1;
    }

    int moved = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      if (suppressed_entry[i]) continue;
      g.part[cands[i].v] ^= 1;
      moved++;
    }
    return moved;
  }

  // Deterministic Jet: sort all active candidates globally by (gain desc, prio asc, v asc)
  // and simulate exact prefix gains across ALL owned and sharded nets in 2 filter passes.
  std::sort(cands.begin(), cands.end(), [](const CandEntry& a, const CandEntry& b) {
    return a.v < b.v;
  });
  cands.erase(std::unique(cands.begin(), cands.end(),
                          [](const CandEntry& a, const CandEntry& b) { return a.v == b.v; }),
              cands.end());
  std::sort(cands.begin(), cands.end(), [](const CandEntry& a, const CandEntry& b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.prio != b.prio) return a.prio < b.prio;
    return a.v < b.v;
  });
  const int M = (int)cands.size();
  CandLookup clook;
  clook.build(n, cands);

  struct SimNet {
    int s0 = 0;
    int s1 = 0;
    int w = 1;
    std::vector<int> movers;  // indices in [0, M), sorted ascending = global priority order
  };
  std::vector<SimNet> local_nets;
  local_nets.reserve(g.owned_ids.size());
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    SimNet sn;
    sn.w = std::max(1, g.net_wt(e));
    for (int u : g.owned_span(i)) {
      if (u < 0 || u >= n) continue;
      if (g.part[u] == 0) sn.s0++;
      else sn.s1++;
      int ui = clook.find(u);
      if (ui >= 0) sn.movers.push_back(ui);
    }
    if (!sn.movers.empty() && sn.s0 + sn.s1 >= 2) {
      std::sort(sn.movers.begin(), sn.movers.end());
      sn.movers.erase(std::unique(sn.movers.begin(), sn.movers.end()), sn.movers.end());
      local_nets.push_back(std::move(sn));
    }
  }

  // Sharded hub nets: compute exact (s0, s1) and gather active movers onto owner (e % nr).
  std::vector<int> shard_nets;
  std::vector<int> net_to_sh;
  collect_global_sharded_hubs(g, shard_nets, net_to_sh);
  const int S = (int)shard_nets.size();
  if (S > 0) {
    std::vector<int> sh_s(2 * S, 0);
    std::vector<std::vector<int>> ship(nr);
    for (size_t i = 0; i < g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      if (e < 0 || e >= g.nnets) continue;
      int si = net_to_sh[e];
      if (si < 0) continue;
      int owner = e % nr;
      for (int u : g.hub_pins[i]) {
        if (u < 0 || u >= n) continue;
        if (g.part[u] == 0) sh_s[2 * si]++;
        else sh_s[2 * si + 1]++;
        int ui = clook.find(u);
        if (ui >= 0) {
          ship[owner].push_back(si);
          ship[owner].push_back(ui);
        }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, sh_s.data(), 2 * S, MPI_INT, MPI_SUM, g.comm);
    std::vector<std::vector<int>> recv;
    alltoallv_ints(g, ship, recv);
    std::unordered_map<int, std::vector<int>> sh_movers;
    for (int r = 0; r < nr; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 1 < buf.size(); i += 2) {
        sh_movers[buf[i]].push_back(buf[i + 1]);
      }
    }
    for (auto& kv : sh_movers) {
      int si = kv.first;
      int e = shard_nets[si];
      int s0 = sh_s[2 * si], s1 = sh_s[2 * si + 1];
      if (s0 + s1 < 2) continue;
      auto& mv = kv.second;
      std::sort(mv.begin(), mv.end());
      mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
      SimNet sn;
      sn.s0 = s0;
      sn.s1 = s1;
      sn.w = std::max(1, g.net_wt(e));
      sn.movers = std::move(mv);
      local_nets.push_back(std::move(sn));
    }
  }

  std::vector<uint8_t> alive(M, 1);
  std::vector<int> real_gain(M, 0);
  GpuDetJetSim gpu_det_sim;
  bool gpu_det_ok = false;
  if (opt.use_cuda != 0 && dist_cuda_available() && local_nets.size() >= 1024 && M >= 256) {
    const int n_sn = (int)local_nets.size();
    std::vector<int> sn_ptr(n_sn + 1, 0), sn_s0(n_sn), sn_s1(n_sn), sn_w(n_sn), sn_movers;
    size_t tot_mv = 0;
    for (int i = 0; i < n_sn; ++i) {
      sn_s0[i] = local_nets[i].s0;
      sn_s1[i] = local_nets[i].s1;
      sn_w[i] = local_nets[i].w;
      tot_mv += local_nets[i].movers.size();
      sn_ptr[i + 1] = (int)tot_mv;
    }
    if (tot_mv <= (size_t)INT_MAX) {
      sn_movers.reserve(tot_mv);
      for (int i = 0; i < n_sn; ++i)
        sn_movers.insert(sn_movers.end(), local_nets[i].movers.begin(), local_nets[i].movers.end());
      std::vector<uint8_t> cand_from(M, 0);
      for (int idx = 0; idx < M; ++idx) cand_from[idx] = g.part[cands[idx].v] ? 1 : 0;
      gpu_det_ok = gpu_det_sim.upload(n_sn, M, sn_ptr.data(), sn_movers.data(),
                                      sn_s0.data(), sn_s1.data(), sn_w.data(), cand_from.data());
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    if (!gpu_det_ok || !gpu_det_sim.eval_pass(alive.data(), real_gain)) {
      std::fill(real_gain.begin(), real_gain.end(), 0);
      for (const auto& sn : local_nets) {
        int s0 = sn.s0, s1 = sn.s1;
        for (int idx : sn.movers) {
          if (!alive[idx]) continue;
          int v = cands[idx].v;
          int from = g.part[v];
          int delta = 0;
          if (from == 0 && s0 > 0) {
            if (s0 == 1 && s1 > 0) delta += sn.w;
            if (s1 == 0 && s0 > 1) delta -= sn.w;
            s0--;
            s1++;
          } else if (from == 1 && s1 > 0) {
            if (s1 == 1 && s0 > 0) delta += sn.w;
            if (s0 == 0 && s1 > 1) delta -= sn.w;
            s1--;
            s0++;
          }
          real_gain[idx] += delta;
        }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, real_gain.data(), M, MPI_INT, MPI_SUM, g.comm);
    g.comm_ints += M;
    for (int idx = 0; idx < M; ++idx) {
      if (alive[idx] && real_gain[idx] < gain_floor) alive[idx] = 0;
    }
  }

  int moved = 0;
  for (int idx = 0; idx < M; ++idx) {
    if (!alive[idx]) continue;
    g.part[cands[idx].v] ^= 1;
    moved++;
  }
  return moved;
}

// Balanced zero-sum boundary swap / ejection-chain step (exact joint gain on top 32 vs 32).
int ejection_chain_step(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 2) return 0;
  const int n = g.n;
  const int64_t tot = total_weight(g);
  const double cap = (1.0 + opt.eps) * (double)tot / 2.0;
  int total_swaps = 0;

  for (int pass = 0; pass < 3; ++pass) {
    refresh_ghosts(g, opt.bins, opt.slack_filter);
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, 2);

    struct ECand {
      int v = -1;
      int side = 0;
      int gain = 0;
      int w = 1;
    };
    std::vector<ECand> loc0, loc1;
    for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
      int li = v - g.v0[g.rank];
      bool boundary = false;
      int deg = g.inc_span(li).size();
      for (int j = 0; j < deg; ++j) {
        if (!g.has_ghost_slot(li, j)) break;
        int s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
        if ((s0 > 0 && s1 > 0) || (g.part[v] == 0 && s0 == 1) || (g.part[v] == 1 && s1 == 1)) {
          boundary = true;
          break;
        }
      }
      if (!boundary) continue;
      int gn = ghost_gain(g, v);
      if (gn < -1) continue;
      int w = std::max(1, g.vw[v]);
      if (g.part[v] == 0) loc0.push_back({v, 0, gn, w});
      else loc1.push_back({v, 1, gn, w});
    }
    auto top_trim = [](std::vector<ECand>& vec) {
      std::sort(vec.begin(), vec.end(), [](const ECand& a, const ECand& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        return a.v < b.v;
      });
      if (vec.size() > 32) vec.resize(32);
    };
    top_trim(loc0);
    top_trim(loc1);

    std::vector<int> flat;
    flat.reserve((loc0.size() + loc1.size()) * 4);
    for (const auto& c : loc0) {
      flat.push_back(c.v);
      flat.push_back(0);
      flat.push_back(c.gain);
      flat.push_back(c.w);
    }
    for (const auto& c : loc1) {
      flat.push_back(c.v);
      flat.push_back(1);
      flat.push_back(c.gain);
      flat.push_back(c.w);
    }
    std::vector<int> all;
    allgatherv_ints(g, flat, all, false);
    int total = (int)all.size();

    std::vector<ECand> s0_list, s1_list;
    for (int i = 0; i + 3 < total; i += 4) {
      ECand c{all[i], all[i + 1], all[i + 2], all[i + 3]};
      if (c.side == 0) s0_list.push_back(c);
      else s1_list.push_back(c);
    }
    top_trim(s0_list);
    top_trim(s1_list);
    if (s0_list.empty() || s1_list.empty()) break;

    const int n0 = (int)s0_list.size(), n1 = (int)s1_list.size();
    std::vector<int> v_to_pos(n, -1);  // [0..n0-1] for S0, [32..32+n1-1] for S1
    for (int a = 0; a < n0; ++a) v_to_pos[s0_list[a].v] = a;
    for (int b = 0; b < n1; ++b) v_to_pos[s1_list[b].v] = 32 + b;

    int corr[32][32] = {};
    uint64_t adj[64] = {};

    // Owned nets: exact shared-pair correction + 64-vertex conflict mask.
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
      int cs0 = 0, cs1 = 0;
      uint32_t m0 = 0, m1 = 0;
      for (int u : g.owned_span(i)) {
        if (u < 0 || u >= n) continue;
        if (g.part[u] == 0) cs0++;
        else cs1++;
        int p = v_to_pos[u];
        if (p >= 0 && p < 32) m0 |= (1u << p);
        else if (p >= 32) m1 |= (1u << (p - 32));
      }
      uint64_t both = (uint64_t)m0 | ((uint64_t)m1 << 32);
      if (__builtin_popcountll(both) >= 2) {
        uint64_t tmp = both;
        while (tmp) {
          int bit = __builtin_ctzll(tmp);
          adj[bit] |= both;
          tmp &= tmp - 1;
        }
      }
      if (m0 && m1 && (cs0 == 1 || cs1 == 1)) {
        int cw = ((cs0 == 1 ? 1 : 0) + (cs1 == 1 ? 1 : 0)) * std::max(1, g.net_wt(e));
        for (uint32_t t0 = m0; t0; t0 &= t0 - 1) {
          int a = __builtin_ctz(t0);
          for (uint32_t t1 = m1; t1; t1 &= t1 - 1) {
            int b = __builtin_ctz(t1);
            corr[a][b] += cw;
          }
        }
      }
    }

    // Sharded nets: accumulate (cs0, cs1) + candidate masks (m0, m1) globally.
    std::vector<int> shard_nets;
    std::vector<int> net_to_sh;
    collect_global_sharded_hubs(g, shard_nets, net_to_sh);
    const int S = (int)shard_nets.size();
    if (S > 0) {
      std::vector<int> sh_s(2 * S, 0);
      std::vector<uint32_t> sh_m(2 * S, 0);
      for (size_t i = 0; i < g.hub_ids.size(); ++i) {
        int e = g.hub_ids[i];
        int si = (e >= 0 && e < g.nnets) ? net_to_sh[e] : -1;
        if (si < 0) continue;
        for (int u : g.hub_pins[i]) {
          if (u < 0 || u >= n) continue;
          if (g.part[u] == 0) sh_s[2 * si]++;
          else sh_s[2 * si + 1]++;
          int p = v_to_pos[u];
          if (p >= 0 && p < 32) sh_m[2 * si] |= (1u << p);
          else if (p >= 32) sh_m[2 * si + 1] |= (1u << (p - 32));
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, sh_s.data(), 2 * S, MPI_INT, MPI_SUM, g.comm);
      MPI_Allreduce(MPI_IN_PLACE, sh_m.data(), 2 * S, MPI_UNSIGNED, MPI_BOR, g.comm);
      if (g.rank == 0) {
        for (int si = 0; si < S; ++si) {
          int e = shard_nets[si];
          int cs0 = sh_s[2 * si], cs1 = sh_s[2 * si + 1];
          uint32_t m0 = sh_m[2 * si], m1 = sh_m[2 * si + 1];
          uint64_t both = (uint64_t)m0 | ((uint64_t)m1 << 32);
          if (__builtin_popcountll(both) >= 2) {
            uint64_t tmp = both;
            while (tmp) {
              int bit = __builtin_ctzll(tmp);
              adj[bit] |= both;
              tmp &= tmp - 1;
            }
          }
          if (m0 && m1 && (cs0 == 1 || cs1 == 1)) {
            int cw = ((cs0 == 1 ? 1 : 0) + (cs1 == 1 ? 1 : 0)) * std::max(1, g.net_wt(e));
            for (uint32_t t0 = m0; t0; t0 &= t0 - 1) {
              int a = __builtin_ctz(t0);
              for (uint32_t t1 = m1; t1; t1 &= t1 - 1) {
                int b = __builtin_ctz(t1);
                corr[a][b] += cw;
              }
            }
          }
        }
      }
    }

    MPI_Allreduce(MPI_IN_PLACE, &corr[0][0], 32 * 32, MPI_INT, MPI_SUM, g.comm);
    MPI_Allreduce(MPI_IN_PLACE, adj, 64, MPI_UNSIGNED_LONG_LONG, MPI_BOR, g.comm);

    struct SwapPair {
      int a, b, joint_gain;
    };
    std::vector<SwapPair> pairs;
    for (int a = 0; a < n0; ++a) {
      for (int b = 0; b < n1; ++b) {
        int jg = s0_list[a].gain + s1_list[b].gain - corr[a][b];
        if (jg > 0) pairs.push_back({a, b, jg});
      }
    }
    std::sort(pairs.begin(), pairs.end(), [&](const SwapPair& x, const SwapPair& y) {
      if (x.joint_gain != y.joint_gain) return x.joint_gain > y.joint_gain;
      if (x.a != y.a) return s0_list[x.a].v < s0_list[y.a].v;
      return s1_list[x.b].v < s1_list[y.b].v;
    });

    uint64_t locked = 0;
    int64_t w0 = pw[0], w1 = pw[1];
    int swaps = 0;
    for (const auto& sp : pairs) {
      uint64_t mask_pair = (1ULL << sp.a) | (1ULL << (32 + sp.b));
      uint64_t conflicts = adj[sp.a] | adj[32 + sp.b] | mask_pair;
      if (locked & conflicts) continue;
      int64_t nw0 = w0 - s0_list[sp.a].w + s1_list[sp.b].w;
      int64_t nw1 = w1 - s1_list[sp.b].w + s0_list[sp.a].w;
      if ((double)nw0 > cap + 1e-6 || (double)nw1 > cap + 1e-6) continue;
      g.part[s0_list[sp.a].v] = 1;
      g.part[s1_list[sp.b].v] = 0;
      w0 = nw0;
      w1 = nw1;
      locked |= conflicts;
      swaps++;
    }
    if (swaps == 0) break;
    total_swaps += swaps;
  }
  return total_swaps;
}

int parallel_64bucket_rebalance_impl(DistGraph& g, const RunOpts& opt,
                                     GpuJetGraph* gpu_jet) {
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
    int frag = 0;
    int bucket = 0;
  };
  std::vector<RebCand> local_cands;
  long long loc_bw[64] = {0};
  const int loc = std::max(0, g.v0[g.rank + 1] - g.v0[g.rank]);
  std::vector<int> gpu_gains;
  std::vector<uint8_t> gpu_bnd;
  bool pass_gpu = false;
  if (gpu_jet && opt.use_cuda != 0) {
    const uint8_t *fg0_ptr = nullptr, *fg1_ptr = nullptr;
    int total_inc = 0;
    std::vector<uint8_t> fg0_fb, fg1_fb, ploc;
    fill_gpu_jet_inputs(g, loc, fg0_ptr, fg1_ptr, total_inc, fg0_fb, fg1_fb, ploc);
    pass_gpu = gpu_jet->eval_gains(loc, total_inc, fg0_ptr, fg1_ptr,
                                   ploc.data(), gpu_gains, gpu_bnd,
                                   (opt.gpu_persist > 0));
  }

  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    if (g.part[v] != over_p) continue;
    int loss = pass_gpu ? -gpu_gains[v - g.v0[g.rank]] : -ghost_gain(g, v);
    int b = bucket_for_loss(loss);
    int w = std::max(1, g.vw[v]);
    local_cands.push_back({v, w, loss, 0, b});
    loc_bw[b] += w;
  }

  long long glob_bw[64] = {0};
  MPI_Allreduce(loc_bw, glob_bw, 64, MPI_LONG_LONG, MPI_SUM, g.comm);

  int64_t pref = 0;
  int64_t before_w = 0;
  int cutoff_b = 63;
  for (int b = 0; b < 64; ++b) {
    if (pref + glob_bw[b] >= excess) {
      before_w = pref;
      cutoff_b = b;
      break;
    }
    pref += glob_bw[b];
  }

  if (opt.rebal_exscan) {
    // Distributed Jet Algorithm 4: zero-allgatherv critical-bucket MPI_Exscan rebalancing.
    // Every vertex in buckets < cutoff_b moves unconditionally; in cutoff_b, one 8-byte
    // MPI_Exscan gives each rank its exact weight budget. Only actually moved IDs are synced
    // (strict-bucket IDs positive, critical-bucket IDs bitwise-inverted).
    const int64_t crit_need = std::max<int64_t>(0, excess - before_w);
    long long my_crit_w = loc_bw[cutoff_b];
    long long crit_off = 0;
    if (g.nranks > 1) MPI_Exscan(&my_crit_w, &crit_off, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
    if (g.rank == 0) crit_off = 0;

    std::vector<int> local_moved;
    std::vector<RebCand> crit_cands;
    for (const auto& c : local_cands) {
      if (c.bucket < cutoff_b) {
        local_moved.push_back(c.v);
      } else if (c.bucket == cutoff_b && crit_off < crit_need) {
        crit_cands.push_back(c);
      }
    }
    if (!crit_cands.empty()) {
      if (opt.jet_oracle) {
        for (auto& c : crit_cands) c.frag = jet_oracle_rebalance_frag(g, opt, c.v);
      }
      std::sort(crit_cands.begin(), crit_cands.end(), [](const RebCand& a, const RebCand& b) {
        if (a.loss != b.loss) return a.loss < b.loss;
        if (a.frag != b.frag) return a.frag < b.frag;
        if (a.w != b.w) return a.w < b.w;
        return a.v < b.v;
      });
      const int64_t my_budget = crit_need - crit_off;
      int64_t picked = 0;
      for (const auto& c : crit_cands) {
        if (picked >= my_budget) break;
        local_moved.push_back(~c.v);
        picked += c.w;
      }
    }
    std::vector<int> all_moved;
    allgatherv_ints(g, local_moved, all_moved, true);

    int moved = 0;
    int64_t cur_over = pw[over_p];
    int64_t cur_under = pw[1 - over_p];
    auto try_apply = [&](int v) {
      if (cur_over <= cap + 1e-6) return;
      if (v < 0 || v >= g.n) return;
      int w = std::max(1, g.vw[v]);
      if ((double)(cur_under + w) > cap + 1e-6 && cur_over - w >= (int64_t)std::floor(cap))
        return;
      g.part[v] = 1 - over_p;
      cur_over -= w;
      cur_under += w;
      moved++;
    };
    for (int enc : all_moved) {
      if (enc >= 0) try_apply(enc);
    }
    for (int enc : all_moved) {
      if (enc < 0) try_apply(~enc);
    }
    return moved;
  }

  if (opt.jet_oracle) {
    for (auto& c : local_cands) {
      if (c.bucket <= cutoff_b) c.frag = jet_oracle_rebalance_frag(g, opt, c.v);
    }
  }

  // Sort local candidates by exact (loss asc, frag asc, w asc, v asc) and cap shipped weight at excess + 1 element.
  std::sort(local_cands.begin(), local_cands.end(), [](const RebCand& a, const RebCand& b) {
    if (a.loss != b.loss) return a.loss < b.loss;
    if (a.frag != b.frag) return a.frag < b.frag;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  });
  std::vector<int> ship;
  int64_t ship_w = 0;
  for (const auto& c : local_cands) {
    if (c.bucket > cutoff_b) continue;
    ship.push_back(c.v);
    ship.push_back(c.loss);
    ship.push_back(c.w);
    ship.push_back(c.frag);
    ship_w += c.w;
    if (ship_w >= excess) break;
  }
  std::vector<int> all;
  allgatherv_ints(g, ship, all, true);
  int total = (int)all.size();

  struct Pick {
    int v, loss, w, frag;
  };
  std::vector<Pick> picks;
  picks.reserve((size_t)(total / 4));
  for (int i = 0; i + 3 < total; i += 4) picks.push_back({all[i], all[i + 1], all[i + 2], all[i + 3]});
  std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) {
    if (a.loss != b.loss) return a.loss < b.loss;
    if (a.frag != b.frag) return a.frag < b.frag;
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

}  // namespace

namespace {

GpuJetGraph* ensure_resident_gpu_jet(DistGraph& g, const RunOpts& opt, GpuJetGraph& local_fallback) {
  const int loc = (g.rank >= 0 && g.rank + 1 < (int)g.v0.size())
                      ? std::max(0, g.v0[g.rank + 1] - g.v0[g.rank])
                      : 0;
  const int jet_nnets = g.loc_meta.active ? g.loc_meta.n_loc : g.nnets;
  if (opt.use_cuda == 0 || !dist_cuda_available() || loc < 2048 || jet_nnets <= 0 ||
      (int)g.inc_ptr.size() < loc + 1) {
    return nullptr;
  }
  int total_inc = (int)g.inc_ptr[loc];
  if (g.gpu_jet && g.gpu_jet->valid_for(loc, jet_nnets, total_inc)) {
    return g.gpu_jet.get();
  }
  std::vector<int> v_ptr(loc + 1, 0);
  for (int li = 0; li <= loc; ++li) v_ptr[li] = (int)g.inc_ptr[li];
  const int* nw_ptr = nullptr;
  std::vector<int> nw_tmp;
  const bool is_unit_w = g.loc_meta.active ? g.loc_meta.unit_w
                                           : (g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w);
  if (!is_unit_w) {
    if (g.loc_meta.active) {
      nw_ptr = g.loc_meta.loc_wt.data();
    } else if (!g.net_dir.active) {
      nw_ptr = g.net_w.data();
    } else {
      nw_tmp.assign((size_t)g.nnets, 1);
      for (int e : g.inc_data) {
        if (e >= 0 && e < g.nnets) nw_tmp[(size_t)e] = g.net_wt(e);
      }
      nw_ptr = nw_tmp.data();
    }
  }
  const int* inc_data_ptr = g.loc_meta.active ? g.loc_meta.inc_loc.data() : g.inc_data.data();
  int64_t need =
      ((int64_t)(loc + 1) + (int64_t)total_inc + (is_unit_w ? 0 : (int64_t)jet_nnets)) * 4LL +
      (int64_t)total_inc * 2LL + (int64_t)loc * 8LL;
  bool can_persist = (opt.gpu_persist != 0) &&
                     (opt.sim_hbm_mb <= 0 || need <= ((int64_t)opt.sim_hbm_mb << 20)) &&
                     (dist_cuda_free_bytes() > need * 3LL + (256LL << 20));
  if (can_persist) {
    auto cached = std::make_shared<GpuJetGraph>();
    if (cached->upload(loc, jet_nnets, v_ptr.data(), inc_data_ptr, nw_ptr)) {
      g.gpu_jet = cached;
      g.gpu_jet_nnets = jet_nnets;
      g.gpu_jet_inc_len = total_inc;
      return g.gpu_jet.get();
    }
  }
  if (local_fallback.upload(loc, jet_nnets, v_ptr.data(), inc_data_ptr, nw_ptr)) {
    return &local_fallback;
  }
  return nullptr;
}

}  // namespace

int parallel_64bucket_rebalance(DistGraph& g, const RunOpts& opt) {
  return parallel_64bucket_rebalance_impl(g, opt, nullptr);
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

  bool low_var = false;
  if (opt.det_jet) {
    int64_t bt = 0, bw = 0, bc = 0, max_cta = 0;
    bipartite_bin_stats(g, bt, bw, bc, max_cta);
    low_var = (g.n <= 4096) || (max_cta <= 256);
  }

  int rounds = std::max(2, opt.rounds);
  if (opt.jet_fine_rounds > 0 &&
      (g.n > std::max(1, opt.core) * 32 || g.nnets > 100000)) {
    rounds = std::min(rounds, std::max(2, opt.jet_fine_rounds));
  }
  int neg_floor = low_var ? 0 : -std::max(1, (int)std::ceil(std::sqrt((double)std::max(1, init_cut)) * 0.25));
  int total_moved = 0;
  int stale = 0;
  GpuJetGraph gpu_jet_fallback;
  GpuJetGraph* gpu_jet_ptr = ensure_resident_gpu_jet(g, opt, gpu_jet_fallback);

  int ghost_bins_state = opt.bins;
  for (int r = 0; r < rounds; ++r) {
    // Alternate unconstrained Jet wave + rebalancing + afterburner + optional ejection chains
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    int p_q10 = 1024;
    if (opt.pfanout && !opt.det_jet && r < rounds - 1) {
      if (r == 0) p_q10 = 512;
      else if (r == 1 && rounds >= 4) p_q10 = 768;
    }
    int round_moved = 0;
    int moved = run_jet_wave(g, opt, explore ? neg_floor : 1,
                             opt.seed ^ ((uint64_t)(r + 1) * 0x9e37ull),
                             gpu_jet_ptr, p_q10, &ghost_bins_state);
    round_moved += moved;
    if (moved > 0 || !best_bal) {
      if (ghost_bins_state != opt.bins) {
        invalidate_ghost_cache(g);
        ghost_bins_state = opt.bins;
      }
      round_moved += parallel_64bucket_rebalance_impl(g, opt, gpu_jet_ptr);
    }
    // Positive-gain afterburner rounds after rebalancing
    for (int ab = 0; ab < 2; ++ab) {
      int am = run_jet_wave(g, opt, 1,
                            opt.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull),
                            gpu_jet_ptr, 1024, &ghost_bins_state);
      round_moved += am;
      if (am == 0) break;
      round_moved += parallel_64bucket_rebalance_impl(g, opt, gpu_jet_ptr);
    }
    if (opt.eject_chain) {
      round_moved += ejection_chain_step(g, opt);
    }
    total_moved += round_moved;

    if (ghost_bins_state != opt.bins) {
      invalidate_ghost_cache(g);
      ghost_bins_state = opt.bins;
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
      stale = 0;
    } else {
      if (!explore && cut > best_cut && best_bal) {
        // Roll back only from greedy phases when no gain remains.
        g.part = best_part;
      }
      if (!explore || round_moved == 0) {
        stale++;
      }
    }
    if (opt.jet_patience > 0 && stale >= opt.jet_patience) break;
  }

  g.part = best_part;
  if (opt.eject_chain) {
    int es = ejection_chain_step(g, opt);
    if (es > 0) {
      refresh_ghosts(g, opt.bins, opt.slack_filter);
      std::vector<int64_t> pw;
      part_weight_vec(g, pw, 2);
      bool bal = weights_balanced(pw, tot, 2, opt.eps);
      int cut = distributed_connectivity(g, 2);
      if ((bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
        best_bal = bal;
        best_cut = cut;
        best_part = g.part;
        total_moved += es;
      } else {
        g.part = best_part;
      }
    }
  }
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  return total_moved;
}

namespace {

void sat2_reduce_fn(void* invec, void* inoutvec, int* len, MPI_Datatype* dtype) {
  (void)dtype;
  const uint64_t* a = (const uint64_t*)invec;
  uint64_t* b = (uint64_t*)inoutvec;
  const int npairs = *len;
  for (int i = 0; i < npairs; ++i) {
    uint64_t a1 = a[2 * i], a2 = a[2 * i + 1];
    uint64_t b1 = b[2 * i], b2 = b[2 * i + 1];
    b[2 * i] = a1 | b1;
    b[2 * i + 1] = a2 | b2 | (a1 & b1);
  }
}

}  // namespace

void topo_map_parts(DistGraph& g, int k, int node_size) {
  int ns = std::max(1, node_size);
  if (g.n <= 2 || k <= 2 || k <= ns || (int)g.part.size() != g.n) return;

  int64_t before_node_soed = distributed_inter_node_volume(g, k, ns);
  if (before_node_soed <= 0) return;

  // Build k x k quotient interaction matrix + heavy distinct <=64-bit masks across owned and sharded nets.
  const int words = (k + 63) / 64;
  std::vector<int64_t> q_mat((size_t)k * k, 0);
  std::unordered_map<uint64_t, int64_t> mask_map;
  std::vector<uint64_t> tmp_bits((size_t)words, 0ULL);

  auto record_net = [&](const uint64_t* mask_words, int w_e) {
    int parts = 0;
    for (int w = 0; w < words; ++w) parts += __builtin_popcountll(mask_words[w]);
    if (parts <= 1) return;
    if (words == 1) {
      if (mask_map.size() < 4096 || mask_map.count(mask_words[0])) {
        mask_map[mask_words[0]] += w_e;
        return;
      }
    }
    std::vector<int> ps;
    ps.reserve((size_t)parts);
    for (int w = 0; w < words; ++w) {
      uint64_t m = mask_words[w];
      while (m) {
        int b = __builtin_ctzll(m);
        int p = (w << 6) + b;
        if (p < k) ps.push_back(p);
        m &= m - 1;
      }
    }
    int64_t pair_w = std::max<int64_t>(1, ((int64_t)w_e * 64) / std::max(1, (int)ps.size() - 1));
    for (size_t a = 0; a < ps.size(); ++a) {
      for (size_t b = a + 1; b < ps.size(); ++b) {
        q_mat[(size_t)ps[a] * k + ps[b]] += pair_w;
        q_mat[(size_t)ps[b] * k + ps[a]] += pair_w;
      }
    }
  };

  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    std::fill(tmp_bits.begin(), tmp_bits.end(), 0ULL);
    for (int v : g.owned_span(i)) {
      if (v >= 0 && v < g.n) {
        int p = g.part[v];
        if (p >= 0 && p < k) tmp_bits[p >> 6] |= (1ULL << (p & 63));
      }
    }
    record_net(tmp_bits.data(), std::max(1, g.net_wt(e)));
  }

  std::vector<int> shard_nets;
  std::vector<int> net_to_sh;
  collect_global_sharded_hubs(g, shard_nets, net_to_sh);
  const int S = (int)shard_nets.size();
  if (S > 0) {
    std::vector<uint64_t> sh_mask((size_t)S * words, 0ULL);
    for (size_t i = 0; i < g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      int si = (e >= 0 && e < g.nnets) ? net_to_sh[e] : -1;
      if (si < 0) continue;
      for (int v : g.hub_pins[i]) {
        if (v >= 0 && v < g.n) {
          int p = g.part[v];
          if (p >= 0 && p < k) sh_mask[(size_t)si * words + (p >> 6)] |= (1ULL << (p & 63));
        }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, sh_mask.data(), S * words, MPI_UNSIGNED_LONG_LONG, MPI_BOR, g.comm);
    for (int si = 0; si < S; ++si) {
      int e = shard_nets[si];
      bool is_rep = g.net_dir.active ? ((e % std::max(1, g.nranks)) == g.rank) : (g.net_own(e) == g.rank);
      if (is_rep) {
        record_net(&sh_mask[(size_t)si * words], std::max(1, g.net_wt(e)));
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, q_mat.data(), k * k, MPI_LONG_LONG, MPI_SUM, g.comm);

  // Gather (mask, weight) pairs to rank 0.
  std::vector<uint64_t> loc_mw;
  loc_mw.reserve(mask_map.size() * 2);
  for (const auto& kv : mask_map) {
    loc_mw.push_back(kv.first);
    loc_mw.push_back((uint64_t)kv.second);
  }
  int mcnt = (int)loc_mw.size();
  std::vector<int> mcounts(g.nranks), mdispl(g.nranks);
  MPI_Gather(&mcnt, 1, MPI_INT, mcounts.data(), 1, MPI_INT, 0, g.comm);
  int mtot = 0;
  if (g.rank == 0) {
    for (int r = 0; r < g.nranks; ++r) {
      mdispl[r] = mtot;
      mtot += mcounts[r];
    }
  }
  std::vector<uint64_t> all_mw(g.rank == 0 ? std::max(1, mtot) : 1);
  MPI_Gatherv(loc_mw.empty() ? all_mw.data() : loc_mw.data(), mcnt, MPI_UNSIGNED_LONG_LONG,
              all_mw.data(), mcounts.data(), mdispl.data(), MPI_UNSIGNED_LONG_LONG, 0, g.comm);

  std::vector<int> perm(k);
  for (int p = 0; p < k; ++p) perm[p] = p;
  int changed = 0;

  if (g.rank == 0) {
    struct MaskW {
      uint64_t mask;
      int64_t w;
    };
    std::unordered_map<uint64_t, int64_t> merged;
    for (int i = 0; i + 1 < mtot; i += 2) merged[all_mw[i]] += (int64_t)all_mw[i + 1];
    std::vector<MaskW> mw;
    mw.reserve(merged.size());
    for (const auto& kv : merged) mw.push_back({kv.first, kv.second});

    const int nnodes = (k + ns - 1) / ns;
    auto eval_surr = [&](const std::vector<int>& pr) -> double {
      double cost = 0.0;
      uint64_t nmask[64] = {};
      if (words == 1 && nnodes <= 64) {
        for (int p = 0; p < k; ++p) nmask[pr[p] / ns] |= (1ULL << p);
        for (const auto& it : mw) {
          int ncnt = 0;
          for (int q = 0; q < nnodes; ++q)
            if (it.mask & nmask[q]) ncnt++;
          if (ncnt > 1) cost += (double)it.w * (double)ncnt;
        }
      }
      int64_t qsum = 0;
      for (int a = 0; a < k; ++a) {
        int na = pr[a] / ns;
        for (int b = a + 1; b < k; ++b) {
          if (na != pr[b] / ns) qsum += q_mat[(size_t)a * k + b];
        }
      }
      cost += (double)qsum / 64.0;
      return cost;
    };

    double best_c = eval_surr(perm);
    std::vector<int> cur = perm;
    // Greedy 2-opt swaps across distinct node slots (plus a second multi-start from greedy node grouping).
    for (int iter = 0; iter < 16; ++iter) {
      bool imp = false;
      for (int a = 0; a < k; ++a) {
        for (int b = a + 1; b < k; ++b) {
          if (cur[a] / ns == cur[b] / ns) continue;
          std::swap(cur[a], cur[b]);
          double c = eval_surr(cur);
          if (c < best_c - 1e-9) {
            best_c = c;
            perm = cur;
            imp = true;
          } else {
            std::swap(cur[a], cur[b]);
          }
        }
      }
      cur = perm;
      if (!imp) break;
    }
    for (int p = 0; p < k; ++p) {
      if (perm[p] != p) {
        changed = 1;
        break;
      }
    }
  }

  MPI_Bcast(&changed, 1, MPI_INT, 0, g.comm);
  if (!changed) return;
  MPI_Bcast(perm.data(), k, MPI_INT, 0, g.comm);

  std::vector<int> saved_part = g.part;
  for (int v = 0; v < g.n; ++v) {
    int p = g.part[v];
    if (p >= 0 && p < k) g.part[v] = perm[p];
  }
  int64_t after_node_soed = distributed_inter_node_volume(g, k, ns);
  if (after_node_soed >= before_node_soed) {
    g.part.swap(saved_part);
  }
}

namespace {

struct Sat2OpGuard {
  MPI_Datatype pair_type = MPI_DATATYPE_NULL;
  MPI_Op op = MPI_OP_NULL;
  explicit Sat2OpGuard(bool active) {
    if (!active) return;
    MPI_Type_contiguous(2, MPI_UNSIGNED_LONG_LONG, &pair_type);
    MPI_Type_commit(&pair_type);
    MPI_Op_create(sat2_reduce_fn, /*commute=*/1, &op);
  }
  ~Sat2OpGuard() {
    if (op != MPI_OP_NULL) MPI_Op_free(&op);
    if (pair_type != MPI_DATATYPE_NULL) MPI_Type_free(&pair_type);
  }
  Sat2OpGuard(const Sat2OpGuard&) = delete;
  Sat2OpGuard& operator=(const Sat2OpGuard&) = delete;
};

struct KMove {
  int v, from, to, w;
  int64_t score;  // fixed-point gain (scaled by 1024)
};

bool try_serial_kway_polish(DistGraph& g, const RunOpts& opt, int k, int64_t tot,
                            bool before_bal) {
  Hypergraph h = gather_graph(g);
  std::vector<int> out_part = g.part;
  int accepted = 0;
  if (g.rank == 0 && h.nverts == g.n && h.nnets > 0) {
    KWayState ks = kway_from_topology(h, g.part, k);
    int ks_before = kway_cut(ks);
    kway_refine(ks, opt.eps, /*phi=*/2.5, /*maxrounds=*/8, /*nemu_gpus=*/4, nullptr,
                /*gain_floor=*/1.0, nullptr);
    int ks_after = kway_cut(ks);
    std::vector<int64_t> kw(k, 0);
    for (int v = 0; v < g.n; ++v) kw[ks.part[v]] += g.vw[v];
    bool ks_bal = weights_balanced(kw, tot, k, opt.eps);
    if ((ks_bal && !before_bal) || (ks_bal == before_bal && ks_after < ks_before)) {
      out_part = ks.part;
      accepted = 1;
    }
  }
  MPI_Bcast(&accepted, 1, MPI_INT, 0, g.comm);
  if (accepted) {
    MPI_Bcast(out_part.data(), g.n, MPI_INT, 0, g.comm);
    g.part.swap(out_part);
    return true;
  }
  return false;
}

void compute_kway_net_bitplanes(DistGraph& g, int k, int W2, int S, int words,
                                const std::vector<int>& net_to_sh, const Sat2OpGuard& guard,
                                std::vector<uint64_t>& shard_bits,
                                std::vector<uint64_t>& small_bits, std::vector<char>& have_small) {
  shard_bits.assign((size_t)S * W2, 0ULL);
  if (S > 0) {
    for (size_t i = 0; i < g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      int si = (e >= 0 && e < g.nnets) ? net_to_sh[e] : -1;
      if (si < 0) continue;
      uint64_t* dst = &shard_bits[(size_t)si * W2];
      for (int v : g.hub_pins[i]) {
        if (v < 0 || v >= g.n) continue;
        int p = g.part[v];
        if (p < 0 || p >= k) continue;
        int w = p >> 6;
        uint64_t m = 1ULL << (p & 63);
        dst[2 * w + 1] |= (dst[2 * w] & m);
        dst[2 * w] |= m;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, shard_bits.data(), S * words, guard.pair_type, guard.op, g.comm);
  }

  small_bits.assign((size_t)g.nnets * W2, 0ULL);
  have_small.assign(g.nnets, 0);
  std::vector<std::vector<int>> ship(g.topo_dedup ? 0 : g.nranks);
  std::vector<NetMsg> mcasts;
  if (g.topo_dedup) mcasts.reserve(g.owned_ids.size());
  std::vector<char> seen(g.nranks, 0);
  std::vector<int> dests;

  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    uint64_t* dst = &small_bits[(size_t)e * W2];
    auto op = g.owned_span(i);
    for (int v : op) {
      if (v < 0 || v >= g.n) continue;
      int p = g.part[v];
      if (p < 0 || p >= k) continue;
      int w = p >> 6;
      uint64_t m = 1ULL << (p & 63);
      dst[2 * w + 1] |= (dst[2 * w] & m);
      dst[2 * w] |= m;
    }
    have_small[e] = 1;
    std::fill(seen.begin(), seen.end(), 0);
    dests.clear();
    for (int v : op) {
      int d = block_owner(g, v);
      if (d != g.rank && d >= 0 && d < g.nranks && !seen[d]) {
        seen[d] = 1;
        dests.push_back(d);
      }
    }
    if (dests.empty()) continue;
    if (g.topo_dedup) {
      NetMsg msg;
      msg.key = e;
      msg.dest_ranks = dests;
      msg.payload.resize((size_t)(1 + 2 * W2));
      msg.payload[0] = e;
      for (int t = 0; t < W2; ++t) {
        msg.payload[1 + 2 * t] = (int)(uint32_t)(dst[t] & 0xffffffffu);
        msg.payload[1 + 2 * t + 1] = (int)(uint32_t)(dst[t] >> 32);
      }
      mcasts.push_back(std::move(msg));
    } else {
      for (int d : dests) {
        ship[d].push_back(e);
        for (int t = 0; t < W2; ++t) {
          ship[d].push_back((int)(uint32_t)(dst[t] & 0xffffffffu));
          ship[d].push_back((int)(uint32_t)(dst[t] >> 32));
        }
      }
    }
  }

  std::vector<std::vector<int>> recv;
  if (g.topo_dedup) alltoallv_net_multicast(g, mcasts, recv);
  else alltoallv_ints(g, ship, recv);

  const size_t stride_ints = (size_t)(1 + 2 * W2);
  for (int r = 0; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + stride_ints <= buf.size(); i += stride_ints) {
      int e = buf[i];
      if (e >= 0 && e < g.nnets && !have_small[e]) {
        uint64_t* dst = &small_bits[(size_t)e * W2];
        for (int t = 0; t < W2; ++t) {
          uint64_t lo = (uint32_t)buf[i + 1 + 2 * t];
          uint64_t hi = (uint32_t)buf[i + 1 + 2 * t + 1];
          dst[t] = lo | (hi << 32);
        }
        have_small[e] = 1;
      }
    }
  }
}

std::vector<KMove> collect_kway_candidate_moves(
    const DistGraph& g, const RunOpts& opt, int k, int ns, int nnodes, int words, int W2,
    bool use_alpha, double cap, const std::vector<int64_t>& pw, const std::vector<int>& net_to_sh,
    const std::vector<uint64_t>& node_masks, const std::vector<uint64_t>& shard_bits,
    const std::vector<uint64_t>& small_bits, const std::vector<char>& have_small) {
  std::vector<KMove> loc_moves;
  std::vector<double> gains(k, 0.0);
  std::vector<char> node_pres((size_t)nnodes, 0);

  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    int from = g.part[v];
    int vw = std::max(1, g.vw[v]);
    if (from < 0 || from >= k) continue;
    std::fill(gains.begin(), gains.end(), 0.0);
    int wf = from >> 6;
    uint64_t mf = 1ULL << (from & 63);
    int from_node = from / ns;

    int li = v - g.v0[g.rank];
    const int n_space = g.loc_n_nets();
    for (int id : g.loc_span(li)) {
      if (id < 0 || id >= n_space || g.loc_net_sz(id) < 2) continue;
      int ew = std::max(1, g.loc_net_wt(id));
      int gid = g.loc_net_gid(id);
      const uint64_t* bits = nullptr;
      if (g.loc_is_sharded(id)) {
        int si = (gid >= 0 && gid < (int)net_to_sh.size()) ? net_to_sh[gid] : -1;
        if (si >= 0) bits = &shard_bits[(size_t)si * W2];
      } else {
        if (gid >= 0 && gid < (int)have_small.size() && have_small[gid])
          bits = &small_bits[(size_t)gid * W2];
      }
      if (!bits) continue;

      bool lose_from = ((bits[2 * wf] & mf) != 0ULL) && ((bits[2 * wf + 1] & mf) == 0ULL);
      int bp = 0, bn = 0;
      bool lose_node_from = false;
      if (use_alpha) {
        for (int w = 0; w < words; ++w) bp += __builtin_popcountll(bits[2 * w]);
        for (int q = 0; q < nnodes; ++q) {
          bool hp = false;
          for (int w = 0; w < words; ++w) {
            if (bits[2 * w] & node_masks[(size_t)q * words + w]) {
              hp = true;
              break;
            }
          }
          node_pres[q] = hp ? 1 : 0;
          if (hp) bn++;
        }
        if (lose_from) {
          bool other_in_node = false;
          for (int w = 0; w < words; ++w) {
            uint64_t b1_excl = (w == wf) ? (bits[2 * w] & ~mf) : bits[2 * w];
            if (b1_excl & node_masks[(size_t)from_node * words + w]) {
              other_in_node = true;
              break;
            }
          }
          lose_node_from = !other_in_node;
        }
      }

      for (int to = 0; to < k; ++to) {
        if (to == from) continue;
        int wt = to >> 6;
        uint64_t mt = 1ULL << (to & 63);
        bool gain_to = ((bits[2 * wt] & mt) == 0ULL);
        if (!use_alpha) {
          int delta = (lose_from ? 1 : 0) - (gain_to ? 1 : 0);
          gains[to] += (double)ew * (double)delta;
        } else {
          int ap = bp - (lose_from ? 1 : 0) + (gain_to ? 1 : 0);
          int delta_ps = (bp > 1 ? bp : 0) - (ap > 1 ? ap : 0);
          int to_node = to / ns;
          int an = bn;
          if (to_node != from_node) {
            if (lose_node_from) an--;
            if (!node_pres[to_node]) an++;
          }
          int delta_ns = (bn > 1 ? bn : 0) - (an > 1 ? an : 0);
          gains[to] += (double)ew * ((double)delta_ps + (opt.topo_alpha - 1.0) * (double)delta_ns);
        }
      }
    }

    int best_to = -1;
    double best_g = 0.0;
    for (int to = 0; to < k; ++to) {
      if (to == from) continue;
      if ((double)(pw[to] + vw) > cap + 1e-6) continue;
      if (gains[to] > best_g + 1e-9) {
        best_g = gains[to];
        best_to = to;
      }
    }
    if (best_to >= 0 && best_g > 1e-6) {
      int64_t sc = (int64_t)std::llround(best_g * 1024.0);
      if (sc > 0) loc_moves.push_back({v, from, best_to, vw, sc});
    }
  }

  std::sort(loc_moves.begin(), loc_moves.end(), [](const KMove& a, const KMove& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.v < b.v;
  });
  if ((int)loc_moves.size() > std::max(64, opt.frontier))
    loc_moves.resize((size_t)std::max(64, opt.frontier));
  return loc_moves;
}

constexpr int kShpBuckets = 32;

inline int shp_gain_to_bucket(int g) {
  if (g > 0) {
    int p = 0;
    int thr = 1;
    while (p < 14 && g > thr) {
      p++;
      thr <<= 1;
    }
    return 14 - p;
  }
  if (g == 0) return 15;
  int ag = -g;
  int p = 0;
  int thr = 1;
  while (p < 15 && ag > thr) {
    p++;
    thr <<= 1;
  }
  return 16 + p;
}

inline int shp_bucket_floor(int b) {
  if (b == 15) return 0;
  if (b < 15) return 1 << (14 - b);
  return -(1 << (b - 16));
}

struct ShpCand {
  int v, from, to, w, gain, bucket;
};

int shp_kway_polish_impl(DistGraph& g, const RunOpts& opt, int k, int ns, int nnodes, int words,
                         int W2, bool use_alpha, double cap, int64_t tot,
                         const std::vector<int>& shard_nets, const std::vector<int>& net_to_sh,
                         const Sat2OpGuard& sat2_guard, const std::vector<uint64_t>& node_masks) {
  if (k <= 2 || k > 256) return 0;
  const int S = (int)shard_nets.size();
  const int loc = std::max(0, g.v0[g.rank + 1] - g.v0[g.rank]);
  const int v_lo = g.v0[g.rank];
  const int64_t cap_i64 = (int64_t)std::floor(cap + 1e-6);

  int before_cut = distributed_connectivity(g, k);
  int64_t before_vol = distributed_comm_volume(g, k);
  int64_t before_nvol = use_alpha ? distributed_inter_node_volume(g, k, ns) : 0;
  std::vector<int64_t> before_w;
  part_weight_vec(g, before_w, k);
  bool before_bal = weights_balanced(before_w, tot, k, opt.eps);
  auto eval_obj = [&](int cut, int64_t vol, int64_t nvol) -> double {
    return (double)vol + (opt.topo_alpha - 1.0) * (double)nvol + 1e-3 * (double)cut;
  };
  double before_obj = use_alpha ? eval_obj(before_cut, before_vol, before_nvol) : 0.0;

  int any_moved = 0;
  const int h_dim = k * k * kShpBuckets;
  const int min_neg_gain = -64;

  for (int pass = 0; pass < 4; ++pass) {
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, k);

    std::vector<uint64_t> shard_bits, small_bits;
    std::vector<char> have_small;
    compute_kway_net_bitplanes(g, k, W2, S, words, net_to_sh, sat2_guard,
                               shard_bits, small_bits, have_small);

    std::vector<ShpCand> cands;
    cands.reserve((size_t)loc);

    bool used_gpu = false;
    const int n_space = g.loc_n_nets();
    if (!use_alpha && opt.use_cuda != 0 && dist_cuda_available() && loc >= 2048 && n_space > 0 &&
        (int)g.inc_ptr.size() >= loc + 1 && (int64_t)n_space * W2 <= 64000000LL) {
      std::vector<uint64_t> net_bits((size_t)n_space * (size_t)W2, 0ULL);
      for (int id = 0; id < n_space; ++id) {
        int gid = g.loc_net_gid(id);
        if (gid < 0 || gid >= g.nnets || g.loc_net_sz(id) < 2) continue;
        const uint64_t* src = nullptr;
        if (g.loc_is_sharded(id)) {
          int si = net_to_sh[(size_t)gid];
          if (si >= 0) src = &shard_bits[(size_t)si * (size_t)W2];
        } else if (have_small[(size_t)gid]) {
          src = &small_bits[(size_t)gid * (size_t)W2];
        }
        if (src) std::copy_n(src, (size_t)W2, &net_bits[(size_t)id * (size_t)W2]);
      }
      std::vector<int> part_loc((size_t)loc), best_to, best_gain;
      for (int li = 0; li < loc; ++li) part_loc[(size_t)li] = g.part[(size_t)(v_lo + li)];

      GpuJetGraph kway_fallback;
      GpuJetGraph* gj = ensure_resident_gpu_jet(g, opt, kway_fallback);
      if (gj && gj->eval_kway_best_moves(loc, k, W2, n_space, net_bits.data(), part_loc.data(),
                                         min_neg_gain, best_to, best_gain)) {
        used_gpu = true;
      } else {
        std::vector<int> v_ptr(loc + 1, 0);
        for (int li = 0; li <= loc; ++li) v_ptr[(size_t)li] = (int)g.inc_ptr[(size_t)li];
        const int* inc_ptr_data = g.loc_meta.active ? g.loc_meta.inc_loc.data() : g.inc_data.data();
        std::vector<int> loc_wt;
        const int* wt_ptr = nullptr;
        bool is_unit_w = g.loc_meta.active ? g.loc_meta.unit_w
                                           : (g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w);
        if (!is_unit_w) {
          if (g.loc_meta.active) wt_ptr = g.loc_meta.loc_wt.data();
          else {
            loc_wt.resize((size_t)n_space);
            for (int id = 0; id < n_space; ++id) loc_wt[(size_t)id] = std::max(1, g.loc_net_wt(id));
            wt_ptr = loc_wt.data();
          }
        }
        used_gpu = dist_cuda_kway_best_moves(loc, k, W2, n_space, v_ptr.data(), inc_ptr_data,
                                             wt_ptr, net_bits.data(), part_loc.data(), min_neg_gain,
                                             best_to, best_gain);
      }
      if (used_gpu) {
        for (int li = 0; li < loc; ++li) {
          int to = best_to[(size_t)li];
          int v = v_lo + li;
          int from = g.part[(size_t)v];
          if (to < 0 || to >= k || to == from) continue;
          int gn = best_gain[(size_t)li];
          int b = shp_gain_to_bucket(gn);
          int vw = std::max(1, g.vw[(size_t)v]);
          cands.push_back({v, from, to, vw, gn, b});
        }
      }
    }

    if (!used_gpu) {
      std::vector<double> gains((size_t)k, 0.0);
      std::vector<char> node_pres((size_t)nnodes, 0);
      for (int v = v_lo; v < v_lo + loc; ++v) {
        int from = g.part[(size_t)v];
        int vw = std::max(1, g.vw[(size_t)v]);
        if (from < 0 || from >= k) continue;
        std::fill(gains.begin(), gains.end(), 0.0);
        int wf = from >> 6;
        uint64_t mf = 1ULL << (from & 63);
        int from_node = from / ns;
        int li = v - v_lo;
        for (int id : g.loc_span(li)) {
          if (id < 0 || id >= n_space || g.loc_net_sz(id) < 2) continue;
          int ew = std::max(1, g.loc_net_wt(id));
          int gid = g.loc_net_gid(id);
          const uint64_t* bits = nullptr;
          if (g.loc_is_sharded(id)) {
            int si = (gid >= 0 && gid < (int)net_to_sh.size()) ? net_to_sh[(size_t)gid] : -1;
            if (si >= 0) bits = &shard_bits[(size_t)si * (size_t)W2];
          } else if (gid >= 0 && gid < (int)have_small.size() && have_small[(size_t)gid]) {
            bits = &small_bits[(size_t)gid * (size_t)W2];
          }
          if (!bits) continue;
          bool lose_from = ((bits[2 * wf] & mf) != 0ULL) && ((bits[2 * wf + 1] & mf) == 0ULL);
          int bp = 0, bn = 0;
          bool lose_node_from = false;
          if (use_alpha) {
            for (int w = 0; w < words; ++w) bp += __builtin_popcountll(bits[2 * w]);
            for (int q = 0; q < nnodes; ++q) {
              bool hp = false;
              for (int w = 0; w < words; ++w) {
                if (bits[2 * w] & node_masks[(size_t)q * (size_t)words + (size_t)w]) {
                  hp = true;
                  break;
                }
              }
              node_pres[(size_t)q] = hp ? 1 : 0;
              if (hp) bn++;
            }
            if (lose_from) {
              bool other = false;
              for (int w = 0; w < words; ++w) {
                uint64_t b1_ex = (w == wf) ? (bits[2 * w] & ~mf) : bits[2 * w];
                if (b1_ex & node_masks[(size_t)from_node * (size_t)words + (size_t)w]) {
                  other = true;
                  break;
                }
              }
              lose_node_from = !other;
            }
          }
          for (int to = 0; to < k; ++to) {
            if (to == from) continue;
            int wt = to >> 6;
            uint64_t mt = 1ULL << (to & 63);
            bool gain_to = ((bits[2 * wt] & mt) == 0ULL);
            if (!use_alpha) {
              int delta = (lose_from ? 1 : 0) - (gain_to ? 1 : 0);
              gains[(size_t)to] += (double)ew * (double)delta;
            } else {
              int ap = bp - (lose_from ? 1 : 0) + (gain_to ? 1 : 0);
              int delta_ps = (bp > 1 ? bp : 0) - (ap > 1 ? ap : 0);
              int to_node = to / ns;
              int an = bn;
              if (to_node != from_node) {
                if (lose_node_from) an--;
                if (!node_pres[(size_t)to_node]) an++;
              }
              int delta_ns = (bn > 1 ? bn : 0) - (an > 1 ? an : 0);
              gains[(size_t)to] +=
                  (double)ew * ((double)delta_ps + (opt.topo_alpha - 1.0) * (double)delta_ns);
            }
          }
        }
        int best_to = -1;
        double best_g = -1e18;
        for (int to = 0; to < k; ++to) {
          if (to == from) continue;
          if (gains[(size_t)to] > best_g + 1e-9) {
            best_g = gains[(size_t)to];
            best_to = to;
          }
        }
        int gi = (int)std::llround(best_g);
        if (best_to >= 0 && gi >= min_neg_gain) {
          cands.push_back({v, from, best_to, vw, gi, shp_gain_to_bucket(gi)});
        }
      }
    }

    // Build local O(k^2 * B) weight histogram and reduce globally.
    std::vector<int64_t> h_loc((size_t)h_dim, 0), h_glob((size_t)h_dim, 0);
    for (const auto& c : cands) {
      int cell = (c.from * k + c.to) * kShpBuckets + c.bucket;
      h_loc[(size_t)cell] += (int64_t)c.w;
    }
    if (g.nranks > 1) {
      MPI_Allreduce(h_loc.data(), h_glob.data(), h_dim, MPI_LONG_LONG, MPI_SUM, g.comm);
    } else {
      h_glob = h_loc;
    }

    // Deterministic Phase A (slack-bounded positive) + Phase B (balanced pairwise swaps).
    std::vector<int64_t> avail = h_glob;
    std::vector<int64_t> quota((size_t)h_dim, 0);
    std::vector<int64_t> slack((size_t)k, 0);
    for (int p = 0; p < k; ++p) slack[(size_t)p] = std::max<int64_t>(0, cap_i64 - pw[(size_t)p]);

    for (int b = 0; b < 15; ++b) {
      for (int s = 0; s < k; ++s) {
        for (int t = 0; t < k; ++t) {
          if (s == t) continue;
          int cell = (s * k + t) * kShpBuckets + b;
          int64_t av = avail[(size_t)cell];
          if (av <= 0 || slack[(size_t)t] <= 0) continue;
          int64_t take = std::min(av, slack[(size_t)t]);
          quota[(size_t)cell] += take;
          avail[(size_t)cell] -= take;
          slack[(size_t)t] -= take;
          slack[(size_t)s] += take;
        }
      }
    }

    for (int s = 0; s < k; ++s) {
      for (int t = s + 1; t < k; ++t) {
        int b1 = 0, b2 = 0;
        while (b1 < kShpBuckets && b2 < kShpBuckets) {
          int c1 = (s * k + t) * kShpBuckets + b1;
          int c2 = (t * k + s) * kShpBuckets + b2;
          if (avail[(size_t)c1] <= 0) {
            b1++;
            continue;
          }
          if (avail[(size_t)c2] <= 0) {
            b2++;
            continue;
          }
          if (shp_bucket_floor(b1) + shp_bucket_floor(b2) <= 0) break;
          int64_t take = std::min(avail[(size_t)c1], avail[(size_t)c2]);
          quota[(size_t)c1] += take;
          quota[(size_t)c2] += take;
          avail[(size_t)c1] -= take;
          avail[(size_t)c2] -= take;
        }
      }
    }

    std::vector<int> cell_map((size_t)h_dim, -1);
    std::vector<int> act_cells;
    for (int c = 0; c < h_dim; ++c) {
      if (quota[(size_t)c] > 0) {
        cell_map[(size_t)c] = (int)act_cells.size();
        act_cells.push_back(c);
      }
    }
    if (act_cells.empty()) break;

    const int n_act = (int)act_cells.size();
    std::vector<int64_t> loc_w_act((size_t)n_act, 0), pref_w_act((size_t)n_act, 0);
    for (int i = 0; i < n_act; ++i) loc_w_act[(size_t)i] = h_loc[(size_t)act_cells[(size_t)i]];
    if (g.nranks > 1) {
      MPI_Exscan(loc_w_act.data(), pref_w_act.data(), n_act, MPI_LONG_LONG, MPI_SUM, g.comm);
    }
    if (g.rank == 0) std::fill(pref_w_act.begin(), pref_w_act.end(), 0);

    std::vector<int64_t> rank_budget((size_t)n_act, 0);
    for (int i = 0; i < n_act; ++i) {
      int64_t q = quota[(size_t)act_cells[(size_t)i]];
      int64_t off = pref_w_act[(size_t)i];
      if (off < q) rank_budget[(size_t)i] = std::min(loc_w_act[(size_t)i], q - off);
    }

    std::sort(cands.begin(), cands.end(), [](const ShpCand& a, const ShpCand& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
    std::vector<int> loc_picks;
    for (const auto& c : cands) {
      int cell = (c.from * k + c.to) * kShpBuckets + c.bucket;
      int ai = cell_map[(size_t)cell];
      if (ai < 0 || rank_budget[(size_t)ai] < (int64_t)c.w) continue;
      rank_budget[(size_t)ai] -= (int64_t)c.w;
      loc_picks.push_back(c.v);
      loc_picks.push_back(c.to);
    }

    std::vector<int> all_picks;
    allgatherv_ints(g, loc_picks, all_picks, true);
    if (all_picks.empty()) break;

    std::vector<int> saved_part = g.part;
    for (size_t i = 0; i + 1 < all_picks.size(); i += 2) {
      int v = all_picks[i], to = all_picks[i + 1];
      if (v >= 0 && v < g.n && to >= 0 && to < k) g.part[(size_t)v] = to;
    }

    int after_cut = distributed_connectivity(g, k);
    int64_t after_vol = distributed_comm_volume(g, k);
    int64_t after_nvol = use_alpha ? distributed_inter_node_volume(g, k, ns) : 0;
    std::vector<int64_t> after_w;
    part_weight_vec(g, after_w, k);
    bool after_bal = weights_balanced(after_w, tot, k, opt.eps);
    bool better = false;
    if (use_alpha) {
      double after_obj = eval_obj(after_cut, after_vol, after_nvol);
      better = (after_bal && !before_bal) ||
               (after_bal == before_bal && after_obj < before_obj - 1e-6);
      if (better) before_obj = after_obj;
    } else {
      better = (after_bal && !before_bal) ||
               (after_bal == before_bal &&
                (after_cut < before_cut || (after_cut == before_cut && after_vol < before_vol)));
    }
    if (better) {
      before_cut = after_cut;
      before_vol = after_vol;
      before_nvol = after_nvol;
      before_bal = after_bal;
      any_moved = 1;
    } else {
      g.part.swap(saved_part);
      break;
    }
  }
  return any_moved;
}

}  // namespace

int kway_vol_polish(DistGraph& g, const RunOpts& opt) {
  if (g.n <= 2 || opt.k <= 2) return 0;
  if ((int)g.part.size() != g.n) return 0;

  const int k = opt.k;
  const int ns = std::max(1, opt.node_size);
  const bool use_alpha = (opt.topo_alpha > 1.0 + 1e-9) && (k > ns);
  const int64_t tot = total_weight(g);
  int before_cut = distributed_connectivity(g, k);
  int64_t before_vol = distributed_comm_volume(g, k);
  int64_t before_node_vol = use_alpha ? distributed_inter_node_volume(g, k, ns) : 0;
  std::vector<int64_t> before_w;
  part_weight_vec(g, before_w, k);
  bool before_bal = weights_balanced(before_w, tot, k, opt.eps);

  auto eval_obj = [&](int cut, int64_t vol, int64_t nvol) -> double {
    return (double)vol + (opt.topo_alpha - 1.0) * (double)nvol + 1e-3 * (double)cut;
  };
  double before_obj = use_alpha ? eval_obj(before_cut, before_vol, before_node_vol) : 0.0;

  // Path 1: On mid/coarse graphs (n <= 32768), run exact KWayState multi-round FM polish on rank 0
  // unless asymmetric inter-node penalty is active with k > node_size.
  if (g.n <= 32768 && !use_alpha && try_serial_kway_polish(g, opt, k, tot, before_bal)) return 1;

  // Path 2: Distributed k-way boundary polish using 2-bit (b1=present, b2>=2) uint64_t bitplanes.
  const int words = (k + 63) / 64;
  const int W2 = 2 * words;
  const int nnodes = (k + ns - 1) / ns;
  std::vector<uint64_t> node_masks((size_t)nnodes * words, 0ULL);
  for (int p = 0; p < k; ++p) {
    int q = p / ns;
    node_masks[(size_t)q * words + (p >> 6)] |= (1ULL << (p & 63));
  }

  std::vector<int> shard_nets;
  std::vector<int> net_to_sh;
  collect_global_sharded_hubs(g, shard_nets, net_to_sh);
  const int S = (int)shard_nets.size();
  Sat2OpGuard sat2_guard(S > 0);

  double cap = (1.0 + opt.eps) * (double)tot / (double)k;
  int any_moved = 0;

  if (opt.shp_kway && k <= 256) {
    any_moved |= shp_kway_polish_impl(g, opt, k, ns, nnodes, words, W2, use_alpha, cap, tot,
                                      shard_nets, net_to_sh, sat2_guard, node_masks);
    if (!opt.kway_vol_polish) return any_moved;
    before_cut = distributed_connectivity(g, k);
    before_vol = distributed_comm_volume(g, k);
    before_node_vol = use_alpha ? distributed_inter_node_volume(g, k, ns) : 0;
    part_weight_vec(g, before_w, k);
    before_bal = weights_balanced(before_w, tot, k, opt.eps);
    before_obj = use_alpha ? eval_obj(before_cut, before_vol, before_node_vol) : 0.0;
  }

  for (int pass = 0; pass < 3; ++pass) {
    std::vector<int64_t> pw;
    part_weight_vec(g, pw, k);

    std::vector<uint64_t> shard_bits, small_bits;
    std::vector<char> have_small;
    compute_kway_net_bitplanes(g, k, W2, S, words, net_to_sh, sat2_guard,
                               shard_bits, small_bits, have_small);

    std::vector<KMove> loc_moves = collect_kway_candidate_moves(
        g, opt, k, ns, nnodes, words, W2, use_alpha, cap, pw, net_to_sh,
        node_masks, shard_bits, small_bits, have_small);

    std::vector<int> flat;
    flat.reserve(loc_moves.size() * 6);
    for (const auto& m : loc_moves) {
      flat.push_back(m.v);
      flat.push_back(m.from);
      flat.push_back(m.to);
      flat.push_back(m.w);
      flat.push_back((int)(uint32_t)(m.score & 0xffffffffll));
      flat.push_back((int)(uint32_t)((uint64_t)m.score >> 32));
    }
    std::vector<int> all;
    allgatherv_ints(g, flat, all, true);
    int total = (int)all.size();

    std::vector<KMove> allm;
    for (int i = 0; i + 5 < total; i += 6) {
      int64_t sc = (int64_t)(((uint64_t)(uint32_t)all[i + 5] << 32) | (uint32_t)all[i + 4]);
      allm.push_back({all[i], all[i + 1], all[i + 2], all[i + 3], sc});
    }
    std::sort(allm.begin(), allm.end(), [](const KMove& a, const KMove& b) {
      if (a.score != b.score) return a.score > b.score;
      return a.v < b.v;
    });
    if (allm.empty()) break;

    std::vector<int> saved_part = g.part;
    std::vector<int64_t> saved_pw = pw;
    bool accepted_pass = false;

    for (int attempt = 0; attempt < 2; ++attempt) {
      size_t lim = (attempt == 0) ? allm.size() : std::max<size_t>(1, allm.size() / 4);
      int applied_pass = 0;
      for (size_t idx = 0; idx < lim; ++idx) {
        const auto& m = allm[idx];
        if ((double)(pw[m.to] + m.w) > cap + 1e-6) continue;
        if (g.part[m.v] != m.from) continue;
        g.part[m.v] = m.to;
        pw[m.from] -= m.w;
        pw[m.to] += m.w;
        applied_pass++;
      }
      if (applied_pass == 0) {
        g.part = saved_part;
        pw = saved_pw;
        break;
      }

      int after_cut = distributed_connectivity(g, k);
      int64_t after_vol = distributed_comm_volume(g, k);
      int64_t after_node_vol = use_alpha ? distributed_inter_node_volume(g, k, ns) : 0;
      std::vector<int64_t> after_w;
      part_weight_vec(g, after_w, k);
      bool after_bal = weights_balanced(after_w, tot, k, opt.eps);
      bool better = false;
      if (use_alpha) {
        double after_obj = eval_obj(after_cut, after_vol, after_node_vol);
        better = (after_bal && !before_bal) ||
                 (after_bal == before_bal && after_obj < before_obj - 1e-6);
        if (better) before_obj = after_obj;
      } else {
        better = (after_bal && !before_bal) ||
                 (after_bal == before_bal &&
                  (after_cut < before_cut || (after_cut == before_cut && after_vol < before_vol)));
      }
      if (better) {
        before_cut = after_cut;
        before_vol = after_vol;
        before_node_vol = after_node_vol;
        before_bal = after_bal;
        any_moved = 1;
        accepted_pass = true;
        break;
      }
      g.part = saved_part;
      pw = saved_pw;
      if (allm.size() < 4) break;
    }
    if (!accepted_pass) break;
  }
  return any_moved;
}

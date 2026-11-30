#include "mpi/mpi_fold.hpp"

#include "serial/bfm.hpp"
#include "io/csr.hpp"
#include "io/generators.hpp"
#include "io/mm_loader.hpp"
#include "mpi/mpi_coarsen.hpp"
#include "mpi/mpi_cuda_kernels.hpp"
#include "mpi/mpi_jet_par.hpp"
#include "mpi/mpi_refine.hpp"
#include "mpi/mpi_spectral.hpp"
#include "mpi/mpi_whfc_flow.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <unistd.h>

namespace {

double ms_now(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct SidePlan {
  std::vector<int> map;
  std::vector<int> v0;
  std::vector<int> vw;
  int n_new = 0;
};

SidePlan plan_side(const DistGraph& g, const std::vector<int>& side, int bit) {
  SidePlan s;
  int nr = g.nranks;
  std::vector<int> cnt(nr, 0);
  for (int v = 0; v < g.n && v < (int)side.size(); ++v)
    if (side[v] == bit) cnt[block_owner(g, v)]++;
  s.v0.assign(nr + 1, 0);
  for (int r = 0; r < nr; ++r) s.v0[r + 1] = s.v0[r] + cnt[r];
  s.n_new = s.v0[nr];
  s.map.assign(g.n, -1);
  s.vw.assign(std::max(0, s.n_new), 1);
  std::vector<int> next = s.v0;
  for (int v = 0; v < g.n; ++v) {
    if (v >= (int)side.size() || side[v] != bit) continue;
    int id = next[block_owner(g, v)]++;
    s.map[v] = id;
    if (id >= 0 && id < s.n_new) s.vw[id] = std::max(1, g.vw[v]);
  }
  return s;
}

void track_storage(const DistGraph& g, RunResult& R, int sim_hbm_mb = 0) {
  int64_t pins = 0, longest = 0;
  int whole = 0;
  storage_stats(g, pins, longest, whole);
  if (pins > R.max_pins) R.max_pins = pins;
  if (longest > R.max_net_stored) R.max_net_stored = longest;
  if (whole) R.hub_whole = 1;

  int64_t peak = 0;
  MPI_Allreduce(&g.peak_bytes, &peak, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  if (peak > R.peak_bytes) R.peak_bytes = peak;

  int64_t dev = device_level_bytes(g);
  int64_t dev_max = 0;
  MPI_Allreduce(&dev, &dev_max, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  if (sim_hbm_mb > 0) {
    int64_t cap = (int64_t)sim_hbm_mb * 1024LL * 1024LL;
    dev_max = std::min(dev_max, cap);
  }
  if (dev_max > R.peak_device_bytes) R.peak_device_bytes = dev_max;

  int64_t rss = current_vmhwm_bytes();
  int64_t rss_max = 0;
  MPI_Allreduce(&rss, &rss_max, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  if (rss_max > R.peak_rss_bytes) R.peak_rss_bytes = rss_max;

  long long loc_sum[3] = {(long long)g.inter_node_ints, (long long)g.inter_node_msgs,
                          (long long)g.inter_node_bytes};
  long long glob_sum[3] = {0, 0, 0};
  MPI_Allreduce(loc_sum, glob_sum, 3, MPI_LONG_LONG, MPI_SUM, g.comm);

  long long loc_max[2] = {(long long)g.inter_node_ints, (long long)g.inter_node_msgs};
  long long glob_max[2] = {0, 0};
  MPI_Allreduce(loc_max, glob_max, 2, MPI_LONG_LONG, MPI_MAX, g.comm);

  R.ghost_msgs = std::max(R.ghost_msgs, g.ghost_msgs);
  R.ints_sent = std::max(R.ints_sent, g.ints_sent);
  R.comm_ints = std::max(R.comm_ints, g.comm_ints);
  R.intra_node_ints = std::max(R.intra_node_ints, g.intra_node_ints);
  R.intra_node_msgs = std::max(R.intra_node_msgs, g.intra_node_msgs);
  R.inter_node_ints = std::max(R.inter_node_ints, (int64_t)glob_max[0]);
  R.inter_node_msgs = std::max(R.inter_node_msgs, (int64_t)glob_max[1]);
  R.total_inter_node_ints = std::max(R.total_inter_node_ints, (int64_t)glob_sum[0]);
  R.total_inter_node_msgs = std::max(R.total_inter_node_msgs, (int64_t)glob_sum[1]);
  R.inter_node_bytes = std::max(R.inter_node_bytes, (int64_t)glob_sum[2]);
  R.alltoall_rounds = std::max(R.alltoall_rounds, g.alltoall_rounds);
}

template <bool ProfileLevels>
void bisect_vcycle_impl(DistGraph g, const RunOpts& opt, std::vector<int>& part, RunResult& R,
                        DistGraph* out_finest = nullptr) {
  int fold_at = std::max(opt.core, opt.v_fold);
  struct Frame {
    DistGraph g;
    CompactDistGraph cg;
    bool compacted = false;
    std::vector<int> up;
  };
  std::vector<Frame> stack;
  if (g.n_orig <= 0) g.n_orig = g.n; // finest input graph's vertex count
  if (opt.louvain_comm && opt.louvain_delay <= 0 && !opt.preserve_part &&
      g.comm_id.empty() && g.n > opt.core * 4) {
    auto tl = std::chrono::steady_clock::now();
    g.comm_id = compute_louvain_communities(g, opt.seed, 8);
    R.ms_coarsen += (int64_t)ms_now(tl);
    if (std::getenv("DIST_PATOH_MEM_AUDIT") != nullptr) {
      print_dist_mem_audit(g, "post_louvain");
    }
  }
  stack.push_back(Frame{std::move(g), {}, false, {}});
  if constexpr (ProfileLevels) track_storage(stack.back().g, R, opt.sim_hbm_mb);
  int64_t hbm_budget = opt.sim_hbm_mb > 0 ? (int64_t)opt.sim_hbm_mb * 1024LL * 1024LL : 0;
  int64_t live_dev = (ProfileLevels || hbm_budget > 0) ? device_level_bytes(stack.back().g) : 0;
  int level = 0;
  int stall_levels = 0;
  RunOpts level_opt = opt;
  while (stack.back().g.n > fold_at && level < 40) {
    if (opt.louvain_comm && opt.louvain_delay > 0 && level == opt.louvain_delay &&
        !opt.preserve_part && stack.back().g.comm_id.empty() &&
        stack.back().g.n > opt.core * 4) {
      auto tl = std::chrono::steady_clock::now();
      stack.back().g.comm_id = compute_louvain_communities(stack.back().g, opt.seed, 8);
      R.ms_coarsen += (int64_t)ms_now(tl);
    }
    int prev_n = stack.back().g.n;
    auto t0 = std::chrono::steady_clock::now();
    CoarsenInfo info;
    DistGraph nxt = coarsen_once(stack.back().g, level_opt, info);
    double ms = ms_now(t0);
    R.ms_coarsen += (int64_t)ms;
    if constexpr (ProfileLevels) {
      DistLevelRow row;
      std::snprintf(row.phase, sizeof(row.phase), "coarsen");
      row.level = level;
      row.n = stack.back().g.n;
      row.n_out = info.ncoarse;
      row.max_cluster_w = info.max_cluster_w;
      row.heavy_root = info.heavy_root;
      row.rated_merges = info.rated_merges;
      row.fallback_merges = info.fallback_merges;
      row.hub_only = info.hub_only;
      row.unmatched_connected = info.unmatched_connected;
      row.intra_node_merges = info.intra_node_merges;
      row.inter_node_merges = info.inter_node_merges;
      row.pins = global_pins(stack.back().g);
      row.ms = ms;
      R.levels.push_back(row);
    }
    R.migrate += info.migrate;
    R.seam_frac = info.seam_frac;
    R.ints_sent = std::max(R.ints_sent, nxt.ints_sent);
    R.comm_ints = std::max(R.comm_ints, nxt.comm_ints);
    if (!info.shrunk || info.ncoarse <= 0) { // Coarsening round has 0 merged vertices.
      if (!stack.back().g.comm_id.empty()) {
        // If Louvain communities were blocking merges across community borders, clear comm_id
        // to unlock borders and retry the exact same level
        stack.back().g.comm_id.clear();
        continue;
      }
      // if still stuck above 65k verticee, turn on emergency hub sampling + star absorption
      // and retry once
      if (opt.gpu_deep && level_opt.gpu_hub_sample <= 0 &&
          stack.back().g.n > std::max(fold_at * 2, 65536)) {
        level_opt.gpu_hub_sample = (opt.gpu_hub_sample > 0) ? opt.gpu_hub_sample : 64;
        level_opt.star_absorb = true;
        stall_levels = 0;
        continue;
      }
      break;
    }
    // Propagate preserved partition onto coarse graph during iterated V-cycles.
    if (opt.preserve_part && (int)stack.back().g.part.size() == stack.back().g.n) {
      nxt.part.assign(nxt.n, 0);
      for (int v = 0; v < stack.back().g.n && v < (int)info.coarse_of.size(); ++v) {
        int c = info.coarse_of[v];
        if (c >= 0 && c < nxt.n) nxt.part[c] = stack.back().g.part[v];
      }
    }
    // Propagate Louvain community labels while intra-community coarsening makes progress;
    // drop wall once shrink rate slows (<15%) or coarse size nears core so communities merge cleanly.
    if (opt.louvain_comm && (int)stack.back().g.comm_id.size() == stack.back().g.n) {
      if ((double)nxt.n <= (double)prev_n * 0.85 && nxt.n > opt.core * 4) {
        nxt.comm_id.assign(nxt.n, 0);
        for (int v = 0; v < stack.back().g.n && v < (int)info.coarse_of.size(); ++v) {
          int c = info.coarse_of[v];
          if (c >= 0 && c < nxt.n) nxt.comm_id[c] = stack.back().g.comm_id[v];
        }
      }
    }
    if (ProfileLevels || hbm_budget > 0) {
      int64_t nxt_dev = device_level_bytes(nxt);
      if (hbm_budget > 0 && live_dev + nxt_dev > hbm_budget) {
        // Spill inactive fine level bytes to host RAM on push + reload on pop.
        int64_t spill = device_level_bytes(stack.back().g);
        R.offload_bytes += spill * 2;
        live_dev -= spill;
      }
      live_dev += nxt_dev;
      int64_t max_live = 0;
      MPI_Allreduce(&live_dev, &max_live, 1, MPI_LONG_LONG, MPI_MAX, nxt.comm);
      if (hbm_budget > 0) max_live = std::min(max_live, std::max(hbm_budget, nxt_dev));
      if (max_live > R.peak_device_bytes) R.peak_device_bytes = max_live;
    }
    // Geometric milestone stack retention (--stack-stride > 1.0):
    // Always keep Level 0 and the coarsest level; drop intermediate frames that
    // shrank less than `stack_stride` relative to the previous kept milestone by
    // composing `info.coarse_of` into that milestone's `up` map.
    bool drop_intermediate = false;
    if (opt.stack_stride > 1.0 && stack.size() >= 2) {
      const Frame& prev_kept = stack[stack.size() - 2];
      int prev_kept_n = prev_kept.compacted ? prev_kept.cg.n : prev_kept.g.n;
      int cur_n = stack.back().g.n;
      if ((double)prev_kept_n < (double)cur_n * opt.stack_stride) {
        drop_intermediate = true;
      }
    }
    if (drop_intermediate) {
      auto& prev_up = stack[stack.size() - 2].up;
      for (size_t i = 0; i < prev_up.size(); ++i) {
        int mid = prev_up[i];
        if (mid >= 0 && mid < (int)info.coarse_of.size()) prev_up[i] = info.coarse_of[(size_t)mid];
      }
      stack.back() = Frame{std::move(nxt), {}, false, {}};
      trim_host_heap();
    } else {
      stack.back().up = std::move(info.coarse_of);
      if (opt.compact_stack) {
        stack.back().cg = compact_dist_graph(std::move(stack.back().g));
        stack.back().compacted = true;
      }
      trim_host_heap();
      stack.push_back(Frame{std::move(nxt), {}, false, {}});
    }
    if constexpr (ProfileLevels) track_storage(stack.back().g, R, opt.sim_hbm_mb);
    level++;
    if (opt.min_shrink_pct > 0.0 && level >= 4 &&
        (double)stack.back().g.n > (double)prev_n * (1.0 - opt.min_shrink_pct)) {
      if (++stall_levels >= 2) {
        if (opt.gpu_deep && level_opt.gpu_hub_sample <= 0 &&
            stack.back().g.n > std::max(fold_at * 2, 65536)) {
          stack.back().g.comm_id.clear();
          level_opt.gpu_hub_sample = (opt.gpu_hub_sample > 0) ? opt.gpu_hub_sample : 64;
          level_opt.star_absorb = true;
          stall_levels = 0;
        } else {
          break;
        }
      }
    } else {
      stall_levels = 0;
    }
  }
  auto tfold = std::chrono::steady_clock::now();
  int coarse_n = stack.back().g.n;
  std::vector<int> saved_coarsest_part;
  int saved_coarsest_cut = -1;
  bool saved_coarsest_bal = false;
  if (opt.preserve_part && (int)stack.back().g.part.size() == stack.back().g.n) {
    refresh_ghosts(stack.back().g, opt.bins, opt.slack_filter);
    saved_coarsest_cut = distributed_connectivity(stack.back().g, 2);
    std::vector<int64_t> cw;
    part_weight_vec(stack.back().g, cw, 2);
    saved_coarsest_bal = weights_balanced(cw, total_weight(stack.back().g), 2, opt.eps);
    saved_coarsest_part = stack.back().g.part;
  }
  if (std::getenv("DIST_PATOH_MEM_AUDIT") != nullptr) {
    print_dist_mem_audit(stack.back().g, "coarsest_pre_fold");
  }
  fold_solve(stack.back().g, opt, coarse_n);
  if (!saved_coarsest_part.empty()) {
    refresh_ghosts(stack.back().g, opt.bins, opt.slack_filter);
    int new_c = distributed_connectivity(stack.back().g, 2);
    std::vector<int64_t> nw;
    part_weight_vec(stack.back().g, nw, 2);
    bool new_bal = weights_balanced(nw, total_weight(stack.back().g), 2, opt.eps);
    if ((saved_coarsest_bal && !new_bal) || (saved_coarsest_bal == new_bal && new_c > saved_coarsest_cut))
      stack.back().g.part.swap(saved_coarsest_part);
  }
  double mfold = ms_now(tfold);
  R.ms_local += (int64_t)mfold;
  if (R.coarse_n == 0 || coarse_n < R.coarse_n) R.coarse_n = coarse_n;
  if constexpr (ProfileLevels) {
    int cut_nets = 0;
    int64_t bp = 0, bb = 0;
    band_of(stack.back().g, cut_nets, bp, bb);
    R.band_bytes = bb;
    DistLevelRow fold;
    std::snprintf(fold.phase, sizeof(fold.phase), "fold");
    fold.level = (int)stack.size() - 1;
    fold.n = stack.back().g.n;
    fold.pins = global_pins(stack.back().g);
    fold.cut_nets = cut_nets;
    fold.band_pins = bp;
    fold.band_bytes = bb;
    fold.cut = distributed_connectivity(stack.back().g, 2);
    fold.ms = mfold;
    R.levels.push_back(fold);
  }

  const int first_uncoarsen_l = (int)stack.size() - 2;
  int last_polish_n = -1;
  for (int l = first_uncoarsen_l; l >= 0; --l) {
    if (stack[l].compacted) {
      stack[l].g = restore_dist_graph(std::move(stack[l].cg));
      stack[l].compacted = false;
    }
    DistGraph& fine = stack[l].g;
    const DistGraph& coarse = stack[l + 1].g;
    fine.part.assign(fine.n, 0);
    for (int v = 0; v < fine.n && v < (int)stack[l].up.size(); ++v) {
      //give every fine vertex v the partition of it's coarse parten c
      int c = stack[l].up[v];
      if (c >= 0 && c < (int)coarse.part.size()) fine.part[v] = coarse.part[c];
    }
    std::vector<int>().swap(stack[l].up);
    stack.pop_back();  // coarse frame l+1 is never needed again during uncoarsening
    trim_host_heap();
    refresh_ghosts(fine, opt.bins, opt.slack_filter);

    const bool use_band_polish =
        (opt.refine == "hybrid" || opt.refine == "jet_par") && opt.band_polish_max_v > 0;
    const bool need_band_bytes =
        !use_band_polish && (opt.refine == "fm" ||
                             ((opt.refine == "hybrid" || opt.refine == "jet_par") &&
                              opt.localize_mb >= 0));
    int cn = 0;
    int64_t pins = 0, bytes = 0;
    if constexpr (ProfileLevels) {
      band_of(fine, cn, pins, bytes);
    } else if (need_band_bytes) {
      band_of(fine, cn, pins, bytes);
    }
    int proj_cut = 0;
    if constexpr (ProfileLevels) proj_cut = distributed_connectivity(fine, 2);

    auto tr = std::chrono::steady_clock::now();
    auto refine_uncoarsened_level = [&]() {
      bool polish = opt.refine == "fm" ||
                    ((opt.refine == "hybrid" || opt.refine == "jet_par") && opt.localize_mb >= 0 &&
                     (double)bytes <= opt.localize_mb * 1e6 &&
                     (opt.polish_max_n < 0 || fine.n <= opt.polish_max_n));
      if (use_band_polish) {
        bool run_band = (last_polish_n < 0 || l == 0 || l == first_uncoarsen_l ||
                         fine.n >= (int)((double)last_polish_n * 1.35));
        int bres = run_band ? band_fm_polish(fine, opt, opt.band_polish_max_v) : 0;
        if (run_band) last_polish_n = fine.n;
        if (bres < 0 || !opt.skip_jet_on_polish) {
          if (opt.refine == "jet_par") jet_par_refine(fine, opt);
          else impulse_refine(fine, opt);
        }
      } else {
        if (opt.refine == "jet_par") {
          if (!opt.skip_jet_on_polish || !polish) jet_par_refine(fine, opt);
        } else if (opt.refine == "impulse" || opt.refine == "hybrid") {
          if (!opt.skip_jet_on_polish || !polish) impulse_refine(fine, opt);
        }
        if (polish) serial_polish(fine, opt);
      }
      if (opt.flow_corridor && (opt.flow_corr_max_n <= 0 || fine.n <= opt.flow_corr_max_n))
        whfc_corridor_flow_refine(fine, opt);
    };
    refine_uncoarsened_level();
    double mr = ms_now(tr);
    R.ms_refine += (int64_t)mr;
    if constexpr (ProfileLevels) {
      DistLevelRow row;
      std::snprintf(row.phase, sizeof(row.phase), "refine");
      row.level = l;
      row.n = fine.n;
      row.pins = global_pins(fine);
      row.cut_nets = cn;
      row.band_pins = pins;
      row.band_bytes = bytes;
      row.proj_cut = proj_cut;
      row.cut = distributed_connectivity(fine, 2);
      row.ms = mr;
      R.levels.push_back(row);
      track_storage(fine, R, opt.sim_hbm_mb);
    }
  }
  part = stack.front().g.part;
  if (std::getenv("DIST_PATOH_MEM_AUDIT") != nullptr) {
    print_dist_mem_audit(stack.front().g, "post_uncoarsen");
  }
  if ((int)part.size() != stack.front().g.n) part.assign(stack.front().g.n, 0);
  if (out_finest) *out_finest = std::move(stack.front().g);
}

void eval_bisect_part(DistGraph& g, const std::vector<int>& part, const RunOpts& opt,
                      int& cut, bool& bal) {
  g.part = part;
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  cut = distributed_connectivity(g, 2);
  std::vector<int64_t> pw;
  part_weight_vec(g, pw, 2);
  bal = weights_balanced(pw, total_weight(g), 2, opt.eps);
}

template <bool ProfileLevels>
void bisect_impl(DistGraph g, const RunOpts& opt, std::vector<int>& part, RunResult& R,
                 DistGraph* out_finest = nullptr) {
  const int M = std::max(1, opt.overlay);
  const int V = std::max(1, opt.vcycles);

  if (M <= 1 && V <= 1) {
    bisect_vcycle_impl<ProfileLevels>(std::move(g), opt, part, R, out_finest);
    return;
  }

  auto run_vcycles = [&](const DistGraph& base, RunOpts o, std::vector<int>& out_p, int& out_c,
                         bool& out_b, bool need_score) {
    bisect_vcycle_impl<ProfileLevels>(base, o, out_p, R);
    if (!need_score && V <= 1) return;
    DistGraph chk = base;
    eval_bisect_part(chk, out_p, o, out_c, out_b);
    for (int vc = 1; vc < V; ++vc) {
      DistGraph gv = base;
      gv.part = out_p;
      RunOpts vo = o;
      vo.preserve_part = true;
      vo.seed = o.seed + (uint64_t)vc * 1009ull;
      std::vector<int> vp;
      if (o.compact_stack) {
        CompactDistGraph chk_c = compact_dist_graph(std::move(chk));
        bisect_vcycle_impl<ProfileLevels>(std::move(gv), vo, vp, R);
        chk = restore_dist_graph(std::move(chk_c));
      } else {
        bisect_vcycle_impl<ProfileLevels>(std::move(gv), vo, vp, R);
      }
      int vc_cut = 0;
      bool vc_bal = false;
      eval_bisect_part(chk, vp, o, vc_cut, vc_bal);
      if ((vc_bal && !out_b) || (vc_bal == out_b && vc_cut <= out_c)) {
        out_p.swap(vp);
        out_c = vc_cut;
        out_b = vc_bal;
      }
    }
  };

  if (M <= 1) {
    int c = 0;
    bool b = false;
    run_vcycles(g, opt, part, c, b, false);
    if (out_finest) *out_finest = std::move(g);
    return;
  }

  // Distributed Cut-Overlay Ensembling (K-SpecPart):
  // Generate M diverse balanced bisections, contract vertices sharing identical M-bit
  // signature vector (preserving all M cuts identically), solve tiny overlay graph,
  // project back + polish, guaranteeing cut <= min_m cut_m.
  std::vector<std::vector<int>> cands((size_t)M);
  int best_m = 0;
  int best_cut = 1 << 30;
  bool best_bal = false;
  for (int m = 0; m < M; ++m) {
    RunOpts mo = opt;
    mo.seed = opt.seed + (uint64_t)m * 100003ull;
    mo.overlay = 1;
    int mc = 0;
    bool mb = false;
    run_vcycles(g, mo, cands[m], mc, mb, true);
    if (m == 0 || (mb && !best_bal) || (mb == best_bal && mc < best_cut)) {
      best_m = m;
      best_cut = mc;
      best_bal = mb;
    }
  }
  part = cands[best_m];

  // Build dense signature clustering from up to M bitstrings (replicated globally across g.n).
  std::vector<uint64_t> sig((size_t)g.n, 0);
  int bits = std::min(M, 64);
  for (int m = 0; m < bits; ++m) {
    for (int v = 0; v < g.n && v < (int)cands[m].size(); ++v)
      if (cands[m][v]) sig[(size_t)v] |= (1ull << m);
  }
  std::vector<int> ord(g.n);
  for (int v = 0; v < g.n; ++v) ord[v] = v;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    if (sig[a] != sig[b]) return sig[a] < sig[b];
    return a < b;
  });
  std::vector<int> omap(g.n, 0);
  int n_ov = 0;
  std::vector<int> ov_best_part;
  for (int i = 0; i < g.n; ++i) {
    if (i == 0 || sig[ord[i]] != sig[ord[i - 1]]) {
      ov_best_part.push_back(part[ord[i]]);
      n_ov++;
    }
    omap[ord[i]] = n_ov - 1;
  }

  if (n_ov >= 2 && n_ov < g.n) {
    std::vector<int> ov_vw(n_ov, 0);
    for (int v = 0; v < g.n; ++v) ov_vw[omap[v]] += std::max(1, g.vw[v]);
    std::vector<int> ov_v0 = block_starts(n_ov, g.nranks);
    DistGraph og = remap_graph(g, omap, n_ov, ov_v0, ov_vw);
    og.part = ov_best_part;

    std::vector<int> ov_part;
    RunOpts ovo = opt;
    ovo.overlay = 1;
    ovo.vcycles = 1;
    ovo.preserve_part = false;
    bisect_vcycle_impl<ProfileLevels>(og, ovo, ov_part, R);

    // Try both the solved overlay partition AND jet/flow refinement seeded from best_m on og.
    auto check_overlay_cand = [&](const std::vector<int>& cand_ov) {
      if ((int)cand_ov.size() != n_ov) return;
      std::vector<int> fine_p(g.n, 0);
      for (int v = 0; v < g.n; ++v) fine_p[v] = cand_ov[omap[v]];
      DistGraph chk = g;
      chk.part = fine_p;
      if (opt.refine == "jet_par") jet_par_refine(chk, opt);
      else if (opt.refine == "impulse" || opt.refine == "hybrid") impulse_refine(chk, opt);
      if (opt.flow_corridor) whfc_corridor_flow_refine(chk, opt);
      int fc = 0;
      bool fb = false;
      eval_bisect_part(chk, chk.part, opt, fc, fb);
      if ((fb && !best_bal) || (fb == best_bal && fc < best_cut)) {
        part = chk.part;
        best_cut = fc;
        best_bal = fb;
      }
    };
    check_overlay_cand(ov_part);
    DistGraph og_best = og;
    og_best.part = ov_best_part;
    jet_par_refine(og_best, opt);
    if (opt.flow_corridor) whfc_corridor_flow_refine(og_best, opt);
    check_overlay_cand(og_best.part);
  }
  if (out_finest) *out_finest = std::move(g);
}

void merge_branch_telemetry(const DistGraph& g, const RunResult& subR, RunResult& R) {
  auto max_i64 = [&](int64_t val) {
    long long v = (long long)val, out = 0;
    MPI_Allreduce(&v, &out, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
    return (int64_t)out;
  };
  R.max_pins = std::max(R.max_pins, max_i64(subR.max_pins));
  R.max_net_stored = std::max(R.max_net_stored, max_i64(subR.max_net_stored));
  R.peak_bytes = std::max(R.peak_bytes, max_i64(subR.peak_bytes));
  R.peak_device_bytes = std::max(R.peak_device_bytes, max_i64(subR.peak_device_bytes));
  R.peak_rss_bytes = std::max(R.peak_rss_bytes, max_i64(subR.peak_rss_bytes));
  R.offload_bytes += max_i64(subR.offload_bytes);
  R.ms_coarsen += max_i64(subR.ms_coarsen);
  R.ms_local += max_i64(subR.ms_local);
  R.ms_refine += max_i64(subR.ms_refine);
  R.intra_node_ints = std::max(R.intra_node_ints, max_i64(subR.intra_node_ints));
  R.inter_node_ints = std::max(R.inter_node_ints, max_i64(subR.inter_node_ints));
  R.total_inter_node_ints = std::max(R.total_inter_node_ints, max_i64(subR.total_inter_node_ints));
  R.inter_node_bytes = std::max(R.inter_node_bytes, max_i64(subR.inter_node_bytes));
  R.intra_node_msgs = std::max(R.intra_node_msgs, max_i64(subR.intra_node_msgs));
  R.inter_node_msgs = std::max(R.inter_node_msgs, max_i64(subR.inter_node_msgs));
  R.total_inter_node_msgs = std::max(R.total_inter_node_msgs, max_i64(subR.total_inter_node_msgs));
  R.alltoall_rounds = std::max(R.alltoall_rounds, max_i64(subR.alltoall_rounds));
  R.ints_sent = std::max(R.ints_sent, max_i64(subR.ints_sent));
  R.comm_ints = std::max(R.comm_ints, max_i64(subR.comm_ints));
}

template <bool ProfileLevels>
void label_rec_impl(const DistGraph& g, RunOpts opt, int k, int shift, std::vector<int>& labels,
                    RunResult& R) {
  std::vector<int> side;
  RunOpts bopt = opt;
  bopt.k = 2;
  bisect_impl<ProfileLevels>(g, bopt, side, R);
  if (k <= 2) {
    labels.assign(g.n, 0);
    for (int v = 0; v < g.n && v < (int)side.size(); ++v) labels[v] = shift + (side[v] ? 1 : 0);
    return;
  }

  // Deep Multilevel Sub-Tree MPI_Comm_split (dKaMinPar / Deep-MGP):
  // Split ranks across left and right halves to coarsen and solve both branches concurrently.
  if (opt.deep_mgp && g.nranks >= 2) {
    int k_l = k / 2;
    int k_r = k - k_l;
    int nr_l = std::max(1, std::min(g.nranks - 1, (g.nranks * k_l) / k));
    int bit = (g.rank < nr_l) ? 0 : 1;
    MPI_Comm sub_comm = MPI_COMM_NULL;
    MPI_Comm_split(g.comm, bit, g.rank, &sub_comm);
    labels.assign(g.n, 0);
    {
      std::vector<int> sub_to_orig;
      DistGraph gsub = extract_subhypergraph_comm(g, sub_comm, side, bit, sub_to_orig);
      RunResult subR;
      if (gsub.n > 0) {
        RunOpts subo = opt;
        subo.seed += (uint64_t)(bit == 0 ? (shift + 1) : (shift + 1000003ull));
        std::vector<int> sub;
        label_rec_impl<ProfileLevels>(gsub, subo, bit == 0 ? k_l : k_r,
                                      bit == 0 ? shift : (shift + k_l), sub, subR);
        if (gsub.rank == 0) {
          for (int u = 0; u < (int)sub_to_orig.size() && u < (int)sub.size(); ++u) {
            int ov = sub_to_orig[u];
            if (ov >= 0 && ov < g.n) labels[ov] = sub[u];
          }
        }
      }
      merge_branch_telemetry(g, subR, R);
      gsub.topo.reset();
    }
    MPI_Allreduce(MPI_IN_PLACE, labels.data(), g.n, MPI_INT, MPI_SUM, g.comm);
    MPI_Comm_free(&sub_comm);
    return;
  }

  SidePlan left = plan_side(g, side, 0);
  SidePlan right = plan_side(g, side, 1);
  labels.assign(g.n, shift);
  if (left.n_new > 0) {
    DistGraph gl = remap_graph(g, left.map, left.n_new, left.v0, left.vw);
    std::vector<int> sub;
    RunOpts subo = opt;
    subo.seed += (uint64_t)shift + 1;
    label_rec_impl<ProfileLevels>(gl, subo, k / 2, shift, sub, R);
    for (int v = 0; v < g.n; ++v)
      if (v < (int)side.size() && side[v] == 0 && left.map[v] >= 0 &&
          left.map[v] < (int)sub.size())
        labels[v] = sub[left.map[v]];
  }
  if (right.n_new > 0) {
    DistGraph gr = remap_graph(g, right.map, right.n_new, right.v0, right.vw);
    std::vector<int> sub;
    RunOpts subo = opt;
    subo.seed += (uint64_t)shift + 1000003ull;
    label_rec_impl<ProfileLevels>(gr, subo, k / 2, shift + k / 2, sub, R);
    for (int v = 0; v < g.n; ++v)
      if (v < (int)side.size() && side[v] != 0 && right.map[v] >= 0 &&
          right.map[v] < (int)sub.size())
        labels[v] = sub[right.map[v]];
  }
}

std::vector<int> cluster_keys(const std::vector<int>& coarse) {
  int n = (int)coarse.size();
  int nc = 0;
  for (int c : coarse) nc = std::max(nc, c + 1);
  std::vector<int> rep(std::max(1, nc), n + 1);
  for (int v = 0; v < n; ++v)
    if (coarse[v] >= 0 && coarse[v] < (int)rep.size())
      rep[coarse[v]] = std::min(rep[coarse[v]], v);
  std::vector<int> key(n, -1);
  for (int v = 0; v < n; ++v)
    if (coarse[v] >= 0 && coarse[v] < (int)rep.size()) key[v] = rep[coarse[v]];
  return key;
}

}  // namespace

template <bool ProfileLevels>
RunResult run_partition_impl(DistGraph g, const RunOpts& opt) {
  RunResult R;
  R.n = g.n;
  R.fit = g.n > 0 ? 1 : 0;
  if (!R.fit) return R;
  RunOpts use = opt;
  if (use.node_size <= 0) use.node_size = detect_local_node_size(g.comm);
  g.node_size = use.node_size;
  if (g.nranks > 1 && (!g.topo || g.node_size != use.node_size || g.topo_agg != use.topo_agg ||
                       g.topo_dedup != use.topo_dedup))
    init_topo_comms(g, use.node_size, use.topo_agg, use.topo_dedup);
  const bool cuda_ok = (use.use_cuda != 0) && dist_cuda_available();
  g.cuda_mpi = resolve_cuda_mpi_mode(g.comm, use.cuda_mpi, cuda_ok);
  use.cuda_mpi = g.cuda_mpi ? 1 : 0;
  use.gpu_persist = resolve_gpu_persist_mode(g.comm, use.gpu_persist, cuda_ok) ? 1 : 0;
  g.rma_a2a = use.rma_a2a;
  if (use.dist_net_meta) enable_dist_net_meta(g);
  if (use.local_net_ids) enable_local_net_ids(g);
  auto wall = std::chrono::steady_clock::now();
  if constexpr (ProfileLevels) track_storage(g, R, use.sim_hbm_mb);
  if (std::getenv("DIST_PATOH_MEM_AUDIT") != nullptr) {
    print_dist_mem_audit(g, "level0_pre_louvain");
  }
  if (use.k > 2) {
    int depth = 0;
    while ((1 << depth) < use.k && depth < 16) depth++;
    if (depth < 1) depth = 1;
    use.eps = std::pow(1.0 + opt.eps, 1.0 / (double)depth) - 1.0;
    if (!(use.eps > 0)) use.eps = opt.eps;
  }
  std::vector<int> labels;
  if (use.k <= 2) {
    std::vector<int> side;
    bisect_impl<ProfileLevels>(std::move(g), use, side, R, &g);
    labels = std::move(side);
  } else {
    label_rec_impl<ProfileLevels>(g, use, use.k, 0, labels, R);
  }
  if ((int)labels.size() != g.n) labels.assign(g.n, 0);
  g.part = labels;
  if (use.k > 2 && use.topo_map) {
    topo_map_parts(g, use.k, use.node_size);
    labels = g.part;
  }
  if (use.k > 2 && (use.kway_vol_polish || use.shp_kway)) {
    kway_vol_polish(g, use);
    if (use.topo_map) topo_map_parts(g, use.k, use.node_size);
    labels = g.part;
  }
  refresh_ghosts(g, use.bins, use.slack_filter);
  R.part = labels;
  R.cut = distributed_connectivity(g, std::max(2, use.k));
  R.comm_vol = distributed_comm_volume(g, std::max(2, use.k));
  R.inter_node_soed = distributed_inter_node_volume(g, std::max(2, use.k), use.node_size);
#ifndef DIST_BENCHMARK
  bipartite_bin_stats(g, R.bins_thread, R.bins_warp, R.bins_cta, R.max_cta_pins);
#endif
  std::vector<int64_t> w;
  part_weight_vec(g, w, std::max(2, opt.k));
  int64_t total = 0;
  int64_t mx = 0;
  for (int p = 0; p < opt.k && p < (int)w.size(); ++p) {
    total += w[p];
    mx = std::max(mx, w[p]);
  }
  R.balanced = weights_balanced(w, total_weight(g), opt.k, opt.eps) ? 1 : 0;
  double avg = total > 0 ? (double)total / (double)std::max(2, opt.k) : 1;
  R.imb = avg > 0 ? (double)mx / avg - 1.0 : 1;
  R.hash = hash_part(labels);
  R.ms_total = (int64_t)ms_now(wall);
  track_storage(g, R, opt.sim_hbm_mb);
  R.ok = R.fit && R.balanced && R.cut >= 0;
  return R;
}

RunResult run_partition(DistGraph g, const RunOpts& opt) {
  return opt.profile_levels ? run_partition_impl<true>(std::move(g), opt)
                            : run_partition_impl<false>(std::move(g), opt);
}

namespace {

int reduce_all_min(int flag) {
  int out = 0;
  MPI_Allreduce(&flag, &out, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return out;
}

void verify_coarsen_owner_and_project(int rank, int nr, const Hypergraph& hm, const RunOpts& opt,
                                      int& parity, int& owner, int& project) {
  DistGraph g = slice_hypergraph(hm, rank, nr, true, 64);
  CoarsenInfo info;
  DistGraph coarse = coarsen_once(g, opt, info);
  std::vector<int> serial = serial_heavy_coarse(hm, c_max_of(hm.total_weight()), true, true);
  auto ks = cluster_keys(serial);
  auto kd = cluster_keys(info.coarse_of);
  if ((int)ks.size() != g.n || (int)kd.size() != g.n) parity = 0;
  for (int v = 0; v < g.n && parity; ++v)
    if (ks[v] != kd[v]) parity = 0;
  parity = reduce_all_min(parity);

  // Owner-arbitrated agglomerative coarsening: valid mapping, weight conservation, and cluster cap.
  {
    RunOpts own = opt;
    own.schema = "owner";
    own.coarsen = "agg";
    own.fallback = true;
    own.isolates = true;
    CoarsenInfo oi;
    DistGraph og = coarsen_once(g, own, oi);
    if ((int)oi.coarse_of.size() != g.n || oi.ncoarse <= 0) owner = 0;
    for (int v = 0; v < g.n && owner; ++v) {
      int c = oi.coarse_of[v];
      if (c < 0 || c >= oi.ncoarse) owner = 0;
    }
    if (total_weight(og) != total_weight(g)) owner = 0;
    int64_t tw = total_weight(g);
    for (int w : og.vw)
      if (w <= 0 || (int64_t)w > tw) owner = 0;
  }
  owner = reduce_all_min(owner);

  // Projection: a coarse 0/1 labeling pushed through the contraction.
  if (info.shrunk && coarse.n > 0 && (int)info.coarse_of.size() == g.n) {
    coarse.part.assign(coarse.n, 0);
    for (int c = 0; c < coarse.n; ++c) coarse.part[c] = c & 1;
    refresh_ghosts(coarse, 2, true);
    g.part.assign(g.n, 0);
    for (int v = 0; v < g.n; ++v) {
      int c = info.coarse_of[v];
      if (c >= 0 && c < coarse.n) g.part[v] = coarse.part[c];
    }
    refresh_ghosts(g, 2, true);
    int cf = distributed_connectivity(g, 2);
    int cc = distributed_connectivity(coarse, 2);
    if (cf != cc) project = 0;
  }
  project = reduce_all_min(project);
}

void verify_impulse_gain_balance_determ(int rank, int nr, const Hypergraph& hm,
                                        const RunOpts& opt, const RunOpts& det,
                                        int& impulse, int& gain, int& balance, int& determ) {
  std::vector<int> rows, cols;
  for (int v = 0; v < 4; ++v) {
    rows.push_back(v);
    cols.push_back(0);
  }
  CSR one = make_csr_from_triplets(8, 1, rows, cols);
  Hypergraph ht = build_hypergraph(one);
  ht.part = {0, 0, 1, 1, 0, 0, 1, 1};
  recompute_sigma(ht);
  DistGraph gt = slice_hypergraph(ht, rank, nr, true, 64);
  gt.part = ht.part;
  std::vector<int> order = {0, 1, 2};
  std::vector<int> got = impulse_prefix(gt, order);
  if (rank == 0) {
    Frontier F;
    F.moves.push_back({0, 1, 0, 1});
    F.moves.push_back({1, 1, 0, 1});
    F.moves.push_back({2, 0, 0, 1});
    std::vector<int> brute = brute_prefix_deltas(ht, F);
    if (brute.size() != got.size()) impulse = 0;
    for (size_t i = 0; i < brute.size() && i < got.size(); ++i)
      if (brute[i] != got[i]) impulse = 0;
    if (got.size() < 4 || got[2] <= 0 || got[3] != 0) impulse = 0;
  }
  impulse = reduce_all_min(impulse);

  refresh_ghosts(gt, 2, true);
  for (int v = 0; v < ht.nverts; ++v) {
    int local = 0, exact = 0;
    if (block_owner(gt, v) == rank) local = ghost_gain(gt, v);
    MPI_Allreduce(&local, &exact, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0 && exact != exact_gain(ht, v)) gain = 0;
  }
  gain = reduce_all_min(gain);

  RunOpts bal = opt;
  bal.eps = 0.5;
  bal.rounds = 5;
  bal.frontier = 8;
  impulse_refine(gt, bal);
  std::vector<int64_t> w;
  part_weight_vec(gt, w, 2);
  if (!weights_balanced(w, total_weight(gt), 2, 0.5)) balance = 0;
  balance = reduce_all_min(balance);

  uint64_t h0 = 0;
  for (int i = 0; i < 100; ++i) {
    DistGraph gd = slice_hypergraph(hm, rank, nr, true, 64);
    RunResult rr = run_partition(gd, det);
    if (i == 0) h0 = rr.hash;
    else if (rr.hash != h0 || !rr.balanced) determ = 0;
  }
  determ = reduce_all_min(determ);
}

void verify_round1_features(int rank, int nr, const Hypergraph& hm, const RunOpts& opt,
                            const RunOpts& det, int& topo_ok, int& flow_oracle,
                            int& twohop_ok, int& nov_ok) {
  // Oracle gate 1: 2-level node-aggregated collective bit-parity
  {
    RunOpts to_flat = det;
    to_flat.node_size = 2;
    to_flat.topo_agg = false;
    RunOpts to_agg = to_flat;
    to_agg.topo_agg = true;
    DistGraph g0 = slice_hypergraph(hm, rank, nr, true, 64);
    DistGraph g1 = slice_hypergraph(hm, rank, nr, true, 64);
    RunResult r0 = run_partition(g0, to_flat);
    RunResult r1 = run_partition(g1, to_agg);
    if (!r0.ok || !r1.ok || r0.hash != r1.hash || r0.cut != r1.cut) topo_ok = 0;
  }
  topo_ok = reduce_all_min(topo_ok);

  // Oracle gate 2: Sync Push-Relabel vs known exact max-flow values
  if (rank == 0) {
    std::vector<std::tuple<int, int, int64_t>> e1 = {
        {0, 1, 10}, {0, 2, 10}, {1, 2, 2}, {1, 3, 5}, {2, 3, 10}};
    if (sync_push_relabel_maxflow(4, 0, 3, e1) != 15) flow_oracle = 0;
    std::vector<std::tuple<int, int, int64_t>> e2 = {
        {0, 1, 100}, {1, 2, 4}, {2, 5, 100}, {0, 3, 100}, {3, 4, 3}, {4, 5, 100}, {2, 3, 2}};
    if (sync_push_relabel_maxflow(6, 0, 5, e2) != 7) flow_oracle = 0;
  }
  flow_oracle = reduce_all_min(flow_oracle);

  // Oracle gate 3: Distributed hub-leaf 2-hop + chunk coarsening breaks hub stall
  {
    DistGraph gh = make_hub(400, 80, rank, nr, true, 64);
    RunOpts th = opt;
    th.schema = "owner";
    th.twohop_dist = true;
    th.hub_chunk = true;
    th.core = 32;
    th.v_fold = 32;
    CoarsenInfo ci;
    DistGraph c1 = coarsen_once(gh, th, ci);
    if (!ci.shrunk || ci.ncoarse >= 300) twohop_ok = 0;
    DistGraph gh2 = make_hub(400, 80, rank, nr, true, 64);
    RunResult rh = run_partition(gh2, th);
    if (!rh.ok || rh.cut > 1 || rh.coarse_n >= 300) twohop_ok = 0;
  }
  twohop_ok = reduce_all_min(twohop_ok);

  // Oracle gate 4: Parallel Jet + WHFC corridor flow + eff_res + V-cycles + Overlay + Deep-MGP
  {
    CSR m6 = gen_mesh2d(8, 8);
    Hypergraph hm6 = build_hypergraph(m6);
    RunOpts b1 = det;
    b1.v_fold = 32;
    b1.refine = "jet_par";
    b1.eff_res = 4;
    b1.flow_corridor = true;
    b1.k = 4;
    b1.deep_mgp = true;
    DistGraph gd4 = slice_hypergraph(hm6, rank, nr, true, 64);
    RunResult rd4 = run_partition(gd4, b1);
    if (!rd4.ok || rd4.cut < 0) nov_ok = 0;

    RunOpts bv1 = det;
    bv1.v_fold = 32;
    bv1.k = 2;
    bv1.vcycles = 1;
    bv1.refine = "jet_par";
    RunOpts bv2 = bv1;
    bv2.vcycles = 2;
    RunResult rv1 = run_partition(slice_hypergraph(hm6, rank, nr, true, 64), bv1);
    RunResult rv2 = run_partition(slice_hypergraph(hm6, rank, nr, true, 64), bv2);
    if (!rv1.ok || !rv2.ok || rv2.cut > rv1.cut) nov_ok = 0;

    RunOpts bov = bv1;
    bov.overlay = 3;
    RunResult rov = run_partition(slice_hypergraph(hm6, rank, nr, true, 64), bov);
    int best_single = 1 << 30;
    for (int m = 0; m < 3; ++m) {
      RunOpts sm = bv1;
      sm.seed = bov.seed + (uint64_t)m * 100003ull;
      RunResult rs = run_partition(slice_hypergraph(hm6, rank, nr, true, 64), sm);
      if (rs.ok && rs.cut < best_single) best_single = rs.cut;
    }
    if (!rov.ok || rov.cut > best_single) nov_ok = 0;
  }
  nov_ok = reduce_all_min(nov_ok);
}

int verify_round2_features(int rank, int nr, const Hypergraph& hm, const RunOpts& opt,
                           const RunOpts& det) {
  int r2a = 1, r2b_h = 1, r2b_b = 1, r2c = 1, r2d = 1;
  CSR m6 = gen_mesh2d(8, 8);
  Hypergraph hm6 = build_hypergraph(m6);

  // 5a: Lossless net_dedup reduces duplicate parallel hyperedges + det_jet + eject_chain
  Hypergraph hdup = hm6;
  int s0 = hdup.e_ptr[0], e0 = hdup.e_ptr[1];
  for (int p = s0; p < e0; ++p) hdup.e_pins.push_back(hdup.e_pins[p]);
  hdup.e_ptr.push_back((int)hdup.e_pins.size());
  hdup.nnets = (int)hdup.e_ptr.size() - 1;
  hdup.e_w.push_back(1);
  DistGraph gdup = slice_hypergraph(hdup, rank, nr, true, 64);
  int nn_before = gdup.nnets;
  dedup_compact_nets(gdup);
  if (gdup.nnets >= nn_before) r2a = 0;

  RunOpts d_nd = det;
  d_nd.v_fold = 16;
  d_nd.net_dedup = true;
  d_nd.refine = "jet_par";
  d_nd.det_jet = true;
  d_nd.eject_chain = true;
  d_nd.eps = 0.01;
  RunResult r_nd = run_partition(slice_hypergraph(hm6, rank, nr, true, 64), d_nd);
  if (!r_nd.ok || !r_nd.balanced || r_nd.cut < 0 || r_nd.cut > 16) r2a = 0;

  // 5b: topo_dedup preserves hash/cut parity with flat baseline
  RunOpts td0 = det;
  td0.node_size = 2;
  td0.topo_agg = false;
  td0.topo_dedup = false;
  RunOpts td1 = td0;
  td1.topo_dedup = true;
  RunResult rtd0 = run_partition(slice_hypergraph(hm, rank, nr, true, 64), td0);
  RunResult rtd1 = run_partition(slice_hypergraph(hm, rank, nr, true, 64), td1);
  if (!rtd0.ok || !rtd1.ok || rtd0.hash != rtd1.hash || rtd0.cut != rtd1.cut) r2b_h = 0;
  if (nr >= 4 && rtd1.inter_node_bytes > rtd0.inter_node_bytes && rtd0.inter_node_bytes > 0)
    r2b_b = 0;

  // 5c: k=64 bitmask fix + 2-bit bitplane kway_vol_polish + topo_map + topo_alpha
  CSR m64x32 = gen_mesh2d(64, 32);
  Hypergraph hm64x32 = build_hypergraph(m64x32);
  DistGraph g64_check = slice_hypergraph(hm64x32, rank, nr, true, 64);
  g64_check.part.resize(g64_check.n);
  for (int v = 0; v < g64_check.n; ++v) g64_check.part[v] = 32 + ((v / 32) % 32);
  int cut64_hi = distributed_connectivity(g64_check, 64);
  int64_t nvol64 = distributed_inter_node_volume(g64_check, 64, 4);
  if (cut64_hi <= 0 || nvol64 <= 0) r2c = 0;
  RunOpts tk = det;
  tk.k = 64;
  tk.eps = 0.10;
  tk.v_fold = 32;
  tk.core = 8;
  tk.node_size = 4;
  tk.kway_vol_polish = true;
  tk.topo_map = true;
  tk.topo_alpha = 4.0;
  RunResult rtk = run_partition(slice_hypergraph(hm64x32, rank, nr, true, 64), tk);
  if (!rtk.ok || rtk.cut <= 0 || rtk.comm_vol <= 0 || rtk.inter_node_soed < 0) r2c = 0;

  // 5d: twin_contract + minhash_chunk on hub-rich graph
  DistGraph gtw = make_hub(200, 40, rank, nr, true, 64);
  RunOpts tw = opt;
  tw.twohop_dist = true;
  tw.hub_chunk = true;
  tw.twin_contract = true;
  tw.minhash_chunk = 4;
  tw.net_dedup = true;
  tw.core = 16;
  tw.v_fold = 16;
  CoarsenInfo twi;
  DistGraph ctw = coarsen_once(gtw, tw, twi);
  if (!twi.shrunk || twi.ncoarse >= 200) r2d = 0;
  RunResult rtw = run_partition(make_hub(200, 40, rank, nr, true, 64), tw);
  if (!rtw.ok || rtw.cut < 0) r2d = 0;
  {
    RunOpts jo = tw;
    jo.jet_oracle = true;
    jo.det_jet = true;
    RunResult rjo1 = run_partition(make_hub(200, 40, rank, nr, true, 64), jo);
    RunResult rjo2 = run_partition(make_hub(200, 40, rank, nr, true, 64), jo);
    if (!rjo1.ok || rjo1.cut < 0 || rjo1.hash != rjo2.hash) r2d = 0;
  }

  // 5e: load_and_slice_mtx exact parity vs legacy load_matrix_market + slice_hypergraph
  int mtx_parity = 1;
  char tmp_mtx[128] = {};
  if (rank == 0) {
    std::snprintf(tmp_mtx, sizeof(tmp_mtx), "/tmp/dist_patoh_selfcheck_%d.mtx", (int)getpid());
  }
  MPI_Bcast(tmp_mtx, (int)sizeof(tmp_mtx), MPI_CHAR, 0, MPI_COMM_WORLD);
  MPI_Comm shm_comm = MPI_COMM_NULL;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
  int shm_rank = 0;
  MPI_Comm_rank(shm_comm, &shm_rank);
  if (shm_rank == 0) {
    if (FILE* f = std::fopen(tmp_mtx, "w")) {
      std::fprintf(f,
                   "%%%%MatrixMarket matrix coordinate pattern symmetric\n"
                   "%% duplicate + hub + unit-net parity test\n"
                   "12 12 14\n"
                   "1 1\n"
                   "2 1\n"
                   "2 1\n"  // intentional duplicate entry
                   "3 1\n"
                   "4 1\n"
                   "5 1\n"
                   "6 1\n"  // col 1 has > hub_cap=4 pins (sharded hub)
                   "7 8\n"
                   "8 9\n"
                   "9 10\n"
                   "10 11\n"
                   "11 12\n"
                   "3 4\n"
                   "5 6\n");
      std::fclose(f);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  {
    CSR legacy_csr = load_matrix_market(tmp_mtx);
    Hypergraph legacy_h = build_hypergraph(legacy_csr);
    DistGraph ref_g = slice_hypergraph(legacy_h, rank, nr, true, 4);
    DistGraph new_g = load_and_slice_mtx(tmp_mtx, rank, nr, true, 4);
    if (ref_g.n != new_g.n || ref_g.nnets != new_g.nnets || ref_g.v0 != new_g.v0 ||
        ref_g.net_size_sharded != new_g.net_size_sharded ||
        ref_g.net_owner16 != new_g.net_owner16 ||
        ref_g.net_owner32 != new_g.net_owner32 ||
        ref_g.unit_net_w != new_g.unit_net_w || ref_g.net_w != new_g.net_w ||
        ref_g.owned_ids != new_g.owned_ids ||
        ref_g.owned_ptr != new_g.owned_ptr || ref_g.owned_data != new_g.owned_data ||
        ref_g.hub_ids != new_g.hub_ids || ref_g.hub_pins != new_g.hub_pins ||
        ref_g.inc_ptr != new_g.inc_ptr || ref_g.inc_data != new_g.inc_data) {
      mtx_parity = 0;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (shm_rank == 0) std::remove(tmp_mtx);

  // 5f) Rectangular general MatrixMarket parity for load_and_slice_mtx_parallel (bipartite hypergraph).
  char tmp_rect[128] = {};
  if (rank == 0) {
    std::snprintf(tmp_rect, sizeof(tmp_rect), "/tmp/dist_patoh_rect_test_%d.mtx", (int)getpid());
  }
  MPI_Bcast(tmp_rect, (int)sizeof(tmp_rect), MPI_CHAR, 0, MPI_COMM_WORLD);
  if (shm_rank == 0) {
    FILE* f = std::fopen(tmp_rect, "w");
    if (f) {
      std::fprintf(f,
                   "%%%%MatrixMarket matrix coordinate pattern general\n"
                   "%% rectangular bipartite test\n"
                   "15 9 20\n"
                   "1 1\n"
                   "2 1\n"
                   "3 1\n"
                   "7 1\n"
                   "11 1\n"
                   "15 1\n"  // net 1 has 6 pins (> hub_cap=4)
                   "2 2\n"
                   "5 2\n"
                   "9 2\n"
                   "4 3\n"
                   "8 3\n"
                   "12 3\n"
                   "14 4\n"
                   "14 4\n"  // duplicate pin
                   "6 4\n"
                   "10 5\n"
                   "13 5\n"
                   "1 7\n"
                   "9 7\n"
                   "15 9\n");  // net 9 is singleton (size 1)
      std::fclose(f);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  {
    CSR legacy_csr = load_matrix_market(tmp_rect);
    Hypergraph legacy_h = build_hypergraph(legacy_csr);
    DistGraph ref_g = slice_hypergraph(legacy_h, rank, nr, true, 4);
    DistGraph par_g = load_and_slice_mtx_parallel(tmp_rect, rank, nr, true, 4);
    if (ref_g.n != par_g.n || ref_g.nnets != par_g.nnets || ref_g.v0 != par_g.v0 ||
        ref_g.net_size_sharded != par_g.net_size_sharded ||
        ref_g.net_owner16 != par_g.net_owner16 ||
        ref_g.net_owner32 != par_g.net_owner32 ||
        ref_g.unit_net_w != par_g.unit_net_w || ref_g.net_w != par_g.net_w ||
        ref_g.owned_ids != par_g.owned_ids ||
        ref_g.owned_ptr != par_g.owned_ptr || ref_g.owned_data != par_g.owned_data ||
        ref_g.hub_ids != par_g.hub_ids || ref_g.hub_pins != par_g.hub_pins ||
        ref_g.inc_ptr != par_g.inc_ptr || ref_g.inc_data != par_g.inc_data) {
      mtx_parity = 0;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (shm_rank == 0) std::remove(tmp_rect);
  MPI_Comm_free(&shm_comm);

  // 5g) Sharded net metadata directory parity (--dist-net-meta 1 vs 0) across coarsening, dedup, deep-mgp, k>2.
  int dir_parity = 1;
  {
    DistGraph gm = make_rmat(10, 6, 42, rank, nr, true, 16, nullptr, MPI_COMM_WORLD);
    RunOpts o0;
    o0.k = 4;
    o0.coarsen = "agg";
    o0.schema = "owner";
    o0.refine = "jet_par";
    o0.net_dedup = true;
    o0.deep_mgp = true;
    o0.louvain_comm = true;
    o0.kway_vol_polish = true;
    o0.compact_stack = true;
    o0.dist_net_meta = false;
    RunOpts o1 = o0;
    o1.dist_net_meta = true;
    RunOpts o2 = o0;
    o2.dist_net_meta = true;
    o2.local_net_ids = true;
    RunResult R0 = run_partition(gm, o0);
    RunResult R1 = run_partition(gm, o1);
    RunResult R2 = run_partition(gm, o2);
    if (!R0.ok || !R1.ok || !R2.ok || R0.cut != R1.cut || R0.hash != R1.hash ||
        R0.comm_vol != R1.comm_vol || R0.cut != R2.cut || R0.hash != R2.hash ||
        R0.comm_vol != R2.comm_vol) {
      dir_parity = 0;
    }
    // Verify auto-detected node_size == 0 produces bit-exact parity with detected node_size.
    RunOpts oa0 = o0;
    oa0.node_size = 0;
    RunOpts oa1 = o0;
    oa1.node_size = detect_local_node_size(MPI_COMM_WORLD);
    oa1.cuda_mpi = 0;
    oa0.cuda_mpi = -1;
    if (resolve_cuda_mpi_mode(MPI_COMM_WORLD, 0, false)) dir_parity = 0;
    RunResult Ra0 = run_partition(gm, oa0);
    RunResult Ra1 = run_partition(gm, oa1);
    if (!Ra0.ok || !Ra1.ok || Ra0.hash != Ra1.hash || Ra0.cut != Ra1.cut) {
      dir_parity = 0;
    }
  }

  // Self-checks for majority dedup, milestone stack stride, Exscan rebalance, p-fanout,
  // GPU arb/contract, local_net_ids, SHP k-way, and RMA count exchange.
  int wave1_ok = 1;
  {
    DistGraph g_d0 = make_rmat(10, 6, 77, rank, nr, true, 16, nullptr, MPI_COMM_WORLD);
    DistGraph g_d1 = g_d0;
    dedup_compact_nets(g_d0, false);
    dedup_compact_nets(g_d1, true);
    int64_t tw0 = 0, tw1 = 0;
    for (int e = 0; e < g_d0.nnets; ++e) tw0 += g_d0.net_wt(e);
    for (int e = 0; e < g_d1.nnets; ++e) tw1 += g_d1.net_wt(e);
    if (g_d0.nnets != g_d1.nnets || tw0 != tw1 || global_pins(g_d0) != global_pins(g_d1)) {
      wave1_ok = 0;
    }

    DistGraph gw = make_rmat(11, 6, 99, rank, nr, true, 16, nullptr, MPI_COMM_WORLD);
    RunOpts ow;
    ow.k = 2;
    ow.eps = 0.05;
    ow.coarsen = "agg";
    ow.schema = "owner";
    ow.cmax_mode = "level";
    ow.refine = "jet_par";
    ow.net_dedup = true;
    ow.compact_stack = true;
    ow.dist_fold = true;
    ow.dist_fold_min_n = 256;
    ow.dist_fold_mode = "ml";
    ow.dedup_majority = true;
    ow.stack_stride = 1.45;
    ow.rebal_exscan = true;
    ow.pfanout = true;
    RunResult Rw2 = run_partition(gw, ow);
    if (!Rw2.ok || !Rw2.balanced || Rw2.cut < 0) wave1_ok = 0;

    // Also test k=4 + k=16 with dist_net_meta, GPU arb/contract, SHP k-way, and RMA counts.
    RunOpts ow4 = ow;
    ow4.k = 4;
    ow4.deep_mgp = true;
    ow4.dist_net_meta = true;
    ow4.gpu_arb = true;
    ow4.gpu_contract = true;
    ow4.gpu_fold_handoff_pins = 20000;
    ow4.shp_kway = true;
    ow4.rma_a2a = 1;
    RunResult Rw4 = run_partition(gw, ow4);
    if (!Rw4.ok || !Rw4.balanced || Rw4.cut < 0) wave1_ok = 0;

    RunOpts ow16 = ow4;
    ow16.k = 16;
    ow16.eps = 0.05;
    RunResult Rw16 = run_partition(gw, ow16);
    if (!Rw16.ok || !Rw16.balanced || Rw16.cut < 0) wave1_ok = 0;
  }

  return reduce_all_min(r2a && r2b_h && r2b_b && r2c && r2d && mtx_parity && dir_parity && wave1_ok);
}

}  // namespace

int mpi_self_check() {
  int rank = 0, nr = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nr);
  int parity = 1, impulse = 1, gain = 1, project = 1, balance = 1, determ = 1, owner = 1;
  int topo_ok = 1, flow_oracle = 1, twohop_ok = 1, nov_ok = 1;

  CSR mesh = gen_mesh2d(4, 5);
  Hypergraph hm = build_hypergraph(mesh);
  RunOpts opt;
  opt.nseeds = 1;
  opt.rounds = 4;
  opt.v_fold = 1000;
  opt.core = 8;
  RunOpts det = opt;
  det.rounds = 2;

  verify_coarsen_owner_and_project(rank, nr, hm, opt, parity, owner, project);
  verify_impulse_gain_balance_determ(rank, nr, hm, opt, det, impulse, gain, balance, determ);
  verify_round1_features(rank, nr, hm, opt, det, topo_ok, flow_oracle, twohop_ok, nov_ok);
  int round2_ok = verify_round2_features(rank, nr, hm, opt, det);

  int ok = parity && impulse && gain && project && balance && determ && owner &&
           topo_ok && flow_oracle && twohop_ok && nov_ok && round2_ok;
  if (rank == 0) {
    std::printf(
        "SELFCHECK ranks=%d parity=%d impulse=%d gain=%d project=%d balance=%d "
        "determinism=%d owner=%d topo_agg=%d flow_oracle=%d twohop=%d novel=%d round2=%d ok=%d\n",
        nr, parity, impulse, gain, project, balance, determ, owner,
        topo_ok, flow_oracle, twohop_ok, nov_ok, round2_ok, ok);
    std::fflush(stdout);
  }
  return ok ? 0 : 1;
}

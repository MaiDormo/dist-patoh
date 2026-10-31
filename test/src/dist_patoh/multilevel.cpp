#include "multilevel.hpp"
#include "bfm.hpp"
#include "comm.hpp"
#include "dist.hpp"
#include "hypergraph.hpp"
#include "init_partition.hpp"
#include "kway_fm.hpp"
#include "lsh_cluster.hpp"
#include "refine_owned.hpp"
#include "init_partition.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>

namespace {

SketchParams dup_sketch_params(const MlParams& mp, uint64_t level_seed) {
  SketchParams sp = mp.sketch;
  sp.seed = mp.sketch.seed + level_seed;
  sp.verify_rest = true;
  if (mp.dup_style == 1) {
    // Permissive (structured): θ≈2/16, verify_min_agree=3.
    sp.theta = 2.0 / 16.0;
    sp.verify_min_agree = 3;
  } else {
    // Strict / softened irregular: θ=0.75, agree rest-2.
    int rest = std::max(1, sp.F - sp.band_r);
    sp.verify_min_agree = std::max(3, rest - 2);
    sp.theta = 0.75;
  }
  return sp;
}

void staged_force_shrink(const Hypergraph& h, Clustering& c, int target,
                         int cmax, const MlParams& mp, CommLog* comm,
                         const Dist& dist, MlStats* stats) {
  if (!mp.force_shrink || c.ncoarse <= target) return;
  int weak = std::max(target, (int)(h.nverts / 1.5));
  if (c.ncoarse <= weak) return;
  int max_stage = mp.force_shrink_max_stage;
  if (max_stage < 1) return;
  bool irregular = mp.graph_class != 1;

  // Stage 1: attach leftover singletons.
  {
    int before = c.ncoarse;
    fallback_match_singletons(h, c, 2 * cmax, comm, dist.hub_pin_cap);
    if (stats) stats->merges_fallback += std::max(0, before - c.ncoarse);
  }
  if (c.ncoarse <= weak || max_stage < 2) return;

  // Stage 2: stall-match if irregular OR still above 2× target.
  if (irregular || c.ncoarse > 2 * target) {
    int before = c.ncoarse;
    match_clusters_at_stall(h, c, 2 * cmax, target, 4, comm);
    if (stats) stats->merges_stall += std::max(0, before - c.ncoarse);
  }
  if (c.ncoarse <= weak || max_stage < 3) return;

  // Stage 3: irregular only — another stall-match pass with 2× cmax.
  if (!irregular) return;
  {
    int before = c.ncoarse;
    match_clusters_at_stall(h, c, 4 * cmax, target, 4, comm);
    if (stats) stats->merges_stall += std::max(0, before - c.ncoarse);
  }
}

// One coarsening level: LSH primary, netmatch, or two-stage locality-first + staged shrink.
Clustering coarsen_one_level(const Hypergraph& h, int target, int cmax,
                             const MlParams& mp, CommLog* comm,
                             const Dist& dist, ColumnModel& col,
                             uint64_t level_seed, MlStats* stats) {
  Clustering c;
  if (mp.coarsen_mode == 2) {
    // Stage A: Intra-node LSH duplicate / near-twin collapse.
    const Hypergraph* work = &h;
    const Dist* work_dist = &dist;
    Hypergraph contracted;
    Dist contracted_dist;
    Clustering dup;
    bool have_dup = false;
    if (mp.duplicate_prepass) {
      SketchParams sp = dup_sketch_params(mp, level_seed);
      Sketches s = compute_sketches(h, sp);
      // Stage A runs strictly within each node's NVLink domain: 0 fabric bytes.
      dup = lsh_cluster_level(h, s, sp, cmax, &dist, /*intra_node_only=*/true);
      if (dup.ncoarse < h.nverts && dup.ncoarse > 0) {
        contracted = contract_hypergraph(h, dup, comm, &dist);
        contracted_dist = contract_dist(h, dist, dup, contracted, comm);
        work = &contracted;
        work_dist = &contracted_dist;
        have_dup = true;
      }
    }
    int before_nm = work->nverts;
    Clustering nm = net_match_handshake_level(*work, cmax, comm, work_dist,
                                              mp.nvlink_boost, work_dist->hub_pin_cap);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    if (have_dup)
      c = compose_clustering(dup, nm);
    else
      c = std::move(nm);
    staged_force_shrink(h, c, target, cmax, mp, comm, dist, stats);
    return c;
  }
  if (mp.coarsen_mode == 1) {
    col.reduce_level(h.nverts);
    const Hypergraph* work = &h;
    Hypergraph contracted;
    Clustering dup;
    bool have_dup = false;
    if (mp.duplicate_prepass) {
      SketchParams sp = dup_sketch_params(mp, level_seed);
      Sketches s = compute_sketches(h, sp);
      int nb = std::max(1, std::min(sp.bands, sp.F / std::max(1, sp.band_r)));
      if (comm)
        comm->log_shuffle((int64_t)h.nverts * sp.F * 4 * nb,
                          (int64_t)h.nverts * nb);
      dup = lsh_cluster_level(h, s, sp, cmax);
      if (dup.ncoarse < h.nverts && dup.ncoarse > 0) {
        contracted = contract_hypergraph(h, dup, comm, &dist);
        work = &contracted;
        have_dup = true;
      }
    }
    int before_nm = work->nverts;
    Clustering nm =
        net_match_cluster_level(*work, cmax, comm, dist.hub_pin_cap);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    if (have_dup)
      c = compose_clustering(dup, nm);
    else
      c = std::move(nm);
    staged_force_shrink(h, c, target, cmax, mp, comm, dist, stats);
    return c;
  }

  // LSH primary (+ optional netmatch if first shrink weak).
  SketchParams sp = mp.sketch;
  sp.seed = mp.sketch.seed + level_seed;
  if (mp.duplicate_prepass && mp.dup_style == 1) {
    // Structured adaptive uses permissive LSH thresholds on the primary pass.
    sp.theta = 2.0 / 16.0;
    sp.verify_rest = true;
    sp.verify_min_agree = 3;
  }
  Sketches s = compute_sketches(h, sp);
  col.reduce_level(h.nverts);
  int nb = std::max(1, std::min(sp.bands, sp.F / std::max(1, sp.band_r)));
  if (comm)
    comm->log_shuffle((int64_t)h.nverts * sp.F * 4 * nb,
                      (int64_t)h.nverts * nb);
  int cmax_l = cmax;
  c = lsh_cluster_level(h, s, sp, cmax_l);
  for (int attempt = 0; attempt < mp.cap_retries &&
                         2 * h.nverts < 3 * c.ncoarse && c.ncoarse > target;
       ++attempt) {
    cmax_l *= 2;
    c = lsh_cluster_level(h, s, sp, cmax_l);
  }
  int weak = std::max(target, (int)(h.nverts / 1.5));
  if (mp.netmatch_if_weak && c.ncoarse > weak) {
    Hypergraph mid = contract_hypergraph(h, c, comm);
    int before_nm = mid.nverts;
    Clustering nm =
        net_match_cluster_level(mid, cmax_l, comm, dist.hub_pin_cap);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    c = compose_clustering(c, nm);
  }
  if (mp.force_shrink) {
    staged_force_shrink(h, c, target, cmax_l, mp, comm, dist, stats);
  } else {
    // Legacy v1 gated fallbacks when force_shrink is off.
    if (2 * h.nverts < 3 * c.ncoarse && h.nverts > 2 * target) {
      int before = c.ncoarse;
      fallback_match_singletons(h, c, 2 * cmax_l, comm, dist.hub_pin_cap);
      if (stats) stats->merges_fallback += std::max(0, before - c.ncoarse);
    }
    if (mp.pair_isolated && c.ncoarse > target &&
        2 * h.nverts < 3 * c.ncoarse) {
      for (int r = 0; r < 8 && c.ncoarse > target; ++r)
        if (!pair_isolated_clusters(h, c, 2 * cmax_l, target, comm)) break;
    }
    if (mp.stall_match && 2 * h.nverts < 3 * c.ncoarse && c.ncoarse > target) {
      int before = c.ncoarse;
      match_clusters_at_stall(h, c, 2 * cmax_l, target, 8, comm);
      if (stats) stats->merges_stall += std::max(0, before - c.ncoarse);
    }
  }
  return c;
}

}  // namespace

void probe_apply_preset(const Hypergraph& h0, MlParams& mp, MlStats* stats) {
  double avg_deg =
      h0.nverts > 0 ? (double)h0.e_pins.size() / (double)h0.nverts : 0.0;
  // One sketch + strict-ish LSH: fraction merged by near-dup.
  SketchParams sp = mp.sketch;
  sp.theta = 0.85;
  sp.verify_rest = true;
  int rest = std::max(1, sp.F - sp.band_r);
  sp.verify_min_agree = std::max(3, rest - 1);
  Sketches s = compute_sketches(h0, sp);
  int cmax_probe = std::max(2, mp.c_max);
  Clustering probe = lsh_cluster_level(h0, s, sp, cmax_probe);
  double dup_rate =
      h0.nverts > 0 ? 1.0 - (double)probe.ncoarse / (double)h0.nverts : 0.0;
  int gclass =
      (dup_rate >= 0.15 || (avg_deg >= 20.0 && dup_rate >= 0.05)) ? 1 : 0;
  mp.graph_class = gclass;
  if (stats) {
    stats->avg_deg = avg_deg;
    stats->dup_rate = dup_rate;
    stats->graph_class = gclass;
  }
  if (!mp.adaptive || mp.lock_preset || mp.coarsen_mode == 2) return;

  if (gclass == 1) {
    // Structured (consph-like): LSH primary + stage-1 force-shrink only.
    // Permissive θ / netmatch-if-weak / stage≥2 all pushed cut past v1+2%;
    // stage-1 + default LSH lands at ~5530 (≤5422×1.02).
    mp.coarsen_mode = 0;
    mp.duplicate_prepass = false;
    mp.dup_style = 0;
    mp.force_shrink = true;
    mp.force_shrink_max_stage = 1;
    mp.stall_frac = 0.98;
    mp.cap_alpha = 0.7;
    mp.frontier_cap = 0;
    mp.jet_rerank = false;
    mp.netmatch_if_weak = false;
  } else {
    // Irregular (rmat-like): netmatch + full staged shrink.
    // frontier_cap=2048 + jet_rerank destroyed refine (rmat 3764 vs 449);
    // knobs remain CLI-overridable for ablations.
    mp.coarsen_mode = 1;
    mp.duplicate_prepass = true;
    mp.dup_style = 0;
    mp.force_shrink = true;
    mp.force_shrink_max_stage = 3;
    mp.stall_frac = 0.95;
    mp.cap_alpha = 0.8;
    mp.frontier_cap = 0;
    mp.jet_rerank = false;
    mp.netmatch_if_weak = false;
  }
}

BisectResult multilevel_bisect_dist(Hypergraph h0, double eps,
                                    const MlParams& mp_in, CommLog* comm,
                                    MlStats* stats) {
  MlParams mp = mp_in;
  if (mp.adaptive || stats)
    probe_apply_preset(h0, mp, stats);
  // jet_rerank forces conditional re-rank path (jet_mode==1).
  int jet_mode = mp.jet_rerank ? 1 : mp.jet_mode;

  bool timing = getenv("DIST_PATOH_TIME") != nullptr;
  auto now = [] {
    using c = std::chrono::steady_clock;
    return std::chrono::duration<double>(c::now().time_since_epoch()).count();
  };
  double frac = mp.coarsen_frac;
  if (!(frac >= 0.0 && frac <= 1.0)) frac = 0.0;  // rejects NaN/inf
  const int target =
      std::max(mp.coarsen_to, (int)(frac * (double)h0.nverts));
  // coarsen
  std::vector<Hypergraph> hier;
  std::vector<Dist> dist_hier;
  std::vector<Clustering> clus;
  hier.push_back(h0);
  if (comm) comm->px = mp.px;
  set_scan_feasible(mp.scan_feasible);
  // DIST is built once and reused by every level (tab:comm, row 1).
  Dist dist = distribute_1d(h0, mp.nemu_gpus, comm, -1, -1, mp.nodes);
  if (stats) {
    stats->n_hub_v = dist.n_hub_v;
    stats->n_hub_e = dist.n_hub_e;
  }
  dist_hier.push_back(dist);
  ColumnModel col{comm};
  while ((int)hier.back().nverts > target) {
    double t0 = timing ? now() : 0;
    int cmax = effective_cmax(hier.back(), target, mp.c_max, eps, /*k=*/2,
                              mp.cap_alpha);
    uint64_t level_seed =
        (uint64_t)(hier.size() * 0x9e3779b97f4a7c15ull);
    Clustering c =
        coarsen_one_level(hier.back(), target, cmax, mp, comm, dist_hier.back(), col,
                          level_seed, stats);
    double t1 = timing ? now() : 0;
    if (stats)
      stats->last_shrink =
          (double)c.ncoarse / (double)hier.back().nverts;
    if (c.ncoarse >= hier.back().nverts) break;  // stalled: stop
    double sf = mp.stall_frac;
    if (!(sf > 0.0 && sf <= 1.0)) sf = 0.95;
    if ((double)c.ncoarse >= sf * (double)hier.back().nverts) break;
    Hypergraph g = contract_hypergraph(hier.back(), c, comm, &dist_hier.back());
    Dist next_d = contract_dist(hier.back(), dist_hier.back(), c, g, comm);
    double t2 = timing ? now() : 0;
    if (timing)
      fprintf(stderr, "[lv] n=%d->%d coarsen=%.0fms contract=%.0fms cmax=%d\n",
              hier.back().nverts, c.ncoarse, (t1 - t0) * 1e3, (t2 - t1) * 1e3,
              cmax);
    clus.push_back(std::move(c));
    hier.push_back(std::move(g));
    dist_hier.push_back(std::move(next_d));
  }
  if (stats) {
    stats->coarsest_n = hier.back().nverts;
    stats->target = target;
    stats->init_n = hier.back().nverts;
  }
  // init on coarsest
  double ti0 = timing ? now() : 0;
  BisectResult r =
      init_partition_dist(hier.back(), eps, mp.nseeds, comm);
  double ti1 = timing ? now() : 0;
  if (stats) stats->init_cut = r.cut;
  if (timing)
    fprintf(stderr,
            "[init] n=%d nets=%d pins=%zu seeds=%d %.0fms cut=%d\n",
            hier.back().nverts, hier.back().nnets, hier.back().e_pins.size(),
            mp.nseeds, (ti1 - ti0) * 1e3, r.cut);
  hier.back().part = r.part;
  recompute_sigma(hier.back());
  // uncoarsen: project (cut unchanged) + Distributed-BFM
  for (int l = (int)hier.size() - 2; l >= 0; --l) {
    const Clustering& c = clus[l];
    for (int v = 0; v < hier[l].nverts; ++v)
      hier[l].part[v] = hier[l + 1].part[c.fine2coarse[v]];
    recompute_sigma(hier[l]);
    // Windowing: project every level, refine every refine_stride levels.
    // The finest level (l == 0) always refines so the returned cut is local.
    if (mp.refine_stride > 1 && l != 0 && (l % mp.refine_stride) != 0) {
      if (timing)
        fprintf(stderr, "[bfm] lv=%d n=%d skipped (stride %d)\n", l,
                hier[l].nverts, mp.refine_stride);
      continue;
    }
    double tb0 = timing ? now() : 0;
    BfmStats st;
    if (mp.owned_gpus > 0) {
      OwnedStats os =
          owned_refine_bisection(hier[l], eps, mp.maxrounds, mp.owned_gpus);
      st.rounds = os.rounds;
      st.moved = os.moved;
      st.sizes.push_back(os.proposed);
      st.depths.push_back(os.moved);
      if (stats) {
        stats->owned_gpus_used = os.gpus;
        stats->owned_mismatches += os.mismatches;
        if (os.resident_bytes > stats->owned_resident_bytes)
          stats->owned_resident_bytes = os.resident_bytes;
        stats->owned_cross_bytes += os.cross_bytes;
      }
    } else {
      st = distributed_bfm(hier[l], eps, mp.phi, mp.maxrounds, mp.nemu_gpus, comm,
                           mp.gain_floor, jet_mode, mp.jet_keepbest, mp.jet_patience,
                           mp.afterburner_keep, mp.frontier_cap, &dist_hier[l]);
    }
    if (stats) {
      stats->levels++;
      stats->bfm_rounds += st.rounds;
      stats->moved += st.moved;
      for (size_t i = 0; i < st.sizes.size(); ++i) {
        stats->sizes.push_back(st.sizes[i]);
        stats->proposed += st.sizes[i];
        stats->depths.push_back(i < st.depths.size() ? st.depths[i] : 0);
      }
    }
    if (timing)
      fprintf(stderr, "[bfm] lv=%d n=%d rounds=%d moved=%d %.0fms\n", l,
              hier[l].nverts, st.rounds, st.moved, (now() - tb0) * 1e3);
  }
  BisectResult out;
  out.part = hier[0].part;
  out.cut = cut_size(hier[0]);
  int w0, w1;
  hier[0].part_weights(w0, w1);
  double avg = hier[0].total_weight() / 2.0;
  out.imbalance = avg > 0.0 ? std::max(w0, w1) / avg - 1.0 : 0.0;
  out.balanced = balanced_parts(w0, w1, hier[0].total_weight(), eps);
  if (stats && stats->init_cut >= 0)
    stats->refine_drop = stats->init_cut - out.cut;
  if (comm) comm->log_ctrl((int64_t)hier[0].nverts * 4);  // final gather of Pi
  return out;
}

std::pair<Hypergraph, Hypergraph> split_for_recursion(const Hypergraph& h,
                                                      RecurObjective obj) {
  // group vertices per part, remap ids
  std::vector<int> id0(h.nverts, -1), id1(h.nverts, -1);
  int n0 = 0, n1 = 0;
  for (int v = 0; v < h.nverts; ++v)
    (h.part[v] == 0 ? id0[v] = n0++ : id1[v] = n1++);
  Hypergraph g[2];
  g[0].nverts = n0;
  g[1].nverts = n1;
  g[0].v_w.assign(n0, 0);
  g[1].v_w.assign(n1, 0);
  for (int v = 0; v < h.nverts; ++v)
    (h.part[v] == 0 ? g[0].v_w[id0[v]] = h.v_w[v]
                    : g[1].v_w[id1[v]] = h.v_w[v]);
  for (int side = 0; side < 2; ++side) {
    std::vector<std::vector<int>> pins;
    std::vector<int> ew;
    for (int e = 0; e < h.nnets; ++e) {
      int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
      if (obj == RecurObjective::CutNet && s0 > 0 && s1 > 0)
        continue;  // already cut: free to re-cut
      std::vector<int> p[2];
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        if (h.part[v] == 0)
          p[0].push_back(id0[v]);
        else
          p[1].push_back(id1[v]);
      }
      if ((int)p[side].size() <= 1) continue;  // size-1 pieces never re-cut
      std::sort(p[side].begin(), p[side].end());
      pins.push_back(std::move(p[side]));
      ew.push_back(h.e_w[e]);
    }
    g[side].nnets = (int)pins.size();
    g[side].e_w = std::move(ew);
    g[side].e_ptr.assign(g[side].nnets + 1, 0);
    for (int e = 0; e < g[side].nnets; ++e)
      g[side].e_ptr[e + 1] = (int)pins[e].size();
    for (int e = 0; e < g[side].nnets; ++e) g[side].e_ptr[e + 1] += g[side].e_ptr[e];
    g[side].e_pins.assign(g[side].e_ptr[g[side].nnets], -1);
    for (int e = 0; e < g[side].nnets; ++e)
      for (size_t i = 0; i < pins[e].size(); ++i)
        g[side].e_pins[g[side].e_ptr[e] + i] = pins[e][i];
    int nv = g[side].nverts;
    g[side].v_ptr.assign(nv + 1, 0);
    for (int v : g[side].e_pins) g[side].v_ptr[v + 1]++;
    for (int v = 0; v < nv; ++v) g[side].v_ptr[v + 1] += g[side].v_ptr[v];
    g[side].v_nets.assign(g[side].e_pins.size(), -1);
    std::vector<int> fill = g[side].v_ptr;
    for (int e = 0; e < g[side].nnets; ++e)
      for (int t = g[side].e_ptr[e]; t < g[side].e_ptr[e + 1]; ++t)
        g[side].v_nets[fill[g[side].e_pins[t]]++] = e;
    g[side].part.assign(nv, 0);
    recompute_sigma(g[side]);
  }
  return {g[0], g[1]};
}

std::vector<int> direct_kway_dist(const Hypergraph& h, int k, double eps,
                                  const MlParams& mp_in, CommLog* comm,
                                  RecurObjective obj, MlStats* stats) {
  if (k <= 1 || h.nverts == 0) return std::vector<int>(h.nverts, 0);
  if (k == 2) {
    BisectResult b = multilevel_bisect_dist(h, eps, mp_in, comm, stats);
    return b.part;
  }
  MlParams mp = mp_in;
  if (mp.adaptive || stats) probe_apply_preset(h, mp, stats);
  bool timing = getenv("DIST_PATOH_TIME") != nullptr;
  auto now = [] {
    using c = std::chrono::steady_clock;
    return std::chrono::duration<double>(c::now().time_since_epoch()).count();
  };
  // The k-way path keeps the deeper (absolute) target: its recursive seed
  // already supplies the extra search, so a shallower hierarchy only costs
  // time (measured: consph k=8 conn 24653 -> 24731, time 919 -> 666 ms).
  const int target = mp.coarsen_to;
  // Coarsen once (same dynamic-cap + multi-band + fallback machinery).
  std::vector<Hypergraph> hier;
  std::vector<Dist> dist_hier;
  std::vector<Clustering> clus;
  hier.push_back(h);
  if (comm) comm->px = mp.px;
  set_scan_feasible(mp.scan_feasible);
  Dist dist = distribute_1d(h, mp.nemu_gpus, comm, -1, -1, mp.nodes);
  if (stats) {
    stats->n_hub_v = dist.n_hub_v;
    stats->n_hub_e = dist.n_hub_e;
  }
  dist_hier.push_back(dist);
  ColumnModel col{comm};
  while ((int)hier.back().nverts > target) {
    int cmax = effective_cmax(hier.back(), target, mp.c_max, eps, k,
                              mp.cap_alpha);
    uint64_t level_seed =
        (uint64_t)(hier.size() * 0x9e3779b97f4a7c15ull);
    Clustering c =
        coarsen_one_level(hier.back(), target, cmax, mp, comm, dist_hier.back(), col,
                          level_seed, stats);
    if (c.ncoarse >= hier.back().nverts) break;
    double sf = mp.stall_frac;
    if (!(sf > 0.0 && sf <= 1.0)) sf = 0.95;
    if ((double)c.ncoarse >= sf * (double)hier.back().nverts) break;
    Hypergraph g = contract_hypergraph(hier.back(), c, comm, &dist_hier.back());
    Dist next_d = contract_dist(hier.back(), dist_hier.back(), c, g, comm);
    clus.push_back(std::move(c));
    hier.push_back(std::move(g));
    dist_hier.push_back(std::move(next_d));
  }
  if (stats) {
    stats->coarsest_n = hier.back().nverts;
    stats->target = target;
    stats->init_n = hier.back().nverts;
  }
  // Init k-way on tiny Hm: recursive-bisection init (good cut, cheap on Hm)
  // + kway_refine (good balance). Random balanced init destroys structure on
  // meshes (consph k=8: conn 46756 vs 26681); recursion finds separators.
  Hypergraph hm = hier.back();
  std::vector<int> best_lab;
  {
    // The seed inherits the parent's absolute target.  This is a guard, not
    // an active path today (the k-way target ignores coarsen_frac), but it
    // keeps the seed consistent if the k-way target is ever made fractional.
    MlParams seed_mp = mp;
    seed_mp.coarsen_to = target;
    seed_mp.coarsen_frac = 0.0;
    // Local recursion on Hm only (original V-cycle logic, no direct delegate).
    std::function<std::vector<int>(const Hypergraph&, int)> rb =
        [&](const Hypergraph& hh, int kk) -> std::vector<int> {
      if (kk <= 1 || hh.nverts == 0) return std::vector<int>(hh.nverts, 0);
      if (kk == 2) {
        BisectResult bb = multilevel_bisect_dist(hh, eps, seed_mp, nullptr);
        return bb.part;
      }
      int LL = 1;
      while ((1 << LL) < kk) LL++;
      double es = std::pow(1.0 + eps, 1.0 / LL) - 1.0;
      BisectResult bb = multilevel_bisect_dist(hh, es, seed_mp, nullptr);
      Hypergraph hc = hh;
      hc.part = bb.part;
      recompute_sigma(hc);
      auto halves = split_for_recursion(hc, obj);
      int k0 = kk / 2, k1 = kk - k0;
      std::vector<int> p0 = rb(halves.first, k0);
      std::vector<int> p1 = rb(halves.second, k1);
      std::vector<int> id0(hh.nverts, -1), id1(hh.nverts, -1);
      int n0 = 0, n1 = 0;
      for (int v = 0; v < hh.nverts; ++v)
        (hc.part[v] == 0 ? id0[v] = n0++ : id1[v] = n1++);
      std::vector<int> out(hh.nverts, 0);
      for (int v = 0; v < hh.nverts; ++v)
        out[v] = (hc.part[v] == 0) ? p0[id0[v]] : k0 + p1[id1[v]];
      return out;
    };
    best_lab = rb(hm, k);
    KWayState ks0 = kway_from_topology(hm, best_lab, k);
    if (mp.owned_gpus > 0) {
      OwnedStats os = owned_refine(ks0, eps, 5, mp.owned_gpus);
      if (stats) {
        stats->owned_gpus_used = os.gpus;
        stats->owned_mismatches += os.mismatches;
        stats->owned_cross_bytes += os.cross_bytes;
      }
    } else {
      kway_refine(ks0, eps, mp.phi, 5, mp.nemu_gpus, nullptr, mp.gain_floor,
                  &dist_hier.back());
    }
    best_lab = ks0.part;
  }
  if (stats) {
    stats->coarsest_n = hm.nverts;
    stats->target = target;
  }
  if (comm) {
    comm->log_init(2 * 8);
    comm->log_init((int64_t)hm.nverts * 4);
  }
  std::vector<int> cur = best_lab;
  // Uncoarsen: project + kway_refine at EVERY level (coarse moves fix early
  // mistakes while clusters still move as units).
  for (int l = (int)hier.size() - 2; l >= 0; --l) {
    const Clustering& c = clus[l];
    std::vector<int> fine(hier[l].nverts);
    for (int v = 0; v < hier[l].nverts; ++v) fine[v] = cur[c.fine2coarse[v]];
    KWayState ks = kway_from_topology(hier[l], fine, k);
    if (mp.refine_stride > 1 && l != 0 && (l % mp.refine_stride) != 0) {
      if (timing)
        fprintf(stderr, "[kway] lv=%d n=%d skipped (stride %d)\n", l,
                hier[l].nverts, mp.refine_stride);
      cur = ks.part;
      continue;
    }
    double tb0 = timing ? now() : 0;
    KWayStats kst;
    if (mp.owned_gpus > 0) {
      OwnedStats os = owned_refine(ks, eps, mp.maxrounds, mp.owned_gpus);
      kst.rounds = os.rounds;
      kst.moved = os.moved;
      kst.sizes.push_back(os.proposed);
      kst.depths.push_back(os.moved);
      if (stats) {
        stats->owned_gpus_used = os.gpus;
        stats->owned_mismatches += os.mismatches;
        if (os.resident_bytes > stats->owned_resident_bytes)
          stats->owned_resident_bytes = os.resident_bytes;
        stats->owned_cross_bytes += os.cross_bytes;
      }
    } else {
      kst = kway_refine(ks, eps, mp.phi, mp.maxrounds, mp.nemu_gpus, comm,
                        mp.gain_floor, &dist_hier[l]);
    }
    if (stats) {
      stats->levels++;
      stats->bfm_rounds += kst.rounds;
      stats->moved += kst.moved;
      for (size_t i = 0; i < kst.sizes.size(); ++i) {
        stats->sizes.push_back(kst.sizes[i]);
        stats->proposed += kst.sizes[i];
        stats->depths.push_back(i < kst.depths.size() ? kst.depths[i] : 0);
      }
    }
    if (timing)
      fprintf(stderr, "[kway] lv=%d n=%d cut=%d %.0fms\n", l, hier[l].nverts,
              kway_cut(ks), (now() - tb0) * 1e3);
    cur = ks.part;
  }
  if (comm) comm->log_ctrl((int64_t)cur.size() * 4);  // final gather of Pi
  return cur;
}

std::vector<int> recursive_bisect_dist(const Hypergraph& h, int k, double eps,
                                       const MlParams& mp, CommLog* comm,
                                       RecurObjective obj, MlStats* stats) {
  if (k <= 1 || h.nverts == 0) return std::vector<int>(h.nverts, 0);
  // Bisection: no recursion, no split, no remap.
  if (k == 2) return multilevel_bisect_dist(h, eps, mp, comm, stats).part;
  // k > 2: one coarsening hierarchy, k-way init on Hm, kway_refine at every
  // level. Fixes compounded imbalance of 7 separate V-cycles (7/10 matrices
  // violated the budget at k=8) and lets coarse clusters move directly among
  // all k parts.
  return direct_kway_dist(h, k, eps, mp, comm, obj, stats);
}

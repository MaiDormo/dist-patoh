#include "serial/multilevel.hpp"
#include "serial/bfm.hpp"
#include "serial/comm.hpp"
#include "serial/dist.hpp"
#include "serial/experiments.hpp"
#include "serial/hypergraph.hpp"
#include "serial/init_partition.hpp"
#include "serial/kway_fm.hpp"
#include "serial/lsh_cluster.hpp"
#include "serial/refine_flow.hpp"
#include "serial/refine_jet_ref.hpp"
#include "prototypes/refine_owned.hpp"
#include "prototypes/refine_resident.hpp"
#include "serial/init_partition.hpp"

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

double wall_sec() {
  using c = std::chrono::steady_clock;
  return std::chrono::duration<double>(c::now().time_since_epoch()).count();
}

// Net-size snapshot and sub-step times for one coarsen_one_level call.
// largest_net / sumsq / hub_nets describe the hypergraph entering the level.
struct CoarsenStep {
  double sketch_ms = 0;
  double lsh_ms = 0;
  double netmatch_ms = 0;
  double shrink_ms = 0;
  double dup_contract_ms = 0;
  int largest_net = 0;
  int64_t sumsq = 0;
  int hub_nets = 0;
  int hub_thr = 0;
  int nnets = 0;
};

void fill_net_profile(const Hypergraph& h, const Dist& dist, CoarsenStep* step) {
  if (!step) return;
  int thr = dist.hub_size > 0 ? dist.hub_size : 64;
  step->hub_thr = thr;
  step->nnets = h.nnets;
  int largest = 0;
  int64_t sumsq = 0;
  int hubs = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int sz = h.e_ptr[e + 1] - h.e_ptr[e];
    if (sz > largest) largest = sz;
    sumsq += (int64_t)sz * (int64_t)sz;
    if (sz >= thr) hubs++;
  }
  step->largest_net = largest;
  step->sumsq = sumsq;
  step->hub_nets = hubs;
}

void add_step(MlStats* stats, double MlStats::* acc, CoarsenStep* step,
              double CoarsenStep::* part, double t0) {
  double ms = (wall_sec() - t0) * 1e3;
  if (stats) stats->*acc += ms;
  if (step) step->*part += ms;
}

void log_coarsen_level(int lv, int n_before, int n_after, int stalled,
                       const CoarsenStep& step, double contract_ms, int cmax) {
#ifdef DIST_BENCHMARK
  (void)lv;
  (void)n_before;
  (void)n_after;
  (void)stalled;
  (void)step;
  (void)contract_ms;
  (void)cmax;
#else
  fprintf(stderr,
          "[coarsen] lv=%d n=%d n_after=%d stalled=%d nets=%d largest_net=%d "
          "sumsq=%lld hub_nets=%d hub_thr=%d sketch_ms=%.1f lsh_ms=%.1f "
          "netmatch_ms=%.1f shrink_ms=%.1f dup_contract_ms=%.1f "
          "contract_ms=%.1f cmax=%d\n",
          lv, n_before, n_after, stalled, step.nnets, step.largest_net,
          (long long)step.sumsq, step.hub_nets, step.hub_thr, step.sketch_ms,
          step.lsh_ms, step.netmatch_ms, step.shrink_ms, step.dup_contract_ms,
          contract_ms, cmax);
  fflush(stderr);
#endif
}

Clustering coarsen_one_level(const Hypergraph& h, int target, int cmax,
                             const MlParams& mp, CommLog* comm,
                             const Dist& dist, ColumnModel& col,
                             uint64_t level_seed, MlStats* stats,
                             CoarsenStep* step);

// Returns false when the level stalled and the hierarchy was left unchanged.
// domain / next_domain / peel are inert unless the caller opted in, so the
// historical call (null, null, false) is the previous function.
bool coarsen_and_contract(std::vector<Hypergraph>& hier,
                          std::vector<Dist>& dist_hier,
                          std::vector<Clustering>& clus, ColumnModel& col,
                          int target, int cmax, const MlParams& mp,
                          CommLog* comm, MlStats* stats,
                          const std::vector<int>* domain,
                          std::vector<int>* next_domain, bool peel) {
  CoarsenStep step;
  const int n_before = hier.back().nverts;
  const int lv = (int)hier.size();
  const Hypergraph& parent = hier.back();
  const int parent_nnets = parent.nnets;
  const long long parent_pins = (long long)parent.e_pins.size();
  ActiveSplit split;
  const Hypergraph* work = &parent;
  bool peeled = false;
  if (peel) {
    split = split_isolates(parent);
    if (!split.old_of.empty() && (int)split.old_of.size() < parent.nverts) {
      work = &split.active;
      peeled = true;
    }
  }
  std::vector<int> active_domain;
  if (domain && (int)domain->size() == n_before) {
    int64_t pins = 0, cross = 0;
    domain_cross_pins(parent, *domain, pins, cross);
    std::fprintf(stderr, "[domain] lv=%d pins=%lld cross_pins=%lld\n", lv,
                 (long long)pins, (long long)cross);
    // Clustering runs on the active graph. After isolates are removed its
    // vertex ids are not the parent's, so the domain array has to be
    // remapped or merges are rejected against the wrong vertices.
    const int* dom_ptr = domain->data();
    int dom_n = n_before;
    if (peeled) {
      active_domain.resize(split.old_of.size());
      for (int i = 0; i < (int)split.old_of.size(); ++i) {
        int old = split.old_of[i];
        active_domain[i] =
            (old >= 0 && old < n_before) ? (*domain)[old] : 0;
      }
      dom_ptr = active_domain.data();
      dom_n = (int)active_domain.size();
    }
    experiment_bind_domain(dom_ptr, dom_n, lv - 1, mp.local_levels);
  } else {
    experiment_unbind_domain();
  }
  double t0 = wall_sec();
  uint64_t level_seed = (uint64_t)(hier.size() * 0x9e3779b97f4a7c15ull);
  Clustering c =
      coarsen_one_level(*work, target, cmax, mp, comm, dist_hier.back(), col,
                        level_seed, stats, &step);
  experiment_unbind_domain();
  if (domain) {
    int64_t rejected = 0, accepted = 0;
    experiment_merge_counts(rejected, accepted);
    std::fprintf(stderr, "[domain] lv=%d cross_rejected=%lld cross_accepted=%lld\n",
                 lv, (long long)rejected, (long long)accepted);
  }
  double coarsen_ms = (wall_sec() - t0) * 1e3;
  Clustering stored = c;
  if (peeled) {
    stored.ncoarse = c.ncoarse;
    stored.fine2coarse.assign(n_before, -1);
    for (int i = 0; i < (int)split.old_of.size() && i < (int)c.fine2coarse.size();
         ++i)
      stored.fine2coarse[split.old_of[i]] = c.fine2coarse[i];
  }
  if (stats) {
    stats->ms_coarsen += coarsen_ms;
    stats->last_shrink =
        n_before > 0 ? (double)stored.ncoarse / (double)n_before : 0.0;
  }
  const int n_after = stored.ncoarse;
  bool stalled = n_after >= n_before || n_after <= 0;
  double sf = mp.stall_frac;
  if (!(sf > 0.0 && sf <= 1.0)) sf = 0.95;
  if (!stalled && (double)n_after >= sf * (double)n_before) stalled = true;
  // --star 2 pairs vertices that have no net of size >= 2 on every level.
  // Those clusters sit in the hierarchy, but they must not keep the connected
  // part from coarsening, so the stall ratio counts only vertices that do
  // have such a net.
  int star_level = 0;
  if (const char* e = std::getenv("DIST_PATOH_REF_STAR")) star_level = std::atoi(e);
  if (star_level >= 2) {
    const int nc = std::max(0, stored.ncoarse);
    std::vector<char> seen(nc, 0);
    int n_act = 0, nc_act = 0;
    for (int v = 0; v < parent.nverts; ++v) {
      bool act = false;
      for (int t = parent.v_ptr[v]; t < parent.v_ptr[v + 1]; ++t) {
        if (parent.net_size(parent.v_nets[t]) >= 2) {
          act = true;
          break;
        }
      }
      if (!act) continue;
      int cv = v < (int)stored.fine2coarse.size() ? stored.fine2coarse[v] : -1;
      if (cv < 0 || cv >= nc) continue;
      ++n_act;
      if (!seen[cv]) {
        seen[cv] = 1;
        ++nc_act;
      }
    }
    if (n_act > 0)
      stalled = nc_act <= 0 || (double)nc_act >= sf * (double)n_act;
  }
  double contract_ms = 0.0;
  if (!stalled) {
    double tc = wall_sec();
    Hypergraph g = peeled ? contract_hypergraph(*work, c, comm, nullptr)
                          : contract_hypergraph(parent, c, comm, &dist_hier.back());
    Dist next = peeled ? distribute_1d(g, mp.nemu_gpus, comm, -1, -1, mp.nodes)
                       : contract_dist(parent, dist_hier.back(), c, g, comm);
    contract_ms = (wall_sec() - tc) * 1e3;
    if (stats) stats->ms_contract += contract_ms;
    if (next_domain && domain && (int)domain->size() == n_before) {
      next_domain->assign(stored.ncoarse, 0);
      std::vector<char> set(stored.ncoarse, 0);
      for (int v = 0; v < n_before; ++v) {
        int cv = stored.fine2coarse[v];
        if (cv < 0 || cv >= stored.ncoarse || set[cv]) continue;
        (*next_domain)[cv] = (*domain)[v];
        set[cv] = 1;
      }
    }
    clus.push_back(std::move(stored));
    hier.push_back(std::move(g));
    dist_hier.push_back(std::move(next));
  }
  if (stats && mp.log_levels) {
    LevelRow row;
    row.kind = 0;
    row.level = lv;
    row.n = n_before;
    row.nnets = parent_nnets;
    row.pins = parent_pins;
    row.shrink = n_before > 0 ? (double)n_after / (double)n_before : 0.0;
    row.rating_ms = coarsen_ms;
    row.contract_ms = contract_ms;
    stats->level_rows.push_back(row);
  }
  log_coarsen_level(lv, n_before, n_after, stalled ? 1 : 0, step, contract_ms,
                    cmax);
  if (getenv("DIST_PATOH_TIME") != nullptr && !stalled)
    fprintf(stderr, "[lv] n=%d->%d coarsen=%.0fms contract=%.0fms cmax=%d\n",
            n_before, n_after, coarsen_ms, contract_ms, cmax);
  return !stalled;
}

bool write_hmetis_11(const Hypergraph& h, const char* path) {
  FILE* f = fopen(path, "w");
  if (!f) return false;
  std::vector<char> buf(1 << 20);
  setvbuf(f, buf.data(), _IOFBF, buf.size());
  int nkeep = 0;
  for (int e = 0; e < h.nnets; ++e)
    if (h.net_size(e) > 0) nkeep++;
  // hMetis format 11: hyperedge weights and vertex weights, pins are 1-based.
  fprintf(f, "%d %d 11\n", nkeep, h.nverts);
  for (int e = 0; e < h.nnets; ++e) {
    if (h.net_size(e) <= 0) continue;
    int w = (e < (int)h.e_w.size() && h.e_w[e] > 0) ? h.e_w[e] : 1;
    fprintf(f, "%d", w);
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t)
      fprintf(f, " %d", h.e_pins[t] + 1);
    fprintf(f, "\n");
  }
  for (int v = 0; v < h.nverts; ++v) {
    int w = (v < (int)h.v_w.size() && h.v_w[v] > 0) ? h.v_w[v] : 1;
    fprintf(f, "%d\n", w);
  }
  if (ferror(f)) {
    fclose(f);
    return false;
  }
  fclose(f);
  return true;
}

bool write_labels(const char* path, const std::vector<int>& part) {
  FILE* f = fopen(path, "w");
  if (!f) return false;
  for (int p : part) fprintf(f, "%d\n", p);
  bool bad = ferror(f) != 0;
  if (fclose(f) != 0) bad = true;
  return !bad;
}

bool load_init_part(const char* path, int n, std::vector<int>& part) {
  FILE* f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "[init-part] cannot open %s\n", path);
    return false;
  }
  part.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    int x = 0;
    if (fscanf(f, "%d", &x) != 1) {
      fprintf(stderr, "[init-part] short file %s at vertex %d of %d\n", path, i,
              n);
      fclose(f);
      return false;
    }
    if (x != 0 && x != 1) {
      fprintf(stderr, "[init-part] label %d at vertex %d is not 0 or 1\n", x,
              i);
      fclose(f);
      return false;
    }
    part[i] = x;
  }
  int extra = 0;
  if (fscanf(f, "%d", &extra) == 1) {
    fprintf(stderr, "[init-part] extra label in %s\n", path);
    fclose(f);
    return false;
  }
  fclose(f);
  return true;
}

// One coarsening level: LSH primary, netmatch, or two-stage locality-first + staged shrink.
Clustering coarsen_one_level(const Hypergraph& h, int target, int cmax,
                             const MlParams& mp, CommLog* comm,
                             const Dist& dist, ColumnModel& col,
                             uint64_t level_seed, MlStats* stats,
                             CoarsenStep* step) {
  fill_net_profile(h, dist, step);
  Clustering c;
  if (mp.coarsen_mode == 3) {
    // At most 2.5x fewer vertices per level (Mt-KaHyPar's default), so
    // refinement sees every intermediate scale.
    // The cap is one fixed s*W/target for every level (KaHyPar c-s=1).
    // DIST_PATOH_REF_SHRINK=0 drops the shrink limit, DIST_PATOH_REF_CAP=s
    // changes s, and DIST_PATOH_REF_CAP=0 uses the per-level cap of the other
    // modes instead.
    double tn = wall_sec();
    double shrink = 2.5;
    if (const char* e = getenv("DIST_PATOH_REF_SHRINK")) shrink = std::atof(e);
    int stop_at = shrink > 1.0
                      ? std::max(target, (int)std::ceil(h.nverts / shrink))
                      : target;
    double s = 1.0;
    if (const char* e = getenv("DIST_PATOH_REF_CAP")) s = std::atof(e);
    int cap = s > 0.0 ? std::max(1, (int)std::ceil(s * h.total_weight() /
                                                   std::max(1, target)))
                      : cmax;
    c = ref_cluster_level(h, stop_at, cap, mp.sketch.seed + level_seed,
                          /*max_net=*/1000);
    add_step(stats, &MlStats::ms_netmatch, step, &CoarsenStep::netmatch_ms, tn);
    if (stats) stats->merges_netmatch += std::max(0, h.nverts - c.ncoarse);
    return c;
  }
  if (mp.coarsen_mode == 4) {
    // The 2.5x budget is applied inside phg_cluster_level to connected
    // vertices only. stop_at stays the core size. The cap is wide enough
    // that two clusters near W/320 can still merge: max(W/320, 0.02*W).
    double tn = wall_sec();
    int tw = std::max(1, h.total_weight());
    int by_core = tw / 320;
    int by_slack = (int)std::floor(0.02 * (double)tw);
    int cap = std::max(1, std::max(by_core, by_slack));
    c = phg_cluster_level(h, target, cap, mp.sketch.seed + level_seed);
    add_step(stats, &MlStats::ms_netmatch, step, &CoarsenStep::netmatch_ms, tn);
    if (stats) stats->merges_netmatch += std::max(0, h.nverts - c.ncoarse);
    return c;
  }
  if (mp.coarsen_mode == 2) {
    // Stage A: Intra-node LSH duplicate / near-twin collapse.
    const Hypergraph* work = &h;
    const Dist* work_dist = &dist;
    Hypergraph contracted;
    Dist contracted_dist;
    Clustering dup;
    bool have_dup = false;
    if (mp.duplicate_prepass) {
      double tsk = wall_sec();
      SketchParams sp = dup_sketch_params(mp, level_seed);
      Sketches s = compute_sketches(h, sp);
      add_step(stats, &MlStats::ms_sketch, step, &CoarsenStep::sketch_ms, tsk);
      // Stage A runs strictly within each node's NVLink domain: 0 fabric bytes.
      double tl = wall_sec();
      dup = lsh_cluster_level(h, s, sp, cmax, &dist, /*intra_node_only=*/true);
      add_step(stats, &MlStats::ms_lsh, step, &CoarsenStep::lsh_ms, tl);
      if (dup.ncoarse < h.nverts && dup.ncoarse > 0) {
        double tc = wall_sec();
        contracted = contract_hypergraph(h, dup, comm, &dist);
        contracted_dist = contract_dist(h, dist, dup, contracted, comm);
        add_step(stats, &MlStats::ms_dup_contract, step,
                 &CoarsenStep::dup_contract_ms, tc);
        work = &contracted;
        work_dist = &contracted_dist;
        have_dup = true;
      }
    }
    int before_nm = work->nverts;
    double tn = wall_sec();
    Clustering nm = net_match_handshake_level(*work, cmax, comm, work_dist,
                                              mp.nvlink_boost, work_dist->hub_pin_cap);
    add_step(stats, &MlStats::ms_netmatch, step, &CoarsenStep::netmatch_ms, tn);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    if (have_dup)
      c = compose_clustering(dup, nm);
    else
      c = std::move(nm);
    double tf = wall_sec();
    staged_force_shrink(h, c, target, cmax, mp, comm, dist, stats);
    add_step(stats, &MlStats::ms_force_shrink, step, &CoarsenStep::shrink_ms, tf);
    return c;
  }
  if (mp.coarsen_mode == 1) {
    col.reduce_level(h.nverts);
    const Hypergraph* work = &h;
    Hypergraph contracted;
    Clustering dup;
    bool have_dup = false;
    if (mp.duplicate_prepass) {
      double tsk = wall_sec();
      SketchParams sp = dup_sketch_params(mp, level_seed);
      Sketches s = compute_sketches(h, sp);
      add_step(stats, &MlStats::ms_sketch, step, &CoarsenStep::sketch_ms, tsk);
      int nb = std::max(1, std::min(sp.bands, sp.F / std::max(1, sp.band_r)));
      if (comm)
        comm->log_shuffle((int64_t)h.nverts * sp.F * 4 * nb,
                          (int64_t)h.nverts * nb);
      double tl = wall_sec();
      dup = lsh_cluster_level(h, s, sp, cmax);
      add_step(stats, &MlStats::ms_lsh, step, &CoarsenStep::lsh_ms, tl);
      if (dup.ncoarse < h.nverts && dup.ncoarse > 0) {
        double tc = wall_sec();
        contracted = contract_hypergraph(h, dup, comm, &dist);
        add_step(stats, &MlStats::ms_dup_contract, step,
                 &CoarsenStep::dup_contract_ms, tc);
        work = &contracted;
        have_dup = true;
      }
    }
    int before_nm = work->nverts;
    double tn = wall_sec();
    Clustering nm =
        net_match_cluster_level(*work, cmax, comm, dist.hub_pin_cap);
    add_step(stats, &MlStats::ms_netmatch, step, &CoarsenStep::netmatch_ms, tn);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    if (have_dup)
      c = compose_clustering(dup, nm);
    else
      c = std::move(nm);
    double tf = wall_sec();
    staged_force_shrink(h, c, target, cmax, mp, comm, dist, stats);
    add_step(stats, &MlStats::ms_force_shrink, step, &CoarsenStep::shrink_ms, tf);
    return c;
  }

  // LSH primary (+ optional netmatch if first shrink weak).
  double tsk = wall_sec();
  SketchParams sp = mp.sketch;
  sp.seed = mp.sketch.seed + level_seed;
  if (mp.duplicate_prepass && mp.dup_style == 1) {
    // Structured adaptive uses permissive LSH thresholds on the primary pass.
    sp.theta = 2.0 / 16.0;
    sp.verify_rest = true;
    sp.verify_min_agree = 3;
  }
  Sketches s = compute_sketches(h, sp);
  add_step(stats, &MlStats::ms_sketch, step, &CoarsenStep::sketch_ms, tsk);
  col.reduce_level(h.nverts);
  int nb = std::max(1, std::min(sp.bands, sp.F / std::max(1, sp.band_r)));
  if (comm)
    comm->log_shuffle((int64_t)h.nverts * sp.F * 4 * nb,
                      (int64_t)h.nverts * nb);
  int cmax_l = cmax;
  double tl = wall_sec();
  c = lsh_cluster_level(h, s, sp, cmax_l);
  for (int attempt = 0; attempt < mp.cap_retries &&
                         2 * h.nverts < 3 * c.ncoarse && c.ncoarse > target;
       ++attempt) {
    cmax_l *= 2;
    c = lsh_cluster_level(h, s, sp, cmax_l);
  }
  add_step(stats, &MlStats::ms_lsh, step, &CoarsenStep::lsh_ms, tl);
  int weak = std::max(target, (int)(h.nverts / 1.5));
  if (mp.netmatch_if_weak && c.ncoarse > weak) {
    double tc = wall_sec();
    Hypergraph mid = contract_hypergraph(h, c, comm);
    add_step(stats, &MlStats::ms_dup_contract, step,
             &CoarsenStep::dup_contract_ms, tc);
    int before_nm = mid.nverts;
    double tn = wall_sec();
    Clustering nm =
        net_match_cluster_level(mid, cmax_l, comm, dist.hub_pin_cap);
    add_step(stats, &MlStats::ms_netmatch, step, &CoarsenStep::netmatch_ms, tn);
    if (stats)
      stats->merges_netmatch += std::max(0, before_nm - nm.ncoarse);
    c = compose_clustering(c, nm);
  }
  double tf = wall_sec();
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
  add_step(stats, &MlStats::ms_force_shrink, step, &CoarsenStep::shrink_ms, tf);
  return c;
}

}  // namespace

void probe_apply_preset(const Hypergraph& h0, MlParams& mp, MlStats* stats) {
  double avg_deg =
      h0.nverts > 0 ? (double)h0.e_pins.size() / (double)h0.nverts : 0.0;
  // Reference coarsening (mode 3) never reads graph_class. Running a full
  // LSH probe just because the caller passed MlStats was adding a whole-graph
  // sketch to every timed run and to every direct k-way root, without
  // changing the cut. Adaptive presets still take the probe below.
  if (!mp.adaptive && (mp.coarsen_mode == 3 || mp.coarsen_mode == 4)) {
    if (stats) stats->avg_deg = avg_deg;
    return;
  }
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
  // Mode 4 stops at KaHyPar's bisection limit, 160*k with k=2. The fraction
  // stop stays off: on a large graph it leaves the initial partitioner with
  // millions of vertices.
  int target;
  if (mp.coarsen_mode == 4) {
    target = 320;
  } else {
    double frac = mp.coarsen_frac;
    if (!(frac >= 0.0 && frac <= 1.0)) frac = 0.0;  // rejects NaN/inf
    target = std::max(mp.coarsen_to, (int)(frac * (double)h0.nverts));
  }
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
  std::vector<int> dom, next_dom;
  // Community order is on whatever the domain count; its Louvain time is
  // part of coarsening.
  const bool community = mp.domain_order == 4;
  const bool use_dom = mp.domains > 1 || community;
  if (use_dom) {
    double tl = wall_sec();
    dom = assign_domains(h0, mp.domains, mp.domain_order,
                         mp.sketch.seed + mp.partition_seed);
    if (community) {
      double ms = (wall_sec() - tl) * 1e3;
      if (stats) stats->ms_coarsen += ms;
      int nc = 0;
      for (int d : dom) nc = std::max(nc, d + 1);
      std::fprintf(stderr, "[community] n=%d communities=%d louvain_ms=%.1f\n",
                   h0.nverts, nc, ms);
    }
  }
  std::vector<int> owner0;
  if (mp.fm_ranks > 1) {
    if (community) owner0 = binpack_communities(h0, dom, mp.fm_ranks);
    else {
      owner0.resize(h0.nverts);
      for (int v = 0; v < h0.nverts; ++v)
        owner0[v] = (int)((int64_t)v * mp.fm_ranks / std::max(1, h0.nverts));
    }
  }
  experiment_set_domain_filter(community);
  while ((int)hier.back().nverts > target) {
    int cmax = effective_cmax(hier.back(), target, mp.c_max, eps, /*k=*/2,
                              mp.cap_alpha);
    next_dom.clear();
    const std::vector<int>* dom_ptr = use_dom ? &dom : nullptr;
    if (!coarsen_and_contract(hier, dist_hier, clus, col, target, cmax, mp, comm,
                              stats, dom_ptr, &next_dom, mp.peel_isolates != 0))
      break;
    if (!next_dom.empty()) dom.swap(next_dom);
  }
  if (const char* es = std::getenv("DIST_PATOH_REF_STAR")) {
    if (std::atoi(es) >= 2 && !hier.empty()) {
      const Hypergraph& g = hier.back();
      int iso = 0, hub_only = 0, active = 0;
      for (int v = 0; v < g.nverts; ++v) {
        bool ge2 = false, small = false;
        for (int t = g.v_ptr[v]; t < g.v_ptr[v + 1]; ++t) {
          int esz = g.net_size(g.v_nets[t]);
          if (esz >= 2) ge2 = true;
          if (esz >= 2 && esz <= 64) small = true;
        }
        if (!ge2) ++iso;
        else if (!small) ++hub_only;
        else ++active;
      }
      std::fprintf(stderr,
                   "[star-coarse] n=%d isolates=%d hub_only=%d active=%d\n",
                   g.nverts, iso, hub_only, active);
    }
  }
  experiment_set_domain_filter(false);
  // Rank of every vertex on every level: a coarse vertex goes to the rank of
  // its first fine member.
  std::vector<std::vector<int>> owners;
  if (mp.fm_ranks > 1) {
    owners.resize(hier.size());
    owners[0] = std::move(owner0);
    for (size_t l = 0; l + 1 < hier.size(); ++l) {
      const int nc = hier[l + 1].nverts;
      owners[l + 1].assign(nc, -1);
      for (int v = 0; v < hier[l].nverts; ++v) {
        int cv = clus[l].fine2coarse[v];
        if (cv >= 0 && cv < nc && owners[l + 1][cv] < 0) owners[l + 1][cv] = owners[l][v];
      }
      for (int cv = 0; cv < nc; ++cv)
        if (owners[l + 1][cv] < 0)
          owners[l + 1][cv] = (int)((int64_t)cv * mp.fm_ranks / std::max(1, nc));
    }
  }
  if (const char* census = getenv("DIST_PATOH_CENSUS")) {
    if (census[0]) {
      int big_net = 1000;
      if (const char* e = getenv("DIST_PATOH_CENSUS_BIGNET")) {
        int b = std::atoi(e);
        if (b > 0) big_net = b;
      }
      const Hypergraph& hc = hier.back();
      int cap = 0;
      if (mp.coarsen_mode == 3 || mp.coarsen_mode == 4) {
        double s = 1.0;
        if (const char* e = getenv("DIST_PATOH_REF_CAP")) s = std::atof(e);
        cap = s > 0.0 ? std::max(1, (int)std::ceil(s * (double)hc.total_weight() /
                                                   (double)std::max(1, target)))
                      : effective_cmax(hc, target, mp.c_max, eps, /*k=*/2,
                                       mp.cap_alpha);
      } else {
        cap = effective_cmax(hc, target, mp.c_max, eps, /*k=*/2, mp.cap_alpha);
      }
      coarse_census(hc, cap, big_net);
    }
  }
  if (stats) {
    stats->coarsest_n = hier.back().nverts;
    stats->target = target;
    stats->init_n = hier.back().nverts;
  }
  const char* dump_coarse = getenv("DIST_PATOH_DUMP_COARSEST");
  if (dump_coarse && dump_coarse[0]) {
    if (!write_hmetis_11(hier.back(), dump_coarse)) {
      fprintf(stderr, "[dump-coarsest] failed to write %s\n", dump_coarse);
      std::exit(2);
    }
    fprintf(stderr, "[dump-coarsest] %s n=%d nets=%d\n", dump_coarse,
            hier.back().nverts, hier.back().nnets);
    if (const char* ex = getenv("DIST_PATOH_DUMP_EXIT")) {
      if (ex[0] && ex[0] != '0') std::exit(0);
    }
  }
  // init on coarsest, or reload labels and skip the initial partition
  double ti0 = wall_sec();
  BisectResult r;
  const char* init_path = getenv("DIST_PATOH_INIT_PART");
  if (init_path && init_path[0]) {
    if (!load_init_part(init_path, hier.back().nverts, r.part)) std::exit(2);
    hier.back().part = r.part;
    recompute_sigma(hier.back());
    r.cut = cut_size(hier.back());
    int iw0 = 0, iw1 = 0;
    hier.back().part_weights(iw0, iw1);
    double iavg = hier.back().total_weight() / 2.0;
    r.imbalance = iavg > 0.0 ? std::max(iw0, iw1) / iavg - 1.0 : 0.0;
    r.balanced = balanced_parts(iw0, iw1, hier.back().total_weight(), eps);
    fprintf(stderr, "[init-part] loaded %s n=%d cut=%d imb=%.4f\n", init_path,
            hier.back().nverts, r.cut, r.imbalance);
  } else if (mp.init_nested && hier.back().nverts >= 8000) {
    // The flat GHG misses a cut that still exists on this coarse graph
    // (webbase-1M: our init 4419, KaHyPar on the same graph 483). Coarsen
    // once more, then GHG the smaller graph. Dividing by 40 (about 1100
    // vertices on webbase) beat /10 and /20 on seed 0 and matched /80.
    // init_nested is cleared so the inner call cannot call itself.
    MlParams nested = mp;
    nested.init_nested = 0;
    nested.coarsen_frac = 0.0;
    int div = 40;
    if (const char* ed = getenv("DIST_PATOH_NEST_DIV")) {
      int d = std::atoi(ed);
      if (d >= 2 && d <= 100) div = d;
    }
    int inner = std::max(500, hier.back().nverts / div);
    if (inner >= hier.back().nverts)
      inner = std::max(500, hier.back().nverts / 5);
    nested.coarsen_to = inner;
    nested.nseeds = std::max(mp.nseeds, 64);
    r = multilevel_bisect_dist(hier.back(), eps, nested, nullptr);
    hier.back().part = r.part;
    recompute_sigma(hier.back());
    fprintf(stderr, "[init-nested] n=%d inner_to=%d cut=%d\n",
            hier.back().nverts, inner, r.cut);
  } else {
    r = init_partition_dist(hier.back(), eps, mp.nseeds, comm, mp.partition_seed);
    hier.back().part = r.part;
    recompute_sigma(hier.back());
  }
  double ti1 = wall_sec();
  if (stats) {
    stats->ms_init += (ti1 - ti0) * 1e3;
    stats->init_cut = r.cut;
  }
  if (timing)
    fprintf(stderr,
            "[init] n=%d nets=%d pins=%zu seeds=%d %.0fms cut=%d\n",
            hier.back().nverts, hier.back().nnets, hier.back().e_pins.size(),
            mp.nseeds, (ti1 - ti0) * 1e3, r.cut);
  const char* dump_init = getenv("DIST_PATOH_DUMP_INIT");
  if (dump_init && dump_init[0]) {
    if (!write_labels(dump_init, hier.back().part)) {
      fprintf(stderr, "[dump-init] failed to write %s\n", dump_init);
      std::exit(2);
    }
    fprintf(stderr, "[dump-init] %s n=%d cut=%d\n", dump_init,
            hier.back().nverts, r.cut);
  }
  // uncoarsen: project (cut unchanged) + Distributed-BFM
  // Relative core. Serial FM stays at or below this size. A fixed 200k
  // threshold would still be global FM on most of the benchmark set.
  const int v0 = hier.empty() ? 0 : hier[0].nverts;
  const int v_core = std::max(200, std::min(2000, v0 / 32));
  for (int l = (int)hier.size() - 2; l >= 0; --l) {
    const Clustering& c = clus[l];
    std::vector<int> peeled;
    for (int v = 0; v < hier[l].nverts; ++v) {
      int cv = c.fine2coarse[v];
      if (cv < 0) {
        hier[l].part[v] = 0;
        peeled.push_back(v);
      } else {
        hier[l].part[v] = hier[l + 1].part[cv];
      }
    }
    if (!peeled.empty())
      binpack_isolates(hier[l].part, hier[l].v_w, peeled);
    recompute_sigma(hier[l]);
    // Windowing: project every level, refine every refine_stride levels.
    // The finest level (l == 0) always refines so the returned cut is local.
    if (mp.refine_stride > 1 && l != 0 && (l % mp.refine_stride) != 0) {
      if (timing)
        fprintf(stderr, "[bfm] lv=%d n=%d skipped (stride %d)\n", l,
                hier[l].nverts, mp.refine_stride);
      continue;
    }
    // Boundary and the before-image are diagnostics. Counting them inside
    // the refine timer made --level-csv runs look slower than the same
    // refinement without the log, which skews a speed comparison.
    int boundary = 0;
    std::vector<int> part_before;
    if (mp.log_levels) {
      for (int v = 0; v < hier[l].nverts; ++v)
        if (is_boundary(hier[l], v)) ++boundary;
      part_before = hier[l].part;
    }
    double tb0 = wall_sec();
    BfmStats st;
    RankFmStats rfs;
    bool ran_ranks = false;
    bool ran_jet = false;
    bool use_fm = mp.refine_fm != 0;
    if (mp.fm_sched == 1) use_fm = hier[l].nverts <= mp.fm_limit;
    else if (mp.fm_sched == 2) use_fm = hier[l].nverts > mp.fm_limit;
    if (mp.refine_groups > 0 && hier[l].nverts > v_core) {
      OwnedStats os = group_refine_bisection(hier[l], eps, mp.maxrounds,
                                             mp.refine_groups);
      st.rounds = os.rounds;
      st.moved = os.moved;
      st.sizes.push_back(os.proposed);
      st.depths.push_back(os.moved);
      if (stats) {
        stats->group_proposed += os.proposed;
        stats->group_kept += os.moved;
        stats->group_gain_conflict += os.gain_conflict;
        stats->group_lock_drop += os.lock_drop;
      }
      int quota = os.proposed - os.moved - os.gain_conflict;
      if (quota < 0) quota = 0;
      double rollback = os.proposed > 0 ? (double)quota / (double)os.proposed : 0.0;
      std::fprintf(stderr,
                   "[group] lv=%d n=%d core=%d P=%d rounds=%d proposed=%d "
                   "kept=%d rollback=%.4f gain_conflict=%d lock_drop=%d\n",
                   l, hier[l].nverts, v_core, mp.refine_groups, os.rounds,
                   os.proposed, os.moved, rollback, os.gain_conflict, os.lock_drop);
    } else if (mp.fm_sched != 0) {
      if (use_fm) {
        serial_fm_refine(hier[l], eps, mp.refine_fm_passes);
        st.rounds = 1;
      } else {
        st.rounds = jet_ref_refine(hier[l], eps, /*finest=*/l == 0);
        ran_jet = true;
      }
    } else if (mp.refine_fm && mp.fm_ranks > 1) {
      rank_local_fm_refine(hier[l], eps, mp.fm_ranks, owners[l],
                           4 * mp.refine_fm_passes, &rfs);
      st.rounds = rfs.rounds;
      ran_ranks = true;
    } else if (mp.refine_fm) {
      serial_fm_refine(hier[l], eps, mp.refine_fm_passes);
      st.rounds = 1;
    } else if (mp.refine_jetref) {
      ran_jet = true;
      st.rounds = jet_ref_refine(hier[l], eps, /*finest=*/l == 0);
    } else if (mp.refine_lfm) {
      st.rounds = lfm_refine(hier[l], eps);
    } else if (mp.resident_gpus > 0) {
      ResidentParams rp;
      rp.eps = eps;
      rp.phi = mp.phi;
      rp.gain_floor = mp.gain_floor;
      rp.maxrounds = mp.maxrounds;
      rp.ngpu = mp.resident_gpus;
      rp.topk = mp.resident_topk > 0 ? mp.resident_topk : 4096;
      // The standalone eval_resident job checks every gain. Here the first
      // round of each level is enough to catch a diverging kernel without
      // making the CPU twin the thing being timed.
      rp.verify_rounds = 1;
      ResidentStats rs = resident_refine_bisection(hier[l], rp);
      st.rounds = rs.rounds;
      st.moved = rs.moved;
      int frontier0 = rs.rounds_log.empty() ? 0 : rs.rounds_log[0].frontier_n;
      st.sizes.push_back(frontier0);
      st.depths.push_back(rs.moved);
      if (stats) {
        stats->resident_gpus_used = rs.gpus;
        stats->resident_mismatches += rs.mismatches();
        stats->resident_round_bytes +=
            rs.frontier_bytes + rs.move_list_bytes + rs.changed_counter_bytes;
        if (rs.initial_copy_bytes > stats->resident_copy_bytes)
          stats->resident_copy_bytes = rs.initial_copy_bytes;
      }
    } else if (mp.owned_gpus > 0) {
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
    // One flow pass after whichever FM path ran. Off unless --refiner fm+flow.
    if (mp.refine_flow) flow_refine(hier[l], eps);
    double refine_ms = (wall_sec() - tb0) * 1e3;
    if (ran_ranks) {
      std::fprintf(stderr,
                   "[rank-fm] lv=%d n=%d P=%d rounds=%d proposed=%lld kept=%lld "
                   "rollback=%.4f boundary=%d frozen=%d\n",
                   l, hier[l].nverts, mp.fm_ranks, rfs.rounds,
                   (long long)rfs.proposed, (long long)rfs.kept,
                   rfs.proposed > 0 ? 1.0 - (double)rfs.kept / (double)rfs.proposed
                                    : 0.0,
                   rfs.boundary, rfs.frozen_boundary);
      if (stats) {
        stats->rank_fm_proposed += rfs.proposed;
        stats->rank_fm_kept += rfs.kept;
        stats->rank_fm_boundary += rfs.boundary;
        stats->rank_fm_frozen += rfs.frozen_boundary;
      }
    }
    if (mp.refine_diag && ran_jet) {
      int cut_jet = cut_size(hier[l]);
      Hypergraph copy = hier[l];
      serial_fm_refine(copy, eps, mp.refine_fm_passes);
      std::fprintf(stderr, "[refine-diag] lv=%d n=%d jet_cut=%d fm_cut=%d\n", l,
                   hier[l].nverts, cut_jet, cut_size(copy));
    }
    if (stats && mp.log_levels) {
      int moves = 0;
      if (part_before.size() == (size_t)hier[l].nverts) {
        for (int v = 0; v < hier[l].nverts; ++v)
          if (part_before[v] != hier[l].part[v]) ++moves;
      }
      LevelRow row;
      row.kind = 1;
      row.level = l;
      row.n = hier[l].nverts;
      row.nnets = hier[l].nnets;
      row.pins = (long long)hier[l].e_pins.size();
      row.boundary = boundary;
      row.refine_ms = refine_ms;
      row.moves = moves;
      stats->level_rows.push_back(row);
    }
    if (stats) {
      stats->ms_refine += refine_ms;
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
              hier[l].nverts, st.rounds, st.moved, refine_ms);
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
  // The k-way path keeps the deeper (absolute) target: its recursive seed
  // already supplies the extra search, so a shallower hierarchy only costs
  // time (measured: consph k=8 conn 24653 -> 24731, time 919 -> 666 ms).
  // Mode 4 uses 160*k so a 32-way coarse graph is not forced down to the
  // bisection size. Mode 3 and the other modes keep the caller's target.
  const int target = mp.coarsen_mode == 4 ? 160 * k : mp.coarsen_to;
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
    if (!coarsen_and_contract(hier, dist_hier, clus, col, target, cmax, mp, comm,
                              stats, nullptr, nullptr, false))
      break;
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
  double ti0 = wall_sec();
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
    if (stats) stats->init_cut = kway_cut(ks0);
  }
  if (stats) stats->ms_init += (wall_sec() - ti0) * 1e3;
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
    std::vector<int> fine(hier[l].nverts, 0);
    std::vector<int> isolates;
    std::vector<long long> part_w;
    for (int lab : cur)
      if (lab + 1 > (int)part_w.size()) part_w.resize(lab + 1, 0);
    if (part_w.empty()) part_w.assign(1, 0);
    for (int v = 0; v < hier[l].nverts; ++v) {
      int cv = (v < (int)c.fine2coarse.size()) ? c.fine2coarse[v] : -1;
      int w = (v < (int)hier[l].v_w.size() && hier[l].v_w[v] > 0) ? hier[l].v_w[v]
                                                                  : 1;
      // A negative id is an isolate peeled at this level. It touches no net
      // of size >= 2, so the part does not change connectivity. Reading
      // cur[cv] there was out of range and could scramble the labels.
      if (cv < 0 || cv >= (int)cur.size()) {
        isolates.push_back(v);
        continue;
      }
      fine[v] = cur[cv];
      if (fine[v] >= 0 && fine[v] < (int)part_w.size()) part_w[fine[v]] += w;
    }
    for (int v : isolates) {
      int w = (v < (int)hier[l].v_w.size() && hier[l].v_w[v] > 0) ? hier[l].v_w[v]
                                                                  : 1;
      int best = 0;
      for (int p = 1; p < (int)part_w.size(); ++p)
        if (part_w[p] < part_w[best]) best = p;
      fine[v] = best;
      part_w[best] += w;
    }
    KWayState ks = kway_from_topology(hier[l], fine, k);
    if (mp.refine_stride > 1 && l != 0 && (l % mp.refine_stride) != 0) {
      if (timing)
        fprintf(stderr, "[kway] lv=%d n=%d skipped (stride %d)\n", l,
                hier[l].nverts, mp.refine_stride);
      cur = ks.part;
      continue;
    }
    double tb0 = wall_sec();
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
    double refine_ms = (wall_sec() - tb0) * 1e3;
    if (stats) {
      stats->ms_refine += refine_ms;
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
              kway_cut(ks), refine_ms);
    cur = ks.part;
  }
  if (comm) comm->log_ctrl((int64_t)cur.size() * 4);  // final gather of Pi
  return cur;
}

static void rb_log_line(int depth, int k, int n, long long pins, double ms, int cut) {
  const char* path = getenv("DIST_PATOH_RB_LOG");
  if (!path || !path[0]) return;
  FILE* f = fopen(path, "a");
  if (!f) return;
  const char* tag = getenv("DIST_PATOH_RB_TAG");
  std::fprintf(f, "%s,%d,%d,%d,%lld,%.3f,%d\n", tag ? tag : "", depth, k, n, pins, ms,
               cut);
  fclose(f);
}

static std::vector<int> rb_recurse(const Hypergraph& h, int k, double eps_step,
                                   double eps_final, const MlParams& mp,
                                   CommLog* comm, int depth, RecurObjective obj) {
  if (k <= 1 || h.nverts == 0) return std::vector<int>(h.nverts, 0);
  double t0 = wall_sec();
  BisectResult b = multilevel_bisect_dist(h, eps_step, mp, comm, nullptr);
  double ms = (wall_sec() - t0) * 1e3;
  rb_log_line(depth, k, h.nverts, (long long)h.e_pins.size(), ms, b.cut);
  if (k == 2) return b.part;
  Hypergraph hc = h;
  hc.part = b.part;
  recompute_sigma(hc);
  auto halves = split_for_recursion(hc, obj);
  int k0 = k / 2, k1 = k - k0;
  std::vector<int> p0 =
      rb_recurse(halves.first, k0, eps_step, eps_final, mp, nullptr, depth + 1, obj);
  std::vector<int> p1 =
      rb_recurse(halves.second, k1, eps_step, eps_final, mp, nullptr, depth + 1, obj);
  std::vector<int> id0(h.nverts, -1), id1(h.nverts, -1);
  int n0 = 0, n1 = 0;
  for (int v = 0; v < h.nverts; ++v)
    (hc.part[v] == 0 ? id0[v] = n0++ : id1[v] = n1++);
  std::vector<int> out(h.nverts, 0);
  for (int v = 0; v < h.nverts; ++v) {
    if (hc.part[v] == 0) {
      int id = id0[v];
      out[v] = (id >= 0 && id < (int)p0.size()) ? p0[id] : 0;
    } else {
      int id = id1[v];
      out[v] = k0 + ((id >= 0 && id < (int)p1.size()) ? p1[id] : 0);
    }
  }
  if (depth == 0 && mp.kway_style == 2) {
    KWayState ks = kway_from_topology(h, out, k);
    kway_refine(ks, eps_final, mp.phi, mp.maxrounds, mp.nemu_gpus, comm,
                mp.gain_floor, nullptr);
    out = ks.part;
  }
  return out;
}

std::vector<int> recursive_bisect_dist(const Hypergraph& h, int k, double eps,
                                       const MlParams& mp, CommLog* comm,
                                       RecurObjective obj, MlStats* stats) {
  if (k <= 1 || h.nverts == 0) return std::vector<int>(h.nverts, 0);
  // Bisection: no recursion, no split, no remap.
  if (k == 2) return multilevel_bisect_dist(h, eps, mp, comm, stats).part;
  // kway_style 0 keeps the historical direct k-way path.
  if (mp.kway_style == 0) return direct_kway_dist(h, k, eps, mp, comm, obj, stats);
  int depth_bits = 0;
  for (int t = 1; t < k; t <<= 1) ++depth_bits;
  if (depth_bits < 1) depth_bits = 1;
  double eps_step = std::pow(1.0 + eps, 1.0 / (double)depth_bits) - 1.0;
  return rb_recurse(h, k, eps_step, eps, mp, comm, 0, obj);
}

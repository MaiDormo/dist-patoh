#pragma once
#include <cstdint>
#include <vector>
#include "sketch.hpp"

struct Hypergraph;
struct CommLog;
struct BisectResult;

struct MlParams {
  int coarsen_to = 200;
  // Requested |Hm| = max(coarsen_to, coarsen_frac*|V0|). Soft target.
  double coarsen_frac = 0.05;
  int c_max = 8;
  double phi = 0.25;
  int maxrounds = 30;
  int nemu_gpus = 8;
  int nodes = 2;
  double nvlink_boost = 0.20;
  int nseeds = 64;
  int px = 1;
  double gain_floor = 0.0;
  bool stall_match = false;
  bool pair_isolated = false;
  bool scan_feasible = false;
  // Jet: 0=off, 1=filter+re-rank, 2=filter only. Overridden by jet_rerank.
  int jet_mode = 2;
  int cap_retries = 0;
  double stall_frac = 0.95;
  bool jet_keepbest = true;
  int jet_patience = 4;
  // 0 = LSH primary, 1 = netmatch primary, 2 = twostage locality-first (v3).
  int coarsen_mode = 1;
  bool duplicate_prepass = true;
  bool force_shrink = true;
  // Max force-shrink stage: 1=singleton attach, 2=+stall-match, 3=+aggressive.
  int force_shrink_max_stage = 3;
  double cap_alpha = 0.8;
  double afterburner_keep = 0.25;
  // 0 = all candidates; >0 = keep top-N by gain before Jet filter.
  int frontier_cap = 0;
  // If true, use jet_mode=1 (conditional re-rank) regardless of jet_mode.
  bool jet_rerank = false;
  // 0 = use fields as-is; 1 = probe H0 and apply structured/irregular preset.
  // CLI default is adaptive via mlparams_profile_adaptive(); bare MlParams
  // stay non-adaptive so unit tests keep explicit knobs.
  int adaptive = 0;
  // Dup pre-pass style: 0=strict (θ=0.75), 1=permissive (θ=2/16, agree≥3).
  int dup_style = 0;
  // After LSH primary, run netmatch if shrink < 1.5x (structured preset).
  bool netmatch_if_weak = false;
  // Filled by probe (also mirrored into MlStats).
  int graph_class = -1;
  // If set, probe still records features but does not overwrite params.
  bool lock_preset = false;
  // 1 = refine every uncoarsening level. 3 = refine every third level plus
  // the finest (multi-level window). Values <= 1 keep the historical path.
  int refine_stride = 1;
  // 0 = historical FM. >0 = critical-pin refinement with nets owned by this
  // many devices. Counters for a net stay on its owner; a round sums partial
  // gains and ships only the committed moves back.
  int owned_gpus = 0;
  SketchParams sketch;
};

inline void mlparams_profile_v1(MlParams& mp) {
  mp.adaptive = 0;
  mp.coarsen_mode = 0;
  mp.stall_frac = 0.98;
  mp.jet_keepbest = false;
  mp.duplicate_prepass = false;
  mp.force_shrink = false;
  mp.force_shrink_max_stage = 1;
  mp.cap_alpha = 1.0;
  mp.afterburner_keep = 0.25;
  mp.frontier_cap = 0;
  mp.jet_rerank = false;
  mp.netmatch_if_weak = false;
  mp.dup_style = 1;
}

// Fixed improved-v2 (non-adaptive): netmatch + blunt-ish force-shrink.
inline void mlparams_profile_v2(MlParams& mp) {
  mp.adaptive = 0;
  mp.coarsen_mode = 1;
  mp.stall_frac = 0.95;
  mp.jet_keepbest = true;
  mp.duplicate_prepass = true;
  mp.force_shrink = true;
  mp.force_shrink_max_stage = 3;
  mp.cap_alpha = 0.8;
  mp.afterburner_keep = 0.25;
  mp.frontier_cap = 0;
  mp.jet_rerank = false;
  mp.dup_style = 0;
  mp.netmatch_if_weak = false;
}

inline void mlparams_profile_adaptive(MlParams& mp) {
  mp.adaptive = 1;
  mp.jet_keepbest = true;
  mp.afterburner_keep = 0.25;
  // Other fields filled by probe_apply_preset().
}

// Two-stage locality-first architecture (v3):
// Stage A (Intra-node LSH twin collapse) + Stage B (Locality-boosted netmatch handshake).
inline void mlparams_profile_v3(MlParams& mp) {
  mp.adaptive = 0;
  mp.coarsen_mode = 2; // TwoStage Locality-First
  mp.duplicate_prepass = true;
  mp.dup_style = 0;
  mp.force_shrink = true;
  mp.force_shrink_max_stage = 2;
  mp.stall_frac = 0.95;
  mp.cap_alpha = 0.8;
  mp.jet_keepbest = true;
  mp.jet_mode = 2;
  mp.afterburner_keep = 0.25;
  mp.nvlink_boost = 0.20;
  mp.nodes = 2;
  mp.nemu_gpus = 8;
}

struct MlStats {
  int levels = 0, bfm_rounds = 0, moved = 0, proposed = 0;
  int n_hub_v = 0, n_hub_e = 0;
  int coarsest_n = 0;
  int target = 0;
  int init_cut = -1;
  int init_n = 0;
  int refine_drop = 0;  // init_cut - final_cut
  int graph_class = -1;  // 0=irregular, 1=structured, -1=unknown
  double avg_deg = 0.0;
  double dup_rate = 0.0;
  int merges_netmatch = 0;
  int merges_fallback = 0;
  int merges_stall = 0;
  double last_shrink = 0.0;
  int owned_gpus_used = 0;
  int owned_mismatches = 0;
  int64_t owned_resident_bytes = 0;
  int64_t owned_cross_bytes = 0;
  std::vector<int> sizes, depths;
  int nonempty_rounds() const {
    int n = 0;
    for (int s : sizes)
      if (s > 0) n++;
    return n;
  }
  double mean_frontier() const {
    int n = nonempty_rounds();
    return n ? (double)proposed / (double)n : 0.0;
  }
  double rejected_share() const {
    if (proposed <= 0) return 0.0;
    double r = 1.0 - (double)moved / (double)proposed;
    return r < 0.0 ? 0.0 : (r > 1.0 ? 1.0 : r);
  }
  double mean_prefix() const {
    double s = 0.0;
    int n = 0;
    for (size_t i = 0; i < depths.size() && i < sizes.size(); ++i)
      if (sizes[i] > 0) {
        s += (double)depths[i] / (double)sizes[i];
        n++;
      }
    return n ? s / n : 0.0;
  }
};

// Probe H0; if mp.adaptive, mutate mp to structured/irregular preset.
void probe_apply_preset(const Hypergraph& h0, MlParams& mp, MlStats* stats);

BisectResult multilevel_bisect_dist(Hypergraph h0, double eps, const MlParams& mp,
                                    CommLog* comm, MlStats* stats = nullptr);

enum class RecurObjective { Connectivity, CutNet };
std::pair<Hypergraph, Hypergraph> split_for_recursion(const Hypergraph& h,
                                                      RecurObjective obj);
std::vector<int> direct_kway_dist(const Hypergraph& h, int k, double eps,
                                  const MlParams& mp, CommLog* comm,
                                  RecurObjective obj, MlStats* stats = nullptr);
std::vector<int> recursive_bisect_dist(const Hypergraph& h, int k, double eps,
                                       const MlParams& mp, CommLog* comm,
                                       RecurObjective obj,
                                       MlStats* stats = nullptr);

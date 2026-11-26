#pragma once
#include <cstdint>
#include <vector>
#include "serial/sketch.hpp"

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
  // 0 = LSH primary, 1 = netmatch primary, 2 = twostage locality-first (v3),
  // 3 = sequential heavy-connectivity clustering (quality reference).
  // 4 = PHG heavy-connectivity (exact nets up to 4096 pins, then size-capped
  // LP). The bisection stops at 160*2 vertices. Off unless --mode phg.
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
  // Added to the historical GHG base seed (0x1234). Zero keeps that base,
  // so classic seed 0 stays reproducible. The caller also offsets sketch.seed.
  uint64_t partition_seed = 0;
  // 0 = classic Distributed-BFM. >0 = resident-counter refinement on this
  // many devices. Classic stays the default. Each device keeps a copy of the
  // net counters for the level and returns only a top-K frontier.
  int resident_gpus = 0;
  int resident_topk = 4096;
  // 0 = GHG on the coarsest graph. 1 = one extra multilevel bisection when
  // that graph is still large. The nested call clears this flag, so it cannot
  // recurse. Classic v3 leaves it at 0.
  int init_nested = 0;
  // 1 = sequential two-way FM with rollback at every uncoarsening level
  // instead of Distributed-BFM. Quality yardstick, not a distributed path.
  int refine_fm = 0;
  int refine_fm_passes = 10;
  // 0 = off. >0 = small-group net moves on this many ranks, on every level
  // above the relative core. Serial FM still runs at and below that core
  // when refine_fm is set. The default path leaves this at 0.
  int refine_groups = 0;
  // 1 = one Lawler/Dinic/FlowCutter pass after FM on each refined level.
  // Default 0 leaves the FM path unchanged.
  int refine_flow = 0;
  // 1 = sequential Jet refiner (published bisection: negative-gain candidates,
  // positive-gain afterburner, unconstrained apply, then a rebalancer).
  // Classic Distributed-BFM is the path when this and refine_fm are both 0.
  int refine_jetref = 0;
  // 1 = localized FM (many short searches, round-robin, shared partition,
  // one global rollback). Classic Distributed-BFM stays the path when
  // refine_fm, refine_jetref and refine_lfm are all 0.
  int refine_lfm = 0;
  // All of the following default to off. The historical paths ignore them.
  // 1 = drop vertices with no net of size >= 2 before each contraction, and
  // bin-pack them back on the way up. Cut of every other vertex is unchanged.
  int peel_isolates = 0;
  // 0 = direct k-way (historical recursive_bisect_dist). 1 = real recursive
  // bisection. 2 = recursive bisection plus one final k-way refinement pass.
  int kway_style = 0;
  // 0 = off. 1 = FM when n <= fm_limit, Jet otherwise. 2 = the reverse.
  int fm_sched = 0;
  int fm_limit = 0;
  // 0 = off. Otherwise merges on the first local_levels stay inside a domain.
  int domains = 0;
  // 0 natural, 1 random, 2 slashburn, 3 prepart (min-net order), 4 community
  // (Louvain; on whatever domains is, and the rating skips other domains).
  int domain_order = 0;
  int local_levels = 0;
  // >1 with refine_fm: emulate this many ranks, each running FM on its own
  // vertices, merged and rolled back exactly (rank_local_fm_refine). Ranks
  // are community bins with domain_order 4, contiguous slices otherwise.
  int fm_ranks = 0;
  // After a Jet level, log the cut FM would have reached. Does not keep it.
  int refine_diag = 0;
  // 1 = append one LevelRow per coarsening level and per refined level.
  int log_levels = 0;
  SketchParams sketch;
};

// One row of --level-csv. kind 0 is a coarsening level, kind 1 a refine level.
struct LevelRow {
  int kind = 0;
  int level = 0;
  int n = 0;
  int nnets = 0;
  long long pins = 0;
  double shrink = 0;
  double rating_ms = 0;
  double contract_ms = 0;
  int boundary = 0;
  double refine_ms = 0;
  int moves = 0;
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
  // Resident path. round_bytes is frontier + move list + changed counters,
  // summed over levels, excluding the one-time counter copy.
  int resident_gpus_used = 0;
  int resident_mismatches = 0;
  int64_t resident_round_bytes = 0;
  int64_t resident_copy_bytes = 0;
  // Wall time of the four pipeline stages, in milliseconds. Filled by the
  // multilevel drivers; not parsed from DIST_PATOH_TIME.
  double ms_coarsen = 0;
  double ms_contract = 0;
  double ms_init = 0;
  double ms_refine = 0;
  // Per-sub-step coarsening time, summed over levels (Phase 3 profile).
  // sketch = duplicate pre-pass or primary LSH sketches.
  // dup_contract = contraction inside the level (twin collapse), not the
  // hierarchy contraction counted in ms_contract.
  double ms_sketch = 0;
  double ms_lsh = 0;
  double ms_netmatch = 0;
  double ms_force_shrink = 0;
  double ms_dup_contract = 0;
  // fm_ranks > 1, summed over levels.
  int64_t rank_fm_proposed = 0;
  int64_t rank_fm_kept = 0;
  int64_t group_proposed = 0;
  int64_t group_kept = 0;
  int64_t group_gain_conflict = 0;
  int64_t group_lock_drop = 0;
  int64_t rank_fm_boundary = 0;
  int64_t rank_fm_frozen = 0;
  std::vector<int> sizes, depths;
  std::vector<LevelRow> level_rows;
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

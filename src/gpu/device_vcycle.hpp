#pragma once

#include <cstdint>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct VCycleParams {
  int fold_at = 256;
  int max_levels = 40;
  double stack_stride = 1.5;  // > 1.0 composes intermediate vertex maps between kept frames
  double eps = 0.03;
  int refine_rounds = 8;
  int refine_patience = 3;
  int init_seeds = 6;
  int c_max_div = 320;
  double c_max_frac = 0.02;
  bool pfanout = true;
  bool use_localized_fm = true;
  bool community_coarsen = true;
  bool force_recursive = false;
  bool deep_mgp = true;  // Split MPI/NCCL communicators across recursive bisection branches
  bool prof = false;
  int vcycles = 12;  // hard cap; a gain under 1% stops the loop earlier
  double min_shrink_pct = 0.04;
  uint64_t seed = 1;
  int topo_beta = 0;       // >0 enables topology-aware inter-node penalty β
  int topo_node_size = 0;  // <=0 auto-uses dc.node_size when homogeneous
};

struct RankSkewStat {
  int64_t loc_min = 0, loc_max = 0, loc_sum = 0;
  int64_t inc_min = 0, inc_max = 0, inc_sum = 0;
  int64_t owned_min = 0, owned_max = 0, owned_sum = 0;
  int64_t hub_min = 0, hub_max = 0, hub_sum = 0;
};

struct DeepSplitStat {
  int depth = 0;
  int k = 0;
  int kl = 0;
  int kr = 0;
  int nr_l = 0;
  int nr_r = 0;
  int n_left = 0;
  int n_right = 0;
  double ms_left = 0.0;
  double ms_right = 0.0;
};

struct LevelStat {
  int vcycle = 0;
  int level = 0;
  int kept = 1;
  int n_in = 0;
  int n_out = 0;
  int nnets_out = 0;
  double ms_coarsen = 0.0;
  double ms_refine = 0.0;
  int64_t dev_bytes = 0;
  int64_t inc_pins = 0;
  int64_t inc_pins_min = 0;
  int64_t inc_pins_max = 0;
  int64_t owned_pins_max = 0;
  int64_t hub_pins_max = 0;
  int max_deg = 0;
  int net_le1 = 0;
  int net_sz2 = 0;
  int net_3_8 = 0;
  int net_9_64 = 0;
  int net_gt64 = 0;
  int net_sharded = 0;
};

struct VCycleStats {
  int levels = 0;
  int kept_frames = 0;
  int coarse_n = 0;
  int64_t final_cut = 0;
  int64_t w0 = 0;
  int64_t w1 = 0;
  bool balanced = false;
  double ms_coarsen = 0.0;
  double ms_init = 0.0;
  double ms_refine = 0.0;
  double ms_comm_det = 0.0;
  double ms_refine_finest = 0.0;
  double ms_final_rebal = 0.0;
  double ms_total = 0.0;
  int64_t peak_device_bytes = 0;
  RankSkewStat input_skew;
  CommProf comm_prof_self;
  CommProf comm_prof_max;
  std::vector<LevelStat> level_stats;
};

struct KWayStats {
  int k = 2;
  int64_t cut = 0;
  int64_t km1 = 0;
  double imb = 0.0;
  bool balanced = false;
  int coarse_n = 0;
  double ms_coarsen = 0.0;
  double ms_init = 0.0;
  double ms_refine = 0.0;
  double ms_comm_det = 0.0;
  double ms_refine_finest = 0.0;
  double ms_final_rebal = 0.0;
  double ms_total = 0.0;
  int64_t peak_device_bytes = 0;
  RankSkewStat input_skew;
  CommProf comm_prof_self;
  CommProf comm_prof_max;
  std::vector<LevelStat> level_stats;
  std::vector<DeepSplitStat> deep_splits;
};

// Execute multilevel GPU bisection V-cycle (coarsening, coarsest solve, uncoarsening + Jet refinement).
bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats = nullptr);

// Compute global k-way hypergraph cut, (k-1) connectivity (km1), and weight imbalance on GPU.
// When topo_beta > 0 and 2 <= topo_node_size < k <= 64, km1_out returns the topo-weighted objective
// Σ w_e * ((λ_parts - 1) + topo_beta * (λ_nodes - 1)); default 0 returns standard km1.
bool device_kway_metrics(const DeviceComm& dc, const DeviceDistGraph& g, int k, int64_t* cut_out,
                         int64_t* km1_out, double* imb_out, bool* bal_out, double eps,
                         int topo_beta = 0, int topo_node_size = 0);

// Assign global incidence degree vw[v] = max(1, deg(v)) on GPU (for SpMM/SpMV nnz balancing).
bool device_apply_degree_weights(const DeviceComm& dc, DeviceDistGraph* g);

struct BlockOrderStats {
  int64_t glob_pins = 0;
  int64_t min_pins = 0;
  int64_t max_pins = 0;
  int64_t cut = 0;
  int64_t km1 = 0;
  double nnz_skew = 1.0;
  double km1_per_nnz = 0.0;
  double km1_per_n = 0.0;
  double ms = 0.0;
};

// Fast pre-partition sanity check: exact cut/km1 and pin skew of the initial contiguous block
// partition part[v] = owner(v) without running coarsening or building a vertex halo.
bool device_block_order_stats(const DeviceComm& dc, const DeviceDistGraph& g,
                              BlockOrderStats* out);

// Partition graph into k parts on GPU (direct k-way V-cycle for 2 < k <= 64; recursive bisection otherwise).
bool device_partition_kway(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const VCycleParams& params, KWayStats* stats = nullptr);

}  // namespace gpu

#pragma once

#include <cstdint>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct VCycleParams {
  int fold_at = 256;
  int max_levels = 40;
  double stack_stride = 1.5;  // > 1.0 composes intermediate coarse maps to cut GPU HBM usage
  double eps = 0.03;
  int bins = 2;
  int refine_rounds = 8;
  int refine_patience = 3;
  int init_seeds = 6;
  int c_max_div = 320;
  double c_max_frac = 0.02;
  bool fanout = true;
  bool dedup = true;
  bool majority_owner = true;
  bool pfanout = true;
  bool community_coarsen = true;
  int vcycles = 2;
  double min_shrink_pct = 0.04;
  uint64_t seed = 1;
};

struct LevelStat {
  int level = 0;
  int n_in = 0;
  int n_out = 0;
  int nnets_out = 0;
  double ms_coarsen = 0.0;
  int64_t dev_bytes = 0;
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
  double ms_total = 0.0;
  int64_t peak_device_bytes = 0;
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
  double ms_total = 0.0;
  int64_t peak_device_bytes = 0;
};

// Complete GPU-resident multilevel hypergraph bisection V-cycle:
// coarsening -> coarsest GPU GGGP init -> uncoarsening + Jet refinement + Exscan rebalance.
bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats = nullptr);

// Compute global k-way hypergraph cut, (k-1) connectivity (km1), and weight imbalance on GPU.
bool device_kway_metrics(const DeviceComm& dc, const DeviceDistGraph& g, int k, int64_t* cut_out,
                         int64_t* km1_out, double* imb_out, bool* bal_out, double eps);

// Full GPU-resident recursive k-way partitioning (calls device_bisect_vcycle at each split).
bool device_partition_kway(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const VCycleParams& params, KWayStats* stats = nullptr);

}  // namespace gpu

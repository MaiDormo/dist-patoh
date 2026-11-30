#pragma once

#include <cstdint>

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
  bool pfanout = false;
  uint64_t seed = 1;
};

struct VCycleStats {
  int levels = 0;
  int kept_frames = 0;
  int coarse_n = 0;
  int64_t final_cut = 0;
  int64_t w0 = 0;
  int64_t w1 = 0;
  bool balanced = false;
};

// Complete GPU-resident multilevel hypergraph bisection V-cycle:
// coarsening -> coarsest GPU GGGP init -> uncoarsening + Jet refinement + Exscan rebalance.
bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats = nullptr);

}  // namespace gpu

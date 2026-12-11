#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_refine.hpp"

namespace gpu {

// Result of one annealed log-sum-exp range refinement (k = 2).
// `cut` / `w0` / `w1` / `balanced` describe the partition left in `g->part`
// when `ran` is true. `skip` is a stable literal when the pass did not run.
struct LseRangeResult {
  bool ran = false;
  const char* skip = nullptr;
  int64_t cut = 0;
  int64_t w0 = 0;
  int64_t w1 = 0;
  bool balanced = false;
  int best_threshold = -1;  // 1..17, index k in threshold k/18
  int n_moved = 0;          // vertices that left their initial 0/1 label by > 0.02
  double mean_x = 0.0;
};

// Annealed Lovász net-range smoothing on the current 0/1 labeling.
// Thirty Jacobi steps, tau from 1 down to 0.05, then a 17-point threshold
// sweep. Each threshold is rebalanced and scored with the exact 2-way cut.
// The best balanced labeling (or the lowest cut, if none is balanced) is
// written back to `g->part`.
//
// np = 1 only. Larger communicators return ran == false and skip == "nranks"
// and leave g->part unchanged. Production refinement does not call this.
bool device_lse_range_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                             LseRangeResult* out);

}  // namespace gpu

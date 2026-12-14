#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct CoarsenParams {
  int c_max = 16;
  uint64_t seed = 1;
  int pass_seed = 0;
  bool locked_direct = false;
};

struct CoarsenOutput {
  DeviceDistGraph coarse;
  DevBuf<int> coarse_of;  // [fine.loc], maps local fine vertex li -> coarse vertex ID
  int ncoarse = 0;
  bool shrunk = false;
};

// Modularity-weighted label propagation on small nets. Writes g->comm_id.
bool device_detect_communities(const DeviceComm& dc, DeviceDistGraph* g, int sweeps, uint64_t seed);

// Perform one full GPU-resident coarsening + arbitration + parent-contraction + remap (+ dedup)
// step.
bool device_coarsen_once(const DeviceComm& dc, const DeviceDistGraph& g,
                         const CoarsenParams& params, CoarsenOutput* out);

}  // namespace gpu

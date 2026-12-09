#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_refine.hpp"

namespace gpu {

// Hub-aware multi-pocket localized FM refinement for 2-way bisection (cut objective).
// Supports both Regime A (replicated multi-start on small/mid levels) and Regime B
// (distributed per-rank conflict-free color waves with exact global net-state sync).
// Strictly monotonic: never worsens a balanced cut.
bool device_localized_fm_bisect(const DeviceComm& dc, DeviceDistGraph* g,
                                const RefineParams& params,
                                const DeviceComm* self_dc_opt = nullptr);

// Hub-aware multi-pocket localized FM refinement for direct k-way (2 <= k <= 64, km1 objective).
// Delegates to device_localized_fm_bisect when k == 2.
bool device_localized_fm_kway(const DeviceComm& dc, DeviceDistGraph* g, int k,
                              const RefineParams& params,
                              const DeviceComm* self_dc_opt = nullptr);

}  // namespace gpu

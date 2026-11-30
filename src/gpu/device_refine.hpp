#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct RefineParams {
  double eps = 0.03;
  int bins = 2;
  int rounds = 8;
  int patience = 3;
  uint64_t seed = 1;
  bool pfanout = false;
};

// Compute global vertex weights in partition 0 and partition 1.
bool device_part_weights(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* w0_out,
                         int64_t* w1_out);

// Compute global hyperedge cut weight (sum of weights of nets spanning both partitions 0 and 1).
bool device_cut_connectivity(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* cut_out);

// Synchronize owned_sig0/1, hub_sig0/1, and g0_flat/g1_flat on GPU from current `g->part`.
bool device_refresh_ghosts(const DeviceComm& dc, DeviceDistGraph* g, int bins = 2);

// Distributed Jet 64-bucket Exscan rebalance on GPU.
bool device_rebalance(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                      int* moved_out = nullptr);

// Distributed Jet iterative parallel refinement (explore waves + rebalance + afterburner).
bool device_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                       int* moved_out = nullptr);

// Multi-start GPU GGGP wave initial bisection + Jet polish on `g`.
bool device_init_bisect(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                        int nseeds = 6);

}  // namespace gpu

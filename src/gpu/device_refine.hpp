#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct RefineParams {
  double eps = 0.03;
  int rounds = 8;
  int patience = 3;
  uint64_t seed = 1;
  bool pfanout = false;
  int topo_beta = 0;       // >0 penalizes inter-node span: cost = w * ((λ_parts-1) + β*(λ_nodes-1))
  int topo_node_size = 0;  // GPUs per node S for topo_beta (active when 2 <= S < k <= 64)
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
bool device_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params);

// Direct k-way GPU rebalance (for 2 <= k <= 64) using exact (k-1) gain buckets.
bool device_kway_rebalance(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const RefineParams& params, int* moved_out = nullptr);

// Direct k-way GPU Jet refinement (for 2 <= k <= 64) optimizing exact (k-1) connectivity.
bool device_kway_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, int k,
                            const RefineParams& params);

// Multi-start GPU GGGP wave initial bisection + Jet polish on `g`.
bool device_init_bisect(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                        int nseeds = 6);

// Run batched GPU Spectral/Dipole/GGGP + exact 2-way FM on replicated single-rank graphs
// (when eligible via device_can_replicate_coarsest) and broadcast the lowest-cut balanced result;
// otherwise execute distributed device_init_bisect / device_jet_refine.
bool device_init_bisect_replicated(const DeviceComm& dc, DeviceDistGraph* g,
                                   const RefineParams& params, int nseeds = 6,
                                   bool locked_part = false,
                                   const DeviceComm* self_dc_opt = nullptr);

}  // namespace gpu

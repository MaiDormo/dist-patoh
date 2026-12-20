#pragma once
// Internal helpers shared across device_vcycle.cu, device_vcycle_extract.cu,
// and device_vcycle_metrics.cu.

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_vcycle.hpp"

namespace gpu {
namespace vcycle_internal {

// --- Telemetry & Metrics (device_vcycle_metrics.cu) ---
bool compute_rank_skew(const DeviceComm& dc, const DeviceDistGraph& g, RankSkewStat* out);

bool gather_comm_prof(const DeviceComm& dc, const CommProf& self_p, CommProf* out_self,
                      CommProf* out_max);

bool collect_sub_deep_splits(const DeviceComm& dc, int nr_l, int my_side,
                             const std::vector<DeepSplitStat>& sub_splits,
                             std::vector<DeepSplitStat>* out_all);

bool compute_total_vertex_weight(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* tot_out);

int64_t compute_global_inc_pins(const DeviceComm& dc, const DeviceDistGraph& g);

void launch_sum_kway_weights(cudaStream_t st, int loc, int k, const int* vw_loc,
                             const int* part_loc, unsigned long long* kw);

// --- Side-Subgraph Extraction (device_vcycle_extract.cu) ---
bool extract_replicated_side_subgraph(const DeviceComm& dc, const DeviceDistGraph& g, int keep_side,
                                      DevBuf<int>* d_loc_map, DeviceDistGraph* out_sub);

bool compact_flagged_subgraph(const DeviceComm& dc, const DeviceDistGraph& g, int loc, int loc_keep,
                              const int* d_flag, const int64_t* d_slot_ptr, DevBuf<int>* d_loc_map,
                              DeviceDistGraph* out_sub);

bool extract_side_subgraph(const DeviceComm& dc, const DeviceDistGraph& g, int keep_side,
                           DevBuf<int>* d_loc_map, DeviceDistGraph* out_sub);

bool compute_pin_balanced_sub_v0(const DeviceComm& dc, int n_tot, const std::vector<int>& seg_pref,
                                 int loc, const int64_t* d_inc_ptr, const int* d_flag,
                                 const int64_t* d_slot_ptr, int out_nranks,
                                 std::vector<int>* v0_out, int64_t* out_tot_pins = nullptr,
                                 int64_t* out_old_max_pins = nullptr,
                                 int64_t* out_est_max_pins = nullptr);

bool extract_side_subgraph_for_subcomm(const DeviceComm& dc, const DeviceDistGraph& g,
                                       int keep_side, int r_start, int sub_nr,
                                       DevBuf<int>* d_loc_map, int* n_sub_out,
                                       std::vector<int>* v0_full_out, DeviceDistGraph* out_sub);

}  // namespace vcycle_internal
}  // namespace gpu

#include "mpi/mpi_cuda_kernels.hpp"

bool dist_cuda_available() { return false; }

GpuClusterGraph::~GpuClusterGraph() = default;

bool GpuClusterGraph::upload(int, int, int, uint64_t, const int*, const int*,
                             const int*, const int*, const int64_t*, const int*) {
  return false;
}

bool GpuClusterGraph::propose(int, int, int, int, const int*, const int*,
                              std::vector<int>&, std::vector<int64_t>&,
                              std::vector<uint8_t>&, int, bool, bool) {
  return false;
}

bool GpuClusterGraph::apply_merges(int, int, const int*, const int*) {
  return false;
}

bool GpuClusterGraph::patch_proposals(int, int, const int*, const int*, const int64_t*) {
  return false;
}

bool GpuClusterGraph::arb_prepare_and_pack(int, int, int, int, int, int, int, int,
                                           uint64_t, const int*, const int*, const int*,
                                           bool, bool, int, std::vector<int>&,
                                           std::vector<int>&, int*, bool) {
  return false;
}

bool GpuClusterGraph::arb_arbitrate_incoming(int, int, int, int, int, uint64_t,
                                             const int*, int, bool, int*,
                                             std::vector<int>&, std::vector<int>&,
                                             int*, bool) {
  return false;
}

bool GpuClusterGraph::arb_collect_local_pairs(int, int, int, int, const int*, int,
                                              bool, int*, std::vector<int>&,
                                              std::vector<int>&) {
  return false;
}

bool GpuClusterGraph::apply_merges_and_stats(int, int, int, int, const int*, const int*,
                                             bool, int*, int*, int64_t&, int&) {
  return false;
}

bool GpuClusterGraph::download_pw(int, int*, int*) {
  return false;
}

GpuJetGraph::~GpuJetGraph() = default;

bool GpuJetGraph::upload(int, int, const int*, const int*, const int*) {
  return false;
}

bool GpuJetGraph::eval_gains(int, int, const uint8_t*, const uint8_t*,
                             const uint8_t*, std::vector<int>&,
                             std::vector<uint8_t>&, bool, int) {
  return false;
}

GpuDetJetSim::~GpuDetJetSim() = default;

bool GpuDetJetSim::upload(int, int, const int*, const int*, const int*,
                          const int*, const int*, const uint8_t*) {
  return false;
}

bool GpuDetJetSim::eval_pass(const uint8_t*, std::vector<int>&) {
  return false;
}

bool dist_cuda_stage_alltoallv_prep(int, const int*, int, int**, int**) {
  return false;
}

bool dist_cuda_stage_alltoallv_finish(int, int*) {
  return false;
}

bool dist_cuda_comm_ensure(int, int, int**, int**) {
  return false;
}

bool dist_cuda_sort_u64_u32(int, uint64_t*, uint32_t*) {
  return false;
}

bool dist_cuda_build_inc_from_pairs(int, int64_t, const uint64_t*,
                                    std::vector<int64_t>&, std::vector<int>&) {
  return false;
}

bool dist_cuda_remap_small_owned(int, int, int, int, bool, const int*, const int*,
                                 int, const int64_t*, const int*,
                                 std::vector<int>&, std::vector<uint64_t>&,
                                 std::vector<int>&, std::vector<int64_t>&,
                                 std::vector<int>&) {
  return false;
}

bool dist_cuda_kway_best_moves(int, int, int, int, const int*, const int*,
                               const int*, const uint64_t*, const int*, int,
                               std::vector<int>&, std::vector<int>&) {
  return false;
}

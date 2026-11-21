#include "mpi_cuda_kernels.hpp"

bool dist_cuda_available() { return false; }

GpuClusterGraph::~GpuClusterGraph() = default;

bool GpuClusterGraph::upload(int, int, int, uint64_t, const int*, const int*,
                             const int*, const int*, const int64_t*, const int*) {
  return false;
}

bool GpuClusterGraph::propose(int, int, int, int, const int*, const int*,
                              std::vector<int>&, std::vector<int64_t>&,
                              std::vector<uint8_t>&, int) {
  return false;
}

GpuJetGraph::~GpuJetGraph() = default;

bool GpuJetGraph::upload(int, int, const int*, const int*, const int*) {
  return false;
}

bool GpuJetGraph::eval_gains(int, int, const uint8_t*, const uint8_t*,
                             const uint8_t*, std::vector<int>&,
                             std::vector<uint8_t>&) {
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

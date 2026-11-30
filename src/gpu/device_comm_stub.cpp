#include "gpu/device_comm.hpp"

namespace gpu {

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
  dc->comm = MPI_COMM_NULL;
  dc->rank = 0;
  dc->nranks = 1;
  dc->single_node = true;
  dc->has_nccl = false;
  dc->has_cuda_mpi = false;
  dc->active_mode = CommMode::HostFallback;
  dc->stream = nullptr;
  dc->nccl_comm = nullptr;
}

bool init_device_comm(MPI_Comm, DeviceComm*, CommMode) { return false; }

bool device_alltoallv(const DeviceComm&, const DevBuf<int>&, const std::vector<int>&, DevBuf<int>&,
                      std::vector<int>&) {
  return false;
}

bool device_alltoallv(const DeviceComm&, const DevBuf<int64_t>&, const std::vector<int>&,
                      DevBuf<int64_t>&, std::vector<int>&) {
  return false;
}

bool device_allreduce_sum(const DeviceComm&, DevBuf<int>&) { return false; }

bool device_allreduce_sum(const DeviceComm&, DevBuf<int64_t>&) { return false; }

bool device_allgatherv(const DeviceComm&, const DevBuf<int>&, DevBuf<int>&) { return false; }

bool device_allgatherv(const DeviceComm&, const DevBuf<int64_t>&, DevBuf<int64_t>&) {
  return false;
}

}  // namespace gpu

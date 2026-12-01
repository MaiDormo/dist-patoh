#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct DeviceComm;
void device_comm_destroy(DeviceComm* dc);

// Move-only RAII wrapper owning an MPI communicator, CUDA stream, and NCCL
// communicator
struct DeviceComm {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int nranks = 1;
  cudaStream_t stream = nullptr;
  ncclComm_t nccl_comm = nullptr;
  mutable std::vector<std::pair<void*, size_t>> free_pool;

  DeviceComm() = default;
  ~DeviceComm() { reset(); }

  DeviceComm(const DeviceComm&) = delete;
  DeviceComm& operator=(const DeviceComm&) = delete;

  DeviceComm(DeviceComm&& other) noexcept
      : comm(std::exchange(other.comm, MPI_COMM_NULL)),
        rank(std::exchange(other.rank, 0)),
        nranks(std::exchange(other.nranks, 1)),
        stream(std::exchange(other.stream, nullptr)),
        nccl_comm(std::exchange(other.nccl_comm, nullptr)),
        free_pool(std::move(other.free_pool)) {}

  DeviceComm& operator=(DeviceComm&& other) noexcept {
    if (this != &other) {
      reset();
      comm = std::exchange(other.comm, MPI_COMM_NULL);
      rank = std::exchange(other.rank, 0);
      nranks = std::exchange(other.nranks, 1);
      stream = std::exchange(other.stream, nullptr);
      nccl_comm = std::exchange(other.nccl_comm, nullptr);
      free_pool = std::move(other.free_pool);
    }
    return *this;
  }

  void reset() { device_comm_destroy(this); }
};

// Initialize GPU communicator from an MPI_Comm (must reset() / go out of scope
// before MPI_Finalize)
bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out);

// NCCL collective operations purely on GPU DevBufs (with np == 1 local copy
// shortcut)
bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts);

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<double>& buf);
bool device_allreduce_max(const DeviceComm& dc, DevBuf<uint32_t>& buf);

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<uint32_t>& send, DevBuf<uint32_t>& recv);

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root);

}  // namespace gpu

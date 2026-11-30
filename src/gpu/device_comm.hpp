#pragma once

#include <mpi.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {

enum class CommMode {
  Auto = 0,         // pick fastest supported tier (NCCL intra-node > CUDA-aware MPI > Host)
  Nccl = 1,         // force NCCL (fails init if unavailable or multi-node without IB NCCL)
  CudaMpi = 2,      // force passing device pointers straight to MPI_Alltoallv / MPI_Allreduce
  HostFallback = 3  // stage D2H -> host MPI -> H2D (always works, used as parity baseline)
};

struct DeviceComm;
void device_comm_destroy(DeviceComm* dc);

// Move-only RAII wrapper owning an MPI communicator slice, CUDA stream, and optional ncclComm_t
struct DeviceComm {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int nranks = 1;
  bool single_node = true;
  bool has_nccl = false;
  bool has_cuda_mpi = false;
  CommMode active_mode = CommMode::HostFallback;

  // Opaque pointers (cast to cudaStream_t / ncclComm_t inside device_comm.cu)
  void* stream = nullptr;
  void* nccl_comm = nullptr;

  DeviceComm() = default;
  ~DeviceComm() { reset(); }

  DeviceComm(const DeviceComm&) = delete;
  DeviceComm& operator=(const DeviceComm&) = delete;

  DeviceComm(DeviceComm&& other) noexcept
      : comm(std::exchange(other.comm, MPI_COMM_NULL)),
        rank(std::exchange(other.rank, 0)),
        nranks(std::exchange(other.nranks, 1)),
        single_node(other.single_node),
        has_nccl(std::exchange(other.has_nccl, false)),
        has_cuda_mpi(std::exchange(other.has_cuda_mpi, false)),
        active_mode(other.active_mode),
        stream(std::exchange(other.stream, nullptr)),
        nccl_comm(std::exchange(other.nccl_comm, nullptr)) {}

  DeviceComm& operator=(DeviceComm&& other) noexcept {
    if (this != &other) {
      reset();
      comm = std::exchange(other.comm, MPI_COMM_NULL);
      rank = std::exchange(other.rank, 0);
      nranks = std::exchange(other.nranks, 1);
      single_node = other.single_node;
      has_nccl = std::exchange(other.has_nccl, false);
      has_cuda_mpi = std::exchange(other.has_cuda_mpi, false);
      active_mode = other.active_mode;
      stream = std::exchange(other.stream, nullptr);
      nccl_comm = std::exchange(other.nccl_comm, nullptr);
    }
    return *this;
  }

  void reset() { device_comm_destroy(this); }
};

// Initialize GPU communicator from an existing MPI_Comm (call BEFORE any collectives;
// must go out of scope / reset() BEFORE MPI_Finalize)
bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, CommMode requested = CommMode::Auto);

// Variable-size all-to-all exchange purely on GPU DevBufs
bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts);
bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int>& recv_counts);

// In-place sum across all GPUs in dc
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf);

// Variable-size all-gather onto every GPU in dc
bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv);

}  // namespace gpu

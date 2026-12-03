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

// Move-only RAII wrapper owning an MPI communicator, CUDA stream, NCCL
// communicators (flat + optional homogeneous two-tier node/bridge), RMA count
// windows, and device buffer pool.
struct DeviceComm {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int nranks = 1;
  cudaStream_t stream = nullptr;
  ncclComm_t nccl_comm = nullptr;

  // Homogeneous multi-node topology (node_size >= 2, num_nodes >= 2, contiguous ranks)
  MPI_Comm node_comm = MPI_COMM_NULL;
  MPI_Comm bridge_comm = MPI_COMM_NULL;
  ncclComm_t node_nccl = nullptr;
  ncclComm_t bridge_nccl = nullptr;
  int node_id = 0;
  int local_rank = 0;
  int node_size = 1;
  int num_nodes = 1;
  bool homogeneous_nodes = false;

  // Collective routing controls: -1 = auto, 0 = off, 1 = force on
  int rma_counts_mode = -1;
  int two_tier_mode = -1;

  // Persistent one-sided RMA windows for O(nnz) receive-count exchange
  mutable MPI_Win rma_win = MPI_WIN_NULL;
  mutable int64_t* rma_buf = nullptr;
  mutable MPI_Win rma_bridge_win = MPI_WIN_NULL;
  mutable int64_t* rma_bridge_buf = nullptr;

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
        node_comm(std::exchange(other.node_comm, MPI_COMM_NULL)),
        bridge_comm(std::exchange(other.bridge_comm, MPI_COMM_NULL)),
        node_nccl(std::exchange(other.node_nccl, nullptr)),
        bridge_nccl(std::exchange(other.bridge_nccl, nullptr)),
        node_id(std::exchange(other.node_id, 0)),
        local_rank(std::exchange(other.local_rank, 0)),
        node_size(std::exchange(other.node_size, 1)),
        num_nodes(std::exchange(other.num_nodes, 1)),
        homogeneous_nodes(std::exchange(other.homogeneous_nodes, false)),
        rma_counts_mode(std::exchange(other.rma_counts_mode, -1)),
        two_tier_mode(std::exchange(other.two_tier_mode, -1)),
        rma_win(std::exchange(other.rma_win, MPI_WIN_NULL)),
        rma_buf(std::exchange(other.rma_buf, nullptr)),
        rma_bridge_win(std::exchange(other.rma_bridge_win, MPI_WIN_NULL)),
        rma_bridge_buf(std::exchange(other.rma_bridge_buf, nullptr)),
        free_pool(std::move(other.free_pool)) {}

  DeviceComm& operator=(DeviceComm&& other) noexcept {
    if (this != &other) {
      reset();
      comm = std::exchange(other.comm, MPI_COMM_NULL);
      rank = std::exchange(other.rank, 0);
      nranks = std::exchange(other.nranks, 1);
      stream = std::exchange(other.stream, nullptr);
      nccl_comm = std::exchange(other.nccl_comm, nullptr);
      node_comm = std::exchange(other.node_comm, MPI_COMM_NULL);
      bridge_comm = std::exchange(other.bridge_comm, MPI_COMM_NULL);
      node_nccl = std::exchange(other.node_nccl, nullptr);
      bridge_nccl = std::exchange(other.bridge_nccl, nullptr);
      node_id = std::exchange(other.node_id, 0);
      local_rank = std::exchange(other.local_rank, 0);
      node_size = std::exchange(other.node_size, 1);
      num_nodes = std::exchange(other.num_nodes, 1);
      homogeneous_nodes = std::exchange(other.homogeneous_nodes, false);
      rma_counts_mode = std::exchange(other.rma_counts_mode, -1);
      two_tier_mode = std::exchange(other.two_tier_mode, -1);
      rma_win = std::exchange(other.rma_win, MPI_WIN_NULL);
      rma_buf = std::exchange(other.rma_buf, nullptr);
      rma_bridge_win = std::exchange(other.rma_bridge_win, MPI_WIN_NULL);
      rma_bridge_buf = std::exchange(other.rma_bridge_buf, nullptr);
      free_pool = std::move(other.free_pool);
    }
    return *this;
  }

  void reset() { device_comm_destroy(this); }
};

// Initialize GPU communicator from an MPI_Comm (must reset() / go out of scope
// before MPI_Finalize). forced_node_size == 0 auto-detects via MPI_COMM_TYPE_SHARED.
bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, int forced_node_size = 0,
                      int rma_counts_mode = -1, int two_tier_mode = -1);

// NCCL collective operations purely on GPU DevBufs (with np == 1 local copy
// shortcut). Supports int64_t displacements, sparse RMA count windows, and
// homogeneous two-tier (NVLink node_comm -> multi-NIC bridge_comm) routing.
bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts);

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int>& recv,
                      std::vector<int64_t>& recv_counts);

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int64_t>& recv_counts);

// Fast path when `recv_counts` is already known on every rank (e.g., precomputed halo,
// boundary-net, or hub plans, or the reply phase of a symmetric gather). Skips the host
// count-exchange collective on the flat path while preserving two-tier routing when active.
bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int>& recv);

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int64_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int64_t>& recv);

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<double>& buf);
bool device_allreduce_max(const DeviceComm& dc, DevBuf<uint32_t>& buf);

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<uint32_t>& send, DevBuf<uint32_t>& recv);

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root);

}  // namespace gpu

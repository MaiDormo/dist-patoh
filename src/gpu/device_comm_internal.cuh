#pragma once
// Internal helpers shared across device_comm.cu, device_comm_twotier.cu, and device_comm_pool.cu.

#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#include "gpu/device_comm.hpp"

namespace gpu {

namespace detail {

std::mutex& active_comms_mu();
std::vector<const DeviceComm*>& active_comms();
void register_device_comm(const DeviceComm* dc);

}  // namespace detail

namespace comm_internal {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

enum class ElemKind { U8, U16, I32, I64, F64 };

inline size_t elem_bytes(ElemKind k) {
  if (k == ElemKind::U8) return sizeof(uint8_t);
  if (k == ElemKind::U16) return sizeof(uint16_t);
  return (k == ElemKind::I64 || k == ElemKind::F64) ? sizeof(int64_t) : sizeof(int);
}

inline ncclDataType_t to_nccl_type(ElemKind k) {
  if (k == ElemKind::U8 || k == ElemKind::U16) return ncclUint8;
  if (k == ElemKind::I64) return ncclInt64;
  if (k == ElemKind::F64) return ncclFloat64;
  return ncclInt32;
}

inline size_t nccl_elem_mult(ElemKind k) { return (k == ElemKind::U16) ? 2ULL : 1ULL; }

inline MPI_Datatype to_mpi_type(ElemKind k) {
  if (k == ElemKind::U8) return MPI_UINT8_T;
  if (k == ElemKind::U16) return MPI_UINT16_T;
  if (k == ElemKind::I64) return MPI_INT64_T;
  if (k == ElemKind::F64) return MPI_DOUBLE;
  return MPI_INT;
}

inline bool check_all_ranks(MPI_Comm comm, int nranks, bool local_ok) {
  int val = local_ok ? 1 : 0;
  if (nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &val, 1, MPI_INT, MPI_MIN, comm);
  return val != 0;
}

inline bool exclusive_scan_counts_i64(const std::vector<int64_t>& counts,
                                      std::vector<int64_t>* disp_out, int64_t* total_out) {
  disp_out->assign(counts.size(), 0);
  int64_t acc = 0;
  for (size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] < 0 || acc > std::numeric_limits<int64_t>::max() - counts[i]) {
      return false;
    }
    (*disp_out)[i] = acc;
    acc += counts[i];
  }
  *total_out = acc;
  return true;
}

inline bool should_use_rma_counts(int mode, int comm_size) {
  if (comm_size <= 1) return false;
  if (mode == 0) return false;
  if (mode > 0) return true;
  return comm_size >= 32;
}

constexpr int64_t kTwoTierMinBytes = 256LL << 10;

inline bool should_try_two_tier_topo(const DeviceComm& dc) {
  const bool rails =
      dc.host_comm ? (dc.node_comm != MPI_COMM_NULL && dc.bridge_comm != MPI_COMM_NULL)
      : dc.bridge_mpi ? (dc.node_nccl != nullptr && dc.bridge_comm != MPI_COMM_NULL)
                      : (dc.node_nccl != nullptr && dc.bridge_nccl != nullptr);
  if (!dc.homogeneous_nodes || !rails) return false;
  if (dc.two_tier_mode == 0) return false;
  if (dc.bridge_mpi) return true;
  if (dc.two_tier_mode > 0) return true;
  return dc.nranks >= 16 && dc.num_nodes >= 2 && dc.node_size >= 2;
}

inline bool should_use_two_tier_coll(const DeviceComm& dc) {
  const bool rails =
      dc.host_comm ? (dc.node_comm != MPI_COMM_NULL && dc.bridge_comm != MPI_COMM_NULL)
      : dc.bridge_mpi ? (dc.node_nccl != nullptr && dc.bridge_comm != MPI_COMM_NULL)
                      : (dc.node_nccl != nullptr && dc.bridge_nccl != nullptr);
  if (!dc.homogeneous_nodes || !rails) return false;
  if (dc.two_tier_mode == 0) return false;
  return true;
}

struct PackedTwoTierIdx;

bool exchange_count_blocks_i64(MPI_Comm comm, int rank, int nr, int block_len, int rma_mode,
                               MPI_Win* win_slot, int64_t** buf_slot,
                               const int64_t* send_blocks, const int64_t* peer_totals,
                               int64_t* recv_blocks);

bool nccl_p2p_exchange(ncclComm_t comm, cudaStream_t stream, int rank, int nranks, ElemKind kind,
                       const void* d_send, const std::vector<int64_t>& sc,
                       const std::vector<int64_t>& sdisp, void* d_recv,
                       const std::vector<int64_t>& rc, const std::vector<int64_t>& rdisp);

bool compute_two_tier_plan(const DeviceComm& dc, const std::vector<int64_t>& unit_send_counts,
                           bool compute_glob_sum, TwoTierA2APlan* plan,
                           PackedTwoTierIdx* host_idx_out = nullptr);

bool exec_two_tier_plan(const DeviceComm& dc, const TwoTierA2APlan& plan, int mult,
                        const void* d_send, ElemKind kind,
                        bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx,
                        bool count_known = false);

bool alltoallv_two_tier(const DeviceComm& dc, const void* d_send,
                        const std::vector<int64_t>& send_counts,
                        std::vector<int64_t>& recv_counts, ElemKind kind,
                        bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx,
                        bool count_known = false);

void note_host_peer(const DeviceComm& dc, int dst, int64_t bytes);

bool host_alltoallv_device(const DeviceComm& dc, const void* d_send,
                           const std::vector<int64_t>& sc, const std::vector<int64_t>& sdisp,
                           int64_t total_send, void* d_recv, const std::vector<int64_t>& rc,
                           const std::vector<int64_t>& rdisp, int64_t total_recv, size_t esz);

bool host_allreduce_sum(const DeviceComm& dc, void* d_buf, size_t count, ElemKind kind);

bool host_dev_allgather_on_comm(const DeviceComm& dc, MPI_Comm comm, int lrank, int lsize,
                                const void* d_send, int64_t sc_elems, void* d_recv,
                                const std::vector<int64_t>& rc_elems,
                                const std::vector<int64_t>& rd_elems, int64_t total_elems,
                                size_t esz, int world_base, int world_scale);

bool pinned_mpi_p2p_exchange(const DeviceComm& dc, MPI_Comm comm, int lrank, int lsize,
                             const void* d_send, const std::vector<int64_t>& sc_elems,
                             const std::vector<int64_t>& sd_elems, void* d_recv,
                             const std::vector<int64_t>& rc_elems,
                             const std::vector<int64_t>& rd_elems, size_t esz,
                             bool broadcast_send = false, int64_t broadcast_sc_elems = 0);

bool pinned_mpi_allreduce_on(const DeviceComm& dc, MPI_Comm comm, void* d_buf, size_t count,
                             ElemKind kind);

bool pinned_mpi_broadcast_on(const DeviceComm& dc, MPI_Comm comm, int lrank, int root,
                             void* d_buf, size_t count);

bool allreduce_two_tier(const DeviceComm& dc, void* d_buf, size_t count, ElemKind kind,
                        ncclRedOp_t op);

bool allgatherv_two_tier(const DeviceComm& dc, const void* d_send, int64_t sc,
                         const std::vector<int64_t>& rc, int64_t total, ElemKind kind,
                         void* d_recv);

bool broadcast_two_tier(const DeviceComm& dc, void* d_buf, size_t count, int root);

}  // namespace comm_internal

}  // namespace gpu

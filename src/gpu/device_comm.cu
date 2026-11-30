#include <cuda_runtime.h>
#include <nccl.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_comm.hpp"

namespace {

enum class ElemKind { I32, U32, I64, F64 };

size_t elem_bytes(ElemKind k) {
  return (k == ElemKind::I64 || k == ElemKind::F64) ? sizeof(int64_t) : sizeof(int);
}

ncclDataType_t to_nccl_type(ElemKind k) {
  if (k == ElemKind::I64) return ncclInt64;
  if (k == ElemKind::F64) return ncclFloat64;
  if (k == ElemKind::U32) return ncclUint32;
  return ncclInt32;
}

bool check_all_ranks(MPI_Comm comm, int nranks, bool local_ok) {
  int val = local_ok ? 1 : 0;
  if (nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &val, 1, MPI_INT, MPI_MIN, comm);
  return val != 0;
}

std::vector<int> exclusive_scan_counts(const std::vector<int>& counts, int& total_out) {
  std::vector<int> disp(counts.size(), 0);
  int acc = 0;
  for (size_t i = 0; i < counts.size(); ++i) {
    disp[i] = acc;
    acc += counts[i];
  }
  total_out = acc;
  return disp;
}

template <typename T>
bool ensure_devbuf_cb(void* ctx, size_t n, void** out_ptr) {
  auto* buf = static_cast<gpu::DevBuf<T>*>(ctx);
  if (!buf->ensure(n)) return false;
  *out_ptr = buf->ptr;
  return true;
}

bool alltoallv_raw(const gpu::DeviceComm& dc, const void* d_send,
                   const std::vector<int>& send_counts, std::vector<int>& recv_counts,
                   ElemKind kind, bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                   void* recv_ctx) {
  if ((int)send_counts.size() != dc.nranks) return false;
  size_t esz = elem_bytes(kind);

  // Trade 1 int per peer so every rank knows the exact receive size before
  // allocating
  recv_counts.assign((size_t)dc.nranks, 0);
  if (dc.nranks == 1) {
    recv_counts[0] = send_counts[0];
  } else if (MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT,
                          dc.comm) != MPI_SUCCESS) {
    return false;
  }

  int total_send = 0, total_recv = 0;
  std::vector<int> sdisp = exclusive_scan_counts(send_counts, total_send);
  std::vector<int> rdisp = exclusive_scan_counts(recv_counts, total_recv);

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total_recv, &d_recv)) return false;
  if (total_send == 0 && total_recv == 0) return true;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total_recv * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (!dc.nccl_comm) return false;
  ncclDataType_t dtype = to_nccl_type(kind);
  const char* sbytes = static_cast<const char*>(d_send);
  char* rbytes = static_cast<char*>(d_recv);

  // Local self-slice skips NCCL
  if (send_counts[(size_t)dc.rank] > 0) {
    if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)dc.rank] * esz,
                        sbytes + (size_t)sdisp[(size_t)dc.rank] * esz,
                        (size_t)send_counts[(size_t)dc.rank] * esz, cudaMemcpyDeviceToDevice,
                        dc.stream) != cudaSuccess) {
      return false;
    }
  }

  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r == dc.rank) continue;
    if (send_counts[(size_t)r] > 0) {
      n_ok =
          n_ok && (ncclSend(sbytes + (size_t)sdisp[(size_t)r] * esz, (size_t)send_counts[(size_t)r],
                            dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
    if (recv_counts[(size_t)r] > 0) {
      n_ok =
          n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz, (size_t)recv_counts[(size_t)r],
                            dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  return cudaStreamSynchronize(dc.stream) == cudaSuccess;
}

bool allreduce_raw(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind,
                   ncclRedOp_t op) {
  if (count == 0 || dc.nranks <= 1) return true;
  if (!d_buf || !dc.nccl_comm) return false;
  if (ncclAllReduce(d_buf, d_buf, count, to_nccl_type(kind), op, dc.nccl_comm, dc.stream) !=
      ncclSuccess) {
    return false;
  }
  return cudaStreamSynchronize(dc.stream) == cudaSuccess;
}

bool allgatherv_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count, ElemKind kind,
                    bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  size_t esz = elem_bytes(kind);
  int sc = (int)send_count;
  std::vector<int> rc((size_t)dc.nranks, 0);
  if (dc.nranks == 1) {
    rc[0] = sc;
  } else if (MPI_Allgather(&sc, 1, MPI_INT, rc.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  int total = 0;
  std::vector<int> rdisp = exclusive_scan_counts(rc, total);

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total, &d_recv)) return false;
  if (total == 0) return true;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (!dc.nccl_comm) return false;
  ncclDataType_t dtype = to_nccl_type(kind);
  const char* sbytes = static_cast<const char*>(d_send);
  char* rbytes = static_cast<char*>(d_recv);

  if (sc > 0) {
    if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)dc.rank] * esz, sbytes, (size_t)sc * esz,
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      return false;
    }
  }
  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r == dc.rank) continue;
    if (sc > 0) {
      n_ok =
          n_ok && (ncclSend(sbytes, (size_t)sc, dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
    if (rc[(size_t)r] > 0) {
      n_ok = n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz, (size_t)rc[(size_t)r],
                               dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  return cudaStreamSynchronize(dc.stream) == cudaSuccess;
}

}  // namespace

namespace gpu {

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
  if (dc->nccl_comm) {
    ncclCommDestroy(dc->nccl_comm);
    dc->nccl_comm = nullptr;
  }
  if (dc->stream) {
    cudaStreamDestroy(dc->stream);
    dc->stream = nullptr;
  }
  if (dc->comm != MPI_COMM_NULL) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) MPI_Comm_free(&dc->comm);
    dc->comm = MPI_COMM_NULL;
  }
  dc->rank = 0;
  dc->nranks = 1;
}

bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out) {
  if (!out || parent_comm == MPI_COMM_NULL) return false;
  DeviceComm tmp;
  if (MPI_Comm_dup(parent_comm, &tmp.comm) != MPI_SUCCESS) return false;
  MPI_Comm_rank(tmp.comm, &tmp.rank);
  MPI_Comm_size(tmp.comm, &tmp.nranks);

  if (!check_all_ranks(tmp.comm, tmp.nranks, cudaStreamCreate(&tmp.stream) == cudaSuccess)) {
    return false;
  }

  if (tmp.nranks > 1) {
    ncclUniqueId uid{};
    bool uid_ok = (tmp.rank != 0) || (ncclGetUniqueId(&uid) == ncclSuccess);
    if (!check_all_ranks(tmp.comm, tmp.nranks, uid_ok)) return false;
    MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, tmp.comm);
    bool init_ok = (ncclCommInitRank(&tmp.nccl_comm, tmp.nranks, uid, tmp.rank) == ncclSuccess);
    if (!check_all_ranks(tmp.comm, tmp.nranks, init_ok)) return false;
  }

  *out = std::move(tmp);
  return true;
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts) {
  return alltoallv_raw(dc, send.ptr, send_counts, recv_counts, ElemKind::I32, ensure_devbuf_cb<int>,
                       &recv);
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int>& recv_counts) {
  return alltoallv_raw(dc, send.ptr, send_counts, recv_counts, ElemKind::I64,
                       ensure_devbuf_cb<int64_t>, &recv);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::I32, ncclSum);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::I64, ncclSum);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<double>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::F64, ncclSum);
}

bool device_allreduce_max(const DeviceComm& dc, DevBuf<uint32_t>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::U32, ncclMax);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I32, ensure_devbuf_cb<int>, &recv);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I64, ensure_devbuf_cb<int64_t>, &recv);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<uint32_t>& send, DevBuf<uint32_t>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::U32, ensure_devbuf_cb<uint32_t>, &recv);
}

}  // namespace gpu

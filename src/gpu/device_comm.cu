#include <cuda_runtime.h>
#include <nccl.h>

#include <cstdint>
#include <limits>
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

bool exclusive_scan_counts(const std::vector<int>& counts, std::vector<int>* disp_out,
                           int* total_out) {
  disp_out->assign(counts.size(), 0);
  int64_t acc = 0;
  for (size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] < 0 || acc + (int64_t)counts[i] > (int64_t)std::numeric_limits<int>::max()) {
      return false;
    }
    (*disp_out)[i] = (int)acc;
    acc += (int64_t)counts[i];
  }
  *total_out = (int)acc;
  return true;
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
  std::vector<int> sdisp, rdisp;
  if (!exclusive_scan_counts(send_counts, &sdisp, &total_send) ||
      !exclusive_scan_counts(recv_counts, &rdisp, &total_recv)) {
    return false;
  }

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
  return ncclAllReduce(d_buf, d_buf, count, to_nccl_type(kind), op, dc.nccl_comm, dc.stream) ==
         ncclSuccess;
}

bool allgatherv_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count, ElemKind kind,
                    bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  size_t esz = elem_bytes(kind);
  if (send_count > (size_t)std::numeric_limits<int>::max()) return false;
  int sc = (int)send_count;
  std::vector<int> rc((size_t)dc.nranks, 0);
  if (dc.nranks == 1) {
    rc[0] = sc;
  } else if (MPI_Allgather(&sc, 1, MPI_INT, rc.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  int total = 0;
  std::vector<int> rdisp;
  if (!exclusive_scan_counts(rc, &rdisp, &total)) return false;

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

namespace detail {

void* dev_pool_acquire(const DeviceComm* dc, size_t need_bytes, size_t* out_cap_bytes) {
  if (out_cap_bytes) *out_cap_bytes = 0;
  if (need_bytes == 0) return nullptr;
  if (!dc) {
    void* p = nullptr;
    if (cudaMalloc(&p, need_bytes) != cudaSuccess) return nullptr;
    if (out_cap_bytes) *out_cap_bytes = need_bytes;
    return p;
  }

  auto& pool = dc->free_pool;
  int best = -1;
  for (int i = 0; i < (int)pool.size(); ++i) {
    if (pool[(size_t)i].second >= need_bytes &&
        (best < 0 || pool[(size_t)i].second < pool[(size_t)best].second)) {
      best = i;
    }
  }
  if (best >= 0) {
    void* p = pool[(size_t)best].first;
    size_t cb = pool[(size_t)best].second;
    pool[(size_t)best] = pool.back();
    pool.pop_back();
    if (out_cap_bytes) *out_cap_bytes = cb;
    return p;
  }

  if (pool.size() >= 64) {
    int smallest = 0;
    for (int i = 1; i < (int)pool.size(); ++i) {
      if (pool[(size_t)i].second < pool[(size_t)smallest].second) smallest = i;
    }
    cudaFree(pool[(size_t)smallest].first);
    pool[(size_t)smallest] = pool.back();
    pool.pop_back();
  }

  size_t alloc_bytes = (need_bytes < 4096ULL) ? 4096ULL : ((need_bytes + 255ULL) & ~255ULL);
  void* p = nullptr;
  if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) return nullptr;
  if (out_cap_bytes) *out_cap_bytes = alloc_bytes;
  return p;
}

void dev_pool_release(const DeviceComm* dc, void* ptr, size_t cap_bytes) {
  if (!ptr) return;
  if (!dc) {
    cudaFree(ptr);
    return;
  }
  dc->free_pool.emplace_back(ptr, cap_bytes);
}

}  // namespace detail

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
  for (auto& slot : dc->free_pool) {
    if (slot.first) cudaFree(slot.first);
  }
  dc->free_pool.clear();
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

    // Warm up AllReduce and P2P channels once during communicator initialization
    {
      DevBuf<int> d_warm(tmp);
      bool w_ok = d_warm.ensure((size_t)tmp.nranks) &&
                  cudaMemsetAsync(d_warm.ptr, 0, (size_t)tmp.nranks * sizeof(int), tmp.stream) ==
                      cudaSuccess &&
                  ncclAllReduce(d_warm.ptr, d_warm.ptr, 1, ncclInt32, ncclSum, tmp.nccl_comm,
                                tmp.stream) == ncclSuccess &&
                  ncclGroupStart() == ncclSuccess;
      if (w_ok) {
        int next_r = (tmp.rank + 1) % tmp.nranks;
        int prev_r = (tmp.rank + tmp.nranks - 1) % tmp.nranks;
        w_ok = (ncclSend(d_warm.ptr, 1, ncclInt32, next_r, tmp.nccl_comm, tmp.stream) ==
                ncclSuccess) &&
               (ncclRecv(d_warm.ptr + next_r, 1, ncclInt32, prev_r, tmp.nccl_comm, tmp.stream) ==
                ncclSuccess) &&
               (ncclGroupEnd() == ncclSuccess) && (cudaStreamSynchronize(tmp.stream) == cudaSuccess);
      }
      if (!check_all_ranks(tmp.comm, tmp.nranks, w_ok)) return false;
    }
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

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root) {
  if (buf.len == 0 || dc.nranks <= 1) return true;
  if (!buf.ptr || !dc.nccl_comm || root < 0 || root >= dc.nranks) return false;
  return ncclBroadcast(buf.ptr, buf.ptr, buf.len, ncclInt32, root, dc.nccl_comm, dc.stream) ==
         ncclSuccess;
}

}  // namespace gpu

#include <cuda_runtime.h>

#include "gpu/device_comm.hpp"
#ifdef DIST_MPI_NCCL
#include <nccl.h>
#endif

#include <cstdint>
#include <vector>

#include "mpi/mpi_dist.hpp"  // reuses dist_mpi_cuda_aware()

namespace {

enum class ElemKind { I32, I64 };

size_t elem_bytes(ElemKind k) { return (k == ElemKind::I64) ? sizeof(int64_t) : sizeof(int); }

MPI_Datatype to_mpi_type(ElemKind k) { return (k == ElemKind::I64) ? MPI_INT64_T : MPI_INT; }

#ifdef DIST_MPI_NCCL
ncclDataType_t to_nccl_type(ElemKind k) { return (k == ElemKind::I64) ? ncclInt64 : ncclInt32; }
#endif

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
  cudaStream_t st = static_cast<cudaStream_t>(dc.stream);
  size_t esz = elem_bytes(kind);

  // Step A: exchange small 1-int-per-rank counts on CPU so every rank knows its receive size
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

  // Ensure any caller work on stream 0 / dc.stream has finished before reading d_send
  if (cudaDeviceSynchronize() != cudaSuccess) return false;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total_recv * esz, cudaMemcpyDeviceToDevice,
                           st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
  }

#ifdef DIST_MPI_NCCL
  if (dc.active_mode == gpu::CommMode::Nccl && dc.nccl_comm) {
    ncclComm_t ncomm = static_cast<ncclComm_t>(dc.nccl_comm);
    ncclDataType_t dtype = to_nccl_type(kind);
    const char* sbytes = static_cast<const char*>(d_send);
    char* rbytes = static_cast<char*>(d_recv);

    // Self-copy skips NCCL NVLink bounce completely
    if (send_counts[(size_t)dc.rank] > 0) {
      if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)dc.rank] * esz,
                          sbytes + (size_t)sdisp[(size_t)dc.rank] * esz,
                          (size_t)send_counts[(size_t)dc.rank] * esz, cudaMemcpyDeviceToDevice,
                          st) != cudaSuccess) {
        return false;
      }
    }

    if (ncclGroupStart() != ncclSuccess) return false;
    bool n_ok = true;
    for (int r = 0; r < dc.nranks; ++r) {
      if (r == dc.rank) continue;
      if (send_counts[(size_t)r] > 0) {
        n_ok =
            n_ok && (ncclSend(sbytes + (size_t)sdisp[(size_t)r] * esz,
                              (size_t)send_counts[(size_t)r], dtype, r, ncomm, st) == ncclSuccess);
      }
      if (recv_counts[(size_t)r] > 0) {
        n_ok =
            n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz,
                              (size_t)recv_counts[(size_t)r], dtype, r, ncomm, st) == ncclSuccess);
      }
    }
    if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }
#endif

  if (dc.active_mode == gpu::CommMode::CudaMpi) {
    const void* sp = d_send ? d_send : d_recv;
    void* rp = d_recv ? d_recv : const_cast<void*>(d_send);
    return MPI_Alltoallv(sp, send_counts.data(), sdisp.data(), to_mpi_type(kind), rp,
                         recv_counts.data(), rdisp.data(), to_mpi_type(kind),
                         dc.comm) == MPI_SUCCESS;
  }

  // Portable fallback: D2H -> host MPI_Alltoallv -> H2D
  std::vector<uint8_t> h_send((size_t)total_send * esz);
  std::vector<uint8_t> h_recv((size_t)total_recv * esz);
  if (total_send > 0 &&
      cudaMemcpy(h_send.data(), d_send, h_send.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  if (MPI_Alltoallv(h_send.data(), send_counts.data(), sdisp.data(), to_mpi_type(kind),
                    h_recv.data(), recv_counts.data(), rdisp.data(), to_mpi_type(kind),
                    dc.comm) != MPI_SUCCESS) {
    return false;
  }
  if (total_recv > 0 &&
      cudaMemcpy(d_recv, h_recv.data(), h_recv.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  return true;
}

bool allreduce_sum_raw(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind) {
  if (count == 0 || dc.nranks <= 1) return true;
  if (!d_buf) return false;
  cudaStream_t st = static_cast<cudaStream_t>(dc.stream);
  size_t esz = elem_bytes(kind);

  if (cudaDeviceSynchronize() != cudaSuccess) return false;

#ifdef DIST_MPI_NCCL
  if (dc.active_mode == gpu::CommMode::Nccl && dc.nccl_comm) {
    ncclComm_t ncomm = static_cast<ncclComm_t>(dc.nccl_comm);
    if (ncclAllReduce(d_buf, d_buf, count, to_nccl_type(kind), ncclSum, ncomm, st) != ncclSuccess) {
      return false;
    }
    return cudaStreamSynchronize(st) == cudaSuccess;
  }
#endif

  if (dc.active_mode == gpu::CommMode::CudaMpi) {
    return MPI_Allreduce(MPI_IN_PLACE, d_buf, (int)count, to_mpi_type(kind), MPI_SUM, dc.comm) ==
           MPI_SUCCESS;
  }

  std::vector<uint8_t> h_buf(count * esz);
  if (cudaMemcpy(h_buf.data(), d_buf, h_buf.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  if (MPI_Allreduce(MPI_IN_PLACE, h_buf.data(), (int)count, to_mpi_type(kind), MPI_SUM, dc.comm) !=
      MPI_SUCCESS) {
    return false;
  }
  return cudaMemcpy(d_buf, h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool allgatherv_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count, ElemKind kind,
                    bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  cudaStream_t st = static_cast<cudaStream_t>(dc.stream);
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
  if (cudaDeviceSynchronize() != cudaSuccess) return false;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total * esz, cudaMemcpyDeviceToDevice, st) ==
               cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
  }

#ifdef DIST_MPI_NCCL
  if (dc.active_mode == gpu::CommMode::Nccl && dc.nccl_comm) {
    ncclComm_t ncomm = static_cast<ncclComm_t>(dc.nccl_comm);
    ncclDataType_t dtype = to_nccl_type(kind);
    const char* sbytes = static_cast<const char*>(d_send);
    char* rbytes = static_cast<char*>(d_recv);

    if (sc > 0) {
      if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)dc.rank] * esz, sbytes, (size_t)sc * esz,
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    if (ncclGroupStart() != ncclSuccess) return false;
    bool n_ok = true;
    for (int r = 0; r < dc.nranks; ++r) {
      if (r == dc.rank) continue;
      if (sc > 0) n_ok = n_ok && (ncclSend(sbytes, (size_t)sc, dtype, r, ncomm, st) == ncclSuccess);
      if (rc[(size_t)r] > 0) {
        n_ok = n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz, (size_t)rc[(size_t)r],
                                 dtype, r, ncomm, st) == ncclSuccess);
      }
    }
    if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }
#endif

  if (dc.active_mode == gpu::CommMode::CudaMpi) {
    const void* sp = d_send ? d_send : d_recv;
    return MPI_Allgatherv(sp, sc, to_mpi_type(kind), d_recv, rc.data(), rdisp.data(),
                          to_mpi_type(kind), dc.comm) == MPI_SUCCESS;
  }

  std::vector<uint8_t> h_send((size_t)sc * esz);
  std::vector<uint8_t> h_recv((size_t)total * esz);
  if (sc > 0 &&
      cudaMemcpy(h_send.data(), d_send, h_send.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  if (MPI_Allgatherv(h_send.data(), sc, to_mpi_type(kind), h_recv.data(), rc.data(), rdisp.data(),
                     to_mpi_type(kind), dc.comm) != MPI_SUCCESS) {
    return false;
  }
  return cudaMemcpy(d_recv, h_recv.data(), h_recv.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace

namespace gpu {

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
#ifdef DIST_MPI_NCCL
  if (dc->nccl_comm) {
    ncclCommDestroy(static_cast<ncclComm_t>(dc->nccl_comm));
    dc->nccl_comm = nullptr;
  }
#endif
  if (dc->stream) {
    cudaStreamDestroy(static_cast<cudaStream_t>(dc->stream));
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
  dc->single_node = true;
  dc->has_nccl = false;
  dc->has_cuda_mpi = false;
  dc->active_mode = CommMode::HostFallback;
}

bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, CommMode requested) {
  if (!out || parent_comm == MPI_COMM_NULL) return false;
  DeviceComm tmp;
  if (MPI_Comm_dup(parent_comm, &tmp.comm) != MPI_SUCCESS) return false;
  MPI_Comm_rank(tmp.comm, &tmp.rank);
  MPI_Comm_size(tmp.comm, &tmp.nranks);

  // Check if every rank in `comm` lives on one physical server (safe for intra-node NCCL)
  MPI_Comm shm = MPI_COMM_NULL;
  MPI_Comm_split_type(tmp.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
  int shm_sz = 1;
  MPI_Comm_size(shm, &shm_sz);
  MPI_Comm_free(&shm);
  tmp.single_node = (shm_sz == tmp.nranks);

  cudaStream_t st = nullptr;
  if (!check_all_ranks(tmp.comm, tmp.nranks, cudaStreamCreate(&st) == cudaSuccess)) return false;
  tmp.stream = st;

  // Probe CUDA-aware MPI support across all ranks
  tmp.has_cuda_mpi = check_all_ranks(tmp.comm, tmp.nranks, dist_mpi_cuda_aware());

  // Initialize NCCL communicator when single-node and >1 GPU (or requested explicitly)
#ifdef DIST_MPI_NCCL
  bool want_nccl = (tmp.nranks > 1) &&
                   (requested == CommMode::Auto || requested == CommMode::Nccl) && tmp.single_node;
  if (want_nccl) {
    ncclUniqueId uid{};
    bool uid_ok = (tmp.rank != 0) || (ncclGetUniqueId(&uid) == ncclSuccess);
    if (check_all_ranks(tmp.comm, tmp.nranks, uid_ok)) {
      MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, tmp.comm);
      ncclComm_t ncomm = nullptr;
      bool init_ok = (ncclCommInitRank(&ncomm, tmp.nranks, uid, tmp.rank) == ncclSuccess);
      if (check_all_ranks(tmp.comm, tmp.nranks, init_ok)) {
        tmp.nccl_comm = ncomm;
        tmp.has_nccl = true;
      } else if (ncomm) {
        ncclCommDestroy(ncomm);
      }
    }
  }
#endif

  // Choose active transport tier uniformly across every rank
  if (requested == CommMode::Nccl) {
    if (tmp.nranks > 1 && !tmp.has_nccl) return false;
    tmp.active_mode = tmp.has_nccl ? CommMode::Nccl : CommMode::HostFallback;
  } else if (requested == CommMode::CudaMpi) {
    if (tmp.nranks > 1 && !tmp.has_cuda_mpi) return false;
    tmp.active_mode = tmp.has_cuda_mpi ? CommMode::CudaMpi : CommMode::HostFallback;
  } else if (requested == CommMode::HostFallback) {
    tmp.active_mode = CommMode::HostFallback;
  } else {
    if (tmp.has_nccl)
      tmp.active_mode = CommMode::Nccl;
    else if (tmp.has_cuda_mpi)
      tmp.active_mode = CommMode::CudaMpi;
    else
      tmp.active_mode = CommMode::HostFallback;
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
  return allreduce_sum_raw(dc, buf.ptr, buf.len, ElemKind::I32);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf) {
  return allreduce_sum_raw(dc, buf.ptr, buf.len, ElemKind::I64);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I32, ensure_devbuf_cb<int>, &recv);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I64, ensure_devbuf_cb<int64_t>, &recv);
}

}  // namespace gpu

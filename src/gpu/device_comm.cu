#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_comm.hpp"

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

enum class ElemKind { I32, I64, F64 };

size_t elem_bytes(ElemKind k) {
  return (k == ElemKind::I64 || k == ElemKind::F64) ? sizeof(int64_t) : sizeof(int);
}

ncclDataType_t to_nccl_type(ElemKind k) {
  if (k == ElemKind::I64) return ncclInt64;
  if (k == ElemKind::F64) return ncclFloat64;
  return ncclInt32;
}

bool check_all_ranks(MPI_Comm comm, int nranks, bool local_ok) {
  int val = local_ok ? 1 : 0;
  if (nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &val, 1, MPI_INT, MPI_MIN, comm);
  return val != 0;
}

bool exclusive_scan_counts_i64(const std::vector<int64_t>& counts, std::vector<int64_t>* disp_out,
                               int64_t* total_out) {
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

inline bool should_use_two_tier(const gpu::DeviceComm& dc) {
  if (!dc.homogeneous_nodes || !dc.node_nccl || !dc.bridge_nccl) return false;
  if (dc.two_tier_mode == 0) return false;
  if (dc.two_tier_mode > 0) return true;
  return dc.nranks >= 16 && dc.num_nodes >= 2 && dc.node_size >= 2;
}

// Persistent one-sided RMA count exchange (block_len int64_t counts per peer).
// Only non-zero peer blocks invoke MPI_Put, avoiding O(P^2) MPI_Alltoall control traffic.
bool exchange_count_blocks_i64(MPI_Comm comm, int rank, int nr, int block_len, int rma_mode,
                               MPI_Win* win_slot, int64_t** buf_slot,
                               const int64_t* send_blocks, const int64_t* peer_totals,
                               int64_t* recv_blocks) {
  if (nr <= 1) {
    std::copy_n(send_blocks, (size_t)block_len, recv_blocks);
    return true;
  }
  if (!should_use_rma_counts(rma_mode, nr)) {
    return MPI_Alltoall(send_blocks, block_len, MPI_INT64_T, recv_blocks, block_len, MPI_INT64_T,
                        comm) == MPI_SUCCESS;
  }

  size_t total_slots = (size_t)nr * (size_t)block_len;
  if (*win_slot == MPI_WIN_NULL) {
    MPI_Aint bytes = (MPI_Aint)(total_slots * sizeof(int64_t));
    if (MPI_Alloc_mem(bytes, MPI_INFO_NULL, buf_slot) != MPI_SUCCESS || !*buf_slot) {
      return false;
    }
    std::fill_n(*buf_slot, total_slots, (int64_t)0);
    if (MPI_Win_create(*buf_slot, bytes, (int)sizeof(int64_t), MPI_INFO_NULL, comm, win_slot) !=
        MPI_SUCCESS) {
      MPI_Free_mem(*buf_slot);
      *buf_slot = nullptr;
      *win_slot = MPI_WIN_NULL;
      return false;
    }
  }

  std::fill_n(*buf_slot, total_slots, (int64_t)0);
  if (MPI_Win_fence(MPI_MODE_NOPRECEDE, *win_slot) != MPI_SUCCESS) return false;
  for (int p = 0; p < nr; ++p) {
    if (p == rank) continue;
    int64_t tot = peer_totals ? peer_totals[(size_t)p] : send_blocks[(size_t)p];
    if (tot > 0) {
      if (MPI_Put(send_blocks + (size_t)p * (size_t)block_len, block_len, MPI_INT64_T, p,
                  (MPI_Aint)rank * (MPI_Aint)block_len, block_len, MPI_INT64_T,
                  *win_slot) != MPI_SUCCESS) {
        return false;
      }
    }
  }
  if (MPI_Win_fence(MPI_MODE_NOSUCCEED, *win_slot) != MPI_SUCCESS) return false;
  std::copy_n(*buf_slot, total_slots, recv_blocks);
  std::copy_n(send_blocks + (size_t)rank * (size_t)block_len, (size_t)block_len,
              recv_blocks + (size_t)rank * (size_t)block_len);
  return true;
}

template <typename T>
__global__ void k_gather_chunks(int64_t total, int n_chunks, const int64_t* __restrict__ dst_ptr,
                                const int64_t* __restrict__ src_off, const T* __restrict__ in,
                                T* __restrict__ out) {
  int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    int lo = 0, hi = n_chunks - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      if (dst_ptr[mid] <= idx)
        lo = mid;
      else
        hi = mid - 1;
    }
    out[idx] = in[src_off[lo] + (idx - dst_ptr[lo])];
  }
}

bool launch_gather_chunks(const gpu::DeviceComm& dc, ElemKind kind, int64_t total,
                          const std::vector<int64_t>& h_dst_ptr,
                          const std::vector<int64_t>& h_src_off, const void* d_in, void* d_out,
                          gpu::DevBuf<int64_t>* d_dst_ptr, gpu::DevBuf<int64_t>* d_src_off) {
  int n_chunks = (int)h_src_off.size();
  if (total <= 0 || n_chunks <= 0) return true;
  if (!d_in || !d_out || !d_dst_ptr || !d_src_off) return false;

  if (!d_dst_ptr->upload(h_dst_ptr) || !d_src_off->upload(h_src_off)) return false;

  int64_t blocks64 = (total + 255) / 256;
  int grid = (int)std::min<int64_t>(blocks64, 65535);
  if (kind == ElemKind::I64 || kind == ElemKind::F64) {
    k_gather_chunks<int64_t><<<grid, 256, 0, dc.stream>>>(
        total, n_chunks, d_dst_ptr->ptr, d_src_off->ptr, static_cast<const int64_t*>(d_in),
        static_cast<int64_t*>(d_out));
  } else {
    k_gather_chunks<int32_t><<<grid, 256, 0, dc.stream>>>(
        total, n_chunks, d_dst_ptr->ptr, d_src_off->ptr, static_cast<const int32_t*>(d_in),
        static_cast<int32_t*>(d_out));
  }
  return cudaGetLastError() == cudaSuccess;
}

template <typename T>
bool ensure_devbuf_cb(void* ctx, size_t n, void** out_ptr) {
  auto* buf = static_cast<gpu::DevBuf<T>*>(ctx);
  if (!buf->ensure(n)) return false;
  *out_ptr = buf->ptr;
  return true;
}

bool nccl_p2p_exchange(ncclComm_t comm, cudaStream_t stream, int rank, int nranks, ElemKind kind,
                       const void* d_send, const std::vector<int64_t>& sc,
                       const std::vector<int64_t>& sdisp, void* d_recv,
                       const std::vector<int64_t>& rc, const std::vector<int64_t>& rdisp) {
  size_t esz = elem_bytes(kind);
  ncclDataType_t dtype = to_nccl_type(kind);
  const char* sbytes = static_cast<const char*>(d_send);
  char* rbytes = static_cast<char*>(d_recv);

  if (sc[(size_t)rank] > 0) {
    if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)rank] * esz,
                        sbytes + (size_t)sdisp[(size_t)rank] * esz,
                        (size_t)sc[(size_t)rank] * esz, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
      return false;
    }
  }

  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  for (int r = 0; r < nranks; ++r) {
    if (r == rank) continue;
    if (sc[(size_t)r] > 0) {
      n_ok = n_ok && (ncclSend(sbytes + (size_t)sdisp[(size_t)r] * esz, (size_t)sc[(size_t)r],
                               dtype, r, comm, stream) == ncclSuccess);
    }
    if (rc[(size_t)r] > 0) {
      n_ok = n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz, (size_t)rc[(size_t)r],
                               dtype, r, comm, stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  return true;
}

// Factorized 2-hop Alltoallv for homogeneous M-node x S-GPU clusters:
//   Step 1 (NVLink node_comm, S peers): route (n_d, l_d) chunks to local lane l_d
//   Step 2 (Multi-NIC bridge_comm, M peers): coalesce S source lanes per dest node n_d
// Because Step 2 sends nodes in n_s=0..M-1 outer and local lanes l_s=0..S-1 inner,
// chunks land at final destination (n_d, l_d) already in canonical source-rank order 0..P-1.
bool alltoallv_two_tier(const gpu::DeviceComm& dc, const void* d_send,
                        const std::vector<int64_t>& send_counts,
                        std::vector<int64_t>& recv_counts, ElemKind kind,
                        bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  const int M = dc.num_nodes;
  const int S = dc.node_size;
  const int nr = dc.node_id;
  const int lr = dc.local_rank;
  const size_t esz = elem_bytes(kind);

  std::vector<int64_t> orig_sdisp;
  int64_t total_send = 0;
  if (!exclusive_scan_counts_i64(send_counts, &orig_sdisp, &total_send)) return false;

  // Build Step-1 transpose: (n_d outer, l_d inner) -> (l_d outer, n_d inner)
  std::vector<int64_t> s1_sub_cnt((size_t)S * (size_t)M, 0);
  std::vector<int64_t> s1_sc((size_t)S, 0);
  std::vector<int64_t> t1_dst_ptr;
  std::vector<int64_t> t1_src_off;
  t1_dst_ptr.reserve((size_t)dc.nranks + 1);
  t1_src_off.reserve((size_t)dc.nranks);
  t1_dst_ptr.push_back(0);
  int64_t cur = 0;
  for (int ld = 0; ld < S; ++ld) {
    int64_t lane_sum = 0;
    for (int nd = 0; nd < M; ++nd) {
      int d = nd * S + ld;
      int64_t len = send_counts[(size_t)d];
      s1_sub_cnt[(size_t)ld * (size_t)M + (size_t)nd] = len;
      lane_sum += len;
      if (len > 0) {
        t1_src_off.push_back(orig_sdisp[(size_t)d]);
        cur += len;
        t1_dst_ptr.push_back(cur);
      }
    }
    s1_sc[(size_t)ld] = lane_sum;
  }

  // Trade local S x M count blocks across node_comm (small intra-node host Alltoall)
  std::vector<int64_t> mid_cnt((size_t)S * (size_t)M, 0);
  {
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (MPI_Alltoall(s1_sub_cnt.data(), M, MPI_INT64_T, mid_cnt.data(), M, MPI_INT64_T,
                     dc.node_comm) != MPI_SUCCESS) {
      return false;
    }
    if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
  }

  std::vector<int64_t> s1_rc((size_t)S, 0);
  std::vector<int64_t> mid_disp((size_t)S * (size_t)M, 0);
  int64_t total_mid = 0;
  for (int ls = 0; ls < S; ++ls) {
    int64_t ls_sum = 0;
    for (int nd = 0; nd < M; ++nd) {
      size_t idx = (size_t)ls * (size_t)M + (size_t)nd;
      mid_disp[idx] = total_mid;
      total_mid += mid_cnt[idx];
      ls_sum += mid_cnt[idx];
    }
    s1_rc[(size_t)ls] = ls_sum;
  }

  std::vector<int64_t> s1_sdisp, s1_rdisp;
  int64_t chk_s1_s = 0, chk_s1_r = 0;
  if (!exclusive_scan_counts_i64(s1_sc, &s1_sdisp, &chk_s1_s) ||
      !exclusive_scan_counts_i64(s1_rc, &s1_rdisp, &chk_s1_r)) {
    return false;
  }

  gpu::DevBuf<char> d_s1_send(dc), d_s1_recv(dc), d_s2_send(dc);
  gpu::DevBuf<int64_t> d_t1_dst(dc), d_t1_src(dc), d_t2_dst(dc), d_t2_src(dc);
  if (total_send > 0) {
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tp0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!d_s1_send.ensure((size_t)total_send * esz) ||
        !launch_gather_chunks(dc, kind, total_send, t1_dst_ptr, t1_src_off, d_send,
                              d_s1_send.ptr, &d_t1_dst, &d_t1_src)) {
      return false;
    }
    if (dc.prof_enabled) {
      cudaStreamSynchronize(dc.stream);
      dc.prof.ms_a2a_pack += elapsed_ms(tp0);
    }
  }
  if (total_mid > 0 && !d_s1_recv.ensure((size_t)total_mid * esz)) return false;

  if (total_send > 0 || total_mid > 0) {
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!nccl_p2p_exchange(dc.node_nccl, dc.stream, lr, S, kind, d_s1_send.ptr, s1_sc, s1_sdisp,
                           d_s1_recv.ptr, s1_rc, s1_rdisp)) {
      return false;
    }
    if (dc.prof_enabled) {
      cudaStreamSynchronize(dc.stream);
      dc.prof.ms_nccl_a2a += elapsed_ms(tn0);
    }
  }

  // Build Step-2 transpose: (l_s outer, n_d inner) -> (n_d outer, l_s inner)
  std::vector<int64_t> s2_sub_cnt((size_t)M * (size_t)S, 0);
  std::vector<int64_t> bridge_sc((size_t)M, 0);
  std::vector<int64_t> t2_dst_ptr;
  std::vector<int64_t> t2_src_off;
  t2_dst_ptr.reserve((size_t)dc.nranks + 1);
  t2_src_off.reserve((size_t)dc.nranks);
  t2_dst_ptr.push_back(0);
  cur = 0;
  for (int nd = 0; nd < M; ++nd) {
    int64_t node_sum = 0;
    for (int ls = 0; ls < S; ++ls) {
      size_t m_idx = (size_t)ls * (size_t)M + (size_t)nd;
      int64_t len = mid_cnt[m_idx];
      s2_sub_cnt[(size_t)nd * (size_t)S + (size_t)ls] = len;
      node_sum += len;
      if (len > 0) {
        t2_src_off.push_back(mid_disp[m_idx]);
        cur += len;
        t2_dst_ptr.push_back(cur);
      }
    }
    bridge_sc[(size_t)nd] = node_sum;
  }

  // Trade M x S count blocks across bridge_comm (RMA window or Alltoall)
  recv_counts.assign((size_t)dc.nranks, 0);
  {
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!exchange_count_blocks_i64(dc.bridge_comm, nr, M, S, dc.rma_counts_mode,
                                   &dc.rma_bridge_win, &dc.rma_bridge_buf, s2_sub_cnt.data(),
                                   bridge_sc.data(), recv_counts.data())) {
      return false;
    }
    if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
  }

  std::vector<int64_t> bridge_rc((size_t)M, 0);
  for (int ns = 0; ns < M; ++ns) {
    int64_t s = 0;
    for (int ls = 0; ls < S; ++ls) s += recv_counts[(size_t)ns * (size_t)S + (size_t)ls];
    bridge_rc[(size_t)ns] = s;
  }

  std::vector<int64_t> bridge_sdisp, bridge_rdisp;
  int64_t chk_b_s = 0, total_recv = 0;
  if (!exclusive_scan_counts_i64(bridge_sc, &bridge_sdisp, &chk_b_s) ||
      !exclusive_scan_counts_i64(bridge_rc, &bridge_rdisp, &total_recv)) {
    return false;
  }

  if (total_mid > 0) {
    auto tp0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!d_s2_send.ensure((size_t)total_mid * esz) ||
        !launch_gather_chunks(dc, kind, total_mid, t2_dst_ptr, t2_src_off, d_s1_recv.ptr,
                              d_s2_send.ptr, &d_t2_dst, &d_t2_src)) {
      return false;
    }
    if (dc.prof_enabled) {
      cudaStreamSynchronize(dc.stream);
      dc.prof.ms_a2a_pack += elapsed_ms(tp0);
    }
  }

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total_recv, &d_recv)) return false;
  if (dc.prof_enabled) {
    dc.prof.a2a_calls += 1;
    dc.prof.a2a_bytes_sent += total_send * (int64_t)esz;
    dc.prof.a2a_bytes_recv += total_recv * (int64_t)esz;
  }
  if (total_mid == 0 && total_recv == 0) {
    return cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  if (!nccl_p2p_exchange(dc.bridge_nccl, dc.stream, nr, M, kind, d_s2_send.ptr, bridge_sc,
                         bridge_sdisp, d_recv, bridge_rc, bridge_rdisp)) {
    return false;
  }
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_a2a += elapsed_ms(tn0);
  return ok;
}

bool alltoallv_raw_i64(const gpu::DeviceComm& dc, const void* d_send,
                       const std::vector<int64_t>& send_counts, std::vector<int64_t>& recv_counts,
                       ElemKind kind, bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                       void* recv_ctx, const std::vector<int64_t>* known_recv_counts = nullptr) {
  if ((int)send_counts.size() != dc.nranks) return false;
  if (should_use_two_tier(dc)) {
    return alltoallv_two_tier(dc, d_send, send_counts, recv_counts, kind, ensure_recv, recv_ctx);
  }

  size_t esz = elem_bytes(kind);
  if (known_recv_counts && (int)known_recv_counts->size() == dc.nranks) {
    recv_counts = *known_recv_counts;
  } else {
    recv_counts.assign((size_t)dc.nranks, 0);
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!exchange_count_blocks_i64(dc.comm, dc.rank, dc.nranks, 1, dc.rma_counts_mode, &dc.rma_win,
                                   &dc.rma_buf, send_counts.data(), send_counts.data(),
                                   recv_counts.data())) {
      return false;
    }
    if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
  }

  int64_t total_send = 0, total_recv = 0;
  std::vector<int64_t> sdisp, rdisp;
  if (!exclusive_scan_counts_i64(send_counts, &sdisp, &total_send) ||
      !exclusive_scan_counts_i64(recv_counts, &rdisp, &total_recv)) {
    return false;
  }

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total_recv, &d_recv)) return false;
  if (dc.prof_enabled) {
    dc.prof.a2a_calls += 1;
    if (known_recv_counts && (int)known_recv_counts->size() == dc.nranks) {
      dc.prof.a2a_known_calls += 1;
    }
    dc.prof.a2a_bytes_sent += total_send * (int64_t)esz;
    dc.prof.a2a_bytes_recv += total_recv * (int64_t)esz;
  }
  if (total_send == 0 && total_recv == 0) return true;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total_recv * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (!dc.nccl_comm) return false;
  if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  if (!nccl_p2p_exchange(dc.nccl_comm, dc.stream, dc.rank, dc.nranks, kind, d_send, send_counts,
                         sdisp, d_recv, recv_counts, rdisp)) {
    return false;
  }
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_a2a += elapsed_ms(tn0);
  return ok;
}

bool allreduce_raw(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind,
                   ncclRedOp_t op) {
  if (count == 0 || dc.nranks <= 1) return true;
  if (!d_buf || !dc.nccl_comm) return false;
  if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  bool ok =
      (ncclAllReduce(d_buf, d_buf, count, to_nccl_type(kind), op, dc.nccl_comm, dc.stream) ==
       ncclSuccess);
  if (dc.prof_enabled) {
    if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
    dc.prof.ms_nccl_other += elapsed_ms(tn0);
    dc.prof.allreduce_calls += 1;
  }
  return ok;
}

bool allgatherv_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count, ElemKind kind,
                    bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  size_t esz = elem_bytes(kind);
  if (send_count > (size_t)std::numeric_limits<int64_t>::max()) return false;
  int64_t sc = (int64_t)send_count;
  std::vector<int64_t> rc((size_t)dc.nranks, 0);
  if (dc.nranks == 1) {
    rc[0] = sc;
  } else {
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (MPI_Allgather(&sc, 1, MPI_INT64_T, rc.data(), 1, MPI_INT64_T, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
  }
  int64_t total = 0;
  std::vector<int64_t> rdisp;
  if (!exclusive_scan_counts_i64(rc, &rdisp, &total)) return false;

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total, &d_recv)) return false;
  if (dc.prof_enabled) dc.prof.allgatherv_calls += 1;
  if (total == 0) return true;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (!dc.nccl_comm) return false;
  if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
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
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
  return ok;
}

bool init_nccl_for_comm(MPI_Comm comm, int rank, int nranks, cudaStream_t stream,
                        const gpu::DeviceComm& pool_owner, ncclComm_t* out_nccl) {
  *out_nccl = nullptr;
  if (nranks <= 1) return true;
  ncclUniqueId uid{};
  bool uid_ok = (rank != 0) || (ncclGetUniqueId(&uid) == ncclSuccess);
  if (!check_all_ranks(comm, nranks, uid_ok)) return false;
  if (MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, comm) != MPI_SUCCESS) return false;
  bool init_ok = (ncclCommInitRank(out_nccl, nranks, uid, rank) == ncclSuccess);
  if (!check_all_ranks(comm, nranks, init_ok)) return false;

  gpu::DevBuf<int> d_warm(pool_owner);
  bool w_ok =
      d_warm.ensure((size_t)nranks) &&
      cudaMemsetAsync(d_warm.ptr, 0, (size_t)nranks * sizeof(int), stream) == cudaSuccess &&
      ncclAllReduce(d_warm.ptr, d_warm.ptr, 1, ncclInt32, ncclSum, *out_nccl, stream) ==
          ncclSuccess &&
      ncclGroupStart() == ncclSuccess;
  if (w_ok) {
    int next_r = (rank + 1) % nranks;
    int prev_r = (rank + nranks - 1) % nranks;
    w_ok = (ncclSend(d_warm.ptr, 1, ncclInt32, next_r, *out_nccl, stream) == ncclSuccess) &&
           (ncclRecv(d_warm.ptr + next_r, 1, ncclInt32, prev_r, *out_nccl, stream) ==
            ncclSuccess) &&
           (ncclGroupEnd() == ncclSuccess) && (cudaStreamSynchronize(stream) == cudaSuccess);
  }
  return check_all_ranks(comm, nranks, w_ok);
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

  if (dc->bridge_nccl) {
    ncclCommDestroy(dc->bridge_nccl);
    dc->bridge_nccl = nullptr;
  }
  if (dc->node_nccl) {
    ncclCommDestroy(dc->node_nccl);
    dc->node_nccl = nullptr;
  }
  if (dc->nccl_comm) {
    ncclCommDestroy(dc->nccl_comm);
    dc->nccl_comm = nullptr;
  }
  if (dc->stream) {
    cudaStreamDestroy(dc->stream);
    dc->stream = nullptr;
  }

  int finalized = 0;
  MPI_Finalized(&finalized);
  if (!finalized) {
    if (dc->rma_bridge_win != MPI_WIN_NULL) MPI_Win_free(&dc->rma_bridge_win);
    if (dc->rma_bridge_buf) MPI_Free_mem(dc->rma_bridge_buf);
    if (dc->rma_win != MPI_WIN_NULL) MPI_Win_free(&dc->rma_win);
    if (dc->rma_buf) MPI_Free_mem(dc->rma_buf);
    if (dc->bridge_comm != MPI_COMM_NULL) MPI_Comm_free(&dc->bridge_comm);
    if (dc->node_comm != MPI_COMM_NULL) MPI_Comm_free(&dc->node_comm);
    if (dc->comm != MPI_COMM_NULL) MPI_Comm_free(&dc->comm);
  }
  dc->rma_bridge_win = MPI_WIN_NULL;
  dc->rma_bridge_buf = nullptr;
  dc->rma_win = MPI_WIN_NULL;
  dc->rma_buf = nullptr;
  dc->bridge_comm = MPI_COMM_NULL;
  dc->node_comm = MPI_COMM_NULL;
  dc->comm = MPI_COMM_NULL;
  dc->rank = 0;
  dc->nranks = 1;
  dc->node_id = 0;
  dc->local_rank = 0;
  dc->node_size = 1;
  dc->num_nodes = 1;
  dc->homogeneous_nodes = false;
  dc->rma_counts_mode = -1;
  dc->two_tier_mode = -1;
}

bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, int forced_node_size,
                      int rma_counts_mode, int two_tier_mode) {
  if (!out || parent_comm == MPI_COMM_NULL) return false;
  DeviceComm tmp;
  tmp.rma_counts_mode = rma_counts_mode;
  tmp.two_tier_mode = two_tier_mode;
  if (MPI_Comm_dup(parent_comm, &tmp.comm) != MPI_SUCCESS) return false;
  MPI_Comm_rank(tmp.comm, &tmp.rank);
  MPI_Comm_size(tmp.comm, &tmp.nranks);

  if (!check_all_ranks(tmp.comm, tmp.nranks, cudaStreamCreate(&tmp.stream) == cudaSuccess)) {
    return false;
  }

  if (tmp.nranks > 1) {
    if (!init_nccl_for_comm(tmp.comm, tmp.rank, tmp.nranks, tmp.stream, tmp, &tmp.nccl_comm)) {
      return false;
    }

    // Detect homogeneous multi-node topology (or apply forced_node_size for testing)
    if (forced_node_size > 0) {
      if (forced_node_size >= 2 && (tmp.nranks % forced_node_size == 0) &&
          (tmp.nranks / forced_node_size >= 2)) {
        tmp.node_size = forced_node_size;
        tmp.num_nodes = tmp.nranks / forced_node_size;
        tmp.node_id = tmp.rank / forced_node_size;
        tmp.local_rank = tmp.rank % forced_node_size;
        tmp.homogeneous_nodes = true;
      } else {
        tmp.node_size = std::min(tmp.nranks, forced_node_size);
        tmp.num_nodes = (tmp.nranks + tmp.node_size - 1) / tmp.node_size;
        tmp.node_id = tmp.rank / tmp.node_size;
        tmp.local_rank = tmp.rank % tmp.node_size;
        tmp.homogeneous_nodes = false;
      }
    } else {
      MPI_Comm shm = MPI_COMM_NULL;
      if (MPI_Comm_split_type(tmp.comm, MPI_COMM_TYPE_SHARED, tmp.rank, MPI_INFO_NULL, &shm) ==
              MPI_SUCCESS &&
          shm != MPI_COMM_NULL) {
        int shm_rank = 0, shm_size = 1;
        MPI_Comm_rank(shm, &shm_rank);
        MPI_Comm_size(shm, &shm_size);
        int min_sz = shm_size, max_sz = shm_size;
        MPI_Allreduce(MPI_IN_PLACE, &min_sz, 1, MPI_INT, MPI_MIN, tmp.comm);
        MPI_Allreduce(MPI_IN_PLACE, &max_sz, 1, MPI_INT, MPI_MAX, tmp.comm);

        int base_rank = tmp.rank;
        MPI_Bcast(&base_rank, 1, MPI_INT, 0, shm);
        int contig_ok = (min_sz == max_sz && shm_size >= 2 && (tmp.nranks % shm_size == 0) &&
                         (tmp.nranks / shm_size >= 2) && (base_rank % shm_size == 0) &&
                         (tmp.rank == base_rank + shm_rank))
                            ? 1
                            : 0;
        MPI_Allreduce(MPI_IN_PLACE, &contig_ok, 1, MPI_INT, MPI_MIN, tmp.comm);
        MPI_Comm_free(&shm);

        tmp.node_size = shm_size;
        tmp.local_rank = shm_rank;
        if (contig_ok) {
          tmp.num_nodes = tmp.nranks / shm_size;
          tmp.node_id = base_rank / shm_size;
          tmp.homogeneous_nodes = true;
        } else {
          tmp.num_nodes = (shm_size > 0) ? ((tmp.nranks + shm_size - 1) / shm_size) : 1;
          tmp.node_id = (shm_size > 0) ? (tmp.rank / shm_size) : 0;
          tmp.homogeneous_nodes = false;
        }
      }
    }

    if (tmp.homogeneous_nodes && tmp.two_tier_mode != 0) {
      bool split_ok =
          (MPI_Comm_split(tmp.comm, tmp.node_id, tmp.local_rank, &tmp.node_comm) == MPI_SUCCESS) &&
          (MPI_Comm_split(tmp.comm, tmp.local_rank, tmp.node_id, &tmp.bridge_comm) == MPI_SUCCESS);
      if (!check_all_ranks(tmp.comm, tmp.nranks, split_ok)) return false;

      if (!init_nccl_for_comm(tmp.node_comm, tmp.local_rank, tmp.node_size, tmp.stream, tmp,
                              &tmp.node_nccl) ||
          !init_nccl_for_comm(tmp.bridge_comm, tmp.node_id, tmp.num_nodes, tmp.stream, tmp,
                              &tmp.bridge_nccl)) {
        return false;
      }
    }
  }

  *out = std::move(tmp);
  return true;
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts) {
  std::vector<int64_t> sc64(send_counts.size(), 0);
  for (size_t i = 0; i < send_counts.size(); ++i) sc64[i] = (int64_t)send_counts[i];
  std::vector<int64_t> rc64;
  if (!alltoallv_raw_i64(dc, send.ptr, sc64, rc64, ElemKind::I32, ensure_devbuf_cb<int>, &recv)) {
    return false;
  }
  recv_counts.resize(rc64.size());
  for (size_t i = 0; i < rc64.size(); ++i) {
    if (rc64[i] < 0 || rc64[i] > (int64_t)std::numeric_limits<int>::max()) return false;
    recv_counts[i] = (int)rc64[i];
  }
  return true;
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int>& recv,
                      std::vector<int64_t>& recv_counts) {
  return alltoallv_raw_i64(dc, send.ptr, send_counts, recv_counts, ElemKind::I32,
                           ensure_devbuf_cb<int>, &recv);
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int64_t>& recv_counts) {
  return alltoallv_raw_i64(dc, send.ptr, send_counts, recv_counts, ElemKind::I64,
                           ensure_devbuf_cb<int64_t>, &recv);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int>& recv) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I32, ensure_devbuf_cb<int>,
                           &recv, &recv_counts);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int64_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int64_t>& recv) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I64,
                           ensure_devbuf_cb<int64_t>, &recv, &recv_counts);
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

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I32, ensure_devbuf_cb<int>, &recv);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I64, ensure_devbuf_cb<int64_t>, &recv);
}

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root) {
  if (buf.len == 0 || dc.nranks <= 1) return true;
  if (!buf.ptr || !dc.nccl_comm || root < 0 || root >= dc.nranks) return false;
  if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  bool ok = (ncclBroadcast(buf.ptr, buf.ptr, buf.len, ncclInt32, root, dc.nccl_comm, dc.stream) ==
             ncclSuccess);
  if (dc.prof_enabled) {
    if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
    dc.prof.ms_nccl_other += elapsed_ms(tn0);
    dc.prof.bcast_calls += 1;
  }
  return ok;
}

}  // namespace gpu

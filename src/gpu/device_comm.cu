#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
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

MPI_Datatype to_mpi_type(ElemKind k) {
  if (k == ElemKind::I64) return MPI_INT64_T;
  if (k == ElemKind::F64) return MPI_DOUBLE;
  return MPI_INT;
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

constexpr int64_t kTwoTierMinBytes = 256LL << 10;

inline bool should_try_two_tier_topo(const gpu::DeviceComm& dc) {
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

inline bool should_use_two_tier_coll(const gpu::DeviceComm& dc) {
  const bool rails =
      dc.host_comm ? (dc.node_comm != MPI_COMM_NULL && dc.bridge_comm != MPI_COMM_NULL)
      : dc.bridge_mpi ? (dc.node_nccl != nullptr && dc.bridge_comm != MPI_COMM_NULL)
                      : (dc.node_nccl != nullptr && dc.bridge_nccl != nullptr);
  if (!dc.homogeneous_nodes || !rails) return false;
  if (dc.two_tier_mode == 0) return false;
  return true;
}

constexpr size_t kMaxTwoTierSlabBytes = 256ULL << 20;
constexpr size_t kMaxPinnedSlabBytes = 64ULL << 20;

struct ScopedSlabUse {
  const gpu::DeviceComm& dc;
  bool prev;
  explicit ScopedSlabUse(const gpu::DeviceComm& d) : dc(d), prev(d.tt_slabs_in_use) {
    dc.tt_slabs_in_use = true;
  }
  ~ScopedSlabUse() { dc.tt_slabs_in_use = prev; }
};

bool ensure_tt_slab(const gpu::DeviceComm& dc, void** slot, size_t* cap, size_t need_bytes,
                    gpu::DevBuf<char>* fallback, void** out_ptr) {
  if (need_bytes == 0) {
    *out_ptr = nullptr;
    return true;
  }
  if (need_bytes <= *cap && *slot) {
    *out_ptr = *slot;
    return true;
  }
  if (need_bytes > kMaxTwoTierSlabBytes) {
    if (!fallback->ensure(need_bytes)) return false;
    *out_ptr = fallback->ptr;
    return true;
  }
  if (*slot) {
    if (dc.stream) cudaStreamSynchronize(dc.stream);
    cudaFree(*slot);
    *slot = nullptr;
    *cap = 0;
  }
  size_t grow = std::max<size_t>(need_bytes, (*cap) * 2ULL);
  size_t alloc = std::min<size_t>(kMaxTwoTierSlabBytes,
                                  std::max<size_t>(4096ULL, (grow + 255ULL) & ~255ULL));
  if (alloc < need_bytes) alloc = (need_bytes + 255ULL) & ~255ULL;
  void* p = nullptr;
  cudaError_t err = cudaMalloc(&p, alloc);
  if (err != cudaSuccess) {
    cudaGetLastError();
    gpu::detail::trim_all_gpu_pools();
    err = cudaMalloc(&p, alloc);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  *slot = p;
  *cap = alloc;
  *out_ptr = p;
  return true;
}

struct PinnedTmp {
  void* ptr = nullptr;
  bool is_pinned = false;
  ~PinnedTmp() {
    if (!ptr) return;
    if (is_pinned)
      cudaFreeHost(ptr);
    else
      std::free(ptr);
  }
};

bool ensure_pinned_slab(void** slot, size_t* cap, size_t need_bytes, PinnedTmp* tmp,
                        char** out_ptr) {
  if (need_bytes == 0) {
    *out_ptr = nullptr;
    return true;
  }
  if (need_bytes <= *cap && *slot) {
    *out_ptr = static_cast<char*>(*slot);
    return true;
  }
  if (need_bytes > kMaxPinnedSlabBytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, need_bytes, cudaHostAllocDefault) == cudaSuccess && p) {
      tmp->ptr = p;
      tmp->is_pinned = true;
      *out_ptr = static_cast<char*>(p);
      return true;
    }
    cudaGetLastError();
    p = std::malloc(need_bytes);
    if (!p) return false;
    tmp->ptr = p;
    tmp->is_pinned = false;
    *out_ptr = static_cast<char*>(p);
    return true;
  }
  if (*slot) {
    cudaFreeHost(*slot);
    *slot = nullptr;
    *cap = 0;
  }
  size_t grow = std::max<size_t>(need_bytes, (*cap) * 2ULL);
  size_t alloc = std::min<size_t>(kMaxPinnedSlabBytes, std::max<size_t>(4096ULL, grow));
  if (alloc < need_bytes) alloc = need_bytes;
  void* p = nullptr;
  if (cudaHostAlloc(&p, alloc, cudaHostAllocDefault) == cudaSuccess && p) {
    *slot = p;
    *cap = alloc;
    *out_ptr = static_cast<char*>(p);
    return true;
  }
  cudaGetLastError();
  p = std::malloc(need_bytes);
  if (!p) return false;
  tmp->ptr = p;
  tmp->is_pinned = false;
  *out_ptr = static_cast<char*>(p);
  return true;
}

// RMA exchange of block_len int64 counts per peer. MPI_Put runs for non-zero blocks.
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

template <typename T, bool kUnitMult>
__global__ void k_gather_chunks(int64_t total_elems, int mult, int n_chunks,
                                const int64_t* __restrict__ dst_ptr,
                                const int64_t* __restrict__ src_off, const T* __restrict__ in,
                                T* __restrict__ out) {
  int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems;
       idx += stride) {
    int64_t uidx = kUnitMult ? idx : (idx / mult);
    int64_t sub = kUnitMult ? 0 : (idx - uidx * mult);
    int lo = 0, hi = n_chunks - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      if (dst_ptr[mid] <= uidx)
        lo = mid;
      else
        hi = mid - 1;
    }
    int64_t u_src = src_off[lo] + (uidx - dst_ptr[lo]);
    out[idx] = kUnitMult ? in[u_src] : in[u_src * mult + sub];
  }
}

bool launch_gather_chunks(const gpu::DeviceComm& dc, ElemKind kind, int64_t total_elems, int mult,
                          int n_chunks, const int64_t* d_dst_ptr, const int64_t* d_src_off,
                          const void* d_in, void* d_out) {
  if (total_elems <= 0 || n_chunks <= 0) return true;
  if (!d_in || !d_out || !d_dst_ptr || !d_src_off || mult < 1) return false;

  int64_t blocks64 = (total_elems + 255) / 256;
  int grid = (int)std::min<int64_t>(blocks64, 65535);
  if (kind == ElemKind::I64 || kind == ElemKind::F64) {
    if (mult == 1) {
      k_gather_chunks<int64_t, true><<<grid, 256, 0, dc.stream>>>(
          total_elems, 1, n_chunks, d_dst_ptr, d_src_off, static_cast<const int64_t*>(d_in),
          static_cast<int64_t*>(d_out));
    } else {
      k_gather_chunks<int64_t, false><<<grid, 256, 0, dc.stream>>>(
          total_elems, mult, n_chunks, d_dst_ptr, d_src_off, static_cast<const int64_t*>(d_in),
          static_cast<int64_t*>(d_out));
    }
  } else {
    if (mult == 1) {
      k_gather_chunks<int32_t, true><<<grid, 256, 0, dc.stream>>>(
          total_elems, 1, n_chunks, d_dst_ptr, d_src_off, static_cast<const int32_t*>(d_in),
          static_cast<int32_t*>(d_out));
    } else {
      k_gather_chunks<int32_t, false><<<grid, 256, 0, dc.stream>>>(
          total_elems, mult, n_chunks, d_dst_ptr, d_src_off, static_cast<const int32_t*>(d_in),
          static_cast<int32_t*>(d_out));
    }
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

// Two-hop alltoallv on an M-node by S-GPU cluster.
// Step 1 routes each (dest node, dest lane) chunk onto the local lane.
// Step 2 sends nodes outer and lanes inner. Arrival order is source rank 0..P-1.
struct PackedTwoTierIdx {
  std::vector<int64_t> data;
  size_t off_t1_dst = 0, off_t1_src = 0, off_t2_dst = 0, off_t2_src = 0;
  bool has_t1 = false, has_t2 = false;
};

bool compute_two_tier_plan(const gpu::DeviceComm& dc, const std::vector<int64_t>& unit_send_counts,
                           bool compute_glob_sum, gpu::TwoTierA2APlan* plan,
                           PackedTwoTierIdx* host_idx_out = nullptr) {
  if (!plan || (int)unit_send_counts.size() != dc.nranks) return false;
  plan->reset();
  const int M = dc.num_nodes;
  const int S = dc.node_size;
  const int nr = dc.node_id;

  std::vector<int64_t> orig_sdisp;
  int64_t total_send = 0;
  if (!exclusive_scan_counts_i64(unit_send_counts, &orig_sdisp, &total_send)) return false;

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
      int64_t len = unit_send_counts[(size_t)d];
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
  std::vector<int64_t> recv_counts((size_t)dc.nranks, 0);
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

  int64_t glob_sum = total_send;
  if (compute_glob_sum && dc.nranks > 1) {
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (MPI_Allreduce(&total_send, &glob_sum, 1, MPI_INT64_T, MPI_SUM, dc.comm) != MPI_SUCCESS) {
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

  if (host_idx_out) {
    host_idx_out->data.clear();
    host_idx_out->has_t1 = (total_send > 0 && !t1_src_off.empty());
    host_idx_out->has_t2 = (total_mid > 0 && !t2_src_off.empty());
    size_t need = 0;
    if (host_idx_out->has_t1) need += t1_dst_ptr.size() + t1_src_off.size();
    if (host_idx_out->has_t2) need += t2_dst_ptr.size() + t2_src_off.size();
    host_idx_out->data.reserve(need);
    if (host_idx_out->has_t1) {
      host_idx_out->off_t1_dst = host_idx_out->data.size();
      host_idx_out->data.insert(host_idx_out->data.end(), t1_dst_ptr.begin(), t1_dst_ptr.end());
      host_idx_out->off_t1_src = host_idx_out->data.size();
      host_idx_out->data.insert(host_idx_out->data.end(), t1_src_off.begin(), t1_src_off.end());
    }
    if (host_idx_out->has_t2) {
      host_idx_out->off_t2_dst = host_idx_out->data.size();
      host_idx_out->data.insert(host_idx_out->data.end(), t2_dst_ptr.begin(), t2_dst_ptr.end());
      host_idx_out->off_t2_src = host_idx_out->data.size();
      host_idx_out->data.insert(host_idx_out->data.end(), t2_src_off.begin(), t2_src_off.end());
    }
  } else {
    if (total_send > 0 && !t1_src_off.empty()) {
      if (!plan->d_t1_dst.upload(t1_dst_ptr) || !plan->d_t1_src.upload(t1_src_off)) return false;
    }
    if (total_mid > 0 && !t2_src_off.empty()) {
      if (!plan->d_t2_dst.upload(t2_dst_ptr) || !plan->d_t2_src.upload(t2_src_off)) return false;
    }
  }

  plan->nranks = dc.nranks;
  plan->node_size = S;
  plan->num_nodes = M;
  plan->node_id = nr;
  plan->local_rank = dc.local_rank;
  plan->glob_sum_elems = glob_sum;
  plan->total_send = total_send;
  plan->total_mid = total_mid;
  plan->total_recv = total_recv;
  plan->unit_send_cnt = unit_send_counts;
  plan->unit_recv_cnt = std::move(recv_counts);
  plan->s1_sc = std::move(s1_sc);
  plan->s1_sdisp = std::move(s1_sdisp);
  plan->s1_rc = std::move(s1_rc);
  plan->s1_rdisp = std::move(s1_rdisp);
  plan->bridge_sc = std::move(bridge_sc);
  plan->bridge_sdisp = std::move(bridge_sdisp);
  plan->bridge_rc = std::move(bridge_rc);
  plan->bridge_rdisp = std::move(bridge_rdisp);
  plan->t1_chunks = (int)t1_src_off.size();
  plan->t2_chunks = (int)t2_src_off.size();
  plan->built = true;
  return true;
}

inline void scale_counts_if_needed(const std::vector<int64_t>& src, int mult,
                                   std::vector<int64_t>* scratch,
                                   const std::vector<int64_t>** out_ptr) {
  if (mult == 1) {
    *out_ptr = &src;
    return;
  }
  scratch->resize(src.size());
  for (size_t i = 0; i < src.size(); ++i) (*scratch)[i] = src[i] * (int64_t)mult;
  *out_ptr = scratch;
}

bool host_dev_p2p(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int lsize, const void* send_ptr,
                  const std::vector<int64_t>& sc_elems, const std::vector<int64_t>& sd_elems,
                  void* recv_ptr, const std::vector<int64_t>& rc_elems,
                  const std::vector<int64_t>& rd_elems, size_t esz, int world_base,
                  int world_scale);

bool pinned_mpi_p2p_exchange(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int lsize,
                             const void* d_send, const std::vector<int64_t>& sc_elems,
                             const std::vector<int64_t>& sd_elems, void* d_recv,
                             const std::vector<int64_t>& rc_elems,
                             const std::vector<int64_t>& rd_elems, size_t esz,
                             bool broadcast_send = false, int64_t broadcast_sc_elems = 0);

bool exec_two_tier_plan_ptrs(const gpu::DeviceComm& dc, const gpu::TwoTierA2APlan& plan, int mult,
                             const void* d_send, ElemKind kind,
                             bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                             void* recv_ctx, bool count_known, const int64_t* d_t1_dst,
                             const int64_t* d_t1_src, const int64_t* d_t2_dst,
                             const int64_t* d_t2_src) {
  const int M = plan.num_nodes;
  const int S = plan.node_size;
  const int nr = plan.node_id;
  const int lr = plan.local_rank;
  const size_t esz = elem_bytes(kind);
  const int64_t m64 = (int64_t)std::max(1, mult);

  const int64_t total_send = plan.total_send * m64;
  const int64_t total_mid = plan.total_mid * m64;
  const int64_t total_recv = plan.total_recv * m64;

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total_recv, &d_recv)) return false;
  if (dc.prof_enabled) {
    dc.prof.a2a_calls += 1;
    if (count_known) dc.prof.a2a_known_calls += 1;
    dc.prof.a2a_bytes_sent += total_send * (int64_t)esz;
    dc.prof.a2a_bytes_recv += total_recv * (int64_t)esz;
  }
  if (total_send == 0 && total_mid == 0 && total_recv == 0) {
    return true;
  }

  const std::vector<int64_t>*s1_sc = nullptr, *s1_sdisp = nullptr, *s1_rc = nullptr,
                             *s1_rdisp = nullptr;
  const std::vector<int64_t>*b_sc = nullptr, *b_sdisp = nullptr, *b_rc = nullptr, *b_rdisp = nullptr;
  std::vector<int64_t> sc1, sd1, rc1, rd1, scb, sdb, rcb, rdb;
  scale_counts_if_needed(plan.s1_sc, mult, &sc1, &s1_sc);
  scale_counts_if_needed(plan.s1_sdisp, mult, &sd1, &s1_sdisp);
  scale_counts_if_needed(plan.s1_rc, mult, &rc1, &s1_rc);
  scale_counts_if_needed(plan.s1_rdisp, mult, &rd1, &s1_rdisp);
  scale_counts_if_needed(plan.bridge_sc, mult, &scb, &b_sc);
  scale_counts_if_needed(plan.bridge_sdisp, mult, &sdb, &b_sdisp);
  scale_counts_if_needed(plan.bridge_rc, mult, &rcb, &b_rc);
  scale_counts_if_needed(plan.bridge_rdisp, mult, &rdb, &b_rdisp);

  ScopedSlabUse slab_guard(dc);
  gpu::DevBuf<char> fb_s1_send(dc), fb_s1_recv(dc), fb_s2_send(dc);
  void* s1_send_ptr = nullptr;
  void* s1_recv_ptr = nullptr;
  void* s2_send_ptr = nullptr;

  if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
  auto t_all0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};

  if (total_send > 0) {
    if (!ensure_tt_slab(dc, &dc.tt_s1_send, &dc.tt_s1_send_cap, (size_t)total_send * esz,
                        &fb_s1_send, &s1_send_ptr) ||
        !launch_gather_chunks(dc, kind, total_send, mult, plan.t1_chunks, d_t1_dst, d_t1_src,
                              d_send, s1_send_ptr)) {
      return false;
    }
  }
  if (total_mid > 0) {
    if (!ensure_tt_slab(dc, &dc.tt_s1_recv, &dc.tt_s1_recv_cap, (size_t)total_mid * esz,
                        &fb_s1_recv, &s1_recv_ptr)) {
      return false;
    }
  }

  if (total_send > 0 || total_mid > 0) {
    const bool hop_ok =
        dc.host_comm
            ? host_dev_p2p(dc, dc.node_comm, lr, S, s1_send_ptr, *s1_sc, *s1_sdisp, s1_recv_ptr,
                           *s1_rc, *s1_rdisp, esz, nr * S, 1)
            : nccl_p2p_exchange(dc.node_nccl, dc.stream, lr, S, kind, s1_send_ptr, *s1_sc,
                                *s1_sdisp, s1_recv_ptr, *s1_rc, *s1_rdisp);
    if (!hop_ok) return false;
  }

  if (total_mid > 0) {
    if (!ensure_tt_slab(dc, &dc.tt_s2_send, &dc.tt_s2_send_cap, (size_t)total_mid * esz,
                        &fb_s2_send, &s2_send_ptr) ||
        !launch_gather_chunks(dc, kind, total_mid, mult, plan.t2_chunks, d_t2_dst, d_t2_src,
                              s1_recv_ptr, s2_send_ptr)) {
      return false;
    }
  }

  if (total_mid == 0 && total_recv == 0) {
    bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
    if (dc.prof_enabled) dc.prof.ms_nccl_a2a += elapsed_ms(t_all0);
    return ok;
  }

  const bool bridge_ok =
      dc.host_comm
          ? host_dev_p2p(dc, dc.bridge_comm, nr, M, s2_send_ptr, *b_sc, *b_sdisp, d_recv, *b_rc,
                         *b_rdisp, esz, lr, S)
      : dc.bridge_mpi
          ? pinned_mpi_p2p_exchange(dc, dc.bridge_comm, nr, M, s2_send_ptr, *b_sc, *b_sdisp, d_recv,
                                    *b_rc, *b_rdisp, esz)
          : nccl_p2p_exchange(dc.bridge_nccl, dc.stream, nr, M, kind, s2_send_ptr, *b_sc, *b_sdisp,
                              d_recv, *b_rc, *b_rdisp);
  if (!bridge_ok) return false;
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_a2a += elapsed_ms(t_all0);
  return ok;
}

bool exec_two_tier_plan(const gpu::DeviceComm& dc, const gpu::TwoTierA2APlan& plan, int mult,
                        const void* d_send, ElemKind kind,
                        bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx,
                        bool count_known) {
  return exec_two_tier_plan_ptrs(dc, plan, mult, d_send, kind, ensure_recv, recv_ctx, count_known,
                                 plan.d_t1_dst.ptr, plan.d_t1_src.ptr, plan.d_t2_dst.ptr,
                                 plan.d_t2_src.ptr);
}

bool alltoallv_two_tier(const gpu::DeviceComm& dc, const void* d_send,
                        const std::vector<int64_t>& send_counts,
                        std::vector<int64_t>& recv_counts, ElemKind kind,
                        bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx,
                        bool count_known) {
  gpu::TwoTierA2APlan tmp;
  PackedTwoTierIdx idx;
  if (!compute_two_tier_plan(dc, send_counts, /*compute_glob_sum=*/false, &tmp, &idx)) return false;
  recv_counts = tmp.unit_recv_cnt;

  ScopedSlabUse slab_guard(dc);
  gpu::DevBuf<char> fb_idx(dc);
  const int64_t* d_t1_dst = nullptr;
  const int64_t* d_t1_src = nullptr;
  const int64_t* d_t2_dst = nullptr;
  const int64_t* d_t2_src = nullptr;
  if (!idx.data.empty()) {
    void* idx_ptr = nullptr;
    const size_t idx_bytes = idx.data.size() * sizeof(int64_t);
    if (!ensure_tt_slab(dc, &dc.tt_idx_buf, &dc.tt_idx_buf_cap, idx_bytes, &fb_idx, &idx_ptr) ||
        cudaMemcpyAsync(idx_ptr, idx.data.data(), idx_bytes, cudaMemcpyHostToDevice, dc.stream) !=
            cudaSuccess) {
      return false;
    }
    const int64_t* base = static_cast<const int64_t*>(idx_ptr);
    if (idx.has_t1) {
      d_t1_dst = base + idx.off_t1_dst;
      d_t1_src = base + idx.off_t1_src;
    }
    if (idx.has_t2) {
      d_t2_dst = base + idx.off_t2_dst;
      d_t2_src = base + idx.off_t2_src;
    }
  }
  bool ok = exec_two_tier_plan_ptrs(dc, tmp, 1, d_send, kind, ensure_recv, recv_ctx, count_known,
                                    d_t1_dst, d_t1_src, d_t2_dst, d_t2_src);
  if (!ok && !idx.data.empty() && dc.stream) cudaStreamSynchronize(dc.stream);
  return ok;
}

constexpr int64_t kHostMpiChunk = 1 << 30;

void note_host_peer(const gpu::DeviceComm& dc, int dst, int64_t bytes) {
  if (!dc.host_comm || bytes <= 0 || dst == dc.rank || dst < 0 || dst >= dc.nranks) return;
  if ((int)dc.host_peer_bytes.size() != dc.nranks) {
    dc.host_peer_bytes.assign((size_t)dc.nranks, 0);
    dc.host_peer_msgs.assign((size_t)dc.nranks, 0);
  }
  dc.host_peer_bytes[(size_t)dst] += bytes;
  dc.host_peer_msgs[(size_t)dst] += 1;
  const int span = dc.node_size > 0 ? dc.node_size : 1;
  if ((dst / span) == (dc.rank / span)) dc.host_intra_bytes += bytes;
  else dc.host_inter_bytes += bytes;
}

bool mpi_sendrecv_bytes(MPI_Comm comm, int dst, const char* sbuf, int64_t slen, int src, char* rbuf,
                        int64_t rlen, int tag) {
  int64_t soff = 0, roff = 0;
  while (soff < slen || roff < rlen) {
    const int sc = (soff < slen) ? (int)std::min(kHostMpiChunk, slen - soff) : 0;
    const int rc = (roff < rlen) ? (int)std::min(kHostMpiChunk, rlen - roff) : 0;
    MPI_Request req[2];
    int nreq = 0;
    if (sc > 0) {
      if (MPI_Isend(sbuf + soff, sc, MPI_BYTE, dst, tag, comm, &req[nreq]) != MPI_SUCCESS) {
        return false;
      }
      ++nreq;
    }
    if (rc > 0) {
      if (MPI_Irecv(rbuf + roff, rc, MPI_BYTE, src, tag, comm, &req[nreq]) != MPI_SUCCESS) {
        return false;
      }
      ++nreq;
    }
    if (nreq > 0 && MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE) != MPI_SUCCESS) return false;
    soff += sc;
    roff += rc;
  }
  return true;
}

bool host_pairwise_on(MPI_Comm comm, int rank, int nranks, const char* send,
                      const std::vector<int64_t>& sc, const std::vector<int64_t>& sdisp, char* recv,
                      const std::vector<int64_t>& rc, const std::vector<int64_t>& rdisp) {
  if (rank < 0 || rank >= nranks) return false;
  if (sc[(size_t)rank] > 0) {
    std::memcpy(recv + rdisp[(size_t)rank], send + sdisp[(size_t)rank], (size_t)sc[(size_t)rank]);
  }
  for (int step = 1; step < nranks; ++step) {
    const int dst = (rank + step) % nranks;
    const int src = (rank + nranks - step) % nranks;
    const char* sp = sc[(size_t)dst] > 0 ? send + sdisp[(size_t)dst] : nullptr;
    char* rp = rc[(size_t)src] > 0 ? recv + rdisp[(size_t)src] : nullptr;
    if (!mpi_sendrecv_bytes(comm, dst, sp, sc[(size_t)dst], src, rp, rc[(size_t)src], step)) {
      return false;
    }
  }
  return true;
}

bool host_pairwise(const gpu::DeviceComm& dc, const char* send, const std::vector<int64_t>& sc,
                   const std::vector<int64_t>& sdisp, char* recv, const std::vector<int64_t>& rc,
                   const std::vector<int64_t>& rdisp) {
  return host_pairwise_on(dc.comm, dc.rank, dc.nranks, send, sc, sdisp, recv, rc, rdisp);
}

bool scale_disp_bytes(const std::vector<int64_t>& counts, const std::vector<int64_t>& disp,
                      size_t esz, std::vector<int64_t>* counts_b, std::vector<int64_t>* disp_b);

// Move a packed all-to-all through host memory on `comm` (a node or a bridge).
// `world_base + peer * world_scale` is the world rank of local peer `peer`.
bool host_dev_p2p(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int lsize, const void* send_ptr,
                  const std::vector<int64_t>& sc_elems, const std::vector<int64_t>& sd_elems,
                  void* recv_ptr, const std::vector<int64_t>& rc_elems,
                  const std::vector<int64_t>& rd_elems, size_t esz, int world_base,
                  int world_scale) {
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  std::vector<int64_t> scb, sdb, rcb, rdb;
  if (!scale_disp_bytes(sc_elems, sd_elems, esz, &scb, &sdb) ||
      !scale_disp_bytes(rc_elems, rd_elems, esz, &rcb, &rdb)) {
    return false;
  }
  int64_t send_b = 0, recv_b = 0;
  for (int64_t v : scb) send_b += v;
  for (int64_t v : rcb) recv_b += v;
  std::vector<char> hsend((size_t)std::max<int64_t>(send_b, 0));
  std::vector<char> hrecv((size_t)std::max<int64_t>(recv_b, 0));
  if (send_b > 0 && send_ptr &&
      cudaMemcpy(hsend.data(), send_ptr, hsend.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  const char* sp = hsend.empty() ? nullptr : hsend.data();
  char* rp = hrecv.empty() ? nullptr : hrecv.data();
  if (!host_pairwise_on(comm, lrank, lsize, sp, scb, sdb, rp, rcb, rdb)) return false;
  for (int p = 0; p < lsize; ++p) note_host_peer(dc, world_base + p * world_scale, scb[(size_t)p]);
  if (recv_b > 0 && recv_ptr &&
      cudaMemcpy(recv_ptr, hrecv.data(), hrecv.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  return true;
}

bool scale_disp_bytes(const std::vector<int64_t>& counts, const std::vector<int64_t>& disp,
                      size_t esz, std::vector<int64_t>* counts_b, std::vector<int64_t>* disp_b) {
  counts_b->resize(counts.size());
  disp_b->resize(disp.size());
  for (size_t i = 0; i < counts.size(); ++i) {
    if (esz != 0 && counts[i] > (int64_t)(std::numeric_limits<size_t>::max() / esz)) return false;
    (*counts_b)[i] = counts[i] * (int64_t)esz;
    (*disp_b)[i] = disp[i] * (int64_t)esz;
  }
  return true;
}

bool host_alltoallv_device(const gpu::DeviceComm& dc, const void* d_send,
                           const std::vector<int64_t>& sc, const std::vector<int64_t>& sdisp,
                           int64_t total_send, void* d_recv, const std::vector<int64_t>& rc,
                           const std::vector<int64_t>& rdisp, int64_t total_recv, size_t esz) {
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  if (esz != 0 && (total_send > (int64_t)(std::numeric_limits<size_t>::max() / esz) ||
                   total_recv > (int64_t)(std::numeric_limits<size_t>::max() / esz))) {
    return false;
  }
  std::vector<char> hsend((size_t)total_send * esz);
  std::vector<char> hrecv((size_t)total_recv * esz);
  if (total_send > 0 &&
      cudaMemcpy(hsend.data(), d_send, hsend.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  std::vector<int64_t> scb, sdb, rcb, rdb;
  if (!scale_disp_bytes(sc, sdisp, esz, &scb, &sdb) || !scale_disp_bytes(rc, rdisp, esz, &rcb, &rdb)) {
    return false;
  }
  const char* sp = hsend.empty() ? nullptr : hsend.data();
  char* rp = hrecv.empty() ? nullptr : hrecv.data();
  if (!host_pairwise(dc, sp, scb, sdb, rp, rcb, rdb)) return false;
  for (int d = 0; d < dc.nranks; ++d) note_host_peer(dc, d, scb[(size_t)d]);
  if (total_recv > 0 &&
      cudaMemcpy(d_recv, hrecv.data(), hrecv.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  return true;
}

bool host_allreduce_sum_on(const gpu::DeviceComm& dc, MPI_Comm comm, void* d_buf, size_t count,
                           ElemKind kind) {
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  const size_t esz = elem_bytes(kind);
  MPI_Datatype dt = to_mpi_type(kind);
  std::vector<char> h(count * esz);
  if (cudaMemcpy(h.data(), d_buf, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  size_t off = 0;
  const size_t chunk = 1u << 20;
  while (off < count) {
    const int n = (int)std::min(chunk, count - off);
    if (MPI_Allreduce(MPI_IN_PLACE, h.data() + off * esz, n, dt, MPI_SUM, comm) != MPI_SUCCESS) {
      return false;
    }
    off += (size_t)n;
  }
  return cudaMemcpy(d_buf, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool host_allreduce_sum(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind) {
  return host_allreduce_sum_on(dc, dc.comm, d_buf, count, kind);
}

bool host_dev_allgather_on_comm(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int lsize,
                                const void* d_send, int64_t sc_elems, void* d_recv,
                                const std::vector<int64_t>& rc_elems,
                                const std::vector<int64_t>& rd_elems, int64_t total_elems,
                                size_t esz, int world_base, int world_scale) {
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  if (esz != 0 && (sc_elems > (int64_t)(std::numeric_limits<size_t>::max() / esz) ||
                   total_elems > (int64_t)(std::numeric_limits<size_t>::max() / esz))) {
    return false;
  }
  const int64_t slen = sc_elems * (int64_t)esz;
  std::vector<char> hsend((size_t)slen);
  std::vector<char> hrecv((size_t)total_elems * esz);
  if (slen > 0 && d_send &&
      cudaMemcpy(hsend.data(), d_send, hsend.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  if (slen > 0) {
    std::memcpy(hrecv.data() + (size_t)rd_elems[(size_t)lrank] * esz, hsend.data(), hsend.size());
  }
  for (int step = 1; step < lsize; ++step) {
    const int dst = (lrank + step) % lsize;
    const int src = (lrank + lsize - step) % lsize;
    const int64_t rlen = rc_elems[(size_t)src] * (int64_t)esz;
    char* rp = rlen > 0 ? hrecv.data() + (size_t)rd_elems[(size_t)src] * esz : nullptr;
    const char* sp = slen > 0 ? hsend.data() : nullptr;
    if (!mpi_sendrecv_bytes(comm, dst, sp, slen, src, rp, rlen, step)) return false;
    note_host_peer(dc, world_base + dst * world_scale, slen);
  }
  if (total_elems > 0 && d_recv &&
      cudaMemcpy(d_recv, hrecv.data(), hrecv.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  return true;
}

bool pinned_mpi_p2p_exchange(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int lsize,
                             const void* d_send, const std::vector<int64_t>& sc_elems,
                             const std::vector<int64_t>& sd_elems, void* d_recv,
                             const std::vector<int64_t>& rc_elems,
                             const std::vector<int64_t>& rd_elems, size_t esz, bool broadcast_send,
                             int64_t broadcast_sc_elems) {
  std::vector<int64_t> scb, sdb, rcb, rdb;
  if (!scale_disp_bytes(rc_elems, rd_elems, esz, &rcb, &rdb)) return false;
  int64_t send_b = 0;
  int64_t rem_send_b = 0;
  if (broadcast_send) {
    if (esz != 0 && broadcast_sc_elems > (int64_t)(std::numeric_limits<size_t>::max() / esz)) {
      return false;
    }
    send_b = broadcast_sc_elems * (int64_t)esz;
    scb.assign((size_t)lsize, send_b);
    sdb.assign((size_t)lsize, 0);
    rem_send_b = (lsize > 1) ? send_b * (int64_t)(lsize - 1) : 0;
  } else {
    if (!scale_disp_bytes(sc_elems, sd_elems, esz, &scb, &sdb)) return false;
    for (int p = 0; p < lsize; ++p) {
      send_b += scb[(size_t)p];
      if (p != lrank) rem_send_b += scb[(size_t)p];
    }
  }
  int64_t recv_b = 0;
  int64_t rem_recv_b = 0;
  for (int p = 0; p < lsize; ++p) {
    recv_b += rcb[(size_t)p];
    if (p != lrank) rem_recv_b += rcb[(size_t)p];
  }

  // Fast path: purely local traffic -> stay on GPU with D2D copy, zero PCIe/MPI.
  if (rem_send_b == 0 && rem_recv_b == 0) {
    const int64_t self_b = broadcast_send ? send_b : scb[(size_t)lrank];
    if (self_b > 0 && d_send && d_recv) {
      const char* sp = static_cast<const char*>(d_send) + (broadcast_send ? 0 : sdb[(size_t)lrank]);
      char* rp = static_cast<char*>(d_recv) + rdb[(size_t)lrank];
      if (cudaMemcpyAsync(rp, sp, (size_t)self_b, cudaMemcpyDeviceToDevice, dc.stream) !=
          cudaSuccess) {
        return false;
      }
    }
    return cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  PinnedTmp tmp_s, tmp_r;
  char* hsend = nullptr;
  char* hrecv = nullptr;
  if (!ensure_pinned_slab(&dc.pinned_send, &dc.pinned_send_cap, (size_t)std::max<int64_t>(0, send_b),
                          &tmp_s, &hsend) ||
      !ensure_pinned_slab(&dc.pinned_recv, &dc.pinned_recv_cap, (size_t)std::max<int64_t>(0, recv_b),
                          &tmp_r, &hrecv)) {
    return false;
  }

  if (send_b > 0 && d_send) {
    if (cudaMemcpyAsync(hsend, d_send, (size_t)send_b, cudaMemcpyDeviceToHost, dc.stream) !=
        cudaSuccess) {
      return false;
    }
  }
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;

  const int64_t self_b = broadcast_send ? send_b : scb[(size_t)lrank];
  if (self_b > 0 && hsend && hrecv) {
    std::memcpy(hrecv + rdb[(size_t)lrank], hsend + (broadcast_send ? 0 : sdb[(size_t)lrank]),
                (size_t)self_b);
  }

  // Simultaneous non-blocking exchange across all peer nodes (post Irecv before Isend).
  std::vector<MPI_Request> reqs;
  reqs.reserve((size_t)std::max(0, 2 * (lsize - 1)));
  for (int p = 0; p < lsize; ++p) {
    if (p == lrank) continue;
    for (int64_t off = 0; off < rcb[(size_t)p]; off += kHostMpiChunk) {
      const int n = (int)std::min(kHostMpiChunk, rcb[(size_t)p] - off);
      const int tag = (int)(off / kHostMpiChunk);
      MPI_Request rq = MPI_REQUEST_NULL;
      if (MPI_Irecv(hrecv + rdb[(size_t)p] + off, n, MPI_BYTE, p, tag, comm, &rq) != MPI_SUCCESS) {
        return false;
      }
      reqs.push_back(rq);
    }
  }
  for (int p = 0; p < lsize; ++p) {
    if (p == lrank) continue;
    const int64_t base_s = broadcast_send ? 0 : sdb[(size_t)p];
    for (int64_t off = 0; off < scb[(size_t)p]; off += kHostMpiChunk) {
      const int n = (int)std::min(kHostMpiChunk, scb[(size_t)p] - off);
      const int tag = (int)(off / kHostMpiChunk);
      MPI_Request rq = MPI_REQUEST_NULL;
      if (MPI_Isend(hsend + base_s + off, n, MPI_BYTE, p, tag, comm, &rq) != MPI_SUCCESS) {
        return false;
      }
      reqs.push_back(rq);
    }
  }
  if (!reqs.empty() &&
      MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
    return false;
  }

  if (recv_b > 0 && d_recv) {
    if (cudaMemcpyAsync(d_recv, hrecv, (size_t)recv_b, cudaMemcpyHostToDevice, dc.stream) !=
        cudaSuccess) {
      return false;
    }
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  }
  return true;
}

bool pinned_mpi_allreduce_on(const gpu::DeviceComm& dc, MPI_Comm comm, void* d_buf, size_t count,
                             ElemKind kind) {
  if (count == 0) return true;
  const size_t esz = elem_bytes(kind);
  const size_t bytes = count * esz;
  PinnedTmp tmp;
  char* hbuf = nullptr;
  if (!ensure_pinned_slab(&dc.pinned_send, &dc.pinned_send_cap, bytes, &tmp, &hbuf)) return false;
  if (cudaMemcpyAsync(hbuf, d_buf, bytes, cudaMemcpyDeviceToHost, dc.stream) != cudaSuccess ||
      cudaStreamSynchronize(dc.stream) != cudaSuccess) {
    return false;
  }
  MPI_Datatype dt = to_mpi_type(kind);
  const size_t chunk = 1u << 20;
  for (size_t off = 0; off < count; off += chunk) {
    const int n = (int)std::min(chunk, count - off);
    if (MPI_Allreduce(MPI_IN_PLACE, hbuf + off * esz, n, dt, MPI_SUM, comm) != MPI_SUCCESS) {
      return false;
    }
  }
  return cudaMemcpyAsync(d_buf, hbuf, bytes, cudaMemcpyHostToDevice, dc.stream) == cudaSuccess &&
         cudaStreamSynchronize(dc.stream) == cudaSuccess;
}

bool pinned_mpi_broadcast_on(const gpu::DeviceComm& dc, MPI_Comm comm, int lrank, int root,
                             void* d_buf, size_t count) {
  if (count == 0) return true;
  const size_t bytes = count * sizeof(int);
  PinnedTmp tmp;
  char* hbuf = nullptr;
  if (!ensure_pinned_slab(&dc.pinned_send, &dc.pinned_send_cap, bytes, &tmp, &hbuf)) return false;
  if (lrank == root) {
    if (cudaMemcpyAsync(hbuf, d_buf, bytes, cudaMemcpyDeviceToHost, dc.stream) != cudaSuccess ||
        cudaStreamSynchronize(dc.stream) != cudaSuccess) {
      return false;
    }
  }
  const size_t chunk = 1u << 20;
  for (size_t off = 0; off < count; off += chunk) {
    const int n = (int)std::min(chunk, count - off);
    if (MPI_Bcast(hbuf + off * sizeof(int), n, MPI_INT, root, comm) != MPI_SUCCESS) return false;
  }
  if (lrank != root) {
    if (cudaMemcpyAsync(d_buf, hbuf, bytes, cudaMemcpyHostToDevice, dc.stream) != cudaSuccess ||
        cudaStreamSynchronize(dc.stream) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool allreduce_two_tier(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind,
                        ncclRedOp_t op) {
  const int S = dc.node_size;
  const int lr = dc.local_rank;
  const size_t esz = elem_bytes(kind);
  const ncclDataType_t dt_nccl = to_nccl_type(kind);
  const MPI_Datatype dt_mpi = to_mpi_type(kind);
  char* bytes = static_cast<char*>(d_buf);

  if (dc.host_comm) {
    if (op != ncclSum) return false;
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
    std::vector<char> h(count * esz);
    if (cudaMemcpy(h.data(), d_buf, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const size_t chunk = 1u << 20;
    for (size_t off = 0; off < count; off += chunk) {
      const int n = (int)std::min(chunk, count - off);
      char* ptr = h.data() + off * esz;
      if (MPI_Reduce(lr == 0 ? MPI_IN_PLACE : ptr, ptr, n, dt_mpi, MPI_SUM, 0, dc.node_comm) !=
          MPI_SUCCESS) {
        return false;
      }
      if (lr == 0) {
        if (MPI_Allreduce(MPI_IN_PLACE, ptr, n, dt_mpi, MPI_SUM, dc.bridge_comm) != MPI_SUCCESS) {
          return false;
        }
      }
      if (MPI_Bcast(ptr, n, dt_mpi, 0, dc.node_comm) != MPI_SUCCESS) return false;
    }
    return cudaMemcpy(d_buf, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  // Small buffer: node Reduce(root=0) -> lane 0 Bridge AllReduce -> node Broadcast(root=0).
  if (count < (size_t)S * 4096ULL) {
    if (ncclReduce(d_buf, d_buf, count, dt_nccl, op, 0, dc.node_nccl, dc.stream) != ncclSuccess) {
      return false;
    }
    if (lr == 0) {
      if (dc.bridge_mpi) {
        if (op != ncclSum) return false;
        if (!pinned_mpi_allreduce_on(dc, dc.bridge_comm, d_buf, count, kind)) return false;
      } else {
        if (ncclAllReduce(d_buf, d_buf, count, dt_nccl, op, dc.bridge_nccl, dc.stream) !=
            ncclSuccess) {
          return false;
        }
      }
    }
    if (ncclBroadcast(d_buf, d_buf, count, dt_nccl, 0, dc.node_nccl, dc.stream) != ncclSuccess) {
      return false;
    }
    return true;
  }

  // Large buffer: shard across all S local lanes so every NIC transfers 1/S of the payload.
  auto slice_of = [count, S](int l, size_t* off, size_t* len) {
    size_t a = (count * (size_t)l) / (size_t)S;
    size_t b = (count * (size_t)(l + 1)) / (size_t)S;
    *off = a;
    *len = b - a;
  };
  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  for (int l = 0; l < S; ++l) {
    size_t off = 0, len = 0;
    slice_of(l, &off, &len);
    if (len > 0) {
      n_ok = n_ok && (ncclReduce(bytes + off * esz, bytes + off * esz, len, dt_nccl, op, l,
                                 dc.node_nccl, dc.stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;

  {
    size_t off = 0, len = 0;
    slice_of(lr, &off, &len);
    if (len > 0) {
      if (dc.bridge_mpi) {
        if (op != ncclSum) return false;
        if (!pinned_mpi_allreduce_on(dc, dc.bridge_comm, bytes + off * esz, len, kind)) {
          return false;
        }
      } else {
        if (ncclAllReduce(bytes + off * esz, bytes + off * esz, len, dt_nccl, op, dc.bridge_nccl,
                          dc.stream) != ncclSuccess) {
          return false;
        }
      }
    }
  }

  if (ncclGroupStart() != ncclSuccess) return false;
  for (int l = 0; l < S; ++l) {
    size_t off = 0, len = 0;
    slice_of(l, &off, &len);
    if (len > 0) {
      n_ok = n_ok && (ncclBroadcast(bytes + off * esz, bytes + off * esz, len, dt_nccl, l,
                                    dc.node_nccl, dc.stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  return true;
}

bool allgatherv_two_tier(const gpu::DeviceComm& dc, const void* d_send, int64_t sc,
                         const std::vector<int64_t>& rc, int64_t total, ElemKind kind,
                         void* d_recv) {
  const int M = dc.num_nodes;
  const int S = dc.node_size;
  const int nr = dc.node_id;
  const int lr = dc.local_rank;
  const size_t esz = elem_bytes(kind);

  std::vector<int64_t> lane_totals((size_t)S, 0);
  std::vector<int64_t> lane_node_off((size_t)S * (size_t)M, 0);
  for (int l = 0; l < S; ++l) {
    int64_t acc = 0;
    for (int n = 0; n < M; ++n) {
      lane_node_off[(size_t)l * (size_t)M + (size_t)n] = acc;
      acc += rc[(size_t)n * (size_t)S + (size_t)l];
    }
    lane_totals[(size_t)l] = acc;
  }
  std::vector<int64_t> n_rdisp;
  int64_t chk_tot = 0;
  if (!exclusive_scan_counts_i64(lane_totals, &n_rdisp, &chk_tot) || chk_tot != total) {
    return false;
  }

  std::vector<int64_t> b_rc((size_t)M, 0);
  std::vector<int64_t> b_rdisp((size_t)M, 0);
  for (int n = 0; n < M; ++n) {
    b_rc[(size_t)n] = rc[(size_t)n * (size_t)S + (size_t)lr];
    b_rdisp[(size_t)n] = lane_node_off[(size_t)lr * (size_t)M + (size_t)n];
  }
  const int64_t lane_total_my = lane_totals[(size_t)lr];

  // Build Step-3 permutation: (lane outer, node inner) -> global rank order (node outer, lane inner).
  std::vector<int64_t> dst_ptr;
  std::vector<int64_t> src_off;
  dst_ptr.reserve((size_t)dc.nranks + 1);
  src_off.reserve((size_t)dc.nranks);
  dst_ptr.push_back(0);
  int64_t cur = 0;
  for (int n = 0; n < M; ++n) {
    for (int l = 0; l < S; ++l) {
      int64_t len = rc[(size_t)n * (size_t)S + (size_t)l];
      if (len > 0) {
        src_off.push_back(n_rdisp[(size_t)l] + lane_node_off[(size_t)l * (size_t)M + (size_t)n]);
        cur += len;
        dst_ptr.push_back(cur);
      }
    }
  }
  const int n_chunks = (int)src_off.size();

  ScopedSlabUse slab_guard(dc);
  gpu::DevBuf<char> fb_b(dc), fb_mid(dc), fb_idx(dc);
  void* d_b_recv = nullptr;
  void* d_mid = nullptr;
  void* d_idx = nullptr;
  if (!ensure_tt_slab(dc, &dc.tt_s1_send, &dc.tt_s1_send_cap, (size_t)lane_total_my * esz, &fb_b,
                      &d_b_recv) ||
      !ensure_tt_slab(dc, &dc.tt_s1_recv, &dc.tt_s1_recv_cap, (size_t)total * esz, &fb_mid,
                      &d_mid)) {
    return false;
  }

  std::vector<int64_t> packed_idx;
  packed_idx.reserve(dst_ptr.size() + src_off.size());
  packed_idx.insert(packed_idx.end(), dst_ptr.begin(), dst_ptr.end());
  const size_t off_src = packed_idx.size();
  packed_idx.insert(packed_idx.end(), src_off.begin(), src_off.end());
  if (!packed_idx.empty()) {
    const size_t idx_bytes = packed_idx.size() * sizeof(int64_t);
    if (!ensure_tt_slab(dc, &dc.tt_idx_buf, &dc.tt_idx_buf_cap, idx_bytes, &fb_idx, &d_idx) ||
        cudaMemcpyAsync(d_idx, packed_idx.data(), idx_bytes, cudaMemcpyHostToDevice, dc.stream) !=
            cudaSuccess) {
      return false;
    }
  }

  bool ok = true;
  // Step 1: inter-node bridge allgather on lane lr (S-fold less inter-node traffic).
  if (lane_total_my > 0 || sc > 0) {
    if (dc.host_comm) {
      ok = host_dev_allgather_on_comm(dc, dc.bridge_comm, nr, M, d_send, sc, d_b_recv, b_rc,
                                      b_rdisp, lane_total_my, esz, lr, S);
    } else if (dc.bridge_mpi) {
      std::vector<int64_t> dummy_sc, dummy_sd;
      ok = pinned_mpi_p2p_exchange(dc, dc.bridge_comm, nr, M, d_send, dummy_sc, dummy_sd, d_b_recv,
                                   b_rc, b_rdisp, esz, /*broadcast_send=*/true, sc);
    } else {
      std::vector<int64_t> b_sc((size_t)M, sc);
      std::vector<int64_t> b_sdisp((size_t)M, 0);
      ok = nccl_p2p_exchange(dc.bridge_nccl, dc.stream, nr, M, kind, d_send, b_sc, b_sdisp,
                             d_b_recv, b_rc, b_rdisp);
    }
  }

  // Step 2: intra-node NVLink allgather across all S local GPUs.
  if (ok) {
    if (dc.host_comm) {
      ok = host_dev_allgather_on_comm(dc, dc.node_comm, lr, S, d_b_recv, lane_total_my, d_mid,
                                      lane_totals, n_rdisp, total, esz, nr * S, 1);
    } else {
      std::vector<int64_t> n_sc((size_t)S, lane_total_my);
      std::vector<int64_t> n_sdisp((size_t)S, 0);
      ok = nccl_p2p_exchange(dc.node_nccl, dc.stream, lr, S, kind, d_b_recv, n_sc, n_sdisp, d_mid,
                             lane_totals, n_rdisp);
    }
  }

  // Step 3: single HBM gather kernel restoring global rank order 0..P-1.
  if (ok && total > 0 && n_chunks > 0) {
    const int64_t* base = static_cast<const int64_t*>(d_idx);
    ok = launch_gather_chunks(dc, kind, total, 1, n_chunks, base, base + off_src, d_mid, d_recv);
  }
  if (dc.stream) {
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) ok = false;
  }
  return ok;
}

bool broadcast_two_tier(const gpu::DeviceComm& dc, void* d_buf, size_t count, int root) {
  const int M = dc.num_nodes;
  const int S = dc.node_size;
  const int nr = dc.node_id;
  const int lr = dc.local_rank;
  const int root_node = root / S;
  const int root_lane = root % S;

  if (dc.host_comm) {
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
    std::vector<int> h(count, 0);
    if (dc.rank == root &&
        cudaMemcpy(h.data(), d_buf, h.size() * sizeof(int), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
      return false;
    }
    const size_t chunk = 1u << 20;
    const int64_t total_b = (int64_t)h.size() * (int64_t)sizeof(int);
    if (lr == root_lane) {
      for (size_t off = 0; off < h.size(); off += chunk) {
        const int n = (int)std::min(chunk, h.size() - off);
        if (MPI_Bcast(h.data() + off, n, MPI_INT, root_node, dc.bridge_comm) != MPI_SUCCESS) {
          return false;
        }
      }
      if (dc.rank == root) {
        for (int n = 0; n < M; ++n) note_host_peer(dc, n * S + root_lane, total_b);
      }
    }
    for (size_t off = 0; off < h.size(); off += chunk) {
      const int n = (int)std::min(chunk, h.size() - off);
      if (MPI_Bcast(h.data() + off, n, MPI_INT, root_lane, dc.node_comm) != MPI_SUCCESS) {
        return false;
      }
    }
    if (lr == root_lane) {
      for (int l = 0; l < S; ++l) note_host_peer(dc, nr * S + l, total_b);
    }
    return cudaMemcpy(d_buf, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice) ==
           cudaSuccess;
  }

  // Step 1: inter-node bridge broadcast on root_lane only (S-fold less inter-node traffic).
  if (lr == root_lane) {
    if (dc.bridge_mpi) {
      if (!pinned_mpi_broadcast_on(dc, dc.bridge_comm, nr, root_node, d_buf, count)) return false;
    } else {
      if (ncclBroadcast(d_buf, d_buf, count, ncclInt32, root_node, dc.bridge_nccl, dc.stream) !=
          ncclSuccess) {
        return false;
      }
    }
  }
  // Step 2: intra-node NVLink broadcast from root_lane.
  if (ncclBroadcast(d_buf, d_buf, count, ncclInt32, root_lane, dc.node_nccl, dc.stream) !=
      ncclSuccess) {
    return false;
  }
  return true;
}

bool alltoallv_raw_i64(const gpu::DeviceComm& dc, const void* d_send,
                       const std::vector<int64_t>& send_counts, std::vector<int64_t>& recv_counts,
                       ElemKind kind, bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                       void* recv_ctx, const std::vector<int64_t>* known_recv_counts = nullptr,
                       gpu::TwoTierA2APlan* plan_2t = nullptr, int plan_mult = 1) {
  if ((int)send_counts.size() != dc.nranks) return false;
  size_t esz = elem_bytes(kind);
  if (should_try_two_tier_topo(dc)) {
    if (plan_2t) {
      int mult = std::max(1, plan_mult);
      std::vector<int64_t> unit_send = send_counts;
      if (mult > 1) {
        for (size_t i = 0; i < unit_send.size(); ++i) unit_send[i] /= (int64_t)mult;
      }
      if (!plan_2t->built || plan_2t->nranks != dc.nranks || plan_2t->node_size != dc.node_size ||
          plan_2t->num_nodes != dc.num_nodes || plan_2t->unit_send_cnt != unit_send) {
        if (!compute_two_tier_plan(dc, unit_send, /*compute_glob_sum=*/true, plan_2t)) {
          return false;
        }
      }
      int64_t payload_bytes = plan_2t->glob_sum_elems * (int64_t)mult * (int64_t)esz;
      if (!dc.nccl_comm || dc.two_tier_mode > 0 || payload_bytes >= kTwoTierMinBytes) {
        return exec_two_tier_plan(dc, *plan_2t, mult, d_send, kind, ensure_recv, recv_ctx,
                                  known_recv_counts != nullptr);
      }
    } else {
      bool use_2t = (!dc.nccl_comm || dc.two_tier_mode > 0);
      if (!use_2t) {
        int64_t loc_bytes = 0;
        for (int64_t c : send_counts) loc_bytes += c * (int64_t)esz;
        int64_t glob_bytes = loc_bytes;
        if (dc.nranks > 1) {
          auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
          if (MPI_Allreduce(&loc_bytes, &glob_bytes, 1, MPI_INT64_T, MPI_SUM, dc.comm) !=
              MPI_SUCCESS) {
            return false;
          }
          if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
        }
        use_2t = (glob_bytes >= kTwoTierMinBytes);
      }
      if (use_2t) {
        return alltoallv_two_tier(dc, d_send, send_counts, recv_counts, kind, ensure_recv, recv_ctx,
                                  known_recv_counts != nullptr);
      }
    }
  }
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

  if (dc.host_comm) {
    return host_alltoallv_device(dc, d_send, send_counts, sdisp, total_send, d_recv, recv_counts,
                                 rdisp, total_recv, esz);
  }
  if (!dc.nccl_comm) {
    if (!dc.bridge_mpi) return false;
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = pinned_mpi_p2p_exchange(dc, dc.comm, dc.rank, dc.nranks, d_send, send_counts, sdisp,
                                      d_recv, recv_counts, rdisp, esz);
    if (dc.prof_enabled) dc.prof.ms_nccl_a2a += elapsed_ms(tn0);
    return ok;
  }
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
  if (!d_buf) return false;
  if (should_use_two_tier_coll(dc)) {
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = allreduce_two_tier(dc, d_buf, count, kind, op);
    if (dc.prof_enabled) {
      if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.allreduce_calls += 1;
    }
    return ok;
  }
  if (dc.host_comm) {
    if (op != ncclSum) return false;
    if (dc.prof_enabled) dc.prof.allreduce_calls += 1;
    return host_allreduce_sum(dc, d_buf, count, kind);
  }
  if (!dc.nccl_comm) {
    if (!dc.bridge_mpi || op != ncclSum) return false;
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = pinned_mpi_allreduce_on(dc, dc.comm, d_buf, count, kind);
    if (dc.prof_enabled) {
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.allreduce_calls += 1;
    }
    return ok;
  }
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

  if (should_use_two_tier_coll(dc)) {
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = allgatherv_two_tier(dc, d_send, sc, rc, total, kind, d_recv);
    if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
    return ok;
  }

  if (dc.host_comm) {
    return host_dev_allgather_on_comm(dc, dc.comm, dc.rank, dc.nranks, d_send, sc, d_recv, rc,
                                      rdisp, total, esz, 0, 1);
  }
  if (!dc.nccl_comm) {
    if (!dc.bridge_mpi) return false;
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    std::vector<int64_t> dummy_sc, dummy_sd;
    bool ok = pinned_mpi_p2p_exchange(dc, dc.comm, dc.rank, dc.nranks, d_send, dummy_sc, dummy_sd,
                                      d_recv, rc, rdisp, esz, /*broadcast_send=*/true, sc);
    if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
    return ok;
  }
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

constexpr size_t kMaxDevPoolBytes = 4ULL << 30;
constexpr size_t kSmallPoolAcceptBytes = 64ULL << 10;

std::mutex& active_comms_mu() {
  static std::mutex mu;
  return mu;
}

std::vector<const DeviceComm*>& active_comms() {
  static std::vector<const DeviceComm*> v;
  return v;
}

void register_device_comm(const DeviceComm* dc) {
  if (!dc) return;
  std::lock_guard<std::mutex> lk(active_comms_mu());
  auto& v = active_comms();
  if (std::find(v.begin(), v.end(), dc) == v.end()) v.push_back(dc);
}

void unregister_device_comm(const DeviceComm* dc) {
  if (!dc) return;
  std::lock_guard<std::mutex> lk(active_comms_mu());
  auto& v = active_comms();
  v.erase(std::remove(v.begin(), v.end(), dc), v.end());
}

bool is_registered_locked(const DeviceComm* dc) {
  if (!dc) return false;
  const auto& v = active_comms();
  return std::find(v.begin(), v.end(), dc) != v.end();
}

void device_comm_moved(const DeviceComm* old_dc, const DeviceComm* new_dc) noexcept {
  if (!old_dc || !new_dc || old_dc == new_dc) return;
  try {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    auto& v = active_comms();
    auto it = std::find(v.begin(), v.end(), old_dc);
    if (it != v.end()) {
      *it = new_dc;
    }
  } catch (...) {
  }
}

void trim_all_gpu_pools() {
  std::vector<void*> to_free;
  std::vector<cudaStream_t> streams;
  {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    for (const DeviceComm* c : active_comms()) {
      if (!c) continue;
      if (c->stream) streams.push_back(c->stream);
      for (auto& slot : c->free_pool) {
        if (slot.first) to_free.push_back(slot.first);
      }
      c->free_pool.clear();
      if (!c->tt_slabs_in_use) {
        auto take_slab = [&](void*& ptr, size_t& cap) {
          if (ptr) {
            to_free.push_back(ptr);
            ptr = nullptr;
            cap = 0;
          }
        };
        take_slab(c->tt_s1_send, c->tt_s1_send_cap);
        take_slab(c->tt_s1_recv, c->tt_s1_recv_cap);
        take_slab(c->tt_s2_send, c->tt_s2_send_cap);
        take_slab(c->tt_idx_buf, c->tt_idx_buf_cap);
      }
    }
  }
  for (cudaStream_t st : streams) {
    if (st) cudaStreamSynchronize(st);
  }
  for (void* p : to_free) cudaFree(p);
  int dev = 0;
  cudaMemPool_t pool = nullptr;
  if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
      pool != nullptr) {
    cudaMemPoolTrimTo(pool, 0);
  }
}

void* dev_pool_acquire(const DeviceComm* dc, size_t need_bytes, size_t* out_cap_bytes) {
  if (out_cap_bytes) *out_cap_bytes = 0;
  if (need_bytes == 0) return nullptr;

  bool use_pool = false;
  size_t alloc_bytes = (need_bytes < 4096ULL) ? 4096ULL : ((need_bytes + 255ULL) & ~255ULL);
  size_t max_accept = std::max<size_t>(alloc_bytes * 2ULL, kSmallPoolAcceptBytes);
  void* evicted = nullptr;
  int rank_tag = -1;

  if (dc) {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    if (is_registered_locked(dc)) {
      use_pool = true;
      rank_tag = dc->rank;
      auto& pool = dc->free_pool;
      int best = -1;
      for (int i = 0; i < (int)pool.size(); ++i) {
        size_t cb = pool[(size_t)i].second;
        if (cb >= alloc_bytes && cb <= max_accept &&
            (best < 0 || cb < pool[(size_t)best].second)) {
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
        evicted = pool[(size_t)smallest].first;
        pool[(size_t)smallest] = pool.back();
        pool.pop_back();
      }
    }
  }
  if (evicted) cudaFree(evicted);

  size_t req_bytes = use_pool ? alloc_bytes : need_bytes;
  void* p = nullptr;
  cudaError_t err = cudaMalloc(&p, req_bytes);
  if (err != cudaSuccess) {
    cudaGetLastError();
    trim_all_gpu_pools();
    err = cudaMalloc(&p, req_bytes);
    if (err != cudaSuccess) {
      size_t f_b = 0, t_b = 0;
      cudaMemGetInfo(&f_b, &t_b);
      if (use_pool) {
        std::fprintf(stderr,
                     "[gpu r%d OOM] cudaMalloc(%.1f MiB) failed (%s), free=%.1f/%.1f MiB\n",
                     rank_tag, (double)req_bytes / (1024.0 * 1024.0), cudaGetErrorString(err),
                     (double)f_b / (1024.0 * 1024.0), (double)t_b / (1024.0 * 1024.0));
      } else {
        std::fprintf(stderr,
                     "[gpu OOM] cudaMalloc(%.1f MiB) failed (%s), free=%.1f/%.1f MiB\n",
                     (double)req_bytes / (1024.0 * 1024.0), cudaGetErrorString(err),
                     (double)f_b / (1024.0 * 1024.0), (double)t_b / (1024.0 * 1024.0));
      }
      return nullptr;
    }
  }
  if (out_cap_bytes) *out_cap_bytes = req_bytes;
  return p;
}

void dev_pool_release(const DeviceComm* dc, void* ptr, size_t cap_bytes) {
  if (!ptr) return;
  if (!dc || cap_bytes > kMaxDevPoolBytes) {
    cudaFree(ptr);
    return;
  }
  std::vector<void*> to_free;
  {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    if (!is_registered_locked(dc)) {
      to_free.push_back(ptr);
    } else {
      dc->free_pool.emplace_back(ptr, cap_bytes);
      size_t total = 0;
      for (const auto& s : dc->free_pool) total += s.second;
      while (total > kMaxDevPoolBytes && !dc->free_pool.empty()) {
        // Free the largest cached slab first.
        int largest = 0;
        for (int i = 1; i < (int)dc->free_pool.size(); ++i) {
          if (dc->free_pool[(size_t)i].second > dc->free_pool[(size_t)largest].second) largest = i;
        }
        total -= dc->free_pool[(size_t)largest].second;
        if (dc->free_pool[(size_t)largest].first) to_free.push_back(dc->free_pool[(size_t)largest].first);
        dc->free_pool[(size_t)largest] = dc->free_pool.back();
        dc->free_pool.pop_back();
      }
    }
  }
  for (void* p : to_free) cudaFree(p);
}

}  // namespace detail

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
  std::vector<void*> to_free;
  {
    std::lock_guard<std::mutex> lk(detail::active_comms_mu());
    auto& v = detail::active_comms();
    v.erase(std::remove(v.begin(), v.end(), dc), v.end());
    for (auto& slot : dc->free_pool) {
      if (slot.first) to_free.push_back(slot.first);
    }
    dc->free_pool.clear();
    auto take_slab = [&](void*& ptr, size_t& cap) {
      if (ptr) {
        to_free.push_back(ptr);
        ptr = nullptr;
        cap = 0;
      }
    };
    take_slab(dc->tt_s1_send, dc->tt_s1_send_cap);
    take_slab(dc->tt_s1_recv, dc->tt_s1_recv_cap);
    take_slab(dc->tt_s2_send, dc->tt_s2_send_cap);
    take_slab(dc->tt_idx_buf, dc->tt_idx_buf_cap);
    dc->tt_slabs_in_use = false;
  }
  if (dc->stream && !to_free.empty()) {
    cudaStreamSynchronize(dc->stream);
  }
  for (void* p : to_free) cudaFree(p);
  if (dc->pinned_send) {
    cudaFreeHost(dc->pinned_send);
    dc->pinned_send = nullptr;
    dc->pinned_send_cap = 0;
  }
  if (dc->pinned_recv) {
    cudaFreeHost(dc->pinned_recv);
    dc->pinned_recv = nullptr;
    dc->pinned_recv_cap = 0;
  }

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
  dc->host_comm = false;
  dc->bridge_mpi = false;
  dc->host_intra_bytes = 0;
  dc->host_inter_bytes = 0;
  dc->host_peer_bytes.clear();
  dc->host_peer_msgs.clear();
}

bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, int forced_node_size,
                      int rma_counts_mode, int two_tier_mode, bool host_comm, bool bridge_mpi) {
  if (!out || parent_comm == MPI_COMM_NULL) return false;
  DeviceComm tmp;
  tmp.rma_counts_mode = rma_counts_mode;
  tmp.two_tier_mode = two_tier_mode;
  tmp.host_comm = host_comm;
  tmp.bridge_mpi = (!host_comm && bridge_mpi);
  if (MPI_Comm_dup(parent_comm, &tmp.comm) != MPI_SUCCESS) return false;
  MPI_Comm_rank(tmp.comm, &tmp.rank);
  MPI_Comm_size(tmp.comm, &tmp.nranks);

  if (!check_all_ranks(tmp.comm, tmp.nranks, cudaStreamCreate(&tmp.stream) == cudaSuccess)) {
    return false;
  }

  if (tmp.nranks > 1) {
    // Detect homogeneous multi-node topology (or apply forced_node_size for testing) BEFORE
    // creating NCCL communicators so bridge_mpi can skip cross-node NCCL initialization.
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

    const bool need_global_nccl = !tmp.host_comm && !(tmp.bridge_mpi && tmp.num_nodes > 1);
    if (need_global_nccl &&
        !init_nccl_for_comm(tmp.comm, tmp.rank, tmp.nranks, tmp.stream, tmp, &tmp.nccl_comm)) {
      return false;
    }

    if (tmp.homogeneous_nodes && (tmp.two_tier_mode != 0 || tmp.bridge_mpi)) {
      bool split_ok =
          (MPI_Comm_split(tmp.comm, tmp.node_id, tmp.local_rank, &tmp.node_comm) == MPI_SUCCESS) &&
          (MPI_Comm_split(tmp.comm, tmp.local_rank, tmp.node_id, &tmp.bridge_comm) == MPI_SUCCESS);
      if (!check_all_ranks(tmp.comm, tmp.nranks, split_ok)) return false;

      if (!tmp.host_comm) {
        if (!init_nccl_for_comm(tmp.node_comm, tmp.local_rank, tmp.node_size, tmp.stream, tmp,
                                &tmp.node_nccl)) {
          return false;
        }
        if (!tmp.bridge_mpi &&
            !init_nccl_for_comm(tmp.bridge_comm, tmp.node_id, tmp.num_nodes, tmp.stream, tmp,
                                &tmp.bridge_nccl)) {
          return false;
        }
      }
    }
  }

  *out = std::move(tmp);
  detail::register_device_comm(out);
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
                            const std::vector<int64_t>& recv_counts, DevBuf<int>& recv,
                            TwoTierA2APlan* plan_2t, int plan_mult) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I32, ensure_devbuf_cb<int>,
                           &recv, &recv_counts, plan_2t, plan_mult);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int64_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int64_t>& recv,
                            TwoTierA2APlan* plan_2t, int plan_mult) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I64,
                           ensure_devbuf_cb<int64_t>, &recv, &recv_counts, plan_2t, plan_mult);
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
  if (!buf.ptr || root < 0 || root >= dc.nranks) return false;
  if (should_use_two_tier_coll(dc)) {
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = broadcast_two_tier(dc, buf.ptr, buf.len, root);
    if (dc.prof_enabled) {
      if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.bcast_calls += 1;
    }
    return ok;
  }
  if (dc.host_comm) {
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
    std::vector<int> h(buf.len, 0);
    if (dc.rank == root &&
        cudaMemcpy(h.data(), buf.ptr, h.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    size_t off = 0;
    const size_t chunk = 1u << 20;
    while (off < h.size()) {
      const int n = (int)std::min(chunk, h.size() - off);
      if (MPI_Bcast(h.data() + off, n, MPI_INT, root, dc.comm) != MPI_SUCCESS) return false;
      off += (size_t)n;
    }
    if (dc.rank == root) {
      for (int d = 0; d < dc.nranks; ++d) note_host_peer(dc, d, (int64_t)h.size() * (int64_t)sizeof(int));
    }
    if (dc.prof_enabled) dc.prof.bcast_calls += 1;
    return cudaMemcpy(buf.ptr, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  if (!dc.nccl_comm) {
    if (!dc.bridge_mpi) return false;
    if (dc.prof_enabled) cudaStreamSynchronize(dc.stream);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = pinned_mpi_broadcast_on(dc, dc.comm, dc.rank, root, buf.ptr, buf.len);
    if (dc.prof_enabled) {
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.bcast_calls += 1;
    }
    return ok;
  }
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

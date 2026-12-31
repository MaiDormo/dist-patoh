#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

__global__ void k_sorted_gid_rank_counts(int nranks, int n_gids, const int* __restrict__ v0,
                                         const int* __restrict__ sorted_gids,
                                         int* __restrict__ out_cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nranks) return;
  int lo_v = v0[r];
  int hi_v = v0[r + 1];
  if (lo_v >= hi_v || n_gids <= 0) {
    out_cnt[r] = 0;
    return;
  }
  int a = dev_lower_bound_i32(sorted_gids, n_gids, lo_v);
  int b = dev_lower_bound_i32(sorted_gids, n_gids, hi_v);
  out_cnt[r] = (b > a) ? (b - a) : 0;
}

__global__ void k_gid_to_loc_idx(int n_req, int v_lo, int v_hi, const int* __restrict__ req_gids,
                                 int* __restrict__ out_loc_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_req) return;
  int g = req_gids[i];
  out_loc_idx[i] = (g >= v_lo && g < v_hi) ? (g - v_lo) : -1;
}

template <typename T>
__global__ void k_gather_typed(int n, const int* __restrict__ idx, const T* __restrict__ src,
                               T* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  dst[i] = (li >= 0) ? src[li] : T(0);
}

__global__ void k_scatter_or_u32_from_i32(int n, const int* __restrict__ idx,
                                          const int* __restrict__ src, uint32_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  uint32_t val = (uint32_t)src[i];
  if (li >= 0 && val != 0u) atomicOr(&dst[li], val);
}

__global__ void k_pack_u32_bool_seg_bits(int tot_bytes, int nranks,
                                        const int64_t* __restrict__ byte_disp,
                                        const int64_t* __restrict__ item_disp,
                                        const uint32_t* __restrict__ src_ext,
                                        uint8_t* __restrict__ dst_bytes) {
  int ob = blockIdx.x * blockDim.x + threadIdx.x;
  if (ob >= tot_bytes) return;
  int lo = 0, hi = nranks;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (byte_disp[mid] <= (int64_t)ob)
      lo = mid;
    else
      hi = mid;
  }
  int64_t local_b = (int64_t)ob - byte_disp[lo];
  int64_t seg_beg = item_disp[lo];
  int64_t seg_end = item_disp[lo + 1];
  int64_t base = seg_beg + local_b * 8;
  uint8_t mask = 0u;
#pragma unroll
  for (int bit = 0; bit < 8; ++bit) {
    int64_t gi = base + bit;
    if (gi < seg_end && src_ext[gi] != 0u) mask |= (uint8_t)(1u << bit);
  }
  dst_bytes[ob] = mask;
}

__global__ void k_scatter_or_u32_seg_bits(int tot_bytes, int nranks,
                                          const int64_t* __restrict__ byte_disp,
                                          const int64_t* __restrict__ item_disp,
                                          const uint8_t* __restrict__ recv_bytes,
                                          const int* __restrict__ send_loc_idx,
                                          uint32_t* __restrict__ dst_loc) {
  int ob = blockIdx.x * blockDim.x + threadIdx.x;
  if (ob >= tot_bytes) return;
  uint8_t mask = recv_bytes[ob];
  if (mask == 0u) return;
  int lo = 0, hi = nranks;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (byte_disp[mid] <= (int64_t)ob)
      lo = mid;
    else
      hi = mid;
  }
  int64_t local_b = (int64_t)ob - byte_disp[lo];
  int64_t seg_beg = item_disp[lo];
  int64_t seg_end = item_disp[lo + 1];
  int64_t base = seg_beg + local_b * 8;
  while (mask) {
    int bit = __ffs((int)mask) - 1;
    mask &= (uint8_t)(mask - 1u);
    int64_t k = base + bit;
    if (k < seg_end) {
      int li = send_loc_idx[k];
      if (li >= 0) atomicOr(&dst_loc[li], 1u);
    }
  }
}

__global__ void k_gather_i32_to_u8(int n, const int* __restrict__ idx,
                                   const int* __restrict__ src, uint8_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  int v = (li >= 0) ? src[li] : -1;
  dst[i] = (v < 0) ? (uint8_t)255u : (uint8_t)(v & 0xff);
}

__device__ __forceinline__ int dev_halo_find_seg_i64(const int64_t* __restrict__ disp, int nranks,
                                                       int64_t idx) {
  int lo = 0, hi = nranks;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (disp[mid] <= idx)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

__global__ void k_halo_u8_dirty_count(int n_send, int nranks, const int64_t* __restrict__ sdisp,
                                      const int* __restrict__ send_loc_idx,
                                      const int* __restrict__ loc_in,
                                      const uint8_t* __restrict__ prev_send,
                                      uint8_t* __restrict__ dirty_flag,
                                      int* __restrict__ dirty_cnt) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int li = send_loc_idx[k];
  int v = (li >= 0) ? loc_in[li] : -1;
  uint8_t b = (v < 0) ? (uint8_t)255u : (uint8_t)(v & 0xff);
  uint8_t d = (b != prev_send[k]) ? 1u : 0u;
  dirty_flag[k] = d;
  if (d) {
    int r = dev_halo_find_seg_i64(sdisp, nranks, (int64_t)k);
    atomicAdd(&dirty_cnt[r], 1);
  }
}

__global__ void k_halo_u8_dirty_pack(int n_send, int nranks, const int64_t* __restrict__ sdisp,
                                     const int* __restrict__ send_loc_idx,
                                     const int* __restrict__ loc_in,
                                     const uint8_t* __restrict__ dirty_flag,
                                     int* __restrict__ dirty_cur, uint8_t* __restrict__ prev_send,
                                     int* __restrict__ out_packed) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send || !dirty_flag[k]) return;
  int li = send_loc_idx[k];
  int v = (li >= 0) ? loc_in[li] : -1;
  uint8_t b = (v < 0) ? (uint8_t)255u : (uint8_t)(v & 0xff);
  int r = dev_halo_find_seg_i64(sdisp, nranks, (int64_t)k);
  int pos = atomicAdd(&dirty_cur[r], 1);
  uint32_t slot = (uint32_t)(k - (int)sdisp[r]);
  out_packed[pos] = (int)((slot << 8) | (uint32_t)b);
  prev_send[k] = b;
}

__global__ void k_halo_u8_dirty_scatter(int n_recv, int nranks,
                                        const int64_t* __restrict__ dirty_rdisp,
                                        const int64_t* __restrict__ orig_rdisp,
                                        const int* __restrict__ recv_packed,
                                        uint8_t* __restrict__ prev_ghost) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_recv) return;
  int src = dev_halo_find_seg_i64(dirty_rdisp, nranks, (int64_t)j);
  uint32_t pk = (uint32_t)recv_packed[j];
  int64_t idx = orig_rdisp[src] + (int64_t)(pk >> 8);
  prev_ghost[idx] = (uint8_t)(pk & 0xffu);
}

__global__ void k_expand_u8_to_i32(int n, const uint8_t* __restrict__ src,
                                   int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint8_t b = src[i];
  dst[i] = (b == 255u) ? -1 : (int)b;
}

__device__ __forceinline__ int64_t dev_pack_cgp_val(int gid, uint64_t round_seed, int gain) {
  uint32_t prio = (uint32_t)(dev_mix64(gid, round_seed) >> 32);
  return (int64_t)(((uint64_t)(uint32_t)gain << 32) | (uint64_t)prio);
}

__host__ __device__ __forceinline__ int64_t dev_cgp_inactive() {
  return (int64_t)(((uint64_t)(uint32_t)INT_MIN << 32) | (uint64_t)(uint32_t)UINT_MAX);
}

__global__ void k_fill_loc_cgp(int loc, int v_lo, uint64_t round_seed,
                               const int* __restrict__ loc_active, const int* __restrict__ gains,
                               int64_t* __restrict__ out) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  out[li] = loc_active[li] ? dev_pack_cgp_val(v_lo + li, round_seed, gains[li]) : dev_cgp_inactive();
}

__global__ void k_gather_active_gain_i32(int n, const int* __restrict__ idx,
                                         const int* __restrict__ loc_active,
                                         const int* __restrict__ gains, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  dst[i] = (li >= 0 && loc_active[li]) ? gains[li] : INT_MIN;
}

__global__ void k_expand_gain_to_cgp(int ng, uint64_t round_seed,
                                     const int* __restrict__ ghost_gid,
                                     const int* __restrict__ recv_gain,
                                     int64_t* __restrict__ out_ghost_cgp) {
  int gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= ng) return;
  int g = recv_gain[gi];
  out_ghost_cgp[gi] = (g == INT_MIN) ? dev_cgp_inactive()
                                     : dev_pack_cgp_val(ghost_gid[gi], round_seed, g);
}

__global__ void k_fill_inactive_cgp(int ng, int64_t* __restrict__ out_ghost_cgp) {
  int gi = blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= ng) return;
  out_ghost_cgp[gi] = dev_cgp_inactive();
}

__global__ void k_halo_cgp_active_count(int n_send, int nranks,
                                        const int64_t* __restrict__ sdisp,
                                        const int* __restrict__ send_loc_idx,
                                        const int* __restrict__ loc_active,
                                        int* __restrict__ act_cnt) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int r = -1;
  if (k < n_send) {
    int li = send_loc_idx[k];
    if (li >= 0 && loc_active[li]) r = dev_halo_find_seg_i64(sdisp, nranks, (int64_t)k);
  }
  uint32_t peers = __match_any_sync(0xffffffffu, r);
  if (r >= 0 && (threadIdx.x & 31) == (__ffs((int)peers) - 1)) {
    atomicAdd(&act_cnt[r], __popc(peers));
  }
}

__global__ void k_halo_cgp_sparse_pack(int n_send, int nranks,
                                       const int64_t* __restrict__ sdisp,
                                       const int* __restrict__ send_loc_idx,
                                       const int* __restrict__ loc_active,
                                       const int* __restrict__ gains,
                                       int* __restrict__ act_cur,
                                       int* __restrict__ out_pk) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int r = -1;
  int li = -1;
  if (k < n_send) {
    li = send_loc_idx[k];
    if (li >= 0 && loc_active[li]) r = dev_halo_find_seg_i64(sdisp, nranks, (int64_t)k);
  }
  uint32_t peers = __match_any_sync(0xffffffffu, r);
  int lane = threadIdx.x & 31;
  int leader = __ffs((int)peers) - 1;
  int base = 0;
  if (r >= 0 && lane == leader) base = atomicAdd(&act_cur[r], __popc(peers));
  if (r >= 0) {
    base = __shfl_sync(peers, base, leader);
    int off = __popc(peers & ((1u << lane) - 1u));
    int pos = base + off;
    out_pk[(int64_t)pos * 2 + 0] = k - (int)sdisp[r];
    out_pk[(int64_t)pos * 2 + 1] = gains[li];
  }
}

__global__ void k_halo_cgp_sparse_scatter(int n_recv, int nranks, uint64_t round_seed,
                                          const int64_t* __restrict__ r_act_disp,
                                          const int64_t* __restrict__ orig_rdisp,
                                          const int* __restrict__ recv_pk,
                                          const int* __restrict__ ghost_gid,
                                          int64_t* __restrict__ out_ghost_cgp) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_recv) return;
  int src = dev_halo_find_seg_i64(r_act_disp, nranks, (int64_t)j);
  int64_t gi = orig_rdisp[src] + (int64_t)recv_pk[(int64_t)j * 2 + 0];
  int g = recv_pk[(int64_t)j * 2 + 1];
  out_ghost_cgp[gi] = dev_pack_cgp_val(ghost_gid[gi], round_seed, g);
}

template <typename T>
__global__ void k_reply_by_gid(int n_req, int v_lo, int v_hi, const int* __restrict__ req_gids,
                               const T* __restrict__ target_loc, T default_val,
                               T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_req) return;
  int g = req_gids[i];
  out_vals[i] = (g >= v_lo && g < v_hi) ? target_loc[g - v_lo] : default_val;
}

template <typename T>
__global__ void k_gather_by_gid_local(int n_q, int target_v_lo, int target_v_hi,
                                      const T* __restrict__ target_loc,
                                      const int* __restrict__ query_gid, T default_val,
                                      T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_q) return;
  int q = query_gid[i];
  out_vals[i] = (q >= target_v_lo && q < target_v_hi) ? target_loc[q - target_v_lo] : default_val;
}

template <typename T>
__global__ void k_gather_by_gid_ext(int n_q, int target_n, int target_v_lo, int target_v_hi,
                                    const T* __restrict__ target_loc,
                                    const int* __restrict__ rem_gid, const T* __restrict__ rem_vals,
                                    int n_rem, const int* __restrict__ query_gid, T default_val,
                                    T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_q) return;
  int q = query_gid[i];
  if (q >= target_v_lo && q < target_v_hi) {
    out_vals[i] = target_loc[q - target_v_lo];
    return;
  }
  if (q >= 0 && q < target_n && n_rem > 0 && rem_gid) {
    int pos = dev_lower_bound_i32(rem_gid, n_rem, q);
    if (pos < n_rem && rem_gid[pos] == q) {
      out_vals[i] = rem_vals[pos];
      return;
    }
  }
  out_vals[i] = default_val;
}

bool compute_sorted_owner_counts(cudaStream_t st, int nranks, int n_uniq,
                                 const gpu::DevBuf<int>& d_v0, const int* d_uniq_gid,
                                 std::vector<int64_t>* out_cnt) {
  out_cnt->assign((size_t)nranks, 0);
  if (n_uniq <= 0) return true;
  ScratchBuf<int> d_rcnt;
  if (!d_rcnt.ensure((size_t)nranks, st)) return false;
  k_sorted_gid_rank_counts<<<grid_for(nranks), kBlockSize, 0, st>>>(nranks, n_uniq, d_v0.ptr,
                                                                    d_uniq_gid, d_rcnt.ptr);
  std::vector<int> h_rcnt;
  if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
  for (int r = 0; r < nranks; ++r) (*out_cnt)[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
  return true;
}

template <typename T>
bool gather_reply_and_recv(const gpu::DeviceComm& dc, int target_n, int target_v_lo,
                           int target_v_hi, const gpu::DevBuf<T>& d_target_loc,
                           const int* d_uniq_gid, int n_uniq, const std::vector<int64_t>& req_sc,
                           T default_val, gpu::DevBuf<T>* d_rep_recv) {
  cudaStream_t st = dc.stream;
  gpu::DevBuf<int> d_req_send(dc), d_req_recv(dc);
  if (n_uniq > 0 && target_n > 0) {
    if (!d_req_send.ensure((size_t)n_uniq) ||
        cudaMemcpyAsync(d_req_send.ptr, d_uniq_gid, (size_t)n_uniq * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  std::vector<int64_t> req_rc;
  if (!gpu::device_alltoallv(dc, d_req_send, req_sc, d_req_recv, req_rc)) return false;
  d_req_send.reset();

  int n_in = (int)d_req_recv.len;
  gpu::DevBuf<T> d_rep_send(dc);
  if (n_in > 0) {
    if (!d_rep_send.ensure((size_t)n_in)) return false;
    k_reply_by_gid<T><<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, target_v_lo, target_v_hi, d_req_recv.ptr, d_target_loc.ptr, default_val,
        d_rep_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_req_recv.reset();
  return gpu::device_alltoallv_known(dc, d_rep_send, req_rc, req_sc, *d_rep_recv);
}

template <typename T>
bool gather_by_gid_impl(const gpu::DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                        int target_loc, const gpu::DevBuf<int>& d_target_v0,
                        const gpu::DevBuf<T>& d_target_loc, const int* d_query_gid, int n_queries,
                        T default_val, T* d_out_vals) {
  if (target_loc > 0 && d_target_loc.len < (size_t)target_loc) return false;
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (n_queries > 0) {
      k_gather_by_gid_local<T><<<grid_for(n_queries), kBlockSize, 0, st>>>(
          n_queries, target_v_lo, target_v_hi, d_target_loc.ptr, d_query_gid, default_val,
          d_out_vals);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  ScratchBuf<int> d_uniq_q;
  int n_uq = 0;
  if (n_queries > 0 && target_n > 0) {
    if (!extract_unique_remote_gids(st, target_n, target_v_lo, target_v_hi, d_query_gid,
                                    (int64_t)n_queries, &d_uniq_q, &n_uq)) {
      return false;
    }
  }
  std::vector<int64_t> req_sc;
  if (!compute_sorted_owner_counts(st, dc.nranks, n_uq, d_target_v0, d_uniq_q.ptr, &req_sc)) {
    return false;
  }

  gpu::DevBuf<T> d_rep_recv(dc);
  if (!gather_reply_and_recv<T>(dc, target_n, target_v_lo, target_v_hi, d_target_loc,
                                d_uniq_q.ptr, n_uq, req_sc, default_val, &d_rep_recv)) {
    return false;
  }

  if (n_queries > 0) {
    k_gather_by_gid_ext<T><<<grid_for(n_queries), kBlockSize, 0, st>>>(
        n_queries, target_n, target_v_lo, target_v_hi, d_target_loc.ptr, d_uniq_q.ptr,
        d_rep_recv.ptr, n_uq, d_query_gid, default_val, d_out_vals);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename T>
bool gather_sorted_unique_impl(const gpu::DeviceComm& dc, int target_n, int target_v_lo,
                               int target_v_hi, int target_loc, const gpu::DevBuf<int>& d_target_v0,
                               const gpu::DevBuf<T>& d_target_loc, const int* d_uniq_gid,
                               int n_uniq, T default_val, T* d_out_vals) {
  if (target_loc > 0 && d_target_loc.len < (size_t)target_loc) return false;
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (n_uniq > 0) {
      k_gather_by_gid_local<T><<<grid_for(n_uniq), kBlockSize, 0, st>>>(
          n_uniq, target_v_lo, target_v_hi, d_target_loc.ptr, d_uniq_gid, default_val, d_out_vals);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  std::vector<int64_t> req_sc;
  if (!compute_sorted_owner_counts(st, dc.nranks, (target_n > 0) ? n_uniq : 0, d_target_v0,
                                   d_uniq_gid, &req_sc)) {
    return false;
  }

  gpu::DevBuf<T> d_rep_recv(dc);
  if (!gather_reply_and_recv<T>(dc, target_n, target_v_lo, target_v_hi, d_target_loc, d_uniq_gid,
                                n_uniq, req_sc, default_val, &d_rep_recv)) {
    return false;
  }

  if (n_uniq > 0 && d_rep_recv.len == (size_t)n_uniq) {
    if (cudaMemcpyAsync(d_out_vals, d_rep_recv.ptr, (size_t)n_uniq * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename T>
bool halo_pull_typed(const gpu::DeviceComm& dc, const gpu::DeviceVertexHalo& halo,
                     const gpu::DevBuf<T>& d_loc_in, gpu::DevBuf<T>* d_ext_out) {
  if (!d_ext_out || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_ext_out->ensure((size_t)(loc + ng))) return false;
  if (loc > 0) {
    if (d_loc_in.len < (size_t)loc || !d_loc_in.ptr) return false;
    if (cudaMemcpyAsync(d_ext_out->ptr, d_loc_in.ptr, (size_t)loc * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  int n_send = (int)halo.send_loc_idx.len;
  gpu::DevBuf<T> d_send(dc), d_recv(dc);
  if (n_send > 0) {
    if (!d_send.ensure((size_t)n_send)) return false;
    k_gather_typed<T><<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, halo.send_loc_idx.ptr,
                                                               d_loc_in.ptr, d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_alltoallv_known(dc, d_send, halo.send_cnt, halo.recv_cnt, d_recv,
                                   &halo.pull_2t_plan)) {
    return false;
  }
  if (ng > 0 && d_recv.len == (size_t)ng) {
    if (cudaMemcpyAsync(d_ext_out->ptr + loc, d_recv.ptr, (size_t)ng * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

}  // namespace

namespace gpu {

bool device_halo_build(const DeviceComm& dc, int n, int v_lo, int v_hi, int loc,
                       const DevBuf<int>& d_v0, const int* d_pins_a, int64_t n_pins_a,
                       DeviceVertexHalo* out, const int* d_pins_b, int64_t n_pins_b) {
  if (!out) return false;
  out->reset();
  out->loc = loc;
  if (dc.nranks <= 1) {
    out->n_ghost = 0;
    out->send_cnt.assign(1, 0);
    out->recv_cnt.assign(1, 0);
    out->ready = true;
    return true;
  }

  cudaStream_t st = dc.stream;
  ScratchBuf<int> d_uniq;
  int n_ghost = 0;
  if (!extract_unique_remote_gids(st, n, v_lo, v_hi, d_pins_a, n_pins_a, &d_uniq, &n_ghost,
                                  d_pins_b, n_pins_b)) {
    return false;
  }
  out->n_ghost = n_ghost;
  if (n_ghost > 0) {
    if (!out->ghost_gid.ensure((size_t)n_ghost) ||
        cudaMemcpyAsync(out->ghost_gid.ptr, d_uniq.ptr, (size_t)n_ghost * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!compute_sorted_owner_counts(st, dc.nranks, n_ghost, d_v0, out->ghost_gid.ptr,
                                   &out->recv_cnt)) {
    return false;
  }

  // Exchange sorted ghost_gid lists to their owners -> owners get send_cnt & send_loc_idx
  DevBuf<int> d_req_send(dc), d_req_recv(dc);
  if (n_ghost > 0) {
    if (!d_req_send.ensure((size_t)n_ghost) ||
        cudaMemcpyAsync(d_req_send.ptr, out->ghost_gid.ptr, (size_t)n_ghost * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!device_alltoallv(dc, d_req_send, out->recv_cnt, d_req_recv, out->send_cnt)) return false;
  d_req_send.reset();

  int n_send = (int)d_req_recv.len;
  if (n_send > 0) {
    if (!out->send_loc_idx.ensure((size_t)n_send)) return false;
    k_gid_to_loc_idx<<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, v_lo, v_hi, d_req_recv.ptr,
                                                              out->send_loc_idx.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    out->send_loc_idx.reset();
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  out->ready = true;
  return true;
}

bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int>& d_loc_in, DevBuf<int>* d_ext_out) {
  return halo_pull_typed<int>(dc, halo, d_loc_in, d_ext_out);
}

bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int64_t>& d_loc_in, DevBuf<int64_t>* d_ext_out) {
  return halo_pull_typed<int64_t>(dc, halo, d_loc_in, d_ext_out);
}

bool device_halo_pull_u8_i32(const DeviceComm& dc, const DeviceVertexHalo& halo,
                             const DevBuf<int>& d_loc_in, DevBuf<int>* d_ext_out) {
  if (!d_ext_out || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_ext_out->ensure((size_t)(loc + ng))) return false;
  if (loc > 0) {
    if (d_loc_in.len < (size_t)loc || !d_loc_in.ptr) return false;
    if (cudaMemcpyAsync(d_ext_out->ptr, d_loc_in.ptr, (size_t)loc * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  int n_send = (int)halo.send_loc_idx.len;
  const bool use_dirty =
      (halo.part_cache_state == 1 && halo.part_cache_nranks == dc.nranks &&
       halo.part_prev_send.len == (size_t)n_send && halo.part_prev_ghost.len == (size_t)ng);

  if (use_dirty) {
    std::vector<int64_t> dirty_sc((size_t)dc.nranks, 0), dirty_rc;
    DevBuf<int> d_dirty_send(dc), d_dirty_recv(dc);
    if (n_send > 0) {
      ScratchBuf<int> d_dcnt, d_dcur;
      ScratchBuf<uint8_t> d_dflag;
      if (!d_dcnt.ensure((size_t)dc.nranks, st) ||
          cudaMemsetAsync(d_dcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
          !d_dflag.ensure((size_t)n_send, st)) {
        return false;
      }
      k_halo_u8_dirty_count<<<grid_for(n_send), kBlockSize, 0, st>>>(
          n_send, dc.nranks, halo.part_sdisp.ptr, halo.send_loc_idx.ptr, d_loc_in.ptr,
          halo.part_prev_send.ptr, d_dflag.ptr, d_dcnt.ptr);
      std::vector<int> h_dcnt;
      if (cudaGetLastError() != cudaSuccess || !d_dcnt.download(h_dcnt)) return false;
      std::vector<int> h_ddisp((size_t)dc.nranks, 0);
      int tot_dirty = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        h_ddisp[(size_t)r] = tot_dirty;
        dirty_sc[(size_t)r] = (int64_t)h_dcnt[(size_t)r];
        tot_dirty += h_dcnt[(size_t)r];
      }
      if (tot_dirty > 0) {
        if (!d_dcur.upload(h_ddisp, st) || !d_dirty_send.ensure((size_t)tot_dirty)) return false;
        k_halo_u8_dirty_pack<<<grid_for(n_send), kBlockSize, 0, st>>>(
            n_send, dc.nranks, halo.part_sdisp.ptr, halo.send_loc_idx.ptr, d_loc_in.ptr,
            d_dflag.ptr, d_dcur.ptr, halo.part_prev_send.ptr, d_dirty_send.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (!device_alltoallv(dc, d_dirty_send, dirty_sc, d_dirty_recv, dirty_rc)) return false;
    int64_t tot_rdirty = 0;
    std::vector<int64_t> h_drdisp((size_t)dc.nranks + 1, 0);
    for (int r = 0; r < dc.nranks; ++r) {
      h_drdisp[(size_t)r] = tot_rdirty;
      tot_rdirty += dirty_rc[(size_t)r];
    }
    h_drdisp[(size_t)dc.nranks] = tot_rdirty;
    if (tot_rdirty > 0 && ng > 0) {
      ScratchBuf<int64_t> d_drdisp;
      if (!d_drdisp.upload(h_drdisp, st)) return false;
      k_halo_u8_dirty_scatter<<<grid_for(tot_rdirty), kBlockSize, 0, st>>>(
          (int)tot_rdirty, dc.nranks, d_drdisp.ptr, halo.part_rdisp.ptr, d_dirty_recv.ptr,
          halo.part_prev_ghost.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (ng > 0) {
      k_expand_u8_to_i32<<<grid_for(ng), kBlockSize, 0, st>>>(ng, halo.part_prev_ghost.ptr,
                                                              d_ext_out->ptr + loc);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  DevBuf<uint8_t> d_send(dc), d_recv(dc);
  if (n_send > 0) {
    if (!d_send.ensure((size_t)n_send)) return false;
    k_gather_i32_to_u8<<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, halo.send_loc_idx.ptr,
                                                                d_loc_in.ptr, d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_alltoallv_known(dc, d_send, halo.send_cnt, halo.recv_cnt, d_recv,
                              &halo.pull_2t_plan)) {
    return false;
  }
  if (ng > 0 && d_recv.len == (size_t)ng) {
    k_expand_u8_to_i32<<<grid_for(ng), kBlockSize, 0, st>>>(ng, d_recv.ptr, d_ext_out->ptr + loc);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (halo.part_cache_state == 0) {
    int loc_ok = 1;
    for (int r = 0; r < dc.nranks; ++r) {
      if (halo.send_cnt[(size_t)r] >= (1LL << 24)) loc_ok = 0;
    }
    int loc_v[2] = {loc_ok, -n_send};
    int glob_v[2] = {loc_ok, -n_send};
    {
      ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(loc_v, glob_v, 2, MPI_INT, MPI_MIN, dc.comm);
    }
    int all_ok = glob_v[0];
    int max_n_send = -glob_v[1];
    if (all_ok && max_n_send >= 4096) {
      std::vector<int64_t> hs((size_t)dc.nranks + 1, 0), hr((size_t)dc.nranks + 1, 0);
      for (int r = 0; r < dc.nranks; ++r) {
        hs[(size_t)r + 1] = hs[(size_t)r] + halo.send_cnt[(size_t)r];
        hr[(size_t)r + 1] = hr[(size_t)r] + halo.recv_cnt[(size_t)r];
      }
      if (halo.part_sdisp.upload(hs) && halo.part_rdisp.upload(hr) &&
          halo.part_prev_send.ensure((size_t)n_send) && halo.part_prev_ghost.ensure((size_t)ng) &&
          (n_send == 0 || cudaMemcpyAsync(halo.part_prev_send.ptr, d_send.ptr, (size_t)n_send,
                                          cudaMemcpyDeviceToDevice, st) == cudaSuccess) &&
          (ng == 0 || cudaMemcpyAsync(halo.part_prev_ghost.ptr, d_recv.ptr, (size_t)ng,
                                      cudaMemcpyDeviceToDevice, st) == cudaSuccess)) {
        halo.part_cache_state = 1;
        halo.part_cache_nranks = dc.nranks;
        halo.part_max_send = max_n_send;
      }
    } else {
      halo.part_cache_state = -1;
    }
  }
  return true;
}

bool device_halo_pull_cgp(const DeviceComm& dc, const DeviceVertexHalo& halo, int v_lo,
                          uint64_t round_seed, const int* d_loc_active, const int* d_gains,
                          DevBuf<int64_t>* d_cgp_ext) {
  if (!d_cgp_ext || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_cgp_ext->ensure((size_t)(loc + ng))) return false;
  if (loc > 0) {
    if (!d_loc_active || !d_gains) return false;
    k_fill_loc_cgp<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, round_seed, d_loc_active,
                                                         d_gains, d_cgp_ext->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (dc.nranks <= 1) return true;

  int n_send = (int)halo.send_loc_idx.len;
  // Use sparse (slot, gain) pull only when part_cache already globally agreed the halo is large
  // (>= 262144 entries = 1 MB dense), avoiding MPI_Alltoall count-exchange latency on small halos.
  const bool use_sparse = (halo.part_cache_state == 1 && halo.part_cache_nranks == dc.nranks &&
                           halo.part_max_send >= 262144 &&
                           halo.part_sdisp.len == (size_t)dc.nranks + 1 &&
                           halo.part_rdisp.len == (size_t)dc.nranks + 1);
  if (use_sparse) {
    std::vector<int64_t> sc2((size_t)dc.nranks, 0), rc2;
    DevBuf<int> d_send_pk(dc), d_recv_pk(dc);
    if (n_send > 0) {
      ScratchBuf<int> d_acnt, d_acur;
      if (!d_acnt.ensure((size_t)dc.nranks, st) ||
          cudaMemsetAsync(d_acnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
        return false;
      }
      k_halo_cgp_active_count<<<grid_for(n_send), kBlockSize, 0, st>>>(
          n_send, dc.nranks, halo.part_sdisp.ptr, halo.send_loc_idx.ptr, d_loc_active, d_acnt.ptr);
      std::vector<int> h_acnt;
      if (cudaGetLastError() != cudaSuccess || !d_acnt.download(h_acnt)) return false;
      std::vector<int> h_adisp((size_t)dc.nranks, 0);
      int tot_act = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        h_adisp[(size_t)r] = tot_act;
        sc2[(size_t)r] = (int64_t)h_acnt[(size_t)r] * 2;
        tot_act += h_acnt[(size_t)r];
      }
      if (tot_act > 0) {
        if (!d_acur.upload(h_adisp, st) || !d_send_pk.ensure((size_t)tot_act * 2)) return false;
        k_halo_cgp_sparse_pack<<<grid_for(n_send), kBlockSize, 0, st>>>(
            n_send, dc.nranks, halo.part_sdisp.ptr, halo.send_loc_idx.ptr, d_loc_active, d_gains,
            d_acur.ptr, d_send_pk.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (!device_alltoallv(dc, d_send_pk, sc2, d_recv_pk, rc2)) return false;
    if (ng > 0) {
      k_fill_inactive_cgp<<<grid_for(ng), kBlockSize, 0, st>>>(ng, d_cgp_ext->ptr + loc);
      if (cudaGetLastError() != cudaSuccess) return false;
      std::vector<int64_t> h_radisp((size_t)dc.nranks + 1, 0);
      int64_t tot_ract = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        h_radisp[(size_t)r] = tot_ract;
        tot_ract += rc2[(size_t)r] / 2;
      }
      h_radisp[(size_t)dc.nranks] = tot_ract;
      if (tot_ract > 0) {
        ScratchBuf<int64_t> d_radisp;
        if (!d_radisp.upload(h_radisp, st)) return false;
        k_halo_cgp_sparse_scatter<<<grid_for(tot_ract), kBlockSize, 0, st>>>(
            (int)tot_ract, dc.nranks, round_seed, d_radisp.ptr, halo.part_rdisp.ptr, d_recv_pk.ptr,
            halo.ghost_gid.ptr, d_cgp_ext->ptr + loc);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    return true;
  }

  // Dense 4-byte prio-free gain halo pull for small halos (zero extra collectives/syncs).
  DevBuf<int> d_send_g(dc), d_recv_g(dc);
  if (n_send > 0) {
    if (!d_send_g.ensure((size_t)n_send)) return false;
    k_gather_active_gain_i32<<<grid_for(n_send), kBlockSize, 0, st>>>(
        n_send, halo.send_loc_idx.ptr, d_loc_active, d_gains, d_send_g.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_alltoallv_known(dc, d_send_g, halo.send_cnt, halo.recv_cnt, d_recv_g,
                              &halo.pull_2t_plan)) {
    return false;
  }
  if (ng > 0 && d_recv_g.len == (size_t)ng) {
    k_expand_gain_to_cgp<<<grid_for(ng), kBlockSize, 0, st>>>(ng, round_seed, halo.ghost_gid.ptr,
                                                              d_recv_g.ptr, d_cgp_ext->ptr + loc);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool device_halo_push_or(const DeviceComm& dc, const DeviceVertexHalo& halo,
                         const DevBuf<uint32_t>& d_ext_flags, DevBuf<uint32_t>* d_loc_flags) {
  if (!d_loc_flags || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_loc_flags->ensure((size_t)loc)) return false;
  if (loc > 0 && d_ext_flags.len >= (size_t)loc) {
    if (cudaMemcpyAsync(d_loc_flags->ptr, d_ext_flags.ptr, (size_t)loc * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  } else if (loc > 0) {
    if (cudaMemsetAsync(d_loc_flags->ptr, 0, (size_t)loc * sizeof(uint32_t), st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  DevBuf<int> d_send(dc), d_recv(dc);
  if (ng > 0) {
    if (d_ext_flags.len < (size_t)(loc + ng) || !d_ext_flags.ptr) return false;
    if (!d_send.ensure((size_t)ng) ||
        cudaMemcpyAsync(d_send.ptr, d_ext_flags.ptr + loc, (size_t)ng * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!device_alltoallv_known(dc, d_send, halo.recv_cnt, halo.send_cnt, d_recv, &halo.push_2t_plan)) {
    return false;
  }
  int n_recv = (int)d_recv.len;
  if (n_recv > 0 && halo.send_loc_idx.len == (size_t)n_recv && loc > 0) {
    k_scatter_or_u32_from_i32<<<grid_for(n_recv), kBlockSize, 0, st>>>(
        n_recv, halo.send_loc_idx.ptr, d_recv.ptr, d_loc_flags->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_halo_push_bool_or(const DeviceComm& dc, const DeviceVertexHalo& halo,
                              const DevBuf<uint32_t>& d_ext_flags, DevBuf<uint32_t>* d_loc_flags) {
  if (!d_loc_flags || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_loc_flags->ensure((size_t)loc)) return false;
  if (loc > 0 && d_ext_flags.len >= (size_t)loc) {
    if (cudaMemcpyAsync(d_loc_flags->ptr, d_ext_flags.ptr, (size_t)loc * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  } else if (loc > 0) {
    if (cudaMemsetAsync(d_loc_flags->ptr, 0, (size_t)loc * sizeof(uint32_t), st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  // Bit-pack bool flags (1 bit/vertex per rank segment, 8x smaller, zero extra collectives).
  std::vector<int64_t> sb((size_t)dc.nranks, 0), rb((size_t)dc.nranks, 0);
  std::vector<int64_t> sb_disp((size_t)dc.nranks + 1, 0), rb_disp((size_t)dc.nranks + 1, 0);
  std::vector<int64_t> si_disp((size_t)dc.nranks + 1, 0), ri_disp((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r) {
    int64_t s_cnt = halo.recv_cnt[(size_t)r];
    int64_t r_cnt = halo.send_cnt[(size_t)r];
    sb[(size_t)r] = (s_cnt + 7) >> 3;
    rb[(size_t)r] = (r_cnt + 7) >> 3;
    sb_disp[(size_t)r + 1] = sb_disp[(size_t)r] + sb[(size_t)r];
    rb_disp[(size_t)r + 1] = rb_disp[(size_t)r] + rb[(size_t)r];
    si_disp[(size_t)r + 1] = si_disp[(size_t)r] + s_cnt;
    ri_disp[(size_t)r + 1] = ri_disp[(size_t)r] + r_cnt;
  }
  int64_t tot_sb = sb_disp.back();
  int64_t tot_rb = rb_disp.back();
  DevBuf<uint8_t> d_send(dc), d_recv(dc);
  if (ng > 0 && tot_sb > 0) {
    if (d_ext_flags.len < (size_t)(loc + ng) || !d_ext_flags.ptr) return false;
    ScratchBuf<int64_t> d_sb_disp, d_si_disp;
    if (!d_send.ensure((size_t)tot_sb) || !d_sb_disp.upload(sb_disp, st) ||
        !d_si_disp.upload(si_disp, st)) {
      return false;
    }
    k_pack_u32_bool_seg_bits<<<grid_for(tot_sb), kBlockSize, 0, st>>>(
        (int)tot_sb, dc.nranks, d_sb_disp.ptr, d_si_disp.ptr, d_ext_flags.ptr + loc, d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_alltoallv_known(dc, d_send, sb, rb, d_recv, nullptr)) return false;
  if (tot_rb > 0 && d_recv.len == (size_t)tot_rb && loc > 0) {
    ScratchBuf<int64_t> d_rb_disp, d_ri_disp;
    if (!d_rb_disp.upload(rb_disp, st) || !d_ri_disp.upload(ri_disp, st)) return false;
    k_scatter_or_u32_seg_bits<<<grid_for(tot_rb), kBlockSize, 0, st>>>(
        (int)tot_rb, dc.nranks, d_rb_disp.ptr, d_ri_disp.ptr, d_recv.ptr, halo.send_loc_idx.ptr,
        d_loc_flags->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_gather_by_gid(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                          int target_loc, const DevBuf<int>& d_target_v0,
                          const DevBuf<int>& d_target_loc, const int* d_query_gid, int n_queries,
                          int default_val, int* d_out_vals) {
  return gather_by_gid_impl<int>(dc, target_n, target_v_lo, target_v_hi, target_loc, d_target_v0,
                                 d_target_loc, d_query_gid, n_queries, default_val, d_out_vals);
}

bool device_gather_by_gid_i64(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                              int target_loc, const DevBuf<int>& d_target_v0,
                              const DevBuf<int64_t>& d_target_loc, const int* d_query_gid,
                              int n_queries, int64_t default_val, int64_t* d_out_vals) {
  return gather_by_gid_impl<int64_t>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                     d_target_v0, d_target_loc, d_query_gid, n_queries, default_val,
                                     d_out_vals);
}

bool device_gather_sorted_unique(const DeviceComm& dc, int target_n, int target_v_lo,
                                 int target_v_hi, int target_loc, const DevBuf<int>& d_target_v0,
                                 const DevBuf<int>& d_target_loc, const int* d_uniq_gid, int n_uniq,
                                 int default_val, int* d_out_vals) {
  return gather_sorted_unique_impl<int>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                        d_target_v0, d_target_loc, d_uniq_gid, n_uniq, default_val,
                                        d_out_vals);
}

bool device_gather_sorted_unique_i64(const DeviceComm& dc, int target_n, int target_v_lo,
                                     int target_v_hi, int target_loc,
                                     const DevBuf<int>& d_target_v0,
                                     const DevBuf<int64_t>& d_target_loc, const int* d_uniq_gid,
                                     int n_uniq, int64_t default_val, int64_t* d_out_vals) {
  return gather_sorted_unique_impl<int64_t>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                            d_target_v0, d_target_loc, d_uniq_gid, n_uniq,
                                            default_val, d_out_vals);
}

}  // namespace gpu

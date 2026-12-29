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

__global__ void k_scatter_or_u32_from_u8(int n, const int* __restrict__ idx,
                                         const uint8_t* __restrict__ src,
                                         uint32_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  uint8_t val = src[i];
  if (li >= 0 && val != 0u) atomicOr(&dst[li], (uint32_t)val);
}

__global__ void k_pack_u32_bool_to_u8(int n, const uint32_t* __restrict__ src,
                                      uint8_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = (src[i] != 0u) ? (uint8_t)1u : (uint8_t)0u;
}

__global__ void k_gather_i32_to_u8(int n, const int* __restrict__ idx,
                                   const int* __restrict__ src, uint8_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  int v = (li >= 0) ? src[li] : -1;
  dst[i] = (v < 0) ? (uint8_t)255u : (uint8_t)(v & 0xff);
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

  // Dense 4-byte prio-free gain halo pull (2x smaller than 8-byte cgp, zero extra collectives/syncs).
  int n_send = (int)halo.send_loc_idx.len;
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

  DevBuf<uint8_t> d_send(dc), d_recv(dc);
  if (ng > 0) {
    if (d_ext_flags.len < (size_t)(loc + ng) || !d_ext_flags.ptr) return false;
    if (!d_send.ensure((size_t)ng)) return false;
    k_pack_u32_bool_to_u8<<<grid_for(ng), kBlockSize, 0, st>>>(ng, d_ext_flags.ptr + loc,
                                                               d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_alltoallv_known(dc, d_send, halo.recv_cnt, halo.send_cnt, d_recv, &halo.push_2t_plan)) {
    return false;
  }
  int n_recv = (int)d_recv.len;
  if (n_recv > 0 && halo.send_loc_idx.len == (size_t)n_recv && loc > 0) {
    k_scatter_or_u32_from_u8<<<grid_for(n_recv), kBlockSize, 0, st>>>(
        n_recv, halo.send_loc_idx.ptr, d_recv.ptr, d_loc_flags->ptr);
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

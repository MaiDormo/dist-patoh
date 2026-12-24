#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "gpu/device_coarsest_gpu.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_refine_internal.cuh"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::build_csr_ptr_from_i32;
using detail::cub_sort_pairs_u64_i32;
using detail::dev_block_find_seg;
using detail::dev_mix64;
using detail::dev_upper_bound_seg;
using detail::graph_v_range;
using detail::grid_for;
using detail::kBlockSize;
using detail::kDefaultGhostBins;
using detail::kEvalWarpsPerBlock;
using detail::kEvalWarpThreads;
using detail::ScratchBuf;
using detail::select_bucket_prefix_step;
using detail::solve_coarsest_batched_gpu;

__global__ void k_bfs_expand_warp(int loc, int v_lo, uint64_t bfs_seed,
                                  const int64_t* __restrict__ inc_ptr,
                                  const uint8_t* __restrict__ g0, int* __restrict__ loc_part,
                                  int* __restrict__ out_cnt,
                                  unsigned long long* __restrict__ out_best_kv) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (li >= loc) return;
  if (loc_part[li] != 1) return;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int hit = 0;
  for (int64_t j = nb + lane; j < ne; j += 32) {
    if (g0[j] > 0) {
      hit = 1;
      break;
    }
  }
  if (__any_sync(0xffffffffu, hit) && lane == 0) {
    int v = v_lo + li;
    loc_part[li] = 0;
    atomicAdd(out_cnt, 1);
    uint64_t h = (dev_mix64(v, bfs_seed) & 0xffffffff00000000ULL) | (uint32_t)v;
    atomicMax(out_best_kv, (unsigned long long)h);
  }
}

__global__ void k_fill_part_const(int n_verts, int val, int* __restrict__ part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n_verts) part[v] = val;
}

__global__ void k_set_single_vertex(int target_v, int val, int* __restrict__ part) {
  if (threadIdx.x == 0 && blockIdx.x == 0) part[target_v] = val;
}

constexpr double kDiffQ = 67108864.0;
constexpr double kInvDiffQ = 1.0 / 67108864.0;

__global__ void k_diff_init_deg_owned(int n_owned, int n, bool unit_net_w,
                                      const int* __restrict__ owned_w,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ owned_data,
                                      int64_t* __restrict__ den) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (len < 2) return;
  int wi = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) atomicAdd(reinterpret_cast<unsigned long long*>(&den[u]), w);
  }
}

__global__ void k_diff_init_deg_hubs(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                     const int* __restrict__ hub_w,
                                     const int* __restrict__ hub_size,
                                     const int64_t* __restrict__ hub_ptr,
                                     const int* __restrict__ hub_data, int64_t* __restrict__ den) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (hi < 0) return;
  int u = hub_data[p];
  if (u < 0 || u >= n) return;
  int sz = hub_size ? hub_size[hi] : 2;
  if (sz < 2) return;
  int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
  unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
  atomicAdd(reinterpret_cast<unsigned long long*>(&den[u]), w);
}

__global__ void k_diff_step_owned(int n_owned, int n, bool unit_net_w,
                                  const int* __restrict__ owned_w,
                                  const int64_t* __restrict__ owned_ptr,
                                  const int* __restrict__ owned_data, const double* __restrict__ x,
                                  int64_t* __restrict__ num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (len < 2) return;
  int wi = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  double w = (wi > 1) ? (double)wi : 1.0;
  double sum = 0.0;
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) sum += x[u];
  }
  double scale = w / (double)(len - 1);
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) {
      int64_t q = (int64_t)llround(scale * (sum - x[u]) * kDiffQ);
      atomicAdd(reinterpret_cast<unsigned long long*>(&num[u]), static_cast<unsigned long long>(q));
    }
  }
}



__global__ void k_pack_hub_i64_send(int n, const int* __restrict__ send_idx,
                                    const int64_t* __restrict__ loc_val,
                                    int64_t* __restrict__ out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out[k] = loc_val[send_idx[k]];
}

__global__ void k_accum_own_hub_i64(int n_recv, const int* __restrict__ recv_slot,
                                    const int64_t* __restrict__ recv_bits,
                                    int64_t* __restrict__ own_sum) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s >= 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&own_sum[s]),
              static_cast<unsigned long long>(recv_bits[k]));
  }
}

__global__ void k_gather_own_hub_i64(int n_recv, const int* __restrict__ recv_slot,
                                     const int64_t* __restrict__ own_sum,
                                     int64_t* __restrict__ reply_bits) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  reply_bits[k] = (s >= 0) ? own_sum[s] : 0LL;
}

__global__ void k_unpack_hub_i64(int n, const int* __restrict__ send_idx,
                                 const int64_t* __restrict__ recv_bits,
                                 int64_t* __restrict__ out_val) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out_val[send_idx[k]] = recv_bits[k];
}

__global__ void k_diff_step_hubs(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                 const int* __restrict__ hub_w, const int* __restrict__ hub_size,
                                 const int64_t* __restrict__ hub_ptr,
                                 const int* __restrict__ hub_data,
                                 const int64_t* __restrict__ hub_sum_q,
                                 const double* __restrict__ x, int64_t* __restrict__ num) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (hi < 0) return;
  int u = hub_data[p];
  if (u < 0 || u >= n) return;
  int sz = hub_size ? hub_size[hi] : 2;
  if (sz < 2) return;
  int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
  double w = (wi > 1) ? (double)wi : 1.0;
  double scale = w / (double)(sz - 1);
  double S = (double)hub_sum_q[hi] * kInvDiffQ;
  int64_t q = (int64_t)llround(scale * (S - x[u]) * kDiffQ);
  atomicAdd(reinterpret_cast<unsigned long long*>(&num[u]), static_cast<unsigned long long>(q));
}

constexpr int kDiffSmemMaxN = 2048;
constexpr int64_t kDiffTilePins = 4096;

__global__ void k_diff_init_deg_owned_smem(int n_owned, int n, bool unit_net_w,
                                           const int* __restrict__ owned_w,
                                           const int64_t* __restrict__ owned_ptr,
                                           const int* __restrict__ owned_data,
                                           int64_t* __restrict__ den) {
  extern __shared__ unsigned long long sm_den[];
  int tid = threadIdx.x;
  for (int v = tid; v < n; v += blockDim.x) sm_den[v] = 0ULL;
  __syncthreads();
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < n_owned; i += stride) {
    int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
    if (end - b < 2) continue;
    int wi = (unit_net_w || !owned_w) ? 1 : owned_w[i];
    unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
    for (int64_t p = b; p < end; ++p) {
      int u = owned_data[p];
      if (u >= 0 && u < n) atomicAdd(&sm_den[u], w);
    }
  }
  __syncthreads();
  for (int v = tid; v < n; v += blockDim.x) {
    unsigned long long s = sm_den[v];
    if (s != 0ULL) atomicAdd(reinterpret_cast<unsigned long long*>(&den[v]), s);
  }
}

__global__ void k_diff_init_deg_hubs_smem(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                          const int* __restrict__ hub_w,
                                          const int* __restrict__ hub_size,
                                          const int64_t* __restrict__ hub_ptr,
                                          const int* __restrict__ hub_data,
                                          int64_t* __restrict__ den) {
  extern __shared__ unsigned long long sm_den[];
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  for (int v = tid; v < n; v += blockDim.x) sm_den[v] = 0ULL;
  __syncthreads();

  int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
  for (int64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    int64_t p_lo = tile * kDiffTilePins;
    int64_t p_hi = p_lo + kDiffTilePins;
    if (p_hi > tot_hp) p_hi = tot_hp;
    if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
    if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
    __syncthreads();
    int hi_lo = sm_lo, hi_hi = sm_hi;
    if (hi_lo == hi_hi) {
      int hi = hi_lo;
      int sz = hub_size ? hub_size[hi] : 2;
      if (sz >= 2) {
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
        for (int64_t p = p_lo + tid; p < p_hi; p += blockDim.x) {
          int u = hub_data[p];
          if (u >= 0 && u < n) atomicAdd(&sm_den[u], w);
        }
      }
    } else if (hi_hi - hi_lo < 8) {
      for (int hi = hi_lo; hi <= hi_hi; ++hi) {
        int sz = hub_size ? hub_size[hi] : 2;
        if (sz < 2) continue;
        int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
        if (eb < p_lo) eb = p_lo;
        if (ee > p_hi) ee = p_hi;
        if (eb >= ee) continue;
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
        for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
          int u = hub_data[p];
          if (u >= 0 && u < n) atomicAdd(&sm_den[u], w);
        }
      }
    } else {
      for (int hi = hi_lo + wid; hi <= hi_hi; hi += nwarps) {
        int sz = hub_size ? hub_size[hi] : 2;
        if (sz < 2) continue;
        int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
        if (eb < p_lo) eb = p_lo;
        if (ee > p_hi) ee = p_hi;
        if (eb >= ee) continue;
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        unsigned long long w = (unsigned long long)(wi > 1 ? wi : 1);
        for (int64_t p = eb + lane; p < ee; p += 32) {
          int u = hub_data[p];
          if (u >= 0 && u < n) atomicAdd(&sm_den[u], w);
        }
      }
    }
    __syncthreads();
  }
  for (int v = tid; v < n; v += blockDim.x) {
    unsigned long long s = sm_den[v];
    if (s != 0ULL) atomicAdd(reinterpret_cast<unsigned long long*>(&den[v]), s);
  }
}

__global__ void k_diff_step_owned_smem(int n_owned, int n, bool unit_net_w,
                                       const int* __restrict__ owned_w,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       const double* __restrict__ x, int64_t* __restrict__ num) {
  extern __shared__ unsigned long long sm_raw[];
  unsigned long long* sm_num = sm_raw;
  double* sm_x = reinterpret_cast<double*>(sm_raw + n);
  int tid = threadIdx.x;
  for (int v = tid; v < n; v += blockDim.x) {
    sm_num[v] = 0ULL;
    sm_x[v] = x[v];
  }
  __syncthreads();
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < n_owned; i += stride) {
    int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
    int len = (int)(end - b);
    if (len < 2) continue;
    int wi = (unit_net_w || !owned_w) ? 1 : owned_w[i];
    double w = (wi > 1) ? (double)wi : 1.0;
    double sum = 0.0;
    for (int64_t p = b; p < end; ++p) {
      int u = owned_data[p];
      if (u >= 0 && u < n) sum += sm_x[u];
    }
    double scale = w / (double)(len - 1);
    for (int64_t p = b; p < end; ++p) {
      int u = owned_data[p];
      if (u >= 0 && u < n) {
        int64_t q = (int64_t)llround(scale * (sum - sm_x[u]) * kDiffQ);
        atomicAdd(&sm_num[u], static_cast<unsigned long long>(q));
      }
    }
  }
  __syncthreads();
  for (int v = tid; v < n; v += blockDim.x) {
    unsigned long long s = sm_num[v];
    if (s != 0ULL) atomicAdd(reinterpret_cast<unsigned long long*>(&num[v]), s);
  }
}

__global__ void k_diff_hub_local_sums_tiled(int64_t tot_hp, int n_hubs, int n,
                                            const int64_t* __restrict__ hub_ptr,
                                            const int* __restrict__ hub_data,
                                            const double* __restrict__ x,
                                            int64_t* __restrict__ loc_hsum) {
  extern __shared__ double sm_x[];
  __shared__ int sm_lo, sm_hi;
  __shared__ unsigned long long sm_warp[kBlockSize / 32];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  const bool use_smx = (n <= kDiffSmemMaxN);
  if (use_smx) {
    for (int v = tid; v < n; v += blockDim.x) sm_x[v] = x[v];
    __syncthreads();
  }

  int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
  for (int64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    int64_t p_lo = tile * kDiffTilePins;
    int64_t p_hi = p_lo + kDiffTilePins;
    if (p_hi > tot_hp) p_hi = tot_hp;
    if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
    if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
    __syncthreads();
    int hi_lo = sm_lo, hi_hi = sm_hi;
    if (hi_hi - hi_lo < 8) {
      for (int hi = hi_lo; hi <= hi_hi; ++hi) {
        int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
        int64_t eb = (hb < p_lo) ? p_lo : hb;
        int64_t ee = (he > p_hi) ? p_hi : he;
        int64_t acc = 0;
        for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
          int u = hub_data[p];
          if (u >= 0 && u < n) {
            double xu = use_smx ? sm_x[u] : x[u];
            acc += (int64_t)llround(xu * kDiffQ);
          }
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sm_warp[wid] = static_cast<unsigned long long>(acc);
        __syncthreads();
        if (wid == 0) {
          int64_t s = (lane < nwarps) ? static_cast<int64_t>(sm_warp[lane]) : 0LL;
          for (int off = nwarps >> 1; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
          }
          if (lane == 0 && s != 0LL) {
            if (eb == hb && ee == he) {
              loc_hsum[hi] = s;
            } else {
              atomicAdd(reinterpret_cast<unsigned long long*>(&loc_hsum[hi]),
                        static_cast<unsigned long long>(s));
            }
          }
        }
        __syncthreads();
      }
    } else {
      for (int hi = hi_lo + wid; hi <= hi_hi; hi += nwarps) {
        int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
        int64_t eb = (hb < p_lo) ? p_lo : hb;
        int64_t ee = (he > p_hi) ? p_hi : he;
        if (eb >= ee) continue;
        int64_t acc = 0;
        for (int64_t p = eb + lane; p < ee; p += 32) {
          int u = hub_data[p];
          if (u >= 0 && u < n) {
            double xu = use_smx ? sm_x[u] : x[u];
            acc += (int64_t)llround(xu * kDiffQ);
          }
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0 && acc != 0LL) {
          if (eb == hb && ee == he) {
            loc_hsum[hi] = acc;
          } else {
            atomicAdd(reinterpret_cast<unsigned long long*>(&loc_hsum[hi]),
                      static_cast<unsigned long long>(acc));
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ void k_diff_step_hubs_smem(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                      const int* __restrict__ hub_w,
                                      const int* __restrict__ hub_size,
                                      const int64_t* __restrict__ hub_ptr,
                                      const int* __restrict__ hub_data,
                                      const int64_t* __restrict__ hub_sum_q,
                                      const double* __restrict__ x, int64_t* __restrict__ num) {
  extern __shared__ unsigned long long sm_raw[];
  unsigned long long* sm_num = sm_raw;
  double* sm_x = reinterpret_cast<double*>(sm_raw + n);
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  for (int v = tid; v < n; v += blockDim.x) {
    sm_num[v] = 0ULL;
    sm_x[v] = x[v];
  }
  __syncthreads();

  int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
  for (int64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    int64_t p_lo = tile * kDiffTilePins;
    int64_t p_hi = p_lo + kDiffTilePins;
    if (p_hi > tot_hp) p_hi = tot_hp;
    if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
    if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
    __syncthreads();
    int hi_lo = sm_lo, hi_hi = sm_hi;
    if (hi_lo == hi_hi) {
      int hi = hi_lo;
      int sz = hub_size ? hub_size[hi] : 2;
      if (sz >= 2) {
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        double w = (wi > 1) ? (double)wi : 1.0;
        double scale = w / (double)(sz - 1);
        double S = (double)hub_sum_q[hi] * kInvDiffQ;
        for (int64_t p = p_lo + tid; p < p_hi; p += blockDim.x) {
          int u = hub_data[p];
          if (u >= 0 && u < n) {
            int64_t q = (int64_t)llround(scale * (S - sm_x[u]) * kDiffQ);
            atomicAdd(&sm_num[u], static_cast<unsigned long long>(q));
          }
        }
      }
    } else if (hi_hi - hi_lo < 8) {
      for (int hi = hi_lo; hi <= hi_hi; ++hi) {
        int sz = hub_size ? hub_size[hi] : 2;
        if (sz < 2) continue;
        int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
        if (eb < p_lo) eb = p_lo;
        if (ee > p_hi) ee = p_hi;
        if (eb >= ee) continue;
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        double w = (wi > 1) ? (double)wi : 1.0;
        double scale = w / (double)(sz - 1);
        double S = (double)hub_sum_q[hi] * kInvDiffQ;
        for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
          int u = hub_data[p];
          if (u >= 0 && u < n) {
            int64_t q = (int64_t)llround(scale * (S - sm_x[u]) * kDiffQ);
            atomicAdd(&sm_num[u], static_cast<unsigned long long>(q));
          }
        }
      }
    } else {
      for (int hi = hi_lo + wid; hi <= hi_hi; hi += nwarps) {
        int sz = hub_size ? hub_size[hi] : 2;
        if (sz < 2) continue;
        int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
        if (eb < p_lo) eb = p_lo;
        if (ee > p_hi) ee = p_hi;
        if (eb >= ee) continue;
        int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
        double w = (wi > 1) ? (double)wi : 1.0;
        double scale = w / (double)(sz - 1);
        double S = (double)hub_sum_q[hi] * kInvDiffQ;
        for (int64_t p = eb + lane; p < ee; p += 32) {
          int u = hub_data[p];
          if (u >= 0 && u < n) {
            int64_t q = (int64_t)llround(scale * (S - sm_x[u]) * kDiffQ);
            atomicAdd(&sm_num[u], static_cast<unsigned long long>(q));
          }
        }
      }
    }
    __syncthreads();
  }
  for (int v = tid; v < n; v += blockDim.x) {
    unsigned long long s = sm_num[v];
    if (s != 0ULL) atomicAdd(reinterpret_cast<unsigned long long*>(&num[v]), s);
  }
}

__global__ void k_diff_init_x_random(int n, uint64_t seed, double* __restrict__ x) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  uint64_t r = dev_mix64(v, seed) >> 11;
  x[v] = ((double)r * (1.0 / (double)(1ULL << 53))) * 2.0 - 1.0;
}

__global__ void k_diff_init_x_dipole(int n, int s0, int s1, double* __restrict__ x) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n) x[v] = (v == s0) ? -1.0 : ((v == s1) ? 1.0 : 0.0);
}

__global__ void k_diff_jacobi_update(int n, bool dipole, int s0, int s1,
                                     const int64_t* __restrict__ den,
                                     const int64_t* __restrict__ num_q, double* __restrict__ x) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  if (dipole && v == s0) {
    x[v] = -1.0;
    return;
  }
  if (dipole && v == s1) {
    x[v] = 1.0;
    return;
  }
  double d = (double)den[v];
  if (d > 0.0) x[v] = 0.5 * x[v] + 0.5 * (((double)num_q[v] * kInvDiffQ) / d);
}

__global__ void k_diff_orth_norm_block(int n, const int* __restrict__ vw, double* __restrict__ x) {
  __shared__ double sm_a[kBlockSize];
  __shared__ double sm_b[kBlockSize];
  int tid = threadIdx.x;
  double sw = 0.0, swx = 0.0;
  for (int v = tid; v < n; v += blockDim.x) {
    int wi = vw[v];
    double w = (wi > 1) ? (double)wi : 1.0;
    sw += w;
    swx += w * x[v];
  }
  sm_a[tid] = sw;
  sm_b[tid] = swx;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sm_a[tid] += sm_a[tid + stride];
      sm_b[tid] += sm_b[tid + stride];
    }
    __syncthreads();
  }
  double mean = (sm_a[0] > 0.0) ? (sm_b[0] / sm_a[0]) : 0.0;
  __syncthreads();
  double ssq = 0.0;
  for (int v = tid; v < n; v += blockDim.x) {
    double d = x[v] - mean;
    x[v] = d;
    ssq += d * d;
  }
  sm_a[tid] = ssq;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) sm_a[tid] += sm_a[tid + stride];
    __syncthreads();
  }
  double inv_n = (sm_a[0] > 1e-24) ? (1.0 / sqrt(sm_a[0])) : 1.0;
  for (int v = tid; v < n; v += blockDim.x) x[v] *= inv_n;
}

__global__ void k_double_to_sort_keys(int n, const double* __restrict__ x,
                                      uint64_t* __restrict__ keys, int* __restrict__ vals) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  uint64_t b = (uint64_t)__double_as_longlong(x[v]);
  uint64_t mask = (b & 0x8000000000000000ULL) ? 0xffffffffffffffffULL : 0x8000000000000000ULL;
  keys[v] = b ^ mask;
  vals[v] = v;
}

__global__ void k_gather_sorted_vw(int n, const int* __restrict__ svals, const int* __restrict__ vw,
                                   int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int w = vw[svals[i]];
  out_w[i] = (w > 1) ? w : 1;
}

__global__ void k_assign_prefix_part(int n, int v_lo, int v_hi, int64_t thresh,
                                     const int* __restrict__ svals,
                                     const int64_t* __restrict__ w_pref,
                                     int* __restrict__ part_loc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int v = svals[i];
    if (v >= v_lo && v < v_hi) part_loc[v - v_lo] = (w_pref[i] < thresh) ? 0 : 1;
  }
}

// Run parallel multi-hop BFS from r0 via ghost net signatures and sample a farthest-frontier vertex.
bool find_peripheral_seed_gpu(const DeviceComm& dc, DeviceDistGraph* g, int r0, uint64_t bfs_seed,
                              int* seed_out) {
  cudaStream_t st = dc.stream;
  *seed_out = r0;
  if (g->n <= 2 || g->nnets <= 0) return true;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  if (!g->part.ensure((size_t)loc)) return false;

  if (loc > 0) {
    k_fill_part_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 1, g->part.ptr);
    if (r0 >= v_lo && r0 < v_hi) {
      k_set_single_vertex<<<1, 1, 0, st>>>(r0 - v_lo, 0, g->part.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;

  ScratchBuf<int> d_cnt;
  ScratchBuf<unsigned long long> d_best_kv;
  if (!d_cnt.ensure(1, st) || !d_best_kv.ensure(1, st)) return false;

  int max_hops = (g->nnets > 100000) ? 4 : 32;
  int farthest = r0;
  for (int hop = 0; hop < max_hops; ++hop) {
    if (!device_refresh_ghosts(dc, g, 2)) return false;
    if (cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_best_kv.ptr, 0, sizeof(unsigned long long), st) != cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      int wblocks = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
      k_bfs_expand_warp<<<wblocks, kEvalWarpThreads, 0, st>>>(
          loc, v_lo, bfs_seed ^ (uint64_t)hop, g->inc_ptr.ptr, g->g0_flat.ptr, g->part.ptr,
          d_cnt.ptr, d_best_kv.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    int loc_added = 0;
    unsigned long long loc_kv = 0ULL;
    if (cudaMemcpyAsync(&loc_added, d_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaMemcpyAsync(&loc_kv, d_best_kv.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    int glob_added = loc_added;
    unsigned long long glob_kv = loc_kv;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&loc_added, &glob_added, 1, MPI_INT, MPI_SUM, dc.comm);
      MPI_Allreduce(&loc_kv, &glob_kv, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, dc.comm);
    }
    if (glob_added <= 0) break;
    if (glob_kv != 0ULL) farthest = (int)(uint32_t)(glob_kv & 0xffffffffULL);
    g->has_ghosts = false;
    g->ghost_bins = 0;
  }
  *seed_out = farthest;
  return true;
}

// GPU Hypergraph Normalized Laplacian Diffusion (Fiedler or Harmonic Dipole between (s0, s1)).
// Produces a smooth 1D spectral ordering on GPU and selects the lowest-cut balanced prefix split.
bool run_spectral_bisect_gpu(const DeviceComm& dc, DeviceDistGraph* g, bool dipole, int s0, int s1,
                             uint64_t seed, double eps, const DevBuf<int64_t>& d_den,
                             const DevBuf<int>& d_vw_glob) {
  cudaStream_t st = dc.stream;
  int n = g->n;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int n_owned = (int)g->owned_ids.len;
  int n_hubs = (int)g->hub_ids.len;
  int64_t tot_hp = (int64_t)g->hub_data.len;

  ScratchBuf<double> d_x;
  ScratchBuf<int64_t> d_loc_hsum, d_own_hsum;
  DevBuf<int64_t> d_num(dc), d_send_b(dc), d_recv_b(dc), d_reply_b(dc), d_back_b(dc);
  if (!d_x.ensure((size_t)n, st) || !d_num.ensure((size_t)n)) return false;
  if (g->any_sharded_hubs && n_hubs > 0 && !d_loc_hsum.ensure((size_t)n_hubs, st)) return false;
  if (g->any_sharded_hubs && g->n_owned_hubs > 0 && !d_own_hsum.ensure((size_t)g->n_owned_hubs, st)) {
    return false;
  }

  if (dipole) {
    k_diff_init_x_dipole<<<grid_for(n), kBlockSize, 0, st>>>(n, s0, s1, d_x.ptr);
  } else {
    k_diff_init_x_random<<<grid_for(n), kBlockSize, 0, st>>>(n, seed, d_x.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  int sweeps = (g->nnets > 1000000) ? 16 : ((g->nnets > 200000) ? 20 : (dipole ? 64 : 48));
  for (int it = 0; it < sweeps; ++it) {
    if (cudaMemsetAsync(d_num.ptr, 0, (size_t)n * sizeof(int64_t), st) != cudaSuccess) return false;
    if (n_owned > 0) {
      if (n <= kDiffSmemMaxN && n_owned >= 4096) {
        int nb = std::min<int>(grid_for(n_owned), 1056);
        size_t sm = (size_t)n * (sizeof(unsigned long long) + sizeof(double));
        k_diff_step_owned_smem<<<nb, kBlockSize, sm, st>>>(
            n_owned, n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr, d_x.ptr,
            d_num.ptr);
      } else {
        k_diff_step_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
            n_owned, n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr, d_x.ptr,
            d_num.ptr);
      }
    }
    if (g->any_sharded_hubs) {
      if (n_hubs > 0) {
        if (cudaMemsetAsync(d_loc_hsum.ptr, 0, (size_t)n_hubs * sizeof(int64_t), st) !=
            cudaSuccess) {
          return false;
        }
        if (tot_hp > 0) {
          int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
          int nb = (int)std::min<int64_t>(n_tiles, 2112);
          size_t sm = (n <= kDiffSmemMaxN) ? ((size_t)n * sizeof(double)) : 0;
          k_diff_hub_local_sums_tiled<<<nb, kBlockSize, sm, st>>>(
              tot_hp, n_hubs, n, g->hub_ptr.ptr, g->hub_data.ptr, d_x.ptr, d_loc_hsum.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
      if (dc.nranks > 1) {
        if (n_hubs > 0) {
          if (!d_send_b.ensure((size_t)n_hubs)) return false;
          k_pack_hub_i64_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
              n_hubs, g->hub_send_idx.ptr, d_loc_hsum.ptr, d_send_b.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!device_alltoallv_known(dc, d_send_b, g->hub_send_cnt, g->hub_recv_cnt, d_recv_b,
                                    &g->hub_fwd_2t_plan)) {
          return false;
        }
        int n_recv = (int)d_recv_b.len;
        if (g->n_owned_hubs > 0) {
          if (cudaMemsetAsync(d_own_hsum.ptr, 0, (size_t)g->n_owned_hubs * sizeof(int64_t), st) !=
              cudaSuccess) {
            return false;
          }
          if (n_recv > 0) {
            k_accum_own_hub_i64<<<grid_for(n_recv), kBlockSize, 0, st>>>(
                n_recv, g->hub_recv_slot.ptr, d_recv_b.ptr, d_own_hsum.ptr);
          }
        }
        if (n_recv > 0) {
          if (!d_reply_b.ensure((size_t)n_recv)) return false;
          k_gather_own_hub_i64<<<grid_for(n_recv), kBlockSize, 0, st>>>(
              n_recv, g->hub_recv_slot.ptr, d_own_hsum.ptr, d_reply_b.ptr);
        }
        if (cudaGetLastError() != cudaSuccess ||
            !device_alltoallv_known(dc, d_reply_b, g->hub_recv_cnt, g->hub_send_cnt, d_back_b,
                                    &g->hub_rev_2t_plan)) {
          return false;
        }
        if (n_hubs > 0 && d_back_b.len == (size_t)n_hubs) {
          k_unpack_hub_i64<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, g->hub_send_idx.ptr,
                                                                    d_back_b.ptr, d_loc_hsum.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
      }
      if (n_hubs > 0 && tot_hp > 0) {
        if (n <= kDiffSmemMaxN) {
          int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
          int nb = (int)std::min<int64_t>(n_tiles, 1056);
          size_t sm = (size_t)n * (sizeof(unsigned long long) + sizeof(double));
          k_diff_step_hubs_smem<<<nb, kBlockSize, sm, st>>>(
              tot_hp, n_hubs, n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
              g->hub_data.ptr, d_loc_hsum.ptr, d_x.ptr, d_num.ptr);
        } else {
          k_diff_step_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
              tot_hp, n_hubs, n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
              g->hub_data.ptr, d_loc_hsum.ptr, d_x.ptr, d_num.ptr);
        }
      }
    }
    if (cudaGetLastError() != cudaSuccess || !device_allreduce_sum(dc, d_num)) return false;

    k_diff_jacobi_update<<<grid_for(n), kBlockSize, 0, st>>>(n, dipole, s0, s1, d_den.ptr,
                                                             d_num.ptr, d_x.ptr);
    if (!dipole) {
      k_diff_orth_norm_block<<<1, kBlockSize, 0, st>>>(n, d_vw_glob.ptr, d_x.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  ScratchBuf<uint64_t> d_keys, d_skeys;
  ScratchBuf<int> d_vals, d_svals, d_sw;
  ScratchBuf<int64_t> d_w_pref;
  if (!d_keys.ensure((size_t)n, st) || !d_vals.ensure((size_t)n, st) ||
      !d_sw.ensure((size_t)n, st)) {
    return false;
  }
  k_double_to_sort_keys<<<grid_for(n), kBlockSize, 0, st>>>(n, d_x.ptr, d_keys.ptr, d_vals.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_pairs_u64_i32(st, n, d_keys.ptr, &d_skeys, d_vals.ptr, &d_svals)) {
    return false;
  }
  const int* svals_ptr = d_svals.ptr;
  DevBuf<int> d_svals_b(dc);
  if (dc.nranks > 1) {
    if (!d_svals_b.ensure((size_t)n) ||
        (n > 0 && cudaMemcpyAsync(d_svals_b.ptr, d_svals.ptr, (size_t)n * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess) ||
        !device_broadcast(dc, d_svals_b, 0)) {
      return false;
    }
    svals_ptr = d_svals_b.ptr;
  }
  k_gather_sorted_vw<<<grid_for(n), kBlockSize, 0, st>>>(n, svals_ptr, d_vw_glob.ptr, d_sw.ptr);
  int64_t tot_w = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_sw.ptr, n, &d_w_pref, &tot_w)) {
    return false;
  }

  constexpr int kMaxFracs = 17;
  double span = std::min(0.45, 0.5 * eps);
  int n_fracs = (span <= 1e-9) ? 1 : kMaxFracs;
  double fracs[kMaxFracs];
  if (n_fracs == 1) {
    fracs[0] = 0.5;
  } else {
    int half = n_fracs / 2;
    for (int i = 0; i < n_fracs; ++i) {
      int step = i - half;
      fracs[i] = 0.5 + ((double)step / (double)half) * span;
    }
  }
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  int64_t mid_w = tot_w / 2;
  int64_t best_thresh = std::max<int64_t>(1, mid_w);
  bool best_bal = false;
  int64_t best_cut = std::numeric_limits<int64_t>::max();
  int64_t best_imb = std::numeric_limits<int64_t>::max();
  for (int ti = 0; ti < n_fracs; ++ti) {
    int64_t th = std::max<int64_t>(1, (int64_t)std::llround(fracs[ti] * (double)tot_w));
    k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, v_lo, v_hi, th, svals_ptr,
                                                             d_w_pref.ptr, g->part.ptr);
    int64_t cut = 0, w0 = 0, w1 = 0;
    if (cudaGetLastError() != cudaSuccess || !device_cut_connectivity(dc, *g, &cut) ||
        !device_part_weights(dc, *g, &w0, &w1)) {
      return false;
    }
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    int64_t imb = std::abs(w0 - w1);
    if ((bal && !best_bal) ||
        (bal == best_bal && (cut < best_cut || (cut == best_cut && imb < best_imb)))) {
      best_bal = bal;
      best_cut = cut;
      best_imb = imb;
      best_thresh = th;
    }
  }
  k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, v_lo, v_hi, best_thresh, svals_ptr,
                                                           d_w_pref.ptr, g->part.ptr);
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return cudaGetLastError() == cudaSuccess;
}

bool device_init_bisect_impl(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                             int nseeds, int64_t* opt_w0 = nullptr, int64_t* opt_w1 = nullptr,
                             int64_t* opt_cut = nullptr) {
  if (!g) return false;
  if (g->n <= 0) return true;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  if (!g->part.ensure((size_t)loc)) return false;
  if (g->n == 1) {
    if (loc > 0 && cudaMemsetAsync(g->part.ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (opt_w0 && opt_w1 && opt_cut) {
      return device_part_weights(dc, *g, opt_w0, opt_w1) &&
             device_cut_connectivity(dc, *g, opt_cut);
    }
    return true;
  }

  // Batched coarsest solver. One CTA per seed. The graph stays on the GPU.
  if (dc.nranks == 1 && g->hub_ids.len == 0 && g->n >= 2 && g->n <= 2048 &&
      g->owned_ids.len <= 2000000) {
    int64_t w0 = 0, w1 = 0, cut = 0;
    if (!solve_coarsest_batched_gpu(dc, g, params.eps, params.seed, /*locked_part=*/false, &w0, &w1,
                                    &cut)) {
      return false;
    }
    if (opt_w0) *opt_w0 = w0;
    if (opt_w1) *opt_w1 = w1;
    if (opt_cut) *opt_cut = cut;
    return (opt_cut != nullptr) ? true : device_refresh_ghosts(dc, g, kDefaultGhostBins);
  }

  DevBuf<int> d_best_part(dc);
  if (!d_best_part.ensure((size_t)loc)) return false;
  bool have_best = false, best_bal = false;
  int64_t best_cut = std::numeric_limits<int64_t>::max();
  int64_t best_imb = std::numeric_limits<int64_t>::max();
  int64_t best_w0 = 0, best_w1 = 0;

  int starts = std::max(1, nseeds);
  bool fine_waves = (g->nnets <= 50000);
  int max_steps = fine_waves ? 48 : 32;
  bool can_spectral = (g->n <= 8192 && g->nnets > 0);

  if (!device_ensure_net_plans(dc, g)) return false;
  DevBuf<int64_t> d_spec_den(dc);
  DevBuf<int> d_vw_glob(dc);
  if (can_spectral) {
    if (dc.nranks <= 1) {
      if (!d_vw_glob.ensure((size_t)g->n) ||
          cudaMemcpyAsync(d_vw_glob.ptr, g->vw.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    } else {
      if (!device_allgatherv(dc, g->vw, d_vw_glob)) return false;
    }
    if (!d_spec_den.ensure((size_t)g->n) ||
        cudaMemsetAsync(d_spec_den.ptr, 0, (size_t)g->n * sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    int n_owned = (int)g->owned_ids.len;
    int n_hubs = (int)g->hub_ids.len;
    int64_t tot_hp = (int64_t)g->hub_data.len;
    if (n_owned > 0) {
      if (g->n <= kDiffSmemMaxN && n_owned >= 4096) {
        int nb = std::min<int>(grid_for(n_owned), 1056);
        size_t sm = (size_t)g->n * sizeof(unsigned long long);
        k_diff_init_deg_owned_smem<<<nb, kBlockSize, sm, st>>>(
            n_owned, g->n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr,
            d_spec_den.ptr);
      } else {
        k_diff_init_deg_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
            n_owned, g->n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr,
            d_spec_den.ptr);
      }
    }
    if (n_hubs > 0 && tot_hp > 0) {
      if (g->n <= kDiffSmemMaxN) {
        int64_t n_tiles = (tot_hp + kDiffTilePins - 1) / kDiffTilePins;
        int nb = (int)std::min<int64_t>(n_tiles, 1056);
        size_t sm = (size_t)g->n * sizeof(unsigned long long);
        k_diff_init_deg_hubs_smem<<<nb, kBlockSize, sm, st>>>(
            tot_hp, n_hubs, g->n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
            g->hub_data.ptr, d_spec_den.ptr);
      } else {
        k_diff_init_deg_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, g->n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
            g->hub_data.ptr, d_spec_den.ptr);
      }
    }
    if (cudaGetLastError() != cudaSuccess || !device_allreduce_sum(dc, d_spec_den)) return false;
  }

  for (int s = 0; s < starts; ++s) {
    uint64_t h = (uint64_t)s * 0x9e3779b97f4a7c15ull ^ params.seed;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    int r0 = (int)(h % (uint64_t)g->n);

    bool use_dipole = can_spectral && (s == 0 || (starts > 4 && s == 2));
    bool use_fiedler = can_spectral && (s == 1 || (starts > 4 && s == 3));

    if (use_dipole) {
      int s0 = r0, s1 = r0;
      if (!find_peripheral_seed_gpu(dc, g, r0, h, &s0) ||
          !find_peripheral_seed_gpu(dc, g, s0, h ^ 0x55aa55aa55aa55aaULL, &s1)) {
        return false;
      }
      if (s1 == s0) s1 = (s0 + std::max(1, g->n / 2)) % g->n;
      if (!run_spectral_bisect_gpu(dc, g, /*dipole=*/true, s0, s1, h, params.eps, d_spec_den,
                                   d_vw_glob)) {
        return false;
      }
    } else if (use_fiedler) {
      if (!run_spectral_bisect_gpu(dc, g, /*dipole=*/false, 0, 0, h, params.eps, d_spec_den,
                                   d_vw_glob)) {
        return false;
      }
    } else {
      int seed_v = r0;
      if (s % 2 == 0) {
        if (!find_peripheral_seed_gpu(dc, g, r0, h, &seed_v)) return false;
      }

      if (loc > 0) {
        k_fill_part_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 1, g->part.ptr);
        if (seed_v >= v_lo && seed_v < v_hi) {
          k_set_single_vertex<<<1, 1, 0, st>>>(seed_v - v_lo, 0, g->part.ptr);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      g->has_ghosts = false;
      g->ghost_bins = 0;

      int64_t w0 = 0, w1 = 0;
      if (!device_part_weights(dc, *g, &w0, &w1)) return false;
      int64_t target0 = (w0 + w1) / 2;

      for (int step = 0; step < max_steps && w0 < target0; ++step) {
        if (!device_refresh_ghosts(dc, g, 2)) return false;
        int64_t rem = std::max<int64_t>(1, target0 - w0);
        int64_t chunk =
            fine_waves ? std::min(rem, std::max<int64_t>(1, target0 / 16))
                       : std::min(rem, std::max<int64_t>(1, std::max(target0 / 8, rem / 2 + 1)));
        int mv = 0;
        if (!select_bucket_prefix_step(dc, g, 1, chunk, /*gggp_mode=*/true,
                                       /*fallback_all=*/false, nullptr, &mv)) {
          return false;
        }
        if (mv == 0) {
          if (!select_bucket_prefix_step(dc, g, 1, rem, /*gggp_mode=*/true,
                                         /*fallback_all=*/true, nullptr, &mv)) {
            return false;
          }
          if (mv == 0) break;
        }
        if (!device_part_weights(dc, *g, &w0, &w1)) return false;
      }
    }

    RefineParams sp = params;
    sp.rounds = std::min(params.rounds, 6);
    sp.patience = std::min(params.patience, 2);
    sp.seed = params.seed + (uint64_t)s * 1009ull;
    if (!device_rebalance(dc, g, sp) || !device_jet_refine(dc, g, sp)) return false;

    int64_t cw0 = 0, cw1 = 0, cut = 0;
    if (!device_part_weights(dc, *g, &cw0, &cw1) || !device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    double cap = (1.0 + params.eps) * (double)(cw0 + cw1) / 2.0;
    bool bal = ((double)cw0 <= cap + 1e-6 && (double)cw1 <= cap + 1e-6);
    int64_t imb = std::abs(cw0 - cw1);
    if (!have_best || (bal && !best_bal) ||
        (bal == best_bal && (cut < best_cut || (cut == best_cut && imb < best_imb)))) {
      have_best = true;
      best_bal = bal;
      best_cut = cut;
      best_imb = imb;
      best_w0 = cw0;
      best_w1 = cw1;
      if (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
  }

  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g->has_ghosts = false;
  g->ghost_bins = 0;
  if (opt_w0) *opt_w0 = best_w0;
  if (opt_w1) *opt_w1 = best_w1;
  if (opt_cut) *opt_cut = best_cut;
  return (opt_cut != nullptr) ? true : device_refresh_ghosts(dc, g, kDefaultGhostBins);
}

}  // namespace

bool device_init_bisect(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                        int nseeds) {
  return device_init_bisect_impl(dc, g, params, nseeds);
}

bool device_init_bisect_replicated(const DeviceComm& dc, DeviceDistGraph* g,
                                   const RefineParams& params, int nseeds, bool locked_part,
                                   const DeviceComm* self_dc_opt) {
  if (!g) return false;
  if (g->n <= 0) return true;

  bool can_rep = locked_part ? device_can_replicate_coarsest(dc, *g, 4096, 16000000LL)
                             : device_can_replicate_coarsest(dc, *g, 8192, 16000000LL);
  if (!can_rep) {
    if (locked_part) {
      RefineParams crp = params;
      if (g->nnets > 1000000) crp.rounds = std::min(crp.rounds, 4);
      return device_jet_refine(dc, g, crp);
    }
    return device_init_bisect(dc, g, params, nseeds);
  }

  // On np == 1 with no sharded hubs, `g` is already a unified single-rank graph
  const DeviceComm* sdc = &dc;
  DeviceComm local_self_dc;
  DeviceDistGraph rep_storage;
  DeviceDistGraph* target_g = g;
  const bool node0_only =
      (dc.nranks > 1 && dc.num_nodes > 1 && dc.homogeneous_nodes &&
       dc.node_comm != MPI_COMM_NULL && std::getenv("DIST_PATOH_NODE_COARSEST") != nullptr &&
       std::atoi(std::getenv("DIST_PATOH_NODE_COARSEST")) != 0);
  const bool active_solve = (!node0_only || dc.node_id == 0);

  bool replicated_copy = (dc.nranks > 1 || g->hub_ids.len > 0);
  if (replicated_copy) {
    sdc = self_dc_opt;
    if (!sdc && active_solve) {
      if (!init_device_comm(MPI_COMM_SELF, &local_self_dc)) return false;
      sdc = &local_self_dc;
    }
    DeviceComm dummy_self;
    if (!active_solve && !sdc) sdc = &dummy_self;
    if (!device_replicate_graph(dc, *g, *sdc, &rep_storage, node0_only)) return false;
    target_g = &rep_storage;
  }

  int64_t w0 = 0, w1 = 0, cut = std::numeric_limits<int64_t>::max();
  bool have_metrics = false;
  bool solve_ok = true;
  bool best_bal = false;
  int64_t best_imb = std::numeric_limits<int64_t>::max();

  if (!active_solve) {
    have_metrics = true;
  } else {
    const int target_streams = node0_only ? std::min(dc.nranks, 16) : (dc.rank + 1);
    const int step = node0_only ? dc.node_size : 1;
    const int vr_start = dc.rank;
    const int n_starts =
        node0_only ? ((target_streams - 1 - vr_start) / step + 1) : 1;

    DevBuf<int> d_init_part(*sdc), d_best_part(*sdc);
    if (n_starts > 1 && target_g->part.len > 0) {
      if (!d_init_part.ensure(target_g->part.len) ||
          cudaMemcpyAsync(d_init_part.ptr, target_g->part.ptr,
                          target_g->part.len * sizeof(int), cudaMemcpyDeviceToDevice,
                          sdc->stream) != cudaSuccess) {
        solve_ok = false;
      }
    }
    bool first = true;
    for (int si = 0; si < n_starts && solve_ok; ++si) {
      const int vr = vr_start + si * step;
      if (si > 0 && target_g->part.len > 0 && d_init_part.len == target_g->part.len) {
        if (cudaMemcpyAsync(target_g->part.ptr, d_init_part.ptr,
                            target_g->part.len * sizeof(int), cudaMemcpyDeviceToDevice,
                            sdc->stream) != cudaSuccess) {
          solve_ok = false;
          break;
        }
        target_g->has_ghosts = false;
        target_g->ghost_bins = 0;
      }
      RefineParams rp_r = params;
      rp_r.seed = params.seed ^ ((uint64_t)vr * 0x9e3779b97f4a7c15ULL);
      int64_t cw0 = 0, cw1 = 0, ccut = 0;
      bool c_have = false;
      if (locked_part) {
        RefineParams crp = rp_r;
        if (target_g->n >= 2 && target_g->n <= 2048 && target_g->owned_ids.len <= 2000000) {
          if (!solve_coarsest_batched_gpu(*sdc, target_g, params.eps, crp.seed,
                                          /*locked_part=*/true, &cw0, &cw1, &ccut)) {
            solve_ok = false;
            break;
          }
          c_have = true;
        } else {
          if (target_g->nnets > 1000000) crp.rounds = std::min(crp.rounds, 4);
          if (!device_jet_refine(*sdc, target_g, crp)) {
            solve_ok = false;
            break;
          }
        }
      } else {
        int rank_seeds = std::max(1, nseeds);
        if (!device_init_bisect_impl(*sdc, target_g, rp_r, rank_seeds, &cw0, &cw1, &ccut)) {
          solve_ok = false;
          break;
        }
        c_have = true;
      }
      if (!c_have && n_starts > 1) {
        if (!device_part_weights(*sdc, *target_g, &cw0, &cw1) ||
            !device_cut_connectivity(*sdc, *target_g, &ccut)) {
          solve_ok = false;
          break;
        }
        c_have = true;
      }
      if (n_starts == 1) {
        w0 = cw0;
        w1 = cw1;
        cut = ccut;
        have_metrics = c_have;
      } else {
        double ccap = (1.0 + params.eps) * (double)(cw0 + cw1) / 2.0;
        bool cbal = ((double)cw0 <= ccap + 1e-6 && (double)cw1 <= ccap + 1e-6);
        int64_t cimb = std::abs(cw0 - cw1);
        bool better = first || (cbal && !best_bal) ||
                      (cbal == best_bal &&
                       (ccut < cut || (ccut == cut && cimb < best_imb)));
        if (better) {
          first = false;
          best_bal = cbal;
          best_imb = cimb;
          w0 = cw0;
          w1 = cw1;
          cut = ccut;
          have_metrics = true;
          if (!d_best_part.ensure(target_g->part.len) ||
              cudaMemcpyAsync(d_best_part.ptr, target_g->part.ptr,
                              target_g->part.len * sizeof(int), cudaMemcpyDeviceToDevice,
                              sdc->stream) != cudaSuccess) {
            solve_ok = false;
            break;
          }
        }
      }
    }
    if (solve_ok && n_starts > 1 && d_best_part.len == target_g->part.len) {
      if (cudaMemcpyAsync(target_g->part.ptr, d_best_part.ptr,
                          target_g->part.len * sizeof(int), cudaMemcpyDeviceToDevice,
                          sdc->stream) != cudaSuccess) {
        solve_ok = false;
      }
    }
  }

  if (dc.nranks <= 1) {
    if (!solve_ok) return false;
    if (replicated_copy) {
      if (cudaStreamSynchronize(sdc->stream) != cudaSuccess || !g->part.ensure((size_t)g->n) ||
          cudaMemcpyAsync(g->part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
        return false;
      }
    }
    g->has_ghosts = false;
    g->ghost_bins = 0;
    return device_refresh_ghosts(dc, g, kDefaultGhostBins);
  }

  if (solve_ok && !have_metrics) {
    if (!device_part_weights(*sdc, *target_g, &w0, &w1) ||
        !device_cut_connectivity(*sdc, *target_g, &cut)) {
      solve_ok = false;
    }
  }
  if (!all_ranks_ok(dc, solve_ok)) return false;
  double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
  bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

  int64_t loc_key[3] = {(!active_solve) ? 2LL : (bal ? 0LL : 1LL), cut,
                        active_solve ? std::abs(w0 - w1) : std::numeric_limits<int64_t>::max()};
  std::vector<int64_t> all_keys((size_t)dc.nranks * 3, 0);
  {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(loc_key, 3, MPI_LONG_LONG, all_keys.data(), 3, MPI_LONG_LONG, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }

  int best_rank = 0;
  for (int r = 1; r < dc.nranks; ++r) {
    const int64_t* a = &all_keys[(size_t)r * 3];
    const int64_t* b = &all_keys[(size_t)best_rank * 3];
    if (a[0] < b[0] || (a[0] == b[0] && (a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])))) {
      best_rank = r;
    }
  }

  int v_lo = 0, loc = 0;
  bool prep_ok = graph_v_range(dc.stream, *g, dc.rank, &v_lo, nullptr, &loc);
  DevBuf<int> d_bcast_part(dc);
  if (prep_ok && !d_bcast_part.ensure((size_t)g->n)) prep_ok = false;
  if (prep_ok && dc.rank == best_rank && replicated_copy) {
    if (cudaStreamSynchronize(sdc->stream) != cudaSuccess ||
        cudaMemcpyAsync(d_bcast_part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      prep_ok = false;
    }
  }
  if (!all_ranks_ok(dc, prep_ok)) return false;
  if (!device_broadcast(dc, d_bcast_part, best_rank)) return false;
  if (!g->part.ensure((size_t)loc)) return false;
  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bcast_part.ptr + v_lo, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return device_refresh_ghosts(dc, g, kDefaultGhostBins);
}

}  // namespace gpu

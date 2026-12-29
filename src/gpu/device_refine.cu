#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_refine_internal.cuh"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using namespace detail;

struct PfLut9 {
  int v[9];
};

PfLut9 make_pf_lut(int p_q10) {
  PfLut9 out{};
  double p = std::max(0.0, std::min(1.0, (double)p_q10 / 1024.0));
  double q = 1.0 - p;
  double cur = 1.0;
  for (int c = 0; c < 9; ++c) {
    out.v[c] = (int)std::llround(1024.0 * cur);
    cur *= q;
  }
  return out;
}

// ---------- Weights, Cut & Ghost Kernels ----------

// Reduce local binary partition weights across each block before updating global counters
__global__ void k_sum_part_weights(int loc, const int* __restrict__ vw,
                                   const int* __restrict__ part,
                                   unsigned long long* __restrict__ out2) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int tid = threadIdx.x;
  unsigned long long w0 = 0ULL, w1 = 0ULL;
  if (li < loc) {
    int w = vw[li];
    unsigned long long uw = (unsigned long long)(uint32_t)(w > 1 ? w : 1);
    if (part[li] == 0)
      w0 = uw;
    else
      w1 = uw;
  }
  for (int off = 16; off > 0; off >>= 1) {
    w0 += __shfl_down_sync(0xffffffffu, w0, off);
    w1 += __shfl_down_sync(0xffffffffu, w1, off);
  }
  __shared__ unsigned long long sm0[kBlockSize / 32];
  __shared__ unsigned long long sm1[kBlockSize / 32];
  if ((tid & 31) == 0) {
    sm0[tid >> 5] = w0;
    sm1[tid >> 5] = w1;
  }
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    unsigned long long s0 = (tid < nw) ? sm0[tid] : 0ULL;
    unsigned long long s1 = (tid < nw) ? sm1[tid] : 0ULL;
    for (int off = 16; off > 0; off >>= 1) {
      s0 += __shfl_down_sync(0xffffffffu, s0, off);
      s1 += __shfl_down_sync(0xffffffffu, s1, off);
    }
    if (tid == 0) {
      if (s0 > 0ULL) atomicAdd(&out2[0], s0);
      if (s1 > 0ULL) atomicAdd(&out2[1], s1);
    }
  }
}

__global__ void k_build_owned_ext(int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                                  const int* __restrict__ ghost_gid, int n_ghost,
                                  const int* __restrict__ ghost_bkt, int ghost_bkt_num,
                                  int ghost_shift, const int* __restrict__ owned_data,
                                  int* __restrict__ owned_ext) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int v = owned_data[p];
  owned_ext[p] = (v >= 0 && v < n)
                     ? dev_vtx_to_ext_bkt(v, v_lo, v_hi, loc, ghost_gid, n_ghost, ghost_bkt,
                                          ghost_bkt_num, ghost_shift)
                     : -1;
}

constexpr int64_t kSigTilePins = 4096;

template <bool kUseBits>
__global__ void k_count_owned_sig_pins(int64_t tot_pins, int n_owned, int n, int v_lo, int v_hi,
                                       int loc, const int* __restrict__ ghost_gid, int n_ghost,
                                       const int* __restrict__ ghost_bkt, int ghost_bkt_num,
                                       int ghost_shift, const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       const int* __restrict__ owned_ext,
                                       const int* __restrict__ part_ext,
                                       const uint32_t* __restrict__ part_ext_bits,
                                       int* __restrict__ sig0, int* __restrict__ sig1) {
  __shared__ int sm_lo, sm_hi;
  __shared__ int sm_c0[kBlockSize / 32];
  __shared__ int sm_c1[kBlockSize / 32];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kSigTilePins;
  if (p_lo >= tot_pins || n_owned <= 0) return;
  int64_t p_hi = p_lo + kSigTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(owned_ptr, n_owned, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(owned_ptr, n_owned, p_hi - 1);
  __syncthreads();
  int i_lo = sm_lo, i_hi = sm_hi;
  if (i_hi - i_lo < 8) {
    for (int i = i_lo; i <= i_hi; ++i) {
      int64_t hb = owned_ptr[i], he = owned_ptr[i + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      int c0 = 0, c1 = 0;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int ev = owned_ext
                     ? owned_ext[p]
                     : ((owned_data[p] >= 0 && owned_data[p] < n)
                            ? dev_vtx_to_ext_bkt(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost,
                                                 ghost_bkt, ghost_bkt_num, ghost_shift)
                            : -1);
        if (ev >= 0) {
          bool is0 = kUseBits ? (((part_ext_bits[ev >> 5] >> (ev & 31)) & 1u) == 0u)
                              : (part_ext[ev] == 0);
          if (is0) ++c0;
          else ++c1;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) { sm_c0[wid] = c0; sm_c1[wid] = c1; }
      __syncthreads();
      if (wid == 0) {
        int s0 = (lane < nwarps) ? sm_c0[lane] : 0;
        int s1 = (lane < nwarps) ? sm_c1[lane] : 0;
        for (int off = nwarps >> 1; off > 0; off >>= 1) {
          s0 += __shfl_down_sync(0xffffffffu, s0, off);
          s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
          if (eb == hb && ee == he) {
            if (s0) sig0[i] = s0;
            if (s1) sig1[i] = s1;
          } else {
            if (s0) atomicAdd(&sig0[i], s0);
            if (s1) atomicAdd(&sig1[i], s1);
          }
        }
      }
      __syncthreads();
    }
  } else if (i_hi - i_lo < 256) {
    for (int i = i_lo + wid; i <= i_hi; i += nwarps) {
      int64_t hb = owned_ptr[i], he = owned_ptr[i + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      if (eb >= ee) continue;
      int c0 = 0, c1 = 0;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int ev = owned_ext
                     ? owned_ext[p]
                     : ((owned_data[p] >= 0 && owned_data[p] < n)
                            ? dev_vtx_to_ext_bkt(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost,
                                                 ghost_bkt, ghost_bkt_num, ghost_shift)
                            : -1);
        if (ev >= 0) {
          bool is0 = kUseBits ? (((part_ext_bits[ev >> 5] >> (ev & 31)) & 1u) == 0u)
                              : (part_ext[ev] == 0);
          if (is0) ++c0;
          else ++c1;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) {
        if (eb == hb && ee == he) {
          if (c0) sig0[i] = c0;
          if (c1) sig1[i] = c1;
        } else {
          if (c0) atomicAdd(&sig0[i], c0);
          if (c1) atomicAdd(&sig1[i], c1);
        }
      }
    }
  } else {
    for (int i = i_lo + tid; i <= i_hi; i += blockDim.x) {
      int64_t hb = owned_ptr[i], he = owned_ptr[i + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      if (eb >= ee) continue;
      int c0 = 0, c1 = 0;
      for (int64_t p = eb; p < ee; ++p) {
        int ev = owned_ext
                     ? owned_ext[p]
                     : ((owned_data[p] >= 0 && owned_data[p] < n)
                            ? dev_vtx_to_ext_bkt(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost,
                                                 ghost_bkt, ghost_bkt_num, ghost_shift)
                            : -1);
        if (ev >= 0) {
          bool is0 = kUseBits ? (((part_ext_bits[ev >> 5] >> (ev & 31)) & 1u) == 0u)
                              : (part_ext[ev] == 0);
          if (is0) ++c0;
          else ++c1;
        }
      }
      if (eb == hb && ee == he) {
        if (c0) sig0[i] = c0;
        if (c1) sig1[i] = c1;
      } else {
        if (c0) atomicAdd(&sig0[i], c0);
        if (c1) atomicAdd(&sig1[i], c1);
      }
    }
  }
}

__global__ void k_sum_cut_owned(int n_owned, bool unit_net_w, const int* __restrict__ owned_w,
                                const int* __restrict__ sig0, const int* __restrict__ sig1,
                                unsigned long long* __restrict__ cut_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long v = 0ULL;
  if (i < n_owned && sig0[i] > 0 && sig1[i] > 0) {
    int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
    if (w < 1) w = 1;
    v = (unsigned long long)(uint32_t)w;
  }
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  __shared__ unsigned long long sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    unsigned long long s = (tid < nw) ? sm[tid] : 0ULL;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (tid == 0 && s > 0ULL) atomicAdd(cut_out, s);
  }
}

__global__ void k_pack_part_bits(int loc, const int* __restrict__ part_loc,
                                 uint32_t* __restrict__ part_bits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  bool p1 = (i < loc) && (part_loc[i] != 0);
  unsigned int mask = __ballot_sync(0xffffffffu, p1);
  if (lane == 0 && (i - lane) < loc) {
    part_bits[i >> 5] = mask;
  }
}

__global__ void k_accum_hub_sig_local_bits(int64_t tot_pins, int n_hubs, int v_lo, int v_hi,
                                           const int64_t* __restrict__ hub_ptr,
                                           const int* __restrict__ hub_data,
                                           const uint32_t* __restrict__ part_bits,
                                           int* __restrict__ loc_s0, int* __restrict__ loc_s1) {
  __shared__ int sm_lo, sm_hi;
  __shared__ int sm_c0[kBlockSize / 32];
  __shared__ int sm_c1[kBlockSize / 32];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kSigTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kSigTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int hi_lo = sm_lo, hi_hi = sm_hi;
  if (hi_hi - hi_lo < 8) {
    for (int hi = hi_lo; hi <= hi_hi; ++hi) {
      int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      int c0 = 0, c1 = 0;
#pragma unroll 4
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int v = hub_data[p];
        if (v >= v_lo && v < v_hi) {
          int li = v - v_lo;
          if ((__ldg(&part_bits[li >> 5]) >> (li & 31)) & 1u) ++c1;
          else ++c0;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) { sm_c0[wid] = c0; sm_c1[wid] = c1; }
      __syncthreads();
      if (wid == 0) {
        int s0 = (lane < nwarps) ? sm_c0[lane] : 0;
        int s1 = (lane < nwarps) ? sm_c1[lane] : 0;
        for (int off = nwarps >> 1; off > 0; off >>= 1) {
          s0 += __shfl_down_sync(0xffffffffu, s0, off);
          s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
          if (eb == hb && ee == he) {
            if (s0) loc_s0[hi] = s0;
            if (s1) loc_s1[hi] = s1;
          } else {
            if (s0) atomicAdd(&loc_s0[hi], s0);
            if (s1) atomicAdd(&loc_s1[hi], s1);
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
      int c0 = 0, c1 = 0;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int v = hub_data[p];
        if (v >= v_lo && v < v_hi) {
          int li = v - v_lo;
          if ((__ldg(&part_bits[li >> 5]) >> (li & 31)) & 1u) ++c1;
          else ++c0;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) {
        if (eb == hb && ee == he) {
          if (c0) loc_s0[hi] = c0;
          if (c1) loc_s1[hi] = c1;
        } else {
          if (c0) atomicAdd(&loc_s0[hi], c0);
          if (c1) atomicAdd(&loc_s1[hi], c1);
        }
      }
    }
  }
}

__global__ void k_accum_hub_sig_local(int64_t tot_pins, int n_hubs, int v_lo, int v_hi,
                                      const int64_t* __restrict__ hub_ptr,
                                      const int* __restrict__ hub_data,
                                      const int* __restrict__ part_loc, int* __restrict__ loc_s0,
                                      int* __restrict__ loc_s1) {
  __shared__ int sm_lo, sm_hi;
  __shared__ int sm_c0[kBlockSize / 32];
  __shared__ int sm_c1[kBlockSize / 32];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kSigTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kSigTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int hi_lo = sm_lo, hi_hi = sm_hi;
  if (hi_hi - hi_lo < 8) {
    for (int hi = hi_lo; hi <= hi_hi; ++hi) {
      int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      int c0 = 0, c1 = 0;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int v = hub_data[p];
        if (v >= v_lo && v < v_hi) {
          if (part_loc[v - v_lo] == 0) ++c0;
          else ++c1;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) { sm_c0[wid] = c0; sm_c1[wid] = c1; }
      __syncthreads();
      if (wid == 0) {
        int s0 = (lane < nwarps) ? sm_c0[lane] : 0;
        int s1 = (lane < nwarps) ? sm_c1[lane] : 0;
        for (int off = nwarps >> 1; off > 0; off >>= 1) {
          s0 += __shfl_down_sync(0xffffffffu, s0, off);
          s1 += __shfl_down_sync(0xffffffffu, s1, off);
        }
        if (lane == 0) {
          if (eb == hb && ee == he) {
            if (s0) loc_s0[hi] = s0;
            if (s1) loc_s1[hi] = s1;
          } else {
            if (s0) atomicAdd(&loc_s0[hi], s0);
            if (s1) atomicAdd(&loc_s1[hi], s1);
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
      int c0 = 0, c1 = 0;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int v = hub_data[p];
        if (v >= v_lo && v < v_hi) {
          if (part_loc[v - v_lo] == 0) ++c0;
          else ++c1;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, off);
        c1 += __shfl_down_sync(0xffffffffu, c1, off);
      }
      if (lane == 0) {
        if (eb == hb && ee == he) {
          if (c0) loc_s0[hi] = c0;
          if (c1) loc_s1[hi] = c1;
        } else {
          if (c0) atomicAdd(&loc_s0[hi], c0);
          if (c1) atomicAdd(&loc_s1[hi], c1);
        }
      }
    }
  }
}

__global__ void k_pack_hub_s01_send(int n, const int* __restrict__ send_idx,
                                    const int* __restrict__ loc_s0, const int* __restrict__ loc_s1,
                                    int* __restrict__ out_s01) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  out_s01[k * 2 + 0] = loc_s0[hi];
  out_s01[k * 2 + 1] = loc_s1[hi];
}

__global__ void k_accum_own_hub_s01(int n_recv, const int* __restrict__ recv_slot,
                                    const int* __restrict__ recv_s01, int* __restrict__ own_s01) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s >= 0) {
    int c0 = recv_s01[k * 2 + 0];
    int c1 = recv_s01[k * 2 + 1];
    if (c0 > 0) atomicAdd(&own_s01[s * 2 + 0], c0);
    if (c1 > 0) atomicAdd(&own_s01[s * 2 + 1], c1);
  }
}

__global__ void k_gather_own_hub_s01(int n_recv, const int* __restrict__ recv_slot,
                                     const int* __restrict__ own_s01, int* __restrict__ reply_s01) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  reply_s01[k * 2 + 0] = (s >= 0) ? own_s01[s * 2 + 0] : 0;
  reply_s01[k * 2 + 1] = (s >= 0) ? own_s01[s * 2 + 1] : 0;
}

__global__ void k_unpack_hub_s01_and_pk(int n, int cap, const int* __restrict__ send_idx,
                                        const int* __restrict__ hub_loc_net,
                                        const int* __restrict__ recv_s01,
                                        int* __restrict__ hub_sig0, int* __restrict__ hub_sig1,
                                        uint32_t* __restrict__ loc_sig_pk,
                                        uint8_t* __restrict__ loc_sig_pk16) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  int s0 = recv_s01[k * 2 + 0];
  int s1 = recv_s01[k * 2 + 1];
  hub_sig0[hi] = s0;
  hub_sig1[hi] = s1;
  if ((loc_sig_pk || loc_sig_pk16) && hub_loc_net) {
    int le = hub_loc_net[hi];
    if (le >= 0) {
      int c0 = (s0 < 0) ? 0 : ((s0 > cap) ? cap : s0);
      int c1 = (s1 < 0) ? 0 : ((s1 > cap) ? cap : s1);
      if (loc_sig_pk) loc_sig_pk[le] = ((uint32_t)c0 << 16) | (uint32_t)c1;
      if (loc_sig_pk16) loc_sig_pk16[le] = (uint8_t)(((uint32_t)(c0 > 15 ? 15 : c0) << 4) | (uint32_t)(c1 > 15 ? 15 : c1));
    }
  }
}

__global__ void k_sum_cut_owned_hubs(int n_own_h, bool unit_net_w,
                                     const int* __restrict__ owned_hub_w,
                                     const int* __restrict__ own_s01,
                                     unsigned long long* __restrict__ cut_out) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long v = 0ULL;
  if (s < n_own_h && own_s01[s * 2 + 0] > 0 && own_s01[s * 2 + 1] > 0) {
    int w = (unit_net_w || !owned_hub_w) ? 1 : owned_hub_w[s];
    if (w < 1) w = 1;
    v = (unsigned long long)(uint32_t)w;
  }
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  __shared__ unsigned long long sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    unsigned long long acc = (tid < nw) ? sm[tid] : 0ULL;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (tid == 0 && acc > 0ULL) atomicAdd(cut_out, acc);
  }
}

__global__ void k_pack_owned_loc_sigs(int n_owned, int cap, const int* __restrict__ owned_loc_net,
                                      const int* __restrict__ sig0, const int* __restrict__ sig1,
                                      uint32_t* __restrict__ loc_sig_pk) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int le = owned_loc_net[i];
  if (le < 0) return;
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  loc_sig_pk[le] = ((uint32_t)s0 << 16) | (uint32_t)s1;
}

__global__ void k_pack_boundary_owned_sigs(int n_send, int cap,
                                           const int* __restrict__ send_owned_idx,
                                           const int* __restrict__ sig0,
                                           const int* __restrict__ sig1,
                                           int* __restrict__ send_pk) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  send_pk[k] = (int)(((uint32_t)s0 << 16) | (uint32_t)s1);
}

__global__ void k_scatter_boundary_loc_sigs(int n_recv, const int* __restrict__ recv_loc_idx,
                                            const int* __restrict__ recv_pk,
                                            uint32_t* __restrict__ loc_sig_pk) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int le = recv_loc_idx[k];
  if (le >= 0) loc_sig_pk[le] = (uint32_t)recv_pk[k];
}

__global__ void k_pack_owned_loc_sigs16(int n_owned, int cap, const int* __restrict__ owned_loc_net,
                                        const int* __restrict__ sig0, const int* __restrict__ sig1,
                                        uint8_t* __restrict__ loc_sig_pk16) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int le = owned_loc_net[i];
  if (le < 0) return;
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  loc_sig_pk16[le] = (uint8_t)(((uint32_t)(s0 > 15 ? 15 : s0) << 4) | (uint32_t)(s1 > 15 ? 15 : s1));
}

__global__ void k_pack_boundary_owned_sigs8(int n_send, int cap,
                                            const int* __restrict__ send_owned_idx,
                                            const int* __restrict__ sig0,
                                            const int* __restrict__ sig1,
                                            uint8_t* __restrict__ send_pk8) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  send_pk8[k] = (uint8_t)(((uint32_t)s0 << 4) | (uint32_t)s1);
}

__global__ void k_scatter_boundary_loc_sigs8_u8(int n_recv,
                                                const int* __restrict__ recv_loc_idx,
                                                const uint8_t* __restrict__ recv_pk8,
                                                uint8_t* __restrict__ loc_sig_pk8) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int le = recv_loc_idx[k];
  if (le >= 0) loc_sig_pk8[le] = recv_pk8[k];
}

__device__ __forceinline__ int dev_bisect_find_seg_i64(const int64_t* __restrict__ disp, int nranks,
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

__global__ void k_bisect_u8_dirty_count(int n_send, int nranks, int cap,
                                        const int64_t* __restrict__ sdisp,
                                        const int* __restrict__ send_owned_idx,
                                        const int* __restrict__ sig0, const int* __restrict__ sig1,
                                        const uint8_t* __restrict__ prev_send,
                                        uint8_t* __restrict__ dirty_flag,
                                        int* __restrict__ dirty_cnt) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  uint8_t pk8 = (uint8_t)(((uint32_t)s0 << 4) | (uint32_t)s1);
  uint8_t d = (pk8 != prev_send[k]) ? 1u : 0u;
  dirty_flag[k] = d;
  if (d) {
    int r = dev_bisect_find_seg_i64(sdisp, nranks, (int64_t)k);
    atomicAdd(&dirty_cnt[r], 1);
  }
}

__global__ void k_bisect_u8_dirty_pack(int n_send, int nranks, int cap,
                                       const int64_t* __restrict__ sdisp,
                                       const int* __restrict__ send_owned_idx,
                                       const int* __restrict__ sig0, const int* __restrict__ sig1,
                                       const uint8_t* __restrict__ dirty_flag,
                                       int* __restrict__ dirty_cur,
                                       uint8_t* __restrict__ prev_send,
                                       int* __restrict__ out_packed) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send || !dirty_flag[k]) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  uint8_t pk8 = (uint8_t)(((uint32_t)s0 << 4) | (uint32_t)s1);
  prev_send[k] = pk8;
  int r = dev_bisect_find_seg_i64(sdisp, nranks, (int64_t)k);
  int pos = atomicAdd(&dirty_cur[r], 1);
  uint32_t slot = (uint32_t)(k - (int)sdisp[r]);
  out_packed[pos] = (int)((slot << 8) | (uint32_t)pk8);
}

__global__ void k_bisect_u8_dirty_scatter(int n_recv, int nranks,
                                          const int64_t* __restrict__ dirty_rdisp,
                                          const int64_t* __restrict__ orig_rdisp,
                                          const int* __restrict__ recv_loc_idx,
                                          const int* __restrict__ recv_packed,
                                          uint8_t* __restrict__ loc_sig_pk8) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_recv) return;
  int src = dev_bisect_find_seg_i64(dirty_rdisp, nranks, (int64_t)j);
  uint32_t pk = (uint32_t)recv_packed[j];
  int64_t idx = orig_rdisp[src] + (int64_t)(pk >> 8);
  int le = recv_loc_idx[idx];
  if (le >= 0) loc_sig_pk8[le] = (uint8_t)(pk & 0xffu);
}

__global__ void k_bisect_i32_dirty_count(int n_send, int nranks, int cap,
                                         const int64_t* __restrict__ sdisp,
                                         const int* __restrict__ send_owned_idx,
                                         const int* __restrict__ sig0, const int* __restrict__ sig1,
                                         const int* __restrict__ prev_send,
                                         uint8_t* __restrict__ dirty_flag,
                                         int* __restrict__ dirty_cnt) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  int pk32 = (int)(((uint32_t)s0 << 16) | (uint32_t)s1);
  uint8_t d = (pk32 != prev_send[k]) ? 1u : 0u;
  dirty_flag[k] = d;
  if (d) {
    int r = dev_bisect_find_seg_i64(sdisp, nranks, (int64_t)k);
    atomicAdd(&dirty_cnt[r], 1);
  }
}

__global__ void k_bisect_i32_dirty_pack(int n_send, int nranks, int cap,
                                        const int64_t* __restrict__ sdisp,
                                        const int* __restrict__ send_owned_idx,
                                        const int* __restrict__ sig0, const int* __restrict__ sig1,
                                        const uint8_t* __restrict__ dirty_flag,
                                        int* __restrict__ dirty_cur, int* __restrict__ prev_send,
                                        int64_t* __restrict__ out_packed) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send || !dirty_flag[k]) return;
  int i = send_owned_idx[k];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  int pk32 = (int)(((uint32_t)s0 << 16) | (uint32_t)s1);
  prev_send[k] = pk32;
  int r = dev_bisect_find_seg_i64(sdisp, nranks, (int64_t)k);
  int pos = atomicAdd(&dirty_cur[r], 1);
  uint32_t slot = (uint32_t)(k - (int)sdisp[r]);
  out_packed[pos] = (int64_t)(((uint64_t)slot << 32) | (uint64_t)(uint32_t)pk32);
}

__global__ void k_bisect_i32_dirty_scatter(int n_recv, int nranks,
                                           const int64_t* __restrict__ dirty_rdisp,
                                           const int64_t* __restrict__ orig_rdisp,
                                           const int* __restrict__ recv_loc_idx,
                                           const int64_t* __restrict__ recv_packed,
                                           uint32_t* __restrict__ loc_sig_pk) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_recv) return;
  int src = dev_bisect_find_seg_i64(dirty_rdisp, nranks, (int64_t)j);
  uint64_t pk = (uint64_t)recv_packed[j];
  int64_t idx = orig_rdisp[src] + (int64_t)(pk >> 32);
  int le = recv_loc_idx[idx];
  if (le >= 0) loc_sig_pk[le] = (uint32_t)(pk & 0xffffffffu);
}

__global__ void k_pack_hub_s01_send_u8(int n, int cap, const int* __restrict__ send_idx,
                                       const int* __restrict__ loc_s0,
                                       const int* __restrict__ loc_s1,
                                       uint8_t* __restrict__ out_pk8) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  int s0 = loc_s0[hi];
  int s1 = loc_s1[hi];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  out_pk8[k] = (uint8_t)(((uint32_t)s0 << 4) | (uint32_t)s1);
}

__global__ void k_accum_own_hub_s01_u8(int n_recv, const int* __restrict__ recv_slot,
                                       const uint8_t* __restrict__ recv_pk8,
                                       int* __restrict__ own_s01) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s >= 0) {
    uint8_t pk = recv_pk8[k];
    int c0 = (int)(pk >> 4);
    int c1 = (int)(pk & 0x0fu);
    if (c0 > 0) atomicAdd(&own_s01[s * 2 + 0], c0);
    if (c1 > 0) atomicAdd(&own_s01[s * 2 + 1], c1);
  }
}

__global__ void k_gather_own_hub_s01_u8(int n_recv, int cap, const int* __restrict__ recv_slot,
                                        const int* __restrict__ own_s01,
                                        uint8_t* __restrict__ reply_pk8) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s < 0) {
    reply_pk8[k] = 0;
    return;
  }
  int s0 = own_s01[s * 2 + 0];
  int s1 = own_s01[s * 2 + 1];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  reply_pk8[k] = (uint8_t)(((uint32_t)s0 << 4) | (uint32_t)s1);
}

__global__ void k_unpack_hub_s01_and_pk_u8(int n, const int* __restrict__ send_idx,
                                           const int* __restrict__ hub_loc_net,
                                           const uint8_t* __restrict__ recv_pk8,
                                           int* __restrict__ hub_sig0, int* __restrict__ hub_sig1,
                                           uint8_t* __restrict__ loc_sig_pk8) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  uint8_t pk = recv_pk8[k];
  hub_sig0[hi] = (int)(pk >> 4);
  hub_sig1[hi] = (int)(pk & 0x0fu);
  if (loc_sig_pk8 && hub_loc_net) {
    int le = hub_loc_net[hi];
    if (le >= 0) loc_sig_pk8[le] = pk;
  }
}

__global__ void k_fill_ghost_slots(int64_t inc_len, int n_loc_nets,
                                   const int* __restrict__ inc_loc_net,
                                   const uint32_t* __restrict__ loc_sig_pk,
                                   uint8_t* __restrict__ g0_flat, uint8_t* __restrict__ g1_flat) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= inc_len) return;
  int le = inc_loc_net[idx];
  if (le < 0 || le >= n_loc_nets) {
    g0_flat[idx] = 255;
    g1_flat[idx] = 255;
    return;
  }
  uint32_t pk = loc_sig_pk[le];
  g0_flat[idx] = (uint8_t)(pk >> 16);
  g1_flat[idx] = (uint8_t)(pk & 0xffffu);
}

__global__ void k_fill_ghost_slots16(int64_t inc_len, int n_loc_nets,
                                     const int* __restrict__ inc_loc_net,
                                     const uint8_t* __restrict__ loc_sig_pk16,
                                     uint8_t* __restrict__ g0_flat, uint8_t* __restrict__ g1_flat) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= inc_len) return;
  int le = inc_loc_net[idx];
  if (le < 0 || le >= n_loc_nets) {
    g0_flat[idx] = 255;
    g1_flat[idx] = 255;
    return;
  }
  uint8_t pk = loc_sig_pk16[le];
  g0_flat[idx] = (uint8_t)(pk >> 4);
  g1_flat[idx] = (uint8_t)(pk & 0x0fu);
}

// ---------- Adaptive Gain Evaluation Kernels (Thread / Warp / Block per Vertex) ----------

template <bool kPfanout, bool kUsePk16>
__device__ __forceinline__ void dev_accum_slot_gain(
    int p, int n_loc_nets, bool unit_net_w, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ loc_sig_pk16, PfLut9 lut,
    int64_t j, int64_t& gain_acc, uint32_t& bnd_acc) {
  uint8_t s0, s1;
  int le = -1;
  if constexpr (kUsePk16) {
    le = inc_loc_net ? inc_loc_net[j] : -1;
    if (le < 0 || le >= n_loc_nets) return;
    uint8_t pk = __ldg(&loc_sig_pk16[le]);
    s0 = (uint8_t)(pk >> 4);
    s1 = (uint8_t)(pk & 0x0fu);
  } else {
    s0 = g0[j];
    s1 = g1[j];
    if (s0 == 255 || s1 == 255) return;
  }
  if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1)) bnd_acc = 1u;
  int64_t w = 1LL;
  if (!unit_net_w && loc_net_w) {
    if constexpr (!kUsePk16) le = inc_loc_net ? inc_loc_net[j] : -1;
    if (le >= 0 && le < n_loc_nets) w = (int64_t)loc_net_w[le];
  }
  if (w < 1) w = 1;
  if constexpr (!kPfanout) {
    if (p == 0) {
      if (s0 == 1) gain_acc += w;
      if (s1 == 0) gain_acc -= w;
    } else {
      if (s1 == 1) gain_acc += w;
      if (s0 == 0) gain_acc -= w;
    }
  } else {
    int smy = (p == 0) ? (int)s0 : (int)s1;
    int soth = (p == 0) ? (int)s1 : (int)s0;
    if (smy <= 0) return;
    int a = (smy - 1 < 9) ? lut.v[smy - 1] : 0;
    int b = (soth < 9) ? lut.v[soth] : 0;
    gain_acc += w * (int64_t)(a - b);
  }
}

// Count local vertices per incident-degree bucket (<32, 32..511, >=512) plus monster count & pins
__global__ void k_count_deg_buckets(int loc, const int64_t* __restrict__ inc_ptr,
                                    int monster_deg, int* __restrict__ g_cnt4,
                                    unsigned long long* __restrict__ g_mpins) {
  __shared__ int sm[4];
  __shared__ unsigned long long sm_mp;
  int tid = threadIdx.x;
  if (tid < 4) sm[tid] = 0;
  if (tid == 0) sm_mp = 0ULL;
  __syncthreads();
  int li = blockIdx.x * blockDim.x + tid;
  if (li < loc) {
    int64_t deg = inc_ptr[li + 1] - inc_ptr[li];
    int b = (deg >= 512) ? 2 : ((deg >= 32) ? 1 : 0);
    atomicAdd(&sm[b], 1);
    if (deg >= (int64_t)monster_deg) {
      atomicAdd(&sm[3], 1);
      atomicAdd(&sm_mp, (unsigned long long)deg);
    }
  }
  __syncthreads();
  if (tid < 4 && sm[tid] > 0) atomicAdd(&g_cnt4[tid], sm[tid]);
  if (tid == 0 && sm_mp > 0ULL && g_mpins) atomicAdd(g_mpins, sm_mp);
}

// Scatter local vertex indices into contiguous small/medium/huge degree ranges
__global__ void k_scatter_deg_buckets(int loc, const int64_t* __restrict__ inc_ptr,
                                      int* __restrict__ g_off3, int* __restrict__ d_ids) {
  __shared__ int sm_cnt[3];
  __shared__ int sm_base[3];
  int tid = threadIdx.x;
  if (tid < 3) sm_cnt[tid] = 0;
  __syncthreads();
  int li = blockIdx.x * blockDim.x + tid;
  int b = 0, lpos = 0;
  if (li < loc) {
    int64_t deg = inc_ptr[li + 1] - inc_ptr[li];
    b = (deg >= 512) ? 2 : ((deg >= 32) ? 1 : 0);
    lpos = atomicAdd(&sm_cnt[b], 1);
  }
  __syncthreads();
  if (tid < 3 && sm_cnt[tid] > 0) sm_base[tid] = atomicAdd(&g_off3[tid], sm_cnt[tid]);
  __syncthreads();
  if (li < loc) d_ids[sm_base[b] + lpos] = li;
}

template <bool kPfanout, bool kUsePk16>
__global__ void k_jet_eval_gains_thread(
    int count, const int* __restrict__ v_list, int n_loc_nets, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ loc_sig_pk16,
    const int* __restrict__ part_loc, PfLut9 lut, int* __restrict__ out_gains,
    uint8_t* __restrict__ out_bnd) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb; j < ne; ++j) {
    dev_accum_slot_gain<kPfanout, kUsePk16>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0,
                                            g1, loc_sig_pk16, lut, j, gain, bnd);
  }
  out_gains[li] = clamp_gain_i32(gain);
  out_bnd[li] = (uint8_t)bnd;
}

template <bool kPfanout, bool kUsePk16>
__global__ void k_jet_eval_gains_warp(
    int count, const int* __restrict__ v_list, int n_loc_nets, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ loc_sig_pk16,
    const int* __restrict__ part_loc, PfLut9 lut, int* __restrict__ out_gains,
    uint8_t* __restrict__ out_bnd) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  #pragma unroll 4
  for (int64_t j = nb + lane; j < ne; j += 32) {
    dev_accum_slot_gain<kPfanout, kUsePk16>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0,
                                            g1, loc_sig_pk16, lut, j, gain, bnd);
  }
  for (int off = 16; off > 0; off >>= 1) {
    gain += __shfl_down_sync(0xffffffffu, gain, off);
    bnd |= __shfl_down_sync(0xffffffffu, bnd, off);
  }
  if (lane == 0) {
    out_gains[li] = clamp_gain_i32(gain);
    out_bnd[li] = bnd ? 1 : 0;
  }
}

template <bool kPfanout, bool kUsePk16>
__global__ void k_jet_eval_gains_block(
    int count, const int* __restrict__ v_list, int n_loc_nets, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ loc_sig_pk16,
    const int* __restrict__ part_loc, PfLut9 lut, int* __restrict__ out_gains,
    uint8_t* __restrict__ out_bnd, int monster_deg) {
  int idx = blockIdx.x;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  // Degree >= monster_deg is reduced by k_jet_eval_gains_chunk. monster_deg <= 0 disables that.
  if (monster_deg > 0 && (ne - nb) >= (int64_t)monster_deg) return;
  int64_t gain = 0;
  uint32_t bnd = 0u;
  #pragma unroll 4
  for (int64_t j = nb + threadIdx.x; j < ne; j += blockDim.x) {
    dev_accum_slot_gain<kPfanout, kUsePk16>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0,
                                            g1, loc_sig_pk16, lut, j, gain, bnd);
  }
  for (int off = 16; off > 0; off >>= 1) {
    gain += __shfl_down_sync(0xffffffffu, gain, off);
    bnd |= __shfl_down_sync(0xffffffffu, bnd, off);
  }
  __shared__ int64_t sm_g[kEvalWarpsPerBlock];
  __shared__ uint32_t sm_b[kEvalWarpsPerBlock];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  if (lane == 0) {
    sm_g[wid] = gain;
    sm_b[wid] = bnd;
  }
  __syncthreads();
  if (wid == 0) {
    int64_t wg = (lane < kEvalWarpsPerBlock) ? sm_g[lane] : 0LL;
    uint32_t wb = (lane < kEvalWarpsPerBlock) ? sm_b[lane] : 0u;
    for (int off = kEvalWarpsPerBlock >> 1; off > 0; off >>= 1) {
      wg += __shfl_down_sync(0xffffffffu, wg, off);
      wb |= __shfl_down_sync(0xffffffffu, wb, off);
    }
    if (lane == 0) {
      out_gains[li] = clamp_gain_i32(wg);
      out_bnd[li] = wb ? 1 : 0;
    }
  }
}

// ---------- Jet Wave, Rebalance, Peripheral BFS & GGGP Kernels ----------

__global__ void k_mark_local_cands(int loc, int min_gain, const int* __restrict__ gains,
                                   const uint8_t* __restrict__ bnd, int* __restrict__ loc_active,
                                   int* __restrict__ active_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  bool ok = false;
  if (li < loc) {
    ok = (bnd[li] != 0) && (gains[li] >= min_gain);
    loc_active[li] = ok ? 1 : 0;
  }
  uint32_t m = __ballot_sync(0xffffffffu, ok);
  if ((threadIdx.x & 31) == 0 && m) atomicAdd(active_cnt, __popc(m));
}

__global__ void k_scatter_loc_cand_gp(int loc, int v_lo, uint64_t round_seed,
                                      const int* __restrict__ loc_active,
                                      const int* __restrict__ gains,
                                      int64_t* __restrict__ loc_cand_gp) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (loc_active[li]) {
    uint32_t g = (uint32_t)gains[li];
    uint32_t prio = (uint32_t)(dev_mix64(v_lo + li, round_seed) >> 32);
    loc_cand_gp[li] = (int64_t)(((uint64_t)g << 32) | (uint64_t)prio);
  } else {
    loc_cand_gp[li] =
        (int64_t)(((uint64_t)(uint32_t)INT_MIN << 32) | (uint64_t)(uint32_t)UINT_MAX);
  }
}

__global__ void k_jet_suppress_owned(int n_owned, int tau_net, int crit_lim, int v_lo, int v_hi,
                                     int loc, const int* __restrict__ ghost_gid, int n_ghost,
                                     const int64_t* __restrict__ owned_ptr,
                                     const int* __restrict__ owned_data,
                                     const int* __restrict__ owned_ext,
                                     const int* __restrict__ sig0, const int* __restrict__ sig1,
                                     const int64_t* __restrict__ cand_gp_ext,
                                     uint32_t* __restrict__ suppressed_ext) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (sig0[i] > crit_lim && sig1[i] > crit_lim) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int sz = (int)(end - b);
  if (sz < 2 || sz > tau_net) return;
  int best_u = -1;
  int best_eu = -1;
  int best_g = INT_MIN;
  uint32_t best_p = UINT_MAX;
  for (int64_t p = b; p < end; ++p) {
    int eu = owned_ext ? owned_ext[p]
                       : dev_vtx_to_ext(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (eu < 0) continue;
    uint64_t gp = (uint64_t)cand_gp_ext[eu];
    int ug = (int)(uint32_t)(gp >> 32);
    if (ug == INT_MIN) continue;
    uint32_t up = (uint32_t)(gp & 0xffffffffULL);
    int u = owned_ext ? ((eu < loc) ? (v_lo + eu) : ghost_gid[eu - loc]) : owned_data[p];
    if (best_u < 0 || ug > best_g || (ug == best_g && up < best_p) ||
        (ug == best_g && up == best_p && u < best_u)) {
      best_u = u;
      best_eu = eu;
      best_g = ug;
      best_p = up;
    }
  }
  if (best_u < 0) return;
  for (int64_t p = b; p < end; ++p) {
    int eu = owned_ext ? owned_ext[p]
                       : dev_vtx_to_ext(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (eu < 0 || eu == best_eu) continue;
    if ((int)(uint32_t)((uint64_t)cand_gp_ext[eu] >> 32) != INT_MIN) {
      atomicExch(&suppressed_ext[eu], 1u);
    }
  }
}

__global__ void k_apply_wave_flips(int loc, const int* __restrict__ loc_active,
                                   const uint32_t* __restrict__ loc_suppressed,
                                   int* __restrict__ loc_part, int* __restrict__ moved_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (loc_active[li] && loc_suppressed[li] == 0u) {
    loc_part[li] ^= 1;
    atomicAdd(moved_cnt, 1);
  }
}

__global__ void k_rebal_hist_and_tag(int loc, int over_p, const int* __restrict__ part_loc,
                                     const int* __restrict__ vw_loc, const int* __restrict__ gains,
                                     unsigned long long* __restrict__ loc_bw,
                                     int* __restrict__ out_bucket) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (part_loc[li] != over_p) {
    out_bucket[li] = -1;
    return;
  }
  int w = vw_loc[li];
  if (w < 1) w = 1;
  int b = dev_rebal_bucket(gains[li], w);
  out_bucket[li] = b;
  atomicAdd(&loc_bw[b], (unsigned long long)(uint32_t)w);
}

__global__ void k_rebal_flip_strict(int loc, int cutoff_b, const int* __restrict__ bucket,
                                    const int* __restrict__ targets_opt, int* __restrict__ loc_part,
                                    int* __restrict__ moved_cnt, int* __restrict__ crit_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int b = bucket[li];
  if (b < 0) return;
  if (b < cutoff_b) {
    loc_part[li] = targets_opt ? targets_opt[li] : (loc_part[li] ^ 1);
    atomicAdd(moved_cnt, 1);
  } else if (b == cutoff_b) {
    atomicAdd(crit_cnt, 1);
  }
}

__global__ void k_rebal_pack_crit(int loc, int v_lo, int cutoff_b, const int* __restrict__ bucket,
                                  const int* __restrict__ gains, const int* __restrict__ vw_opt,
                                  int* __restrict__ cur, uint64_t* __restrict__ keys,
                                  int* __restrict__ vals) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || bucket[li] != cutoff_b) return;
  int pos = atomicAdd(cur, 1);
  uint32_t lkey = 0u;
  if (vw_opt) {
    lkey = dev_rebal_sort_key(gains[li], vw_opt[li]);
  } else {
    int64_t loss = -(int64_t)gains[li];
    int64_t clamped = loss + 1000000000LL;
    lkey = (clamped < 0) ? 0u : (clamped > 2000000000LL ? 2000000000u : (uint32_t)clamped);
  }
  keys[pos] = ((uint64_t)lkey << 32) | (uint32_t)(v_lo + li);
  vals[pos] = li;
}

__global__ void k_rebal_gather_crit_w(int n_crit, const int* __restrict__ crit_li,
                                      const int* __restrict__ vw_loc, int* __restrict__ crit_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_crit) return;
  int w = vw_loc[crit_li[i]];
  crit_w[i] = (w > 1) ? w : 1;
}

__global__ void k_rebal_apply_crit(int n_crit, int64_t crit_budget, const int* __restrict__ crit_li,
                                   const int64_t* __restrict__ w_pref_excl,
                                   const int* __restrict__ targets_opt, int* __restrict__ loc_part,
                                   int* __restrict__ moved_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_crit) return;
  if (w_pref_excl[i] < crit_budget) {
    int li = crit_li[i];
    loc_part[li] = targets_opt ? targets_opt[li] : (loc_part[li] ^ 1);
    atomicAdd(moved_cnt, 1);
  }
}

__global__ void k_gggp_tag_frontier(int loc, bool fallback_all, const int* __restrict__ part_loc,
                                    const uint8_t* __restrict__ bnd, const int* __restrict__ gains,
                                    const int* __restrict__ vw_loc,
                                    unsigned long long* __restrict__ loc_bw,
                                    int* __restrict__ out_bucket) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (part_loc[li] != 1 || (!fallback_all && bnd[li] == 0)) {
    out_bucket[li] = -1;
    return;
  }
  int b = dev_bucket_for_loss(-gains[li]);
  out_bucket[li] = b;
  int w = vw_loc[li];
  if (w < 1) w = 1;
  atomicAdd(&loc_bw[b], (unsigned long long)(uint32_t)w);
}

// ---------- Host helpers ----------

// Degree >= kJetMonsterDeg is split into chunks of kJetGainChunk. Chunk gains sum with atomicAdd.
constexpr int kJetMonsterDeg = 8192;
constexpr int kJetGainChunk = 4096;
constexpr int kJetMaxChunks = 262144;

__global__ void k_reserve_monster_chunks(int n_huge, const int* __restrict__ v_list,
                                         const int64_t* __restrict__ inc_ptr, int monster_deg,
                                         int chunk_sz, int max_chunks, int* __restrict__ cursor,
                                         int* __restrict__ overflow, int* __restrict__ chunk_i,
                                         int64_t* __restrict__ chunk_lo,
                                         int64_t* __restrict__ chunk_hi) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_huge) return;
  int li = v_list ? v_list[i] : i;
  int64_t nb = inc_ptr[li];
  int64_t ne = inc_ptr[li + 1];
  int64_t deg = ne - nb;
  if (deg < (int64_t)monster_deg) return;
  int nch = (int)((deg + chunk_sz - 1) / chunk_sz);
  int base = atomicAdd(cursor, nch);
  if (base > max_chunks || nch > max_chunks - base) {
    atomicExch(overflow, 1);
    return;
  }
  for (int c = 0; c < nch; ++c) {
    int64_t lo = nb + (int64_t)c * chunk_sz;
    int64_t hi = lo + chunk_sz;
    if (hi > ne) hi = ne;
    chunk_i[base + c] = i;
    chunk_lo[base + c] = lo;
    chunk_hi[base + c] = hi;
  }
}

bool build_jet_deg_buckets_impl(cudaStream_t st, int loc, const int64_t* inc_ptr,
                                JetDegBuckets* out) {
  out->n_small = out->n_med = out->n_huge = 0;
  out->monster_deg = 0;
  out->n_chunks = 0;
  out->identity = true;
  out->ready = true;
  out->has_monster = false;
  out->d_chunk_i.reset();
  out->d_chunk_lo.reset();
  out->d_chunk_hi.reset();
  if (loc <= 0) return true;

  ScratchBuf<int> d_cnt4;
  ScratchBuf<unsigned long long> d_mpins;
  if (!d_cnt4.ensure(4, st) || !d_mpins.ensure(1, st) ||
      cudaMemsetAsync(d_cnt4.ptr, 0, 4 * sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(d_mpins.ptr, 0, sizeof(unsigned long long), st) != cudaSuccess) {
    return false;
  }
  k_count_deg_buckets<<<grid_for(loc), kBlockSize, 0, st>>>(loc, inc_ptr, kJetMonsterDeg,
                                                            d_cnt4.ptr, d_mpins.ptr);
  int cnt[4] = {0, 0, 0, 0};
  unsigned long long tot_mpins = 0ULL;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(cnt, d_cnt4.ptr, 4 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaMemcpyAsync(&tot_mpins, d_mpins.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  out->n_small = cnt[0];
  out->n_med = cnt[1];
  out->n_huge = cnt[2];
  out->has_monster = (cnt[3] > 0);

  int non_empty = (cnt[0] > 0) + (cnt[1] > 0) + (cnt[2] > 0);
  if (non_empty <= 1) {
    out->identity = true;
  } else {
    out->identity = false;
    int off[3] = {0, cnt[0], cnt[0] + cnt[1]};
    if (!out->d_ids.ensure((size_t)loc, st) ||
        cudaMemcpyAsync(d_cnt4.ptr, off, 3 * sizeof(int), cudaMemcpyHostToDevice, st) !=
            cudaSuccess) {
      return false;
    }
    k_scatter_deg_buckets<<<grid_for(loc), kBlockSize, 0, st>>>(loc, inc_ptr, d_cnt4.ptr,
                                                                out->d_ids.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Precompute monster chunks once per level with dynamic chunk size so chunk_cap never overflows.
  if (out->n_huge > 0 && out->has_monster && tot_mpins > 0ULL) {
    int n_mon = cnt[3];
    int chunk_cap = std::max<int>(kJetMaxChunks, n_mon * 2);
    int max_base = std::max<int>(1, chunk_cap - n_mon);
    int64_t need_chunk = ((int64_t)tot_mpins + (int64_t)max_base - 1) / (int64_t)max_base;
    int chunk_sz = (need_chunk > (int64_t)kJetGainChunk) ? (int)need_chunk : kJetGainChunk;
    ScratchBuf<int> d_flag;
    if (!d_flag.ensure(2, st) || !out->d_chunk_i.ensure((size_t)chunk_cap, st) ||
        !out->d_chunk_lo.ensure((size_t)chunk_cap, st) ||
        !out->d_chunk_hi.ensure((size_t)chunk_cap, st) ||
        cudaMemsetAsync(d_flag.ptr, 0, 2 * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_reserve_monster_chunks<<<grid_for(out->n_huge), kBlockSize, 0, st>>>(
        out->n_huge, out->huge_ptr(), inc_ptr, kJetMonsterDeg, chunk_sz, chunk_cap, d_flag.ptr,
        d_flag.ptr + 1, out->d_chunk_i.ptr, out->d_chunk_lo.ptr, out->d_chunk_hi.ptr);
    int hflag[2] = {0, 0};
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(hflag, d_flag.ptr, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (hflag[1] == 0 && hflag[0] > 0 && hflag[0] <= chunk_cap) {
      out->monster_deg = kJetMonsterDeg;
      out->n_chunks = hflag[0];
    } else {
      out->d_chunk_i.reset();
      out->d_chunk_lo.reset();
      out->d_chunk_hi.reset();
    }
  }
  return true;
}

bool refresh_ghosts_impl(const DeviceComm& dc, DeviceDistGraph* g, int bins, int64_t* opt_cut_out,
                         const int* owned_ext = nullptr,
                         ScratchBuf<uint32_t>* opt_loc_sig_pk = nullptr,
                         bool fill_ghosts = true,
                         ScratchBuf<uint8_t>* opt_loc_sig_pk16 = nullptr,
                         gpu::detail::BisectSigCache* sig_cache = nullptr);

template <bool kPfanout, bool kUsePk16>
__global__ void k_jet_eval_gains_chunk(
    int n_chunks, const int* __restrict__ v_list, const int* __restrict__ chunk_i,
    const int64_t* __restrict__ chunk_lo, const int64_t* __restrict__ chunk_hi, int n_loc_nets,
    bool unit_net_w, const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
    const uint8_t* __restrict__ loc_sig_pk16, const int* __restrict__ part_loc, PfLut9 lut,
    int64_t* __restrict__ partial_gain, int* __restrict__ partial_bnd) {
  int c = blockIdx.x;
  if (c >= n_chunks) return;
  int hi = chunk_i[c];
  int li = v_list ? v_list[hi] : hi;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = chunk_lo[c];
  int64_t ne = chunk_hi[c];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  #pragma unroll 4
  for (int64_t j = nb + threadIdx.x; j < ne; j += blockDim.x) {
    dev_accum_slot_gain<kPfanout, kUsePk16>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0,
                                            g1, loc_sig_pk16, lut, j, gain, bnd);
  }
  for (int off = 16; off > 0; off >>= 1) {
    gain += __shfl_down_sync(0xffffffffu, gain, off);
    bnd |= __shfl_down_sync(0xffffffffu, bnd, off);
  }
  __shared__ int64_t sm_g[kEvalWarpsPerBlock];
  __shared__ uint32_t sm_b[kEvalWarpsPerBlock];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  if (lane == 0) {
    sm_g[wid] = gain;
    sm_b[wid] = bnd;
  }
  __syncthreads();
  if (wid == 0) {
    int64_t wg = (lane < kEvalWarpsPerBlock) ? sm_g[lane] : 0LL;
    uint32_t wb = (lane < kEvalWarpsPerBlock) ? sm_b[lane] : 0u;
    for (int off = kEvalWarpsPerBlock >> 1; off > 0; off >>= 1) {
      wg += __shfl_down_sync(0xffffffffu, wg, off);
      wb |= __shfl_down_sync(0xffffffffu, wb, off);
    }
    if (lane == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(partial_gain + hi),
                static_cast<unsigned long long>(wg));
      if (wb) atomicOr(partial_bnd + hi, 1);
    }
  }
}

__global__ void k_jet_store_monster(int n_huge, const int* __restrict__ v_list,
                                    const int64_t* __restrict__ inc_ptr, int monster_deg,
                                    const int64_t* __restrict__ partial_gain,
                                    const int* __restrict__ partial_bnd, int* __restrict__ out_gains,
                                    uint8_t* __restrict__ out_bnd) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_huge) return;
  int li = v_list ? v_list[i] : i;
  int64_t deg = inc_ptr[li + 1] - inc_ptr[li];
  if (deg < (int64_t)monster_deg) return;
  out_gains[li] = clamp_gain_i32(partial_gain[i]);
  out_bnd[li] = partial_bnd[i] ? 1 : 0;
}

template <bool kPfanout, bool kUsePk16>
bool launch_eval_gains(const gpu::DeviceDistGraph& g, cudaStream_t st, const JetDegBuckets& b,
                       const uint8_t* loc_sig_pk16, PfLut9 lut, int* d_gains, uint8_t* d_bnd) {
  if (b.n_small > 0) {
    k_jet_eval_gains_thread<kPfanout, kUsePk16><<<grid_for(b.n_small), kBlockSize, 0, st>>>(
        b.n_small, b.small_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, loc_sig_pk16, g.part.ptr, lut, d_gains,
        d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (b.n_med > 0) {
    int wblocks = (b.n_med + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_jet_eval_gains_warp<kPfanout, kUsePk16><<<wblocks, kEvalWarpThreads, 0, st>>>(
        b.n_med, b.med_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, loc_sig_pk16, g.part.ptr, lut, d_gains,
        d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int monster_deg = b.monster_deg;
  int n_chunks = b.n_chunks;
  if (b.n_huge > 0) {
    k_jet_eval_gains_block<kPfanout, kUsePk16><<<b.n_huge, kEvalWarpThreads, 0, st>>>(
        b.n_huge, b.huge_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, loc_sig_pk16, g.part.ptr, lut, d_gains,
        d_bnd, monster_deg);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (n_chunks > 0 && b.n_huge > 0) {
    ScratchBuf<int64_t> d_partial_gain;
    ScratchBuf<int> d_partial_bnd;
    if (!d_partial_gain.ensure((size_t)b.n_huge, st) ||
        !d_partial_bnd.ensure((size_t)b.n_huge, st) ||
        cudaMemsetAsync(d_partial_gain.ptr, 0, (size_t)b.n_huge * sizeof(int64_t), st) !=
            cudaSuccess ||
        cudaMemsetAsync(d_partial_bnd.ptr, 0, (size_t)b.n_huge * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_jet_eval_gains_chunk<kPfanout, kUsePk16><<<n_chunks, kEvalWarpThreads, 0, st>>>(
        n_chunks, b.huge_ptr(), b.d_chunk_i.ptr, b.d_chunk_lo.ptr, b.d_chunk_hi.ptr, g.n_loc_nets,
        g.unit_net_w, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr,
        loc_sig_pk16, g.part.ptr, lut, d_partial_gain.ptr, d_partial_bnd.ptr);
    k_jet_store_monster<<<grid_for(b.n_huge), kBlockSize, 0, st>>>(
        b.n_huge, b.huge_ptr(), g.inc_ptr.ptr, monster_deg, d_partial_gain.ptr, d_partial_bnd.ptr,
        d_gains, d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool eval_gains_local(const gpu::DeviceDistGraph& g, cudaStream_t st, int loc, int p_q10,
                      const JetDegBuckets* opt_buckets, ScratchBuf<int>* out_gains,
                      ScratchBuf<uint8_t>* out_bnd, const uint8_t* opt_loc_sig_pk16 = nullptr) {
  if (!out_gains->ensure((size_t)loc, st) || !out_bnd->ensure((size_t)loc, st)) return false;
  if (loc <= 0) return true;
  JetDegBuckets tmp_buckets;
  const JetDegBuckets* b = opt_buckets;
  if (!b || !b->ready) {
    if (!build_jet_deg_buckets(st, loc, g.inc_ptr.ptr, &tmp_buckets)) return false;
    b = &tmp_buckets;
  }
  const bool use_pk16 = (opt_loc_sig_pk16 != nullptr && g.n_loc_nets > 0);
  if (p_q10 >= 1024 || (g.inc_loc_net.len == 0 && g.inc_data.len == 0)) {
    return use_pk16 ? launch_eval_gains<false, true>(g, st, *b, opt_loc_sig_pk16, PfLut9{},
                                                     out_gains->ptr, out_bnd->ptr)
                    : launch_eval_gains<false, false>(g, st, *b, nullptr, PfLut9{}, out_gains->ptr,
                                                      out_bnd->ptr);
  }
  PfLut9 lut = make_pf_lut(p_q10);
  return use_pk16 ? launch_eval_gains<true, true>(g, st, *b, opt_loc_sig_pk16, lut, out_gains->ptr,
                                                  out_bnd->ptr)
                  : launch_eval_gains<true, false>(g, st, *b, nullptr, lut, out_gains->ptr,
                                                   out_bnd->ptr);
}

// Owner-routed 2-way hub reduction. Requires g.has_hub_plan.
// Writes out_own_s01[2 * n_owned_hubs]. Optionally writes (s0, s1) into the hub and local sigma arrays.
bool reduce_hub_2way_sigs(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo,
                          int v_hi, int cap, bool scatter_back, ScratchBuf<int>* out_own_s01,
                          gpu::DevBuf<int>* opt_hub_sig0, gpu::DevBuf<int>* opt_hub_sig1,
                          uint32_t* opt_loc_sig_pk, uint8_t* opt_loc_sig_pk16 = nullptr,
                          bool compact_wire = false) {
  cudaStream_t st = dc.stream;
  int n_hubs = (int)g.hub_ids.len;
  if (!g.any_sharded_hubs) {
    out_own_s01->reset();
    if (scatter_back && opt_hub_sig0 && opt_hub_sig1) {
      if (!opt_hub_sig0->ensure(0) || !opt_hub_sig1->ensure(0)) return false;
    }
    return true;
  }

  ScratchBuf<int> d_loc_s0, d_loc_s1;
  if (n_hubs > 0) {
    if (!d_loc_s0.ensure((size_t)n_hubs, st) || !d_loc_s1.ensure((size_t)n_hubs, st) ||
        cudaMemsetAsync(d_loc_s0.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_loc_s1.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    int64_t tot_hp = (int64_t)g.hub_data.len;
    if (tot_hp > 0 && g.n > 0) {
      int n_tiles = (int)((tot_hp + kSigTilePins - 1) / kSigTilePins);
      int loc_n = v_hi - v_lo;
      if (loc_n >= 65536 && tot_hp >= 262144) {
        ScratchBuf<uint32_t> d_part_bits;
        int n_words = (loc_n + 31) >> 5;
        if (!d_part_bits.ensure((size_t)n_words, st)) return false;
        k_pack_part_bits<<<grid_for(loc_n), kBlockSize, 0, st>>>(loc_n, g.part.ptr, d_part_bits.ptr);
        k_accum_hub_sig_local_bits<<<n_tiles, kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, g.hub_ptr.ptr, g.hub_data.ptr, d_part_bits.ptr,
            d_loc_s0.ptr, d_loc_s1.ptr);
      } else {
        k_accum_hub_sig_local<<<n_tiles, kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr, d_loc_s0.ptr,
            d_loc_s1.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }

  if (dc.nranks <= 1) {
    if (n_hubs > 0) {
      if (!out_own_s01->ensure((size_t)n_hubs * 2, st)) return false;
      k_pack_hub_s01_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, g.hub_send_idx.ptr, d_loc_s0.ptr, d_loc_s1.ptr, out_own_s01->ptr);
      if (scatter_back && opt_hub_sig0 && opt_hub_sig1) {
        if (!opt_hub_sig0->ensure((size_t)n_hubs) || !opt_hub_sig1->ensure((size_t)n_hubs)) {
          return false;
        }
        k_unpack_hub_s01_and_pk<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, cap, g.hub_send_idx.ptr, g.hub_loc_net.ptr, out_own_s01->ptr,
            opt_hub_sig0->ptr, opt_hub_sig1->ptr, opt_loc_sig_pk, opt_loc_sig_pk16);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      out_own_s01->reset();
    }
    return true;
  }

  const bool use_sig_u8 = (compact_wire && opt_loc_sig_pk16 != nullptr &&
                           opt_loc_sig_pk == nullptr && cap <= 15);
  int n_own_h = g.n_owned_hubs;
  if (use_sig_u8) {
    int64_t tot_send = 0;
    for (int r = 0; r < dc.nranks; ++r) tot_send += g.hub_send_cnt[(size_t)r];
    gpu::DevBuf<uint8_t> d_send_u8(dc), d_recv_u8(dc);
    if (tot_send > 0) {
      if (!d_send_u8.ensure((size_t)tot_send)) return false;
      k_pack_hub_s01_send_u8<<<grid_for(tot_send), kBlockSize, 0, st>>>(
          (int)tot_send, cap, g.hub_send_idx.ptr, d_loc_s0.ptr, d_loc_s1.ptr, d_send_u8.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    {
      gpu::ScopedCommTag _ct("bisect_hub_sigs_fwd");
      if (!gpu::device_alltoallv_known(dc, d_send_u8, g.hub_send_cnt, g.hub_recv_cnt, d_recv_u8,
                                       &g.hub_fwd_2t_plan, 1)) {
        return false;
      }
    }
    int n_recv = (int)d_recv_u8.len;
    if (n_own_h > 0) {
      if (!out_own_s01->ensure((size_t)n_own_h * 2, st) ||
          cudaMemsetAsync(out_own_s01->ptr, 0, (size_t)n_own_h * 2 * sizeof(int), st) !=
              cudaSuccess) {
        return false;
      }
      if (n_recv > 0) {
        k_accum_own_hub_s01_u8<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, g.hub_recv_slot.ptr, d_recv_u8.ptr, out_own_s01->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      out_own_s01->reset();
    }
    if (scatter_back) {
      gpu::DevBuf<uint8_t> d_reply_u8(dc), d_back_u8(dc);
      if (n_recv > 0) {
        if (!d_reply_u8.ensure((size_t)n_recv)) return false;
        k_gather_own_hub_s01_u8<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, cap, g.hub_recv_slot.ptr, out_own_s01->ptr, d_reply_u8.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      {
        gpu::ScopedCommTag _ct("bisect_hub_sigs_rev");
        if (!gpu::device_alltoallv_known(dc, d_reply_u8, g.hub_recv_cnt, g.hub_send_cnt, d_back_u8,
                                         &g.hub_rev_2t_plan, 1)) {
          return false;
        }
      }
      if (opt_hub_sig0 && opt_hub_sig1) {
        if (!opt_hub_sig0->ensure((size_t)n_hubs) || !opt_hub_sig1->ensure((size_t)n_hubs)) {
          return false;
        }
        if (n_hubs > 0 && d_back_u8.len == (size_t)n_hubs) {
          k_unpack_hub_s01_and_pk_u8<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
              n_hubs, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_back_u8.ptr, opt_hub_sig0->ptr,
              opt_hub_sig1->ptr, opt_loc_sig_pk16);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  std::vector<int64_t> sc2((size_t)dc.nranks, 0), rc2((size_t)dc.nranks, 0);
  int64_t tot_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sc2[(size_t)r] = g.hub_send_cnt[(size_t)r] * 2;
    rc2[(size_t)r] = g.hub_recv_cnt[(size_t)r] * 2;
    tot_send += g.hub_send_cnt[(size_t)r];
  }

  gpu::DevBuf<int> d_send_s01(dc), d_recv_s01(dc);
  if (tot_send > 0) {
    if (!d_send_s01.ensure((size_t)tot_send * 2)) return false;
    k_pack_hub_s01_send<<<grid_for(tot_send), kBlockSize, 0, st>>>(
        (int)tot_send, g.hub_send_idx.ptr, d_loc_s0.ptr, d_loc_s1.ptr, d_send_s01.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  {
    gpu::ScopedCommTag _ct("bisect_hub_sigs_fwd");
    if (!gpu::device_alltoallv_known(dc, d_send_s01, sc2, rc2, d_recv_s01, &g.hub_fwd_2t_plan,
                                     2)) {
      return false;
    }
  }

  int n_recv = (int)(d_recv_s01.len / 2);
  if (n_own_h > 0) {
    if (!out_own_s01->ensure((size_t)n_own_h * 2, st) ||
        cudaMemsetAsync(out_own_s01->ptr, 0, (size_t)n_own_h * 2 * sizeof(int), st) !=
            cudaSuccess) {
      return false;
    }
    if (n_recv > 0) {
      k_accum_own_hub_s01<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, g.hub_recv_slot.ptr, d_recv_s01.ptr, out_own_s01->ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    out_own_s01->reset();
  }

  if (scatter_back) {
    gpu::DevBuf<int> d_reply_s01(dc), d_back_s01(dc);
    if (n_recv > 0) {
      if (!d_reply_s01.ensure((size_t)n_recv * 2)) return false;
      k_gather_own_hub_s01<<<grid_for(n_recv), kBlockSize, 0, st>>>(n_recv, g.hub_recv_slot.ptr,
                                                                    out_own_s01->ptr,
                                                                    d_reply_s01.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    {
      gpu::ScopedCommTag _ct("bisect_hub_sigs_rev");
      if (!gpu::device_alltoallv_known(dc, d_reply_s01, rc2, sc2, d_back_s01, &g.hub_rev_2t_plan,
                                       2)) {
        return false;
      }
    }
    if (opt_hub_sig0 && opt_hub_sig1) {
      if (!opt_hub_sig0->ensure((size_t)n_hubs) || !opt_hub_sig1->ensure((size_t)n_hubs)) {
        return false;
      }
      if (n_hubs > 0 && d_back_s01.len == (size_t)n_hubs * 2) {
        k_unpack_hub_s01_and_pk<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, cap, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_back_s01.ptr, opt_hub_sig0->ptr,
            opt_hub_sig1->ptr, opt_loc_sig_pk, opt_loc_sig_pk16);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  } else {
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }
  return true;
}

bool run_jet_wave(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int min_gain,
                  uint64_t round_seed, int p_q10, int bins, const JetDegBuckets* buckets,
                  const int* owned_ext, int* moved_out, ScratchBuf<uint8_t>* opt_pk16 = nullptr,
                  int* opt_pk16_bins = nullptr, gpu::detail::BisectSigCache* sig_cache = nullptr) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;
  StageSlot js = stage_slot(&StageAcc::jet_ms, &StageAcc::n_jet);
  StageClock jet_clk(js.ms, js.n);

  int req_bins = std::max(2, bins);
  if (opt_pk16 && opt_pk16_bins) {
    if (*opt_pk16_bins < req_bins) {
      if (!refresh_ghosts_impl(dc, g, req_bins, nullptr, owned_ext, nullptr, /*fill_ghosts=*/false,
                               opt_pk16, sig_cache)) {
        return false;
      }
      *opt_pk16_bins = req_bins;
    }
  } else if (!(g->has_ghosts && g->ghost_bins >= req_bins)) {
    if (!refresh_ghosts_impl(dc, g, req_bins, nullptr, owned_ext)) return false;
  }
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_loc_active, d_act_cnt;
  ScratchBuf<uint8_t> d_bnd;
  const uint8_t* pk16_ptr = (opt_pk16 && opt_pk16_bins) ? opt_pk16->ptr : nullptr;
  if (!eval_gains_local(*g, st, loc, p_q10, buckets, &d_gains, &d_bnd, pk16_ptr) ||
      !d_loc_active.ensure((size_t)loc, st) || !d_act_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_act_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (!mark_local_cands(st, loc, min_gain, d_gains.ptr, d_bnd.ptr, d_loc_active.ptr,
                          d_act_cnt.ptr)) {
      return false;
    }
  }
  int loc_act_cnt = 0;
  if (cudaMemcpyAsync(&loc_act_cnt, d_act_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  int glob_act = loc_act_cnt;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&loc_act_cnt, &glob_act, 1, MPI_INT, MPI_SUM, dc.comm);
  }
  if (glob_act == 0) return true;

  // Sparse prio-free (or dense 4B gain) halo pull for active candidates.
  gpu::DevBuf<int64_t> d_cgp_ext(dc);
  const int64_t* cgp_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    {
      gpu::ScopedCommTag _ct("bisect_cgp_pull");
      if (!gpu::device_halo_pull_cgp(dc, g->vtx_halo, v_lo, round_seed, d_loc_active.ptr,
                                     d_gains.ptr, &d_cgp_ext)) {
        return false;
      }
    }
    cgp_ptr = d_cgp_ext.ptr;
    ghost_gid_ptr = g->vtx_halo.ghost_gid.ptr;
    n_ghost = g->vtx_halo.n_ghost;
  } else {
    if (!d_cgp_ext.ensure((size_t)loc) ||
        !scatter_loc_cand_gp(st, loc, v_lo, round_seed, d_loc_active.ptr, d_gains.ptr,
                             d_cgp_ext.ptr)) {
      return false;
    }
    cgp_ptr = d_cgp_ext.ptr;
  }

  // Parallel neighbor-conflict suppression over small owned nets + reverse halo OR
  int ext_len = loc + n_ghost;
  gpu::DevBuf<uint32_t> d_sup_ext(dc), d_loc_sup(dc);
  if (!d_sup_ext.ensure((size_t)ext_len) ||
      (ext_len > 0 &&
       cudaMemsetAsync(d_sup_ext.ptr, 0, (size_t)ext_len * sizeof(uint32_t), st) != cudaSuccess)) {
    return false;
  }
  int n_owned = (int)g->owned_ids.len;
  int crit_lim = (p_q10 < 1024) ? 3 : 2;
  if (n_owned > 0 && g->nnets > 0) {
    k_jet_suppress_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g->tau_net, crit_lim, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, g->owned_ptr.ptr,
        g->owned_data.ptr, owned_ext, g->owned_sig0.ptr, g->owned_sig1.ptr, cgp_ptr, d_sup_ext.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  const uint32_t* loc_sup_ptr = d_sup_ext.ptr;
  if (dc.nranks > 1) {
    {
      gpu::ScopedCommTag _ct("bisect_sup_push");
      if (!gpu::device_halo_push_bool_or(dc, g->vtx_halo, d_sup_ext, &d_loc_sup)) return false;
    }
    loc_sup_ptr = d_loc_sup.ptr;
  }

  // Flip surviving non-suppressed local movers in-place on g->part [loc]
  ScratchBuf<int> d_moved;
  if (!d_moved.ensure(1, st) || cudaMemsetAsync(d_moved.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_apply_wave_flips<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_loc_active.ptr, loc_sup_ptr,
                                                             g->part.ptr, d_moved.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, d_moved.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  int glob_moved = loc_moved;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  }
  if (glob_moved > 0) {
    g->has_ghosts = false;
    g->ghost_bins = 0;
    if (opt_pk16_bins) *opt_pk16_bins = 0;
  }
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool refresh_ghosts_impl(const DeviceComm& dc, DeviceDistGraph* g, int bins, int64_t* opt_cut_out,
                         const int* owned_ext, ScratchBuf<uint32_t>* opt_loc_sig_pk,
                         bool fill_ghosts, ScratchBuf<uint8_t>* opt_loc_sig_pk16,
                         gpu::detail::BisectSigCache* sig_cache) {
  StageSlot rs = stage_slot(&StageAcc::refresh_ms, &StageAcc::n_refresh);
  StageClock refresh_clk(rs.ms, rs.n);
  if (!g) return false;
  if (!gpu::device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;
  int cap = std::max(2, bins);
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  g->loc = loc;

  gpu::DevBuf<int> d_part_ext(dc);
  gpu::DeviceVertexHalo tmp_halo;
  const int* part_ext_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (!pull_part_ext(dc, *g, v_lo, v_hi, loc, &d_part_ext, &tmp_halo, &part_ext_ptr, &ghost_gid_ptr,
                     &n_ghost)) {
    return false;
  }

  int n_owned = (int)g->owned_ids.len;
  int64_t tot_owned = (int64_t)g->owned_data.len;
  if (!g->owned_sig0.ensure((size_t)n_owned) || !g->owned_sig1.ensure((size_t)n_owned) ||
      cudaMemsetAsync(g->owned_sig0.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(g->owned_sig1.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (n_owned > 0 && tot_owned > 0 && g->n > 0) {
    SortedI32Buckets ghost_bkt;
    if (!owned_ext) {
      if (!build_sorted_i32_buckets(st, n_ghost, g->n, ghost_gid_ptr, &ghost_bkt)) return false;
    }
    int n_tiles = (int)((tot_owned + kSigTilePins - 1) / kSigTilePins);
    int n_ext = loc + ((dc.nranks > 1) ? n_ghost : 0);
    if (n_ext > 0 && part_ext_ptr) {
      int n_words = (n_ext + 31) >> 5;
      ScratchBuf<uint32_t> d_part_ext_bits;
      if (!d_part_ext_bits.ensure((size_t)n_words, st)) return false;
      k_pack_part_bits<<<grid_for(n_ext), kBlockSize, 0, st>>>(n_ext, part_ext_ptr,
                                                               d_part_ext_bits.ptr);
      k_count_owned_sig_pins<true><<<n_tiles, kBlockSize, 0, st>>>(
          tot_owned, n_owned, g->n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, ghost_bkt.ptr(),
          ghost_bkt.bkt_num, ghost_bkt.shift, g->owned_ptr.ptr, g->owned_data.ptr, owned_ext,
          nullptr, d_part_ext_bits.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr);
    } else {
      k_count_owned_sig_pins<false><<<n_tiles, kBlockSize, 0, st>>>(
          tot_owned, n_owned, g->n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, ghost_bkt.ptr(),
          ghost_bkt.bkt_num, ghost_bkt.shift, g->owned_ptr.ptr, g->owned_data.ptr, owned_ext,
          part_ext_ptr, nullptr, g->owned_sig0.ptr, g->owned_sig1.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int n_loc_nets = g->n_loc_nets;
  const bool use_pk16 = (!opt_loc_sig_pk && cap <= 15);
  const int want_cache_state = use_pk16 ? 1 : 2;
  const bool persist_dst = use_pk16 ? (opt_loc_sig_pk16 != nullptr) : (opt_loc_sig_pk != nullptr);
  const bool use_dirty =
      (dc.nranks > 1 && sig_cache != nullptr && persist_dst &&
       sig_cache->cache_state == want_cache_state && sig_cache->cache_cap == cap &&
       sig_cache->cache_nranks == dc.nranks);

  ScratchBuf<uint32_t> local_sig_pk_buf;
  ScratchBuf<uint8_t> local_sig_pk16_buf;
  ScratchBuf<uint32_t>& d_loc_sig_pk = opt_loc_sig_pk ? *opt_loc_sig_pk : local_sig_pk_buf;
  ScratchBuf<uint8_t>& d_loc_sig_pk16 = opt_loc_sig_pk16 ? *opt_loc_sig_pk16 : local_sig_pk16_buf;
  if (n_loc_nets > 0) {
    if (use_pk16) {
      if (!d_loc_sig_pk16.ensure((size_t)n_loc_nets, st)) return false;
      if (!use_dirty &&
          cudaMemsetAsync(d_loc_sig_pk16.ptr, 0, (size_t)n_loc_nets * sizeof(uint8_t), st) !=
              cudaSuccess) {
        return false;
      }
      if (n_owned > 0) {
        k_pack_owned_loc_sigs16<<<grid_for(n_owned), kBlockSize, 0, st>>>(
            n_owned, cap, g->owned_loc_net.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
            d_loc_sig_pk16.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      if (!d_loc_sig_pk.ensure((size_t)n_loc_nets, st)) return false;
      if (!use_dirty &&
          cudaMemsetAsync(d_loc_sig_pk.ptr, 0, (size_t)n_loc_nets * sizeof(uint32_t), st) !=
              cudaSuccess) {
        return false;
      }
      if (n_owned > 0) {
        k_pack_owned_loc_sigs<<<grid_for(n_owned), kBlockSize, 0, st>>>(
            n_owned, cap, g->owned_loc_net.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
            d_loc_sig_pk.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  } else {
    if (opt_loc_sig_pk) opt_loc_sig_pk->reset();
    if (opt_loc_sig_pk16) opt_loc_sig_pk16->reset();
  }

  // Push boundary owned nets with the precomputed alltoallv plan (or dirty-only delta when primed).
  if (dc.nranks > 1) {
    int n_send = (int)g->net_send_owned_idx.len;
    if (use_pk16) {
      if (use_dirty) {
        std::vector<int64_t> dirty_sc((size_t)dc.nranks, 0), dirty_rc;
        gpu::DevBuf<int> d_dirty_send(dc), d_dirty_recv(dc);
        if (n_send > 0) {
          ScratchBuf<int> d_dcnt, d_dcur;
          if (!d_dcnt.ensure((size_t)dc.nranks, st) ||
              cudaMemsetAsync(d_dcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
              !sig_cache->d_dirty_flag.ensure((size_t)n_send, st)) {
            return false;
          }
          k_bisect_u8_dirty_count<<<grid_for(n_send), kBlockSize, 0, st>>>(
              n_send, dc.nranks, cap, sig_cache->d_orig_sdisp.ptr, g->net_send_owned_idx.ptr,
              g->owned_sig0.ptr, g->owned_sig1.ptr, sig_cache->d_prev_send_u8.ptr,
              sig_cache->d_dirty_flag.ptr, d_dcnt.ptr);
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
            if (!d_dcur.upload(h_ddisp, st) || !d_dirty_send.ensure((size_t)tot_dirty)) {
              return false;
            }
            k_bisect_u8_dirty_pack<<<grid_for(n_send), kBlockSize, 0, st>>>(
                n_send, dc.nranks, cap, sig_cache->d_orig_sdisp.ptr, g->net_send_owned_idx.ptr,
                g->owned_sig0.ptr, g->owned_sig1.ptr, sig_cache->d_dirty_flag.ptr, d_dcur.ptr,
                sig_cache->d_prev_send_u8.ptr, d_dirty_send.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;
          }
        }
        {
          gpu::ScopedCommTag _ct("bisect_net_sigs_u8_dirty");
          if (!gpu::device_alltoallv(dc, d_dirty_send, dirty_sc, d_dirty_recv, dirty_rc)) {
            return false;
          }
        }
        int64_t tot_rdirty = 0;
        std::vector<int64_t> h_drdisp((size_t)dc.nranks + 1, 0);
        for (int r = 0; r < dc.nranks; ++r) {
          h_drdisp[(size_t)r] = tot_rdirty;
          tot_rdirty += dirty_rc[(size_t)r];
        }
        h_drdisp[(size_t)dc.nranks] = tot_rdirty;
        if (tot_rdirty > 0 && n_loc_nets > 0 && g->net_recv_loc_idx.len > 0) {
          ScratchBuf<int64_t> d_drdisp;
          if (!d_drdisp.upload(h_drdisp, st)) return false;
          k_bisect_u8_dirty_scatter<<<grid_for(tot_rdirty), kBlockSize, 0, st>>>(
              (int)tot_rdirty, dc.nranks, d_drdisp.ptr, sig_cache->d_orig_rdisp.ptr,
              g->net_recv_loc_idx.ptr, d_dirty_recv.ptr, d_loc_sig_pk16.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      } else {
        gpu::DevBuf<uint8_t> d_send_u8(dc), d_recv_u8(dc);
        if (n_send > 0) {
          if (!d_send_u8.ensure((size_t)n_send)) return false;
          k_pack_boundary_owned_sigs8<<<grid_for(n_send), kBlockSize, 0, st>>>(
              n_send, cap, g->net_send_owned_idx.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
              d_send_u8.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        {
          gpu::ScopedCommTag _ct("bisect_net_sigs_u8");
          if (!gpu::device_alltoallv_known(dc, d_send_u8, g->net_send_cnt, g->net_recv_cnt,
                                           d_recv_u8, &g->net_fwd_2t_plan)) {
            return false;
          }
        }
        int n_recv = (int)d_recv_u8.len;
        if (n_recv > 0 && n_loc_nets > 0 && g->net_recv_loc_idx.len == (size_t)n_recv) {
          k_scatter_boundary_loc_sigs8_u8<<<grid_for(n_recv), kBlockSize, 0, st>>>(
              n_recv, g->net_recv_loc_idx.ptr, d_recv_u8.ptr, d_loc_sig_pk16.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (sig_cache && persist_dst && sig_cache->cache_state != -1) {
          int loc_ok = 1;
          for (int r = 0; r < dc.nranks; ++r) {
            if (g->net_send_cnt[(size_t)r] >= (1LL << 24)) loc_ok = 0;
          }
          int loc_v[2] = {loc_ok, -n_send};
          int glob_v[2] = {loc_ok, -n_send};
          {
            gpu::ScopedMpiCtrlProf _mp(dc);
            MPI_Allreduce(loc_v, glob_v, 2, MPI_INT, MPI_MIN, dc.comm);
          }
          if (glob_v[0] && -glob_v[1] >= 4096) {
            std::vector<int64_t> hs((size_t)dc.nranks + 1, 0), hr((size_t)dc.nranks + 1, 0);
            for (int r = 0; r < dc.nranks; ++r) {
              hs[(size_t)r + 1] = hs[(size_t)r] + g->net_send_cnt[(size_t)r];
              hr[(size_t)r + 1] = hr[(size_t)r] + g->net_recv_cnt[(size_t)r];
            }
            if (!sig_cache->d_orig_sdisp.upload(hs, st) ||
                !sig_cache->d_orig_rdisp.upload(hr, st) ||
                !sig_cache->d_prev_send_u8.ensure((size_t)n_send, st) ||
                (n_send > 0 && cudaMemcpyAsync(sig_cache->d_prev_send_u8.ptr, d_send_u8.ptr,
                                               (size_t)n_send, cudaMemcpyDeviceToDevice, st) !=
                                   cudaSuccess)) {
              return false;
            }
            sig_cache->cache_state = 1;
            sig_cache->cache_cap = cap;
            sig_cache->cache_n_send = n_send;
            sig_cache->cache_n_loc = n_loc_nets;
            sig_cache->cache_nranks = dc.nranks;
            sig_cache->cache_dst_ptr = d_loc_sig_pk16.ptr;
          } else {
            sig_cache->cache_state = -1;
          }
        }
      }
    } else {
      if (use_dirty) {
        std::vector<int64_t> dirty_sc((size_t)dc.nranks, 0), dirty_rc;
        gpu::DevBuf<int64_t> d_dirty_send(dc), d_dirty_recv(dc);
        if (n_send > 0) {
          ScratchBuf<int> d_dcnt, d_dcur;
          if (!d_dcnt.ensure((size_t)dc.nranks, st) ||
              cudaMemsetAsync(d_dcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
              !sig_cache->d_dirty_flag.ensure((size_t)n_send, st)) {
            return false;
          }
          k_bisect_i32_dirty_count<<<grid_for(n_send), kBlockSize, 0, st>>>(
              n_send, dc.nranks, cap, sig_cache->d_orig_sdisp.ptr, g->net_send_owned_idx.ptr,
              g->owned_sig0.ptr, g->owned_sig1.ptr, sig_cache->d_prev_send_i32.ptr,
              sig_cache->d_dirty_flag.ptr, d_dcnt.ptr);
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
            if (!d_dcur.upload(h_ddisp, st) || !d_dirty_send.ensure((size_t)tot_dirty)) {
              return false;
            }
            k_bisect_i32_dirty_pack<<<grid_for(n_send), kBlockSize, 0, st>>>(
                n_send, dc.nranks, cap, sig_cache->d_orig_sdisp.ptr, g->net_send_owned_idx.ptr,
                g->owned_sig0.ptr, g->owned_sig1.ptr, sig_cache->d_dirty_flag.ptr, d_dcur.ptr,
                sig_cache->d_prev_send_i32.ptr, d_dirty_send.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;
          }
        }
        {
          gpu::ScopedCommTag _ct("bisect_net_sigs_i32_dirty");
          if (!gpu::device_alltoallv(dc, d_dirty_send, dirty_sc, d_dirty_recv, dirty_rc)) {
            return false;
          }
        }
        int64_t tot_rdirty = 0;
        std::vector<int64_t> h_drdisp((size_t)dc.nranks + 1, 0);
        for (int r = 0; r < dc.nranks; ++r) {
          h_drdisp[(size_t)r] = tot_rdirty;
          tot_rdirty += dirty_rc[(size_t)r];
        }
        h_drdisp[(size_t)dc.nranks] = tot_rdirty;
        if (tot_rdirty > 0 && n_loc_nets > 0 && g->net_recv_loc_idx.len > 0) {
          ScratchBuf<int64_t> d_drdisp;
          if (!d_drdisp.upload(h_drdisp, st)) return false;
          k_bisect_i32_dirty_scatter<<<grid_for(tot_rdirty), kBlockSize, 0, st>>>(
              (int)tot_rdirty, dc.nranks, d_drdisp.ptr, sig_cache->d_orig_rdisp.ptr,
              g->net_recv_loc_idx.ptr, d_dirty_recv.ptr, d_loc_sig_pk.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      } else {
        gpu::DevBuf<int> d_send_pk(dc), d_recv_pk(dc);
        if (n_send > 0) {
          if (!d_send_pk.ensure((size_t)n_send)) return false;
          k_pack_boundary_owned_sigs<<<grid_for(n_send), kBlockSize, 0, st>>>(
              n_send, cap, g->net_send_owned_idx.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
              d_send_pk.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        {
          gpu::ScopedCommTag _ct("bisect_net_sigs_i32");
          if (!gpu::device_alltoallv_known(dc, d_send_pk, g->net_send_cnt, g->net_recv_cnt,
                                           d_recv_pk, &g->net_fwd_2t_plan)) {
            return false;
          }
        }
        int n_recv = (int)d_recv_pk.len;
        if (n_recv > 0 && n_loc_nets > 0 && g->net_recv_loc_idx.len == (size_t)n_recv) {
          k_scatter_boundary_loc_sigs<<<grid_for(n_recv), kBlockSize, 0, st>>>(
              n_recv, g->net_recv_loc_idx.ptr, d_recv_pk.ptr, d_loc_sig_pk.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (sig_cache && persist_dst && sig_cache->cache_state != -1) {
          int max_n_send = n_send;
          {
            gpu::ScopedMpiCtrlProf _mp(dc);
            MPI_Allreduce(&n_send, &max_n_send, 1, MPI_INT, MPI_MAX, dc.comm);
          }
          if (max_n_send >= 1024) {
            std::vector<int64_t> hs((size_t)dc.nranks + 1, 0), hr((size_t)dc.nranks + 1, 0);
            for (int r = 0; r < dc.nranks; ++r) {
              hs[(size_t)r + 1] = hs[(size_t)r] + g->net_send_cnt[(size_t)r];
              hr[(size_t)r + 1] = hr[(size_t)r] + g->net_recv_cnt[(size_t)r];
            }
            if (!sig_cache->d_orig_sdisp.upload(hs, st) ||
                !sig_cache->d_orig_rdisp.upload(hr, st) ||
                !sig_cache->d_prev_send_i32.ensure((size_t)n_send, st) ||
                (n_send > 0 &&
                 cudaMemcpyAsync(sig_cache->d_prev_send_i32.ptr, d_send_pk.ptr,
                                 (size_t)n_send * sizeof(int), cudaMemcpyDeviceToDevice, st) !=
                     cudaSuccess)) {
              return false;
            }
            sig_cache->cache_state = 2;
            sig_cache->cache_cap = cap;
            sig_cache->cache_n_send = n_send;
            sig_cache->cache_n_loc = n_loc_nets;
            sig_cache->cache_nranks = dc.nranks;
            sig_cache->cache_dst_ptr = d_loc_sig_pk.ptr;
          } else {
            sig_cache->cache_state = -1;
          }
        }
      }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  // Sparse owner-routed sharded hub reduction (only when any rank has sharded hubs)
  ScratchBuf<int> d_own_hub_s01;
  if (!reduce_hub_2way_sigs(dc, *g, v_lo, v_hi, cap, /*scatter_back=*/true, &d_own_hub_s01,
                            &g->hub_sig0, &g->hub_sig1,
                            (!use_pk16 && n_loc_nets > 0) ? d_loc_sig_pk.ptr : nullptr,
                            (use_pk16 && n_loc_nets > 0) ? d_loc_sig_pk16.ptr : nullptr,
                            /*compact_wire=*/!fill_ghosts)) {
    return false;
  }

  if (opt_cut_out) {
    gpu::DevBuf<int64_t> d_cut(dc);
    if (!d_cut.ensure(1) || cudaMemsetAsync(d_cut.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (n_owned > 0) {
      k_sum_cut_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g->unit_net_w, g->owned_w.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
          reinterpret_cast<unsigned long long*>(d_cut.ptr));
    }
    if (g->n_owned_hubs > 0 && d_own_hub_s01.len == (size_t)g->n_owned_hubs * 2) {
      k_sum_cut_owned_hubs<<<grid_for(g->n_owned_hubs), kBlockSize, 0, st>>>(
          g->n_owned_hubs, g->unit_net_w, g->owned_hub_w.ptr, d_own_hub_s01.ptr,
          reinterpret_cast<unsigned long long*>(d_cut.ptr));
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_cut)) return false;
    if (cudaMemcpyAsync(opt_cut_out, d_cut.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  if (fill_ghosts) {
    size_t inc_len = (g->inc_loc_net.len > 0) ? g->inc_loc_net.len : g->inc_data.len;
    if (inc_len > 0 && n_loc_nets > 0) {
      if (!g->g0_flat.ensure(inc_len) || !g->g1_flat.ensure(inc_len)) return false;
      if (use_pk16) {
        k_fill_ghost_slots16<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
            (int64_t)inc_len, n_loc_nets, g->inc_loc_net.ptr, d_loc_sig_pk16.ptr,
            g->g0_flat.ptr, g->g1_flat.ptr);
      } else {
        k_fill_ghost_slots<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
            (int64_t)inc_len, n_loc_nets, g->inc_loc_net.ptr, d_loc_sig_pk.ptr, g->g0_flat.ptr,
            g->g1_flat.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      g->g0_flat.reset();
      g->g1_flat.reset();
    }
    g->has_ghosts = true;
    g->ghost_bins = cap;
  } else {
    g->has_ghosts = false;
    g->ghost_bins = 0;
  }
  return true;
}

}  // namespace

namespace detail {

bool build_jet_deg_buckets(cudaStream_t st, int loc, const int64_t* inc_ptr, JetDegBuckets* out) {
  return build_jet_deg_buckets_impl(st, loc, inc_ptr, out);
}

bool sync_2way_loc_sigs(const DeviceComm& dc, DeviceDistGraph* g, int cap,
                        ScratchBuf<uint32_t>* out_loc_sig_pk, int64_t* opt_cut_out,
                        const int* owned_ext, bool fill_ghosts, BisectSigCache* sig_cache) {
  return refresh_ghosts_impl(dc, g, cap, opt_cut_out, owned_ext, out_loc_sig_pk, fill_ghosts,
                             nullptr, sig_cache);
}

bool build_owned_ext_scratch(const DeviceComm& dc, const DeviceDistGraph& g,
                             ScratchBuf<int>* d_owned_ext) {
  d_owned_ext->reset();
  if (dc.nranks <= 1 || !g.vtx_halo.ready || g.vtx_halo.n_ghost <= 0 || g.owned_data.len == 0) {
    return true;
  }
  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int64_t tot_pins = (int64_t)g.owned_data.len;
  SortedI32Buckets ghost_bkt;
  if (!build_sorted_i32_buckets(st, g.vtx_halo.n_ghost, g.n, g.vtx_halo.ghost_gid.ptr,
                                &ghost_bkt) ||
      !d_owned_ext->ensure((size_t)tot_pins, st)) {
    return false;
  }
  k_build_owned_ext<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
      tot_pins, g.n, v_lo, v_hi, loc, g.vtx_halo.ghost_gid.ptr, g.vtx_halo.n_ghost, ghost_bkt.ptr(),
      ghost_bkt.bkt_num, ghost_bkt.shift, g.owned_data.ptr, d_owned_ext->ptr);
  return cudaGetLastError() == cudaSuccess;
}

bool pull_part_ext(const DeviceComm& dc, const DeviceDistGraph& g, int v_lo, int v_hi, int loc,
                   DevBuf<int>* d_part_ext, DeviceVertexHalo* tmp_halo, const int** out_part_ptr,
                   const int** out_ghost_gid, int* out_n_ghost) {
  if (dc.nranks <= 1) {
    *out_part_ptr = g.part.ptr;
    *out_ghost_gid = nullptr;
    *out_n_ghost = 0;
    return true;
  }
  const DeviceVertexHalo* halo = &g.vtx_halo;
  if (!halo->ready) {
    if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, g.owned_data.ptr,
                           (int64_t)g.owned_data.len, tmp_halo)) {
      return false;
    }
    halo = tmp_halo;
  }
  {
    gpu::ScopedCommTag _ct("bisect_part_pull");
    if (!device_halo_pull_u8_i32(dc, *halo, g.part, d_part_ext)) return false;
  }
  *out_part_ptr = d_part_ext->ptr;
  *out_ghost_gid = halo->ghost_gid.ptr;
  *out_n_ghost = halo->n_ghost;
  return true;
}

bool mark_local_cands(cudaStream_t st, int loc, int min_gain, const int* gains, const uint8_t* bnd,
                      int* loc_active, int* act_cnt) {
  if (loc <= 0) return true;
  k_mark_local_cands<<<grid_for(loc), kBlockSize, 0, st>>>(loc, min_gain, gains, bnd, loc_active,
                                                           act_cnt);
  return cudaGetLastError() == cudaSuccess;
}

bool scatter_loc_cand_gp(cudaStream_t st, int loc, int v_lo, uint64_t round_seed,
                         const int* loc_active, const int* gains, int64_t* loc_cgp) {
  if (loc <= 0) return true;
  k_scatter_loc_cand_gp<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, round_seed, loc_active,
                                                              gains, loc_cgp);
  return cudaGetLastError() == cudaSuccess;
}

bool apply_bucket_prefix_rebal(const DeviceComm& dc, DeviceDistGraph* g, int v_lo, int loc,
                               int64_t excess_w, const unsigned long long* d_loc_bw,
                               const int* d_bucket, const int* d_gains, const int* d_targets_opt,
                               int* moved_out, bool use_ratio_key) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;

  unsigned long long loc_bw[64] = {};
  if (cudaMemcpyAsync(loc_bw, d_loc_bw, 64 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  long long loc_bw_ll[64], glob_bw[64];
  for (int b = 0; b < 64; ++b) loc_bw_ll[b] = (long long)loc_bw[b];
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(loc_bw_ll, glob_bw, 64, MPI_LONG_LONG, MPI_SUM, dc.comm);
  } else {
    std::copy(loc_bw_ll, loc_bw_ll + 64, glob_bw);
  }

  int64_t pref = 0, before_w = 0;
  int cutoff_b = 63;
  bool found = false;
  for (int b = 0; b < 64; ++b) {
    if (pref + glob_bw[b] >= excess_w) {
      before_w = pref;
      cutoff_b = b;
      found = true;
      break;
    }
    pref += glob_bw[b];
  }
  if (!found && pref == 0) return true;  // zero candidates available

  int64_t crit_need = found ? std::max<int64_t>(0, excess_w - before_w) : 0;
  long long my_crit_w = loc_bw_ll[cutoff_b];
  long long crit_off = 0;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Exscan(&my_crit_w, &crit_off, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
  }
  if (dc.rank == 0) crit_off = 0;
  int64_t crit_budget = std::max<int64_t>(0, crit_need - (int64_t)crit_off);

  ScratchBuf<int> d_moved_cnt, d_crit_cnt;
  if (!d_moved_cnt.ensure(1, st) || !d_crit_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_moved_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(d_crit_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    int strict_cut = found ? cutoff_b : 64;
    k_rebal_flip_strict<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, strict_cut, d_bucket, d_targets_opt, g->part.ptr, d_moved_cnt.ptr, d_crit_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int n_crit = 0;
  if (cudaMemcpyAsync(&n_crit, d_crit_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  if (found && n_crit > 0 && crit_budget > 0) {
    ScratchBuf<int> d_cur, d_vals, d_svals, d_crit_w;
    ScratchBuf<uint64_t> d_keys, d_skeys;
    ScratchBuf<int64_t> d_w_pref;
    if (!d_cur.ensure(1, st) || cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_keys.ensure((size_t)n_crit, st) || !d_vals.ensure((size_t)n_crit, st) ||
        !d_crit_w.ensure((size_t)n_crit, st)) {
      return false;
    }
    k_rebal_pack_crit<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, cutoff_b, d_bucket, d_gains, use_ratio_key ? g->vw.ptr : nullptr, d_cur.ptr,
        d_keys.ptr, d_vals.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_crit, d_keys.ptr, &d_skeys, d_vals.ptr, &d_svals)) {
      return false;
    }
    k_rebal_gather_crit_w<<<grid_for(n_crit), kBlockSize, 0, st>>>(n_crit, d_svals.ptr, g->vw.ptr,
                                                                   d_crit_w.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_crit_w.ptr, n_crit, &d_w_pref, nullptr)) {
      return false;
    }
    k_rebal_apply_crit<<<grid_for(n_crit), kBlockSize, 0, st>>>(
        n_crit, crit_budget, d_svals.ptr, d_w_pref.ptr, d_targets_opt, g->part.ptr,
        d_moved_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, d_moved_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;

  int glob_moved = loc_moved;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  }
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool select_bucket_prefix_step_pk16(const DeviceComm& dc, DeviceDistGraph* g, int over_p,
                                    int64_t excess_w, bool gggp_mode, bool fallback_all,
                                    const JetDegBuckets* buckets, int* moved_out,
                                    const uint8_t* opt_pk16_ptr) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_bucket;
  ScratchBuf<uint8_t> d_bnd;
  ScratchBuf<unsigned long long> d_loc_bw;
  if (!eval_gains_local(*g, st, loc, 1024, buckets, &d_gains, &d_bnd, opt_pk16_ptr) ||
      !d_bucket.ensure((size_t)loc, st) || !d_loc_bw.ensure(64, st) ||
      cudaMemsetAsync(d_loc_bw.ptr, 0, 64 * sizeof(unsigned long long), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (gggp_mode) {
      k_gggp_tag_frontier<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, fallback_all, g->part.ptr, d_bnd.ptr, d_gains.ptr, g->vw.ptr, d_loc_bw.ptr,
          d_bucket.ptr);
    } else {
      k_rebal_hist_and_tag<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, over_p, g->part.ptr, g->vw.ptr, d_gains.ptr, d_loc_bw.ptr, d_bucket.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  return apply_bucket_prefix_rebal(dc, g, v_lo, loc, excess_w, d_loc_bw.ptr, d_bucket.ptr,
                                   d_gains.ptr, nullptr, moved_out, !gggp_mode);
}

bool select_bucket_prefix_step(const DeviceComm& dc, DeviceDistGraph* g, int over_p,
                               int64_t excess_w, bool gggp_mode, bool fallback_all,
                               const JetDegBuckets* buckets, int* moved_out) {
  return select_bucket_prefix_step_pk16(dc, g, over_p, excess_w, gggp_mode, fallback_all, buckets,
                                        moved_out, nullptr);
}

}  // namespace detail

bool device_part_weights(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* w0_out,
                         int64_t* w1_out) {
  detail::StageSlot ws = detail::stage_slot(&detail::StageAcc::weights_ms, &detail::StageAcc::n_weights);
  detail::StageClock weights_clk(ws.ms, ws.n);
  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  DevBuf<int64_t> d_pw(dc);
  if (!d_pw.ensure(2) || cudaMemsetAsync(d_pw.ptr, 0, 2 * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_part_weights<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, g.vw.ptr, g.part.ptr, reinterpret_cast<unsigned long long*>(d_pw.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_allreduce_sum(dc, d_pw)) return false;
  int64_t pw[2] = {0, 0};
  if (cudaMemcpyAsync(pw, d_pw.ptr, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (w0_out) *w0_out = pw[0];
  if (w1_out) *w1_out = pw[1];
  return true;
}

bool device_cut_connectivity(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* cut_out) {
  cudaStream_t st = dc.stream;
  if (g.nnets <= 0) {
    if (cut_out) *cut_out = 0;
    return true;
  }
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  DevBuf<int> d_part_ext(dc);
  DeviceVertexHalo tmp_halo;
  const int* part_ext_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (!pull_part_ext(dc, g, v_lo, v_hi, loc, &d_part_ext, &tmp_halo, &part_ext_ptr, &ghost_gid_ptr,
                     &n_ghost)) {
    return false;
  }

  DevBuf<int64_t> d_cut(dc);
  if (!d_cut.ensure(1) || cudaMemsetAsync(d_cut.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }

  int n_owned = (int)g.owned_ids.len;
  int64_t tot_owned = (int64_t)g.owned_data.len;
  if (n_owned > 0 && tot_owned > 0 && g.n > 0) {
    ScratchBuf<int> d_sig0, d_sig1;
    if (!d_sig0.ensure((size_t)n_owned, st) || !d_sig1.ensure((size_t)n_owned, st) ||
        cudaMemsetAsync(d_sig0.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_sig1.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    SortedI32Buckets ghost_bkt;
    if (!build_sorted_i32_buckets(st, n_ghost, g.n, ghost_gid_ptr, &ghost_bkt)) return false;
    int n_tiles = (int)((tot_owned + kSigTilePins - 1) / kSigTilePins);
    int n_ext = loc + ((dc.nranks > 1) ? n_ghost : 0);
    if (n_ext > 0 && part_ext_ptr) {
      int n_words = (n_ext + 31) >> 5;
      ScratchBuf<uint32_t> d_part_ext_bits;
      if (!d_part_ext_bits.ensure((size_t)n_words, st)) return false;
      k_pack_part_bits<<<grid_for(n_ext), kBlockSize, 0, st>>>(n_ext, part_ext_ptr,
                                                               d_part_ext_bits.ptr);
      k_count_owned_sig_pins<true><<<n_tiles, kBlockSize, 0, st>>>(
          tot_owned, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, ghost_bkt.ptr(),
          ghost_bkt.bkt_num, ghost_bkt.shift, g.owned_ptr.ptr, g.owned_data.ptr, nullptr, nullptr,
          d_part_ext_bits.ptr, d_sig0.ptr, d_sig1.ptr);
    } else {
      k_count_owned_sig_pins<false><<<n_tiles, kBlockSize, 0, st>>>(
          tot_owned, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, ghost_bkt.ptr(),
          ghost_bkt.bkt_num, ghost_bkt.shift, g.owned_ptr.ptr, g.owned_data.ptr, nullptr,
          part_ext_ptr, nullptr, d_sig0.ptr, d_sig1.ptr);
    }
    k_sum_cut_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.unit_net_w, g.owned_w.ptr, d_sig0.ptr, d_sig1.ptr,
        reinterpret_cast<unsigned long long*>(d_cut.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  if (g.has_hub_plan) {
    ScratchBuf<int> d_own_s01;
    if (!reduce_hub_2way_sigs(dc, g, v_lo, v_hi, kDefaultGhostBins, /*scatter_back=*/false,
                              &d_own_s01, nullptr, nullptr, nullptr)) {
      return false;
    }
    if (g.n_owned_hubs > 0 && d_own_s01.len == (size_t)g.n_owned_hubs * 2) {
      k_sum_cut_owned_hubs<<<grid_for(g.n_owned_hubs), kBlockSize, 0, st>>>(
          g.n_owned_hubs, g.unit_net_w, g.owned_hub_w.ptr, d_own_s01.ptr,
          reinterpret_cast<unsigned long long*>(d_cut.ptr));
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    // Fallback when called directly on a freshly uploaded const DeviceDistGraph without plans
    int n_hubs = (int)g.hub_ids.len;
    int loc_has_h = (n_hubs > 0 && g.hub_data.len > 0) ? 1 : 0;
    int any_h = loc_has_h;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
        return false;
      }
    }
    if (any_h) {
      ScratchBuf<int> d_loc_s0, d_loc_s1;
      if (n_hubs > 0) {
        if (!d_loc_s0.ensure((size_t)n_hubs, st) || !d_loc_s1.ensure((size_t)n_hubs, st) ||
            cudaMemsetAsync(d_loc_s0.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess ||
            cudaMemsetAsync(d_loc_s1.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess) {
          return false;
        }
        int64_t tot_hp = (int64_t)g.hub_data.len;
        if (tot_hp > 0 && g.n > 0) {
          int n_tiles = (int)((tot_hp + kSigTilePins - 1) / kSigTilePins);
          k_accum_hub_sig_local<<<n_tiles, kBlockSize, 0, st>>>(
              tot_hp, n_hubs, v_lo, v_hi, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr, d_loc_s0.ptr,
              d_loc_s1.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
      std::vector<int> h_ids, h_own, h_w, h_s0, h_s1;
      if (n_hubs > 0) {
        if (!g.hub_ids.download(h_ids) || !g.hub_owner.download(h_own) ||
            !d_loc_s0.download(h_s0) || !d_loc_s1.download(h_s1)) {
          return false;
        }
        if (!g.unit_net_w && !g.hub_w.download(h_w)) return false;
      }
      if (dc.nranks <= 1) {
        int64_t hc = 0;
        for (int i = 0; i < n_hubs; ++i) {
          if (h_s0[(size_t)i] > 0 && h_s1[(size_t)i] > 0) {
            hc += (g.unit_net_w || h_w.empty()) ? 1LL : (int64_t)std::max(1, h_w[(size_t)i]);
          }
        }
        if (hc > 0) {
          int64_t cur = 0;
          if (cudaMemcpy(&cur, d_cut.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
          }
          cur += hc;
          if (cudaMemcpy(d_cut.ptr, &cur, sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
          }
        }
      } else {
        std::vector<std::vector<int>> buckets((size_t)dc.nranks);
        for (int i = 0; i < n_hubs; ++i) {
          int o = h_own[(size_t)i];
          if (o < 0 || o >= dc.nranks) o = 0;
          auto& b = buckets[(size_t)o];
          b.push_back(h_ids[(size_t)i]);
          b.push_back((g.unit_net_w || h_w.empty()) ? 1 : std::max(1, h_w[(size_t)i]));
          b.push_back(h_s0[(size_t)i]);
          b.push_back(h_s1[(size_t)i]);
        }
        std::vector<int> sc((size_t)dc.nranks, 0), sdisp((size_t)dc.nranks, 0),
            rc((size_t)dc.nranks, 0), rdisp((size_t)dc.nranks, 0);
        int tot_s = 0;
        for (int r = 0; r < dc.nranks; ++r) {
          sdisp[(size_t)r] = tot_s;
          sc[(size_t)r] = (int)buckets[(size_t)r].size();
          tot_s += sc[(size_t)r];
        }
        std::vector<int> sbuf((size_t)tot_s);
        for (int r = 0; r < dc.nranks; ++r) {
          if (sc[(size_t)r] > 0) {
            std::copy(buckets[(size_t)r].begin(), buckets[(size_t)r].end(),
                      sbuf.begin() + sdisp[(size_t)r]);
          }
        }
        MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, dc.comm);
        int tot_r = 0;
        for (int r = 0; r < dc.nranks; ++r) {
          rdisp[(size_t)r] = tot_r;
          tot_r += rc[(size_t)r];
        }
        std::vector<int> rbuf((size_t)tot_r);
        MPI_Alltoallv(sbuf.data(), sc.data(), sdisp.data(), MPI_INT, rbuf.data(), rc.data(),
                      rdisp.data(), MPI_INT, dc.comm);
        struct HS { int w = 1, s0 = 0, s1 = 0; };
        std::vector<std::pair<int, HS>> entries;
        entries.reserve((size_t)(tot_r / 4));
        for (int i = 0; i < tot_r; i += 4) {
          entries.push_back({rbuf[(size_t)i], {rbuf[(size_t)i + 1], rbuf[(size_t)i + 2], rbuf[(size_t)i + 3]}});
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        int64_t hc = 0;
        for (size_t i = 0; i < entries.size();) {
          int e = entries[i].first, w = entries[i].second.w;
          int64_t s0 = 0, s1 = 0;
          while (i < entries.size() && entries[i].first == e) {
            s0 += entries[i].second.s0;
            s1 += entries[i].second.s1;
            ++i;
          }
          if (s0 > 0 && s1 > 0) hc += w;
        }
        if (hc > 0) {
          int64_t cur = 0;
          if (cudaStreamSynchronize(st) != cudaSuccess ||
              cudaMemcpy(&cur, d_cut.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
          }
          cur += hc;
          if (cudaMemcpy(d_cut.ptr, &cur, sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
          }
        }
      }
    }
  }
  if (!device_allreduce_sum(dc, d_cut)) return false;

  int64_t cut = 0;
  if (cudaMemcpyAsync(&cut, d_cut.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (cut_out) *cut_out = cut;
  return true;
}

bool device_refresh_ghosts(const DeviceComm& dc, DeviceDistGraph* g, int bins) {
  return refresh_ghosts_impl(dc, g, bins, nullptr);
}

bool rebalance_with_buckets(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                            const JetDegBuckets* buckets, const int* owned_ext, int* moved_out,
                            ScratchBuf<uint8_t>* opt_pk16 = nullptr,
                            int* opt_pk16_bins = nullptr,
                            detail::BisectSigCache* sig_cache = nullptr) {
  if (!g) return false;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;
  detail::StageSlot rbs = detail::stage_slot(&detail::StageAcc::rebal_ms, &detail::StageAcc::n_rebal);
  detail::StageClock rebal_clk(rbs.ms, rbs.n);

  int64_t w0 = 0, w1 = 0;
  if (!device_part_weights(dc, *g, &w0, &w1)) return false;
  int64_t tot = w0 + w1;
  double cap = (1.0 + params.eps) * (double)tot / 2.0;
  int over_p = -1;
  if ((double)w0 > cap + 1e-6)
    over_p = 0;
  else if ((double)w1 > cap + 1e-6)
    over_p = 1;
  if (over_p < 0) return true;

  if (opt_pk16 && opt_pk16_bins) {
    if (*opt_pk16_bins < kDefaultGhostBins) {
      if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, nullptr, owned_ext, nullptr,
                               /*fill_ghosts=*/false, opt_pk16, sig_cache)) {
        return false;
      }
      *opt_pk16_bins = kDefaultGhostBins;
    }
  } else if (!(g->has_ghosts && g->ghost_bins >= kDefaultGhostBins)) {
    if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, nullptr, owned_ext)) return false;
  }
  int64_t excess = std::max<int64_t>(1, ((over_p == 0) ? w0 : w1) - (int64_t)std::floor(cap));
  int local_mv = 0;
  const uint8_t* pk16_ptr = (opt_pk16 && opt_pk16_bins) ? opt_pk16->ptr : nullptr;
  if (!select_bucket_prefix_step_pk16(dc, g, over_p, excess, /*gggp_mode=*/false,
                                      /*fallback_all=*/false, buckets, &local_mv, pk16_ptr)) {
    return false;
  }
  if (local_mv > 0 && opt_pk16_bins) *opt_pk16_bins = 0;
  if (moved_out) *moved_out = local_mv;
  return true;
}

bool device_rebalance(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                      int* moved_out) {
  return rebalance_with_buckets(dc, g, params, nullptr, nullptr, moved_out);
}

bool device_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params) {
  if (!g) return false;
  if (g->n <= 1) return true;
  detail::StageScope stage_scope;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;

  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;

  ScratchBuf<uint8_t> d_pk16;
  detail::BisectSigCache sig_cache;
  int pk16_bins = 0;
  int64_t w0 = 0, w1 = 0, best_cut = 0;
  if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, &best_cut, d_owned_ext.ptr, nullptr,
                           /*fill_ghosts=*/false, &d_pk16, &sig_cache) ||
      !device_part_weights(dc, *g, &w0, &w1)) {
    return false;
  }
  pk16_bins = kDefaultGhostBins;
  int64_t cur_cut_known = best_cut;
  int64_t tot = w0 + w1;
  double cap = (1.0 + params.eps) * (double)tot / 2.0;
  bool best_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
  bool cur_bal = best_bal;
  bool part_is_best = true;

  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;
  JetDegBuckets deg_buckets;
  if (!build_jet_deg_buckets(st, loc, g->inc_ptr.ptr, &deg_buckets)) return false;

  DevBuf<int> d_best_part(dc);
  if (!d_best_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  int neg_floor =
      -std::max(1, (int)std::ceil(std::sqrt((double)std::max<int64_t>(1, best_cut)) * 0.25));
  int rounds = std::max(2, params.rounds);
  int stale = 0;
  int ran_rounds = 0;

  for (int r = 0; r < rounds; ++r) {
    ++ran_rounds;
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    int p_q10 = 1024;
    int ghost_bins = kDefaultGhostBins;
    if (params.pfanout && r < rounds - 1) {
      ghost_bins = 10;
      p_q10 = (r == 0) ? 512 : ((r == 1 && rounds >= 4) ? 768 : 1024);
    }

    int round_moved = 0, mv = 0;
    if (!run_jet_wave(dc, g, explore ? neg_floor : 1, params.seed ^ ((uint64_t)(r + 1) * 0x9e37ull),
                      p_q10, ghost_bins, &deg_buckets, d_owned_ext.ptr, &mv, &d_pk16,
                      &pk16_bins, &sig_cache)) {
      return false;
    }
    round_moved += mv;
    if (mv > 0 || !cur_bal) {
      int rmv = 0;
      if (!rebalance_with_buckets(dc, g, params, &deg_buckets, d_owned_ext.ptr, &rmv, &d_pk16,
                                  &pk16_bins, &sig_cache)) {
        return false;
      }
      round_moved += rmv;
    }

    for (int ab = 0; ab < 2; ++ab) {
      int am = 0;
      if (!run_jet_wave(dc, g, 1, params.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull), 1024,
                        kDefaultGhostBins, &deg_buckets, d_owned_ext.ptr, &am, &d_pk16,
                        &pk16_bins, &sig_cache)) {
        return false;
      }
      round_moved += am;
      if (am == 0) break;
      int rmv = 0;
      if (!rebalance_with_buckets(dc, g, params, &deg_buckets, d_owned_ext.ptr, &rmv, &d_pk16,
                                  &pk16_bins, &sig_cache)) {
        return false;
      }
      round_moved += rmv;
    }

    int64_t cur_cut = cur_cut_known;
    bool bal = cur_bal;
    if (round_moved > 0) {
      part_is_best = false;
      if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, &cur_cut, d_owned_ext.ptr, nullptr,
                               /*fill_ghosts=*/false, &d_pk16, &sig_cache) ||
          !device_part_weights(dc, *g, &w0, &w1)) {
        return false;
      }
      pk16_bins = kDefaultGhostBins;
      cur_cut_known = cur_cut;
      bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
      cur_bal = bal;
    }
    if ((bal && !best_bal) || (bal == best_bal && cur_cut < best_cut)) {
      best_bal = bal;
      best_cut = cur_cut;
      if (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      part_is_best = true;
      stale = 0;
    } else {
      if (!explore && cur_cut > best_cut && best_bal) {
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
        cur_bal = best_bal;
        cur_cut_known = best_cut;
        part_is_best = true;
        g->has_ghosts = false;
        g->ghost_bins = 0;
        pk16_bins = 0;
      }
      if (!explore || round_moved == 0) ++stale;
    }
    if (params.patience > 0 && stale >= params.patience) break;
  }

  if (!part_is_best) {
    if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    g->has_ghosts = false;
    g->ghost_bins = 0;
    pk16_bins = 0;
  }
  if (pk16_bins < kDefaultGhostBins) {
    if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, nullptr, d_owned_ext.ptr, nullptr,
                             /*fill_ghosts=*/false, &d_pk16, &sig_cache)) {
      return false;
    }
  }
  if (stage_scope.on) {
    const detail::StageAcc& a = stage_scope.acc;
    std::fprintf(stderr,
                 "[STAGE_JET] rank=%d n=%d nnets=%d loc=%d rounds=%d refresh=%.1f n_refresh=%d "
                 "jet=%.1f n_jet=%d rebal=%.1f n_rebal=%d weights=%.1f n_weights=%d\n",
                 detail::stage_world_rank(), g->n, g->nnets, loc, ran_rounds, a.refresh_ms,
                 a.n_refresh, a.jet_ms, a.n_jet, a.rebal_ms, a.n_rebal, a.weights_ms, a.n_weights);
    std::fflush(stderr);
  }
  return true;
}

}  // namespace gpu

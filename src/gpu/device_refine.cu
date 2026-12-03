#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_coarsest_gpu.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kEvalWarpsPerBlock = 8;
constexpr int kEvalWarpThreads = kEvalWarpsPerBlock * 32;
constexpr int kDefaultGhostBins = 2;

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

__device__ __forceinline__ int dev_bucket_for_loss(int loss) {
  if (loss <= 0) return 0;
  int b = 1;
  int th = 1;
  while (b < 63 && loss > th) {
    ++b;
    th = (th < (1 << 29)) ? (th * 2) : INT_MAX;
  }
  return b;
}

__device__ __forceinline__ int clamp_gain_i32(int64_t g) {
  if (g > 2000000000LL) return 2000000000;
  if (g < -2000000000LL) return -2000000000;
  return (int)g;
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

__device__ __forceinline__ void dev_warp_accum_bin_votes(int seg, bool is0, int stride,
                                                         int* __restrict__ dst0,
                                                         int* __restrict__ dst1) {
  uint32_t m0 = __ballot_sync(0xffffffffu, seg >= 0 && is0);
  uint32_t m1 = __ballot_sync(0xffffffffu, seg >= 0 && !is0);
  uint32_t peers = __match_any_sync(0xffffffffu, seg);
  int lane = threadIdx.x & 31;
  if (seg >= 0 && lane == (__ffs((int)peers) - 1)) {
    int c0 = __popc(peers & m0);
    int c1 = __popc(peers & m1);
    if (c0) atomicAdd(&dst0[seg * stride], c0);
    if (c1) atomicAdd(&dst1[seg * stride], c1);
  }
}

__global__ void k_build_owned_ext(int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                                  const int* __restrict__ ghost_gid, int n_ghost,
                                  const int* __restrict__ owned_data,
                                  int* __restrict__ owned_ext) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int v = owned_data[p];
  owned_ext[p] = (v >= 0 && v < n) ? dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost) : -1;
}

__global__ void k_count_owned_sig_pins(int64_t tot_pins, int n_owned, int n, int v_lo, int v_hi,
                                       int loc, const int* __restrict__ ghost_gid, int n_ghost,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       const int* __restrict__ owned_ext,
                                       const int* __restrict__ part_ext, int* __restrict__ sig0,
                                       int* __restrict__ sig1) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  int seg = -1, pv = 0;
  if (i >= 0) {
    int ev = -1;
    if (owned_ext) {
      ev = owned_ext[p];
    } else {
      int v = owned_data[p];
      if (v >= 0 && v < n) ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    }
    if (ev >= 0) {
      seg = i;
      pv = part_ext[ev];
    }
  }
  dev_warp_accum_bin_votes(seg, pv == 0, 1, sig0, sig1);
}

__global__ void k_sum_cut_owned(int n_owned, bool unit_net_w, const int* __restrict__ owned_w,
                                const int* __restrict__ sig0, const int* __restrict__ sig1,
                                unsigned long long* __restrict__ cut_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (sig0[i] > 0 && sig1[i] > 0) {
    int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
    if (w < 1) w = 1;
    atomicAdd(cut_out, (unsigned long long)(uint32_t)w);
  }
}

__global__ void k_accum_hub_sig_local(int64_t tot_pins, int n_hubs, int v_lo, int v_hi,
                                      const int64_t* __restrict__ hub_ptr,
                                      const int* __restrict__ hub_data,
                                      const int* __restrict__ part_loc, int* __restrict__ loc_s0,
                                      int* __restrict__ loc_s1) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  int seg = -1, pv = 0;
  if (hi >= 0) {
    int v = hub_data[p];
    if (v >= v_lo && v < v_hi) {
      seg = hi;
      pv = part_loc[v - v_lo];
    }
  }
  dev_warp_accum_bin_votes(seg, pv == 0, 1, loc_s0, loc_s1);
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
                                        uint32_t* __restrict__ loc_sig_pk) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  int s0 = recv_s01[k * 2 + 0];
  int s1 = recv_s01[k * 2 + 1];
  hub_sig0[hi] = s0;
  hub_sig1[hi] = s1;
  if (loc_sig_pk && hub_loc_net) {
    int le = hub_loc_net[hi];
    if (le >= 0) {
      int c0 = (s0 < 0) ? 0 : ((s0 > cap) ? cap : s0);
      int c1 = (s1 < 0) ? 0 : ((s1 > cap) ? cap : s1);
      loc_sig_pk[le] = ((uint32_t)c0 << 16) | (uint32_t)c1;
    }
  }
}

__global__ void k_sum_cut_owned_hubs(int n_own_h, bool unit_net_w,
                                     const int* __restrict__ owned_hub_w,
                                     const int* __restrict__ own_s01,
                                     unsigned long long* __restrict__ cut_out) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_own_h) return;
  if (own_s01[s * 2 + 0] > 0 && own_s01[s * 2 + 1] > 0) {
    int w = (unit_net_w || !owned_hub_w) ? 1 : owned_hub_w[s];
    if (w < 1) w = 1;
    atomicAdd(cut_out, (unsigned long long)(uint32_t)w);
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

// ---------- Adaptive Gain Evaluation Kernels (Thread / Warp / Block per Vertex) ----------

template <bool kPfanout>
__device__ __forceinline__ void dev_accum_slot_gain(
    int p, int n_loc_nets, bool unit_net_w, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, PfLut9 lut, int64_t j, int64_t& gain_acc, uint32_t& bnd_acc) {
  uint8_t s0 = g0[j], s1 = g1[j];
  if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1)) bnd_acc = 1u;
  if (s0 == 255 || s1 == 255) return;
  int le = inc_loc_net ? inc_loc_net[j] : -1;
  int64_t w = (unit_net_w || !loc_net_w || le < 0 || le >= n_loc_nets) ? 1LL : (int64_t)loc_net_w[le];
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

// Count local vertices per incident-degree bucket (<32, 32..511, >=512)
__global__ void k_count_deg_buckets(int loc, const int64_t* __restrict__ inc_ptr,
                                    int* __restrict__ g_cnt3) {
  __shared__ int sm[3];
  int tid = threadIdx.x;
  if (tid < 3) sm[tid] = 0;
  __syncthreads();
  int li = blockIdx.x * blockDim.x + tid;
  if (li < loc) {
    int64_t deg = inc_ptr[li + 1] - inc_ptr[li];
    int b = (deg >= 512) ? 2 : ((deg >= 32) ? 1 : 0);
    atomicAdd(&sm[b], 1);
  }
  __syncthreads();
  if (tid < 3 && sm[tid] > 0) atomicAdd(&g_cnt3[tid], sm[tid]);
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

template <bool kPfanout>
__global__ void k_jet_eval_gains_thread(
    int count, const int* __restrict__ v_list, int n_loc_nets, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const int* __restrict__ part_loc, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb; j < ne; ++j) {
    dev_accum_slot_gain<kPfanout>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0, g1, lut, j,
                                  gain, bnd);
  }
  out_gains[li] = clamp_gain_i32(gain);
  out_bnd[li] = (uint8_t)bnd;
}

template <bool kPfanout>
__global__ void k_jet_eval_gains_warp(int count, const int* __restrict__ v_list, int n_loc_nets,
                                      bool unit_net_w, const int64_t* __restrict__ inc_ptr,
                                      const int* __restrict__ inc_loc_net,
                                      const int* __restrict__ loc_net_w,
                                      const uint8_t* __restrict__ g0,
                                      const uint8_t* __restrict__ g1,
                                      const int* __restrict__ part_loc, PfLut9 lut,
                                      int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb + lane; j < ne; j += 32) {
    dev_accum_slot_gain<kPfanout>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0, g1, lut, j,
                                  gain, bnd);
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

template <bool kPfanout>
__global__ void k_jet_eval_gains_block(
    int count, const int* __restrict__ v_list, int n_loc_nets, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const int* __restrict__ part_loc, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int idx = blockIdx.x;
  if (idx >= count) return;
  int li = v_list ? v_list[idx] : idx;
  int p = part_loc[li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb + threadIdx.x; j < ne; j += blockDim.x) {
    dev_accum_slot_gain<kPfanout>(p, n_loc_nets, unit_net_w, inc_loc_net, loc_net_w, g0, g1, lut, j,
                                  gain, bnd);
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
  if (li >= loc) return;
  bool ok = (bnd[li] != 0) && (gains[li] >= min_gain);
  loc_active[li] = ok ? 1 : 0;
  if (ok) atomicAdd(active_cnt, 1);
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
    if ((int)(uint32_t)((uint64_t)cand_gp_ext[eu] >> 32) != INT_MIN) suppressed_ext[eu] = 1u;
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
  int b = dev_bucket_for_loss(-gains[li]);
  out_bucket[li] = b;
  int w = vw_loc[li];
  if (w < 1) w = 1;
  atomicAdd(&loc_bw[b], (unsigned long long)(uint32_t)w);
}

__global__ void k_rebal_flip_strict(int loc, int cutoff_b, const int* __restrict__ bucket,
                                    int* __restrict__ loc_part, int* __restrict__ moved_cnt,
                                    int* __restrict__ crit_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int b = bucket[li];
  if (b < 0) return;
  if (b < cutoff_b) {
    loc_part[li] ^= 1;
    atomicAdd(moved_cnt, 1);
  } else if (b == cutoff_b) {
    atomicAdd(crit_cnt, 1);
  }
}

__global__ void k_rebal_pack_crit(int loc, int v_lo, int cutoff_b, const int* __restrict__ bucket,
                                  const int* __restrict__ gains, int* __restrict__ cur,
                                  uint64_t* __restrict__ keys, int* __restrict__ vals) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || bucket[li] != cutoff_b) return;
  int pos = atomicAdd(cur, 1);
  int64_t loss = -(int64_t)gains[li];
  int64_t clamped = loss + 1000000000LL;
  uint32_t lkey = (clamped < 0) ? 0u : (clamped > 2000000000LL ? 2000000000u : (uint32_t)clamped);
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
                                   int* __restrict__ loc_part, int* __restrict__ moved_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_crit) return;
  if (w_pref_excl[i] < crit_budget) {
    loc_part[crit_li[i]] ^= 1;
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

// ---------- GPU Spectral / Fiedler & Harmonic Dipole Kernels ----------

__global__ void k_diff_init_deg_owned(int n_owned, int n, bool unit_net_w,
                                      const int* __restrict__ owned_w,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ owned_data,
                                      double* __restrict__ den) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (len < 2) return;
  int wi = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  double w = (wi > 1) ? (double)wi : 1.0;
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) atomicAdd(&den[u], w);
  }
}

__global__ void k_diff_init_deg_hubs(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                     const int* __restrict__ hub_w,
                                     const int* __restrict__ hub_size,
                                     const int64_t* __restrict__ hub_ptr,
                                     const int* __restrict__ hub_data, double* __restrict__ den) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (hi < 0) return;
  int u = hub_data[p];
  if (u < 0 || u >= n) return;
  int sz = hub_size ? hub_size[hi] : 2;
  if (sz < 2) return;
  int wi = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
  double w = (wi > 1) ? (double)wi : 1.0;
  atomicAdd(&den[u], w);
}

__global__ void k_diff_step_owned(int n_owned, int n, bool unit_net_w,
                                  const int* __restrict__ owned_w,
                                  const int64_t* __restrict__ owned_ptr,
                                  const int* __restrict__ owned_data, const double* __restrict__ x,
                                  double* __restrict__ num) {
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
    if (u >= 0 && u < n) atomicAdd(&num[u], scale * (sum - x[u]));
  }
}

__global__ void k_diff_hub_local_sums(int64_t tot_hp, int n_hubs, int n,
                                      const int64_t* __restrict__ hub_ptr,
                                      const int* __restrict__ hub_data,
                                      const double* __restrict__ x, double* __restrict__ loc_hsum) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (hi < 0) return;
  int u = hub_data[p];
  if (u >= 0 && u < n) atomicAdd(&loc_hsum[hi], x[u]);
}

__global__ void k_pack_hub_d64_send(int n, const int* __restrict__ send_idx,
                                    const double* __restrict__ loc_val, int64_t* __restrict__ out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out[k] = __double_as_longlong(loc_val[send_idx[k]]);
}

__global__ void k_accum_own_hub_d64(int n_recv, const int* __restrict__ recv_slot,
                                    const int64_t* __restrict__ recv_bits,
                                    double* __restrict__ own_sum) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s >= 0) atomicAdd(&own_sum[s], __longlong_as_double(recv_bits[k]));
}

__global__ void k_gather_own_hub_d64(int n_recv, const int* __restrict__ recv_slot,
                                     const double* __restrict__ own_sum,
                                     int64_t* __restrict__ reply_bits) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  reply_bits[k] = __double_as_longlong((s >= 0) ? own_sum[s] : 0.0);
}

__global__ void k_unpack_hub_d64(int n, const int* __restrict__ send_idx,
                                 const int64_t* __restrict__ recv_bits,
                                 double* __restrict__ out_val) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out_val[send_idx[k]] = __longlong_as_double(recv_bits[k]);
}

__global__ void k_diff_step_hubs(int64_t tot_hp, int n_hubs, int n, bool unit_net_w,
                                 const int* __restrict__ hub_w, const int* __restrict__ hub_size,
                                 const int64_t* __restrict__ hub_ptr,
                                 const int* __restrict__ hub_data,
                                 const double* __restrict__ hub_sum, const double* __restrict__ x,
                                 double* __restrict__ num) {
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
  double S = hub_sum[hi];
  atomicAdd(&num[u], scale * (S - x[u]));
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
                                     const double* __restrict__ den, const double* __restrict__ num,
                                     double* __restrict__ x) {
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
  double d = den[v];
  if (d > 0.0) x[v] = 0.5 * x[v] + 0.5 * (num[v] / d);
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

// ---------- Host helpers ----------

// Per-vertex degree buckets built once per refinement level
struct JetDegBuckets {
  ScratchBuf<int> d_ids;
  int n_small = 0;
  int n_med = 0;
  int n_huge = 0;
  bool identity = false;
  bool ready = false;

  const int* small_ptr() const { return identity ? nullptr : d_ids.ptr; }
  const int* med_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small); }
  const int* huge_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small + n_med); }
};

bool build_jet_deg_buckets(cudaStream_t st, int loc, const int64_t* inc_ptr, JetDegBuckets* out) {
  out->n_small = out->n_med = out->n_huge = 0;
  out->identity = true;
  out->ready = true;
  if (loc <= 0) return true;

  ScratchBuf<int> d_cnt3;
  if (!d_cnt3.ensure(3, st) || cudaMemsetAsync(d_cnt3.ptr, 0, 3 * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_count_deg_buckets<<<grid_for(loc), kBlockSize, 0, st>>>(loc, inc_ptr, d_cnt3.ptr);
  int cnt[3] = {0, 0, 0};
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(cnt, d_cnt3.ptr, 3 * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  out->n_small = cnt[0];
  out->n_med = cnt[1];
  out->n_huge = cnt[2];

  int non_empty = (cnt[0] > 0) + (cnt[1] > 0) + (cnt[2] > 0);
  if (non_empty <= 1) {
    out->identity = true;
    return true;
  }
  out->identity = false;
  int off[3] = {0, cnt[0], cnt[0] + cnt[1]};
  if (!out->d_ids.ensure((size_t)loc, st) ||
      cudaMemcpyAsync(d_cnt3.ptr, off, 3 * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) {
    return false;
  }
  k_scatter_deg_buckets<<<grid_for(loc), kBlockSize, 0, st>>>(loc, inc_ptr, d_cnt3.ptr,
                                                              out->d_ids.ptr);
  return cudaGetLastError() == cudaSuccess;
}

// Build transient pre-remapped owned_data -> extended index [0..loc+n_ghost) table once per
// refinement call (freed on return -> zero persistent V-cycle stack HBM, zero per-pin bsearch!).
bool build_owned_ext_scratch(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                             ScratchBuf<int>* d_owned_ext) {
  d_owned_ext->reset();
  if (dc.nranks <= 1 || !g.vtx_halo.ready || g.vtx_halo.n_ghost <= 0 || g.owned_data.len == 0) {
    return true;
  }
  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int64_t tot_pins = (int64_t)g.owned_data.len;
  if (!d_owned_ext->ensure((size_t)tot_pins, st)) return false;
  k_build_owned_ext<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
      tot_pins, g.n, v_lo, v_hi, loc, g.vtx_halo.ghost_gid.ptr, g.vtx_halo.n_ghost,
      g.owned_data.ptr, d_owned_ext->ptr);
  return cudaGetLastError() == cudaSuccess;
}

bool refresh_ghosts_impl(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int bins,
                         int64_t* opt_cut_out, const int* owned_ext = nullptr);

// Helper: pull `g.part` [loc] into extended [loc + n_ghost] via `g.vtx_halo` (or temporary halo
// when called on a freshly uploaded const DeviceDistGraph without plans). Zero copy on np == 1.
bool pull_part_ext(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo, int v_hi,
                   int loc, gpu::DevBuf<int>* d_part_ext, gpu::DeviceVertexHalo* tmp_halo,
                   const int** out_part_ptr, const int** out_ghost_gid, int* out_n_ghost) {
  if (dc.nranks <= 1) {
    *out_part_ptr = g.part.ptr;
    *out_ghost_gid = nullptr;
    *out_n_ghost = 0;
    return true;
  }
  const gpu::DeviceVertexHalo* halo = &g.vtx_halo;
  if (!halo->ready) {
    if (!gpu::device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, g.owned_data.ptr,
                                (int64_t)g.owned_data.len, tmp_halo)) {
      return false;
    }
    halo = tmp_halo;
  }
  if (!gpu::device_halo_pull(dc, *halo, g.part, d_part_ext)) return false;
  *out_part_ptr = d_part_ext->ptr;
  *out_ghost_gid = halo->ghost_gid.ptr;
  *out_n_ghost = halo->n_ghost;
  return true;
}

template <bool kPfanout>
bool launch_eval_gains(const gpu::DeviceDistGraph& g, cudaStream_t st, const JetDegBuckets& b,
                       PfLut9 lut, int* d_gains, uint8_t* d_bnd) {
  if (b.n_small > 0) {
    k_jet_eval_gains_thread<kPfanout><<<grid_for(b.n_small), kBlockSize, 0, st>>>(
        b.n_small, b.small_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (b.n_med > 0) {
    int wblocks = (b.n_med + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_jet_eval_gains_warp<kPfanout><<<wblocks, kEvalWarpThreads, 0, st>>>(
        b.n_med, b.med_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (b.n_huge > 0) {
    k_jet_eval_gains_block<kPfanout><<<b.n_huge, kEvalWarpThreads, 0, st>>>(
        b.n_huge, b.huge_ptr(), g.n_loc_nets, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.g0_flat.ptr, g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool eval_gains_local(const gpu::DeviceDistGraph& g, cudaStream_t st, int loc, int p_q10,
                      const JetDegBuckets* opt_buckets, ScratchBuf<int>* out_gains,
                      ScratchBuf<uint8_t>* out_bnd) {
  if (!out_gains->ensure((size_t)loc, st) || !out_bnd->ensure((size_t)loc, st)) return false;
  if (loc <= 0) return true;
  JetDegBuckets tmp_buckets;
  const JetDegBuckets* b = opt_buckets;
  if (!b || !b->ready) {
    if (!build_jet_deg_buckets(st, loc, g.inc_ptr.ptr, &tmp_buckets)) return false;
    b = &tmp_buckets;
  }
  if (p_q10 >= 1024 || (g.inc_loc_net.len == 0 && g.inc_data.len == 0)) {
    return launch_eval_gains<false>(g, st, *b, PfLut9{}, out_gains->ptr, out_bnd->ptr);
  }
  return launch_eval_gains<true>(g, st, *b, make_pf_lut(p_q10), out_gains->ptr, out_bnd->ptr);
}

// Sparse owner-routed 2-way sharded hub reduction (zero [nnets] or [S] global arrays).
// Requires `g.has_hub_plan == true`. Populates `out_own_s01` [2 * n_owned_hubs], and optionally
// scatters global (s0, s1) back to `out_hub_sig0/1` and `opt_loc_sig_pk`.
bool reduce_hub_2way_sigs(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo,
                          int v_hi, int cap, bool scatter_back, ScratchBuf<int>* out_own_s01,
                          gpu::DevBuf<int>* opt_hub_sig0, gpu::DevBuf<int>* opt_hub_sig1,
                          uint32_t* opt_loc_sig_pk) {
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
      k_accum_hub_sig_local<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
          tot_hp, n_hubs, v_lo, v_hi, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr, d_loc_s0.ptr,
          d_loc_s1.ptr);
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
            opt_hub_sig0->ptr, opt_hub_sig1->ptr, opt_loc_sig_pk);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      out_own_s01->reset();
    }
    return true;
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
  if (!gpu::device_alltoallv_known(dc, d_send_s01, sc2, rc2, d_recv_s01)) return false;

  int n_own_h = g.n_owned_hubs;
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
    if (!gpu::device_alltoallv_known(dc, d_reply_s01, rc2, sc2, d_back_s01)) return false;
    if (opt_hub_sig0 && opt_hub_sig1) {
      if (!opt_hub_sig0->ensure((size_t)n_hubs) || !opt_hub_sig1->ensure((size_t)n_hubs)) {
        return false;
      }
      if (n_hubs > 0 && d_back_s01.len == (size_t)n_hubs * 2) {
        k_unpack_hub_s01_and_pk<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, cap, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_back_s01.ptr, opt_hub_sig0->ptr,
            opt_hub_sig1->ptr, opt_loc_sig_pk);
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
                  const int* owned_ext, int* moved_out) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;

  int req_bins = std::max(2, bins);
  if (!(g->has_ghosts && g->ghost_bins == req_bins)) {
    if (!refresh_ghosts_impl(dc, g, req_bins, nullptr, owned_ext)) return false;
  }
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_loc_active, d_act_cnt;
  ScratchBuf<uint8_t> d_bnd;
  if (!eval_gains_local(*g, st, loc, p_q10, buckets, &d_gains, &d_bnd) ||
      !d_loc_active.ensure((size_t)loc, st) || !d_act_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_act_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_mark_local_cands<<<grid_for(loc), kBlockSize, 0, st>>>(loc, min_gain, d_gains.ptr, d_bnd.ptr,
                                                             d_loc_active.ptr, d_act_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int loc_act_cnt = 0;
  if (cudaMemcpyAsync(&loc_act_cnt, d_act_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  int glob_act = loc_act_cnt;
  if (dc.nranks > 1) MPI_Allreduce(&loc_act_cnt, &glob_act, 1, MPI_INT, MPI_SUM, dc.comm);
  if (glob_act == 0) return true;

  // Fused (gain, prio) single-halo-pull exchange for active candidates (zero [n]!)
  gpu::DevBuf<int64_t> d_loc_cgp(dc), d_cgp_ext(dc);
  if (!d_loc_cgp.ensure((size_t)loc)) return false;
  if (loc > 0) {
    k_scatter_loc_cand_gp<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, round_seed, d_loc_active.ptr, d_gains.ptr, d_loc_cgp.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  const int64_t* cgp_ptr = d_loc_cgp.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    if (!gpu::device_halo_pull(dc, g->vtx_halo, d_loc_cgp, &d_cgp_ext)) return false;
    cgp_ptr = d_cgp_ext.ptr;
    ghost_gid_ptr = g->vtx_halo.ghost_gid.ptr;
    n_ghost = g->vtx_halo.n_ghost;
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
    if (!gpu::device_halo_push_or(dc, g->vtx_halo, d_sup_ext, &d_loc_sup)) return false;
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
  g->has_ghosts = false;
  g->ghost_bins = 0;

  int glob_moved = loc_moved;
  if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool select_bucket_prefix_step(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int over_p,
                               int64_t excess_w, bool gggp_mode, bool fallback_all,
                               const JetDegBuckets* buckets, int* moved_out) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_bucket;
  ScratchBuf<uint8_t> d_bnd;
  ScratchBuf<unsigned long long> d_loc_bw;
  if (!eval_gains_local(*g, st, loc, 1024, buckets, &d_gains, &d_bnd) ||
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

  unsigned long long loc_bw[64] = {};
  if (cudaMemcpyAsync(loc_bw, d_loc_bw.ptr, 64 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  long long loc_bw_ll[64], glob_bw[64];
  for (int b = 0; b < 64; ++b) loc_bw_ll[b] = (long long)loc_bw[b];
  if (dc.nranks > 1) {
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
  if (dc.nranks > 1) MPI_Exscan(&my_crit_w, &crit_off, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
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
        loc, strict_cut, d_bucket.ptr, g->part.ptr, d_moved_cnt.ptr, d_crit_cnt.ptr);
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
        loc, v_lo, cutoff_b, d_bucket.ptr, d_gains.ptr, d_cur.ptr, d_keys.ptr, d_vals.ptr);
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
        n_crit, crit_budget, d_svals.ptr, d_w_pref.ptr, g->part.ptr, d_moved_cnt.ptr);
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
  if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool refresh_ghosts_impl(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int bins,
                         int64_t* opt_cut_out, const int* owned_ext) {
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
    k_count_owned_sig_pins<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
        tot_owned, n_owned, g->n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, g->owned_ptr.ptr,
        g->owned_data.ptr, owned_ext, part_ext_ptr, g->owned_sig0.ptr, g->owned_sig1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int n_loc_nets = g->n_loc_nets;
  ScratchBuf<uint32_t> d_loc_sig_pk;
  if (n_loc_nets > 0) {
    if (!d_loc_sig_pk.ensure((size_t)n_loc_nets, st) ||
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

  // Sparse boundary owned-net push via precomputed alltoallv plan (zero [nnets] Allreduce!)
  if (dc.nranks > 1) {
    int n_send = (int)g->net_send_owned_idx.len;
    gpu::DevBuf<int> d_send_pk(dc), d_recv_pk(dc);
    if (n_send > 0) {
      if (!d_send_pk.ensure((size_t)n_send)) return false;
      k_pack_boundary_owned_sigs<<<grid_for(n_send), kBlockSize, 0, st>>>(
          n_send, cap, g->net_send_owned_idx.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr,
          d_send_pk.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!gpu::device_alltoallv_known(dc, d_send_pk, g->net_send_cnt, g->net_recv_cnt, d_recv_pk)) {
      return false;
    }
    int n_recv = (int)d_recv_pk.len;
    if (n_recv > 0 && n_loc_nets > 0 && g->net_recv_loc_idx.len == (size_t)n_recv) {
      k_scatter_boundary_loc_sigs<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, g->net_recv_loc_idx.ptr, d_recv_pk.ptr, d_loc_sig_pk.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  // Sparse owner-routed sharded hub reduction (only when any rank has sharded hubs)
  ScratchBuf<int> d_own_hub_s01;
  if (!reduce_hub_2way_sigs(dc, *g, v_lo, v_hi, cap, /*scatter_back=*/true, &d_own_hub_s01,
                            &g->hub_sig0, &g->hub_sig1,
                            n_loc_nets > 0 ? d_loc_sig_pk.ptr : nullptr)) {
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

  size_t inc_len = (g->inc_loc_net.len > 0) ? g->inc_loc_net.len : g->inc_data.len;
  if (inc_len > 0 && n_loc_nets > 0) {
    if (!g->g0_flat.ensure(inc_len) || !g->g1_flat.ensure(inc_len)) return false;
    k_fill_ghost_slots<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
        (int64_t)inc_len, n_loc_nets, g->inc_loc_net.ptr, d_loc_sig_pk.ptr, g->g0_flat.ptr,
        g->g1_flat.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    g->g0_flat.reset();
    g->g1_flat.reset();
  }

  g->has_ghosts = true;
  g->ghost_bins = cap;
  return true;
}

// Run parallel multi-hop BFS from r0 via ghost net signatures and sample a farthest-frontier vertex.
bool find_peripheral_seed_gpu(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int r0,
                              uint64_t bfs_seed, int* seed_out) {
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
    if (!gpu::device_refresh_ghosts(dc, g, 2)) return false;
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
// Only invoked on tiny coarsest graphs (n <= 8192).
bool run_spectral_bisect_gpu(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, bool dipole,
                             int s0, int s1, uint64_t seed, double eps,
                             const gpu::DevBuf<double>& d_den,
                             const gpu::DevBuf<int>& d_vw_glob) {
  cudaStream_t st = dc.stream;
  int n = g->n;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int n_owned = (int)g->owned_ids.len;
  int n_hubs = (int)g->hub_ids.len;
  int64_t tot_hp = (int64_t)g->hub_data.len;

  ScratchBuf<double> d_x, d_loc_hsum, d_own_hsum;
  gpu::DevBuf<double> d_num(dc);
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
    if (cudaMemsetAsync(d_num.ptr, 0, (size_t)n * sizeof(double), st) != cudaSuccess) return false;
    if (n_owned > 0) {
      k_diff_step_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr, d_x.ptr,
          d_num.ptr);
    }
    if (g->any_sharded_hubs) {
      if (n_hubs > 0) {
        if (cudaMemsetAsync(d_loc_hsum.ptr, 0, (size_t)n_hubs * sizeof(double), st) !=
            cudaSuccess) {
          return false;
        }
        if (tot_hp > 0) {
          k_diff_hub_local_sums<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
              tot_hp, n_hubs, n, g->hub_ptr.ptr, g->hub_data.ptr, d_x.ptr, d_loc_hsum.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
      if (dc.nranks > 1) {
        gpu::DevBuf<int64_t> d_send_b(dc), d_recv_b(dc), d_reply_b(dc), d_back_b(dc);
        std::vector<int64_t> rc, dummy_rc;
        if (n_hubs > 0) {
          if (!d_send_b.ensure((size_t)n_hubs)) return false;
          k_pack_hub_d64_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
              n_hubs, g->hub_send_idx.ptr, d_loc_hsum.ptr, d_send_b.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!gpu::device_alltoallv(dc, d_send_b, g->hub_send_cnt, d_recv_b, rc)) return false;
        int n_recv = (int)d_recv_b.len;
        if (g->n_owned_hubs > 0) {
          if (cudaMemsetAsync(d_own_hsum.ptr, 0, (size_t)g->n_owned_hubs * sizeof(double), st) !=
              cudaSuccess) {
            return false;
          }
          if (n_recv > 0) {
            k_accum_own_hub_d64<<<grid_for(n_recv), kBlockSize, 0, st>>>(
                n_recv, g->hub_recv_slot.ptr, d_recv_b.ptr, d_own_hsum.ptr);
          }
        }
        if (n_recv > 0) {
          if (!d_reply_b.ensure((size_t)n_recv)) return false;
          k_gather_own_hub_d64<<<grid_for(n_recv), kBlockSize, 0, st>>>(
              n_recv, g->hub_recv_slot.ptr, d_own_hsum.ptr, d_reply_b.ptr);
        }
        if (cudaGetLastError() != cudaSuccess ||
            !gpu::device_alltoallv(dc, d_reply_b, rc, d_back_b, dummy_rc)) {
          return false;
        }
        if (n_hubs > 0 && d_back_b.len == (size_t)n_hubs) {
          k_unpack_hub_d64<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, g->hub_send_idx.ptr,
                                                                    d_back_b.ptr, d_loc_hsum.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
      }
      if (n_hubs > 0 && tot_hp > 0) {
        k_diff_step_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
            g->hub_data.ptr, d_loc_hsum.ptr, d_x.ptr, d_num.ptr);
      }
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_num)) return false;

    k_diff_jacobi_update<<<grid_for(n), kBlockSize, 0, st>>>(n, dipole, s0, s1, d_den.ptr,
                                                             d_num.ptr, d_x.ptr);
    if (!dipole) {
      k_diff_orth_norm_block<<<1, kBlockSize, 0, st>>>(n, d_vw_glob.ptr, d_x.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Sort vertices by spectral coordinate x and evaluate balanced prefix cuts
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
  k_gather_sorted_vw<<<grid_for(n), kBlockSize, 0, st>>>(n, d_svals.ptr, d_vw_glob.ptr, d_sw.ptr);
  int64_t tot_w = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_sw.ptr, n, &d_w_pref, &tot_w)) {
    return false;
  }

  double fracs[5] = {0.5, std::max(0.05, 0.5 - 0.35 * eps), std::min(0.95, 0.5 + 0.35 * eps),
                     std::max(0.05, 0.5 - 0.70 * eps), std::min(0.95, 0.5 + 0.70 * eps)};
  int n_fracs = (dc.nranks <= 1) ? 5 : 3;
  int64_t best_thresh = tot_w / 2;
  int64_t best_cut = std::numeric_limits<int64_t>::max();
  for (int ti = 0; ti < n_fracs; ++ti) {
    int64_t th = std::max<int64_t>(1, (int64_t)(fracs[ti] * (double)tot_w));
    k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, v_lo, v_hi, th, d_svals.ptr,
                                                             d_w_pref.ptr, g->part.ptr);
    int64_t cut = 0;
    if (cudaGetLastError() != cudaSuccess || !gpu::device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    if (cut < best_cut) {
      best_cut = cut;
      best_thresh = th;
    }
  }
  k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, v_lo, v_hi, best_thresh, d_svals.ptr,
                                                           d_w_pref.ptr, g->part.ptr);
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return cudaGetLastError() == cudaSuccess;
}

// ---------- Direct K-Way GPU Bitmask Connectivity, Jet Wave & Rebalance (k <= 64) ----------

// Reduce local k-way partition weights in shared memory before updating global counters
__global__ void k_kway_sum_pw(int loc, int k, const int* __restrict__ vw_loc,
                              const int* __restrict__ part_loc,
                              unsigned long long* __restrict__ pw) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (k <= 64) {
    __shared__ unsigned long long sm[64];
    int tid = threadIdx.x;
    if (tid < k) sm[tid] = 0ULL;
    __syncthreads();
    if (li < loc) {
      int p = part_loc[li];
      if (p < 0 || p >= k) p = 0;
      int w = vw_loc[li];
      atomicAdd(&sm[p], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
    }
    __syncthreads();
    if (tid < k && sm[tid] > 0ULL) atomicAdd(&pw[tid], sm[tid]);
    return;
  }
  if (li >= loc) return;
  int p = part_loc[li];
  if (p < 0 || p >= k) p = 0;
  int w = vw_loc[li];
  atomicAdd(&pw[p], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
}

__global__ void k_kway_owned_has_two(int n_owned, int n, int v_lo, int v_hi, int loc,
                                     const int* __restrict__ ghost_gid, int n_ghost, int k,
                                     const int* __restrict__ owned_loc_net,
                                     const int64_t* __restrict__ owned_ptr,
                                     const int* __restrict__ owned_data,
                                     const int* __restrict__ owned_ext,
                                     const int* __restrict__ part_ext,
                                     int64_t* __restrict__ owned_has,
                                     int64_t* __restrict__ owned_two,
                                     int64_t* __restrict__ loc_net_has,
                                     int64_t* __restrict__ loc_net_two) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t eb = owned_ptr[i], ee = owned_ptr[i + 1];
  uint64_t h = 0ULL, t = 0ULL;
  for (int64_t p = eb; p < ee; ++p) {
    int ev = -1;
    if (owned_ext) {
      ev = owned_ext[p];
    } else {
      int v = owned_data[p];
      if (v >= 0 && v < n) ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    }
    if (ev < 0) continue;
    int pr = part_ext[ev];
    if (pr < 0 || pr >= k) continue;
    uint64_t b = 1ULL << pr;
    t |= (h & b);
    h |= b;
  }
  owned_has[i] = (int64_t)h;
  owned_two[i] = (int64_t)t;
  if (owned_loc_net) {
    int le = owned_loc_net[i];
    if (le >= 0) {
      loc_net_has[le] = (int64_t)h;
      loc_net_two[le] = (int64_t)t;
    }
  }
}

__global__ void k_pack_boundary_kway_masks(int n_send, const int* __restrict__ send_owned_idx,
                                           const int64_t* __restrict__ owned_has,
                                           const int64_t* __restrict__ owned_two,
                                           int64_t* __restrict__ send_ht) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  send_ht[k * 2 + 0] = owned_has[i];
  send_ht[k * 2 + 1] = owned_two[i];
}

__global__ void k_scatter_boundary_kway_masks(int n_recv, const int* __restrict__ recv_loc_idx,
                                              const int64_t* __restrict__ recv_ht,
                                              int64_t* __restrict__ loc_net_has,
                                              int64_t* __restrict__ loc_net_two) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int le = recv_loc_idx[k];
  if (le >= 0) {
    loc_net_has[le] = recv_ht[k * 2 + 0];
    loc_net_two[le] = recv_ht[k * 2 + 1];
  }
}

__global__ void k_kway_hub_local_has_two(int64_t tot_hp, int n_hubs, int v_lo, int v_hi, int k,
                                         const int64_t* __restrict__ hub_ptr,
                                         const int* __restrict__ hub_data,
                                         const int* __restrict__ part_loc,
                                         unsigned long long* __restrict__ loc_has,
                                         unsigned long long* __restrict__ loc_two) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (hi < 0) return;
  int v = hub_data[p];
  if (v < v_lo || v >= v_hi) return;
  int pr = part_loc[v - v_lo];
  if (pr < 0 || pr >= k) return;
  unsigned long long bit = 1ULL << pr;
  unsigned long long prev = atomicOr(&loc_has[hi], bit);
  if (prev & bit) atomicOr(&loc_two[hi], bit);
}

__global__ void k_pack_hub_ht_send(int n, const int* __restrict__ send_idx,
                                   const unsigned long long* __restrict__ loc_has,
                                   const unsigned long long* __restrict__ loc_two,
                                   int64_t* __restrict__ out_ht) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  out_ht[k * 2 + 0] = (int64_t)loc_has[hi];
  out_ht[k * 2 + 1] = (int64_t)loc_two[hi];
}

__global__ void k_accum_own_hub_ht(int n_recv, const int* __restrict__ recv_slot,
                                   const int64_t* __restrict__ recv_ht,
                                   unsigned long long* __restrict__ own_has,
                                   unsigned long long* __restrict__ own_two) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s < 0) return;
  unsigned long long h = (unsigned long long)recv_ht[k * 2 + 0];
  unsigned long long t = (unsigned long long)recv_ht[k * 2 + 1];
  unsigned long long prev = atomicOr(&own_has[s], h);
  unsigned long long t_add = t | (prev & h);
  if (t_add) atomicOr(&own_two[s], t_add);
}

__global__ void k_gather_own_hub_ht(int n_recv, const int* __restrict__ recv_slot,
                                    const unsigned long long* __restrict__ own_has,
                                    const unsigned long long* __restrict__ own_two,
                                    int64_t* __restrict__ reply_ht) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  reply_ht[k * 2 + 0] = (s >= 0) ? (int64_t)own_has[s] : 0LL;
  reply_ht[k * 2 + 1] = (s >= 0) ? (int64_t)own_two[s] : 0LL;
}

__global__ void k_unpack_hub_ht_to_loc(int n, const int* __restrict__ send_idx,
                                       const int* __restrict__ hub_loc_net,
                                       const int64_t* __restrict__ recv_ht,
                                       int64_t* __restrict__ loc_net_has,
                                       int64_t* __restrict__ loc_net_two) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  int le = hub_loc_net[hi];
  if (le >= 0) {
    loc_net_has[le] = recv_ht[k * 2 + 0];
    loc_net_two[le] = recv_ht[k * 2 + 1];
  }
}

__global__ void k_kway_sum_km1_arr(int n, bool unit_net_w, const int* __restrict__ w_arr,
                                   const int64_t* __restrict__ has_arr,
                                   unsigned long long* __restrict__ out_km1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int parts = __popcll((unsigned long long)has_arr[i]);
  if (parts <= 1) return;
  int w = (unit_net_w || !w_arr) ? 1 : w_arr[i];
  if (w < 1) w = 1;
  atomicAdd(out_km1, (unsigned long long)w * (unsigned long long)(parts - 1));
}

__global__ void k_kway_eval_gains_warp(
    int loc, int v_lo, int n_loc_nets, int k, bool unit_net_w, bool strict_cap, double wave_cap,
    uint64_t wave_seed, const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const int* __restrict__ vw, const int* __restrict__ part,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ pw, int* __restrict__ out_gains, int* __restrict__ out_targets,
    uint8_t* __restrict__ out_bnd) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (li >= loc) return;

  sm_conn[wid][lane] = 0;
  sm_conn[wid][lane + 32] = 0;
  __syncwarp();

  int v = v_lo + li;
  int from = part[li];
  if (from < 0 || from >= k) from = 0;
  uint64_t from_bit = 1ULL << from;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];

  int64_t l_tot = 0, l_save = 0;
  uint64_t l_adj = 0ULL;
  for (int64_t j = nb + lane; j < ne; j += 32) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    l_tot += w;
    if (one & from_bit) l_save += w;
    uint64_t cand = h & ~from_bit;
    l_adj |= cand;
    while (cand) {
      int tp = __ffsll((long long)cand) - 1;
      cand &= (cand - 1ULL);
      atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn[wid][tp]),
                static_cast<unsigned long long>(w));
    }
  }
  __syncwarp();

  for (int off = 16; off > 0; off >>= 1) {
    l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    l_save += __shfl_xor_sync(0xffffffffu, l_save, off);
    l_adj |= __shfl_xor_sync(0xffffffffu, l_adj, off);
  }

  if (l_adj == 0ULL) {
    if (lane == 0) {
      out_gains[li] = clamp_gain_i32(-l_tot);
      out_targets[li] = from;
      out_bnd[li] = 0;
    }
    return;
  }

  int64_t base_g = l_save - l_tot;
  int64_t wv = (int64_t)(vw[li] > 1 ? vw[li] : 1);

  int best_p = -1;
  int best_ok = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  uint32_t best_tie = UINT_MAX;

  for (int step = 0; step < 2; ++step) {
    int p = lane + step * 32;
    if (p < k && (l_adj & (1ULL << p))) {
      int64_t pwp = pw[p];
      int ok = ((double)(pwp + wv) <= wave_cap + 1e-6) ? 1 : 0;
      if (!strict_cap || ok) {
        int64_t g = base_g + sm_conn[wid][p];
        uint32_t tie = (uint32_t)(dev_mix64(v * 64 + p, wave_seed) >> 32);
        bool take = (best_p < 0) || (ok > best_ok) ||
                    (ok == best_ok &&
                     (g > best_g ||
                      (g == best_g && (pwp < best_pw || (pwp == best_pw && tie < best_tie)))));
        if (take) {
          best_p = p;
          best_ok = ok;
          best_g = g;
          best_pw = pwp;
          best_tie = tie;
        }
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    int op = __shfl_down_sync(0xffffffffu, best_p, off);
    int ook = __shfl_down_sync(0xffffffffu, best_ok, off);
    int64_t og = __shfl_down_sync(0xffffffffu, best_g, off);
    int64_t opw = __shfl_down_sync(0xffffffffu, best_pw, off);
    uint32_t otie = __shfl_down_sync(0xffffffffu, best_tie, off);
    if (op >= 0) {
      bool take = (best_p < 0) || (ook > best_ok) ||
                  (ook == best_ok &&
                   (og > best_g ||
                    (og == best_g && (opw < best_pw || (opw == best_pw && otie < best_tie)))));
      if (take) {
        best_p = op;
        best_ok = ook;
        best_g = og;
        best_pw = opw;
        best_tie = otie;
      }
    }
  }

  if (lane == 0) {
    if (best_p < 0) {
      out_gains[li] = clamp_gain_i32(base_g);
      out_targets[li] = from;
      out_bnd[li] = 0;
    } else {
      out_gains[li] = clamp_gain_i32(best_g);
      out_targets[li] = best_p;
      out_bnd[li] = 1;
    }
  }
}

__global__ void k_kway_jet_suppress_owned(
    int n_owned, int tau_net, int v_lo, int v_hi, int loc, const int* __restrict__ ghost_gid,
    int n_ghost, const int* __restrict__ owned_loc_net, const int64_t* __restrict__ owned_ptr,
    const int* __restrict__ owned_data, const int* __restrict__ owned_ext,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ cand_gp_ext, uint32_t* __restrict__ suppressed_ext) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t eb = owned_ptr[i], ee = owned_ptr[i + 1];
  int sz = (int)(ee - eb);
  if (sz <= 1 || sz > tau_net) return;
  int le = owned_loc_net[i];
  if (le < 0) return;
  uint64_t h = (uint64_t)loc_net_has[le];
  uint64_t one = h & ~(uint64_t)loc_net_two[le];
  if (one == 0ULL && __popcll((unsigned long long)h) > 2) return;

  int best_v = -1, best_ev = -1, best_g = INT_MIN, n_act = 0;
  uint32_t best_p = UINT_MAX;
  for (int64_t p = eb; p < ee; ++p) {
    int ev = owned_ext ? owned_ext[p]
                       : dev_vtx_to_ext(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev < 0) continue;
    uint64_t gp = (uint64_t)cand_gp_ext[ev];
    int gv = (int)(uint32_t)(gp >> 32);
    if (gv == INT_MIN) continue;
    ++n_act;
    uint32_t pv = (uint32_t)(gp & 0xffffffffULL);
    int v = owned_ext ? ((ev < loc) ? (v_lo + ev) : ghost_gid[ev - loc]) : owned_data[p];
    if (best_v < 0 || gv > best_g ||
        (gv == best_g && (pv < best_p || (pv == best_p && v < best_v)))) {
      best_v = v;
      best_ev = ev;
      best_g = gv;
      best_p = pv;
    }
  }
  if (n_act <= 1) return;
  for (int64_t p = eb; p < ee; ++p) {
    int ev = owned_ext ? owned_ext[p]
                       : dev_vtx_to_ext(owned_data[p], v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev < 0 || ev == best_ev) continue;
    if ((int)(uint32_t)((uint64_t)cand_gp_ext[ev] >> 32) != INT_MIN) suppressed_ext[ev] = 1u;
  }
}

__global__ void k_kway_apply_wave_moves(int loc, const int* __restrict__ loc_active,
                                        const uint32_t* __restrict__ loc_suppressed,
                                        const int* __restrict__ targets, int* __restrict__ loc_part,
                                        int* __restrict__ moved_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (loc_active[li] && !loc_suppressed[li]) {
    loc_part[li] = targets[li];
    atomicAdd(moved_cnt, 1);
  }
}

__global__ void k_kway_rebal_eval_warp(
    int loc, int n_loc_nets, int k, int over_p, int single_target, int min_p, uint64_t under_mask,
    double cap, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const int* __restrict__ vw_loc, const int* __restrict__ part_loc,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ pw, int* __restrict__ out_gains, int* __restrict__ out_targets,
    int* __restrict__ out_bucket, unsigned long long* __restrict__ loc_bw) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (li >= loc) return;

  int from = part_loc[li];
  if (from != over_p) {
    if (lane == 0) {
      out_bucket[li] = -1;
      out_gains[li] = 0;
      out_targets[li] = from;
    }
    return;
  }

  sm_conn[wid][lane] = 0;
  sm_conn[wid][lane + 32] = 0;
  __syncwarp();

  uint64_t from_bit = 1ULL << from;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t l_tot = 0, l_save = 0;
  for (int64_t j = nb + lane; j < ne; j += 32) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    l_tot += w;
    if (one & from_bit) l_save += w;
    uint64_t cand = h & ~from_bit;
    while (cand) {
      int tp = __ffsll((long long)cand) - 1;
      cand &= (cand - 1ULL);
      atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn[wid][tp]),
                static_cast<unsigned long long>(w));
    }
  }
  __syncwarp();

  for (int off = 16; off > 0; off >>= 1) {
    l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    l_save += __shfl_xor_sync(0xffffffffu, l_save, off);
  }
  int64_t base_g = l_save - l_tot;
  int64_t wv = (int64_t)(vw_loc[li] > 1 ? vw_loc[li] : 1);

  if (single_target >= 0) {
    if (lane == 0) {
      int gi = clamp_gain_i32(base_g + sm_conn[wid][single_target]);
      int b = dev_bucket_for_loss(-gi);
      out_gains[li] = gi;
      out_targets[li] = single_target;
      out_bucket[li] = b;
      atomicAdd(&loc_bw[b], (unsigned long long)(uint32_t)wv);
    }
    return;
  }

  int best_p = -1;
  int best_fit = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  for (int step = 0; step < 2; ++step) {
    int p = lane + step * 32;
    if (p < k && p != over_p && (under_mask & (1ULL << p))) {
      int64_t pwp = pw[p];
      int fit = ((double)(pwp + wv) <= cap + 1e-6) ? 1 : 0;
      int64_t g = base_g + sm_conn[wid][p];
      bool take = (best_p < 0) || (fit > best_fit) ||
                  (fit == best_fit && (g > best_g || (g == best_g && pwp < best_pw)));
      if (take) {
        best_p = p;
        best_fit = fit;
        best_g = g;
        best_pw = pwp;
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    int op = __shfl_down_sync(0xffffffffu, best_p, off);
    int ofit = __shfl_down_sync(0xffffffffu, best_fit, off);
    int64_t og = __shfl_down_sync(0xffffffffu, best_g, off);
    int64_t opw = __shfl_down_sync(0xffffffffu, best_pw, off);
    if (op >= 0) {
      bool take = (best_p < 0) || (ofit > best_fit) ||
                  (ofit == best_fit && (og > best_g || (og == best_g && opw < best_pw)));
      if (take) {
        best_p = op;
        best_fit = ofit;
        best_g = og;
        best_pw = opw;
      }
    }
  }

  if (lane == 0) {
    if (best_p < 0) {
      best_p = min_p;
      best_g = base_g + sm_conn[wid][min_p];
    }
    int gi = clamp_gain_i32(best_g);
    int b = dev_bucket_for_loss(-gi);
    out_gains[li] = gi;
    out_targets[li] = best_p;
    out_bucket[li] = b;
    atomicAdd(&loc_bw[b], (unsigned long long)(uint32_t)wv);
  }
}

__global__ void k_kway_rebal_apply_strict(int loc, int cutoff_b, const int* __restrict__ bucket,
                                          const int* __restrict__ targets,
                                          int* __restrict__ loc_part, int* __restrict__ moved_cnt,
                                          int* __restrict__ crit_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int b = bucket[li];
  if (b < 0) return;
  if (b < cutoff_b) {
    loc_part[li] = targets[li];
    atomicAdd(moved_cnt, 1);
  } else if (b == cutoff_b) {
    atomicAdd(crit_cnt, 1);
  }
}

__global__ void k_kway_rebal_apply_crit(int n_crit, int64_t crit_budget,
                                        const int* __restrict__ crit_li,
                                        const int64_t* __restrict__ w_pref_excl,
                                        const int* __restrict__ targets, int* __restrict__ loc_part,
                                        int* __restrict__ moved_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_crit) return;
  if (w_pref_excl[i] < crit_budget) {
    int li = crit_li[i];
    loc_part[li] = targets[li];
    atomicAdd(moved_cnt, 1);
  }
}

bool compute_kway_pw(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int k,
                     gpu::DevBuf<int64_t>* d_pw, std::vector<int64_t>* h_pw) {
  cudaStream_t st = dc.stream;
  int v_lo = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, nullptr, &loc)) return false;
  if (!d_pw->ensure((size_t)k) ||
      cudaMemsetAsync(d_pw->ptr, 0, (size_t)k * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_kway_sum_pw<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, k, g.vw.ptr, g.part.ptr, reinterpret_cast<unsigned long long*>(d_pw->ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_sum(dc, *d_pw)) return false;
  if (h_pw) {
    h_pw->assign((size_t)k, 0);
    if (cudaMemcpyAsync(h_pw->data(), d_pw->ptr, (size_t)k * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool compute_kway_net_masks(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int k,
                            gpu::DevBuf<int64_t>* d_net_has, gpu::DevBuf<int64_t>* d_net_two,
                            int64_t* opt_km1_out, const int* owned_ext = nullptr) {
  cudaStream_t st = dc.stream;
  int n_loc_nets = g.n_loc_nets;
  if (g.nnets <= 0) {
    if (opt_km1_out) *opt_km1_out = 0;
    return true;
  }
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  gpu::DevBuf<int> d_part_ext(dc);
  gpu::DeviceVertexHalo tmp_halo;
  const int* part_ext_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (!pull_part_ext(dc, g, v_lo, v_hi, loc, &d_part_ext, &tmp_halo, &part_ext_ptr, &ghost_gid_ptr,
                     &n_ghost)) {
    return false;
  }

  if (n_loc_nets > 0) {
    if (!d_net_has->ensure((size_t)n_loc_nets) || !d_net_two->ensure((size_t)n_loc_nets) ||
        cudaMemsetAsync(d_net_has->ptr, 0, (size_t)n_loc_nets * sizeof(int64_t), st) !=
            cudaSuccess ||
        cudaMemsetAsync(d_net_two->ptr, 0, (size_t)n_loc_nets * sizeof(int64_t), st) !=
            cudaSuccess) {
      return false;
    }
  } else {
    d_net_has->reset();
    d_net_two->reset();
  }

  int n_owned = (int)g.owned_ids.len;
  ScratchBuf<int64_t> d_owned_has, d_owned_two;
  if (n_owned > 0 && g.n > 0) {
    if (!d_owned_has.ensure((size_t)n_owned, st) || !d_owned_two.ensure((size_t)n_owned, st)) {
      return false;
    }
    k_kway_owned_has_two<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, k, g.owned_loc_net.ptr,
        g.owned_ptr.ptr, g.owned_data.ptr, owned_ext, part_ext_ptr, d_owned_has.ptr,
        d_owned_two.ptr, d_net_has->ptr, d_net_two->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Sparse boundary owned-net mask push (2 * int64_t per boundary net; zero [nnets] Allreduce!)
  if (dc.nranks > 1) {
    int n_send = (int)g.net_send_owned_idx.len;
    std::vector<int64_t> sc2((size_t)dc.nranks, 0), rc2((size_t)dc.nranks, 0);
    for (int r = 0; r < dc.nranks; ++r) {
      sc2[(size_t)r] = g.net_send_cnt[(size_t)r] * 2;
      rc2[(size_t)r] = g.net_recv_cnt[(size_t)r] * 2;
    }
    gpu::DevBuf<int64_t> d_send_ht(dc), d_recv_ht(dc);
    if (n_send > 0) {
      if (!d_send_ht.ensure((size_t)n_send * 2)) return false;
      k_pack_boundary_kway_masks<<<grid_for(n_send), kBlockSize, 0, st>>>(
          n_send, g.net_send_owned_idx.ptr, d_owned_has.ptr, d_owned_two.ptr, d_send_ht.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!gpu::device_alltoallv_known(dc, d_send_ht, sc2, rc2, d_recv_ht)) return false;
    int n_recv = (int)(d_recv_ht.len / 2);
    if (n_recv > 0 && n_loc_nets > 0 && g.net_recv_loc_idx.len == (size_t)n_recv) {
      k_scatter_boundary_kway_masks<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, g.net_recv_loc_idx.ptr, d_recv_ht.ptr, d_net_has->ptr, d_net_two->ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  // Sparse owner-routed sharded hub (has, two) bitmask reduction (16 bytes/hub vs 4*k bytes!)
  ScratchBuf<unsigned long long> d_own_hub_has, d_own_hub_two;
  if (g.any_sharded_hubs) {
    int n_hubs = (int)g.hub_ids.len;
    int64_t tot_hp = (int64_t)g.hub_data.len;
    ScratchBuf<unsigned long long> d_loc_h, d_loc_t;
    if (n_hubs > 0) {
      if (!d_loc_h.ensure((size_t)n_hubs, st) || !d_loc_t.ensure((size_t)n_hubs, st) ||
          cudaMemsetAsync(d_loc_h.ptr, 0, (size_t)n_hubs * sizeof(unsigned long long), st) !=
              cudaSuccess ||
          cudaMemsetAsync(d_loc_t.ptr, 0, (size_t)n_hubs * sizeof(unsigned long long), st) !=
              cudaSuccess) {
        return false;
      }
      if (tot_hp > 0 && g.n > 0) {
        k_kway_hub_local_has_two<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, k, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr, d_loc_h.ptr,
            d_loc_t.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }

    if (dc.nranks <= 1) {
      if (n_hubs > 0) {
        if (!d_own_hub_has.ensure((size_t)n_hubs, st) ||
            !d_own_hub_two.ensure((size_t)n_hubs, st) ||
            cudaMemcpyAsync(d_own_hub_has.ptr, d_loc_h.ptr,
                            (size_t)n_hubs * sizeof(unsigned long long), cudaMemcpyDeviceToDevice,
                            st) != cudaSuccess ||
            cudaMemcpyAsync(d_own_hub_two.ptr, d_loc_t.ptr,
                            (size_t)n_hubs * sizeof(unsigned long long), cudaMemcpyDeviceToDevice,
                            st) != cudaSuccess) {
          return false;
        }
        ScratchBuf<int64_t> d_ht;
        if (!d_ht.ensure((size_t)n_hubs * 2, st)) return false;
        k_pack_hub_ht_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, g.hub_send_idx.ptr, d_loc_h.ptr, d_loc_t.ptr, d_ht.ptr);
        k_unpack_hub_ht_to_loc<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_ht.ptr, d_net_has->ptr,
            d_net_two->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      std::vector<int64_t> sc2((size_t)dc.nranks, 0), rc2((size_t)dc.nranks, 0);
      int64_t tot_send = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        sc2[(size_t)r] = g.hub_send_cnt[(size_t)r] * 2;
        rc2[(size_t)r] = g.hub_recv_cnt[(size_t)r] * 2;
        tot_send += g.hub_send_cnt[(size_t)r];
      }
      gpu::DevBuf<int64_t> d_send_ht(dc), d_recv_ht(dc), d_reply_ht(dc), d_back_ht(dc);
      if (tot_send > 0) {
        if (!d_send_ht.ensure((size_t)tot_send * 2)) return false;
        k_pack_hub_ht_send<<<grid_for(tot_send), kBlockSize, 0, st>>>(
            (int)tot_send, g.hub_send_idx.ptr, d_loc_h.ptr, d_loc_t.ptr, d_send_ht.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!gpu::device_alltoallv_known(dc, d_send_ht, sc2, rc2, d_recv_ht)) return false;

      int n_own_h = g.n_owned_hubs;
      int n_recv = (int)(d_recv_ht.len / 2);
      if (n_own_h > 0) {
        if (!d_own_hub_has.ensure((size_t)n_own_h, st) ||
            !d_own_hub_two.ensure((size_t)n_own_h, st) ||
            cudaMemsetAsync(d_own_hub_has.ptr, 0, (size_t)n_own_h * sizeof(unsigned long long),
                            st) != cudaSuccess ||
            cudaMemsetAsync(d_own_hub_two.ptr, 0, (size_t)n_own_h * sizeof(unsigned long long),
                            st) != cudaSuccess) {
          return false;
        }
        if (n_recv > 0) {
          k_accum_own_hub_ht<<<grid_for(n_recv), kBlockSize, 0, st>>>(
              n_recv, g.hub_recv_slot.ptr, d_recv_ht.ptr, d_own_hub_has.ptr, d_own_hub_two.ptr);
        }
      }
      if (n_recv > 0) {
        if (!d_reply_ht.ensure((size_t)n_recv * 2)) return false;
        k_gather_own_hub_ht<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, g.hub_recv_slot.ptr, d_own_hub_has.ptr, d_own_hub_two.ptr, d_reply_ht.ptr);
      }
      if (cudaGetLastError() != cudaSuccess ||
          !gpu::device_alltoallv_known(dc, d_reply_ht, rc2, sc2, d_back_ht)) {
        return false;
      }
      if (n_hubs > 0 && n_loc_nets > 0 && d_back_ht.len == (size_t)n_hubs * 2) {
        k_unpack_hub_ht_to_loc<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_back_ht.ptr, d_net_has->ptr,
            d_net_two->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  }

  if (opt_km1_out) {
    gpu::DevBuf<int64_t> d_km1(dc);
    if (!d_km1.ensure(1) || cudaMemsetAsync(d_km1.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (n_owned > 0 && d_owned_has.len == (size_t)n_owned) {
      k_kway_sum_km1_arr<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g.unit_net_w, g.owned_w.ptr, d_owned_has.ptr,
          reinterpret_cast<unsigned long long*>(d_km1.ptr));
    }
    if (g.n_owned_hubs > 0 && d_own_hub_has.len == (size_t)g.n_owned_hubs) {
      k_kway_sum_km1_arr<<<grid_for(g.n_owned_hubs), kBlockSize, 0, st>>>(
          g.n_owned_hubs, g.unit_net_w, g.owned_hub_w.ptr,
          reinterpret_cast<const int64_t*>(d_own_hub_has.ptr),
          reinterpret_cast<unsigned long long*>(d_km1.ptr));
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_km1) ||
        cudaMemcpyAsync(opt_km1_out, d_km1.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool kway_rebalance_impl(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int k, double eps,
                         gpu::DevBuf<int64_t>* d_net_has, gpu::DevBuf<int64_t>* d_net_two,
                         bool* masks_valid, int* moved_out, const int* owned_ext = nullptr) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, nullptr, &loc)) return false;

  gpu::DevBuf<int64_t> d_pw(dc);
  std::vector<int64_t> h_pw;
  if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;

  int64_t tot_w = 0;
  for (int p = 0; p < k; ++p) tot_w += h_pw[(size_t)p];
  double cap = (1.0 + eps) * (double)tot_w / (double)k;
  int64_t floor_cap = std::max<int64_t>(1, (int64_t)std::floor(cap));

  int total_moved = 0;
  int64_t prev_tot_excess = std::numeric_limits<int64_t>::max();
  bool force_single = false;
  int max_iters = 2 * k + 4;

  for (int iter = 0; iter < max_iters; ++iter) {
    int over_p = 0, min_p = 0;
    int64_t tot_excess = 0;
    uint64_t under_mask = 0ULL;
    for (int p = 0; p < k; ++p) {
      if (h_pw[(size_t)p] > h_pw[(size_t)over_p]) over_p = p;
      if (h_pw[(size_t)p] < h_pw[(size_t)min_p]) min_p = p;
      if ((double)h_pw[(size_t)p] > cap + 1e-6) {
        tot_excess += std::max<int64_t>(1, h_pw[(size_t)p] - floor_cap);
      } else if ((double)h_pw[(size_t)p] < cap - 1e-6) {
        under_mask |= (1ULL << p);
      }
    }
    if ((double)h_pw[(size_t)over_p] <= cap + 1e-6) break;
    if (under_mask == 0ULL) under_mask = (1ULL << min_p);

    if (iter > 0 && tot_excess >= prev_tot_excess) force_single = true;
    prev_tot_excess = tot_excess;

    if (!(*masks_valid)) {
      if (!compute_kway_net_masks(dc, *g, k, d_net_has, d_net_two, nullptr, owned_ext)) {
        return false;
      }
      *masks_valid = true;
    }

    int64_t excess = std::max<int64_t>(1, h_pw[(size_t)over_p] - floor_cap);
    int single_target = force_single ? min_p : -1;
    if (force_single) {
      int64_t min_slack = std::max<int64_t>(1, floor_cap - h_pw[(size_t)min_p]);
      excess = std::min(excess, min_slack);
    }

    ScratchBuf<int> d_gains, d_targets, d_bucket;
    ScratchBuf<unsigned long long> d_loc_bw;
    if (!d_gains.ensure((size_t)loc, st) || !d_targets.ensure((size_t)loc, st) ||
        !d_bucket.ensure((size_t)loc, st) || !d_loc_bw.ensure(64, st) ||
        cudaMemsetAsync(d_loc_bw.ptr, 0, 64 * sizeof(unsigned long long), st) != cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      int wblocks = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
      k_kway_rebal_eval_warp<<<wblocks, kEvalWarpThreads, 0, st>>>(
          loc, g->n_loc_nets, k, over_p, single_target, min_p, under_mask, cap, g->unit_net_w,
          g->inc_ptr.ptr, g->inc_loc_net.ptr, g->loc_net_w.ptr, g->vw.ptr, g->part.ptr,
          d_net_has->ptr, d_net_two->ptr, d_pw.ptr, d_gains.ptr, d_targets.ptr, d_bucket.ptr,
          d_loc_bw.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    unsigned long long loc_bw[64] = {};
    if (cudaMemcpyAsync(loc_bw, d_loc_bw.ptr, 64 * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    long long loc_bw_ll[64], glob_bw[64];
    for (int b = 0; b < 64; ++b) loc_bw_ll[b] = (long long)loc_bw[b];
    if (dc.nranks > 1) {
      MPI_Allreduce(loc_bw_ll, glob_bw, 64, MPI_LONG_LONG, MPI_SUM, dc.comm);
    } else {
      std::copy(loc_bw_ll, loc_bw_ll + 64, glob_bw);
    }

    int64_t pref = 0, before_w = 0;
    int cutoff_b = 63;
    bool found = false;
    for (int b = 0; b < 64; ++b) {
      if (pref + glob_bw[b] >= excess) {
        before_w = pref;
        cutoff_b = b;
        found = true;
        break;
      }
      pref += glob_bw[b];
    }
    if (!found && pref == 0) break;

    int64_t crit_need = found ? std::max<int64_t>(0, excess - before_w) : 0;
    long long my_crit_w = loc_bw_ll[cutoff_b];
    long long crit_off = 0;
    if (dc.nranks > 1) MPI_Exscan(&my_crit_w, &crit_off, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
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
      k_kway_rebal_apply_strict<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, strict_cut, d_bucket.ptr, d_targets.ptr, g->part.ptr, d_moved_cnt.ptr,
          d_crit_cnt.ptr);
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
          loc, v_lo, cutoff_b, d_bucket.ptr, d_gains.ptr, d_cur.ptr, d_keys.ptr, d_vals.ptr);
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
      k_kway_rebal_apply_crit<<<grid_for(n_crit), kBlockSize, 0, st>>>(
          n_crit, crit_budget, d_svals.ptr, d_w_pref.ptr, d_targets.ptr, g->part.ptr,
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
    *masks_valid = false;

    int glob_moved = loc_moved;
    if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
    total_moved += glob_moved;
    if (glob_moved == 0) break;

    if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
  }

  if (moved_out) *moved_out = total_moved;
  return true;
}

bool run_kway_jet_wave(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int k, int min_gain,
                       bool strict_cap, double wave_cap, uint64_t round_seed,
                       const gpu::DevBuf<int64_t>& d_pw, gpu::DevBuf<int64_t>* d_net_has,
                       gpu::DevBuf<int64_t>* d_net_two, bool* masks_valid, const int* owned_ext,
                       int* moved_out) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  if (!(*masks_valid)) {
    if (!compute_kway_net_masks(dc, *g, k, d_net_has, d_net_two, nullptr, owned_ext)) return false;
    *masks_valid = true;
  }

  ScratchBuf<int> d_gains, d_targets, d_loc_active, d_act_cnt;
  ScratchBuf<uint8_t> d_bnd;
  if (!d_gains.ensure((size_t)loc, st) || !d_targets.ensure((size_t)loc, st) ||
      !d_bnd.ensure((size_t)loc, st) || !d_loc_active.ensure((size_t)loc, st) ||
      !d_act_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_act_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    int wblocks = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_kway_eval_gains_warp<<<wblocks, kEvalWarpThreads, 0, st>>>(
        loc, v_lo, g->n_loc_nets, k, g->unit_net_w, strict_cap, wave_cap, round_seed,
        g->inc_ptr.ptr, g->inc_loc_net.ptr, g->loc_net_w.ptr, g->vw.ptr, g->part.ptr,
        d_net_has->ptr, d_net_two->ptr, d_pw.ptr, d_gains.ptr, d_targets.ptr, d_bnd.ptr);
    k_mark_local_cands<<<grid_for(loc), kBlockSize, 0, st>>>(loc, min_gain, d_gains.ptr, d_bnd.ptr,
                                                             d_loc_active.ptr, d_act_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int loc_act_cnt = 0;
  if (cudaMemcpyAsync(&loc_act_cnt, d_act_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  int glob_act = loc_act_cnt;
  if (dc.nranks > 1) MPI_Allreduce(&loc_act_cnt, &glob_act, 1, MPI_INT, MPI_SUM, dc.comm);
  if (glob_act == 0) return true;

  gpu::DevBuf<int64_t> d_loc_cgp(dc), d_cgp_ext(dc);
  if (!d_loc_cgp.ensure((size_t)loc)) return false;
  if (loc > 0) {
    k_scatter_loc_cand_gp<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, round_seed, d_loc_active.ptr, d_gains.ptr, d_loc_cgp.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  const int64_t* cgp_ptr = d_loc_cgp.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    if (!gpu::device_halo_pull(dc, g->vtx_halo, d_loc_cgp, &d_cgp_ext)) return false;
    cgp_ptr = d_cgp_ext.ptr;
    ghost_gid_ptr = g->vtx_halo.ghost_gid.ptr;
    n_ghost = g->vtx_halo.n_ghost;
  }

  int ext_len = loc + n_ghost;
  gpu::DevBuf<uint32_t> d_sup_ext(dc), d_loc_sup(dc);
  if (!d_sup_ext.ensure((size_t)ext_len) ||
      (ext_len > 0 &&
       cudaMemsetAsync(d_sup_ext.ptr, 0, (size_t)ext_len * sizeof(uint32_t), st) != cudaSuccess)) {
    return false;
  }
  int n_owned = (int)g->owned_ids.len;
  if (n_owned > 0 && g->n_loc_nets > 0) {
    k_kway_jet_suppress_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g->tau_net, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, g->owned_loc_net.ptr,
        g->owned_ptr.ptr, g->owned_data.ptr, owned_ext, d_net_has->ptr, d_net_two->ptr, cgp_ptr,
        d_sup_ext.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  const uint32_t* loc_sup_ptr = d_sup_ext.ptr;
  if (dc.nranks > 1) {
    if (!gpu::device_halo_push_or(dc, g->vtx_halo, d_sup_ext, &d_loc_sup)) return false;
    loc_sup_ptr = d_loc_sup.ptr;
  }

  ScratchBuf<int> d_moved;
  if (!d_moved.ensure(1, st) || cudaMemsetAsync(d_moved.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_kway_apply_wave_moves<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, d_loc_active.ptr, loc_sup_ptr, d_targets.ptr, g->part.ptr, d_moved.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, d_moved.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;
  *masks_valid = false;

  int glob_moved = loc_moved;
  if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  if (moved_out) *moved_out = glob_moved;
  return true;
}

}  // namespace

namespace gpu {

bool device_part_weights(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* w0_out,
                         int64_t* w1_out) {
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
    k_count_owned_sig_pins<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
        tot_owned, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, g.owned_ptr.ptr,
        g.owned_data.ptr, nullptr, part_ext_ptr, d_sig0.ptr, d_sig1.ptr);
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
    if (dc.nranks > 1 &&
        MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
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
          k_accum_hub_sig_local<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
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
                            const JetDegBuckets* buckets, const int* owned_ext, int* moved_out) {
  if (!g) return false;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;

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

  if (!(g->has_ghosts && g->ghost_bins == kDefaultGhostBins)) {
    if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, nullptr, owned_ext)) return false;
  }
  int64_t excess = std::max<int64_t>(1, ((over_p == 0) ? w0 : w1) - (int64_t)std::floor(cap));
  return select_bucket_prefix_step(dc, g, over_p, excess, /*gggp_mode=*/false,
                                   /*fallback_all=*/false, buckets, moved_out);
}

bool device_rebalance(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                      int* moved_out) {
  return rebalance_with_buckets(dc, g, params, nullptr, nullptr, moved_out);
}

bool device_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params) {
  if (!g) return false;
  if (g->n <= 1) return true;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;

  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;

  int64_t w0 = 0, w1 = 0, best_cut = 0;
  if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, &best_cut, d_owned_ext.ptr) ||
      !device_part_weights(dc, *g, &w0, &w1)) {
    return false;
  }
  int64_t tot = w0 + w1;
  double cap = (1.0 + params.eps) * (double)tot / 2.0;
  bool best_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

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

  for (int r = 0; r < rounds; ++r) {
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    int p_q10 = 1024;
    int ghost_bins = kDefaultGhostBins;
    if (params.pfanout && r < rounds - 1) {
      ghost_bins = 8;
      p_q10 = (r == 0) ? 512 : ((r == 1 && rounds >= 4) ? 768 : 1024);
    }

    int round_moved = 0, mv = 0;
    if (!run_jet_wave(dc, g, explore ? neg_floor : 1, params.seed ^ ((uint64_t)(r + 1) * 0x9e37ull),
                      p_q10, ghost_bins, &deg_buckets, d_owned_ext.ptr, &mv)) {
      return false;
    }
    round_moved += mv;
    if (mv > 0 || !best_bal) {
      int rmv = 0;
      if (!rebalance_with_buckets(dc, g, params, &deg_buckets, d_owned_ext.ptr, &rmv)) {
        return false;
      }
      round_moved += rmv;
    }

    // Positive-gain afterburner passes after rebalancing
    for (int ab = 0; ab < 2; ++ab) {
      int am = 0;
      if (!run_jet_wave(dc, g, 1, params.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull), 1024,
                        kDefaultGhostBins, &deg_buckets, d_owned_ext.ptr, &am)) {
        return false;
      }
      round_moved += am;
      if (am == 0) break;
      int rmv = 0;
      if (!rebalance_with_buckets(dc, g, params, &deg_buckets, d_owned_ext.ptr, &rmv)) {
        return false;
      }
      round_moved += rmv;
    }

    int64_t cur_cut = 0;
    if (!refresh_ghosts_impl(dc, g, kDefaultGhostBins, &cur_cut, d_owned_ext.ptr) ||
        !device_part_weights(dc, *g, &w0, &w1)) {
      return false;
    }
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    if ((bal && !best_bal) || (bal == best_bal && cur_cut < best_cut)) {
      best_bal = bal;
      best_cut = cur_cut;
      if (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      stale = 0;
    } else {
      if (!explore && cur_cut > best_cut && best_bal) {
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
        g->has_ghosts = false;
        g->ghost_bins = 0;
      }
      if (!explore || round_moved == 0) ++stale;
    }
    if (params.patience > 0 && stale >= params.patience) break;
  }

  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return refresh_ghosts_impl(dc, g, kDefaultGhostBins, nullptr, d_owned_ext.ptr);
}

bool device_kway_rebalance(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const RefineParams& params, int* moved_out) {
  if (!g || k < 2 || k > 64) return false;
  if (k == 2) return device_rebalance(dc, g, params, moved_out);
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;
  if (!device_ensure_net_plans(dc, g)) return false;
  DevBuf<int64_t> d_net_has(dc), d_net_two(dc);
  bool masks_valid = false;
  return kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, moved_out);
}

bool device_kway_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, int k,
                            const RefineParams& params) {
  if (!g || k < 2 || k > 64) return false;
  if (k == 2) return device_jet_refine(dc, g, params);
  if (g->n <= 1) return true;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;

  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;

  DevBuf<int64_t> d_net_has(dc), d_net_two(dc), d_pw(dc);
  std::vector<int64_t> h_pw;
  int64_t best_km1 = 0;
  if (!compute_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &best_km1, d_owned_ext.ptr) ||
      !compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) {
    return false;
  }
  bool masks_valid = true;

  int64_t tot_w = 0, max_pw = 0;
  for (int p = 0; p < k; ++p) {
    tot_w += h_pw[(size_t)p];
    max_pw = std::max(max_pw, h_pw[(size_t)p]);
  }
  double cap = (1.0 + params.eps) * (double)tot_w / (double)k;
  bool best_bal = ((double)max_pw <= cap + 1e-6);

  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;
  DevBuf<int> d_best_part(dc);
  if (!d_best_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  int neg_floor = -std::max(
      1, (int)std::ceil(std::sqrt((double)std::max<int64_t>(1, best_km1 / std::max(1, k - 1))) *
                        0.25));
  int rounds = std::max(2, params.rounds);
  int stale = 0;

  for (int r = 0; r < rounds; ++r) {
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    bool zero_gain = !explore && (g->n <= 2048) && (r < rounds - 1);
    int round_moved = 0, mv = 0;
    if (!run_kway_jet_wave(dc, g, k, explore ? neg_floor : (zero_gain ? 0 : 1),
                           /*strict_cap=*/zero_gain,
                           explore ? (cap * 1.08) : (zero_gain ? cap : (cap * 1.02)),
                           params.seed ^ ((uint64_t)(r + 1) * 0x9e37ull), d_pw, &d_net_has,
                           &d_net_two, &masks_valid, d_owned_ext.ptr, &mv)) {
      return false;
    }
    round_moved += mv;
    if (mv > 0 || !best_bal) {
      int rmv = 0;
      if (!kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, &rmv,
                               d_owned_ext.ptr)) {
        return false;
      }
      round_moved += rmv;
      if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
    }

    int max_ab = (g->n <= 2048) ? 4 : 2;
    for (int ab = 0; ab < max_ab; ++ab) {
      int am = 0;
      if (!run_kway_jet_wave(dc, g, k, 1, /*strict_cap=*/false, cap * 1.02,
                             params.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull), d_pw,
                             &d_net_has, &d_net_two, &masks_valid, d_owned_ext.ptr, &am)) {
        return false;
      }
      round_moved += am;
      if (am == 0) break;
      int rmv = 0;
      if (!kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, &rmv,
                               d_owned_ext.ptr)) {
        return false;
      }
      round_moved += rmv;
      if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
    }

    int64_t cur_km1 = 0;
    if (!compute_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr) ||
        !compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) {
      return false;
    }
    masks_valid = true;

    max_pw = 0;
    for (int p = 0; p < k; ++p) max_pw = std::max(max_pw, h_pw[(size_t)p]);
    bool bal = ((double)max_pw <= cap + 1e-6);

    if ((bal && !best_bal) || (bal == best_bal && cur_km1 < best_km1)) {
      best_bal = bal;
      best_km1 = cur_km1;
      if (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      stale = 0;
    } else {
      if (!explore && cur_km1 > best_km1 && best_bal) {
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
        masks_valid = false;
        if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
      }
      if (!explore || round_moved == 0) ++stale;
    }
    if (params.patience > 0 && stale >= params.patience) break;
  }

  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return true;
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

  // 100% GPU CTA-per-seed batched coarsest solver (zero CPU graph transfers)
  if (dc.nranks == 1 && g->hub_ids.len == 0 && g->n >= 2 && g->n <= 2048 &&
      g->owned_ids.len <= 500000) {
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
  if (g->nnets > 1000000 && dc.nranks > 1) starts = std::min(starts, 4);
  bool fine_waves = (g->nnets <= 50000);
  int max_steps = fine_waves ? 48 : 32;
  bool can_spectral = (g->n <= 8192 && g->nnets > 0);

  // Precompute global hypergraph vertex degrees & vw once for tiny spectral/dipole runs (n <= 8192)
  if (!device_ensure_net_plans(dc, g)) return false;
  DevBuf<double> d_spec_den(dc);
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
        cudaMemsetAsync(d_spec_den.ptr, 0, (size_t)g->n * sizeof(double), st) != cudaSuccess) {
      return false;
    }
    int n_owned = (int)g->owned_ids.len;
    int n_hubs = (int)g->hub_ids.len;
    int64_t tot_hp = (int64_t)g->hub_data.len;
    if (n_owned > 0) {
      k_diff_init_deg_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g->n, g->unit_net_w, g->owned_w.ptr, g->owned_ptr.ptr, g->owned_data.ptr,
          d_spec_den.ptr);
    }
    if (n_hubs > 0 && tot_hp > 0) {
      k_diff_init_deg_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
          tot_hp, n_hubs, g->n, g->unit_net_w, g->hub_w.ptr, g->hub_size.ptr, g->hub_ptr.ptr,
          g->hub_data.ptr, d_spec_den.ptr);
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

      // Initialize all local vertices in part 1 and place seed in part 0 on its owning rank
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

      // Grow part 0 via gain-ordered frontier waves until weight hits ~50%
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

bool device_init_bisect(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                        int nseeds) {
  return device_init_bisect_impl(dc, g, params, nseeds);
}

bool device_init_bisect_replicated(const DeviceComm& dc, DeviceDistGraph* g,
                                   const RefineParams& params, int nseeds, bool locked_part,
                                   const DeviceComm* self_dc_opt) {
  if (!g) return false;
  if (g->n <= 0) return true;

  bool can_rep = locked_part ? device_can_replicate_coarsest(dc, *g, 2048, 4000000LL)
                             : device_can_replicate_coarsest(dc, *g);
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
  bool replicated_copy = (dc.nranks > 1 || g->hub_ids.len > 0);
  if (replicated_copy) {
    sdc = self_dc_opt;
    if (!sdc) {
      if (!init_device_comm(MPI_COMM_SELF, &local_self_dc)) return false;
      sdc = &local_self_dc;
    }
    if (!device_replicate_graph(dc, *g, *sdc, &rep_storage)) return false;
    target_g = &rep_storage;
  }

  RefineParams rp_r = params;
  rp_r.seed = params.seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL);

  int64_t w0 = 0, w1 = 0, cut = 0;
  bool have_metrics = false;

  if (locked_part) {
    RefineParams crp = rp_r;
    if (target_g->n >= 2 && target_g->n <= 2048 && target_g->owned_ids.len <= 500000) {
      if (!solve_coarsest_batched_gpu(*sdc, target_g, params.eps, crp.seed, /*locked_part=*/true,
                                      &w0, &w1, &cut)) {
        return false;
      }
      have_metrics = true;
    } else {
      if (target_g->nnets > 1000000) crp.rounds = std::min(crp.rounds, 4);
      if (!device_jet_refine(*sdc, target_g, crp)) return false;
    }
  } else {
    int rank_seeds = nseeds;
    if (dc.nranks > 1 && target_g->owned_ids.len > 500000) {
      rank_seeds = (target_g->owned_data.len > 8000000) ? 3 : std::min(nseeds, 4);
    }
    if (!device_init_bisect_impl(*sdc, target_g, rp_r, rank_seeds, &w0, &w1, &cut)) {
      return false;
    }
    have_metrics = true;
  }

  if (dc.nranks <= 1) {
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

  if (!have_metrics) {
    if (!device_part_weights(*sdc, *target_g, &w0, &w1) ||
        !device_cut_connectivity(*sdc, *target_g, &cut)) {
      return false;
    }
  }
  double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
  bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

  int64_t loc_key[3] = {bal ? 0LL : 1LL, cut, std::abs(w0 - w1)};
  std::vector<int64_t> all_keys((size_t)dc.nranks * 3, 0);
  if (MPI_Allgather(loc_key, 3, MPI_LONG_LONG, all_keys.data(), 3, MPI_LONG_LONG, dc.comm) !=
      MPI_SUCCESS) {
    return false;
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
  if (!graph_v_range(dc.stream, *g, dc.rank, &v_lo, nullptr, &loc)) return false;
  DevBuf<int> d_bcast_part(dc);
  if (!d_bcast_part.ensure((size_t)g->n)) return false;
  if (dc.rank == best_rank && replicated_copy) {
    if (cudaStreamSynchronize(sdc->stream) != cudaSuccess ||
        cudaMemcpyAsync(d_bcast_part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      return false;
    }
  }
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

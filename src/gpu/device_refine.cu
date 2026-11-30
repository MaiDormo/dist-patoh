#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_refine.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kEvalWarpsPerBlock = 8;
constexpr int kEvalWarpThreads = kEvalWarpsPerBlock * 32;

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

__global__ void k_sum_part_weights(int loc, int v_lo, const int* __restrict__ vw,
                                   const int* __restrict__ part,
                                   unsigned long long* __restrict__ out2) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  int w = vw[v];
  if (w < 1) w = 1;
  int p = part[v] ? 1 : 0;
  atomicAdd(&out2[p], (unsigned long long)(uint32_t)w);
}

__global__ void k_count_owned_sig_pins(int64_t tot_pins, int n_owned, int n,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       const int* __restrict__ part, int* __restrict__ sig0,
                                       int* __restrict__ sig1) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int i = dev_upper_bound_seg(owned_ptr, n_owned, p);
  int v = owned_data[p];
  if (v < 0 || v >= n) return;
  if (part[v] == 0)
    atomicAdd(&sig0[i], 1);
  else
    atomicAdd(&sig1[i], 1);
}

__global__ void k_sum_cut_owned(int n_owned, int nnets, bool unit_net_w,
                                const int* __restrict__ net_w, const int* __restrict__ owned_ids,
                                const int* __restrict__ sig0, const int* __restrict__ sig1,
                                unsigned long long* __restrict__ cut_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (sig0[i] > 0 && sig1[i] > 0) {
    int e = owned_ids[i];
    int w = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
    if (w < 1) w = 1;
    atomicAdd(cut_out, (unsigned long long)(uint32_t)w);
  }
}

__global__ void k_accum_hub_sig_pins(int64_t tot_pins, int n_hubs, int nnets, int n,
                                     const int* __restrict__ hub_ids,
                                     const int64_t* __restrict__ hub_ptr,
                                     const int* __restrict__ hub_data,
                                     const int64_t* __restrict__ sh_slot_ptr,
                                     const int* __restrict__ part, int* __restrict__ sh_s01) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int e = hub_ids[hi];
  int v = hub_data[p];
  if (e < 0 || e >= nnets || v < 0 || v >= n) return;
  int si = (int)sh_slot_ptr[e];
  if (part[v] == 0)
    atomicAdd(&sh_s01[si * 2 + 0], 1);
  else
    atomicAdd(&sh_s01[si * 2 + 1], 1);
}

__global__ void k_sum_cut_hubs(int S, int rank, bool unit_net_w, const int* __restrict__ net_w,
                               const int* __restrict__ net_owner, const int* __restrict__ sh_net_id,
                               const int* __restrict__ sh_s01,
                               unsigned long long* __restrict__ cut_out) {
  int si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= S) return;
  int e = sh_net_id[si];
  if (net_owner[e] != rank) return;
  if (sh_s01[si * 2 + 0] > 0 && sh_s01[si * 2 + 1] > 0) {
    int w = (unit_net_w || !net_w) ? 1 : net_w[e];
    if (w < 1) w = 1;
    atomicAdd(cut_out, (unsigned long long)(uint32_t)w);
  }
}

__global__ void k_scatter_hub_sigs(int n_hubs, int nnets, const int* __restrict__ hub_ids,
                                   const int64_t* __restrict__ sh_slot_ptr,
                                   const int* __restrict__ sh_s01, int* __restrict__ hub_sig0,
                                   int* __restrict__ hub_sig1) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  int e = hub_ids[hi];
  if (e < 0 || e >= nnets) {
    hub_sig0[hi] = 0;
    hub_sig1[hi] = 0;
    return;
  }
  int si = (int)sh_slot_ptr[e];
  hub_sig0[hi] = sh_s01[si * 2 + 0];
  hub_sig1[hi] = sh_s01[si * 2 + 1];
}

__global__ void k_pack_owned_net_sigs(int n_owned, int cap, const int* __restrict__ owned_ids,
                                      const int* __restrict__ sig0, const int* __restrict__ sig1,
                                      uint32_t* __restrict__ net_sig_pk) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int e = owned_ids[i];
  int s0 = sig0[i];
  int s1 = sig1[i];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  net_sig_pk[e] = ((uint32_t)s0 << 16) | (uint32_t)s1;
}

__global__ void k_pack_hub_net_sigs(int S, int cap, const int* __restrict__ sh_net_id,
                                    const int* __restrict__ sh_s01,
                                    uint32_t* __restrict__ net_sig_pk) {
  int si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= S) return;
  int e = sh_net_id[si];
  int s0 = sh_s01[si * 2 + 0];
  int s1 = sh_s01[si * 2 + 1];
  if (s0 < 0) s0 = 0;
  if (s0 > cap) s0 = cap;
  if (s1 < 0) s1 = 0;
  if (s1 > cap) s1 = cap;
  net_sig_pk[e] = ((uint32_t)s0 << 16) | (uint32_t)s1;
}

__global__ void k_fill_ghost_slots(int64_t inc_len, int nnets, const int* __restrict__ inc_data,
                                   const uint32_t* __restrict__ net_sig_pk,
                                   uint8_t* __restrict__ g0_flat, uint8_t* __restrict__ g1_flat) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= inc_len) return;
  int e = inc_data[idx];
  if (e < 0 || e >= nnets) {
    g0_flat[idx] = 255;
    g1_flat[idx] = 255;
    return;
  }
  uint32_t pk = net_sig_pk[e];
  g0_flat[idx] = (uint8_t)(pk >> 16);
  g1_flat[idx] = (uint8_t)(pk & 0xffffu);
}

// ---------- Adaptive Gain Evaluation Kernels (Thread / Warp / Block per Vertex) ----------

template <bool kPfanout>
__device__ __forceinline__ void dev_accum_slot_gain(
    int p, int nnets, bool unit_net_w, const int* __restrict__ inc_data,
    const int* __restrict__ net_w, const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
    PfLut9 lut, int64_t j, int64_t& gain_acc, uint32_t& bnd_acc) {
  uint8_t s0 = g0[j], s1 = g1[j];
  if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1)) bnd_acc = 1u;
  if (s0 == 255 || s1 == 255) return;
  int e = inc_data[j];
  int64_t w = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1LL : (int64_t)net_w[e];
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

template <bool kPfanout>
__global__ void k_jet_eval_gains_thread(
    int loc, int v_lo, int nnets, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_data, const int* __restrict__ net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const int* __restrict__ part, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int p = part[v_lo + li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb; j < ne; ++j) {
    dev_accum_slot_gain<kPfanout>(p, nnets, unit_net_w, inc_data, net_w, g0, g1, lut, j, gain, bnd);
  }
  out_gains[li] = clamp_gain_i32(gain);
  out_bnd[li] = (uint8_t)bnd;
}

template <bool kPfanout>
__global__ void k_jet_eval_gains_warp(int loc, int v_lo, int nnets, bool unit_net_w,
                                      const int64_t* __restrict__ inc_ptr,
                                      const int* __restrict__ inc_data,
                                      const int* __restrict__ net_w, const uint8_t* __restrict__ g0,
                                      const uint8_t* __restrict__ g1, const int* __restrict__ part,
                                      PfLut9 lut, int* __restrict__ out_gains,
                                      uint8_t* __restrict__ out_bnd) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (li >= loc) return;
  int p = part[v_lo + li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb + lane; j < ne; j += 32) {
    dev_accum_slot_gain<kPfanout>(p, nnets, unit_net_w, inc_data, net_w, g0, g1, lut, j, gain, bnd);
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
    int loc, int v_lo, int nnets, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_data, const int* __restrict__ net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const int* __restrict__ part, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int li = blockIdx.x;
  if (li >= loc) return;
  int p = part[v_lo + li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain = 0;
  uint32_t bnd = 0u;
  for (int64_t j = nb + threadIdx.x; j < ne; j += blockDim.x) {
    dev_accum_slot_gain<kPfanout>(p, nnets, unit_net_w, inc_data, net_w, g0, g1, lut, j, gain, bnd);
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

__global__ void k_scatter_loc_cand_gains(int loc, int v_lo, uint64_t round_seed,
                                         const int* __restrict__ loc_active,
                                         const int* __restrict__ gains,
                                         int* __restrict__ loc_cand_gain,
                                         uint32_t* __restrict__ loc_cand_prio) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (loc_active[li]) {
    loc_cand_gain[li] = gains[li];
    loc_cand_prio[li] = (uint32_t)(dev_mix64(v_lo + li, round_seed) >> 32);
  } else {
    loc_cand_gain[li] = INT_MIN;
    loc_cand_prio[li] = UINT_MAX;
  }
}

__global__ void k_jet_suppress_owned(
    int n_owned, int nnets, int tau_net, int crit_lim,
    const uint32_t* __restrict__ net_size_sharded, const int* __restrict__ owned_ids,
    const int64_t* __restrict__ owned_ptr, const int* __restrict__ owned_data,
    const int* __restrict__ sig0, const int* __restrict__ sig1, const int* __restrict__ cand_gain,
    const uint32_t* __restrict__ cand_prio, uint32_t* __restrict__ suppressed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (sig0[i] > crit_lim && sig1[i] > crit_lim) return;
  int e = owned_ids[i];
  if (e < 0 || e >= nnets) return;
  int sz = (int)(net_size_sharded[e] & 0x7fffffffu);
  if (sz < 2 || sz > tau_net) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int best_u = -1;
  int best_g = INT_MIN;
  uint32_t best_p = UINT_MAX;
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    int ug = cand_gain[u];
    if (ug == INT_MIN) continue;
    uint32_t up = cand_prio[u];
    if (best_u < 0 || ug > best_g || (ug == best_g && up < best_p) ||
        (ug == best_g && up == best_p && u < best_u)) {
      best_u = u;
      best_g = ug;
      best_p = up;
    }
  }
  if (best_u < 0) return;
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u != best_u && cand_gain[u] != INT_MIN) suppressed[u] = 1u;
  }
}

__global__ void k_apply_wave_flips(int loc, int v_lo, const int* __restrict__ loc_active,
                                   const uint32_t* __restrict__ suppressed,
                                   int* __restrict__ loc_part, int* __restrict__ moved_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (loc_active[li] && suppressed[v_lo + li] == 0u) {
    loc_part[li] ^= 1;
    atomicAdd(moved_cnt, 1);
  }
}

__global__ void k_rebal_hist_and_tag(int loc, int v_lo, int over_p, const int* __restrict__ part,
                                     const int* __restrict__ vw, const int* __restrict__ gains,
                                     unsigned long long* __restrict__ loc_bw,
                                     int* __restrict__ out_bucket) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  if (part[v] != over_p) {
    out_bucket[li] = -1;
    return;
  }
  int b = dev_bucket_for_loss(-gains[li]);
  out_bucket[li] = b;
  int w = vw[v];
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

__global__ void k_rebal_gather_crit_w(int n_crit, int v_lo, const int* __restrict__ crit_li,
                                      const int* __restrict__ vw, int* __restrict__ crit_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_crit) return;
  int w = vw[v_lo + crit_li[i]];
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

__global__ void k_gggp_tag_frontier(int loc, int v_lo, bool fallback_all,
                                    const int* __restrict__ part, const uint8_t* __restrict__ bnd,
                                    const int* __restrict__ gains, const int* __restrict__ vw,
                                    unsigned long long* __restrict__ loc_bw,
                                    int* __restrict__ out_bucket) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  if (part[v] != 1 || (!fallback_all && bnd[li] == 0)) {
    out_bucket[li] = -1;
    return;
  }
  int b = dev_bucket_for_loss(-gains[li]);
  out_bucket[li] = b;
  int w = vw[v];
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

__global__ void k_diff_init_deg_owned(int n_owned, int n, int nnets, bool unit_net_w,
                                      const int* __restrict__ net_w,
                                      const int* __restrict__ owned_ids,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ owned_data,
                                      double* __restrict__ den) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (len < 2) return;
  int e = owned_ids[i];
  int wi = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
  double w = (wi > 1) ? (double)wi : 1.0;
  for (int64_t p = b; p < end; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) atomicAdd(&den[u], w);
  }
}

__global__ void k_diff_init_deg_hubs(int64_t tot_hp, int n_hubs, int n, int nnets, bool unit_net_w,
                                     const int* __restrict__ net_w,
                                     const uint32_t* __restrict__ net_size_sharded,
                                     const int* __restrict__ hub_ids,
                                     const int64_t* __restrict__ hub_ptr,
                                     const int* __restrict__ hub_data, double* __restrict__ den) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_hp) return;
  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int e = hub_ids[hi];
  int u = hub_data[p];
  if (e < 0 || e >= nnets || u < 0 || u >= n) return;
  int sz = (int)(net_size_sharded[e] & 0x7fffffffu);
  if (sz < 2) return;
  int wi = (unit_net_w || !net_w) ? 1 : net_w[e];
  double w = (wi > 1) ? (double)wi : 1.0;
  atomicAdd(&den[u], w);
}

__global__ void k_diff_step_owned(int n_owned, int n, int nnets, bool unit_net_w,
                                  const int* __restrict__ net_w, const int* __restrict__ owned_ids,
                                  const int64_t* __restrict__ owned_ptr,
                                  const int* __restrict__ owned_data, const double* __restrict__ x,
                                  double* __restrict__ num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (len < 2) return;
  int e = owned_ids[i];
  int wi = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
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

__global__ void k_diff_hub_sums(int64_t tot_hp, int n_hubs, int n, int nnets,
                                const int* __restrict__ hub_ids,
                                const int64_t* __restrict__ hub_ptr,
                                const int* __restrict__ hub_data,
                                const int64_t* __restrict__ sh_slot_ptr,
                                const double* __restrict__ x, double* __restrict__ hub_sum) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_hp) return;
  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int e = hub_ids[hi];
  int u = hub_data[p];
  if (e < 0 || e >= nnets || u < 0 || u >= n) return;
  atomicAdd(&hub_sum[(int)sh_slot_ptr[e]], x[u]);
}

__global__ void k_diff_step_hubs(
    int64_t tot_hp, int n_hubs, int n, int nnets, bool unit_net_w, const int* __restrict__ net_w,
    const uint32_t* __restrict__ net_size_sharded, const int* __restrict__ hub_ids,
    const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
    const int64_t* __restrict__ sh_slot_ptr, const double* __restrict__ hub_sum,
    const double* __restrict__ x, double* __restrict__ num) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_hp) return;
  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int e = hub_ids[hi];
  int u = hub_data[p];
  if (e < 0 || e >= nnets || u < 0 || u >= n) return;
  int sz = (int)(net_size_sharded[e] & 0x7fffffffu);
  if (sz < 2) return;
  int wi = (unit_net_w || !net_w) ? 1 : net_w[e];
  double w = (wi > 1) ? (double)wi : 1.0;
  double scale = w / (double)(sz - 1);
  double S = hub_sum[(int)sh_slot_ptr[e]];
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

__global__ void k_assign_prefix_part(int n, int64_t thresh, const int* __restrict__ svals,
                                     const int64_t* __restrict__ w_pref, int* __restrict__ part) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) part[svals[i]] = (w_pref[i] < thresh) ? 0 : 1;
}

// ---------- Host helpers ----------

bool fetch_v_range(cudaStream_t st, const gpu::DeviceDistGraph& g, int rank, int* v_lo, int* v_hi,
                   int* loc) {
  int vr[2] = {0, 0};
  if (g.v0.len >= (size_t)rank + 2) {
    if (cudaMemcpyAsync(vr, g.v0.ptr + rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  *v_lo = vr[0];
  *v_hi = vr[1];
  *loc = std::max(0, vr[1] - vr[0]);
  return true;
}

template <bool kPfanout>
bool launch_eval_gains(const gpu::DeviceDistGraph& g, cudaStream_t st, int loc, int v_lo,
                       PfLut9 lut, int* d_gains, uint8_t* d_bnd) {
  int64_t avg_deg = (loc > 0) ? ((int64_t)g.inc_data.len / loc) : 0;
  if (avg_deg >= 512) {
    k_jet_eval_gains_block<kPfanout><<<loc, kEvalWarpThreads, 0, st>>>(
        loc, v_lo, g.nnets, g.unit_net_w, g.inc_ptr.ptr, g.inc_data.ptr, g.net_w.ptr, g.g0_flat.ptr,
        g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
  } else if (avg_deg >= 32) {
    int wblocks = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_jet_eval_gains_warp<kPfanout><<<wblocks, kEvalWarpThreads, 0, st>>>(
        loc, v_lo, g.nnets, g.unit_net_w, g.inc_ptr.ptr, g.inc_data.ptr, g.net_w.ptr, g.g0_flat.ptr,
        g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
  } else {
    k_jet_eval_gains_thread<kPfanout><<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, g.nnets, g.unit_net_w, g.inc_ptr.ptr, g.inc_data.ptr, g.net_w.ptr, g.g0_flat.ptr,
        g.g1_flat.ptr, g.part.ptr, lut, d_gains, d_bnd);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool eval_gains_local(const gpu::DeviceDistGraph& g, cudaStream_t st, int loc, int v_lo, int p_q10,
                      ScratchBuf<int>* out_gains, ScratchBuf<uint8_t>* out_bnd) {
  if (!out_gains->ensure((size_t)loc, st) || !out_bnd->ensure((size_t)loc, st)) return false;
  if (loc <= 0) return true;
  if (p_q10 >= 1024 || g.inc_data.len == 0) {
    return launch_eval_gains<false>(g, st, loc, v_lo, PfLut9{}, out_gains->ptr, out_bnd->ptr);
  }
  return launch_eval_gains<true>(g, st, loc, v_lo, make_pf_lut(p_q10), out_gains->ptr,
                                 out_bnd->ptr);
}

bool compute_sharded_hub_sigs(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int* out_S,
                              ScratchBuf<int64_t>* out_sh_slot_ptr, ScratchBuf<int>* out_sh_net_id,
                              gpu::DevBuf<int>* out_sh_s01) {
  cudaStream_t st = dc.stream;
  if (!build_sharded_net_slots(st, g.nnets, g.net_size_sharded.ptr, out_S, out_sh_slot_ptr,
                               out_sh_net_id)) {
    return false;
  }
  int S = *out_S;
  if (S <= 0) return true;

  if (!out_sh_s01->ensure((size_t)S * 2) ||
      cudaMemsetAsync(out_sh_s01->ptr, 0, (size_t)S * 2 * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  int n_hubs = (int)g.hub_ids.len;
  int64_t tot_hp = (int64_t)g.hub_data.len;
  if (n_hubs > 0 && tot_hp > 0 && g.n > 0) {
    k_accum_hub_sig_pins<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
        tot_hp, n_hubs, g.nnets, g.n, g.hub_ids.ptr, g.hub_ptr.ptr, g.hub_data.ptr,
        out_sh_slot_ptr->ptr, g.part.ptr, out_sh_s01->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return gpu::device_allreduce_sum(dc, *out_sh_s01);
}

bool sync_loc_part_to_graph(const gpu::DeviceComm& dc, int loc, int v_lo,
                            const gpu::DevBuf<int>& d_loc_part, gpu::DeviceDistGraph* g) {
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (loc > 0 && cudaMemcpyAsync(g->part.ptr + v_lo, d_loc_part.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    return true;
  }
  gpu::DevBuf<int> d_full;
  if (!gpu::device_allgatherv(dc, d_loc_part, d_full)) return false;
  g->part = std::move(d_full);
  return true;
}

bool run_jet_wave(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int min_gain,
                  uint64_t round_seed, int p_q10, int bins, int* moved_out) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;

  if (!gpu::device_refresh_ghosts(dc, g, bins)) return false;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!fetch_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_loc_active, d_act_cnt;
  ScratchBuf<uint8_t> d_bnd;
  if (!eval_gains_local(*g, st, loc, v_lo, p_q10, &d_gains, &d_bnd) ||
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

  // Exchange dense active candidate gains & tie-break priorities across ranks
  gpu::DevBuf<int> d_loc_cgain, d_cand_gain;
  gpu::DevBuf<uint32_t> d_loc_cprio, d_cand_prio;
  if (!d_loc_cgain.ensure((size_t)loc) || !d_loc_cprio.ensure((size_t)loc)) return false;
  if (loc > 0) {
    k_scatter_loc_cand_gains<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, round_seed, d_loc_active.ptr, d_gains.ptr, d_loc_cgain.ptr, d_loc_cprio.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allgatherv(dc, d_loc_cgain, d_cand_gain) ||
      !gpu::device_allgatherv(dc, d_loc_cprio, d_cand_prio)) {
    return false;
  }

  // Parallel neighbor-conflict suppression over small owned nets
  gpu::DevBuf<uint32_t> d_suppressed;
  if (!d_suppressed.ensure((size_t)g->n) ||
      cudaMemsetAsync(d_suppressed.ptr, 0, (size_t)g->n * sizeof(uint32_t), st) != cudaSuccess) {
    return false;
  }
  int n_owned = (int)g->owned_ids.len;
  int crit_lim = (p_q10 < 1024) ? 3 : 2;
  if (n_owned > 0 && g->nnets > 0) {
    k_jet_suppress_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g->nnets, g->tau_net, crit_lim, g->net_size_sharded.ptr, g->owned_ids.ptr,
        g->owned_ptr.ptr, g->owned_data.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr, d_cand_gain.ptr,
        d_cand_prio.ptr, d_suppressed.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_max(dc, d_suppressed)) return false;

  // Flip surviving non-suppressed local movers and sync global part
  gpu::DevBuf<int> d_loc_part;
  ScratchBuf<int> d_moved;
  if (!d_loc_part.ensure((size_t)loc) || !d_moved.ensure(1, st) ||
      cudaMemsetAsync(d_moved.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (cudaMemcpyAsync(d_loc_part.ptr, g->part.ptr + v_lo, (size_t)loc * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    k_apply_wave_flips<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, d_loc_active.ptr, d_suppressed.ptr, d_loc_part.ptr, d_moved.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, d_moved.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (!sync_loc_part_to_graph(dc, loc, v_lo, d_loc_part, g)) return false;

  int glob_moved = loc_moved;
  if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool select_bucket_prefix_step(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int over_p,
                               int64_t excess_w, bool gggp_mode, bool fallback_all,
                               int* moved_out) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!fetch_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  ScratchBuf<int> d_gains, d_bucket;
  ScratchBuf<uint8_t> d_bnd;
  ScratchBuf<unsigned long long> d_loc_bw;
  if (!eval_gains_local(*g, st, loc, v_lo, 1024, &d_gains, &d_bnd) ||
      !d_bucket.ensure((size_t)loc, st) || !d_loc_bw.ensure(64, st) ||
      cudaMemsetAsync(d_loc_bw.ptr, 0, 64 * sizeof(unsigned long long), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (gggp_mode) {
      k_gggp_tag_frontier<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, fallback_all, g->part.ptr, d_bnd.ptr, d_gains.ptr, g->vw.ptr, d_loc_bw.ptr,
          d_bucket.ptr);
    } else {
      k_rebal_hist_and_tag<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, over_p, g->part.ptr, g->vw.ptr, d_gains.ptr, d_loc_bw.ptr, d_bucket.ptr);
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

  gpu::DevBuf<int> d_loc_part;
  ScratchBuf<int> d_moved_cnt, d_crit_cnt;
  if (!d_loc_part.ensure((size_t)loc) || !d_moved_cnt.ensure(1, st) || !d_crit_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_moved_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(d_crit_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (cudaMemcpyAsync(d_loc_part.ptr, g->part.ptr + v_lo, (size_t)loc * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    int strict_cut = found ? cutoff_b : 64;
    k_rebal_flip_strict<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, strict_cut, d_bucket.ptr, d_loc_part.ptr, d_moved_cnt.ptr, d_crit_cnt.ptr);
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
    k_rebal_gather_crit_w<<<grid_for(n_crit), kBlockSize, 0, st>>>(n_crit, v_lo, d_svals.ptr,
                                                                   g->vw.ptr, d_crit_w.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_crit_w.ptr, n_crit, &d_w_pref, nullptr)) {
      return false;
    }
    k_rebal_apply_crit<<<grid_for(n_crit), kBlockSize, 0, st>>>(
        n_crit, crit_budget, d_svals.ptr, d_w_pref.ptr, d_loc_part.ptr, d_moved_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, d_moved_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (!sync_loc_part_to_graph(dc, loc, v_lo, d_loc_part, g)) return false;

  int glob_moved = loc_moved;
  if (dc.nranks > 1) MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  if (moved_out) *moved_out = glob_moved;
  return true;
}

bool refresh_ghosts_impl(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int bins,
                         int64_t* opt_cut_out) {
  if (!g) return false;
  cudaStream_t st = dc.stream;
  int cap = std::max(2, bins);
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!fetch_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  g->loc = loc;

  int n_owned = (int)g->owned_ids.len;
  int64_t tot_owned = (int64_t)g->owned_data.len;
  if (!g->owned_sig0.ensure((size_t)n_owned) || !g->owned_sig1.ensure((size_t)n_owned) ||
      cudaMemsetAsync(g->owned_sig0.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(g->owned_sig1.ptr, 0, (size_t)n_owned * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (n_owned > 0 && tot_owned > 0 && g->n > 0) {
    k_count_owned_sig_pins<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
        tot_owned, n_owned, g->n, g->owned_ptr.ptr, g->owned_data.ptr, g->part.ptr,
        g->owned_sig0.ptr, g->owned_sig1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int S = 0;
  ScratchBuf<int64_t> d_sh_slot_ptr;
  ScratchBuf<int> d_sh_net_id;
  gpu::DevBuf<int> d_sh_s01;
  if (!compute_sharded_hub_sigs(dc, *g, &S, &d_sh_slot_ptr, &d_sh_net_id, &d_sh_s01)) {
    return false;
  }

  if (opt_cut_out) {
    gpu::DevBuf<int64_t> d_cut;
    if (!d_cut.ensure(1) || cudaMemsetAsync(d_cut.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (n_owned > 0) {
      k_sum_cut_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g->nnets, g->unit_net_w, g->net_w.ptr, g->owned_ids.ptr, g->owned_sig0.ptr,
          g->owned_sig1.ptr, reinterpret_cast<unsigned long long*>(d_cut.ptr));
    }
    if (S > 0) {
      k_sum_cut_hubs<<<grid_for(S), kBlockSize, 0, st>>>(
          S, dc.rank, g->unit_net_w, g->net_w.ptr, g->net_owner.ptr, d_sh_net_id.ptr, d_sh_s01.ptr,
          reinterpret_cast<unsigned long long*>(d_cut.ptr));
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_cut)) return false;
    if (cudaMemcpyAsync(opt_cut_out, d_cut.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  int n_hubs = (int)g->hub_ids.len;
  if (!g->hub_sig0.ensure((size_t)n_hubs) || !g->hub_sig1.ensure((size_t)n_hubs)) return false;
  if (n_hubs > 0 && S > 0) {
    k_scatter_hub_sigs<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, g->nnets, g->hub_ids.ptr,
                                                                d_sh_slot_ptr.ptr, d_sh_s01.ptr,
                                                                g->hub_sig0.ptr, g->hub_sig1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else if (n_hubs > 0) {
    if (cudaMemsetAsync(g->hub_sig0.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(g->hub_sig1.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess) {
      return false;
    }
  }

  if (g->nnets > 0) {
    gpu::DevBuf<uint32_t> d_net_sig_pk;
    if (!d_net_sig_pk.ensure((size_t)g->nnets) ||
        cudaMemsetAsync(d_net_sig_pk.ptr, 0, (size_t)g->nnets * sizeof(uint32_t), st) !=
            cudaSuccess) {
      return false;
    }
    if (n_owned > 0) {
      k_pack_owned_net_sigs<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, cap, g->owned_ids.ptr, g->owned_sig0.ptr, g->owned_sig1.ptr, d_net_sig_pk.ptr);
    }
    if (S > 0) {
      k_pack_hub_net_sigs<<<grid_for(S), kBlockSize, 0, st>>>(S, cap, d_sh_net_id.ptr, d_sh_s01.ptr,
                                                              d_net_sig_pk.ptr);
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_max(dc, d_net_sig_pk)) {
      return false;
    }

    size_t inc_len = g->inc_data.len;
    if (!g->g0_flat.ensure(inc_len) || !g->g1_flat.ensure(inc_len)) return false;
    if (inc_len > 0) {
      k_fill_ghost_slots<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
          (int64_t)inc_len, g->nnets, g->inc_data.ptr, d_net_sig_pk.ptr, g->g0_flat.ptr,
          g->g1_flat.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    g->g0_flat.reset();
    g->g1_flat.reset();
  }

  g->has_ghosts = true;
  return true;
}

// GPU pseudo-peripheral seed finder: BFS from r0 via ghost net signatures, returns a uniformly
// selected vertex from the farthest reached frontier so GGGP cuts boundary chords on meshes.
bool find_peripheral_seed_gpu(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int r0,
                              uint64_t bfs_seed, int* seed_out) {
  cudaStream_t st = dc.stream;
  *seed_out = r0;
  if (g->n <= 2 || g->nnets <= 0) return true;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!fetch_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  k_fill_part_const<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 1, g->part.ptr);
  k_set_single_vertex<<<1, 1, 0, st>>>(r0, 0, g->part.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  gpu::DevBuf<int> d_loc_part;
  ScratchBuf<int> d_cnt;
  ScratchBuf<unsigned long long> d_best_kv;
  if (!d_loc_part.ensure((size_t)loc) || !d_cnt.ensure(1, st) || !d_best_kv.ensure(1, st)) {
    return false;
  }
  if (loc > 0 && cudaMemcpyAsync(d_loc_part.ptr, g->part.ptr + v_lo, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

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
          loc, v_lo, bfs_seed ^ (uint64_t)hop, g->inc_ptr.ptr, g->g0_flat.ptr, d_loc_part.ptr,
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
    if (!sync_loc_part_to_graph(dc, loc, v_lo, d_loc_part, g)) return false;
  }
  *seed_out = farthest;
  return true;
}

// GPU Hypergraph Normalized Laplacian Diffusion (Fiedler or Harmonic Dipole between (s0, s1)).
// Produces a smooth 1D spectral ordering on GPU and selects the lowest-cut balanced prefix split.
bool run_spectral_bisect_gpu(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, bool dipole,
                             int s0, int s1, uint64_t seed, double eps,
                             const gpu::DevBuf<double>& d_den, int S,
                             const ScratchBuf<int64_t>& d_sh_slot_ptr) {
  cudaStream_t st = dc.stream;
  int n = g->n;
  int n_owned = (int)g->owned_ids.len;
  int n_hubs = (int)g->hub_ids.len;
  int64_t tot_hp = (int64_t)g->hub_data.len;

  ScratchBuf<double> d_x;
  gpu::DevBuf<double> d_num, d_hub_sum;
  if (!d_x.ensure((size_t)n, st) || !d_num.ensure((size_t)n)) return false;
  if (S > 0 && !d_hub_sum.ensure((size_t)S)) return false;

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
          n_owned, n, g->nnets, g->unit_net_w, g->net_w.ptr, g->owned_ids.ptr, g->owned_ptr.ptr,
          g->owned_data.ptr, d_x.ptr, d_num.ptr);
    }
    if (S > 0) {
      if (cudaMemsetAsync(d_hub_sum.ptr, 0, (size_t)S * sizeof(double), st) != cudaSuccess) {
        return false;
      }
      if (n_hubs > 0 && tot_hp > 0) {
        k_diff_hub_sums<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, n, g->nnets, g->hub_ids.ptr, g->hub_ptr.ptr, g->hub_data.ptr,
            d_sh_slot_ptr.ptr, d_x.ptr, d_hub_sum.ptr);
      }
      if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_hub_sum)) {
        return false;
      }
      if (n_hubs > 0 && tot_hp > 0) {
        k_diff_step_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, n, g->nnets, g->unit_net_w, g->net_w.ptr, g->net_size_sharded.ptr,
            g->hub_ids.ptr, g->hub_ptr.ptr, g->hub_data.ptr, d_sh_slot_ptr.ptr, d_hub_sum.ptr,
            d_x.ptr, d_num.ptr);
      }
    }
    if (cudaGetLastError() != cudaSuccess || !gpu::device_allreduce_sum(dc, d_num)) return false;

    k_diff_jacobi_update<<<grid_for(n), kBlockSize, 0, st>>>(n, dipole, s0, s1, d_den.ptr,
                                                             d_num.ptr, d_x.ptr);
    if (!dipole) {
      k_diff_orth_norm_block<<<1, kBlockSize, 0, st>>>(n, g->vw.ptr, d_x.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Sort vertices by spectral coordinate x and test 3 balanced prefix cuts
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
  k_gather_sorted_vw<<<grid_for(n), kBlockSize, 0, st>>>(n, d_svals.ptr, g->vw.ptr, d_sw.ptr);
  int64_t tot_w = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_sw.ptr, n, &d_w_pref, &tot_w)) {
    return false;
  }

  double fracs[3] = {0.5, std::max(0.05, 0.5 - 0.35 * eps), std::min(0.95, 0.5 + 0.35 * eps)};
  int64_t best_thresh = tot_w / 2;
  int64_t best_cut = std::numeric_limits<int64_t>::max();
  for (int ti = 0; ti < 3; ++ti) {
    int64_t th = std::max<int64_t>(1, (int64_t)(fracs[ti] * (double)tot_w));
    k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, th, d_svals.ptr, d_w_pref.ptr,
                                                             g->part.ptr);
    int64_t cut = 0;
    if (cudaGetLastError() != cudaSuccess || !gpu::device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    if (cut < best_cut) {
      best_cut = cut;
      best_thresh = th;
    }
  }
  k_assign_prefix_part<<<grid_for(n), kBlockSize, 0, st>>>(n, best_thresh, d_svals.ptr,
                                                           d_w_pref.ptr, g->part.ptr);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

namespace gpu {

bool device_part_weights(const DeviceComm& dc, const DeviceDistGraph& g, int64_t* w0_out,
                         int64_t* w1_out) {
  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!fetch_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  DevBuf<int64_t> d_pw;
  if (!d_pw.ensure(2) || cudaMemsetAsync(d_pw.ptr, 0, 2 * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_part_weights<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, g.vw.ptr, g.part.ptr, reinterpret_cast<unsigned long long*>(d_pw.ptr));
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

  DevBuf<int64_t> d_cut;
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
        tot_owned, n_owned, g.n, g.owned_ptr.ptr, g.owned_data.ptr, g.part.ptr, d_sig0.ptr,
        d_sig1.ptr);
    k_sum_cut_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.nnets, g.unit_net_w, g.net_w.ptr, g.owned_ids.ptr, d_sig0.ptr, d_sig1.ptr,
        reinterpret_cast<unsigned long long*>(d_cut.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int S = 0;
  ScratchBuf<int64_t> d_sh_slot_ptr;
  ScratchBuf<int> d_sh_net_id;
  DevBuf<int> d_sh_s01;
  if (!compute_sharded_hub_sigs(dc, g, &S, &d_sh_slot_ptr, &d_sh_net_id, &d_sh_s01)) return false;
  if (S > 0) {
    k_sum_cut_hubs<<<grid_for(S), kBlockSize, 0, st>>>(
        S, dc.rank, g.unit_net_w, g.net_w.ptr, g.net_owner.ptr, d_sh_net_id.ptr, d_sh_s01.ptr,
        reinterpret_cast<unsigned long long*>(d_cut.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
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

bool device_rebalance(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                      int* moved_out) {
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

  if (!device_refresh_ghosts(dc, g, params.bins)) return false;
  int64_t excess = std::max<int64_t>(1, ((over_p == 0) ? w0 : w1) - (int64_t)std::floor(cap));
  return select_bucket_prefix_step(dc, g, over_p, excess, /*gggp_mode=*/false,
                                   /*fallback_all=*/false, moved_out);
}

bool device_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                       int* moved_out) {
  if (!g) return false;
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;
  cudaStream_t st = dc.stream;

  int64_t w0 = 0, w1 = 0, best_cut = 0;
  if (!refresh_ghosts_impl(dc, g, params.bins, &best_cut) ||
      !device_part_weights(dc, *g, &w0, &w1)) {
    return false;
  }
  int64_t tot = w0 + w1;
  double cap = (1.0 + params.eps) * (double)tot / 2.0;
  bool best_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

  DevBuf<int> d_best_part;
  if (!d_best_part.ensure((size_t)g->n) ||
      cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

  int neg_floor =
      -std::max(1, (int)std::ceil(std::sqrt((double)std::max<int64_t>(1, best_cut)) * 0.25));
  int rounds = std::max(2, params.rounds);
  int total_moved = 0;
  int stale = 0;

  for (int r = 0; r < rounds; ++r) {
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    int p_q10 = 1024;
    int ghost_bins = params.bins;
    if (params.pfanout && r < rounds - 1) {
      ghost_bins = std::max(params.bins, 8);
      p_q10 = (r == 0) ? 512 : ((r == 1 && rounds >= 4) ? 768 : 1024);
    }

    int round_moved = 0, mv = 0;
    if (!run_jet_wave(dc, g, explore ? neg_floor : 1, params.seed ^ ((uint64_t)(r + 1) * 0x9e37ull),
                      p_q10, ghost_bins, &mv)) {
      return false;
    }
    round_moved += mv;
    if (mv > 0 || !best_bal) {
      int rmv = 0;
      if (!device_rebalance(dc, g, params, &rmv)) return false;
      round_moved += rmv;
    }

    // Positive-gain afterburner passes after rebalancing
    for (int ab = 0; ab < 2; ++ab) {
      int am = 0;
      if (!run_jet_wave(dc, g, 1, params.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull), 1024,
                        params.bins, &am)) {
        return false;
      }
      round_moved += am;
      if (am == 0) break;
      int rmv = 0;
      if (!device_rebalance(dc, g, params, &rmv)) return false;
      round_moved += rmv;
    }
    total_moved += round_moved;

    int64_t cur_cut = 0;
    if (!refresh_ghosts_impl(dc, g, params.bins, &cur_cut) ||
        !device_part_weights(dc, *g, &w0, &w1)) {
      return false;
    }
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    if ((bal && !best_bal) || (bal == best_bal && cur_cut < best_cut)) {
      best_bal = bal;
      best_cut = cur_cut;
      if (cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      stale = 0;
    } else {
      if (!explore && cur_cut > best_cut && best_bal) {
        if (cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)g->n * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      }
      if (!explore || round_moved == 0) ++stale;
    }
    if (params.patience > 0 && stale >= params.patience) break;
  }

  g->part = std::move(d_best_part);
  if (moved_out) *moved_out = total_moved;
  return device_refresh_ghosts(dc, g, params.bins);
}

bool device_init_bisect(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                        int nseeds) {
  if (!g) return false;
  if (g->n <= 0) return true;
  cudaStream_t st = dc.stream;

  if (!g->part.ensure((size_t)g->n)) return false;
  if (g->n == 1) {
    return cudaMemsetAsync(g->part.ptr, 0, sizeof(int), st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
  }

  DevBuf<int> d_best_part;
  if (!d_best_part.ensure((size_t)g->n)) return false;
  bool have_best = false, best_bal = false;
  int64_t best_cut = std::numeric_limits<int64_t>::max();

  int starts = std::max(1, nseeds);
  if (g->nnets > 1000000) starts = std::min(starts, 4);
  bool fine_waves = (g->nnets <= 50000);
  int max_steps = fine_waves ? 48 : 32;
  bool can_spectral = (g->n <= 8192 && g->nnets > 0);

  // Precompute global hypergraph vertex degrees and sharded hub slots once for spectral/dipole runs
  DevBuf<double> d_spec_den;
  ScratchBuf<int64_t> d_spec_sh_slot;
  ScratchBuf<int> d_spec_sh_ids;
  int spec_S = 0;
  if (can_spectral) {
    if (!build_sharded_net_slots(st, g->nnets, g->net_size_sharded.ptr, &spec_S, &d_spec_sh_slot,
                                 &d_spec_sh_ids) ||
        !d_spec_den.ensure((size_t)g->n) ||
        cudaMemsetAsync(d_spec_den.ptr, 0, (size_t)g->n * sizeof(double), st) != cudaSuccess) {
      return false;
    }
    int n_owned = (int)g->owned_ids.len;
    int n_hubs = (int)g->hub_ids.len;
    int64_t tot_hp = (int64_t)g->hub_data.len;
    if (n_owned > 0) {
      k_diff_init_deg_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g->n, g->nnets, g->unit_net_w, g->net_w.ptr, g->owned_ids.ptr, g->owned_ptr.ptr,
          g->owned_data.ptr, d_spec_den.ptr);
    }
    if (n_hubs > 0 && tot_hp > 0) {
      k_diff_init_deg_hubs<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
          tot_hp, n_hubs, g->n, g->nnets, g->unit_net_w, g->net_w.ptr, g->net_size_sharded.ptr,
          g->hub_ids.ptr, g->hub_ptr.ptr, g->hub_data.ptr, d_spec_den.ptr);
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
                                   spec_S, d_spec_sh_slot)) {
        return false;
      }
    } else if (use_fiedler) {
      if (!run_spectral_bisect_gpu(dc, g, /*dipole=*/false, 0, 0, h, params.eps, d_spec_den, spec_S,
                                   d_spec_sh_slot)) {
        return false;
      }
    } else {
      int seed_v = r0;
      if (s % 2 == 0) {
        if (!find_peripheral_seed_gpu(dc, g, r0, h, &seed_v)) return false;
      }

      // Initialize all vertices in part 1 and place seed in part 0
      k_fill_part_const<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 1, g->part.ptr);
      k_set_single_vertex<<<1, 1, 0, st>>>(seed_v, 0, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;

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
                                       /*fallback_all=*/false, &mv)) {
          return false;
        }
        if (mv == 0) {
          if (!select_bucket_prefix_step(dc, g, 1, rem, /*gggp_mode=*/true,
                                         /*fallback_all=*/true, &mv)) {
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
    if (!have_best || (bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      have_best = true;
      best_bal = bal;
      best_cut = cut;
      if (cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
  }

  g->part = std::move(d_best_part);
  return device_refresh_ghosts(dc, g, params.bins);
}

}  // namespace gpu

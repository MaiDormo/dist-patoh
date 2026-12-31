#include "gpu/device_refine_fm.hpp"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_refine_fm_internal.cuh"
#include "gpu/device_refine_internal.cuh"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::build_csr_ptr_from_i32;
using detail::build_jet_deg_buckets;
using detail::dev_mix64;
using detail::graph_v_range;
using detail::grid_for;
using detail::JetDegBuckets;
using detail::kBlockSize;
using detail::kway_rebalance_with_state;
using detail::ScratchBuf;
using detail::sync_kway_net_masks;
using detail::sync_kway_pw;
using namespace fm_internal;

// ============================================================================
// Phase 2: Direct K-Way (2 < k <= 64, km1 Objective) Hub-Aware Localized FM
// ============================================================================

__global__ void k_extract_kway_seeds_warp(
    int loc, int v_lo, int k, int n_loc_nets, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const int64_t* __restrict__ net_has, const int64_t* __restrict__ net_two,
    const uint8_t* __restrict__ loc_is_hub, const int* __restrict__ part, uint64_t seed,
    uint8_t* __restrict__ is_seed, uint64_t* __restrict__ seed_key, int* __restrict__ seed_cnt) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= loc) return;
  int li = warp_id;

  int64_t b = inc_ptr[li];
  int64_t e = inc_ptr[li + 1];
  int64_t deg = e - b;
  if (deg <= 0 || deg > kFmKwayMaxVtxDeg) {
    if (lane == 0) is_seed[li] = 0u;
    return;
  }

  int from = part[li];
  if (from < 0 || from >= k) from = 0;
  uint64_t fbit = 1ULL << from;
  uint32_t crit1 = 0u;
  uint32_t le64_cut = 0u;
  int64_t crit_w = 0;

  for (int64_t j = b + lane; j < e; j += 32) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    uint64_t nh = (uint64_t)net_has[le];
    if (__popcll(nh) < 2) continue;
    if (loc_is_hub[le] == 0u) le64_cut = 1u;
    uint64_t nt = (uint64_t)net_two[le];
    if ((nh & fbit) && !(nt & fbit)) {
      crit1 = 1u;
      int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
      if (w < 1) w = 1;
      crit_w += w;
    }
  }

  unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    crit1 |= __shfl_down_sync(mask, crit1, off);
    le64_cut |= __shfl_down_sync(mask, le64_cut, off);
    crit_w += __shfl_down_sync(mask, crit_w, off);
  }

  if (lane == 0) {
    uint8_t s = (crit1 || le64_cut) ? 1u : 0u;
    is_seed[li] = s;
    if (s) {
      uint64_t tier = crit1 ? 0ULL : 1ULL;
      int64_t cw = crit_w;
      if (cw > 1000000000LL) cw = 1000000000LL;
      uint64_t inv_w = (uint64_t)(1000000000LL - cw);
      uint64_t h = dev_mix64(v_lo + li, seed) & 0x3fffffffULL;
      seed_key[li] = (tier << 62) | (inv_w << 30) | h;
      atomicAdd(seed_cnt, 1);
    }
  }
}

__global__ void k_check_wave_need_excl(int64_t n_runs, int k, const int64_t* __restrict__ run_ptr,
                                       const uint64_t* __restrict__ uniq_keys,
                                       const int64_t* __restrict__ wp_v_ptr,
                                       const int* __restrict__ wp_v_loc,
                                       const int* __restrict__ part, int* __restrict__ need_excl) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_runs) return;
  int64_t rb = run_ptr[r];
  int64_t re = run_ptr[r + 1];
  if (re - rb < 2) return;
  uint64_t k0 = uniq_keys[rb];
  int wp = (int)(k0 >> 40);
  int64_t vbase = wp_v_ptr[wp];
  uint64_t in_ge1 = 0ULL;
  for (int64_t i = rb; i < re; ++i) {
    int pv = (int)(uniq_keys[i] & 0xffULL);
    int p = part[wp_v_loc[vbase + pv]];
    if (p < 0 || p >= k) p = 0;
    uint64_t b = 1ULL << p;
    if (in_ge1 & b) {
      atomicExch(need_excl, 1);
      return;
    }
    in_ge1 |= b;
  }
}

__global__ void k_mask_wave_verts_neg1(int tot_wv, const int* __restrict__ wp_v_loc,
                                       int* __restrict__ part) {
  int wv = blockIdx.x * blockDim.x + threadIdx.x;
  if (wv < tot_wv) part[wp_v_loc[wv]] = -1;
}

__global__ void k_classify_and_fold_kway(
    int64_t n_runs, int k, bool unit_net_w, const int64_t* __restrict__ run_ptr,
    const uint64_t* __restrict__ uniq_keys, const int64_t* __restrict__ wp_v_ptr,
    const int* __restrict__ wp_v_loc, const int* __restrict__ part,
    const int64_t* __restrict__ net_has, const int64_t* __restrict__ net_two,
    const int64_t* __restrict__ net_has_excl, const int* __restrict__ loc_net_w,
    int64_t* __restrict__ v_ext_save, int* __restrict__ run_keep, int* __restrict__ run_wp,
    int* __restrict__ run_w, uint64_t* __restrict__ run_eh, int* __restrict__ wp_net_cnt) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_runs) return;
  int64_t rb = run_ptr[r];
  int64_t re = run_ptr[r + 1];
  int64_t rlen = re - rb;
  uint64_t k0 = uniq_keys[rb];
  int wp = (int)(k0 >> 40);
  int le = (int)((k0 >> 8) & 0xffffffffULL);

  uint64_t nh = (uint64_t)net_has[le];
  uint64_t nt = (uint64_t)net_two[le];
  uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int w = (unit_net_w || !loc_net_w) ? 1 : loc_net_w[le];
  if (w < 1) w = 1;

  int64_t vbase = wp_v_ptr[wp];
  if (rlen == 1) {
    int pv = (int)(k0 & 0xffULL);
    int wv = (int)(vbase + pv);
    int p = part[wp_v_loc[wv]];
    if (p < 0 || p >= k) p = 0;
    uint64_t pbit = 1ULL << p;
    uint64_t eh = (nh & ~pbit) | (nt & pbit);
    if (eh != 0ULL && eh != full_mask) {
      int64_t* dst = v_ext_save + (int64_t)wv * k;
      while (eh) {
        int q = __ffsll((long long)eh) - 1;
        eh &= (eh - 1ULL);
        atomic_add_i64(&dst[q], (int64_t)w);
      }
    }
    run_keep[r] = 0;
    return;
  }

  uint64_t in_ge1 = 0ULL;
  uint64_t in_ge2 = 0ULL;
  for (int64_t i = rb; i < re; ++i) {
    int pv = (int)(uniq_keys[i] & 0xffULL);
    int p = part[wp_v_loc[vbase + pv]];
    if (p < 0 || p >= k) p = 0;
    uint64_t b = 1ULL << p;
    in_ge2 |= (in_ge1 & b);
    in_ge1 |= b;
  }
  uint64_t in_eq1 = in_ge1 & ~in_ge2;
  uint64_t nhe = (net_has_excl && in_ge2 != 0ULL) ? (uint64_t)net_has_excl[le] : 0ULL;
  uint64_t eh = (nh & ~in_ge1) | (nt & in_eq1) | (nhe & in_ge2);
  if (eh == full_mask) {
    run_keep[r] = 0;
    return;
  }
  run_keep[r] = 1;
  run_wp[r] = wp;
  run_w[r] = w;
  run_eh[r] = eh;
  atomicAdd(&wp_net_cnt[wp], 1);
}

__global__ void k_compact_live_nets_kway(
    int64_t n_runs, const int* __restrict__ run_keep, const int64_t* __restrict__ keep_scan,
    const int64_t* __restrict__ run_ptr, const int* __restrict__ run_wp,
    const int* __restrict__ run_w, const uint64_t* __restrict__ run_eh,
    int* __restrict__ live_src_run, int* __restrict__ pnet_wp, int* __restrict__ pnet_w,
    uint64_t* __restrict__ pnet_eh, int* __restrict__ pnet_deg) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_runs || !run_keep[r]) return;
  int me = (int)keep_scan[r];
  live_src_run[me] = (int)r;
  pnet_wp[me] = run_wp[r];
  pnet_w[me] = run_w[r];
  pnet_eh[me] = run_eh[r];
  pnet_deg[me] = (int)(run_ptr[r + 1] - run_ptr[r]);
}

__global__ void k_init_live_kway_incnt(int n_live, int k, const int* __restrict__ pnet_wp,
                                       const int64_t* __restrict__ wp_v_ptr,
                                       const int* __restrict__ wp_v_loc,
                                       const int* __restrict__ part,
                                       const int64_t* __restrict__ pnet_pin_ptr,
                                       const uint8_t* __restrict__ pnet_pins,
                                       uint8_t* __restrict__ pnet_in_cnt) {
  int me = blockIdx.x * blockDim.x + threadIdx.x;
  if (me >= n_live) return;
  int64_t vbase = wp_v_ptr[pnet_wp[me]];
  uint8_t* ic = pnet_in_cnt + (int64_t)me * k;
  int64_t pb = pnet_pin_ptr[me], pe = pnet_pin_ptr[me + 1];
  for (int64_t pi = pb; pi < pe; ++pi) {
    int pv = (int)pnet_pins[pi];
    int p = part[wp_v_loc[vbase + pv]];
    if (p >= 0 && p < k && ic[p] < 255) ic[p] = (uint8_t)(ic[p] + 1);
  }
}

__global__ void k_pocket_fm_kway(
    int B_w, int k, int max_stale, uint64_t wave_seed, const int64_t* __restrict__ commit_slack_in,
    const int64_t* __restrict__ wp_v_ptr, const int* __restrict__ wp_v_loc,
    const int* __restrict__ vw, const int* __restrict__ part_in,
    const int64_t* __restrict__ v_ext_save, const int* __restrict__ pnet_w,
    const uint64_t* __restrict__ pnet_eh, uint8_t* __restrict__ pnet_in_cnt,
    const int64_t* __restrict__ pnet_pin_ptr, const uint8_t* __restrict__ pnet_pins,
    const int64_t* __restrict__ pv_net_ptr, const int* __restrict__ pv_nets,
    int* __restrict__ part_out, int* __restrict__ out_moves, int64_t* __restrict__ out_gain) {
  __shared__ uint8_t sm_part[kFmBlockSize];
  __shared__ uint8_t sm_locked[kFmBlockSize];
  __shared__ uint32_t sm_dirty[kFmBlockSize];
  __shared__ uint8_t sm_dirty_list[kFmBlockSize];
  __shared__ uint8_t sm_hist_v[kFmBlockSize];
  __shared__ uint8_t sm_hist_to[kFmBlockSize];
  __shared__ int sm_vw[kFmBlockSize];
  __shared__ int8_t sm_best_to[kFmBlockSize];
  __shared__ int64_t sm_best_gain[kFmBlockSize];
  __shared__ int64_t sm_dw[64];
  __shared__ int64_t sm_commit_slack[64];
  __shared__ int64_t sm_temp_slack[64];
  __shared__ int64_t sm_rg[kFmBlockSize / 32];
  __shared__ int sm_rv[kFmBlockSize / 32];
  __shared__ int8_t sm_rto[kFmBlockSize / 32];
  __shared__ uint64_t sm_rt[kFmBlockSize / 32];
  __shared__ int64_t sm_tot_w, sm_max_vw, sm_cum_gain, sm_best_tot_gain;
  __shared__ int sm_n_over, sm_best_step, sm_stale, sm_stop, sm_best_v, sm_n_dirty;
  __shared__ uint8_t sm_best_from, sm_best_mv_to;

  int wp = blockIdx.x;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  if (wp >= B_w) return;

  int64_t v_lo_p = wp_v_ptr[wp];
  int64_t v_hi_p = wp_v_ptr[wp + 1];
  int P = (int)(v_hi_p - v_lo_p);
  if (P <= 0) {
    if (tid == 0) {
      out_moves[wp] = 0;
      out_gain[wp] = 0;
    }
    return;
  }
  if (P > kFmMaxPocketV) P = kFmMaxPocketV;

  if (tid == 0) {
    sm_tot_w = 0;
    sm_max_vw = 1;
    sm_cum_gain = 0;
    sm_best_tot_gain = 0;
    sm_n_over = 0;
    sm_best_step = 0;
    sm_stale = 0;
    sm_stop = 0;
  }
  if (tid < k) {
    sm_dw[tid] = 0;
    sm_commit_slack[tid] = commit_slack_in[tid];
  }
  __syncthreads();

  if (tid < P) {
    int li = wp_v_loc[v_lo_p + tid];
    int p = part_in[li];
    if (p < 0 || p >= k) p = 0;
    int w = dev_vw_pos(vw, li);
    sm_part[tid] = (uint8_t)p;
    sm_locked[tid] = 0u;
    sm_dirty[tid] = 1u;
    sm_vw[tid] = w;
    sm_best_to[tid] = -1;
    sm_best_gain[tid] = LLONG_MIN;
    atomic_add_i64(&sm_tot_w, (int64_t)w);
    atomicMax(reinterpret_cast<unsigned long long*>(&sm_max_vw), (unsigned long long)w);
  }
  __syncthreads();

  if (tid < k) {
    int64_t cs = sm_commit_slack[tid];
    sm_temp_slack[tid] = ((cs > sm_max_vw) ? cs : sm_max_vw) + sm_tot_w / 4;
  }
  __syncthreads();

  uint64_t pseed = wave_seed ^ ((uint64_t)(wp + 1) * 0xbf58476d1ce4e5b9ULL);
  int n_warps = kFmBlockSize >> 5;

  for (int step = 0; step < P; ++step) {
    if (tid == 0) sm_n_dirty = 0;
    __syncthreads();

    if (tid < P && !sm_locked[tid]) {
      bool need = (sm_dirty[tid] != 0u);
      int8_t bt = sm_best_to[tid];
      if (!need) {
        if (bt < 0) {
          need = true;
        } else if (sm_dw[bt] + (int64_t)sm_vw[tid] > sm_temp_slack[bt]) {
          need = true;
        }
      }
      if (need) {
        int idx = atomicAdd(&sm_n_dirty, 1);
        sm_dirty_list[idx] = (uint8_t)tid;
      }
    }
    __syncthreads();

    int n_dirty = sm_n_dirty;
    for (int di = wid; di < n_dirty; di += n_warps) {
      int pv = (int)sm_dirty_list[di];
      int64_t wv = v_lo_p + (int64_t)pv;
      int from = (int)sm_part[pv];
      int64_t w_v = (int64_t)sm_vw[pv];

      int p0 = lane;
      int p1 = lane + 32;
      int64_t c0 = (p0 < k) ? v_ext_save[wv * k + p0] : 0;
      int64_t c1 = (p1 < k) ? v_ext_save[wv * k + p1] : 0;

      int64_t nb = pv_net_ptr[wv];
      int64_t ne = pv_net_ptr[wv + 1];
      for (int64_t ni = nb; ni < ne; ++ni) {
        int me = pv_nets[ni];
        int64_t wn = (int64_t)pnet_w[me];
        uint64_t eh = pnet_eh[me];
        const uint8_t* ic = pnet_in_cnt + (int64_t)me * k;
        if (p0 < k) {
          if (((eh >> p0) & 1ULL) || ((int)ic[p0] > ((p0 == from) ? 1 : 0))) c0 += wn;
        }
        if (p1 < k) {
          if (((eh >> p1) & 1ULL) || ((int)ic[p1] > ((p1 == from) ? 1 : 0))) c1 += wn;
        }
      }

      int from_lane = from & 31;
      int64_t c_from = (from < 32) ? __shfl_sync(0xffffffffu, c0, from_lane)
                                   : __shfl_sync(0xffffffffu, c1, from_lane);

      int best_to = -1;
      int64_t best_g = LLONG_MIN;
      int64_t best_margin = LLONG_MIN;

      if (p0 < k && p0 != from && sm_dw[p0] + w_v <= sm_temp_slack[p0]) {
        best_to = p0;
        best_g = c0 - c_from;
        best_margin = sm_commit_slack[p0] - (sm_dw[p0] + w_v);
      }
      if (p1 < k && p1 != from && sm_dw[p1] + w_v <= sm_temp_slack[p1]) {
        int64_t g1 = c1 - c_from;
        int64_t m1 = sm_commit_slack[p1] - (sm_dw[p1] + w_v);
        if (best_to < 0 || g1 > best_g ||
            (g1 == best_g && (m1 > best_margin || (m1 == best_margin && p1 < best_to)))) {
          best_to = p1;
          best_g = g1;
          best_margin = m1;
        }
      }

      for (int off = 16; off > 0; off >>= 1) {
        int ot = __shfl_down_sync(0xffffffffu, best_to, off);
        int64_t og = __shfl_down_sync(0xffffffffu, best_g, off);
        int64_t om = __shfl_down_sync(0xffffffffu, best_margin, off);
        if (ot >= 0) {
          if (best_to < 0 || og > best_g ||
              (og == best_g && (om > best_margin || (om == best_margin && ot < best_to)))) {
            best_to = ot;
            best_g = og;
            best_margin = om;
          }
        }
      }

      if (lane == 0) {
        sm_best_to[pv] = (int8_t)best_to;
        sm_best_gain[pv] = best_g;
        sm_dirty[pv] = 0u;
      }
    }
    __syncthreads();

    int cand_v = -1;
    int8_t cand_to = -1;
    int64_t cand_g = LLONG_MIN;
    uint64_t cand_t = ~0ULL;
    if (tid < P && !sm_locked[tid] && sm_best_to[tid] >= 0) {
      cand_v = tid;
      cand_to = sm_best_to[tid];
      cand_g = sm_best_gain[tid];
      cand_t = dev_mix64(wp_v_loc[v_lo_p + tid], pseed ^ (uint64_t)step);
    }
    for (int off = 16; off > 0; off >>= 1) {
      int ov = __shfl_down_sync(0xffffffffu, cand_v, off);
      int oto = __shfl_down_sync(0xffffffffu, (int)cand_to, off);
      int64_t og = __shfl_down_sync(0xffffffffu, cand_g, off);
      uint64_t ot = __shfl_down_sync(0xffffffffu, cand_t, off);
      if (ov >= 0) {
        if (cand_v < 0 || og > cand_g || (og == cand_g && ot < cand_t)) {
          cand_v = ov;
          cand_to = (int8_t)oto;
          cand_g = og;
          cand_t = ot;
        }
      }
    }
    if (lane == 0) {
      sm_rv[wid] = cand_v;
      sm_rto[wid] = cand_to;
      sm_rg[wid] = cand_g;
      sm_rt[wid] = cand_t;
    }
    __syncthreads();

    if (wid == 0) {
      constexpr int kW = kFmBlockSize / 32;
      int wv = (lane < kW) ? sm_rv[lane] : -1;
      int wto = (lane < kW) ? (int)sm_rto[lane] : -1;
      int64_t wg = (lane < kW) ? sm_rg[lane] : LLONG_MIN;
      uint64_t wt = (lane < kW) ? sm_rt[lane] : ~0ULL;
      for (int off = kW >> 1; off > 0; off >>= 1) {
        int ov = __shfl_down_sync(0xffffffffu, wv, off);
        int oto = __shfl_down_sync(0xffffffffu, wto, off);
        int64_t og = __shfl_down_sync(0xffffffffu, wg, off);
        uint64_t ot = __shfl_down_sync(0xffffffffu, wt, off);
        if (ov >= 0) {
          if (wv < 0 || og > wg || (og == wg && ot < wt)) {
            wv = ov;
            wto = oto;
            wg = og;
            wt = ot;
          }
        }
      }
      if (lane == 0) {
        sm_rv[0] = wv;
        sm_rto[0] = (int8_t)wto;
        sm_rg[0] = wg;
        sm_rt[0] = wt;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int u = sm_rv[0];
      sm_best_v = u;
      if (u < 0) {
        sm_stop = 1;
      } else {
        uint8_t from = sm_part[u];
        uint8_t to = (uint8_t)sm_rto[0];
        sm_best_from = from;
        sm_best_mv_to = to;
        int64_t w = (int64_t)sm_vw[u];
        sm_locked[u] = 1u;
        sm_part[u] = to;
        sm_hist_v[step] = (uint8_t)u;
        sm_hist_to[step] = to;
        sm_cum_gain += sm_rg[0];

        bool f_was = (sm_dw[from] > sm_commit_slack[from]);
        sm_dw[from] -= w;
        bool f_now = (sm_dw[from] > sm_commit_slack[from]);
        if (f_was && !f_now) --sm_n_over;

        bool t_was = (sm_dw[to] > sm_commit_slack[to]);
        sm_dw[to] += w;
        bool t_now = (sm_dw[to] > sm_commit_slack[to]);
        if (!t_was && t_now) ++sm_n_over;

        if (sm_n_over == 0 && sm_cum_gain > sm_best_tot_gain) {
          sm_best_tot_gain = sm_cum_gain;
          sm_best_step = step + 1;
          sm_stale = 0;
        } else {
          ++sm_stale;
          if (sm_stale >= max_stale) sm_stop = 1;
        }
      }
    }
    __syncthreads();

    if (sm_best_v < 0) break;
    int u = sm_best_v;
    int from = (int)sm_best_from;
    int to = (int)sm_best_mv_to;

    int64_t nb = pv_net_ptr[v_lo_p + u];
    int64_t ne = pv_net_ptr[v_lo_p + u + 1];
    for (int64_t ni = nb + tid; ni < ne; ni += kFmBlockSize) {
      int me = pv_nets[ni];
      uint64_t eh = pnet_eh[me];
      uint8_t* ic = pnet_in_cnt + (int64_t)me * k;
      int new_f = (int)ic[from] - 1;
      int old_t = (int)ic[to];
      ic[from] = (uint8_t)(new_f > 0 ? new_f : 0);
      ic[to] = (uint8_t)(old_t < 255 ? old_t + 1 : 255);

      bool changed = ((((eh >> from) & 1ULL) == 0ULL) && new_f <= 1) ||
                     ((((eh >> to) & 1ULL) == 0ULL) && old_t <= 1);
      if (changed) {
        int64_t pb = pnet_pin_ptr[me], pe = pnet_pin_ptr[me + 1];
        for (int64_t pi = pb; pi < pe; ++pi) {
          int pv = (int)pnet_pins[pi];
          if (pv != u && !sm_locked[pv]) atomicExch(&sm_dirty[pv], 1u);
        }
      }
    }
    __syncthreads();

    if (sm_stop) break;
  }

  int best_step = sm_best_step;
  int64_t best_gain = sm_best_tot_gain;
  if (best_step > 0 && best_gain > 0) {
    for (int s = tid; s < best_step; s += kFmBlockSize) {
      int u = (int)sm_hist_v[s];
      int li = wp_v_loc[v_lo_p + u];
      part_out[li] = (int)sm_hist_to[s];
    }
  }
  if (tid == 0) {
    out_moves[wp] = (best_gain > 0) ? best_step : 0;
    out_gain[wp] = (best_gain > 0) ? best_gain : 0;
  }
}

// Incremental dynamic-SMEM k-way pocket FM: caches sm_conn[P * k] in shared memory and
// updates only on critical net transitions (eh==0 && (new_f <= 1 || old_t <= 1)), eliminating
// all global live-net reads during dirty vertex re-evaluation.
__global__ void k_pocket_fm_kway_inc(
    int B_w, int k, int max_stale, uint64_t wave_seed, const int64_t* __restrict__ commit_slack_in,
    const int64_t* __restrict__ wp_v_ptr, const int* __restrict__ wp_v_loc,
    const int* __restrict__ vw, const int* __restrict__ part_in,
    const int64_t* __restrict__ v_ext_save, const int* __restrict__ pnet_w,
    const uint64_t* __restrict__ pnet_eh, uint8_t* __restrict__ pnet_in_cnt,
    const int64_t* __restrict__ pnet_pin_ptr, const uint8_t* __restrict__ pnet_pins,
    const int64_t* __restrict__ pv_net_ptr, const int* __restrict__ pv_nets,
    int* __restrict__ part_out, int* __restrict__ out_moves, int64_t* __restrict__ out_gain) {
  extern __shared__ int64_t sm_conn[];
  __shared__ uint8_t sm_part[kFmBlockSize];
  __shared__ uint8_t sm_locked[kFmBlockSize];
  __shared__ uint32_t sm_dirty[kFmBlockSize];
  __shared__ uint8_t sm_dirty_list[kFmBlockSize];
  __shared__ uint8_t sm_hist_v[kFmBlockSize];
  __shared__ uint8_t sm_hist_to[kFmBlockSize];
  __shared__ int sm_vw[kFmBlockSize];
  __shared__ int8_t sm_best_to[kFmBlockSize];
  __shared__ int64_t sm_best_gain[kFmBlockSize];
  __shared__ int64_t sm_dw[64];
  __shared__ int64_t sm_commit_slack[64];
  __shared__ int64_t sm_temp_slack[64];
  __shared__ int64_t sm_rg[kFmBlockSize / 32];
  __shared__ int sm_rv[kFmBlockSize / 32];
  __shared__ int8_t sm_rto[kFmBlockSize / 32];
  __shared__ uint64_t sm_rt[kFmBlockSize / 32];
  __shared__ int64_t sm_tot_w, sm_max_vw, sm_cum_gain, sm_best_tot_gain;
  __shared__ int sm_n_over, sm_best_step, sm_stale, sm_stop, sm_best_v, sm_n_dirty;
  __shared__ uint8_t sm_best_from, sm_best_mv_to;

  int wp = blockIdx.x;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  if (wp >= B_w) return;

  int64_t v_lo_p = wp_v_ptr[wp];
  int64_t v_hi_p = wp_v_ptr[wp + 1];
  int P = (int)(v_hi_p - v_lo_p);
  if (P <= 0) {
    if (tid == 0) {
      out_moves[wp] = 0;
      out_gain[wp] = 0;
    }
    return;
  }
  if (P > kFmMaxPocketV) P = kFmMaxPocketV;

  if (tid == 0) {
    sm_tot_w = 0;
    sm_max_vw = 1;
    sm_cum_gain = 0;
    sm_best_tot_gain = 0;
    sm_n_over = 0;
    sm_best_step = 0;
    sm_stale = 0;
    sm_stop = 0;
  }
  if (tid < k) {
    sm_dw[tid] = 0;
    sm_commit_slack[tid] = commit_slack_in[tid];
  }
  __syncthreads();

  if (tid < P) {
    int li = wp_v_loc[v_lo_p + tid];
    int p = part_in[li];
    if (p < 0 || p >= k) p = 0;
    int w = dev_vw_pos(vw, li);
    sm_part[tid] = (uint8_t)p;
    sm_locked[tid] = 0u;
    sm_dirty[tid] = 1u;
    sm_vw[tid] = w;
    sm_best_to[tid] = -1;
    sm_best_gain[tid] = LLONG_MIN;
    atomic_add_i64(&sm_tot_w, (int64_t)w);
    atomicMax(reinterpret_cast<unsigned long long*>(&sm_max_vw), (unsigned long long)w);
  }
  __syncthreads();

  if (tid < k) {
    int64_t cs = sm_commit_slack[tid];
    sm_temp_slack[tid] = ((cs > sm_max_vw) ? cs : sm_max_vw) + sm_tot_w / 4;
  }

  // One-time initialization of sm_conn[pv * k + q] across all pocket vertices.
  int n_warps = kFmBlockSize >> 5;
  int p0 = lane;
  int p1 = lane + 32;
  for (int pv = wid; pv < P; pv += n_warps) {
    int64_t wv = v_lo_p + (int64_t)pv;
    int from = (int)sm_part[pv];
    int64_t c0 = (p0 < k) ? v_ext_save[wv * k + p0] : 0;
    int64_t c1 = (p1 < k) ? v_ext_save[wv * k + p1] : 0;
    int64_t nb = pv_net_ptr[wv];
    int64_t ne = pv_net_ptr[wv + 1];
    for (int64_t ni = nb; ni < ne; ++ni) {
      int me = pv_nets[ni];
      int64_t wn = (int64_t)pnet_w[me];
      uint64_t eh = pnet_eh[me];
      const uint8_t* ic = pnet_in_cnt + (int64_t)me * k;
      if (p0 < k) {
        if (((eh >> p0) & 1ULL) || ((int)ic[p0] > ((p0 == from) ? 1 : 0))) c0 += wn;
      }
      if (p1 < k) {
        if (((eh >> p1) & 1ULL) || ((int)ic[p1] > ((p1 == from) ? 1 : 0))) c1 += wn;
      }
    }
    if (p0 < k) sm_conn[pv * k + p0] = c0;
    if (p1 < k) sm_conn[pv * k + p1] = c1;
  }
  __syncthreads();

  uint64_t pseed = wave_seed ^ ((uint64_t)(wp + 1) * 0xbf58476d1ce4e5b9ULL);

  for (int step = 0; step < P; ++step) {
    if (tid == 0) sm_n_dirty = 0;
    __syncthreads();

    if (tid < P && !sm_locked[tid]) {
      bool need = (sm_dirty[tid] != 0u);
      int8_t bt = sm_best_to[tid];
      if (!need) {
        if (bt < 0) {
          need = true;
        } else if (sm_dw[bt] + (int64_t)sm_vw[tid] > sm_temp_slack[bt]) {
          need = true;
        }
      }
      if (need) {
        int idx = atomicAdd(&sm_n_dirty, 1);
        sm_dirty_list[idx] = (uint8_t)tid;
      }
    }
    __syncthreads();

    int n_dirty = sm_n_dirty;
    for (int di = wid; di < n_dirty; di += n_warps) {
      int pv = (int)sm_dirty_list[di];
      int from = (int)sm_part[pv];
      int64_t w_v = (int64_t)sm_vw[pv];

      const int64_t* row = sm_conn + pv * k;
      int64_t c0 = (p0 < k) ? row[p0] : 0;
      int64_t c1 = (k > 32 && p1 < k) ? row[p1] : 0;

      int from_lane = from & 31;
      int64_t c_from = (from < 32) ? __shfl_sync(0xffffffffu, c0, from_lane)
                                   : __shfl_sync(0xffffffffu, c1, from_lane);

      int best_to = -1;
      int64_t best_g = LLONG_MIN;
      int64_t best_margin = LLONG_MIN;

      if (p0 < k && p0 != from && sm_dw[p0] + w_v <= sm_temp_slack[p0]) {
        best_to = p0;
        best_g = c0 - c_from;
        best_margin = sm_commit_slack[p0] - (sm_dw[p0] + w_v);
      }
      if (k > 32 && p1 < k && p1 != from && sm_dw[p1] + w_v <= sm_temp_slack[p1]) {
        int64_t g1 = c1 - c_from;
        int64_t m1 = sm_commit_slack[p1] - (sm_dw[p1] + w_v);
        if (best_to < 0 || g1 > best_g ||
            (g1 == best_g && (m1 > best_margin || (m1 == best_margin && p1 < best_to)))) {
          best_to = p1;
          best_g = g1;
          best_margin = m1;
        }
      }

      for (int off = 16; off > 0; off >>= 1) {
        int ot = __shfl_down_sync(0xffffffffu, best_to, off);
        int64_t og = __shfl_down_sync(0xffffffffu, best_g, off);
        int64_t om = __shfl_down_sync(0xffffffffu, best_margin, off);
        if (ot >= 0) {
          if (best_to < 0 || og > best_g ||
              (og == best_g && (om > best_margin || (om == best_margin && ot < best_to)))) {
            best_to = ot;
            best_g = og;
            best_margin = om;
          }
        }
      }

      if (lane == 0) {
        sm_best_to[pv] = (int8_t)best_to;
        sm_best_gain[pv] = best_g;
        sm_dirty[pv] = 0u;
      }
    }
    __syncthreads();

    int cand_v = -1;
    int8_t cand_to = -1;
    int64_t cand_g = LLONG_MIN;
    uint64_t cand_t = ~0ULL;
    if (tid < P && !sm_locked[tid] && sm_best_to[tid] >= 0) {
      cand_v = tid;
      cand_to = sm_best_to[tid];
      cand_g = sm_best_gain[tid];
      cand_t = dev_mix64(wp_v_loc[v_lo_p + tid], pseed ^ (uint64_t)step);
    }
    for (int off = 16; off > 0; off >>= 1) {
      int ov = __shfl_down_sync(0xffffffffu, cand_v, off);
      int oto = __shfl_down_sync(0xffffffffu, (int)cand_to, off);
      int64_t og = __shfl_down_sync(0xffffffffu, cand_g, off);
      uint64_t ot = __shfl_down_sync(0xffffffffu, cand_t, off);
      if (ov >= 0) {
        if (cand_v < 0 || og > cand_g || (og == cand_g && ot < cand_t)) {
          cand_v = ov;
          cand_to = (int8_t)oto;
          cand_g = og;
          cand_t = ot;
        }
      }
    }
    if (lane == 0) {
      sm_rv[wid] = cand_v;
      sm_rto[wid] = cand_to;
      sm_rg[wid] = cand_g;
      sm_rt[wid] = cand_t;
    }
    __syncthreads();

    if (wid == 0) {
      constexpr int kW = kFmBlockSize / 32;
      int wv = (lane < kW) ? sm_rv[lane] : -1;
      int wto = (lane < kW) ? (int)sm_rto[lane] : -1;
      int64_t wg = (lane < kW) ? sm_rg[lane] : LLONG_MIN;
      uint64_t wt = (lane < kW) ? sm_rt[lane] : ~0ULL;
      for (int off = kW >> 1; off > 0; off >>= 1) {
        int ov = __shfl_down_sync(0xffffffffu, wv, off);
        int oto = __shfl_down_sync(0xffffffffu, wto, off);
        int64_t og = __shfl_down_sync(0xffffffffu, wg, off);
        uint64_t ot = __shfl_down_sync(0xffffffffu, wt, off);
        if (ov >= 0) {
          if (wv < 0 || og > wg || (og == wg && ot < wt)) {
            wv = ov;
            wto = oto;
            wg = og;
            wt = ot;
          }
        }
      }
      if (lane == 0) {
        sm_rv[0] = wv;
        sm_rto[0] = (int8_t)wto;
        sm_rg[0] = wg;
        sm_rt[0] = wt;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int u = sm_rv[0];
      sm_best_v = u;
      if (u < 0) {
        sm_stop = 1;
      } else {
        uint8_t from = sm_part[u];
        uint8_t to = (uint8_t)sm_rto[0];
        sm_best_from = from;
        sm_best_mv_to = to;
        int64_t w = (int64_t)sm_vw[u];
        sm_locked[u] = 1u;
        sm_part[u] = to;
        sm_hist_v[step] = (uint8_t)u;
        sm_hist_to[step] = to;
        sm_cum_gain += sm_rg[0];

        bool f_was = (sm_dw[from] > sm_commit_slack[from]);
        sm_dw[from] -= w;
        bool f_now = (sm_dw[from] > sm_commit_slack[from]);
        if (f_was && !f_now) --sm_n_over;

        bool t_was = (sm_dw[to] > sm_commit_slack[to]);
        sm_dw[to] += w;
        bool t_now = (sm_dw[to] > sm_commit_slack[to]);
        if (!t_was && t_now) ++sm_n_over;

        if (sm_n_over == 0 && sm_cum_gain > sm_best_tot_gain) {
          sm_best_tot_gain = sm_cum_gain;
          sm_best_step = step + 1;
          sm_stale = 0;
        } else {
          ++sm_stale;
          if (sm_stale >= max_stale) sm_stop = 1;
        }
      }
    }
    __syncthreads();

    if (sm_best_v < 0) break;
    int u = sm_best_v;
    int from = (int)sm_best_from;
    int to = (int)sm_best_mv_to;

    int64_t nb = pv_net_ptr[v_lo_p + u];
    int64_t ne = pv_net_ptr[v_lo_p + u + 1];
    for (int64_t ni = nb + tid; ni < ne; ni += kFmBlockSize) {
      int me = pv_nets[ni];
      uint64_t eh = pnet_eh[me];
      int64_t wn = (int64_t)pnet_w[me];
      uint8_t* ic = pnet_in_cnt + (int64_t)me * k;
      int new_f = (int)ic[from] - 1;
      int old_t = (int)ic[to];
      ic[from] = (uint8_t)(new_f > 0 ? new_f : 0);
      ic[to] = (uint8_t)(old_t < 255 ? old_t + 1 : 255);

      bool f_chg = (((eh >> from) & 1ULL) == 0ULL) && (new_f <= 1);
      bool t_chg = (((eh >> to) & 1ULL) == 0ULL) && (old_t <= 1);
      if (f_chg || t_chg) {
        int64_t pb = pnet_pin_ptr[me], pe = pnet_pin_ptr[me + 1];
        for (int64_t pi = pb; pi < pe; ++pi) {
          int pv = (int)pnet_pins[pi];
          if (pv == u || sm_locked[pv]) continue;
          if (f_chg && (new_f == 0 || (int)sm_part[pv] == from)) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn[pv * k + from]),
                      static_cast<unsigned long long>(-wn));
          }
          if (t_chg && (old_t == 0 || (int)sm_part[pv] == to)) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn[pv * k + to]),
                      static_cast<unsigned long long>(wn));
          }
          atomicExch(&sm_dirty[pv], 1u);
        }
      }
    }
    __syncthreads();

    if (sm_stop) break;
  }

  int best_step = sm_best_step;
  int64_t best_gain = sm_best_tot_gain;
  if (best_step > 0 && best_gain > 0) {
    for (int s = tid; s < best_step; s += kFmBlockSize) {
      int u = (int)sm_hist_v[s];
      int li = wp_v_loc[v_lo_p + u];
      part_out[li] = (int)sm_hist_to[s];
    }
  }
  if (tid == 0) {
    out_moves[wp] = (best_gain > 0) ? best_step : 0;
    out_gain[wp] = (best_gain > 0) ? best_gain : 0;
  }
}

bool launch_pocket_fm_kway(cudaStream_t st, int B_w, int k, int max_stale, uint64_t wseed,
                           const int64_t* d_cslack, const int64_t* d_wp_v_ptr,
                           const int* d_wp_v_loc, const int* d_vw, const int* d_wave_part,
                           const int64_t* d_v_ext_save, const int* d_pnet_w,
                           const uint64_t* d_pnet_eh, uint8_t* d_pnet_in_cnt,
                           const int64_t* d_pnet_pin_ptr, const uint8_t* d_pnet_pins,
                           const int64_t* d_pv_net_ptr, const int* d_pv_nets, int* d_part_out,
                           int* d_out_moves, int64_t* d_out_gain) {
  size_t dyn_bytes = (size_t)kFmMaxPocketV * (size_t)k * sizeof(int64_t);
  int dev = 0, max_optin = 0;
  bool use_inc = false;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
          cudaSuccess &&
      dyn_bytes + 12288 <= (size_t)max_optin) {
    if (dyn_bytes <= 36864 ||
        cudaFuncSetAttribute(k_pocket_fm_kway_inc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)dyn_bytes) == cudaSuccess) {
      use_inc = true;
    }
  }
  if (use_inc) {
    k_pocket_fm_kway_inc<<<B_w, kFmBlockSize, dyn_bytes, st>>>(
        B_w, k, max_stale, wseed, d_cslack, d_wp_v_ptr, d_wp_v_loc, d_vw, d_wave_part, d_v_ext_save,
        d_pnet_w, d_pnet_eh, d_pnet_in_cnt, d_pnet_pin_ptr, d_pnet_pins, d_pv_net_ptr, d_pv_nets,
        d_part_out, d_out_moves, d_out_gain);
  } else {
    k_pocket_fm_kway<<<B_w, kFmBlockSize, 0, st>>>(
        B_w, k, max_stale, wseed, d_cslack, d_wp_v_ptr, d_wp_v_loc, d_vw, d_wave_part, d_v_ext_save,
        d_pnet_w, d_pnet_eh, d_pnet_in_cnt, d_pnet_pin_ptr, d_pnet_pins, d_pv_net_ptr, d_pv_nets,
        d_part_out, d_out_moves, d_out_gain);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool run_localized_fm_kway_core(const DeviceComm& dc, DeviceDistGraph* g, int k,
                                const RefineParams& params) {
  if (!g || k < 3 || k > 64 || g->n <= 1) return true;
  detail::StageScope stage_scope;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int loc_has_work = (g->inc_ptr.len >= (size_t)loc + 1 && g->n_loc_nets > 0) ? 1 : 0;
  int glob_has_work = loc_has_work;
  if (dc.nranks > 1) {
    ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&loc_has_work, &glob_has_work, 1, MPI_INT, MPI_MAX, dc.comm);
  }
  if (!glob_has_work) return true;

  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;
  JetDegBuckets deg_buckets;
  if (!build_jet_deg_buckets(st, loc, g->inc_ptr.ptr, &deg_buckets)) return false;

  DevBuf<int64_t> d_net_has(dc), d_net_two(dc), d_pw(dc);
  DevBuf<int64_t> d_net_has_excl(dc), d_net_two_excl(dc);
  detail::KWayMaskCache mask_cache, excl_cache;
  std::vector<int64_t> best_pw;
  int64_t best_km1 = 0;
  if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &best_km1, d_owned_ext.ptr,
                           &mask_cache) ||
      !sync_kway_pw(dc, *g, k, &d_pw, &best_pw)) {
    return false;
  }

  int64_t tot_w = 0, max_pw = 0;
  for (int p = 0; p < k; ++p) {
    tot_w += best_pw[(size_t)p];
    max_pw = std::max(max_pw, best_pw[(size_t)p]);
  }
  double cap_d = (1.0 + params.eps) * (double)tot_w / (double)k;
  int64_t cap = (int64_t)std::floor(cap_d + 1e-6);
  bool best_bal = ((double)max_pw <= cap_d + 1e-6);
  if (best_km1 <= 0 && best_bal) return true;

  int n_loc_nets = g->n_loc_nets;
  ScratchBuf<int64_t> d_best_has, d_best_two;
  if (n_loc_nets > 0 &&
      (!d_best_has.ensure((size_t)n_loc_nets, st) || !d_best_two.ensure((size_t)n_loc_nets, st) ||
       cudaMemcpyAsync(d_best_has.ptr, d_net_has.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                       cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
       cudaMemcpyAsync(d_best_two.ptr, d_net_two.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                       cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  ScratchBuf<uint8_t> d_loc_is_hub;
  if (!mark_loc_hub_nets(st, *g, &d_loc_is_hub)) return false;

  ScratchBuf<int> d_wave_part;
  if (!d_wave_part.ensure((size_t)loc, st)) return false;

  int max_passes = (g->n <= 2000000) ? 2 : 1;
  int max_stale = (g->n <= 200000) ? 36 : 24;

  for (int pass = 0; pass < max_passes; ++pass) {
    uint64_t pass_seed = params.seed ^ ((uint64_t)(pass + 1) * 0x9e3779b97f4a7c15ULL);
    int64_t pass_start_km1 = best_km1;

    // 1. Hub-aware k-way seed extraction (crit1 U le64)
    ScratchBuf<uint8_t> d_is_seed;
    ScratchBuf<uint64_t> d_seed_key;
    ScratchBuf<int> d_seed_cnt;
    if (!d_is_seed.ensure((size_t)loc, st) || !d_seed_key.ensure((size_t)loc, st) ||
        !d_seed_cnt.ensure(1, st) ||
        cudaMemsetAsync(d_seed_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      int warps_per_blk = kBlockSize / 32;
      int nblk = (loc + warps_per_blk - 1) / warps_per_blk;
      k_extract_kway_seeds_warp<<<nblk, kBlockSize, 0, st>>>(
          loc, v_lo, k, n_loc_nets, g->unit_net_w, g->inc_ptr.ptr, g->inc_loc_net.ptr,
          g->loc_net_w.ptr, d_net_has.ptr, d_net_two.ptr, d_loc_is_hub.ptr, g->part.ptr, pass_seed,
          d_is_seed.ptr, d_seed_key.ptr, d_seed_cnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    int n_seeds = 0;
    if (cudaMemcpyAsync(&n_seeds, d_seed_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    int glob_seeds = n_seeds;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&n_seeds, &glob_seeds, 1, MPI_INT, MPI_SUM, dc.comm);
    }
    if (glob_seeds <= 0) break;

    // 2. Deterministic center selection, multi-source BFS pockets, and pocket CSR
    int B = 0;
    PocketVertCSR pcsr;
    std::vector<std::vector<int>> color_waves;
    {
      detail::StageSlot bs =
          detail::stage_slot(&detail::StageAcc::fm_build_ms, &detail::StageAcc::n_build);
      detail::StageClock build_clk(bs.ms, bs.n);
      if (!build_fm_pockets_and_waves(st, *g, v_lo, v_hi, loc, n_seeds, pass_seed,
                                      kFmKwayMaxPockets, kFmKwayMaxVtxDeg, d_is_seed, d_seed_key,
                                      &pcsr, &B, &color_waves)) {
        return false;
      }
    }

    int loc_waves = (int)color_waves.size();
    int glob_waves = loc_waves;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&loc_waves, &glob_waves, 1, MPI_INT, MPI_MAX, dc.comm);
    }
    if (glob_waves <= 0) break;

    std::vector<int> glob_wave_B((size_t)glob_waves, 0);
    for (int cw = 0; cw < loc_waves; ++cw) glob_wave_B[(size_t)cw] = (int)color_waves[(size_t)cw].size();
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(MPI_IN_PLACE, glob_wave_B.data(), glob_waves, MPI_INT, MPI_SUM, dc.comm);
    }

    ScratchBuf<int> d_need_excl;
    if (!d_need_excl.ensure(1, st)) return false;

    // 4. Execute conflict-free color waves with exact ext_has sync & monotonic guard
    for (int cw = 0; cw < glob_waves; ++cw) {
      detail::StageSlot wave_slot =
          detail::stage_slot(&detail::StageAcc::fm_wave_ms, &detail::StageAcc::n_wave);
      detail::StageClock wave_clk(wave_slot.ms, wave_slot.n);
      if (loc > 0 && cudaMemcpyAsync(d_wave_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }

      int B_w = (cw < loc_waves) ? (int)color_waves[(size_t)cw].size() : 0;
      int glob_Bw = glob_wave_B[(size_t)cw];
      if (glob_Bw <= 0) continue;

      // Slice this wave's vertices and expand wave net runs before deciding if net_has_excl is needed.
      int tot_wv = 0;
      ScratchBuf<int64_t> d_wp_v_ptr;
      ScratchBuf<int> d_wp_v_loc, d_wv_wp, d_wv_deg;
      if (B_w > 0 &&
          !slice_wave_vertices(st, pcsr, color_waves[(size_t)cw], g->inc_ptr.ptr, &d_wp_v_ptr,
                               &d_wp_v_loc, &d_wv_wp, &d_wv_deg, &tot_wv)) {
        return false;
      }

      ScratchBuf<uint64_t> d_uniq_keys;
      ScratchBuf<int64_t> d_run_ptr;
      int64_t n_runs = 0;
      int loc_need_excl = 0;
      if (B_w > 0 && tot_wv > 0) {
        if (!build_wave_net_runs(st, tot_wv, n_loc_nets, *g, d_wv_wp, d_wv_deg, d_wp_v_ptr,
                                 d_wp_v_loc, &d_uniq_keys, &d_run_ptr, &n_runs)) {
          return false;
        }
        if (n_runs > 0) {
          if (cudaMemsetAsync(d_need_excl.ptr, 0, sizeof(int), st) != cudaSuccess) return false;
          k_check_wave_need_excl<<<grid_for(n_runs), kBlockSize, 0, st>>>(
              n_runs, k, d_run_ptr.ptr, d_uniq_keys.ptr, d_wp_v_ptr.ptr, d_wp_v_loc.ptr,
              d_wave_part.ptr, d_need_excl.ptr);
          if (cudaGetLastError() != cudaSuccess ||
              cudaMemcpyAsync(&loc_need_excl, d_need_excl.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                              st) != cudaSuccess ||
              cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
          }
        }
      }

      int glob_need_excl = loc_need_excl;
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Allreduce(&loc_need_excl, &glob_need_excl, 1, MPI_INT, MPI_MAX, dc.comm);
      }

      // Compute exact global net_has_excl only when at least one wave net has >=2 pocket pins in the same part.
      if (glob_need_excl) {
        detail::StageSlot es =
            detail::stage_slot(&detail::StageAcc::fm_excl_ms, &detail::StageAcc::n_excl);
        detail::StageClock excl_clk(es.ms, es.n);
        if (tot_wv > 0) {
          k_mask_wave_verts_neg1<<<grid_for(tot_wv), kBlockSize, 0, st>>>(tot_wv, d_wp_v_loc.ptr,
                                                                          g->part.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!sync_kway_net_masks(dc, *g, k, &d_net_has_excl, &d_net_two_excl, nullptr,
                                 d_owned_ext.ptr, &excl_cache)) {
          return false;
        }
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_wave_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      }

      int loc_wave_moves = 0;
      if (B_w > 0 && tot_wv > 0 && n_runs > 0) {
        ScratchBuf<int64_t> d_v_ext_save;
        ScratchBuf<int> d_run_keep, d_run_wp, d_run_w, d_wp_net_cnt;
        ScratchBuf<uint64_t> d_run_eh;
        size_t ext_save_len = (size_t)tot_wv * (size_t)k;
        if (!d_v_ext_save.ensure(ext_save_len, st) ||
            cudaMemsetAsync(d_v_ext_save.ptr, 0, ext_save_len * sizeof(int64_t), st) !=
                cudaSuccess ||
            !d_run_keep.ensure((size_t)n_runs, st) || !d_run_wp.ensure((size_t)n_runs, st) ||
            !d_run_w.ensure((size_t)n_runs, st) || !d_run_eh.ensure((size_t)n_runs, st) ||
            !d_wp_net_cnt.ensure((size_t)B_w, st) ||
            cudaMemsetAsync(d_wp_net_cnt.ptr, 0, (size_t)B_w * sizeof(int), st) != cudaSuccess) {
          return false;
        }
        k_classify_and_fold_kway<<<grid_for(n_runs), kBlockSize, 0, st>>>(
            n_runs, k, g->unit_net_w, d_run_ptr.ptr, d_uniq_keys.ptr, d_wp_v_ptr.ptr,
            d_wp_v_loc.ptr, d_wave_part.ptr, d_net_has.ptr, d_net_two.ptr,
            glob_need_excl ? d_net_has_excl.ptr : nullptr, g->loc_net_w.ptr, d_v_ext_save.ptr,
            d_run_keep.ptr, d_run_wp.ptr, d_run_w.ptr, d_run_eh.ptr, d_wp_net_cnt.ptr);

        ScratchBuf<int64_t> d_keep_scan;
        int64_t n_live = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, d_run_keep.ptr, n_runs, &d_keep_scan, &n_live)) {
          return false;
        }

        // Safety cap on live-net counter table (n_live * k bytes <= 256 MiB)
        bool mem_ok = ((int64_t)n_live * (int64_t)k <= (256LL << 20));
        if (mem_ok) {
          ScratchBuf<int> d_live_src_run, d_pnet_wp, d_pnet_w, d_pnet_deg, d_pv_nets;
          ScratchBuf<uint64_t> d_pnet_eh;
          ScratchBuf<uint8_t> d_pnet_pins, d_pnet_in_cnt;
          ScratchBuf<int64_t> d_pnet_pin_ptr, d_pv_net_ptr;
          int64_t tot_live_pins = 0;

          if (n_live > 0) {
            if (!d_live_src_run.ensure((size_t)n_live, st) ||
                !d_pnet_wp.ensure((size_t)n_live, st) || !d_pnet_w.ensure((size_t)n_live, st) ||
                !d_pnet_eh.ensure((size_t)n_live, st) || !d_pnet_deg.ensure((size_t)n_live, st)) {
              return false;
            }
            k_compact_live_nets_kway<<<grid_for(n_runs), kBlockSize, 0, st>>>(
                n_runs, d_run_keep.ptr, d_keep_scan.ptr, d_run_ptr.ptr, d_run_wp.ptr, d_run_w.ptr,
                d_run_eh.ptr, d_live_src_run.ptr, d_pnet_wp.ptr, d_pnet_w.ptr, d_pnet_eh.ptr,
                d_pnet_deg.ptr);
            if (cudaGetLastError() != cudaSuccess ||
                !build_csr_ptr_from_i32(st, d_pnet_deg.ptr, n_live, &d_pnet_pin_ptr,
                                        &tot_live_pins)) {
              return false;
            }
          }
          if (!build_pocket_inv_csr(st, tot_wv, n_live, d_live_src_run, d_run_ptr, d_uniq_keys,
                                    d_pnet_wp, d_wp_v_ptr, d_pnet_pin_ptr, tot_live_pins,
                                    &d_pnet_pins, &d_pv_net_ptr, &d_pv_nets)) {
            return false;
          }
          if (n_live > 0) {
            if (!d_pnet_in_cnt.ensure((size_t)n_live * (size_t)k, st) ||
                cudaMemsetAsync(d_pnet_in_cnt.ptr, 0,
                                (size_t)n_live * (size_t)k * sizeof(uint8_t), st) != cudaSuccess) {
              return false;
            }
            k_init_live_kway_incnt<<<grid_for(n_live), kBlockSize, 0, st>>>(
                (int)n_live, k, d_pnet_wp.ptr, d_wp_v_ptr.ptr, d_wp_v_loc.ptr, d_wave_part.ptr,
                d_pnet_pin_ptr.ptr, d_pnet_pins.ptr, d_pnet_in_cnt.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;
          }

          std::vector<int64_t> h_cslack((size_t)k, 0);
          int64_t div_p = (int64_t)std::max(1, std::min(glob_Bw, 8));
          int64_t micro =
              std::max<int64_t>(1, (int64_t)(0.015 * (double)(tot_w / std::max(1, k))) / div_p);
          for (int p = 0; p < k; ++p) {
            int64_t rem = std::max<int64_t>(0, cap - best_pw[(size_t)p]);
            h_cslack[(size_t)p] = std::max(rem / div_p, micro);
          }
          ScratchBuf<int64_t> d_cslack, d_out_gain;
          ScratchBuf<int> d_out_moves;
          if (!d_cslack.upload(h_cslack, st) || !d_out_moves.ensure((size_t)B_w, st) ||
              !d_out_gain.ensure((size_t)B_w, st)) {
            return false;
          }
          uint64_t wseed = pass_seed ^ ((uint64_t)(cw + 1) * 0x517cc1b727220a95ULL);
          {
            detail::StageSlot ks =
                detail::stage_slot(&detail::StageAcc::fm_kernel_ms, &detail::StageAcc::n_kernel);
            detail::StageClock kernel_clk(ks.ms, ks.n);
            if (!launch_pocket_fm_kway(st, B_w, k, max_stale, wseed, d_cslack.ptr, d_wp_v_ptr.ptr,
                                       d_wp_v_loc.ptr, g->vw.ptr, d_wave_part.ptr, d_v_ext_save.ptr,
                                       d_pnet_w.ptr, d_pnet_eh.ptr, d_pnet_in_cnt.ptr,
                                       d_pnet_pin_ptr.ptr, d_pnet_pins.ptr, d_pv_net_ptr.ptr,
                                       d_pv_nets.ptr, g->part.ptr, d_out_moves.ptr,
                                       d_out_gain.ptr)) {
              return false;
            }
            if (stage_scope.on && cudaStreamSynchronize(st) != cudaSuccess) return false;
          }

          std::vector<int> h_moves((size_t)B_w, 0);
          if (cudaMemcpyAsync(h_moves.data(), d_out_moves.ptr, (size_t)B_w * sizeof(int),
                              cudaMemcpyDeviceToHost, st) != cudaSuccess ||
              cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
          }
          for (int m : h_moves) loc_wave_moves += m;
        }
      }

      int glob_wave_moves = loc_wave_moves;
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Allreduce(&loc_wave_moves, &glob_wave_moves, 1, MPI_INT, MPI_SUM, dc.comm);
      }
      if (glob_wave_moves <= 0) continue;

      // Exact global km1 verification + optional rebalance + monotonic guard
      int64_t cur_km1 = 0;
      std::vector<int64_t> cur_pw;
      if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr,
                               &mask_cache) ||
          !sync_kway_pw(dc, *g, k, &d_pw, &cur_pw)) {
        return false;
      }
      int64_t cur_max_pw = 0;
      for (int p = 0; p < k; ++p) cur_max_pw = std::max(cur_max_pw, cur_pw[(size_t)p]);
      bool cur_bal = ((double)cur_max_pw <= cap_d + 1e-6);
      if (!cur_bal) {
        bool rebal_masks_valid = true;
        int rmv = 0;
        if (!kway_rebalance_with_state(dc, g, k, params.eps, &d_net_has, &d_net_two,
                                       &rebal_masks_valid, d_owned_ext.ptr, &deg_buckets, &d_pw,
                                       &cur_pw, &rmv, /*pw_valid=*/true, &mask_cache)) {
          return false;
        }
        if (!rebal_masks_valid || rmv > 0) {
          if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr,
                                   &mask_cache)) {
            return false;
          }
        }
        cur_max_pw = 0;
        for (int p = 0; p < k; ++p) cur_max_pw = std::max(cur_max_pw, cur_pw[(size_t)p]);
        cur_bal = ((double)cur_max_pw <= cap_d + 1e-6);
      }

      bool better = (cur_bal && !best_bal) || (cur_bal == best_bal && cur_km1 < best_km1);
      if (better) {
        int64_t prev_km1 = best_km1;
        best_bal = cur_bal;
        best_km1 = cur_km1;
        best_pw = cur_pw;
        if (n_loc_nets > 0 &&
            (cudaMemcpyAsync(d_best_has.ptr, d_net_has.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
             cudaMemcpyAsync(d_best_two.ptr, d_net_two.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
          return false;
        }
        // Adaptive probe stop on fine levels: stop extra waves if gain tapers off
        if (g->n > 2000000 && cw >= 1 && (prev_km1 - best_km1) * 400 < prev_km1) break;
      } else {
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_wave_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
        if (n_loc_nets > 0 &&
            (cudaMemcpyAsync(d_net_has.ptr, d_best_has.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
             cudaMemcpyAsync(d_net_two.ptr, d_best_two.ptr, (size_t)n_loc_nets * sizeof(int64_t),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
          return false;
        }
        mask_cache.invalidate();
        if (g->n > 2000000 && cw >= 1) break;
      }
    }

    if (best_km1 >= pass_start_km1 ||
        (g->n > 2000000 && (pass_start_km1 - best_km1) * 500 < pass_start_km1)) {
      break;
    }
  }

  g->has_ghosts = false;
  g->ghost_bins = 0;
  if (stage_scope.on) {
    const detail::StageAcc& a = stage_scope.acc;
    std::fprintf(stderr,
                 "[STAGE_FM_KWAY] rank=%d k=%d n=%d nnets=%d loc=%d refresh=%.1f n_refresh=%d "
                 "excl=%.1f n_excl=%d weights=%.1f rebal=%.1f build=%.1f color=%.1f wave=%.1f "
                 "kernel=%.1f n_kernel=%d\n",
                 detail::stage_world_rank(), k, g->n, g->nnets, loc, a.refresh_ms, a.n_refresh,
                 a.fm_excl_ms, a.n_excl, a.weights_ms, a.rebal_ms, a.fm_build_ms, a.fm_color_ms,
                 a.fm_wave_ms, a.fm_kernel_ms, a.n_kernel);
    std::fflush(stderr);
  }
  return true;
}

}  // namespace

bool device_localized_fm_kway(const DeviceComm& dc, DeviceDistGraph* g, int k,
                              const RefineParams& params, const DeviceComm* self_dc_opt) {
  if (!g || k < 2 || k > 64) return false;
  if (k == 2) return device_localized_fm_bisect(dc, g, params, self_dc_opt);
  if (g->n <= 1) return true;

  // Regime A: copy the coarse graph onto every rank and run one start per rank.
  if (dc.nranks > 1 &&
      device_can_replicate_coarsest(dc, *g, kFmReplicateMaxN, kFmReplicateMaxPins)) {
    const DeviceComm* sdc = self_dc_opt;
    DeviceComm local_self_dc;
    if (!sdc) {
      if (!init_device_comm(MPI_COMM_SELF, &local_self_dc)) return false;
      sdc = &local_self_dc;
    }
    DeviceDistGraph rep;
    if (!device_replicate_graph(dc, *g, *sdc, &rep)) return false;

    RefineParams rp_r = params;
    rp_r.seed = params.seed ^ ((uint64_t)(dc.rank + 1) * 0x9e3779b97f4a7c15ULL);
    bool fm_ok = run_localized_fm_kway_core(*sdc, &rep, k, rp_r);

    DevBuf<int64_t> d_nh(*sdc), d_nt(*sdc), d_pw(*sdc);
    std::vector<int64_t> h_pw;
    int64_t km1 = 0;
    if (fm_ok && (!device_ensure_net_plans(*sdc, &rep) ||
                  !sync_kway_net_masks(*sdc, rep, k, &d_nh, &d_nt, &km1, nullptr) ||
                  !sync_kway_pw(*sdc, rep, k, &d_pw, &h_pw))) {
      fm_ok = false;
    }
    if (!all_ranks_ok(dc, fm_ok)) return false;
    int64_t tot_w = 0, max_pw = 0;
    for (int p = 0; p < k; ++p) {
      tot_w += h_pw[(size_t)p];
      max_pw = std::max(max_pw, h_pw[(size_t)p]);
    }
    double cap = (1.0 + params.eps) * (double)tot_w / (double)k;
    int64_t bal = ((double)max_pw <= cap + 1e-6) ? 1LL : 0LL;

    int64_t loc_meta[4] = {bal, km1, max_pw, (int64_t)dc.rank};
    std::vector<int64_t> all_meta((size_t)dc.nranks * 4, 0);
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allgather(loc_meta, 4, MPI_LONG_LONG, all_meta.data(), 4, MPI_LONG_LONG, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
    }
    int win_rank = 0;
    for (int r = 1; r < dc.nranks; ++r) {
      int64_t rb = all_meta[(size_t)r * 4 + 0];
      int64_t rk = all_meta[(size_t)r * 4 + 1];
      int64_t rm = all_meta[(size_t)r * 4 + 2];
      int64_t wb = all_meta[(size_t)win_rank * 4 + 0];
      int64_t wk = all_meta[(size_t)win_rank * 4 + 1];
      int64_t wm = all_meta[(size_t)win_rank * 4 + 2];
      if ((rb > wb) || (rb == wb && (rk < wk || (rk == wk && rm < wm)))) {
        win_rank = r;
      }
    }

    return broadcast_rep_part_to_dist(dc, sdc, rep, win_rank, g);
  }

  return run_localized_fm_kway_core(dc, g, k, params);
}

}  // namespace gpu

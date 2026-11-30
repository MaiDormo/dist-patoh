#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cub/cub.cuh>
#include <utility>
#include <vector>

#include "gpu/device_refine.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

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

__global__ void k_mark_sharded_flag(int nnets, const uint32_t* __restrict__ net_size_sharded,
                                    int* __restrict__ is_sh) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnets) is_sh[e] = ((net_size_sharded[e] & 0x80000000u) != 0u) ? 1 : 0;
}

__global__ void k_build_sharded_net_list(int nnets, const int* __restrict__ is_sh,
                                         const int64_t* __restrict__ sh_slot_ptr,
                                         int* __restrict__ sh_net_id) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnets && is_sh[e]) sh_net_id[(int)sh_slot_ptr[e]] = e;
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

// ---------- Gain Evaluation & Jet Wave Kernels ----------

__global__ void k_jet_eval_gains(int loc, int v_lo, int nnets, bool unit_net_w,
                                 const int64_t* __restrict__ inc_ptr,
                                 const int* __restrict__ inc_data, const int* __restrict__ net_w,
                                 const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
                                 const int* __restrict__ part, int* __restrict__ out_gains,
                                 uint8_t* __restrict__ out_bnd) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int p = part[v_lo + li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int gain = 0;
  uint8_t bnd = 0;
  for (int64_t j = nb; j < ne; ++j) {
    uint8_t s0 = g0[j], s1 = g1[j];
    if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1)) bnd = 1;
    if (s0 == 255 || s1 == 255) continue;
    int e = inc_data[j];
    int w = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
    if (w < 1) w = 1;
    if (p == 0) {
      if (s0 == 1) gain += w;
      if (s1 == 0) gain -= w;
    } else {
      if (s1 == 1) gain += w;
      if (s0 == 0) gain -= w;
    }
  }
  out_gains[li] = gain;
  out_bnd[li] = bnd;
}

__global__ void k_jet_eval_gains_pfanout(
    int loc, int v_lo, int nnets, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_data, const int* __restrict__ net_w, const uint8_t* __restrict__ g0,
    const uint8_t* __restrict__ g1, const int* __restrict__ part, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_bnd) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int p = part[v_lo + li] ? 1 : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t gain_q10 = 0;
  uint8_t bnd = 0;
  for (int64_t j = nb; j < ne; ++j) {
    uint8_t s0 = g0[j], s1 = g1[j];
    if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1)) bnd = 1;
    if (s0 == 255 || s1 == 255) continue;
    int e = inc_data[j];
    int64_t w = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1LL : (int64_t)net_w[e];
    if (w < 1) w = 1;
    int smy = (p == 0) ? (int)s0 : (int)s1;
    int soth = (p == 0) ? (int)s1 : (int)s0;
    if (smy <= 0) continue;
    int a = (smy - 1 < 9) ? lut.v[smy - 1] : 0;
    int b = (soth < 9) ? lut.v[soth] : 0;
    gain_q10 += w * (int64_t)(a - b);
  }
  if (gain_q10 > 2000000000LL) gain_q10 = 2000000000LL;
  if (gain_q10 < -2000000000LL) gain_q10 = -2000000000LL;
  out_gains[li] = (int)gain_q10;
  out_bnd[li] = bnd;
}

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
    int n_owned, int nnets, int tau_net, const uint32_t* __restrict__ net_size_sharded,
    const int* __restrict__ owned_ids, const int64_t* __restrict__ owned_ptr,
    const int* __restrict__ owned_data, const int* __restrict__ cand_gain,
    const uint32_t* __restrict__ cand_prio, uint32_t* __restrict__ suppressed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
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

// ---------- Rebalance & GGGP Kernels ----------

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
  // Bias loss into unsigned uint32 range preserving order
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

__global__ void k_sync_loc_part_check(int n_verts, int val, int* __restrict__ part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n_verts) part[v] = val;
}

__global__ void k_set_single_vertex(int target_v, int val, int* __restrict__ part) {
  if (threadIdx.x == 0 && blockIdx.x == 0) part[target_v] = val;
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

bool eval_gains_local(const gpu::DeviceDistGraph& g, cudaStream_t st, int loc, int v_lo, int p_q10,
                      gpu::DevBuf<int>* out_gains, gpu::DevBuf<uint8_t>* out_bnd) {
  if (!out_gains->ensure((size_t)loc) || !out_bnd->ensure((size_t)loc)) return false;
  if (loc <= 0) return true;
  if (p_q10 >= 1024 || g.inc_data.len == 0) {
    k_jet_eval_gains<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, g.nnets, g.unit_net_w, g.inc_ptr.ptr, g.inc_data.ptr, g.net_w.ptr, g.g0_flat.ptr,
        g.g1_flat.ptr, g.part.ptr, out_gains->ptr, out_bnd->ptr);
  } else {
    PfLut9 lut = make_pf_lut(p_q10);
    k_jet_eval_gains_pfanout<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, g.nnets, g.unit_net_w, g.inc_ptr.ptr, g.inc_data.ptr, g.net_w.ptr, g.g0_flat.ptr,
        g.g1_flat.ptr, g.part.ptr, lut, out_gains->ptr, out_bnd->ptr);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool compute_sharded_hub_sigs(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int* out_S,
                              gpu::DevBuf<int64_t>* out_sh_slot_ptr,
                              gpu::DevBuf<int>* out_sh_net_id, gpu::DevBuf<int>* out_sh_s01) {
  cudaStream_t st = dc.stream;
  *out_S = 0;
  if (g.nnets <= 0) return true;
  gpu::DevBuf<int> d_is_sh;
  if (!d_is_sh.ensure((size_t)g.nnets)) return false;
  k_mark_sharded_flag<<<grid_for(g.nnets), kBlockSize, 0, st>>>(g.nnets, g.net_size_sharded.ptr,
                                                                d_is_sh.ptr);
  int64_t S64 = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_is_sh.ptr, g.nnets, out_sh_slot_ptr, &S64)) {
    return false;
  }
  int S = (int)S64;
  *out_S = S;
  if (S <= 0) return true;

  if (!out_sh_net_id->ensure((size_t)S) || !out_sh_s01->ensure((size_t)S * 2) ||
      cudaMemsetAsync(out_sh_s01->ptr, 0, (size_t)S * 2 * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_build_sharded_net_list<<<grid_for(g.nnets), kBlockSize, 0, st>>>(
      g.nnets, d_is_sh.ptr, out_sh_slot_ptr->ptr, out_sh_net_id->ptr);
  int n_hubs = (int)g.hub_ids.len;
  int64_t tot_hp = (int64_t)g.hub_data.len;
  if (n_hubs > 0 && tot_hp > 0 && g.n > 0) {
    k_accum_hub_sig_pins<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
        tot_hp, n_hubs, g.nnets, g.n, g.hub_ids.ptr, g.hub_ptr.ptr, g.hub_data.ptr,
        out_sh_slot_ptr->ptr, g.part.ptr, out_sh_s01->ptr);
  }
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;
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
    return cudaStreamSynchronize(st) == cudaSuccess;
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

  gpu::DevBuf<int> d_gains, d_loc_active, d_act_cnt;
  gpu::DevBuf<uint8_t> d_bnd;
  if (!eval_gains_local(*g, st, loc, v_lo, p_q10, &d_gains, &d_bnd) ||
      !d_loc_active.ensure((size_t)loc) || !d_act_cnt.ensure(1) ||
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
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;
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
  if (n_owned > 0 && g->nnets > 0) {
    k_jet_suppress_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g->nnets, g->tau_net, g->net_size_sharded.ptr, g->owned_ids.ptr, g->owned_ptr.ptr,
        g->owned_data.ptr, d_cand_gain.ptr, d_cand_prio.ptr, d_suppressed.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_max(dc, d_suppressed)) return false;

  // Flip surviving non-suppressed local movers and sync global part
  gpu::DevBuf<int> d_loc_part, d_moved;
  if (!d_loc_part.ensure((size_t)loc) || !d_moved.ensure(1) ||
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

  gpu::DevBuf<int> d_gains, d_bucket;
  gpu::DevBuf<uint8_t> d_bnd;
  gpu::DevBuf<unsigned long long> d_loc_bw;
  if (!eval_gains_local(*g, st, loc, v_lo, 1024, &d_gains, &d_bnd) ||
      !d_bucket.ensure((size_t)loc) || !d_loc_bw.ensure(64) ||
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

  gpu::DevBuf<int> d_loc_part, d_moved_cnt, d_crit_cnt;
  if (!d_loc_part.ensure((size_t)loc) || !d_moved_cnt.ensure(1) || !d_crit_cnt.ensure(1) ||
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
    gpu::DevBuf<int> d_cur, d_vals, d_svals, d_crit_w;
    gpu::DevBuf<uint64_t> d_keys, d_skeys;
    gpu::DevBuf<int64_t> d_w_pref;
    if (!d_cur.ensure(1) || cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_keys.ensure((size_t)n_crit) || !d_vals.ensure((size_t)n_crit) ||
        !d_crit_w.ensure((size_t)n_crit) || !d_w_pref.ensure((size_t)n_crit + 1)) {
      return false;
    }
    k_rebal_pack_crit<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, cutoff_b, d_bucket.ptr, d_gains.ptr, d_cur.ptr, d_keys.ptr, d_vals.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_crit, d_keys, &d_skeys, d_vals, &d_svals)) {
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
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;
  }
  if (!device_allreduce_sum(dc, d_pw)) return false;
  std::vector<int64_t> pw;
  if (!d_pw.download(pw) || pw.size() < 2) return false;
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
    DevBuf<int> d_sig0, d_sig1;
    if (!d_sig0.ensure((size_t)n_owned) || !d_sig1.ensure((size_t)n_owned) ||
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
  DevBuf<int64_t> d_sh_slot_ptr;
  DevBuf<int> d_sh_net_id, d_sh_s01;
  if (!compute_sharded_hub_sigs(dc, g, &S, &d_sh_slot_ptr, &d_sh_net_id, &d_sh_s01)) return false;
  if (S > 0) {
    k_sum_cut_hubs<<<grid_for(S), kBlockSize, 0, st>>>(
        S, dc.rank, g.unit_net_w, g.net_w.ptr, g.net_owner.ptr, d_sh_net_id.ptr, d_sh_s01.ptr,
        reinterpret_cast<unsigned long long*>(d_cut.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (cudaStreamSynchronize(st) != cudaSuccess || !device_allreduce_sum(dc, d_cut)) return false;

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
  DevBuf<int64_t> d_sh_slot_ptr;
  DevBuf<int> d_sh_net_id, d_sh_s01;
  if (!compute_sharded_hub_sigs(dc, *g, &S, &d_sh_slot_ptr, &d_sh_net_id, &d_sh_s01)) {
    return false;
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
    DevBuf<uint32_t> d_net_sig_pk;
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
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess ||
        !device_allreduce_max(dc, d_net_sig_pk)) {
      return false;
    }

    size_t inc_len = g->inc_data.len;
    if (!g->g0_flat.ensure(inc_len) || !g->g1_flat.ensure(inc_len)) return false;
    if (inc_len > 0) {
      k_fill_ghost_slots<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
          (int64_t)inc_len, g->nnets, g->inc_data.ptr, d_net_sig_pk.ptr, g->g0_flat.ptr,
          g->g1_flat.ptr);
      if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
    }
  } else {
    g->g0_flat.reset();
    g->g1_flat.reset();
  }

  g->has_ghosts = true;
  return true;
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

  if (!device_refresh_ghosts(dc, g, params.bins)) return false;
  int64_t w0 = 0, w1 = 0, best_cut = 0;
  if (!device_part_weights(dc, *g, &w0, &w1) || !device_cut_connectivity(dc, *g, &best_cut)) {
    return false;
  }
  int64_t tot = w0 + w1;
  double cap = (1.0 + params.eps) * (double)tot / 2.0;
  bool best_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

  DevBuf<int> d_best_part;
  if (!d_best_part.ensure((size_t)g->n) ||
      cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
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
    if (!device_part_weights(dc, *g, &w0, &w1) || !device_cut_connectivity(dc, *g, &cur_cut)) {
      return false;
    }
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    if ((bal && !best_bal) || (bal == best_bal && cur_cut < best_cut)) {
      best_bal = bal;
      best_cut = cur_cut;
      if (cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      stale = 0;
    } else {
      if (!explore && cur_cut > best_cut && best_bal) {
        if (cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)g->n * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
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
  for (int s = 0; s < starts; ++s) {
    // Initialize all vertices in part 1 and pick deterministic seed vertex in part 0
    k_sync_loc_part_check<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 1, g->part.ptr);
    uint64_t h = (uint64_t)s * 0x9e3779b97f4a7c15ull ^ params.seed;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    int seed_v = (int)(h % (uint64_t)g->n);
    k_set_single_vertex<<<1, 1, 0, st>>>(seed_v, 0, g->part.ptr);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;

    int64_t w0 = 0, w1 = 0;
    if (!device_part_weights(dc, *g, &w0, &w1)) return false;
    int64_t target0 = (w0 + w1) / 2;

    // Grow part 0 via gain-ordered frontier waves until weight hits ~50%
    for (int step = 0; step < 64 && w0 < target0; ++step) {
      if (!device_refresh_ghosts(dc, g, 2)) return false;
      int64_t rem = std::max<int64_t>(1, target0 - w0);
      int64_t chunk = std::max<int64_t>(1, (step < 6) ? (rem / 2 + 1) : rem);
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

    RefineParams sp = params;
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
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
    }
  }

  g->part = std::move(d_best_part);
  return device_refresh_ghosts(dc, g, params.bins);
}

}  // namespace gpu

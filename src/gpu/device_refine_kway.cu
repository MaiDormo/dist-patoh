#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_refine_internal.cuh"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::apply_bucket_prefix_rebal;
using detail::build_owned_ext_scratch;
using detail::clamp_gain_i32;
using detail::dev_block_find_seg;
using detail::dev_bucket_for_loss;
using detail::dev_mix64;
using detail::dev_vtx_to_ext;
using detail::graph_v_range;
using detail::grid_for;
using detail::kBlockSize;
using detail::kEvalWarpsPerBlock;
using detail::kEvalWarpThreads;
using detail::mark_local_cands;
using detail::pull_part_ext;
using detail::scatter_loc_cand_gp;
using detail::ScratchBuf;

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

bool compute_kway_pw(const DeviceComm& dc, const DeviceDistGraph& g, int k, DevBuf<int64_t>* d_pw,
                     std::vector<int64_t>* h_pw) {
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
  if (!device_allreduce_sum(dc, *d_pw)) return false;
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

bool compute_kway_net_masks(const DeviceComm& dc, const DeviceDistGraph& g, int k,
                            DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                            int64_t* opt_km1_out, const int* owned_ext = nullptr) {
  cudaStream_t st = dc.stream;
  int n_loc_nets = g.n_loc_nets;
  if (g.nnets <= 0) {
    if (opt_km1_out) *opt_km1_out = 0;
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

  // Sparse boundary owned-net mask push (2 * int64_t per boundary net; zero [nnets] Allreduce)
  if (dc.nranks > 1) {
    int n_send = (int)g.net_send_owned_idx.len;
    std::vector<int64_t> sc2((size_t)dc.nranks, 0), rc2((size_t)dc.nranks, 0);
    for (int r = 0; r < dc.nranks; ++r) {
      sc2[(size_t)r] = g.net_send_cnt[(size_t)r] * 2;
      rc2[(size_t)r] = g.net_recv_cnt[(size_t)r] * 2;
    }
    DevBuf<int64_t> d_send_ht(dc), d_recv_ht(dc);
    if (n_send > 0) {
      if (!d_send_ht.ensure((size_t)n_send * 2)) return false;
      k_pack_boundary_kway_masks<<<grid_for(n_send), kBlockSize, 0, st>>>(
          n_send, g.net_send_owned_idx.ptr, d_owned_has.ptr, d_owned_two.ptr, d_send_ht.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!device_alltoallv_known(dc, d_send_ht, sc2, rc2, d_recv_ht)) return false;
    int n_recv = (int)(d_recv_ht.len / 2);
    if (n_recv > 0 && n_loc_nets > 0 && g.net_recv_loc_idx.len == (size_t)n_recv) {
      k_scatter_boundary_kway_masks<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, g.net_recv_loc_idx.ptr, d_recv_ht.ptr, d_net_has->ptr, d_net_two->ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  // Sparse owner-routed sharded hub (has, two) bitmask reduction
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
      DevBuf<int64_t> d_send_ht(dc), d_recv_ht(dc), d_reply_ht(dc), d_back_ht(dc);
      if (tot_send > 0) {
        if (!d_send_ht.ensure((size_t)tot_send * 2)) return false;
        k_pack_hub_ht_send<<<grid_for(tot_send), kBlockSize, 0, st>>>(
            (int)tot_send, g.hub_send_idx.ptr, d_loc_h.ptr, d_loc_t.ptr, d_send_ht.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_alltoallv_known(dc, d_send_ht, sc2, rc2, d_recv_ht)) return false;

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
          !device_alltoallv_known(dc, d_reply_ht, rc2, sc2, d_back_ht)) {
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
    DevBuf<int64_t> d_km1(dc);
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
    if (cudaGetLastError() != cudaSuccess || !device_allreduce_sum(dc, d_km1) ||
        cudaMemcpyAsync(opt_km1_out, d_km1.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool kway_rebalance_impl(const DeviceComm& dc, DeviceDistGraph* g, int k, double eps,
                         DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two, bool* masks_valid,
                         int* moved_out, const int* owned_ext = nullptr) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, nullptr, &loc)) return false;

  DevBuf<int64_t> d_pw(dc);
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

    int glob_moved = 0;
    if (!apply_bucket_prefix_rebal(dc, g, v_lo, loc, excess, d_loc_bw.ptr, d_bucket.ptr,
                                   d_gains.ptr, d_targets.ptr, &glob_moved)) {
      return false;
    }
    *masks_valid = false;
    total_moved += glob_moved;
    if (glob_moved == 0) break;

    if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
  }

  if (moved_out) *moved_out = total_moved;
  return true;
}

bool run_kway_jet_wave(const DeviceComm& dc, DeviceDistGraph* g, int k, int min_gain,
                       bool strict_cap, double wave_cap, uint64_t round_seed,
                       const DevBuf<int64_t>& d_pw, DevBuf<int64_t>* d_net_has,
                       DevBuf<int64_t>* d_net_two, bool* masks_valid, const int* owned_ext,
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
    if (cudaGetLastError() != cudaSuccess ||
        !mark_local_cands(st, loc, min_gain, d_gains.ptr, d_bnd.ptr, d_loc_active.ptr,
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

  DevBuf<int64_t> d_loc_cgp(dc), d_cgp_ext(dc);
  if (!d_loc_cgp.ensure((size_t)loc)) return false;
  if (!scatter_loc_cand_gp(st, loc, v_lo, round_seed, d_loc_active.ptr, d_gains.ptr,
                           d_loc_cgp.ptr)) {
    return false;
  }

  const int64_t* cgp_ptr = d_loc_cgp.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    if (!device_halo_pull(dc, g->vtx_halo, d_loc_cgp, &d_cgp_ext)) return false;
    cgp_ptr = d_cgp_ext.ptr;
    ghost_gid_ptr = g->vtx_halo.ghost_gid.ptr;
    n_ghost = g->vtx_halo.n_ghost;
  }

  int ext_len = loc + n_ghost;
  DevBuf<uint32_t> d_sup_ext(dc), d_loc_sup(dc);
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
    if (!device_halo_push_or(dc, g->vtx_halo, d_sup_ext, &d_loc_sup)) return false;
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
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
  }
  if (moved_out) *moved_out = glob_moved;
  return true;
}

}  // namespace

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

}  // namespace gpu

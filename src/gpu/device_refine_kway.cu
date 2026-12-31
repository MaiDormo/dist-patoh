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
using detail::build_jet_deg_buckets;
using detail::build_owned_ext_scratch;
using detail::clamp_gain_i32;
using detail::dev_block_find_seg;
using detail::dev_rebal_bucket;
using detail::dev_rebal_sort_key;
using detail::dev_mix64_u64;
using detail::dev_vtx_to_ext;
using detail::graph_v_range;
using detail::grid_for;
using detail::JetDegBuckets;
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

__device__ __forceinline__ int dev_find_seg_i64(const int64_t* __restrict__ disp, int nranks,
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

__global__ void k_kway_dirty_count(int n_send, int nranks, const int64_t* __restrict__ sdisp,
                                   const int* __restrict__ send_owned_idx,
                                   const int64_t* __restrict__ owned_has,
                                   const int64_t* __restrict__ owned_two,
                                   const int64_t* __restrict__ prev_send_ht,
                                   uint8_t* __restrict__ dirty_flag,
                                   int* __restrict__ dirty_cnt) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  int64_t h = owned_has[i];
  int64_t t = owned_two[i];
  uint8_t d = (h != prev_send_ht[(int64_t)k * 2] || t != prev_send_ht[(int64_t)k * 2 + 1]) ? 1 : 0;
  dirty_flag[k] = d;
  if (d) {
    int r = dev_find_seg_i64(sdisp, nranks, (int64_t)k);
    atomicAdd(&dirty_cnt[r], 1);
  }
}

__device__ __forceinline__ void dev_store_ht(uint8_t* __restrict__ buf, int64_t idx, int ht_bytes,
                                             uint64_t h, uint64_t t) {
  if (ht_bytes == 1) {
    buf[idx] = (uint8_t)((h & 0xfULL) | ((t & 0xfULL) << 4));
  } else if (ht_bytes == 4) {
    reinterpret_cast<uint32_t*>(buf)[idx] = (uint32_t)((h & 0xffffULL) | ((t & 0xffffULL) << 16));
  } else if (ht_bytes == 8) {
    reinterpret_cast<uint64_t*>(buf)[idx] = (h & 0xffffffffULL) | ((t & 0xffffffffULL) << 32);
  } else {
    uint64_t* p = reinterpret_cast<uint64_t*>(buf) + idx * 2;
    p[0] = h;
    p[1] = t;
  }
}

__device__ __forceinline__ void dev_load_ht(const uint8_t* __restrict__ buf, int64_t idx,
                                            int ht_bytes, uint64_t* h, uint64_t* t) {
  if (ht_bytes == 1) {
    uint8_t b = buf[idx];
    *h = (uint64_t)(b & 0xfu);
    *t = (uint64_t)(b >> 4);
  } else if (ht_bytes == 4) {
    uint32_t w = reinterpret_cast<const uint32_t*>(buf)[idx];
    *h = (uint64_t)(w & 0xffffu);
    *t = (uint64_t)(w >> 16);
  } else if (ht_bytes == 8) {
    uint64_t q = reinterpret_cast<const uint64_t*>(buf)[idx];
    *h = q & 0xffffffffULL;
    *t = q >> 32;
  } else {
    const uint64_t* p = reinterpret_cast<const uint64_t*>(buf) + idx * 2;
    *h = p[0];
    *t = p[1];
  }
}

__global__ void k_kway_dirty_pack(int n_send, int nranks, int dwords,
                                  const int64_t* __restrict__ sdisp,
                                  const int* __restrict__ send_owned_idx,
                                  const int64_t* __restrict__ owned_has,
                                  const int64_t* __restrict__ owned_two,
                                  const uint8_t* __restrict__ dirty_flag,
                                  int* __restrict__ dirty_cur,
                                  int64_t* __restrict__ prev_send_ht,
                                  int* __restrict__ dirty_pk) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send || !dirty_flag[k]) return;
  int r = dev_find_seg_i64(sdisp, nranks, (int64_t)k);
  int pos = atomicAdd(&dirty_cur[r], 1);
  int i = send_owned_idx[k];
  int64_t h = owned_has[i];
  int64_t t = owned_two[i];
  uint64_t hu = (uint64_t)h;
  uint64_t tu = (uint64_t)t;
  int64_t base = (int64_t)pos * dwords;
  dirty_pk[base + 0] = k - (int)sdisp[r];
  if (dwords == 2) {
    dirty_pk[base + 1] = (int)(uint32_t)((hu & 0xffffULL) | ((tu & 0xffffULL) << 16));
  } else if (dwords == 3) {
    dirty_pk[base + 1] = (int)(uint32_t)(hu & 0xffffffffULL);
    dirty_pk[base + 2] = (int)(uint32_t)(tu & 0xffffffffULL);
  } else {
    dirty_pk[base + 1] = (int)(uint32_t)(hu & 0xffffffffULL);
    dirty_pk[base + 2] = (int)(uint32_t)(hu >> 32);
    dirty_pk[base + 3] = (int)(uint32_t)(tu & 0xffffffffULL);
    dirty_pk[base + 4] = (int)(uint32_t)(tu >> 32);
  }
  prev_send_ht[(int64_t)k * 2 + 0] = h;
  prev_send_ht[(int64_t)k * 2 + 1] = t;
}

__global__ void k_scatter_dirty_kway_masks(int n_recv, int nranks, int dwords,
                                           const int64_t* __restrict__ dirty_rdisp,
                                           const int64_t* __restrict__ orig_rdisp,
                                           const int* __restrict__ recv_pk,
                                           const int* __restrict__ recv_loc_idx,
                                           int64_t* __restrict__ loc_net_has,
                                           int64_t* __restrict__ loc_net_two) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n_recv) return;
  int src = dev_find_seg_i64(dirty_rdisp, nranks, (int64_t)j);
  int64_t base = (int64_t)j * dwords;
  int64_t k = orig_rdisp[src] + (int64_t)recv_pk[base + 0];
  int le = recv_loc_idx[k];
  if (le >= 0) {
    uint64_t hu = 0ULL, tu = 0ULL;
    if (dwords == 2) {
      uint32_t w = (uint32_t)recv_pk[base + 1];
      hu = (uint64_t)(w & 0xffffu);
      tu = (uint64_t)(w >> 16);
    } else if (dwords == 3) {
      hu = (uint64_t)(uint32_t)recv_pk[base + 1];
      tu = (uint64_t)(uint32_t)recv_pk[base + 2];
    } else {
      hu = (uint64_t)(uint32_t)recv_pk[base + 1] | ((uint64_t)(uint32_t)recv_pk[base + 2] << 32);
      tu = (uint64_t)(uint32_t)recv_pk[base + 3] | ((uint64_t)(uint32_t)recv_pk[base + 4] << 32);
    }
    loc_net_has[le] = (int64_t)hu;
    loc_net_two[le] = (int64_t)tu;
  }
}

__global__ void k_trace_mask_ht_stats(int n_send, int ht_bytes,
                                      const uint8_t* __restrict__ send_ht,
                                      unsigned long long* __restrict__ out5) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long c0 = 0, c1 = 0, c2 = 0, ct0 = 0, ctnz = 0;
  if (i < n_send) {
    uint64_t h = 0ULL, t = 0ULL;
    dev_load_ht(send_ht, (int64_t)i, ht_bytes, &h, &t);
    int ph = __popcll(h);
    if (h == 0ULL) c0 = 1;
    else if (ph == 1 && t == 0ULL) c1 = 1;
    else if (ph == 2 && t == 0ULL) c2 = 1;
    if (t == 0ULL) ct0 = 1;
    else ctnz = 1;
  }
  for (int off = 16; off > 0; off >>= 1) {
    c0 += __shfl_down_sync(0xffffffffu, c0, off);
    c1 += __shfl_down_sync(0xffffffffu, c1, off);
    c2 += __shfl_down_sync(0xffffffffu, c2, off);
    ct0 += __shfl_down_sync(0xffffffffu, ct0, off);
    ctnz += __shfl_down_sync(0xffffffffu, ctnz, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (c0) atomicAdd(&out5[0], c0);
    if (c1) atomicAdd(&out5[1], c1);
    if (c2) atomicAdd(&out5[2], c2);
    if (ct0) atomicAdd(&out5[3], ct0);
    if (ctnz) atomicAdd(&out5[4], ctnz);
  }
}

__global__ void k_pack_boundary_kway_masks(int n_send, int ht_bytes,
                                           const int* __restrict__ send_owned_idx,
                                           const int64_t* __restrict__ owned_has,
                                           const int64_t* __restrict__ owned_two,
                                           uint8_t* __restrict__ send_ht) {
  int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int i = send_owned_idx[k];
  dev_store_ht(send_ht, k, ht_bytes, (uint64_t)owned_has[i], (uint64_t)owned_two[i]);
}

__global__ void k_scatter_boundary_kway_masks(int n_recv, int ht_bytes,
                                              const int* __restrict__ recv_loc_idx,
                                              const uint8_t* __restrict__ recv_ht,
                                              int64_t* __restrict__ loc_net_has,
                                              int64_t* __restrict__ loc_net_two) {
  int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int le = recv_loc_idx[k];
  if (le >= 0) {
    uint64_t h = 0ULL, t = 0ULL;
    dev_load_ht(recv_ht, k, ht_bytes, &h, &t);
    loc_net_has[le] = (int64_t)h;
    loc_net_two[le] = (int64_t)t;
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
  unsigned long long my_h = 0ULL;
  if (hi >= 0) {
    int v = hub_data[p];
    if (v >= v_lo && v < v_hi) {
      int pr = part_loc[v - v_lo];
      if (pr >= 0 && pr < k) my_h = 1ULL << pr;
    }
  }
  unsigned long long my_t = 0ULL;
  uint32_t peers = __match_any_sync(0xffffffffu, hi);
  if (peers == 0xffffffffu) {
    int lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
      unsigned long long oh = __shfl_down_sync(0xffffffffu, my_h, off);
      unsigned long long ot = __shfl_down_sync(0xffffffffu, my_t, off);
      if (lane + off < 32) {
        my_t |= ot | (my_h & oh);
        my_h |= oh;
      }
    }
    if (lane == 0 && hi >= 0 && my_h) {
      unsigned long long prev = atomicOr(&loc_has[hi], my_h);
      unsigned long long add_t = my_t | (prev & my_h);
      if (add_t) atomicOr(&loc_two[hi], add_t);
    }
    return;
  }
  if (hi >= 0 && my_h) {
    unsigned long long prev = atomicOr(&loc_has[hi], my_h);
    if (prev & my_h) atomicOr(&loc_two[hi], my_h);
  }
}

__global__ void k_pack_hub_ht_send(int n, int ht_bytes, const int* __restrict__ send_idx,
                                   const unsigned long long* __restrict__ loc_has,
                                   const unsigned long long* __restrict__ loc_two,
                                   uint8_t* __restrict__ out_ht) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  dev_store_ht(out_ht, (int64_t)k, ht_bytes, (uint64_t)loc_has[hi], (uint64_t)loc_two[hi]);
}

__global__ void k_accum_own_hub_ht(int n_recv, int ht_bytes, const int* __restrict__ recv_slot,
                                   const uint8_t* __restrict__ recv_ht,
                                   unsigned long long* __restrict__ own_has,
                                   unsigned long long* __restrict__ own_two) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  if (s < 0) return;
  uint64_t h = 0ULL, t = 0ULL;
  dev_load_ht(recv_ht, (int64_t)k, ht_bytes, &h, &t);
  unsigned long long prev = atomicOr(&own_has[s], (unsigned long long)h);
  unsigned long long t_add = (unsigned long long)t | (prev & (unsigned long long)h);
  if (t_add) atomicOr(&own_two[s], t_add);
}

__global__ void k_gather_own_hub_ht(int n_recv, int ht_bytes, const int* __restrict__ recv_slot,
                                    const unsigned long long* __restrict__ own_has,
                                    const unsigned long long* __restrict__ own_two,
                                    uint8_t* __restrict__ reply_ht) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_recv) return;
  int s = recv_slot[k];
  uint64_t h = (s >= 0) ? (uint64_t)own_has[s] : 0ULL;
  uint64_t t = (s >= 0) ? (uint64_t)own_two[s] : 0ULL;
  dev_store_ht(reply_ht, (int64_t)k, ht_bytes, h, t);
}

__global__ void k_unpack_hub_ht_to_loc(int n, int ht_bytes, const int* __restrict__ send_idx,
                                       const int* __restrict__ hub_loc_net,
                                       const uint8_t* __restrict__ recv_ht,
                                       int64_t* __restrict__ loc_net_has,
                                       int64_t* __restrict__ loc_net_two) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int hi = send_idx[k];
  int le = hub_loc_net[hi];
  if (le >= 0) {
    uint64_t h = 0ULL, t = 0ULL;
    dev_load_ht(recv_ht, (int64_t)k, ht_bytes, &h, &t);
    loc_net_has[le] = (int64_t)h;
    loc_net_two[le] = (int64_t)t;
  }
}

__device__ __host__ __forceinline__ uint64_t dev_node_mask(int node_size, int nd,
                                                           uint64_t full_mask) {
  int shift = nd * node_size;
  if (shift >= 64) return 0ULL;
  uint64_t m = (node_size >= 64) ? ~0ULL : ((1ULL << node_size) - 1ULL);
  return (m << shift) & full_mask;
}

__device__ __host__ __forceinline__ int dev_count_nodes_mask(uint64_t h, int k, int node_size,
                                                             uint64_t full_mask) {
  int cnt = 0;
  int n_nodes = (k + node_size - 1) / node_size;
  for (int nd = 0; nd < n_nodes; ++nd) {
    if (h & dev_node_mask(node_size, nd, full_mask)) ++cnt;
  }
  return cnt;
}

__global__ void k_kway_sum_km1_arr(int n, bool unit_net_w, const int* __restrict__ w_arr,
                                   const int64_t* __restrict__ has_arr,
                                   unsigned long long* __restrict__ out_km1, int k = 0,
                                   int topo_beta = 0, int topo_node_size = 0) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long v = 0ULL;
  if (i < n) {
    uint64_t h = (uint64_t)has_arr[i];
    int parts = __popcll((unsigned long long)h);
    if (parts > 1) {
      int w = (unit_net_w || !w_arr) ? 1 : w_arr[i];
      if (w < 1) w = 1;
      int64_t coeff = (int64_t)(parts - 1);
      if (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k) {
        uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
        int nodes = dev_count_nodes_mask(h, k, topo_node_size, full_mask);
        if (nodes > 1) coeff += (int64_t)topo_beta * (int64_t)(nodes - 1);
      }
      v = (unsigned long long)w * (unsigned long long)coeff;
    }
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
    if (tid == 0 && s > 0ULL) atomicAdd(out_km1, s);
  }
}

__device__ __forceinline__ void dev_accum_net_conn_reg16(
    int k, uint64_t from_bit, uint64_t full_mask, uint64_t h, uint64_t one, int64_t w,
    int64_t conn[16], int64_t* l_tot, int64_t* l_save, uint64_t* l_adj, bool use_topo,
    int topo_beta, int topo_node_size, int from_node, uint64_t sn_mask, int n_nodes,
    int64_t node_conn[8]) {
  if (one & from_bit) *l_save += w;
  uint64_t other_mask = full_mask & ~from_bit;
  uint64_t cand = h & other_mask;
  *l_adj |= cand;
  if (cand == 0ULL) {
    *l_tot += w;
  } else if (cand != other_mask) {
    int c_cnt = __popcll((unsigned long long)cand);
    if (c_cnt <= ((k - 1) >> 1)) {
      *l_tot += w;
      while (cand) {
        int tp = __ffsll((long long)cand) - 1;
        cand &= (cand - 1ULL);
        conn[tp] += w;
      }
    } else {
      uint64_t miss = other_mask & ~cand;
      while (miss) {
        int tp = __ffsll((long long)miss) - 1;
        miss &= (miss - 1ULL);
        conn[tp] -= w;
      }
    }
  }
  if (use_topo) {
    int64_t bw = (int64_t)topo_beta * w;
    bool node_lost = ((h & sn_mask) == from_bit) && ((one & from_bit) != 0ULL);
    for (int nd = 0; nd < n_nodes; ++nd) {
      if (nd == from_node) continue;
      uint64_t nm = dev_node_mask(topo_node_size, nd, full_mask);
      if (node_lost) {
        if (h & nm) node_conn[nd] += bw;
      } else if ((h & nm) == 0ULL) {
        node_conn[nd] -= bw;
      }
    }
  }
}

__device__ __forceinline__ void dev_accum_net_conn(int k, uint64_t from_bit, uint64_t full_mask,
                                                   uint64_t h, uint64_t one, int64_t w,
                                                   int64_t* sm_conn_wid, int64_t* l_tot,
                                                   int64_t* l_save, uint64_t* l_adj, bool use_topo,
                                                   int topo_beta, int topo_node_size, int from_node,
                                                   uint64_t sn_mask, int n_nodes,
                                                   int64_t* sm_node_conn_wid) {
  if (one & from_bit) *l_save += w;
  uint64_t other_mask = full_mask & ~from_bit;
  uint64_t cand = h & other_mask;
  *l_adj |= cand;
  if (cand == 0ULL) {
    *l_tot += w;
  } else if (cand != other_mask) {
    int c_cnt = __popcll((unsigned long long)cand);
    if (c_cnt <= ((k - 1) >> 1)) {
      *l_tot += w;
      while (cand) {
        int tp = __ffsll((long long)cand) - 1;
        cand &= (cand - 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn_wid[tp]),
                  static_cast<unsigned long long>(w));
      }
    } else {
      // More parts are present than missing. Add -w on each missing part.
      uint64_t miss = other_mask & ~cand;
      unsigned long long neg_w = static_cast<unsigned long long>(-w);
      while (miss) {
        int tp = __ffsll((long long)miss) - 1;
        miss &= (miss - 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&sm_conn_wid[tp]), neg_w);
      }
    }
  }
  if (use_topo) {
    int64_t bw = (int64_t)topo_beta * w;
    bool node_lost = ((h & sn_mask) == from_bit) && ((one & from_bit) != 0ULL);
    for (int nd = 0; nd < n_nodes; ++nd) {
      if (nd == from_node) continue;
      uint64_t nm = dev_node_mask(topo_node_size, nd, full_mask);
      if (node_lost) {
        if (h & nm) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&sm_node_conn_wid[nd]),
                    static_cast<unsigned long long>(bw));
        }
      } else if ((h & nm) == 0ULL) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&sm_node_conn_wid[nd]),
                  static_cast<unsigned long long>(-bw));
      }
    }
  }
}

__global__ void k_kway_eval_gains_small16(
    int n_v, const int* __restrict__ v_list, int v_lo, int n_loc_nets, int k, bool unit_net_w,
    bool strict_cap, double wave_cap, uint64_t wave_seed, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const int* __restrict__ vw, const int* __restrict__ part,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ pw, int* __restrict__ out_gains, int* __restrict__ out_targets,
    uint8_t* __restrict__ out_bnd, int topo_beta, int topo_node_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;

  int64_t conn[16];
  #pragma unroll
  for (int p = 0; p < 16; ++p) conn[p] = 0;
  int64_t node_conn[8];
  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  if (use_topo) {
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) node_conn[nd] = 0;
  }

  int v = v_lo + li;
  int from = part[li];
  if (from < 0 || from >= k) from = 0;
  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (1ULL << k) - 1ULL;
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];

  int64_t l_tot = 0, l_save = 0;
  uint64_t l_adj = 0ULL;
  for (int64_t j = nb; j < ne; ++j) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    dev_accum_net_conn_reg16(k, from_bit, full_mask, h, one, w, conn, &l_tot, &l_save, &l_adj,
                             use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                             node_conn);
  }

  if (l_adj == 0ULL) {
    out_gains[li] = clamp_gain_i32(-l_tot);
    out_targets[li] = from;
    out_bnd[li] = 0;
    return;
  }

  int64_t base_g = l_save - l_tot;
  int64_t wv = (int64_t)(vw[li] > 1 ? vw[li] : 1);
  int best_p = -1;
  int best_ok = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  uint32_t best_tie = UINT_MAX;
  uint64_t m = l_adj;
  while (m) {
    int p = __ffsll((long long)m) - 1;
    m &= (m - 1ULL);
    int64_t pwp = pw[p];
    int ok = ((double)(pwp + wv) <= wave_cap + 1e-6) ? 1 : 0;
    if (!strict_cap || ok) {
      int64_t g = base_g + conn[p] + (use_topo ? node_conn[p / topo_node_size] : 0LL);
      uint32_t tie =
          (uint32_t)(dev_mix64_u64((uint64_t)(uint32_t)v * 64ULL + (uint64_t)p, wave_seed) >> 32);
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

__global__ void k_kway_eval_gains_warp(
    int n_v, const int* __restrict__ v_list, int v_lo, int n_loc_nets, int k, bool unit_net_w,
    bool strict_cap, double wave_cap, uint64_t wave_seed, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const int* __restrict__ vw, const int* __restrict__ part,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ pw, int* __restrict__ out_gains, int* __restrict__ out_targets,
    uint8_t* __restrict__ out_bnd, int topo_beta, int topo_node_size) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  __shared__ int64_t sm_node_conn[kEvalWarpsPerBlock][32];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;

  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  sm_conn[wid][lane] = 0;
  if (k > 32) sm_conn[wid][lane + 32] = 0;
  if (use_topo) sm_node_conn[wid][lane] = 0;
  __syncwarp();

  int v = v_lo + li;
  int from = part[li];
  if (from < 0 || from >= k) from = 0;
  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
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
    dev_accum_net_conn(k, from_bit, full_mask, h, one, w, sm_conn[wid], &l_tot, &l_save, &l_adj,
                       use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                       sm_node_conn[wid]);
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
  int n_steps = (k <= 32) ? 1 : 2;

  for (int step = 0; step < n_steps; ++step) {
    int p = lane + step * 32;
    if (p < k && (l_adj & (1ULL << p))) {
      int64_t pwp = pw[p];
      int ok = ((double)(pwp + wv) <= wave_cap + 1e-6) ? 1 : 0;
      if (!strict_cap || ok) {
        int64_t g = base_g + sm_conn[wid][p] +
                    (use_topo ? sm_node_conn[wid][p / topo_node_size] : 0LL);
        uint32_t tie =
            (uint32_t)(dev_mix64_u64((uint64_t)(uint32_t)v * 64ULL + (uint64_t)p, wave_seed) >> 32);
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

__global__ void k_kway_eval_gains_block(
    int n_v, const int* __restrict__ v_list, int v_lo, int n_loc_nets, int k, bool unit_net_w,
    bool strict_cap, double wave_cap, uint64_t wave_seed, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const int* __restrict__ vw, const int* __restrict__ part,
    const int64_t* __restrict__ loc_net_has, const int64_t* __restrict__ loc_net_two,
    const int64_t* __restrict__ pw, int* __restrict__ out_gains, int* __restrict__ out_targets,
    uint8_t* __restrict__ out_bnd, int topo_beta, int topo_node_size) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  __shared__ int64_t sm_node_conn[kEvalWarpsPerBlock][32];
  __shared__ int64_t sm_tot[kEvalWarpsPerBlock];
  __shared__ int64_t sm_save[kEvalWarpsPerBlock];
  __shared__ uint64_t sm_adj[kEvalWarpsPerBlock];
  int idx = blockIdx.x;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;

  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  sm_conn[wid][lane] = 0;
  if (k > 32) sm_conn[wid][lane + 32] = 0;
  if (use_topo) sm_node_conn[wid][lane] = 0;
  __syncthreads();

  int v = v_lo + li;
  int from = part[li];
  if (from < 0 || from >= k) from = 0;
  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];

  int64_t l_tot = 0, l_save = 0;
  uint64_t l_adj = 0ULL;
  for (int64_t j = nb + tid; j < ne; j += kEvalWarpThreads) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    dev_accum_net_conn(k, from_bit, full_mask, h, one, w, sm_conn[wid], &l_tot, &l_save, &l_adj,
                       use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                       sm_node_conn[wid]);
  }
  for (int off = 16; off > 0; off >>= 1) {
    l_tot += __shfl_down_sync(0xffffffffu, l_tot, off);
    l_save += __shfl_down_sync(0xffffffffu, l_save, off);
    l_adj |= __shfl_down_sync(0xffffffffu, l_adj, off);
  }
  if (lane == 0) {
    sm_tot[wid] = l_tot;
    sm_save[wid] = l_save;
    sm_adj[wid] = l_adj;
  }
  __syncthreads();

  if (tid < k) {
    int64_t s = 0;
#pragma unroll
    for (int w = 0; w < kEvalWarpsPerBlock; ++w) s += sm_conn[w][tid];
    sm_conn[0][tid] = s;
  }
  if (use_topo && tid < n_nodes) {
    int64_t s = 0;
#pragma unroll
    for (int w = 0; w < kEvalWarpsPerBlock; ++w) s += sm_node_conn[w][tid];
    sm_node_conn[0][tid] = s;
  }
  __syncthreads();

  if (wid != 0) return;
  int64_t bt = (lane < kEvalWarpsPerBlock) ? sm_tot[lane] : 0;
  int64_t bs = (lane < kEvalWarpsPerBlock) ? sm_save[lane] : 0;
  uint64_t ba = (lane < kEvalWarpsPerBlock) ? sm_adj[lane] : 0ULL;
  for (int off = kEvalWarpsPerBlock >> 1; off > 0; off >>= 1) {
    bt += __shfl_xor_sync(0xffffffffu, bt, off);
    bs += __shfl_xor_sync(0xffffffffu, bs, off);
    ba |= __shfl_xor_sync(0xffffffffu, ba, off);
  }
  bt = __shfl_sync(0xffffffffu, bt, 0);
  bs = __shfl_sync(0xffffffffu, bs, 0);
  ba = __shfl_sync(0xffffffffu, ba, 0);

  if (ba == 0ULL) {
    if (lane == 0) {
      out_gains[li] = clamp_gain_i32(-bt);
      out_targets[li] = from;
      out_bnd[li] = 0;
    }
    return;
  }

  int64_t base_g = bs - bt;
  int64_t wv = (int64_t)(vw[li] > 1 ? vw[li] : 1);
  int best_p = -1;
  int best_ok = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  uint32_t best_tie = UINT_MAX;
  int n_steps = (k <= 32) ? 1 : 2;

  for (int step = 0; step < n_steps; ++step) {
    int p = lane + step * 32;
    if (p < k && (ba & (1ULL << p))) {
      int64_t pwp = pw[p];
      int ok = ((double)(pwp + wv) <= wave_cap + 1e-6) ? 1 : 0;
      if (!strict_cap || ok) {
        int64_t g = base_g + sm_conn[0][p] +
                    (use_topo ? sm_node_conn[0][p / topo_node_size] : 0LL);
        uint32_t tie =
            (uint32_t)(dev_mix64_u64((uint64_t)(uint32_t)v * 64ULL + (uint64_t)p, wave_seed) >> 32);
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
    if ((int)(uint32_t)((uint64_t)cand_gp_ext[ev] >> 32) != INT_MIN) {
      atomicExch(&suppressed_ext[ev], 1u);
    }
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

__global__ void k_kway_rebal_eval_small16(
    int n_v, const int* __restrict__ v_list, int n_loc_nets, int k, uint64_t eval_over_mask,
    bool batch_hist, int single_target, int min_p, uint64_t under_mask, double cap, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const int* __restrict__ vw_loc,
    const int* __restrict__ part_loc, const int64_t* __restrict__ loc_net_has,
    const int64_t* __restrict__ loc_net_two, const int64_t* __restrict__ pw,
    int* __restrict__ out_gains, int* __restrict__ out_targets, int* __restrict__ out_bucket,
    unsigned long long* __restrict__ loc_bw, int topo_beta, int topo_node_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;

  int from = part_loc[li];
  if (from < 0 || from >= k || !(eval_over_mask & (1ULL << from))) {
    out_bucket[li] = -1;
    out_gains[li] = 0;
    out_targets[li] = (from >= 0 && from < k) ? from : 0;
    return;
  }

  int64_t conn[16];
#pragma unroll
  for (int p = 0; p < 16; ++p) conn[p] = 0;
  int64_t node_conn[8];
  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  if (use_topo) {
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) node_conn[nd] = 0;
  }

  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (1ULL << k) - 1ULL;
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t l_tot = 0, l_save = 0;
  uint64_t l_adj = 0ULL;
  for (int64_t j = nb; j < ne; ++j) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    dev_accum_net_conn_reg16(k, from_bit, full_mask, h, one, w, conn, &l_tot, &l_save, &l_adj,
                             use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                             node_conn);
  }
  (void)l_adj;

  int64_t base_g = l_save - l_tot;
  int64_t wv = (int64_t)(vw_loc[li] > 1 ? vw_loc[li] : 1);

  if (single_target >= 0) {
    int gi = clamp_gain_i32(base_g + conn[single_target] +
                            (use_topo ? node_conn[single_target / topo_node_size] : 0LL));
    int b = dev_rebal_bucket(gi, (int)wv);
    out_gains[li] = gi;
    out_targets[li] = single_target;
    out_bucket[li] = b;
    int h_idx = batch_hist ? (from * 64 + b) : b;
    atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
    return;
  }

  int best_p = -1;
  int best_fit = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  uint64_t um = under_mask & ~from_bit;
  while (um) {
    int p = __ffsll((long long)um) - 1;
    um &= (um - 1ULL);
    if (p >= k) break;
    int64_t pwp = pw[p];
    int fit = ((double)(pwp + wv) <= cap + 1e-6) ? 1 : 0;
    int64_t g = base_g + conn[p] + (use_topo ? node_conn[p / topo_node_size] : 0LL);
    bool take = (best_p < 0) || (fit > best_fit) ||
                (fit == best_fit &&
                 (g > best_g || (g == best_g && (pwp < best_pw || (pwp == best_pw && p < best_p)))));
    if (take) {
      best_p = p;
      best_fit = fit;
      best_g = g;
      best_pw = pwp;
    }
  }
  if (best_p < 0) {
    best_p = min_p;
    best_g = base_g + conn[min_p] + (use_topo ? node_conn[min_p / topo_node_size] : 0LL);
  }
  int gi = clamp_gain_i32(best_g);
  int b = dev_rebal_bucket(gi, (int)wv);
  out_gains[li] = gi;
  out_targets[li] = best_p;
  out_bucket[li] = b;
  int h_idx = batch_hist ? (from * 64 + b) : b;
  atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
}

__global__ void k_kway_rebal_eval_warp(
    int n_v, const int* __restrict__ v_list, int n_loc_nets, int k, uint64_t eval_over_mask,
    bool batch_hist, int single_target, int min_p, uint64_t under_mask, double cap, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const int* __restrict__ vw_loc,
    const int* __restrict__ part_loc, const int64_t* __restrict__ loc_net_has,
    const int64_t* __restrict__ loc_net_two, const int64_t* __restrict__ pw,
    int* __restrict__ out_gains, int* __restrict__ out_targets, int* __restrict__ out_bucket,
    unsigned long long* __restrict__ loc_bw, int topo_beta, int topo_node_size) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  __shared__ int64_t sm_node_conn[kEvalWarpsPerBlock][32];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kEvalWarpsPerBlock + wid;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;

  int from = part_loc[li];
  if (from < 0 || from >= k || !(eval_over_mask & (1ULL << from))) {
    if (lane == 0) {
      out_bucket[li] = -1;
      out_gains[li] = 0;
      out_targets[li] = (from >= 0 && from < k) ? from : 0;
    }
    return;
  }

  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  sm_conn[wid][lane] = 0;
  if (k > 32) sm_conn[wid][lane + 32] = 0;
  if (use_topo) sm_node_conn[wid][lane] = 0;
  __syncwarp();

  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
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
    dev_accum_net_conn(k, from_bit, full_mask, h, one, w, sm_conn[wid], &l_tot, &l_save, &l_adj,
                       use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                       sm_node_conn[wid]);
  }
  (void)l_adj;
  __syncwarp();

  for (int off = 16; off > 0; off >>= 1) {
    l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    l_save += __shfl_xor_sync(0xffffffffu, l_save, off);
  }
  int64_t base_g = l_save - l_tot;
  int64_t wv = (int64_t)(vw_loc[li] > 1 ? vw_loc[li] : 1);

  if (single_target >= 0) {
    if (lane == 0) {
      int gi = clamp_gain_i32(base_g + sm_conn[wid][single_target] +
                              (use_topo ? sm_node_conn[wid][single_target / topo_node_size] : 0LL));
      int b = dev_rebal_bucket(gi, (int)wv);
      out_gains[li] = gi;
      out_targets[li] = single_target;
      out_bucket[li] = b;
      int h_idx = batch_hist ? (from * 64 + b) : b;
      atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
    }
    return;
  }

  int best_p = -1;
  int best_fit = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  int n_steps = (k <= 32) ? 1 : 2;
  for (int step = 0; step < n_steps; ++step) {
    int p = lane + step * 32;
    if (p < k && p != from && (under_mask & (1ULL << p))) {
      int64_t pwp = pw[p];
      int fit = ((double)(pwp + wv) <= cap + 1e-6) ? 1 : 0;
      int64_t g = base_g + sm_conn[wid][p] +
                  (use_topo ? sm_node_conn[wid][p / topo_node_size] : 0LL);
      bool take = (best_p < 0) || (fit > best_fit) ||
                  (fit == best_fit &&
                   (g > best_g || (g == best_g && (pwp < best_pw || (pwp == best_pw && p < best_p)))));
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
                  (ofit == best_fit &&
                   (og > best_g ||
                    (og == best_g && (opw < best_pw || (opw == best_pw && op < best_p)))));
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
      best_g = base_g + sm_conn[wid][min_p] +
               (use_topo ? sm_node_conn[wid][min_p / topo_node_size] : 0LL);
    }
    int gi = clamp_gain_i32(best_g);
    int b = dev_rebal_bucket(gi, (int)wv);
    out_gains[li] = gi;
    out_targets[li] = best_p;
    out_bucket[li] = b;
    int h_idx = batch_hist ? (from * 64 + b) : b;
    atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
  }
}

__global__ void k_kway_rebal_eval_block(
    int n_v, const int* __restrict__ v_list, int n_loc_nets, int k, uint64_t eval_over_mask,
    bool batch_hist, int single_target, int min_p, uint64_t under_mask, double cap, bool unit_net_w,
    const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
    const int* __restrict__ loc_net_w, const int* __restrict__ vw_loc,
    const int* __restrict__ part_loc, const int64_t* __restrict__ loc_net_has,
    const int64_t* __restrict__ loc_net_two, const int64_t* __restrict__ pw,
    int* __restrict__ out_gains, int* __restrict__ out_targets, int* __restrict__ out_bucket,
    unsigned long long* __restrict__ loc_bw, int topo_beta, int topo_node_size) {
  __shared__ int64_t sm_conn[kEvalWarpsPerBlock][64];
  __shared__ int64_t sm_node_conn[kEvalWarpsPerBlock][32];
  __shared__ int64_t sm_tot[kEvalWarpsPerBlock];
  __shared__ int64_t sm_save[kEvalWarpsPerBlock];
  int idx = blockIdx.x;
  if (idx >= n_v) return;
  int li = v_list ? v_list[idx] : idx;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;

  int from = part_loc[li];
  if (from < 0 || from >= k || !(eval_over_mask & (1ULL << from))) {
    if (tid == 0) {
      out_bucket[li] = -1;
      out_gains[li] = 0;
      out_targets[li] = (from >= 0 && from < k) ? from : 0;
    }
    return;
  }

  const bool use_topo = (topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k);
  sm_conn[wid][lane] = 0;
  if (k > 32) sm_conn[wid][lane + 32] = 0;
  if (use_topo) sm_node_conn[wid][lane] = 0;
  __syncthreads();

  uint64_t from_bit = 1ULL << from;
  uint64_t full_mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int from_node = use_topo ? (from / topo_node_size) : 0;
  uint64_t sn_mask = use_topo ? dev_node_mask(topo_node_size, from_node, full_mask) : 0ULL;
  int n_nodes = use_topo ? ((k + topo_node_size - 1) / topo_node_size) : 0;
  int64_t nb = inc_ptr[li], ne = inc_ptr[li + 1];
  int64_t l_tot = 0, l_save = 0;
  uint64_t l_adj = 0ULL;
  for (int64_t j = nb + tid; j < ne; j += kEvalWarpThreads) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    uint64_t h = (uint64_t)loc_net_has[le];
    uint64_t one = h & ~(uint64_t)loc_net_two[le];
    dev_accum_net_conn(k, from_bit, full_mask, h, one, w, sm_conn[wid], &l_tot, &l_save, &l_adj,
                       use_topo, topo_beta, topo_node_size, from_node, sn_mask, n_nodes,
                       sm_node_conn[wid]);
  }
  (void)l_adj;
  for (int off = 16; off > 0; off >>= 1) {
    l_tot += __shfl_down_sync(0xffffffffu, l_tot, off);
    l_save += __shfl_down_sync(0xffffffffu, l_save, off);
  }
  if (lane == 0) {
    sm_tot[wid] = l_tot;
    sm_save[wid] = l_save;
  }
  __syncthreads();

  if (tid < k) {
    int64_t s = 0;
#pragma unroll
    for (int w = 0; w < kEvalWarpsPerBlock; ++w) s += sm_conn[w][tid];
    sm_conn[0][tid] = s;
  }
  if (use_topo && tid < n_nodes) {
    int64_t s = 0;
#pragma unroll
    for (int w = 0; w < kEvalWarpsPerBlock; ++w) s += sm_node_conn[w][tid];
    sm_node_conn[0][tid] = s;
  }
  __syncthreads();

  if (wid != 0) return;
  int64_t bt = (lane < kEvalWarpsPerBlock) ? sm_tot[lane] : 0;
  int64_t bs = (lane < kEvalWarpsPerBlock) ? sm_save[lane] : 0;
  for (int off = kEvalWarpsPerBlock >> 1; off > 0; off >>= 1) {
    bt += __shfl_xor_sync(0xffffffffu, bt, off);
    bs += __shfl_xor_sync(0xffffffffu, bs, off);
  }
  bt = __shfl_sync(0xffffffffu, bt, 0);
  bs = __shfl_sync(0xffffffffu, bs, 0);

  int64_t base_g = bs - bt;
  int64_t wv = (int64_t)(vw_loc[li] > 1 ? vw_loc[li] : 1);

  if (single_target >= 0) {
    if (lane == 0) {
      int gi = clamp_gain_i32(base_g + sm_conn[0][single_target] +
                              (use_topo ? sm_node_conn[0][single_target / topo_node_size] : 0LL));
      int b = dev_rebal_bucket(gi, (int)wv);
      out_gains[li] = gi;
      out_targets[li] = single_target;
      out_bucket[li] = b;
      int h_idx = batch_hist ? (from * 64 + b) : b;
      atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
    }
    return;
  }

  int best_p = -1;
  int best_fit = 0;
  int64_t best_g = INT64_MIN;
  int64_t best_pw = INT64_MAX;
  int n_steps = (k <= 32) ? 1 : 2;
  for (int step = 0; step < n_steps; ++step) {
    int p = lane + step * 32;
    if (p < k && p != from && (under_mask & (1ULL << p))) {
      int64_t pwp = pw[p];
      int fit = ((double)(pwp + wv) <= cap + 1e-6) ? 1 : 0;
      int64_t g = base_g + sm_conn[0][p] +
                  (use_topo ? sm_node_conn[0][p / topo_node_size] : 0LL);
      bool take = (best_p < 0) || (fit > best_fit) ||
                  (fit == best_fit &&
                   (g > best_g || (g == best_g && (pwp < best_pw || (pwp == best_pw && p < best_p)))));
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
                  (ofit == best_fit &&
                   (og > best_g ||
                    (og == best_g && (opw < best_pw || (opw == best_pw && op < best_p)))));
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
      best_g = base_g + sm_conn[0][min_p] +
               (use_topo ? sm_node_conn[0][min_p / topo_node_size] : 0LL);
    }
    int gi = clamp_gain_i32(best_g);
    int b = dev_rebal_bucket(gi, (int)wv);
    out_gains[li] = gi;
    out_targets[li] = best_p;
    out_bucket[li] = b;
    int h_idx = batch_hist ? (from * 64 + b) : b;
    atomicAdd(&loc_bw[h_idx], (unsigned long long)(uint32_t)wv);
  }
}

__global__ void k_rebal_mark_strict_and_crit(
    int loc, int k, const int* __restrict__ part_loc, const int* __restrict__ bucket,
    const int* __restrict__ cutoff_b, const int64_t* __restrict__ crit_budget,
    uint8_t* __restrict__ cand_chosen, uint8_t* __restrict__ crit_mask, int* __restrict__ crit_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int b = bucket[li];
  if (b < 0) {
    cand_chosen[li] = 0;
    crit_mask[li] = 0;
    return;
  }
  int from = part_loc[li];
  int cb = (from >= 0 && from < k) ? cutoff_b[from] : -1;
  if (cb >= 0 && b < cb) {
    cand_chosen[li] = 1;
    crit_mask[li] = 0;
  } else if (cb >= 0 && b == cb && crit_budget[from] > 0) {
    cand_chosen[li] = 0;
    crit_mask[li] = 1;
    atomicAdd(crit_cnt, 1);
  } else {
    cand_chosen[li] = 0;
    crit_mask[li] = 0;
  }
}

__global__ void k_rebal_accum_target_bw(int loc, int k, const uint8_t* __restrict__ cand_chosen,
                                        const int* __restrict__ targets,
                                        const int* __restrict__ bucket,
                                        const int* __restrict__ vw_loc,
                                        unsigned long long* __restrict__ loc_tbw) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || !cand_chosen[li]) return;
  int t = targets[li];
  int b = bucket[li];
  if (t < 0 || t >= k || b < 0 || b >= 64) return;
  int w = vw_loc[li];
  atomicAdd(&loc_tbw[t * 64 + b], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
}

__global__ void k_rebal_split_tcap_buckets(
    int loc, int k, const uint8_t* __restrict__ cand_chosen, const int* __restrict__ targets,
    const int* __restrict__ bucket, const int* __restrict__ t_cutoff_b,
    const int64_t* __restrict__ t_crit_budget, uint8_t* __restrict__ tcrit_mask,
    int* __restrict__ n_tcrit, int* __restrict__ loc_part, int* __restrict__ moved_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (!cand_chosen[li]) {
    tcrit_mask[li] = 0;
    return;
  }
  int t = targets[li];
  int b = bucket[li];
  if (t < 0 || t >= k || b < 0) {
    tcrit_mask[li] = 0;
    return;
  }
  int tcb = t_cutoff_b[t];
  if (b < tcb) {
    tcrit_mask[li] = 0;
    loc_part[li] = t;
    atomicAdd(moved_cnt, 1);
  } else if (b == tcb && t_crit_budget[t] > 0) {
    tcrit_mask[li] = 1;
    atomicAdd(n_tcrit, 1);
  } else {
    tcrit_mask[li] = 0;
  }
}

__global__ void k_rebal_pack_masked_gains(int loc, int v_lo, const uint8_t* __restrict__ mask,
                                          const int* __restrict__ gains,
                                          const int* __restrict__ vw_loc, int* __restrict__ cur,
                                          uint64_t* __restrict__ keys, int* __restrict__ vals) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || !mask[li]) return;
  int pos = atomicAdd(cur, 1);
  uint32_t lkey = dev_rebal_sort_key(gains[li], vw_loc[li]);
  keys[pos] = ((uint64_t)lkey << 32) | (uint32_t)(v_lo + li);
  vals[pos] = li;
}

__global__ void k_rebal_pack_group_keys(int n_sel, int k, const int* __restrict__ sv1,
                                        const int* __restrict__ group_of_li,
                                        uint64_t* __restrict__ keys2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_sel) return;
  int grp = group_of_li[sv1[i]];
  if (grp < 0 || grp >= k) grp = 0;
  keys2[i] = ((uint64_t)(uint32_t)grp << 32) | (uint32_t)i;
}

__global__ void k_rebal_seg_starts_and_w(int n_sel, int k, const uint64_t* __restrict__ sk2,
                                         const int* __restrict__ sv2,
                                         const int* __restrict__ vw_loc,
                                         int* __restrict__ seg_start, int* __restrict__ w_arr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_sel) return;
  int grp = (int)(uint32_t)(sk2[i] >> 32);
  if (i == 0 || (int)(uint32_t)(sk2[i - 1] >> 32) != grp) {
    if (grp >= 0 && grp < k) seg_start[grp] = i;
  }
  int w = vw_loc[sv2[i]];
  w_arr[i] = (w > 1) ? w : 1;
}

__global__ void k_rebal_accept_segmented(int n_sel, int k, bool inclusive_le,
                                         const uint64_t* __restrict__ sk2,
                                         const int* __restrict__ sv2,
                                         const int* __restrict__ w_arr,
                                         const int64_t* __restrict__ w_pref,
                                         const int* __restrict__ seg_start,
                                         const int64_t* __restrict__ group_budget,
                                         uint8_t* __restrict__ out_accept) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_sel) return;
  int grp = (int)(uint32_t)(sk2[i] >> 32);
  if (grp < 0 || grp >= k) return;
  int64_t base = w_pref[seg_start[grp]];
  int64_t w_in_grp = w_pref[i] - base;
  int64_t budget = group_budget[grp];
  bool ok = inclusive_le ? (w_in_grp + (int64_t)w_arr[i] <= budget) : (w_in_grp < budget);
  if (ok) out_accept[sv2[i]] = 1;
}

__global__ void k_rebal_apply_mask_moves(int loc, const uint8_t* __restrict__ mask,
                                         const int* __restrict__ targets, int* __restrict__ loc_part,
                                         int* __restrict__ moved_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || !mask[li]) return;
  loc_part[li] = targets[li];
  atomicAdd(moved_cnt, 1);
}

bool select_segmented_prefix_by_group(cudaStream_t st, int loc, int v_lo, int k, int n_sel,
                                      const uint8_t* d_sel_mask, const int* d_group_of_li,
                                      const int* d_gains, const int* d_vw,
                                      const int64_t* d_group_budget, bool inclusive_le,
                                      uint8_t* d_out_accept) {
  if (n_sel <= 0 || loc <= 0) return true;
  ScratchBuf<int> d_cur, d_v1, d_sv1, d_sv2, d_seg_start, d_w_arr;
  ScratchBuf<uint64_t> d_k1, d_sk1, d_k2, d_sk2;
  ScratchBuf<int64_t> d_w_pref;
  if (!d_cur.ensure(1, st) || cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
      !d_k1.ensure((size_t)n_sel, st) || !d_v1.ensure((size_t)n_sel, st) ||
      !d_k2.ensure((size_t)n_sel, st) || !d_seg_start.ensure((size_t)k, st) ||
      cudaMemsetAsync(d_seg_start.ptr, 0, (size_t)k * sizeof(int), st) != cudaSuccess ||
      !d_w_arr.ensure((size_t)n_sel, st)) {
    return false;
  }
  k_rebal_pack_masked_gains<<<grid_for(loc), kBlockSize, 0, st>>>(
      loc, v_lo, d_sel_mask, d_gains, d_vw, d_cur.ptr, d_k1.ptr, d_v1.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_pairs_u64_i32(st, n_sel, d_k1.ptr, &d_sk1, d_v1.ptr, &d_sv1)) {
    return false;
  }
  k_rebal_pack_group_keys<<<grid_for(n_sel), kBlockSize, 0, st>>>(n_sel, k, d_sv1.ptr,
                                                                  d_group_of_li, d_k2.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_pairs_u64_i32(st, n_sel, d_k2.ptr, &d_sk2, d_sv1.ptr, &d_sv2)) {
    return false;
  }
  k_rebal_seg_starts_and_w<<<grid_for(n_sel), kBlockSize, 0, st>>>(
      n_sel, k, d_sk2.ptr, d_sv2.ptr, d_vw, d_seg_start.ptr, d_w_arr.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_w_arr.ptr, n_sel, &d_w_pref, nullptr)) {
    return false;
  }
  k_rebal_accept_segmented<<<grid_for(n_sel), kBlockSize, 0, st>>>(
      n_sel, k, inclusive_le, d_sk2.ptr, d_sv2.ptr, d_w_arr.ptr, d_w_pref.ptr, d_seg_start.ptr,
      d_group_budget, d_out_accept);
  return cudaGetLastError() == cudaSuccess;
}

struct KWayWork {
  ScratchBuf<int> d_gains, d_targets, d_bucket, d_loc_active, d_act_cnt, d_moved_cnt;
  ScratchBuf<int> d_cutoff_b, d_n_sel;
  ScratchBuf<uint8_t> d_bnd, d_cand_chosen, d_sel_mask;
  ScratchBuf<unsigned long long> d_loc_bw;
  ScratchBuf<int64_t> d_crit_budget;
  detail::KWayMaskCache mask_cache;
  detail::KWayMaskCache* ext_mask_cache = nullptr;
  detail::KWayMaskCache* active_cache() {
    return ext_mask_cache ? ext_mask_cache : &mask_cache;
  }
};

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
                            int64_t* opt_km1_out, const int* owned_ext = nullptr,
                            KWayWork* work = nullptr, int topo_beta = 0, int topo_node_size = 0) {
  cudaStream_t st = dc.stream;
  int n_loc_nets = g.n_loc_nets;
  if (g.nnets <= 0) {
    if (opt_km1_out) *opt_km1_out = 0;
    return true;
  }
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  // Dual-stream overlap: sharded-hub local (has, two) accumulation + send packing depend ONLY
  // on g.hub_* and g.part, so launch them on dc.aux_stream concurrently with pull_part_ext,
  // k_kway_owned_has_two, and boundary owned-net mask pushes on dc.stream.
  static const bool no_dual_stream = []() {
    const char* s = std::getenv("GLADIUS_NO_DUAL_STREAM");
    return s && s[0] != '\0' && s[0] != '0';
  }();
  int pre_n_hubs = (int)g.hub_ids.len;
  int64_t pre_tot_hp = (int64_t)g.hub_data.len;
  int64_t pre_tot_send = 0;
  if (g.any_sharded_hubs && g.has_hub_plan && dc.nranks > 1 &&
      (int)g.hub_send_cnt.size() == dc.nranks) {
    for (int r = 0; r < dc.nranks; ++r) pre_tot_send += g.hub_send_cnt[(size_t)r];
  }
  // Width-specialized wire packing for (has, two) masks:
  // k<=4 -> 1B (u8), k<=16 -> 4B (u32), k<=32 -> 8B (u64), k<=64 -> 16B (2x i64).
  const int ht_bytes = (k <= 4) ? 1 : ((k <= 16) ? 4 : ((k <= 32) ? 8 : 16));
  const int dirty_dwords = (k <= 16) ? 2 : ((k <= 32) ? 3 : 5);
  ScratchBuf<unsigned long long> pre_loc_h, pre_loc_t;
  DevBuf<uint8_t> pre_send_ht(dc);
  bool hub_prelaunched = false;
  struct AuxGuard {
    cudaStream_t aux = nullptr;
    bool active = false;
    ~AuxGuard() {
      if (active && aux) cudaStreamSynchronize(aux);
    }
  } aux_guard;
  if (!no_dual_stream && !dc.host_comm && g.any_sharded_hubs && g.has_hub_plan && dc.nranks > 1 &&
      (int)g.hub_send_cnt.size() == dc.nranks && pre_n_hubs > 0 && pre_tot_hp > 0 && g.n > 0 &&
      ensure_aux_stream(dc)) {
    cudaStream_t ast = dc.aux_stream;
    if (cudaEventRecord(dc.aux_ev_start, st) == cudaSuccess &&
        cudaStreamWaitEvent(ast, dc.aux_ev_start, 0) == cudaSuccess &&
        pre_loc_h.ensure((size_t)pre_n_hubs, ast) && pre_loc_t.ensure((size_t)pre_n_hubs, ast) &&
        cudaMemsetAsync(pre_loc_h.ptr, 0, (size_t)pre_n_hubs * sizeof(unsigned long long), ast) ==
            cudaSuccess &&
        cudaMemsetAsync(pre_loc_t.ptr, 0, (size_t)pre_n_hubs * sizeof(unsigned long long), ast) ==
            cudaSuccess &&
        (pre_tot_send == 0 || pre_send_ht.ensure((size_t)pre_tot_send * (size_t)ht_bytes))) {
      k_kway_hub_local_has_two<<<grid_for(pre_tot_hp), kBlockSize, 0, ast>>>(
          pre_tot_hp, pre_n_hubs, v_lo, v_hi, k, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr,
          pre_loc_h.ptr, pre_loc_t.ptr);
      if (pre_tot_send > 0) {
        k_pack_hub_ht_send<<<grid_for(pre_tot_send), kBlockSize, 0, ast>>>(
            (int)pre_tot_send, ht_bytes, g.hub_send_idx.ptr, pre_loc_h.ptr, pre_loc_t.ptr,
            pre_send_ht.ptr);
      }
      if (cudaGetLastError() == cudaSuccess &&
          cudaEventRecord(dc.aux_ev_done, ast) == cudaSuccess) {
        hub_prelaunched = true;
        aux_guard.aux = ast;
        aux_guard.active = true;
      } else {
        cudaStreamSynchronize(ast);
      }
    }
  }

  DevBuf<int> d_part_ext(dc);
  DeviceVertexHalo tmp_halo;
  const int* part_ext_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  {
    ScopedCommTag _ct("kway_part_pull");
    if (!pull_part_ext(dc, g, v_lo, v_hi, loc, &d_part_ext, &tmp_halo, &part_ext_ptr,
                       &ghost_gid_ptr, &n_ghost)) {
      return false;
    }
  }

  int n_owned = (int)g.owned_ids.len;
  int n_send = (int)g.net_send_owned_idx.len;
  detail::KWayMaskCache* mc = work ? work->active_cache() : nullptr;
  const bool use_dirty =
      (dc.nranks > 1 && mc && mc->valid && mc->n_send == n_send && mc->n_loc == n_loc_nets &&
       mc->n_owned == n_owned && n_loc_nets > 0 && d_net_has->len == (size_t)n_loc_nets &&
       d_net_two->len == (size_t)n_loc_nets && mc->has_ptr == d_net_has->ptr &&
       mc->two_ptr == d_net_two->ptr && mc->d_prev_send_ht.len == (size_t)n_send * 2);

  if (n_loc_nets > 0) {
    if (!d_net_has->ensure((size_t)n_loc_nets) || !d_net_two->ensure((size_t)n_loc_nets)) {
      return false;
    }
    if (!use_dirty) {
      if (cudaMemsetAsync(d_net_has->ptr, 0, (size_t)n_loc_nets * sizeof(int64_t), st) !=
              cudaSuccess ||
          cudaMemsetAsync(d_net_two->ptr, 0, (size_t)n_loc_nets * sizeof(int64_t), st) !=
              cudaSuccess) {
        return false;
      }
    }
  } else {
    d_net_has->reset();
    d_net_two->reset();
  }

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

  // Push boundary owned-net (has, two) masks (dirty-only delta after first dense push).
  if (dc.nranks > 1) {
    if (use_dirty) {
      std::vector<int64_t> dirty_sc((size_t)dc.nranks, 0), dirty_rc;
      DevBuf<int> d_dirty_pk(dc), d_recv_pk(dc);
      if (n_send > 0) {
        ScratchBuf<int> d_dcnt, d_dcur;
        if (!d_dcnt.ensure((size_t)dc.nranks, st) ||
            cudaMemsetAsync(d_dcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
            !mc->d_dirty_flag.ensure((size_t)n_send, st)) {
          return false;
        }
        k_kway_dirty_count<<<grid_for(n_send), kBlockSize, 0, st>>>(
            n_send, dc.nranks, mc->d_orig_sdisp.ptr, g.net_send_owned_idx.ptr, d_owned_has.ptr,
            d_owned_two.ptr, mc->d_prev_send_ht.ptr, mc->d_dirty_flag.ptr, d_dcnt.ptr);
        std::vector<int> h_dcnt;
        if (cudaGetLastError() != cudaSuccess || !d_dcnt.download(h_dcnt)) return false;
        std::vector<int> h_ddisp((size_t)dc.nranks, 0);
        int tot_dirty = 0;
        for (int r = 0; r < dc.nranks; ++r) {
          h_ddisp[(size_t)r] = tot_dirty;
          dirty_sc[(size_t)r] = (int64_t)h_dcnt[(size_t)r] * dirty_dwords;
          tot_dirty += h_dcnt[(size_t)r];
        }
        if (tot_dirty > 0) {
          if (!d_dcur.upload(h_ddisp, st) ||
              !d_dirty_pk.ensure((size_t)tot_dirty * (size_t)dirty_dwords)) {
            return false;
          }
          k_kway_dirty_pack<<<grid_for(n_send), kBlockSize, 0, st>>>(
              n_send, dc.nranks, dirty_dwords, mc->d_orig_sdisp.ptr, g.net_send_owned_idx.ptr,
              d_owned_has.ptr, d_owned_two.ptr, mc->d_dirty_flag.ptr, d_dcur.ptr,
              mc->d_prev_send_ht.ptr, d_dirty_pk.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
      // Single packed dirty delta exchange (8B for k<=16, 12B for k<=32, 20B for k<=64).
      {
        ScopedCommTag _ct("kway_net_masks_delta");
        if (!device_alltoallv(dc, d_dirty_pk, dirty_sc, d_recv_pk, dirty_rc)) return false;
      }
      std::vector<int64_t> h_drdisp((size_t)dc.nranks + 1, 0);
      int64_t tot_rdirty = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        h_drdisp[(size_t)r] = tot_rdirty;
        tot_rdirty += dirty_rc[(size_t)r] / dirty_dwords;
      }
      h_drdisp[(size_t)dc.nranks] = tot_rdirty;
      if (tot_rdirty > 0) {
        ScratchBuf<int64_t> d_drdisp;
        if (!d_drdisp.upload(h_drdisp, st)) return false;
        k_scatter_dirty_kway_masks<<<grid_for(tot_rdirty), kBlockSize, 0, st>>>(
            (int)tot_rdirty, dc.nranks, dirty_dwords, d_drdisp.ptr, mc->d_orig_rdisp.ptr,
            d_recv_pk.ptr, g.net_recv_loc_idx.ptr, d_net_has->ptr, d_net_two->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    } else {
      std::vector<int64_t> scb((size_t)dc.nranks, 0), rcb((size_t)dc.nranks, 0);
      for (int r = 0; r < dc.nranks; ++r) {
        scb[(size_t)r] = g.net_send_cnt[(size_t)r] * (int64_t)ht_bytes;
        rcb[(size_t)r] = g.net_recv_cnt[(size_t)r] * (int64_t)ht_bytes;
      }
      DevBuf<uint8_t> d_send_ht(dc), d_recv_ht(dc);
      if (n_send > 0) {
        if (!d_send_ht.ensure((size_t)n_send * (size_t)ht_bytes)) return false;
        k_pack_boundary_kway_masks<<<grid_for(n_send), kBlockSize, 0, st>>>(
            n_send, ht_bytes, g.net_send_owned_idx.ptr, d_owned_has.ptr, d_owned_two.ptr,
            d_send_ht.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (n_send > 0 && comm_trace_enabled()) {
        ScratchBuf<unsigned long long> d_ms;
        if (d_ms.ensure(5, st) &&
            cudaMemsetAsync(d_ms.ptr, 0, 5 * sizeof(unsigned long long), st) == cudaSuccess) {
          k_trace_mask_ht_stats<<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, ht_bytes,
                                                                         d_send_ht.ptr, d_ms.ptr);
          unsigned long long h_ms[5] = {0, 0, 0, 0, 0};
          if (cudaMemcpyAsync(h_ms, d_ms.ptr, sizeof(h_ms), cudaMemcpyDeviceToHost, st) ==
                  cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess) {
            comm_trace_record_mask_stats((int64_t)n_send, (int64_t)h_ms[0], (int64_t)h_ms[1],
                                         (int64_t)h_ms[2], (int64_t)h_ms[3], (int64_t)h_ms[4]);
          }
        }
      }
      {
        ScopedCommTag _ct("kway_net_masks_push");
        if (!device_alltoallv_known(dc, d_send_ht, scb, rcb, d_recv_ht, &g.net_fwd_2t_plan,
                                    ht_bytes)) {
          return false;
        }
      }
      int n_recv = (int)(d_recv_ht.len / (size_t)ht_bytes);
      if (n_recv > 0 && n_loc_nets > 0 && g.net_recv_loc_idx.len == (size_t)n_recv) {
        k_scatter_boundary_kway_masks<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, ht_bytes, g.net_recv_loc_idx.ptr, d_recv_ht.ptr, d_net_has->ptr,
            d_net_two->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (mc && n_loc_nets > 0) {
        std::vector<int64_t> hs((size_t)dc.nranks + 1, 0), hr((size_t)dc.nranks + 1, 0);
        for (int r = 0; r < dc.nranks; ++r) {
          hs[(size_t)r + 1] = hs[(size_t)r] + g.net_send_cnt[(size_t)r];
          hr[(size_t)r + 1] = hr[(size_t)r] + g.net_recv_cnt[(size_t)r];
        }
        if (mc->d_orig_sdisp.upload(hs, st) && mc->d_orig_rdisp.upload(hr, st) &&
            mc->d_prev_send_ht.ensure((size_t)n_send * 2, st) &&
            (n_send == 0 ||
             (k_pack_boundary_kway_masks<<<grid_for(n_send), kBlockSize, 0, st>>>(
                  n_send, 16, g.net_send_owned_idx.ptr, d_owned_has.ptr, d_owned_two.ptr,
                  reinterpret_cast<uint8_t*>(mc->d_prev_send_ht.ptr)),
              cudaGetLastError() == cudaSuccess))) {
          mc->valid = true;
          mc->n_send = n_send;
          mc->n_loc = n_loc_nets;
          mc->n_owned = n_owned;
          mc->has_ptr = d_net_has->ptr;
          mc->two_ptr = d_net_two->ptr;
        }
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  }

  // Sparse owner-routed sharded hub (has, two) bitmask reduction
  ScratchBuf<unsigned long long> d_own_hub_has, d_own_hub_two;
  if (g.any_sharded_hubs) {
    int n_hubs = (int)g.hub_ids.len;
    int64_t tot_hp = (int64_t)g.hub_data.len;
    ScratchBuf<unsigned long long> d_loc_h, d_loc_t;
    if (!hub_prelaunched && n_hubs > 0) {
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
        ScratchBuf<uint8_t> d_ht;
        if (!d_ht.ensure((size_t)n_hubs * (size_t)ht_bytes, st)) return false;
        k_pack_hub_ht_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, ht_bytes, g.hub_send_idx.ptr, d_loc_h.ptr, d_loc_t.ptr, d_ht.ptr);
        k_unpack_hub_ht_to_loc<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, ht_bytes, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_ht.ptr, d_net_has->ptr,
            d_net_two->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      std::vector<int64_t> scb((size_t)dc.nranks, 0), rcb((size_t)dc.nranks, 0);
      int64_t tot_send = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        scb[(size_t)r] = g.hub_send_cnt[(size_t)r] * (int64_t)ht_bytes;
        rcb[(size_t)r] = g.hub_recv_cnt[(size_t)r] * (int64_t)ht_bytes;
        tot_send += g.hub_send_cnt[(size_t)r];
      }
      DevBuf<uint8_t> d_send_ht(dc), d_recv_ht(dc), d_reply_ht(dc), d_back_ht(dc);
      if (hub_prelaunched) {
        if (cudaStreamWaitEvent(st, dc.aux_ev_done, 0) != cudaSuccess) return false;
        aux_guard.active = false;
        d_send_ht = std::move(pre_send_ht);
      } else if (tot_send > 0) {
        if (!d_send_ht.ensure((size_t)tot_send * (size_t)ht_bytes)) return false;
        k_pack_hub_ht_send<<<grid_for(tot_send), kBlockSize, 0, st>>>(
            (int)tot_send, ht_bytes, g.hub_send_idx.ptr, d_loc_h.ptr, d_loc_t.ptr, d_send_ht.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      {
        ScopedCommTag _ct("kway_hub_masks_fwd");
        if (!device_alltoallv_known(dc, d_send_ht, scb, rcb, d_recv_ht, &g.hub_fwd_2t_plan,
                                    ht_bytes)) {
          return false;
        }
      }

      int n_own_h = g.n_owned_hubs;
      int n_recv = (int)(d_recv_ht.len / (size_t)ht_bytes);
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
              n_recv, ht_bytes, g.hub_recv_slot.ptr, d_recv_ht.ptr, d_own_hub_has.ptr,
              d_own_hub_two.ptr);
        }
      }
      if (n_recv > 0) {
        if (!d_reply_ht.ensure((size_t)n_recv * (size_t)ht_bytes)) return false;
        k_gather_own_hub_ht<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, ht_bytes, g.hub_recv_slot.ptr, d_own_hub_has.ptr, d_own_hub_two.ptr,
            d_reply_ht.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
      {
        ScopedCommTag _ct("kway_hub_masks_rev");
        if (!device_alltoallv_known(dc, d_reply_ht, rcb, scb, d_back_ht, &g.hub_rev_2t_plan,
                                    ht_bytes)) {
          return false;
        }
      }
      if (n_hubs > 0 && n_loc_nets > 0 && d_back_ht.len == (size_t)n_hubs * (size_t)ht_bytes) {
        k_unpack_hub_ht_to_loc<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, ht_bytes, g.hub_send_idx.ptr, g.hub_loc_net.ptr, d_back_ht.ptr, d_net_has->ptr,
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
          reinterpret_cast<unsigned long long*>(d_km1.ptr), k, topo_beta, topo_node_size);
    }
    if (g.n_owned_hubs > 0 && d_own_hub_has.len == (size_t)g.n_owned_hubs) {
      k_kway_sum_km1_arr<<<grid_for(g.n_owned_hubs), kBlockSize, 0, st>>>(
          g.n_owned_hubs, g.unit_net_w, g.owned_hub_w.ptr,
          reinterpret_cast<const int64_t*>(d_own_hub_has.ptr),
          reinterpret_cast<unsigned long long*>(d_km1.ptr), k, topo_beta, topo_node_size);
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

bool launch_kway_eval_gains(const DeviceDistGraph& g, cudaStream_t st, int loc, int v_lo, int k,
                            bool strict_cap, double wave_cap, uint64_t round_seed,
                            const JetDegBuckets* buckets, const int64_t* d_net_has,
                            const int64_t* d_net_two, const int64_t* d_pw, int* d_gains,
                            int* d_targets, uint8_t* d_bnd, int topo_beta = 0,
                            int topo_node_size = 0) {
  if (loc <= 0) return true;
  if (!buckets || !buckets->ready) {
    if (k <= 16) {
      k_kway_eval_gains_small16<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, nullptr, v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap, wave_cap, round_seed,
          g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has,
          d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta, topo_node_size);
    } else {
      int wblocks = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
      k_kway_eval_gains_warp<<<wblocks, kEvalWarpThreads, 0, st>>>(
          loc, nullptr, v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap, wave_cap, round_seed,
          g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has,
          d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta, topo_node_size);
    }
    return cudaGetLastError() == cudaSuccess;
  }
  if (buckets->n_small > 0) {
    if (k <= 16) {
      k_kway_eval_gains_small16<<<grid_for(buckets->n_small), kBlockSize, 0, st>>>(
          buckets->n_small, buckets->small_ptr(), v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap,
          wave_cap, round_seed, g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr,
          g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta,
          topo_node_size);
    } else {
      int wb = (buckets->n_small + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
      k_kway_eval_gains_warp<<<wb, kEvalWarpThreads, 0, st>>>(
          buckets->n_small, buckets->small_ptr(), v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap,
          wave_cap, round_seed, g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr,
          g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta,
          topo_node_size);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (buckets->n_med > 0) {
    int wb = (buckets->n_med + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_kway_eval_gains_warp<<<wb, kEvalWarpThreads, 0, st>>>(
        buckets->n_med, buckets->med_ptr(), v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap,
        wave_cap, round_seed, g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr,
        g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta,
        topo_node_size);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (buckets->n_huge > 0) {
    k_kway_eval_gains_block<<<buckets->n_huge, kEvalWarpThreads, 0, st>>>(
        buckets->n_huge, buckets->huge_ptr(), v_lo, g.n_loc_nets, k, g.unit_net_w, strict_cap,
        wave_cap, round_seed, g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr,
        g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets, d_bnd, topo_beta,
        topo_node_size);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool launch_kway_rebal_eval(const DeviceDistGraph& g, cudaStream_t st, int loc, int k,
                            uint64_t eval_over_mask, bool batch_hist, int single_target, int min_p,
                            uint64_t under_mask, double cap, const JetDegBuckets* buckets,
                            const int64_t* d_net_has, const int64_t* d_net_two, const int64_t* d_pw,
                            int* d_gains, int* d_targets, int* d_bucket,
                            unsigned long long* d_loc_bw, int topo_beta = 0,
                            int topo_node_size = 0) {
  if (loc <= 0) return true;
  if (!buckets || !buckets->ready) {
    int wb = (loc + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_kway_rebal_eval_warp<<<wb, kEvalWarpThreads, 0, st>>>(
        loc, nullptr, g.n_loc_nets, k, eval_over_mask, batch_hist, single_target, min_p, under_mask,
        cap, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr, g.loc_net_w.ptr, g.vw.ptr,
        g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets, d_bucket, d_loc_bw, topo_beta,
        topo_node_size);
    return cudaGetLastError() == cudaSuccess;
  }
  if (buckets->n_small > 0) {
    if (k <= 16) {
      k_kway_rebal_eval_small16<<<grid_for(buckets->n_small), kBlockSize, 0, st>>>(
          buckets->n_small, buckets->small_ptr(), g.n_loc_nets, k, eval_over_mask, batch_hist,
          single_target, min_p, under_mask, cap, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
          g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets,
          d_bucket, d_loc_bw, topo_beta, topo_node_size);
    } else {
      int wb = (buckets->n_small + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
      k_kway_rebal_eval_warp<<<wb, kEvalWarpThreads, 0, st>>>(
          buckets->n_small, buckets->small_ptr(), g.n_loc_nets, k, eval_over_mask, batch_hist,
          single_target, min_p, under_mask, cap, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
          g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets,
          d_bucket, d_loc_bw, topo_beta, topo_node_size);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (buckets->n_med > 0) {
    int wb = (buckets->n_med + kEvalWarpsPerBlock - 1) / kEvalWarpsPerBlock;
    k_kway_rebal_eval_warp<<<wb, kEvalWarpThreads, 0, st>>>(
        buckets->n_med, buckets->med_ptr(), g.n_loc_nets, k, eval_over_mask, batch_hist,
        single_target, min_p, under_mask, cap, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets,
        d_bucket, d_loc_bw, topo_beta, topo_node_size);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (buckets->n_huge > 0) {
    k_kway_rebal_eval_block<<<buckets->n_huge, kEvalWarpThreads, 0, st>>>(
        buckets->n_huge, buckets->huge_ptr(), g.n_loc_nets, k, eval_over_mask, batch_hist,
        single_target, min_p, under_mask, cap, g.unit_net_w, g.inc_ptr.ptr, g.inc_loc_net.ptr,
        g.loc_net_w.ptr, g.vw.ptr, g.part.ptr, d_net_has, d_net_two, d_pw, d_gains, d_targets,
        d_bucket, d_loc_bw, topo_beta, topo_node_size);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool kway_rebalance_impl(const DeviceComm& dc, DeviceDistGraph* g, int k, double eps,
                         DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two, bool* masks_valid,
                         KWayWork* work, int* moved_out, const int* owned_ext = nullptr,
                         const JetDegBuckets* buckets = nullptr, DevBuf<int64_t>* io_d_pw = nullptr,
                         std::vector<int64_t>* io_h_pw = nullptr, bool pw_valid = false,
                         int topo_beta = 0, int topo_node_size = 0) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, nullptr, &loc)) return false;

  DevBuf<int64_t> local_d_pw(dc);
  std::vector<int64_t> local_h_pw;
  DevBuf<int64_t>& d_pw = io_d_pw ? *io_d_pw : local_d_pw;
  std::vector<int64_t>& h_pw = io_h_pw ? *io_h_pw : local_h_pw;
  if (!(pw_valid && io_d_pw && io_h_pw && d_pw.len >= (size_t)k && (int)h_pw.size() == k)) {
    if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
  }

  int64_t tot_w = 0;
  for (int p = 0; p < k; ++p) tot_w += h_pw[(size_t)p];
  double cap = (1.0 + eps) * (double)tot_w / (double)k;
  int64_t floor_cap = std::max<int64_t>(1, (int64_t)std::floor(cap));

  enum RebalMode { kBatch = 0, kSinglePart = 1, kForceSingle = 2 };
  RebalMode mode = kBatch;
  int total_moved = 0;
  int64_t prev_tot_excess = std::numeric_limits<int64_t>::max();
  int max_iters = 2 * k + 4;

  std::vector<unsigned long long> h_loc_bw((size_t)k * 64, 0ULL);
  std::vector<long long> loc_bw_ll((size_t)k * 64, 0LL), glob_bw_ll((size_t)k * 64, 0LL);
  std::vector<int> h_cutoff_b((size_t)k, -1);
  std::vector<int64_t> h_over_excess((size_t)k, 0), h_under_slack((size_t)k, 0),
      h_crit_need((size_t)k, 0), h_crit_budget((size_t)k, 0);
  std::vector<long long> h_my_crit_w((size_t)k, 0), h_crit_off((size_t)k, 0);

  for (int iter = 0; iter < max_iters; ++iter) {
    int over_p = 0, min_p = 0, n_over = 0;
    int64_t tot_excess = 0;
    uint64_t over_mask = 0ULL, under_mask = 0ULL, under_mask_strict = 0ULL;
    for (int p = 0; p < k; ++p) {
      if (h_pw[(size_t)p] > h_pw[(size_t)over_p]) over_p = p;
      if (h_pw[(size_t)p] < h_pw[(size_t)min_p]) min_p = p;
      h_over_excess[(size_t)p] = 0;
      h_under_slack[(size_t)p] = 0;
      if ((double)h_pw[(size_t)p] > cap + 1e-6) {
        int64_t ex = std::max<int64_t>(1, h_pw[(size_t)p] - floor_cap);
        over_mask |= (1ULL << p);
        h_over_excess[(size_t)p] = ex;
        tot_excess += ex;
        ++n_over;
      } else if ((double)h_pw[(size_t)p] < cap - 1e-6) {
        under_mask |= (1ULL << p);
        if (h_pw[(size_t)p] < floor_cap) {
          under_mask_strict |= (1ULL << p);
          h_under_slack[(size_t)p] = floor_cap - h_pw[(size_t)p];
        }
      }
    }
    if (n_over == 0) break;

    if (mode == kBatch) {
      if (iter > 0 && tot_excess >= prev_tot_excess) {
        mode = kSinglePart;
        prev_tot_excess = std::numeric_limits<int64_t>::max();
      }
    } else if (iter > 0 && tot_excess >= prev_tot_excess) {
      mode = kForceSingle;
    }
    prev_tot_excess = tot_excess;

    bool do_batch = (mode == kBatch);
    if (do_batch) {
      under_mask = under_mask_strict;
      if (under_mask == 0ULL) {
        under_mask = (1ULL << min_p);
        h_under_slack[(size_t)min_p] = std::max<int64_t>(1, floor_cap - h_pw[(size_t)min_p]);
      }
    } else if (under_mask == 0ULL) {
      under_mask = (1ULL << min_p);
    }

    if (!(*masks_valid)) {
      if (!compute_kway_net_masks(dc, *g, k, d_net_has, d_net_two, nullptr, owned_ext, work,
                                  topo_beta, topo_node_size)) {
        return false;
      }
      *masks_valid = true;
    }

    if (!do_batch) {
      int64_t excess = std::max<int64_t>(1, h_pw[(size_t)over_p] - floor_cap);
      int single_target = (mode == kForceSingle) ? min_p : -1;
      if (mode == kForceSingle) {
        int64_t min_slack = std::max<int64_t>(1, floor_cap - h_pw[(size_t)min_p]);
        excess = std::min(excess, min_slack);
      }
      if (!work->d_gains.ensure((size_t)loc, st) || !work->d_targets.ensure((size_t)loc, st) ||
          !work->d_bucket.ensure((size_t)loc, st) || !work->d_loc_bw.ensure(64, st) ||
          cudaMemsetAsync(work->d_loc_bw.ptr, 0, 64 * sizeof(unsigned long long), st) !=
              cudaSuccess) {
        return false;
      }
      if (loc > 0) {
        if (!launch_kway_rebal_eval(*g, st, loc, k, (1ULL << over_p), /*batch_hist=*/false,
                                    single_target, min_p, under_mask, cap, buckets, d_net_has->ptr,
                                    d_net_two->ptr, d_pw.ptr, work->d_gains.ptr,
                                    work->d_targets.ptr, work->d_bucket.ptr, work->d_loc_bw.ptr,
                                    topo_beta, topo_node_size)) {
          return false;
        }
      }
      int glob_moved = 0;
      if (!apply_bucket_prefix_rebal(dc, g, v_lo, loc, excess, work->d_loc_bw.ptr,
                                     work->d_bucket.ptr, work->d_gains.ptr, work->d_targets.ptr,
                                     &glob_moved)) {
        return false;
      }
      total_moved += glob_moved;
      if (glob_moved == 0) {
        if (mode == kSinglePart) {
          mode = kForceSingle;
          continue;
        }
        break;
      }
      *masks_valid = false;
      g->has_ghosts = false;
      g->ghost_bins = 0;
      if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
      continue;
    }

    if (!work->d_gains.ensure((size_t)loc, st) || !work->d_targets.ensure((size_t)loc, st) ||
        !work->d_bucket.ensure((size_t)loc, st) || !work->d_cand_chosen.ensure((size_t)loc, st) ||
        !work->d_sel_mask.ensure((size_t)loc, st) ||
        !work->d_loc_bw.ensure((size_t)k * 64, st) || !work->d_n_sel.ensure(1, st) ||
        !work->d_moved_cnt.ensure(1, st) ||
        cudaMemsetAsync(work->d_loc_bw.ptr, 0, (size_t)k * 64 * sizeof(unsigned long long), st) !=
            cudaSuccess ||
        cudaMemsetAsync(work->d_n_sel.ptr, 0, sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(work->d_moved_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }

    if (loc > 0) {
      if (!launch_kway_rebal_eval(*g, st, loc, k, over_mask, /*batch_hist=*/true, -1, min_p,
                                  under_mask, cap, buckets, d_net_has->ptr, d_net_two->ptr,
                                  d_pw.ptr, work->d_gains.ptr, work->d_targets.ptr,
                                  work->d_bucket.ptr, work->d_loc_bw.ptr, topo_beta,
                                  topo_node_size)) {
        return false;
      }
    }

    if (cudaMemcpyAsync(h_loc_bw.data(), work->d_loc_bw.ptr,
                        (size_t)k * 64 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    for (int i = 0; i < k * 64; ++i) loc_bw_ll[(size_t)i] = (long long)h_loc_bw[(size_t)i];
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(loc_bw_ll.data(), glob_bw_ll.data(), k * 64, MPI_LONG_LONG, MPI_SUM, dc.comm);
    } else {
      std::copy(loc_bw_ll.begin(), loc_bw_ll.end(), glob_bw_ll.begin());
    }

    bool any_cands = false;
    std::fill(h_cutoff_b.begin(), h_cutoff_b.end(), -1);
    std::fill(h_my_crit_w.begin(), h_my_crit_w.end(), 0);
    std::fill(h_crit_off.begin(), h_crit_off.end(), 0);
    std::fill(h_crit_budget.begin(), h_crit_budget.end(), 0);
    std::fill(h_crit_need.begin(), h_crit_need.end(), 0);

    for (int p = 0; p < k; ++p) {
      if (!(over_mask & (1ULL << p))) continue;
      int64_t pref = 0, before_w = 0;
      int cb = 63;
      bool found = false;
      for (int b = 0; b < 64; ++b) {
        int64_t bw = (int64_t)glob_bw_ll[(size_t)p * 64 + (size_t)b];
        if (pref + bw >= h_over_excess[(size_t)p]) {
          before_w = pref;
          cb = b;
          found = true;
          break;
        }
        pref += bw;
      }
      if (!found && pref == 0) continue;
      any_cands = true;
      h_cutoff_b[(size_t)p] = found ? cb : 64;
      if (found) {
        h_crit_need[(size_t)p] = std::max<int64_t>(0, h_over_excess[(size_t)p] - before_w);
        h_my_crit_w[(size_t)p] = loc_bw_ll[(size_t)p * 64 + (size_t)cb];
      }
    }
    if (!any_cands) {
      mode = kSinglePart;
      prev_tot_excess = std::numeric_limits<int64_t>::max();
      continue;
    }

    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Exscan(h_my_crit_w.data(), h_crit_off.data(), k, MPI_LONG_LONG, MPI_SUM, dc.comm);
    }
    if (dc.rank == 0) std::fill(h_crit_off.begin(), h_crit_off.end(), 0);
    for (int p = 0; p < k; ++p) {
      if (h_cutoff_b[(size_t)p] >= 0 && h_cutoff_b[(size_t)p] < 64) {
        h_crit_budget[(size_t)p] =
            std::max<int64_t>(0, h_crit_need[(size_t)p] - h_crit_off[(size_t)p]);
      }
    }

    if (!work->d_cutoff_b.upload(h_cutoff_b, st) || !work->d_crit_budget.upload(h_crit_budget, st)) {
      return false;
    }
    if (loc > 0) {
      k_rebal_mark_strict_and_crit<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, k, g->part.ptr, work->d_bucket.ptr, work->d_cutoff_b.ptr, work->d_crit_budget.ptr,
          work->d_cand_chosen.ptr, work->d_sel_mask.ptr, work->d_n_sel.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    int n_crit = 0;
    if (cudaMemcpyAsync(&n_crit, work->d_n_sel.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (n_crit > 0) {
      if (!select_segmented_prefix_by_group(
              st, loc, v_lo, k, n_crit, work->d_sel_mask.ptr, g->part.ptr, work->d_gains.ptr,
              g->vw.ptr, work->d_crit_budget.ptr, /*inclusive_le=*/false,
              work->d_cand_chosen.ptr)) {
        return false;
      }
    }

    // Cap slack per target bucket. Each rank keeps its own share.
    if (cudaMemsetAsync(work->d_loc_bw.ptr, 0, (size_t)k * 64 * sizeof(unsigned long long), st) !=
        cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      k_rebal_accum_target_bw<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, k, work->d_cand_chosen.ptr, work->d_targets.ptr, work->d_bucket.ptr, g->vw.ptr,
          work->d_loc_bw.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaMemcpyAsync(h_loc_bw.data(), work->d_loc_bw.ptr,
                        (size_t)k * 64 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    for (int i = 0; i < k * 64; ++i) loc_bw_ll[(size_t)i] = (long long)h_loc_bw[(size_t)i];
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(loc_bw_ll.data(), glob_bw_ll.data(), k * 64, MPI_LONG_LONG, MPI_SUM, dc.comm);
    } else {
      std::copy(loc_bw_ll.begin(), loc_bw_ll.end(), glob_bw_ll.begin());
    }

    bool any_tcap = false;
    std::fill(h_cutoff_b.begin(), h_cutoff_b.end(), 64);
    std::fill(h_my_crit_w.begin(), h_my_crit_w.end(), 0);
    std::fill(h_crit_off.begin(), h_crit_off.end(), 0);
    std::fill(h_crit_budget.begin(), h_crit_budget.end(), 0);
    std::fill(h_crit_need.begin(), h_crit_need.end(), 0);

    for (int t = 0; t < k; ++t) {
      int64_t tot_in = 0;
      for (int b = 0; b < 64; ++b) tot_in += (int64_t)glob_bw_ll[(size_t)t * 64 + (size_t)b];
      if (tot_in <= h_under_slack[(size_t)t]) continue;
      any_tcap = true;
      int64_t pref = 0;
      for (int b = 0; b < 64; ++b) {
        int64_t bw = (int64_t)glob_bw_ll[(size_t)t * 64 + (size_t)b];
        if (pref + bw > h_under_slack[(size_t)t]) {
          h_cutoff_b[(size_t)t] = b;
          h_crit_need[(size_t)t] = std::max<int64_t>(0, h_under_slack[(size_t)t] - pref);
          h_my_crit_w[(size_t)t] = loc_bw_ll[(size_t)t * 64 + (size_t)b];
          break;
        }
        pref += bw;
      }
    }

    if (!any_tcap) {
      if (loc > 0) {
        k_rebal_apply_mask_moves<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, work->d_cand_chosen.ptr, work->d_targets.ptr, g->part.ptr, work->d_moved_cnt.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Exscan(h_my_crit_w.data(), h_crit_off.data(), k, MPI_LONG_LONG, MPI_SUM, dc.comm);
      }
      if (dc.rank == 0) std::fill(h_crit_off.begin(), h_crit_off.end(), 0);
      for (int t = 0; t < k; ++t) {
        if (h_cutoff_b[(size_t)t] >= 0 && h_cutoff_b[(size_t)t] < 64) {
          h_crit_budget[(size_t)t] =
              std::max<int64_t>(0, h_crit_need[(size_t)t] - h_crit_off[(size_t)t]);
        }
      }
      if (!work->d_cutoff_b.upload(h_cutoff_b, st) ||
          !work->d_crit_budget.upload(h_crit_budget, st) ||
          cudaMemsetAsync(work->d_n_sel.ptr, 0, sizeof(int), st) != cudaSuccess) {
        return false;
      }
      if (loc > 0) {
        k_rebal_split_tcap_buckets<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, k, work->d_cand_chosen.ptr, work->d_targets.ptr, work->d_bucket.ptr,
            work->d_cutoff_b.ptr, work->d_crit_budget.ptr, work->d_sel_mask.ptr, work->d_n_sel.ptr,
            g->part.ptr, work->d_moved_cnt.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      int n_tcrit = 0;
      if (cudaMemcpyAsync(&n_tcrit, work->d_n_sel.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
              cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      if (n_tcrit > 0) {
        if (cudaMemsetAsync(work->d_cand_chosen.ptr, 0, (size_t)loc, st) != cudaSuccess ||
            !select_segmented_prefix_by_group(
                st, loc, v_lo, k, n_tcrit, work->d_sel_mask.ptr, work->d_targets.ptr,
                work->d_gains.ptr, g->vw.ptr, work->d_crit_budget.ptr, /*inclusive_le=*/true,
                work->d_cand_chosen.ptr)) {
          return false;
        }
        k_rebal_apply_mask_moves<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, work->d_cand_chosen.ptr, work->d_targets.ptr, g->part.ptr, work->d_moved_cnt.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }

    int loc_moved = 0;
    if (cudaMemcpyAsync(&loc_moved, work->d_moved_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    int glob_moved = loc_moved;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&loc_moved, &glob_moved, 1, MPI_INT, MPI_SUM, dc.comm);
    }

    total_moved += glob_moved;
    if (glob_moved == 0) {
      mode = kSinglePart;
      prev_tot_excess = std::numeric_limits<int64_t>::max();
      continue;
    }

    g->has_ghosts = false;
    g->ghost_bins = 0;
    *masks_valid = false;
    if (!compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;
  }

  if (moved_out) *moved_out = total_moved;
  return true;
}

bool run_kway_jet_wave(const DeviceComm& dc, DeviceDistGraph* g, int k, int min_gain,
                       bool strict_cap, double wave_cap, uint64_t round_seed,
                       const DevBuf<int64_t>& d_pw, DevBuf<int64_t>* d_net_has,
                       DevBuf<int64_t>* d_net_two, bool* masks_valid, const int* owned_ext,
                       const JetDegBuckets* buckets, KWayWork* work, int* moved_out,
                       int topo_beta = 0, int topo_node_size = 0) {
  cudaStream_t st = dc.stream;
  if (moved_out) *moved_out = 0;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  if (!(*masks_valid)) {
    if (!compute_kway_net_masks(dc, *g, k, d_net_has, d_net_two, nullptr, owned_ext, work,
                                topo_beta, topo_node_size)) {
      return false;
    }
    *masks_valid = true;
  }

  if (!work->d_gains.ensure((size_t)loc, st) || !work->d_targets.ensure((size_t)loc, st) ||
      !work->d_bnd.ensure((size_t)loc, st) || !work->d_loc_active.ensure((size_t)loc, st) ||
      !work->d_act_cnt.ensure(1, st) ||
      cudaMemsetAsync(work->d_act_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (!launch_kway_eval_gains(*g, st, loc, v_lo, k, strict_cap, wave_cap, round_seed, buckets,
                                d_net_has->ptr, d_net_two->ptr, d_pw.ptr, work->d_gains.ptr,
                                work->d_targets.ptr, work->d_bnd.ptr, topo_beta, topo_node_size) ||
        !mark_local_cands(st, loc, min_gain, work->d_gains.ptr, work->d_bnd.ptr,
                          work->d_loc_active.ptr, work->d_act_cnt.ptr)) {
      return false;
    }
  }

  int loc_act_cnt = 0;
  if (cudaMemcpyAsync(&loc_act_cnt, work->d_act_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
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

  DevBuf<int64_t> d_cgp_ext(dc);
  const int64_t* cgp_ptr = nullptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    {
      ScopedCommTag _ct("kway_cgp_pull");
      if (!device_halo_pull_cgp(dc, g->vtx_halo, v_lo, round_seed, work->d_loc_active.ptr,
                                work->d_gains.ptr, &d_cgp_ext)) {
        return false;
      }
    }
    cgp_ptr = d_cgp_ext.ptr;
    ghost_gid_ptr = g->vtx_halo.ghost_gid.ptr;
    n_ghost = g->vtx_halo.n_ghost;
  } else {
    if (!d_cgp_ext.ensure((size_t)loc) ||
        !scatter_loc_cand_gp(st, loc, v_lo, round_seed, work->d_loc_active.ptr, work->d_gains.ptr,
                             d_cgp_ext.ptr)) {
      return false;
    }
    cgp_ptr = d_cgp_ext.ptr;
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
    {
      ScopedCommTag _ct("kway_sup_push");
      if (!device_halo_push_bool_or(dc, g->vtx_halo, d_sup_ext, &d_loc_sup)) return false;
    }
    loc_sup_ptr = d_loc_sup.ptr;
  }

  if (!work->d_moved_cnt.ensure(1, st) ||
      cudaMemsetAsync(work->d_moved_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_kway_apply_wave_moves<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, work->d_loc_active.ptr, loc_sup_ptr, work->d_targets.ptr, g->part.ptr,
        work->d_moved_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int loc_moved = 0;
  if (cudaMemcpyAsync(&loc_moved, work->d_moved_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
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

namespace detail {

bool sync_kway_pw(const DeviceComm& dc, const DeviceDistGraph& g, int k, DevBuf<int64_t>* d_pw,
                  std::vector<int64_t>* h_pw) {
  StageSlot sl = stage_slot(&StageAcc::weights_ms, &StageAcc::n_weights);
  StageClock clk(sl.ms, sl.n);
  return compute_kway_pw(dc, g, k, d_pw, h_pw);
}

bool sync_kway_net_masks(const DeviceComm& dc, const DeviceDistGraph& g, int k,
                         DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                         int64_t* opt_km1_out, const int* owned_ext, KWayMaskCache* mask_cache) {
  StageSlot sl = stage_slot(&StageAcc::refresh_ms, &StageAcc::n_refresh);
  StageClock clk(sl.ms, sl.n);
  KWayWork work;
  work.ext_mask_cache = mask_cache;
  return compute_kway_net_masks(dc, g, k, d_net_has, d_net_two, opt_km1_out, owned_ext,
                                mask_cache ? &work : nullptr);
}

bool kway_rebalance_with_state(const DeviceComm& dc, DeviceDistGraph* g, int k, double eps,
                               DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                               bool* masks_valid, const int* owned_ext,
                               const JetDegBuckets* buckets, DevBuf<int64_t>* io_d_pw,
                               std::vector<int64_t>* io_h_pw, int* moved_out, bool pw_valid,
                               KWayMaskCache* mask_cache) {
  StageSlot sl = stage_slot(&StageAcc::rebal_ms, &StageAcc::n_rebal);
  StageClock clk(sl.ms, sl.n);
  KWayWork work;
  work.ext_mask_cache = mask_cache;
  return kway_rebalance_impl(dc, g, k, eps, d_net_has, d_net_two, masks_valid, &work, moved_out,
                             owned_ext, buckets, io_d_pw, io_h_pw, pw_valid);
}

}  // namespace detail

bool device_kway_rebalance(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const RefineParams& params, int* moved_out) {
  if (!g || k < 2 || k > 64) return false;
  if (k == 2) return device_rebalance(dc, g, params, moved_out);
  if (moved_out) *moved_out = 0;
  if (g->n <= 1) return true;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;
  JetDegBuckets deg_buckets;
  if (!build_jet_deg_buckets(st, loc, g->inc_ptr.ptr, &deg_buckets)) return false;
  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;
  DevBuf<int64_t> d_net_has(dc), d_net_two(dc);
  bool masks_valid = false;
  KWayWork work;
  return kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, &work,
                             moved_out, d_owned_ext.ptr, &deg_buckets, nullptr, nullptr, false,
                             params.topo_beta, params.topo_node_size);
}

bool device_kway_jet_refine(const DeviceComm& dc, DeviceDistGraph* g, int k,
                            const RefineParams& params) {
  if (!g || k < 2 || k > 64) return false;
  if (k == 2) return device_jet_refine(dc, g, params);
  if (g->n <= 1) return true;
  if (!device_ensure_net_plans(dc, g)) return false;
  cudaStream_t st = dc.stream;

  const int tbeta = params.topo_beta;
  const int tns = params.topo_node_size;

  KWayWork work;
  ScratchBuf<int> d_owned_ext;
  if (!build_owned_ext_scratch(dc, *g, &d_owned_ext)) return false;

  DevBuf<int64_t> d_net_has(dc), d_net_two(dc), d_pw(dc);
  std::vector<int64_t> h_pw;
  int64_t best_km1 = 0;
  if (!compute_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &best_km1, d_owned_ext.ptr,
                              &work, tbeta, tns) ||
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
  bool cur_bal = best_bal;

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

  double nf_denom = (double)std::max(1, k - 1);
  if (tbeta > 0 && tns >= 2 && tns < k) {
    // Normalize inflated topo-weighted best_km1 so explore waves don't thrash vertices across nodes.
    nf_denom *= (1.0 + 0.5 * (double)tbeta);
  }
  int neg_floor = -std::max(
      1, (int)std::ceil(std::sqrt(std::max(1.0, (double)best_km1 / nf_denom)) * 0.25));
  int rounds = std::max(2, params.rounds);
  int stale = 0;
  int64_t cur_km1 = best_km1;

  for (int r = 0; r < rounds; ++r) {
    bool explore = (r % 2 == 0) && best_bal && r < rounds - 1;
    bool zero_gain = !explore && (g->n <= 2048) && (r < rounds - 1);
    int round_moved = 0, mv = 0;
    if (!run_kway_jet_wave(dc, g, k, explore ? neg_floor : (zero_gain ? 0 : 1),
                           /*strict_cap=*/zero_gain,
                           explore ? (cap * 1.08) : (zero_gain ? cap : (cap * 1.02)),
                           params.seed ^ ((uint64_t)(r + 1) * 0x9e37ull), d_pw, &d_net_has,
                           &d_net_two, &masks_valid, d_owned_ext.ptr, &deg_buckets, &work, &mv,
                           tbeta, tns)) {
      return false;
    }
    round_moved += mv;
    bool pw_valid = (mv == 0);
    if (mv > 0 || !cur_bal) {
      int rmv = 0;
      if (!kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, &work,
                               &rmv, d_owned_ext.ptr, &deg_buckets, &d_pw, &h_pw, pw_valid, tbeta,
                               tns)) {
        return false;
      }
      round_moved += rmv;
      pw_valid = true;
    }

    int max_ab = (g->n <= 2048) ? 4 : 2;
    for (int ab = 0; ab < max_ab; ++ab) {
      int am = 0;
      if (!run_kway_jet_wave(dc, g, k, 1, /*strict_cap=*/false, cap * 1.02,
                             params.seed ^ ((uint64_t)(r * 13 + ab + 17) * 0xbf58ull), d_pw,
                             &d_net_has, &d_net_two, &masks_valid, d_owned_ext.ptr, &deg_buckets,
                             &work, &am, tbeta, tns)) {
        return false;
      }
      round_moved += am;
      if (am == 0) break;
      int rmv = 0;
      if (!kway_rebalance_impl(dc, g, k, params.eps, &d_net_has, &d_net_two, &masks_valid, &work,
                               &rmv, d_owned_ext.ptr, &deg_buckets, &d_pw, &h_pw, false, tbeta,
                               tns)) {
        return false;
      }
      round_moved += rmv;
      pw_valid = true;
    }

    if (!masks_valid || round_moved > 0) {
      cur_km1 = 0;
      if (!compute_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr,
                                  &work, tbeta, tns)) {
        return false;
      }
      masks_valid = true;
    }
    if (!pw_valid && !compute_kway_pw(dc, *g, k, &d_pw, &h_pw)) return false;

    max_pw = 0;
    for (int p = 0; p < k; ++p) max_pw = std::max(max_pw, h_pw[(size_t)p]);
    bool bal = ((double)max_pw <= cap + 1e-6);
    cur_bal = bal;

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
        cur_bal = best_bal;
        masks_valid = false;
        cur_km1 = best_km1;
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

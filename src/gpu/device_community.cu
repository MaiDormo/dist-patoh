#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_coarsen_internal.cuh"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::build_csr_ptr_from_i32;
using detail::compute_rank_pin_counts;
using detail::cub_sort_pairs_u64_i32;
using detail::cub_sort_unique_i32;
using detail::dev_block_owner;
using detail::build_sorted_i32_buckets;
using detail::dev_lookup_attr_bkt;
using detail::dev_upper_bound_seg;
using detail::dev_vtx_to_ext_bkt;
using detail::SortedI32Buckets;
using detail::dev_mix64;
using detail::extract_unique_remote_gids;
using detail::fill_iota_i32;
using detail::graph_v_range;
using detail::grid_for;
using detail::kBlockSize;
using detail::kCoarsenWarpHashSlots;
using detail::kCoarsenWarpsPerBlock;
using detail::kCoarsenWarpThreads;
using detail::LocalSmallNets;
using detail::pack_subset_pins;
using detail::pack_u64_pair;
using detail::ScratchBuf;
using detail::unpack_u64_hi;
using detail::unpack_u64_lo;

__global__ void k_remap_pins_to_ext(int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                                    const int* __restrict__ ghost_gid, int n_ghost,
                                    const int* __restrict__ bkt, int bkt_num, int shift,
                                    int* __restrict__ e_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int u = e_pins[p];
  e_pins[p] = (u >= 0 && u < n)
                  ? dev_vtx_to_ext_bkt(u, v_lo, v_hi, loc, ghost_gid, n_ghost, bkt, bkt_num, shift)
                  : -1;
}

__global__ void k_count_small_ship(int n_owned, int n, int rank, int nranks, int max_small,
                                   const int* __restrict__ v0,
                                   const int64_t* __restrict__ owned_ptr,
                                   const int* __restrict__ owned_data,
                                   int* __restrict__ rank_net_cnt, int* __restrict__ loc_net_cnt) {
  if (nranks <= 64) {
    __shared__ int sm_cnt[64];
    int tid = threadIdx.x;
    if (tid < nranks) sm_cnt[tid] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + tid;
    uint64_t rmask = 0ULL;
    if (i < n_owned) {
      int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
      int len = (int)(e - b);
      if (len >= 2 && len <= max_small) {
        for (int64_t p = b; p < e; ++p) {
          int v = owned_data[p];
          if (v < 0 || v >= n) continue;
          int r = dev_block_owner(v, nranks, v0);
          rmask |= (1ULL << r);
        }
      }
    }
    int lane = tid & 31;
    for (int r = 0; r < nranks; ++r) {
      uint32_t m = __ballot_sync(0xffffffffu, ((rmask >> r) & 1ULL) != 0ULL);
      if (lane == 0 && m) atomicAdd(&sm_cnt[r], __popc(m));
    }
    __syncthreads();
    if (tid < nranks && sm_cnt[tid] > 0) {
      if (tid == rank)
        atomicAdd(loc_net_cnt, sm_cnt[tid]);
      else
        atomicAdd(&rank_net_cnt[tid], sm_cnt[tid]);
    }
    return;
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len < 2 || len > max_small) return;
  int prev_r = -1;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v < 0 || v >= n) continue;
    int r = dev_block_owner(v, nranks, v0);
    if (r == prev_r) continue;
    prev_r = r;
    if (r == rank)
      atomicAdd(loc_net_cnt, 1);
    else
      atomicAdd(&rank_net_cnt[r], 1);
  }
}

__global__ void k_collect_small_ship_keys(int n_owned, int n, int rank, int nranks, int max_small,
                                          const int* __restrict__ v0,
                                          const int64_t* __restrict__ owned_ptr,
                                          const int* __restrict__ owned_data,
                                          int* __restrict__ loc_cur, int* __restrict__ loc_src,
                                          int* __restrict__ ship_cur,
                                          uint64_t* __restrict__ ship_keys) {
  if (nranks <= 64) {
    __shared__ int sm_cnt[64];
    __shared__ int sm_base[64];
    int tid = threadIdx.x;
    if (tid < nranks) sm_cnt[tid] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + tid;
    uint64_t rmask = 0ULL;
    if (i < n_owned) {
      int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
      int len = (int)(e - b);
      if (len >= 2 && len <= max_small) {
        for (int64_t p = b; p < e; ++p) {
          int v = owned_data[p];
          if (v < 0 || v >= n) continue;
          int r = dev_block_owner(v, nranks, v0);
          rmask |= (1ULL << r);
        }
      }
    }
    int lane = tid & 31;
    // First pass: count per-rank in block SMEM via warp ballot (zero SMEM bank conflicts)
    for (int r = 0; r < nranks; ++r) {
      uint32_t m = __ballot_sync(0xffffffffu, ((rmask >> r) & 1ULL) != 0ULL);
      if (lane == 0 && m) atomicAdd(&sm_cnt[r], __popc(m));
    }
    __syncthreads();
    if (tid < nranks) {
      int c = sm_cnt[tid];
      if (c > 0) {
        sm_base[tid] = (tid == rank) ? atomicAdd(loc_cur, c) : atomicAdd(&ship_cur[tid], c);
      } else {
        sm_base[tid] = 0;
      }
      sm_cnt[tid] = 0;
    }
    __syncthreads();
    // Second pass: warp-aggregated local offsets + coalesced writes
    for (int r = 0; r < nranks; ++r) {
      bool has = ((rmask >> r) & 1ULL) != 0ULL;
      uint32_t m = __ballot_sync(0xffffffffu, has);
      if (!m) continue;
      int w_off = 0;
      if (lane == 0) w_off = atomicAdd(&sm_cnt[r], __popc(m));
      w_off = __shfl_sync(0xffffffffu, w_off, 0);
      if (has) {
        int slot = sm_base[r] + w_off + __popc(m & ((1u << lane) - 1u));
        if (r == rank) {
          loc_src[slot] = i;
        } else {
          ship_keys[slot] = pack_u64_pair((uint32_t)r, (uint32_t)i);
        }
      }
    }
    return;
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len < 2 || len > max_small) return;
  int prev_r = -1;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v < 0 || v >= n) continue;
    int r = dev_block_owner(v, nranks, v0);
    if (r == prev_r) continue;
    prev_r = r;
    if (r == rank) {
      int slot = atomicAdd(loc_cur, 1);
      loc_src[slot] = i;
    } else {
      int slot = atomicAdd(&ship_cur[r], 1);
      // Key layout: (dst_rank << 32) | owned_net_local_idx
      ship_keys[slot] = pack_u64_pair((uint32_t)r, (uint32_t)i);
    }
  }
}

__global__ void k_fill_loc_small_meta(int loc_cnt, bool unit_net_w, const int* __restrict__ owned_w,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ loc_src, int* __restrict__ loc_meta,
                                      int* __restrict__ loc_len) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= loc_cnt) return;
  int i = loc_src[slot];
  int len = (int)(owned_ptr[i + 1] - owned_ptr[i]);
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  if (w < 1) w = 1;
  loc_meta[slot * 2 + 0] = w;
  loc_meta[slot * 2 + 1] = len;
  loc_len[slot] = len;
}

__global__ void k_fill_ship_small_meta(int n_ship, bool unit_net_w, const int* __restrict__ owned_w,
                                       const int64_t* __restrict__ owned_ptr,
                                       const uint64_t* __restrict__ ship_keys,
                                       int* __restrict__ ship_meta, int* __restrict__ ship_len,
                                       int* __restrict__ ship_src) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= n_ship) return;
  int i = (int)unpack_u64_lo(ship_keys[slot]);
  int len = (int)(owned_ptr[i + 1] - owned_ptr[i]);
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  if (w < 1) w = 1;
  ship_meta[slot * 2 + 0] = w;
  ship_meta[slot * 2 + 1] = len;
  ship_len[slot] = len;
  ship_src[slot] = i;
}

__global__ void k_pack_i32_to_u16_comm(int64_t n, const int* __restrict__ in,
                                       uint8_t* __restrict__ out_bytes) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  reinterpret_cast<uint16_t*>(out_bytes)[i] = (uint16_t)in[i];
}

__global__ void k_unpack_u16_to_i32_comm(int64_t n, const uint8_t* __restrict__ in_bytes,
                                         int* __restrict__ out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = (int)reinterpret_cast<const uint16_t*>(in_bytes)[i];
}

__global__ void k_pack_meta_len_u8(int n, const int* __restrict__ meta2,
                                   uint8_t* __restrict__ out_len_u8) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out_len_u8[i] = (uint8_t)meta2[i * 2 + 1];
}

__global__ void k_unpack_meta_len_u8(int n, const uint8_t* __restrict__ in_len_u8,
                                     int* __restrict__ out_meta2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out_meta2[i * 2 + 0] = 1;
  out_meta2[i * 2 + 1] = (int)in_len_u8[i];
}

__global__ void k_unpack_small_meta(int n_nets, const int* __restrict__ meta2,
                                    int* __restrict__ out_len, int64_t* __restrict__ out_add) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_nets) return;
  int w = meta2[i * 2 + 0];
  int len = meta2[i * 2 + 1];
  if (w < 1) w = 1;
  out_len[i] = len;
  int denom = (len > 1) ? (len - 1) : 1;
  int64_t add = (1024LL * (int64_t)w) / (int64_t)denom;
  out_add[i] = (add > 1LL) ? add : 1LL;
}

__global__ void k_count_small_local_pins(int64_t tot_pins, int v_lo, int v_hi,
                                         const int* __restrict__ e_pins,
                                         int64_t* __restrict__ out_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  bool is_loc = false;
  if (p < tot_pins) {
    int v = e_pins[p];
    is_loc = (v >= v_lo && v < v_hi);
  }
  int wcnt = __popc(__ballot_sync(0xffffffffu, is_loc));
  __shared__ int sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = wcnt;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    int s = (tid < nw) ? sm[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (tid == 0 && s > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(out_cnt), (unsigned long long)s);
    }
  }
}

constexpr int64_t kSmallIncTilePins = 4096;

__global__ void k_pack_small_local_inc_keys(int64_t tot_pins, int n_nets, int v_lo, int v_hi,
                                            const int64_t* __restrict__ e_ptr,
                                            const int* __restrict__ e_pins,
                                            int64_t* __restrict__ cur,
                                            uint64_t* __restrict__ out_keys) {
  __shared__ int sm_lo, sm_hi;
  __shared__ int sm_cnt;
  __shared__ int64_t sm_base;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kSmallIncTilePins;
  if (p_lo >= tot_pins || n_nets <= 0) return;
  int64_t p_hi = p_lo + kSmallIncTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) {
    sm_lo = dev_upper_bound_seg(e_ptr, n_nets, p_lo);
    sm_cnt = 0;
  }
  if (tid == 1) sm_hi = dev_upper_bound_seg(e_ptr, n_nets, p_hi - 1);
  __syncthreads();
  int m_lo = sm_lo, m_hi = sm_hi;

  // Pass 1: count local pins in this 4096-pin tile
  int lcnt = 0;
  for (int64_t p = p_lo + tid; p < p_hi; p += blockDim.x) {
    int v = e_pins[p];
    if (v >= v_lo && v < v_hi) ++lcnt;
  }
  for (int off = 16; off > 0; off >>= 1) lcnt += __shfl_down_sync(0xffffffffu, lcnt, off);
  if (lane == 0 && lcnt > 0) atomicAdd(&sm_cnt, lcnt);
  __syncthreads();
  const int tile_cnt = sm_cnt;
  __syncthreads();
  if (tile_cnt == 0) return;
  if (tid == 0) {
    sm_base = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(cur),
                                 (unsigned long long)tile_cnt);
    sm_cnt = 0;
  }
  __syncthreads();

  // Pass 2: emit (v - v_lo, m) using warp-per-net (zero binary search!)
  if (m_hi - m_lo < 8) {
    for (int m = m_lo; m <= m_hi; ++m) {
      int64_t eb = e_ptr[m], ee = e_ptr[m + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      int64_t ee_al = eb + (((ee - eb) + 31) & ~31LL);
      for (int64_t p = eb + tid; p < ee_al; p += blockDim.x) {
        int v = (p < ee) ? e_pins[p] : -1;
        bool ok = (v >= v_lo && v < v_hi);
        uint32_t bm = __ballot_sync(0xffffffffu, ok);
        if (bm) {
          int woff = 0;
          if (lane == 0) woff = atomicAdd(&sm_cnt, __popc(bm));
          woff = __shfl_sync(0xffffffffu, woff, 0);
          if (ok) {
            int pos = woff + __popc(bm & ((1u << lane) - 1u));
            out_keys[sm_base + pos] = pack_u64_pair((uint32_t)(v - v_lo), (uint32_t)m);
          }
        }
      }
    }
  } else {
    for (int m = m_lo + wid; m <= m_hi; m += nwarps) {
      int64_t eb = e_ptr[m], ee = e_ptr[m + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      int64_t ee_al = eb + (((ee - eb) + 31) & ~31LL);
      for (int64_t p = eb + lane; p < ee_al; p += 32) {
        int v = (p < ee) ? e_pins[p] : -1;
        bool ok = (v >= v_lo && v < v_hi);
        uint32_t bm = __ballot_sync(0xffffffffu, ok);
        if (bm) {
          int woff = 0;
          if (lane == 0) woff = atomicAdd(&sm_cnt, __popc(bm));
          woff = __shfl_sync(0xffffffffu, woff, 0);
          if (ok) {
            int pos = woff + __popc(bm & ((1u << lane) - 1u));
            out_keys[sm_base + pos] = pack_u64_pair((uint32_t)(v - v_lo), (uint32_t)m);
          }
        }
      }
    }
  }
}

__global__ void k_extract_v_inc(int64_t n_valid, int loc, const uint64_t* __restrict__ uniq,
                                int* __restrict__ deg, int* __restrict__ v_nets) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const bool valid = i < n_valid;
  uint32_t lv = 0;
  if (valid) {
    const uint64_t kv = uniq[i];
    v_nets[i] = (int)unpack_u64_lo(kv);
    lv = unpack_u64_hi(kv);
  }
  // One atomicAdd per contiguous run of the same local vertex in this warp.
  const bool in = valid && (int)lv < loc;
  const uint32_t key = in ? lv : (0x80000000u | (uint32_t)lane);
  const uint32_t prev = __shfl_up_sync(0xffffffffu, key, 1, 32);
  const bool start = (lane == 0) || (prev != key);
  const unsigned starts = __ballot_sync(0xffffffffu, start);
  if (in && start) {
    const unsigned higher = (lane == 31) ? 0u : (starts >> (lane + 1));
    const int next = higher ? (lane + __ffs(higher)) : 32;
    atomicAdd(&deg[(int)lv], next - lane);
  }
}

__global__ void k_mark_hi_deg(int loc, int deg_thr, const int* __restrict__ deg,
                              int* __restrict__ hi_flag, int* __restrict__ hi_pcnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = deg[li];
  if (d > deg_thr) {
    hi_flag[li] = 1;
    hi_pcnt[li] = d;
  } else {
    hi_flag[li] = 0;
    hi_pcnt[li] = 0;
  }
}

__global__ void k_scatter_hi_vlist(int loc, const int* __restrict__ hi_flag,
                                   const int64_t* __restrict__ hi_vslot,
                                   int* __restrict__ hi_vlist) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && hi_flag[li]) hi_vlist[(int)hi_vslot[li]] = li;
}

__device__ __forceinline__ void dev_pack_hi_slot(int64_t dst, int m, int hi,
                                                     const int64_t* __restrict__ e_add,
                                                     uint64_t* __restrict__ out_keys,
                                                     int* __restrict__ out_nets) {
  int64_t ea = e_add[m];
  uint32_t ea32 = (ea > (int64_t)0xffffffffu) ? 0xffffffffu : (ea < 0 ? 0u : (uint32_t)ea);
  // Key layout: (hi_vertex_slot << 32) | ~e_add  (bitwise NOT sorts e_add descending)
  out_keys[dst] = pack_u64_pair((uint32_t)hi, ~ea32);
  out_nets[dst] = m;
}

__device__ __forceinline__ void dev_pack_hi_range(int hi, int64_t vb, int64_t hb, int64_t len,
                                                  int stride, const int* __restrict__ v_nets,
                                                  const int64_t* __restrict__ e_add,
                                                  uint64_t* __restrict__ out_keys,
                                                  int* __restrict__ out_nets) {
  const int lane = threadIdx.x % stride;
  int64_t prefix = (int64_t)((4 - (int)(vb & 3)) & 3);
  if (prefix > len) prefix = len;
  for (int64_t t = lane; t < prefix; t += stride) {
    dev_pack_hi_slot(hb + t, v_nets[vb + t], hi, e_add, out_keys, out_nets);
  }
  int64_t nvec = (len - prefix) >> 2;
  const int4* v4 = reinterpret_cast<const int4*>(v_nets + vb + prefix);
  for (int64_t t = lane; t < nvec; t += stride) {
    int4 m = v4[t];
    int64_t dst = hb + prefix + (t << 2);
    dev_pack_hi_slot(dst, m.x, hi, e_add, out_keys, out_nets);
    dev_pack_hi_slot(dst + 1, m.y, hi, e_add, out_keys, out_nets);
    dev_pack_hi_slot(dst + 2, m.z, hi, e_add, out_keys, out_nets);
    dev_pack_hi_slot(dst + 3, m.w, hi, e_add, out_keys, out_nets);
  }
  int64_t tail = prefix + (nvec << 2);
  for (int64_t t = tail + lane; t < len; t += stride) {
    dev_pack_hi_slot(hb + t, v_nets[vb + t], hi, e_add, out_keys, out_nets);
  }
}

// One 256-thread block per high vertex. Output slot is hb + j.
__global__ void k_pack_hi_eadd_block(int n_hi, const int* __restrict__ hi_vlist,
                                     const int64_t* __restrict__ v_ptr,
                                     const int* __restrict__ v_nets,
                                     const int64_t* __restrict__ hi_pptr,
                                     const int64_t* __restrict__ e_add,
                                     uint64_t* __restrict__ out_keys, int* __restrict__ out_nets) {
  int hi = (int)blockIdx.x;
  if (hi >= n_hi) return;
  int li = hi_vlist[hi];
  int64_t vb = v_ptr[li], ve = v_ptr[li + 1];
  int64_t hb = hi_pptr[li];
  dev_pack_hi_range(hi, vb, hb, ve - vb, (int)blockDim.x, v_nets, e_add, out_keys, out_nets);
}

__device__ __forceinline__ void dev_scatter_hi_range(int64_t vb, int64_t hb, int64_t len,
                                                     int stride, const int* __restrict__ sorted_nets,
                                                     int* __restrict__ v_nets) {
  const int lane = threadIdx.x % stride;
  bool both = ((vb ^ hb) & 3) == 0;
  if (both) {
    int64_t prefix = (int64_t)((4 - (int)(vb & 3)) & 3);
    if (prefix > len) prefix = len;
    for (int64_t t = lane; t < prefix; t += stride) v_nets[vb + t] = sorted_nets[hb + t];
    int64_t nvec = (len - prefix) >> 2;
    const int4* s4 = reinterpret_cast<const int4*>(sorted_nets + hb + prefix);
    int4* d4 = reinterpret_cast<int4*>(v_nets + vb + prefix);
    for (int64_t t = lane; t < nvec; t += stride) d4[t] = s4[t];
    int64_t tail = prefix + (nvec << 2);
    for (int64_t t = tail + lane; t < len; t += stride) v_nets[vb + t] = sorted_nets[hb + t];
  } else {
    for (int64_t j = lane; j < len; j += stride) v_nets[vb + j] = sorted_nets[hb + j];
  }
}

__global__ void k_scatter_hi_vnets_block(int n_hi, const int* __restrict__ hi_vlist,
                                         const int64_t* __restrict__ v_ptr,
                                         const int64_t* __restrict__ hi_pptr,
                                         const int* __restrict__ sorted_nets,
                                         int* __restrict__ v_nets) {
  int hi = (int)blockIdx.x;
  if (hi >= n_hi) return;
  int li = hi_vlist[hi];
  int64_t vb = v_ptr[li], ve = v_ptr[li + 1];
  int64_t hb = hi_pptr[li];
  dev_scatter_hi_range(vb, hb, ve - vb, (int)blockDim.x, sorted_nets, v_nets);
}

__global__ void k_lp_vertex_deg(int loc, const int64_t* __restrict__ v_ptr,
                                const int* __restrict__ v_nets, const int64_t* __restrict__ e_ptr,
                                const int64_t* __restrict__ e_add, int64_t* __restrict__ loc_deg,
                                unsigned long long* __restrict__ loc_vol_sum) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int64_t nb = v_ptr[li], ne = v_ptr[li + 1];
  int64_t deg = ne - nb;
  int64_t step = (deg > 128) ? (deg / 128) : 1;
  int64_t sum = 0;
  for (int64_t ti = nb; ti < ne; ti += step) {
    int e = v_nets[ti];
    int64_t len = e_ptr[e + 1] - e_ptr[e];
    if (len > 1) sum += e_add[e] * (len - 1);
  }
  if (step > 1) sum *= step;
  loc_deg[li] = sum;
  if (sum > 0) atomicAdd(loc_vol_sum, (unsigned long long)sum);
}

__global__ void k_lp_accum_local_and_count_rem(int loc, int v_lo, int v_hi, int n,
                                               const int* __restrict__ loc_comm,
                                               const int64_t* __restrict__ loc_deg,
                                               unsigned long long* __restrict__ loc_cvol,
                                               int* __restrict__ rem_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  bool is_rem = false;
  if (li < loc) {
    int c = loc_comm[li];
    int64_t d = loc_deg[li];
    if (d > 0 && c >= 0 && c < n) {
      if (c >= v_lo && c < v_hi) {
        atomicAdd(&loc_cvol[c - v_lo], (unsigned long long)d);
      } else {
        is_rem = true;
      }
    }
  }
  int wcnt = __popc(__ballot_sync(0xffffffffu, is_rem));
  __shared__ int sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = wcnt;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    int s = (tid < nw) ? sm[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (tid == 0 && s > 0) atomicAdd(rem_cnt, s);
  }
}

__global__ void k_lp_pack_rem_cdeg(int loc, int v_lo, int v_hi, int n,
                                   const int* __restrict__ loc_comm,
                                   const int64_t* __restrict__ loc_deg, int* __restrict__ cur,
                                   uint64_t* __restrict__ rem_keys, int* __restrict__ rem_li) {
  __shared__ int sm_cnt;
  __shared__ int sm_base;
  if (threadIdx.x == 0) sm_cnt = 0;
  __syncthreads();
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int c = -1, lpos = -1;
  if (li < loc) {
    int tc = loc_comm[li];
    if (loc_deg[li] > 0 && tc >= 0 && tc < n && (tc < v_lo || tc >= v_hi)) {
      c = tc;
      lpos = atomicAdd(&sm_cnt, 1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) sm_base = (sm_cnt > 0) ? atomicAdd(cur, sm_cnt) : 0;
  __syncthreads();
  if (lpos >= 0) {
    rem_keys[sm_base + lpos] = (uint64_t)(uint32_t)c;
    rem_li[sm_base + lpos] = li;
  }
}

__global__ void k_lp_mark_c_runs(int n_rem, const uint64_t* __restrict__ skeys,
                                 int* __restrict__ is_head) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_rem) is_head[i] = (i == 0 || skeys[i] != skeys[i - 1]) ? 1 : 0;
}

__global__ void k_lp_emit_rem_cvol(int n_rem, const uint64_t* __restrict__ skeys,
                                   const int* __restrict__ sli, const int* __restrict__ is_head,
                                   const int64_t* __restrict__ slot_ptr,
                                   const int64_t* __restrict__ loc_deg, int* __restrict__ out_c,
                                   int64_t* __restrict__ out_vol) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  bool valid = (i < n_rem);
  int slot = -1;
  int64_t v = 0;
  if (valid) {
    int h = is_head[i];
    slot = (int)(slot_ptr[i] + (int64_t)h - 1);
    if (h) out_c[slot] = (int)(uint32_t)skeys[i];
    v = loc_deg[sli[i]];
  }
  // Warp run-length reduction on sorted contiguous slots (exact unsigned 64-bit sum).
  unsigned int active = __ballot_sync(0xffffffffu, valid);
  if (!active) return;
  int prev_slot = __shfl_up_sync(0xffffffffu, slot, 1);
  bool run_start = valid && (lane == 0 || slot != prev_slot);
  unsigned int starts = __ballot_sync(0xffffffffu, run_start);
  unsigned int prefix_mask = (lane == 31) ? 0xffffffffu : ((1u << (lane + 1)) - 1u);
  int run_id = __popc(starts & prefix_mask);
  // Inclusive warp-segmented sum via log2 steps with leader-lane flush.
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int p_rid = __shfl_up_sync(0xffffffffu, run_id, off);
    int64_t p_v = __shfl_up_sync(0xffffffffu, v, off);
    if (valid && lane >= off && p_rid == run_id) v += p_v;
  }
  int next_slot = __shfl_down_sync(0xffffffffu, slot, 1);
  bool is_run_end = valid && (lane == 31 || ((active & (1u << (lane + 1))) == 0) || slot != next_slot);
  if (is_run_end && v != 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&out_vol[slot]), (unsigned long long)v);
  }
}

__global__ void k_lp_sorted_rank_counts(int nranks, int n_c, const int* __restrict__ v0,
                                        const int* __restrict__ sorted_c,
                                        int* __restrict__ out_cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nranks) return;
  int lo_v = v0[r], hi_v = v0[r + 1];
  if (lo_v >= hi_v || n_c <= 0) {
    out_cnt[r] = 0;
    return;
  }
  auto lb = [&](int target) {
    int a = 0, b = n_c;
    while (a < b) {
      int m = a + ((b - a) >> 1);
      if (sorted_c[m] < target)
        a = m + 1;
      else
        b = m;
    }
    return a;
  };
  int a = lb(lo_v), b = lb(hi_v);
  out_cnt[r] = (b > a) ? (b - a) : 0;
}

__global__ void k_lp_scatter_recv_cvol(int n_recv, int v_lo, int v_hi,
                                       const int* __restrict__ recv_c,
                                       const int64_t* __restrict__ recv_vol,
                                       unsigned long long* __restrict__ loc_cvol) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_recv) return;
  int c = recv_c[i];
  int64_t v = recv_vol[i];
  if (c >= v_lo && c < v_hi && v > 0) atomicAdd(&loc_cvol[c - v_lo], (unsigned long long)v);
}

__global__ void k_lp_compact_active(int loc, int v_lo, int sweep, uint64_t seed,
                                      const int64_t* __restrict__ v_ptr,
                                      const int* __restrict__ cur_comm,
                                      int* __restrict__ out_loc_comm, int* __restrict__ act_cnt,
                                      int* __restrict__ act_li) {
  __shared__ int sm_cnt;
  __shared__ int sm_base;
  if (threadIdx.x == 0) sm_cnt = 0;
  __syncthreads();
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  bool active = false;
  if (li < loc) {
    int v = v_lo + li;
    bool ok = (v_ptr[li] < v_ptr[li + 1]) &&
              (((dev_mix64(v, seed) + (uint64_t)sweep) & 1ULL) == 0ULL);
    if (ok) {
      active = true;
    } else {
      out_loc_comm[li] = cur_comm[li];
    }
  }
  uint32_t bm = __ballot_sync(0xffffffffu, active);
  int lane = threadIdx.x & 31;
  int woff = 0;
  if (lane == 0 && bm) woff = atomicAdd(&sm_cnt, __popc(bm));
  woff = __shfl_sync(0xffffffffu, woff, 0);
  int lpos = woff + __popc(bm & ((1u << lane) - 1u));
  __syncthreads();
  if (threadIdx.x == 0 && sm_cnt > 0) sm_base = atomicAdd(act_cnt, sm_cnt);
  __syncthreads();
  if (active) act_li[sm_base + lpos] = li;
}

__global__ void k_lp_modularity_warp(
    int n_act, const int* __restrict__ act_li, int v_lo, int v_hi, int n, int ext_len,
    const int* __restrict__ rem_c_gid, const int64_t* __restrict__ rem_c_vol, int n_rem_c,
    const int* __restrict__ rem_bkt, int rem_bkt_num, int rem_shift, int sweep, uint64_t seed,
    double inv_tot_vol, const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
    const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ e_add, const int64_t* __restrict__ loc_deg,
    const int* __restrict__ comm_ext, const int64_t* __restrict__ loc_cvol,
    int* __restrict__ out_loc_comm) {
  __shared__ int sm_keys[kCoarsenWarpsPerBlock][kCoarsenWarpHashSlots];
  __shared__ unsigned long long sm_vals[kCoarsenWarpsPerBlock][kCoarsenWarpHashSlots];
  __shared__ uint32_t sm_bloom[kCoarsenWarpsPerBlock][32];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kCoarsenWarpsPerBlock + wid;
  if (idx >= n_act) return;

  int li = act_li[idx];
  int v = v_lo + li;
  int cur_c = comm_ext[li];
  int64_t nb = v_ptr[li], ne = v_ptr[li + 1];

  for (int s = lane; s < kCoarsenWarpHashSlots; s += 32) {
    sm_keys[wid][s] = -1;
    sm_vals[wid][s] = 0ULL;
  }
  __syncwarp();

  int64_t deg = ne - nb;
  int64_t step = (deg > 128) ? (deg / 128) : 1;
  int64_t off0 = (step > 1) ? (int64_t)(dev_mix64(v, seed + (uint64_t)sweep) % (uint64_t)step) : 0;
  bool table_full = false;
  for (int64_t ti = nb + off0; ti < ne; ti += step) {
    int e = v_nets[ti];
    int64_t add = e_add[e];
    if (add <= 0) continue;
    int64_t pb = e_ptr[e], pe = e_ptr[e + 1];
    if (!table_full) {
      bool lane_ovf = false;
      for (int64_t p = pb + lane; p < pe; p += 32) {
        int eu = e_pins[p];
        if (eu == li || eu < 0 || eu >= ext_len) continue;
        int c = comm_ext[eu];
        if (c < 0 || c >= n) continue;
        uint32_t slot = ((uint32_t)c * 2654435761u) & (uint32_t)(kCoarsenWarpHashSlots - 1);
        bool found = false;
        for (int probe = 0; probe < kCoarsenWarpHashSlots; ++probe) {
          int old = atomicCAS(&sm_keys[wid][slot], -1, c);
          if (old == -1 || old == c) {
            atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
            found = true;
            break;
          }
          slot = (slot + 1u) & (uint32_t)(kCoarsenWarpHashSlots - 1);
        }
        if (!found) lane_ovf = true;
      }
      if (__any_sync(0xffffffffu, lane_ovf)) {
        sm_bloom[wid][lane] = 0u;
        __syncwarp();
        for (int s = lane; s < kCoarsenWarpHashSlots; s += 32) {
          int k = sm_keys[wid][s];
          if (k >= 0) {
            uint32_t bh1 = (uint32_t)k * 2654435761u;
            uint32_t bh2 = (uint32_t)k * 2246822519u;
            uint32_t b1 = bh1 >> 22;
            uint32_t b2 = bh2 >> 22;
            atomicOr(&sm_bloom[wid][b1 >> 5], 1u << (b1 & 31));
            atomicOr(&sm_bloom[wid][b2 >> 5], 1u << (b2 & 31));
          }
        }
        __syncwarp();
        table_full = true;
      }
    } else {
      for (int64_t p = pb + lane; p < pe; p += 32) {
        int eu = e_pins[p];
        if (eu == li || eu < 0 || eu >= ext_len) continue;
        int c = comm_ext[eu];
        if (c < 0 || c >= n) continue;
        uint32_t h1 = (uint32_t)c * 2654435761u;
        uint32_t h2 = (uint32_t)c * 2246822519u;
        uint32_t b1 = h1 >> 22;
        uint32_t b2 = h2 >> 22;
        if (((sm_bloom[wid][b1 >> 5] & (1u << (b1 & 31))) == 0u) ||
            ((sm_bloom[wid][b2 >> 5] & (1u << (b2 & 31))) == 0u)) {
          continue;
        }
        uint32_t slot = h1 & (uint32_t)(kCoarsenWarpHashSlots - 1);
        for (int probe = 0; probe < kCoarsenWarpHashSlots; ++probe) {
          if (sm_keys[wid][slot] == c) {
            atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
            break;
          }
          slot = (slot + 1u) & (uint32_t)(kCoarsenWarpHashSlots - 1);
        }
      }
    }
  }
  __syncwarp();

  double dv = (double)loc_deg[li];
  double scale = (step > 1) ? (double)step : 1.0;
  int best_c = cur_c;
  int64_t cur_vol_val = 0LL;
  if (lane == 0) {
    cur_vol_val = dev_lookup_attr_bkt<int64_t>(cur_c, v_lo, v_hi, loc_cvol, rem_c_gid, rem_c_vol,
                                               n_rem_c, rem_bkt, rem_bkt_num, rem_shift, 0LL);
  }
  cur_vol_val = __shfl_sync(0xffffffffu, cur_vol_val, 0);
  int64_t vol_diff = cur_vol_val - loc_deg[li];
  double cur_vol_adj = (double)(vol_diff > 0 ? vol_diff : 0);
  double best_q = -dv * cur_vol_adj * inv_tot_vol;

  for (int s = lane; s < kCoarsenWarpHashSlots; s += 32) {
    int c = sm_keys[wid][s];
    if (c >= 0) {
      double sc = (double)sm_vals[wid][s] * scale;
      double vc = (c == cur_c)
                      ? cur_vol_adj
                      : (double)dev_lookup_attr_bkt<int64_t>(c, v_lo, v_hi, loc_cvol, rem_c_gid,
                                                             rem_c_vol, n_rem_c, rem_bkt,
                                                             rem_bkt_num, rem_shift, 0LL);
      double q = sc - dv * vc * inv_tot_vol;
      if (q > best_q ||
          (q == best_q &&
           dev_mix64(c, seed ^ (uint64_t)sweep) < dev_mix64(best_c, seed ^ (uint64_t)sweep))) {
        best_c = c;
        best_q = q;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    double oq = __shfl_down_sync(0xffffffffu, best_q, off);
    if (oq > best_q ||
        (oq == best_q &&
         dev_mix64(oc, seed ^ (uint64_t)sweep) < dev_mix64(best_c, seed ^ (uint64_t)sweep))) {
      best_c = oc;
      best_q = oq;
    }
  }
  if (lane == 0) out_loc_comm[li] = best_c;
}

// Phase 1 of build_local_small_nets:
// Ship every owned small net (2 <= len <= max_small) to each rank whose vertices it touches,
// and concatenate local + received nets into out->{n_nets, e_ptr, e_pins, e_add}.
// Scoping all shipping/receive buffers inside this helper ensures RAII frees them before Phase 2.
bool exchange_small_nets_to_touched_ranks(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                          int max_small, LocalSmallNets* out) {
  cudaStream_t st = dc.stream;
  const int n_owned = (int)g.owned_ids.len;

  // Step 1a: Count how many owned small nets touch our rank (loc_cnt) vs. each remote rank.
  std::vector<int> rank_cnt;
  int loc_cnt = 0;
  {
    ScratchBuf<int> d_rank_cnt, d_loc_cnt;
    if (!d_rank_cnt.ensure((size_t)dc.nranks, st) || !d_loc_cnt.ensure(1, st) ||
        cudaMemsetAsync(d_rank_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_loc_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (n_owned > 0 && g.n > 0) {
      k_count_small_ship<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g.n, dc.rank, dc.nranks, max_small, g.v0.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
          d_rank_cnt.ptr, d_loc_cnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!d_rank_cnt.download(rank_cnt) ||
        cudaMemcpyAsync(&loc_cnt, d_loc_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  std::vector<int> ship_disp((size_t)dc.nranks, 0);
  int n_ship = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    ship_disp[(size_t)r] = n_ship;
    if (r != dc.rank) n_ship += rank_cnt[(size_t)r];
  }

  // Step 1b: Collect and deduplicate (rank, owned_net_idx) keys in canonical ascending order.
  ScratchBuf<int> d_loc_src;
  ScratchBuf<uint64_t> d_ship_keys;
  {
    ScratchBuf<int> d_loc_cur, d_loc_src_raw, d_ship_cur;
    ScratchBuf<uint64_t> d_ship_keys_raw;
    if (!d_loc_cur.ensure(1, st) ||
        cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_ship_cur.upload(ship_disp, st) || !d_loc_src_raw.ensure((size_t)loc_cnt, st) ||
        !d_ship_keys_raw.ensure((size_t)n_ship, st)) {
      return false;
    }
    if (n_owned > 0 && g.n > 0) {
      k_collect_small_ship_keys<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, g.n, dc.rank, dc.nranks, max_small, g.v0.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
          d_loc_cur.ptr, d_loc_src_raw.ptr, d_ship_cur.ptr, d_ship_keys_raw.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_loc_cur.reset();
    d_ship_cur.reset();
    if (loc_cnt > 0) {
      int64_t n_u = 0;
      if (!cub_sort_unique_i32(st, &d_loc_src_raw, &d_loc_src, &n_u)) return false;
      loc_cnt = (int)n_u;
    }
    if (n_ship > 0) {
      int64_t n_u = 0;
      if (!gpu::detail::cub_sort_unique_u64_endbit(st, &d_ship_keys_raw, &d_ship_keys, &n_u, false,
                                                   gpu::detail::sort_end_bit_hi32(dc.nranks))) {
        return false;
      }
      n_ship = (int)n_u;
    }
  }

  // Step 1c: Pack metadata (weight, len) and pin payloads for local nets and outgoing shipments.
  ScratchBuf<int> d_loc_meta, d_loc_pins;
  gpu::DevBuf<int> d_recv_meta(dc), d_recv_pins(dc);
  int64_t loc_tot_pins = 0;
  {
    ScratchBuf<int> d_loc_len, d_ship_len, d_ship_src;
    ScratchBuf<int64_t> d_loc_off, d_ship_off;
    gpu::DevBuf<int> d_ship_meta(dc), d_ship_pins(dc);  // NCCL send buffers
    if (!d_loc_meta.ensure((size_t)loc_cnt * 2, st) || !d_loc_len.ensure((size_t)loc_cnt, st) ||
        !d_ship_meta.ensure((size_t)n_ship * 2) || !d_ship_len.ensure((size_t)n_ship, st) ||
        !d_ship_src.ensure((size_t)n_ship, st)) {
      return false;
    }
    if (n_ship > 0) {
      std::vector<int64_t> dedup_rc64;
      if (!gpu::detail::count_hi32_and_extract_lo32(st, (int64_t)n_ship, dc.nranks, d_ship_keys.ptr,
                                                    &dedup_rc64, d_ship_src.ptr)) {
        return false;
      }
      int cur_disp = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        ship_disp[(size_t)r] = cur_disp;
        rank_cnt[(size_t)r] = (int)dedup_rc64[(size_t)r];
        if (r != dc.rank) cur_disp += rank_cnt[(size_t)r];
      }
    } else {
      std::fill(rank_cnt.begin(), rank_cnt.end(), 0);
      std::fill(ship_disp.begin(), ship_disp.end(), 0);
    }
    if (loc_cnt > 0) {
      k_fill_loc_small_meta<<<grid_for(loc_cnt), kBlockSize, 0, st>>>(
          loc_cnt, g.unit_net_w, g.owned_w.ptr, g.owned_ptr.ptr, d_loc_src.ptr, d_loc_meta.ptr,
          d_loc_len.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (n_ship > 0) {
      k_fill_ship_small_meta<<<grid_for(n_ship), kBlockSize, 0, st>>>(
          n_ship, g.unit_net_w, g.owned_w.ptr, g.owned_ptr.ptr, d_ship_keys.ptr, d_ship_meta.ptr,
          d_ship_len.ptr, d_ship_src.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_ship_keys.reset();

    int64_t ship_tot_pins = 0;
    if (!build_csr_ptr_from_i32(st, d_loc_len.ptr, loc_cnt, &d_loc_off, &loc_tot_pins) ||
        !build_csr_ptr_from_i32(st, d_ship_len.ptr, n_ship, &d_ship_off, &ship_tot_pins)) {
      return false;
    }
    if (loc_tot_pins > 0) {
      if (!d_loc_pins.ensure((size_t)loc_tot_pins, st) ||
          !pack_subset_pins(st, loc_tot_pins, loc_cnt, d_loc_src.ptr, g.owned_ptr.ptr,
                            g.owned_data.ptr, d_loc_off.ptr, d_loc_pins.ptr)) {
        return false;
      }
    }
    if (ship_tot_pins > 0) {
      if (!d_ship_pins.ensure((size_t)ship_tot_pins) ||
          !pack_subset_pins(st, ship_tot_pins, n_ship, d_ship_src.ptr, g.owned_ptr.ptr,
                            g.owned_data.ptr, d_ship_off.ptr, d_ship_pins.ptr)) {
        return false;
      }
    }

    std::vector<int64_t> send_meta_cnt64((size_t)dc.nranks, 0);
    std::vector<int64_t> send_pin_cnt;
    const bool pack_meta_u8 = (g.unit_net_w && max_small <= 255);
    const bool pack_pins_u16 = (g.n <= 65536);
    for (int r = 0; r < dc.nranks; ++r) {
      if (r != dc.rank) {
        send_meta_cnt64[(size_t)r] =
            pack_meta_u8 ? (int64_t)rank_cnt[(size_t)r] : (int64_t)rank_cnt[(size_t)r] * 2;
      }
    }
    if (!compute_rank_pin_counts(st, dc.nranks, dc.rank, rank_cnt, ship_disp, d_ship_off.ptr,
                                 &send_pin_cnt)) {
      return false;
    }
    d_loc_len.reset();
    d_loc_src.reset();
    d_loc_off.reset();
    d_ship_len.reset();
    d_ship_src.reset();
    d_ship_off.reset();

    std::vector<int64_t> rmeta_cnt64, rpin_cnt;
    if (pack_meta_u8) {
      gpu::DevBuf<uint8_t> d_smeta_u8(dc), d_rmeta_u8(dc);
      if (n_ship > 0) {
        if (!d_smeta_u8.ensure((size_t)n_ship)) return false;
        k_pack_meta_len_u8<<<grid_for(n_ship), kBlockSize, 0, st>>>(n_ship, d_ship_meta.ptr,
                                                                    d_smeta_u8.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      d_ship_meta.reset();
      {
        gpu::ScopedCommTag _ct("small_nets_meta");
        if (!gpu::device_alltoallv(dc, d_smeta_u8, send_meta_cnt64, d_rmeta_u8, rmeta_cnt64)) {
          return false;
        }
      }
      int rcnt = (int)d_rmeta_u8.len;
      if (rcnt > 0) {
        if (!d_recv_meta.ensure((size_t)rcnt * 2)) return false;
        k_unpack_meta_len_u8<<<grid_for(rcnt), kBlockSize, 0, st>>>(rcnt, d_rmeta_u8.ptr,
                                                                    d_recv_meta.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      gpu::ScopedCommTag _ct("small_nets_meta");
      if (!gpu::device_alltoallv(dc, d_ship_meta, send_meta_cnt64, d_recv_meta, rmeta_cnt64)) {
        return false;
      }
      d_ship_meta.reset();
    }

    if (pack_pins_u16) {
      std::vector<int64_t> sp_b((size_t)dc.nranks, 0), rp_b;
      for (int r = 0; r < dc.nranks; ++r) sp_b[(size_t)r] = send_pin_cnt[(size_t)r] * 2;
      gpu::DevBuf<uint8_t> d_sp_u8(dc), d_rp_u8(dc);
      int64_t n_sp = (int64_t)d_ship_pins.len;
      if (n_sp > 0) {
        if (!d_sp_u8.ensure((size_t)n_sp * 2)) return false;
        k_pack_i32_to_u16_comm<<<grid_for(n_sp), kBlockSize, 0, st>>>(n_sp, d_ship_pins.ptr,
                                                                      d_sp_u8.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      d_ship_pins.reset();
      {
        gpu::ScopedCommTag _ct("small_nets_pins");
        if (!gpu::device_alltoallv(dc, d_sp_u8, sp_b, d_rp_u8, rp_b)) return false;
      }
      int64_t n_rp = (int64_t)(d_rp_u8.len / 2);
      if (n_rp > 0) {
        if (!d_recv_pins.ensure((size_t)n_rp)) return false;
        k_unpack_u16_to_i32_comm<<<grid_for(n_rp), kBlockSize, 0, st>>>(n_rp, d_rp_u8.ptr,
                                                                        d_recv_pins.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      gpu::ScopedCommTag _ct("small_nets_pins");
      if (!gpu::device_alltoallv(dc, d_ship_pins, send_pin_cnt, d_recv_pins, rpin_cnt)) {
        return false;
      }
      d_ship_pins.reset();
    }
  }

  // Step 1d: Concatenate [local | received] nets into out->{e_ptr, e_pins, e_add}.
  const int recv_cnt = (int)(d_recv_meta.len / 2);
  const int m_tot = loc_cnt + recv_cnt;
  out->n_nets = m_tot;
  if (m_tot == 0) return out->e_ptr.upload(std::vector<int64_t>{0}, st);

  ScratchBuf<int> d_all_meta, d_all_len;
  const size_t recv_tot_pins = d_recv_pins.len;
  const size_t tot_pins = (size_t)loc_tot_pins + recv_tot_pins;
  if (!d_all_meta.ensure((size_t)m_tot * 2, st) || !d_all_len.ensure((size_t)m_tot, st) ||
      !out->e_add.ensure((size_t)m_tot, st) || !out->e_pins.ensure(tot_pins, st)) {
    return false;
  }
  if (loc_cnt > 0 &&
      cudaMemcpyAsync(d_all_meta.ptr, d_loc_meta.ptr, (size_t)loc_cnt * 2 * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (recv_cnt > 0 && cudaMemcpyAsync(d_all_meta.ptr + (size_t)loc_cnt * 2, d_recv_meta.ptr,
                                      (size_t)recv_cnt * 2 * sizeof(int), cudaMemcpyDeviceToDevice,
                                      st) != cudaSuccess) {
    return false;
  }
  if (loc_tot_pins > 0 &&
      cudaMemcpyAsync(out->e_pins.ptr, d_loc_pins.ptr, (size_t)loc_tot_pins * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (recv_tot_pins > 0 &&
      cudaMemcpyAsync(out->e_pins.ptr + loc_tot_pins, d_recv_pins.ptr, recv_tot_pins * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  d_loc_meta.reset();
  d_recv_meta.reset();
  d_loc_pins.reset();
  d_recv_pins.reset();
  k_unpack_small_meta<<<grid_for(m_tot), kBlockSize, 0, st>>>(m_tot, d_all_meta.ptr, d_all_len.ptr,
                                                              out->e_add.ptr);
  d_all_meta.reset();
  return cudaGetLastError() == cudaSuccess &&
         build_csr_ptr_from_i32(st, d_all_len.ptr, m_tot, &out->e_ptr, nullptr);
}

// Phase 2 of build_local_small_nets:
// Invert net -> pin CSR into local vertex -> small-net CSR (v_ptr, v_nets) in canonical net order.
// Filters to local pins (v_lo <= v < v_hi) before sorting so CUB only sorts ~1/P of total pins.
bool build_local_vertex_to_net_csr(cudaStream_t st, int v_lo, int v_hi, int loc,
                                   LocalSmallNets* out, ScratchBuf<int>* out_vdeg) {
  const int64_t tot_pins = (int64_t)out->e_pins.len;
  if (loc == 0 || tot_pins == 0 || out->n_nets == 0) {
    out_vdeg->reset();
    return out->v_ptr.upload(std::vector<int64_t>((size_t)loc + 1, 0), st);
  }

  ScratchBuf<int64_t> d_loc_pin_cnt;
  if (!d_loc_pin_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_loc_pin_cnt.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  k_count_small_local_pins<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
      tot_pins, v_lo, v_hi, out->e_pins.ptr, d_loc_pin_cnt.ptr);
  int64_t n_loc_pins = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&n_loc_pins, d_loc_pin_cnt.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (n_loc_pins <= 0) {
    out_vdeg->reset();
    return out->v_ptr.upload(std::vector<int64_t>((size_t)loc + 1, 0), st);
  }

  ScratchBuf<uint64_t> d_vkeys, d_vuniq;
  if (!d_vkeys.ensure((size_t)n_loc_pins, st) ||
      cudaMemsetAsync(d_loc_pin_cnt.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  int n_ptiles = (int)((tot_pins + kSmallIncTilePins - 1) / kSmallIncTilePins);
  k_pack_small_local_inc_keys<<<n_ptiles, kBlockSize, 0, st>>>(
      tot_pins, out->n_nets, v_lo, v_hi, out->e_ptr.ptr, out->e_pins.ptr, d_loc_pin_cnt.ptr,
      d_vkeys.ptr);
  d_loc_pin_cnt.reset();
  if (cudaGetLastError() != cudaSuccess) return false;

  int64_t n_vuniq = 0;
  if (!gpu::detail::cub_sort_unique_u64_endbit(st, &d_vkeys, &d_vuniq, &n_vuniq,
                                               /*trim_invalid=*/false,
                                               gpu::detail::sort_end_bit_hi32(loc))) {
    return false;
  }
  if (n_vuniq <= 0) {
    out_vdeg->reset();
    return out->v_ptr.upload(std::vector<int64_t>((size_t)loc + 1, 0), st);
  }

  if (!out_vdeg->ensure((size_t)loc, st) ||
      cudaMemsetAsync(out_vdeg->ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess ||
      !out->v_nets.ensure((size_t)n_vuniq, st)) {
    return false;
  }
  k_extract_v_inc<<<grid_for(n_vuniq), kBlockSize, 0, st>>>(n_vuniq, loc, d_vuniq.ptr,
                                                            out_vdeg->ptr, out->v_nets.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  d_vuniq.reset();
  return build_csr_ptr_from_i32(st, out_vdeg->ptr, loc, &out->v_ptr, nullptr);
}

// Phase 3 of build_local_small_nets:
// For vertices with degree > min_sort_deg, reorder v_nets by descending e_add (tightest nets first)
// while breaking ties by canonical ascending net ID via stable radix sort.
bool sort_hi_deg_nets_by_eadd(cudaStream_t st, int loc, int min_sort_deg,
                              ScratchBuf<int>* d_vdeg, LocalSmallNets* out) {
  out->v_nets_by_eadd = false;
  if (loc <= 0 || d_vdeg->len == 0) return true;

  ScratchBuf<int> d_hi_flag, d_hi_pcnt;
  ScratchBuf<int64_t> d_hi_vslot, d_hi_pptr;
  if (!d_hi_flag.ensure((size_t)loc, st) || !d_hi_pcnt.ensure((size_t)loc, st)) return false;
  k_mark_hi_deg<<<grid_for(loc), kBlockSize, 0, st>>>(loc, min_sort_deg, d_vdeg->ptr,
                                                      d_hi_flag.ptr, d_hi_pcnt.ptr);
  d_vdeg->reset();
  int64_t n_hi64 = 0, n_hi_pins = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_hi_flag.ptr, loc, &d_hi_vslot, &n_hi64) ||
      !build_csr_ptr_from_i32(st, d_hi_pcnt.ptr, loc, &d_hi_pptr, &n_hi_pins)) {
    return false;
  }
  d_hi_pcnt.reset();
  if (n_hi64 == 0) {
    out->v_nets_by_eadd = true;
    return true;
  }
  if (n_hi_pins <= 0 || n_hi_pins > (int64_t)INT_MAX) return true;

  const int n_hi = (int)n_hi64;
  ScratchBuf<int> d_hi_vlist, d_enets;
  ScratchBuf<uint64_t> d_ekeys;
  if (!d_hi_vlist.ensure((size_t)n_hi, st) || !d_ekeys.ensure((size_t)n_hi_pins, st) ||
      !d_enets.ensure((size_t)n_hi_pins, st)) {
    return false;
  }
  k_scatter_hi_vlist<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_hi_flag.ptr, d_hi_vslot.ptr,
                                                           d_hi_vlist.ptr);
  d_hi_flag.reset();
  d_hi_vslot.reset();
  k_pack_hi_eadd_block<<<n_hi, kBlockSize, 0, st>>>(n_hi, d_hi_vlist.ptr, out->v_ptr.ptr,
                                                    out->v_nets.ptr, d_hi_pptr.ptr, out->e_add.ptr,
                                                    d_ekeys.ptr, d_enets.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !gpu::detail::cub_sort_pairs_u64_i32_endbit(st, (int)n_hi_pins, &d_ekeys, &d_enets,
                                                  gpu::detail::sort_end_bit_hi32(n_hi))) {
    return false;
  }
  d_ekeys.reset();
  k_scatter_hi_vnets_block<<<n_hi, kBlockSize, 0, st>>>(
      n_hi, d_hi_vlist.ptr, out->v_ptr.ptr, d_hi_pptr.ptr, d_enets.ptr, out->v_nets.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  out->v_nets_by_eadd = true;
  return true;
}

}  // namespace

namespace detail {

bool build_local_small_nets(const DeviceComm& dc, const DeviceDistGraph& g, int v_lo, int v_hi,
                            int loc, LocalSmallNets* out, int min_sort_deg,
                            int max_small_override) {
  const int max_small = (max_small_override > 0) ? max_small_override
                                                 : std::min(g.tau_net, std::max(64, g.n / 4));
  if (!exchange_small_nets_to_touched_ranks(dc, g, max_small, out)) return false;
  if (out->n_nets == 0) {
    return out->v_ptr.upload(std::vector<int64_t>((size_t)loc + 1, 0), dc.stream);
  }
  ScratchBuf<int> d_vdeg;
  if (!build_local_vertex_to_net_csr(dc.stream, v_lo, v_hi, loc, out, &d_vdeg)) return false;
  return sort_hi_deg_nets_by_eadd(dc.stream, loc, min_sort_deg, &d_vdeg, out);
}

bool remap_pins_to_ext(cudaStream_t st, int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                       const int* ghost_gid, int n_ghost, int* e_pins) {
  if (tot_pins <= 0) return true;
  SortedI32Buckets bkt;
  if (!build_sorted_i32_buckets(st, n_ghost, n, ghost_gid, &bkt)) return false;
  k_remap_pins_to_ext<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
      tot_pins, n, v_lo, v_hi, loc, ghost_gid, n_ghost, bkt.ptr(), bkt.bkt_num, bkt.shift, e_pins);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace detail

bool device_detect_communities(const DeviceComm& dc, DeviceDistGraph* g, int sweeps,
                               uint64_t seed) {
  if (!g || g->n < 4096 || g->nnets <= 0 || sweeps <= 0) return true;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  LocalSmallNets sn;
  if (!build_local_small_nets(dc, *g, v_lo, v_hi, loc, &sn, /*min_sort_deg=*/1)) return false;

  int any_nets = (sn.n_nets > 0) ? 1 : 0;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &any_nets, 1, MPI_INT, MPI_MAX, dc.comm);
  }
  if (!any_nets) return true;

  ScratchBuf<int64_t> d_loc_deg;
  DevBuf<int64_t> d_tot_vol(dc);
  if (!d_loc_deg.ensure((size_t)loc, st) || !d_tot_vol.ensure(1) ||
      cudaMemsetAsync(d_tot_vol.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_lp_vertex_deg<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr, sn.e_add.ptr, d_loc_deg.ptr,
        reinterpret_cast<unsigned long long*>(d_tot_vol.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_allreduce_sum(dc, d_tot_vol)) return false;
  int64_t tot_vol = 0;
  if (cudaMemcpyAsync(&tot_vol, d_tot_vol.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (tot_vol <= 0) return true;
  double inv_tot_vol = 1.0 / (double)tot_vol;

  DeviceVertexHalo sn_halo;
  if (!device_halo_build(dc, g->n, v_lo, v_hi, loc, g->v0, sn.e_pins.ptr, (int64_t)sn.e_pins.len,
                         &sn_halo)) {
    return false;
  }
  int lp_ext_len = loc + ((dc.nranks > 1) ? sn_halo.n_ghost : 0);
  if (dc.nranks > 1 && sn.e_pins.len > 0) {
    if (!detail::remap_pins_to_ext(st, (int64_t)sn.e_pins.len, g->n, v_lo, v_hi, loc,
                                   sn_halo.ghost_gid.ptr, sn_halo.n_ghost, sn.e_pins.ptr)) {
      return false;
    }
  }

  DevBuf<int> d_loc_comm, d_loc_comm_next(dc);
  DevBuf<int64_t> d_loc_cvol(dc);
  if (!fill_iota_i32(st, loc, v_lo, &d_loc_comm) || !d_loc_comm_next.ensure((size_t)loc) ||
      !d_loc_cvol.ensure((size_t)loc)) {
    return false;
  }

  for (int sw = 0; sw < sweeps; ++sw) {
    if (loc > 0 &&
        cudaMemsetAsync(d_loc_cvol.ptr, 0, (size_t)loc * sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }

    int n_rem = 0;
    if (loc > 0) {
      ScratchBuf<int> d_rcnt;
      if (!d_rcnt.ensure(1, st) || cudaMemsetAsync(d_rcnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
        return false;
      }
      k_lp_accum_local_and_count_rem<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, v_hi, g->n, d_loc_comm.ptr, d_loc_deg.ptr,
          reinterpret_cast<unsigned long long*>(d_loc_cvol.ptr), d_rcnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      if (dc.nranks > 1) {
        if (cudaMemcpyAsync(&n_rem, d_rcnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
      }
    }

    if (dc.nranks > 1) {
      // Sum remote community volume on the vertex owner.
      DevBuf<int> d_send_c(dc), d_recv_c(dc);
      DevBuf<int64_t> d_send_v(dc), d_recv_v(dc);
      std::vector<int64_t> sc((size_t)dc.nranks, 0), rc;
      if (n_rem > 0) {
        ScratchBuf<uint64_t> d_rk0, d_rk1;
        ScratchBuf<int> d_rli0, d_rli1, d_cur, d_head;
        ScratchBuf<int64_t> d_slot;
        if (!d_rk0.ensure((size_t)n_rem, st) || !d_rli0.ensure((size_t)n_rem, st) ||
            !d_cur.ensure(1, st) || cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess) {
          return false;
        }
        k_lp_pack_rem_cdeg<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, v_lo, v_hi, g->n, d_loc_comm.ptr, d_loc_deg.ptr, d_cur.ptr, d_rk0.ptr,
            d_rli0.ptr);
        if (cudaGetLastError() != cudaSuccess ||
            !cub_sort_pairs_u64_i32(st, n_rem, d_rk0.ptr, &d_rk1, d_rli0.ptr, &d_rli1) ||
            !d_head.ensure((size_t)n_rem, st)) {
          return false;
        }
        k_lp_mark_c_runs<<<grid_for(n_rem), kBlockSize, 0, st>>>(n_rem, d_rk1.ptr, d_head.ptr);
        int64_t n_uc64 = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, d_head.ptr, n_rem, &d_slot, &n_uc64)) {
          return false;
        }
        int n_uc = (int)n_uc64;
        if (n_uc > 0) {
          if (!d_send_c.ensure((size_t)n_uc) || !d_send_v.ensure((size_t)n_uc) ||
              cudaMemsetAsync(d_send_v.ptr, 0, (size_t)n_uc * sizeof(int64_t), st) != cudaSuccess) {
            return false;
          }
          k_lp_emit_rem_cvol<<<grid_for(n_rem), kBlockSize, 0, st>>>(
              n_rem, d_rk1.ptr, d_rli1.ptr, d_head.ptr, d_slot.ptr, d_loc_deg.ptr, d_send_c.ptr,
              d_send_v.ptr);
          ScratchBuf<int> d_rank_c;
          if (!d_rank_c.ensure((size_t)dc.nranks, st)) return false;
          k_lp_sorted_rank_counts<<<grid_for(dc.nranks), kBlockSize, 0, st>>>(
              dc.nranks, n_uc, g->v0.ptr, d_send_c.ptr, d_rank_c.ptr);
          std::vector<int> h_rc;
          if (cudaGetLastError() != cudaSuccess || !d_rank_c.download(h_rc)) return false;
          for (int r = 0; r < dc.nranks; ++r) sc[(size_t)r] = (int64_t)h_rc[(size_t)r];
        }
      }
      if (!device_alltoallv(dc, d_send_c, sc, d_recv_c, rc) ||
          !device_alltoallv_known(dc, d_send_v, sc, rc, d_recv_v)) {
        return false;
      }
      int n_recv = (int)d_recv_c.len;
      if (n_recv > 0 && loc > 0) {
        k_lp_scatter_recv_cvol<<<grid_for(n_recv), kBlockSize, 0, st>>>(
            n_recv, v_lo, v_hi, d_recv_c.ptr, d_recv_v.ptr,
            reinterpret_cast<unsigned long long*>(d_loc_cvol.ptr));
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }

    DevBuf<int> d_comm_ext(dc);
    const int* comm_ext_ptr = d_loc_comm.ptr;
    ScratchBuf<int> d_rem_c_gid;
    ScratchBuf<int64_t> d_rem_c_vol;
    int n_rem_c = 0;
    if (dc.nranks > 1) {
      if (!device_halo_pull(dc, sn_halo, d_loc_comm, &d_comm_ext)) return false;
      comm_ext_ptr = d_comm_ext.ptr;
      if (!extract_unique_remote_gids(st, g->n, v_lo, v_hi, d_comm_ext.ptr, lp_ext_len,
                                      &d_rem_c_gid, &n_rem_c)) {
        return false;
      }
      if (n_rem_c > 0 && !d_rem_c_vol.ensure((size_t)n_rem_c, st)) return false;
      if (!device_gather_sorted_unique_i64(dc, g->n, v_lo, v_hi, loc, g->v0, d_loc_cvol,
                                           d_rem_c_gid.ptr, n_rem_c, 0LL, d_rem_c_vol.ptr)) {
        return false;
      }
    }

    if (loc > 0) {
      ScratchBuf<int> d_act_cnt, d_act_li;
      if (!d_act_cnt.ensure(1, st) || !d_act_li.ensure((size_t)loc, st) ||
          cudaMemsetAsync(d_act_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
        return false;
      }
      k_lp_compact_active<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, sw, seed, sn.v_ptr.ptr, d_loc_comm.ptr, d_loc_comm_next.ptr, d_act_cnt.ptr,
          d_act_li.ptr);
      int n_act = 0;
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(&n_act, d_act_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
              cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      if (n_act > 0) {
        SortedI32Buckets rem_bkt;
        if (!build_sorted_i32_buckets(st, n_rem_c, g->n, d_rem_c_gid.ptr, &rem_bkt)) return false;
        int wblocks = (n_act + kCoarsenWarpsPerBlock - 1) / kCoarsenWarpsPerBlock;
        k_lp_modularity_warp<<<wblocks, kCoarsenWarpThreads, 0, st>>>(
            n_act, d_act_li.ptr, v_lo, v_hi, g->n, lp_ext_len, d_rem_c_gid.ptr, d_rem_c_vol.ptr,
            n_rem_c, rem_bkt.ptr(), rem_bkt.bkt_num, rem_bkt.shift, sw, seed, inv_tot_vol,
            sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr, sn.e_pins.ptr, sn.e_add.ptr, d_loc_deg.ptr,
            comm_ext_ptr, d_loc_cvol.ptr, d_loc_comm_next.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (loc > 0 && cudaMemcpyAsync(d_loc_comm.ptr, d_loc_comm_next.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  g->comm_id = std::move(d_loc_comm);
  g->has_comm_id = true;
  return true;
}

}  // namespace gpu

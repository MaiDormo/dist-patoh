#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::build_csr_ptr_from_i32;
using detail::build_u64_hi32_run_bounds;
using detail::compress_net_weights_gpu;
using detail::count_hi32_and_extract_lo32;
using detail::cub_sort_pairs_u64_i32;
using detail::cub_sort_unique_u64;
using detail::dev_block_find_seg;
using detail::dev_upper_bound_seg;
using detail::dev_block_owner;
using detail::dev_cta_flush_counts;
using detail::dev_cta_reserve_bases;
using detail::dev_lookup_u64_hi32;
using detail::dev_lower_bound_i32;
using detail::build_sorted_i32_buckets;
using detail::dev_vtx_to_ext;
using detail::dev_vtx_to_ext_bkt;
using detail::SortedI32Buckets;
using detail::ensure_dyn_smem;
using detail::extract_hub_runs_from_keys;
using detail::fetch_v_range;
using detail::gather_i32;
using detail::scatter_i32;
using detail::graph_v_range;
using detail::grid_for;
using detail::kBlockSize;
using detail::kInvalidKey;
using detail::order_by_owner_i32;
using detail::pack_subset_pins;
using detail::pack_u64_pair;
using detail::ScratchBuf;
using detail::shift_i64_arr;
using detail::unpack_u64_hi;
using detail::unpack_u64_lo;

constexpr int kRemapWarpsPerBlock = kBlockSize / 32;

__global__ void k_remap_owned_small(int n_owned, int n, int v_lo, int v_hi, int loc,
                                    const int* __restrict__ ghost_gid, int n_ghost,
                                    const int* __restrict__ ghost_bkt, int ghost_bkt_num,
                                    int ghost_shift, int n_new,
                                    const int* __restrict__ map_ext,
                                    const int64_t* __restrict__ owned_ptr,
                                    const int* __restrict__ owned_data,
                                    int* __restrict__ out_new_len, int* __restrict__ out_tmp_pins,
                                    int* __restrict__ has_overflow) {
  __shared__ int sm_buf[kRemapWarpsPerBlock][64];
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int i = blockIdx.x * kRemapWarpsPerBlock + wid;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int orig_len = (int)(e - b);
  if (orig_len > 64) {
    if (lane == 0) {
      out_new_len[i] = -1;
      atomicExch(has_overflow, 1);
    }
    return;
  }
  if (orig_len <= 1) {
    if (lane == 0) out_new_len[i] = 0;
    return;
  }

  int* sb = sm_buf[wid];
  int m0 = -1, m1 = -1;
  if (lane < orig_len) {
    int v = owned_data[b + lane];
    if (v >= 0 && v < n) {
      int ev = dev_vtx_to_ext_bkt(v, v_lo, v_hi, loc, ghost_gid, n_ghost, ghost_bkt, ghost_bkt_num, ghost_shift);
      int mv = (ev >= 0) ? map_ext[ev] : -1;
      if (mv >= 0 && mv < n_new) m0 = mv;
    }
  }
  if (lane + 32 < orig_len) {
    int v = owned_data[b + lane + 32];
    if (v >= 0 && v < n) {
      int ev = dev_vtx_to_ext_bkt(v, v_lo, v_hi, loc, ghost_gid, n_ghost, ghost_bkt, ghost_bkt_num, ghost_shift);
      int mv = (ev >= 0) ? map_ext[ev] : -1;
      if (mv >= 0 && mv < n_new) m1 = mv;
    }
  }
  uint32_t vm0 = __ballot_sync(0xffffffffu, m0 >= 0);
  uint32_t vm1 = __ballot_sync(0xffffffffu, m1 >= 0);
  int k0 = __popc(vm0);
  int k1 = __popc(vm1);
  int k = k0 + k1;
  if (k <= 1) {
    if (lane == 0) out_new_len[i] = 0;
    return;
  }
  int P = (k <= 2) ? 2 : (k <= 4) ? 4 : (k <= 8) ? 8 : (k <= 16) ? 16 : (k <= 32) ? 32 : 64;
  if (lane < P) sb[lane] = INT_MAX;
  if (P == 64) sb[lane + 32] = INT_MAX;
  __syncwarp();
  if (m0 >= 0) sb[__popc(vm0 & ((1u << lane) - 1u))] = m0;
  if (m1 >= 0) sb[k0 + __popc(vm1 & ((1u << lane) - 1u))] = m1;
  __syncwarp();

  for (int ks = 2; ks <= P; ks <<= 1) {
    for (int js = ks >> 1; js > 0; js >>= 1) {
      for (int idx = lane; idx < P; idx += 32) {
        int ixj = idx ^ js;
        if (ixj > idx) {
          int a = sb[idx], bv = sb[ixj];
          bool asc = ((idx & ks) == 0);
          if ((asc && a > bv) || (!asc && a < bv)) {
            sb[idx] = bv;
            sb[ixj] = a;
          }
        }
      }
      __syncwarp();
    }
  }

  bool keep0 = (lane < k) && (lane == 0 || sb[lane] != sb[lane - 1]);
  bool keep1 = (lane + 32 < k) && (sb[lane + 32] != sb[lane + 31]);
  uint32_t km0 = __ballot_sync(0xffffffffu, keep0);
  uint32_t km1 = __ballot_sync(0xffffffffu, keep1);
  int u0 = __popc(km0);
  int u = u0 + __popc(km1);
  if (u <= 1) {
    if (lane == 0) out_new_len[i] = 0;
    return;
  }
  if (keep0) out_tmp_pins[b + __popc(km0 & ((1u << lane) - 1u))] = sb[lane];
  if (keep1) out_tmp_pins[b + u0 + __popc(km1 & ((1u << lane) - 1u))] = sb[lane + 32];
  if (lane == 0) out_new_len[i] = u;
}

__global__ void k_map_overflow_owned_pins(int64_t tot_pins, int n_owned, int n, int v_lo, int v_hi,
                                          int loc, const int* __restrict__ ghost_gid, int n_ghost,
                                          int n_new, const int* __restrict__ map_ext,
                                          const int64_t* __restrict__ owned_ptr,
                                          const int* __restrict__ owned_data,
                                          const int* __restrict__ new_len,
                                          uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  if (i < 0) return;
  if (new_len[i] >= 0) {
    out_keys[p] = kInvalidKey;
    return;
  }
  int v = owned_data[p];
  int m = -1;
  if (v >= 0 && v < n) {
    int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev >= 0) m = map_ext[ev];
  }
  // Key layout: (owned_net_idx << 32) | coarse_pin.
  out_keys[p] = (m >= 0 && m < n_new) ? pack_u64_pair((uint32_t)i, (uint32_t)m) : kInvalidKey;
}

__global__ void k_write_overflow_owned_runs(int64_t n_uniq, const uint64_t* __restrict__ uniq,
                                            const int64_t* __restrict__ owned_ptr,
                                            int* __restrict__ new_len,
                                            int* __restrict__ out_tmp_pins) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || uniq[pos] == kInvalidKey) return;
  uint32_t seg = unpack_u64_hi(uniq[pos]);
  if (pos > 0 && unpack_u64_hi(uniq[pos - 1]) == seg) return;
  int64_t end = pos + 1;
  while (end < n_uniq && uniq[end] != kInvalidKey && unpack_u64_hi(uniq[end]) == seg) ++end;
  int u = (int)(end - pos);
  if (u <= 1) {
    new_len[seg] = 0;
    return;
  }
  int64_t dst = owned_ptr[seg];
  for (int64_t k = pos; k < end; ++k) out_tmp_pins[dst + (k - pos)] = (int)unpack_u64_lo(uniq[k]);
  new_len[seg] = u;
}

__global__ void k_owned_mark_keep(int n_owned, const int* __restrict__ new_len,
                                  int* __restrict__ keep) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  keep[i] = (new_len[i] > 1) ? 1 : 0;
}

__global__ void k_compact_meta(int n_segs, const int* __restrict__ keep,
                               const int64_t* __restrict__ keep_slot_ptr,
                               const int* __restrict__ old_ids, const int* __restrict__ old_len,
                               int* __restrict__ out_ids, int* __restrict__ out_len,
                               int* __restrict__ out_src_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_segs || !keep[i]) return;
  int slot = (int)keep_slot_ptr[i];
  out_ids[slot] = old_ids[i];
  out_len[slot] = old_len[i];
  out_src_idx[slot] = i;
}

inline int bits_needed_u64(int64_t count) {
  if (count <= 1) return 1;
  uint64_t m = (uint64_t)(count - 1);
  int b = 0;
  while (m > 0) {
    ++b;
    m >>= 1;
  }
  return (b < 1) ? 1 : ((b > 32) ? 32 : b);
}

constexpr int64_t kContractTilePins = 4096;

__global__ void k_map_hub_pins(int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int n_new,
                               int v_bits, uint64_t invalid_key,
                               const int* __restrict__ map_loc, const int64_t* __restrict__ hub_ptr,
                               const int* __restrict__ hub_data, uint64_t* __restrict__ out_keys) {
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kContractTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kContractTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int fi_lo = sm_lo, fi_hi = sm_hi;
  if (fi_hi - fi_lo < 8) {
    for (int fi = fi_lo; fi <= fi_hi; ++fi) {
      int64_t eb = hub_ptr[fi], ee = hub_ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int v = hub_data[p];
        int m = (v >= v_lo && v < v_hi) ? map_loc[v - v_lo] : -1;
        out_keys[p] = (m >= 0 && m < n_new) ? (((uint64_t)(uint32_t)fi << v_bits) | (uint64_t)(uint32_t)m)
                                            : invalid_key;
      }
    }
  } else {
    for (int fi = fi_lo + wid; fi <= fi_hi; fi += nwarps) {
      int64_t eb = hub_ptr[fi], ee = hub_ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int v = hub_data[p];
        int m = (v >= v_lo && v < v_hi) ? map_loc[v - v_lo] : -1;
        out_keys[p] = (m >= 0 && m < n_new) ? (((uint64_t)(uint32_t)fi << v_bits) | (uint64_t)(uint32_t)m)
                                            : invalid_key;
      }
    }
  }
}

__global__ void k_extract_hub_frag_pins(int64_t n_valid, int n_hubs, int v_bits, uint64_t v_mask,
                                        const uint64_t* __restrict__ uniq,
                                        int* __restrict__ frag_deg, int* __restrict__ out_pins) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = -1;
  if (i < n_valid) {
    uint64_t kv = uniq[i];
    uint32_t f = (uint32_t)(kv >> v_bits);
    out_pins[i] = (int)(uint32_t)(kv & v_mask);
    if ((int)f < n_hubs) fi = (int)f;
  }
  uint32_t peers = __match_any_sync(0xffffffffu, fi);
  int lane = threadIdx.x & 31;
  if (fi >= 0 && lane == (__ffs((int)peers) - 1)) {
    atomicAdd(&frag_deg[fi], __popc(peers));
  }
}

__global__ void k_hub_asm_count_nosmem(int64_t tot_pins, int n_hubs, int rank, int nranks,
                                       const int64_t* __restrict__ hub_ptr,
                                       const int* __restrict__ hub_owner,
                                       int64_t* __restrict__ send_cnt,
                                       int64_t* __restrict__ loc_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int dest = hub_owner[fi];
  if (dest == rank)
    atomicAdd(reinterpret_cast<unsigned long long*>(loc_cnt), 1ULL);
  else if (dest >= 0 && dest < nranks)
    atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dest]), 2ULL);
}

__global__ void k_hub_asm_pack_nosmem(int64_t tot_pins, int n_hubs, int rank, int nranks,
                                      const int* __restrict__ hub_ids,
                                      const int64_t* __restrict__ hub_ptr,
                                      const int* __restrict__ hub_data,
                                      const int* __restrict__ hub_owner,
                                      int64_t* __restrict__ loc_cur,
                                      uint64_t* __restrict__ loc_keys,
                                      int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int e = hub_ids[fi];
  int pin = hub_data[p];
  int dest = hub_owner[fi];
  if (dest == rank) {
    int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(loc_cur), 1ULL);
    // Key layout: (global_net_id << 32) | coarse_pin.
    loc_keys[pos] = pack_u64_pair((uint32_t)e, (uint32_t)pin);
  } else if (dest >= 0 && dest < nranks) {
    int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[dest]), 2ULL);
    send_buf[pos] = e;
    send_buf[pos + 1] = pin;
  }
}

__global__ void k_hub_asm_count(int64_t tot_pins, int n_hubs, int rank, int nranks,
                                const int64_t* __restrict__ hub_ptr,
                                const int* __restrict__ hub_owner, int64_t* __restrict__ send_cnt,
                                int64_t* __restrict__ loc_cnt) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r <= nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi >= 0) {
    int dest = hub_owner[fi];
    if (dest == rank)
      atomicAdd(&sm[nranks], 1);
    else if (dest >= 0 && dest < nranks)
      atomicAdd(&sm[dest], 2);
  }
  __syncthreads();
  dev_cta_flush_counts(nranks, sm, send_cnt, loc_cnt);
}

__global__ void k_hub_asm_pack(int64_t tot_pins, int n_hubs, int rank, int nranks,
                               const int* __restrict__ hub_ids, const int64_t* __restrict__ hub_ptr,
                               const int* __restrict__ hub_data, const int* __restrict__ hub_owner,
                               int64_t* __restrict__ loc_cur, uint64_t* __restrict__ loc_keys,
                               int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int64_t sm_i64[];
  int tid = threadIdx.x;
  int64_t* sm_base = sm_i64;
  int* sm_cnt = (int*)(sm_base + (nranks + 1));
  for (int r = tid; r <= nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  int dest = -1, e = -1, pin = -1, off = 0;
  if (fi >= 0) {
    e = hub_ids[fi];
    pin = hub_data[p];
    dest = hub_owner[fi];
    if (dest == rank) {
      off = atomicAdd(&sm_cnt[nranks], 1);
    } else if (dest >= 0 && dest < nranks) {
      off = atomicAdd(&sm_cnt[dest], 2);
    }
  }
  __syncthreads();
  dev_cta_reserve_bases(nranks, sm_cnt, sm_base, send_cur, loc_cur);

  if (dest == rank) {
    loc_keys[sm_base[nranks] + (int64_t)off] = pack_u64_pair((uint32_t)e, (uint32_t)pin);
  } else if (dest >= 0 && dest < nranks) {
    int64_t pos = sm_base[dest] + (int64_t)off;
    send_buf[pos] = e;
    send_buf[pos + 1] = pin;
  }
}

// Pack received (net_id, pin) pairs into (net_id << 32) | pin keys for sort-unique deduplication.
__global__ void k_unpack_epin_keys(int64_t n_pairs, const int* __restrict__ recv_buf,
                                   uint64_t* __restrict__ out_keys) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  out_keys[i] = pack_u64_pair((uint32_t)recv_buf[i * 2], (uint32_t)recv_buf[i * 2 + 1]);
}

__global__ void k_pack_epin_6b(int64_t n_pairs, const int* __restrict__ in_i32_2,
                               uint8_t* __restrict__ out_6b) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  uint32_t e = (uint32_t)in_i32_2[i * 2 + 0];
  uint16_t v = (uint16_t)in_i32_2[i * 2 + 1];
  uint8_t* p = out_6b + i * 6;
  p[0] = (uint8_t)(e & 0xffu);
  p[1] = (uint8_t)((e >> 8) & 0xffu);
  p[2] = (uint8_t)((e >> 16) & 0xffu);
  p[3] = (uint8_t)((e >> 24) & 0xffu);
  p[4] = (uint8_t)(v & 0xffu);
  p[5] = (uint8_t)((v >> 8) & 0xffu);
}

__global__ void k_unpack_epin_6b(int64_t n_pairs, const uint8_t* __restrict__ in_6b,
                                 int* __restrict__ out_i32_2) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  const uint8_t* p = in_6b + i * 6;
  uint32_t e = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24);
  uint16_t v = (uint16_t)p[4] | ((uint16_t)p[5] << 8);
  out_i32_2[i * 2 + 0] = (int)e;
  out_i32_2[i * 2 + 1] = (int)v;
}

__global__ void k_unpack_epin_keys_shifted(int64_t n_pairs, int v_base, int v_bits,
                                           const int* __restrict__ recv_buf,
                                           uint64_t* __restrict__ out_keys) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  uint32_t e = (uint32_t)recv_buf[i * 2];
  uint32_t lv = (uint32_t)(recv_buf[i * 2 + 1] - v_base);
  out_keys[i] = ((uint64_t)e << v_bits) | (uint64_t)lv;
}

__global__ void k_repack_shifted_to_pair32(int64_t n, int v_base, int v_bits, uint64_t v_mask,
                                           uint64_t* __restrict__ keys) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t k = keys[i];
  uint32_t e = (uint32_t)(k >> v_bits);
  uint32_t v = (uint32_t)(k & v_mask) + (uint32_t)v_base;
  keys[i] = pack_u64_pair(e, v);
}

// Pack (net_id, weight) pairs into (net_id << 32) | weight.
__global__ void k_pack_hub_ew_pairs(int n, const int* __restrict__ order,
                                    const int* __restrict__ hub_ids, const int* __restrict__ hub_w,
                                    int64_t* __restrict__ out_ew) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int idx = order[k];
  int e = hub_ids[idx];
  int w = hub_w ? hub_w[idx] : 1;
  out_ew[k] = (int64_t)pack_u64_pair((uint32_t)e, (uint32_t)w);
}

__global__ void k_asm_classify_from_bounds(int64_t n_uniq, int hub_cap, bool fanout,
                                           const int* __restrict__ is_start,
                                           const int64_t* __restrict__ start_slot,
                                           const int64_t* __restrict__ run_end,
                                           int* __restrict__ unsh_flag, int* __restrict__ sh_flag,
                                           int* __restrict__ run_sz_arr) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq) return;
  if (!is_start[pos]) {
    unsh_flag[pos] = 0;
    sh_flag[pos] = 0;
    return;
  }
  int64_t end = run_end[start_slot[pos]];
  int sz = (int)(end - pos);
  bool shard = fanout && (sz > hub_cap);
  run_sz_arr[pos] = sz;
  unsh_flag[pos] = (!shard && sz > 1) ? 1 : 0;
  sh_flag[pos] = (shard && sz > 1) ? 1 : 0;
}

bool classify_asm_runs_gpu(cudaStream_t st, int64_t n_uniq, int hub_cap, bool fanout,
                           const uint64_t* d_uniq, int* d_unsh_flag, int* d_sh_flag,
                           int* d_run_sz) {
  if (n_uniq <= 0) return true;
  ScratchBuf<int> d_is_start;
  ScratchBuf<int64_t> d_start_slot, d_run_end;
  int64_t n_runs = 0;
  if (!build_u64_hi32_run_bounds(st, n_uniq, d_uniq, &d_is_start, &d_start_slot, &d_run_end,
                                 &n_runs)) {
    return false;
  }
  k_asm_classify_from_bounds<<<grid_for(n_uniq), kBlockSize, 0, st>>>(
      n_uniq, hub_cap, fanout, d_is_start.ptr, d_start_slot.ptr, d_run_end.ptr, d_unsh_flag,
      d_sh_flag, d_run_sz);
  return cudaGetLastError() == cudaSuccess;
}

__global__ void k_emit_unsharded_meta(int64_t n_uniq, const int* __restrict__ unsh_flag,
                                      const int64_t* __restrict__ unsh_slot_ptr,
                                      const uint64_t* __restrict__ uniq,
                                      const int* __restrict__ run_sz_arr, bool unit_net_w,
                                      int n_w_pairs, const uint64_t* __restrict__ w_pairs,
                                      int* __restrict__ unsh_ids, int* __restrict__ unsh_len,
                                      int64_t* __restrict__ unsh_src_start,
                                      int* __restrict__ unsh_w) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || !unsh_flag[pos]) return;
  int slot = (int)unsh_slot_ptr[pos];
  uint32_t e = unpack_u64_hi(uniq[pos]);
  unsh_ids[slot] = (int)e;
  unsh_len[slot] = run_sz_arr[pos];
  unsh_src_start[slot] = pos;
  if (!unit_net_w && unsh_w) {
    unsh_w[slot] = dev_lookup_u64_hi32(w_pairs, n_w_pairs, e, 1);
  }
}

__global__ void k_pack_unsharded_pins(int64_t tot_pins, int n_unsh,
                                      const int64_t* __restrict__ unsh_ptr,
                                      const int64_t* __restrict__ src_start,
                                      const uint64_t* __restrict__ uniq,
                                      int* __restrict__ out_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int j = dev_block_find_seg(unsh_ptr, n_unsh, tot_pins, p);
  if (j < 0) return;
  int64_t off = p - unsh_ptr[j];
  out_pins[p] = (int)unpack_u64_lo(uniq[src_start[j] + off]);
}

__global__ void k_reshard_count_pins_nosmem(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                            const int* __restrict__ v0_new,
                                            const int64_t* __restrict__ sh_ptr,
                                            const int64_t* __restrict__ sh_src_start,
                                            const uint64_t* __restrict__ asm_uniq,
                                            int64_t* __restrict__ send_cnt,
                                            uint64_t* __restrict__ dst_s_pairs) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  if (s < 0) return;
  int64_t off = p - sh_ptr[s];
  int v = (int)unpack_u64_lo(asm_uniq[sh_src_start[s] + off]);
  if (v >= 0 && v < n_new) {
    int dst = dev_block_owner(v, nranks, v0_new);
    if (dst >= 0 && dst < nranks) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dst]), 2ULL);
      // Key layout: (dest_rank << 32) | sh_net_idx.
      dst_s_pairs[p] = pack_u64_pair((uint32_t)dst, (uint32_t)s);
      return;
    }
  }
  dst_s_pairs[p] = kInvalidKey;
}

__global__ void k_reshard_pack_pins_nosmem(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                           const int* __restrict__ v0_new,
                                           const int64_t* __restrict__ sh_ptr,
                                           const int64_t* __restrict__ sh_src_start,
                                           const uint64_t* __restrict__ asm_uniq,
                                           int64_t* __restrict__ send_cur,
                                           int* __restrict__ send_buf) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  if (s < 0) return;
  int64_t off = p - sh_ptr[s];
  uint64_t kv = asm_uniq[sh_src_start[s] + off];
  int e = (int)unpack_u64_hi(kv);
  int v = (int)unpack_u64_lo(kv);
  if (v >= 0 && v < n_new) {
    int d = dev_block_owner(v, nranks, v0_new);
    if (d >= 0 && d < nranks) {
      int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[d]), 2ULL);
      send_buf[pos] = e;
      send_buf[pos + 1] = v;
    }
  }
}

__global__ void k_reshard_count_pins(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                     const int* __restrict__ v0_new,
                                     const int64_t* __restrict__ sh_ptr,
                                     const int64_t* __restrict__ sh_src_start,
                                     const uint64_t* __restrict__ asm_uniq,
                                     int64_t* __restrict__ send_cnt,
                                     uint64_t* __restrict__ dst_s_pairs) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  if (s >= 0) {
    int64_t off = p - sh_ptr[s];
    int v = (int)unpack_u64_lo(asm_uniq[sh_src_start[s] + off]);
    if (v >= 0 && v < n_new) {
      int dst = dev_block_owner(v, nranks, v0_new);
      if (dst >= 0 && dst < nranks) {
        atomicAdd(&sm[dst], 2);
        dst_s_pairs[p] = pack_u64_pair((uint32_t)dst, (uint32_t)s);
      } else {
        dst_s_pairs[p] = kInvalidKey;
      }
    } else {
      dst_s_pairs[p] = kInvalidKey;
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm[r];
    if (c > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[r]), (unsigned long long)c);
    }
  }
}

__global__ void k_reshard_pack_pins(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                    const int* __restrict__ v0_new,
                                    const int64_t* __restrict__ sh_ptr,
                                    const int64_t* __restrict__ sh_src_start,
                                    const uint64_t* __restrict__ asm_uniq,
                                    int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int64_t sm_i64[];
  int tid = threadIdx.x;
  int64_t* sm_base = sm_i64;
  int* sm_cnt = (int*)(sm_base + nranks);
  for (int r = tid; r < nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  int dst = -1, e = -1, v = -1, l_off = 0;
  if (s >= 0) {
    int64_t off = p - sh_ptr[s];
    uint64_t kv = asm_uniq[sh_src_start[s] + off];
    e = (int)unpack_u64_hi(kv);
    v = (int)unpack_u64_lo(kv);
    if (v >= 0 && v < n_new) {
      int d = dev_block_owner(v, nranks, v0_new);
      if (d >= 0 && d < nranks) {
        dst = d;
        l_off = atomicAdd(&sm_cnt[d], 2);
      }
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[r]),
                                              (unsigned long long)c)
                         : 0LL;
  }
  __syncthreads();
  if (dst >= 0) {
    int64_t pos = sm_base[dst] + (int64_t)l_off;
    send_buf[pos] = e;
    send_buf[pos + 1] = v;
  }
}

__global__ void k_pack_reshard_meta(int n, int rank, const int* __restrict__ s_idx,
                                    const int* __restrict__ sh_ids, const int* __restrict__ sh_sz,
                                    bool unit_net_w, const int* __restrict__ sh_w,
                                    int* __restrict__ out_meta) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int s = s_idx[k];
  out_meta[k * 4 + 0] = sh_ids[s];
  out_meta[k * 4 + 1] = sh_sz[s];
  out_meta[k * 4 + 2] = rank;
  out_meta[k * 4 + 3] = (unit_net_w || !sh_w) ? 1 : sh_w[s];
}

__global__ void k_scatter_reshard_meta(int n, int n_hubs, const int* __restrict__ hub_ids,
                                       const int* __restrict__ recv_meta, bool unit_net_w,
                                       int* __restrict__ hub_size, int* __restrict__ hub_owner,
                                       int* __restrict__ hub_w) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int e = recv_meta[k * 4 + 0];
  int pos = dev_lower_bound_i32(hub_ids, n_hubs, e);
  if (pos < n_hubs && hub_ids[pos] == e) {
    hub_size[pos] = recv_meta[k * 4 + 1];
    hub_owner[pos] = recv_meta[k * 4 + 2];
    if (!unit_net_w && hub_w) hub_w[pos] = recv_meta[k * 4 + 3];
  }
}

__global__ void k_pack_src_meta(int n, const int64_t* __restrict__ ptr, const int* __restrict__ ids,
                               const int* __restrict__ owner, const int* __restrict__ w, int has_w,
                               uint64_t* __restrict__ own_out, uint64_t* __restrict__ w_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (ptr[i + 1] == ptr[i]) {
    own_out[i] = kInvalidKey;
    if (has_w && w_out) w_out[i] = kInvalidKey;
    return;
  }
  // Key layouts: (net_id << 32) | hub_owner and (net_id << 32) | net_weight.
  own_out[i] = pack_u64_pair((uint32_t)ids[i], (uint32_t)owner[i]);
  if (has_w && w_out) {
    int ww = w ? w[i] : 1;
    w_out[i] = pack_u64_pair((uint32_t)ids[i], (uint32_t)ww);
  }
}

__global__ void k_frag_count_owner_nosmem(int64_t tot_pins, int n_hubs, int n_new, int nranks,
                                          const int* __restrict__ v0,
                                          const int64_t* __restrict__ ptr,
                                          const int* __restrict__ data,
                                          int64_t* __restrict__ send_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int v = data[p];
  if (v >= 0 && v < n_new) {
    int dst = dev_block_owner(v, nranks, v0);
    if (dst >= 0 && dst < nranks) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dst]), 2ULL);
    }
  }
}

__global__ void k_frag_pack_owner_nosmem(int64_t tot_pins, int n_hubs, int n_new, int nranks,
                                         const int* __restrict__ v0, const int* __restrict__ ids,
                                         const int64_t* __restrict__ ptr,
                                         const int* __restrict__ data,
                                         int64_t* __restrict__ send_cur,
                                         int* __restrict__ send_buf) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int v = data[p];
  if (v >= 0 && v < n_new) {
    int d = dev_block_owner(v, nranks, v0);
    if (d >= 0 && d < nranks) {
      int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[d]), 2ULL);
      send_buf[pos] = ids[fi];
      send_buf[pos + 1] = v;
    }
  }
}

__global__ void k_frag_count_owner(int64_t tot_pins, int n_hubs, int n_new, int nranks,
                                   const int* __restrict__ v0, const int64_t* __restrict__ ptr,
                                   const int* __restrict__ data, int64_t* __restrict__ send_cnt) {
  (void)ptr;
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();
  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int dst = -1;
  if (n_hubs > 0 && p < tot_pins) {
    int v = data[p];
    if (v >= 0 && v < n_new) {
      int d = dev_block_owner(v, nranks, v0);
      if (d >= 0 && d < nranks) dst = d;
    }
  }
  uint32_t peers = __match_any_sync(0xffffffffu, dst);
  int lane = tid & 31;
  if (dst >= 0 && lane == (__ffs((int)peers) - 1)) {
    atomicAdd(&sm[dst], 2 * __popc(peers));
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm[r];
    if (c > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[r]), (unsigned long long)c);
    }
  }
}

constexpr int64_t kPackOwnerTilePins = 1024;

__global__ void k_frag_pack_owner(int64_t tot_pins, int n_hubs, int n_new, int nranks,
                                  const int* __restrict__ v0, const int* __restrict__ ids,
                                  const int64_t* __restrict__ ptr, const int* __restrict__ data,
                                  int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int64_t sm_i64[];
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kPackOwnerTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kPackOwnerTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  int64_t* sm_base = sm_i64;
  int* sm_cnt = (int*)(sm_base + nranks);
  for (int r = tid; r < nranks; r += blockDim.x) sm_cnt[r] = 0;
  if (tid == 0) sm_lo = dev_upper_bound_seg(ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int fi_lo = sm_lo, fi_hi = sm_hi;

  int64_t p_hi_al = p_lo + (((p_hi - p_lo) + 31) & ~31LL);
  for (int64_t p = p_lo + tid; p < p_hi_al; p += blockDim.x) {
    int dst = -1;
    if (p < p_hi) {
      int v = data[p];
      if (v >= 0 && v < n_new) {
        int d = dev_block_owner(v, nranks, v0);
        if (d >= 0 && d < nranks) dst = d;
      }
    }
    uint32_t peers = __match_any_sync(0xffffffffu, dst);
    if (dst >= 0 && lane == (__ffs((int)peers) - 1)) {
      atomicAdd(&sm_cnt[dst], 2 * __popc(peers));
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[r]),
                                              (unsigned long long)c)
                         : 0LL;
    sm_cnt[r] = 0;
  }
  __syncthreads();

  if (fi_hi - fi_lo < 8) {
    for (int fi = fi_lo; fi <= fi_hi; ++fi) {
      int64_t eb = ptr[fi], ee = ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      int e = ids[fi];
      int64_t ee_al = eb + (((ee - eb) + 31) & ~31LL);
      for (int64_t p = eb + tid; p < ee_al; p += blockDim.x) {
        int dst = -1, v = -1;
        if (p < ee) {
          v = data[p];
          if (v >= 0 && v < n_new) {
            int d = dev_block_owner(v, nranks, v0);
            if (d >= 0 && d < nranks) dst = d;
          }
        }
        uint32_t peers = __match_any_sync(0xffffffffu, dst);
        int leader = __ffs((int)peers) - 1;
        int w_base = 0;
        if (dst >= 0 && lane == leader) w_base = atomicAdd(&sm_cnt[dst], 2 * __popc(peers));
        w_base = __shfl_sync(0xffffffffu, w_base, leader);
        if (dst >= 0) {
          int64_t pos = sm_base[dst] + (int64_t)(w_base + 2 * __popc(peers & ((1u << lane) - 1u)));
          send_buf[pos] = e;
          send_buf[pos + 1] = v;
        }
      }
    }
  } else {
    for (int fi = fi_lo + wid; fi <= fi_hi; fi += nwarps) {
      int64_t eb = ptr[fi], ee = ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      int e = ids[fi];
      int64_t ee_al = eb + (((ee - eb) + 31) & ~31LL);
      for (int64_t p = eb + lane; p < ee_al; p += 32) {
        int dst = -1, v = -1;
        if (p < ee) {
          v = data[p];
          if (v >= 0 && v < n_new) {
            int d = dev_block_owner(v, nranks, v0);
            if (d >= 0 && d < nranks) dst = d;
          }
        }
        uint32_t peers = __match_any_sync(0xffffffffu, dst);
        int leader = __ffs((int)peers) - 1;
        int w_base = 0;
        if (dst >= 0 && lane == leader) w_base = atomicAdd(&sm_cnt[dst], 2 * __popc(peers));
        w_base = __shfl_sync(0xffffffffu, w_base, leader);
        if (dst >= 0) {
          int64_t pos = sm_base[dst] + (int64_t)(w_base + 2 * __popc(peers & ((1u << lane) - 1u)));
          send_buf[pos] = e;
          send_buf[pos + 1] = v;
        }
      }
    }
  }
}

// Key layout: (net_id << 32) | fragment_len.
__global__ void k_pack_run_len(int n, const int* __restrict__ ids, const int64_t* __restrict__ ptr,
                               uint64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t len = ptr[i + 1] - ptr[i];
  if (len < 0) len = 0;
  if (len > 0x7fffffffLL) len = 0x7fffffffLL;
  out[i] = pack_u64_pair((uint32_t)ids[i], (uint32_t)len);
}

__global__ void k_split_id_len(int n, const uint64_t* __restrict__ packed,
                               uint64_t* __restrict__ ids, int* __restrict__ lens) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t key = packed[i];
  ids[i] = (uint64_t)unpack_u64_hi(key);
  lens[i] = (int)unpack_u64_lo(key);
}

__global__ void k_sum_sorted_id_len(int n, const uint64_t* __restrict__ ids,
                                    const int* __restrict__ lens, int* __restrict__ is_start,
                                    uint64_t* __restrict__ summed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t id = (uint32_t)ids[i];
  if (i > 0 && (uint32_t)ids[i - 1] == id) {
    is_start[i] = 0;
    return;
  }
  is_start[i] = 1;
  int64_t sum = 0;
  for (int j = i; j < n && (uint32_t)ids[j] == id; ++j) sum += lens[j];
  if (sum < 0) sum = 0;
  if (sum > 0x7fffffffLL) sum = 0x7fffffffLL;
  summed[i] = pack_u64_pair(id, (uint32_t)sum);
}

__global__ void k_compact_u64(int n, const int* __restrict__ is_start,
                              const int64_t* __restrict__ slot, const uint64_t* __restrict__ src,
                              uint64_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || !is_start[i]) return;
  dst[slot[i]] = src[i];
}

__global__ void k_u64_hi32_mod_p(int n, int nranks, const uint64_t* __restrict__ in,
                                 int* __restrict__ out_coord) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out_coord[i] = (int)(unpack_u64_hi(in[i]) % (uint32_t)nranks);
}

__global__ void k_i32_mod_p(int n, int nranks, const int* __restrict__ in,
                            int* __restrict__ out_coord) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out_coord[i] = (int)((uint32_t)in[i] % (uint32_t)nranks);
}

__global__ void k_gather_u64_to_i64(int n, const int* __restrict__ ord,
                                    const uint64_t* __restrict__ src, int64_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = (int64_t)src[ord[i]];
}

__global__ void k_pack_ordered_run_len(int n, const int* __restrict__ ord,
                                       const int* __restrict__ ids, const int64_t* __restrict__ ptr,
                                       int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int idx = ord[i];
  int64_t len = ptr[idx + 1] - ptr[idx];
  if (len < 0) len = 0;
  if (len > 0x7fffffffLL) len = 0x7fffffffLL;
  out[i] = (int64_t)pack_u64_pair((uint32_t)ids[idx], (uint32_t)len);
}

__global__ void k_coord_answer_hub_queries(int n, const int64_t* __restrict__ q_recv,
                                           const uint64_t* __restrict__ sz_pairs, int n_sz,
                                           const uint64_t* __restrict__ own_pairs, int n_own,
                                           bool unit, const uint64_t* __restrict__ w_pairs, int n_w,
                                           int64_t* __restrict__ rep_send,
                                           int* __restrict__ w_rep_send) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t e = unpack_u64_hi((uint64_t)q_recv[i]);
  int sz = dev_lookup_u64_hi32(sz_pairs, n_sz, e, 0);
  int ow = dev_lookup_u64_hi32(own_pairs, n_own, e, -1);
  // Reply layout: (global_hub_size << 32) | hub_owner.
  rep_send[i] = (int64_t)pack_u64_pair((uint32_t)sz, (uint32_t)ow);
  if (!unit && w_rep_send) {
    w_rep_send[i] = dev_lookup_u64_hi32(w_pairs, n_w, e, 1);
  }
}

__global__ void k_unpack_hub_query_reply(int n, const int* __restrict__ ord,
                                         const int64_t* __restrict__ rep_recv,
                                         const int* __restrict__ w_rep_recv, bool unit,
                                         int* __restrict__ gsz, int* __restrict__ owner,
                                         int* __restrict__ loc_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int idx = ord[i];
  uint64_t v = (uint64_t)rep_recv[i];
  gsz[idx] = (int)unpack_u64_hi(v);
  owner[idx] = (int)unpack_u64_lo(v);
  if (!unit && loc_w && w_rep_recv) loc_w[idx] = w_rep_recv[i];
}

__global__ void k_coord_lookup_i32(int n, const int* __restrict__ q_ids,
                                   const uint64_t* __restrict__ pairs, int n_pairs, int fallback,
                                   int* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out_vals[i] = dev_lookup_u64_hi32(pairs, n_pairs, (uint32_t)q_ids[i], fallback);
}

__global__ void k_direct_classify_resolved(int n, int hub_cap, int nranks,
                                           const int64_t* __restrict__ ptr,
                                           const int* __restrict__ gsz,
                                           const int* __restrict__ owner, int* __restrict__ keep,
                                           int* __restrict__ unsh) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int sz = gsz[i];
  int ow = owner[i];
  int local = (int)(ptr[i + 1] - ptr[i]);
  bool alive = (sz > 1 && local > 0 && ow >= 0 && ow < nranks);
  bool shard = sz > hub_cap;
  keep[i] = (shard && alive) ? 1 : 0;
  unsh[i] = (!shard && alive) ? 1 : 0;
}

__global__ void k_emit_kept_hubs_resolved(int n, const int* __restrict__ keep,
                                          const int64_t* __restrict__ slot,
                                          const int* __restrict__ ids,
                                          const int64_t* __restrict__ ptr,
                                          const int* __restrict__ gsz,
                                          const int* __restrict__ owner, bool unit,
                                          const int* __restrict__ loc_w, int* __restrict__ out_ids,
                                          int* __restrict__ out_sz, int* __restrict__ out_owner,
                                          int* __restrict__ out_len, int64_t* __restrict__ out_src,
                                          int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || !keep[i]) return;
  int s = (int)slot[i];
  out_ids[s] = ids[i];
  out_sz[s] = gsz[i];
  out_owner[s] = owner[i];
  out_len[s] = (int)(ptr[i + 1] - ptr[i]);
  out_src[s] = ptr[i];
  if (!unit && out_w && loc_w) out_w[s] = loc_w[i];
}

__global__ void k_direct_classify(int n, int hub_cap, int nranks, const int* __restrict__ ids,
                                  const int64_t* __restrict__ ptr,
                                  const uint64_t* __restrict__ sz_pairs, int n_sz,
                                  const uint64_t* __restrict__ own_pairs, int n_own,
                                  int* __restrict__ keep, int* __restrict__ unsh,
                                  int* __restrict__ gsz, int* __restrict__ owner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int e = ids[i];
  int sz = dev_lookup_u64_hi32(sz_pairs, n_sz, (uint32_t)e, 0);
  int ow = dev_lookup_u64_hi32(own_pairs, n_own, (uint32_t)e, -1);
  int local = (int)(ptr[i + 1] - ptr[i]);
  gsz[i] = sz;
  owner[i] = ow;
  bool alive = (sz > 1 && local > 0 && ow >= 0 && ow < nranks);
  bool shard = sz > hub_cap;
  keep[i] = (shard && alive) ? 1 : 0;
  unsh[i] = (!shard && alive) ? 1 : 0;
}

__global__ void k_copy_span_pins(int64_t tot, int n, const int64_t* __restrict__ dst_ptr,
                                 const int64_t* __restrict__ src_begin, const int* __restrict__ src,
                                 int* __restrict__ out) {
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kContractTilePins;
  if (p_lo >= tot || n <= 0) return;
  int64_t p_hi = p_lo + kContractTilePins;
  if (p_hi > tot) p_hi = tot;
  if (tid == 0) sm_lo = dev_upper_bound_seg(dst_ptr, n, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(dst_ptr, n, p_hi - 1);
  __syncthreads();
  int j_lo = sm_lo, j_hi = sm_hi;
  if (j_hi - j_lo < 8) {
    for (int j = j_lo; j <= j_hi; ++j) {
      int64_t db = dst_ptr[j], de = dst_ptr[j + 1];
      int64_t eb = (db < p_lo) ? p_lo : db;
      int64_t ee = (de > p_hi) ? p_hi : de;
      int64_t sb = src_begin[j] - db;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) out[p] = src[sb + p];
    }
  } else {
    for (int j = j_lo + wid; j <= j_hi; j += nwarps) {
      int64_t db = dst_ptr[j], de = dst_ptr[j + 1];
      int64_t eb = (db < p_lo) ? p_lo : db;
      int64_t ee = (de > p_hi) ? p_hi : de;
      if (eb >= ee) continue;
      int64_t sb = src_begin[j] - db;
      for (int64_t p = eb + lane; p < ee; p += 32) out[p] = src[sb + p];
    }
  }
}



__global__ void k_unsh_pack_owner_nosmem(int64_t tot_pins, int n_hubs, int nranks,
                                         const int* __restrict__ ids,
                                         const int64_t* __restrict__ ptr,
                                         const int* __restrict__ data,
                                         const int* __restrict__ unsh,
                                         const int* __restrict__ owner,
                                         int64_t* __restrict__ send_cur,
                                         int* __restrict__ send_buf) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(ptr, n_hubs, tot_pins, p);
  if (fi >= 0 && unsh[fi]) {
    int d = owner[fi];
    if (d >= 0 && d < nranks) {
      int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[d]), 2ULL);
      send_buf[pos] = ids[fi];
      send_buf[pos + 1] = data[p];
    }
  }
}

__global__ void k_unsh_count_owner(int n_hubs, int nranks, const int64_t* __restrict__ ptr,
                                   const int* __restrict__ unsh, const int* __restrict__ owner,
                                   int64_t* __restrict__ send_cnt) {
  extern __shared__ unsigned long long sm64[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm64[r] = 0ULL;
  __syncthreads();
  int fi = blockIdx.x * blockDim.x + tid;
  if (fi < n_hubs && unsh[fi]) {
    int dst = owner[fi];
    int64_t len = ptr[fi + 1] - ptr[fi];
    if (dst >= 0 && dst < nranks && len > 0) {
      atomicAdd(&sm64[dst], (unsigned long long)(len * 2LL));
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    unsigned long long c = sm64[r];
    if (c > 0ULL) atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[r]), c);
  }
}

__global__ void k_unsh_count_owner_by_hub_nosmem(int n_hubs, int nranks,
                                                 const int64_t* __restrict__ ptr,
                                                 const int* __restrict__ unsh,
                                                 const int* __restrict__ owner,
                                                 int64_t* __restrict__ send_cnt) {
  int fi = blockIdx.x * blockDim.x + threadIdx.x;
  if (fi < n_hubs && unsh[fi]) {
    int dst = owner[fi];
    int64_t len = ptr[fi + 1] - ptr[fi];
    if (dst >= 0 && dst < nranks && len > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dst]),
                (unsigned long long)(len * 2LL));
    }
  }
}

__global__ void k_unsh_pack_owner(int64_t tot_pins, int n_hubs, int nranks,
                                  const int* __restrict__ ids, const int64_t* __restrict__ ptr,
                                  const int* __restrict__ data, const int* __restrict__ unsh,
                                  const int* __restrict__ owner, int64_t* __restrict__ send_cur,
                                  int* __restrict__ send_buf) {
  extern __shared__ int64_t sm_i64[];
  __shared__ int sm_lo, sm_hi, sm_hub_off;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kPackOwnerTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kPackOwnerTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  int64_t* sm_base = sm_i64;
  int* sm_cnt = (int*)(sm_base + nranks);
  for (int r = tid; r < nranks; r += blockDim.x) sm_cnt[r] = 0;
  if (tid == 0) sm_lo = dev_upper_bound_seg(ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int fi_lo = sm_lo, fi_hi = sm_hi;

  for (int fi = fi_lo + tid; fi <= fi_hi; fi += blockDim.x) {
    if (!unsh[fi]) continue;
    int d = owner[fi];
    if (d < 0 || d >= nranks) continue;
    int64_t eb = ptr[fi], ee = ptr[fi + 1];
    if (eb < p_lo) eb = p_lo;
    if (ee > p_hi) ee = p_hi;
    if (ee > eb) atomicAdd(&sm_cnt[d], (int)(2LL * (ee - eb)));
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[r]),
                                              (unsigned long long)c)
                         : 0LL;
    sm_cnt[r] = 0;
  }
  __syncthreads();

  if (fi_hi - fi_lo < 8) {
    for (int fi = fi_lo; fi <= fi_hi; ++fi) {
      if (!unsh[fi]) continue;
      int d = owner[fi];
      if (d < 0 || d >= nranks) continue;
      int64_t eb = ptr[fi], ee = ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      if (tid == 0) sm_hub_off = atomicAdd(&sm_cnt[d], (int)(2LL * (ee - eb)));
      __syncthreads();
      int64_t base = sm_base[d] + (int64_t)sm_hub_off;
      int e = ids[fi];
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int64_t pos = base + 2LL * (p - eb);
        send_buf[pos] = e;
        send_buf[pos + 1] = data[p];
      }
      __syncthreads();
    }
  } else {
    for (int fi = fi_lo + wid; fi <= fi_hi; fi += nwarps) {
      if (!unsh[fi]) continue;
      int d = owner[fi];
      if (d < 0 || d >= nranks) continue;
      int64_t eb = ptr[fi], ee = ptr[fi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      if (eb >= ee) continue;
      int off = 0;
      if (lane == 0) off = atomicAdd(&sm_cnt[d], (int)(2LL * (ee - eb)));
      off = __shfl_sync(0xffffffffu, off, 0);
      int64_t base = sm_base[d] + (int64_t)off;
      int e = ids[fi];
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int64_t pos = base + 2LL * (p - eb);
        send_buf[pos] = e;
        send_buf[pos + 1] = data[p];
      }
    }
  }
}

bool sum_gathered_id_lens(cudaStream_t st, ScratchBuf<uint64_t>* packed, ScratchBuf<uint64_t>* out,
                          int* out_n) {
  *out_n = 0;
  int64_t n64 = packed ? (int64_t)packed->len : 0;
  if (n64 <= 0) {
    out->reset();
    if (packed) packed->reset();
    return true;
  }
  if (n64 > std::numeric_limits<int>::max()) return false;
  int n = (int)n64;
  ScratchBuf<uint64_t> ids, ids_s;
  ScratchBuf<int> lens, lens_s;
  if (!ids.ensure((size_t)n, st) || !lens.ensure((size_t)n, st)) return false;
  k_split_id_len<<<grid_for(n), kBlockSize, 0, st>>>(n, packed->ptr, ids.ptr, lens.ptr);
  packed->reset();
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_pairs_u64_i32(st, n, ids.ptr, &ids_s, lens.ptr, &lens_s)) {
    return false;
  }
  ids.reset();
  lens.reset();
  ScratchBuf<int> is_start;
  ScratchBuf<uint64_t> summed;
  if (!is_start.ensure((size_t)n, st) || !summed.ensure((size_t)n, st)) return false;
  k_sum_sorted_id_len<<<grid_for(n), kBlockSize, 0, st>>>(n, ids_s.ptr, lens_s.ptr, is_start.ptr,
                                                          summed.ptr);
  ScratchBuf<int64_t> slots;
  int64_t nsum = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, is_start.ptr, n, &slots, &nsum)) {
    return false;
  }
  if (nsum > std::numeric_limits<int>::max()) return false;
  if (!out->ensure((size_t)nsum, st)) return false;
  if (nsum > 0) {
    k_compact_u64<<<grid_for(n), kBlockSize, 0, st>>>(n, is_start.ptr, slots.ptr, summed.ptr,
                                                      out->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  *out_n = (int)nsum;
  return true;
}

bool route_u64_by_hi32_mod_p(const DeviceComm& dc, ScratchBuf<uint64_t>* src,
                             ScratchBuf<uint64_t>* dst_uniq, int* out_n) {
  *out_n = 0;
  cudaStream_t st = dc.stream;
  const int nranks = dc.nranks;
  int64_t n_in64 = src ? (int64_t)src->len : 0;
  if (n_in64 > std::numeric_limits<int>::max()) return false;
  int n_in = (int)n_in64;

  if (nranks <= 1) {
    if (n_in <= 0) {
      dst_uniq->reset();
      if (src) src->reset();
      return true;
    }
    int64_t nu = 0;
    if (!cub_sort_unique_u64(st, n_in64, src->ptr, dst_uniq, &nu, false)) return false;
    src->reset();
    if (nu > std::numeric_limits<int>::max()) return false;
    *out_n = (int)nu;
    return true;
  }

  std::vector<int64_t> sc((size_t)nranks, 0), rc;
  DevBuf<int64_t> send_b(dc), recv_b(dc);
  if (n_in > 0) {
    ScratchBuf<int> d_coord, d_ord;
    if (!d_coord.ensure((size_t)n_in, st)) return false;
    k_u64_hi32_mod_p<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, nranks, src->ptr, d_coord.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !order_by_owner_i32(st, n_in, nranks, d_coord.ptr, &d_ord, &sc) ||
        !send_b.ensure((size_t)n_in)) {
      return false;
    }
    k_gather_u64_to_i64<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, d_ord.ptr, src->ptr,
                                                               send_b.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (src) src->reset();
  if (!device_alltoallv(dc, send_b, sc, recv_b, rc)) return false;
  send_b.reset();

  if (recv_b.len == 0) {
    dst_uniq->reset();
    return true;
  }
  int64_t nu = 0;
  if (!cub_sort_unique_u64(st, (int64_t)recv_b.len, reinterpret_cast<const uint64_t*>(recv_b.ptr),
                           dst_uniq, &nu, false)) {
    return false;
  }
  if (nu > std::numeric_limits<int>::max()) return false;
  *out_n = (int)nu;
  return true;
}

bool query_coord_u64_table(const DeviceComm& dc, const int* d_qids, int n_q,
                           const uint64_t* d_table, int n_table, int fallback, int* d_out_vals) {
  cudaStream_t st = dc.stream;
  const int nranks = dc.nranks;
  if (nranks <= 1) {
    if (n_q > 0) {
      k_coord_lookup_i32<<<grid_for(n_q), kBlockSize, 0, st>>>(n_q, d_qids, d_table, n_table,
                                                               fallback, d_out_vals);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  std::vector<int64_t> sc((size_t)nranks, 0), rc;
  ScratchBuf<int> d_ord;
  DevBuf<int> q_send(dc), q_recv(dc);
  if (n_q > 0) {
    ScratchBuf<int> d_coord;
    if (!d_coord.ensure((size_t)n_q, st)) return false;
    k_i32_mod_p<<<grid_for(n_q), kBlockSize, 0, st>>>(n_q, nranks, d_qids, d_coord.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !order_by_owner_i32(st, n_q, nranks, d_coord.ptr, &d_ord, &sc) ||
        !q_send.ensure((size_t)n_q) || !gather_i32(st, n_q, d_ord.ptr, d_qids, q_send.ptr)) {
      return false;
    }
  }
  if (!device_alltoallv(dc, q_send, sc, q_recv, rc)) return false;
  q_send.reset();

  DevBuf<int> rep_send(dc), rep_recv(dc);
  int n_qr = (int)q_recv.len;
  if (n_qr > 0) {
    if (!rep_send.ensure((size_t)n_qr)) return false;
    k_coord_lookup_i32<<<grid_for(n_qr), kBlockSize, 0, st>>>(n_qr, q_recv.ptr, d_table, n_table,
                                                              fallback, rep_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  q_recv.reset();
  if (!device_alltoallv_known(dc, rep_send, rc, sc, rep_recv)) return false;
  rep_send.reset();

  if (n_q > 0) {
    if (!scatter_i32(st, n_q, d_ord.ptr, rep_recv.ptr, d_out_vals)) return false;
  }
  return true;
}

// Send each hub pin to the coarse vertex owner. |e| is the sum of the fragment lengths.
// Hubs with |e| <= hub_cap are gathered to the original hub owner.
bool remap_hubs_direct(const DeviceComm& dc, const DeviceDistGraph& g,
                       const ScratchBuf<int>& rem_ids, const ScratchBuf<int64_t>& rem_ptr,
                       const ScratchBuf<int>& rem_data, int n_src_hubs, DeviceDistGraph* o,
                       DevBuf<int>* unsh_ids, DevBuf<int64_t>* unsh_ptr, DevBuf<int>* unsh_data,
                       DevBuf<int>* unsh_w) {
  cudaStream_t st = dc.stream;
  const int nranks = dc.nranks;
  const int n_new = o->n;
  const bool unit = o->unit_net_w;
  const int hub_cap = o->hub_cap;
  if (n_src_hubs > 0) {
    if (rem_ids.len != (size_t)n_src_hubs || rem_ptr.len != (size_t)n_src_hubs + 1) return false;
    if (g.hub_owner.len != (size_t)n_src_hubs) return false;
    if (!unit && g.hub_w.len != (size_t)n_src_hubs) return false;
  }

  const int64_t body_pins = (n_src_hubs > 0) ? (int64_t)rem_data.len : 0;

  // Step A: Route active source-hub metadata (owner, weight) to coordinator coord(e) = e % P.
  // Memory & comm scale O(H_loc) per rank instead of O(H * P).
  ScratchBuf<uint64_t> own_pairs, w_pairs;
  int n_own = 0, n_w = 0;
  {
    ScratchBuf<uint64_t> loc_own, loc_w, uniq_own, uniq_w;
    int64_t n_uo = 0, n_uw = 0;
    if (n_src_hubs > 0) {
      if (!loc_own.ensure((size_t)n_src_hubs, st)) return false;
      if (!unit && !loc_w.ensure((size_t)n_src_hubs, st)) return false;
      k_pack_src_meta<<<grid_for(n_src_hubs), kBlockSize, 0, st>>>(
          n_src_hubs, rem_ptr.ptr, rem_ids.ptr, g.hub_owner.ptr, unit ? nullptr : g.hub_w.ptr,
          unit ? 0 : 1, loc_own.ptr, unit ? nullptr : loc_w.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_unique_u64(st, &loc_own, &uniq_own, &n_uo, true)) {
        return false;
      }
      if (!unit) {
        if (!cub_sort_unique_u64(st, &loc_w, &uniq_w, &n_uw, true)) {
          return false;
        }
      }
    }
    {
      ScopedCommTag _ct("remap_hub_meta_route");
      if (!route_u64_by_hi32_mod_p(dc, &uniq_own, &own_pairs, &n_own)) return false;
      if (!unit && !route_u64_by_hi32_mod_p(dc, &uniq_w, &w_pairs, &n_w)) return false;
    }
  }

  // Step B: Route hub pins to coarse vertex owners and deduplicate local hub fragments.
  DevBuf<int> loc_ids(dc), loc_data(dc);
  DevBuf<int64_t> loc_ptr(dc);
  {
    std::vector<int64_t> pin_sc((size_t)nranks, 0), pin_rc;
    DevBuf<int> send_pins(dc), recv_pins(dc);
    int64_t tot_pins = body_pins;
    if (n_src_hubs > 0 && tot_pins > 0 && n_new > 0) {
      const bool use_smem = (nranks <= detail::max_smem_ranks());
      size_t sm1 = (size_t)nranks * sizeof(int);
      size_t sm2 = (size_t)nranks * (sizeof(int64_t) + sizeof(int));
      ScratchBuf<int64_t> d_pcnt;
      if (!d_pcnt.ensure((size_t)nranks, st) ||
          cudaMemsetAsync(d_pcnt.ptr, 0, (size_t)nranks * sizeof(int64_t), st) != cudaSuccess) {
        return false;
      }
      if (use_smem) {
        if (!ensure_dyn_smem((const void*)k_frag_count_owner, sm1) ||
            !ensure_dyn_smem((const void*)k_frag_pack_owner, sm2)) {
          return false;
        }
        k_frag_count_owner<<<grid_for(tot_pins), kBlockSize, sm1, st>>>(
            tot_pins, n_src_hubs, n_new, nranks, o->v0.ptr, rem_ptr.ptr, rem_data.ptr, d_pcnt.ptr);
      } else {
        k_frag_count_owner_nosmem<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
            tot_pins, n_src_hubs, n_new, nranks, o->v0.ptr, rem_ptr.ptr, rem_data.ptr, d_pcnt.ptr);
      }
      std::vector<int64_t> h_pcnt;
      if (cudaGetLastError() != cudaSuccess || !d_pcnt.download(h_pcnt)) return false;
      std::vector<int64_t> pdisp((size_t)nranks, 0);
      int64_t tot_send = 0;
      for (int r = 0; r < nranks; ++r) {
        pdisp[(size_t)r] = tot_send;
        pin_sc[(size_t)r] = h_pcnt[(size_t)r];
        tot_send += h_pcnt[(size_t)r];
      }
      ScratchBuf<int64_t> d_pcur;
      if (!d_pcur.upload(pdisp, st) || !send_pins.ensure((size_t)tot_send)) return false;
      if (use_smem) {
        int n_ftiles = (int)((tot_pins + kPackOwnerTilePins - 1) / kPackOwnerTilePins);
        k_frag_pack_owner<<<n_ftiles, kBlockSize, sm2, st>>>(
            tot_pins, n_src_hubs, n_new, nranks, o->v0.ptr, rem_ids.ptr, rem_ptr.ptr, rem_data.ptr,
            d_pcur.ptr, send_pins.ptr);
      } else {
        k_frag_pack_owner_nosmem<<<grid_for(tot_pins), kBlockSize, 0, st>>>(
            tot_pins, n_src_hubs, n_new, nranks, o->v0.ptr, rem_ids.ptr, rem_ptr.ptr, rem_data.ptr,
            d_pcur.ptr, send_pins.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (n_new <= 65536) {
      std::vector<int64_t> sc6((size_t)nranks, 0), rc6;
      for (int r = 0; r < nranks; ++r) sc6[(size_t)r] = (pin_sc[(size_t)r] / 2) * 6;
      DevBuf<uint8_t> sp6(dc), rp6(dc);
      int64_t n_spairs = (int64_t)(send_pins.len / 2);
      if (n_spairs > 0) {
        if (!sp6.ensure((size_t)n_spairs * 6)) return false;
        k_pack_epin_6b<<<grid_for(n_spairs), kBlockSize, 0, st>>>(n_spairs, send_pins.ptr, sp6.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      send_pins.reset();
      {
        ScopedCommTag _ct("remap_hub_pin_route");
        if (!device_alltoallv(dc, sp6, sc6, rp6, rc6)) return false;
      }
      int64_t n_rpairs = (int64_t)(rp6.len / 6);
      if (n_rpairs > 0) {
        if (!recv_pins.ensure((size_t)n_rpairs * 2)) return false;
        k_unpack_epin_6b<<<grid_for(n_rpairs), kBlockSize, 0, st>>>(n_rpairs, rp6.ptr,
                                                                    recv_pins.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else {
      ScopedCommTag _ct("remap_hub_pin_route");
      if (!device_alltoallv(dc, send_pins, pin_sc, recv_pins, pin_rc)) return false;
      send_pins.reset();
    }
    int64_t n_pairs = (int64_t)(recv_pins.len / 2);
    if (n_pairs > 0) {
      ScratchBuf<uint64_t> keys, uniq;
      if (!keys.ensure((size_t)n_pairs, st)) return false;
      int v_base = o->has_v_range ? o->v_lo : 0;
      int v_span = o->has_v_range ? o->loc : n_new;
      int v_bits = bits_needed_u64(v_span);
      int e_bits = bits_needed_u64(o->nnets);
      int end_bit = v_bits + e_bits;
      int64_t n_u = 0;
      if (end_bit <= 56 && v_span > 0 && o->nnets > 0) {
        k_unpack_epin_keys_shifted<<<grid_for(n_pairs), kBlockSize, 0, st>>>(
            n_pairs, v_base, v_bits, recv_pins.ptr, keys.ptr);
        if (cudaGetLastError() != cudaSuccess ||
            !detail::cub_sort_unique_u64_endbit(st, &keys, &uniq, &n_u, false, end_bit)) {
          return false;
        }
        if (n_u > 0) {
          uint64_t v_mask = (1ULL << v_bits) - 1ULL;
          k_repack_shifted_to_pair32<<<grid_for(n_u), kBlockSize, 0, st>>>(n_u, v_base, v_bits,
                                                                           v_mask, uniq.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      } else {
        k_unpack_epin_keys<<<grid_for(n_pairs), kBlockSize, 0, st>>>(n_pairs, recv_pins.ptr,
                                                                     keys.ptr);
        if (cudaGetLastError() != cudaSuccess || !cub_sort_unique_u64(st, &keys, &uniq, &n_u)) {
          return false;
        }
      }
      recv_pins.reset();
      if (n_u > 0 &&
          !extract_hub_runs_from_keys(st, n_u, uniq.ptr, &loc_ids, &loc_ptr, &loc_data)) {
        return false;
      }
    }
  }

  // Step C: Resolve global fragment sizes, owners, and weights for each local hub via coordinator.
  int n_loc = (int)loc_ids.len;
  ScratchBuf<int> keep, unsh, gsz, owner, loc_w;
  if (n_loc > 0) {
    if (loc_ptr.len != (size_t)n_loc + 1) return false;
    if (!keep.ensure((size_t)n_loc, st) || !unsh.ensure((size_t)n_loc, st) ||
        !gsz.ensure((size_t)n_loc, st) || !owner.ensure((size_t)n_loc, st)) {
      return false;
    }
    if (!unit && !loc_w.ensure((size_t)n_loc, st)) return false;
  }

  if (nranks <= 1) {
    if (n_loc > 0) {
      ScratchBuf<uint64_t> packed, sz_pairs;
      int n_sz = 0;
      if (!packed.ensure((size_t)n_loc, st)) return false;
      k_pack_run_len<<<grid_for(n_loc), kBlockSize, 0, st>>>(n_loc, loc_ids.ptr, loc_ptr.ptr,
                                                            packed.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !sum_gathered_id_lens(st, &packed, &sz_pairs, &n_sz)) {
        return false;
      }
      k_direct_classify<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, hub_cap, nranks, loc_ids.ptr, loc_ptr.ptr, sz_pairs.ptr, n_sz, own_pairs.ptr,
          n_own, keep.ptr, unsh.ptr, gsz.ptr, owner.ptr);
      if (!unit) {
        k_coord_lookup_i32<<<grid_for(n_loc), kBlockSize, 0, st>>>(n_loc, loc_ids.ptr, w_pairs.ptr,
                                                                   n_w, 1, loc_w.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    std::vector<int64_t> q_sc((size_t)nranks, 0), q_rc;
    ScratchBuf<int> q_ord;
    DevBuf<int64_t> q_send(dc), q_recv(dc);
    if (n_loc > 0) {
      ScratchBuf<int> q_coord;
      if (!q_coord.ensure((size_t)n_loc, st)) return false;
      k_i32_mod_p<<<grid_for(n_loc), kBlockSize, 0, st>>>(n_loc, nranks, loc_ids.ptr, q_coord.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !order_by_owner_i32(st, n_loc, nranks, q_coord.ptr, &q_ord, &q_sc) ||
          !q_send.ensure((size_t)n_loc)) {
        return false;
      }
      k_pack_ordered_run_len<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, q_ord.ptr, loc_ids.ptr, loc_ptr.ptr, q_send.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    {
      ScopedCommTag _ct("remap_hub_query");
      if (!device_alltoallv(dc, q_send, q_sc, q_recv, q_rc)) return false;
    }
    q_send.reset();

    DevBuf<int64_t> rep_send(dc), rep_recv(dc);
    DevBuf<int> w_rep_send(dc), w_rep_recv(dc);
    int64_t n_qr64 = (int64_t)q_recv.len;
    if (n_qr64 > std::numeric_limits<int>::max()) return false;
    int n_qr = (int)n_qr64;
    if (n_qr > 0) {
      ScratchBuf<uint64_t> q_copy, sz_pairs;
      int n_sz = 0;
      if (!q_copy.ensure((size_t)n_qr, st) ||
          cudaMemcpyAsync(q_copy.ptr, q_recv.ptr, (size_t)n_qr * sizeof(uint64_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          !sum_gathered_id_lens(st, &q_copy, &sz_pairs, &n_sz) ||
          !rep_send.ensure((size_t)n_qr) || (!unit && !w_rep_send.ensure((size_t)n_qr))) {
        return false;
      }
      k_coord_answer_hub_queries<<<grid_for(n_qr), kBlockSize, 0, st>>>(
          n_qr, q_recv.ptr, sz_pairs.ptr, n_sz, own_pairs.ptr, n_own, unit, w_pairs.ptr, n_w,
          rep_send.ptr, unit ? nullptr : w_rep_send.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    q_recv.reset();
    {
      ScopedCommTag _ct("remap_hub_query_rep");
      if (!device_alltoallv_known(dc, rep_send, q_rc, q_sc, rep_recv)) return false;
      rep_send.reset();
      if (!unit) {
        if (!device_alltoallv_known(dc, w_rep_send, q_rc, q_sc, w_rep_recv)) return false;
        w_rep_send.reset();
      }
    }
    if (n_loc > 0) {
      k_unpack_hub_query_reply<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, q_ord.ptr, rep_recv.ptr, unit ? nullptr : w_rep_recv.ptr, unit, gsz.ptr,
          owner.ptr, unit ? nullptr : loc_w.ptr);
      k_direct_classify_resolved<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, hub_cap, nranks, loc_ptr.ptr, gsz.ptr, owner.ptr, keep.ptr, unsh.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }
  own_pairs.reset();

  int n_kept = 0;
  if (n_loc > 0) {
    ScratchBuf<int64_t> slot;
    int64_t n_kept64 = 0;
    if (!build_csr_ptr_from_i32(st, keep.ptr, n_loc, &slot, &n_kept64)) return false;
    if (n_kept64 > std::numeric_limits<int>::max()) return false;
    n_kept = (int)n_kept64;
    if (n_kept > 0) {
      ScratchBuf<int> out_len;
      ScratchBuf<int64_t> src_begin;
      if (!o->hub_ids.ensure((size_t)n_kept) || !o->hub_size.ensure((size_t)n_kept) ||
          !o->hub_owner.ensure((size_t)n_kept) || !out_len.ensure((size_t)n_kept, st) ||
          !src_begin.ensure((size_t)n_kept, st)) {
        return false;
      }
      if (!unit && !o->hub_w.ensure((size_t)n_kept)) return false;
      k_emit_kept_hubs_resolved<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, keep.ptr, slot.ptr, loc_ids.ptr, loc_ptr.ptr, gsz.ptr, owner.ptr, unit,
          unit ? nullptr : loc_w.ptr, o->hub_ids.ptr, o->hub_size.ptr, o->hub_owner.ptr,
          out_len.ptr, src_begin.ptr, unit ? nullptr : o->hub_w.ptr);
      int64_t tot_kept = 0;
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, out_len.ptr, n_kept, &o->hub_ptr, &tot_kept)) {
        return false;
      }
      if (tot_kept > 0) {
        if (!o->hub_data.ensure((size_t)tot_kept)) return false;
        int n_tiles = (int)((tot_kept + kContractTilePins - 1) / kContractTilePins);
        k_copy_span_pins<<<n_tiles, kBlockSize, 0, st>>>(
            tot_kept, n_kept, o->hub_ptr.ptr, src_begin.ptr, loc_data.ptr, o->hub_data.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }
  loc_w.reset();

  std::vector<int64_t> usc((size_t)nranks, 0), urc;
  DevBuf<int> usend(dc), urecv(dc);
  int64_t loc_pins = (n_loc > 0) ? (int64_t)loc_data.len : 0;
  if (n_loc > 0 && loc_pins > 0) {
    const bool use_smem = (nranks <= detail::max_smem_ranks());
    size_t sm1 = (size_t)nranks * sizeof(unsigned long long);
    size_t sm2 = (size_t)nranks * (sizeof(int64_t) + sizeof(int));
    ScratchBuf<int64_t> d_ucnt;
    if (!d_ucnt.ensure((size_t)nranks, st) ||
        cudaMemsetAsync(d_ucnt.ptr, 0, (size_t)nranks * sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (use_smem) {
      if (!ensure_dyn_smem((const void*)k_unsh_count_owner, sm1) ||
          !ensure_dyn_smem((const void*)k_unsh_pack_owner, sm2)) {
        return false;
      }
      k_unsh_count_owner<<<grid_for(n_loc), kBlockSize, sm1, st>>>(
          n_loc, nranks, loc_ptr.ptr, unsh.ptr, owner.ptr, d_ucnt.ptr);
    } else {
      k_unsh_count_owner_by_hub_nosmem<<<grid_for(n_loc), kBlockSize, 0, st>>>(
          n_loc, nranks, loc_ptr.ptr, unsh.ptr, owner.ptr, d_ucnt.ptr);
    }
    std::vector<int64_t> h_ucnt;
    if (cudaGetLastError() != cudaSuccess || !d_ucnt.download(h_ucnt)) return false;
    std::vector<int64_t> udisp((size_t)nranks, 0);
    int64_t tot_usend = 0;
    for (int r = 0; r < nranks; ++r) {
      udisp[(size_t)r] = tot_usend;
      usc[(size_t)r] = h_ucnt[(size_t)r];
      tot_usend += h_ucnt[(size_t)r];
    }
    if (tot_usend > 0) {
      ScratchBuf<int64_t> d_ucur;
      if (!d_ucur.upload(udisp, st) || !usend.ensure((size_t)tot_usend)) return false;
      if (use_smem) {
        int n_utiles = (int)((loc_pins + kPackOwnerTilePins - 1) / kPackOwnerTilePins);
        k_unsh_pack_owner<<<n_utiles, kBlockSize, sm2, st>>>(
            loc_pins, n_loc, nranks, loc_ids.ptr, loc_ptr.ptr, loc_data.ptr, unsh.ptr, owner.ptr,
            d_ucur.ptr, usend.ptr);
      } else {
        k_unsh_pack_owner_nosmem<<<grid_for(loc_pins), kBlockSize, 0, st>>>(
            loc_pins, n_loc, nranks, loc_ids.ptr, loc_ptr.ptr, loc_data.ptr, unsh.ptr, owner.ptr,
            d_ucur.ptr, usend.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }
  {
    ScopedCommTag _ct("remap_hub_unsh");
    if (!device_alltoallv(dc, usend, usc, urecv, urc)) return false;
  }
  usend.reset();
  loc_ids.reset();
  loc_ptr.reset();
  loc_data.reset();

  int64_t n_upairs = (int64_t)(urecv.len / 2);
  if (n_upairs > 0) {
    ScratchBuf<uint64_t> keys, uniq;
    if (!keys.ensure((size_t)n_upairs, st)) return false;
    k_unpack_epin_keys<<<grid_for(n_upairs), kBlockSize, 0, st>>>(n_upairs, urecv.ptr, keys.ptr);
    int64_t n_u = 0;
    if (cudaGetLastError() != cudaSuccess || !cub_sort_unique_u64(st, &keys, &uniq, &n_u)) {
      return false;
    }
    urecv.reset();
    if (n_u > 0) {
      if (n_u > std::numeric_limits<int>::max()) return false;
      int n_ui = (int)n_u;
      ScratchBuf<int> unsh_flag, sh_flag, run_sz;
      ScratchBuf<int64_t> unsh_slot;
      if (!unsh_flag.ensure((size_t)n_u, st) || !sh_flag.ensure((size_t)n_u, st) ||
          !run_sz.ensure((size_t)n_u, st)) {
        return false;
      }
      if (!classify_asm_runs_gpu(st, n_u, hub_cap, false, uniq.ptr, unsh_flag.ptr, sh_flag.ptr,
                                 run_sz.ptr)) {
        return false;
      }
      int64_t n_unsh64 = 0;
      if (!build_csr_ptr_from_i32(st, unsh_flag.ptr, n_ui, &unsh_slot, &n_unsh64)) {
        return false;
      }
      int n_unsh = (int)n_unsh64;
      if (n_unsh > 0) {
        ScratchBuf<int> unsh_len;
        ScratchBuf<int64_t> unsh_src;
        if (!unsh_ids->ensure((size_t)n_unsh) || !unsh_len.ensure((size_t)n_unsh, st) ||
            !unsh_src.ensure((size_t)n_unsh, st)) {
          return false;
        }
        if (!unit && !unsh_w->ensure((size_t)n_unsh)) return false;
        k_emit_unsharded_meta<<<grid_for(n_u), kBlockSize, 0, st>>>(
            n_u, unsh_flag.ptr, unsh_slot.ptr, uniq.ptr, run_sz.ptr, /*unit=*/true, 0, nullptr,
            unsh_ids->ptr, unsh_len.ptr, unsh_src.ptr, nullptr);
        int64_t tot_unsh = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, unsh_len.ptr, n_unsh, unsh_ptr, &tot_unsh)) {
          return false;
        }
        if (tot_unsh > 0) {
          if (!unsh_data->ensure((size_t)tot_unsh)) return false;
          k_pack_unsharded_pins<<<grid_for(tot_unsh), kBlockSize, 0, st>>>(
              tot_unsh, n_unsh, unsh_ptr->ptr, unsh_src.ptr, uniq.ptr, unsh_data->ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }
  }
  if (!unit) {
    if (!query_coord_u64_table(dc, unsh_ids->ptr, (int)unsh_ids->len, w_pairs.ptr, n_w, 1,
                               unsh_w->ptr)) {
      return false;
    }
  }

  return cudaStreamSynchronize(st) == cudaSuccess;
}

// Phase 1 of device_remap_graph: remap and deduplicate locally owned small nets in HBM.
// Nets of size <= 64 are sorted in registers; larger owned nets fall back to CUB sort-unique.
// Nets that collapse to <= 1 distinct coarse vertex are dropped.
bool remap_owned_small_nets(cudaStream_t st, const DeviceDistGraph& g, int v_lo, int v_hi, int loc,
                            const int* ghost_gid_ptr, int n_ghost, const int* map_ext_ptr,
                            int n_new, bool unit_net_w, DevBuf<int>* rem_owned_ids,
                            DevBuf<int64_t>* rem_owned_ptr, DevBuf<int>* rem_owned_data,
                            DevBuf<int>* rem_owned_w) {
  if (!rem_owned_ptr->upload(std::vector<int64_t>{0})) return false;

  int n_owned = (int)g.owned_ids.len;
  int64_t tot_owned_pins = (int64_t)g.owned_data.len;
  if (n_owned <= 0 || tot_owned_pins <= 0 || n_new <= 0) return true;

  ScratchBuf<int> d_new_len, d_tmp_pins, d_has_ovf;
  if (!d_new_len.ensure((size_t)n_owned, st) || !d_tmp_pins.ensure((size_t)tot_owned_pins, st) ||
      !d_has_ovf.ensure(1, st) || cudaMemsetAsync(d_has_ovf.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  SortedI32Buckets ghost_bkt;
  if (!build_sorted_i32_buckets(st, n_ghost, g.n, ghost_gid_ptr, &ghost_bkt)) return false;
  int remap_blocks = (n_owned + kRemapWarpsPerBlock - 1) / kRemapWarpsPerBlock;
  k_remap_owned_small<<<remap_blocks, kBlockSize, 0, st>>>(
      n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, ghost_bkt.ptr(), ghost_bkt.bkt_num,
      ghost_bkt.shift, n_new, map_ext_ptr, g.owned_ptr.ptr, g.owned_data.ptr, d_new_len.ptr,
      d_tmp_pins.ptr, d_has_ovf.ptr);
  int has_ovf = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&has_ovf, d_has_ovf.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (has_ovf) {
    ScratchBuf<uint64_t> d_ovf_keys, d_ovf_uniq;
    if (!d_ovf_keys.ensure((size_t)tot_owned_pins, st)) return false;
    k_map_overflow_owned_pins<<<grid_for(tot_owned_pins), kBlockSize, 0, st>>>(
        tot_owned_pins, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, n_new, map_ext_ptr,
        g.owned_ptr.ptr, g.owned_data.ptr, d_new_len.ptr, d_ovf_keys.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    int64_t n_ovf_uniq = 0;
    if (!cub_sort_unique_u64(st, &d_ovf_keys, &d_ovf_uniq, &n_ovf_uniq)) return false;
    if (n_ovf_uniq > 0) {
      k_write_overflow_owned_runs<<<grid_for(n_ovf_uniq), kBlockSize, 0, st>>>(
          n_ovf_uniq, d_ovf_uniq.ptr, g.owned_ptr.ptr, d_new_len.ptr, d_tmp_pins.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }

  ScratchBuf<int> d_keep;
  if (!d_keep.ensure((size_t)n_owned, st)) return false;
  k_owned_mark_keep<<<grid_for(n_owned), kBlockSize, 0, st>>>(n_owned, d_new_len.ptr, d_keep.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  ScratchBuf<int64_t> keep_slot_ptr;
  int64_t n_keep64 = 0;
  if (!build_csr_ptr_from_i32(st, d_keep.ptr, n_owned, &keep_slot_ptr, &n_keep64)) return false;
  int n_keep = (int)n_keep64;
  if (n_keep <= 0) return true;

  ScratchBuf<int> keep_len, src_idx;
  if (!rem_owned_ids->ensure((size_t)n_keep) || !keep_len.ensure((size_t)n_keep, st) ||
      !src_idx.ensure((size_t)n_keep, st)) {
    return false;
  }
  k_compact_meta<<<grid_for(n_owned), kBlockSize, 0, st>>>(
      n_owned, d_keep.ptr, keep_slot_ptr.ptr, g.owned_ids.ptr, d_new_len.ptr, rem_owned_ids->ptr,
      keep_len.ptr, src_idx.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  if (!unit_net_w && g.owned_w.len == (size_t)n_owned) {
    if (!rem_owned_w->ensure((size_t)n_keep) ||
        !gather_i32(st, n_keep, src_idx.ptr, g.owned_w.ptr, rem_owned_w->ptr)) {
      return false;
    }
  }
  int64_t pack_pins = 0;
  if (!build_csr_ptr_from_i32(st, keep_len.ptr, n_keep, rem_owned_ptr, &pack_pins)) return false;
  if (pack_pins > 0) {
    if (!rem_owned_data->ensure((size_t)pack_pins) ||
        !pack_subset_pins(st, pack_pins, n_keep, src_idx.ptr, g.owned_ptr.ptr, d_tmp_pins.ptr,
                          rem_owned_ptr->ptr, rem_owned_data->ptr)) {
      return false;
    }
  }
  return true;
}

// Phase 2a of device_remap_graph: remap local sharded-hub pins through d_map_loc and deduplicate
// each local hub fragment before either direct routing or owner-assembly.
bool remap_local_hub_fragments(cudaStream_t st, const DeviceDistGraph& g,
                               const DevBuf<int>& d_map_loc, int v_lo, int v_hi, int n_new,
                               ScratchBuf<int>* rem_hub_ids, ScratchBuf<int64_t>* rem_hub_ptr,
                               ScratchBuf<int>* rem_hub_data) {
  int n_hubs = (int)g.hub_ids.len;
  int64_t tot_hp = (int64_t)g.hub_data.len;
  if (n_hubs <= 0) return true;

  if (!rem_hub_ids->ensure((size_t)n_hubs, st) ||
      cudaMemcpyAsync(rem_hub_ids->ptr, g.hub_ids.ptr, (size_t)n_hubs * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (tot_hp <= 0 || n_new <= 0) {
    std::vector<int64_t> zeros((size_t)n_hubs + 1, 0);
    return rem_hub_ptr->upload(zeros, st);
  }

  int v_bits = bits_needed_u64(n_new);
  int h_bits = bits_needed_u64((int64_t)n_hubs + 1);
  int end_bit = v_bits + h_bits;
  if (end_bit > 64) {
    v_bits = 32;
    end_bit = 64;
  }
  uint64_t v_mask = (v_bits >= 32) ? 0xffffffffULL : ((1ULL << v_bits) - 1ULL);
  uint64_t invalid_key = (end_bit == 64) ? kInvalidKey : ((1ULL << end_bit) - 1ULL);

  ScratchBuf<uint64_t> d_hkeys, d_huniq;
  if (!d_hkeys.ensure((size_t)tot_hp, st)) return false;
  int n_htiles = (int)((tot_hp + kContractTilePins - 1) / kContractTilePins);
  k_map_hub_pins<<<n_htiles, kBlockSize, 0, st>>>(tot_hp, n_hubs, v_lo, v_hi, n_new, v_bits,
                                                  invalid_key, d_map_loc.ptr, g.hub_ptr.ptr,
                                                  g.hub_data.ptr, d_hkeys.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  int64_t n_huniq = 0;
  if (!detail::cub_sort_unique_u64_endbit(st, &d_hkeys, &d_huniq, &n_huniq, /*trim_invalid=*/false,
                                          end_bit)) {
    return false;
  }
  if (n_huniq > 0) {
    uint64_t last = 0;
    if (cudaMemcpyAsync(&last, d_huniq.ptr + (n_huniq - 1), sizeof(uint64_t), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (last == invalid_key) --n_huniq;
  }
  d_hkeys.reset();

  ScratchBuf<int> d_hdeg;
  if (!d_hdeg.ensure((size_t)n_hubs, st) ||
      cudaMemsetAsync(d_hdeg.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (n_huniq > 0) {
    if (!rem_hub_data->ensure((size_t)n_huniq, st)) return false;
    k_extract_hub_frag_pins<<<grid_for(n_huniq), kBlockSize, 0, st>>>(
        n_huniq, n_hubs, v_bits, v_mask, d_huniq.ptr, d_hdeg.ptr, rem_hub_data->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return build_csr_ptr_from_i32(st, d_hdeg.ptr, n_hubs, rem_hub_ptr, nullptr);
}

// Phase 2b (general/non-direct path): assemble remapped hub fragments on hub_owner, classify
// each hub as dropped (<=1), unsharded (<=hub_cap or !fanout), or still sharded (>hub_cap),
// and re-shard surviving hubs to the coarse vertex owners.
bool assemble_and_reshard_hubs(const DeviceComm& dc, const DeviceDistGraph& g, int n_hubs,
                               bool fanout, ScratchBuf<int>* rem_hub_ids,
                               ScratchBuf<int64_t>* rem_hub_ptr, ScratchBuf<int>* rem_hub_data,
                               DeviceDistGraph* o, DevBuf<int>* unsh_ids, DevBuf<int64_t>* unsh_ptr,
                               DevBuf<int>* unsh_data, DevBuf<int>* unsh_w) {
  cudaStream_t st = dc.stream;

  // Send (hub_id, weight) pairs to hub_owner when net weights are not uniform 1.
  ScratchBuf<uint64_t> d_own_w_pairs;
  int n_own_w_pairs = 0;
  if (!o->unit_net_w) {
    std::vector<int64_t> w_sc((size_t)dc.nranks, 0), w_rc;
    DevBuf<int64_t> d_send_ew(dc), d_recv_ew(dc);
    if (n_hubs > 0 && g.hub_owner.len == (size_t)n_hubs) {
      ScratchBuf<int> d_order;
      if (!order_by_owner_i32(st, n_hubs, dc.nranks, g.hub_owner.ptr, &d_order, &w_sc) ||
          !d_send_ew.ensure((size_t)n_hubs)) {
        return false;
      }
      k_pack_hub_ew_pairs<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, d_order.ptr, g.hub_ids.ptr, g.hub_w.ptr, d_send_ew.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  {
    ScopedCommTag _ct("remap_hubs_asm_ew");
    if (!device_alltoallv(dc, d_send_ew, w_sc, d_recv_ew, w_rc)) return false;
  }
    if (d_recv_ew.len > 0) {
      int64_t nu_w = 0;
      if (!cub_sort_unique_u64(st, (int64_t)d_recv_ew.len,
                               reinterpret_cast<const uint64_t*>(d_recv_ew.ptr), &d_own_w_pairs,
                               &nu_w)) {
        return false;
      }
      n_own_w_pairs = (int)nu_w;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  // Send remapped hub fragments (e, coarse_pin) to g.hub_owner[fi].
  ScratchBuf<int64_t> d_send_cnt, d_loc_cnt;
  if (!d_send_cnt.ensure((size_t)dc.nranks, st) || !d_loc_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int64_t), st) != cudaSuccess ||
      cudaMemsetAsync(d_loc_cnt.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  const bool use_smem_asm = (dc.nranks <= detail::max_smem_ranks());
  size_t sm_cnt_bytes = (size_t)(dc.nranks + 1) * sizeof(int);
  size_t sm_pack_bytes = (size_t)(dc.nranks + 1) * (sizeof(int64_t) + sizeof(int));
  int64_t rem_tot_hp = (int64_t)rem_hub_data->len;
  if (n_hubs > 0 && rem_tot_hp > 0) {
    if (use_smem_asm) {
      if (!ensure_dyn_smem((const void*)k_hub_asm_count, sm_cnt_bytes)) return false;
      k_hub_asm_count<<<grid_for(rem_tot_hp), kBlockSize, sm_cnt_bytes, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ptr->ptr, g.hub_owner.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    } else {
      k_hub_asm_count_nosmem<<<grid_for(rem_tot_hp), kBlockSize, 0, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ptr->ptr, g.hub_owner.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  std::vector<int64_t> send_counts((size_t)dc.nranks, 0);
  int64_t loc_asm_cnt = 0;
  if (cudaMemcpyAsync(send_counts.data(), d_send_cnt.ptr, (size_t)dc.nranks * sizeof(int64_t),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(&loc_asm_cnt, d_loc_cnt.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  std::vector<int64_t> sdisp((size_t)dc.nranks, 0);
  int64_t total_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = total_send;
    total_send += send_counts[(size_t)r];
  }

  ScratchBuf<int64_t> d_send_cur, d_loc_cur;
  ScratchBuf<uint64_t> d_loc_asm_keys;
  DevBuf<int> d_send_buf(dc);
  if (!d_send_cur.upload(sdisp, st) || !d_loc_cur.ensure(1, st) ||
      cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int64_t), st) != cudaSuccess ||
      !d_send_buf.ensure((size_t)total_send) || !d_loc_asm_keys.ensure((size_t)loc_asm_cnt, st)) {
    return false;
  }
  if (n_hubs > 0 && rem_tot_hp > 0) {
    if (use_smem_asm) {
      if (!ensure_dyn_smem((const void*)k_hub_asm_pack, sm_pack_bytes)) return false;
      k_hub_asm_pack<<<grid_for(rem_tot_hp), kBlockSize, sm_pack_bytes, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ids->ptr, rem_hub_ptr->ptr,
          rem_hub_data->ptr, g.hub_owner.ptr, d_loc_cur.ptr, d_loc_asm_keys.ptr, d_send_cur.ptr,
          d_send_buf.ptr);
    } else {
      k_hub_asm_pack_nosmem<<<grid_for(rem_tot_hp), kBlockSize, 0, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ids->ptr, rem_hub_ptr->ptr,
          rem_hub_data->ptr, g.hub_owner.ptr, d_loc_cur.ptr, d_loc_asm_keys.ptr, d_send_cur.ptr,
          d_send_buf.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  rem_hub_ids->reset();
  rem_hub_ptr->reset();
  rem_hub_data->reset();

  DevBuf<int> d_recv_buf(dc);
  std::vector<int64_t> recv_counts;
  {
    ScopedCommTag _ct("remap_hubs_asm_pins");
    if (!device_alltoallv(dc, d_send_buf, send_counts, d_recv_buf, recv_counts)) return false;
  }
  d_send_buf.reset();

  int64_t rem_asm_cnt = (int64_t)(d_recv_buf.len / 2);
  int64_t tot_asm_cnt = loc_asm_cnt + rem_asm_cnt;

  // Deduplicate assembled (net_id, coarse_pin) keys and split into unsharded vs. surviving hubs.
  ScratchBuf<uint64_t> d_asm_uniq;
  ScratchBuf<int> d_sh_ids, d_sh_sz, d_sh_w;
  ScratchBuf<int64_t> d_sh_src_start, d_sh_ptr;
  int n_sh = 0;
  int64_t tot_sh_pins = 0;

  if (tot_asm_cnt > 0) {
    ScratchBuf<uint64_t> d_all_asm;
    if (!d_all_asm.ensure((size_t)tot_asm_cnt, st)) return false;
    if (loc_asm_cnt > 0 &&
        cudaMemcpyAsync(d_all_asm.ptr, d_loc_asm_keys.ptr, (size_t)loc_asm_cnt * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    d_loc_asm_keys.reset();
    if (rem_asm_cnt > 0) {
      k_unpack_epin_keys<<<grid_for(rem_asm_cnt), kBlockSize, 0, st>>>(
          rem_asm_cnt, d_recv_buf.ptr, d_all_asm.ptr + loc_asm_cnt);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_recv_buf.reset();

    int64_t n_asm_uniq = 0;
    if (!cub_sort_unique_u64(st, &d_all_asm, &d_asm_uniq, &n_asm_uniq)) return false;
    d_all_asm.reset();

    if (n_asm_uniq > 0) {
      ScratchBuf<int> unsh_flag, sh_flag, run_sz;
      ScratchBuf<int64_t> unsh_slot_ptr, sh_slot_ptr;
      if (!unsh_flag.ensure((size_t)n_asm_uniq, st) || !sh_flag.ensure((size_t)n_asm_uniq, st) ||
          !run_sz.ensure((size_t)n_asm_uniq, st)) {
        return false;
      }
      if (!classify_asm_runs_gpu(st, n_asm_uniq, o->hub_cap, fanout, d_asm_uniq.ptr, unsh_flag.ptr,
                                 sh_flag.ptr, run_sz.ptr)) {
        return false;
      }

      int64_t n_unsh64 = 0, n_sh64 = 0;
      if (!build_csr_ptr_from_i32(st, unsh_flag.ptr, n_asm_uniq, &unsh_slot_ptr, &n_unsh64) ||
          !build_csr_ptr_from_i32(st, sh_flag.ptr, n_asm_uniq, &sh_slot_ptr, &n_sh64)) {
        return false;
      }
      int n_unsh = (int)n_unsh64;
      if (n_unsh > 0) {
        ScratchBuf<int> unsh_len;
        ScratchBuf<int64_t> unsh_src_start;
        if (!unsh_ids->ensure((size_t)n_unsh) || !unsh_len.ensure((size_t)n_unsh, st) ||
            !unsh_src_start.ensure((size_t)n_unsh, st)) {
          return false;
        }
        if (!o->unit_net_w && !unsh_w->ensure((size_t)n_unsh)) return false;
        k_emit_unsharded_meta<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
            n_asm_uniq, unsh_flag.ptr, unsh_slot_ptr.ptr, d_asm_uniq.ptr, run_sz.ptr,
            o->unit_net_w, n_own_w_pairs, d_own_w_pairs.ptr, unsh_ids->ptr, unsh_len.ptr,
            unsh_src_start.ptr, unsh_w->ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
        int64_t tot_unsh_pins = 0;
        if (!build_csr_ptr_from_i32(st, unsh_len.ptr, n_unsh, unsh_ptr, &tot_unsh_pins)) {
          return false;
        }
        if (tot_unsh_pins > 0) {
          if (!unsh_data->ensure((size_t)tot_unsh_pins)) return false;
          k_pack_unsharded_pins<<<grid_for(tot_unsh_pins), kBlockSize, 0, st>>>(
              tot_unsh_pins, n_unsh, unsh_ptr->ptr, unsh_src_start.ptr, d_asm_uniq.ptr,
              unsh_data->ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }

      n_sh = (int)n_sh64;
      if (n_sh > 0) {
        if (!d_sh_ids.ensure((size_t)n_sh, st) || !d_sh_sz.ensure((size_t)n_sh, st) ||
            !d_sh_src_start.ensure((size_t)n_sh, st)) {
          return false;
        }
        if (!o->unit_net_w && !d_sh_w.ensure((size_t)n_sh, st)) return false;
        k_emit_unsharded_meta<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
            n_asm_uniq, sh_flag.ptr, sh_slot_ptr.ptr, d_asm_uniq.ptr, run_sz.ptr, o->unit_net_w,
            n_own_w_pairs, d_own_w_pairs.ptr, d_sh_ids.ptr, d_sh_sz.ptr, d_sh_src_start.ptr,
            d_sh_w.ptr);
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, d_sh_sz.ptr, n_sh, &d_sh_ptr, &tot_sh_pins)) {
          return false;
        }
      }
    }
  } else {
    d_loc_asm_keys.reset();
    d_recv_buf.reset();
  }

  // Re-shard surviving hubs from hub_owner -> owner(coarse_pin) across all ranks.
  int loc_surv_sh = (n_sh > 0 && tot_sh_pins > 0) ? 1 : 0;
  int any_surv_sh = loc_surv_sh;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_surv_sh, &any_surv_sh, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  if (!any_surv_sh) return true;

  if (dc.nranks <= 1) {
    if (n_sh > 0 && tot_sh_pins > 0) {
      if (!o->hub_ids.ensure((size_t)n_sh) || !o->hub_ptr.ensure((size_t)n_sh + 1) ||
          !o->hub_data.ensure((size_t)tot_sh_pins) || !o->hub_size.ensure((size_t)n_sh) ||
          !o->hub_owner.ensure((size_t)n_sh) ||
          cudaMemcpyAsync(o->hub_ids.ptr, d_sh_ids.ptr, (size_t)n_sh * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(o->hub_ptr.ptr, d_sh_ptr.ptr, ((size_t)n_sh + 1) * sizeof(int64_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(o->hub_size.ptr, d_sh_sz.ptr, (size_t)n_sh * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemsetAsync(o->hub_owner.ptr, 0, (size_t)n_sh * sizeof(int), st) != cudaSuccess) {
        return false;
      }
      if (!o->unit_net_w) {
        if (!o->hub_w.ensure((size_t)n_sh) ||
            cudaMemcpyAsync(o->hub_w.ptr, d_sh_w.ptr, (size_t)n_sh * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      }
      k_pack_unsharded_pins<<<grid_for(tot_sh_pins), kBlockSize, 0, st>>>(
          tot_sh_pins, n_sh, o->hub_ptr.ptr, d_sh_src_start.ptr, d_asm_uniq.ptr, o->hub_data.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  std::vector<int64_t> pin_sc((size_t)dc.nranks, 0), pin_rc;
  std::vector<int64_t> meta_sc((size_t)dc.nranks, 0), meta_rc;
  DevBuf<int> d_rsh_send_pins(dc), d_rsh_recv_pins(dc);
  DevBuf<int> d_rsh_send_meta(dc), d_rsh_recv_meta(dc);

  if (n_sh > 0 && tot_sh_pins > 0 && o->n > 0) {
    const bool use_smem_rsh = (dc.nranks <= detail::max_smem_ranks());
    size_t sm_r1 = (size_t)std::max(1, dc.nranks) * sizeof(int);
    size_t sm_r2 = (size_t)std::max(1, dc.nranks) * (sizeof(int64_t) + sizeof(int));
    ScratchBuf<int64_t> d_pcnt;
    ScratchBuf<uint64_t> d_ds_pairs, d_ds_uniq;
    if (!d_pcnt.ensure((size_t)dc.nranks, st) ||
        cudaMemsetAsync(d_pcnt.ptr, 0, (size_t)dc.nranks * sizeof(int64_t), st) != cudaSuccess ||
        !d_ds_pairs.ensure((size_t)tot_sh_pins, st)) {
      return false;
    }
    if (use_smem_rsh) {
      if (!ensure_dyn_smem((const void*)k_reshard_count_pins, sm_r1) ||
          !ensure_dyn_smem((const void*)k_reshard_pack_pins, sm_r2)) {
        return false;
      }
      k_reshard_count_pins<<<grid_for(tot_sh_pins), kBlockSize, sm_r1, st>>>(
          tot_sh_pins, n_sh, o->n, dc.nranks, o->v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
          d_asm_uniq.ptr, d_pcnt.ptr, d_ds_pairs.ptr);
    } else {
      k_reshard_count_pins_nosmem<<<grid_for(tot_sh_pins), kBlockSize, 0, st>>>(
          tot_sh_pins, n_sh, o->n, dc.nranks, o->v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
          d_asm_uniq.ptr, d_pcnt.ptr, d_ds_pairs.ptr);
    }
    std::vector<int64_t> h_pcnt;
    if (cudaGetLastError() != cudaSuccess || !d_pcnt.download(h_pcnt)) return false;

    std::vector<int64_t> pdisp((size_t)dc.nranks, 0);
    int64_t tot_p_send = 0;
    for (int r = 0; r < dc.nranks; ++r) {
      pdisp[(size_t)r] = tot_p_send;
      pin_sc[(size_t)r] = h_pcnt[(size_t)r];
      tot_p_send += h_pcnt[(size_t)r];
    }
    ScratchBuf<int64_t> d_pcur;
    if (!d_pcur.upload(pdisp, st) || !d_rsh_send_pins.ensure((size_t)tot_p_send)) return false;
    if (use_smem_rsh) {
      k_reshard_pack_pins<<<grid_for(tot_sh_pins), kBlockSize, sm_r2, st>>>(
          tot_sh_pins, n_sh, o->n, dc.nranks, o->v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
          d_asm_uniq.ptr, d_pcur.ptr, d_rsh_send_pins.ptr);
    } else {
      k_reshard_pack_pins_nosmem<<<grid_for(tot_sh_pins), kBlockSize, 0, st>>>(
          tot_sh_pins, n_sh, o->n, dc.nranks, o->v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
          d_asm_uniq.ptr, d_pcur.ptr, d_rsh_send_pins.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    int64_t n_ds = 0;
    if (!cub_sort_unique_u64(st, &d_ds_pairs, &d_ds_uniq, &n_ds, /*trim_invalid=*/true)) {
      return false;
    }
    d_ds_pairs.reset();
    if (n_ds > 0) {
      ScratchBuf<int> d_sidx;
      if (!d_sidx.ensure((size_t)n_ds, st) || !d_rsh_send_meta.ensure((size_t)n_ds * 4) ||
          !count_hi32_and_extract_lo32(st, n_ds, dc.nranks, d_ds_uniq.ptr, &meta_sc, d_sidx.ptr)) {
        return false;
      }
      k_pack_reshard_meta<<<grid_for(n_ds), kBlockSize, 0, st>>>(
          (int)n_ds, dc.rank, d_sidx.ptr, d_sh_ids.ptr, d_sh_sz.ptr, o->unit_net_w, d_sh_w.ptr,
          d_rsh_send_meta.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      for (int r = 0; r < dc.nranks; ++r) meta_sc[(size_t)r] *= 4;
    }
  }

  {
    ScopedCommTag _ct("remap_hubs_rsh");
    if (!device_alltoallv(dc, d_rsh_send_pins, pin_sc, d_rsh_recv_pins, pin_rc) ||
        !device_alltoallv(dc, d_rsh_send_meta, meta_sc, d_rsh_recv_meta, meta_rc)) {
      return false;
    }
  }

  int64_t n_recv_hp = (int64_t)(d_rsh_recv_pins.len / 2);
  if (n_recv_hp > 0) {
    ScratchBuf<uint64_t> d_hp_keys, d_hp_uniq;
    if (!d_hp_keys.ensure((size_t)n_recv_hp, st)) return false;
    k_unpack_epin_keys<<<grid_for(n_recv_hp), kBlockSize, 0, st>>>(n_recv_hp, d_rsh_recv_pins.ptr,
                                                                   d_hp_keys.ptr);
    int64_t n_u_hp = 0;
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_unique_u64(st, &d_hp_keys, &d_hp_uniq, &n_u_hp)) {
      return false;
    }
    d_hp_keys.reset();
    if (n_u_hp > 0) {
      if (!extract_hub_runs_from_keys(st, n_u_hp, d_hp_uniq.ptr, &o->hub_ids, &o->hub_ptr,
                                      &o->hub_data)) {
        return false;
      }
      int nh_out = (int)o->hub_ids.len;
      if (!o->hub_size.ensure((size_t)nh_out) || !o->hub_owner.ensure((size_t)nh_out)) {
        return false;
      }
      if (!o->unit_net_w && !o->hub_w.ensure((size_t)nh_out)) return false;
      int n_rmeta = (int)(d_rsh_recv_meta.len / 4);
      if (n_rmeta > 0) {
        k_scatter_reshard_meta<<<grid_for(n_rmeta), kBlockSize, 0, st>>>(
            n_rmeta, nh_out, o->hub_ids.ptr, d_rsh_recv_meta.ptr, o->unit_net_w, o->hub_size.ptr,
            o->hub_owner.ptr, o->hub_w.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

// Phase 3 of device_remap_graph: concatenate surviving owned nets with newly unsharded
// formerly-hub nets into o->owned_*.
bool merge_owned_and_unsharded_nets(cudaStream_t st, DevBuf<int>* rem_owned_ids,
                                    DevBuf<int64_t>* rem_owned_ptr, DevBuf<int>* rem_owned_data,
                                    DevBuf<int>* rem_owned_w, DevBuf<int>* unsh_ids,
                                    DevBuf<int64_t>* unsh_ptr, DevBuf<int>* unsh_data,
                                    DevBuf<int>* unsh_w, DeviceDistGraph* o) {
  size_t n_rem_own = rem_owned_ids->len;
  size_t n_unsh = unsh_ids->len;
  if (n_unsh == 0) {
    o->owned_ids = std::move(*rem_owned_ids);
    o->owned_ptr = std::move(*rem_owned_ptr);
    o->owned_data = std::move(*rem_owned_data);
    o->owned_w = std::move(*rem_owned_w);
    return true;
  }
  if (n_rem_own == 0) {
    o->owned_ids = std::move(*unsh_ids);
    o->owned_ptr = std::move(*unsh_ptr);
    o->owned_data = std::move(*unsh_data);
    o->owned_w = std::move(*unsh_w);
    return true;
  }

  size_t tot_own_nets = n_rem_own + n_unsh;
  size_t p_rem = rem_owned_data->len;
  size_t p_unsh = unsh_data->len;
  if (!o->owned_ids.ensure(tot_own_nets) || !o->owned_ptr.ensure(tot_own_nets + 1) ||
      !o->owned_data.ensure(p_rem + p_unsh) ||
      cudaMemcpyAsync(o->owned_ids.ptr, rem_owned_ids->ptr, n_rem_own * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(o->owned_ids.ptr + n_rem_own, unsh_ids->ptr, n_unsh * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(o->owned_ptr.ptr, rem_owned_ptr->ptr, (n_rem_own + 1) * sizeof(int64_t),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (!o->unit_net_w) {
    if (!o->owned_w.ensure(tot_own_nets) ||
        cudaMemcpyAsync(o->owned_w.ptr, rem_owned_w->ptr, n_rem_own * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(o->owned_w.ptr + n_rem_own, unsh_w->ptr, n_unsh * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!shift_i64_arr(st, (int)n_unsh, (int64_t)p_rem, unsh_ptr->ptr + 1,
                     o->owned_ptr.ptr + n_rem_own + 1)) {
    return false;
  }
  if (p_rem > 0 && cudaMemcpyAsync(o->owned_data.ptr, rem_owned_data->ptr, p_rem * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (p_unsh > 0 && cudaMemcpyAsync(o->owned_data.ptr + p_rem, unsh_data->ptr, p_unsh * sizeof(int),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  return true;
}

}  // namespace

bool device_remap_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                        const DevBuf<int>& d_map_loc, int n_new, const DevBuf<int>& d_v0_new,
                        const DevBuf<int>& d_vw_new_loc, bool fanout, bool build_inc,
                        DeviceDistGraph* out, bool locked_direct,
                        const DeviceVertexHalo* opt_halo) {
  if (!out || n_new < 0 || d_v0_new.len != (size_t)dc.nranks + 1) return false;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int new_v_lo = 0, new_v_hi = 0, new_loc = 0;
  if (!fetch_v_range(st, d_v0_new, dc.rank, &new_v_lo, &new_v_hi, &new_loc)) return false;
  if (d_map_loc.len != (size_t)loc || d_vw_new_loc.len != (size_t)new_loc) return false;

  // Pull ghost map entries for remote pins in g.owned_data.
  DeviceVertexHalo tmp_halo;
  const DeviceVertexHalo* halo = (opt_halo && opt_halo->ready) ? opt_halo : &g.vtx_halo;
  DevBuf<int> d_map_ext(dc);
  const int* map_ext_ptr = d_map_loc.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    if (!halo->ready) {
      if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, g.owned_data.ptr,
                             (int64_t)g.owned_data.len, &tmp_halo)) {
        return false;
      }
      halo = &tmp_halo;
    }
    {
      ScopedCommTag _ct("remap_halo_pull");
      if (!device_halo_pull(dc, *halo, d_map_loc, &d_map_ext)) return false;
    }
    map_ext_ptr = d_map_ext.ptr;
    ghost_gid_ptr = halo->ghost_gid.ptr;
    n_ghost = halo->n_ghost;
  }

  DeviceDistGraph o;
  o.n = n_new;
  o.n_orig = (g.n_orig > 0) ? g.n_orig : g.n;
  o.nnets = g.nnets;
  o.rank = g.rank;
  o.nranks = g.nranks;
  o.v_lo = new_v_lo;
  o.v_hi = new_v_hi;
  o.loc = new_loc;
  o.has_v_range = true;
  o.hub_cap = g.hub_cap;
  o.tau_net = g.tau_net;
  o.unit_net_w = g.unit_net_w;
  o.has_ghosts = false;

  if (!o.v0.ensure(d_v0_new.len) || !o.vw.ensure(d_vw_new_loc.len) ||
      cudaMemcpyAsync(o.v0.ptr, d_v0_new.ptr, d_v0_new.len * sizeof(int), cudaMemcpyDeviceToDevice,
                      st) != cudaSuccess ||
      (d_vw_new_loc.len > 0 &&
       cudaMemcpyAsync(o.vw.ptr, d_vw_new_loc.ptr, d_vw_new_loc.len * sizeof(int),
                       cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  // Step 1: Remap & deduplicate locally owned small nets.
  DevBuf<int> rem_owned_ids, rem_owned_data, rem_owned_w;
  DevBuf<int64_t> rem_owned_ptr;
  if (!remap_owned_small_nets(st, g, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, map_ext_ptr, o.n,
                              o.unit_net_w, &rem_owned_ids, &rem_owned_ptr, &rem_owned_data,
                              &rem_owned_w)) {
    return false;
  }

  // Step 2: Remap sharded hub nets (direct pin routing during coarsening, or owner-assembly).
  int n_hubs = (int)g.hub_ids.len;
  int loc_has_h = (n_hubs > 0 && g.hub_data.len > 0) ? 1 : 0;
  int any_h = loc_has_h;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }

  DevBuf<int> unsh_ids, unsh_data, unsh_w;
  DevBuf<int64_t> unsh_ptr;
  if (any_h) {
    ScratchBuf<int> rem_hub_ids, rem_hub_data;
    ScratchBuf<int64_t> rem_hub_ptr;
    if (!remap_local_hub_fragments(st, g, d_map_loc, v_lo, v_hi, o.n, &rem_hub_ids, &rem_hub_ptr,
                                   &rem_hub_data)) {
      return false;
    }
    if (locked_direct && dc.nranks > 1 && fanout) {
      if (!remap_hubs_direct(dc, g, rem_hub_ids, rem_hub_ptr, rem_hub_data, n_hubs, &o, &unsh_ids,
                             &unsh_ptr, &unsh_data, &unsh_w)) {
        return false;
      }
      rem_hub_ids.reset();
      rem_hub_ptr.reset();
      rem_hub_data.reset();
    } else {
      if (!assemble_and_reshard_hubs(dc, g, n_hubs, fanout, &rem_hub_ids, &rem_hub_ptr,
                                     &rem_hub_data, &o, &unsh_ids, &unsh_ptr, &unsh_data,
                                     &unsh_w)) {
        return false;
      }
    }
  }

  // Step 3: Concatenate surviving owned nets + newly unsharded formerly-hub nets.
  if (!merge_owned_and_unsharded_nets(st, &rem_owned_ids, &rem_owned_ptr, &rem_owned_data,
                                      &rem_owned_w, &unsh_ids, &unsh_ptr, &unsh_data, &unsh_w,
                                      &o)) {
    return false;
  }

  // Step 4: Compress unit weights & optionally rebuild incidence + net plans on GPU.
  if (!compress_net_weights_gpu(dc, &o)) return false;
  if (build_inc) {
    if (!device_build_incidence(dc, &o)) return false;
  } else {
    std::vector<int64_t> zeros((size_t)o.loc + 1, 0);
    if (!o.inc_ptr.upload(zeros)) return false;
    o.has_net_plan = false;
    o.has_hub_plan = false;
    o.net_fwd_2t_plan.reset();
    o.hub_fwd_2t_plan.reset();
    o.hub_rev_2t_plan.reset();
  }

  *out = std::move(o);
  return true;
}

}  // namespace gpu

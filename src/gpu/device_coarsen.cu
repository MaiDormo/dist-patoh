#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kWarpsPerBlock = 8;
constexpr int kWarpThreads = kWarpsPerBlock * 32;
constexpr int kWarpHashSlots = 256;
constexpr int kCtaHashSlots = 2048;
constexpr int64_t kMaxNetsPerMember = 256;

struct LocalSmallNets {
  int n_nets = 0;
  ScratchBuf<int64_t> e_ptr;  // [n_nets + 1]
  ScratchBuf<int> e_pins;     // [tot_pins]
  ScratchBuf<int64_t> e_add;  // [n_nets] = max(1, 1024 * w_e / (sz - 1))
  ScratchBuf<int64_t> v_ptr;  // [loc + 1]
  ScratchBuf<int> v_nets;     // [tot_loc_inc]
};

__device__ __forceinline__ bool dev_is_sink(int v, uint64_t seed, int round_id) {
  uint64_t sd = seed + (uint64_t)round_id * 0x9e3779b97f4a7c15ull;
  return ((dev_mix64(v, sd) ^ (uint64_t)round_id) & 1ULL) == 0ULL;
}

__device__ __forceinline__ bool dev_better_anchor(int a, int wa, int b, int wb, uint64_t seed,
                                                  int round_id) {
  bool sa = dev_is_sink(a, seed, round_id);
  bool sb = dev_is_sink(b, seed, round_id);
  if (sa != sb) return sa;
  if (wa != wb) return wa < wb;
  uint64_t sd = seed + (uint64_t)round_id;
  uint64_t ha = dev_mix64(a, sd);
  uint64_t hb = dev_mix64(b, sd);
  if (ha != hb) return ha < hb;
  return a < b;
}

__device__ __forceinline__ void dev_insert_anchor(int r, int wr, int cr, int& a0, int& w0, int& c0,
                                                  int& a1, int& w1, int& c1, uint64_t seed,
                                                  int round_id) {
  if (r < 0 || r == a0 || r == a1) return;
  if (a0 < 0 || dev_better_anchor(r, wr, a0, w0, seed, round_id)) {
    a1 = a0;
    w1 = w0;
    c1 = c0;
    a0 = r;
    w0 = wr;
    c0 = cr;
  } else if (a1 < 0 || dev_better_anchor(r, wr, a1, w1, seed, round_id)) {
    a1 = r;
    w1 = wr;
    c1 = cr;
  }
}

__device__ __forceinline__ bool dev_better_cand(int64_t sc, int t, int64_t best_sc, int best_t,
                                                bool sink_first, uint64_t seed, int round_id) {
  if (best_t < 0) return true;
  bool sk = dev_is_sink(t, seed, round_id);
  bool bsk = dev_is_sink(best_t, seed, round_id);
  if (sink_first && sk != bsk) return sk;
  if (sc != best_sc) return sc > best_sc;
  if (sk != bsk) return sk;
  uint64_t h = dev_mix64(t, seed + (uint64_t)round_id);
  uint64_t bh = dev_mix64(best_t, seed + (uint64_t)round_id);
  if (h != bh) return h < bh;
  return t < best_t;
}

template <typename T>
__device__ __forceinline__ T dev_lookup_attr(int v, int v_lo, int v_hi,
                                             const T* __restrict__ loc_arr,
                                             const int* __restrict__ rem_gid,
                                             const T* __restrict__ rem_arr, int n_rem, T def_val) {
  if (v >= v_lo && v < v_hi) return loc_arr[v - v_lo];
  if (n_rem <= 0 || !rem_gid) return def_val;
  int lo = 0, hi = n_rem;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (rem_gid[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return (lo < n_rem && rem_gid[lo] == v) ? rem_arr[lo] : def_val;
}

__global__ void k_remap_pins_to_ext(int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                                    const int* __restrict__ ghost_gid, int n_ghost,
                                    int* __restrict__ e_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int u = e_pins[p];
  e_pins[p] = (u >= 0 && u < n) ? dev_vtx_to_ext(u, v_lo, v_hi, loc, ghost_gid, n_ghost) : -1;
}

__global__ void k_init_pass0_parent_ext(int ext_len, int v_lo, int loc,
                                        const int* __restrict__ ghost_gid,
                                        int* __restrict__ parent_ext) {
  int eu = blockIdx.x * blockDim.x + threadIdx.x;
  if (eu >= ext_len) return;
  parent_ext[eu] = (eu < loc) ? (v_lo + eu) : ghost_gid[eu - loc];
}

__global__ void k_pack_i32_pair_to_i64(int n, const int* __restrict__ a,
                                       const int* __restrict__ b, int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t ua = (uint32_t)a[i];
  uint32_t ub = b ? (uint32_t)b[i] : 0u;
  out[i] = (int64_t)(((uint64_t)ua << 32) | (uint64_t)ub);
}

__global__ void k_unpack_i64_to_i32_pair(int n, const int64_t* __restrict__ in,
                                         int* __restrict__ a, int* __restrict__ b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t v = (uint64_t)in[i];
  a[i] = (int)(uint32_t)(v >> 32);
  if (b) b[i] = (int)(uint32_t)(v & 0xffffffffULL);
}

__global__ void k_materialize_parent_attrs(
    int ext_len, int v_lo, int v_hi, const int* __restrict__ parent_ext,
    const int* __restrict__ loc_weight, const int* __restrict__ loc_comm,
    const int* __restrict__ rem_gid, const int* __restrict__ rem_w,
    const int64_t* __restrict__ rem_wc, int n_rem, int def_w, int* __restrict__ pweight_ext,
    int* __restrict__ pcomm_ext) {
  int eu = blockIdx.x * blockDim.x + threadIdx.x;
  if (eu >= ext_len) return;
  int c = parent_ext[eu];
  if (c >= v_lo && c < v_hi) {
    int cli = c - v_lo;
    pweight_ext[eu] = loc_weight[cli];
    if (pcomm_ext) pcomm_ext[eu] = loc_comm ? loc_comm[cli] : -1;
    return;
  }
  if (n_rem > 0 && rem_gid) {
    int lo = 0, hi = n_rem;
    while (lo < hi) {
      int mid = lo + ((hi - lo) >> 1);
      if (rem_gid[mid] < c)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo < n_rem && rem_gid[lo] == c) {
      if (rem_wc) {
        uint64_t pk = (uint64_t)rem_wc[lo];
        pweight_ext[eu] = (int)(uint32_t)(pk >> 32);
        if (pcomm_ext) pcomm_ext[eu] = (int)(uint32_t)(pk & 0xffffffffULL);
      } else {
        pweight_ext[eu] = rem_w[lo];
        if (pcomm_ext) pcomm_ext[eu] = -1;
      }
      return;
    }
  }
  pweight_ext[eu] = def_w;
  if (pcomm_ext) pcomm_ext[eu] = -1;
}

__global__ void k_count_rem_gids(int len, int n, int v_lo, int v_hi, const int* __restrict__ arr,
                                 int* __restrict__ out_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool rem = false;
  if (i < len) {
    int v = arr[i];
    rem = (v >= 0 && v < n && (v < v_lo || v >= v_hi));
  }
  int wcnt = __popc(__ballot_sync(0xffffffffu, rem));
  __shared__ int sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = wcnt;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    int s = (tid < nw) ? sm[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (tid == 0 && s > 0) atomicAdd(out_cnt, s);
  }
}

__global__ void k_pack_rem_gids(int len, int n, int v_lo, int v_hi, const int* __restrict__ arr,
                                int* __restrict__ cur, int* __restrict__ out_rem) {
  __shared__ int sm_cnt;
  __shared__ int sm_base;
  if (threadIdx.x == 0) sm_cnt = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = -1, lpos = -1;
  if (i < len) {
    int tv = arr[i];
    if (tv >= 0 && tv < n && (tv < v_lo || tv >= v_hi)) {
      v = tv;
      lpos = atomicAdd(&sm_cnt, 1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) sm_base = (sm_cnt > 0) ? atomicAdd(cur, sm_cnt) : 0;
  __syncthreads();
  if (lpos >= 0) out_rem[sm_base + lpos] = v;
}

bool extract_unique_remote_gids(cudaStream_t st, int n, int v_lo, int v_hi, const int* d_arr,
                                int len, ScratchBuf<int>* out_uniq, int* out_n) {
  *out_n = 0;
  out_uniq->reset();
  if (len <= 0 || n <= 0) return true;
  ScratchBuf<int> d_cnt;
  if (!d_cnt.ensure(1, st) || cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_count_rem_gids<<<grid_for(len), kBlockSize, 0, st>>>(len, n, v_lo, v_hi, d_arr, d_cnt.ptr);
  int n_raw = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&n_raw, d_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (n_raw <= 0) return true;
  ScratchBuf<int> d_raw, d_cur;
  if (!d_raw.ensure((size_t)n_raw, st) || !d_cur.ensure(1, st) ||
      cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_pack_rem_gids<<<grid_for(len), kBlockSize, 0, st>>>(len, n, v_lo, v_hi, d_arr, d_cur.ptr,
                                                        d_raw.ptr);
  int64_t nu64 = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_unique_i32(st, (int64_t)n_raw, d_raw.ptr, out_uniq, &nu64)) {
    return false;
  }
  *out_n = (int)nu64;
  return true;
}

// ---------- Local small-net collection kernels ----------

__global__ void k_count_small_ship(int n_owned, int n, int rank, int nranks, int max_small,
                                   const int* __restrict__ v0,
                                   const int64_t* __restrict__ owned_ptr,
                                   const int* __restrict__ owned_data,
                                   int* __restrict__ rank_net_cnt, int* __restrict__ loc_net_cnt) {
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

__global__ void k_fill_small_ship(int n_owned, int n, int rank, int nranks, int max_small,
                                  bool unit_net_w, const int* __restrict__ owned_w,
                                  const int* __restrict__ v0,
                                  const int64_t* __restrict__ owned_ptr,
                                  const int* __restrict__ owned_data, int* __restrict__ loc_cur,
                                  int* __restrict__ loc_meta, int* __restrict__ loc_len,
                                  int* __restrict__ loc_src, int* __restrict__ ship_cur,
                                  int* __restrict__ ship_meta, int* __restrict__ ship_len,
                                  int* __restrict__ ship_src) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len < 2 || len > max_small) return;
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  if (w < 1) w = 1;
  int prev_r = -1;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v < 0 || v >= n) continue;
    int r = dev_block_owner(v, nranks, v0);
    if (r == prev_r) continue;
    prev_r = r;
    if (r == rank) {
      int slot = atomicAdd(loc_cur, 1);
      loc_meta[slot * 2 + 0] = w;
      loc_meta[slot * 2 + 1] = len;
      loc_len[slot] = len;
      loc_src[slot] = i;
    } else {
      int slot = atomicAdd(&ship_cur[r], 1);
      ship_meta[slot * 2 + 0] = w;
      ship_meta[slot * 2 + 1] = len;
      ship_len[slot] = len;
      ship_src[slot] = i;
    }
  }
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

__global__ void k_small_emit_inc_keys(int64_t tot_pins, int n_nets, int v_lo, int v_hi,
                                      const int64_t* __restrict__ e_ptr,
                                      const int* __restrict__ e_pins,
                                      uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int m = dev_block_find_seg(e_ptr, n_nets, tot_pins, p);
  if (m < 0) return;
  int v = e_pins[p];
  if (v < v_lo || v >= v_hi) {
    out_keys[p] = kInvalidKey;
    return;
  }
  out_keys[p] = ((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)m;
}

__global__ void k_extract_v_inc(int64_t n_valid, int loc, const uint64_t* __restrict__ uniq,
                                int* __restrict__ deg, int* __restrict__ v_nets) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_valid) return;
  uint64_t kv = uniq[i];
  uint32_t li = (uint32_t)(kv >> 32);
  v_nets[i] = (int)(uint32_t)(kv & 0xffffffffULL);
  if ((int)li < loc) atomicAdd(&deg[li], 1);
}

// ---------- Coarsening kernels (100% rank-local [loc] + sparse halo/root tables) ----------

__global__ void k_init_pw_loc(int loc, int v_lo, const int* __restrict__ vw_loc,
                              int* __restrict__ loc_parent, int* __restrict__ loc_weight) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  loc_parent[li] = v_lo + li;
  int w = vw_loc[li];
  loc_weight[li] = (w > 1) ? w : 1;
}

__global__ void k_count_root_members(int loc, int v_lo, int v_hi, int c_max, uint64_t seed,
                                     int round_id, const int* __restrict__ loc_parent,
                                     const int* __restrict__ loc_weight,
                                     int* __restrict__ root_deg) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = loc_parent[li];
  if (r < v_lo || r >= v_hi) return;
  int r_li = r - v_lo;
  if (loc_parent[r_li] != r) return;
  if (loc_weight[r_li] >= c_max || dev_is_sink(r, seed, round_id)) return;
  atomicAdd(&root_deg[r_li], 1);
}

__global__ void k_copy_i64_to_i32(int n, const int64_t* __restrict__ src, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (int)src[i];
}

__global__ void k_fill_root_members(int loc, int v_lo, int v_hi, int c_max, uint64_t seed,
                                    int round_id, const int* __restrict__ loc_parent,
                                    const int* __restrict__ loc_weight, int* __restrict__ root_cur,
                                    int* __restrict__ root_members) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = loc_parent[li];
  if (r < v_lo || r >= v_hi) return;
  int r_li = r - v_lo;
  if (loc_parent[r_li] != r) return;
  if (loc_weight[r_li] >= c_max || dev_is_sink(r, seed, round_id)) return;
  int pos = atomicAdd(&root_cur[r_li], 1);
  root_members[pos] = li;
}

__global__ void k_mark_active_roots(int loc, const int64_t* __restrict__ root_ptr,
                                    int* __restrict__ active_flag) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) active_flag[li] = (root_ptr[li + 1] > root_ptr[li]) ? 1 : 0;
}

__global__ void k_scatter_active_list(int loc, const int* __restrict__ active_flag,
                                      const int64_t* __restrict__ active_slot,
                                      int* __restrict__ active_li) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && active_flag[li]) active_li[(int)active_slot[li]] = li;
}

// Warp-level shared-memory open-addressed 2-hop rating for active local roots
// `e_pins` stores pre-remapped extended vertex indices `eu in [0..ext_len)` (zero binary search!).
__global__ void k_propose_root_warp(
    int n_act, const int* __restrict__ act_li, int v_lo, int ext_len, int c_max, uint64_t seed,
    int round_id, bool sink_first, const int64_t* __restrict__ root_ptr,
    const int* __restrict__ root_members, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ e_add,
    const int* __restrict__ parent_ext, const int* __restrict__ pweight_ext,
    const int* __restrict__ pcomm_ext, const int* __restrict__ loc_weight,
    const int* __restrict__ loc_comm_id, int* __restrict__ out_target,
    int64_t* __restrict__ out_score, int* __restrict__ ovf_cnt, int* __restrict__ ovf_li) {
  __shared__ int sm_keys[kWarpsPerBlock][kWarpHashSlots];
  __shared__ unsigned long long sm_vals[kWarpsPerBlock][kWarpHashSlots];
  __shared__ int sm_ovf[kWarpsPerBlock];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int idx = blockIdx.x * kWarpsPerBlock + wid;
  if (idx >= n_act) return;

  for (int s = lane; s < kWarpHashSlots; s += 32) {
    sm_keys[wid][s] = -1;
    sm_vals[wid][s] = 0ULL;
  }
  if (lane == 0) sm_ovf[wid] = 0;
  __syncwarp();

  int li = act_li[idx];
  int r = v_lo + li;
  int wr = loc_weight[li];
  int r_comm = loc_comm_id ? loc_comm_id[li] : 0;

  int64_t mb = root_ptr[li], me = root_ptr[li + 1];
  int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
  for (int64_t mi = mb; mi < me; ++mi) {
    int m_li = root_members[mi];
    int gv = v_lo + m_li;
    int64_t nb = v_ptr[m_li], ne = v_ptr[m_li + 1];
    int64_t deg = ne - nb;
    int64_t step = (deg > net_cap) ? (deg / net_cap) : 1;
    int64_t off0 =
        (step > 1) ? (int64_t)(dev_mix64(gv, seed + (uint64_t)round_id) % (uint64_t)step) : 0;
    for (int64_t ti = nb + off0; ti < ne; ti += step) {
      int e = v_nets[ti];
      int64_t add = e_add[e];
      if (add <= 0) continue;
      int64_t pb = e_ptr[e], pe = e_ptr[e + 1];
      for (int64_t p = pb + lane; p < pe; p += 32) {
        int eu = e_pins[p];
        if (eu == m_li || eu < 0 || eu >= ext_len) continue;
        int c = parent_ext[eu];
        if (c < 0 || c == r) continue;
        int wc = pweight_ext[eu];
        if ((int64_t)wr + (int64_t)wc > (int64_t)c_max) continue;
        if (pcomm_ext && pcomm_ext[eu] != r_comm) continue;

        uint32_t slot = ((uint32_t)c * 2654435761u) & (uint32_t)(kWarpHashSlots - 1);
        bool stored = false;
        for (int probe = 0; probe < 16; ++probe) {
          int old = atomicCAS(&sm_keys[wid][slot], -1, c);
          if (old == -1 || old == c) {
            atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
            stored = true;
            break;
          }
          slot = (slot + 1u) & (uint32_t)(kWarpHashSlots - 1);
        }
        if (!stored) sm_ovf[wid] = 1;
      }
    }
  }
  __syncwarp();

  if (sm_ovf[wid]) {
    if (lane == 0) {
      out_target[li] = -1;
      out_score[li] = 0;
      ovf_li[atomicAdd(ovf_cnt, 1)] = li;
    }
    return;
  }

  int best_c = -1;
  int64_t best_sc = 0;
  for (int s = lane; s < kWarpHashSlots; s += 32) {
    int c = sm_keys[wid][s];
    if (c >= 0) {
      int64_t sc = (int64_t)sm_vals[wid][s];
      if (dev_better_cand(sc, c, best_sc, best_c, sink_first, seed, round_id)) {
        best_c = c;
        best_sc = sc;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    int64_t osc = __shfl_down_sync(0xffffffffu, best_sc, off);
    if (oc >= 0 && dev_better_cand(osc, oc, best_sc, best_c, sink_first, seed, round_id)) {
      best_c = oc;
      best_sc = osc;
    }
  }
  if (lane == 0) {
    out_target[li] = best_c;
    out_score[li] = best_sc;
  }
}

// Block-level shared-memory fallback for rare vertices with >256 distinct neighbors
__global__ void k_propose_root_cta(
    int n_ovf, const int* __restrict__ ovf_li, int v_lo, int ext_len, int c_max, uint64_t seed,
    int round_id, bool sink_first, const int64_t* __restrict__ root_ptr,
    const int* __restrict__ root_members, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ e_add,
    const int* __restrict__ parent_ext, const int* __restrict__ pweight_ext,
    const int* __restrict__ pcomm_ext, const int* __restrict__ loc_weight,
    const int* __restrict__ loc_comm_id, int* __restrict__ out_target,
    int64_t* __restrict__ out_score) {
  __shared__ int sm_keys[kCtaHashSlots];
  __shared__ unsigned long long sm_vals[kCtaHashSlots];

  if (blockIdx.x >= n_ovf) return;
  for (int s = threadIdx.x; s < kCtaHashSlots; s += blockDim.x) {
    sm_keys[s] = -1;
    sm_vals[s] = 0ULL;
  }
  __syncthreads();

  int li = ovf_li[blockIdx.x];
  int r = v_lo + li;
  int wr = loc_weight[li];
  int r_comm = loc_comm_id ? loc_comm_id[li] : 0;

  int64_t mb = root_ptr[li], me = root_ptr[li + 1];
  int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
  for (int64_t mi = mb; mi < me; ++mi) {
    int m_li = root_members[mi];
    int gv = v_lo + m_li;
    int64_t nb = v_ptr[m_li], ne = v_ptr[m_li + 1];
    int64_t deg = ne - nb;
    int64_t step = (deg > net_cap) ? (deg / net_cap) : 1;
    int64_t off0 =
        (step > 1) ? (int64_t)(dev_mix64(gv, seed + (uint64_t)round_id) % (uint64_t)step) : 0;
    for (int64_t ti = nb + off0; ti < ne; ti += step) {
      int e = v_nets[ti];
      int64_t add = e_add[e];
      if (add <= 0) continue;
      int64_t pb = e_ptr[e], pe = e_ptr[e + 1];
      for (int64_t p = pb + threadIdx.x; p < pe; p += blockDim.x) {
        int eu = e_pins[p];
        if (eu == m_li || eu < 0 || eu >= ext_len) continue;
        int c = parent_ext[eu];
        if (c < 0 || c == r) continue;
        int wc = pweight_ext[eu];
        if ((int64_t)wr + (int64_t)wc > (int64_t)c_max) continue;
        if (pcomm_ext && pcomm_ext[eu] != r_comm) continue;

        uint32_t slot = ((uint32_t)c * 2654435761u) & (uint32_t)(kCtaHashSlots - 1);
        for (int probe = 0; probe < 32; ++probe) {
          int old = atomicCAS(&sm_keys[slot], -1, c);
          if (old == -1 || old == c) {
            atomicAdd(&sm_vals[slot], (unsigned long long)add);
            break;
          }
          slot = (slot + 1u) & (uint32_t)(kCtaHashSlots - 1);
        }
      }
    }
  }
  __syncthreads();

  int best_c = -1;
  int64_t best_sc = 0;
  for (int s = threadIdx.x; s < kCtaHashSlots; s += blockDim.x) {
    int c = sm_keys[s];
    if (c >= 0) {
      int64_t sc = (int64_t)sm_vals[s];
      if (dev_better_cand(sc, c, best_sc, best_c, sink_first, seed, round_id)) {
        best_c = c;
        best_sc = sc;
      }
    }
  }

  __shared__ int r_c[kBlockSize];
  __shared__ int64_t r_sc[kBlockSize];
  r_c[threadIdx.x] = best_c;
  r_sc[threadIdx.x] = best_sc;
  __syncthreads();

  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      int oc = r_c[threadIdx.x + stride];
      int64_t osc = r_sc[threadIdx.x + stride];
      if (oc >= 0 &&
          dev_better_cand(osc, oc, r_sc[threadIdx.x], r_c[threadIdx.x], sink_first, seed, round_id)) {
        r_c[threadIdx.x] = oc;
        r_sc[threadIdx.x] = osc;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_target[li] = r_c[0];
    out_score[li] = r_sc[0];
  }
}

// Fallback anchor proposal over large owned nets for unmatched local roots
__global__ void k_anchor_large_owned(
    int n_owned, int n, int v_lo, int v_hi, int loc, const int* __restrict__ ghost_gid, int n_ghost,
    int c_max, int min_sz, uint64_t seed, int round_id, bool unit_net_w,
    const int* __restrict__ owned_w, const int64_t* __restrict__ owned_ptr,
    const int* __restrict__ owned_data, const int* __restrict__ parent_ext,
    const int* __restrict__ pweight_ext, const int* __restrict__ pcomm_ext,
    const int* __restrict__ loc_weight, const int* __restrict__ loc_comm_id,
    int* __restrict__ out_target, int64_t* __restrict__ out_score) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len <= min_sz) return;
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  if (w < 1) w = 1;

  int a0 = -1, w0 = 0, c0 = 0;
  int a1 = -1, w1 = 0, c1 = 0;
  for (int64_t p = b; p < e; ++p) {
    int u = owned_data[p];
    if (u < 0 || u >= n) continue;
    int eu = dev_vtx_to_ext(u, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (eu < 0) continue;
    int r = parent_ext[eu];
    if (r >= 0) {
      int wr = pweight_ext[eu];
      int cr = pcomm_ext ? pcomm_ext[eu] : 0;
      dev_insert_anchor(r, wr, cr, a0, w0, c0, a1, w1, c1, seed, round_id);
    }
  }
  if (a0 < 0) return;
  int64_t add = (1024LL * (int64_t)w) / (int64_t)(len - 1);
  if (add < 1) add = 1;

  for (int64_t p = b; p < e; ++p) {
    int u = owned_data[p];
    if (u < 0 || u >= n) continue;
    int eu = dev_vtx_to_ext(u, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (eu < 0) continue;
    int r = parent_ext[eu];
    if (r < v_lo || r >= v_hi) continue;
    int li = r - v_lo;
    if (parent_ext[li] != r) continue;
    if (dev_is_sink(r, seed, round_id)) continue;
    if (out_target[li] >= 0) continue;
    int t = (r != a0) ? a0 : a1;
    int wt = (r != a0) ? w0 : w1;
    int ct = (r != a0) ? c0 : c1;
    if (t < 0 || t == r) continue;
    if ((int64_t)loc_weight[li] + (int64_t)wt > (int64_t)c_max) continue;
    if (loc_comm_id && loc_comm_id[li] != ct) continue;
    if (atomicCAS(&out_target[li], -1, t) == -1) out_score[li] = add;
  }
}

// ---------- Sharded hub anchor proposal kernels (zero [n], zero Allgather, zero bsearch!) ----------

__global__ void k_hub_local_anchors(int n_hubs, int v_lo, int v_hi, uint64_t seed, int round_id,
                                    const int64_t* __restrict__ hub_ptr,
                                    const int* __restrict__ hub_data,
                                    const int* __restrict__ loc_parent,
                                    const int* __restrict__ pweight_ext,
                                    const int* __restrict__ pcomm_ext, int* __restrict__ loc_anc6) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int hi = blockIdx.x * kWarpsPerBlock + wid;
  if (hi >= n_hubs) return;

  int a0 = -1, w0 = 0, c0 = 0;
  int a1 = -1, w1 = 0, c1 = 0;
  int64_t pb = hub_ptr[hi], pe = hub_ptr[hi + 1];
  for (int64_t p = pb + lane; p < pe; p += 32) {
    int u = hub_data[p];
    if (u < v_lo || u >= v_hi) continue;
    int u_li = u - v_lo;
    int r = loc_parent[u_li];
    if (r >= 0) {
      int wr = pweight_ext[u_li];
      int cr = pcomm_ext ? pcomm_ext[u_li] : 0;
      dev_insert_anchor(r, wr, cr, a0, w0, c0, a1, w1, c1, seed, round_id);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oa0 = __shfl_down_sync(0xffffffffu, a0, off);
    int ow0 = __shfl_down_sync(0xffffffffu, w0, off);
    int oc0 = __shfl_down_sync(0xffffffffu, c0, off);
    int oa1 = __shfl_down_sync(0xffffffffu, a1, off);
    int ow1 = __shfl_down_sync(0xffffffffu, w1, off);
    int oc1 = __shfl_down_sync(0xffffffffu, c1, off);
    dev_insert_anchor(oa0, ow0, oc0, a0, w0, c0, a1, w1, c1, seed, round_id);
    dev_insert_anchor(oa1, ow1, oc1, a0, w0, c0, a1, w1, c1, seed, round_id);
  }
  if (lane == 0) {
    loc_anc6[hi * 6 + 0] = a0;
    loc_anc6[hi * 6 + 1] = w0;
    loc_anc6[hi * 6 + 2] = c0;
    loc_anc6[hi * 6 + 3] = a1;
    loc_anc6[hi * 6 + 4] = w1;
    loc_anc6[hi * 6 + 5] = c1;
  }
}

__global__ void k_hub_count_send(int n_hubs, int nranks, const int* __restrict__ hub_owner,
                                 int* __restrict__ send_cnt) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  int o = hub_owner[hi];
  if (o >= 0 && o < nranks) atomicAdd(&send_cnt[o], 1);
}

__global__ void k_hub_pack_send7(int n_hubs, int nranks, const int* __restrict__ hub_ids,
                                 const int* __restrict__ hub_owner, const int* __restrict__ loc_anc6,
                                 int* __restrict__ send_cur, int* __restrict__ send_order,
                                 int* __restrict__ send_buf) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  int o = hub_owner[hi];
  if (o < 0 || o >= nranks) return;
  int slot = atomicAdd(&send_cur[o], 1);
  send_order[slot] = hi;
  send_buf[slot * 7 + 0] = hub_ids[hi];
  for (int j = 0; j < 6; ++j) send_buf[slot * 7 + 1 + j] = loc_anc6[hi * 6 + j];
}

__global__ void k_hub_recv_keys7(int n_in, const int* __restrict__ recv_buf,
                                 uint64_t* __restrict__ keys, int* __restrict__ idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  keys[i] = (uint64_t)(uint32_t)recv_buf[i * 7 + 0];
  idx[i] = i;
}

__global__ void k_hub_merge_reply6(int n_in, uint64_t seed, int round_id,
                                   const uint64_t* __restrict__ skeys,
                                   const int* __restrict__ sidx, const int* __restrict__ recv_buf,
                                   int* __restrict__ reply_buf6) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  uint64_t ek = skeys[i];
  if (i > 0 && skeys[i - 1] == ek) return;
  int a0 = -1, w0 = 0, c0 = 0;
  int a1 = -1, w1 = 0, c1 = 0;
  int end = i;
  while (end < n_in && skeys[end] == ek) {
    int ri = sidx[end];
    dev_insert_anchor(recv_buf[ri * 7 + 1], recv_buf[ri * 7 + 2], recv_buf[ri * 7 + 3], a0, w0, c0,
                      a1, w1, c1, seed, round_id);
    dev_insert_anchor(recv_buf[ri * 7 + 4], recv_buf[ri * 7 + 5], recv_buf[ri * 7 + 6], a0, w0, c0,
                      a1, w1, c1, seed, round_id);
    ++end;
  }
  for (int j = i; j < end; ++j) {
    int ri = sidx[j];
    reply_buf6[ri * 6 + 0] = a0;
    reply_buf6[ri * 6 + 1] = w0;
    reply_buf6[ri * 6 + 2] = c0;
    reply_buf6[ri * 6 + 3] = a1;
    reply_buf6[ri * 6 + 4] = w1;
    reply_buf6[ri * 6 + 5] = c1;
  }
}

__global__ void k_hub_unpack_reply6(int n_send, const int* __restrict__ send_order,
                                    const int* __restrict__ recv_reply6,
                                    int* __restrict__ out_anc6) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_send) return;
  int hi = send_order[k];
  for (int j = 0; j < 6; ++j) out_anc6[hi * 6 + j] = recv_reply6[k * 6 + j];
}

__global__ void k_hub_apply_anchors(
    int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int c_max, uint64_t seed, int round_id,
    bool unit_net_w, const int* __restrict__ hub_w, const int* __restrict__ hub_size,
    const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
    const int* __restrict__ hub_anc6, const int* __restrict__ loc_parent,
    const int* __restrict__ loc_weight, const int* __restrict__ loc_comm_id,
    int* __restrict__ out_target, int64_t* __restrict__ out_score) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int hi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (hi < 0) return;
  int u = hub_data[p];
  if (u < v_lo || u >= v_hi) return;
  int r = loc_parent[u - v_lo];
  if (r < v_lo || r >= v_hi) return;
  int li = r - v_lo;
  if (loc_parent[li] != r) return;
  if (dev_is_sink(r, seed, round_id)) return;
  if (out_target[li] >= 0) return;

  int a0 = hub_anc6[hi * 6 + 0];
  int w0 = hub_anc6[hi * 6 + 1];
  int c0 = hub_anc6[hi * 6 + 2];
  int a1 = hub_anc6[hi * 6 + 3];
  int w1 = hub_anc6[hi * 6 + 4];
  int c1 = hub_anc6[hi * 6 + 5];
  int t = (r != a0) ? a0 : a1;
  int wt = (r != a0) ? w0 : w1;
  int ct = (r != a0) ? c0 : c1;
  if (t < 0 || t == r) return;
  if ((int64_t)loc_weight[li] + (int64_t)wt > (int64_t)c_max) return;
  if (loc_comm_id && loc_comm_id[li] != ct) return;

  int w = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
  if (w < 1) w = 1;
  int sz = hub_size ? hub_size[hi] : 2;
  int denom = (sz > 1) ? (sz - 1) : 1;
  int64_t add = (1024LL * (int64_t)w) / (int64_t)denom;
  if (add < 1) add = 1;
  if (atomicCAS(&out_target[li], -1, t) == -1) out_score[li] = add;
}

// ---------- GPU mutual / star arbitration kernels (100% rank-local [loc]) ----------

__global__ void k_arb_count_send(int loc, int nranks, const int* __restrict__ v0,
                                 const int* __restrict__ target, int* __restrict__ send_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = target[li];
  if (d < 0) return;
  int dest = dev_block_owner(d, nranks, v0);
  atomicAdd(&send_cnt[dest], 5);
}

__global__ void k_arb_pack_send(int loc, int v_lo, int nranks, const int* __restrict__ v0,
                                const int* __restrict__ target, const int64_t* __restrict__ score,
                                const int* __restrict__ loc_weight, int* __restrict__ send_cur,
                                int* __restrict__ send_buf) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = target[li];
  if (d < 0) return;
  int s = v_lo + li;
  int dest = dev_block_owner(d, nranks, v0);
  int pos = atomicAdd(&send_cur[dest], 5);
  uint64_t usc = (uint64_t)score[li];
  send_buf[pos + 0] = s;
  send_buf[pos + 1] = d;
  send_buf[pos + 2] = (int)(uint32_t)(usc & 0xffffffffULL);
  send_buf[pos + 3] = (int)(uint32_t)(usc >> 32);
  send_buf[pos + 4] = loc_weight[li];
}

__global__ void k_arb_recv_keys(int n_in, const int* __restrict__ recv_buf,
                                uint64_t* __restrict__ out_keys, int* __restrict__ out_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  int d = recv_buf[i * 5 + 1];
  uint32_t lo = (uint32_t)recv_buf[i * 5 + 2];
  uint32_t hi = (uint32_t)recv_buf[i * 5 + 3];
  int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
  // Encode (d asc, ~sc32 asc) -> sorts by target d asc, then high score first
  uint32_t sc32 = (sc > (int64_t)INT_MAX) ? (uint32_t)INT_MAX : (sc < 0 ? 0u : (uint32_t)sc);
  out_keys[i] = ((uint64_t)(uint32_t)d << 32) | (uint64_t)(~sc32);
  out_idx[i] = i;
}

__global__ void k_arb_accept_count(int n_in, int v_lo, int v_hi, int nranks, int c_max,
                                   const int* __restrict__ v0,
                                   const uint64_t* __restrict__ sorted_keys,
                                   const int* __restrict__ sorted_idx,
                                   const int* __restrict__ recv_buf,
                                   const int* __restrict__ loc_parent,
                                   const int* __restrict__ target,
                                   const int* __restrict__ loc_weight, int* __restrict__ acc_flag,
                                   int* __restrict__ conf_cnt) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_in) return;
  int d = (int)(uint32_t)(sorted_keys[pos] >> 32);
  if (pos > 0 && (int)(uint32_t)(sorted_keys[pos - 1] >> 32) == d) return;

  int end = pos + 1;
  while (end < n_in && (int)(uint32_t)(sorted_keys[end] >> 32) == d) ++end;

  if (d < v_lo || d >= v_hi) return;
  int d_li = d - v_lo;
  if (loc_parent[d_li] != d || target[d_li] >= 0) return;

  int64_t cap_w = loc_weight[d_li];
  for (int k = pos; k < end; ++k) {
    int ri = sorted_idx[k];
    int s = recv_buf[ri * 5 + 0];
    int ws = recv_buf[ri * 5 + 4];
    if (cap_w + (int64_t)ws > (int64_t)c_max) continue;
    acc_flag[ri] = 1;
    cap_w += (int64_t)ws;
    int dest = dev_block_owner(s, nranks, v0);
    atomicAdd(&conf_cnt[dest], 2);
  }
}

__global__ void k_arb_accept_pack(int n_in, int v_lo, int v_hi, int nranks,
                                  const int* __restrict__ v0, const int* __restrict__ acc_flag,
                                  const int* __restrict__ recv_buf, int* __restrict__ loc_weight,
                                  int* __restrict__ conf_cur, int* __restrict__ conf_buf) {
  int ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= n_in || !acc_flag[ri]) return;
  int s = recv_buf[ri * 5 + 0];
  int d = recv_buf[ri * 5 + 1];
  int ws = recv_buf[ri * 5 + 4];
  if (d >= v_lo && d < v_hi) atomicAdd(&loc_weight[d - v_lo], ws);
  int dest = dev_block_owner(s, nranks, v0);
  int pos = atomicAdd(&conf_cur[dest], 2);
  conf_buf[pos + 0] = s;
  conf_buf[pos + 1] = d;
}

__global__ void k_arb_apply_confirm(int n_conf, int v_lo, int v_hi, const int* __restrict__ conf,
                                    int* __restrict__ loc_parent, int* __restrict__ got_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_conf) return;
  int s = conf[i * 2 + 0];
  int d = conf[i * 2 + 1];
  if (s >= v_lo && s < v_hi) {
    loc_parent[s - v_lo] = d;
    atomicAdd(got_cnt, 1);
  }
}

// ---------- Fallback isolated local root pairing & contraction kernels ----------

__global__ void k_collect_iso_roots(int loc, int v_lo, int c_max,
                                    const int* __restrict__ loc_parent,
                                    const int* __restrict__ loc_weight, int* __restrict__ iso_cnt,
                                    int* __restrict__ iso_list) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  if (loc_parent[li] == v && loc_weight[li] * 2 <= c_max) {
    int p = atomicAdd(iso_cnt, 1);
    iso_list[p] = li;
  }
}

// Group disjoint local isolated roots into chunks of up to `group_sz` within `c_max`
__global__ void k_pair_iso_local(int n_iso, int v_lo, int group_sz, int c_max,
                                 const int* __restrict__ iso_list,
                                 const int* __restrict__ loc_comm_id, int* __restrict__ loc_parent,
                                 int* __restrict__ loc_weight) {
  int base = (blockIdx.x * blockDim.x + threadIdx.x) * group_sz;
  if (base + 1 >= n_iso) return;
  int root_li = iso_list[base];
  int root_g = v_lo + root_li;
  int64_t rw = (int64_t)loc_weight[root_li];
  int rc = loc_comm_id ? loc_comm_id[root_li] : 0;
  for (int j = 1; j < group_sz && base + j < n_iso; ++j) {
    int u_li = iso_list[base + j];
    if (loc_comm_id && loc_comm_id[u_li] != rc) continue;
    int64_t uw = (int64_t)loc_weight[u_li];
    if (rw + uw <= (int64_t)c_max) {
      loc_parent[u_li] = root_g;
      rw += uw;
    }
  }
  loc_weight[root_li] = (int)rw;
}

__global__ void k_mark_local_roots(int loc, int v_lo, const int* __restrict__ loc_parent,
                                   int* __restrict__ is_root) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) is_root[li] = (loc_parent[li] == (v_lo + li)) ? 1 : 0;
}

__global__ void k_assign_local_root_ids(int loc, int id_base, const int* __restrict__ is_root,
                                        const int64_t* __restrict__ root_slot_ptr,
                                        const int* __restrict__ loc_weight,
                                        int* __restrict__ loc_root_id,
                                        int* __restrict__ loc_vw_new) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (is_root[li]) {
    int slot = (int)root_slot_ptr[li];
    loc_root_id[li] = id_base + slot;
    int w = loc_weight[li];
    loc_vw_new[slot] = (w > 1) ? w : 1;
  } else {
    loc_root_id[li] = -1;
  }
}

__global__ void k_propagate_comm_id(int loc, const int* __restrict__ is_root,
                                    const int64_t* __restrict__ root_slot_ptr,
                                    const int* __restrict__ old_loc_comm,
                                    int* __restrict__ loc_comm_new) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && is_root[li]) loc_comm_new[(int)root_slot_ptr[li]] = old_loc_comm[li];
}

// ---------- Host orchestration helpers ----------

bool build_local_small_nets(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo,
                            int v_hi, int loc, LocalSmallNets* out) {
  cudaStream_t st = dc.stream;
  int max_small = std::min(g.tau_net, std::max(64, g.n / 4));
  int n_owned = (int)g.owned_ids.len;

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
  std::vector<int> rank_cnt;
  int loc_cnt = 0;
  if (!d_rank_cnt.download(rank_cnt) ||
      cudaMemcpyAsync(&loc_cnt, d_loc_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  std::vector<int> ship_disp((size_t)dc.nranks, 0);
  int n_ship = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    ship_disp[(size_t)r] = n_ship;
    if (r != dc.rank) n_ship += rank_cnt[(size_t)r];
  }

  ScratchBuf<int> d_loc_cur, d_loc_meta, d_loc_len, d_loc_src, d_loc_pins;
  ScratchBuf<int> d_ship_cur, d_ship_len, d_ship_src;
  gpu::DevBuf<int> d_ship_meta(dc), d_ship_pins(dc);  // NCCL send buffers
  ScratchBuf<int64_t> d_loc_off, d_ship_off;
  if (!d_loc_cur.ensure(1, st) ||
      cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
      !d_ship_cur.upload(ship_disp, st) || !d_loc_meta.ensure((size_t)loc_cnt * 2, st) ||
      !d_loc_len.ensure((size_t)loc_cnt, st) || !d_loc_src.ensure((size_t)loc_cnt, st) ||
      !d_ship_meta.ensure((size_t)n_ship * 2) || !d_ship_len.ensure((size_t)n_ship, st) ||
      !d_ship_src.ensure((size_t)n_ship, st)) {
    return false;
  }
  if (n_owned > 0 && g.n > 0) {
    k_fill_small_ship<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.n, dc.rank, dc.nranks, max_small, g.unit_net_w, g.owned_w.ptr, g.v0.ptr,
        g.owned_ptr.ptr, g.owned_data.ptr, d_loc_cur.ptr, d_loc_meta.ptr, d_loc_len.ptr,
        d_loc_src.ptr, d_ship_cur.ptr, d_ship_meta.ptr, d_ship_len.ptr, d_ship_src.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int64_t loc_tot_pins = 0, ship_tot_pins = 0;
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

  std::vector<int> send_meta_cnt((size_t)dc.nranks, 0), send_pin_cnt;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r != dc.rank) send_meta_cnt[(size_t)r] = rank_cnt[(size_t)r] * 2;
  }
  if (!compute_rank_pin_counts(st, dc.nranks, dc.rank, rank_cnt, ship_disp, d_ship_off.ptr,
                               &send_pin_cnt)) {
    return false;
  }

  gpu::DevBuf<int> d_recv_meta(dc), d_recv_pins(dc);
  std::vector<int> rmeta_cnt, rpin_cnt;
  if (!gpu::device_alltoallv(dc, d_ship_meta, send_meta_cnt, d_recv_meta, rmeta_cnt) ||
      !gpu::device_alltoallv(dc, d_ship_pins, send_pin_cnt, d_recv_pins, rpin_cnt)) {
    return false;
  }
  d_ship_meta.reset();
  d_ship_pins.reset();

  int recv_cnt = (int)(d_recv_meta.len / 2);
  int m_tot = loc_cnt + recv_cnt;
  out->n_nets = m_tot;
  if (m_tot == 0) {
    std::vector<int64_t> z_v((size_t)loc + 1, 0);
    return out->e_ptr.upload(std::vector<int64_t>{0}, st) && out->v_ptr.upload(z_v, st);
  }

  ScratchBuf<int> d_all_meta, d_all_len;
  size_t recv_tot_pins = d_recv_pins.len;
  size_t tot_pins = (size_t)loc_tot_pins + recv_tot_pins;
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
  k_unpack_small_meta<<<grid_for(m_tot), kBlockSize, 0, st>>>(m_tot, d_all_meta.ptr, d_all_len.ptr,
                                                              out->e_add.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_all_len.ptr, m_tot, &out->e_ptr, nullptr)) {
    return false;
  }

  // Build local vertex -> small net incidence (v_ptr, v_nets) via CUB sort+unique
  if (loc == 0 || tot_pins == 0) {
    std::vector<int64_t> z_v((size_t)loc + 1, 0);
    return out->v_ptr.upload(z_v, st);
  }
  ScratchBuf<uint64_t> d_vkeys, d_vuniq;
  if (!d_vkeys.ensure(tot_pins, st)) return false;
  k_small_emit_inc_keys<<<grid_for((int64_t)tot_pins), kBlockSize, 0, st>>>(
      (int64_t)tot_pins, m_tot, v_lo, v_hi, out->e_ptr.ptr, out->e_pins.ptr, d_vkeys.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  int64_t n_vuniq = 0;
  if (!cub_sort_unique_u64(st, (int64_t)tot_pins, d_vkeys.ptr, &d_vuniq, &n_vuniq,
                           /*trim_invalid=*/true)) {
    return false;
  }
  if (n_vuniq <= 0) {
    std::vector<int64_t> z_v((size_t)loc + 1, 0);
    return out->v_ptr.upload(z_v, st);
  }

  ScratchBuf<int> d_vdeg;
  if (!d_vdeg.ensure((size_t)loc, st) ||
      cudaMemsetAsync(d_vdeg.ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess ||
      !out->v_nets.ensure((size_t)n_vuniq, st)) {
    return false;
  }
  k_extract_v_inc<<<grid_for(n_vuniq), kBlockSize, 0, st>>>(n_vuniq, loc, d_vuniq.ptr, d_vdeg.ptr,
                                                            out->v_nets.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  return build_csr_ptr_from_i32(st, d_vdeg.ptr, loc, &out->v_ptr, nullptr);
}

bool propose_hub_anchors(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo,
                         int v_hi, int loc, int c_max, uint64_t seed, int round_id, bool has_comm,
                         const gpu::DevBuf<int>& d_loc_parent, const gpu::DevBuf<int>& d_loc_weight,
                         const int* pweight_ext, const int* pcomm_ext, ScratchBuf<int>* d_target,
                         ScratchBuf<int64_t>* d_score) {
  int n_hubs = (int)g.hub_ids.len;
  int any_hubs = (n_hubs > 0) ? 1 : 0;
  if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_hubs, 1, MPI_INT, MPI_MAX, dc.comm);
  if (!any_hubs) return true;

  cudaStream_t st = dc.stream;
  const int* loc_comm_ptr = (has_comm && g.comm_id.len == (size_t)loc) ? g.comm_id.ptr : nullptr;

  ScratchBuf<int> d_loc_anc6;
  if (n_hubs > 0) {
    if (!d_loc_anc6.ensure((size_t)n_hubs * 6, st)) return false;
    int wblocks = (n_hubs + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_hub_local_anchors<<<wblocks, kWarpThreads, 0, st>>>(
        n_hubs, v_lo, v_hi, seed, round_id, g.hub_ptr.ptr, g.hub_data.ptr, d_loc_parent.ptr,
        pweight_ext, pcomm_ext, d_loc_anc6.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  ScratchBuf<int> d_hub_anc6;
  if (dc.nranks <= 1) {
    d_hub_anc6 = std::move(d_loc_anc6);
  } else {
    ScratchBuf<int> d_scnt;
    if (!d_scnt.ensure((size_t)dc.nranks, st) ||
        cudaMemsetAsync(d_scnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (n_hubs > 0) {
      k_hub_count_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, dc.nranks, g.hub_owner.ptr,
                                                                d_scnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    std::vector<int> h_cnt;
    if (!d_scnt.download(h_cnt)) return false;
    std::vector<int> sdisp((size_t)dc.nranks, 0);
    std::vector<int64_t> send_cnt7((size_t)dc.nranks, 0), send_cnt6((size_t)dc.nranks, 0),
        recv_cnt7, reply_sc6((size_t)dc.nranks, 0);
    int tot_hubs_send = 0;
    for (int r = 0; r < dc.nranks; ++r) {
      sdisp[(size_t)r] = tot_hubs_send;
      tot_hubs_send += h_cnt[(size_t)r];
      send_cnt7[(size_t)r] = (int64_t)h_cnt[(size_t)r] * 7;
      send_cnt6[(size_t)r] = (int64_t)h_cnt[(size_t)r] * 6;
    }

    ScratchBuf<int> d_scur, d_send_order;
    gpu::DevBuf<int> d_sbuf(dc), d_rbuf(dc);
    if (!d_scur.upload(sdisp, st) || !d_send_order.ensure((size_t)tot_hubs_send, st) ||
        !d_sbuf.ensure((size_t)tot_hubs_send * 7)) {
      return false;
    }
    if (n_hubs > 0 && tot_hubs_send > 0) {
      k_hub_pack_send7<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, dc.nranks, g.hub_ids.ptr, g.hub_owner.ptr, d_loc_anc6.ptr, d_scur.ptr,
          d_send_order.ptr, d_sbuf.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!gpu::device_alltoallv(dc, d_sbuf, send_cnt7, d_rbuf, recv_cnt7)) return false;
    d_sbuf.reset();

    int n_in = (int)(d_rbuf.len / 7);
    for (int r = 0; r < dc.nranks; ++r) reply_sc6[(size_t)r] = (recv_cnt7[(size_t)r] / 7) * 6;
    gpu::DevBuf<int> d_reply6(dc), d_back6(dc);
    if (n_in > 0) {
      ScratchBuf<uint64_t> d_k0, d_k1;
      ScratchBuf<int> d_i0, d_i1;
      if (!d_k0.ensure((size_t)n_in, st) || !d_i0.ensure((size_t)n_in, st) ||
          !d_reply6.ensure((size_t)n_in * 6)) {
        return false;
      }
      k_hub_recv_keys7<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, d_rbuf.ptr, d_k0.ptr, d_i0.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_pairs_u64_i32(st, n_in, d_k0.ptr, &d_k1, d_i0.ptr, &d_i1)) {
        return false;
      }
      k_hub_merge_reply6<<<grid_for(n_in), kBlockSize, 0, st>>>(
          n_in, seed, round_id, d_k1.ptr, d_i1.ptr, d_rbuf.ptr, d_reply6.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_rbuf.reset();

    if (!gpu::device_alltoallv_known(dc, d_reply6, reply_sc6, send_cnt6, d_back6)) return false;
    d_reply6.reset();

    if (n_hubs > 0 && tot_hubs_send > 0 && d_back6.len == (size_t)tot_hubs_send * 6) {
      if (!d_hub_anc6.ensure((size_t)n_hubs * 6, st)) return false;
      k_hub_unpack_reply6<<<grid_for(tot_hubs_send), kBlockSize, 0, st>>>(
          tot_hubs_send, d_send_order.ptr, d_back6.ptr, d_hub_anc6.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  int64_t tot_hp = (int64_t)g.hub_data.len;
  if (n_hubs > 0 && tot_hp > 0 && loc > 0 && d_hub_anc6.len == (size_t)n_hubs * 6) {
    k_hub_apply_anchors<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
        tot_hp, n_hubs, v_lo, v_hi, c_max, seed, round_id, g.unit_net_w, g.hub_w.ptr,
        g.hub_size.ptr, g.hub_ptr.ptr, g.hub_data.ptr, d_hub_anc6.ptr, d_loc_parent.ptr,
        d_loc_weight.ptr, loc_comm_ptr, d_target->ptr, d_score->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool arbitrate_round_gpu(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int loc,
                         int v_lo, int v_hi, int c_max, const ScratchBuf<int>& d_target,
                         const ScratchBuf<int64_t>& d_score, gpu::DevBuf<int>* d_loc_parent,
                         gpu::DevBuf<int>* d_loc_weight, int* out_got) {
  cudaStream_t st = dc.stream;
  ScratchBuf<int> d_send_cnt;
  if (!d_send_cnt.ensure((size_t)dc.nranks, st) ||
      cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_arb_count_send<<<grid_for(loc), kBlockSize, 0, st>>>(loc, dc.nranks, g.v0.ptr, d_target.ptr,
                                                           d_send_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  std::vector<int> send_cnt;
  if (!d_send_cnt.download(send_cnt)) return false;

  std::vector<int> sdisp((size_t)dc.nranks, 0);
  int tot_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = tot_send;
    tot_send += send_cnt[(size_t)r];
  }
  ScratchBuf<int> d_send_cur;
  gpu::DevBuf<int> d_send_buf(dc);  // NCCL send buffer
  if (!d_send_cur.upload(sdisp, st) || !d_send_buf.ensure((size_t)tot_send)) return false;
  if (loc > 0 && tot_send > 0) {
    k_arb_pack_send<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, dc.nranks, g.v0.ptr,
                                                          d_target.ptr, d_score.ptr,
                                                          d_loc_weight->ptr, d_send_cur.ptr,
                                                          d_send_buf.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  gpu::DevBuf<int> d_recv_buf(dc);
  std::vector<int> recv_cnt;
  if (!gpu::device_alltoallv(dc, d_send_buf, send_cnt, d_recv_buf, recv_cnt)) return false;
  d_send_buf.reset();

  int n_in = (int)(d_recv_buf.len / 5);
  ScratchBuf<int> d_conf_cnt, d_acc_flag;
  if (!d_conf_cnt.ensure((size_t)dc.nranks, st) ||
      cudaMemsetAsync(d_conf_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (n_in > 0) {
    ScratchBuf<uint64_t> d_k0, d_k1;
    ScratchBuf<int> d_i0, d_i1;
    if (!d_k0.ensure((size_t)n_in, st) || !d_i0.ensure((size_t)n_in, st) ||
        !d_acc_flag.ensure((size_t)n_in, st) ||
        cudaMemsetAsync(d_acc_flag.ptr, 0, (size_t)n_in * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_arb_recv_keys<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, d_recv_buf.ptr, d_k0.ptr,
                                                           d_i0.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_in, d_k0.ptr, &d_k1, d_i0.ptr, &d_i1)) {
      return false;
    }
    k_arb_accept_count<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, v_lo, v_hi, dc.nranks, c_max, g.v0.ptr, d_k1.ptr, d_i1.ptr, d_recv_buf.ptr,
        d_loc_parent->ptr, d_target.ptr, d_loc_weight->ptr, d_acc_flag.ptr, d_conf_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  std::vector<int> conf_cnt;
  if (!d_conf_cnt.download(conf_cnt)) return false;
  std::vector<int> cdisp((size_t)dc.nranks, 0);
  int tot_conf = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    cdisp[(size_t)r] = tot_conf;
    tot_conf += conf_cnt[(size_t)r];
  }
  ScratchBuf<int> d_conf_cur;
  gpu::DevBuf<int> d_conf_send(dc);  // NCCL send buffer
  if (!d_conf_cur.upload(cdisp, st) || !d_conf_send.ensure((size_t)tot_conf)) return false;
  if (n_in > 0 && tot_conf > 0) {
    k_arb_accept_pack<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, v_lo, v_hi, dc.nranks, g.v0.ptr, d_acc_flag.ptr, d_recv_buf.ptr, d_loc_weight->ptr,
        d_conf_cur.ptr, d_conf_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_recv_buf.reset();

  gpu::DevBuf<int> d_conf_recv(dc);
  std::vector<int> conf_rcnt;
  if (!gpu::device_alltoallv(dc, d_conf_send, conf_cnt, d_conf_recv, conf_rcnt)) return false;
  d_conf_send.reset();

  int n_conf = (int)(d_conf_recv.len / 2);
  int got_loc = 0;
  if (n_conf > 0) {
    ScratchBuf<int> d_got;
    if (!d_got.ensure(1, st) || cudaMemsetAsync(d_got.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_arb_apply_confirm<<<grid_for(n_conf), kBlockSize, 0, st>>>(
        n_conf, v_lo, v_hi, d_conf_recv.ptr, d_loc_parent->ptr, d_got.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&got_loc, d_got.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  d_conf_recv.reset();

  int got_all = got_loc;
  if (dc.nranks > 1) MPI_Allreduce(&got_loc, &got_all, 1, MPI_INT, MPI_SUM, dc.comm);

  // Maintain flat-root invariant in 1 sparse gather hop (zero [n] Allgatherv!):
  // Before the round every parent[x] was a root; after the round targets remained roots, so
  // parent[parent[x]] is guaranteed to be a root globally.
  if (got_all > 0) {
    gpu::DevBuf<int> d_p_flat(dc);
    if (!d_p_flat.ensure((size_t)loc) ||
        !gpu::device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, g.v0, *d_loc_parent, d_loc_parent->ptr,
                                   loc, -1, d_p_flat.ptr)) {
      return false;
    }
    *d_loc_parent = std::move(d_p_flat);
  }

  *out_got = got_all;
  return true;
}

// ---------- GPU Modularity-Weighted Label Propagation Kernels (zero [n] arrays!) ----------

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
  if (i >= n_rem || !is_head[i]) return;
  uint64_t ck = skeys[i];
  int64_t sum = 0;
  for (int j = i; j < n_rem && skeys[j] == ck; ++j) sum += loc_deg[sli[j]];
  int slot = (int)slot_ptr[i];
  out_c[slot] = (int)(uint32_t)ck;
  out_vol[slot] = sum;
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

__global__ void k_lp_modularity_warp(
    int loc, int v_lo, int v_hi, int n, int ext_len, const int* __restrict__ rem_c_gid,
    const int64_t* __restrict__ rem_c_vol, int n_rem_c, int sweep, uint64_t seed,
    double inv_tot_vol, const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
    const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ e_add, const int64_t* __restrict__ loc_deg,
    const int* __restrict__ comm_ext, const int64_t* __restrict__ loc_cvol,
    int* __restrict__ out_loc_comm) {
  __shared__ int sm_keys[kWarpsPerBlock][kWarpHashSlots];
  __shared__ unsigned long long sm_vals[kWarpsPerBlock][kWarpHashSlots];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kWarpsPerBlock + wid;
  if (li >= loc) return;

  int v = v_lo + li;
  int cur_c = comm_ext[li];
  int64_t nb = v_ptr[li], ne = v_ptr[li + 1];
  // Update half of vertices per sweep based on parity of (dev_mix64(v, seed) + sweep)
  if (nb >= ne || (((dev_mix64(v, seed) + (uint64_t)sweep) & 1ULL) != 0ULL)) {
    if (lane == 0) out_loc_comm[li] = cur_c;
    return;
  }

  for (int s = lane; s < kWarpHashSlots; s += 32) {
    sm_keys[wid][s] = -1;
    sm_vals[wid][s] = 0ULL;
  }
  __syncwarp();

  int64_t deg = ne - nb;
  int64_t step = (deg > 128) ? (deg / 128) : 1;
  int64_t off0 = (step > 1) ? (int64_t)(dev_mix64(v, seed + (uint64_t)sweep) % (uint64_t)step) : 0;
  for (int64_t ti = nb + off0; ti < ne; ti += step) {
    int e = v_nets[ti];
    int64_t add = e_add[e];
    if (add <= 0) continue;
    int64_t pb = e_ptr[e], pe = e_ptr[e + 1];
    for (int64_t p = pb + lane; p < pe; p += 32) {
      int eu = e_pins[p];
      if (eu == li || eu < 0 || eu >= ext_len) continue;
      int c = comm_ext[eu];
      if (c < 0 || c >= n) continue;
      uint32_t slot = ((uint32_t)c * 2654435761u) & (uint32_t)(kWarpHashSlots - 1);
      for (int probe = 0; probe < 12; ++probe) {
        int old = atomicCAS(&sm_keys[wid][slot], -1, c);
        if (old == -1 || old == c) {
          atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
          break;
        }
        slot = (slot + 1u) & (uint32_t)(kWarpHashSlots - 1);
      }
    }
  }
  __syncwarp();

  double dv = (double)loc_deg[li];
  double scale = (step > 1) ? (double)step : 1.0;
  int best_c = cur_c;
  int64_t cur_vol_val =
      dev_lookup_attr<int64_t>(cur_c, v_lo, v_hi, loc_cvol, rem_c_gid, rem_c_vol, n_rem_c, 0LL);
  int64_t vol_diff = cur_vol_val - loc_deg[li];
  double cur_vol_adj = (double)(vol_diff > 0 ? vol_diff : 0);
  double best_q = -dv * cur_vol_adj * inv_tot_vol;

  for (int s = lane; s < kWarpHashSlots; s += 32) {
    int c = sm_keys[wid][s];
    if (c >= 0) {
      double sc = (double)sm_vals[wid][s] * scale;
      double vc = (c == cur_c)
                      ? cur_vol_adj
                      : (double)dev_lookup_attr<int64_t>(c, v_lo, v_hi, loc_cvol, rem_c_gid,
                                                         rem_c_vol, n_rem_c, 0LL);
      double q = sc - dv * vc * inv_tot_vol;
      if (q > best_q + 1e-9 ||
          (fabs(q - best_q) <= 1e-9 &&
           dev_mix64(c, seed ^ (uint64_t)sweep) < dev_mix64(best_c, seed ^ (uint64_t)sweep))) {
        best_c = c;
        best_q = q;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    double oq = __shfl_down_sync(0xffffffffu, best_q, off);
    if (oq > best_q + 1e-9 ||
        (fabs(oq - best_q) <= 1e-9 &&
         dev_mix64(oc, seed ^ (uint64_t)sweep) < dev_mix64(best_c, seed ^ (uint64_t)sweep))) {
      best_c = oc;
      best_q = oq;
    }
  }
  if (lane == 0) out_loc_comm[li] = best_c;
}

}  // namespace

namespace gpu {

bool device_detect_communities(const DeviceComm& dc, DeviceDistGraph* g, int sweeps,
                               uint64_t seed) {
  if (!g || g->n < 4096 || g->nnets <= 0 || sweeps <= 0) return true;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  LocalSmallNets sn;
  if (!build_local_small_nets(dc, *g, v_lo, v_hi, loc, &sn)) return false;

  int any_nets = (sn.n_nets > 0) ? 1 : 0;
  if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_nets, 1, MPI_INT, MPI_MAX, dc.comm);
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
    k_remap_pins_to_ext<<<grid_for((int64_t)sn.e_pins.len), kBlockSize, 0, st>>>(
        (int64_t)sn.e_pins.len, g->n, v_lo, v_hi, loc, sn_halo.ghost_gid.ptr, sn_halo.n_ghost,
        sn.e_pins.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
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
      // Sparse owner-routed remote community volume aggregation (zero [n] Allreduce!)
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
          if (!d_send_c.ensure((size_t)n_uc) || !d_send_v.ensure((size_t)n_uc)) return false;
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
      int wblocks = (loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
      k_lp_modularity_warp<<<wblocks, kWarpThreads, 0, st>>>(
          loc, v_lo, v_hi, g->n, lp_ext_len, d_rem_c_gid.ptr, d_rem_c_vol.ptr, n_rem_c, sw, seed,
          inv_tot_vol, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr, sn.e_pins.ptr, sn.e_add.ptr,
          d_loc_deg.ptr, comm_ext_ptr, d_loc_cvol.ptr, d_loc_comm_next.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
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

bool device_coarsen_once(const DeviceComm& dc, const DeviceDistGraph& g,
                         const CoarsenParams& params, CoarsenOutput* out) {
  if (!out) return false;
  CoarsenOutput res;
  if (g.n <= 2) {
    res.ncoarse = g.n;
    res.shrunk = false;
    *out = std::move(res);
    return true;
  }

  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  bool has_comm = g.has_comm_id;
  if (!has_comm) {
    int lc = (g.comm_id.len > 0) ? 1 : 0;
    int ac = lc;
    if (dc.nranks > 1) MPI_Allreduce(&lc, &ac, 1, MPI_INT, MPI_MAX, dc.comm);
    has_comm = (ac != 0);
  }
  const int* loc_comm_ptr = (has_comm && g.comm_id.len == (size_t)loc) ? g.comm_id.ptr : nullptr;

  DevBuf<int> d_loc_parent(dc), d_loc_weight(dc);
  if (!d_loc_parent.ensure((size_t)loc) || !d_loc_weight.ensure((size_t)loc)) return false;
  if (loc > 0) {
    k_init_pw_loc<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, g.vw.ptr, d_loc_parent.ptr,
                                                        d_loc_weight.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  LocalSmallNets sn;
  if (!build_local_small_nets(dc, g, v_lo, v_hi, loc, &sn)) return false;

  // Build one sparse peer-to-peer halo covering all remote pins in sn.e_pins U g.owned_data,
  // then remap transient sn.e_pins in-place to extended indices [0..loc+n_ghost) (zero bsearch!).
  DeviceVertexHalo coarsen_halo;
  if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, sn.e_pins.ptr, (int64_t)sn.e_pins.len,
                         &coarsen_halo, g.owned_data.ptr, (int64_t)g.owned_data.len)) {
    return false;
  }
  const int n_ghost = (dc.nranks > 1) ? coarsen_halo.n_ghost : 0;
  const int ext_len = loc + n_ghost;
  const int* ghost_gid_ptr = (dc.nranks > 1) ? coarsen_halo.ghost_gid.ptr : nullptr;
  if (dc.nranks > 1 && sn.e_pins.len > 0) {
    k_remap_pins_to_ext<<<grid_for((int64_t)sn.e_pins.len), kBlockSize, 0, st>>>(
        (int64_t)sn.e_pins.len, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, sn.e_pins.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int lvl_merges = 0;
  for (int pass = 0; pass < 3; ++pass) {
    int round_id = params.pass_seed * 17 + pass;
    bool sink_first = (pass >= 1 && lvl_merges * 4 < g.n);

    // Materialize direct-indexed parent_ext, pweight_ext, pcomm_ext [0..ext_len) once per pass
    // so inner pin loops perform zero binary searches.
    DevBuf<int> d_parent_ext(dc), d_pweight_halo(dc);
    ScratchBuf<int> d_pw_ext, d_pc_ext;
    const int* parent_ext_ptr = d_loc_parent.ptr;
    const int* pweight_ext_ptr = d_loc_weight.ptr;
    const int* pcomm_ext_ptr = loc_comm_ptr;

    if (dc.nranks <= 1) {
      if (pass >= 1 && loc > 0) {
        if (!d_pw_ext.ensure((size_t)loc, st)) return false;
        if (has_comm && !d_pc_ext.ensure((size_t)loc, st)) return false;
        k_materialize_parent_attrs<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, v_lo, v_hi, d_loc_parent.ptr, d_loc_weight.ptr, loc_comm_ptr, nullptr, nullptr,
            nullptr, 0, params.c_max + 1, d_pw_ext.ptr, has_comm ? d_pc_ext.ptr : nullptr);
        if (cudaGetLastError() != cudaSuccess) return false;
        pweight_ext_ptr = d_pw_ext.ptr;
        pcomm_ext_ptr = has_comm ? d_pc_ext.ptr : nullptr;
      }
    } else if (pass == 0) {
      // Pass 0 fast path: d_loc_parent[li] == v_lo + li identically -> zero NCCL for parent_ext,
      // and direct halo pull for (weight, comm_id) with zero sort/unique/gather!
      if (!d_parent_ext.ensure((size_t)ext_len)) return false;
      if (ext_len > 0) {
        k_init_pass0_parent_ext<<<grid_for(ext_len), kBlockSize, 0, st>>>(
            ext_len, v_lo, loc, ghost_gid_ptr, d_parent_ext.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      parent_ext_ptr = d_parent_ext.ptr;
      if (!has_comm) {
        if (!device_halo_pull(dc, coarsen_halo, d_loc_weight, &d_pweight_halo)) return false;
        pweight_ext_ptr = d_pweight_halo.ptr;
        pcomm_ext_ptr = nullptr;
      } else {
        DevBuf<int64_t> d_loc_wc(dc), d_wc_ext(dc);
        if (!d_loc_wc.ensure((size_t)loc)) return false;
        if (loc > 0) {
          k_pack_i32_pair_to_i64<<<grid_for(loc), kBlockSize, 0, st>>>(
              loc, d_loc_weight.ptr, loc_comm_ptr, d_loc_wc.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!device_halo_pull(dc, coarsen_halo, d_loc_wc, &d_wc_ext)) return false;
        if (!d_pw_ext.ensure((size_t)ext_len, st) || !d_pc_ext.ensure((size_t)ext_len, st)) {
          return false;
        }
        if (ext_len > 0) {
          k_unpack_i64_to_i32_pair<<<grid_for(ext_len), kBlockSize, 0, st>>>(
              ext_len, d_wc_ext.ptr, d_pw_ext.ptr, d_pc_ext.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        pweight_ext_ptr = d_pw_ext.ptr;
        pcomm_ext_ptr = d_pc_ext.ptr;
      }
    } else {
      if (!device_halo_pull(dc, coarsen_halo, d_loc_parent, &d_parent_ext)) return false;
      parent_ext_ptr = d_parent_ext.ptr;

      ScratchBuf<int> d_rem_r_gid, d_rem_r_w;
      ScratchBuf<int64_t> d_rem_r_wc;
      int n_rem_r = 0;
      if (!extract_unique_remote_gids(st, g.n, v_lo, v_hi, d_parent_ext.ptr, ext_len, &d_rem_r_gid,
                                      &n_rem_r)) {
        return false;
      }
      if (!has_comm) {
        if (n_rem_r > 0 && !d_rem_r_w.ensure((size_t)n_rem_r, st)) return false;
        if (!device_gather_sorted_unique(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_weight,
                                         d_rem_r_gid.ptr, n_rem_r, params.c_max + 1,
                                         d_rem_r_w.ptr)) {
          return false;
        }
      } else {
        DevBuf<int64_t> d_loc_wc(dc);
        if (!d_loc_wc.ensure((size_t)loc)) return false;
        if (loc > 0) {
          k_pack_i32_pair_to_i64<<<grid_for(loc), kBlockSize, 0, st>>>(
              loc, d_loc_weight.ptr, loc_comm_ptr, d_loc_wc.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (n_rem_r > 0 && !d_rem_r_wc.ensure((size_t)n_rem_r, st)) return false;
        int64_t def_wc =
            (int64_t)(((uint64_t)(uint32_t)(params.c_max + 1) << 32) | (uint64_t)(uint32_t)(-1));
        if (!device_gather_sorted_unique_i64(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_wc,
                                             d_rem_r_gid.ptr, n_rem_r, def_wc, d_rem_r_wc.ptr)) {
          return false;
        }
      }

      if (!d_pw_ext.ensure((size_t)ext_len, st)) return false;
      if (has_comm && !d_pc_ext.ensure((size_t)ext_len, st)) return false;
      if (ext_len > 0) {
        k_materialize_parent_attrs<<<grid_for(ext_len), kBlockSize, 0, st>>>(
            ext_len, v_lo, v_hi, d_parent_ext.ptr, d_loc_weight.ptr, loc_comm_ptr, d_rem_r_gid.ptr,
            has_comm ? nullptr : d_rem_r_w.ptr, has_comm ? d_rem_r_wc.ptr : nullptr, n_rem_r,
            params.c_max + 1, d_pw_ext.ptr, has_comm ? d_pc_ext.ptr : nullptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      pweight_ext_ptr = d_pw_ext.ptr;
      pcomm_ext_ptr = has_comm ? d_pc_ext.ptr : nullptr;
    }

    ScratchBuf<int> d_root_deg;
    if (!d_root_deg.ensure((size_t)loc, st) ||
        (loc > 0 && cudaMemsetAsync(d_root_deg.ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess)) {
      return false;
    }
    if (loc > 0) {
      k_count_root_members<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, v_hi, params.c_max, params.seed, round_id, d_loc_parent.ptr, d_loc_weight.ptr,
          d_root_deg.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    ScratchBuf<int64_t> d_root_ptr;
    int64_t n_root_mem64 = 0;
    if (!build_csr_ptr_from_i32(st, d_root_deg.ptr, loc, &d_root_ptr, &n_root_mem64)) return false;
    int n_root_mem = (int)n_root_mem64;

    ScratchBuf<int> d_root_cur, d_root_members;
    if (!d_root_cur.ensure((size_t)loc, st) || !d_root_members.ensure((size_t)n_root_mem, st)) {
      return false;
    }
    if (loc > 0 && n_root_mem > 0) {
      k_copy_i64_to_i32<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_root_ptr.ptr, d_root_cur.ptr);
      k_fill_root_members<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, v_hi, params.c_max, params.seed, round_id, d_loc_parent.ptr, d_loc_weight.ptr,
          d_root_cur.ptr, d_root_members.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    ScratchBuf<int> d_target;
    ScratchBuf<int64_t> d_score;
    if (!d_target.ensure((size_t)loc, st) || !d_score.ensure((size_t)loc, st) ||
        (loc > 0 &&
         (cudaMemsetAsync(d_target.ptr, 0xff, (size_t)loc * sizeof(int), st) != cudaSuccess ||
          cudaMemsetAsync(d_score.ptr, 0, (size_t)loc * sizeof(int64_t), st) != cudaSuccess))) {
      return false;
    }

    if (loc > 0 && sn.n_nets > 0 && n_root_mem > 0) {
      ScratchBuf<int> d_act_flag;
      ScratchBuf<int64_t> d_act_slot;
      if (!d_act_flag.ensure((size_t)loc, st)) return false;
      k_mark_active_roots<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_root_ptr.ptr,
                                                                d_act_flag.ptr);
      int64_t n_act64 = 0;
      if (!build_csr_ptr_from_i32(st, d_act_flag.ptr, loc, &d_act_slot, &n_act64)) return false;
      int n_act = (int)n_act64;
      if (n_act > 0) {
        ScratchBuf<int> d_act_li, d_ovf_cnt, d_ovf_li;
        if (!d_act_li.ensure((size_t)n_act, st) || !d_ovf_cnt.ensure(1, st) ||
            !d_ovf_li.ensure((size_t)n_act, st) ||
            cudaMemsetAsync(d_ovf_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
          return false;
        }
        k_scatter_active_list<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_act_flag.ptr,
                                                                    d_act_slot.ptr, d_act_li.ptr);
        int wblocks = (n_act + kWarpsPerBlock - 1) / kWarpsPerBlock;
        k_propose_root_warp<<<wblocks, kWarpThreads, 0, st>>>(
            n_act, d_act_li.ptr, v_lo, ext_len, params.c_max, params.seed, round_id, sink_first,
            d_root_ptr.ptr, d_root_members.ptr, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr,
            sn.e_pins.ptr, sn.e_add.ptr, parent_ext_ptr, pweight_ext_ptr, pcomm_ext_ptr,
            d_loc_weight.ptr, loc_comm_ptr, d_target.ptr, d_score.ptr, d_ovf_cnt.ptr, d_ovf_li.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;

        int n_ovf = 0;
        if (cudaMemcpyAsync(&n_ovf, d_ovf_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
        if (n_ovf > 0) {
          k_propose_root_cta<<<n_ovf, kBlockSize, 0, st>>>(
              n_ovf, d_ovf_li.ptr, v_lo, ext_len, params.c_max, params.seed, round_id, sink_first,
              d_root_ptr.ptr, d_root_members.ptr, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr,
              sn.e_pins.ptr, sn.e_add.ptr, parent_ext_ptr, pweight_ext_ptr, pcomm_ext_ptr,
              d_loc_weight.ptr, loc_comm_ptr, d_target.ptr, d_score.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }

    // Large-owned and sharded-hub fallback anchor proposals for unmatched roots
    if (g.owned_ids.len > 0 && loc > 0) {
      int max_small = std::min(g.tau_net, std::max(64, g.n / 4));
      k_anchor_large_owned<<<grid_for((int64_t)g.owned_ids.len), kBlockSize, 0, st>>>(
          (int)g.owned_ids.len, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, params.c_max,
          max_small, params.seed, round_id, g.unit_net_w, g.owned_w.ptr, g.owned_ptr.ptr,
          g.owned_data.ptr, parent_ext_ptr, pweight_ext_ptr, pcomm_ext_ptr, d_loc_weight.ptr,
          loc_comm_ptr, d_target.ptr, d_score.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!propose_hub_anchors(dc, g, v_lo, v_hi, loc, params.c_max, params.seed, round_id, has_comm,
                             d_loc_parent, d_loc_weight, pweight_ext_ptr, pcomm_ext_ptr, &d_target,
                             &d_score)) {
      return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    d_parent_ext.reset();
    d_pweight_halo.reset();

    int got = 0;
    if (!arbitrate_round_gpu(dc, g, loc, v_lo, v_hi, params.c_max, d_target, d_score, &d_loc_parent,
                             &d_loc_weight, &got)) {
      return false;
    }
    lvl_merges += got;
    if (got == 0 && (pass >= 2 || lvl_merges * 4 >= g.n)) break;
  }
  sn = LocalSmallNets{};
  coarsen_halo.reset();

  // Pair remaining small isolated local roots so stalled passes still shrink
  if (lvl_merges * 8 < g.n) {
    int n_iso = 0;
    if (loc >= 2) {
      ScratchBuf<int> d_iso_cnt, d_iso_list;
      if (!d_iso_cnt.ensure(1, st) ||
          cudaMemsetAsync(d_iso_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
          !d_iso_list.ensure((size_t)loc, st)) {
        return false;
      }
      k_collect_iso_roots<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, params.c_max, d_loc_parent.ptr, d_loc_weight.ptr, d_iso_cnt.ptr,
          d_iso_list.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(&n_iso, d_iso_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
              cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      if (n_iso >= 2) {
        int group_sz =
            ((int64_t)lvl_merges * 32 < (int64_t)g.n) ? std::max(2, std::min(32, params.c_max)) : 2;
        int n_groups = (n_iso + group_sz - 1) / group_sz;
        k_pair_iso_local<<<grid_for(n_groups), kBlockSize, 0, st>>>(
            n_iso, v_lo, group_sz, params.c_max, d_iso_list.ptr, loc_comm_ptr, d_loc_parent.ptr,
            d_loc_weight.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    int any_iso = (loc >= 2 && n_iso >= 2) ? 1 : 0;
    if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_iso, 1, MPI_INT, MPI_MAX, dc.comm);
    if (any_iso) {
      // 1-hop flat-root compression so any remote vertex pointing at a paired root updates
      DevBuf<int> d_p_flat(dc);
      if (!d_p_flat.ensure((size_t)loc) ||
          !device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_parent, d_loc_parent.ptr,
                                loc, -1, d_p_flat.ptr)) {
        return false;
      }
      d_loc_parent = std::move(d_p_flat);
    }
  }

  // Assign contiguous coarse IDs per rank + local new vw entirely on GPU (zero [n] Allgatherv!)
  ScratchBuf<int> d_is_root;
  ScratchBuf<int64_t> d_rslot_ptr;
  int64_t loc_roots64 = 0;
  if (loc > 0) {
    if (!d_is_root.ensure((size_t)loc, st)) return false;
    k_mark_local_roots<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, d_loc_parent.ptr,
                                                             d_is_root.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_is_root.ptr, loc, &d_rslot_ptr, &loc_roots64)) {
      return false;
    }
  }
  int loc_roots = (int)loc_roots64;
  std::vector<int> root_cnts((size_t)dc.nranks, loc_roots);
  if (dc.nranks > 1 &&
      MPI_Allgather(&loc_roots, 1, MPI_INT, root_cnts.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  std::vector<int> v0_new((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r)
    v0_new[(size_t)r + 1] = v0_new[(size_t)r] + root_cnts[(size_t)r];
  int ncoarse = v0_new[(size_t)dc.nranks];

  res.ncoarse = ncoarse;
  res.shrunk = (ncoarse < g.n && ncoarse > 0);
  if (!res.shrunk) {
    *out = std::move(res);
    return true;
  }

  DevBuf<int> d_loc_rid(dc), d_loc_vw_new(dc), d_v0_new(dc);
  if (!d_loc_rid.ensure((size_t)loc) || !d_loc_vw_new.ensure((size_t)loc_roots) ||
      !d_v0_new.upload(v0_new) || !res.coarse_of.ensure((size_t)loc)) {
    return false;
  }
  if (loc > 0) {
    k_assign_local_root_ids<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v0_new[(size_t)dc.rank], d_is_root.ptr, d_rslot_ptr.ptr, d_loc_weight.ptr,
        d_loc_rid.ptr, d_loc_vw_new.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_rid, d_loc_parent.ptr, loc, -1,
                            res.coarse_of.ptr)) {
    return false;
  }

  d_loc_parent.reset();
  d_loc_weight.reset();
  d_loc_rid.reset();

  if (!device_remap_graph(dc, g, res.coarse_of, ncoarse, d_v0_new, d_loc_vw_new, /*fanout=*/true,
                          /*build_inc=*/false, &res.coarse)) {
    return false;
  }
  d_loc_vw_new.reset();
  d_v0_new.reset();

  if (ncoarse > 0) {
    if (!device_dedup_compact_nets(dc, &res.coarse, /*majority_owner=*/true)) return false;
  }
  if (has_comm) {
    DevBuf<int> d_loc_comm;
    if (!d_loc_comm.ensure((size_t)loc_roots)) return false;
    if (loc > 0 && loc_roots > 0 && loc_comm_ptr) {
      k_propagate_comm_id<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, d_is_root.ptr, d_rslot_ptr.ptr, loc_comm_ptr, d_loc_comm.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    res.coarse.comm_id = std::move(d_loc_comm);
    res.coarse.has_comm_id = true;
  }

  *out = std::move(res);
  return true;
}

}  // namespace gpu

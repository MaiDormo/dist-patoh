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

__device__ __forceinline__ bool dev_better_anchor(int a, int b, const int* __restrict__ weight,
                                                  uint64_t seed, int round_id) {
  bool sa = dev_is_sink(a, seed, round_id);
  bool sb = dev_is_sink(b, seed, round_id);
  if (sa != sb) return sa;
  if (weight[a] != weight[b]) return weight[a] < weight[b];
  uint64_t sd = seed + (uint64_t)round_id;
  uint64_t ha = dev_mix64(a, sd);
  uint64_t hb = dev_mix64(b, sd);
  if (ha != hb) return ha < hb;
  return a < b;
}

__device__ __forceinline__ void dev_insert_anchor(int r, int& a0, int& a1,
                                                  const int* __restrict__ weight, uint64_t seed,
                                                  int round_id) {
  if (r < 0 || r == a0 || r == a1) return;
  if (a0 < 0 || dev_better_anchor(r, a0, weight, seed, round_id)) {
    a1 = a0;
    a0 = r;
  } else if (a1 < 0 || dev_better_anchor(r, a1, weight, seed, round_id)) {
    a1 = r;
  }
}

__device__ __forceinline__ bool dev_better_cand(int64_t sc, int t, int64_t best_sc, int best_t,
                                                bool sink_first, const int* __restrict__ weight,
                                                uint64_t seed, int round_id) {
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
                                  bool unit_net_w, const int* __restrict__ net_w,
                                  const int* __restrict__ v0, const int* __restrict__ owned_ids,
                                  const int64_t* __restrict__ owned_ptr,
                                  const int* __restrict__ owned_data, int* __restrict__ loc_cur,
                                  int* __restrict__ loc_meta, int* __restrict__ loc_len,
                                  int* __restrict__ loc_src, int* __restrict__ ship_cur,
                                  int* __restrict__ ship_meta, int* __restrict__ ship_len,
                                  int* __restrict__ ship_src) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int net_id = owned_ids[i];
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len < 2 || len > max_small) return;
  int w = (unit_net_w || !net_w) ? 1 : net_w[net_id];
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
  if (p >= tot_pins) return;
  int v = e_pins[p];
  if (v < v_lo || v >= v_hi) {
    out_keys[p] = kInvalidKey;
    return;
  }
  int m = dev_upper_bound_seg(e_ptr, n_nets, p);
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

// ---------- Coarsening kernels ----------

__global__ void k_init_pw(int n, const int* __restrict__ vw, int* __restrict__ parent,
                          int* __restrict__ weight) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  parent[v] = v;
  int w = vw[v];
  weight[v] = (w > 1) ? w : 1;
}

__global__ void k_count_root_members(int loc, int v_lo, int v_hi, int c_max, uint64_t seed,
                                     int round_id, const int* __restrict__ parent,
                                     const int* __restrict__ weight, int* __restrict__ root_deg) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = parent[v_lo + li];
  if (r < v_lo || r >= v_hi || parent[r] != r) return;
  if (weight[r] >= c_max || dev_is_sink(r, seed, round_id)) return;
  atomicAdd(&root_deg[r - v_lo], 1);
}

__global__ void k_copy_i64_to_i32(int n, const int64_t* __restrict__ src, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (int)src[i];
}

__global__ void k_fill_root_members(int loc, int v_lo, int v_hi, int c_max, uint64_t seed,
                                    int round_id, const int* __restrict__ parent,
                                    const int* __restrict__ weight, int* __restrict__ root_cur,
                                    int* __restrict__ root_members) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = parent[v_lo + li];
  if (r < v_lo || r >= v_hi || parent[r] != r) return;
  if (weight[r] >= c_max || dev_is_sink(r, seed, round_id)) return;
  int pos = atomicAdd(&root_cur[r - v_lo], 1);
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
__global__ void k_propose_root_warp(
    int n_act, const int* __restrict__ act_li, int v_lo, int n, int c_max, uint64_t seed,
    int round_id, bool sink_first, const int64_t* __restrict__ root_ptr,
    const int* __restrict__ root_members, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ e_add,
    const int* __restrict__ parent, const int* __restrict__ weight, const int* __restrict__ comm_id,
    int* __restrict__ out_target, int64_t* __restrict__ out_score, int* __restrict__ ovf_cnt,
    int* __restrict__ ovf_li) {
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
  int wr = weight[r];
  int r_comm = comm_id ? comm_id[r] : 0;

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
        int u = e_pins[p];
        if (u == gv || u < 0 || u >= n) continue;
        int c = parent[u];
        if (c < 0 || c == r) continue;
        if (parent[c] != c) continue;
        if ((int64_t)wr + (int64_t)weight[c] > (int64_t)c_max) continue;
        if (comm_id && comm_id[c] != r_comm) continue;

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
      if (dev_better_cand(sc, c, best_sc, best_c, sink_first, weight, seed, round_id)) {
        best_c = c;
        best_sc = sc;
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    int64_t osc = __shfl_down_sync(0xffffffffu, best_sc, off);
    if (oc >= 0 && dev_better_cand(osc, oc, best_sc, best_c, sink_first, weight, seed, round_id)) {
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
    int n_ovf, const int* __restrict__ ovf_li, int v_lo, int n, int c_max, uint64_t seed,
    int round_id, bool sink_first, const int64_t* __restrict__ root_ptr,
    const int* __restrict__ root_members, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ e_add,
    const int* __restrict__ parent, const int* __restrict__ weight, const int* __restrict__ comm_id,
    int* __restrict__ out_target, int64_t* __restrict__ out_score) {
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
  int wr = weight[r];
  int r_comm = comm_id ? comm_id[r] : 0;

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
        int u = e_pins[p];
        if (u == gv || u < 0 || u >= n) continue;
        int c = parent[u];
        if (c < 0 || c == r || parent[c] != c) continue;
        if ((int64_t)wr + (int64_t)weight[c] > (int64_t)c_max) continue;
        if (comm_id && comm_id[c] != r_comm) continue;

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
      if (dev_better_cand(sc, c, best_sc, best_c, sink_first, weight, seed, round_id)) {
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
      if (oc >= 0 && dev_better_cand(osc, oc, r_sc[threadIdx.x], r_c[threadIdx.x], sink_first,
                                     weight, seed, round_id)) {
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
    int n_owned, int n, int v_lo, int v_hi, int c_max, int min_sz, uint64_t seed, int round_id,
    bool unit_net_w, const int* __restrict__ net_w, const int* __restrict__ owned_ids,
    const int64_t* __restrict__ owned_ptr, const int* __restrict__ owned_data,
    const int* __restrict__ parent, const int* __restrict__ weight, const int* __restrict__ comm_id,
    int* __restrict__ out_target, int64_t* __restrict__ out_score) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len <= min_sz) return;
  int net_id = owned_ids[i];
  int w = (unit_net_w || !net_w) ? 1 : net_w[net_id];
  if (w < 1) w = 1;

  int a0 = -1, a1 = -1;
  for (int64_t p = b; p < e; ++p) {
    int u = owned_data[p];
    if (u < 0 || u >= n) continue;
    int r = parent[u];
    if (r >= 0 && parent[r] == r) dev_insert_anchor(r, a0, a1, weight, seed, round_id);
  }
  if (a0 < 0) return;
  int64_t add = (1024LL * (int64_t)w) / (int64_t)(len - 1);
  if (add < 1) add = 1;

  for (int64_t p = b; p < e; ++p) {
    int u = owned_data[p];
    if (u < 0 || u >= n) continue;
    int r = parent[u];
    if (r < v_lo || r >= v_hi || parent[r] != r) continue;
    if (dev_is_sink(r, seed, round_id)) continue;
    int li = r - v_lo;
    if (out_target[li] >= 0) continue;
    int t = (r != a0) ? a0 : a1;
    if (t < 0 || t == r || parent[t] != t) continue;
    if ((int64_t)weight[r] + (int64_t)weight[t] > (int64_t)c_max) continue;
    if (comm_id && comm_id[r] != comm_id[t]) continue;
    if (atomicCAS(&out_target[li], -1, t) == -1) out_score[li] = add;
  }
}

// ---------- Sharded hub anchor proposal kernels ----------

__global__ void k_hub_local_anchors(int n_hubs, int n, uint64_t seed, int round_id,
                                    const int64_t* __restrict__ hub_ptr,
                                    const int* __restrict__ hub_data,
                                    const int* __restrict__ parent, const int* __restrict__ weight,
                                    int* __restrict__ loc_a0, int* __restrict__ loc_a1) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int hi = blockIdx.x * kWarpsPerBlock + wid;
  if (hi >= n_hubs) return;

  int a0 = -1, a1 = -1;
  int64_t pb = hub_ptr[hi], pe = hub_ptr[hi + 1];
  for (int64_t p = pb + lane; p < pe; p += 32) {
    int u = hub_data[p];
    if (u < 0 || u >= n) continue;
    int r = parent[u];
    if (r >= 0 && parent[r] == r) dev_insert_anchor(r, a0, a1, weight, seed, round_id);
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oa0 = __shfl_down_sync(0xffffffffu, a0, off);
    int oa1 = __shfl_down_sync(0xffffffffu, a1, off);
    dev_insert_anchor(oa0, a0, a1, weight, seed, round_id);
    dev_insert_anchor(oa1, a0, a1, weight, seed, round_id);
  }
  if (lane == 0) {
    loc_a0[hi] = a0;
    loc_a1[hi] = a1;
  }
}

__global__ void k_hub_count_send(int n_hubs, int nnets, int nranks, const int* __restrict__ hub_ids,
                                 const int* __restrict__ net_owner, int* __restrict__ send_cnt) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  int e = hub_ids[hi];
  if (e < 0 || e >= nnets) return;
  int o = net_owner[e];
  if (o >= 0 && o < nranks) atomicAdd(&send_cnt[o], 3);
}

__global__ void k_hub_pack_send(int n_hubs, int nnets, int nranks, const int* __restrict__ hub_ids,
                                const int* __restrict__ net_owner, const int* __restrict__ loc_a0,
                                const int* __restrict__ loc_a1, int* __restrict__ send_cur,
                                int* __restrict__ send_buf) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  int e = hub_ids[hi];
  if (e < 0 || e >= nnets) return;
  int o = net_owner[e];
  if (o < 0 || o >= nranks) return;
  int pos = atomicAdd(&send_cur[o], 3);
  send_buf[pos + 0] = e;
  send_buf[pos + 1] = loc_a0[hi];
  send_buf[pos + 2] = loc_a1[hi];
}

__global__ void k_hub_recv_keys(int n_in, const int* __restrict__ recv_buf,
                                uint64_t* __restrict__ keys, int* __restrict__ idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  keys[i] = (uint64_t)(uint32_t)recv_buf[i * 3 + 0];
  idx[i] = i;
}

__global__ void k_hub_mark_runs(int n_in, const uint64_t* __restrict__ skeys,
                                int* __restrict__ is_head) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  is_head[i] = (i == 0 || skeys[i] != skeys[i - 1]) ? 1 : 0;
}

__global__ void k_hub_merge_runs(int n_in, uint64_t seed, int round_id,
                                 const uint64_t* __restrict__ skeys, const int* __restrict__ sidx,
                                 const int* __restrict__ is_head,
                                 const int64_t* __restrict__ slot_ptr,
                                 const int* __restrict__ recv_buf, const int* __restrict__ weight,
                                 int* __restrict__ merged_buf) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in || !is_head[i]) return;
  uint64_t ek = skeys[i];
  int a0 = -1, a1 = -1;
  for (int j = i; j < n_in && skeys[j] == ek; ++j) {
    int ri = sidx[j];
    dev_insert_anchor(recv_buf[ri * 3 + 1], a0, a1, weight, seed, round_id);
    dev_insert_anchor(recv_buf[ri * 3 + 2], a0, a1, weight, seed, round_id);
  }
  int slot = (int)slot_ptr[i];
  merged_buf[slot * 3 + 0] = (int)(uint32_t)ek;
  merged_buf[slot * 3 + 1] = a0;
  merged_buf[slot * 3 + 2] = a1;
}

__global__ void k_hub_lookup_global(int n_hubs, int n_glob, const int* __restrict__ hub_ids,
                                    const uint64_t* __restrict__ glob_keys,
                                    const int* __restrict__ glob_idx,
                                    const int* __restrict__ glob_buf, int* __restrict__ out_a0,
                                    int* __restrict__ out_a1) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  uint64_t target = (uint64_t)(uint32_t)hub_ids[hi];
  int lo = 0, hi_b = n_glob;
  while (lo < hi_b) {
    int mid = lo + ((hi_b - lo) >> 1);
    if (glob_keys[mid] < target)
      lo = mid + 1;
    else
      hi_b = mid;
  }
  if (lo < n_glob && glob_keys[lo] == target) {
    int gi = glob_idx[lo];
    out_a0[hi] = glob_buf[gi * 3 + 1];
    out_a1[hi] = glob_buf[gi * 3 + 2];
  } else {
    out_a0[hi] = -1;
    out_a1[hi] = -1;
  }
}

__global__ void k_hub_apply_anchors(
    int64_t tot_pins, int n_hubs, int n, int nnets, int v_lo, int v_hi, int c_max, uint64_t seed,
    int round_id, bool unit_net_w, const int* __restrict__ net_w,
    const uint32_t* __restrict__ net_size_sharded, const int* __restrict__ hub_ids,
    const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
    const int* __restrict__ hub_a0, const int* __restrict__ hub_a1, const int* __restrict__ parent,
    const int* __restrict__ weight, const int* __restrict__ comm_id, int* __restrict__ out_target,
    int64_t* __restrict__ out_score) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int u = hub_data[p];
  if (u < 0 || u >= n) return;
  int r = parent[u];
  if (r < v_lo || r >= v_hi || parent[r] != r) return;
  if (dev_is_sink(r, seed, round_id)) return;
  int li = r - v_lo;
  if (out_target[li] >= 0) return;

  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int a0 = hub_a0[hi];
  int a1 = hub_a1[hi];
  int t = (r != a0) ? a0 : a1;
  if (t < 0 || t == r || parent[t] != t) return;
  if ((int64_t)weight[r] + (int64_t)weight[t] > (int64_t)c_max) return;
  if (comm_id && comm_id[r] != comm_id[t]) return;

  int e = hub_ids[hi];
  int w = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
  if (w < 1) w = 1;
  int sz = (e >= 0 && e < nnets) ? (int)(net_size_sharded[e] & 0x7fffffffu) : 2;
  int denom = (sz > 1) ? (sz - 1) : 1;
  int64_t add = (1024LL * (int64_t)w) / (int64_t)denom;
  if (add < 1) add = 1;
  if (atomicCAS(&out_target[li], -1, t) == -1) out_score[li] = add;
}

// ---------- GPU mutual / star arbitration kernels ----------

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
                                const int* __restrict__ weight, int* __restrict__ send_cur,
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
  send_buf[pos + 4] = weight[s];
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
                                   bool star_absorb, const int* __restrict__ v0,
                                   const uint64_t* __restrict__ sorted_keys,
                                   const int* __restrict__ sorted_idx,
                                   const int* __restrict__ recv_buf, const int* __restrict__ parent,
                                   const int* __restrict__ target, const int* __restrict__ weight,
                                   int* __restrict__ acc_flag, int* __restrict__ conf_cnt) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_in) return;
  int d = (int)(uint32_t)(sorted_keys[pos] >> 32);
  if (pos > 0 && (int)(uint32_t)(sorted_keys[pos - 1] >> 32) == d) return;

  int end = pos + 1;
  while (end < n_in && (int)(uint32_t)(sorted_keys[end] >> 32) == d) ++end;

  if (d < v_lo || d >= v_hi || parent[d] != d || target[d - v_lo] >= 0) return;

  int64_t cap_w = weight[d];
  for (int k = pos; k < end; ++k) {
    int ri = sorted_idx[k];
    int s = recv_buf[ri * 5 + 0];
    int ws = recv_buf[ri * 5 + 4];
    if (parent[s] != s) continue;
    if (cap_w + (int64_t)ws > (int64_t)c_max) continue;
    acc_flag[ri] = 1;
    cap_w += (int64_t)ws;
    int dest = dev_block_owner(s, nranks, v0);
    atomicAdd(&conf_cnt[dest], 2);
    if (!star_absorb) break;
  }
}

__global__ void k_arb_accept_pack(int n_in, int nranks, const int* __restrict__ v0,
                                  const int* __restrict__ acc_flag,
                                  const int* __restrict__ recv_buf, int* __restrict__ weight,
                                  int* __restrict__ conf_cur, int* __restrict__ conf_buf) {
  int ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= n_in || !acc_flag[ri]) return;
  int s = recv_buf[ri * 5 + 0];
  int d = recv_buf[ri * 5 + 1];
  int ws = recv_buf[ri * 5 + 4];
  atomicAdd(&weight[d], ws);
  int dest = dev_block_owner(s, nranks, v0);
  int pos = atomicAdd(&conf_cur[dest], 2);
  conf_buf[pos + 0] = s;
  conf_buf[pos + 1] = d;
}

__global__ void k_arb_apply_confirm(int n_conf, int v_lo, int v_hi, const int* __restrict__ conf,
                                    int* __restrict__ parent, int* __restrict__ got_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_conf) return;
  int s = conf[i * 2 + 0];
  int d = conf[i * 2 + 1];
  if (s >= v_lo && s < v_hi) {
    parent[s] = d;
    atomicAdd(got_cnt, 1);
  }
}

// ---------- Fallback isolated local root pairing & contraction kernels ----------

__global__ void k_collect_iso_roots(int loc, int v_lo, int c_max, const int* __restrict__ parent,
                                    const int* __restrict__ weight, int* __restrict__ iso_cnt,
                                    int* __restrict__ iso_list) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  if (parent[v] == v && weight[v] * 2 <= c_max) {
    int p = atomicAdd(iso_cnt, 1);
    iso_list[p] = v;
  }
}

__global__ void k_pair_iso_local(int n_iso, int c_max, const int* __restrict__ iso_list,
                                 const int* __restrict__ comm_id, int* __restrict__ parent,
                                 int* __restrict__ weight) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i + 1 >= n_iso) return;
  int a = iso_list[i], b = iso_list[i + 1];
  if (comm_id && comm_id[a] != comm_id[b]) return;
  if ((int64_t)weight[a] + (int64_t)weight[b] <= (int64_t)c_max) {
    parent[a] = b;
    weight[b] += weight[a];
  }
}

__global__ void k_flatten_pointer_jump(int n, const int* __restrict__ p_in, int* __restrict__ p_out,
                                       int* __restrict__ changed) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  int p = p_in[v];
  int pp = (p >= 0 && p < n) ? p_in[p] : p;
  if (pp != p) atomicExch(changed, 1);
  p_out[v] = pp;
}

__global__ void k_mark_local_roots(int loc, int v_lo, const int* __restrict__ parent,
                                   int* __restrict__ is_root) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) is_root[li] = (parent[v_lo + li] == (v_lo + li)) ? 1 : 0;
}

__global__ void k_assign_local_root_ids(int loc, int v_lo, int id_base,
                                        const int* __restrict__ is_root,
                                        const int64_t* __restrict__ root_slot_ptr,
                                        const int* __restrict__ weight,
                                        int* __restrict__ loc_root_id,
                                        int* __restrict__ loc_vw_new) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (is_root[li]) {
    int slot = (int)root_slot_ptr[li];
    loc_root_id[li] = id_base + slot;
    int w = weight[v_lo + li];
    loc_vw_new[slot] = (w > 1) ? w : 1;
  } else {
    loc_root_id[li] = -1;
  }
}

__global__ void k_build_coarse_of(int n, const int* __restrict__ parent,
                                  const int* __restrict__ root_id, int* __restrict__ coarse_of) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n) coarse_of[v] = root_id[parent[v]];
}

__global__ void k_propagate_comm_id(int loc, int v_lo, const int* __restrict__ is_root,
                                    const int64_t* __restrict__ root_slot_ptr,
                                    const int* __restrict__ old_comm,
                                    int* __restrict__ loc_comm_new) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && is_root[li]) loc_comm_new[(int)root_slot_ptr[li]] = old_comm[v_lo + li];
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
  gpu::DevBuf<int> d_ship_meta, d_ship_pins;  // NCCL send buffers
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
        n_owned, g.n, dc.rank, dc.nranks, max_small, g.unit_net_w, g.net_w.ptr, g.v0.ptr,
        g.owned_ids.ptr, g.owned_ptr.ptr, g.owned_data.ptr, d_loc_cur.ptr, d_loc_meta.ptr,
        d_loc_len.ptr, d_loc_src.ptr, d_ship_cur.ptr, d_ship_meta.ptr, d_ship_len.ptr,
        d_ship_src.ptr);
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

  gpu::DevBuf<int> d_recv_meta, d_recv_pins;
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
  if (!cub_sort_unique_u64(st, (int64_t)tot_pins, d_vkeys.ptr, &d_vuniq, &n_vuniq)) return false;
  if (n_vuniq > 0) {
    uint64_t last = 0;
    if (cudaMemcpyAsync(&last, d_vuniq.ptr + (n_vuniq - 1), sizeof(uint64_t),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (last == kInvalidKey) --n_vuniq;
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
                         int v_hi, int loc, int c_max, uint64_t seed, int round_id,
                         const gpu::DevBuf<int>& d_parent, const gpu::DevBuf<int>& d_weight,
                         ScratchBuf<int>* d_target, ScratchBuf<int64_t>* d_score) {
  int n_hubs = (int)g.hub_ids.len;
  int any_hubs = (n_hubs > 0) ? 1 : 0;
  if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_hubs, 1, MPI_INT, MPI_MAX, dc.comm);
  if (!any_hubs) return true;

  cudaStream_t st = dc.stream;
  ScratchBuf<int> d_loc_a0, d_loc_a1;
  if (n_hubs > 0) {
    if (!d_loc_a0.ensure((size_t)n_hubs, st) || !d_loc_a1.ensure((size_t)n_hubs, st)) return false;
    int wblocks = (n_hubs + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_hub_local_anchors<<<wblocks, kWarpThreads, 0, st>>>(
        n_hubs, g.n, seed, round_id, g.hub_ptr.ptr, g.hub_data.ptr, d_parent.ptr, d_weight.ptr,
        d_loc_a0.ptr, d_loc_a1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  ScratchBuf<int> d_hub_a0, d_hub_a1;
  if (dc.nranks <= 1) {
    d_hub_a0 = std::move(d_loc_a0);
    d_hub_a1 = std::move(d_loc_a1);
  } else {
    ScratchBuf<int> d_scnt;
    if (!d_scnt.ensure((size_t)dc.nranks, st) ||
        cudaMemsetAsync(d_scnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (n_hubs > 0) {
      k_hub_count_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, g.nnets, dc.nranks, g.hub_ids.ptr, g.net_owner.ptr, d_scnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    std::vector<int> send_cnt;
    if (!d_scnt.download(send_cnt)) return false;
    std::vector<int> sdisp((size_t)dc.nranks, 0);
    int tot_send = 0;
    for (int r = 0; r < dc.nranks; ++r) {
      sdisp[(size_t)r] = tot_send;
      tot_send += send_cnt[(size_t)r];
    }
    ScratchBuf<int> d_scur;
    gpu::DevBuf<int> d_sbuf, d_rbuf;
    if (!d_scur.upload(sdisp, st) || !d_sbuf.ensure((size_t)tot_send)) return false;
    if (n_hubs > 0 && tot_send > 0) {
      k_hub_pack_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, g.nnets, dc.nranks, g.hub_ids.ptr, g.net_owner.ptr, d_loc_a0.ptr, d_loc_a1.ptr,
          d_scur.ptr, d_sbuf.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    std::vector<int> rcnt;
    if (!gpu::device_alltoallv(dc, d_sbuf, send_cnt, d_rbuf, rcnt)) return false;
    d_sbuf.reset();

    int n_in = (int)(d_rbuf.len / 3);
    gpu::DevBuf<int> d_merged;
    if (n_in > 0) {
      ScratchBuf<uint64_t> d_k0, d_k1;
      ScratchBuf<int> d_i0, d_i1, d_head;
      ScratchBuf<int64_t> d_slot;
      if (!d_k0.ensure((size_t)n_in, st) || !d_i0.ensure((size_t)n_in, st) ||
          !d_head.ensure((size_t)n_in, st)) {
        return false;
      }
      k_hub_recv_keys<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, d_rbuf.ptr, d_k0.ptr, d_i0.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_pairs_u64_i32(st, n_in, d_k0.ptr, &d_k1, d_i0.ptr, &d_i1)) {
        return false;
      }
      k_hub_mark_runs<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, d_k1.ptr, d_head.ptr);
      int64_t n_uniq64 = 0;
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_head.ptr, n_in, &d_slot, &n_uniq64)) {
        return false;
      }
      if (!d_merged.ensure((size_t)n_uniq64 * 3)) return false;
      k_hub_merge_runs<<<grid_for(n_in), kBlockSize, 0, st>>>(
          n_in, seed, round_id, d_k1.ptr, d_i1.ptr, d_head.ptr, d_slot.ptr, d_rbuf.ptr,
          d_weight.ptr, d_merged.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_rbuf.reset();

    gpu::DevBuf<int> d_glob_buf;
    if (!gpu::device_allgatherv(dc, d_merged, d_glob_buf)) return false;
    d_merged.reset();

    int n_glob = (int)(d_glob_buf.len / 3);
    if (n_hubs > 0 && n_glob > 0) {
      ScratchBuf<uint64_t> d_gk0, d_gk1;
      ScratchBuf<int> d_gi0, d_gi1;
      if (!d_gk0.ensure((size_t)n_glob, st) || !d_gi0.ensure((size_t)n_glob, st) ||
          !d_hub_a0.ensure((size_t)n_hubs, st) || !d_hub_a1.ensure((size_t)n_hubs, st)) {
        return false;
      }
      k_hub_recv_keys<<<grid_for(n_glob), kBlockSize, 0, st>>>(n_glob, d_glob_buf.ptr, d_gk0.ptr,
                                                               d_gi0.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_pairs_u64_i32(st, n_glob, d_gk0.ptr, &d_gk1, d_gi0.ptr, &d_gi1)) {
        return false;
      }
      k_hub_lookup_global<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, n_glob, g.hub_ids.ptr, d_gk1.ptr, d_gi1.ptr, d_glob_buf.ptr, d_hub_a0.ptr,
          d_hub_a1.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }

  int64_t tot_hp = (int64_t)g.hub_data.len;
  if (n_hubs > 0 && tot_hp > 0 && loc > 0 && d_hub_a0.len == (size_t)n_hubs) {
    k_hub_apply_anchors<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
        tot_hp, n_hubs, g.n, g.nnets, v_lo, v_hi, c_max, seed, round_id, g.unit_net_w, g.net_w.ptr,
        g.net_size_sharded.ptr, g.hub_ids.ptr, g.hub_ptr.ptr, g.hub_data.ptr, d_hub_a0.ptr,
        d_hub_a1.ptr, d_parent.ptr, d_weight.ptr,
        g.comm_id.len == (size_t)g.n ? g.comm_id.ptr : nullptr, d_target->ptr, d_score->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool arbitrate_round_gpu(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int loc,
                         int v_lo, int v_hi, int c_max, bool star_absorb,
                         const ScratchBuf<int>& d_target, const ScratchBuf<int64_t>& d_score,
                         gpu::DevBuf<int>* d_parent, gpu::DevBuf<int>* d_weight, int* out_got) {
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
  gpu::DevBuf<int> d_send_buf;  // NCCL send buffer
  if (!d_send_cur.upload(sdisp, st) || !d_send_buf.ensure((size_t)tot_send)) return false;
  if (loc > 0 && tot_send > 0) {
    k_arb_pack_send<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, dc.nranks, g.v0.ptr,
                                                          d_target.ptr, d_score.ptr, d_weight->ptr,
                                                          d_send_cur.ptr, d_send_buf.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  gpu::DevBuf<int> d_recv_buf;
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
        n_in, v_lo, v_hi, dc.nranks, c_max, star_absorb, g.v0.ptr, d_k1.ptr, d_i1.ptr,
        d_recv_buf.ptr, d_parent->ptr, d_target.ptr, d_weight->ptr, d_acc_flag.ptr, d_conf_cnt.ptr);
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
  gpu::DevBuf<int> d_conf_send;  // NCCL send buffer
  if (!d_conf_cur.upload(cdisp, st) || !d_conf_send.ensure((size_t)tot_conf)) return false;
  if (n_in > 0 && tot_conf > 0) {
    k_arb_accept_pack<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, dc.nranks, g.v0.ptr, d_acc_flag.ptr, d_recv_buf.ptr, d_weight->ptr, d_conf_cur.ptr,
        d_conf_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_recv_buf.reset();

  gpu::DevBuf<int> d_conf_recv;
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
        n_conf, v_lo, v_hi, d_conf_recv.ptr, d_parent->ptr, d_got.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&got_loc, d_got.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  // Sync local [v_lo, v_hi) parent & weight updates across all ranks via NCCL Allgatherv
  if (dc.nranks > 1) {
    gpu::DevBuf<int> d_loc_p, d_loc_w, d_full_p, d_full_w;
    if (!d_loc_p.ensure((size_t)loc) || !d_loc_w.ensure((size_t)loc)) return false;
    if (loc > 0 && (cudaMemcpyAsync(d_loc_p.ptr, d_parent->ptr + v_lo, (size_t)loc * sizeof(int),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(d_loc_w.ptr, d_weight->ptr + v_lo, (size_t)loc * sizeof(int),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
      return false;
    }
    if (!gpu::device_allgatherv(dc, d_loc_p, d_full_p) ||
        !gpu::device_allgatherv(dc, d_loc_w, d_full_w)) {
      return false;
    }
    *d_parent = std::move(d_full_p);
    *d_weight = std::move(d_full_w);
  }

  int got_all = got_loc;
  if (dc.nranks > 1) MPI_Allreduce(&got_loc, &got_all, 1, MPI_INT, MPI_SUM, dc.comm);
  *out_got = got_all;
  return true;
}

// ---------- GPU Modularity-Weighted Label Propagation Kernels ----------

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

__global__ void k_lp_accum_comm_vol(int loc, int v_lo, int n, const int* __restrict__ comm,
                                    const int64_t* __restrict__ loc_deg,
                                    unsigned long long* __restrict__ comm_vol) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int c = comm[v_lo + li];
  int64_t d = loc_deg[li];
  if (c >= 0 && c < n && d > 0) atomicAdd(&comm_vol[c], (unsigned long long)d);
}

__global__ void k_lp_modularity_warp(
    int loc, int v_lo, int n, int sweep, uint64_t seed, double inv_tot_vol,
    const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
    const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ e_add, const int64_t* __restrict__ loc_deg,
    const int* __restrict__ comm, const int64_t* __restrict__ comm_vol,
    int* __restrict__ out_loc_comm) {
  __shared__ int sm_keys[kWarpsPerBlock][kWarpHashSlots];
  __shared__ unsigned long long sm_vals[kWarpsPerBlock][kWarpHashSlots];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int li = blockIdx.x * kWarpsPerBlock + wid;
  if (li >= loc) return;

  int v = v_lo + li;
  int cur_c = comm[v];
  int64_t nb = v_ptr[li], ne = v_ptr[li + 1];
  // Checkerboard 50%-per-sweep updates break 2-cycle synchronous label oscillation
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
      int u = e_pins[p];
      if (u == v || u < 0 || u >= n) continue;
      int c = comm[u];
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
  int64_t vol_diff = comm_vol[cur_c] - loc_deg[li];
  double cur_vol_adj = (double)(vol_diff > 0 ? vol_diff : 0);
  double best_q = -dv * cur_vol_adj * inv_tot_vol;

  for (int s = lane; s < kWarpHashSlots; s += 32) {
    int c = sm_keys[wid][s];
    if (c >= 0) {
      double sc = (double)sm_vals[wid][s] * scale;
      double vc = (c == cur_c) ? cur_vol_adj : (double)comm_vol[c];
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

  int v_range[2] = {0, 0};
  if (g->v0.len >= (size_t)dc.rank + 2) {
    if (cudaMemcpyAsync(v_range, g->v0.ptr + dc.rank, 2 * sizeof(int), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int v_lo = v_range[0], v_hi = v_range[1];
  int loc = std::max(0, v_hi - v_lo);

  LocalSmallNets sn;
  if (!build_local_small_nets(dc, *g, v_lo, v_hi, loc, &sn)) return false;

  int any_nets = (sn.n_nets > 0) ? 1 : 0;
  if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_nets, 1, MPI_INT, MPI_MAX, dc.comm);
  if (!any_nets) return true;

  ScratchBuf<int64_t> d_loc_deg;
  DevBuf<int64_t> d_tot_vol;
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

  DevBuf<int> d_comm, d_loc_comm;
  DevBuf<int64_t> d_comm_vol;
  if (!fill_iota_i32(st, g->n, 0, &d_comm) || !d_loc_comm.ensure((size_t)loc) ||
      !d_comm_vol.ensure((size_t)g->n)) {
    return false;
  }

  for (int sw = 0; sw < sweeps; ++sw) {
    if (cudaMemsetAsync(d_comm_vol.ptr, 0, (size_t)g->n * sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      k_lp_accum_comm_vol<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, g->n, d_comm.ptr, d_loc_deg.ptr,
          reinterpret_cast<unsigned long long*>(d_comm_vol.ptr));
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!device_allreduce_sum(dc, d_comm_vol)) return false;

    if (loc > 0) {
      int wblocks = (loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
      k_lp_modularity_warp<<<wblocks, kWarpThreads, 0, st>>>(
          loc, v_lo, g->n, sw, seed, inv_tot_vol, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr,
          sn.e_pins.ptr, sn.e_add.ptr, d_loc_deg.ptr, d_comm.ptr, d_comm_vol.ptr, d_loc_comm.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (dc.nranks <= 1) {
      if (loc > 0 && cudaMemcpyAsync(d_comm.ptr, d_loc_comm.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    } else {
      DevBuf<int> d_full;
      if (!device_allgatherv(dc, d_loc_comm, d_full)) return false;
      d_comm = std::move(d_full);
    }
  }

  g->comm_id = std::move(d_comm);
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
  int v_range[2] = {0, 0};
  if (g.v0.len >= (size_t)dc.rank + 2) {
    if (cudaMemcpyAsync(v_range, g.v0.ptr + dc.rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int v_lo = v_range[0], v_hi = v_range[1];
  int loc = std::max(0, v_hi - v_lo);

  DevBuf<int> d_parent, d_weight;
  if (!d_parent.ensure((size_t)g.n) || !d_weight.ensure((size_t)g.n)) return false;
  k_init_pw<<<grid_for(g.n), kBlockSize, 0, st>>>(g.n, g.vw.ptr, d_parent.ptr, d_weight.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  LocalSmallNets sn;
  if (!build_local_small_nets(dc, g, v_lo, v_hi, loc, &sn)) return false;

  int lvl_merges = 0;
  for (int pass = 0; pass < 3; ++pass) {
    int round_id = params.pass_seed * 17 + pass;
    bool sink_first = (pass >= 1 && lvl_merges * 4 < g.n);

    ScratchBuf<int> d_root_deg;
    if (!d_root_deg.ensure((size_t)loc, st) ||
        cudaMemsetAsync(d_root_deg.ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (loc > 0) {
      k_count_root_members<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, v_hi, params.c_max, params.seed, round_id, d_parent.ptr, d_weight.ptr,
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
          loc, v_lo, v_hi, params.c_max, params.seed, round_id, d_parent.ptr, d_weight.ptr,
          d_root_cur.ptr, d_root_members.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    ScratchBuf<int> d_target;
    ScratchBuf<int64_t> d_score;
    if (!d_target.ensure((size_t)loc, st) || !d_score.ensure((size_t)loc, st) ||
        cudaMemsetAsync(d_target.ptr, 0xff, (size_t)loc * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_score.ptr, 0, (size_t)loc * sizeof(int64_t), st) != cudaSuccess) {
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
            n_act, d_act_li.ptr, v_lo, g.n, params.c_max, params.seed, round_id, sink_first,
            d_root_ptr.ptr, d_root_members.ptr, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr,
            sn.e_pins.ptr, sn.e_add.ptr, d_parent.ptr, d_weight.ptr,
            g.comm_id.len == (size_t)g.n ? g.comm_id.ptr : nullptr, d_target.ptr, d_score.ptr,
            d_ovf_cnt.ptr, d_ovf_li.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;

        int n_ovf = 0;
        if (cudaMemcpyAsync(&n_ovf, d_ovf_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
        if (n_ovf > 0) {
          k_propose_root_cta<<<n_ovf, kBlockSize, 0, st>>>(
              n_ovf, d_ovf_li.ptr, v_lo, g.n, params.c_max, params.seed, round_id, sink_first,
              d_root_ptr.ptr, d_root_members.ptr, sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr,
              sn.e_pins.ptr, sn.e_add.ptr, d_parent.ptr, d_weight.ptr,
              g.comm_id.len == (size_t)g.n ? g.comm_id.ptr : nullptr, d_target.ptr, d_score.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }

    // Large-owned and sharded-hub fallback anchor proposals for unmatched roots
    if (g.owned_ids.len > 0 && loc > 0) {
      int max_small = std::min(g.tau_net, std::max(64, g.n / 4));
      k_anchor_large_owned<<<grid_for((int64_t)g.owned_ids.len), kBlockSize, 0, st>>>(
          (int)g.owned_ids.len, g.n, v_lo, v_hi, params.c_max, max_small, params.seed, round_id,
          g.unit_net_w, g.net_w.ptr, g.owned_ids.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
          d_parent.ptr, d_weight.ptr, g.comm_id.len == (size_t)g.n ? g.comm_id.ptr : nullptr,
          d_target.ptr, d_score.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!propose_hub_anchors(dc, g, v_lo, v_hi, loc, params.c_max, params.seed, round_id, d_parent,
                             d_weight, &d_target, &d_score)) {
      return false;
    }

    int got = 0;
    if (!arbitrate_round_gpu(dc, g, loc, v_lo, v_hi, params.c_max, params.star_absorb, d_target,
                             d_score, &d_parent, &d_weight, &got)) {
      return false;
    }
    lvl_merges += got;
    if (got == 0 && (pass >= 2 || lvl_merges * 4 >= g.n)) break;
  }
  sn = LocalSmallNets{};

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
          loc, v_lo, params.c_max, d_parent.ptr, d_weight.ptr, d_iso_cnt.ptr, d_iso_list.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(&n_iso, d_iso_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
              cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      if (n_iso >= 2) {
        k_pair_iso_local<<<grid_for(n_iso / 2), kBlockSize, 0, st>>>(
            n_iso, params.c_max, d_iso_list.ptr,
            g.comm_id.len == (size_t)g.n ? g.comm_id.ptr : nullptr, d_parent.ptr, d_weight.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    int any_iso = (loc >= 2 && n_iso >= 2) ? 1 : 0;
    if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_iso, 1, MPI_INT, MPI_MAX, dc.comm);
    if (any_iso && dc.nranks > 1) {
      DevBuf<int> d_loc_p, d_loc_w, d_full_p, d_full_w;
      if (!d_loc_p.ensure((size_t)loc) || !d_loc_w.ensure((size_t)loc)) return false;
      if (loc > 0 && (cudaMemcpyAsync(d_loc_p.ptr, d_parent.ptr + v_lo, (size_t)loc * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                      cudaMemcpyAsync(d_loc_w.ptr, d_weight.ptr + v_lo, (size_t)loc * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
        return false;
      }
      if (!device_allgatherv(dc, d_loc_p, d_full_p) || !device_allgatherv(dc, d_loc_w, d_full_w)) {
        return false;
      }
      d_parent = std::move(d_full_p);
      d_weight = std::move(d_full_w);
    }
  }

  // Pointer-jumping flatten of d_parent
  DevBuf<int> d_p_tmp;
  ScratchBuf<int> d_changed;
  if (!d_p_tmp.ensure((size_t)g.n) || !d_changed.ensure(1, st)) return false;
  for (int it = 0; it < 32; ++it) {
    int ch = 0;
    if (cudaMemsetAsync(d_changed.ptr, 0, sizeof(int), st) != cudaSuccess) return false;
    k_flatten_pointer_jump<<<grid_for(g.n), kBlockSize, 0, st>>>(g.n, d_parent.ptr, d_p_tmp.ptr,
                                                                 d_changed.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&ch, d_changed.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    std::swap(d_parent, d_p_tmp);
    if (!ch) break;
  }
  d_p_tmp.reset();

  // Assign contiguous coarse IDs per rank + new v0/vw entirely on GPU
  ScratchBuf<int> d_is_root;
  ScratchBuf<int64_t> d_rslot_ptr;
  int64_t loc_roots64 = 0;
  if (loc > 0) {
    if (!d_is_root.ensure((size_t)loc, st)) return false;
    k_mark_local_roots<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, d_parent.ptr,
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

  DevBuf<int> d_loc_rid, d_loc_vw_new, d_root_id, d_vw_new, d_v0_new;
  if (!d_loc_rid.ensure((size_t)loc) || !d_loc_vw_new.ensure((size_t)loc_roots)) return false;
  if (loc > 0) {
    k_assign_local_root_ids<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, v0_new[(size_t)dc.rank], d_is_root.ptr, d_rslot_ptr.ptr, d_weight.ptr,
        d_loc_rid.ptr, d_loc_vw_new.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_allgatherv(dc, d_loc_rid, d_root_id) ||
      !device_allgatherv(dc, d_loc_vw_new, d_vw_new) || !d_v0_new.upload(v0_new) ||
      !res.coarse_of.ensure((size_t)g.n)) {
    return false;
  }
  k_build_coarse_of<<<grid_for(g.n), kBlockSize, 0, st>>>(g.n, d_parent.ptr, d_root_id.ptr,
                                                          res.coarse_of.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  d_parent.reset();
  d_weight.reset();
  d_loc_rid.reset();
  d_loc_vw_new.reset();
  d_root_id.reset();

  if (!device_remap_graph(dc, g, res.coarse_of, ncoarse, d_v0_new, d_vw_new, params.fanout,
                          !params.dedup, &res.coarse)) {
    return false;
  }
  if (params.dedup && ncoarse > 0) {
    if (!device_dedup_compact_nets(dc, &res.coarse, params.majority_owner)) return false;
  }
  if (g.comm_id.len == (size_t)g.n) {
    DevBuf<int> d_loc_comm, d_all_comm;
    if (!d_loc_comm.ensure((size_t)loc_roots)) return false;
    if (loc > 0 && loc_roots > 0) {
      k_propagate_comm_id<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, d_is_root.ptr, d_rslot_ptr.ptr, g.comm_id.ptr, d_loc_comm.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!device_allgatherv(dc, d_loc_comm, d_all_comm)) return false;
    res.coarse.comm_id = std::move(d_all_comm);
  }

  *out = std::move(res);
  return true;
}

}  // namespace gpu

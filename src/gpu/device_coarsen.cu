#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_coarsen_internal.cuh"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kWarpsPerBlock = kCoarsenWarpsPerBlock;
constexpr int kWarpThreads = kCoarsenWarpThreads;
constexpr int kWarpHashSlots = kCoarsenWarpHashSlots;
constexpr int kMaxNetsPerMember = 256;

// Zero-overhead POD views passed by value to the 2-hop heavy-edge rating kernels so
// kernel signatures stay readable instead of taking 25+ raw pointer arguments.

// Local small-net CSR + extended-vertex incidence table for one coarsening level.
struct SmallNetsView {
  const int64_t* __restrict__ v_ptr;   // [loc + 1] vertex -> small-net CSR offsets
  const int* __restrict__ v_nets;      // vertex -> local small-net IDs
  const int64_t* __restrict__ e_ptr;   // [n_nets + 1] net -> pin CSR offsets
  const int* __restrict__ e_pins;      // extended vertex IDs eu in [0, ext_len)
  const int64_t* __restrict__ e_add;   // [n_nets] per-pin heavy-edge score contribution
  int ext_len;                         // loc + n_ghost
  bool top_nets;                       // true if v_nets is pre-sorted descending by e_add
};

// Active-root CSR and per-pass coarsening parameters on the local rank.
struct CoarsenRootView {
  int v_lo;
  int c_max;
  uint64_t seed;
  int round_id;
  bool sink_first;
  const int64_t* __restrict__ root_ptr;     // [loc + 1] active-root -> member CSR offsets
  const int* __restrict__ root_members;     // local member vertex indices belonging to each root
  const int* __restrict__ loc_weight;       // [loc] current root weight
  const int* __restrict__ loc_comm_id;      // [loc] optional community ID (nullptr if unused)
};

// Current parent/weight/community attributes indexed by extended vertex ID eu in [0, ext_len).
struct CoarsenExtView {
  const int* __restrict__ parent_ext;
  const int* __restrict__ pweight_ext;
  const int* __restrict__ pcomm_ext;  // nullptr when community constraints are disabled
};

// Per-local-root primary and runner-up sink proposal buffers (length loc).
struct CoarsenProposalOut {
  int* __restrict__ target;
  int64_t* __restrict__ score;
  int* __restrict__ target2;
  int64_t* __restrict__ score2;
};

__device__ __forceinline__ void dev_net_iter_bounds(int64_t nb, int64_t ne, int64_t net_cap,
                                                    bool top_nets, int gv, uint64_t seed,
                                                    int round_id, int64_t& head_end,
                                                    int64_t& tail_beg, int64_t& tail_step) {
  int64_t deg = ne - nb;
  if (deg <= net_cap) {
    head_end = ne;
    tail_beg = ne;
    tail_step = 1;
    return;
  }
  if (!top_nets) {
    int64_t step = deg / net_cap;
    int64_t off0 =
        (step > 1) ? (int64_t)(dev_mix64(gv, seed + (uint64_t)round_id) % (uint64_t)step) : 0;
    head_end = nb;
    tail_beg = nb + off0;
    tail_step = step;
    return;
  }
  // Pure top-e_add prefix (v_nets sorted descending by e_add in build_local_small_nets).
  head_end = nb + net_cap;
  tail_beg = ne;
  tail_step = 1;
}

int choose_cta_hash_slots(const void* kernel_ptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 2048;
  int max_optin = 0;
  if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
      cudaSuccess) {
    return 2048;
  }
  // 4096 slots * 16 B (vals+keys+w) = 64 KiB dynamic + <512 B static = ~64.5 KiB total
  if (max_optin >= 73728) {
    if (cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096 * 16) ==
        cudaSuccess) {
      return 4096;
    }
    (void)cudaGetLastError();
  }
  return 2048;
}

__device__ __forceinline__ bool dev_is_sink(int v, uint64_t seed, int round_id) {
  uint64_t sd = seed + (uint64_t)round_id * 0x9e3779b97f4a7c15ull;
  return ((dev_mix64(v, sd) ^ (uint64_t)round_id) & 1ULL) == 0ULL;
}

__device__ __forceinline__ uint64_t dev_pair_hash64(int a, int b, uint64_t seed, int round_id) {
  uint32_t lo = (uint32_t)(a < b ? a : b);
  uint32_t hi = (uint32_t)(a < b ? b : a);
  uint64_t x = (((uint64_t)hi << 32) | (uint64_t)lo) ^
               (seed + (uint64_t)round_id * 0x9e3779b97f4a7c15ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t dev_norm_score_u32(int64_t sc, int wr, int wc) {
  if (sc <= 0) return 1u;
  constexpr uint64_t scale = 4096ULL;
  int64_t ws = (int64_t)wr + (int64_t)wc;
  uint64_t denom = (ws > 1) ? (uint64_t)ws : 1ULL;
  __uint128_t num = (__uint128_t)(uint64_t)sc * (__uint128_t)scale;
  __uint128_t q = num / (__uint128_t)denom;
  if (q < 1) return 1u;
  if (q > (__uint128_t)0xffffffffu) return 0xffffffffu;
  return (uint32_t)q;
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

__device__ __forceinline__ bool dev_better_cand(int r, int wr, int64_t sc, int wc, int t,
                                                int64_t best_sc, int best_wc, int best_t,
                                                bool sink_first, uint64_t seed, int round_id) {
  if (best_t < 0) return true;
  bool sk = dev_is_sink(t, seed, round_id);
  bool bsk = dev_is_sink(best_t, seed, round_id);
  if (sink_first && sk != bsk) return sk;
  int64_t w_cur = (int64_t)wr + (int64_t)wc;
  int64_t w_best = (int64_t)wr + (int64_t)best_wc;
  uint64_t d_cur = (w_cur > 1) ? (uint64_t)w_cur : 1ULL;
  uint64_t d_best = (w_best > 1) ? (uint64_t)w_best : 1ULL;
  __uint128_t lhs = (__uint128_t)(uint64_t)sc * (__uint128_t)d_best;
  __uint128_t rhs = (__uint128_t)(uint64_t)best_sc * (__uint128_t)d_cur;
  if (lhs != rhs) return lhs > rhs;
  if (sk != bsk) return sk;
  uint64_t h = dev_pair_hash64(r, t, seed, round_id);
  uint64_t bh = dev_pair_hash64(r, best_t, seed, round_id);
  if (h != bh) return h < bh;
  return t < best_t;
}

__device__ __forceinline__ void dev_insert_top2(int r, int wr, int c, int64_t sc, int wc,
                                                int& best_c, int64_t& best_sc, int& best_wc,
                                                int& alt_c, int64_t& alt_sc, int& alt_wc,
                                                bool sink_first, uint64_t seed, int round_id) {
  if (c < 0 || c == best_c || c == alt_c) return;
  if (dev_better_cand(r, wr, sc, wc, c, best_sc, best_wc, best_c, sink_first, seed, round_id)) {
    int old_c = best_c;
    int64_t old_sc = best_sc;
    int old_wc = best_wc;
    best_c = c;
    best_sc = sc;
    best_wc = wc;
    if (old_c >= 0 && dev_is_sink(old_c, seed, round_id)) {
      if (dev_better_cand(r, wr, old_sc, old_wc, old_c, alt_sc, alt_wc, alt_c, /*sink_first=*/true,
                          seed, round_id)) {
        alt_c = old_c;
        alt_sc = old_sc;
        alt_wc = old_wc;
      }
    }
  } else if (dev_is_sink(c, seed, round_id)) {
    if (dev_better_cand(r, wr, sc, wc, c, alt_sc, alt_wc, alt_c, /*sink_first=*/true, seed,
                        round_id)) {
      alt_c = c;
      alt_sc = sc;
      alt_wc = wc;
    }
  }
}

__device__ __forceinline__ bool dev_alt_passes_floor(int wr, int64_t best_sc, int best_wc,
                                                     int64_t alt_sc, int alt_wc) {
  if (alt_sc <= 0 || best_sc <= 0) return false;
  int64_t w_best = (int64_t)wr + (int64_t)best_wc;
  int64_t w_alt = (int64_t)wr + (int64_t)alt_wc;
  uint64_t d_best = (w_best > 1) ? (uint64_t)w_best : 1ULL;
  uint64_t d_alt = (w_alt > 1) ? (uint64_t)w_alt : 1ULL;
  __uint128_t lhs = (__uint128_t)(uint64_t)alt_sc * 2ULL * (__uint128_t)d_best;
  __uint128_t rhs = (__uint128_t)(uint64_t)best_sc * (__uint128_t)d_alt;
  return lhs >= rhs;
}

__global__ void k_init_pass0_parent_ext(int ext_len, int v_lo, int loc,
                                        const int* __restrict__ ghost_gid,
                                        int* __restrict__ parent_ext) {
  int eu = blockIdx.x * blockDim.x + threadIdx.x;
  if (eu >= ext_len) return;
  parent_ext[eu] = (eu < loc) ? (v_lo + eu) : ghost_gid[eu - loc];
}

// Pack two 32-bit attributes (weight, comm_id) into one 64-bit word: (a << 32) | b.
__global__ void k_pack_i32_pair_to_i64(int n, const int* __restrict__ a,
                                       const int* __restrict__ b, int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t ua = (uint32_t)a[i];
  uint32_t ub = b ? (uint32_t)b[i] : 0u;
  out[i] = (int64_t)pack_u64_pair(ua, ub);
}

__global__ void k_unpack_i64_to_i32_pair(int n, const int64_t* __restrict__ in,
                                         int* __restrict__ a, int* __restrict__ b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t v = (uint64_t)in[i];
  a[i] = (int)unpack_u64_hi(v);
  if (b) b[i] = (int)unpack_u64_lo(v);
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
        // rem_wc packs (weight << 32) | comm_id.
        uint64_t pk = (uint64_t)rem_wc[lo];
        pweight_ext[eu] = (int)unpack_u64_hi(pk);
        if (pcomm_ext) pcomm_ext[eu] = (int)unpack_u64_lo(pk);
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

// ---------- Coarsening kernels. Arrays are length loc, plus sparse halo and root tables. ----------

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

__global__ void k_fill_root_member_keys(int loc, int v_lo, int v_hi, int c_max, uint64_t seed,
                                        int round_id, const int* __restrict__ loc_parent,
                                        const int* __restrict__ loc_weight,
                                        int* __restrict__ root_cur,
                                        uint64_t* __restrict__ member_keys) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = loc_parent[li];
  if (r < v_lo || r >= v_hi) return;
  int r_li = r - v_lo;
  if (loc_parent[r_li] != r) return;
  if (loc_weight[r_li] >= c_max || dev_is_sink(r, seed, round_id)) return;
  int pos = atomicAdd(&root_cur[r_li], 1);
  // Key layout: (root_local_idx << 32) | member_local_idx for canonical per-root ordering.
  member_keys[pos] = pack_u64_pair((uint32_t)r_li, (uint32_t)li);
}

__global__ void k_unpack_root_members(int n_mem, const uint64_t* __restrict__ sorted_keys,
                                      int* __restrict__ root_members) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_mem) root_members[i] = (int)unpack_u64_lo(sorted_keys[i]);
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

// Tier 1: Persistent warp-level shared-memory 2-hop rating with dynamic work stealing.
// 4 warps/CTA (16.4 KB SMEM) eliminates intra-CTA sibling tail stalls on power-law roots
// while keeping full theoretical occupancy via cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// High-degree roots or hash-table overflows are appended to ovf_li for Tier 2 (CTA).
constexpr int kProposeWarpsPerBlock = 4;
constexpr int kProposeWarpThreads = kProposeWarpsPerBlock * 32;

__global__ void k_propose_root_warp(int n_act, const int* __restrict__ act_li, CoarsenRootView rv,
                                    SmallNetsView sn, CoarsenExtView ext, CoarsenProposalOut out,
                                    int* __restrict__ ovf_cnt, int* __restrict__ ovf_li,
                                    int* __restrict__ work_cursor) {
  __shared__ int sm_keys[kProposeWarpsPerBlock][kWarpHashSlots];
  __shared__ unsigned long long sm_vals[kProposeWarpsPerBlock][kWarpHashSlots];
  __shared__ int sm_w[kProposeWarpsPerBlock][kWarpHashSlots];
  __shared__ int sm_ovf[kProposeWarpsPerBlock];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;

  for (;;) {
    int idx = 0;
    if (lane == 0) idx = atomicAdd(work_cursor, 1);
    idx = __shfl_sync(0xffffffffu, idx, 0);
    if (idx >= n_act) return;

    int li = act_li[idx];
    int r = rv.v_lo + li;
    int wr = rv.loc_weight[li];
    int r_comm = rv.loc_comm_id ? rv.loc_comm_id[li] : 0;

    int64_t mb = rv.root_ptr[li], me = rv.root_ptr[li + 1];
    // Degree above 96, with no community ids, goes straight to the 4096-slot block kernel.
    if (!ext.pcomm_ext) {
      int64_t tot_deg = 0;
      for (int64_t mi = mb; mi < me; ++mi) {
        int m_li = rv.root_members[mi];
        tot_deg += (sn.v_ptr[m_li + 1] - sn.v_ptr[m_li]);
        if (tot_deg > 96) break;
      }
      if (tot_deg > 96) {
        if (lane == 0) {
          out.target[li] = -1;
          out.score[li] = 0;
          if (out.target2) out.target2[li] = -1;
          if (out.score2) out.score2[li] = 0;
          ovf_li[atomicAdd(ovf_cnt, 1)] = li;
        }
        continue;
      }
    }

    for (int s = lane; s < kWarpHashSlots; s += 32) {
      sm_keys[wid][s] = -1;
      sm_vals[wid][s] = 0ULL;
      sm_w[wid][s] = 1;
    }
    if (lane == 0) sm_ovf[wid] = 0;
    __syncwarp();

    int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
    for (int64_t mi = mb; mi < me; ++mi) {
      int m_li = rv.root_members[mi];
      int gv = rv.v_lo + m_li;
      int64_t nb = sn.v_ptr[m_li], ne = sn.v_ptr[m_li + 1];
      int64_t head_end = ne, tail_beg = ne, tail_step = 1;
      dev_net_iter_bounds(nb, ne, net_cap, sn.top_nets, gv, rv.seed, rv.round_id, head_end,
                          tail_beg, tail_step);
      for (int phase = 0; phase < 2; ++phase) {
        int64_t lo = (phase == 0) ? nb : tail_beg;
        int64_t hi = (phase == 0) ? head_end : ne;
        int64_t stp = (phase == 0) ? 1 : tail_step;
        for (int64_t ti = lo; ti < hi; ti += stp) {
          if (*((volatile int*)&sm_ovf[wid])) break;
          int e = sn.v_nets[ti];
          int64_t add = sn.e_add[e];
          if (add <= 0) continue;
          int64_t pb = sn.e_ptr[e], pe = sn.e_ptr[e + 1];
          for (int64_t p = pb + lane; p < pe; p += 32) {
            int eu = sn.e_pins[p];
            if (eu == m_li || eu < 0 || eu >= sn.ext_len) continue;
            int c = ext.parent_ext[eu];
            if (c < 0 || c == r) continue;
            int wc = ext.pweight_ext[eu];
            if ((int64_t)wr + (int64_t)wc > (int64_t)rv.c_max) continue;
            if (ext.pcomm_ext && ext.pcomm_ext[eu] != r_comm) continue;

            uint32_t slot = ((uint32_t)c * 2654435761u) & (uint32_t)(kWarpHashSlots - 1);
            bool stored = false;
            for (int probe = 0; probe < 16; ++probe) {
              int cur_k = *((volatile int*)&sm_keys[wid][slot]);
              if (cur_k == c) {
                atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
                stored = true;
                break;
              }
              if (cur_k == -1) {
                int old = atomicCAS(&sm_keys[wid][slot], -1, c);
                if (old == -1 || old == c) {
                  if (old == -1) sm_w[wid][slot] = (wc > 1) ? wc : 1;
                  atomicAdd(&sm_vals[wid][slot], (unsigned long long)add);
                  stored = true;
                  break;
                }
              }
              slot = (slot + 1u) & (uint32_t)(kWarpHashSlots - 1);
            }
            if (!stored) {
              sm_ovf[wid] = 1;
              break;
            }
          }
        }
        if (*((volatile int*)&sm_ovf[wid])) break;
      }
      if (*((volatile int*)&sm_ovf[wid])) break;
    }
    __syncwarp();

    if (sm_ovf[wid]) {
      if (lane == 0) {
        out.target[li] = -1;
        out.score[li] = 0;
        if (out.target2) out.target2[li] = -1;
        if (out.score2) out.score2[li] = 0;
        ovf_li[atomicAdd(ovf_cnt, 1)] = li;
      }
      continue;
    }

    int best_c = -1, alt_c = -1;
    int64_t best_sc = 0, alt_sc = 0;
    int best_wc = 1, alt_wc = 1;
    for (int s = lane; s < kWarpHashSlots; s += 32) {
      int c = sm_keys[wid][s];
      if (c >= 0) {
        int64_t sc = (int64_t)sm_vals[wid][s];
        int wc = sm_w[wid][s];
        dev_insert_top2(r, wr, c, sc, wc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                        rv.sink_first, rv.seed, rv.round_id);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      int oc = __shfl_down_sync(0xffffffffu, best_c, off);
      int64_t osc = __shfl_down_sync(0xffffffffu, best_sc, off);
      int owc = __shfl_down_sync(0xffffffffu, best_wc, off);
      int oac = __shfl_down_sync(0xffffffffu, alt_c, off);
      int64_t oasc = __shfl_down_sync(0xffffffffu, alt_sc, off);
      int oawc = __shfl_down_sync(0xffffffffu, alt_wc, off);
      dev_insert_top2(r, wr, oc, osc, owc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                      rv.sink_first, rv.seed, rv.round_id);
      dev_insert_top2(r, wr, oac, oasc, oawc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                      rv.sink_first, rv.seed, rv.round_id);
    }
    if (lane == 0) {
      out.target[li] = best_c;
      out.score[li] = (best_c >= 0) ? (int64_t)dev_norm_score_u32(best_sc, wr, best_wc) : 0LL;
      bool keep_alt = (best_c >= 0 && dev_is_sink(best_c, rv.seed, rv.round_id) && alt_c >= 0 &&
                       dev_alt_passes_floor(wr, best_sc, best_wc, alt_sc, alt_wc));
      out.target2[li] = keep_alt ? alt_c : -1;
      out.score2[li] = keep_alt ? (int64_t)dev_norm_score_u32(alt_sc, wr, alt_wc) : 0LL;
    }
  }
}

// Tier 2: Block-level dynamic shared-memory fallback (2048 or 4096 slots) for high-degree roots.
// Remaining mega-roots that overflow even the CTA table are appended to ovf2_li for Tier 3.
__global__ void k_propose_root_cta(int n_ovf, const int* __restrict__ ovf_li, int cta_slots,
                                   CoarsenRootView rv, SmallNetsView sn, CoarsenExtView ext,
                                   CoarsenProposalOut out, int* __restrict__ ovf2_cnt,
                                   int* __restrict__ ovf2_li) {
  extern __shared__ unsigned long long dyn_smem[];
  unsigned long long* sm_vals = dyn_smem;
  int* sm_keys = reinterpret_cast<int*>(sm_vals + cta_slots);
  int* sm_w = sm_keys + cta_slots;
  __shared__ int sm_ovf;

  if (blockIdx.x >= n_ovf) return;
  const uint32_t slot_mask = (uint32_t)(cta_slots - 1);
  for (int s = threadIdx.x; s < cta_slots; s += blockDim.x) {
    sm_keys[s] = -1;
    sm_vals[s] = 0ULL;
    sm_w[s] = 1;
  }
  if (threadIdx.x == 0) sm_ovf = 0;
  __syncthreads();

  int li = ovf_li[blockIdx.x];
  int r = rv.v_lo + li;
  int wr = rv.loc_weight[li];
  int r_comm = rv.loc_comm_id ? rv.loc_comm_id[li] : 0;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;

  int64_t mb = rv.root_ptr[li], me = rv.root_ptr[li + 1];
  int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
  for (int64_t mi = mb; mi < me; ++mi) {
    int m_li = rv.root_members[mi];
    int gv = rv.v_lo + m_li;
    int64_t nb = sn.v_ptr[m_li], ne = sn.v_ptr[m_li + 1];
    int64_t head_end = ne, tail_beg = ne, tail_step = 1;
    dev_net_iter_bounds(nb, ne, net_cap, sn.top_nets, gv, rv.seed, rv.round_id, head_end, tail_beg,
                        tail_step);
    for (int phase = 0; phase < 2; ++phase) {
      int64_t lo = (phase == 0) ? nb : tail_beg;
      int64_t hi = (phase == 0) ? head_end : ne;
      int64_t stp = (phase == 0) ? 1 : tail_step;
      for (int64_t ti = lo + (int64_t)wid * stp; ti < hi; ti += (int64_t)nwarps * stp) {
        if (*((volatile int*)&sm_ovf)) break;
        int e = sn.v_nets[ti];
        int64_t add = sn.e_add[e];
        if (add <= 0) continue;
        int64_t pb = sn.e_ptr[e], pe = sn.e_ptr[e + 1];
        for (int64_t p = pb + lane; p < pe; p += 32) {
          int eu = sn.e_pins[p];
          if (eu == m_li || eu < 0 || eu >= sn.ext_len) continue;
          int c = ext.parent_ext[eu];
          if (c < 0 || c == r) continue;
          int wc = ext.pweight_ext[eu];
          if ((int64_t)wr + (int64_t)wc > (int64_t)rv.c_max) continue;
          if (ext.pcomm_ext && ext.pcomm_ext[eu] != r_comm) continue;

          uint32_t slot = ((uint32_t)c * 2654435761u) & slot_mask;
          bool stored = false;
          for (int probe = 0; probe < 64; ++probe) {
            int old = atomicCAS(&sm_keys[slot], -1, c);
            if (old == -1 || old == c) {
              if (old == -1) sm_w[slot] = (wc > 1) ? wc : 1;
              atomicAdd(&sm_vals[slot], (unsigned long long)add);
              stored = true;
              break;
            }
            slot = (slot + 1u) & slot_mask;
          }
          if (!stored) {
            sm_ovf = 1;
            break;
          }
        }
      }
      if (*((volatile int*)&sm_ovf)) break;
    }
    if (*((volatile int*)&sm_ovf)) break;
  }
  __syncthreads();

  if (sm_ovf) {
    if (threadIdx.x == 0) {
      out.target[li] = -1;
      out.score[li] = 0;
      if (out.target2) out.target2[li] = -1;
      if (out.score2) out.score2[li] = 0;
      ovf2_li[atomicAdd(ovf2_cnt, 1)] = li;
    }
    return;
  }

  int best_c = -1, alt_c = -1;
  int64_t best_sc = 0, alt_sc = 0;
  int best_wc = 1, alt_wc = 1;
  for (int s = threadIdx.x; s < cta_slots; s += blockDim.x) {
    int c = sm_keys[s];
    if (c >= 0) {
      int64_t sc = (int64_t)sm_vals[s];
      int wc = sm_w[s];
      dev_insert_top2(r, wr, c, sc, wc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                      rv.sink_first, rv.seed, rv.round_id);
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    int64_t osc = __shfl_down_sync(0xffffffffu, best_sc, off);
    int owc = __shfl_down_sync(0xffffffffu, best_wc, off);
    int oac = __shfl_down_sync(0xffffffffu, alt_c, off);
    int64_t oasc = __shfl_down_sync(0xffffffffu, alt_sc, off);
    int oawc = __shfl_down_sync(0xffffffffu, alt_wc, off);
    dev_insert_top2(r, wr, oc, osc, owc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                    rv.sink_first, rv.seed, rv.round_id);
    dev_insert_top2(r, wr, oac, oasc, oawc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                    rv.sink_first, rv.seed, rv.round_id);
  }
  constexpr int kRedWarps = kBlockSize / 32;
  __shared__ int r_c[kRedWarps];
  __shared__ int64_t r_sc[kRedWarps];
  __shared__ int r_wc[kRedWarps];
  __shared__ int r_ac[kRedWarps];
  __shared__ int64_t r_asc[kRedWarps];
  __shared__ int r_awc[kRedWarps];
  if (lane == 0) {
    r_c[wid] = best_c;
    r_sc[wid] = best_sc;
    r_wc[wid] = best_wc;
    r_ac[wid] = alt_c;
    r_asc[wid] = alt_sc;
    r_awc[wid] = alt_wc;
  }
  __syncthreads();
  if (wid == 0) {
    int bc = (lane < nwarps) ? r_c[lane] : -1;
    int64_t bsc = (lane < nwarps) ? r_sc[lane] : 0LL;
    int bwc = (lane < nwarps) ? r_wc[lane] : 1;
    int ac = (lane < nwarps) ? r_ac[lane] : -1;
    int64_t asc = (lane < nwarps) ? r_asc[lane] : 0LL;
    int awc = (lane < nwarps) ? r_awc[lane] : 1;
    for (int off = kRedWarps >> 1; off > 0; off >>= 1) {
      int oc = __shfl_down_sync(0xffffffffu, bc, off);
      int64_t osc = __shfl_down_sync(0xffffffffu, bsc, off);
      int owc = __shfl_down_sync(0xffffffffu, bwc, off);
      int oac = __shfl_down_sync(0xffffffffu, ac, off);
      int64_t oasc = __shfl_down_sync(0xffffffffu, asc, off);
      int oawc = __shfl_down_sync(0xffffffffu, awc, off);
      dev_insert_top2(r, wr, oc, osc, owc, bc, bsc, bwc, ac, asc, awc, rv.sink_first, rv.seed,
                      rv.round_id);
      dev_insert_top2(r, wr, oac, oasc, oawc, bc, bsc, bwc, ac, asc, awc, rv.sink_first, rv.seed,
                      rv.round_id);
    }
    if (lane == 0) {
      out.target[li] = bc;
      out.score[li] = (bc >= 0) ? (int64_t)dev_norm_score_u32(bsc, wr, bwc) : 0LL;
      bool keep_alt = (bc >= 0 && dev_is_sink(bc, rv.seed, rv.round_id) && ac >= 0 &&
                       dev_alt_passes_floor(wr, bsc, bwc, asc, awc));
      out.target2[li] = keep_alt ? ac : -1;
      out.score2[li] = keep_alt ? (int64_t)dev_norm_score_u32(asc, wr, awc) : 0LL;
    }
  }
}

// Tier 3: Exact deterministic sort-based fallback for mega-roots overflowing the CTA hash table.
__global__ void k_ovf2_count_pins(int n_ovf2, const int* __restrict__ ovf2_li, CoarsenRootView rv,
                                  SmallNetsView sn, CoarsenExtView ext, int* __restrict__ out_cnt) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int bi = blockIdx.x * kWarpsPerBlock + wid;
  if (bi >= n_ovf2) return;

  int li = ovf2_li[bi];
  int r = rv.v_lo + li;
  int wr = rv.loc_weight[li];
  int r_comm = rv.loc_comm_id ? rv.loc_comm_id[li] : 0;
  int cnt = 0;

  int64_t mb = rv.root_ptr[li], me = rv.root_ptr[li + 1];
  int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
  for (int64_t mi = mb; mi < me; ++mi) {
    int m_li = rv.root_members[mi];
    int gv = rv.v_lo + m_li;
    int64_t nb = sn.v_ptr[m_li], ne = sn.v_ptr[m_li + 1];
    int64_t head_end = ne, tail_beg = ne, tail_step = 1;
    dev_net_iter_bounds(nb, ne, net_cap, sn.top_nets, gv, rv.seed, rv.round_id, head_end, tail_beg,
                        tail_step);
    for (int phase = 0; phase < 2; ++phase) {
      int64_t lo = (phase == 0) ? nb : tail_beg;
      int64_t hi = (phase == 0) ? head_end : ne;
      int64_t stp = (phase == 0) ? 1 : tail_step;
      for (int64_t ti = lo; ti < hi; ti += stp) {
        int e = sn.v_nets[ti];
        if (sn.e_add[e] <= 0) continue;
        int64_t pb = sn.e_ptr[e], pe = sn.e_ptr[e + 1];
        for (int64_t p = pb + lane; p < pe; p += 32) {
          int eu = sn.e_pins[p];
          if (eu == m_li || eu < 0 || eu >= sn.ext_len) continue;
          int c = ext.parent_ext[eu];
          if (c < 0 || c == r) continue;
          int wc = ext.pweight_ext[eu];
          if ((int64_t)wr + (int64_t)wc > (int64_t)rv.c_max) continue;
          if (ext.pcomm_ext && ext.pcomm_ext[eu] != r_comm) continue;
          ++cnt;
        }
      }
    }
  }
  for (int off = 16; off > 0; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
  if (lane == 0) out_cnt[bi] = cnt;
}

__global__ void k_ovf2_emit_pins(int nb, int b0, const int* __restrict__ ovf2_li,
                                 CoarsenRootView rv, SmallNetsView sn, CoarsenExtView ext,
                                 int* __restrict__ bcur, uint64_t* __restrict__ out_keys,
                                 int* __restrict__ out_idx, int64_t* __restrict__ out_add,
                                 int* __restrict__ out_wc) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int bi = blockIdx.x * kWarpsPerBlock + wid;
  if (bi >= nb) return;

  int li = ovf2_li[b0 + bi];
  int r = rv.v_lo + li;
  int wr = rv.loc_weight[li];
  int r_comm = rv.loc_comm_id ? rv.loc_comm_id[li] : 0;

  int64_t mb = rv.root_ptr[li], me = rv.root_ptr[li + 1];
  int64_t net_cap = (me - mb > 4) ? (kMaxNetsPerMember / 2) : kMaxNetsPerMember;
  for (int64_t mi = mb; mi < me; ++mi) {
    int m_li = rv.root_members[mi];
    int gv = rv.v_lo + m_li;
    int64_t nb_v = sn.v_ptr[m_li], ne_v = sn.v_ptr[m_li + 1];
    int64_t head_end = ne_v, tail_beg = ne_v, tail_step = 1;
    dev_net_iter_bounds(nb_v, ne_v, net_cap, sn.top_nets, gv, rv.seed, rv.round_id, head_end,
                        tail_beg, tail_step);
    for (int phase = 0; phase < 2; ++phase) {
      int64_t lo = (phase == 0) ? nb_v : tail_beg;
      int64_t hi = (phase == 0) ? head_end : ne_v;
      int64_t stp = (phase == 0) ? 1 : tail_step;
      for (int64_t ti = lo; ti < hi; ti += stp) {
        int e = sn.v_nets[ti];
        int64_t add = sn.e_add[e];
        if (add <= 0) continue;
        int64_t pb = sn.e_ptr[e], pe = sn.e_ptr[e + 1];
        if (pe <= pb) continue;
        int64_t pe_aligned = pb + (((pe - pb) + 31) & ~31LL);
        for (int64_t p = pb + lane; p < pe_aligned; p += 32) {
          bool valid = false;
          int c = -1, wc = 1;
          if (p < pe) {
            int eu = sn.e_pins[p];
            if (eu != m_li && eu >= 0 && eu < sn.ext_len) {
              int cc = ext.parent_ext[eu];
              if (cc >= 0 && cc != r) {
                int wcc = ext.pweight_ext[eu];
                if ((int64_t)wr + (int64_t)wcc <= (int64_t)rv.c_max &&
                    (!ext.pcomm_ext || ext.pcomm_ext[eu] == r_comm)) {
                  valid = true;
                  c = cc;
                  wc = (wcc > 1) ? wcc : 1;
                }
              }
            }
          }
          uint32_t m = __ballot_sync(0xffffffffu, valid);
          if (m) {
            int wbase = 0;
            if (lane == 0) wbase = atomicAdd(&bcur[bi], __popc(m));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (valid) {
              int pos = wbase + __popc(m & ((1u << lane) - 1u));
              // Key layout: (batch_root_idx << 32) | candidate_root_gid.
              out_keys[pos] = pack_u64_pair((uint32_t)bi, (uint32_t)c);
              out_idx[pos] = pos;
              out_add[pos] = add;
              out_wc[pos] = wc;
            }
          }
        }
      }
    }
  }
}

// Warp run-length reduction over sorted (batch_root_idx, candidate_root_gid) entries.
__global__ void k_ovf2_reduce_roots(int nb, int b0, const int* __restrict__ ovf2_li,
                                    CoarsenRootView rv, const int* __restrict__ batch_ptr,
                                    const uint64_t* __restrict__ sorted_keys,
                                    const int* __restrict__ sorted_idx,
                                    const int64_t* __restrict__ padd,
                                    const int* __restrict__ pwc, CoarsenProposalOut out) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int bi = blockIdx.x * kWarpsPerBlock + wid;
  if (bi >= nb) return;
  int li = ovf2_li[b0 + bi];
  int r = rv.v_lo + li;
  int wr = rv.loc_weight[li];
  int beg = batch_ptr[bi], end = batch_ptr[bi + 1];
  int len = end - beg;
  int chunk = (len + 31) >> 5;
  int p0 = beg + lane * chunk;
  int p1 = (p0 + chunk < end) ? (p0 + chunk) : end;
  if (p0 > end) p0 = end;
  if (p1 > end) p1 = end;
  if (lane > 0 && p0 < end && p0 > beg) {
    while (p0 < end && sorted_keys[p0] == sorted_keys[p0 - 1]) ++p0;
  }
  if (p1 < end && p1 > beg) {
    while (p1 < end && sorted_keys[p1] == sorted_keys[p1 - 1]) ++p1;
  }

  int best_c = -1, best_wc = 1, alt_c = -1, alt_wc = 1;
  int64_t best_sc = 0, alt_sc = 0;
  int p = p0;
  while (p < p1) {
    uint64_t key = sorted_keys[p];
    int c = (int)unpack_u64_lo(key);
    int wc = pwc[sorted_idx[p]];
    int64_t sum = 0;
    while (p < p1 && sorted_keys[p] == key) {
      sum += padd[sorted_idx[p]];
      ++p;
    }
    dev_insert_top2(r, wr, c, sum, wc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                    rv.sink_first, rv.seed, rv.round_id);
  }
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    int64_t osc = __shfl_down_sync(0xffffffffu, best_sc, off);
    int owc = __shfl_down_sync(0xffffffffu, best_wc, off);
    int oac = __shfl_down_sync(0xffffffffu, alt_c, off);
    int64_t oasc = __shfl_down_sync(0xffffffffu, alt_sc, off);
    int oawc = __shfl_down_sync(0xffffffffu, alt_wc, off);
    dev_insert_top2(r, wr, oc, osc, owc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                    rv.sink_first, rv.seed, rv.round_id);
    dev_insert_top2(r, wr, oac, oasc, oawc, best_c, best_sc, best_wc, alt_c, alt_sc, alt_wc,
                    rv.sink_first, rv.seed, rv.round_id);
  }
  if (lane == 0) {
    out.target[li] = best_c;
    out.score[li] = (best_c >= 0) ? (int64_t)dev_norm_score_u32(best_sc, wr, best_wc) : 0LL;
    bool keep_alt = (best_c >= 0 && dev_is_sink(best_c, rv.seed, rv.round_id) && alt_c >= 0 &&
                     dev_alt_passes_floor(wr, best_sc, best_wc, alt_sc, alt_wc));
    out.target2[li] = keep_alt ? alt_c : -1;
    out.score2[li] = keep_alt ? (int64_t)dev_norm_score_u32(alt_sc, wr, alt_wc) : 0LL;
  }
}

__global__ void k_promote_alt_targets(int loc, int v_lo, uint64_t seed, int round_id,
                                      const int* __restrict__ loc_parent,
                                      const int* __restrict__ target2,
                                      const int64_t* __restrict__ score2,
                                      int* __restrict__ out_target, int64_t* __restrict__ out_score,
                                      int* __restrict__ retry_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int r = v_lo + li;
  if (loc_parent[li] == r && !dev_is_sink(r, seed, round_id) && target2[li] >= 0) {
    out_target[li] = target2[li];
    out_score[li] = score2[li];
    atomicAdd(retry_cnt, 1);
  } else {
    out_target[li] = -1;
    out_score[li] = 0;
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
    const int* __restrict__ out_target, unsigned long long* __restrict__ hub_best) {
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
    int wr = loc_weight[li];
    if ((int64_t)wr + (int64_t)wt > (int64_t)c_max) continue;
    if (loc_comm_id && loc_comm_id[li] != ct) continue;
    uint32_t sc32 = dev_norm_score_u32(add, wr, wt);
    // Packed (norm_score << 32) | ~target so atomicMax prefers highest score, then lowest target ID.
    unsigned long long cand = (unsigned long long)pack_u64_pair(sc32, ~(uint32_t)t);
    atomicMax(&hub_best[li], cand);
  }
}

// ---------- Sharded hub anchor proposal ----------

__device__ __forceinline__ bool dev_better_anchor_cached(int a, int wa, bool sa, uint64_t ha,
                                                         int b, int wb, bool sb, uint64_t hb) {
  if (sa != sb) return sa;
  if (wa != wb) return wa < wb;
  if (ha != hb) return ha < hb;
  return a < b;
}

__device__ __forceinline__ uint32_t dev_pack_anchor_key(bool sr, int wr, uint64_t hr) {
  uint32_t top = sr ? 0u : 1u;
  if (wr >= 32767) return (top << 31) | (32767u << 16);
  uint32_t w15 = (wr <= 0) ? 0u : (uint32_t)wr;
  return (top << 31) | (w15 << 16) | (uint32_t)(hr >> 48);
}

__global__ void k_build_hub_anchor_keys(int loc, uint64_t seed, int round_id,
                                        const int* __restrict__ loc_parent,
                                        const int* __restrict__ pweight_ext,
                                        uint32_t* __restrict__ out_keys) {
  int u_li = blockIdx.x * blockDim.x + threadIdx.x;
  if (u_li >= loc) return;
  int r = loc_parent[u_li];
  if (r < 0) {
    out_keys[u_li] = 0xffffffffu;
    return;
  }
  bool sr = dev_is_sink(r, seed, round_id);
  int wr = pweight_ext[u_li];
  uint64_t hr = (wr >= 32767) ? 0ULL : dev_mix64(r, seed + (uint64_t)round_id);
  out_keys[u_li] = dev_pack_anchor_key(sr, wr, hr);
}

__global__ void k_build_hub_apply_eligible(int loc, int v_lo, int v_hi, uint64_t seed, int round_id,
                                           const int* __restrict__ loc_parent,
                                           const int* __restrict__ out_target,
                                           uint32_t* __restrict__ out_bits) {
  int word_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int base = word_idx << 5;
  if (base >= loc) return;
  uint32_t mask = 0u;
  int lim = (base + 32 <= loc) ? 32 : (loc - base);
  for (int b = 0; b < lim; ++b) {
    int r = loc_parent[base + b];
    if (r >= v_lo && r < v_hi && !dev_is_sink(r, seed, round_id)) {
      int li = r - v_lo;
      if (loc_parent[li] == r && out_target[li] < 0) mask |= (1u << b);
    }
  }
  out_bits[word_idx] = mask;
}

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

  const uint64_t hsd = seed + (uint64_t)round_id;
  int a0 = -1, w0 = 0, c0 = 0;
  bool s0 = false;
  uint64_t h0 = 0ULL;
  int a1 = -1, w1 = 0, c1 = 0;
  bool s1 = false;
  uint64_t h1 = 0ULL;
  int64_t pb = hub_ptr[hi], pe = hub_ptr[hi + 1];
  for (int64_t p = pb + lane; p < pe; p += 32) {
    int u = hub_data[p];
    if (u < v_lo || u >= v_hi) continue;
    int u_li = u - v_lo;
    int r = loc_parent[u_li];
    if (r < 0 || r == a0 || r == a1) continue;
    int wr = pweight_ext[u_li];
    bool sr = dev_is_sink(r, seed, round_id);
    // Quick prune before computing dev_mix64 when a1 is already strictly better on (sink, weight)
    if (a1 >= 0) {
      if (sr != s1) {
        if (!sr) continue;
      } else if (wr > w1) {
        continue;
      }
    }
    uint64_t hr = dev_mix64(r, hsd);
    int cr = pcomm_ext ? pcomm_ext[u_li] : 0;
    if (a0 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a0, w0, s0, h0)) {
      a1 = a0; w1 = w0; c1 = c0; s1 = s0; h1 = h0;
      a0 = r;  w0 = wr; c0 = cr; s0 = sr; h0 = hr;
    } else if (a1 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a1, w1, s1, h1)) {
      a1 = r;  w1 = wr; c1 = cr; s1 = sr; h1 = hr;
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

constexpr int64_t kHubLocalAncTilePins = 16384;

__global__ void k_init_anc6_empty(int n_hubs, int* __restrict__ anc6) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  if (hi >= n_hubs) return;
  anc6[hi * 6 + 0] = -1;
  anc6[hi * 6 + 1] = 0;
  anc6[hi * 6 + 2] = 0;
  anc6[hi * 6 + 3] = -1;
  anc6[hi * 6 + 4] = 0;
  anc6[hi * 6 + 5] = 0;
}

__global__ void k_hub_local_anchors_tiled(
    int64_t tot_hp, int n_hubs, int v_lo, int v_hi, uint64_t seed, int round_id,
    const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
    const uint32_t* __restrict__ anc_keys, const int* __restrict__ loc_parent,
    const int* __restrict__ pweight_ext, const int* __restrict__ pcomm_ext,
    int* __restrict__ loc_anc6, int* __restrict__ part_cnt, uint64_t* __restrict__ part_keys,
    int* __restrict__ part_anc6) {
  __shared__ int sm_lo, sm_hi;
  __shared__ int sm_a[kBlockSize / 32][6];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kHubLocalAncTilePins;
  if (p_lo >= tot_hp || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kHubLocalAncTilePins;
  if (p_hi > tot_hp) p_hi = tot_hp;
  if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int hi_lo = sm_lo, hi_hi = sm_hi;
  const uint64_t hsd = seed + (uint64_t)round_id;

  if (hi_hi - hi_lo < 8) {
    for (int hi = hi_lo; hi <= hi_hi; ++hi) {
      int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      if (eb >= ee) continue;
      int a0 = -1, w0 = 0, c0 = 0, a1 = -1, w1 = 0, c1 = 0;
      bool s0 = false, s1 = false;
      uint64_t h0 = 0ULL, h1 = 0ULL;
      uint32_t k0 = 0xffffffffu, k1 = 0xffffffffu;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        int u = hub_data[p];
        if (u < v_lo || u >= v_hi) continue;
        int u_li = u - v_lo;
        uint32_t ku = __ldg(&anc_keys[u_li]);
        if (ku == 0xffffffffu || (a1 >= 0 && ku > k1)) continue;
        int r = loc_parent[u_li];
        if (r < 0 || r == a0 || r == a1) continue;
        int wr = pweight_ext[u_li];
        bool sr = (ku >> 31) == 0u;
        uint64_t hr = dev_mix64(r, hsd);
        int cr = pcomm_ext ? pcomm_ext[u_li] : 0;
        if (a0 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a0, w0, s0, h0)) {
          a1 = a0; w1 = w0; c1 = c0; s1 = s0; h1 = h0; k1 = k0;
          a0 = r;  w0 = wr; c0 = cr; s0 = sr; h0 = hr; k0 = ku;
        } else if (a1 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a1, w1, s1, h1)) {
          a1 = r;  w1 = wr; c1 = cr; s1 = sr; h1 = hr; k1 = ku;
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
        sm_a[wid][0] = a0; sm_a[wid][1] = w0; sm_a[wid][2] = c0;
        sm_a[wid][3] = a1; sm_a[wid][4] = w1; sm_a[wid][5] = c1;
      }
      __syncthreads();
      if (wid == 0) {
        int ba0 = (lane < nwarps) ? sm_a[lane][0] : -1;
        int bw0 = (lane < nwarps) ? sm_a[lane][1] : 0;
        int bc0 = (lane < nwarps) ? sm_a[lane][2] : 0;
        int ba1 = (lane < nwarps) ? sm_a[lane][3] : -1;
        int bw1 = (lane < nwarps) ? sm_a[lane][4] : 0;
        int bc1 = (lane < nwarps) ? sm_a[lane][5] : 0;
        for (int off = nwarps >> 1; off > 0; off >>= 1) {
          int oa0 = __shfl_down_sync(0xffffffffu, ba0, off);
          int ow0 = __shfl_down_sync(0xffffffffu, bw0, off);
          int oc0 = __shfl_down_sync(0xffffffffu, bc0, off);
          int oa1 = __shfl_down_sync(0xffffffffu, ba1, off);
          int ow1 = __shfl_down_sync(0xffffffffu, bw1, off);
          int oc1 = __shfl_down_sync(0xffffffffu, bc1, off);
          dev_insert_anchor(oa0, ow0, oc0, ba0, bw0, bc0, ba1, bw1, bc1, seed, round_id);
          dev_insert_anchor(oa1, ow1, oc1, ba0, bw0, bc0, ba1, bw1, bc1, seed, round_id);
        }
        if (lane == 0) {
          if (eb == hb && ee == he) {
            loc_anc6[hi * 6 + 0] = ba0; loc_anc6[hi * 6 + 1] = bw0; loc_anc6[hi * 6 + 2] = bc0;
            loc_anc6[hi * 6 + 3] = ba1; loc_anc6[hi * 6 + 4] = bw1; loc_anc6[hi * 6 + 5] = bc1;
          } else if (ba0 >= 0) {
            int slot = atomicAdd(part_cnt, 1);
            part_keys[slot] = pack_u64_pair((uint32_t)hi, (uint32_t)slot);
            part_anc6[slot * 6 + 0] = ba0; part_anc6[slot * 6 + 1] = bw0; part_anc6[slot * 6 + 2] = bc0;
            part_anc6[slot * 6 + 3] = ba1; part_anc6[slot * 6 + 4] = bw1; part_anc6[slot * 6 + 5] = bc1;
          }
        }
      }
      __syncthreads();
    }
  } else {
    for (int hi = hi_lo + wid; hi <= hi_hi; hi += nwarps) {
      int64_t hb = hub_ptr[hi], he = hub_ptr[hi + 1];
      int64_t eb = (hb < p_lo) ? p_lo : hb;
      int64_t ee = (he > p_hi) ? p_hi : he;
      if (eb >= ee) continue;
      int a0 = -1, w0 = 0, c0 = 0, a1 = -1, w1 = 0, c1 = 0;
      bool s0 = false, s1 = false;
      uint64_t h0 = 0ULL, h1 = 0ULL;
      uint32_t k0 = 0xffffffffu, k1 = 0xffffffffu;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int u = hub_data[p];
        if (u < v_lo || u >= v_hi) continue;
        int u_li = u - v_lo;
        uint32_t ku = __ldg(&anc_keys[u_li]);
        if (ku == 0xffffffffu || (a1 >= 0 && ku > k1)) continue;
        int r = loc_parent[u_li];
        if (r < 0 || r == a0 || r == a1) continue;
        int wr = pweight_ext[u_li];
        bool sr = (ku >> 31) == 0u;
        uint64_t hr = dev_mix64(r, hsd);
        int cr = pcomm_ext ? pcomm_ext[u_li] : 0;
        if (a0 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a0, w0, s0, h0)) {
          a1 = a0; w1 = w0; c1 = c0; s1 = s0; h1 = h0; k1 = k0;
          a0 = r;  w0 = wr; c0 = cr; s0 = sr; h0 = hr; k0 = ku;
        } else if (a1 < 0 || dev_better_anchor_cached(r, wr, sr, hr, a1, w1, s1, h1)) {
          a1 = r;  w1 = wr; c1 = cr; s1 = sr; h1 = hr; k1 = ku;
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
        if (eb == hb && ee == he) {
          loc_anc6[hi * 6 + 0] = a0; loc_anc6[hi * 6 + 1] = w0; loc_anc6[hi * 6 + 2] = c0;
          loc_anc6[hi * 6 + 3] = a1; loc_anc6[hi * 6 + 4] = w1; loc_anc6[hi * 6 + 5] = c1;
        } else if (a0 >= 0) {
          int slot = atomicAdd(part_cnt, 1);
          part_keys[slot] = pack_u64_pair((uint32_t)hi, (uint32_t)slot);
          part_anc6[slot * 6 + 0] = a0; part_anc6[slot * 6 + 1] = w0; part_anc6[slot * 6 + 2] = c0;
          part_anc6[slot * 6 + 3] = a1; part_anc6[slot * 6 + 4] = w1; part_anc6[slot * 6 + 5] = c1;
        }
      }
    }
  }
}

__global__ void k_mark_anc_part_runs(int n_part, const uint64_t* __restrict__ sorted_keys,
                                     int* __restrict__ rflag) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_part) return;
  uint32_t hi = unpack_u64_hi(sorted_keys[i]);
  rflag[i] = (i == 0 || unpack_u64_hi(sorted_keys[i - 1]) != hi) ? 1 : 0;
}

__global__ void k_emit_anc_run_ptr(int n_part, const int* __restrict__ rflag,
                                   const int64_t* __restrict__ rslot, int* __restrict__ run_ptr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_part || !rflag[i]) return;
  run_ptr[(int)rslot[i]] = i;
}

__global__ void k_merge_hub_anchor_partials(int n_runs, uint64_t seed, int round_id,
                                            const int* __restrict__ run_ptr,
                                            const uint64_t* __restrict__ sorted_keys,
                                            const int* __restrict__ part_anc6,
                                            int* __restrict__ loc_anc6) {
  __shared__ int sm_a[kBlockSize / 32][6];
  int r = blockIdx.x;
  if (r >= n_runs) return;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int rb = run_ptr[r], re = run_ptr[r + 1];
  int hi = (int)unpack_u64_hi(sorted_keys[rb]);
  int a0 = -1, w0 = 0, c0 = 0, a1 = -1, w1 = 0, c1 = 0;
  for (int k = rb + tid; k < re; k += blockDim.x) {
    int slot = (int)unpack_u64_lo(sorted_keys[k]);
    dev_insert_anchor(part_anc6[slot * 6 + 0], part_anc6[slot * 6 + 1], part_anc6[slot * 6 + 2],
                      a0, w0, c0, a1, w1, c1, seed, round_id);
    dev_insert_anchor(part_anc6[slot * 6 + 3], part_anc6[slot * 6 + 4], part_anc6[slot * 6 + 5],
                      a0, w0, c0, a1, w1, c1, seed, round_id);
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
    sm_a[wid][0] = a0; sm_a[wid][1] = w0; sm_a[wid][2] = c0;
    sm_a[wid][3] = a1; sm_a[wid][4] = w1; sm_a[wid][5] = c1;
  }
  __syncthreads();
  if (wid == 0) {
    int ba0 = (lane < nwarps) ? sm_a[lane][0] : -1;
    int bw0 = (lane < nwarps) ? sm_a[lane][1] : 0;
    int bc0 = (lane < nwarps) ? sm_a[lane][2] : 0;
    int ba1 = (lane < nwarps) ? sm_a[lane][3] : -1;
    int bw1 = (lane < nwarps) ? sm_a[lane][4] : 0;
    int bc1 = (lane < nwarps) ? sm_a[lane][5] : 0;
    for (int off = nwarps >> 1; off > 0; off >>= 1) {
      int oa0 = __shfl_down_sync(0xffffffffu, ba0, off);
      int ow0 = __shfl_down_sync(0xffffffffu, bw0, off);
      int oc0 = __shfl_down_sync(0xffffffffu, bc0, off);
      int oa1 = __shfl_down_sync(0xffffffffu, ba1, off);
      int ow1 = __shfl_down_sync(0xffffffffu, bw1, off);
      int oc1 = __shfl_down_sync(0xffffffffu, bc1, off);
      dev_insert_anchor(oa0, ow0, oc0, ba0, bw0, bc0, ba1, bw1, bc1, seed, round_id);
      dev_insert_anchor(oa1, ow1, oc1, ba0, bw0, bc0, ba1, bw1, bc1, seed, round_id);
    }
    if (lane == 0) {
      loc_anc6[hi * 6 + 0] = ba0; loc_anc6[hi * 6 + 1] = bw0; loc_anc6[hi * 6 + 2] = bc0;
      loc_anc6[hi * 6 + 3] = ba1; loc_anc6[hi * 6 + 4] = bw1; loc_anc6[hi * 6 + 5] = bc1;
    }
  }
}

__global__ void k_hub_count_send(int n_hubs, int nranks, const int* __restrict__ hub_owner,
                                 int* __restrict__ send_cnt) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  int o = -1;
  if (hi < n_hubs) {
    int ow = hub_owner[hi];
    if (ow >= 0 && ow < nranks) o = ow;
  }
  uint32_t peers = __match_any_sync(0xffffffffu, o);
  int lane = threadIdx.x & 31;
  if (o >= 0 && lane == (__ffs((int)peers) - 1)) {
    atomicAdd(&send_cnt[o], __popc(peers));
  }
}

__global__ void k_hub_count_send_smem(int n_hubs, int nranks, const int* __restrict__ hub_owner,
                                      int* __restrict__ send_cnt) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();
  int hi = blockIdx.x * blockDim.x + tid;
  int o = -1;
  if (hi < n_hubs) {
    int ow = hub_owner[hi];
    if (ow >= 0 && ow < nranks) o = ow;
  }
  uint32_t peers = __match_any_sync(0xffffffffu, o);
  int lane = tid & 31;
  if (o >= 0 && lane == (__ffs((int)peers) - 1)) {
    atomicAdd(&sm[o], __popc(peers));
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm[r];
    if (c > 0) atomicAdd(&send_cnt[r], c);
  }
}

__global__ void k_hub_pack_send7(int n_hubs, int nranks, const int* __restrict__ hub_ids,
                                 const int* __restrict__ hub_owner, const int* __restrict__ loc_anc6,
                                 int* __restrict__ send_cur, int* __restrict__ send_order,
                                 int* __restrict__ send_buf) {
  int hi = blockIdx.x * blockDim.x + threadIdx.x;
  int o = -1;
  if (hi < n_hubs) {
    int ow = hub_owner[hi];
    if (ow >= 0 && ow < nranks) o = ow;
  }
  uint32_t peers = __match_any_sync(0xffffffffu, o);
  int lane = threadIdx.x & 31;
  int leader = __ffs((int)peers) - 1;
  int r_in_w = __popc(peers & ((1u << lane) - 1u));
  int w_base = 0;
  if (o >= 0 && lane == leader) w_base = atomicAdd(&send_cur[o], __popc(peers));
  w_base = __shfl_sync(0xffffffffu, w_base, leader);
  if (o >= 0) {
    int slot = w_base + r_in_w;
    send_order[slot] = hi;
    send_buf[slot * 7 + 0] = hub_ids[hi];
    for (int j = 0; j < 6; ++j) send_buf[slot * 7 + 1 + j] = loc_anc6[hi * 6 + j];
  }
}

__global__ void k_hub_pack_send7_smem(int n_hubs, int nranks, const int* __restrict__ hub_ids,
                                      const int* __restrict__ hub_owner,
                                      const int* __restrict__ loc_anc6, int* __restrict__ send_cur,
                                      int* __restrict__ send_order, int* __restrict__ send_buf) {
  extern __shared__ int sm[];
  int* sm_cnt = sm;
  int* sm_base = sm + nranks;
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();
  int hi = blockIdx.x * blockDim.x + tid;
  int o = -1;
  if (hi < n_hubs) {
    int ow = hub_owner[hi];
    if (ow >= 0 && ow < nranks) o = ow;
  }
  uint32_t peers = __match_any_sync(0xffffffffu, o);
  int lane = tid & 31;
  int leader = __ffs((int)peers) - 1;
  int r_in_w = __popc(peers & ((1u << lane) - 1u));
  int w_base = 0;
  if (o >= 0 && lane == leader) w_base = atomicAdd(&sm_cnt[o], __popc(peers));
  w_base = __shfl_sync(0xffffffffu, w_base, leader);
  int l_off = w_base + r_in_w;
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? atomicAdd(&send_cur[r], c) : 0;
  }
  __syncthreads();
  if (o >= 0) {
    int slot = sm_base[o] + l_off;
    send_order[slot] = hi;
    send_buf[slot * 7 + 0] = hub_ids[hi];
    for (int j = 0; j < 6; ++j) send_buf[slot * 7 + 1 + j] = loc_anc6[hi * 6 + j];
  }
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

constexpr int64_t kHubAnchorTilePins = 1024;

__device__ __forceinline__ void dev_apply_hub_pin(
    int u, int v_lo, int v_hi, int c_max, int a0, int w0, int c0, int a1, int w1, int c1,
    int64_t add, const uint32_t* __restrict__ elig_bits, const int* __restrict__ loc_parent,
    const int* __restrict__ loc_weight, const int* __restrict__ loc_comm_id,
    unsigned long long* __restrict__ hub_best) {
  if (u < v_lo || u >= v_hi) return;
  int u_li = u - v_lo;
  if ((__ldg(&elig_bits[u_li >> 5]) & (1u << (u_li & 31))) == 0u) return;
  int r = loc_parent[u_li];
  int li = r - v_lo;
  int t = (r != a0) ? a0 : a1;
  int wt = (r != a0) ? w0 : w1;
  int ct = (r != a0) ? c0 : c1;
  if (t < 0 || t == r) return;
  int wr = loc_weight[li];
  if ((int64_t)wr + (int64_t)wt > (int64_t)c_max) return;
  if (loc_comm_id && loc_comm_id[li] != ct) return;
  uint32_t sc32 = dev_norm_score_u32(add, wr, wt);
  unsigned long long cand = (unsigned long long)pack_u64_pair(sc32, ~(uint32_t)t);
  atomicMax(&hub_best[li], cand);
}

__global__ void k_hub_apply_anchors(
    int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int c_max, bool unit_net_w,
    const int* __restrict__ hub_w, const int* __restrict__ hub_size,
    const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
    const int* __restrict__ hub_anc6, const uint32_t* __restrict__ elig_bits,
    const int* __restrict__ loc_parent, const int* __restrict__ loc_weight,
    const int* __restrict__ loc_comm_id, unsigned long long* __restrict__ hub_best) {
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kHubAnchorTilePins;
  if (p_lo >= tot_pins || n_hubs <= 0) return;
  int64_t p_hi = p_lo + kHubAnchorTilePins;
  if (p_hi > tot_pins) p_hi = tot_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(hub_ptr, n_hubs, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(hub_ptr, n_hubs, p_hi - 1);
  __syncthreads();
  int hi_lo = sm_lo, hi_hi = sm_hi;
  if (hi_hi - hi_lo < 8) {
    for (int hi = hi_lo; hi <= hi_hi; ++hi) {
      int a0 = hub_anc6[hi * 6 + 0];
      if (a0 < 0) continue;
      int w0 = hub_anc6[hi * 6 + 1], c0 = hub_anc6[hi * 6 + 2];
      int a1 = hub_anc6[hi * 6 + 3], w1 = hub_anc6[hi * 6 + 4], c1 = hub_anc6[hi * 6 + 5];
      int w = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
      if (w < 1) w = 1;
      int sz = hub_size ? hub_size[hi] : 2;
      int denom = (sz > 1) ? (sz - 1) : 1;
      int64_t add = (1024LL * (int64_t)w) / (int64_t)denom;
      if (add < 1) add = 1;
      int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        dev_apply_hub_pin(hub_data[p], v_lo, v_hi, c_max, a0, w0, c0, a1, w1, c1, add, elig_bits,
                          loc_parent, loc_weight, loc_comm_id, hub_best);
      }
    }
  } else {
    for (int hi = hi_lo + wid; hi <= hi_hi; hi += nwarps) {
      int a0 = hub_anc6[hi * 6 + 0];
      if (a0 < 0) continue;
      int w0 = hub_anc6[hi * 6 + 1], c0 = hub_anc6[hi * 6 + 2];
      int a1 = hub_anc6[hi * 6 + 3], w1 = hub_anc6[hi * 6 + 4], c1 = hub_anc6[hi * 6 + 5];
      int w = (unit_net_w || !hub_w) ? 1 : hub_w[hi];
      if (w < 1) w = 1;
      int sz = hub_size ? hub_size[hi] : 2;
      int denom = (sz > 1) ? (sz - 1) : 1;
      int64_t add = (1024LL * (int64_t)w) / (int64_t)denom;
      if (add < 1) add = 1;
      int64_t eb = hub_ptr[hi], ee = hub_ptr[hi + 1];
      if (eb < p_lo) eb = p_lo;
      if (ee > p_hi) ee = p_hi;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        dev_apply_hub_pin(hub_data[p], v_lo, v_hi, c_max, a0, w0, c0, a1, w1, c1, add, elig_bits,
                          loc_parent, loc_weight, loc_comm_id, hub_best);
      }
    }
  }
}

__global__ void k_commit_hub_anchors(int loc, const unsigned long long* __restrict__ hub_best,
                                     int* __restrict__ out_target,
                                     int64_t* __restrict__ out_score) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (out_target[li] >= 0) return;
  unsigned long long b = hub_best[li];
  if (b == 0ULL) return;
  out_score[li] = (int64_t)unpack_u64_hi((uint64_t)b);
  out_target[li] = (int)(~unpack_u64_lo((uint64_t)b));
}

// ---------- Mutual and star arbitration. Arrays are length loc. ----------

__global__ void k_arb_count_send(int loc, int nranks, const int* __restrict__ v0,
                                 const int* __restrict__ target, int64_t* __restrict__ send_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = target[li];
  if (d < 0) return;
  int dest = dev_block_owner(d, nranks, v0);
  atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dest]), 5ULL);
}

__global__ void k_arb_pack_send(int loc, int v_lo, int nranks, const int* __restrict__ v0,
                                const int* __restrict__ target, const int64_t* __restrict__ score,
                                const int* __restrict__ loc_weight, int64_t* __restrict__ send_cur,
                                int* __restrict__ send_buf) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = target[li];
  if (d < 0) return;
  int s = v_lo + li;
  int dest = dev_block_owner(d, nranks, v0);
  int64_t pos =
      (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[dest]), 5ULL);
  uint64_t usc = (uint64_t)score[li];
  send_buf[pos + 0] = s;
  send_buf[pos + 1] = d;
  send_buf[pos + 2] = (int)unpack_u64_lo(usc);
  send_buf[pos + 3] = (int)unpack_u64_hi(usc);
  send_buf[pos + 4] = loc_weight[li];
}

__global__ void k_arb_recv_tie_keys(int n_in, uint64_t seed, int round_id,
                                    const int* __restrict__ recv_buf,
                                    uint64_t* __restrict__ out_keys, int* __restrict__ out_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  int64_t base = (int64_t)i * 5;
  int s = recv_buf[base + 0];
  int d = recv_buf[base + 1];
  uint32_t h32 = (uint32_t)(dev_pair_hash64(s, d, seed, round_id) >> 32);
  // Key layout: (pair_hash_hi32 << 32) | src_gid for deterministic tie-breaking.
  out_keys[i] = pack_u64_pair(h32, (uint32_t)s);
  out_idx[i] = i;
}

__global__ void k_arb_recv_keys_ordered(int n_in, const int* __restrict__ order_idx,
                                        const int* __restrict__ recv_buf,
                                        uint64_t* __restrict__ out_keys,
                                        int* __restrict__ out_idx) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_in) return;
  int ri = order_idx[pos];
  int64_t base = (int64_t)ri * 5;
  int d = recv_buf[base + 1];
  uint32_t lo = (uint32_t)recv_buf[base + 2];
  uint32_t hi = (uint32_t)recv_buf[base + 3];
  int64_t sc = (int64_t)pack_u64_pair(hi, lo);
  // Key layout: (dest_gid << 32) | ~score so ascending sort groups by destination, highest score first.
  uint32_t sc32 =
      (sc > (int64_t)0xffffffffu) ? 0xffffffffu : (sc < 0 ? 0u : (uint32_t)sc);
  out_keys[pos] = pack_u64_pair((uint32_t)d, ~sc32);
  out_idx[pos] = ri;
}

struct ArbOverflowRun {
  int start;
  int end;
  int64_t rem;
};

__global__ void k_arb_prep_ws_and_mutual(int n_in, int v_lo, int v_hi, int nranks, int c_max,
                                         const int* __restrict__ v0,
                                         const uint64_t* __restrict__ sorted_keys,
                                         const int* __restrict__ sorted_idx,
                                         const int* __restrict__ recv_buf,
                                         const int* __restrict__ loc_parent,
                                         const int* __restrict__ target,
                                         const int* __restrict__ loc_weight,
                                         uint32_t* __restrict__ keys_hi,
                                         int* __restrict__ src_arr, int64_t* __restrict__ ws_arr,
                                         int* __restrict__ has_nonpos_ws,
                                         int* __restrict__ acc_flag,
                                         int64_t* __restrict__ conf_cnt) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_in) return;
  uint32_t du = unpack_u64_hi(sorted_keys[pos]);
  int ri = sorted_idx[pos];
  int64_t base = (int64_t)ri * 5;
  int s = recv_buf[base + 0];
  int ws = recv_buf[base + 4];
  keys_hi[pos] = du;
  src_arr[pos] = s;
  ws_arr[pos] = (int64_t)ws;
  if (ws <= 0) atomicExch(has_nonpos_ws, 1);

  int d = (int)du;
  if (d < v_lo || d >= v_hi) return;
  int d_li = d - v_lo;
  if (loc_parent[d_li] != d) return;
  int d_tgt = target[d_li];
  if (d_tgt >= 0 && s == d_tgt && d < s) {
    if ((int64_t)loc_weight[d_li] + (int64_t)ws <= (int64_t)c_max) {
      acc_flag[ri] = 1;
      int dest = dev_block_owner(s, nranks, v0);
      atomicAdd(reinterpret_cast<unsigned long long*>(&conf_cnt[dest]), 2ULL);
    }
  }
}

__global__ void k_arb_accept_parallel(int n_in, int v_lo, int v_hi, int nranks, int c_max,
                                      const int* __restrict__ v0,
                                      const uint32_t* __restrict__ keys_hi,
                                      const int* __restrict__ sorted_idx,
                                      const int* __restrict__ src_arr,
                                      const int64_t* __restrict__ pref_w,
                                      const int* __restrict__ is_start,
                                      const int64_t* __restrict__ start_slot,
                                      const int64_t* __restrict__ run_end,
                                      const int* __restrict__ loc_parent,
                                      const int* __restrict__ target,
                                      const int* __restrict__ loc_weight,
                                      const int* __restrict__ has_nonpos_ws_ptr,
                                      int* __restrict__ acc_flag,
                                      int64_t* __restrict__ conf_cnt,
                                      int* __restrict__ ovf_cnt,
                                      ArbOverflowRun* __restrict__ ovf_runs) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  bool accepted = false;
  int dest = -1;
  if (pos < n_in) {
    int d = (int)keys_hi[pos];
    if (d >= v_lo && d < v_hi) {
      int d_li = d - v_lo;
      if (loc_parent[d_li] == d && target[d_li] < 0) {
        int64_t w0 = (int64_t)loc_weight[d_li];
        int64_t pw = pref_w[pos];
        if (w0 + pw <= (int64_t)c_max) {
          acc_flag[sorted_idx[pos]] = 1;
          accepted = true;
          dest = dev_block_owner(src_arr[pos], nranks, v0);
        } else {
          int st_f = is_start[pos];
          int64_t prev_pw = st_f ? 0LL : pref_w[pos - 1];
          if (st_f || (w0 + prev_pw <= (int64_t)c_max)) {
            int64_t rem = (int64_t)c_max - (w0 + prev_pw);
            int64_t rid = start_slot[pos] + (int64_t)st_f - 1;
            int end = (int)run_end[rid];
            if ((rem > 0 || *has_nonpos_ws_ptr != 0) && pos + 1 < end) {
              int idx = atomicAdd(ovf_cnt, 1);
              ovf_runs[idx] = {pos + 1, end, rem};
            }
          }
        }
      }
    }
  }
  unsigned int amask = __ballot_sync(0xffffffffu, accepted);
  if (accepted) {
    unsigned int m = __match_any_sync(amask, dest);
    if (lane == (__ffs(m) - 1)) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&conf_cnt[dest]),
                (unsigned long long)(2 * __popc(m)));
    }
  }
}

__global__ void k_arb_accept_overflow_warp(int n_ovf, int nranks, const int* __restrict__ v0,
                                           const int* __restrict__ sorted_idx,
                                           const int* __restrict__ src_arr,
                                           const int64_t* __restrict__ ws_arr,
                                           const int* __restrict__ has_nonpos_ws_ptr,
                                           const ArbOverflowRun* __restrict__ ovf_runs,
                                           int* __restrict__ acc_flag,
                                           int64_t* __restrict__ conf_cnt) {
  int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wid >= n_ovf) return;
  ArbOverflowRun run = ovf_runs[wid];
  int base = run.start;
  int end = run.end;
  int64_t rem = run.rem;
  bool allow_zero = (*has_nonpos_ws_ptr != 0);
  while (base < end && (rem > 0 || allow_zero)) {
    int pos = base + lane;
    int64_t w_l = (pos < end) ? ws_arr[pos] : 0;
    bool ok_l = (pos < end) && (w_l <= rem);
    unsigned int m = __ballot_sync(0xffffffffu, ok_l);
    while (m != 0 && (rem > 0 || allow_zero)) {
      int bit = __ffs(m) - 1;
      int p_acc = base + bit;
      int64_t wa = __shfl_sync(0xffffffffu, w_l, bit);
      if (wa <= rem) {
        if (lane == 0) {
          acc_flag[sorted_idx[p_acc]] = 1;
          int dest = dev_block_owner(src_arr[p_acc], nranks, v0);
          atomicAdd(reinterpret_cast<unsigned long long*>(&conf_cnt[dest]), 2ULL);
        }
        rem -= wa;
      }
      unsigned int clear_mask = (bit == 31) ? 0xffffffffu : ((1u << (bit + 1)) - 1u);
      m &= ~clear_mask;
      if (m != 0) m &= __ballot_sync(0xffffffffu, (pos < end) && (w_l <= rem));
    }
    base += 32;
  }
}

__global__ void k_arb_accept_pack(int n_in, int v_lo, int v_hi, int nranks,
                                  const int* __restrict__ v0, const int* __restrict__ acc_flag,
                                  const int* __restrict__ recv_buf, int* __restrict__ loc_weight,
                                  int64_t* __restrict__ conf_cur, int* __restrict__ conf_buf) {
  int ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= n_in || !acc_flag[ri]) return;
  int64_t base = (int64_t)ri * 5;
  int s = recv_buf[base + 0];
  int d = recv_buf[base + 1];
  int ws = recv_buf[base + 4];
  if (d >= v_lo && d < v_hi) atomicAdd(&loc_weight[d - v_lo], ws);
  int dest = dev_block_owner(s, nranks, v0);
  int64_t pos =
      (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&conf_cur[dest]), 2ULL);
  conf_buf[pos + 0] = s;
  conf_buf[pos + 1] = d;
}

__global__ void k_arb_apply_confirm(int64_t n_conf, int v_lo, int v_hi, const int* __restrict__ conf,
                                    int* __restrict__ loc_parent, int* __restrict__ got_cnt) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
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
  if (loc_parent[li] == v && (int64_t)loc_weight[li] * 2 <= (int64_t)c_max) {
    int p = atomicAdd(iso_cnt, 1);
    iso_list[p] = li;
  }
}

__global__ void k_iso_weight_keys(int n_iso, const int* __restrict__ iso_list,
                                  const int* __restrict__ loc_weight,
                                  uint64_t* __restrict__ out_keys) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_iso) return;
  int li = iso_list[i];
  uint32_t w = (loc_weight[li] > 0) ? (uint32_t)loc_weight[li] : 0u;
  // Key layout: (root_weight << 32) | local_idx to pair light roots deterministically.
  out_keys[i] = pack_u64_pair(w, (uint32_t)li);
}

__global__ void k_iso_comm_keys(int n_iso, const int* __restrict__ iso_list,
                                const int* __restrict__ loc_comm_id,
                                uint64_t* __restrict__ out_keys) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_iso) return;
  int li = iso_list[i];
  out_keys[i] = (uint64_t)(uint32_t)loc_comm_id[li];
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

bool propose_hub_anchors(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int v_lo,
                         int v_hi, int loc, int c_max, uint64_t seed, int round_id, bool has_comm,
                         const gpu::DevBuf<int>& d_loc_parent, const gpu::DevBuf<int>& d_loc_weight, const int* pweight_ext,
                         const int* pcomm_ext, const ScratchBuf<int>& d_target,
                         ScratchBuf<unsigned long long>* d_hub_best) {
  int n_hubs = (int)g.hub_ids.len;
  int any_hubs = (n_hubs > 0) ? 1 : 0;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &any_hubs, 1, MPI_INT, MPI_MAX, dc.comm);
  }
  if (!any_hubs) return true;

  cudaStream_t st = dc.stream;
  const int* loc_comm_ptr = (has_comm && g.comm_id.len == (size_t)loc) ? g.comm_id.ptr : nullptr;

  ScratchBuf<int> d_loc_anc6;
  if (n_hubs > 0) {
    if (!d_loc_anc6.ensure((size_t)n_hubs * 6, st)) return false;
    int64_t tot_hp_anc = (int64_t)g.hub_data.len;
    if (tot_hp_anc >= 65536) {
      int n_tiles = (int)((tot_hp_anc + kHubLocalAncTilePins - 1) / kHubLocalAncTilePins);
      int max_parts = n_tiles * 2;
      ScratchBuf<int> d_part_cnt, d_part_anc6;
      ScratchBuf<uint64_t> d_part_keys, d_part_sorted;
      if (!d_part_cnt.ensure(1, st) || !d_part_keys.ensure((size_t)max_parts, st) ||
          !d_part_anc6.ensure((size_t)max_parts * 6, st) ||
          cudaMemsetAsync(d_part_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
        return false;
      }
      ScratchBuf<uint32_t> d_anc_keys;
      if (loc > 0) {
        if (!d_anc_keys.ensure((size_t)loc, st)) return false;
        k_build_hub_anchor_keys<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, seed, round_id, d_loc_parent.ptr, pweight_ext, d_anc_keys.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      k_init_anc6_empty<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, d_loc_anc6.ptr);
      k_hub_local_anchors_tiled<<<n_tiles, kBlockSize, 0, st>>>(
          tot_hp_anc, n_hubs, v_lo, v_hi, seed, round_id, g.hub_ptr.ptr, g.hub_data.ptr,
          d_anc_keys.ptr, d_loc_parent.ptr, pweight_ext, pcomm_ext, d_loc_anc6.ptr, d_part_cnt.ptr,
          d_part_keys.ptr, d_part_anc6.ptr);
      int n_part = 0;
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(&n_part, d_part_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
              cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      if (n_part > 0) {
        if (!cub_sort_u64_endbit(st, n_part, d_part_keys.ptr, &d_part_sorted,
                                 sort_end_bit_hi32(n_hubs))) {
          return false;
        }
        ScratchBuf<int> d_rflag, d_run_ptr;
        ScratchBuf<int64_t> d_rslot;
        if (!d_rflag.ensure((size_t)n_part, st)) return false;
        k_mark_anc_part_runs<<<grid_for(n_part), kBlockSize, 0, st>>>(
            n_part, d_part_sorted.ptr, d_rflag.ptr);
        int64_t n_runs64 = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, d_rflag.ptr, n_part, &d_rslot, &n_runs64)) {
          return false;
        }
        int n_runs = (int)n_runs64;
        if (n_runs > 0) {
          if (!d_run_ptr.ensure((size_t)n_runs + 1, st)) return false;
          k_emit_anc_run_ptr<<<grid_for(n_part), kBlockSize, 0, st>>>(
              n_part, d_rflag.ptr, d_rslot.ptr, d_run_ptr.ptr);
          if (cudaGetLastError() != cudaSuccess ||
              cudaMemcpyAsync(d_run_ptr.ptr + n_runs, &n_part, sizeof(int), cudaMemcpyHostToDevice,
                              st) != cudaSuccess) {
            return false;
          }
          k_merge_hub_anchor_partials<<<n_runs, kBlockSize, 0, st>>>(
              n_runs, seed, round_id, d_run_ptr.ptr, d_part_sorted.ptr, d_part_anc6.ptr,
              d_loc_anc6.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    } else {
      int wblocks = (n_hubs + kWarpsPerBlock - 1) / kWarpsPerBlock;
      k_hub_local_anchors<<<wblocks, kWarpThreads, 0, st>>>(
          n_hubs, v_lo, v_hi, seed, round_id, g.hub_ptr.ptr, g.hub_data.ptr, d_loc_parent.ptr,
          pweight_ext, pcomm_ext, d_loc_anc6.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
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
    const bool use_smem_hub = (dc.nranks <= max_smem_ranks());
    if (n_hubs > 0) {
      if (use_smem_hub) {
        size_t sm1 = (size_t)dc.nranks * sizeof(int);
        if (!ensure_dyn_smem((const void*)k_hub_count_send_smem, sm1)) return false;
        k_hub_count_send_smem<<<grid_for(n_hubs), kBlockSize, sm1, st>>>(
            n_hubs, dc.nranks, g.hub_owner.ptr, d_scnt.ptr);
      } else {
        k_hub_count_send<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, dc.nranks, g.hub_owner.ptr, d_scnt.ptr);
      }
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
      if (use_smem_hub) {
        size_t sm2 = (size_t)dc.nranks * 2 * sizeof(int);
        if (!ensure_dyn_smem((const void*)k_hub_pack_send7_smem, sm2)) return false;
        k_hub_pack_send7_smem<<<grid_for(n_hubs), kBlockSize, sm2, st>>>(
            n_hubs, dc.nranks, g.hub_ids.ptr, g.hub_owner.ptr, d_loc_anc6.ptr, d_scur.ptr,
            d_send_order.ptr, d_sbuf.ptr);
      } else {
        k_hub_pack_send7<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, dc.nranks, g.hub_ids.ptr, g.hub_owner.ptr, d_loc_anc6.ptr, d_scur.ptr,
            d_send_order.ptr, d_sbuf.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    {
      gpu::ScopedCommTag _ct("coarsen_hub_anc_req");
      if (!gpu::device_alltoallv(dc, d_sbuf, send_cnt7, d_rbuf, recv_cnt7)) return false;
    }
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

    {
      gpu::ScopedCommTag _ct("coarsen_hub_anc_rep");
      if (!gpu::device_alltoallv_known(dc, d_reply6, reply_sc6, send_cnt6, d_back6)) return false;
    }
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
    int n_words = (loc + 31) >> 5;
    ScratchBuf<uint32_t> d_elig_bits;
    if (!d_elig_bits.ensure((size_t)n_words, st)) return false;
    k_build_hub_apply_eligible<<<grid_for(n_words), kBlockSize, 0, st>>>(
        loc, v_lo, v_hi, seed, round_id, d_loc_parent.ptr, d_target.ptr, d_elig_bits.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    int n_tiles = (int)((tot_hp + kHubAnchorTilePins - 1) / kHubAnchorTilePins);
    k_hub_apply_anchors<<<n_tiles, kBlockSize, 0, st>>>(
        tot_hp, n_hubs, v_lo, v_hi, c_max, g.unit_net_w, g.hub_w.ptr, g.hub_size.ptr,
        g.hub_ptr.ptr, g.hub_data.ptr, d_hub_anc6.ptr, d_elig_bits.ptr, d_loc_parent.ptr,
        d_loc_weight.ptr, loc_comm_ptr, d_hub_best->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool arbitrate_round_gpu(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int loc,
                         int v_lo, int v_hi, int c_max, uint64_t seed, int round_id,
                         const ScratchBuf<int>& d_target, const ScratchBuf<int64_t>& d_score,
                         gpu::DevBuf<int>* d_loc_parent, gpu::DevBuf<int>* d_loc_weight,
                         int* out_got, bool need_flatten = true) {
  cudaStream_t st = dc.stream;
  ScratchBuf<int64_t> d_send_cnt;
  if (!d_send_cnt.ensure((size_t)dc.nranks, st) ||
      cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int64_t), st) !=
          cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_arb_count_send<<<grid_for(loc), kBlockSize, 0, st>>>(loc, dc.nranks, g.v0.ptr, d_target.ptr,
                                                           d_send_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  std::vector<int64_t> send_cnt;
  if (!d_send_cnt.download(send_cnt)) return false;

  std::vector<int64_t> sdisp((size_t)dc.nranks, 0);
  int64_t tot_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = tot_send;
    tot_send += send_cnt[(size_t)r];
  }
  ScratchBuf<int64_t> d_send_cur;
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
  std::vector<int64_t> recv_cnt;
  {
    gpu::ScopedCommTag _ct("coarsen_arb_prop");
    if (!gpu::device_alltoallv(dc, d_send_buf, send_cnt, d_recv_buf, recv_cnt)) return false;
  }
  d_send_buf.reset();

  int n_in = (int)(d_recv_buf.len / 5);
  ScratchBuf<int> d_acc_flag;
  ScratchBuf<int64_t> d_conf_cnt;
  if (!d_conf_cnt.ensure((size_t)dc.nranks, st) ||
      cudaMemsetAsync(d_conf_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int64_t), st) !=
          cudaSuccess) {
    return false;
  }
  if (n_in > 0) {
    ScratchBuf<uint64_t> d_tk0, d_tk1, d_k0, d_k1;
    ScratchBuf<int> d_ti0, d_ti1, d_i0, d_i1;
    if (!d_tk0.ensure((size_t)n_in, st) || !d_ti0.ensure((size_t)n_in, st) ||
        !d_k0.ensure((size_t)n_in, st) || !d_i0.ensure((size_t)n_in, st) ||
        !d_acc_flag.ensure((size_t)n_in, st) ||
        cudaMemsetAsync(d_acc_flag.ptr, 0, (size_t)n_in * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    // Pass 1 orders proposals by (pair hash, source). Pass 2 orders by (destination, ~score).
    k_arb_recv_tie_keys<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, seed, round_id, d_recv_buf.ptr,
                                                               d_tk0.ptr, d_ti0.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_in, d_tk0.ptr, &d_tk1, d_ti0.ptr, &d_ti1)) {
      return false;
    }
    d_tk0.reset();
    d_tk1.reset();
    d_ti0.reset();
    k_arb_recv_keys_ordered<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, d_ti1.ptr, d_recv_buf.ptr, d_k0.ptr, d_i0.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_in, d_k0.ptr, &d_k1, d_i0.ptr, &d_i1)) {
      return false;
    }
    ScratchBuf<int> d_is_start, d_src_arr, d_has_nonpos_ws, d_ovf_cnt;
    ScratchBuf<uint32_t> d_keys_hi;
    ScratchBuf<int64_t> d_start_slot, d_run_end, d_ws_arr, d_pref_w;
    ScratchBuf<ArbOverflowRun> d_ovf_runs;
    int64_t n_runs = 0;
    if (!build_u64_hi32_run_bounds(st, n_in, d_k1.ptr, &d_is_start, &d_start_slot, &d_run_end,
                                   &n_runs) ||
        !d_keys_hi.ensure((size_t)n_in, st) || !d_src_arr.ensure((size_t)n_in, st) ||
        !d_ws_arr.ensure((size_t)n_in, st) || !d_pref_w.ensure((size_t)n_in, st) ||
        !d_has_nonpos_ws.ensure(1, st) || !d_ovf_cnt.ensure(1, st) ||
        !d_ovf_runs.ensure((size_t)std::max<int64_t>(1, n_runs), st) ||
        cudaMemsetAsync(d_has_nonpos_ws.ptr, 0, sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_ovf_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_arb_prep_ws_and_mutual<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, v_lo, v_hi, dc.nranks, c_max, g.v0.ptr, d_k1.ptr, d_i1.ptr, d_recv_buf.ptr,
        d_loc_parent->ptr, d_target.ptr, d_loc_weight->ptr, d_keys_hi.ptr, d_src_arr.ptr,
        d_ws_arr.ptr, d_has_nonpos_ws.ptr, d_acc_flag.ptr, d_conf_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_inclusive_sum_by_key_u32_i64(st, n_in, d_keys_hi.ptr, d_ws_arr.ptr, d_pref_w.ptr)) {
      return false;
    }
    k_arb_accept_parallel<<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, v_lo, v_hi, dc.nranks, c_max, g.v0.ptr, d_keys_hi.ptr, d_i1.ptr, d_src_arr.ptr,
        d_pref_w.ptr, d_is_start.ptr, d_start_slot.ptr, d_run_end.ptr, d_loc_parent->ptr,
        d_target.ptr, d_loc_weight->ptr, d_has_nonpos_ws.ptr, d_acc_flag.ptr, d_conf_cnt.ptr,
        d_ovf_cnt.ptr, d_ovf_runs.ptr);
    int n_ovf = 0;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n_ovf, d_ovf_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (n_ovf > 0) {
      int warps_per_blk = kBlockSize / 32;
      int n_blk = (n_ovf + warps_per_blk - 1) / warps_per_blk;
      k_arb_accept_overflow_warp<<<n_blk, kBlockSize, 0, st>>>(
          n_ovf, dc.nranks, g.v0.ptr, d_i1.ptr, d_src_arr.ptr, d_ws_arr.ptr, d_has_nonpos_ws.ptr,
          d_ovf_runs.ptr, d_acc_flag.ptr, d_conf_cnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }

  std::vector<int64_t> conf_cnt;
  if (!d_conf_cnt.download(conf_cnt)) return false;
  std::vector<int64_t> cdisp((size_t)dc.nranks, 0);
  int64_t tot_conf = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    cdisp[(size_t)r] = tot_conf;
    tot_conf += conf_cnt[(size_t)r];
  }
  ScratchBuf<int64_t> d_conf_cur;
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
  std::vector<int64_t> conf_rcnt;
  {
    gpu::ScopedCommTag _ct("coarsen_arb_conf");
    if (!gpu::device_alltoallv(dc, d_conf_send, conf_cnt, d_conf_recv, conf_rcnt)) return false;
  }
  d_conf_send.reset();

  int64_t n_conf = (int64_t)(d_conf_recv.len / 2);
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
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(&got_loc, &got_all, 1, MPI_INT, MPI_SUM, dc.comm);
  }

  // parent[x] = parent[parent[x]], one sparse gather.
  // On Pass 0 (need_flatten == false), every accepted destination d is either a sink or the
  // lower-ID half of a mutual pair, so parent[d] == d holds identically and flattening is a no-op.
  if (got_all > 0 && need_flatten) {
    gpu::ScopedCommTag _ct("coarsen_arb_flatten");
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

// Owns per-pass parent/weight/community buffers indexed by extended vertex ID eu in [0, ext_len).
// Call release_halo_bufs() once proposal kernels finish (before arbitration) to free peak VRAM.
struct ExtParentAttrs {
  gpu::DevBuf<int> d_parent_ext;
  gpu::DevBuf<int> d_pweight_halo;
  ScratchBuf<int> d_pw_ext;
  ScratchBuf<int> d_pc_ext;
  CoarsenExtView view{nullptr, nullptr, nullptr};

  explicit ExtParentAttrs(const gpu::DeviceComm& dc) : d_parent_ext(dc), d_pweight_halo(dc) {}

  void release_halo_bufs() {
    d_parent_ext.reset();
    d_pweight_halo.reset();
  }
};

// Phase 1 (per pass): Populate extended parent, weight, and community arrays for all local + ghost
// vertices referenced by small nets and owned large nets.
bool build_ext_parent_attrs(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                            const gpu::DeviceVertexHalo& coarsen_halo, int pass, int v_lo, int v_hi,
                            int loc, int ext_len, const int* ghost_gid_ptr, int c_max,
                            bool has_comm, const int* loc_comm_ptr,
                            const gpu::DevBuf<int>& d_loc_parent,
                            const gpu::DevBuf<int>& d_loc_weight, ExtParentAttrs* out) {
  cudaStream_t st = dc.stream;
  out->view.parent_ext = d_loc_parent.ptr;
  out->view.pweight_ext = d_loc_weight.ptr;
  out->view.pcomm_ext = loc_comm_ptr;

  if (dc.nranks <= 1) {
    if (pass >= 1 && loc > 0) {
      if (!out->d_pw_ext.ensure((size_t)loc, st)) return false;
      if (has_comm && !out->d_pc_ext.ensure((size_t)loc, st)) return false;
      k_materialize_parent_attrs<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, v_lo, v_hi, d_loc_parent.ptr, d_loc_weight.ptr, loc_comm_ptr, nullptr, nullptr,
          nullptr, 0, c_max + 1, out->d_pw_ext.ptr, has_comm ? out->d_pc_ext.ptr : nullptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      out->view.pweight_ext = out->d_pw_ext.ptr;
      out->view.pcomm_ext = has_comm ? out->d_pc_ext.ptr : nullptr;
    }
    return true;
  }

  if (pass == 0) {
    // Pass 0 fast path: every vertex is its own parent, so pull weight (+ comm_id) via the halo.
    if (!out->d_parent_ext.ensure((size_t)ext_len)) return false;
    if (ext_len > 0) {
      k_init_pass0_parent_ext<<<grid_for(ext_len), kBlockSize, 0, st>>>(
          ext_len, v_lo, loc, ghost_gid_ptr, out->d_parent_ext.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    out->view.parent_ext = out->d_parent_ext.ptr;
    if (!has_comm) {
      if (!gpu::device_halo_pull(dc, coarsen_halo, d_loc_weight, &out->d_pweight_halo)) {
        return false;
      }
      out->view.pweight_ext = out->d_pweight_halo.ptr;
      out->view.pcomm_ext = nullptr;
    } else {
      gpu::DevBuf<int64_t> d_loc_wc(dc), d_wc_ext(dc);
      if (!d_loc_wc.ensure((size_t)loc)) return false;
      if (loc > 0) {
        k_pack_i32_pair_to_i64<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, d_loc_weight.ptr, loc_comm_ptr, d_loc_wc.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!gpu::device_halo_pull(dc, coarsen_halo, d_loc_wc, &d_wc_ext)) return false;
      if (!out->d_pw_ext.ensure((size_t)ext_len, st) ||
          !out->d_pc_ext.ensure((size_t)ext_len, st)) {
        return false;
      }
      if (ext_len > 0) {
        k_unpack_i64_to_i32_pair<<<grid_for(ext_len), kBlockSize, 0, st>>>(
            ext_len, d_wc_ext.ptr, out->d_pw_ext.ptr, out->d_pc_ext.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      out->view.pweight_ext = out->d_pw_ext.ptr;
      out->view.pcomm_ext = out->d_pc_ext.ptr;
    }
    return true;
  }

  // Pass >= 1: pull current parent IDs across the halo, then sparsely gather remote root attrs.
  if (!gpu::device_halo_pull(dc, coarsen_halo, d_loc_parent, &out->d_parent_ext)) return false;
  out->view.parent_ext = out->d_parent_ext.ptr;

  ScratchBuf<int> d_rem_r_gid, d_rem_r_w;
  ScratchBuf<int64_t> d_rem_r_wc;
  int n_rem_r = 0;
  if (!extract_unique_remote_gids(st, g.n, v_lo, v_hi, out->d_parent_ext.ptr, ext_len, &d_rem_r_gid,
                                  &n_rem_r)) {
    return false;
  }
  if (!has_comm) {
    if (n_rem_r > 0 && !d_rem_r_w.ensure((size_t)n_rem_r, st)) return false;
    if (!gpu::device_gather_sorted_unique(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_weight,
                                          d_rem_r_gid.ptr, n_rem_r, c_max + 1, d_rem_r_w.ptr)) {
      return false;
    }
  } else {
    gpu::DevBuf<int64_t> d_loc_wc(dc);
    if (!d_loc_wc.ensure((size_t)loc)) return false;
    if (loc > 0) {
      k_pack_i32_pair_to_i64<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, d_loc_weight.ptr, loc_comm_ptr, d_loc_wc.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (n_rem_r > 0 && !d_rem_r_wc.ensure((size_t)n_rem_r, st)) return false;
    int64_t def_wc = (int64_t)pack_u64_pair((uint32_t)(c_max + 1), (uint32_t)(-1));
    if (!gpu::device_gather_sorted_unique_i64(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_wc,
                                              d_rem_r_gid.ptr, n_rem_r, def_wc, d_rem_r_wc.ptr)) {
      return false;
    }
  }

  if (!out->d_pw_ext.ensure((size_t)ext_len, st)) return false;
  if (has_comm && !out->d_pc_ext.ensure((size_t)ext_len, st)) return false;
  if (ext_len > 0) {
    k_materialize_parent_attrs<<<grid_for(ext_len), kBlockSize, 0, st>>>(
        ext_len, v_lo, v_hi, out->d_parent_ext.ptr, d_loc_weight.ptr, loc_comm_ptr, d_rem_r_gid.ptr,
        has_comm ? nullptr : d_rem_r_w.ptr, has_comm ? d_rem_r_wc.ptr : nullptr, n_rem_r, c_max + 1,
        out->d_pw_ext.ptr, has_comm ? out->d_pc_ext.ptr : nullptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  out->view.pweight_ext = out->d_pw_ext.ptr;
  out->view.pcomm_ext = has_comm ? out->d_pc_ext.ptr : nullptr;
  return true;
}

// Phase 2 (per pass): Group local vertices belonging to active non-sink roots (weight < c_max)
// into a CSR (d_root_ptr, d_root_members). On pass >= 1, members are sorted canonically by
// (root_li, member_li) for bitwise determinism across runs.
bool build_root_member_csr(cudaStream_t st, int pass, int loc, int v_lo, int v_hi, int c_max,
                           uint64_t seed, int round_id, const gpu::DevBuf<int>& d_loc_parent,
                           const gpu::DevBuf<int>& d_loc_weight, ScratchBuf<int64_t>* d_root_ptr,
                           ScratchBuf<int>* d_root_members, int* out_n_root_mem) {
  ScratchBuf<int> d_root_deg;
  if (!d_root_deg.ensure((size_t)loc, st) ||
      (loc > 0 && cudaMemsetAsync(d_root_deg.ptr, 0, (size_t)loc * sizeof(int), st) !=
                      cudaSuccess)) {
    return false;
  }
  if (loc > 0) {
    k_count_root_members<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, v_hi, c_max, seed, round_id, d_loc_parent.ptr, d_loc_weight.ptr,
        d_root_deg.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int64_t n_root_mem64 = 0;
  if (!build_csr_ptr_from_i32(st, d_root_deg.ptr, loc, d_root_ptr, &n_root_mem64)) return false;
  int n_root_mem = (int)n_root_mem64;

  ScratchBuf<int> d_root_cur;
  if (!d_root_cur.ensure((size_t)loc, st) || !d_root_members->ensure((size_t)n_root_mem, st)) {
    return false;
  }
  if (loc > 0 && n_root_mem > 0) {
    ScratchBuf<uint64_t> d_rm_keys, d_rm_sorted;
    if (!d_rm_keys.ensure((size_t)n_root_mem, st)) return false;
    k_copy_i64_to_i32<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_root_ptr->ptr, d_root_cur.ptr);
    k_fill_root_member_keys<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, v_hi, c_max, seed, round_id, d_loc_parent.ptr, d_loc_weight.ptr, d_root_cur.ptr,
        d_rm_keys.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (pass >= 1) {
      int64_t n_u = 0;
      if (!cub_sort_unique_u64_endbit(st, &d_rm_keys, &d_rm_sorted, &n_u, false,
                                      sort_end_bit_hi32(loc))) {
        return false;
      }
      k_unpack_root_members<<<grid_for(n_root_mem), kBlockSize, 0, st>>>(
          n_root_mem, d_rm_sorted.ptr, d_root_members->ptr);
    } else {
      k_unpack_root_members<<<grid_for(n_root_mem), kBlockSize, 0, st>>>(
          n_root_mem, d_rm_keys.ptr, d_root_members->ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  *out_n_root_mem = n_root_mem;
  return true;
}

// Phase 3 (per pass): 3-tier heavy-edge rating over LocalSmallNets for all active roots:
//   Tier 1 (warp): 128-slot static shared-memory hash table per warp.
//   Tier 2 (CTA):  2048/4096-slot dynamic shared-memory hash table per block for overflows.
//   Tier 3 (sort): exact batched radix-sort + run-length reduction for mega-roots.
bool propose_small_net_targets(cudaStream_t st, int loc, int n_root_mem, int n_small_nets,
                               CoarsenRootView rv, SmallNetsView sn_view, CoarsenExtView ext_view,
                               CoarsenProposalOut prop_out) {
  if (loc <= 0 || n_small_nets <= 0 || n_root_mem <= 0) return true;

  ScratchBuf<int> d_act_flag;
  ScratchBuf<int64_t> d_act_slot;
  if (!d_act_flag.ensure((size_t)loc, st)) return false;
  k_mark_active_roots<<<grid_for(loc), kBlockSize, 0, st>>>(loc, rv.root_ptr, d_act_flag.ptr);
  int64_t n_act64 = 0;
  if (!build_csr_ptr_from_i32(st, d_act_flag.ptr, loc, &d_act_slot, &n_act64)) return false;
  int n_act = (int)n_act64;
  if (n_act <= 0) return true;

  // Tier 1: Warp-level shared-memory rating.
  ScratchBuf<int> d_act_li, d_ovf_cnt, d_ovf_li;
  if (!d_act_li.ensure((size_t)n_act, st) || !d_ovf_cnt.ensure(1, st) ||
      !d_ovf_li.ensure((size_t)n_act, st) ||
      cudaMemsetAsync(d_ovf_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_scatter_active_list<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_act_flag.ptr, d_act_slot.ptr,
                                                              d_act_li.ptr);
  ScratchBuf<int> d_cursor;
  if (!d_cursor.ensure(1, st) || cudaMemsetAsync(d_cursor.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  static int cached_dev = -1;
  static int cached_max_blocks = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev != cached_dev || cached_max_blocks <= 0) {
    int sm_cnt = 108, bpsm = 8;
    cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, k_propose_root_warp, kProposeWarpThreads,
                                                  0);
    cached_dev = dev;
    cached_max_blocks = std::max(1, sm_cnt * std::max(1, bpsm));
  }
  int wblocks = std::min(cached_max_blocks, (n_act + kProposeWarpsPerBlock - 1) / kProposeWarpsPerBlock);
  k_propose_root_warp<<<wblocks, kProposeWarpThreads, 0, st>>>(
      n_act, d_act_li.ptr, rv, sn_view, ext_view, prop_out, d_ovf_cnt.ptr, d_ovf_li.ptr,
      d_cursor.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int n_ovf = 0;
  if (cudaMemcpyAsync(&n_ovf, d_ovf_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (n_ovf <= 0) return true;

  // Tier 2: Block-level (CTA) dynamic shared-memory rating for high-degree overflows.
  ScratchBuf<int> d_ovf2_cnt, d_ovf2_li;
  if (!d_ovf2_cnt.ensure(1, st) || !d_ovf2_li.ensure((size_t)n_ovf, st) ||
      cudaMemsetAsync(d_ovf2_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  int cta_slots = choose_cta_hash_slots((const void*)k_propose_root_cta);
  size_t cta_smem_bytes = (size_t)cta_slots * 16;
  k_propose_root_cta<<<n_ovf, kBlockSize, cta_smem_bytes, st>>>(
      n_ovf, d_ovf_li.ptr, cta_slots, rv, sn_view, ext_view, prop_out, d_ovf2_cnt.ptr,
      d_ovf2_li.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int n_ovf2 = 0;
  if (cudaMemcpyAsync(&n_ovf2, d_ovf2_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (n_ovf2 <= 0) return true;

  // Tier 3: Batched exact sort-and-reduce fallback for mega-roots overflowing the CTA hash table.
  ScratchBuf<int> d_ovf2_pcnt;
  ScratchBuf<int64_t> d_ovf2_pptr;
  if (!d_ovf2_pcnt.ensure((size_t)n_ovf2, st)) return false;
  int w2blocks = (n_ovf2 + kWarpsPerBlock - 1) / kWarpsPerBlock;
  k_ovf2_count_pins<<<w2blocks, kWarpThreads, 0, st>>>(n_ovf2, d_ovf2_li.ptr, rv, sn_view, ext_view,
                                                       d_ovf2_pcnt.ptr);
  int64_t tot_ovf2_pins = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_ovf2_pcnt.ptr, n_ovf2, &d_ovf2_pptr, &tot_ovf2_pins)) {
    return false;
  }
  if (tot_ovf2_pins <= 0) return true;

  std::vector<int64_t> h_pptr;
  if (!d_ovf2_pptr.download(h_pptr)) return false;
  constexpr int64_t kMaxBatchPins = 32000000LL;
  ScratchBuf<uint64_t> d_bk0, d_bk1;
  ScratchBuf<int> d_bi0, d_bi1, d_bwc, d_bptr, d_bcur;
  ScratchBuf<int64_t> d_badd;
  int b0 = 0;
  while (b0 < n_ovf2) {
    int b1 = b0 + 1;
    while (b1 < n_ovf2 && (h_pptr[(size_t)(b1 + 1)] - h_pptr[(size_t)b0]) <= kMaxBatchPins) {
      ++b1;
    }
    int nb = b1 - b0;
    int64_t bp64 = h_pptr[(size_t)b1] - h_pptr[(size_t)b0];
    if (bp64 <= 0) {
      b0 = b1;
      continue;
    }
    int bp = (int)bp64;
    std::vector<int> h_bptr((size_t)nb + 1, 0);
    for (int i = 0; i <= nb; ++i) {
      h_bptr[(size_t)i] = (int)(h_pptr[(size_t)(b0 + i)] - h_pptr[(size_t)b0]);
    }
    if (!d_bptr.upload(h_bptr, st) || !d_bcur.upload(h_bptr, st) || !d_bk0.ensure((size_t)bp, st) ||
        !d_bi0.ensure((size_t)bp, st) || !d_badd.ensure((size_t)bp, st) ||
        !d_bwc.ensure((size_t)bp, st)) {
      return false;
    }
    int wb = (nb + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_ovf2_emit_pins<<<wb, kWarpThreads, 0, st>>>(nb, b0, d_ovf2_li.ptr, rv, sn_view, ext_view,
                                                  d_bcur.ptr, d_bk0.ptr, d_bi0.ptr, d_badd.ptr,
                                                  d_bwc.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32_endbit(st, bp, d_bk0.ptr, &d_bk1, d_bi0.ptr, &d_bi1,
                                       sort_end_bit_hi32(nb))) {
      return false;
    }
    k_ovf2_reduce_roots<<<wb, kWarpThreads, 0, st>>>(nb, b0, d_ovf2_li.ptr, rv, d_bptr.ptr,
                                                     d_bk1.ptr, d_bi1.ptr, d_badd.ptr, d_bwc.ptr,
                                                     prop_out);
    if (cudaGetLastError() != cudaSuccess) return false;
    b0 = b1;
  }
  return true;
}

// Phase 4 (per pass): Fallback anchor proposals for roots still unmatched after small-net rating,
// scanning large owned nets and sharded hub nets via atomicMax on packed (score, ~target).
bool propose_large_and_hub_anchors(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                   int v_lo, int v_hi, int loc, const int* ghost_gid_ptr,
                                   int n_ghost, int c_max, uint64_t seed, int round_id,
                                   bool has_comm, const int* loc_comm_ptr,
                                   const gpu::DevBuf<int>& d_loc_parent,
                                   const gpu::DevBuf<int>& d_loc_weight, CoarsenExtView ext_view,
                                   ScratchBuf<int>* d_target, ScratchBuf<int64_t>* d_score) {
  cudaStream_t st = dc.stream;
  ScratchBuf<unsigned long long> d_hub_best;
  if (loc > 0) {
    if (!d_hub_best.ensure((size_t)loc, st) ||
        cudaMemsetAsync(d_hub_best.ptr, 0, (size_t)loc * sizeof(unsigned long long), st) !=
            cudaSuccess) {
      return false;
    }
  }
  if (g.owned_ids.len > 0 && loc > 0) {
    int max_small = std::min(g.tau_net, std::max(64, g.n / 4));
    k_anchor_large_owned<<<grid_for((int64_t)g.owned_ids.len), kBlockSize, 0, st>>>(
        (int)g.owned_ids.len, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, c_max, max_small, seed,
        round_id, g.unit_net_w, g.owned_w.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
        ext_view.parent_ext, ext_view.pweight_ext, ext_view.pcomm_ext, d_loc_weight.ptr,
        loc_comm_ptr, d_target->ptr, d_hub_best.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!propose_hub_anchors(dc, g, v_lo, v_hi, loc, c_max, seed, round_id, has_comm, d_loc_parent,
                           d_loc_weight, ext_view.pweight_ext, ext_view.pcomm_ext, *d_target,
                           &d_hub_best)) {
    return false;
  }
  if (loc > 0) {
    k_commit_hub_anchors<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_hub_best.ptr, d_target->ptr,
                                                               d_score->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_hub_best.reset();
  return cudaStreamSynchronize(st) == cudaSuccess;
}

// Phase 5 (per pass): Promote non-sink sources that were rejected by c_max in round 1 to their
// runner-up sink (d_target2) and run a second arbitration pass if any rank has candidates.
bool retry_secondary_sinks(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int loc,
                           int v_lo, int v_hi, int c_max, uint64_t seed, int round_id,
                           const ScratchBuf<int>& d_target2, const ScratchBuf<int64_t>& d_score2,
                           ScratchBuf<int>* d_target, ScratchBuf<int64_t>* d_score,
                           gpu::DevBuf<int>* d_loc_parent, gpu::DevBuf<int>* d_loc_weight,
                           int* out_got2) {
  *out_got2 = 0;
  cudaStream_t st = dc.stream;
  int loc_retry = 0;
  if (loc > 0) {
    ScratchBuf<int> d_rcnt;
    if (!d_rcnt.ensure(1, st) || cudaMemsetAsync(d_rcnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_promote_alt_targets<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, seed, round_id, d_loc_parent->ptr, d_target2.ptr, d_score2.ptr, d_target->ptr,
        d_score->ptr, d_rcnt.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&loc_retry, d_rcnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int any_retry = (loc_retry > 0) ? 1 : 0;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &any_retry, 1, MPI_INT, MPI_MAX, dc.comm);
  }
  if (!any_retry) return true;
  return arbitrate_round_gpu(dc, g, loc, v_lo, v_hi, c_max, seed, round_id + 100003, *d_target,
                             *d_score, d_loc_parent, d_loc_weight, out_got2);
}

// Phase 6 (post-pass fallback): If heavy-edge passes merged fewer than n/8 vertices, pair
// remaining light isolated roots locally in deterministic (comm_id, weight, li) order.
bool pair_isolated_roots(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int loc,
                         int v_lo, int v_hi, int c_max, int lvl_merges, const int* loc_comm_ptr,
                         gpu::DevBuf<int>* d_loc_parent, gpu::DevBuf<int>* d_loc_weight) {
  cudaStream_t st = dc.stream;
  int n_iso = 0;
  if (loc >= 2) {
    ScratchBuf<int> d_iso_cnt, d_iso_list;
    if (!d_iso_cnt.ensure(1, st) ||
        cudaMemsetAsync(d_iso_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_iso_list.ensure((size_t)loc, st)) {
      return false;
    }
    k_collect_iso_roots<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v_lo, c_max, d_loc_parent->ptr, d_loc_weight->ptr, d_iso_cnt.ptr, d_iso_list.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n_iso, d_iso_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (n_iso >= 2) {
      // Sort unmatched roots by (community id, weight, local index).
      ScratchBuf<uint64_t> d_ik0, d_ik1;
      ScratchBuf<int> d_iso_sorted;
      if (!d_ik0.ensure((size_t)n_iso, st)) return false;
      k_iso_weight_keys<<<grid_for(n_iso), kBlockSize, 0, st>>>(
          n_iso, d_iso_list.ptr, d_loc_weight->ptr, d_ik0.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_pairs_u64_i32(st, n_iso, d_ik0.ptr, &d_ik1, d_iso_list.ptr, &d_iso_sorted)) {
        return false;
      }
      if (loc_comm_ptr) {
        ScratchBuf<int> d_iso_comm_sorted;
        k_iso_comm_keys<<<grid_for(n_iso), kBlockSize, 0, st>>>(n_iso, d_iso_sorted.ptr,
                                                                loc_comm_ptr, d_ik0.ptr);
        if (cudaGetLastError() != cudaSuccess ||
            !cub_sort_pairs_u64_i32(st, n_iso, d_ik0.ptr, &d_ik1, d_iso_sorted.ptr,
                                    &d_iso_comm_sorted)) {
          return false;
        }
        d_iso_sorted = std::move(d_iso_comm_sorted);
      }
      int group_sz =
          ((int64_t)lvl_merges * 32 < (int64_t)g.n) ? std::max(2, std::min(8, c_max)) : 2;
      int n_groups = (n_iso + group_sz - 1) / group_sz;
      k_pair_iso_local<<<grid_for(n_groups), kBlockSize, 0, st>>>(
          n_iso, v_lo, group_sz, c_max, d_iso_sorted.ptr, loc_comm_ptr, d_loc_parent->ptr,
          d_loc_weight->ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }
  int any_iso = (loc >= 2 && n_iso >= 2) ? 1 : 0;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &any_iso, 1, MPI_INT, MPI_MAX, dc.comm);
  }
  if (any_iso) {
    // Flatten parent[x] = parent[parent[x]] after local isolate pairing.
    gpu::DevBuf<int> d_p_flat(dc);
    if (!d_p_flat.ensure((size_t)loc) ||
        !gpu::device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, g.v0, *d_loc_parent, d_loc_parent->ptr,
                                   loc, -1, d_p_flat.ptr)) {
      return false;
    }
    *d_loc_parent = std::move(d_p_flat);
  }
  return true;
}

// Phase 7: Assign contiguous coarse vertex IDs per rank, build coarse_of[], remap and deduplicate
// all owned/hub hyperedges into the coarse DeviceDistGraph, and propagate community IDs.
bool finalize_coarse_graph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                           const gpu::CoarsenParams& params, int v_lo, int v_hi, int loc,
                           bool has_comm, const int* loc_comm_ptr, gpu::DevBuf<int>* d_loc_parent,
                           gpu::DevBuf<int>* d_loc_weight, gpu::DeviceVertexHalo* coarsen_halo,
                           gpu::CoarsenOutput* res) {
  cudaStream_t st = dc.stream;
  ScratchBuf<int> d_is_root;
  ScratchBuf<int64_t> d_rslot_ptr;
  int64_t loc_roots64 = 0;
  if (loc > 0) {
    if (!d_is_root.ensure((size_t)loc, st)) return false;
    k_mark_local_roots<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, d_loc_parent->ptr,
                                                             d_is_root.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_is_root.ptr, loc, &d_rslot_ptr, &loc_roots64)) {
      return false;
    }
  }
  int loc_roots = (int)loc_roots64;
  std::vector<int> root_cnts((size_t)dc.nranks, loc_roots);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(&loc_roots, 1, MPI_INT, root_cnts.data(), 1, MPI_INT, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }
  std::vector<int> v0_new((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r) {
    v0_new[(size_t)r + 1] = v0_new[(size_t)r] + root_cnts[(size_t)r];
  }
  int ncoarse = v0_new[(size_t)dc.nranks];

  res->ncoarse = ncoarse;
  res->shrunk = (ncoarse < g.n && ncoarse > 0);
  if (!res->shrunk) return true;

  gpu::DevBuf<int> d_loc_rid(dc), d_loc_vw_new(dc), d_v0_new(dc);
  if (!d_loc_rid.ensure((size_t)loc) || !d_loc_vw_new.ensure((size_t)loc_roots) ||
      !d_v0_new.upload(v0_new) || !res->coarse_of.ensure((size_t)loc)) {
    return false;
  }
  if (loc > 0) {
    k_assign_local_root_ids<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v0_new[(size_t)dc.rank], d_is_root.ptr, d_rslot_ptr.ptr, d_loc_weight->ptr,
        d_loc_rid.ptr, d_loc_vw_new.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  {
    gpu::ScopedCommTag _ct("coarsen_finalize_coarse_of");
    if (!gpu::device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, g.v0, d_loc_rid, d_loc_parent->ptr,
                                   loc, -1, res->coarse_of.ptr)) {
      return false;
    }
  }

  // Free matching state before graph contraction allocates the coarse hyperedges.
  d_loc_parent->reset();
  d_loc_weight->reset();
  d_loc_rid.reset();

  {
    gpu::ScopedCommTag _ct("coarsen_remap");
    if (!gpu::device_remap_graph(dc, g, res->coarse_of, ncoarse, d_v0_new, d_loc_vw_new,
                                 /*fanout=*/true, /*build_inc=*/false, &res->coarse,
                                 params.locked_direct, coarsen_halo)) {
      return false;
    }
  }
  d_loc_vw_new.reset();
  d_v0_new.reset();

  if (ncoarse > 0) {
    gpu::ScopedCommTag _ct("coarsen_dedup");
    if (!gpu::device_dedup_compact_nets(dc, &res->coarse, /*majority_owner=*/true,
                                        /*defer_incidence=*/true)) {
      return false;
    }
  }
  if (has_comm) {
    gpu::DevBuf<int> d_loc_comm(dc);
    if (!d_loc_comm.ensure((size_t)loc_roots)) return false;
    if (loc > 0 && loc_roots > 0 && loc_comm_ptr) {
      k_propagate_comm_id<<<grid_for(loc), kBlockSize, 0, st>>>(
          loc, d_is_root.ptr, d_rslot_ptr.ptr, loc_comm_ptr, d_loc_comm.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    res->coarse.comm_id = std::move(d_loc_comm);
    res->coarse.has_comm_id = true;
  }
  return true;
}

}  // namespace

namespace gpu {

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
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&lc, &ac, 1, MPI_INT, MPI_MAX, dc.comm);
    }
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

  // Detect ultra-dense coarsened social hairballs (e.g. GAP-twitter / LiveJournal1 deep cores:
  // >= 15M total pins with avg_deg >= 512, well above kMaxNetsPerMember=256).
  // Two complementary levers:
  //   1) Cap max_small to 16 (or 8 when avg_owned_deg >= 2048) so low-e_add size-9..64 nets
  //      that would be truncated past each vertex's top-256 list aren't shipped across IB/sorted.
  //   2) Allow up to 6 matching passes per contraction level so pin-stalled cores shrink faster
  //      and avoid redundant billion-pin remap+dedup rounds while improving coarse cluster quality.
  int64_t tot_owned_pins = (int64_t)g.owned_data.len;
  int64_t tot_hub_pins = (int64_t)g.hub_data.len;
  if (dc.nranks > 1) {
    long long lp2[2] = {(long long)tot_owned_pins, (long long)tot_hub_pins};
    long long gp2[2] = {lp2[0], lp2[1]};
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(lp2, gp2, 2, MPI_LONG_LONG, MPI_SUM, dc.comm);
    }
    tot_owned_pins = (int64_t)gp2[0];
    tot_hub_pins = (int64_t)gp2[1];
  }
  const int64_t tot_all_pins = tot_owned_pins + tot_hub_pins;
  const double avg_owned_deg = (g.n > 0) ? ((double)tot_owned_pins / (double)g.n) : 0.0;
  const double avg_tot_deg = (g.n > 0) ? ((double)tot_all_pins / (double)g.n) : 0.0;
  const bool dense_hairball = (tot_all_pins >= 15000000LL);
  int max_small_override = 0;
  if (dense_hairball && avg_owned_deg >= 512.0) {
    max_small_override = (avg_owned_deg >= 2048.0) ? 8 : 16;
  }

  // Build local small-net view + vertex halo over remote pins, then remap sn.e_pins to [0, ext_len).
  LocalSmallNets sn;
  if (!build_local_small_nets(dc, g, v_lo, v_hi, loc, &sn, /*min_sort_deg=*/128,
                              max_small_override)) {
    return false;
  }

  DeviceVertexHalo coarsen_halo;
  {
    gpu::ScopedCommTag _ct("coarsen_halo_build");
    if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, sn.e_pins.ptr, (int64_t)sn.e_pins.len,
                           &coarsen_halo, g.owned_data.ptr, (int64_t)g.owned_data.len)) {
      return false;
    }
  }
  const int n_ghost = (dc.nranks > 1) ? coarsen_halo.n_ghost : 0;
  const int ext_len = loc + n_ghost;
  const int* ghost_gid_ptr = (dc.nranks > 1) ? coarsen_halo.ghost_gid.ptr : nullptr;
  if (dc.nranks > 1 && sn.e_pins.len > 0) {
    if (!remap_pins_to_ext(st, (int64_t)sn.e_pins.len, g.n, v_lo, v_hi, loc, ghost_gid_ptr,
                           n_ghost, sn.e_pins.ptr)) {
      return false;
    }
  }

  const SmallNetsView sn_view{sn.v_ptr.ptr, sn.v_nets.ptr, sn.e_ptr.ptr, sn.e_pins.ptr,
                              sn.e_add.ptr, ext_len,       sn.v_nets_by_eadd};

  // Run up to 3 matching passes (or up to 6 on ultra-dense hairballs):
  // rate small nets -> anchor large/hub nets -> arbitrate -> retry.
  const int max_passes = (dense_hairball && avg_tot_deg >= 512.0 && g.n <= 524288) ? 6 : 3;
  int lvl_merges = 0;
  for (int pass = 0; pass < max_passes; ++pass) {
    int round_id = params.pass_seed * 17 + pass;
    bool sink_first = (pass >= 1 && (int64_t)lvl_merges * 4 < (int64_t)g.n);

    ExtParentAttrs ext_attrs(dc);
    {
      gpu::ScopedCommTag _ct("coarsen_ext_attrs");
      if (!build_ext_parent_attrs(dc, g, coarsen_halo, pass, v_lo, v_hi, loc, ext_len,
                                  ghost_gid_ptr, params.c_max, has_comm, loc_comm_ptr, d_loc_parent,
                                  d_loc_weight, &ext_attrs)) {
        return false;
      }
    }

    ScratchBuf<int64_t> d_root_ptr;
    ScratchBuf<int> d_root_members;
    int n_root_mem = 0;
    if (!build_root_member_csr(st, pass, loc, v_lo, v_hi, params.c_max, params.seed, round_id,
                               d_loc_parent, d_loc_weight, &d_root_ptr, &d_root_members,
                               &n_root_mem)) {
      return false;
    }

    ScratchBuf<int> d_target, d_target2;
    ScratchBuf<int64_t> d_score, d_score2;
    if (!d_target.ensure((size_t)loc, st) || !d_score.ensure((size_t)loc, st) ||
        !d_target2.ensure((size_t)loc, st) || !d_score2.ensure((size_t)loc, st) ||
        (loc > 0 &&
         (cudaMemsetAsync(d_target.ptr, 0xff, (size_t)loc * sizeof(int), st) != cudaSuccess ||
          cudaMemsetAsync(d_score.ptr, 0, (size_t)loc * sizeof(int64_t), st) != cudaSuccess ||
          cudaMemsetAsync(d_target2.ptr, 0xff, (size_t)loc * sizeof(int), st) != cudaSuccess ||
          cudaMemsetAsync(d_score2.ptr, 0, (size_t)loc * sizeof(int64_t), st) != cudaSuccess))) {
      return false;
    }

    const CoarsenRootView rv{v_lo,           params.c_max,     params.seed,
                             round_id,       sink_first,       d_root_ptr.ptr,
                             d_root_members.ptr, d_loc_weight.ptr, loc_comm_ptr};
    const CoarsenProposalOut prop_out{d_target.ptr, d_score.ptr, d_target2.ptr, d_score2.ptr};
    if (!propose_small_net_targets(st, loc, n_root_mem, sn.n_nets, rv, sn_view, ext_attrs.view,
                                   prop_out)) {
      return false;
    }
    if (!propose_large_and_hub_anchors(dc, g, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, params.c_max,
                                       params.seed, round_id, has_comm, loc_comm_ptr, d_loc_parent,
                                       d_loc_weight, ext_attrs.view, &d_target, &d_score)) {
      return false;
    }
    ext_attrs.release_halo_bufs();

    int got = 0;
    if (!arbitrate_round_gpu(dc, g, loc, v_lo, v_hi, params.c_max, params.seed, round_id, d_target,
                             d_score, &d_loc_parent, &d_loc_weight, &got,
                             /*need_flatten=*/(lvl_merges > 0))) {
      return false;
    }
    lvl_merges += got;

    if (got > 0) {
      int got2 = 0;
      if (!retry_secondary_sinks(dc, g, loc, v_lo, v_hi, params.c_max, params.seed, round_id,
                                 d_target2, d_score2, &d_target, &d_score, &d_loc_parent,
                                 &d_loc_weight, &got2)) {
        return false;
      }
      lvl_merges += got2;
      got += got2;
    }
    if (max_passes == 3) {
      if (pass == 1 && (int64_t)lvl_merges * 10 >= (int64_t)g.n * 4) break;
      if (got == 0 && (pass >= 2 || (int64_t)lvl_merges * 4 >= (int64_t)g.n)) break;
    } else {
      if ((int64_t)lvl_merges * 10 >= (int64_t)g.n * 7) break;
      if (pass >= 2 && got * 64 < g.n) break;
      if (got == 0 && (pass >= 2 || (int64_t)lvl_merges * 4 >= (int64_t)g.n)) break;
    }
  }
  sn = LocalSmallNets{};
  coarsen_halo.reset();

  if ((int64_t)lvl_merges * 8 < (int64_t)g.n) {
    if (!pair_isolated_roots(dc, g, loc, v_lo, v_hi, params.c_max, lvl_merges, loc_comm_ptr,
                             &d_loc_parent, &d_loc_weight)) {
      return false;
    }
  }

  if (!finalize_coarse_graph(dc, g, params, v_lo, v_hi, loc, has_comm, loc_comm_ptr, &d_loc_parent,
                             &d_loc_weight, &coarsen_halo, &res)) {
    return false;
  }

  *out = std::move(res);
  return true;
}

}  // namespace gpu

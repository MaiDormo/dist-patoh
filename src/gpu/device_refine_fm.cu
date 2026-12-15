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
#include "gpu/device_refine_internal.cuh"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

using detail::build_csr_ptr_from_i32;
using detail::build_jet_deg_buckets;
using detail::build_owned_ext_scratch;
using detail::cub_sort_pairs_u64_i32;
using detail::cub_sort_u64_endbit;
using detail::cub_sort_unique_u64;
using detail::dev_block_find_seg;
using detail::dev_mix64;
using detail::fill_const_i32;
using detail::graph_v_range;
using detail::grid_for;
using detail::JetDegBuckets;
using detail::kBlockSize;
using detail::kDefaultGhostBins;
using detail::kway_rebalance_with_state;
using detail::ScratchBuf;
using detail::sort_end_bit_hi32;
using detail::sync_2way_loc_sigs;
using detail::sync_kway_net_masks;
using detail::sync_kway_pw;

constexpr int kFmBlockSize = 256;
constexpr int kFmMaxPocketV = 255;       // fits in uint8_t
constexpr int kFmMaxPockets = 2048;      // max pockets per rank per pass (k=2)
constexpr int kFmKwayMaxPockets = 1024;  // max pockets per rank per pass (k>2)
constexpr int kFmMaxVtxDeg = 8192;       // exclude extreme star centers from pocket BFS (k=2)
constexpr int kFmKwayMaxVtxDeg = 4096;   // degree cap for k-way dirty scans
constexpr int kFmMaxColorWaves = 8;      // max conflict-free color waves on coarse/mid levels
constexpr int kFmReplicateMaxN = 65536;  // Regime A full replication threshold
constexpr int64_t kFmReplicateMaxPins = 16000000LL;
constexpr int kExtSentinel = 100000;

__device__ __forceinline__ int dev_vw_pos(const int* __restrict__ vw, int li) {
  int w = vw ? vw[li] : 1;
  return (w > 1) ? w : 1;
}

__device__ __forceinline__ int64_t dev_2way_pin_gain(uint8_t part_v, int s0, int s1, int64_t w) {
  if (part_v == 0u) {
    if (s0 == 1 && s1 > 0) return w;
    if (s1 == 0 && s0 > 1) return -w;
  } else {
    if (s1 == 1 && s0 > 0) return w;
    if (s0 == 0 && s1 > 1) return -w;
  }
  return 0;
}

__device__ __forceinline__ void atomic_add_i64(int64_t* addr, int64_t delta) {
  atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(delta));
}

// ---------- Hub Identification & Seed Extraction (k=2) ----------

__global__ void k_mark_hub_loc_nets_from_hubs(int n_hubs, int n_loc_nets,
                                              const int* __restrict__ hub_loc_net,
                                              uint8_t* __restrict__ loc_is_hub) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_hubs) return;
  int le = hub_loc_net[h];
  if (le >= 0 && le < n_loc_nets) loc_is_hub[le] = 1u;
}

__global__ void k_mark_hub_loc_nets_from_owned(int n_owned, int n_loc_nets, int hub_cap,
                                               const int64_t* __restrict__ owned_ptr,
                                               const int* __restrict__ owned_loc_net,
                                               uint8_t* __restrict__ loc_is_hub) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (owned_ptr[i + 1] - owned_ptr[i] > (int64_t)hub_cap) {
    int le = owned_loc_net[i];
    if (le >= 0 && le < n_loc_nets) loc_is_hub[le] = 1u;
  }
}

// One warp per local vertex. The warp walks that vertex's incidence list.
__global__ void k_extract_2way_seeds_warp(
    int loc, int v_lo, int n_loc_nets, bool unit_net_w, const int64_t* __restrict__ inc_ptr,
    const int* __restrict__ inc_loc_net, const int* __restrict__ loc_net_w,
    const uint32_t* __restrict__ loc_sig_pk, const uint8_t* __restrict__ loc_is_hub,
    const int* __restrict__ part, uint64_t seed, uint8_t* __restrict__ is_seed,
    uint64_t* __restrict__ seed_key, int* __restrict__ seed_cnt) {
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

  int p = part[li];
  uint32_t crit1 = 0u;
  uint32_t le64_cut = 0u;
  int64_t gain = 0;

  for (int64_t j = b + lane; j < e; j += 32) {
    int le = inc_loc_net[j];
    if (le < 0 || le >= n_loc_nets) continue;
    uint32_t pk = loc_sig_pk[le];
    int s0 = (int)(pk >> 16);
    int s1 = (int)(pk & 0xffffu);
    if (s0 > 0 && s1 > 0) {
      if (loc_is_hub[le] == 0u) le64_cut = 1u;
      if ((p == 0 && s0 == 1) || (p == 1 && s1 == 1)) crit1 = 1u;
    }
    int64_t w = (unit_net_w || !loc_net_w) ? 1LL : (int64_t)loc_net_w[le];
    if (w < 1) w = 1;
    gain += dev_2way_pin_gain((uint8_t)p, s0, s1, w);
  }

  unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    crit1 |= __shfl_down_sync(mask, crit1, off);
    le64_cut |= __shfl_down_sync(mask, le64_cut, off);
    gain += __shfl_down_sync(mask, gain, off);
  }

  if (lane == 0) {
    uint8_t s = (crit1 || le64_cut) ? 1u : 0u;
    is_seed[li] = s;
    if (s) {
      // Lower key = higher priority.
      // Tier 0: crit1 && gain >= 0; Tier 1: crit1 || gain >= 0; Tier 2: le64_cut
      uint64_t tier = (crit1 && gain >= 0) ? 0ULL : ((crit1 || gain >= 0) ? 1ULL : 2ULL);
      int64_t cg = gain;
      if (cg > 1000000000LL) cg = 1000000000LL;
      if (cg < -1000000000LL) cg = -1000000000LL;
      uint64_t inv_gain = (uint64_t)(1000000000LL - cg);  // [0..2e9], fits in 31 bits
      uint64_t h = dev_mix64(v_lo + li, seed) & 0x3fffffffULL;
      seed_key[li] = (tier << 61) | (inv_gain << 30) | h;
      atomicAdd(seed_cnt, 1);
    }
  }
}

__global__ void k_compact_seeds(int loc, const uint8_t* __restrict__ is_seed,
                                const uint64_t* __restrict__ seed_key, int* __restrict__ out_pos,
                                uint64_t* __restrict__ out_keys, int* __restrict__ out_vals) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || !is_seed[li]) return;
  int idx = atomicAdd(out_pos, 1);
  out_keys[idx] = seed_key[li];
  out_vals[idx] = li;
}

// ---------- Deterministic Center Selection & Multi-Source Pocket BFS ----------

__global__ void k_init_cand_rank(int n_cand, const int* __restrict__ sorted_seeds,
                                 int* __restrict__ cand_rank) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_cand) return;
  cand_rank[sorted_seeds[r]] = r;
}

// Suppress candidate centers that share a <= hub_cap net with a higher-priority candidate.
__global__ void k_suppress_adj_centers(int n_owned, int v_lo, int v_hi, int hub_cap,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       const int* __restrict__ cand_rank,
                                       uint32_t* __restrict__ suppressed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t eb = owned_ptr[i], ee = owned_ptr[i + 1];
  int64_t sz = ee - eb;
  if (sz < 2 || sz > (int64_t)hub_cap) return;

  int min_r = INT_MAX;
  int cnt = 0;
  for (int64_t p = eb; p < ee; ++p) {
    int v = owned_data[p];
    if (v >= v_lo && v < v_hi) {
      int r = cand_rank[v - v_lo];
      if (r < INT_MAX) {
        if (r < min_r) min_r = r;
        ++cnt;
      }
    }
  }
  if (cnt <= 1) return;
  for (int64_t p = eb; p < ee; ++p) {
    int v = owned_data[p];
    if (v >= v_lo && v < v_hi) {
      int r = cand_rank[v - v_lo];
      if (r < INT_MAX && r > min_r) atomicExch(&suppressed[r], 1u);
    }
  }
}

__global__ void k_init_single_pocket_all_seeds(int n_init, const int* __restrict__ seeds,
                                               const int* __restrict__ part,
                                               int* __restrict__ pocket_id,
                                               int* __restrict__ frontier_hop,
                                               int* __restrict__ pocket_size,
                                               int* __restrict__ center_part) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_init) return;
  int li = seeds[i];
  pocket_id[li] = 0;
  frontier_hop[li] = 0;
  if (i == 0) {
    pocket_size[0] = n_init;
    center_part[0] = part[li];
  }
}

__global__ void k_init_pocket_centers(int B, const int* __restrict__ centers,
                                      const int* __restrict__ part, int* __restrict__ pocket_id,
                                      int* __restrict__ frontier_hop,
                                      int* __restrict__ pocket_size,
                                      int* __restrict__ center_part) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  int li = centers[b];
  pocket_id[li] = b;
  frontier_hop[li] = 0;
  pocket_size[b] = 1;
  center_part[b] = part[li];
}

__global__ void k_fill_u64(int n, uint64_t val, uint64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

__global__ void k_fm_bfs_propose(int n_owned, int v_lo, int v_hi, int hub_cap, int hop, int p_max,
                                 int max_v_deg, uint64_t hop_seed,
                                 const int64_t* __restrict__ owned_ptr,
                                 const int* __restrict__ owned_data,
                                 const int64_t* __restrict__ inc_ptr,
                                 const int* __restrict__ part, const uint8_t* __restrict__ is_seed,
                                 const int* __restrict__ pocket_id,
                                 const int* __restrict__ frontier_hop,
                                 const int* __restrict__ pocket_size,
                                 const int* __restrict__ center_part,
                                 unsigned long long* __restrict__ prop_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t eb = owned_ptr[i], ee = owned_ptr[i + 1];
  int64_t sz = ee - eb;
  if (sz < 2 || sz > (int64_t)hub_cap) return;

  int best_b = -1;
  uint64_t best_bscore = ~0ULL;
  for (int64_t p = eb; p < ee; ++p) {
    int v = owned_data[p];
    if (v < v_lo || v >= v_hi) continue;
    int li = v - v_lo;
    int b = pocket_id[li];
    if (b < 0 || frontier_hop[li] != hop) continue;
    int psz = pocket_size[b];
    if (psz >= p_max) continue;
    uint64_t sc = ((uint64_t)(uint32_t)psz << 40) | ((dev_mix64(b, hop_seed) & 0xffffULL) << 24) |
                  (uint64_t)(uint32_t)b;
    if (sc < best_bscore) {
      best_bscore = sc;
      best_b = b;
    }
  }
  if (best_b < 0) return;

  int cp = center_part[best_b];
  for (int64_t p = eb; p < ee; ++p) {
    int v = owned_data[p];
    if (v < v_lo || v >= v_hi) continue;
    int li = v - v_lo;
    if (pocket_id[li] >= 0) continue;
    int64_t deg = inc_ptr[li + 1] - inc_ptr[li];
    if (deg <= 0 || deg > max_v_deg) continue;

    uint64_t pref = 3ULL;
    bool sd = (is_seed[li] != 0u);
    bool opp = (part[li] != cp);
    if (sd && opp)
      pref = 0ULL;
    else if (sd)
      pref = 1ULL;
    else if (opp)
      pref = 2ULL;

    // Order-independent deterministic atomicMin:
    // bits 56..63: pref (0..3), bits 32..55: best_b (24 bits), bits 0..31: hash(v)
    uint64_t pkey = (pref << 56) | ((uint64_t)(uint32_t)best_b << 32) |
                    (dev_mix64(v_lo + li, hop_seed) & 0xffffffffULL);
    atomicMin(&prop_out[li], (unsigned long long)pkey);
  }
}

__global__ void k_count_bfs_cands(int loc, const unsigned long long* __restrict__ prop,
                                  int* __restrict__ cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && prop[li] != ~0ULL) atomicAdd(cnt, 1);
}

__global__ void k_pack_bfs_cands(int loc, const unsigned long long* __restrict__ prop,
                                 int* __restrict__ pos, uint64_t* __restrict__ keys,
                                 int* __restrict__ vals) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  uint64_t pk = (uint64_t)prop[li];
  if (pk == ~0ULL) return;
  uint64_t pref = (pk >> 56) & 0xffULL;
  uint64_t b = (pk >> 32) & 0xffffffULL;
  uint64_t h = pk & 0xffffffffULL;
  int idx = atomicAdd(pos, 1);
  keys[idx] = (b << 40) | (pref << 36) | (h << 4);
  vals[idx] = li;
}

__global__ void k_find_pocket_cand_bounds(int n_cand, const uint64_t* __restrict__ sorted_keys,
                                          int* __restrict__ b_start, int* __restrict__ b_end) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_cand) return;
  int b = (int)(sorted_keys[k] >> 40);
  if (k == 0 || (int)(sorted_keys[k - 1] >> 40) != b) b_start[b] = k;
  if (k + 1 == n_cand || (int)(sorted_keys[k + 1] >> 40) != b) b_end[b] = k + 1;
}

__global__ void k_accept_bfs_cands(int n_cand, int hop, int p_max,
                                   const uint64_t* __restrict__ sorted_keys,
                                   const int* __restrict__ sorted_vals,
                                   const int* __restrict__ b_start,
                                   const int* __restrict__ pocket_size,
                                   int* __restrict__ pocket_id, int* __restrict__ frontier_hop) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_cand) return;
  int b = (int)(sorted_keys[k] >> 40);
  int rem = p_max - pocket_size[b];
  if (k - b_start[b] < rem) {
    int li = sorted_vals[k];
    pocket_id[li] = b;
    frontier_hop[li] = hop + 1;
  }
}

__global__ void k_update_pocket_sizes(int B, int p_max, const int* __restrict__ b_start,
                                      const int* __restrict__ b_end, int* __restrict__ pocket_size,
                                      int* __restrict__ added_total) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  int st = b_start[b];
  if (st < 0) return;
  int add = b_end[b] - st;
  int rem = p_max - pocket_size[b];
  if (add > rem) add = rem;
  if (add > 0) {
    pocket_size[b] += add;
    atomicAdd(added_total, add);
  }
}

// ---------- Pocket Conflict Graph (Over <= hub_cap Nets) ----------

__global__ void k_mark_pocket_conflicts_bitmat(int n_owned, int v_lo, int v_hi, int hub_cap,
                                               int words, const int64_t* __restrict__ owned_ptr,
                                               const int* __restrict__ owned_data,
                                               const int* __restrict__ pocket_id,
                                               unsigned long long* __restrict__ adj_bits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t eb = owned_ptr[i], ee = owned_ptr[i + 1];
  int64_t sz = ee - eb;
  if (sz < 2 || sz > (int64_t)hub_cap) return;

  int uniq[64];
  int nu = 0;
  for (int64_t p = eb; p < ee; ++p) {
    int v = owned_data[p];
    if (v < v_lo || v >= v_hi) continue;
    int b = pocket_id[v - v_lo];
    if (b < 0) continue;
    bool dup = false;
    for (int j = 0; j < nu; ++j) {
      if (uniq[j] == b) {
        dup = true;
        break;
      }
    }
    if (!dup && nu < 64) uniq[nu++] = b;
  }
  if (nu < 2) return;
  for (int a = 0; a < nu; ++a) {
    int u = uniq[a];
    for (int c = a + 1; c < nu; ++c) {
      int v = uniq[c];
      int lo = (u < v) ? u : v;
      int hi = (u < v) ? v : u;
      atomicOr(&adj_bits[(size_t)lo * (size_t)words + (size_t)(hi >> 6)], 1ULL << (hi & 63));
    }
  }
}

// ---------- Wave Subgraph Builder Kernels ----------

__global__ void k_pack_all_pocket_verts(int loc, const int* __restrict__ pocket_id,
                                        int* __restrict__ pos, uint64_t* __restrict__ keys) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int b = pocket_id[li];
  if (b < 0) return;
  int idx = atomicAdd(pos, 1);
  keys[idx] = ((uint64_t)(uint32_t)b << 32) | (uint64_t)(uint32_t)li;
}

__global__ void k_slice_wave_verts(int tot_wv, int B_w, const int64_t* __restrict__ wp_v_ptr,
                                   const int64_t* __restrict__ wp_src_off,
                                   const uint64_t* __restrict__ sorted_p_keys,
                                   const int64_t* __restrict__ inc_ptr,
                                   int* __restrict__ wp_v_loc, int* __restrict__ wv_wp,
                                   int* __restrict__ wv_deg) {
  int64_t wv = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int wp = dev_block_find_seg(wp_v_ptr, B_w, (int64_t)tot_wv, wv);
  if (wp < 0) return;
  int64_t off = wv - wp_v_ptr[wp];
  int li = (int)(uint32_t)(sorted_p_keys[wp_src_off[wp] + off] & 0xffffffffULL);
  wp_v_loc[wv] = li;
  wv_wp[wv] = wp;
  wv_deg[wv] = (int)(inc_ptr[li + 1] - inc_ptr[li]);
}

__global__ void k_expand_wave_inc_keys(int64_t tot_inc, int tot_wv, int n_loc_nets,
                                       const int64_t* __restrict__ wv_inc_ptr,
                                       const int* __restrict__ wv_wp,
                                       const int64_t* __restrict__ wp_v_ptr,
                                       const int* __restrict__ wp_v_loc,
                                       const int64_t* __restrict__ inc_ptr,
                                       const int* __restrict__ inc_loc_net,
                                       uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int wv = dev_block_find_seg(wv_inc_ptr, tot_wv, tot_inc, p);
  if (wv < 0) return;
  int64_t off = p - wv_inc_ptr[wv];
  int li = wp_v_loc[wv];
  int le = inc_loc_net[inc_ptr[li] + off];
  if (le < 0 || le >= n_loc_nets) {
    out_keys[p] = detail::kInvalidKey;
    return;
  }
  int wp = wv_wp[wv];
  int pv = wv - (int)wp_v_ptr[wp];
  out_keys[p] = ((uint64_t)(uint32_t)wp << 40) | ((uint64_t)(uint32_t)le << 8) |
                (uint64_t)(uint8_t)pv;
}

__global__ void k_mark_net_run_starts(int64_t n_uniq, const uint64_t* __restrict__ uniq_keys,
                                      int* __restrict__ is_start) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_uniq) return;
  is_start[i] = (i == 0 || (uniq_keys[i] >> 8) != (uniq_keys[i - 1] >> 8)) ? 1 : 0;
}

__global__ void k_scatter_net_run_ptr(int64_t n_uniq, const int* __restrict__ is_start,
                                      const int64_t* __restrict__ run_scan,
                                      int64_t* __restrict__ run_ptr) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_uniq && is_start[i]) {
    run_ptr[run_scan[i]] = i;
  }
}

__global__ void k_classify_and_fold_2way(
    int64_t n_runs, bool unit_net_w, const int64_t* __restrict__ run_ptr,
    const uint64_t* __restrict__ uniq_keys, const int64_t* __restrict__ wp_v_ptr,
    const int* __restrict__ wp_v_loc, const int* __restrict__ part,
    const uint32_t* __restrict__ loc_sig_pk, const int* __restrict__ loc_net_w,
    int64_t* __restrict__ v_ext_bias, int* __restrict__ run_keep, int* __restrict__ run_wp,
    int* __restrict__ run_w, uint8_t* __restrict__ run_em, uint16_t* __restrict__ run_in0,
    uint16_t* __restrict__ run_in1, int* __restrict__ wp_net_cnt) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_runs) return;
  int64_t rb = run_ptr[r];
  int64_t re = run_ptr[r + 1];
  int64_t rlen = re - rb;
  uint64_t k0 = uniq_keys[rb];
  int wp = (int)(k0 >> 40);
  int le = (int)((k0 >> 8) & 0xffffffffULL);

  uint32_t pk = loc_sig_pk[le];
  int g0 = (int)(pk >> 16);
  int g1 = (int)(pk & 0xffffu);
  int w = (unit_net_w || !loc_net_w) ? 1 : loc_net_w[le];
  if (w < 1) w = 1;

  int64_t vbase = wp_v_ptr[wp];
  if (rlen == 1) {
    int pv = (int)(k0 & 0xffULL);
    int wv = (int)(vbase + pv);
    int p = part[wp_v_loc[wv]];
    int ext0 = g0 - (p == 0 ? 1 : 0);
    int ext1 = g1 - (p == 1 ? 1 : 0);
    if (ext0 > 0 && ext1 == 0) {
      atomic_add_i64(&v_ext_bias[wv], -(int64_t)w);
    } else if (ext0 == 0 && ext1 > 0) {
      atomic_add_i64(&v_ext_bias[wv], +(int64_t)w);
    }
    run_keep[r] = 0;
    return;
  }

  int in0 = 0, in1 = 0;
  for (int64_t i = rb; i < re; ++i) {
    int pv = (int)(uniq_keys[i] & 0xffULL);
    int p = part[wp_v_loc[vbase + pv]];
    if (p == 0)
      ++in0;
    else
      ++in1;
  }
  uint8_t em = (uint8_t)(((g0 > in0) ? 1u : 0u) | ((g1 > in1) ? 2u : 0u));
  if (em == 3u) {
    run_keep[r] = 0;
    return;
  }
  run_keep[r] = 1;
  run_wp[r] = wp;
  run_w[r] = w;
  run_em[r] = em;
  run_in0[r] = (uint16_t)in0;
  run_in1[r] = (uint16_t)in1;
  atomicAdd(&wp_net_cnt[wp], 1);
}

__global__ void k_compact_live_nets_2way(
    int64_t n_runs, const int* __restrict__ run_keep, const int64_t* __restrict__ keep_scan,
    const int64_t* __restrict__ run_ptr, const int* __restrict__ run_wp,
    const int* __restrict__ run_w, const uint8_t* __restrict__ run_em,
    const uint16_t* __restrict__ run_in0, const uint16_t* __restrict__ run_in1,
    int* __restrict__ live_src_run, int* __restrict__ pnet_wp, int* __restrict__ pnet_w,
    uint8_t* __restrict__ pnet_em, uint16_t* __restrict__ pnet_in0,
    uint16_t* __restrict__ pnet_in1, int* __restrict__ pnet_deg) {
  int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_runs || !run_keep[r]) return;
  int me = (int)keep_scan[r];
  live_src_run[me] = (int)r;
  pnet_wp[me] = run_wp[r];
  pnet_w[me] = run_w[r];
  pnet_em[me] = run_em[r];
  pnet_in0[me] = run_in0[r];
  pnet_in1[me] = run_in1[r];
  pnet_deg[me] = (int)(run_ptr[r + 1] - run_ptr[r]);
}

__global__ void k_fill_live_net_pins_and_inv_keys(
    int64_t tot_live_pins, int n_live, const int64_t* __restrict__ pnet_pin_ptr,
    const int* __restrict__ live_src_run, const int64_t* __restrict__ run_ptr,
    const uint64_t* __restrict__ uniq_keys, const int* __restrict__ pnet_wp,
    const int64_t* __restrict__ wp_v_ptr, uint8_t* __restrict__ pnet_pins,
    uint64_t* __restrict__ inv_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int me = dev_block_find_seg(pnet_pin_ptr, n_live, tot_live_pins, p);
  if (me < 0) return;
  int64_t off = p - pnet_pin_ptr[me];
  int r = live_src_run[me];
  uint8_t pv = (uint8_t)(uniq_keys[run_ptr[r] + off] & 0xffULL);
  pnet_pins[p] = pv;
  int wv = (int)(wp_v_ptr[pnet_wp[me]] + (int64_t)pv);
  inv_keys[p] = ((uint64_t)(uint32_t)wv << 32) | (uint64_t)(uint32_t)me;
}

__global__ void k_extract_inv_csr(int64_t n_inv, const uint64_t* __restrict__ inv_sorted,
                                  int* __restrict__ pv_deg, int* __restrict__ pv_nets) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_inv) return;
  uint64_t k = inv_sorted[i];
  int wv = (int)(k >> 32);
  pv_nets[i] = (int)(uint32_t)(k & 0xffffffffULL);
  atomicAdd(&pv_deg[wv], 1);
}

// ---------- CTA-Per-Pocket Bisection FM Kernel ----------

__global__ void k_pocket_fm_bisect(
    int B_w, int max_stale, int64_t commit_slack0, int64_t commit_slack1, uint64_t wave_seed,
    const int64_t* __restrict__ wp_v_ptr, const int* __restrict__ wp_v_loc,
    const int* __restrict__ vw, const int* __restrict__ part_in,
    const int64_t* __restrict__ v_ext_bias, const int64_t* __restrict__ wp_net_ptr,
    const int* __restrict__ pnet_w, const uint8_t* __restrict__ pnet_em,
    uint16_t* __restrict__ pnet_in0, uint16_t* __restrict__ pnet_in1,
    const int64_t* __restrict__ pnet_pin_ptr, const uint8_t* __restrict__ pnet_pins,
    const int64_t* __restrict__ pv_net_ptr, const int* __restrict__ pv_nets,
    int* __restrict__ part_out, int* __restrict__ out_moves, int64_t* __restrict__ out_gain) {
  __shared__ uint8_t sm_part[kFmBlockSize];
  __shared__ uint8_t sm_init_part[kFmBlockSize];
  __shared__ uint8_t sm_locked[kFmBlockSize];
  __shared__ uint8_t sm_hist_v[kFmBlockSize];
  __shared__ int sm_vw[kFmBlockSize];
  __shared__ int64_t sm_gain[kFmBlockSize];
  __shared__ int64_t sm_rg[kFmBlockSize / 32];
  __shared__ int sm_rv[kFmBlockSize / 32];
  __shared__ uint64_t sm_rt[kFmBlockSize / 32];
  __shared__ int64_t sm_dw0, sm_dw1, sm_tot_w, sm_max_vw;
  __shared__ int64_t sm_cum_gain, sm_best_gain;
  __shared__ int sm_best_step, sm_stale, sm_stop, sm_best_v;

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
    sm_dw0 = 0;
    sm_dw1 = 0;
    sm_tot_w = 0;
    sm_max_vw = 1;
    sm_cum_gain = 0;
    sm_best_gain = 0;
    sm_best_step = 0;
    sm_stale = 0;
    sm_stop = 0;
  }
  __syncthreads();

  if (tid < P) {
    int li = wp_v_loc[v_lo_p + tid];
    uint8_t p = (uint8_t)(part_in[li] ? 1u : 0u);
    int w = dev_vw_pos(vw, li);
    sm_part[tid] = p;
    sm_init_part[tid] = p;
    sm_locked[tid] = 0u;
    sm_vw[tid] = w;
    int64_t bias = v_ext_bias[v_lo_p + tid];
    sm_gain[tid] = (p == 0u) ? bias : -bias;
    atomic_add_i64(&sm_tot_w, (int64_t)w);
    atomicMax(reinterpret_cast<unsigned long long*>(&sm_max_vw), (unsigned long long)w);
  }
  __syncthreads();

  // Accumulate initial live-net gains in parallel across CTA threads
  int64_t m_lo = wp_net_ptr[wp];
  int64_t m_hi = wp_net_ptr[wp + 1];
  for (int64_t me = m_lo + tid; me < m_hi; me += kFmBlockSize) {
    int64_t w = (int64_t)pnet_w[me];
    uint8_t em = pnet_em[me];
    int s0 = (int)pnet_in0[me] + ((em & 1u) ? kExtSentinel : 0);
    int s1 = (int)pnet_in1[me] + ((em & 2u) ? kExtSentinel : 0);
    int64_t pb = pnet_pin_ptr[me], pe = pnet_pin_ptr[me + 1];
    for (int64_t pi = pb; pi < pe; ++pi) {
      int pv = (int)pnet_pins[pi];
      int64_t g = dev_2way_pin_gain(sm_part[pv], s0, s1, w);
      if (g != 0) atomic_add_i64(&sm_gain[pv], g);
    }
  }
  __syncthreads();

  int64_t temp_slack0 = ((commit_slack0 > sm_max_vw) ? commit_slack0 : sm_max_vw) + sm_tot_w / 4;
  int64_t temp_slack1 = ((commit_slack1 > sm_max_vw) ? commit_slack1 : sm_max_vw) + sm_tot_w / 4;
  uint64_t pseed = wave_seed ^ ((uint64_t)(wp + 1) * 0xbf58476d1ce4e5b9ULL);

  for (int step = 0; step < P; ++step) {
    int cand_v = -1;
    int64_t cand_g = LLONG_MIN;
    uint64_t cand_t = ~0ULL;

    if (tid < P && !sm_locked[tid]) {
      uint8_t from = sm_part[tid];
      int64_t w = (int64_t)sm_vw[tid];
      bool ok = (from == 0u) ? (sm_dw1 + w <= temp_slack1) : (sm_dw0 + w <= temp_slack0);
      if (ok) {
        cand_v = tid;
        cand_g = sm_gain[tid];
        cand_t = dev_mix64(wp_v_loc[v_lo_p + tid], pseed ^ (uint64_t)step);
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      int ov = __shfl_down_sync(0xffffffffu, cand_v, off);
      int64_t og = __shfl_down_sync(0xffffffffu, cand_g, off);
      uint64_t ot = __shfl_down_sync(0xffffffffu, cand_t, off);
      if (ov >= 0) {
        if (cand_v < 0 || og > cand_g || (og == cand_g && ot < cand_t)) {
          cand_v = ov;
          cand_g = og;
          cand_t = ot;
        }
      }
    }
    if (lane == 0) {
      sm_rv[wid] = cand_v;
      sm_rg[wid] = cand_g;
      sm_rt[wid] = cand_t;
    }
    __syncthreads();

    if (wid == 0) {
      constexpr int kW = kFmBlockSize / 32;
      int wv = (lane < kW) ? sm_rv[lane] : -1;
      int64_t wg = (lane < kW) ? sm_rg[lane] : LLONG_MIN;
      uint64_t wt = (lane < kW) ? sm_rt[lane] : ~0ULL;
      for (int off = kW >> 1; off > 0; off >>= 1) {
        int ov = __shfl_down_sync(0xffffffffu, wv, off);
        int64_t og = __shfl_down_sync(0xffffffffu, wg, off);
        uint64_t ot = __shfl_down_sync(0xffffffffu, wt, off);
        if (ov >= 0) {
          if (wv < 0 || og > wg || (og == wg && ot < wt)) {
            wv = ov;
            wg = og;
            wt = ot;
          }
        }
      }
      if (lane == 0) {
        sm_rv[0] = wv;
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
        uint8_t to = 1u - from;
        int64_t w = (int64_t)sm_vw[u];
        sm_locked[u] = 1u;
        sm_part[u] = to;
        sm_hist_v[step] = (uint8_t)u;
        sm_cum_gain += sm_rg[0];
        if (from == 0u) {
          sm_dw0 -= w;
          sm_dw1 += w;
        } else {
          sm_dw1 -= w;
          sm_dw0 += w;
        }
        bool commit_ok = (sm_dw0 <= commit_slack0 && sm_dw1 <= commit_slack1);
        if (commit_ok && sm_cum_gain > sm_best_gain) {
          sm_best_gain = sm_cum_gain;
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
    uint8_t to = sm_part[u];

    // Update incident live nets and gains of unlocked neighbors in parallel
    int64_t nb = pv_net_ptr[v_lo_p + u];
    int64_t ne = pv_net_ptr[v_lo_p + u + 1];
    for (int64_t ni = nb + tid; ni < ne; ni += kFmBlockSize) {
      int me = pv_nets[ni];
      int64_t w = (int64_t)pnet_w[me];
      uint8_t em = pnet_em[me];
      int in0_old = (int)pnet_in0[me];
      int in1_old = (int)pnet_in1[me];
      int in0_new = in0_old + ((to == 0u) ? 1 : -1);
      int in1_new = in1_old + ((to == 1u) ? 1 : -1);
      pnet_in0[me] = (uint16_t)in0_new;
      pnet_in1[me] = (uint16_t)in1_new;

      int e0 = (em & 1u) ? kExtSentinel : 0;
      int e1 = (em & 2u) ? kExtSentinel : 0;
      int s0_old = in0_old + e0, s1_old = in1_old + e1;
      int s0_new = in0_new + e0, s1_new = in1_new + e1;

      // Skip when neither side crosses the {0, 1, 2} criticality boundary.
      if ((s0_old >= 3 && s0_new >= 3) && (s1_old >= 3 && s1_new >= 3)) continue;

      int64_t pb = pnet_pin_ptr[me], pe = pnet_pin_ptr[me + 1];
      for (int64_t pi = pb; pi < pe; ++pi) {
        int pv = (int)pnet_pins[pi];
        if (pv == u || sm_locked[pv]) continue;
        uint8_t p_pv = sm_part[pv];
        int64_t dg = dev_2way_pin_gain(p_pv, s0_new, s1_new, w) -
                     dev_2way_pin_gain(p_pv, s0_old, s1_old, w);
        if (dg != 0) atomic_add_i64(&sm_gain[pv], dg);
      }
    }
    __syncthreads();

    if (sm_stop) break;
  }

  int best_step = sm_best_step;
  int64_t best_gain = sm_best_gain;
  if (best_step > 0 && best_gain > 0) {
    for (int s = tid; s < best_step; s += kFmBlockSize) {
      int u = (int)sm_hist_v[s];
      int li = wp_v_loc[v_lo_p + u];
      part_out[li] = (int)(1u - sm_init_part[u]);
    }
  }
  if (tid == 0) {
    out_moves[wp] = (best_gain > 0) ? best_step : 0;
    out_gain[wp] = (best_gain > 0) ? best_gain : 0;
  }
}

// ---------- Host Greedy Coloring on Pocket Conflict Bitmatrix ----------

std::vector<std::vector<int>> build_color_waves_bitmat(int B, int words,
                                                       const std::vector<uint64_t>& adj_bits,
                                                       const std::vector<int>& pocket_sizes,
                                                       int max_waves) {
  std::vector<int> color((size_t)B, -1);
  std::vector<int> used;
  int max_c = -1;
  // Note: adj_bits only sets upper-triangle bits (lo < hi); for greedy coloring in
  // ascending b = 0..B-1 we only ever query neighbors nb < b, which live at row nb, bit b!
  // Mirror to lower triangle (or build adjacency) in O(B^2/64) so row b holds all nb < b.
  std::vector<std::vector<int>> prev_adj((size_t)B);
  if (!adj_bits.empty() && words > 0) {
    for (int u = 0; u < B; ++u) {
      const uint64_t* row = adj_bits.data() + (size_t)u * (size_t)words;
      for (int w = (u >> 6); w < words; ++w) {
        uint64_t bits = row[w];
        while (bits) {
          int bit = __builtin_ctzll(bits);
          bits &= (bits - 1ULL);
          int v = (w << 6) + bit;
          if (v > u && v < B) prev_adj[(size_t)v].push_back(u);
        }
      }
    }
  }
  for (int b = 0; b < B; ++b) {
    if (pocket_sizes[(size_t)b] <= 0) continue;
    for (int nb : prev_adj[(size_t)b]) {
      int c = color[(size_t)nb];
      if (c >= 0) {
        if ((int)used.size() <= c) used.resize((size_t)c + 1, -1);
        used[(size_t)c] = b;
      }
    }
    int pick = 0;
    while (pick < (int)used.size() && used[(size_t)pick] == b) ++pick;
    color[(size_t)b] = pick;
    if (pick > max_c) max_c = pick;
  }

  if (max_c < 0) return {};
  std::vector<std::vector<int>> waves((size_t)max_c + 1);
  for (int b = 0; b < B; ++b) {
    int c = color[(size_t)b];
    if (c >= 0) waves[(size_t)c].push_back(b);
  }
  // Sort color waves by descending pocket count (tie-break by original color index)
  std::stable_sort(waves.begin(), waves.end(),
                   [](const std::vector<int>& a, const std::vector<int>& b) {
                     return a.size() > b.size();
                   });
  if ((int)waves.size() > max_waves) waves.resize((size_t)max_waves);
  return waves;
}

struct PocketVertCSR {
  int B = 0;
  int tot_pv = 0;
  std::vector<int64_t> h_p_v_ptr;
  ScratchBuf<uint64_t> d_p_v_keys;  // sorted (pocket_id << 32) | li
};

// Mark local nets belonging to sharded hubs (> hub_cap pins) on both rank and single-GPU paths.
static bool mark_loc_hub_nets(cudaStream_t st, const DeviceDistGraph& g, ScratchBuf<uint8_t>* d_loc_is_hub) {
  int n_loc_nets = g.n_loc_nets;
  if (!d_loc_is_hub->ensure((size_t)n_loc_nets, st) ||
      cudaMemsetAsync(d_loc_is_hub->ptr, 0, (size_t)n_loc_nets * sizeof(uint8_t), st) !=
          cudaSuccess) {
    return false;
  }
  int n_hubs = (int)g.hub_ids.len;
  int n_owned = (int)g.owned_ids.len;
  if (n_hubs > 0 && g.hub_loc_net.len == (size_t)n_hubs) {
    k_mark_hub_loc_nets_from_hubs<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
        n_hubs, n_loc_nets, g.hub_loc_net.ptr, d_loc_is_hub->ptr);
  }
  if (n_owned > 0 && g.owned_loc_net.len == (size_t)n_owned) {
    k_mark_hub_loc_nets_from_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, n_loc_nets, g.hub_cap, g.owned_ptr.ptr, g.owned_loc_net.ptr, d_loc_is_hub->ptr);
  }
  return cudaGetLastError() == cudaSuccess;
}

// Deterministically select pocket centers, grow multi-source BFS pockets, build once-per-pass
// pocket vertex CSR, and greedy-color conflict waves using a compact GPU bitmatrix.
static bool build_fm_pockets_and_waves(cudaStream_t st, const DeviceDistGraph& g, int v_lo, int v_hi,
                                       int loc, int n_seeds, uint64_t pass_seed, int max_pockets,
                                       int max_vtx_deg, const ScratchBuf<uint8_t>& d_is_seed,
                                       const ScratchBuf<uint64_t>& d_seed_key,
                                       PocketVertCSR* out_pcsr, int* out_B,
                                       std::vector<std::vector<int>>* out_color_waves) {
  *out_B = 0;
  out_pcsr->B = 0;
  out_pcsr->tot_pv = 0;
  out_pcsr->h_p_v_ptr.clear();
  out_color_waves->clear();
  if (n_seeds <= 0) return true;

  int n_owned = (int)g.owned_ids.len;
  ScratchBuf<uint64_t> d_sk_in, d_sk_sorted;
  ScratchBuf<int> d_sv_in, d_sv_sorted, d_pos, d_pocket_id;
  if (!d_sk_in.ensure((size_t)n_seeds, st) || !d_sv_in.ensure((size_t)n_seeds, st) ||
      !d_pos.ensure(1, st) || cudaMemsetAsync(d_pos.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_compact_seeds<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_is_seed.ptr, d_seed_key.ptr,
                                                        d_pos.ptr, d_sk_in.ptr, d_sv_in.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_pairs_u64_i32(st, n_seeds, d_sk_in.ptr, &d_sk_sorted, d_sv_in.ptr,
                              &d_sv_sorted)) {
    return false;
  }
  if (!d_pocket_id.ensure((size_t)loc, st) || !fill_const_i32(st, loc, -1, d_pocket_id.ptr)) {
    return false;
  }

  std::vector<int> h_centers;
  bool single_all_seeds = (n_seeds <= kFmMaxPocketV && loc <= 4096);
  int B = 0;
  if (single_all_seeds) {
    B = 1;
  } else {
    int b_target = std::min(max_pockets, std::max(1, (n_seeds + 95) / 96));
    int m_cand = std::min(n_seeds, b_target * 4);
    ScratchBuf<int> d_cand_rank;
    ScratchBuf<uint32_t> d_suppressed;
    if (!d_cand_rank.ensure((size_t)loc, st) ||
        !fill_const_i32(st, loc, INT_MAX, d_cand_rank.ptr) ||
        !d_suppressed.ensure((size_t)m_cand, st) ||
        cudaMemsetAsync(d_suppressed.ptr, 0, (size_t)m_cand * sizeof(uint32_t), st) != cudaSuccess) {
      return false;
    }
    k_init_cand_rank<<<grid_for(m_cand), kBlockSize, 0, st>>>(m_cand, d_sv_sorted.ptr,
                                                              d_cand_rank.ptr);
    if (n_owned > 0) {
      k_suppress_adj_centers<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, v_lo, v_hi, g.hub_cap, g.owned_ptr.ptr, g.owned_data.ptr, d_cand_rank.ptr,
          d_suppressed.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    std::vector<int> h_cand_v((size_t)m_cand);
    std::vector<uint32_t> h_sup((size_t)m_cand);
    if (cudaMemcpyAsync(h_cand_v.data(), d_sv_sorted.ptr, (size_t)m_cand * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_sup.data(), d_suppressed.ptr, (size_t)m_cand * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    h_centers.reserve((size_t)b_target);
    for (int i = 0; i < m_cand && (int)h_centers.size() < b_target; ++i) {
      if (!h_sup[(size_t)i]) h_centers.push_back(h_cand_v[(size_t)i]);
    }
    if ((int)h_centers.size() < b_target / 2) {
      int stride = std::max(1, m_cand / std::max(1, b_target));
      for (int i = 0; i < m_cand && (int)h_centers.size() < b_target; i += stride) {
        if (h_sup[(size_t)i]) h_centers.push_back(h_cand_v[(size_t)i]);
      }
    }
    B = (int)h_centers.size();
  }

  *out_B = B;
  if (B <= 0) return true;

  ScratchBuf<int> d_centers, d_frontier_hop, d_center_part, d_pocket_size;
  if (!d_frontier_hop.ensure((size_t)loc, st) ||
      !fill_const_i32(st, loc, -1, d_frontier_hop.ptr) ||
      !d_pocket_size.ensure((size_t)B, st) || !d_center_part.ensure((size_t)B, st)) {
    return false;
  }
  if (single_all_seeds) {
    k_init_single_pocket_all_seeds<<<grid_for(n_seeds), kBlockSize, 0, st>>>(
        n_seeds, d_sv_sorted.ptr, g.part.ptr, d_pocket_id.ptr, d_frontier_hop.ptr,
        d_pocket_size.ptr, d_center_part.ptr);
  } else {
    if (!d_centers.upload(h_centers, st)) return false;
    k_init_pocket_centers<<<grid_for(B), kBlockSize, 0, st>>>(
        B, d_centers.ptr, g.part.ptr, d_pocket_id.ptr, d_frontier_hop.ptr, d_pocket_size.ptr,
        d_center_part.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  ScratchBuf<uint64_t> d_prop;
  ScratchBuf<int> d_b_start, d_b_end, d_cnt1;
  if (!d_prop.ensure((size_t)loc, st) || !d_b_start.ensure((size_t)B, st) ||
      !d_b_end.ensure((size_t)B, st) || !d_cnt1.ensure(1, st)) {
    return false;
  }

  int max_hops = (B == 1) ? 8 : 4;
  for (int hop = 0; hop < max_hops && n_owned > 0; ++hop) {
    k_fill_u64<<<grid_for(loc), kBlockSize, 0, st>>>(loc, ~0ULL, d_prop.ptr);
    uint64_t hop_seed = pass_seed ^ ((uint64_t)(hop + 17) * 0x94d049bb133111ebULL);
    k_fm_bfs_propose<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, v_lo, v_hi, g.hub_cap, hop, kFmMaxPocketV, max_vtx_deg, hop_seed,
        g.owned_ptr.ptr, g.owned_data.ptr, g.inc_ptr.ptr, g.part.ptr, d_is_seed.ptr,
        d_pocket_id.ptr, d_frontier_hop.ptr, d_pocket_size.ptr, d_center_part.ptr,
        reinterpret_cast<unsigned long long*>(d_prop.ptr));
    if (cudaMemsetAsync(d_cnt1.ptr, 0, sizeof(int), st) != cudaSuccess) return false;
    k_count_bfs_cands<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, reinterpret_cast<const unsigned long long*>(d_prop.ptr), d_cnt1.ptr);
    int n_cand = 0;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n_cand, d_cnt1.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (n_cand <= 0) break;

    ScratchBuf<uint64_t> d_ck, d_ck_s;
    ScratchBuf<int> d_cv, d_cv_s;
    if (!d_ck.ensure((size_t)n_cand, st) || !d_cv.ensure((size_t)n_cand, st) ||
        cudaMemsetAsync(d_cnt1.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_pack_bfs_cands<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, reinterpret_cast<const unsigned long long*>(d_prop.ptr), d_cnt1.ptr, d_ck.ptr,
        d_cv.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_cand, d_ck.ptr, &d_ck_s, d_cv.ptr, &d_cv_s)) {
      return false;
    }
    if (!fill_const_i32(st, B, -1, d_b_start.ptr) || !fill_const_i32(st, B, 0, d_b_end.ptr)) {
      return false;
    }
    k_find_pocket_cand_bounds<<<grid_for(n_cand), kBlockSize, 0, st>>>(
        n_cand, d_ck_s.ptr, d_b_start.ptr, d_b_end.ptr);
    k_accept_bfs_cands<<<grid_for(n_cand), kBlockSize, 0, st>>>(
        n_cand, hop, kFmMaxPocketV, d_ck_s.ptr, d_cv_s.ptr, d_b_start.ptr, d_pocket_size.ptr,
        d_pocket_id.ptr, d_frontier_hop.ptr);
    if (cudaMemsetAsync(d_cnt1.ptr, 0, sizeof(int), st) != cudaSuccess) return false;
    k_update_pocket_sizes<<<grid_for(B), kBlockSize, 0, st>>>(
        B, kFmMaxPocketV, d_b_start.ptr, d_b_end.ptr, d_pocket_size.ptr, d_cnt1.ptr);
    int added = 0;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&added, d_cnt1.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (added <= 0) break;
  }

  std::vector<int> h_pocket_sizes((size_t)B);
  if (cudaMemcpyAsync(h_pocket_sizes.data(), d_pocket_size.ptr, (size_t)B * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  // Build once-per-pass sorted pocket vertex CSR (grouped by pocket b, ascending li).
  out_pcsr->B = B;
  out_pcsr->h_p_v_ptr.assign((size_t)B + 1, 0);
  for (int b = 0; b < B; ++b) {
    out_pcsr->h_p_v_ptr[(size_t)b + 1] = out_pcsr->h_p_v_ptr[(size_t)b] + h_pocket_sizes[(size_t)b];
  }
  int tot_pv = (int)out_pcsr->h_p_v_ptr[(size_t)B];
  out_pcsr->tot_pv = tot_pv;
  if (tot_pv > 0) {
    ScratchBuf<uint64_t> d_pk_in;
    if (!d_pk_in.ensure((size_t)tot_pv, st) ||
        cudaMemsetAsync(d_cnt1.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_pack_all_pocket_verts<<<grid_for(loc), kBlockSize, 0, st>>>(loc, d_pocket_id.ptr, d_cnt1.ptr,
                                                                  d_pk_in.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_u64_endbit(st, tot_pv, d_pk_in.ptr, &out_pcsr->d_p_v_keys,
                             sort_end_bit_hi32(B))) {
      return false;
    }
  }

  int words = (B + 63) / 64;
  std::vector<uint64_t> h_adj_bits;
  if (B > 1 && n_owned > 0) {
    size_t n_words = (size_t)B * (size_t)words;
    ScratchBuf<unsigned long long> d_adj_bits;
    if (!d_adj_bits.ensure(n_words, st) ||
        cudaMemsetAsync(d_adj_bits.ptr, 0, n_words * sizeof(unsigned long long), st) !=
            cudaSuccess) {
      return false;
    }
    k_mark_pocket_conflicts_bitmat<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, v_lo, v_hi, g.hub_cap, words, g.owned_ptr.ptr, g.owned_data.ptr, d_pocket_id.ptr,
        d_adj_bits.ptr);
    h_adj_bits.resize(n_words);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h_adj_bits.data(), d_adj_bits.ptr, n_words * sizeof(uint64_t),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int max_waves = (g.n <= 200000) ? kFmMaxColorWaves : ((g.n <= 2000000) ? 6 : 4);
  {
    detail::StageSlot cs =
        detail::stage_slot(&detail::StageAcc::fm_color_ms, &detail::StageAcc::n_color);
    detail::StageClock color_clk(cs.ms, cs.n);
    *out_color_waves = build_color_waves_bitmat(B, words, h_adj_bits, h_pocket_sizes, max_waves);
  }
  return true;
}

// Slice active pockets for the current wave directly out of the once-per-pass PocketVertCSR.
static bool slice_wave_vertices(cudaStream_t st, const PocketVertCSR& pcsr,
                                const std::vector<int>& wave_pockets, const int64_t* inc_ptr,
                                ScratchBuf<int64_t>* d_wp_v_ptr, ScratchBuf<int>* d_wp_v_loc,
                                ScratchBuf<int>* d_wv_wp, ScratchBuf<int>* d_wv_deg,
                                int* out_tot_wv) {
  *out_tot_wv = 0;
  int B_w = (int)wave_pockets.size();
  if (B_w <= 0 || pcsr.tot_pv <= 0) return true;

  std::vector<int64_t> h_wp_v_ptr((size_t)B_w + 1, 0);
  std::vector<int64_t> h_wp_src_off((size_t)B_w, 0);
  for (int wp = 0; wp < B_w; ++wp) {
    int b = wave_pockets[(size_t)wp];
    int64_t lo = pcsr.h_p_v_ptr[(size_t)b];
    int64_t hi = pcsr.h_p_v_ptr[(size_t)b + 1];
    h_wp_src_off[(size_t)wp] = lo;
    h_wp_v_ptr[(size_t)wp + 1] = h_wp_v_ptr[(size_t)wp] + (hi - lo);
  }
  int tot_wv = (int)h_wp_v_ptr[(size_t)B_w];
  *out_tot_wv = tot_wv;
  if (tot_wv <= 0) return true;

  ScratchBuf<int64_t> d_wp_src_off;
  if (!d_wp_v_ptr->upload(h_wp_v_ptr, st) || !d_wp_src_off.upload(h_wp_src_off, st) ||
      !d_wp_v_loc->ensure((size_t)tot_wv, st) || !d_wv_wp->ensure((size_t)tot_wv, st) ||
      !d_wv_deg->ensure((size_t)tot_wv, st)) {
    return false;
  }
  k_slice_wave_verts<<<grid_for(tot_wv), kBlockSize, 0, st>>>(
      tot_wv, B_w, d_wp_v_ptr->ptr, d_wp_src_off.ptr, pcsr.d_p_v_keys.ptr, inc_ptr,
      d_wp_v_loc->ptr, d_wv_wp->ptr, d_wv_deg->ptr);
  return cudaGetLastError() == cudaSuccess;
}

// Expand, deduplicate, and segment all incident (wp, net, pocket_v) pins for the active wave.
static bool build_wave_net_runs(cudaStream_t st, int tot_wv, int n_loc_nets,
                                const DeviceDistGraph& g, const ScratchBuf<int>& d_wv_wp,
                                const ScratchBuf<int>& d_wv_deg,
                                const ScratchBuf<int64_t>& d_wp_v_ptr,
                                const ScratchBuf<int>& d_wp_v_loc, ScratchBuf<uint64_t>* d_uniq_keys,
                                ScratchBuf<int64_t>* d_run_ptr, int64_t* out_n_runs) {
  *out_n_runs = 0;
  ScratchBuf<int64_t> d_wv_inc_ptr;
  int64_t tot_inc = 0;
  if (!build_csr_ptr_from_i32(st, d_wv_deg.ptr, tot_wv, &d_wv_inc_ptr, &tot_inc)) {
    return false;
  }
  if (tot_inc <= 0) return true;

  ScratchBuf<uint64_t> d_inc_keys;
  if (!d_inc_keys.ensure((size_t)tot_inc, st)) return false;
  k_expand_wave_inc_keys<<<grid_for(tot_inc), kBlockSize, 0, st>>>(
      tot_inc, tot_wv, n_loc_nets, d_wv_inc_ptr.ptr, d_wv_wp.ptr, d_wp_v_ptr.ptr, d_wp_v_loc.ptr,
      g.inc_ptr.ptr, g.inc_loc_net.ptr, d_inc_keys.ptr);
  int64_t n_uniq = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_unique_u64(st, &d_inc_keys, d_uniq_keys, &n_uniq, true)) {
    return false;
  }
  if (n_uniq <= 0) return true;

  ScratchBuf<int> d_is_start;
  ScratchBuf<int64_t> d_run_scan;
  if (!d_is_start.ensure((size_t)n_uniq, st)) return false;
  k_mark_net_run_starts<<<grid_for(n_uniq), kBlockSize, 0, st>>>(n_uniq, d_uniq_keys->ptr,
                                                                 d_is_start.ptr);
  int64_t n_runs = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_is_start.ptr, n_uniq, &d_run_scan, &n_runs)) {
    return false;
  }
  if (!d_run_ptr->ensure((size_t)n_runs + 1, st)) return false;
  k_scatter_net_run_ptr<<<grid_for(n_uniq), kBlockSize, 0, st>>>(n_uniq, d_is_start.ptr,
                                                                 d_run_scan.ptr, d_run_ptr->ptr);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(d_run_ptr->ptr + n_runs, &n_uniq, sizeof(int64_t), cudaMemcpyHostToDevice,
                      st) != cudaSuccess) {
    return false;
  }
  *out_n_runs = n_runs;
  return true;
}

// Fill compacted live-net pin indices and build vertex -> live-net inverted CSR for a wave.
static bool build_pocket_inv_csr(cudaStream_t st, int tot_wv, int64_t n_live,
                                 const ScratchBuf<int>& d_live_src_run,
                                 const ScratchBuf<int64_t>& d_run_ptr,
                                 const ScratchBuf<uint64_t>& d_uniq_keys,
                                 const ScratchBuf<int>& d_pnet_wp,
                                 const ScratchBuf<int64_t>& d_wp_v_ptr,
                                 const ScratchBuf<int64_t>& d_pnet_pin_ptr, int64_t tot_live_pins,
                                 ScratchBuf<uint8_t>* d_pnet_pins,
                                 ScratchBuf<int64_t>* d_pv_net_ptr, ScratchBuf<int>* d_pv_nets) {
  if (n_live <= 0) {
    return d_pv_net_ptr->ensure((size_t)tot_wv + 1, st) &&
           cudaMemsetAsync(d_pv_net_ptr->ptr, 0, ((size_t)tot_wv + 1) * sizeof(int64_t), st) ==
               cudaSuccess;
  }
  ScratchBuf<uint64_t> d_inv_keys, d_inv_sorted;
  if (!d_pnet_pins->ensure((size_t)tot_live_pins, st) ||
      !d_inv_keys.ensure((size_t)tot_live_pins, st)) {
    return false;
  }
  k_fill_live_net_pins_and_inv_keys<<<grid_for(tot_live_pins), kBlockSize, 0, st>>>(
      tot_live_pins, (int)n_live, d_pnet_pin_ptr.ptr, d_live_src_run.ptr, d_run_ptr.ptr,
      d_uniq_keys.ptr, d_pnet_wp.ptr, d_wp_v_ptr.ptr, d_pnet_pins->ptr, d_inv_keys.ptr);
  // (wv, me) pairs are already unique by construction; sort directly with end-bit hint.
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_u64_endbit(st, tot_live_pins, d_inv_keys.ptr, &d_inv_sorted,
                           sort_end_bit_hi32(tot_wv))) {
    return false;
  }
  ScratchBuf<int> d_pv_deg;
  if (!d_pv_deg.ensure((size_t)tot_wv, st) ||
      cudaMemsetAsync(d_pv_deg.ptr, 0, (size_t)tot_wv * sizeof(int), st) != cudaSuccess ||
      !d_pv_nets->ensure((size_t)tot_live_pins, st)) {
    return false;
  }
  k_extract_inv_csr<<<grid_for(tot_live_pins), kBlockSize, 0, st>>>(
      tot_live_pins, d_inv_sorted.ptr, d_pv_deg.ptr, d_pv_nets->ptr);
  int64_t check_inv = 0;
  return cudaGetLastError() == cudaSuccess &&
         build_csr_ptr_from_i32(st, d_pv_deg.ptr, tot_wv, d_pv_net_ptr, &check_inv);
}

// ---------- Core Distributed / Single-Rank 2-Way Localized FM ----------

bool run_localized_fm_bisect_core(const DeviceComm& dc, DeviceDistGraph* g,
                                  const RefineParams& params) {
  if (!g || g->n <= 1) return true;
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

  int64_t best_w0 = 0, best_w1 = 0, best_cut = 0;
  ScratchBuf<uint32_t> d_loc_sig_pk, d_best_sig_pk;
  if (!sync_2way_loc_sigs(dc, g, 65535, &d_loc_sig_pk, &best_cut, d_owned_ext.ptr, false) ||
      !device_part_weights(dc, *g, &best_w0, &best_w1)) {
    return false;
  }
  int64_t tot_w = best_w0 + best_w1;
  double cap_d = (1.0 + params.eps) * (double)tot_w / 2.0;
  int64_t cap = (int64_t)std::floor(cap_d + 1e-6);
  bool best_bal = ((double)best_w0 <= cap_d + 1e-6 && (double)best_w1 <= cap_d + 1e-6);
  if (best_cut <= 0 && best_bal) {
    return device_refresh_ghosts(dc, g, kDefaultGhostBins);
  }

  int n_loc_nets = g->n_loc_nets;
  if (n_loc_nets > 0 &&
      (!d_best_sig_pk.ensure((size_t)n_loc_nets, st) ||
       cudaMemcpyAsync(d_best_sig_pk.ptr, d_loc_sig_pk.ptr, (size_t)n_loc_nets * sizeof(uint32_t),
                       cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  // Mark hub local nets (> hub_cap pins, works for both nranks==1 and nranks>1)
  ScratchBuf<uint8_t> d_loc_is_hub;
  if (!mark_loc_hub_nets(st, *g, &d_loc_is_hub)) return false;

  ScratchBuf<int> d_wave_part;
  if (!d_wave_part.ensure((size_t)loc, st)) return false;

  int max_passes = (g->n <= 2000000) ? 2 : 1;
  int max_stale = (g->n <= 200000) ? 40 : 28;

  for (int pass = 0; pass < max_passes; ++pass) {
    uint64_t pass_seed = params.seed ^ ((uint64_t)(pass + 1) * 0x9e3779b97f4a7c15ULL);
    int64_t pass_start_cut = best_cut;

    // 1. Hub-aware seed extraction (crit1 U le64)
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
      k_extract_2way_seeds_warp<<<nblk, kBlockSize, 0, st>>>(
          loc, v_lo, n_loc_nets, g->unit_net_w, g->inc_ptr.ptr, g->inc_loc_net.ptr,
          g->loc_net_w.ptr, d_loc_sig_pk.ptr, d_loc_is_hub.ptr, g->part.ptr, pass_seed,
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

    // 2. Deterministic center selection, multi-source pocket growth, and pocket CSR
    int B = 0;
    PocketVertCSR pcsr;
    std::vector<std::vector<int>> color_waves;
    {
      detail::StageSlot bs =
          detail::stage_slot(&detail::StageAcc::fm_build_ms, &detail::StageAcc::n_build);
      detail::StageClock build_clk(bs.ms, bs.n);
      if (!build_fm_pockets_and_waves(st, *g, v_lo, v_hi, loc, n_seeds, pass_seed, kFmMaxPockets,
                                      kFmMaxVtxDeg, d_is_seed, d_seed_key, &pcsr, &B,
                                      &color_waves)) {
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

    // 4. Execute conflict-free color waves with global sync & monotonic guard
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

      int loc_wave_moves = 0;
      if (B_w > 0) {
        int tot_wv = 0;
        ScratchBuf<int64_t> d_wp_v_ptr;
        ScratchBuf<int> d_wp_v_loc, d_wv_wp, d_wv_deg;
        if (!slice_wave_vertices(st, pcsr, color_waves[(size_t)cw], g->inc_ptr.ptr, &d_wp_v_ptr,
                                 &d_wp_v_loc, &d_wv_wp, &d_wv_deg, &tot_wv)) {
          return false;
        }

        if (tot_wv > 0) {
          ScratchBuf<uint64_t> d_uniq_keys;
          ScratchBuf<int64_t> d_run_ptr;
          int64_t n_runs = 0;
          if (!build_wave_net_runs(st, tot_wv, n_loc_nets, *g, d_wv_wp, d_wv_deg, d_wp_v_ptr,
                                   d_wp_v_loc, &d_uniq_keys, &d_run_ptr, &n_runs)) {
            return false;
          }

          if (n_runs > 0) {
            // Fold deg_in_pocket==1 nets (including hubs!) & classify live nets
            ScratchBuf<int64_t> d_v_ext_bias;
            ScratchBuf<int> d_run_keep, d_run_wp, d_run_w, d_wp_net_cnt;
            ScratchBuf<uint8_t> d_run_em;
            ScratchBuf<uint16_t> d_run_in0, d_run_in1;
            if (!d_v_ext_bias.ensure((size_t)tot_wv, st) ||
                cudaMemsetAsync(d_v_ext_bias.ptr, 0, (size_t)tot_wv * sizeof(int64_t), st) !=
                    cudaSuccess ||
                !d_run_keep.ensure((size_t)n_runs, st) || !d_run_wp.ensure((size_t)n_runs, st) ||
                !d_run_w.ensure((size_t)n_runs, st) || !d_run_em.ensure((size_t)n_runs, st) ||
                !d_run_in0.ensure((size_t)n_runs, st) || !d_run_in1.ensure((size_t)n_runs, st) ||
                !d_wp_net_cnt.ensure((size_t)B_w, st) ||
                cudaMemsetAsync(d_wp_net_cnt.ptr, 0, (size_t)B_w * sizeof(int), st) !=
                    cudaSuccess) {
              return false;
            }
            k_classify_and_fold_2way<<<grid_for(n_runs), kBlockSize, 0, st>>>(
                n_runs, g->unit_net_w, d_run_ptr.ptr, d_uniq_keys.ptr, d_wp_v_ptr.ptr,
                d_wp_v_loc.ptr, g->part.ptr, d_loc_sig_pk.ptr, g->loc_net_w.ptr,
                d_v_ext_bias.ptr, d_run_keep.ptr, d_run_wp.ptr, d_run_w.ptr, d_run_em.ptr,
                d_run_in0.ptr, d_run_in1.ptr, d_wp_net_cnt.ptr);

            ScratchBuf<int64_t> d_keep_scan, d_wp_net_ptr;
            int64_t n_live = 0, check_n_live = 0;
            if (cudaGetLastError() != cudaSuccess ||
                !build_csr_ptr_from_i32(st, d_run_keep.ptr, n_runs, &d_keep_scan, &n_live) ||
                !build_csr_ptr_from_i32(st, d_wp_net_cnt.ptr, B_w, &d_wp_net_ptr,
                                        &check_n_live)) {
              return false;
            }

            // Build compact live-net CSR and vertex->live-net inverted CSR
            ScratchBuf<int> d_live_src_run, d_pnet_wp, d_pnet_w, d_pnet_deg;
            ScratchBuf<uint8_t> d_pnet_em, d_pnet_pins;
            ScratchBuf<uint16_t> d_pnet_in0, d_pnet_in1;
            ScratchBuf<int64_t> d_pnet_pin_ptr, d_pv_net_ptr;
            ScratchBuf<int> d_pv_nets;
            int64_t tot_live_pins = 0;
            if (n_live > 0) {
              if (!d_live_src_run.ensure((size_t)n_live, st) ||
                  !d_pnet_wp.ensure((size_t)n_live, st) || !d_pnet_w.ensure((size_t)n_live, st) ||
                  !d_pnet_em.ensure((size_t)n_live, st) ||
                  !d_pnet_in0.ensure((size_t)n_live, st) ||
                  !d_pnet_in1.ensure((size_t)n_live, st) ||
                  !d_pnet_deg.ensure((size_t)n_live, st)) {
                return false;
              }
              k_compact_live_nets_2way<<<grid_for(n_runs), kBlockSize, 0, st>>>(
                  n_runs, d_run_keep.ptr, d_keep_scan.ptr, d_run_ptr.ptr, d_run_wp.ptr,
                  d_run_w.ptr, d_run_em.ptr, d_run_in0.ptr, d_run_in1.ptr, d_live_src_run.ptr,
                  d_pnet_wp.ptr, d_pnet_w.ptr, d_pnet_em.ptr, d_pnet_in0.ptr, d_pnet_in1.ptr,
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

            // One CTA per pocket. micro is the per-pocket slack floor.
            int64_t rem0 = std::max<int64_t>(0, cap - best_w0);
            int64_t rem1 = std::max<int64_t>(0, cap - best_w1);
            int64_t div_p = (int64_t)std::max(1, std::min(glob_Bw, 8));
            int64_t micro = std::max<int64_t>(1, (int64_t)(0.005 * (double)(tot_w / 2)) / div_p);
            int64_t commit_slack0 = std::max(rem0 / div_p, micro);
            int64_t commit_slack1 = std::max(rem1 / div_p, micro);

            ScratchBuf<int> d_out_moves;
            ScratchBuf<int64_t> d_out_gain;
            if (!d_out_moves.ensure((size_t)B_w, st) || !d_out_gain.ensure((size_t)B_w, st)) {
              return false;
            }
            uint64_t wseed = pass_seed ^ ((uint64_t)(cw + 1) * 0x517cc1b727220a95ULL);
            detail::StageSlot ks =
                detail::stage_slot(&detail::StageAcc::fm_kernel_ms, &detail::StageAcc::n_kernel);
            detail::StageClock kernel_clk(ks.ms, ks.n);
            k_pocket_fm_bisect<<<B_w, kFmBlockSize, 0, st>>>(
                B_w, max_stale, commit_slack0, commit_slack1, wseed, d_wp_v_ptr.ptr,
                d_wp_v_loc.ptr, g->vw.ptr, d_wave_part.ptr, d_v_ext_bias.ptr, d_wp_net_ptr.ptr,
                d_pnet_w.ptr, d_pnet_em.ptr, d_pnet_in0.ptr, d_pnet_in1.ptr, d_pnet_pin_ptr.ptr,
                d_pnet_pins.ptr, d_pv_net_ptr.ptr, d_pv_nets.ptr, g->part.ptr, d_out_moves.ptr,
                d_out_gain.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;

            std::vector<int> h_moves((size_t)B_w, 0);
            if (cudaMemcpyAsync(h_moves.data(), d_out_moves.ptr, (size_t)B_w * sizeof(int),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
              return false;
            }
            for (int m : h_moves) loc_wave_moves += m;
          }
        }
      }

      int glob_wave_moves = loc_wave_moves;
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Allreduce(&loc_wave_moves, &glob_wave_moves, 1, MPI_INT, MPI_SUM, dc.comm);
      }
      if (glob_wave_moves <= 0) continue;

      // Exact global verification + optional rebalance + monotonic guard
      int64_t cur_w0 = 0, cur_w1 = 0, cur_cut = 0;
      if (!sync_2way_loc_sigs(dc, g, 65535, &d_loc_sig_pk, &cur_cut, d_owned_ext.ptr, false) ||
          !device_part_weights(dc, *g, &cur_w0, &cur_w1)) {
        return false;
      }
      bool cur_bal = ((double)cur_w0 <= cap_d + 1e-6 && (double)cur_w1 <= cap_d + 1e-6);
      if (!cur_bal) {
        if (!device_rebalance(dc, g, params) ||
            !sync_2way_loc_sigs(dc, g, 65535, &d_loc_sig_pk, &cur_cut, d_owned_ext.ptr, false) ||
            !device_part_weights(dc, *g, &cur_w0, &cur_w1)) {
          return false;
        }
        cur_bal = ((double)cur_w0 <= cap_d + 1e-6 && (double)cur_w1 <= cap_d + 1e-6);
      }

      bool better = (cur_bal && !best_bal) || (cur_bal == best_bal && cur_cut < best_cut);
      if (better) {
        best_bal = cur_bal;
        best_cut = cur_cut;
        best_w0 = cur_w0;
        best_w1 = cur_w1;
        if (n_loc_nets > 0 &&
            cudaMemcpyAsync(d_best_sig_pk.ptr, d_loc_sig_pk.ptr,
                            (size_t)n_loc_nets * sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                            st) != cudaSuccess) {
          return false;
        }
      } else {
        // Monotonic rollback
        if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_wave_part.ptr, (size_t)loc * sizeof(int),
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
        if (n_loc_nets > 0 &&
            cudaMemcpyAsync(d_loc_sig_pk.ptr, d_best_sig_pk.ptr,
                            (size_t)n_loc_nets * sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                            st) != cudaSuccess) {
          return false;
        }
      }
    }

    if (best_cut >= pass_start_cut ||
        (g->n > 2000000 && (pass_start_cut - best_cut) * 500 < pass_start_cut)) {
      break;
    }
  }

  g->has_ghosts = false;
  g->ghost_bins = 0;
  if (!device_refresh_ghosts(dc, g, kDefaultGhostBins)) return false;
  if (stage_scope.on) {
    const detail::StageAcc& a = stage_scope.acc;
    std::fprintf(stderr,
                 "[STAGE_FM] rank=%d n=%d nnets=%d loc=%d refresh=%.1f n_refresh=%d "
                 "weights=%.1f n_weights=%d rebal=%.1f n_rebal=%d build=%.1f n_build=%d "
                 "color=%.1f n_color=%d wave=%.1f n_wave=%d kernel=%.1f n_kernel=%d\n",
                 detail::stage_world_rank(), g->n, g->nnets, loc, a.refresh_ms, a.n_refresh,
                 a.weights_ms, a.n_weights, a.rebal_ms, a.n_rebal, a.fm_build_ms, a.n_build,
                 a.fm_color_ms, a.n_color, a.fm_wave_ms, a.n_wave, a.fm_kernel_ms, a.n_kernel);
    std::fflush(stderr);
  }
  return true;
}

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
  std::vector<int64_t> best_pw;
  int64_t best_km1 = 0;
  if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &best_km1, d_owned_ext.ptr) ||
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
                                 d_owned_ext.ptr)) {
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
      if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr) ||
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
                                       &cur_pw, &rmv, /*pw_valid=*/true)) {
          return false;
        }
        if (!rebal_masks_valid || rmv > 0) {
          if (!sync_kway_net_masks(dc, *g, k, &d_net_has, &d_net_two, &cur_km1, d_owned_ext.ptr)) {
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

static bool broadcast_rep_part_to_dist(const DeviceComm& dc, const DeviceComm* sdc,
                                       const DeviceDistGraph& rep, int win_rank,
                                       DeviceDistGraph* g) {
  DevBuf<int> d_bcast_part(dc);
  bool prep_ok = d_bcast_part.ensure((size_t)g->n);
  if (prep_ok && dc.rank == win_rank) {
    if (cudaStreamSynchronize(sdc->stream) != cudaSuccess ||
        (g->n > 0 && cudaMemcpyAsync(d_bcast_part.ptr, rep.part.ptr, (size_t)g->n * sizeof(int),
                                     cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess)) {
      prep_ok = false;
    }
  }
  if (!all_ranks_ok(dc, prep_ok)) return false;
  if (!device_broadcast(dc, d_bcast_part, win_rank)) return false;
  int v_lo = 0, loc = 0;
  if (!graph_v_range(dc.stream, *g, dc.rank, &v_lo, nullptr, &loc)) return false;
  if (!g->part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bcast_part.ptr + v_lo, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) ||
      cudaStreamSynchronize(dc.stream) != cudaSuccess) {
    return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return true;
}

}  // namespace

bool device_localized_fm_bisect(const DeviceComm& dc, DeviceDistGraph* g,
                                const RefineParams& params, const DeviceComm* self_dc_opt) {
  if (!g || g->n <= 1) return true;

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
    bool fm_ok = run_localized_fm_bisect_core(*sdc, &rep, rp_r);
    int64_t w0 = 0, w1 = 0, cut = 0;
    if (fm_ok && (!device_part_weights(*sdc, rep, &w0, &w1) || !device_cut_connectivity(*sdc, rep, &cut))) {
      fm_ok = false;
    }
    if (!all_ranks_ok(dc, fm_ok)) return false;
    double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
    int64_t bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6) ? 1LL : 0LL;
    int64_t imb = std::abs(w0 - w1);

    int64_t loc_meta[4] = {bal, cut, imb, (int64_t)dc.rank};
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
      int64_t rc = all_meta[(size_t)r * 4 + 1];
      int64_t ri = all_meta[(size_t)r * 4 + 2];
      int64_t wb = all_meta[(size_t)win_rank * 4 + 0];
      int64_t wc = all_meta[(size_t)win_rank * 4 + 1];
      int64_t wi = all_meta[(size_t)win_rank * 4 + 2];
      if ((rb > wb) || (rb == wb && (rc < wc || (rc == wc && ri < wi)))) {
        win_rank = r;
      }
    }

    if (!broadcast_rep_part_to_dist(dc, sdc, rep, win_rank, g)) return false;
    return device_refresh_ghosts(dc, g, kDefaultGhostBins);
  }

  // Regime B: distributed per-rank multi-pocket localized FM
  return run_localized_fm_bisect_core(dc, g, params);
}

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

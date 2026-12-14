#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "gpu/device_coarsest_gpu.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kMaxCoarseN = 2048;
constexpr int kMaxCoarseM = 2000000;
constexpr int kCtaThreads = 256;
constexpr int kTopPairSide = 24;
constexpr int kFreshDim = 8;
constexpr int kFreshRays = 8;
constexpr int kFreshProjs = 32;

__device__ __forceinline__ int64_t dev_abs64(int64_t x) { return (x < 0) ? -x : x; }

__device__ __forceinline__ int dev_vw(const int* __restrict__ vw, int v) {
  int w = vw[v];
  return (w > 1) ? w : 1;
}

__device__ __forceinline__ void sm_add_i64(int64_t* addr, int64_t delta) {
  atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(delta));
}

__device__ __forceinline__ bool is_better_part(bool bal_a, int64_t cut_a, int64_t imb_a, bool bal_b,
                                               int64_t cut_b, int64_t imb_b) {
  if (bal_a != bal_b) return bal_a;
  if (cut_a != cut_b) return cut_a < cut_b;
  return imb_a < imb_b;
}

__device__ __forceinline__ int64_t dev_block_sum_i64(int64_t val, int64_t* sm_w) {
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
  if (lane == 0) sm_w[wid] = val;
  __syncthreads();
  if (wid == 0) {
    constexpr int kW = kCtaThreads >> 5;
    int64_t s = (lane < kW) ? sm_w[lane] : 0LL;
    for (int off = kW >> 1; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) sm_w[0] = s;
  }
  __syncthreads();
  return sm_w[0];
}

__device__ __forceinline__ float dev_block_sum_f32(float val, float* sm_w) {
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
  if (lane == 0) sm_w[wid] = val;
  __syncthreads();
  if (wid == 0) {
    constexpr int kW = kCtaThreads >> 5;
    float s = (lane < kW) ? sm_w[lane] : 0.0f;
    for (int off = kW >> 1; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) sm_w[0] = s;
  }
  __syncthreads();
  return sm_w[0];
}

__device__ __forceinline__ double dev_block_sum_f64(double val, double* sm_w) {
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
  if (lane == 0) sm_w[wid] = val;
  __syncthreads();
  if (wid == 0) {
    constexpr int kW = kCtaThreads >> 5;
    double s = (lane < kW) ? sm_w[lane] : 0.0;
    for (int off = kW >> 1; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (lane == 0) sm_w[0] = s;
  }
  __syncthreads();
  return sm_w[0];
}

// ---------- Compact GPU View Prep Kernels ----------

constexpr float kSpecQ = 1048576.0f;
constexpr float kInvSpecQ = 1.0f / 1048576.0f;
constexpr int kHeavyNetThresh = 64;

__global__ void k_prepare_coarse_nets(int m, int n, int nnets, bool unit_net_w,
                                      const int* __restrict__ owned_w,
                                      const int* __restrict__ owned_ids,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ owned_data, int* __restrict__ e_w_out,
                                      int* __restrict__ eid_to_idx, float* __restrict__ inv_sz_m1,
                                      int64_t* __restrict__ spec_den,
                                      int* __restrict__ bucket_cnt2) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= m) return;
  int64_t eb = owned_ptr[ni];
  int64_t ee = owned_ptr[ni + 1];
  int sz = (int)(ee - eb);
  int e = owned_ids[ni];
  if (sz < 2) {
    e_w_out[ni] = 0;
    inv_sz_m1[ni] = 0.0f;
    return;
  }
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[ni];
  if (w < 1) w = 1;
  e_w_out[ni] = w;
  if (e >= 0 && e < nnets) eid_to_idx[e] = ni;
  inv_sz_m1[ni] = (float)w / (float)(sz - 1);
  if (bucket_cnt2) atomicAdd(&bucket_cnt2[(sz > kHeavyNetThresh) ? 1 : 0], 1);
  unsigned long long wu = (unsigned long long)(uint32_t)w;
  for (int64_t p = eb; p < ee; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) atomicAdd(reinterpret_cast<unsigned long long*>(&spec_den[u]), wu);
  }
}

__global__ void k_scatter_coarse_net_buckets(int m, const int* __restrict__ e_w,
                                             const int64_t* __restrict__ e_ptr,
                                             int* __restrict__ cursors,
                                             int* __restrict__ small_nets,
                                             int* __restrict__ heavy_nets) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= m || e_w[ni] <= 0) return;
  int sz = (int)(e_ptr[ni + 1] - e_ptr[ni]);
  if (sz < 2) return;
  if (sz > kHeavyNetThresh) {
    heavy_nets[atomicAdd(&cursors[1], 1)] = ni;
  } else {
    small_nets[atomicAdd(&cursors[0], 1)] = ni;
  }
}

__global__ void k_remap_inc_to_idx(int64_t len, int nnets, const int* __restrict__ inc_data,
                                   const int* __restrict__ eid_to_idx, int* __restrict__ v_nets) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  int e = inc_data[i];
  v_nets[i] = (e >= 0 && e < nnets) ? eid_to_idx[e] : -1;
}

__global__ void k_remap_inc_loc_to_idx(int64_t len, int n_loc_nets, int nnets,
                                       const int* __restrict__ inc_loc_net,
                                       const int* __restrict__ loc_net_gid,
                                       const int* __restrict__ eid_to_idx,
                                       int* __restrict__ v_nets) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  int le = inc_loc_net[i];
  int e = (le >= 0 && le < n_loc_nets) ? loc_net_gid[le] : -1;
  v_nets[i] = (e >= 0 && e < nnets) ? eid_to_idx[e] : -1;
}

__global__ void k_sum_vw_and_pow4(int n, const int* __restrict__ vw, double* __restrict__ w_pow4,
                                  double* __restrict__ inv_w_pow4,
                                  int64_t* __restrict__ tot_w_out) {
  __shared__ int64_t sm_sum[kCtaThreads];
  int tid = threadIdx.x;
  int64_t local = 0;
  for (int v = tid; v < n; v += blockDim.x) {
    int w = dev_vw(vw, v);
    local += (int64_t)w;
    double p4 = sqrt(sqrt((double)w));
    w_pow4[v] = p4;
    inv_w_pow4[v] = (p4 > 0.0) ? (1.0 / p4) : 1.0;
  }
  sm_sum[tid] = local;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) sm_sum[tid] += sm_sum[tid + s];
    __syncthreads();
  }
  if (tid == 0) *tot_w_out = sm_sum[0];
}

// ---------- Shared CTA Hypergraph Primitives ----------

__device__ __forceinline__ void dev_bfs_scan_net(int n, int ni, const int64_t* e_ptr,
                                                      const int* e_pins, unsigned int* seen,
                                                      uint32_t* sm_vis, uint32_t* sm_nxt,
                                                      int* sm_vis_cnt) {
  if (ni < 0) return;
  if (seen != nullptr) {
    unsigned int mask = 1u << (ni & 31);
    unsigned int old = atomicOr(seen + (ni >> 5), mask);
    if (old & mask) return;
  }
  int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
  for (int64_t p = eb; p < ee; ++p) {
    int v = e_pins[p];
    if (v < 0 || v >= n) continue;
    uint32_t bit = 1u << (v & 31);
    int widx = v >> 5;
    if (!(sm_vis[widx] & bit)) {
      uint32_t prev = atomicOr(&sm_vis[widx], bit);
      if (!(prev & bit)) {
        atomicOr(&sm_nxt[widx], bit);
        atomicAdd(sm_vis_cnt, 1);
      }
    }
  }
}

__device__ int dev_cta_bfs_farthest(int n, int m, const int64_t* __restrict__ e_ptr,
                                    const int* __restrict__ e_pins,
                                    const int64_t* __restrict__ v_ptr,
                                    const int* __restrict__ v_nets, int start, uint64_t seed,
                                    uint32_t* sm_vis, uint32_t* sm_cur, uint32_t* sm_nxt,
                                    int16_t* sm_q, int* sm_qlen, int* sm_best_v,
                                    unsigned int* seen) {
  __shared__ int sm_vis_cnt;
  __shared__ int sm_heavy_cnt;
  int tid = threadIdx.x;
  for (int w = tid; w < 64; w += kCtaThreads) {
    sm_vis[w] = 0u;
    sm_cur[w] = 0u;
    sm_nxt[w] = 0u;
  }
  __syncthreads();
  if (tid == 0) {
    sm_vis[start >> 5] |= (1u << (start & 31));
    sm_cur[start >> 5] |= (1u << (start & 31));
    *sm_best_v = start;
    sm_vis_cnt = 1;
  }
  __syncthreads();

  for (int hop = 0; hop < n; ++hop) {
    if (tid == 0) {
      *sm_qlen = 0;
      sm_heavy_cnt = 0;
    }
    for (int w = tid; w < 64; w += kCtaThreads) sm_nxt[w] = 0u;
    __syncthreads();

    for (int u = tid; u < n; u += kCtaThreads) {
      if (sm_cur[u >> 5] & (1u << (u & 31))) {
        int pos = atomicAdd(sm_qlen, 1);
        sm_q[pos] = (int16_t)u;
      }
    }
    __syncthreads();

    int flen = *sm_qlen;
    if (flen == 0) break;

    if (tid == 0) {
      int best_u = (int)sm_q[0];
      uint64_t best_h = dev_mix64(best_u, seed);
      for (int i = 1; i < flen; ++i) {
        int u = (int)sm_q[i];
        uint64_t h = dev_mix64(u, seed);
        if (h < best_h) {
          best_h = h;
          best_u = u;
        }
      }
      *sm_best_v = best_u;
    }
    __syncthreads();
    if (sm_vis_cnt >= n) break;

    if (seen != nullptr) {
      int nwords = (m + 31) >> 5;
      for (int w = tid; w < nwords; w += kCtaThreads) seen[w] = 0u;
      __syncthreads();
    }

    if (flen < 16) {
      for (int qi = 0; qi < flen; ++qi) {
        int u = (int)sm_q[qi];
        int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
        for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
          dev_bfs_scan_net(n, v_nets[vi], e_ptr, e_pins, seen, sm_vis, sm_nxt, &sm_vis_cnt);
        }
        __syncthreads();
        if (sm_vis_cnt >= n) break;
      }
    } else {
      for (int qi = tid; qi < flen; qi += kCtaThreads) {
        int u = (int)sm_q[qi];
        int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
        if (ve - vb > 128) {
          atomicAdd(&sm_heavy_cnt, 1);
          continue;
        }
        for (int64_t vi = vb; vi < ve; ++vi) {
          dev_bfs_scan_net(n, v_nets[vi], e_ptr, e_pins, seen, sm_vis, sm_nxt, &sm_vis_cnt);
        }
      }
      __syncthreads();
      if (sm_heavy_cnt > 0 && sm_vis_cnt < n) {
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = kCtaThreads >> 5;
        for (int qi = wid; qi < flen; qi += nwarps) {
          int u = (int)sm_q[qi];
          int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
          if (ve - vb <= 128) continue;
          for (int64_t vi = vb + lane; vi < ve; vi += 32) {
            dev_bfs_scan_net(n, v_nets[vi], e_ptr, e_pins, seen, sm_vis, sm_nxt, &sm_vis_cnt);
          }
        }
      }
    }
    __syncthreads();

    for (int w = tid; w < 64; w += kCtaThreads) sm_cur[w] = sm_nxt[w];
    __syncthreads();
  }
  return *sm_best_v;
}

__device__ void dev_cta_init_fm_state(int n, int m, const int* __restrict__ vw,
                                      const int* __restrict__ e_w,
                                      const int64_t* __restrict__ e_ptr,
                                      const int* __restrict__ e_pins, const uint8_t* sm_part,
                                      uint32_t* s01, int64_t* sm_gain, int64_t* sm_rg,
                                      int64_t* sm_rd, int64_t* sm_w0, int64_t* sm_w1,
                                      int64_t* sm_cut) {
  int tid = threadIdx.x;
  int64_t lw0 = 0, lw1 = 0;
  for (int v = tid; v < n; v += kCtaThreads) {
    sm_gain[v] = 0;
    int64_t w = (int64_t)dev_vw(vw, v);
    if (sm_part[v] == 0)
      lw0 += w;
    else
      lw1 += w;
  }
  int64_t tw0 = dev_block_sum_i64(lw0, sm_rg);
  int64_t tw1 = dev_block_sum_i64(lw1, sm_rd);
  if (tid == 0) {
    *sm_w0 = tw0;
    *sm_w1 = tw1;
  }

  int64_t lcut = 0;
  for (int ni = tid; ni < m; ni += kCtaThreads) {
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) {
      s01[ni] = 0u;
      continue;
    }
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
    int c0 = 0, c1 = 0;
    int last0 = -1, last1 = -1;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u < 0 || u >= n) continue;
      if (sm_part[u] == 0) {
        ++c0;
        last0 = u;
      } else {
        ++c1;
        last1 = u;
      }
    }
    s01[ni] = ((uint32_t)(uint16_t)c0 << 16) | (uint32_t)(uint16_t)c1;
    if (c0 > 0 && c1 > 0) lcut += w;
    if (c0 == 1) {
      sm_add_i64(&sm_gain[last0], w);
    } else if (c0 == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n) sm_add_i64(&sm_gain[u], -w);
      }
    }
    if (c1 == 1) {
      sm_add_i64(&sm_gain[last1], w);
    } else if (c1 == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n) sm_add_i64(&sm_gain[u], -w);
      }
    }
  }
  int64_t tcut = dev_block_sum_i64(lcut, sm_rg);
  if (tid == 0) *sm_cut = tcut;
  __syncthreads();
}

__device__ void dev_cta_move_update(int n, int moved_v, int from, int to,
                                    const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr,
                                    const int* __restrict__ e_pins,
                                    const int64_t* __restrict__ v_ptr,
                                    const int* __restrict__ v_nets, const uint8_t* sm_locked,
                                    const uint8_t* sm_part, uint32_t* s01, int64_t* sm_gain,
                                    int64_t* conn_w) {
  int tid = threadIdx.x;
  int64_t vb = v_ptr[moved_v], ve = v_ptr[moved_v + 1];
  for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
    int ni = v_nets[vi];
    if (ni < 0) continue;
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) continue;
    uint32_t pk = s01[ni];
    int c0 = (int)(pk >> 16);
    int c1 = (int)(pk & 0xffffu);
    int sf = (from == 0) ? c0 : c1;
    int st_cnt = (from == 0) ? c1 : c0;
    int sf_new = (sf > 0) ? (sf - 1) : 0;
    int st_new = st_cnt + 1;
    s01[ni] = (from == 0) ? (((uint32_t)(uint16_t)sf_new << 16) | (uint32_t)(uint16_t)st_new)
                          : (((uint32_t)(uint16_t)st_new << 16) | (uint32_t)(uint16_t)sf_new);

    bool need_conn = (conn_w != nullptr && to == 0 && c0 == 0);
    if (!need_conn && st_cnt >= 2 && sf_new >= 2) continue;

    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];

    if (need_conn) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != moved_v) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&conn_w[u]),
                    static_cast<unsigned long long>(w));
        }
      }
    }

    if (st_cnt == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != moved_v && !sm_locked[u]) sm_add_i64(&sm_gain[u], w);
      }
    } else if (st_cnt == 1) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != moved_v && (int)sm_part[u] == to) {
          if (!sm_locked[u]) sm_add_i64(&sm_gain[u], -w);
          break;
        }
      }
    }

    if (sf_new == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != moved_v && !sm_locked[u]) sm_add_i64(&sm_gain[u], -w);
      }
    } else if (sf_new == 1) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != moved_v && (int)sm_part[u] == from) {
          if (!sm_locked[u]) sm_add_i64(&sm_gain[u], w);
          break;
        }
      }
    }
  }
  __syncthreads();
}

__device__ void dev_cta_fm_polish(int n, int m, int64_t tot_w, int64_t tot_pins,
                                  const int* __restrict__ vw, const int* __restrict__ e_w,
                                  const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
                                  const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
                                  double eps, uint64_t seed, int max_passes, uint8_t* sm_part,
                                  uint8_t* sm_locked, int16_t* sm_hist, int64_t* sm_gain,
                                  uint32_t* s01, int* sm_rv, int64_t* sm_rg, int64_t* sm_rd,
                                  uint64_t* sm_rt, int64_t* sm_w0, int64_t* sm_w1, int64_t* sm_cut,
                                  int* sm_best_v, int* sm_stop, int* sm_best_step,
                                  int* sm_hist_len) {
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  int max_no_imp = (tot_pins <= 2000000) ? ((n / 3 > 64) ? (n / 3) : 64)
                                         : ((n / 4 < 128) ? ((n / 4 > 48) ? (n / 4) : 48) : 128);
  int zero_gain_passes = 0;

  for (int pass = 0; pass < max_passes; ++pass) {
    dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s01, sm_gain, sm_rg, sm_rd, sm_w0,
                          sm_w1, sm_cut);
    for (int v = tid; v < n; v += kCtaThreads) sm_locked[v] = 0;
    __syncthreads();

    int64_t w0 = *sm_w0, w1 = *sm_w1, cur_cut = *sm_cut;
    bool init_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    int64_t init_cut = cur_cut;
    int64_t best_cut = cur_cut;
    int64_t best_w0 = w0, best_w1 = w1;
    bool best_bal = init_bal;
    int64_t best_imb = dev_abs64(w0 - w1);
    int no_imp = 0;
    uint64_t pass_seed = seed ^ ((uint64_t)(pass + 1) * 0x9e3779b97f4a7c15ULL);

    if (tid == 0) {
      *sm_best_step = 0;
      *sm_hist_len = 0;
      *sm_stop = 0;
    }
    __syncthreads();

    for (int step = 0; step < n; ++step) {
      w0 = *sm_w0;
      w1 = *sm_w1;
      bool cur_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

      int lv = -1;
      int64_t lg = INT64_MIN;
      int64_t ld = INT64_MAX;
      uint64_t lt = ~0ULL;

      for (int u = tid; u < n; u += kCtaThreads) {
        if (sm_locked[u]) continue;
        int p = (int)sm_part[u];
        int64_t wu = (int64_t)dev_vw(vw, u);
        int64_t nw0 = (p == 0) ? (w0 - wu) : (w0 + wu);
        int64_t nw1 = (p == 0) ? (w1 + wu) : (w1 - wu);
        bool nbal = ((double)nw0 <= cap + 1e-6 && (double)nw1 <= cap + 1e-6);
        bool ok = cur_bal ? nbal : (nbal || (w0 > w1 && p == 0) || (w1 > w0 && p == 1));
        if (!ok) continue;
        int64_t gu = sm_gain[u];
        int64_t du = dev_abs64(nw0 - nw1);
        uint64_t tu = dev_mix64(u, pass_seed);
        if (lv < 0 || gu > lg || (gu == lg && (du < ld || (du == ld && tu < lt)))) {
          lv = u;
          lg = gu;
          ld = du;
          lt = tu;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        int ov = __shfl_down_sync(0xffffffffu, lv, off);
        int64_t og = __shfl_down_sync(0xffffffffu, lg, off);
        int64_t od = __shfl_down_sync(0xffffffffu, ld, off);
        uint64_t ot = __shfl_down_sync(0xffffffffu, lt, off);
        if (ov >= 0 &&
            (lv < 0 || og > lg || (og == lg && (od < ld || (od == ld && ot < lt))))) {
          lv = ov;
          lg = og;
          ld = od;
          lt = ot;
        }
      }
      if (lane == 0) {
        sm_rv[wid] = lv;
        sm_rg[wid] = lg;
        sm_rd[wid] = ld;
        sm_rt[wid] = lt;
      }
      __syncthreads();

      if (wid == 0) {
        constexpr int kW = kCtaThreads >> 5;
        int wv = (lane < kW) ? sm_rv[lane] : -1;
        int64_t wg = (lane < kW) ? sm_rg[lane] : INT64_MIN;
        int64_t wd = (lane < kW) ? sm_rd[lane] : INT64_MAX;
        uint64_t wt = (lane < kW) ? sm_rt[lane] : ~0ULL;
        for (int off = kW >> 1; off > 0; off >>= 1) {
          int ov = __shfl_down_sync(0xffffffffu, wv, off);
          int64_t og = __shfl_down_sync(0xffffffffu, wg, off);
          int64_t od = __shfl_down_sync(0xffffffffu, wd, off);
          uint64_t ot = __shfl_down_sync(0xffffffffu, wt, off);
          if (ov >= 0 &&
              (wv < 0 || og > wg || (og == wg && (od < wd || (od == wd && ot < wt))))) {
            wv = ov;
            wg = og;
            wd = od;
            wt = ot;
          }
        }
        if (lane == 0) {
          sm_rv[0] = wv;
          sm_rg[0] = wg;
          sm_rd[0] = wd;
          sm_rt[0] = wt;
        }
      }
      __syncthreads();

      if (tid == 0) {
        int bv = sm_rv[0];
        *sm_best_v = bv;
        if (bv < 0) {
          *sm_stop = 1;
        } else {
          int from = (int)sm_part[bv];
          int to = 1 - from;
          int64_t wv = (int64_t)dev_vw(vw, bv);
          sm_locked[bv] = 1;
          sm_part[bv] = (uint8_t)to;
          sm_hist[step] = (int16_t)bv;
          *sm_hist_len = step + 1;
          if (from == 0) {
            w0 -= wv;
            w1 += wv;
          } else {
            w1 -= wv;
            w0 += wv;
          }
          cur_cut -= sm_rg[0];
          *sm_w0 = w0;
          *sm_w1 = w1;
          *sm_cut = cur_cut;

          bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
          int64_t imb = dev_abs64(w0 - w1);
          if (is_better_part(bal, cur_cut, imb, best_bal, best_cut, best_imb)) {
            best_bal = bal;
            best_cut = cur_cut;
            best_w0 = w0;
            best_w1 = w1;
            best_imb = imb;
            *sm_best_step = step + 1;
            no_imp = 0;
          } else {
            ++no_imp;
            if (no_imp >= max_no_imp) *sm_stop = 1;
          }
        }
      }
      __syncthreads();

      int bv = *sm_best_v;
      if (bv < 0) break;
      int to = (int)sm_part[bv];
      int from = 1 - to;
      dev_cta_move_update(n, bv, from, to, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                          s01, sm_gain, nullptr);
      if (*sm_stop) break;
    }

    int bstep = *sm_best_step;
    int hlen = *sm_hist_len;
    for (int k = bstep + tid; k < hlen; k += kCtaThreads) {
      sm_part[(int)sm_hist[k]] ^= 1u;
    }
    __syncthreads();

    if (tid == 0) {
      *sm_w0 = best_w0;
      *sm_w1 = best_w1;
      *sm_cut = best_cut;
      if ((best_bal && !init_bal) || (best_bal == init_bal && best_cut < init_cut)) {
        zero_gain_passes = 0;
        *sm_stop = 0;
      } else if (bstep > 0 && zero_gain_passes < 1) {
        ++zero_gain_passes;
        *sm_stop = 0;
      } else {
        *sm_stop = 1;
      }
    }
    __syncthreads();
    if (*sm_stop) break;
  }
}

// ---------- Kernel 1: Multi-CTA GPU Spectral (Dipole + Fiedler) + Exact Diff-Array Sweep ----------

__global__ void k_batched_spectral_init(
    int n, int m, const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets, uint64_t base_seed,
    float* __restrict__ spec_x, int* __restrict__ spec_pins, unsigned int* __restrict__ bfs_seen) {
  __shared__ int16_t sm_ord[kMaxCoarseN];
  __shared__ uint32_t sm_vis[64];
  __shared__ uint32_t sm_cur[64];
  __shared__ uint32_t sm_nxt[64];
  __shared__ int sm_s0, sm_s1, sm_qlen;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  uint64_t sseed = base_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL);
  bool dipole = ((b & 1) == 0);
  float* out_x = spec_x + (size_t)b * (size_t)n;

  int bfs_words = (m + 31) >> 5;
  unsigned int* seen = bfs_seen + (size_t)b * (size_t)bfs_words;

  if (dipole) {
    int r0 = (int)(dev_mix64(b, sseed) % (uint64_t)n);
    int s0 = dev_cta_bfs_farthest(n, m, e_ptr, e_pins, v_ptr, v_nets, r0, sseed, sm_vis, sm_cur,
                                  sm_nxt, sm_ord, &sm_qlen, &sm_s0, seen);
    int s1 = dev_cta_bfs_farthest(n, m, e_ptr, e_pins, v_ptr, v_nets, s0,
                                  sseed ^ 0x55aa55aa55aa55aaULL, sm_vis, sm_cur, sm_nxt, sm_ord,
                                  &sm_qlen, &sm_s1, seen);
    if (tid == 0) {
      if (s1 == s0) s1 = (s0 + ((n / 2 > 1) ? (n / 2) : 1)) % n;
      sm_s0 = s0;
      sm_s1 = s1;
      spec_pins[b * 2] = s0;
      spec_pins[b * 2 + 1] = s1;
    }
    __syncthreads();
    int pin0 = sm_s0, pin1 = sm_s1;
    for (int v = tid; v < n; v += kCtaThreads) {
      out_x[v] = (v == pin0) ? -1.0f : ((v == pin1) ? 1.0f : 0.0f);
    }
  } else {
    if (tid == 0) {
      spec_pins[b * 2] = -1;
      spec_pins[b * 2 + 1] = -1;
    }
    for (int v = tid; v < n; v += kCtaThreads) {
      float u = (float)(dev_mix64(v, sseed) >> 40) * (1.0f / (float)(1U << 24));
      out_x[v] = u * 2.0f - 1.0f;
    }
  }
}

__device__ __forceinline__ void dev_cta_spectral_accum_range(
    int n, int n_small, const int* __restrict__ small_nets, int n_heavy,
    const int* __restrict__ heavy_nets, int start_blk, int stride_blk, int tid,
    const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const float* __restrict__ inv_sz_m1, const float* __restrict__ sm_x,
    int64_t* __restrict__ sm_num) {
  // Small nets (sz <= 16): 1 thread per net
  int base = start_blk * kCtaThreads + tid;
  int step = stride_blk * kCtaThreads;
  for (int idx = base; idx < n_small; idx += step) {
    int ni = small_nets[idx];
    float sc = inv_sz_m1[ni];
    if (sc <= 0.0f) continue;
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
    float sum = 0.0f;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u >= 0 && u < n) sum += sm_x[u];
    }
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u >= 0 && u < n) {
        int64_t q = (int64_t)llrintf((sc * (sum - sm_x[u])) * kSpecQ);
        atomicAdd(reinterpret_cast<unsigned long long*>(&sm_num[u]),
                  static_cast<unsigned long long>(q));
      }
    }
  }
  // Heavy nets (sz > 16): 1 warp per net
  if (n_heavy > 0) {
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = kCtaThreads >> 5;
    int base_w = start_blk * nwarps + wid;
    int step_w = stride_blk * nwarps;
    for (int idx = base_w; idx < n_heavy; idx += step_w) {
      int ni = heavy_nets[idx];
      float sc = inv_sz_m1[ni];
      if (sc <= 0.0f) continue;
      int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
      float lsum = 0.0f;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int u = e_pins[p];
        if (u >= 0 && u < n) lsum += sm_x[u];
      }
      for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
      float sum = __shfl_sync(0xffffffffu, lsum, 0);
      for (int64_t p = eb + lane; p < ee; p += 32) {
        int u = e_pins[p];
        if (u >= 0 && u < n) {
          int64_t q = (int64_t)llrintf((sc * (sum - sm_x[u])) * kSpecQ);
          atomicAdd(reinterpret_cast<unsigned long long*>(&sm_num[u]),
                    static_cast<unsigned long long>(q));
        }
      }
    }
  }
}

__device__ __forceinline__ void dev_cta_spectral_normalize(
    int n, int tid, bool dipole, const int* __restrict__ vw, float* __restrict__ sm_x,
    float* __restrict__ sm_r0, float* __restrict__ sm_r1) {
  if (dipole) return;
  float lsw = 0.0f, lswx = 0.0f;
  for (int v = tid; v < n; v += kCtaThreads) {
    float w = (float)dev_vw(vw, v);
    lsw += w;
    lswx += w * sm_x[v];
  }
  float tsw = dev_block_sum_f32(lsw, sm_r0);
  float tswx = dev_block_sum_f32(lswx, sm_r1);
  float mean = (tsw > 0.0f) ? (tswx / tsw) : 0.0f;
  float lssq = 0.0f;
  for (int v = tid; v < n; v += kCtaThreads) {
    float xv = sm_x[v] - mean;
    sm_x[v] = xv;
    lssq += xv * xv;
  }
  float tssq = dev_block_sum_f32(lssq, sm_r0);
  float inv = (tssq > 1e-20f) ? rsqrtf(tssq) : 1.0f;
  for (int v = tid; v < n; v += kCtaThreads) sm_x[v] *= inv;
  __syncthreads();
}

__global__ void k_batched_spectral_fused(int n, int n_small, const int* __restrict__ small_nets,
                                         int n_heavy, const int* __restrict__ heavy_nets,
                                         int sweeps, const int* __restrict__ vw,
                                         const int64_t* __restrict__ spec_den,
                                         const int* __restrict__ spec_pins,
                                         const int64_t* __restrict__ e_ptr,
                                         const int* __restrict__ e_pins,
                                         const float* __restrict__ inv_sz_m1,
                                         float* __restrict__ spec_x) {
  __shared__ float sm_x[kMaxCoarseN];
  __shared__ int64_t sm_num[kMaxCoarseN];
  __shared__ float sm_r0[kCtaThreads / 32];
  __shared__ float sm_r1[kCtaThreads / 32];

  int b = blockIdx.x;
  int tid = threadIdx.x;
  bool dipole = ((b & 1) == 0);
  int pin0 = spec_pins[b * 2];
  int pin1 = spec_pins[b * 2 + 1];
  float* x_buf = spec_x + (size_t)b * (size_t)n;

  for (int v = tid; v < n; v += kCtaThreads) sm_x[v] = x_buf[v];
  __syncthreads();

  for (int it = 0; it < sweeps; ++it) {
    for (int v = tid; v < n; v += kCtaThreads) sm_num[v] = 0LL;
    __syncthreads();

    dev_cta_spectral_accum_range(n, n_small, small_nets, n_heavy, heavy_nets, 0, 1, tid, e_ptr,
                                 e_pins, inv_sz_m1, sm_x, sm_num);
    __syncthreads();

    for (int v = tid; v < n; v += kCtaThreads) {
      float xv = sm_x[v];
      if (dipole && v == pin0) {
        xv = -1.0f;
      } else if (dipole && v == pin1) {
        xv = 1.0f;
      } else {
        float d = (float)spec_den[v];
        if (d > 0.0f) xv = 0.5f * xv + 0.5f * (((float)sm_num[v] * kInvSpecQ) / d);
      }
      sm_x[v] = xv;
    }
    __syncthreads();

    dev_cta_spectral_normalize(n, tid, dipole, vw, sm_x, sm_r0, sm_r1);
  }

  for (int v = tid; v < n; v += kCtaThreads) x_buf[v] = sm_x[v];
}

__global__ void k_batched_spectral_accum(int n, int n_small, const int* __restrict__ small_nets,
                                         int n_heavy, const int* __restrict__ heavy_nets,
                                         const int64_t* __restrict__ e_ptr,
                                         const int* __restrict__ e_pins,
                                         const float* __restrict__ inv_sz_m1,
                                         const float* __restrict__ spec_x,
                                         int64_t* __restrict__ spec_part_num) {
  __shared__ float sm_x[kMaxCoarseN];
  __shared__ int64_t sm_num[kMaxCoarseN];

  int g = blockIdx.x;
  int G = gridDim.x;
  int b = blockIdx.y;
  int tid = threadIdx.x;
  const float* in_x = spec_x + (size_t)b * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) {
    sm_x[v] = in_x[v];
    sm_num[v] = 0LL;
  }
  __syncthreads();

  dev_cta_spectral_accum_range(n, n_small, small_nets, n_heavy, heavy_nets, g, G, tid, e_ptr,
                               e_pins, inv_sz_m1, sm_x, sm_num);
  __syncthreads();

  int64_t* out_part = spec_part_num + ((size_t)b * (size_t)G + (size_t)g) * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) out_part[v] = sm_num[v];
}

__global__ void k_batched_spectral_step(int n, int G, const int* __restrict__ vw,
                                        const int64_t* __restrict__ spec_den,
                                        const int* __restrict__ spec_pins,
                                        const int64_t* __restrict__ spec_part_num,
                                        float* __restrict__ spec_x) {
  __shared__ float sm_x[kMaxCoarseN];
  __shared__ float sm_r0[kCtaThreads];
  __shared__ float sm_r1[kCtaThreads];

  int b = blockIdx.x;
  int tid = threadIdx.x;
  bool dipole = ((b & 1) == 0);
  int pin0 = spec_pins[b * 2];
  int pin1 = spec_pins[b * 2 + 1];
  float* x_buf = spec_x + (size_t)b * (size_t)n;
  const int64_t* p_base = spec_part_num + (size_t)b * (size_t)G * (size_t)n;

  for (int v = tid; v < n; v += kCtaThreads) {
    float xv = x_buf[v];
    if (dipole && v == pin0) {
      xv = -1.0f;
    } else if (dipole && v == pin1) {
      xv = 1.0f;
    } else {
      int64_t num_q = 0;
      for (int g = 0; g < G; ++g) num_q += p_base[(size_t)g * (size_t)n + (size_t)v];
      float d = (float)spec_den[v];
      if (d > 0.0f) xv = 0.5f * xv + 0.5f * (((float)num_q * kInvSpecQ) / d);
    }
    sm_x[v] = xv;
  }
  __syncthreads();

  dev_cta_spectral_normalize(n, tid, dipole, vw, sm_x, sm_r0, sm_r1);

  for (int v = tid; v < n; v += kCtaThreads) x_buf[v] = sm_x[v];
}

__global__ void k_batched_spectral_finish(int n, int m, int64_t tot_w, const int* __restrict__ vw,
                                          const int* __restrict__ e_w,
                                          const int64_t* __restrict__ e_ptr,
                                          const int* __restrict__ e_pins,
                                          const float* __restrict__ spec_x, double eps,
                                          uint8_t* __restrict__ block_parts,
                                          int64_t* __restrict__ opt_cut = nullptr,
                                          int64_t* __restrict__ opt_w0 = nullptr,
                                          int64_t* __restrict__ opt_w1 = nullptr) {
  __shared__ float sm_num[kMaxCoarseN];
  __shared__ int64_t sm_diff[kMaxCoarseN];
  __shared__ int16_t sm_ord[kMaxCoarseN];
  __shared__ int16_t sm_pos[kMaxCoarseN];
  __shared__ int sm_split;
  __shared__ int64_t sm_out_cut, sm_out_w0, sm_out_w1;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  const float* in_x = spec_x + (size_t)b * (size_t)n;

  // Bitonic sort vertices by spec_x[v] ascending (padded to power of 2 <= 2048)
  int P = 1;
  while (P < n) P <<= 1;
  for (int i = tid; i < P; i += kCtaThreads) {
    if (i < n) {
      sm_num[i] = in_x[i];
      sm_ord[i] = (int16_t)i;
    } else {
      sm_num[i] = FLT_MAX;
      sm_ord[i] = (int16_t)n;
    }
  }
  __syncthreads();

  for (int k = 2; k <= P; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < P; i += kCtaThreads) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool asc = ((i & k) == 0);
          float ki = sm_num[i], kj = sm_num[ixj];
          int16_t vi = sm_ord[i], vj = sm_ord[ixj];
          bool gt = (ki > kj) || (ki == kj && vi > vj);
          bool swap = asc ? gt : !gt;
          if (swap) {
            sm_num[i] = kj;
            sm_num[ixj] = ki;
            sm_ord[i] = vj;
            sm_ord[ixj] = vi;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < n; i += kCtaThreads) {
    sm_pos[(int)sm_ord[i]] = (int16_t)i;
    sm_diff[i] = 0;
  }
  __syncthreads();

  // Exact parallel O(tot_pins) difference-array all-prefix sweep cut
  for (int ni = tid; ni < m; ni += kCtaThreads) {
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) continue;
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
    int pmin = n, pmax = -1;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u < 0 || u >= n) continue;
      int pos = (int)sm_pos[u];
      if (pos < pmin) pmin = pos;
      if (pos > pmax) pmax = pos;
    }
    if (pmin < pmax) {
      sm_add_i64(&sm_diff[pmin], w);
      sm_add_i64(&sm_diff[pmax], -w);
    }
  }
  __syncthreads();

  if (tid == 0) {
    double cap = (1.0 + eps) * (double)tot_w / 2.0;
    int64_t w0 = 0, cut = 0;
    int best_idx = -1, closest_idx = 0;
    int64_t best_sw_cut = INT64_MAX, best_sw_imb = INT64_MAX;
    int64_t best_sw_w0 = 0, closest_w0 = 0, closest_cut = INT64_MAX;
    int64_t closest_imb = tot_w;
    for (int i = 0; i < n - 1; ++i) {
      int u = (int)sm_ord[i];
      w0 += (int64_t)dev_vw(vw, u);
      int64_t w1 = tot_w - w0;
      cut += sm_diff[i];
      int64_t imb = dev_abs64(w0 - w1);
      if (imb < closest_imb) {
        closest_imb = imb;
        closest_idx = i;
        closest_w0 = w0;
        closest_cut = cut;
      }
      if ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6) {
        if (best_idx < 0 || cut < best_sw_cut || (cut == best_sw_cut && imb < best_sw_imb)) {
          best_idx = i;
          best_sw_cut = cut;
          best_sw_imb = imb;
          best_sw_w0 = w0;
        }
      }
    }
    sm_split = (best_idx >= 0) ? best_idx : closest_idx;
    sm_out_cut = (best_idx >= 0) ? best_sw_cut : closest_cut;
    sm_out_w0 = (best_idx >= 0) ? best_sw_w0 : closest_w0;
    sm_out_w1 = tot_w - sm_out_w0;
  }
  __syncthreads();

  int split_idx = sm_split;
  uint8_t* out_p = block_parts + (size_t)b * (size_t)n;
  for (int i = tid; i < n; i += kCtaThreads) {
    out_p[(int)sm_ord[i]] = (i <= split_idx) ? 0u : 1u;
  }
  if (tid == 0) {
    if (opt_cut) opt_cut[b] = sm_out_cut;
    if (opt_w0) opt_w0[b] = sm_out_w0;
    if (opt_w1) opt_w1[b] = sm_out_w1;
  }
}

// ---------- GPU FRESHPart-Lite Kernels (Bipartite Laplacian + Geo & Search Feedback) ----------

__global__ void k_fresh_init_ew(int m, const int* __restrict__ e_w, float* __restrict__ ew_eff) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni < m) ew_eff[ni] = (float)e_w[ni];
}

// Deterministic zero-atomic bipartite vertex degree: d_v(v) = sum_{e∋v} w_eff(e) / |e|
__global__ void k_fresh_bipartite_dv(int n, int m, const int64_t* __restrict__ v_ptr,
                                     const int* __restrict__ v_nets,
                                     const int64_t* __restrict__ e_ptr,
                                     const float* __restrict__ ew_eff, float* __restrict__ sqrt_dv,
                                     float* __restrict__ inv_sqrt_dv) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= n) return;
  int v = warp_id;
  int64_t vb = v_ptr[v], ve = v_ptr[v + 1];
  double acc = 0.0;
  for (int64_t vi = vb + lane; vi < ve; vi += 32) {
    int ni = v_nets[vi];
    if (ni < 0 || ni >= m) continue;
    float w = ew_eff[ni];
    if (w <= 0.0f) continue;
    int64_t sz = e_ptr[ni + 1] - e_ptr[ni];
    if (sz >= 2) acc += (double)w / (double)sz;
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {
    float dv = (acc > 1e-12) ? (float)acc : 1e-12f;
    sqrt_dv[v] = sqrtf(dv);
    inv_sqrt_dv[v] = rsqrtf(dv);
  }
}

__global__ void k_fresh_init_Y(int n, uint64_t seed, float* __restrict__ Y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = n * kFreshDim;
  if (idx >= tot) return;
  int col = idx / n;
  int v = idx % n;
  uint64_t h = dev_mix64(v * 37 + col * 1009, seed);
  float u = (float)(h >> 40) * (1.0f / (float)(1U << 24));
  Y[idx] = u * 2.0f - 1.0f;
}

// Pre-scale and transpose Y[c][v] -> Y_sc[v][c] = inv_sqrt_dv[v] * Y[c][v] for contiguous loads.
__global__ void k_fresh_pack_y_scaled(int n, const float* __restrict__ inv_sqrt_dv,
                                      const float* __restrict__ Y, float* __restrict__ Y_sc) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  float isd = inv_sqrt_dv[v];
  float* dst = Y_sc + (size_t)v * kFreshDim;
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) dst[c] = isd * Y[(size_t)c * (size_t)n + (size_t)v];
}

// Step 1a (small nets, sz <= 16): 1 thread per net
__global__ void k_fresh_bipartite_step_e_small(int n, int n_small,
                                               const int* __restrict__ small_nets,
                                               const int64_t* __restrict__ e_ptr,
                                               const int* __restrict__ e_pins,
                                               const float* __restrict__ ew_eff,
                                               const float* __restrict__ Y_sc,
                                               float* __restrict__ z_net) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_small) return;
  int ni = small_nets[idx];
  float w = ew_eff[ni];
  int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
  int64_t sz = ee - eb;
  float* out = z_net + (size_t)ni * kFreshDim;
  if (w <= 0.0f || sz < 2) {
#pragma unroll
    for (int c = 0; c < kFreshDim; ++c) out[c] = 0.0f;
    return;
  }
  float acc[kFreshDim];
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) acc[c] = 0.0f;
  for (int64_t p = eb; p < ee; ++p) {
    int v = e_pins[p];
    if (v < 0 || v >= n) continue;
    const float* yv = Y_sc + (size_t)v * kFreshDim;
#pragma unroll
    for (int c = 0; c < kFreshDim; ++c) acc[c] += yv[c];
  }
  float sc = w / ((float)sz * (float)sz);
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) out[c] = acc[c] * sc;
}

// Step 1b (heavy nets, sz > 16): 1 warp per net
__global__ void k_fresh_bipartite_step_e_heavy(int n, int n_heavy,
                                               const int* __restrict__ heavy_nets,
                                               const int64_t* __restrict__ e_ptr,
                                               const int* __restrict__ e_pins,
                                               const float* __restrict__ ew_eff,
                                               const float* __restrict__ Y_sc,
                                               float* __restrict__ z_net) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= n_heavy) return;
  int ni = heavy_nets[warp_id];
  float w = ew_eff[ni];
  int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
  int64_t sz = ee - eb;
  float* out = z_net + (size_t)ni * kFreshDim;
  if (w <= 0.0f || sz < 2) {
    if (lane < kFreshDim) out[lane] = 0.0f;
    return;
  }
  float acc[kFreshDim];
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) acc[c] = 0.0f;
  for (int64_t p = eb + lane; p < ee; p += 32) {
    int v = e_pins[p];
    if (v < 0 || v >= n) continue;
    const float* yv = Y_sc + (size_t)v * kFreshDim;
#pragma unroll
    for (int c = 0; c < kFreshDim; ++c) acc[c] += yv[c];
  }
  float sc = w / ((float)sz * (float)sz);
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) {
    float val = acc[c];
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) out[c] = val * sc;
  }
}

// Step 2 of B*B^T: Z[c][v] = sum_{ni∋v} z_net[ni][c] (1 warp per vertex, zero atomics, deterministic)
__global__ void k_fresh_bipartite_step_v(int n, int m, const int64_t* __restrict__ v_ptr,
                                         const int* __restrict__ v_nets,
                                         const float* __restrict__ z_net,
                                         float* __restrict__ Z) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= n) return;
  int v = warp_id;
  int64_t vb = v_ptr[v], ve = v_ptr[v + 1];
  float acc[kFreshDim];
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) acc[c] = 0.0f;
  for (int64_t vi = vb + lane; vi < ve; vi += 32) {
    int ni = v_nets[vi];
    if (ni < 0 || ni >= m) continue;
    const float* zn = z_net + (size_t)ni * kFreshDim;
#pragma unroll
    for (int c = 0; c < kFreshDim; ++c) acc[c] += zn[c];
  }
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) {
    float val = acc[c];
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) Z[(size_t)c * (size_t)n + (size_t)v] = val;
  }
}

// Step 2 (dense coarse graphs): 1 block (256 threads) per vertex
__global__ void k_fresh_bipartite_step_v_block(int n, int m, const int64_t* __restrict__ v_ptr,
                                               const int* __restrict__ v_nets,
                                               const float* __restrict__ z_net,
                                               float* __restrict__ Z) {
  __shared__ float sm_w[kCtaThreads / 32][kFreshDim];
  int v = blockIdx.x;
  if (v >= n) return;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int64_t vb = v_ptr[v], ve = v_ptr[v + 1];
  float acc[kFreshDim];
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) acc[c] = 0.0f;
  for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
    int ni = v_nets[vi];
    if (ni < 0 || ni >= m) continue;
    const float* zn = z_net + (size_t)ni * kFreshDim;
#pragma unroll
    for (int c = 0; c < kFreshDim; ++c) acc[c] += zn[c];
  }
#pragma unroll
  for (int c = 0; c < kFreshDim; ++c) {
    float val = acc[c];
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) sm_w[wid][c] = val;
  }
  __syncthreads();
  if (wid == 0 && lane < kFreshDim) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kCtaThreads / 32; ++w) s += sm_w[w][lane];
    Z[(size_t)lane * (size_t)n + (size_t)v] = s;
  }
}

// Lazy step Y <- 0.5*Y + 0.5*D_v^{-1/2}*Z, project out y_0 = sqrt_dv, Modified Gram-Schmidt
__global__ void k_fresh_ortho_step(int n, bool do_mix, const float* __restrict__ sqrt_dv,
                                   const float* __restrict__ inv_sqrt_dv,
                                   const float* __restrict__ Z, float* __restrict__ Y) {
  __shared__ double sm_r0[kCtaThreads / 32];
  int tid = threadIdx.x;

  // Compute ||y_0||^2
  double lnorm0 = 0.0;
  for (int v = tid; v < n; v += kCtaThreads) {
    double s = (double)sqrt_dv[v];
    lnorm0 += s * s;
  }
  double norm0 = dev_block_sum_f64(lnorm0, sm_r0);
  double inv_norm0 = (norm0 > 1e-20) ? (1.0 / norm0) : 0.0;

  for (int c = 0; c < kFreshDim; ++c) {
    float* yc = Y + (size_t)c * (size_t)n;
    if (do_mix) {
      const float* zc = Z + (size_t)c * (size_t)n;
      for (int v = tid; v < n; v += kCtaThreads) {
        yc[v] = 0.5f * yc[v] + 0.5f * inv_sqrt_dv[v] * zc[v];
      }
      __syncthreads();
    }

    // Orthogonalize against y_0 = sqrt_dv
    double ldot = 0.0;
    for (int v = tid; v < n; v += kCtaThreads) ldot += (double)yc[v] * (double)sqrt_dv[v];
    float coeff0 = (float)(dev_block_sum_f64(ldot, sm_r0) * inv_norm0);
    for (int v = tid; v < n; v += kCtaThreads) yc[v] -= coeff0 * sqrt_dv[v];
    __syncthreads();

    // Modified Gram-Schmidt against previous columns 0..c-1
    for (int j = 0; j < c; ++j) {
      const float* yj = Y + (size_t)j * (size_t)n;
      double ld = 0.0;
      for (int v = tid; v < n; v += kCtaThreads) ld += (double)yc[v] * (double)yj[v];
      float cj = (float)dev_block_sum_f64(ld, sm_r0);
      for (int v = tid; v < n; v += kCtaThreads) yc[v] -= cj * yj[v];
      __syncthreads();
    }

    // Normalize yc to unit L2 norm
    double lsq = 0.0;
    for (int v = tid; v < n; v += kCtaThreads) {
      double val = (double)yc[v];
      lsq += val * val;
    }
    double tsq = dev_block_sum_f64(lsq, sm_r0);
    float inv_n = (tsq > 1e-20) ? (float)(1.0 / sqrt(tsq)) : 0.0f;
    for (int v = tid; v < n; v += kCtaThreads) yc[v] *= inv_n;
    __syncthreads();
  }
}

// Convert Y[c][v] -> vertex embedding X[v][c] = inv_sqrt_dv[v] * Y[c][v]
__global__ void k_fresh_finalize_emb(int n, const float* __restrict__ inv_sqrt_dv,
                                     const float* __restrict__ Y, float* __restrict__ X) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n) return;
  float isd = inv_sqrt_dv[v];
  for (int c = 0; c < kFreshDim; ++c) {
    X[(size_t)v * kFreshDim + c] = isd * Y[(size_t)c * (size_t)n + (size_t)v];
  }
}

// Deterministic Spherical K-Means (K_r = 8) on unit-normalized vertex embeddings X[n][8]
__global__ void k_fresh_spherical_kmeans(int n, uint64_t seed, const float* __restrict__ X,
                                         float* __restrict__ xhat_buf,
                                         uint8_t* __restrict__ ray_out,
                                         float* __restrict__ centers_out) {
  __shared__ float sm_cent[kFreshRays][kFreshDim];
  __shared__ float sm_best_sim[kMaxCoarseN];
  __shared__ uint8_t sm_ray[kMaxCoarseN];
  __shared__ float sm_rf[kCtaThreads / 32];
  __shared__ int sm_ri[kCtaThreads / 32];
  __shared__ double sm_sum[kCtaThreads / 32][kFreshDim];

  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int Kr = (n < kFreshRays) ? n : kFreshRays;

  for (int v = tid; v < n; v += kCtaThreads) {
    float sq = 0.0f;
    float tmp[kFreshDim];
    for (int c = 0; c < kFreshDim; ++c) {
      float val = X[(size_t)v * kFreshDim + c];
      tmp[c] = val;
      sq += val * val;
    }
    float inv = (sq > 1e-20f) ? rsqrtf(sq) : 0.0f;
    float* dst = xhat_buf + (size_t)v * kFreshDim;
    for (int c = 0; c < kFreshDim; ++c) dst[c] = tmp[c] * inv;
    sm_best_sim[v] = -2.0f;
    sm_ray[v] = 0u;
  }
  __syncthreads();

  // Deterministic farthest-cosine center initialization
  int c0 = (int)(dev_mix64(0, seed) % (uint64_t)n);
  if (tid < kFreshDim) sm_cent[0][tid] = xhat_buf[(size_t)c0 * kFreshDim + tid];
  __syncthreads();

  for (int r = 1; r < Kr; ++r) {
    float min_s = 2.0f;
    int far_v = -1;
    for (int v = tid; v < n; v += kCtaThreads) {
      float dot = 0.0f;
      const float* xv = xhat_buf + (size_t)v * kFreshDim;
      for (int c = 0; c < kFreshDim; ++c) dot += xv[c] * sm_cent[r - 1][c];
      if (dot > sm_best_sim[v]) sm_best_sim[v] = dot;
      if (far_v < 0 || sm_best_sim[v] < min_s || (sm_best_sim[v] == min_s && v < far_v)) {
        min_s = sm_best_sim[v];
        far_v = v;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float os = __shfl_down_sync(0xffffffffu, min_s, off);
      int ov = __shfl_down_sync(0xffffffffu, far_v, off);
      if (ov >= 0 && (far_v < 0 || os < min_s || (os == min_s && ov < far_v))) {
        min_s = os;
        far_v = ov;
      }
    }
    if (lane == 0) {
      sm_rf[wid] = min_s;
      sm_ri[wid] = far_v;
    }
    __syncthreads();
    if (wid == 0) {
      constexpr int kW = kCtaThreads >> 5;
      float ws = (lane < kW) ? sm_rf[lane] : 2.0f;
      int wv = (lane < kW) ? sm_ri[lane] : -1;
      for (int off = kW >> 1; off > 0; off >>= 1) {
        float os = __shfl_down_sync(0xffffffffu, ws, off);
        int ov = __shfl_down_sync(0xffffffffu, wv, off);
        if (ov >= 0 && (wv < 0 || os < ws || (os == ws && ov < wv))) {
          ws = os;
          wv = ov;
        }
      }
      if (lane == 0) sm_ri[0] = wv;
    }
    __syncthreads();
    int pick = (sm_ri[0] >= 0) ? sm_ri[0] : (r % n);
    if (tid < kFreshDim) sm_cent[r][tid] = xhat_buf[(size_t)pick * kFreshDim + tid];
    __syncthreads();
  }

  // 12 deterministic Spherical K-Means iterations
  for (int it = 0; it < 12; ++it) {
    for (int v = tid; v < n; v += kCtaThreads) {
      int br = 0;
      float bs = -2.0f;
      const float* xv = xhat_buf + (size_t)v * kFreshDim;
      for (int r = 0; r < Kr; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < kFreshDim; ++c) dot += xv[c] * sm_cent[r][c];
        if (dot > bs) {
          bs = dot;
          br = r;
        }
      }
      sm_ray[v] = (uint8_t)br;
    }
    __syncthreads();

    for (int r = 0; r < Kr; ++r) {
      double acc[kFreshDim];
#pragma unroll
      for (int c = 0; c < kFreshDim; ++c) acc[c] = 0.0;
      for (int v = tid; v < n; v += kCtaThreads) {
        if ((int)sm_ray[v] == r) {
          const float* xv = xhat_buf + (size_t)v * kFreshDim;
#pragma unroll
          for (int c = 0; c < kFreshDim; ++c) acc[c] += (double)xv[c];
        }
      }
#pragma unroll
      for (int c = 0; c < kFreshDim; ++c) {
        double val = acc[c];
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
        if (lane == 0) sm_sum[wid][c] = val;
      }
      __syncthreads();
      if (tid == 0) {
        double cvec[kFreshDim];
        double sq = 0.0;
        constexpr int kW = kCtaThreads >> 5;
#pragma unroll
        for (int c = 0; c < kFreshDim; ++c) {
          double s = 0.0;
#pragma unroll
          for (int w = 0; w < kW; ++w) s += sm_sum[w][c];
          cvec[c] = s;
          sq += s * s;
        }
        if (sq > 1e-20) {
          double inv = 1.0 / sqrt(sq);
#pragma unroll
          for (int c = 0; c < kFreshDim; ++c) sm_cent[r][c] = (float)(cvec[c] * inv);
        }
      }
      __syncthreads();
    }
  }

  for (int v = tid; v < n; v += kCtaThreads) ray_out[v] = sm_ray[v];
  for (int i = tid; i < kFreshRays * kFreshDim; i += kCtaThreads) {
    int r = i / kFreshDim;
    int c = i % kFreshDim;
    centers_out[i] = (r < Kr) ? sm_cent[r][c] : ((c == (r % kFreshDim)) ? 1.0f : 0.0f);
  }
}

// Geometry Feedback (Section 4.1): w_g(e) = b(e) * R(e)^{-1}, b(e) = 1.2 if R(e)==1 else 1.0
__global__ void k_fresh_geo_weights(int n, int m, const int* __restrict__ e_w,
                                    const int64_t* __restrict__ e_ptr,
                                    const int* __restrict__ e_pins,
                                    const uint8_t* __restrict__ ray,
                                    uint8_t* __restrict__ net_ray_span,
                                    float* __restrict__ raw_wg) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= m) return;
  if (e_w[ni] <= 0) {
    net_ray_span[ni] = 0u;
    raw_wg[ni] = 0.0f;
    return;
  }
  int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
  uint32_t mask = 0u;
  for (int64_t p = eb; p < ee; ++p) {
    int u = e_pins[p];
    if (u >= 0 && u < n) mask |= (1u << (ray[u] & 31u));
  }
  int R = __popc(mask);
  if (R < 1) R = 1;
  net_ray_span[ni] = (uint8_t)R;
  raw_wg[ni] = (R == 1) ? 1.2f : (1.0f / (float)R);
}

__global__ void k_fresh_sum_positive(int m, const float* __restrict__ arr,
                                     double* __restrict__ sum_out, int* __restrict__ cnt_out) {
  __shared__ double sm_s[kCtaThreads];
  __shared__ int sm_c[kCtaThreads];
  int tid = threadIdx.x;
  double ls = 0.0;
  int lc = 0;
  for (int i = blockIdx.x * blockDim.x + tid; i < m; i += gridDim.x * blockDim.x) {
    float v = arr[i];
    if (v > 0.0f) {
      ls += (double)v;
      ++lc;
    }
  }
  sm_s[tid] = ls;
  sm_c[tid] = lc;
  __syncthreads();
  for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sm_s[tid] += sm_s[tid + s];
      sm_c[tid] += sm_c[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    sum_out[blockIdx.x] = sm_s[0];
    cnt_out[blockIdx.x] = sm_c[0];
  }
}

__global__ void k_fresh_apply_norm_weights(int m, int n_blocks, const double* __restrict__ part_sum,
                                           const int* __restrict__ part_cnt,
                                           const int* __restrict__ e_w,
                                           const float* __restrict__ raw_w,
                                           float* __restrict__ ew_out) {
  __shared__ float sm_inv_mean;
  if (threadIdx.x == 0) {
    double s = 0.0;
    int c = 0;
    for (int i = 0; i < n_blocks; ++i) {
      s += part_sum[i];
      c += part_cnt[i];
    }
    double mean = (c > 0 && s > 1e-12) ? (s / (double)c) : 1.0;
    sm_inv_mean = (float)(1.0 / mean);
  }
  __syncthreads();
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni < m) {
    ew_out[ni] = (float)e_w[ni] * raw_w[ni] * sm_inv_mean;
  }
}

// Generate 32 deterministic projection 1D coordinates from X[n][8] + ray centers[8][8]
__global__ void k_fresh_make_projs(int n, int n_projs, int offset_p, uint64_t seed,
                                   const float* __restrict__ X,
                                   const float* __restrict__ centers,
                                   float* __restrict__ proj_x_out) {
  int p = blockIdx.x;
  int tid = threadIdx.x;
  if (p >= n_projs) return;

  __shared__ float sm_dir[kFreshDim];
  if (tid == 0) {
    if (p < kFreshDim) {
      // Pure eigenvector axes
      for (int c = 0; c < kFreshDim; ++c) sm_dir[c] = (c == p) ? 1.0f : 0.0f;
    } else if (p < kFreshDim + kFreshRays && centers != nullptr) {
      // Discovered spherical ray center directions
      int r = p - kFreshDim;
      for (int c = 0; c < kFreshDim; ++c) sm_dir[c] = centers[r * kFreshDim + c];
    } else {
      // Multi-resolution random unit projections (half in 4D subspace, half in full 8D)
      int active_d = ((p & 1) == 0) ? 4 : kFreshDim;
      float sq = 0.0f;
      for (int c = 0; c < kFreshDim; ++c) {
        float val = 0.0f;
        if (c < active_d) {
          uint64_t h = dev_mix64(p * 97 + c * 131, seed);
          val = (float)(h >> 40) * (1.0f / (float)(1U << 24)) * 2.0f - 1.0f;
        }
        sm_dir[c] = val;
        sq += val * val;
      }
      float inv = (sq > 1e-20f) ? rsqrtf(sq) : 1.0f;
      for (int c = 0; c < kFreshDim; ++c) sm_dir[c] *= inv;
    }
  }
  __syncthreads();

  float* out = proj_x_out + (size_t)(offset_p + p) * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) {
    float dot = 0.0f;
    const float* xv = X + (size_t)v * kFreshDim;
    for (int c = 0; c < kFreshDim; ++c) dot += xv[c] * sm_dir[c];
    out[v] = dot;
  }
}

// Copy top K_sel projections into block_parts[dst_off .. dst_off + K_sel)
__global__ void k_copy_selected_parts(int n, int K_sel, int dst_off,
                                      const int* __restrict__ sel_idx,
                                      const uint8_t* __restrict__ src_parts,
                                      uint8_t* __restrict__ dst_parts) {
  int k = blockIdx.x;
  int tid = threadIdx.x;
  if (k >= K_sel) return;
  int src_b = sel_idx[k];
  const uint8_t* sp = src_parts + (size_t)src_b * (size_t)n;
  uint8_t* dp = dst_parts + (size_t)(dst_off + k) * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) dp[v] = sp[v];
}

// Select up to max_div diverse top partitions from B candidates (parallel Hamming distance)
__global__ void k_fresh_select_diverse(int n, int B, int max_div, int64_t tot_w, double eps,
                                       const uint8_t* __restrict__ parts,
                                       const int64_t* __restrict__ cuts,
                                       const int64_t* __restrict__ w0s,
                                       const int64_t* __restrict__ w1s,
                                       int* __restrict__ out_idx, int* __restrict__ out_cnt) {
  __shared__ int sm_order[256];
  __shared__ int sm_sel[16];
  __shared__ int64_t sm_red[kCtaThreads / 32];
  __shared__ int sm_sel_cnt;
  int tid = threadIdx.x;
  int Bc = (B < 256) ? B : 256;
  if (tid == 0) {
    double cap = (1.0 + eps) * (double)tot_w / 2.0;
    for (int i = 0; i < Bc; ++i) sm_order[i] = i;
    for (int i = 1; i < Bc; ++i) {
      int key = sm_order[i];
      bool kb = ((double)w0s[key] <= cap + 1e-6 && (double)w1s[key] <= cap + 1e-6);
      int64_t kc = cuts[key], ki = dev_abs64(w0s[key] - w1s[key]);
      int j = i - 1;
      while (j >= 0) {
        int cur = sm_order[j];
        bool cb = ((double)w0s[cur] <= cap + 1e-6 && (double)w1s[cur] <= cap + 1e-6);
        int64_t cc = cuts[cur], ci = dev_abs64(w0s[cur] - w1s[cur]);
        if (is_better_part(kb, kc, ki, cb, cc, ci)) {
          sm_order[j + 1] = cur;
          --j;
        } else {
          break;
        }
      }
      sm_order[j + 1] = key;
    }
    sm_sel_cnt = 0;
  }
  __syncthreads();

  int min_ham = n / 50;
  if (min_ham < 1) min_ham = 1;
  int lim = (max_div < 16) ? max_div : 16;
  for (int i = 0; i < Bc; ++i) {
    int cur_sel = sm_sel_cnt;
    if (cur_sel >= lim) break;
    int b = sm_order[i];
    const uint8_t* pb = parts + (size_t)b * (size_t)n;
    bool ok = true;
    for (int s = 0; s < cur_sel; ++s) {
      const uint8_t* ps = parts + (size_t)sm_sel[s] * (size_t)n;
      int64_t ldiff = 0;
      for (int v = tid; v < n; v += kCtaThreads) ldiff += (pb[v] != ps[v]) ? 1 : 0;
      int diff = (int)dev_block_sum_i64(ldiff, sm_red);
      int hdist = (diff < n - diff) ? diff : (n - diff);
      if (hdist < min_ham) {
        ok = false;
        break;
      }
    }
    if (tid == 0 && ok) {
      sm_sel[cur_sel] = b;
      out_idx[cur_sel] = b;
      sm_sel_cnt = cur_sel + 1;
    }
    __syncthreads();
  }
  if (tid == 0) {
    int sel = sm_sel_cnt;
    if (sel == 0 && Bc > 0) {
      out_idx[0] = sm_order[0];
      sel = 1;
    }
    *out_cnt = sel;
  }
}

// Search Feedback (Section 4.2): cut frequency f(e) + ray span R(e) -> w_s(e)
__global__ void k_fresh_search_weights(int n, int m, const int* __restrict__ e_w,
                                       const int64_t* __restrict__ e_ptr,
                                       const int* __restrict__ e_pins,
                                       const uint8_t* __restrict__ net_ray_span,
                                       const uint8_t* __restrict__ parts,
                                       const int* __restrict__ div_idx,
                                       const int* __restrict__ div_cnt_ptr,
                                       float* __restrict__ raw_ws) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= m) return;
  if (e_w[ni] <= 0) {
    raw_ws[ni] = 0.0f;
    return;
  }
  int m_div = *div_cnt_ptr;
  if (m_div <= 0) {
    raw_ws[ni] = 1.0f;
    return;
  }
  int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
  int cut_cnt = 0;
  for (int s = 0; s < m_div; ++s) {
    const uint8_t* ps = parts + (size_t)div_idx[s] * (size_t)n;
    uint8_t has0 = 0u, has1 = 0u;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u >= 0 && u < n) {
        if (ps[u] == 0u)
          has0 = 1u;
        else
          has1 = 1u;
        if (has0 && has1) break;
      }
    }
    if (has0 && has1) ++cut_cnt;
  }
  float f = (float)cut_cnt / (float)m_div;
  int R = (int)net_ray_span[ni];
  float ws = 1.0f;
  if (f >= 0.5f && R < 3) {
    ws = 1.0f;  // compact frequently cut net: keep neutral
  } else {
    ws = expf(-4.0f * (f - 0.5f));
    if (ws < 0.2f) ws = 0.2f;
    if (ws > 5.0f) ws = 5.0f;
  }
  raw_ws[ni] = ws;
}

bool compute_bipartite_embedding_gpu(cudaStream_t st, int n, int m, int64_t tot_pins, int n_small,
                                     const int* d_small_nets, int n_heavy, const int* d_heavy_nets,
                                     int iters, uint64_t seed, const int64_t* e_ptr,
                                     const int* e_pins, const int64_t* v_ptr, const int* v_nets,
                                     const float* ew_eff, float* d_X_out) {
  ScratchBuf<float> d_sqrt_dv, d_inv_sqrt_dv, d_Y, d_Y_sc, d_Z, d_z_net;
  if (!d_sqrt_dv.ensure((size_t)n, st) || !d_inv_sqrt_dv.ensure((size_t)n, st) ||
      !d_Y.ensure((size_t)n * kFreshDim, st) || !d_Y_sc.ensure((size_t)n * kFreshDim, st) ||
      !d_Z.ensure((size_t)n * kFreshDim, st) ||
      !d_z_net.ensure((size_t)std::max(1, m) * kFreshDim, st)) {
    return false;
  }
  if (m > 0 && (n_small + n_heavy < m)) {
    if (cudaMemsetAsync(d_z_net.ptr, 0, (size_t)m * kFreshDim * sizeof(float), st) != cudaSuccess) {
      return false;
    }
  }

  int warps_per_blk = kBlockSize / 32;
  int nblk_v = (n + warps_per_blk - 1) / warps_per_blk;
  int nblk_heavy = (n_heavy + warps_per_blk - 1) / warps_per_blk;
  bool use_block_v = (n > 0 && (tot_pins / n) > 1024);
  k_fresh_bipartite_dv<<<nblk_v, kBlockSize, 0, st>>>(n, m, v_ptr, v_nets, e_ptr, ew_eff,
                                                      d_sqrt_dv.ptr, d_inv_sqrt_dv.ptr);
  k_fresh_init_Y<<<grid_for((int64_t)n * kFreshDim), kBlockSize, 0, st>>>(n, seed, d_Y.ptr);
  k_fresh_ortho_step<<<1, kCtaThreads, 0, st>>>(n, false, d_sqrt_dv.ptr, d_inv_sqrt_dv.ptr,
                                                d_Z.ptr, d_Y.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  for (int it = 0; it < iters; ++it) {
    k_fresh_pack_y_scaled<<<grid_for(n), kBlockSize, 0, st>>>(n, d_inv_sqrt_dv.ptr, d_Y.ptr,
                                                              d_Y_sc.ptr);
    if (n_small > 0) {
      k_fresh_bipartite_step_e_small<<<grid_for(n_small), kBlockSize, 0, st>>>(
          n, n_small, d_small_nets, e_ptr, e_pins, ew_eff, d_Y_sc.ptr, d_z_net.ptr);
    }
    if (n_heavy > 0) {
      k_fresh_bipartite_step_e_heavy<<<nblk_heavy, kBlockSize, 0, st>>>(
          n, n_heavy, d_heavy_nets, e_ptr, e_pins, ew_eff, d_Y_sc.ptr, d_z_net.ptr);
    }
    if (use_block_v) {
      k_fresh_bipartite_step_v_block<<<n, kCtaThreads, 0, st>>>(n, m, v_ptr, v_nets, d_z_net.ptr,
                                                                d_Z.ptr);
    } else {
      k_fresh_bipartite_step_v<<<nblk_v, kBlockSize, 0, st>>>(n, m, v_ptr, v_nets, d_z_net.ptr,
                                                              d_Z.ptr);
    }
    k_fresh_ortho_step<<<1, kCtaThreads, 0, st>>>(n, true, d_sqrt_dv.ptr, d_inv_sqrt_dv.ptr,
                                                  d_Z.ptr, d_Y.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  k_fresh_finalize_emb<<<grid_for(n), kBlockSize, 0, st>>>(n, d_inv_sqrt_dv.ptr, d_Y.ptr, d_X_out);
  return cudaGetLastError() == cudaSuccess;
}

bool normalize_and_apply_weights_gpu(cudaStream_t st, int m, const int* d_ew,
                                     const float* d_raw_w, float* d_ew_out) {
  int n_red_blk = std::min(64, std::max(1, grid_for(m)));
  ScratchBuf<double> d_psum;
  ScratchBuf<int> d_pcnt;
  if (!d_psum.ensure((size_t)n_red_blk, st) || !d_pcnt.ensure((size_t)n_red_blk, st)) return false;
  k_fresh_sum_positive<<<n_red_blk, kCtaThreads, 0, st>>>(m, d_raw_w, d_psum.ptr, d_pcnt.ptr);
  k_fresh_apply_norm_weights<<<grid_for(m), kBlockSize, 0, st>>>(m, n_red_blk, d_psum.ptr,
                                                                 d_pcnt.ptr, d_ew, d_raw_w,
                                                                 d_ew_out);
  return cudaGetLastError() == cudaSuccess;
}

// ---------- Kernel 2: Batched GPU GGGP + Exact Sequential 2-Way FM ----------

__global__ void k_batched_coarsest_solve(
    int n, int m, int K_spec, int B_base, int fm_passes_gggp, int64_t tot_w, int64_t tot_pins,
    const int* __restrict__ vw, const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const double* __restrict__ w_pow4,
    const double* __restrict__ inv_w_pow4, double eps, uint64_t base_seed, uint64_t fresh_seed,
    unsigned int* __restrict__ bfs_seen, uint32_t* __restrict__ d_s01,
    int64_t* __restrict__ d_conn_w, uint8_t* __restrict__ block_parts,
    int64_t* __restrict__ block_cut, int64_t* __restrict__ block_w0,
    int64_t* __restrict__ block_w1) {
  __shared__ uint8_t sm_part[kMaxCoarseN];
  __shared__ uint8_t sm_locked[kMaxCoarseN];
  __shared__ int16_t sm_hist[kMaxCoarseN];
  __shared__ int64_t sm_gain[kMaxCoarseN];
  __shared__ uint32_t sm_vis[64];
  __shared__ uint32_t sm_cur[64];
  __shared__ uint32_t sm_nxt[64];
  __shared__ int sm_rv[kCtaThreads / 32];
  __shared__ int64_t sm_rg[kCtaThreads / 32];
  __shared__ int64_t sm_rd[kCtaThreads / 32];
  __shared__ uint64_t sm_rt[kCtaThreads / 32];
  __shared__ uint8_t sm_rf[kCtaThreads / 32];
  __shared__ double sm_rs[kCtaThreads / 32];
  __shared__ int64_t sm_w0, sm_w1, sm_cut;
  __shared__ int sm_best_v, sm_qlen, sm_stop, sm_best_step, sm_hist_len;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  uint32_t* s01 = d_s01 + (size_t)b * (size_t)((m > 0) ? m : 1);
  uint8_t* b_part = block_parts + (size_t)b * (size_t)n;

  bool is_preinit = (b < K_spec || b >= B_base);
  uint64_t bseed = (b < B_base)
                       ? (base_seed ^ ((uint64_t)(b + 101) * 0xbf58476d1ce4e5b9ULL))
                       : (fresh_seed ^ ((uint64_t)(b - B_base + 101) * 0xbf58476d1ce4e5b9ULL));

  if (is_preinit) {
    for (int v = tid; v < n; v += kCtaThreads) sm_part[v] = b_part[v];
    __syncthreads();
  } else {
    int64_t* conn_w = d_conn_w + (size_t)b * (size_t)n;
    int gi = b - K_spec;
    int r0 = (int)(dev_mix64(gi, bseed) % (uint64_t)n);
    int start_v = r0;
    if ((gi & 1) == 0) {
      int bfs_words = (m + 31) >> 5;
      unsigned int* seen = (bfs_seen && bfs_words > 0)
                               ? (bfs_seen + (size_t)b * (size_t)bfs_words)
                               : nullptr;
      start_v = dev_cta_bfs_farthest(n, m, e_ptr, e_pins, v_ptr, v_nets, r0, bseed, sm_vis, sm_cur,
                                     sm_nxt, sm_hist, &sm_qlen, &sm_best_v, seen);
    }
    int variant = ((gi % 3) == 2) ? 1 : 0;

    for (int v = tid; v < n; v += kCtaThreads) {
      sm_part[v] = (v == start_v) ? 0u : 1u;
      sm_locked[v] = 0u;
      conn_w[v] = 0;
    }
    __syncthreads();

    dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s01, sm_gain, sm_rg, sm_rd, &sm_w0,
                          &sm_w1, &sm_cut);

    // Initialize conn_w from start_v's incident nets
    int64_t vb = v_ptr[start_v], ve = v_ptr[start_v + 1];
    for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
      int ni = v_nets[vi];
      if (ni < 0) continue;
      int64_t w = (int64_t)e_w[ni];
      if (w <= 0) continue;
      int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && u != start_v) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&conn_w[u]),
                    static_cast<unsigned long long>(w));
        }
      }
    }
    __syncthreads();

    double cap = (1.0 + eps) * (double)tot_w / 2.0;
    int64_t target0 = tot_w / 2;

    for (int step = 0; step < n; ++step) {
      if (sm_w0 >= target0) break;

      int lv = -1;
      uint8_t lfront = 0;
      double lsc = -1e30;
      int64_t lcw = -1;
      uint64_t lt = ~0ULL;

      for (int u = tid; u < n; u += kCtaThreads) {
        if (sm_part[u] != 1u) continue;
        int64_t cw = conn_w[u];
        uint8_t front = (cw > 0) ? 1u : 0u;
        if (lfront && !front) continue;
        double gu = (double)sm_gain[u];
        double sc = gu;
        if (variant == 1) sc = (gu >= 0.0) ? (gu * inv_w_pow4[u]) : (gu * w_pow4[u]);
        uint64_t tu = dev_mix64(u, bseed);
        bool take = false;
        if (lv < 0 || (front && !lfront) || sc > lsc + 1e-9) {
          take = true;
        } else if (fabs(sc - lsc) <= 1e-9) {
          if (cw > lcw || (cw == lcw && tu < lt)) take = true;
        }
        if (take) {
          lv = u;
          lfront = front;
          lsc = sc;
          lcw = cw;
          lt = tu;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        int ov = __shfl_down_sync(0xffffffffu, lv, off);
        int of = __shfl_down_sync(0xffffffffu, (int)lfront, off);
        double os = __shfl_down_sync(0xffffffffu, lsc, off);
        int64_t oc = __shfl_down_sync(0xffffffffu, lcw, off);
        uint64_t ot = __shfl_down_sync(0xffffffffu, lt, off);
        if (ov >= 0) {
          bool take = false;
          if (lv < 0 || (of && !lfront) || (of == (int)lfront && os > lsc + 1e-9)) {
            take = true;
          } else if (of == (int)lfront && fabs(os - lsc) <= 1e-9) {
            if (oc > lcw || (oc == lcw && ot < lt)) take = true;
          }
          if (take) {
            lv = ov;
            lfront = (uint8_t)of;
            lsc = os;
            lcw = oc;
            lt = ot;
          }
        }
      }
      if (lane == 0) {
        sm_rv[wid] = lv;
        sm_rf[wid] = lfront;
        sm_rs[wid] = lsc;
        sm_rd[wid] = lcw;
        sm_rt[wid] = lt;
      }
      __syncthreads();

      if (wid == 0) {
        constexpr int kW = kCtaThreads >> 5;
        int wv = (lane < kW) ? sm_rv[lane] : -1;
        int wf = (lane < kW) ? (int)sm_rf[lane] : 0;
        double ws = (lane < kW) ? sm_rs[lane] : -1e30;
        int64_t wc = (lane < kW) ? sm_rd[lane] : -1;
        uint64_t wt = (lane < kW) ? sm_rt[lane] : ~0ULL;
        for (int off = kW >> 1; off > 0; off >>= 1) {
          int ov = __shfl_down_sync(0xffffffffu, wv, off);
          int of = __shfl_down_sync(0xffffffffu, wf, off);
          double os = __shfl_down_sync(0xffffffffu, ws, off);
          int64_t oc = __shfl_down_sync(0xffffffffu, wc, off);
          uint64_t ot = __shfl_down_sync(0xffffffffu, wt, off);
          if (ov >= 0) {
            bool take = false;
            if (wv < 0 || (of && !wf) || (of == wf && os > ws + 1e-9)) {
              take = true;
            } else if (of == wf && fabs(os - ws) <= 1e-9) {
              if (oc > wc || (oc == wc && ot < wt)) take = true;
            }
            if (take) {
              wv = ov;
              wf = of;
              ws = os;
              wc = oc;
              wt = ot;
            }
          }
        }
        if (lane == 0) sm_rv[0] = wv;
      }
      __syncthreads();

      if (tid == 0) {
        int bv = sm_rv[0];
        sm_best_v = bv;
        sm_stop = 0;
        if (bv < 0) {
          sm_stop = 1;
        } else {
          int64_t wv = (int64_t)dev_vw(vw, bv);
          if ((double)sm_w1 <= cap + 1e-6 && (double)(sm_w0 + wv) > cap + 1e-6) {
            sm_stop = 1;
          } else {
            sm_part[bv] = 0u;
            sm_w0 += wv;
            sm_w1 -= wv;
          }
        }
      }
      __syncthreads();
      if (sm_stop) break;
      dev_cta_move_update(n, sm_best_v, 1, 0, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                          s01, sm_gain, conn_w);
    }
  }

  int fm_passes = is_preinit ? (fm_passes_gggp + 2) : fm_passes_gggp;
  dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, bseed,
                    fm_passes, sm_part, sm_locked, sm_hist, sm_gain, s01, sm_rv, sm_rg, sm_rd,
                    sm_rt, &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step,
                    &sm_hist_len);

  for (int v = tid; v < n; v += kCtaThreads) b_part[v] = sm_part[v];
  if (tid == 0) {
    block_cut[b] = sm_cut;
    block_w0[b] = sm_w0;
    block_w1[b] = sm_w1;
  }
}

// ---------- Kernel 3: Select Top-K Blocks + GPU Deep Polish (2-Opt Pair-Swap + Escape) ----------

__global__ void k_select_topk_blocks(int n, int B, int K_top, int64_t tot_w, double eps,
                                     const uint8_t* __restrict__ parts,
                                     const int64_t* __restrict__ block_cut,
                                     const int64_t* __restrict__ block_w0,
                                     const int64_t* __restrict__ block_w1,
                                     int* __restrict__ top_idx) {
  __shared__ int sm_order[256];
  __shared__ int sm_sel[32];
  __shared__ uint8_t sm_used[256];
  __shared__ int64_t sm_red[kCtaThreads / 32];
  __shared__ int sm_sel_cnt;

  int tid = threadIdx.x;
  int Bc = (B < 256) ? B : 256;
  int lim = (K_top < 32) ? K_top : 32;
  if (tid == 0) {
    double cap = (1.0 + eps) * (double)tot_w / 2.0;
    for (int i = 0; i < Bc; ++i) {
      sm_order[i] = i;
      sm_used[i] = 0u;
    }
    for (int i = 1; i < Bc; ++i) {
      int key = sm_order[i];
      bool kb = ((double)block_w0[key] <= cap + 1e-6 && (double)block_w1[key] <= cap + 1e-6);
      int64_t kc = block_cut[key], ki = dev_abs64(block_w0[key] - block_w1[key]);
      int j = i - 1;
      while (j >= 0) {
        int cur = sm_order[j];
        bool cb = ((double)block_w0[cur] <= cap + 1e-6 && (double)block_w1[cur] <= cap + 1e-6);
        int64_t cc = block_cut[cur], ci = dev_abs64(block_w0[cur] - block_w1[cur]);
        if (is_better_part(kb, kc, ki, cb, cc, ci)) {
          sm_order[j + 1] = cur;
          --j;
        } else {
          break;
        }
      }
      sm_order[j + 1] = key;
    }
    sm_sel_cnt = 0;
  }
  __syncthreads();

  int min_ham = n / 50;
  if (min_ham < 1) min_ham = 1;
  if (parts != nullptr && n > 0) {
    for (int i = 0; i < Bc; ++i) {
      int cur_sel = sm_sel_cnt;
      if (cur_sel >= lim) break;
      int b = sm_order[i];
      const uint8_t* pb = parts + (size_t)b * (size_t)n;
      bool ok = true;
      for (int s = 0; s < cur_sel; ++s) {
        const uint8_t* ps = parts + (size_t)sm_sel[s] * (size_t)n;
        int64_t ldiff = 0;
        for (int v = tid; v < n; v += kCtaThreads) ldiff += (pb[v] != ps[v]) ? 1 : 0;
        int diff = (int)dev_block_sum_i64(ldiff, sm_red);
        int hdist = (diff < n - diff) ? diff : (n - diff);
        if (hdist < min_ham) {
          ok = false;
          break;
        }
      }
      if (tid == 0 && ok) {
        sm_sel[cur_sel] = b;
        sm_used[i] = 1u;
        sm_sel_cnt = cur_sel + 1;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int sel = sm_sel_cnt;
    for (int i = 0; i < Bc && sel < lim; ++i) {
      if (!sm_used[i]) {
        sm_sel[sel++] = sm_order[i];
        sm_used[i] = 1u;
      }
    }
    for (int t = 0; t < K_top; ++t) {
      top_idx[t] = (t < sel) ? sm_sel[t] : ((Bc > 0) ? sm_order[0] : 0);
    }
  }
}

__device__ void dev_cta_pair_swap(int n, int m, int64_t tot_w, int max_iters,
                                  const int* __restrict__ vw, const int* __restrict__ e_w,
                                  const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
                                  const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
                                  double eps, uint8_t* sm_part, uint8_t* sm_locked,
                                  int64_t* sm_gain, uint32_t* s01, int8_t* sm_c1_idx, int* sm_c0,
                                  int* sm_c1, int64_t* sm_pen, int64_t* sm_rg, int64_t* sm_rd,
                                  int64_t* sm_w0, int64_t* sm_w1, int64_t* sm_cut, int* sm_k0,
                                  int* sm_k1, int* sm_best_u, int* sm_best_v, int64_t* sm_best_dg,
                                  int64_t* sm_best_imb, int* sm_stop) {
  int tid = threadIdx.x;
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  for (int v = tid; v < n; v += kCtaThreads) sm_locked[v] = 0u;
  __syncthreads();

  dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s01, sm_gain, sm_rg, sm_rd, sm_w0,
                        sm_w1, sm_cut);
  if ((double)(*sm_w0) > cap + 1e-6 || (double)(*sm_w1) > cap + 1e-6) return;

  for (int it = 0; it < max_iters; ++it) {
    if (tid == 0) {
      int k0 = 0, k1 = 0;
      for (int u = 0; u < n; ++u) {
        int64_t gu = sm_gain[u];
        if (sm_part[u] == 0u) {
          if (k0 < kTopPairSide || gu > sm_gain[sm_c0[k0 - 1]]) {
            int pos = (k0 < kTopPairSide) ? k0++ : (k0 - 1);
            while (pos > 0 && gu > sm_gain[sm_c0[pos - 1]]) {
              sm_c0[pos] = sm_c0[pos - 1];
              --pos;
            }
            sm_c0[pos] = u;
          }
        } else {
          if (k1 < kTopPairSide || gu > sm_gain[sm_c1[k1 - 1]]) {
            int pos = (k1 < kTopPairSide) ? k1++ : (k1 - 1);
            while (pos > 0 && gu > sm_gain[sm_c1[pos - 1]]) {
              sm_c1[pos] = sm_c1[pos - 1];
              --pos;
            }
            sm_c1[pos] = u;
          }
        }
      }
      *sm_k0 = k0;
      *sm_k1 = k1;
      *sm_best_u = -1;
      *sm_best_v = -1;
      *sm_best_dg = 0;
      *sm_best_imb = dev_abs64(*sm_w0 - *sm_w1);
    }
    for (int v = tid; v < n; v += kCtaThreads) sm_c1_idx[v] = -1;
    __syncthreads();

    int k0 = *sm_k0, k1 = *sm_k1;
    if (k0 == 0 || k1 == 0) break;

    if (tid < k1) sm_c1_idx[sm_c1[tid]] = (int8_t)tid;
    __syncthreads();

    for (int i = 0; i < k0; ++i) {
      int u = sm_c0[i];
      if (sm_gain[u] + sm_gain[sm_c1[0]] < *sm_best_dg) break;

      if (tid < k1) sm_pen[tid] = 0;
      __syncthreads();

      int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
      for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
        int ni = v_nets[vi];
        if (ni < 0) continue;
        int64_t w = (int64_t)e_w[ni];
        if (w <= 0) continue;
        uint32_t pk = s01[ni];
        int64_t pen = (((pk >> 16) == 1u) ? w : 0LL) + (((pk & 0xffffu) == 1u) ? w : 0LL);
        if (pen == 0) continue;
        int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
        for (int64_t p = eb; p < ee; ++p) {
          int v = e_pins[p];
          if (v >= 0 && v < n) {
            int8_t jj = sm_c1_idx[v];
            if (jj >= 0) sm_add_i64(&sm_pen[(int)jj], pen);
          }
        }
      }
      __syncthreads();

      if (tid == 0) {
        int64_t gu = sm_gain[u];
        int64_t wu = (int64_t)dev_vw(vw, u);
        int64_t w0 = *sm_w0, w1 = *sm_w1;
        for (int j = 0; j < k1; ++j) {
          int v = sm_c1[j];
          int64_t ub = gu + sm_gain[v];
          if (ub < *sm_best_dg) break;
          int64_t wv = (int64_t)dev_vw(vw, v);
          int64_t nw0 = w0 - wu + wv;
          int64_t nw1 = w1 + wu - wv;
          if ((double)nw0 > cap + 1e-6 || (double)nw1 > cap + 1e-6) continue;
          int64_t dg = ub - sm_pen[j];
          int64_t nimb = dev_abs64(nw0 - nw1);
          if (dg > *sm_best_dg || (dg == *sm_best_dg && nimb < *sm_best_imb)) {
            *sm_best_dg = dg;
            *sm_best_u = u;
            *sm_best_v = v;
            *sm_best_imb = nimb;
          }
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      int bu = *sm_best_u, bv = *sm_best_v;
      int64_t bdg = *sm_best_dg;
      int64_t cur_imb = dev_abs64(*sm_w0 - *sm_w1);
      if (bu < 0 || (bdg == 0 && *sm_best_imb >= cur_imb)) {
        *sm_stop = 1;
      } else {
        *sm_stop = 0;
        int64_t wu = (int64_t)dev_vw(vw, bu);
        int64_t wv = (int64_t)dev_vw(vw, bv);
        *sm_w0 = *sm_w0 - wu + wv;
        *sm_w1 = tot_w - *sm_w0;
        *sm_cut -= bdg;
        sm_part[bu] = 1u;
        sm_gain[bu] = -sm_gain[bu];
      }
    }
    __syncthreads();
    if (*sm_stop) break;

    dev_cta_move_update(n, *sm_best_u, 0, 1, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                        s01, sm_gain, nullptr);
    if (tid == 0) {
      sm_part[*sm_best_v] = 0u;
      sm_gain[*sm_best_v] = -sm_gain[*sm_best_v];
    }
    __syncthreads();
    dev_cta_move_update(n, *sm_best_v, 1, 0, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                        s01, sm_gain, nullptr);
  }
}

__global__ void k_batched_deep_polish(
    int n, int m, int64_t tot_w, int64_t tot_pins, int deep_fm_passes, int n_kicks, int pair_iters,
    bool from_locked_part, const int* __restrict__ locked_in_part, const int* __restrict__ top_idx,
    const uint8_t* __restrict__ src_block_parts, const int* __restrict__ vw,
    const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets, double eps,
    uint64_t base_seed, uint32_t* __restrict__ d_s01, uint8_t* __restrict__ out_parts,
    int64_t* __restrict__ out_cut, int64_t* __restrict__ out_w0, int64_t* __restrict__ out_w1) {
  __shared__ uint8_t sm_part[kMaxCoarseN];
  __shared__ uint8_t sm_locked[kMaxCoarseN];
  __shared__ int16_t sm_hist[kMaxCoarseN];
  __shared__ int64_t sm_gain[kMaxCoarseN];
  __shared__ int8_t sm_c1_idx[kMaxCoarseN];
  __shared__ int sm_c0[kTopPairSide];
  __shared__ int sm_c1[kTopPairSide];
  __shared__ int64_t sm_pen[kTopPairSide];
  __shared__ int sm_rv[kCtaThreads / 32];
  __shared__ int64_t sm_rg[kCtaThreads / 32];
  __shared__ int64_t sm_rd[kCtaThreads / 32];
  __shared__ uint64_t sm_rt[kCtaThreads / 32];
  __shared__ int64_t sm_w0, sm_w1, sm_cut, sm_best_dg, sm_best_imb;
  __shared__ int sm_best_u, sm_best_v, sm_stop, sm_best_step, sm_hist_len, sm_k0, sm_k1;
  __shared__ int64_t sm_saved_cut, sm_saved_w0, sm_saved_w1;

  int t = blockIdx.x;
  int tid = threadIdx.x;
  uint32_t* s01 = d_s01 + (size_t)t * (size_t)((m > 0) ? m : 1);
  uint8_t* my_out = out_parts + (size_t)t * (size_t)n;

  if (from_locked_part) {
    for (int v = tid; v < n; v += kCtaThreads) sm_part[v] = (locked_in_part[v] != 0) ? 1u : 0u;
  } else {
    int sb = top_idx[t];
    const uint8_t* src = src_block_parts + (size_t)sb * (size_t)n;
    for (int v = tid; v < n; v += kCtaThreads) sm_part[v] = src[v];
  }
  __syncthreads();

  uint64_t pseed = base_seed ^ ((uint64_t)(t + 1) * 0x123456789abcdef1ULL);
  double cap = (1.0 + eps) * (double)tot_w / 2.0;

  // Initial deep FM + 2-opt pair swap
  dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, pseed,
                    deep_fm_passes, sm_part, sm_locked, sm_hist, sm_gain, s01, sm_rv, sm_rg, sm_rd,
                    sm_rt, &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step,
                    &sm_hist_len);
  dev_cta_pair_swap(n, m, tot_w, pair_iters, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, sm_part,
                    sm_locked, sm_gain, s01, sm_c1_idx, sm_c0, sm_c1, sm_pen, sm_rg, sm_rd, &sm_w0,
                    &sm_w1, &sm_cut, &sm_k0, &sm_k1, &sm_best_u, &sm_best_v, &sm_best_dg,
                    &sm_best_imb, &sm_stop);

  for (int v = tid; v < n; v += kCtaThreads) my_out[v] = sm_part[v];
  if (tid == 0) {
    sm_saved_cut = sm_cut;
    sm_saved_w0 = sm_w0;
    sm_saved_w1 = sm_w1;
  }
  __syncthreads();

  // Relaxed-cap escape kicks -> strict FM -> 2-opt pair swap
  double wide_eps = (4.0 * eps > 0.20) ? (4.0 * eps) : 0.20;
  if (wide_eps > 0.45) wide_eps = 0.45;
  int kick_fm = (deep_fm_passes > 4) ? (deep_fm_passes - 2) : 3;
  for (int kick = 0; kick < n_kicks; ++kick) {
    for (int v = tid; v < n; v += kCtaThreads) sm_part[v] = my_out[v];
    __syncthreads();
    uint64_t ks = pseed ^ ((uint64_t)(kick + 7) * 0xbf58476d1ce4e5b9ULL);
    dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, wide_eps, ks, 1,
                      sm_part, sm_locked, sm_hist, sm_gain, s01, sm_rv, sm_rg, sm_rd, sm_rt, &sm_w0,
                      &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step, &sm_hist_len);
    dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, ks + 17ULL,
                      kick_fm, sm_part, sm_locked, sm_hist, sm_gain, s01, sm_rv, sm_rg, sm_rd,
                      sm_rt, &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step,
                      &sm_hist_len);
    dev_cta_pair_swap(n, m, tot_w, pair_iters, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, sm_part,
                      sm_locked, sm_gain, s01, sm_c1_idx, sm_c0, sm_c1, sm_pen, sm_rg, sm_rd,
                      &sm_w0, &sm_w1, &sm_cut, &sm_k0, &sm_k1, &sm_best_u, &sm_best_v, &sm_best_dg,
                      &sm_best_imb, &sm_stop);

    if (tid == 0) {
      bool cbal = ((double)sm_w0 <= cap + 1e-6 && (double)sm_w1 <= cap + 1e-6);
      bool bbal = ((double)sm_saved_w0 <= cap + 1e-6 && (double)sm_saved_w1 <= cap + 1e-6);
      if (is_better_part(cbal, sm_cut, dev_abs64(sm_w0 - sm_w1), bbal, sm_saved_cut,
                         dev_abs64(sm_saved_w0 - sm_saved_w1))) {
        sm_saved_cut = sm_cut;
        sm_saved_w0 = sm_w0;
        sm_saved_w1 = sm_w1;
        sm_stop = 1;  // signal save
      } else {
        sm_stop = 0;
      }
    }
    __syncthreads();
    if (sm_stop) {
      for (int v = tid; v < n; v += kCtaThreads) my_out[v] = sm_part[v];
      __syncthreads();
    }
  }

  if (tid == 0) {
    out_cut[t] = sm_saved_cut;
    out_w0[t] = sm_saved_w0;
    out_w1[t] = sm_saved_w1;
  }
}

__global__ void k_pick_best_block(int n, int K_top, int64_t tot_w, double eps,
                                  const uint8_t* __restrict__ parts,
                                  const int64_t* __restrict__ cuts, const int64_t* __restrict__ w0s,
                                  const int64_t* __restrict__ w1s, int* __restrict__ out_part,
                                  int64_t* __restrict__ out_meta) {
  __shared__ int sm_win;
  int tid = threadIdx.x;
  if (tid == 0) {
    double cap = (1.0 + eps) * (double)tot_w / 2.0;
    int best_t = 0;
    bool best_bal = ((double)w0s[0] <= cap + 1e-6 && (double)w1s[0] <= cap + 1e-6);
    int64_t best_cut = cuts[0];
    int64_t best_imb = dev_abs64(w0s[0] - w1s[0]);
    for (int t = 1; t < K_top; ++t) {
      bool bal = ((double)w0s[t] <= cap + 1e-6 && (double)w1s[t] <= cap + 1e-6);
      int64_t c = cuts[t];
      int64_t imb = dev_abs64(w0s[t] - w1s[t]);
      if (is_better_part(bal, c, imb, best_bal, best_cut, best_imb)) {
        best_t = t;
        best_bal = bal;
        best_cut = c;
        best_imb = imb;
      }
    }
    sm_win = best_t;
    out_meta[0] = w0s[best_t];
    out_meta[1] = w1s[best_t];
    out_meta[2] = cuts[best_t];
  }
  __syncthreads();
  const uint8_t* win_p = parts + (size_t)sm_win * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) out_part[v] = (int)win_p[v];
}

constexpr int kCoarseMarks = 13;

bool coarse_stage_prof() {
  static int on = -1;
  if (on < 0) {
    const char* e = std::getenv("DIST_PATOH_STAGE_PROF");
    on = (e && std::atoi(e) != 0) ? 1 : 0;
  }
  return on != 0;
}

struct CoarseEvents {
  bool on = false;
  cudaStream_t st = nullptr;
  cudaEvent_t ev[kCoarseMarks]{};
  int n = 0;

  CoarseEvents(cudaStream_t stream, bool enable) : on(enable), st(stream) {}

  ~CoarseEvents() {
    if (n > 0) cudaStreamSynchronize(st);
    for (int i = 0; i < n; ++i) cudaEventDestroy(ev[i]);
  }

  void mark() {
    if (!on || n >= kCoarseMarks) return;
    cudaEvent_t e = nullptr;
    if (cudaEventCreate(&e) != cudaSuccess || cudaEventRecord(e, st) != cudaSuccess) {
      if (e) cudaEventDestroy(e);
      on = false;
      return;
    }
    ev[n++] = e;
  }

  double ms(int a, int b) const {
    float m = 0.f;
    if (a < 0 || b <= a || b >= n) return -1.0;
    if (cudaEventElapsedTime(&m, ev[a], ev[b]) != cudaSuccess) return -1.0;
    return (double)m;
  }
};

}  // namespace

namespace gpu {
namespace detail {

bool solve_coarsest_batched_gpu(const DeviceComm& self_dc, DeviceDistGraph* rep, double eps,
                                uint64_t seed, bool locked_part, int64_t* out_w0, int64_t* out_w1,
                                int64_t* out_cut) {
  if (!rep || rep->nranks != 1 || rep->hub_ids.len != 0 || rep->n < 2 || rep->n > kMaxCoarseN ||
      (int)rep->owned_ids.len > kMaxCoarseM) {
    return false;
  }

  cudaStream_t st = self_dc.stream;
  CoarseEvents stage(st, coarse_stage_prof());
  stage.mark();
  int n = rep->n;
  int m = (int)rep->owned_ids.len;
  int64_t tot_pins = (int64_t)rep->owned_data.len;

  if (rep->inc_ptr.len < (size_t)n + 1) {
    if (!device_build_incidence(self_dc, rep)) return false;
  }
  if (!rep->part.ensure((size_t)n)) return false;

  // Build compact GPU-resident coarsest view in HBM
  ScratchBuf<int> d_ew, d_eid_to_idx, d_v_nets, d_bcnt2, d_small_nets, d_heavy_nets;
  ScratchBuf<float> d_inv_sz_m1;
  ScratchBuf<double> d_w_pow4, d_inv_w_pow4;
  ScratchBuf<int64_t> d_tot_w, d_spec_den;

  if (!d_w_pow4.ensure((size_t)n, st) || !d_inv_w_pow4.ensure((size_t)n, st) ||
      !d_spec_den.ensure((size_t)n, st) || !d_tot_w.ensure(1, st) || !d_bcnt2.ensure(2, st) ||
      cudaMemsetAsync(d_spec_den.ptr, 0, (size_t)n * sizeof(int64_t), st) != cudaSuccess ||
      cudaMemsetAsync(d_bcnt2.ptr, 0, 2 * sizeof(int), st) != cudaSuccess) {
    return false;
  }

  k_sum_vw_and_pow4<<<1, kCtaThreads, 0, st>>>(n, rep->vw.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr,
                                               d_tot_w.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  size_t inc_len = (rep->inc_data.len > 0) ? rep->inc_data.len : rep->inc_loc_net.len;
  int m_alloc = std::max(1, m);
  if (!d_ew.ensure((size_t)m_alloc, st) || !d_inv_sz_m1.ensure((size_t)m_alloc, st) ||
      !d_eid_to_idx.ensure((size_t)std::max(1, rep->nnets), st) ||
      !d_v_nets.ensure((size_t)std::max<size_t>(1, inc_len), st)) {
    return false;
  }
  if (rep->nnets > 0 && cudaMemsetAsync(d_eid_to_idx.ptr, 0xff, (size_t)rep->nnets * sizeof(int),
                                        st) != cudaSuccess) {
    return false;
  }
  if (m > 0) {
    k_prepare_coarse_nets<<<grid_for(m), kBlockSize, 0, st>>>(
        m, n, rep->nnets, rep->unit_net_w, rep->owned_w.ptr, rep->owned_ids.ptr, rep->owned_ptr.ptr,
        rep->owned_data.ptr, d_ew.ptr, d_eid_to_idx.ptr, d_inv_sz_m1.ptr, d_spec_den.ptr,
        d_bcnt2.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (rep->inc_data.len > 0) {
    k_remap_inc_to_idx<<<grid_for((int64_t)rep->inc_data.len), kBlockSize, 0, st>>>(
        (int64_t)rep->inc_data.len, rep->nnets, rep->inc_data.ptr, d_eid_to_idx.ptr, d_v_nets.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else if (rep->inc_loc_net.len > 0) {
    k_remap_inc_loc_to_idx<<<grid_for((int64_t)rep->inc_loc_net.len), kBlockSize, 0, st>>>(
        (int64_t)rep->inc_loc_net.len, rep->n_loc_nets, rep->nnets, rep->inc_loc_net.ptr,
        rep->loc_net_gid.ptr, d_eid_to_idx.ptr, d_v_nets.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  int64_t tot_w = 0;
  int h_bcnt2[2] = {0, 0};
  if (cudaMemcpyAsync(&tot_w, d_tot_w.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaMemcpyAsync(h_bcnt2, d_bcnt2.ptr, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  d_eid_to_idx.reset();

  int n_small_nets = h_bcnt2[0];
  int n_heavy_nets = h_bcnt2[1];
  if (m > 0 && (n_small_nets > 0 || n_heavy_nets > 0)) {
    if ((n_small_nets > 0 && !d_small_nets.ensure((size_t)n_small_nets, st)) ||
        (n_heavy_nets > 0 && !d_heavy_nets.ensure((size_t)n_heavy_nets, st)) ||
        cudaMemsetAsync(d_bcnt2.ptr, 0, 2 * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_scatter_coarse_net_buckets<<<grid_for(m), kBlockSize, 0, st>>>(
        m, d_ew.ptr, rep->owned_ptr.ptr, d_bcnt2.ptr, d_small_nets.ptr, d_heavy_nets.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  stage.mark();

  // Select CTA batch count B and pass counts within a 64 MiB shared scratch budget
  size_t bytes_per_block = (size_t)m_alloc * sizeof(uint32_t) + (size_t)n * sizeof(int64_t);
  size_t b_cap = (tot_pins > 500000) ? 16 : ((tot_pins > 100000) ? 32 : 128);
  int B = (int)std::min<size_t>(
      b_cap, std::max<size_t>(8, (64ULL << 20) / std::max<size_t>(1, bytes_per_block)));

  int fm_passes_gggp = (tot_pins > 500000) ? 2 : ((tot_pins > 100000) ? 3 : 4);
  int deep_fm_passes = (tot_pins > 500000) ? 4 : ((tot_pins > 100000) ? 6 : 8);
  int n_kicks = (tot_pins > 100000) ? 1 : 2;
  int pair_iters = (tot_pins > 500000) ? 12 : 32;
  int ktop_cap = (tot_pins > 500000) ? 2 : ((tot_pins > 100000) ? 4 : 8);
  int K_top = locked_part ? std::min(ktop_cap * 2, B) : std::min(ktop_cap, B);
  int prof_kspec = 0, prof_kfresh = 0, prof_ksf = 0;

  int K_spec = std::min(16, std::max(2, B / 4));
  if (K_spec & 1) ++K_spec;
  if (K_spec > B) K_spec = B;
  bool use_freshpart = !locked_part && (n >= 64 && m > 0);
  if (const char* fp_env = std::getenv("DIST_PATOH_FRESHPART")) {
    use_freshpart = use_freshpart && (std::atoi(fp_env) != 0);
  }
  int K_fresh = use_freshpart ? std::max(1, std::min(K_spec / 2, 4)) : 0;
  int K_sf = use_freshpart ? std::min(4, B) : 0;
  int s_blocks = locked_part ? K_top : (B + K_fresh);

  ScratchBuf<uint32_t> d_s01;
  ScratchBuf<uint8_t> d_polish_parts;
  ScratchBuf<int64_t> d_polish_cut, d_polish_w0, d_polish_w1, d_out_meta;
  if (!d_s01.ensure((size_t)s_blocks * (size_t)m_alloc, st) ||
      !d_polish_parts.ensure((size_t)K_top * (size_t)n, st) ||
      !d_polish_cut.ensure((size_t)K_top, st) || !d_polish_w0.ensure((size_t)K_top, st) ||
      !d_polish_w1.ensure((size_t)K_top, st) || !d_out_meta.ensure(3, st)) {
    return false;
  }

  ScratchBuf<uint8_t> d_block_parts;
  ScratchBuf<int> d_top_idx;
  if (!locked_part) {
    bool use_fused_spec = (tot_pins <= 40000);
    int G_spec = use_fused_spec ? 1 : ((tot_pins <= 500000) ? 16 : 32);
    int sweeps = (tot_pins <= 200000) ? 120 : ((tot_pins <= 1000000) ? 60 : 32);

    prof_kspec = K_spec;
    prof_kfresh = K_fresh;
    prof_ksf = K_sf;
    int B_tot = B + K_fresh + K_sf;

    ScratchBuf<int64_t> d_conn_w, d_block_cut, d_block_w0, d_block_w1, d_spec_part_num;
    ScratchBuf<float> d_spec_x;
    ScratchBuf<int> d_spec_pins;
    if (!d_conn_w.ensure((size_t)B * (size_t)n, st) ||
        !d_block_parts.ensure((size_t)B_tot * (size_t)n, st) ||
        !d_block_cut.ensure((size_t)B_tot, st) || !d_block_w0.ensure((size_t)B_tot, st) ||
        !d_block_w1.ensure((size_t)B_tot, st) || !d_top_idx.ensure((size_t)K_top, st) ||
        !d_spec_x.ensure((size_t)K_spec * (size_t)n, st) ||
        (!use_fused_spec &&
         !d_spec_part_num.ensure((size_t)K_spec * (size_t)G_spec * (size_t)n, st)) ||
        !d_spec_pins.ensure((size_t)K_spec * 2, st)) {
      return false;
    }

    int bfs_words = (m + 31) >> 5;
    ScratchBuf<unsigned int> d_bfs_seen;
    if (bfs_words > 0 && !d_bfs_seen.ensure((size_t)B * (size_t)bfs_words, st)) {
      return false;
    }
    k_batched_spectral_init<<<K_spec, kCtaThreads, 0, st>>>(
        n, m, rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, seed,
        d_spec_x.ptr, d_spec_pins.ptr, d_bfs_seen.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (use_fused_spec) {
      k_batched_spectral_fused<<<K_spec, kCtaThreads, 0, st>>>(
          n, n_small_nets, d_small_nets.ptr, n_heavy_nets, d_heavy_nets.ptr, sweeps, rep->vw.ptr,
          d_spec_den.ptr, d_spec_pins.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_inv_sz_m1.ptr,
          d_spec_x.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      dim3 grid_spec(G_spec, K_spec, 1);
      for (int it = 0; it < sweeps; ++it) {
        k_batched_spectral_accum<<<grid_spec, kCtaThreads, 0, st>>>(
            n, n_small_nets, d_small_nets.ptr, n_heavy_nets, d_heavy_nets.ptr, rep->owned_ptr.ptr,
            rep->owned_data.ptr, d_inv_sz_m1.ptr, d_spec_x.ptr, d_spec_part_num.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
        k_batched_spectral_step<<<K_spec, kCtaThreads, 0, st>>>(
            n, G_spec, rep->vw.ptr, d_spec_den.ptr, d_spec_pins.ptr, d_spec_part_num.ptr,
            d_spec_x.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    stage.mark();

    k_batched_spectral_finish<<<K_spec, kCtaThreads, 0, st>>>(
        n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_spec_x.ptr,
        eps, d_block_parts.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    stage.mark();

    // GPU FRESHPart-lite Stage 1: Base + Geometry-Feedback Bipartite Laplacian Embeddings
    // Append fresh starts at slots [B, B + K_fresh). Existing starts stay in [0, B).
    ScratchBuf<uint8_t> d_net_ray_span, d_ray;
    ScratchBuf<float> d_fresh_cent, d_xhat;
    int fresh_iters = (tot_pins > 1000000) ? 18 : ((tot_pins > 200000) ? 26 : 36);
    if (use_freshpart && (K_fresh > 0 || K_sf > 0)) {
      if (!d_xhat.ensure((size_t)n * kFreshDim, st) || !d_ray.ensure((size_t)n, st) ||
          !d_fresh_cent.ensure((size_t)kFreshRays * kFreshDim, st) ||
          !d_net_ray_span.ensure((size_t)m, st)) {
        return false;
      }
    }
    if (use_freshpart && K_fresh > 0) {
      ScratchBuf<float> d_ew_eff, d_raw_w, d_X_base, d_X_geo, d_proj_x;
      ScratchBuf<uint8_t> d_proj_parts;
      ScratchBuf<int64_t> d_proj_cut, d_proj_w0, d_proj_w1;
      ScratchBuf<int> d_proj_sel;
      if (!d_ew_eff.ensure((size_t)m, st) || !d_raw_w.ensure((size_t)m, st) ||
          !d_X_base.ensure((size_t)n * kFreshDim, st) ||
          !d_X_geo.ensure((size_t)n * kFreshDim, st) ||
          !d_proj_x.ensure((size_t)kFreshProjs * (size_t)n, st) ||
          !d_proj_parts.ensure((size_t)kFreshProjs * (size_t)n, st) ||
          !d_proj_cut.ensure((size_t)kFreshProjs, st) ||
          !d_proj_w0.ensure((size_t)kFreshProjs, st) ||
          !d_proj_w1.ensure((size_t)kFreshProjs, st) || !d_proj_sel.ensure((size_t)K_fresh, st)) {
        return false;
      }

      // Base normalized bipartite Laplacian embedding (8 dims)
      k_fresh_init_ew<<<grid_for(m), kBlockSize, 0, st>>>(m, d_ew.ptr, d_ew_eff.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !compute_bipartite_embedding_gpu(st, n, m, tot_pins, n_small_nets, d_small_nets.ptr,
                                           n_heavy_nets, d_heavy_nets.ptr, fresh_iters,
                                           seed ^ 0x1111ULL, rep->owned_ptr.ptr,
                                           rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr,
                                           d_ew_eff.ptr, d_X_base.ptr)) {
        return false;
      }

      // Spherical K-Means ray discovery + Geometry Feedback reweighting w_g(e) = b(e) * R(e)^{-1}
      k_fresh_spherical_kmeans<<<1, kCtaThreads, 0, st>>>(n, seed ^ 0x2222ULL, d_X_base.ptr,
                                                          d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      k_fresh_geo_weights<<<grid_for(m), kBlockSize, 0, st>>>(
          n, m, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_ray.ptr, d_net_ray_span.ptr,
          d_raw_w.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !normalize_and_apply_weights_gpu(st, m, d_ew.ptr, d_raw_w.ptr, d_ew_eff.ptr) ||
          !compute_bipartite_embedding_gpu(st, n, m, tot_pins, n_small_nets, d_small_nets.ptr,
                                           n_heavy_nets, d_heavy_nets.ptr, fresh_iters,
                                           seed ^ 0x3333ULL, rep->owned_ptr.ptr,
                                           rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr,
                                           d_ew_eff.ptr, d_X_geo.ptr)) {
        return false;
      }
      stage.mark();

      // Batched 32-direction projection sweep (16 from Base + 16 from Geometry Feedback)
      int half_p = kFreshProjs / 2;
      k_fresh_make_projs<<<half_p, kCtaThreads, 0, st>>>(n, half_p, 0, seed ^ 0x4444ULL,
                                                         d_X_base.ptr, d_fresh_cent.ptr,
                                                         d_proj_x.ptr);
      k_fresh_spherical_kmeans<<<1, kCtaThreads, 0, st>>>(n, seed ^ 0x2223ULL, d_X_geo.ptr,
                                                          d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      k_fresh_make_projs<<<half_p, kCtaThreads, 0, st>>>(n, half_p, half_p, seed ^ 0x5555ULL,
                                                         d_X_geo.ptr, d_fresh_cent.ptr,
                                                         d_proj_x.ptr);
      k_batched_spectral_finish<<<kFreshProjs, kCtaThreads, 0, st>>>(
          n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_proj_x.ptr,
          eps, d_proj_parts.ptr, d_proj_cut.ptr, d_proj_w0.ptr, d_proj_w1.ptr);
      k_select_topk_blocks<<<1, kCtaThreads, 0, st>>>(n, kFreshProjs, K_fresh, tot_w, eps,
                                                      d_proj_parts.ptr, d_proj_cut.ptr,
                                                      d_proj_w0.ptr, d_proj_w1.ptr, d_proj_sel.ptr);
      k_copy_selected_parts<<<K_fresh, kCtaThreads, 0, st>>>(n, K_fresh, B, d_proj_sel.ptr,
                                                             d_proj_parts.ptr, d_block_parts.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      stage.mark();
    } else {
      stage.mark();
      stage.mark();
    }

    // Fused launch: B base (spectral + GGGP) starts AND K_fresh starts execute in parallel!
    int B_r1 = B + K_fresh;
    k_batched_coarsest_solve<<<B_r1, kCtaThreads, 0, st>>>(
        n, m, K_spec, B, fm_passes_gggp, tot_w, tot_pins, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr,
        rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr, eps,
        seed, seed ^ 0x44448888ULL, d_bfs_seen.ptr, d_s01.ptr, d_conn_w.ptr, d_block_parts.ptr,
        d_block_cut.ptr, d_block_w0.ptr, d_block_w1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    stage.mark();
    stage.mark();  // fr_fm fused into base_fm

    // GPU FRESHPart-lite Stage 2: Search Feedback from diverse Round-1 partitions (all B + K_fresh)
    if (use_freshpart && K_sf > 0) {
      ScratchBuf<int> d_div_idx, d_div_cnt, d_sf_sel;
      ScratchBuf<float> d_raw_ws, d_ew_sf, d_X_sf, d_sf_proj_x;
      ScratchBuf<uint8_t> d_sf_proj_parts;
      ScratchBuf<int64_t> d_sf_proj_cut, d_sf_proj_w0, d_sf_proj_w1;
      int max_div = std::min(8, B_r1);
      if (!d_div_idx.ensure((size_t)max_div, st) || !d_div_cnt.ensure(1, st) ||
          !d_raw_ws.ensure((size_t)m, st) || !d_ew_sf.ensure((size_t)m, st) ||
          !d_X_sf.ensure((size_t)n * kFreshDim, st) ||
          !d_sf_proj_x.ensure((size_t)kFreshProjs * (size_t)n, st) ||
          !d_sf_proj_parts.ensure((size_t)kFreshProjs * (size_t)n, st) ||
          !d_sf_proj_cut.ensure((size_t)kFreshProjs, st) ||
          !d_sf_proj_w0.ensure((size_t)kFreshProjs, st) ||
          !d_sf_proj_w1.ensure((size_t)kFreshProjs, st) || !d_sf_sel.ensure((size_t)K_sf, st)) {
        return false;
      }

      k_fresh_select_diverse<<<1, kCtaThreads, 0, st>>>(n, B_r1, max_div, tot_w, eps,
                                                        d_block_parts.ptr, d_block_cut.ptr,
                                                        d_block_w0.ptr, d_block_w1.ptr,
                                                        d_div_idx.ptr, d_div_cnt.ptr);
      k_fresh_search_weights<<<grid_for(m), kBlockSize, 0, st>>>(
          n, m, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_net_ray_span.ptr,
          d_block_parts.ptr, d_div_idx.ptr, d_div_cnt.ptr, d_raw_ws.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !normalize_and_apply_weights_gpu(st, m, d_ew.ptr, d_raw_ws.ptr, d_ew_sf.ptr) ||
          !compute_bipartite_embedding_gpu(st, n, m, tot_pins, n_small_nets, d_small_nets.ptr,
                                           n_heavy_nets, d_heavy_nets.ptr, fresh_iters,
                                           seed ^ 0x6666ULL, rep->owned_ptr.ptr,
                                           rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr,
                                           d_ew_sf.ptr, d_X_sf.ptr)) {
        return false;
      }
      stage.mark();

      k_fresh_spherical_kmeans<<<1, kCtaThreads, 0, st>>>(n, seed ^ 0x6667ULL, d_X_sf.ptr,
                                                          d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      k_fresh_make_projs<<<kFreshProjs, kCtaThreads, 0, st>>>(n, kFreshProjs, 0, seed ^ 0x7777ULL,
                                                              d_X_sf.ptr, d_fresh_cent.ptr,
                                                              d_sf_proj_x.ptr);
      k_batched_spectral_finish<<<kFreshProjs, kCtaThreads, 0, st>>>(
          n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr,
          d_sf_proj_x.ptr, eps, d_sf_proj_parts.ptr, d_sf_proj_cut.ptr, d_sf_proj_w0.ptr,
          d_sf_proj_w1.ptr);
      k_select_topk_blocks<<<1, kCtaThreads, 0, st>>>(n, kFreshProjs, K_sf, tot_w, eps,
                                                      d_sf_proj_parts.ptr, d_sf_proj_cut.ptr,
                                                      d_sf_proj_w0.ptr, d_sf_proj_w1.ptr,
                                                      d_sf_sel.ptr);
      k_copy_selected_parts<<<K_sf, kCtaThreads, 0, st>>>(n, K_sf, B_r1, d_sf_sel.ptr,
                                                          d_sf_proj_parts.ptr, d_block_parts.ptr);
      stage.mark();
      // Run FM polish on the K_sf Search-Feedback projections (appended at slots B_r1..B_tot-1)
      k_batched_coarsest_solve<<<K_sf, kCtaThreads, 0, st>>>(
          n, m, K_sf, K_sf, fm_passes_gggp, tot_w, tot_pins, rep->vw.ptr, d_ew.ptr,
          rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, d_w_pow4.ptr,
          d_inv_w_pow4.ptr, eps, seed ^ 0x8888ULL, seed ^ 0x8888ULL, nullptr, d_s01.ptr,
          d_conn_w.ptr, d_block_parts.ptr + (size_t)B_r1 * (size_t)n, d_block_cut.ptr + B_r1,
          d_block_w0.ptr + B_r1, d_block_w1.ptr + B_r1);
      if (cudaGetLastError() != cudaSuccess) return false;
      stage.mark();
    } else {
      stage.mark();
      stage.mark();
      stage.mark();
    }

    k_select_topk_blocks<<<1, kCtaThreads, 0, st>>>(n, B_tot, K_top, tot_w, eps, d_block_parts.ptr,
                                                    d_block_cut.ptr, d_block_w0.ptr, d_block_w1.ptr,
                                                    d_top_idx.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    for (int i = 0; i < 9; ++i) stage.mark();
  }

  k_batched_deep_polish<<<K_top, kCtaThreads, 0, st>>>(
      n, m, tot_w, tot_pins, deep_fm_passes, n_kicks, pair_iters, locked_part, rep->part.ptr,
      d_top_idx.ptr, d_block_parts.ptr, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr,
      rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, eps, seed, d_s01.ptr,
      d_polish_parts.ptr, d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  stage.mark();

  k_pick_best_block<<<1, kCtaThreads, 0, st>>>(n, K_top, tot_w, eps, d_polish_parts.ptr,
                                               d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr,
                                               rep->part.ptr, d_out_meta.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  stage.mark();

  int64_t meta[3] = {0, 0, 0};
  if (cudaMemcpyAsync(meta, d_out_meta.ptr, 3 * sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (out_w0) *out_w0 = meta[0];
  if (out_w1) *out_w1 = meta[1];
  if (out_cut) *out_cut = meta[2];
  if (stage.on && stage.n == kCoarseMarks) {
    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    std::fprintf(stderr,
                 "[STAGE_COARSE] rank=%d locked=%d n=%d m=%d pins=%lld B=%d Kspec=%d Kfresh=%d "
                 "Ksf=%d Ktop=%d prep=%.1f spec_jac=%.1f spec_fin=%.1f fr_emb=%.1f fr_fin=%.1f "
                 "base_fm=%.1f fr_fm=%.1f sf_emb=%.1f sf_fin=%.1f sf_fm=%.1f deep=%.1f pick=%.1f "
                 "cut=%lld\n",
                 world_rank, (int)locked_part, n, m, (long long)tot_pins, B, prof_kspec, prof_kfresh,
                 prof_ksf, K_top, stage.ms(0, 1), stage.ms(1, 2), stage.ms(2, 3), stage.ms(3, 4),
                 stage.ms(4, 5), stage.ms(5, 6), stage.ms(6, 7), stage.ms(7, 8), stage.ms(8, 9),
                 stage.ms(9, 10), stage.ms(10, 11), stage.ms(11, 12), (long long)meta[2]);
    std::fflush(stderr);
  }
  rep->has_ghosts = false;
  rep->ghost_bins = 0;
  return true;
}

}  // namespace detail
}  // namespace gpu

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gpu/device_coarsest_gpu.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

constexpr int kMaxCoarseN = 2048;
constexpr int kMaxCoarseM = 500000;
constexpr int kCtaThreads = 256;
constexpr int kTopPairSide = 24;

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

// ---------- Compact GPU View Prep Kernels ----------

__global__ void k_prepare_coarse_nets(int m, int n, int nnets, bool unit_net_w,
                                      const int* __restrict__ owned_w,
                                      const int* __restrict__ owned_ids,
                                      const int64_t* __restrict__ owned_ptr,
                                      const int* __restrict__ owned_data, int* __restrict__ e_w_out,
                                      int* __restrict__ eid_to_idx, float* __restrict__ inv_sz_m1,
                                      float* __restrict__ spec_den) {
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
  float wf = (float)w;
  for (int64_t p = eb; p < ee; ++p) {
    int u = owned_data[p];
    if (u >= 0 && u < n) atomicAdd(&spec_den[u], wf);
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

__device__ int dev_cta_bfs_farthest(int n, const int64_t* __restrict__ e_ptr,
                                    const int* __restrict__ e_pins,
                                    const int64_t* __restrict__ v_ptr,
                                    const int* __restrict__ v_nets, int start, uint64_t seed,
                                    uint32_t* sm_vis, uint32_t* sm_cur, uint32_t* sm_nxt,
                                    int16_t* sm_q, int* sm_qlen, int* sm_best_v) {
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

    if (flen < 16) {
      for (int qi = 0; qi < flen; ++qi) {
        int u = (int)sm_q[qi];
        int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
        for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
          int ni = v_nets[vi];
          if (ni < 0) continue;
          int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
          for (int64_t p = eb; p < ee; ++p) {
            int v = e_pins[p];
            if (v < 0 || v >= n) continue;
            uint32_t bit = 1u << (v & 31);
            int widx = v >> 5;
            if (!(sm_vis[widx] & bit)) {
              uint32_t old = atomicOr(&sm_vis[widx], bit);
              if (!(old & bit)) {
                atomicOr(&sm_nxt[widx], bit);
                atomicAdd(&sm_vis_cnt, 1);
              }
            }
          }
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
          int ni = v_nets[vi];
          if (ni < 0) continue;
          int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
          for (int64_t p = eb; p < ee; ++p) {
            int v = e_pins[p];
            if (v < 0 || v >= n) continue;
            uint32_t bit = 1u << (v & 31);
            int widx = v >> 5;
            if (!(sm_vis[widx] & bit)) {
              uint32_t old = atomicOr(&sm_vis[widx], bit);
              if (!(old & bit)) {
                atomicOr(&sm_nxt[widx], bit);
                atomicAdd(&sm_vis_cnt, 1);
              }
            }
          }
        }
      }
      __syncthreads();
      if (sm_heavy_cnt > 0 && sm_vis_cnt < n) {
        for (int qi = 0; qi < flen; ++qi) {
          if (sm_vis_cnt >= n) break;
          int u = (int)sm_q[qi];
          int64_t vb = v_ptr[u], ve = v_ptr[u + 1];
          if (ve - vb <= 128) continue;
          for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
            int ni = v_nets[vi];
            if (ni < 0) continue;
            int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
            for (int64_t p = eb; p < ee; ++p) {
              int v = e_pins[p];
              if (v < 0 || v >= n) continue;
              uint32_t bit = 1u << (v & 31);
              int widx = v >> 5;
              if (!(sm_vis[widx] & bit)) {
                uint32_t old = atomicOr(&sm_vis[widx], bit);
                if (!(old & bit)) {
                  atomicOr(&sm_nxt[widx], bit);
                  atomicAdd(&sm_vis_cnt, 1);
                }
              }
            }
          }
          __syncthreads();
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
                                      uint16_t* s0, uint16_t* s1, int64_t* sm_gain, int64_t* sm_rg,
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
  sm_rg[tid] = lw0;
  sm_rd[tid] = lw1;
  __syncthreads();
  for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sm_rg[tid] += sm_rg[tid + s];
      sm_rd[tid] += sm_rd[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    *sm_w0 = sm_rg[0];
    *sm_w1 = sm_rd[0];
  }

  int64_t lcut = 0;
  for (int ni = tid; ni < m; ni += kCtaThreads) {
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) {
      s0[ni] = 0;
      s1[ni] = 0;
      continue;
    }
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
    int c0 = 0, c1 = 0;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u < 0 || u >= n) continue;
      if (sm_part[u] == 0)
        ++c0;
      else
        ++c1;
    }
    s0[ni] = (uint16_t)c0;
    s1[ni] = (uint16_t)c1;
    if (c0 > 0 && c1 > 0) lcut += w;
    if (c0 == 1) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && sm_part[u] == 0) {
          sm_add_i64(&sm_gain[u], w);
          break;
        }
      }
    } else if (c0 == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n) sm_add_i64(&sm_gain[u], -w);
      }
    }
    if (c1 == 1) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n && sm_part[u] == 1) {
          sm_add_i64(&sm_gain[u], w);
          break;
        }
      }
    } else if (c1 == 0) {
      for (int64_t p = eb; p < ee; ++p) {
        int u = e_pins[p];
        if (u >= 0 && u < n) sm_add_i64(&sm_gain[u], -w);
      }
    }
  }
  sm_rg[tid] = lcut;
  __syncthreads();
  for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
    if (tid < s) sm_rg[tid] += sm_rg[tid + s];
    __syncthreads();
  }
  if (tid == 0) *sm_cut = sm_rg[0];
  __syncthreads();
}

__device__ void dev_cta_move_update(int n, int moved_v, int from, int to,
                                    const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr,
                                    const int* __restrict__ e_pins,
                                    const int64_t* __restrict__ v_ptr,
                                    const int* __restrict__ v_nets, const uint8_t* sm_locked,
                                    const uint8_t* sm_part, uint16_t* s0, uint16_t* s1,
                                    int64_t* sm_gain, int64_t* conn_w) {
  int tid = threadIdx.x;
  int64_t vb = v_ptr[moved_v], ve = v_ptr[moved_v + 1];
  for (int64_t vi = vb + tid; vi < ve; vi += kCtaThreads) {
    int ni = v_nets[vi];
    if (ni < 0) continue;
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) continue;
    int sf = (from == 0) ? (int)s0[ni] : (int)s1[ni];
    int st_cnt = (from == 0) ? (int)s1[ni] : (int)s0[ni];
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];

    if (conn_w != nullptr && to == 0 && s0[ni] == 0) {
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

    if (from == 0) {
      s0[ni] = (uint16_t)(sf > 0 ? sf - 1 : 0);
      s1[ni] = (uint16_t)(st_cnt + 1);
    } else {
      s1[ni] = (uint16_t)(sf > 0 ? sf - 1 : 0);
      s0[ni] = (uint16_t)(st_cnt + 1);
    }

    int sf_new = (sf > 0) ? (sf - 1) : 0;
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

__device__ void dev_cta_eval_part(int n, int m, const int* __restrict__ vw,
                                  const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr,
                                  const int* __restrict__ e_pins, const uint8_t* sm_part,
                                  int64_t* sm_rg, int64_t* sm_rd, int64_t* sm_w0, int64_t* sm_w1,
                                  int64_t* sm_cut) {
  int tid = threadIdx.x;
  int64_t lw0 = 0, lw1 = 0;
  for (int v = tid; v < n; v += kCtaThreads) {
    int64_t w = (int64_t)dev_vw(vw, v);
    if (sm_part[v] == 0)
      lw0 += w;
    else
      lw1 += w;
  }
  sm_rg[tid] = lw0;
  sm_rd[tid] = lw1;
  __syncthreads();
  for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      sm_rg[tid] += sm_rg[tid + s];
      sm_rd[tid] += sm_rd[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    *sm_w0 = sm_rg[0];
    *sm_w1 = sm_rd[0];
  }

  int64_t lcut = 0;
  for (int ni = tid; ni < m; ni += kCtaThreads) {
    int64_t w = (int64_t)e_w[ni];
    if (w <= 0) continue;
    int64_t eb = e_ptr[ni], ee = e_ptr[ni + 1];
    bool has0 = false, has1 = false;
    for (int64_t p = eb; p < ee; ++p) {
      int u = e_pins[p];
      if (u < 0 || u >= n) continue;
      if (sm_part[u] == 0)
        has0 = true;
      else
        has1 = true;
      if (has0 && has1) {
        lcut += w;
        break;
      }
    }
  }
  sm_rg[tid] = lcut;
  __syncthreads();
  for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
    if (tid < s) sm_rg[tid] += sm_rg[tid + s];
    __syncthreads();
  }
  if (tid == 0) *sm_cut = sm_rg[0];
  __syncthreads();
}

__device__ void dev_cta_fm_polish(int n, int m, int64_t tot_w, int64_t tot_pins,
                                  const int* __restrict__ vw, const int* __restrict__ e_w,
                                  const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
                                  const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
                                  double eps, uint64_t seed, int max_passes, uint8_t* sm_part,
                                  uint8_t* sm_locked, int16_t* sm_hist, int64_t* sm_gain,
                                  uint16_t* s0, uint16_t* s1, int* sm_rv, int64_t* sm_rg,
                                  int64_t* sm_rd, uint64_t* sm_rt, int64_t* sm_w0, int64_t* sm_w1,
                                  int64_t* sm_cut, int* sm_best_v, int* sm_stop, int* sm_best_step,
                                  int* sm_hist_len) {
  int tid = threadIdx.x;
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  int max_no_imp = (tot_pins <= 2000000) ? ((n / 3 > 64) ? (n / 3) : 64)
                                         : ((n / 4 < 128) ? ((n / 4 > 48) ? (n / 4) : 48) : 128);
  int zero_gain_passes = 0;

  for (int pass = 0; pass < max_passes; ++pass) {
    dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s0, s1, sm_gain, sm_rg, sm_rd,
                          sm_w0, sm_w1, sm_cut);
    for (int v = tid; v < n; v += kCtaThreads) sm_locked[v] = 0;
    __syncthreads();

    int64_t w0 = *sm_w0, w1 = *sm_w1, cur_cut = *sm_cut;
    bool init_bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    int64_t init_cut = cur_cut;
    int64_t best_cut = cur_cut;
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
      sm_rv[tid] = lv;
      sm_rg[tid] = lg;
      sm_rd[tid] = ld;
      sm_rt[tid] = lt;
      __syncthreads();

      for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
        if (tid < s) {
          int rv2 = sm_rv[tid + s];
          if (rv2 >= 0) {
            int rv1 = sm_rv[tid];
            int64_t rg1 = sm_rg[tid], rg2 = sm_rg[tid + s];
            int64_t rd1 = sm_rd[tid], rd2 = sm_rd[tid + s];
            uint64_t rt1 = sm_rt[tid], rt2 = sm_rt[tid + s];
            if (rv1 < 0 || rg2 > rg1 || (rg2 == rg1 && (rd2 < rd1 || (rd2 == rd1 && rt2 < rt1)))) {
              sm_rv[tid] = rv2;
              sm_rg[tid] = rg2;
              sm_rd[tid] = rd2;
              sm_rt[tid] = rt2;
            }
          }
        }
        __syncthreads();
      }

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
                          s0, s1, sm_gain, nullptr);
      if (*sm_stop) break;
    }

    int bstep = *sm_best_step;
    int hlen = *sm_hist_len;
    for (int k = bstep + tid; k < hlen; k += kCtaThreads) {
      sm_part[(int)sm_hist[k]] ^= 1u;
    }
    __syncthreads();

    if (tid == 0) {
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

  dev_cta_eval_part(n, m, vw, e_w, e_ptr, e_pins, sm_part, sm_rg, sm_rd, sm_w0, sm_w1, sm_cut);
}

// ---------- Kernel 1: Multi-CTA GPU Spectral (Dipole + Fiedler) + Exact Diff-Array Sweep ----------

__global__ void k_batched_spectral_init(
    int n, const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets, uint64_t base_seed,
    float* __restrict__ spec_x, int* __restrict__ spec_pins) {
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

  if (dipole) {
    int r0 = (int)(dev_mix64(b, sseed) % (uint64_t)n);
    int s0 = dev_cta_bfs_farthest(n, e_ptr, e_pins, v_ptr, v_nets, r0, sseed, sm_vis, sm_cur,
                                  sm_nxt, sm_ord, &sm_qlen, &sm_s0);
    int s1 =
        dev_cta_bfs_farthest(n, e_ptr, e_pins, v_ptr, v_nets, s0, sseed ^ 0x55aa55aa55aa55aaULL,
                             sm_vis, sm_cur, sm_nxt, sm_ord, &sm_qlen, &sm_s1);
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

__global__ void k_batched_spectral_accum(int n, int m, const int64_t* __restrict__ e_ptr,
                                         const int* __restrict__ e_pins,
                                         const float* __restrict__ inv_sz_m1,
                                         const float* __restrict__ spec_x,
                                         float* __restrict__ spec_part_num) {
  __shared__ float sm_x[kMaxCoarseN];
  __shared__ float sm_num[kMaxCoarseN];

  int g = blockIdx.x;
  int G = gridDim.x;
  int b = blockIdx.y;
  int tid = threadIdx.x;
  const float* in_x = spec_x + (size_t)b * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) {
    sm_x[v] = in_x[v];
    sm_num[v] = 0.0f;
  }
  __syncthreads();

  int gtid = g * kCtaThreads + tid;
  int gstride = G * kCtaThreads;
  for (int ni = gtid; ni < m; ni += gstride) {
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
      if (u >= 0 && u < n) atomicAdd(&sm_num[u], sc * (sum - sm_x[u]));
    }
  }
  __syncthreads();

  float* out_part = spec_part_num + ((size_t)b * (size_t)G + (size_t)g) * (size_t)n;
  for (int v = tid; v < n; v += kCtaThreads) out_part[v] = sm_num[v];
}

__global__ void k_batched_spectral_step(int n, int G, const int* __restrict__ vw,
                                        const float* __restrict__ spec_den,
                                        const int* __restrict__ spec_pins,
                                        const float* __restrict__ spec_part_num,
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
  const float* p_base = spec_part_num + (size_t)b * (size_t)G * (size_t)n;

  for (int v = tid; v < n; v += kCtaThreads) {
    float xv = x_buf[v];
    if (dipole && v == pin0) {
      xv = -1.0f;
    } else if (dipole && v == pin1) {
      xv = 1.0f;
    } else {
      float num = 0.0f;
      for (int g = 0; g < G; ++g) num += p_base[(size_t)g * (size_t)n + (size_t)v];
      float d = spec_den[v];
      if (d > 0.0f) xv = 0.5f * xv + 0.5f * (num / d);
    }
    sm_x[v] = xv;
  }
  __syncthreads();

  if (!dipole) {
    float lsw = 0.0f, lswx = 0.0f;
    for (int v = tid; v < n; v += kCtaThreads) {
      float w = (float)dev_vw(vw, v);
      lsw += w;
      lswx += w * sm_x[v];
    }
    sm_r0[tid] = lsw;
    sm_r1[tid] = lswx;
    __syncthreads();
    for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
      if (tid < s) {
        sm_r0[tid] += sm_r0[tid + s];
        sm_r1[tid] += sm_r1[tid + s];
      }
      __syncthreads();
    }
    float mean = (sm_r0[0] > 0.0f) ? (sm_r1[0] / sm_r0[0]) : 0.0f;
    float lssq = 0.0f;
    for (int v = tid; v < n; v += kCtaThreads) {
      float xv = sm_x[v] - mean;
      sm_x[v] = xv;
      lssq += xv * xv;
    }
    sm_r0[tid] = lssq;
    __syncthreads();
    for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
      if (tid < s) sm_r0[tid] += sm_r0[tid + s];
      __syncthreads();
    }
    float inv = (sm_r0[0] > 1e-20f) ? rsqrtf(sm_r0[0]) : 1.0f;
    for (int v = tid; v < n; v += kCtaThreads) sm_x[v] *= inv;
    __syncthreads();
  }

  for (int v = tid; v < n; v += kCtaThreads) x_buf[v] = sm_x[v];
}

__global__ void k_batched_spectral_finish(int n, int m, int64_t tot_w, const int* __restrict__ vw,
                                          const int* __restrict__ e_w,
                                          const int64_t* __restrict__ e_ptr,
                                          const int* __restrict__ e_pins,
                                          const float* __restrict__ spec_x, double eps,
                                          uint8_t* __restrict__ block_parts) {
  __shared__ float sm_num[kMaxCoarseN];
  __shared__ int64_t sm_diff[kMaxCoarseN];
  __shared__ int16_t sm_ord[kMaxCoarseN];
  __shared__ int16_t sm_pos[kMaxCoarseN];
  __shared__ int sm_split;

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
      }
      if ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6) {
        if (best_idx < 0 || cut < best_sw_cut || (cut == best_sw_cut && imb < best_sw_imb)) {
          best_idx = i;
          best_sw_cut = cut;
          best_sw_imb = imb;
        }
      }
    }
    sm_split = (best_idx >= 0) ? best_idx : closest_idx;
  }
  __syncthreads();

  int split_idx = sm_split;
  uint8_t* out_p = block_parts + (size_t)b * (size_t)n;
  for (int i = tid; i < n; i += kCtaThreads) {
    out_p[(int)sm_ord[i]] = (i <= split_idx) ? 0u : 1u;
  }
}

// ---------- Kernel 2: Batched GPU GGGP + Exact Sequential 2-Way FM ----------

__global__ void k_batched_coarsest_solve(
    int n, int m, int K_spec, int fm_passes_gggp, int64_t tot_w, int64_t tot_pins,
    const int* __restrict__ vw, const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const double* __restrict__ w_pow4,
    const double* __restrict__ inv_w_pow4, double eps, uint64_t base_seed,
    uint16_t* __restrict__ d_s0, uint16_t* __restrict__ d_s1, int64_t* __restrict__ d_conn_w,
    uint8_t* __restrict__ block_parts, int64_t* __restrict__ block_cut,
    int64_t* __restrict__ block_w0, int64_t* __restrict__ block_w1) {
  __shared__ uint8_t sm_part[kMaxCoarseN];
  __shared__ uint8_t sm_locked[kMaxCoarseN];
  __shared__ int16_t sm_hist[kMaxCoarseN];
  __shared__ int64_t sm_gain[kMaxCoarseN];
  __shared__ uint32_t sm_vis[64];
  __shared__ uint32_t sm_cur[64];
  __shared__ uint32_t sm_nxt[64];
  __shared__ int sm_rv[kCtaThreads];
  __shared__ int64_t sm_rg[kCtaThreads];
  __shared__ int64_t sm_rd[kCtaThreads];
  __shared__ uint64_t sm_rt[kCtaThreads];
  __shared__ uint8_t sm_rf[kCtaThreads];
  __shared__ double sm_rs[kCtaThreads];
  __shared__ int64_t sm_w0, sm_w1, sm_cut;
  __shared__ int sm_best_v, sm_qlen, sm_stop, sm_best_step, sm_hist_len;

  int b = blockIdx.x;
  int tid = threadIdx.x;
  uint16_t* s0 = d_s0 + (size_t)b * (size_t)((m > 0) ? m : 1);
  uint16_t* s1 = d_s1 + (size_t)b * (size_t)((m > 0) ? m : 1);
  int64_t* conn_w = d_conn_w + (size_t)b * (size_t)n;
  uint8_t* b_part = block_parts + (size_t)b * (size_t)n;

  uint64_t bseed = base_seed ^ ((uint64_t)(b + 101) * 0xbf58476d1ce4e5b9ULL);

  if (b < K_spec) {
    for (int v = tid; v < n; v += kCtaThreads) sm_part[v] = b_part[v];
    __syncthreads();
  } else {
    int gi = b - K_spec;
    int r0 = (int)(dev_mix64(gi, bseed) % (uint64_t)n);
    int start_v = r0;
    if ((gi & 1) == 0) {
      start_v = dev_cta_bfs_farthest(n, e_ptr, e_pins, v_ptr, v_nets, r0, bseed, sm_vis, sm_cur,
                                     sm_nxt, sm_hist, &sm_qlen, &sm_best_v);
    }
    int variant = ((gi % 3) == 2) ? 1 : 0;

    for (int v = tid; v < n; v += kCtaThreads) {
      sm_part[v] = (v == start_v) ? 0u : 1u;
      sm_locked[v] = 0u;
      conn_w[v] = 0;
    }
    __syncthreads();

    dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s0, s1, sm_gain, sm_rg, sm_rd,
                          &sm_w0, &sm_w1, &sm_cut);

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
      sm_rv[tid] = lv;
      sm_rf[tid] = lfront;
      sm_rs[tid] = lsc;
      sm_rd[tid] = lcw;
      sm_rt[tid] = lt;
      __syncthreads();

      for (int s = kCtaThreads >> 1; s > 0; s >>= 1) {
        if (tid < s) {
          int rv2 = sm_rv[tid + s];
          if (rv2 >= 0) {
            int rv1 = sm_rv[tid];
            uint8_t f1 = sm_rf[tid], f2 = sm_rf[tid + s];
            double s1v = sm_rs[tid], s2v = sm_rs[tid + s];
            int64_t c1 = sm_rd[tid], c2 = sm_rd[tid + s];
            uint64_t t1 = sm_rt[tid], t2 = sm_rt[tid + s];
            bool take = false;
            if (rv1 < 0 || (f2 && !f1) || (f1 == f2 && s2v > s1v + 1e-9)) {
              take = true;
            } else if (f1 == f2 && fabs(s2v - s1v) <= 1e-9) {
              if (c2 > c1 || (c2 == c1 && t2 < t1)) take = true;
            }
            if (take) {
              sm_rv[tid] = rv2;
              sm_rf[tid] = f2;
              sm_rs[tid] = s2v;
              sm_rd[tid] = c2;
              sm_rt[tid] = t2;
            }
          }
        }
        __syncthreads();
      }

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
                          s0, s1, sm_gain, conn_w);
    }
  }

  int fm_passes = (b < K_spec) ? (fm_passes_gggp + 2) : fm_passes_gggp;
  dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, bseed,
                    fm_passes, sm_part, sm_locked, sm_hist, sm_gain, s0, s1, sm_rv, sm_rg, sm_rd,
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

__global__ void k_select_topk_blocks(int B, int K_top, int64_t tot_w, double eps,
                                     const int64_t* __restrict__ block_cut,
                                     const int64_t* __restrict__ block_w0,
                                     const int64_t* __restrict__ block_w1,
                                     int* __restrict__ top_idx) {
  if (threadIdx.x != 0) return;
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  bool used[128];
  for (int b = 0; b < B && b < 128; ++b) used[b] = false;
  for (int t = 0; t < K_top; ++t) {
    int best_b = -1;
    bool best_bal = false;
    int64_t best_cut = INT64_MAX;
    int64_t best_imb = INT64_MAX;
    for (int b = 0; b < B && b < 128; ++b) {
      if (used[b]) continue;
      int64_t w0 = block_w0[b], w1 = block_w1[b], c = block_cut[b];
      bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
      int64_t imb = dev_abs64(w0 - w1);
      if (best_b < 0 || is_better_part(bal, c, imb, best_bal, best_cut, best_imb)) {
        best_b = b;
        best_bal = bal;
        best_cut = c;
        best_imb = imb;
      }
    }
    if (best_b < 0) best_b = 0;
    used[best_b] = true;
    top_idx[t] = best_b;
  }
}

__device__ void dev_cta_pair_swap(int n, int m, int64_t tot_w, int max_iters,
                                  const int* __restrict__ vw, const int* __restrict__ e_w,
                                  const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
                                  const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets,
                                  double eps, uint8_t* sm_part, uint8_t* sm_locked,
                                  int64_t* sm_gain, uint16_t* s0, uint16_t* s1, int8_t* sm_c1_idx,
                                  int* sm_c0, int* sm_c1, int64_t* sm_pen, int64_t* sm_rg,
                                  int64_t* sm_rd, int64_t* sm_w0, int64_t* sm_w1, int64_t* sm_cut,
                                  int* sm_k0, int* sm_k1, int* sm_best_u, int* sm_best_v,
                                  int64_t* sm_best_dg, int64_t* sm_best_imb, int* sm_stop) {
  int tid = threadIdx.x;
  double cap = (1.0 + eps) * (double)tot_w / 2.0;
  for (int v = tid; v < n; v += kCtaThreads) sm_locked[v] = 0u;
  __syncthreads();

  dev_cta_init_fm_state(n, m, vw, e_w, e_ptr, e_pins, sm_part, s0, s1, sm_gain, sm_rg, sm_rd, sm_w0,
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
        int64_t pen = ((s0[ni] == 1) ? w : 0LL) + ((s1[ni] == 1) ? w : 0LL);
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
      }
    }
    __syncthreads();
    if (*sm_stop) break;

    dev_cta_move_update(n, *sm_best_u, 0, 1, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                        s0, s1, sm_gain, nullptr);
    if (tid == 0) sm_part[*sm_best_v] = 0u;
    __syncthreads();
    dev_cta_move_update(n, *sm_best_v, 1, 0, e_w, e_ptr, e_pins, v_ptr, v_nets, sm_locked, sm_part,
                        s0, s1, sm_gain, nullptr);
  }

  dev_cta_eval_part(n, m, vw, e_w, e_ptr, e_pins, sm_part, sm_rg, sm_rd, sm_w0, sm_w1, sm_cut);
}

__global__ void k_batched_deep_polish(
    int n, int m, int64_t tot_w, int64_t tot_pins, int deep_fm_passes, int n_kicks, int pair_iters,
    bool from_locked_part, const int* __restrict__ locked_in_part, const int* __restrict__ top_idx,
    const uint8_t* __restrict__ src_block_parts, const int* __restrict__ vw,
    const int* __restrict__ e_w, const int64_t* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ v_ptr, const int* __restrict__ v_nets, double eps,
    uint64_t base_seed, uint16_t* __restrict__ d_s0, uint16_t* __restrict__ d_s1,
    uint8_t* __restrict__ out_parts, int64_t* __restrict__ out_cut, int64_t* __restrict__ out_w0,
    int64_t* __restrict__ out_w1) {
  __shared__ uint8_t sm_part[kMaxCoarseN];
  __shared__ uint8_t sm_locked[kMaxCoarseN];
  __shared__ int16_t sm_hist[kMaxCoarseN];
  __shared__ int64_t sm_gain[kMaxCoarseN];
  __shared__ int8_t sm_c1_idx[kMaxCoarseN];
  __shared__ int sm_c0[kTopPairSide];
  __shared__ int sm_c1[kTopPairSide];
  __shared__ int64_t sm_pen[kTopPairSide];
  __shared__ int sm_rv[kCtaThreads];
  __shared__ int64_t sm_rg[kCtaThreads];
  __shared__ int64_t sm_rd[kCtaThreads];
  __shared__ uint64_t sm_rt[kCtaThreads];
  __shared__ int64_t sm_w0, sm_w1, sm_cut, sm_best_dg, sm_best_imb;
  __shared__ int sm_best_u, sm_best_v, sm_stop, sm_best_step, sm_hist_len, sm_k0, sm_k1;
  __shared__ int64_t sm_saved_cut, sm_saved_w0, sm_saved_w1;

  int t = blockIdx.x;
  int tid = threadIdx.x;
  uint16_t* s0 = d_s0 + (size_t)t * (size_t)((m > 0) ? m : 1);
  uint16_t* s1 = d_s1 + (size_t)t * (size_t)((m > 0) ? m : 1);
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
                    deep_fm_passes, sm_part, sm_locked, sm_hist, sm_gain, s0, s1, sm_rv, sm_rg,
                    sm_rd, sm_rt, &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step,
                    &sm_hist_len);
  dev_cta_pair_swap(n, m, tot_w, pair_iters, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, sm_part,
                    sm_locked, sm_gain, s0, s1, sm_c1_idx, sm_c0, sm_c1, sm_pen, sm_rg, sm_rd,
                    &sm_w0, &sm_w1, &sm_cut, &sm_k0, &sm_k1, &sm_best_u, &sm_best_v, &sm_best_dg,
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
                      sm_part, sm_locked, sm_hist, sm_gain, s0, s1, sm_rv, sm_rg, sm_rd, sm_rt,
                      &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step, &sm_hist_len);
    dev_cta_fm_polish(n, m, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, ks + 17ULL,
                      kick_fm, sm_part, sm_locked, sm_hist, sm_gain, s0, s1, sm_rv, sm_rg, sm_rd,
                      sm_rt, &sm_w0, &sm_w1, &sm_cut, &sm_best_v, &sm_stop, &sm_best_step,
                      &sm_hist_len);
    dev_cta_pair_swap(n, m, tot_w, pair_iters, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, sm_part,
                      sm_locked, sm_gain, s0, s1, sm_c1_idx, sm_c0, sm_c1, sm_pen, sm_rg, sm_rd,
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
  int n = rep->n;
  int m = (int)rep->owned_ids.len;
  int64_t tot_pins = (int64_t)rep->owned_data.len;

  if (rep->inc_ptr.len < (size_t)n + 1) {
    if (!device_build_incidence(self_dc, rep)) return false;
  }
  if (!rep->part.ensure((size_t)n)) return false;

  // Build compact GPU-resident coarsest view in HBM
  ScratchBuf<int> d_ew, d_eid_to_idx, d_v_nets;
  ScratchBuf<float> d_inv_sz_m1, d_spec_den;
  ScratchBuf<double> d_w_pow4, d_inv_w_pow4;
  ScratchBuf<int64_t> d_tot_w;

  if (!d_w_pow4.ensure((size_t)n, st) || !d_inv_w_pow4.ensure((size_t)n, st) ||
      !d_spec_den.ensure((size_t)n, st) || !d_tot_w.ensure(1, st) ||
      cudaMemsetAsync(d_spec_den.ptr, 0, (size_t)n * sizeof(float), st) != cudaSuccess) {
    return false;
  }

  k_sum_vw_and_pow4<<<1, kCtaThreads, 0, st>>>(n, rep->vw.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr,
                                               d_tot_w.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int64_t tot_w = 0;
  if (cudaMemcpyAsync(&tot_w, d_tot_w.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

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
        rep->owned_data.ptr, d_ew.ptr, d_eid_to_idx.ptr, d_inv_sz_m1.ptr, d_spec_den.ptr);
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
  d_eid_to_idx.reset();

  // Select CTA batch count B and pass counts within a 64 MiB shared scratch budget
  size_t bytes_per_block = (size_t)m_alloc * 2 * sizeof(uint16_t) + (size_t)n * sizeof(int64_t);
  size_t b_cap = (tot_pins > 500000) ? 16 : ((tot_pins > 100000) ? 32 : 128);
  int B = (int)std::min<size_t>(
      b_cap, std::max<size_t>(8, (64ULL << 20) / std::max<size_t>(1, bytes_per_block)));

  int fm_passes_gggp = (tot_pins > 500000) ? 2 : ((tot_pins > 100000) ? 3 : 4);
  int deep_fm_passes = (tot_pins > 500000) ? 4 : ((tot_pins > 100000) ? 6 : 8);
  int n_kicks = (tot_pins > 100000) ? 1 : 2;
  int pair_iters = (tot_pins > 500000) ? 12 : 32;
  int ktop_cap = (tot_pins > 500000) ? 2 : ((tot_pins > 100000) ? 4 : 8);
  int K_top = locked_part ? std::min(ktop_cap * 2, B) : std::min(ktop_cap, B);
  int s_blocks = locked_part ? K_top : B;

  ScratchBuf<uint16_t> d_s0, d_s1;
  ScratchBuf<uint8_t> d_polish_parts;
  ScratchBuf<int64_t> d_polish_cut, d_polish_w0, d_polish_w1, d_out_meta;
  if (!d_s0.ensure((size_t)s_blocks * (size_t)m_alloc, st) ||
      !d_s1.ensure((size_t)s_blocks * (size_t)m_alloc, st) ||
      !d_polish_parts.ensure((size_t)K_top * (size_t)n, st) ||
      !d_polish_cut.ensure((size_t)K_top, st) || !d_polish_w0.ensure((size_t)K_top, st) ||
      !d_polish_w1.ensure((size_t)K_top, st) || !d_out_meta.ensure(3, st)) {
    return false;
  }

  ScratchBuf<uint8_t> d_block_parts;
  ScratchBuf<int> d_top_idx;
  if (!locked_part) {
    int K_spec = std::min(16, std::max(2, B / 4));
    if (K_spec & 1) ++K_spec;
    if (K_spec > B) K_spec = B;
    int G_spec = (tot_pins > 500000) ? 32 : ((tot_pins > 100000) ? 8 : 2);
    int sweeps = (tot_pins <= 200000) ? 120 : ((tot_pins <= 1000000) ? 60 : 32);

    ScratchBuf<int64_t> d_conn_w, d_block_cut, d_block_w0, d_block_w1;
    ScratchBuf<float> d_spec_x, d_spec_part_num;
    ScratchBuf<int> d_spec_pins;
    if (!d_conn_w.ensure((size_t)B * (size_t)n, st) ||
        !d_block_parts.ensure((size_t)B * (size_t)n, st) || !d_block_cut.ensure((size_t)B, st) ||
        !d_block_w0.ensure((size_t)B, st) || !d_block_w1.ensure((size_t)B, st) ||
        !d_top_idx.ensure((size_t)K_top, st) ||
        !d_spec_x.ensure((size_t)K_spec * (size_t)n, st) ||
        !d_spec_part_num.ensure((size_t)K_spec * (size_t)G_spec * (size_t)n, st) ||
        !d_spec_pins.ensure((size_t)K_spec * 2, st)) {
      return false;
    }

    k_batched_spectral_init<<<K_spec, kCtaThreads, 0, st>>>(
        n, rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, seed,
        d_spec_x.ptr, d_spec_pins.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    dim3 grid_spec(G_spec, K_spec, 1);
    for (int it = 0; it < sweeps; ++it) {
      k_batched_spectral_accum<<<grid_spec, kCtaThreads, 0, st>>>(
          n, m, rep->owned_ptr.ptr, rep->owned_data.ptr, d_inv_sz_m1.ptr, d_spec_x.ptr,
          d_spec_part_num.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      k_batched_spectral_step<<<K_spec, kCtaThreads, 0, st>>>(
          n, G_spec, rep->vw.ptr, d_spec_den.ptr, d_spec_pins.ptr, d_spec_part_num.ptr,
          d_spec_x.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    k_batched_spectral_finish<<<K_spec, kCtaThreads, 0, st>>>(
        n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_spec_x.ptr,
        eps, d_block_parts.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    k_batched_coarsest_solve<<<B, kCtaThreads, 0, st>>>(
        n, m, K_spec, fm_passes_gggp, tot_w, tot_pins, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr,
        rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr, eps,
        seed, d_s0.ptr, d_s1.ptr, d_conn_w.ptr, d_block_parts.ptr, d_block_cut.ptr, d_block_w0.ptr,
        d_block_w1.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    k_select_topk_blocks<<<1, 1, 0, st>>>(B, K_top, tot_w, eps, d_block_cut.ptr, d_block_w0.ptr,
                                          d_block_w1.ptr, d_top_idx.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  k_batched_deep_polish<<<K_top, kCtaThreads, 0, st>>>(
      n, m, tot_w, tot_pins, deep_fm_passes, n_kicks, pair_iters, locked_part, rep->part.ptr,
      d_top_idx.ptr, d_block_parts.ptr, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr,
      rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, eps, seed, d_s0.ptr, d_s1.ptr,
      d_polish_parts.ptr, d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  k_pick_best_block<<<1, kCtaThreads, 0, st>>>(n, K_top, tot_w, eps, d_polish_parts.ptr,
                                               d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr,
                                               rep->part.ptr, d_out_meta.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int64_t meta[3] = {0, 0, 0};
  if (cudaMemcpyAsync(meta, d_out_meta.ptr, 3 * sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (out_w0) *out_w0 = meta[0];
  if (out_w1) *out_w1 = meta[1];
  if (out_cut) *out_cut = meta[2];
  rep->has_ghosts = false;
  rep->ghost_bins = 0;
  return true;
}

}  // namespace detail
}  // namespace gpu

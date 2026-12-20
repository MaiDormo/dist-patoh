#pragma once
// Shared coarsest-solver constants, CTA hypergraph primitives, and cross-TU launchers
// used by device_coarsest_gpu.cu, device_coarsest_bipartite.cu, and device_coarsest_polish.cu.

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "gpu/device_util.cuh"

namespace gpu {
namespace coarsest_internal {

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

constexpr float kSpecQ = 1048576.0f;
constexpr float kInvSpecQ = 1.0f / 1048576.0f;
constexpr int kHeavyNetThresh = 64;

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

inline __device__ int dev_cta_bfs_farthest(int n, int m, const int64_t* __restrict__ e_ptr,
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

inline __device__ void dev_cta_init_fm_state(int n, int m, const int* __restrict__ vw,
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

inline __device__ void dev_cta_move_update(int n, int moved_v, int from, int to,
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

inline __device__ void dev_cta_fm_polish(int n, int m, int64_t tot_w, int64_t tot_pins,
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


// --- Bipartite-Laplacian (FRESHPart-lite) launchers (device_coarsest_bipartite.cu) ---
void launch_fresh_init_ew(cudaStream_t st, int m, const int* e_w, float* ew_eff);

bool compute_bipartite_embedding_gpu(cudaStream_t st, int n, int m, int64_t tot_pins, int n_small,
                                     const int* d_small, int n_heavy, const int* d_heavy,
                                     int n_iters, uint64_t seed, const int64_t* e_ptr,
                                     const int* e_pins, const int64_t* v_ptr, const int* v_nets,
                                     const float* ew_eff, float* d_X_out);

bool normalize_and_apply_weights_gpu(cudaStream_t st, int m, const int* d_ew,
                                     const float* d_raw_w, float* d_ew_out);

void launch_fresh_spherical_kmeans(cudaStream_t st, int n, uint64_t seed, const float* X,
                                   float* xhat_buf, uint8_t* ray_out, float* centers_out);

void launch_fresh_geo_weights(cudaStream_t st, int n, int m, const int* e_w, const int64_t* e_ptr,
                              const int* e_pins, const uint8_t* ray, uint8_t* net_ray_span,
                              float* raw_wg);

void launch_fresh_make_projs(cudaStream_t st, int grid_p, int n, int n_projs, int offset_p,
                             uint64_t seed, const float* X, const float* centers,
                             float* proj_x_out);

void launch_copy_selected_parts(cudaStream_t st, int K_sel, int n, int dst_off,
                                const int* sel_idx, const uint8_t* src_parts,
                                uint8_t* dst_parts);

void launch_fresh_select_diverse(cudaStream_t st, int n, int B, int max_div, int64_t tot_w,
                                 double eps, const uint8_t* parts, const int64_t* cuts,
                                 const int64_t* w0s, const int64_t* w1s, int* out_idx,
                                 int* out_cnt);

void launch_fresh_search_weights(cudaStream_t st, int n, int m, const int* e_w,
                                 const int64_t* e_ptr, const int* e_pins,
                                 const uint8_t* net_ray_span, const uint8_t* parts,
                                 const int* div_idx, const int* div_cnt_ptr, float* raw_ws);

// --- Batched GGGP, Top-K Selection & Deep Polish launchers (device_coarsest_polish.cu) ---
void launch_batched_coarsest_solve(
    cudaStream_t st, int grid_blocks, int n, int m, int K_spec, int B_base, int fm_passes_gggp,
    int64_t tot_w, int64_t tot_pins, const int* vw, const int* e_w, const int64_t* e_ptr,
    const int* e_pins, const int64_t* v_ptr, const int* v_nets, const double* w_pow4,
    const double* inv_w_pow4, double eps, uint64_t base_seed, uint64_t fresh_seed,
    unsigned int* bfs_seen, uint32_t* d_s01, int64_t* d_conn_w, uint8_t* block_parts,
    int64_t* block_cut, int64_t* block_w0, int64_t* block_w1);

void launch_select_topk_blocks(cudaStream_t st, int n, int B, int K_top, int64_t tot_w, double eps,
                               const uint8_t* parts, const int64_t* block_cut,
                               const int64_t* block_w0, const int64_t* block_w1, int* top_idx);

void launch_batched_deep_polish(
    cudaStream_t st, int K_top, int n, int m, int64_t tot_w, int64_t tot_pins, int deep_fm_passes,
    int n_kicks, int pair_iters, bool from_locked_part, const int* locked_in_part,
    const int* top_idx, const uint8_t* src_block_parts, const int* vw, const int* e_w,
    const int64_t* e_ptr, const int* e_pins, const int64_t* v_ptr, const int* v_nets, double eps,
    uint64_t base_seed, uint32_t* d_s01, uint8_t* out_parts, int64_t* out_cut, int64_t* out_w0,
    int64_t* out_w1);

void launch_pick_best_block(cudaStream_t st, int n, int K_top, int64_t tot_w, double eps,
                            const uint8_t* parts, const int64_t* cuts, const int64_t* w0s,
                            const int64_t* w1s, int* out_part, int64_t* out_meta);

}  // namespace coarsest_internal
}  // namespace gpu

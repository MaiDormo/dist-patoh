#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "gpu/device_coarsest_internal.cuh"

namespace gpu {
namespace coarsest_internal {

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

void launch_batched_coarsest_solve(
    cudaStream_t st, int grid_blocks, int n, int m, int K_spec, int B_base, int fm_passes_gggp,
    int64_t tot_w, int64_t tot_pins, const int* vw, const int* e_w, const int64_t* e_ptr,
    const int* e_pins, const int64_t* v_ptr, const int* v_nets, const double* w_pow4,
    const double* inv_w_pow4, double eps, uint64_t base_seed, uint64_t fresh_seed,
    unsigned int* bfs_seen, uint32_t* d_s01, int64_t* d_conn_w, uint8_t* block_parts,
    int64_t* block_cut, int64_t* block_w0, int64_t* block_w1) {
  k_batched_coarsest_solve<<<grid_blocks, kCtaThreads, 0, st>>>(
      n, m, K_spec, B_base, fm_passes_gggp, tot_w, tot_pins, vw, e_w, e_ptr, e_pins, v_ptr, v_nets,
      w_pow4, inv_w_pow4, eps, base_seed, fresh_seed, bfs_seen, d_s01, d_conn_w, block_parts,
      block_cut, block_w0, block_w1);
}

void launch_select_topk_blocks(cudaStream_t st, int n, int B, int K_top, int64_t tot_w, double eps,
                               const uint8_t* parts, const int64_t* block_cut,
                               const int64_t* block_w0, const int64_t* block_w1, int* top_idx) {
  k_select_topk_blocks<<<1, kCtaThreads, 0, st>>>(n, B, K_top, tot_w, eps, parts, block_cut,
                                                  block_w0, block_w1, top_idx);
}

void launch_batched_deep_polish(
    cudaStream_t st, int K_top, int n, int m, int64_t tot_w, int64_t tot_pins, int deep_fm_passes,
    int n_kicks, int pair_iters, bool from_locked_part, const int* locked_in_part,
    const int* top_idx, const uint8_t* src_block_parts, const int* vw, const int* e_w,
    const int64_t* e_ptr, const int* e_pins, const int64_t* v_ptr, const int* v_nets, double eps,
    uint64_t base_seed, uint32_t* d_s01, uint8_t* out_parts, int64_t* out_cut, int64_t* out_w0,
    int64_t* out_w1) {
  k_batched_deep_polish<<<K_top, kCtaThreads, 0, st>>>(
      n, m, tot_w, tot_pins, deep_fm_passes, n_kicks, pair_iters, from_locked_part, locked_in_part,
      top_idx, src_block_parts, vw, e_w, e_ptr, e_pins, v_ptr, v_nets, eps, base_seed, d_s01,
      out_parts, out_cut, out_w0, out_w1);
}

void launch_pick_best_block(cudaStream_t st, int n, int K_top, int64_t tot_w, double eps,
                            const uint8_t* parts, const int64_t* cuts, const int64_t* w0s,
                            const int64_t* w1s, int* out_part, int64_t* out_meta) {
  k_pick_best_block<<<1, kCtaThreads, 0, st>>>(n, K_top, tot_w, eps, parts, cuts, w0s, w1s,
                                               out_part, out_meta);
}

}  // namespace coarsest_internal
}  // namespace gpu

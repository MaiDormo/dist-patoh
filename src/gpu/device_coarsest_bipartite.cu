#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "gpu/device_coarsest_internal.cuh"

namespace gpu {
namespace coarsest_internal {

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

void launch_fresh_init_ew(cudaStream_t st, int m, const int* e_w, float* ew_eff) {
  k_fresh_init_ew<<<grid_for(m), kBlockSize, 0, st>>>(m, e_w, ew_eff);
}

void launch_fresh_spherical_kmeans(cudaStream_t st, int n, uint64_t seed, const float* X,
                                   float* xhat_buf, uint8_t* ray_out, float* centers_out) {
  k_fresh_spherical_kmeans<<<1, kCtaThreads, 0, st>>>(n, seed, X, xhat_buf, ray_out, centers_out);
}

void launch_fresh_geo_weights(cudaStream_t st, int n, int m, const int* e_w, const int64_t* e_ptr,
                              const int* e_pins, const uint8_t* ray, uint8_t* net_ray_span,
                              float* raw_wg) {
  k_fresh_geo_weights<<<grid_for(m), kBlockSize, 0, st>>>(n, m, e_w, e_ptr, e_pins, ray,
                                                          net_ray_span, raw_wg);
}

void launch_fresh_make_projs(cudaStream_t st, int grid_p, int n, int n_projs, int offset_p,
                             uint64_t seed, const float* X, const float* centers,
                             float* proj_x_out) {
  k_fresh_make_projs<<<grid_p, kCtaThreads, 0, st>>>(n, n_projs, offset_p, seed, X, centers,
                                                     proj_x_out);
}

void launch_copy_selected_parts(cudaStream_t st, int K_sel, int n, int dst_off,
                                const int* sel_idx, const uint8_t* src_parts,
                                uint8_t* dst_parts) {
  k_copy_selected_parts<<<K_sel, kCtaThreads, 0, st>>>(n, K_sel, dst_off, sel_idx, src_parts,
                                                       dst_parts);
}

void launch_fresh_select_diverse(cudaStream_t st, int n, int B, int max_div, int64_t tot_w,
                                 double eps, const uint8_t* parts, const int64_t* cuts,
                                 const int64_t* w0s, const int64_t* w1s, int* out_idx,
                                 int* out_cnt) {
  k_fresh_select_diverse<<<1, kCtaThreads, 0, st>>>(n, B, max_div, tot_w, eps, parts, cuts, w0s,
                                                    w1s, out_idx, out_cnt);
}

void launch_fresh_search_weights(cudaStream_t st, int n, int m, const int* e_w,
                                 const int64_t* e_ptr, const int* e_pins,
                                 const uint8_t* net_ray_span, const uint8_t* parts,
                                 const int* div_idx, const int* div_cnt_ptr, float* raw_ws) {
  k_fresh_search_weights<<<grid_for(m), kBlockSize, 0, st>>>(n, m, e_w, e_ptr, e_pins, net_ray_span,
                                                             parts, div_idx, div_cnt_ptr, raw_ws);
}

}  // namespace coarsest_internal
}  // namespace gpu

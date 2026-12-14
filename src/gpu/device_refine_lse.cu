#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>

#include "gpu/device_contract.hpp"
#include "gpu/device_refine_lse.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace {

constexpr int kLseSteps = 30;
constexpr int kLseThresholds = 17;
constexpr float kLseTauEnd = 0.05f;
constexpr float kLseStep = 0.2f;
constexpr float kLseClamp = 0.1f;
constexpr float kLseLambda = 4.0f;
constexpr int kLseBlock = 256;

bool launch_ok(const char* what) {
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return true;
  std::fprintf(stderr, "[LSE] %s: %s\n", what, cudaGetErrorString(err));
  return false;
}

__device__ __forceinline__ float lse_warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float lse_warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ double lse_warp_sum_d(double v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// All 256 threads of the CTA must call these.
__device__ float lse_block_max(float v) {
  __shared__ float sm[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = lse_warp_max(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < 8) ? sm[lane] : -1.0e30f;
    v = lse_warp_max(v);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  float res = sm[0];
  __syncthreads();
  return res;
}

__device__ float lse_block_sum(float v) {
  __shared__ float sm[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = lse_warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < 8) ? sm[lane] : 0.f;
    v = lse_warp_sum(v);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  float res = sm[0];
  __syncthreads();
  return res;
}

__device__ double lse_block_sum_d(double v) {
  __shared__ double sm[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  v = lse_warp_sum_d(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < 8) ? sm[lane] : 0.0;
    v = lse_warp_sum_d(v);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  double res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ int lse_pin_li(int gid, int v_lo, int loc) {
  int li = gid - v_lo;
  return ((unsigned)li < (unsigned)loc) ? li : -1;
}

__global__ void k_lse_init_x(int loc, const int* __restrict__ part, float* __restrict__ x) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  x[li] = (part[li] != 0) ? 1.f : 0.f;
}

__global__ void k_lse_owned(int n_owned, int n_loc_nets, int v_lo, int loc, float inv_tau,
                            const int64_t* __restrict__ owned_ptr, const int* __restrict__ owned_data,
                            const int* __restrict__ owned_loc_net, const float* __restrict__ x,
                            float* __restrict__ max_pos, float* __restrict__ sum_pos,
                            float* __restrict__ max_neg, float* __restrict__ sum_neg) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int ln = owned_loc_net ? owned_loc_net[i] : -1;
  if (ln < 0 || ln >= n_loc_nets) return;
  int64_t b = owned_ptr[i];
  int64_t e = owned_ptr[i + 1];
  float mx = -1.0e30f;
  float mn = -1.0e30f;
  int cnt = 0;
  for (int64_t p = b; p < e; ++p) {
    int li = lse_pin_li(owned_data[p], v_lo, loc);
    if (li < 0) continue;
    float xv = x[li];
    mx = fmaxf(mx, xv);
    mn = fmaxf(mn, -xv);
    ++cnt;
  }
  if (cnt == 0) {
    sum_pos[ln] = 0.f;
    sum_neg[ln] = 0.f;
    return;
  }
  float sp = 0.f;
  float sn = 0.f;
  for (int64_t p = b; p < e; ++p) {
    int li = lse_pin_li(owned_data[p], v_lo, loc);
    if (li < 0) continue;
    float xv = x[li];
    sp += expf((xv - mx) * inv_tau);
    sn += expf((-xv - mn) * inv_tau);
  }
  max_pos[ln] = mx;
  max_neg[ln] = mn;
  sum_pos[ln] = sp;
  sum_neg[ln] = sn;
}

__global__ void k_lse_hub(int n_hubs, int n_loc_nets, int v_lo, int loc, float inv_tau,
                          const int64_t* __restrict__ hub_ptr, const int* __restrict__ hub_data,
                          const int* __restrict__ hub_loc_net, const float* __restrict__ x,
                          float* __restrict__ max_pos, float* __restrict__ sum_pos,
                          float* __restrict__ max_neg, float* __restrict__ sum_neg) {
  int h = (int)blockIdx.x;
  if (h >= n_hubs) return;
  int ln = hub_loc_net ? hub_loc_net[h] : -1;
  bool live = (ln >= 0 && ln < n_loc_nets);
  int64_t b = 0;
  int64_t e = 0;
  if (live) {
    b = hub_ptr[h];
    e = hub_ptr[h + 1];
  }
  float mx = -1.0e30f;
  float mn = -1.0e30f;
  for (int64_t p = b + threadIdx.x; live && p < e; p += blockDim.x) {
    int li = lse_pin_li(hub_data[p], v_lo, loc);
    if (li < 0) continue;
    float xv = x[li];
    mx = fmaxf(mx, xv);
    mn = fmaxf(mn, -xv);
  }
  mx = lse_block_max(mx);
  mn = lse_block_max(mn);
  float sp = 0.f;
  float sn = 0.f;
  if (mx > -1.0e20f) {
    for (int64_t p = b + threadIdx.x; live && p < e; p += blockDim.x) {
      int li = lse_pin_li(hub_data[p], v_lo, loc);
      if (li < 0) continue;
      float xv = x[li];
      sp += expf((xv - mx) * inv_tau);
      sn += expf((-xv - mn) * inv_tau);
    }
  }
  sp = lse_block_sum(sp);
  sn = lse_block_sum(sn);
  if (threadIdx.x == 0 && live) {
    if (mx < -1.0e20f) {
      sum_pos[ln] = 0.f;
      sum_neg[ln] = 0.f;
    } else {
      max_pos[ln] = mx;
      max_neg[ln] = mn;
      sum_pos[ln] = sp;
      sum_neg[ln] = sn;
    }
  }
}

__global__ void k_lse_sum_wx(int loc, const float* __restrict__ x, const int* __restrict__ vw,
                             double* __restrict__ blk_acc) {
  double local = 0.0;
  int stride = blockDim.x * gridDim.x;
  for (int li = blockIdx.x * blockDim.x + threadIdx.x; li < loc; li += stride) {
    int w = (vw && vw[li] > 0) ? vw[li] : 1;
    double xv = x ? (double)x[li] : 1.0;
    local += (double)w * xv;
  }
  double tot = lse_block_sum_d(local);
  if (threadIdx.x == 0) blk_acc[blockIdx.x] = tot;
}

__global__ void k_lse_reduce_f64_det(int n, const double* __restrict__ blk_in,
                                     double* __restrict__ out_sum) {
  double local = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += blk_in[i];
  double tot = lse_block_sum_d(local);
  if (threadIdx.x == 0) *out_sum = tot;
}

__global__ void k_lse_reduce_bal_coeff(int n, const double* __restrict__ blk_in,
                                       const double* __restrict__ tot_w_ptr, float lambda,
                                       float* __restrict__ out_coeff) {
  double local = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += blk_in[i];
  double tot = lse_block_sum_d(local);
  if (threadIdx.x == 0) {
    double raw_tot = *tot_w_ptr;
    double total_w = (raw_tot > 0.0) ? raw_tot : 1.0;
    double target = 0.5 * raw_tot;
    *out_coeff = (float)((double)lambda * (tot - target) / total_w);
  }
}

__global__ void k_lse_step(int loc, int n_loc_nets, float inv_tau,
                           const float* __restrict__ bal_coeff_ptr,
                           const float* __restrict__ x, const int* __restrict__ vw,
                           const int64_t* __restrict__ inc_ptr, const int* __restrict__ inc_loc_net,
                           const int* __restrict__ loc_net_w, int unit_net_w,
                           const float* __restrict__ max_pos, const float* __restrict__ sum_pos,
                           const float* __restrict__ max_neg, const float* __restrict__ sum_neg,
                           float* __restrict__ x_out) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  float xv = x[li];
  float grad = 0.f;
  int deg = 0;
  int64_t nb = inc_ptr[li];
  int64_t ne = inc_ptr[li + 1];
  for (int64_t p = nb; p < ne; ++p) {
    int ln = inc_loc_net[p];
    if (ln < 0 || ln >= n_loc_nets) continue;
    float sep = sum_pos[ln];
    float sen = sum_neg[ln];
    if (!(sep > 0.f) || !(sen > 0.f)) continue;
    float sp = expf((xv - max_pos[ln]) * inv_tau) / sep;
    float sm = expf((-xv - max_neg[ln]) * inv_tau) / sen;
    float w = 1.f;
    if (!unit_net_w && loc_net_w) {
      w = (float)loc_net_w[ln];
      if (w < 1.f) w = 1.f;
    }
    grad += w * (sp - sm);
    ++deg;
  }
  int wv = (vw && vw[li] > 0) ? vw[li] : 1;
  grad += (*bal_coeff_ptr) * (float)wv;
  float inv_deg = 1.f / (float)(deg > 0 ? deg : 1);
  float delta = kLseStep * grad * inv_deg;
  if (delta > kLseClamp) delta = kLseClamp;
  if (delta < -kLseClamp) delta = -kLseClamp;
  float xn = xv - delta;
  if (xn < 0.f) xn = 0.f;
  if (xn > 1.f) xn = 1.f;
  x_out[li] = xn;
}

__global__ void k_lse_motion(int loc, const float* __restrict__ x, const int* __restrict__ part,
                             double* __restrict__ blk_sum_x, int* __restrict__ n_move) {
  double local = 0.0;
  int moved = 0;
  int stride = blockDim.x * gridDim.x;
  for (int li = blockIdx.x * blockDim.x + threadIdx.x; li < loc; li += stride) {
    float xv = x[li];
    local += (double)xv;
    float x0 = (part[li] != 0) ? 1.f : 0.f;
    if (fabsf(xv - x0) > 0.02f) ++moved;
  }
  double tot = lse_block_sum_d(local);
  // Reuse the double reduction's sync pattern for the counter via shared in a second pass.
  __shared__ int smi[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    moved += __shfl_xor_sync(0xffffffffu, moved, off);
  }
  if (lane == 0) smi[wid] = moved;
  __syncthreads();
  if (wid == 0) {
    int v = (lane < 8) ? smi[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) smi[0] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    blk_sum_x[blockIdx.x] = tot;
    atomicAdd(n_move, smi[0]);
  }
}

__global__ void k_lse_threshold(int loc, float thr, const float* __restrict__ x,
                                int* __restrict__ part) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  part[li] = (x[li] >= thr) ? 1 : 0;
}

bool weights_balanced(int64_t w0, int64_t w1, double eps) {
  double cap = (1.0 + eps) * (double)(w0 + w1) / 2.0 + 1e-6;
  return (double)w0 <= cap && (double)w1 <= cap;
}

int sum_blocks(int loc) {
  int blocks = detail::grid_for((int64_t)loc);
  if (blocks > 2048) blocks = 2048;
  if (blocks < 1) blocks = 1;
  return blocks;
}

}  // namespace

bool device_lse_range_refine(const DeviceComm& dc, DeviceDistGraph* g, const RefineParams& params,
                             LseRangeResult* out) {
  LseRangeResult local;
  if (!out) out = &local;
  *out = LseRangeResult{};
  if (!g) return false;
  if (dc.nranks != 1) {
    out->skip = "nranks";
    return true;
  }
  if (g->n <= 1) {
    out->ran = true;
    out->balanced = true;
    return true;
  }
  if (!device_ensure_net_plans(dc, g)) return false;

  cudaStream_t st = dc.stream;
  int v_lo = 0;
  int loc = 0;
  if (!detail::graph_v_range(st, *g, dc.rank, &v_lo, nullptr, &loc)) return false;
  if (loc <= 0) {
    out->ran = true;
    out->balanced = true;
    return true;
  }
  if (g->inc_ptr.len < (size_t)loc + 1 || !g->inc_ptr.ptr || !g->inc_loc_net.ptr || !g->part.ptr) {
    std::fprintf(stderr, "[LSE] missing incidence or part (loc=%d inc_ptr=%zu inc_loc=%zu)\n", loc,
                 g->inc_ptr.len, g->inc_loc_net.len);
    return false;
  }

  int n_loc_nets = g->n_loc_nets;
  int n_owned = (int)g->owned_ids.len;
  int n_hubs = (int)g->hub_ids.len;
  if ((n_owned > 0 && (g->owned_ptr.len < (size_t)n_owned + 1 || !g->owned_loc_net.ptr)) ||
      (n_hubs > 0 && (g->hub_ptr.len < (size_t)n_hubs + 1 || !g->hub_loc_net.ptr))) {
    std::fprintf(stderr, "[LSE] owned/hub CSR is incomplete\n");
    return false;
  }

  detail::ScratchBuf<float> x0, x1, max_pos, sum_pos, max_neg, sum_neg, d_bal_coeff;
  detail::ScratchBuf<double> bal, blk_sum;
  detail::ScratchBuf<int> best_part;
  detail::ScratchBuf<int> n_move_buf;
  int blocks_v = detail::grid_for((int64_t)loc);
  int blocks_sum = sum_blocks(loc);
  if (!x0.ensure((size_t)loc, st) || !x1.ensure((size_t)loc, st) || !bal.ensure(2, st) ||
      !blk_sum.ensure((size_t)std::max(1, blocks_sum), st) || !d_bal_coeff.ensure(1, st) ||
      !best_part.ensure((size_t)loc, st) || !n_move_buf.ensure(1, st)) {
    return false;
  }
  if (n_loc_nets > 0) {
    if (!max_pos.ensure((size_t)n_loc_nets, st) || !sum_pos.ensure((size_t)n_loc_nets, st) ||
        !max_neg.ensure((size_t)n_loc_nets, st) || !sum_neg.ensure((size_t)n_loc_nets, st) ||
        cudaMemsetAsync(sum_pos.ptr, 0, (size_t)n_loc_nets * sizeof(float), st) != cudaSuccess ||
        cudaMemsetAsync(sum_neg.ptr, 0, (size_t)n_loc_nets * sizeof(float), st) != cudaSuccess) {
      return false;
    }
  }
  if (cudaMemsetAsync(bal.ptr, 0, 2 * sizeof(double), st) != cudaSuccess) return false;

  const int* vw = (g->vw.ptr && g->vw.len >= (size_t)loc) ? g->vw.ptr : nullptr;
  const int* loc_w = (!g->unit_net_w && g->loc_net_w.ptr) ? g->loc_net_w.ptr : nullptr;

  k_lse_init_x<<<blocks_v, kLseBlock, 0, st>>>(loc, g->part.ptr, x0.ptr);
  k_lse_sum_wx<<<blocks_sum, kLseBlock, 0, st>>>(loc, nullptr, vw, blk_sum.ptr);
  k_lse_reduce_f64_det<<<1, kLseBlock, 0, st>>>(blocks_sum, blk_sum.ptr, bal.ptr + 1);
  if (!launch_ok("init")) return false;

  float* cur = x0.ptr;
  float* nxt = x1.ptr;
  for (int step = 0; step < kLseSteps; ++step) {
    double tau = std::exp(std::log((double)kLseTauEnd) * (double)step / (double)(kLseSteps - 1));
    float inv_tau = (float)(1.0 / tau);
    if (n_owned > 0) {
      k_lse_owned<<<detail::grid_for(n_owned), kLseBlock, 0, st>>>(
          n_owned, n_loc_nets, v_lo, loc, inv_tau, g->owned_ptr.ptr, g->owned_data.ptr,
          g->owned_loc_net.ptr, cur, max_pos.ptr, sum_pos.ptr, max_neg.ptr, sum_neg.ptr);
    }
    if (n_hubs > 0) {
      k_lse_hub<<<n_hubs, kLseBlock, 0, st>>>(
          n_hubs, n_loc_nets, v_lo, loc, inv_tau, g->hub_ptr.ptr, g->hub_data.ptr,
          g->hub_loc_net.ptr, cur, max_pos.ptr, sum_pos.ptr, max_neg.ptr, sum_neg.ptr);
    }
    k_lse_sum_wx<<<blocks_sum, kLseBlock, 0, st>>>(loc, cur, vw, blk_sum.ptr);
    k_lse_reduce_bal_coeff<<<1, kLseBlock, 0, st>>>(blocks_sum, blk_sum.ptr, bal.ptr + 1,
                                                    kLseLambda, d_bal_coeff.ptr);
    k_lse_step<<<blocks_v, kLseBlock, 0, st>>>(
        loc, n_loc_nets, inv_tau, d_bal_coeff.ptr, cur, vw, g->inc_ptr.ptr, g->inc_loc_net.ptr,
        loc_w, g->unit_net_w ? 1 : 0, max_pos.ptr, sum_pos.ptr, max_neg.ptr, sum_neg.ptr, nxt);
    if (!launch_ok("lse-step")) return false;
    std::swap(cur, nxt);
  }

  if (cudaMemsetAsync(n_move_buf.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_lse_motion<<<blocks_sum, kLseBlock, 0, st>>>(loc, cur, g->part.ptr, blk_sum.ptr,
                                                 n_move_buf.ptr);
  k_lse_reduce_f64_det<<<1, kLseBlock, 0, st>>>(blocks_sum, blk_sum.ptr, bal.ptr);
  double sum_x = 0.0;
  int n_moved = 0;
  if (!launch_ok("lse-motion") ||
      cudaMemcpyAsync(&sum_x, bal.ptr, sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(&n_moved, n_move_buf.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  out->n_moved = n_moved;
  out->mean_x = sum_x / (double)loc;

  bool have = false;
  int64_t best_cut = 0;
  int64_t best_w0 = 0;
  int64_t best_w1 = 0;
  bool best_bal = false;
  int best_thr = -1;
  for (int k = 1; k <= kLseThresholds; ++k) {
    float thr = (float)k / (float)(kLseThresholds + 1);
    k_lse_threshold<<<blocks_v, kLseBlock, 0, st>>>(loc, thr, cur, g->part.ptr);
    if (!launch_ok("threshold")) return false;
    g->has_ghosts = false;
    g->ghost_bins = 0;
    int64_t cut = 0;
    int64_t w0 = 0;
    int64_t w1 = 0;
    if (!device_rebalance(dc, g, params) || !device_cut_connectivity(dc, *g, &cut) ||
        !device_part_weights(dc, *g, &w0, &w1)) {
      return false;
    }
    bool bal = weights_balanced(w0, w1, params.eps);
    bool take = !have || (bal != best_bal ? bal : cut < best_cut);
    if (take) {
      if (cudaMemcpyAsync(best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      have = true;
      best_cut = cut;
      best_w0 = w0;
      best_w1 = w1;
      best_bal = bal;
      best_thr = k;
    }
  }
  if (!have) return false;
  if (cudaMemcpyAsync(g->part.ptr, best_part.ptr, (size_t)loc * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  g->has_ghosts = false;
  g->ghost_bins = 0;
  out->ran = true;
  out->cut = best_cut;
  out->w0 = best_w0;
  out->w1 = best_w1;
  out->balanced = best_bal;
  out->best_threshold = best_thr;
  return true;
}

}  // namespace gpu

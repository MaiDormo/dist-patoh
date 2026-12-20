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
#include "gpu/device_coarsest_internal.cuh"
#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;
using namespace gpu::coarsest_internal;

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

using namespace gpu::coarsest_internal;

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
      launch_fresh_init_ew(st, m, d_ew.ptr, d_ew_eff.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !compute_bipartite_embedding_gpu(st, n, m, tot_pins, n_small_nets, d_small_nets.ptr,
                                           n_heavy_nets, d_heavy_nets.ptr, fresh_iters,
                                           seed ^ 0x1111ULL, rep->owned_ptr.ptr,
                                           rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr,
                                           d_ew_eff.ptr, d_X_base.ptr)) {
        return false;
      }

      // Spherical K-Means ray discovery + Geometry Feedback reweighting w_g(e) = b(e) * R(e)^{-1}
      launch_fresh_spherical_kmeans(st, n, seed ^ 0x2222ULL, d_X_base.ptr, d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      launch_fresh_geo_weights(st, n, m, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_ray.ptr, d_net_ray_span.ptr, d_raw_w.ptr);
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
      launch_fresh_make_projs(st, half_p, n, half_p, 0, seed ^ 0x4444ULL, d_X_base.ptr, d_fresh_cent.ptr, d_proj_x.ptr);
      launch_fresh_spherical_kmeans(st, n, seed ^ 0x2223ULL, d_X_geo.ptr, d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      launch_fresh_make_projs(st, half_p, n, half_p, half_p, seed ^ 0x5555ULL, d_X_geo.ptr, d_fresh_cent.ptr, d_proj_x.ptr);
      k_batched_spectral_finish<<<kFreshProjs, kCtaThreads, 0, st>>>(
          n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_proj_x.ptr,
          eps, d_proj_parts.ptr, d_proj_cut.ptr, d_proj_w0.ptr, d_proj_w1.ptr);
      launch_select_topk_blocks(st, n, kFreshProjs, K_fresh, tot_w, eps, d_proj_parts.ptr, d_proj_cut.ptr, d_proj_w0.ptr, d_proj_w1.ptr, d_proj_sel.ptr);
      launch_copy_selected_parts(st, K_fresh, n, B, d_proj_sel.ptr, d_proj_parts.ptr, d_block_parts.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      stage.mark();
    } else {
      stage.mark();
      stage.mark();
    }

    // Fused launch: B base (spectral + GGGP) starts AND K_fresh starts execute in parallel!
    int B_r1 = B + K_fresh;
    launch_batched_coarsest_solve(st, B_r1, n, m, K_spec, B, fm_passes_gggp, tot_w, tot_pins, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr, eps, seed, seed ^ 0x44448888ULL, d_bfs_seen.ptr, d_s01.ptr, d_conn_w.ptr, d_block_parts.ptr, d_block_cut.ptr, d_block_w0.ptr, d_block_w1.ptr);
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

      launch_fresh_select_diverse(st, n, B_r1, max_div, tot_w, eps, d_block_parts.ptr, d_block_cut.ptr, d_block_w0.ptr, d_block_w1.ptr, d_div_idx.ptr, d_div_cnt.ptr);
      launch_fresh_search_weights(st, n, m, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, d_net_ray_span.ptr, d_block_parts.ptr, d_div_idx.ptr, d_div_cnt.ptr, d_raw_ws.ptr);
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

      launch_fresh_spherical_kmeans(st, n, seed ^ 0x6667ULL, d_X_sf.ptr, d_xhat.ptr, d_ray.ptr, d_fresh_cent.ptr);
      launch_fresh_make_projs(st, kFreshProjs, n, kFreshProjs, 0, seed ^ 0x7777ULL, d_X_sf.ptr, d_fresh_cent.ptr, d_sf_proj_x.ptr);
      k_batched_spectral_finish<<<kFreshProjs, kCtaThreads, 0, st>>>(
          n, m, tot_w, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr,
          d_sf_proj_x.ptr, eps, d_sf_proj_parts.ptr, d_sf_proj_cut.ptr, d_sf_proj_w0.ptr,
          d_sf_proj_w1.ptr);
      launch_select_topk_blocks(st, n, kFreshProjs, K_sf, tot_w, eps, d_sf_proj_parts.ptr, d_sf_proj_cut.ptr, d_sf_proj_w0.ptr, d_sf_proj_w1.ptr, d_sf_sel.ptr);
      launch_copy_selected_parts(st, K_sf, n, B_r1, d_sf_sel.ptr, d_sf_proj_parts.ptr, d_block_parts.ptr);
      stage.mark();
      // Run FM polish on the K_sf Search-Feedback projections (appended at slots B_r1..B_tot-1)
      launch_batched_coarsest_solve(st, K_sf, n, m, K_sf, K_sf, fm_passes_gggp, tot_w, tot_pins, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, d_w_pow4.ptr, d_inv_w_pow4.ptr, eps, seed ^ 0x8888ULL, seed ^ 0x8888ULL, nullptr, d_s01.ptr, d_conn_w.ptr, d_block_parts.ptr + (size_t)B_r1 * (size_t)n, d_block_cut.ptr + B_r1, d_block_w0.ptr + B_r1, d_block_w1.ptr + B_r1);
      if (cudaGetLastError() != cudaSuccess) return false;
      stage.mark();
    } else {
      stage.mark();
      stage.mark();
      stage.mark();
    }

    launch_select_topk_blocks(st, n, B_tot, K_top, tot_w, eps, d_block_parts.ptr, d_block_cut.ptr, d_block_w0.ptr, d_block_w1.ptr, d_top_idx.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    for (int i = 0; i < 9; ++i) stage.mark();
  }

  launch_batched_deep_polish(st, K_top, n, m, tot_w, tot_pins, deep_fm_passes, n_kicks, pair_iters, locked_part, rep->part.ptr, d_top_idx.ptr, d_block_parts.ptr, rep->vw.ptr, d_ew.ptr, rep->owned_ptr.ptr, rep->owned_data.ptr, rep->inc_ptr.ptr, d_v_nets.ptr, eps, seed, d_s01.ptr, d_polish_parts.ptr, d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  stage.mark();

  launch_pick_best_block(st, n, K_top, tot_w, eps, d_polish_parts.ptr, d_polish_cut.ptr, d_polish_w0.ptr, d_polish_w1.ptr, rep->part.ptr, d_out_meta.ptr);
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

#include "mpi/mpi_cuda_kernels.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#ifdef DIST_MPI_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kSmallPinCap = 16;
constexpr int kWarpPinCap = 192;
constexpr int kCtaPinCap = 16384;
constexpr int kWarpHashSlots = 256;
constexpr int kCtaHashSlots = 2048;
constexpr int kWarpsPerBlock = 8;
constexpr int kWarpThreads = kWarpsPerBlock * 32;

template <typename T>
struct GpuBuf {
  T* ptr = nullptr;
  size_t cap = 0;

  ~GpuBuf() {
    if (ptr) cudaFree(ptr);
  }

  bool ensure(size_t n) {
    if (n == 0) return true;
    if (n <= cap) return true;
    size_t ncap = std::max(n, cap + cap / 2 + 256);
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
    if (cudaMalloc(&ptr, ncap * sizeof(T)) != cudaSuccess) return false;
    cap = ncap;
    return true;
  }
};

template <typename T>
inline bool upload_h2d(GpuBuf<T>& dst, const T* src, size_t count) {
  if (count == 0) return true;
  return cudaMemcpy(dst.ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

__device__ __forceinline__ uint64_t dev_mix_net(int e, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)e ^ (seed * 0x9e3779b97f4a7c15ull);
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__device__ __forceinline__ bool dev_better(int64_t sc, int c, int64_t best_sc,
                                           int best_c, bool has_any,
                                           uint64_t seed) {
  if (!has_any) return true;
  if (sc != best_sc) return sc > best_sc;
  return dev_mix_net(c, seed) < dev_mix_net(best_c, seed);
}

__device__ __forceinline__ bool dev_hash_accumulate(
    int c, int64_t add, uint32_t mask, int max_probes,
    int* __restrict__ keys, unsigned long long* __restrict__ vals,
    int* __restrict__ used_ptr, int used_cap) {
  uint32_t h = (((uint32_t)c * 0x9e3779b1u) >> 16) ^ (uint32_t)c;
  h &= mask;
  for (int probe = 0; probe < max_probes; ++probe) {
    uint32_t slot = (h + (uint32_t)probe) & mask;
    int prev = atomicCAS(&keys[slot], -1, c);
    if (prev == -1) {
      if (used_ptr && atomicAdd(used_ptr, 1) >= used_cap) return false;
      atomicAdd(&vals[slot], (unsigned long long)add);
      return true;
    }
    if (prev == c) {
      atomicAdd(&vals[slot], (unsigned long long)add);
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ void dev_warp_reduce_best(
    int& best_c, int64_t& best_sc, bool& any, uint64_t seed) {
  for (int off = 16; off > 0; off >>= 1) {
    int oc = __shfl_down_sync(0xffffffffu, best_c, off);
    int64_t osc = (int64_t)__shfl_down_sync(0xffffffffu, (long long)best_sc, off);
    int oany = __shfl_down_sync(0xffffffffu, any ? 1 : 0, off);
    if (oany && dev_better(osc, oc, best_sc, best_c, any, seed)) {
      any = true;
      best_c = oc;
      best_sc = osc;
    }
  }
}

// Fast zero-atomic register path for vertices with <= 16 incident small pins.
__global__ void k_cluster_propose_small(
    int num_small, const int* __restrict__ small_verts, int v0, int n_total,
    int c_max, uint64_t seed, const int* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ net_add,
    const int* __restrict__ parent, const int* __restrict__ weight,
    const int* __restrict__ comm_id, int comm_pen_q10, int* __restrict__ out_target,
    int64_t* __restrict__ out_score, uint8_t* __restrict__ out_overflow) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_small) return;
  int li = small_verts[tid];
  int gv = v0 + li;
  int my = parent[gv];
  const int my_comm = comm_id ? comm_id[my] : 0;
  if (weight[my] >= c_max) {
    out_target[li] = -1;
    out_score[li] = 0;
    out_overflow[li] = 0;
    return;
  }

  int keys[kSmallPinCap];
  int64_t vals[kSmallPinCap];
  int nkeys = 0;

  int nb = v_ptr[li];
  int ne = v_ptr[li + 1];
  for (int t = nb; t < ne; ++t) {
    int e = v_nets[t];
    int64_t add = net_add[e];
    if (add <= 0) continue;
    int pb = e_ptr[e];
    int pe = e_ptr[e + 1];
    for (int p = pb; p < pe; ++p) {
      int u = e_pins[p];
      if (u == gv || u < 0 || u >= n_total) continue;
      int c = parent[u];
      if (c < 0 || c == my) continue;
      int64_t c_add = add;
      if (comm_id && comm_id[c] != my_comm) {
        if (comm_pen_q10 <= 0) continue;
        c_add = (c_add * (int64_t)comm_pen_q10) >> 10;
        if (c_add < 1) c_add = 1;
      }
      int hit = -1;
      for (int j = 0; j < nkeys; ++j) {
        if (keys[j] == c) {
          hit = j;
          break;
        }
      }
      if (hit >= 0) {
        vals[hit] += c_add;
      } else if (nkeys < kSmallPinCap) {
        keys[nkeys] = c;
        vals[nkeys] = c_add;
        nkeys++;
      } else {
        out_target[li] = -1;
        out_score[li] = 0;
        out_overflow[li] = 1;
        return;
      }
    }
  }

  int best_c = -1;
  int64_t best_sc = 0;
  bool any = false;
  for (int j = 0; j < nkeys; ++j) {
    if (dev_better(vals[j], keys[j], best_sc, best_c, any, seed)) {
      any = true;
      best_c = keys[j];
      best_sc = vals[j];
    }
  }
  out_target[li] = best_c;
  out_score[li] = best_sc;
  out_overflow[li] = 0;
}

// Warp-collaborative shared-memory open-addressed hash path for > 16 pins.
__global__ void k_cluster_propose_warp(
    int num_large, const int* __restrict__ large_verts, int v0, int n_total,
    int c_max, uint64_t seed, const int* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ net_add,
    const int* __restrict__ parent, const int* __restrict__ weight,
    const int* __restrict__ comm_id, int comm_pen_q10, int* __restrict__ out_target,
    int64_t* __restrict__ out_score, uint8_t* __restrict__ out_overflow,
    int* __restrict__ ovf_state, int* __restrict__ ovf_list) {
  __shared__ unsigned long long sm_vals[kWarpsPerBlock][kWarpHashSlots];
  __shared__ int sm_keys[kWarpsPerBlock][kWarpHashSlots];
  __shared__ int sm_ovf[kWarpsPerBlock];

  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int w_global = blockIdx.x * kWarpsPerBlock + wid;
  if (w_global >= num_large) return;

  int li = large_verts[w_global];
  int gv = v0 + li;
  int my = parent[gv];
  const int my_comm = comm_id ? comm_id[my] : 0;
  if (weight[my] >= c_max) {
    if (lane == 0) {
      out_target[li] = -1;
      out_score[li] = 0;
      out_overflow[li] = 0;
    }
    return;
  }

  unsigned long long* w_vals = sm_vals[wid];
  int* w_keys = sm_keys[wid];
  for (int s = lane; s < kWarpHashSlots; s += 32) {
    w_keys[s] = -1;
    w_vals[s] = 0ULL;
  }
  if (lane == 0) sm_ovf[wid] = 0;
  __syncwarp();

  int nb = v_ptr[li];
  int ne = v_ptr[li + 1];
  for (int t = nb; t < ne; ++t) {
    if (__any_sync(0xffffffffu, *(volatile int*)&sm_ovf[wid] != 0)) break;
    int e = v_nets[t];
    int64_t add = net_add[e];
    if (add <= 0) continue;
    int pb = e_ptr[e];
    int pe = e_ptr[e + 1];
    for (int p = pb + lane; p < pe; p += 32) {
      int u = e_pins[p];
      if (u == gv || u < 0 || u >= n_total) continue;
      int c = parent[u];
      if (c < 0 || c == my) continue;
      int64_t c_add = add;
      if (comm_id && comm_id[c] != my_comm) {
        if (comm_pen_q10 <= 0) continue;
        c_add = (c_add * (int64_t)comm_pen_q10) >> 10;
        if (c_add < 1) c_add = 1;
      }
      if (!dev_hash_accumulate(c, c_add, (uint32_t)(kWarpHashSlots - 1), kWarpHashSlots,
                               w_keys, w_vals, nullptr, 0)) {
        atomicExch(&sm_ovf[wid], 1);
      }
    }
  }
  __syncwarp();

  if (sm_ovf[wid] != 0) {
    if (lane == 0) {
      if (ovf_list) {
        int idx = atomicAdd(&ovf_state[0], 1);
        ovf_list[idx] = li;
      } else {
        out_target[li] = -1;
        out_score[li] = 0;
        out_overflow[li] = 1;
      }
    }
    return;
  }

  int best_c = -1;
  int64_t best_sc = 0;
  bool any = false;
  for (int s = lane; s < kWarpHashSlots; s += 32) {
    int kc = w_keys[s];
    if (kc >= 0) {
      int64_t sc = (int64_t)w_vals[s];
      if (dev_better(sc, kc, best_sc, best_c, any, seed)) {
        any = true;
        best_c = kc;
        best_sc = sc;
      }
    }
  }

  dev_warp_reduce_best(best_c, best_sc, any, seed);

  if (lane == 0) {
    out_target[li] = best_c;
    out_score[li] = best_sc;
    out_overflow[li] = 0;
  }
}

// CTA-collaborative 2048-slot shared-memory hash path for high-degree vertices (193..16384 pins).
__global__ void k_cluster_propose_cta(
    int num_cta, const int* __restrict__ cta_verts, int v0, int n_total,
    int c_max, uint64_t seed, const int* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int* __restrict__ e_ptr,
    const int* __restrict__ e_pins, const int64_t* __restrict__ net_add,
    const int* __restrict__ parent, const int* __restrict__ weight,
    const int* __restrict__ comm_id, int comm_pen_q10, int* __restrict__ out_target,
    int64_t* __restrict__ out_score, uint8_t* __restrict__ out_overflow,
    int* __restrict__ ovf_state, int* __restrict__ ovf_list) {
  __shared__ unsigned long long s_vals[kCtaHashSlots];
  __shared__ int s_keys[kCtaHashSlots];
  __shared__ int s_ovf;
  __shared__ int s_used;
  __shared__ int s_warp_c[kWarpsPerBlock];
  __shared__ int64_t s_warp_sc[kWarpsPerBlock];
  __shared__ int s_warp_any[kWarpsPerBlock];

  int bid = blockIdx.x;
  if (bid >= num_cta) return;

  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;

  int li = cta_verts[bid];
  int gv = v0 + li;
  int my = parent[gv];
  const int my_comm = comm_id ? comm_id[my] : 0;
  if (weight[my] >= c_max) {
    if (tid == 0) {
      out_target[li] = -1;
      out_score[li] = 0;
      out_overflow[li] = 0;
    }
    return;
  }

  for (int s = tid; s < kCtaHashSlots; s += kWarpThreads) {
    s_keys[s] = -1;
    s_vals[s] = 0ULL;
  }
  if (tid == 0) {
    s_ovf = 0;
    s_used = 0;
  }
  __syncthreads();

  int nb = v_ptr[li];
  int ne = v_ptr[li + 1];
  for (int t = nb + wid; t < ne; t += kWarpsPerBlock) {
    if (__any_sync(0xffffffffu, *(volatile int*)&s_ovf != 0)) break;
    int e = v_nets[t];
    int64_t add = net_add[e];
    if (add <= 0) continue;
    int pb = e_ptr[e];
    int pe = e_ptr[e + 1];
    for (int p = pb + lane; p < pe; p += 32) {
      int u = e_pins[p];
      if (u == gv || u < 0 || u >= n_total) continue;
      int c = parent[u];
      if (c < 0 || c == my) continue;
      int64_t c_add = add;
      if (comm_id && comm_id[c] != my_comm) {
        if (comm_pen_q10 <= 0) continue;
        c_add = (c_add * (int64_t)comm_pen_q10) >> 10;
        if (c_add < 1) c_add = 1;
      }
      if (!dev_hash_accumulate(c, c_add, (uint32_t)(kCtaHashSlots - 1), kCtaHashSlots,
                               s_keys, s_vals, &s_used, 1600)) {
        atomicExch(&s_ovf, 1);
      }
    }
  }
  __syncthreads();

  if (s_ovf != 0) {
    if (tid == 0) {
      if (ovf_list) {
        int idx = atomicAdd(&ovf_state[0], 1);
        ovf_list[idx] = li;
      } else {
        out_target[li] = -1;
        out_score[li] = 0;
        out_overflow[li] = 1;
      }
    }
    return;
  }

  int best_c = -1;
  int64_t best_sc = 0;
  bool any = false;
  for (int s = tid; s < kCtaHashSlots; s += kWarpThreads) {
    int kc = s_keys[s];
    if (kc >= 0) {
      int64_t sc = (int64_t)s_vals[s];
      if (dev_better(sc, kc, best_sc, best_c, any, seed)) {
        any = true;
        best_c = kc;
        best_sc = sc;
      }
    }
  }

  dev_warp_reduce_best(best_c, best_sc, any, seed);

  if (lane == 0) {
    s_warp_c[wid] = best_c;
    s_warp_sc[wid] = best_sc;
    s_warp_any[wid] = any ? 1 : 0;
  }
  __syncthreads();

  if (tid == 0) {
    int fc = -1;
    int64_t fsc = 0;
    bool fany = false;
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      if (s_warp_any[w] && dev_better(s_warp_sc[w], s_warp_c[w], fsc, fc, fany, seed)) {
        fany = true;
        fc = s_warp_c[w];
        fsc = s_warp_sc[w];
      }
    }
    out_target[li] = fc;
    out_score[li] = fsc;
    out_overflow[li] = 0;
  }
}

// Persistent-CTA global-memory sparse-reset hash path for CTA overflows & mega-hubs (>16384 pins).
__global__ void k_cluster_propose_global(
    int pool_slots, int v0, int n_total, int c_max, uint64_t seed,
    const int* __restrict__ v_ptr, const int* __restrict__ v_nets,
    const int* __restrict__ e_ptr, const int* __restrict__ e_pins,
    const int64_t* __restrict__ net_add, const int* __restrict__ parent,
    const int* __restrict__ weight, const int* __restrict__ comm_id, int comm_pen_q10,
    int* __restrict__ ovf_state, const int* __restrict__ ovf_list,
    int* __restrict__ pool_keys, unsigned long long* __restrict__ pool_vals,
    int* __restrict__ pool_touched, int* __restrict__ out_target,
    int64_t* __restrict__ out_score, uint8_t* __restrict__ out_overflow) {
  __shared__ int s_ovf;
  __shared__ int s_used;
  __shared__ int s_work_idx;
  __shared__ int s_warp_c[kWarpsPerBlock];
  __shared__ int64_t s_warp_sc[kWarpsPerBlock];
  __shared__ int s_warp_any[kWarpsPerBlock];

  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;

  int* keys = pool_keys + (size_t)blockIdx.x * (size_t)pool_slots;
  unsigned long long* vals = pool_vals + (size_t)blockIdx.x * (size_t)pool_slots;
  int* touched = pool_touched + (size_t)blockIdx.x * (size_t)pool_slots;
  const uint32_t mask = (uint32_t)(pool_slots - 1);
  const int used_cap = min(pool_slots - 512, (pool_slots * 3) / 4);
  const int max_probes = min(pool_slots, 512);

  while (true) {
    if (tid == 0) {
      s_work_idx = atomicAdd(&ovf_state[1], 1);
      s_ovf = 0;
      s_used = 0;
    }
    __syncthreads();
    int total_ovf = *(volatile int*)&ovf_state[0];
    if (s_work_idx >= total_ovf) break;

    int li = ovf_list[s_work_idx];
    int gv = v0 + li;
    int my = parent[gv];
    const int my_comm = comm_id ? comm_id[my] : 0;
    if (weight[my] >= c_max) {
      if (tid == 0) {
        out_target[li] = -1;
        out_score[li] = 0;
        out_overflow[li] = 0;
      }
      __syncthreads();
      continue;
    }

    int nb = v_ptr[li];
    int ne = v_ptr[li + 1];
    for (int t = nb + wid; t < ne; t += kWarpsPerBlock) {
      if (__any_sync(0xffffffffu, *(volatile int*)&s_ovf != 0)) break;
      int e = v_nets[t];
      int64_t add = net_add[e];
      if (add <= 0) continue;
      int pb = e_ptr[e];
      int pe = e_ptr[e + 1];
      for (int p = pb + lane; p < pe; p += 32) {
        if (*(volatile int*)&s_ovf != 0) break;
        int u = e_pins[p];
        if (u == gv || u < 0 || u >= n_total) continue;
        int c = parent[u];
        if (c < 0 || c == my) continue;
        int64_t c_add = add;
        if (comm_id && comm_id[c] != my_comm) {
          if (comm_pen_q10 <= 0) continue;
          c_add = (c_add * (int64_t)comm_pen_q10) >> 10;
          if (c_add < 1) c_add = 1;
        }
        uint32_t h = (((uint32_t)c * 0x9e3779b1u) >> 16) ^ (uint32_t)c;
        h &= mask;
        bool inserted = false;
        for (int probe = 0; probe < max_probes; ++probe) {
          uint32_t slot = (h + (uint32_t)probe) & mask;
          int prev = atomicCAS(&keys[slot], -1, c);
          if (prev == -1) {
            int pos = atomicAdd(&s_used, 1);
            if (pos < pool_slots) touched[pos] = (int)slot;
            if (pos >= used_cap) {
              atomicExch(&s_ovf, 1);
            } else {
              atomicAdd(&vals[slot], (unsigned long long)c_add);
            }
            inserted = true;
            break;
          }
          if (prev == c) {
            atomicAdd(&vals[slot], (unsigned long long)c_add);
            inserted = true;
            break;
          }
        }
        if (!inserted) atomicExch(&s_ovf, 1);
      }
    }
    __syncthreads();

    int n_touched = s_used;
    if (s_ovf != 0) {
      if (n_touched >= pool_slots) {
        for (int s = tid; s < pool_slots; s += kWarpThreads) {
          keys[s] = -1;
          vals[s] = 0ULL;
        }
      } else {
        for (int i = tid; i < n_touched; i += kWarpThreads) {
          int slot = touched[i];
          keys[slot] = -1;
          vals[slot] = 0ULL;
        }
      }
      if (tid == 0) {
        out_target[li] = -1;
        out_score[li] = 0;
        out_overflow[li] = 1;
      }
      __syncthreads();
      continue;
    }

    int best_c = -1;
    int64_t best_sc = 0;
    bool any = false;
    for (int i = tid; i < n_touched; i += kWarpThreads) {
      int slot = touched[i];
      int kc = keys[slot];
      int64_t sc = (int64_t)vals[slot];
      keys[slot] = -1;
      vals[slot] = 0ULL;
      if (kc >= 0 && dev_better(sc, kc, best_sc, best_c, any, seed)) {
        any = true;
        best_c = kc;
        best_sc = sc;
      }
    }

    dev_warp_reduce_best(best_c, best_sc, any, seed);
    if (lane == 0) {
      s_warp_c[wid] = best_c;
      s_warp_sc[wid] = best_sc;
      s_warp_any[wid] = any ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
      int fc = -1;
      int64_t fsc = 0;
      bool fany = false;
      for (int w = 0; w < kWarpsPerBlock; ++w) {
        if (s_warp_any[w] && dev_better(s_warp_sc[w], s_warp_c[w], fsc, fc, fany, seed)) {
          fany = true;
          fc = s_warp_c[w];
          fsc = s_warp_sc[w];
        }
      }
      out_target[li] = fc;
      out_score[li] = fsc;
      out_overflow[li] = 0;
    }
    __syncthreads();
  }
}

__global__ void k_jet_eval_gains(
    int loc, int nnets, const int* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int* __restrict__ net_w,
    const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
    const uint8_t* __restrict__ part_loc, int* __restrict__ out_gains,
    uint8_t* __restrict__ out_boundary) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int p = part_loc[li] ? 1 : 0;
  int nb = v_ptr[li];
  int ne = v_ptr[li + 1];
  int gain = 0;
  uint8_t bnd = 0;
  for (int j = nb; j < ne; ++j) {
    uint8_t s0 = g0[j];
    uint8_t s1 = g1[j];
    if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1))
      bnd = 1;
    if (s0 == 255 || s1 == 255) continue;
    int e = v_nets[j];
    int w = (net_w && e >= 0 && e < nnets) ? net_w[e] : 1;
    if (p == 0) {
      if (s0 == 1) gain += w;
      if (s1 == 0) gain -= w;
    } else {
      if (s1 == 1) gain += w;
      if (s0 == 0) gain -= w;
    }
  }
  out_gains[li] = gain;
  out_boundary[li] = bnd;
}

struct PfLut9 {
  int v[9];
};

__global__ void k_jet_eval_gains_pfanout(
    int loc, int nnets, const int* __restrict__ v_ptr,
    const int* __restrict__ v_nets, const int* __restrict__ net_w,
    const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
    const uint8_t* __restrict__ part_loc, PfLut9 lut,
    int* __restrict__ out_gains, uint8_t* __restrict__ out_boundary) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int p = part_loc[li] ? 1 : 0;
  int nb = v_ptr[li];
  int ne = v_ptr[li + 1];
  int64_t gain_q10 = 0;
  uint8_t bnd = 0;
  for (int j = nb; j < ne; ++j) {
    uint8_t s0 = g0[j];
    uint8_t s1 = g1[j];
    if ((s0 > 0 && s1 > 0) || (p == 0 && s0 == 1) || (p == 1 && s1 == 1))
      bnd = 1;
    if (s0 == 255 || s1 == 255) continue;
    int e = v_nets[j];
    int64_t w = (net_w && e >= 0 && e < nnets) ? (int64_t)net_w[e] : 1LL;
    int smy = (p == 0) ? (int)s0 : (int)s1;
    int soth = (p == 0) ? (int)s1 : (int)s0;
    if (smy <= 0) continue;
    int a = (smy - 1 < 9) ? lut.v[smy - 1] : 0;
    int b = (soth < 9) ? lut.v[soth] : 0;
    gain_q10 += w * (int64_t)(a - b);
  }
  if (gain_q10 > 2000000000LL) gain_q10 = 2000000000LL;
  if (gain_q10 < -2000000000LL) gain_q10 = -2000000000LL;
  out_gains[li] = (int)gain_q10;
  out_boundary[li] = bnd;
}

__global__ void k_det_jet_sim(int n_nets, const int* __restrict__ sn_ptr,
                              const int* __restrict__ sn_movers,
                              const int* __restrict__ sn_s0,
                              const int* __restrict__ sn_s1,
                              const int* __restrict__ sn_w,
                              const uint8_t* __restrict__ cand_from,
                              const uint8_t* __restrict__ alive,
                              int* __restrict__ real_gain) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_nets) return;
  int s0 = sn_s0[e];
  int s1 = sn_s1[e];
  int w = sn_w[e];
  int beg = sn_ptr[e];
  int end = sn_ptr[e + 1];
  for (int i = beg; i < end; ++i) {
    int idx = sn_movers[i];
    if (!alive[idx]) continue;
    int from = (int)cand_from[idx];
    int delta = 0;
    if (from == 0 && s0 > 0) {
      if (s0 == 1 && s1 > 0) delta += w;
      if (s1 == 0 && s0 > 1) delta -= w;
      s0--;
      s1++;
    } else if (from == 1 && s1 > 0) {
      if (s1 == 1 && s0 > 0) delta += w;
      if (s0 == 0 && s1 > 1) delta -= w;
      s1--;
      s0++;
    }
    if (delta != 0) atomicAdd(&real_gain[idx], delta);
  }
}

}  // namespace

template <typename T>
struct PinnedBuf {
  T* ptr = nullptr;
  size_t cap = 0;
  ~PinnedBuf() {
    if (ptr) cudaFreeHost(ptr);
  }
  bool ensure(size_t n) {
    if (n <= cap) return true;
    if (ptr) {
      cudaFreeHost(ptr);
      ptr = nullptr;
      cap = 0;
    }
    size_t want = n + (n >> 2) + 64;
    if (cudaHostAlloc(&ptr, want * sizeof(T), cudaHostAllocDefault) != cudaSuccess) {
      ptr = nullptr;
      cap = 0;
      return false;
    }
    cap = want;
    return true;
  }
};

__global__ void k_apply_pair_parent(int n_pairs, const int* mv_ids, const int* jn_ids,
                                    int* parent, const int* weight, int* mv_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  int mv = mv_ids[i];
  int jn = jn_ids[i];
  mv_w[i] = weight[mv];
  parent[mv] = jn;
}

__global__ void k_flatten_parent_step(int n_total, const int* parent_in, int* parent_out) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n_total) return;
  int p = parent_in[v];
  int steps = 0;
  while (p >= 0 && p < n_total && parent_in[p] != p && steps < n_total) {
    p = parent_in[p];
    steps++;
  }
  parent_out[v] = p;
}

__global__ void k_apply_pair_weight(int n_pairs, const int* mv_ids, const int* mv_w,
                                    const int* parent, int* weight) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  int r = parent[mv_ids[i]];
  if (r >= 0) atomicAdd(&weight[r], mv_w[i]);
}

struct GpuClusterContext {
  int loc = 0;
  int n_total = 0;
  int num_small = 0;
  int num_large = 0;
  int num_cta = 0;
  int num_ovf = 0;
  int pool_slots = 0;
  int pool_ctas = 0;
  uint64_t seed = 1;
  bool has_comm = false;
  bool pw_ready = false;
  int last_loc_acc = 0;
  cudaStream_t stream = nullptr;

  GpuBuf<int> d_vptr, d_vnets, d_eptr, d_epins;
  GpuBuf<int64_t> d_net_add;
  GpuBuf<int> d_small_verts, d_large_verts, d_cta_verts, d_ovf_list, d_ovf_state;
  GpuBuf<int> d_pool_keys, d_pool_touched;
  GpuBuf<unsigned long long> d_pool_vals;
  GpuBuf<int> d_parent, d_parent_tmp, d_weight, d_comm_id;
  GpuBuf<int> d_pair_mv, d_pair_jn, d_mv_w;
  GpuBuf<int> d_target;
  GpuBuf<int64_t> d_score;
  GpuBuf<uint8_t> d_overflow;
  GpuBuf<int> d_v0_arr, d_my_target, d_arb_cnt, d_arb_disp, d_loc_acc_cnt;
  GpuBuf<int> d_local_acc_s, d_local_acc_d;
  GpuBuf<int64_t> d_my_score;
  GpuBuf<unsigned long long> d_best_sc, d_best_tie, d_moved_w_sum;
  PinnedBuf<int> h_parent, h_weight, h_target, h_pair_mv, h_pair_jn;
  PinnedBuf<int64_t> h_score;
  PinnedBuf<uint8_t> h_overflow;
  ~GpuClusterContext() {
    if (stream) cudaStreamDestroy(stream);
  }
};

struct GpuJetContext {
  int loc = 0;
  int nnets = 0;
  int inc_len = 0;
  bool has_net_w = false;
  cudaStream_t stream = nullptr;
  GpuBuf<int> d_vptr, d_vnets, d_net_w;
  GpuBuf<uint8_t> d_g0, d_g1, d_part;
  GpuBuf<int> d_gains;
  GpuBuf<uint8_t> d_boundary;
  GpuBuf<uint64_t> d_kway_bits;
  GpuBuf<int> d_kway_part, d_kway_to, d_kway_gain;
  PinnedBuf<uint8_t> h_g0, h_g1, h_part, h_boundary;
  PinnedBuf<int> h_gains;
  ~GpuJetContext() {
    if (stream) cudaStreamDestroy(stream);
  }
};

struct GpuDetJetContext {
  int n_nets = 0;
  int m_cands = 0;
  GpuBuf<int> d_sn_ptr, d_sn_movers, d_sn_s0, d_sn_s1, d_sn_w;
  GpuBuf<uint8_t> d_cand_from, d_alive;
  GpuBuf<int> d_real_gain;
};

bool dist_cuda_available() {
  static int cached = -1;
  if (cached >= 0) return cached == 1;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    int lrank = 0;
    if (const char* s = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK"))
      lrank = std::max(0, std::atoi(s));
    else if (const char* s = std::getenv("MPI_LOCALRANKID"))
      lrank = std::max(0, std::atoi(s));
    else if (const char* s = std::getenv("SLURM_LOCALID"))
      lrank = std::max(0, std::atoi(s));
    cudaSetDevice(lrank % ndev);
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess) cached = 1;
    else cached = 0;
  } else {
    cached = 0;
  }
  return cached == 1;
}

bool dist_cuda_p2p_nvlink_available() {
  static int cached = -1;
  if (cached >= 0) return cached == 1;
  if (!dist_cuda_available()) {
    cached = 0;
    return false;
  }
  int ndev = 0, cur = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2 || cudaGetDevice(&cur) != cudaSuccess) {
    cached = 0;
    return false;
  }
  for (int d = 0; d < ndev; ++d) {
    if (d == cur) continue;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, cur, d) != cudaSuccess || !can) {
      cached = 0;
      return false;
    }
  }
  cached = 1;
  return true;
}

int64_t dist_cuda_free_bytes() {
  if (!dist_cuda_available()) return 0;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return (int64_t)free_b;
}

namespace {

int64_t classify_vertices_by_pin_tier(int loc, const int* v_ptr, const int* v_nets,
                                      const int* e_ptr, std::vector<int>& small_v,
                                      std::vector<int>& large_v, std::vector<int>& cta_v,
                                      std::vector<int>& ovf_v) {
  small_v.reserve((size_t)loc);
  int64_t max_heavy_pins = 0;
  for (int li = 0; li < loc; ++li) {
    int64_t pins_deg = 0;
    for (int t = v_ptr[li]; t < v_ptr[li + 1]; ++t) {
      int e = v_nets[t];
      pins_deg += (int64_t)(e_ptr[e + 1] - e_ptr[e]);
    }
    if (pins_deg <= kSmallPinCap) small_v.push_back(li);
    else if (pins_deg <= kWarpPinCap) large_v.push_back(li);
    else {
      if (pins_deg > max_heavy_pins) max_heavy_pins = pins_deg;
      if (pins_deg <= kCtaPinCap) cta_v.push_back(li);
      else ovf_v.push_back(li);
    }
  }
  return max_heavy_pins;
}

size_t next_pow2_sz(size_t x) {
  size_t p = 1;
  while (p < x) p <<= 1;
  return p;
}

}  // namespace

GpuClusterGraph::~GpuClusterGraph() = default;

bool GpuClusterGraph::upload(int n_total, int loc, int nnets, uint64_t seed,
                             const int* v_ptr, const int* v_nets,
                             const int* e_ptr, const int* e_pins,
                             const int64_t* net_add, const int* comm_id) {
  if (!dist_cuda_available() || loc <= 0 || n_total <= 0) return false;
  if (!impl) {
    static GpuClusterContext pool;
    impl = &pool;
  }
  impl->loc = loc;
  impl->n_total = n_total;
  impl->seed = seed;
  impl->has_comm = (comm_id != nullptr);
  impl->pw_ready = false;
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);

  std::vector<int> small_v, large_v, cta_v, ovf_v;
  int64_t max_heavy_pins = classify_vertices_by_pin_tier(loc, v_ptr, v_nets, e_ptr,
                                                     small_v, large_v, cta_v, ovf_v);
  impl->num_small = (int)small_v.size();
  impl->num_large = (int)large_v.size();
  impl->num_cta = (int)cta_v.size();
  impl->num_ovf = (int)ovf_v.size();

  int heavy_total = impl->num_cta + impl->num_ovf;
  if (impl->num_ovf > 0 || (impl->num_cta > 0 && max_heavy_pins >= 1600)) {
    size_t bound = (size_t)std::min<int64_t>(max_heavy_pins, n_total) * 2ULL;
    size_t slots = std::min<size_t>(262144ULL, std::max<size_t>(4096ULL, next_pow2_sz(bound)));
    impl->pool_slots = (int)slots;
    int max_ctas = std::min(128, std::max(32, (int)(16777216ULL / (size_t)impl->pool_slots)));
    impl->pool_ctas = std::min(max_ctas, heavy_total);
  } else {
    impl->pool_slots = 0;
    impl->pool_ctas = 0;
  }

  int total_inc = v_ptr[loc];
  int total_epins = e_ptr[nnets];
  size_t need_pool = (size_t)impl->pool_slots * (size_t)impl->pool_ctas;
  size_t old_pool_cap = impl->d_pool_keys.cap;
  if (!impl->d_vptr.ensure((size_t)loc + 1) ||
      !impl->d_vnets.ensure((size_t)std::max(1, total_inc)) ||
      !impl->d_eptr.ensure((size_t)nnets + 1) ||
      !impl->d_epins.ensure((size_t)std::max(1, total_epins)) ||
      !impl->d_net_add.ensure((size_t)std::max(1, nnets)) ||
      !impl->d_small_verts.ensure((size_t)std::max(1, impl->num_small)) ||
      !impl->d_large_verts.ensure((size_t)std::max(1, impl->num_large)) ||
      !impl->d_cta_verts.ensure((size_t)std::max(1, impl->num_cta)) ||
      !impl->d_ovf_list.ensure((size_t)std::max(1, loc)) ||
      !impl->d_ovf_state.ensure(2) ||
      (need_pool > 0 && (!impl->d_pool_keys.ensure(need_pool) ||
                         !impl->d_pool_vals.ensure(need_pool) ||
                         !impl->d_pool_touched.ensure(need_pool))) ||
      !impl->d_parent.ensure((size_t)n_total) ||
      !impl->d_weight.ensure((size_t)n_total) ||
      (impl->has_comm && !impl->d_comm_id.ensure((size_t)n_total)) ||
      !impl->d_target.ensure((size_t)loc) ||
      !impl->d_score.ensure((size_t)loc) ||
      !impl->d_overflow.ensure((size_t)loc))
    return false;

  if (need_pool > 0 && impl->d_pool_keys.cap != old_pool_cap) {
    if (cudaMemset(impl->d_pool_keys.ptr, 0xFF, impl->d_pool_keys.cap * sizeof(int)) != cudaSuccess ||
        cudaMemset(impl->d_pool_vals.ptr, 0, impl->d_pool_vals.cap * sizeof(unsigned long long)) != cudaSuccess)
      return false;
  }

  return upload_h2d(impl->d_vptr, v_ptr, (size_t)(loc + 1)) &&
         upload_h2d(impl->d_vnets, v_nets, (size_t)total_inc) &&
         upload_h2d(impl->d_eptr, e_ptr, (size_t)(nnets + 1)) &&
         upload_h2d(impl->d_epins, e_pins, (size_t)total_epins) &&
         upload_h2d(impl->d_net_add, net_add, (size_t)nnets) &&
         (!impl->has_comm || upload_h2d(impl->d_comm_id, comm_id, (size_t)n_total)) &&
         upload_h2d(impl->d_small_verts, small_v.data(), small_v.size()) &&
         upload_h2d(impl->d_large_verts, large_v.data(), large_v.size()) &&
         upload_h2d(impl->d_cta_verts, cta_v.data(), cta_v.size()) &&
         upload_h2d(impl->d_ovf_list, ovf_v.data(), ovf_v.size());
}

bool GpuClusterGraph::propose(int n_total, int loc, int v0, int c_max,
                              const int* parent, const int* weight,
                              std::vector<int>& out_target,
                              std::vector<int64_t>& out_score,
                              std::vector<uint8_t>& out_overflow,
                              int comm_pen_q10,
                              bool skip_pw_upload,
                              bool use_pinned) {
  if (!impl || impl->loc != loc || impl->n_total != n_total || loc <= 0)
    return false;

  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  int ovf_init[2] = {impl->num_ovf, 0};
  if (!skip_pw_upload || !impl->pw_ready) {
    if (use_pinned && impl->h_parent.ensure((size_t)n_total) &&
        impl->h_weight.ensure((size_t)n_total)) {
      std::memcpy(impl->h_parent.ptr, parent, (size_t)n_total * sizeof(int));
      std::memcpy(impl->h_weight.ptr, weight, (size_t)n_total * sizeof(int));
      if (cudaMemcpyAsync(impl->d_parent.ptr, impl->h_parent.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_weight.ptr, impl->h_weight.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    } else {
      if (cudaMemcpyAsync(impl->d_parent.ptr, parent, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_weight.ptr, weight, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    }
    impl->pw_ready = true;
  }
  if (cudaMemcpyAsync(impl->d_ovf_state.ptr, ovf_init, 2 * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess)
    return false;

  const int* comm_arg = impl->has_comm ? impl->d_comm_id.ptr : nullptr;

  if (impl->num_small > 0) {
    int blocks = (impl->num_small + 255) / 256;
    k_cluster_propose_small<<<blocks, 256, 0, st>>>(
        impl->num_small, impl->d_small_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr);
  }
  int* ovf_list_arg = (impl->pool_ctas > 0 && impl->pool_slots > 0) ? impl->d_ovf_list.ptr : nullptr;
  if (impl->num_large > 0) {
    int blocks = (impl->num_large + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_cluster_propose_warp<<<blocks, kWarpThreads, 0, st>>>(
        impl->num_large, impl->d_large_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr, impl->d_ovf_state.ptr, ovf_list_arg);
  }
  if (impl->num_cta > 0) {
    k_cluster_propose_cta<<<impl->num_cta, kWarpThreads, 0, st>>>(
        impl->num_cta, impl->d_cta_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr, impl->d_ovf_state.ptr, ovf_list_arg);
  }
  if (impl->pool_ctas > 0 && impl->pool_slots > 0) {
    k_cluster_propose_global<<<impl->pool_ctas, kWarpThreads, 0, st>>>(
        impl->pool_slots, v0, n_total, c_max, impl->seed,
        impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_ovf_state.ptr, impl->d_ovf_list.ptr,
        impl->d_pool_keys.ptr, impl->d_pool_vals.ptr, impl->d_pool_touched.ptr,
        impl->d_target.ptr, impl->d_score.ptr, impl->d_overflow.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  out_target.resize((size_t)loc);
  out_score.resize((size_t)loc);
  out_overflow.resize((size_t)loc);
  if (use_pinned && impl->h_target.ensure((size_t)loc) &&
      impl->h_score.ensure((size_t)loc) && impl->h_overflow.ensure((size_t)loc)) {
    if (cudaMemcpyAsync(impl->h_target.ptr, impl->d_target.ptr,
                        (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->h_score.ptr, impl->d_score.ptr,
                        (size_t)loc * sizeof(int64_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->h_overflow.ptr, impl->d_overflow.ptr,
                        (size_t)loc * sizeof(uint8_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
      return false;
    std::memcpy(out_target.data(), impl->h_target.ptr, (size_t)loc * sizeof(int));
    std::memcpy(out_score.data(), impl->h_score.ptr, (size_t)loc * sizeof(int64_t));
    std::memcpy(out_overflow.data(), impl->h_overflow.ptr, (size_t)loc * sizeof(uint8_t));
  } else {
    if (cudaMemcpyAsync(out_target.data(), impl->d_target.ptr,
                        (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(out_score.data(), impl->d_score.ptr,
                        (size_t)loc * sizeof(int64_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(out_overflow.data(), impl->d_overflow.ptr,
                        (size_t)loc * sizeof(uint8_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
      return false;
  }

  return true;
}

bool GpuClusterGraph::apply_merges(int n_total, int n_pairs, const int* mv_ids,
                                   const int* jn_ids) {
  if (!impl || !impl->pw_ready || impl->n_total != n_total || n_total <= 0)
    return false;
  if (n_pairs <= 0) return true;
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  if (!impl->d_pair_mv.ensure((size_t)n_pairs) || !impl->d_pair_jn.ensure((size_t)n_pairs) ||
      !impl->d_mv_w.ensure((size_t)n_pairs) || !impl->d_parent_tmp.ensure((size_t)n_total)) {
    impl->pw_ready = false;
    return false;
  }
  if (impl->h_pair_mv.ensure((size_t)n_pairs) && impl->h_pair_jn.ensure((size_t)n_pairs)) {
    std::memcpy(impl->h_pair_mv.ptr, mv_ids, (size_t)n_pairs * sizeof(int));
    std::memcpy(impl->h_pair_jn.ptr, jn_ids, (size_t)n_pairs * sizeof(int));
    if (cudaMemcpyAsync(impl->d_pair_mv.ptr, impl->h_pair_mv.ptr, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->d_pair_jn.ptr, impl->h_pair_jn.ptr, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
      impl->pw_ready = false;
      return false;
    }
  } else {
    if (cudaMemcpyAsync(impl->d_pair_mv.ptr, mv_ids, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->d_pair_jn.ptr, jn_ids, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
      impl->pw_ready = false;
      return false;
    }
  }
  int p_blocks = (n_pairs + 255) / 256;
  int v_blocks = (n_total + 255) / 256;
  k_apply_pair_parent<<<p_blocks, 256, 0, st>>>(
      n_pairs, impl->d_pair_mv.ptr, impl->d_pair_jn.ptr,
      impl->d_parent.ptr, impl->d_weight.ptr, impl->d_mv_w.ptr);
  k_flatten_parent_step<<<v_blocks, 256, 0, st>>>(
      n_total, impl->d_parent.ptr, impl->d_parent_tmp.ptr);
  cudaMemcpyAsync(impl->d_parent.ptr, impl->d_parent_tmp.ptr,
                  (size_t)n_total * sizeof(int), cudaMemcpyDeviceToDevice, st);
  k_apply_pair_weight<<<p_blocks, 256, 0, st>>>(
      n_pairs, impl->d_pair_mv.ptr, impl->d_mv_w.ptr,
      impl->d_parent.ptr, impl->d_weight.ptr);
  if (cudaGetLastError() != cudaSuccess) {
    impl->pw_ready = false;
    return false;
  }
  return true;
}

GpuJetGraph::~GpuJetGraph() {
  delete impl;
  impl = nullptr;
}

bool GpuJetGraph::valid_for(int loc, int nnets, int total_inc) const {
  return impl != nullptr && impl->loc == loc && impl->nnets == nnets &&
         impl->inc_len == total_inc;
}

int64_t GpuJetGraph::device_bytes() const {
  if (!impl) return 0;
  int64_t b = 0;
  b += (int64_t)(impl->loc + 1) * 4LL;
  b += (int64_t)impl->inc_len * 6LL;
  if (impl->has_net_w) b += (int64_t)impl->nnets * 4LL;
  b += (int64_t)impl->loc * 6LL;
  return b;
}

bool GpuJetGraph::upload(int loc, int nnets, const int* v_ptr, const int* v_nets,
                         const int* net_w) {
  if (!dist_cuda_available() || loc <= 0 || nnets <= 0) return false;
  if (!impl) impl = new GpuJetContext();
  impl->loc = loc;
  impl->nnets = nnets;

  int total_inc = v_ptr[loc];
  impl->inc_len = total_inc;
  bool has_w = (net_w != nullptr);
  if (!impl->d_vptr.ensure((size_t)loc + 1) ||
      !impl->d_vnets.ensure((size_t)std::max(1, total_inc)) ||
      (has_w && !impl->d_net_w.ensure((size_t)nnets)) ||
      !impl->d_g0.ensure((size_t)std::max(1, total_inc)) ||
      !impl->d_g1.ensure((size_t)std::max(1, total_inc)) ||
      !impl->d_part.ensure((size_t)loc) ||
      !impl->d_gains.ensure((size_t)loc) ||
      !impl->d_boundary.ensure((size_t)loc))
    return false;

  if (cudaMemcpy(impl->d_vptr.ptr, v_ptr, (size_t)(loc + 1) * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  if (total_inc > 0 &&
      cudaMemcpy(impl->d_vnets.ptr, v_nets, (size_t)total_inc * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  if (has_w &&
      cudaMemcpy(impl->d_net_w.ptr, net_w, (size_t)nnets * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  impl->has_net_w = has_w;
  return true;
}

bool GpuJetGraph::eval_gains(int loc, int total_inc, const uint8_t* flat_g0,
                             const uint8_t* flat_g1, const uint8_t* part_loc,
                             std::vector<int>& out_gains,
                             std::vector<uint8_t>& out_boundary,
                             bool use_pinned, int p_q10) {
  if (!impl || impl->loc != loc || loc <= 0) return false;
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  bool pin_in = use_pinned && (total_inc <= 0 || (impl->h_g0.ensure((size_t)total_inc) &&
                                                  impl->h_g1.ensure((size_t)total_inc))) &&
                impl->h_part.ensure((size_t)loc);
  if (total_inc > 0) {
    if (pin_in) {
      std::memcpy(impl->h_g0.ptr, flat_g0, (size_t)total_inc);
      std::memcpy(impl->h_g1.ptr, flat_g1, (size_t)total_inc);
      if (cudaMemcpyAsync(impl->d_g0.ptr, impl->h_g0.ptr, (size_t)total_inc,
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_g1.ptr, impl->h_g1.ptr, (size_t)total_inc,
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    } else {
      if (cudaMemcpyAsync(impl->d_g0.ptr, flat_g0, (size_t)total_inc,
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_g1.ptr, flat_g1, (size_t)total_inc,
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    }
  }
  if (pin_in) {
    std::memcpy(impl->h_part.ptr, part_loc, (size_t)loc);
    if (cudaMemcpyAsync(impl->d_part.ptr, impl->h_part.ptr, (size_t)loc,
                        cudaMemcpyHostToDevice, st) != cudaSuccess)
      return false;
  } else if (cudaMemcpyAsync(impl->d_part.ptr, part_loc, (size_t)loc,
                             cudaMemcpyHostToDevice, st) != cudaSuccess) {
    return false;
  }

  int blocks = (loc + 255) / 256;
  if (p_q10 > 0 && p_q10 < 1024) {
    PfLut9 lut{};
    double p = (double)p_q10 / 1024.0;
    double q = 1.0 - p;
    double pw = p;
    for (int c = 0; c < 9; ++c) {
      lut.v[c] = (int)(pw * 1024.0 + 0.5);
      pw *= q;
    }
    k_jet_eval_gains_pfanout<<<blocks, 256, 0, st>>>(
        loc, impl->nnets, impl->d_vptr.ptr, impl->d_vnets.ptr,
        impl->has_net_w ? impl->d_net_w.ptr : nullptr,
        impl->d_g0.ptr, impl->d_g1.ptr, impl->d_part.ptr, lut,
        impl->d_gains.ptr, impl->d_boundary.ptr);
  } else {
    k_jet_eval_gains<<<blocks, 256, 0, st>>>(
        loc, impl->nnets, impl->d_vptr.ptr, impl->d_vnets.ptr,
        impl->has_net_w ? impl->d_net_w.ptr : nullptr,
        impl->d_g0.ptr, impl->d_g1.ptr, impl->d_part.ptr, impl->d_gains.ptr,
        impl->d_boundary.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  out_gains.resize((size_t)loc);
  out_boundary.resize((size_t)loc);
  if (use_pinned && impl->h_gains.ensure((size_t)loc) && impl->h_boundary.ensure((size_t)loc)) {
    if (cudaMemcpyAsync(impl->h_gains.ptr, impl->d_gains.ptr,
                        (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->h_boundary.ptr, impl->d_boundary.ptr,
                        (size_t)loc, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
      return false;
    std::memcpy(out_gains.data(), impl->h_gains.ptr, (size_t)loc * sizeof(int));
    std::memcpy(out_boundary.data(), impl->h_boundary.ptr, (size_t)loc);
  } else {
    if (cudaMemcpyAsync(out_gains.data(), impl->d_gains.ptr,
                        (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(out_boundary.data(), impl->d_boundary.ptr, (size_t)loc,
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
      return false;
  }
  return true;
}

GpuDetJetSim::~GpuDetJetSim() = default;

bool GpuDetJetSim::upload(int n_nets, int m_cands, const int* sn_ptr,
                          const int* sn_movers, const int* sn_s0,
                          const int* sn_s1, const int* sn_w,
                          const uint8_t* cand_from) {
  if (!dist_cuda_available() || n_nets <= 0 || m_cands <= 0) return false;
  if (!impl) {
    static GpuDetJetContext pool;
    impl = &pool;
  }
  impl->n_nets = n_nets;
  impl->m_cands = m_cands;
  int total_movers = sn_ptr[n_nets];
  if (!impl->d_sn_ptr.ensure((size_t)n_nets + 1) ||
      !impl->d_sn_movers.ensure((size_t)std::max(1, total_movers)) ||
      !impl->d_sn_s0.ensure((size_t)n_nets) ||
      !impl->d_sn_s1.ensure((size_t)n_nets) ||
      !impl->d_sn_w.ensure((size_t)n_nets) ||
      !impl->d_cand_from.ensure((size_t)m_cands) ||
      !impl->d_alive.ensure((size_t)m_cands) ||
      !impl->d_real_gain.ensure((size_t)m_cands))
    return false;

  if (!upload_h2d(impl->d_sn_ptr, sn_ptr, (size_t)n_nets + 1) ||
      !upload_h2d(impl->d_sn_movers, sn_movers, (size_t)total_movers) ||
      !upload_h2d(impl->d_sn_s0, sn_s0, (size_t)n_nets) ||
      !upload_h2d(impl->d_sn_s1, sn_s1, (size_t)n_nets) ||
      !upload_h2d(impl->d_sn_w, sn_w, (size_t)n_nets) ||
      !upload_h2d(impl->d_cand_from, cand_from, (size_t)m_cands))
    return false;
  return true;
}

bool GpuDetJetSim::eval_pass(const uint8_t* alive,
                             std::vector<int>& out_real_gain) {
  if (!impl || impl->n_nets <= 0 || impl->m_cands <= 0) return false;
  if (!upload_h2d(impl->d_alive, alive, (size_t)impl->m_cands)) return false;
  if (cudaMemset(impl->d_real_gain.ptr, 0,
                 (size_t)impl->m_cands * sizeof(int)) != cudaSuccess)
    return false;

  int blocks = (impl->n_nets + 255) / 256;
  k_det_jet_sim<<<blocks, 256>>>(
      impl->n_nets, impl->d_sn_ptr.ptr, impl->d_sn_movers.ptr,
      impl->d_sn_s0.ptr, impl->d_sn_s1.ptr, impl->d_sn_w.ptr,
      impl->d_cand_from.ptr, impl->d_alive.ptr, impl->d_real_gain.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  out_real_gain.resize((size_t)impl->m_cands);
  return cudaMemcpy(out_real_gain.data(), impl->d_real_gain.ptr,
                    (size_t)impl->m_cands * sizeof(int),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

namespace {

// WS8 Split Pool 1: initialize CUDA default stream-ordered mempool cleanly with
// infinite release threshold so transient workspace allocations never stall
// multi-GPU barriers or bloat HBM across coarsening stack levels.
cudaMemPool_t ensure_gpu_mempool() {
  static bool init = false;
  static cudaMemPool_t pool = nullptr;
  if (!init) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
      uint64_t thresh = UINT64_MAX;
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
    init = true;
  }
  return pool;
}

template <typename T>
struct PoolBuf {
  T* ptr = nullptr;
  size_t count = 0;
  cudaStream_t st = nullptr;

  bool alloc(size_t n, cudaStream_t stream) {
    free();
    if (n == 0) return true;
    ensure_gpu_mempool();
    st = stream;
    if (cudaMallocAsync(&ptr, n * sizeof(T), st) != cudaSuccess) {
      ptr = nullptr;
      return false;
    }
    count = n;
    return true;
  }
  void free() {
    if (ptr) {
      cudaFreeAsync(ptr, st);
      ptr = nullptr;
      count = 0;
    }
  }
  ~PoolBuf() { free(); }
};

struct GpuAlltoallScratch {
  GpuBuf<int> d_sb, d_rb;
};
GpuAlltoallScratch& a2a_scratch() {
  static GpuAlltoallScratch s;
  return s;
}

// ---------- WS8 GPU Arbitration Kernels ----------

__device__ __forceinline__ int dev_block_owner(int v, int nr, const int* __restrict__ v0) {
  if (nr <= 1) return 0;
  int lo = 0, hi = nr;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (v0[mid] <= v) lo = mid;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ bool dev_is_seeker(int s, int t, uint64_t seed) {
  uint64_t hs = dev_mix_net(s, seed);
  uint64_t ht = dev_mix_net(t, seed);
  if (hs != ht) return hs < ht;
  return s < t;
}

__device__ __forceinline__ unsigned long long encode_i64_ordered(int64_t v) {
  return (unsigned long long)((uint64_t)v ^ (1ULL << 63));
}

__global__ void k_arb_filter_and_count(
    int rank, int nranks, int n_total, int loc, int v0_lo, int c_max,
    int node_size, int locality_boost, uint64_t seed,
    const int* __restrict__ v0_arr, const int* __restrict__ parent,
    const int* __restrict__ weight, const int* __restrict__ in_target,
    const int64_t* __restrict__ in_score, int* __restrict__ out_my_target,
    int64_t* __restrict__ out_my_score, int* __restrict__ d_send_cnt) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int gv = v0_lo + li;
  int t = in_target[li];
  if (t < 0 || t >= n_total || t == gv || parent[gv] != gv || weight[gv] >= c_max ||
      parent[t] != t || (int64_t)weight[gv] + (int64_t)weight[t] > (int64_t)c_max) {
    out_my_target[li] = -1;
    out_my_score[li] = 0;
    return;
  }
  if (!dev_is_seeker(gv, t, seed)) {
    out_my_target[li] = -1;
    out_my_score[li] = 0;
    return;
  }
  int dest = dev_block_owner(t, nranks, v0_arr);
  int64_t sc = in_score[li];
  if (locality_boost > 0) {
    int ns = node_size > 0 ? node_size : 1;
    if ((rank / ns) == (dest / ns)) sc = sc * (1000LL + (int64_t)locality_boost) / 1000LL;
  }
  out_my_target[li] = t;
  out_my_score[li] = sc;
  if (dest != rank && dest >= 0 && dest < nranks) {
    atomicAdd(&d_send_cnt[dest], 4);
  }
}

__global__ void k_arb_pack_remote(
    int rank, int nranks, int loc, int v0_lo,
    const int* __restrict__ v0_arr, const int* __restrict__ my_target,
    const int64_t* __restrict__ my_score, int* __restrict__ d_disp_cur,
    int* __restrict__ d_sb) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int t = my_target[li];
  if (t < 0) return;
  int dest = dev_block_owner(t, nranks, v0_arr);
  if (dest == rank || dest < 0 || dest >= nranks) return;
  int pos = atomicAdd(&d_disp_cur[dest], 4);
  uint64_t usc = (uint64_t)my_score[li];
  d_sb[pos + 0] = v0_lo + li;
  d_sb[pos + 1] = t;
  d_sb[pos + 2] = (int)(uint32_t)(usc & 0xffffffffULL);
  d_sb[pos + 3] = (int)(uint32_t)(usc >> 32);
}

__global__ void k_arb_max_score_local(
    int loc, int v0_lo, const int* __restrict__ parent,
    const int* __restrict__ my_target, const int64_t* __restrict__ my_score,
    unsigned long long* __restrict__ best_sc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = my_target[li];
  if (d < v0_lo || d >= v0_lo + loc) return;
  int ld = d - v0_lo;
  if (parent[d] != d || my_target[ld] >= 0) return;
  atomicMax(&best_sc[ld], encode_i64_ordered(my_score[li]));
}

__global__ void k_arb_max_score_remote(
    int n_in, int loc, int v0_lo, const int* __restrict__ parent,
    const int* __restrict__ my_target, const int* __restrict__ d_rb,
    unsigned long long* __restrict__ best_sc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  int d = d_rb[i * 4 + 1];
  if (d < v0_lo || d >= v0_lo + loc) return;
  int ld = d - v0_lo;
  if (parent[d] != d || my_target[ld] >= 0) return;
  uint32_t lo = (uint32_t)d_rb[i * 4 + 2];
  uint32_t hi = (uint32_t)d_rb[i * 4 + 3];
  int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
  atomicMax(&best_sc[ld], encode_i64_ordered(sc));
}

__global__ void k_arb_min_tie_local(
    int loc, int v0_lo, uint64_t seed, const int* __restrict__ parent,
    const int* __restrict__ my_target, const int64_t* __restrict__ my_score,
    const unsigned long long* __restrict__ best_sc,
    unsigned long long* __restrict__ best_tie) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int d = my_target[li];
  if (d < v0_lo || d >= v0_lo + loc) return;
  int ld = d - v0_lo;
  if (parent[d] != d || my_target[ld] >= 0) return;
  if (encode_i64_ordered(my_score[li]) != best_sc[ld]) return;
  int s = v0_lo + li;
  uint32_t h32 = (uint32_t)(dev_mix_net(s, seed) >> 32);
  unsigned long long key = ((unsigned long long)h32 << 32) | (unsigned long long)(uint32_t)s;
  atomicMin(&best_tie[ld], key);
}

__global__ void k_arb_min_tie_remote(
    int n_in, int loc, int v0_lo, uint64_t seed, const int* __restrict__ parent,
    const int* __restrict__ my_target, const int* __restrict__ d_rb,
    const unsigned long long* __restrict__ best_sc,
    unsigned long long* __restrict__ best_tie) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_in) return;
  int s = d_rb[i * 4 + 0];
  int d = d_rb[i * 4 + 1];
  if (s < 0 || d < v0_lo || d >= v0_lo + loc) return;
  int ld = d - v0_lo;
  if (parent[d] != d || my_target[ld] >= 0) return;
  uint32_t lo = (uint32_t)d_rb[i * 4 + 2];
  uint32_t hi = (uint32_t)d_rb[i * 4 + 3];
  int64_t sc = (int64_t)(((uint64_t)hi << 32) | lo);
  if (encode_i64_ordered(sc) != best_sc[ld]) return;
  uint32_t h32 = (uint32_t)(dev_mix_net(s, seed) >> 32);
  unsigned long long key = ((unsigned long long)h32 << 32) | (unsigned long long)(uint32_t)s;
  atomicMin(&best_tie[ld], key);
}

__global__ void k_arb_count_winners(
    int rank, int nranks, int loc, int v0_lo, const int* __restrict__ v0_arr,
    const unsigned long long* __restrict__ best_tie, int* __restrict__ d_loc_cnt,
    int* __restrict__ d_rem_cnt) {
  int ld = blockIdx.x * blockDim.x + threadIdx.x;
  if (ld >= loc) return;
  unsigned long long t = best_tie[ld];
  if (t == ULLONG_MAX) return;
  int s = (int)(uint32_t)(t & 0xffffffffULL);
  int own = dev_block_owner(s, nranks, v0_arr);
  if (own == rank) atomicAdd(d_loc_cnt, 1);
  else if (own >= 0 && own < nranks) atomicAdd(&d_rem_cnt[own], 2);
}

__global__ void k_arb_pack_winners(
    int rank, int nranks, int loc, int v0_lo, const int* __restrict__ v0_arr,
    const unsigned long long* __restrict__ best_tie, int* __restrict__ d_loc_cur,
    int* __restrict__ out_loc_s, int* __restrict__ out_loc_d,
    int* __restrict__ d_rem_disp, int* __restrict__ d_sb) {
  int ld = blockIdx.x * blockDim.x + threadIdx.x;
  if (ld >= loc) return;
  unsigned long long t = best_tie[ld];
  if (t == ULLONG_MAX) return;
  int s = (int)(uint32_t)(t & 0xffffffffULL);
  int d = v0_lo + ld;
  int own = dev_block_owner(s, nranks, v0_arr);
  if (own == rank) {
    int p = atomicAdd(d_loc_cur, 1);
    out_loc_s[p] = s;
    out_loc_d[p] = d;
  } else if (own >= 0 && own < nranks) {
    int p = atomicAdd(&d_rem_disp[own], 2);
    d_sb[p + 0] = s;
    d_sb[p + 1] = d;
  }
}

__global__ void k_patch_proposals(int count, int loc, const int* __restrict__ li_ids,
                                  const int* __restrict__ targets,
                                  const int64_t* __restrict__ scores,
                                  int* __restrict__ out_target,
                                  int64_t* __restrict__ out_score) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int li = li_ids[i];
  if (li >= 0 && li < loc) {
    out_target[li] = targets[i];
    out_score[li] = scores[i];
  }
}

__global__ void k_sum_i32_to_i64(int n, const int* __restrict__ a, unsigned long long* __restrict__ out) {
  __shared__ unsigned long long ssum;
  if (threadIdx.x == 0) ssum = 0ULL;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long v = (i < n) ? (unsigned long long)(uint32_t)a[i] : 0ULL;
  // warp sum
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0 && v > 0) atomicAdd(&ssum, v);
  __syncthreads();
  if (threadIdx.x == 0 && ssum > 0) atomicAdd(out, ssum);
}

// ---------- WS9 Remap & Incidence Kernels ----------

__device__ __forceinline__ uint64_t dev_hash_pins_arr(const int* pins, int len) {
  uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)(uint32_t)len;
  for (int i = 0; i < len; ++i) {
    uint64_t x = (uint64_t)(uint32_t)pins[i] * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebull;
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  }
  return h ^ (h >> 31);
}

__device__ __forceinline__ int dev_majority_owner_sorted(
    const int* pins, int len, int nranks, const int* __restrict__ v0, uint64_t pin_hash) {
  if (nranks <= 1 || len <= 0) return 0;
  auto tie_of = [pin_hash](int r) -> uint64_t {
    uint64_t x = pin_hash ^ ((uint64_t)(uint32_t)r * 0x9e3779b97f4a7c15ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  };
  int best_r = 0, best_cnt = 0;
  uint64_t best_tie = ~0ULL;
  int cur_r = -1, cur_cnt = 0;
  auto consider = [&](int r, int cnt) {
    if (cnt <= 0) return;
    if (cnt > best_cnt) {
      best_cnt = cnt;
      best_r = r;
      best_tie = tie_of(r);
    } else if (cnt == best_cnt) {
      uint64_t t = tie_of(r);
      if (t < best_tie || (t == best_tie && r < best_r)) {
        best_r = r;
        best_tie = t;
      }
    }
  };
  for (int i = 0; i < len; ++i) {
    int r = dev_block_owner(pins[i], nranks, v0);
    if (r == cur_r) cur_cnt++;
    else {
      consider(cur_r, cur_cnt);
      cur_r = r;
      cur_cnt = 1;
    }
  }
  consider(cur_r, cur_cnt);
  return (best_r >= 0 && best_r < nranks) ? best_r : 0;
}

__global__ void k_remap_small_owned(
    int n_owned, int n, int n_new, int nranks, bool majority_owner,
    const int* __restrict__ v0_arr, const int* __restrict__ map_arr,
    const int64_t* __restrict__ owned_ptr, const int* __restrict__ owned_data,
    int* __restrict__ out_len, uint64_t* __restrict__ out_hash,
    int* __restrict__ out_dest, int* __restrict__ out_pins_buf) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i];
  int64_t e = owned_ptr[i + 1];
  int orig_len = (int)(e - b);
  if (orig_len <= 1 || orig_len > 64) {
    out_len[i] = (orig_len > 64) ? -1 : 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  int buf[64];
  int k = 0;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v >= 0 && v < n) {
      int m = map_arr[v];
      if (m >= 0 && m < n_new) buf[k++] = m;
    }
  }
  if (k <= 1) {
    out_len[i] = 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  // Insertion sort (small n <= 64, branch-light in registers).
  for (int a = 1; a < k; ++a) {
    int key = buf[a];
    int c = a - 1;
    while (c >= 0 && buf[c] > key) {
      buf[c + 1] = buf[c];
      c--;
    }
    buf[c + 1] = key;
  }
  int u = 1;
  for (int a = 1; a < k; ++a) {
    if (buf[a] != buf[u - 1]) buf[u++] = buf[a];
  }
  if (u <= 1) {
    out_len[i] = 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  for (int a = 0; a < u; ++a) out_pins_buf[b + a] = buf[a];
  uint64_t h = dev_hash_pins_arr(buf, u);
  out_len[i] = u;
  out_hash[i] = h;
  out_dest[i] = majority_owner ? dev_majority_owner_sorted(buf, u, nranks, v0_arr, h)
                               : (int)(h % (uint64_t)nranks);
}

__global__ void k_pack_remapped_pins(
    int n_owned, const int64_t* __restrict__ orig_ptr,
    const int* __restrict__ in_pins_buf, const int* __restrict__ out_len,
    const int64_t* __restrict__ out_off, int* __restrict__ packed_pins) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int u = out_len[i];
  if (u <= 0) return;
  int64_t src_b = orig_ptr[i];
  int64_t dst_b = out_off[i];
  for (int a = 0; a < u; ++a) packed_pins[dst_b + a] = in_pins_buf[src_b + a];
}

__global__ void k_extract_inc_deg_and_data(
    int n_uniq, int loc, const uint64_t* __restrict__ uniq_keys,
    int* __restrict__ deg, int* __restrict__ out_inc_data) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_uniq) return;
  uint64_t kv = uniq_keys[i];
  int lv = (int)(uint32_t)(kv >> 32);
  int e = (int)(uint32_t)(kv & 0xffffffffULL);
  out_inc_data[i] = e;
  if (lv >= 0 && lv < loc) atomicAdd(&deg[lv], 1);
}

bool ensure_device_alltoall_slab(int st, int rt, int** out_d_sb, int** out_d_rb) {
  auto& sc = a2a_scratch();
  if (st > 0 && !sc.d_sb.ensure((size_t)st)) return false;
  if (rt > 0 && !sc.d_rb.ensure((size_t)rt)) return false;
  *out_d_sb = st > 0 ? sc.d_sb.ptr : nullptr;
  *out_d_rb = rt > 0 ? sc.d_rb.ptr : nullptr;
  return true;
}

#ifdef DIST_MPI_NCCL
struct NcclNodeCtx {
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
};

std::unordered_map<uint64_t, NcclNodeCtx>& nccl_comms_map() {
  static std::unordered_map<uint64_t, NcclNodeCtx> m;
  return m;
}
#endif

}  // namespace

bool dist_cuda_comm_ensure(int st, int rt, int** out_d_sb, int** out_d_rb) {
  if (!dist_cuda_available() || st < 0 || rt < 0) return false;
  return ensure_device_alltoall_slab(st, rt, out_d_sb, out_d_rb);
}

bool dist_cuda_stage_alltoallv_prep(int st, const int* h_sb, int rt,
                                    int** out_d_sb, int** out_d_rb) {
  if (!dist_cuda_available() || st < 0 || rt < 0) return false;
  if (!ensure_device_alltoall_slab(st, rt, out_d_sb, out_d_rb)) return false;
  if (st > 0 && cudaMemcpy(*out_d_sb, h_sb,
                           (size_t)st * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  cudaDeviceSynchronize();
  return true;
}

bool dist_cuda_stage_alltoallv_finish(int rt, int* h_rb) {
  if (rt <= 0) return true;
  return cudaMemcpy(h_rb, a2a_scratch().d_rb.ptr,
                    (size_t)rt * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool dist_cuda_copy_d2d(int* dst, const int* src, int count) {
  if (count <= 0) return true;
  if (!dst || !src) return false;
  return cudaMemcpy(dst, src, (size_t)count * sizeof(int), cudaMemcpyDeviceToDevice) == cudaSuccess;
}

void dist_cuda_sync_device() {
  if (dist_cuda_available()) cudaDeviceSynchronize();
}

bool dist_cuda_nccl_available() {
#ifdef DIST_MPI_NCCL
  return dist_cuda_p2p_nvlink_available();
#else
  return false;
#endif
}

bool dist_cuda_nccl_get_unique_id(uint8_t out_id[128]) {
#ifdef DIST_MPI_NCCL
  static_assert(sizeof(ncclUniqueId) <= 128, "ncclUniqueId > 128");
  std::memset(out_id, 0, 128);
  ncclUniqueId id{};
  if (ncclGetUniqueId(&id) != ncclSuccess) return false;
  std::memcpy(out_id, &id, sizeof(id));
  return true;
#else
  (void)out_id;
  return false;
#endif
}

bool dist_cuda_nccl_init_node(uint64_t comm_key, int local_rank, int local_size,
                              const uint8_t id[128]) {
#ifdef DIST_MPI_NCCL
  if (!dist_cuda_nccl_available() || comm_key == 0 || local_size <= 1) return false;
  auto& mp = nccl_comms_map();
  if (mp.count(comm_key)) return true;
  ncclUniqueId uid{};
  std::memcpy(&uid, id, sizeof(uid));
  NcclNodeCtx ctx;
  if (cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  if (ncclCommInitRank(&ctx.comm, local_size, uid, local_rank) != ncclSuccess) {
    cudaStreamDestroy(ctx.stream);
    return false;
  }
  mp.emplace(comm_key, ctx);
  return true;
#else
  (void)comm_key;
  (void)local_rank;
  (void)local_size;
  (void)id;
  return false;
#endif
}

bool dist_cuda_nccl_alltoallv(uint64_t comm_key, int local_rank, int local_size,
                              int rank_base, const int* sc, const int* sd,
                              const int* d_sb, const int* rc, const int* rd,
                              int* d_rb) {
#ifdef DIST_MPI_NCCL
  auto& mp = nccl_comms_map();
  auto it = mp.find(comm_key);
  if (it == mp.end() || !it->second.comm) return false;
  cudaStream_t st = it->second.stream;
  int self_r = rank_base + local_rank;
  if (sc[self_r] > 0) {
    if (cudaMemcpyAsync(d_rb + rd[self_r], d_sb + sd[self_r],
                        (size_t)sc[self_r] * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)
      return false;
  }
  if (ncclGroupStart() != ncclSuccess) return false;
  bool ok = true;
  for (int lr = 0; lr < local_size; ++lr) {
    if (lr == local_rank) continue;
    int r = rank_base + lr;
    if (sc[r] > 0 &&
        ncclSend(d_sb + sd[r], (size_t)sc[r], ncclInt32, lr, it->second.comm, st) != ncclSuccess) {
      ok = false;
    }
    if (rc[r] > 0 &&
        ncclRecv(d_rb + rd[r], (size_t)rc[r], ncclInt32, lr, it->second.comm, st) != ncclSuccess) {
      ok = false;
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !ok) return false;
  return cudaStreamSynchronize(st) == cudaSuccess;
#else
  (void)comm_key;
  (void)local_rank;
  (void)local_size;
  (void)rank_base;
  (void)sc;
  (void)sd;
  (void)d_sb;
  (void)rc;
  (void)rd;
  (void)d_rb;
  return false;
#endif
}

void dist_cuda_nccl_destroy(uint64_t comm_key) {
#ifdef DIST_MPI_NCCL
  auto& mp = nccl_comms_map();
  auto it = mp.find(comm_key);
  if (it == mp.end()) return;
  if (it->second.comm) ncclCommDestroy(it->second.comm);
  if (it->second.stream) cudaStreamDestroy(it->second.stream);
  mp.erase(it);
#else
  (void)comm_key;
#endif
}

bool GpuClusterGraph::arb_prepare_and_pack(
    int rank, int nranks, int n_total, int loc, int v0_lo, int c_max,
    int node_size, int locality_boost, uint64_t seed, const int* v0_arr,
    const int* parent, const int* weight, bool skip_pw_upload, bool use_pinned,
    int pass_id, std::vector<int>& out_send_cnt, std::vector<int>& out_send_buf,
    int* out_d_sb, bool direct_device_buf) {
  (void)pass_id;
  (void)out_d_sb;
  if (!impl || impl->loc != loc || impl->n_total != n_total || loc <= 0) return false;
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  ensure_gpu_mempool();

  if (!impl->d_v0_arr.ensure((size_t)nranks + 1) ||
      !impl->d_my_target.ensure((size_t)loc) ||
      !impl->d_my_score.ensure((size_t)loc) ||
      !impl->d_arb_cnt.ensure((size_t)std::max(1, nranks)) ||
      !impl->d_arb_disp.ensure((size_t)std::max(1, nranks)))
    return false;

  if (!skip_pw_upload || !impl->pw_ready) {
    if (use_pinned && impl->h_parent.ensure((size_t)n_total) &&
        impl->h_weight.ensure((size_t)n_total)) {
      std::memcpy(impl->h_parent.ptr, parent, (size_t)n_total * sizeof(int));
      std::memcpy(impl->h_weight.ptr, weight, (size_t)n_total * sizeof(int));
      if (cudaMemcpyAsync(impl->d_parent.ptr, impl->h_parent.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_weight.ptr, impl->h_weight.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    } else {
      if (cudaMemcpyAsync(impl->d_parent.ptr, parent, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(impl->d_weight.ptr, weight, (size_t)n_total * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    }
    impl->pw_ready = true;
  }

  if (cudaMemcpyAsync(impl->d_v0_arr.ptr, v0_arr, (size_t)(nranks + 1) * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemsetAsync(impl->d_arb_cnt.ptr, 0, (size_t)nranks * sizeof(int), st) != cudaSuccess)
    return false;

  int blocks = (loc + 255) / 256;
  k_arb_filter_and_count<<<blocks, 256, 0, st>>>(
      rank, nranks, n_total, loc, v0_lo, c_max, node_size, locality_boost, seed,
      impl->d_v0_arr.ptr, impl->d_parent.ptr, impl->d_weight.ptr,
      impl->d_target.ptr, impl->d_score.ptr, impl->d_my_target.ptr,
      impl->d_my_score.ptr, impl->d_arb_cnt.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  out_send_cnt.assign((size_t)nranks, 0);
  if (cudaMemcpyAsync(out_send_cnt.data(), impl->d_arb_cnt.ptr, (size_t)nranks * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return false;

  std::vector<int> sdisp((size_t)nranks, 0);
  int total_send = 0;
  for (int r = 0; r < nranks; ++r) {
    sdisp[(size_t)r] = total_send;
    total_send += out_send_cnt[(size_t)r];
  }
  out_send_buf.clear();
  if (total_send <= 0) return true;

  int *d_sb = nullptr, *d_rb_unused = nullptr;
  if (!ensure_device_alltoall_slab(total_send, 0, &d_sb, &d_rb_unused)) return false;
  if (cudaMemcpyAsync(impl->d_arb_disp.ptr, sdisp.data(), (size_t)nranks * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess)
    return false;
  k_arb_pack_remote<<<blocks, 256, 0, st>>>(
      rank, nranks, loc, v0_lo, impl->d_v0_arr.ptr, impl->d_my_target.ptr,
      impl->d_my_score.ptr, impl->d_arb_disp.ptr, d_sb);
  if (cudaGetLastError() != cudaSuccess) return false;

  if (!direct_device_buf) {
    out_send_buf.resize((size_t)total_send);
    if (cudaMemcpyAsync(out_send_buf.data(), d_sb, (size_t)total_send * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess)
      return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool GpuClusterGraph::arb_arbitrate_incoming(
    int rank, int nranks, int n_total, int loc, int v0_lo, uint64_t seed,
    const int* h_recv_buf, int rt_ints, bool recv_on_device, int* d_rb_ptr,
    std::vector<int>& out_acc_send_cnt, std::vector<int>& out_acc_send_buf,
    int* out_d_acc_sb, bool direct_device_buf) {
  (void)n_total;
  (void)out_d_acc_sb;
  if (!impl || impl->loc != loc || loc <= 0) return false;
  cudaStream_t st = impl->stream;
  if (!impl->d_best_sc.ensure((size_t)loc) ||
      !impl->d_best_tie.ensure((size_t)loc) ||
      !impl->d_loc_acc_cnt.ensure(1))
    return false;

  // Set d_best_sc to 0 (encoded LLONG_MIN), d_best_tie to 0xFF... (ULLONG_MAX).
  if (cudaMemsetAsync(impl->d_best_sc.ptr, 0, (size_t)loc * sizeof(unsigned long long), st) != cudaSuccess ||
      cudaMemsetAsync(impl->d_best_tie.ptr, 0xFF, (size_t)loc * sizeof(unsigned long long), st) != cudaSuccess ||
      cudaMemsetAsync(impl->d_loc_acc_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(impl->d_arb_cnt.ptr, 0, (size_t)nranks * sizeof(int), st) != cudaSuccess)
    return false;

  const int* d_rb = nullptr;
  int n_in = rt_ints / 4;
  if (n_in > 0) {
    if (recv_on_device && d_rb_ptr) {
      d_rb = d_rb_ptr;
    } else {
      int *d_sb_unused = nullptr, *d_rb_alloc = nullptr;
      if (!ensure_device_alltoall_slab(0, rt_ints, &d_sb_unused, &d_rb_alloc)) return false;
      if (cudaMemcpyAsync(d_rb_alloc, h_recv_buf, (size_t)rt_ints * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
      d_rb = d_rb_alloc;
    }
  }

  int vblocks = (loc + 255) / 256;
  k_arb_max_score_local<<<vblocks, 256, 0, st>>>(
      loc, v0_lo, impl->d_parent.ptr, impl->d_my_target.ptr,
      impl->d_my_score.ptr, impl->d_best_sc.ptr);
  if (n_in > 0) {
    int rblocks = (n_in + 255) / 256;
    k_arb_max_score_remote<<<rblocks, 256, 0, st>>>(
        n_in, loc, v0_lo, impl->d_parent.ptr, impl->d_my_target.ptr,
        d_rb, impl->d_best_sc.ptr);
  }
  k_arb_min_tie_local<<<vblocks, 256, 0, st>>>(
      loc, v0_lo, seed, impl->d_parent.ptr, impl->d_my_target.ptr,
      impl->d_my_score.ptr, impl->d_best_sc.ptr, impl->d_best_tie.ptr);
  if (n_in > 0) {
    int rblocks = (n_in + 255) / 256;
    k_arb_min_tie_remote<<<rblocks, 256, 0, st>>>(
        n_in, loc, v0_lo, seed, impl->d_parent.ptr, impl->d_my_target.ptr,
        d_rb, impl->d_best_sc.ptr, impl->d_best_tie.ptr);
  }
  k_arb_count_winners<<<vblocks, 256, 0, st>>>(
      rank, nranks, loc, v0_lo, impl->d_v0_arr.ptr, impl->d_best_tie.ptr,
      impl->d_loc_acc_cnt.ptr, impl->d_arb_cnt.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int loc_cnt = 0;
  out_acc_send_cnt.assign((size_t)nranks, 0);
  if (cudaMemcpyAsync(&loc_cnt, impl->d_loc_acc_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(out_acc_send_cnt.data(), impl->d_arb_cnt.ptr, (size_t)nranks * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return false;
  impl->last_loc_acc = loc_cnt;

  std::vector<int> sdisp((size_t)nranks, 0);
  int total_acc = 0;
  for (int r = 0; r < nranks; ++r) {
    sdisp[(size_t)r] = total_acc;
    total_acc += out_acc_send_cnt[(size_t)r];
  }
  if (loc_cnt > 0 && (!impl->d_local_acc_s.ensure((size_t)loc_cnt) ||
                      !impl->d_local_acc_d.ensure((size_t)loc_cnt)))
    return false;
  int *d_sb = nullptr, *d_rb_unused = nullptr;
  if (total_acc > 0 && !ensure_device_alltoall_slab(total_acc, 0, &d_sb, &d_rb_unused)) return false;

  if (cudaMemsetAsync(impl->d_loc_acc_cnt.ptr, 0, sizeof(int), st) != cudaSuccess ||
      cudaMemcpyAsync(impl->d_arb_disp.ptr, sdisp.data(), (size_t)nranks * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess)
    return false;

  if (loc_cnt > 0 || total_acc > 0) {
    k_arb_pack_winners<<<vblocks, 256, 0, st>>>(
        rank, nranks, loc, v0_lo, impl->d_v0_arr.ptr, impl->d_best_tie.ptr,
        impl->d_loc_acc_cnt.ptr, impl->d_local_acc_s.ptr, impl->d_local_acc_d.ptr,
        impl->d_arb_disp.ptr, d_sb);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  out_acc_send_buf.clear();
  if (total_acc > 0 && !direct_device_buf) {
    out_acc_send_buf.resize((size_t)total_acc);
    if (cudaMemcpyAsync(out_acc_send_buf.data(), d_sb, (size_t)total_acc * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess)
      return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool GpuClusterGraph::arb_collect_local_pairs(
    int rank, int nranks, int loc, int v0_lo, const int* h_acc_recv, int rt_ints,
    bool recv_on_device, int* d_acc_rb_ptr, std::vector<int>& out_mv,
    std::vector<int>& out_jn) {
  (void)rank;
  (void)nranks;
  (void)loc;
  (void)v0_lo;
  if (!impl) return false;
  cudaStream_t st = impl->stream;
  int loc_cnt = impl->last_loc_acc;
  int rem_cnt = rt_ints / 2;
  out_mv.resize((size_t)(loc_cnt + rem_cnt));
  out_jn.resize((size_t)(loc_cnt + rem_cnt));
  if (loc_cnt > 0) {
    if (cudaMemcpyAsync(out_mv.data(), impl->d_local_acc_s.ptr, (size_t)loc_cnt * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(out_jn.data(), impl->d_local_acc_d.ptr, (size_t)loc_cnt * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess)
      return false;
  }
  if (rem_cnt > 0) {
    std::vector<int> tmp_rem;
    const int* rptr = h_acc_recv;
    if (recv_on_device && d_acc_rb_ptr) {
      tmp_rem.resize((size_t)rt_ints);
      if (cudaMemcpyAsync(tmp_rem.data(), d_acc_rb_ptr, (size_t)rt_ints * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess)
        return false;
      rptr = tmp_rem.data();
    } else if (cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    for (int i = 0; i < rem_cnt; ++i) {
      out_mv[(size_t)loc_cnt + i] = rptr[i * 2];
      out_jn[(size_t)loc_cnt + i] = rptr[i * 2 + 1];
    }
  } else if (cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  return true;
}

bool GpuClusterGraph::apply_merges_and_stats(
    int n_total, int loc, int v0_lo, int n_pairs, const int* mv_ids,
    const int* jn_ids, bool do_download_pw, int* out_parent, int* out_weight,
    int64_t& out_moved_w, int& out_joins) {
  (void)loc;
  (void)v0_lo;
  out_moved_w = 0;
  out_joins = n_pairs;
  if (!impl || !impl->pw_ready || impl->n_total != n_total || n_total <= 0) return false;
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  if (n_pairs > 0) {
    if (!impl->d_pair_mv.ensure((size_t)n_pairs) ||
        !impl->d_pair_jn.ensure((size_t)n_pairs) ||
        !impl->d_mv_w.ensure((size_t)n_pairs) ||
        !impl->d_parent_tmp.ensure((size_t)n_total) ||
        !impl->d_moved_w_sum.ensure(1))
      return false;
    if (cudaMemcpyAsync(impl->d_pair_mv.ptr, mv_ids, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl->d_pair_jn.ptr, jn_ids, (size_t)n_pairs * sizeof(int),
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemsetAsync(impl->d_moved_w_sum.ptr, 0, sizeof(unsigned long long), st) != cudaSuccess)
      return false;
    int p_blocks = (n_pairs + 255) / 256;
    int v_blocks = (n_total + 255) / 256;
    k_apply_pair_parent<<<p_blocks, 256, 0, st>>>(
        n_pairs, impl->d_pair_mv.ptr, impl->d_pair_jn.ptr,
        impl->d_parent.ptr, impl->d_weight.ptr, impl->d_mv_w.ptr);
    k_flatten_parent_step<<<v_blocks, 256, 0, st>>>(
        n_total, impl->d_parent.ptr, impl->d_parent_tmp.ptr);
    cudaMemcpyAsync(impl->d_parent.ptr, impl->d_parent_tmp.ptr,
                    (size_t)n_total * sizeof(int), cudaMemcpyDeviceToDevice, st);
    k_apply_pair_weight<<<p_blocks, 256, 0, st>>>(
        n_pairs, impl->d_pair_mv.ptr, impl->d_mv_w.ptr,
        impl->d_parent.ptr, impl->d_weight.ptr);
    k_sum_i32_to_i64<<<p_blocks, 256, 0, st>>>(
        n_pairs, impl->d_mv_w.ptr, impl->d_moved_w_sum.ptr);
    unsigned long long mw = 0;
    if (cudaMemcpyAsync(&mw, impl->d_moved_w_sum.ptr, sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess)
      return false;
    if (do_download_pw && out_parent && out_weight) {
      if (cudaMemcpyAsync(out_parent, impl->d_parent.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaMemcpyAsync(out_weight, impl->d_weight.ptr, (size_t)n_total * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess)
        return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    out_moved_w = (int64_t)mw;
    return true;
  }
  if (do_download_pw && out_parent && out_weight) {
    return this->download_pw(n_total, out_parent, out_weight);
  }
  return true;
}

bool GpuClusterGraph::patch_proposals(int loc, int count, const int* li_ids,
                                      const int* targets, const int64_t* scores) {
  if (!impl || impl->loc != loc || count < 0) return false;
  if (count == 0) return true;
  cudaStream_t st = impl->stream;
  PoolBuf<int> d_li, d_t;
  PoolBuf<int64_t> d_s;
  bool ok = d_li.alloc((size_t)count, st) && d_t.alloc((size_t)count, st) &&
            d_s.alloc((size_t)count, st) &&
            cudaMemcpyAsync(d_li.ptr, li_ids, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_t.ptr, targets, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_s.ptr, scores, (size_t)count * sizeof(int64_t), cudaMemcpyHostToDevice, st) == cudaSuccess;
  if (ok) {
    int blocks = (count + 255) / 256;
    k_patch_proposals<<<blocks, 256, 0, st>>>(
        count, loc, d_li.ptr, d_t.ptr, d_s.ptr, impl->d_target.ptr, impl->d_score.ptr);
    ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
  }
  d_s.free();
  d_t.free();
  d_li.free();
  return ok;
}

bool GpuClusterGraph::download_pw(int n_total, int* out_parent, int* out_weight) {
  if (!impl || !impl->pw_ready || impl->n_total != n_total || n_total <= 0) return false;
  cudaStream_t st = impl->stream;
  if (cudaMemcpyAsync(out_parent, impl->d_parent.ptr, (size_t)n_total * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(out_weight, impl->d_weight.ptr, (size_t)n_total * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess)
    return false;
  return true;
}

// ---------- WS9 CUB Radix-Sort Dedup, Incidence Builder, Small-Net Remap ----------

bool dist_cuda_sort_u64_u32(int count, uint64_t* keys_inout, uint32_t* vals_inout) {
  if (!dist_cuda_available() || count <= 1) return count >= 0;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
  PoolBuf<uint64_t> d_k0, d_k1;
  PoolBuf<uint32_t> d_v0, d_v1;
  PoolBuf<uint8_t> d_tmp;
  size_t tmp_bytes = 0;
  bool ok = d_k0.alloc((size_t)count, st) && d_k1.alloc((size_t)count, st) &&
            d_v0.alloc((size_t)count, st) && d_v1.alloc((size_t)count, st) &&
            cudaMemcpyAsync(d_k0.ptr, keys_inout, (size_t)count * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_v0.ptr, vals_inout, (size_t)count * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_k0.ptr, d_k1.ptr,
                                            d_v0.ptr, d_v1.ptr, count, 0, 64, st) == cudaSuccess &&
            d_tmp.alloc(std::max<size_t>(1, tmp_bytes), st) &&
            cub::DeviceRadixSort::SortPairs(d_tmp.ptr, tmp_bytes, d_k0.ptr, d_k1.ptr,
                                            d_v0.ptr, d_v1.ptr, count, 0, 64, st) == cudaSuccess &&
            cudaMemcpyAsync(keys_inout, d_k1.ptr, (size_t)count * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, st) == cudaSuccess &&
            cudaMemcpyAsync(vals_inout, d_v1.ptr, (size_t)count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, st) == cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess;
  d_tmp.free();
  d_v1.free();
  d_v0.free();
  d_k1.free();
  d_k0.free();
  cudaStreamDestroy(st);
  return ok;
}

bool dist_cuda_build_inc_from_pairs(int loc, int64_t npairs, const uint64_t* lv_e_pairs,
                                    std::vector<int64_t>& out_inc_ptr,
                                    std::vector<int>& out_inc_data) {
  if (!dist_cuda_available() || loc <= 0) return false;
  if (npairs <= 0) {
    out_inc_ptr.assign((size_t)loc + 1, 0);
    out_inc_data.clear();
    return true;
  }
  if (npairs > (int64_t)INT_MAX) return false;
  int np = (int)npairs;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
  PoolBuf<uint64_t> d_k0, d_k1, d_uniq;
  PoolBuf<int> d_nuniq, d_deg, d_data;
  PoolBuf<uint8_t> d_tmp;
  size_t b_sort = 0, b_uniq = 0;
  bool ok = d_k0.alloc((size_t)np, st) && d_k1.alloc((size_t)np, st) &&
            d_uniq.alloc((size_t)np, st) && d_nuniq.alloc(1, st) &&
            d_deg.alloc((size_t)loc, st) &&
            cudaMemcpyAsync(d_k0.ptr, lv_e_pairs, (size_t)np * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemsetAsync(d_deg.ptr, 0, (size_t)loc * sizeof(int), st) == cudaSuccess &&
            cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_k0.ptr, d_k1.ptr, np, 0, 64, st) == cudaSuccess &&
            cub::DeviceSelect::Unique(nullptr, b_uniq, d_k1.ptr, d_uniq.ptr, d_nuniq.ptr, np, st) == cudaSuccess &&
            d_tmp.alloc(std::max<size_t>(1, std::max(b_sort, b_uniq)), st) &&
            cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_k0.ptr, d_k1.ptr, np, 0, 64, st) == cudaSuccess &&
            cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_k1.ptr, d_uniq.ptr, d_nuniq.ptr, np, st) == cudaSuccess;
  int n_uniq = 0;
  if (ok) {
    ok = cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  std::vector<int> deg;
  if (ok && n_uniq > 0) {
    ok = d_data.alloc((size_t)n_uniq, st);
    if (ok) {
      int blocks = (n_uniq + 255) / 256;
      k_extract_inc_deg_and_data<<<blocks, 256, 0, st>>>(n_uniq, loc, d_uniq.ptr, d_deg.ptr, d_data.ptr);
      ok = cudaGetLastError() == cudaSuccess;
    }
    if (ok) {
      deg.resize((size_t)loc);
      out_inc_data.resize((size_t)n_uniq);
      ok = cudaMemcpyAsync(deg.data(), d_deg.ptr, (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
           cudaMemcpyAsync(out_inc_data.data(), d_data.ptr, (size_t)n_uniq * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
    }
  } else if (ok) {
    deg.assign((size_t)loc, 0);
    out_inc_data.clear();
  }
  if (ok) {
    out_inc_ptr.resize((size_t)loc + 1);
    out_inc_ptr[0] = 0;
    for (int li = 0; li < loc; ++li) out_inc_ptr[(size_t)li + 1] = out_inc_ptr[(size_t)li] + deg[(size_t)li];
  }
  d_tmp.free();
  d_data.free();
  d_deg.free();
  d_nuniq.free();
  d_uniq.free();
  d_k1.free();
  d_k0.free();
  cudaStreamDestroy(st);
  return ok;
}

bool dist_cuda_remap_small_owned(
    int n, int n_new, int nranks, int rank, bool majority_owner,
    const int* v0_arr, const int* map_arr, int n_owned,
    const int64_t* owned_ptr, const int* owned_data,
    std::vector<int>& out_new_len, std::vector<uint64_t>& out_hash,
    std::vector<int>& out_dest, std::vector<int64_t>& out_off,
    std::vector<int>& out_pins) {
  (void)rank;
  if (!dist_cuda_available() || n <= 0 || n_owned <= 0) return false;
  int64_t tot_pins = owned_ptr[n_owned];
  if (tot_pins <= 0 || tot_pins > (int64_t)INT_MAX) return false;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;

  PoolBuf<int> d_v0, d_map, d_odata, d_len, d_dest, d_pbuf, d_packed;
  PoolBuf<int64_t> d_optr, d_out_off;
  PoolBuf<uint64_t> d_hash;
  bool ok = d_v0.alloc((size_t)nranks + 1, st) &&
            d_map.alloc((size_t)n, st) &&
            d_optr.alloc((size_t)n_owned + 1, st) &&
            d_odata.alloc((size_t)tot_pins, st) &&
            d_len.alloc((size_t)n_owned, st) &&
            d_hash.alloc((size_t)n_owned, st) &&
            d_dest.alloc((size_t)n_owned, st) &&
            d_pbuf.alloc((size_t)tot_pins, st) &&
            cudaMemcpyAsync(d_v0.ptr, v0_arr, (size_t)(nranks + 1) * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_map.ptr, map_arr, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_optr.ptr, owned_ptr, (size_t)(n_owned + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_odata.ptr, owned_data, (size_t)tot_pins * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess;
  if (ok) {
    int blocks = (n_owned + 255) / 256;
    k_remap_small_owned<<<blocks, 256, 0, st>>>(
        n_owned, n, n_new, nranks, majority_owner, d_v0.ptr, d_map.ptr,
        d_optr.ptr, d_odata.ptr, d_len.ptr, d_hash.ptr, d_dest.ptr, d_pbuf.ptr);
    out_new_len.resize((size_t)n_owned);
    out_hash.resize((size_t)n_owned);
    out_dest.resize((size_t)n_owned);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaMemcpyAsync(out_new_len.data(), d_len.ptr, (size_t)n_owned * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_hash.data(), d_hash.ptr, (size_t)n_owned * sizeof(uint64_t), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_dest.data(), d_dest.ptr, (size_t)n_owned * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  if (ok) {
    out_off.resize((size_t)n_owned + 1);
    out_off[0] = 0;
    for (int i = 0; i < n_owned; ++i) {
      int u = out_new_len[(size_t)i];
      out_off[(size_t)i + 1] = out_off[(size_t)i] + (u > 0 ? u : 0);
    }
    int64_t pack_cnt = out_off[(size_t)n_owned];
    out_pins.resize((size_t)pack_cnt);
    if (pack_cnt > 0) {
      ok = d_out_off.alloc((size_t)n_owned + 1, st) &&
           d_packed.alloc((size_t)pack_cnt, st) &&
           cudaMemcpyAsync(d_out_off.ptr, out_off.data(), (size_t)(n_owned + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, st) == cudaSuccess;
      if (ok) {
        int blocks = (n_owned + 255) / 256;
        k_pack_remapped_pins<<<blocks, 256, 0, st>>>(
            n_owned, d_optr.ptr, d_pbuf.ptr, d_len.ptr, d_out_off.ptr, d_packed.ptr);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(out_pins.data(), d_packed.ptr, (size_t)pack_cnt * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
      }
    }
  }
  d_packed.free();
  d_out_off.free();
  d_pbuf.free();
  d_dest.free();
  d_hash.free();
  d_len.free();
  d_odata.free();
  d_optr.free();
  d_map.free();
  d_v0.free();
  cudaStreamDestroy(st);
  return ok;
}

// ---------- WS12 GPU k-way SHP Gain Evaluator ----------

__global__ void k_shp_kway_best_moves(
    int loc, int k, int W2, int loc_nnets, int min_gain,
    const int* __restrict__ v_ptr, const int* __restrict__ v_nets,
    const int* __restrict__ net_wt, const uint64_t* __restrict__ net_bits,
    const int* __restrict__ part_loc, int* __restrict__ out_best_to,
    int* __restrict__ out_best_gain) {
  int li = blockIdx.x;
  if (li >= loc) return;
  int t = threadIdx.x;
  int from = part_loc[li];
  int wf = from >> 6;
  uint64_t mf = 1ULL << (from & 63);
  int wt_idx = t >> 6;
  uint64_t mt = 1ULL << (t & 63);
  int64_t g_to = 0;

  if (t < k && t != from && from >= 0 && from < k) {
    int p0 = v_ptr[li], p1 = v_ptr[li + 1];
    for (int p = p0; p < p1; ++p) {
      int le = v_nets[p];
      if (le < 0 || le >= loc_nnets) continue;
      int w = net_wt ? (net_wt[le] > 1 ? net_wt[le] : 1) : 1;
      const uint64_t* b = net_bits + (size_t)le * (size_t)W2;
      bool lose_from = ((b[2 * wf] & mf) != 0ULL) && ((b[2 * wf + 1] & mf) == 0ULL);
      bool gain_to = ((b[2 * wt_idx] & mt) == 0ULL);
      int delta = (lose_from ? 1 : 0) - (gain_to ? 1 : 0);
      g_to += (int64_t)w * (int64_t)delta;
    }
  }

  __shared__ int64_t s_g[256];
  __shared__ int s_t[256];
  s_g[t] = (t < k && t != from) ? g_to : (INT64_MIN / 4);
  s_t[t] = (t < k && t != from) ? t : INT_MAX;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (t < stride) {
      int64_t og = s_g[t + stride];
      int ot = s_t[t + stride];
      if (og > s_g[t] || (og == s_g[t] && ot < s_t[t])) {
        s_g[t] = og;
        s_t[t] = ot;
      }
    }
    __syncthreads();
  }

  if (t == 0) {
    int64_t bg = s_g[0];
    int bt = s_t[0];
    if (bt < k && bg >= (int64_t)min_gain) {
      if (bg > 2000000000LL) bg = 2000000000LL;
      if (bg < -2000000000LL) bg = -2000000000LL;
      out_best_to[li] = bt;
      out_best_gain[li] = (int)bg;
    } else {
      out_best_to[li] = -1;
      out_best_gain[li] = 0;
    }
  }
}

bool GpuJetGraph::eval_kway_best_moves(int loc, int k, int W2, int loc_nnets,
                                      const uint64_t* net_bits, const int* part_loc,
                                      int min_gain, std::vector<int>& out_best_to,
                                      std::vector<int>& out_best_gain) {
  if (!impl || impl->loc != loc || impl->nnets != loc_nnets || loc <= 0 || k <= 1 || k > 256 ||
      loc_nnets <= 0)
    return false;
  if (impl->inc_len <= 0) {
    out_best_to.assign((size_t)loc, -1);
    out_best_gain.assign((size_t)loc, 0);
    return true;
  }
  if (!impl->stream) cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
  cudaStream_t st = impl->stream;
  size_t bits_len = (size_t)loc_nnets * (size_t)W2;
  if (!impl->d_kway_bits.ensure(bits_len) || !impl->d_kway_part.ensure((size_t)loc) ||
      !impl->d_kway_to.ensure((size_t)loc) || !impl->d_kway_gain.ensure((size_t)loc))
    return false;
  if (cudaMemcpyAsync(impl->d_kway_bits.ptr, net_bits, bits_len * sizeof(uint64_t),
                      cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(impl->d_kway_part.ptr, part_loc, (size_t)loc * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess)
    return false;
  k_shp_kway_best_moves<<<loc, 256, 0, st>>>(
      loc, k, W2, loc_nnets, min_gain, impl->d_vptr.ptr, impl->d_vnets.ptr,
      impl->has_net_w ? impl->d_net_w.ptr : nullptr, impl->d_kway_bits.ptr,
      impl->d_kway_part.ptr, impl->d_kway_to.ptr, impl->d_kway_gain.ptr);
  out_best_to.resize((size_t)loc);
  out_best_gain.resize((size_t)loc);
  return cudaGetLastError() == cudaSuccess &&
         cudaMemcpyAsync(out_best_to.data(), impl->d_kway_to.ptr, (size_t)loc * sizeof(int),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_best_gain.data(), impl->d_kway_gain.ptr, (size_t)loc * sizeof(int),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
}

bool dist_cuda_kway_best_moves(int loc, int k, int W2, int loc_nnets,
                               const int* v_ptr, const int* v_nets,
                               const int* net_wt, const uint64_t* net_bits,
                               const int* part_loc, int min_gain,
                               std::vector<int>& out_best_to,
                               std::vector<int>& out_best_gain) {
  if (!dist_cuda_available() || loc <= 0 || k <= 1 || k > 256 || loc_nnets <= 0) return false;
  int total_inc = v_ptr[loc];
  if (total_inc <= 0) {
    out_best_to.assign((size_t)loc, -1);
    out_best_gain.assign((size_t)loc, 0);
    return true;
  }
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;

  PoolBuf<int> d_vptr, d_vnets, d_nwt, d_part, d_out_to, d_out_g;
  PoolBuf<uint64_t> d_bits;
  size_t bits_len = (size_t)loc_nnets * (size_t)W2;
  bool ok = d_vptr.alloc((size_t)loc + 1, st) &&
            d_vnets.alloc((size_t)total_inc, st) &&
            d_bits.alloc(bits_len, st) &&
            d_part.alloc((size_t)loc, st) &&
            d_out_to.alloc((size_t)loc, st) &&
            d_out_g.alloc((size_t)loc, st) &&
            cudaMemcpyAsync(d_vptr.ptr, v_ptr, (size_t)(loc + 1) * sizeof(int),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_vnets.ptr, v_nets, (size_t)total_inc * sizeof(int),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_bits.ptr, net_bits, bits_len * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_part.ptr, part_loc, (size_t)loc * sizeof(int),
                            cudaMemcpyHostToDevice, st) == cudaSuccess;
  if (ok && net_wt) {
    ok = d_nwt.alloc((size_t)loc_nnets, st) &&
         cudaMemcpyAsync(d_nwt.ptr, net_wt, (size_t)loc_nnets * sizeof(int),
                         cudaMemcpyHostToDevice, st) == cudaSuccess;
  }
  if (ok) {
    k_shp_kway_best_moves<<<loc, 256, 0, st>>>(
        loc, k, W2, loc_nnets, min_gain, d_vptr.ptr, d_vnets.ptr,
        net_wt ? d_nwt.ptr : nullptr, d_bits.ptr, d_part.ptr,
        d_out_to.ptr, d_out_g.ptr);
    out_best_to.resize((size_t)loc);
    out_best_gain.resize((size_t)loc);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaMemcpyAsync(out_best_to.data(), d_out_to.ptr, (size_t)loc * sizeof(int),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_best_gain.data(), d_out_g.ptr, (size_t)loc * sizeof(int),
                         cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  d_nwt.free();
  d_bits.free();
  d_out_g.free();
  d_out_to.free();
  d_part.free();
  d_vnets.free();
  d_vptr.free();
  cudaStreamDestroy(st);
  return ok;
}

#include "mpi_cuda_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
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
    int w = (e >= 0 && e < nnets) ? net_w[e] : 1;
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

  GpuBuf<int> d_vptr, d_vnets, d_eptr, d_epins;
  GpuBuf<int64_t> d_net_add;
  GpuBuf<int> d_small_verts, d_large_verts, d_cta_verts, d_ovf_list, d_ovf_state;
  GpuBuf<int> d_pool_keys, d_pool_touched;
  GpuBuf<unsigned long long> d_pool_vals;
  GpuBuf<int> d_parent, d_weight, d_comm_id;
  GpuBuf<int> d_target;
  GpuBuf<int64_t> d_score;
  GpuBuf<uint8_t> d_overflow;
};

struct GpuJetContext {
  int loc = 0;
  int nnets = 0;
  GpuBuf<int> d_vptr, d_vnets, d_net_w;
  GpuBuf<uint8_t> d_g0, d_g1, d_part;
  GpuBuf<int> d_gains;
  GpuBuf<uint8_t> d_boundary;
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
    int max_ctas = std::min(128, std::max(32, (int)(8388608ULL / (size_t)impl->pool_slots)));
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
                              int comm_pen_q10) {
  if (!impl || impl->loc != loc || impl->n_total != n_total || loc <= 0)
    return false;

  int ovf_init[2] = {impl->num_ovf, 0};
  if (cudaMemcpy(impl->d_parent.ptr, parent, (size_t)n_total * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(impl->d_weight.ptr, weight, (size_t)n_total * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(impl->d_ovf_state.ptr, ovf_init, 2 * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;

  const int* comm_arg = impl->has_comm ? impl->d_comm_id.ptr : nullptr;

  if (impl->num_small > 0) {
    int blocks = (impl->num_small + 255) / 256;
    k_cluster_propose_small<<<blocks, 256>>>(
        impl->num_small, impl->d_small_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr);
  }
  int* ovf_list_arg = (impl->pool_ctas > 0 && impl->pool_slots > 0) ? impl->d_ovf_list.ptr : nullptr;
  if (impl->num_large > 0) {
    int blocks = (impl->num_large + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_cluster_propose_warp<<<blocks, kWarpThreads>>>(
        impl->num_large, impl->d_large_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr, impl->d_ovf_state.ptr, ovf_list_arg);
  }
  if (impl->num_cta > 0) {
    k_cluster_propose_cta<<<impl->num_cta, kWarpThreads>>>(
        impl->num_cta, impl->d_cta_verts.ptr, v0, n_total, c_max,
        impl->seed, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_eptr.ptr,
        impl->d_epins.ptr, impl->d_net_add.ptr, impl->d_parent.ptr,
        impl->d_weight.ptr, comm_arg, comm_pen_q10, impl->d_target.ptr, impl->d_score.ptr,
        impl->d_overflow.ptr, impl->d_ovf_state.ptr, ovf_list_arg);
  }
  if (impl->pool_ctas > 0 && impl->pool_slots > 0) {
    k_cluster_propose_global<<<impl->pool_ctas, kWarpThreads>>>(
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
  if (cudaMemcpy(out_target.data(), impl->d_target.ptr,
                 (size_t)loc * sizeof(int),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(out_score.data(), impl->d_score.ptr,
                 (size_t)loc * sizeof(int64_t),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(out_overflow.data(), impl->d_overflow.ptr,
                 (size_t)loc * sizeof(uint8_t),
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return false;

  return true;
}

GpuJetGraph::~GpuJetGraph() = default;

bool GpuJetGraph::upload(int loc, int nnets, const int* v_ptr, const int* v_nets,
                         const int* net_w) {
  if (!dist_cuda_available() || loc <= 0 || nnets <= 0) return false;
  if (!impl) {
    static GpuJetContext pool;
    impl = &pool;
  }
  impl->loc = loc;
  impl->nnets = nnets;

  int total_inc = v_ptr[loc];
  if (!impl->d_vptr.ensure((size_t)loc + 1) ||
      !impl->d_vnets.ensure((size_t)std::max(1, total_inc)) ||
      !impl->d_net_w.ensure((size_t)nnets) ||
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
  if (cudaMemcpy(impl->d_net_w.ptr, net_w, (size_t)nnets * sizeof(int),
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;
  return true;
}

bool GpuJetGraph::eval_gains(int loc, int total_inc, const uint8_t* flat_g0,
                             const uint8_t* flat_g1, const uint8_t* part_loc,
                             std::vector<int>& out_gains,
                             std::vector<uint8_t>& out_boundary) {
  if (!impl || impl->loc != loc || loc <= 0) return false;
  if (total_inc > 0) {
    if (cudaMemcpy(impl->d_g0.ptr, flat_g0, (size_t)total_inc,
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(impl->d_g1.ptr, flat_g1, (size_t)total_inc,
                   cudaMemcpyHostToDevice) != cudaSuccess)
      return false;
  }
  if (cudaMemcpy(impl->d_part.ptr, part_loc, (size_t)loc,
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return false;

  int blocks = (loc + 255) / 256;
  k_jet_eval_gains<<<blocks, 256>>>(
      loc, impl->nnets, impl->d_vptr.ptr, impl->d_vnets.ptr, impl->d_net_w.ptr,
      impl->d_g0.ptr, impl->d_g1.ptr, impl->d_part.ptr, impl->d_gains.ptr,
      impl->d_boundary.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  out_gains.resize((size_t)loc);
  out_boundary.resize((size_t)loc);
  if (cudaMemcpy(out_gains.data(), impl->d_gains.ptr,
                 (size_t)loc * sizeof(int),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(out_boundary.data(), impl->d_boundary.ptr, (size_t)loc,
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return false;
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

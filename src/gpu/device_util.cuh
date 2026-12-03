#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {
namespace detail {

constexpr int kBlockSize = 256;
constexpr uint64_t kInvalidKey = 0xffffffffffffffffULL;

inline int grid_for(int64_t n) { return (n <= 0) ? 0 : (int)((n + kBlockSize - 1) / kBlockSize); }

// Stream-ordered RAII scratch buffer backed by cudaMallocAsync / cudaFreeAsync (default mempool).
// Use for transient per-pass/CUB workspaces; keep DevBuf (cudaMalloc) for persistent graph/NCCL
// buffers.
template <typename T>
struct ScratchBuf {
  T* ptr = nullptr;
  size_t len = 0;
  size_t cap = 0;
  cudaStream_t stream = nullptr;

  ScratchBuf() = default;
  ~ScratchBuf() { reset(); }

  ScratchBuf(const ScratchBuf&) = delete;
  ScratchBuf& operator=(const ScratchBuf&) = delete;

  ScratchBuf(ScratchBuf&& other) noexcept
      : ptr(std::exchange(other.ptr, nullptr)),
        len(std::exchange(other.len, 0)),
        cap(std::exchange(other.cap, 0)),
        stream(std::exchange(other.stream, nullptr)) {}

  ScratchBuf& operator=(ScratchBuf&& other) noexcept {
    if (this != &other) {
      reset();
      ptr = std::exchange(other.ptr, nullptr);
      len = std::exchange(other.len, 0);
      cap = std::exchange(other.cap, 0);
      stream = std::exchange(other.stream, nullptr);
    }
    return *this;
  }

  void reset() {
    if (ptr) cudaFreeAsync(ptr, stream);
    ptr = nullptr;
    len = 0;
    cap = 0;
  }

  bool ensure(size_t n, cudaStream_t st) {
    if (n <= cap && (!ptr || stream == st)) {
      len = n;
      stream = st;
      return true;
    }
    reset();
    stream = st;
    if (n == 0) return true;
    if (cudaMallocAsync(&ptr, n * sizeof(T), st) != cudaSuccess) {
      ptr = nullptr;
      return false;
    }
    len = n;
    cap = n;
    return true;
  }

  bool upload(const std::vector<T>& v, cudaStream_t st) {
    if (!ensure(v.size(), st)) return false;
    if (v.empty()) return true;
    return cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, st) ==
           cudaSuccess;
  }

  bool download(std::vector<T>& out) const {
    if (len == 0) {
      out.clear();
      return true;
    }
    if (!ptr) return false;
    out.resize(len);
    return cudaMemcpyAsync(out.data(), ptr, len * sizeof(T), cudaMemcpyDeviceToHost, stream) ==
               cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess;
  }
};

__device__ __forceinline__ int dev_block_owner(int v, int nranks, const int* __restrict__ v0) {
  int lo = 0, hi = nranks;
  while (lo + 1 < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (v >= v0[mid])
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

// Map global vertex ID `v` to contiguous extended index in [0 .. loc + n_ghost):
//   v in [v_lo, v_hi) -> local index (v - v_lo) in 1 cycle
//   otherwise         -> binary search sorted `ghost_gid[0 .. n_ghost)` -> loc + pos, or -1
__device__ __forceinline__ int dev_vtx_to_ext(int v, int v_lo, int v_hi, int loc,
                                              const int* __restrict__ ghost_gid, int n_ghost) {
  if (v >= v_lo && v < v_hi) return v - v_lo;
  if (n_ghost <= 0 || !ghost_gid) return -1;
  int lo = 0, hi = n_ghost;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (ghost_gid[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return (lo < n_ghost && ghost_gid[lo] == v) ? (loc + lo) : -1;
}

__device__ __forceinline__ int dev_upper_bound_seg(const int64_t* __restrict__ ptr, int n_segs,
                                                   int64_t pos) {
  int lo = 0, hi = n_segs;
  while (lo + 1 < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (ptr[mid] <= pos)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

// Block-cooperative tile CSR segment lookup for contiguous pin indices
// p = blockIdx.x * blockDim.x + threadIdx.x. Must be called by all threads in the block
// before any early `if (p >= tot_pins) return;`.
__device__ __forceinline__ int dev_block_find_seg(const int64_t* __restrict__ ptr, int n_segs,
                                                  int64_t tot_pins, int64_t p) {
  __shared__ int sm_lo;
  __shared__ int sm_hi;
  __shared__ int64_t sm_ptr[kBlockSize + 1];

  int64_t p_base = (int64_t)blockIdx.x * (int64_t)blockDim.x;
  int64_t p_last = p_base + (int64_t)blockDim.x - 1;
  if (p_last >= tot_pins) p_last = tot_pins - 1;

  if (threadIdx.x == 0) {
    sm_lo = (p_base < tot_pins && n_segs > 0) ? dev_upper_bound_seg(ptr, n_segs, p_base) : 0;
  }
  if (threadIdx.x == 1 || (blockDim.x == 1 && threadIdx.x == 0)) {
    sm_hi = (p_last >= p_base && p_last < tot_pins && n_segs > 0)
                ? dev_upper_bound_seg(ptr, n_segs, p_last)
                : 0;
  }
  __syncthreads();

  int lo_seg = sm_lo;
  int hi_seg = sm_hi;
  if (lo_seg == hi_seg) return (p < tot_pins) ? lo_seg : -1;

  int span = hi_seg - lo_seg + 1;
  if (span <= kBlockSize) {
    for (int i = threadIdx.x; i <= span; i += blockDim.x) {
      sm_ptr[i] = ptr[lo_seg + i];
    }
    __syncthreads();
    if (p >= tot_pins) return -1;
    int a = 0, b = span;
    while (a + 1 < b) {
      int mid = a + ((b - a) >> 1);
      if (sm_ptr[mid] <= p)
        a = mid;
      else
        b = mid;
    }
    return lo_seg + a;
  }

  if (p >= tot_pins) return -1;
  int a = lo_seg, b = hi_seg + 1;
  while (a + 1 < b) {
    int mid = a + ((b - a) >> 1);
    if (ptr[mid] <= p)
      a = mid;
    else
      b = mid;
  }
  return a;
}

__device__ __forceinline__ uint64_t dev_mix64(int v, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)v ^ (seed + 0x9e3779b97f4a7c15ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Fetch this rank's vertex range [v_lo, v_hi) and local count from device `v0` array.
inline bool fetch_v_range(cudaStream_t st, const DevBuf<int>& v0, int rank, int* v_lo, int* v_hi,
                          int* loc) {
  int vr[2] = {0, 0};
  if (v0.len >= (size_t)rank + 2) {
    if (cudaMemcpyAsync(vr, v0.ptr + rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  if (v_lo) *v_lo = vr[0];
  if (v_hi) *v_hi = vr[1];
  if (loc) *loc = std::max(0, vr[1] - vr[0]);
  return true;
}

// Fast zero-sync vertex range lookup using host-cached range on DeviceDistGraph when available.
inline bool graph_v_range(cudaStream_t st, const DeviceDistGraph& g, int rank, int* v_lo, int* v_hi,
                          int* loc) {
  if (g.has_v_range && rank == g.rank) {
    if (v_lo) *v_lo = g.v_lo;
    if (v_hi) *v_hi = g.v_hi;
    if (loc) *loc = g.loc;
    return true;
  }
  return fetch_v_range(st, g.v0, rank, v_lo, v_hi, loc);
}

// Shared CUB / array utilities defined in device_contract.cu
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n, DevBuf<int64_t>* out_ptr,
                            int64_t* total_out);
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n,
                            ScratchBuf<int64_t>* out_ptr, int64_t* total_out);
bool cub_sort_unique_i32(cudaStream_t st, int64_t count, const int* d_keys,
                         ScratchBuf<int>* d_uniq, int64_t* out_nuniq,
                         bool trim_negative = false);
bool cub_sort_unique_u64(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                         bool trim_invalid = false);
bool cub_sort_pairs_u64_i32(cudaStream_t st, int n, const uint64_t* d_keys_in,
                            ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                            ScratchBuf<int>* d_vals_out);
bool fill_iota_i32(cudaStream_t st, int n, int offset, DevBuf<int>* out);
bool pack_subset_pins(cudaStream_t st, int64_t tot_out_pins, int n_keep, const int* d_src_idx,
                      const int64_t* d_old_ptr, const int* d_old_data, const int64_t* d_new_ptr,
                      int* d_out_data);
bool compute_rank_pin_counts(cudaStream_t st, int nranks, int rank,
                             const std::vector<int>& rank_net_cnt,
                             const std::vector<int>& ship_net_disp, const int64_t* d_ship_off,
                             std::vector<int>* send_pin_cnt);

}  // namespace detail
}  // namespace gpu

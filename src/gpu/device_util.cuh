#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "gpu/device_dist_graph.hpp"

namespace gpu {
namespace detail {

constexpr int kBlockSize = 256;
constexpr uint64_t kInvalidKey = 0xffffffffffffffffULL;

inline int grid_for(int64_t n) { return (n <= 0) ? 0 : (int)((n + kBlockSize - 1) / kBlockSize); }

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

__device__ __forceinline__ uint64_t dev_mix64(int v, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)v ^ (seed + 0x9e3779b97f4a7c15ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Shared CUB / array utilities defined in device_contract.cu
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n, DevBuf<int64_t>* out_ptr,
                            int64_t* total_out);
bool cub_sort_unique_u64(cudaStream_t st, int64_t count, DevBuf<uint64_t>& d_keys,
                         DevBuf<uint64_t>* d_uniq, int64_t* out_nuniq);
bool cub_sort_pairs_u64_i32(cudaStream_t st, int n, DevBuf<uint64_t>& d_keys_in,
                            DevBuf<uint64_t>* d_keys_out, DevBuf<int>& d_vals_in,
                            DevBuf<int>* d_vals_out);
bool fill_iota_i32(cudaStream_t st, int n, int offset, DevBuf<int>* out);

}  // namespace detail
}  // namespace gpu

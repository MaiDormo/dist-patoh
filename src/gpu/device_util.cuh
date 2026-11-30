#pragma once

#include <cuda_runtime.h>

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
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n,
                            ScratchBuf<int64_t>* out_ptr, int64_t* total_out);
bool cub_sort_unique_u64(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq);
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
bool build_sharded_net_slots(cudaStream_t st, int nnets, const uint32_t* d_net_size_sharded,
                             int* out_S, ScratchBuf<int64_t>* out_slot_ptr,
                             ScratchBuf<int>* out_sh_ids);

}  // namespace detail
}  // namespace gpu

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {
namespace detail {

constexpr int kBlockSize = 256;
constexpr uint64_t kInvalidKey = 0xffffffffffffffffULL;

// Self-documenting helpers for 64-bit packed (hi32, lo32) sort/dedup keys.
__host__ __device__ __forceinline__ uint64_t pack_u64_pair(uint32_t hi, uint32_t lo) {
  return ((uint64_t)hi << 32) | (uint64_t)lo;
}
__host__ __device__ __forceinline__ uint32_t unpack_u64_hi(uint64_t kv) {
  return (uint32_t)(kv >> 32);
}
__host__ __device__ __forceinline__ uint32_t unpack_u64_lo(uint64_t kv) {
  return (uint32_t)(kv & 0xffffffffULL);
}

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
    size_t req_bytes = n * sizeof(T);
    if (cudaMallocAsync(&ptr, req_bytes, st) != cudaSuccess) {
      (void)cudaGetLastError();
      trim_all_gpu_pools();
      if (cudaMallocAsync(&ptr, req_bytes, st) != cudaSuccess) {
        size_t f_b = 0, t_b = 0;
        (void)cudaGetLastError();
        cudaMemGetInfo(&f_b, &t_b);
        std::fprintf(stderr,
                     "[gpu ScratchBuf OOM] cudaMallocAsync(%.1f MiB) failed, free=%.1f/%.1f MiB\n",
                     (double)req_bytes / 1048576.0, (double)f_b / 1048576.0,
                     (double)t_b / 1048576.0);
        ptr = nullptr;
        return false;
      }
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

__device__ __forceinline__ uint64_t dev_mix64_u64(uint64_t v, uint64_t seed) {
  uint64_t x = v ^ (seed + 0x9e3779b97f4a7c15ull);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t dev_mix64(int v, uint64_t seed) {
  return dev_mix64_u64((uint64_t)(uint32_t)v, seed);
}

// Opt in to extended dynamic shared memory above 48 KiB when needed (returns false if hardware cap exceeded).
inline bool ensure_dyn_smem(const void* kernel, size_t bytes) {
  if (bytes <= 49152) return true;
  int dev = 0;
  int max_optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
          cudaSuccess ||
      bytes > (size_t)max_optin) {
    return false;
  }
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) ==
         cudaSuccess;
}

// Fetch this rank's vertex range [v_lo, v_hi) and local count from device `v0` array.
inline bool fetch_v_range(cudaStream_t st, const DevBuf<int>& v0, int rank, int* v_lo, int* v_hi, int* loc) {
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

// Vertex range from the host-cached [v_lo, v_hi) on DeviceDistGraph.
inline bool graph_v_range(cudaStream_t st, const DeviceDistGraph& g, int rank, int* v_lo, int* v_hi, int* loc) {
  if (g.has_v_range && rank == g.rank) {
    if (v_lo) *v_lo = g.v_lo;
    if (v_hi) *v_hi = g.v_hi;
    if (loc) *loc = g.loc;
    return true;
  }
  return fetch_v_range(st, g.v0, rank, v_lo, v_hi, loc);
}

// Shared CUB / array utilities defined in device_util.cu
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int64_t n,
                            DevBuf<int64_t>* out_ptr, int64_t* total_out);
bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int64_t n,
                            ScratchBuf<int64_t>* out_ptr, int64_t* total_out);
bool cub_sort_unique_i32(cudaStream_t st, int64_t count, const int* d_keys,
                         ScratchBuf<int>* d_uniq, int64_t* out_nuniq,
                         bool trim_negative = false);
bool cub_sort_unique_i32(cudaStream_t st, ScratchBuf<int>* d_keys_io,
                         ScratchBuf<int>* d_uniq, int64_t* out_nuniq,
                         bool trim_negative = false);
bool cub_sort_unique_u64(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                         bool trim_invalid = false);
bool cub_sort_unique_u64(cudaStream_t st, ScratchBuf<uint64_t>* d_keys_io,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                         bool trim_invalid = false);
int sort_end_bit_hi32(int64_t hi_count);
bool cub_sort_unique_u64_endbit(cudaStream_t st, ScratchBuf<uint64_t>* d_keys_io,
                                ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                                bool trim_invalid, int end_bit);
bool cub_sort_u64_endbit(cudaStream_t st, int64_t count, const uint64_t* d_keys_in,
                         ScratchBuf<uint64_t>* d_keys_out, int end_bit = 64);
inline int sort_end_bit_hi32(int max_hi_exclusive) {
  if (max_hi_exclusive <= 1) return 32;
  uint32_t v = (uint32_t)(max_hi_exclusive - 1);
  int bits = 0;
  while (v > 0u) {
    ++bits;
    v >>= 1;
  }
  return 32 + bits;
}
bool extract_u64_lo32(cudaStream_t st, int64_t n, const uint64_t* d_in, int* d_out);
bool cub_sort_pairs_u64_i32(cudaStream_t st, int n, const uint64_t* d_keys_in,
                            ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                            ScratchBuf<int>* d_vals_out);
bool cub_sort_pairs_u64_i32_endbit(cudaStream_t st, int n, const uint64_t* d_keys_in,
                                   ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                                   ScratchBuf<int>* d_vals_out, int end_bit);
bool cub_sort_pairs_u64_i32_endbit(cudaStream_t st, int n, ScratchBuf<uint64_t>* d_keys_io,
                                   ScratchBuf<int>* d_vals_io, int end_bit);
bool fill_iota_i32(cudaStream_t st, int n, int offset, DevBuf<int>* out);
bool fill_const_i32(cudaStream_t st, int n, int val, int* d_out);
bool i32_to_i64_arr(cudaStream_t st, int n, const int* d_in, int64_t* d_out);
bool shift_i64_arr(cudaStream_t st, int n, int64_t base, const int64_t* d_in, int64_t* d_out);
bool gather_i32(cudaStream_t st, int n, const int* d_idx, const int* d_src, int* d_dst);
bool scatter_i32(cudaStream_t st, int n, const int* d_idx, const int* d_src, int* d_dst);
bool lookup_sorted_i32(cudaStream_t st, int64_t count, int n_table, const int* d_table,
                       const int* d_keys, int* d_out_idx);
bool count_hi32_and_extract_lo32(cudaStream_t st, int64_t n, int nranks, const uint64_t* d_pairs,
                                 std::vector<int64_t>* out_cnt, int* d_out_lo);
bool order_by_owner_i32(cudaStream_t st, int n, int nranks, const int* d_owner,
                        ScratchBuf<int>* d_order, std::vector<int64_t>* out_cnt);
bool pack_subset_pins(cudaStream_t st, int64_t tot_out_pins, int n_keep, const int* d_src_idx,
                      const int64_t* d_old_ptr, const int* d_old_data, const int64_t* d_new_ptr,
                      int* d_out_data);
bool compute_rank_pin_counts(cudaStream_t st, int nranks, int rank,
                             const std::vector<int>& rank_net_cnt,
                             const std::vector<int>& ship_net_disp, const int64_t* d_ship_off,
                             std::vector<int64_t>* send_pin_cnt);
bool extract_unique_remote_gids(cudaStream_t st, int n, int v_lo, int v_hi, const int* d_pins_a,
                                int64_t n_pins_a, ScratchBuf<int>* out_uniq, int* out_n,
                                const int* d_pins_b = nullptr, int64_t n_pins_b = 0);
bool compress_net_weights_gpu(const DeviceComm& dc, DeviceDistGraph* g);
bool extract_hub_runs_from_keys(cudaStream_t st, int64_t n_uniq, const uint64_t* d_uniq,
                                DevBuf<int>* out_ids, DevBuf<int64_t>* out_ptr,
                                DevBuf<int>* out_data);
// Exact O(1)-per-element run bounds for sorted uint64_t arrays grouped by hi32.
// Produces is_start[n] (0/1), start_slot[n+1] (exclusive scan), run_end[n_runs], and n_runs.
bool build_u64_hi32_run_bounds(cudaStream_t st, int64_t n, const uint64_t* d_keys,
                               ScratchBuf<int>* out_is_start, ScratchBuf<int64_t>* out_start_slot,
                               ScratchBuf<int64_t>* out_run_end, int64_t* out_n_runs);
// Per-run inclusive prefix sum of int64_t values keyed by uint32_t run IDs.
bool cub_inclusive_sum_by_key_u32_i64(cudaStream_t st, int64_t n, const uint32_t* d_keys,
                                      const int64_t* d_vals, int64_t* d_out);

// Shared CUDA device / CTA primitives shared across contraction/net-plan modules
__device__ __forceinline__ int dev_lower_bound_i32(const int* __restrict__ arr, int n, int key) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

struct SortedI32Buckets {
  ScratchBuf<int> d_bkt;
  int bkt_num = 0;
  int shift = 0;
  const int* ptr() const { return (bkt_num > 0) ? d_bkt.ptr : nullptr; }
};

bool build_sorted_i32_buckets(cudaStream_t st, int n_arr, int key_upper_excl,
                              const int* d_arr, SortedI32Buckets* out);

__device__ __forceinline__ int dev_lower_bound_i32_bkt(const int* __restrict__ arr, int n, int key,
                                                       const int* __restrict__ bkt, int bkt_num,
                                                       int shift) {
  int lo = 0, hi = n;
  if (bkt && key >= 0) {
    int b = (int)((uint32_t)key >> shift);
    if (b < bkt_num) {
      lo = bkt[b];
      hi = bkt[b + 1];
    }
  }
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

__device__ __forceinline__ int dev_vtx_to_ext_bkt(int v, int v_lo, int v_hi, int loc,
                                                  const int* __restrict__ ghost_gid, int n_ghost,
                                                  const int* __restrict__ bkt, int bkt_num,
                                                  int shift) {
  if (v >= v_lo && v < v_hi) return v - v_lo;
  if (n_ghost <= 0 || !ghost_gid) return -1;
  int pos = dev_lower_bound_i32_bkt(ghost_gid, n_ghost, v, bkt, bkt_num, shift);
  return (pos < n_ghost && ghost_gid[pos] == v) ? (loc + pos) : -1;
}

template <typename T>
__device__ __forceinline__ T dev_lookup_attr_bkt(int v, int v_lo, int v_hi,
                                                 const T* __restrict__ loc_arr,
                                                 const int* __restrict__ rem_gid,
                                                 const T* __restrict__ rem_arr, int n_rem,
                                                 const int* __restrict__ bkt, int bkt_num,
                                                 int shift, T def_val) {
  if (v >= v_lo && v < v_hi) return loc_arr[v - v_lo];
  if (n_rem <= 0 || !rem_gid) return def_val;
  int pos = dev_lower_bound_i32_bkt(rem_gid, n_rem, v, bkt, bkt_num, shift);
  return (pos < n_rem && rem_gid[pos] == v) ? rem_arr[pos] : def_val;
}

__device__ __forceinline__ int dev_lookup_u64_hi32(const uint64_t* __restrict__ pairs, int n,
                                                   uint32_t key_hi, int fallback) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if ((uint32_t)(pairs[mid] >> 32) < key_hi)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo < n && (uint32_t)(pairs[lo] >> 32) == key_hi) {
    return (int)(uint32_t)(pairs[lo] & 0xffffffffULL);
  }
  return fallback;
}

__device__ __forceinline__ int dev_find_seg_i64(const int64_t* __restrict__ disp, int nranks,
                                                  int64_t idx) {
  int lo = 0, hi = nranks;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (disp[mid] <= idx)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

__device__ __host__ __forceinline__ uint64_t dev_node_mask(int node_size, int nd,
                                                           uint64_t full_mask) {
  int shift = nd * node_size;
  if (shift >= 64) return 0ULL;
  uint64_t m = (node_size >= 64) ? ~0ULL : ((1ULL << node_size) - 1ULL);
  return (m << shift) & full_mask;
}

__device__ __host__ __forceinline__ int dev_count_nodes_mask(uint64_t h, int k, int node_size) {
  if (node_size <= 0 || k <= 0) return 0;
  uint64_t full_mask = (k >= 64) ? ~0ULL : ((1ULL << k) - 1ULL);
  int cnt = 0;
  int n_nodes = (k + node_size - 1) / node_size;
  for (int nd = 0; nd < n_nodes; ++nd) {
    if (h & dev_node_mask(node_size, nd, full_mask)) ++cnt;
  }
  return cnt;
}

__device__ __forceinline__ void dev_cta_flush_counts(int nranks, const int* sm_cnt,
                                                     int64_t* __restrict__ send_cnt,
                                                     int64_t* __restrict__ loc_cnt) {
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    if (c > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[r]), (unsigned long long)c);
    }
  }
  if (tid == 0) {
    int lc = sm_cnt[nranks];
    if (lc > 0) atomicAdd(reinterpret_cast<unsigned long long*>(loc_cnt), (unsigned long long)lc);
  }
}

__device__ __forceinline__ void dev_cta_reserve_bases(int nranks, const int* sm_cnt,
                                                      int64_t* sm_base,
                                                      int64_t* __restrict__ send_cur,
                                                      int64_t* __restrict__ loc_cur) {
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[r]),
                                              (unsigned long long)c)
                         : 0LL;
  }
  if (tid == 0) {
    int lc = sm_cnt[nranks];
    sm_base[nranks] =
        (lc > 0) ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(loc_cur),
                                      (unsigned long long)lc)
                 : 0LL;
  }
  __syncthreads();
}

}  // namespace detail
}  // namespace gpu

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cub/cub.cuh>
#include <limits>
#include <utility>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace detail {

__global__ void k_i32_to_i64_util(int n, const int* __restrict__ in, int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (int64_t)in[i];
}

__global__ void k_fill_iota_util(int n, int offset, int* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = offset + i;
}

__global__ void k_pack_subset_pins_util(int64_t tot_out_pins, int n_keep,
                                        const int* __restrict__ src_idx,
                                        const int64_t* __restrict__ old_ptr,
                                        const int* __restrict__ old_data,
                                        const int64_t* __restrict__ new_ptr,
                                        int* __restrict__ out_data) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int j = dev_block_find_seg(new_ptr, n_keep, tot_out_pins, p);
  if (j < 0) return;
  int64_t off = p - new_ptr[j];
  int orig_i = src_idx[j];
  out_data[p] = old_data[old_ptr[orig_i] + off];
}

__global__ void k_diff_rank_pin_counts(int nranks, int rank, const int* __restrict__ rank_net_cnt,
                                       const int* __restrict__ ship_net_disp,
                                       const int64_t* __restrict__ ship_off,
                                       int* __restrict__ out_pin_cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nranks) return;
  if (r == rank || rank_net_cnt[r] <= 0) {
    out_pin_cnt[r] = 0;
    return;
  }
  int s = ship_net_disp[r];
  int e = s + rank_net_cnt[r];
  out_pin_cnt[r] = (int)(ship_off[e] - ship_off[s]);
}

bool build_csr_ptr_raw(cudaStream_t st, const int* d_counts, int n, int64_t* out_ptr,
                       int64_t* total_out) {
  if (cudaMemsetAsync(out_ptr, 0, sizeof(int64_t), st) != cudaSuccess) return false;
  if (n <= 0) {
    if (total_out) *total_out = 0;
    return true;
  }

  ScratchBuf<int64_t> d_in64;
  if (!d_in64.ensure((size_t)n, st)) return false;
  k_i32_to_i64_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_counts, d_in64.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  size_t tmp_bytes = 0;
  if (cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, d_in64.ptr, out_ptr + 1, n, st) !=
      cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, tmp_bytes), st)) return false;
  if (cub::DeviceScan::InclusiveSum(d_tmp.ptr, tmp_bytes, d_in64.ptr, out_ptr + 1, n, st) !=
      cudaSuccess) {
    return false;
  }
  if (total_out) {
    int64_t tot = 0;
    if (cudaMemcpyAsync(&tot, out_ptr + n, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    *total_out = tot;
  }
  return true;
}

bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n, DevBuf<int64_t>* out_ptr,
                            int64_t* total_out) {
  if (!out_ptr->ensure((size_t)n + 1)) return false;
  return build_csr_ptr_raw(st, d_counts, n, out_ptr->ptr, total_out);
}

bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int n,
                            ScratchBuf<int64_t>* out_ptr, int64_t* total_out) {
  if (!out_ptr->ensure((size_t)n + 1, st)) return false;
  return build_csr_ptr_raw(st, d_counts, n, out_ptr->ptr, total_out);
}

bool cub_sort_unique_i32(cudaStream_t st, int64_t count, const int* d_keys,
                         ScratchBuf<int>* d_uniq, int64_t* out_nuniq, bool trim_negative) {
  if (count <= 0) {
    d_uniq->reset();
    *out_nuniq = 0;
    return true;
  }
  if (count > std::numeric_limits<int>::max()) return false;
  int n = (int)count;

  ScratchBuf<int> d_sorted;
  ScratchBuf<int> d_nuniq;
  if (!d_sorted.ensure((size_t)n, st) || !d_uniq->ensure((size_t)n, st) || !d_nuniq.ensure(1, st)) {
    return false;
  }
  size_t b_sort = 0, b_uniq = 0;
  if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_keys, d_sorted.ptr, n, 0, 32, st) !=
          cudaSuccess ||
      cub::DeviceSelect::Unique(nullptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n, st) !=
          cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, std::max(b_sort, b_uniq)), st)) return false;
  if (cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_keys, d_sorted.ptr, n, 0, 32, st) !=
          cudaSuccess ||
      cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n, st) !=
          cudaSuccess) {
    return false;
  }
  int n_uniq = 0;
  if (cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (trim_negative && n_uniq > 0) {
    int first = 0;
    if (cudaMemcpyAsync(&first, d_uniq->ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (first < 0) {
      // Shift non-negative suffix to front (rare; normally inputs are non-negative)
      std::vector<int> h_u((size_t)n_uniq);
      if (cudaMemcpyAsync(h_u.data(), d_uniq->ptr, (size_t)n_uniq * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      size_t skip = 0;
      while (skip < h_u.size() && h_u[skip] < 0) ++skip;
      n_uniq = (int)(h_u.size() - skip);
      if (n_uniq > 0 && cudaMemcpyAsync(d_uniq->ptr, h_u.data() + skip, (size_t)n_uniq * sizeof(int),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
      }
    }
  }
  d_uniq->len = (size_t)n_uniq;
  *out_nuniq = (int64_t)n_uniq;
  return true;
}

bool cub_sort_unique_u64(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq, bool trim_invalid) {
  if (count <= 0) {
    d_uniq->reset();
    *out_nuniq = 0;
    return true;
  }
  if (count > std::numeric_limits<int>::max()) return false;
  int n = (int)count;

  ScratchBuf<uint64_t> d_sorted;
  ScratchBuf<int> d_nuniq;
  if (!d_sorted.ensure((size_t)n, st) || !d_uniq->ensure((size_t)n, st) || !d_nuniq.ensure(1, st)) {
    return false;
  }
  size_t b_sort = 0, b_uniq = 0;
  if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_keys, d_sorted.ptr, n, 0, 64, st) !=
          cudaSuccess ||
      cub::DeviceSelect::Unique(nullptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n, st) !=
          cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, std::max(b_sort, b_uniq)), st)) return false;
  if (cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_keys, d_sorted.ptr, n, 0, 64, st) !=
          cudaSuccess ||
      cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n, st) !=
          cudaSuccess) {
    return false;
  }
  int n_uniq = 0;
  if (cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (trim_invalid && n_uniq > 0) {
    uint64_t last = 0;
    if (cudaMemcpyAsync(&last, d_uniq->ptr + (n_uniq - 1), sizeof(uint64_t), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (last == kInvalidKey) --n_uniq;
  }
  d_uniq->len = (size_t)n_uniq;
  *out_nuniq = (int64_t)n_uniq;
  return true;
}

bool cub_sort_pairs_u64_i32(cudaStream_t st, int n, const uint64_t* d_keys_in,
                            ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                            ScratchBuf<int>* d_vals_out) {
  if (n <= 0) {
    d_keys_out->reset();
    d_vals_out->reset();
    return true;
  }
  if (!d_keys_out->ensure((size_t)n, st) || !d_vals_out->ensure((size_t)n, st)) return false;
  size_t tmp_bytes = 0;
  if (cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_keys_in, d_keys_out->ptr, d_vals_in,
                                      d_vals_out->ptr, n, 0, 64, st) != cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, tmp_bytes), st)) return false;
  return cub::DeviceRadixSort::SortPairs(d_tmp.ptr, tmp_bytes, d_keys_in, d_keys_out->ptr,
                                         d_vals_in, d_vals_out->ptr, n, 0, 64, st) == cudaSuccess;
}

bool fill_iota_i32(cudaStream_t st, int n, int offset, DevBuf<int>* out) {
  if (!out->ensure((size_t)n)) return false;
  if (n <= 0) return true;
  k_fill_iota_util<<<grid_for(n), kBlockSize, 0, st>>>(n, offset, out->ptr);
  return cudaGetLastError() == cudaSuccess;
}

bool pack_subset_pins(cudaStream_t st, int64_t tot_out_pins, int n_keep, const int* d_src_idx,
                      const int64_t* d_old_ptr, const int* d_old_data, const int64_t* d_new_ptr,
                      int* d_out_data) {
  if (tot_out_pins <= 0 || n_keep <= 0) return true;
  k_pack_subset_pins_util<<<grid_for(tot_out_pins), kBlockSize, 0, st>>>(
      tot_out_pins, n_keep, d_src_idx, d_old_ptr, d_old_data, d_new_ptr, d_out_data);
  return cudaGetLastError() == cudaSuccess;
}

bool compute_rank_pin_counts(cudaStream_t st, int nranks, int rank,
                             const std::vector<int>& rank_net_cnt,
                             const std::vector<int>& ship_net_disp, const int64_t* d_ship_off,
                             std::vector<int>* send_pin_cnt) {
  ScratchBuf<int> d_rcnt, d_disp, d_out;
  if (!d_rcnt.upload(rank_net_cnt, st) || !d_disp.upload(ship_net_disp, st) ||
      !d_out.ensure((size_t)nranks, st)) {
    return false;
  }
  k_diff_rank_pin_counts<<<grid_for(nranks), kBlockSize, 0, st>>>(
      nranks, rank, d_rcnt.ptr, d_disp.ptr, d_ship_off, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  return d_out.download(*send_pin_cnt);
}

}  // namespace detail
}  // namespace gpu

namespace {

using namespace gpu::detail;

constexpr int64_t kMaxNetWeight = 1000000000LL;

__device__ __forceinline__ uint64_t dev_hash_pins_arr(const int* __restrict__ pins, int len) {
  uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)(uint32_t)len;
  for (int i = 0; i < len; ++i) {
    uint64_t x = (uint64_t)(uint32_t)pins[i] * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebull;
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  }
  return h ^ (h >> 31);
}

__device__ __forceinline__ int dev_majority_owner_sorted(const int* __restrict__ pins, int len,
                                                         int nranks, const int* __restrict__ v0,
                                                         uint64_t pin_hash) {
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
    if (r == cur_r)
      cur_cnt++;
    else {
      consider(cur_r, cur_cnt);
      cur_r = r;
      cur_cnt = 1;
    }
  }
  consider(cur_r, cur_cnt);
  return (best_r >= 0 && best_r < nranks) ? best_r : 0;
}

__device__ __forceinline__ bool dev_pins_equal(int a, int b, const int* __restrict__ cand_len,
                                               const uint64_t* __restrict__ cand_hash,
                                               const int64_t* __restrict__ cand_off,
                                               const int* __restrict__ cand_pins) {
  int la = cand_len[a], lb = cand_len[b];
  if (la != lb || cand_hash[a] != cand_hash[b]) return false;
  const int* pa = cand_pins + cand_off[a];
  const int* pb = cand_pins + cand_off[b];
  for (int i = 0; i < la; ++i) {
    if (pa[i] != pb[i]) return false;
  }
  return true;
}

__global__ void k_fill_const(int n, int val, int* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

__global__ void k_check_non_unit_w(int n, const int* __restrict__ w, int* __restrict__ flag) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && w[i] != 1) atomicExch(flag, 1);
}

bool compress_net_weights_gpu(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g) {
  cudaStream_t st = dc.stream;
  if (g->unit_net_w) return true;
  ScratchBuf<int> d_flag;
  if (!d_flag.ensure(1, st) || cudaMemsetAsync(d_flag.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (g->owned_w.len > 0) {
    k_check_non_unit_w<<<grid_for((int64_t)g->owned_w.len), kBlockSize, 0, st>>>(
        (int)g->owned_w.len, g->owned_w.ptr, d_flag.ptr);
  }
  if (g->hub_w.len > 0) {
    k_check_non_unit_w<<<grid_for((int64_t)g->hub_w.len), kBlockSize, 0, st>>>(
        (int)g->hub_w.len, g->hub_w.ptr, d_flag.ptr);
  }
  int non_unit = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&non_unit, d_flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  int glob_non_unit = non_unit;
  if (dc.nranks > 1 &&
      MPI_Allreduce(&non_unit, &glob_non_unit, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  if (!glob_non_unit) {
    g->unit_net_w = true;
    g->owned_w.reset();
    g->hub_w.reset();
    g->loc_net_w.reset();
    g->owned_hub_w.reset();
  }
  return true;
}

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

__global__ void k_lookup_sorted_i32(int64_t count, int n_table, const int* __restrict__ table,
                                    const int* __restrict__ keys, int* __restrict__ out_idx) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int k = keys[i];
  int pos = dev_lower_bound_i32(table, n_table, k);
  out_idx[i] = (pos < n_table && table[pos] == k) ? pos : -1;
}

__global__ void k_scatter_indexed_i32(int n, const int* __restrict__ idx,
                                      const int* __restrict__ vals, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int p = idx[i];
  if (p >= 0) dst[p] = vals[i];
}

__global__ void k_gather_indexed_i32(int n, const int* __restrict__ idx,
                                     const int* __restrict__ src, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = src[idx[i]];
}

__global__ void k_emit_owned_dst_pairs(int64_t tot_pins, int n_owned, int n, int rank, int nranks,
                                       const int* __restrict__ v0,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       uint64_t* __restrict__ out_pairs) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  if (i < 0) return;
  int v = owned_data[p];
  if (v >= 0 && v < n) {
    int dst = dev_block_owner(v, nranks, v0);
    if (dst != rank && dst >= 0 && dst < nranks) {
      out_pairs[p] = ((uint64_t)(uint32_t)dst << 32) | (uint32_t)i;
      return;
    }
  }
  out_pairs[p] = kInvalidKey;
}

__global__ void k_remap_inc_loc_net(int64_t count, int n_table, const int* __restrict__ new_table,
                                    const int* __restrict__ old_table,
                                    int* __restrict__ inc_loc_net) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int old_le = inc_loc_net[i];
  if (old_le < 0) return;
  int gid = old_table[old_le];
  int pos = dev_lower_bound_i32(new_table, n_table, gid);
  inc_loc_net[i] = (pos < n_table && new_table[pos] == gid) ? pos : -1;
}

__global__ void k_count_hi32_and_extract_lo32(int64_t n, int nranks,
                                              const uint64_t* __restrict__ pairs,
                                              int* __restrict__ rank_cnt,
                                              int* __restrict__ out_lo) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;
  if (i < n) {
    uint64_t kv = pairs[i];
    int r = (int)(uint32_t)(kv >> 32);
    out_lo[i] = (int)(uint32_t)(kv & 0xffffffffULL);
    if (r >= 0 && r < nranks) atomicAdd(&sm[r], 1);
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm[r];
    if (c > 0) atomicAdd(&rank_cnt[r], c);
  }
}

__global__ void k_emit_owner_idx_keys(int n, const int* __restrict__ owners,
                                      uint64_t* __restrict__ out_keys) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out_keys[i] = ((uint64_t)(uint32_t)owners[i] << 32) | (uint32_t)i;
}

__global__ void k_pack_hub_plan_meta(int n, const int* __restrict__ order,
                                     const int* __restrict__ hub_ids,
                                     const int* __restrict__ hub_size, bool unit_net_w,
                                     const int* __restrict__ hub_w, int* __restrict__ out_meta) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int idx = order[k];
  out_meta[k * 3 + 0] = hub_ids[idx];
  out_meta[k * 3 + 1] = hub_size[idx];
  out_meta[k * 3 + 2] = (unit_net_w || !hub_w) ? 1 : hub_w[idx];
}

__global__ void k_unpack_hub_plan_gids(int n, const int* __restrict__ meta,
                                       int* __restrict__ out_gid) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out_gid[k] = meta[k * 3 + 0];
}

__global__ void k_scatter_hub_plan_meta(int n, const int* __restrict__ meta,
                                        const int* __restrict__ slots, bool unit_net_w,
                                        int* __restrict__ owned_hub_size,
                                        int* __restrict__ owned_hub_w) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int s = slots[k];
  if (s >= 0) {
    owned_hub_size[s] = meta[k * 3 + 1];
    if (!unit_net_w && owned_hub_w) owned_hub_w[s] = meta[k * 3 + 2];
  }
}

// ---------- Shared CTA counter / slot-reservation helpers ----------

__device__ __forceinline__ void dev_cta_flush_counts(int nranks, const int* sm_cnt,
                                                     int* __restrict__ send_cnt,
                                                     int* __restrict__ loc_cnt) {
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    if (c > 0) atomicAdd(&send_cnt[r], c);
  }
  if (tid == 0) {
    int lc = sm_cnt[nranks];
    if (lc > 0) atomicAdd(loc_cnt, lc);
  }
}

__device__ __forceinline__ void dev_cta_reserve_bases(int nranks, const int* sm_cnt, int* sm_base,
                                                      int* __restrict__ send_cur,
                                                      int* __restrict__ loc_cur) {
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? atomicAdd(&send_cur[r], c) : 0;
  }
  if (tid == 0) {
    int lc = sm_cnt[nranks];
    sm_base[nranks] = (lc > 0) ? atomicAdd(loc_cur, lc) : 0;
  }
  __syncthreads();
}

// ---------- Build incidence kernels ----------

__global__ void k_inc_count_pins(int64_t tot_pins, int n, int rank, int nranks,
                                 const int* __restrict__ v0, const int* __restrict__ data,
                                 int* __restrict__ send_cnt, int* __restrict__ loc_cnt) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r <= nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  if (p < tot_pins) {
    int v = data[p];
    if (v >= 0 && v < n) {
      int dest = dev_block_owner(v, nranks, v0);
      if (dest == rank)
        atomicAdd(&sm[nranks], 1);
      else
        atomicAdd(&sm[dest], 2);
    }
  }
  __syncthreads();
  dev_cta_flush_counts(nranks, sm, send_cnt, loc_cnt);
}

__global__ void k_inc_pack_csr(int64_t tot_pins, int n_segs, int n, int rank, int nranks, int v_lo,
                               const int* __restrict__ v0, const int* __restrict__ ids,
                               const int64_t* __restrict__ ptr, const int* __restrict__ data,
                               int* __restrict__ loc_cur, uint64_t* __restrict__ loc_pairs,
                               int* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  int* sm_cnt = sm;
  int* sm_base = sm + (nranks + 1);
  for (int r = tid; r <= nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int seg = dev_block_find_seg(ptr, n_segs, tot_pins, p);
  int dest = -1, v = -1, e = -1, off = 0;
  if (seg >= 0) {
    v = data[p];
    if (v >= 0 && v < n) {
      e = ids[seg];
      dest = dev_block_owner(v, nranks, v0);
      off = (dest == rank) ? atomicAdd(&sm_cnt[nranks], 1) : atomicAdd(&sm_cnt[dest], 2);
    }
  }
  __syncthreads();
  dev_cta_reserve_bases(nranks, sm_cnt, sm_base, send_cur, loc_cur);

  if (dest == rank) {
    loc_pairs[sm_base[nranks] + off] = ((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e;
  } else if (dest >= 0) {
    int pos = sm_base[dest] + off;
    send_buf[pos] = v;
    send_buf[pos + 1] = e;
  }
}

__global__ void k_unpack_ve_pairs(int64_t n_pairs, int v_lo, int v_hi,
                                  const int* __restrict__ recv_buf,
                                  uint64_t* __restrict__ out_pairs) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  int v = recv_buf[i * 2];
  int e = recv_buf[i * 2 + 1];
  out_pairs[i] = (v >= v_lo && v < v_hi) ? (((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e)
                                         : kInvalidKey;
}

__global__ void k_extract_inc(int64_t n_uniq, int loc, const uint64_t* __restrict__ uniq_keys,
                              int* __restrict__ deg, int* __restrict__ inc_data) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_uniq) return;
  uint64_t kv = uniq_keys[i];
  uint32_t lv = (uint32_t)(kv >> 32);
  inc_data[i] = (int)(uint32_t)(kv & 0xffffffffULL);
  if ((int)lv < loc) atomicAdd(&deg[lv], 1);
}

// ---------- Remap kernels ----------

__global__ void k_remap_owned_small(int n_owned, int n, int v_lo, int v_hi, int loc,
                                    const int* __restrict__ ghost_gid, int n_ghost, int n_new,
                                    const int* __restrict__ map_ext,
                                    const int64_t* __restrict__ owned_ptr,
                                    const int* __restrict__ owned_data,
                                    int* __restrict__ out_new_len, int* __restrict__ out_tmp_pins,
                                    int* __restrict__ has_overflow) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int orig_len = (int)(e - b);
  if (orig_len > 64) {
    out_new_len[i] = -1;
    atomicExch(has_overflow, 1);
    return;
  }
  if (orig_len <= 1) {
    out_new_len[i] = 0;
    return;
  }
  int buf[64];
  int k = 0;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v >= 0 && v < n) {
      int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
      int m = (ev >= 0) ? map_ext[ev] : -1;
      if (m >= 0 && m < n_new) buf[k++] = m;
    }
  }
  if (k <= 1) {
    out_new_len[i] = 0;
    return;
  }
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
    out_new_len[i] = 0;
    return;
  }
  out_new_len[i] = u;
  for (int a = 0; a < u; ++a) out_tmp_pins[b + a] = buf[a];
}

__global__ void k_map_overflow_owned_pins(int64_t tot_pins, int n_owned, int n, int v_lo, int v_hi,
                                          int loc, const int* __restrict__ ghost_gid, int n_ghost,
                                          int n_new, const int* __restrict__ map_ext,
                                          const int64_t* __restrict__ owned_ptr,
                                          const int* __restrict__ owned_data,
                                          const int* __restrict__ new_len,
                                          uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  if (i < 0) return;
  if (new_len[i] >= 0) {
    out_keys[p] = kInvalidKey;
    return;
  }
  int v = owned_data[p];
  int m = -1;
  if (v >= 0 && v < n) {
    int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev >= 0) m = map_ext[ev];
  }
  out_keys[p] = (m >= 0 && m < n_new) ? (((uint64_t)(uint32_t)i << 32) | (uint32_t)m) : kInvalidKey;
}

__global__ void k_write_overflow_owned_runs(int64_t n_uniq, const uint64_t* __restrict__ uniq,
                                            const int64_t* __restrict__ owned_ptr,
                                            int* __restrict__ new_len,
                                            int* __restrict__ out_tmp_pins) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || uniq[pos] == kInvalidKey) return;
  uint32_t seg = (uint32_t)(uniq[pos] >> 32);
  if (pos > 0 && (uint32_t)(uniq[pos - 1] >> 32) == seg) return;
  int64_t end = pos + 1;
  while (end < n_uniq && uniq[end] != kInvalidKey && (uint32_t)(uniq[end] >> 32) == seg) ++end;
  int u = (int)(end - pos);
  if (u <= 1) {
    new_len[seg] = 0;
    return;
  }
  int64_t dst = owned_ptr[seg];
  for (int64_t k = pos; k < end; ++k) out_tmp_pins[dst + (k - pos)] = (int)(uint32_t)uniq[k];
  new_len[seg] = u;
}

__global__ void k_owned_mark_keep(int n_owned, const int* __restrict__ new_len,
                                  int* __restrict__ keep) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  keep[i] = (new_len[i] > 1) ? 1 : 0;
}

__global__ void k_compact_meta(int n_segs, const int* __restrict__ keep,
                               const int64_t* __restrict__ keep_slot_ptr,
                               const int* __restrict__ old_ids, const int* __restrict__ old_len,
                               int* __restrict__ out_ids, int* __restrict__ out_len,
                               int* __restrict__ out_src_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_segs || !keep[i]) return;
  int slot = (int)keep_slot_ptr[i];
  out_ids[slot] = old_ids[i];
  out_len[slot] = old_len[i];
  out_src_idx[slot] = i;
}

__global__ void k_map_hub_pins(int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int n_new,
                               const int* __restrict__ map_loc, const int64_t* __restrict__ hub_ptr,
                               const int* __restrict__ hub_data, uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int v = hub_data[p];
  int m = (v >= v_lo && v < v_hi) ? map_loc[v - v_lo] : -1;
  out_keys[p] =
      (m >= 0 && m < n_new) ? (((uint64_t)(uint32_t)fi << 32) | (uint32_t)m) : kInvalidKey;
}

__global__ void k_extract_hub_frag_pins(int64_t n_valid, int n_hubs,
                                        const uint64_t* __restrict__ uniq,
                                        int* __restrict__ frag_deg, int* __restrict__ out_pins) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_valid) return;
  uint64_t kv = uniq[i];
  uint32_t fi = (uint32_t)(kv >> 32);
  out_pins[i] = (int)(uint32_t)(kv & 0xffffffffULL);
  if ((int)fi < n_hubs) atomicAdd(&frag_deg[fi], 1);
}

__global__ void k_hub_asm_count(int64_t tot_pins, int n_hubs, int rank, int nranks,
                                const int64_t* __restrict__ hub_ptr,
                                const int* __restrict__ hub_owner, int* __restrict__ send_cnt,
                                int* __restrict__ loc_cnt) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r <= nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi >= 0) {
    int dest = hub_owner[fi];
    if (dest == rank)
      atomicAdd(&sm[nranks], 1);
    else if (dest >= 0 && dest < nranks)
      atomicAdd(&sm[dest], 2);
  }
  __syncthreads();
  dev_cta_flush_counts(nranks, sm, send_cnt, loc_cnt);
}

__global__ void k_hub_asm_pack(int64_t tot_pins, int n_hubs, int rank, int nranks,
                               const int* __restrict__ hub_ids, const int64_t* __restrict__ hub_ptr,
                               const int* __restrict__ hub_data, const int* __restrict__ hub_owner,
                               int* __restrict__ loc_cur, uint64_t* __restrict__ loc_keys,
                               int* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  int* sm_cnt = sm;
  int* sm_base = sm + (nranks + 1);
  for (int r = tid; r <= nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  int dest = -1, e = -1, pin = -1, off = 0;
  if (fi >= 0) {
    e = hub_ids[fi];
    pin = hub_data[p];
    dest = hub_owner[fi];
    if (dest == rank) {
      off = atomicAdd(&sm_cnt[nranks], 1);
    } else if (dest >= 0 && dest < nranks) {
      off = atomicAdd(&sm_cnt[dest], 2);
    }
  }
  __syncthreads();
  dev_cta_reserve_bases(nranks, sm_cnt, sm_base, send_cur, loc_cur);

  if (dest == rank) {
    loc_keys[sm_base[nranks] + off] = ((uint64_t)(uint32_t)e << 32) | (uint32_t)pin;
  } else if (dest >= 0 && dest < nranks) {
    int pos = sm_base[dest] + off;
    send_buf[pos] = e;
    send_buf[pos + 1] = pin;
  }
}

__global__ void k_unpack_epin_keys(int64_t n_pairs, const int* __restrict__ recv_buf,
                                   uint64_t* __restrict__ out_keys) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  out_keys[i] = ((uint64_t)(uint32_t)recv_buf[i * 2] << 32) | (uint32_t)recv_buf[i * 2 + 1];
}

__global__ void k_pack_hub_ew_pairs(int n, const int* __restrict__ order,
                                    const int* __restrict__ hub_ids, const int* __restrict__ hub_w,
                                    int64_t* __restrict__ out_ew) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int idx = order[k];
  int e = hub_ids[idx];
  int w = hub_w ? hub_w[idx] : 1;
  out_ew[k] = (int64_t)(((uint64_t)(uint32_t)e << 32) | (uint32_t)w);
}

__global__ void k_asm_classify_runs(int64_t n_uniq, int hub_cap, bool fanout,
                                    const uint64_t* __restrict__ uniq, int* __restrict__ unsh_flag,
                                    int* __restrict__ sh_flag, int* __restrict__ run_sz_arr) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq) return;
  uint32_t e = (uint32_t)(uniq[pos] >> 32);
  if (pos > 0 && (uint32_t)(uniq[pos - 1] >> 32) == e) {
    unsh_flag[pos] = 0;
    sh_flag[pos] = 0;
    return;
  }
  int64_t end = pos + 1;
  while (end < n_uniq && (uint32_t)(uniq[end] >> 32) == e) ++end;
  int sz = (int)(end - pos);
  bool shard = fanout && (sz > hub_cap);
  run_sz_arr[pos] = sz;
  unsh_flag[pos] = (!shard && sz > 1) ? 1 : 0;
  sh_flag[pos] = (shard && sz > 1) ? 1 : 0;
}

__global__ void k_emit_unsharded_meta(int64_t n_uniq, const int* __restrict__ unsh_flag,
                                      const int64_t* __restrict__ unsh_slot_ptr,
                                      const uint64_t* __restrict__ uniq,
                                      const int* __restrict__ run_sz_arr, bool unit_net_w,
                                      int n_w_pairs, const uint64_t* __restrict__ w_pairs,
                                      int* __restrict__ unsh_ids, int* __restrict__ unsh_len,
                                      int64_t* __restrict__ unsh_src_start,
                                      int* __restrict__ unsh_w) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || !unsh_flag[pos]) return;
  int slot = (int)unsh_slot_ptr[pos];
  uint32_t e = (uint32_t)(uniq[pos] >> 32);
  unsh_ids[slot] = (int)e;
  unsh_len[slot] = run_sz_arr[pos];
  unsh_src_start[slot] = pos;
  if (!unit_net_w && unsh_w) {
    unsh_w[slot] = dev_lookup_u64_hi32(w_pairs, n_w_pairs, e, 1);
  }
}

__global__ void k_pack_unsharded_pins(int64_t tot_pins, int n_unsh,
                                      const int64_t* __restrict__ unsh_ptr,
                                      const int64_t* __restrict__ src_start,
                                      const uint64_t* __restrict__ uniq,
                                      int* __restrict__ out_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int j = dev_block_find_seg(unsh_ptr, n_unsh, tot_pins, p);
  if (j < 0) return;
  int64_t off = p - unsh_ptr[j];
  out_pins[p] = (int)(uint32_t)(uniq[src_start[j] + off] & 0xffffffffULL);
}

__global__ void k_reshard_count_pins(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                     const int* __restrict__ v0_new,
                                     const int64_t* __restrict__ sh_ptr,
                                     const int64_t* __restrict__ sh_src_start,
                                     const uint64_t* __restrict__ asm_uniq,
                                     int* __restrict__ send_cnt, uint64_t* __restrict__ dst_s_pairs) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r < nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  if (s >= 0) {
    int64_t off = p - sh_ptr[s];
    int v = (int)(uint32_t)(asm_uniq[sh_src_start[s] + off] & 0xffffffffULL);
    if (v >= 0 && v < n_new) {
      int dst = dev_block_owner(v, nranks, v0_new);
      if (dst >= 0 && dst < nranks) {
        atomicAdd(&sm[dst], 2);
        dst_s_pairs[p] = ((uint64_t)(uint32_t)dst << 32) | (uint32_t)s;
      } else {
        dst_s_pairs[p] = kInvalidKey;
      }
    } else {
      dst_s_pairs[p] = kInvalidKey;
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm[r];
    if (c > 0) atomicAdd(&send_cnt[r], c);
  }
}

__global__ void k_reshard_pack_pins(int64_t tot_pins, int n_sh, int n_new, int nranks,
                                    const int* __restrict__ v0_new,
                                    const int64_t* __restrict__ sh_ptr,
                                    const int64_t* __restrict__ sh_src_start,
                                    const uint64_t* __restrict__ asm_uniq,
                                    int* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  int* sm_cnt = sm;
  int* sm_base = sm + nranks;
  for (int r = tid; r < nranks; r += blockDim.x) sm_cnt[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int s = dev_block_find_seg(sh_ptr, n_sh, tot_pins, p);
  int dst = -1, e = -1, v = -1, l_off = 0;
  if (s >= 0) {
    int64_t off = p - sh_ptr[s];
    uint64_t kv = asm_uniq[sh_src_start[s] + off];
    e = (int)(uint32_t)(kv >> 32);
    v = (int)(uint32_t)(kv & 0xffffffffULL);
    if (v >= 0 && v < n_new) {
      int d = dev_block_owner(v, nranks, v0_new);
      if (d >= 0 && d < nranks) {
        dst = d;
        l_off = atomicAdd(&sm_cnt[d], 2);
      }
    }
  }
  __syncthreads();
  for (int r = tid; r < nranks; r += blockDim.x) {
    int c = sm_cnt[r];
    sm_base[r] = (c > 0) ? atomicAdd(&send_cur[r], c) : 0;
  }
  __syncthreads();
  if (dst >= 0) {
    int pos = sm_base[dst] + l_off;
    send_buf[pos] = e;
    send_buf[pos + 1] = v;
  }
}

__global__ void k_pack_reshard_meta(int n, int rank, const int* __restrict__ s_idx,
                                    const int* __restrict__ sh_ids, const int* __restrict__ sh_sz,
                                    bool unit_net_w, const int* __restrict__ sh_w,
                                    int* __restrict__ out_meta) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int s = s_idx[k];
  out_meta[k * 4 + 0] = sh_ids[s];
  out_meta[k * 4 + 1] = sh_sz[s];
  out_meta[k * 4 + 2] = rank;
  out_meta[k * 4 + 3] = (unit_net_w || !sh_w) ? 1 : sh_w[s];
}

__global__ void k_scatter_reshard_meta(int n, int n_hubs, const int* __restrict__ hub_ids,
                                       const int* __restrict__ recv_meta, bool unit_net_w,
                                       int* __restrict__ hub_size, int* __restrict__ hub_owner,
                                       int* __restrict__ hub_w) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  int e = recv_meta[k * 4 + 0];
  int pos = dev_lower_bound_i32(hub_ids, n_hubs, e);
  if (pos < n_hubs && hub_ids[pos] == e) {
    hub_size[pos] = recv_meta[k * 4 + 1];
    hub_owner[pos] = recv_meta[k * 4 + 2];
    if (!unit_net_w && hub_w) hub_w[pos] = recv_meta[k * 4 + 3];
  }
}

__global__ void k_shift_ptr(int n, int64_t base, const int64_t* __restrict__ in,
                            int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = base + in[i];
}

// ---------- Dedup kernels ----------

__global__ void k_dedup_classify_owned(int n_owned, int nnets, int nranks, bool majority_owner,
                                       const int* __restrict__ v0,
                                       const int* __restrict__ owned_ids,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       uint64_t* __restrict__ out_hash, int* __restrict__ out_dest,
                                       int* __restrict__ out_len, int* __restrict__ rank_net_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int e = owned_ids[i];
  int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
  int len = (int)(end - b);
  if (e < 0 || e >= nnets || len <= 1) {
    out_dest[i] = -1;
    out_len[i] = 0;
    out_hash[i] = 0;
    return;
  }
  const int* pins = owned_data + b;
  uint64_t h = dev_hash_pins_arr(pins, len);
  int dest = majority_owner ? dev_majority_owner_sorted(pins, len, nranks, v0, h)
                            : (int)(h % (uint64_t)nranks);
  out_hash[i] = h;
  out_dest[i] = dest;
  out_len[i] = len;
  atomicAdd(&rank_net_cnt[dest], 1);
}

__global__ void k_dedup_fill_headers(
    int n_owned, int rank, bool unit_net_w, const int* __restrict__ owned_w,
    const uint64_t* __restrict__ hash, const int* __restrict__ dest, const int* __restrict__ len,
    int* __restrict__ kept_cur, uint64_t* __restrict__ kept_hash, int* __restrict__ kept_w,
    int* __restrict__ kept_len, int* __restrict__ kept_src, int* __restrict__ ship_cur,
    int* __restrict__ ship_meta, int* __restrict__ ship_len, int* __restrict__ ship_src) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int d = dest[i];
  if (d < 0) return;
  int w = (unit_net_w || !owned_w) ? 1 : owned_w[i];
  if (w < 1) w = 1;
  uint64_t h = hash[i];
  int l = len[i];
  if (d == rank) {
    int slot = atomicAdd(kept_cur, 1);
    kept_hash[slot] = h;
    kept_w[slot] = w;
    kept_len[slot] = l;
    kept_src[slot] = i;
  } else {
    int slot = atomicAdd(&ship_cur[d], 1);
    ship_meta[slot * 4 + 0] = (int)(uint32_t)(h & 0xffffffffu);
    ship_meta[slot * 4 + 1] = (int)(uint32_t)(h >> 32);
    ship_meta[slot * 4 + 2] = w;
    ship_meta[slot * 4 + 3] = l;
    ship_len[slot] = l;
    ship_src[slot] = i;
  }
}

__global__ void k_unpack_recv_meta(int n_recv, const int* __restrict__ recv_meta,
                                   uint64_t* __restrict__ out_hash, int64_t* __restrict__ out_w,
                                   int* __restrict__ out_len) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_recv) return;
  uint32_t lo = (uint32_t)recv_meta[i * 4 + 0];
  uint32_t hi = (uint32_t)recv_meta[i * 4 + 1];
  int w = recv_meta[i * 4 + 2];
  out_hash[i] = ((uint64_t)hi << 32) | lo;
  out_w[i] = (int64_t)(w > 1 ? w : 1);
  out_len[i] = recv_meta[i * 4 + 3];
}

__global__ void k_make_dedup_sort_keys(int n_cand, const int* __restrict__ cand_len,
                                       const uint64_t* __restrict__ cand_hash,
                                       uint64_t* __restrict__ sort_keys,
                                       int* __restrict__ cand_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_cand) return;
  int l = cand_len[i];
  uint64_t lbits = (uint64_t)(l > 65535 ? 65535 : l);
  uint64_t h = cand_hash[i];
  uint64_t hmix = (h ^ (h >> 16)) & 0xffffffffffffULL;
  sort_keys[i] = (lbits << 48) | hmix;
  cand_idx[i] = i;
}

__global__ void k_dedup_count_runs(int n_cand, const uint64_t* __restrict__ sorted_keys,
                                   const int* __restrict__ sorted_idx,
                                   const int* __restrict__ cand_len,
                                   const uint64_t* __restrict__ cand_hash,
                                   const int64_t* __restrict__ cand_off,
                                   const int* __restrict__ cand_pins, int* __restrict__ run_end,
                                   int* __restrict__ distinct_cnt) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_cand) return;
  if (pos > 0 && sorted_keys[pos] == sorted_keys[pos - 1]) {
    distinct_cnt[pos] = 0;
    return;
  }
  int end = pos + 1;
  uint64_t key = sorted_keys[pos];
  while (end < n_cand && sorted_keys[end] == key) ++end;
  run_end[pos] = end;
  if (end == pos + 1) {
    distinct_cnt[pos] = 1;
    return;
  }
  int distinct = 0;
  for (int k = pos; k < end; ++k) {
    int ck = sorted_idx[k];
    bool seen = false;
    for (int p = pos; p < k; ++p) {
      if (dev_pins_equal(sorted_idx[p], ck, cand_len, cand_hash, cand_off, cand_pins)) {
        seen = true;
        break;
      }
    }
    if (!seen) ++distinct;
  }
  distinct_cnt[pos] = distinct;
}

__global__ void k_dedup_emit_reps(
    int n_cand, const uint64_t* __restrict__ sorted_keys, const int* __restrict__ sorted_idx,
    const int* __restrict__ run_end, const int64_t* __restrict__ out_slot_ptr,
    const int* __restrict__ cand_len, const uint64_t* __restrict__ cand_hash,
    const int64_t* __restrict__ cand_w, const int64_t* __restrict__ cand_off,
    const int* __restrict__ cand_pins, int* __restrict__ out_w, int* __restrict__ out_len,
    int* __restrict__ out_rep_idx) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_cand) return;
  if (pos > 0 && sorted_keys[pos] == sorted_keys[pos - 1]) return;
  int out_pos = (int)out_slot_ptr[pos];
  int end = run_end[pos];
  if (end == pos + 1) {
    int c = sorted_idx[pos];
    int64_t w = cand_w[c];
    if (w > kMaxNetWeight) w = kMaxNetWeight;
    out_w[out_pos] = (int)w;
    out_len[out_pos] = cand_len[c];
    out_rep_idx[out_pos] = c;
    return;
  }
  for (int k = pos; k < end; ++k) {
    int ck = sorted_idx[k];
    bool seen = false;
    for (int p = pos; p < k; ++p) {
      if (dev_pins_equal(sorted_idx[p], ck, cand_len, cand_hash, cand_off, cand_pins)) {
        seen = true;
        break;
      }
    }
    if (seen) continue;
    int64_t sum_w = cand_w[ck];
    if (sum_w > kMaxNetWeight) sum_w = kMaxNetWeight;
    for (int t = k + 1; t < end; ++t) {
      if (dev_pins_equal(ck, sorted_idx[t], cand_len, cand_hash, cand_off, cand_pins)) {
        sum_w += cand_w[sorted_idx[t]];
        if (sum_w > kMaxNetWeight) sum_w = kMaxNetWeight;
      }
    }
    out_w[out_pos] = (int)sum_w;
    out_len[out_pos] = cand_len[ck];
    out_rep_idx[out_pos] = ck;
    ++out_pos;
  }
}

__global__ void k_map_hub_new_ids(int n_recv, int n_my_hubs, int id_base,
                                  const int* __restrict__ my_hubs, const int* __restrict__ recv_ids,
                                  int* __restrict__ out_new_ids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_recv) return;
  int e = recv_ids[i];
  int pos = dev_lower_bound_i32(my_hubs, n_my_hubs, e);
  out_new_ids[i] = (pos < n_my_hubs && my_hubs[pos] == e) ? (id_base + pos) : -1;
}

__global__ void k_rep_lookup_hub_w(int n_hub_nets, int n_w_pairs,
                                   const int* __restrict__ hub_ids,
                                   const uint64_t* __restrict__ w_pairs,
                                   int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hub_nets) return;
  out_w[i] = dev_lookup_u64_hi32(w_pairs, n_w_pairs, (uint32_t)hub_ids[i], 1);
}

// ---------- Replicate coarsest graph kernels ----------

__global__ void k_ptr_to_len_i32(int n_segs, const int64_t* __restrict__ ptr,
                                 int* __restrict__ out_len) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_segs) out_len[i] = (int)(ptr[i + 1] - ptr[i]);
}

__global__ void k_emit_hub_epin_keys(int64_t tot_hp, int n_hubs, int nnets, int n,
                                     const int* __restrict__ hub_ids,
                                     const int64_t* __restrict__ hub_ptr,
                                     const int* __restrict__ hub_data,
                                     int64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_hp, p);
  if (fi < 0) return;
  int e = hub_ids[fi];
  int v = hub_data[p];
  uint64_t kv = (e >= 0 && e < nnets && v >= 0 && v < n)
                    ? (((uint64_t)(uint32_t)e << 32) | (uint32_t)v)
                    : kInvalidKey;
  out_keys[p] = (int64_t)kv;
}

__global__ void k_rep_mark_hub_runs(int64_t n_uniq, const uint64_t* __restrict__ uniq,
                                    int* __restrict__ run_flag, int* __restrict__ run_sz) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq) return;
  uint32_t e = (uint32_t)(uniq[pos] >> 32);
  if (pos > 0 && (uint32_t)(uniq[pos - 1] >> 32) == e) {
    run_flag[pos] = 0;
    return;
  }
  int64_t end = pos + 1;
  while (end < n_uniq && (uint32_t)(uniq[end] >> 32) == e) ++end;
  run_flag[pos] = 1;
  run_sz[pos] = (int)(end - pos);
}

__global__ void k_rep_emit_hub_meta(int64_t n_uniq, const int* __restrict__ run_flag,
                                    const int64_t* __restrict__ slot_ptr,
                                    const uint64_t* __restrict__ uniq,
                                    const int* __restrict__ run_sz, int* __restrict__ out_ids,
                                    int* __restrict__ out_len) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || !run_flag[pos]) return;
  int slot = (int)slot_ptr[pos];
  out_ids[slot] = (int)(uint32_t)(uniq[pos] >> 32);
  out_len[slot] = run_sz[pos];
}

__global__ void k_extract_low32(int64_t n, const uint64_t* __restrict__ uniq,
                                int* __restrict__ out_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p < n) out_pins[p] = (int)(uint32_t)(uniq[p] & 0xffffffffULL);
}

// ---------- Sparse Vertex Halo & Dynamic GID Gather Kernels ----------

__global__ void k_count_remote_pins(int64_t n_pins, int n, int v_lo, int v_hi,
                                    const int* __restrict__ pins, int* __restrict__ out_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  bool rem = false;
  if (p < n_pins) {
    int v = pins[p];
    rem = (v >= 0 && v < n && (v < v_lo || v >= v_hi));
  }
  int wcnt = __popc(__ballot_sync(0xffffffffu, rem));
  __shared__ int sm[kBlockSize / 32];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = wcnt;
  __syncthreads();
  if (tid < 32) {
    int nw = blockDim.x >> 5;
    int s = (tid < nw) ? sm[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (tid == 0 && s > 0) atomicAdd(out_cnt, s);
  }
}

__global__ void k_pack_remote_pins(int64_t n_pins, int n, int v_lo, int v_hi,
                                   const int* __restrict__ pins, int* __restrict__ cur,
                                   int* __restrict__ out_rem) {
  __shared__ int sm_cnt;
  __shared__ int sm_base;
  if (threadIdx.x == 0) sm_cnt = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int v = -1;
  int lpos = -1;
  if (p < n_pins) {
    int tv = pins[p];
    if (tv >= 0 && tv < n && (tv < v_lo || tv >= v_hi)) {
      v = tv;
      lpos = atomicAdd(&sm_cnt, 1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) sm_base = (sm_cnt > 0) ? atomicAdd(cur, sm_cnt) : 0;
  __syncthreads();
  if (lpos >= 0) out_rem[sm_base + lpos] = v;
}

__global__ void k_sorted_gid_rank_counts(int nranks, int n_gids, const int* __restrict__ v0,
                                         const int* __restrict__ sorted_gids,
                                         int* __restrict__ out_cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nranks) return;
  int lo_v = v0[r];
  int hi_v = v0[r + 1];
  if (lo_v >= hi_v || n_gids <= 0) {
    out_cnt[r] = 0;
    return;
  }
  int a = dev_lower_bound_i32(sorted_gids, n_gids, lo_v);
  int b = dev_lower_bound_i32(sorted_gids, n_gids, hi_v);
  out_cnt[r] = (b > a) ? (b - a) : 0;
}

__global__ void k_gid_to_loc_idx(int n_req, int v_lo, int v_hi, const int* __restrict__ req_gids,
                                 int* __restrict__ out_loc_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_req) return;
  int g = req_gids[i];
  out_loc_idx[i] = (g >= v_lo && g < v_hi) ? (g - v_lo) : -1;
}

template <typename T>
__global__ void k_gather_typed(int n, const int* __restrict__ idx, const T* __restrict__ src,
                               T* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  dst[i] = (li >= 0) ? src[li] : T(0);
}

__global__ void k_gather_u32_as_i32(int n, const int* __restrict__ idx,
                                    const uint32_t* __restrict__ src, int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  dst[i] = (li >= 0) ? (int)src[li] : 0;
}

__global__ void k_scatter_or_u32_from_i32(int n, const int* __restrict__ idx,
                                          const int* __restrict__ src, uint32_t* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int li = idx[i];
  uint32_t val = (uint32_t)src[i];
  if (li >= 0 && val != 0u) atomicOr(&dst[li], val);
}

template <typename T>
__global__ void k_reply_by_gid(int n_req, int v_lo, int v_hi, const int* __restrict__ req_gids,
                               const T* __restrict__ target_loc, T default_val,
                               T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_req) return;
  int g = req_gids[i];
  out_vals[i] = (g >= v_lo && g < v_hi) ? target_loc[g - v_lo] : default_val;
}

template <typename T>
__global__ void k_gather_by_gid_local(int n_q, int target_v_lo, int target_v_hi,
                                      const T* __restrict__ target_loc,
                                      const int* __restrict__ query_gid, T default_val,
                                      T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_q) return;
  int q = query_gid[i];
  out_vals[i] = (q >= target_v_lo && q < target_v_hi) ? target_loc[q - target_v_lo] : default_val;
}

template <typename T>
__global__ void k_gather_by_gid_ext(int n_q, int target_n, int target_v_lo, int target_v_hi,
                                    const T* __restrict__ target_loc,
                                    const int* __restrict__ rem_gid, const T* __restrict__ rem_vals,
                                    int n_rem, const int* __restrict__ query_gid, T default_val,
                                    T* __restrict__ out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_q) return;
  int q = query_gid[i];
  if (q >= target_v_lo && q < target_v_hi) {
    out_vals[i] = target_loc[q - target_v_lo];
    return;
  }
  if (q >= 0 && q < target_n && n_rem > 0 && rem_gid) {
    int pos = dev_lower_bound_i32(rem_gid, n_rem, q);
    if (pos < n_rem && rem_gid[pos] == q) {
      out_vals[i] = rem_vals[pos];
      return;
    }
  }
  out_vals[i] = default_val;
}

template <typename T>
bool gather_by_gid_impl(const gpu::DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                        int target_loc, const gpu::DevBuf<int>& d_target_v0,
                        const gpu::DevBuf<T>& d_target_loc, const int* d_query_gid, int n_queries,
                        T default_val, T* d_out_vals) {
  if (target_loc > 0 && d_target_loc.len < (size_t)target_loc) return false;
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (n_queries > 0) {
      k_gather_by_gid_local<T><<<grid_for(n_queries), kBlockSize, 0, st>>>(
          n_queries, target_v_lo, target_v_hi, d_target_loc.ptr, d_query_gid, default_val,
          d_out_vals);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  // Extract unique remote query GIDs (symmetric collective even when n_queries == 0)
  int n_rem_raw = 0;
  if (n_queries > 0 && target_n > 0) {
    ScratchBuf<int> d_cnt;
    if (!d_cnt.ensure(1, st) || cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_count_remote_pins<<<grid_for(n_queries), kBlockSize, 0, st>>>(
        (int64_t)n_queries, target_n, target_v_lo, target_v_hi, d_query_gid, d_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n_rem_raw, d_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  ScratchBuf<int> d_uniq_q;
  int n_uq = 0;
  std::vector<int64_t> req_sc((size_t)dc.nranks, 0), req_rc;
  if (n_rem_raw > 0) {
    ScratchBuf<int> d_rem_raw, d_cur;
    if (!d_rem_raw.ensure((size_t)n_rem_raw, st) || !d_cur.ensure(1, st) ||
        cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_pack_remote_pins<<<grid_for(n_queries), kBlockSize, 0, st>>>(
        (int64_t)n_queries, target_n, target_v_lo, target_v_hi, d_query_gid, d_cur.ptr,
        d_rem_raw.ptr);
    int64_t n_uq64 = 0;
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_unique_i32(st, (int64_t)n_rem_raw, d_rem_raw.ptr, &d_uniq_q, &n_uq64)) {
      return false;
    }
    d_rem_raw.reset();
    n_uq = (int)n_uq64;
    if (n_uq > 0) {
      ScratchBuf<int> d_rcnt;
      if (!d_rcnt.ensure((size_t)dc.nranks, st)) return false;
      k_sorted_gid_rank_counts<<<grid_for(dc.nranks), kBlockSize, 0, st>>>(
          dc.nranks, n_uq, d_target_v0.ptr, d_uniq_q.ptr, d_rcnt.ptr);
      std::vector<int> h_rcnt;
      if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
      for (int r = 0; r < dc.nranks; ++r) req_sc[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
    }
  }

  // Send unique remote query GIDs (already sorted in owner-rank order!) to owners
  gpu::DevBuf<int> d_req_send(dc), d_req_recv(dc);
  if (n_uq > 0) {
    if (!d_req_send.ensure((size_t)n_uq) ||
        cudaMemcpyAsync(d_req_send.ptr, d_uniq_q.ptr, (size_t)n_uq * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!gpu::device_alltoallv(dc, d_req_send, req_sc, d_req_recv, req_rc)) return false;
  d_req_send.reset();

  // Owners look up requested values and reply via reverse alltoallv
  int n_in = (int)d_req_recv.len;
  gpu::DevBuf<T> d_rep_send(dc), d_rep_recv(dc);
  if (n_in > 0) {
    if (!d_rep_send.ensure((size_t)n_in)) return false;
    k_reply_by_gid<T><<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, target_v_lo, target_v_hi, d_req_recv.ptr, d_target_loc.ptr, default_val,
        d_rep_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_req_recv.reset();

  if (!gpu::device_alltoallv_known(dc, d_rep_send, req_rc, req_sc, d_rep_recv)) return false;
  d_rep_send.reset();

  if (n_queries > 0) {
    k_gather_by_gid_ext<T><<<grid_for(n_queries), kBlockSize, 0, st>>>(
        n_queries, target_n, target_v_lo, target_v_hi, d_target_loc.ptr, d_uniq_q.ptr,
        d_rep_recv.ptr, n_uq, d_query_gid, default_val, d_out_vals);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename T>
bool gather_sorted_unique_impl(const gpu::DeviceComm& dc, int target_n, int target_v_lo,
                               int target_v_hi, int target_loc, const gpu::DevBuf<int>& d_target_v0,
                               const gpu::DevBuf<T>& d_target_loc, const int* d_uniq_gid,
                               int n_uniq, T default_val, T* d_out_vals) {
  if (target_loc > 0 && d_target_loc.len < (size_t)target_loc) return false;
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (n_uniq > 0) {
      k_gather_by_gid_local<T><<<grid_for(n_uniq), kBlockSize, 0, st>>>(
          n_uniq, target_v_lo, target_v_hi, d_target_loc.ptr, d_uniq_gid, default_val, d_out_vals);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  std::vector<int64_t> req_sc((size_t)dc.nranks, 0), req_rc;
  gpu::DevBuf<int> d_req_send(dc), d_req_recv(dc);
  if (n_uniq > 0 && target_n > 0) {
    ScratchBuf<int> d_rcnt;
    if (!d_rcnt.ensure((size_t)dc.nranks, st)) return false;
    k_sorted_gid_rank_counts<<<grid_for(dc.nranks), kBlockSize, 0, st>>>(
        dc.nranks, n_uniq, d_target_v0.ptr, d_uniq_gid, d_rcnt.ptr);
    std::vector<int> h_rcnt;
    if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
    for (int r = 0; r < dc.nranks; ++r) req_sc[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
    if (!d_req_send.ensure((size_t)n_uniq) ||
        cudaMemcpyAsync(d_req_send.ptr, d_uniq_gid, (size_t)n_uniq * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!gpu::device_alltoallv(dc, d_req_send, req_sc, d_req_recv, req_rc)) return false;
  d_req_send.reset();

  int n_in = (int)d_req_recv.len;
  gpu::DevBuf<T> d_rep_send(dc), d_rep_recv(dc);
  if (n_in > 0) {
    if (!d_rep_send.ensure((size_t)n_in)) return false;
    k_reply_by_gid<T><<<grid_for(n_in), kBlockSize, 0, st>>>(
        n_in, target_v_lo, target_v_hi, d_req_recv.ptr, d_target_loc.ptr, default_val,
        d_rep_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_req_recv.reset();

  if (!gpu::device_alltoallv_known(dc, d_rep_send, req_rc, req_sc, d_rep_recv)) return false;
  d_rep_send.reset();

  if (n_uniq > 0 && d_rep_recv.len == (size_t)n_uniq) {
    if (cudaMemcpyAsync(d_out_vals, d_rep_recv.ptr, (size_t)n_uniq * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename T>
bool halo_pull_typed(const gpu::DeviceComm& dc, const gpu::DeviceVertexHalo& halo,
                     const gpu::DevBuf<T>& d_loc_in, gpu::DevBuf<T>* d_ext_out) {
  if (!d_ext_out || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_ext_out->ensure((size_t)(loc + ng))) return false;
  if (loc > 0 && d_loc_in.len >= (size_t)loc) {
    if (cudaMemcpyAsync(d_ext_out->ptr, d_loc_in.ptr, (size_t)loc * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  int n_send = (int)halo.send_loc_idx.len;
  gpu::DevBuf<T> d_send(dc), d_recv(dc);
  if (n_send > 0) {
    if (!d_send.ensure((size_t)n_send)) return false;
    k_gather_typed<T><<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, halo.send_loc_idx.ptr,
                                                               d_loc_in.ptr, d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_alltoallv_known(dc, d_send, halo.send_cnt, halo.recv_cnt, d_recv)) return false;
  if (ng > 0 && d_recv.len == (size_t)ng) {
    if (cudaMemcpyAsync(d_ext_out->ptr + loc, d_recv.ptr, (size_t)ng * sizeof(T),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

}  // namespace

namespace gpu {

bool device_halo_build(const DeviceComm& dc, int n, int v_lo, int v_hi, int loc,
                       const DevBuf<int>& d_v0, const int* d_pins_a, int64_t n_pins_a,
                       DeviceVertexHalo* out, const int* d_pins_b, int64_t n_pins_b) {
  if (!out) return false;
  out->reset();
  out->loc = loc;
  if (dc.nranks <= 1) {
    out->n_ghost = 0;
    out->send_cnt.assign(1, 0);
    out->recv_cnt.assign(1, 0);
    out->ready = true;
    return true;
  }

  cudaStream_t st = dc.stream;
  int n_rem_raw = 0;
  if ((n_pins_a > 0 || n_pins_b > 0) && n > 0) {
    ScratchBuf<int> d_cnt;
    if (!d_cnt.ensure(1, st) || cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (n_pins_a > 0 && d_pins_a) {
      k_count_remote_pins<<<grid_for(n_pins_a), kBlockSize, 0, st>>>(n_pins_a, n, v_lo, v_hi,
                                                                     d_pins_a, d_cnt.ptr);
    }
    if (n_pins_b > 0 && d_pins_b) {
      k_count_remote_pins<<<grid_for(n_pins_b), kBlockSize, 0, st>>>(n_pins_b, n, v_lo, v_hi,
                                                                     d_pins_b, d_cnt.ptr);
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&n_rem_raw, d_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }

  out->recv_cnt.assign((size_t)dc.nranks, 0);
  int n_ghost = 0;
  if (n_rem_raw > 0) {
    ScratchBuf<int> d_rem_raw, d_cur, d_uniq;
    if (!d_rem_raw.ensure((size_t)n_rem_raw, st) || !d_cur.ensure(1, st) ||
        cudaMemsetAsync(d_cur.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    if (n_pins_a > 0 && d_pins_a) {
      k_pack_remote_pins<<<grid_for(n_pins_a), kBlockSize, 0, st>>>(n_pins_a, n, v_lo, v_hi,
                                                                    d_pins_a, d_cur.ptr,
                                                                    d_rem_raw.ptr);
    }
    if (n_pins_b > 0 && d_pins_b) {
      k_pack_remote_pins<<<grid_for(n_pins_b), kBlockSize, 0, st>>>(n_pins_b, n, v_lo, v_hi,
                                                                    d_pins_b, d_cur.ptr,
                                                                    d_rem_raw.ptr);
    }
    int64_t n_ghost64 = 0;
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_unique_i32(st, (int64_t)n_rem_raw, d_rem_raw.ptr, &d_uniq, &n_ghost64)) {
      return false;
    }
    d_rem_raw.reset();
    n_ghost = (int)n_ghost64;
    if (n_ghost > 0) {
      if (!out->ghost_gid.ensure((size_t)n_ghost) ||
          cudaMemcpyAsync(out->ghost_gid.ptr, d_uniq.ptr, (size_t)n_ghost * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      ScratchBuf<int> d_rcnt;
      if (!d_rcnt.ensure((size_t)dc.nranks, st)) return false;
      k_sorted_gid_rank_counts<<<grid_for(dc.nranks), kBlockSize, 0, st>>>(
          dc.nranks, n_ghost, d_v0.ptr, out->ghost_gid.ptr, d_rcnt.ptr);
      std::vector<int> h_rcnt;
      if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
      for (int r = 0; r < dc.nranks; ++r) out->recv_cnt[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
    }
  }
  out->n_ghost = n_ghost;

  // Exchange sorted ghost_gid lists to their owners -> owners get send_cnt & send_loc_idx
  DevBuf<int> d_req_send(dc), d_req_recv(dc);
  if (n_ghost > 0) {
    if (!d_req_send.ensure((size_t)n_ghost) ||
        cudaMemcpyAsync(d_req_send.ptr, out->ghost_gid.ptr, (size_t)n_ghost * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!device_alltoallv(dc, d_req_send, out->recv_cnt, d_req_recv, out->send_cnt)) return false;
  d_req_send.reset();

  int n_send = (int)d_req_recv.len;
  if (n_send > 0) {
    if (!out->send_loc_idx.ensure((size_t)n_send)) return false;
    k_gid_to_loc_idx<<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, v_lo, v_hi, d_req_recv.ptr,
                                                              out->send_loc_idx.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    out->send_loc_idx.reset();
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  out->ready = true;
  return true;
}

bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int>& d_loc_in, DevBuf<int>* d_ext_out) {
  return halo_pull_typed<int>(dc, halo, d_loc_in, d_ext_out);
}

bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int64_t>& d_loc_in, DevBuf<int64_t>* d_ext_out) {
  return halo_pull_typed<int64_t>(dc, halo, d_loc_in, d_ext_out);
}

bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<uint32_t>& d_loc_in, DevBuf<uint32_t>* d_ext_out) {
  if (!d_ext_out || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_ext_out->ensure((size_t)(loc + ng))) return false;
  if (loc > 0 && d_loc_in.len >= (size_t)loc) {
    if (cudaMemcpyAsync(d_ext_out->ptr, d_loc_in.ptr, (size_t)loc * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  int n_send = (int)halo.send_loc_idx.len;
  DevBuf<int> d_send(dc), d_recv(dc);
  if (n_send > 0) {
    if (!d_send.ensure((size_t)n_send)) return false;
    k_gather_u32_as_i32<<<grid_for(n_send), kBlockSize, 0, st>>>(n_send, halo.send_loc_idx.ptr,
                                                                 d_loc_in.ptr, d_send.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!device_alltoallv_known(dc, d_send, halo.send_cnt, halo.recv_cnt, d_recv)) return false;
  if (ng > 0 && d_recv.len == (size_t)ng) {
    if (cudaMemcpyAsync(d_ext_out->ptr + loc, d_recv.ptr, (size_t)ng * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_halo_push_or(const DeviceComm& dc, const DeviceVertexHalo& halo,
                         const DevBuf<uint32_t>& d_ext_flags, DevBuf<uint32_t>* d_loc_flags) {
  if (!d_loc_flags || !halo.ready) return false;
  cudaStream_t st = dc.stream;
  int loc = halo.loc;
  int ng = halo.n_ghost;
  if (!d_loc_flags->ensure((size_t)loc)) return false;
  if (loc > 0 && d_ext_flags.len >= (size_t)loc) {
    if (cudaMemcpyAsync(d_loc_flags->ptr, d_ext_flags.ptr, (size_t)loc * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  } else if (loc > 0) {
    if (cudaMemsetAsync(d_loc_flags->ptr, 0, (size_t)loc * sizeof(uint32_t), st) != cudaSuccess) {
      return false;
    }
  }
  if (dc.nranks <= 1) return true;

  DevBuf<int> d_send(dc), d_recv(dc);
  if (ng > 0 && d_ext_flags.len >= (size_t)(loc + ng)) {
    if (!d_send.ensure((size_t)ng) ||
        cudaMemcpyAsync(d_send.ptr, d_ext_flags.ptr + loc, (size_t)ng * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!device_alltoallv_known(dc, d_send, halo.recv_cnt, halo.send_cnt, d_recv)) return false;
  int n_recv = (int)d_recv.len;
  if (n_recv > 0 && halo.send_loc_idx.len == (size_t)n_recv && loc > 0) {
    k_scatter_or_u32_from_i32<<<grid_for(n_recv), kBlockSize, 0, st>>>(
        n_recv, halo.send_loc_idx.ptr, d_recv.ptr, d_loc_flags->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_gather_by_gid(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                          int target_loc, const DevBuf<int>& d_target_v0,
                          const DevBuf<int>& d_target_loc, const int* d_query_gid, int n_queries,
                          int default_val, int* d_out_vals) {
  return gather_by_gid_impl<int>(dc, target_n, target_v_lo, target_v_hi, target_loc, d_target_v0,
                                 d_target_loc, d_query_gid, n_queries, default_val, d_out_vals);
}

bool device_gather_by_gid_i64(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                              int target_loc, const DevBuf<int>& d_target_v0,
                              const DevBuf<int64_t>& d_target_loc, const int* d_query_gid,
                              int n_queries, int64_t default_val, int64_t* d_out_vals) {
  return gather_by_gid_impl<int64_t>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                     d_target_v0, d_target_loc, d_query_gid, n_queries, default_val,
                                     d_out_vals);
}

bool device_gather_sorted_unique(const DeviceComm& dc, int target_n, int target_v_lo,
                                 int target_v_hi, int target_loc, const DevBuf<int>& d_target_v0,
                                 const DevBuf<int>& d_target_loc, const int* d_uniq_gid, int n_uniq,
                                 int default_val, int* d_out_vals) {
  return gather_sorted_unique_impl<int>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                        d_target_v0, d_target_loc, d_uniq_gid, n_uniq, default_val,
                                        d_out_vals);
}

bool device_gather_sorted_unique_i64(const DeviceComm& dc, int target_n, int target_v_lo,
                                     int target_v_hi, int target_loc,
                                     const DevBuf<int>& d_target_v0,
                                     const DevBuf<int64_t>& d_target_loc, const int* d_uniq_gid,
                                     int n_uniq, int64_t default_val, int64_t* d_out_vals) {
  return gather_sorted_unique_impl<int64_t>(dc, target_n, target_v_lo, target_v_hi, target_loc,
                                            d_target_v0, d_target_loc, d_uniq_gid, n_uniq,
                                            default_val, d_out_vals);
}

bool device_ensure_net_plans(const DeviceComm& dc, DeviceDistGraph* g) {
  if (!g) return false;
  if (g->has_net_plan && g->has_hub_plan && g->vtx_halo.ready) return true;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, g->rank, &v_lo, &v_hi, &loc)) return false;
  g->v_lo = v_lo;
  g->v_hi = v_hi;
  g->loc = loc;
  g->has_v_range = true;

  if (!g->vtx_halo.ready) {
    if (!device_halo_build(dc, g->n, v_lo, v_hi, loc, g->v0, g->owned_data.ptr,
                           (int64_t)g->owned_data.len, &g->vtx_halo)) {
      return false;
    }
  }
  if (g->has_net_plan && g->has_hub_plan) return true;

  size_t n_owned = g->owned_ids.len;
  size_t n_hubs = g->hub_ids.len;
  size_t sm_r_bytes = (size_t)std::max(1, dc.nranks) * sizeof(int);

  // Step A: Discover boundary owned nets pushed to remote ranks FIRST, so we only sort
  // (owned_ids U hub_ids U recv_remote_gids) — O(n_loc_nets), NEVER O(tot_inc_pins)!
  DevBuf<int> d_recv_gid(dc), d_recv_w(dc);
  if (dc.nranks <= 1) {
    g->net_send_cnt.assign(1, 0);
    g->net_recv_cnt.assign(1, 0);
    g->net_send_owned_idx.reset();
    g->net_recv_loc_idx.reset();
  } else {
    g->net_send_cnt.assign((size_t)dc.nranks, 0);
    int64_t tot_owned = (int64_t)g->owned_data.len;
    int64_t n_pairs = 0;
    if (n_owned > 0 && tot_owned > 0 && g->n > 0) {
      ScratchBuf<uint64_t> d_pairs, d_uniq_pairs;
      if (!d_pairs.ensure((size_t)tot_owned, st)) return false;
      k_emit_owned_dst_pairs<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
          tot_owned, (int)n_owned, g->n, dc.rank, dc.nranks, g->v0.ptr, g->owned_ptr.ptr,
          g->owned_data.ptr, d_pairs.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_unique_u64(st, tot_owned, d_pairs.ptr, &d_uniq_pairs, &n_pairs,
                               /*trim_invalid=*/true)) {
        return false;
      }
      d_pairs.reset();
      if (n_pairs > 0) {
        ScratchBuf<int> d_rcnt;
        if (!d_rcnt.ensure((size_t)dc.nranks, st) ||
            cudaMemsetAsync(d_rcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
            !g->net_send_owned_idx.ensure((size_t)n_pairs)) {
          return false;
        }
        k_count_hi32_and_extract_lo32<<<grid_for(n_pairs), kBlockSize, sm_r_bytes, st>>>(
            n_pairs, dc.nranks, d_uniq_pairs.ptr, d_rcnt.ptr, g->net_send_owned_idx.ptr);
        std::vector<int> h_rcnt;
        if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
        for (int r = 0; r < dc.nranks; ++r) g->net_send_cnt[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
      } else {
        g->net_send_owned_idx.reset();
      }
    } else {
      g->net_send_owned_idx.reset();
    }

    DevBuf<int> d_send_gid(dc);
    if (n_pairs > 0) {
      if (!d_send_gid.ensure((size_t)n_pairs)) return false;
      k_gather_indexed_i32<<<grid_for(n_pairs), kBlockSize, 0, st>>>(
          (int)n_pairs, g->net_send_owned_idx.ptr, g->owned_ids.ptr, d_send_gid.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!device_alltoallv(dc, d_send_gid, g->net_send_cnt, d_recv_gid, g->net_recv_cnt)) {
      return false;
    }
    d_send_gid.reset();

    if (!g->unit_net_w) {
      DevBuf<int> d_send_w(dc);
      std::vector<int64_t> dummy_rc;
      if (n_pairs > 0 && g->owned_w.len == n_owned) {
        if (!d_send_w.ensure((size_t)n_pairs)) return false;
        k_gather_indexed_i32<<<grid_for(n_pairs), kBlockSize, 0, st>>>(
            (int)n_pairs, g->net_send_owned_idx.ptr, g->owned_w.ptr, d_send_w.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_alltoallv(dc, d_send_w, g->net_send_cnt, d_recv_w, dummy_rc)) return false;
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  }

  // Step B: Build dense rank-local net table from owned_ids U hub_ids U d_recv_gid,
  // map inc_data -> inc_loc_net, and immediately free inc_data (eliminates 2x pin HBM!).
  size_t n_recv = d_recv_gid.len;
  size_t tot_net_refs = n_owned + n_hubs + n_recv;
  DevBuf<int> old_loc_net_gid;
  bool remap_existing_inc_loc = (g->inc_data.len == 0 && g->inc_loc_net.len > 0 &&
                                 g->loc_net_gid.len > 0);
  if (remap_existing_inc_loc) old_loc_net_gid = std::move(g->loc_net_gid);

  if (tot_net_refs == 0) {
    g->n_loc_nets = 0;
    g->loc_net_gid.reset();
    g->loc_net_w.reset();
    g->inc_data.reset();
    g->inc_loc_net.reset();
    g->owned_loc_net.reset();
    g->hub_loc_net.reset();
    g->net_recv_loc_idx.reset();
  } else {
    ScratchBuf<int> d_all_gids, d_uniq_gids;
    if (!d_all_gids.ensure(tot_net_refs, st)) return false;
    size_t off = 0;
    if (n_owned > 0) {
      if (cudaMemcpyAsync(d_all_gids.ptr + off, g->owned_ids.ptr, n_owned * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      off += n_owned;
    }
    if (n_hubs > 0) {
      if (cudaMemcpyAsync(d_all_gids.ptr + off, g->hub_ids.ptr, n_hubs * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      off += n_hubs;
    }
    if (n_recv > 0) {
      if (cudaMemcpyAsync(d_all_gids.ptr + off, d_recv_gid.ptr, n_recv * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    int64_t n_uniq64 = 0;
    if (!cub_sort_unique_i32(st, (int64_t)tot_net_refs, d_all_gids.ptr, &d_uniq_gids, &n_uniq64,
                             /*trim_negative=*/true)) {
      return false;
    }
    d_all_gids.reset();
    int n_loc = (int)n_uniq64;
    g->n_loc_nets = n_loc;
    if (n_loc > 0) {
      if (!g->loc_net_gid.ensure((size_t)n_loc) ||
          cudaMemcpyAsync(g->loc_net_gid.ptr, d_uniq_gids.ptr, (size_t)n_loc * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    } else {
      g->loc_net_gid.reset();
    }
    d_uniq_gids.reset();

    if (g->inc_data.len > 0) {
      size_t inc_len = g->inc_data.len;
      if (!g->inc_loc_net.ensure(inc_len)) return false;
      k_lookup_sorted_i32<<<grid_for((int64_t)inc_len), kBlockSize, 0, st>>>(
          (int64_t)inc_len, n_loc, g->loc_net_gid.ptr, g->inc_data.ptr, g->inc_loc_net.ptr);
      if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      g->inc_data.reset();  // Free duplicate O(pins) global-ID incidence array
    } else if (remap_existing_inc_loc) {
      k_remap_inc_loc_net<<<grid_for((int64_t)g->inc_loc_net.len), kBlockSize, 0, st>>>(
          (int64_t)g->inc_loc_net.len, n_loc, g->loc_net_gid.ptr, old_loc_net_gid.ptr,
          g->inc_loc_net.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      g->inc_loc_net.reset();
    }

    if (n_owned > 0) {
      if (!g->owned_loc_net.ensure(n_owned)) return false;
      k_lookup_sorted_i32<<<grid_for((int64_t)n_owned), kBlockSize, 0, st>>>(
          (int64_t)n_owned, n_loc, g->loc_net_gid.ptr, g->owned_ids.ptr, g->owned_loc_net.ptr);
    } else {
      g->owned_loc_net.reset();
    }
    if (n_hubs > 0) {
      if (!g->hub_loc_net.ensure(n_hubs)) return false;
      k_lookup_sorted_i32<<<grid_for((int64_t)n_hubs), kBlockSize, 0, st>>>(
          (int64_t)n_hubs, n_loc, g->loc_net_gid.ptr, g->hub_ids.ptr, g->hub_loc_net.ptr);
    } else {
      g->hub_loc_net.reset();
    }
    if (n_recv > 0 && n_loc > 0) {
      if (!g->net_recv_loc_idx.ensure(n_recv)) return false;
      k_lookup_sorted_i32<<<grid_for((int64_t)n_recv), kBlockSize, 0, st>>>(
          (int64_t)n_recv, n_loc, g->loc_net_gid.ptr, d_recv_gid.ptr, g->net_recv_loc_idx.ptr);
    } else {
      g->net_recv_loc_idx.reset();
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (!g->unit_net_w && n_loc > 0) {
      if (!g->loc_net_w.ensure((size_t)n_loc)) return false;
      k_fill_const<<<grid_for(n_loc), kBlockSize, 0, st>>>(n_loc, 1, g->loc_net_w.ptr);
      if (n_owned > 0 && g->owned_w.len == n_owned) {
        k_scatter_indexed_i32<<<grid_for((int64_t)n_owned), kBlockSize, 0, st>>>(
            (int)n_owned, g->owned_loc_net.ptr, g->owned_w.ptr, g->loc_net_w.ptr);
      }
      if (n_hubs > 0 && g->hub_w.len == n_hubs) {
        k_scatter_indexed_i32<<<grid_for((int64_t)n_hubs), kBlockSize, 0, st>>>(
            (int)n_hubs, g->hub_loc_net.ptr, g->hub_w.ptr, g->loc_net_w.ptr);
      }
      if (n_recv > 0 && d_recv_w.len == n_recv) {
        k_scatter_indexed_i32<<<grid_for((int64_t)n_recv), kBlockSize, 0, st>>>(
            (int)n_recv, g->net_recv_loc_idx.ptr, d_recv_w.ptr, g->loc_net_w.ptr);
      }
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      g->loc_net_w.reset();
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }
  d_recv_gid.reset();
  d_recv_w.reset();
  old_loc_net_gid.reset();
  g->has_net_plan = true;

  // Step C: Build sharded-hub reduction plan (only when any rank has sharded hubs)
  int loc_has_h = (n_hubs > 0) ? 1 : 0;
  int any_h = loc_has_h;
  if (dc.nranks > 1 &&
      MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  g->any_sharded_hubs = (any_h != 0);
  if (!any_h) {
    g->n_owned_hubs = 0;
    g->hub_send_cnt.assign((size_t)dc.nranks, 0);
    g->hub_recv_cnt.assign((size_t)dc.nranks, 0);
    g->hub_send_idx.reset();
    g->hub_recv_slot.reset();
    g->owned_hub_gid.reset();
    g->owned_hub_w.reset();
    g->owned_hub_size.reset();
    g->has_hub_plan = true;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  if (dc.nranks <= 1) {
    g->n_owned_hubs = (int)n_hubs;
    g->hub_send_cnt.assign(1, (int64_t)n_hubs);
    g->hub_recv_cnt.assign(1, (int64_t)n_hubs);
    if (!fill_iota_i32(st, (int)n_hubs, 0, &g->hub_send_idx) ||
        !fill_iota_i32(st, (int)n_hubs, 0, &g->hub_recv_slot) ||
        !g->owned_hub_gid.ensure(n_hubs) || !g->owned_hub_size.ensure(n_hubs)) {
      return false;
    }
    if (n_hubs > 0) {
      if (cudaMemcpyAsync(g->owned_hub_gid.ptr, g->hub_ids.ptr, n_hubs * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(g->owned_hub_size.ptr, g->hub_size.ptr, n_hubs * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (!g->unit_net_w && g->hub_w.len == n_hubs) {
        if (!g->owned_hub_w.ensure(n_hubs) ||
            cudaMemcpyAsync(g->owned_hub_w.ptr, g->hub_w.ptr, n_hubs * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      } else {
        g->owned_hub_w.reset();
      }
    }
  } else {
    g->hub_send_cnt.assign((size_t)dc.nranks, 0);
    std::vector<int64_t> meta_sc((size_t)dc.nranks, 0), meta_rc;
    DevBuf<int> d_send_meta(dc), d_recv_meta(dc);
    if (n_hubs > 0) {
      ScratchBuf<uint64_t> d_hkeys, d_hsorted;
      if (!d_hkeys.ensure(n_hubs, st)) return false;
      k_emit_owner_idx_keys<<<grid_for((int64_t)n_hubs), kBlockSize, 0, st>>>(
          (int)n_hubs, g->hub_owner.ptr, d_hkeys.ptr);
      int64_t n_u = 0;
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_unique_u64(st, (int64_t)n_hubs, d_hkeys.ptr, &d_hsorted, &n_u)) {
        return false;
      }
      d_hkeys.reset();
      ScratchBuf<int> d_rcnt;
      if (!d_rcnt.ensure((size_t)dc.nranks, st) ||
          cudaMemsetAsync(d_rcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
          !g->hub_send_idx.ensure(n_hubs) || !d_send_meta.ensure(n_hubs * 3)) {
        return false;
      }
      k_count_hi32_and_extract_lo32<<<grid_for((int64_t)n_hubs), kBlockSize, sm_r_bytes, st>>>(
          (int64_t)n_hubs, dc.nranks, d_hsorted.ptr, d_rcnt.ptr, g->hub_send_idx.ptr);
      k_pack_hub_plan_meta<<<grid_for((int64_t)n_hubs), kBlockSize, 0, st>>>(
          (int)n_hubs, g->hub_send_idx.ptr, g->hub_ids.ptr, g->hub_size.ptr, g->unit_net_w,
          g->hub_w.ptr, d_send_meta.ptr);
      std::vector<int> h_rcnt;
      if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
      for (int r = 0; r < dc.nranks; ++r) {
        g->hub_send_cnt[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
        meta_sc[(size_t)r] = (int64_t)h_rcnt[(size_t)r] * 3;
      }
    } else {
      g->hub_send_idx.reset();
    }

    if (!device_alltoallv(dc, d_send_meta, meta_sc, d_recv_meta, meta_rc)) return false;
    g->hub_recv_cnt.assign((size_t)dc.nranks, 0);
    for (int r = 0; r < dc.nranks; ++r) g->hub_recv_cnt[(size_t)r] = meta_rc[(size_t)r] / 3;

    int n_recv = (int)(d_recv_meta.len / 3);
    if (n_recv > 0) {
      ScratchBuf<int> d_rgid, d_ugid;
      if (!d_rgid.ensure((size_t)n_recv, st)) return false;
      k_unpack_hub_plan_gids<<<grid_for(n_recv), kBlockSize, 0, st>>>(n_recv, d_recv_meta.ptr,
                                                                      d_rgid.ptr);
      int64_t n_own_h64 = 0;
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_unique_i32(st, n_recv, d_rgid.ptr, &d_ugid, &n_own_h64)) {
        return false;
      }
      int n_own_h = (int)n_own_h64;
      g->n_owned_hubs = n_own_h;
      if (!g->owned_hub_gid.ensure((size_t)n_own_h) || !g->owned_hub_size.ensure((size_t)n_own_h) ||
          !g->hub_recv_slot.ensure((size_t)n_recv) ||
          cudaMemcpyAsync(g->owned_hub_gid.ptr, d_ugid.ptr, (size_t)n_own_h * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (!g->unit_net_w) {
        if (!g->owned_hub_w.ensure((size_t)n_own_h)) return false;
      } else {
        g->owned_hub_w.reset();
      }
      k_lookup_sorted_i32<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, n_own_h, g->owned_hub_gid.ptr, d_rgid.ptr, g->hub_recv_slot.ptr);
      k_scatter_hub_plan_meta<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, d_recv_meta.ptr, g->hub_recv_slot.ptr, g->unit_net_w, g->owned_hub_size.ptr,
          g->owned_hub_w.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      g->n_owned_hubs = 0;
      g->owned_hub_gid.reset();
      g->owned_hub_size.reset();
      g->owned_hub_w.reset();
      g->hub_recv_slot.reset();
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }

  g->has_hub_plan = true;
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_build_incidence(const DeviceComm& dc, DeviceDistGraph* g) {
  if (!g) return false;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, g->rank, &v_lo, &v_hi, &loc)) return false;
  g->v_lo = v_lo;
  g->v_hi = v_hi;
  g->loc = loc;
  g->has_v_range = true;

  ScratchBuf<int> d_send_cnt, d_loc_cnt;
  if (!d_send_cnt.ensure((size_t)dc.nranks, st) || !d_loc_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(d_loc_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }

  int n_owned = (int)g->owned_ids.len;
  int64_t tot_owned = (int64_t)g->owned_data.len;
  int n_hubs = (int)g->hub_ids.len;
  int64_t tot_hubs = (int64_t)g->hub_data.len;

  size_t sm_cnt_bytes = (size_t)(dc.nranks + 1) * sizeof(int);
  if (tot_owned > 0 && g->n > 0) {
    k_inc_count_pins<<<grid_for(tot_owned), kBlockSize, sm_cnt_bytes, st>>>(
        tot_owned, g->n, dc.rank, dc.nranks, g->v0.ptr, g->owned_data.ptr, d_send_cnt.ptr,
        d_loc_cnt.ptr);
  }
  if (tot_hubs > 0 && g->n > 0) {
    k_inc_count_pins<<<grid_for(tot_hubs), kBlockSize, sm_cnt_bytes, st>>>(
        tot_hubs, g->n, dc.rank, dc.nranks, g->v0.ptr, g->hub_data.ptr, d_send_cnt.ptr,
        d_loc_cnt.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  std::vector<int> send_counts((size_t)dc.nranks, 0);
  int loc_cnt = 0;
  if (cudaMemcpyAsync(send_counts.data(), d_send_cnt.ptr, (size_t)dc.nranks * sizeof(int),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(&loc_cnt, d_loc_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  std::vector<int> sdisp((size_t)dc.nranks, 0);
  int total_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = total_send;
    total_send += send_counts[(size_t)r];
  }

  ScratchBuf<int> d_send_cur, d_loc_cur;
  ScratchBuf<uint64_t> d_loc_pairs;
  DevBuf<int> d_send_buf(dc);
  if (!d_send_cur.upload(sdisp, st) || !d_loc_cur.ensure(1, st) ||
      cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
      !d_send_buf.ensure((size_t)total_send) || !d_loc_pairs.ensure((size_t)loc_cnt, st)) {
    return false;
  }

  size_t sm_pack_bytes = (size_t)(2 * dc.nranks + 2) * sizeof(int);
  if (tot_owned > 0 && n_owned > 0 && g->n > 0) {
    k_inc_pack_csr<<<grid_for(tot_owned), kBlockSize, sm_pack_bytes, st>>>(
        tot_owned, n_owned, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->owned_ids.ptr,
        g->owned_ptr.ptr, g->owned_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr,
        d_send_buf.ptr);
  }
  if (tot_hubs > 0 && n_hubs > 0 && g->n > 0) {
    k_inc_pack_csr<<<grid_for(tot_hubs), kBlockSize, sm_pack_bytes, st>>>(
        tot_hubs, n_hubs, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->hub_ids.ptr, g->hub_ptr.ptr,
        g->hub_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr, d_send_buf.ptr);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  DevBuf<int> d_recv_buf(dc);
  std::vector<int> recv_counts;
  if (!device_alltoallv(dc, d_send_buf, send_counts, d_recv_buf, recv_counts)) return false;
  d_send_buf.reset();

  int64_t rem_pairs = (int64_t)(d_recv_buf.len / 2);
  int64_t tot_pairs = (int64_t)loc_cnt + rem_pairs;
  if (tot_pairs == 0 || loc == 0) {
    std::vector<int64_t> zeros((size_t)loc + 1, 0);
    g->inc_data.reset();
    if (!g->inc_ptr.upload(zeros)) return false;
    g->has_net_plan = false;
    g->has_hub_plan = false;
    g->vtx_halo.ready = false;
    return device_ensure_net_plans(dc, g);
  }

  ScratchBuf<uint64_t> d_all_pairs, d_uniq;
  if (!d_all_pairs.ensure((size_t)tot_pairs, st)) return false;
  if (loc_cnt > 0 &&
      cudaMemcpyAsync(d_all_pairs.ptr, d_loc_pairs.ptr, (size_t)loc_cnt * sizeof(uint64_t),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  d_loc_pairs.reset();
  if (rem_pairs > 0) {
    k_unpack_ve_pairs<<<grid_for(rem_pairs), kBlockSize, 0, st>>>(
        rem_pairs, v_lo, v_hi, d_recv_buf.ptr, d_all_pairs.ptr + loc_cnt);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  d_recv_buf.reset();

  int64_t n_uniq = 0;
  if (!cub_sort_unique_u64(st, tot_pairs, d_all_pairs.ptr, &d_uniq, &n_uniq,
                           /*trim_invalid=*/true)) {
    return false;
  }
  d_all_pairs.reset();

  if (n_uniq <= 0) {
    std::vector<int64_t> zeros((size_t)loc + 1, 0);
    g->inc_data.reset();
    if (!g->inc_ptr.upload(zeros)) return false;
    g->has_net_plan = false;
    g->has_hub_plan = false;
    g->vtx_halo.ready = false;
    return device_ensure_net_plans(dc, g);
  }

  ScratchBuf<int> d_deg;
  DevBuf<int> d_inc_data;
  if (!d_deg.ensure((size_t)loc, st) || !d_inc_data.ensure((size_t)n_uniq) ||
      cudaMemsetAsync(d_deg.ptr, 0, (size_t)loc * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_extract_inc<<<grid_for(n_uniq), kBlockSize, 0, st>>>(n_uniq, loc, d_uniq.ptr, d_deg.ptr,
                                                         d_inc_data.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  d_uniq.reset();

  if (!build_csr_ptr_from_i32(st, d_deg.ptr, loc, &g->inc_ptr, nullptr)) return false;
  g->inc_data = std::move(d_inc_data);
  g->has_net_plan = false;
  g->has_hub_plan = false;
  g->vtx_halo.ready = false;
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  return device_ensure_net_plans(dc, g);
}

bool device_remap_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                        const DevBuf<int>& d_map_loc, int n_new, const DevBuf<int>& d_v0_new,
                        const DevBuf<int>& d_vw_new_loc, bool fanout, bool build_inc,
                        DeviceDistGraph* out) {
  if (!out || n_new < 0 || d_v0_new.len != (size_t)dc.nranks + 1) return false;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;
  int new_v_lo = 0, new_v_hi = 0, new_loc = 0;
  if (!fetch_v_range(st, d_v0_new, dc.rank, &new_v_lo, &new_v_hi, &new_loc)) return false;
  if (d_map_loc.len != (size_t)loc || d_vw_new_loc.len != (size_t)new_loc) return false;

  // Pull ghost map entries for remote pins appearing in g.owned_data (zero [g.n] arrays!)
  DeviceVertexHalo tmp_halo;
  const DeviceVertexHalo* halo = &g.vtx_halo;
  DevBuf<int> d_map_ext(dc);
  const int* map_ext_ptr = d_map_loc.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    if (!halo->ready) {
      if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, g.owned_data.ptr,
                             (int64_t)g.owned_data.len, &tmp_halo)) {
        return false;
      }
      halo = &tmp_halo;
    }
    if (!device_halo_pull(dc, *halo, d_map_loc, &d_map_ext)) return false;
    map_ext_ptr = d_map_ext.ptr;
    ghost_gid_ptr = halo->ghost_gid.ptr;
    n_ghost = halo->n_ghost;
  }

  DeviceDistGraph o;
  o.n = n_new;
  o.n_orig = (g.n_orig > 0) ? g.n_orig : g.n;
  o.nnets = g.nnets;
  o.rank = g.rank;
  o.nranks = g.nranks;
  o.v_lo = new_v_lo;
  o.v_hi = new_v_hi;
  o.loc = new_loc;
  o.has_v_range = true;
  o.hub_cap = g.hub_cap;
  o.tau_net = g.tau_net;
  o.unit_net_w = g.unit_net_w;
  o.has_ghosts = false;

  if (!o.v0.ensure(d_v0_new.len) || !o.vw.ensure(d_vw_new_loc.len) ||
      cudaMemcpyAsync(o.v0.ptr, d_v0_new.ptr, d_v0_new.len * sizeof(int), cudaMemcpyDeviceToDevice,
                      st) != cudaSuccess ||
      (d_vw_new_loc.len > 0 &&
       cudaMemcpyAsync(o.vw.ptr, d_vw_new_loc.ptr, d_vw_new_loc.len * sizeof(int),
                       cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  // Step 1: Remap & deduplicate owned small nets in HBM (zero [nnets] or [n] arrays)
  DevBuf<int> rem_owned_ids, rem_owned_data, rem_owned_w;
  DevBuf<int64_t> rem_owned_ptr;
  if (!rem_owned_ptr.upload(std::vector<int64_t>{0})) return false;

  int n_owned = (int)g.owned_ids.len;
  int64_t tot_owned_pins = (int64_t)g.owned_data.len;
  if (n_owned > 0 && tot_owned_pins > 0 && o.n > 0) {
    ScratchBuf<int> d_new_len, d_tmp_pins, d_has_ovf;
    if (!d_new_len.ensure((size_t)n_owned, st) || !d_tmp_pins.ensure((size_t)tot_owned_pins, st) ||
        !d_has_ovf.ensure(1, st) ||
        cudaMemsetAsync(d_has_ovf.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_remap_owned_small<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, o.n, map_ext_ptr, g.owned_ptr.ptr,
        g.owned_data.ptr, d_new_len.ptr, d_tmp_pins.ptr, d_has_ovf.ptr);
    int has_ovf = 0;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&has_ovf, d_has_ovf.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    if (has_ovf) {
      ScratchBuf<uint64_t> d_ovf_keys, d_ovf_uniq;
      if (!d_ovf_keys.ensure((size_t)tot_owned_pins, st)) return false;
      k_map_overflow_owned_pins<<<grid_for(tot_owned_pins), kBlockSize, 0, st>>>(
          tot_owned_pins, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, o.n, map_ext_ptr,
          g.owned_ptr.ptr, g.owned_data.ptr, d_new_len.ptr, d_ovf_keys.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      int64_t n_ovf_uniq = 0;
      if (!cub_sort_unique_u64(st, tot_owned_pins, d_ovf_keys.ptr, &d_ovf_uniq, &n_ovf_uniq)) {
        return false;
      }
      if (n_ovf_uniq > 0) {
        k_write_overflow_owned_runs<<<grid_for(n_ovf_uniq), kBlockSize, 0, st>>>(
            n_ovf_uniq, d_ovf_uniq.ptr, g.owned_ptr.ptr, d_new_len.ptr, d_tmp_pins.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }

    ScratchBuf<int> d_keep;
    if (!d_keep.ensure((size_t)n_owned, st)) return false;
    k_owned_mark_keep<<<grid_for(n_owned), kBlockSize, 0, st>>>(n_owned, d_new_len.ptr, d_keep.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    ScratchBuf<int64_t> keep_slot_ptr;
    int64_t n_keep64 = 0;
    if (!build_csr_ptr_from_i32(st, d_keep.ptr, n_owned, &keep_slot_ptr, &n_keep64)) return false;
    int n_keep = (int)n_keep64;
    if (n_keep > 0) {
      ScratchBuf<int> keep_len, src_idx;
      if (!rem_owned_ids.ensure((size_t)n_keep) || !keep_len.ensure((size_t)n_keep, st) ||
          !src_idx.ensure((size_t)n_keep, st)) {
        return false;
      }
      k_compact_meta<<<grid_for(n_owned), kBlockSize, 0, st>>>(
          n_owned, d_keep.ptr, keep_slot_ptr.ptr, g.owned_ids.ptr, d_new_len.ptr, rem_owned_ids.ptr,
          keep_len.ptr, src_idx.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      if (!o.unit_net_w && g.owned_w.len == (size_t)n_owned) {
        if (!rem_owned_w.ensure((size_t)n_keep)) return false;
        k_gather_indexed_i32<<<grid_for(n_keep), kBlockSize, 0, st>>>(
            n_keep, src_idx.ptr, g.owned_w.ptr, rem_owned_w.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      int64_t pack_pins = 0;
      if (!build_csr_ptr_from_i32(st, keep_len.ptr, n_keep, &rem_owned_ptr, &pack_pins)) {
        return false;
      }
      if (pack_pins > 0) {
        if (!rem_owned_data.ensure((size_t)pack_pins) ||
            !pack_subset_pins(st, pack_pins, n_keep, src_idx.ptr, g.owned_ptr.ptr, d_tmp_pins.ptr,
                              rem_owned_ptr.ptr, rem_owned_data.ptr)) {
          return false;
        }
      }
    }
  }

  // Step 2 & 3: Remap sharded hubs, assemble at hub_owner, unshard (<= hub_cap), and re-shard
  // surviving hubs strictly by coarse vertex owner (eliminating cross-rank duplicate hub pins and
  // all O(nnets) metadata arrays / collectives).
  int n_hubs = (int)g.hub_ids.len;
  int loc_has_h = (n_hubs > 0 && g.hub_data.len > 0) ? 1 : 0;
  int any_h = loc_has_h;
  if (dc.nranks > 1 &&
      MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }

  DevBuf<int> unsh_ids, unsh_data, unsh_w;
  DevBuf<int64_t> unsh_ptr;
  if (any_h) {
    ScratchBuf<int> rem_hub_ids, rem_hub_data;
    ScratchBuf<int64_t> rem_hub_ptr;
    int64_t tot_hp = (int64_t)g.hub_data.len;
    if (n_hubs > 0) {
      if (!rem_hub_ids.ensure((size_t)n_hubs, st) ||
          cudaMemcpyAsync(rem_hub_ids.ptr, g.hub_ids.ptr, (size_t)n_hubs * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (tot_hp > 0 && o.n > 0) {
        ScratchBuf<uint64_t> d_hkeys, d_huniq;
        if (!d_hkeys.ensure((size_t)tot_hp, st)) return false;
        k_map_hub_pins<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, o.n, d_map_loc.ptr, g.hub_ptr.ptr, g.hub_data.ptr,
            d_hkeys.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
        int64_t n_huniq = 0;
        if (!cub_sort_unique_u64(st, tot_hp, d_hkeys.ptr, &d_huniq, &n_huniq,
                                 /*trim_invalid=*/true)) {
          return false;
        }
        d_hkeys.reset();

        ScratchBuf<int> d_hdeg;
        if (!d_hdeg.ensure((size_t)n_hubs, st) ||
            cudaMemsetAsync(d_hdeg.ptr, 0, (size_t)n_hubs * sizeof(int), st) != cudaSuccess) {
          return false;
        }
        if (n_huniq > 0) {
          if (!rem_hub_data.ensure((size_t)n_huniq, st)) return false;
          k_extract_hub_frag_pins<<<grid_for(n_huniq), kBlockSize, 0, st>>>(
              n_huniq, n_hubs, d_huniq.ptr, d_hdeg.ptr, rem_hub_data.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!build_csr_ptr_from_i32(st, d_hdeg.ptr, n_hubs, &rem_hub_ptr, nullptr)) return false;
      } else {
        std::vector<int64_t> zeros((size_t)n_hubs + 1, 0);
        if (!rem_hub_ptr.upload(zeros, st)) return false;
      }
    }

    // Exchange (e, w) pairs to hub_owner when !unit_net_w so owners know weights of hubs they own
    ScratchBuf<uint64_t> d_own_w_pairs;
    int n_own_w_pairs = 0;
    if (!o.unit_net_w) {
      std::vector<int64_t> w_sc((size_t)dc.nranks, 0), w_rc;
      DevBuf<int64_t> d_send_ew(dc), d_recv_ew(dc);
      if (n_hubs > 0 && g.hub_owner.len == (size_t)n_hubs) {
        ScratchBuf<uint64_t> d_okeys, d_osort;
        ScratchBuf<int> d_rcnt, d_order;
        if (!d_okeys.ensure((size_t)n_hubs, st)) return false;
        k_emit_owner_idx_keys<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, g.hub_owner.ptr,
                                                                       d_okeys.ptr);
        int64_t nu = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !cub_sort_unique_u64(st, n_hubs, d_okeys.ptr, &d_osort, &nu)) {
          return false;
        }
        d_okeys.reset();
        if (!d_rcnt.ensure((size_t)dc.nranks, st) ||
            cudaMemsetAsync(d_rcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
            !d_order.ensure((size_t)n_hubs, st) || !d_send_ew.ensure((size_t)n_hubs)) {
          return false;
        }
        size_t sm_r_b = (size_t)std::max(1, dc.nranks) * sizeof(int);
        k_count_hi32_and_extract_lo32<<<grid_for(n_hubs), kBlockSize, sm_r_b, st>>>(
            n_hubs, dc.nranks, d_osort.ptr, d_rcnt.ptr, d_order.ptr);
        k_pack_hub_ew_pairs<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, d_order.ptr, g.hub_ids.ptr, g.hub_w.ptr, d_send_ew.ptr);
        std::vector<int> h_rcnt;
        if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
        for (int r = 0; r < dc.nranks; ++r) w_sc[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
      }
      if (!device_alltoallv(dc, d_send_ew, w_sc, d_recv_ew, w_rc)) return false;
      if (d_recv_ew.len > 0) {
        int64_t nu_w = 0;
        if (!cub_sort_unique_u64(st, (int64_t)d_recv_ew.len,
                                 reinterpret_cast<const uint64_t*>(d_recv_ew.ptr), &d_own_w_pairs,
                                 &nu_w)) {
          return false;
        }
        n_own_w_pairs = (int)nu_w;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }

    // Send remapped hub fragments (e, coarse_pin) to g.hub_owner[fi]
    ScratchBuf<int> d_send_cnt, d_loc_cnt;
    if (!d_send_cnt.ensure((size_t)dc.nranks, st) || !d_loc_cnt.ensure(1, st) ||
        cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
        cudaMemsetAsync(d_loc_cnt.ptr, 0, sizeof(int), st) != cudaSuccess) {
      return false;
    }
    size_t sm_cnt_bytes = (size_t)(dc.nranks + 1) * sizeof(int);
    size_t sm_pack_bytes = (size_t)(2 * dc.nranks + 2) * sizeof(int);
    int64_t rem_tot_hp = (int64_t)rem_hub_data.len;
    if (n_hubs > 0 && rem_tot_hp > 0) {
      k_hub_asm_count<<<grid_for(rem_tot_hp), kBlockSize, sm_cnt_bytes, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ptr.ptr, g.hub_owner.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    std::vector<int> send_counts((size_t)dc.nranks, 0);
    int loc_asm_cnt = 0;
    if (cudaMemcpyAsync(send_counts.data(), d_send_cnt.ptr, (size_t)dc.nranks * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(&loc_asm_cnt, d_loc_cnt.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }

    std::vector<int> sdisp((size_t)dc.nranks, 0);
    int total_send = 0;
    for (int r = 0; r < dc.nranks; ++r) {
      sdisp[(size_t)r] = total_send;
      total_send += send_counts[(size_t)r];
    }

    ScratchBuf<int> d_send_cur, d_loc_cur;
    ScratchBuf<uint64_t> d_loc_asm_keys;
    DevBuf<int> d_send_buf(dc);
    if (!d_send_cur.upload(sdisp, st) || !d_loc_cur.ensure(1, st) ||
        cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_send_buf.ensure((size_t)total_send) || !d_loc_asm_keys.ensure((size_t)loc_asm_cnt, st)) {
      return false;
    }
    if (n_hubs > 0 && rem_tot_hp > 0) {
      k_hub_asm_pack<<<grid_for(rem_tot_hp), kBlockSize, sm_pack_bytes, st>>>(
          rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ids.ptr, rem_hub_ptr.ptr,
          rem_hub_data.ptr, g.hub_owner.ptr, d_loc_cur.ptr, d_loc_asm_keys.ptr, d_send_cur.ptr,
          d_send_buf.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    rem_hub_ids.reset();
    rem_hub_ptr.reset();
    rem_hub_data.reset();

    DevBuf<int> d_recv_buf(dc);
    std::vector<int> recv_counts;
    if (!device_alltoallv(dc, d_send_buf, send_counts, d_recv_buf, recv_counts)) return false;
    d_send_buf.reset();

    int64_t rem_asm_cnt = (int64_t)(d_recv_buf.len / 2);
    int64_t tot_asm_cnt = (int64_t)loc_asm_cnt + rem_asm_cnt;

    // Prepare surviving sharded-hub re-sharding buffers on hub_owner
    ScratchBuf<uint64_t> d_asm_uniq;
    ScratchBuf<int> d_sh_ids, d_sh_sz, d_sh_w;
    ScratchBuf<int64_t> d_sh_src_start, d_sh_ptr;
    int n_sh = 0;
    int64_t tot_sh_pins = 0;

    if (tot_asm_cnt > 0) {
      ScratchBuf<uint64_t> d_all_asm;
      if (!d_all_asm.ensure((size_t)tot_asm_cnt, st)) return false;
      if (loc_asm_cnt > 0 &&
          cudaMemcpyAsync(d_all_asm.ptr, d_loc_asm_keys.ptr, (size_t)loc_asm_cnt * sizeof(uint64_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      d_loc_asm_keys.reset();
      if (rem_asm_cnt > 0) {
        k_unpack_epin_keys<<<grid_for(rem_asm_cnt), kBlockSize, 0, st>>>(
            rem_asm_cnt, d_recv_buf.ptr, d_all_asm.ptr + loc_asm_cnt);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      d_recv_buf.reset();

      int64_t n_asm_uniq = 0;
      if (!cub_sort_unique_u64(st, tot_asm_cnt, d_all_asm.ptr, &d_asm_uniq, &n_asm_uniq)) {
        return false;
      }
      d_all_asm.reset();

      if (n_asm_uniq > 0) {
        ScratchBuf<int> unsh_flag, sh_flag, run_sz;
        ScratchBuf<int64_t> unsh_slot_ptr, sh_slot_ptr;
        if (!unsh_flag.ensure((size_t)n_asm_uniq, st) || !sh_flag.ensure((size_t)n_asm_uniq, st) ||
            !run_sz.ensure((size_t)n_asm_uniq, st)) {
          return false;
        }
        k_asm_classify_runs<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
            n_asm_uniq, o.hub_cap, fanout, d_asm_uniq.ptr, unsh_flag.ptr, sh_flag.ptr, run_sz.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;

        int64_t n_unsh64 = 0, n_sh64 = 0;
        if (!build_csr_ptr_from_i32(st, unsh_flag.ptr, (int)n_asm_uniq, &unsh_slot_ptr,
                                    &n_unsh64) ||
            !build_csr_ptr_from_i32(st, sh_flag.ptr, (int)n_asm_uniq, &sh_slot_ptr, &n_sh64)) {
          return false;
        }
        int n_unsh = (int)n_unsh64;
        if (n_unsh > 0) {
          ScratchBuf<int> unsh_len;
          ScratchBuf<int64_t> unsh_src_start;
          if (!unsh_ids.ensure((size_t)n_unsh) || !unsh_len.ensure((size_t)n_unsh, st) ||
              !unsh_src_start.ensure((size_t)n_unsh, st)) {
            return false;
          }
          if (!o.unit_net_w && !unsh_w.ensure((size_t)n_unsh)) return false;
          k_emit_unsharded_meta<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
              n_asm_uniq, unsh_flag.ptr, unsh_slot_ptr.ptr, d_asm_uniq.ptr, run_sz.ptr,
              o.unit_net_w, n_own_w_pairs, d_own_w_pairs.ptr, unsh_ids.ptr, unsh_len.ptr,
              unsh_src_start.ptr, unsh_w.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
          int64_t tot_unsh_pins = 0;
          if (!build_csr_ptr_from_i32(st, unsh_len.ptr, n_unsh, &unsh_ptr, &tot_unsh_pins)) {
            return false;
          }
          if (tot_unsh_pins > 0) {
            if (!unsh_data.ensure((size_t)tot_unsh_pins)) return false;
            k_pack_unsharded_pins<<<grid_for(tot_unsh_pins), kBlockSize, 0, st>>>(
                tot_unsh_pins, n_unsh, unsh_ptr.ptr, unsh_src_start.ptr, d_asm_uniq.ptr,
                unsh_data.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;
          }
        }

        n_sh = (int)n_sh64;
        if (n_sh > 0) {
          if (!d_sh_ids.ensure((size_t)n_sh, st) || !d_sh_sz.ensure((size_t)n_sh, st) ||
              !d_sh_src_start.ensure((size_t)n_sh, st)) {
            return false;
          }
          if (!o.unit_net_w && !d_sh_w.ensure((size_t)n_sh, st)) return false;
          k_emit_unsharded_meta<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
              n_asm_uniq, sh_flag.ptr, sh_slot_ptr.ptr, d_asm_uniq.ptr, run_sz.ptr, o.unit_net_w,
              n_own_w_pairs, d_own_w_pairs.ptr, d_sh_ids.ptr, d_sh_sz.ptr, d_sh_src_start.ptr,
              d_sh_w.ptr);
          if (cudaGetLastError() != cudaSuccess ||
              !build_csr_ptr_from_i32(st, d_sh_sz.ptr, n_sh, &d_sh_ptr, &tot_sh_pins)) {
            return false;
          }
        }
      }
    } else {
      d_loc_asm_keys.reset();
      d_recv_buf.reset();
    }

    // Re-shard surviving hubs from hub_owner -> owner(coarse_pin) across all ranks
    int loc_surv_sh = (n_sh > 0 && tot_sh_pins > 0) ? 1 : 0;
    int any_surv_sh = loc_surv_sh;
    if (dc.nranks > 1 &&
        MPI_Allreduce(&loc_surv_sh, &any_surv_sh, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    if (any_surv_sh && dc.nranks <= 1) {
      // Single-rank fast path: d_asm_uniq is already globally deduplicated & local!
      if (n_sh > 0 && tot_sh_pins > 0) {
        if (!o.hub_ids.ensure((size_t)n_sh) || !o.hub_ptr.ensure((size_t)n_sh + 1) ||
            !o.hub_data.ensure((size_t)tot_sh_pins) || !o.hub_size.ensure((size_t)n_sh) ||
            !o.hub_owner.ensure((size_t)n_sh) ||
            cudaMemcpyAsync(o.hub_ids.ptr, d_sh_ids.ptr, (size_t)n_sh * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(o.hub_ptr.ptr, d_sh_ptr.ptr, ((size_t)n_sh + 1) * sizeof(int64_t),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(o.hub_size.ptr, d_sh_sz.ptr, (size_t)n_sh * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemsetAsync(o.hub_owner.ptr, 0, (size_t)n_sh * sizeof(int), st) != cudaSuccess) {
          return false;
        }
        if (!o.unit_net_w) {
          if (!o.hub_w.ensure((size_t)n_sh) ||
              cudaMemcpyAsync(o.hub_w.ptr, d_sh_w.ptr, (size_t)n_sh * sizeof(int),
                              cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return false;
          }
        }
        k_pack_unsharded_pins<<<grid_for(tot_sh_pins), kBlockSize, 0, st>>>(
            tot_sh_pins, n_sh, o.hub_ptr.ptr, d_sh_src_start.ptr, d_asm_uniq.ptr, o.hub_data.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else if (any_surv_sh) {
      std::vector<int64_t> pin_sc((size_t)dc.nranks, 0), pin_rc;
      std::vector<int64_t> meta_sc((size_t)dc.nranks, 0), meta_rc;
      DevBuf<int> d_rsh_send_pins(dc), d_rsh_recv_pins(dc);
      DevBuf<int> d_rsh_send_meta(dc), d_rsh_recv_meta(dc);

      if (n_sh > 0 && tot_sh_pins > 0 && o.n > 0) {
        size_t sm_r1 = (size_t)std::max(1, dc.nranks) * sizeof(int);
        size_t sm_r2 = (size_t)std::max(1, dc.nranks) * 2 * sizeof(int);
        ScratchBuf<int> d_pcnt;
        ScratchBuf<uint64_t> d_ds_pairs, d_ds_uniq;
        if (!d_pcnt.ensure((size_t)dc.nranks, st) ||
            cudaMemsetAsync(d_pcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
            !d_ds_pairs.ensure((size_t)tot_sh_pins, st)) {
          return false;
        }
        k_reshard_count_pins<<<grid_for(tot_sh_pins), kBlockSize, sm_r1, st>>>(
            tot_sh_pins, n_sh, o.n, dc.nranks, o.v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
            d_asm_uniq.ptr, d_pcnt.ptr, d_ds_pairs.ptr);
        std::vector<int> h_pcnt;
        if (cudaGetLastError() != cudaSuccess || !d_pcnt.download(h_pcnt)) return false;

        std::vector<int> pdisp((size_t)dc.nranks, 0);
        int64_t tot_p_send = 0;
        for (int r = 0; r < dc.nranks; ++r) {
          pdisp[(size_t)r] = (int)tot_p_send;
          pin_sc[(size_t)r] = (int64_t)h_pcnt[(size_t)r];
          tot_p_send += h_pcnt[(size_t)r];
        }
        ScratchBuf<int> d_pcur;
        if (!d_pcur.upload(pdisp, st) || !d_rsh_send_pins.ensure((size_t)tot_p_send)) return false;
        k_reshard_pack_pins<<<grid_for(tot_sh_pins), kBlockSize, sm_r2, st>>>(
            tot_sh_pins, n_sh, o.n, dc.nranks, o.v0.ptr, d_sh_ptr.ptr, d_sh_src_start.ptr,
            d_asm_uniq.ptr, d_pcur.ptr, d_rsh_send_pins.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;

        int64_t n_ds = 0;
        if (!cub_sort_unique_u64(st, tot_sh_pins, d_ds_pairs.ptr, &d_ds_uniq, &n_ds,
                                 /*trim_invalid=*/true)) {
          return false;
        }
        d_ds_pairs.reset();
        if (n_ds > 0) {
          ScratchBuf<int> d_mcnt, d_sidx;
          if (!d_mcnt.ensure((size_t)dc.nranks, st) ||
              cudaMemsetAsync(d_mcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
              !d_sidx.ensure((size_t)n_ds, st) || !d_rsh_send_meta.ensure((size_t)n_ds * 4)) {
            return false;
          }
          k_count_hi32_and_extract_lo32<<<grid_for(n_ds), kBlockSize, sm_r1, st>>>(
              n_ds, dc.nranks, d_ds_uniq.ptr, d_mcnt.ptr, d_sidx.ptr);
          k_pack_reshard_meta<<<grid_for(n_ds), kBlockSize, 0, st>>>(
              (int)n_ds, dc.rank, d_sidx.ptr, d_sh_ids.ptr, d_sh_sz.ptr, o.unit_net_w, d_sh_w.ptr,
              d_rsh_send_meta.ptr);
          std::vector<int> h_mcnt;
          if (cudaGetLastError() != cudaSuccess || !d_mcnt.download(h_mcnt)) return false;
          for (int r = 0; r < dc.nranks; ++r) meta_sc[(size_t)r] = (int64_t)h_mcnt[(size_t)r] * 4;
        }
      }

      if (!device_alltoallv(dc, d_rsh_send_pins, pin_sc, d_rsh_recv_pins, pin_rc) ||
          !device_alltoallv(dc, d_rsh_send_meta, meta_sc, d_rsh_recv_meta, meta_rc)) {
        return false;
      }

      int64_t n_recv_hp = (int64_t)(d_rsh_recv_pins.len / 2);
      if (n_recv_hp > 0) {
        ScratchBuf<uint64_t> d_hp_keys, d_hp_uniq;
        if (!d_hp_keys.ensure((size_t)n_recv_hp, st)) return false;
        k_unpack_epin_keys<<<grid_for(n_recv_hp), kBlockSize, 0, st>>>(
            n_recv_hp, d_rsh_recv_pins.ptr, d_hp_keys.ptr);
        int64_t n_u_hp = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !cub_sort_unique_u64(st, n_recv_hp, d_hp_keys.ptr, &d_hp_uniq, &n_u_hp)) {
          return false;
        }
        d_hp_keys.reset();
        if (n_u_hp > 0) {
          ScratchBuf<int> d_rflag, d_rsz;
          ScratchBuf<int64_t> d_sptr;
          if (!d_rflag.ensure((size_t)n_u_hp, st) || !d_rsz.ensure((size_t)n_u_hp, st)) {
            return false;
          }
          k_rep_mark_hub_runs<<<grid_for(n_u_hp), kBlockSize, 0, st>>>(n_u_hp, d_hp_uniq.ptr,
                                                                       d_rflag.ptr, d_rsz.ptr);
          int64_t nh_out64 = 0;
          if (cudaGetLastError() != cudaSuccess ||
              !build_csr_ptr_from_i32(st, d_rflag.ptr, (int)n_u_hp, &d_sptr, &nh_out64)) {
            return false;
          }
          int nh_out = (int)nh_out64;
          ScratchBuf<int> d_hlen;
          if (!o.hub_ids.ensure((size_t)nh_out) || !d_hlen.ensure((size_t)nh_out, st) ||
              !o.hub_data.ensure((size_t)n_u_hp) || !o.hub_size.ensure((size_t)nh_out) ||
              !o.hub_owner.ensure((size_t)nh_out)) {
            return false;
          }
          if (!o.unit_net_w && !o.hub_w.ensure((size_t)nh_out)) return false;
          k_rep_emit_hub_meta<<<grid_for(n_u_hp), kBlockSize, 0, st>>>(
              n_u_hp, d_rflag.ptr, d_sptr.ptr, d_hp_uniq.ptr, d_rsz.ptr, o.hub_ids.ptr, d_hlen.ptr);
          k_extract_low32<<<grid_for(n_u_hp), kBlockSize, 0, st>>>(n_u_hp, d_hp_uniq.ptr,
                                                                   o.hub_data.ptr);
          if (cudaGetLastError() != cudaSuccess ||
              !build_csr_ptr_from_i32(st, d_hlen.ptr, nh_out, &o.hub_ptr, nullptr)) {
            return false;
          }
          int n_rmeta = (int)(d_rsh_recv_meta.len / 4);
          if (n_rmeta > 0) {
            k_scatter_reshard_meta<<<grid_for(n_rmeta), kBlockSize, 0, st>>>(
                n_rmeta, nh_out, o.hub_ids.ptr, d_rsh_recv_meta.ptr, o.unit_net_w, o.hub_size.ptr,
                o.hub_owner.ptr, o.hub_w.ptr);
            if (cudaGetLastError() != cudaSuccess) return false;
          }
        }
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  }

  // Step 4: Concatenate surviving owned nets + newly unsharded formerly-hub nets
  size_t n_rem_own = rem_owned_ids.len;
  size_t n_unsh = unsh_ids.len;
  if (n_unsh == 0) {
    o.owned_ids = std::move(rem_owned_ids);
    o.owned_ptr = std::move(rem_owned_ptr);
    o.owned_data = std::move(rem_owned_data);
    o.owned_w = std::move(rem_owned_w);
  } else if (n_rem_own == 0) {
    o.owned_ids = std::move(unsh_ids);
    o.owned_ptr = std::move(unsh_ptr);
    o.owned_data = std::move(unsh_data);
    o.owned_w = std::move(unsh_w);
  } else {
    size_t tot_own_nets = n_rem_own + n_unsh;
    size_t p_rem = rem_owned_data.len;
    size_t p_unsh = unsh_data.len;
    if (!o.owned_ids.ensure(tot_own_nets) || !o.owned_ptr.ensure(tot_own_nets + 1) ||
        !o.owned_data.ensure(p_rem + p_unsh) ||
        cudaMemcpyAsync(o.owned_ids.ptr, rem_owned_ids.ptr, n_rem_own * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(o.owned_ids.ptr + n_rem_own, unsh_ids.ptr, n_unsh * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(o.owned_ptr.ptr, rem_owned_ptr.ptr, (n_rem_own + 1) * sizeof(int64_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (!o.unit_net_w) {
      if (!o.owned_w.ensure(tot_own_nets) ||
          cudaMemcpyAsync(o.owned_w.ptr, rem_owned_w.ptr, n_rem_own * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(o.owned_w.ptr + n_rem_own, unsh_w.ptr, n_unsh * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    k_shift_ptr<<<grid_for((int64_t)n_unsh), kBlockSize, 0, st>>>(
        (int)n_unsh, (int64_t)p_rem, unsh_ptr.ptr + 1, o.owned_ptr.ptr + n_rem_own + 1);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (p_rem > 0 && cudaMemcpyAsync(o.owned_data.ptr, rem_owned_data.ptr, p_rem * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (p_unsh > 0 && cudaMemcpyAsync(o.owned_data.ptr + p_rem, unsh_data.ptr, p_unsh * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }

  // Step 5: Compress unit weights & optionally rebuild incidence + net plans on GPU
  if (!compress_net_weights_gpu(dc, &o)) return false;
  if (build_inc) {
    if (!device_build_incidence(dc, &o)) return false;
  } else {
    std::vector<int64_t> zeros((size_t)o.loc + 1, 0);
    if (!o.inc_ptr.upload(zeros)) return false;
    o.has_net_plan = false;
    o.has_hub_plan = false;
  }

  *out = std::move(o);
  return true;
}

bool device_dedup_compact_nets(const DeviceComm& dc, DeviceDistGraph* g, bool majority_owner) {
  if (!g) return false;
  cudaStream_t st = dc.stream;

  if (g->nnets <= 0 || g->n <= 0) {
    std::vector<int64_t> zeros((size_t)g->loc + 1, 0);
    g->inc_data.reset();
    g->owned_sig0.reset();
    g->owned_sig1.reset();
    g->hub_sig0.reset();
    g->hub_sig1.reset();
    g->g0_flat.reset();
    g->g1_flat.reset();
    g->has_ghosts = false;
    return g->inc_ptr.upload(zeros);
  }

  // Step 1: Classify local owned nets into kept (dest == rank) vs shipped (dest != rank)
  int n_owned = (int)g->owned_ids.len;
  ScratchBuf<uint64_t> d_hash;
  ScratchBuf<int> d_dest, d_len, d_rank_cnt;
  if (!d_rank_cnt.ensure((size_t)dc.nranks, st) ||
      cudaMemsetAsync(d_rank_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (n_owned > 0) {
    if (!d_hash.ensure((size_t)n_owned, st) || !d_dest.ensure((size_t)n_owned, st) ||
        !d_len.ensure((size_t)n_owned, st)) {
      return false;
    }
    k_dedup_classify_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g->nnets, dc.nranks, majority_owner, g->v0.ptr, g->owned_ids.ptr, g->owned_ptr.ptr,
        g->owned_data.ptr, d_hash.ptr, d_dest.ptr, d_len.ptr, d_rank_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  std::vector<int> rank_net_cnt;
  if (!d_rank_cnt.download(rank_net_cnt)) return false;

  int n_kept = rank_net_cnt[(size_t)dc.rank];
  std::vector<int> ship_net_disp((size_t)dc.nranks, 0);
  int n_ship = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    ship_net_disp[(size_t)r] = n_ship;
    if (r != dc.rank) n_ship += rank_net_cnt[(size_t)r];
  }

  // Step 2: Materialize fixed headers + flat pin buffers for kept and shipped owned nets
  ScratchBuf<uint64_t> d_kept_hash;
  ScratchBuf<int> d_kept_w, d_kept_len, d_kept_pins;
  ScratchBuf<int64_t> d_kept_off;
  DevBuf<int> d_ship_meta(dc), d_ship_pins(dc);
  std::vector<int> send_meta_cnt((size_t)dc.nranks, 0), send_pin_cnt((size_t)dc.nranks, 0);
  int64_t kept_tot_pins = 0;

  if (n_owned > 0) {
    ScratchBuf<int> d_kept_cur, d_kept_src, d_ship_cur, d_ship_len, d_ship_src;
    ScratchBuf<int64_t> d_ship_off;
    if (!d_kept_cur.ensure(1, st) ||
        cudaMemsetAsync(d_kept_cur.ptr, 0, sizeof(int), st) != cudaSuccess ||
        !d_ship_cur.upload(ship_net_disp, st) || !d_kept_hash.ensure((size_t)n_kept, st) ||
        !d_kept_w.ensure((size_t)n_kept, st) || !d_kept_len.ensure((size_t)n_kept, st) ||
        !d_kept_src.ensure((size_t)n_kept, st) || !d_ship_meta.ensure((size_t)n_ship * 4) ||
        !d_ship_len.ensure((size_t)n_ship, st) || !d_ship_src.ensure((size_t)n_ship, st)) {
      return false;
    }

    k_dedup_fill_headers<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, dc.rank, g->unit_net_w, g->owned_w.ptr, d_hash.ptr, d_dest.ptr, d_len.ptr,
        d_kept_cur.ptr, d_kept_hash.ptr, d_kept_w.ptr, d_kept_len.ptr, d_kept_src.ptr,
        d_ship_cur.ptr, d_ship_meta.ptr, d_ship_len.ptr, d_ship_src.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    d_hash.reset();
    d_dest.reset();
    d_len.reset();

    if (!build_csr_ptr_from_i32(st, d_kept_len.ptr, n_kept, &d_kept_off, &kept_tot_pins)) {
      return false;
    }
    if (kept_tot_pins > 0) {
      if (!d_kept_pins.ensure((size_t)kept_tot_pins, st) ||
          !pack_subset_pins(st, kept_tot_pins, n_kept, d_kept_src.ptr, g->owned_ptr.ptr,
                            g->owned_data.ptr, d_kept_off.ptr, d_kept_pins.ptr)) {
        return false;
      }
    }

    int64_t ship_tot_pins = 0;
    if (!build_csr_ptr_from_i32(st, d_ship_len.ptr, n_ship, &d_ship_off, &ship_tot_pins)) {
      return false;
    }
    if (ship_tot_pins > 0) {
      if (!d_ship_pins.ensure((size_t)ship_tot_pins) ||
          !pack_subset_pins(st, ship_tot_pins, n_ship, d_ship_src.ptr, g->owned_ptr.ptr,
                            g->owned_data.ptr, d_ship_off.ptr, d_ship_pins.ptr)) {
        return false;
      }
    }

    for (int r = 0; r < dc.nranks; ++r) {
      if (r != dc.rank) send_meta_cnt[(size_t)r] = rank_net_cnt[(size_t)r] * 4;
    }
    if (!compute_rank_pin_counts(st, dc.nranks, dc.rank, rank_net_cnt, ship_net_disp,
                                 d_ship_off.ptr, &send_pin_cnt)) {
      return false;
    }
  } else {
    if (!d_kept_off.upload(std::vector<int64_t>{0}, st)) return false;
  }

  g->owned_ids.reset();
  g->owned_ptr.reset();
  g->owned_data.reset();

  // Step 3: NCCL Alltoallv of headers and pins separately
  DevBuf<int> d_recv_meta(dc), d_recv_pins(dc);
  std::vector<int> recv_meta_cnt, recv_pin_cnt;
  if (!device_alltoallv(dc, d_ship_meta, send_meta_cnt, d_recv_meta, recv_meta_cnt)) return false;
  d_ship_meta.reset();
  if (!device_alltoallv(dc, d_ship_pins, send_pin_cnt, d_recv_pins, recv_pin_cnt)) return false;
  d_ship_pins.reset();

  // Step 4: Merge local-kept + received candidate spans and deduplicate via CUB radix sort
  int n_recv = (int)(d_recv_meta.len / 4);
  int n_cand = n_kept + n_recv;

  int local_owned = 0;
  DevBuf<int> d_out_w(dc);
  ScratchBuf<int> d_out_len;

  if (n_cand > 0) {
    ScratchBuf<uint64_t> d_cand_hash;
    ScratchBuf<int64_t> d_cand_w, d_cand_off;
    ScratchBuf<int> d_cand_len, d_cand_pins;

    size_t recv_tot_pins = d_recv_pins.len;
    size_t tot_cand_pins = (size_t)kept_tot_pins + recv_tot_pins;
    if (!d_cand_hash.ensure((size_t)n_cand, st) || !d_cand_w.ensure((size_t)n_cand, st) ||
        !d_cand_len.ensure((size_t)n_cand, st) || !d_cand_off.ensure((size_t)n_cand + 1, st) ||
        !d_cand_pins.ensure(tot_cand_pins, st)) {
      return false;
    }

    if (n_kept > 0) {
      if (cudaMemcpyAsync(d_cand_hash.ptr, d_kept_hash.ptr, (size_t)n_kept * sizeof(uint64_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(d_cand_len.ptr, d_kept_len.ptr, (size_t)n_kept * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(d_cand_off.ptr, d_kept_off.ptr, (size_t)n_kept * sizeof(int64_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      k_i32_to_i64_util<<<grid_for(n_kept), kBlockSize, 0, st>>>(n_kept, d_kept_w.ptr,
                                                                 d_cand_w.ptr);
      if (kept_tot_pins > 0 &&
          cudaMemcpyAsync(d_cand_pins.ptr, d_kept_pins.ptr, (size_t)kept_tot_pins * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    d_kept_hash.reset();
    d_kept_w.reset();
    d_kept_len.reset();
    d_kept_off.reset();
    d_kept_pins.reset();

    if (n_recv > 0) {
      ScratchBuf<int> d_rlen;
      ScratchBuf<int64_t> d_roff;
      if (!d_rlen.ensure((size_t)n_recv, st)) return false;
      k_unpack_recv_meta<<<grid_for(n_recv), kBlockSize, 0, st>>>(
          n_recv, d_recv_meta.ptr, d_cand_hash.ptr + n_kept, d_cand_w.ptr + n_kept, d_rlen.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          cudaMemcpyAsync(d_cand_len.ptr + n_kept, d_rlen.ptr, (size_t)n_recv * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_rlen.ptr, n_recv, &d_roff, nullptr)) {
        return false;
      }
      k_shift_ptr<<<grid_for(n_recv + 1), kBlockSize, 0, st>>>(n_recv + 1, kept_tot_pins,
                                                               d_roff.ptr, d_cand_off.ptr + n_kept);
      if (cudaGetLastError() != cudaSuccess) return false;
      if (recv_tot_pins > 0 && cudaMemcpyAsync(d_cand_pins.ptr + kept_tot_pins, d_recv_pins.ptr,
                                               recv_tot_pins * sizeof(int),
                                               cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    } else if (cudaMemcpyAsync(d_cand_off.ptr + n_kept, &kept_tot_pins, sizeof(int64_t),
                               cudaMemcpyHostToDevice, st) != cudaSuccess) {
      return false;
    }
    d_recv_meta.reset();
    d_recv_pins.reset();

    ScratchBuf<uint64_t> d_sort_key, d_sorted_key;
    ScratchBuf<int> d_idx_in, d_sorted_idx;
    if (!d_sort_key.ensure((size_t)n_cand, st) || !d_idx_in.ensure((size_t)n_cand, st)) {
      return false;
    }
    k_make_dedup_sort_keys<<<grid_for(n_cand), kBlockSize, 0, st>>>(
        n_cand, d_cand_len.ptr, d_cand_hash.ptr, d_sort_key.ptr, d_idx_in.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_cand, d_sort_key.ptr, &d_sorted_key, d_idx_in.ptr,
                                &d_sorted_idx)) {
      return false;
    }
    d_sort_key.reset();
    d_idx_in.reset();

    ScratchBuf<int> d_run_end, d_distinct;
    ScratchBuf<int64_t> d_out_slot_ptr;
    if (!d_run_end.ensure((size_t)n_cand, st) || !d_distinct.ensure((size_t)n_cand, st)) {
      return false;
    }
    k_dedup_count_runs<<<grid_for(n_cand), kBlockSize, 0, st>>>(
        n_cand, d_sorted_key.ptr, d_sorted_idx.ptr, d_cand_len.ptr, d_cand_hash.ptr, d_cand_off.ptr,
        d_cand_pins.ptr, d_run_end.ptr, d_distinct.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;

    int64_t loc_owned64 = 0;
    if (!build_csr_ptr_from_i32(st, d_distinct.ptr, n_cand, &d_out_slot_ptr, &loc_owned64)) {
      return false;
    }
    d_distinct.reset();
    local_owned = (int)loc_owned64;

    if (local_owned > 0) {
      ScratchBuf<int> d_rep_idx;
      if (!d_out_w.ensure((size_t)local_owned) || !d_out_len.ensure((size_t)local_owned, st) ||
          !d_rep_idx.ensure((size_t)local_owned, st)) {
        return false;
      }
      k_dedup_emit_reps<<<grid_for(n_cand), kBlockSize, 0, st>>>(
          n_cand, d_sorted_key.ptr, d_sorted_idx.ptr, d_run_end.ptr, d_out_slot_ptr.ptr,
          d_cand_len.ptr, d_cand_hash.ptr, d_cand_w.ptr, d_cand_off.ptr, d_cand_pins.ptr,
          d_out_w.ptr, d_out_len.ptr, d_rep_idx.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;

      int64_t tot_owned_pins = 0;
      if (!build_csr_ptr_from_i32(st, d_out_len.ptr, local_owned, &g->owned_ptr, &tot_owned_pins)) {
        return false;
      }
      if (tot_owned_pins > 0) {
        if (!g->owned_data.ensure((size_t)tot_owned_pins) ||
            !pack_subset_pins(st, tot_owned_pins, local_owned, d_rep_idx.ptr, d_cand_off.ptr,
                              d_cand_pins.ptr, g->owned_ptr.ptr, g->owned_data.ptr)) {
          return false;
        }
      }
    } else if (!g->owned_ptr.upload(std::vector<int64_t>{0})) {
      return false;
    }
  } else {
    d_recv_meta.reset();
    d_recv_pins.reset();
    if (!g->owned_ptr.upload(std::vector<int64_t>{0})) return false;
  }

  // Step 5: Compute global contiguous owned net IDs [0..total_owned) + surviving hub IDs
  // (zero [nnets] arrays, zero O(nnets) collectives!)
  std::vector<int> owned_cnts((size_t)dc.nranks, local_owned);
  if (dc.nranks > 1 && MPI_Allgather(&local_owned, 1, MPI_INT, owned_cnts.data(), 1, MPI_INT,
                                     dc.comm) != MPI_SUCCESS) {
    return false;
  }
  int owned_base = 0, total_owned = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r < dc.rank) owned_base += owned_cnts[(size_t)r];
    total_owned += owned_cnts[(size_t)r];
  }
  if (local_owned > 0 && !fill_iota_i32(st, local_owned, owned_base, &g->owned_ids)) return false;

  // Store compacted owned weights directly (copy out of pool-backed d_out_w so g->owned_w owns its
  // own non-pool HBM independent of dc's lifetime).
  if (local_owned > 0) {
    if (!g->owned_w.ensure((size_t)local_owned) ||
        cudaMemcpyAsync(g->owned_w.ptr, d_out_w.ptr, (size_t)local_owned * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  } else {
    g->owned_w.reset();
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;

  int n_hubs = (int)g->hub_ids.len;
  int loc_has_h = (n_hubs > 0 && g->hub_data.len > 0) ? 1 : 0;
  int any_h = loc_has_h;
  if (dc.nranks > 1 &&
      MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }

  int total_hubs = 0;
  if (any_h) {
    if (dc.nranks <= 1) {
      total_hubs = n_hubs;
      if (n_hubs > 0 && !fill_iota_i32(st, n_hubs, total_owned, &g->hub_ids)) return false;
    } else {
      std::vector<int64_t> h_sc((size_t)dc.nranks, 0), h_rc;
      ScratchBuf<int> d_h_order;
      DevBuf<int> d_send_hids(dc), d_recv_hids(dc);
      if (n_hubs > 0) {
        ScratchBuf<uint64_t> d_okeys, d_osort;
        ScratchBuf<int> d_rcnt;
        if (!d_okeys.ensure((size_t)n_hubs, st)) return false;
        k_emit_owner_idx_keys<<<grid_for(n_hubs), kBlockSize, 0, st>>>(n_hubs, g->hub_owner.ptr,
                                                                       d_okeys.ptr);
        int64_t nu = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !cub_sort_unique_u64(st, n_hubs, d_okeys.ptr, &d_osort, &nu)) {
          return false;
        }
        d_okeys.reset();
        if (!d_rcnt.ensure((size_t)dc.nranks, st) ||
            cudaMemsetAsync(d_rcnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess ||
            !d_h_order.ensure((size_t)n_hubs, st) || !d_send_hids.ensure((size_t)n_hubs)) {
          return false;
        }
        size_t sm_r_h = (size_t)std::max(1, dc.nranks) * sizeof(int);
        k_count_hi32_and_extract_lo32<<<grid_for(n_hubs), kBlockSize, sm_r_h, st>>>(
            n_hubs, dc.nranks, d_osort.ptr, d_rcnt.ptr, d_h_order.ptr);
        k_gather_indexed_i32<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, d_h_order.ptr, g->hub_ids.ptr, d_send_hids.ptr);
        std::vector<int> h_rcnt;
        if (cudaGetLastError() != cudaSuccess || !d_rcnt.download(h_rcnt)) return false;
        for (int r = 0; r < dc.nranks; ++r) h_sc[(size_t)r] = (int64_t)h_rcnt[(size_t)r];
      }

      if (!device_alltoallv(dc, d_send_hids, h_sc, d_recv_hids, h_rc)) return false;
      d_send_hids.reset();

      ScratchBuf<int> d_my_hubs;
      int64_t n_my_h64 = 0;
      if (d_recv_hids.len > 0 &&
          !cub_sort_unique_i32(st, (int64_t)d_recv_hids.len, d_recv_hids.ptr, &d_my_hubs,
                               &n_my_h64)) {
        return false;
      }
      int n_my_hubs = (int)n_my_h64;
      std::vector<int> hub_cnts((size_t)dc.nranks, n_my_hubs);
      if (MPI_Allgather(&n_my_hubs, 1, MPI_INT, hub_cnts.data(), 1, MPI_INT, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
      int hub_base = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        if (r < dc.rank) hub_base += hub_cnts[(size_t)r];
        total_hubs += hub_cnts[(size_t)r];
      }

      DevBuf<int> d_reply_new(dc), d_recv_new(dc);
      std::vector<int64_t> dummy_rc;
      if (d_recv_hids.len > 0) {
        if (!d_reply_new.ensure(d_recv_hids.len)) return false;
        k_map_hub_new_ids<<<grid_for((int64_t)d_recv_hids.len), kBlockSize, 0, st>>>(
            (int)d_recv_hids.len, n_my_hubs, total_owned + hub_base, d_my_hubs.ptr,
            d_recv_hids.ptr, d_reply_new.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_alltoallv(dc, d_reply_new, h_rc, d_recv_new, dummy_rc)) return false;
      if (n_hubs > 0 && d_recv_new.len == (size_t)n_hubs) {
        k_scatter_indexed_i32<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, d_h_order.ptr, d_recv_new.ptr, g->hub_ids.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  } else {
    g->hub_ids.reset();
    g->hub_ptr.reset();
    g->hub_data.reset();
    g->hub_w.reset();
    g->hub_size.reset();
    g->hub_owner.reset();
  }

  g->nnets = total_owned + total_hubs;
  // Ensure hub_w is populated with 1s if input was unit_net_w before dedup created non-unit owned_w
  if (g->unit_net_w && g->hub_ids.len > 0) {
    if (!g->hub_w.ensure(g->hub_ids.len)) return false;
    k_fill_const<<<grid_for((int64_t)g->hub_ids.len), kBlockSize, 0, st>>>(
        (int)g->hub_ids.len, 1, g->hub_w.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  g->unit_net_w = false;
  if (!compress_net_weights_gpu(dc, g)) return false;

  g->has_ghosts = false;
  g->has_net_plan = false;
  g->has_hub_plan = false;
  g->vtx_halo.ready = false;
  g->owned_sig0.reset();
  g->owned_sig1.reset();
  g->hub_sig0.reset();
  g->hub_sig1.reset();
  g->g0_flat.reset();
  g->g1_flat.reset();

  return device_build_incidence(dc, g);
}

bool device_can_replicate_coarsest(const DeviceComm& dc, const DeviceDistGraph& g, int max_n,
                                   int64_t max_pins) {
  if (g.n <= 0 || g.n > max_n || g.nnets > 2500000) return false;
  int64_t loc_pins = (int64_t)g.owned_data.len + (int64_t)g.hub_data.len;
  int64_t tot_pins = loc_pins;
  if (dc.nranks > 1) {
    if (MPI_Allreduce(&loc_pins, &tot_pins, 1, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  if (tot_pins > max_pins) return false;

  // Conservative HBM budget for replicated graph + device_build_incidence scratch buffers
  int64_t est_bytes = (int64_t)g.n * 64LL + (int64_t)g.nnets * 32LL + tot_pins * 40LL;
  size_t free_b = 0, total_b = 0;
  int64_t loc_free = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    loc_free = (int64_t)free_b;
  }
  int64_t min_free = loc_free;
  if (dc.nranks > 1) {
    if (MPI_Allreduce(&loc_free, &min_free, 1, MPI_LONG_LONG, MPI_MIN, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  return (min_free > 0) && (est_bytes <= min_free / 6);
}

bool device_replicate_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                            const DeviceComm& self_dc, DeviceDistGraph* out) {
  if (!out || self_dc.nranks != 1) return false;
  cudaStream_t st = dc.stream;

  DeviceDistGraph rep;
  rep.n = g.n;
  rep.n_orig = g.n_orig;
  rep.nnets = g.nnets;
  rep.rank = 0;
  rep.nranks = 1;
  rep.v_lo = 0;
  rep.v_hi = g.n;
  rep.loc = g.n;
  rep.has_v_range = true;
  rep.hub_cap = g.hub_cap;
  rep.tau_net = g.tau_net;
  rep.unit_net_w = g.unit_net_w;
  rep.has_ghosts = false;

  if (!rep.v0.upload(std::vector<int>{0, g.n})) return false;

  auto gather_loc_to_rep = [&](const DevBuf<int>& src, DevBuf<int>* dst) -> bool {
    int loc_has = (src.len > 0) ? 1 : 0;
    int any_has = loc_has;
    if (dc.nranks > 1 &&
        MPI_Allreduce(&loc_has, &any_has, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    if (!any_has) {
      dst->reset();
      return true;
    }
    if (dc.nranks <= 1) {
      return dst->ensure(src.len) &&
             (src.len == 0 || cudaMemcpyAsync(dst->ptr, src.ptr, src.len * sizeof(int),
                                              cudaMemcpyDeviceToDevice, st) == cudaSuccess);
    }
    return device_allgatherv(dc, src, *dst);
  };
  if (!gather_loc_to_rep(g.vw, &rep.vw) || !gather_loc_to_rep(g.part, &rep.part) ||
      !gather_loc_to_rep(g.comm_id, &rep.comm_id)) {
    return false;
  }
  rep.has_comm_id = (rep.comm_id.len == (size_t)rep.n && rep.n > 0);

  // Step 1: Allgather all owned small nets (+ weights when !unit_net_w) across ranks
  int loc_owned = (int)g.owned_ids.len;
  DevBuf<int> d_loc_olen(dc);
  if (!d_loc_olen.ensure((size_t)loc_owned)) return false;
  if (loc_owned > 0) {
    k_ptr_to_len_i32<<<grid_for(loc_owned), kBlockSize, 0, st>>>(loc_owned, g.owned_ptr.ptr,
                                                                 d_loc_olen.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  DevBuf<int> d_all_oids, d_all_odata, d_all_ow;
  DevBuf<int> d_all_olen(dc);
  if (!device_allgatherv(dc, g.owned_ids, d_all_oids) ||
      !device_allgatherv(dc, d_loc_olen, d_all_olen) ||
      !device_allgatherv(dc, g.owned_data, d_all_odata)) {
    return false;
  }
  if (!g.unit_net_w && !device_allgatherv(dc, g.owned_w, d_all_ow)) return false;
  d_loc_olen.reset();
  int n_owned_all = (int)d_all_oids.len;

  // Step 2: Merge any sharded hub fragments across ranks into unified whole nets
  int loc_has_hubs = (g.hub_ids.len > 0 && g.hub_data.len > 0) ? 1 : 0;
  int any_hubs = loc_has_hubs;
  if (dc.nranks > 1 &&
      MPI_Allreduce(&loc_has_hubs, &any_hubs, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }

  int n_hub_nets = 0;
  int64_t tot_hub_pins = 0;
  ScratchBuf<int> d_h_ids, d_h_len, d_h_data, d_h_w;
  if (any_hubs) {
    int64_t loc_hp = (int64_t)g.hub_data.len;
    DevBuf<int64_t> d_loc_hkeys(dc), d_all_hkeys(dc);
    if (!d_loc_hkeys.ensure((size_t)loc_hp)) return false;
    if (loc_hp > 0) {
      k_emit_hub_epin_keys<<<grid_for(loc_hp), kBlockSize, 0, st>>>(
          loc_hp, (int)g.hub_ids.len, g.nnets, g.n, g.hub_ids.ptr, g.hub_ptr.ptr, g.hub_data.ptr,
          d_loc_hkeys.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!device_allgatherv(dc, d_loc_hkeys, d_all_hkeys)) return false;
    d_loc_hkeys.reset();

    ScratchBuf<uint64_t> d_uniq_hw;
    int n_uniq_hw = 0;
    if (!g.unit_net_w) {
      int n_loc_h = (int)g.hub_ids.len;
      DevBuf<int64_t> d_loc_hw(dc), d_all_hw(dc);
      if (!d_loc_hw.ensure((size_t)n_loc_h)) return false;
      if (n_loc_h > 0) {
        DevBuf<int> d_iota;
        if (!fill_iota_i32(st, n_loc_h, 0, &d_iota)) return false;
        k_pack_hub_ew_pairs<<<grid_for(n_loc_h), kBlockSize, 0, st>>>(
            n_loc_h, d_iota.ptr, g.hub_ids.ptr, g.hub_w.ptr, d_loc_hw.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_allgatherv(dc, d_loc_hw, d_all_hw)) return false;
      if (d_all_hw.len > 0) {
        int64_t nu = 0;
        if (!cub_sort_unique_u64(st, (int64_t)d_all_hw.len,
                                 reinterpret_cast<const uint64_t*>(d_all_hw.ptr), &d_uniq_hw,
                                 &nu)) {
          return false;
        }
        n_uniq_hw = (int)nu;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }

    if (d_all_hkeys.len > 0) {
      ScratchBuf<uint64_t> d_uniq_h;
      int64_t n_uniq_h = 0;
      if (!cub_sort_unique_u64(st, (int64_t)d_all_hkeys.len,
                               reinterpret_cast<const uint64_t*>(d_all_hkeys.ptr), &d_uniq_h,
                               &n_uniq_h, /*trim_invalid=*/true)) {
        return false;
      }
      d_all_hkeys.reset();
      if (n_uniq_h > 0) {
        ScratchBuf<int> d_run_flag, d_run_sz;
        ScratchBuf<int64_t> d_slot_ptr;
        if (!d_run_flag.ensure((size_t)n_uniq_h, st) || !d_run_sz.ensure((size_t)n_uniq_h, st)) {
          return false;
        }
        k_rep_mark_hub_runs<<<grid_for(n_uniq_h), kBlockSize, 0, st>>>(
            n_uniq_h, d_uniq_h.ptr, d_run_flag.ptr, d_run_sz.ptr);
        int64_t n_hub64 = 0;
        if (cudaGetLastError() != cudaSuccess ||
            !build_csr_ptr_from_i32(st, d_run_flag.ptr, (int)n_uniq_h, &d_slot_ptr, &n_hub64)) {
          return false;
        }
        n_hub_nets = (int)n_hub64;
        tot_hub_pins = n_uniq_h;
        if (n_hub_nets > 0) {
          if (!d_h_ids.ensure((size_t)n_hub_nets, st) || !d_h_len.ensure((size_t)n_hub_nets, st) ||
              !d_h_data.ensure((size_t)tot_hub_pins, st)) {
            return false;
          }
          k_rep_emit_hub_meta<<<grid_for(n_uniq_h), kBlockSize, 0, st>>>(
              n_uniq_h, d_run_flag.ptr, d_slot_ptr.ptr, d_uniq_h.ptr, d_run_sz.ptr, d_h_ids.ptr,
              d_h_len.ptr);
          k_extract_low32<<<grid_for(n_uniq_h), kBlockSize, 0, st>>>(n_uniq_h, d_uniq_h.ptr,
                                                                     d_h_data.ptr);
          if (!g.unit_net_w) {
            if (!d_h_w.ensure((size_t)n_hub_nets, st)) return false;
            k_rep_lookup_hub_w<<<grid_for(n_hub_nets), kBlockSize, 0, st>>>(
                n_hub_nets, n_uniq_hw, d_h_ids.ptr, d_uniq_hw.ptr, d_h_w.ptr);
          }
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }
  }

  // Step 3: Concatenate owned nets + merged hubs into rep.owned_* (rep.hub_* stays empty)
  int tot_nets = n_owned_all + n_hub_nets;
  if (tot_nets == 0) {
    if (!rep.owned_ptr.upload(std::vector<int64_t>{0})) return false;
  } else if (n_hub_nets == 0) {
    int64_t tot_pins = 0;
    if (!build_csr_ptr_from_i32(st, d_all_olen.ptr, n_owned_all, &rep.owned_ptr, &tot_pins)) {
      return false;
    }
    rep.owned_ids = std::move(d_all_oids);
    rep.owned_data = std::move(d_all_odata);
    if (!g.unit_net_w) rep.owned_w = std::move(d_all_ow);
  } else {
    ScratchBuf<int> d_tot_len;
    if (!rep.owned_ids.ensure((size_t)tot_nets) || !d_tot_len.ensure((size_t)tot_nets, st)) {
      return false;
    }
    if (n_owned_all > 0) {
      if (cudaMemcpyAsync(rep.owned_ids.ptr, d_all_oids.ptr, (size_t)n_owned_all * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(d_tot_len.ptr, d_all_olen.ptr, (size_t)n_owned_all * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    if (cudaMemcpyAsync(rep.owned_ids.ptr + n_owned_all, d_h_ids.ptr,
                        (size_t)n_hub_nets * sizeof(int), cudaMemcpyDeviceToDevice,
                        st) != cudaSuccess ||
        cudaMemcpyAsync(d_tot_len.ptr + n_owned_all, d_h_len.ptr, (size_t)n_hub_nets * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (!g.unit_net_w) {
      if (!rep.owned_w.ensure((size_t)tot_nets)) return false;
      if (n_owned_all > 0 &&
          cudaMemcpyAsync(rep.owned_w.ptr, d_all_ow.ptr, (size_t)n_owned_all * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (cudaMemcpyAsync(rep.owned_w.ptr + n_owned_all, d_h_w.ptr,
                          (size_t)n_hub_nets * sizeof(int), cudaMemcpyDeviceToDevice,
                          st) != cudaSuccess) {
        return false;
      }
    }
    int64_t tot_pins = 0;
    if (!build_csr_ptr_from_i32(st, d_tot_len.ptr, tot_nets, &rep.owned_ptr, &tot_pins)) {
      return false;
    }
    if (tot_pins > 0) {
      if (!rep.owned_data.ensure((size_t)tot_pins)) return false;
      size_t o_pins = d_all_odata.len;
      if (o_pins > 0 && cudaMemcpyAsync(rep.owned_data.ptr, d_all_odata.ptr, o_pins * sizeof(int),
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (tot_hub_pins > 0 && cudaMemcpyAsync(rep.owned_data.ptr + o_pins, d_h_data.ptr,
                                              (size_t)tot_hub_pins * sizeof(int),
                                              cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
  }

  // Ensure all writes on dc.stream are visible before building incidence on self_dc.stream
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  if (!device_build_incidence(self_dc, &rep)) return false;
  if (cudaStreamSynchronize(self_dc.stream) != cudaSuccess) return false;

  *out = std::move(rep);
  return true;
}

}  // namespace gpu

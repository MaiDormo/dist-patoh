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

__global__ void k_mark_sharded_flag_util(int nnets, const uint32_t* __restrict__ net_size_sharded,
                                         int* __restrict__ is_sh) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnets) is_sh[e] = ((net_size_sharded[e] & 0x80000000u) != 0u) ? 1 : 0;
}

__global__ void k_build_sharded_ids_util(int nnets, const int* __restrict__ is_sh,
                                         const int64_t* __restrict__ slot_ptr,
                                         int* __restrict__ sh_ids) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnets && is_sh[e]) sh_ids[(int)slot_ptr[e]] = e;
}

bool build_sharded_net_slots(cudaStream_t st, int nnets, const uint32_t* d_net_size_sharded,
                             int* out_S, ScratchBuf<int64_t>* out_slot_ptr,
                             ScratchBuf<int>* out_sh_ids) {
  *out_S = 0;
  if (nnets <= 0) return true;
  ScratchBuf<int> d_is_sh;
  if (!d_is_sh.ensure((size_t)nnets, st)) return false;
  k_mark_sharded_flag_util<<<grid_for(nnets), kBlockSize, 0, st>>>(nnets, d_net_size_sharded,
                                                                   d_is_sh.ptr);
  int64_t S64 = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_is_sh.ptr, nnets, out_slot_ptr, &S64)) {
    return false;
  }
  int S = (int)S64;
  *out_S = S;
  if (S <= 0) return true;
  if (!out_sh_ids->ensure((size_t)S, st)) return false;
  k_build_sharded_ids_util<<<grid_for(nnets), kBlockSize, 0, st>>>(
      nnets, d_is_sh.ptr, out_slot_ptr->ptr, out_sh_ids->ptr);
  return cudaGetLastError() == cudaSuccess;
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

bool compress_net_weights_gpu(cudaStream_t st, gpu::DeviceDistGraph* g) {
  if (g->unit_net_w) return true;
  if (g->nnets <= 0) {
    g->unit_net_w = true;
    g->net_w.reset();
    return true;
  }
  ScratchBuf<int> d_flag;
  if (!d_flag.ensure(1, st) || cudaMemsetAsync(d_flag.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  k_check_non_unit_w<<<grid_for(g->nnets), kBlockSize, 0, st>>>(g->nnets, g->net_w.ptr, d_flag.ptr);
  int non_unit = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&non_unit, d_flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (!non_unit) {
    g->unit_net_w = true;
    g->net_w.reset();
  }
  return true;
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

__global__ void k_remap_owned_small(int n_owned, int n, int n_new, const int* __restrict__ map,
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
      int m = map[v];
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

__global__ void k_map_overflow_owned_pins(int64_t tot_pins, int n_owned, int n, int n_new,
                                          const int* __restrict__ map,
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
  int m = (v >= 0 && v < n) ? map[v] : -1;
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

__global__ void k_owned_mark_keep_and_sz(int n_owned, const int* __restrict__ owned_ids,
                                         const int* __restrict__ new_len, int* __restrict__ keep,
                                         uint32_t* __restrict__ net_size_sharded) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int nl = new_len[i];
  if (nl > 1) {
    keep[i] = 1;
    net_size_sharded[owned_ids[i]] = (uint32_t)nl & 0x7fffffffu;
  } else {
    keep[i] = 0;
  }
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

__global__ void k_map_hub_pins(int64_t tot_pins, int n_hubs, int n, int n_new,
                               const int* __restrict__ map, const int64_t* __restrict__ hub_ptr,
                               const int* __restrict__ hub_data, uint64_t* __restrict__ out_keys) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi < 0) return;
  int v = hub_data[p];
  int m = (v >= 0 && v < n) ? map[v] : -1;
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
                                const int* __restrict__ hub_ids,
                                const int64_t* __restrict__ hub_ptr,
                                const int* __restrict__ net_owner, int* __restrict__ send_cnt,
                                int* __restrict__ loc_cnt) {
  extern __shared__ int sm[];
  int tid = threadIdx.x;
  for (int r = tid; r <= nranks; r += blockDim.x) sm[r] = 0;
  __syncthreads();

  int64_t p = (int64_t)blockIdx.x * blockDim.x + tid;
  int fi = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (fi >= 0) {
    int dest = net_owner[hub_ids[fi]];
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
                               const int* __restrict__ hub_data, const int* __restrict__ net_owner,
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
    dest = net_owner[e];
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

__global__ void k_asm_mark_runs(int64_t n_uniq, int hub_cap, bool fanout,
                                const uint64_t* __restrict__ uniq, int* __restrict__ unsh_flag,
                                int* __restrict__ run_sz_arr,
                                uint32_t* __restrict__ net_size_sharded) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq) return;
  uint32_t e = (uint32_t)(uniq[pos] >> 32);
  if (pos > 0 && (uint32_t)(uniq[pos - 1] >> 32) == e) {
    unsh_flag[pos] = 0;
    return;
  }
  int64_t end = pos + 1;
  while (end < n_uniq && (uint32_t)(uniq[end] >> 32) == e) ++end;
  int sz = (int)(end - pos);
  bool shard = fanout && (sz > hub_cap);
  net_size_sharded[e] = ((uint32_t)sz & 0x7fffffffu) | (shard ? 0x80000000u : 0u);
  if (!shard && sz > 1) {
    unsh_flag[pos] = 1;
    run_sz_arr[pos] = sz;
  } else {
    unsh_flag[pos] = 0;
  }
}

__global__ void k_emit_unsharded_meta(int64_t n_uniq, const int* __restrict__ unsh_flag,
                                      const int64_t* __restrict__ unsh_slot_ptr,
                                      const uint64_t* __restrict__ uniq,
                                      const int* __restrict__ run_sz_arr,
                                      int* __restrict__ unsh_ids, int* __restrict__ unsh_len,
                                      int64_t* __restrict__ unsh_src_start) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || !unsh_flag[pos]) return;
  int slot = (int)unsh_slot_ptr[pos];
  unsh_ids[slot] = (int)(uint32_t)(uniq[pos] >> 32);
  unsh_len[slot] = run_sz_arr[pos];
  unsh_src_start[slot] = pos;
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

__global__ void k_shift_ptr(int n, int64_t base, const int64_t* __restrict__ in,
                            int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = base + in[i];
}

__global__ void k_prune_hubs_mark(int n_hubs, int nnets, const int* __restrict__ hub_ids,
                                  const int64_t* __restrict__ hub_ptr,
                                  const uint32_t* __restrict__ net_size_sharded,
                                  int* __restrict__ keep, int* __restrict__ frag_len) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hubs) return;
  int e = hub_ids[i];
  int len = (int)(hub_ptr[i + 1] - hub_ptr[i]);
  bool ok = (e >= 0 && e < nnets && len > 0);
  if (ok) {
    uint32_t sz_sh = net_size_sharded[e];
    ok = ((int)(sz_sh & 0x7fffffffu) > 1) && ((sz_sh & 0x80000000u) != 0);
  }
  keep[i] = ok ? 1 : 0;
  frag_len[i] = ok ? len : 0;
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
    int n_owned, int rank, bool unit_net_w, const int* __restrict__ net_w,
    const int* __restrict__ owned_ids, const uint64_t* __restrict__ hash,
    const int* __restrict__ dest, const int* __restrict__ len, int* __restrict__ kept_cur,
    uint64_t* __restrict__ kept_hash, int* __restrict__ kept_w, int* __restrict__ kept_len,
    int* __restrict__ kept_src, int* __restrict__ ship_cur, int* __restrict__ ship_meta,
    int* __restrict__ ship_len, int* __restrict__ ship_src) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int d = dest[i];
  if (d < 0) return;
  int e = owned_ids[i];
  int w = unit_net_w ? 1 : net_w[e];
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

__global__ void k_mark_surviving_hubs(int old_nnets, const uint32_t* __restrict__ net_size_sharded,
                                      int* __restrict__ hub_keep) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= old_nnets) return;
  uint32_t sz_sh = net_size_sharded[e];
  hub_keep[e] = (((sz_sh & 0x80000000u) != 0) && ((int)(sz_sh & 0x7fffffffu) > 1)) ? 1 : 0;
}

__global__ void k_copy_hub_meta(int old_nnets, int total_owned, const int* __restrict__ hub_keep,
                                const int64_t* __restrict__ hub_slot_ptr, bool unit_net_w,
                                const int* __restrict__ old_w,
                                const uint32_t* __restrict__ old_sz_sh,
                                const int* __restrict__ old_owner, int* __restrict__ new_w,
                                uint32_t* __restrict__ new_sz_sh, int* __restrict__ new_owner) {
  int oe = blockIdx.x * blockDim.x + threadIdx.x;
  if (oe >= old_nnets || !hub_keep[oe]) return;
  int ne = total_owned + (int)hub_slot_ptr[oe];
  new_w[ne] = unit_net_w ? 1 : old_w[oe];
  new_sz_sh[ne] = old_sz_sh[oe];
  new_owner[ne] = old_owner[oe];
}

__global__ void k_remap_local_hub_mark(int n_hubs, int old_nnets, int total_owned,
                                       const int* __restrict__ old_hub_ids,
                                       const int64_t* __restrict__ old_hub_ptr,
                                       const int* __restrict__ hub_keep,
                                       const int64_t* __restrict__ hub_slot_ptr,
                                       int* __restrict__ keep, int* __restrict__ out_new_id,
                                       int* __restrict__ out_len) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hubs) return;
  int oe = old_hub_ids[i];
  if (oe >= 0 && oe < old_nnets && hub_keep[oe]) {
    keep[i] = 1;
    out_new_id[i] = total_owned + (int)hub_slot_ptr[oe];
    out_len[i] = (int)(old_hub_ptr[i + 1] - old_hub_ptr[i]);
  } else {
    keep[i] = 0;
    out_new_id[i] = -1;
    out_len[i] = 0;
  }
}

__global__ void k_len_to_sz_sh_u32(int n, const int* __restrict__ len,
                                   uint32_t* __restrict__ sz_sh) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int l = len[i];
    sz_sh[i] = (uint32_t)(l > 0 ? l : 0) & 0x7fffffffu;
  }
}

// ---------- Replicate coarsest graph kernels ----------

__global__ void k_clear_sharded_bit(int nnets, const uint32_t* __restrict__ in_sz_sh,
                                    uint32_t* __restrict__ out_sz_sh) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nnets) out_sz_sh[e] = in_sz_sh[e] & 0x7fffffffu;
}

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

bool compact_csr_nets(cudaStream_t st, int n_segs, const int* d_keep, const int* d_new_ids_in,
                      const int* d_new_len_in, const int64_t* d_old_ptr, const int* d_old_data,
                      gpu::DevBuf<int>* out_ids, gpu::DevBuf<int64_t>* out_ptr,
                      gpu::DevBuf<int>* out_data) {
  ScratchBuf<int64_t> keep_slot_ptr;
  int64_t n_keep64 = 0;
  if (!build_csr_ptr_from_i32(st, d_keep, n_segs, &keep_slot_ptr, &n_keep64)) return false;
  int n_keep = (int)n_keep64;
  if (n_keep == 0) {
    out_ids->reset();
    out_ptr->reset();
    out_data->reset();
    return true;
  }

  ScratchBuf<int> compact_len, src_idx;
  if (!out_ids->ensure((size_t)n_keep) || !compact_len.ensure((size_t)n_keep, st) ||
      !src_idx.ensure((size_t)n_keep, st)) {
    return false;
  }
  k_compact_meta<<<grid_for(n_segs), kBlockSize, 0, st>>>(n_segs, d_keep, keep_slot_ptr.ptr,
                                                          d_new_ids_in, d_new_len_in, out_ids->ptr,
                                                          compact_len.ptr, src_idx.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;

  int64_t tot_pins = 0;
  if (!build_csr_ptr_from_i32(st, compact_len.ptr, n_keep, out_ptr, &tot_pins)) return false;
  if (tot_pins == 0) {
    out_data->reset();
    return true;
  }
  if (!out_data->ensure((size_t)tot_pins)) return false;
  return pack_subset_pins(st, tot_pins, n_keep, src_idx.ptr, d_old_ptr, d_old_data, out_ptr->ptr,
                          out_data->ptr);
}

}  // namespace

namespace gpu {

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
    return g->inc_ptr.upload(zeros);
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
    return g->inc_ptr.upload(zeros);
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
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_remap_graph(const DeviceComm& dc, const DeviceDistGraph& g, const DevBuf<int>& d_map,
                        int n_new, const DevBuf<int>& d_v0_new, const DevBuf<int>& d_vw_new,
                        bool fanout, bool build_inc, DeviceDistGraph* out) {
  if (!out || n_new < 0 || d_map.len != (size_t)g.n || d_v0_new.len != (size_t)dc.nranks + 1 ||
      d_vw_new.len != (size_t)n_new) {
    return false;
  }
  cudaStream_t st = dc.stream;

  int new_v_lo = 0, new_v_hi = 0, new_loc = 0;
  if (!fetch_v_range(st, d_v0_new, dc.rank, &new_v_lo, &new_v_hi, &new_loc)) return false;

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

  if (!o.v0.ensure(d_v0_new.len) || !o.vw.ensure(d_vw_new.len) ||
      !o.net_owner.ensure(g.net_owner.len) || !o.net_size_sharded.ensure((size_t)o.nnets) ||
      cudaMemcpyAsync(o.v0.ptr, d_v0_new.ptr, d_v0_new.len * sizeof(int), cudaMemcpyDeviceToDevice,
                      st) != cudaSuccess ||
      cudaMemcpyAsync(o.vw.ptr, d_vw_new.ptr, d_vw_new.len * sizeof(int), cudaMemcpyDeviceToDevice,
                      st) != cudaSuccess ||
      cudaMemcpyAsync(o.net_owner.ptr, g.net_owner.ptr, g.net_owner.len * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaMemsetAsync(o.net_size_sharded.ptr, 0, (size_t)o.nnets * sizeof(uint32_t), st) !=
          cudaSuccess) {
    return false;
  }
  if (!o.unit_net_w && g.net_w.len > 0) {
    if (!o.net_w.ensure(g.net_w.len) ||
        cudaMemcpyAsync(o.net_w.ptr, g.net_w.ptr, g.net_w.len * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }

  // Step 1: Remap & deduplicate owned small nets in HBM
  DevBuf<int> rem_owned_ids, rem_owned_data;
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
        n_owned, g.n, o.n, d_map.ptr, g.owned_ptr.ptr, g.owned_data.ptr, d_new_len.ptr,
        d_tmp_pins.ptr, d_has_ovf.ptr);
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
          tot_owned_pins, n_owned, g.n, o.n, d_map.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
          d_new_len.ptr, d_ovf_keys.ptr);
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
    k_owned_mark_keep_and_sz<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.owned_ids.ptr, d_new_len.ptr, d_keep.ptr, o.net_size_sharded.ptr);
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

  // Step 2: Remap & locally deduplicate local sharded hub fragments
  ScratchBuf<int> rem_hub_ids, rem_hub_data;
  ScratchBuf<int64_t> rem_hub_ptr;
  int n_hubs = (int)g.hub_ids.len;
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
          tot_hp, n_hubs, g.n, o.n, d_map.ptr, g.hub_ptr.ptr, g.hub_data.ptr, d_hkeys.ptr);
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

  // Step 3: Assemble hub fragments at net_owner(e) to update (size, sharded) & unshard shrunk hubs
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
        rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ids.ptr, rem_hub_ptr.ptr, o.net_owner.ptr,
        d_send_cnt.ptr, d_loc_cnt.ptr);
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
        rem_tot_hp, n_hubs, dc.rank, dc.nranks, rem_hub_ids.ptr, rem_hub_ptr.ptr, rem_hub_data.ptr,
        o.net_owner.ptr, d_loc_cur.ptr, d_loc_asm_keys.ptr, d_send_cur.ptr, d_send_buf.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  DevBuf<int> d_recv_buf(dc);
  std::vector<int> recv_counts;
  if (!device_alltoallv(dc, d_send_buf, send_counts, d_recv_buf, recv_counts)) return false;
  d_send_buf.reset();

  int64_t rem_asm_cnt = (int64_t)(d_recv_buf.len / 2);
  int64_t tot_asm_cnt = (int64_t)loc_asm_cnt + rem_asm_cnt;

  DevBuf<int> unsh_ids, unsh_data;
  DevBuf<int64_t> unsh_ptr;
  if (tot_asm_cnt > 0) {
    ScratchBuf<uint64_t> d_all_asm, d_asm_uniq;
    if (!d_all_asm.ensure((size_t)tot_asm_cnt, st)) return false;
    if (loc_asm_cnt > 0 &&
        cudaMemcpyAsync(d_all_asm.ptr, d_loc_asm_keys.ptr, (size_t)loc_asm_cnt * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    d_loc_asm_keys.reset();
    if (rem_asm_cnt > 0) {
      k_unpack_epin_keys<<<grid_for(rem_asm_cnt), kBlockSize, 0, st>>>(rem_asm_cnt, d_recv_buf.ptr,
                                                                       d_all_asm.ptr + loc_asm_cnt);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_recv_buf.reset();

    int64_t n_asm_uniq = 0;
    if (!cub_sort_unique_u64(st, tot_asm_cnt, d_all_asm.ptr, &d_asm_uniq, &n_asm_uniq)) {
      return false;
    }
    d_all_asm.reset();

    if (n_asm_uniq > 0) {
      ScratchBuf<int> unsh_flag, run_sz;
      ScratchBuf<int64_t> unsh_slot_ptr;
      if (!unsh_flag.ensure((size_t)n_asm_uniq, st) || !run_sz.ensure((size_t)n_asm_uniq, st)) {
        return false;
      }
      k_asm_mark_runs<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
          n_asm_uniq, o.hub_cap, fanout, d_asm_uniq.ptr, unsh_flag.ptr, run_sz.ptr,
          o.net_size_sharded.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;

      int64_t n_unsh64 = 0;
      if (!build_csr_ptr_from_i32(st, unsh_flag.ptr, (int)n_asm_uniq, &unsh_slot_ptr, &n_unsh64)) {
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
        k_emit_unsharded_meta<<<grid_for(n_asm_uniq), kBlockSize, 0, st>>>(
            n_asm_uniq, unsh_flag.ptr, unsh_slot_ptr.ptr, d_asm_uniq.ptr, run_sz.ptr, unsh_ids.ptr,
            unsh_len.ptr, unsh_src_start.ptr);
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
    }
  } else {
    d_loc_asm_keys.reset();
    d_recv_buf.reset();
  }

  // Step 4: Concatenate surviving owned nets + newly unsharded formerly-hub nets
  size_t n_rem_own = rem_owned_ids.len;
  size_t n_unsh = unsh_ids.len;
  if (n_unsh == 0) {
    o.owned_ids = std::move(rem_owned_ids);
    o.owned_ptr = std::move(rem_owned_ptr);
    o.owned_data = std::move(rem_owned_data);
  } else if (n_rem_own == 0) {
    o.owned_ids = std::move(unsh_ids);
    o.owned_ptr = std::move(unsh_ptr);
    o.owned_data = std::move(unsh_data);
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

  // Step 5: Sync exact global net_size_sharded via NCCL Max across ranks
  if (o.nnets > 0 && !device_allreduce_max(dc, o.net_size_sharded)) return false;

  // Step 6: Prune hub fragments whose net shrank to <= 1, unsharded, or became locally empty
  if (n_hubs > 0 && o.nnets > 0) {
    ScratchBuf<int> hub_keep, hub_frag_len;
    if (!hub_keep.ensure((size_t)n_hubs, st) || !hub_frag_len.ensure((size_t)n_hubs, st)) {
      return false;
    }
    k_prune_hubs_mark<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
        n_hubs, o.nnets, rem_hub_ids.ptr, rem_hub_ptr.ptr, o.net_size_sharded.ptr, hub_keep.ptr,
        hub_frag_len.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !compact_csr_nets(st, n_hubs, hub_keep.ptr, rem_hub_ids.ptr, hub_frag_len.ptr,
                          rem_hub_ptr.ptr, rem_hub_data.ptr, &o.hub_ids, &o.hub_ptr, &o.hub_data)) {
      return false;
    }
  }

  // Step 7: Compress unit weights & optionally rebuild incidence on GPU
  if (!compress_net_weights_gpu(st, &o)) return false;
  if (build_inc) {
    if (!device_build_incidence(dc, &o)) return false;
  } else {
    std::vector<int64_t> zeros((size_t)o.loc + 1, 0);
    if (!o.inc_ptr.upload(zeros)) return false;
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
        n_owned, dc.rank, g->unit_net_w, g->net_w.ptr, g->owned_ids.ptr, d_hash.ptr, d_dest.ptr,
        d_len.ptr, d_kept_cur.ptr, d_kept_hash.ptr, d_kept_w.ptr, d_kept_len.ptr, d_kept_src.ptr,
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

  int old_nnets = g->nnets;
  ScratchBuf<int> d_hub_keep;
  ScratchBuf<int64_t> d_hub_slot_ptr;
  int64_t total_hubs64 = 0;
  if (old_nnets > 0) {
    if (!d_hub_keep.ensure((size_t)old_nnets, st)) return false;
    k_mark_surviving_hubs<<<grid_for(old_nnets), kBlockSize, 0, st>>>(
        old_nnets, g->net_size_sharded.ptr, d_hub_keep.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_hub_keep.ptr, old_nnets, &d_hub_slot_ptr, &total_hubs64)) {
      return false;
    }
  }
  int total_hubs = (int)total_hubs64;
  int nnets_new = total_owned + total_hubs;

  // Step 6: Remap local hub_ids -> [total_owned .. nnets_new) and compact fragments if needed
  int n_hubs = (int)g->hub_ids.len;
  if (n_hubs > 0 && old_nnets > 0) {
    ScratchBuf<int> d_hkeep, d_hnew_id, d_hlen;
    DevBuf<int> nh_ids, nh_data;
    DevBuf<int64_t> nh_ptr;
    if (!d_hkeep.ensure((size_t)n_hubs, st) || !d_hnew_id.ensure((size_t)n_hubs, st) ||
        !d_hlen.ensure((size_t)n_hubs, st)) {
      return false;
    }
    k_remap_local_hub_mark<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
        n_hubs, old_nnets, total_owned, g->hub_ids.ptr, g->hub_ptr.ptr, d_hub_keep.ptr,
        d_hub_slot_ptr.ptr, d_hkeep.ptr, d_hnew_id.ptr, d_hlen.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !compact_csr_nets(st, n_hubs, d_hkeep.ptr, d_hnew_id.ptr, d_hlen.ptr, g->hub_ptr.ptr,
                          g->hub_data.ptr, &nh_ids, &nh_ptr, &nh_data)) {
      return false;
    }
    g->hub_ids = std::move(nh_ids);
    g->hub_ptr = std::move(nh_ptr);
    g->hub_data = std::move(nh_data);
  } else {
    g->hub_ids.reset();
    g->hub_ptr.reset();
    g->hub_data.reset();
  }

  // Step 7: Sync compacted global net metadata (net_w, net_size_sharded, net_owner) via NCCL
  DevBuf<int> new_w, new_owner;
  DevBuf<uint32_t> new_sz_sh;
  if (total_owned > 0) {
    DevBuf<uint32_t> d_out_sz_u32(dc);
    DevBuf<int> d_loc_owner(dc);
    if (!d_out_sz_u32.ensure((size_t)local_owned) || !d_loc_owner.ensure((size_t)local_owned)) {
      return false;
    }
    if (local_owned > 0) {
      k_len_to_sz_sh_u32<<<grid_for(local_owned), kBlockSize, 0, st>>>(local_owned, d_out_len.ptr,
                                                                       d_out_sz_u32.ptr);
      k_fill_const<<<grid_for(local_owned), kBlockSize, 0, st>>>(local_owned, dc.rank,
                                                                 d_loc_owner.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }

    DevBuf<int> owned_w_all, owned_owner_all;
    DevBuf<uint32_t> owned_sz_all;
    if (!device_allgatherv(dc, d_out_w, owned_w_all) ||
        !device_allgatherv(dc, d_out_sz_u32, owned_sz_all) ||
        !device_allgatherv(dc, d_loc_owner, owned_owner_all)) {
      return false;
    }

    if (total_hubs == 0) {
      new_w = std::move(owned_w_all);
      new_sz_sh = std::move(owned_sz_all);
      new_owner = std::move(owned_owner_all);
    } else {
      if (!new_w.ensure((size_t)nnets_new) || !new_sz_sh.ensure((size_t)nnets_new) ||
          !new_owner.ensure((size_t)nnets_new) ||
          cudaMemcpyAsync(new_w.ptr, owned_w_all.ptr, (size_t)total_owned * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(new_sz_sh.ptr, owned_sz_all.ptr, (size_t)total_owned * sizeof(uint32_t),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(new_owner.ptr, owned_owner_all.ptr, (size_t)total_owned * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
  } else if (nnets_new > 0) {
    if (!new_w.ensure((size_t)nnets_new) || !new_sz_sh.ensure((size_t)nnets_new) ||
        !new_owner.ensure((size_t)nnets_new)) {
      return false;
    }
  }

  if (total_hubs > 0 && old_nnets > 0) {
    k_copy_hub_meta<<<grid_for(old_nnets), kBlockSize, 0, st>>>(
        old_nnets, total_owned, d_hub_keep.ptr, d_hub_slot_ptr.ptr, g->unit_net_w, g->net_w.ptr,
        g->net_size_sharded.ptr, g->net_owner.ptr, new_w.ptr, new_sz_sh.ptr, new_owner.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  g->nnets = nnets_new;
  g->unit_net_w = false;
  g->net_w = std::move(new_w);
  g->net_size_sharded = std::move(new_sz_sh);
  g->net_owner = std::move(new_owner);

  if (!compress_net_weights_gpu(st, g)) return false;

  g->has_ghosts = false;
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

  auto copy_buf = [st](const DevBuf<int>& src, DevBuf<int>* dst) -> bool {
    if (src.len == 0) return true;
    return dst->ensure(src.len) && cudaMemcpyAsync(dst->ptr, src.ptr, src.len * sizeof(int),
                                                   cudaMemcpyDeviceToDevice, st) == cudaSuccess;
  };
  if (!copy_buf(g.vw, &rep.vw) || !copy_buf(g.part, &rep.part) ||
      !copy_buf(g.comm_id, &rep.comm_id)) {
    return false;
  }
  if (!g.unit_net_w && !copy_buf(g.net_w, &rep.net_w)) return false;

  if (g.nnets > 0) {
    if (!rep.net_owner.ensure((size_t)g.nnets) ||
        cudaMemsetAsync(rep.net_owner.ptr, 0, (size_t)g.nnets * sizeof(int), st) != cudaSuccess ||
        !rep.net_size_sharded.ensure((size_t)g.nnets)) {
      return false;
    }
    k_clear_sharded_bit<<<grid_for(g.nnets), kBlockSize, 0, st>>>(g.nnets, g.net_size_sharded.ptr,
                                                                  rep.net_size_sharded.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Step 1: Allgather all owned small nets across ranks
  int loc_owned = (int)g.owned_ids.len;
  DevBuf<int> d_loc_olen(dc);
  if (!d_loc_olen.ensure((size_t)loc_owned)) return false;
  if (loc_owned > 0) {
    k_ptr_to_len_i32<<<grid_for(loc_owned), kBlockSize, 0, st>>>(loc_owned, g.owned_ptr.ptr,
                                                                 d_loc_olen.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  DevBuf<int> d_all_oids, d_all_odata;
  DevBuf<int> d_all_olen(dc);
  if (!device_allgatherv(dc, g.owned_ids, d_all_oids) ||
      !device_allgatherv(dc, d_loc_olen, d_all_olen) ||
      !device_allgatherv(dc, g.owned_data, d_all_odata)) {
    return false;
  }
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
  ScratchBuf<int> d_h_ids, d_h_len, d_h_data;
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

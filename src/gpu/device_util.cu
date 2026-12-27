#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cub/cub.cuh>
#include <limits>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_util.cuh"

namespace {

using namespace gpu::detail;

__global__ void k_mark_remote_bits_util(int64_t n_pins, int n, int v_lo, int v_hi,
                                        const int* __restrict__ pins, uint32_t* __restrict__ bits) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n_pins) return;
  int v = pins[p];
  if (v < 0 || v >= n || (v >= v_lo && v < v_hi)) return;
  uint32_t widx = (uint32_t)v >> 5;
  uint32_t mask = 1u << ((uint32_t)v & 31u);
  if ((bits[widx] & mask) == 0u) atomicOr(&bits[widx], mask);
}

__global__ void k_word_popcnt_util(int n_words, const uint32_t* __restrict__ bits,
                                   int* __restrict__ word_cnt) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < n_words) word_cnt[w] = __popc(bits[w]);
}

__global__ void k_extract_bits_to_gids_util(int n_words, int n, const uint32_t* __restrict__ bits,
                                            const int64_t* __restrict__ word_off,
                                            int* __restrict__ out_gids) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= n_words) return;
  uint32_t word = bits[w];
  if (!word) return;
  int64_t pos = word_off[w];
  int base = w << 5;
  while (word) {
    int b = __ffs(word) - 1;
    int gid = base + b;
    if (gid < n) out_gids[pos++] = gid;
    word &= (word - 1u);
  }
}

__global__ void k_i32_to_i64_util(int64_t n, const int* __restrict__ in, int64_t* __restrict__ out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (int64_t)in[i];
}

__global__ void k_shift_i64_util(int n, int64_t base, const int64_t* __restrict__ in,
                                 int64_t* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = base + in[i];
}

__global__ void k_fill_iota_util(int n, int offset, int* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = offset + i;
}

__global__ void k_fill_const_util(int n, int val, int* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

__global__ void k_gather_i32_util(int n, const int* __restrict__ idx, const int* __restrict__ src,
                                  int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[idx[i]];
}

__global__ void k_scatter_i32_util(int n, const int* __restrict__ idx, const int* __restrict__ vals,
                                   int* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int p = idx[i];
  if (p >= 0) dst[p] = vals[i];
}

__global__ void k_build_sorted_i32_bkt_util(int n_arr, int key_upper_excl, int bkt_num, int shift,
                                            const int* __restrict__ arr, int* __restrict__ bkt) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b > bkt_num) return;
  int64_t key = (int64_t)b << shift;
  bkt[b] = (b == bkt_num || key >= (int64_t)key_upper_excl)
               ? n_arr
               : dev_lower_bound_i32(arr, n_arr, (int)key);
}

__global__ void k_lookup_sorted_i32_util(int64_t count, int n_table, const int* __restrict__ table,
                                         const int* __restrict__ bkt, int bkt_num, int shift,
                                         const int* __restrict__ keys, int* __restrict__ out_idx) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int k = keys[i];
  int pos = dev_lower_bound_i32_bkt(table, n_table, k, bkt, bkt_num, shift);
  out_idx[i] = (pos < n_table && table[pos] == k) ? pos : -1;
}

__global__ void k_count_hi32_and_extract_lo32_util_nosmem(int64_t n, int nranks,
                                                           const uint64_t* __restrict__ pairs,
                                                           int64_t* __restrict__ rank_cnt,
                                                           int* __restrict__ out_lo) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t kv = pairs[i];
  int r = (int)(uint32_t)(kv >> 32);
  out_lo[i] = (int)(uint32_t)(kv & 0xffffffffULL);
  if (r >= 0 && r < nranks) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&rank_cnt[r]), 1ULL);
  }
}

__global__ void k_count_hi32_and_extract_lo32_util(int64_t n, int nranks,
                                                    const uint64_t* __restrict__ pairs,
                                                    int64_t* __restrict__ rank_cnt,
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
    if (c > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&rank_cnt[r]), (unsigned long long)c);
    }
  }
}

__global__ void k_emit_owner_idx_keys_util(int n, const int* __restrict__ owners,
                                           uint64_t* __restrict__ out_keys) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out_keys[i] = ((uint64_t)(uint32_t)owners[i] << 32) | (uint32_t)i;
}

constexpr int64_t kPackTilePins = 4096;

__global__ void k_pack_subset_pins_util(int64_t tot_out_pins, int n_keep,
                                        const int* __restrict__ src_idx,
                                        const int64_t* __restrict__ old_ptr,
                                        const int* __restrict__ old_data,
                                        const int64_t* __restrict__ new_ptr,
                                        int* __restrict__ out_data) {
  __shared__ int sm_lo, sm_hi;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int nwarps = blockDim.x >> 5;
  int64_t p_lo = (int64_t)blockIdx.x * kPackTilePins;
  if (p_lo >= tot_out_pins || n_keep <= 0) return;
  int64_t p_hi = p_lo + kPackTilePins;
  if (p_hi > tot_out_pins) p_hi = tot_out_pins;
  if (tid == 0) sm_lo = dev_upper_bound_seg(new_ptr, n_keep, p_lo);
  if (tid == 1) sm_hi = dev_upper_bound_seg(new_ptr, n_keep, p_hi - 1);
  __syncthreads();
  int j_lo = sm_lo, j_hi = sm_hi;
  if (j_hi - j_lo < 8) {
    for (int j = j_lo; j <= j_hi; ++j) {
      int64_t nb = new_ptr[j], ne = new_ptr[j + 1];
      int64_t eb = (nb < p_lo) ? p_lo : nb;
      int64_t ee = (ne > p_hi) ? p_hi : ne;
      int64_t src_base = old_ptr[src_idx[j]] - nb;
      for (int64_t p = eb + tid; p < ee; p += blockDim.x) {
        out_data[p] = old_data[src_base + p];
      }
    }
  } else {
    for (int j = j_lo + wid; j <= j_hi; j += nwarps) {
      int64_t nb = new_ptr[j], ne = new_ptr[j + 1];
      int64_t eb = (nb < p_lo) ? p_lo : nb;
      int64_t ee = (ne > p_hi) ? p_hi : ne;
      if (eb >= ee) continue;
      int64_t src_base = old_ptr[src_idx[j]] - nb;
      for (int64_t p = eb + lane; p < ee; p += 32) {
        out_data[p] = old_data[src_base + p];
      }
    }
  }
}

__global__ void k_diff_rank_pin_counts_util(int nranks, int rank,
                                            const int* __restrict__ rank_net_cnt,
                                            const int* __restrict__ ship_net_disp,
                                            const int64_t* __restrict__ ship_off,
                                            int64_t* __restrict__ out_pin_cnt) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= nranks) return;
  if (r == rank || rank_net_cnt[r] <= 0) {
    out_pin_cnt[r] = 0;
    return;
  }
  int s = ship_net_disp[r];
  int e = s + rank_net_cnt[r];
  out_pin_cnt[r] = ship_off[e] - ship_off[s];
}

__global__ void k_count_remote_pins_util(int64_t n_pins, int n, int v_lo, int v_hi,
                                         const int* __restrict__ pins,
                                         int64_t* __restrict__ out_cnt) {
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
    if (tid == 0 && s > 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(out_cnt), (unsigned long long)s);
    }
  }
}

__global__ void k_pack_remote_pins_util(int64_t n_pins, int n, int v_lo, int v_hi,
                                        const int* __restrict__ pins, int64_t* __restrict__ cur,
                                        int* __restrict__ out_rem) {
  __shared__ int sm_cnt;
  __shared__ int64_t sm_base;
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
  if (threadIdx.x == 0) {
    sm_base = (sm_cnt > 0)
                  ? (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(cur),
                                       (unsigned long long)sm_cnt)
                  : 0LL;
  }
  __syncthreads();
  if (lpos >= 0) out_rem[sm_base + lpos] = v;
}

__global__ void k_check_non_unit_w_util(int n, const int* __restrict__ w, int* __restrict__ flag) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && w[i] != 1) atomicExch(flag, 1);
}

__global__ void k_mark_u64_hi32_runs_util(int64_t n_uniq, const uint64_t* __restrict__ uniq,
                                          int* __restrict__ run_flag) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq) return;
  uint32_t e = (uint32_t)(uniq[pos] >> 32);
  run_flag[pos] = (pos == 0 || (uint32_t)(uniq[pos - 1] >> 32) != e) ? 1 : 0;
}

__global__ void k_emit_u64_hi32_ptr_util(int64_t n_uniq, const int* __restrict__ run_flag,
                                         const int64_t* __restrict__ slot_ptr,
                                         const uint64_t* __restrict__ uniq,
                                         int* __restrict__ out_ids, int64_t* __restrict__ out_ptr) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_uniq || !run_flag[pos]) return;
  int slot = (int)slot_ptr[pos];
  out_ids[slot] = (int)(uint32_t)(uniq[pos] >> 32);
  out_ptr[slot] = pos;
}

__global__ void k_extract_low32_util(int64_t n, const uint64_t* __restrict__ uniq,
                                     int* __restrict__ out_pins) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p < n) out_pins[p] = (int)(uint32_t)(uniq[p] & 0xffffffffULL);
}

bool build_csr_ptr_raw(cudaStream_t st, const int* d_counts, int64_t n, int64_t* out_ptr,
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

}  // namespace

namespace gpu {
namespace detail {

bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int64_t n,
                            DevBuf<int64_t>* out_ptr, int64_t* total_out) {
  if (!out_ptr->ensure((size_t)n + 1)) return false;
  return build_csr_ptr_raw(st, d_counts, n, out_ptr->ptr, total_out);
}

bool build_csr_ptr_from_i32(cudaStream_t st, const int* d_counts, int64_t n,
                            ScratchBuf<int64_t>* out_ptr, int64_t* total_out) {
  if (!out_ptr->ensure((size_t)n + 1, st)) return false;
  return build_csr_ptr_raw(st, d_counts, n, out_ptr->ptr, total_out);
}

static bool cub_sort_unique_i32_impl(cudaStream_t st, int64_t count, const int* d_keys,
                                     ScratchBuf<int>* d_keys_io, ScratchBuf<int>* d_uniq,
                                     int64_t* out_nuniq, bool trim_negative) {
  if (count <= 0) {
    if (d_keys_io) d_keys_io->reset();
    d_uniq->reset();
    *out_nuniq = 0;
    return true;
  }
  int64_t n = count;

  ScratchBuf<int> d_sorted;
  ScratchBuf<int64_t> d_nuniq;
  if (!d_sorted.ensure((size_t)n, st) || !d_nuniq.ensure(1, st)) {
    return false;
  }
  size_t b_sort = 0, b_uniq = 0;
  if (d_keys_io && d_keys_io != d_uniq) {
    if (d_keys_io->stream && d_keys_io->stream != st &&
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    cub::DoubleBuffer<int> d_buf(d_keys_io->ptr, d_sorted.ptr);
    if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_buf, n, 0, 32, st) != cudaSuccess) {
      return false;
    }
    ScratchBuf<uint8_t> d_tmp;
    if (!d_tmp.ensure(std::max<size_t>(1, b_sort), st) ||
        cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_buf, n, 0, 32, st) != cudaSuccess) {
      return false;
    }
    const bool in_is_cur = (d_buf.Current() == d_keys_io->ptr);
    int* sorted_ptr = in_is_cur ? d_keys_io->ptr : d_sorted.ptr;
    int* uniq_ptr = in_is_cur ? d_sorted.ptr : d_keys_io->ptr;
    if (cub::DeviceSelect::Unique(nullptr, b_uniq, sorted_ptr, uniq_ptr, d_nuniq.ptr, n, st) !=
            cudaSuccess ||
        !d_tmp.ensure(std::max<size_t>(1, b_uniq), st) ||
        cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, sorted_ptr, uniq_ptr, d_nuniq.ptr, n, st) !=
            cudaSuccess) {
      return false;
    }
    d_tmp.reset();
    if (in_is_cur) {
      *d_uniq = std::move(d_sorted);
      d_keys_io->reset();
    } else {
      *d_uniq = std::move(*d_keys_io);
      d_sorted.reset();
    }
  } else {
    if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_keys, d_sorted.ptr, n, 0, 32, st) !=
        cudaSuccess) {
      return false;
    }
    ScratchBuf<uint8_t> d_tmp;
    if (!d_tmp.ensure(std::max<size_t>(1, b_sort), st)) return false;
    if (cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_keys, d_sorted.ptr, n, 0, 32, st) !=
        cudaSuccess) {
      return false;
    }
    // Drop unsorted input keys before allocating the unique output buffer.
    if (d_keys_io) {
      if (d_keys_io->stream && d_keys_io->stream != st &&
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      d_keys_io->reset();
    }
    if (!d_uniq->ensure((size_t)n, st) ||
        cub::DeviceSelect::Unique(nullptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n, st) !=
            cudaSuccess ||
        !d_tmp.ensure(std::max<size_t>(1, b_uniq), st) ||
        cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, n,
                                  st) != cudaSuccess) {
      return false;
    }
    d_sorted.reset();
    d_tmp.reset();
  }
  int64_t n_uniq = 0;
  if (cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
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
      std::vector<int> h_u((size_t)n_uniq);
      if (cudaMemcpyAsync(h_u.data(), d_uniq->ptr, (size_t)n_uniq * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      size_t skip = 0;
      while (skip < h_u.size() && h_u[skip] < 0) ++skip;
      n_uniq = (int64_t)(h_u.size() - skip);
      if (n_uniq > 0 &&
          (cudaMemcpyAsync(d_uniq->ptr, h_u.data() + skip, (size_t)n_uniq * sizeof(int),
                           cudaMemcpyHostToDevice, st) != cudaSuccess ||
           cudaStreamSynchronize(st) != cudaSuccess)) {
        return false;
      }
    }
  }
  d_uniq->len = (size_t)n_uniq;
  *out_nuniq = n_uniq;
  return true;
}

bool cub_sort_unique_i32(cudaStream_t st, int64_t count, const int* d_keys,
                         ScratchBuf<int>* d_uniq, int64_t* out_nuniq, bool trim_negative) {
  return cub_sort_unique_i32_impl(st, count, d_keys, nullptr, d_uniq, out_nuniq, trim_negative);
}

bool cub_sort_unique_i32(cudaStream_t st, ScratchBuf<int>* d_keys_io, ScratchBuf<int>* d_uniq,
                         int64_t* out_nuniq, bool trim_negative) {
  int64_t count = d_keys_io ? (int64_t)d_keys_io->len : 0;
  const int* ptr = d_keys_io ? d_keys_io->ptr : nullptr;
  return cub_sort_unique_i32_impl(st, count, ptr, d_keys_io, d_uniq, out_nuniq, trim_negative);
}

static int clamp_sort_end_bit(int end_bit) {
  if (end_bit <= 0 || end_bit > 64) return 64;
  return end_bit;
}

// Radix end bit for keys (hi << 32) | lo. Multiple of 8, clamped to [40, 64].
int sort_end_bit_hi32(int64_t hi_count) {
  if (hi_count <= 0) return 64;
  if (hi_count == 1) return 40;
  unsigned bits = 64u - (unsigned)__builtin_clzll((unsigned long long)(hi_count - 1));
  int need = 32 + (int)bits;
  int end = (need + 7) & ~7;
  if (end < 40) end = 40;
  if (end > 64) end = 64;
  return end;
}

static bool cub_sort_unique_u64_impl(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                                     ScratchBuf<uint64_t>* d_keys_io, ScratchBuf<uint64_t>* d_uniq,
                                     int64_t* out_nuniq, bool trim_invalid, int end_bit) {
  if (count <= 0) {
    if (d_keys_io) d_keys_io->reset();
    d_uniq->reset();
    *out_nuniq = 0;
    return true;
  }
  end_bit = clamp_sort_end_bit(end_bit);

  ScratchBuf<uint64_t> d_sorted;
  ScratchBuf<int64_t> d_nuniq;
  if (!d_sorted.ensure((size_t)count, st) || !d_nuniq.ensure(1, st)) return false;

  size_t b_sort = 0, b_uniq = 0;
  if (d_keys_io && d_keys_io != d_uniq) {
    if (d_keys_io->stream && d_keys_io->stream != st &&
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    cub::DoubleBuffer<uint64_t> d_buf(d_keys_io->ptr, d_sorted.ptr);
    if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_buf, count, 0, end_bit, st) !=
        cudaSuccess) {
      return false;
    }
    ScratchBuf<uint8_t> d_tmp;
    if (!d_tmp.ensure(std::max<size_t>(1, b_sort), st) ||
        cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_buf, count, 0, end_bit, st) !=
            cudaSuccess) {
      return false;
    }
    const bool in_is_cur = (d_buf.Current() == d_keys_io->ptr);
    uint64_t* sorted_ptr = in_is_cur ? d_keys_io->ptr : d_sorted.ptr;
    uint64_t* uniq_ptr = in_is_cur ? d_sorted.ptr : d_keys_io->ptr;
    if (cub::DeviceSelect::Unique(nullptr, b_uniq, sorted_ptr, uniq_ptr, d_nuniq.ptr, count, st) !=
            cudaSuccess ||
        !d_tmp.ensure(std::max<size_t>(1, b_uniq), st) ||
        cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, sorted_ptr, uniq_ptr, d_nuniq.ptr, count,
                                  st) != cudaSuccess) {
      return false;
    }
    d_tmp.reset();
    if (in_is_cur) {
      *d_uniq = std::move(d_sorted);
      d_keys_io->reset();
    } else {
      *d_uniq = std::move(*d_keys_io);
      d_sorted.reset();
    }
  } else {
    if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_keys, d_sorted.ptr, count, 0, end_bit,
                                       st) != cudaSuccess) {
      return false;
    }
    ScratchBuf<uint8_t> d_tmp;
    if (!d_tmp.ensure(std::max<size_t>(1, b_sort), st)) return false;
    if (cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_keys, d_sorted.ptr, count, 0, end_bit,
                                       st) != cudaSuccess) {
      return false;
    }
    // Drop the unsorted keys before allocating the unique output.
    if (d_keys_io) {
      if (d_keys_io->stream && d_keys_io->stream != st &&
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      d_keys_io->reset();
    }
    if (!d_uniq->ensure((size_t)count, st) ||
        cub::DeviceSelect::Unique(nullptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, count,
                                  st) != cudaSuccess ||
        !d_tmp.ensure(std::max<size_t>(1, b_uniq), st) ||
        cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_sorted.ptr, d_uniq->ptr, d_nuniq.ptr, count,
                                  st) != cudaSuccess) {
      return false;
    }
    d_sorted.reset();
    d_tmp.reset();
  }

  int64_t n_uniq = 0;
  if (cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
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
  *out_nuniq = n_uniq;
  return true;
}

bool cub_sort_unique_u64(cudaStream_t st, int64_t count, const uint64_t* d_keys,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq, bool trim_invalid) {
  return cub_sort_unique_u64_impl(st, count, d_keys, nullptr, d_uniq, out_nuniq, trim_invalid, 64);
}

bool cub_sort_unique_u64(cudaStream_t st, ScratchBuf<uint64_t>* d_keys_io,
                         ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq, bool trim_invalid) {
  int64_t count = d_keys_io ? (int64_t)d_keys_io->len : 0;
  const uint64_t* ptr = d_keys_io ? d_keys_io->ptr : nullptr;
  return cub_sort_unique_u64_impl(st, count, ptr, d_keys_io, d_uniq, out_nuniq, trim_invalid, 64);
}

bool cub_sort_unique_u64_endbit(cudaStream_t st, ScratchBuf<uint64_t>* d_keys_io,
                                ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                                bool trim_invalid, int end_bit) {
  int64_t count = d_keys_io ? (int64_t)d_keys_io->len : 0;
  const uint64_t* ptr = d_keys_io ? d_keys_io->ptr : nullptr;
  return cub_sort_unique_u64_impl(st, count, ptr, d_keys_io, d_uniq, out_nuniq, trim_invalid,
                                  end_bit);
}

bool cub_sort_u64_endbit(cudaStream_t st, int64_t count, const uint64_t* d_keys_in,
                         ScratchBuf<uint64_t>* d_keys_out, int end_bit) {
  if (count <= 0) {
    d_keys_out->reset();
    return true;
  }
  end_bit = clamp_sort_end_bit(end_bit);
  if (!d_keys_out->ensure((size_t)count, st)) return false;
  size_t b_sort = 0;
  if (cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_keys_in, d_keys_out->ptr, count, 0,
                                     end_bit, st) != cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, b_sort), st)) return false;
  return cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_keys_in, d_keys_out->ptr, count, 0,
                                        end_bit, st) == cudaSuccess;
}

bool extract_u64_lo32(cudaStream_t st, int64_t n, const uint64_t* d_in, int* d_out) {
  if (n <= 0) return true;
  k_extract_low32_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_in, d_out);
  return cudaGetLastError() == cudaSuccess;
}

bool cub_sort_pairs_u64_i32_endbit(cudaStream_t st, int n, const uint64_t* d_keys_in,
                                   ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                                   ScratchBuf<int>* d_vals_out, int end_bit) {
  if (n <= 0) {
    d_keys_out->reset();
    d_vals_out->reset();
    return true;
  }
  end_bit = clamp_sort_end_bit(end_bit);
  if (!d_keys_out->ensure((size_t)n, st) || !d_vals_out->ensure((size_t)n, st)) return false;
  size_t tmp_bytes = 0;
  if (cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_keys_in, d_keys_out->ptr, d_vals_in,
                                      d_vals_out->ptr, n, 0, end_bit, st) != cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, tmp_bytes), st)) return false;
  return cub::DeviceRadixSort::SortPairs(d_tmp.ptr, tmp_bytes, d_keys_in, d_keys_out->ptr, d_vals_in,
                                         d_vals_out->ptr, n, 0, end_bit, st) == cudaSuccess;
}

bool cub_sort_pairs_u64_i32_endbit(cudaStream_t st, int n, ScratchBuf<uint64_t>* d_keys_io,
                                   ScratchBuf<int>* d_vals_io, int end_bit) {
  if (n <= 0) {
    if (d_keys_io) d_keys_io->reset();
    if (d_vals_io) d_vals_io->reset();
    return true;
  }
  end_bit = clamp_sort_end_bit(end_bit);
  ScratchBuf<uint64_t> d_kalt;
  ScratchBuf<int> d_valt;
  if (!d_kalt.ensure((size_t)n, st) || !d_valt.ensure((size_t)n, st)) return false;
  cub::DoubleBuffer<uint64_t> d_kbuf(d_keys_io->ptr, d_kalt.ptr);
  cub::DoubleBuffer<int> d_vbuf(d_vals_io->ptr, d_valt.ptr);
  size_t tmp_bytes = 0;
  if (cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_kbuf, d_vbuf, n, 0, end_bit, st) !=
      cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, tmp_bytes), st) ||
      cub::DeviceRadixSort::SortPairs(d_tmp.ptr, tmp_bytes, d_kbuf, d_vbuf, n, 0, end_bit, st) !=
          cudaSuccess) {
    return false;
  }
  d_tmp.reset();
  if (d_kbuf.Current() == d_kalt.ptr) *d_keys_io = std::move(d_kalt);
  if (d_vbuf.Current() == d_valt.ptr) *d_vals_io = std::move(d_valt);
  return true;
}

bool cub_sort_pairs_u64_i32(cudaStream_t st, int n, const uint64_t* d_keys_in,
                            ScratchBuf<uint64_t>* d_keys_out, const int* d_vals_in,
                            ScratchBuf<int>* d_vals_out) {
  return cub_sort_pairs_u64_i32_endbit(st, n, d_keys_in, d_keys_out, d_vals_in, d_vals_out, 64);
}

bool fill_iota_i32(cudaStream_t st, int n, int offset, DevBuf<int>* out) {
  if (!out->ensure((size_t)n)) return false;
  if (n <= 0) return true;
  k_fill_iota_util<<<grid_for(n), kBlockSize, 0, st>>>(n, offset, out->ptr);
  return cudaGetLastError() == cudaSuccess;
}

bool fill_const_i32(cudaStream_t st, int n, int val, int* d_out) {
  if (n <= 0) return true;
  k_fill_const_util<<<grid_for(n), kBlockSize, 0, st>>>(n, val, d_out);
  return cudaGetLastError() == cudaSuccess;
}

bool i32_to_i64_arr(cudaStream_t st, int n, const int* d_in, int64_t* d_out) {
  if (n <= 0) return true;
  k_i32_to_i64_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_in, d_out);
  return cudaGetLastError() == cudaSuccess;
}

bool shift_i64_arr(cudaStream_t st, int n, int64_t base, const int64_t* d_in, int64_t* d_out) {
  if (n <= 0) return true;
  k_shift_i64_util<<<grid_for(n), kBlockSize, 0, st>>>(n, base, d_in, d_out);
  return cudaGetLastError() == cudaSuccess;
}

bool gather_i32(cudaStream_t st, int n, const int* d_idx, const int* d_src, int* d_dst) {
  if (n <= 0) return true;
  k_gather_i32_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_idx, d_src, d_dst);
  return cudaGetLastError() == cudaSuccess;
}

bool scatter_i32(cudaStream_t st, int n, const int* d_idx, const int* d_src, int* d_dst) {
  if (n <= 0) return true;
  k_scatter_i32_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_idx, d_src, d_dst);
  return cudaGetLastError() == cudaSuccess;
}

bool build_sorted_i32_buckets(cudaStream_t st, int n_arr, int key_upper_excl,
                              const int* d_arr, SortedI32Buckets* out) {
  out->bkt_num = 0;
  out->shift = 0;
  out->d_bkt.reset();
  if (n_arr < 4096 || !d_arr || key_upper_excl <= 0) return true;
  int bkt_num = 65536;
  if (n_arr >= 2097152 && key_upper_excl >= 1048576) {
    bkt_num = 1048576;
  } else if (n_arr >= 262144 && key_upper_excl >= 262144) {
    bkt_num = 262144;
  }
  int shift = 0;
  while (shift < 15 && ((int64_t)bkt_num << shift) < (int64_t)key_upper_excl) ++shift;
  if (!out->d_bkt.ensure((size_t)bkt_num + 1, st)) return false;
  k_build_sorted_i32_bkt_util<<<grid_for(bkt_num + 1), kBlockSize, 0, st>>>(
      n_arr, key_upper_excl, bkt_num, shift, d_arr, out->d_bkt.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  out->bkt_num = bkt_num;
  out->shift = shift;
  return true;
}

bool lookup_sorted_i32(cudaStream_t st, int64_t count, int n_table, const int* d_table,
                       const int* d_keys, int* d_out_idx) {
  if (count <= 0) return true;
  SortedI32Buckets bkt;
  if (count >= 65536 && n_table >= 4096 && d_table) {
    int ends[2] = {0, 0};
    if (cudaMemcpyAsync(&ends[0], d_table, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
        cudaMemcpyAsync(&ends[1], d_table + (n_table - 1), sizeof(int), cudaMemcpyDeviceToHost,
                        st) == cudaSuccess &&
        cudaStreamSynchronize(st) == cudaSuccess) {
      if (ends[0] >= 0 && ends[1] >= ends[0] && ends[1] < INT_MAX) {
        if (!build_sorted_i32_buckets(st, n_table, ends[1] + 1, d_table, &bkt)) return false;
      }
    }
  }
  k_lookup_sorted_i32_util<<<grid_for(count), kBlockSize, 0, st>>>(
      count, n_table, d_table, bkt.ptr(), bkt.bkt_num, bkt.shift, d_keys, d_out_idx);
  return cudaGetLastError() == cudaSuccess;
}

static int g_max_smem_ranks_override = -1;

int max_smem_ranks() {
  if (g_max_smem_ranks_override >= 0) return g_max_smem_ranks_override;
  static int cached = -2;
  if (cached == -2) {
    cached = 256;
    if (const char* env = std::getenv("DIST_PATOH_MAX_SMEM_RANKS"); env && env[0]) {
      cached = std::max(0, std::atoi(env));
    }
  }
  return cached;
}

void set_max_smem_ranks_override(int limit) { g_max_smem_ranks_override = limit; }

bool count_hi32_and_extract_lo32(cudaStream_t st, int64_t n, int nranks, const uint64_t* d_pairs,
                                 std::vector<int64_t>* out_cnt, int* d_out_lo) {
  out_cnt->assign((size_t)nranks, 0);
  if (n <= 0) return true;
  ScratchBuf<int64_t> d_rcnt;
  if (!d_rcnt.ensure((size_t)nranks, st) ||
      cudaMemsetAsync(d_rcnt.ptr, 0, (size_t)nranks * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (nranks <= max_smem_ranks()) {
    size_t sm = (size_t)std::max(1, nranks) * sizeof(int);
    if (!ensure_dyn_smem((const void*)k_count_hi32_and_extract_lo32_util, sm)) return false;
    k_count_hi32_and_extract_lo32_util<<<grid_for(n), kBlockSize, sm, st>>>(n, nranks, d_pairs,
                                                                            d_rcnt.ptr, d_out_lo);
  } else {
    k_count_hi32_and_extract_lo32_util_nosmem<<<grid_for(n), kBlockSize, 0, st>>>(
        n, nranks, d_pairs, d_rcnt.ptr, d_out_lo);
  }
  if (cudaGetLastError() != cudaSuccess) return false;
  return d_rcnt.download(*out_cnt);
}

bool order_by_owner_i32(cudaStream_t st, int n, int nranks, const int* d_owner,
                        ScratchBuf<int>* d_order, std::vector<int64_t>* out_cnt) {
  out_cnt->assign((size_t)nranks, 0);
  if (n <= 0) {
    d_order->reset();
    return true;
  }
  ScratchBuf<uint64_t> d_okeys, d_osort;
  if (!d_okeys.ensure((size_t)n, st)) return false;
  k_emit_owner_idx_keys_util<<<grid_for((int64_t)n), kBlockSize, 0, st>>>(n, d_owner, d_okeys.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_u64_endbit(st, (int64_t)n, d_okeys.ptr, &d_osort, sort_end_bit_hi32(nranks)) ||
      !d_order->ensure((size_t)n, st)) {
    return false;
  }
  return count_hi32_and_extract_lo32(st, (int64_t)n, nranks, d_osort.ptr, out_cnt, d_order->ptr);
}

bool pack_subset_pins(cudaStream_t st, int64_t tot_out_pins, int n_keep, const int* d_src_idx,
                      const int64_t* d_old_ptr, const int* d_old_data, const int64_t* d_new_ptr,
                      int* d_out_data) {
  if (tot_out_pins <= 0 || n_keep <= 0) return true;
  int n_tiles = (int)((tot_out_pins + kPackTilePins - 1) / kPackTilePins);
  k_pack_subset_pins_util<<<n_tiles, kBlockSize, 0, st>>>(
      tot_out_pins, n_keep, d_src_idx, d_old_ptr, d_old_data, d_new_ptr, d_out_data);
  return cudaGetLastError() == cudaSuccess;
}

bool compute_rank_pin_counts(cudaStream_t st, int nranks, int rank,
                             const std::vector<int>& rank_net_cnt,
                             const std::vector<int>& ship_net_disp, const int64_t* d_ship_off,
                             std::vector<int64_t>* send_pin_cnt) {
  ScratchBuf<int> d_rcnt, d_disp;
  ScratchBuf<int64_t> d_out;
  if (!d_rcnt.upload(rank_net_cnt, st) || !d_disp.upload(ship_net_disp, st) ||
      !d_out.ensure((size_t)nranks, st)) {
    return false;
  }
  k_diff_rank_pin_counts_util<<<grid_for(nranks), kBlockSize, 0, st>>>(
      nranks, rank, d_rcnt.ptr, d_disp.ptr, d_ship_off, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  return d_out.download(*send_pin_cnt);
}

bool extract_unique_remote_gids(cudaStream_t st, int n, int v_lo, int v_hi, const int* d_pins_a,
                                int64_t n_pins_a, ScratchBuf<int>* out_uniq, int* out_n,
                                const int* d_pins_b, int64_t n_pins_b) {
  *out_n = 0;
  out_uniq->reset();
  if ((n_pins_a <= 0 && n_pins_b <= 0) || n <= 0) return true;

  const int64_t tot_in = std::max<int64_t>(0, n_pins_a) + std::max<int64_t>(0, n_pins_b);
  if (tot_in > (int64_t)n / 4) {
    const int n_words = (int)(((int64_t)n + 31LL) / 32LL);
    ScratchBuf<uint32_t> d_bits;
    if (!d_bits.ensure((size_t)n_words, st) ||
        cudaMemsetAsync(d_bits.ptr, 0, (size_t)n_words * sizeof(uint32_t), st) != cudaSuccess) {
      return false;
    }
    if (n_pins_a > 0 && d_pins_a) {
      k_mark_remote_bits_util<<<grid_for(n_pins_a), kBlockSize, 0, st>>>(n_pins_a, n, v_lo, v_hi,
                                                                         d_pins_a, d_bits.ptr);
    }
    if (n_pins_b > 0 && d_pins_b) {
      k_mark_remote_bits_util<<<grid_for(n_pins_b), kBlockSize, 0, st>>>(n_pins_b, n, v_lo, v_hi,
                                                                         d_pins_b, d_bits.ptr);
    }
    ScratchBuf<int> d_wcnt;
    if (cudaGetLastError() != cudaSuccess || !d_wcnt.ensure((size_t)n_words, st)) return false;
    k_word_popcnt_util<<<grid_for(n_words), kBlockSize, 0, st>>>(n_words, d_bits.ptr, d_wcnt.ptr);
    ScratchBuf<int64_t> d_woff;
    int64_t nu64 = 0;
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_wcnt.ptr, n_words, &d_woff, &nu64)) {
      return false;
    }
    d_wcnt.reset();
    if (nu64 <= 0) return true;
    if (!out_uniq->ensure((size_t)nu64, st)) return false;
    k_extract_bits_to_gids_util<<<grid_for(n_words), kBlockSize, 0, st>>>(
        n_words, n, d_bits.ptr, d_woff.ptr, out_uniq->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    *out_n = (int)nu64;
    return true;
  }

  ScratchBuf<int64_t> d_cnt;
  if (!d_cnt.ensure(1, st) || cudaMemsetAsync(d_cnt.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (n_pins_a > 0 && d_pins_a) {
    k_count_remote_pins_util<<<grid_for(n_pins_a), kBlockSize, 0, st>>>(n_pins_a, n, v_lo, v_hi,
                                                                        d_pins_a, d_cnt.ptr);
  }
  if (n_pins_b > 0 && d_pins_b) {
    k_count_remote_pins_util<<<grid_for(n_pins_b), kBlockSize, 0, st>>>(n_pins_b, n, v_lo, v_hi,
                                                                        d_pins_b, d_cnt.ptr);
  }
  int64_t n_raw = 0;
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpyAsync(&n_raw, d_cnt.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  if (n_raw <= 0) return true;
  ScratchBuf<int> d_raw;
  ScratchBuf<int64_t> d_cur;
  if (!d_raw.ensure((size_t)n_raw, st) || !d_cur.ensure(1, st) ||
      cudaMemsetAsync(d_cur.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (n_pins_a > 0 && d_pins_a) {
    k_pack_remote_pins_util<<<grid_for(n_pins_a), kBlockSize, 0, st>>>(
        n_pins_a, n, v_lo, v_hi, d_pins_a, d_cur.ptr, d_raw.ptr);
  }
  if (n_pins_b > 0 && d_pins_b) {
    k_pack_remote_pins_util<<<grid_for(n_pins_b), kBlockSize, 0, st>>>(
        n_pins_b, n, v_lo, v_hi, d_pins_b, d_cur.ptr, d_raw.ptr);
  }
  int64_t nu64 = 0;
  d_cur.reset();
  if (cudaGetLastError() != cudaSuccess ||
      !cub_sort_unique_i32(st, &d_raw, out_uniq, &nu64)) {
    return false;
  }
  *out_n = (int)nu64;
  return true;
}

bool compress_net_weights_gpu(const DeviceComm& dc, DeviceDistGraph* g) {
  cudaStream_t st = dc.stream;
  if (g->unit_net_w) return true;
  bool loc_ok = true;
  ScratchBuf<int> d_flag;
  if (!d_flag.ensure(1, st) || cudaMemsetAsync(d_flag.ptr, 0, sizeof(int), st) != cudaSuccess) {
    loc_ok = false;
  }
  if (loc_ok && g->owned_w.len > 0) {
    k_check_non_unit_w_util<<<grid_for((int64_t)g->owned_w.len), kBlockSize, 0, st>>>(
        (int)g->owned_w.len, g->owned_w.ptr, d_flag.ptr);
  }
  if (loc_ok && g->hub_w.len > 0) {
    k_check_non_unit_w_util<<<grid_for((int64_t)g->hub_w.len), kBlockSize, 0, st>>>(
        (int)g->hub_w.len, g->hub_w.ptr, d_flag.ptr);
  }
  int non_unit = 0;
  if (loc_ok &&
      (cudaGetLastError() != cudaSuccess ||
       cudaMemcpyAsync(&non_unit, d_flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
           cudaSuccess ||
       cudaStreamSynchronize(st) != cudaSuccess)) {
    loc_ok = false;
  }
  if (!all_ranks_ok(dc, loc_ok)) return false;
  int glob_non_unit = non_unit;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&non_unit, &glob_non_unit, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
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

bool extract_hub_runs_from_keys(cudaStream_t st, int64_t n_uniq, const uint64_t* d_uniq,
                                DevBuf<int>* out_ids, DevBuf<int64_t>* out_ptr,
                                DevBuf<int>* out_data) {
  if (n_uniq <= 0) return true;
  ScratchBuf<int> d_rflag;
  ScratchBuf<int64_t> d_sptr;
  if (!d_rflag.ensure((size_t)n_uniq, st)) return false;
  k_mark_u64_hi32_runs_util<<<grid_for(n_uniq), kBlockSize, 0, st>>>(n_uniq, d_uniq, d_rflag.ptr);
  int64_t nh64 = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_rflag.ptr, n_uniq, &d_sptr, &nh64)) {
    return false;
  }
  int nh = (int)nh64;
  if (!out_ids->ensure((size_t)nh) || !out_ptr->ensure((size_t)nh + 1) ||
      !out_data->ensure((size_t)n_uniq)) {
    return false;
  }
  k_emit_u64_hi32_ptr_util<<<grid_for(n_uniq), kBlockSize, 0, st>>>(
      n_uniq, d_rflag.ptr, d_sptr.ptr, d_uniq, out_ids->ptr, out_ptr->ptr);
  k_extract_low32_util<<<grid_for(n_uniq), kBlockSize, 0, st>>>(n_uniq, d_uniq, out_data->ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  return cudaMemcpyAsync(out_ptr->ptr + nh, &n_uniq, sizeof(int64_t), cudaMemcpyHostToDevice, st) ==
         cudaSuccess;
}

__global__ void k_write_u64_hi32_run_ends_util(int64_t n, const uint64_t* __restrict__ keys,
                                               const int* __restrict__ is_start,
                                               const int64_t* __restrict__ start_slot,
                                               int64_t* __restrict__ run_end) {
  int64_t pos = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n) return;
  uint32_t e = (uint32_t)(keys[pos] >> 32);
  if (pos + 1 == n || (uint32_t)(keys[pos + 1] >> 32) != e) {
    int64_t rid = start_slot[pos] + (int64_t)is_start[pos] - 1;
    run_end[rid] = pos + 1;
  }
}

bool build_u64_hi32_run_bounds(cudaStream_t st, int64_t n, const uint64_t* d_keys,
                               ScratchBuf<int>* out_is_start, ScratchBuf<int64_t>* out_start_slot,
                               ScratchBuf<int64_t>* out_run_end, int64_t* out_n_runs) {
  if (n <= 0) {
    if (out_n_runs) *out_n_runs = 0;
    return true;
  }
  if (!out_is_start->ensure((size_t)n, st)) return false;
  k_mark_u64_hi32_runs_util<<<grid_for(n), kBlockSize, 0, st>>>(n, d_keys, out_is_start->ptr);
  int64_t n_runs = 0;
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, out_is_start->ptr, n, out_start_slot, &n_runs)) {
    return false;
  }
  if (n_runs > 0) {
    if (!out_run_end->ensure((size_t)n_runs, st)) return false;
    k_write_u64_hi32_run_ends_util<<<grid_for(n), kBlockSize, 0, st>>>(
        n, d_keys, out_is_start->ptr, out_start_slot->ptr, out_run_end->ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (out_n_runs) *out_n_runs = n_runs;
  return true;
}

bool cub_inclusive_sum_by_key_u32_i64(cudaStream_t st, int64_t n, const uint32_t* d_keys,
                                      const int64_t* d_vals, int64_t* d_out) {
  if (n <= 0) return true;
  size_t tmp_bytes = 0;
  if (cub::DeviceScan::InclusiveSumByKey(nullptr, tmp_bytes, d_keys, d_vals, d_out, n,
                                         ::cuda::std::equal_to<uint32_t>{}, st) != cudaSuccess) {
    return false;
  }
  ScratchBuf<uint8_t> d_tmp;
  if (!d_tmp.ensure(std::max<size_t>(1, tmp_bytes), st)) return false;
  return cub::DeviceScan::InclusiveSumByKey(d_tmp.ptr, tmp_bytes, d_keys, d_vals, d_out, n,
                                            ::cuda::std::equal_to<uint32_t>{}, st) == cudaSuccess;
}

}  // namespace detail
}  // namespace gpu

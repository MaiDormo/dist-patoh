#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle_internal.cuh"

namespace {

using namespace gpu::detail;

constexpr int kPinBalBins = 256;

// Per-rank degree histogram. Each vertex adds 1. Slot kPinBalBins holds the pin count.
__global__ void k_bin_deg_from_inc(int loc, int seg_loc, const int* __restrict__ flag,
                                   const int64_t* __restrict__ slot_ptr,
                                   const int64_t* __restrict__ inc_ptr,
                                   unsigned long long* __restrict__ out_bins) {
  __shared__ unsigned long long s_bins[kPinBalBins + 1];
  for (int t = threadIdx.x; t <= kPinBalBins; t += blockDim.x) s_bins[t] = 0ULL;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < loc && seg_loc > 0) {
    bool keep = (!flag || flag[i] != 0);
    if (keep) {
      int slot = slot_ptr ? (int)slot_ptr[i] : i;
      if (slot >= 0 && slot < seg_loc) {
        int64_t d = inc_ptr[i + 1] - inc_ptr[i];
        if (d < 0) d = 0;
        int b = (seg_loc <= kPinBalBins)
                    ? slot
                    : (int)(((int64_t)slot * (int64_t)kPinBalBins) / (int64_t)seg_loc);
        if (b >= kPinBalBins) b = kPinBalBins - 1;
        atomicAdd(&s_bins[b], (unsigned long long)(d + 1));
        atomicAdd(&s_bins[kPinBalBins], (unsigned long long)d);
      }
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t <= kPinBalBins; t += blockDim.x) {
    if (s_bins[t] != 0ULL) atomicAdd(&out_bins[t], s_bins[t]);
  }
}

__global__ void k_count_side_loc(int loc, int keep_side, const int* __restrict__ part_loc,
                                 int* __restrict__ side_flag) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) side_flag[li] = (part_loc[li] == keep_side) ? 1 : 0;
}

__global__ void k_fill_side_loc_map(int loc, int sub_base, const int* __restrict__ side_flag,
                                    const int64_t* __restrict__ slot_ptr,
                                    const int* __restrict__ vw_loc, int* __restrict__ loc_map,
                                    int* __restrict__ loc_vw_sub) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (side_flag[li]) {
    int slot = (int)slot_ptr[li];
    loc_map[li] = sub_base + slot;
    int w = vw_loc[li];
    loc_vw_sub[slot] = (w > 1) ? w : 1;
  } else {
    loc_map[li] = -1;
  }
}


__global__ void k_remap_subcomm_hub_owners(int n_hubs, int sub_nr, const int* __restrict__ hub_ids,
                                           int* __restrict__ hub_owner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hubs) return;
  hub_owner[i] = (sub_nr > 1) ? (hub_ids[i] % sub_nr) : 0;
}


__global__ void k_rep_sub_count_nets(int m, int n_in, const int64_t* __restrict__ owned_ptr,
                                     const int* __restrict__ owned_data,
                                     const int* __restrict__ v_map, int* __restrict__ out_flag,
                                     int* __restrict__ out_len) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int ni = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (ni >= m) return;
  int64_t eb = owned_ptr[ni];
  int64_t ee = owned_ptr[ni + 1];
  int cnt = 0;
  for (int64_t p = eb + lane; p < ee; p += 32) {
    int u = owned_data[p];
    if (u >= 0 && u < n_in && v_map[u] >= 0) ++cnt;
  }
  for (int off = 16; off > 0; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
  if (lane == 0) {
    int keep = (cnt >= 2) ? 1 : 0;
    out_flag[ni] = keep;
    out_len[ni] = keep ? cnt : 0;
  }
}

__global__ void k_rep_sub_compact_meta(int m, const int* __restrict__ out_flag,
                                       const int64_t* __restrict__ slot_ptr,
                                       const int* __restrict__ in_len, bool unit_net_w,
                                       const int* __restrict__ in_w, int* __restrict__ src_idx,
                                       int* __restrict__ act_len, int* __restrict__ act_w) {
  int ni = blockIdx.x * blockDim.x + threadIdx.x;
  if (ni >= m || !out_flag[ni]) return;
  int slot = (int)slot_ptr[ni];
  src_idx[slot] = ni;
  act_len[slot] = in_len[ni];
  int w = (unit_net_w || !in_w) ? 1 : in_w[ni];
  act_w[slot] = (w > 1) ? w : 1;
}

__global__ void k_rep_sub_pack_nets(int m_act, int n_in, const int* __restrict__ src_idx,
                                    const int64_t* __restrict__ in_ptr,
                                    const int* __restrict__ in_data,
                                    const int* __restrict__ v_map,
                                    const int64_t* __restrict__ out_ptr, int* __restrict__ out_data) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int ai = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (ai >= m_act) return;
  int ni = src_idx[ai];
  int64_t eb = in_ptr[ni];
  int64_t ee = in_ptr[ni + 1];
  int64_t wpos = out_ptr[ai];
  for (int64_t base = eb; base < ee; base += 32) {
    int64_t p = base + lane;
    int mu = -1;
    if (p < ee) {
      int u = in_data[p];
      if (u >= 0 && u < n_in) mu = v_map[u];
    }
    uint32_t mask = __ballot_sync(0xffffffffu, mu >= 0);
    int prefix = __popc(mask & ((1u << lane) - 1u));
    if (mu >= 0) out_data[wpos + prefix] = mu;
    wpos += __popc(mask);
  }
}

__global__ void k_rep_hash_packed_nets(int m_act, int n_sub, const int64_t* __restrict__ act_ptr,
                                       const int* __restrict__ act_data,
                                       uint64_t* __restrict__ sort_keys,
                                       int* __restrict__ idx_in) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int ai = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (ai >= m_act) return;
  int64_t eb = act_ptr[ai];
  int64_t ee = act_ptr[ai + 1];
  int len = (int)(ee - eb);
  if (len == 2 && n_sub <= 65535) {
    if (lane == 0) {
      int u0 = act_data[eb];
      int u1 = act_data[eb + 1];
      int mn = (u0 < u1) ? u0 : u1;
      int mx = (u0 < u1) ? u1 : u0;
      sort_keys[ai] = (2ULL << 48) | ((uint64_t)(uint32_t)mn << 16) | (uint64_t)(uint32_t)mx;
      idx_in[ai] = ai;
    }
    return;
  }
  uint64_t xor_h = 0ULL;
  uint64_t sum_h = 0ULL;
  for (int64_t p = eb + lane; p < ee; p += 32) {
    uint64_t x = ((uint64_t)(uint32_t)act_data[p] + 1ULL) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    xor_h ^= x;
    sum_h += x;
  }
  for (int off = 16; off > 0; off >>= 1) {
    xor_h ^= __shfl_down_sync(0xffffffffu, xor_h, off);
    sum_h += __shfl_down_sync(0xffffffffu, sum_h, off);
  }
  if (lane == 0) {
    uint64_t h = xor_h ^ (sum_h * 0x9e3779b97f4a7c15ULL);
    h ^= ((uint64_t)(uint32_t)len * 0xbf58476d1ce4e5b9ULL);
    h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
    sort_keys[ai] = (1ULL << 63) | ((h ^ (h >> 31)) & 0x7fffffffffffffffULL);
    idx_in[ai] = ai;
  }
}

__global__ void k_rep_dedup_mark_dups(int m_act, const uint64_t* __restrict__ sorted_key,
                                      const int* __restrict__ sorted_idx,
                                      const int* __restrict__ act_len,
                                      const int64_t* __restrict__ act_ptr,
                                      const int* __restrict__ act_data, int* __restrict__ is_rep) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int pos = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (pos >= m_act) return;
  if (pos == 0 || sorted_key[pos] != sorted_key[pos - 1]) {
    if (lane == 0) is_rep[pos] = 1;
    return;
  }
  if ((sorted_key[pos] >> 63) == 0ULL) {
    if (lane == 0) is_rep[pos] = 0;
    return;
  }
  int a = sorted_idx[pos];
  int b = sorted_idx[pos - 1];
  int la = act_len[a];
  int lb = act_len[b];
  bool eq = (la == lb);
  if (eq) {
    int64_t pa = act_ptr[a];
    int64_t pb = act_ptr[b];
    for (int base = 0; base < la; base += 32) {
      int i = base + lane;
      int mismatch = (i < la && act_data[pa + i] != act_data[pb + i]) ? 1 : 0;
      if (__any_sync(0xffffffffu, mismatch != 0)) {
        eq = false;
        break;
      }
    }
  }
  if (lane == 0) is_rep[pos] = eq ? 0 : 1;
}

__global__ void k_rep_dedup_scatter_meta(int m_act, const int* __restrict__ sorted_idx,
                                         const int* __restrict__ is_rep,
                                         const int64_t* __restrict__ rep_slot,
                                         const int* __restrict__ act_len,
                                         const int* __restrict__ act_w,
                                         unsigned long long* __restrict__ out_w64,
                                         int* __restrict__ out_rep_src,
                                         int* __restrict__ out_len) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= m_act) return;
  int c = sorted_idx[pos];
  int rep = is_rep[pos];
  int out_idx = (int)rep_slot[pos] + rep - 1;
  atomicAdd(&out_w64[out_idx], (unsigned long long)(uint32_t)act_w[c]);
  if (rep) {
    out_rep_src[out_idx] = c;
    out_len[out_idx] = act_len[c];
  }
}

__global__ void k_rep_dedup_clamp_w(int m_sub, const unsigned long long* __restrict__ w64,
                                    int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m_sub) return;
  unsigned long long w = w64[i];
  if (w > 1000000000ULL) w = 1000000000ULL;
  if (w < 1ULL) w = 1ULL;
  out_w[i] = (int)w;
}

__global__ void k_rep_count_vdeg(int64_t tot_pins, int n_sub, const int* __restrict__ owned_data,
                                 int* __restrict__ v_deg) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int u = owned_data[p];
  if (u >= 0 && u < n_sub) atomicAdd(&v_deg[u], 1);
}

__global__ void k_rep_emit_inc_pairs(int m_sub, int n_sub, const int64_t* __restrict__ owned_ptr,
                                     const int* __restrict__ owned_data,
                                     uint64_t* __restrict__ pairs) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int ai = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (ai >= m_sub) return;
  int64_t eb = owned_ptr[ai];
  int64_t ee = owned_ptr[ai + 1];
  for (int64_t p = eb + lane; p < ee; p += 32) {
    int u = owned_data[p];
    pairs[p] = (u >= 0 && u < n_sub) ? (((uint64_t)(uint32_t)u << 32) | (uint64_t)(uint32_t)ai)
                                     : gpu::detail::kInvalidKey;
  }
}

}  // namespace

namespace gpu {
namespace vcycle_internal {

using namespace gpu::detail;

// Induced subgraph, warp dedup, and CSR transpose.
// Used when nranks == 1 and hub_ids is empty.
bool extract_replicated_side_subgraph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                      int keep_side, gpu::DevBuf<int>* d_loc_map,
                                      gpu::DeviceDistGraph* out_sub) {
  cudaStream_t st = dc.stream;
  int n_in = g.n;
  if (n_in <= 0) {
    out_sub->n = 0;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  ScratchBuf<int> d_flag;
  ScratchBuf<int64_t> d_slot_ptr;
  int64_t n_sub64 = 0;
  if (!d_flag.ensure((size_t)n_in, st)) return false;
  k_count_side_loc<<<grid_for(n_in), kBlockSize, 0, st>>>(n_in, keep_side, g.part.ptr, d_flag.ptr);
  if (cudaGetLastError() != cudaSuccess ||
      !build_csr_ptr_from_i32(st, d_flag.ptr, n_in, &d_slot_ptr, &n_sub64)) {
    return false;
  }
  int n_sub = (int)n_sub64;

  gpu::DeviceDistGraph sub;
  sub.n = n_sub;
  sub.n_orig = (g.n_orig > 0) ? g.n_orig : g.n;
  sub.rank = 0;
  sub.nranks = 1;
  sub.v_lo = 0;
  sub.v_hi = n_sub;
  sub.loc = n_sub;
  sub.has_v_range = true;
  sub.hub_cap = g.hub_cap;
  sub.tau_net = g.tau_net;
  sub.unit_net_w = g.unit_net_w;

  if (!d_loc_map->ensure((size_t)n_in) || !sub.vw.ensure((size_t)n_sub) ||
      !sub.v0.upload(std::vector<int>{0, n_sub})) {
    return false;
  }
  k_fill_side_loc_map<<<grid_for(n_in), kBlockSize, 0, st>>>(
      n_in, 0, d_flag.ptr, d_slot_ptr.ptr, g.vw.ptr, d_loc_map->ptr, sub.vw.ptr);
  if (cudaGetLastError() != cudaSuccess) return false;
  d_flag.reset();
  d_slot_ptr.reset();

  if (n_sub <= 0) {
    out_sub->n = 0;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  int m = (int)g.owned_ids.len;
  int m_sub = 0;
  int64_t tot_pins = 0;
  if (n_sub > 1 && m > 0 && g.owned_data.len > 0) {
    ScratchBuf<int> d_nflag, d_nlen;
    ScratchBuf<int64_t> d_nslot;
    int64_t m_act64 = 0;
    if (!d_nflag.ensure((size_t)m, st) || !d_nlen.ensure((size_t)m, st)) return false;
    k_rep_sub_count_nets<<<grid_for((int64_t)m * 32LL), kBlockSize, 0, st>>>(
        m, n_in, g.owned_ptr.ptr, g.owned_data.ptr, d_loc_map->ptr, d_nflag.ptr, d_nlen.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_nflag.ptr, m, &d_nslot, &m_act64)) {
      return false;
    }
    int m_act = (int)m_act64;
    if (m_act == 1) {
      ScratchBuf<int> d_src_idx, d_act_len;
      if (!d_src_idx.ensure(1, st) || !d_act_len.ensure(1, st) || !sub.owned_w.ensure(1)) {
        return false;
      }
      k_rep_sub_compact_meta<<<grid_for(m), kBlockSize, 0, st>>>(
          m, d_nflag.ptr, d_nslot.ptr, d_nlen.ptr, g.unit_net_w, g.owned_w.ptr, d_src_idx.ptr,
          d_act_len.ptr, sub.owned_w.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_act_len.ptr, 1, &sub.owned_ptr, &tot_pins) ||
          !fill_iota_i32(st, 1, 0, &sub.owned_ids) || !sub.owned_data.ensure((size_t)tot_pins)) {
        return false;
      }
      k_rep_sub_pack_nets<<<1, kBlockSize, 0, st>>>(1, n_in, d_src_idx.ptr, g.owned_ptr.ptr,
                                                    g.owned_data.ptr, d_loc_map->ptr,
                                                    sub.owned_ptr.ptr, sub.owned_data.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      m_sub = 1;
      sub.unit_net_w = false;
    } else if (m_act > 1) {
      ScratchBuf<int> d_src_idx, d_act_len, d_act_w, d_act_data;
      ScratchBuf<int64_t> d_act_ptr;
      int64_t tot_act_pins = 0;
      if (!d_src_idx.ensure((size_t)m_act, st) || !d_act_len.ensure((size_t)m_act, st) ||
          !d_act_w.ensure((size_t)m_act, st)) {
        return false;
      }
      k_rep_sub_compact_meta<<<grid_for(m), kBlockSize, 0, st>>>(
          m, d_nflag.ptr, d_nslot.ptr, d_nlen.ptr, g.unit_net_w, g.owned_w.ptr, d_src_idx.ptr,
          d_act_len.ptr, d_act_w.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_act_len.ptr, m_act, &d_act_ptr, &tot_act_pins) ||
          !d_act_data.ensure((size_t)tot_act_pins, st)) {
        return false;
      }
      k_rep_sub_pack_nets<<<grid_for((int64_t)m_act * 32LL), kBlockSize, 0, st>>>(
          m_act, n_in, d_src_idx.ptr, g.owned_ptr.ptr, g.owned_data.ptr, d_loc_map->ptr,
          d_act_ptr.ptr, d_act_data.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      d_nflag.reset();
      d_nlen.reset();
      d_nslot.reset();
      d_src_idx.reset();

      ScratchBuf<uint64_t> d_sort_keys, d_sorted_keys;
      ScratchBuf<int> d_idx_in, d_sorted_idx, d_is_rep;
      ScratchBuf<int64_t> d_rep_slot;
      int64_t m_sub64 = 0;
      if (!d_sort_keys.ensure((size_t)m_act, st) || !d_idx_in.ensure((size_t)m_act, st) ||
          !d_is_rep.ensure((size_t)m_act, st)) {
        return false;
      }
      k_rep_hash_packed_nets<<<grid_for((int64_t)m_act * 32LL), kBlockSize, 0, st>>>(
          m_act, n_sub, d_act_ptr.ptr, d_act_data.ptr, d_sort_keys.ptr, d_idx_in.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_pairs_u64_i32(st, m_act, d_sort_keys.ptr, &d_sorted_keys, d_idx_in.ptr,
                                  &d_sorted_idx)) {
        return false;
      }
      d_sort_keys.reset();
      d_idx_in.reset();

      k_rep_dedup_mark_dups<<<grid_for((int64_t)m_act * 32LL), kBlockSize, 0, st>>>(
          m_act, d_sorted_keys.ptr, d_sorted_idx.ptr, d_act_len.ptr, d_act_ptr.ptr,
          d_act_data.ptr, d_is_rep.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_is_rep.ptr, m_act, &d_rep_slot, &m_sub64)) {
        return false;
      }
      d_sorted_keys.reset();
      m_sub = (int)m_sub64;

      ScratchBuf<unsigned long long> d_out_w64;
      ScratchBuf<int> d_rep_src, d_out_len;
      if (!d_out_w64.ensure((size_t)m_sub, st) ||
          cudaMemsetAsync(d_out_w64.ptr, 0, (size_t)m_sub * sizeof(unsigned long long), st) !=
              cudaSuccess ||
          !d_rep_src.ensure((size_t)m_sub, st) || !d_out_len.ensure((size_t)m_sub, st) ||
          !sub.owned_w.ensure((size_t)m_sub)) {
        return false;
      }
      k_rep_dedup_scatter_meta<<<grid_for(m_act), kBlockSize, 0, st>>>(
          m_act, d_sorted_idx.ptr, d_is_rep.ptr, d_rep_slot.ptr, d_act_len.ptr, d_act_w.ptr,
          d_out_w64.ptr, d_rep_src.ptr, d_out_len.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      k_rep_dedup_clamp_w<<<grid_for(m_sub), kBlockSize, 0, st>>>(m_sub, d_out_w64.ptr,
                                                                  sub.owned_w.ptr);
      if (cudaGetLastError() != cudaSuccess ||
          !build_csr_ptr_from_i32(st, d_out_len.ptr, m_sub, &sub.owned_ptr, &tot_pins) ||
          !fill_iota_i32(st, m_sub, 0, &sub.owned_ids) ||
          !sub.owned_data.ensure((size_t)tot_pins) ||
          !pack_subset_pins(st, tot_pins, m_sub, d_rep_src.ptr, d_act_ptr.ptr, d_act_data.ptr,
                            sub.owned_ptr.ptr, sub.owned_data.ptr)) {
        return false;
      }
      sub.unit_net_w = false;
    }
  }

  sub.nnets = m_sub;
  if (m_sub == 0 || tot_pins <= 0) {
    if (!sub.owned_ptr.upload(std::vector<int64_t>{0}) ||
        !sub.inc_ptr.upload(std::vector<int64_t>((size_t)n_sub + 1, 0))) {
      return false;
    }
  } else {
    ScratchBuf<int> d_vdeg;
    ScratchBuf<uint64_t> d_inc_raw, d_inc_sorted;
    if (!d_vdeg.ensure((size_t)n_sub, st) ||
        cudaMemsetAsync(d_vdeg.ptr, 0, (size_t)n_sub * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_rep_count_vdeg<<<grid_for(tot_pins), kBlockSize, 0, st>>>(tot_pins, n_sub, sub.owned_data.ptr,
                                                                d_vdeg.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_vdeg.ptr, n_sub, &sub.inc_ptr, nullptr) ||
        !d_inc_raw.ensure((size_t)tot_pins, st) || !sub.inc_data.ensure((size_t)tot_pins)) {
      return false;
    }
    k_rep_emit_inc_pairs<<<grid_for((int64_t)m_sub * 32LL), kBlockSize, 0, st>>>(
        m_sub, n_sub, sub.owned_ptr.ptr, sub.owned_data.ptr, d_inc_raw.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !gpu::detail::cub_sort_u64_endbit(st, tot_pins, d_inc_raw.ptr, &d_inc_sorted,
                                          gpu::detail::sort_end_bit_hi32(n_sub)) ||
        !gpu::detail::extract_u64_lo32(st, tot_pins, d_inc_sorted.ptr, sub.inc_data.ptr)) {
      return false;
    }
  }

  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  *out_sub = std::move(sub);
  return true;
}

// Build global sub-vertex offsets and remap+dedup flagged local vertices into `out_sub`.
bool compact_flagged_subgraph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                              int loc, int loc_keep, const int* d_flag,
                              const int64_t* d_slot_ptr, gpu::DevBuf<int>* d_loc_map,
                              gpu::DeviceDistGraph* out_sub) {
  cudaStream_t st = dc.stream;
  std::vector<int> cnts((size_t)dc.nranks, loc_keep);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(&loc_keep, 1, MPI_INT, cnts.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  std::vector<int> v0_sub((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r) v0_sub[(size_t)r + 1] = v0_sub[(size_t)r] + cnts[(size_t)r];
  int n_sub = v0_sub[(size_t)dc.nranks];

  gpu::DevBuf<int> d_loc_vw(dc), d_v0_sub(dc);
  if (!d_loc_map->ensure((size_t)loc) || !d_loc_vw.ensure((size_t)loc_keep) ||
      !d_v0_sub.upload(v0_sub)) {
    return false;
  }
  if (loc > 0) {
    k_fill_side_loc_map<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, v0_sub[(size_t)dc.rank], d_flag, d_slot_ptr, g.vw.ptr, d_loc_map->ptr, d_loc_vw.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (n_sub <= 0) {
    out_sub->n = 0;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }
  return gpu::device_remap_graph(dc, g, *d_loc_map, n_sub, d_v0_sub, d_loc_vw, /*fanout=*/true,
                                 /*build_inc=*/false, out_sub) &&
         gpu::device_dedup_compact_nets(dc, out_sub, /*majority_owner=*/true);
}

bool extract_side_subgraph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int keep_side,
                           gpu::DevBuf<int>* d_loc_map, gpu::DeviceDistGraph* out_sub) {
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, g, dc.rank, nullptr, nullptr, &loc)) return false;

  ScratchBuf<int> d_flag;
  ScratchBuf<int64_t> d_slot_ptr;
  int64_t loc_keep64 = 0;
  if (loc > 0) {
    if (!d_flag.ensure((size_t)loc, st)) return false;
    k_count_side_loc<<<grid_for(loc), kBlockSize, 0, st>>>(loc, keep_side, g.part.ptr, d_flag.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_flag.ptr, loc, &d_slot_ptr, &loc_keep64)) {
      return false;
    }
  }
  return compact_flagged_subgraph(dc, g, loc, (int)loc_keep64, d_flag.ptr, d_slot_ptr.ptr,
                                  d_loc_map, out_sub);
}

// Compute a contiguous partition `v0_out` of [0, n_tot) across `out_nranks` weighted by
// per-vertex incident degree (+1 per vertex) from segmented per-rank GPU bins.
bool compute_pin_balanced_sub_v0(const gpu::DeviceComm& dc, int n_tot,
                                 const std::vector<int>& seg_pref, int loc,
                                 const int64_t* d_inc_ptr, const int* d_flag,
                                 const int64_t* d_slot_ptr, int out_nranks,
                                 std::vector<int>* v0_out, int64_t* out_tot_pins,
                                 int64_t* out_old_max_pins,
                                 int64_t* out_est_max_pins) {
  v0_out->assign((size_t)out_nranks + 1, 0);
  if (out_nranks <= 0 || n_tot <= 0) {
    if (out_tot_pins) *out_tot_pins = 0;
    if (out_old_max_pins) *out_old_max_pins = 0;
    if (out_est_max_pins) *out_est_max_pins = 0;
    return true;
  }
  if (out_nranks == 1) {
    (*v0_out)[1] = n_tot;
    if (out_tot_pins) *out_tot_pins = 0;
    if (out_old_max_pins) *out_old_max_pins = 0;
    if (out_est_max_pins) *out_est_max_pins = 0;
    return true;
  }

  cudaStream_t st = dc.stream;
  int seg_loc = std::max(0, seg_pref[(size_t)dc.rank + 1] - seg_pref[(size_t)dc.rank]);
  ScratchBuf<unsigned long long> d_bins;
  if (!d_bins.ensure((size_t)kPinBalBins + 1, st) ||
      cudaMemsetAsync(d_bins.ptr, 0, (size_t)(kPinBalBins + 1) * sizeof(unsigned long long), st) !=
          cudaSuccess) {
    return false;
  }
  if (loc > 0 && seg_loc > 0 && d_inc_ptr) {
    k_bin_deg_from_inc<<<grid_for(loc), kBlockSize, 0, st>>>(loc, seg_loc, d_flag, d_slot_ptr,
                                                             d_inc_ptr, d_bins.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  std::vector<unsigned long long> loc_bins((size_t)kPinBalBins + 1, 0ULL);
  if (cudaMemcpyAsync(loc_bins.data(), d_bins.ptr,
                      (size_t)(kPinBalBins + 1) * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                      st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  std::vector<unsigned long long> all_bins((size_t)dc.nranks * (size_t)(kPinBalBins + 1), 0ULL);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(loc_bins.data(), kPinBalBins + 1, MPI_UNSIGNED_LONG_LONG, all_bins.data(),
                      kPinBalBins + 1, MPI_UNSIGNED_LONG_LONG, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  } else {
    all_bins = loc_bins;
  }

  int64_t tot_pins = 0, old_max = 0;
  int nbins_tot = dc.nranks * kPinBalBins;
  std::vector<int> b_start((size_t)nbins_tot, 0), b_end((size_t)nbins_tot, 0);
  std::vector<uint64_t> b_pins((size_t)nbins_tot, 0ULL), pref((size_t)nbins_tot + 1, 0ULL);
  for (int s = 0; s < dc.nranks; ++s) {
    const unsigned long long* sb = all_bins.data() + (size_t)s * (size_t)(kPinBalBins + 1);
    int64_t sp = (int64_t)sb[kPinBalBins];
    tot_pins += sp;
    old_max = std::max(old_max, sp);
    int s_lo = seg_pref[(size_t)s], s_hi = seg_pref[(size_t)s + 1];
    int s_loc = std::max(0, s_hi - s_lo);
    int prev_v = s_lo;
    for (int j = 0; j < kPinBalBins; ++j) {
      int m = s * kPinBalBins + j;
      int end_v = (s_loc <= kPinBalBins)
                      ? (s_lo + std::min(j + 1, s_loc))
                      : (s_lo + (int)(((int64_t)(j + 1) * (int64_t)s_loc) / (int64_t)kPinBalBins));
      end_v = std::max(prev_v, std::min(s_hi, end_v));
      b_start[(size_t)m] = prev_v;
      b_end[(size_t)m] = end_v;
      uint64_t w = (uint64_t)sb[j];
      uint64_t verts = (uint64_t)(end_v - prev_v);
      b_pins[(size_t)m] = (w > verts) ? (w - verts) : 0ULL;
      pref[(size_t)m + 1] = pref[(size_t)m] + w;
      prev_v = end_v;
    }
  }

  (*v0_out)[(size_t)out_nranks] = n_tot;
  uint64_t tot_w = pref.back();
  for (int r = 1; r < out_nranks; ++r) {
    int cut = 0;
    if (tot_w == 0ULL) {
      cut = (int)(((int64_t)r * (int64_t)n_tot) / (int64_t)out_nranks);
    } else {
      uint64_t target = (uint64_t)(((__uint128_t)tot_w * (uint64_t)r) / (uint64_t)out_nranks);
      auto it = std::lower_bound(pref.begin(), pref.end(), target);
      int idx = (int)(it - pref.begin());
      if (idx > 0 && idx <= nbins_tot && (pref[(size_t)idx] - target) > (target - pref[(size_t)idx - 1])) {
        --idx;
      }
      cut = (idx <= 0) ? 0 : b_end[(size_t)std::min(idx, nbins_tot) - 1];
    }
    if (n_tot >= out_nranks) {
      cut = std::max((*v0_out)[(size_t)r - 1] + 1, std::min(n_tot - (out_nranks - r), cut));
    } else {
      cut = std::max((*v0_out)[(size_t)r - 1], std::min(n_tot, cut));
    }
    (*v0_out)[(size_t)r] = cut;
  }

  int64_t est_max = 0;
  if (out_est_max_pins) {
    int m = 0;
    for (int r = 0; r < out_nranks; ++r) {
      int r_lo = (*v0_out)[(size_t)r], r_hi = (*v0_out)[(size_t)r + 1];
      int64_t rp = 0;
      while (m < nbins_tot && b_end[(size_t)m] <= r_lo) ++m;
      int k = m;
      while (k < nbins_tot && b_start[(size_t)k] < r_hi) {
        int len = b_end[(size_t)k] - b_start[(size_t)k];
        if (len > 0) {
          int ov = std::min(b_end[(size_t)k], r_hi) - std::max(b_start[(size_t)k], r_lo);
          if (ov >= len) {
            rp += (int64_t)b_pins[(size_t)k];
          } else if (ov > 0) {
            rp += (int64_t)(((double)b_pins[(size_t)k] * (double)ov) / (double)len);
          }
        }
        if (b_end[(size_t)k] > r_hi) break;
        ++k;
      }
      m = k;
      est_max = std::max(est_max, rp);
    }
    *out_est_max_pins = est_max;
  }
  if (out_tot_pins) *out_tot_pins = tot_pins;
  if (out_old_max_pins) *out_old_max_pins = old_max;
  return true;
}

// Extract vertices with g.part[li] == keep_side exclusively onto contiguous rank range
// [r_start .. r_start + sub_nr - 1], then restrict out_sub to a self-contained sub-communicator
// graph on the ranks inside that range.
bool extract_side_subgraph_for_subcomm(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                       int keep_side, int r_start, int sub_nr,
                                       gpu::DevBuf<int>* d_loc_map, int* n_sub_out,
                                       std::vector<int>* v0_full_out,
                                       gpu::DeviceDistGraph* out_sub) {
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, g, dc.rank, nullptr, nullptr, &loc)) return false;

  ScratchBuf<int> d_flag;
  ScratchBuf<int64_t> d_slot_ptr;
  int64_t loc_keep64 = 0;
  if (loc > 0) {
    if (!d_flag.ensure((size_t)loc, st)) return false;
    k_count_side_loc<<<grid_for(loc), kBlockSize, 0, st>>>(loc, keep_side, g.part.ptr, d_flag.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_flag.ptr, loc, &d_slot_ptr, &loc_keep64)) {
      return false;
    }
  }
  int loc_keep = (int)loc_keep64;
  std::vector<int> cnts((size_t)dc.nranks, loc_keep);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(&loc_keep, 1, MPI_INT, cnts.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  std::vector<int> src_pref((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r) src_pref[(size_t)r + 1] = src_pref[(size_t)r] + cnts[(size_t)r];
  int n_sub = src_pref[(size_t)dc.nranks];
  if (n_sub_out) *n_sub_out = n_sub;

  gpu::DevBuf<int> d_loc_vw(dc), d_src_pref(dc), d_v0_full(dc), d_sub_vw(dc);
  if (!d_loc_map->ensure((size_t)loc) || !d_loc_vw.ensure((size_t)loc_keep)) return false;
  if (loc > 0) {
    k_fill_side_loc_map<<<grid_for(loc), kBlockSize, 0, st>>>(loc, src_pref[(size_t)dc.rank],
                                                              d_flag.ptr, d_slot_ptr.ptr, g.vw.ptr,
                                                              d_loc_map->ptr, d_loc_vw.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Assign [0 .. n_sub) pin-balanced (or uniform when tiny) across ONLY ranks [r_start .. r_start + sub_nr - 1]
  std::vector<int> v0_sub;
  if (sub_nr > 1 && n_sub >= sub_nr * 64 && g.inc_ptr.len >= (size_t)loc + 1) {
    if (!compute_pin_balanced_sub_v0(dc, n_sub, src_pref, loc, g.inc_ptr.ptr, d_flag.ptr,
                                     d_slot_ptr.ptr, sub_nr, &v0_sub)) {
      return false;
    }
  } else {
    v0_sub.assign((size_t)sub_nr + 1, 0);
    for (int i = 0; i <= sub_nr; ++i) {
      v0_sub[(size_t)i] = (int)(((int64_t)i * (int64_t)n_sub) / (int64_t)sub_nr);
    }
  }
  std::vector<int> v0_full((size_t)dc.nranks + 1, 0);
  for (int r = 0; r <= dc.nranks; ++r) {
    if (r <= r_start) {
      v0_full[(size_t)r] = 0;
    } else if (r >= r_start + sub_nr) {
      v0_full[(size_t)r] = n_sub;
    } else {
      v0_full[(size_t)r] = v0_sub[(size_t)(r - r_start)];
    }
  }
  if (v0_full_out) *v0_full_out = v0_full;
  if (n_sub <= 0) {
    if (out_sub) *out_sub = gpu::DeviceDistGraph{};
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  // Move local vertex weights from src_pref onto v0_full with a sparse gather.
  int sub_v_lo = v0_full[(size_t)dc.rank];
  int sub_v_hi = v0_full[(size_t)dc.rank + 1];
  int sub_loc = std::max(0, sub_v_hi - sub_v_lo);
  gpu::DevBuf<int> d_q_iota(dc);
  if (!d_src_pref.upload(src_pref) || !d_v0_full.upload(v0_full) ||
      !fill_iota_i32(st, sub_loc, sub_v_lo, &d_q_iota) || !d_sub_vw.ensure((size_t)sub_loc)) {
    return false;
  }
  if (!gpu::device_gather_by_gid(dc, n_sub, src_pref[(size_t)dc.rank],
                                 src_pref[(size_t)dc.rank + 1], loc_keep, d_src_pref, d_loc_vw,
                                 d_q_iota.ptr, sub_loc, 1, d_sub_vw.ptr)) {
    return false;
  }
  d_loc_vw.reset();
  d_q_iota.reset();
  d_src_pref.reset();

  gpu::DeviceDistGraph tmp;
  if (!gpu::device_remap_graph(dc, g, *d_loc_map, n_sub, d_v0_full, d_sub_vw, /*fanout=*/true,
                               /*build_inc=*/false, &tmp) ||
      !gpu::device_dedup_compact_nets(dc, &tmp, /*majority_owner=*/true,
                                      /*defer_incidence=*/false, r_start, sub_nr)) {
    return false;
  }

  bool in_sub = (dc.rank >= r_start && dc.rank < r_start + sub_nr);
  if (in_sub && out_sub) {
    int sub_r = dc.rank - r_start;
    std::vector<int> v0_sub((size_t)sub_nr + 1, 0);
    for (int i = 0; i <= sub_nr; ++i) v0_sub[(size_t)i] = v0_full[(size_t)(r_start + i)];
    bool sub_ok = tmp.v0.upload(v0_sub);
    int nh = (int)tmp.hub_ids.len;
    if (sub_ok && nh > 0) {
      k_remap_subcomm_hub_owners<<<grid_for(nh), kBlockSize, 0, st>>>(nh, sub_nr, tmp.hub_ids.ptr,
                                                                      tmp.hub_owner.ptr);
      if (cudaGetLastError() != cudaSuccess) sub_ok = false;
    }
    if (!gpu::all_ranks_ok(dc, sub_ok)) return false;
    tmp.rank = sub_r;
    tmp.nranks = sub_nr;
    tmp.v_lo = v0_sub[(size_t)sub_r];
    tmp.v_hi = v0_sub[(size_t)sub_r + 1];
    tmp.loc = tmp.v_hi - tmp.v_lo;
    tmp.has_v_range = true;
    tmp.has_net_plan = false;
    tmp.has_hub_plan = false;
    tmp.net_fwd_2t_plan.reset();
    tmp.hub_fwd_2t_plan.reset();
    tmp.hub_rev_2t_plan.reset();
    tmp.vtx_halo.reset();
    *out_sub = std::move(tmp);
  } else {
    if (!gpu::all_ranks_ok(dc, true)) return false;
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

}  // namespace vcycle_internal
}  // namespace gpu

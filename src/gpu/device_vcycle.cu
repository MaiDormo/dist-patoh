#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_refine_fm.hpp"
#include "gpu/device_refine_lse.hpp"
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle.hpp"

namespace gpu {
void device_set_locked_direct(bool on);
}

namespace {

using namespace gpu::detail;

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool compute_rank_skew(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                       gpu::RankSkewStat* out) {
  if (!out) return false;
  gpu::ScopedProfToggle _pt(dc, false);
  int loc = 0;
  if (!graph_v_range(dc.stream, g, dc.rank, nullptr, nullptr, &loc)) return false;
  int64_t inc_len = (int64_t)((g.inc_loc_net.len > 0) ? g.inc_loc_net.len : g.inc_data.len);
  long long v4[4] = {(long long)loc, (long long)inc_len, (long long)g.owned_data.len,
                     (long long)g.hub_data.len};
  long long mn[4] = {v4[0], v4[1], v4[2], v4[3]};
  long long mx[4] = {v4[0], v4[1], v4[2], v4[3]};
  long long sm[4] = {v4[0], v4[1], v4[2], v4[3]};
  if (dc.nranks > 1) {
    if (MPI_Allreduce(v4, mn, 4, MPI_LONG_LONG, MPI_MIN, dc.comm) != MPI_SUCCESS ||
        MPI_Allreduce(v4, mx, 4, MPI_LONG_LONG, MPI_MAX, dc.comm) != MPI_SUCCESS ||
        MPI_Allreduce(v4, sm, 4, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  out->loc_min = (int64_t)mn[0];
  out->loc_max = (int64_t)mx[0];
  out->loc_sum = (int64_t)sm[0];
  out->inc_min = (int64_t)mn[1];
  out->inc_max = (int64_t)mx[1];
  out->inc_sum = (int64_t)sm[1];
  out->owned_min = (int64_t)mn[2];
  out->owned_max = (int64_t)mx[2];
  out->owned_sum = (int64_t)sm[2];
  out->hub_min = (int64_t)mn[3];
  out->hub_max = (int64_t)mx[3];
  out->hub_sum = (int64_t)sm[3];
  return true;
}

bool gather_comm_prof(const gpu::DeviceComm& dc, const gpu::CommProf& self_p,
                      gpu::CommProf* out_self, gpu::CommProf* out_max) {
  if (out_self) *out_self = self_p;
  if (!out_max) return true;
  *out_max = self_p;
  if (dc.nranks <= 1) return true;
  double d5[5] = {self_p.ms_nccl_a2a, self_p.ms_nccl_other, self_p.ms_mpi_counts,
                  self_p.ms_mpi_ctrl, self_p.ms_a2a_pack};
  long long i8[8] = {(long long)self_p.a2a_calls,       (long long)self_p.a2a_known_calls,
                     (long long)self_p.allreduce_calls, (long long)self_p.allgatherv_calls,
                     (long long)self_p.bcast_calls,     (long long)self_p.mpi_ctrl_calls,
                     (long long)self_p.a2a_bytes_sent,  (long long)self_p.a2a_bytes_recv};
  if (MPI_Allreduce(MPI_IN_PLACE, d5, 5, MPI_DOUBLE, MPI_MAX, dc.comm) != MPI_SUCCESS ||
      MPI_Allreduce(MPI_IN_PLACE, i8, 8, MPI_LONG_LONG, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  out_max->ms_nccl_a2a = d5[0];
  out_max->ms_nccl_other = d5[1];
  out_max->ms_mpi_counts = d5[2];
  out_max->ms_mpi_ctrl = d5[3];
  out_max->ms_a2a_pack = d5[4];
  out_max->a2a_calls = (int64_t)i8[0];
  out_max->a2a_known_calls = (int64_t)i8[1];
  out_max->allreduce_calls = (int64_t)i8[2];
  out_max->allgatherv_calls = (int64_t)i8[3];
  out_max->bcast_calls = (int64_t)i8[4];
  out_max->mpi_ctrl_calls = (int64_t)i8[5];
  out_max->a2a_bytes_sent = (int64_t)i8[6];
  out_max->a2a_bytes_recv = (int64_t)i8[7];
  return true;
}

bool collect_sub_deep_splits(const gpu::DeviceComm& dc, int nr_l, int my_side,
                             const std::vector<gpu::DeepSplitStat>& sub_splits,
                             std::vector<gpu::DeepSplitStat>* out_all) {
  static_assert(std::is_trivially_copyable<gpu::DeepSplitStat>::value, "POD required");
  if (!out_all || dc.nranks <= 1) return true;
  if (dc.rank == 0) {
    out_all->insert(out_all->end(), sub_splits.begin(), sub_splits.end());
    int r_cnt = 0;
    if (MPI_Recv(&r_cnt, 1, MPI_INT, nr_l, 9101, dc.comm, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
      return false;
    }
    if (r_cnt > 0) {
      size_t old_sz = out_all->size();
      out_all->resize(old_sz + (size_t)r_cnt);
      if (MPI_Recv(out_all->data() + old_sz, (int)((size_t)r_cnt * sizeof(gpu::DeepSplitStat)),
                   MPI_BYTE, nr_l, 9102, dc.comm, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
        return false;
      }
    }
  } else if (my_side == 1 && dc.rank == nr_l) {
    int r_cnt = (int)sub_splits.size();
    if (MPI_Send(&r_cnt, 1, MPI_INT, 0, 9101, dc.comm) != MPI_SUCCESS) return false;
    if (r_cnt > 0) {
      if (MPI_Send(sub_splits.data(), (int)((size_t)r_cnt * sizeof(gpu::DeepSplitStat)), MPI_BYTE, 0,
                   9102, dc.comm) != MPI_SUCCESS) {
        return false;
      }
    }
  }
  return true;
}

__global__ void k_sum_all_vw(int loc, const int* __restrict__ vw_loc,
                             unsigned long long* __restrict__ out_sum) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int tid = threadIdx.x;
  unsigned long long w = 0ULL;
  if (li < loc) {
    int wi = vw_loc[li];
    w = (unsigned long long)(uint32_t)(wi > 1 ? wi : 1);
  }
  for (int off = 16; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
  __shared__ unsigned long long sm[kBlockSize / 32];
  if ((tid & 31) == 0) sm[tid >> 5] = w;
  __syncthreads();
  if (tid < 32) {
    unsigned long long bw = (tid < (blockDim.x >> 5)) ? sm[tid] : 0ULL;
    for (int off = 16; off > 0; off >>= 1) bw += __shfl_down_sync(0xffffffffu, bw, off);
    if (tid == 0 && bw > 0ULL) atomicAdd(out_sum, bw);
  }
}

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

__global__ void k_scatter_sub_labels_loc(int loc, int keep_side, int shift, int sub_v_lo,
                                         int sub_v_hi, const int* __restrict__ bisected_part,
                                         const int* __restrict__ loc_side_map,
                                         const int* __restrict__ sub_part_loc,
                                         int* __restrict__ out_part) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || bisected_part[li] != keep_side) return;
  int sv = loc_side_map[li];
  if (sv >= sub_v_lo && sv < sub_v_hi) out_part[li] = shift + sub_part_loc[sv - sub_v_lo];
}

__global__ void k_combine_sub_labels_loc(int loc, int keep_side, int shift,
                                         const int* __restrict__ bisected_part,
                                         const int* __restrict__ got_sub_part,
                                         int* __restrict__ out_part) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc || bisected_part[li] != keep_side) return;
  int sp = got_sub_part[li];
  if (sp >= 0) out_part[li] = shift + sp;
}

__global__ void k_assign_side_const(int loc, int keep_side, int label,
                                    const int* __restrict__ bisected_part,
                                    int* __restrict__ out_part) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc && bisected_part[li] == keep_side) out_part[li] = label;
}

__global__ void k_deg0_mark_and_sum(int loc, const int64_t* __restrict__ inc_ptr,
                                    const int* __restrict__ vw_loc, int* __restrict__ act_flag,
                                    int* __restrict__ iso_vw, unsigned long long* __restrict__ sum_w_tot,
                                    int* __restrict__ out_max_iso_w) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  uint64_t w_tot = 0ULL;
  int iso_w_max = 0;
  if (li < loc) {
    int w = vw_loc ? vw_loc[li] : 1;
    if (w < 1) w = 1;
    bool act = (inc_ptr[li + 1] > inc_ptr[li]);
    act_flag[li] = act ? 1 : 0;
    iso_vw[li] = act ? 0 : w;
    w_tot = (uint64_t)(uint32_t)w;
    if (!act) iso_w_max = w;
  }
  for (int off = 16; off > 0; off >>= 1) {
    w_tot += __shfl_down_sync(0xffffffffu, w_tot, off);
    iso_w_max = max(iso_w_max, __shfl_down_sync(0xffffffffu, iso_w_max, off));
  }
  if (lane == 0) {
    if (w_tot > 0ULL) atomicAdd(sum_w_tot, (unsigned long long)w_tot);
    if (iso_w_max > 0) atomicMax(out_max_iso_w, iso_w_max);
  }
}

__global__ void k_assign_deg0_labels(int loc, int k, int sub_v_lo, int sub_v_hi,
                                     const int* __restrict__ act_flag,
                                     const int* __restrict__ loc_map,
                                     const int* __restrict__ sub_part_loc,
                                     const int64_t* __restrict__ iso_w_pref,
                                     const int64_t* __restrict__ rank_part_end_w,
                                     int* __restrict__ out_part) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (act_flag[li]) {
    if (!sub_part_loc) {
      out_part[li] = 0;
    } else {
      int sv = loc_map[li];
      out_part[li] = (sv >= sub_v_lo && sv < sub_v_hi) ? sub_part_loc[sv - sub_v_lo] : 0;
    }
    return;
  }
  int64_t pos = iso_w_pref[li];
  int p = 0;
  while (p + 1 < k && pos >= rank_part_end_w[p]) ++p;
  out_part[li] = p;
}

__global__ void k_trace_bnd_k2(int loc, const int64_t* __restrict__ inc_ptr,
                               const uint8_t* __restrict__ g0, const uint8_t* __restrict__ g1,
                               unsigned long long* __restrict__ out3) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  int b_all = 0, b_crit = 0, b_le64 = 0;
  if (li < loc) {
    int64_t b = inc_ptr[li], e = inc_ptr[li + 1];
    for (int64_t j = b; j < e; ++j) {
      uint8_t s0 = g0[j], s1 = g1[j];
      if (s0 > 0 && s1 > 0) {
        b_all = 1;
        if (s0 == 1 || s1 == 1) b_crit = 1;
        if (s0 < 255 && s1 < 255 && (int)s0 + (int)s1 <= 64) b_le64 = 1;
        if (b_all && b_crit && b_le64) break;
      }
    }
  }
  unsigned m_all = __ballot_sync(0xffffffffu, b_all);
  unsigned m_crit = __ballot_sync(0xffffffffu, b_crit);
  unsigned m_le64 = __ballot_sync(0xffffffffu, b_le64);
  if (lane == 0) {
    if (m_all) atomicAdd(out3 + 0, (unsigned long long)__popc(m_all));
    if (m_crit) atomicAdd(out3 + 1, (unsigned long long)__popc(m_crit));
    if (m_le64) atomicAdd(out3 + 2, (unsigned long long)__popc(m_le64));
  }
}

__global__ void k_trace_nets_k2(int n_owned, const int64_t* __restrict__ owned_ptr,
                                const int* __restrict__ s0, const int* __restrict__ s1,
                                unsigned long long* __restrict__ out4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  int c_all = 0, c_crit = 0, c_le64 = 0;
  if (i < n_owned) {
    int a = s0[i], b = s1[i];
    if (a > 0 && b > 0) {
      c_all = 1;
      if (a == 1 || b == 1) c_crit = 1;
      if ((owned_ptr[i + 1] - owned_ptr[i]) <= 64) c_le64 = 1;
    }
  }
  unsigned m0 = __ballot_sync(0xffffffffu, c_all);
  unsigned m1 = __ballot_sync(0xffffffffu, c_crit);
  unsigned m2 = __ballot_sync(0xffffffffu, c_le64);
  if (lane == 0) {
    if (m0) atomicAdd(out4 + 0, (unsigned long long)__popc(m0));
    if (m1) atomicAdd(out4 + 1, (unsigned long long)__popc(m1));
    if (m2) atomicAdd(out4 + 2, (unsigned long long)__popc(m2));
  }
}

__global__ void k_trace_owned_kway(int n_owned, int n, int v_lo, int v_hi, int loc,
                                   const int* __restrict__ ghost_gid, int n_ghost, int k,
                                   const int64_t* __restrict__ owned_ptr,
                                   const int* __restrict__ owned_data,
                                   const int* __restrict__ part_ext, uint32_t* __restrict__ bnd_ext,
                                   unsigned long long* __restrict__ out2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i], e = owned_ptr[i + 1];
  int len = (int)(e - b);
  if (len <= 1) return;
  uint64_t mask = 0ULL;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v < 0 || v >= n) continue;
    int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev >= 0) {
      int pr = part_ext[ev];
      if (pr >= 0 && pr < k) mask |= (1ULL << pr);
    }
  }
  if (__popcll(mask) <= 1) return;
  atomicAdd(out2 + 0, 1ULL);
  if (len <= 64) atomicAdd(out2 + 1, 1ULL);
  uint32_t tag = (len <= 64) ? 3u : 1u;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v < 0 || v >= n) continue;
    int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
    if (ev >= 0) atomicOr(&bnd_ext[ev], tag);
  }
}

__global__ void k_trace_count_u32_bnd(int loc, const uint32_t* __restrict__ loc_bnd,
                                      unsigned long long* __restrict__ out2) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x & 31;
  uint32_t v = (li < loc) ? loc_bnd[li] : 0u;
  unsigned m_all = __ballot_sync(0xffffffffu, (v & 1u) != 0u);
  unsigned m_le64 = __ballot_sync(0xffffffffu, (v & 2u) != 0u);
  if (lane == 0) {
    if (m_all) atomicAdd(out2 + 0, (unsigned long long)__popc(m_all));
    if (m_le64) atomicAdd(out2 + 1, (unsigned long long)__popc(m_le64));
  }
}

__global__ void k_add_shift_part(int loc, int shift, int* __restrict__ part_loc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) part_loc[li] += shift;
}

__global__ void k_fill_mod_part(int loc, int v_lo, int k, int shift, int* __restrict__ part_loc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) part_loc[li] = shift + ((k > 1) ? ((v_lo + li) % k) : 0);
}

__global__ void k_remap_subcomm_hub_owners(int n_hubs, int sub_nr, const int* __restrict__ hub_ids,
                                           int* __restrict__ hub_owner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hubs) return;
  hub_owner[i] = (sub_nr > 1) ? (hub_ids[i] % sub_nr) : 0;
}

__global__ void k_prof_owned_hist(int n_owned, const int64_t* __restrict__ owned_ptr,
                                  int* __restrict__ hist6) {
  __shared__ int sm[5];
  int tid = threadIdx.x;
  if (tid < 5) sm[tid] = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + tid;
  if (i < n_owned) {
    int64_t sz = owned_ptr[i + 1] - owned_ptr[i];
    int b = (sz <= 1) ? 0 : ((sz == 2) ? 1 : ((sz <= 8) ? 2 : ((sz <= 64) ? 3 : 4)));
    atomicAdd(&sm[b], 1);
  }
  __syncthreads();
  if (tid < 5 && sm[tid] > 0) atomicAdd(&hist6[tid], sm[tid]);
}

__global__ void k_prof_hub_hist(int n_own_h, const int* __restrict__ owned_hub_size,
                                int* __restrict__ hist6) {
  __shared__ int sm[6];
  int tid = threadIdx.x;
  if (tid < 6) sm[tid] = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + tid;
  if (i < n_own_h) {
    int sz = owned_hub_size[i];
    int b = (sz <= 1) ? 0 : ((sz == 2) ? 1 : ((sz <= 8) ? 2 : ((sz <= 64) ? 3 : 4)));
    atomicAdd(&sm[b], 1);
    atomicAdd(&sm[5], 1);
  }
  __syncthreads();
  if (tid < 6 && sm[tid] > 0) atomicAdd(&hist6[tid], sm[tid]);
}

__global__ void k_prof_deg_max(int loc, const int64_t* __restrict__ inc_ptr,
                               int* __restrict__ out_max) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t raw = (li < loc) ? (inc_ptr[li + 1] - inc_ptr[li]) : 0LL;
  int deg = (raw > 2000000000LL) ? 2000000000 : (int)raw;
  for (int off = 16; off > 0; off >>= 1) deg = max(deg, __shfl_down_sync(0xffffffffu, deg, off));
  if ((threadIdx.x & 31) == 0 && deg > 0) atomicMax(out_max, deg);
}

// ---------- K-way metric evaluation kernels ----------

__global__ void k_sum_kway_weights(int loc, int k, const int* __restrict__ vw_loc,
                                   const int* __restrict__ part_loc,
                                   unsigned long long* __restrict__ kw) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (k <= 64) {
    __shared__ unsigned long long sm[64];
    int tid = threadIdx.x;
    if (tid < k) sm[tid] = 0ULL;
    __syncthreads();
    if (li < loc) {
      int p = part_loc[li];
      if (p < 0 || p >= k) p = 0;
      int w = vw_loc[li];
      atomicAdd(&sm[p], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
    }
    __syncthreads();
    if (tid < k && sm[tid] > 0ULL) atomicAdd(&kw[tid], sm[tid]);
    return;
  }
  if (li >= loc) return;
  int p = part_loc[li];
  if (p < 0 || p >= k) p = 0;
  int w = vw_loc[li];
  atomicAdd(&kw[p], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
}

__global__ void k_kway_owned_masks(int64_t tot_pins, int n_owned, int n, int v_lo, int v_hi,
                                   int loc, const int* __restrict__ ghost_gid, int n_ghost, int k,
                                   int W, const int64_t* __restrict__ owned_ptr,
                                   const int* __restrict__ owned_data,
                                   const int* __restrict__ part_ext,
                                   unsigned long long* __restrict__ masks) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  if (i < 0) return;
  int v = owned_data[p];
  if (v < 0 || v >= n) return;
  int ev = dev_vtx_to_ext(v, v_lo, v_hi, loc, ghost_gid, n_ghost);
  if (ev < 0) return;
  int pr = part_ext[ev];
  if (pr < 0 || pr >= k) return;
  atomicOr(&masks[(size_t)i * (size_t)W + (size_t)(pr >> 6)], 1ULL << (pr & 63));
}

__global__ void k_kway_hub_masks(int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int k, int W,
                                 const int64_t* __restrict__ hub_ptr,
                                 const int* __restrict__ hub_data,
                                 const int* __restrict__ part_loc,
                                 unsigned long long* __restrict__ masks) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (i < 0) return;
  int v = hub_data[p];
  if (v < v_lo || v >= v_hi) return;
  int pr = part_loc[v - v_lo];
  if (pr < 0 || pr >= k) return;
  atomicOr(&masks[(size_t)i * (size_t)W + (size_t)(pr >> 6)], 1ULL << (pr & 63));
}

__global__ void k_kway_sum_masks(int n_nets, int W, bool unit_net_w, const int* __restrict__ w_arr,
                                 const unsigned long long* __restrict__ masks,
                                 unsigned long long* __restrict__ out_cut,
                                 unsigned long long* __restrict__ out_km1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_nets) return;
  int parts = 0;
  for (int w = 0; w < W; ++w) parts += __popcll(masks[(size_t)i * (size_t)W + (size_t)w]);
  if (parts <= 1) return;
  int wt = (unit_net_w || !w_arr) ? 1 : w_arr[i];
  if (wt < 1) wt = 1;
  atomicAdd(out_cut, (unsigned long long)(uint32_t)wt);
  atomicAdd(out_km1, (unsigned long long)wt * (unsigned long long)(parts - 1));
}

__global__ void k_pack_hub_wmasks_send(int n, int W, const int* __restrict__ send_idx,
                                       const unsigned long long* __restrict__ loc_masks,
                                       int64_t* __restrict__ out_masks) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t tot = (int64_t)n * (int64_t)W;
  if (idx >= tot) return;
  int k = (int)(idx / W);
  int w = (int)(idx % W);
  int hi = send_idx[k];
  out_masks[idx] = (int64_t)loc_masks[(size_t)hi * (size_t)W + (size_t)w];
}

__global__ void k_accum_own_hub_wmasks(int n_recv, int W, const int* __restrict__ recv_slot,
                                       const int64_t* __restrict__ recv_masks,
                                       unsigned long long* __restrict__ own_masks) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t tot = (int64_t)n_recv * (int64_t)W;
  if (idx >= tot) return;
  int k = (int)(idx / W);
  int w = (int)(idx % W);
  int s = recv_slot[k];
  if (s < 0) return;
  unsigned long long m = (unsigned long long)recv_masks[idx];
  if (m) atomicOr(&own_masks[(size_t)s * (size_t)W + (size_t)w], m);
}

bool compute_total_vertex_weight(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                 int64_t* tot_out) {
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, g, dc.rank, nullptr, nullptr, &loc)) return false;
  gpu::DevBuf<int64_t> d_sum(dc);
  if (!d_sum.ensure(1) || cudaMemsetAsync(d_sum.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_all_vw<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, g.vw.ptr, reinterpret_cast<unsigned long long*>(d_sum.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_sum(dc, d_sum)) return false;
  return cudaMemcpyAsync(tot_out, d_sum.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) ==
             cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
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

__global__ void k_rep_fill_inc(int m_sub, int n_sub, const int64_t* __restrict__ owned_ptr,
                               const int* __restrict__ owned_data,
                               const int64_t* __restrict__ inc_ptr, int* __restrict__ v_cur,
                               int* __restrict__ inc_data) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int ai = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (ai >= m_sub) return;
  int64_t eb = owned_ptr[ai];
  int64_t ee = owned_ptr[ai + 1];
  for (int64_t p = eb + lane; p < ee; p += 32) {
    int u = owned_data[p];
    if (u >= 0 && u < n_sub) {
      int pos = atomicAdd(&v_cur[u], 1);
      inc_data[inc_ptr[u] + (int64_t)pos] = ai;
    }
  }
}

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
    if (!d_vdeg.ensure((size_t)n_sub, st) ||
        cudaMemsetAsync(d_vdeg.ptr, 0, (size_t)n_sub * sizeof(int), st) != cudaSuccess) {
      return false;
    }
    k_rep_count_vdeg<<<grid_for(tot_pins), kBlockSize, 0, st>>>(tot_pins, n_sub, sub.owned_data.ptr,
                                                                d_vdeg.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_vdeg.ptr, n_sub, &sub.inc_ptr, nullptr) ||
        cudaMemsetAsync(d_vdeg.ptr, 0, (size_t)n_sub * sizeof(int), st) != cudaSuccess ||
        !sub.inc_data.ensure((size_t)tot_pins)) {
      return false;
    }
    k_rep_fill_inc<<<grid_for((int64_t)m_sub * 32LL), kBlockSize, 0, st>>>(
        m_sub, n_sub, sub.owned_ptr.ptr, sub.owned_data.ptr, sub.inc_ptr.ptr, d_vdeg.ptr,
        sub.inc_data.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  *out_sub = std::move(sub);
  return true;
}

// Build global sub-vertex offsets and remap+dedup flagged local vertices into `out_sub`.
static bool compact_flagged_subgraph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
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
                                 std::vector<int>* v0_out, int64_t* out_tot_pins = nullptr,
                                 int64_t* out_old_max_pins = nullptr,
                                 int64_t* out_est_max_pins = nullptr) {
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
      !gpu::device_dedup_compact_nets(dc, &tmp, /*majority_owner=*/true)) {
    return false;
  }

  bool in_sub = (dc.rank >= r_start && dc.rank < r_start + sub_nr);
  if (in_sub && out_sub) {
    int sub_r = dc.rank - r_start;
    std::vector<int> v0_sub((size_t)sub_nr + 1, 0);
    for (int i = 0; i <= sub_nr; ++i) v0_sub[(size_t)i] = v0_full[(size_t)(r_start + i)];
    if (!tmp.v0.upload(v0_sub)) return false;
    int nh = (int)tmp.hub_ids.len;
    if (nh > 0) {
      k_remap_subcomm_hub_owners<<<grid_for(nh), kBlockSize, 0, st>>>(nh, sub_nr, tmp.hub_ids.ptr,
                                                                      tmp.hub_owner.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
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
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

int64_t compute_global_inc_pins(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g) {
  int64_t p = (int64_t)((g.inc_loc_net.len > 0) ? g.inc_loc_net.len : g.inc_data.len);
  if (p == 0 && g.inc_deferred) p = g.inc_accounted_len;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &p, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
  }
  return p;
}

bool run_single_vcycle(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                       gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                       int64_t tot_w, int glob_cap, bool locked_part, uint64_t vc_seed, int vc_idx,
                       gpu::VCycleStats* out);

bool device_init_kway_replicated_branch(const gpu::DeviceComm& dc,
                                         const gpu::DeviceComm* self_dc_opt,
                                         gpu::DeviceDistGraph* g, int k, int shift,
                                         const gpu::RefineParams& rp, int init_seeds,
                                         double max_leaf_w, bool locked_part, bool allow_rep);

bool coarsest_kway_init_rec(const gpu::DeviceComm& sdc, const gpu::DeviceComm* self_dc_opt,
                            gpu::DeviceDistGraph* g, int k, int shift, const gpu::RefineParams& rp,
                            int init_seeds, double max_leaf_w) {
  cudaStream_t st = sdc.stream;
  if (g->n <= 0) return true;
  if (sdc.nranks > 1 && k > 2 && gpu::device_can_replicate_coarsest(sdc, *g, 4096, 16000000LL)) {
    return device_init_kway_replicated_branch(sdc, self_dc_opt, g, k, shift, rp, init_seeds,
                                              max_leaf_w, /*locked_part=*/false, /*allow_rep=*/true);
  }
  int v_lo = 0, loc = 0;
  if (!graph_v_range(st, *g, sdc.rank, &v_lo, nullptr, &loc)) return false;
  if (!g->part.ensure((size_t)loc)) return false;
  if (k <= 1 || g->n <= k) {
    if (loc > 0) {
      k_fill_mod_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, k, shift, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  int64_t w_cur = 0;
  if (!compute_total_vertex_weight(sdc, *g, &w_cur)) return false;
  double mu = (w_cur > 0) ? ((double)w_cur / (double)k) : 1.0;
  double rem_slack = (mu > 0.0) ? std::max(0.0, max_leaf_w / mu - 1.0) : rp.eps;

  if (k == 2) {
    gpu::RefineParams bp = rp;
    bp.eps = std::max(0.0, rem_slack - 0.0005);
    bool ok = (sdc.nranks > 1)
                  ? gpu::device_init_bisect_replicated(sdc, g, bp, init_seeds,
                                                       /*locked_part=*/false, self_dc_opt)
                  : gpu::device_init_bisect(sdc, g, bp, init_seeds);
    if (!ok) return false;
    if (shift != 0 && loc > 0) {
      k_add_shift_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, shift, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  double d_rem = std::max(1.0, std::ceil(std::log2((double)k)));
  double split_eps = std::max(0.0005, (std::pow(1.0 + rem_slack, 1.0 / d_rem) - 1.0) * 0.85);
  gpu::RefineParams bp = rp;
  bp.eps = split_eps;
  bool bi_ok = (sdc.nranks > 1)
                   ? gpu::device_init_bisect_replicated(sdc, g, bp, init_seeds,
                                                        /*locked_part=*/false, self_dc_opt)
                   : gpu::device_init_bisect(sdc, g, bp, init_seeds);
  if (!bi_ok) return false;

  gpu::DevBuf<int> d_bi_part(sdc), d_out_part;
  if (!d_bi_part.ensure((size_t)loc) || !d_out_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_bi_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  int kl = k / 2;
  int kr = k - kl;

  if (kl == 1) {
    if (loc > 0) {
      k_assign_side_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 0, shift, d_bi_part.ptr,
                                                                d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    gpu::DevBuf<int> d_lmap;
    gpu::DeviceDistGraph g_left;
    bool rep_extract = (sdc.nranks <= 1 && g->hub_ids.len == 0);
    if (!(rep_extract ? extract_replicated_side_subgraph(sdc, *g, 0, &d_lmap, &g_left)
                      : extract_side_subgraph(sdc, *g, 0, &d_lmap, &g_left))) {
      return false;
    }
    if (g_left.n > 0) {
      gpu::RefineParams lp = rp;
      lp.seed += (uint64_t)shift + 1ULL;
      if (!coarsest_kway_init_rec(sdc, self_dc_opt, &g_left, kl, 0, lp, init_seeds, max_leaf_w)) {
        return false;
      }
      if (loc > 0) {
        k_scatter_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 0, shift, g_left.v_lo, g_left.v_hi, d_bi_part.ptr, d_lmap.ptr, g_left.part.ptr,
            d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }

  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bi_part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

  if (kr == 1) {
    if (loc > 0) {
      k_assign_side_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 1, shift + kl, d_bi_part.ptr,
                                                                d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    gpu::DevBuf<int> d_rmap;
    gpu::DeviceDistGraph g_right;
    bool rep_extract = (sdc.nranks <= 1 && g->hub_ids.len == 0);
    if (!(rep_extract ? extract_replicated_side_subgraph(sdc, *g, 1, &d_rmap, &g_right)
                      : extract_side_subgraph(sdc, *g, 1, &d_rmap, &g_right))) {
      return false;
    }
    if (g_right.n > 0) {
      gpu::RefineParams rp_r = rp;
      rp_r.seed += (uint64_t)shift + 1000003ULL;
      if (!coarsest_kway_init_rec(sdc, self_dc_opt, &g_right, kr, 0, rp_r, init_seeds,
                                  max_leaf_w)) {
        return false;
      }
      if (loc > 0) {
        k_scatter_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 1, shift + kl, g_right.v_lo, g_right.v_hi, d_bi_part.ptr, d_rmap.ptr,
            g_right.part.ptr, d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }

  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g->part = std::move(d_out_part);
  g->has_ghosts = false;
  g->ghost_bins = 0;
  return true;
}

bool device_init_kway_replicated_branch(const gpu::DeviceComm& dc,
                                         const gpu::DeviceComm* self_dc_opt,
                                         gpu::DeviceDistGraph* g, int k, int shift,
                                         const gpu::RefineParams& rp, int init_seeds,
                                         double max_leaf_w, bool locked_part, bool allow_rep) {
  if (!g || g->n <= 0) return true;
  bool can_rep = allow_rep && gpu::device_can_replicate_coarsest(dc, *g, 4096, 16000000LL);
  if (!can_rep) {
    if (!locked_part &&
        !coarsest_kway_init_rec(dc, self_dc_opt, g, k, shift, rp, init_seeds, max_leaf_w)) {
      return false;
    }
    return gpu::device_kway_jet_refine(dc, g, k, rp) && gpu::device_kway_rebalance(dc, g, k, rp);
  }

  const gpu::DeviceComm* sdc = &dc;
  gpu::DeviceComm local_self_dc;
  gpu::DeviceDistGraph rep_storage;
  gpu::DeviceDistGraph* target_g = g;
  bool replicated_copy = (dc.nranks > 1 || g->hub_ids.len > 0);
  if (replicated_copy) {
    sdc = self_dc_opt;
    if (!sdc) {
      if (!gpu::init_device_comm(MPI_COMM_SELF, &local_self_dc)) return false;
      sdc = &local_self_dc;
    }
    if (!gpu::device_replicate_graph(dc, *g, *sdc, &rep_storage)) return false;
    target_g = &rep_storage;
  }

  gpu::RefineParams rp_r = rp;
  rp_r.seed = rp.seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL);

  if (!locked_part) {
    if (!coarsest_kway_init_rec(*sdc, sdc, target_g, k, 0, rp_r, init_seeds, max_leaf_w)) {
      return false;
    }
  }
  gpu::RefineParams crp = rp_r;
  crp.rounds = std::max(crp.rounds, 12);
  crp.patience = std::max(crp.patience, 4);
  if (!gpu::device_kway_jet_refine(*sdc, target_g, k, crp) ||
      !gpu::device_kway_rebalance(*sdc, target_g, k, crp)) {
    return false;
  }

  if (dc.nranks <= 1) {
    if (replicated_copy) {
      if (cudaStreamSynchronize(sdc->stream) != cudaSuccess || !g->part.ensure((size_t)g->n) ||
          cudaMemcpyAsync(g->part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
        return false;
      }
    }
    g->has_ghosts = false;
    g->ghost_bins = 0;
    return true;
  }

  int64_t cut = 0, km1 = 0;
  double imb = 0.0;
  bool bal = false;
  if (!gpu::device_kway_metrics(*sdc, *target_g, k, &cut, &km1, &imb, &bal, rp.eps)) return false;

  int64_t loc_key[3] = {bal ? 0LL : 1LL, km1, (int64_t)(imb * 1e9)};
  std::vector<int64_t> all_keys((size_t)dc.nranks * 3, 0);
  {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(loc_key, 3, MPI_LONG_LONG, all_keys.data(), 3, MPI_LONG_LONG, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }
  int best_rank = 0;
  for (int r = 1; r < dc.nranks; ++r) {
    const int64_t* a = &all_keys[(size_t)r * 3];
    const int64_t* b = &all_keys[(size_t)best_rank * 3];
    if (a[0] < b[0] || (a[0] == b[0] && (a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])))) {
      best_rank = r;
    }
  }

  int v_lo = 0, loc = 0;
  if (!graph_v_range(dc.stream, *g, dc.rank, &v_lo, nullptr, &loc)) return false;
  gpu::DevBuf<int> d_bcast_part(dc);
  if (!d_bcast_part.ensure((size_t)g->n)) return false;
  if (dc.rank == best_rank && replicated_copy) {
    if (cudaStreamSynchronize(sdc->stream) != cudaSuccess ||
        cudaMemcpyAsync(d_bcast_part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      return false;
    }
  }
  if (!gpu::device_broadcast(dc, d_bcast_part, best_rank)) return false;
  if (!g->part.ensure((size_t)loc)) return false;
  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bcast_part.ptr + v_lo, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  g->has_ghosts = false;
  g->ghost_bins = 0;
  if (shift != 0 && loc > 0) {
    k_add_shift_part<<<grid_for(loc), kBlockSize, 0, dc.stream>>>(loc, shift, g->part.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool device_init_kway_replicated(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc_opt,
                                 gpu::DeviceDistGraph* g, int k, const gpu::RefineParams& rp,
                                 int init_seeds, int64_t tot_w, bool locked_part) {
  if (!g || g->n <= 0) return true;
  double max_leaf_w = (1.0 + rp.eps) * ((double)tot_w / (double)k);
  return device_init_kway_replicated_branch(dc, self_dc_opt, g, k, 0, rp, init_seeds, max_leaf_w,
                                            locked_part, /*allow_rep=*/true);
}

template <typename DstStats>
void accum_vcycle_phase_stats(const gpu::VCycleStats& src, bool append_levels, DstStats* dst) {
  dst->ms_coarsen += src.ms_coarsen;
  dst->ms_init += src.ms_init;
  dst->ms_refine += src.ms_refine;
  dst->ms_comm_det += src.ms_comm_det;
  dst->ms_refine_finest += src.ms_refine_finest;
  dst->ms_final_rebal += src.ms_final_rebal;
  dst->peak_device_bytes = std::max(dst->peak_device_bytes, src.peak_device_bytes);
  if (dst->coarse_n == 0 || (src.coarse_n > 0 && src.coarse_n < dst->coarse_n)) {
    dst->coarse_n = src.coarse_n;
  }
  if (append_levels) {
    dst->level_stats.insert(dst->level_stats.end(), src.level_stats.begin(),
                            src.level_stats.end());
  }
}

// Shared multi-V-cycle loop with partition locking and monotonic best-partition rollback.
template <typename DstStats, typename EvalFn, typename RestoreFn>
bool run_multi_vcycle_loop(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                           gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                           int64_t tot_w, int glob_cap, int loc, bool record_levels,
                           DstStats* acc, EvalFn&& eval_fn, RestoreFn&& restore_fn) {
  cudaStream_t st = dc.stream;
  int n_vc = std::max(1, params.vcycles);
  int64_t best_obj = 0;
  bool best_bal = false;
  gpu::DevBuf<int> d_best_part(dc);

  for (int vc = 0; vc < n_vc; ++vc) {
    bool locked = (vc > 0);
    if (locked) {
      if (!g->comm_id.ensure((size_t)loc) ||
          (loc > 0 && cudaMemcpyAsync(g->comm_id.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
        return false;
      }
      g->has_comm_id = true;
    }
    gpu::VCycleStats st_vc{};
    uint64_t vc_seed = params.seed ^ ((uint64_t)vc * 0x9e3779b97f4a7c15ull);
    if (!run_single_vcycle(dc, self_dc, g, k, params, tot_w, glob_cap, locked, vc_seed, vc,
                           &st_vc)) {
      return false;
    }

    int64_t obj = 0;
    bool bal = false;
    if (!eval_fn(vc, st_vc, &obj, &bal)) return false;

    bool want_lvls = record_levels && (params.prof || vc == 0);
    accum_vcycle_phase_stats(st_vc, want_lvls, acc);

    if (vc == 0 || (bal && !best_bal) || (bal == best_bal && obj < best_obj)) {
      best_bal = bal;
      best_obj = obj;
      if (n_vc > 1) {
        if (!d_best_part.ensure((size_t)loc) ||
            (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
          return false;
        }
      }
    } else {
      // Restore monotonic best partition and stop extra V-cycles if stalled
      if ((loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) ||
          !restore_fn()) {
        return false;
      }
      break;
    }
  }

  int64_t glob_peak = acc->peak_device_bytes;
  if (dc.nranks > 1) {
    gpu::ScopedProfToggle _pt(dc, false);
    MPI_Allreduce(&acc->peak_device_bytes, &glob_peak, 1, MPI_LONG_LONG, MPI_MAX, dc.comm);
  }
  acc->peak_device_bytes = glob_peak;
  return true;
}

bool bisect_vcycle_impl(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                        gpu::DeviceDistGraph* g, const gpu::VCycleParams& params,
                        gpu::VCycleStats* stats, bool record_levels = true) {
  if (!g) return false;
  auto t_all0 = std::chrono::steady_clock::now();
  cudaStream_t st = dc.stream;

  if (g->n <= 0) {
    if (stats) *stats = gpu::VCycleStats{};
    return true;
  }
  if (g->n_orig <= 0) g->n_orig = g->n;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;

  int64_t tot_w = 0;
  if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;
  int glob_cap = (int)std::max<int64_t>(
      2, std::min<int64_t>(tot_w / std::max(1, std::max(params.fold_at, params.c_max_div)),
                           (int64_t)(params.c_max_frac * (double)tot_w)));
  if (glob_cap < 2) glob_cap = 2;

  gpu::VCycleStats acc{};
  int64_t best_w0 = 0, best_w1 = 0, best_cut = 0;
  bool best_bal = false;
  auto eval_2way = [&](int vc, const gpu::VCycleStats& st_vc, int64_t* out_cut, bool* out_bal) {
    int64_t w0 = 0, w1 = 0, cut = 0;
    if (!gpu::device_part_weights(dc, *g, &w0, &w1) ||
        !gpu::device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    if (vc == 0) {
      acc.levels = st_vc.levels;
      acc.kept_frames = st_vc.kept_frames;
      acc.coarse_n = st_vc.coarse_n;
    }
    if (vc == 0 || (bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      best_bal = bal;
      best_cut = cut;
      best_w0 = w0;
      best_w1 = w1;
    }
    *out_cut = cut;
    *out_bal = bal;
    return true;
  };
  auto restore_2way = [&]() { return gpu::device_refresh_ghosts(dc, g); };

  if (!run_multi_vcycle_loop(dc, self_dc, g, /*k=*/2, params, tot_w, glob_cap, loc, record_levels,
                             &acc, eval_2way, restore_2way)) {
    return false;
  }

  if (stats) {
    stats->levels = acc.levels;
    stats->kept_frames = acc.kept_frames;
    stats->coarse_n = acc.coarse_n;
    stats->final_cut = best_cut;
    stats->w0 = best_w0;
    stats->w1 = best_w1;
    stats->balanced = best_bal;
    stats->ms_coarsen = acc.ms_coarsen;
    stats->ms_init = acc.ms_init;
    stats->ms_refine = acc.ms_refine;
    stats->ms_comm_det = acc.ms_comm_det;
    stats->ms_refine_finest = acc.ms_refine_finest;
    stats->ms_final_rebal = acc.ms_final_rebal;
    stats->ms_total = ms_since(t_all0);
    stats->peak_device_bytes = acc.peak_device_bytes;
    stats->level_stats = std::move(acc.level_stats);
  }
  return true;
}

bool partition_kway_rec(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                        gpu::DeviceDistGraph* g, int k, int shift, const gpu::VCycleParams& params,
                        double max_leaf_w, gpu::KWayStats* acc_stats, int depth = 0) {
  cudaStream_t st = dc.stream;
  if (g->n <= 0) return true;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;

  int64_t w_cur = 0;
  if (!compute_total_vertex_weight(dc, *g, &w_cur)) return false;
  double mu = (k > 0 && w_cur > 0) ? ((double)w_cur / (double)k) : 1.0;
  double rem_slack = (mu > 0.0) ? std::max(0.0, max_leaf_w / mu - 1.0) : params.eps;

  if (k <= 2) {
    gpu::VCycleParams bp = params;
    bp.eps = std::max(0.0, rem_slack - 0.0005);
    if (g->n < 65536) bp.vcycles = 1;
    gpu::VCycleStats bst;
    if (!bisect_vcycle_impl(dc, self_dc, g, bp, &bst, depth == 0)) return false;
    if (acc_stats) accum_vcycle_phase_stats(bst, depth == 0 && params.prof, acc_stats);
    if (shift != 0 && loc > 0) {
      k_add_shift_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, shift, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  // Adaptive per-split tolerance preserving global leaf max weight <= max_leaf_w
  double d_rem = std::max(1.0, std::ceil(std::log2((double)k)));
  double split_eps = std::max(0.0005, (std::pow(1.0 + rem_slack, 1.0 / d_rem) - 1.0) * 0.85);
  gpu::VCycleParams bp = params;
  bp.eps = split_eps;
  if (g->n < 65536) bp.vcycles = 1;
  gpu::VCycleStats bst;
  if (!bisect_vcycle_impl(dc, self_dc, g, bp, &bst, depth == 0)) return false;
  if (acc_stats) accum_vcycle_phase_stats(bst, depth == 0 && params.prof, acc_stats);

  gpu::DevBuf<int> d_bi_part(dc), d_out_part;
  if (!d_bi_part.ensure((size_t)loc) || !d_out_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_bi_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

  int kl = k / 2;
  int kr = k - kl;

  // Split ranks into a left communicator [0, nr_l) and a right communicator [nr_l, nranks).
  // The two sides coarsen, solve, and refine at the same time.
  if (params.deep_mgp && dc.nranks >= 2 && kl >= 2 && kr >= 2) {
    int nr_l = std::max(1, std::min(dc.nranks - 1, (dc.nranks * kl) / k));
    int nr_r = dc.nranks - nr_l;
    int my_side = (dc.rank < nr_l) ? 0 : 1;
    int sub_nr = (my_side == 0) ? nr_l : nr_r;
    int my_k = (my_side == 0) ? kl : kr;

    gpu::DevBuf<int> d_lmap(dc), d_rmap(dc);
    std::vector<int> v0_left_full, v0_right_full;
    int n_left = 0, n_right = 0;
    gpu::DeviceDistGraph g_my;

    if (!extract_side_subgraph_for_subcomm(dc, *g, 0, 0, nr_l, &d_lmap, &n_left, &v0_left_full,
                                           (my_side == 0) ? &g_my : nullptr)) {
      return false;
    }
    if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bi_part.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (!extract_side_subgraph_for_subcomm(dc, *g, 1, nr_l, nr_r, &d_rmap, &n_right, &v0_right_full,
                                           (my_side == 1) ? &g_my : nullptr)) {
      return false;
    }

    gpu::KWayStats sub_ks{};
    int sub_ok = 1;
    // MPI_Comm_split is collective over ALL ranks in dc.comm whenever either branch has >1 rank
    MPI_Comm sub_mpi = MPI_COMM_NULL;
    if (nr_l > 1 || nr_r > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Comm_split(dc.comm, my_side, dc.rank, &sub_mpi) != MPI_SUCCESS) {
        sub_ok = 0;
      }
    }

    auto tsub0 = std::chrono::steady_clock::now();
    if (sub_ok && g_my.n > 0) {
      gpu::VCycleParams sp = params;
      sp.seed += (uint64_t)(my_side == 0 ? (shift + 1) : (shift + 1000003));
      if (sub_nr == 1) {
        if (!partition_kway_rec(*self_dc, self_dc, &g_my, my_k, 0, sp, max_leaf_w, &sub_ks,
                                depth + 1) ||
            cudaStreamSynchronize(self_dc->stream) != cudaSuccess) {
          sub_ok = 0;
        }
      } else {
        gpu::DeviceComm sub_dc;
        if (sub_mpi == MPI_COMM_NULL ||
            !gpu::init_device_comm(sub_mpi, &sub_dc, /*forced_node_size=*/0, dc.rma_counts_mode,
                                   dc.two_tier_mode)) {
          sub_ok = 0;
        } else {
          sub_dc.prof_enabled = params.prof;
          if (!partition_kway_rec(sub_dc, self_dc, &g_my, my_k, 0, sp, max_leaf_w, &sub_ks,
                                  depth + 1) ||
              cudaStreamSynchronize(sub_dc.stream) != cudaSuccess) {
            sub_ok = 0;
          }
          if (params.prof) dc.prof.add(sub_dc.prof);
        }
        sub_dc.reset();
      }
    }
    double my_sub_ms = ms_since(tsub0);
    if (sub_mpi != MPI_COMM_NULL) MPI_Comm_free(&sub_mpi);

    int all_ok = 0;
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      MPI_Allreduce(&sub_ok, &all_ok, 1, MPI_INT, MPI_MIN, dc.comm);
    }
    if (!all_ok) return false;

    // Pull the finished sub-branch labels back onto the local vertices.
    gpu::DevBuf<int> d_empty, d_v0_side(dc), d_got(dc);
    if (n_left > 0) {
      int l_v_lo = v0_left_full[(size_t)dc.rank];
      int l_v_hi = v0_left_full[(size_t)dc.rank + 1];
      int l_loc = std::max(0, l_v_hi - l_v_lo);
      if (!d_v0_side.upload(v0_left_full) || !d_got.ensure((size_t)loc) ||
          !gpu::device_gather_by_gid(dc, n_left, l_v_lo, l_v_hi, l_loc, d_v0_side,
                                     (my_side == 0) ? g_my.part : d_empty, d_lmap.ptr, loc, -1,
                                     d_got.ptr)) {
        return false;
      }
      if (loc > 0) {
        k_combine_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 0, shift, d_bi_part.ptr, d_got.ptr, d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (n_right > 0) {
      int r_v_lo = v0_right_full[(size_t)dc.rank];
      int r_v_hi = v0_right_full[(size_t)dc.rank + 1];
      int r_loc = std::max(0, r_v_hi - r_v_lo);
      if (!d_v0_side.upload(v0_right_full) || !d_got.ensure((size_t)loc) ||
          !gpu::device_gather_by_gid(dc, n_right, r_v_lo, r_v_hi, r_loc, d_v0_side,
                                     (my_side == 1) ? g_my.part : d_empty, d_rmap.ptr, loc, -1,
                                     d_got.ptr)) {
        return false;
      }
      if (loc > 0) {
        k_combine_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 1, shift + kl, d_bi_part.ptr, d_got.ptr, d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;

    if (acc_stats) {
      gpu::ScopedProfToggle _pt(dc, false);
      double times[5] = {sub_ks.ms_coarsen, sub_ks.ms_init, sub_ks.ms_refine,
                         (my_side == 0) ? my_sub_ms : 0.0, (my_side == 1) ? my_sub_ms : 0.0};
      MPI_Allreduce(MPI_IN_PLACE, times, 5, MPI_DOUBLE, MPI_MAX, dc.comm);
      acc_stats->ms_coarsen += times[0];
      acc_stats->ms_init += times[1];
      acc_stats->ms_refine += times[2];
      int64_t pk = sub_ks.peak_device_bytes;
      MPI_Allreduce(MPI_IN_PLACE, &pk, 1, MPI_LONG_LONG, MPI_MAX, dc.comm);
      acc_stats->peak_device_bytes = std::max(acc_stats->peak_device_bytes, pk);
      if (params.prof) {
        gpu::DeepSplitStat ds;
        ds.depth = depth;
        ds.k = k;
        ds.kl = kl;
        ds.kr = kr;
        ds.nr_l = nr_l;
        ds.nr_r = nr_r;
        ds.n_left = n_left;
        ds.n_right = n_right;
        ds.ms_left = times[3];
        ds.ms_right = times[4];
        acc_stats->deep_splits.push_back(ds);
        if (!collect_sub_deep_splits(dc, nr_l, my_side, sub_ks.deep_splits,
                                     &acc_stats->deep_splits)) {
          return false;
        }
      }
    }

    g->part = std::move(d_out_part);
    return true;
  }

  // Left half (part == 0 -> [shift .. shift + kl - 1])
  if (kl == 1) {
    if (loc > 0) {
      k_assign_side_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 0, shift, d_bi_part.ptr,
                                                                d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    gpu::DevBuf<int> d_lmap;
    gpu::DeviceDistGraph g_left;
    if (!extract_side_subgraph(dc, *g, 0, &d_lmap, &g_left)) {
      return false;
    }
    if (g_left.n > 0) {
      gpu::VCycleParams lp = params;
      lp.seed += (uint64_t)shift + 1ULL;
      if (!partition_kway_rec(dc, self_dc, &g_left, kl, 0, lp, max_leaf_w, acc_stats, depth + 1)) {
        return false;
      }
      if (loc > 0) {
        k_scatter_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 0, shift, g_left.v_lo, g_left.v_hi, d_bi_part.ptr, d_lmap.ptr, g_left.part.ptr,
            d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }

  // Ensure g->part still holds d_bi_part before extracting right half
  if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_bi_part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

  // Right half (part == 1 -> [shift + kl .. shift + k - 1])
  if (kr == 1) {
    if (loc > 0) {
      k_assign_side_const<<<grid_for(loc), kBlockSize, 0, st>>>(loc, 1, shift + kl, d_bi_part.ptr,
                                                                d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    gpu::DevBuf<int> d_rmap;
    gpu::DeviceDistGraph g_right;
    if (!extract_side_subgraph(dc, *g, 1, &d_rmap, &g_right)) {
      return false;
    }
    if (g_right.n > 0) {
      gpu::VCycleParams rp = params;
      rp.seed += (uint64_t)shift + 1000003ULL;
      if (!partition_kway_rec(dc, self_dc, &g_right, kr, 0, rp, max_leaf_w, acc_stats,
                              depth + 1)) {
        return false;
      }
      if (loc > 0) {
        k_scatter_sub_labels_loc<<<grid_for(loc), kBlockSize, 0, st>>>(
            loc, 1, shift + kl, g_right.v_lo, g_right.v_hi, d_bi_part.ptr, d_rmap.ptr,
            g_right.part.ptr, d_out_part.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g->part = std::move(d_out_part);
  return true;
}

int lse_mode_for_level(int level) {
  if (level != 0) return 0;
  const char* e = std::getenv("DIST_PATOH_LSE");
  if (!e || e[0] == '\0' || e[0] == '0') return 0;
  if (std::strcmp(e, "polish") == 0) return 2;
  if (std::strcmp(e, "compare") == 0 || std::strcmp(e, "1") == 0) return 1;
  return 0;
}

bool weights_within_eps(int64_t w0, int64_t w1, double eps) {
  double cap = (1.0 + eps) * (double)(w0 + w1) / 2.0 + 1e-6;
  return (double)w0 <= cap && (double)w1 <= cap;
}

bool lse_beats_jet(const gpu::LseRangeResult& lr, bool bal_jet, int64_t cut_jet) {
  if (!lr.ran) return false;
  if (lr.balanced != bal_jet) return lr.balanced;
  return lr.cut < cut_jet;
}

// Finest-level k=2 gate. compare: Jet+FM and annealed LSE both start from the
// projected labeling; the better balanced cut is kept. polish: LSE starts from
// the Jet+FM labeling and replaces it only when the exact cut improves.
// Coarser levels do not call this. Their start labeling is the Jet projection.
bool k2_refine_maybe_lse(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                         gpu::DeviceDistGraph& fine, const gpu::RefineParams& lrp, bool do_loc_fm,
                         int lse_mode, int vc_idx) {
  auto jet_fm = [&]() -> bool {
    if (!gpu::device_jet_refine(dc, &fine, lrp)) return false;
    if (do_loc_fm && !gpu::device_localized_fm_bisect(dc, &fine, lrp, self_dc)) return false;
    return true;
  };
  if (lse_mode == 0) return jet_fm();

  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, fine, dc.rank, nullptr, nullptr, &loc)) return false;

  gpu::DevBuf<int> proj(dc);
  gpu::DevBuf<int> jet_part(dc);
  if (lse_mode == 1) {
    if (!proj.ensure((size_t)loc)) return false;
    if (loc > 0 && cudaMemcpyAsync(proj.ptr, fine.part.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
  }
  if (!jet_fm()) return false;

  int64_t cut_jet = 0;
  int64_t w0j = 0;
  int64_t w1j = 0;
  if (!gpu::device_cut_connectivity(dc, fine, &cut_jet) ||
      !gpu::device_part_weights(dc, fine, &w0j, &w1j)) {
    return false;
  }
  bool bal_jet = weights_within_eps(w0j, w1j, lrp.eps);
  if (!jet_part.ensure((size_t)loc)) return false;
  if (loc > 0 && cudaMemcpyAsync(jet_part.ptr, fine.part.ptr, (size_t)loc * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }
  if (lse_mode == 1) {
    if (loc > 0 && cudaMemcpyAsync(fine.part.ptr, proj.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    fine.has_ghosts = false;
    fine.ghost_bins = 0;
  }

  gpu::LseRangeResult lr;
  if (!gpu::device_lse_range_refine(dc, &fine, lrp, &lr)) return false;
  bool keep = lse_beats_jet(lr, bal_jet, cut_jet);
  if (!keep) {
    if (loc > 0 && cudaMemcpyAsync(fine.part.ptr, jet_part.ptr, (size_t)loc * sizeof(int),
                                   cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    fine.has_ghosts = false;
    fine.ghost_bins = 0;
  }
  if (dc.rank == 0) {
    const char* mode = (lse_mode == 2) ? "polish" : "compare";
    std::fprintf(stderr,
                 "[LSE] vc=%d mode=%s ran=%d skip=%s cut_jet=%lld cut_lse=%lld kept=%s "
                 "bal_jet=%d bal_lse=%d wj=%lld/%lld wl=%lld/%lld thr=%d moved=%d mean_x=%.4f\n",
                 vc_idx, mode, (int)lr.ran, lr.skip ? lr.skip : "-", (long long)cut_jet,
                 (long long)lr.cut, keep ? "lse" : "jet", (int)bal_jet, (int)lr.balanced,
                 (long long)w0j, (long long)w1j, (long long)lr.w0, (long long)lr.w1,
                 lr.best_threshold, lr.n_moved, lr.mean_x);
    std::fflush(stderr);
  }
  return true;
}

bool run_single_vcycle(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                       gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                       int64_t tot_w, int glob_cap, bool locked_part, uint64_t vc_seed,
                       int vc_idx, gpu::VCycleStats* out) {
  cudaStream_t st = dc.stream;

  struct Frame {
    gpu::DeviceDistGraph g;
    gpu::DevBuf<int> up;
  };
  std::vector<Frame> stack;
  std::vector<int> frame_lstat_idx;
  stack.push_back(Frame{std::move(*g), {}});
  frame_lstat_idx.push_back(-1);

  int64_t live_bytes = stack.back().g.device_bytes();
  int64_t peak_bytes = live_bytes;
  int64_t dev_total_bytes = 0;
  {
    size_t f_b = 0, t_b = 0;
    if (cudaMemGetInfo(&f_b, &t_b) == cudaSuccess) dev_total_bytes = (int64_t)t_b;
  }
  const int64_t stack_budget_bytes =
      (dev_total_bytes > 0) ? (int64_t)(0.38 * (double)dev_total_bytes) : (16LL << 30);
  double ms_coarsen = 0.0, ms_init = 0.0, ms_refine = 0.0;
  double ms_comm_det = 0.0, ms_refine_finest = 0.0;
  std::vector<gpu::LevelStat> lstats;

  static const bool mem_trace = (std::getenv("DIST_PATOH_MEM_TRACE") != nullptr);
  auto trace_mem = [&](const char* tag, int lvl) {
    if (!mem_trace) return;
    size_t f_b = 0, t_b = 0;
    cudaMemGetInfo(&f_b, &t_b);
    double used_gb = (double)(t_b - f_b) / (1024.0 * 1024.0 * 1024.0);
    const auto& bg = stack.back().g;
    std::fprintf(
        stderr,
        "[MEM r%d/%d k=%d vc=%d lv=%d %s] hbm=%.2fGiB live=%.2fGiB n=%d loc=%d nn=%d "
        "gMB=%.1f own=%zu hub=%zu inc=%zu incl=%zu haloMB=%.1f\n",
        dc.rank, dc.nranks, k, vc_idx, lvl, tag, used_gb,
        (double)live_bytes / (1024.0 * 1024.0 * 1024.0), bg.n, bg.loc, bg.nnets,
        (double)bg.device_bytes() / (1048576.0), bg.owned_data.len, bg.hub_data.len,
        bg.inc_data.len, bg.inc_loc_net.len,
        (double)(bg.vtx_halo.device_bytes() + bg.g0_flat.bytes() + bg.g1_flat.bytes()) / 1048576.0);
  };
  trace_mem("start", -1);

  // Optional GPU modularity-weighted community guidance for V-cycle 1 fine levels
  if (!locked_part && params.community_coarsen && stack.back().g.n >= 4096 &&
      !stack.back().g.has_comm_id) {
    auto tcom0 = std::chrono::steady_clock::now();
    if (!gpu::device_detect_communities(dc, &stack.back().g, 8, vc_seed)) return false;
    ms_comm_det = ms_since(tcom0);
    ms_coarsen += ms_comm_det;
    trace_mem("comm_det", -1);
  }

  // --- Phase 1: GPU-Resident Coarsening Hierarchy ---
  int fold_target =
      (k > 2) ? std::min(1536, std::max(params.fold_at, 32 * k)) : std::max(2, params.fold_at);
  int levels = 0;
  int stall_levels = 0;
  int pin_stall_levels = 0;
  int64_t prev_pins = locked_part ? compute_global_inc_pins(dc, stack.back().g) : 0;
  {
  // Direct hub reshard for this coarsen loop. Cleared before materialize and refinement.
  struct LockedDirectGuard {
    LockedDirectGuard() { gpu::device_set_locked_direct(true); }
    ~LockedDirectGuard() { gpu::device_set_locked_direct(false); }
    LockedDirectGuard(const LockedDirectGuard&) = delete;
    LockedDirectGuard& operator=(const LockedDirectGuard&) = delete;
  } lock_direct;
  while (stack.back().g.n > fold_target && levels < params.max_levels) {
    int prev_n = stack.back().g.n;
    int prev_nnets = stack.back().g.nnets;
    int denom = std::max(prev_n / 2, std::max(1, fold_target));
    int lvl_cap = (int)std::max<int64_t>(8, (int64_t)(2.5 * (double)tot_w / (double)denom));
    lvl_cap = std::min(glob_cap, lvl_cap);
    gpu::CoarsenParams cp;
    cp.c_max = std::max(2, lvl_cap);
    cp.seed = vc_seed;
    cp.pass_seed = levels;

    auto tc0 = std::chrono::steady_clock::now();
    gpu::CoarsenOutput cout;
    if (!gpu::device_coarsen_once(dc, stack.back().g, cp, &cout)) return false;
    double c_ms = ms_since(tc0);
    ms_coarsen += c_ms;
    if (!cout.shrunk || cout.ncoarse <= 0) {
      // Drop community labels when they stall contraction and retry this level
      if (!locked_part && stack.back().g.has_comm_id) {
        stack.back().g.comm_id.reset();
        stack.back().g.has_comm_id = false;
        continue;
      }
      break;
    }

    int64_t nxt_bytes = cout.coarse.device_bytes() + cout.coarse_of.bytes();
    peak_bytes = std::max(peak_bytes, live_bytes + nxt_bytes);

    bool drop_mid = false;
    if (params.stack_stride > 1.0 && stack.size() >= 2) {
      int prev_kept_n = stack[stack.size() - 2].g.n;
      int cur_n = stack.back().g.n;
      int64_t b3[3] = {stack[stack.size() - 2].g.device_bytes(), stack.back().g.device_bytes(),
                       live_bytes};
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Allreduce(MPI_IN_PLACE, b3, 3, MPI_LONG_LONG, MPI_MAX, dc.comm);
      }
      if (b3[1] > (128LL << 20)) {
        bool bytes_dropped = ((double)b3[0] >= (double)b3[1] * 1.45);
        double v_stride = (b3[1] > (2LL << 30)) ? 2.5 : ((b3[1] > (512LL << 20)) ? 2.0 : 1.75);
        bool verts_dropped_big =
            ((double)prev_kept_n >= (double)cur_n * v_stride) &&
            (b3[2] + b3[1] <= stack_budget_bytes);
        drop_mid = !(bytes_dropped || verts_dropped_big);
      } else if ((double)prev_kept_n < (double)cur_n * params.stack_stride) {
        drop_mid = true;
      }
    }

    if (drop_mid) {
      auto& prev_up = stack[stack.size() - 2].up;
      const auto& mid_g = stack.back().g;
      gpu::DevBuf<int> new_up;
      if (!new_up.ensure(prev_up.len) ||
          !gpu::device_gather_by_gid(dc, mid_g.n, mid_g.v_lo, mid_g.v_hi, mid_g.loc, mid_g.v0,
                                     cout.coarse_of, prev_up.ptr, (int)prev_up.len, -1,
                                     new_up.ptr)) {
        return false;
      }
      prev_up = std::move(new_up);
      live_bytes -= stack.back().g.device_bytes();
      stack.back() = Frame{std::move(cout.coarse), {}};
      live_bytes += stack.back().g.device_bytes();
    } else {
      stack.back().up = std::move(cout.coarse_of);
      live_bytes += stack.back().up.bytes();
      stack.push_back(Frame{std::move(cout.coarse), {}});
      live_bytes += stack.back().g.device_bytes();
    }

    gpu::LevelStat ls;
    ls.vcycle = vc_idx;
    ls.level = levels;
    ls.kept = 1;
    ls.n_in = prev_n;
    ls.n_out = stack.back().g.n;
    ls.nnets_out = stack.back().g.nnets;
    ls.ms_coarsen = c_ms;
    ls.dev_bytes = stack.back().g.device_bytes();
    if (params.prof) {
      gpu::ScopedProfToggle _pt(dc, false);
      const auto& cg = stack.back().g;
      int loc_cg = 0;
      graph_v_range(st, cg, dc.rank, nullptr, nullptr, &loc_cg);
      int64_t loc_pins =
          (int64_t)((cg.inc_loc_net.len > 0) ? cg.inc_loc_net.len : cg.inc_data.len);
      if (loc_pins == 0 && cg.inc_deferred) loc_pins = cg.inc_accounted_len;
      int64_t tot_pins = loc_pins;
      int64_t pins_min = loc_pins, pins_max = loc_pins;
      int64_t own_max = (int64_t)cg.owned_data.len, hub_max = (int64_t)cg.hub_data.len;
      if (dc.nranks > 1) {
        long long s3[3] = {(long long)loc_pins, (long long)cg.owned_data.len,
                           (long long)cg.hub_data.len};
        long long mn_p = s3[0], mx3[3] = {s3[0], s3[1], s3[2]};
        MPI_Allreduce(&loc_pins, &tot_pins, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
        MPI_Allreduce(&s3[0], &mn_p, 1, MPI_LONG_LONG, MPI_MIN, dc.comm);
        MPI_Allreduce(s3, mx3, 3, MPI_LONG_LONG, MPI_MAX, dc.comm);
        pins_min = (int64_t)mn_p;
        pins_max = (int64_t)mx3[0];
        own_max = (int64_t)mx3[1];
        hub_max = (int64_t)mx3[2];
      }
      ls.inc_pins = tot_pins;
      ls.inc_pins_min = pins_min;
      ls.inc_pins_max = pins_max;
      ls.owned_pins_max = own_max;
      ls.hub_pins_max = hub_max;
      ScratchBuf<int> d_hist7;
      if (d_hist7.ensure(7, st) && cudaMemsetAsync(d_hist7.ptr, 0, 7 * sizeof(int), st) == cudaSuccess) {
        if (cg.owned_ids.len > 0) {
          k_prof_owned_hist<<<grid_for((int64_t)cg.owned_ids.len), kBlockSize, 0, st>>>(
              (int)cg.owned_ids.len, cg.owned_ptr.ptr, d_hist7.ptr);
        }
        if (cg.n_owned_hubs > 0 && cg.owned_hub_size.len == (size_t)cg.n_owned_hubs) {
          k_prof_hub_hist<<<grid_for(cg.n_owned_hubs), kBlockSize, 0, st>>>(
              cg.n_owned_hubs, cg.owned_hub_size.ptr, d_hist7.ptr);
        }
        if (loc_cg > 0 && cg.inc_ptr.ptr && cg.inc_ptr.len >= (size_t)loc_cg + 1) {
          k_prof_deg_max<<<grid_for(loc_cg), kBlockSize, 0, st>>>(loc_cg, cg.inc_ptr.ptr,
                                                                  d_hist7.ptr + 6);
        }
        int h7[7] = {};
        if (cudaMemcpyAsync(h7, d_hist7.ptr, 7 * sizeof(int), cudaMemcpyDeviceToHost, st) ==
                cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess) {
          int gh6[6] = {h7[0], h7[1], h7[2], h7[3], h7[4], h7[5]};
          int glob_max = h7[6];
          if (dc.nranks > 1) {
            MPI_Allreduce(MPI_IN_PLACE, gh6, 6, MPI_INT, MPI_SUM, dc.comm);
            MPI_Allreduce(&h7[6], &glob_max, 1, MPI_INT, MPI_MAX, dc.comm);
          }
          ls.net_le1 = gh6[0];
          ls.net_sz2 = gh6[1];
          ls.net_3_8 = gh6[2];
          ls.net_9_64 = gh6[3];
          ls.net_gt64 = gh6[4];
          ls.net_sharded = gh6[5];
          ls.max_deg = glob_max;
        }
      }
    }
    int ls_idx = (int)lstats.size();
    lstats.push_back(ls);
    if (drop_mid) {
      if (frame_lstat_idx.back() >= 0) lstats[(size_t)frame_lstat_idx.back()].kept = 0;
      frame_lstat_idx.back() = ls_idx;
    } else {
      frame_lstat_idx.push_back(ls_idx);
    }

    ++levels;
    trace_mem("coarsen", levels);
    // Clear community labels after early fine levels
    if (!locked_part && stack.back().g.has_comm_id &&
        (levels >= 3 || (double)stack.back().g.n > (double)prev_n * 0.85)) {
      stack.back().g.comm_id.reset();
      stack.back().g.has_comm_id = false;
    }

    if (stack.back().g.n <= 1024 && stack.back().g.nnets > 3000000) break;

    double shrink_thresh = (levels >= 4) ? (1.0 - params.min_shrink_pct) : 0.98;
    int64_t cur_pins = locked_part ? compute_global_inc_pins(dc, stack.back().g) : 0;
    bool stalled_v = ((double)stack.back().g.n > (double)prev_n * shrink_thresh);
    int core_n_lim = std::max(2048, fold_target * 2);
    bool stalled_core_nets =
        (stack.back().g.n <= core_n_lim && prev_nnets > 0 &&
         (double)stack.back().g.nnets > (double)prev_nnets * 0.995 &&
         (double)stack.back().g.n > (double)prev_n * 0.75);
    bool stalled_locked_pins =
        (locked_part && levels >= 4 && prev_pins > 0 && prev_nnets > 0 &&
         (double)cur_pins > (double)prev_pins * 0.99 &&
         (double)stack.back().g.nnets > (double)prev_nnets * 0.995 &&
         (double)stack.back().g.n > (double)prev_n * 0.78);
    prev_pins = cur_pins;
    if (stalled_v || stalled_core_nets) {
      if (++stall_levels >= 2) break;
      pin_stall_levels = 0;
    } else if (stalled_locked_pins) {
      stall_levels = 0;
      if (++pin_stall_levels >= 3) break;
    } else {
      stall_levels = 0;
      pin_stall_levels = 0;
    }
  }
  }

  int coarse_n = stack.back().g.n;
  int kept_frames = (int)stack.size();
  for (auto& fr : stack) {
    if (!gpu::device_materialize_incidence(dc, &fr.g)) return false;
  }

  // --- Phase 2: Coarsest Initial Partitioning (or Exact Locked Projection in V-Cycle 2+) ---
  gpu::RefineParams rp;
  rp.eps = params.eps;
  rp.rounds = params.refine_rounds;
  rp.patience = params.refine_patience;
  rp.seed = vc_seed;
  rp.pfanout = params.pfanout;

  auto ti0 = std::chrono::steady_clock::now();
  gpu::DeviceDistGraph& coarse_g = stack.back().g;
  bool do_locked = (locked_part && coarse_g.has_comm_id);
  if (do_locked) {
    int c_loc = coarse_g.loc;
    if (!coarse_g.part.ensure((size_t)c_loc) ||
        (c_loc > 0 && cudaMemcpyAsync(coarse_g.part.ptr, coarse_g.comm_id.ptr,
                                      (size_t)c_loc * sizeof(int), cudaMemcpyDeviceToDevice,
                                      st) != cudaSuccess)) {
      return false;
    }
  }
  coarse_g.comm_id.reset();
  coarse_g.has_comm_id = false;
  if (k == 2) {
    if (!gpu::device_init_bisect_replicated(dc, &coarse_g, rp, params.init_seeds, do_locked,
                                            self_dc)) {
      return false;
    }
  } else {
    if (!device_init_kway_replicated(dc, self_dc, &coarse_g, k, rp, params.init_seeds, tot_w,
                                     do_locked)) {
      return false;
    }
  }
  if (do_locked) {
    ms_refine += ms_since(ti0);
  } else {
    ms_init = ms_since(ti0);
  }
  trace_mem("init", levels);

  static const bool refine_trace = (std::getenv("DIST_PATOH_REFINE_TRACE") != nullptr);
  auto trace_refine = [&](gpu::DeviceDistGraph& tg, int lvl, const char* phase) {
    if (!refine_trace) return;
    if (!gpu::device_ensure_net_plans(dc, &tg)) return;
    int v_lo = 0, v_hi = 0, tloc = 0;
    if (!graph_v_range(st, tg, dc.rank, &v_lo, &v_hi, &tloc)) return;
    if (k == 2) {
      if (!gpu::device_refresh_ghosts(dc, &tg, 255)) return;
      int64_t tcut = 0;
      if (!gpu::device_cut_connectivity(dc, tg, &tcut)) return;
      ScratchBuf<unsigned long long> d_v3, d_n3;
      if (!d_v3.ensure(3, st) || !d_n3.ensure(3, st) ||
          cudaMemsetAsync(d_v3.ptr, 0, 3 * sizeof(unsigned long long), st) != cudaSuccess ||
          cudaMemsetAsync(d_n3.ptr, 0, 3 * sizeof(unsigned long long), st) != cudaSuccess) {
        return;
      }
      if (tloc > 0) {
        k_trace_bnd_k2<<<grid_for(tloc), kBlockSize, 0, st>>>(tloc, tg.inc_ptr.ptr, tg.g0_flat.ptr,
                                                              tg.g1_flat.ptr, d_v3.ptr);
      }
      if (tg.owned_ids.len > 0) {
        k_trace_nets_k2<<<grid_for((int64_t)tg.owned_ids.len), kBlockSize, 0, st>>>(
            (int)tg.owned_ids.len, tg.owned_ptr.ptr, tg.owned_sig0.ptr, tg.owned_sig1.ptr,
            d_n3.ptr);
      }
      unsigned long long hv3[3] = {}, hn3[3] = {};
      if (cudaMemcpyAsync(hv3, d_v3.ptr, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                          st) != cudaSuccess ||
          cudaMemcpyAsync(hn3, d_n3.ptr, 3 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                          st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return;
      }
      int hcut_n = 0, hcrit_n = 0;
      if (tg.any_sharded_hubs && tg.hub_ids.len > 0 && tg.hub_sig0.len == tg.hub_ids.len) {
        std::vector<int> hs0, hs1, hown;
        if (tg.hub_sig0.download(hs0) && tg.hub_sig1.download(hs1) && tg.hub_owner.download(hown)) {
          for (size_t hi = 0; hi < hs0.size(); ++hi) {
            if (hown[hi] == dc.rank && hs0[hi] > 0 && hs1[hi] > 0) {
              ++hcut_n;
              if (hs0[hi] == 1 || hs1[hi] == 1) ++hcrit_n;
            }
          }
        }
      }
      long long g6[7] = {(long long)hv3[0], (long long)hv3[1], (long long)hv3[2],
                         (long long)hn3[0], (long long)hn3[1], (long long)hn3[2],
                         (long long)hcut_n};
      if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, g6, 7, MPI_LONG_LONG, MPI_SUM, dc.comm);
      if (dc.rank == 0) {
        std::fprintf(
            stderr,
            "[REF_TRACE vc=%d lv=%d %-4s k=2] n=%d nn=%d cut=%lld "
            "bnd_vtx=%lld crit1_vtx=%lld le64_vtx=%lld cut_own=%lld crit1_own=%lld "
            "cut_le64=%lld cut_hub=%lld\n",
            vc_idx, lvl, phase, tg.n, tg.nnets, (long long)tcut, g6[0], g6[1], g6[2], g6[3], g6[4],
            g6[5], g6[6]);
      }
      tg.has_ghosts = false;
      tg.ghost_bins = 0;
    } else if (k <= 64) {
      int64_t tcut = 0, tkm1 = 0;
      double timb = 0.0;
      bool tbal = false;
      if (!gpu::device_kway_metrics(dc, tg, k, &tcut, &tkm1, &timb, &tbal, params.eps)) return;
      gpu::DevBuf<int> d_part_ext(dc);
      const int* part_ext_ptr = tg.part.ptr;
      const int* ghost_gid_ptr = nullptr;
      int n_ghost = 0;
      if (dc.nranks > 1) {
        if (!gpu::device_halo_pull(dc, tg.vtx_halo, tg.part, &d_part_ext)) return;
        part_ext_ptr = d_part_ext.ptr;
        ghost_gid_ptr = tg.vtx_halo.ghost_gid.ptr;
        n_ghost = tg.vtx_halo.n_ghost;
      }
      int ext_len = tloc + n_ghost;
      gpu::DevBuf<uint32_t> d_bnd_ext(dc), d_loc_bnd(dc);
      ScratchBuf<unsigned long long> d_n2, d_v2;
      if (!d_bnd_ext.ensure((size_t)ext_len) || !d_n2.ensure(2, st) || !d_v2.ensure(2, st) ||
          (ext_len > 0 &&
           cudaMemsetAsync(d_bnd_ext.ptr, 0, (size_t)ext_len * sizeof(uint32_t), st) !=
               cudaSuccess) ||
          cudaMemsetAsync(d_n2.ptr, 0, 2 * sizeof(unsigned long long), st) != cudaSuccess ||
          cudaMemsetAsync(d_v2.ptr, 0, 2 * sizeof(unsigned long long), st) != cudaSuccess) {
        return;
      }
      if (tg.owned_ids.len > 0) {
        k_trace_owned_kway<<<grid_for((int64_t)tg.owned_ids.len), kBlockSize, 0, st>>>(
            (int)tg.owned_ids.len, tg.n, v_lo, v_hi, tloc, ghost_gid_ptr, n_ghost, k,
            tg.owned_ptr.ptr, tg.owned_data.ptr, part_ext_ptr, d_bnd_ext.ptr, d_n2.ptr);
      }
      const uint32_t* loc_bnd_ptr = d_bnd_ext.ptr;
      if (dc.nranks > 1) {
        if (!gpu::device_halo_push_or(dc, tg.vtx_halo, d_bnd_ext, &d_loc_bnd)) return;
        loc_bnd_ptr = d_loc_bnd.ptr;
      }
      if (tloc > 0) {
        k_trace_count_u32_bnd<<<grid_for(tloc), kBlockSize, 0, st>>>(tloc, loc_bnd_ptr, d_v2.ptr);
      }
      unsigned long long hv2[2] = {}, hn2[2] = {};
      if (cudaMemcpyAsync(hv2, d_v2.ptr, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                          st) != cudaSuccess ||
          cudaMemcpyAsync(hn2, d_n2.ptr, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                          st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return;
      }
      long long g4[4] = {(long long)hv2[0], (long long)hv2[1], (long long)hn2[0],
                         (long long)hn2[1]};
      if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, g4, 4, MPI_LONG_LONG, MPI_SUM, dc.comm);
      if (dc.rank == 0) {
        std::fprintf(
            stderr,
            "[REF_TRACE vc=%d lv=%d %-4s k=%d] n=%d nn=%d cut=%lld km1=%lld "
            "bnd_vtx_own=%lld le64_vtx_own=%lld cut_own=%lld cut_le64=%lld\n",
            vc_idx, lvl, phase, k, tg.n, tg.nnets, (long long)tcut, (long long)tkm1, g4[0], g4[1],
            g4[2], g4[3]);
      }
    }
  };
  trace_refine(stack.back().g, (int)stack.size() - 1, "init");

  // --- Phase 3: GPU-Resident Uncoarsening & Jet Refinement ---
  for (int l = (int)stack.size() - 2; l >= 0; --l) {
    auto tr0 = std::chrono::steady_clock::now();
    gpu::DeviceDistGraph& fine = stack[(size_t)l].g;
    const gpu::DeviceDistGraph& coarse = stack[(size_t)l + 1].g;
    if (!fine.part.ensure((size_t)fine.loc) ||
        !gpu::device_gather_by_gid(dc, coarse.n, coarse.v_lo, coarse.v_hi, coarse.loc, coarse.v0,
                                   coarse.part, stack[(size_t)l].up.ptr, fine.loc, 0,
                                   fine.part.ptr)) {
      return false;
    }
    fine.has_ghosts = false;
    fine.ghost_bins = 0;
    stack[(size_t)l].up.reset();
    stack.pop_back();

    gpu::RefineParams lrp = rp;
    lrp.seed = vc_seed ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ull);
    if (l > 0 && fine.nnets > 10000000) {
      lrp.rounds = std::min(lrp.rounds, 6);
      lrp.patience = std::min(lrp.patience, 2);
    } else if (l > 0 && fine.nnets > 1000000) {
      lrp.rounds = std::min(lrp.rounds, 8);
      lrp.patience = std::min(lrp.patience, 2);
    }
    bool do_loc_fm = params.use_localized_fm;
    if (const char* fm_env = std::getenv("DIST_PATOH_LOC_FM")) {
      do_loc_fm = (std::atoi(fm_env) != 0);
    }
    if (k == 2) {
      trace_refine(fine, l, "proj");
      if (!k2_refine_maybe_lse(dc, self_dc, fine, lrp, do_loc_fm, lse_mode_for_level(l), vc_idx)) {
        return false;
      }
      trace_refine(fine, l, "post");
    } else {
      trace_refine(fine, l, "proj");
      if (!gpu::device_kway_jet_refine(dc, &fine, k, lrp)) return false;
      if (do_loc_fm) {
        if (!gpu::device_localized_fm_kway(dc, &fine, k, lrp, self_dc)) return false;
      }
      trace_refine(fine, l, "post");
    }
    double r_ms = ms_since(tr0);
    ms_refine += r_ms;
    trace_mem("refine", l);
    int ls_idx = frame_lstat_idx[(size_t)l];
    if (ls_idx >= 0) {
      lstats[(size_t)ls_idx].ms_refine += r_ms;
    } else {
      ms_refine_finest += r_ms;
    }
  }

  *g = std::move(stack[0].g);
  g->comm_id.reset();
  g->has_comm_id = false;
  auto tr_fin = std::chrono::steady_clock::now();
  if (k == 2) {
    if (!gpu::device_rebalance(dc, g, rp) || !gpu::device_refresh_ghosts(dc, g)) return false;
  } else {
    if (!gpu::device_kway_rebalance(dc, g, k, rp)) return false;
  }
  double rebal_ms = ms_since(tr_fin);
  ms_refine += rebal_ms;

  out->levels = levels;
  out->kept_frames = kept_frames;
  out->coarse_n = coarse_n;
  out->ms_coarsen = ms_coarsen;
  out->ms_init = ms_init;
  out->ms_refine = ms_refine;
  out->ms_comm_det = ms_comm_det;
  out->ms_refine_finest = ms_refine_finest;
  out->ms_final_rebal = rebal_ms;
  out->peak_device_bytes = peak_bytes;
  out->level_stats = std::move(lstats);
  return true;
}

bool kway_direct_vcycle_impl(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                             gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                             gpu::KWayStats* ks) {
  if (!g || g->n <= 0) return true;
  cudaStream_t st = dc.stream;
  if (g->n_orig <= 0) g->n_orig = g->n;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;

  int64_t tot_w = 0;
  if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;

  int fold_target = std::min(1536, std::max(params.fold_at, 32 * k));
  int div = std::max(fold_target, std::max(params.c_max_div, 4 * k));
  int glob_cap = (int)std::max<int64_t>(
      2, std::min<int64_t>(tot_w / std::max(1, div), (int64_t)(params.c_max_frac * (double)tot_w)));
  if (glob_cap < 2) glob_cap = 2;

  auto eval_kway = [&](int /*vc*/, const gpu::VCycleStats& /*st_vc*/, int64_t* out_km1,
                       bool* out_bal) {
    int64_t cut = 0;
    double imb = 0.0;
    return gpu::device_kway_metrics(dc, *g, k, &cut, out_km1, &imb, out_bal, params.eps);
  };
  auto restore_kway = [&]() {
    g->has_ghosts = false;
    g->ghost_bins = 0;
    return true;
  };
  return run_multi_vcycle_loop(dc, self_dc, g, k, params, tot_w, glob_cap, loc,
                               /*record_levels=*/true, ks, eval_kway, restore_kway);
}

void waterfill_isolated_parts(const std::vector<int64_t>& w_core, int64_t w_iso,
                              std::vector<int64_t>* fill_out) {
  int k = (int)w_core.size();
  fill_out->assign((size_t)k, 0);
  if (k <= 0 || w_iso <= 0) return;
  std::vector<int> ord((size_t)k);
  for (int i = 0; i < k; ++i) ord[(size_t)i] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (w_core[(size_t)a] != w_core[(size_t)b]) ? (w_core[(size_t)a] < w_core[(size_t)b])
                                                    : (a < b);
  });
  int64_t rem = w_iso;
  int count = 1;
  int64_t level = w_core[(size_t)ord[0]];
  while (count < k && rem > 0) {
    int64_t next_w = w_core[(size_t)ord[(size_t)count]];
    int64_t diff = next_w - level;
    if (diff > 0) {
      int64_t step = (rem / count < diff) ? (rem / count) : diff;
      if (step == 0) break;
      for (int i = 0; i < count; ++i) (*fill_out)[(size_t)ord[(size_t)i]] += step;
      rem -= step * count;
      level += step;
      if (level < next_w) break;
    }
    ++count;
  }
  if (rem > 0) {
    int64_t add = rem / count;
    int64_t extra = rem % count;
    for (int i = 0; i < count; ++i) {
      (*fill_out)[(size_t)ord[(size_t)i]] += add + ((i < extra) ? 1 : 0);
    }
  }
}

void allocate_rank_iso_quotas(int k, int nranks, int my_rank, const std::vector<int64_t>& fill_k,
                              const std::vector<int64_t>& iso_r, std::vector<int64_t>* out_end_w) {
  out_end_w->assign((size_t)k, 0);
  if (k <= 0 || nranks <= 0) return;
  std::vector<int64_t> rem_r = iso_r;
  std::vector<int64_t> rem_p = fill_k;
  std::vector<int64_t> my_q((size_t)k, 0);
  int r = 0, p = 0;
  while (r < nranks && p < k) {
    if (rem_r[(size_t)r] <= 0) {
      ++r;
      continue;
    }
    if (rem_p[(size_t)p] <= 0) {
      ++p;
      continue;
    }
    int64_t take = std::min(rem_r[(size_t)r], rem_p[(size_t)p]);
    if (r == my_rank) my_q[(size_t)p] += take;
    rem_r[(size_t)r] -= take;
    rem_p[(size_t)p] -= take;
  }
  int64_t acc = 0;
  for (int i = 0; i < k; ++i) {
    acc += my_q[(size_t)i];
    (*out_end_w)[(size_t)i] = acc;
  }
}

bool try_partition_with_deg0_peel(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                                  gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                                  bool* used_peel_out, gpu::KWayStats* ks_out,
                                  gpu::VCycleStats* vst_out) {
  *used_peel_out = false;
  if (!g || g->n <= 0 || k < 2) return true;
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;

  ScratchBuf<int> d_act_flag, d_iso_vw, d_max_iso_w;
  ScratchBuf<unsigned long long> d_sum_w_tot;
  if (!d_sum_w_tot.ensure(1, st) || !d_max_iso_w.ensure(1, st) ||
      cudaMemsetAsync(d_sum_w_tot.ptr, 0, sizeof(unsigned long long), st) != cudaSuccess ||
      cudaMemsetAsync(d_max_iso_w.ptr, 0, sizeof(int), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    if (!d_act_flag.ensure((size_t)loc, st) || !d_iso_vw.ensure((size_t)loc, st)) return false;
    k_deg0_mark_and_sum<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, g->inc_ptr.ptr, g->vw.ptr, d_act_flag.ptr, d_iso_vw.ptr, d_sum_w_tot.ptr,
        d_max_iso_w.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  unsigned long long loc_w_tot_u = 0ULL;
  int loc_max_iso_w = 0;
  if (cudaMemcpyAsync(&loc_w_tot_u, d_sum_w_tot.ptr, sizeof(unsigned long long),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(&loc_max_iso_w, d_max_iso_w.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  ScratchBuf<int64_t> d_act_slot, d_iso_w_pref;
  int64_t loc_act64 = 0, loc_w_iso64 = 0;
  if (loc > 0) {
    if (!build_csr_ptr_from_i32(st, d_act_flag.ptr, loc, &d_act_slot, &loc_act64) ||
        !build_csr_ptr_from_i32(st, d_iso_vw.ptr, loc, &d_iso_w_pref, &loc_w_iso64)) {
      return false;
    }
  }
  d_iso_vw.reset();

  int64_t loc_act = loc_act64;
  int64_t loc_iso = (int64_t)loc - loc_act;
  long long s4[4] = {(long long)loc_act, (long long)loc_iso, (long long)loc_w_tot_u,
                     (long long)loc_w_iso64};
  long long g4[4] = {s4[0], s4[1], s4[2], s4[3]};
  int glob_max_iso = loc_max_iso_w;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(s4, g4, 4, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS ||
        MPI_Allreduce(&loc_max_iso_w, &glob_max_iso, 1, MPI_INT, MPI_MAX, dc.comm) !=
            MPI_SUCCESS) {
      return false;
    }
  }

  int64_t glob_act = (int64_t)g4[0];
  int64_t glob_iso = (int64_t)g4[1];
  int64_t glob_w_tot = (int64_t)g4[2];
  int64_t glob_w_iso = (int64_t)g4[3];
  int64_t glob_w_act = glob_w_tot - glob_w_iso;
  if (glob_iso <= 0 || glob_w_iso <= 0) return true;

  int64_t max_part_w =
      (int64_t)std::floor((1.0 + params.eps) * (double)glob_w_tot / (double)k + 1e-6);
  int64_t margin =
      (glob_max_iso > 1) ? (int64_t)(glob_max_iso - 1) * (int64_t)dc.nranks : 0LL;
  int64_t safe_part_w = max_part_w - margin;
  double avg_act = (glob_w_act > 0) ? ((double)glob_w_act / (double)k) : 0.0;
  if (safe_part_w <= 0 ||
      (glob_w_act > 0 && (double)safe_part_w < (1.0 + params.eps) * avg_act - 1.0)) {
    return true;
  }

  *used_peel_out = true;
  auto t_peel0 = std::chrono::steady_clock::now();
  int64_t peel_bytes = (int64_t)(d_act_flag.len * sizeof(int)) +
                       (int64_t)((d_act_slot.len + d_iso_w_pref.len) * sizeof(int64_t));

  std::vector<int64_t> w_core((size_t)k, 0);
  gpu::DeviceDistGraph g_act;
  gpu::DevBuf<int> d_loc_map;
  bool core_solved_trivially = (glob_act <= 0 || glob_w_act <= safe_part_w);

  if (core_solved_trivially) {
    w_core[0] = glob_w_act;
    if (vst_out) {
      vst_out->levels = 0;
      vst_out->kept_frames = 1;
      vst_out->coarse_n = g->n;
      vst_out->peak_device_bytes = std::max(g->device_bytes(), peel_bytes);
      if (params.prof) {
        gpu::LevelStat ls;
        ls.n_in = g->n;
        ls.n_out = g->n;
        ls.nnets_out = g->nnets;
        vst_out->level_stats.push_back(ls);
      }
    }
    if (ks_out) {
      ks_out->coarse_n = g->n;
      ks_out->peak_device_bytes = std::max(g->device_bytes(), peel_bytes);
      if (params.prof) {
        gpu::LevelStat ls;
        ls.n_in = g->n;
        ls.n_out = g->n;
        ls.nnets_out = g->nnets;
        ks_out->level_stats.push_back(ls);
      }
    }
  } else {
    if (!compact_flagged_subgraph(dc, *g, loc, (int)loc_act, d_act_flag.ptr, d_act_slot.ptr,
                                  &d_loc_map, &g_act) ||
        !gpu::device_ensure_net_plans(dc, &g_act)) {
      return false;
    }
    d_act_slot.reset();

    gpu::VCycleParams act_p = params;
    act_p.eps = std::max(params.eps, (double)safe_part_w / avg_act - 1.0);

    if (k == 2 && !ks_out) {
      gpu::VCycleStats vst;
      if (!bisect_vcycle_impl(dc, self_dc, &g_act, act_p, &vst)) return false;
      if (vst_out) *vst_out = std::move(vst);
    } else if (k == 2) {
      gpu::VCycleStats vst;
      if (!bisect_vcycle_impl(dc, self_dc, &g_act, act_p, &vst)) return false;
      accum_vcycle_phase_stats(vst, /*append_levels=*/true, ks_out);
    } else if (k <= 64 && !act_p.force_recursive) {
      if (!kway_direct_vcycle_impl(dc, self_dc, &g_act, k, act_p, ks_out)) return false;
    } else {
      double max_leaf_w = (double)safe_part_w;
      if (!partition_kway_rec(dc, self_dc, &g_act, k, 0, act_p, max_leaf_w, ks_out)) return false;
    }

    gpu::DevBuf<int64_t> d_kw(dc);
    if (!d_kw.ensure((size_t)k) ||
        cudaMemsetAsync(d_kw.ptr, 0, (size_t)k * sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (g_act.loc > 0) {
      k_sum_kway_weights<<<grid_for(g_act.loc), kBlockSize, 0, st>>>(
          g_act.loc, k, g_act.vw.ptr, g_act.part.ptr,
          reinterpret_cast<unsigned long long*>(d_kw.ptr));
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!gpu::device_allreduce_sum(dc, d_kw) || !d_kw.download(w_core) || (int)w_core.size() < k) {
      return false;
    }
  }
  d_act_slot.reset();

  std::vector<int64_t> fill_k;
  waterfill_isolated_parts(w_core, glob_w_iso, &fill_k);

  std::vector<long long> iso_ll((size_t)dc.nranks, (long long)loc_w_iso64);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    long long my_iso = (long long)loc_w_iso64;
    if (MPI_Allgather(&my_iso, 1, MPI_LONG_LONG, iso_ll.data(), 1, MPI_LONG_LONG, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }
  std::vector<int64_t> iso_r((size_t)dc.nranks, 0);
  for (int r = 0; r < dc.nranks; ++r) iso_r[(size_t)r] = (int64_t)iso_ll[(size_t)r];

  std::vector<int64_t> rank_end_w;
  allocate_rank_iso_quotas(k, dc.nranks, dc.rank, fill_k, iso_r, &rank_end_w);

  ScratchBuf<int64_t> d_rank_end_w;
  if (!d_rank_end_w.upload(rank_end_w, st) || !g->part.ensure((size_t)loc)) return false;
  if (loc > 0) {
    k_assign_deg0_labels<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, k, g_act.v_lo, g_act.v_hi, d_act_flag.ptr, d_loc_map.ptr,
        core_solved_trivially ? nullptr : g_act.part.ptr, d_iso_w_pref.ptr, d_rank_end_w.ptr,
        g->part.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g_act = gpu::DeviceDistGraph{};
  g->has_ghosts = false;
  g->ghost_bins = 0;

  if (k == 2) {
    if (!gpu::device_refresh_ghosts(dc, g)) return false;
  }
  if (vst_out && !ks_out) {
    int64_t w0 = 0, w1 = 0, cut = 0;
    if (!gpu::device_part_weights(dc, *g, &w0, &w1) ||
        !gpu::device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
    vst_out->w0 = w0;
    vst_out->w1 = w1;
    vst_out->final_cut = cut;
    vst_out->balanced = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
    vst_out->ms_total = ms_since(t_peel0);
  }
  return true;
}

}  // namespace

namespace gpu {

bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats) {
  if (!g || !device_ensure_net_plans(dc, g)) return false;
  ScopedProfToggle _pt(dc, params.prof);
  RankSkewStat skew;
  if (params.prof) {
    dc.reset_prof();
    if (!compute_rank_skew(dc, *g, &skew)) return false;
  }
  DeviceComm self_dc;
  if (!init_device_comm(MPI_COMM_SELF, &self_dc)) return false;
  self_dc.prof_enabled = params.prof;

  bool used_peel = false;
  VCycleStats local_vst;
  VCycleStats* vst_ptr = stats ? stats : &local_vst;
  if (!try_partition_with_deg0_peel(dc, &self_dc, g, /*k=*/2, params, &used_peel, nullptr,
                                    vst_ptr)) {
    return false;
  }
  if (!used_peel && !bisect_vcycle_impl(dc, &self_dc, g, params, stats)) return false;
  if (params.prof && stats) {
    dc.prof.add(self_dc.prof);
    stats->input_skew = skew;
    if (!gather_comm_prof(dc, dc.prof, &stats->comm_prof_self, &stats->comm_prof_max)) {
      return false;
    }
  }
  return true;
}

bool device_kway_metrics(const DeviceComm& dc, const DeviceDistGraph& g, int k, int64_t* cut_out,
                         int64_t* km1_out, double* imb_out, bool* bal_out, double eps) {
  cudaStream_t st = dc.stream;
  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  DevBuf<int> d_part_ext(dc);
  DeviceVertexHalo tmp_halo;
  const int* part_ext_ptr = g.part.ptr;
  const int* ghost_gid_ptr = nullptr;
  int n_ghost = 0;
  if (dc.nranks > 1) {
    const DeviceVertexHalo* halo = &g.vtx_halo;
    if (!halo->ready) {
      if (!device_halo_build(dc, g.n, v_lo, v_hi, loc, g.v0, g.owned_data.ptr,
                             (int64_t)g.owned_data.len, &tmp_halo)) {
        return false;
      }
      halo = &tmp_halo;
    }
    if (!device_halo_pull(dc, *halo, g.part, &d_part_ext)) return false;
    part_ext_ptr = d_part_ext.ptr;
    ghost_gid_ptr = halo->ghost_gid.ptr;
    n_ghost = halo->n_ghost;
  }

  DevBuf<int64_t> d_kw(dc), d_cut_km1(dc);
  if (!d_kw.ensure((size_t)k) || !d_cut_km1.ensure(2) ||
      cudaMemsetAsync(d_kw.ptr, 0, (size_t)k * sizeof(int64_t), st) != cudaSuccess ||
      cudaMemsetAsync(d_cut_km1.ptr, 0, 2 * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_kway_weights<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, k, g.vw.ptr, g.part.ptr, reinterpret_cast<unsigned long long*>(d_kw.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int n_owned = (int)g.owned_ids.len;
  int64_t tot_owned = (int64_t)g.owned_data.len;
  int W = (k + 63) / 64;
  if (n_owned > 0 && tot_owned > 0 && g.n > 0) {
    ScratchBuf<uint64_t> d_masks;
    if (!d_masks.ensure((size_t)n_owned * (size_t)W, st) ||
        cudaMemsetAsync(d_masks.ptr, 0, (size_t)n_owned * (size_t)W * sizeof(uint64_t), st) !=
            cudaSuccess) {
      return false;
    }
    k_kway_owned_masks<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
        tot_owned, n_owned, g.n, v_lo, v_hi, loc, ghost_gid_ptr, n_ghost, k, W, g.owned_ptr.ptr,
        g.owned_data.ptr, part_ext_ptr, reinterpret_cast<unsigned long long*>(d_masks.ptr));
    k_kway_sum_masks<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, W, g.unit_net_w, g.owned_w.ptr, reinterpret_cast<unsigned long long*>(d_masks.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  // Owner-routed hub bitmask reduction. One W-word mask per owned hub.
  int n_hubs = (int)g.hub_ids.len;
  bool do_hubs = false;
  if (g.has_hub_plan) {
    do_hubs = g.any_sharded_hubs;
  } else {
    int loc_h = (n_hubs > 0 && g.hub_data.len > 0) ? 1 : 0;
    int any_h = loc_h;
    if (dc.nranks > 1 &&
        MPI_Allreduce(&loc_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    do_hubs = (any_h != 0);
  }

  if (do_hubs) {
    ScratchBuf<uint64_t> d_loc_hmasks;
    int64_t tot_hp = (int64_t)g.hub_data.len;
    if (n_hubs > 0) {
      if (!d_loc_hmasks.ensure((size_t)n_hubs * (size_t)W, st) ||
          cudaMemsetAsync(d_loc_hmasks.ptr, 0, (size_t)n_hubs * (size_t)W * sizeof(uint64_t), st) !=
              cudaSuccess) {
        return false;
      }
      if (tot_hp > 0 && g.n > 0) {
        k_kway_hub_masks<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, k, W, g.hub_ptr.ptr, g.hub_data.ptr, g.part.ptr,
            reinterpret_cast<unsigned long long*>(d_loc_hmasks.ptr));
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }

    if (dc.nranks <= 1) {
      if (n_hubs > 0) {
        k_kway_sum_masks<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
            n_hubs, W, g.unit_net_w, g.hub_w.ptr,
            reinterpret_cast<unsigned long long*>(d_loc_hmasks.ptr),
            reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
            reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    } else if (g.has_hub_plan) {
      std::vector<int64_t> scW((size_t)dc.nranks, 0), rcW((size_t)dc.nranks, 0);
      int64_t tot_send = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        scW[(size_t)r] = g.hub_send_cnt[(size_t)r] * (int64_t)W;
        rcW[(size_t)r] = g.hub_recv_cnt[(size_t)r] * (int64_t)W;
        tot_send += g.hub_send_cnt[(size_t)r];
      }
      DevBuf<int64_t> d_send_m(dc), d_recv_m(dc);
      if (tot_send > 0) {
        if (!d_send_m.ensure((size_t)tot_send * (size_t)W)) return false;
        k_pack_hub_wmasks_send<<<grid_for(tot_send * (int64_t)W), kBlockSize, 0, st>>>(
            (int)tot_send, W, g.hub_send_idx.ptr,
            reinterpret_cast<const unsigned long long*>(d_loc_hmasks.ptr), d_send_m.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_alltoallv_known(dc, d_send_m, scW, rcW, d_recv_m, &g.hub_fwd_2t_plan, W)) {
        return false;
      }
      int n_own_h = g.n_owned_hubs;
      int n_recv = (int)(d_recv_m.len / (size_t)W);
      if (n_own_h > 0) {
        ScratchBuf<uint64_t> d_own_m;
        if (!d_own_m.ensure((size_t)n_own_h * (size_t)W, st) ||
            cudaMemsetAsync(d_own_m.ptr, 0, (size_t)n_own_h * (size_t)W * sizeof(uint64_t), st) !=
                cudaSuccess) {
          return false;
        }
        if (n_recv > 0) {
          k_accum_own_hub_wmasks<<<grid_for((int64_t)n_recv * (int64_t)W), kBlockSize, 0, st>>>(
              n_recv, W, g.hub_recv_slot.ptr, d_recv_m.ptr,
              reinterpret_cast<unsigned long long*>(d_own_m.ptr));
        }
        k_kway_sum_masks<<<grid_for(n_own_h), kBlockSize, 0, st>>>(
            n_own_h, W, g.unit_net_w, g.owned_hub_w.ptr,
            reinterpret_cast<unsigned long long*>(d_own_m.ptr),
            reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
            reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    } else {
      // Fallback when called on a freshly uploaded const DeviceDistGraph without plans
      std::vector<int> h_ids, h_own, h_w;
      std::vector<uint64_t> h_masks;
      if (n_hubs > 0) {
        if (!g.hub_ids.download(h_ids) || !g.hub_owner.download(h_own) ||
            !d_loc_hmasks.download(h_masks)) {
          return false;
        }
        if (!g.unit_net_w && !g.hub_w.download(h_w)) return false;
      }
      int stride = 2 + W;
      std::vector<std::vector<int64_t>> buckets((size_t)dc.nranks);
      for (int i = 0; i < n_hubs; ++i) {
        int o = h_own[(size_t)i];
        if (o < 0 || o >= dc.nranks) o = 0;
        auto& b = buckets[(size_t)o];
        b.push_back((int64_t)h_ids[(size_t)i]);
        b.push_back((g.unit_net_w || h_w.empty()) ? 1LL : (int64_t)std::max(1, h_w[(size_t)i]));
        for (int w = 0; w < W; ++w) {
          b.push_back((int64_t)h_masks[(size_t)i * (size_t)W + (size_t)w]);
        }
      }
      std::vector<int> sc((size_t)dc.nranks, 0), sdisp((size_t)dc.nranks, 0),
          rc((size_t)dc.nranks, 0), rdisp((size_t)dc.nranks, 0);
      int tot_s = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        sdisp[(size_t)r] = tot_s;
        sc[(size_t)r] = (int)buckets[(size_t)r].size();
        tot_s += sc[(size_t)r];
      }
      std::vector<int64_t> sbuf((size_t)tot_s);
      for (int r = 0; r < dc.nranks; ++r) {
        if (sc[(size_t)r] > 0) {
          std::copy(buckets[(size_t)r].begin(), buckets[(size_t)r].end(),
                    sbuf.begin() + sdisp[(size_t)r]);
        }
      }
      MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, dc.comm);
      int tot_r = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        rdisp[(size_t)r] = tot_r;
        tot_r += rc[(size_t)r];
      }
      std::vector<int64_t> rbuf((size_t)tot_r);
      MPI_Alltoallv(sbuf.data(), sc.data(), sdisp.data(), MPI_LONG_LONG, rbuf.data(), rc.data(),
                    rdisp.data(), MPI_LONG_LONG, dc.comm);
      int n_rec = tot_r / stride;
      std::vector<int> ord((size_t)n_rec);
      for (int i = 0; i < n_rec; ++i) ord[(size_t)i] = i;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return rbuf[(size_t)a * (size_t)stride] < rbuf[(size_t)b * (size_t)stride];
      });
      int64_t hcut = 0, hkm1 = 0;
      std::vector<uint64_t> acc((size_t)W, 0ULL);
      for (int i = 0; i < n_rec;) {
        int64_t e = rbuf[(size_t)ord[(size_t)i] * (size_t)stride];
        int64_t wt = rbuf[(size_t)ord[(size_t)i] * (size_t)stride + 1];
        std::fill(acc.begin(), acc.end(), 0ULL);
        while (i < n_rec && rbuf[(size_t)ord[(size_t)i] * (size_t)stride] == e) {
          size_t base = (size_t)ord[(size_t)i] * (size_t)stride + 2;
          for (int w = 0; w < W; ++w) acc[(size_t)w] |= (uint64_t)rbuf[base + (size_t)w];
          ++i;
        }
        int parts = 0;
        for (int w = 0; w < W; ++w) parts += __builtin_popcountll(acc[(size_t)w]);
        if (parts > 1) {
          hcut += wt;
          hkm1 += wt * (int64_t)(parts - 1);
        }
      }
      if (hcut > 0 || hkm1 > 0) {
        int64_t cur[2] = {0, 0};
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(cur, d_cut_km1.ptr, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
          return false;
        }
        cur[0] += hcut;
        cur[1] += hkm1;
        if (cudaMemcpy(d_cut_km1.ptr, cur, 2 * sizeof(int64_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
          return false;
        }
      }
    }
  }

  if (!device_allreduce_sum(dc, d_kw) || !device_allreduce_sum(dc, d_cut_km1)) return false;

  std::vector<int64_t> kw, ck;
  if (!d_kw.download(kw) || !d_cut_km1.download(ck) || (int)kw.size() < k || ck.size() < 2) {
    return false;
  }
  int64_t tot = 0, max_w = 0;
  for (int p = 0; p < k; ++p) {
    tot += kw[(size_t)p];
    max_w = std::max(max_w, kw[(size_t)p]);
  }
  double avg = (k > 0) ? ((double)tot / (double)k) : 1.0;
  double imb = (avg > 0.0) ? ((double)max_w / avg - 1.0) : 0.0;
  bool bal = ((double)max_w <= (1.0 + eps) * avg + 1e-6);

  if (cut_out) *cut_out = ck[0];
  if (km1_out) *km1_out = ck[1];
  if (imb_out) *imb_out = imb;
  if (bal_out) *bal_out = bal;
  return true;
}

bool device_partition_kway(const DeviceComm& dc, DeviceDistGraph* g, int k,
                           const VCycleParams& params, KWayStats* stats) {
  if (!g || k < 2) return false;
  if (!device_ensure_net_plans(dc, g)) return false;
  auto t0 = std::chrono::steady_clock::now();

  ScopedProfToggle _pt(dc, params.prof);
  RankSkewStat skew;
  if (params.prof) {
    dc.reset_prof();
    if (!compute_rank_skew(dc, *g, &skew)) return false;
  }

  DeviceComm self_dc;
  if (!init_device_comm(MPI_COMM_SELF, &self_dc)) return false;
  self_dc.prof_enabled = params.prof;

  KWayStats ks;
  ks.k = k;

  bool used_peel = false;
  if (!try_partition_with_deg0_peel(dc, &self_dc, g, k, params, &used_peel, &ks, nullptr)) {
    return false;
  }
  if (!used_peel) {
    if (k == 2) {
      VCycleStats vst;
      if (!bisect_vcycle_impl(dc, &self_dc, g, params, &vst)) return false;
      ks.coarse_n = vst.coarse_n;
      ks.ms_coarsen = vst.ms_coarsen;
      ks.ms_init = vst.ms_init;
      ks.ms_refine = vst.ms_refine;
      ks.ms_comm_det = vst.ms_comm_det;
      ks.ms_refine_finest = vst.ms_refine_finest;
      ks.ms_final_rebal = vst.ms_final_rebal;
      ks.peak_device_bytes = vst.peak_device_bytes;
      ks.level_stats = std::move(vst.level_stats);
    } else if (k <= 64 && !params.force_recursive) {
      if (!kway_direct_vcycle_impl(dc, &self_dc, g, k, params, &ks)) return false;
    } else {
      int64_t tot_w = 0;
      if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;
      double max_leaf_w = (1.0 + params.eps) * ((double)tot_w / (double)k);
      if (!partition_kway_rec(dc, &self_dc, g, k, 0, params, max_leaf_w, &ks)) return false;
    }
  }

  if (!device_kway_metrics(dc, *g, k, &ks.cut, &ks.km1, &ks.imb, &ks.balanced, params.eps)) {
    return false;
  }
  ks.ms_total = ms_since(t0);
  if (params.prof) {
    dc.prof.add(self_dc.prof);
    ks.input_skew = skew;
    if (!gather_comm_prof(dc, dc.prof, &ks.comm_prof_self, &ks.comm_prof_max)) return false;
  }
  if (stats) *stats = std::move(ks);
  return true;
}

}  // namespace gpu

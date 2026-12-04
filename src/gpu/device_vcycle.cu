#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle.hpp"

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
  int loc_keep = (int)loc_keep64;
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
    k_fill_side_loc_map<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v0_sub[(size_t)dc.rank],
                                                              d_flag.ptr, d_slot_ptr.ptr, g.vw.ptr,
                                                              d_loc_map->ptr, d_loc_vw.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (n_sub <= 0) {
    out_sub->n = 0;
    return cudaStreamSynchronize(st) == cudaSuccess;
  }
  if (!gpu::device_remap_graph(dc, g, *d_loc_map, n_sub, d_v0_sub, d_loc_vw, /*fanout=*/true,
                               /*build_inc=*/false, out_sub)) {
    return false;
  }
  return gpu::device_dedup_compact_nets(dc, out_sub, /*majority_owner=*/true);
}

// Extract vertices with g.part[li] == keep_side exclusively onto contiguous rank range
// [r_start .. r_start + sub_nr - 1], then restrict out_sub to a self-contained sub-communicator
// graph on ranks inside that range (zero [n] allocations or broadcasts!).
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

  // Assign [0 .. n_sub) evenly across ONLY ranks [r_start .. r_start + sub_nr - 1]
  std::vector<int> v0_full((size_t)dc.nranks + 1, 0);
  for (int r = 0; r <= dc.nranks; ++r) {
    if (r <= r_start) {
      v0_full[(size_t)r] = 0;
    } else if (r >= r_start + sub_nr) {
      v0_full[(size_t)r] = n_sub;
    } else {
      v0_full[(size_t)r] = (int)(((int64_t)(r - r_start) * (int64_t)n_sub) / (int64_t)sub_nr);
    }
  }
  if (v0_full_out) *v0_full_out = v0_full;
  if (n_sub <= 0) {
    if (out_sub) *out_sub = gpu::DeviceDistGraph{};
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  // Redistribute local vertex weights from src_pref -> v0_full via sparse gather (zero [n]!)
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
    tmp.vtx_halo.ready = false;
    *out_sub = std::move(tmp);
  }
  return cudaStreamSynchronize(st) == cudaSuccess;
}

bool run_single_vcycle(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                       gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                       int64_t tot_w, int glob_cap, bool locked_part, uint64_t vc_seed, int vc_idx,
                       gpu::VCycleStats* out);

bool coarsest_kway_init_rec(const gpu::DeviceComm& sdc, gpu::DeviceDistGraph* g, int k, int shift,
                            const gpu::RefineParams& rp, int init_seeds, double max_leaf_w) {
  cudaStream_t st = sdc.stream;
  if (g->n <= 0) return true;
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
    if (!gpu::device_init_bisect(sdc, g, bp, init_seeds)) return false;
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
  if (!gpu::device_init_bisect(sdc, g, bp, init_seeds)) return false;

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
    if (!extract_side_subgraph(sdc, *g, 0, &d_lmap, &g_left)) return false;
    if (g_left.n > 0) {
      gpu::RefineParams lp = rp;
      lp.seed += (uint64_t)shift + 1ULL;
      if (!coarsest_kway_init_rec(sdc, &g_left, kl, 0, lp, init_seeds, max_leaf_w)) return false;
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
    if (!extract_side_subgraph(sdc, *g, 1, &d_rmap, &g_right)) return false;
    if (g_right.n > 0) {
      gpu::RefineParams rp_r = rp;
      rp_r.seed += (uint64_t)shift + 1000003ULL;
      if (!coarsest_kway_init_rec(sdc, &g_right, kr, 0, rp_r, init_seeds, max_leaf_w)) return false;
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

bool device_init_kway_replicated(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc_opt,
                                 gpu::DeviceDistGraph* g, int k, const gpu::RefineParams& rp,
                                 int init_seeds, int64_t tot_w, bool locked_part) {
  if (!g || g->n <= 0) return true;
  double max_leaf_w = (1.0 + rp.eps) * ((double)tot_w / (double)k);

  bool can_rep = gpu::device_can_replicate_coarsest(dc, *g, 2048, 4000000LL);
  if (!can_rep) {
    if (!locked_part && !coarsest_kway_init_rec(dc, g, k, 0, rp, init_seeds, max_leaf_w)) {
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
    if (!coarsest_kway_init_rec(*sdc, target_g, k, 0, rp_r, init_seeds, max_leaf_w)) return false;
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
  return true;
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

  int n_vc = std::max(1, params.vcycles);
  gpu::VCycleStats acc{};
  int64_t best_w0 = 0, best_w1 = 0, best_cut = 0;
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
    if (!run_single_vcycle(dc, self_dc, g, /*k=*/2, params, tot_w, glob_cap, locked, vc_seed, vc,
                           &st_vc)) {
      return false;
    }

    int64_t w0 = 0, w1 = 0, cut = 0;
    if (!gpu::device_part_weights(dc, *g, &w0, &w1) ||
        !gpu::device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

    bool want_lvls = record_levels && (params.prof || vc == 0);
    accum_vcycle_phase_stats(st_vc, want_lvls, &acc);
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
          !gpu::device_refresh_ghosts(dc, g)) {
        return false;
      }
      break;
    }
  }

  int64_t glob_peak = acc.peak_device_bytes;
  if (dc.nranks > 1) {
    gpu::ScopedProfToggle _pt(dc, false);
    MPI_Allreduce(&acc.peak_device_bytes, &glob_peak, 1, MPI_LONG_LONG, MPI_MAX, dc.comm);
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
    stats->peak_device_bytes = glob_peak;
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

  // Deep Multilevel Sub-Tree MPI_Comm_split (deep_mgp):
  // Split ranks proportionally into Left [0..nr_l-1] and Right [nr_l..nranks-1]
  // sub-communicators so both halves coarsen, solve, and refine concurrently in HBM.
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

    // Sparse pull of completed sub-branch labels back to local vertices (zero [n] broadcasts!)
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
  double ms_coarsen = 0.0, ms_init = 0.0, ms_refine = 0.0;
  double ms_comm_det = 0.0, ms_refine_finest = 0.0;
  std::vector<gpu::LevelStat> lstats;

  // Optional GPU modularity-weighted community guidance for V-cycle 1 fine levels
  if (!locked_part && params.community_coarsen && stack.back().g.n >= 4096 &&
      !stack.back().g.has_comm_id) {
    auto tcom0 = std::chrono::steady_clock::now();
    if (!gpu::device_detect_communities(dc, &stack.back().g, 8, vc_seed)) return false;
    ms_comm_det = ms_since(tcom0);
    ms_coarsen += ms_comm_det;
  }

  // --- Phase 1: GPU-Resident Coarsening Hierarchy ---
  int fold_target =
      (k > 2) ? std::min(1536, std::max(params.fold_at, 32 * k)) : std::max(2, params.fold_at);
  int levels = 0;
  int stall_levels = 0;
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
      int64_t b2[2] = {stack[stack.size() - 2].g.device_bytes(), stack.back().g.device_bytes()};
      if (dc.nranks > 1) {
        gpu::ScopedMpiCtrlProf _mp(dc);
        MPI_Allreduce(MPI_IN_PLACE, b2, 2, MPI_LONG_LONG, MPI_MAX, dc.comm);
      }
      if (b2[1] > (128LL << 20)) {
        bool bytes_dropped = ((double)b2[0] >= (double)b2[1] * 1.45);
        bool verts_dropped_big = ((double)prev_kept_n >= (double)cur_n * 2.2);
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
        if (loc_cg > 0) {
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
    // Clear community labels after early fine levels
    if (!locked_part && stack.back().g.has_comm_id &&
        (levels >= 3 || (double)stack.back().g.n > (double)prev_n * 0.85)) {
      stack.back().g.comm_id.reset();
      stack.back().g.has_comm_id = false;
    }

    if (stack.back().g.n <= 1024 && stack.back().g.nnets > 3000000) break;

    double shrink_thresh = (levels >= 4) ? (1.0 - params.min_shrink_pct) : 0.98;
    bool stalled_v = ((double)stack.back().g.n > (double)prev_n * shrink_thresh);
    bool stalled_core_nets =
        (stack.back().g.n <= 2048 && prev_nnets > 0 &&
         (double)stack.back().g.nnets > (double)prev_nnets * 0.995);
    if (stalled_v || stalled_core_nets) {
      if (++stall_levels >= 2) break;
    } else {
      stall_levels = 0;
    }
  }

  int coarse_n = stack.back().g.n;
  int kept_frames = (int)stack.size();

  // --- Phase 2: Coarsest Initial Partitioning (or Exact Locked Projection in V-Cycle 2+) ---
  gpu::RefineParams rp;
  rp.eps = params.eps;
  rp.rounds = params.refine_rounds;
  rp.patience = params.refine_patience;
  rp.seed = vc_seed;
  rp.pfanout = params.pfanout;

  auto ti0 = std::chrono::steady_clock::now();
  bool do_locked = (locked_part && stack.back().g.has_comm_id);
  if (do_locked) {
    int c_loc = stack.back().g.loc;
    if (!stack.back().g.part.ensure((size_t)c_loc) ||
        (c_loc > 0 && cudaMemcpyAsync(stack.back().g.part.ptr, stack.back().g.comm_id.ptr,
                                      (size_t)c_loc * sizeof(int), cudaMemcpyDeviceToDevice,
                                      st) != cudaSuccess)) {
      return false;
    }
    stack.back().g.comm_id.reset();
    stack.back().g.has_comm_id = false;
    if (k == 2) {
      if (!gpu::device_init_bisect_replicated(dc, &stack.back().g, rp, params.init_seeds,
                                              /*locked_part=*/true, self_dc)) {
        return false;
      }
    } else {
      if (!device_init_kway_replicated(dc, self_dc, &stack.back().g, k, rp, params.init_seeds,
                                       tot_w, /*locked_part=*/true)) {
        return false;
      }
    }
    ms_refine += ms_since(ti0);
  } else {
    stack.back().g.comm_id.reset();
    stack.back().g.has_comm_id = false;
    if (k == 2) {
      if (!gpu::device_init_bisect_replicated(dc, &stack.back().g, rp, params.init_seeds,
                                              /*locked_part=*/false, self_dc)) {
        return false;
      }
    } else {
      if (!device_init_kway_replicated(dc, self_dc, &stack.back().g, k, rp, params.init_seeds,
                                       tot_w, /*locked_part=*/false)) {
        return false;
      }
    }
    ms_init = ms_since(ti0);
  }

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
    if (l > 0 && fine.nnets > 3000000) {
      lrp.rounds = std::min(lrp.rounds, 3);
      lrp.patience = 1;
    } else if (l > 0 && fine.nnets > 500000) {
      lrp.rounds = std::min(lrp.rounds, 4);
    }
    if (k == 2) {
      if (!gpu::device_jet_refine(dc, &fine, lrp)) return false;
    } else {
      if (!gpu::device_kway_jet_refine(dc, &fine, k, lrp)) return false;
    }
    double r_ms = ms_since(tr0);
    ms_refine += r_ms;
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

  int n_vc = std::max(1, params.vcycles);
  int64_t best_km1 = 0;
  bool best_bal = false;
  gpu::DevBuf<int> d_best_part(dc);
  int64_t peak_bytes = 0;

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

    int64_t cut = 0, km1 = 0;
    double imb = 0.0;
    bool bal = false;
    if (!gpu::device_kway_metrics(dc, *g, k, &cut, &km1, &imb, &bal, params.eps)) return false;

    accum_vcycle_phase_stats(st_vc, params.prof || vc == 0, ks);
    peak_bytes = ks->peak_device_bytes;

    if (vc == 0 || (bal && !best_bal) || (bal == best_bal && km1 < best_km1)) {
      best_bal = bal;
      best_km1 = km1;
      if (n_vc > 1) {
        if (!d_best_part.ensure((size_t)loc) ||
            (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
          return false;
        }
      }
    } else {
      if (loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      g->has_ghosts = false;
      g->ghost_bins = 0;
      break;
    }
  }

  int64_t glob_peak = peak_bytes;
  if (dc.nranks > 1) {
    gpu::ScopedProfToggle _pt(dc, false);
    MPI_Allreduce(&peak_bytes, &glob_peak, 1, MPI_LONG_LONG, MPI_MAX, dc.comm);
  }
  ks->peak_device_bytes = glob_peak;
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
  if (!bisect_vcycle_impl(dc, &self_dc, g, params, stats)) return false;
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

  // Sparse owner-routed sharded hub W-word bitmask reduction (zero [nnets] or [S*k] arrays!)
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
      std::vector<int64_t> scW((size_t)dc.nranks, 0), rcW;
      int64_t tot_send = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        scW[(size_t)r] = g.hub_send_cnt[(size_t)r] * (int64_t)W;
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
      if (!device_alltoallv(dc, d_send_m, scW, d_recv_m, rcW)) return false;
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

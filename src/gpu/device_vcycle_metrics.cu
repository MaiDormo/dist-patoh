#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle.hpp"
#include "gpu/device_vcycle_internal.cuh"

namespace {

using namespace gpu::detail;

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

__device__ __host__ __forceinline__ int count_nodes_mask64(uint64_t m, int k, int node_size) {
  int cnt = 0;
  for (int start = 0; start < k; start += node_size) {
    int width = (start + node_size <= k) ? node_size : (k - start);
    uint64_t nm = (width >= 64) ? ~0ULL : (((1ULL << width) - 1ULL) << start);
    if (m & nm) ++cnt;
  }
  return cnt;
}

__global__ void k_kway_sum_masks(int n_nets, int W, bool unit_net_w, const int* __restrict__ w_arr,
                                 const unsigned long long* __restrict__ masks,
                                 unsigned long long* __restrict__ out_cut,
                                 unsigned long long* __restrict__ out_km1,
                                 int k_topo = 0, int topo_beta = 0, int topo_node_size = 0) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_nets) return;
  int parts = 0;
  for (int w = 0; w < W; ++w) parts += __popcll(masks[(size_t)i * (size_t)W + (size_t)w]);
  if (parts <= 1) return;
  int wt = (unit_net_w || !w_arr) ? 1 : w_arr[i];
  if (wt < 1) wt = 1;
  int64_t coeff = (int64_t)(parts - 1);
  if (W == 1 && topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k_topo) {
    int nodes = count_nodes_mask64((uint64_t)masks[(size_t)i], k_topo, topo_node_size);
    if (nodes > 1) coeff += (int64_t)topo_beta * (int64_t)(nodes - 1);
  }
  atomicAdd(out_cut, (unsigned long long)(uint32_t)wt);
  atomicAdd(out_km1, (unsigned long long)wt * (unsigned long long)coeff);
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

__device__ __forceinline__ int dev_block_owner_v0(const int* __restrict__ v0, int nranks,
                                                    int v) {
  int lo = 0, hi = nranks - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (v0[mid] <= v)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

__global__ void k_set_degree_vw(int loc, const int64_t* __restrict__ inc_ptr,
                                int* __restrict__ vw) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int64_t d = inc_ptr[li + 1] - inc_ptr[li];
  if (d < 1) d = 1;
  if (d > 2000000000LL) d = 2000000000LL;
  vw[li] = (int)d;
}

__global__ void k_block_owned_masks(int64_t tot_pins, int n_owned, int n, int nranks, int W,
                                    const int* __restrict__ v0,
                                    const int64_t* __restrict__ owned_ptr,
                                    const int* __restrict__ owned_data,
                                    unsigned long long* __restrict__ masks) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(owned_ptr, n_owned, tot_pins, p);
  if (i < 0) return;
  int v = owned_data[p];
  if (v < 0 || v >= n) return;
  int pr = dev_block_owner_v0(v0, nranks, v);
  atomicOr(&masks[(size_t)i * (size_t)W + (size_t)(pr >> 6)], 1ULL << (pr & 63));
}

__global__ void k_block_hub_masks(int64_t tot_pins, int n_hubs, int v_lo, int v_hi, int rank,
                                  int W, const int64_t* __restrict__ hub_ptr,
                                  const int* __restrict__ hub_data,
                                  unsigned long long* __restrict__ masks) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i = dev_block_find_seg(hub_ptr, n_hubs, tot_pins, p);
  if (i < 0) return;
  int v = hub_data[p];
  if (v < v_lo || v >= v_hi) return;
  atomicOr(&masks[(size_t)i * (size_t)W + (size_t)(rank >> 6)], 1ULL << (rank & 63));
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

}  // namespace

namespace gpu {
namespace vcycle_internal {

using namespace gpu::detail;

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
  double d9[9] = {self_p.ms_nccl_a2a, self_p.ms_nccl_other, self_p.ms_mpi_counts,
                  self_p.ms_mpi_ctrl, self_p.ms_stream_drain, self_p.ms_a2a_pack,
                  self_p.ms_tt_pack,  self_p.ms_tt_hop1,      self_p.ms_tt_hop2};
  long long i9[9] = {(long long)self_p.a2a_calls,       (long long)self_p.a2a_known_calls,
                     (long long)self_p.tt_calls,        (long long)self_p.allreduce_calls,
                     (long long)self_p.allgatherv_calls,(long long)self_p.bcast_calls,
                     (long long)self_p.mpi_ctrl_calls,  (long long)self_p.a2a_bytes_sent,
                     (long long)self_p.a2a_bytes_recv};
  if (MPI_Allreduce(MPI_IN_PLACE, d9, 9, MPI_DOUBLE, MPI_MAX, dc.comm) != MPI_SUCCESS ||
      MPI_Allreduce(MPI_IN_PLACE, i9, 9, MPI_LONG_LONG, MPI_MAX, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  out_max->ms_nccl_a2a = d9[0];
  out_max->ms_nccl_other = d9[1];
  out_max->ms_mpi_counts = d9[2];
  out_max->ms_mpi_ctrl = d9[3];
  out_max->ms_stream_drain = d9[4];
  out_max->ms_a2a_pack = d9[5];
  out_max->ms_tt_pack = d9[6];
  out_max->ms_tt_hop1 = d9[7];
  out_max->ms_tt_hop2 = d9[8];
  out_max->a2a_calls = (int64_t)i9[0];
  out_max->a2a_known_calls = (int64_t)i9[1];
  out_max->tt_calls = (int64_t)i9[2];
  out_max->allreduce_calls = (int64_t)i9[3];
  out_max->allgatherv_calls = (int64_t)i9[4];
  out_max->bcast_calls = (int64_t)i9[5];
  out_max->mpi_ctrl_calls = (int64_t)i9[6];
  out_max->a2a_bytes_sent = (int64_t)i9[7];
  out_max->a2a_bytes_recv = (int64_t)i9[8];
  gpu::comm_trace_dump_all_ranks(dc.comm, dc.rank, dc.nranks);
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

int64_t compute_global_inc_pins(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g) {
  int64_t p = (int64_t)((g.inc_loc_net.len > 0) ? g.inc_loc_net.len : g.inc_data.len);
  if (p == 0 && g.inc_deferred) p = g.inc_accounted_len;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &p, 1, MPI_LONG_LONG, MPI_SUM, dc.comm);
  }
  return p;
}

void launch_sum_kway_weights(cudaStream_t st, int loc, int k, const int* vw_loc,
                             const int* part_loc, unsigned long long* kw) {
  k_sum_kway_weights<<<grid_for(loc), kBlockSize, 0, st>>>(loc, k, vw_loc, part_loc, kw);
}

}  // namespace vcycle_internal

static bool reduce_and_sum_hub_wmasks(const DeviceComm& dc, const DeviceDistGraph& g, int n_hubs,
                                      int W, const ScratchBuf<uint64_t>& d_loc_hmasks,
                                      DevBuf<int64_t>* d_cut_km1, int k_topo = 0,
                                      int topo_beta = 0, int topo_node_size = 0) {
  cudaStream_t st = dc.stream;
  if (dc.nranks <= 1) {
    if (n_hubs > 0) {
      k_kway_sum_masks<<<grid_for(n_hubs), kBlockSize, 0, st>>>(
          n_hubs, W, g.unit_net_w, g.hub_w.ptr,
          reinterpret_cast<const unsigned long long*>(d_loc_hmasks.ptr),
          reinterpret_cast<unsigned long long*>(d_cut_km1->ptr),
          reinterpret_cast<unsigned long long*>(d_cut_km1->ptr + 1),
          k_topo, topo_beta, topo_node_size);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }
  if (g.has_hub_plan) {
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
          reinterpret_cast<unsigned long long*>(d_cut_km1->ptr),
          reinterpret_cast<unsigned long long*>(d_cut_km1->ptr + 1),
          k_topo, topo_beta, topo_node_size);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return cudaStreamSynchronize(st) == cudaSuccess;
  }

  // Fallback when called on a freshly uploaded const DeviceDistGraph without hub plans.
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
  std::vector<int64_t> sc((size_t)dc.nranks, 0), sdisp((size_t)dc.nranks, 0), rc;
  int64_t tot_s = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = tot_s;
    sc[(size_t)r] = (int64_t)buckets[(size_t)r].size();
    tot_s += sc[(size_t)r];
  }
  std::vector<int64_t> sbuf((size_t)tot_s);
  for (int r = 0; r < dc.nranks; ++r) {
    if (sc[(size_t)r] > 0) {
      std::copy(buckets[(size_t)r].begin(), buckets[(size_t)r].end(),
                sbuf.begin() + sdisp[(size_t)r]);
    }
  }
  DevBuf<int64_t> d_hs(dc), d_hr(dc);
  std::vector<int64_t> rbuf;
  if (!d_hs.upload(sbuf) || !device_alltoallv(dc, d_hs, sc, d_hr, rc) ||
      !d_hr.download(rbuf)) {
    return false;
  }
  int64_t tot_r = (int64_t)rbuf.size();
  int64_t n_rec = tot_r / (int64_t)stride;
  std::vector<int64_t> ord((size_t)n_rec);
  for (int64_t i = 0; i < n_rec; ++i) ord[(size_t)i] = i;
  std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
    return rbuf[(size_t)a * (size_t)stride] < rbuf[(size_t)b * (size_t)stride];
  });
  int64_t hcut = 0, hkm1 = 0;
  std::vector<uint64_t> acc((size_t)W, 0ULL);
  for (int64_t i = 0; i < n_rec;) {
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
      int64_t coeff = (int64_t)(parts - 1);
      if (W == 1 && topo_beta > 0 && topo_node_size >= 2 && topo_node_size < k_topo) {
        int nodes = count_nodes_mask64(acc[0], k_topo, topo_node_size);
        if (nodes > 1) coeff += (int64_t)topo_beta * (int64_t)(nodes - 1);
      }
      hcut += wt;
      hkm1 += wt * coeff;
    }
  }
  if (hcut > 0 || hkm1 > 0) {
    int64_t cur[2] = {0, 0};
    if (cudaStreamSynchronize(st) != cudaSuccess ||
        cudaMemcpy(cur, d_cut_km1->ptr, 2 * sizeof(int64_t), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
      return false;
    }
    cur[0] += hcut;
    cur[1] += hkm1;
    if (cudaMemcpy(d_cut_km1->ptr, cur, 2 * sizeof(int64_t), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool device_kway_metrics(const DeviceComm& dc, const DeviceDistGraph& g, int k, int64_t* cut_out,
                         int64_t* km1_out, double* imb_out, bool* bal_out, double eps,
                         int topo_beta, int topo_node_size) {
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
    if (!device_halo_pull_u8_i32(dc, *halo, g.part, &d_part_ext)) return false;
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
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1),
        k, topo_beta, topo_node_size);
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

    if (!reduce_and_sum_hub_wmasks(dc, g, n_hubs, W, d_loc_hmasks, &d_cut_km1, k, topo_beta,
                                   topo_node_size)) {
      return false;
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

bool device_apply_degree_weights(const DeviceComm& dc, DeviceDistGraph* g) {
  if (!g) return false;
  cudaStream_t st = dc.stream;
  int loc = 0;
  if (!graph_v_range(st, *g, dc.rank, nullptr, nullptr, &loc)) return false;
  if (loc <= 0) return true;
  if (g->inc_ptr.len < (size_t)loc + 1 || !g->vw.ensure((size_t)loc)) return false;
  k_set_degree_vw<<<grid_for(loc), kBlockSize, 0, st>>>(loc, g->inc_ptr.ptr, g->vw.ptr);
  return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
}

bool device_block_order_stats(const DeviceComm& dc, const DeviceDistGraph& g,
                              BlockOrderStats* out) {
  if (!out) return false;
  *out = BlockOrderStats{};
  auto t0 = std::chrono::steady_clock::now();
  ScopedProfToggle _pt(dc, false);
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, g, dc.rank, &v_lo, &v_hi, &loc)) return false;

  long long loc_pins = (long long)((g.inc_loc_net.len > 0) ? g.inc_loc_net.len : g.inc_data.len);
  long long mn_p = loc_pins, mx_p = loc_pins, sm_p = loc_pins;
  if (dc.nranks > 1) {
    if (MPI_Allreduce(&loc_pins, &mn_p, 1, MPI_LONG_LONG, MPI_MIN, dc.comm) != MPI_SUCCESS ||
        MPI_Allreduce(&loc_pins, &mx_p, 1, MPI_LONG_LONG, MPI_MAX, dc.comm) != MPI_SUCCESS ||
        MPI_Allreduce(&loc_pins, &sm_p, 1, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  out->glob_pins = (int64_t)sm_p;
  out->min_pins = (int64_t)mn_p;
  out->max_pins = (int64_t)mx_p;
  double avg_p = (dc.nranks > 0) ? ((double)sm_p / (double)dc.nranks) : 0.0;
  out->nnz_skew = (avg_p > 0.0) ? ((double)mx_p / avg_p) : 1.0;

  if (dc.nranks <= 1 || g.nnets <= 0 || sm_p <= 0) {
    out->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
    return true;
  }

  DevBuf<int64_t> d_cut_km1(dc);
  if (!d_cut_km1.ensure(2) ||
      cudaMemsetAsync(d_cut_km1.ptr, 0, 2 * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }

  int W = (dc.nranks + 63) / 64;
  int n_owned = (int)g.owned_ids.len;
  int64_t tot_owned = (int64_t)g.owned_data.len;
  if (n_owned > 0 && tot_owned > 0 && g.n > 0) {
    ScratchBuf<uint64_t> d_masks;
    if (!d_masks.ensure((size_t)n_owned * (size_t)W, st) ||
        cudaMemsetAsync(d_masks.ptr, 0, (size_t)n_owned * (size_t)W * sizeof(uint64_t), st) !=
            cudaSuccess) {
      return false;
    }
    k_block_owned_masks<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
        tot_owned, n_owned, g.n, dc.nranks, W, g.v0.ptr, g.owned_ptr.ptr, g.owned_data.ptr,
        reinterpret_cast<unsigned long long*>(d_masks.ptr));
    k_kway_sum_masks<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, W, g.unit_net_w, g.owned_w.ptr, reinterpret_cast<unsigned long long*>(d_masks.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  int n_hubs = (int)g.hub_ids.len;
  bool do_hubs = false;
  if (g.has_hub_plan) {
    do_hubs = g.any_sharded_hubs;
  } else {
    int loc_h = (n_hubs > 0 && g.hub_data.len > 0) ? 1 : 0;
    int any_h = loc_h;
    if (MPI_Allreduce(&loc_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) return false;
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
        k_block_hub_masks<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, v_lo, v_hi, dc.rank, W, g.hub_ptr.ptr, g.hub_data.ptr,
            reinterpret_cast<unsigned long long*>(d_loc_hmasks.ptr));
        if (cudaGetLastError() != cudaSuccess) return false;
      }
    }
    if (!reduce_and_sum_hub_wmasks(dc, g, n_hubs, W, d_loc_hmasks, &d_cut_km1)) {
      return false;
    }
  }

  if (!device_allreduce_sum(dc, d_cut_km1)) return false;
  std::vector<int64_t> ck;
  if (!d_cut_km1.download(ck) || ck.size() < 2) return false;
  out->cut = ck[0];
  out->km1 = ck[1];
  out->km1_per_nnz = (out->glob_pins > 0) ? ((double)out->km1 / (double)out->glob_pins) : 0.0;
  out->km1_per_n = (g.n > 0) ? ((double)out->km1 / (double)g.n) : 0.0;
  out->ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace gpu

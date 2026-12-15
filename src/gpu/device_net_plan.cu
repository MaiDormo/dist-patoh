#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace detail {
int sort_end_bit_hi32(int64_t hi_count);
bool cub_sort_unique_u64_endbit(cudaStream_t st, ScratchBuf<uint64_t>* d_keys_io,
                                ScratchBuf<uint64_t>* d_uniq, int64_t* out_nuniq,
                                bool trim_invalid, int end_bit);
}  // namespace detail
}  // namespace gpu

namespace {

using namespace gpu::detail;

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

__global__ void k_inc_count_pins_nosmem(int64_t tot_pins, int n, int rank, int nranks,
                                        const int* __restrict__ v0, const int* __restrict__ data,
                                        int64_t* __restrict__ send_cnt,
                                        int64_t* __restrict__ loc_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int v = data[p];
  if (v >= 0 && v < n) {
    int dest = dev_block_owner(v, nranks, v0);
    if (dest == rank)
      atomicAdd(reinterpret_cast<unsigned long long*>(loc_cnt), 1ULL);
    else if (dest >= 0 && dest < nranks)
      atomicAdd(reinterpret_cast<unsigned long long*>(&send_cnt[dest]), 2ULL);
  }
}

__global__ void k_inc_pack_csr_nosmem(int64_t tot_pins, int n_segs, int n, int rank, int nranks,
                                      int v_lo, const int* __restrict__ v0,
                                      const int* __restrict__ ids, const int64_t* __restrict__ ptr,
                                      const int* __restrict__ data, int64_t* __restrict__ loc_cur,
                                      uint64_t* __restrict__ loc_pairs,
                                      int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int seg = dev_block_find_seg(ptr, n_segs, tot_pins, p);
  if (seg < 0) return;
  int v = data[p];
  if (v < 0 || v >= n) return;
  int e = ids[seg];
  int dest = dev_block_owner(v, nranks, v0);
  if (dest == rank) {
    int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(loc_cur), 1ULL);
    loc_pairs[pos] = ((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e;
  } else if (dest >= 0 && dest < nranks) {
    int64_t pos = (int64_t)atomicAdd(reinterpret_cast<unsigned long long*>(&send_cur[dest]), 2ULL);
    send_buf[pos] = v;
    send_buf[pos + 1] = e;
  }
}

__global__ void k_inc_count_pins(int64_t tot_pins, int n, int rank, int nranks,
                                 const int* __restrict__ v0, const int* __restrict__ data,
                                 int64_t* __restrict__ send_cnt, int64_t* __restrict__ loc_cnt) {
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
                               int64_t* __restrict__ loc_cur, uint64_t* __restrict__ loc_pairs,
                               int64_t* __restrict__ send_cur, int* __restrict__ send_buf) {
  extern __shared__ int64_t sm_i64[];
  int tid = threadIdx.x;
  int64_t* sm_base = sm_i64;
  int* sm_cnt = (int*)(sm_base + (nranks + 1));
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
    loc_pairs[sm_base[nranks] + (int64_t)off] =
        ((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e;
  } else if (dest >= 0) {
    int64_t pos = sm_base[dest] + (int64_t)off;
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
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const bool valid = i < n_uniq;
  uint32_t lv = 0;
  if (valid) {
    const uint64_t kv = uniq_keys[i];
    inc_data[i] = (int)(uint32_t)kv;
    lv = (uint32_t)(kv >> 32);
  }
  // One atomicAdd per contiguous run of the same local vertex in this warp.
  // Lane 0 starts a run. Lanes outside the local range use a unique key.
  const bool in = valid && (int)lv < loc;
  const uint32_t key = in ? lv : (0x80000000u | (uint32_t)lane);
  const uint32_t prev = __shfl_up_sync(0xffffffffu, key, 1, 32);
  const bool start = (lane == 0) || (prev != key);
  const unsigned starts = __ballot_sync(0xffffffffu, start);
  if (in && start) {
    const unsigned higher = (lane == 31) ? 0u : (starts >> (lane + 1));
    const int next = higher ? (lane + __ffs(higher)) : 32;
    atomicAdd(&deg[(int)lv], next - lane);
  }
}

}  // namespace

namespace gpu {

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
  if (!g->has_net_plan) g->net_fwd_2t_plan.reset();
  if (!g->has_hub_plan) {
    g->hub_fwd_2t_plan.reset();
    g->hub_rev_2t_plan.reset();
  }

  size_t n_owned = g->owned_ids.len;
  size_t n_hubs = g->hub_ids.len;

  // Boundary owned nets that this rank sends to other ranks.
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
          !detail::cub_sort_unique_u64_endbit(st, &d_pairs, &d_uniq_pairs, &n_pairs,
                                             /*trim_invalid=*/true,
                                             detail::sort_end_bit_hi32(dc.nranks))) {
        return false;
      }
      d_pairs.reset();
      if (n_pairs > 0) {
        if (!g->net_send_owned_idx.ensure((size_t)n_pairs) ||
            !count_hi32_and_extract_lo32(st, n_pairs, dc.nranks, d_uniq_pairs.ptr,
                                         &g->net_send_cnt, g->net_send_owned_idx.ptr)) {
          return false;
        }
      } else {
        g->net_send_owned_idx.reset();
      }
    } else {
      g->net_send_owned_idx.reset();
    }

    DevBuf<int> d_send_gid(dc);
    if (n_pairs > 0) {
      if (!d_send_gid.ensure((size_t)n_pairs) ||
          !gather_i32(st, (int)n_pairs, g->net_send_owned_idx.ptr, g->owned_ids.ptr,
                      d_send_gid.ptr)) {
        return false;
      }
    }
    if (!device_alltoallv(dc, d_send_gid, g->net_send_cnt, d_recv_gid, g->net_recv_cnt)) {
      return false;
    }
    d_send_gid.reset();

    if (!g->unit_net_w) {
      DevBuf<int> d_send_w(dc);
      if (n_pairs > 0 && g->owned_w.len == n_owned) {
        if (!d_send_w.ensure((size_t)n_pairs) ||
            !gather_i32(st, (int)n_pairs, g->net_send_owned_idx.ptr, g->owned_w.ptr,
                        d_send_w.ptr)) {
          return false;
        }
      }
      if (!device_alltoallv_known(dc, d_send_w, g->net_send_cnt, g->net_recv_cnt, d_recv_w,
                                  &g->net_fwd_2t_plan)) {
        return false;
      }
      if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
  }

  // Step B: Build dense rank-local net table (owned U hub U recv) and drop duplicate inc_data.
  size_t n_recv = d_recv_gid.len;
  size_t tot_net_refs = n_owned + n_hubs + n_recv;
  DevBuf<int> old_loc_net_gid;
  bool remap_existing_inc_loc =
      (g->inc_data.len == 0 && g->inc_loc_net.len > 0 && g->loc_net_gid.len > 0);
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
    auto append_gids = [&](const DevBuf<int>& src, size_t cnt) -> bool {
      if (cnt == 0) return true;
      if (cudaMemcpyAsync(d_all_gids.ptr + off, src.ptr, cnt * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      off += cnt;
      return true;
    };
    if (!append_gids(g->owned_ids, n_owned) || !append_gids(g->hub_ids, n_hubs) ||
        !append_gids(d_recv_gid, n_recv)) {
      return false;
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
      if (!g->inc_loc_net.ensure(inc_len) ||
          !lookup_sorted_i32(st, (int64_t)inc_len, n_loc, g->loc_net_gid.ptr, g->inc_data.ptr,
                             g->inc_loc_net.ptr) ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      g->inc_data.reset();
    } else if (remap_existing_inc_loc) {
      k_remap_inc_loc_net<<<grid_for((int64_t)g->inc_loc_net.len), kBlockSize, 0, st>>>(
          (int64_t)g->inc_loc_net.len, n_loc, g->loc_net_gid.ptr, old_loc_net_gid.ptr,
          g->inc_loc_net.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    } else {
      g->inc_loc_net.reset();
    }

    auto map_ids_to_loc = [&](const DevBuf<int>& ids, size_t cnt, DevBuf<int>* out_idx) -> bool {
      if (cnt == 0 || n_loc == 0) {
        out_idx->reset();
        return true;
      }
      return out_idx->ensure(cnt) &&
             lookup_sorted_i32(st, (int64_t)cnt, n_loc, g->loc_net_gid.ptr, ids.ptr, out_idx->ptr);
    };
    if (!map_ids_to_loc(g->owned_ids, n_owned, &g->owned_loc_net) ||
        !map_ids_to_loc(g->hub_ids, n_hubs, &g->hub_loc_net) ||
        !map_ids_to_loc(d_recv_gid, n_recv, &g->net_recv_loc_idx)) {
      return false;
    }

    if (!g->unit_net_w && n_loc > 0) {
      if (!g->loc_net_w.ensure((size_t)n_loc) || !fill_const_i32(st, n_loc, 1, g->loc_net_w.ptr)) {
        return false;
      }
      if (n_owned > 0 && g->owned_w.len == n_owned &&
          !scatter_i32(st, (int)n_owned, g->owned_loc_net.ptr, g->owned_w.ptr, g->loc_net_w.ptr)) {
        return false;
      }
      if (n_hubs > 0 && g->hub_w.len == n_hubs &&
          !scatter_i32(st, (int)n_hubs, g->hub_loc_net.ptr, g->hub_w.ptr, g->loc_net_w.ptr)) {
        return false;
      }
      if (n_recv > 0 && d_recv_w.len == n_recv &&
          !scatter_i32(st, (int)n_recv, g->net_recv_loc_idx.ptr, d_recv_w.ptr, g->loc_net_w.ptr)) {
        return false;
      }
    } else {
      g->loc_net_w.reset();
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  }
  d_recv_gid.reset();
  d_recv_w.reset();
  old_loc_net_gid.reset();
  g->has_net_plan = true;

  // Step C: Build sharded-hub reduction plan when any rank has sharded hubs
  int loc_has_h = (n_hubs > 0) ? 1 : 0;
  int any_h = loc_has_h;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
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
      ScratchBuf<int> d_order;
      if (!order_by_owner_i32(st, (int)n_hubs, dc.nranks, g->hub_owner.ptr, &d_order,
                              &g->hub_send_cnt) ||
          !g->hub_send_idx.ensure(n_hubs) ||
          cudaMemcpyAsync(g->hub_send_idx.ptr, d_order.ptr, n_hubs * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          !d_send_meta.ensure(n_hubs * 3)) {
        return false;
      }
      k_pack_hub_plan_meta<<<grid_for((int64_t)n_hubs), kBlockSize, 0, st>>>(
          (int)n_hubs, g->hub_send_idx.ptr, g->hub_ids.ptr, g->hub_size.ptr, g->unit_net_w,
          g->hub_w.ptr, d_send_meta.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      for (int r = 0; r < dc.nranks; ++r) meta_sc[(size_t)r] = g->hub_send_cnt[(size_t)r] * 3;
    } else {
      g->hub_send_idx.reset();
    }

    if (!device_alltoallv(dc, d_send_meta, meta_sc, d_recv_meta, meta_rc)) return false;
    g->hub_recv_cnt.assign((size_t)dc.nranks, 0);
    for (int r = 0; r < dc.nranks; ++r) g->hub_recv_cnt[(size_t)r] = meta_rc[(size_t)r] / 3;

    int n_recv_m = (int)(d_recv_meta.len / 3);
    if (n_recv_m > 0) {
      ScratchBuf<int> d_rgid, d_ugid;
      if (!d_rgid.ensure((size_t)n_recv_m, st)) return false;
      k_unpack_hub_plan_gids<<<grid_for(n_recv_m), kBlockSize, 0, st>>>(n_recv_m, d_recv_meta.ptr,
                                                                        d_rgid.ptr);
      int64_t n_own_h64 = 0;
      if (cudaGetLastError() != cudaSuccess ||
          !cub_sort_unique_i32(st, n_recv_m, d_rgid.ptr, &d_ugid, &n_own_h64)) {
        return false;
      }
      int n_own_h = (int)n_own_h64;
      g->n_owned_hubs = n_own_h;
      if (!g->owned_hub_gid.ensure((size_t)n_own_h) || !g->owned_hub_size.ensure((size_t)n_own_h) ||
          !g->hub_recv_slot.ensure((size_t)n_recv_m) ||
          cudaMemcpyAsync(g->owned_hub_gid.ptr, d_ugid.ptr, (size_t)n_own_h * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
      if (!g->unit_net_w) {
        if (!g->owned_hub_w.ensure((size_t)n_own_h)) return false;
      } else {
        g->owned_hub_w.reset();
      }
      if (!lookup_sorted_i32(st, (int64_t)n_recv_m, n_own_h, g->owned_hub_gid.ptr, d_rgid.ptr,
                             g->hub_recv_slot.ptr)) {
        return false;
      }
      k_scatter_hub_plan_meta<<<grid_for(n_recv_m), kBlockSize, 0, st>>>(
          n_recv_m, d_recv_meta.ptr, g->hub_recv_slot.ptr, g->unit_net_w, g->owned_hub_size.ptr,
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
  return true;
}

bool device_build_incidence(const DeviceComm& dc, DeviceDistGraph* g, bool defer_incidence) {
  if (!g) return false;
  cudaStream_t st = dc.stream;

  int v_lo = 0, v_hi = 0, loc = 0;
  if (!graph_v_range(st, *g, g->rank, &v_lo, &v_hi, &loc)) return false;
  g->v_lo = v_lo;
  g->v_hi = v_hi;
  g->loc = loc;
  g->has_v_range = true;

  ScratchBuf<int64_t> d_send_cnt, d_loc_cnt;
  if (!d_send_cnt.ensure((size_t)dc.nranks, st) || !d_loc_cnt.ensure(1, st) ||
      cudaMemsetAsync(d_send_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int64_t), st) != cudaSuccess ||
      cudaMemsetAsync(d_loc_cnt.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }

  int n_owned = (int)g->owned_ids.len;
  int64_t tot_owned = (int64_t)g->owned_data.len;
  int n_hubs = (int)g->hub_ids.len;
  int64_t tot_hubs = (int64_t)g->hub_data.len;

  const bool use_smem = (dc.nranks <= detail::max_smem_ranks());
  size_t sm_cnt_bytes = (size_t)(dc.nranks + 1) * sizeof(int);
  if (use_smem && ((tot_owned > 0 || tot_hubs > 0) && g->n > 0) &&
      !detail::ensure_dyn_smem((const void*)k_inc_count_pins, sm_cnt_bytes)) {
    return false;
  }
  if (tot_owned > 0 && g->n > 0) {
    if (use_smem) {
      k_inc_count_pins<<<grid_for(tot_owned), kBlockSize, sm_cnt_bytes, st>>>(
          tot_owned, g->n, dc.rank, dc.nranks, g->v0.ptr, g->owned_data.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    } else {
      k_inc_count_pins_nosmem<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
          tot_owned, g->n, dc.rank, dc.nranks, g->v0.ptr, g->owned_data.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    }
  }
  if (tot_hubs > 0 && g->n > 0) {
    if (use_smem) {
      k_inc_count_pins<<<grid_for(tot_hubs), kBlockSize, sm_cnt_bytes, st>>>(
          tot_hubs, g->n, dc.rank, dc.nranks, g->v0.ptr, g->hub_data.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    } else {
      k_inc_count_pins_nosmem<<<grid_for(tot_hubs), kBlockSize, 0, st>>>(
          tot_hubs, g->n, dc.rank, dc.nranks, g->v0.ptr, g->hub_data.ptr, d_send_cnt.ptr,
          d_loc_cnt.ptr);
    }
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  std::vector<int64_t> send_counts((size_t)dc.nranks, 0);
  int64_t loc_cnt = 0;
  if (cudaMemcpyAsync(send_counts.data(), d_send_cnt.ptr, (size_t)dc.nranks * sizeof(int64_t),
                      cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(&loc_cnt, d_loc_cnt.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) !=
          cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  // Coarsen frames store the pin count and skip the incidence exchange.
  // inc_byte_shadow is the byte size of the CSR this skip does not build.
  if (defer_incidence) {
    std::vector<int64_t> recv_counts((size_t)dc.nranks, 0);
    if (dc.nranks > 1) {
      ScopedMpiCtrlProf _mp(dc);
      if (MPI_Alltoall(send_counts.data(), 1, MPI_LONG_LONG, recv_counts.data(), 1, MPI_LONG_LONG,
                       dc.comm) != MPI_SUCCESS) {
        return false;
      }
    }
    int64_t rem_elems = 0;
    for (int r = 0; r < dc.nranks; ++r) rem_elems += recv_counts[(size_t)r];
    int64_t n_pairs = loc_cnt + rem_elems / 2;
    int64_t glob_pairs = n_pairs;
    if (dc.nranks > 1) {
      ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allreduce(&n_pairs, &glob_pairs, 1, MPI_LONG_LONG, MPI_SUM, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
    }
    if (glob_pairs > 0) {
      g->inc_data.reset();
      g->inc_loc_net.reset();
      g->inc_ptr.reset();
      g->inc_deferred = true;
      g->inc_accounted_len = n_pairs;
      g->inc_byte_shadow = (int64_t)(loc + 1) * (int64_t)sizeof(int64_t) +
                           n_pairs * (int64_t)sizeof(int);
      g->has_net_plan = false;
      g->has_hub_plan = false;
      g->net_fwd_2t_plan.reset();
      g->hub_fwd_2t_plan.reset();
      g->hub_rev_2t_plan.reset();
      g->vtx_halo.ready = false;
      return true;
    }
  }
  g->inc_deferred = false;
  g->inc_byte_shadow = 0;
  g->inc_accounted_len = 0;

  std::vector<int64_t> sdisp((size_t)dc.nranks, 0);
  int64_t total_send = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    sdisp[(size_t)r] = total_send;
    total_send += send_counts[(size_t)r];
  }

  ScratchBuf<int64_t> d_send_cur, d_loc_cur;
  ScratchBuf<uint64_t> d_loc_pairs;
  DevBuf<int> d_send_buf(dc);
  if (!d_send_cur.upload(sdisp, st) || !d_loc_cur.ensure(1, st) ||
      cudaMemsetAsync(d_loc_cur.ptr, 0, sizeof(int64_t), st) != cudaSuccess ||
      !d_send_buf.ensure((size_t)total_send) || !d_loc_pairs.ensure((size_t)loc_cnt, st)) {
    return false;
  }

  size_t sm_pack_bytes = (size_t)(dc.nranks + 1) * (sizeof(int64_t) + sizeof(int));
  if (use_smem && ((tot_owned > 0 && n_owned > 0) || (tot_hubs > 0 && n_hubs > 0)) && g->n > 0 &&
      !detail::ensure_dyn_smem((const void*)k_inc_pack_csr, sm_pack_bytes)) {
    return false;
  }
  if (tot_owned > 0 && n_owned > 0 && g->n > 0) {
    if (use_smem) {
      k_inc_pack_csr<<<grid_for(tot_owned), kBlockSize, sm_pack_bytes, st>>>(
          tot_owned, n_owned, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->owned_ids.ptr,
          g->owned_ptr.ptr, g->owned_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr,
          d_send_buf.ptr);
    } else {
      k_inc_pack_csr_nosmem<<<grid_for(tot_owned), kBlockSize, 0, st>>>(
          tot_owned, n_owned, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->owned_ids.ptr,
          g->owned_ptr.ptr, g->owned_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr,
          d_send_buf.ptr);
    }
  }
  if (tot_hubs > 0 && n_hubs > 0 && g->n > 0) {
    if (use_smem) {
      k_inc_pack_csr<<<grid_for(tot_hubs), kBlockSize, sm_pack_bytes, st>>>(
          tot_hubs, n_hubs, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->hub_ids.ptr, g->hub_ptr.ptr,
          g->hub_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr, d_send_buf.ptr);
    } else {
      k_inc_pack_csr_nosmem<<<grid_for(tot_hubs), kBlockSize, 0, st>>>(
          tot_hubs, n_hubs, g->n, dc.rank, dc.nranks, v_lo, g->v0.ptr, g->hub_ids.ptr, g->hub_ptr.ptr,
          g->hub_data.ptr, d_loc_cur.ptr, d_loc_pairs.ptr, d_send_cur.ptr, d_send_buf.ptr);
    }
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  DevBuf<int> d_recv_buf(dc);
  std::vector<int64_t> recv_counts;
  if (!device_alltoallv(dc, d_send_buf, send_counts, d_recv_buf, recv_counts)) return false;
  d_send_buf.reset();

  bool need_ensure_plan = false;
  auto finish_empty_inc = [&]() -> bool {
    std::vector<int64_t> zeros((size_t)loc + 1, 0);
    g->inc_data.reset();
    g->inc_loc_net.reset();
    if (!g->inc_ptr.upload(zeros)) return false;
    g->inc_deferred = false;
    g->inc_byte_shadow = 0;
    g->inc_accounted_len = 0;
    need_ensure_plan = true;
    return true;
  };

  int64_t rem_pairs = (int64_t)(d_recv_buf.len / 2);
  int64_t tot_pairs = (int64_t)loc_cnt + rem_pairs;
  int64_t n_uniq = 0;
  ScratchBuf<uint64_t> d_uniq;
  if (tot_pairs == 0 || loc == 0) {
    if (!finish_empty_inc()) return false;
  } else {
    ScratchBuf<uint64_t> d_all_pairs;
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

    if (!detail::cub_sort_unique_u64_endbit(st, &d_all_pairs, &d_uniq, &n_uniq,
                                          /*trim_invalid=*/true,
                                          detail::sort_end_bit_hi32(loc))) {
      return false;
    }
    d_all_pairs.reset();
    if (n_uniq <= 0) {
      if (!finish_empty_inc()) return false;
    } else {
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
      g->inc_deferred = false;
      g->inc_byte_shadow = 0;
      g->inc_accounted_len = 0;
      if (g->has_net_plan && g->has_hub_plan && g->vtx_halo.ready && g->n_loc_nets > 0 &&
          g->loc_net_gid.len == (size_t)g->n_loc_nets) {
        if (!g->inc_loc_net.ensure((size_t)n_uniq) ||
            !lookup_sorted_i32(st, n_uniq, g->n_loc_nets, g->loc_net_gid.ptr, g->inc_data.ptr,
                               g->inc_loc_net.ptr) ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
        g->inc_data.reset();
      } else {
        need_ensure_plan = true;
      }
    }
  }

  int loc_need = need_ensure_plan ? 1 : 0;
  int glob_need = loc_need;
  if (dc.nranks > 1) {
    ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_need, &glob_need, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  if (!glob_need) return true;

  g->has_net_plan = false;
  g->has_hub_plan = false;
  g->net_fwd_2t_plan.reset();
  g->hub_fwd_2t_plan.reset();
  g->hub_rev_2t_plan.reset();
  g->vtx_halo.ready = false;
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  return device_ensure_net_plans(dc, g);
}

bool device_materialize_incidence(const DeviceComm& dc, DeviceDistGraph* g) {
  int loc_def = (g && g->inc_deferred) ? 1 : 0;
  int glob_def = loc_def;
  if (dc.nranks > 1) {
    ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_def, &glob_def, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  if (!glob_def) return true;
  if (!g) return false;
  return device_build_incidence(dc, g, false);
}

}  // namespace gpu

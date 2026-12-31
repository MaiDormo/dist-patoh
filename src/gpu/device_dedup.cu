#include <cuda_runtime.h>
#include <mpi.h>

#include <cstdint>
#include <vector>

#include "gpu/device_contract.hpp"
#include "gpu/device_util.cuh"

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

__global__ void k_dedup_pack_i32_to_u16(int64_t n, const int* __restrict__ in,
                                        uint8_t* __restrict__ out_bytes) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  reinterpret_cast<uint16_t*>(out_bytes)[i] = (uint16_t)in[i];
}

__global__ void k_dedup_unpack_u16_to_i32(int64_t n, const uint8_t* __restrict__ in_bytes,
                                          int* __restrict__ out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = (int)reinterpret_cast<const uint16_t*>(in_bytes)[i];
}

__global__ void k_dedup_classify_owned(int n_owned, int nnets, int nranks, int act_r0, int act_nr,
                                       bool majority_owner, const int* __restrict__ v0,
                                       const int* __restrict__ owned_ids,
                                       const int64_t* __restrict__ owned_ptr,
                                       const int* __restrict__ owned_data,
                                       uint64_t* __restrict__ out_hash, int* __restrict__ out_dest,
                                       int* __restrict__ out_len, int* __restrict__ rank_net_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int dest = -1;
  if (i < n_owned) {
    int e = owned_ids[i];
    int64_t b = owned_ptr[i], end = owned_ptr[i + 1];
    int len = (int)(end - b);
    if (e < 0 || e >= nnets || len <= 1) {
      out_dest[i] = -1;
      out_len[i] = 0;
      out_hash[i] = 0;
    } else {
      const int* pins = owned_data + b;
      uint64_t h = dev_hash_pins_arr(pins, len);
      dest = majority_owner ? dev_majority_owner_sorted(pins, len, nranks, v0, h)
                            : (act_r0 + (int)(h % (uint64_t)act_nr));
      out_hash[i] = h;
      out_dest[i] = dest;
      out_len[i] = len;
    }
  }
  uint32_t peers = __match_any_sync(0xffffffffu, dest);
  int lane = threadIdx.x & 31;
  if (dest >= 0 && lane == (__ffs((int)peers) - 1)) {
    atomicAdd(&rank_net_cnt[dest], __popc(peers));
  }
}

__global__ void k_dedup_reclassify_hash(int n_owned, int act_r0, int act_nr,
                                        const uint64_t* __restrict__ hash,
                                        const int* __restrict__ len, int* __restrict__ out_dest,
                                        int* __restrict__ rank_net_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  if (len[i] <= 1) {
    out_dest[i] = -1;
    return;
  }
  int dest = act_r0 + (int)(hash[i] % (uint64_t)act_nr);
  out_dest[i] = dest;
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

__global__ void k_dedup_init_idx(int n_cand, int* __restrict__ cand_idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_cand) cand_idx[i] = i;
}

__global__ void k_dedup_mark_dups(int n_cand, const uint64_t* __restrict__ sorted_hash,
                                      const int* __restrict__ sorted_idx,
                                      const int* __restrict__ cand_len,
                                      const int64_t* __restrict__ cand_off,
                                      const int* __restrict__ cand_pins, int* __restrict__ is_rep) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int pos = (int)(tid >> 5);
  int lane = (int)(tid & 31);
  if (pos >= n_cand) return;
  if (pos == 0 || sorted_hash[pos] != sorted_hash[pos - 1]) {
    if (lane == 0) is_rep[pos] = 1;
    return;
  }
  int a = sorted_idx[pos];
  int b = sorted_idx[pos - 1];
  int la = cand_len[a];
  int lb = cand_len[b];
  bool eq = (la == lb);
  if (eq) {
    int64_t pa = cand_off[a];
    int64_t pb = cand_off[b];
    for (int base = 0; base < la; base += 32) {
      int i = base + lane;
      int mismatch = (i < la && cand_pins[pa + i] != cand_pins[pb + i]) ? 1 : 0;
      if (__any_sync(0xffffffffu, mismatch != 0)) {
        eq = false;
        break;
      }
    }
  }
  if (lane == 0) is_rep[pos] = eq ? 0 : 1;
}

__global__ void k_dedup_scatter_meta(int n_cand, const int* __restrict__ sorted_idx,
                                     const int* __restrict__ is_rep,
                                     const int64_t* __restrict__ rep_slot,
                                     const int* __restrict__ cand_len,
                                     const int64_t* __restrict__ cand_w,
                                     unsigned long long* __restrict__ out_w64,
                                     int* __restrict__ out_len, int* __restrict__ out_rep_idx) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n_cand) return;
  int ck = sorted_idx[pos];
  int rep = is_rep[pos];
  int out_pos = (int)rep_slot[pos] + rep - 1;
  int64_t w = cand_w[ck];
  if (w > kMaxNetWeight) w = kMaxNetWeight;
  if (w < 1) w = 1;
  atomicAdd(&out_w64[out_pos], (unsigned long long)w);
  if (rep) {
    out_len[out_pos] = cand_len[ck];
    out_rep_idx[out_pos] = ck;
  }
}

__global__ void k_dedup_clamp_w(int n_out, const unsigned long long* __restrict__ out_w64,
                                int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_out) return;
  unsigned long long w = out_w64[i];
  if (w > (unsigned long long)kMaxNetWeight) w = (unsigned long long)kMaxNetWeight;
  if (w < 1ULL) w = 1ULL;
  out_w[i] = (int)w;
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

__global__ void k_rep_pack_hub_ew(int n_hubs, const int* __restrict__ hub_ids,
                                  const int* __restrict__ hub_w, int64_t* __restrict__ out_ew) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n_hubs) {
    out_ew[k] = (int64_t)(((uint64_t)(uint32_t)hub_ids[k] << 32) |
                          (uint32_t)(hub_w ? hub_w[k] : 1));
  }
}

__global__ void k_rep_lookup_hub_w(int n_hub_nets, int n_w_pairs,
                                   const int* __restrict__ hub_ids,
                                   const uint64_t* __restrict__ w_pairs,
                                   int* __restrict__ out_w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_hub_nets) return;
  out_w[i] = dev_lookup_u64_hi32(w_pairs, n_w_pairs, (uint32_t)hub_ids[i], 1);
}

}  // namespace

namespace gpu {

bool device_dedup_compact_nets(const DeviceComm& dc, DeviceDistGraph* g, bool majority_owner,
                               bool defer_incidence, int owner_r_start, int owner_nranks) {
  if (!g) return false;
  cudaStream_t st = dc.stream;
  const int act_r0 = (owner_nranks > 0) ? owner_r_start : 0;
  const int act_nr = (owner_nranks > 0) ? owner_nranks : dc.nranks;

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

  // Step 1: Classify owned nets into kept (dest == rank) vs shipped (dest != rank)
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
        n_owned, g->nnets, dc.nranks, act_r0, act_nr, majority_owner, g->v0.ptr, g->owned_ids.ptr,
        g->owned_ptr.ptr, g->owned_data.ptr, d_hash.ptr, d_dest.ptr, d_len.ptr, d_rank_cnt.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  std::vector<int> rank_net_cnt;
  if (!d_rank_cnt.download(rank_net_cnt)) return false;

  if (majority_owner && act_nr > 1) {
    std::vector<int64_t> loc64((size_t)dc.nranks), glob64((size_t)dc.nranks, 0);
    for (int r = 0; r < dc.nranks; ++r) loc64[(size_t)r] = rank_net_cnt[(size_t)r];
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allreduce(loc64.data(), glob64.data(), dc.nranks, MPI_LONG_LONG, MPI_SUM, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
    }
    int64_t tot_c = 0, max_c = 0;
    for (int r = act_r0; r < act_r0 + act_nr; ++r) {
      tot_c += glob64[(size_t)r];
      max_c = std::max(max_c, glob64[(size_t)r]);
    }
    if (tot_c > 1024 && (double)max_c > ((double)tot_c / (double)act_nr) * 1.4) {
      if (cudaMemsetAsync(d_rank_cnt.ptr, 0, (size_t)dc.nranks * sizeof(int), st) != cudaSuccess) {
        return false;
      }
      if (n_owned > 0) {
        k_dedup_reclassify_hash<<<grid_for(n_owned), kBlockSize, 0, st>>>(
            n_owned, act_r0, act_nr, d_hash.ptr, d_len.ptr, d_dest.ptr, d_rank_cnt.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!d_rank_cnt.download(rank_net_cnt)) return false;
    }
  }

  int n_kept = rank_net_cnt[(size_t)dc.rank];
  std::vector<int> ship_net_disp((size_t)dc.nranks, 0);
  int n_ship = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    ship_net_disp[(size_t)r] = n_ship;
    if (r != dc.rank) n_ship += rank_net_cnt[(size_t)r];
  }

  // Step 2: Materialize headers + flat pin buffers for kept and shipped owned nets
  ScratchBuf<uint64_t> d_kept_hash;
  ScratchBuf<int> d_kept_w, d_kept_len, d_kept_pins;
  ScratchBuf<int64_t> d_kept_off;
  DevBuf<int> d_ship_meta(dc), d_ship_pins(dc);
  std::vector<int64_t> send_meta_cnt((size_t)dc.nranks, 0), send_pin_cnt((size_t)dc.nranks, 0);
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
      if (r != dc.rank) send_meta_cnt[(size_t)r] = (int64_t)rank_net_cnt[(size_t)r] * 4LL;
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

  // Step 3: Exchange candidate headers and pins
  DevBuf<int> d_recv_meta(dc), d_recv_pins(dc);
  std::vector<int64_t> recv_meta_cnt, recv_pin_cnt;
  {
    ScopedCommTag _ct("dedup_ship_meta");
    if (!device_alltoallv(dc, d_ship_meta, send_meta_cnt, d_recv_meta, recv_meta_cnt)) return false;
  }
  d_ship_meta.reset();
  if (g->n <= 65536) {
    std::vector<int64_t> sp_b((size_t)dc.nranks, 0), rp_b;
    for (int r = 0; r < dc.nranks; ++r) sp_b[(size_t)r] = send_pin_cnt[(size_t)r] * 2;
    DevBuf<uint8_t> d_sp_u8(dc), d_rp_u8(dc);
    int64_t n_sp = (int64_t)d_ship_pins.len;
    if (n_sp > 0) {
      if (!d_sp_u8.ensure((size_t)n_sp * 2)) return false;
      k_dedup_pack_i32_to_u16<<<grid_for(n_sp), kBlockSize, 0, st>>>(n_sp, d_ship_pins.ptr,
                                                                     d_sp_u8.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    d_ship_pins.reset();
    {
      ScopedCommTag _ct("dedup_ship_pins");
      if (!device_alltoallv(dc, d_sp_u8, sp_b, d_rp_u8, rp_b)) return false;
    }
    int64_t n_rp = (int64_t)(d_rp_u8.len / 2);
    if (n_rp > 0) {
      if (!d_recv_pins.ensure((size_t)n_rp)) return false;
      k_dedup_unpack_u16_to_i32<<<grid_for(n_rp), kBlockSize, 0, st>>>(n_rp, d_rp_u8.ptr,
                                                                       d_recv_pins.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  } else {
    ScopedCommTag _ct("dedup_ship_pins");
    if (!device_alltoallv(dc, d_ship_pins, send_pin_cnt, d_recv_pins, recv_pin_cnt)) return false;
    d_ship_pins.reset();
  }

  // Step 4: Merge local-kept + received spans and deduplicate via CUB radix sort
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
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          !i32_to_i64_arr(st, n_kept, d_kept_w.ptr, d_cand_w.ptr)) {
        return false;
      }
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
          !build_csr_ptr_from_i32(st, d_rlen.ptr, n_recv, &d_roff, nullptr) ||
          !shift_i64_arr(st, n_recv + 1, kept_tot_pins, d_roff.ptr, d_cand_off.ptr + n_kept)) {
        return false;
      }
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

    ScratchBuf<uint64_t> d_sorted_hash;
    ScratchBuf<int> d_idx_in, d_sorted_idx;
    if (!d_idx_in.ensure((size_t)n_cand, st)) return false;
    k_dedup_init_idx<<<grid_for(n_cand), kBlockSize, 0, st>>>(n_cand, d_idx_in.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !cub_sort_pairs_u64_i32(st, n_cand, d_cand_hash.ptr, &d_sorted_hash, d_idx_in.ptr,
                                &d_sorted_idx)) {
      return false;
    }
    d_cand_hash.reset();
    d_idx_in.reset();

    ScratchBuf<int> d_is_rep;
    ScratchBuf<int64_t> d_rep_slot;
    if (!d_is_rep.ensure((size_t)n_cand, st)) return false;
    k_dedup_mark_dups<<<grid_for((int64_t)n_cand * 32LL), kBlockSize, 0, st>>>(
        n_cand, d_sorted_hash.ptr, d_sorted_idx.ptr, d_cand_len.ptr, d_cand_off.ptr,
        d_cand_pins.ptr, d_is_rep.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
    d_sorted_hash.reset();

    int64_t loc_owned64 = 0;
    if (!build_csr_ptr_from_i32(st, d_is_rep.ptr, n_cand, &d_rep_slot, &loc_owned64)) {
      return false;
    }
    local_owned = (int)loc_owned64;

    if (local_owned > 0) {
      ScratchBuf<unsigned long long> d_out_w64;
      ScratchBuf<int> d_rep_idx;
      if (!d_out_w64.ensure((size_t)local_owned, st) ||
          cudaMemsetAsync(d_out_w64.ptr, 0, (size_t)local_owned * sizeof(unsigned long long), st) !=
              cudaSuccess ||
          !d_out_w.ensure((size_t)local_owned) || !d_out_len.ensure((size_t)local_owned, st) ||
          !d_rep_idx.ensure((size_t)local_owned, st)) {
        return false;
      }
      k_dedup_scatter_meta<<<grid_for(n_cand), kBlockSize, 0, st>>>(
          n_cand, d_sorted_idx.ptr, d_is_rep.ptr, d_rep_slot.ptr, d_cand_len.ptr, d_cand_w.ptr,
          d_out_w64.ptr, d_out_len.ptr, d_rep_idx.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      k_dedup_clamp_w<<<grid_for(local_owned), kBlockSize, 0, st>>>(local_owned, d_out_w64.ptr,
                                                                     d_out_w.ptr);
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

  // Step 5: Compute contiguous owned net IDs [0..total_owned) + surviving hub IDs
  std::vector<int> owned_cnts((size_t)dc.nranks, local_owned);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allgather(&local_owned, 1, MPI_INT, owned_cnts.data(), 1, MPI_INT, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }
  int owned_base = 0, total_owned = 0;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r < dc.rank) owned_base += owned_cnts[(size_t)r];
    total_owned += owned_cnts[(size_t)r];
  }
  if (local_owned > 0 && !fill_iota_i32(st, local_owned, owned_base, &g->owned_ids)) return false;

  // Copy compacted weights into g->owned_w.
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
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_has_h, &any_h, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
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
        if (!order_by_owner_i32(st, n_hubs, dc.nranks, g->hub_owner.ptr, &d_h_order, &h_sc) ||
            !d_send_hids.ensure((size_t)n_hubs) ||
            !gather_i32(st, n_hubs, d_h_order.ptr, g->hub_ids.ptr, d_send_hids.ptr)) {
          return false;
        }
      }

      {
        ScopedCommTag _ct("dedup_hub_ids");
        if (!device_alltoallv(dc, d_send_hids, h_sc, d_recv_hids, h_rc)) return false;
      }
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
      {
        gpu::ScopedMpiCtrlProf _mp(dc);
        if (MPI_Allgather(&n_my_hubs, 1, MPI_INT, hub_cnts.data(), 1, MPI_INT, dc.comm) !=
            MPI_SUCCESS) {
          return false;
        }
      }
      int hub_base = 0;
      for (int r = 0; r < dc.nranks; ++r) {
        if (r < dc.rank) hub_base += hub_cnts[(size_t)r];
        total_hubs += hub_cnts[(size_t)r];
      }

      DevBuf<int> d_reply_new(dc), d_recv_new(dc);
      if (d_recv_hids.len > 0) {
        if (!d_reply_new.ensure(d_recv_hids.len)) return false;
        k_map_hub_new_ids<<<grid_for((int64_t)d_recv_hids.len), kBlockSize, 0, st>>>(
            (int)d_recv_hids.len, n_my_hubs, total_owned + hub_base, d_my_hubs.ptr,
            d_recv_hids.ptr, d_reply_new.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      {
        ScopedCommTag _ct("dedup_hub_ids_rep");
        if (!device_alltoallv_known(dc, d_reply_new, h_rc, h_sc, d_recv_new)) return false;
      }
      if (n_hubs > 0 && d_recv_new.len == (size_t)n_hubs &&
          !scatter_i32(st, n_hubs, d_h_order.ptr, d_recv_new.ptr, g->hub_ids.ptr)) {
        return false;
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
  // Populate hub_w with 1s if input was unit_net_w before dedup created non-unit owned_w
  if (g->unit_net_w && g->hub_ids.len > 0) {
    if (!g->hub_w.ensure(g->hub_ids.len) ||
        !fill_const_i32(st, (int)g->hub_ids.len, 1, g->hub_w.ptr)) {
      return false;
    }
  }
  g->unit_net_w = false;
  if (!compress_net_weights_gpu(dc, g)) return false;

  g->has_ghosts = false;
  g->has_net_plan = false;
  g->has_hub_plan = false;
  g->net_fwd_2t_plan.reset();
  g->hub_fwd_2t_plan.reset();
  g->hub_rev_2t_plan.reset();
  g->vtx_halo.ready = false;
  g->owned_sig0.reset();
  g->owned_sig1.reset();
  g->hub_sig0.reset();
  g->hub_sig1.reset();
  g->g0_flat.reset();
  g->g1_flat.reset();

  return device_build_incidence(dc, g, defer_incidence);
}

bool device_can_replicate_coarsest(const DeviceComm& dc, const DeviceDistGraph& g, int max_n,
                                   int64_t max_pins) {
  if (g.n <= 0 || g.n > max_n || g.nnets > 2500000) return false;
  int64_t loc_pins = (int64_t)g.owned_data.len + (int64_t)g.hub_data.len;
  int64_t tot_pins = loc_pins;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_pins, &tot_pins, 1, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  if (tot_pins > max_pins) return false;

  int64_t est_bytes = (int64_t)g.n * 64LL + (int64_t)g.nnets * 32LL + tot_pins * 40LL;
  size_t free_b = 0, total_b = 0;
  int64_t loc_free = 0, loc_total = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    loc_free = (int64_t)free_b;
    loc_total = (int64_t)total_b;
  }
  int64_t min_ft[2] = {loc_free, loc_total};
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(MPI_IN_PLACE, min_ft, 2, MPI_LONG_LONG, MPI_MIN, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }
  int64_t budget = min_ft[0] / 6;
  if (min_ft[1] > 0) budget = std::min(budget, min_ft[1] / 12);
  return (min_ft[0] > 0) && (est_bytes <= budget);
}

bool device_replicate_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                            const DeviceComm& self_dc, DeviceDistGraph* out, bool node0_only) {
  if (!out || self_dc.nranks != 1) return false;
  const bool use_n0 = node0_only && dc.nranks > 1 && dc.num_nodes > 1 && dc.homogeneous_nodes &&
                      dc.node_comm != MPI_COMM_NULL;
  const bool active_rep = (!use_n0 || dc.node_id == 0);
  auto rep_gather_i32 = [&](const DevBuf<int>& src, DevBuf<int>& dst) -> bool {
    return use_n0 ? device_allgatherv_node0(dc, src, dst) : device_allgatherv(dc, src, dst);
  };
  auto rep_gather_i64 = [&](const DevBuf<int64_t>& src, DevBuf<int64_t>& dst) -> bool {
    return use_n0 ? device_allgatherv_node0(dc, src, dst) : device_allgatherv(dc, src, dst);
  };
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
  if (active_rep && !rep.v0.upload(std::vector<int>{0, g.n})) return false;

  auto gather_loc_to_rep = [&](const DevBuf<int>& src, DevBuf<int>* dst) -> bool {
    int loc_has = (src.len > 0) ? 1 : 0;
    int any_has = loc_has;
    if (dc.nranks > 1) {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allreduce(&loc_has, &any_has, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
        return false;
      }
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
    return rep_gather_i32(src, *dst);
  };
  if (!gather_loc_to_rep(g.vw, &rep.vw) || !gather_loc_to_rep(g.part, &rep.part) ||
      !gather_loc_to_rep(g.comm_id, &rep.comm_id)) {
    return false;
  }
  rep.has_comm_id = active_rep && (rep.comm_id.len == (size_t)rep.n && rep.n > 0);

  // Step 1: Gather/Allgather all owned small nets (+ weights when !unit_net_w)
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
  if (!rep_gather_i32(g.owned_ids, d_all_oids) ||
      !rep_gather_i32(d_loc_olen, d_all_olen) ||
      !rep_gather_i32(g.owned_data, d_all_odata)) {
    return false;
  }
  if (!g.unit_net_w && !rep_gather_i32(g.owned_w, d_all_ow)) return false;
  d_loc_olen.reset();
  int n_owned_all = (int)d_all_oids.len;

  // Step 2: Merge sharded hub fragments across ranks into unified whole nets
  int loc_has_hubs = (g.hub_ids.len > 0 && g.hub_data.len > 0) ? 1 : 0;
  int any_hubs = loc_has_hubs;
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(&loc_has_hubs, &any_hubs, 1, MPI_INT, MPI_MAX, dc.comm) != MPI_SUCCESS) {
      return false;
    }
  }

  int n_hub_nets = 0;
  DevBuf<int> d_h_ids, d_h_data, d_h_w;
  DevBuf<int64_t> d_h_ptr;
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
    if (!rep_gather_i64(d_loc_hkeys, d_all_hkeys)) return false;
    d_loc_hkeys.reset();

    ScratchBuf<uint64_t> d_uniq_hw;
    int n_uniq_hw = 0;
    if (!g.unit_net_w) {
      int n_loc_h = (int)g.hub_ids.len;
      DevBuf<int64_t> d_loc_hw(dc), d_all_hw(dc);
      if (!d_loc_hw.ensure((size_t)n_loc_h)) return false;
      if (n_loc_h > 0) {
        k_rep_pack_hub_ew<<<grid_for(n_loc_h), kBlockSize, 0, st>>>(n_loc_h, g.hub_ids.ptr,
                                                                    g.hub_w.ptr, d_loc_hw.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!rep_gather_i64(d_loc_hw, d_all_hw)) return false;
      if (active_rep && d_all_hw.len > 0) {
        int64_t nu = 0;
        if (!cub_sort_unique_u64(st, (int64_t)d_all_hw.len,
                                 reinterpret_cast<const uint64_t*>(d_all_hw.ptr), &d_uniq_hw,
                                 &nu)) {
          return false;
        }
        n_uniq_hw = (int)nu;
      }
      if (active_rep && cudaStreamSynchronize(st) != cudaSuccess) return false;
    }

    if (active_rep && d_all_hkeys.len > 0) {
      ScratchBuf<uint64_t> d_uniq_h;
      int64_t n_uniq_h = 0;
      if (!cub_sort_unique_u64(st, (int64_t)d_all_hkeys.len,
                               reinterpret_cast<const uint64_t*>(d_all_hkeys.ptr), &d_uniq_h,
                               &n_uniq_h, /*trim_invalid=*/true)) {
        return false;
      }
      d_all_hkeys.reset();
      if (n_uniq_h > 0) {
        if (!extract_hub_runs_from_keys(st, n_uniq_h, d_uniq_h.ptr, &d_h_ids, &d_h_ptr, &d_h_data)) {
          return false;
        }
        n_hub_nets = (int)d_h_ids.len;
        if (!g.unit_net_w && n_hub_nets > 0) {
          if (!d_h_w.ensure((size_t)n_hub_nets)) return false;
          k_rep_lookup_hub_w<<<grid_for(n_hub_nets), kBlockSize, 0, st>>>(
              n_hub_nets, n_uniq_hw, d_h_ids.ptr, d_uniq_hw.ptr, d_h_w.ptr);
          if (cudaGetLastError() != cudaSuccess) return false;
        }
      }
    }
  }

  if (!active_rep) {
    *out = DeviceDistGraph{};
    return true;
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
    size_t o_pins = d_all_odata.len;
    size_t tot_hub_pins = d_h_data.len;
    if (!rep.owned_ids.ensure((size_t)tot_nets) || !rep.owned_ptr.ensure((size_t)tot_nets + 1) ||
        !rep.owned_data.ensure(o_pins + tot_hub_pins)) {
      return false;
    }
    if (n_owned_all > 0) {
      DevBuf<int64_t> d_o_ptr;
      int64_t chk = 0;
      if (!build_csr_ptr_from_i32(st, d_all_olen.ptr, n_owned_all, &d_o_ptr, &chk) ||
          cudaMemcpyAsync(rep.owned_ids.ptr, d_all_oids.ptr, (size_t)n_owned_all * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          cudaMemcpyAsync(rep.owned_ptr.ptr, d_o_ptr.ptr,
                          (size_t)(n_owned_all + 1) * sizeof(int64_t), cudaMemcpyDeviceToDevice,
                          st) != cudaSuccess) {
        return false;
      }
    } else if (cudaMemsetAsync(rep.owned_ptr.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
      return false;
    }
    if (cudaMemcpyAsync(rep.owned_ids.ptr + n_owned_all, d_h_ids.ptr,
                        (size_t)n_hub_nets * sizeof(int), cudaMemcpyDeviceToDevice,
                        st) != cudaSuccess ||
        !shift_i64_arr(st, n_hub_nets, (int64_t)o_pins, d_h_ptr.ptr + 1,
                       rep.owned_ptr.ptr + n_owned_all + 1)) {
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
    if (o_pins > 0 && cudaMemcpyAsync(rep.owned_data.ptr, d_all_odata.ptr, o_pins * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
      return false;
    }
    if (tot_hub_pins > 0 && cudaMemcpyAsync(rep.owned_data.ptr + o_pins, d_h_data.ptr,
                                            tot_hub_pins * sizeof(int), cudaMemcpyDeviceToDevice,
                                            st) != cudaSuccess) {
      return false;
    }
  }

  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  if (!device_build_incidence(self_dc, &rep)) return false;
  if (cudaStreamSynchronize(self_dc.stream) != cudaSuccess) return false;

  *out = std::move(rep);
  return true;
}

}  // namespace gpu

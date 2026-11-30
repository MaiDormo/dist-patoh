#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

__global__ void k_sum_all_vw(int loc, int v_lo, const int* __restrict__ vw,
                             unsigned long long* __restrict__ out_sum) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int w = vw[v_lo + li];
  atomicAdd(out_sum, (unsigned long long)(uint32_t)(w > 1 ? w : 1));
}

__global__ void k_compose_map(int n, int mid_n, const int* __restrict__ next_map,
                              int* __restrict__ prev_up) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n) {
    int m = prev_up[v];
    if (m >= 0 && m < mid_n) prev_up[v] = next_map[m];
  }
}

__global__ void k_project_part(int fine_n, int coarse_n, const int* __restrict__ up,
                               const int* __restrict__ coarse_part, int* __restrict__ fine_part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < fine_n) {
    int c = up[v];
    fine_part[v] = (c >= 0 && c < coarse_n) ? coarse_part[c] : 0;
  }
}

__global__ void k_count_side_loc(int loc, int v_lo, int keep_side, const int* __restrict__ part,
                                 int* __restrict__ side_flag) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) side_flag[li] = (part[v_lo + li] == keep_side) ? 1 : 0;
}

__global__ void k_fill_side_loc_map(int loc, int v_lo, int sub_base,
                                    const int* __restrict__ side_flag,
                                    const int64_t* __restrict__ slot_ptr,
                                    const int* __restrict__ vw, int* __restrict__ loc_map,
                                    int* __restrict__ loc_vw_sub) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  if (side_flag[li]) {
    int slot = (int)slot_ptr[li];
    loc_map[li] = sub_base + slot;
    int w = vw[v_lo + li];
    loc_vw_sub[slot] = (w > 1) ? w : 1;
  } else {
    loc_map[li] = -1;
  }
}

__global__ void k_scatter_sub_labels(int n, int keep_side, int shift, int sub_n,
                                     const int* __restrict__ bisected_part,
                                     const int* __restrict__ side_map,
                                     const int* __restrict__ sub_part, int* __restrict__ out_part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n || bisected_part[v] != keep_side) return;
  int sv = side_map[v];
  if (sv >= 0 && sv < sub_n) out_part[v] = shift + sub_part[sv];
}

__global__ void k_assign_side_const(int n, int keep_side, int label,
                                    const int* __restrict__ bisected_part,
                                    int* __restrict__ out_part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n && bisected_part[v] == keep_side) out_part[v] = label;
}

__global__ void k_add_shift_part(int n, int shift, int* __restrict__ part) {
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < n) part[v] += shift;
}

// ---------- K-way metric evaluation kernels ----------

__global__ void k_sum_kway_weights(int loc, int v_lo, int k, const int* __restrict__ vw,
                                   const int* __restrict__ part,
                                   unsigned long long* __restrict__ kw) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li >= loc) return;
  int v = v_lo + li;
  int p = part[v];
  if (p < 0 || p >= k) p = 0;
  int w = vw[v];
  atomicAdd(&kw[p], (unsigned long long)(uint32_t)(w > 1 ? w : 1));
}

__global__ void k_kway_owned_masks(int64_t tot_pins, int n_owned, int n, int k, int W,
                                   const int64_t* __restrict__ owned_ptr,
                                   const int* __restrict__ owned_data, const int* __restrict__ part,
                                   unsigned long long* __restrict__ masks) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int i = dev_upper_bound_seg(owned_ptr, n_owned, p);
  int v = owned_data[p];
  if (v < 0 || v >= n) return;
  int pr = part[v];
  if (pr < 0 || pr >= k) return;
  atomicOr(&masks[(size_t)i * (size_t)W + (size_t)(pr >> 6)], 1ULL << (pr & 63));
}

__global__ void k_kway_sum_owned(int n_owned, int nnets, int W, bool unit_net_w,
                                 const int* __restrict__ net_w, const int* __restrict__ owned_ids,
                                 const unsigned long long* __restrict__ masks,
                                 unsigned long long* __restrict__ out_cut,
                                 unsigned long long* __restrict__ out_km1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int parts = 0;
  for (int w = 0; w < W; ++w) parts += __popcll(masks[(size_t)i * (size_t)W + (size_t)w]);
  if (parts <= 1) return;
  int e = owned_ids[i];
  int wt = (unit_net_w || !net_w || e < 0 || e >= nnets) ? 1 : net_w[e];
  if (wt < 1) wt = 1;
  atomicAdd(out_cut, (unsigned long long)(uint32_t)wt);
  atomicAdd(out_km1, (unsigned long long)wt * (unsigned long long)(parts - 1));
}

__global__ void k_kway_hub_counts(int64_t tot_pins, int n_hubs, int nnets, int n, int k,
                                  const int* __restrict__ hub_ids,
                                  const int64_t* __restrict__ hub_ptr,
                                  const int* __restrict__ hub_data,
                                  const int64_t* __restrict__ sh_slot_ptr,
                                  const int* __restrict__ part, int* __restrict__ sh_part_cnt) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= tot_pins) return;
  int hi = dev_upper_bound_seg(hub_ptr, n_hubs, p);
  int e = hub_ids[hi];
  int v = hub_data[p];
  if (e < 0 || e >= nnets || v < 0 || v >= n) return;
  int pr = part[v];
  if (pr < 0 || pr >= k) return;
  int si = (int)sh_slot_ptr[e];
  atomicAdd(&sh_part_cnt[(size_t)si * (size_t)k + (size_t)pr], 1);
}

__global__ void k_kway_sum_hubs(int S, int rank, int k, bool unit_net_w,
                                const int* __restrict__ net_w, const int* __restrict__ net_owner,
                                const int* __restrict__ sh_ids, const int* __restrict__ sh_part_cnt,
                                unsigned long long* __restrict__ out_cut,
                                unsigned long long* __restrict__ out_km1) {
  int si = blockIdx.x * blockDim.x + threadIdx.x;
  if (si >= S) return;
  int e = sh_ids[si];
  if (net_owner[e] != rank) return;
  int parts = 0;
  for (int pr = 0; pr < k; ++pr) {
    if (sh_part_cnt[(size_t)si * (size_t)k + (size_t)pr] > 0) ++parts;
  }
  if (parts <= 1) return;
  int wt = (unit_net_w || !net_w) ? 1 : net_w[e];
  if (wt < 1) wt = 1;
  atomicAdd(out_cut, (unsigned long long)(uint32_t)wt);
  atomicAdd(out_km1, (unsigned long long)wt * (unsigned long long)(parts - 1));
}

bool compute_total_vertex_weight(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g,
                                 int64_t* tot_out) {
  cudaStream_t st = dc.stream;
  int vr[2] = {0, 0};
  if (g.v0.len >= (size_t)dc.rank + 2) {
    if (cudaMemcpyAsync(vr, g.v0.ptr + dc.rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int loc = std::max(0, vr[1] - vr[0]);
  gpu::DevBuf<int64_t> d_sum;
  if (!d_sum.ensure(1) || cudaMemsetAsync(d_sum.ptr, 0, sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_all_vw<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, vr[0], g.vw.ptr, reinterpret_cast<unsigned long long*>(d_sum.ptr));
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_sum(dc, d_sum)) return false;
  return cudaMemcpyAsync(tot_out, d_sum.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) ==
             cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
}

bool extract_side_subgraph(const gpu::DeviceComm& dc, const gpu::DeviceDistGraph& g, int keep_side,
                           bool fanout, bool dedup, bool majority_owner, gpu::DevBuf<int>* d_map,
                           gpu::DeviceDistGraph* out_sub) {
  cudaStream_t st = dc.stream;
  int vr[2] = {0, 0};
  if (g.v0.len >= (size_t)dc.rank + 2) {
    if (cudaMemcpyAsync(vr, g.v0.ptr + dc.rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int v_lo = vr[0];
  int loc = std::max(0, vr[1] - v_lo);

  ScratchBuf<int> d_flag;
  ScratchBuf<int64_t> d_slot_ptr;
  int64_t loc_keep64 = 0;
  if (loc > 0) {
    if (!d_flag.ensure((size_t)loc, st)) return false;
    k_count_side_loc<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, keep_side, g.part.ptr,
                                                           d_flag.ptr);
    if (cudaGetLastError() != cudaSuccess ||
        !build_csr_ptr_from_i32(st, d_flag.ptr, loc, &d_slot_ptr, &loc_keep64)) {
      return false;
    }
  }
  int loc_keep = (int)loc_keep64;
  std::vector<int> cnts((size_t)dc.nranks, loc_keep);
  if (dc.nranks > 1 &&
      MPI_Allgather(&loc_keep, 1, MPI_INT, cnts.data(), 1, MPI_INT, dc.comm) != MPI_SUCCESS) {
    return false;
  }
  std::vector<int> v0_sub((size_t)dc.nranks + 1, 0);
  for (int r = 0; r < dc.nranks; ++r) v0_sub[(size_t)r + 1] = v0_sub[(size_t)r] + cnts[(size_t)r];
  int n_sub = v0_sub[(size_t)dc.nranks];

  gpu::DevBuf<int> d_loc_map, d_loc_vw, d_v0_sub, d_vw_sub;
  if (!d_loc_map.ensure((size_t)loc) || !d_loc_vw.ensure((size_t)loc_keep)) return false;
  if (loc > 0) {
    k_fill_side_loc_map<<<grid_for(loc), kBlockSize, 0, st>>>(loc, v_lo, v0_sub[(size_t)dc.rank],
                                                              d_flag.ptr, d_slot_ptr.ptr, g.vw.ptr,
                                                              d_loc_map.ptr, d_loc_vw.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  if (!gpu::device_allgatherv(dc, d_loc_map, *d_map) ||
      !gpu::device_allgatherv(dc, d_loc_vw, d_vw_sub) || !d_v0_sub.upload(v0_sub)) {
    return false;
  }
  if (n_sub <= 0) {
    out_sub->n = 0;
    return true;
  }
  if (!gpu::device_remap_graph(dc, g, *d_map, n_sub, d_v0_sub, d_vw_sub, fanout, !dedup, out_sub)) {
    return false;
  }
  if (dedup) {
    if (!gpu::device_dedup_compact_nets(dc, out_sub, majority_owner)) return false;
  }
  return true;
}

bool partition_kway_rec(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g, int k, int shift,
                        const gpu::VCycleParams& params, double max_leaf_w,
                        gpu::KWayStats* acc_stats) {
  cudaStream_t st = dc.stream;
  if (g->n <= 0) return true;

  int64_t w_cur = 0;
  if (!compute_total_vertex_weight(dc, *g, &w_cur)) return false;
  double mu = (k > 0 && w_cur > 0) ? ((double)w_cur / (double)k) : 1.0;
  double rem_slack = (mu > 0.0) ? std::max(0.0, max_leaf_w / mu - 1.0) : params.eps;

  if (k <= 2) {
    gpu::VCycleParams bp = params;
    bp.eps = std::max(0.0, rem_slack - 0.0005);
    if (g->n < 65536) bp.vcycles = 1;
    gpu::VCycleStats bst;
    if (!gpu::device_bisect_vcycle(dc, g, bp, &bst)) return false;
    if (acc_stats) {
      acc_stats->ms_coarsen += bst.ms_coarsen;
      acc_stats->ms_init += bst.ms_init;
      acc_stats->ms_refine += bst.ms_refine;
      acc_stats->peak_device_bytes = std::max(acc_stats->peak_device_bytes, bst.peak_device_bytes);
      if (acc_stats->coarse_n == 0 || bst.coarse_n < acc_stats->coarse_n) {
        acc_stats->coarse_n = bst.coarse_n;
      }
    }
    if (shift != 0) {
      k_add_shift_part<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, shift, g->part.ptr);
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
  if (!gpu::device_bisect_vcycle(dc, g, bp, &bst)) return false;
  if (acc_stats) {
    acc_stats->ms_coarsen += bst.ms_coarsen;
    acc_stats->ms_init += bst.ms_init;
    acc_stats->ms_refine += bst.ms_refine;
    acc_stats->peak_device_bytes = std::max(acc_stats->peak_device_bytes, bst.peak_device_bytes);
    if (acc_stats->coarse_n == 0 || bst.coarse_n < acc_stats->coarse_n) {
      acc_stats->coarse_n = bst.coarse_n;
    }
  }

  gpu::DevBuf<int> d_bi_part, d_out_part;
  if (!d_bi_part.ensure((size_t)g->n) || !d_out_part.ensure((size_t)g->n) ||
      cudaMemcpyAsync(d_bi_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

  int kl = k / 2;
  int kr = k - kl;

  // Left half (part == 0 -> [shift .. shift + kl - 1])
  if (kl == 1) {
    k_assign_side_const<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 0, shift, d_bi_part.ptr,
                                                               d_out_part.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    gpu::DevBuf<int> d_lmap;
    gpu::DeviceDistGraph g_left;
    if (!extract_side_subgraph(dc, *g, 0, params.fanout, params.dedup, params.majority_owner,
                               &d_lmap, &g_left)) {
      return false;
    }
    if (g_left.n > 0) {
      gpu::VCycleParams lp = params;
      lp.seed += (uint64_t)shift + 1ULL;
      if (!partition_kway_rec(dc, &g_left, kl, 0, lp, max_leaf_w, acc_stats)) return false;
      k_scatter_sub_labels<<<grid_for(g->n), kBlockSize, 0, st>>>(
          g->n, 0, shift, g_left.n, d_bi_part.ptr, d_lmap.ptr, g_left.part.ptr, d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }

  // Ensure g->part still holds d_bi_part before extracting right half
  if (cudaMemcpyAsync(g->part.ptr, d_bi_part.ptr, (size_t)g->n * sizeof(int),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
    return false;
  }

  // Right half (part == 1 -> [shift + kl .. shift + k - 1])
  if (kr == 1) {
    k_assign_side_const<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 1, shift + kl, d_bi_part.ptr,
                                                               d_out_part.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
  } else {
    gpu::DevBuf<int> d_rmap;
    gpu::DeviceDistGraph g_right;
    if (!extract_side_subgraph(dc, *g, 1, params.fanout, params.dedup, params.majority_owner,
                               &d_rmap, &g_right)) {
      return false;
    }
    if (g_right.n > 0) {
      gpu::VCycleParams rp = params;
      rp.seed += (uint64_t)shift + 1000003ULL;
      if (!partition_kway_rec(dc, &g_right, kr, 0, rp, max_leaf_w, acc_stats)) return false;
      k_scatter_sub_labels<<<grid_for(g->n), kBlockSize, 0, st>>>(g->n, 1, shift + kl, g_right.n,
                                                                  d_bi_part.ptr, d_rmap.ptr,
                                                                  g_right.part.ptr, d_out_part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
  }
  if (cudaStreamSynchronize(st) != cudaSuccess) return false;
  g->part = std::move(d_out_part);
  return true;
}

bool run_single_vcycle(const gpu::DeviceComm& dc, gpu::DeviceDistGraph* g,
                       const gpu::VCycleParams& params, int64_t tot_w, int glob_cap,
                       bool locked_part, uint64_t vc_seed, gpu::VCycleStats* out) {
  cudaStream_t st = dc.stream;

  struct Frame {
    gpu::DeviceDistGraph g;
    gpu::DevBuf<int> up;
  };
  std::vector<Frame> stack;
  stack.push_back(Frame{std::move(*g), {}});

  int64_t live_bytes = stack.back().g.device_bytes();
  int64_t peak_bytes = live_bytes;
  double ms_coarsen = 0.0, ms_init = 0.0, ms_refine = 0.0;
  std::vector<gpu::LevelStat> lstats;

  // Optional GPU modularity-weighted community guidance for V-cycle 1 fine levels
  if (!locked_part && params.community_coarsen && stack.back().g.n >= 4096 &&
      stack.back().g.comm_id.len == 0) {
    auto tcom0 = std::chrono::steady_clock::now();
    if (!gpu::device_detect_communities(dc, &stack.back().g, 8, vc_seed)) return false;
    ms_coarsen += ms_since(tcom0);
  }

  // --- Phase 1: GPU-Resident Coarsening Hierarchy ---
  int levels = 0;
  int stall_levels = 0;
  while (stack.back().g.n > std::max(2, params.fold_at) && levels < params.max_levels) {
    int prev_n = stack.back().g.n;
    int denom = std::max(prev_n / 2, std::max(1, params.fold_at));
    int lvl_cap = (int)std::max<int64_t>(8, (int64_t)(2.5 * (double)tot_w / (double)denom));
    lvl_cap = std::min(glob_cap, lvl_cap);
    gpu::CoarsenParams cp;
    cp.c_max = std::max(2, lvl_cap);
    cp.seed = vc_seed;
    cp.fanout = params.fanout;
    cp.dedup = params.dedup;
    cp.majority_owner = params.majority_owner;
    cp.star_absorb = true;
    cp.pass_seed = levels;

    auto tc0 = std::chrono::steady_clock::now();
    gpu::CoarsenOutput cout;
    if (!gpu::device_coarsen_once(dc, stack.back().g, cp, &cout)) return false;
    double c_ms = ms_since(tc0);
    ms_coarsen += c_ms;
    if (!cout.shrunk || cout.ncoarse <= 0) {
      // If community constraints caused early stall in V-cycle 1, drop them and continue coarsening
      if (!locked_part && stack.back().g.comm_id.len > 0) {
        stack.back().g.comm_id.reset();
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
      if (dc.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, b2, 2, MPI_LONG_LONG, MPI_MAX, dc.comm);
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
      k_compose_map<<<grid_for((int64_t)prev_up.len), kBlockSize, 0, st>>>(
          (int)prev_up.len, (int)cout.coarse_of.len, cout.coarse_of.ptr, prev_up.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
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
    ls.level = levels;
    ls.n_in = prev_n;
    ls.n_out = stack.back().g.n;
    ls.nnets_out = stack.back().g.nnets;
    ls.ms_coarsen = c_ms;
    ls.dev_bytes = stack.back().g.device_bytes();
    lstats.push_back(ls);

    ++levels;
    // Relax community constraints after early fine levels so coarse graphs shrink freely
    if (!locked_part && stack.back().g.comm_id.len > 0 &&
        (levels >= 3 || (double)stack.back().g.n > (double)prev_n * 0.85)) {
      stack.back().g.comm_id.reset();
    }

    if (stack.back().g.n <= 1024 && stack.back().g.nnets > 3000000) break;

    double shrink_thresh = (levels >= 4) ? (1.0 - params.min_shrink_pct) : 0.98;
    if ((double)stack.back().g.n > (double)prev_n * shrink_thresh) {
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
  rp.bins = params.bins;
  rp.rounds = params.refine_rounds;
  rp.patience = params.refine_patience;
  rp.seed = vc_seed;
  rp.pfanout = params.pfanout;

  auto ti0 = std::chrono::steady_clock::now();
  if (locked_part && stack.back().g.comm_id.len == (size_t)stack.back().g.n) {
    if (!stack.back().g.part.ensure((size_t)stack.back().g.n) ||
        cudaMemcpyAsync(stack.back().g.part.ptr, stack.back().g.comm_id.ptr,
                        (size_t)stack.back().g.n * sizeof(int), cudaMemcpyDeviceToDevice,
                        st) != cudaSuccess) {
      return false;
    }
    stack.back().g.comm_id.reset();
    gpu::RefineParams crp = rp;
    if (stack.back().g.nnets > 1000000) crp.rounds = std::min(crp.rounds, 4);
    if (!gpu::device_jet_refine(dc, &stack.back().g, crp)) return false;
    ms_refine += ms_since(ti0);
  } else {
    stack.back().g.comm_id.reset();
    if (!gpu::device_init_bisect(dc, &stack.back().g, rp, params.init_seeds)) return false;
    ms_init = ms_since(ti0);
  }

  // --- Phase 3: GPU-Resident Uncoarsening & Jet Refinement ---
  for (int l = (int)stack.size() - 2; l >= 0; --l) {
    auto tr0 = std::chrono::steady_clock::now();
    gpu::DeviceDistGraph& fine = stack[(size_t)l].g;
    const gpu::DeviceDistGraph& coarse = stack[(size_t)l + 1].g;
    if (!fine.part.ensure((size_t)fine.n)) return false;
    k_project_part<<<grid_for(fine.n), kBlockSize, 0, st>>>(
        fine.n, coarse.n, stack[(size_t)l].up.ptr, coarse.part.ptr, fine.part.ptr);
    if (cudaGetLastError() != cudaSuccess) return false;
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
    if (!gpu::device_jet_refine(dc, &fine, lrp)) return false;
    ms_refine += ms_since(tr0);
  }

  *g = std::move(stack[0].g);
  g->comm_id.reset();
  auto tr_fin = std::chrono::steady_clock::now();
  if (!gpu::device_rebalance(dc, g, rp) || !gpu::device_refresh_ghosts(dc, g, params.bins)) {
    return false;
  }
  ms_refine += ms_since(tr_fin);

  out->levels = levels;
  out->kept_frames = kept_frames;
  out->coarse_n = coarse_n;
  out->ms_coarsen = ms_coarsen;
  out->ms_init = ms_init;
  out->ms_refine = ms_refine;
  out->peak_device_bytes = peak_bytes;
  out->level_stats = std::move(lstats);
  return true;
}

}  // namespace

namespace gpu {

bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats) {
  if (!g) return false;
  auto t_all0 = std::chrono::steady_clock::now();
  cudaStream_t st = dc.stream;

  if (g->n <= 0) {
    if (stats) *stats = VCycleStats{};
    return true;
  }
  if (g->n_orig <= 0) g->n_orig = g->n;

  int64_t tot_w = 0;
  if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;
  int glob_cap = (int)std::max<int64_t>(
      2, std::min<int64_t>(tot_w / std::max(1, std::max(params.fold_at, params.c_max_div)),
                           (int64_t)(params.c_max_frac * (double)tot_w)));
  if (glob_cap < 2) glob_cap = 2;

  int n_vc = std::max(1, params.vcycles);
  VCycleStats acc{};
  int64_t best_w0 = 0, best_w1 = 0, best_cut = 0;
  bool best_bal = false;
  DevBuf<int> d_best_part;

  for (int vc = 0; vc < n_vc; ++vc) {
    bool locked = (vc > 0);
    if (locked) {
      if (!g->comm_id.ensure((size_t)g->n) ||
          cudaMemcpyAsync(g->comm_id.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
      }
    }
    VCycleStats st_vc{};
    uint64_t vc_seed = params.seed ^ ((uint64_t)vc * 0x9e3779b97f4a7c15ull);
    if (!run_single_vcycle(dc, g, params, tot_w, glob_cap, locked, vc_seed, &st_vc)) return false;

    int64_t w0 = 0, w1 = 0, cut = 0;
    if (!device_part_weights(dc, *g, &w0, &w1) || !device_cut_connectivity(dc, *g, &cut)) {
      return false;
    }
    double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
    bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

    acc.ms_coarsen += st_vc.ms_coarsen;
    acc.ms_init += st_vc.ms_init;
    acc.ms_refine += st_vc.ms_refine;
    acc.peak_device_bytes = std::max(acc.peak_device_bytes, st_vc.peak_device_bytes);
    if (vc == 0) {
      acc.levels = st_vc.levels;
      acc.kept_frames = st_vc.kept_frames;
      acc.coarse_n = st_vc.coarse_n;
      acc.level_stats = std::move(st_vc.level_stats);
    }

    if (vc == 0 || (bal && !best_bal) || (bal == best_bal && cut < best_cut)) {
      best_bal = bal;
      best_cut = cut;
      best_w0 = w0;
      best_w1 = w1;
      if (n_vc > 1) {
        if (!d_best_part.ensure((size_t)g->n) ||
            cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)g->n * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      }
    } else {
      // Restore monotonic best partition and stop extra V-cycles if stalled
      if (cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
          !device_refresh_ghosts(dc, g, params.bins)) {
        return false;
      }
      break;
    }
  }

  int64_t glob_peak = acc.peak_device_bytes;
  if (dc.nranks > 1)
    MPI_Allreduce(&acc.peak_device_bytes, &glob_peak, 1, MPI_LONG_LONG, MPI_MAX, dc.comm);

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
    stats->ms_total = ms_since(t_all0);
    stats->peak_device_bytes = glob_peak;
    stats->level_stats = std::move(acc.level_stats);
  }
  return true;
}

bool device_kway_metrics(const DeviceComm& dc, const DeviceDistGraph& g, int k, int64_t* cut_out,
                         int64_t* km1_out, double* imb_out, bool* bal_out, double eps) {
  cudaStream_t st = dc.stream;
  int vr[2] = {0, 0};
  if (g.v0.len >= (size_t)dc.rank + 2) {
    if (cudaMemcpyAsync(vr, g.v0.ptr + dc.rank, 2 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
  }
  int loc = std::max(0, vr[1] - vr[0]);

  DevBuf<int64_t> d_kw, d_cut_km1;
  if (!d_kw.ensure((size_t)k) || !d_cut_km1.ensure(2) ||
      cudaMemsetAsync(d_kw.ptr, 0, (size_t)k * sizeof(int64_t), st) != cudaSuccess ||
      cudaMemsetAsync(d_cut_km1.ptr, 0, 2 * sizeof(int64_t), st) != cudaSuccess) {
    return false;
  }
  if (loc > 0) {
    k_sum_kway_weights<<<grid_for(loc), kBlockSize, 0, st>>>(
        loc, vr[0], k, g.vw.ptr, g.part.ptr, reinterpret_cast<unsigned long long*>(d_kw.ptr));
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
        tot_owned, n_owned, g.n, k, W, g.owned_ptr.ptr, g.owned_data.ptr, g.part.ptr,
        reinterpret_cast<unsigned long long*>(d_masks.ptr));
    k_kway_sum_owned<<<grid_for(n_owned), kBlockSize, 0, st>>>(
        n_owned, g.nnets, W, g.unit_net_w, g.net_w.ptr, g.owned_ids.ptr,
        reinterpret_cast<unsigned long long*>(d_masks.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
        reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
    if (cudaGetLastError() != cudaSuccess) return false;
  }

  if (g.nnets > 0) {
    int S = 0;
    ScratchBuf<int64_t> d_sh_slot_ptr;
    ScratchBuf<int> d_sh_ids;
    if (!build_sharded_net_slots(st, g.nnets, g.net_size_sharded.ptr, &S, &d_sh_slot_ptr,
                                 &d_sh_ids)) {
      return false;
    }
    if (S > 0) {
      DevBuf<int> d_sh_cnt;
      if (!d_sh_cnt.ensure((size_t)S * (size_t)k) ||
          cudaMemsetAsync(d_sh_cnt.ptr, 0, (size_t)S * (size_t)k * sizeof(int), st) !=
              cudaSuccess) {
        return false;
      }
      int n_hubs = (int)g.hub_ids.len;
      int64_t tot_hp = (int64_t)g.hub_data.len;
      if (n_hubs > 0 && tot_hp > 0 && g.n > 0) {
        k_kway_hub_counts<<<grid_for(tot_hp), kBlockSize, 0, st>>>(
            tot_hp, n_hubs, g.nnets, g.n, k, g.hub_ids.ptr, g.hub_ptr.ptr, g.hub_data.ptr,
            d_sh_slot_ptr.ptr, g.part.ptr, d_sh_cnt.ptr);
        if (cudaGetLastError() != cudaSuccess) return false;
      }
      if (!device_allreduce_sum(dc, d_sh_cnt)) return false;
      k_kway_sum_hubs<<<grid_for(S), kBlockSize, 0, st>>>(
          S, dc.rank, k, g.unit_net_w, g.net_w.ptr, g.net_owner.ptr, d_sh_ids.ptr, d_sh_cnt.ptr,
          reinterpret_cast<unsigned long long*>(d_cut_km1.ptr),
          reinterpret_cast<unsigned long long*>(d_cut_km1.ptr + 1));
      if (cudaGetLastError() != cudaSuccess) return false;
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
  auto t0 = std::chrono::steady_clock::now();

  KWayStats ks;
  ks.k = k;

  if (k == 2) {
    VCycleStats vst;
    if (!device_bisect_vcycle(dc, g, params, &vst)) return false;
    ks.coarse_n = vst.coarse_n;
    ks.ms_coarsen = vst.ms_coarsen;
    ks.ms_init = vst.ms_init;
    ks.ms_refine = vst.ms_refine;
    ks.peak_device_bytes = vst.peak_device_bytes;
  } else {
    int64_t tot_w = 0;
    if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;
    double max_leaf_w = (1.0 + params.eps) * ((double)tot_w / (double)k);
    if (!partition_kway_rec(dc, g, k, 0, params, max_leaf_w, &ks)) return false;
  }

  if (!device_kway_metrics(dc, *g, k, &ks.cut, &ks.km1, &ks.imb, &ks.balanced, params.eps)) {
    return false;
  }
  ks.ms_total = ms_since(t0);
  if (stats) *stats = ks;
  return true;
}

}  // namespace gpu

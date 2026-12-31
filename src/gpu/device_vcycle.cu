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
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle.hpp"
#include "gpu/device_vcycle_internal.cuh"

namespace {

using namespace gpu::detail;
using namespace gpu::vcycle_internal;

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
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

__global__ void k_add_shift_part(int loc, int shift, int* __restrict__ part_loc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) part_loc[li] += shift;
}

__global__ void k_flip_binary_part(int loc, int* __restrict__ part_loc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) part_loc[li] = 1 - part_loc[li];
}

__global__ void k_fill_mod_part(int loc, int v_lo, int k, int shift, int* __restrict__ part_loc) {
  int li = blockIdx.x * blockDim.x + threadIdx.x;
  if (li < loc) part_loc[li] = shift + ((k > 1) ? ((v_lo + li) % k) : 0);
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

  int kl = k / 2;
  int kr = k - kl;
  if (kl < kr) {
    int64_t bw0 = 0, bw1 = 0;
    if (!gpu::device_part_weights(sdc, *g, &bw0, &bw1)) return false;
    if (bw0 > bw1 && loc > 0) {
      k_flip_binary_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      g->has_ghosts = false;
      g->ghost_bins = 0;
    }
  }

  gpu::DevBuf<int> d_bi_part(sdc), d_out_part;
  if (!d_bi_part.ensure((size_t)loc) || !d_out_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_bi_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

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

// Level-synchronous parallel coarsest k-way initialization across P replicated ranks.
// Splits the top L = floor(log2(min(P, k/2))) recursion levels breadth-first so each
// group of ranks races seeds on its assigned subgraph, then solves the 2^L leaf subtrees
// in parallel and merges labels via a single O(N) MPI_Allreduce (<= 16 KiB).
bool coarsest_kway_init_parallel_rep(const gpu::DeviceComm& dc, const gpu::DeviceComm& sdc,
                                     gpu::DeviceDistGraph* target_g, int k,
                                     const gpu::RefineParams& rp, int init_seeds,
                                     double max_leaf_w) {
  int P = dc.nranks;
  int N = target_g->n;
  int L = 0;
  while ((1 << (L + 1)) <= P && k >= 2 * (1 << (L + 1))) ++L;
  if (L <= 0 || N <= k) {
    gpu::RefineParams rp_r = rp;
    rp_r.seed = rp.seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL);
    return coarsest_kway_init_rec(sdc, &sdc, target_g, k, 0, rp_r, init_seeds, max_leaf_w);
  }

  cudaStream_t st = sdc.stream;
  gpu::DeviceDistGraph cur_owned;
  gpu::DeviceDistGraph* cur_g = target_g;
  std::vector<int> cur_orig_v((size_t)N);
  for (int i = 0; i < N; ++i) cur_orig_v[(size_t)i] = i;

  int cur_k = k;
  int cur_shift = 0;
  int grp_lo = 0, grp_hi = P;

  for (int d = 0; d < L; ++d) {
    int cur_n = cur_g->n;
    int kl = cur_k / 2;
    int kr = cur_k - kl;
    int64_t loc_key[3] = {1LL, std::numeric_limits<int64_t>::max(),
                          std::numeric_limits<int64_t>::max()};
    bool step_ok = true;
    if (cur_n > 0) {
      int64_t w_cur = 0;
      if (!compute_total_vertex_weight(sdc, *cur_g, &w_cur)) {
        step_ok = false;
      } else {
        double mu = (w_cur > 0) ? ((double)w_cur / (double)cur_k) : 1.0;
        double rem_slack = (mu > 0.0) ? std::max(0.0, max_leaf_w / mu - 1.0) : rp.eps;
        double d_rem = std::max(1.0, std::ceil(std::log2((double)cur_k)));
        double split_eps =
            std::max(0.0005, (std::pow(1.0 + rem_slack, 1.0 / d_rem) - 1.0) * 0.85);
        gpu::RefineParams bp = rp;
        bp.eps = split_eps;
        bp.seed = rp.seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL) ^
                  ((uint64_t)(cur_shift + 1) * 0xbf58476d1ce4e5b9ULL);
        int64_t bw0 = 0, bw1 = 0, bcut = 0;
        if (!gpu::device_init_bisect(sdc, cur_g, bp, init_seeds)) {
          step_ok = false;
        } else if (!gpu::device_part_weights(sdc, *cur_g, &bw0, &bw1) ||
                   !gpu::device_cut_connectivity(sdc, *cur_g, &bcut)) {
          step_ok = false;
        } else {
          if (kl < kr && bw0 > bw1) {
            k_flip_binary_part<<<grid_for(cur_n), kBlockSize, 0, st>>>(cur_n, cur_g->part.ptr);
            if (cudaGetLastError() != cudaSuccess) step_ok = false;
            std::swap(bw0, bw1);
            cur_g->has_ghosts = false;
            cur_g->ghost_bins = 0;
          }
          double cap = (1.0 + split_eps) * (double)(bw0 + bw1) / 2.0;
          bool bal = ((double)bw0 <= cap + 1e-6 && (double)bw1 <= cap + 1e-6);
          loc_key[0] = bal ? 0LL : 1LL;
          loc_key[1] = bcut;
          loc_key[2] = std::abs(bw0 - bw1);
        }
      }
    } else {
      loc_key[0] = 0LL;
      loc_key[1] = 0LL;
      loc_key[2] = 0LL;
    }
    if (!gpu::all_ranks_ok(dc, step_ok)) return false;

    std::vector<int64_t> all_keys((size_t)P * 3, 0);
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allgather(loc_key, 3, MPI_LONG_LONG, all_keys.data(), 3, MPI_LONG_LONG, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
    }
    int best_r = grp_lo;
    for (int r = grp_lo + 1; r < grp_hi; ++r) {
      const int64_t* a = &all_keys[(size_t)r * 3];
      const int64_t* b = &all_keys[(size_t)best_r * 3];
      if (a[0] < b[0] || (a[0] == b[0] && (a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])))) {
        best_r = r;
      }
    }

    std::vector<int> bi_glob((size_t)N, 0);
    if (dc.rank == best_r && cur_n > 0) {
      std::vector<int> h_part((size_t)cur_n, 0);
      if (cudaMemcpyAsync(h_part.data(), cur_g->part.ptr, (size_t)cur_n * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      for (int i = 0; i < cur_n; ++i) bi_glob[(size_t)cur_orig_v[(size_t)i]] = h_part[(size_t)i];
    }
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allreduce(MPI_IN_PLACE, bi_glob.data(), N, MPI_INT, MPI_SUM, dc.comm) !=
          MPI_SUCCESS) {
        return false;
      }
    }

    if (dc.rank != best_r && cur_n > 0) {
      std::vector<int> h_part((size_t)cur_n, 0);
      for (int i = 0; i < cur_n; ++i) h_part[(size_t)i] = bi_glob[(size_t)cur_orig_v[(size_t)i]];
      if (!cur_g->part.ensure((size_t)cur_n) ||
          cudaMemcpyAsync(cur_g->part.ptr, h_part.data(), (size_t)cur_n * sizeof(int),
                          cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
      }
      cur_g->has_ghosts = false;
      cur_g->ghost_bins = 0;
    }

    int mid = grp_lo + (grp_hi - grp_lo) / 2;
    int keep_side = (dc.rank < mid) ? 0 : 1;
    if (keep_side == 0) {
      grp_hi = mid;
      cur_k = kl;
    } else {
      grp_lo = mid;
      cur_k = kr;
      cur_shift += kl;
    }

    gpu::DevBuf<int> d_smap;
    gpu::DeviceDistGraph next_g;
    std::vector<int> next_orig_v;
    if (cur_n > 0) {
      if (!extract_replicated_side_subgraph(sdc, *cur_g, keep_side, &d_smap, &next_g)) {
        return false;
      }
      std::vector<int> h_smap((size_t)cur_n, -1);
      if (cudaMemcpyAsync(h_smap.data(), d_smap.ptr, (size_t)cur_n * sizeof(int),
                          cudaMemcpyDeviceToHost, st) != cudaSuccess ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
      next_orig_v.assign((size_t)next_g.n, 0);
      for (int i = 0; i < cur_n; ++i) {
        int sv = h_smap[(size_t)i];
        if (sv >= 0 && sv < next_g.n) next_orig_v[(size_t)sv] = cur_orig_v[(size_t)i];
      }
    }
    cur_owned = std::move(next_g);
    cur_g = &cur_owned;
    cur_orig_v = std::move(next_orig_v);
  }

  // Leaf phase: all 2^L subtrees solve independently in parallel on their assigned ranks.
  int cur_n = cur_g->n;
  bool leaf_ok = true;
  int64_t leaf_key[3] = {1LL, std::numeric_limits<int64_t>::max(),
                         std::numeric_limits<int64_t>::max()};
  if (cur_n > 0) {
    gpu::RefineParams leaf_rp = rp;
    leaf_rp.seed = rp.seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL) ^
                   ((uint64_t)(cur_shift + 1) * 0x94d049bb133111ebULL);
    if (!coarsest_kway_init_rec(sdc, &sdc, cur_g, cur_k, 0, leaf_rp, init_seeds, max_leaf_w)) {
      leaf_ok = false;
    } else if (grp_hi - grp_lo > 1) {
      int64_t lcut = 0, lkm1 = 0;
      double limb = 0.0;
      bool lbal = false;
      if (!gpu::device_kway_metrics(sdc, *cur_g, cur_k, &lcut, &lkm1, &limb, &lbal, rp.eps)) {
        leaf_ok = false;
      } else {
        leaf_key[0] = lbal ? 0LL : 1LL;
        leaf_key[1] = lkm1;
        leaf_key[2] = (int64_t)(limb * 1e9);
      }
    } else {
      leaf_key[0] = 0LL;
      leaf_key[1] = 0LL;
      leaf_key[2] = 0LL;
    }
  } else {
    leaf_key[0] = 0LL;
    leaf_key[1] = 0LL;
    leaf_key[2] = 0LL;
  }
  if (!gpu::all_ranks_ok(dc, leaf_ok)) return false;

  int best_leaf_r = grp_lo;
  if (P > 1) {
    std::vector<int64_t> all_lkeys((size_t)P * 3, 0);
    {
      gpu::ScopedMpiCtrlProf _mp(dc);
      if (MPI_Allgather(leaf_key, 3, MPI_LONG_LONG, all_lkeys.data(), 3, MPI_LONG_LONG,
                        dc.comm) != MPI_SUCCESS) {
        return false;
      }
    }
    for (int r = grp_lo + 1; r < grp_hi; ++r) {
      const int64_t* a = &all_lkeys[(size_t)r * 3];
      const int64_t* b = &all_lkeys[(size_t)best_leaf_r * 3];
      if (a[0] < b[0] || (a[0] == b[0] && (a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])))) {
        best_leaf_r = r;
      }
    }
  }

  std::vector<int> merged_part((size_t)N, 0);
  if (dc.rank == best_leaf_r && cur_n > 0) {
    std::vector<int> h_lpart((size_t)cur_n, 0);
    if (cudaMemcpyAsync(h_lpart.data(), cur_g->part.ptr, (size_t)cur_n * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return false;
    }
    for (int i = 0; i < cur_n; ++i) {
      merged_part[(size_t)cur_orig_v[(size_t)i]] = cur_shift + h_lpart[(size_t)i];
    }
  }
  {
    gpu::ScopedMpiCtrlProf _mp(dc);
    if (MPI_Allreduce(MPI_IN_PLACE, merged_part.data(), N, MPI_INT, MPI_SUM, dc.comm) !=
        MPI_SUCCESS) {
      return false;
    }
  }
  if (!target_g->part.ensure((size_t)N) ||
      cudaMemcpyAsync(target_g->part.ptr, merged_part.data(), (size_t)N * sizeof(int),
                      cudaMemcpyHostToDevice, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }
  target_g->has_ghosts = false;
  target_g->ghost_bins = 0;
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

  bool solve_ok = true;
  if (!locked_part) {
    if (dc.nranks > 1 && k >= 4 && target_g->hub_ids.len == 0) {
      if (!coarsest_kway_init_parallel_rep(dc, *sdc, target_g, k, rp, init_seeds, max_leaf_w)) {
        solve_ok = false;
      }
    } else if (!coarsest_kway_init_rec(*sdc, sdc, target_g, k, 0, rp_r, init_seeds, max_leaf_w)) {
      solve_ok = false;
    }
  }
  gpu::RefineParams crp = rp_r;
  crp.rounds = std::max(crp.rounds, 12);
  crp.patience = std::max(crp.patience, 4);
  if (solve_ok && (!gpu::device_kway_jet_refine(*sdc, target_g, k, crp) ||
                   !gpu::device_kway_rebalance(*sdc, target_g, k, crp))) {
    solve_ok = false;
  }

  if (dc.nranks <= 1) {
    if (!solve_ok) return false;
    if (replicated_copy) {
      if (cudaStreamSynchronize(sdc->stream) != cudaSuccess || !g->part.ensure((size_t)g->n) ||
          cudaMemcpyAsync(g->part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                          cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
        return false;
      }
    }
    g->has_ghosts = false;
    g->ghost_bins = 0;
    if (shift != 0 && g->n > 0) {
      k_add_shift_part<<<grid_for(g->n), kBlockSize, 0, dc.stream>>>(g->n, shift, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  int64_t cut = 0, km1 = 0;
  double imb = 0.0;
  bool bal = false;
  int eff_tb = (shift == 0 && k > 2 && k <= 64) ? rp.topo_beta : 0;
  if (solve_ok && !gpu::device_kway_metrics(*sdc, *target_g, k, &cut, &km1, &imb, &bal, rp.eps,
                                            eff_tb, rp.topo_node_size)) {
    solve_ok = false;
  }
  if (!gpu::all_ranks_ok(dc, solve_ok)) return false;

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
  bool prep_ok = graph_v_range(dc.stream, *g, dc.rank, &v_lo, nullptr, &loc);
  gpu::DevBuf<int> d_bcast_part(dc);
  if (prep_ok && !d_bcast_part.ensure((size_t)g->n)) prep_ok = false;
  if (prep_ok && dc.rank == best_rank && replicated_copy) {
    if (cudaStreamSynchronize(sdc->stream) != cudaSuccess ||
        cudaMemcpyAsync(d_bcast_part.ptr, target_g->part.ptr, (size_t)g->n * sizeof(int),
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      prep_ok = false;
    }
  }
  if (!gpu::all_ranks_ok(dc, prep_ok)) return false;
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
// params.vcycles is a hard cap. After the first cycle, a balanced improvement
// starts another cycle only when the cut fell by at least 1%. A smaller gain is
// kept and the loop stops. A worse or newly unbalanced cycle is restored.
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

    int64_t prev_obj = best_obj;
    bool prev_bal = best_bal;
    bool take = (vc == 0 || (bal && !best_bal) || (bal == best_bal && obj < best_obj));
    if (take) {
      best_bal = bal;
      best_obj = obj;
      if (n_vc > 1) {
        if (!d_best_part.ensure((size_t)loc) ||
            (loc > 0 && cudaMemcpyAsync(d_best_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
          return false;
        }
      }
      // Already-balanced cycles continue only while the cut falls by at least 1%.
      // A smaller gain is kept. params.vcycles is only the hard cap.
      if (vc > 0 && prev_bal && bal && prev_obj > 0) {
        int64_t drop = prev_obj - obj;
        if (drop * 100 < prev_obj) break;
      }
    } else {
      // Restore monotonic best partition and stop extra V-cycles if stalled
      if ((loc > 0 && cudaMemcpyAsync(g->part.ptr, d_best_part.ptr, (size_t)loc * sizeof(int),
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) ||
          cudaStreamSynchronize(st) != cudaSuccess || !restore_fn()) {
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

bool kway_direct_vcycle_impl(const gpu::DeviceComm& dc, const gpu::DeviceComm* self_dc,
                             gpu::DeviceDistGraph* g, int k, const gpu::VCycleParams& params,
                             gpu::KWayStats* ks);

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

  // Once recursive splitting brings k <= 64, hand off to direct k-way V-cycle so odd k
  // (e.g. k=33 from k=65) gets exact direct k-way balance instead of 50/50 splits on k=3.
  if (k <= 64 && !params.force_recursive) {
    gpu::VCycleParams kp = params;
    kp.eps = std::max(0.0, rem_slack - 0.0005);
    if (g->n < 65536) kp.vcycles = 1;
    gpu::KWayStats sub_ks{};
    if (!kway_direct_vcycle_impl(dc, self_dc, g, k, kp, &sub_ks)) return false;
    if (acc_stats) {
      acc_stats->ms_coarsen += sub_ks.ms_coarsen;
      acc_stats->ms_init += sub_ks.ms_init;
      acc_stats->ms_refine += sub_ks.ms_refine;
      acc_stats->ms_comm_det += sub_ks.ms_comm_det;
      acc_stats->ms_refine_finest += sub_ks.ms_refine_finest;
      acc_stats->ms_final_rebal += sub_ks.ms_final_rebal;
      acc_stats->peak_device_bytes =
          std::max(acc_stats->peak_device_bytes, sub_ks.peak_device_bytes);
    }
    if (shift != 0 && loc > 0) {
      k_add_shift_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, shift, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
  }

  int kl = k / 2;
  int kr = k - kl;

  // Adaptive per-split tolerance preserving global leaf max weight <= max_leaf_w
  double d_rem = std::max(1.0, std::ceil(std::log2((double)k)));
  double split_eps = std::max(0.0005, (std::pow(1.0 + rem_slack, 1.0 / d_rem) - 1.0) * 0.85);
  gpu::VCycleParams bp = params;
  bp.eps = split_eps;
  if (g->n < 65536) bp.vcycles = 1;
  gpu::VCycleStats bst;
  if (!bisect_vcycle_impl(dc, self_dc, g, bp, &bst, depth == 0)) return false;
  if (acc_stats) accum_vcycle_phase_stats(bst, depth == 0 && params.prof, acc_stats);

  // For odd k (kl < kr), ensure the heavier side always goes to kr (more parts).
  if (kl < kr) {
    int64_t bw0 = 0, bw1 = 0;
    if (!gpu::device_part_weights(dc, *g, &bw0, &bw1)) return false;
    if (bw0 > bw1 && loc > 0) {
      k_flip_binary_part<<<grid_for(loc), kBlockSize, 0, st>>>(loc, g->part.ptr);
      if (cudaGetLastError() != cudaSuccess) return false;
      g->has_ghosts = false;
      g->ghost_bins = 0;
    }
  }

  gpu::DevBuf<int> d_bi_part(dc), d_out_part;
  if (!d_bi_part.ensure((size_t)loc) || !d_out_part.ensure((size_t)loc) ||
      (loc > 0 && cudaMemcpyAsync(d_bi_part.ptr, g->part.ptr, (size_t)loc * sizeof(int),
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess)) {
    return false;
  }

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
                                   dc.two_tier_mode, dc.host_comm)) {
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

  auto alloc_bytes = [](const gpu::DeviceDistGraph& dg) {
    return dg.device_bytes() - dg.inc_byte_shadow;
  };
  int64_t live_bytes = stack.back().g.device_bytes();
  int64_t alloc_live_bytes = alloc_bytes(stack.back().g);
  int64_t peak_bytes = alloc_live_bytes;
  int64_t dev_total_bytes = 0;
  {
    size_t f_b = 0, t_b = 0;
    if (cudaMemGetInfo(&f_b, &t_b) == cudaSuccess) dev_total_bytes = (int64_t)t_b;
  }
  int64_t stack_budget_bytes =
      (dev_total_bytes > 0) ? (int64_t)(0.38 * (double)dev_total_bytes) : (16LL << 30);
  if (dc.nranks > 1) {
    gpu::ScopedMpiCtrlProf _mp(dc);
    MPI_Allreduce(MPI_IN_PLACE, &stack_budget_bytes, 1, MPI_LONG_LONG, MPI_MIN, dc.comm);
  }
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
  int pin_stall_levels = 0;
  int64_t prev_pins = locked_part ? compute_global_inc_pins(dc, stack.back().g) : 0;
  bool early_folded = false;
  int early_coarse_n = 0;
  constexpr int kEarlyFoldMaxN = 262144;
  constexpr int kEarlyFoldMaxNets = 1000000;
  constexpr int64_t kEarlyFoldMaxPins = 8000000LL;
  while (stack.back().g.n > fold_target && levels < params.max_levels) {
    if (dc.nranks > 1 && self_dc && k == 2 && levels >= 1 &&
        stack.back().g.n <= kEarlyFoldMaxN && stack.back().g.nnets <= kEarlyFoldMaxNets &&
        gpu::device_can_replicate_coarsest(dc, stack.back().g, kEarlyFoldMaxN,
                                           kEarlyFoldMaxPins)) {
      auto tef0 = std::chrono::steady_clock::now();
      gpu::DeviceDistGraph rep_g;
      {
        gpu::ScopedCommPhase _cp("coarsen");
        gpu::ScopedCommTag _ct("early_fold_rep");
        if (!gpu::device_replicate_graph(dc, stack.back().g, *self_dc, &rep_g)) return false;
      }
      double rep_ms = ms_since(tef0);
      gpu::VCycleParams sub_p = params;
      sub_p.community_coarsen = false;
      sub_p.max_levels = std::max(1, params.max_levels - levels);
      sub_p.init_seeds = std::max(1, (params.init_seeds + dc.nranks - 1) / dc.nranks);
      uint64_t sub_seed = vc_seed ^ ((uint64_t)dc.rank * 0x9e3779b97f4a7c15ULL);
      gpu::VCycleStats sub_st{};
      bool sub_ok = run_single_vcycle(*self_dc, self_dc, &rep_g, k, sub_p, tot_w, glob_cap,
                                      locked_part, sub_seed, vc_idx, &sub_st);
      int64_t loc_key[3] = {1LL, std::numeric_limits<int64_t>::max(),
                            std::numeric_limits<int64_t>::max()};
      if (sub_ok) {
        int64_t w0 = 0, w1 = 0, cut = 0;
        if (!gpu::device_part_weights(*self_dc, rep_g, &w0, &w1) ||
            !gpu::device_cut_connectivity(*self_dc, rep_g, &cut)) {
          sub_ok = false;
        } else {
          double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
          bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);
          loc_key[0] = bal ? 0LL : 1LL;
          loc_key[1] = cut;
          loc_key[2] = std::abs(w0 - w1);
        }
      }
      if (!gpu::all_ranks_ok(dc, sub_ok)) return false;

      std::vector<int64_t> all_keys((size_t)dc.nranks * 3, 0);
      {
        gpu::ScopedMpiCtrlProf _mp(dc);
        if (MPI_Allgather(loc_key, 3, MPI_LONG_LONG, all_keys.data(), 3, MPI_LONG_LONG,
                          dc.comm) != MPI_SUCCESS) {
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

      gpu::DeviceDistGraph& cur_g = stack.back().g;
      int v_lo = 0, loc = 0;
      if (!graph_v_range(st, cur_g, dc.rank, &v_lo, nullptr, &loc)) return false;
      gpu::DevBuf<int> d_bcast_part(dc);
      if (!d_bcast_part.ensure((size_t)cur_g.n)) return false;
      if (dc.rank == best_rank && cur_g.n > 0) {
        if (cudaStreamSynchronize(self_dc->stream) != cudaSuccess ||
            cudaMemcpyAsync(d_bcast_part.ptr, rep_g.part.ptr, (size_t)cur_g.n * sizeof(int),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
          return false;
        }
      }
      {
        gpu::ScopedCommTag _ct("early_fold_bcast");
        if (!gpu::device_broadcast(dc, d_bcast_part, best_rank) ||
            !cur_g.part.ensure((size_t)loc) ||
            (loc > 0 && cudaMemcpyAsync(cur_g.part.ptr, d_bcast_part.ptr + v_lo,
                                        (size_t)loc * sizeof(int), cudaMemcpyDeviceToDevice,
                                        st) != cudaSuccess) ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          return false;
        }
      }
      cur_g.has_ghosts = false;
      cur_g.ghost_bins = 0;
      cur_g.comm_id.reset();
      cur_g.has_comm_id = false;

      ms_coarsen += rep_ms + sub_st.ms_coarsen;
      ms_init += sub_st.ms_init;
      ms_refine += sub_st.ms_refine;
      peak_bytes = std::max(peak_bytes, alloc_live_bytes + sub_st.peak_device_bytes);
      for (auto ls : sub_st.level_stats) {
        ls.level += levels;
        lstats.push_back(ls);
      }
      levels += sub_st.levels;
      early_coarse_n = (sub_st.coarse_n > 0) ? sub_st.coarse_n : cur_g.n;
      early_folded = true;
      break;
    }
    int prev_n = stack.back().g.n;
    int prev_nnets = stack.back().g.nnets;
    int denom = std::max(prev_n / 2, std::max(1, fold_target));
    int lvl_cap = (int)std::max<int64_t>(8, (int64_t)(2.5 * (double)tot_w / (double)denom));
    lvl_cap = std::min(glob_cap, lvl_cap);
    gpu::CoarsenParams cp;
    cp.c_max = std::max(2, lvl_cap);
    cp.seed = vc_seed;
    cp.pass_seed = levels;
    cp.locked_direct = true;

    auto tc0 = std::chrono::steady_clock::now();
    gpu::CoarsenOutput cout;
    {
      gpu::ScopedCommPhase _cp("coarsen");
      if (!gpu::device_coarsen_once(dc, stack.back().g, cp, &cout)) return false;
    }
    double c_ms = ms_since(tc0);
    ms_coarsen += c_ms;
    gpu::comm_trace_record_lvl("C", levels, prev_n, c_ms);
    if (!cout.shrunk || cout.ncoarse <= 0) {
      // Drop community labels when they stall contraction and retry this level
      if (!locked_part && stack.back().g.has_comm_id) {
        stack.back().g.comm_id.reset();
        stack.back().g.has_comm_id = false;
        continue;
      }
      break;
    }

    int64_t nxt_alloc_bytes = alloc_bytes(cout.coarse) + cout.coarse_of.bytes();
    peak_bytes = std::max(peak_bytes, alloc_live_bytes + nxt_alloc_bytes);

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
      alloc_live_bytes -= alloc_bytes(stack.back().g);
      stack.back() = Frame{std::move(cout.coarse), {}};
      live_bytes += stack.back().g.device_bytes();
      alloc_live_bytes += alloc_bytes(stack.back().g);
    } else {
      stack.back().up = std::move(cout.coarse_of);
      live_bytes += stack.back().up.bytes();
      alloc_live_bytes += stack.back().up.bytes();
      stack.push_back(Frame{std::move(cout.coarse), {}});
      live_bytes += stack.back().g.device_bytes();
      alloc_live_bytes += alloc_bytes(stack.back().g);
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
      int h7[7] = {};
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
        if (cudaMemcpyAsync(h7, d_hist7.ptr, 7 * sizeof(int), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
          std::fill(std::begin(h7), std::end(h7), 0);
        }
      }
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
    int ls_idx = (int)lstats.size();
    lstats.push_back(ls);
    if (drop_mid) {
      if (frame_lstat_idx.back() >= 0) lstats[(size_t)frame_lstat_idx.back()].kept = 0;
      frame_lstat_idx.back() = ls_idx;
    } else {
      frame_lstat_idx.push_back(ls_idx);
    }

    ++levels;
    // Drop community labels after the first fine levels so later matching is free.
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

  int coarse_n = early_folded ? early_coarse_n : stack.back().g.n;
  int kept_frames = (int)stack.size();
  if (!early_folded) {
    int64_t before_b = alloc_bytes(stack.back().g);
    if (!gpu::device_materialize_incidence(dc, &stack.back().g)) return false;
    alloc_live_bytes += alloc_bytes(stack.back().g) - before_b;
    peak_bytes = std::max(peak_bytes, alloc_live_bytes);
  }

  // --- Phase 2: Coarsest Initial Partitioning (or Exact Locked Projection in V-Cycle 2+) ---
  gpu::RefineParams rp;
  rp.eps = params.eps;
  rp.rounds = params.refine_rounds;
  rp.patience = params.refine_patience;
  rp.seed = vc_seed;
  rp.pfanout = params.pfanout;
  rp.topo_beta = (k > 2 && k <= 64) ? params.topo_beta : 0;
  rp.topo_node_size =
      (params.topo_node_size > 0) ? params.topo_node_size : (dc.homogeneous_nodes ? dc.node_size : 0);

  if (!early_folded) {
    auto ti0 = std::chrono::steady_clock::now();
    gpu::DeviceDistGraph& coarse_g = stack.back().g;
    bool do_locked = (locked_part && coarse_g.has_comm_id);
    if (do_locked) {
      int c_loc = coarse_g.loc;
      if (!coarse_g.part.ensure((size_t)c_loc) ||
          (c_loc > 0 && cudaMemcpyAsync(coarse_g.part.ptr, coarse_g.comm_id.ptr,
                                        (size_t)c_loc * sizeof(int), cudaMemcpyDeviceToDevice,
                                        st) != cudaSuccess) ||
          cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
      }
    }
    coarse_g.comm_id.reset();
    coarse_g.has_comm_id = false;
    {
      gpu::ScopedCommPhase _cp("init");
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
    }
    if (do_locked) {
      ms_refine += ms_since(ti0);
    } else {
      ms_init = ms_since(ti0);
    }
  }
  // --- Phase 3: GPU-Resident Uncoarsening & Jet Refinement ---
  for (int l = (int)stack.size() - 2; l >= 0; --l) {
    auto tr0 = std::chrono::steady_clock::now();
    gpu::ScopedCommPhase _cp("refine");
    gpu::DeviceDistGraph& fine = stack[(size_t)l].g;
    const gpu::DeviceDistGraph& coarse = stack[(size_t)l + 1].g;
    {
      gpu::ScopedCommTag _ct("uncoarsen_proj");
      if (!fine.part.ensure((size_t)fine.loc) ||
          !gpu::device_gather_by_gid(dc, coarse.n, coarse.v_lo, coarse.v_hi, coarse.loc, coarse.v0,
                                     coarse.part, stack[(size_t)l].up.ptr, fine.loc, 0,
                                     fine.part.ptr)) {
        return false;
      }
    }
    fine.has_ghosts = false;
    fine.ghost_bins = 0;
    alloc_live_bytes -= stack[(size_t)l].up.bytes();
    alloc_live_bytes -= alloc_bytes(coarse);
    stack[(size_t)l].up.reset();
    stack.pop_back();
    {
      gpu::ScopedCommTag _ct("materialize_inc");
      int64_t before_b = alloc_bytes(fine);
      if (!gpu::device_materialize_incidence(dc, &fine)) return false;
      alloc_live_bytes += alloc_bytes(fine) - before_b;
      peak_bytes = std::max(peak_bytes, alloc_live_bytes);
    }

    gpu::RefineParams lrp = rp;
    lrp.seed = vc_seed ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ull);
    if (l > 0 && fine.nnets > 10000000) {
      lrp.rounds = std::min(lrp.rounds, 6);
      lrp.patience = std::min(lrp.patience, 2);
    } else if (l > 0 && fine.nnets > 1000000) {
      lrp.rounds = std::min(lrp.rounds, 8);
      lrp.patience = std::min(lrp.patience, 2);
    }
    const bool do_loc_fm = params.use_localized_fm;
    if (k == 2) {
      if (!gpu::device_jet_refine(dc, &fine, lrp)) return false;
      if (do_loc_fm && !gpu::device_localized_fm_bisect(dc, &fine, lrp, self_dc)) return false;
    } else {
      if (!gpu::device_kway_jet_refine(dc, &fine, k, lrp)) return false;
      if (do_loc_fm && lrp.topo_beta == 0) {
        if (!gpu::device_localized_fm_kway(dc, &fine, k, lrp, self_dc)) return false;
      }
    }
    double r_ms = ms_since(tr0);
    ms_refine += r_ms;
    gpu::comm_trace_record_lvl("R", l, fine.n, r_ms);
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
    int eff_ns = (params.topo_node_size > 0) ? params.topo_node_size
                                             : (dc.homogeneous_nodes ? dc.node_size : 0);
    return gpu::device_kway_metrics(dc, *g, k, &cut, out_km1, &imb, out_bal, params.eps,
                                    params.topo_beta, eff_ns);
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
  if (glob_act > 0 && glob_iso < std::min<int64_t>(64, (int64_t)g->n / 100) &&
      glob_w_iso * 100 < glob_w_tot) {
    return true;
  }

  int64_t max_part_w =
      (int64_t)std::floor((1.0 + params.eps) * (double)glob_w_tot / (double)k + 1e-6);
  int64_t margin =
      (glob_max_iso > 1) ? (int64_t)(glob_max_iso - 1) * (int64_t)dc.nranks : 0LL;
  int64_t ceil_avg_tot = (glob_w_tot + (int64_t)k - 1) / (int64_t)k;
  int64_t safe_part_w = max_part_w - margin;
  double avg_act = (glob_w_act > 0) ? ((double)glob_w_act / (double)k) : 0.0;
  if (safe_part_w <= 0 || (margin > 0 && ceil_avg_tot + margin > max_part_w) ||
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
      launch_sum_kway_weights(st, g_act.loc, k, g_act.vw.ptr, g_act.part.ptr,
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

using namespace vcycle_internal;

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

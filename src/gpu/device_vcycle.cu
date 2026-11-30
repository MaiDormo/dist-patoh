#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_util.cuh"
#include "gpu/device_vcycle.hpp"

namespace {

using namespace gpu::detail;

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
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;
  }
  if (!gpu::device_allreduce_sum(dc, d_sum)) return false;
  return cudaMemcpyAsync(tot_out, d_sum.ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, st) ==
             cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
}

}  // namespace

namespace gpu {

bool device_bisect_vcycle(const DeviceComm& dc, DeviceDistGraph* g, const VCycleParams& params,
                          VCycleStats* stats) {
  if (!g) return false;
  cudaStream_t st = dc.stream;

  if (g->n <= 0) {
    if (stats) *stats = VCycleStats{};
    return true;
  }
  if (g->n_orig <= 0) g->n_orig = g->n;

  int64_t tot_w = 0;
  if (!compute_total_vertex_weight(dc, *g, &tot_w)) return false;
  int c_max = (int)std::max<int64_t>(
      2, std::min<int64_t>(tot_w / std::max(1, std::max(params.fold_at, params.c_max_div)),
                           (int64_t)(params.c_max_frac * (double)tot_w)));
  if (c_max < 2) c_max = 2;

  struct Frame {
    DeviceDistGraph g;
    DevBuf<int> up;
  };
  std::vector<Frame> stack;
  stack.push_back(Frame{std::move(*g), {}});

  // --- Phase 1: GPU-Resident Coarsening Hierarchy ---
  int levels = 0;
  int stall_levels = 0;
  while (stack.back().g.n > std::max(2, params.fold_at) && levels < params.max_levels) {
    int prev_n = stack.back().g.n;
    CoarsenParams cp;
    cp.c_max = c_max;
    cp.seed = params.seed;
    cp.fanout = params.fanout;
    cp.dedup = params.dedup;
    cp.majority_owner = params.majority_owner;
    cp.star_absorb = true;
    cp.pass_seed = levels;

    CoarsenOutput cout;
    if (!device_coarsen_once(dc, stack.back().g, cp, &cout)) return false;
    if (!cout.shrunk || cout.ncoarse <= 0) break;

    bool drop_mid = false;
    if (params.stack_stride > 1.0 && stack.size() >= 2) {
      int prev_kept_n = stack[stack.size() - 2].g.n;
      int cur_n = stack.back().g.n;
      if ((double)prev_kept_n < (double)cur_n * params.stack_stride) drop_mid = true;
    }

    if (drop_mid) {
      auto& prev_up = stack[stack.size() - 2].up;
      k_compose_map<<<grid_for((int64_t)prev_up.len), kBlockSize, 0, st>>>(
          (int)prev_up.len, (int)cout.coarse_of.len, cout.coarse_of.ptr, prev_up.ptr);
      if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
        return false;
      stack.back() = Frame{std::move(cout.coarse), {}};
    } else {
      stack.back().up = std::move(cout.coarse_of);
      stack.push_back(Frame{std::move(cout.coarse), {}});
    }

    ++levels;
    if ((double)stack.back().g.n > (double)prev_n * 0.98) {
      if (++stall_levels >= 2) break;
    } else {
      stall_levels = 0;
    }
  }

  int coarse_n = stack.back().g.n;
  int kept_frames = (int)stack.size();

  // --- Phase 2: Coarsest Initial Partitioning on GPU ---
  RefineParams rp;
  rp.eps = params.eps;
  rp.bins = params.bins;
  rp.rounds = params.refine_rounds;
  rp.patience = params.refine_patience;
  rp.seed = params.seed;
  rp.pfanout = params.pfanout;

  if (!device_init_bisect(dc, &stack.back().g, rp, params.init_seeds)) return false;

  // --- Phase 3: GPU-Resident Uncoarsening & Jet Refinement ---
  for (int l = (int)stack.size() - 2; l >= 0; --l) {
    DeviceDistGraph& fine = stack[(size_t)l].g;
    const DeviceDistGraph& coarse = stack[(size_t)l + 1].g;
    if (!fine.part.ensure((size_t)fine.n)) return false;
    k_project_part<<<grid_for(fine.n), kBlockSize, 0, st>>>(
        fine.n, coarse.n, stack[(size_t)l].up.ptr, coarse.part.ptr, fine.part.ptr);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return false;
    stack[(size_t)l].up.reset();
    stack.pop_back();

    RefineParams lrp = rp;
    lrp.seed = params.seed ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ull);
    if (l > 0 && fine.nnets > 500000) lrp.rounds = std::min(lrp.rounds, 4);
    if (!device_jet_refine(dc, &fine, lrp)) return false;
  }

  *g = std::move(stack[0].g);
  if (!device_rebalance(dc, g, rp) || !device_refresh_ghosts(dc, g, params.bins)) return false;

  int64_t w0 = 0, w1 = 0, cut = 0;
  if (!device_part_weights(dc, *g, &w0, &w1) || !device_cut_connectivity(dc, *g, &cut)) {
    return false;
  }
  double cap = (1.0 + params.eps) * (double)(w0 + w1) / 2.0;
  bool bal = ((double)w0 <= cap + 1e-6 && (double)w1 <= cap + 1e-6);

  if (stats) {
    stats->levels = levels;
    stats->kept_frames = kept_frames;
    stats->coarse_n = coarse_n;
    stats->final_cut = cut;
    stats->w0 = w0;
    stats->w1 = w1;
    stats->balanced = bal;
  }
  return true;
}

}  // namespace gpu

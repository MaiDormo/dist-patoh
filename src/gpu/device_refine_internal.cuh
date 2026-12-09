#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace detail {

constexpr int kEvalWarpsPerBlock = 8;
constexpr int kEvalWarpThreads = kEvalWarpsPerBlock * 32;
constexpr int kDefaultGhostBins = 2;

__device__ __forceinline__ int dev_bucket_for_loss(int loss) {
  if (loss <= 0) return 0;
  int b = 1;
  int th = 1;
  while (b < 63 && loss > th) {
    ++b;
    th = (th < (1 << 29)) ? (th * 2) : INT_MAX;
  }
  return b;
}

__device__ __forceinline__ int clamp_gain_i32(int64_t g) {
  if (g > 2000000000LL) return 2000000000;
  if (g < -2000000000LL) return -2000000000;
  return (int)g;
}

struct JetDegBuckets {
  ScratchBuf<int> d_ids;
  int n_small = 0;
  int n_med = 0;
  int n_huge = 0;
  bool identity = false;
  bool ready = false;

  const int* small_ptr() const { return identity ? nullptr : d_ids.ptr; }
  const int* med_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small); }
  const int* huge_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small + n_med); }
};

bool build_owned_ext_scratch(const DeviceComm& dc, const DeviceDistGraph& g,
                             ScratchBuf<int>* d_owned_ext);

bool pull_part_ext(const DeviceComm& dc, const DeviceDistGraph& g, int v_lo, int v_hi, int loc,
                   DevBuf<int>* d_part_ext, DeviceVertexHalo* tmp_halo, const int** out_part_ptr,
                   const int** out_ghost_gid, int* out_n_ghost);

bool mark_local_cands(cudaStream_t st, int loc, int min_gain, const int* gains, const uint8_t* bnd,
                      int* loc_active, int* act_cnt);

bool scatter_loc_cand_gp(cudaStream_t st, int loc, int v_lo, uint64_t round_seed,
                         const int* loc_active, const int* gains, int64_t* loc_cgp);

bool apply_bucket_prefix_rebal(const DeviceComm& dc, DeviceDistGraph* g, int v_lo, int loc,
                               int64_t excess_w, const unsigned long long* d_loc_bw,
                               const int* d_bucket, const int* d_gains, const int* d_targets_opt,
                               int* moved_out);

bool select_bucket_prefix_step(const DeviceComm& dc, DeviceDistGraph* g, int over_p,
                               int64_t excess_w, bool gggp_mode, bool fallback_all,
                               const JetDegBuckets* buckets, int* moved_out);

bool sync_2way_loc_sigs(const DeviceComm& dc, DeviceDistGraph* g, int cap,
                        ScratchBuf<uint32_t>* out_loc_sig_pk, int64_t* opt_cut_out,
                        const int* owned_ext = nullptr, bool fill_ghosts = false);

bool sync_kway_pw(const DeviceComm& dc, const DeviceDistGraph& g, int k, DevBuf<int64_t>* d_pw,
                  std::vector<int64_t>* h_pw);

bool sync_kway_net_masks(const DeviceComm& dc, const DeviceDistGraph& g, int k,
                         DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                         int64_t* opt_km1_out, const int* owned_ext = nullptr);

}  // namespace detail
}  // namespace gpu

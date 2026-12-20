#pragma once
// Internal pocket/wave helpers shared between device_refine_fm.cu (k=2)
// and device_refine_fm_kway.cu (2 < k <= 64).

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace fm_internal {

constexpr int kFmBlockSize = 256;
constexpr int kFmMaxPocketV = 255;       // fits in uint8_t
constexpr int kFmMaxPockets = 2048;      // max pockets per rank per pass (k=2)
constexpr int kFmKwayMaxPockets = 1024;  // max pockets per rank per pass (k>2)
constexpr int kFmMaxVtxDeg = 8192;       // exclude extreme star centers from pocket BFS (k=2)
constexpr int kFmKwayMaxVtxDeg = 4096;   // degree cap for k-way dirty scans
constexpr int kFmMaxColorWaves = 8;      // max conflict-free color waves on coarse/mid levels
constexpr int kFmReplicateMaxN = 65536;  // Regime A full replication threshold
constexpr int64_t kFmReplicateMaxPins = 16000000LL;
constexpr int kExtSentinel = 100000;

__device__ __forceinline__ int dev_vw_pos(const int* __restrict__ vw, int li) {
  int w = vw ? vw[li] : 1;
  return (w > 1) ? w : 1;
}

__device__ __forceinline__ int64_t dev_2way_pin_gain(uint8_t part_v, int s0, int s1, int64_t w) {
  if (part_v == 0u) {
    if (s0 == 1 && s1 > 0) return w;
    if (s1 == 0 && s0 > 1) return -w;
  } else {
    if (s1 == 1 && s0 > 0) return w;
    if (s0 == 0 && s1 > 1) return -w;
  }
  return 0;
}

__device__ __forceinline__ void atomic_add_i64(int64_t* addr, int64_t delta) {
  atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(delta));
}

struct PocketVertCSR {
  int B = 0;
  int tot_pv = 0;
  std::vector<int64_t> h_p_v_ptr;
  detail::ScratchBuf<uint64_t> d_p_v_keys;  // sorted (pocket_id << 32) | li
};

bool mark_loc_hub_nets(cudaStream_t st, const DeviceDistGraph& g,
                       detail::ScratchBuf<uint8_t>* d_loc_is_hub);

bool build_fm_pockets_and_waves(cudaStream_t st, const DeviceDistGraph& g, int v_lo, int v_hi,
                                int loc, int n_seeds, uint64_t pass_seed, int max_pockets,
                                int max_vtx_deg, const detail::ScratchBuf<uint8_t>& d_is_seed,
                                const detail::ScratchBuf<uint64_t>& d_seed_key,
                                PocketVertCSR* out_pcsr, int* out_B,
                                std::vector<std::vector<int>>* out_color_waves);

bool slice_wave_vertices(cudaStream_t st, const PocketVertCSR& pcsr,
                         const std::vector<int>& wave_pockets, const int64_t* inc_ptr,
                         detail::ScratchBuf<int64_t>* d_wp_v_ptr,
                         detail::ScratchBuf<int>* d_wp_v_loc, detail::ScratchBuf<int>* d_wv_wp,
                         detail::ScratchBuf<int>* d_wv_deg, int* out_tot_wv);

bool build_wave_net_runs(cudaStream_t st, int tot_wv, int n_loc_nets, const DeviceDistGraph& g,
                         const detail::ScratchBuf<int>& d_wv_wp,
                         const detail::ScratchBuf<int>& d_wv_deg,
                         const detail::ScratchBuf<int64_t>& d_wp_v_ptr,
                         const detail::ScratchBuf<int>& d_wp_v_loc,
                         detail::ScratchBuf<uint64_t>* d_uniq_keys,
                         detail::ScratchBuf<int64_t>* d_run_ptr, int64_t* out_n_runs);

bool build_pocket_inv_csr(cudaStream_t st, int tot_wv, int64_t n_live,
                          const detail::ScratchBuf<int>& d_live_src_run,
                          const detail::ScratchBuf<int64_t>& d_run_ptr,
                          const detail::ScratchBuf<uint64_t>& d_uniq_keys,
                          const detail::ScratchBuf<int>& d_pnet_wp,
                          const detail::ScratchBuf<int64_t>& d_wp_v_ptr,
                          const detail::ScratchBuf<int64_t>& d_pnet_pin_ptr, int64_t tot_live_pins,
                          detail::ScratchBuf<uint8_t>* d_pnet_pins,
                          detail::ScratchBuf<int64_t>* d_pv_net_ptr,
                          detail::ScratchBuf<int>* d_pv_nets);

bool broadcast_rep_part_to_dist(const DeviceComm& dc, const DeviceComm* sdc,
                                const DeviceDistGraph& rep, int win_rank, DeviceDistGraph* g);

}  // namespace fm_internal
}  // namespace gpu

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_util.cuh"

namespace gpu {
namespace detail {

constexpr int kCoarsenWarpsPerBlock = 8;
constexpr int kCoarsenWarpThreads = kCoarsenWarpsPerBlock * 32;
constexpr int kCoarsenWarpHashSlots = 256;

struct LocalSmallNets {
  int n_nets = 0;
  bool v_nets_by_eadd = false;
  ScratchBuf<int64_t> e_ptr;  // [n_nets + 1]
  ScratchBuf<int> e_pins;     // [tot_pins]
  ScratchBuf<int64_t> e_add;  // [n_nets] = max(1, 1024 * w_e / (sz - 1))
  ScratchBuf<int64_t> v_ptr;  // [loc + 1]
  ScratchBuf<int> v_nets;     // [tot_loc_inc]
};

template <typename T>
__device__ __forceinline__ T dev_lookup_attr(int v, int v_lo, int v_hi,
                                             const T* __restrict__ loc_arr,
                                             const int* __restrict__ rem_gid,
                                             const T* __restrict__ rem_arr, int n_rem, T def_val) {
  if (v >= v_lo && v < v_hi) return loc_arr[v - v_lo];
  if (n_rem <= 0 || !rem_gid) return def_val;
  int lo = 0, hi = n_rem;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (rem_gid[mid] < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  return (lo < n_rem && rem_gid[lo] == v) ? rem_arr[lo] : def_val;
}

bool build_local_small_nets(const DeviceComm& dc, const DeviceDistGraph& g, int v_lo, int v_hi,
                            int loc, LocalSmallNets* out, int min_sort_deg = 128,
                            int max_small_override = -1);

bool remap_pins_to_ext(cudaStream_t st, int64_t tot_pins, int n, int v_lo, int v_hi, int loc,
                       const int* ghost_gid, int n_ghost, int* e_pins);

}  // namespace detail
}  // namespace gpu

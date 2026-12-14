#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <climits>
#include <cstdlib>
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
  bool has_monster = false;

  const int* small_ptr() const { return identity ? nullptr : d_ids.ptr; }
  const int* med_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small); }
  const int* huge_ptr() const { return identity ? nullptr : (d_ids.ptr + n_small + n_med); }
};

bool build_jet_deg_buckets(cudaStream_t st, int loc, const int64_t* inc_ptr, JetDegBuckets* out);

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

bool kway_rebalance_with_state(const DeviceComm& dc, DeviceDistGraph* g, int k, double eps,
                               DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                               bool* masks_valid, const int* owned_ext,
                               const JetDegBuckets* buckets, DevBuf<int64_t>* io_d_pw,
                               std::vector<int64_t>* io_h_pw, int* moved_out = nullptr);

struct StageAcc {
  double refresh_ms = 0;
  int n_refresh = 0;
  double jet_ms = 0;
  int n_jet = 0;
  double rebal_ms = 0;
  int n_rebal = 0;
  double weights_ms = 0;
  int n_weights = 0;
  double fm_build_ms = 0;
  int n_build = 0;
  double fm_color_ms = 0;
  int n_color = 0;
  double fm_wave_ms = 0;
  int n_wave = 0;
  double fm_excl_ms = 0;
  int n_excl = 0;
  double fm_kernel_ms = 0;
  int n_kernel = 0;
};

inline bool stage_prof_on() {
  static const int on = [] {
    const char* e = std::getenv("DIST_PATOH_STAGE_PROF");
    return (e && std::atoi(e) != 0) ? 1 : 0;
  }();
  return on != 0;
}

inline StageAcc*& stage_acc_ptr() {
  static StageAcc* p = nullptr;
  return p;
}

// Pauses an outer span so nested work is counted once, on the inner slot.
struct StageClock {
  double* slot = nullptr;
  int* cnt = nullptr;
  StageClock* outer = nullptr;
  std::chrono::steady_clock::time_point t0{};
  bool running = false;

  static StageClock*& top() {
    static StageClock* p = nullptr;
    return p;
  }

  StageClock(double* s, int* c) : slot(s), cnt(c) {
    if (!slot) return;
    outer = top();
    if (outer && outer->running && outer->slot) {
      *outer->slot += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - outer->t0)
                          .count();
      outer->running = false;
    }
    t0 = std::chrono::steady_clock::now();
    running = true;
    top() = this;
  }

  ~StageClock() {
    if (!slot) return;
    if (running) {
      *slot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count();
    }
    if (cnt) ++*cnt;
    top() = outer;
    if (outer) {
      outer->t0 = std::chrono::steady_clock::now();
      outer->running = true;
    }
  }

  StageClock(const StageClock&) = delete;
  StageClock& operator=(const StageClock&) = delete;
};

struct StageSlot {
  double* ms = nullptr;
  int* n = nullptr;
};

inline StageSlot stage_slot(double StageAcc::* ms, int StageAcc::* n) {
  StageAcc* a = stage_acc_ptr();
  if (!a) return {};
  return {&(a->*ms), &(a->*n)};
}

struct StageScope {
  StageAcc acc{};
  StageAcc* prev = nullptr;
  bool on = false;

  StageScope() {
    on = stage_prof_on();
    if (!on) return;
    prev = stage_acc_ptr();
    stage_acc_ptr() = &acc;
  }

  ~StageScope() {
    if (on) stage_acc_ptr() = prev;
  }

  StageScope(const StageScope&) = delete;
  StageScope& operator=(const StageScope&) = delete;
};

inline int stage_world_rank() {
  int r = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}

}  // namespace detail
}  // namespace gpu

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

// Rebalancing bucket in [0..63]:
//   0..15  : gain > 0, descending by gain/weight (best improving heavy moves first)
//   16     : gain == 0
//   17..63 : gain < 0, ascending by (-gain)/weight (cheapest loss per unit weight first)
__device__ __forceinline__ int dev_rebal_bucket(int gain, int vw) {
  uint64_t w = (vw > 1) ? (uint64_t)vw : 1ULL;
  if (gain > 0) {
    uint64_t r = ((uint64_t)(uint32_t)gain << 8) / w;
    if (r == 0ULL) r = 1ULL;
    int lg = 63 - __clzll(r);
    int b = 15 - (lg >> 1);
    return (b < 0) ? 0 : b;
  }
  if (gain == 0) return 16;
  uint64_t loss = (uint64_t)(-(int64_t)gain);
  uint64_t r = (loss << 8) / w;
  if (r == 0ULL) r = 1ULL;
  int lg = 63 - __clzll(r);
  int b = 17 + lg;
  return (b > 63) ? 63 : b;
}

// Ascending sort key for critical-bucket selection (smaller = better gain/weight).
__device__ __forceinline__ uint32_t dev_rebal_sort_key(int gain, int vw) {
  int64_t w = (vw > 1) ? (int64_t)vw : 1LL;
  int64_t q = 0;
  if (gain > 0) {
    int64_t r = ((int64_t)gain * 256LL) / w;
    q = -(r > 0 ? r : 1LL);
  } else if (gain < 0) {
    int64_t loss = -(int64_t)gain;
    int64_t r = (loss * 256LL + w - 1) / w;
    q = (r > 0) ? r : 1LL;
  }
  if (q < -2000000000LL) q = -2000000000LL;
  if (q > 2000000000LL) q = 2000000000LL;
  return (uint32_t)(q + 2000000000LL);
}

__device__ __forceinline__ int clamp_gain_i32(int64_t g) {
  if (g > 2000000000LL) return 2000000000;
  if (g < -2000000000LL) return -2000000000;
  return (int)g;
}

struct JetDegBuckets {
  ScratchBuf<int> d_ids;
  ScratchBuf<int> d_chunk_i;
  ScratchBuf<int64_t> d_chunk_lo;
  ScratchBuf<int64_t> d_chunk_hi;
  int n_small = 0;
  int n_med = 0;
  int n_huge = 0;
  int monster_deg = 0;
  int n_chunks = 0;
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
                               int* moved_out, bool use_ratio_key = true);

bool select_bucket_prefix_step(const DeviceComm& dc, DeviceDistGraph* g, int over_p,
                               int64_t excess_w, bool gggp_mode, bool fallback_all,
                               const JetDegBuckets* buckets, int* moved_out);

// Dirty-only boundary signature delta cache for 2-way refinement (u8 pk16 or i32 pk32).
struct BisectSigCache {
  ScratchBuf<uint8_t> d_prev_send_u8;
  ScratchBuf<int> d_prev_send_i32;
  ScratchBuf<int64_t> d_orig_sdisp, d_orig_rdisp;
  ScratchBuf<uint8_t> d_dirty_flag;
  int cache_state = 0;  // 0=uninit, 1=u8 primed, 2=i32 primed, -1=ineligible
  int cache_cap = 0;
  int cache_n_send = 0;
  int cache_n_loc = 0;
  int cache_nranks = 0;
  const void* cache_dst_ptr = nullptr;

  void invalidate() {
    if (cache_state > 0) cache_state = 0;
  }
};

bool sync_2way_loc_sigs(const DeviceComm& dc, DeviceDistGraph* g, int cap,
                        ScratchBuf<uint32_t>* out_loc_sig_pk, int64_t* opt_cut_out,
                        const int* owned_ext = nullptr, bool fill_ghosts = false,
                        BisectSigCache* sig_cache = nullptr);

// Dirty-only boundary (has, two) mask delta cache for k-way refinement.
struct KWayMaskCache {
  ScratchBuf<int64_t> d_prev_send_ht, d_orig_sdisp, d_orig_rdisp;
  ScratchBuf<uint8_t> d_dirty_flag;
  bool valid = false;
  int n_send = 0;
  int n_loc = 0;
  int n_owned = 0;
  const int64_t* has_ptr = nullptr;
  const int64_t* two_ptr = nullptr;

  void invalidate() { valid = false; }
};

bool sync_kway_pw(const DeviceComm& dc, const DeviceDistGraph& g, int k, DevBuf<int64_t>* d_pw,
                  std::vector<int64_t>* h_pw);

bool sync_kway_net_masks(const DeviceComm& dc, const DeviceDistGraph& g, int k,
                         DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                         int64_t* opt_km1_out, const int* owned_ext = nullptr,
                         KWayMaskCache* mask_cache = nullptr);

bool kway_rebalance_with_state(const DeviceComm& dc, DeviceDistGraph* g, int k, double eps,
                               DevBuf<int64_t>* d_net_has, DevBuf<int64_t>* d_net_two,
                               bool* masks_valid, const int* owned_ext,
                               const JetDegBuckets* buckets, DevBuf<int64_t>* io_d_pw,
                               std::vector<int64_t>* io_h_pw, int* moved_out = nullptr,
                               bool pw_valid = false, KWayMaskCache* mask_cache = nullptr);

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
  struct Span {
    double* slot = nullptr;
    int* cnt = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool running = false;
  };

  struct Stack {
    static constexpr int kMaxDepth = 32;
    Span items[kMaxDepth]{};
    int depth = 0;
  };

  bool active = false;

  static Stack& stack() {
    static Stack s;
    return s;
  }

  StageClock(double* s, int* c) {
    if (!s) return;
    Stack& st = stack();
    if (st.depth >= Stack::kMaxDepth) return;
    const auto now = std::chrono::steady_clock::now();
    if (st.depth > 0) {
      Span& outer = st.items[st.depth - 1];
      if (outer.running && outer.slot) {
        *outer.slot += std::chrono::duration<double, std::milli>(now - outer.t0).count();
        outer.running = false;
      }
    }
    st.items[st.depth++] = Span{s, c, now, true};
    active = true;
  }

  ~StageClock() {
    if (!active) return;
    Stack& st = stack();
    if (st.depth <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    Span cur = st.items[--st.depth];
    if (cur.running && cur.slot) {
      *cur.slot += std::chrono::duration<double, std::milli>(now - cur.t0).count();
    }
    if (cur.cnt) ++*cur.cnt;
    if (st.depth > 0) {
      Span& outer = st.items[st.depth - 1];
      outer.t0 = now;
      outer.running = true;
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

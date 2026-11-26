#pragma once

#include "serial/kway_fm.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

// Resident-counter k-way refinement.
//
// Each rank owns a contiguous slice of vertices and keeps a full copy of the
// net counters (sigma) for the whole call. A round ships only a top-K move
// frontier. The host runs the Jet filter and the existing prefix commit
// (kway_reconcile / kway_commit). Committed moves are applied back onto the
// resident counters.
//
// The kernel uses a 16-wide accumulator, so k > 16 falls back to the CPU twin
// and says so. This file is not wired into multilevel; classic stays the default
// until a later hook calls resident_refine or resident_refine_bisection.

struct ResidentParams {
  double eps = 0.05;
  double phi = 0.25;
  double gain_floor = 1.0;
  int maxrounds = 8;
  int ngpu = 1;
  int topk = 4096;
  // <0 checks every round against the CPU twin. 0 skips the check.
  // A positive value checks that many leading rounds.
  int verify_rounds = -1;
  // 0 = each GPU copies its frontier to the host, and the host copies the
  // move list back to every GPU. 1 = NCCL all-gather of a fixed top-K buffer
  // and NCCL broadcast of the committed moves. The Jet filter and the prefix
  // commit stay on the host, so the cut matches the copy path.
  int exchange = 0;
};

struct ResidentRoundLog {
  int frontier_n = 0;  // top-K records returned to the host
  int jet_n = 0;       // after the Jet filter
  int committed = 0;
  int64_t frontier_bytes = 0;
  int64_t move_list_bytes = 0;
  int64_t changed_counter_bytes = 0;
  // NCCL all-gather of the padded top-K frontier, and broadcast of the move list.
  // Zero when the round used host copies. Times are wall time of the collective only.
  int64_t nccl_gather_us = 0;
  int64_t nccl_gather_bytes = 0;
  int64_t nccl_bcast_us = 0;
  int64_t nccl_bcast_bytes = 0;
};

struct ResidentStats {
  int rounds = 0;
  int moved = 0;
  int gpus = 1;
  int cut_before = 0;
  int cut_after = 0;
  bool used_gpu = false;
  std::string note;
  int frontier_mismatches = 0;      // GPU top-K vs CPU top-K
  int gain_mismatches = 0;          // GPU gain vs kway_gain
  int sigma_mismatches = 0;         // resident sigma vs host after the call
  int device_part_mismatches = 0;   // resident part vs host after the call
  int64_t initial_copy_bytes = 0;   // sigma replicas, once per call
  int64_t topology_bytes = 0;       // one-time graph + labels, not per round
  int64_t frontier_bytes = 0;
  int64_t move_list_bytes = 0;
  int64_t changed_counter_bytes = 0;
  std::vector<ResidentRoundLog> rounds_log;

  int mismatches() const {
    return frontier_mismatches + gain_mismatches + sigma_mismatches + device_part_mismatches;
  }
};

// Same total order as the k-way frontier: higher gain, then lighter, then smaller id.
struct ResidentMoveOrder {
#ifdef __CUDACC__
  __host__ __device__
#endif
  bool operator()(const Move& a, const Move& b) const {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  }
};

inline void resident_vertex_slice(int nverts, int ngpu, int gpu, int& begin, int& end) {
  if (ngpu < 1) ngpu = 1;
  if (gpu < 0) gpu = 0;
  if (gpu >= ngpu) {
    begin = nverts;
    end = nverts;
    return;
  }
  begin = (int)((int64_t)nverts * gpu / ngpu);
  end = (int)((int64_t)nverts * (gpu + 1) / ngpu);
}

// keep = -max(gain_floor, phi * gmax). Moves with gain >= keep survive.
inline double resident_gain_keep(int gmax, double phi, double gain_floor) {
  return -std::max(gain_floor, phi * (double)gmax);
}

// CPU twin. Same slices, same candidate rule, same K, same Jet filter and prefix commit.
ResidentStats resident_refine_cpu(KWayState& h, const ResidentParams& p);

// GPU when k <= 16 and a device is present. Otherwise the CPU twin, with a note.
ResidentStats resident_refine(KWayState& h, const ResidentParams& p);

// Bisection wrapper for a later multilevel hook. Swaps the hypergraph arrays in,
// refines at k = 2, and swaps them back. Not called by the default partitioner.
ResidentStats resident_refine_bisection(Hypergraph& h, const ResidentParams& p);

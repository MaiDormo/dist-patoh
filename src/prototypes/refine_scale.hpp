#pragma once

#include "serial/hypergraph.hpp"
#include "serial/kway_fm.hpp"
#include "prototypes/refine_gpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

// Cut-band view of a k-way partition.
// Active vertices are those within `delta` hypergraph hops of a cut net.
// Pins of everyone else are replaced by a per-part floor in {0, 1, 2+}.
// Connectivity gains that only test "empty" and "exactly one" stay exact
// if that floor is held fixed while the active pins move.
struct ScaleView {
  int k = 0;
  int delta = 0;
  int n_active = 0;
  int64_t total_pins = 0;
  int64_t mobile_pins = 0;
  int64_t fixed_pins = 0;
  int64_t ship_bytes = 0;
  int64_t full_bytes = 0;
  std::vector<int> active;
  std::vector<int> dist;
  std::vector<int> v_ptr;
  std::vector<int> v_nets;
  std::vector<uint8_t> floor;
  std::vector<int> mobile;
};

struct ScaleResult {
  std::string name;
  int cut_before = 0;
  int cut_after = 0;
  int moved = 0;
  int rounds = 0;
  int gain_mismatches = 0;
  int trials = 0;
  int cut_ok = 1;
  int balance_ok = 1;
  int n_active = 0;
  int parallel_pairs = 0;
  int inner_rounds = 0;
  int outer_syncs = 0;
  int64_t mobile_pins = 0;
  int64_t total_pins = 0;
  int64_t ship_bytes = 0;
  int64_t full_bytes = 0;
  double seconds = 0;
  std::string note;
};

struct EvalConfig {
  int k = 8;
  int rounds = 3;
  int prefix = 800;
  double eps = 0.03;
  uint32_t seed = 42;
};

std::vector<int> grow_partition(const Hypergraph& h, int k, uint32_t seed);

ScaleView build_scale_view(const KWayState& h, int delta);
ScaleView build_pair_view(const KWayState& h, const std::vector<int>& dist,
                          int part_a, int part_b, int delta);
// Active set = vertices that are the unique pin of their part on some net
// (sigma(from)==1). Payload is cut-net counters plus a frontier record list.
ScaleView build_critical_view(const KWayState& h, int only_a = -1, int only_b = -1);

// Times one critical-set gain pass. Prints one line. Returns GPU mismatches
// (0 if no device). The second call is the timed one; the first warms caches.
int print_gain_scale(const KWayState& h);

int floor_gain(const KWayState& h, const uint8_t* floor, const int* mobile,
               int v, int to);
int boolean_floor_gain(const KWayState& h, const uint8_t* floor,
                       const int* mobile, int v, int to);

// Returns 0 when the exactness claims hold on a tiny crafted graph and a
// small random hypergraph. Saturating-decrement is required to disagree.
int scale_self_check();

std::vector<ScaleResult> evaluate_scale(KWayState& h, const EvalConfig& cfg,
                                        GpuGainReport* gpu);

std::vector<ScaleResult> evaluate_window(const EvalConfig& cfg);

void print_scale_results(const std::string& graph, int k,
                         const std::vector<ScaleResult>& rows);
void append_scale_csv(const std::string& path, const std::string& graph, int k,
                      const std::vector<ScaleResult>& rows);

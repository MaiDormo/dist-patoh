#pragma once
// 1D vertex blocks for the MPI thesis path. Pins of a net with more than
// hub_cap pins stay on the vertex owners; the coordinator never stores them.
#include <mpi.h>

#include <cstdint>
#include <string>
#include <vector>

#include "hypergraph.hpp"

struct RunOpts {
  int k = 2;
  double eps = 0.05;
  uint64_t seed = 1;
  int v_fold = 320;
  int core = 320;
  int nseeds = 64;
  int rounds = 20;
  int frontier = 64;
  int hub_cap = 64;
  int bins = 2;
  double localize_mb = 1.5;
  bool fallback = true;
  bool isolates = true;
  bool flow = true;
  bool slack_filter = true;
  bool fanout = true;
  bool random_weights = false;
  bool scale_hubs = false;
  double merge_frac = 0;           // 0 = no limit on rated joins
  std::string cmax_mode = "fixed"; // fixed | level
  std::string coarsen = "heavy";   // heavy | lsh | ldh | match | agg | lp
  std::string refine = "impulse";  // impulse | fm | hybrid
  std::string seam = "full";       // full | column | seam
};

struct DistLevelRow {
  char phase[16] = {};
  int level = 0;
  int n = 0;
  int64_t pins = 0;
  int cut_nets = -1;
  int64_t band_pins = 0;
  int64_t band_bytes = 0;
  int cut = -1;
  double ms = 0;
  int n_out = 0;
  int max_cluster_w = 0;
  int heavy_root = -1;
  int rated_merges = 0;
  int fallback_merges = 0;
};

struct RunResult {
  int cut = -1;
  double imb = 1;
  int balanced = 0;
  int n = 0;
  int coarse_n = 0;
  int64_t ms_total = 0, ms_coarsen = 0, ms_fold = 0, ms_local = 0, ms_refine = 0;
  int64_t max_pins = 0;
  int64_t max_net_stored = 0;
  int64_t peak_bytes = 0;
  int64_t band_bytes = 0;
  int64_t ghost_msgs = 0;
  int64_t ints_sent = 0;
  int64_t migrate = 0;
  double seam_frac = 0;
  int hub_whole = 0;
  int fit = 1;
  uint64_t hash = 0;
  int ok = 0;
  std::vector<int> part;
  std::vector<DistLevelRow> levels;
};

struct DistGraph {
  int n = 0;
  int nnets = 0;
  int rank = 0;
  int nranks = 0;
  int hub_cap = 64;
  bool fanout = true;
  std::vector<int> v0;  // size nranks+1, rank r owns [v0[r], v0[r+1])
  std::vector<int> vw;
  std::vector<int> net_w;
  std::vector<int> net_size;
  std::vector<int> net_owner;
  std::vector<char> sharded;
  std::vector<int> owned_ids;
  std::vector<std::vector<int>> owned_pins;
  std::vector<int> hub_ids;
  std::vector<std::vector<int>> hub_pins;
  std::vector<std::vector<int>> inc;  // local vertices only, index v - v0[rank]
  std::vector<std::vector<uint8_t>> g0, g1;
  std::vector<int> sig0, sig1;
  std::vector<int> part;
  int64_t ints_sent = 0;
  int64_t ghost_msgs = 0;
  int64_t peak_bytes = 0;
};

int block_owner(const DistGraph& g, int v);
int64_t pin_bytes(const DistGraph& g);
void note_peak(DistGraph& g);
void alltoallv_ints(DistGraph& g, const std::vector<std::vector<int>>& send,
                    std::vector<std::vector<int>>& recv);

DistGraph slice_hypergraph(const Hypergraph& h, int rank, int nranks, bool fanout,
                           int hub_cap);
// Column-net RMAT. fit=0 and an empty graph when the estimate exceeds 2 GB/rank.
DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks,
                    bool fanout, int hub_cap, int* fit);
// One sharded hub, or one vertex of the given degree (size-2 nets), or both.
DistGraph make_hub(int hub_pins, int degree, int rank, int nranks, bool fanout,
                   int hub_cap);
DistGraph make_random(int n, int avg, uint64_t seed, int rank, int nranks,
                      bool fanout, int hub_cap);

void apply_weights(DistGraph& g, uint64_t seed, bool random_weights);
int64_t total_weight(const DistGraph& g);
int c_max_of(int64_t total_w);

// Rewrite pins through map (-1 drops). New vertex blocks are v0_new.
// vw_new is replicated, size n_new.
DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new);

void refresh_ghosts(DistGraph& g, int bins, bool slack_filter);
int ghost_gain(const DistGraph& g, int v);
int64_t global_pins(const DistGraph& g);
void band_of(const DistGraph& g, int& cut_nets, int64_t& band_pins, int64_t& band_bytes);
int distributed_connectivity(const DistGraph& g, int k);
void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k);
bool weights_balanced(const std::vector<int64_t>& w, int64_t total, int k, double eps);
uint64_t hash_part(const std::vector<int>& part);
void storage_stats(const DistGraph& g, int64_t& max_pins, int64_t& max_net_stored,
                   int& hub_whole);

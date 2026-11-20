#pragma once
#include "mpi_dist.hpp"

struct CoarsenInfo {
  std::vector<int> coarse_of;
  int ncoarse = 0;
  int64_t migrate = 0;
  double seam_frac = 0;
  bool shrunk = false;
  int max_cluster_w = 0;
  int heavy_root = -1;
  int rated_merges = 0;
  int fallback_merges = 0;
  int hub_only = 0;          // vertices with no net <= tau_net but a larger net
  int unmatched_connected = 0;  // connected vertices still roots after accept
  int intra_node_merges = 0;
  int inter_node_merges = 0;
};

// One heavy-edge level. The same accept order runs on rank 0 for every P,
// so a 1-rank run and a P-rank run take the same merges on small nets.
DistGraph coarsen_once(const DistGraph& g, const RunOpts& opt, CoarsenInfo& info);

// Linear O(pins) distributed net-anchor absorption coarsening across nets up to max(64, n/4).
DistGraph dist_linear_phg_coarsen_once(const DistGraph& src, const RunOpts& opt, int c_max,
                                       CoarsenInfo& info, int pass_seed = 0);

// Global Weighted MinHash O(K * (pins + n log n)) distributed coarsening across all net sizes.
DistGraph dist_minhash_coarsen_once(const DistGraph& src, const RunOpts& opt, int c_max,
                                    CoarsenInfo& info, int pass_seed = 0);

// Serial twin of the small-net rule, used by the parity check.
std::vector<int> serial_heavy_coarse(const Hypergraph& h, int c_max, bool fallback,
                                     bool isolates, int tau_net = 4096);

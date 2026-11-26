#pragma once
#include <cstdint>
#include <vector>

struct Hypergraph;
struct CommLog;
struct Clustering;

// Distribution model. Supports hierarchical node/GPU topology:
// nodes (default 2) * gpus_per_node (default 4) = gpus (default 8).
// Tracks majority-pin vs hash net coordinators and bitmasks of shard holders.
struct Dist {
  int px = 1, py = 1;
  int nodes = 2;
  int gpus_per_node = 4;
  int gpus = 8;            // nodes * gpus_per_node
  int hub_deg = 0;         // vertex hub threshold (degree)
  int hub_size = 64;       // net hub threshold (pins)
  int hub_pin_cap = 64;    // stride-sample hub nets to at most this many pins
  std::vector<int> owner;  // vertex -> owning GPU [0..gpus-1]
  std::vector<int> net_coord;       // net -> majority-pin GPU coordinator
  std::vector<int> net_hash_coord;  // net -> hash(e) % gpus (baseline comparison)
  std::vector<uint64_t> net_gpu_mask;  // bitmask of GPUs touching net e
  std::vector<uint32_t> net_node_mask; // bitmask of nodes touching net e
  std::vector<char> hub_v; // vertex hub: owner-only moves, mirrored reads
  std::vector<char> hub_e; // net hub: large slack, stride-sampled scans
  int n_hub_v = 0, n_hub_e = 0;

  // Measured pin locality on short nets (|e| <= hub_size):
  int64_t short_pins_total = 0;
  int64_t short_pins_gpu_local_maj = 0, short_pins_node_local_maj = 0;
  int64_t short_pins_gpu_local_hash = 0, short_pins_node_local_hash = 0;

  int node_of_gpu(int g) const {
    int gpn = std::max(1, gpus_per_node);
    return g / gpn;
  }
  int node_of_vert(int v) const {
    if (v < 0 || v >= (int)owner.size()) return 0;
    return node_of_gpu(owner[v]);
  }
};

// Build the hierarchical distribution: 1D vertex ownership by contiguous strips,
// majority-pin placement for nets, and bitmasks of shard holders.
Dist distribute_1d(const Hypergraph& h, int gpus, CommLog* comm,
                   int hub_deg = -1, int hub_size = -1, int nodes = 2);

// Propagate ownership and pin locality across coarsening levels.
// Coarse vertex inherits the home GPU of its heaviest fine constituent.
Dist contract_dist(const Hypergraph& h_fine, const Dist& d_fine,
                   const Clustering& c, const Hypergraph& h_coarse,
                   CommLog* comm = nullptr);

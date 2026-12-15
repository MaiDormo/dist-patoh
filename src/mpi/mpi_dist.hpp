#pragma once
// Host-side distributed hypergraph representation and parallel MPI loaders
// (1D vertex blocks, owned small nets <= hub_cap, sharded hubs > hub_cap).
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "serial/hypergraph.hpp"

struct LocalNetSlotIndex {
  std::vector<int64_t> net_ptr;
  std::vector<int> slot_li, slot_j;
};

struct IntSpan {
  const int* ptr = nullptr;
  size_t len = 0;
  size_t size() const { return len; }
  bool empty() const { return len == 0; }
  const int* begin() const { return ptr; }
  const int* end() const { return ptr + len; }
  const int* data() const { return ptr; }
  int operator[](size_t i) const { return ptr[i]; }
};

struct DistGraph {
  int n = 0;
  int n_orig = 0;
  int nnets = 0;
  int rank = 0;
  int nranks = 0;
  MPI_Comm comm = MPI_COMM_WORLD;
  std::shared_ptr<const LocalNetSlotIndex> slot_idx;  // cached inverse of inc; reset when inc changes
  int tau_net = 64;
  int hub_cap = 64;
  bool fanout = true;
  bool unit_net_w = false;
  std::vector<int> v0;  // size nranks+1, rank r owns [v0[r], v0[r+1])
  std::vector<int> vw;
  std::vector<int> comm_id;

  // Global metadata for hyperedges:
  std::vector<int> net_w;
  std::vector<uint32_t> net_size_sharded;  // bit 31 = sharded, bits 0..30 = net_size
  std::vector<uint16_t> net_owner16;
  std::vector<int> net_owner32;

  // Small nets (<= hub_cap) owned by this rank:
  std::vector<int> owned_ids;
  std::vector<int64_t> owned_ptr;
  std::vector<int> owned_data;

  // Sharded hub nets (> hub_cap), local pin shards only:
  std::vector<int> hub_ids;
  std::vector<std::vector<int>> hub_pins;
  // Optional compact rank-local hub metadata (used when global net_size_sharded/net_owner are omitted):
  std::vector<int> hub_size_loc;
  std::vector<int> hub_owner_loc;
  int64_t total_pins_cached = -1;

  // Local vertex -> incident global net IDs:
  std::vector<int64_t> inc_ptr;
  std::vector<int> inc_data;

  // Host ghost partition counts (used by host-vs-GPU parity self-checks):
  std::vector<int64_t> g_ptr;
  std::vector<uint8_t> g0_flat, g1_flat;
  std::vector<int> owned_sig0, owned_sig1;
  std::vector<int> hub_sig0, hub_sig1;

  std::vector<int> part;
  int64_t ints_sent = 0;
  int64_t comm_ints = 0;
  int64_t alltoall_rounds = 0;
  int64_t ghost_msgs = 0;

  inline int net_wt(int e) const {
    if (unit_net_w) return 1;
    return (e >= 0 && e < (int)net_w.size()) ? net_w[e] : 1;
  }
  inline int net_sz(int e) const {
    return (e >= 0 && e < (int)net_size_sharded.size())
               ? (int)(net_size_sharded[e] & 0x7fffffffu)
               : 0;
  }
  inline bool is_sharded(int e) const {
    return (e >= 0 && e < (int)net_size_sharded.size())
               ? ((net_size_sharded[e] & 0x80000000u) != 0)
               : false;
  }
  inline int net_own(int e) const {
    if (!net_owner16.empty())
      return (e >= 0 && e < (int)net_owner16.size()) ? (int)net_owner16[e] : 0;
    return (e >= 0 && e < (int)net_owner32.size()) ? net_owner32[e] : 0;
  }
  void alloc_net_meta(int m, int nr, bool all_unit_w = false) {
    net_size_sharded.assign((size_t)std::max(0, m), 0u);
    if (nr <= 65535) {
      net_owner16.assign((size_t)std::max(0, m), 0u);
      std::vector<int>().swap(net_owner32);
    } else {
      std::vector<uint16_t>().swap(net_owner16);
      net_owner32.assign((size_t)std::max(0, m), 0);
    }
    if (all_unit_w) {
      unit_net_w = true;
      std::vector<int>().swap(net_w);
    } else {
      unit_net_w = false;
      net_w.assign((size_t)std::max(0, m), 1);
    }
  }
  inline void set_net_sharded(int e, bool sh) {
    if (sh) net_size_sharded[(size_t)e] |= 0x80000000u;
    else net_size_sharded[(size_t)e] &= 0x7fffffffu;
  }
  inline void set_net_sz_sharded(int e, int sz, bool sh) {
    uint32_t s = (uint32_t)std::max(0, sz) & 0x7fffffffu;
    net_size_sharded[(size_t)e] = s | (sh ? 0x80000000u : 0u);
  }
  inline void set_net_own(int e, int own) {
    if (!net_owner16.empty()) net_owner16[(size_t)e] = (uint16_t)std::max(0, own);
    else net_owner32[(size_t)e] = own;
  }
  inline void set_net_wt(int e, int w) {
    if (!unit_net_w && e >= 0 && e < (int)net_w.size()) net_w[(size_t)e] = w;
  }
  void compress_net_w() {
    if (unit_net_w) return;
    for (int w : net_w) {
      if (w != 1) return;
    }
    unit_net_w = true;
    std::vector<int>().swap(net_w);
  }

  int inc_verts() const { return inc_ptr.empty() ? 0 : (int)inc_ptr.size() - 1; }
  IntSpan inc_span(int li) const {
    if (li < 0 || li + 1 >= (int)inc_ptr.size()) return {};
    int64_t b = inc_ptr[(size_t)li], e = inc_ptr[(size_t)li + 1];
    return {inc_data.data() + b, (size_t)(e - b)};
  }
  IntSpan owned_span(int i) const {
    if (i < 0 || i + 1 >= (int)owned_ptr.size()) return {};
    int64_t b = owned_ptr[(size_t)i], e = owned_ptr[(size_t)i + 1];
    return {owned_data.data() + b, (size_t)(e - b)};
  }
  void append_owned_net(int e, const int* p, size_t len) {
    if (owned_ptr.empty()) owned_ptr.push_back(0);
    owned_ids.push_back(e);
    owned_data.insert(owned_data.end(), p, p + len);
    owned_ptr.push_back((int64_t)owned_data.size());
  }
  void clear_owned_nets() {
    std::vector<int>().swap(owned_ids);
    std::vector<int64_t>().swap(owned_ptr);
    std::vector<int>().swap(owned_data);
  }
  void clear_inc_and_ghosts() {
    slot_idx.reset();
    std::vector<int64_t>().swap(inc_ptr);
    std::vector<int>().swap(inc_data);
    std::vector<int64_t>().swap(g_ptr);
    std::vector<uint8_t>().swap(g0_flat);
    std::vector<uint8_t>().swap(g1_flat);
    std::vector<int>().swap(owned_sig0);
    std::vector<int>().swap(owned_sig1);
    std::vector<int>().swap(hub_sig0);
    std::vector<int>().swap(hub_sig1);
  }

  bool has_ghost_slot(int li, int j) const {
    return li >= 0 && li + 1 < (int)g_ptr.size() && j >= 0 &&
           (g_ptr[li] + j) < g_ptr[li + 1] &&
           (size_t)(g_ptr[li] + j) < g0_flat.size() &&
           (size_t)(g_ptr[li] + j) < g1_flat.size();
  }
  uint8_t ghost0(int li, int j) const { return g0_flat[(size_t)g_ptr[li] + (size_t)j]; }
  uint8_t ghost1(int li, int j) const { return g1_flat[(size_t)g_ptr[li] + (size_t)j]; }
};

std::vector<int> block_starts(int n, int nranks);
int block_owner(const DistGraph& g, int v);
void alltoallv_ints(DistGraph& g, const std::vector<std::vector<int>>& send,
                    std::vector<std::vector<int>>& recv);
void allgatherv_ints_comm(MPI_Comm comm, const std::vector<int>& local, std::vector<int>& all);
void rebuild_incidence_from_nets(DistGraph& g);

DistGraph slice_hypergraph(const Hypergraph& h, int rank, int nranks, bool fanout,
                           int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
DistGraph load_and_slice_mtx(const std::string& path, int rank, int nranks, bool fanout,
                             int hub_cap, MPI_Comm comm = MPI_COMM_WORLD,
                             bool compact_gpu_meta = false);
DistGraph load_and_slice_mtx_parallel(const std::string& path, int rank, int nranks, bool fanout,
                                      int hub_cap, MPI_Comm comm = MPI_COMM_WORLD,
                                      bool compact_gpu_meta = false);
DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks,
                    bool fanout, int hub_cap, int* fit, MPI_Comm comm = MPI_COMM_WORLD,
                    bool compact_gpu_meta = false);
DistGraph make_hub(int hub_pins, int degree, int rank, int nranks, bool fanout,
                   int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
void apply_weights(DistGraph& g, uint64_t seed, bool random_weights);

// Host reference oracles (used by GPU parity self-checks in apps/eval_gpu.cpp):
DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc = true);
void dedup_compact_nets(DistGraph& g, bool majority_owner = false);
void refresh_ghosts(DistGraph& g, int bins, bool slack_filter);

int64_t global_pins(const DistGraph& g);
int64_t distributed_connectivity(const DistGraph& g, int k);
void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k);

#pragma once
// 1D vertex blocks for the MPI thesis path. Nets above `hub_cap` pins are
// sharded; nets above `tau_net` pins are scored through the capped hub path.
// The two caps are distinct: FEM graphs routinely have every net in 65..4096
// pins and must still be scored exactly.
#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "serial/hypergraph.hpp"

struct TopoComms {
  MPI_Comm parent = MPI_COMM_NULL;
  MPI_Comm node_comm = MPI_COMM_NULL;
  MPI_Comm bridge_comm = MPI_COMM_NULL;
  int node_size = 4;
  int n_nodes = 1;
  int node_id = 0;
  int local_rank = 0;
  int local_size = 1;
  mutable uint64_t nccl_key = 0;
  mutable int nccl_state = 0;  // 0=uninit, 1=ready, -1=unavailable
  ~TopoComms();
};



struct LocalNetSlotIndex {
  bool use_local = false;
  std::vector<int> net_ptr, slot_li, slot_j;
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

struct DistNetDir {
  bool active = false;
  bool unit_w = true;
  int nnets = 0;
  int rank = 0;
  int nranks = 1;
  std::vector<uint32_t> home_sz_sh;
  std::vector<uint16_t> home_own16;
  std::vector<int> home_own32;
  std::vector<int> home_w;
  uint32_t cap = 0;
  std::vector<int> c_key; // cache keys
  std::vector<uint32_t> c_sz_sh; // cache packed sizes + sharded flags
  std::vector<uint16_t> c_own16; // cache net owners
  std::vector<int> c_own32;
  std::vector<int> c_w; // cache weights

  static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }
  inline uint32_t slot_of(int e) const {
    if ((uint32_t)e >= (uint32_t)nnets || cap == 0) return UINT32_MAX;
    uint32_t idx = (uint32_t)(((uint64_t)mix32((uint32_t)e) * (uint64_t)cap) >> 32);
    for (uint32_t step = 0; step < cap; ++step) {
      int k = c_key[(size_t)idx];
      if (k == e) return idx;
      if (k < 0) return UINT32_MAX;
      if (++idx == cap) idx = 0;
    }
    return UINT32_MAX;
  }
  inline int size(int e) const {
    if ((uint32_t)e >= (uint32_t)nnets) return 0;
    if ((e % nranks) == rank) return (int)(home_sz_sh[(size_t)(e / nranks)] & 0x7fffffffu);
    uint32_t s = slot_of(e);
    return s != UINT32_MAX ? (int)(c_sz_sh[(size_t)s] & 0x7fffffffu) : 0;
  }
  inline bool sharded(int e) const {
    if ((uint32_t)e >= (uint32_t)nnets) return false;
    if ((e % nranks) == rank) return (home_sz_sh[(size_t)(e / nranks)] & 0x80000000u) != 0;
    uint32_t s = slot_of(e);
    return s != UINT32_MAX ? ((c_sz_sh[(size_t)s] & 0x80000000u) != 0) : false;
  }
  inline int owner(int e) const {
    if ((uint32_t)e >= (uint32_t)nnets) return 0;
    if ((e % nranks) == rank) {
      size_t hi = (size_t)(e / nranks);
      return !home_own16.empty() ? (int)home_own16[hi] : home_own32[hi];
    }
    uint32_t s = slot_of(e);
    if (s == UINT32_MAX) return 0;
    return !c_own16.empty() ? (int)c_own16[(size_t)s] : c_own32[(size_t)s];
  }
  inline int weight(int e) const {
    if (unit_w || (uint32_t)e >= (uint32_t)nnets) return 1;
    if ((e % nranks) == rank) return home_w[(size_t)(e / nranks)];
    uint32_t s = slot_of(e);
    return s != UINT32_MAX ? c_w[(size_t)s] : 1;
  }
  int64_t bytes() const {
    int64_t b = (int64_t)(home_sz_sh.capacity() + c_sz_sh.capacity() + c_key.capacity()) * 4;
    b += (int64_t)(home_own16.capacity() + c_own16.capacity()) * 2;
    b += (int64_t)(home_own32.capacity() + c_own32.capacity() + home_w.capacity() + c_w.capacity()) * 4;
    return b;
  }
  void clear_cache() {
    cap = 0;
    std::vector<int>().swap(c_key);
    std::vector<uint32_t>().swap(c_sz_sh);
    std::vector<uint16_t>().swap(c_own16);
    std::vector<int>().swap(c_own32);
    std::vector<int>().swap(c_w);
  }
  void clear() {
    active = false;
    unit_w = true;
    nnets = 0;
    std::vector<uint32_t>().swap(home_sz_sh);
    std::vector<uint16_t>().swap(home_own16);
    std::vector<int>().swap(home_own32);
    std::vector<int>().swap(home_w);
    clear_cache();
  }
};

// Dense 3-zone per-rank net IDs [0..n_owned) owned, [..+n_rem_small) remote small,
// [..n_loc) local sharded hubs. Avoids O(nnets) allocations & DistNetDir probes in hot loops.
struct LocalNetMeta {
  bool active = false;
  bool unit_w = true;
  int n_owned = 0;
  int n_rem_small = 0;
  int n_loc = 0;
  std::vector<int> loc_gid;         // size n_loc: le -> global net e
  std::vector<uint32_t> loc_sz_sh;  // size n_loc: bit 31 sharded, bits 0..30 size
  std::vector<uint16_t> loc_own16;  // size n_loc (if nranks <= 65535)
  std::vector<int> loc_own32;       // size n_loc (if nranks > 65535)
  std::vector<int> loc_wt;          // size n_loc (when !unit_w)
  std::vector<int> hub_loc;         // size hub_ids.size(): hub slot i -> le
  std::vector<int> inc_loc;         // parallel to inc_data: local net id le in [0..n_loc)
  uint32_t cap = 0;                 // open-addressed gid -> le map of size O(n_loc)
  std::vector<int> map_key;
  std::vector<int> map_val;

  inline int find_loc(int gid) const {
    if (!active || cap == 0 || gid < 0) return -1;
    uint32_t idx = (uint32_t)(((uint64_t)DistNetDir::mix32((uint32_t)gid) * (uint64_t)cap) >> 32);
    for (uint32_t step = 0; step < cap; ++step) {
      int k = map_key[(size_t)idx];
      if (k == gid) return map_val[(size_t)idx];
      if (k < 0) return -1;
      if (++idx == cap) idx = 0;
    }
    return -1;
  }
  inline int size(int le) const {
    return (le >= 0 && le < n_loc) ? (int)(loc_sz_sh[(size_t)le] & 0x7fffffffu) : 0;
  }
  inline bool sharded(int le) const {
    return (le >= 0 && le < n_loc) ? ((loc_sz_sh[(size_t)le] & 0x80000000u) != 0) : false;
  }
  inline int owner(int le) const {
    if (le < 0 || le >= n_loc) return 0;
    return !loc_own16.empty() ? (int)loc_own16[(size_t)le] : loc_own32[(size_t)le];
  }
  inline int weight(int le) const {
    if (unit_w || le < 0 || le >= n_loc) return 1;
    return loc_wt[(size_t)le];
  }
  int64_t bytes() const {
    int64_t b = (int64_t)(loc_gid.capacity() + loc_sz_sh.capacity() + loc_own32.capacity() +
                          loc_wt.capacity() + hub_loc.capacity() + inc_loc.capacity() +
                          map_key.capacity() + map_val.capacity()) * 4;
    b += (int64_t)loc_own16.capacity() * 2;
    return b;
  }
  void clear() {
    active = false;
    unit_w = true;
    n_owned = n_rem_small = n_loc = 0;
    cap = 0;
    std::vector<int>().swap(loc_gid);
    std::vector<uint32_t>().swap(loc_sz_sh);
    std::vector<uint16_t>().swap(loc_own16);
    std::vector<int>().swap(loc_own32);
    std::vector<int>().swap(loc_wt);
    std::vector<int>().swap(hub_loc);
    std::vector<int>().swap(inc_loc);
    std::vector<int>().swap(map_key);
    std::vector<int>().swap(map_val);
  }
};

struct DistGraph {
  int n = 0;
  int n_orig = 0;  // original finest-level vertex count |V_0| for level-normalized scoring
  int nnets = 0;
  int rank = 0;
  int nranks = 0;
  MPI_Comm comm = MPI_COMM_WORLD;
  std::shared_ptr<TopoComms> topo;
  std::shared_ptr<const LocalNetSlotIndex> slot_idx;  // cached inverse of inc; reset when inc changes
  int tau_net = 64;
  int hub_cap = 64;
  int node_size = 4;
  bool topo_agg = false;
  bool topo_dedup = false;
  bool cuda_mpi = false;
  bool gpu_contract = false;
  bool local_net_ids = false;
  int rma_a2a = -1;
  bool fanout = true;
  bool dist_net_meta = false;
  bool unit_net_w = false;
  std::vector<int> v0;  // size nranks+1, rank r owns [v0[r], v0[r+1])
  std::vector<int> vw;
  std::vector<int> comm_id;  // optional Louvain community labels for community-restricted coarsening (i.e. two vertices with commi_id different are forbidden to merge)

  //Global Metadata for hyperedges: 
  std::vector<int> net_w; //weight
  std::vector<uint32_t> net_size_sharded;  // bit 31 = sharded, bits 0..30 = net_size
  // owner 16 / 32 which rank own it's value (uses half ram if ranks are below 65535)
  std::vector<uint16_t> net_owner16;
  std::vector<int> net_owner32;
  DistNetDir net_dir; // Optional RAM-saver (--dist-net-meta 1) so you don't replicate O(nnets)
                      // arrays on every rank
  LocalNetMeta loc_meta;
  //Small nets <= hub_cap (in this case 64)
  std::vector<int> owned_ids; //global id of the net
  std::vector<int64_t> owned_ptr; // slice of owned data
  std::vector<int> owned_data; // the vertex ids (pins) inside those owned nets
  // Hub net >  hub_cap (64)
  std::vector<int> hub_ids; // global id of the hub net
  std::vector<std::vector<int>> hub_pins; // only the pin inside it's rank
  
  //incidence list: local (to this rank) vertices -> nets
  std::vector<int64_t> inc_ptr;  // local vertices only, index v - v0[rank]
  std::vector<int> inc_data; // holds global net (also hubs) ids touching those local vertices
  
  // g -> ghost partition counts, 
  // sig -> sigma0/sigma1 ("how many pins of net e are currently in partition 0 / partition 1")
  std::vector<int> g_ptr; // mirrors inc_ptr
  std::vector<uint8_t> g0_flat, g1_flat; // mirrors inc_data (exact same length as inc_data)
  std::vector<int> owned_sig0, owned_sig1; // Exact for small net (owned_ids[])
  std::vector<int> hub_sig0, hub_sig1; // Exact global for hub (hub_ids[]) (summed across ranks)

  inline int net_wt(int e) const {
    if (net_dir.active) return net_dir.weight(e);
    if (unit_net_w) return 1;
    return (e >= 0 && e < (int)net_w.size()) ? net_w[e] : 1;
  }
  inline int net_sz(int e) const {
    if (net_dir.active) return net_dir.size(e);
    return (e >= 0 && e < (int)net_size_sharded.size())
               ? (int)(net_size_sharded[e] & 0x7fffffffu)
               : 0;
  }
  inline bool is_sharded(int e) const {
    if (net_dir.active) return net_dir.sharded(e);
    return (e >= 0 && e < (int)net_size_sharded.size())
               ? ((net_size_sharded[e] & 0x80000000u) != 0)
               : false;
  }
  inline int net_own(int e) const {
    if (net_dir.active) return net_dir.owner(e);
    if (!net_owner16.empty())
      return (e >= 0 && e < (int)net_owner16.size()) ? (int)net_owner16[e] : 0;
    return (e >= 0 && e < (int)net_owner32.size()) ? net_owner32[e] : 0;
  }
  void alloc_net_meta(int m, int nr, bool all_unit_w = false) {
    net_dir.clear();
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
    // Do not touch unit_net_w while weights live in net_dir (host net_w is freed).
    if (unit_net_w || net_dir.active) return;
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
  IntSpan loc_span(int li) const {
    if (li < 0 || li + 1 >= (int)inc_ptr.size()) return {};
    int64_t b = inc_ptr[(size_t)li], e = inc_ptr[(size_t)li + 1];
    const int* base = loc_meta.active ? loc_meta.inc_loc.data() : inc_data.data();
    return {base + b, (size_t)(e - b)};
  }
  inline int loc_net_sz(int id) const {
    return loc_meta.active ? loc_meta.size(id) : net_sz(id);
  }
  inline int loc_net_wt(int id) const {
    return loc_meta.active ? loc_meta.weight(id) : net_wt(id);
  }
  inline bool loc_is_sharded(int id) const {
    return loc_meta.active ? loc_meta.sharded(id) : is_sharded(id);
  }
  inline int loc_gid_of(int id) const {
    return (loc_meta.active && id >= 0 && id < loc_meta.n_loc) ? loc_meta.loc_gid[(size_t)id] : id;
  }
  inline int loc_net_gid(int id) const { return loc_gid_of(id); }
  inline int loc_n_nets() const {
    return loc_meta.active ? loc_meta.n_loc : nnets;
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
    loc_meta.clear();
    std::vector<int64_t>().swap(inc_ptr);
    std::vector<int>().swap(inc_data);
    std::vector<int>().swap(g_ptr);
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
  uint8_t ghost0(int li, int j) const { return g0_flat[(size_t)g_ptr[li] + j]; }
  uint8_t ghost1(int li, int j) const { return g1_flat[(size_t)g_ptr[li] + j]; }
  std::vector<int> part;
  int64_t ints_sent = 0;
  int64_t comm_ints = 0;
  int64_t intra_node_ints = 0;
  int64_t inter_node_ints = 0;
  int64_t inter_node_bytes = 0;
  int64_t intra_node_msgs = 0;
  int64_t inter_node_msgs = 0;
  int64_t alltoall_rounds = 0;
  int64_t ghost_msgs = 0;
  int64_t peak_bytes = 0;
};

std::vector<int> block_starts(int n, int nranks);
int block_owner(const DistGraph& g, int v);
int64_t pin_bytes(const DistGraph& g);
void note_peak(DistGraph& g);
void trim_host_heap();
void enable_dist_net_meta(DistGraph& g);
void rebuild_local_net_meta(DistGraph& g);
int detect_local_node_size(MPI_Comm comm);
struct NetMsg {
  int key = 0;
  std::vector<int> dest_ranks;
  std::vector<int> payload;
};

void init_topo_comms(DistGraph& g, int node_size, bool topo_agg, bool topo_dedup = false);
void alltoallv_ints(DistGraph& g, const std::vector<std::vector<int>>& send,
                    std::vector<std::vector<int>>& recv);
void alltoallv_net_multicast(DistGraph& g, const std::vector<NetMsg>& msgs,
                             std::vector<std::vector<int>>& recv);

/// Gather variable-length int vectors across `g.comm` into `all`.
/// When `track_comm` is true, adds total received ints to `g.comm_ints`.
/// Stateless communicator overload (for sub-comms without DistGraph metrics).
void allgatherv_ints_comm(MPI_Comm comm, const std::vector<int>& local, std::vector<int>& all);

/// Rebuild local vertex incidence lists (`g.inc`) from `g.owned_pins` and `g.hub_pins`.
void rebuild_incidence_from_nets(DistGraph& g);

DistGraph slice_hypergraph(const Hypergraph& h, int rank, int nranks, bool fanout,
                           int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
/// Load a MatrixMarket file on rank 0 directly to CSC and scatter rank slices.
DistGraph load_and_slice_mtx(const std::string& path, int rank, int nranks, bool fanout,
                             int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
/// Parallel MPI byte-range MatrixMarket loader: each rank reads 1/P of the file and
/// assembles 1/P of the CSC columns without full-graph residency on rank 0.
DistGraph load_and_slice_mtx_parallel(const std::string& path, int rank, int nranks, bool fanout,
                                      int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
// Column-net RMAT. fit=0 and an empty graph when the estimate exceeds 2 GB/rank.
DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks,
                    bool fanout, int hub_cap, int* fit, MPI_Comm comm = MPI_COMM_WORLD);
// One sharded hub, or one vertex of the given degree (size-2 nets), or both.
DistGraph make_hub(int hub_pins, int degree, int rank, int nranks, bool fanout,
                   int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
void apply_weights(DistGraph& g, uint64_t seed, bool random_weights);
// Rewrite pins through map (-1 drops). New vertex blocks are v0_new.
// vw_new is replicated, size n_new.
DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc = true);

// Losslessly merge parallel hyperedges with identical coarse pin sets and compact nnets.
void dedup_compact_nets(DistGraph& g, bool majority_owner = false);

void refresh_ghosts(DistGraph& g, int bins, bool slack_filter);

int64_t global_pins(const DistGraph& g);
int distributed_connectivity(const DistGraph& g, int k);
void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k);

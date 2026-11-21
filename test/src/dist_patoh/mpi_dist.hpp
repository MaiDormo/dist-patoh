#pragma once
// 1D vertex blocks for the MPI thesis path. Nets above `hub_cap` pins are
// sharded; nets above `tau_net` pins are scored through the capped hub path.
// The two caps are distinct: FEM graphs routinely have every net in 65..4096
// pins and must still be scored exactly.
#include <mpi.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hypergraph.hpp"

struct TopoComms {
  MPI_Comm parent = MPI_COMM_NULL;
  MPI_Comm node_comm = MPI_COMM_NULL;
  MPI_Comm bridge_comm = MPI_COMM_NULL;
  int node_size = 4;
  int n_nodes = 1;
  int node_id = 0;
  int local_rank = 0;
  int local_size = 1;
  ~TopoComms();
};

struct RunOpts {
  // --- Core Problem ---
  int k = 2;
  double eps = 0.05;
  uint64_t seed = 1;
  int v_fold = 320;
  int core = 320;
  int nseeds = 64;
  int rounds = 20;
  int frontier = 64;
  int tau_net = 64;    // largest net scored exactly during coarsening
  int hub_cap = 64;    // largest net stored whole on one rank; above this, shard
  int node_size = 4;   // ranks per simulated NVLink node
  int bins = 2;
  double localize_mb = 1.5;

  // --- Coarsening ---
  bool fallback = true;
  bool hub_fallback = false;  // pack hub-only vertices with isolates (power-law safety net)
  bool stall_fallback = false; // pack all remaining roots only when a level stalls
  bool isolates = true;
  bool flow = true;
  bool slack_filter = true;
  bool fanout = true;
  bool random_weights = false;
  bool scale_hubs = false;
  double merge_frac = 0;           // 0 = no limit on rated joins
  std::string cmax_mode = "fixed"; // fixed | level
  std::string coarsen = "heavy";   // heavy | lsh | ldh | match | agg | lp
  std::string schema = "central";  // central | owner | net | twostage
  int score_buckets = 1;           // owner/twostage: global score-order buckets
  bool star_absorb = false;        // owner: sinks absorb many sources up to c_max
  bool spoke_contract = false;     // pre-contract degree-1 hub leaves
  int locality_boost = 0;          // per-mille score boost for same-node targets
  int central_below = 0;           // switch to rank-0 matching below this |V|
  int hub_vote = 0;                // 1 = local capped voting on hub nets
  int hub_anchor_k = 0;            // >0 = global K anchors per hub, agreed by Allreduce
  int hub_sample = 256;            // pins sampled per hub for voting
  int node_local_rounds = 2;       // twostage: pair inside a node first

  // --- Refinement ---
  std::string refine = "impulse";  // impulse | fm | hybrid | jet_par
  std::string seam = "full";       // full | column | seam

  // --- Topology / Multi-Node & Architectural Extensions ---
  int eff_res = 0;                 // >0: K Rademacher probes for Jacobi effective-resistance weighting
  double eff_res_alpha = 4.0;      // resistance stretch penalty multiplier
  int eff_res_iters = 6;           // Jacobi smoothing iterations (no global orthogonalization)
  bool twohop_dist = false;        // distributed degree-1 hub-leaf pairing on net owner
  bool hub_chunk = false;          // HyperG-style affinity-sorted balanced chunking for residual hubs
  bool deep_mgp = false;           // Deep Multilevel interleaved bisection + MPI_Comm_split
  int deep_split_mult = 160;       // split threshold = max(core, deep_split_mult * nranks)
  bool topo_agg = false;           // 2-level intra-node aggregation in alltoallv_ints
  bool flow_corridor = false;      // hub-capped bounded-corridor Sync Wave Push-Relabel + piercing
  int flow_corr_max_v = 20000;     // max vertices in bounded corridor
  int flow_corr_tau = 64;          // skip BFS expansion across nets larger than this
  int vcycles = 1;                 // >1: iterated cut-preserving V-cycles
  int overlay = 0;                 // >1: K-SpecPart connected-tuple consensus super-hypergraph
  bool kway_vol_polish = false;    // post-RB mid/coarse direct k-way volume+connectivity polish
  int64_t sim_hbm_mb = 0;          // >0: simulated per-GPU HBM cap (triggers host-RAM stack offloading)
  bool preserve_part = false;      // internal: forbid cross-part merges during iterated V-cycles

  // --- Round 2 Structural & Multi-Node Extensions ---
  bool net_dedup = false;          // lossless parallel-hyperedge merge + nnets compaction
  bool det_jet = false;            // deterministic conflict-free prefix-exact all-net Jet refinement
  bool eject_chain = false;        // balanced zero-sum boundary swap/ejection chains
  bool topo_dedup = false;         // node-leader deduplicated 2-level collectives + delta/FOR wire compression
  double topo_alpha = 1.0;         // asymmetric inter-node SOED weight (>= 1.0) in k-way polish
  bool topo_map = false;           // quotient part-to-node slot optimizer reducing inter-node SOED
  bool twin_contract = false;      // distributed structural twin vertex contraction
  int minhash_chunk = 0;           // >0: K-hash weighted MinHash affinity inside --hub-chunk

  // --- Runtime, Scalability & CUDA Controls ---
  int flow_corr_max_n = 0;          // >0: run whfc_corridor_flow_refine only when fine.n <= flow_corr_max_n
  int polish_max_n = -1;            // >=0: gate serial_polish to fine.n <= polish_max_n (when localize_mb allows)
  int jet_patience = 0;             // >0: early-stop jet_par_refine after K non-improving greedy/stall rounds
  int jet_fine_rounds = 0;          // >0: cap jet_par_refine rounds on large fine levels (g.n > core * 32)
  bool parallel_fold_seeds = false; // distribute fold_solve nseeds across all g.nranks
  int64_t fold_flow_max_pins = -1;  // >=0: skip serial flow_refine above this pin count in fold_solve/polish
#ifdef DIST_BENCHMARK
  bool profile_levels = false;      // compile-time benchmark default: zero per-level telemetry
#else
  bool profile_levels = true;       // emit per-level LEVEL telemetry rows via if-constexpr path
#endif
  double min_shrink_pct = 0.0;      // >0: stop coarsen tail after 2 consecutive levels shrink < min_shrink_pct (level >= 4)
  int band_polish_max_v = 0;        // >0: use sparse boundary-band FM polish up to this many band vertices
  bool skip_jet_on_polish = false;  // skip jet_par_refine when serial/band FM polish runs on a level
  int use_cuda = -1;                // -1: auto (when DIST_MPI_CUDA + device), 0: force CPU, 1: enable CUDA
  bool gpu_persist = false;         // keep GPU parent/weight & pinned staging across coarsening passes
  bool cuda_mpi = false;            // route MPI_Alltoallv through GPU buffers via CUDA-aware MPI (UCX)
  bool jet_oracle = false;          // boundary-restricted Jet move ordering & rebalance fragility oracle
  bool louvain_comm = false;        // parallel bipartite Louvain community-restricted coarsening (Mt-KaHyPar style)
  double louvain_penalty = 0.0;     // 0.0: hard same-community wall; >0: cross-community score multiplier (e.g. 0.25)
  int louvain_delay = 0;            // >=0: compute Louvain communities at this coarsening level (0 = finest)
  bool init_sssp = false;           // include 2-source farthest-pair weighted SSSP seeds in fold initial partitioning
  int gpu_hub_sample = 0;           // >0: sample up to K pins per sharded hub net (<= n/4) for distributed GPU coarsening
  bool gpu_deep = false;            // continue distributed coarsening on GPUs via hub sampling when small nets stall
  bool compact_stack = true;        // compact inactive V-cycle stack frames (flat CSR + drop inc/g0/g1/slot_idx)
  bool dist_fold = false;           // distributed coarsest bisection across ranks/GPUs instead of Rank-0 gather_graph
  int dist_fold_min_n = 32768;      // use distributed coarsest bisection above this vertex count
  std::string dist_fold_mode = "ml";    // ml | wave | gggp (distributed coarsest strategy)
  int dist_fold_exact = 1;          // dist-fold coarsening: exact 2-hop heavy-edge rating over owned nets <= tau_net
  bool star_sink_role = false;      // Option A: deterministic alternating sink role for star_absorb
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
  int proj_cut = -1;
  double ms = 0;
  int n_out = 0;
  int max_cluster_w = 0;
  int heavy_root = -1;
  int rated_merges = 0;
  int fallback_merges = 0;
  int hub_only = 0;
  int unmatched_connected = 0;
  int intra_node_merges = 0;
  int inter_node_merges = 0;
};

struct RunResult {
  int cut = -1;
  int64_t comm_vol = -1;
  int64_t inter_node_soed = -1;
  double imb = 1;
  int balanced = 0;
  int n = 0;
  int coarse_n = 0;
  int64_t ms_total = 0, ms_coarsen = 0, ms_fold = 0, ms_local = 0, ms_refine = 0;
  int64_t max_pins = 0;
  int64_t max_net_stored = 0;
  int64_t peak_bytes = 0;
  int64_t peak_rss_bytes = 0;
  int64_t peak_device_bytes = 0;
  int64_t offload_bytes = 0;
  int64_t band_bytes = 0;
  int64_t ghost_msgs = 0;
  int64_t ints_sent = 0;
  int64_t comm_ints = 0;
  int64_t intra_node_ints = 0;
  int64_t inter_node_ints = 0;
  int64_t total_inter_node_ints = 0;
  int64_t inter_node_bytes = 0;
  int64_t intra_node_msgs = 0;
  int64_t inter_node_msgs = 0;
  int64_t total_inter_node_msgs = 0;
  int64_t alltoall_rounds = 0;
  int64_t bins_thread = 0;
  int64_t bins_warp = 0;
  int64_t bins_cta = 0;
  int64_t max_cta_pins = 0;
  int64_t migrate = 0;
  double seam_frac = 0;
  int hub_whole = 0;
  int fit = 1;
  uint64_t hash = 0;
  int ok = 0;
  std::vector<int> part;
  std::vector<DistLevelRow> levels;
};

struct LocalNetSlotIndex {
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
  bool fanout = true;
  std::vector<int> v0;  // size nranks+1, rank r owns [v0[r], v0[r+1])
  std::vector<int> vw;
  std::vector<int> comm_id;  // optional Louvain community labels for community-restricted coarsening
  std::vector<int> net_w;
  std::vector<int> net_size;
  std::vector<int> net_owner;
  std::vector<char> sharded;
  std::vector<int> owned_ids;
  std::vector<int64_t> owned_ptr;
  std::vector<int> owned_data;
  std::vector<int> hub_ids;
  std::vector<std::vector<int>> hub_pins;
  std::vector<int64_t> inc_ptr;  // local vertices only, index v - v0[rank]
  std::vector<int> inc_data;
  std::vector<int> g_ptr;
  std::vector<uint8_t> g0_flat, g1_flat;
  std::vector<int> owned_sig0, owned_sig1;
  std::vector<int> hub_sig0, hub_sig1;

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
int64_t device_level_bytes(const DistGraph& g);
int64_t current_vmhwm_bytes();
void note_peak(DistGraph& g);
void trim_host_heap();
void print_dist_mem_audit(const DistGraph& g, const char* tag);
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
void allgatherv_ints(DistGraph& g, const std::vector<int>& local, std::vector<int>& all,
                     bool track_comm = true);

/// Stateless communicator overload (for sub-comms without DistGraph metrics).
void allgatherv_ints_comm(MPI_Comm comm, const std::vector<int>& local, std::vector<int>& all);

/// Gather variable-length int buffers onto rank 0 of `comm`.
void gatherv_ints_root(MPI_Comm comm, const std::vector<int>& local,
                       std::vector<int>& all_on_root);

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
DistGraph make_random(int n, int avg, uint64_t seed, int rank, int nranks,
                      bool fanout, int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);

void apply_weights(DistGraph& g, uint64_t seed, bool random_weights);
int64_t total_weight(const DistGraph& g);
int c_max_of(int64_t total_w);

// Rewrite pins through map (-1 drops). New vertex blocks are v0_new.
// vw_new is replicated, size n_new.
DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc = true);

// Losslessly merge parallel hyperedges with identical coarse pin sets and compact nnets.
void dedup_compact_nets(DistGraph& g);

// Extract induced sub-hypergraph for vertices with side[v] == bit onto sub_comm.
// Renumbers vertices and non-empty surviving nets densely inside sub_comm.
DistGraph extract_subhypergraph_comm(const DistGraph& g, MPI_Comm sub_comm,
                                     const std::vector<int>& side, int bit,
                                     std::vector<int>& out_sub_to_orig);

void refresh_ghosts(DistGraph& g, int bins, bool slack_filter);
int ghost_gain(const DistGraph& g, int v);

/// Host-memory compact representation of an inactive DistGraph stack frame.
/// Flattens owned/hub pin arrays into CSR and drops rebuildable incidence/ghost caches.
struct CompactDistGraph {
  int n = 0;
  int n_orig = 0;
  int nnets = 0;
  int rank = 0;
  int nranks = 0;
  MPI_Comm comm = MPI_COMM_WORLD;
  std::shared_ptr<TopoComms> topo;
  int tau_net = 64;
  int hub_cap = 64;
  int node_size = 4;
  bool topo_agg = false;
  bool topo_dedup = false;
  bool cuda_mpi = false;
  bool fanout = true;
  bool unit_vw = false;
  bool unit_net_w = false;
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
  std::vector<int> v0;
  std::vector<int> vw;
  std::vector<int> net_w;
  std::vector<uint32_t> net_size_sharded;
  std::vector<uint16_t> net_owner16;
  std::vector<int> net_owner32;
  std::vector<int> owned_ids;
  std::vector<int64_t> owned_off;
  std::vector<int> owned_data;
  std::vector<int> hub_ids;
  std::vector<int64_t> hub_off;
  std::vector<int> hub_data;
};

/// Flatten `g` into compact host CSR and release incidence/ghost caches.
CompactDistGraph compact_dist_graph(DistGraph&& g);

/// Restore a compacted DistGraph frame and rebuild local incidence cleanly.
DistGraph restore_dist_graph(CompactDistGraph&& cg);
int64_t global_pins(const DistGraph& g);
void band_of(const DistGraph& g, int& cut_nets, int64_t& band_pins, int64_t& band_bytes);
int distributed_connectivity(const DistGraph& g, int k);
int64_t distributed_comm_volume(const DistGraph& g, int k);
int64_t distributed_inter_node_volume(const DistGraph& g, int k, int node_size);
void bipartite_bin_stats(const DistGraph& g, int64_t& bins_thread, int64_t& bins_warp,
                         int64_t& bins_cta, int64_t& max_cta_pins);
void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k);
bool weights_balanced(const std::vector<int64_t>& w, int64_t total, int k, double eps);
uint64_t hash_part(const std::vector<int>& part);
void storage_stats(const DistGraph& g, int64_t& max_pins, int64_t& max_net_stored,
                   int& hub_whole);

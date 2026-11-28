#pragma once

#include <cstdint>
#include <vector>

struct GpuClusterContext;
struct GpuJetContext;
struct GpuDetJetContext;

// Returns true when built with CUDA support and at least one CUDA device is
// visible to the calling rank. Selects device via local rank env precedence:
// OMPI_COMM_WORLD_LOCAL_RANK > MPI_LOCALRANKID > SLURM_LOCALID.
bool dist_cuda_available();

// Hardware topology probes for capability gating (NVLink P2P + free HBM).
bool dist_cuda_p2p_nvlink_available();
int64_t dist_cuda_free_bytes();

// Persistent per-level GPU CSR cache for cluster_rounds candidate scoring.
struct GpuClusterGraph {
  GpuClusterContext* impl = nullptr;

  GpuClusterGraph() = default;
  ~GpuClusterGraph();
  GpuClusterGraph(const GpuClusterGraph&) = delete;
  GpuClusterGraph& operator=(const GpuClusterGraph&) = delete;

  // Uploads local vertex -> valid small net CSR, net -> pin CSR,
  // precomputed net_add weights, and optional Louvain comm_id once per coarsening level.
  bool upload(int n_total, int loc, int nnets, uint64_t seed,
              const int* v_ptr, const int* v_nets,
              const int* e_ptr, const int* e_pins,
              const int64_t* net_add, const int* comm_id = nullptr);

  // Computes exact best (target[li], score[li]) for 0 <= li < loc when
  // weight[parent[v0 + li]] < c_max. CTA shared-memory overflows and
  // >kCtaPinCap hubs run in k_cluster_propose_global via a sparse-reset HBM
  // hash pool; out_overflow[li] = 1 only triggers if even the pool overflows.
  bool propose(int n_total, int loc, int v0, int c_max,
               const int* parent, const int* weight,
               std::vector<int>& out_target,
               std::vector<int64_t>& out_score,
               std::vector<uint8_t>& out_overflow,
               int comm_pen_q10 = 0,
               bool skip_pw_upload = false,
               bool use_pinned = false);

  bool apply_merges(int n_total, int n_pairs, const int* mv_ids,
                    const int* jn_ids);

  bool patch_proposals(int loc, int count, const int* li_ids,
                       const int* targets, const int64_t* scores);

  // Device-resident owner-pair arbitration (uses cudaMemPool_t + dedicated comm slab).
  bool arb_prepare_and_pack(int rank, int nranks, int n_total, int loc, int v0_lo,
                            int c_max, int node_size, int locality_boost,
                            uint64_t seed, const int* v0_arr, const int* parent,
                            const int* weight, bool skip_pw_upload,
                            bool use_pinned, int pass_id,
                            std::vector<int>& out_send_cnt,
                            std::vector<int>& out_send_buf,
                            int* out_d_sb = nullptr,
                            bool direct_device_buf = false);

  bool arb_arbitrate_incoming(int rank, int nranks, int n_total, int loc, int v0_lo,
                              uint64_t seed, const int* h_recv_buf, int rt_ints,
                              bool recv_on_device, int* d_rb_ptr,
                              std::vector<int>& out_acc_send_cnt,
                              std::vector<int>& out_acc_send_buf,
                              int* out_d_acc_sb = nullptr,
                              bool direct_device_buf = false);

  bool arb_collect_local_pairs(int rank, int nranks, int loc, int v0_lo,
                               const int* h_acc_recv, int rt_ints,
                               bool recv_on_device, int* d_acc_rb_ptr,
                               std::vector<int>& out_mv,
                               std::vector<int>& out_jn);

  bool apply_merges_and_stats(int n_total, int loc, int v0_lo, int n_pairs,
                              const int* mv_ids, const int* jn_ids,
                              bool download_pw, int* out_parent, int* out_weight,
                              int64_t& out_moved_w, int& out_joins);

  bool download_pw(int n_total, int* out_parent, int* out_weight);
};

// Persistent per-level GPU CSR cache for exact saturated ghost_gain scoring
// inside jet_par_refine and resident k-way SHP evaluation.
struct GpuJetGraph {
  GpuJetContext* impl = nullptr;

  GpuJetGraph() = default;
  ~GpuJetGraph();
  GpuJetGraph(const GpuJetGraph&) = delete;
  GpuJetGraph& operator=(const GpuJetGraph&) = delete;

  bool valid_for(int loc, int nnets, int total_inc) const;
  int64_t device_bytes() const;

  bool upload(int loc, int nnets, const int* v_ptr, const int* v_nets,
              const int* net_w);

  bool eval_gains(int loc, int total_inc, const uint8_t* flat_g0,
                  const uint8_t* flat_g1, const uint8_t* part_loc,
                  std::vector<int>& out_gains,
                  std::vector<uint8_t>& out_boundary,
                  bool use_pinned = false,
                  int p_q10 = 1024);

  bool eval_kway_best_moves(int loc, int k, int W2, int loc_nnets,
                            const uint64_t* net_bits, const int* part_loc,
                            int min_gain, std::vector<int>& out_best_to,
                            std::vector<int>& out_best_gain);
};

// Persistent per-wave GPU simulator for deterministic prefix-exact --det-jet passes.
struct GpuDetJetSim {
  GpuDetJetContext* impl = nullptr;

  GpuDetJetSim() = default;
  ~GpuDetJetSim();
  GpuDetJetSim(const GpuDetJetSim&) = delete;
  GpuDetJetSim& operator=(const GpuDetJetSim&) = delete;

  bool upload(int n_nets, int m_cands, const int* sn_ptr, const int* sn_movers,
              const int* sn_s0, const int* sn_s1, const int* sn_w,
              const uint8_t* cand_from);

  bool eval_pass(const uint8_t* alive, std::vector<int>& out_real_gain);
};

// Reusable GPU staging buffers for CUDA-aware MPI_Alltoallv / node_comm exchange.
bool dist_cuda_stage_alltoallv_prep(int st, const int* h_sb, int rt,
                                    int** out_d_sb, int** out_d_rb);
bool dist_cuda_stage_alltoallv_finish(int rt, int* h_rb);
bool dist_cuda_comm_ensure(int st, int rt, int** out_d_sb, int** out_d_rb);
bool dist_cuda_copy_d2d(int* dst, const int* src, int count);
void dist_cuda_sync_device();

// Optional intra-node NCCL P2P communicator helpers (enabled when DIST_MPI_NCCL is built).
bool dist_cuda_nccl_available();
bool dist_cuda_nccl_get_unique_id(uint8_t out_id[128]);
bool dist_cuda_nccl_init_node(uint64_t comm_key, int local_rank, int local_size,
                              const uint8_t id[128]);
bool dist_cuda_nccl_alltoallv(uint64_t comm_key, int local_rank, int local_size,
                              int rank_base, const int* sc, const int* sd,
                              const int* d_sb, const int* rc, const int* rd,
                              int* d_rb);
void dist_cuda_nccl_destroy(uint64_t comm_key);

bool dist_cuda_sort_u64_u32(int count, uint64_t* keys_inout, uint32_t* vals_inout);

// GPU incidence CSR builder: deduplicates & sorts (lv, e) keys using CUB + cudaMemPool_t.
bool dist_cuda_build_inc_from_pairs(int loc, int64_t npairs, const uint64_t* lv_e_pairs,
                                    std::vector<int64_t>& out_inc_ptr,
                                    std::vector<int>& out_inc_data);

// GPU small-net remap + sort/unique + hash64 + majority-owner routing (handles nets len <= 64).
bool dist_cuda_remap_small_owned(int n, int n_new, int nranks, int rank,
                                 bool majority_owner, const int* v0_arr,
                                 const int* map_arr, int n_owned,
                                 const int64_t* owned_ptr, const int* owned_data,
                                 std::vector<int>& out_new_len,
                                 std::vector<uint64_t>& out_hash,
                                 std::vector<int>& out_dest,
                                 std::vector<int64_t>& out_off,
                                 std::vector<int>& out_pins);

// GPU parallel k-way best destination & integer gain evaluator across 2-bit bitplanes (k <= 256).
bool dist_cuda_kway_best_moves(int loc, int k, int W2, int loc_nnets,
                               const int* v_ptr, const int* v_nets,
                               const int* net_wt, const uint64_t* net_bits,
                               const int* part_loc, int min_gain,
                               std::vector<int>& out_best_to,
                               std::vector<int>& out_best_gain);

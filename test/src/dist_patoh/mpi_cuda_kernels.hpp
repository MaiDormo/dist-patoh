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
};

// Persistent per-level GPU CSR cache for exact saturated ghost_gain scoring
// inside jet_par_refine.
struct GpuJetGraph {
  GpuJetContext* impl = nullptr;

  GpuJetGraph() = default;
  ~GpuJetGraph();
  GpuJetGraph(const GpuJetGraph&) = delete;
  GpuJetGraph& operator=(const GpuJetGraph&) = delete;

  bool upload(int loc, int nnets, const int* v_ptr, const int* v_nets,
              const int* net_w);

  bool eval_gains(int loc, int total_inc, const uint8_t* flat_g0,
                  const uint8_t* flat_g1, const uint8_t* part_loc,
                  std::vector<int>& out_gains,
                  std::vector<uint8_t>& out_boundary,
                  bool use_pinned = true,
                  int p_q10 = 1024);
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

// Reusable GPU staging buffers for CUDA-aware MPI_Alltoallv (Track 3B).
bool dist_cuda_stage_alltoallv_prep(int st, const int* h_sb, int rt,
                                    int** out_d_sb, int** out_d_rb);
bool dist_cuda_stage_alltoallv_finish(int rt, int* h_rb);

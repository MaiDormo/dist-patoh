#pragma once
#include <vector>

struct Hypergraph;
struct Sketches;
struct SketchParams;
struct CommLog;

struct Dist;

struct Clustering {
  std::vector<int> fine2coarse;
  int ncoarse = 0;
};

// Verification uses ONLY sketches (no pin access): structural proof that no
// pin lists cross the fabric during bucketing (fig:lshflow).
// Agreement over the F-band_r hashes that the candidate band did NOT use.
int sketch_rest_agree(const Sketches& s, int a, int b, int off, int r);
// Clique check on the non-band remainder (not a star around `rep`): every
// pair of members must agree on >= min_agree of the remaining hashes.
bool verify_group_overlap(const Sketches& s, const std::vector<int>& members,
                          int off, int r, int min_agree);
// Advisory level-dependent weight cap:
//   max(max_vw+1, alpha*W_total/max(|V|/2, coarsen_to)).
// The cap grows with the largest existing cluster; it does NOT guarantee that
// coarsen_to is reached (isolated clusters cannot be matched by similarity).
// See MlStats::coarsest_n for the achieved depth.
int level_cmax(const Hypergraph& h, int coarsen_to, double alpha = 2.0);
// Hard feasibility: no coarse vertex heavier than a legal part (safety α).
//   floor(α * (1+ε) * W / k), at least 1.
int balance_cmax(int total_weight, double eps, int k, double alpha = 0.8);
// Effective cap: min(max(level_cmax, c_max_floor), balance_cmax).
int effective_cmax(const Hypergraph& h, int coarsen_to, int c_max_floor,
                   double eps, int k, double cap_alpha);
Clustering lsh_cluster_level(const Hypergraph& h, const Sketches& s,
                             const SketchParams& p, int c_max,
                             const Dist* dist = nullptr,
                             bool intra_node_only = false);
// Compose fine→mid→coarse into fine→coarse (for duplicate pre-pass + netmatch).
Clustering compose_clustering(const Clustering& fine_to_mid,
                              const Clustering& mid_to_coarse);
Hypergraph contract_hypergraph(const Hypergraph& h, const Clustering& c,
                               CommLog* comm = nullptr,
                               const Dist* dist = nullptr);
// Fallback heavy-connectivity matching for LSH singletons (hub-skewed
// graphs): attach each leftover vertex to the neighboring coarse cluster
// with max shared-net weight w(e)/(|e|-1), greedily by score under c_max.
// One bulk assignment broadcast per level; distributed claim resolution
// needs an atomic protocol (future work -- CPU reference resolves serially).
void fallback_match_singletons(const Hypergraph& h, Clustering& c, int c_max,
                               CommLog* comm, int hub_cap = 64);
// Heavy-connectivity merge of *existing clusters* (not just singletons) when
// LSH + fallback stall above coarsen_to.  PaToH matches any pair; merging two
// clusters that share a net can only reduce that net's pin count, so the
// projected cut never worsens.  Greedy matching by score under a cap that
// doubles when a round makes no progress (last resort before the stall break).
// Returns true if at least one merge happened.
bool match_clusters_at_stall(const Hypergraph& h, Clustering& c, int c_max,
                             int target, int max_rounds, CommLog* comm);
// Pair clusters that are isolated in the quotient (no net touches two
// clusters).  This is the only way to coarsen a star/forest quotient further;
// it preserves the current cut but removes the freedom to place the pair in
// different parts, so it is opt-in and measured.
bool pair_isolated_clusters(const Hypergraph& h, Clustering& c, int c_max,
                            int target, CommLog* comm);
// Net-centric multi-node matching (v2 coarsener): start from identity clusters
// and greedily merge by ABS score sum w(e)/(|e|-1) under c_max. One bulk round
// of proposals; CPU reference resolves serially. Prefer this over LSH on
// sparse/skewed graphs where sketches cost more than pin lists.
Clustering net_match_cluster_level(const Hypergraph& h, int c_max,
                                   CommLog* comm, int hub_cap = 64);

// Stage B: Locality-boosted net-centric proposal matching with a 2-round handshake.
Clustering net_match_handshake_level(const Hypergraph& h, int c_max,
                                     CommLog* comm, const Dist* dist = nullptr,
                                     double nvlink_boost = 0.20,
                                     int hub_cap = 64);

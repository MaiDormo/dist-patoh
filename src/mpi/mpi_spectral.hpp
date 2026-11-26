#pragma once
#include <vector>
#include "mpi/mpi_dist.hpp"

// Compute per-net effective-resistance affinity multipliers using K pure
// Jacobi/Chebyshev smoothing sweeps over 1-hop distributed SpMV (HyperEF/SHyPar).
// Low spectral stretch -> dense intra-cluster net -> higher multiplier.
// High spectral stretch -> sparse bridge/cut net -> lower multiplier (avoid contracting).
std::vector<double> compute_eff_res_multipliers(const DistGraph& g, int iters, double alpha,
                                                uint64_t seed);

// Parallel bipartite star-graph Louvain modularity maximization (Heuer & Schlag / Mt-KaHyPar).
// Returns per-vertex community labels [0..g.n) for community-restricted coarsening, or empty
// if communities are degenerate (>90% singletons or >90% in one mega-community).
std::vector<int> compute_louvain_communities(const DistGraph& g, uint64_t seed,
                                             int max_sweeps = 8);

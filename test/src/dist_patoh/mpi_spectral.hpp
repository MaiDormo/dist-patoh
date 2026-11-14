#pragma once
#include <vector>
#include "mpi_dist.hpp"

// Compute per-net effective-resistance affinity multipliers using K pure
// Jacobi/Chebyshev smoothing sweeps over 1-hop distributed SpMV (HyperEF/SHyPar).
// Low spectral stretch -> dense intra-cluster net -> higher multiplier.
// High spectral stretch -> sparse bridge/cut net -> lower multiplier (avoid contracting).
std::vector<double> compute_eff_res_multipliers(const DistGraph& g, int iters, double alpha,
                                                uint64_t seed);

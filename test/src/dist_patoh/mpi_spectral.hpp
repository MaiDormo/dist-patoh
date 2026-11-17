#pragma once
#include <vector>
#include "mpi_dist.hpp"

// Compute per-net effective-resistance affinity multipliers using K pure
// Jacobi/Chebyshev smoothing sweeps over 1-hop distributed SpMV (HyperEF/SHyPar).
// Low spectral stretch -> dense intra-cluster net -> higher multiplier.
// High spectral stretch -> sparse bridge/cut net -> lower multiplier (avoid contracting).
std::vector<double> compute_eff_res_multipliers(const DistGraph& g, int iters, double alpha,
                                                uint64_t seed);

// One-shot H0 structural vertex oracle: computes scale-normalized anchor
// priorities g.v_prio[v] in [0, 256] and 4D quantized algebraic coordinates
// packed as int16_t[4] inside g.v_coord[v], amortized across all levels.
void init_vertex_oracle_h0(DistGraph& g, int k, uint64_t seed);

inline void unpack_oracle_coord(uint64_t pack, int16_t out[4]) {
  out[0] = (int16_t)(uint16_t)(pack & 0xFFFFULL);
  out[1] = (int16_t)(uint16_t)((pack >> 16) & 0xFFFFULL);
  out[2] = (int16_t)(uint16_t)((pack >> 32) & 0xFFFFULL);
  out[3] = (int16_t)(uint16_t)((pack >> 48) & 0xFFFFULL);
}

inline uint64_t pack_oracle_coord(const int16_t q[4]) {
  return ((uint64_t)(uint16_t)q[0]) |
         (((uint64_t)(uint16_t)q[1]) << 16) |
         (((uint64_t)(uint16_t)q[2]) << 32) |
         (((uint64_t)(uint16_t)q[3]) << 48);
}

#pragma once
#include "mpi/mpi_dist.hpp"

#include <cstdint>
#include <tuple>
#include <vector>

// Synchronous BSP Wave Push-Relabel max-flow solver (GPU/BSP-friendly).
// Returns exact max-flow value s -> t; if out_s_side is non-null, sets 1 for
// vertices in the source-side minimum s-t cut (reachable in final residual graph).
int64_t sync_push_relabel_maxflow(int n, int s, int t,
                                  const std::vector<std::tuple<int, int, int64_t>>& edges,
                                  std::vector<char>* out_s_side = nullptr);

// Hub-capped bounded-corridor WHFC flow + most-balanced-cut piercing refiner.
// Returns number of vertices flipped.
int whfc_corridor_flow_refine(DistGraph& g, const RunOpts& opt);

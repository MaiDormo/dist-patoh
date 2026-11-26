#pragma once
#include "serial/hypergraph.hpp"
#include "mpi/mpi_dist.hpp"

#include <vector>

// Cumulative cut improvement after each move in `order` (entry 0 is 0).
// Matches brute_prefix_deltas: positive means the cut fell.
std::vector<int> impulse_prefix(DistGraph& g, const std::vector<int>& order);

// Global top-q positive-gain moves, peak feasible prefix, monotone stop.
// Returns the number of vertices that changed part.
int impulse_refine(DistGraph& g, const RunOpts& opt);

// Gather, serial FM, optional flow, scatter. Returns 1 if labels changed.
int serial_polish(DistGraph& g, const RunOpts& opt);

// Sparse boundary-band serial FM polish using frozen exterior anchors.
// Returns -1 if boundary exceeds max_band_v (caller can fall back to distributed refine),
// 0 if unchanged / empty band, or 1 if labels improved.
int band_fm_polish(DistGraph& g, const RunOpts& opt, int max_band_v);

// Gather distributed hypergraph topology onto rank 0.
Hypergraph gather_graph(DistGraph& g);

// Gather the level, coarsen it to opt.core with the serial heavy-edge routine,
// run nseeds GHG+FM trials and optional flow, project back, scatter labels.
void fold_solve(DistGraph& g, const RunOpts& opt, int& coarse_n);

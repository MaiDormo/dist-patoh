#pragma once
#include "mpi/mpi_dist.hpp"

// Parallel 64-bucket prefix-scan rebalancer (bisection 0<->1). Returns moved count.
int parallel_64bucket_rebalance(DistGraph& g, const RunOpts& opt);

// True bulk-synchronous Parallel Jet refinement:
// 1) Unconstrained gain evaluation + priority neighbor-conflict suppression
// 2) Parallel 64-bucket prefix-scan rebalancer
// 3) Positive-gain conflict-free afterburner + best balanced rollback
int jet_par_refine(DistGraph& g, const RunOpts& opt);

// Post-RB Direct k-Way Mid/Coarse Volume + Connectivity Polish (supports 2-bit bitplanes & --topo-alpha).
int kway_vol_polish(DistGraph& g, const RunOpts& opt);

// Quotient part-to-node slot optimizer (--topo-map): minimizes inter-node SOED without altering cut/balance.
void topo_map_parts(DistGraph& g, int k, int node_size);

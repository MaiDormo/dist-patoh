#pragma once
#include "mpi_dist.hpp"

// Parallel 64-bucket prefix-scan rebalancer (bisection 0<->1). Returns moved count.
int parallel_64bucket_rebalance(DistGraph& g, const RunOpts& opt);

// True bulk-synchronous Parallel Jet refinement:
// 1) Unconstrained gain evaluation + priority neighbor-conflict suppression
// 2) Parallel 64-bucket prefix-scan rebalancer
// 3) Positive-gain conflict-free afterburner + best balanced rollback
int jet_par_refine(DistGraph& g, const RunOpts& opt);

// Post-RB Direct k-Way Mid/Coarse Volume + Connectivity Polish.
int kway_vol_polish(DistGraph& g, const RunOpts& opt);

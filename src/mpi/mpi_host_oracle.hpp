#pragma once
// Host-side CPU reference oracles and test-only distributed hypergraph helpers
// (used by tests/gpu_self_check.cpp; not linked into the production eval_gpu binary).

#include "mpi/mpi_dist.hpp"
#include "serial/hypergraph.hpp"

#include <cstdint>
#include <vector>

DistGraph slice_hypergraph(const Hypergraph& h, int rank, int nranks, bool fanout,
                           int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);
DistGraph make_hub(int hub_pins, int degree, int rank, int nranks, bool fanout,
                   int hub_cap, MPI_Comm comm = MPI_COMM_WORLD);

DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc = true);
void dedup_compact_nets(DistGraph& g, bool majority_owner = false);
void refresh_ghosts(DistGraph& g, int bins, bool slack_filter);

int64_t distributed_connectivity(const DistGraph& g, int k);
void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k);

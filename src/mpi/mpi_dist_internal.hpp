#pragma once
// Internal helpers shared across the src/mpi/ translation units
// (mpi_dist.cpp, mpi_io.cpp, mpi_generators.cpp, mpi_host_oracle.cpp).

#include "mpi/mpi_dist.hpp"

#include <cstdint>
#include <vector>

namespace mpi_internal {

int64_t mix64(uint64_t x);

void send_ints_chunked(MPI_Comm comm, int dest, int tag, const int* data, int64_t count);
void recv_ints_chunked(MPI_Comm comm, int src, int tag, int* data, int64_t count);
void bcast_ints_chunked(MPI_Comm comm, int root, int* data, int64_t count);

void adopt_small(DistGraph& g, int e, std::vector<int> pins);
void adopt_hub(DistGraph& g, int e, std::vector<int> pins);
void finish_slice(DistGraph& g);

int v0_bin_of(int v, int n, int nbins);
int v0_bin_start(int b, int n, int nbins);
std::vector<int> pin_balanced_v0_from_bins(int n, int nranks, const std::vector<int64_t>& bin_pins);
int balanced_majority_owner_rank(const int* cnt, int nranks, int net_id);
int owner_in_blocks(const std::vector<int>& b0, int nranks, int idx);

void dedup_csc_columns(int nnets, std::vector<int64_t>& e_ptr, std::vector<int>& e_pins);
void unpack_rank_slice(DistGraph& g, const std::vector<int>& recv_buf, bool compact_hub_meta = false);
void assemble_distributed_columns_to_dist_graph(DistGraph& g, const std::vector<int>& c0,
                                                std::vector<int64_t>& loc_e_ptr,
                                                std::vector<int>& loc_e_pins,
                                                bool compact_gpu_meta = false);

}  // namespace mpi_internal

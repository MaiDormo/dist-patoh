#include "mpi/mpi_dist.hpp"
#include "mpi/mpi_dist_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <random>
#include <unistd.h>
#include <vector>

namespace {

void rmat_pair(std::mt19937_64& rng, int scale, int& u, int& v) {
  const double a = 0.57, b = 0.19, c = 0.19;
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  u = v = 0;
  for (int bit = scale - 1; bit >= 0; --bit) {
    double x = unif(rng);
    if (x < a) {
    } else if (x < a + b) {
      v |= 1 << bit;
    } else if (x < a + b + c) {
      u |= 1 << bit;
    } else {
      u |= 1 << bit;
      v |= 1 << bit;
    }
  }
}

int64_t per_rank_ram_budget_bytes(int local_ranks) {
  long pages = ::sysconf(_SC_PHYS_PAGES);
  long page_sz = ::sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_sz > 0) {
    int64_t node_ram = (int64_t)pages * (int64_t)page_sz;
    return std::max<int64_t>(2LL << 30, (node_ram * 3 / 4) / std::max(1, local_ranks));
  }
  return 2LL << 30;
}

}  // namespace

DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks, bool fanout,
                    int hub_cap, int* fit, MPI_Comm comm, bool compact_gpu_meta) {
  DistGraph g;
  g.comm = comm;
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.fanout = fanout;
  if (scale < 1) scale = 1;
  if (scale > 28) scale = 28;
  int64_t n64 = 1LL << scale;
  int local_ranks = 1;
  MPI_Comm c = (comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : comm;
  if (nranks > 1) {
    MPI_Comm shm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(c, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm) == MPI_SUCCESS &&
        shm != MPI_COMM_NULL) {
      MPI_Comm_size(shm, &local_ranks);
      MPI_Comm_free(&shm);
    }
  }
  int64_t est = n64 * 32 + (n64 / std::max(1, nranks)) * (int64_t)std::max(1, avg) * 24;
  int64_t budget = per_rank_ram_budget_bytes(local_ranks);
  int loc_fit = (n64 <= (int64_t)INT_MAX && est <= budget) ? 1 : 0;
  int all_fit = loc_fit;
  if (nranks > 1) {
    MPI_Allreduce(&loc_fit, &all_fit, 1, MPI_INT, MPI_MIN, c);
  }
  if (!all_fit) {
    if (fit) *fit = 0;
    g.n = 0;
    g.v0.assign(nranks + 1, 0);
    return g;
  }
  if (fit) *fit = 1;
  int n = (int)n64;
  g.n = n;
  g.nnets = n;
  g.v0 = block_starts(n, nranks);
  if (!compact_gpu_meta) {
    g.vw.assign(n, 1);
    g.alloc_net_meta(n, nranks, true);
  } else {
    g.unit_net_w = true;
  }

  const std::vector<int>& c0 = g.v0;
  const int c_beg = c0[rank], c_end = c0[rank + 1];
  const int loc_c = std::max(0, c_end - c_beg);

  int64_t each = std::max<int64_t>(1, n64 * std::max(1, avg) / nranks);
  std::mt19937_64 rng(seed + (uint64_t)rank * 0x9e3779b97f4a7c15ull);
  std::vector<std::vector<int>> send(nranks);
  for (int64_t i = 0; i < each; ++i) {
    int u, v;
    rmat_pair(rng, scale, u, v);
    if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
    int dest = mpi_internal::owner_in_blocks(c0, nranks, v);
    send[dest].push_back(v);
    send[dest].push_back(u);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, send, recv);
  std::vector<std::vector<int>>().swap(send);

  std::vector<int64_t> loc_e_ptr((size_t)loc_c + 1, 0);
  for (int q = 0; q < nranks; ++q) {
    const auto& buf = recv[q];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int col = buf[i];
      if (col >= c_beg && col < c_end) loc_e_ptr[(size_t)(col - c_beg + 1)]++;
    }
  }
  for (int le = 0; le < loc_c; ++le) loc_e_ptr[(size_t)le + 1] += loc_e_ptr[(size_t)le];
  std::vector<int> loc_e_pins((size_t)loc_e_ptr[(size_t)loc_c]);
  {
    std::vector<int64_t> fill = loc_e_ptr;
    for (int q = 0; q < nranks; ++q) {
      const auto& buf = recv[q];
      for (size_t i = 0; i + 1 < buf.size(); i += 2) {
        int col = buf[i], row = buf[i + 1];
        if (col >= c_beg && col < c_end) {
          loc_e_pins[(size_t)fill[(size_t)(col - c_beg)]++] = row;
        }
      }
      std::vector<int>().swap(recv[q]);
    }
  }
  std::vector<std::vector<int>>().swap(recv);

  mpi_internal::assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins, compact_gpu_meta);
  return g;
}

#pragma once
#include "mpi/mpi_dist.hpp"

RunResult run_partition(DistGraph g, const RunOpts& opt);

// 0 when every exactness check passed. Rank 0 prints one SELFCHECK line.
int mpi_self_check();

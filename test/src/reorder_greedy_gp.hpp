#pragma once
#include "csr.hpp"

// Cheap stand-in for METIS GP: multi-source BFS growth balancing nnz across
// k parts, then rows ordered part-by-part. Reduces edge-cut on clustered
// matrices without any external dependency.
std::vector<int> reorder_greedy_gp(const CSR& a, int nparts = 8);

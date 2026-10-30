#pragma once
#include "csr.hpp"

std::vector<int> reorder_random(int n, unsigned seed = 12345);
std::vector<int> reorder_degree_sort(const CSR& a);  // ascending nnz(row)

#pragma once
#include "csr.hpp"
#include <vector>

// 1D: rows split evenly across threads (may imbalance nnz).
void spmv_1d(const CSR& a, const double* x, double* y, int nthreads);
// 2D: nnz split evenly via precomputed row boundaries (balance by construction).
void spmv_2d(const CSR& a, const double* x, double* y, int nthreads);

std::vector<int> row_splits_1d(int nrows, int nthreads);
std::vector<int> row_splits_2d(const CSR& a, int nthreads);
void spmv_ref(const CSR& a, const double* x, double* y);  // single-thread check

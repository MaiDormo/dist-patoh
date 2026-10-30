#pragma once
#include "csr.hpp"

// C = A * B, B/C row-major (N x K). K is the tall-skinny width (16/64/128).
void spmm_1d(const CSR& a, const double* B, double* C, int K, int nthreads);
void spmm_2d(const CSR& a, const double* B, double* C, int K, int nthreads);
void spmm_ref(const CSR& a, const double* B, double* C, int K);

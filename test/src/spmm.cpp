#include "spmm.hpp"
#include "spmv.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstring>

void spmm_ref(const CSR& a, const double* B, double* C, int K) {
  for (int i = 0; i < a.nrows; ++i) {
    for (int k = 0; k < K; ++k) C[(size_t)i * K + k] = 0.0;
    for (int t = a.row_ptr[i]; t < a.row_ptr[i + 1]; ++t) {
      double v = a.val[t];
      const double* Brow = &B[(size_t)a.col[t] * K];
      double* Crow = &C[(size_t)i * K];
      for (int k = 0; k < K; ++k) Crow[k] += v * Brow[k];
    }
  }
}

void spmm_1d(const CSR& a, const double* B, double* C, int K, int nthreads) {
  auto splits = row_splits_1d(a.nrows, nthreads);
#pragma omp parallel num_threads(nthreads)
  {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    int r0 = splits[tid], r1 = splits[tid + 1];
    for (int i = r0; i < r1; ++i) {
      double* Crow = &C[(size_t)i * K];
      for (int k = 0; k < K; ++k) Crow[k] = 0.0;
      for (int t = a.row_ptr[i]; t < a.row_ptr[i + 1]; ++t) {
        double v = a.val[t];
        const double* Brow = &B[(size_t)a.col[t] * K];
        for (int k = 0; k < K; ++k) Crow[k] += v * Brow[k];
      }
    }
  }
}

void spmm_2d(const CSR& a, const double* B, double* C, int K, int nthreads) {
  auto splits = row_splits_2d(a, nthreads);
#pragma omp parallel num_threads(nthreads)
  {
#ifdef _OPENMP
    int tid = omp_get_thread_num();
#else
    int tid = 0;
#endif
    int r0 = splits[tid], r1 = splits[tid + 1];
    for (int i = r0; i < r1; ++i) {
      double* Crow = &C[(size_t)i * K];
      for (int k = 0; k < K; ++k) Crow[k] = 0.0;
      for (int t = a.row_ptr[i]; t < a.row_ptr[i + 1]; ++t) {
        double v = a.val[t];
        const double* Brow = &B[(size_t)a.col[t] * K];
        for (int k = 0; k < K; ++k) Crow[k] += v * Brow[k];
      }
    }
  }
}

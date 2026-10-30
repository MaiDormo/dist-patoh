#include "spmv.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

std::vector<int> row_splits_1d(int nrows, int nthreads) {
  std::vector<int> s(nthreads + 1);
  for (int t = 0; t <= nthreads; ++t) s[t] = (int64_t)nrows * t / nthreads;
  return s;
}

std::vector<int> row_splits_2d(const CSR& a, int nthreads) {
  std::vector<int> s(nthreads + 1, 0);
  int64_t total = a.nnz();
  int r = 0;
  s[0] = 0;
  for (int t = 1; t < nthreads; ++t) {
    int64_t goal = total * t / nthreads;
    while (r < a.nrows && a.row_ptr[r] < goal) ++r;
    // snap to nearest row boundary
    if (r > s[t - 1] + 1 && r < a.nrows) {
      int64_t lo = a.row_ptr[r - 1], hi = a.row_ptr[r];
      if (hi - goal > goal - lo) --r;
    }
    s[t] = r;
  }
  s[nthreads] = a.nrows;
  return s;
}

void spmv_ref(const CSR& a, const double* x, double* y) {
  for (int i = 0; i < a.nrows; ++i) {
    double s = 0;
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) s += a.val[k] * x[a.col[k]];
    y[i] = s;
  }
}

void spmv_1d(const CSR& a, const double* x, double* y, int nthreads) {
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
      double s = 0;
      const int* cols = &a.col[a.row_ptr[i]];
      const double* vals = &a.val[a.row_ptr[i]];
      int len = a.row_ptr[i + 1] - a.row_ptr[i];
      for (int k = 0; k < len; ++k) s += vals[k] * x[cols[k]];
      y[i] = s;
    }
  }
}

void spmv_2d(const CSR& a, const double* x, double* y, int nthreads) {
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
      double s = 0;
      const int* cols = &a.col[a.row_ptr[i]];
      const double* vals = &a.val[a.row_ptr[i]];
      int len = a.row_ptr[i + 1] - a.row_ptr[i];
      for (int k = 0; k < len; ++k) s += vals[k] * x[cols[k]];
      y[i] = s;
    }
  }
}

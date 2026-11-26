#include "io/bench_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  if (n % 2 == 1) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0;
  for (double x : v) s += x;
  return s / v.size();
}

double stdev_of(const std::vector<double>& v, double mean) {
  if (v.size() < 2) return 0.0;
  double s = 0;
  for (double x : v) s += (x - mean) * (x - mean);
  return std::sqrt(s / (v.size() - 1));
}

std::vector<double> bench_fn(std::function<void()> fn, int warmup, int reps) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> ts;
  ts.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    double t0 = now_sec();
    fn();
    double t1 = now_sec();
    ts.push_back(t1 - t0);
  }
  return ts;
}

double spmv_bytes(const int64_t nnz, int nrows) {
  // val(8B) + col(4B) + x-load(8B per nnz, cached imperfectly) + y R/W
  return (double)nnz * 20.0 + (double)nrows * 16.0;
}

double spmm_bytes(const int64_t nnz, int nrows, int K) {
  // A stream + K x-vector loads per nnz + B/C row traffic
  return (double)nnz * (12.0 + 8.0 * K) + (double)nrows * K * 16.0;
}

std::string cpu_info_brief() {
#ifdef _OPENMP
  int n = omp_get_max_threads();
#else
  int n = 1;
#endif
  char buf[256];
  snprintf(buf, sizeof(buf), "omp_max_threads=%d", n);
  return std::string(buf);
}

void print_env_header() {
  int n = 1;
#ifdef _OPENMP
  n = omp_get_max_threads();
  printf("[env] OpenMP max_threads=%d procs=%d\n", n, omp_get_num_procs());
#else
  printf("[env] OpenMP disabled\n");
#endif
  const char* bind = getenv("OMP_PROC_BIND");
  const char* places = getenv("OMP_PLACES");
  printf("[env] OMP_PROC_BIND=%s OMP_PLACES=%s\n", bind ? bind : "(unset)",
         places ? places : "(unset)");
}

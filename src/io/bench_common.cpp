#include "io/bench_common.hpp"
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

void print_env_header() {
#ifdef _OPENMP
  int n = omp_get_max_threads();
  printf("[env] OpenMP max_threads=%d procs=%d\n", n, omp_get_num_procs());
#else
  printf("[env] OpenMP disabled\n");
#endif
  const char* bind = getenv("OMP_PROC_BIND");
  const char* places = getenv("OMP_PLACES");
  printf("[env] OMP_PROC_BIND=%s OMP_PLACES=%s\n", bind ? bind : "(unset)",
         places ? places : "(unset)");
}

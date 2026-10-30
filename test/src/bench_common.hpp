#pragma once
#include <chrono>
#include <functional>
#include <string>
#include <vector>

inline double now_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

double median_of(std::vector<double> v);
double mean_of(const std::vector<double>& v);
double stdev_of(const std::vector<double>& v, double mean);

// Time fn() reps times (after warmup reps). Returns per-call times in seconds.
std::vector<double> bench_fn(std::function<void()> fn, int warmup, int reps);

// Bytes moved by one SpMV (CSR + x + y), for GB/s reporting.
double spmv_bytes(const int64_t nnz, int nrows);
// Bytes moved by one SpMM with dense B/C of width K (row-major).
double spmm_bytes(const int64_t nnz, int nrows, int K);

std::string cpu_info_brief();
void print_env_header();

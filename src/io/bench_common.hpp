#pragma once
#include <chrono>

// Return monotonic wall time in seconds.
inline double now_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Print OpenMP thread configuration to stdout.
void print_env_header();

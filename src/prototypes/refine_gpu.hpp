#pragma once

#include <cstdint>
#include <string>

struct GpuGainReport {
  int available = 0;
  int mismatches = 0;
  int n_active = 0;
  double cpu_ms = 0;
  double gpu_ms = 0;
  std::string device;
  std::string note;
};

// Best-destination connectivity gain for every active vertex, using the
// same {0,1,2+} floor as the CPU refiner. cpu_to / cpu_gain may be null.
GpuGainReport gpu_match_gains(int n_active, int k, int nnets,
                              const int* v_ptr, const int* v_nets,
                              const int* part, const uint8_t* floor,
                              const int* mobile, const int* e_w,
                              const int* cpu_to, const int* cpu_gain);

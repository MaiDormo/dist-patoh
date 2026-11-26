#include "prototypes/refine_gpu.hpp"

GpuGainReport gpu_match_gains(int, int, int, const int*, const int*, const int*,
                              const uint8_t*, const int*, const int*, const int*,
                              const int*) {
  GpuGainReport rep;
  rep.note = "CUDA not built";
  return rep;
}

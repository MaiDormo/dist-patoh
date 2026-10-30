#include "reorder_gray.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>

static inline uint32_t gray(uint32_t x) { return x ^ (x >> 1); }

std::vector<int> reorder_gray(int n) {
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  std::sort(p.begin(), p.end(),
            [](int a, int b) { return gray((uint32_t)a) < gray((uint32_t)b); });
  return p;
}

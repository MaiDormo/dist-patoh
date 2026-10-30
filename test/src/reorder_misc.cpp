#include "reorder_misc.hpp"
#include <algorithm>
#include <numeric>
#include <random>

std::vector<int> reorder_random(int n, unsigned seed) {
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  std::mt19937 rng(seed);
  std::shuffle(p.begin(), p.end(), rng);
  return p;
}

std::vector<int> reorder_degree_sort(const CSR& a) {
  int n = a.nrows;
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  std::sort(p.begin(), p.end(), [&](int x, int y) {
    int dx = a.row_ptr[x + 1] - a.row_ptr[x];
    int dy = a.row_ptr[y + 1] - a.row_ptr[y];
    return dx < dy;
  });
  return p;
}

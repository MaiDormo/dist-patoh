#include "io/csr.hpp"
#include <algorithm>
#include <numeric>

std::vector<int> invert_perm(const std::vector<int>& perm) {
  std::vector<int> inv(perm.size(), -1);
  for (int i = 0; i < (int)perm.size(); ++i) inv[perm[i]] = i;
  return inv;
}

CSR permute_csr(const CSR& a, const std::vector<int>& perm) {
  CSR b;
  b.nrows = a.nrows;
  b.ncols = a.ncols;
  b.row_ptr.assign(b.nrows + 1, 0);
  std::vector<int> inv = invert_perm(perm);
  // Compute output row lengths from perm[i].
  for (int i = 0; i < b.nrows; ++i) {
    int old = perm[i];
    b.row_ptr[i + 1] = a.row_ptr[old + 1] - a.row_ptr[old];
  }
  for (int i = 0; i < b.nrows; ++i) b.row_ptr[i + 1] += b.row_ptr[i];
  b.col.resize(a.col.size());
  b.val.resize(a.val.size());
  for (int i = 0; i < b.nrows; ++i) {
    int old = perm[i];
    int dst = b.row_ptr[i];
    for (int k = a.row_ptr[old]; k < a.row_ptr[old + 1]; ++k, ++dst) {
      b.col[dst] = inv[a.col[k]];
      b.val[dst] = a.val[k];
    }
  }
  csr_sort_columns(b);
  return b;
}

void csr_sort_columns(CSR& a) {
  for (int i = 0; i < a.nrows; ++i) {
    int s = a.row_ptr[i], e = a.row_ptr[i + 1];
    std::vector<int> idx(e - s);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int x, int y) { return a.col[s + x] < a.col[s + y]; });
    std::vector<int> cs(e - s);
    std::vector<double> vs(e - s);
    for (int t = 0; t < (int)idx.size(); ++t) {
      cs[t] = a.col[s + idx[t]];
      vs[t] = a.val[s + idx[t]];
    }
    for (int t = 0; t < (int)idx.size(); ++t) {
      a.col[s + t] = cs[t];
      a.val[s + t] = vs[t];
    }
  }
}

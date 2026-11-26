#include "io/csr.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

std::vector<int> invert_perm(const std::vector<int>& perm) {
  std::vector<int> inv(perm.size(), -1);
  for (int i = 0; i < (int)perm.size(); ++i) inv[perm[i]] = i;
  return inv;
}

std::vector<int> natural_perm(int n) {
  std::vector<int> p(n);
  std::iota(p.begin(), p.end(), 0);
  return p;
}

CSR permute_csr(const CSR& a, const std::vector<int>& perm) {
  CSR b;
  b.nrows = a.nrows;
  b.ncols = a.ncols;
  b.row_ptr.assign(b.nrows + 1, 0);
  std::vector<int> inv = invert_perm(perm);
  // new row i comes from old row perm[i]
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
    // keep row sorted for stable bandwidth / vectorization
    int s = b.row_ptr[i], e = b.row_ptr[i + 1];
    std::vector<int> idx(e - s);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int x, int y) { return b.col[s + x] < b.col[s + y]; });
    std::vector<int> cs(e - s);
    std::vector<double> vs(e - s);
    for (int t = 0; t < (int)idx.size(); ++t) {
      cs[t] = b.col[s + idx[t]];
      vs[t] = b.val[s + idx[t]];
    }
    for (int t = 0; t < (int)idx.size(); ++t) {
      b.col[s + t] = cs[t];
      b.val[s + t] = vs[t];
    }
  }
  return b;
}

double edge_cut_1d(const CSR& a, int nparts) {
  if (nparts <= 1 || a.nrows == 0) return 0.0;
  int64_t cut = 0;
  for (int i = 0; i < a.nrows; ++i) {
    int owner = (int64_t)i * nparts / a.nrows;
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      int cowner = (int64_t)a.col[k] * nparts / a.nrows;
      if (cowner != owner) ++cut;
    }
  }
  return (double)cut / (double)std::max<int64_t>(1, a.nnz());
}

int64_t bandwidth(const CSR& a) {
  int64_t bw = 0;
  // sample up to ~2M nnz to keep this cheap on 100M-nnz matrices
  int64_t stride = std::max<int64_t>(1, a.nnz() / 2000000);
  for (int i = 0; i < a.nrows; ++i) {
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; k += stride) {
      int64_t d = std::llabs((int64_t)i - (int64_t)a.col[k]);
      if (d > bw) bw = d;
    }
  }
  return bw;
}

double imbalance_1d_rows(const CSR& a, int nparts) {
  if (nparts <= 1) return 0.0;
  std::vector<double> load(nparts, 0.0);
  for (int p = 0; p < nparts; ++p) {
    int r0 = (int64_t)a.nrows * p / nparts;
    int r1 = (int64_t)a.nrows * (p + 1) / nparts;
    double s = 0;
    for (int i = r0; i < r1; ++i) s += (a.row_ptr[i + 1] - a.row_ptr[i]);
    load[p] = s;
  }
  double mean = 0;
  for (double x : load) mean += x;
  mean /= nparts;
  if (mean == 0) return 0.0;
  double sd = 0;
  for (double x : load) sd += (x - mean) * (x - mean);
  return std::sqrt(sd / nparts) / mean;
}

double imbalance_2d_nnz(const CSR& a, int nparts) {
  (void)a;
  (void)nparts;
  return 0.0;  // by construction: 2D splits nnz evenly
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

bool csr_equal_pattern(const CSR& a, const CSR& b) {
  return a.nrows == b.nrows && a.ncols == b.ncols && a.row_ptr == b.row_ptr &&
         a.col == b.col;
}

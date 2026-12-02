#include "io/generators.hpp"
#include <algorithm>
#include <numeric>
#include <random>

CSR make_csr_from_triplets(int nrows, int ncols, std::vector<int>& rows,
                           std::vector<int>& cols) {
  CSR a;
  a.nrows = nrows;
  a.ncols = ncols;
  std::vector<int> cnt(nrows, 0);
  for (int r : rows) cnt[r]++;
  a.row_ptr.assign(nrows + 1, 0);
  for (int i = 0; i < nrows; ++i) a.row_ptr[i + 1] = a.row_ptr[i] + cnt[i];
  a.col.assign(rows.size(), 0);
  a.val.assign(rows.size(), 1.0);
  std::vector<int> fill = a.row_ptr;
  // deterministic value in (0,1] so SpMV checksums differ per column
  for (size_t t = 0; t < rows.size(); ++t) {
    int r = rows[t], c = cols[t];
    int dst = fill[r]++;
    a.col[dst] = c;
    a.val[dst] = 0.5 + 0.5 * ((c * 2654435761u) % 1000) / 1000.0;
  }
  csr_sort_columns(a);
  // dedup within row
  CSR b;
  b.nrows = nrows;
  b.ncols = ncols;
  b.row_ptr.assign(nrows + 1, 0);
  std::vector<int> nc;
  std::vector<double> nv;
  nc.reserve(a.col.size());
  nv.reserve(a.val.size());
  for (int i = 0; i < nrows; ++i) {
    int last = -1;
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      if (a.col[k] == last) continue;
      last = a.col[k];
      nc.push_back(a.col[k]);
      nv.push_back(a.val[k]);
    }
    b.row_ptr[i + 1] = (int)nc.size();
  }
  b.col = std::move(nc);
  b.val = std::move(nv);
  return b;
}

CSR gen_band(int n, int half_bw, unsigned seed) {
  (void)seed;
  std::vector<int> rows, cols;
  rows.reserve((size_t)n * (2 * half_bw + 1));
  cols.reserve((size_t)n * (2 * half_bw + 1));
  for (int i = 0; i < n; ++i) {
    for (int d = -half_bw; d <= half_bw; ++d) {
      int j = i + d;
      if (j < 0 || j >= n) continue;
      rows.push_back(i);
      cols.push_back(j);
    }
  }
  return make_csr_from_triplets(n, n, rows, cols);
}

CSR gen_mesh2d(int nx, int ny) {
  int n = nx * ny;
  std::vector<int> rows, cols;
  rows.reserve((size_t)n * 5);
  cols.reserve((size_t)n * 5);
  auto id = [&](int x, int y) { return y * nx + x; };
  for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) {
      int i = id(x, y);
      rows.push_back(i);
      cols.push_back(i);
      if (x > 0) {
        rows.push_back(i);
        cols.push_back(id(x - 1, y));
      }
      if (x + 1 < nx) {
        rows.push_back(i);
        cols.push_back(id(x + 1, y));
      }
      if (y > 0) {
        rows.push_back(i);
        cols.push_back(id(x, y - 1));
      }
      if (y + 1 < ny) {
        rows.push_back(i);
        cols.push_back(id(x, y + 1));
      }
    }
  return make_csr_from_triplets(n, n, rows, cols);
}

CSR gen_random_uniform(int n, int avg_nnz, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> coldist(0, n - 1);
  std::vector<int> rows, cols;
  rows.reserve((size_t)n * avg_nnz);
  cols.reserve((size_t)n * avg_nnz);
  for (int i = 0; i < n; ++i) {
    rows.push_back(i);
    cols.push_back(i);  // keep diagonal so RCM/BFS is connected
    for (int t = 0; t < avg_nnz - 1; ++t) {
      rows.push_back(i);
      cols.push_back(coldist(rng));
    }
  }
  return make_csr_from_triplets(n, n, rows, cols);
}

// Simplified RMAT: recursive quadrant pick with skewed probabilities,
// one edge per iteration plus diagonal. Gives skewed degree distribution.
CSR gen_rmat(int n, int avg_nnz, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const double a = 0.57, b = 0.19, c = 0.19;  // d = 0.05
  int bits = 0;
  while ((1 << bits) < n) ++bits;
  int64_t nedges = (int64_t)n * (avg_nnz - 1);
  std::vector<int> rows, cols;
  rows.reserve(n + nedges);
  cols.reserve(n + nedges);
  for (int i = 0; i < n; ++i) {
    rows.push_back(i);
    cols.push_back(i);
  }
  for (int64_t e = 0; e < nedges; ++e) {
    int r = 0, col = 0;
    for (int k = bits - 1; k >= 0; --k) {
      double x = u(rng);
      int rb = 0, cb = 0;
      if (x < a) {
        rb = 0;
        cb = 0;
      } else if (x < a + b) {
        rb = 0;
        cb = 1;
      } else if (x < a + b + c) {
        rb = 1;
        cb = 0;
      } else {
        rb = 1;
        cb = 1;
      }
      r |= (rb << k);
      col |= (cb << k);
    }
    r %= n;
    col %= n;
    rows.push_back(r);
    cols.push_back(col);
  }
  return make_csr_from_triplets(n, n, rows, cols);
}

CSR gen_block_diag(int n, int nblocks, int avg_nnz, double noise,
                   unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> inblock(0, n / nblocks - 1);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::uniform_int_distribution<int> any(0, n - 1);
  int bs = n / nblocks;
  std::vector<int> rows, cols;
  rows.reserve((size_t)n * avg_nnz);
  cols.reserve((size_t)n * avg_nnz);
  for (int i = 0; i < n; ++i) {
    int blk = std::min(i / bs, nblocks - 1);
    rows.push_back(i);
    cols.push_back(i);
    for (int t = 0; t < avg_nnz - 1; ++t) {
      rows.push_back(i);
      if (u(rng) < noise) {
        cols.push_back(any(rng));  // a few cross-block links (irregularity)
      } else {
        cols.push_back(blk * bs + inblock(rng) % bs);
      }
    }
  }
  return make_csr_from_triplets(n, n, rows, cols);
}

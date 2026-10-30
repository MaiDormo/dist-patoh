#include "csr_cluster.hpp"
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

CSRCluster build_cluster(const CSR& a, int C) {
  CSRCluster c;
  c.nrows = a.nrows;
  c.ncols = a.ncols;
  c.C = C;
  c.nclusters = (a.nrows + C - 1) / C;
  c.cl_ptr.assign(c.nclusters + 1, 0);
  // union per cluster via sort/unique of at most C*maxrow entries
  std::vector<int> tmp;
  int64_t total_u = 0, total_nnz = 0;
  for (int cl = 0; cl < c.nclusters; ++cl) {
    tmp.clear();
    int r0 = cl * C, r1 = std::min(r0 + C, a.nrows);
    for (int i = r0; i < r1; ++i) {
      total_nnz += (a.row_ptr[i + 1] - a.row_ptr[i]);
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k)
        tmp.push_back(a.col[k]);
    }
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
    c.cl_ptr[cl + 1] = c.cl_ptr[cl] + (int)tmp.size();
    total_u += tmp.size();
  }
  c.cl_cols.resize(total_u);
  c.cl_vals.assign(total_u * (size_t)C, 0.0);
  c.cl_rptr.assign(c.nclusters + 1, 0);
  for (int cl = 0; cl <= c.nclusters; ++cl)
    c.cl_rptr[cl] = std::min(cl * C, a.nrows);
  c.cl_vs.assign(c.nclusters, C);
  c.cl_voff.assign(c.nclusters + 1, 0);
  for (int cl = 0; cl < c.nclusters; ++cl)
    c.cl_voff[cl + 1] =
        c.cl_voff[cl] + (size_t)(c.cl_ptr[cl + 1] - c.cl_ptr[cl]) * C;
  for (int cl = 0; cl < c.nclusters; ++cl) {
    int r0 = cl * C, r1 = std::min(r0 + C, a.nrows);
    int U0 = c.cl_ptr[cl], U1 = c.cl_ptr[cl + 1];
    // gather union again
    tmp.clear();
    for (int i = r0; i < r1; ++i)
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k)
        tmp.push_back(a.col[k]);
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
    for (int t = 0; t < (int)tmp.size(); ++t) c.cl_cols[U0 + t] = tmp[t];
    // scatter values: binary search per nnz (rows are short; fine for tests)
    for (int i = r0; i < r1; ++i) {
      int r = i - r0;
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
        int col = a.col[k];
        int pos = std::lower_bound(c.cl_cols.data() + U0,
                                   c.cl_cols.data() + U1, col) -
                  (c.cl_cols.data() + U0);
        c.cl_vals[(size_t)(U0 + pos) * C + r] = a.val[k];
      }
    }
    (void)U1;
  }
  int64_t slots = total_u * (int64_t)C;
  c.fill_ratio =
      slots ? (double)(slots - total_nnz) / (double)slots : 0.0;
  return c;
}

CSRCluster build_cluster_var(const CSR& a_perm, const std::vector<int>& bounds,
                             int Cmax) {
  CSRCluster c;
  c.nrows = a_perm.nrows;
  c.ncols = a_perm.ncols;
  c.C = Cmax;
  c.nclusters = (int)bounds.size() - 1;
  c.cl_ptr.assign(c.nclusters + 1, 0);
  c.cl_rptr = bounds;
  std::vector<int> tmp;
  int64_t total_u = 0, total_nnz = 0, total_slots = 0;
  for (int cl = 0; cl < c.nclusters; ++cl) {
    tmp.clear();
    int R = bounds[cl + 1] - bounds[cl];
    for (int i = bounds[cl]; i < bounds[cl + 1]; ++i) {
      total_nnz += (a_perm.row_ptr[i + 1] - a_perm.row_ptr[i]);
      for (int k = a_perm.row_ptr[i]; k < a_perm.row_ptr[i + 1]; ++k)
        tmp.push_back(a_perm.col[k]);
    }
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
    c.cl_ptr[cl + 1] = c.cl_ptr[cl] + (int)tmp.size();
    total_u += tmp.size();
    total_slots += (int64_t)tmp.size() * R;
  }
  // Packed stride = live rows per cluster (singletons: 1 wide, no padding).
  c.cl_vs.assign(c.nclusters, 1);
  c.cl_voff.assign(c.nclusters + 1, 0);
  for (int cl = 0; cl < c.nclusters; ++cl) {
    int R = bounds[cl + 1] - bounds[cl];
    c.cl_vs[cl] = R;
    c.cl_voff[cl + 1] =
        c.cl_voff[cl] + (size_t)(c.cl_ptr[cl + 1] - c.cl_ptr[cl]) * R;
  }
  c.cl_cols.resize(total_u);
  c.cl_vals.assign(c.cl_voff[c.nclusters], 0.0);
  for (int cl = 0; cl < c.nclusters; ++cl) {
    int U0 = c.cl_ptr[cl], U1 = c.cl_ptr[cl + 1];
    tmp.clear();
    for (int i = bounds[cl]; i < bounds[cl + 1]; ++i)
      for (int k = a_perm.row_ptr[i]; k < a_perm.row_ptr[i + 1]; ++k)
        tmp.push_back(a_perm.col[k]);
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
    for (int t = 0; t < (int)tmp.size(); ++t) c.cl_cols[U0 + t] = tmp[t];
    int stride = c.cl_vs[cl];
    for (int i = bounds[cl]; i < bounds[cl + 1]; ++i) {
      int r = i - bounds[cl];
      for (int k = a_perm.row_ptr[i]; k < a_perm.row_ptr[i + 1]; ++k) {
        int col = a_perm.col[k];
        int pos = std::lower_bound(c.cl_cols.data() + U0,
                                   c.cl_cols.data() + U1, col) -
                  (c.cl_cols.data() + U0);
        c.cl_vals[c.cl_voff[cl] + (size_t)pos * stride + r] = a_perm.val[k];
      }
    }
  }
  c.fill_ratio =
      total_slots ? (double)(total_slots - total_nnz) / (double)total_slots
                  : 0.0;
  return c;
}

void spmm_cluster_ref(const CSRCluster& ac, const double* B, double* Cmat,
                      int K) {
  std::fill(Cmat, Cmat + (size_t)ac.nrows * K, 0.0);
  for (int cl = 0; cl < ac.nclusters; ++cl) {
    int r0 = ac.cl_rptr[cl], R = ac.cl_rptr[cl + 1] - r0;
    int stride = ac.cl_vs[cl];
    size_t base = ac.cl_voff[cl];
    int U0 = ac.cl_ptr[cl];
    for (int t = 0, U = ac.cl_ptr[cl + 1] - U0; t < U; ++t) {
      int col = ac.cl_cols[U0 + t];
      const double* Brow = &B[(size_t)col * K];
      const double* vs = &ac.cl_vals[base + (size_t)t * stride];
      for (int r = 0; r < R; ++r) {
        double v = vs[r];
        if (v == 0.0) continue;
        double* Crow = &Cmat[(size_t)(r0 + r) * K];
        for (int k = 0; k < K; ++k) Crow[k] += v * Brow[k];
      }
    }
  }
}

// Parallel over clusters; B-row fetched once per union col per cluster.
// NOTE: dense inner loop (no zero-skip) models the paper's vectorized kernel;
// zeros still cost FLOPs — that is the fill tradeoff under test.
void spmm_cluster(const CSRCluster& ac, const double* B, double* Cmat, int K,
                  int nthreads) {
#pragma omp parallel num_threads(nthreads)
  {
    // zero own clusters first (avoid a separate serial pass)
#pragma omp for schedule(static)
    for (int cl = 0; cl < ac.nclusters; ++cl) {
      int r0 = ac.cl_rptr[cl], r1 = ac.cl_rptr[cl + 1];
      for (int i = r0; i < r1; ++i)
        for (int k = 0; k < K; ++k) Cmat[(size_t)i * K + k] = 0.0;
    }
    // Variable-size clusters differ hugely in work (giant viral-col clusters
    // vs singletons): static scheduling starves threads. Guided with a chunk
    // floor keeps dispatch overhead (~0.5us/grab) below per-cluster work.
#pragma omp for schedule(guided, 512)
    for (int cl = 0; cl < ac.nclusters; ++cl) {
      int r0 = ac.cl_rptr[cl], R = ac.cl_rptr[cl + 1] - r0;
      int stride = ac.cl_vs[cl];
      size_t base = ac.cl_voff[cl];
      int U0 = ac.cl_ptr[cl], U = ac.cl_ptr[cl + 1] - U0;
      for (int t = 0; t < U; ++t) {
        const double* Brow = &B[(size_t)ac.cl_cols[U0 + t] * K];
        const double* vs = &ac.cl_vals[base + (size_t)t * stride];
        for (int r = 0; r < R; ++r) {
          double v = vs[r];
          double* Crow = &Cmat[(size_t)(r0 + r) * K];
          for (int k = 0; k < K; ++k) Crow[k] += v * Brow[k];
        }
      }
    }
  }
}

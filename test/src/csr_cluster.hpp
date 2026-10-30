#pragma once
#include "csr.hpp"

// Fixed-length CSR_Cluster (Islam et al. style, simplified):
// consecutive C rows form one cluster; each cluster stores the UNION of its
// rows' columns once, with a dense C-wide value slab per union column.
// B-row for a union column is then fetched once and feeds all C rows.
struct CSRCluster {
  int nrows = 0, ncols = 0, C = 4, nclusters = 0;
  std::vector<int> cl_ptr;    // union-col offsets per cluster
  std::vector<int> cl_cols;   // union columns
  std::vector<double> cl_vals;  // per union col, C values (0.0 fill if absent)
  std::vector<int> cl_rptr;   // row-range offsets per cluster into permuted
                              // order (fixed build: cl_rptr[cl] = cl*C)
  std::vector<int> cl_vs;     // value stride per cluster (= live rows; singletons: 1)
  std::vector<size_t> cl_voff;  // cl_vals offset of each cluster's first union col
  double fill_ratio = 0.0;    // fraction of used cl_vals slots that are zeros
};

CSRCluster build_cluster(const CSR& a, int C);
// Variable-length build: a_perm rows are already in cluster order, bounds
// delimits clusters (bounds[0]=0, bounds[nclusters]=nrows).
CSRCluster build_cluster_var(const CSR& a_perm, const std::vector<int>& bounds,
                             int Cmax);
void spmm_cluster(const CSRCluster& ac, const double* B, double* Cmat, int K,
                  int nthreads);
void spmm_cluster_ref(const CSRCluster& ac, const double* B, double* Cmat,
                      int K);

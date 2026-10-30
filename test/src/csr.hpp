#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct CSR {
  int nrows = 0;
  int ncols = 0;
  std::vector<int> row_ptr;  // size nrows+1
  std::vector<int> col;      // size nnz
  std::vector<double> val;   // size nnz

  int64_t nnz() const { return (int64_t)col.size(); }
};

// Build inverse permutation: inv[perm[i]] = i
std::vector<int> invert_perm(const std::vector<int>& perm);

// Return reordered matrix: new_row i = old_row perm[i].
// Columns are also remapped with inv so the sparsity pattern stays consistent
// (symmetric-style reorder, as used in the reordering study).
CSR permute_csr(const CSR& a, const std::vector<int>& perm);

// Naturally ordered identity permutation
std::vector<int> natural_perm(int n);

// --- lightweight structural metrics (for the report, not the thesis) ---
// Fraction of nnz whose column lies in a different 1D row-chunk than the row.
// Lower ~= better locality for row-partitioned SpMV.
double edge_cut_1d(const CSR& a, int nparts);
// Max |i-j| over all nnz. Smaller ~= narrower band.
int64_t bandwidth(const CSR& a);
// Per-part nnz stddev / mean for 1D equal-row split (load imbalance indicator).
double imbalance_1d_rows(const CSR& a, int nparts);
// Same but for 2D equal-nnz split: should be ~0 by construction.
double imbalance_2d_nnz(const CSR& a, int nparts);

void csr_sort_columns(CSR& a);
bool csr_equal_pattern(const CSR& a, const CSR& b);

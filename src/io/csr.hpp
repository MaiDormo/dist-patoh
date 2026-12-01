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

// Return reordered matrix with symmetric-style column remapping and sorted columns.
CSR permute_csr(const CSR& a, const std::vector<int>& perm);

// Sort column indices (and aligned values) ascending within each row.
void csr_sort_columns(CSR& a);

#pragma once
#include <cstdint>
#include <utility>
#include <vector>

struct CSR;  // fwd (csr.hpp)

// top[i] = up to topK (neighbor_row, jaccard) sorted descending.
// Jaccard over row patterns: |A∩B| / |A∪B|.
// Inverted-index candidate generation (the A*A' symbolic trick): candidates
// for row i are rows sharing a column with i. Columns with degree above
// dense_thresh are skipped (viral columns add O(d^2) work for ~zero signal).
struct JaccardTopK {
  std::vector<std::vector<std::pair<int, float>>> top;
  int64_t pair_evals = 0;  // unique candidate pairs scored (cost proxy)
  int skipped_dense_cols = 0;
};

JaccardTopK jaccard_topk(const CSR& a, int topK, int dense_thresh = 500,
                         size_t max_cands_per_row = 8192);

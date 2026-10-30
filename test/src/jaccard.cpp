#include "jaccard.hpp"
#include "csr.hpp"
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

JaccardTopK jaccard_topk(const CSR& a, int topK, int dense_thresh,
                         size_t max_cands_per_row) {
  int n = a.nrows, m = a.ncols;
  // CSC over all columns
  std::vector<int> col_ptr(m + 1, 0);
  for (int i = 0; i < n; ++i)
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      int c = a.col[k];
      if (c >= 0 && c < m) col_ptr[c + 1]++;
    }
  for (int c = 0; c < m; ++c) col_ptr[c + 1] += col_ptr[c];
  std::vector<int> row_idx(col_ptr[m]);
  {
    std::vector<int> fill = col_ptr;
    for (int i = 0; i < n; ++i)
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
        int c = a.col[k];
        if (c >= 0 && c < m) row_idx[fill[c]++] = i;
      }
  }
  std::vector<int> col_deg(m);
  for (int c = 0; c < m; ++c) col_deg[c] = col_ptr[c + 1] - col_ptr[c];
  int skipped = 0;
  for (int c = 0; c < m; ++c)
    if (col_deg[c] > dense_thresh) ++skipped;

  std::vector<int> row_deg(n);
  for (int i = 0; i < n; ++i) row_deg[i] = a.row_ptr[i + 1] - a.row_ptr[i];

  JaccardTopK out;
  out.top.assign(n, {});
  out.skipped_dense_cols = skipped;
  int64_t evals = 0;

#pragma omp parallel
  {
    std::vector<int> cands;
    std::vector<std::pair<int, float>> scored;
    cands.reserve(2048);
    scored.reserve(512);
#pragma omp for schedule(static) reduction(+ : evals)
    for (int i = 0; i < n; ++i) {
      cands.clear();
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
        int c = a.col[k];
        if (c < 0 || c >= m) continue;
        if (col_deg[c] > dense_thresh) continue;
        for (int t = col_ptr[c]; t < col_ptr[c + 1]; ++t) {
          int j = row_idx[t];
          if (j == i) continue;
          cands.push_back(j);
        }
        if (cands.size() >= max_cands_per_row) break;  // capped approximation
      }
      if (cands.empty()) continue;
      std::sort(cands.begin(), cands.end());
      scored.clear();
      int di = row_deg[i];
      for (size_t s = 0; s < cands.size();) {
        size_t e = s + 1;
        while (e < cands.size() && cands[e] == cands[s]) ++e;
        int inter = (int)(e - s);
        int j = cands[s];
        int uni = di + row_deg[j] - inter;
        if (uni > 0) {
          float sim = (float)inter / (float)uni;
          if (sim > 0.0f) scored.emplace_back(j, sim);
        }
        s = e;
      }
      evals += (int64_t)scored.size();
      if ((int)scored.size() > topK) {
        std::nth_element(scored.begin(), scored.begin() + topK, scored.end(),
                         [](auto& x, auto& y) { return x.second > y.second; });
        scored.resize(topK);
      }
      std::sort(scored.begin(), scored.end(),
                [](auto& x, auto& y) { return x.second > y.second; });
      out.top[i] = scored;
    }
  }
  out.pair_evals = evals;
  return out;
}

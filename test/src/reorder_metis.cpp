#include "reorder_metis.hpp"
#include <algorithm>
#include <numeric>

#ifdef USE_METIS
#include <metis.h>
#endif

std::vector<int> reorder_metis(const CSR& a, int nparts, bool& used_fallback) {
#ifdef USE_METIS
  used_fallback = false;
  int n = a.nrows;
  if (n == 0) return {};
  // METIS uses idx_t (32 or 64 bit depending on build); assume 32-bit here,
  // fall back to natural on any size mismatch risk.
  std::vector<idx_t> xadj(n + 1), adjncy;
  adjncy.reserve(a.col.size() * 2);
  for (int i = 0; i < n; ++i) {
    xadj[i] = (idx_t)adjncy.size();
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      int j = a.col[k];
      if (j == i || j < 0 || j >= n) continue;
      adjncy.push_back((idx_t)j);
    }
  }
  xadj[n] = (idx_t)adjncy.size();
  // Balance *work* (nnz per row), not row counts: skewed matrices like RMAT
  // otherwise get one giant part and 1D-8t collapses. Unweighted METIS
  // balances vertices; vwgt=row_nnz balances FLOPs.
  std::vector<idx_t> vwgt(n);
  for (int i = 0; i < n; ++i)
    vwgt[i] = (idx_t)std::max(1, a.row_ptr[i + 1] - a.row_ptr[i]);
  idx_t nvtxs = n, ncon = 1, nparts_ = nparts;
  idx_t objval;
  std::vector<idx_t> part(n);
  int ret = METIS_PartGraphKway(&nvtxs, &ncon, xadj.data(), adjncy.data(),
                                 vwgt.data(), NULL, NULL, &nparts_, NULL, NULL,
                                 NULL, &objval, part.data());
  if (ret != METIS_OK) {
    used_fallback = true;
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    return p;
  }
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::stable_sort(perm.begin(), perm.end(),
                   [&](int x, int y) { return part[x] < part[y]; });
  return perm;
#else
  (void)a;
  (void)nparts;
  used_fallback = true;
  return natural_perm(a.nrows);
#endif
}

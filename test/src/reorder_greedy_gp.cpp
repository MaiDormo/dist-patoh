#include "reorder_greedy_gp.hpp"
#include <algorithm>
#include <numeric>
#include <queue>
#include <vector>

// Multi-source BFS with CSR+CSC on-the-fly symmetrized neighbors.
// No vector<vector<int>> materialization: O(nnz) memory, no sort/unique.
std::vector<int> reorder_greedy_gp(const CSR& a, int nparts) {
  int n = a.nrows;
  if (n == 0) return {};
  if (nparts <= 1) {
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    return p;
  }
  int64_t total = a.nnz();
  int64_t target = total / nparts;

  // CSC restricted to cols < n for reverse edges.
  std::vector<int> col_ptr(n + 1, 0);
  for (int i = 0; i < n; ++i)
    for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      int j = a.col[k];
      if (j >= 0 && j < n && j != i) col_ptr[j + 1]++;
    }
  for (int i = 0; i < n; ++i) col_ptr[i + 1] += col_ptr[i];
  std::vector<int> row_idx(col_ptr[n]);
  {
    std::vector<int> fill = col_ptr;
    for (int i = 0; i < n; ++i)
      for (int k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
        int j = a.col[k];
        if (j >= 0 && j < n && j != i) row_idx[fill[j]++] = i;
      }
  }

  std::vector<int> part(n, -1);
  std::vector<int64_t> load(nparts, 0);
  auto row_nnz = [&](int i) { return (int64_t)(a.row_ptr[i + 1] - a.row_ptr[i]); };

  // seeds: evenly spaced rows
  std::vector<int> seeds;
  for (int p = 0; p < nparts; ++p) seeds.push_back((int64_t)n * p / nparts);

  std::vector<std::queue<int>> q(nparts);
  for (int p = 0; p < nparts; ++p) {
    int s = seeds[p];
    if (part[s] == -1) {
      part[s] = p;
      load[p] += row_nnz(s);
      q[p].push(s);
    }
  }
  // grow round-robin; allow overflow only when everything else is full
  // Neighbor expansion helper: iterate unique-ish neighbors of u.
  // Duplicates across row+col of the same u are filtered by part[w]==-1
  // check + assignment, so no extra dedup structure is needed.
  bool progress = true;
  size_t reseed_pos = 0;
  while (progress) {
    progress = false;
    for (int p = 0; p < nparts; ++p) {
      while (!q[p].empty() && load[p] >= target) {
        // this part is full: park frontier, let others grow
        break;
      }
      if (q[p].empty()) continue;
      int u = q[p].front();
      q[p].pop();
      auto try_claim = [&](int w) {
        if (w < 0 || w >= n || part[w] != -1) return;
        if (load[p] >= target) {
          // spill: assign to emptiest part instead
          int best = 0;
          for (int q2 = 0; q2 < nparts; ++q2)
            if (load[q2] < load[best]) best = q2;
          part[w] = best;
          load[best] += row_nnz(w);
          q[best].push(w);
        } else {
          part[w] = p;
          load[p] += row_nnz(w);
          q[p].push(w);
        }
        progress = true;
      };
      for (int k = a.row_ptr[u]; k < a.row_ptr[u + 1]; ++k)
        try_claim(a.col[k]);
      for (int k = col_ptr[u]; k < col_ptr[u + 1]; ++k) try_claim(row_idx[k]);
    }
    // if all queues drained but rows remain (disconnected), seed again
    bool empty = true;
    for (auto& qq : q)
      if (!qq.empty()) empty = false;
    if (empty) {
      while (reseed_pos < (size_t)n && part[reseed_pos] != -1) ++reseed_pos;
      if (reseed_pos < (size_t)n) {
        int found = (int)reseed_pos++;
        int best = 0;
        for (int q2 = 0; q2 < nparts; ++q2)
          if (load[q2] < load[best]) best = q2;
        part[found] = best;
        load[best] += row_nnz(found);
        q[best].push(found);
        progress = true;
      }
    }
  }
  for (int i = 0; i < n; ++i)
    if (part[i] == -1) part[i] = 0;

  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::stable_sort(perm.begin(), perm.end(),
                   [&](int x, int y) { return part[x] < part[y]; });
  return perm;
}

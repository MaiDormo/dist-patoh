#include "reorder_rcm.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>

// CSR+CSC on-the-fly symmetrized adjacency. No vector<vector<int>>,
// no sort/unique: O(nnz) build, O(nnz) RCM. Fixes the 57s blowup on
// rmat-300k caused by materializing + sorting adjacency.
struct SymAdj {
  int n = 0;
  const CSR* a = nullptr;
  std::vector<int> col_ptr;  // CSC of A restricted to cols < n
  std::vector<int> row_idx;

  explicit SymAdj(const CSR& csr) : n(csr.nrows), a(&csr) {
    col_ptr.assign(n + 1, 0);
    for (int i = 0; i < n; ++i)
      for (int k = a->row_ptr[i]; k < a->row_ptr[i + 1]; ++k) {
        int j = a->col[k];
        if (j >= 0 && j < n && j != i) col_ptr[j + 1]++;
      }
    for (int i = 0; i < n; ++i) col_ptr[i + 1] += col_ptr[i];
    row_idx.resize(col_ptr[n]);
    std::vector<int> fill = col_ptr;
    for (int i = 0; i < n; ++i)
      for (int k = a->row_ptr[i]; k < a->row_ptr[i + 1]; ++k) {
        int j = a->col[k];
        if (j >= 0 && j < n && j != i) row_idx[fill[j]++] = i;
      }
  }

  // Unique degree of every node via timestamp marks. O(nnz).
  std::vector<int> degrees() const {
    std::vector<int> deg(n, 0);
    std::vector<int> mark(n, 0);
    int tag = 1;
    for (int u = 0; u < n; ++u) {
      ++tag;
      int d = 0;
      for (int k = a->row_ptr[u]; k < a->row_ptr[u + 1]; ++k) {
        int w = a->col[k];
        if (w < 0 || w >= n || w == u || mark[w] == tag) continue;
        mark[w] = tag;
        ++d;
      }
      for (int k = col_ptr[u]; k < col_ptr[u + 1]; ++k) {
        int w = row_idx[k];
        if (w == u || mark[w] == tag) continue;
        mark[w] = tag;
        ++d;
      }
      deg[u] = d;
      if (tag == std::numeric_limits<int>::max() - 1) {
        std::fill(mark.begin(), mark.end(), 0);
        tag = 1;
      }
    }
    return deg;
  }
};

static int bfs_farthest(const SymAdj& g, int src, std::vector<int>& dist) {
  int n = g.n;
  dist.assign(n, -1);
  std::vector<int> q;
  q.reserve(1 << 15);
  q.push_back(src);
  dist[src] = 0;
  size_t head = 0;
  int far = src;
  while (head < q.size()) {
    int u = q[head++];
    far = u;
    int du = dist[u] + 1;
    for (int k = g.a->row_ptr[u]; k < g.a->row_ptr[u + 1]; ++k) {
      int w = g.a->col[k];
      if (w < 0 || w >= n || dist[w] != -1) continue;
      dist[w] = du;
      q.push_back(w);
    }
    for (int k = g.col_ptr[u]; k < g.col_ptr[u + 1]; ++k) {
      int w = g.row_idx[k];
      if (dist[w] != -1) continue;
      dist[w] = du;
      q.push_back(w);
    }
  }
  return far;
}

std::vector<int> reorder_rcm(const CSR& a) {
  int n = a.nrows;
  if (n == 0) return {};
  SymAdj g(a);
  std::vector<int> deg = g.degrees();

  // pseudo-peripheral start: min-degree -> farthest x2
  int start = std::min_element(deg.begin(), deg.end()) - deg.begin();
  std::vector<int> dist;
  start = bfs_farthest(g, start, dist);
  start = bfs_farthest(g, start, dist);

  std::vector<char> seen(n, 0);
  std::vector<int> order;
  order.reserve(n);
  std::vector<int> q;
  q.reserve(1 << 15);
  // Nodes sorted by degree once; component restarts walk this list so the
  // disconnected-components case (common for RMAT) stays O(n log n),
  // not O(n * ncomp).
  std::vector<int> by_deg(n);
  std::iota(by_deg.begin(), by_deg.end(), 0);
  std::sort(by_deg.begin(), by_deg.end(),
            [&](int x, int y) { return deg[x] < deg[y]; });
  size_t deg_ptr = 0;
  auto next_unseen = [&]() -> int {
    while (deg_ptr < by_deg.size() && seen[by_deg[deg_ptr]]) ++deg_ptr;
    if (deg_ptr >= by_deg.size()) return -1;
    return by_deg[deg_ptr];
  };
  // handle disconnected components: restart BFS from unseen min-degree node
  int ncomp = 0;
  while ((int)order.size() < n) {
    int s = (ncomp == 0) ? start : next_unseen();
    ++ncomp;
    if (s == -1) break;
    if (seen[s]) continue;
    q.clear();
    q.push_back(s);
    seen[s] = 1;
    size_t head = 0;
    while (head < q.size()) {
      // level-order: drain current level sorted by degree
      std::vector<int> level;
      size_t sz = q.size() - head;
      for (size_t t = 0; t < sz; ++t) {
        int u = q[head++];
        order.push_back(u);
        for (int k = a.row_ptr[u]; k < a.row_ptr[u + 1]; ++k) {
          int w = a.col[k];
          if (w < 0 || w >= n || seen[w]) continue;
          seen[w] = 1;
          level.push_back(w);
        }
        for (int k = g.col_ptr[u]; k < g.col_ptr[u + 1]; ++k) {
          int w = g.row_idx[k];
          if (seen[w]) continue;
          seen[w] = 1;
          level.push_back(w);
        }
      }
      std::sort(level.begin(), level.end(),
                [&](int x, int y) { return deg[x] < deg[y]; });
      for (int w : level) q.push_back(w);
    }
  }
  // order is CM; RCM = reverse
  std::reverse(order.begin(), order.end());
  return order;
}

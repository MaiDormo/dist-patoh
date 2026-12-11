#include "serial/score.hpp"
#include "io/csr.hpp"

#include <algorithm>
#include <unordered_map>
#include <vector>

KWayScore score_kway(const CSR& a, const std::vector<int>& part, int k) {
  KWayScore s;
  s.k = k;
  int n = a.nrows, m = a.ncols;
  // net -> part histogram via CSC over columns
  std::vector<int> col_ptr(m + 1, 0);
  for (int c : a.col)
    if (c >= 0 && c < m) col_ptr[c + 1]++;
  for (int c = 0; c < m; ++c) col_ptr[c + 1] += col_ptr[c];
  std::vector<int> row_idx(col_ptr[m]);
  {
    std::vector<int> fill = col_ptr;
    for (int v = 0; v < n; ++v)
      for (int t = a.row_ptr[v]; t < a.row_ptr[v + 1]; ++t) {
        int c = a.col[t];
        if (c >= 0 && c < m) row_idx[fill[c]++] = v;
      }
  }
  std::vector<int> seen(k, 0);
  int stamp = 1;
  for (int c = 0; c < m; ++c) {
    int lambda = 0;
    for (int t = col_ptr[c]; t < col_ptr[c + 1]; ++t) {
      int p = part[row_idx[t]];
      if (p < 0 || p >= k) continue;
      if (seen[p] != stamp) {
        seen[p] = stamp;
        lambda++;
      }
    }
    stamp++;
    if (lambda > 1) {
      s.cut_net++;
      s.connectivity += lambda - 1;
    }
    if (stamp == 1 << 30) {  // paranoia: reset stamps
      std::fill(seen.begin(), seen.end(), 0);
      stamp = 1;
    }
  }
  long cross = 0;
  std::vector<long> pw(k, 0);
  for (int v = 0; v < n; ++v) {
    if (part[v] >= 0 && part[v] < k) pw[part[v]]++;
    for (int t = a.row_ptr[v]; t < a.row_ptr[v + 1]; ++t) {
      int c = a.col[t];
      if (c >= 0 && c < n && (int)part[v] != part[c]) cross++;
    }
  }
  s.edge_cut2 = cross / 2;  // symmetric-graph view only
  long mx = 0;
  for (long x : pw) mx = std::max(mx, x);
  double avg = (double)n / (double)k;
  s.imbalance = avg > 0 ? (double)mx / avg - 1.0 : 0.0;
  return s;
}

long long comm_volume(const CSR& a, const std::vector<int>& part, int k) {
  if (k <= 0) return 0;
  const int n = a.nrows, m = a.ncols;
  // CSC over columns (same transpose pattern as score_kway).
  std::vector<int> col_ptr(m + 1, 0);
  for (int c : a.col)
    if (c >= 0 && c < m) col_ptr[c + 1]++;
  for (int c = 0; c < m; ++c) col_ptr[c + 1] += col_ptr[c];
  std::vector<int> row_idx(col_ptr[m]);
  {
    std::vector<int> fill = col_ptr;
    for (int v = 0; v < n; ++v)
      for (int t = a.row_ptr[v]; t < a.row_ptr[v + 1]; ++t) {
        int c = a.col[t];
        if (c >= 0 && c < m) row_idx[fill[c]++] = v;
      }
  }
  std::vector<int> cnt((size_t)k, 0);
  std::vector<int> touched;
  touched.reserve((size_t)std::min(k, 1024));
  long long vol = 0;
  for (int c = 0; c < m; ++c) {
    touched.clear();
    int valid = 0;
    for (int t = col_ptr[c]; t < col_ptr[c + 1]; ++t) {
      int p = part[row_idx[t]];
      if (p < 0 || p >= k) continue;
      if (cnt[p] == 0) touched.push_back(p);
      cnt[p]++;
      valid++;
    }
    if (valid > 0) {
      int mx = 0;
      for (int p : touched) {
        mx = std::max(mx, cnt[p]);
        cnt[p] = 0;
      }
      vol += (long long)(valid - mx);
    }
  }
  return vol;
}

long long comm_volume_ref(const CSR& a, const std::vector<int>& part, int k) {
  if (k <= 0) return 0;
  const int n = a.nrows, m = a.ncols;
  std::vector<int> col_ptr(m + 1, 0);
  for (int c : a.col)
    if (c >= 0 && c < m) col_ptr[c + 1]++;
  for (int c = 0; c < m; ++c) col_ptr[c + 1] += col_ptr[c];
  std::vector<int> row_idx(col_ptr[m]);
  {
    std::vector<int> fill = col_ptr;
    for (int v = 0; v < n; ++v)
      for (int t = a.row_ptr[v]; t < a.row_ptr[v + 1]; ++t) {
        int c = a.col[t];
        if (c >= 0 && c < m) row_idx[fill[c]++] = v;
      }
  }
  std::vector<int> pins;
  long long vol = 0;
  for (int c = 0; c < m; ++c) {
    pins.clear();
    for (int t = col_ptr[c]; t < col_ptr[c + 1]; ++t) {
      int p = part[row_idx[t]];
      if (p >= 0 && p < k) pins.push_back(p);
    }
    if (pins.empty()) continue;
    std::sort(pins.begin(), pins.end());
    int mx = 0, run = 1;
    for (size_t i = 1; i <= pins.size(); ++i) {
      if (i < pins.size() && pins[i] == pins[i - 1]) {
        run++;
      } else {
        mx = std::max(mx, run);
        run = 1;
      }
    }
    vol += (long long)pins.size() - mx;
  }
  return vol;
}

double block_density(const CSR& a, int W) {
  if (W <= 0 || a.nrows == 0) return 0.0;
  int nbc = (a.ncols + W - 1) / W;
  // Sorted block keys instead of a dense nbr*nbc bitmap: the bitmap is
  // O((n/W)^2) memory (15 GB for a 1M x 1M matrix at W=8).
  std::vector<long long> keys;
  keys.reserve((size_t)a.nnz());
  for (int i = 0; i < a.nrows; ++i)
    for (int t = a.row_ptr[i]; t < a.row_ptr[i + 1]; ++t) {
      int c = a.col[t];
      if (c < 0 || c >= a.ncols) continue;
      keys.push_back((long long)(i / W) * nbc + (c / W));
    }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  long nb = (long)keys.size();
  if (nb == 0) return 0.0;
  return (double)a.nnz() / (double)(nb * W * W);
}

std::vector<int> order_by_label(const std::vector<int>& part, int k) {
  std::vector<int> order;
  order.reserve(part.size());
  for (int p = 0; p < k; ++p)
    for (int v = 0; v < (int)part.size(); ++v)
      if (part[v] == p) order.push_back(v);
  // safety: any unlabeled verts last
  for (int v = 0; v < (int)part.size(); ++v)
    if (part[v] < 0 || part[v] >= k) order.push_back(v);
  return order;
}

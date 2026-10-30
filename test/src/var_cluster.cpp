#include "var_cluster.hpp"
#include "csr.hpp"
#include "jaccard.hpp"
#include <algorithm>
#include <numeric>

VarClustering greedy_jaccard_cluster(const CSR& a, const JaccardTopK& top,
                                     int maxC, float min_sim) {
  int n = a.nrows;
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int x, int y) {
    return (a.row_ptr[x + 1] - a.row_ptr[x]) >
           (a.row_ptr[y + 1] - a.row_ptr[y]);
  });
  // Viral rows (huge degree) form monster unions that straggle any schedule:
  // leave them as singletons (their B-rows are already cache-hot).
  int64_t total_deg = 0;
  for (int i = 0; i < n; ++i) total_deg += (a.row_ptr[i + 1] - a.row_ptr[i]);
  int avg = n ? (int)(total_deg / n) : 0;
  int seed_max = std::max(64, 8 * avg);
  auto row_deg = [&](int i) { return a.row_ptr[i + 1] - a.row_ptr[i]; };

  std::vector<char> claimed(n, 0);
  VarClustering out;
  out.bounds.push_back(0);
  int clustered = 0;
  for (int s : order) {
    if (claimed[s]) continue;
    claimed[s] = 1;
    if (row_deg(s) > seed_max) {
      // singleton viral row
      out.perm.push_back(s);
      out.bounds.push_back((int)out.perm.size());
      continue;
    }
    std::vector<int> members = {s};
    for (auto& [j, sim] : top.top[s]) {
      if ((int)members.size() >= maxC) break;
      if (sim < min_sim) break;
      if (claimed[j]) continue;
      if (row_deg(j) > seed_max) continue;  // don't absorb viral rows either
      claimed[j] = 1;
      members.push_back(j);
    }
    for (int m : members) out.perm.push_back(m);
    out.bounds.push_back((int)out.perm.size());
    if (members.size() > 1) clustered += (int)members.size();
  }
  out.nclusters = (int)out.bounds.size() - 1;
  out.clustered_frac = n ? (double)clustered / n : 0.0;
  return out;
}

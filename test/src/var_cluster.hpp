#pragma once
#include <vector>

struct CSR;
struct JaccardTopK;

// Greedy variable-length clustering from topK Jaccard lists.
// Seeds in descending-degree order; each seed absorbs its most similar
// unclaimed rows while sim >= min_sim and size < maxC. Leftover rows become
// singletons (fill 0 — unlike forced fixed clusters).
// Output: perm (clustered row order) + bounds (offsets, bounds[0]=0).
struct VarClustering {
  std::vector<int> perm;
  std::vector<int> bounds;
  int nclusters = 0;
  double clustered_frac = 0.0;  // rows in size>1 clusters
};

VarClustering greedy_jaccard_cluster(const CSR& a, const JaccardTopK& top,
                                     int maxC = 8, float min_sim = 0.05);

#pragma once
#include <vector>

struct CSR;  // fwd

// Unified partition scoring (workstream A): EVERY partition (ours, METIS,
// RCM-derived) is scored here. Never compare METIS's self-reported edge-cut
// against our connectivity.
struct KWayScore {
  long cut_net = 0;       // #nets touching >1 part (weight 1)
  long connectivity = 0;   // sum_e (lambda_e - 1)
  long edge_cut2 = 0;      // symmetric-graph view: nnz crossing parts / 2
  double imbalance = 0.0;  // max_part_weight / avg - 1 (unit weights)
  int k = 0;
};

// part[v] in [0, k). Nets = CSR columns (hypergraph view).
KWayScore score_kway(const CSR& a, const std::vector<int>& part, int k);

// Communication volume in the row-net model (vertices = rows, nets = columns), unit net
// weights: sum over nets of (valid pins - pins in the largest single part).  For a 1D
// row-blocked SpMV / SpGEMM this is exactly the number of remote operand entries (x entries,
// or B rows) a rank must fetch, so it is the cost a prepartition has to minimise.
// It is NOT connectivity: a net spread evenly over k parts costs (k-1) messages but
// (|e| - max_part_pins) words, and the two rank partitions differently on hub-heavy graphs.
// Pins whose label is outside [0, k) are ignored, matching score_kway.
long long comm_volume(const CSR& a, const std::vector<int>& part, int k);

// Independent sort-based reference implementation of comm_volume, used only to self-check
// the counting implementation (different mechanism: sort + run length vs counting array).
long long comm_volume_ref(const CSR& a, const std::vector<int>& part, int k);

// Block density at tile width W (Ch.4 §4.4.2): fraction of stored entries
// inside nonzero WxW blocks that are true nonzeros. a_perm = reordered matrix.
double block_density(const CSR& a_perm, int W);

// Partition-derived vertex order: all of part 0, then part 1, ... (documents
// the choice; any order built from labels is a valid downstream candidate).
std::vector<int> order_by_label(const std::vector<int>& part, int k);

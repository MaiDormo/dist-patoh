// score_part: unified scorer CLI (workstream A fairness rule).
// Usage: score_part --mtx f.mtx --k K [--part labels.txt | --order perm.txt]
//   --part: one 0-based label per line (gpmetis .part.N format).
//   --order: one vertex id per line (row permutation).
// Prints connectivity, cut-net, edge-cut/2, imbalance, and block densities.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "io/csr.hpp"
#include "io/mm_loader.hpp"
#include "serial/score.hpp"

int main(int argc, char** argv) {
  std::string mtx, part, order;
  int k = 2;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--part" && i + 1 < argc) part = argv[++i];
    else if (a == "--order" && i + 1 < argc) order = argv[++i];
    else if (a == "--k" && i + 1 < argc) k = atoi(argv[++i]);
  }
  if (mtx.empty() || (part.empty() && order.empty())) {
    printf("usage: score_part --mtx f.mtx --k K [--part labels | --order perm]\n");
    return 2;
  }
  CSR a = load_matrix_market(mtx);
  std::vector<int> labels(a.nrows, 0);
  if (!part.empty()) {
    std::ifstream f(part);
    for (int v = 0; v < a.nrows && f; ++v) f >> labels[v];
  } else {
    std::vector<int> perm(a.nrows);
    std::ifstream f(order);
    int min_val = a.nrows, max_val = -1;
    for (int i = 0; i < a.nrows && f; ++i) {
      f >> perm[i];
      if (perm[i] < min_val) min_val = perm[i];
      if (perm[i] > max_val) max_val = perm[i];
    }
    int base = (min_val >= 1 && max_val >= a.nrows) ? 1 : 0;
    int chunk = (a.nrows + k - 1) / k;
    for (int i = 0; i < a.nrows; ++i) {
      int idx = perm[i] - base;
      if (idx >= 0 && idx < a.nrows) {
        labels[idx] = std::min(i / chunk, k - 1);
      }
    }
  }
  KWayScore s = score_kway(a, labels, k);
  printf("cut_net=%ld connectivity=%ld edge_cut2=%ld imbalance=%.4f k=%d\n",
         s.cut_net, s.connectivity, s.edge_cut2, s.imbalance, s.k);
  // Communication volume (row-net model): sum_e (|e| - max_part_pins(e)) over column nets.
  // Printed on its own line so the existing baseline parsers (run_full_comparison.py,
  // run_baseline_table.py, run_kahypar_baseline.py) keep matching the line above verbatim.
  {
    long long vol = comm_volume(a, labels, k);
    if (const char* sc = std::getenv("SCORE_PART_SELFCHECK")) {
      if (sc[0] == '1') {
        long long ref = comm_volume_ref(a, labels, k);
        if (ref != vol) {
          fprintf(stderr, "[score_part SELFCHECK FAIL] comm_volume=%lld ref=%lld\n", vol, ref);
          return 3;
        }
        fprintf(stderr, "[score_part SELFCHECK OK] volume=%lld\n", vol);
      }
    }
    printf("volume=%lld\n", vol);
  }
  CSR ap = permute_csr(a, order_by_label(labels, k));
  for (int W : {8, 16, 32, 64})
    printf("density_W%d=%.4f\n", W, block_density(ap, W));
  return 0;
}

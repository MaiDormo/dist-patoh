// Model of where pins would sit. Not a partitioner: it only counts.
// 1D: contiguous vertex parts. A net smaller than tau lives on the part that
// holds the most of its pins. A larger net is sharded, so each part keeps
// only its own pins and those pins are not counted as cross-part.
// 2D: vertex rows by Pr and net columns by Pc. Each pin lands in one block.
// community: Louvain communities bin-packed onto the parts by pin count,
// heaviest first; nets placed as in 1D.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "csr.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/experiments.hpp"
#include "../src/dist_patoh/hypergraph.hpp"

namespace {

std::string stem(const std::string& path) {
  auto slash = path.find_last_of('/');
  std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
  auto dot = s.rfind('.');
  if (dot != std::string::npos) s = s.substr(0, dot);
  return s;
}

int part_of(int v, int n, int parts) {
  int p = (int)((long long)v * parts / n);
  return p >= parts ? parts - 1 : p;
}

void report_layout(const std::string& name, const char* layout, const Hypergraph& h,
                   const std::vector<int>& owner, int parts, int tau) {
  std::vector<long long> held(parts, 0), local_pins(parts, 0);
  long long cross = 0, hub_pins = 0, total = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz <= 0) continue;
    total += esz;
    std::vector<int> cnt(parts, 0);
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int p = owner[h.e_pins[t]];
      cnt[p]++;
      local_pins[p]++;
    }
    if (tau > 0 && esz > tau) {
      hub_pins += esz;
      for (int p = 0; p < parts; ++p) held[p] += cnt[p];
      continue;
    }
    int own = 0;
    for (int p = 1; p < parts; ++p)
      if (cnt[p] > cnt[own]) own = p;
    for (int p = 0; p < parts; ++p) {
      if (p == own) held[p] += esz;
      else cross += cnt[p];
    }
  }
  long long max_held = 0, max_local = 0;
  for (int p = 0; p < parts; ++p) {
    if (held[p] > max_held) max_held = held[p];
    if (local_pins[p] > max_local) max_local = local_pins[p];
  }
  double avg = parts > 0 ? (double)total / (double)parts : 0;
  std::printf("%s,%s,%d,%d,%lld,%lld,%lld,%lld,%.4f\n", name.c_str(), layout, parts,
              tau, max_local, cross, hub_pins, total,
              avg > 0 ? (double)max_held / avg : 0);
}

void report_1d(const std::string& name, const Hypergraph& h, int parts, int tau) {
  std::vector<int> owner(h.nverts);
  for (int v = 0; v < h.nverts; ++v) owner[v] = part_of(v, h.nverts, parts);
  report_layout(name, "1d", h, owner, parts, tau);
}

void report_2d(const std::string& name, const Hypergraph& h, int rows, int cols) {
  const int blocks = rows * cols;
  std::vector<long long> block(blocks, 0);
  long long total = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int col = h.nnets > 0 ? part_of(e, h.nnets, cols) : 0;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int row = part_of(h.e_pins[t], h.nverts, rows);
      block[row * cols + col]++;
      ++total;
    }
  }
  long long mx = 0;
  for (long long b : block)
    if (b > mx) mx = b;
  double avg = blocks > 0 ? (double)total / (double)blocks : 0;
  std::printf("%s,2d,%d,0,%lld,0,0,%lld,%.4f\n", name.c_str(), rows * cols, mx, total,
              avg > 0 ? (double)mx / avg : 0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mtx;
  bool community = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--community") community = true;
  }
  if (mtx.empty()) {
    std::fprintf(stderr, "usage: dist_census --mtx file.mtx [--community]\n");
    return 2;
  }
  CSR csr = load_matrix_market(mtx);
  Hypergraph h = build_hypergraph(csr);
  std::string name = stem(mtx);
  std::printf("matrix,layout,parts,tau,max_local_pins,cross_pins,hub_pins,total_pins,max_over_avg\n");
  const int taus[] = {16, 64, 512, 0};
  if (!community) {
    for (int parts : {4, 8}) {
      for (int tau : taus) report_1d(name, h, parts, tau);
      report_2d(name, h, 2, parts / 2);
    }
    return 0;
  }
  // Same seed as an eval_pipeline seed-0 run.
  auto t0 = std::chrono::steady_clock::now();
  double q = 0.0;
  std::vector<int> comm = louvain_communities(h, /*seed=*/0, /*max_net=*/1000, &q);
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0).count();
  int nc = 0;
  for (int c : comm) nc = std::max(nc, c + 1);
  std::fprintf(stderr, "[census] %s communities=%d modularity=%.4f louvain_ms=%.1f\n",
               name.c_str(), nc, q, ms);
  for (int parts : {8, 32}) {
    for (int tau : taus) report_1d(name, h, parts, tau);
    std::vector<int> owner = binpack_communities(h, comm, parts);
    for (int tau : taus) report_layout(name, "community", h, owner, parts, tau);
  }
  return 0;
}

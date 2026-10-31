// Partition with the historical v3 refiner and with critical-pin net ownership,
// then place both cuts next to the k=2 baseline table.
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "csr.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/init_partition.hpp"
#include "../src/dist_patoh/multilevel.hpp"

namespace {

struct BaseRow {
  int kahypar = -1, mtkahypar = -1, metis = -1, zoltan = -1, parkway = -1, v3 = -1;
};

std::unordered_map<std::string, BaseRow> load_ref(const std::string& path) {
  std::unordered_map<std::string, BaseRow> rows;
  std::ifstream in(path);
  if (!in) return rows;
  std::string header, line;
  if (!std::getline(in, header)) return rows;
  std::vector<std::string> cols;
  std::stringstream hs(header);
  std::string cell;
  while (std::getline(hs, cell, ',')) cols.push_back(cell);
  auto idx = [&](const char* name) {
    for (int i = 0; i < (int)cols.size(); ++i)
      if (cols[i] == name) return i;
    return -1;
  };
  int i_name = idx("matrix");
  int i_kh = idx("kahypar_cut"), i_mt = idx("mtkahypar_cut"), i_me = idx("metis_cut");
  int i_zo = idx("zoltan_cut"), i_pa = idx("parkway_cut"), i_v3 = idx("v3_cut");
  auto field = [&](const std::vector<std::string>& c, int i) {
    if (i < 0 || i >= (int)c.size() || c[i].empty()) return -1;
    try {
      return std::stoi(c[i]);
    } catch (...) {
      return -1;
    }
  };
  while (std::getline(in, line)) {
    std::vector<std::string> c;
    std::stringstream ls(line);
    while (std::getline(ls, cell, ',')) c.push_back(cell);
    if (i_name < 0 || i_name >= (int)c.size()) continue;
    BaseRow r;
    r.kahypar = field(c, i_kh);
    r.mtkahypar = field(c, i_mt);
    r.metis = field(c, i_me);
    r.zoltan = field(c, i_zo);
    r.parkway = field(c, i_pa);
    r.v3 = field(c, i_v3);
    rows[c[i_name]] = r;
  }
  return rows;
}

std::string stem(const std::string& path) {
  auto slash = path.find_last_of('/');
  std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
  auto dot = s.rfind('.');
  if (dot != std::string::npos) s = s.substr(0, dot);
  return s;
}

MlParams v3_params(int gpus) {
  MlParams mp;
  mlparams_profile_v3(mp);
  // Match bench_dist_patoh defaults, which produced the baseline v3 column.
  mp.coarsen_to = 500;
  mp.coarsen_frac = 0.05;
  mp.nseeds = 32;
  mp.phi = 0.25;
  mp.gain_floor = 0.0;
  mp.jet_mode = 2;
  mp.nodes = 2;
  mp.nemu_gpus = 8;
  mp.nvlink_boost = 0.20;
  mp.owned_gpus = gpus;
  return mp;
}

struct Run {
  int cut = -1;
  double imb = 0;
  double ms = 0;
  int moved = 0;
  int mismatches = 0;
  int gpus = 0;
  int64_t resident = 0;
  int64_t cross = 0;
};

Run partition(const Hypergraph& h, int gpus) {
  MlParams mp = v3_params(gpus);
  MlStats stats;
  auto t0 = std::chrono::steady_clock::now();
  BisectResult b = multilevel_bisect_dist(h, 0.05, mp, nullptr, &stats);
  Run r;
  r.cut = b.cut;
  r.imb = b.imbalance;
  r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  r.moved = stats.moved;
  r.mismatches = stats.owned_mismatches;
  r.gpus = stats.owned_gpus_used;
  r.resident = stats.owned_resident_bytes;
  r.cross = stats.owned_cross_bytes;
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mtx, ref = "test/results_full_comparison/results_hpc_k2.csv";
  int gpus = 4;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--gpus" && i + 1 < argc) gpus = std::atoi(argv[++i]);
    else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
  }
  if (mtx.empty()) {
    std::fprintf(stderr, "usage: eval_owned --mtx file.mtx [--gpus 4] [--ref results.csv]\n");
    return 2;
  }
  std::fprintf(stderr, "[owned] load %s\n", mtx.c_str());
  CSR csr = load_matrix_market(mtx);
  Hypergraph h = build_hypergraph(csr);
  std::string name = stem(mtx);
  auto table = load_ref(ref);
  BaseRow base = table.count(name) ? table[name] : BaseRow{};

  std::fprintf(stderr, "[owned] classic v3\n");
  Run classic = partition(h, 0);
  std::fprintf(stderr, "[owned] critical-pin ownership gpus=%d\n", gpus);
  Run owned = partition(h, gpus);

  std::printf(
      "matrix,classic_cut,classic_imb,classic_ms,owned_cut,owned_imb,owned_ms,"
      "owned_moved,owned_gpus,owned_mismatches,resident_bytes,cross_bytes,"
      "kahypar_cut,mtkahypar_cut,metis_cut,zoltan_cut,parkway_cut,csv_v3_cut\n");
  std::printf("%s,%d,%.4f,%.0f,%d,%.4f,%.0f,%d,%d,%d,%lld,%lld,%d,%d,%d,%d,%d,%d\n",
              name.c_str(), classic.cut, classic.imb, classic.ms, owned.cut, owned.imb, owned.ms,
              owned.moved, owned.gpus, owned.mismatches, (long long)owned.resident,
              (long long)owned.cross, base.kahypar, base.mtkahypar, base.metis, base.zoltan,
              base.parkway, base.v3);
  std::fflush(stdout);
  return owned.mismatches ? 1 : 0;
}

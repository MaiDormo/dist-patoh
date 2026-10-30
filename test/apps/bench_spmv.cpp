// bench_spmv: sweep orderings x partitions x thread counts on synthetic
// matrices (plus optional --mtx file). Prints a console table and writes CSV.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "bench_common.hpp"
#include "csr.hpp"
#include "generators.hpp"
#include "mm_loader.hpp"
#include "reorder_greedy_gp.hpp"
#include "reorder_gray.hpp"
#include "reorder_metis.hpp"
#include "reorder_misc.hpp"
#include "reorder_rcm.hpp"
#include "spmv.hpp"

struct Cfg {
  std::string matrices = "mesh,band,block,rmat";
  std::string orderings = "natural,rcm,gray,degree,greedy";
  std::string partitions = "1d,2d";
  std::string threads = "1,8";
  int n = 300000;       // rows for band/block/rmat/random
  int mesh_nx = 800, mesh_ny = 800;  // 640k rows
  int band_w = 30;
  int avg_nnz = 12;
  int warmup = 5, reps = 21;
  std::string mtx;
  std::string out = "results_spmv.csv";
};

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> o;
  std::string cur;
  for (char c : s + ",") {
    if (c == ',') {
      if (!cur.empty()) o.push_back(cur);
      cur.clear();
    } else cur += c;
  }
  return o;
}
static std::vector<int> split_int(const std::string& s) {
  std::vector<int> o;
  for (auto& t : split(s)) o.push_back(atoi(t.c_str()));
  return o;
}

static void usage() {
  printf("usage: bench_spmv [--matrices mesh,band,block,rmat,random] [--orderings ...]\n"
         "  [--partitions 1d,2d] [--threads 1,8] [--n 300000] [--mesh 800,800]\n"
         "  [--band_w 30] [--avg_nnz 12] [--warmup 5] [--reps 21] [--mtx file.mtx] [--out csv]\n");
}

int main(int argc, char** argv) {
  Cfg c;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](std::string& dst) {
      if (i + 1 < argc) dst = argv[++i];
    };
    if (a == "--matrices") need(c.matrices);
    else if (a == "--orderings") need(c.orderings);
    else if (a == "--partitions") need(c.partitions);
    else if (a == "--threads") need(c.threads);
    else if (a == "--n") c.n = atoi(argv[++i]);
    else if (a == "--mesh") {
      std::string s = argv[++i];
      auto v = split_int(s);
      if (v.size() == 2) { c.mesh_nx = v[0]; c.mesh_ny = v[1]; }
    } else if (a == "--band_w") c.band_w = atoi(argv[++i]);
    else if (a == "--avg_nnz") c.avg_nnz = atoi(argv[++i]);
    else if (a == "--warmup") c.warmup = atoi(argv[++i]);
    else if (a == "--reps") c.reps = atoi(argv[++i]);
    else if (a == "--mtx") need(c.mtx);
    else if (a == "--out") need(c.out);
    else { usage(); return 1; }
  }
  print_env_header();

  // Build matrix set
  std::vector<std::pair<std::string, CSR>> mats;
  for (auto& m : split(c.matrices)) {
    if (m == "mesh") mats.emplace_back("mesh", gen_mesh2d(c.mesh_nx, c.mesh_ny));
    else if (m == "band") mats.emplace_back("band", gen_band(c.n, c.band_w));
    else if (m == "block") mats.emplace_back("block", gen_block_diag(c.n, 8, c.avg_nnz, 0.002));
    else if (m == "rmat") mats.emplace_back("rmat", gen_rmat(c.n, c.avg_nnz));
    else if (m == "random") mats.emplace_back("random", gen_random_uniform(c.n, c.avg_nnz));
  }
  if (!c.mtx.empty()) {
    try {
      mats.emplace_back("mtx:" + c.mtx, load_matrix_market(c.mtx));
    } catch (std::exception& e) { printf("mtx load failed: %s\n", e.what()); return 1; }
  }
  auto ord_names = split(c.orderings);
  auto part_names = split(c.partitions);
  auto thread_list = split_int(c.threads);

  FILE* csv = fopen(c.out.c_str(), "w");
  fprintf(csv, "matrix,nrows,nnz,ordering,partition,nthreads,median_ms,min_ms,mean_ms,stdev_ms,gflops,gbs,speedup_vs_natural_1t,speedup_vs_natural_samecfg,reorder_ms,edge_cut,imbalance,bw\n");

  printf("%-12s %-9s %-4s %-3s %10s %8s %8s %7s\n", "matrix", "ordering", "part", "thr", "median_ms", "GB/s", "speedup", "reordms");
  for (auto& [mname, m0] : mats) {
    // baseline: natural, 1 thread, 1d
    std::vector<double> x(m0.nrows), y(m0.nrows);
    std::mt19937 rng(0);
    std::uniform_real_distribution<double> u(0, 1);
    for (auto& v : x) v = u(rng);
    auto t_base = bench_fn([&] { spmv_1d(m0, x.data(), y.data(), 1); }, 2, 7);
    double base_med = median_of(t_base);

    // precompute orderings once per matrix (timed)
    struct O { std::string name; CSR mat; double reord_ms; };
    std::vector<O> os;
    for (auto& on : ord_names) {
      double t0 = now_sec();
      std::vector<int> perm;
      bool skip = false;
      if (on == "natural") perm = natural_perm(m0.nrows);
      else if (on == "rcm") perm = reorder_rcm(m0);
      else if (on == "gray") perm = reorder_gray(m0.nrows);
      else if (on == "random") perm = reorder_random(m0.nrows);
      else if (on == "degree") perm = reorder_degree_sort(m0);
      else if (on == "greedy") perm = reorder_greedy_gp(m0, 8);
      else if (on == "metis") { bool fb=false; perm = reorder_metis(m0, 8, fb); if (fb) { printf("  [note] METIS unavailable, metis==natural fallback\n"); } }
      else { printf("unknown ordering %s\n", on.c_str()); continue; }
      CSR pm = permute_csr(m0, perm);
      double t1 = now_sec();
      (void)skip;
      os.push_back({on, std::move(pm), (t1 - t0) * 1e3});
    }
    // natural same-cfg reference per (part,threads) for second speedup col
    std::map<std::string, double> nat_med;
    for (auto& pn : part_names)
      for (int nt : thread_list) {
        auto& nat = os[0].mat;  // assume first ordering is natural; fix below
        // find natural entry
        CSR* natp = nullptr;
        for (auto& o : os) if (o.name == "natural") natp = &o.mat;
        if (!natp) natp = &os[0].mat;
        auto ts = bench_fn([&] {
          if (pn == "2d") spmv_2d(*natp, x.data(), y.data(), nt);
          else spmv_1d(*natp, x.data(), y.data(), nt);
        }, c.warmup, c.reps);
        nat_med[pn + "/" + std::to_string(nt)] = median_of(ts);
      }

    for (auto& o : os) {
      double ec = edge_cut_1d(o.mat, 8);
      double imb = imbalance_1d_rows(o.mat, 8);
      int64_t bw = bandwidth(o.mat);
      for (auto& pn : part_names) {
        for (int nt : thread_list) {
          auto ts = bench_fn([&] {
            if (pn == "2d") spmv_2d(o.mat, x.data(), y.data(), nt);
            else spmv_1d(o.mat, x.data(), y.data(), nt);
          }, c.warmup, c.reps);
          double med = median_of(ts), mn = *std::min_element(ts.begin(), ts.end());
          double me = mean_of(ts), sd = stdev_of(ts, me);
          double gflops = (2.0 * o.mat.nnz() / med) / 1e9;
          double gbs = spmv_bytes(o.mat.nnz(), o.mat.nrows) / med / 1e9;
          double sp1 = base_med / med;
          double sp2 = nat_med[pn + "/" + std::to_string(nt)] / med;
          fprintf(csv, "%s,%d,%lld,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.1f,%.4f,%.4f,%lld\n",
                  mname.c_str(), o.mat.nrows, (long long)o.mat.nnz(), o.name.c_str(), pn.c_str(), nt,
                  med * 1e3, mn * 1e3, me * 1e3, sd * 1e3, gflops, gbs, sp1, sp2,
                  o.reord_ms, ec, imb, (long long)bw);
          printf("%-12s %-9s %-4s %-3d %10.3f %8.2f %8.2fx %7.0f\n",
                 mname.c_str(), o.name.c_str(), pn.c_str(), nt, med * 1e3, gbs, sp2, o.reord_ms);
        }
      }
    }
    fflush(csv);
  }
  fclose(csv);
  printf("wrote %s\n", c.out.c_str());
  return 0;
}

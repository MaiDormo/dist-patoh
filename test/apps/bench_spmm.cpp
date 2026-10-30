// bench_spmm: CSR x dense B (N x K). Same sweep style as bench_spmv.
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
#include "spmm.hpp"
#include "spmv.hpp"

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> o;
  std::string cur;
  for (char c : s + ",") {
    if (c == ',') { if (!cur.empty()) o.push_back(cur); cur.clear(); }
    else cur += c;
  }
  return o;
}
static std::vector<int> split_int(const std::string& s) {
  std::vector<int> o;
  for (auto& t : split(s)) o.push_back(atoi(t.c_str()));
  return o;
}

int main(int argc, char** argv) {
  std::string matrices = "block,rmat";
  std::string orderings = "natural,rcm,greedy";
  std::string partitions = "1d,2d";
  std::string threads = "1,8";
  std::string Ks = "64";
  int n = 60000, avg_nnz = 16;
  int warmup = 3, reps = 11;
  std::string mtx, out = "results_spmm.csv";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--matrices") matrices = argv[++i];
    else if (a == "--orderings") orderings = argv[++i];
    else if (a == "--partitions") partitions = argv[++i];
    else if (a == "--threads") threads = argv[++i];
    else if (a == "--Ks") Ks = argv[++i];
    else if (a == "--n") n = atoi(argv[++i]);
    else if (a == "--avg_nnz") avg_nnz = atoi(argv[++i]);
    else if (a == "--warmup") warmup = atoi(argv[++i]);
    else if (a == "--reps") reps = atoi(argv[++i]);
    else if (a == "--mtx") mtx = argv[++i];
    else if (a == "--out") out = argv[++i];
    else { printf("unknown arg %s\n", a.c_str()); return 1; }
  }
  print_env_header();

  std::vector<std::pair<std::string, CSR>> mats;
  for (auto& m : split(matrices)) {
    if (m == "mesh") mats.emplace_back("mesh", gen_mesh2d(400, 400));
    else if (m == "band") mats.emplace_back("band", gen_band(n, 20));
    else if (m == "block") mats.emplace_back("block", gen_block_diag(n, 8, avg_nnz, 0.002));
    else if (m == "rmat") mats.emplace_back("rmat", gen_rmat(n, avg_nnz));
    else if (m == "random") mats.emplace_back("random", gen_random_uniform(n, avg_nnz));
  }
  if (!mtx.empty()) mats.emplace_back("mtx", load_matrix_market(mtx));

  auto ord_names = split(orderings), part_names = split(partitions);
  auto thread_list = split_int(threads), k_list = split_int(Ks);

  FILE* csv = fopen(out.c_str(), "w");
  fprintf(csv, "matrix,nrows,nnz,K,ordering,partition,nthreads,median_ms,gflops,gbs,speedup_vs_natural_samecfg,reorder_ms,edge_cut\n");
  printf("%-10s %-8s %-4s %-3s %-3s %10s %8s %8s\n", "matrix", "ordering", "part", "thr", "K", "median_ms", "GFLOPS", "speedup");

  std::mt19937 rng(0);
  std::uniform_real_distribution<double> u(0, 1);
  for (auto& [mname, m0] : mats) {
    struct O { std::string name; CSR mat; double reord_ms; };
    std::vector<O> os;
    for (auto& on : ord_names) {
      double t0 = now_sec();
      std::vector<int> perm;
      if (on == "natural") perm = natural_perm(m0.nrows);
      else if (on == "rcm") perm = reorder_rcm(m0);
      else if (on == "gray") perm = reorder_gray(m0.nrows);
      else if (on == "random") perm = reorder_random(m0.nrows);
      else if (on == "degree") perm = reorder_degree_sort(m0);
      else if (on == "greedy") perm = reorder_greedy_gp(m0, 8);
      else if (on == "metis") { bool fb=false; perm = reorder_metis(m0, 8, fb); }
      else continue;
      CSR pm = permute_csr(m0, perm);
      os.push_back({on, std::move(pm), (now_sec() - t0) * 1e3});
    }
    for (int K : k_list) {
      std::vector<double> B((size_t)m0.nrows * K), C((size_t)m0.nrows * K);
      for (auto& v : B) v = u(rng);
      CSR* natp = &os[0].mat;
      for (auto& o : os) if (o.name == "natural") natp = &o.mat;
      std::map<std::string, double> nat_med;
      for (auto& pn : part_names)
        for (int nt : thread_list) {
          auto ts = bench_fn([&] {
            if (pn == "2d") spmm_2d(*natp, B.data(), C.data(), K, nt);
            else spmm_1d(*natp, B.data(), C.data(), K, nt);
          }, warmup, reps);
          nat_med[pn + "/" + std::to_string(nt)] = median_of(ts);
        }
      for (auto& o : os) {
        double ec = edge_cut_1d(o.mat, 8);
        for (auto& pn : part_names)
          for (int nt : thread_list) {
            auto ts = bench_fn([&] {
              if (pn == "2d") spmm_2d(o.mat, B.data(), C.data(), K, nt);
              else spmm_1d(o.mat, B.data(), C.data(), K, nt);
            }, warmup, reps);
            double med = median_of(ts);
            double gflops = (2.0 * o.mat.nnz() * K / med) / 1e9;
            double gbs = spmm_bytes(o.mat.nnz(), o.mat.nrows, K) / med / 1e9;
            double sp = nat_med[pn + "/" + std::to_string(nt)] / med;
            fprintf(csv, "%s,%d,%lld,%d,%s,%s,%d,%.4f,%.3f,%.3f,%.3f,%.1f,%.4f\n",
                    mname.c_str(), o.mat.nrows, (long long)o.mat.nnz(), K,
                    o.name.c_str(), pn.c_str(), nt, med * 1e3, gflops, gbs, sp,
                    o.reord_ms, ec);
            printf("%-10s %-8s %-4s %-3d %-3d %10.2f %8.2f %8.2fx\n",
                   mname.c_str(), o.name.c_str(), pn.c_str(), nt, K, med * 1e3, gflops, sp);
          }
      }
      fflush(csv);
    }
  }
  fclose(csv);
  printf("wrote %s\n", out.c_str());
  return 0;
}

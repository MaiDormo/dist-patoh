// bench_cluster: fixed-consecutive vs Jaccard variable-length clustering.
// Tests the SC25 compose question with fill-ratio gating and prep-cost
// accounting (similarity cost in kernel-equivalents).
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "bench_common.hpp"
#include "csr.hpp"
#include "csr_cluster.hpp"
#include "generators.hpp"
#include "jaccard.hpp"
#include "reorder_greedy_gp.hpp"
#include "reorder_misc.hpp"
#include "spmm.hpp"
#include "var_cluster.hpp"

static bool close(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::fabs(a[i] - b[i]) > 1e-8 * (1 + std::fabs(a[i]))) return false;
  return true;
}

int main(int argc, char** argv) {
  int n = 200000, avg_nnz = 12, C = 4;
  int topK = 8, maxC = 8, dense_thresh = 500;
  float min_sim = 0.03f;
  std::string Ks = "16,64,128";
  int warmup = 3, reps = 11;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--n") n = atoi(argv[++i]);
    else if (a == "--avg_nnz") avg_nnz = atoi(argv[++i]);
    else if (a == "--C") C = atoi(argv[++i]);
    else if (a == "--Ks") Ks = argv[++i];
    else if (a == "--reps") reps = atoi(argv[++i]);
    else if (a == "--topK") topK = atoi(argv[++i]);
    else if (a == "--maxC") maxC = atoi(argv[++i]);
    else if (a == "--min_sim") min_sim = (float)atof(argv[++i]);
  }
  print_env_header();
  printf("[cfg] topK=%d maxC=%d min_sim=%.3f dense_thresh=%d\n", topK, maxC,
         min_sim, dense_thresh);
  std::vector<int> klist;
  { std::string cur; for (char c : Ks + ",") { if (c==','){klist.push_back(atoi(cur.c_str()));cur.clear();} else cur+=c; } }

  std::vector<std::pair<std::string, CSR>> mats = {
      {"block", gen_block_diag(n, 8, avg_nnz, 0.002)},
      {"rmat", gen_rmat(n, avg_nnz)},
  };
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> u(0, 1);

  // correctness: fixed + variable paths
  {
    CSR t = gen_block_diag(64, 4, 6, 0.01);
    CSRCluster tc = build_cluster(t, 4);
    int K = 8;
    std::vector<double> B(64 * K), C1(64 * K), C2(64 * K), C3(64 * K);
    for (auto& v : B) v = u(rng);
    spmm_ref(t, B.data(), C1.data(), K);
    spmm_cluster_ref(tc, B.data(), C2.data(), K);
    bool ok1 = close(C1, C2);
    JaccardTopK jt = jaccard_topk(t, 4, 500);
    VarClustering vc = greedy_jaccard_cluster(t, jt, 8, 0.0f);
    CSR tp = permute_csr(t, vc.perm);
    CSRCluster vcl = build_cluster_var(tp, vc.bounds, 8);
    // Cluster kernel consumes the same (remapped) column space as tp, so
    // feed identical B to both and compare.
    std::vector<double> Cp(64 * K), C1p(64 * K);
    spmm_cluster_ref(vcl, B.data(), Cp.data(), K);
    spmm_ref(tp, B.data(), C1p.data(), K);
    bool ok2 = close(C1p, Cp);
    printf("%s fixed-correctness  %s var-correctness (fill=%.1f%% clustered=%.0f%%)\n",
           ok1 ? "[PASS]" : "[FAIL]", ok2 ? "[PASS]" : "[FAIL]",
           vcl.fill_ratio * 100, vc.clustered_frac * 100);
    if (!ok1 || !ok2) return 1;
  }

  printf("%-7s %-3s %-10s %10s %8s %8s %7s %9s %9s\n", "matrix", "K", "variant",
         "median_ms", "GFLOPS", "vs_plain", "fill%", "prep_ms", "amort");
  for (auto& [mname, m0] : mats) {
    // Jaccard + variable clustering (timed separately for cost accounting)
    double t0 = now_sec();
    JaccardTopK jt = jaccard_topk(m0, topK, dense_thresh);
    double sim_ms = (now_sec() - t0) * 1e3;
    t0 = now_sec();
    VarClustering vc = greedy_jaccard_cluster(m0, jt, maxC, min_sim);
    double gr_ms = (now_sec() - t0) * 1e3;
    CSR mperm = permute_csr(m0, vc.perm);
    t0 = now_sec();
    CSRCluster vcl = build_cluster_var(mperm, vc.bounds, maxC);
    double vb_ms = (now_sec() - t0) * 1e3;
    // Bp not needed at bench time: cluster kernel consumes ORIGINAL B with
    // remapped columns, outputs permuted C. For timing only, any B works;
    // correctness of values already proven above. Compare medians only.
    printf("[%s] jaccard: evals=%lld dense_skipped=%d sim=%.0fms greedy=%.0fms "
           "build=%.0fms clusters=%d clustered=%.1f%% fill=%.1f%%\n",
           mname.c_str(), (long long)jt.pair_evals, jt.skipped_dense_cols,
           sim_ms, gr_ms, vb_ms, vc.nclusters, vc.clustered_frac * 100,
           vcl.fill_ratio * 100);

    struct V {
      std::string name;
      CSR mat;
      CSRCluster cl;
      bool clustered;
      double prep_ms;
    };
    std::vector<V> vs;
    vs.push_back({"plain", m0, {}, false, 0.0});
    {
      double t1 = now_sec();
      CSRCluster c = build_cluster(m0, C);
      vs.push_back({"fix", m0, std::move(c), true, (now_sec() - t1) * 1e3});
    }
    {
      double t1 = now_sec();
      CSR mg = permute_csr(m0, reorder_greedy_gp(m0, 8));
      CSRCluster c = build_cluster(mg, C);
      vs.push_back({"grd+fix", mg, std::move(c), true, (now_sec() - t1) * 1e3});
    }
    vs.push_back({"var-jac", mperm, vcl, true, sim_ms + gr_ms + vb_ms});

    for (int K : klist) {
      std::vector<double> B((size_t)m0.nrows * K), Crow((size_t)m0.nrows * K);
      for (auto& v : B) v = u(rng);
      // Interleaved reps: rotate through variants each rep so thermal drift
      // and turbo ramp affect all variants equally (sequential bench_fn
      // biases later variants on this 17W laptop part).
      std::vector<std::vector<double>> tall(vs.size());
      for (int w = 0; w < warmup; ++w)
        for (size_t vi = 0; vi < vs.size(); ++vi) {
          if (!vs[vi].clustered)
            spmm_1d(vs[vi].mat, B.data(), Crow.data(), K, 8);
          else
            spmm_cluster(vs[vi].cl, B.data(), Crow.data(), K, 8);
        }
      for (int r = 0; r < reps; ++r)
        for (size_t vi = 0; vi < vs.size(); ++vi) {
          double t0 = now_sec();
          if (!vs[vi].clustered)
            spmm_1d(vs[vi].mat, B.data(), Crow.data(), K, 8);
          else
            spmm_cluster(vs[vi].cl, B.data(), Crow.data(), K, 8);
          tall[vi].push_back(now_sec() - t0);
        }
      double base = median_of(tall[0]);
      for (size_t vi = 0; vi < vs.size(); ++vi) {
        auto& v = vs[vi];
        double med = median_of(tall[vi]);
        // True (algorithmic) GFLOPS for comparability; the dense kernel
        // additionally executes fill zeros (see fill%), so its executed
        // flop-rate is higher by 1/(1-fill).
        double gflops = 2.0 * v.mat.nnz() * K / med / 1e9;
        double save = base - med;  // seconds saved per kernel
        char amort[32];
        if (save > 0) snprintf(amort, sizeof(amort), "%.0f", v.prep_ms / 1e3 / save);
        else snprintf(amort, sizeof(amort), "inf");
        printf("%-7s %-3d %-10s %10.2f %8.2f %8.2fx %6.1f%% %9.0f %9s\n",
               mname.c_str(), K, v.name.c_str(), med * 1e3, gflops, base / med,
               !v.clustered ? 0.0 : v.cl.fill_ratio * 100, v.prep_ms, amort);
      }
    }
  }
  return 0;
}

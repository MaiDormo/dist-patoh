#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "csr.hpp"
#include "generators.hpp"
#include "reorder_greedy_gp.hpp"
#include "reorder_gray.hpp"
#include "reorder_metis.hpp"
#include "reorder_misc.hpp"
#include "reorder_rcm.hpp"
#include "spmm.hpp"
#include "spmv.hpp"

static bool check_close(const std::vector<double>& a,
                        const std::vector<double>& b, double tol = 1e-9) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::fabs(a[i] - b[i]) > tol * (1.0 + std::fabs(a[i]))) return false;
  return true;
}

int main() {
  int fails = 0;
  auto expect = [&](bool ok, const char* msg) {
    printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", msg);
    if (!ok) ++fails;
  };

  CSR a = gen_band(16, 3);
  int n = a.nrows;
  std::vector<double> x(n), y_ref(n), y(n);
  for (int i = 0; i < n; ++i) x[i] = 0.1 * (i + 1);
  spmv_ref(a, x.data(), y_ref.data());

  std::vector<std::pair<std::string, std::vector<int>>> ords;
  ords.emplace_back("natural", natural_perm(n));
  ords.emplace_back("rcm", reorder_rcm(a));
  ords.emplace_back("gray", reorder_gray(n));
  ords.emplace_back("random", reorder_random(n, 7));
  ords.emplace_back("degree", reorder_degree_sort(a));
  ords.emplace_back("greedy8", reorder_greedy_gp(a, 4));
  bool fb = false;
  ords.emplace_back("metis", reorder_metis(a, 4, fb));

  for (auto& [name, perm] : ords) {
    // permutation must be valid
    std::vector<char> seen(n, 0);
    bool valid = (int)perm.size() == n;
    for (int p : perm)
      if (p < 0 || p >= n || seen[p]) valid = false;
      else seen[p] = 1;
    if (!valid) {
      expect(false, ("perm valid " + name).c_str());
      continue;
    }
    CSR b = permute_csr(a, perm);
    // permuted SpMV must match permuted reference: y_b[i] = ref[perm[i]]
    // with x permuted the same way
    std::vector<double> xp(n), yb(n);
    for (int i = 0; i < n; ++i) xp[i] = x[perm[i]];
    spmv_ref(b, xp.data(), yb.data());
    bool ok = true;
    for (int i = 0; i < n; ++i)
      if (std::fabs(yb[i] - y_ref[perm[i]]) > 1e-9) ok = false;
    char msg[128];
    snprintf(msg, sizeof(msg), "spmv permuted-correct %s", name.c_str());
    expect(ok, msg);

    // 1D vs 2D vs ref on permuted matrix
    std::vector<double> y1(n), y2(n);
    spmv_1d(b, xp.data(), y1.data(), 4);
    spmv_2d(b, xp.data(), y2.data(), 4);
    snprintf(msg, sizeof(msg), "spmv 1d==ref %s", name.c_str());
    expect(check_close(y1, yb), msg);
    snprintf(msg, sizeof(msg), "spmv 2d==ref %s", name.c_str());
    expect(check_close(y2, yb), msg);
  }

  // SpMM check on one ordering
  {
    const int K = 8;
    std::vector<double> B((size_t)n * K), Cref((size_t)n * K),
        C1((size_t)n * K), C2((size_t)n * K);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(-1, 1);
    for (auto& v : B) v = u(rng);
    spmm_ref(a, B.data(), Cref.data(), K);
    spmm_1d(a, B.data(), C1.data(), K, 4);
    spmm_2d(a, B.data(), C2.data(), K, 4);
    expect(check_close(C1, Cref), "spmm 1d==ref");
    expect(check_close(C2, Cref), "spmm 2d==ref");
  }

  if (fails == 0) printf("ALL CHECKS PASSED\n");
  return fails;
}

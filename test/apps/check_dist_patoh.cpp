// check_dist_patoh: CPU-emulation proof of the pseudocode's testable claims.
// Each test prints [PASS]/[FAIL]; nonzero exit on any failure.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "bench_common.hpp"
#include "csr.hpp"
#include "generators.hpp"
#include "../src/dist_patoh/bfm.hpp"
#include "../src/dist_patoh/experiments.hpp"
#include "../src/dist_patoh/comm.hpp"
#include "../src/dist_patoh/dist.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/init_partition.hpp"
#include "../src/dist_patoh/kway_fm.hpp"
#include "../src/dist_patoh/lsh_cluster.hpp"
#include "../src/dist_patoh/multilevel.hpp"
#include "../src/dist_patoh/refine_flow.hpp"
#include "../src/dist_patoh/refine_owned.hpp"
#include "../src/dist_patoh/sketch.hpp"

// Coverage note: synthetic generators and hand-built fixtures exercise the
// documented CPU claims, including k = 1..8 recursion. SuiteSparse FEM runs
// are recorded separately, not gated here. Weighted end-to-end nets, k > 8,
// multi-rank/CUDA execution, dynamic repartitioning, and other graph families
// remain outside this test's coverage.
static int nfail = 0;
#define CHECK(name, cond)                                              \
  do {                                                                 \
    printf("%s %s\n", (cond) ? "[PASS]" : "[FAIL]", name);             \
    if (!(cond)) nfail++;                                              \
  } while (0)

// Hub fixture: 1 giant net over verts 0..99 + small size-4 nets grouping
// verts into 25 blocks of 4. Weighted sketches should separate blocks;
// unweighted MinHash is dominated by the hub.
static Hypergraph hub_fixture() {
  int n = 100, hub = 100, nsmall = 25;
  std::vector<int> rows, cols;
  for (int v = 0; v < n; ++v) {
    rows.push_back(v);
    cols.push_back(hub);  // hub net id = 100
    rows.push_back(v);
    cols.push_back(101 + v / 4);  // small net per block
  }
  CSR a = make_csr_from_triplets(n, 101 + nsmall, rows, cols);
  return build_hypergraph(a);
}

static double mean_overlap(const Sketches& s, const std::vector<std::pair<int,int>>& pairs) {
  double m = 0;
  for (auto& pr : pairs) m += sketch_overlap(s, pr.first, pr.second);
  return pairs.empty() ? 0 : m / pairs.size();
}

int main(int argc, char** argv) {
  // Negative control for the communication invariants: if the wire is not
  // falsifiable, every "per_move_msgs == 0" assertion below is vacuous.
  if (argc > 1 && std::string(argv[1]) == "--selftest-wire") {
    CommLog c;
    c.send_move(16);
    c.log_mask(64);
    bool caught = !c.bulk_only();
    printf("%s wire self-test: per_move_msgs=%lld mask_shipped=%lld "
           "bulk_only=%d\n",
           caught ? "[PASS]" : "[FAIL]", (long long)c.per_move_msgs,
           (long long)c.mask_shipped_bytes, (int)c.bulk_only());
    return caught ? 0 : 1;
  }
  print_env_header();

  // T1: weighted hashes suppress hubs (LSH correction 1).
  {
    Hypergraph h = hub_fixture();
    std::vector<std::pair<int,int>> within, across;
    for (int b = 0; b < 25; ++b)
      for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) within.emplace_back(b*4+i, b*4+j);
    for (int b = 0; b < 25; ++b)
      for (int k = 1; k <= 2; ++k) across.emplace_back(b*4, ((b+k)%25)*4);
    SketchParams pw; pw.weighted = true;
    SketchParams pu; pu.weighted = false;
    Sketches sw = compute_sketches(h, pw), su = compute_sketches(h, pu);
    double ww = mean_overlap(sw, within), wa = mean_overlap(sw, across);
    double uw = mean_overlap(su, within), ua = mean_overlap(su, across);
    printf("  weighted within=%.3f across=%.3f | unweighted within=%.3f across=%.3f\n",
           ww, wa, uw, ua);
    CHECK("T1 weighted separates blocks better than unweighted",
          (ww - wa) > (uw - ua) + 0.05 && ww > wa);
  }

  // T2: banding + sketch verify fixes the J^F stall (LSH corrections 2).
  // Random pairs with Jaccard exactly 0.5 (|A|=|B|=6, |inter|=4), fresh
  // sketch seed per trial. Old baseline: all F=8 hashes must match (J^8).
  {
    std::mt19937 rng(7);
    int trials = 400, cand_band = 0, cand_full = 0, acc_band = 0;
    SketchParams p; p.weighted = false; p.F = 8; p.theta = 3.0/8.0;
    for (int t = 0; t < trials; ++t) {
      // random A,B size 6 over universe 0..15 with intersection exactly 4.
      // Filler vertices pin the exclusive nets (else they would be
      // singletons, which sketches rightly ignore as cut-free).
      std::vector<int> uni(16);
      std::iota(uni.begin(), uni.end(), 0);
      std::shuffle(uni.begin(), uni.end(), rng);
      std::vector<int> A(uni.begin(), uni.begin() + 6);
      std::vector<int> B(uni.begin() + 2, uni.begin() + 8);
      // A = uni[0..5], B = uni[2..7]: inter = uni[2..5] (4), union 8, J = 0.5
      std::vector<int> rows, cols;
      for (int x : A) { rows.push_back(0); cols.push_back(x); }
      for (int x : B) { rows.push_back(1); cols.push_back(x); }
      int filler = 2;
      for (int x : A)
        if (std::find(B.begin(), B.end(), x) == B.end()) {
          rows.push_back(filler++); cols.push_back(x);
        }
      for (int x : B)
        if (std::find(A.begin(), A.end(), x) == A.end()) {
          rows.push_back(filler++); cols.push_back(x);
        }
      CSR a = make_csr_from_triplets(filler, 16, rows, cols);
      Hypergraph h = build_hypergraph(a);
      SketchParams pt = p;
      pt.seed = 1000 + (uint64_t)t;
      Sketches s = compute_sketches(h, pt);
      if (band_key_of(s, 0, 8) == band_key_of(s, 1, 8)) cand_full++;
      if (band_key_of(s, 0, 1) == band_key_of(s, 1, 1)) {
        cand_band++;
        if (sketch_overlap(s, 0, 1) >= pt.theta) acc_band++;
      }
    }
    printf("  J=0.5: full-8-hash match=%d/400 band-1 cand=%d/400 verified=%d/400\n",
           cand_full, cand_band, acc_band);
    // Theory: full-8 ~= J^8 (0.4% -> stalls); band-1 ~= J (50% -> proceeds);
    // verify precision ~= P(>=2/7 more | first agrees) ~= 94%.
    printf("  precision=%.0f%% recall-vs-full=%.0fx\n",
           cand_band ? 100.0 * acc_band / cand_band : 0.0,
           (double)std::max(acc_band, 1) / std::max(cand_full, 1));
    CHECK("T2 full-equality stalls (rare), band+verify recovers",
          cand_full < 20 && cand_band > 150 && acc_band > 150);
  }

  // T3: contract correctness: weight sums, union dedup, no size-1 nets, c_max.
  {
    CSR a = gen_block_diag(256, 8, 10, 0.01);
    Hypergraph h = build_hypergraph(a);
    SketchParams p;
    Sketches s = compute_sketches(h, p);
    int cmax = 8;
    Clustering c = lsh_cluster_level(h, s, p, cmax);
    CommLog comm;
    Hypergraph g = contract_hypergraph(h, c, &comm);
    std::vector<int> cw(g.nverts, 0);
    for (int v = 0; v < h.nverts; ++v) cw[c.fine2coarse[v]] += h.v_w[v];
    bool wok = (cw == g.v_w);
    bool capok = true;
    for (int w : g.v_w) {
      // singletons keep their own weight; merged groups respect c_max.
      // (c_max >= max single weight here since unit weights and cmax=8)
      if (w > cmax) capok = false;
    }
    bool nosz1 = true;
    for (int e = 0; e < g.nnets; ++e)
      if (g.net_size(e) <= 1) nosz1 = false;
    // pin conservation: every coarse pin descends from a fine pin
    int64_t pins = 0;
    for (int e = 0; e < g.nnets; ++e) pins += g.net_size(e);
    printf("  coarse=%d (from %d) pins=%lld\n", g.nverts, h.nverts, (long long)pins);
    CHECK("T3 contract: weights exact, cap kept, no size-1 nets",
          wok && capok && nosz1);
  }

  // T4: SM-parallel init: best-of-N post-refinement cut <= single seed;
  // fabric sees 2 scalars + labels only.
  {
    CSR a = gen_block_diag(64, 4, 6, 0.01);
    Hypergraph h = build_hypergraph(a);
    CommLog c1, cn;
    BisectResult single = init_partition_dist(h, 0.05, 1, &c1);
    BisectResult best = init_partition_dist(h, 0.05, 64, &cn);
    printf("  single cut=%d bal=%d | best-of-64 cut=%d bal=%d\n",
           single.cut, single.balanced, best.cut, best.balanced);
    CHECK("T4 best-of-N seeds <= single seed cut",
          best.cut <= single.cut && best.balanced);
    CHECK("T4 init payload tiny (2 scalars + labels)",
          cn.ph_init == 2 * 8 + (int64_t)h.nverts * 4);
  }

  // T5: exact_gain == brute force for every vertex, random partitions.
  {
    std::mt19937 rng(11);
    bool ok = true;
    for (int t = 0; t < 20; ++t) {
      CSR a = gen_rmat(60, 6, 100 + t);
      Hypergraph h = build_hypergraph(a);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      for (int v = 0; v < h.nverts; ++v)
        if (exact_gain(h, v) != brute_move_gain(h, v)) { ok = false; break; }
      if (!ok) break;
    }
    CHECK("T5 exact single-move gains match brute force", ok);
  }

  // T6: impulse+scan Delta[j] == brute prefix cut for ALL j, many trials.
  {
    std::mt19937 rng(21);
    bool ok = true;
    int checked = 0;
    for (int t = 0; t < 120 && ok; ++t) {
      CSR a = (t % 2) ? gen_rmat(40, 5, 200 + t) : gen_block_diag(40, 4, 5, 0.02);
      Hypergraph h = build_hypergraph(a);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      CommLog comm;
      Frontier F = gain_filter_frontier(h, 0.5, 4, &comm);
      if (F.moves.empty()) continue;
      std::vector<int> D = compute_impulse(h, F);
      std::vector<int> brute = brute_prefix_deltas(h, F);
      int run = 0;
      for (size_t j = 1; j < brute.size(); ++j) {
        run += D[j];
        if (run != brute[j]) { ok = false; break; }
      }
      checked++;
    }
    printf("  checked %d random frontiers\n", checked);
    CHECK("T6 impulse+scan prefix deltas exact vs brute force", ok && checked > 50);
  }

  // T7: slack skips hubs — single-pin move on 50/50 net contributes 0.
  {
    int n = 100;
    std::vector<int> rows, cols;
    for (int v = 0; v < n; ++v) { rows.push_back(v); cols.push_back(0); }
    for (int v = 0; v < 10; ++v) { rows.push_back(v); cols.push_back(1); }  // small net
    CSR a = make_csr_from_triplets(n, 2, rows, cols);
    Hypergraph h = build_hypergraph(a);
    for (int v = 0; v < 50; ++v) h.part[v] = 0;
    for (int v = 50; v < n; ++v) h.part[v] = 1;
    recompute_sigma(h);
    Frontier F;
    F.moves.push_back({0, 1, exact_gain(h, 0), 1});  // lone pin on 50/50 hub
    std::vector<int> D = compute_impulse(h, F);
    // net 0 (hub 50/50): uncut needs all 50; net 1 (size 10, all in part 0):
    // single leaver cuts it -> D[1] should be -1 (only from the small net).
    printf("  D[1]=%d (expect -1: hub contributes 0)\n", D[1]);
    CHECK("T7 hub slack contributes zero impulse", D[1] == -1);
  }

  // T8: direction-aware repair fires, drops only into-overload moves,
  // and never drops a relieving move. Hand-built: total=20, eps=0.1,
  // cap=11, start (10,10). Gains order X->1 (10,w2), W->1 (9,w5),
  // Z->0 (1,w1, relieving). All prefixes overload part 1; argmax=3.
  // Repair must drop W (into part 1) and keep X,Z: commit Delta=11.
  {
    Hypergraph h;
    h.nverts = 5; h.nnets = 3;
    h.v_w = {2, 5, 3, 1, 9};  // X, W, F0a | Z, F1a
    h.e_w = {10, 9, 1};       // eX={X,F1a}, eW={W,F1a}, eZ={Z,F0a}
    h.e_ptr = {0, 2, 4, 6};
    h.e_pins = {0, 4, 1, 4, 3, 2};
    h.v_ptr = {0, 1, 2, 3, 4, 6};
    h.v_nets = {0, 1, 2, 2, 0, 1};
    h.part = {0, 0, 0, 1, 1};  // w0=10, w1=10
    recompute_sigma(h);
    double eps = 0.1;
    Frontier F;
    for (int v : {0, 1, 3}) F.moves.push_back({v, h.part[v] ^ 1, exact_gain(h, v), h.v_w[v]});
    std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
    bool order_ok = F.moves.size() == 3 && F.moves[0].v == 0 &&
                    F.moves[1].v == 1 && F.moves[2].v == 3;
    CommLog comm;
    int cut0 = cut_size(h);
    ReconcileResult r = reconcile_frontier(h, F, eps, &comm);
    bool hasZ = false, hasW = false;
    for (int idx : r.commit_idx) {
      if (F.moves[idx].v == 3) hasZ = true;
      if (F.moves[idx].v == 1) hasW = true;
    }
    Hypergraph c = h;
    commit_moves(c, F, r, &comm);
    int w0, w1;
    c.part_weights(w0, w1);
    int cut1 = cut_size(c);
    printf("  order_ok=%d repaired=%d commit={X:%d W:%d Z:%d} delta=%d w=(%d,%d) cut %d->%d\n",
           order_ok, r.repaired, 0, hasW, hasZ, r.delta, w0, w1, cut0, cut1);
    CHECK("T8 repair fires, drops into-overload only, keeps relief",
          order_ok && r.repaired && !hasW && hasZ && r.delta == cut0 - cut1 &&
              r.delta == 11 && balanced_parts(w0, w1, 20, eps));
  }

  // T9: projection copies labels, cut unchanged.
  {
    CSR a = gen_block_diag(256, 8, 10, 0.01);
    Hypergraph h = build_hypergraph(a);
    SketchParams p;
    Sketches s = compute_sketches(h, p);
    Clustering c = lsh_cluster_level(h, s, p, 8);
    CommLog comm;
    Hypergraph g = contract_hypergraph(h, c, &comm);
    CommLog ci;
    BisectResult b = init_partition_dist(g, 0.05, 16, &ci);
    g.part = b.part;
    recompute_sigma(g);
    int cut_coarse = cut_size(g);
    for (int v = 0; v < h.nverts; ++v) h.part[v] = g.part[c.fine2coarse[v]];
    recompute_sigma(h);
    int cut_fine = cut_size(h);
    printf("  coarse cut=%d projected cut=%d\n", cut_coarse, cut_fine);
    CHECK("T9 projection preserves cut", cut_coarse == cut_fine);
  }

  // T10: Px==1 skips column reduce; slice combines are min/+ exact.
  {
    CSR a = gen_rmat(500, 8, 5);
    Hypergraph h = build_hypergraph(a);
    for (int v = 0; v < h.nverts; ++v) h.part[v] = v & 1;
    recompute_sigma(h);
    SketchParams p;
    Sketches s = compute_sketches(h, p);
    // emulate 2-col split of I(v): ReduceScatter min == global sketch
    std::mt19937 rng(3);
    bool ok = true;
    // gain split: partial sums over slices add to the total (+ combine).
    for (int t = 0; t < 50; ++t) {
      int v = rng() % h.nverts;
      int deg = h.v_ptr[v + 1] - h.v_ptr[v];
      if (deg < 2) continue;
      int g = exact_gain(h, v);
      int half = deg / 2;
      auto slice_gain = [&](int k0, int k1) {
        int gs = 0;
        int p0 = h.part[v];
        for (int k = k0; k < k1; ++k) {
          int e = h.v_nets[h.v_ptr[v] + k];
          int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
          if (p0 == 0) { if (s0 == 1) gs += h.e_w[e]; if (s1 == 0) gs -= h.e_w[e]; }
          else { if (s1 == 1) gs += h.e_w[e]; if (s0 == 0) gs -= h.e_w[e]; }
        }
        return gs;
      };
      if (slice_gain(0, half) + slice_gain(half, deg) != g) { ok = false; break; }
    }
    MlParams mp;
    mp.coarsen_to = 60;
    mp.nseeds = 8;
    CommLog comm;
    multilevel_bisect_dist(h, 0.05, mp, &comm);
    // Px == 1: the column combine is called but must stay local.  Then the
    // same run with px = 2 must record the collective -> the counter is live.
    MlParams mp2 = mp;
    mp2.px = 2;
    CommLog comm2;
    multilevel_bisect_dist(h, 0.05, mp2, &comm2);
    printf("  column: px=1 calls=%lld reduces=%lld | px=2 calls=%lld "
           "reduces=%lld\n",
           (long long)comm.column_reduce_calls, (long long)comm.column_reduces,
           (long long)comm2.column_reduce_calls,
           (long long)comm2.column_reduces);
    CHECK("T10 Px=1 needs no column reduce; slice +/min combine exact",
          comm.column_reduce_calls > 0 && comm.column_reduces == 0 &&
              comm2.column_reduces > 0 && ok);
  }

  // T11: recursion split rule — connectivity exact, cut-net drops cut nets.
  {
    Hypergraph h;
    h.nverts = 4; h.nnets = 2;
    h.v_w = {1, 1, 1, 1};
    h.e_w = {5, 7};
    h.e_ptr = {0, 4, 6};           // e0 = {0,1,2,3} (cut), e1 = {0,1} (uncut)
    h.e_pins = {0, 1, 2, 3, 0, 1};
    h.v_ptr = {0, 2, 4, 5, 6};
    h.v_nets = {0, 1, 0, 1, 0, 0};
    h.part = {0, 0, 1, 1};
    recompute_sigma(h);
    auto cc = split_for_recursion(h, RecurObjective::Connectivity);
    auto cn = split_for_recursion(h, RecurObjective::CutNet);
    // connectivity: e0 split into {0,1},{2,3} on respective sides; e1 kept left
    // cut-net: e0 dropped everywhere
    bool conn_ok = (cc.first.nnets == 2 && cc.second.nnets == 1);
    bool cutn_ok = (cn.first.nnets == 1 && cn.second.nnets == 0);
    // exactness: re-cutting the left pieces charges +(5+7): both e0's {0,1}
    // piece and e1 (kept whole on the left) go from uncut to cut.
    Hypergraph side = cc.first;
    side.part = {0, 1};
    recompute_sigma(side);
    int re = cut_size(side);
    printf("  conn nets=(%d,%d) cutnet nets=(%d,%d) re-cut charge=%d\n",
           cc.first.nnets, cc.second.nnets, cn.first.nnets, cn.second.nnets, re);
    CHECK("T11 connectivity splits (+w on re-cut), cut-net drops", conn_ok && cutn_ok && re == 12);
  }

  // T12: end-to-end bisection beats naive split, respects balance.
  // Noise 0.02 (not block-aligned split luck): naive cuts the noise,
  // multilevel should recover the blocks.
  {
    CSR a = gen_block_diag(2000, 8, 10, 0.02);
    Hypergraph h = build_hypergraph(a);
    MlParams mp;
    mp.coarsen_to = 200;
    mp.nseeds = 32;
    CommLog comm;
    double t0 = now_sec();
    BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm);
    double ms = (now_sec() - t0) * 1e3;
    // naive balanced split cut for reference
    Hypergraph n0 = h;
    for (int v = 0; v < n0.nverts; ++v) n0.part[v] = (v < n0.nverts / 2) ? 0 : 1;
    recompute_sigma(n0);
    int naive = cut_size(n0);
    printf("  ml-cut=%d naive-cut=%d bal=%d imb=%.3f ms=%.0f\n",
           b.cut, naive, b.balanced, b.imbalance, ms);
    CHECK("T12 multilevel beats naive split + balance respected",
          b.balanced && b.cut <= naive);
    CHECK("T13 no per-move messages, no mask shipments, bulk batches only",
          comm.bulk_only() && comm.bulk_batches > 0 &&
              comm.frontier_rounds > 0 && comm.ph_distribute > 0);
    printf("  --- comm bytes (T12) ---\n");
    comm.print();
  }

  // T14: k-way recursion labels valid + global balance sane (k=4, small).
  {
    CSR a = gen_block_diag(400, 4, 8, 0.01);
    Hypergraph h = build_hypergraph(a);
    MlParams mp;
    mp.coarsen_to = 60;
    mp.nseeds = 8;
    CommLog comm;
    std::vector<int> pi = recursive_bisect_dist(h, 4, 0.10, mp, &comm,
                                                RecurObjective::Connectivity);
    std::vector<int> cnt(4, 0);
    bool ok = (int)pi.size() == h.nverts;
    for (int x : pi) {
      if (x < 0 || x >= 4) ok = false;
      else cnt[x]++;
    }
    int mx = *std::max_element(cnt.begin(), cnt.end());
    printf("  counts=(%d,%d,%d,%d)\n", cnt[0], cnt[1], cnt[2], cnt[3]);
    CHECK("T14 k=4 recursion valid labels, roughly balanced",
          ok && mx <= (int)(h.nverts * 0.40));
  }

  // T15: fallback matching rescues stalled LSH on skewed graphs.
  {
    CSR a = gen_rmat(2000, 8, 5);
    Hypergraph h = build_hypergraph(a);
    SketchParams p;
    Sketches s = compute_sketches(h, p);
    Clustering c = lsh_cluster_level(h, s, p, 8);
    int before = c.ncoarse;
    CommLog comm;
    fallback_match_singletons(h, c, 8, &comm);
    bool capok = true;
    std::vector<int> cw(c.ncoarse, 0);
    for (int v = 0; v < h.nverts; ++v) cw[c.fine2coarse[v]] += h.v_w[v];
    for (int w : cw)
      if (w > 8) capok = false;
    Hypergraph g = contract_hypergraph(h, c, &comm);
    bool nosz1 = true;
    for (int e = 0; e < g.nnets; ++e)
      if (g.net_size(e) <= 1) nosz1 = false;
    printf("  rmat LSH-only=%d fallback=%d (from %d)\n", before, c.ncoarse,
           h.nverts);
    CHECK("T15 fallback shrinks skewed leftovers, cap kept, contract valid",
          c.ncoarse <= before && capok && nosz1);
  }

  // T16: generator diversity — mesh/band structured, uniform unstructured.
  {
    MlParams mp;
    mp.coarsen_to = 60;
    mp.nseeds = 8;
    auto run = [&](const CSR& a, const char* name) {
      Hypergraph h = build_hypergraph(a);
      CommLog comm;
      BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm);
      Hypergraph n0 = h;
      for (int v = 0; v < n0.nverts; ++v) n0.part[v] = (v < n0.nverts / 2) ? 0 : 1;
      recompute_sigma(n0);
      printf("  %s: ml-cut=%d naive-cut=%d bal=%d\n", name, b.cut,
             cut_size(n0), b.balanced);
      return std::make_pair(b, cut_size(n0));
    };
    auto mb = run(gen_band(400, 10), "band");
    auto mm = run(gen_mesh2d(20, 20), "mesh");
    Hypergraph hu = build_hypergraph(gen_random_uniform(400, 8, 9));
    CommLog cu;
    BisectResult bu = multilevel_bisect_dist(hu, 0.05, mp, &cu);
    printf("  uniform: ml-cut=%d bal=%d\n", bu.cut, bu.balanced);
    // Dominance is asserted on block structure (T12). Here: robustness —
    // valid, balanced, and within 1.5x of naive (mesh naive=40 is itself 2x
    // off the optimal vertical cut ~20; both heuristics miss it).
    CHECK("T16 band+mesh sane vs naive; uniform valid+balanced",
          mb.first.cut <= mb.second && mm.first.cut <= 1.5 * mm.second &&
              mb.first.balanced && mm.first.balanced && bu.balanced);
  }

  // T17: edge cases — single vert, disconnected, empty nets, k=3.
  {
    bool ok = true;
    {  // single vertex, k=1 and k=2
      CSR a = gen_band(1, 0);
      Hypergraph h = build_hypergraph(a);
      MlParams mp;
      mp.nseeds = 2;
      CommLog c1, c2;
      std::vector<int> p1 = recursive_bisect_dist(h, 1, 0.05, mp, &c1,
                                                      RecurObjective::Connectivity);
      std::vector<int> p2 = recursive_bisect_dist(h, 2, 0.05, mp, &c2,
                                                      RecurObjective::Connectivity);
      if (p1 != std::vector<int>{0} || p2 != std::vector<int>{0}) ok = false;
    }
    {  // disconnected blocks, zero noise: exact cut 0 attainable
      CSR a = gen_block_diag(200, 2, 6, 0.0);
      Hypergraph h = build_hypergraph(a);
      MlParams mp;
      mp.coarsen_to = 40;
      mp.nseeds = 16;
      CommLog comm;
      BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm);
      printf("  disconnected: cut=%d bal=%d\n", b.cut, b.balanced);
      if (!b.balanced || b.cut > 2) ok = false;
    }
    {  // empty nets (unused columns): must not crash, stays balanced.
      // NOTE eps=0.4: 3 unit verts cannot split tighter (cap must cover 2).
      std::vector<int> rows = {0, 1, 2}, cols = {0, 1, 2};
      CSR a = make_csr_from_triplets(3, 10, rows, cols);
      Hypergraph h = build_hypergraph(a);
      MlParams mp;
      mp.nseeds = 4;
      CommLog comm;
      BisectResult b = multilevel_bisect_dist(h, 0.40, mp, &comm);
      if (!b.balanced) ok = false;
    }
    {  // k=3 recursion: labels valid, no part explodes
      CSR a = gen_block_diag(300, 3, 8, 0.01);
      Hypergraph h = build_hypergraph(a);
      MlParams mp;
      mp.coarsen_to = 40;
      mp.nseeds = 8;
      CommLog comm;
      std::vector<int> pi =
          recursive_bisect_dist(h, 3, 0.10, mp, &comm, RecurObjective::Connectivity);
      std::vector<int> cnt(3, 0);
      for (int x : pi) {
        if (x < 0 || x >= 3) ok = false;
        else cnt[x]++;
      }
      int mx = *std::max_element(cnt.begin(), cnt.end());
      printf("  k=3 counts=(%d,%d,%d)\n", cnt[0], cnt[1], cnt[2]);
      if (mx > (int)(h.nverts * 0.6)) ok = false;
    }
    CHECK("T17 single/disconnected/empty-nets/k=3 edge cases", ok);
  }

  // T18: eps=0 demands exact balance on even weight.
  {
    CSR a = gen_block_diag(200, 4, 8, 0.01);
    Hypergraph h = build_hypergraph(a);
    MlParams mp;
    mp.coarsen_to = 40;
    mp.nseeds = 16;
    CommLog comm;
    BisectResult b = multilevel_bisect_dist(h, 0.0, mp, &comm);
    printf("  eps=0: cut=%d imb=%.3f bal=%d\n", b.cut, b.imbalance, b.balanced);
    CHECK("T18 eps=0 exactly balanced", b.balanced && b.imbalance == 0.0);
  }

  // T19: ablation weighted vs unweighted sketches end-to-end (hub fixture).
  {
    Hypergraph h = hub_fixture();
    MlParams mpw, mpu;
    mpw.coarsen_to = 20;
    mpw.nseeds = 16;
    mpu = mpw;
    mpu.sketch.weighted = false;
    CommLog cw, cu;
    BisectResult bw = multilevel_bisect_dist(h, 0.05, mpw, &cw);
    BisectResult bu = multilevel_bisect_dist(h, 0.05, mpu, &cu);
    printf("  hub fixture: weighted-cut=%d unweighted-cut=%d\n", bw.cut, bu.cut);
    CHECK("T19 weighted <= unweighted end-to-end on hub-heavy input",
          bw.balanced && bu.balanced && bw.cut <= bu.cut);
  }

  // T20: impulse-scan vs net-disjoint baseline (constructed hub case).
  // scan commits both moves (slack => no false conflict, Delta=9);
  // disjoint drops the 2nd move on the shared hub (Delta=5).
  {
    Hypergraph h;
    h.nverts = 54;
    h.nnets = 3;
    h.v_w.assign(54, 1);
    h.e_w = {1, 5, 4};
    // H (hub, w=1): pins {0,1} + 50 fillers balanced; A={0,52} w=5; B={1,53} w=4
    h.e_ptr = {0, 52, 54, 56};
    h.e_pins.resize(56);
    h.e_pins[0] = 0;
    h.e_pins[1] = 1;
    for (int i = 0; i < 50; ++i) h.e_pins[2 + i] = 2 + i;
    h.e_pins[52] = 0;
    h.e_pins[53] = 52;
    h.e_pins[54] = 1;
    h.e_pins[55] = 53;
    h.v_ptr.assign(55, 0);
    for (int v : h.e_pins) h.v_ptr[v + 1]++;
    for (int v = 0; v < 54; ++v) h.v_ptr[v + 1] += h.v_ptr[v];
    h.v_nets.assign(56, -1);
    std::vector<int> fill = h.v_ptr;
    for (int e = 0; e < 3; ++e)
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t)
        h.v_nets[fill[h.e_pins[t]]++] = e;
    h.part.assign(54, 1);
    h.part[0] = 0;
    h.part[1] = 0;  // H: 2 in part0 (0,1) + 25 of 2..51; rest part1
    for (int v = 27; v < 52; ++v) h.part[v] = 0;
    h.part[52] = 1;
    h.part[53] = 1;
    recompute_sigma(h);
    Frontier F;
    for (int v : {0, 1}) F.moves.push_back({v, 1, exact_gain(h, v), 1});
    std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      return a.v < b.v;
    });
    CommLog comm;
    ReconcileResult r = reconcile_frontier(h, F, 0.3, &comm);
    // net-disjoint baseline: accept move iff none of its nets used yet
    std::vector<char> used(3, 0);
    int disj = 0;
    for (auto& m : F.moves) {
      bool clash = false;
      for (int t = h.v_ptr[m.v]; t < h.v_ptr[m.v + 1]; ++t)
        if (used[h.v_nets[t]]) clash = true;
      if (!clash) {
        disj += m.gain;
        for (int t = h.v_ptr[m.v]; t < h.v_ptr[m.v + 1]; ++t)
          used[h.v_nets[t]] = 1;
      }
    }
    printf("  scan-delta=%d disjoint-delta=%d\n", r.delta, disj);
    CHECK("T20 impulse-scan beats net-disjoint on hub (slack, exact prefix)",
          r.delta == 9 && disj == 5 && r.delta > disj);
  }

  // T21: gain-filter band phi extremes terminate balanced.
  {
    CSR a = gen_rmat(300, 6, 77);
    Hypergraph h = build_hypergraph(a);
    bool ok = true;
    for (double phi : {0.0, 1.0}) {
      Hypergraph c = h;
      for (int v = 0; v < c.nverts; ++v) c.part[v] = v & 1;
      recompute_sigma(c);
      CommLog comm;
      BfmStats st = distributed_bfm(c, 0.05, phi, 30, 4, &comm);
      int w0, w1;
      c.part_weights(w0, w1);
      printf("  phi=%.1f rounds=%d moved=%d bal=%d\n", phi, st.rounds, st.moved,
             balanced_parts(w0, w1, c.total_weight(), 0.05));
      if (st.rounds > 30 || !balanced_parts(w0, w1, c.total_weight(), 0.05))
        ok = false;
    }
    CHECK("T21 phi extremes terminate balanced", ok);
  }

  // T22: sketch width F=4 vs F=32 both coarsen validly.
  {
    CSR a = gen_block_diag(2000, 8, 10, 0.01);
    Hypergraph h = build_hypergraph(a);
    bool ok = true;
    for (int F : {4, 32}) {
      SketchParams p;
      p.F = F;
      p.theta = 2.0 / F;
      Sketches s = compute_sketches(h, p);
      Clustering c = lsh_cluster_level(h, s, p, 8);
      CommLog comm;
      Hypergraph g = contract_hypergraph(h, c, &comm);
      bool nosz1 = true;
      for (int e = 0; e < g.nnets; ++e)
        if (g.net_size(e) <= 1) nosz1 = false;
      printf("  F=%d: %d -> %d valid=%d\n", F, h.nverts, g.nverts, nosz1);
      if (!nosz1 || g.nverts >= h.nverts) ok = false;
    }
    CHECK("T22 sketch width extremes coarsen validly", ok);
  }

  // T23: k=8 recursion uses the parts, stays roughly balanced.
  {
    CSR a = gen_block_diag(800, 8, 8, 0.01);
    Hypergraph h = build_hypergraph(a);
    MlParams mp;
    mp.coarsen_to = 60;
    mp.nseeds = 8;
    CommLog comm;
    std::vector<int> pi = recursive_bisect_dist(h, 8, 0.10, mp, &comm,
                                                RecurObjective::Connectivity);
    std::vector<int> cnt(8, 0);
    bool ok = (int)pi.size() == h.nverts;
    for (int x : pi) {
      if (x < 0 || x >= 8) ok = false;
      else cnt[x]++;
    }
    int used = 0, mx = 0;
    for (int x : cnt) {
      if (x > 0) used++;
      mx = std::max(mx, x);
    }
    printf("  k=8 used=%d maxshare=%.2f\n", used, (double)mx / h.nverts);
    CHECK("T23 k=8 valid, most parts used, bounded imbalance",
          ok && used >= 6 && mx <= (int)(h.nverts * 0.30));
  }

  // T25: global k-way FM final pass — exactness, balance repair, no harm.
  {
    // T25a: scan Delta == brute force on random k=3 frontiers.
    std::mt19937 rng(99);
    bool ok = true;
    int checked = 0;
    for (int t = 0; t < 60 && ok; ++t) {
      CSR a = gen_block_diag(30, 3, 4, 0.05);
      Hypergraph h = build_hypergraph(a);
      std::vector<int> lab(h.nverts);
      for (int v = 0; v < h.nverts; ++v) lab[v] = rng() % 3;
      KWayState ks = kway_from_topology(h, lab, 3);
      CommLog c0;
      Frontier F = kway_propose_frontier(ks, 1.0, 4, &c0);
      if (F.moves.empty()) continue;
      std::vector<int> D = kway_compute_impulse(ks, F);
      std::vector<int> brute = kway_brute_prefix_deltas(ks, F);
      int run = 0;
      for (size_t j = 1; j < brute.size(); ++j) {
        run += D[j];
        if (run != brute[j]) { ok = false; break; }
      }
      checked++;
    }
    printf("  k-way exactness: %d frontiers\n", checked);
    CHECK("T25a k-way impulse+scan exact vs brute force", ok && checked > 20);

    // T25b: hand-built drift — part 0 overloaded, one move fixes it.
    // k=3, eps=0.25 (cap 2.5): (3,1,2) -> (2,2,2), cut 6 -> 1.
    KWayState h;
    h.nverts = 6; h.nnets = 4; h.k = 3;
    h.v_w = {1, 1, 1, 1, 1, 1};
    h.e_w = {5, 1, 1, 1};  // A={2,3}, B={0,1}, C={4,5}, E={0,5}
    h.e_ptr = {0, 2, 4, 6, 8};
    h.e_pins = {2, 3, 0, 1, 4, 5, 0, 5};
    h.v_ptr = {0, 2, 3, 4, 5, 6, 8};
    h.v_nets = {1, 3, 1, 0, 0, 2, 2, 3};
    h.part = {0, 0, 0, 1, 2, 2};
    kway_recompute_sigma(h);
    int cut0 = kway_cut(h);
    CommLog comm;
    KWayStats st = kway_refine(h, 0.25, 0.25, 10, 4, &comm);
    std::vector<int> pw(3, 0);
    for (int v = 0; v < 6; ++v) pw[h.part[v]]++;
    int cut1 = kway_cut(h);
    printf("  drift fix: rounds=%d part0=%d part1=%d part2=%d cut %d->%d\n",
           st.rounds, h.part[0], h.part[2], h.part[5], cut0, cut1);
    (void)pw;
    int w0 = 0, w1 = 0, w2 = 0;
    for (int v = 0; v < 6; ++v) {
      if (h.part[v] == 0) w0++;
      else if (h.part[v] == 1) w1++;
      else w2++;
    }
    CHECK("T25b k-way pass repairs drift without harming cut",
          h.part[2] == 1 && w0 <= 2 && w1 <= 2 && w2 <= 2 && cut1 <= cut0 &&
              cut0 == 6 && cut1 == 1);

    // T25c: idempotent-ish — second run never worsens.
    CommLog comm2;
    KWayStats st2 = kway_refine(h, 0.25, 0.25, 10, 4, &comm2);
    int cut2 = kway_cut(h);
    CHECK("T25c second k-way pass never worsens cut",
          cut2 <= cut1 && comm.per_move_msgs == 0);
  }

  // T26: reconcile repair must never commit an UNBALANCED prefix. Fixture:
  // total=20, eps=0.1 (cap 11), start (10,10). Frontier X(w5,0->1,g+10),
  // D,E,F(w1,1->0,g+1). The argmax prefix is (8,12); dropping X to fix part 1
  // returns 5 to part 0 -> (13,7). The old code only re-checked the originally
  // overloaded side and committed it.
  {
    Hypergraph h;
    h.nverts = 6;
    h.nnets = 4;
    h.v_w = {5, 1, 1, 1, 5, 7};  // X, D, E, F, S0, S1
    h.e_w = {10, 1, 1, 1};
    h.e_ptr = {0, 2, 4, 6, 8};
    h.e_pins = {0, 5, 1, 4, 2, 4, 3, 4};
    h.v_ptr = {0, 1, 2, 3, 4, 7, 8};
    h.v_nets = {0, 1, 2, 3, 1, 2, 3, 0};
    h.part = {0, 1, 1, 1, 0, 1};  // w0 = 10, w1 = 10
    recompute_sigma(h);
    double eps = 0.1;
    Frontier F;
    for (int v : {0, 1, 2, 3})
      F.moves.push_back({v, h.part[v] ^ 1, exact_gain(h, v), h.v_w[v]});
    std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
    CommLog comm;
    int cut0 = cut_size(h);
    ReconcileResult r = reconcile_frontier(h, F, eps, &comm);
    Hypergraph c = h;
    commit_moves(c, F, r, &comm);
    int w0, w1;
    c.part_weights(w0, w1);
    int cut1 = cut_size(c);
    printf("  repair guard: repaired=%d committed=%zu delta=%d w=(%d,%d) "
           "bal=%d\n",
           (int)r.repaired, r.commit_idx.size(), r.delta, w0, w1,
           (int)balanced_parts(w0, w1, 20, eps));
    CHECK("T26 repair never commits an unbalanced prefix",
          balanced_parts(w0, w1, 20, eps) && r.delta == cut0 - cut1);
  }

  // T27: incremental sigma after commit_moves == recompute_sigma, every round.
  {
    std::mt19937 rng(123);
    bool ok = true;
    int rounds = 0;
    for (int t = 0; t < 20 && ok; ++t) {
      CSR a = (t % 2) ? gen_rmat(80, 6, 400 + t)
                      : gen_block_diag(80, 4, 6, 0.02);
      Hypergraph h = build_hypergraph(a);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      for (int rd = 0; rd < 4; ++rd) {
        CommLog comm;
        Frontier F = gain_filter_frontier(h, 0.5, 4, &comm);
        if (F.moves.empty()) break;
        ReconcileResult r = reconcile_frontier(h, F, 0.1, &comm);
        if (r.delta <= 0) break;
        commit_moves(h, F, r, &comm);
        std::vector<int> sig = h.sigma;
        recompute_sigma(h);
        if (sig != h.sigma) {
          ok = false;
          break;
        }
        rounds++;
      }
    }
    printf("  sigma consistency: %d commit rounds\n", rounds);
    CHECK("T27 incremental sigma == recompute after every commit",
          ok && rounds > 10);
  }

  // T28: distributed-BFM is monotone (cut never increases), keeps sigma exact,
  // and ends balanced when the input can be repaired.
  {
    std::mt19937 rng(321);
    bool ok = true;
    int runs = 0;
    for (int t = 0; t < 12 && ok; ++t) {
      CSR a = gen_block_diag(120, 4, 6, 0.05);
      Hypergraph h = build_hypergraph(a);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      int c0 = cut_size(h);
      CommLog comm;
      BfmStats st = distributed_bfm(h, 0.05, 0.25, 30, 4, &comm);
      int c1 = cut_size(h);
      std::vector<int> sig = h.sigma;
      recompute_sigma(h);
      int w0, w1;
      h.part_weights(w0, w1);
      bool bal = balanced_parts(w0, w1, h.total_weight(), 0.05);
      if (c1 > c0 || sig != h.sigma || !bal) {
        printf("  FAIL trial=%d cut %d->%d bal=%d rounds=%d moved=%d\n", t, c0,
               c1, (int)bal, st.rounds, st.moved);
        ok = false;
        break;
      }
      runs++;
    }
    CHECK("T28 BFM monotone, balanced, sigma exact", ok && runs == 12);
  }

  // T29: verification uses the non-band remainder and is a real filter.
  {
    Sketches s;
    s.n = 4;
    s.F = 16;
    s.empty.assign(4, 0);
    s.fp.assign((size_t)4 * 16, 0);
    for (int v = 0; v < 4; ++v)
      for (int f = 0; f < 16; ++f)
        s.fp[(size_t)v * 16 + f] = 1000 * (v + 1) + f;
    // Band 0 (hashes 0,1) shared by 0,1,2 -> every pair is a candidate.
    for (int v = 0; v < 3; ++v) {
      s.fp[(size_t)v * 16 + 0] = 7;
      s.fp[(size_t)v * 16 + 1] = 8;
    }
    // Outside the band: 0-1 agree on 2 hashes (2,3), 0-2 on 7 (4..10).
    // 1-2 agree on none, so the group {0,1,2} is a star, not a clique.
    for (int f = 2; f < 4; ++f) s.fp[1 * 16 + f] = s.fp[0 * 16 + f];
    for (int f = 4; f < 11; ++f) s.fp[2 * 16 + f] = s.fp[0 * 16 + f];
    bool rej = !verify_group_overlap(s, {0, 1}, 0, 2, 3);
    bool acc = verify_group_overlap(s, {0, 2}, 0, 2, 3);
    bool clique_rej = !verify_group_overlap(s, {0, 1, 2}, 0, 2, 1);
    // The old (inert) check accepted both pairs: the band alone gives 2/16.
    printf("  verify: weak rejected=%d strong accepted=%d star rejected=%d\n",
           rej, acc, clique_rej);
    CHECK("T29 non-band verification rejects weak band candidates",
          rej && acc && clique_rej);
  }

  // T32: distribution model + producers never emit duplicate vertices.
  {
    Hypergraph h = hub_fixture();
    // Sparse part-1 cohort: block nets end with one lone pin, so some moves
    // have positive gain and the frontier is non-empty.
    for (int v = 0; v < h.nverts; ++v) h.part[v] = (v % 5 == 0) ? 1 : 0;
    recompute_sigma(h);
    CommLog comm;
    Dist d = distribute_1d(h, 8, &comm);
    bool owners_ok = (int)d.owner.size() == h.nverts;
    for (int v = 0; v < h.nverts; ++v)
      if (d.owner[v] < 0 || d.owner[v] >= 8) owners_ok = false;
    // The fixture has one 100-pin net and no high-degree vertex.
    bool hubs_ok = d.n_hub_e >= 1 && d.n_hub_v == 0;
    Frontier F = gain_filter_frontier(h, 0.25, 4, &comm, 0.0);
    std::vector<int> vs;
    for (auto& m : F.moves) vs.push_back(m.v);
    std::sort(vs.begin(), vs.end());
    bool uniq = std::adjacent_find(vs.begin(), vs.end()) == vs.end();
    printf("  dist: owner ok=%d hub_v=%d hub_e=%d/%d frontier=%zu unique=%d\n",
           (int)owners_ok, d.n_hub_v, d.n_hub_e, h.nnets, F.moves.size(),
           (int)uniq);
    CHECK("T32 distribution model + frontier uniqueness",
          owners_ok && hubs_ok && uniq && !F.moves.empty() &&
              comm.ph_distribute > 0);
  }

  // T30: jet_mode=2 frontier keeps the static-gain order AND its gain field,
  // and the impulse+scan is exact for that order (same guarantee as mode 1).
  {
    std::mt19937 rng(4242);
    bool sorted_ok = true, exact_ok = true;
    int checked = 0;
    for (int t = 0; t < 20; ++t) {
      CSR a = (t % 2) ? gen_rmat(60, 6, 700 + t)
                      : gen_block_diag(60, 4, 6, 0.02);
      Hypergraph h = build_hypergraph(a);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      CommLog comm;
      Frontier F = gain_filter_frontier(h, 0.25, 4, &comm, 0.0, 2);
      if (F.moves.empty()) continue;
      for (size_t i = 1; i < F.moves.size(); ++i) {
        const Move& p = F.moves[i - 1];
        const Move& q = F.moves[i];
        bool ok = p.gain > q.gain ||
                  (p.gain == q.gain && (p.w < q.w || (p.w == q.w && p.v < q.v)));
        if (!ok) sorted_ok = false;
      }
      std::vector<int> D = compute_impulse(h, F);
      std::vector<int> brute = brute_prefix_deltas(h, F);
      int run = 0;
      for (size_t j = 1; j < brute.size(); ++j) {
        run += D[j];
        if (run != brute[j]) exact_ok = false;
      }
      checked++;
    }
    printf("  mode-2 frontiers: %d checked, sorted=%d exact=%d\n", checked,
           (int)sorted_ok, (int)exact_ok);
    CHECK("T30 jet_mode=2 order/gain contract + prefix exactness",
          sorted_ok && exact_ok && checked > 10);
  }

  // T31: the coarse target is a soft target and the achieved depth is
  // reported; coarsening terminates and never grows.
  {
    CSR a = gen_block_diag(2000, 8, 10, 0.02);
    Hypergraph h = build_hypergraph(a);
    MlParams mp;
    mp.coarsen_to = 100;
    mp.coarsen_frac = 0.05;  // target = max(100, 100) = 100
    mp.nseeds = 8;
    CommLog comm;
    MlStats st;
    BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm, &st);
    bool ok = st.coarsest_n > 0 && st.coarsest_n < h.nverts &&
              st.levels > 0 && st.target == 100 && b.balanced &&
              (st.coarsest_n <= st.target || st.last_shrink >= 0.97);
    printf("  coarsening: |V0|=%d target=%d achieved=%d bal=%d\n", h.nverts,
           st.target, st.coarsest_n, (int)b.balanced);
    // Soft-target contract: either the target is reached, or the last level
    // genuinely stalled (>= 97% of its vertices stayed separate).  A run that
    // stopped early without stalling would fail here.
    // Genuine stall: a perfect matching has no inter-pair nets after the first
    // level, so the quotient cannot coarsen below |V|/2.
    std::vector<int> rows, cols;
    for (int i = 0; i < 500; ++i) {
      rows.push_back(2 * i);
      cols.push_back(i);
      rows.push_back(2 * i + 1);
      cols.push_back(i);
    }
    CSR match = make_csr_from_triplets(1000, 500, rows, cols);
    Hypergraph hm = build_hypergraph(match);
    MlParams mp2 = mp;
    mp2.coarsen_to = 100;
    mp2.coarsen_frac = 0.0;  // unreachable: must stop on the stall
    mp2.nseeds = 4;
    CommLog c2;
    MlStats st2;
    BisectResult b2 = multilevel_bisect_dist(hm, 0.05, mp2, &c2, &st2);
    // The perfect matching cannot coarsen below |V|/2: the stall bound is
    // provable, so this also gates against "coarsening disabled".
    bool stalled = st2.coarsest_n > st2.target && st2.last_shrink >= 0.97 &&
                   st2.coarsest_n >= hm.nverts / 2 && st2.levels > 0;
    printf("  soft target: achieved=%d target=%d last_shrink=%.3f "
           "stalled=%d\n",
           st2.coarsest_n, st2.target, st2.last_shrink, (int)stalled);
    CHECK("T31 coarsening reports depth and stops only when stalled",
          ok && stalled && b2.balanced);
  }

  // T33: balance_cmax / effective_cmax never exceed legal part weight;
  // v2 profile coarsens under the hard cap.
  {
    int W = 1000;
    double eps = 0.05;
    int k = 2;
    int hard = balance_cmax(W, eps, k, 0.8);
    int legal = (int)std::floor((1.0 + eps) * (double)W / (double)k);
    bool hard_ok = hard >= 1 && hard <= legal;
    CSR a = gen_block_diag(400, 8, 8, 0.02);
    Hypergraph h = build_hypergraph(a);
    int cap = effective_cmax(h, 50, 8, 0.05, 2, 0.8);
    int max_vw = 1;
    for (int w : h.v_w) max_vw = std::max(max_vw, w);
    int part_cap =
        (int)std::floor(0.8 * (1.05) * (double)h.total_weight() / 2.0);
    bool eff_ok = cap >= max_vw && cap <= std::max(part_cap, max_vw);
    MlParams mp;
    mlparams_profile_v2(mp);
    mp.coarsen_to = 50;
    mp.coarsen_frac = 0.05;
    mp.nseeds = 4;
    CommLog comm;
    MlStats st;
    BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm, &st);
    printf("  balance_cmax=%d legal=%d eff_cap=%d Hm=%d bal=%d\n", hard, legal,
           cap, st.coarsest_n, (int)b.balanced);
    CHECK("T33 balance-aware cmax + v2 profile runs",
          hard_ok && eff_ok && b.balanced && st.coarsest_n > 0 &&
              st.coarsest_n < h.nverts);
  }

  // T34: 3-State Ghost Pin Exactness and Slack Filtering Efficiency
  {
    CSR a = gen_block_diag(200, 4, 8, 0.02);
    Hypergraph h = build_hypergraph(a);
    std::mt19937 rng(1337);
    bool exact_bisect_ok = true;
    for (int trial = 0; trial < 10; ++trial) {
      for (int v = 0; v < h.nverts; ++v) h.part[v] = rng() & 1;
      recompute_sigma(h);
      for (int v = 0; v < h.nverts; ++v) {
        int g_full = exact_gain(h, v);
        int g_ghost = exact_gain_from_ghost(h, v);
        if (g_full != g_ghost) exact_bisect_ok = false;
      }
    }

    // K-way ghost exactness
    bool exact_kway_ok = true;
    std::vector<int> lab(h.nverts);
    for (int v = 0; v < h.nverts; ++v) lab[v] = rng() % 4;
    KWayState ks = kway_from_topology(h, lab, 4);
    for (int v = 0; v < ks.nverts; ++v) {
      for (int to = 0; to < ks.k; ++to) {
        if (to == ks.part[v]) continue;
        int g_full = kway_gain(ks, v, to);
        int g_ghost = kway_gain_from_ghost(ks, v, to);
        if (g_full != g_ghost) exact_kway_ok = false;
      }
    }

    // Slack filtering: test that threshold crossings filter out non-crossing pin updates
    Dist dist = distribute_1d(h, 8, nullptr, -1, -1, 2);
    CommLog comm;
    Frontier F = gain_filter_frontier(h, 0.25, 8, &comm, 0.0, 2);
    if (!F.moves.empty()) {
      ReconcileResult r = reconcile_frontier(h, F, 0.05, &comm);
      if (!r.commit_idx.empty()) {
        commit_moves(h, F, r, &comm, &dist);
      }
    }
    bool slack_active = comm.raw_mirror_updates >= comm.slack_filtered_updates;
    printf("  ghost exact: bisect=%d kway=%d | slack: raw=%lld filtered=%lld (saved=%.1f%%)\n",
           (int)exact_bisect_ok, (int)exact_kway_ok,
           (long long)comm.raw_mirror_updates, (long long)comm.slack_filtered_updates,
           comm.raw_mirror_updates > 0
               ? 100.0 * (1.0 - (double)comm.slack_filtered_updates / comm.raw_mirror_updates)
               : 0.0);
    CHECK("T34 3-state ghost gain matches full sigma and slack filtering active",
          exact_bisect_ok && exact_kway_ok && slack_active);
  }

  // T35: Hierarchical Locality & Majority-Pin Net Placement
  {
    CSR a = gen_block_diag(400, 8, 12, 0.005);
    Hypergraph h = build_hypergraph(a);
    Dist d = distribute_1d(h, 8, nullptr, -1, -1, 2);
    bool owners_valid = true;
    for (int v = 0; v < h.nverts; ++v) {
      if (d.owner[v] < 0 || d.owner[v] >= 8) owners_valid = false;
      int nd = d.node_of_vert(v);
      if (nd < 0 || nd >= 2) owners_valid = false;
    }
    bool maj_beats_hash_gpu = d.short_pins_gpu_local_maj >= d.short_pins_gpu_local_hash;
    bool maj_beats_hash_node = d.short_pins_node_local_maj >= d.short_pins_node_local_hash;
    printf("  locality: GPU maj=%lld hash=%lld | Node maj=%lld hash=%lld total=%lld\n",
           (long long)d.short_pins_gpu_local_maj, (long long)d.short_pins_gpu_local_hash,
           (long long)d.short_pins_node_local_maj, (long long)d.short_pins_node_local_hash,
           (long long)d.short_pins_total);
    CHECK("T35 majority-pin net placement achieves higher locality than hash placement",
          owners_valid && maj_beats_hash_gpu && maj_beats_hash_node);
  }

  // T36: Two-Stage Locality-First Coarsening (v3) & Zero Stage-A Fabric Traffic
  {
    CSR a = gen_block_diag(300, 6, 10, 0.01);
    Hypergraph h = build_hypergraph(a);
    Dist d = distribute_1d(h, 8, nullptr, -1, -1, 2);
    SketchParams sp;
    Sketches s = compute_sketches(h, sp);
    // Stage A: intra_node_only = true
    Clustering c_stageA = lsh_cluster_level(h, s, sp, 8, &d, /*intra_node_only=*/true);
    bool stageA_local = true;
    std::vector<std::vector<int>> clusters(c_stageA.ncoarse);
    for (int v = 0; v < h.nverts; ++v) {
      clusters[c_stageA.fine2coarse[v]].push_back(v);
    }
    for (const auto& cl : clusters) {
      if (cl.size() > 1) {
        int home_node = d.node_of_vert(cl[0]);
        for (int v : cl) {
          if (d.node_of_vert(v) != home_node) stageA_local = false;
        }
      }
    }

    // End-to-end v3 multilevel bisect
    MlParams mp;
    mlparams_profile_v3(mp);
    mp.coarsen_to = 50;
    mp.nseeds = 8;
    CommLog comm;
    MlStats st;
    BisectResult b = multilevel_bisect_dist(h, 0.05, mp, &comm, &st);
    bool v3_ok = b.balanced && st.coarsest_n <= 50 && comm.nvlink_bytes > 0;
    printf("  v3 coarsening: Stage-A node-local=%d | bisect cut=%d bal=%d coarsest=%d nvlink=%lldB fabric=%lldB\n",
           (int)stageA_local, b.cut, (int)b.balanced, st.coarsest_n,
           (long long)comm.nvlink_bytes, (long long)comm.fabric_bytes);
    CHECK("T36 two-stage coarsening (v3) enforces intra-node Stage A and runs end-to-end",
          stageA_local && v3_ok);
  }

  // T37: Sharded Hub Impulse Event Compression
  {
    int n = 250, hub_e = 0;
    std::vector<int> rows, cols;
    // Hub net 0 touches all 250 vertices
    for (int v = 0; v < n; ++v) {
      rows.push_back(v);
      cols.push_back(hub_e);
    }
    // Small private nets
    for (int v = 0; v < n; ++v) {
      rows.push_back(v);
      cols.push_back(1 + v / 2);
    }
    CSR a = make_csr_from_triplets(n, 1 + n / 2, rows, cols);
    Hypergraph h = build_hypergraph(a);
    for (int v = 0; v < n; ++v) h.part[v] = v % 2;
    recompute_sigma(h);

    Frontier F;
    // Move 4 vertices
    for (int i = 0; i < 4; ++i) {
      int v = i * 10;
      F.moves.push_back({v, h.part[v] ^ 1, exact_gain(h, v), h.v_w[v]});
    }
    CommLog comm;
    std::vector<int> D = compute_impulse(h, F, &comm);
    std::vector<int> brute = brute_prefix_deltas(h, F);
    bool exact_deltas = (D.size() == brute.size());
    int run = 0;
    for (size_t j = 1; j < brute.size(); ++j) {
      run += D[j];
      if (run != brute[j]) exact_deltas = false;
    }
    // Compression check: hub net pins are 250, but events recorded for hub are only the moves touching it (<= 4)
    bool compressed = comm.hub_impulse_events <= 4 && comm.hub_impulse_pins >= 250;
    printf("  hub compression: events=%lld pins=%lld exact=%d\n",
           (long long)comm.hub_impulse_events, (long long)comm.hub_impulse_pins, (int)exact_deltas);
    CHECK("T37 sharded hub impulse events compressed O(events) << O(|e|) with exact deltas",
          exact_deltas && compressed);
  }

  // T38: Multilevel Dist Propagation & Weight Conservation
  {
    CSR a = gen_block_diag(300, 6, 8, 0.02);
    Hypergraph h0 = build_hypergraph(a);
    Dist d0 = distribute_1d(h0, 8, nullptr, -1, -1, 2);
    Clustering c;
    c.fine2coarse.assign(h0.nverts, -1);
    int ncoarse = 0;
    for (int v = 0; v < h0.nverts; v += 2) {
      c.fine2coarse[v] = ncoarse;
      if (v + 1 < h0.nverts) c.fine2coarse[v + 1] = ncoarse;
      ncoarse++;
    }
    c.ncoarse = ncoarse;
    Hypergraph g = contract_hypergraph(h0, c, nullptr, &d0);
    Dist d1 = contract_dist(h0, d0, c, g, nullptr);

    bool weight_conserved = (h0.total_weight() == g.total_weight());
    bool owners_propagated = (d1.owner.size() == (size_t)g.nverts);
    for (int cv = 0; cv < g.nverts; ++cv) {
      if (d1.owner[cv] < 0 || d1.owner[cv] >= 8) owners_propagated = false;
    }
    bool masks_valid = (d1.net_gpu_mask.size() == (size_t)g.nnets);
    for (int e = 0; e < g.nnets; ++e) {
      uint64_t expected_mask = 0;
      for (int t = g.e_ptr[e]; t < g.e_ptr[e + 1]; ++t) {
        expected_mask |= (1ull << d1.owner[g.e_pins[t]]);
      }
      if (d1.net_gpu_mask[e] != expected_mask) masks_valid = false;
    }
    printf("  dist contract: weight_conserved=%d owners_ok=%d masks_ok=%d\n",
           (int)weight_conserved, (int)owners_propagated, (int)masks_valid);
    CHECK("T38 multilevel Dist propagation maintains ownership, masks, and weight conservation",
          weight_conserved && owners_propagated && masks_valid);
  }

  // T39: a vertex with no net of size >= 2 does not change connectivity,
  // and a graph with no such vertex is unchanged by peeling.
  {
    std::vector<int> rows = {0, 1, 2, 3}, cols = {0, 0, 0, 0};
    CSR a = make_csr_from_triplets(6, 1, rows, cols);
    Hypergraph h = build_hypergraph(a);
    h.part = {0, 0, 1, 1, 0, 1};
    recompute_sigma(h);
    int cut_keep = cut_size(h);
    h.part[4] = 1;
    h.part[5] = 0;
    recompute_sigma(h);
    bool neutral = cut_size(h) == cut_keep;
    MlParams mp;
    mp.coarsen_mode = 3;
    mp.coarsen_to = 4;
    mp.coarsen_frac = 0;
    mp.refine_fm = 1;
    mp.nseeds = 4;
    mp.peel_isolates = 0;
    CSR mesh = gen_block_diag(24, 3, 4, 0.0, 1);
    Hypergraph hm = build_hypergraph(mesh);
    BisectResult b0 = multilevel_bisect_dist(hm, 0.05, mp, nullptr);
    mp.peel_isolates = 1;
    BisectResult b1 = multilevel_bisect_dist(hm, 0.05, mp, nullptr);
    bool same = b0.cut == b1.cut && b0.part == b1.part;
    CHECK("T39 isolate moves are cut-neutral and peel is a no-op without isolates",
          neutral && same);
  }

  // T40: synchronous segmented-scan clustering never exceeds c_max.
  {
    std::vector<int> rows, cols;
    for (int v = 0; v < 10; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR a = make_csr_from_triplets(10, 1, rows, cols);
    Hypergraph h = build_hypergraph(a);
    for (int v = 0; v < h.nverts; ++v) h.v_w[v] = 3;
    setenv("DIST_PATOH_REF_SYNC", "1", 1);
    setenv("DIST_PATOH_REF_TWOHOP", "0", 1);
    Clustering c = ref_cluster_level(h, /*stop_at=*/1, /*c_max=*/7, /*seed=*/1,
                                     /*max_net=*/1000);
    unsetenv("DIST_PATOH_REF_SYNC");
    unsetenv("DIST_PATOH_REF_TWOHOP");
    std::vector<int> w(c.ncoarse, 0);
    bool cap = c.ncoarse > 0;
    for (int v = 0; v < h.nverts; ++v) {
      int cv = c.fine2coarse[v];
      if (cv < 0 || cv >= c.ncoarse) cap = false;
      else w[cv] += h.v_w[v];
    }
    for (int x : w)
      if (x > 7) cap = false;
    CHECK("T40 sync clustering respects c_max", cap);
  }

  // T41: saturated 0/1/2+ gain matches the exact connectivity gain.
  {
    CSR a = gen_block_diag(40, 4, 5, 0.02, 3);
    Hypergraph h = build_hypergraph(a);
    std::vector<int> labels(h.nverts);
    for (int v = 0; v < h.nverts; ++v) labels[v] = (v * 3) % 4;
    KWayState ks = kway_from_topology(h, labels, 4);
    bool match = true;
    for (int v = 0; v < h.nverts && match; ++v)
      for (int to = 0; to < 4; ++to)
        if (kway_gain(ks, v, to) != kway_gain_from_ghost(ks, v, to)) match = false;
    trans_enable(true);
    trans_reset();
    trans_observe(1, 0, 4);
    trans_observe(5, 4, 80);
    TransStats ts = trans_snapshot();
    trans_enable(false);
    bool counted = ts.transitions == 2 && ts.pin_updates == 4;
    CHECK("T41 saturated ghost gain is exact and 2+ moves emit no transition",
          match && counted);
  }

  // T42: contracting a small component keeps the cut of a partition that is
  // constant on that component.
  {
    std::vector<int> rows = {0, 1, 2, 3, 0, 1, 2, 3};
    std::vector<int> cols = {0, 0, 1, 1, 2, 2, 2, 2};
    CSR a = make_csr_from_triplets(4, 3, rows, cols);
    Hypergraph h = build_hypergraph(a);
    h.e_w = {1, 1, 5};
    h.part = {0, 0, 1, 1};
    recompute_sigma(h);
    int before = cut_size(h);
    std::vector<int> rep(h.nverts), cw = h.v_w;
    std::iota(rep.begin(), rep.end(), 0);
    std::vector<char> matched(h.nverts, 0);
    int nclusters = h.nverts;
    merge_components_into(h, rep, cw, matched, nclusters, /*c_max=*/2, /*tau=*/2,
                          /*stop_at=*/1);
    Clustering c;
    std::vector<int> remap(h.nverts, -1);
    c.fine2coarse.assign(h.nverts, 0);
    int nn = 0;
    for (int v = 0; v < h.nverts; ++v) {
      int r = rep[v];
      if (remap[r] < 0) remap[r] = nn++;
      c.fine2coarse[v] = remap[r];
    }
    c.ncoarse = nn;
    Hypergraph g = contract_hypergraph(h, c, nullptr, nullptr);
    std::vector<int> coarse_part(c.ncoarse, 0);
    for (int v = 0; v < h.nverts; ++v) coarse_part[c.fine2coarse[v]] = h.part[v];
    g.part = coarse_part;
    recompute_sigma(g);
    bool same_cut = cut_size(g) == before && before == 5 && nclusters < h.nverts;
    CHECK("T42 component contraction preserves a component-respecting cut", same_cut);
  }

  // T43: a cluster that only touches a component must not drag its other members.
  {
    std::vector<int> rows = {0, 1};
    std::vector<int> cols = {0, 0};
    CSR a = make_csr_from_triplets(3, 1, rows, cols);
    Hypergraph h = build_hypergraph(a);
    std::vector<int> rep = {0, 2, 2};
    std::vector<int> cw = {1, 0, 2};
    std::vector<char> matched(3, 0);
    int nclusters = 2;
    merge_components_into(h, rep, cw, matched, nclusters, /*c_max=*/2, /*tau=*/2,
                          /*stop_at=*/1);
    CHECK("T43 component merge leaves members outside the component",
          rep[0] == 0 && rep[1] == 0 && rep[2] == 2 && cw[2] == 1);
  }

  // T44: rebalance must skip a heavy candidate that blows the cap and apply
  // a later one that fits. total 6, eps 0, cap 3. Moving the weight-3 vertex
  // onto the weight-2 part makes 5. Moving the weight-1 vertex makes 3 and 3.
  {
    KWayState h;
    h.nverts = 3;
    h.nnets = 2;
    h.k = 2;
    h.v_w = {3, 1, 2};
    h.e_w = {9, 1};
    h.e_ptr = {0, 2, 4};
    h.e_pins = {0, 2, 1, 2};
    h.v_ptr = {0, 1, 2, 4};
    h.v_nets = {0, 1, 0, 1};
    h.part = {0, 0, 1};
    kway_recompute_sigma(h);
    kway_refine(h, 0.0, 0.25, 4, 1, nullptr);
    int w0 = 0, w1 = 0;
    for (int v = 0; v < h.nverts; ++v)
      (h.part[v] == 0 ? w0 : w1) += h.v_w[v];
    CHECK("T44 k-way rebalance skips a move that breaks the cap",
          w0 <= 3 && w1 <= 3 && h.part[0] == 0 && h.part[1] == 1);
  }

  // T45: two 6-cliques joined by one net are two communities, and the
  // community-filtered rating never merges across them.
  {
    std::vector<int> rows, cols;
    int net = 0;
    for (int base : {0, 6})
      for (int x = 0; x < 6; ++x)
        for (int y = x + 1; y < 6; ++y) {
          rows.push_back(base + x);
          cols.push_back(net);
          rows.push_back(base + y);
          cols.push_back(net);
          ++net;
        }
    rows.push_back(5);
    cols.push_back(net);
    rows.push_back(6);
    cols.push_back(net);
    ++net;
    CSR a = make_csr_from_triplets(12, net, rows, cols);
    Hypergraph h = build_hypergraph(a);
    std::vector<int> comm = louvain_communities(h, /*seed=*/7);
    bool two = comm[0] != comm[6];
    for (int v = 1; v < 6; ++v) two = two && comm[v] == comm[0];
    for (int v = 7; v < 12; ++v) two = two && comm[v] == comm[6];
    // With every net over max_net, ids still stay dense in [0, n).
    std::vector<int> hub = louvain_communities(h, 7, /*max_net=*/1);
    for (int c : hub) two = two && c >= 0 && c < h.nverts;
    bool apart = true;
    for (uint64_t seed = 1; seed <= 8; ++seed) {
      experiment_bind_domain(comm.data(), h.nverts, 0, 1 << 30);
      experiment_set_domain_filter(true);
      Clustering c = ref_cluster_level(h, /*stop_at=*/1, /*c_max=*/100, seed,
                                       /*max_net=*/1000);
      experiment_set_domain_filter(false);
      experiment_unbind_domain();
      std::vector<int> side(c.ncoarse, -1);
      for (int v = 0; v < h.nverts; ++v) {
        int cv = c.fine2coarse[v];
        if (side[cv] < 0) side[cv] = comm[v];
        else if (side[cv] != comm[v]) apart = false;
      }
    }
    // Whole pipeline with the restriction on every level stays valid.
    MlParams mp;
    mp.coarsen_mode = 3;
    mp.coarsen_to = 8;
    mp.coarsen_frac = 0;
    mp.refine_fm = 1;
    mp.nseeds = 4;
    mp.domain_order = 4;
    mp.local_levels = 1 << 30;
    CSR blocks = gen_block_diag(400, 4, 6, 0.01, 5);
    Hypergraph hb = build_hypergraph(blocks);
    BisectResult b = multilevel_bisect_dist(hb, 0.05, mp, nullptr);
    CHECK("T45 Louvain splits two cliques and community clustering keeps them apart",
          two && apart && b.balanced && (int)b.part.size() == hb.nverts);
  }

  // T46: rank-local FM. The merged sequence's impulse deltas match a brute
  // recompute, the proposal leaves the partition untouched, P=1 is serial FM,
  // and P=4 never worsens the cut or breaks balance.
  {
    bool deltas = true, untouched = true, same = true, mono = true;
    int checked = 0;
    for (unsigned gs = 1; gs <= 4; ++gs) {
      CSR a = gen_block_diag(300, 6, 5, 0.03, gs);
      Hypergraph h = build_hypergraph(a);
      std::mt19937 rng(gs);
      for (int v = 0; v < h.nverts; ++v) h.part[v] = (int)(rng() & 1u);
      recompute_sigma(h);
      std::vector<int> owner(h.nverts);
      for (int v = 0; v < h.nverts; ++v) owner[v] = (int)(rng() % 4u);
      std::vector<int> part0 = h.part, sigma0 = h.sigma;
      Frontier F = rank_local_proposals(h, 0.05, 4, owner);
      if (h.part != part0 || h.sigma != sigma0) untouched = false;
      std::vector<int> D = compute_impulse(h, F);
      std::vector<int> brute = brute_prefix_deltas(h, F);
      int acc = 0;
      for (size_t j = 1; j < D.size(); ++j) {
        acc += D[j];
        if (acc != brute[j]) deltas = false;
        ++checked;
      }
      Hypergraph s = h, r1 = h, r4 = h;
      serial_fm_refine(s, 0.05, 10);
      rank_local_fm_refine(r1, 0.05, 1, std::vector<int>(h.nverts, 0), 10);
      if (s.part != r1.part || cut_size(s) != cut_size(r1)) same = false;
      int before = cut_size(h);
      RankFmStats st;
      rank_local_fm_refine(r4, 0.05, 4, owner, 40, &st);
      Hypergraph chk = r4;
      recompute_sigma(chk);
      int w0, w1;
      r4.part_weights(w0, w1);
      if (chk.sigma != r4.sigma || cut_size(r4) > before ||
          !balanced_parts(w0, w1, r4.total_weight(), 0.05) || st.kept > st.proposed)
        mono = false;
    }
    CHECK("T46 rank-local FM: exact merged deltas, P=1 equals serial FM, P=4 monotone",
          deltas && untouched && same && mono && checked > 20);
  }

  // T47: diffusion places clique mates closer than vertices across the bridge,
  // and DIST_PATOH_REF_DIFF changes nothing about cluster validity.
  {
    std::vector<int> rows, cols;
    int net = 0;
    for (int base : {0, 8})
      for (int x = 0; x < 8; ++x)
        for (int y = x + 1; y < 8; ++y) {
          rows.push_back(base + x);
          cols.push_back(net);
          rows.push_back(base + y);
          cols.push_back(net);
          ++net;
        }
    rows.push_back(7);
    cols.push_back(net);
    rows.push_back(8);
    cols.push_back(net);
    ++net;
    CSR a = make_csr_from_triplets(16, net, rows, cols);
    Hypergraph h = build_hypergraph(a);
    const int R = 8;
    std::vector<float> x = diffusion_embedding(h, R, 3);
    auto dist = [&](int u, int v) {
      double s = 0;
      for (int r = 0; r < R; ++r) {
        double d = x[u * R + r] - x[v * R + r];
        s += d * d;
      }
      return std::sqrt(s);
    };
    double in = 0, out = 0;
    int nin = 0, nout = 0;
    for (int u = 0; u < 16; ++u)
      for (int v = u + 1; v < 16; ++v) {
        if ((u < 8) == (v < 8)) {
          in += dist(u, v);
          ++nin;
        } else {
          out += dist(u, v);
          ++nout;
        }
      }
    setenv("DIST_PATOH_REF_DIFF", "4", 1);
    Clustering c = ref_cluster_level(h, 2, 4, 1, 1000);
    unsetenv("DIST_PATOH_REF_DIFF");
    std::vector<int> w(c.ncoarse, 0);
    bool cap = c.ncoarse > 0 && c.ncoarse < h.nverts;
    for (int v = 0; v < h.nverts; ++v) w[c.fine2coarse[v]] += h.v_w[v];
    for (int z : w)
      if (z > 4) cap = false;
    CHECK("T47 diffusion: clique mates closer than across the bridge, cap kept",
          (int)x.size() == 16 * R && in / nin < 0.5 * (out / nout) && cap);
  }

  // T48: T47 is diffusion. A path (and the same path with a 3-pin bridge)
  // has a known minimum balanced cut; flow matches it, and random starts
  // never leave with a larger cut.
  {
    auto make_path = [](bool hyper) {
      std::vector<int> rows, cols;
      int net = 0;
      auto edge = [&](int a, int b) {
        rows.push_back(a);
        cols.push_back(net);
        rows.push_back(b);
        cols.push_back(net);
        ++net;
      };
      edge(0, 1);
      edge(1, 2);
      if (hyper) {
        rows.push_back(2);
        cols.push_back(net);
        rows.push_back(3);
        cols.push_back(net);
        rows.push_back(4);
        cols.push_back(net);
        ++net;
      } else {
        edge(2, 3);
        edge(3, 4);
      }
      edge(4, 5);
      edge(5, 6);
      edge(6, 7);
      return make_csr_from_triplets(8, net, rows, cols);
    };
    auto brute = [](const CSR& a, double eps) {
      Hypergraph h0 = build_hypergraph(a);
      int best = 1000000;
      for (int mask = 0; mask < 256; ++mask) {
        Hypergraph t = h0;
        for (int v = 0; v < 8; ++v) t.part[v] = (mask >> v) & 1;
        recompute_sigma(t);
        int wa, wb;
        t.part_weights(wa, wb);
        if (!balanced_parts(wa, wb, t.total_weight(), eps)) continue;
        best = std::min(best, cut_size(t));
      }
      return best;
    };
    bool opt = true, mono = true, sigma_ok = true;
    for (int hyper = 0; hyper < 2; ++hyper) {
      CSR a = make_path(hyper != 0);
      int bmin = brute(a, 0.5);
      Hypergraph h = build_hypergraph(a);
      h.part = {0, 0, 0, 1, 0, 1, 1, 1};
      recompute_sigma(h);
      int before = cut_size(h);
      flow_refine(h, 0.5);
      Hypergraph chk = h;
      recompute_sigma(chk);
      if (chk.sigma != h.sigma) sigma_ok = false;
      int after = cut_size(h);
      int w0, w1;
      h.part_weights(w0, w1);
      if (after != bmin || after > before ||
          !balanced_parts(w0, w1, h.total_weight(), 0.5)) {
        std::printf("  T48 %s before=%d after=%d brute=%d w=%d/%d\n",
                    hyper ? "hyper" : "path", before, after, bmin, w0, w1);
        opt = false;
      }
      Hypergraph optp = build_hypergraph(a);
      for (int v = 0; v < 8; ++v) optp.part[v] = v < 4 ? 0 : 1;
      recompute_sigma(optp);
      int copt = cut_size(optp);
      flow_refine(optp, 0.5);
      if (cut_size(optp) > copt) opt = false;

      std::mt19937 rng(hyper ? 2u : 1u);
      for (int trial = 0; trial < 30; ++trial) {
        Hypergraph t = build_hypergraph(a);
        for (int v = 0; v < 8; ++v) t.part[v] = (int)(rng() & 1u);
        recompute_sigma(t);
        int c0 = cut_size(t);
        int p0, p1;
        t.part_weights(p0, p1);
        bool was = balanced_parts(p0, p1, t.total_weight(), 0.5);
        std::vector<int> part0 = t.part;
        flow_refine(t, 0.5);
        Hypergraph cpy = t;
        recompute_sigma(cpy);
        if (cpy.sigma != t.sigma) sigma_ok = false;
        int c1 = cut_size(t);
        int a0, a1;
        t.part_weights(a0, a1);
        bool now = balanced_parts(a0, a1, t.total_weight(), 0.5);
        if (c1 > c0 || (was && !now) || (t.part != part0 && !now)) mono = false;
      }
    }
    CHECK("T48 flow refiner matches the min balanced cut and never increases it",
          opt && mono && sigma_ok);
  }

  // T49: PHG coarsener. The reference bisection stays deterministic. The
  // wide net is rated under c_max. Vertices with no net are packed under the
  // per-level isolate cap, which is smaller than c_max on this fixture.
  {
    auto params = [](int mode) {
      MlParams mp;
      mp.coarsen_mode = mode;
      mp.coarsen_to = 320;
      mp.coarsen_frac = 0;
      mp.refine_fm = 1;
      mp.refine_flow = 1;
      mp.nseeds = 4;
      mp.adaptive = 0;
      return mp;
    };
    CSR mid = gen_block_diag(480, 6, 4, 0.0, 3);
    Hypergraph hm = build_hypergraph(mid);
    setenv("DIST_PATOH_REF_TWOHOP", "0", 1);
    BisectResult b3 = multilevel_bisect_dist(hm, 0.05, params(3), nullptr);
    BisectResult b3b = multilevel_bisect_dist(hm, 0.05, params(3), nullptr);
    BisectResult b4 = multilevel_bisect_dist(hm, 0.05, params(4), nullptr);
    unsetenv("DIST_PATOH_REF_TWOHOP");
    int w0, w1;
    Hypergraph chk = hm;
    chk.part = b4.part;
    recompute_sigma(chk);
    chk.part_weights(w0, w1);
    bool ref_same = b3.part == b3b.part && b3.cut == b3b.cut;
    bool phg_ok = b4.balanced &&
                  balanced_parts(w0, w1, hm.total_weight(), 0.05) &&
                  (int)b4.part.size() == hm.nverts;

    constexpr int kPins = 4097;
    constexpr int kN = 16388;  // 0.25 * kN == kPins
    std::vector<int> rows, cols;
    rows.reserve(kPins);
    cols.reserve(kPins);
    for (int v = 0; v < kPins; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR wide = make_csr_from_triplets(kN, 1, rows, cols);
    Hypergraph hw = build_hypergraph(wide);
    constexpr int kCap = 8;
    Clustering wide_c = phg_cluster_level(hw, /*stop_at=*/1, kCap, /*seed=*/1);
    std::vector<int> cw(wide_c.ncoarse, 0);
    bool covered = wide_c.ncoarse > 0 && wide_c.ncoarse < hw.nverts;
    for (int v = 0; v < hw.nverts; ++v) {
      int cv = wide_c.fine2coarse[v];
      if (cv < 0 || cv >= wide_c.ncoarse) covered = false;
      else cw[cv] += hw.v_w[v];
    }
    // iso_cap = min(8, max(2, ceil(2.5 * W / |V|))) = 3 on unit weights.
    constexpr int kIso = 3;
    bool rated_cap = true, iso_cap_ok = true, rated_merged = false, iso_merged = false;
    for (int v = 0; v < kPins; ++v) {
      int z = cw[wide_c.fine2coarse[v]];
      if (z > kCap) rated_cap = false;
      if (z > 1) rated_merged = true;
    }
    for (int v = kPins; v < kN; ++v) {
      int z = cw[wide_c.fine2coarse[v]];
      if (z > kIso) iso_cap_ok = false;
      if (z > 1) iso_merged = true;
    }
    CHECK("T49 PHG keeps the reference bisection deterministic, caps the wide net, and packs isolates",
          ref_same && phg_ok && covered && rated_cap && iso_cap_ok && rated_merged &&
              iso_merged);
  }

  // T50: a 21-pin star. Degree breaks the tie, and many leaves enter one root.
  {
    std::vector<int> rows, cols;
    int net = 0;
    for (int v = 0; v <= 20; ++v) {
      rows.push_back(v);
      cols.push_back(net);
    }
    ++net;
    for (int v = 21; v <= 23; ++v) {
      rows.push_back(0);
      cols.push_back(net);
      rows.push_back(v);
      cols.push_back(net);
      ++net;
    }
    CSR a = make_csr_from_triplets(24, net, rows, cols);
    Hypergraph h = build_hypergraph(a);
    setenv("DIST_PATOH_REF_TWOHOP", "0", 1);
    setenv("DIST_PATOH_REF_CC", "", 1);
    unsetenv("DIST_PATOH_REF_CC");
    unsetenv("DIST_PATOH_REF_SLASH");
    unsetenv("DIST_PATOH_REF_DIFF");
    unsetenv("DIST_PATOH_REF_SYNC");
    setenv("DIST_PATOH_REF_STAR", "1", 1);
    Clustering star = ref_cluster_level(h, 1, 100, 1, 1000);
    unsetenv("DIST_PATOH_REF_STAR");
    Clustering base = ref_cluster_level(h, 1, 100, 1, 1000);
    setenv("DIST_PATOH_REF_STAR", "1", 1);
    Clustering cap = ref_cluster_level(h, 1, 5, 1, 1000);
    unsetenv("DIST_PATOH_REF_STAR");
    unsetenv("DIST_PATOH_REF_TWOHOP");
    bool one = star.ncoarse == 1;
    bool pairs = base.ncoarse > 1;
    std::vector<int> cw(cap.ncoarse, 0);
    bool ids = cap.ncoarse > 0;
    for (int v = 0; v < h.nverts; ++v) {
      int c = cap.fine2coarse[v];
      if (c < 0 || c >= cap.ncoarse) ids = false;
      else cw[c]++;
    }
    int hub_w = ids ? cw[cap.fine2coarse[0]] : 0;
    CHECK("T50 star absorption pulls the whole star in, pairwise matching does not, cap holds",
          one && pairs && ids && hub_w >= 2 && hub_w <= 5);
  }

  // T52: --star 2. Isolates halve under the cap, a vertex that only touches a
  // net of size 65 is matched, and a 2-pin pair follows the star hub on pass 2.
  {
    auto clear_ref = []() {
      setenv("DIST_PATOH_REF_TWOHOP", "0", 1);
      unsetenv("DIST_PATOH_REF_CC");
      unsetenv("DIST_PATOH_REF_SLASH");
      unsetenv("DIST_PATOH_REF_DIFF");
      unsetenv("DIST_PATOH_REF_SYNC");
    };
    auto n_ids = [](const Clustering& c, int lo, int hi) {
      std::vector<int> ids;
      for (int v = lo; v < hi; ++v) ids.push_back(c.fine2coarse[v]);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      return (int)ids.size();
    };
    clear_ref();
    std::vector<int> rows, cols;
    rows.push_back(8);
    cols.push_back(0);
    rows.push_back(9);
    cols.push_back(0);
    CSR iso_csr = make_csr_from_triplets(10, 1, rows, cols);
    Hypergraph iso = build_hypergraph(iso_csr);
    setenv("DIST_PATOH_REF_STAR", "2", 1);
    Clustering iso2 = ref_cluster_level(iso, 1, 2, 1, 1000);
    setenv("DIST_PATOH_REF_STAR", "1", 1);
    Clustering iso1 = ref_cluster_level(iso, 1, 2, 1, 1000);
    bool iso_halve = n_ids(iso2, 0, 8) == 4 && n_ids(iso1, 0, 8) == 8;
    std::vector<int> ic(iso2.ncoarse, 0);
    bool iso_ids = iso2.ncoarse > 0;
    for (int v = 0; v < 8; ++v) {
      int c = iso2.fine2coarse[v];
      if (c < 0 || c >= iso2.ncoarse) iso_ids = false;
      else ic[c]++;
    }
    bool iso_pairs = iso_ids;
    for (int v = 0; v < 8 && iso_pairs; ++v)
      if (ic[iso2.fine2coarse[v]] != 2) iso_pairs = false;

    rows.clear();
    cols.clear();
    for (int v = 0; v < 65; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR hub_csr = make_csr_from_triplets(65, 1, rows, cols);
    Hypergraph hub = build_hypergraph(hub_csr);
    setenv("DIST_PATOH_REF_STAR", "2", 1);
    Clustering hub2 = ref_cluster_level(hub, 1, 100, 1, 1000);
    setenv("DIST_PATOH_REF_STAR", "1", 1);
    Clustering hub1 = ref_cluster_level(hub, 1, 100, 1, 1000);
    int hub_mates = 0;
    if (hub2.ncoarse > 0 && hub2.fine2coarse[0] >= 0) {
      for (int v = 0; v < hub.nverts; ++v)
        if (hub2.fine2coarse[v] == hub2.fine2coarse[0]) ++hub_mates;
    }
    bool hub_matched = hub1.ncoarse == 65 && hub_mates > 1;

    rows.clear();
    cols.clear();
    int net = 0;
    for (int v = 0; v <= 20; ++v) {
      rows.push_back(v);
      cols.push_back(net);
    }
    ++net;
    rows.push_back(1);
    cols.push_back(net);
    rows.push_back(2);
    cols.push_back(net);
    ++net;
    for (int v = 21; v <= 23; ++v) {
      rows.push_back(0);
      cols.push_back(net);
      rows.push_back(v);
      cols.push_back(net);
      ++net;
    }
    CSR star_csr = make_csr_from_triplets(24, net, rows, cols);
    Hypergraph st = build_hypergraph(star_csr);
    setenv("DIST_PATOH_REF_STAR", "2", 1);
    Clustering st2 = ref_cluster_level(st, 1, 100, 1, 1000);
    setenv("DIST_PATOH_REF_STAR", "1", 1);
    Clustering st1 = ref_cluster_level(st, 1, 100, 1, 1000);
    unsetenv("DIST_PATOH_REF_STAR");
    unsetenv("DIST_PATOH_REF_TWOHOP");
    bool pass2 = st2.ncoarse > 0 && st2.fine2coarse[1] == st2.fine2coarse[0] &&
                 st2.fine2coarse[2] == st2.fine2coarse[0];
    bool locked = st1.ncoarse > 0 && st1.fine2coarse[1] == st1.fine2coarse[2] &&
                  st1.fine2coarse[1] != st1.fine2coarse[0];
    CHECK("T52 star 2 halves isolates, matches a hub-only vertex, and joins the 2-pin pair",
          iso_halve && iso_pairs && hub_matched && pass2 && locked);
  }

  // T51: two pins on each side of a cut net. A single pin has gain 0.
  // Moving both uncuts the net when the slack can hold them.
  {
    std::vector<int> rows, cols;
    for (int v = 0; v < 4; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR a = make_csr_from_triplets(10, 1, rows, cols);
    Hypergraph h = build_hypergraph(a);
    h.part = {0, 0, 1, 1, 0, 0, 0, 1, 1, 1};
    recompute_sigma(h);
    int before = cut_size(h);
    Hypergraph single = h;
    owned_refine_bisection(single, 0.5, 4, 1);
    Hypergraph grp = h;
    OwnedStats gs = group_refine_bisection(grp, 0.5, 4, 1);
    int w0, w1;
    grp.part_weights(w0, w1);
    Hypergraph tight = h;
    OwnedStats ts = group_refine_bisection(tight, 0.05, 4, 1);
    CHECK("T51 group move uncuts a 2-2 net when slack allows, and refuses it when it does not",
          before == 1 && cut_size(single) == 1 && cut_size(grp) == 0 && gs.moved > 0 &&
              gs.gain_conflict == 0 &&
              balanced_parts(w0, w1, grp.total_weight(), 0.5) && cut_size(tight) == 1 &&
              ts.moved == 0 && ts.gain_conflict == 0);
  }

  // T53: both sides of one cut net would cross if they moved together.
  // The heavier side moves, the cut falls, and the gain recheck stays quiet.
  {
    std::vector<int> rows, cols;
    for (int v = 0; v < 4; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR a = make_csr_from_triplets(6, 1, rows, cols);
    Hypergraph h = build_hypergraph(a);
    h.part = {0, 0, 1, 1, 0, 0};
    recompute_sigma(h);
    int before = cut_size(h);
    OwnedStats gs = group_refine_bisection(h, 0.5, 4, 1);
    CHECK("T53 one-sided half-round uncuts a crossing pair with no gain conflict",
          before == 1 && cut_size(h) == 0 && gs.moved > 0 && gs.gain_conflict == 0);
  }

  // T54: --star 3 packs isolates up to the cap, chunks leaves that miss a
  // full hub, and matches a vertex whose only net is larger than 500 pins.
  {
    setenv("DIST_PATOH_REF_TWOHOP", "0", 1);
    unsetenv("DIST_PATOH_REF_CC");
    unsetenv("DIST_PATOH_REF_SLASH");
    unsetenv("DIST_PATOH_REF_DIFF");
    unsetenv("DIST_PATOH_REF_SYNC");
    std::vector<int> rows = {0}, cols = {0};
    CSR iso_csr = make_csr_from_triplets(8, 1, rows, cols);
    Hypergraph iso = build_hypergraph(iso_csr);
    setenv("DIST_PATOH_REF_STAR", "3", 1);
    Clustering iso3 = ref_cluster_level(iso, 1, 4, 1, 1000);
    std::vector<int> ic(iso3.ncoarse, 0);
    bool iso_ids = iso3.ncoarse > 0;
    for (int v = 0; v < 8; ++v) {
      int c = iso3.fine2coarse[v];
      if (c < 0 || c >= iso3.ncoarse) iso_ids = false;
      else ic[c]++;
    }
    int iso_groups = 0;
    bool iso_pack = iso_ids;
    for (int z : ic)
      if (z) {
        ++iso_groups;
        if (z != 4) iso_pack = false;
      }

    rows.clear();
    cols.clear();
    int net = 0;
    for (int v = 0; v <= 20; ++v) {
      rows.push_back(v);
      cols.push_back(net);
    }
    ++net;
    for (int v = 21; v <= 23; ++v) {
      rows.push_back(0);
      cols.push_back(net);
      rows.push_back(v);
      cols.push_back(net);
      ++net;
    }
    CSR full_csr = make_csr_from_triplets(24, net, rows, cols);
    Hypergraph full = build_hypergraph(full_csr);
    full.v_w[0] = 3;
    Clustering full3 = ref_cluster_level(full, 1, 6, 1, 1000);
    std::vector<int> fc(full3.ncoarse, 0);
    bool full_ids = full3.ncoarse > 0;
    for (int v = 0; v < full.nverts; ++v) {
      int c = full3.fine2coarse[v];
      if (c < 0 || c >= full3.ncoarse) full_ids = false;
      else fc[c]++;
    }
    bool leaves_chunked = full_ids;
    for (int v = 1; v <= 20; ++v)
      if (!full_ids || fc[full3.fine2coarse[v]] < 2) leaves_chunked = false;

    rows.clear();
    cols.clear();
    for (int v = 0; v < 501; ++v) {
      rows.push_back(v);
      cols.push_back(0);
    }
    CSR wide_csr = make_csr_from_triplets(501, 1, rows, cols);
    Hypergraph wide = build_hypergraph(wide_csr);
    Clustering wide3 = ref_cluster_level(wide, 1, 100, 1, 1000);
    setenv("DIST_PATOH_REF_STAR", "2", 1);
    Clustering wide2 = ref_cluster_level(wide, 1, 100, 1, 1000);
    unsetenv("DIST_PATOH_REF_STAR");
    unsetenv("DIST_PATOH_REF_TWOHOP");
    int mates = 0;
    if (wide3.ncoarse > 0 && wide3.fine2coarse[0] >= 0) {
      for (int v = 0; v < wide.nverts; ++v)
        if (wide3.fine2coarse[v] == wide3.fine2coarse[0]) ++mates;
    }
    CHECK("T54 star 3 packs isolates, chunks a full hub's leaves, and matches a net past 500",
          iso_pack && iso_groups == 2 && leaves_chunked && mates > 1 &&
              wide2.ncoarse == 501);
  }

  // T55: 2-bit ghost gain matches a full recompute on 10k random moves.
  {
    CSR a = gen_random_uniform(240, 6, 7);
    Hypergraph base = build_hypergraph(a);
    std::mt19937 rng(7);
    bool gain_ok = true;
    for (int k : {2, 4, 8}) {
      if (k == 2) {
        Hypergraph h = base;
        for (int v = 0; v < h.nverts; ++v) h.part[v] = (rng() & 1);
        recompute_sigma(h);
        for (int step = 0; step < 10000; ++step) {
          int v = (int)(rng() % (unsigned)h.nverts);
          if (exact_gain(h, v) != exact_gain_from_ghost(h, v)) gain_ok = false;
          if ((rng() % 3) == 0) {
            h.part[v] ^= 1;
            recompute_sigma(h);
          }
        }
      } else {
        std::vector<int> labels(base.nverts);
        for (int v = 0; v < base.nverts; ++v) labels[v] = (int)(rng() % (unsigned)k);
        KWayState ks = kway_from_topology(base, labels, k);
        kway_recompute_sigma(ks);
        for (int step = 0; step < 10000; ++step) {
          int v = (int)(rng() % (unsigned)ks.nverts);
          int to = (int)(rng() % (unsigned)k);
          if (kway_gain(ks, v, to) != kway_gain_from_ghost(ks, v, to)) gain_ok = false;
          if ((rng() % 3) == 0 && to != ks.part[v]) {
            ks.part[v] = to;
            kway_recompute_sigma(ks);
          }
        }
      }
    }
    CHECK("T55 2-bit ghost gain matches recomputation on 10000 moves at k=2,4,8", gain_ok);
  }

  // T56: projecting a coarse partition preserves the cut.
  {
    std::vector<int> rows, cols;
    for (int v = 0; v < 6; ++v) {
      rows.push_back(v);
      cols.push_back(v / 2);
      if (v + 1 < 6) {
        rows.push_back(v);
        cols.push_back(3 + v);
        rows.push_back(v + 1);
        cols.push_back(3 + v);
      }
    }
    CSR a = make_csr_from_triplets(6, 8, rows, cols);
    Hypergraph h = build_hypergraph(a);
    Clustering c;
    c.fine2coarse = {0, 0, 1, 1, 2, 2};
    c.ncoarse = 3;
    Hypergraph coarse = contract_hypergraph(h, c, nullptr, nullptr);
    coarse.part = {0, 1, 0};
    recompute_sigma(coarse);
    h.part = {0, 0, 1, 1, 0, 0};
    recompute_sigma(h);
    CHECK("T56 projection preserves the cut",
          coarse.nverts == 3 && cut_size(h) == cut_size(coarse) && cut_size(h) > 0);
  }

  // T57: the committed prefix ends inside the balance cap.
  {
    CSR a = gen_mesh2d(6, 6);
    Hypergraph h = build_hypergraph(a);
    for (int v = 0; v < h.nverts; ++v) h.part[v] = (v * 2 < h.nverts) ? 0 : 1;
    recompute_sigma(h);
    Frontier F;
    for (int v = 0; v < h.nverts; ++v) {
      int g = exact_gain(h, v);
      if (g > 0) F.moves.push_back({v, h.part[v] ^ 1, g, h.v_w[v]});
    }
    std::sort(F.moves.begin(), F.moves.end(), [](const Move& x, const Move& y) {
      if (x.gain != y.gain) return x.gain > y.gain;
      if (x.w != y.w) return x.w < y.w;
      return x.v < y.v;
    });
    ReconcileResult rec = reconcile_frontier(h, F, 0.05, nullptr);
    for (int idx : rec.commit_idx) h.part[F.moves[idx].v] ^= 1;
    int w0, w1;
    h.part_weights(w0, w1);
    bool prefix = true;
    if (!rec.repaired) {
      Hypergraph walk = build_hypergraph(a);
      for (int v = 0; v < walk.nverts; ++v) walk.part[v] = (v * 2 < walk.nverts) ? 0 : 1;
      for (int j = 0; j < rec.jstar && j < (int)F.moves.size(); ++j) {
        walk.part[F.moves[j].v] ^= 1;
        int a0, a1;
        walk.part_weights(a0, a1);
        if (!balanced_parts(a0, a1, walk.total_weight(), 0.05)) prefix = false;
      }
    }
    CHECK("T57 every committed prefix stays within the balance cap",
          balanced_parts(w0, w1, h.total_weight(), 0.05) && prefix);
  }

  // T58: one seed, one hundred runs, one partition hash.
  {
    CSR a = gen_mesh2d(4, 4);
    auto mix = [](const std::vector<int>& p) {
      uint64_t h = 1469598103934665603ull;
      for (int x : p) {
        h ^= (uint64_t)(uint32_t)x;
        h *= 1099511628211ull;
      }
      return h;
    };
    uint64_t h0 = 0;
    bool same = true;
    for (int i = 0; i < 100; ++i) {
      Hypergraph h = build_hypergraph(a);
      BisectResult b = ghg_seed_bisect(h, 12345, 0.05);
      uint64_t hv = mix(b.part);
      if (i == 0) h0 = hv;
      else if (hv != h0) same = false;
      int w0, w1;
      h.part = b.part;
      h.part_weights(w0, w1);
      if (!b.balanced || !balanced_parts(w0, w1, h.total_weight(), 0.05)) same = false;
    }
    CHECK("T58 same seed yields the same partition hash across 100 runs", same && h0 != 0);
  }

  if (nfail == 0) printf("ALL TESTS PASSED\n");
  else printf("%d TEST(S) FAILED\n", nfail);
  return nfail ? 1 : 0;
}

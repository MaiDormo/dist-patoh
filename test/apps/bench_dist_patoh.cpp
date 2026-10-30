// bench_dist_patoh: CPU performance assessment of the reference emulation.
// Reports per-phase ms, thread scaling of the sketch kernel, BFM activity
// (rounds/moved/prefix depths), cut/imbalance, and the comm-byte table.
#include <cstdio>
#include <string>
#include <vector>

#include "bench_common.hpp"
#include "csr.hpp"
#include "generators.hpp"
#include "../src/dist_patoh/bfm.hpp"
#include "../src/dist_patoh/comm.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/init_partition.hpp"
#include "../src/dist_patoh/multilevel.hpp"
#include "../src/dist_patoh/score.hpp"
#include "../src/dist_patoh/sketch.hpp"
#include "mm_loader.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
  int n = 50000, avg_nnz = 10, k = 2;
  double phi = 0.25, gain_floor = 0.0;
  int shuffle_order = 0, verify_rest = 0, stall_match = 0, jet_mode = 2;
  int pair_isolated = 0, scan_feasible = 0;
  int cap_retries = 0, coarsen_to = 500;
  double stall_frac = 0.95;
  int nseeds = 32;
  double coarsen_frac = 0.05;  // coarsen_to = max(500, frac*|V0|)
  int min_agree = 3;
  int jet_keepbest = 1, jet_patience = 4;
  int coarsen_mode = 1;  // 0=lsh, 1=netmatch, 2=twostage
  int nodes = 2, nemu_gpus = 8;
  double nvlink_boost = 0.20;
  int duplicate_prepass = 1;
  int force_shrink = 1;
  int force_shrink_max_stage = 3;
  double cap_alpha = 0.8;
  double afterburner_keep = 0.25;
  int frontier_cap = -1;  // -1 = leave to profile/preset
  int jet_rerank = -1;
  // 0=adaptive (default), 1=v1, 2=v2-fixed
  int profile = 0;
  bool override_coarsen = false, override_force = false;
  bool override_stall_frac = false, override_dup = false;
  bool override_cap_alpha = false, override_keepbest = false;
  bool override_frontier = false, override_rerank = false;
  bool override_stage = false;
  std::string mat = "block,rmat", mtx = "", dump_order = "", dump_part = "";
  std::string csv_path = "";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--n" && i + 1 < argc) n = atoi(argv[++i]);
    if (a == "--avg_nnz" && i + 1 < argc) avg_nnz = atoi(argv[++i]);
    if (a == "--mat" && i + 1 < argc) mat = argv[++i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    if (a == "--k" && i + 1 < argc) k = atoi(argv[++i]);
    if (a == "--phi" && i + 1 < argc) phi = atof(argv[++i]);
    if (a == "--floor" && i + 1 < argc) gain_floor = atof(argv[++i]);
    if (a == "--shuffle" && i + 1 < argc) shuffle_order = atoi(argv[++i]);
    if (a == "--verify" && i + 1 < argc) verify_rest = atoi(argv[++i]);
    if (a == "--stall" && i + 1 < argc) stall_match = atoi(argv[++i]);
    if (a == "--jet" && i + 1 < argc) jet_mode = atoi(argv[++i]);
    if (a == "--pair-isolated" && i + 1 < argc) pair_isolated = atoi(argv[++i]);
    if (a == "--scan-feasible" && i + 1 < argc) scan_feasible = atoi(argv[++i]);
    if (a == "--cap-retries" && i + 1 < argc) cap_retries = atoi(argv[++i]);
    if (a == "--coarsen-to" && i + 1 < argc) coarsen_to = atoi(argv[++i]);
    if (a == "--stall-frac" && i + 1 < argc) {
      stall_frac = atof(argv[++i]);
      override_stall_frac = true;
    }
    if (a == "--seeds" && i + 1 < argc) nseeds = atoi(argv[++i]);
    if (a == "--coarsen-frac" && i + 1 < argc) coarsen_frac = atof(argv[++i]);
    if (a == "--min-agree" && i + 1 < argc) min_agree = atoi(argv[++i]);
    if (a == "--jet-keepbest" && i + 1 < argc) {
      jet_keepbest = atoi(argv[++i]);
      override_keepbest = true;
    }
    if (a == "--jet-patience" && i + 1 < argc) jet_patience = atoi(argv[++i]);
    if (a == "--duplicate-prepass" && i + 1 < argc) {
      duplicate_prepass = atoi(argv[++i]);
      override_dup = true;
    }
    if (a == "--force-shrink" && i + 1 < argc) {
      force_shrink = atoi(argv[++i]);
      override_force = true;
    }
    if (a == "--force-shrink-stage" && i + 1 < argc) {
      force_shrink_max_stage = atoi(argv[++i]);
      override_stage = true;
    }
    if (a == "--cap-alpha" && i + 1 < argc) {
      cap_alpha = atof(argv[++i]);
      override_cap_alpha = true;
    }
    if (a == "--afterburner-keep" && i + 1 < argc)
      afterburner_keep = atof(argv[++i]);
    if (a == "--frontier-cap" && i + 1 < argc) {
      frontier_cap = atoi(argv[++i]);
      override_frontier = true;
    }
    if (a == "--jet-rerank" && i + 1 < argc) {
      jet_rerank = atoi(argv[++i]);
      override_rerank = true;
    }
    if (a == "--nodes" && i + 1 < argc) nodes = atoi(argv[++i]);
    if (a == "--nvlink-boost" && i + 1 < argc) nvlink_boost = atof(argv[++i]);
    if (a == "--nemu-gpus" && i + 1 < argc) nemu_gpus = atoi(argv[++i]);
    if (a == "--profile" && i + 1 < argc) {
      std::string p = argv[++i];
      if (p == "v1" || p == "1")
        profile = 1;
      else if (p == "v2" || p == "v2-fixed" || p == "2")
        profile = 2;
      else if (p == "v3" || p == "v3-locality" || p == "3" || p == "twostage")
        profile = 3;
      else
        profile = 0;  // adaptive
    }
    if (a == "--coarsen" && i + 1 < argc) {
      std::string m = argv[++i];
      if (m == "twostage" || m == "2") coarsen_mode = 2;
      else if (m == "netmatch" || m == "1") coarsen_mode = 1;
      else coarsen_mode = 0;
      override_coarsen = true;
    }
    if (a == "--dump_order" && i + 1 < argc) dump_order = argv[++i];
    if (a == "--dump_part" && i + 1 < argc) dump_part = argv[++i];
    if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
  }

  MlParams mp;
  const char* pname = "adaptive";
  if (profile == 1) {
    mlparams_profile_v1(mp);
    pname = "v1";
  } else if (profile == 2) {
    mlparams_profile_v2(mp);
    pname = "v2";
  } else if (profile == 3) {
    mlparams_profile_v3(mp);
    pname = "v3";
  } else {
    mlparams_profile_adaptive(mp);
    pname = "adaptive";
  }

  // Shared knobs always applied.
  mp.coarsen_to = coarsen_to;
  mp.coarsen_frac = coarsen_frac;
  mp.nseeds = nseeds;
  mp.nodes = nodes;
  mp.nemu_gpus = nemu_gpus;
  mp.nvlink_boost = nvlink_boost;
  mp.phi = phi;
  mp.gain_floor = gain_floor;
  mp.sketch.shuffle_order = shuffle_order != 0;
  mp.sketch.verify_rest = verify_rest != 0;
  mp.sketch.verify_min_agree = min_agree;
  mp.stall_match = stall_match != 0;
  mp.pair_isolated = pair_isolated != 0;
  mp.scan_feasible = scan_feasible != 0;
  mp.jet_mode = jet_mode;
  mp.cap_retries = cap_retries;
  mp.jet_patience = jet_patience;
  mp.afterburner_keep = afterburner_keep;

  // User overrides win over profile / (later) adaptive preset.
  if (override_coarsen || override_force || override_stall_frac ||
      override_dup || override_cap_alpha || override_keepbest ||
      override_frontier || override_rerank || override_stage)
    mp.lock_preset = true;

  if (override_coarsen) mp.coarsen_mode = coarsen_mode;
  else if (profile != 0) coarsen_mode = mp.coarsen_mode;

  if (override_stall_frac) mp.stall_frac = stall_frac;
  else stall_frac = mp.stall_frac;

  if (override_keepbest) mp.jet_keepbest = jet_keepbest != 0;
  else jet_keepbest = mp.jet_keepbest ? 1 : 0;

  if (override_dup) mp.duplicate_prepass = duplicate_prepass != 0;
  else duplicate_prepass = mp.duplicate_prepass ? 1 : 0;

  if (override_force) mp.force_shrink = force_shrink != 0;
  else force_shrink = mp.force_shrink ? 1 : 0;

  if (override_stage) mp.force_shrink_max_stage = force_shrink_max_stage;
  else force_shrink_max_stage = mp.force_shrink_max_stage;

  if (override_cap_alpha) mp.cap_alpha = cap_alpha;
  else cap_alpha = mp.cap_alpha;

  if (override_frontier) mp.frontier_cap = frontier_cap;
  if (override_rerank) mp.jet_rerank = jet_rerank != 0;

  const char* cm_name = mp.coarsen_mode == 2 ? "twostage" : (mp.coarsen_mode == 1 ? "netmatch" : "lsh");
  print_env_header();
  printf("[cfg] profile=%s coarsen=%s stall_frac=%.2f keepbest=%d "
         "dup=%d force_shrink=%d stage=%d cap_alpha=%.2f aburn=%.2f "
         "frontier_cap=%d jet_rerank=%d adaptive=%d nodes=%d gpus=%d boost=%.2f n=%d mat=%s\n",
         pname, cm_name, mp.stall_frac,
         mp.jet_keepbest ? 1 : 0, mp.duplicate_prepass ? 1 : 0,
         mp.force_shrink ? 1 : 0, mp.force_shrink_max_stage, mp.cap_alpha,
         mp.afterburner_keep, mp.frontier_cap, mp.jet_rerank ? 1 : 0,
         mp.adaptive, mp.nodes, mp.nemu_gpus, mp.nvlink_boost, n, mat.c_str());

  std::vector<std::pair<std::string, CSR>> mats;
  auto has = [&](const char* key) { return mat.find(key) != std::string::npos; };
  if (has("block")) mats.emplace_back("block", gen_block_diag(n, 64, avg_nnz, 0.002));
  if (has("rmat")) mats.emplace_back("rmat", gen_rmat(n, avg_nnz));
  if (has("mesh")) mats.emplace_back("mesh", gen_mesh2d(224, 224));
  if (has("band")) mats.emplace_back("band", gen_band(n, 30));
  if (has("uniform"))
    mats.emplace_back("uniform", gen_random_uniform(n, avg_nnz, 9));
  if (!mtx.empty()) mats.emplace_back("mtx:" + mtx, load_matrix_market(mtx));

  FILE* csv = nullptr;
  if (!csv_path.empty()) {
    csv = fopen(csv_path.c_str(), "w");
    if (csv)
      fprintf(csv,
              "matrix,n,pins,k,connectivity,cut_net,imbalance,balanced,ms,"
              "levels,rounds,proposed,moved,rejected,prefix,coarsest_n,target,"
              "init_cut,refine_drop,graph_class,dup_rate,avg_deg,"
              "merges_nm,merges_fb,merges_st,"
              "distribute_B,"
              "shuffle_B,contract_B,init_B,frontier_B,reconcile_B,mirrors_B,"
              "per_move_msgs,col_reduce,mask_shipped,batches,items,"
              "nvlink_B,fabric_B,merges_gpu,merges_node,merges_cross,"
              "raw_mirror_updates,slack_filtered_updates,hub_events,hub_pins\n");
  }

  for (auto& [mname, m0] : mats) {
    Hypergraph h0 = build_hypergraph(m0);
    printf("== %s: |V|=%d |N|=%d pins=%lld ==\n", mname.c_str(), h0.nverts,
           h0.nnets, (long long)m0.nnz());

    // Sketch thread scaling (the GPU-parallel kernel).
    SketchParams sp;
    int orig_threads = 1;
#ifdef _OPENMP
    orig_threads = omp_get_max_threads();
#endif
    for (int th : {1, 2, 4, 8}) {
#ifdef _OPENMP
      omp_set_num_threads(th);
#endif
      double t0 = now_sec();
      Sketches s = compute_sketches(h0, sp);
      double ms = (now_sec() - t0) * 1e3;
      (void)s;
      printf("  sketch th=%d %8.0fms Mpins/s=%.1f\n", th, ms,
             (m0.nnz() * sp.F / 1e6) / (ms / 1e3));
    }
#ifdef _OPENMP
    omp_set_num_threads(orig_threads);
#endif

    CommLog comm;
    MlStats stats;
    double t0 = now_sec();
    BisectResult b;
    std::vector<int> labels;
    bool balanced = true;
    double ms = 0.0;
    if (k <= 2) {
      b = multilevel_bisect_dist(h0, 0.05, mp, &comm, &stats);
      labels = b.part;
      balanced = b.balanced;
      ms = (now_sec() - t0) * 1e3;
      printf("  multilevel: cut=%d imb=%.3f bal=%d total=%.0fms\n", b.cut,
             b.imbalance, b.balanced, ms);
    } else {
      MlParams mpk = mp;
      std::vector<int> pi =
          recursive_bisect_dist(h0, k, 0.10, mpk, &comm,
                                RecurObjective::Connectivity, &stats);
      labels = pi;
      ms = (now_sec() - t0) * 1e3;
      KWayScore ksc = score_kway(m0, pi, k);
      printf("  recursive k=%d: conn=%ld cutnet=%ld imb=%.3f total=%.0fms\n",
             k, ksc.connectivity, ksc.cut_net, ksc.imbalance, ms);
    }
    KWayScore sc = score_kway(m0, labels, std::max(k, 2));
    if (k > 2) balanced = sc.imbalance <= (k <= 2 ? 0.05 : 0.10) + 1e-9;
    const char* gcn =
        stats.graph_class == 1 ? "structured"
                               : (stats.graph_class == 0 ? "irregular" : "?");
    printf("  stats: levels=%d rounds=%d |F|avg=%.0f proposed=%d moved=%d "
           "rejected=%.0f%% prefix=%.2f Hm=%d/%d init_cut=%d final_cut=%d "
           "refine_drop=%d class=%s dup=%.3f avg_deg=%.1f "
           "merges=nm%d/fb%d/st%d hubs=%d/%d\n",
           stats.levels, stats.bfm_rounds, stats.mean_frontier(),
           stats.proposed, stats.moved, 100.0 * stats.rejected_share(),
           stats.mean_prefix(), stats.coarsest_n, stats.target, stats.init_cut,
           (int)sc.connectivity, stats.refine_drop, gcn, stats.dup_rate,
           stats.avg_deg, stats.merges_netmatch, stats.merges_fallback,
           stats.merges_stall, stats.n_hub_v, stats.n_hub_e);
    if (csv)
      fprintf(csv,
              "%s,%d,%lld,%d,%ld,%ld,%.4f,%d,%.0f,%d,%d,%d,%d,%.3f,%.2f,%d,%d,"
              "%d,%d,%d,%.4f,%.2f,%d,%d,%d,"
              "%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,"
              "%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
              mname.c_str(), h0.nverts, (long long)m0.nnz(), std::max(k, 2),
              sc.connectivity, sc.cut_net, sc.imbalance, (int)balanced, ms,
              stats.levels, stats.bfm_rounds, stats.proposed, stats.moved,
              stats.rejected_share(), stats.mean_prefix(), stats.coarsest_n,
              stats.target, stats.init_cut, stats.refine_drop, stats.graph_class,
              stats.dup_rate, stats.avg_deg, stats.merges_netmatch,
              stats.merges_fallback, stats.merges_stall,
              (long long)comm.ph_distribute, (long long)comm.ph_shuffle,
              (long long)comm.ph_contract, (long long)comm.ph_init,
              (long long)comm.ph_frontier, (long long)comm.ph_reconcile,
              (long long)comm.ph_mirrors, (long long)comm.per_move_msgs,
              (long long)comm.column_reduces,
              (long long)comm.mask_shipped_bytes,
              (long long)comm.bulk_batches, (long long)comm.items_sent,
              (long long)comm.nvlink_bytes, (long long)comm.fabric_bytes,
              (long long)comm.merges_intra_gpu, (long long)comm.merges_intra_node,
              (long long)comm.merges_inter_node, (long long)comm.raw_mirror_updates,
              (long long)comm.slack_filtered_updates, (long long)comm.hub_impulse_events,
              (long long)comm.hub_impulse_pins);
    if (!dump_order.empty()) {
      std::vector<int> ord = order_by_label(labels, std::max(k, 2));
      FILE* f = fopen(dump_order.c_str(), "w");
      for (int v : ord) fprintf(f, "%d\n", v);
      fclose(f);
    }
    if (!dump_part.empty()) {
      FILE* f = fopen(dump_part.c_str(), "w");
      for (int v : labels) fprintf(f, "%d\n", v);
      fclose(f);
    }
    comm.print();
  }
  if (csv) fclose(csv);
  return 0;
}

// MPI thesis driver. The single-process pipeline is not used here.
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "serial/hypergraph.hpp"
#include "mpi/mpi_cuda_kernels.hpp"
#include "mpi/mpi_fold.hpp"

#ifdef DIST_MPI_CUDA
#include <cuda_runtime.h>
#endif

namespace {

int flag(const std::string& a, int fallback) {
  if (a == "0" || a == "off" || a == "false") return 0;
  if (a == "1" || a == "on" || a == "true") return 1;
  return fallback;
}

std::string stem(const std::string& path) {
  auto slash = path.find_last_of('/');
  std::string b = slash == std::string::npos ? path : path.substr(slash + 1);
  auto dot = b.find_last_of('.');
  if (dot != std::string::npos) b = b.substr(0, dot);
  return b;
}

void print_result(const std::string& name, const RunOpts& opt, int ranks, const RunResult& R) {
  std::printf(
      "RESULT name=%s k=%d eps=%.4f seed=%llu ranks=%d cut=%d comm_vol=%lld inter_node_soed=%lld imb=%.5f balanced=%d "
      "n=%d coarse_n=%d v_fold=%d coarsen=%s schema=%s score_buckets=%d star_absorb=%d spoke_contract=%d central_below=%d cmax=%s merge_frac=%.3f scale_hubs=%d refine=%s seam=%s "
      "tau_net=%d hub_cap=%d node_size=%d node_local_rounds=%d locality_boost=%d "
      "eff_res=%d twohop_dist=%d hub_chunk=%d deep_mgp=%d topo_agg=%d flow_corridor=%d vcycles=%d overlay=%d kway_polish=%d sim_hbm_mb=%lld "
      "net_dedup=%d det_jet=%d jet_oracle=%d eject_chain=%d topo_dedup=%d topo_alpha=%.2f topo_map=%d twin_contract=%d minhash_chunk=%d "
      "bins=%d fanout=%d slack=%d fallback=%d hub_fallback=%d stall_fallback=%d hub_vote=%d hub_anchor_k=%d hub_sample=%d isolates=%d flow=%d rounds=%d "
      "ms_total=%lld ms_coarsen=%lld ms_fold=%lld ms_local=%lld ms_refine=%lld "
      "max_pins=%lld max_net_stored=%lld peak_bytes=%lld band_bytes=%lld peak_rss_bytes=%lld peak_device_bytes=%lld offload_bytes=%lld "
      "ghost_msgs=%lld ints_sent=%lld comm_ints=%lld intra_node_ints=%lld inter_node_ints=%lld total_inter_node_ints=%lld inter_node_bytes=%lld intra_node_msgs=%lld inter_node_msgs=%lld total_inter_node_msgs=%lld alltoall_rounds=%lld "
      "bins_thread=%lld bins_warp=%lld bins_cta=%lld max_cta_pins=%lld migrate=%lld seam_frac=%.5f hub_whole=%d "
      "cuda=%d dist_net_meta=%d cuda_mpi=%d gpu_persist=%d local_net_ids=%d fit=%d hash=%llu ok=%d\n",
      name.c_str(), opt.k, opt.eps, (unsigned long long)opt.seed, ranks, R.cut, (long long)R.comm_vol,
      (long long)R.inter_node_soed, R.imb, R.balanced, R.n, R.coarse_n, opt.v_fold, opt.coarsen.c_str(), opt.schema.c_str(),
      opt.score_buckets, opt.star_absorb ? 1 : 0, opt.spoke_contract ? 1 : 0, opt.central_below,
      opt.cmax_mode.c_str(), opt.merge_frac, opt.scale_hubs ? 1 : 0, opt.refine.c_str(),
      opt.seam.c_str(), opt.tau_net, opt.hub_cap, opt.node_size,
      opt.node_local_rounds, opt.locality_boost,
      opt.eff_res, opt.twohop_dist ? 1 : 0, opt.hub_chunk ? 1 : 0, opt.deep_mgp ? 1 : 0,
      opt.topo_agg ? 1 : 0, opt.flow_corridor ? 1 : 0, opt.vcycles, opt.overlay,
      opt.kway_vol_polish ? 1 : 0, (long long)opt.sim_hbm_mb,
      opt.net_dedup ? 1 : 0, opt.det_jet ? 1 : 0, opt.jet_oracle ? 1 : 0, opt.eject_chain ? 1 : 0,
      opt.topo_dedup ? 1 : 0, opt.topo_alpha, opt.topo_map ? 1 : 0,
      opt.twin_contract ? 1 : 0, opt.minhash_chunk,
      opt.bins, opt.fanout ? 1 : 0, opt.slack_filter ? 1 : 0,
      opt.fallback ? 1 : 0, opt.hub_fallback ? 1 : 0,
      opt.stall_fallback ? 1 : 0, opt.hub_vote, opt.hub_anchor_k, opt.hub_sample,
      opt.isolates ? 1 : 0, opt.flow ? 1 : 0, opt.rounds,
      (long long)R.ms_total, (long long)R.ms_coarsen, (long long)R.ms_fold,
      (long long)R.ms_local, (long long)R.ms_refine, (long long)R.max_pins,
      (long long)R.max_net_stored, (long long)R.peak_bytes, (long long)R.band_bytes,
      (long long)R.peak_rss_bytes, (long long)R.peak_device_bytes, (long long)R.offload_bytes,
      (long long)R.ghost_msgs, (long long)R.ints_sent, (long long)R.comm_ints,
      (long long)R.intra_node_ints, (long long)R.inter_node_ints,
      (long long)R.total_inter_node_ints, (long long)R.inter_node_bytes,
      (long long)R.intra_node_msgs, (long long)R.inter_node_msgs,
      (long long)R.total_inter_node_msgs, (long long)R.alltoall_rounds,
      (long long)R.bins_thread, (long long)R.bins_warp, (long long)R.bins_cta,
      (long long)R.max_cta_pins, (long long)R.migrate, R.seam_frac,
      R.hub_whole, (opt.use_cuda != 0 && dist_cuda_available()) ? 1 : 0,
      opt.dist_net_meta ? 1 : 0,
      (opt.cuda_mpi > 0) ? 1 : 0,
      (opt.gpu_persist > 0) ? 1 : 0,
      opt.local_net_ids ? 1 : 0, R.fit,
      (unsigned long long)R.hash, R.ok);
  for (const auto& row : R.levels) {
    std::printf(
        "LEVEL name=%s seed=%llu phase=%s level=%d n=%d n_out=%d max_cluster_w=%d "
        "heavy_root=%d rated=%d fallback_merges=%d hub_only=%d unmatched=%d "
        "intra_node=%d inter_node=%d pins=%lld cut_nets=%d "
        "band_pins=%lld band_bytes=%lld cut=%d proj_cut=%d ms=%.1f\n",
        name.c_str(), (unsigned long long)opt.seed, row.phase, row.level, row.n, row.n_out,
        row.max_cluster_w, row.heavy_root, row.rated_merges, row.fallback_merges,
        row.hub_only, row.unmatched_connected, row.intra_node_merges, row.inter_node_merges,
        (long long)row.pins, row.cut_nets, (long long)row.band_pins, (long long)row.band_bytes,
        row.cut, row.proj_cut, row.ms);
  }
  std::fflush(stdout);
}

struct CliConfig {
  std::string mtx;
  std::string synthetic = "mtx";
  std::string name;
  std::string part_out;
  int seeds = 1;
  int scale = 16;
  int avg = 8;
  int hub_pins = 0;
  int degree = 0;
  bool self_check = false;
};

void normalize_run_opts(RunOpts& opt, CliConfig& cfg, MPI_Comm comm) {
  if (opt.k < 2) opt.k = 2;
  if (opt.tau_net < 2) opt.tau_net = 2;
  if (opt.hub_cap < opt.tau_net) opt.hub_cap = opt.tau_net;
  if (opt.node_size <= 0) opt.node_size = detect_local_node_size(comm);
  if (opt.node_size < 1) opt.node_size = 1;
  if (opt.node_local_rounds < 0) opt.node_local_rounds = 0;
  if (opt.locality_boost < 0) opt.locality_boost = 0;
  if (opt.score_buckets < 1) opt.score_buckets = 1;
  if (opt.central_below < 0) opt.central_below = 0;
  if (opt.hub_anchor_k < 0) opt.hub_anchor_k = 0;
  if (opt.hub_sample < 2) opt.hub_sample = 2;
  if (opt.v_fold < opt.core) opt.v_fold = opt.core;
  if (opt.nseeds < 1) opt.nseeds = 1;
  if (cfg.seeds < 1) cfg.seeds = 1;
}

int tri_flag(const std::string& a, int fallback) {
  if (a == "auto" || a == "-1") return -1;
  if (a == "0" || a == "off" || a == "false") return 0;
  if (a == "1" || a == "on" || a == "true") return 1;
  return fallback;
}

bool parse_cli_args(int argc, char** argv, int rank, CliConfig& cfg, RunOpts& opt) {
  struct IntFlag { const char* key; int* dst; };
  struct I64Flag { const char* key; int64_t* dst; };
  struct DblFlag { const char* key; double* dst; };
  struct StrFlag { const char* key; std::string* dst; };
  struct BoolFlag { const char* key; bool* dst; bool def; };

  const IntFlag int_flags[] = {
      {"--scale", &cfg.scale},
      {"--avg", &cfg.avg},
      {"--hub-pins", &cfg.hub_pins},
      {"--degree", &cfg.degree},
      {"--k", &opt.k},
      {"--seeds", &cfg.seeds},
      {"--v-fold", &opt.v_fold},
      {"--core", &opt.core},
      {"--nseeds", &opt.nseeds},
      {"--rounds", &opt.rounds},
      {"--frontier", &opt.frontier},
      {"--tau-net", &opt.tau_net},
      {"--hub-cap", &opt.hub_cap},
      {"--node-size", &opt.node_size},
      {"--node-local-rounds", &opt.node_local_rounds},
      {"--locality-boost", &opt.locality_boost},
      {"--bins", &opt.bins},
      {"--score-buckets", &opt.score_buckets},
      {"--central-below", &opt.central_below},
      {"--hub-anchor-k", &opt.hub_anchor_k},
      {"--hub-sample", &opt.hub_sample},
      {"--eff-res-iters", &opt.eff_res_iters},
      {"--flow-corr-max-v", &opt.flow_corr_max_v},
      {"--flow-corr-tau", &opt.flow_corr_tau},
      {"--vcycles", &opt.vcycles},
      {"--overlay", &opt.overlay},
      {"--minhash-chunk", &opt.minhash_chunk},
      {"--flow-corr-max-n", &opt.flow_corr_max_n},
      {"--polish-max-n", &opt.polish_max_n},
      {"--jet-patience", &opt.jet_patience},
      {"--jet-fine-rounds", &opt.jet_fine_rounds},
      {"--band-polish-max-v", &opt.band_polish_max_v},
      {"--gpu-hub-sample", &opt.gpu_hub_sample},
      {"--dist-fold-min-n", &opt.dist_fold_min_n},
      {"--dist-fold-exact", &opt.dist_fold_exact},
      {"--louvain-delay", &opt.louvain_delay},
      {"--rma-a2a", &opt.rma_a2a},
  };
  const I64Flag i64_flags[] = {
      {"--sim-hbm-mb", &opt.sim_hbm_mb},
      {"--fold-flow-max-pins", &opt.fold_flow_max_pins},
      {"--gpu-fold-handoff-pins", &opt.gpu_fold_handoff_pins},
  };
  const DblFlag dbl_flags[] = {
      {"--eps", &opt.eps},
      {"--localize-mb", &opt.localize_mb},
      {"--merge-frac", &opt.merge_frac},
      {"--eff-res-alpha", &opt.eff_res_alpha},
      {"--topo-alpha", &opt.topo_alpha},
      {"--min-shrink-pct", &opt.min_shrink_pct},
      {"--louvain-penalty", &opt.louvain_penalty},
      {"--stack-stride", &opt.stack_stride},
  };
  const StrFlag str_flags[] = {
      {"--mtx", &cfg.mtx},
      {"--synthetic", &cfg.synthetic},
      {"--coarsen", &opt.coarsen},
      {"--schema", &opt.schema},
      {"--cmax-mode", &opt.cmax_mode},
      {"--refine", &opt.refine},
      {"--seam", &opt.seam},
      {"--dist-fold-mode", &opt.dist_fold_mode},
      {"--name", &cfg.name},
      {"--part-out", &cfg.part_out},
  };
  const BoolFlag bool_flags[] = {
      {"--star-absorb", &opt.star_absorb, true},
      {"--spoke-contract", &opt.spoke_contract, true},
      {"--scale-hubs", &opt.scale_hubs, false},
      {"--fallback", &opt.fallback, true},
      {"--hub-fallback", &opt.hub_fallback, false},
      {"--stall-fallback", &opt.stall_fallback, false},
      {"--isolates", &opt.isolates, true},
      {"--flow", &opt.flow, true},
      {"--slack-filter", &opt.slack_filter, true},
      {"--fanout", &opt.fanout, true},
      {"--twohop-dist", &opt.twohop_dist, true},
      {"--hub-chunk", &opt.hub_chunk, true},
      {"--deep-mgp", &opt.deep_mgp, true},
      {"--topo-agg", &opt.topo_agg, true},
      {"--flow-corridor", &opt.flow_corridor, true},
      {"--kway-vol-polish", &opt.kway_vol_polish, true},
      {"--net-dedup", &opt.net_dedup, true},
      {"--det-jet", &opt.det_jet, true},
      {"--eject-chain", &opt.eject_chain, true},
      {"--topo-dedup", &opt.topo_dedup, true},
      {"--topo-map", &opt.topo_map, true},
      {"--twin-contract", &opt.twin_contract, true},
      {"--parallel-fold-seeds", &opt.parallel_fold_seeds, true},
      {"--skip-jet-on-polish", &opt.skip_jet_on_polish, true},
      {"--profile-levels", &opt.profile_levels, true},
      {"--jet-oracle", &opt.jet_oracle, true},
      {"--louvain-comm", &opt.louvain_comm, true},
      {"--init-sssp", &opt.init_sssp, true},
      {"--gpu-deep", &opt.gpu_deep, true},
      {"--compact-stack", &opt.compact_stack, false},
      {"--dist-fold", &opt.dist_fold, true},
      {"--dist-net-meta", &opt.dist_net_meta, true},
      {"--dedup-majority", &opt.dedup_majority, true},
      {"--rebal-exscan", &opt.rebal_exscan, true},
      {"--pfanout", &opt.pfanout, true},
      {"--gpu-arb", &opt.gpu_arb, true},
      {"--gpu-contract", &opt.gpu_contract, true},
      {"--local-net-ids", &opt.local_net_ids, true},
      {"--shp-kway", &opt.shp_kway, true},
  };

  auto find_val = [&](const char* f, int& i) -> std::string {
    if (i + 1 >= argc) {
      if (rank == 0) std::fprintf(stderr, "missing value for %s\n", f);
      return {};
    }
    return std::string(argv[++i]);
  };

  auto apply_preset = [&](const std::string& p) -> bool {
    if (p == "cluster-gpu") {
      opt.schema = "owner";
      opt.coarsen = "agg";
      opt.cmax_mode = "level";
      opt.merge_frac = 0.6;
      opt.tau_net = 64;
      opt.hub_cap = 64;
      opt.hub_fallback = false;
      opt.node_size = 0;  // auto-detect shared-memory ranks per node via MPI_Comm_split_type
      opt.node_local_rounds = 2;
      opt.refine = "jet_par";
      opt.twohop_dist = true;
      opt.hub_chunk = true;
      opt.deep_mgp = true;
      opt.net_dedup = true;
      opt.topo_dedup = true;
      opt.flow_corridor = true;
      opt.flow_corr_max_n = 8000;
      opt.polish_max_n = 25000;
      opt.jet_patience = 2;
      opt.jet_fine_rounds = 6;
      opt.parallel_fold_seeds = true;
      opt.fold_flow_max_pins = 25000;
      opt.min_shrink_pct = 0.04;
      opt.band_polish_max_v = 10000;
      opt.skip_jet_on_polish = true;
      opt.louvain_comm = true;
      opt.init_sssp = true;
      opt.jet_oracle = true;
      opt.vcycles = 1;
      opt.det_jet = false;
      opt.isolates = true;
      opt.flow = true;
      opt.rounds = 20;
      opt.compact_stack = true;
      opt.dist_fold = true;
      opt.dist_fold_min_n = 65536;
      opt.dist_fold_mode = "ml";
      opt.dist_fold_exact = 1;
      opt.use_cuda = 1;
      opt.cuda_mpi = -1;     // auto (enable only when NVLink P2P + CUDA-aware MPI)
      opt.gpu_persist = -1;  // auto (enable on NVLink P2P + CUDA, keep off on PCIe)
      return true;
    }
    if (p == "default" || p == "cpu-base") {
      opt = RunOpts();
      return true;
    }
    return false;
  };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--preset") {
      std::string pv = find_val("--preset", i);
      if (!apply_preset(pv) && rank == 0) {
        std::fprintf(stderr, "unknown preset %s (expected cluster-gpu|cpu-base|default)\n",
                     pv.c_str());
      }
      continue;
    }
    if (a == "--self-check") {
      cfg.self_check = true;
      continue;
    }
    bool matched = false;
    for (const auto& f : int_flags) {
      if (a == f.key) { *f.dst = std::atoi(find_val(f.key, i).c_str()); matched = true; break; }
    }
    if (matched) continue;
    for (const auto& f : i64_flags) {
      if (a == f.key) { *f.dst = std::atoll(find_val(f.key, i).c_str()); matched = true; break; }
    }
    if (matched) continue;
    for (const auto& f : dbl_flags) {
      if (a == f.key) { *f.dst = std::atof(find_val(f.key, i).c_str()); matched = true; break; }
    }
    if (matched) continue;
    for (const auto& f : str_flags) {
      if (a == f.key) { *f.dst = find_val(f.key, i); matched = true; break; }
    }
    if (matched) continue;
    for (const auto& f : bool_flags) {
      if (a == f.key) { *f.dst = flag(find_val(f.key, i), f.def); matched = true; break; }
    }
    if (matched) continue;

    if (a == "--seed") opt.seed = std::strtoull(find_val("--seed", i).c_str(), nullptr, 10);
    else if (a == "--hub-vote") opt.hub_vote = flag(find_val("--hub-vote", i), false) ? 1 : 0;
    else if (a == "--eff-res") {
      opt.eff_res = std::atoi(find_val("--eff-res", i).c_str());
      if (opt.eff_res > 0) opt.eff_res_iters = opt.eff_res;
    } else if (a == "--cuda") opt.use_cuda = std::atoi(find_val("--cuda", i).c_str()) ? 1 : 0;
    else if (a == "--cuda-mpi") opt.cuda_mpi = tri_flag(find_val("--cuda-mpi", i), -1);
    else if (a == "--gpu-persist") opt.gpu_persist = tri_flag(find_val("--gpu-persist", i), -1);
    else if (a == "--bench") opt.profile_levels = !flag(find_val("--bench", i), false);
    else if (a == "--weights") opt.random_weights = find_val("--weights", i) == "random";
    else if (rank == 0) std::fprintf(stderr, "unknown argument %s\n", a.c_str());
  }

  normalize_run_opts(opt, cfg, MPI_COMM_WORLD);
  if (rank == 0 && opt.use_cuda == 1) {
    if (opt.coarsen != "agg" && opt.coarsen != "lp") {
      std::fprintf(stderr,
                   "[warn] --cuda 1 accelerates coarsen=agg/lp and refine=jet_par; "
                   "coarsen=%s runs on CPU\n",
                   opt.coarsen.c_str());
    }
    if (opt.schema == "central") {
      std::fprintf(stderr,
                   "[warn] --cuda 1 paired with --schema central serializes matching on Rank 0; "
                   "consider --schema owner or --preset cluster-gpu\n");
    }
    if (!opt.dist_fold && !cfg.self_check) {
      std::fprintf(stderr,
                   "[warn] --cuda 1 without --dist-fold 1 falls back to Rank-0 gather in "
                   "fold_solve for large graphs\n");
    }
  }
  if (opt.k > 2 && (opt.k & (opt.k - 1))) {
    if (rank == 0) std::fprintf(stderr, "k must be a power of two\n");
    return false;
  }
  return true;
}

void bind_local_cuda_device() {
#ifdef DIST_MPI_CUDA
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    MPI_Comm shared;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared);
    int lrank = 0;
    MPI_Comm_rank(shared, &lrank);
    cudaSetDevice(lrank % ndev);
    MPI_Comm_free(&shared);
  }
#endif
}

bool build_initial_graph(const CliConfig& cfg, const RunOpts& one, int rank, int nranks,
                         DistGraph& g, std::string& tag, int& fit) {
  fit = 1;
  tag = cfg.name;
  if (cfg.synthetic == "rmat") {
    g = make_rmat(cfg.scale, cfg.avg, one.seed, rank, nranks, one.fanout, one.hub_cap, &fit);
    if (tag.empty()) tag = "rmat" + std::to_string(cfg.scale);
  } else if (cfg.synthetic == "hub") {
    g = make_hub(cfg.hub_pins, cfg.degree, rank, nranks, one.fanout, one.hub_cap);
    if (tag.empty()) tag = "hub" + std::to_string(cfg.hub_pins) + "d" + std::to_string(cfg.degree);
  } else if (cfg.synthetic == "random") {
    g = make_random(cfg.scale > 0 ? cfg.scale : 200, cfg.avg, one.seed, rank, nranks, one.fanout,
                    one.hub_cap);
    if (tag.empty()) tag = "random" + std::to_string(g.n);
  } else {
    if (cfg.mtx.empty()) {
      if (rank == 0) {
        std::fprintf(stderr,
                     "usage: eval_dist_mpi --mtx file | --synthetic rmat|hub|random | --self-check\n");
      }
      return false;
    }
    g = load_and_slice_mtx(cfg.mtx, rank, nranks, one.fanout, one.hub_cap);
    if (tag.empty()) tag = stem(cfg.mtx);
  }
  apply_weights(g, one.seed, one.random_weights);
  g.tau_net = one.tau_net;
  g.hub_cap = one.hub_cap;
  g.node_size = one.node_size > 0 ? one.node_size : detect_local_node_size(MPI_COMM_WORLD);
  g.cuda_mpi = resolve_cuda_mpi_mode(MPI_COMM_WORLD, one.cuda_mpi, one.use_cuda != 0);
  g.gpu_contract = one.gpu_contract;
  g.local_net_ids = one.local_net_ids;
  init_topo_comms(g, g.node_size, one.topo_agg, one.topo_dedup);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  CliConfig cfg;
  RunOpts opt;
  if (!parse_cli_args(argc, argv, rank, cfg, opt)) {
    MPI_Finalize();
    return 2;
  }
  bind_local_cuda_device();

  if (cfg.self_check) {
    int rc = mpi_self_check();
    MPI_Finalize();
    return rc;
  }

  int rc = 0;
  for (int s = 0; s < cfg.seeds; ++s) {
    RunOpts one = opt;
    one.seed = opt.seed + (uint64_t)s;
    const bool cuda_ok = (one.use_cuda != 0) && dist_cuda_available();
    one.cuda_mpi = resolve_cuda_mpi_mode(MPI_COMM_WORLD, one.cuda_mpi, cuda_ok) ? 1 : 0;
    one.gpu_persist = resolve_gpu_persist_mode(MPI_COMM_WORLD, one.gpu_persist, cuda_ok) ? 1 : 0;
    DistGraph g;
    std::string tag;
    int fit = 1;
    if (!build_initial_graph(cfg, one, rank, nranks, g, tag, fit)) {
      MPI_Finalize();
      return 2;
    }
    RunResult R;
    if (!fit || g.n <= 0) {
      R.fit = 0;
      R.ok = 0;
      R.n = g.n;
    } else {
      R = run_partition(std::move(g), one);
    }
    if (rank == 0) print_result(tag, one, nranks, R);
    if (rank == 0 && !cfg.part_out.empty() && !R.part.empty()) {
      std::string fn = cfg.part_out;
      if (cfg.seeds > 1) fn += "." + std::to_string(one.seed);
      if (FILE* f = std::fopen(fn.c_str(), "w")) {
        for (int x : R.part) std::fprintf(f, "%d\n", x);
        std::fclose(f);
      } else {
        std::fprintf(stderr, "cannot write %s\n", fn.c_str());
      }
    }
    if (R.fit && !R.ok) rc = 1;
  }
  MPI_Finalize();
  return rc;
}

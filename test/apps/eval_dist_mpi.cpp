// MPI thesis driver. The single-process pipeline is not used here.
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "csr.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/mpi_cuda_kernels.hpp"
#include "../src/dist_patoh/mpi_fold.hpp"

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
      "eff_res=%d twohop_dist=%d hub_chunk=%d deep_mgp=%d topo_agg=%d flow_corridor=%d vcycles=%d overlay=%d kway_polish=%d sim_hbm_mb=%d "
      "net_dedup=%d det_jet=%d eject_chain=%d topo_dedup=%d topo_alpha=%.2f topo_map=%d twin_contract=%d minhash_chunk=%d "
      "bins=%d fanout=%d slack=%d fallback=%d hub_fallback=%d stall_fallback=%d hub_vote=%d hub_anchor_k=%d hub_sample=%d isolates=%d flow=%d rounds=%d "
      "ms_total=%lld ms_coarsen=%lld ms_fold=%lld ms_local=%lld ms_refine=%lld "
      "max_pins=%lld max_net_stored=%lld peak_bytes=%lld band_bytes=%lld peak_rss_bytes=%lld peak_device_bytes=%lld offload_bytes=%lld "
      "ghost_msgs=%lld ints_sent=%lld comm_ints=%lld intra_node_ints=%lld inter_node_ints=%lld total_inter_node_ints=%lld inter_node_bytes=%lld intra_node_msgs=%lld inter_node_msgs=%lld total_inter_node_msgs=%lld alltoall_rounds=%lld "
      "bins_thread=%lld bins_warp=%lld bins_cta=%lld max_cta_pins=%lld migrate=%lld seam_frac=%.5f hub_whole=%d "
      "cuda=%d fit=%d hash=%llu ok=%d\n",
      name.c_str(), opt.k, opt.eps, (unsigned long long)opt.seed, ranks, R.cut, (long long)R.comm_vol,
      (long long)R.inter_node_soed, R.imb, R.balanced, R.n, R.coarse_n, opt.v_fold, opt.coarsen.c_str(), opt.schema.c_str(),
      opt.score_buckets, opt.star_absorb ? 1 : 0, opt.spoke_contract ? 1 : 0, opt.central_below,
      opt.cmax_mode.c_str(), opt.merge_frac, opt.scale_hubs ? 1 : 0, opt.refine.c_str(),
      opt.seam.c_str(), opt.tau_net, opt.hub_cap, opt.node_size,
      opt.node_local_rounds, opt.locality_boost,
      opt.eff_res, opt.twohop_dist ? 1 : 0, opt.hub_chunk ? 1 : 0, opt.deep_mgp ? 1 : 0,
      opt.topo_agg ? 1 : 0, opt.flow_corridor ? 1 : 0, opt.vcycles, opt.overlay,
      opt.kway_vol_polish ? 1 : 0, opt.sim_hbm_mb,
      opt.net_dedup ? 1 : 0, opt.det_jet ? 1 : 0, opt.eject_chain ? 1 : 0,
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
      R.hub_whole, (opt.use_cuda != 0 && dist_cuda_available()) ? 1 : 0, R.fit,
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

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  RunOpts opt;
  std::string mtx, synthetic = "mtx", name, part_out;
  int seeds = 1, scale = 16, avg = 8, hub_pins = 0, degree = 0;
  bool self = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* flag) {
      if (i + 1 >= argc) {
        if (rank == 0) std::fprintf(stderr, "missing value for %s\n", flag);
        return std::string();
      }
      return std::string(argv[++i]);
    };
    if (a == "--mtx") mtx = need("--mtx");
    else if (a == "--synthetic") synthetic = need("--synthetic");
    else if (a == "--scale") scale = std::atoi(need("--scale").c_str());
    else if (a == "--avg") avg = std::atoi(need("--avg").c_str());
    else if (a == "--hub-pins") hub_pins = std::atoi(need("--hub-pins").c_str());
    else if (a == "--degree") degree = std::atoi(need("--degree").c_str());
    else if (a == "--k") opt.k = std::atoi(need("--k").c_str());
    else if (a == "--eps") opt.eps = std::atof(need("--eps").c_str());
    else if (a == "--seed") opt.seed = std::strtoull(need("--seed").c_str(), nullptr, 10);
    else if (a == "--seeds") seeds = std::atoi(need("--seeds").c_str());
    else if (a == "--v-fold") opt.v_fold = std::atoi(need("--v-fold").c_str());
    else if (a == "--core") opt.core = std::atoi(need("--core").c_str());
    else if (a == "--nseeds") opt.nseeds = std::atoi(need("--nseeds").c_str());
    else if (a == "--rounds") opt.rounds = std::atoi(need("--rounds").c_str());
    else if (a == "--frontier") opt.frontier = std::atoi(need("--frontier").c_str());
    else if (a == "--tau-net") opt.tau_net = std::atoi(need("--tau-net").c_str());
    else if (a == "--hub-cap") opt.hub_cap = std::atoi(need("--hub-cap").c_str());
    else if (a == "--node-size") opt.node_size = std::atoi(need("--node-size").c_str());
    else if (a == "--node-local-rounds")
      opt.node_local_rounds = std::atoi(need("--node-local-rounds").c_str());
    else if (a == "--locality-boost")
      opt.locality_boost = std::atoi(need("--locality-boost").c_str());
    else if (a == "--bins") opt.bins = std::atoi(need("--bins").c_str());
    else if (a == "--localize-mb") opt.localize_mb = std::atof(need("--localize-mb").c_str());
    else if (a == "--coarsen") opt.coarsen = need("--coarsen");
    else if (a == "--schema") opt.schema = need("--schema");
    else if (a == "--score-buckets")
      opt.score_buckets = std::atoi(need("--score-buckets").c_str());
    else if (a == "--star-absorb") opt.star_absorb = flag(need("--star-absorb"), 1);
    else if (a == "--spoke-contract") opt.spoke_contract = flag(need("--spoke-contract"), 1);
    else if (a == "--central-below")
      opt.central_below = std::atoi(need("--central-below").c_str());
    else if (a == "--cmax-mode") opt.cmax_mode = need("--cmax-mode");
    else if (a == "--merge-frac") opt.merge_frac = std::atof(need("--merge-frac").c_str());
    else if (a == "--scale-hubs") opt.scale_hubs = flag(need("--scale-hubs"), 0);
    else if (a == "--refine") opt.refine = need("--refine");
    else if (a == "--seam") opt.seam = need("--seam");
    else if (a == "--fallback") opt.fallback = flag(need("--fallback"), 1);
    else if (a == "--hub-fallback") opt.hub_fallback = flag(need("--hub-fallback"), 0);
    else if (a == "--stall-fallback") opt.stall_fallback = flag(need("--stall-fallback"), 0);
    else if (a == "--hub-vote") opt.hub_vote = flag(need("--hub-vote"), 0);
    else if (a == "--hub-anchor-k")
      opt.hub_anchor_k = std::atoi(need("--hub-anchor-k").c_str());
    else if (a == "--hub-sample") opt.hub_sample = std::atoi(need("--hub-sample").c_str());
    else if (a == "--isolates") opt.isolates = flag(need("--isolates"), 1);
    else if (a == "--flow") opt.flow = flag(need("--flow"), 1);
    else if (a == "--slack-filter") opt.slack_filter = flag(need("--slack-filter"), 1);
    else if (a == "--fanout") opt.fanout = flag(need("--fanout"), 1);
    else if (a == "--eff-res") {
      opt.eff_res = std::atoi(need("--eff-res").c_str());
      if (opt.eff_res > 0) opt.eff_res_iters = opt.eff_res;
    } else if (a == "--eff-res-alpha")
      opt.eff_res_alpha = std::atof(need("--eff-res-alpha").c_str());
    else if (a == "--eff-res-iters")
      opt.eff_res_iters = std::atoi(need("--eff-res-iters").c_str());
    else if (a == "--twohop-dist") opt.twohop_dist = flag(need("--twohop-dist"), 1);
    else if (a == "--hub-chunk") opt.hub_chunk = flag(need("--hub-chunk"), 1);
    else if (a == "--deep-mgp") opt.deep_mgp = flag(need("--deep-mgp"), 1);
    else if (a == "--topo-agg") opt.topo_agg = flag(need("--topo-agg"), 1);
    else if (a == "--flow-corridor") opt.flow_corridor = flag(need("--flow-corridor"), 1);
    else if (a == "--flow-corr-max-v")
      opt.flow_corr_max_v = std::atoi(need("--flow-corr-max-v").c_str());
    else if (a == "--flow-corr-tau")
      opt.flow_corr_tau = std::atoi(need("--flow-corr-tau").c_str());
    else if (a == "--vcycles") opt.vcycles = std::atoi(need("--vcycles").c_str());
    else if (a == "--overlay") opt.overlay = std::atoi(need("--overlay").c_str());
    else if (a == "--kway-vol-polish")
      opt.kway_vol_polish = flag(need("--kway-vol-polish"), 1);
    else if (a == "--sim-hbm-mb")
      opt.sim_hbm_mb = std::atoi(need("--sim-hbm-mb").c_str());
    else if (a == "--net-dedup") opt.net_dedup = flag(need("--net-dedup"), 1);
    else if (a == "--det-jet") opt.det_jet = flag(need("--det-jet"), 1);
    else if (a == "--eject-chain") opt.eject_chain = flag(need("--eject-chain"), 1);
    else if (a == "--topo-dedup") opt.topo_dedup = flag(need("--topo-dedup"), 1);
    else if (a == "--topo-alpha")
      opt.topo_alpha = std::atof(need("--topo-alpha").c_str());
    else if (a == "--topo-map") opt.topo_map = flag(need("--topo-map"), 1);
    else if (a == "--twin-contract")
      opt.twin_contract = flag(need("--twin-contract"), 1);
    else if (a == "--minhash-chunk")
      opt.minhash_chunk = std::atoi(need("--minhash-chunk").c_str());
    else if (a == "--flow-corr-max-n")
      opt.flow_corr_max_n = std::atoi(need("--flow-corr-max-n").c_str());
    else if (a == "--polish-max-n")
      opt.polish_max_n = std::atoi(need("--polish-max-n").c_str());
    else if (a == "--jet-patience")
      opt.jet_patience = std::atoi(need("--jet-patience").c_str());
    else if (a == "--jet-fine-rounds")
      opt.jet_fine_rounds = std::atoi(need("--jet-fine-rounds").c_str());
    else if (a == "--parallel-fold-seeds")
      opt.parallel_fold_seeds = flag(need("--parallel-fold-seeds"), 1);
    else if (a == "--fold-flow-max-pins")
      opt.fold_flow_max_pins = std::atoll(need("--fold-flow-max-pins").c_str());
    else if (a == "--min-shrink-pct")
      opt.min_shrink_pct = std::atof(need("--min-shrink-pct").c_str());
    else if (a == "--band-polish-max-v")
      opt.band_polish_max_v = std::atoi(need("--band-polish-max-v").c_str());
    else if (a == "--skip-jet-on-polish")
      opt.skip_jet_on_polish = flag(need("--skip-jet-on-polish"), 1);
    else if (a == "--cuda") opt.use_cuda = std::atoi(need("--cuda").c_str()) ? 1 : 0;
    else if (a == "--weights") opt.random_weights = need("--weights") == "random";
    else if (a == "--self-check") self = true;
    else if (a == "--name") name = need("--name");
    else if (a == "--part-out") part_out = need("--part-out");
    else if (rank == 0) std::fprintf(stderr, "unknown argument %s\n", a.c_str());
  }
  if (opt.k < 2) opt.k = 2;
  if (opt.tau_net < 2) opt.tau_net = 2;
  if (opt.hub_cap < opt.tau_net) opt.hub_cap = opt.tau_net;
  if (opt.node_size < 1) opt.node_size = 1;
  if (opt.node_local_rounds < 0) opt.node_local_rounds = 0;
  if (opt.locality_boost < 0) opt.locality_boost = 0;
  if (opt.score_buckets < 1) opt.score_buckets = 1;
  if (opt.central_below < 0) opt.central_below = 0;
  if (opt.hub_anchor_k < 0) opt.hub_anchor_k = 0;
  if (opt.hub_sample < 2) opt.hub_sample = 2;
  if (opt.k > 2 && (opt.k & (opt.k - 1))) {
    if (rank == 0) std::fprintf(stderr, "k must be a power of two\n");
    MPI_Finalize();
    return 2;
  }
  if (opt.v_fold < opt.core) opt.v_fold = opt.core;
  if (opt.nseeds < 1) opt.nseeds = 1;
  if (seeds < 1) seeds = 1;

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

  if (self) {
    int rc = mpi_self_check();
    MPI_Finalize();
    return rc;
  }

  int rc = 0;
  for (int s = 0; s < seeds; ++s) {
    RunOpts one = opt;
    one.seed = opt.seed + (uint64_t)s;
    DistGraph g;
    std::string tag = name;
    int fit = 1;
    if (synthetic == "rmat") {
      g = make_rmat(scale, avg, one.seed, rank, nranks, one.fanout, one.hub_cap, &fit);
      if (tag.empty()) tag = "rmat" + std::to_string(scale);
    } else if (synthetic == "hub") {
      g = make_hub(hub_pins, degree, rank, nranks, one.fanout, one.hub_cap);
      if (tag.empty()) tag = "hub" + std::to_string(hub_pins) + "d" + std::to_string(degree);
    } else if (synthetic == "random") {
      g = make_random(scale > 0 ? scale : 200, avg, one.seed, rank, nranks, one.fanout, one.hub_cap);
      if (tag.empty()) tag = "random" + std::to_string(g.n);
    } else {
      if (mtx.empty()) {
        if (rank == 0) std::fprintf(stderr, "usage: eval_dist_mpi --mtx file | --synthetic rmat|hub|random | --self-check\n");
        MPI_Finalize();
        return 2;
      }
      CSR csr = load_matrix_market(mtx);
      Hypergraph h = build_hypergraph(csr);
      g = slice_hypergraph(h, rank, nranks, one.fanout, one.hub_cap);
      if (tag.empty()) tag = stem(mtx);
    }
    apply_weights(g, one.seed, one.random_weights);
    g.tau_net = one.tau_net;
    g.hub_cap = one.hub_cap;
    g.node_size = one.node_size;
    init_topo_comms(g, one.node_size, one.topo_agg, one.topo_dedup);
    RunResult R;
    if (!fit || g.n <= 0) {
      R.fit = 0;
      R.ok = 0;
      R.n = g.n;
    } else {
      R = run_partition(std::move(g), one);
    }
    if (rank == 0) print_result(tag, one, nranks, R);
    if (rank == 0 && !part_out.empty() && !R.part.empty()) {
      std::string fn = part_out;
      if (seeds > 1) fn += "." + std::to_string(one.seed);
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

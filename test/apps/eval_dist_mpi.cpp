// MPI thesis driver. The single-process pipeline is not used here.
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "csr.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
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
      "RESULT name=%s k=%d eps=%.4f seed=%llu ranks=%d cut=%d imb=%.5f balanced=%d "
      "n=%d coarse_n=%d v_fold=%d coarsen=%s cmax=%s merge_frac=%.3f scale_hubs=%d refine=%s seam=%s "
      "bins=%d fanout=%d slack=%d fallback=%d isolates=%d flow=%d rounds=%d "
      "ms_total=%lld ms_coarsen=%lld ms_fold=%lld ms_local=%lld ms_refine=%lld "
      "max_pins=%lld max_net_stored=%lld peak_bytes=%lld band_bytes=%lld "
      "ghost_msgs=%lld ints_sent=%lld migrate=%lld seam_frac=%.5f hub_whole=%d "
      "fit=%d hash=%llu ok=%d\n",
      name.c_str(), opt.k, opt.eps, (unsigned long long)opt.seed, ranks, R.cut, R.imb,
      R.balanced, R.n, R.coarse_n, opt.v_fold, opt.coarsen.c_str(), opt.cmax_mode.c_str(),
      opt.merge_frac, opt.scale_hubs ? 1 : 0, opt.refine.c_str(),
      opt.seam.c_str(), opt.bins, opt.fanout ? 1 : 0, opt.slack_filter ? 1 : 0,
      opt.fallback ? 1 : 0, opt.isolates ? 1 : 0, opt.flow ? 1 : 0, opt.rounds,
      (long long)R.ms_total, (long long)R.ms_coarsen, (long long)R.ms_fold,
      (long long)R.ms_local, (long long)R.ms_refine, (long long)R.max_pins,
      (long long)R.max_net_stored, (long long)R.peak_bytes, (long long)R.band_bytes,
      (long long)R.ghost_msgs, (long long)R.ints_sent, (long long)R.migrate, R.seam_frac,
      R.hub_whole, R.fit, (unsigned long long)R.hash, R.ok);
  for (const auto& row : R.levels) {
    std::printf(
        "LEVEL name=%s seed=%llu phase=%s level=%d n=%d n_out=%d max_cluster_w=%d "
        "heavy_root=%d rated=%d fallback_merges=%d pins=%lld cut_nets=%d "
        "band_pins=%lld band_bytes=%lld cut=%d ms=%.1f\n",
        name.c_str(), (unsigned long long)opt.seed, row.phase, row.level, row.n, row.n_out,
        row.max_cluster_w, row.heavy_root, row.rated_merges, row.fallback_merges,
        (long long)row.pins, row.cut_nets, (long long)row.band_pins, (long long)row.band_bytes,
        row.cut, row.ms);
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
  std::string mtx, synthetic = "mtx", name;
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
    else if (a == "--bins") opt.bins = std::atoi(need("--bins").c_str());
    else if (a == "--localize-mb") opt.localize_mb = std::atof(need("--localize-mb").c_str());
    else if (a == "--coarsen") opt.coarsen = need("--coarsen");
    else if (a == "--cmax-mode") opt.cmax_mode = need("--cmax-mode");
    else if (a == "--merge-frac") opt.merge_frac = std::atof(need("--merge-frac").c_str());
    else if (a == "--scale-hubs") opt.scale_hubs = flag(need("--scale-hubs"), 0);
    else if (a == "--refine") opt.refine = need("--refine");
    else if (a == "--seam") opt.seam = need("--seam");
    else if (a == "--fallback") opt.fallback = flag(need("--fallback"), 1);
    else if (a == "--isolates") opt.isolates = flag(need("--isolates"), 1);
    else if (a == "--flow") opt.flow = flag(need("--flow"), 1);
    else if (a == "--slack-filter") opt.slack_filter = flag(need("--slack-filter"), 1);
    else if (a == "--fanout") opt.fanout = flag(need("--fanout"), 1);
    else if (a == "--weights") opt.random_weights = need("--weights") == "random";
    else if (a == "--self-check") self = true;
    else if (a == "--name") name = need("--name");
    else if (rank == 0) std::fprintf(stderr, "unknown argument %s\n", a.c_str());
  }
  if (opt.k < 2) opt.k = 2;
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
    RunResult R;
    if (!fit || g.n <= 0) {
      R.fit = 0;
      R.ok = 0;
      R.n = g.n;
    } else {
      R = run_partition(std::move(g), one);
    }
    if (rank == 0) print_result(tag, one, nranks, R);
    if (R.fit && !R.ok) rc = 1;
  }
  MPI_Finalize();
  return rc;
}

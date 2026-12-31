#include <mpi.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_launch_env.hpp"
#include "gpu/device_vcycle.hpp"
#include "mpi/mpi_dist.hpp"

namespace {

void print_prof_telemetry(const gpu::KWayStats& ks, int nranks) {
  const auto& sk = ks.input_skew;
  int rdiv = std::max(1, nranks);
  std::printf(
      "  GPU_SKEW loc=[%lld..%lld avg=%lld] inc_pins=[%lld..%lld avg=%lld] "
      "owned_pins=[%lld..%lld avg=%lld] hub_pins=[%lld..%lld avg=%lld]\n",
      (long long)sk.loc_min, (long long)sk.loc_max, (long long)(sk.loc_sum / rdiv),
      (long long)sk.inc_min, (long long)sk.inc_max, (long long)(sk.inc_sum / rdiv),
      (long long)sk.owned_min, (long long)sk.owned_max, (long long)(sk.owned_sum / rdiv),
      (long long)sk.hub_min, (long long)sk.hub_max, (long long)(sk.hub_sum / rdiv));

  const auto& cp0 = ks.comm_prof_self;
  const auto& cpm = ks.comm_prof_max;
  double comm_self_ms =
      cp0.ms_nccl_a2a + cp0.ms_nccl_other + cp0.ms_mpi_counts + cp0.ms_mpi_ctrl + cp0.ms_a2a_pack;
  double comm_max_ms =
      cpm.ms_nccl_a2a + cpm.ms_nccl_other + cpm.ms_mpi_counts + cpm.ms_mpi_ctrl + cpm.ms_a2a_pack;
  std::printf(
      "  GPU_PHASES comm_det=%.1f coarsen=%.1f init=%.1f refine=%.1f "
      "(finest_ref=%.1f final_rebal=%.1f) comm_self=%.1f comm_max=%.1f\n",
      ks.ms_comm_det, ks.ms_coarsen, ks.ms_init, ks.ms_refine, ks.ms_refine_finest,
      ks.ms_final_rebal, comm_self_ms, comm_max_ms);

  auto print_cp = [](const char* who, const gpu::CommProf& c) {
    std::printf(
        "  GPU_COMM (%s) nccl_a2a=%.1f nccl_other=%.1f mpi_cnts=%.1f mpi_ctrl=%.1f "
        "drain=%.1f a2a_pack=%.1f a2a=%lld(known=%lld) ar=%lld agv=%lld bc=%lld mpi_calls=%lld "
        "sent_mb=%.2f recv_mb=%.2f\n",
        who, c.ms_nccl_a2a, c.ms_nccl_other, c.ms_mpi_counts, c.ms_mpi_ctrl, c.ms_stream_drain,
        c.ms_a2a_pack, (long long)c.a2a_calls, (long long)c.a2a_known_calls,
        (long long)c.allreduce_calls, (long long)c.allgatherv_calls, (long long)c.bcast_calls,
        (long long)c.mpi_ctrl_calls, (double)c.a2a_bytes_sent / (1024.0 * 1024.0),
        (double)c.a2a_bytes_recv / (1024.0 * 1024.0));
  };
  print_cp("r0", cp0);
  if (nranks > 1) print_cp("max", cpm);
  if (cp0.a2a_calls > 0) {
    std::printf(
        "  GPU_A2A_HIST (r0) 0B=%lld 1B-4K=%lld 4K-64K=%lld 64K-256K=%lld 256K-1M=%lld "
        "1M-4M=%lld >4M=%lld\n",
        (long long)cp0.a2a_hist[0], (long long)cp0.a2a_hist[1], (long long)cp0.a2a_hist[2],
        (long long)cp0.a2a_hist[3], (long long)cp0.a2a_hist[4], (long long)cp0.a2a_hist[5],
        (long long)cp0.a2a_hist[6]);
  }
  if (cpm.tt_calls > 0) {
    std::printf("  GPU_TT (max) calls=%lld pack=%.1f hop1_nv=%.1f hop2_net=%.1f\n",
                (long long)cpm.tt_calls, cpm.ms_tt_pack, cpm.ms_tt_hop1, cpm.ms_tt_hop2);
  }

  for (const auto& ds : ks.deep_splits) {
    std::printf(
        "  GPU_DEEP_SPLIT depth=%d k=%d(%d+%d) ranks=%d+%d n=%d|%d ms_left=%.1f ms_right=%.1f\n",
        ds.depth, ds.k, ds.kl, ds.kr, ds.nr_l, ds.nr_r, ds.n_left, ds.n_right, ds.ms_left,
        ds.ms_right);
  }
  for (const auto& ls : ks.level_stats) {
    std::printf(
        "  GPU_LVL vc=%d lvl=%d kept=%d n=%d->%d nnets=%d pins=%lld [%lld..%lld] "
        "own_max=%lld hub_max=%lld max_deg=%d sh=%d [<=1:%d 2:%d 3..8:%d 9..64:%d >64:%d] "
        "c_ms=%.1f r_ms=%.1f dev_mb=%.2f\n",
        ls.vcycle, ls.level, ls.kept, ls.n_in, ls.n_out, ls.nnets_out, (long long)ls.inc_pins,
        (long long)ls.inc_pins_min, (long long)ls.inc_pins_max, (long long)ls.owned_pins_max,
        (long long)ls.hub_pins_max, ls.max_deg, ls.net_sharded, ls.net_le1, ls.net_sz2, ls.net_3_8,
        ls.net_9_64, ls.net_gt64, ls.ms_coarsen, ls.ms_refine,
        (double)ls.dev_bytes / (1024.0 * 1024.0));
  }
}

struct BenchCfg {
  std::string mtx;
  std::string name;
  std::string part_out;
  std::string cache_dir;
  int synth_scale = 0;
  int synth_avg = 12;
  int k = 2;
  double eps = 0.05;
  uint64_t seed = 1;
  int fold_at = 512;
  double stack_stride = 1.5;
  bool pfanout = true;
  bool loc_fm = true;
  bool comm = true;
  bool force_rec = false;
  bool deep_mgp = true;
  int vcycles = 12;  // hard cap; a gain under 1% stops the loop earlier
  bool prof = false;
  std::string mode = "hypergraph";  // hypergraph | spmm
  std::string weights = "unit";     // unit | degree | random
  bool weights_explicit = false;
  bool spmm_diag = false;  // ensure self-pin (v, v) in column net v for symmetric-owner SpMM
  bool spmm_diag_explicit = false;
  bool check_block_order = false;
  double skip_if_block_km1_ratio = -1.0;
  bool skip_ratio_explicit = false;
  int node_size = 0;
  int topo_beta = 0;
  bool topo_beta_explicit = false;
  int topo_node_size = 0;
  int rma_counts = -1;
  int two_tier = -1;
  bool host_comm = false;
};

std::string stem(const std::string& p) {
  auto sl = p.find_last_of('/');
  std::string b = (sl == std::string::npos) ? p : p.substr(sl + 1);
  auto dt = b.find_last_of('.');
  if (dt != std::string::npos) b = b.substr(0, dt);
  return b;
}

constexpr uint64_t kCsrCacheMagic = 0x474C41445F435352ULL;  // "GLAD_CSR"
constexpr uint32_t kCsrCacheVersion = 1;

struct CsrCacheHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t hub_cap;
  int32_t rank;
  int32_t nranks;
  int32_t n;
  int32_t n_orig;
  int32_t nnets;
  int32_t tau_net;
  int32_t flags;  // bit0=fanout, bit1=unit_net_w
  int32_t pad;
  int64_t src_size;
  int64_t src_mtime_ns;
  uint64_t path_hash;
  int64_t total_pins_cached;
};

uint64_t fnv1a_str(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) {
    h ^= (uint64_t)c;
    h *= 1099511628211ULL;
  }
  return h;
}

bool cache_write_all(std::FILE* f, const void* ptr, size_t bytes) {
  const uint8_t* p = (const uint8_t*)ptr;
  size_t off = 0;
  while (off < bytes) {
    size_t chunk = std::min<size_t>(bytes - off, 1u << 28);
    if (std::fwrite(p + off, 1, chunk, f) != chunk) return false;
    off += chunk;
  }
  return true;
}

bool cache_read_all(std::FILE* f, void* ptr, size_t bytes) {
  uint8_t* p = (uint8_t*)ptr;
  size_t off = 0;
  while (off < bytes) {
    size_t chunk = std::min<size_t>(bytes - off, 1u << 28);
    if (std::fread(p + off, 1, chunk, f) != chunk) return false;
    off += chunk;
  }
  return true;
}

template <typename T>
bool cache_write_vec(std::FILE* f, const std::vector<T>& v) {
  uint64_t len = (uint64_t)v.size();
  if (!cache_write_all(f, &len, sizeof(len))) return false;
  if (len == 0) return true;
  return cache_write_all(f, v.data(), (size_t)len * sizeof(T));
}

template <typename T>
bool cache_read_vec(std::FILE* f, std::vector<T>* v) {
  uint64_t len = 0;
  if (!cache_read_all(f, &len, sizeof(len))) return false;
  v->resize((size_t)len);
  if (len == 0) return true;
  return cache_read_all(f, v->data(), (size_t)len * sizeof(T));
}

bool mtx_cache_key(const std::string& mtx, const std::string& cache_dir, int rank, int nranks,
                   int hub_cap, bool spmm_diag, std::string* path_out, CsrCacheHeader* key_out) {
  std::error_code ec;
  auto canon = std::filesystem::weakly_canonical(mtx, ec);
  std::string pstr = ec ? mtx : canon.string();
  auto fsz = std::filesystem::file_size(pstr, ec);
  if (ec) return false;
  auto ft = std::filesystem::last_write_time(pstr, ec);
  if (ec) return false;
  int64_t mt = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                   ft.time_since_epoch())
                   .count();
  uint64_t ph = fnv1a_str(pstr);
  char fname[256];
  std::snprintf(fname, sizeof(fname), "%s_%016llx_np%d_r%d_h%d%s.glcsr", stem(pstr).c_str(),
                (unsigned long long)ph, nranks, rank, hub_cap, spmm_diag ? "_diag" : "");
  *path_out = (std::filesystem::path(cache_dir) / fname).string();
  *key_out = CsrCacheHeader{};
  key_out->magic = kCsrCacheMagic;
  key_out->version = kCsrCacheVersion;
  key_out->hub_cap = (uint32_t)hub_cap;
  key_out->rank = rank;
  key_out->nranks = nranks;
  key_out->src_size = (int64_t)fsz;
  key_out->src_mtime_ns = mt;
  key_out->path_hash = ph;
  key_out->flags = spmm_diag ? 4 : 0;
  return true;
}

bool try_load_csr_cache(const std::string& cpath, const CsrCacheHeader& key, MPI_Comm comm,
                        DistGraph* g_out) {
  std::FILE* f = std::fopen(cpath.c_str(), "rb");
  if (!f) return false;
  CsrCacheHeader hdr{};
  bool ok = cache_read_all(f, &hdr, sizeof(hdr)) && hdr.magic == key.magic &&
            hdr.version == key.version && hdr.hub_cap == key.hub_cap && hdr.rank == key.rank &&
            hdr.nranks == key.nranks && hdr.src_size == key.src_size &&
            hdr.src_mtime_ns == key.src_mtime_ns && hdr.path_hash == key.path_hash &&
            ((hdr.flags & 4) == (key.flags & 4));
  DistGraph g;
  if (ok) {
    g.n = hdr.n;
    g.n_orig = hdr.n_orig;
    g.nnets = hdr.nnets;
    g.rank = hdr.rank;
    g.nranks = hdr.nranks;
    g.comm = comm;
    g.tau_net = hdr.tau_net;
    g.hub_cap = (int)hdr.hub_cap;
    g.fanout = (hdr.flags & 1) != 0;
    g.unit_net_w = (hdr.flags & 2) != 0;
    g.total_pins_cached = hdr.total_pins_cached;
    ok = cache_read_vec(f, &g.v0) && cache_read_vec(f, &g.vw) && cache_read_vec(f, &g.comm_id) &&
         cache_read_vec(f, &g.part) && cache_read_vec(f, &g.net_w) &&
         cache_read_vec(f, &g.net_size_sharded) && cache_read_vec(f, &g.net_owner16) &&
         cache_read_vec(f, &g.net_owner32) && cache_read_vec(f, &g.owned_ids) &&
         cache_read_vec(f, &g.owned_ptr) && cache_read_vec(f, &g.owned_data) &&
         cache_read_vec(f, &g.hub_ids) && cache_read_vec(f, &g.hub_size_loc) &&
         cache_read_vec(f, &g.hub_owner_loc) && cache_read_vec(f, &g.inc_ptr) &&
         cache_read_vec(f, &g.inc_data);
  }
  if (ok) {
    std::vector<int64_t> hub_ptr;
    std::vector<int> hub_data;
    ok = cache_read_vec(f, &hub_ptr) && cache_read_vec(f, &hub_data);
    if (ok && !hub_ptr.empty()) {
      size_t nh = hub_ptr.size() - 1;
      if (nh != g.hub_ids.size() || hub_ptr.back() != (int64_t)hub_data.size()) {
        ok = false;
      } else {
        g.hub_pins.resize(nh);
        for (size_t i = 0; i < nh; ++i) {
          int64_t b = hub_ptr[i], e = hub_ptr[i + 1];
          if (b < 0 || e < b || e > (int64_t)hub_data.size()) {
            ok = false;
            break;
          }
          g.hub_pins[i].assign(hub_data.begin() + b, hub_data.begin() + e);
        }
      }
    }
  }
  std::fclose(f);
  if (!ok) return false;
  *g_out = std::move(g);
  return true;
}

bool save_csr_cache(const std::string& cache_dir, const std::string& cpath,
                    const CsrCacheHeader& key, const DistGraph& g) {
  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);
  std::string tmp_path = cpath + ".tmp." + std::to_string((unsigned long long)::getpid());
  std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
  if (!f) return false;
  CsrCacheHeader hdr = key;
  hdr.n = g.n;
  hdr.n_orig = g.n_orig;
  hdr.nnets = g.nnets;
  hdr.tau_net = g.tau_net;
  hdr.flags = (g.fanout ? 1 : 0) | (g.unit_net_w ? 2 : 0) | (key.flags & 4);
  hdr.total_pins_cached = g.total_pins_cached;
  std::vector<int64_t> hub_ptr;
  std::vector<int> hub_data;
  if (!g.hub_pins.empty()) {
    hub_ptr.resize(g.hub_pins.size() + 1, 0);
    int64_t tot = 0;
    for (const auto& hp : g.hub_pins) tot += (int64_t)hp.size();
    hub_data.reserve((size_t)tot);
    for (size_t i = 0; i < g.hub_pins.size(); ++i) {
      hub_data.insert(hub_data.end(), g.hub_pins[i].begin(), g.hub_pins[i].end());
      hub_ptr[i + 1] = (int64_t)hub_data.size();
    }
  }
  bool ok = cache_write_all(f, &hdr, sizeof(hdr)) && cache_write_vec(f, g.v0) &&
            cache_write_vec(f, g.vw) && cache_write_vec(f, g.comm_id) &&
            cache_write_vec(f, g.part) && cache_write_vec(f, g.net_w) &&
            cache_write_vec(f, g.net_size_sharded) && cache_write_vec(f, g.net_owner16) &&
            cache_write_vec(f, g.net_owner32) && cache_write_vec(f, g.owned_ids) &&
            cache_write_vec(f, g.owned_ptr) && cache_write_vec(f, g.owned_data) &&
            cache_write_vec(f, g.hub_ids) && cache_write_vec(f, g.hub_size_loc) &&
            cache_write_vec(f, g.hub_owner_loc) && cache_write_vec(f, g.inc_ptr) &&
            cache_write_vec(f, g.inc_data) && cache_write_vec(f, hub_ptr) &&
            cache_write_vec(f, hub_data);
  if (std::fflush(f) != 0) ok = false;
  if (std::fclose(f) != 0) ok = false;
  if (!ok) {
    std::remove(tmp_path.c_str());
    return false;
  }
  if (std::rename(tmp_path.c_str(), cpath.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return false;
  }
  return true;
}

int run_bench_mode(const gpu::DeviceComm& dc, const BenchCfg& cfg, int rank, int nranks) {
  auto t_load0 = std::chrono::steady_clock::now();
  DistGraph g;
  int fit = 1;
  std::string tag = cfg.name;
  if (!cfg.mtx.empty()) {
    bool cache_hit = false;
    std::string cpath;
    CsrCacheHeader ckey{};
    bool use_cache = !cfg.cache_dir.empty() &&
                     mtx_cache_key(cfg.mtx, cfg.cache_dir, rank, nranks, 64, cfg.spmm_diag, &cpath,
                                   &ckey);
    if (use_cache) {
      int loc_hit = try_load_csr_cache(cpath, ckey, MPI_COMM_WORLD, &g) ? 1 : 0;
      int all_hit = loc_hit;
      if (nranks > 1) MPI_Allreduce(&loc_hit, &all_hit, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      cache_hit = (all_hit != 0);
      if (!cache_hit && loc_hit) g = DistGraph{};
    }
    if (!cache_hit) {
      g = load_and_slice_mtx_parallel(cfg.mtx, rank, nranks, true, 64, MPI_COMM_WORLD,
                                      /*compact_gpu_meta=*/true, /*add_diag=*/cfg.spmm_diag);
      if (use_cache) save_csr_cache(cfg.cache_dir, cpath, ckey, g);
    }
    apply_weights(g, cfg.seed, cfg.weights == "random");
    if (tag.empty()) tag = stem(cfg.mtx);
  } else {
    g = make_rmat(cfg.synth_scale, cfg.synth_avg, cfg.seed, rank, nranks, true, 64, &fit,
                  MPI_COMM_WORLD, /*compact_gpu_meta=*/true);
    if (cfg.weights == "random") apply_weights(g, cfg.seed, true);
    if (tag.empty()) tag = "rmat" + std::to_string(cfg.synth_scale);
  }
  double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
  const int g_n = g.n;
  const int g_nnets = g.nnets;
  const int64_t pins = global_pins(g);

  auto t_up0 = std::chrono::steady_clock::now();
  gpu::DeviceDistGraph dg;
  if (!gpu::upload_from_host(g, &dg)) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] upload_from_host failed on %s\n", tag.c_str());
    return 1;
  }
  // Free host DistGraph immediately after GPU upload so host RAM is not pinned during partitioning.
  g = DistGraph{};
  if (dg.inc_ptr.len == 0 && !gpu::device_build_incidence(dc, &dg)) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] device_build_incidence failed on %s\n", tag.c_str());
    return 1;
  }
  if (cfg.weights == "degree" && !gpu::device_apply_degree_weights(dc, &dg)) {
    if (rank == 0) {
      std::fprintf(stderr, "[FAIL] device_apply_degree_weights failed on %s\n", tag.c_str());
    }
    return 1;
  }
  double up_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();

  // Optional fast sanity check: evaluate contiguous block order before spending time coarsening.
  bool skipped_block_cheap = false;
  gpu::BlockOrderStats bstats{};
  if (cfg.check_block_order || cfg.skip_if_block_km1_ratio >= 0.0) {
    if (!gpu::device_block_order_stats(dc, dg, &bstats)) {
      if (rank == 0) {
        std::fprintf(stderr, "[FAIL] device_block_order_stats failed on %s\n", tag.c_str());
      }
      return 1;
    }
    if (rank == 0) {
      std::printf(
          "BLOCK_ORDER name=%s ranks=%d pins=%lld cut=%lld km1=%lld "
          "km1_per_nnz=%.5f km1_per_n=%.4f min_nnz=%lld max_nnz=%lld nnz_skew=%.3f ms=%.1f\n",
          tag.c_str(), nranks, (long long)bstats.glob_pins, (long long)bstats.cut,
          (long long)bstats.km1, bstats.km1_per_nnz, bstats.km1_per_n,
          (long long)bstats.min_pins, (long long)bstats.max_pins, bstats.nnz_skew, bstats.ms);
      std::fflush(stdout);
    }
    if (cfg.skip_if_block_km1_ratio >= 0.0 && cfg.k == nranks &&
        bstats.km1_per_nnz < cfg.skip_if_block_km1_ratio &&
        bstats.nnz_skew <= 1.0 + cfg.eps + 1e-6) {
      std::vector<int> h_blk((size_t)std::max(0, dg.loc), rank);
      if (!dg.part.upload(h_blk)) return 1;
      skipped_block_cheap = true;
    }
  }

  const int eff_topo_ns = (cfg.topo_node_size > 0) ? cfg.topo_node_size
                                                   : (dc.homogeneous_nodes ? dc.node_size : 0);
  const int eff_num_nodes = (eff_topo_ns > 0) ? ((cfg.k + eff_topo_ns - 1) / eff_topo_ns) : 1;
  int eff_topo_beta = cfg.topo_beta;
  bool auto_topo = false;
  if (cfg.mode == "spmm" && !cfg.topo_beta_explicit && eff_topo_ns >= 2 && eff_num_nodes >= 4 &&
      cfg.k <= 64 && (cfg.topo_node_size > 0 || dc.homogeneous_nodes)) {
    eff_topo_beta = std::min(eff_topo_ns, 4);
    auto_topo = true;
  }

  gpu::VCycleParams vp;
  vp.fold_at = cfg.fold_at;
  vp.eps = cfg.eps;
  vp.seed = cfg.seed;
  vp.stack_stride = cfg.stack_stride;
  vp.pfanout = cfg.pfanout;
  vp.use_localized_fm = cfg.loc_fm;
  vp.community_coarsen = cfg.comm;
  vp.force_recursive = cfg.force_rec;
  vp.deep_mgp = cfg.deep_mgp;
  vp.prof = cfg.prof;
  vp.vcycles = cfg.vcycles;
  vp.topo_beta = eff_topo_beta;
  vp.topo_node_size = eff_topo_ns;

  auto fill_ks = [&](gpu::KWayStats* ks) -> bool {
    gpu::VCycleStats vs{};
    if (cfg.k == 2) {
      if (!gpu::device_bisect_vcycle(dc, &dg, vp, &vs)) return false;
      ks->k = 2;
      ks->cut = vs.final_cut;
      ks->km1 = vs.final_cut;
      double avg = (double)(vs.w0 + vs.w1) / 2.0;
      ks->imb = (avg > 0.0) ? ((double)std::max(vs.w0, vs.w1) / avg - 1.0) : 0.0;
      ks->balanced = vs.balanced;
      ks->coarse_n = vs.coarse_n;
      ks->ms_coarsen = vs.ms_coarsen;
      ks->ms_init = vs.ms_init;
      ks->ms_refine = vs.ms_refine;
      ks->ms_comm_det = vs.ms_comm_det;
      ks->ms_refine_finest = vs.ms_refine_finest;
      ks->ms_final_rebal = vs.ms_final_rebal;
      ks->ms_total = vs.ms_total;
      ks->peak_device_bytes = vs.peak_device_bytes;
      ks->input_skew = vs.input_skew;
      ks->comm_prof_self = vs.comm_prof_self;
      ks->comm_prof_max = vs.comm_prof_max;
      ks->level_stats = std::move(vs.level_stats);
      return true;
    }
    return gpu::device_partition_kway(dc, &dg, cfg.k, vp, ks);
  };

  gpu::KWayStats ks{};
  bool vcycle_ok = true;
  if (skipped_block_cheap) {
    ks.k = cfg.k;
    ks.cut = bstats.cut;
    ks.km1 = bstats.km1;
    ks.imb = bstats.nnz_skew - 1.0;
    ks.balanced = (bstats.nnz_skew <= 1.0 + cfg.eps + 1e-6);
    ks.ms_total = bstats.ms;
  } else {
    vcycle_ok = fill_ks(&ks);
  }
  int loc_ok = vcycle_ok ? 1 : 0;
  int all_ok = loc_ok;
  if (nranks > 1) {
    MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_MIN, dc.comm);
  }
  bool ok = (all_ok != 0);
  if (!ok) {
    if (!vcycle_ok) {
      std::fprintf(stderr, "[eval_gpu r%d/%d] partitioning failed (OOM or GPU error)\n", rank,
                   nranks);
      std::fflush(stderr);
    }
    return 1;
  }
  // A/B verification aid: a fingerprint of the final partition.  Each rank FNV-1a hashes its
  // local part block and rank 0 folds the per-rank hashes in rank order, so the printed value
  // is identical for identical partitions and changes if any single label differs.  Purely
  // observational: it never feeds back into partitioning.
  uint64_t part_hash = 0;
  {
    std::vector<int> h_part;
    uint64_t loc_h = 1469598103934665603ULL;
    if (dg.part.len > 0) {
      if (!dg.part.download(h_part)) return 1;
      for (int v : h_part) {
        loc_h ^= (uint64_t)(uint32_t)v;
        loc_h *= 1099511628211ULL;
      }
    }
    std::vector<uint64_t> all_h((size_t)std::max(1, nranks), 0);
    if (MPI_Gather(&loc_h, 1, MPI_UINT64_T, all_h.data(), 1, MPI_UINT64_T, 0, dc.comm) !=
        MPI_SUCCESS) {
      return 1;
    }
    if (rank == 0) {
      uint64_t h = 1469598103934665603ULL;
      for (int r = 0; r < nranks; ++r) {
        for (int b = 0; b < 8; ++b) {
          h ^= (all_h[(size_t)r] >> (8 * b)) & 0xffULL;
          h *= 1099511628211ULL;
        }
      }
      part_hash = h;
    }
  }

  // Optional partition dump: gather dg.part (each rank's contiguous slice
  // [v0[rank], v0[rank+1]) of the host DistGraph) to rank 0 and write one label per
  // matrix row, the format score_part --part consumes.
  if (!cfg.part_out.empty() && ok) {
    std::vector<int> h_loc;
    if (dg.part.len > 0 && !dg.part.download(h_loc)) return 1;
    int loc_n = (int)h_loc.size();
    std::vector<int> counts((size_t)nranks, 0), displs((size_t)nranks, 0);
    if (MPI_Gather(&loc_n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, dc.comm) != MPI_SUCCESS)
      return 1;
    int tot = 0;
    for (int r = 0; r < nranks; ++r) {
      displs[(size_t)r] = tot;
      tot += counts[(size_t)r];
    }
    std::vector<int> all_part((size_t)(rank == 0 ? tot : 0), 0);
    if (MPI_Gatherv(h_loc.data(), loc_n, MPI_INT, all_part.data(), counts.data(), displs.data(),
                    MPI_INT, 0, dc.comm) != MPI_SUCCESS)
      return 1;
    if (rank == 0) {
      std::ofstream out(cfg.part_out);
      if (!out) return 1;
      for (int v : all_part) out << v << '\n';
      out.flush();
      if (!out) return 1;
    }
  }

  if (rank == 0) {
    std::printf(
        "GPU_BENCH name=%s ranks=%d k=%d n=%d nnets=%d pins=%lld load_ms=%.1f upload_ms=%.1f "
        "ms_total=%.1f ms_coarsen=%.1f ms_init=%.1f ms_refine=%.1f "
        "coarse_n=%d cut=%lld km1=%lld imb=%.5f balanced=%d peak_dev_mb=%.2f ok=%d "
        "part_hash=%016llx%s\n",
        tag.c_str(), nranks, cfg.k, g_n, g_nnets, (long long)pins, load_ms, up_ms, ks.ms_total,
        ks.ms_coarsen, ks.ms_init, ks.ms_refine, ks.coarse_n, (long long)ks.cut, (long long)ks.km1,
        ks.imb, (int)ks.balanced, (double)ks.peak_device_bytes / (1048576.0), ok ? 1 : 0,
        (unsigned long long)part_hash, skipped_block_cheap ? " skipped_block_cheap=1" : "");
    if (eff_topo_beta > 0) {
      std::printf("  TOPO_CFG beta=%d node_size=%d num_nodes=%d%s\n", eff_topo_beta, eff_topo_ns,
                  eff_num_nodes, auto_topo ? " auto=1" : "");
    }
    if (cfg.prof) print_prof_telemetry(ks, nranks);
    std::fflush(stdout);
  }
  if (cfg.host_comm) {
    long long loc_b[2] = {(long long)dc.host_intra_bytes, (long long)dc.host_inter_bytes};
    long long sum_b[2] = {0, 0};
    if (MPI_Allreduce(loc_b, sum_b, 2, MPI_LONG_LONG, MPI_SUM, dc.comm) != MPI_SUCCESS) return 1;
    std::vector<long long> row((size_t)nranks, 0), msgs((size_t)nranks, 0);
    if ((int)dc.host_peer_bytes.size() == nranks) {
      for (int d = 0; d < nranks; ++d) {
        row[(size_t)d] = (long long)dc.host_peer_bytes[(size_t)d];
        msgs[(size_t)d] = (long long)dc.host_peer_msgs[(size_t)d];
      }
    }
    std::vector<long long> mat((size_t)nranks * (size_t)nranks, 0);
    std::vector<long long> mat_m((size_t)nranks * (size_t)nranks, 0);
    if (MPI_Gather(row.data(), nranks, MPI_LONG_LONG, mat.data(), nranks, MPI_LONG_LONG, 0,
                   dc.comm) != MPI_SUCCESS ||
        MPI_Gather(msgs.data(), nranks, MPI_LONG_LONG, mat_m.data(), nranks, MPI_LONG_LONG, 0,
                   dc.comm) != MPI_SUCCESS) {
      return 1;
    }
    if (rank == 0) {
      std::printf("HOST_COMM node_size=%d num_nodes=%d intra_mb=%.2f inter_mb=%.2f\n", dc.node_size,
                  dc.num_nodes, (double)sum_b[0] / (1024.0 * 1024.0),
                  (double)sum_b[1] / (1024.0 * 1024.0));
      std::error_code ec;
      std::filesystem::create_directories("docs/data/host_comm", ec);
      char fname[256];
      std::snprintf(fname, sizeof(fname), "docs/data/host_comm/%s_np%d_ns%d_k%d_seed%llu%s.json",
                    tag.c_str(), nranks, dc.node_size, cfg.k, (unsigned long long)cfg.seed,
                    dc.two_tier_mode > 0 ? "_tt1" : "");
      for (char* c = fname; *c; ++c) {
        if (*c == '/' || *c == '.' || *c == '_' || *c == '-' || (*c >= 'a' && *c <= 'z') ||
            (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9')) {
          continue;
        }
        *c = '_';
      }
      std::ofstream out(fname);
      if (!out) return 1;
      out << "{\n  \"graph\": \"" << tag << "\",\n  \"ranks\": " << nranks << ",\n  \"k\": " << cfg.k
          << ",\n  \"seed\": " << (unsigned long long)cfg.seed << ",\n  \"vcycles\": " << cfg.vcycles
          << ",\n  \"node_size\": " << dc.node_size << ",\n  \"num_nodes\": " << dc.num_nodes
          << ",\n  \"cut\": " << (long long)ks.cut << ",\n  \"km1\": " << (long long)ks.km1
          << ",\n  \"ms_total\": " << ks.ms_total << ",\n  \"part_hash\": \"";
      char hex[32];
      std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)part_hash);
      out << hex << "\",\n  \"two_tier\": " << (dc.two_tier_mode > 0 ? 1 : 0)
          << ",\n  \"intra_bytes\": " << sum_b[0] << ",\n  \"inter_bytes\": " << sum_b[1]
          << ",\n  \"peer_bytes\": [";
      for (size_t i = 0; i < mat.size(); ++i) out << (i ? ", " : "") << mat[i];
      out << "],\n  \"peer_msgs\": [";
      for (size_t i = 0; i < mat_m.size(); ++i) out << (i ? ", " : "") << mat_m[i];
      out << "]\n}\n";
      out.flush();
      if (!out) return 1;
      std::printf("HOST_COMM_JSON %s\n", fname);
      std::fflush(stdout);
    }
  }
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  BenchCfg cfg;
  if (const char* cd = std::getenv("DIST_PATOH_CSR_CACHE"); cd && cd[0]) {
    cfg.cache_dir = cd;
  }
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_s = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        if (rank == 0) std::fprintf(stderr, "error: %s requires a value\n", flag);
        MPI_Finalize();
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      if (rank == 0) {
        std::printf(
            "Usage: eval_gpu (--mtx <path> | --rmat <scale>) [--k <parts>] [--eps <tol>] "
            "[--seed <s>]\n"
            "                [--fold-at <n>] [--stack-stride <f>] [--pfanout 0|1] [--comm 0|1]\n"
            "                [--loc-fm 0|1]\n"
            "                [--vcycles <n>] [--rec 0|1] [--deep-mgp 0|1] [--prof 0|1]\n"
            "                [--mode hypergraph|spmm]\n"
            "                [--weights unit|degree|random] [--spmm-diag 0|1]\n"
            "                [--check-block-order 0|1] [--skip-if-block-km1-ratio <r>]\n"
            "                [--topo-beta <int>] [--topo-node-size <int>]\n"
            "                  (spmm auto-enables topo_beta=min(node_size,4) on >=4 nodes;\n"
            "                   pass --topo-beta 0 to force flat km1)\n"
            "                [--part-out <path>] [--name <tag>] [--cache-dir <dir>]\n"
            "Note: GPU self-checks and determinism suites live in the separate `test_gpu` binary.\n");
      }
      MPI_Finalize();
      return 0;
    } else if (a == "--mtx")
      cfg.mtx = next_s("--mtx");
    else if (a == "--name")
      cfg.name = next_s("--name");
    else if (a == "--part-out")
      cfg.part_out = next_s("--part-out");
    else if (a == "--cache-dir")
      cfg.cache_dir = next_s("--cache-dir");
    else if (a == "--rmat")
      cfg.synth_scale = std::atoi(next_s("--rmat").c_str());
    else if (a == "--avg")
      cfg.synth_avg = std::atoi(next_s("--avg").c_str());
    else if (a == "--k")
      cfg.k = std::atoi(next_s("--k").c_str());
    else if (a == "--eps")
      cfg.eps = std::atof(next_s("--eps").c_str());
    else if (a == "--seed")
      cfg.seed = std::strtoull(next_s("--seed").c_str(), nullptr, 10);
    else if (a == "--fold-at")
      cfg.fold_at = std::atoi(next_s("--fold-at").c_str());
    else if (a == "--stack-stride")
      cfg.stack_stride = std::atof(next_s("--stack-stride").c_str());
    else if (a == "--pfanout")
      cfg.pfanout = (std::atoi(next_s("--pfanout").c_str()) != 0);
    else if (a == "--loc-fm")
      cfg.loc_fm = (std::atoi(next_s("--loc-fm").c_str()) != 0);
    else if (a == "--comm")
      cfg.comm = (std::atoi(next_s("--comm").c_str()) != 0);
    else if (a == "--vcycles")
      cfg.vcycles = std::atoi(next_s("--vcycles").c_str());
    else if (a == "--rec")
      cfg.force_rec = (std::atoi(next_s("--rec").c_str()) != 0);
    else if (a == "--deep-mgp")
      cfg.deep_mgp = (std::atoi(next_s("--deep-mgp").c_str()) != 0);
    else if (a == "--prof")
      cfg.prof = (std::atoi(next_s("--prof").c_str()) != 0);
    else if (a == "--mode") {
      cfg.mode = next_s("--mode");
      if (cfg.mode != "hypergraph" && cfg.mode != "spmm") {
        if (rank == 0) std::fprintf(stderr, "error: --mode must be hypergraph or spmm\n");
        MPI_Finalize();
        return 2;
      }
    } else if (a == "--weights") {
      cfg.weights = next_s("--weights");
      cfg.weights_explicit = true;
      if (cfg.weights != "unit" && cfg.weights != "degree" && cfg.weights != "random") {
        if (rank == 0) {
          std::fprintf(stderr, "error: --weights must be unit, degree, or random\n");
        }
        MPI_Finalize();
        return 2;
      }
    } else if (a == "--spmm-diag") {
      cfg.spmm_diag = (std::atoi(next_s("--spmm-diag").c_str()) != 0);
      cfg.spmm_diag_explicit = true;
    } else if (a == "--check-block-order")
      cfg.check_block_order = (std::atoi(next_s("--check-block-order").c_str()) != 0);
    else if (a == "--skip-if-block-km1-ratio") {
      cfg.skip_if_block_km1_ratio = std::atof(next_s("--skip-if-block-km1-ratio").c_str());
      cfg.skip_ratio_explicit = true;
    } else if (a == "--node-size")
      cfg.node_size = std::atoi(next_s("--node-size").c_str());
    else if (a == "--topo-beta") {
      cfg.topo_beta = std::max(0, std::atoi(next_s("--topo-beta").c_str()));
      cfg.topo_beta_explicit = true;
    } else if (a == "--topo-node-size")
      cfg.topo_node_size = std::max(0, std::atoi(next_s("--topo-node-size").c_str()));
    else if (a == "--rma-counts")
      cfg.rma_counts = std::atoi(next_s("--rma-counts").c_str());
    else if (a == "--two-tier")
      cfg.two_tier = std::atoi(next_s("--two-tier").c_str());
    else if (a == "--host-comm")
      cfg.host_comm = (std::atoi(next_s("--host-comm").c_str()) != 0);
    else {
      if (rank == 0) std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
      MPI_Finalize();
      return 2;
    }
  }
  if (cfg.mode == "spmm") {
    if (!cfg.weights_explicit) cfg.weights = "degree";
    if (!cfg.spmm_diag_explicit) cfg.spmm_diag = true;
    if (!cfg.skip_ratio_explicit) cfg.skip_if_block_km1_ratio = 0.005;
  }

  if (cfg.mtx.empty() && cfg.synth_scale <= 0) {
    if (rank == 0) {
      std::fprintf(stderr, "error: specify --mtx <path> or --rmat <scale> (run test_gpu for self-checks)\n");
    }
    MPI_Finalize();
    return 2;
  }

  const int dev_rc = gpu::bind_and_check_local_cuda_devices(MPI_COMM_WORLD, rank, cfg.host_comm);
  if (dev_rc != 0) {
    MPI_Finalize();
    return dev_rc;
  }

  int rc = 0;
  {
    gpu::DeviceComm dc;
    if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc, cfg.node_size, cfg.rma_counts, cfg.two_tier,
                               cfg.host_comm)) {
      if (rank == 0) std::fprintf(stderr, "[FAIL] init_device_comm\n");
      MPI_Finalize();
      return 1;
    }

    rc = run_bench_mode(dc, cfg, rank, nranks);
  }

  MPI_Finalize();
  return rc;
}

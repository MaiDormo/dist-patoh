#include <mpi.h>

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
#include "gpu/device_vcycle.hpp"
#include "mpi/mpi_dist.hpp"
#include "tests/gpu_self_check.hpp"

namespace {

int get_local_node_rank(int* local_size = nullptr, MPI_Comm* shm_out = nullptr) {
  MPI_Comm shm_comm = MPI_COMM_NULL;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
  int local_rank = 0;
  MPI_Comm_rank(shm_comm, &local_rank);
  if (local_size) MPI_Comm_size(shm_comm, local_size);
  if (shm_out) {
    *shm_out = shm_comm;
  } else {
    MPI_Comm_free(&shm_comm);
  }
  return local_rank;
}

// One rank per GPU is a hard requirement: device_dist_graph.cu binds ranks
// with `local_rank % device_count`.  Comparing device *counts* against the
// number of local ranks would wrongly skip a per-rank `CUDA_VISIBLE_DEVICES`
// layout (each rank then sees count 1).  Instead, bind the device exactly as
// the engine will and require the bound physical devices to be distinct by
// UUID, which covers both layouts and both failure modes (more ranks than
// GPUs, or several ranks pinned to the same GPU).
struct LocalDeviceCheck {
  int skip = 0;
  int fail = 0;
  char detail[256] = {0};
};

LocalDeviceCheck check_local_devices(int local_rank, MPI_Comm shm, bool allow_shared_gpu) {
  LocalDeviceCheck r;
  int dev_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&dev_count);
  int bound = 0;
  if (err == cudaSuccess && dev_count > 0) {
    bound = gpu::gpu_set_device_for_rank(local_rank) ? 1 : 0;
  }

  // A rank that cannot bind must not leave its peers waiting in the UUID
  // exchange below: take one node-wide vote first, then either everyone
  // gathers UUIDs or no one does.
  int all_bound = 0;
  MPI_Allreduce(&bound, &all_bound, 1, MPI_INT, MPI_MIN, shm);
  if (!all_bound) {
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
      r.skip = 1;
      std::snprintf(r.detail, sizeof(r.detail), "no usable CUDA device (%s)",
                    cudaGetErrorString(err));
    } else if (err != cudaSuccess) {
      r.fail = 1;
      std::snprintf(r.detail, sizeof(r.detail), "cudaGetDeviceCount: %s",
                    cudaGetErrorString(err));
    } else if (dev_count <= 0) {
      r.fail = 1;
      std::snprintf(r.detail, sizeof(r.detail), "cudaGetDeviceCount reported no devices");
    } else {
      r.fail = 1;
      std::snprintf(r.detail, sizeof(r.detail), "failed to bind CUDA device");
    }
  } else {
    int dev = 0;
    cudaDeviceProp prop{};
    const int props_ok = (cudaGetDevice(&dev) == cudaSuccess &&
                          cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
                             ? 1
                             : 0;
    int all_props = 0;
    MPI_Allreduce(&props_ok, &all_props, 1, MPI_INT, MPI_MIN, shm);
    if (!all_props) {
      if (!props_ok) {
        r.fail = 1;
        std::snprintf(r.detail, sizeof(r.detail), "cudaGetDeviceProperties failed");
      }
    } else {
      // A CUDA UUID is 16 raw bytes; send it in a fixed-size slot so every
      // rank contributes identically regardless of how many devices it sees.
      static constexpr int kSlot = 16;
      char uuid[kSlot];
      std::memcpy(uuid, prop.uuid.bytes, sizeof(uuid));
      int lsize = 1;
      MPI_Comm_size(shm, &lsize);
      std::vector<char> all((size_t)lsize * kSlot, 0);
      if (MPI_Allgather(uuid, kSlot, MPI_CHAR, all.data(), kSlot, MPI_CHAR, shm) != MPI_SUCCESS) {
        r.fail = 1;
        std::snprintf(r.detail, sizeof(r.detail), "MPI_Allgather of CUDA UUIDs failed");
      } else {
        for (int i = 0; i < lsize && !r.skip; ++i) {
          for (int j = i + 1; j < lsize; ++j) {
            if (!allow_shared_gpu &&
                std::memcmp(&all[(size_t)i * kSlot], &all[(size_t)j * kSlot], kSlot) == 0) {
              r.skip = 1;
              std::snprintf(r.detail, sizeof(r.detail),
                            "%d local MPI rank(s) bind the same CUDA device; use at most one "
                            "rank per GPU",
                            lsize);
              break;
            }
          }
        }
      }
    }
  }

  // Propagate the verdict to every rank in this shared-memory domain so the
  // caller can print one message and the whole job exits consistently.
  int loc[2] = {r.skip, r.fail};
  int all[2] = {0, 0};
  MPI_Allreduce(loc, all, 2, MPI_INT, MPI_MAX, shm);
  r.skip = all[0];
  r.fail = all[1];
  return r;
}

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
        "a2a_pack=%.1f a2a=%lld(known=%lld) ar=%lld agv=%lld bc=%lld mpi_calls=%lld "
        "sent_mb=%.2f recv_mb=%.2f\n",
        who, c.ms_nccl_a2a, c.ms_nccl_other, c.ms_mpi_counts, c.ms_mpi_ctrl, c.ms_a2a_pack,
        (long long)c.a2a_calls, (long long)c.a2a_known_calls, (long long)c.allreduce_calls,
        (long long)c.allgatherv_calls, (long long)c.bcast_calls, (long long)c.mpi_ctrl_calls,
        (double)c.a2a_bytes_sent / (1024.0 * 1024.0),
        (double)c.a2a_bytes_recv / (1024.0 * 1024.0));
  };
  print_cp("r0", cp0);
  if (nranks > 1) print_cp("max", cpm);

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
  int synth_scale = 0;
  int synth_avg = 12;
  int k = 2;
  double eps = 0.05;
  uint64_t seed = 1;
  int fold_at = 512;
  double stack_stride = 1.5;
  bool pfanout = true;
  bool loc_fm = true;
  int lse_mode = -1;
  bool comm = true;
  bool force_rec = false;
  bool deep_mgp = true;
  int vcycles = 12;  // hard cap; a gain under 1% stops the loop earlier
  bool prof = false;
  bool determinism = false;
  int node_size = 0;
  int rma_counts = -1;
  int two_tier = -1;
  bool host_comm = false;
  bool bridge_mpi = false;
};

std::string stem(const std::string& p) {
  auto sl = p.find_last_of('/');
  std::string b = (sl == std::string::npos) ? p : p.substr(sl + 1);
  auto dt = b.find_last_of('.');
  if (dt != std::string::npos) b = b.substr(0, dt);
  return b;
}

int run_bench_mode(const gpu::DeviceComm& dc, const BenchCfg& cfg, int rank, int nranks) {
  auto t_load0 = std::chrono::steady_clock::now();
  DistGraph g;
  int fit = 1;
  std::string tag = cfg.name;
  if (!cfg.mtx.empty()) {
    g = load_and_slice_mtx_parallel(cfg.mtx, rank, nranks, true, 64, MPI_COMM_WORLD,
                                    /*compact_gpu_meta=*/true);
    apply_weights(g, cfg.seed, false);
    if (tag.empty()) tag = stem(cfg.mtx);
  } else {
    g = make_rmat(cfg.synth_scale, cfg.synth_avg, cfg.seed, rank, nranks, true, 64, &fit,
                  MPI_COMM_WORLD, /*compact_gpu_meta=*/true);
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
  double up_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();

  gpu::VCycleParams vp;
  vp.fold_at = cfg.fold_at;
  vp.eps = cfg.eps;
  vp.seed = cfg.seed;
  vp.stack_stride = cfg.stack_stride;
  vp.pfanout = cfg.pfanout;
  vp.use_localized_fm = cfg.loc_fm;
  vp.lse_mode = cfg.lse_mode;
  vp.community_coarsen = cfg.comm;
  vp.force_recursive = cfg.force_rec;
  vp.deep_mgp = cfg.deep_mgp;
  vp.prof = cfg.prof;
  vp.vcycles = cfg.vcycles;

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
  bool vcycle_ok = fill_ks(&ks);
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
        "part_hash=%016llx\n",
        tag.c_str(), nranks, cfg.k, g_n, g_nnets, (long long)pins, load_ms, up_ms, ks.ms_total,
        ks.ms_coarsen, ks.ms_init, ks.ms_refine, ks.coarse_n, (long long)ks.cut, (long long)ks.km1,
        ks.imb, (int)ks.balanced, (double)ks.peak_device_bytes / (1048576.0), ok ? 1 : 0,
        (unsigned long long)part_hash);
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

  bool host_comm = false;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--host-comm") host_comm = (std::atoi(argv[i + 1]) != 0);
  }

  // One rank per GPU is a hard requirement (see check_local_devices).  CTest
  // treats 77 as SKIP, so a host where local ranks cannot bind distinct GPUs
  // does not report a spurious failure for np=3/8.  The decision is taken
  // collectively so every rank exits with the same code.
  int local_size = 1;
  MPI_Comm shm = MPI_COMM_NULL;
  const int local_rank = get_local_node_rank(&local_size, &shm);
  const LocalDeviceCheck dcheck = check_local_devices(local_rank, shm, host_comm);
  int shm_rank = 0;
  MPI_Comm_rank(shm, &shm_rank);
  if (dcheck.skip && shm_rank == 0) {
    std::printf("[SKIP] %s\n", dcheck.detail[0] ? dcheck.detail
                                                : "local ranks cannot bind distinct CUDA devices");
    std::fflush(stdout);
  }
  if (dcheck.fail) {
    std::fprintf(stderr, "[FAIL] rank %d: %s\n", rank,
                 dcheck.detail[0] ? dcheck.detail : "CUDA device setup failed on a peer rank");
  }
  int any_fail = 0, any_skip = 0;
  MPI_Allreduce(&dcheck.fail, &any_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&dcheck.skip, &any_skip, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Comm_free(&shm);
  if (any_fail) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] CUDA device setup failed on at least one rank\n");
    MPI_Finalize();
    return 1;
  }
  if (any_skip) {
    if (rank == 0 && !dcheck.skip) {
      std::printf("[SKIP] at least one node cannot map local MPI ranks to distinct CUDA devices\n");
      std::fflush(stdout);
    }
    MPI_Finalize();
    return 77;
  }

  BenchCfg cfg;
  if (const char* bm = std::getenv("DIST_PATOH_BRIDGE_MPI"); bm && std::atoi(bm) != 0) {
    cfg.bridge_mpi = true;
  }
  bool self_check = false;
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
            "Usage: eval_gpu [--mtx <path> | --rmat <scale>] [--k <parts>] [--eps <tol>] "
            "[--seed <s>]\n"
            "                [--fold-at <n>] [--stack-stride <f>] [--pfanout 0|1] [--comm 0|1]\n"
            "                [--loc-fm 0|1] [--lse off|compare|polish]\n"
            "                [--vcycles <n>] [--rec 0|1] [--deep-mgp 0|1] [--prof 0|1]\n"
            "                [--part-out <path>] [--name <tag>] [--self-check] [--determinism]\n");
      }
      MPI_Finalize();
      return 0;
    } else if (a == "--mtx")
      cfg.mtx = next_s("--mtx");
    else if (a == "--name")
      cfg.name = next_s("--name");
    else if (a == "--part-out")
      cfg.part_out = next_s("--part-out");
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
    else if (a == "--lse") {
      std::string lm = next_s("--lse");
      if (lm == "off" || lm == "0")
        cfg.lse_mode = 0;
      else if (lm == "compare" || lm == "1")
        cfg.lse_mode = 1;
      else if (lm == "polish" || lm == "2")
        cfg.lse_mode = 2;
      else {
        if (rank == 0) std::fprintf(stderr, "error: unknown --lse value '%s'\n", lm.c_str());
        MPI_Finalize();
        return 2;
      }
    } else if (a == "--comm")
      cfg.comm = (std::atoi(next_s("--comm").c_str()) != 0);
    else if (a == "--vcycles")
      cfg.vcycles = std::atoi(next_s("--vcycles").c_str());
    else if (a == "--rec")
      cfg.force_rec = (std::atoi(next_s("--rec").c_str()) != 0);
    else if (a == "--deep-mgp")
      cfg.deep_mgp = (std::atoi(next_s("--deep-mgp").c_str()) != 0);
    else if (a == "--prof")
      cfg.prof = (std::atoi(next_s("--prof").c_str()) != 0);
    else if (a == "--determinism")
      cfg.determinism = true;
    else if (a == "--self-check")
      self_check = true;
    else if (a == "--node-size")
      cfg.node_size = std::atoi(next_s("--node-size").c_str());
    else if (a == "--rma-counts")
      cfg.rma_counts = std::atoi(next_s("--rma-counts").c_str());
    else if (a == "--two-tier")
      cfg.two_tier = std::atoi(next_s("--two-tier").c_str());
    else if (a == "--host-comm")
      cfg.host_comm = (std::atoi(next_s("--host-comm").c_str()) != 0);
    else if (a == "--bridge-mpi")
      cfg.bridge_mpi = (std::atoi(next_s("--bridge-mpi").c_str()) != 0);
    else {
      if (rank == 0) std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
      MPI_Finalize();
      return 2;
    }
  }
  if (self_check && (!cfg.mtx.empty() || cfg.synth_scale > 0)) {
    if (rank == 0) std::fprintf(stderr, "error: --self-check cannot be combined with --mtx/--rmat\n");
    MPI_Finalize();
    return 2;
  }

  int rc = 0;
  {
    gpu::DeviceComm dc;
    if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc, cfg.node_size, cfg.rma_counts, cfg.two_tier,
                               cfg.host_comm, cfg.bridge_mpi)) {
      if (rank == 0) std::fprintf(stderr, "[FAIL] init_device_comm\n");
      MPI_Finalize();
      return 1;
    }

    if (!cfg.mtx.empty() || cfg.synth_scale > 0) {
      rc = run_bench_mode(dc, cfg, rank, nranks);
    } else if (cfg.determinism) {
      rc = run_gpu_determinism_checks(dc, rank, nranks) ? 0 : 1;
    } else {
      rc = run_gpu_self_checks(dc, rank, nranks) ? 0 : 1;
    }
  }

  MPI_Finalize();
  return rc;
}

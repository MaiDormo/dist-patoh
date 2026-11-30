#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "mpi/mpi_dist.hpp"

namespace {

// Find this rank's local index within its physical node (0..gpus_on_node-1)
int get_local_node_rank() {
  MPI_Comm shm_comm = MPI_COMM_NULL;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
  int local_rank = 0;
  MPI_Comm_rank(shm_comm, &local_rank);
  MPI_Comm_free(&shm_comm);
  return local_rank;
}

template <typename T>
bool vec_eq(const std::vector<T>& a, const std::vector<T>& b, const char* field, const char* tag,
            int rank) {
  if (a == b) return true;
  std::fprintf(stderr, "[FAIL] %s rank=%d mismatch in %s (host=%zu vs gpu=%zu)\n", tag, rank, field,
               a.size(), b.size());
  return false;
}

bool graphs_equal(const DistGraph& a, const DistGraph& b, const char* tag, int rank) {
  bool ok = true;
  auto chk = [&](bool cond, const char* what) {
    if (!cond) {
      std::fprintf(stderr, "[FAIL] %s rank=%d scalar mismatch: %s\n", tag, rank, what);
      ok = false;
    }
  };
  chk(a.n == b.n, "n");
  chk(a.n_orig == b.n_orig, "n_orig");
  chk(a.nnets == b.nnets, "nnets");
  chk(a.rank == b.rank, "rank");
  chk(a.nranks == b.nranks, "nranks");
  chk(a.hub_cap == b.hub_cap, "hub_cap");
  chk(a.tau_net == b.tau_net, "tau_net");
  chk(a.unit_net_w == b.unit_net_w, "unit_net_w");

  ok = vec_eq(a.v0, b.v0, "v0", tag, rank) && ok;
  ok = vec_eq(a.vw, b.vw, "vw", tag, rank) && ok;
  ok = vec_eq(a.part, b.part, "part", tag, rank) && ok;
  ok = vec_eq(a.comm_id, b.comm_id, "comm_id", tag, rank) && ok;
  ok = vec_eq(a.net_size_sharded, b.net_size_sharded, "net_size_sharded", tag, rank) && ok;
  ok = vec_eq(a.net_w, b.net_w, "net_w", tag, rank) && ok;
  for (int e = 0; e < a.nnets && ok; ++e) {
    if (a.net_own(e) != b.net_own(e)) {
      std::fprintf(stderr, "[FAIL] %s rank=%d net_own(%d): %d vs %d\n", tag, rank, e, a.net_own(e),
                   b.net_own(e));
      ok = false;
    }
  }
  ok = vec_eq(a.owned_ids, b.owned_ids, "owned_ids", tag, rank) && ok;
  ok = vec_eq(a.owned_ptr, b.owned_ptr, "owned_ptr", tag, rank) && ok;
  ok = vec_eq(a.owned_data, b.owned_data, "owned_data", tag, rank) && ok;
  ok = vec_eq(a.hub_ids, b.hub_ids, "hub_ids", tag, rank) && ok;
  ok = vec_eq(a.hub_pins, b.hub_pins, "hub_pins", tag, rank) && ok;
  ok = vec_eq(a.inc_ptr, b.inc_ptr, "inc_ptr", tag, rank) && ok;
  ok = vec_eq(a.inc_data, b.inc_data, "inc_data", tag, rank) && ok;
  ok = vec_eq(a.g_ptr, b.g_ptr, "g_ptr", tag, rank) && ok;
  ok = vec_eq(a.g0_flat, b.g0_flat, "g0_flat", tag, rank) && ok;
  ok = vec_eq(a.g1_flat, b.g1_flat, "g1_flat", tag, rank) && ok;
  ok = vec_eq(a.owned_sig0, b.owned_sig0, "owned_sig0", tag, rank) && ok;
  ok = vec_eq(a.owned_sig1, b.owned_sig1, "owned_sig1", tag, rank) && ok;
  ok = vec_eq(a.hub_sig0, b.hub_sig0, "hub_sig0", tag, rank) && ok;
  ok = vec_eq(a.hub_sig1, b.hub_sig1, "hub_sig1", tag, rank) && ok;
  return ok;
}

bool test_roundtrip(const DistGraph& g, const char* tag, int rank) {
  int local_ok = 1;
  gpu::DeviceDistGraph dg;
  DistGraph roundtrip;
  if (!gpu::upload_from_host(g, &dg) || !gpu::download_to_host(dg, &roundtrip) ||
      !graphs_equal(g, roundtrip, tag, rank)) {
    local_ok = 0;
  }
  // Check across ALL ranks so a failure on rank 3 never goes unnoticed on rank 0
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("%s %s (n=%d nnets=%d hubs=%zu dev_bytes=%lld)\n", all_ok ? "[PASS]" : "[FAIL]",
                tag, g.n, g.nnets, g.hub_ids.size(), (long long)dg.device_bytes());
  }
  return all_ok != 0;
}

bool test_comm_mode(gpu::CommMode mode, const char* name, int rank, int nranks) {
  gpu::DeviceComm dc;
  if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc, mode)) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] init_device_comm(%s)\n", name);
    return false;
  }
  int local_ok = 1;

  // 1) Skewed alltoallv (includes 0-count destinations and >100K element transfers)
  std::vector<int> sc((size_t)nranks, 0);
  std::vector<int> h_send;
  for (int d = 0; d < nranks; ++d) {
    if (nranks > 1 && ((rank + d) % 3 == 2)) continue;  // test 0-count destination
    int cnt = (d == 0) ? 131072 : (17 * (rank + 1) + 5 * (d + 1));
    sc[(size_t)d] = cnt;
    for (int i = 0; i < cnt; ++i) h_send.push_back(rank * 1000000 + d * 10000 + i);
  }
  gpu::DevBuf<int> d_send, d_recv;
  std::vector<int> rc, h_recv;
  if (!d_send.upload(h_send) || !gpu::device_alltoallv(dc, d_send, sc, d_recv, rc) ||
      !d_recv.download(h_recv)) {
    local_ok = 0;
  } else if ((int)rc.size() != nranks) {
    local_ok = 0;
  } else {
    size_t off = 0;
    for (int s = 0; s < nranks && local_ok; ++s) {
      int exp_cnt = (nranks > 1 && ((s + rank) % 3 == 2))
                        ? 0
                        : ((rank == 0) ? 131072 : (17 * (s + 1) + 5 * (rank + 1)));
      if (rc[(size_t)s] != exp_cnt) {
        local_ok = 0;
        break;
      }
      for (int i = 0; i < exp_cnt; ++i) {
        int exp_val = s * 1000000 + rank * 10000 + i;
        if (h_recv[off + (size_t)i] != exp_val) {
          local_ok = 0;
          break;
        }
      }
      off += (size_t)exp_cnt;
    }
    if (off != h_recv.size()) local_ok = 0;
  }

  // 2) int64_t alltoallv + allreduce_sum + allgatherv
  std::vector<int64_t> h_red(4);
  for (int i = 0; i < 4; ++i) h_red[(size_t)i] = (int64_t)(rank + 1) * (i + 10);
  gpu::DevBuf<int64_t> d_red, d_gsend, d_grecv;
  std::vector<int64_t> h_red_out, h_grecv;
  std::vector<int64_t> h_gsend = {(int64_t)rank * 100 + 1, (int64_t)rank * 100 + 2};
  if (rank == 1) h_gsend.push_back(103);  // variable lengths across ranks
  if (!d_red.upload(h_red) || !gpu::device_allreduce_sum(dc, d_red) || !d_red.download(h_red_out) ||
      !d_gsend.upload(h_gsend) || !gpu::device_allgatherv(dc, d_gsend, d_grecv) ||
      !d_grecv.download(h_grecv)) {
    local_ok = 0;
  } else {
    int64_t rank_sum = (int64_t)nranks * (nranks + 1) / 2;
    for (int i = 0; i < 4; ++i) {
      if (h_red_out.size() != 4 || h_red_out[(size_t)i] != rank_sum * (i + 10)) local_ok = 0;
    }
    std::vector<int64_t> exp_g;
    for (int r = 0; r < nranks; ++r) {
      exp_g.push_back((int64_t)r * 100 + 1);
      exp_g.push_back((int64_t)r * 100 + 2);
      if (r == 1) exp_g.push_back(103);
    }
    if (h_grecv != exp_g) local_ok = 0;
  }

  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("%s comm_%s (mode=%d nccl=%d cuda_mpi=%d)\n", all_ok ? "[PASS]" : "[FAIL]", name,
                (int)dc.active_mode, (int)dc.has_nccl, (int)dc.has_cuda_mpi);
  }
  return all_ok != 0;
}

bool test_all_comm_modes(int rank, int nranks) {
  gpu::DeviceComm probe;
  if (!gpu::init_device_comm(MPI_COMM_WORLD, &probe, gpu::CommMode::Auto)) return false;
  bool has_nccl = probe.has_nccl;
  bool has_cuda_mpi = probe.has_cuda_mpi;
  probe.reset();

  bool ok = test_comm_mode(gpu::CommMode::Auto, "auto", rank, nranks);
  ok = test_comm_mode(gpu::CommMode::HostFallback, "host", rank, nranks) && ok;
  if (has_nccl) ok = test_comm_mode(gpu::CommMode::Nccl, "nccl", rank, nranks) && ok;
  if (has_cuda_mpi) ok = test_comm_mode(gpu::CommMode::CudaMpi, "cuda_mpi", rank, nranks) && ok;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  if (!gpu::gpu_set_device_for_rank(get_local_node_rank())) {
#ifdef DIST_MPI_CUDA
    if (rank == 0) std::fprintf(stderr, "[FAIL] CUDA enabled but no GPU bound\n");
    MPI_Finalize();
    return 1;
#else
    if (rank == 0) std::printf("[SKIP] eval_gpu built without CUDA (USE_CUDA=OFF)\n");
    MPI_Finalize();
    return 0;
#endif
  }

  bool ok = true;
  {
    // Scope all DistGraph / DeviceDistGraph / DeviceComm objects BEFORE MPI_Finalize()
    int fit = 1;
    DistGraph rmat = make_rmat(14, 12, 1, rank, nranks, true, 64, &fit);
    ok = test_roundtrip(rmat, "rmat14_unit", rank) && ok;

    DistGraph hub = make_hub(512, 8, rank, nranks, true, 64);
    apply_weights(hub, 7, true);
    ok = test_roundtrip(hub, "hub512_weighted", rank) && ok;

    rmat.part.resize((size_t)rmat.n);
    for (int v = 0; v < rmat.n; ++v) rmat.part[(size_t)v] = v & 1;
    refresh_ghosts(rmat, 2, true);
    ok = test_roundtrip(rmat, "rmat14_with_ghosts", rank) && ok;

    ok = test_all_comm_modes(rank, nranks) && ok;
  }

  MPI_Finalize();
  return ok ? 0 : 1;
}

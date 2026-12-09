#include <mpi.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "gpu/device_coarsen.hpp"
#include "gpu/device_comm.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_refine.hpp"
#include "gpu/device_refine_fm.hpp"
#include "gpu/device_vcycle.hpp"
#include "mpi/mpi_dist.hpp"
#include "serial/init_partition.hpp"
#include "serial/multilevel.hpp"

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

LocalDeviceCheck check_local_devices(int local_rank, MPI_Comm shm) {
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
            if (std::memcmp(&all[(size_t)i * kSlot], &all[(size_t)j * kSlot], kSlot) == 0) {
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

template <typename T>
bool vec_eq(const std::vector<T>& a, const std::vector<T>& b, const char* field, const char* tag,
            int rank) {
  if (a == b) return true;
  std::fprintf(stderr, "[FAIL] %s rank=%d mismatch in %s (host=%zu vs gpu=%zu)\n", tag, rank, field,
               a.size(), b.size());
  return false;
}

bool graphs_equal(const DistGraph& a, const DistGraph& b, const char* tag, int rank,
                  bool check_owned_order = true) {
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
  chk(a.net_size_sharded.size() == b.net_size_sharded.size(), "net_size_sharded.size");
  for (int e = 0; e < a.nnets && ok; ++e) {
    uint32_t pa = a.net_size_sharded[(size_t)e], pb = b.net_size_sharded[(size_t)e];
    uint32_t sza = pa & 0x7fffffffu, szb = pb & 0x7fffffffu;
    bool dead_both = (sza <= 1u && szb <= 1u && (pa & 0x80000000u) == 0u && (pb & 0x80000000u) == 0u);
    if (dead_both) continue;
    if (pa != pb) {
      std::fprintf(stderr, "[FAIL] %s rank=%d net_size_sharded(%d): %u vs %u\n", tag, rank, e, pa,
                   pb);
      ok = false;
    } else if (!a.unit_net_w && a.net_wt(e) != b.net_wt(e)) {
      std::fprintf(stderr, "[FAIL] %s rank=%d net_wt(%d): %d vs %d\n", tag, rank, e, a.net_wt(e),
                   b.net_wt(e));
      ok = false;
    } else if (a.net_own(e) != b.net_own(e)) {
      std::fprintf(stderr, "[FAIL] %s rank=%d net_own(%d): %d vs %d\n", tag, rank, e, a.net_own(e),
                   b.net_own(e));
      ok = false;
    }
  }
  if (check_owned_order) {
    ok = vec_eq(a.owned_ids, b.owned_ids, "owned_ids", tag, rank) && ok;
    ok = vec_eq(a.owned_ptr, b.owned_ptr, "owned_ptr", tag, rank) && ok;
    ok = vec_eq(a.owned_data, b.owned_data, "owned_data", tag, rank) && ok;
  } else {
    auto to_map = [](const DistGraph& g) {
      std::map<int, std::vector<int>> m;
      for (size_t i = 0; i < g.owned_ids.size(); ++i) {
        auto sp = g.owned_span((int)i);
        m[g.owned_ids[i]].assign(sp.begin(), sp.end());
      }
      return m;
    };
    if (to_map(a) != to_map(b)) {
      std::fprintf(stderr, "[FAIL] %s rank=%d owned map mismatch\n", tag, rank);
      ok = false;
    }
  }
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

// The synthetic builders allocate unit net weights.  Give them small
// non-unit weights so the weighted cut/km1 and coarsening paths are exercised
// end to end (roundtrip, remap, and partition quality).
void apply_net_weights(DistGraph& g, uint64_t seed, int max_w = 5) {
  if (g.nnets <= 0 || g.net_dir.active) return;
  if (g.net_w.size() != (size_t)g.nnets) g.net_w.assign((size_t)g.nnets, 1);
  for (int e = 0; e < g.nnets; ++e) {
    uint64_t x = (uint64_t)(uint32_t)e * 0x9e3779b97f4a7c15ull ^ seed;
    g.net_w[(size_t)e] = 1 + (int)((x >> 33) % (uint64_t)std::max(1, max_w));
  }
  g.unit_net_w = false;
}

bool test_roundtrip(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag, int rank) {
  int local_ok = 1;
  gpu::DeviceDistGraph dg;
  DistGraph roundtrip;
  if (!gpu::upload_from_host(g, &dg) || !gpu::download_to_host(dg, &roundtrip, &dc) ||
      !graphs_equal(g, roundtrip, tag, rank)) {
    local_ok = 0;
  }
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("%s %s (n=%d nnets=%d hubs=%zu dev_bytes=%lld)\n", all_ok ? "[PASS]" : "[FAIL]",
                tag, g.n, g.nnets, g.hub_ids.size(), (long long)dg.device_bytes());
  }
  return all_ok != 0;
}

bool test_device_comm(const gpu::DeviceComm& dc, int rank, int nranks) {
  int local_ok = 1;

  std::vector<int> sc((size_t)nranks, 0);
  std::vector<int> h_send;
  for (int d = 0; d < nranks; ++d) {
    if (nranks > 1 && ((rank + d) % 3 == 2)) continue;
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

  std::vector<int64_t> h_red(4);
  for (int i = 0; i < 4; ++i) h_red[(size_t)i] = (int64_t)(rank + 1) * (i + 10);
  gpu::DevBuf<int64_t> d_red, d_gsend, d_grecv;
  std::vector<int64_t> h_red_out, h_grecv;
  std::vector<int64_t> h_gsend = {(int64_t)rank * 100 + 1, (int64_t)rank * 100 + 2};
  if (rank == 1) h_gsend.push_back(103);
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
    std::printf("%s comm_nccl (ranks=%d nccl=%d)\n", all_ok ? "[PASS]" : "[FAIL]", nranks,
                dc.nccl_comm ? 1 : 0);
  }
  return all_ok != 0;
}

bool test_device_comm_scalable(const gpu::DeviceComm& flat_dc, const DistGraph& rmat, int rank,
                               int nranks) {
  auto verify_pattern = [&](const gpu::DeviceComm& test_dc, int pattern_id) -> bool {
    // 1. int32 exchange (tests sparse, dense, self-only, and zero-sender rank cases)
    std::vector<int64_t> sc64((size_t)nranks, 0);
    std::vector<int> h_send32;
    std::vector<int64_t> h_send64;
    for (int d = 0; d < nranks; ++d) {
      int64_t cnt = 0;
      if (pattern_id == 0) {
        // Sparse + large block + zero holes
        if (!(nranks > 1 && ((rank + d) % 3 == 2))) {
          cnt = (d == 0) ? 4096 : (23 * (rank + 1) + 7 * (d + 1));
        }
      } else if (pattern_id == 1) {
        // Rank 1 sends nothing at all; others send mostly cross-node
        if (rank != 1 && ((rank ^ d) & 1)) cnt = 13 * (rank + 2) + 5 * (d + 1);
      } else if (pattern_id == 2) {
        // Self-only + single sparse peer
        if (d == rank || (nranks > 1 && d == (rank + nranks - 1) % nranks)) {
          cnt = 11 * (rank + 1) + 3 * (d + 1);
        }
      } else if (pattern_id == 3) {
        // One-way hub-sink: every rank sends ONLY to rank 0 (exercises total_mid>0, total_recv==0)
        if (d == 0) cnt = 37 * (rank + 1);
      } else {
        // All-zero exchange across every rank
        cnt = 0;
      }
      sc64[(size_t)d] = cnt;
      for (int64_t i = 0; i < cnt; ++i) {
        h_send32.push_back((int)(rank * 1000000 + d * 10000 + i));
        h_send64.push_back((int64_t)rank * 1000000000LL + (int64_t)d * 1000000LL + i);
      }
    }

    gpu::DevBuf<int> d_s32, d_r32_ref, d_r32_got;
    gpu::DevBuf<int64_t> d_s64, d_r64_ref, d_r64_got;
    std::vector<int64_t> rc32_ref, rc32_got, rc64_ref, rc64_got;
    std::vector<int> h_r32_ref, h_r32_got;
    std::vector<int64_t> h_r64_ref, h_r64_got;
    if (!d_s32.upload(h_send32) || !d_s64.upload(h_send64)) return false;
    if (!gpu::device_alltoallv(flat_dc, d_s32, sc64, d_r32_ref, rc32_ref) ||
        !gpu::device_alltoallv(test_dc, d_s32, sc64, d_r32_got, rc32_got) ||
        !d_r32_ref.download(h_r32_ref) || !d_r32_got.download(h_r32_got)) {
      return false;
    }
    if (!gpu::device_alltoallv(flat_dc, d_s64, sc64, d_r64_ref, rc64_ref) ||
        !gpu::device_alltoallv(test_dc, d_s64, sc64, d_r64_got, rc64_got) ||
        !d_r64_ref.download(h_r64_ref) || !d_r64_got.download(h_r64_got)) {
      return false;
    }
    return (rc32_ref == rc32_got) && (h_r32_ref == h_r32_got) && (rc64_ref == rc64_got) &&
           (h_r64_ref == h_r64_got);
  };

  int local_ok = 1;
  // A. Flat communicator with forced RMA count window
  {
    gpu::DeviceComm dc_rma;
    if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc_rma, /*forced_node_size=*/0,
                               /*rma_counts_mode=*/1, /*two_tier_mode=*/0)) {
      local_ok = 0;
    } else {
      for (int pat = 0; pat < 5 && local_ok; ++pat) {
        if (!verify_pattern(dc_rma, pat)) local_ok = 0;
      }
    }
  }

  // B. Simulated homogeneous multi-node (node_size=2) two-tier + RMA parity (when nranks >= 4 even)
  int tested_2tier = 0;
  if (nranks >= 4 && (nranks % 2 == 0)) {
    tested_2tier = 1;
    // Build a deterministic cluster map on rmat14 for exact remap+dedup comparison
    std::vector<int> cid((size_t)rmat.n);
    int n_new = (rmat.n + 3) / 4;
    for (int v = 0; v < rmat.n; ++v) cid[(size_t)v] = v / 4;
    std::vector<int> v0_new((size_t)nranks + 1, 0);
    for (int r = 0; r < nranks; ++r) v0_new[(size_t)r + 1] = (int)(((int64_t)(r + 1) * n_new) / nranks);
    std::vector<int> vw_new((size_t)n_new, 0);
    for (int v = 0; v < rmat.n; ++v) vw_new[(size_t)cid[(size_t)v]] += rmat.vw[(size_t)v];

    int r_vlo = rmat.v0[(size_t)rank], r_vhi = rmat.v0[(size_t)rank + 1];
    int n_vlo = v0_new[(size_t)rank], n_vhi = v0_new[(size_t)rank + 1];
    std::vector<int> cid_loc(cid.begin() + r_vlo, cid.begin() + r_vhi);
    std::vector<int> vw_new_loc(vw_new.begin() + n_vlo, vw_new.begin() + n_vhi);

    DistGraph h_ref_remap;
    {
      gpu::DeviceDistGraph dg_in, dg_ref;
      gpu::DevBuf<int> d_cid, d_v0n, d_vwn;
      if (!gpu::upload_from_host(rmat, &dg_in) || !d_cid.upload(cid_loc) || !d_v0n.upload(v0_new) ||
          !d_vwn.upload(vw_new_loc) ||
          !gpu::device_remap_graph(flat_dc, dg_in, d_cid, n_new, d_v0n, d_vwn, true, true,
                                   &dg_ref) ||
          !gpu::device_dedup_compact_nets(flat_dc, &dg_ref, true) ||
          !gpu::download_to_host(dg_ref, &h_ref_remap, &flat_dc)) {
        local_ok = 0;
      }
    }

    for (int rma_m = 0; rma_m <= 1 && local_ok; ++rma_m) {
      gpu::DeviceComm dc_2t;
      if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc_2t, /*forced_node_size=*/2,
                                 /*rma_counts_mode=*/rma_m, /*two_tier_mode=*/1)) {
        local_ok = 0;
        break;
      }
      if (!dc_2t.homogeneous_nodes || dc_2t.node_size != 2 || dc_2t.num_nodes != nranks / 2 ||
          !dc_2t.node_nccl || !dc_2t.bridge_nccl) {
        local_ok = 0;
        break;
      }
      for (int pat = 0; pat < 5 && local_ok; ++pat) {
        if (!verify_pattern(dc_2t, pat)) local_ok = 0;
      }

      // C1. Exact bit-for-bit remap + dedup graph parity using dc_2t
      if (local_ok) {
        gpu::DeviceDistGraph dg_in, dg_2t;
        gpu::DevBuf<int> d_cid, d_v0n, d_vwn;
        DistGraph h_2t_remap;
        if (!gpu::upload_from_host(rmat, &dg_in) || !d_cid.upload(cid_loc) ||
            !d_v0n.upload(v0_new) || !d_vwn.upload(vw_new_loc) ||
            !gpu::device_remap_graph(dc_2t, dg_in, d_cid, n_new, d_v0n, d_vwn, true, true,
                                     &dg_2t) ||
            !gpu::device_dedup_compact_nets(dc_2t, &dg_2t, true) ||
            !gpu::download_to_host(dg_2t, &h_2t_remap, &dc_2t) ||
            !graphs_equal(h_ref_remap, h_2t_remap, "comm_2tier_remap_dedup", rank, true)) {
          local_ok = 0;
        }
      }

      // C2. End-to-end k=4 V-cycle balance & exact connectivity under dc_2t + RMA
      if (local_ok && rma_m == 1) {
        gpu::DeviceDistGraph dg_2t;
        DistGraph g_out;
        gpu::VCycleParams vp;
        vp.fold_at = 256;
        vp.eps = 0.05;
        vp.seed = 42;
        gpu::KWayStats ks_2t{};
        if (!gpu::upload_from_host(rmat, &dg_2t) ||
            !gpu::device_partition_kway(dc_2t, &dg_2t, 4, vp, &ks_2t) ||
            !gpu::download_to_host(dg_2t, &g_out, &dc_2t) || !ks_2t.balanced ||
            (int)g_out.part.size() != rmat.n || distributed_connectivity(g_out, 4) != ks_2t.km1) {
          local_ok = 0;
        }
      }
    }
  }

  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("%s comm_scalable_rma_2tier (ranks=%d two_tier_tested=%d)\n",
                all_ok ? "[PASS]" : "[FAIL]", nranks, tested_2tier);
  }
  return all_ok != 0;
}

bool test_vertex_halo(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag) {
  gpu::DeviceDistGraph dg;
  int ok = 1;
  int v_lo = g.v0[(size_t)g.rank];
  int v_hi = g.v0[(size_t)g.rank + 1];
  int loc = std::max(0, v_hi - v_lo);

  if (!gpu::upload_from_host(g, &dg) || !gpu::device_ensure_net_plans(dc, &dg)) {
    ok = 0;
  } else {
    // 1. Verify strictly rank-local vertex array sizes (zero [n] allocations!)
    if ((int)dg.vw.len != loc || dg.loc != loc || !dg.vtx_halo.ready) ok = 0;

    // 2. Verify halo_pull (int, int64_t) bit-exactness across all ghosts
    std::vector<int> h_loc_i((size_t)loc);
    std::vector<int64_t> h_loc_64((size_t)loc);
    for (int li = 0; li < loc; ++li) {
      int gv = v_lo + li;
      h_loc_i[(size_t)li] = gv * 3 - 7;
      h_loc_64[(size_t)li] = (int64_t)gv * 1000003LL + 42LL;
    }
    gpu::DevBuf<int> d_loc_i(dc), d_ext_i(dc);
    gpu::DevBuf<int64_t> d_loc_64(dc), d_ext_64(dc);
    std::vector<int> h_ghost_gid, h_ext_i;
    std::vector<int64_t> h_ext_64;
    if (!d_loc_i.upload(h_loc_i) || !d_loc_64.upload(h_loc_64) ||
        !gpu::device_halo_pull(dc, dg.vtx_halo, d_loc_i, &d_ext_i) ||
        !gpu::device_halo_pull(dc, dg.vtx_halo, d_loc_64, &d_ext_64) ||
        !dg.vtx_halo.ghost_gid.download(h_ghost_gid) || !d_ext_i.download(h_ext_i) ||
        !d_ext_64.download(h_ext_64)) {
      ok = 0;
    } else {
      int ng = dg.vtx_halo.n_ghost;
      if ((int)h_ghost_gid.size() != ng || (int)h_ext_i.size() != loc + ng ||
          (int)h_ext_64.size() != loc + ng) {
        ok = 0;
      }
      for (int li = 0; li < loc && ok; ++li) {
        if (h_ext_i[(size_t)li] != h_loc_i[(size_t)li] ||
            h_ext_64[(size_t)li] != h_loc_64[(size_t)li]) {
          ok = 0;
        }
      }
      for (int gi = 0; gi < ng && ok; ++gi) {
        int gv = h_ghost_gid[(size_t)gi];
        if (gi > 0 && gv <= h_ghost_gid[(size_t)gi - 1]) ok = 0;  // strictly sorted
        if (gv >= v_lo && gv < v_hi) ok = 0;                      // strictly remote
        if (h_ext_i[(size_t)(loc + gi)] != gv * 3 - 7 ||
            h_ext_64[(size_t)(loc + gi)] != ((int64_t)gv * 1000003LL + 42LL)) {
          ok = 0;
        }
      }

      // 3. Verify halo_push_or bit-exact OR-reduction parity across all peers
      std::vector<uint32_t> h_flags_ext((size_t)(loc + ng), 0u);
      uint32_t my_bit = 1u << (dc.rank & 31);
      for (int li = 0; li < loc; ++li) {
        if (((v_lo + li) % 5) == 0) h_flags_ext[(size_t)li] = my_bit;
      }
      for (int gi = 0; gi < ng; ++gi) {
        if ((h_ghost_gid[(size_t)gi] % 3) == 0) h_flags_ext[(size_t)(loc + gi)] = my_bit;
      }
      gpu::DevBuf<uint32_t> d_flags_ext(dc), d_flags_loc(dc);
      std::vector<uint32_t> h_flags_loc;
      if (!d_flags_ext.upload(h_flags_ext) ||
          !gpu::device_halo_push_or(dc, dg.vtx_halo, d_flags_ext, &d_flags_loc) ||
          !d_flags_loc.download(h_flags_loc) || (int)h_flags_loc.size() != loc) {
        ok = 0;
      } else {
        // Compute reference global OR on host for verification
        std::vector<uint32_t> ref_or((size_t)g.n, 0u);
        for (int li = 0; li < loc; ++li) ref_or[(size_t)(v_lo + li)] |= h_flags_ext[(size_t)li];
        for (int gi = 0; gi < ng; ++gi) {
          ref_or[(size_t)h_ghost_gid[(size_t)gi]] |= h_flags_ext[(size_t)(loc + gi)];
        }
        if (dc.nranks > 1) {
          MPI_Allreduce(MPI_IN_PLACE, ref_or.data(), g.n, MPI_UINT32_T, MPI_BOR, dc.comm);
        }
        for (int li = 0; li < loc && ok; ++li) {
          if (h_flags_loc[(size_t)li] != ref_or[(size_t)(v_lo + li)]) ok = 0;
        }
      }
    }

    // 4. Verify device_gather_by_gid / i64 with duplicates, sentinels, and empty-rank v0 edge case
    std::vector<int> h_q;
    int n_q = (dc.rank == 0 && dc.nranks > 2) ? 0 : std::min(g.n, 257);
    h_q.resize((size_t)n_q);
    for (int i = 0; i < n_q; ++i) {
      if (i % 19 == 0)
        h_q[(size_t)i] = -1;
      else if (i % 23 == 0)
        h_q[(size_t)i] = g.n + 3;
      else
        h_q[(size_t)i] = (int)(((uint64_t)(i + 1) * 1000003ULL + (uint64_t)dc.rank * 97ULL) %
                               (uint64_t)g.n);
    }
    gpu::DevBuf<int> d_q(dc), d_out_i(dc);
    gpu::DevBuf<int64_t> d_out_64(dc);
    std::vector<int> h_out_i;
    std::vector<int64_t> h_out_64;
    if (!d_q.upload(h_q) || !d_out_i.ensure((size_t)n_q) || !d_out_64.ensure((size_t)n_q) ||
        !gpu::device_gather_by_gid(dc, g.n, v_lo, v_hi, loc, dg.v0, d_loc_i, d_q.ptr, n_q, -999,
                                   d_out_i.ptr) ||
        !gpu::device_gather_by_gid_i64(dc, g.n, v_lo, v_hi, loc, dg.v0, d_loc_64, d_q.ptr, n_q,
                                       -777LL, d_out_64.ptr) ||
        !d_out_i.download(h_out_i) || !d_out_64.download(h_out_64)) {
      ok = 0;
    } else {
      for (int i = 0; i < n_q && ok; ++i) {
        int q = h_q[(size_t)i];
        int exp_i = (q >= 0 && q < g.n) ? (q * 3 - 7) : -999;
        int64_t exp_64 = (q >= 0 && q < g.n) ? ((int64_t)q * 1000003LL + 42LL) : -777LL;
        if (h_out_i[(size_t)i] != exp_i || h_out_64[(size_t)i] != exp_64) ok = 0;
      }
    }

    // 5. Empty-rank target v0 edge case (e.g., deep_mgp right-branch v0 = {0, 0, ..., n/2, n})
    int m_sub = 64;
    std::vector<int> v0_skew((size_t)dc.nranks + 1, 0);
    int r_half = dc.nranks / 2;
    for (int r = 0; r <= dc.nranks; ++r) {
      if (r <= r_half)
        v0_skew[(size_t)r] = 0;
      else
        v0_skew[(size_t)r] = (int)(((int64_t)(r - r_half) * m_sub) / std::max(1, dc.nranks - r_half));
    }
    int slo = v0_skew[(size_t)dc.rank], shi = v0_skew[(size_t)dc.rank + 1];
    int sloc = std::max(0, shi - slo);
    std::vector<int> h_sv((size_t)sloc), h_sq(m_sub);
    for (int i = 0; i < sloc; ++i) h_sv[(size_t)i] = (slo + i) * 11 + 5;
    for (int i = 0; i < m_sub; ++i) h_sq[(size_t)i] = (i * 7 + dc.rank) % m_sub;
    gpu::DevBuf<int> d_v0s(dc), d_sv(dc), d_sq(dc), d_so(dc);
    std::vector<int> h_so;
    if (!d_v0s.upload(v0_skew) || !d_sv.upload(h_sv) || !d_sq.upload(h_sq) ||
        !d_so.ensure((size_t)m_sub) ||
        !gpu::device_gather_by_gid(dc, m_sub, slo, shi, sloc, d_v0s, d_sv, d_sq.ptr, m_sub, -1,
                                   d_so.ptr) ||
        !d_so.download(h_so)) {
      ok = 0;
    } else {
      for (int i = 0; i < m_sub && ok; ++i) {
        if (h_so[(size_t)i] != h_sq[(size_t)i] * 11 + 5) ok = 0;
      }
    }

    // 6. Verify device_gather_sorted_unique / i64 on sorted unique remote ghost GIDs
    int ng = dg.vtx_halo.n_ghost;
    gpu::DevBuf<int> d_su_i(dc);
    gpu::DevBuf<int64_t> d_su_64(dc);
    std::vector<int> h_su_i;
    std::vector<int64_t> h_su_64;
    if (!d_su_i.ensure((size_t)ng) || !d_su_64.ensure((size_t)ng) ||
        !gpu::device_gather_sorted_unique(dc, g.n, v_lo, v_hi, loc, dg.v0, d_loc_i,
                                          dg.vtx_halo.ghost_gid.ptr, ng, -999, d_su_i.ptr) ||
        !gpu::device_gather_sorted_unique_i64(dc, g.n, v_lo, v_hi, loc, dg.v0, d_loc_64,
                                              dg.vtx_halo.ghost_gid.ptr, ng, -777LL, d_su_64.ptr) ||
        !d_su_i.download(h_su_i) || !d_su_64.download(h_su_64) ||
        (int)h_su_i.size() != ng || (int)h_su_64.size() != ng) {
      ok = 0;
    } else {
      for (int gi = 0; gi < ng && ok; ++gi) {
        int gv = h_ghost_gid[(size_t)gi];
        if (h_su_i[(size_t)gi] != gv * 3 - 7 ||
            h_su_64[(size_t)gi] != ((int64_t)gv * 1000003LL + 42LL)) {
          ok = 0;
        }
      }
    }
  }

  int all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, dc.comm);
  if (g.rank == 0) {
    std::printf("%s vertex_halo_%s (loc=%d ghosts=%d)\n", all_ok ? "[PASS]" : "[FAIL]", tag, loc,
                dg.vtx_halo.n_ghost);
  }
  return all_ok != 0;
}

bool test_build_incidence_parity(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag) {
  DistGraph cpu_g = g;
  rebuild_incidence_from_nets(cpu_g);

  gpu::DeviceDistGraph dg;
  DistGraph gpu_g;
  int local_ok = 1;
  if (!gpu::upload_from_host(g, &dg)) {
    local_ok = 0;
  } else {
    dg.inc_ptr.reset();
    dg.inc_data.reset();
    if (!gpu::device_build_incidence(dc, &dg) || !gpu::download_to_host(dg, &gpu_g, &dc) ||
        !vec_eq(cpu_g.inc_ptr, gpu_g.inc_ptr, "inc_ptr", tag, g.rank) ||
        !vec_eq(cpu_g.inc_data, gpu_g.inc_data, "inc_data", tag, g.rank)) {
      local_ok = 0;
    }
  }
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s build_inc_%s (loc=%d inc_len=%zu)\n", all_ok ? "[PASS]" : "[FAIL]", tag, dg.loc,
                gpu_g.inc_data.size());
  }
  return all_ok != 0;
}

void make_coarse_map(const DistGraph& g, int divisor, std::vector<int>& map, int& n_new,
                     std::vector<int>& v0_new, std::vector<int>& vw_new) {
  n_new = std::max(2, g.n / divisor);
  map.resize((size_t)g.n);
  vw_new.assign((size_t)n_new, 0);
  for (int v = 0; v < g.n; ++v) {
    int c = (int)(((uint64_t)(uint32_t)v * 2654435761ULL >> 16) % (uint64_t)n_new);
    if (v % 7 == 0) c = (v / divisor) % n_new;
    map[(size_t)v] = c;
    int w = (v < (int)g.vw.size()) ? g.vw[(size_t)v] : 1;
    vw_new[(size_t)c] += w;
  }
  v0_new = block_starts(n_new, g.nranks);
}

using OwnedMultiset = std::map<std::vector<int>, int64_t>;

OwnedMultiset collect_owned_multiset(const DistGraph& g) {
  OwnedMultiset out;
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    auto sp = g.owned_span((int)i);
    std::vector<int> pins(sp.begin(), sp.end());
    out[pins] = std::min<int64_t>(1000000000LL, out[pins] + g.net_wt(g.owned_ids[i]));
  }
  return out;
}

// Gather global sharded-hub net multiset (sorted unique pins -> summed weight) across all ranks.
OwnedMultiset collect_global_hub_multiset(const DistGraph& g, MPI_Comm comm) {
  std::vector<int> sbuf;
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    int w = g.net_wt(e);
    for (int v : g.hub_pins[i]) {
      sbuf.push_back(e);
      sbuf.push_back(w);
      sbuf.push_back(v);
    }
  }
  int nr = 1;
  MPI_Comm_size(comm, &nr);
  int loc_sz = (int)sbuf.size();
  std::vector<int> rcnt((size_t)nr, 0), rdisp((size_t)nr, 0);
  MPI_Allgather(&loc_sz, 1, MPI_INT, rcnt.data(), 1, MPI_INT, comm);
  int tot = 0;
  for (int r = 0; r < nr; ++r) {
    rdisp[(size_t)r] = tot;
    tot += rcnt[(size_t)r];
  }
  std::vector<int> rbuf((size_t)tot);
  MPI_Allgatherv(sbuf.data(), loc_sz, MPI_INT, rbuf.data(), rcnt.data(), rdisp.data(), MPI_INT,
                 comm);
  std::map<int, std::pair<int, std::vector<int>>> by_id;
  for (int i = 0; i < tot; i += 3) {
    auto& entry = by_id[rbuf[(size_t)i]];
    entry.first = rbuf[(size_t)i + 1];
    entry.second.push_back(rbuf[(size_t)i + 2]);
  }
  OwnedMultiset out;
  for (auto& kv : by_id) {
    auto& pins = kv.second.second;
    std::sort(pins.begin(), pins.end());
    pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
    out[pins] = std::min<int64_t>(1000000000LL, out[pins] + kv.second.first);
  }
  return out;
}

bool check_hub_pins_strictly_local(const DistGraph& g) {
  int v_lo = g.v0[(size_t)g.rank];
  int v_hi = g.v0[(size_t)g.rank + 1];
  for (const auto& hp : g.hub_pins) {
    for (int v : hp) {
      if (v < v_lo || v >= v_hi) return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Host-side oracles.  The GPU tests below must not only be self-consistent:
// they also have to produce a partition whose quality is in the same league
// as the serial reference implementation.  Everything here works on a
// gathered copy, so the GPU-side data path is still the one under test.
// ---------------------------------------------------------------------------

struct GatheredGraph {
  int n = 0;
  int nnets = 0;
  std::vector<int> v0;
  std::vector<int> vw;
  std::vector<int> net_w;
  std::vector<std::vector<int>> pins;
};

bool gather_ints_root(MPI_Comm comm, const std::vector<int>& local, int root,
                      std::vector<int>* out) {
  int nr = 1, rk = 0;
  MPI_Comm_size(comm, &nr);
  MPI_Comm_rank(comm, &rk);
  const int loc = (int)local.size();
  long long loc64 = loc, total64 = 0;
  if (MPI_Allreduce(&loc64, &total64, 1, MPI_LONG_LONG, MPI_SUM, comm) != MPI_SUCCESS) {
    return false;
  }
  // All ranks see the same overflow decision, so no rank can skip the
  // following collectives and deadlock the others.
  if (total64 > (long long)std::numeric_limits<int>::max()) return false;
  std::vector<int> cnt((size_t)nr, 0), disp((size_t)nr, 0);
  if (MPI_Gather(&loc, 1, MPI_INT, cnt.data(), 1, MPI_INT, root, comm) != MPI_SUCCESS) {
    return false;
  }
  if (rk == root) {
    long long off = 0;
    for (int r = 0; r < nr; ++r) {
      disp[(size_t)r] = (int)off;
      off += cnt[(size_t)r];
    }
    out->assign((size_t)total64, 0);
  }
  const int* send = local.empty() ? nullptr : local.data();
  int* recv = (rk == root && total64 > 0) ? out->data() : nullptr;
  return MPI_Gatherv(send, loc, MPI_INT, recv, cnt.data(), disp.data(), MPI_INT, root, comm) ==
         MPI_SUCCESS;
}

// DistGraph keeps vw either as a rank-local slice or as the global vector
// depending on the loader.  Both are valid; normalize to the local slice.
bool local_vertex_weights(const DistGraph& g, std::vector<int>* local) {
  const int v_lo = g.v0[(size_t)g.rank];
  const int v_hi = g.v0[(size_t)g.rank + 1];
  const int loc = std::max(0, v_hi - v_lo);
  if (g.vw.empty()) {
    local->assign((size_t)loc, 1);
  } else if ((int)g.vw.size() == loc) {
    *local = g.vw;
  } else if ((int)g.vw.size() == g.n && v_lo >= 0 && v_hi <= g.n) {
    local->assign(g.vw.begin() + v_lo, g.vw.begin() + v_hi);
  } else {
    return false;
  }
  for (int w : *local) {
    if (w <= 0) return false;
  }
  return true;
}

// Gather one distributed graph into CSR form on `root`.  Small owned nets are
// present in full on their owner; sharded hub nets are the union of every
// rank's local pins.  A (net, weight, pin) triple therefore reconstructs the
// global graph exactly once after the per-net union below.
bool gather_graph_root(const DistGraph& g, int root, GatheredGraph* out, std::string* why) {
  int rk = 0;
  MPI_Comm_rank(g.comm, &rk);
  int local_ok = 1;
  if (g.rank < 0 || g.rank + 1 >= (int)g.v0.size() || g.n < 0 || g.nnets < 0) local_ok = 0;
  if (local_ok && g.hub_pins.size() != g.hub_ids.size()) local_ok = 0;
  if (local_ok && !g.owned_ids.empty() &&
      g.owned_ptr.size() != g.owned_ids.size() + 1) {
    local_ok = 0;
  }
  if (local_ok && !g.unit_net_w && !g.net_dir.active &&
      (int)g.net_w.size() < g.nnets) {
    local_ok = 0;
  }

  std::vector<int> loc_vw;
  if (local_ok && !local_vertex_weights(g, &loc_vw)) local_ok = 0;

  std::vector<int> payload;
  if (local_ok) {
    size_t npins = g.owned_data.size();
    for (const auto& hp : g.hub_pins) npins += hp.size();
    if (npins > (size_t)std::numeric_limits<int>::max() / 3u) local_ok = 0;
    if (local_ok) payload.reserve(npins * 3u);
  }
  if (local_ok) {
    auto add_net = [&](int e, const int* pins, size_t len) {
      if (e < 0 || e >= g.nnets) {
        local_ok = 0;
        return;
      }
      const int w = g.net_wt(e);
      if (w <= 0) {
        local_ok = 0;
        return;
      }
      for (size_t j = 0; j < len; ++j) {
        const int v = pins[j];
        if (v < 0 || v >= g.n) {
          local_ok = 0;
          return;
        }
        payload.push_back(e);
        payload.push_back(w);
        payload.push_back(v);
      }
    };
    for (size_t i = 0; i < g.owned_ids.size() && local_ok; ++i) {
      auto sp = g.owned_span((int)i);
      add_net(g.owned_ids[i], sp.data(), sp.size());
    }
    for (size_t i = 0; i < g.hub_ids.size() && local_ok; ++i) {
      const auto& hp = g.hub_pins[i];
      add_net(g.hub_ids[i], hp.data(), hp.size());
    }
  }

  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, g.comm);
  if (!all_ok) {
    if (rk == root && why) *why = "rank-local graph arrays are inconsistent";
    return false;
  }

  std::vector<int> all_vw, all_payload;
  if (!gather_ints_root(g.comm, loc_vw, root, &all_vw) ||
      !gather_ints_root(g.comm, payload, root, &all_payload)) {
    if (rk == root && why) *why = "MPI_Gatherv failed";
    return false;
  }
  if (rk != root) return true;

  if ((int)all_vw.size() != g.n) {
    if (why) *why = "vertex-weight gather has the wrong length";
    return false;
  }
  if (all_payload.size() % 3u != 0u) {
    if (why) *why = "net payload is not a multiple of three";
    return false;
  }

  out->n = g.n;
  out->nnets = g.nnets;
  out->v0 = g.v0;
  out->vw = std::move(all_vw);
  out->pins.assign((size_t)g.nnets, {});
  out->net_w.assign((size_t)g.nnets, 1);
  std::vector<char> have_w((size_t)g.nnets, 0);
  for (size_t i = 0; i + 2 < all_payload.size(); i += 3) {
    const int e = all_payload[i];
    const int w = all_payload[i + 1];
    const int v = all_payload[i + 2];
    if (e < 0 || e >= g.nnets || v < 0 || v >= g.n || w <= 0) {
      if (why) *why = "gathered pin tuple is out of range";
      return false;
    }
    if (!have_w[(size_t)e]) {
      out->net_w[(size_t)e] = w;
      have_w[(size_t)e] = 1;
    } else if (out->net_w[(size_t)e] != w) {
      if (why) *why = "ranks disagree on a net weight";
      return false;
    }
    out->pins[(size_t)e].push_back(v);
  }
  for (auto& p : out->pins) {
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
  }
  return true;
}

struct CutScore {
  int64_t cut_net = 0;  // sum of weights of nets touching >1 part
  int64_t conn = 0;     // sum over cut nets of weight * (parts - 1)
  bool valid = false;
};

CutScore score_partition(const GatheredGraph& g, const std::vector<int>& part, int k) {
  CutScore s;
  if (k < 2 || (int)part.size() != g.n) return s;
  for (int p : part) {
    if (p < 0 || p >= k) return s;
  }
  std::vector<int> seen((size_t)k, 0);
  int stamp = 1;
  for (int e = 0; e < g.nnets; ++e) {
    int lambda = 0;
    for (int v : g.pins[(size_t)e]) {
      const int p = part[(size_t)v];
      if (seen[(size_t)p] != stamp) {
        seen[(size_t)p] = stamp;
        ++lambda;
      }
    }
    ++stamp;
    if (stamp == (1 << 30)) {
      std::fill(seen.begin(), seen.end(), 0);
      stamp = 1;
    }
    if (lambda > 1) {
      const int64_t w = g.net_w[(size_t)e];
      s.cut_net += w;
      s.conn += (int64_t)(lambda - 1) * w;
    }
  }
  s.valid = true;
  return s;
}

bool partition_is_balanced(const GatheredGraph& g, const std::vector<int>& part, int k,
                           double eps) {
  if (k < 2 || (int)part.size() != g.n) return false;
  std::vector<int64_t> pw((size_t)k, 0);
  for (int v = 0; v < g.n; ++v) {
    const int p = part[(size_t)v];
    if (p < 0 || p >= k) return false;
    // Vertex weights are validated positive by gather_graph_root, so this is
    // the exact same sum device_kway_metrics forms on the GPU.
    pw[(size_t)p] += g.vw[(size_t)v];
  }
  int64_t total = 0;
  for (int64_t w : pw) total += w;
  if (total <= 0) return false;
  const double avg = (double)total / (double)k;
  for (int64_t w : pw) {
    if ((double)w > (1.0 + eps) * avg + 1e-6) return false;
  }
  return true;
}

// Deterministic serial reference.  This is the same implementation exercised
// by tests/check_dist_patoh.cpp, run once on rank 0 with adaptive quality
// settings.  The GPU must not be materially worse than it.
bool serial_reference_partition(const GatheredGraph& g, int k, double eps,
                                std::vector<int>* part, CutScore* score, bool* balanced,
                                std::string* why) {
  if (g.n <= 0 || g.nnets < 0) return false;
  Hypergraph h = build_hypergraph_csr(g.n, g.vw, g.pins, g.net_w);
  MlParams mp;
  mlparams_profile_adaptive(mp);
  mp.coarsen_to = 200;
  mp.coarsen_frac = 0.05;
  mp.nemu_gpus = 8;
  mp.nodes = 2;
  mp.nseeds = 64;
  mp.phi = 0.25;
  mp.maxrounds = 30;
  mp.kway_style = 2;

  std::vector<int> p;
  if (k == 2) {
    BisectResult br = multilevel_bisect_dist(h, eps, mp, nullptr, nullptr);
    p = std::move(br.part);
  } else {
    p = recursive_bisect_dist(h, k, eps, mp, nullptr, RecurObjective::Connectivity, nullptr);
  }
  if ((int)p.size() != g.n) {
    if (why) *why = "serial reference returned the wrong number of labels";
    return false;
  }
  CutScore s = score_partition(g, p, k);
  if (!s.valid) {
    if (why) *why = "serial reference returned invalid labels";
    return false;
  }
  *balanced = partition_is_balanced(g, p, k, eps);
  *score = s;
  *part = std::move(p);
  return true;
}

bool serial_reference_cached(const GatheredGraph& g, int k, double eps, CutScore* score,
                             bool* balanced, std::string* why) {
  auto mix64 = [](uint64_t x) -> uint64_t {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  };
  uint64_t h0 = 0x9e3779b97f4a7c15ULL;
  uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
  auto feed = [&](uint64_t v) {
    h0 = mix64(h0 ^ v);
    h1 = mix64((h1 * 0x94d049bb133111ebULL) ^ (v + 0x517cc1b727220a95ULL));
  };
  uint64_t eps_bits = 0;
  std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
  feed(0x5245465f7631ULL);  // version + fixed params (coarsen_to=200, nseeds=64, maxrounds=30)
  feed((uint64_t)g.n);
  feed((uint64_t)g.nnets);
  feed((uint64_t)k);
  feed(eps_bits);
  for (int w : g.vw) feed((uint64_t)(uint32_t)w);
  for (int e = 0; e < g.nnets; ++e) {
    feed((uint64_t)(uint32_t)g.net_w[(size_t)e]);
    feed((uint64_t)g.pins[(size_t)e].size());
    for (int v : g.pins[(size_t)e]) feed((uint64_t)(uint32_t)v);
  }

  struct CachedRef {
    CutScore score;
    bool balanced = false;
  };
  const std::pair<uint64_t, uint64_t> key(h0, h1);
  static std::map<std::pair<uint64_t, uint64_t>, CachedRef> mem_cache;
  auto it = mem_cache.find(key);
  if (it != mem_cache.end()) {
    *score = it->second.score;
    *balanced = it->second.balanced;
    return true;
  }

  const char* cache_dir = std::getenv("DIST_PATOH_REF_CACHE_DIR");
  std::string cache_path;
  if (cache_dir && *cache_dir) {
    char name[64];
    std::snprintf(name, sizeof(name), "/%016llx_%016llx.txt", (unsigned long long)h0,
                  (unsigned long long)h1);
    cache_path = std::string(cache_dir) + name;
    std::ifstream in(cache_path);
    int valid_i = 0, bal_i = 0;
    long long c_conn = 0, c_cut = 0;
    if (in >> valid_i >> bal_i >> c_conn >> c_cut && valid_i == 1) {
      CachedRef entry;
      entry.score.valid = true;
      entry.score.conn = (int64_t)c_conn;
      entry.score.cut_net = (int64_t)c_cut;
      entry.balanced = (bal_i != 0);
      mem_cache[key] = entry;
      *score = entry.score;
      *balanced = entry.balanced;
      return true;
    }
  }

  std::vector<int> ref_part;
  if (!serial_reference_partition(g, k, eps, &ref_part, score, balanced, why)) return false;

  CachedRef entry;
  entry.score = *score;
  entry.balanced = *balanced;
  mem_cache[key] = entry;

  if (!cache_path.empty()) {
    ::mkdir(cache_dir, 0755);
    std::string tmp_path = cache_path + ".tmp." + std::to_string((long long)::getpid());
    std::ofstream out(tmp_path);
    if (out) {
      out << 1 << ' ' << (*balanced ? 1 : 0) << ' ' << (long long)score->conn << ' '
          << (long long)score->cut_net << '\n';
      out.close();
      if (out) std::rename(tmp_path.c_str(), cache_path.c_str());
    }
  }
  return true;
}

struct NaiveBaseline {
  int64_t conn = 0;
  int64_t cut_net = 0;
  bool balanced = false;
  bool valid = false;
  const char* name = "";
};

// A partitioner that cannot beat deterministic vertex-order/round-robin/LPT
// assignments is broken, regardless of what the serial reference does.
NaiveBaseline naive_baseline(const GatheredGraph& g, int k, double eps) {
  NaiveBaseline best;
  if (k < 2 || g.n <= 0) return best;
  std::vector<int> block((size_t)g.n, 0), rr((size_t)g.n, 0), lpt((size_t)g.n, 0);
  for (int v = 0; v < g.n; ++v) {
    block[(size_t)v] = (int)std::min<int64_t>((int64_t)k - 1, (int64_t)v * k / g.n);
    rr[(size_t)v] = v % k;
  }
  std::vector<int> ord((size_t)g.n);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    if (g.vw[(size_t)a] != g.vw[(size_t)b]) return g.vw[(size_t)a] > g.vw[(size_t)b];
    return a < b;
  });
  std::vector<int64_t> pw((size_t)k, 0);
  for (int v : ord) {
    const int p = (int)(std::min_element(pw.begin(), pw.end()) - pw.begin());
    lpt[(size_t)v] = p;
    pw[(size_t)p] += std::max(1, g.vw[(size_t)v]);
  }

  auto consider = [&](const std::vector<int>& p, const char* name) {
    CutScore cs = score_partition(g, p, k);
    if (!cs.valid) return;
    const bool bal = partition_is_balanced(g, p, k, eps);
    const bool better = !best.valid || (bal && !best.balanced) ||
                        (bal == best.balanced && cs.conn < best.conn);
    if (better) {
      best.conn = cs.conn;
      best.cut_net = cs.cut_net;
      best.balanced = bal;
      best.valid = true;
      best.name = name;
    }
  };
  consider(block, "block");
  consider(rr, "round_robin");
  consider(lpt, "lpt");
  return best;
}

// Quality gate shared by every k-way/deep-MGP test.  `part`, `gpu_conn` and
// `gpu_cut` are the already-downloaded GPU result; the fine graph is gathered
// only on rank 0, so the reference runs exactly once per configuration.
// The allowed ratio over the serial reference is configurable with
// DIST_PATOH_QUALITY_SLACK (default 1.5, the repo's usual tolerance).
double quality_slack() {
  const char* s = std::getenv("DIST_PATOH_QUALITY_SLACK");
  const double v = (s && *s) ? std::atof(s) : 1.5;
  return (v >= 1.0 && v <= 100.0) ? v : 1.5;
}

bool check_cut_quality(const DistGraph& fine, const std::vector<int>& part, int k,
                       int64_t gpu_conn, int64_t gpu_cut, const char* tag, double eps,
                       const std::vector<int>* part_b = nullptr, int64_t b_conn = 0,
                       int64_t b_cut = 0) {
  int rk = 0;
  MPI_Comm_rank(fine.comm, &rk);
  GatheredGraph gg;
  std::string why;
  int root_ok = gather_graph_root(fine, 0, &gg, &why) ? 1 : 0;
  MPI_Bcast(&root_ok, 1, MPI_INT, 0, fine.comm);
  if (!root_ok) {
    if (rk == 0) {
      std::fprintf(stderr, "[FAIL] quality_%s: graph gather failed (%s)\n", tag, why.c_str());
    }
    return false;
  }

  int ok = 1;
  if (rk == 0) {
    CutScore ref;
    bool ref_bal = false;
    std::string ref_why;
    const bool ref_ok = serial_reference_cached(gg, k, eps, &ref, &ref_bal, &ref_why);
    if (!ref_ok) {
      std::fprintf(stderr, "[FAIL] quality_%s k=%d: serial reference failed (%s)\n", tag, k,
                   ref_why.c_str());
      ok = 0;
    }

    const NaiveBaseline nb = naive_baseline(gg, k, eps);
    if (!nb.valid) {
      std::fprintf(stderr, "[FAIL] quality_%s k=%d: no valid naive baseline\n", tag, k);
      ok = 0;
    }

    auto verify_one = [&](const char* which, const std::vector<int>& p, int64_t conn, int64_t cut) {
      const CutScore gpu_score = score_partition(gg, p, k);
      if (!gpu_score.valid || gpu_score.conn != conn || gpu_score.cut_net != cut) {
        std::fprintf(stderr,
                     "[FAIL] quality_%s%s k=%d: downloaded partition does not reproduce GPU "
                     "metrics (host conn=%lld cut=%lld, gpu conn=%lld cut=%lld)\n",
                     tag, which, k, (long long)gpu_score.conn, (long long)gpu_score.cut_net,
                     (long long)conn, (long long)cut);
        ok = 0;
      }
      if (!partition_is_balanced(gg, p, k, eps)) {
        std::fprintf(stderr,
                     "[FAIL] quality_%s%s k=%d: downloaded partition exceeds the %.3f balance cap\n",
                     tag, which, k, eps);
        ok = 0;
      }
      if (nb.valid) {
        const int64_t naive_lim = nb.conn + std::max<int64_t>(4, nb.conn / 10);
        if (conn > naive_lim) {
          std::fprintf(stderr,
                       "[FAIL] quality_%s%s k=%d: gpu conn=%lld worse than naive %s=%lld "
                       "(limit=%lld)\n",
                       tag, which, k, (long long)conn, nb.name, (long long)nb.conn,
                       (long long)naive_lim);
          ok = 0;
        }
      }
      if (ref_ok && ref_bal) {
        const double slack = quality_slack();
        const int64_t ref_lim =
            (ref.conn < 8) ? ref.conn + 4 : (int64_t)std::ceil(slack * (double)ref.conn);
        if (conn > ref_lim) {
          std::fprintf(stderr,
                       "[FAIL] quality_%s%s k=%d: gpu conn=%lld exceeds %.2fx serial "
                       "reference=%lld (limit=%lld); gpu cut=%lld serial cut=%lld\n",
                       tag, which, k, (long long)conn, slack, (long long)ref.conn,
                       (long long)ref_lim, (long long)cut, (long long)ref.cut_net);
          ok = 0;
        }
      } else if (ref_ok && which[0] == '\0') {
        std::printf(
            "  [WARN] quality_%s k=%d: serial reference is unbalanced; relying on the naive "
            "baseline\n",
            tag, k);
      }
    };

    verify_one("", part, gpu_conn, gpu_cut);
    if (part_b) verify_one("_run2", *part_b, b_conn, b_cut);

    std::printf(
        "  %s quality_%s k=%d gpu_conn=%lld gpu_cut=%lld ref_conn=%lld ref_cut=%lld "
        "ref_bal=%d naive=%s:%lld gpu/ref=%.2f\n",
        ok ? "[PASS]" : "[FAIL]", tag, k, (long long)gpu_conn, (long long)gpu_cut,
        (long long)ref.conn, (long long)ref.cut_net, (int)(ref_ok && ref_bal), nb.name,
        (long long)nb.conn, ref.conn > 0 ? (double)gpu_conn / (double)ref.conn : 0.0);
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, fine.comm);
  return ok != 0;
}

// Independent coarsening oracle: reconstruct the expected coarse graph from
// the fine graph plus `coarse_of`, then compare it with what the GPU produced.
// This checks the c_max cap (a single vertex heavier than the cap is allowed to
// stay a singleton), exact cluster weights, net-weight preservation after
// dedup, and that every coarse vertex is reachable.
bool check_coarsen_invariants(const DistGraph& fine, const gpu::CoarsenOutput& cout,
                              const std::vector<int>& map_loc, const DistGraph& coarse,
                              int c_max, const char* tag) {
  int rk = 0;
  MPI_Comm_rank(fine.comm, &rk);

  // A rank must not list the same net twice: duplicate ids can hide a failed
  // dedup from the multiset comparison below (two identical entries simply
  // sum to the same expected weight).
  int local_ids_ok = 1;
  {
    std::vector<char> seen((size_t)std::max(0, coarse.nnets), 0);
    auto mark = [&](const std::vector<int>& ids) {
      for (int e : ids) {
        if (e < 0 || e >= coarse.nnets || seen[(size_t)e]) {
          local_ids_ok = 0;
          return;
        }
        seen[(size_t)e] = 1;
      }
    };
    mark(coarse.owned_ids);
    if (local_ids_ok) mark(coarse.hub_ids);
  }
  int all_ids_ok = 0;
  MPI_Allreduce(&local_ids_ok, &all_ids_ok, 1, MPI_INT, MPI_MIN, fine.comm);
  if (!all_ids_ok) {
    if (rk == 0) {
      std::fprintf(stderr, "[FAIL] coarsen_exact_%s: duplicate or out-of-range coarse net id\n",
                   tag);
    }
    return false;
  }

  std::vector<int> map;
  int map_ok = gather_ints_root(fine.comm, map_loc, 0, &map) ? 1 : 0;
  int all_map_ok = 0;
  MPI_Allreduce(&map_ok, &all_map_ok, 1, MPI_INT, MPI_MIN, fine.comm);
  if (!all_map_ok) {
    if (rk == 0) std::fprintf(stderr, "[FAIL] coarsen_exact_%s: map gather failed\n", tag);
    return false;
  }

  GatheredGraph fg, cg;
  std::string fwhy, cwhy;
  const bool f_ok = gather_graph_root(fine, 0, &fg, &fwhy);
  const bool c_ok = gather_graph_root(coarse, 0, &cg, &cwhy);
  int root_ok = (f_ok && c_ok) ? 1 : 0;
  MPI_Bcast(&root_ok, 1, MPI_INT, 0, fine.comm);
  if (!root_ok) {
    if (rk == 0) {
      std::fprintf(stderr, "[FAIL] coarsen_exact_%s: graph gather failed (%s%s)\n", tag,
                   fwhy.c_str(), cwhy.c_str());
    }
    return false;
  }

  int ok = 1;
  if (rk == 0) {
    std::string err;
    auto fail = [&](const std::string& s) {
      if (ok) err = s;
      ok = 0;
    };
    const int ncoarse = cout.ncoarse;
    if ((int)map.size() != fine.n) fail("coarse_of length != n");
    if (ncoarse <= 0 || ncoarse > fine.n) fail("invalid ncoarse");
    if (cg.n != ncoarse) fail("downloaded coarse.n != ncoarse");
    if (cg.v0.size() != (size_t)fine.nranks + 1 || cg.v0.front() != 0 ||
        cg.v0.back() != ncoarse) {
      fail("coarse.v0 is not a partition of [0,ncoarse)");
    }
    if ((int)cg.vw.size() != ncoarse) fail("coarse.vw length != ncoarse");

    // Everything below indexes map/cg.vw; only run it after the structural
    // checks above have passed, otherwise a bad GPU result could turn a test
    // failure into an out-of-bounds read.
    std::vector<int64_t> exp_vw;
    if (ok) {
      exp_vw.assign((size_t)ncoarse, 0);
      std::vector<int> exp_cnt((size_t)ncoarse, 0);
      for (int v = 0; v < fine.n && ok; ++v) {
        const int c = map[(size_t)v];
        if (c < 0 || c >= ncoarse) {
          fail("coarse_of value out of range");
          break;
        }
        exp_vw[(size_t)c] += std::max(1, fg.vw[(size_t)v]);
        ++exp_cnt[(size_t)c];
      }
      for (int c = 0; c < ncoarse && ok; ++c) {
        if (exp_vw[(size_t)c] <= 0) fail("empty coarse cluster");
        // A single vertex heavier than c_max cannot be merged; the cap applies
        // to the clusters the coarsener actually forms.
        if (exp_cnt[(size_t)c] > 1 && exp_vw[(size_t)c] > c_max) {
          fail("multi-vertex cluster exceeds c_max");
        }
        if (cg.vw[(size_t)c] != exp_vw[(size_t)c]) fail("cluster weight mismatch");
      }

      std::map<std::vector<int>, int64_t> expected, actual;
      for (int e = 0; e < fine.nnets; ++e) {
        const auto& fp = fg.pins[(size_t)e];
        if (fp.size() <= 1) continue;
        std::vector<int> key;
        key.reserve(fp.size());
        for (int v : fp) key.push_back(map[(size_t)v]);
        std::sort(key.begin(), key.end());
        key.erase(std::unique(key.begin(), key.end()), key.end());
        if (key.size() <= 1) continue;
        expected[key] += fg.net_w[(size_t)e];
      }
      for (int e = 0; e < cg.nnets; ++e) {
        const auto& cp = cg.pins[(size_t)e];
        if (cp.size() <= 1) continue;
        actual[cp] += cg.net_w[(size_t)e];
      }
      if (expected != actual) {
        fail("coarse net multiset or net weights changed");
        int shown = 0;
        for (const auto& kv : expected) {
          auto it = actual.find(kv.first);
          if (it == actual.end()) {
            std::fprintf(stderr,
                         "[FAIL] coarsen_exact_%s: missing coarse net (%zu pins, w=%lld)\n", tag,
                         kv.first.size(), (long long)kv.second);
          } else if (it->second != kv.second) {
            std::fprintf(stderr, "[FAIL] coarsen_exact_%s: coarse net weight %lld != %lld\n", tag,
                         (long long)it->second, (long long)kv.second);
          } else {
            continue;
          }
          if (++shown == 3) break;
        }
        for (const auto& kv : actual) {
          if (expected.find(kv.first) == expected.end()) {
            std::fprintf(stderr,
                         "[FAIL] coarsen_exact_%s: unexpected coarse net (%zu pins, w=%lld)\n",
                         tag, kv.first.size(), (long long)kv.second);
            if (++shown == 3) break;
          }
        }
      }
    }
    if (!ok) std::fprintf(stderr, "[FAIL] coarsen_exact_%s: %s\n", tag, err.c_str());
    std::printf(
        "  %s coarsen_exact_%s n=%d->%d nets=%d->%d max_cluster_w=%lld\n",
        ok ? "[PASS]" : "[FAIL]", tag, fine.n, ncoarse, fine.nnets, cg.nnets,
        (long long)(exp_vw.empty() ? 0
                                   : *std::max_element(exp_vw.begin(), exp_vw.end())));
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, fine.comm);
  return ok != 0;
}

bool test_remap_and_dedup_parity(const gpu::DeviceComm& dc, const DistGraph& g, int divisor,
                                 bool majority_owner, const char* tag) {
  std::vector<int> map, v0_new, vw_new;
  int n_new = 0;
  make_coarse_map(g, divisor, map, n_new, v0_new, vw_new);

  DistGraph cpu_rem = remap_graph(g, map, n_new, v0_new, vw_new, true);

  gpu::DeviceDistGraph dg, dg_rem;
  gpu::DevBuf<int> d_map_loc, d_v0_new, d_vw_new_loc;
  DistGraph gpu_rem;
  int rem_ok = 1;
  int v_lo = g.v0[(size_t)g.rank], v_hi = g.v0[(size_t)g.rank + 1];
  int new_v_lo = v0_new[(size_t)g.rank], new_v_hi = v0_new[(size_t)g.rank + 1];
  std::vector<int> map_loc(map.begin() + v_lo, map.begin() + v_hi);
  std::vector<int> vw_new_loc(vw_new.begin() + new_v_lo, vw_new.begin() + new_v_hi);
  if (!gpu::upload_from_host(g, &dg) || !d_map_loc.upload(map_loc) || !d_v0_new.upload(v0_new) ||
      !d_vw_new_loc.upload(vw_new_loc) ||
      !gpu::device_remap_graph(dc, dg, d_map_loc, n_new, d_v0_new, d_vw_new_loc, g.fanout, true,
                               &dg_rem) ||
      (int)dg_rem.vw.len != dg_rem.loc || !gpu::download_to_host(dg_rem, &gpu_rem, &dc)) {
    rem_ok = 0;
  } else {
    if (cpu_rem.n != gpu_rem.n || cpu_rem.nnets != gpu_rem.nnets ||
        cpu_rem.unit_net_w != gpu_rem.unit_net_w || cpu_rem.v0 != gpu_rem.v0 ||
        cpu_rem.vw != gpu_rem.vw ||
        cpu_rem.net_size_sharded.size() != gpu_rem.net_size_sharded.size()) {
      rem_ok = 0;
    }
    for (int e = 0; e < cpu_rem.nnets && rem_ok; ++e) {
      uint32_t pa = cpu_rem.net_size_sharded[(size_t)e], pb = gpu_rem.net_size_sharded[(size_t)e];
      uint32_t sza = pa & 0x7fffffffu, szb = pb & 0x7fffffffu;
      if (sza <= 1u && szb <= 1u && (pa & 0x80000000u) == 0u && (pb & 0x80000000u) == 0u) continue;
      if (pa != pb) rem_ok = 0;
    }
    if (rem_ok && collect_owned_multiset(cpu_rem) != collect_owned_multiset(gpu_rem)) rem_ok = 0;
    if (rem_ok && !check_hub_pins_strictly_local(gpu_rem)) rem_ok = 0;
    if (rem_ok &&
        collect_global_hub_multiset(cpu_rem, dc.comm) !=
            collect_global_hub_multiset(gpu_rem, dc.comm)) {
      rem_ok = 0;
    }
    DistGraph gpu_inc_ref = gpu_rem;
    rebuild_incidence_from_nets(gpu_inc_ref);
    if (rem_ok &&
        (gpu_rem.inc_ptr != gpu_inc_ref.inc_ptr || gpu_rem.inc_data != gpu_inc_ref.inc_data)) {
      rem_ok = 0;
    }
  }
  int all_rem_ok = 0;
  MPI_Allreduce(&rem_ok, &all_rem_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s remap_%s (n=%d->%d owned=%zu hubs=%zu inc=%zu)\n",
                all_rem_ok ? "[PASS]" : "[FAIL]", tag, g.n, gpu_rem.n, gpu_rem.owned_ids.size(),
                gpu_rem.hub_ids.size(), gpu_rem.inc_data.size());
  }

  DistGraph cpu_dd = remap_graph(g, map, n_new, v0_new, vw_new, false);
  dedup_compact_nets(cpu_dd, majority_owner);

  gpu::DeviceDistGraph dg_dd;
  DistGraph gpu_dd;
  int dd_ok = 1;
  if (!gpu::device_remap_graph(dc, dg, d_map_loc, n_new, d_v0_new, d_vw_new_loc, g.fanout, false,
                               &dg_dd) ||
      !gpu::device_dedup_compact_nets(dc, &dg_dd, majority_owner) ||
      !gpu::download_to_host(dg_dd, &gpu_dd, &dc)) {
    dd_ok = 0;
  } else {
    if (cpu_dd.n != gpu_dd.n || cpu_dd.nnets != gpu_dd.nnets ||
        cpu_dd.unit_net_w != gpu_dd.unit_net_w || cpu_dd.v0 != gpu_dd.v0 ||
        cpu_dd.vw != gpu_dd.vw) {
      dd_ok = 0;
    }
    if (dd_ok && collect_owned_multiset(cpu_dd) != collect_owned_multiset(gpu_dd)) dd_ok = 0;
    if (dd_ok && !check_hub_pins_strictly_local(gpu_dd)) dd_ok = 0;
    if (dd_ok &&
        collect_global_hub_multiset(cpu_dd, dc.comm) !=
            collect_global_hub_multiset(gpu_dd, dc.comm)) {
      dd_ok = 0;
    }
    DistGraph gpu_inc_ref = gpu_dd;
    rebuild_incidence_from_nets(gpu_inc_ref);
    if (dd_ok &&
        (gpu_dd.inc_ptr != gpu_inc_ref.inc_ptr || gpu_dd.inc_data != gpu_inc_ref.inc_data)) {
      dd_ok = 0;
    }
  }
  int all_dd_ok = 0;
  MPI_Allreduce(&dd_ok, &all_dd_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s dedup_%s (nnets %d->%d unit_w=%d maj=%d)\n", all_dd_ok ? "[PASS]" : "[FAIL]",
                tag, g.nnets, gpu_dd.nnets, (int)gpu_dd.unit_net_w, (int)majority_owner);
  }
  return all_rem_ok != 0 && all_dd_ok != 0;
}

bool test_coarsen_and_refine(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag) {
  int local_ok = 1;
  gpu::DeviceDistGraph dg;
  gpu::CoarsenOutput cout;
  gpu::CoarsenParams cp;
  cp.c_max = 16;
  cp.seed = 42;

  DistGraph cg_host;
  std::vector<int> map_loc;
  if (!gpu::upload_from_host(g, &dg) || !gpu::device_coarsen_once(dc, dg, cp, &cout) ||
      !cout.shrunk || cout.ncoarse >= g.n || !gpu::download_to_host(cout.coarse, &cg_host, &dc) ||
      !cout.coarse_of.download(map_loc)) {
    local_ok = 0;
  } else {
    const int loc = g.v0[(size_t)g.rank + 1] - g.v0[(size_t)g.rank];
    if ((int)map_loc.size() != std::max(0, loc)) local_ok = 0;
    int64_t vw_fine = 0, vw_coarse = 0;
    for (int w : g.vw) vw_fine += std::max(1, w);
    for (int w : cg_host.vw) vw_coarse += std::max(1, w);
    if (vw_fine != vw_coarse) local_ok = 0;
    DistGraph inc_ref = cg_host;
    rebuild_incidence_from_nets(inc_ref);
    if (cg_host.inc_ptr != inc_ref.inc_ptr || cg_host.inc_data != inc_ref.inc_data) local_ok = 0;
  }
  int all_co_basic = 0;
  MPI_Allreduce(&local_ok, &all_co_basic, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  bool exact_ok = true;
  if (all_co_basic) {
    exact_ok = check_coarsen_invariants(g, cout, map_loc, cg_host, cp.c_max, tag);
  }
  const int all_co_ok = all_co_basic && exact_ok ? 1 : 0;
  if (g.rank == 0) {
    std::printf("%s coarsen_%s (n=%d->%d nnets=%d->%d exact=%d)\n",
                all_co_ok ? "[PASS]" : "[FAIL]", tag, g.n, cout.ncoarse, g.nnets,
                cg_host.nnets, (int)exact_ok);
  }

  DistGraph rg = g;
  rg.part.resize((size_t)rg.n);
  for (int v = 0; v < rg.n; ++v) rg.part[(size_t)v] = (v * 10 < rg.n * 9) ? 0 : 1;
  DistGraph cpu_ref = rg;
  refresh_ghosts(cpu_ref, 2, true);
  std::vector<int64_t> cpu_pw;
  part_weight_vec(cpu_ref, cpu_pw, 2);
  int cpu_cut = distributed_connectivity(cpu_ref, 2);

  gpu::DeviceDistGraph drg;
  DistGraph gpu_ref;
  int ref_ok = 1;
  int64_t gw0 = 0, gw1 = 0, gcut = 0;
  int64_t rw0 = 0, rw1 = 0, rcut = 0;
  gpu::RefineParams rp;
  rp.eps = 0.03;
  rp.rounds = 6;
  rp.seed = 42;
  if (!gpu::upload_from_host(rg, &drg) || !gpu::device_refresh_ghosts(dc, &drg, 2) ||
      !gpu::device_part_weights(dc, drg, &gw0, &gw1) ||
      !gpu::device_cut_connectivity(dc, drg, &gcut) ||
      !gpu::download_to_host(drg, &gpu_ref, &dc) ||
      !graphs_equal(cpu_ref, gpu_ref, tag, g.rank) || gw0 != cpu_pw[0] || gw1 != cpu_pw[1] ||
      gcut != cpu_cut) {
    ref_ok = 0;
  } else if (!gpu::device_rebalance(dc, &drg, rp) || !gpu::device_jet_refine(dc, &drg, rp) ||
             !gpu::device_part_weights(dc, drg, &rw0, &rw1) ||
             !gpu::device_cut_connectivity(dc, drg, &rcut) ||
             !gpu::download_to_host(drg, &gpu_ref, &dc)) {
    ref_ok = 0;
  } else {
    double cap = (1.0 + rp.eps) * (double)(rw0 + rw1) / 2.0;
    if ((double)rw0 > cap + 1e-6 || (double)rw1 > cap + 1e-6) ref_ok = 0;
    if (distributed_connectivity(gpu_ref, 2) != rcut) ref_ok = 0;
  }

  // Test hub-aware multi-pocket localized FM monotonicity, parity, and determinism
  int fm_ok = ref_ok;
  int64_t fw0 = 0, fw1 = 0, fcut = 0;
  if (fm_ok) {
    gpu::DeviceDistGraph drg2;
    DistGraph gpu_fm, gpu_fm2;
    if (!gpu::upload_from_host(gpu_ref, &drg2) ||
        !gpu::device_localized_fm_bisect(dc, &drg, rp) ||
        !gpu::device_part_weights(dc, drg, &fw0, &fw1) ||
        !gpu::device_cut_connectivity(dc, drg, &fcut) ||
        !gpu::download_to_host(drg, &gpu_fm, &dc) ||
        !gpu::device_localized_fm_bisect(dc, &drg2, rp) ||
        !gpu::download_to_host(drg2, &gpu_fm2, &dc)) {
      fm_ok = 0;
    } else {
      double cap = (1.0 + rp.eps) * (double)(fw0 + fw1) / 2.0;
      if ((double)fw0 > cap + 1e-6 || (double)fw1 > cap + 1e-6) fm_ok = 0;
      if (fcut > rcut) fm_ok = 0;
      if (distributed_connectivity(gpu_fm, 2) != fcut) fm_ok = 0;
      if (gpu_fm.part != gpu_fm2.part) fm_ok = 0;
    }
  }
  // Test direct k-way (k=4) localized FM monotonicity, balance, and determinism
  int fm4_ok = fm_ok;
  int64_t km1_before = 0, km1_after = 0;
  if (fm4_ok) {
    DistGraph rg4 = g;
    rg4.part.resize((size_t)rg4.n);
    for (int v = 0; v < rg4.n; ++v) rg4.part[(size_t)v] = (v * 7 + 3) % 4;
    gpu::DeviceDistGraph dr4a, dr4b;
    DistGraph h4_jet, h4_fm1, h4_fm2;
    if (!gpu::upload_from_host(rg4, &dr4a) ||
        !gpu::device_kway_rebalance(dc, &dr4a, 4, rp) ||
        !gpu::device_kway_jet_refine(dc, &dr4a, 4, rp) ||
        !gpu::download_to_host(dr4a, &h4_jet, &dc) ||
        !gpu::upload_from_host(h4_jet, &dr4b) ||
        !gpu::device_localized_fm_kway(dc, &dr4a, 4, rp) ||
        !gpu::download_to_host(dr4a, &h4_fm1, &dc) ||
        !gpu::device_localized_fm_kway(dc, &dr4b, 4, rp) ||
        !gpu::download_to_host(dr4b, &h4_fm2, &dc)) {
      fm4_ok = 0;
    } else {
      km1_before = distributed_connectivity(h4_jet, 4);
      km1_after = distributed_connectivity(h4_fm1, 4);
      std::vector<int64_t> pw4;
      part_weight_vec(h4_fm1, pw4, 4);
      int64_t tw4 = 0, mx4 = 0;
      for (int p = 0; p < 4; ++p) {
        tw4 += pw4[(size_t)p];
        mx4 = std::max(mx4, pw4[(size_t)p]);
      }
      double cap4 = (1.0 + rp.eps) * (double)tw4 / 4.0;
      if ((double)mx4 > cap4 + 1e-6) fm4_ok = 0;
      if (km1_after > km1_before) fm4_ok = 0;
      if (h4_fm1.part != h4_fm2.part) fm4_ok = 0;
    }
  }
  int all_ref_ok = 0;
  int both_ok = (ref_ok && fm_ok && fm4_ok) ? 1 : 0;
  MPI_Allreduce(&both_ok, &all_ref_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s ghosts_rebal_jet_fm_%s (k2 %lld->%lld->%lld k4 %lld->%lld)\n",
                all_ref_ok ? "[PASS]" : "[FAIL]", tag, (long long)gcut, (long long)rcut,
                (long long)fcut, (long long)km1_before, (long long)km1_after);
  }
  return all_co_ok != 0 && all_ref_ok != 0;
}

bool test_replicate_parity(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag) {
  DistGraph g_part = g;
  g_part.part.resize((size_t)g.n);
  for (int v = 0; v < g.n; ++v) g_part.part[(size_t)v] = (v * 3 + 1) & 1;

  gpu::DeviceComm self_dc;
  gpu::DeviceDistGraph dg, drep;
  DistGraph hrep, g_after;
  int ok = 1;
  int64_t dw0 = 0, dw1 = 0, dcut = 0;
  int64_t rw0 = 0, rw1 = 0, rcut = 0;
  int64_t bcut = 0, bw0 = 0, bw1 = 0;

  if (!gpu::init_device_comm(MPI_COMM_SELF, &self_dc) || !gpu::upload_from_host(g_part, &dg) ||
      !gpu::device_part_weights(dc, dg, &dw0, &dw1) ||
      !gpu::device_cut_connectivity(dc, dg, &dcut) ||
      !gpu::device_replicate_graph(dc, dg, self_dc, &drep) ||
      !gpu::device_part_weights(self_dc, drep, &rw0, &rw1) ||
      !gpu::device_cut_connectivity(self_dc, drep, &rcut) ||
      !gpu::download_to_host(drep, &hrep, &self_dc)) {
    ok = 0;
  } else {
    if (drep.n != g.n || drep.nnets != g.nnets || drep.nranks != 1 || drep.loc != g.n ||
        drep.hub_ids.len != 0 || dw0 != rw0 || dw1 != rw1 || dcut != rcut) {
      ok = 0;
    }
    int v_lo = g.v0[(size_t)g.rank];
    int loc = g.v0[(size_t)g.rank + 1] - v_lo;
    for (int li = 0; li < loc && ok; ++li) {
      int v = v_lo + li;
      int64_t gb = g.inc_ptr[(size_t)li], ge = g.inc_ptr[(size_t)li + 1];
      int64_t rb = hrep.inc_ptr[(size_t)v], re = hrep.inc_ptr[(size_t)v + 1];
      if (ge - gb != re - rb) {
        ok = 0;
        break;
      }
      for (int64_t j = 0; j < ge - gb; ++j) {
        if (g.inc_data[(size_t)(gb + j)] != hrep.inc_data[(size_t)(rb + j)]) {
          ok = 0;
          break;
        }
      }
    }
    // Exercise full replicated multi-seed + exact coarsest FM + broadcast path
    if (ok && g.n <= 2048) {
      gpu::RefineParams rp;
      rp.eps = 0.05;
      rp.rounds = 6;
      rp.seed = 13;
      if (!gpu::device_init_bisect_replicated(dc, &dg, rp, 4, false, &self_dc) ||
          !gpu::device_part_weights(dc, dg, &bw0, &bw1) ||
          !gpu::device_cut_connectivity(dc, dg, &bcut) ||
          !gpu::download_to_host(dg, &g_after, &dc)) {
        ok = 0;
      } else {
        double cap = (1.0 + rp.eps) * (double)(bw0 + bw1) / 2.0;
        if ((double)bw0 > cap + 1e-6 || (double)bw1 > cap + 1e-6) ok = 0;
        if (distributed_connectivity(g_after, 2) != bcut) ok = 0;
      }
    }
  }
  int all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s replicate_fm_%s (cut=%lld rep_cut=%lld bisect_cut=%lld)\n",
                all_ok ? "[PASS]" : "[FAIL]", tag, (long long)dcut, (long long)rcut,
                (long long)bcut);
  }
  return all_ok != 0;
}

bool test_vcycle_and_kway(const gpu::DeviceComm& dc, const DistGraph& g, int k, const char* tag) {
  gpu::DeviceDistGraph dg;
  gpu::VCycleParams vp;
  vp.fold_at = 256;
  vp.eps = 0.05;
  vp.seed = 7;

  gpu::KWayStats ks{};
  DistGraph g_out;
  int ok = 1;
  if (!gpu::upload_from_host(g, &dg) || !gpu::device_partition_kway(dc, &dg, k, vp, &ks) ||
      !gpu::download_to_host(dg, &g_out, &dc)) {
    ok = 0;
  } else {
    if (!ks.balanced || (int)g_out.part.size() != g.n) ok = 0;
    if (distributed_connectivity(g_out, k) != ks.km1) ok = 0;
  }
  int all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  int quality_ok = 0;
  if (all_ok) {
    quality_ok = check_cut_quality(g, g_out.part, k, ks.km1, ks.cut, tag, vp.eps) ? 1 : 0;
  }
  const int combined = all_ok && quality_ok ? 1 : 0;
  if (g.rank == 0) {
    std::printf(
        "%s kway_%s (k=%d cut=%lld km1=%lld imb=%.4f bal=%d quality=%d ms=%.1f "
        "[c=%.1f i=%.1f r=%.1f])\n",
        combined ? "[PASS]" : "[FAIL]", tag, k, (long long)ks.cut, (long long)ks.km1, ks.imb,
        (int)ks.balanced, quality_ok, ks.ms_total, ks.ms_coarsen, ks.ms_init, ks.ms_refine);
  }
  return combined != 0;
}

bool test_deep_mgp_rec(const gpu::DeviceComm& dc, const DistGraph& g, int k, const char* tag) {
  gpu::DeviceDistGraph dg;
  gpu::VCycleParams vp;
  vp.fold_at = 256;
  vp.eps = 0.05;
  vp.seed = 11;
  vp.force_recursive = true;
  vp.deep_mgp = true;

  gpu::KWayStats ks{};
  DistGraph g_out;
  int ok = 1;
  if (!gpu::upload_from_host(g, &dg) || !gpu::device_partition_kway(dc, &dg, k, vp, &ks) ||
      !gpu::download_to_host(dg, &g_out, &dc)) {
    ok = 0;
  } else {
    if (!ks.balanced || (int)g_out.part.size() != g.n) ok = 0;
    for (int v = 0; v < g.n && ok; ++v) {
      if (g_out.part[(size_t)v] < 0 || g_out.part[(size_t)v] >= k) ok = 0;
    }
    if (ok && distributed_connectivity(g_out, k) != ks.km1) ok = 0;
  }
  int all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  int quality_ok = 0;
  if (all_ok) {
    quality_ok = check_cut_quality(g, g_out.part, k, ks.km1, ks.cut, tag, vp.eps) ? 1 : 0;
  }
  const int combined = all_ok && quality_ok ? 1 : 0;
  if (g.rank == 0) {
    std::printf("%s deep_mgp_%s (k=%d cut=%lld km1=%lld imb=%.4f bal=%d quality=%d ms=%.1f)\n",
                combined ? "[PASS]" : "[FAIL]", tag, k, (long long)ks.cut, (long long)ks.km1,
                ks.imb, (int)ks.balanced, quality_ok, ks.ms_total);
  }
  return combined != 0;
}

struct PartitionOutcome {
  DistGraph g;
  gpu::KWayStats ks{};
};

bool run_partition_to_host(const gpu::DeviceComm& dc, const DistGraph& g, int k,
                           const gpu::VCycleParams& vp, PartitionOutcome* out) {
  auto agree = [&](bool local) {
    int l = local ? 1 : 0, all = 0;
    MPI_Allreduce(&l, &all, 1, MPI_INT, MPI_MIN, dc.comm);
    return all != 0;
  };
  gpu::DeviceDistGraph dg;
  if (!agree(gpu::upload_from_host(g, &dg))) return false;
  gpu::KWayStats ks{};
  if (!agree(gpu::device_partition_kway(dc, &dg, k, vp, &ks))) return false;
  if (!agree(gpu::download_to_host(dg, &out->g, &dc))) return false;
  out->ks = ks;
  return true;
}

// Same seed, same input, fresh upload: verify that repeated runs suffer no leaked
// device state, both reproduce valid balanced partitions within the quality bar,
// and run-to-run connectivity remains bounded (allowing expected GPU FP-atomic and
// symmetric part-relabeling variation).
bool test_partition_determinism(const gpu::DeviceComm& dc, const DistGraph& g, int k, bool deep_mgp,
                                const char* tag) {
  gpu::VCycleParams vp;
  vp.fold_at = 256;
  vp.eps = 0.05;
  vp.seed = 23;
  vp.deep_mgp = deep_mgp;
  vp.force_recursive = deep_mgp;

  PartitionOutcome a, b;
  const bool a_ok = run_partition_to_host(dc, g, k, vp, &a);
  const bool b_ok = run_partition_to_host(dc, g, k, vp, &b);
  int local_ok = (a_ok && b_ok) ? 1 : 0;
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  int quality_ok = 0;
  if (all_ok) {
    quality_ok = check_cut_quality(g, a.g.part, k, a.ks.km1, a.ks.cut, tag, vp.eps, &b.g.part,
                                   b.ks.km1, b.ks.cut)
                     ? 1
                     : 0;
  }

  int local_stable = 0;
  if (all_ok) {
    const int64_t lo_km1 = std::max<int64_t>(8, std::min(a.ks.km1, b.ks.km1));
    const int64_t hi_km1 = std::max(a.ks.km1, b.ks.km1);
    const bool within_band = (hi_km1 <= (int64_t)std::ceil(1.35 * (double)lo_km1));
    local_stable = ((int)a.g.part.size() == g.n && (int)b.g.part.size() == g.n && a.ks.balanced &&
                    b.ks.balanced && within_band)
                       ? 1
                       : 0;
  }
  int all_stable = 0;
  MPI_Allreduce(&local_stable, &all_stable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  const int combined = all_ok && quality_ok && all_stable ? 1 : 0;
  if (g.rank == 0) {
    int diff = 0;
    if (all_ok && (int)a.g.part.size() == g.n && (int)b.g.part.size() == g.n) {
      for (int v = 0; v < g.n; ++v) {
        if (a.g.part[(size_t)v] != b.g.part[(size_t)v]) ++diff;
      }
    }
    std::printf(
        "%s repeatability_%s (k=%d deep=%d diff=%d cut=%lld/%lld km1=%lld/%lld quality=%d)\n",
        combined ? "[PASS]" : "[FAIL]", tag, k, (int)deep_mgp, diff, (long long)a.ks.cut,
        (long long)b.ks.cut, (long long)a.ks.km1, (long long)b.ks.km1, quality_ok);
  }
  return combined != 0;
}

// Strict bitwise determinism test for community detection + multi-level coarsening
// (covers small-net canonical ordering, hub-anchor atomicMax, arbitration tie-break,
// Tier-3 exact overflow, top-2 sink retry, and deterministic isolated-root fallback).
bool test_coarsen_bitwise_determinism(const gpu::DeviceComm& dc, const DistGraph& g,
                                      const char* tag) {
  auto run_once = [&](std::vector<int>* comm_out, std::vector<int>* lvl_n,
                      std::vector<int>* lvl_nnets, std::vector<std::vector<int>>* lvl_cof,
                      std::vector<std::vector<int>>* lvl_vw) -> bool {
    gpu::DeviceDistGraph cur;
    if (!gpu::upload_from_host(g, &cur)) return false;
    if (cur.n >= 4096) {
      if (!gpu::device_detect_communities(dc, &cur, 8, 42ULL)) return false;
      if (cur.has_comm_id) {
        if (!cur.comm_id.download(*comm_out)) return false;
      }
    }
    int64_t tot_w = g.n;
    for (int lvl = 0; lvl < 4 && cur.n > 64; ++lvl) {
      gpu::CoarsenParams cp;
      int denom = std::max(cur.n / 2, 64);
      cp.c_max = std::max(2, (int)std::min<int64_t>(256, std::max<int64_t>(8, (int64_t)(2.5 * (double)tot_w / (double)denom))));
      cp.seed = 42ULL;
      cp.pass_seed = lvl;
      gpu::CoarsenOutput co;
      if (!gpu::device_coarsen_once(dc, cur, cp, &co)) return false;
      if (!co.shrunk) break;
      lvl_n->push_back(co.ncoarse);
      lvl_nnets->push_back(co.coarse.nnets);
      std::vector<int> cof, vw;
      if (!co.coarse_of.download(cof) || !co.coarse.vw.download(vw)) return false;
      lvl_cof->push_back(std::move(cof));
      lvl_vw->push_back(std::move(vw));
      cur = std::move(co.coarse);
      if (lvl == 1 && cur.has_comm_id) {
        cur.comm_id.reset();
        cur.has_comm_id = false;
      }
    }
    return true;
  };

  std::vector<int> comm_a, comm_b, na, nb, ma, mb;
  std::vector<std::vector<int>> cofa, cofb, vwa, vwb;
  bool ok_a = run_once(&comm_a, &na, &ma, &cofa, &vwa);
  bool ok_b = run_once(&comm_b, &nb, &mb, &cofb, &vwb);

  int loc_ok = (ok_a && ok_b && comm_a == comm_b && na == nb && ma == mb && cofa == cofb &&
                vwa == vwb && !na.empty())
                   ? 1
                   : 0;
  int all_ok = 0;
  MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s coarsen_bitwise_det_%s (lvls=%zu/%zu final_n=%d/%d exact=%d)\n",
                all_ok ? "[PASS]" : "[FAIL]", tag, na.size(), nb.size(),
                na.empty() ? -1 : na.back(), nb.empty() ? -1 : nb.back(), all_ok);
  }
  return all_ok != 0;
}

bool test_local_net_plans(const gpu::DeviceComm& dc, const DistGraph& g, const char* tag) {
  int local_ok = 1;
  DistGraph gp = g;
  gp.part.resize((size_t)gp.n);
  int loc_nets = 0;
  for (int k : {4, 16, 128}) {
    for (int v = 0; v < gp.n; ++v) gp.part[(size_t)v] = (v * 17 + 3) % k;
    int cpu_km1 = distributed_connectivity(gp, k);
    gpu::DeviceDistGraph dg;
    int64_t c0 = 0, km1_unplanned = 0, c1 = 0, km1_planned = 0;
    double imb0 = 0, imb1 = 0;
    bool bal0 = false, bal1 = false;
    if (!gpu::upload_from_host(gp, &dg) ||
        !gpu::device_kway_metrics(dc, dg, k, &c0, &km1_unplanned, &imb0, &bal0, 0.05) ||
        !gpu::device_ensure_net_plans(dc, &dg) ||
        !gpu::device_kway_metrics(dc, dg, k, &c1, &km1_planned, &imb1, &bal1, 0.05)) {
      local_ok = 0;
      break;
    }
    loc_nets = dg.n_loc_nets;
    if (!dg.has_net_plan || !dg.has_hub_plan || dg.n_loc_nets > dg.nnets ||
        km1_unplanned != cpu_km1 || km1_planned != cpu_km1 || c0 != c1) {
      local_ok = 0;
      break;
    }
  }
  int all_ok = 0;
  MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s local_net_plans_%s (n_loc_nets=%d / nnets=%d)\n",
                all_ok ? "[PASS]" : "[FAIL]", tag, loc_nets, g.nnets);
  }
  return all_ok != 0;
}

bool test_prof_telemetry(const gpu::DeviceComm& dc, const DistGraph& g, int nranks) {
  gpu::DeviceDistGraph dg;
  gpu::VCycleParams vp;
  vp.fold_at = 256;
  vp.eps = 0.05;
  vp.seed = 31;
  vp.prof = true;
  vp.vcycles = 1;

  int ok = 1;
  gpu::VCycleStats vs{};
  if (!gpu::upload_from_host(g, &dg) || !gpu::device_bisect_vcycle(dc, &dg, vp, &vs) ||
      vs.level_stats.empty() || vs.input_skew.loc_sum != g.n || vs.input_skew.inc_sum <= 0 ||
      (nranks > 1 && (vs.comm_prof_max.a2a_calls <= 0 || vs.comm_prof_max.allreduce_calls <= 0))) {
    ok = 0;
  }

  gpu::KWayStats ks4{}, ks8{};
  if (ok) {
    if (!gpu::upload_from_host(g, &dg) || !gpu::device_partition_kway(dc, &dg, 4, vp, &ks4) ||
        ks4.level_stats.empty() || ks4.input_skew.loc_sum != g.n) {
      ok = 0;
    }
  }
  if (ok && nranks >= 2) {
    vp.force_recursive = true;
    vp.deep_mgp = true;
    if (!gpu::upload_from_host(g, &dg) || !gpu::device_partition_kway(dc, &dg, 8, vp, &ks8) ||
        ks8.deep_splits.empty() || ks8.level_stats.empty()) {
      ok = 0;
    }
  }

  int all_ok = 0;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (g.rank == 0) {
    std::printf("%s prof_telemetry (k2_lvls=%zu k4_lvls=%zu k8_splits=%zu a2a=%lld)\n",
                all_ok ? "[PASS]" : "[FAIL]", vs.level_stats.size(), ks4.level_stats.size(),
                ks8.deep_splits.size(), (long long)vs.comm_prof_max.a2a_calls);
  }
  return all_ok != 0;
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
  int synth_scale = 0;
  int synth_avg = 12;
  int k = 2;
  double eps = 0.05;
  uint64_t seed = 1;
  int fold_at = 512;
  double stack_stride = 1.5;
  bool pfanout = true;
  bool comm = true;
  bool force_rec = false;
  bool deep_mgp = true;
  int vcycles = 2;
  bool prof = false;
  bool determinism = false;
  int node_size = 0;
  int rma_counts = -1;
  int two_tier = -1;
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
    g = load_and_slice_mtx_parallel(cfg.mtx, rank, nranks, true, 64);
    apply_weights(g, cfg.seed, false);
    if (tag.empty()) tag = stem(cfg.mtx);
  } else {
    g = make_rmat(cfg.synth_scale, cfg.synth_avg, cfg.seed, rank, nranks, true, 64, &fit);
    if (tag.empty()) tag = "rmat" + std::to_string(cfg.synth_scale);
  }
  double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
  int64_t pins = global_pins(g);

  auto t_up0 = std::chrono::steady_clock::now();
  gpu::DeviceDistGraph dg;
  if (!gpu::upload_from_host(g, &dg)) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] upload_from_host failed on %s\n", tag.c_str());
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
  vp.community_coarsen = cfg.comm;
  vp.force_recursive = cfg.force_rec;
  vp.deep_mgp = cfg.deep_mgp;
  vp.prof = cfg.prof;
  vp.vcycles = cfg.vcycles;

  gpu::KWayStats ks{};
  gpu::VCycleStats vs{};
  bool ok = true;
  if (cfg.k == 2) {
    ok = gpu::device_bisect_vcycle(dc, &dg, vp, &vs);
    ks.k = 2;
    ks.cut = vs.final_cut;
    ks.km1 = vs.final_cut;
    double avg = (double)(vs.w0 + vs.w1) / 2.0;
    ks.imb = (avg > 0.0) ? ((double)std::max(vs.w0, vs.w1) / avg - 1.0) : 0.0;
    ks.balanced = vs.balanced;
    ks.coarse_n = vs.coarse_n;
    ks.ms_coarsen = vs.ms_coarsen;
    ks.ms_init = vs.ms_init;
    ks.ms_refine = vs.ms_refine;
    ks.ms_comm_det = vs.ms_comm_det;
    ks.ms_refine_finest = vs.ms_refine_finest;
    ks.ms_final_rebal = vs.ms_final_rebal;
    ks.ms_total = vs.ms_total;
    ks.peak_device_bytes = vs.peak_device_bytes;
    ks.input_skew = vs.input_skew;
    ks.comm_prof_self = vs.comm_prof_self;
    ks.comm_prof_max = vs.comm_prof_max;
    ks.level_stats = std::move(vs.level_stats);
  } else {
    ok = gpu::device_partition_kway(dc, &dg, cfg.k, vp, &ks);
  }

  if (!ok) {
    std::fprintf(stderr, "[eval_gpu r%d/%d] partitioning failed (OOM or GPU error)\n", rank,
                 nranks);
    std::fflush(stderr);
    if (nranks > 1) {
      std::fflush(stdout);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  if (rank == 0) {
    std::printf(
        "GPU_BENCH name=%s ranks=%d k=%d n=%d nnets=%d pins=%lld load_ms=%.1f upload_ms=%.1f "
        "ms_total=%.1f ms_coarsen=%.1f ms_init=%.1f ms_refine=%.1f "
        "coarse_n=%d cut=%lld km1=%lld imb=%.5f balanced=%d peak_dev_mb=%.2f ok=%d\n",
        tag.c_str(), nranks, cfg.k, g.n, g.nnets, (long long)pins, load_ms, up_ms, ks.ms_total,
        ks.ms_coarsen, ks.ms_init, ks.ms_refine, ks.coarse_n, (long long)ks.cut, (long long)ks.km1,
        ks.imb, (int)ks.balanced, (double)ks.peak_device_bytes / (1048576.0), ok ? 1 : 0);
    if (cfg.prof) print_prof_telemetry(ks, nranks);
    std::fflush(stdout);
  }
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  // One rank per GPU is a hard requirement (see check_local_devices).  CTest
  // treats 77 as SKIP, so a host where local ranks cannot bind distinct GPUs
  // does not report a spurious failure for np=3/8.  The decision is taken
  // collectively so every rank exits with the same code.
  int local_size = 1;
  MPI_Comm shm = MPI_COMM_NULL;
  const int local_rank = get_local_node_rank(&local_size, &shm);
  const LocalDeviceCheck dcheck = check_local_devices(local_rank, shm);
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
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mtx")
      cfg.mtx = next_s();
    else if (a == "--name")
      cfg.name = next_s();
    else if (a == "--rmat")
      cfg.synth_scale = std::atoi(next_s().c_str());
    else if (a == "--avg")
      cfg.synth_avg = std::atoi(next_s().c_str());
    else if (a == "--k")
      cfg.k = std::atoi(next_s().c_str());
    else if (a == "--eps")
      cfg.eps = std::atof(next_s().c_str());
    else if (a == "--seed")
      cfg.seed = std::strtoull(next_s().c_str(), nullptr, 10);
    else if (a == "--fold-at")
      cfg.fold_at = std::atoi(next_s().c_str());
    else if (a == "--stack-stride")
      cfg.stack_stride = std::atof(next_s().c_str());
    else if (a == "--pfanout")
      cfg.pfanout = (std::atoi(next_s().c_str()) != 0);
    else if (a == "--comm")
      cfg.comm = (std::atoi(next_s().c_str()) != 0);
    else if (a == "--vcycles")
      cfg.vcycles = std::atoi(next_s().c_str());
    else if (a == "--rec")
      cfg.force_rec = (std::atoi(next_s().c_str()) != 0);
    else if (a == "--deep-mgp")
      cfg.deep_mgp = (std::atoi(next_s().c_str()) != 0);
    else if (a == "--prof")
      cfg.prof = (std::atoi(next_s().c_str()) != 0);
    else if (a == "--determinism")
      cfg.determinism = true;
    else if (a == "--node-size")
      cfg.node_size = std::atoi(next_s().c_str());
    else if (a == "--rma-counts")
      cfg.rma_counts = std::atoi(next_s().c_str());
    else if (a == "--two-tier")
      cfg.two_tier = std::atoi(next_s().c_str());
  }

  int rc = 0;
  {
    gpu::DeviceComm dc;
    if (!gpu::init_device_comm(MPI_COMM_WORLD, &dc, cfg.node_size, cfg.rma_counts, cfg.two_tier)) {
      if (rank == 0) std::fprintf(stderr, "[FAIL] init_device_comm\n");
      MPI_Finalize();
      return 1;
    }

    if (!cfg.mtx.empty() || cfg.synth_scale > 0) {
      rc = run_bench_mode(dc, cfg, rank, nranks);
    } else if (cfg.determinism) {
      bool ok = true;
      int fit = 1;
      DistGraph rmat = make_rmat(14, 12, 1, rank, nranks, true, 64, &fit);
      ok = test_coarsen_bitwise_determinism(dc, rmat, "rmat14") && ok;
      ok = test_partition_determinism(dc, rmat, 2, false, "rmat14") && ok;
      ok = test_partition_determinism(dc, rmat, 4, false, "rmat14") && ok;
      ok = test_partition_determinism(dc, rmat, 8, true, "rmat14") && ok;

      DistGraph hub = make_hub(1024, 16, rank, nranks, true, 64);
      ok = test_coarsen_bitwise_determinism(dc, hub, "hub1024") && ok;
      ok = test_partition_determinism(dc, hub, 2, false, "hub1024") && ok;
      ok = test_partition_determinism(dc, hub, 4, false, "hub1024") && ok;
      rc = ok ? 0 : 1;
    } else {
      bool ok = true;
      int fit = 1;
      DistGraph rmat = make_rmat(14, 12, 1, rank, nranks, true, 64, &fit);
      ok = test_roundtrip(dc, rmat, "rmat14_unit", rank) && ok;

      DistGraph hub = make_hub(512, 8, rank, nranks, true, 64);
      apply_weights(hub, 7, true);
      ok = test_roundtrip(dc, hub, "hub512_weighted", rank) && ok;

      DistGraph rmat_ghost = rmat;
      rmat_ghost.part.resize((size_t)rmat_ghost.n);
      for (int v = 0; v < rmat_ghost.n; ++v) rmat_ghost.part[(size_t)v] = v & 1;
      refresh_ghosts(rmat_ghost, 2, true);
      ok = test_roundtrip(dc, rmat_ghost, "rmat14_with_ghosts", rank) && ok;

      ok = test_device_comm(dc, rank, nranks) && ok;
      ok = test_device_comm_scalable(dc, rmat, rank, nranks) && ok;
      ok = test_local_net_plans(dc, rmat, "rmat14") && ok;
      ok = test_local_net_plans(dc, hub, "hub512_weighted") && ok;
      ok = test_vertex_halo(dc, rmat, "rmat14") && ok;
      ok = test_vertex_halo(dc, hub, "hub512_weighted") && ok;

      ok = test_build_incidence_parity(dc, rmat, "rmat14") && ok;
      ok = test_build_incidence_parity(dc, hub, "hub512") && ok;

      ok = test_replicate_parity(dc, rmat, "rmat14") && ok;
      ok = test_replicate_parity(dc, hub, "hub512") && ok;

      ok = test_remap_and_dedup_parity(dc, rmat, 4, true, "rmat14_maj1") && ok;
      ok = test_remap_and_dedup_parity(dc, rmat, 4, false, "rmat14_maj0") && ok;
      ok = test_remap_and_dedup_parity(dc, hub, 16, true, "hub512_weighted") && ok;

      ok = test_coarsen_and_refine(dc, rmat, "rmat14") && ok;
      ok = test_coarsen_and_refine(dc, hub, "hub512") && ok;
      ok = test_vcycle_and_kway(dc, rmat, 2, "rmat14") && ok;
      ok = test_vcycle_and_kway(dc, rmat, 4, "rmat14") && ok;
      ok = test_vcycle_and_kway(dc, rmat, 8, "rmat14") && ok;
      ok = test_deep_mgp_rec(dc, rmat, 8, "rmat14") && ok;
      ok = test_deep_mgp_rec(dc, rmat, 16, "rmat14") && ok;
      ok = test_prof_telemetry(dc, rmat, nranks) && ok;

      DistGraph rmat16 = make_rmat(16, 12, 1, rank, nranks, true, 64, &fit);
      ok = test_vcycle_and_kway(dc, rmat16, 2, "rmat16") && ok;

      // Weighted variant: non-unit vertex and net weights exercise the weighted
      // balance and km1 paths, including net-weight summation during dedup.
      DistGraph rmat_w = make_rmat(12, 12, 5, rank, nranks, true, 64, &fit);
      apply_weights(rmat_w, 7, true);
      apply_net_weights(rmat_w, 9);
      ok = test_roundtrip(dc, rmat_w, "rmat12_weighted", rank) && ok;
      ok = test_coarsen_and_refine(dc, rmat_w, "rmat12_weighted") && ok;
      ok = test_vcycle_and_kway(dc, rmat_w, 4, "rmat12_weighted") && ok;
      rc = ok ? 0 : 1;
    }
  }

  MPI_Finalize();
  return rc;
}

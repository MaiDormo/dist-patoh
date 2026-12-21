#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"
#include "mpi/mpi_dist.hpp"

namespace gpu {

bool gpu_set_device_for_rank(int local_rank) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
  int dev = ((local_rank % count) + count) % count;
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  // Keep a bounded fraction of VRAM cached in the default mempool across ScratchBuf frees
  // to avoid repeated OS page map/unmap stalls without starving persistent/NCCL allocations.
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool != nullptr) {
    size_t free_b = 0, total_b = 0;
    uint64_t thresh = 1ULL << 30;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
      // DevBuf and ScratchBuf share CUDA's default mempool; keep ~87.5% of VRAM reserved
      // (leaving max(4 GiB, total/8) for NCCL/driver) so active graphs avoid OS munmap/mmap
      // thrashing on every cudaStreamSynchronize. OOM paths call trim_all_gpu_pools().
      uint64_t reserve = std::max<uint64_t>(4ULL << 30, (uint64_t)(total_b / 8));
      thresh = (total_b > reserve) ? ((uint64_t)total_b - reserve) : ((uint64_t)total_b / 2);
    }
    if (const char* env = std::getenv("DIST_PATOH_MEMPOOL_MB"); env && env[0]) {
      long long mb = std::atoll(env);
      if (mb >= 0) thresh = (uint64_t)mb << 20;
    }
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
  }
  return true;
}

bool upload_from_host(const DistGraph& h, DeviceDistGraph* d) {
  if (!d) return false;

  DeviceDistGraph tmp;
  tmp.n = h.n;
  tmp.n_orig = h.n_orig;
  tmp.nnets = h.nnets;
  tmp.rank = h.rank;
  tmp.nranks = std::max(1, h.nranks);
  if (h.v0.size() >= (size_t)h.rank + 2) {
    tmp.v_lo = h.v0[(size_t)h.rank];
    tmp.v_hi = h.v0[(size_t)h.rank + 1];
    tmp.loc = std::max(0, tmp.v_hi - tmp.v_lo);
    tmp.has_v_range = true;
  } else {
    tmp.v_lo = 0;
    tmp.v_hi = h.n;
    tmp.loc = std::max(0, h.n);
    tmp.has_v_range = true;
  }
  tmp.has_comm_id = !h.comm_id.empty();
  tmp.hub_cap = h.hub_cap;
  tmp.tau_net = h.tau_net;
  tmp.unit_net_w = h.unit_net_w;

  // Build rank-local metadata for owned nets (works with both flat arrays and DistNetDir)
  int n_owned = (int)h.owned_ids.size();
  std::vector<int> h_owned_w;
  if (!tmp.unit_net_w && n_owned > 0) {
    h_owned_w.resize((size_t)n_owned, 1);
    for (int i = 0; i < n_owned; ++i) h_owned_w[(size_t)i] = h.net_wt(h.owned_ids[(size_t)i]);
  }

  // Flatten jagged CPU hub_pins (vector<vector<int>>) into flat CSR (hub_ptr + hub_data)
  // and extract rank-local hub metadata (hub_w, hub_size, hub_owner)
  std::vector<int64_t> h_hub_ptr;
  std::vector<int> h_hub_data;
  std::vector<int> h_hub_w, h_hub_size, h_hub_owner;
  int n_hubs = (int)h.hub_ids.size();
  if (n_hubs > 0) {
    h_hub_ptr.resize((size_t)n_hubs + 1, 0);
    h_hub_size.resize((size_t)n_hubs, 0);
    h_hub_owner.resize((size_t)n_hubs, 0);
    if (!tmp.unit_net_w) h_hub_w.resize((size_t)n_hubs, 1);
    int64_t total_hp = 0;
    for (int i = 0; i < n_hubs; ++i) {
      total_hp += (i < (int)h.hub_pins.size()) ? (int64_t)h.hub_pins[(size_t)i].size() : 0;
    }
    h_hub_data.reserve((size_t)total_hp);
    const bool use_compact_hub = ((int)h.hub_size_loc.size() == n_hubs &&
                                  (int)h.hub_owner_loc.size() == n_hubs);
    for (int i = 0; i < n_hubs; ++i) {
      int e = h.hub_ids[(size_t)i];
      h_hub_size[(size_t)i] = use_compact_hub ? h.hub_size_loc[(size_t)i] : h.net_sz(e);
      h_hub_owner[(size_t)i] = use_compact_hub ? h.hub_owner_loc[(size_t)i] : h.net_own(e);
      if (!tmp.unit_net_w) h_hub_w[(size_t)i] = h.net_wt(e);
      if (i < (int)h.hub_pins.size()) {
        const auto& pins = h.hub_pins[(size_t)i];
        h_hub_data.insert(h_hub_data.end(), pins.begin(), pins.end());
      }
      h_hub_ptr[(size_t)i + 1] = (int64_t)h_hub_data.size();
    }
  }

  auto upload_loc_slice = [&](const std::vector<int>& src, DevBuf<int>* dst) -> bool {
    if (src.empty()) return true;
    if ((int)src.size() >= tmp.v_hi && tmp.v_lo >= 0) {
      return dst->upload(src.data() + tmp.v_lo, (size_t)tmp.loc);
    }
    if ((int)src.size() == tmp.loc) {
      return dst->upload(src);
    }
    return false;
  };

  bool ok = true;
  ok = ok && tmp.v0.upload(h.v0);
  ok = ok && upload_loc_slice(h.vw, &tmp.vw);
  ok = ok && upload_loc_slice(h.part, &tmp.part);
  ok = ok && upload_loc_slice(h.comm_id, &tmp.comm_id);
  ok = ok && tmp.owned_ids.upload(h.owned_ids);
  ok = ok && tmp.owned_ptr.upload(h.owned_ptr);
  ok = ok && tmp.owned_data.upload(h.owned_data);
  if (!tmp.unit_net_w) ok = ok && tmp.owned_w.upload(h_owned_w);
  ok = ok && tmp.hub_ids.upload(h.hub_ids);
  ok = ok && tmp.hub_ptr.upload(h_hub_ptr);
  ok = ok && tmp.hub_data.upload(h_hub_data);
  if (!tmp.unit_net_w) ok = ok && tmp.hub_w.upload(h_hub_w);
  ok = ok && tmp.hub_size.upload(h_hub_size);
  ok = ok && tmp.hub_owner.upload(h_hub_owner);
  if (!h.inc_ptr.empty()) {
    ok = ok && tmp.inc_ptr.upload(h.inc_ptr);
    ok = ok && tmp.inc_data.upload(h.inc_data);
  }

  tmp.has_ghosts = !h.g0_flat.empty() && h.g0_flat.size() == h.inc_data.size() &&
                   h.g1_flat.size() == h.inc_data.size();
  if (tmp.has_ghosts) {
    ok = ok && tmp.owned_sig0.upload(h.owned_sig0);
    ok = ok && tmp.owned_sig1.upload(h.owned_sig1);
    ok = ok && tmp.hub_sig0.upload(h.hub_sig0);
    ok = ok && tmp.hub_sig1.upload(h.hub_sig1);
    ok = ok && tmp.g0_flat.upload(h.g0_flat);
    ok = ok && tmp.g1_flat.upload(h.g1_flat);
  }

  if (!ok) return false;
  *d = std::move(tmp);
  return true;
}

bool download_to_host(const DeviceDistGraph& d, DistGraph* h, const DeviceComm* dc) {
  if (!h) return false;

  DistGraph tmp;
  tmp.n = d.n;
  tmp.n_orig = d.n_orig;
  tmp.nnets = d.nnets;
  tmp.rank = d.rank;
  tmp.nranks = d.nranks;
  tmp.hub_cap = d.hub_cap;
  tmp.tau_net = d.tau_net;
  tmp.alloc_net_meta(d.nnets, d.nranks, d.unit_net_w);

  std::vector<int> owned_w, hub_w, hub_size, hub_owner;
  std::vector<int64_t> hub_ptr;
  std::vector<int> hub_data;

  std::vector<int> loc_vw, loc_part, loc_comm;
  bool ok = true;
  ok = ok && d.v0.download(tmp.v0);
  ok = ok && d.vw.download(loc_vw);
  ok = ok && d.part.download(loc_part);
  ok = ok && d.comm_id.download(loc_comm);

  auto gather_vtx_arr = [&](const std::vector<int>& loc_in, std::vector<int>* glob_out) -> bool {
    int loc_has = loc_in.empty() ? 0 : 1;
    int any_has = loc_has;
    if (dc && dc->nranks > 1) {
      if (MPI_Allreduce(&loc_has, &any_has, 1, MPI_INT, MPI_MAX, dc->comm) != MPI_SUCCESS) {
        return false;
      }
    }
    if (!any_has) {
      glob_out->clear();
      return true;
    }
    if (!dc || dc->nranks <= 1) {
      *glob_out = loc_in;
      return true;
    }
    if ((int)tmp.v0.size() < dc->nranks + 1) return false;
    std::vector<int> rcnt((size_t)dc->nranks, 0), rdisp((size_t)dc->nranks, 0);
    for (int r = 0; r < dc->nranks; ++r) {
      rdisp[(size_t)r] = tmp.v0[(size_t)r];
      rcnt[(size_t)r] = std::max(0, tmp.v0[(size_t)r + 1] - tmp.v0[(size_t)r]);
    }
    glob_out->assign((size_t)d.n, 0);
    int send_n = rcnt[(size_t)dc->rank];
    if ((int)loc_in.size() != send_n) return false;
    return MPI_Allgatherv(send_n > 0 ? loc_in.data() : nullptr, send_n, MPI_INT, glob_out->data(),
                          rcnt.data(), rdisp.data(), MPI_INT, dc->comm) == MPI_SUCCESS;
  };
  ok = ok && gather_vtx_arr(loc_vw, &tmp.vw);
  ok = ok && gather_vtx_arr(loc_part, &tmp.part);
  ok = ok && gather_vtx_arr(loc_comm, &tmp.comm_id);
  ok = ok && d.owned_ids.download(tmp.owned_ids);
  ok = ok && d.owned_ptr.download(tmp.owned_ptr);
  ok = ok && d.owned_data.download(tmp.owned_data);
  if (!d.unit_net_w) ok = ok && d.owned_w.download(owned_w);
  ok = ok && d.hub_ids.download(tmp.hub_ids);
  ok = ok && d.hub_ptr.download(hub_ptr);
  ok = ok && d.hub_data.download(hub_data);
  if (!d.unit_net_w) ok = ok && d.hub_w.download(hub_w);
  ok = ok && d.hub_size.download(hub_size);
  ok = ok && d.hub_owner.download(hub_owner);
  ok = ok && d.inc_ptr.download(tmp.inc_ptr);
  if (d.inc_data.len > 0) {
    ok = ok && d.inc_data.download(tmp.inc_data);
  } else if (d.inc_loc_net.len > 0 && d.loc_net_gid.len > 0) {
    std::vector<int> h_inc_loc, h_gid;
    ok = ok && d.inc_loc_net.download(h_inc_loc) && d.loc_net_gid.download(h_gid);
    if (ok) {
      tmp.inc_data.resize(h_inc_loc.size(), -1);
      for (size_t j = 0; j < h_inc_loc.size(); ++j) {
        int le = h_inc_loc[j];
        tmp.inc_data[j] = (le >= 0 && le < (int)h_gid.size()) ? h_gid[(size_t)le] : -1;
      }
    }
  }

  if (ok && d.nnets > 0) {
    std::vector<uint32_t> sz_sh((size_t)d.nnets, 0u);
    std::vector<int> own32((size_t)d.nnets, 0);
    std::vector<int> w_all;
    if (!d.unit_net_w) w_all.assign((size_t)d.nnets, 0);

    int n_owned = (int)tmp.owned_ids.size();
    for (int i = 0; i < n_owned; ++i) {
      int e = tmp.owned_ids[(size_t)i];
      if (e >= 0 && e < d.nnets) {
        int len = (i + 1 < (int)tmp.owned_ptr.size())
                      ? (int)(tmp.owned_ptr[(size_t)i + 1] - tmp.owned_ptr[(size_t)i])
                      : 0;
        sz_sh[(size_t)e] = (uint32_t)len & 0x7fffffffu;
        own32[(size_t)e] = d.rank;
        if (!d.unit_net_w && i < (int)owned_w.size()) w_all[(size_t)e] = owned_w[(size_t)i];
      }
    }
    int n_hubs = (int)tmp.hub_ids.size();
    for (int i = 0; i < n_hubs; ++i) {
      int e = tmp.hub_ids[(size_t)i];
      if (e >= 0 && e < d.nnets) {
        uint32_t sz = (i < (int)hub_size.size()) ? ((uint32_t)hub_size[(size_t)i] & 0x7fffffffu) : 0u;
        sz_sh[(size_t)e] = sz | 0x80000000u;
        own32[(size_t)e] = (i < (int)hub_owner.size()) ? hub_owner[(size_t)i] : 0;
        if (!d.unit_net_w && i < (int)hub_w.size()) w_all[(size_t)e] = hub_w[(size_t)i];
      }
    }
    if (dc && dc->nranks > 1) {
      if (MPI_Allreduce(MPI_IN_PLACE, sz_sh.data(), d.nnets, MPI_UINT32_T, MPI_MAX, dc->comm) !=
              MPI_SUCCESS ||
          MPI_Allreduce(MPI_IN_PLACE, own32.data(), d.nnets, MPI_INT, MPI_MAX, dc->comm) !=
              MPI_SUCCESS) {
        ok = false;
      }
      if (ok && !d.unit_net_w &&
          MPI_Allreduce(MPI_IN_PLACE, w_all.data(), d.nnets, MPI_INT, MPI_MAX, dc->comm) !=
              MPI_SUCCESS) {
        ok = false;
      }
    }
    if (ok) {
      tmp.net_size_sharded = std::move(sz_sh);
      for (int e = 0; e < d.nnets; ++e) tmp.set_net_own(e, own32[(size_t)e]);
      if (!d.unit_net_w) {
        for (int e = 0; e < d.nnets; ++e) {
          if (w_all[(size_t)e] <= 0) w_all[(size_t)e] = 1;
        }
        tmp.net_w = std::move(w_all);
      }
    }
  }

  int n_hubs = (int)tmp.hub_ids.size();
  if (ok && n_hubs > 0 && hub_ptr.size() == (size_t)n_hubs + 1) {
    tmp.hub_pins.resize((size_t)n_hubs);
    for (int i = 0; i < n_hubs; ++i) {
      int64_t b = hub_ptr[(size_t)i], e = hub_ptr[(size_t)i + 1];
      tmp.hub_pins[(size_t)i].assign(hub_data.begin() + b, hub_data.begin() + e);
    }
  }

  if (ok && (d.has_ghosts ||
             (d.owned_sig0.len > 0 && d.owned_sig0.len == d.owned_ids.len &&
              d.owned_sig1.len == d.owned_ids.len) ||
             (d.hub_sig0.len > 0 && d.hub_sig0.len == d.hub_ids.len &&
              d.hub_sig1.len == d.hub_ids.len))) {
    ok = ok && d.owned_sig0.download(tmp.owned_sig0);
    ok = ok && d.owned_sig1.download(tmp.owned_sig1);
    ok = ok && d.hub_sig0.download(tmp.hub_sig0);
    ok = ok && d.hub_sig1.download(tmp.hub_sig1);
  }
  if (ok && d.has_ghosts) {
    ok = ok && d.g0_flat.download(tmp.g0_flat);
    ok = ok && d.g1_flat.download(tmp.g1_flat);
    if (ok && !tmp.inc_ptr.empty()) {
      tmp.g_ptr.resize(tmp.inc_ptr.size());
      for (size_t i = 0; i < tmp.inc_ptr.size(); ++i) tmp.g_ptr[i] = tmp.inc_ptr[i];
    }
  }

  if (!ok) return false;
  *h = std::move(tmp);
  return true;
}

}  // namespace gpu

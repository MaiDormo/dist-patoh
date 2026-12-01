#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"
#include "mpi/mpi_dist.hpp"

namespace gpu {

bool gpu_set_device_for_rank(int local_rank) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
  int dev = ((local_rank % count) + count) % count;
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  // Keep default mempool allocations cached across ScratchBuf deallocations
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool != nullptr) {
    uint64_t thresh = UINT64_MAX;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
  }
  return true;
}

bool upload_from_host(const DistGraph& h, DeviceDistGraph* d) {
  if (!d || h.net_dir.active) return false;  // V2 keeps flat net metadata directly in HBM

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
    tmp.loc = h.inc_verts();
  }
  tmp.hub_cap = h.hub_cap;
  tmp.tau_net = h.tau_net;
  tmp.unit_net_w = h.unit_net_w;

  std::vector<int> h_owner((size_t)h.nnets);
  for (int e = 0; e < h.nnets; ++e) h_owner[(size_t)e] = h.net_own(e);

  // Flatten jagged CPU hub_pins (vector<vector<int>>) into flat CSR (hub_ptr + hub_data)
  std::vector<int64_t> h_hub_ptr;
  std::vector<int> h_hub_data;
  int n_hubs = (int)h.hub_ids.size();
  if (n_hubs > 0) {
    h_hub_ptr.resize((size_t)n_hubs + 1, 0);
    int64_t total_hp = 0;
    for (int i = 0; i < n_hubs; ++i) {
      total_hp += (i < (int)h.hub_pins.size()) ? (int64_t)h.hub_pins[(size_t)i].size() : 0;
    }
    h_hub_data.reserve((size_t)total_hp);
    for (int i = 0; i < n_hubs; ++i) {
      if (i < (int)h.hub_pins.size()) {
        const auto& pins = h.hub_pins[(size_t)i];
        h_hub_data.insert(h_hub_data.end(), pins.begin(), pins.end());
      }
      h_hub_ptr[(size_t)i + 1] = (int64_t)h_hub_data.size();
    }
  }

  bool ok = true;
  ok = ok && tmp.v0.upload(h.v0);
  ok = ok && tmp.vw.upload(h.vw);
  ok = ok && tmp.part.upload(h.part);
  ok = ok && tmp.comm_id.upload(h.comm_id);
  ok = ok && tmp.net_size_sharded.upload(h.net_size_sharded);
  ok = ok && tmp.net_owner.upload(h_owner);
  if (!tmp.unit_net_w) ok = ok && tmp.net_w.upload(h.net_w);
  ok = ok && tmp.owned_ids.upload(h.owned_ids);
  ok = ok && tmp.owned_ptr.upload(h.owned_ptr);
  ok = ok && tmp.owned_data.upload(h.owned_data);
  ok = ok && tmp.hub_ids.upload(h.hub_ids);
  ok = ok && tmp.hub_ptr.upload(h_hub_ptr);
  ok = ok && tmp.hub_data.upload(h_hub_data);
  ok = ok && tmp.inc_ptr.upload(h.inc_ptr);
  ok = ok && tmp.inc_data.upload(h.inc_data);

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

bool download_to_host(const DeviceDistGraph& d, DistGraph* h) {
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

  std::vector<int> owners;
  std::vector<int64_t> hub_ptr;
  std::vector<int> hub_data;

  bool ok = true;
  ok = ok && d.v0.download(tmp.v0);
  ok = ok && d.vw.download(tmp.vw);
  ok = ok && d.part.download(tmp.part);
  ok = ok && d.comm_id.download(tmp.comm_id);
  ok = ok && d.net_size_sharded.download(tmp.net_size_sharded);
  ok = ok && d.net_owner.download(owners);
  if (ok) {
    for (int e = 0; e < d.nnets; ++e) tmp.set_net_own(e, owners[(size_t)e]);
  }
  if (!d.unit_net_w) ok = ok && d.net_w.download(tmp.net_w);
  ok = ok && d.owned_ids.download(tmp.owned_ids);
  ok = ok && d.owned_ptr.download(tmp.owned_ptr);
  ok = ok && d.owned_data.download(tmp.owned_data);
  ok = ok && d.hub_ids.download(tmp.hub_ids);
  ok = ok && d.hub_ptr.download(hub_ptr);
  ok = ok && d.hub_data.download(hub_data);
  ok = ok && d.inc_ptr.download(tmp.inc_ptr);
  ok = ok && d.inc_data.download(tmp.inc_data);

  int n_hubs = (int)tmp.hub_ids.size();
  if (ok && n_hubs > 0 && hub_ptr.size() == (size_t)n_hubs + 1) {
    tmp.hub_pins.resize((size_t)n_hubs);
    for (int i = 0; i < n_hubs; ++i) {
      int64_t b = hub_ptr[(size_t)i], e = hub_ptr[(size_t)i + 1];
      tmp.hub_pins[(size_t)i].assign(hub_data.begin() + b, hub_data.begin() + e);
    }
  }

  if (ok && d.has_ghosts) {
    ok = ok && d.owned_sig0.download(tmp.owned_sig0);
    ok = ok && d.owned_sig1.download(tmp.owned_sig1);
    ok = ok && d.hub_sig0.download(tmp.hub_sig0);
    ok = ok && d.hub_sig1.download(tmp.hub_sig1);
    ok = ok && d.g0_flat.download(tmp.g0_flat);
    ok = ok && d.g1_flat.download(tmp.g1_flat);
    if (ok && !tmp.inc_ptr.empty()) {
      tmp.g_ptr.resize(tmp.inc_ptr.size());
      for (size_t i = 0; i < tmp.inc_ptr.size(); ++i) tmp.g_ptr[i] = (int)tmp.inc_ptr[i];
    }
  }

  if (!ok) return false;
  *h = std::move(tmp);
  return true;
}

}  // namespace gpu

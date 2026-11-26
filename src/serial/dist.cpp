#include "serial/dist.hpp"
#include "serial/comm.hpp"
#include "serial/hypergraph.hpp"
#include "serial/lsh_cluster.hpp"

#include <algorithm>
#include <cstdint>

Dist distribute_1d(const Hypergraph& h, int gpus, CommLog* comm, int hub_deg,
                   int hub_size, int nodes) {
  Dist d;
  d.nodes = std::max(1, nodes);
  d.gpus = std::max(1, gpus);
  d.gpus_per_node = std::max(1, d.gpus / d.nodes);
  d.owner.assign(h.nverts, 0);
  d.hub_v.assign(h.nverts, 0);
  d.hub_e.assign(h.nnets, 0);
  d.net_coord.assign(h.nnets, 0);
  d.net_hash_coord.assign(h.nnets, 0);
  d.net_gpu_mask.assign(h.nnets, 0);
  d.net_node_mask.assign(h.nnets, 0);

  int64_t pins = (int64_t)h.v_nets.size();
  int avg_deg = h.nverts > 0 ? (int)(pins / h.nverts) : 0;
  int avg_net = h.nnets > 0 ? (int)(pins / h.nnets) : 0;
  d.hub_deg = hub_deg >= 0 ? hub_deg : std::max(64, 4 * avg_deg);
  d.hub_size = hub_size >= 0 ? hub_size : std::max(64, 4 * avg_net);
  d.hub_pin_cap = d.hub_size;

  for (int v = 0; v < h.nverts; ++v) {
    d.owner[v] = (int)((int64_t)v * d.gpus / std::max(1, h.nverts));
    int deg = h.v_ptr[v + 1] - h.v_ptr[v];
    if (deg >= d.hub_deg) {
      d.hub_v[v] = 1;
      d.n_hub_v++;
    }
  }

  std::vector<int> gpu_cnt(d.gpus, 0);
  std::vector<int> node_cnt(d.nodes, 0);

  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz >= d.hub_size) {
      d.hub_e[e] = 1;
      d.n_hub_e++;
    }

    std::fill(gpu_cnt.begin(), gpu_cnt.end(), 0);
    std::fill(node_cnt.begin(), node_cnt.end(), 0);
    uint64_t gmask = 0;
    uint32_t nmask = 0;

    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int u = h.e_pins[t];
      int g = d.owner[u];
      int nd = d.node_of_gpu(g);
      gpu_cnt[g]++;
      node_cnt[nd]++;
      if (g < 64) gmask |= (1ull << g);
      if (nd < 32) nmask |= (1u << nd);
    }
    d.net_gpu_mask[e] = gmask;
    d.net_node_mask[e] = nmask;

    // Plurality / majority node first, then majority GPU within that node
    int best_node = 0, max_npins = -1;
    for (int nd = 0; nd < d.nodes; ++nd) {
      if (node_cnt[nd] > max_npins) {
        max_npins = node_cnt[nd];
        best_node = nd;
      }
    }
    int best_gpu = best_node * d.gpus_per_node;
    int max_gpupins = -1;
    int g_start = best_node * d.gpus_per_node;
    int g_end = std::min(d.gpus, g_start + d.gpus_per_node);
    for (int g = g_start; g < g_end; ++g) {
      if (gpu_cnt[g] > max_gpupins) {
        max_gpupins = gpu_cnt[g];
        best_gpu = g;
      }
    }
    d.net_coord[e] = best_gpu;
    d.net_hash_coord[e] = (int)((uint64_t)(uint32_t)e * 2654435761ull % (uint64_t)d.gpus);

    if (esz <= d.hub_size) {
      d.short_pins_total += esz;
      int maj_g = d.net_coord[e];
      int maj_nd = d.node_of_gpu(maj_g);
      d.short_pins_gpu_local_maj += gpu_cnt[maj_g];
      d.short_pins_node_local_maj += node_cnt[maj_nd];

      int hash_g = d.net_hash_coord[e];
      int hash_nd = d.node_of_gpu(hash_g);
      d.short_pins_gpu_local_hash += gpu_cnt[hash_g];
      d.short_pins_node_local_hash += node_cnt[hash_nd];
    }
  }

  if (comm) {
    int64_t bytes = pins * 4 + (int64_t)h.nverts * 8 +
                    (int64_t)h.nnets * 4;
    comm->log_distribute_once(bytes);
  }
  return d;
}

Dist contract_dist(const Hypergraph& h_fine, const Dist& d_fine,
                   const Clustering& c, const Hypergraph& h_coarse,
                   CommLog* comm) {
  Dist d;
  d.nodes = d_fine.nodes;
  d.gpus_per_node = d_fine.gpus_per_node;
  d.gpus = d_fine.gpus;
  d.hub_size = d_fine.hub_size;
  d.hub_pin_cap = d_fine.hub_pin_cap;
  d.owner.assign(h_coarse.nverts, 0);
  d.hub_v.assign(h_coarse.nverts, 0);
  d.hub_e.assign(h_coarse.nnets, 0);
  d.net_coord.assign(h_coarse.nnets, 0);
  d.net_hash_coord.assign(h_coarse.nnets, 0);
  d.net_gpu_mask.assign(h_coarse.nnets, 0);
  d.net_node_mask.assign(h_coarse.nnets, 0);

  // Coarse vertex inherits owner of its heaviest fine constituent
  std::vector<int> max_cw(h_coarse.nverts, -1);
  for (int v = 0; v < h_fine.nverts; ++v) {
    int cv = c.fine2coarse[v];
    if (cv < 0 || cv >= h_coarse.nverts) continue;
    int w = h_fine.v_w[v];
    if (w > max_cw[cv]) {
      max_cw[cv] = w;
      d.owner[cv] = d_fine.owner[v];
    }
  }

  int64_t pins = (int64_t)h_coarse.v_nets.size();
  int avg_deg = h_coarse.nverts > 0 ? (int)(pins / h_coarse.nverts) : 0;
  d.hub_deg = std::max(64, 4 * avg_deg);

  for (int cv = 0; cv < h_coarse.nverts; ++cv) {
    int deg = h_coarse.v_ptr[cv + 1] - h_coarse.v_ptr[cv];
    if (deg >= d.hub_deg) {
      d.hub_v[cv] = 1;
      d.n_hub_v++;
    }
  }

  std::vector<int> gpu_cnt(d.gpus, 0);
  std::vector<int> node_cnt(d.nodes, 0);

  for (int e = 0; e < h_coarse.nnets; ++e) {
    int esz = h_coarse.net_size(e);
    if (esz >= d.hub_size) {
      d.hub_e[e] = 1;
      d.n_hub_e++;
    }
    std::fill(gpu_cnt.begin(), gpu_cnt.end(), 0);
    std::fill(node_cnt.begin(), node_cnt.end(), 0);
    uint64_t gmask = 0;
    uint32_t nmask = 0;

    for (int t = h_coarse.e_ptr[e]; t < h_coarse.e_ptr[e + 1]; ++t) {
      int u = h_coarse.e_pins[t];
      int g = d.owner[u];
      int nd = d.node_of_gpu(g);
      gpu_cnt[g]++;
      node_cnt[nd]++;
      if (g < 64) gmask |= (1ull << g);
      if (nd < 32) nmask |= (1u << nd);
    }
    d.net_gpu_mask[e] = gmask;
    d.net_node_mask[e] = nmask;

    int best_node = 0, max_npins = -1;
    for (int nd = 0; nd < d.nodes; ++nd) {
      if (node_cnt[nd] > max_npins) {
        max_npins = node_cnt[nd];
        best_node = nd;
      }
    }
    int best_gpu = best_node * d.gpus_per_node;
    int max_gpupins = -1;
    int g_start = best_node * d.gpus_per_node;
    int g_end = std::min(d.gpus, g_start + d.gpus_per_node);
    for (int g = g_start; g < g_end; ++g) {
      if (gpu_cnt[g] > max_gpupins) {
        max_gpupins = gpu_cnt[g];
        best_gpu = g;
      }
    }
    d.net_coord[e] = best_gpu;
    d.net_hash_coord[e] = (int)((uint64_t)(uint32_t)e * 2654435761ull % (uint64_t)d.gpus);

    if (esz <= d.hub_size) {
      d.short_pins_total += esz;
      int maj_g = d.net_coord[e];
      int maj_nd = d.node_of_gpu(maj_g);
      d.short_pins_gpu_local_maj += gpu_cnt[maj_g];
      d.short_pins_node_local_maj += node_cnt[maj_nd];

      int hash_g = d.net_hash_coord[e];
      int hash_nd = d.node_of_gpu(hash_g);
      d.short_pins_gpu_local_hash += gpu_cnt[hash_g];
      d.short_pins_node_local_hash += node_cnt[hash_nd];
    }
  }

  // Count pin migration from fine owners to coarse owners
  if (comm) {
    int64_t nvlink_mig_bytes = 0;
    int64_t fabric_mig_bytes = 0;
    for (int v = 0; v < h_fine.nverts; ++v) {
      int cv = c.fine2coarse[v];
      if (cv < 0 || cv >= h_coarse.nverts) continue;
      int src_g = d_fine.owner[v];
      int dst_g = d.owner[cv];
      if (src_g == dst_g) continue;
      int deg = h_fine.v_ptr[v + 1] - h_fine.v_ptr[v];
      if (d_fine.node_of_gpu(src_g) == d.node_of_gpu(dst_g)) {
        nvlink_mig_bytes += (int64_t)deg * 4;
      } else {
        fabric_mig_bytes += (int64_t)deg * 4;
      }
    }
    comm->nvlink_bytes += nvlink_mig_bytes;
    comm->fabric_bytes += fabric_mig_bytes;
  }

  return d;
}

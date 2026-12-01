#pragma once

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

// Rebuild local vertex-to-net CSR incidence (`inc_ptr`, `inc_data`) from owned
// + hub nets on GPU. Returns sorted, deduplicated global net IDs per local
// vertex `li in [0, loc)`.
bool device_build_incidence(const DeviceComm& dc, DeviceDistGraph* g);

// Coarsen / contract hypergraph through vertex map `d_map` [g.n], assemble
// sharded hub nets whose global size drops to <= hub_cap, prune inactive nets,
// sync `net_size_sharded`, and optionally rebuild incidence.
bool device_remap_graph(const DeviceComm& dc, const DeviceDistGraph& g, const DevBuf<int>& d_map,
                        int n_new, const DevBuf<int>& d_v0_new, const DevBuf<int>& d_vw_new,
                        bool fanout, bool build_inc, DeviceDistGraph* out);

// Deduplicate parallel owned nets on GPU (summing weights capped at 1e9),
// compact global net IDs across owned + surviving sharded hubs, update
// metadata, and rebuild incidence.
bool device_dedup_compact_nets(const DeviceComm& dc, DeviceDistGraph* g,
                               bool majority_owner = true);

// Global consensus check on whether `g` is small enough (and HBM has enough headroom)
// to replicate onto every rank as a single-rank graph for coarsest-level solving.
bool device_can_replicate_coarsest(const DeviceComm& dc, const DeviceDistGraph& g, int max_n = 8192,
                                   int64_t max_pins = 60000000LL);

// Allgather owned nets and merge sharded hub fragments across `dc` into a complete,
// self-contained 1-rank `DeviceDistGraph` (`rank = 0, nranks = 1, loc = g.n`, all nets
// unified in `out->owned_*`, `out->hub_*` empty) with incidence built on `self_dc`.
bool device_replicate_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                            const DeviceComm& self_dc, DeviceDistGraph* out);

}  // namespace gpu

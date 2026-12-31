#pragma once

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {

// Build a sparse peer-to-peer vertex halo covering all remote vertex GIDs appearing in
// `d_pins_a[0..n_pins_a)` (and optional `d_pins_b[0..n_pins_b)`).
// Symmetric collective across `dc`; zero MPI when `dc.nranks <= 1`.
bool device_halo_build(const DeviceComm& dc, int n, int v_lo, int v_hi, int loc,
                       const DevBuf<int>& d_v0, const int* d_pins_a, int64_t n_pins_a,
                       DeviceVertexHalo* out, const int* d_pins_b = nullptr, int64_t n_pins_b = 0);

// Pull local vertex values `d_loc_in[0..halo.loc)` into `d_ext_out[0..halo.loc + halo.n_ghost)`:
//   d_ext_out[0..loc)           = d_loc_in[0..loc)
//   d_ext_out[loc..loc+n_ghost) = remote owner values for halo.ghost_gid[0..n_ghost)
bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int>& d_loc_in, DevBuf<int>* d_ext_out);
bool device_halo_pull(const DeviceComm& dc, const DeviceVertexHalo& halo,
                      const DevBuf<int64_t>& d_loc_in, DevBuf<int64_t>* d_ext_out);
// 1-byte wire-packed halo pull for int32 labels in [-1, 254] (4x less network traffic than i32).
bool device_halo_pull_u8_i32(const DeviceComm& dc, const DeviceVertexHalo& halo,
                             const DevBuf<int>& d_loc_in, DevBuf<int>* d_ext_out);
// Prio-free 4-byte dense halo pull for Jet (gain, prio) pairs (2x less traffic than i64).
// Zero extra collectives or host syncs; reconstructs prio = dev_mix64(gid, round_seed) on receiver.
bool device_halo_pull_cgp(const DeviceComm& dc, const DeviceVertexHalo& halo, int v_lo,
                          uint64_t round_seed, const int* d_loc_active, const int* d_gains,
                          DevBuf<int64_t>* d_cgp_ext);

// Reverse halo bitwise-OR reduction: ORs local `d_ext_flags[0..loc)` and remote ghost flags
// `d_ext_flags[loc..loc+n_ghost)` back into owners' `d_loc_flags[0..loc)`.
bool device_halo_push_or(const DeviceComm& dc, const DeviceVertexHalo& halo,
                         const DevBuf<uint32_t>& d_ext_flags, DevBuf<uint32_t>* d_loc_flags);
// 1-byte wire-packed reverse halo OR for boolean {0, 1} flags (4x less traffic than uint32_t).
bool device_halo_push_bool_or(const DeviceComm& dc, const DeviceVertexHalo& halo,
                              const DevBuf<uint32_t>& d_ext_flags, DevBuf<uint32_t>* d_loc_flags);

// Sparse dynamic gather by global vertex IDs without any `[n]` allocation.
// Fetches `target_vals[d_query_gid[i]]` from the rank owning each remote GID (or `default_val`
// if out of range `[0..target_n)`). Symmetric collective across `dc`.
bool device_gather_by_gid(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                          int target_loc, const DevBuf<int>& d_target_v0,
                          const DevBuf<int>& d_target_loc, const int* d_query_gid, int n_queries,
                          int default_val, int* d_out_vals);
bool device_gather_by_gid_i64(const DeviceComm& dc, int target_n, int target_v_lo, int target_v_hi,
                              int target_loc, const DevBuf<int>& d_target_v0,
                              const DevBuf<int64_t>& d_target_loc, const int* d_query_gid,
                              int n_queries, int64_t default_val, int64_t* d_out_vals);

// Gather for a gid list that is already sorted, unique, and remote.
bool device_gather_sorted_unique(const DeviceComm& dc, int target_n, int target_v_lo,
                                 int target_v_hi, int target_loc, const DevBuf<int>& d_target_v0,
                                 const DevBuf<int>& d_target_loc, const int* d_uniq_gid, int n_uniq,
                                 int default_val, int* d_out_vals);
bool device_gather_sorted_unique_i64(const DeviceComm& dc, int target_n, int target_v_lo,
                                     int target_v_hi, int target_loc,
                                     const DevBuf<int>& d_target_v0,
                                     const DevBuf<int64_t>& d_target_loc, const int* d_uniq_gid,
                                     int n_uniq, int64_t default_val, int64_t* d_out_vals);

// Build (or reuse cached) dense rank-local net table (`loc_net_gid`, `loc_net_w`,
// `inc_loc_net`, `owned_loc_net`, `hub_loc_net`), sparse boundary-net / sharded-hub
// `alltoallv` exchange plans, and sparse vertex halo (`vtx_halo`).
bool device_ensure_net_plans(const DeviceComm& dc, DeviceDistGraph* g);

// Rebuild local vertex-to-net CSR incidence (`inc_ptr`, `inc_data`) from owned
// + hub nets on GPU, then build rank-local net tables and sparse exchange plans.
bool device_build_incidence(const DeviceComm& dc, DeviceDistGraph* g,
                            bool defer_incidence = false);
// Build the deferred vertex-to-net CSR. No-op when incidence is already real.
bool device_materialize_incidence(const DeviceComm& dc, DeviceDistGraph* g);

// Coarsen / contract hypergraph through rank-local vertex map `d_map_loc` [g.loc], assemble
// sharded hub nets (unsharding those <= hub_cap and re-sharding surviving hubs
// strictly by coarse vertex owner), prune inactive nets, and optionally rebuild incidence.
// `d_vw_new_loc` holds only the coarse vertex weights owned by this rank [new_loc].
bool device_remap_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                        const DevBuf<int>& d_map_loc, int n_new, const DevBuf<int>& d_v0_new,
                        const DevBuf<int>& d_vw_new_loc, bool fanout, bool build_inc,
                        DeviceDistGraph* out, bool locked_direct = false,
                        const DeviceVertexHalo* opt_halo = nullptr);

// Deduplicate parallel owned nets on GPU (summing weights capped at 1e9),
// compact global net IDs across owned + surviving sharded hubs, update
// metadata, and rebuild incidence.
// When owner_nranks > 0, hash fallback and skew checks stay within
// [owner_r_start, owner_r_start + owner_nranks) (for subcomm extraction).
bool device_dedup_compact_nets(const DeviceComm& dc, DeviceDistGraph* g,
                               bool majority_owner = true, bool defer_incidence = false,
                               int owner_r_start = 0, int owner_nranks = -1);

// Global consensus check on whether `g` is small enough (and HBM has enough headroom)
// to replicate onto every rank as a single-rank graph for coarsest-level solving.
bool device_can_replicate_coarsest(const DeviceComm& dc, const DeviceDistGraph& g, int max_n = 8192,
                                   int64_t max_pins = 60000000LL);

// Allgather owned nets and merge sharded hub fragments across `dc` into a complete,
// self-contained 1-rank `DeviceDistGraph` (`rank = 0, nranks = 1, loc = g.n`, all nets
// unified in `out->owned_*`, `out->hub_*` empty) with incidence built on `self_dc`.
bool device_replicate_graph(const DeviceComm& dc, const DeviceDistGraph& g,
                            const DeviceComm& self_dc, DeviceDistGraph* out,
                            bool node0_only = false);

}  // namespace gpu

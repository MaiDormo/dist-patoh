#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct DistGraph;

namespace gpu {

struct DeviceComm;

namespace detail {
void* dev_pool_acquire(const DeviceComm* dc, size_t need_bytes, size_t* out_cap_bytes);
void dev_pool_release(const DeviceComm* dc, void* ptr, size_t cap_bytes);
void trim_all_gpu_pools();
int max_smem_ranks();
void set_max_smem_ranks_override(int limit);
}  // namespace detail

// Select this rank's GPU.
bool gpu_set_device_for_rank(int local_rank);

// Move-only RAII wrapper for a single typed array in GPU HBM
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t len = 0;  // active element count currently stored
  size_t cap = 0;  // allocated capacity in elements (>= len)
  size_t cap_bytes = 0;
  const DeviceComm* pool_dc = nullptr;

  DevBuf() = default;
  explicit DevBuf(const DeviceComm& dc) : pool_dc(&dc) {}
  ~DevBuf() { reset(); }

  // Move-only. Copying is disabled.
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  // Transfer GPU ownership on move.
  DevBuf(DevBuf&& other) noexcept
      : ptr(std::exchange(other.ptr, nullptr)),
        len(std::exchange(other.len, 0)),
        cap(std::exchange(other.cap, 0)),
        cap_bytes(std::exchange(other.cap_bytes, 0)),
        pool_dc(other.pool_dc) {}

  DevBuf& operator=(DevBuf&& other) noexcept {
    if (this != &other) {
      reset();
      ptr = std::exchange(other.ptr, nullptr);
      len = std::exchange(other.len, 0);
      cap = std::exchange(other.cap, 0);
      cap_bytes = std::exchange(other.cap_bytes, 0);
      pool_dc = other.pool_dc;
    }
    return *this;
  }

  void reset() {
    if (ptr) {
      detail::dev_pool_release(pool_dc, ptr, cap_bytes);
    }
    ptr = nullptr;
    len = 0;
    cap = 0;
    cap_bytes = 0;
  }

  // Ensure capacity for at least `n` elements; reuses existing HBM when shrinking (n <= cap)
  bool ensure(size_t n) {
    if (n <= cap) {
      len = n;
      return true;
    }
    reset();
    if (n == 0) return true;
    size_t cb = 0;
    void* p = detail::dev_pool_acquire(pool_dc, n * sizeof(T), &cb);
    if (!p) return false;
    ptr = static_cast<T*>(p);
    len = n;
    cap_bytes = cb;
    cap = cb / sizeof(T);
    return true;
  }

  bool upload(const T* src, size_t n) {
    if (!ensure(n)) return false;
    if (n == 0) return true;
    if (!src || cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
      reset();
      return false;
    }
    return true;
  }

  bool upload(const std::vector<T>& v) { return upload(v.data(), v.size()); }

  bool download(std::vector<T>& out) const {
    if (len == 0) {
      out.clear();
      return true;
    }
    if (!ptr) return false;
    out.resize(len);
    return cudaMemcpy(out.data(), ptr, len * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  int64_t bytes() const { return static_cast<int64_t>(cap * sizeof(T)); }
};

// Cached two-tier (NVLink intra-node -> NIC bridge) schedule for static collectives.
struct TwoTierA2APlan {
  bool built = false;
  int nranks = 0;
  int node_size = 0;
  int num_nodes = 0;
  int node_id = 0;
  int local_rank = 0;
  int64_t glob_sum_elems = 0;
  int64_t total_send = 0;
  int64_t total_mid = 0;
  int64_t total_recv = 0;
  std::vector<int64_t> unit_send_cnt;
  std::vector<int64_t> unit_recv_cnt;
  std::vector<int64_t> s1_sc, s1_sdisp, s1_rc, s1_rdisp;
  std::vector<int64_t> bridge_sc, bridge_sdisp, bridge_rc, bridge_rdisp;
  int t1_chunks = 0;
  int t2_chunks = 0;
  DevBuf<int64_t> d_t1_dst, d_t1_src, d_t2_dst, d_t2_src;

  int64_t device_bytes() const {
    return d_t1_dst.bytes() + d_t1_src.bytes() + d_t2_dst.bytes() + d_t2_src.bytes();
  }
  void reset() {
    built = false;
    nranks = 0;
    node_size = 0;
    num_nodes = 0;
    node_id = 0;
    local_rank = 0;
    glob_sum_elems = 0;
    total_send = 0;
    total_mid = 0;
    total_recv = 0;
    unit_send_cnt.clear();
    unit_recv_cnt.clear();
    s1_sc.clear();
    s1_sdisp.clear();
    s1_rc.clear();
    s1_rdisp.clear();
    bridge_sc.clear();
    bridge_sdisp.clear();
    bridge_rc.clear();
    bridge_rdisp.clear();
    t1_chunks = 0;
    t2_chunks = 0;
    d_t1_dst.reset();
    d_t1_src.reset();
    d_t2_dst.reset();
    d_t2_src.reset();
  }
};

// Remote vertex ids that appear in this rank's nets. ghost_gid is sorted.
// Pull writes ext_out[loc, loc + n_ghost) in that order.
// Push sends ext_flags[loc, loc + n_ghost) back and atomicOrs into the owner's flags.
struct DeviceVertexHalo {
  bool ready = false;
  int loc = 0;
  int n_ghost = 0;
  DevBuf<int> ghost_gid;          // [n_ghost] sorted unique remote vertex GIDs
  std::vector<int64_t> send_cnt;  // [nranks] local vertices requested by each peer
  std::vector<int64_t> recv_cnt;  // [nranks] ghosts owned by each peer
  DevBuf<int> send_loc_idx;       // [sum(send_cnt)] local index li in [0..loc)
  mutable TwoTierA2APlan pull_2t_plan;
  mutable TwoTierA2APlan push_2t_plan;
  // Dirty-only delta cache for device_halo_pull_u8_i32() (1 byte per ghost/send entry).
  mutable DevBuf<uint8_t> part_prev_send;
  mutable DevBuf<uint8_t> part_prev_ghost;
  mutable DevBuf<int64_t> part_sdisp;
  mutable DevBuf<int64_t> part_rdisp;
  mutable int part_cache_state = 0;  // 0=uninit, 1=primed, -1=ineligible
  mutable int part_cache_nranks = 0;
  mutable int part_max_send = 0;

  int64_t device_bytes() const {
    return ghost_gid.bytes() + send_loc_idx.bytes() + pull_2t_plan.device_bytes() +
           push_2t_plan.device_bytes() + part_prev_send.bytes() + part_prev_ghost.bytes() +
           part_sdisp.bytes() + part_rdisp.bytes();
  }
  void reset() {
    ready = false;
    loc = 0;
    n_ghost = 0;
    ghost_gid.reset();
    send_cnt.clear();
    recv_cnt.clear();
    send_loc_idx.reset();
    pull_2t_plan.reset();
    push_2t_plan.reset();
    part_prev_send.reset();
    part_prev_ghost.reset();
    part_sdisp.reset();
    part_rdisp.reset();
    part_cache_state = 0;
    part_cache_nranks = 0;
    part_max_send = 0;
  }
};

// GPU-resident counterpart of CPU DistGraph (one instance per MPI rank / GPU)
struct DeviceDistGraph {
  // --- Graph dimensions & parameters ---
  int n = 0;
  int n_orig = 0;
  int nnets = 0;
  int rank = 0;
  int nranks = 1;
  int v_lo = 0;  // cached host copy of v0[rank]
  int v_hi = 0;  // cached host copy of v0[rank + 1]
  int loc = 0;   // local vertices on this rank: v_hi - v_lo
  bool has_v_range = false;
  bool has_comm_id = false;  // global consensus: true iff comm_id [loc] is active
  int hub_cap = 64;          // nets > hub_cap are sharded across ranks
  int tau_net = 64;          // coarsening cutoff above which nets use sampled scoring
  bool unit_net_w = false;
  bool has_ghosts = false;
  int ghost_bins = 0;

  // --- Rank-local vertex arrays, length loc ---
  DevBuf<int> v0;       // [nranks + 1]
  DevBuf<int> vw;       // [loc]
  DevBuf<int> part;     // [loc] (empty when uninitialized)
  DevBuf<int> comm_id;  // [loc] (empty when !has_comm_id)
  DeviceVertexHalo vtx_halo;

  // --- Small whole nets (size <= hub_cap) owned by this rank ---
  DevBuf<int> owned_ids;
  DevBuf<int64_t> owned_ptr;
  DevBuf<int> owned_data;
  DevBuf<int> owned_w;        // [n_owned] (empty when unit_net_w == true)
  DevBuf<int> owned_loc_net;  // [n_owned] -> dense local net idx in [0..n_loc_nets)

  // --- Sharded hub nets (size > hub_cap), strictly local pins v in [v_lo, v_hi) ---
  DevBuf<int> hub_ids;
  DevBuf<int64_t> hub_ptr;
  DevBuf<int> hub_data;
  DevBuf<int> hub_w;        // [n_hubs] (empty when unit_net_w == true)
  DevBuf<int> hub_size;     // [n_hubs] global pin count (> hub_cap)
  DevBuf<int> hub_owner;    // [n_hubs] owning rank of sharded hub
  DevBuf<int> hub_loc_net;  // [n_hubs] -> dense local net idx in [0..n_loc_nets)

  // --- Local vertex incidence CSR and dense rank-local net table ---
  DevBuf<int64_t> inc_ptr;
  DevBuf<int> inc_data;       // global net IDs incident to local vertices
  DevBuf<int> inc_loc_net;    // [inc_data.len] -> dense local net idx in [0..n_loc_nets)
  // Coarsen skipped the pin exchange. device_bytes() still counts inc_ptr plus inc_loc_net.
  bool inc_deferred = false;
  int64_t inc_accounted_len = 0;
  int64_t inc_byte_shadow = 0;
  int n_loc_nets = 0;         // unique nets touched by this rank (inc U owned U hub)
  DevBuf<int> loc_net_gid;    // [n_loc_nets] sorted unique global net IDs
  DevBuf<int> loc_net_w;      // [n_loc_nets] net weights (empty when unit_net_w == true)

  // --- Precomputed sparse boundary-net push plan (owned -> remote ranks with >=1 pin) ---
  bool has_net_plan = false;
  std::vector<int64_t> net_send_cnt;  // [nranks]
  std::vector<int64_t> net_recv_cnt;  // [nranks]
  DevBuf<int> net_send_owned_idx;     // [sum(net_send_cnt)] -> index into owned_*
  DevBuf<int> net_recv_loc_idx;       // [sum(net_recv_cnt)] -> index into [0..n_loc_nets)
  mutable TwoTierA2APlan net_fwd_2t_plan;

  // --- Precomputed sparse sharded-hub reduction plan (touching ranks <-> hub_owner) ---
  bool has_hub_plan = false;
  bool any_sharded_hubs = false;      // global consensus: true iff any rank has hub_ids.len > 0
  int n_owned_hubs = 0;               // distinct sharded hubs owned by this rank (~S / P)
  std::vector<int64_t> hub_send_cnt;  // [nranks]
  std::vector<int64_t> hub_recv_cnt;  // [nranks]
  DevBuf<int> hub_send_idx;           // [sum(hub_send_cnt)] -> index into hub_*
  DevBuf<int> hub_recv_slot;          // [sum(hub_recv_cnt)] -> index into [0..n_owned_hubs)
  DevBuf<int> owned_hub_gid;          // [n_owned_hubs]
  DevBuf<int> owned_hub_w;            // [n_owned_hubs] (empty when unit_net_w == true)
  DevBuf<int> owned_hub_size;         // [n_owned_hubs]
  mutable TwoTierA2APlan hub_fwd_2t_plan;
  mutable TwoTierA2APlan hub_rev_2t_plan;

  // --- Refinement ghost/sigma partition counts (populated during uncoarsening/refine) ---
  DevBuf<int> owned_sig0, owned_sig1;
  DevBuf<int> hub_sig0, hub_sig1;
  DevBuf<uint8_t> g0_flat, g1_flat;

  int64_t device_bytes() const {
    return v0.bytes() + vw.bytes() + part.bytes() + comm_id.bytes() + vtx_halo.device_bytes() +
           owned_ids.bytes() + owned_ptr.bytes() + owned_data.bytes() + owned_w.bytes() +
           owned_loc_net.bytes() + hub_ids.bytes() + hub_ptr.bytes() + hub_data.bytes() +
           hub_w.bytes() + hub_size.bytes() + hub_owner.bytes() + hub_loc_net.bytes() +
           inc_ptr.bytes() + inc_data.bytes() + inc_loc_net.bytes() + inc_byte_shadow +
           loc_net_gid.bytes() +
           loc_net_w.bytes() + net_send_owned_idx.bytes() + net_recv_loc_idx.bytes() +
           hub_send_idx.bytes() + hub_recv_slot.bytes() + owned_hub_gid.bytes() +
           owned_hub_w.bytes() + owned_hub_size.bytes() + net_fwd_2t_plan.device_bytes() +
           hub_fwd_2t_plan.device_bytes() + hub_rev_2t_plan.device_bytes() + owned_sig0.bytes() +
           owned_sig1.bytes() + hub_sig0.bytes() + hub_sig1.bytes() + g0_flat.bytes() +
           g1_flat.bytes();
  }
};

// Host to GPU transfers for level 0.
// download_to_host with dc rebuilds the global host net metadata.
bool upload_from_host(const DistGraph& h, DeviceDistGraph* d);
bool download_to_host(const DeviceDistGraph& d, DistGraph* h, const DeviceComm* dc = nullptr);

}  // namespace gpu

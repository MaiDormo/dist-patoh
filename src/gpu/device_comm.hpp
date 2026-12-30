#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {

struct DeviceComm;
void device_comm_destroy(DeviceComm* dc);
namespace detail {
void device_comm_moved(const DeviceComm* old_dc, const DeviceComm* new_dc) noexcept;
}  // namespace detail

// Optional per-rank communication and synchronization breakdown (populated when prof_enabled=true).
struct CommProf {
  double ms_nccl_a2a = 0.0;
  double ms_nccl_other = 0.0;
  double ms_mpi_counts = 0.0;
  double ms_mpi_ctrl = 0.0;
  double ms_stream_drain = 0.0;  // Local GPU queue drain synced before MPI/NCCL timers.
  double ms_a2a_pack = 0.0;
  double ms_tt_pack = 0.0;
  double ms_tt_hop1 = 0.0;
  double ms_tt_hop2 = 0.0;
  int64_t a2a_calls = 0;
  int64_t a2a_known_calls = 0;
  int64_t tt_calls = 0;
  int64_t allreduce_calls = 0;
  int64_t allgatherv_calls = 0;
  int64_t bcast_calls = 0;
  int64_t mpi_ctrl_calls = 0;
  int64_t a2a_bytes_sent = 0;
  int64_t a2a_bytes_recv = 0;
  // Per-call total_send byte buckets: [0, 1..4K, 4..64K, 64..256K, 256K..1M, 1..4M, >4M]
  int64_t a2a_hist[7] = {0, 0, 0, 0, 0, 0, 0};

  void note_a2a_bytes(int64_t bytes) {
    int b = 0;
    if (bytes <= 0)
      b = 0;
    else if (bytes <= 4096LL)
      b = 1;
    else if (bytes <= 65536LL)
      b = 2;
    else if (bytes <= 262144LL)
      b = 3;
    else if (bytes <= 1048576LL)
      b = 4;
    else if (bytes <= 4194304LL)
      b = 5;
    else
      b = 6;
    a2a_hist[b] += 1;
  }

  void add(const CommProf& o) {
    ms_nccl_a2a += o.ms_nccl_a2a;
    ms_nccl_other += o.ms_nccl_other;
    ms_mpi_counts += o.ms_mpi_counts;
    ms_mpi_ctrl += o.ms_mpi_ctrl;
    ms_stream_drain += o.ms_stream_drain;
    ms_a2a_pack += o.ms_a2a_pack;
    ms_tt_pack += o.ms_tt_pack;
    ms_tt_hop1 += o.ms_tt_hop1;
    ms_tt_hop2 += o.ms_tt_hop2;
    a2a_calls += o.a2a_calls;
    a2a_known_calls += o.a2a_known_calls;
    tt_calls += o.tt_calls;
    allreduce_calls += o.allreduce_calls;
    allgatherv_calls += o.allgatherv_calls;
    bcast_calls += o.bcast_calls;
    mpi_ctrl_calls += o.mpi_ctrl_calls;
    a2a_bytes_sent += o.a2a_bytes_sent;
    a2a_bytes_recv += o.a2a_bytes_recv;
    for (int i = 0; i < 7; ++i) a2a_hist[i] += o.a2a_hist[i];
  }
};

// Move-only RAII wrapper owning an MPI communicator, CUDA stream, NCCL
// communicators (flat + optional homogeneous two-tier node/bridge), RMA count
// windows, and device buffer pool.
struct DeviceComm {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int nranks = 1;
  cudaStream_t stream = nullptr;
  // Lazy auxiliary compute stream + events for deterministic dual-stream overlap with NCCL.
  mutable cudaStream_t aux_stream = nullptr;
  mutable cudaEvent_t aux_ev_start = nullptr;
  mutable cudaEvent_t aux_ev_done = nullptr;
  ncclComm_t nccl_comm = nullptr;

  // Homogeneous multi-node topology (node_size >= 2, num_nodes >= 2, contiguous ranks)
  MPI_Comm node_comm = MPI_COMM_NULL;
  MPI_Comm bridge_comm = MPI_COMM_NULL;
  ncclComm_t node_nccl = nullptr;
  ncclComm_t bridge_nccl = nullptr;
  int node_id = 0;
  int local_rank = 0;
  int node_size = 1;
  int num_nodes = 1;
  bool homogeneous_nodes = false;

  // Collective routing controls: -1 = auto, 0 = off, 1 = force on
  int rma_counts_mode = -1;
  int two_tier_mode = -1;
  // Move payloads through host memory and MPI instead of NCCL, so several ranks
  // may share one GPU. Peer bytes are classified with node_size.
  bool host_comm = false;
  mutable int64_t host_intra_bytes = 0;
  mutable int64_t host_inter_bytes = 0;
  mutable std::vector<int64_t> host_peer_bytes;
  mutable std::vector<int64_t> host_peer_msgs;

  // Persistent one-sided RMA windows for O(nnz) receive-count exchange
  mutable MPI_Win rma_win = MPI_WIN_NULL;
  mutable int64_t* rma_buf = nullptr;
  mutable MPI_Win rma_bridge_win = MPI_WIN_NULL;
  mutable int64_t* rma_bridge_buf = nullptr;

  // Persistent two-tier device staging slabs (capped, freed on destroy/OOM trim)
  mutable void* tt_s1_send = nullptr;
  mutable size_t tt_s1_send_cap = 0;
  mutable void* tt_s1_recv = nullptr;
  mutable size_t tt_s1_recv_cap = 0;
  mutable void* tt_s2_send = nullptr;
  mutable size_t tt_s2_send_cap = 0;
  mutable void* tt_idx_buf = nullptr;
  mutable size_t tt_idx_buf_cap = 0;
  mutable bool tt_slabs_in_use = false;

  mutable std::vector<std::pair<void*, size_t>> free_pool;

  mutable bool prof_enabled = false;
  mutable CommProf prof;

  void reset_prof() const { prof = CommProf{}; }

  DeviceComm() = default;
  ~DeviceComm() { reset(); }

  DeviceComm(const DeviceComm&) = delete;
  DeviceComm& operator=(const DeviceComm&) = delete;

  DeviceComm(DeviceComm&& other) noexcept
      : comm(std::exchange(other.comm, MPI_COMM_NULL)),
        rank(std::exchange(other.rank, 0)),
        nranks(std::exchange(other.nranks, 1)),
        stream(std::exchange(other.stream, nullptr)),
        aux_stream(std::exchange(other.aux_stream, nullptr)),
        aux_ev_start(std::exchange(other.aux_ev_start, nullptr)),
        aux_ev_done(std::exchange(other.aux_ev_done, nullptr)),
        nccl_comm(std::exchange(other.nccl_comm, nullptr)),
        node_comm(std::exchange(other.node_comm, MPI_COMM_NULL)),
        bridge_comm(std::exchange(other.bridge_comm, MPI_COMM_NULL)),
        node_nccl(std::exchange(other.node_nccl, nullptr)),
        bridge_nccl(std::exchange(other.bridge_nccl, nullptr)),
        node_id(std::exchange(other.node_id, 0)),
        local_rank(std::exchange(other.local_rank, 0)),
        node_size(std::exchange(other.node_size, 1)),
        num_nodes(std::exchange(other.num_nodes, 1)),
        homogeneous_nodes(std::exchange(other.homogeneous_nodes, false)),
        rma_counts_mode(std::exchange(other.rma_counts_mode, -1)),
        two_tier_mode(std::exchange(other.two_tier_mode, -1)),
        host_comm(std::exchange(other.host_comm, false)),
        host_intra_bytes(std::exchange(other.host_intra_bytes, 0)),
        host_inter_bytes(std::exchange(other.host_inter_bytes, 0)),
        host_peer_bytes(std::move(other.host_peer_bytes)),
        host_peer_msgs(std::move(other.host_peer_msgs)),
        rma_win(std::exchange(other.rma_win, MPI_WIN_NULL)),
        rma_buf(std::exchange(other.rma_buf, nullptr)),
        rma_bridge_win(std::exchange(other.rma_bridge_win, MPI_WIN_NULL)),
        rma_bridge_buf(std::exchange(other.rma_bridge_buf, nullptr)),
        tt_s1_send(std::exchange(other.tt_s1_send, nullptr)),
        tt_s1_send_cap(std::exchange(other.tt_s1_send_cap, 0)),
        tt_s1_recv(std::exchange(other.tt_s1_recv, nullptr)),
        tt_s1_recv_cap(std::exchange(other.tt_s1_recv_cap, 0)),
        tt_s2_send(std::exchange(other.tt_s2_send, nullptr)),
        tt_s2_send_cap(std::exchange(other.tt_s2_send_cap, 0)),
        tt_idx_buf(std::exchange(other.tt_idx_buf, nullptr)),
        tt_idx_buf_cap(std::exchange(other.tt_idx_buf_cap, 0)),
        tt_slabs_in_use(std::exchange(other.tt_slabs_in_use, false)),
        free_pool(std::move(other.free_pool)),
        prof_enabled(std::exchange(other.prof_enabled, false)),
        prof(std::exchange(other.prof, CommProf{})) {
    detail::device_comm_moved(&other, this);
  }

  DeviceComm& operator=(DeviceComm&& other) noexcept {
    if (this != &other) {
      reset();
      comm = std::exchange(other.comm, MPI_COMM_NULL);
      rank = std::exchange(other.rank, 0);
      nranks = std::exchange(other.nranks, 1);
      stream = std::exchange(other.stream, nullptr);
      aux_stream = std::exchange(other.aux_stream, nullptr);
      aux_ev_start = std::exchange(other.aux_ev_start, nullptr);
      aux_ev_done = std::exchange(other.aux_ev_done, nullptr);
      nccl_comm = std::exchange(other.nccl_comm, nullptr);
      node_comm = std::exchange(other.node_comm, MPI_COMM_NULL);
      bridge_comm = std::exchange(other.bridge_comm, MPI_COMM_NULL);
      node_nccl = std::exchange(other.node_nccl, nullptr);
      bridge_nccl = std::exchange(other.bridge_nccl, nullptr);
      node_id = std::exchange(other.node_id, 0);
      local_rank = std::exchange(other.local_rank, 0);
      node_size = std::exchange(other.node_size, 1);
      num_nodes = std::exchange(other.num_nodes, 1);
      homogeneous_nodes = std::exchange(other.homogeneous_nodes, false);
      rma_counts_mode = std::exchange(other.rma_counts_mode, -1);
      two_tier_mode = std::exchange(other.two_tier_mode, -1);
      host_comm = std::exchange(other.host_comm, false);
      host_intra_bytes = std::exchange(other.host_intra_bytes, 0);
      host_inter_bytes = std::exchange(other.host_inter_bytes, 0);
      host_peer_bytes = std::move(other.host_peer_bytes);
      host_peer_msgs = std::move(other.host_peer_msgs);
      rma_win = std::exchange(other.rma_win, MPI_WIN_NULL);
      rma_buf = std::exchange(other.rma_buf, nullptr);
      rma_bridge_win = std::exchange(other.rma_bridge_win, MPI_WIN_NULL);
      rma_bridge_buf = std::exchange(other.rma_bridge_buf, nullptr);
      tt_s1_send = std::exchange(other.tt_s1_send, nullptr);
      tt_s1_send_cap = std::exchange(other.tt_s1_send_cap, 0);
      tt_s1_recv = std::exchange(other.tt_s1_recv, nullptr);
      tt_s1_recv_cap = std::exchange(other.tt_s1_recv_cap, 0);
      tt_s2_send = std::exchange(other.tt_s2_send, nullptr);
      tt_s2_send_cap = std::exchange(other.tt_s2_send_cap, 0);
      tt_idx_buf = std::exchange(other.tt_idx_buf, nullptr);
      tt_idx_buf_cap = std::exchange(other.tt_idx_buf_cap, 0);
      tt_slabs_in_use = std::exchange(other.tt_slabs_in_use, false);
      free_pool = std::move(other.free_pool);
      prof_enabled = std::exchange(other.prof_enabled, false);
      prof = std::exchange(other.prof, CommProf{});
      detail::device_comm_moved(&other, this);
    }
    return *this;
  }

  void reset() { device_comm_destroy(this); }
};

// Initialize GPU communicator from an MPI_Comm (must reset() / go out of scope
// before MPI_Finalize). forced_node_size == 0 auto-detects via MPI_COMM_TYPE_SHARED.
bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, int forced_node_size = 0,
                      int rma_counts_mode = -1, int two_tier_mode = -1, bool host_comm = false);

// Lazily create dc.aux_stream + sync events for overlapping independent local GPU compute
// with NCCL transfers on dc.stream.
bool ensure_aux_stream(const DeviceComm& dc);

// NCCL collective operations purely on GPU DevBufs (with np == 1 local copy
// shortcut). Supports int64_t displacements, sparse RMA count windows, and
// homogeneous two-tier (NVLink node_comm -> multi-NIC bridge_comm) routing.
bool device_alltoallv(const DeviceComm& dc, const DevBuf<uint8_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<uint8_t>& recv,
                      std::vector<int64_t>& recv_counts);

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts);

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int>& recv,
                      std::vector<int64_t>& recv_counts);

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int64_t>& recv_counts);

// Alltoallv when recv_counts is already known on every rank.
bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<uint8_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<uint8_t>& recv,
                            TwoTierA2APlan* plan_2t = nullptr, int plan_mult = 1);

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int>& recv,
                            TwoTierA2APlan* plan_2t = nullptr, int plan_mult = 1);

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int64_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int64_t>& recv,
                            TwoTierA2APlan* plan_2t = nullptr, int plan_mult = 1);

bool device_allgatherv_node0(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv);
bool device_allgatherv_node0(const DeviceComm& dc, const DevBuf<int64_t>& send,
                             DevBuf<int64_t>& recv);

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf);
bool device_allreduce_sum(const DeviceComm& dc, DevBuf<double>& buf);

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv);
bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv);

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root);

// Collective all-rank error vote across dc.comm so single-rank OOM/CUDA errors fail cleanly
// instead of deadlocking peer ranks in the next collective.
inline bool all_ranks_ok(const DeviceComm& dc, bool local_ok) {
  int v = local_ok ? 1 : 0;
  if (dc.nranks > 1) {
    int all = v;
    if (MPI_Allreduce(&v, &all, 1, MPI_INT, MPI_MIN, dc.comm) != MPI_SUCCESS) return false;
    return all != 0;
  }
  return v != 0;
}

// Optional GLADIUS_COMM_TRACE=1 per-phase / per-call-site / per-rank tracer.
// Zero-overhead when the env var is unset or "0".
bool comm_trace_enabled();
const char* comm_trace_cur_phase();
const char* comm_trace_cur_tag();
void comm_trace_set_phase(const char* name);
void comm_trace_set_tag(const char* name);
void comm_trace_record_a2a(int64_t sent_b, int64_t recv_b, double ms_a2a, double ms_cnts,
                           bool known);
void comm_trace_record_ctrl(double ms_ctrl);
void comm_trace_record_other(double ms_other, int kind);
void comm_trace_record_phase_ms(const char* name, double ms);
void comm_trace_record_lvl(const char* kind, int lvl, int n, double ms);
void comm_trace_record_mask_stats(int64_t n_sent, int64_t n_zero, int64_t n_one,
                                  int64_t n_two_p_t0, int64_t n_t0, int64_t n_tnz);
void comm_trace_dump_all_ranks(MPI_Comm comm, int rank, int nranks);

struct ScopedCommPhase {
  const char* prev = nullptr;
  const char* cur = nullptr;
  std::chrono::steady_clock::time_point t0;
  bool active = false;
  explicit ScopedCommPhase(const char* name) : cur(name), active(comm_trace_enabled()) {
    if (active) {
      prev = comm_trace_cur_phase();
      comm_trace_set_phase(name);
      t0 = std::chrono::steady_clock::now();
    }
  }
  ~ScopedCommPhase() {
    if (active) {
      double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      comm_trace_record_phase_ms(cur, ms);
      comm_trace_set_phase(prev);
    }
  }
};

struct ScopedCommTag {
  const char* prev = nullptr;
  bool active = false;
  explicit ScopedCommTag(const char* name) : active(comm_trace_enabled()) {
    if (active) {
      prev = comm_trace_cur_tag();
      comm_trace_set_tag(name);
    }
  }
  ~ScopedCommTag() {
    if (active) comm_trace_set_tag(prev);
  }
};

// Zero-overhead RAII timer when dc.prof_enabled is false; measures host MPI control/barrier wait.
struct ScopedMpiCtrlProf {
  const DeviceComm& dc;
  std::chrono::steady_clock::time_point t0;
  bool active;
  explicit ScopedMpiCtrlProf(const DeviceComm& d) : dc(d), active(d.prof_enabled) {
    if (active) t0 = std::chrono::steady_clock::now();
  }
  ~ScopedMpiCtrlProf() {
    if (active) {
      double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      dc.prof.ms_mpi_ctrl += ms;
      dc.prof.mpi_ctrl_calls += 1;
      if (comm_trace_enabled()) comm_trace_record_ctrl(ms);
    }
  }
};

struct ScopedProfToggle {
  const DeviceComm& dc;
  bool prev;
  ScopedProfToggle(const DeviceComm& d, bool enable) : dc(d), prev(d.prof_enabled) {
    dc.prof_enabled = enable;
  }
  ~ScopedProfToggle() { dc.prof_enabled = prev; }
};

}  // namespace gpu

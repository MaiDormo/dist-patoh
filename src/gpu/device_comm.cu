#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_comm_internal.cuh"

namespace {

using namespace gpu::comm_internal;

struct CommTraceEntry {
  int64_t calls = 0;
  int64_t known = 0;
  int64_t sent_b = 0;
  int64_t recv_b = 0;
  double ms_a2a = 0.0;
  double ms_cnts = 0.0;
  double ms_ctrl = 0.0;
  double ms_other = 0.0;
  int64_t ctrl_calls = 0;
  int64_t other_calls = 0;
  int64_t a2a_hist[7] = {0, 0, 0, 0, 0, 0, 0};
};

struct CommTraceLvl {
  std::string kind;
  int lvl = 0;
  int n = 0;
  double ms = 0.0;
};

struct CommTraceState {
  std::mutex mu;
  std::map<std::pair<std::string, std::string>, CommTraceEntry> entries;
  std::map<std::string, double> phase_ms;
  std::vector<CommTraceLvl> lvls;
  int64_t mask_sent = 0;
  int64_t mask_zero = 0;
  int64_t mask_one = 0;
  int64_t mask_two_p_t0 = 0;
  int64_t mask_t0 = 0;
  int64_t mask_tnz = 0;
};

CommTraceState& trace_state() {
  static CommTraceState st;
  return st;
}

thread_local const char* g_trace_phase = "root";
thread_local const char* g_trace_tag = "untagged";

void note_hist_b(int64_t h[7], int64_t bytes) {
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
  h[b] += 1;
}

template <typename T>
bool ensure_devbuf_cb(void* ctx, size_t n, void** out_ptr) {
  auto* buf = static_cast<gpu::DevBuf<T>*>(ctx);
  if (!buf->ensure(n)) return false;
  *out_ptr = buf->ptr;
  return true;
}

bool alltoallv_raw_i64(const gpu::DeviceComm& dc, const void* d_send,
                       const std::vector<int64_t>& send_counts, std::vector<int64_t>& recv_counts,
                       ElemKind kind, bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                       void* recv_ctx, const std::vector<int64_t>* known_recv_counts = nullptr,
                       gpu::TwoTierA2APlan* plan_2t = nullptr, int plan_mult = 1) {
  if ((int)send_counts.size() != dc.nranks) return false;
  size_t esz = elem_bytes(kind);
  if (should_try_two_tier_topo(dc)) {
    if (plan_2t) {
      int mult = std::max(1, plan_mult);
      std::vector<int64_t> unit_send = send_counts;
      if (mult > 1) {
        for (size_t i = 0; i < unit_send.size(); ++i) unit_send[i] /= (int64_t)mult;
      }
      if (!plan_2t->built || plan_2t->nranks != dc.nranks || plan_2t->node_size != dc.node_size ||
          plan_2t->num_nodes != dc.num_nodes || plan_2t->unit_send_cnt != unit_send) {
        if (!compute_two_tier_plan(dc, unit_send, /*compute_glob_sum=*/true, plan_2t)) {
          return false;
        }
      }
      int64_t payload_bytes = plan_2t->glob_sum_elems * (int64_t)mult * (int64_t)esz;
      if (!dc.nccl_comm || dc.two_tier_mode > 0 || payload_bytes >= kTwoTierMinBytes) {
        return exec_two_tier_plan(dc, *plan_2t, mult, d_send, kind, ensure_recv, recv_ctx,
                                  known_recv_counts != nullptr);
      }
    } else {
      bool use_2t = (!dc.nccl_comm || dc.two_tier_mode > 0);
      if (!use_2t) {
        int64_t loc_bytes = 0;
        for (int64_t c : send_counts) loc_bytes += c * (int64_t)esz;
        int64_t glob_bytes = loc_bytes;
        if (dc.nranks > 1) {
          sync_stream_for_prof(dc);
          auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
          if (MPI_Allreduce(&loc_bytes, &glob_bytes, 1, MPI_INT64_T, MPI_SUM, dc.comm) !=
              MPI_SUCCESS) {
            return false;
          }
          if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
        }
        use_2t = (glob_bytes >= kTwoTierMinBytes);
      }
      if (use_2t) {
        return alltoallv_two_tier(dc, d_send, send_counts, recv_counts, kind, ensure_recv, recv_ctx,
                                  known_recv_counts != nullptr);
      }
    }
  }
  bool is_known = (known_recv_counts && (int)known_recv_counts->size() == dc.nranks);
  double ms_cnts_here = 0.0;
  if (is_known) {
    recv_counts = *known_recv_counts;
  } else {
    recv_counts.assign((size_t)dc.nranks, 0);
    sync_stream_for_prof(dc);
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (!exchange_count_blocks_i64(dc.comm, dc.rank, dc.nranks, 1, dc.rma_counts_mode, &dc.rma_win,
                                   &dc.rma_buf, send_counts.data(), send_counts.data(),
                                   recv_counts.data())) {
      return false;
    }
    if (dc.prof_enabled) {
      ms_cnts_here = elapsed_ms(tc0);
      dc.prof.ms_mpi_counts += ms_cnts_here;
    }
  }

  int64_t total_send = 0, total_recv = 0;
  std::vector<int64_t> sdisp, rdisp;
  if (!exclusive_scan_counts_i64(send_counts, &sdisp, &total_send) ||
      !exclusive_scan_counts_i64(recv_counts, &rdisp, &total_recv)) {
    return false;
  }

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total_recv, &d_recv)) return false;
  if (dc.prof_enabled) {
    dc.prof.a2a_calls += 1;
    if (is_known) dc.prof.a2a_known_calls += 1;
    dc.prof.a2a_bytes_sent += total_send * (int64_t)esz;
    dc.prof.a2a_bytes_recv += total_recv * (int64_t)esz;
    dc.prof.note_a2a_bytes(total_send * (int64_t)esz);
  }
  if (total_send == 0 && total_recv == 0) {
    if (dc.prof_enabled && gpu::comm_trace_enabled()) {
      gpu::comm_trace_record_a2a(0, 0, 0.0, ms_cnts_here, is_known);
    }
    return true;
  }

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total_recv * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (dc.host_comm) {
    return host_alltoallv_device(dc, d_send, send_counts, sdisp, total_send, d_recv, recv_counts,
                                 rdisp, total_recv, esz);
  }
  if (!dc.nccl_comm) return false;
  sync_stream_for_prof(dc);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  if (!nccl_p2p_exchange(dc.nccl_comm, dc.stream, dc.rank, dc.nranks, kind, d_send, send_counts,
                         sdisp, d_recv, recv_counts, rdisp)) {
    return false;
  }
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) {
    double ms_a2a_here = elapsed_ms(tn0);
    dc.prof.ms_nccl_a2a += ms_a2a_here;
    if (gpu::comm_trace_enabled()) {
      gpu::comm_trace_record_a2a(total_send * (int64_t)esz, total_recv * (int64_t)esz, ms_a2a_here,
                                 ms_cnts_here, is_known);
    }
  }
  return ok;
}

bool allreduce_raw(const gpu::DeviceComm& dc, void* d_buf, size_t count, ElemKind kind,
                   ncclRedOp_t op) {
  if (count == 0 || dc.nranks <= 1) return true;
  if (!d_buf) return false;
  if (should_use_two_tier_coll(dc)) {
    sync_stream_for_prof(dc);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = allreduce_two_tier(dc, d_buf, count, kind, op);
    if (dc.prof_enabled) {
      if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.allreduce_calls += 1;
    }
    return ok;
  }
  if (dc.host_comm) {
    if (op != ncclSum) return false;
    if (dc.prof_enabled) dc.prof.allreduce_calls += 1;
    return host_allreduce_sum(dc, d_buf, count, kind);
  }
  if (!dc.nccl_comm) return false;
  sync_stream_for_prof(dc);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  bool ok =
      (ncclAllReduce(d_buf, d_buf, count, to_nccl_type(kind), op, dc.nccl_comm, dc.stream) ==
       ncclSuccess);
  if (dc.prof_enabled) {
    if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
    double ms = elapsed_ms(tn0);
    dc.prof.ms_nccl_other += ms;
    dc.prof.allreduce_calls += 1;
    if (gpu::comm_trace_enabled()) gpu::comm_trace_record_other(ms, 1);
  }
  return ok;
}

bool allgatherv_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count, ElemKind kind,
                    bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr), void* recv_ctx) {
  size_t esz = elem_bytes(kind);
  if (send_count > (size_t)std::numeric_limits<int64_t>::max()) return false;
  int64_t sc = (int64_t)send_count;
  std::vector<int64_t> rc((size_t)dc.nranks, 0);
  if (dc.nranks == 1) {
    rc[0] = sc;
  } else {
    sync_stream_for_prof(dc);
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (MPI_Allgather(&sc, 1, MPI_INT64_T, rc.data(), 1, MPI_INT64_T, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    if (dc.prof_enabled) {
      double ms = elapsed_ms(tc0);
      dc.prof.ms_mpi_counts += ms;
      if (gpu::comm_trace_enabled()) gpu::comm_trace_record_a2a(0, 0, 0.0, ms, false);
    }
  }
  int64_t total = 0;
  std::vector<int64_t> rdisp;
  if (!exclusive_scan_counts_i64(rc, &rdisp, &total)) return false;

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (size_t)total, &d_recv)) return false;
  if (dc.prof_enabled) dc.prof.allgatherv_calls += 1;
  if (total == 0) return true;

  if (dc.nranks == 1) {
    return cudaMemcpyAsync(d_recv, d_send, (size_t)total * esz, cudaMemcpyDeviceToDevice,
                           dc.stream) == cudaSuccess &&
           cudaStreamSynchronize(dc.stream) == cudaSuccess;
  }

  if (should_use_two_tier_coll(dc)) {
    sync_stream_for_prof(dc);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = allgatherv_two_tier(dc, d_send, sc, rc, total, kind, d_recv);
    if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
    return ok;
  }

  if (dc.host_comm) {
    return host_dev_allgather_on_comm(dc, dc.comm, dc.rank, dc.nranks, d_send, sc, d_recv, rc,
                                      rdisp, total, esz, 0, 1);
  }
  if (!dc.nccl_comm) return false;
  sync_stream_for_prof(dc);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  ncclDataType_t dtype = to_nccl_type(kind);
  const char* sbytes = static_cast<const char*>(d_send);
  char* rbytes = static_cast<char*>(d_recv);

  if (sc > 0) {
    if (cudaMemcpyAsync(rbytes + (size_t)rdisp[(size_t)dc.rank] * esz, sbytes, (size_t)sc * esz,
                        cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      return false;
    }
  }
  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  for (int r = 0; r < dc.nranks; ++r) {
    if (r == dc.rank) continue;
    if (sc > 0) {
      n_ok =
          n_ok && (ncclSend(sbytes, (size_t)sc, dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
    if (rc[(size_t)r] > 0) {
      n_ok = n_ok && (ncclRecv(rbytes + (size_t)rdisp[(size_t)r] * esz, (size_t)rc[(size_t)r],
                               dtype, r, dc.nccl_comm, dc.stream) == ncclSuccess);
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
  return ok;
}

bool init_nccl_for_comm(MPI_Comm comm, int rank, int nranks, cudaStream_t stream,
                        const gpu::DeviceComm& pool_owner, ncclComm_t* out_nccl) {
  *out_nccl = nullptr;
  if (nranks <= 1) return true;
  ncclUniqueId uid{};
  bool uid_ok = (rank != 0) || (ncclGetUniqueId(&uid) == ncclSuccess);
  if (!check_all_ranks(comm, nranks, uid_ok)) return false;
  if (MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, comm) != MPI_SUCCESS) return false;
  bool init_ok = (ncclCommInitRank(out_nccl, nranks, uid, rank) == ncclSuccess);
  if (!check_all_ranks(comm, nranks, init_ok)) return false;

  gpu::DevBuf<int> d_warm(pool_owner);
  bool w_ok =
      d_warm.ensure((size_t)nranks) &&
      cudaMemsetAsync(d_warm.ptr, 0, (size_t)nranks * sizeof(int), stream) == cudaSuccess &&
      ncclAllReduce(d_warm.ptr, d_warm.ptr, 1, ncclInt32, ncclSum, *out_nccl, stream) ==
          ncclSuccess &&
      ncclGroupStart() == ncclSuccess;
  if (w_ok) {
    int next_r = (rank + 1) % nranks;
    int prev_r = (rank + nranks - 1) % nranks;
    w_ok = (ncclSend(d_warm.ptr, 1, ncclInt32, next_r, *out_nccl, stream) == ncclSuccess) &&
           (ncclRecv(d_warm.ptr + next_r, 1, ncclInt32, prev_r, *out_nccl, stream) ==
            ncclSuccess) &&
           (ncclGroupEnd() == ncclSuccess) && (cudaStreamSynchronize(stream) == cudaSuccess);
  }
  return check_all_ranks(comm, nranks, w_ok);
}

}  // namespace

namespace gpu {

using namespace comm_internal;

void device_comm_destroy(DeviceComm* dc) {
  if (!dc) return;
  std::vector<void*> to_free;
  {
    std::lock_guard<std::mutex> lk(detail::active_comms_mu());
    auto& v = detail::active_comms();
    v.erase(std::remove(v.begin(), v.end(), dc), v.end());
    for (auto& slot : dc->free_pool) {
      if (slot.first) to_free.push_back(slot.first);
    }
    dc->free_pool.clear();
    auto take_slab = [&](void*& ptr, size_t& cap) {
      if (ptr) {
        to_free.push_back(ptr);
        ptr = nullptr;
        cap = 0;
      }
    };
    take_slab(dc->tt_s1_send, dc->tt_s1_send_cap);
    take_slab(dc->tt_s1_recv, dc->tt_s1_recv_cap);
    take_slab(dc->tt_s2_send, dc->tt_s2_send_cap);
    take_slab(dc->tt_idx_buf, dc->tt_idx_buf_cap);
    dc->tt_slabs_in_use = false;
  }
  if (dc->stream && !to_free.empty()) {
    cudaStreamSynchronize(dc->stream);
  }
  if (dc->aux_stream) {
    cudaStreamSynchronize(dc->aux_stream);
  }
  for (void* p : to_free) cudaFree(p);

  if (dc->bridge_nccl) {
    ncclCommDestroy(dc->bridge_nccl);
    dc->bridge_nccl = nullptr;
  }
  if (dc->node_nccl) {
    ncclCommDestroy(dc->node_nccl);
    dc->node_nccl = nullptr;
  }
  if (dc->nccl_comm) {
    ncclCommDestroy(dc->nccl_comm);
    dc->nccl_comm = nullptr;
  }
  if (dc->aux_ev_start) {
    cudaEventDestroy(dc->aux_ev_start);
    dc->aux_ev_start = nullptr;
  }
  if (dc->aux_ev_done) {
    cudaEventDestroy(dc->aux_ev_done);
    dc->aux_ev_done = nullptr;
  }
  if (dc->aux_stream) {
    cudaStreamDestroy(dc->aux_stream);
    dc->aux_stream = nullptr;
  }
  if (dc->stream) {
    cudaStreamDestroy(dc->stream);
    dc->stream = nullptr;
  }

  int finalized = 0;
  MPI_Finalized(&finalized);
  if (!finalized) {
    if (dc->rma_bridge_win != MPI_WIN_NULL) MPI_Win_free(&dc->rma_bridge_win);
    if (dc->rma_bridge_buf) MPI_Free_mem(dc->rma_bridge_buf);
    if (dc->rma_win != MPI_WIN_NULL) MPI_Win_free(&dc->rma_win);
    if (dc->rma_buf) MPI_Free_mem(dc->rma_buf);
    if (dc->bridge_comm != MPI_COMM_NULL) MPI_Comm_free(&dc->bridge_comm);
    if (dc->node_comm != MPI_COMM_NULL) MPI_Comm_free(&dc->node_comm);
    if (dc->comm != MPI_COMM_NULL) MPI_Comm_free(&dc->comm);
  }
  dc->rma_bridge_win = MPI_WIN_NULL;
  dc->rma_bridge_buf = nullptr;
  dc->rma_win = MPI_WIN_NULL;
  dc->rma_buf = nullptr;
  dc->bridge_comm = MPI_COMM_NULL;
  dc->node_comm = MPI_COMM_NULL;
  dc->comm = MPI_COMM_NULL;
  dc->rank = 0;
  dc->nranks = 1;
  dc->node_id = 0;
  dc->local_rank = 0;
  dc->node_size = 1;
  dc->num_nodes = 1;
  dc->homogeneous_nodes = false;
  dc->rma_counts_mode = -1;
  dc->two_tier_mode = -1;
  dc->host_comm = false;
  dc->host_intra_bytes = 0;
  dc->host_inter_bytes = 0;
  dc->host_peer_bytes.clear();
  dc->host_peer_msgs.clear();
}

bool ensure_aux_stream(const DeviceComm& dc) {
  if (dc.aux_stream && dc.aux_ev_start && dc.aux_ev_done) return true;
  if (!dc.aux_stream) {
    if (cudaStreamCreateWithFlags(&dc.aux_stream, cudaStreamNonBlocking) != cudaSuccess) {
      return false;
    }
  }
  if (!dc.aux_ev_start) {
    if (cudaEventCreateWithFlags(&dc.aux_ev_start, cudaEventDisableTiming) != cudaSuccess) {
      return false;
    }
  }
  if (!dc.aux_ev_done) {
    if (cudaEventCreateWithFlags(&dc.aux_ev_done, cudaEventDisableTiming) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool init_device_comm(MPI_Comm parent_comm, DeviceComm* out, int forced_node_size,
                      int rma_counts_mode, int two_tier_mode, bool host_comm) {
  if (!out || parent_comm == MPI_COMM_NULL) return false;
  DeviceComm tmp;
  tmp.rma_counts_mode = rma_counts_mode;
  tmp.two_tier_mode = two_tier_mode;
  tmp.host_comm = host_comm;
  if (MPI_Comm_dup(parent_comm, &tmp.comm) != MPI_SUCCESS) return false;
  MPI_Comm_rank(tmp.comm, &tmp.rank);
  MPI_Comm_size(tmp.comm, &tmp.nranks);

  if (!check_all_ranks(tmp.comm, tmp.nranks, cudaStreamCreate(&tmp.stream) == cudaSuccess)) {
    return false;
  }

  if (tmp.nranks > 1) {
    // Detect homogeneous multi-node topology (or apply forced_node_size for testing).
    if (forced_node_size > 0) {
      if (forced_node_size >= 2 && (tmp.nranks % forced_node_size == 0) &&
          (tmp.nranks / forced_node_size >= 2)) {
        tmp.node_size = forced_node_size;
        tmp.num_nodes = tmp.nranks / forced_node_size;
        tmp.node_id = tmp.rank / forced_node_size;
        tmp.local_rank = tmp.rank % forced_node_size;
        tmp.homogeneous_nodes = true;
      } else {
        tmp.node_size = std::min(tmp.nranks, forced_node_size);
        tmp.num_nodes = (tmp.nranks + tmp.node_size - 1) / tmp.node_size;
        tmp.node_id = tmp.rank / tmp.node_size;
        tmp.local_rank = tmp.rank % tmp.node_size;
        tmp.homogeneous_nodes = false;
      }
    } else {
      MPI_Comm shm = MPI_COMM_NULL;
      if (MPI_Comm_split_type(tmp.comm, MPI_COMM_TYPE_SHARED, tmp.rank, MPI_INFO_NULL, &shm) ==
              MPI_SUCCESS &&
          shm != MPI_COMM_NULL) {
        int shm_rank = 0, shm_size = 1;
        MPI_Comm_rank(shm, &shm_rank);
        MPI_Comm_size(shm, &shm_size);
        int min_sz = shm_size, max_sz = shm_size;
        MPI_Allreduce(MPI_IN_PLACE, &min_sz, 1, MPI_INT, MPI_MIN, tmp.comm);
        MPI_Allreduce(MPI_IN_PLACE, &max_sz, 1, MPI_INT, MPI_MAX, tmp.comm);

        int base_rank = tmp.rank;
        MPI_Bcast(&base_rank, 1, MPI_INT, 0, shm);
        int contig_ok = (min_sz == max_sz && shm_size >= 2 && (tmp.nranks % shm_size == 0) &&
                         (tmp.nranks / shm_size >= 2) && (base_rank % shm_size == 0) &&
                         (tmp.rank == base_rank + shm_rank))
                            ? 1
                            : 0;
        MPI_Allreduce(MPI_IN_PLACE, &contig_ok, 1, MPI_INT, MPI_MIN, tmp.comm);
        MPI_Comm_free(&shm);

        tmp.node_size = shm_size;
        tmp.local_rank = shm_rank;
        if (contig_ok) {
          tmp.num_nodes = tmp.nranks / shm_size;
          tmp.node_id = base_rank / shm_size;
          tmp.homogeneous_nodes = true;
        } else {
          tmp.num_nodes = (shm_size > 0) ? ((tmp.nranks + shm_size - 1) / shm_size) : 1;
          tmp.node_id = (shm_size > 0) ? (tmp.rank / shm_size) : 0;
          tmp.homogeneous_nodes = false;
        }
      }
    }

    const bool need_global_nccl = !tmp.host_comm;
    if (need_global_nccl &&
        !init_nccl_for_comm(tmp.comm, tmp.rank, tmp.nranks, tmp.stream, tmp, &tmp.nccl_comm)) {
      return false;
    }

    const bool want_node_coarsest =
        (std::getenv("DIST_PATOH_NODE_COARSEST") != nullptr &&
         std::atoi(std::getenv("DIST_PATOH_NODE_COARSEST")) != 0);
    if (tmp.homogeneous_nodes && (tmp.two_tier_mode != 0 || want_node_coarsest)) {
      bool split_ok =
          (MPI_Comm_split(tmp.comm, tmp.node_id, tmp.local_rank, &tmp.node_comm) == MPI_SUCCESS) &&
          (MPI_Comm_split(tmp.comm, tmp.local_rank, tmp.node_id, &tmp.bridge_comm) == MPI_SUCCESS);
      if (!check_all_ranks(tmp.comm, tmp.nranks, split_ok)) return false;

      if (!tmp.host_comm) {
        if (!init_nccl_for_comm(tmp.node_comm, tmp.local_rank, tmp.node_size, tmp.stream, tmp,
                                &tmp.node_nccl)) {
          return false;
        }
        if (!init_nccl_for_comm(tmp.bridge_comm, tmp.node_id, tmp.num_nodes, tmp.stream, tmp,
                                &tmp.bridge_nccl)) {
          return false;
        }
      }
    }
  }

  *out = std::move(tmp);
  detail::register_device_comm(out);
  return true;
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<uint8_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<uint8_t>& recv,
                      std::vector<int64_t>& recv_counts) {
  return alltoallv_raw_i64(dc, send.ptr, send_counts, recv_counts, ElemKind::U8,
                           ensure_devbuf_cb<uint8_t>, &recv);
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int>& send_counts, DevBuf<int>& recv,
                      std::vector<int>& recv_counts) {
  std::vector<int64_t> sc64(send_counts.size(), 0);
  for (size_t i = 0; i < send_counts.size(); ++i) sc64[i] = (int64_t)send_counts[i];
  std::vector<int64_t> rc64;
  if (!alltoallv_raw_i64(dc, send.ptr, sc64, rc64, ElemKind::I32, ensure_devbuf_cb<int>, &recv)) {
    return false;
  }
  recv_counts.resize(rc64.size());
  for (size_t i = 0; i < rc64.size(); ++i) {
    if (rc64[i] < 0 || rc64[i] > (int64_t)std::numeric_limits<int>::max()) return false;
    recv_counts[i] = (int)rc64[i];
  }
  return true;
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int>& recv,
                      std::vector<int64_t>& recv_counts) {
  return alltoallv_raw_i64(dc, send.ptr, send_counts, recv_counts, ElemKind::I32,
                           ensure_devbuf_cb<int>, &recv);
}

bool device_alltoallv(const DeviceComm& dc, const DevBuf<int64_t>& send,
                      const std::vector<int64_t>& send_counts, DevBuf<int64_t>& recv,
                      std::vector<int64_t>& recv_counts) {
  return alltoallv_raw_i64(dc, send.ptr, send_counts, recv_counts, ElemKind::I64,
                           ensure_devbuf_cb<int64_t>, &recv);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<uint8_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<uint8_t>& recv,
                            TwoTierA2APlan* plan_2t, int plan_mult) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::U8,
                           ensure_devbuf_cb<uint8_t>, &recv, &recv_counts, plan_2t, plan_mult);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int>& recv,
                            TwoTierA2APlan* plan_2t, int plan_mult) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I32, ensure_devbuf_cb<int>,
                           &recv, &recv_counts, plan_2t, plan_mult);
}

bool device_alltoallv_known(const DeviceComm& dc, const DevBuf<int64_t>& send,
                            const std::vector<int64_t>& send_counts,
                            const std::vector<int64_t>& recv_counts, DevBuf<int64_t>& recv,
                            TwoTierA2APlan* plan_2t, int plan_mult) {
  std::vector<int64_t> rc_tmp;
  return alltoallv_raw_i64(dc, send.ptr, send_counts, rc_tmp, ElemKind::I64,
                           ensure_devbuf_cb<int64_t>, &recv, &recv_counts, plan_2t, plan_mult);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::I32, ncclSum);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<int64_t>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::I64, ncclSum);
}

bool device_allreduce_sum(const DeviceComm& dc, DevBuf<double>& buf) {
  return allreduce_raw(dc, buf.ptr, buf.len, ElemKind::F64, ncclSum);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I32, ensure_devbuf_cb<int>, &recv);
}

bool device_allgatherv(const DeviceComm& dc, const DevBuf<int64_t>& send, DevBuf<int64_t>& recv) {
  return allgatherv_raw(dc, send.ptr, send.len, ElemKind::I64, ensure_devbuf_cb<int64_t>, &recv);
}

namespace {

bool allgatherv_node0_raw(const gpu::DeviceComm& dc, const void* d_send, size_t send_count,
                          ElemKind kind, bool (*ensure_recv)(void* ctx, size_t n, void** out_ptr),
                          void* recv_ctx) {
  if (dc.nranks <= 1 || dc.num_nodes <= 1 || !dc.homogeneous_nodes ||
      dc.node_comm == MPI_COMM_NULL) {
    return allgatherv_raw(dc, d_send, send_count, kind, ensure_recv, recv_ctx);
  }
  const size_t esz = elem_bytes(kind);
  if (send_count > (size_t)std::numeric_limits<int64_t>::max()) return false;
  const int64_t sc = (int64_t)send_count;
  std::vector<int64_t> rc((size_t)(dc.rank == 0 ? dc.nranks : 0), 0);
  {
    sync_stream_for_prof(dc);
    auto tc0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    if (MPI_Gather(&sc, 1, MPI_INT64_T, rc.data(), 1, MPI_INT64_T, 0, dc.comm) != MPI_SUCCESS) {
      return false;
    }
    if (dc.prof_enabled) dc.prof.ms_mpi_counts += elapsed_ms(tc0);
  }
  int64_t total = 0;
  std::vector<int64_t> rdisp;
  if (dc.rank == 0 && !exclusive_scan_counts_i64(rc, &rdisp, &total)) return false;
  if (MPI_Bcast(&total, 1, MPI_INT64_T, 0, dc.node_comm) != MPI_SUCCESS) return false;

  void* d_recv = nullptr;
  if (!ensure_recv(recv_ctx, (dc.node_id == 0) ? (size_t)total : 0, &d_recv)) return false;
  if (dc.prof_enabled) dc.prof.allgatherv_calls += 1;

  if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
  if (dc.host_comm) {
    const int64_t sbytes = sc * (int64_t)esz;
    std::vector<char> hsend((size_t)sbytes);
    if (sbytes > 0 && d_send &&
        cudaMemcpy(hsend.data(), d_send, (size_t)sbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    std::vector<char> hrecv;
    if (dc.rank == 0) {
      hrecv.resize((size_t)total * esz);
      if (sbytes > 0) std::memcpy(hrecv.data() + (size_t)rdisp[0] * esz, hsend.data(), (size_t)sbytes);
      for (int r = 1; r < dc.nranks; ++r) {
        const int64_t rb = rc[(size_t)r] * (int64_t)esz;
        if (rb <= 0) continue;
        char* dst = hrecv.data() + (size_t)rdisp[(size_t)r] * esz;
        int64_t off = 0;
        while (off < rb) {
          const int ch = (int)std::min<int64_t>(1LL << 28, rb - off);
          if (MPI_Recv(dst + off, ch, MPI_BYTE, r, 731, dc.comm, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
            return false;
          }
          off += ch;
        }
      }
      if (total > 0 &&
          cudaMemcpy(d_recv, hrecv.data(), (size_t)total * esz, cudaMemcpyHostToDevice) !=
              cudaSuccess) {
        return false;
      }
      const int64_t tb = total * (int64_t)esz;
      for (int l = 1; l < dc.node_size; ++l) {
        int64_t off = 0;
        while (off < tb) {
          const int ch = (int)std::min<int64_t>(1LL << 28, tb - off);
          if (MPI_Send(hrecv.data() + off, ch, MPI_BYTE, l, 732, dc.node_comm) != MPI_SUCCESS) {
            return false;
          }
          off += ch;
        }
        note_host_peer(dc, l, tb);
      }
    } else {
      if (sbytes > 0) {
        int64_t off = 0;
        while (off < sbytes) {
          const int ch = (int)std::min<int64_t>(1LL << 28, sbytes - off);
          if (MPI_Send(hsend.data() + off, ch, MPI_BYTE, 0, 731, dc.comm) != MPI_SUCCESS) {
            return false;
          }
          off += ch;
        }
        note_host_peer(dc, 0, sbytes);
      }
      if (dc.node_id == 0 && total > 0) {
        const int64_t tb = total * (int64_t)esz;
        hrecv.resize((size_t)tb);
        int64_t off = 0;
        while (off < tb) {
          const int ch = (int)std::min<int64_t>(1LL << 28, tb - off);
          if (MPI_Recv(hrecv.data() + off, ch, MPI_BYTE, 0, 732, dc.node_comm,
                       MPI_STATUS_IGNORE) != MPI_SUCCESS) {
            return false;
          }
          off += ch;
        }
        if (cudaMemcpy(d_recv, hrecv.data(), (size_t)tb, cudaMemcpyHostToDevice) != cudaSuccess) {
          return false;
        }
      }
    }
    return true;
  }

  if (!dc.nccl_comm || !dc.node_nccl) return false;
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  ncclDataType_t dtype = to_nccl_type(kind);
  if (dc.rank == 0 && sc > 0) {
    if (cudaMemcpyAsync(static_cast<char*>(d_recv) + (size_t)rdisp[0] * esz, d_send,
                        (size_t)sc * esz, cudaMemcpyDeviceToDevice, dc.stream) != cudaSuccess) {
      return false;
    }
  }
  if (ncclGroupStart() != ncclSuccess) return false;
  bool n_ok = true;
  if (dc.rank == 0) {
    for (int r = 1; r < dc.nranks; ++r) {
      if (rc[(size_t)r] > 0) {
        n_ok = n_ok && (ncclRecv(static_cast<char*>(d_recv) + (size_t)rdisp[(size_t)r] * esz,
                                 (size_t)rc[(size_t)r], dtype, r, dc.nccl_comm,
                                 dc.stream) == ncclSuccess);
      }
    }
  } else if (sc > 0) {
    n_ok = n_ok && (ncclSend(d_send, (size_t)sc, dtype, 0, dc.nccl_comm, dc.stream) ==
                    ncclSuccess);
  }
  if (ncclGroupEnd() != ncclSuccess || !n_ok) return false;
  if (dc.node_id == 0 && total > 0) {
    if (ncclBroadcast(d_recv, d_recv, (size_t)total, dtype, 0, dc.node_nccl, dc.stream) !=
        ncclSuccess) {
      return false;
    }
  }
  bool ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
  if (dc.prof_enabled) dc.prof.ms_nccl_other += elapsed_ms(tn0);
  return ok;
}

}  // namespace

bool device_allgatherv_node0(const DeviceComm& dc, const DevBuf<int>& send, DevBuf<int>& recv) {
  return allgatherv_node0_raw(dc, send.ptr, send.len, ElemKind::I32, ensure_devbuf_cb<int>, &recv);
}

bool device_allgatherv_node0(const DeviceComm& dc, const DevBuf<int64_t>& send,
                             DevBuf<int64_t>& recv) {
  return allgatherv_node0_raw(dc, send.ptr, send.len, ElemKind::I64, ensure_devbuf_cb<int64_t>,
                              &recv);
}

bool device_broadcast(const DeviceComm& dc, DevBuf<int>& buf, int root) {
  if (buf.len == 0 || dc.nranks <= 1) return true;
  if (!buf.ptr || root < 0 || root >= dc.nranks) return false;
  if (should_use_two_tier_coll(dc)) {
    sync_stream_for_prof(dc);
    auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    bool ok = broadcast_two_tier(dc, buf.ptr, buf.len, root);
    if (dc.prof_enabled) {
      if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
      dc.prof.ms_nccl_other += elapsed_ms(tn0);
      dc.prof.bcast_calls += 1;
    }
    return ok;
  }
  if (dc.host_comm) {
    if (cudaStreamSynchronize(dc.stream) != cudaSuccess) return false;
    std::vector<int> h(buf.len, 0);
    if (dc.rank == root &&
        cudaMemcpy(h.data(), buf.ptr, h.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    size_t off = 0;
    const size_t chunk = 1u << 20;
    while (off < h.size()) {
      const int n = (int)std::min(chunk, h.size() - off);
      if (MPI_Bcast(h.data() + off, n, MPI_INT, root, dc.comm) != MPI_SUCCESS) return false;
      off += (size_t)n;
    }
    if (dc.rank == root) {
      for (int d = 0; d < dc.nranks; ++d) note_host_peer(dc, d, (int64_t)h.size() * (int64_t)sizeof(int));
    }
    if (dc.prof_enabled) dc.prof.bcast_calls += 1;
    return cudaMemcpy(buf.ptr, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  if (!dc.nccl_comm) return false;
  sync_stream_for_prof(dc);
  auto tn0 = dc.prof_enabled ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
  bool ok = (ncclBroadcast(buf.ptr, buf.ptr, buf.len, ncclInt32, root, dc.nccl_comm, dc.stream) ==
             ncclSuccess);
  if (dc.prof_enabled) {
    if (ok) ok = (cudaStreamSynchronize(dc.stream) == cudaSuccess);
    dc.prof.ms_nccl_other += elapsed_ms(tn0);
    dc.prof.bcast_calls += 1;
  }
  return ok;
}

bool comm_trace_enabled() {
  static bool on = []() {
    const char* s = std::getenv("GLADIUS_COMM_TRACE");
    return s && s[0] != '\0' && s[0] != '0';
  }();
  return on;
}

const char* comm_trace_cur_phase() { return g_trace_phase ? g_trace_phase : "root"; }
const char* comm_trace_cur_tag() { return g_trace_tag ? g_trace_tag : "untagged"; }
void comm_trace_set_phase(const char* name) { g_trace_phase = name ? name : "root"; }
void comm_trace_set_tag(const char* name) { g_trace_tag = name ? name : "untagged"; }

void comm_trace_record_a2a(int64_t sent_b, int64_t recv_b, double ms_a2a, double ms_cnts,
                           bool known) {
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  auto& e = st.entries[{comm_trace_cur_phase(), comm_trace_cur_tag()}];
  e.calls += 1;
  if (known) e.known += 1;
  e.sent_b += sent_b;
  e.recv_b += recv_b;
  e.ms_a2a += ms_a2a;
  e.ms_cnts += ms_cnts;
  note_hist_b(e.a2a_hist, sent_b);
}

void comm_trace_record_ctrl(double ms_ctrl) {
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  auto& e = st.entries[{comm_trace_cur_phase(), comm_trace_cur_tag()}];
  e.ms_ctrl += ms_ctrl;
  e.ctrl_calls += 1;
}

void comm_trace_record_other(double ms_other, int /*kind*/) {
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  auto& e = st.entries[{comm_trace_cur_phase(), comm_trace_cur_tag()}];
  e.ms_other += ms_other;
  e.other_calls += 1;
}

void comm_trace_record_phase_ms(const char* name, double ms) {
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  st.phase_ms[name ? name : "root"] += ms;
}

void comm_trace_record_lvl(const char* kind, int lvl, int n, double ms) {
  if (!comm_trace_enabled()) return;
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  st.lvls.push_back(CommTraceLvl{kind ? kind : "?", lvl, n, ms});
}

void comm_trace_record_mask_stats(int64_t n_sent, int64_t n_zero, int64_t n_one,
                                  int64_t n_two_p_t0, int64_t n_t0, int64_t n_tnz) {
  auto& st = trace_state();
  std::lock_guard<std::mutex> lk(st.mu);
  st.mask_sent += n_sent;
  st.mask_zero += n_zero;
  st.mask_one += n_one;
  st.mask_two_p_t0 += n_two_p_t0;
  st.mask_t0 += n_t0;
  st.mask_tnz += n_tnz;
}

void comm_trace_dump_all_ranks(MPI_Comm comm, int rank, int nranks) {
  if (!comm_trace_enabled()) return;
  auto& st = trace_state();
  for (int r = 0; r < nranks; ++r) {
    if (nranks > 1) MPI_Barrier(comm);
    if (rank != r) continue;
    std::lock_guard<std::mutex> lk(st.mu);
    std::printf("TRACE_PHASE r=%d", rank);
    for (const auto& kv : st.phase_ms) {
      std::printf(" %s=%.1f", kv.first.c_str(), kv.second);
    }
    std::printf("\n");
    double tot_sent = 0, tot_a2a = 0, tot_cnts = 0, tot_ctrl = 0;
    std::vector<std::pair<std::pair<std::string, std::string>, CommTraceEntry>> rows(
        st.entries.begin(), st.entries.end());
    for (const auto& kv : rows) {
      tot_sent += (double)kv.second.sent_b / 1048576.0;
      tot_a2a += kv.second.ms_a2a;
      tot_cnts += kv.second.ms_cnts;
      tot_ctrl += kv.second.ms_ctrl;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      if (a.second.sent_b != b.second.sent_b) return a.second.sent_b > b.second.sent_b;
      return (a.second.ms_a2a + a.second.ms_cnts + a.second.ms_ctrl) >
             (b.second.ms_a2a + b.second.ms_cnts + b.second.ms_ctrl);
    });
    std::printf("TRACE_SUM r=%d sent_mb=%.1f ms_a2a=%.1f ms_cnts=%.1f ms_ctrl=%.1f\n", rank,
                tot_sent, tot_a2a, tot_cnts, tot_ctrl);
    int limit = std::min<int>((int)rows.size(), 30);
    for (int i = 0; i < limit; ++i) {
      const auto& key = rows[i].first;
      const auto& e = rows[i].second;
      double smb = (double)e.sent_b / 1048576.0;
      double rmb = (double)e.recv_b / 1048576.0;
      if (smb < 0.05 && rmb < 0.05 && e.ms_a2a < 1.0 && e.ms_cnts < 1.0 && e.ms_ctrl < 5.0) {
        continue;
      }
      std::printf(
          "  TRACE_SITE r=%d phase=%s tag=%s calls=%lld(k=%lld) sent_mb=%.1f recv_mb=%.1f "
          "ms_a2a=%.1f ms_cnts=%.1f ms_ctrl=%.1f ctrl_n=%lld ms_oth=%.1f "
          "h=[%lld,%lld,%lld,%lld,%lld,%lld,%lld]\n",
          rank, key.first.c_str(), key.second.c_str(), (long long)e.calls, (long long)e.known, smb,
          rmb, e.ms_a2a, e.ms_cnts, e.ms_ctrl, (long long)e.ctrl_calls, e.ms_other,
          (long long)e.a2a_hist[0], (long long)e.a2a_hist[1], (long long)e.a2a_hist[2],
          (long long)e.a2a_hist[3], (long long)e.a2a_hist[4], (long long)e.a2a_hist[5],
          (long long)e.a2a_hist[6]);
    }
    if (st.mask_sent > 0) {
      std::printf(
          "  TRACE_MASK_HT r=%d sent=%lld zero=%lld one_p=%lld two_p_t0=%lld t0=%lld tnz=%lld "
          "pct_t0=%.1f pct_1p=%.1f pct_2p_t0=%.1f\n",
          rank, (long long)st.mask_sent, (long long)st.mask_zero, (long long)st.mask_one,
          (long long)st.mask_two_p_t0, (long long)st.mask_t0, (long long)st.mask_tnz,
          100.0 * (double)st.mask_t0 / (double)st.mask_sent,
          100.0 * (double)st.mask_one / (double)st.mask_sent,
          100.0 * (double)st.mask_two_p_t0 / (double)st.mask_sent);
    }
    if (!st.lvls.empty()) {
      std::printf("  TRACE_LVLS r=%d", rank);
      for (const auto& lv : st.lvls) {
        if (lv.ms >= 80.0) {
          std::printf(" %s%d(n=%d)=%.0f", lv.kind.c_str(), lv.lvl, lv.n, lv.ms);
        }
      }
      std::printf("\n");
    }
    std::fflush(stdout);
    st.entries.clear();
    st.phase_ms.clear();
    st.lvls.clear();
    st.mask_sent = st.mask_zero = st.mask_one = st.mask_two_p_t0 = st.mask_t0 = st.mask_tnz = 0;
  }
  if (nranks > 1) MPI_Barrier(comm);
}

}  // namespace gpu

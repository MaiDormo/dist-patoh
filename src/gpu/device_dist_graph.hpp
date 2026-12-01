#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct DistGraph;  // forward-declare CPU graph so MPI headers stay out of this header

namespace gpu {

struct DeviceComm;

namespace detail {
void* dev_pool_acquire(const DeviceComm* dc, size_t need_bytes, size_t* out_cap_bytes);
void dev_pool_release(const DeviceComm* dc, void* ptr, size_t cap_bytes);
}  // namespace detail

// Pick one GPU per MPI rank cleanly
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

  // Disallow copies so two DevBuf instances can never double-free the same GPU pointer
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  // Transfer GPU ownership on move (required for storing DeviceDistGraph inside std::vector)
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
      if (pool_dc) {
        detail::dev_pool_release(pool_dc, ptr, cap_bytes);
      } else {
        cudaFree(ptr);
      }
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
  int hub_cap = 64;  // nets > hub_cap are sharded across ranks
  int tau_net = 64;  // coarsening cutoff above which nets use sampled scoring
  bool unit_net_w = false;
  bool has_ghosts = false;
  int ghost_bins = 0;

  // --- Global & vertex-level arrays ---
  DevBuf<int> v0;                     // [nranks + 1]
  DevBuf<int> vw;                     // [n]
  DevBuf<int> part;                   // [n]
  DevBuf<int> comm_id;                // [n]
  DevBuf<uint32_t> net_size_sharded;  // [nnets] low 31 bits = size, bit 31 = sharded
  DevBuf<int> net_owner;              // [nnets]
  DevBuf<int> net_w;                  // [nnets] (empty when unit_net_w == true)

  // --- Small whole nets (size <= hub_cap) owned by this rank ---
  DevBuf<int> owned_ids;
  DevBuf<int64_t> owned_ptr;
  DevBuf<int> owned_data;

  // --- Sharded hub nets (size > hub_cap), flattened from DistGraph::hub_pins ---
  DevBuf<int> hub_ids;
  DevBuf<int64_t> hub_ptr;
  DevBuf<int> hub_data;

  // --- Local vertex incidence CSR (maps local vertex li -> global net IDs) ---
  DevBuf<int64_t> inc_ptr;
  DevBuf<int> inc_data;

  // --- Refinement ghost/sigma partition counts (populated during uncoarsening/refine) ---
  DevBuf<int> owned_sig0, owned_sig1;
  DevBuf<int> hub_sig0, hub_sig1;
  DevBuf<uint8_t> g0_flat, g1_flat;

  int64_t device_bytes() const {
    return v0.bytes() + vw.bytes() + part.bytes() + comm_id.bytes() + net_size_sharded.bytes() +
           net_owner.bytes() + net_w.bytes() + owned_ids.bytes() + owned_ptr.bytes() +
           owned_data.bytes() + hub_ids.bytes() + hub_ptr.bytes() + hub_data.bytes() +
           inc_ptr.bytes() + inc_data.bytes() + owned_sig0.bytes() + owned_sig1.bytes() +
           hub_sig0.bytes() + hub_sig1.bytes() + g0_flat.bytes() + g1_flat.bytes();
  }
};

// Host <-> GPU transfers (used for initial Level-0 ingestion and parity checks)
bool upload_from_host(const DistGraph& h, DeviceDistGraph* d);
bool download_to_host(const DeviceDistGraph& d, DistGraph* h);

}  // namespace gpu

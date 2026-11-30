#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct DistGraph;  // forward-declare CPU graph so MPI headers stay out of this header

namespace gpu {

// Low-level CUDA memory & device hooks implemented in device_dist_graph.cu
// (and stubbed out in device_graph_stub.cpp when building with USE_CUDA=OFF)
bool gpu_set_device_for_rank(int local_rank);
bool gpu_alloc(void** ptr, size_t bytes);
void gpu_free(void* ptr);
bool gpu_h2d(void* dst, const void* src, size_t bytes);
bool gpu_d2h(void* dst, const void* src, size_t bytes);

// Move-only RAII wrapper for a single typed array in GPU HBM
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t len = 0;  // active element count currently stored
  size_t cap = 0;  // allocated capacity in elements (>= len)

  DevBuf() = default;
  ~DevBuf() { reset(); }

  // Disallow copies so two DevBuf instances can never own and double-free the same GPU pointer
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  // Transfer GPU ownership on move (required for storing DeviceDistGraph inside std::vector)
  // std::exchange steals the pointer/sizes while nulling out `other` so its destructor frees
  // nothing
  DevBuf(DevBuf&& other) noexcept
      : ptr(std::exchange(other.ptr, nullptr)),
        len(std::exchange(other.len, 0)),
        cap(std::exchange(other.cap, 0)) {}

  DevBuf& operator=(DevBuf&& other) noexcept {
    if (this != &other) {
      reset();  // free our old HBM allocation before taking ownership from `other`
      ptr = std::exchange(other.ptr, nullptr);
      len = std::exchange(other.len, 0);
      cap = std::exchange(other.cap, 0);
    }
    return *this;
  }

  // Explicitly release HBM allocation and reset metadata
  void reset() {
    if (ptr) gpu_free(ptr);
    ptr = nullptr;
    len = 0;
    cap = 0;
  }

  // Ensure capacity for at least `n` elements; reuses existing HBM when shrinking (`n <= cap`)
  bool ensure(size_t n) {
    if (n <= cap) {
      len = n;
      return true;
    }
    reset();
    if (n == 0) return true;
    void* raw = nullptr;
    if (!gpu_alloc(&raw, n * sizeof(T))) return false;
    ptr = static_cast<T*>(raw);
    len = n;
    cap = n;
    return true;
  }

  // Allocate (if needed) and copy `n` elements from host memory to GPU
  bool upload(const T* src, size_t n) {
    if (!ensure(n)) return false;
    if (n == 0) return true;
    if (!src) {
      reset();
      return false;
    }
    if (!gpu_h2d(ptr, src, n * sizeof(T))) {
      reset();
      return false;
    }
    return true;
  }

  bool upload(const std::vector<T>& v) { return upload(v.data(), v.size()); }

  // Copy `len` elements back from GPU into `out` (clears `out` if buffer is logically empty)
  bool download(std::vector<T>& out) const {
    if (len == 0) {
      out.clear();
      return true;
    }
    if (!ptr) return false;
    out.resize(len);
    return gpu_d2h(out.data(), ptr, len * sizeof(T));
  }

  // Actual HBM footprint reserved by this buffer
  int64_t bytes() const { return static_cast<int64_t>(cap * sizeof(T)); }
};

// GPU-resident counterpart of CPU DistGraph (one instance per MPI rank / GPU)
struct DeviceDistGraph {
  // --- Graph dimensions & parameters ---
  int n = 0;         // global vertex count
  int n_orig = 0;    // original finest-level vertex count |V_0|
  int nnets = 0;     // global hyperedge count
  int rank = 0;      // MPI rank owning this shard
  int nranks = 1;    // total MPI ranks
  int loc = 0;       // local vertices on this rank: v0[rank + 1] - v0[rank]
  int hub_cap = 64;  // nets > hub_cap are sharded across ranks instead of owned whole
  int tau_net = 64;  // coarsening cutoff above which nets use sampled scoring
  bool unit_net_w = false;
  bool has_ghosts = false;

  // --- Global & vertex-level arrays ---
  DevBuf<int> v0;                     // [nranks + 1] rank vertex range offsets
  DevBuf<int> vw;                     // [n] vertex weights
  DevBuf<int> part;                   // [n] partition labels (empty until fold/refine)
  DevBuf<int> comm_id;                // [n] optional Louvain community labels
  DevBuf<uint32_t> net_size_sharded;  // [nnets] low 31 bits = net size, bit 31 = sharded flag
  DevBuf<int> net_owner;              // [nnets] owning rank for small nets
  DevBuf<int> net_w;                  // [nnets] net weights (empty when unit_net_w == true)

  // --- Small whole nets (size <= hub_cap) owned by this rank ---
  DevBuf<int> owned_ids;      // [n_owned] global net IDs
  DevBuf<int64_t> owned_ptr;  // [n_owned + 1] CSR offsets into owned_data
  DevBuf<int> owned_data;     // [n_owned_pins] global vertex IDs (pins)

  // --- Sharded hub nets (size > hub_cap), flattened from DistGraph::hub_pins ---
  DevBuf<int> hub_ids;      // [n_hubs] global hub net IDs
  DevBuf<int64_t> hub_ptr;  // [n_hubs + 1] CSR offsets into hub_data
  DevBuf<int> hub_data;     // [n_hub_pins] local vertex pins only

  // --- Local vertex incidence CSR (maps local vertex li -> global net IDs) ---
  DevBuf<int64_t> inc_ptr;  // [loc + 1] CSR offsets into inc_data
  DevBuf<int> inc_data;     // [n_inc_pins] incident global net IDs

  // --- Refinement ghost/sigma partition counts (populated during uncoarsening/refine) ---
  DevBuf<int> owned_sig0, owned_sig1;  // exact part 0 / part 1 counts for owned small nets
  DevBuf<int> hub_sig0, hub_sig1;      // exact global part 0 / part 1 counts for sharded hubs
  DevBuf<uint8_t> g0_flat, g1_flat;    // saturated 1-byte ghost counts aligned with inc_data

  int64_t device_bytes() const {
    return v0.bytes() + vw.bytes() + part.bytes() + comm_id.bytes() + net_size_sharded.bytes() +
           net_owner.bytes() + net_w.bytes() + owned_ids.bytes() + owned_ptr.bytes() +
           owned_data.bytes() + hub_ids.bytes() + hub_ptr.bytes() + hub_data.bytes() +
           inc_ptr.bytes() + inc_data.bytes() + owned_sig0.bytes() + owned_sig1.bytes() +
           hub_sig0.bytes() + hub_sig1.bytes() + g0_flat.bytes() + g1_flat.bytes();
  }
};

// Allocate/copy CPU DistGraph -> GPU DeviceDistGraph (atomically swaps into *d on success)
bool upload_from_host(const DistGraph& h, DeviceDistGraph* d);

// Copy GPU DeviceDistGraph -> fresh CPU DistGraph (used by parity tests)
bool download_to_host(const DeviceDistGraph& d, DistGraph* h);

}  // namespace gpu

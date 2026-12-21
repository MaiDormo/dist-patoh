#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <vector>

#include "gpu/device_comm_internal.cuh"

namespace gpu {

namespace detail {

constexpr size_t kMaxDevPoolBytes = 4ULL << 30;
constexpr size_t kSmallPoolAcceptBytes = 64ULL << 10;

std::mutex& active_comms_mu() {
  static std::mutex mu;
  return mu;
}

std::vector<const DeviceComm*>& active_comms() {
  static std::vector<const DeviceComm*> v;
  return v;
}

void register_device_comm(const DeviceComm* dc) {
  if (!dc) return;
  std::lock_guard<std::mutex> lk(active_comms_mu());
  auto& v = active_comms();
  if (std::find(v.begin(), v.end(), dc) == v.end()) v.push_back(dc);
}

bool is_registered_locked(const DeviceComm* dc) {
  if (!dc) return false;
  const auto& v = active_comms();
  return std::find(v.begin(), v.end(), dc) != v.end();
}

void device_comm_moved(const DeviceComm* old_dc, const DeviceComm* new_dc) noexcept {
  if (!old_dc || !new_dc || old_dc == new_dc) return;
  try {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    auto& v = active_comms();
    auto it = std::find(v.begin(), v.end(), old_dc);
    if (it != v.end()) {
      *it = new_dc;
    }
  } catch (...) {
  }
}

void trim_all_gpu_pools() {
  std::vector<void*> to_free;
  std::vector<cudaStream_t> streams;
  {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    for (const DeviceComm* c : active_comms()) {
      if (!c) continue;
      if (c->stream) streams.push_back(c->stream);
      for (auto& slot : c->free_pool) {
        if (slot.first) to_free.push_back(slot.first);
      }
      c->free_pool.clear();
      if (!c->tt_slabs_in_use) {
        auto take_slab = [&](void*& ptr, size_t& cap) {
          if (ptr) {
            to_free.push_back(ptr);
            ptr = nullptr;
            cap = 0;
          }
        };
        take_slab(c->tt_s1_send, c->tt_s1_send_cap);
        take_slab(c->tt_s1_recv, c->tt_s1_recv_cap);
        take_slab(c->tt_s2_send, c->tt_s2_send_cap);
        take_slab(c->tt_idx_buf, c->tt_idx_buf_cap);
      }
    }
  }
  for (cudaStream_t st : streams) {
    if (st) cudaStreamSynchronize(st);
  }
  for (void* p : to_free) cudaFreeAsync(p, 0);
  int dev = 0;
  cudaMemPool_t pool = nullptr;
  if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
      pool != nullptr) {
    cudaMemPoolTrimTo(pool, 0);
  }
}

void* dev_pool_acquire(const DeviceComm* dc, size_t need_bytes, size_t* out_cap_bytes) {
  if (out_cap_bytes) *out_cap_bytes = 0;
  if (need_bytes == 0) return nullptr;

  bool use_pool = false;
  size_t alloc_bytes = (need_bytes < 4096ULL) ? 4096ULL : ((need_bytes + 255ULL) & ~255ULL);
  size_t max_accept = std::max<size_t>(alloc_bytes * 2ULL, kSmallPoolAcceptBytes);
  void* evicted = nullptr;
  int rank_tag = -1;

  if (dc) {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    if (is_registered_locked(dc)) {
      use_pool = true;
      rank_tag = dc->rank;
      auto& pool = dc->free_pool;
      int best = -1;
      for (int i = 0; i < (int)pool.size(); ++i) {
        size_t cb = pool[(size_t)i].second;
        if (cb >= alloc_bytes && cb <= max_accept &&
            (best < 0 || cb < pool[(size_t)best].second)) {
          best = i;
        }
      }
      if (best >= 0) {
        void* p = pool[(size_t)best].first;
        size_t cb = pool[(size_t)best].second;
        pool[(size_t)best] = pool.back();
        pool.pop_back();
        if (out_cap_bytes) *out_cap_bytes = cb;
        return p;
      }
      if (pool.size() >= 64) {
        int smallest = 0;
        for (int i = 1; i < (int)pool.size(); ++i) {
          if (pool[(size_t)i].second < pool[(size_t)smallest].second) smallest = i;
        }
        evicted = pool[(size_t)smallest].first;
        pool[(size_t)smallest] = pool.back();
        pool.pop_back();
      }
    }
  }
  cudaStream_t alloc_st = (use_pool && dc && dc->stream) ? dc->stream : 0;
  if (evicted) cudaFreeAsync(evicted, alloc_st);

  size_t req_bytes = use_pool ? alloc_bytes : need_bytes;
  void* p = nullptr;
  cudaError_t err = cudaMallocAsync(&p, req_bytes, alloc_st);
  if (err != cudaSuccess) {
    cudaGetLastError();
    trim_all_gpu_pools();
    err = cudaMallocAsync(&p, req_bytes, alloc_st);
    if (err != cudaSuccess) {
      size_t f_b = 0, t_b = 0;
      cudaMemGetInfo(&f_b, &t_b);
      if (use_pool) {
        std::fprintf(stderr,
                     "[gpu r%d OOM] cudaMallocAsync(%.1f MiB) failed (%s), free=%.1f/%.1f MiB\n",
                     rank_tag, (double)req_bytes / (1024.0 * 1024.0), cudaGetErrorString(err),
                     (double)f_b / (1024.0 * 1024.0), (double)t_b / (1024.0 * 1024.0));
      } else {
        std::fprintf(stderr,
                     "[gpu OOM] cudaMallocAsync(%.1f MiB) failed (%s), free=%.1f/%.1f MiB\n",
                     (double)req_bytes / (1024.0 * 1024.0), cudaGetErrorString(err),
                     (double)f_b / (1024.0 * 1024.0), (double)t_b / (1024.0 * 1024.0));
      }
      return nullptr;
    }
  }
  if (out_cap_bytes) *out_cap_bytes = req_bytes;
  return p;
}

void dev_pool_release(const DeviceComm* dc, void* ptr, size_t cap_bytes) {
  if (!ptr) return;
  cudaStream_t free_st = 0;
  if (!dc || cap_bytes > kMaxDevPoolBytes) {
    if (dc) {
      std::lock_guard<std::mutex> lk(active_comms_mu());
      if (is_registered_locked(dc) && dc->stream) free_st = dc->stream;
    }
    cudaFreeAsync(ptr, free_st);
    return;
  }
  std::vector<void*> to_free;
  {
    std::lock_guard<std::mutex> lk(active_comms_mu());
    if (!is_registered_locked(dc)) {
      to_free.push_back(ptr);
    } else {
      if (dc->stream) free_st = dc->stream;
      dc->free_pool.emplace_back(ptr, cap_bytes);
      size_t total = 0;
      for (const auto& s : dc->free_pool) total += s.second;
      while (total > kMaxDevPoolBytes && !dc->free_pool.empty()) {
        // Free the largest cached slab first.
        int largest = 0;
        for (int i = 1; i < (int)dc->free_pool.size(); ++i) {
          if (dc->free_pool[(size_t)i].second > dc->free_pool[(size_t)largest].second) largest = i;
        }
        total -= dc->free_pool[(size_t)largest].second;
        if (dc->free_pool[(size_t)largest].first) to_free.push_back(dc->free_pool[(size_t)largest].first);
        dc->free_pool[(size_t)largest] = dc->free_pool.back();
        dc->free_pool.pop_back();
      }
    }
  }
  for (void* p : to_free) cudaFreeAsync(p, free_st);
}

}  // namespace detail

}  // namespace gpu

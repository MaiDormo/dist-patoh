#include "mpi/mpi_cuda_kernels.hpp"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#ifdef DIST_MPI_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

template <typename T>
struct GpuBuf {
  T* ptr = nullptr;
  size_t cap = 0;

  ~GpuBuf() {
    if (ptr) cudaFree(ptr);
  }

  bool ensure(size_t n) {
    if (n == 0) return true;
    if (n <= cap) return true;
    size_t ncap = std::max(n, cap + cap / 2 + 256);
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
    if (cudaMalloc(&ptr, ncap * sizeof(T)) != cudaSuccess) return false;
    cap = ncap;
    return true;
  }
};

cudaMemPool_t ensure_gpu_mempool() {
  static bool init = false;
  static cudaMemPool_t pool = nullptr;
  if (!init) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
      uint64_t thresh = UINT64_MAX;
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
    init = true;
  }
  return pool;
}

template <typename T>
struct PoolBuf {
  T* ptr = nullptr;
  size_t count = 0;
  cudaStream_t st = nullptr;

  bool alloc(size_t n, cudaStream_t stream) {
    free();
    if (n == 0) return true;
    ensure_gpu_mempool();
    st = stream;
    if (cudaMallocAsync(&ptr, n * sizeof(T), st) != cudaSuccess) {
      ptr = nullptr;
      return false;
    }
    count = n;
    return true;
  }
  void free() {
    if (ptr) {
      cudaFreeAsync(ptr, st);
      ptr = nullptr;
      count = 0;
    }
  }
  ~PoolBuf() { free(); }
};

struct GpuAlltoallScratch {
  GpuBuf<int> d_sb, d_rb;
};
GpuAlltoallScratch& a2a_scratch() {
  static GpuAlltoallScratch s;
  return s;
}

__device__ __forceinline__ int dev_block_owner(int v, int nr, const int* __restrict__ v0) {
  if (nr <= 1) return 0;
  int lo = 0, hi = nr;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (v0[mid] <= v) lo = mid;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ uint64_t dev_hash_pins_arr(const int* pins, int len) {
  uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)(uint32_t)len;
  for (int i = 0; i < len; ++i) {
    uint64_t x = (uint64_t)(uint32_t)pins[i] * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebull;
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  }
  return h ^ (h >> 31);
}

__device__ __forceinline__ int dev_majority_owner_sorted(
    const int* pins, int len, int nranks, const int* __restrict__ v0, uint64_t pin_hash) {
  if (nranks <= 1 || len <= 0) return 0;
  auto tie_of = [pin_hash](int r) -> uint64_t {
    uint64_t x = pin_hash ^ ((uint64_t)(uint32_t)r * 0x9e3779b97f4a7c15ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  };
  int best_r = 0, best_cnt = 0;
  uint64_t best_tie = ~0ULL;
  int cur_r = -1, cur_cnt = 0;
  auto consider = [&](int r, int cnt) {
    if (cnt <= 0) return;
    if (cnt > best_cnt) {
      best_cnt = cnt;
      best_r = r;
      best_tie = tie_of(r);
    } else if (cnt == best_cnt) {
      uint64_t t = tie_of(r);
      if (t < best_tie || (t == best_tie && r < best_r)) {
        best_r = r;
        best_tie = t;
      }
    }
  };
  for (int i = 0; i < len; ++i) {
    int r = dev_block_owner(pins[i], nranks, v0);
    if (r == cur_r) cur_cnt++;
    else {
      consider(cur_r, cur_cnt);
      cur_r = r;
      cur_cnt = 1;
    }
  }
  consider(cur_r, cur_cnt);
  return (best_r >= 0 && best_r < nranks) ? best_r : 0;
}

__global__ void k_remap_small_owned(
    int n_owned, int n, int n_new, int nranks, bool majority_owner,
    const int* __restrict__ v0_arr, const int* __restrict__ map_arr,
    const int64_t* __restrict__ owned_ptr, const int* __restrict__ owned_data,
    int* __restrict__ out_len, uint64_t* __restrict__ out_hash,
    int* __restrict__ out_dest, int* __restrict__ out_pins_buf) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int64_t b = owned_ptr[i];
  int64_t e = owned_ptr[i + 1];
  int orig_len = (int)(e - b);
  if (orig_len <= 1 || orig_len > 64) {
    out_len[i] = (orig_len > 64) ? -1 : 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  int buf[64];
  int k = 0;
  for (int64_t p = b; p < e; ++p) {
    int v = owned_data[p];
    if (v >= 0 && v < n) {
      int m = map_arr[v];
      if (m >= 0 && m < n_new) buf[k++] = m;
    }
  }
  if (k <= 1) {
    out_len[i] = 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  // Insertion sort (small n <= 64, branch-light in registers).
  for (int a = 1; a < k; ++a) {
    int key = buf[a];
    int c = a - 1;
    while (c >= 0 && buf[c] > key) {
      buf[c + 1] = buf[c];
      c--;
    }
    buf[c + 1] = key;
  }
  int u = 1;
  for (int a = 1; a < k; ++a) {
    if (buf[a] != buf[u - 1]) buf[u++] = buf[a];
  }
  if (u <= 1) {
    out_len[i] = 0;
    out_hash[i] = 0;
    out_dest[i] = 0;
    return;
  }
  for (int a = 0; a < u; ++a) out_pins_buf[b + a] = buf[a];
  uint64_t h = dev_hash_pins_arr(buf, u);
  out_len[i] = u;
  out_hash[i] = h;
  out_dest[i] = majority_owner ? dev_majority_owner_sorted(buf, u, nranks, v0_arr, h)
                               : (int)(h % (uint64_t)nranks);
}

__global__ void k_pack_remapped_pins(
    int n_owned, const int64_t* __restrict__ orig_ptr,
    const int* __restrict__ in_pins_buf, const int* __restrict__ out_len,
    const int64_t* __restrict__ out_off, int* __restrict__ packed_pins) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_owned) return;
  int u = out_len[i];
  if (u <= 0) return;
  int64_t src_b = orig_ptr[i];
  int64_t dst_b = out_off[i];
  for (int a = 0; a < u; ++a) packed_pins[dst_b + a] = in_pins_buf[src_b + a];
}

__global__ void k_extract_inc_deg_and_data(
    int n_uniq, int loc, const uint64_t* __restrict__ uniq_keys,
    int* __restrict__ deg, int* __restrict__ out_inc_data) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_uniq) return;
  uint64_t kv = uniq_keys[i];
  int lv = (int)(uint32_t)(kv >> 32);
  int e = (int)(uint32_t)(kv & 0xffffffffULL);
  out_inc_data[i] = e;
  if (lv >= 0 && lv < loc) atomicAdd(&deg[lv], 1);
}

bool ensure_device_alltoall_slab(int st, int rt, int** out_d_sb, int** out_d_rb) {
  auto& sc = a2a_scratch();
  if (st > 0 && !sc.d_sb.ensure((size_t)st)) return false;
  if (rt > 0 && !sc.d_rb.ensure((size_t)rt)) return false;
  *out_d_sb = st > 0 ? sc.d_sb.ptr : nullptr;
  *out_d_rb = rt > 0 ? sc.d_rb.ptr : nullptr;
  return true;
}

#ifdef DIST_MPI_NCCL
struct NcclNodeCtx {
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
};

std::unordered_map<uint64_t, NcclNodeCtx>& nccl_comms_map() {
  static std::unordered_map<uint64_t, NcclNodeCtx> m;
  return m;
}
#endif

}  // namespace

bool dist_cuda_available() {
  static int cached = -1;
  if (cached >= 0) return cached == 1;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
    int lrank = 0;
    if (const char* s = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK"))
      lrank = std::max(0, std::atoi(s));
    else if (const char* s = std::getenv("MPI_LOCALRANKID"))
      lrank = std::max(0, std::atoi(s));
    else if (const char* s = std::getenv("SLURM_LOCALID"))
      lrank = std::max(0, std::atoi(s));
    cudaSetDevice(lrank % ndev);
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess) cached = 1;
    else cached = 0;
  } else {
    cached = 0;
  }
  return cached == 1;
}

bool dist_cuda_p2p_nvlink_available() {
  static int cached = -1;
  if (cached >= 0) return cached == 1;
  if (!dist_cuda_available()) {
    cached = 0;
    return false;
  }
  int ndev = 0, cur = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2 || cudaGetDevice(&cur) != cudaSuccess) {
    cached = 0;
    return false;
  }
  for (int d = 0; d < ndev; ++d) {
    if (d == cur) continue;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, cur, d) != cudaSuccess || !can) {
      cached = 0;
      return false;
    }
  }
  cached = 1;
  return true;
}

bool dist_cuda_comm_ensure(int st, int rt, int** out_d_sb, int** out_d_rb) {
  if (!dist_cuda_available() || st < 0 || rt < 0) return false;
  return ensure_device_alltoall_slab(st, rt, out_d_sb, out_d_rb);
}

bool dist_cuda_stage_alltoallv_prep(int st, const int* h_sb, int rt,
                                    int** out_d_sb, int** out_d_rb) {
  if (!dist_cuda_available() || st < 0 || rt < 0) return false;
  if (!ensure_device_alltoall_slab(st, rt, out_d_sb, out_d_rb)) return false;
  if (st > 0 && cudaMemcpy(*out_d_sb, h_sb,
                           (size_t)st * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  cudaDeviceSynchronize();
  return true;
}

bool dist_cuda_stage_alltoallv_finish(int rt, int* h_rb) {
  if (rt <= 0) return true;
  return cudaMemcpy(h_rb, a2a_scratch().d_rb.ptr,
                    (size_t)rt * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool dist_cuda_copy_d2d(int* dst, const int* src, int count) {
  if (count <= 0) return true;
  if (!dst || !src) return false;
  return cudaMemcpy(dst, src, (size_t)count * sizeof(int), cudaMemcpyDeviceToDevice) == cudaSuccess;
}

void dist_cuda_sync_device() {
  if (dist_cuda_available()) cudaDeviceSynchronize();
}

bool dist_cuda_nccl_available() {
#ifdef DIST_MPI_NCCL
  return dist_cuda_p2p_nvlink_available();
#else
  return false;
#endif
}

bool dist_cuda_nccl_get_unique_id(uint8_t out_id[128]) {
#ifdef DIST_MPI_NCCL
  static_assert(sizeof(ncclUniqueId) <= 128, "ncclUniqueId > 128");
  std::memset(out_id, 0, 128);
  ncclUniqueId id{};
  if (ncclGetUniqueId(&id) != ncclSuccess) return false;
  std::memcpy(out_id, &id, sizeof(id));
  return true;
#else
  (void)out_id;
  return false;
#endif
}

bool dist_cuda_nccl_init_node(uint64_t comm_key, int local_rank, int local_size,
                              const uint8_t id[128]) {
#ifdef DIST_MPI_NCCL
  if (!dist_cuda_nccl_available() || comm_key == 0 || local_size <= 1) return false;
  auto& mp = nccl_comms_map();
  if (mp.count(comm_key)) return true;
  ncclUniqueId uid{};
  std::memcpy(&uid, id, sizeof(uid));
  NcclNodeCtx ctx;
  if (cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking) != cudaSuccess) return false;
  if (ncclCommInitRank(&ctx.comm, local_size, uid, local_rank) != ncclSuccess) {
    cudaStreamDestroy(ctx.stream);
    return false;
  }
  mp.emplace(comm_key, ctx);
  return true;
#else
  (void)comm_key;
  (void)local_rank;
  (void)local_size;
  (void)id;
  return false;
#endif
}

bool dist_cuda_nccl_alltoallv(uint64_t comm_key, int local_rank, int local_size,
                              int rank_base, const int* sc, const int* sd,
                              const int* d_sb, const int* rc, const int* rd,
                              int* d_rb) {
#ifdef DIST_MPI_NCCL
  auto& mp = nccl_comms_map();
  auto it = mp.find(comm_key);
  if (it == mp.end() || !it->second.comm) return false;
  cudaStream_t st = it->second.stream;
  int self_r = rank_base + local_rank;
  if (sc[self_r] > 0) {
    if (cudaMemcpyAsync(d_rb + rd[self_r], d_sb + sd[self_r],
                        (size_t)sc[self_r] * sizeof(int),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess)
      return false;
  }
  if (ncclGroupStart() != ncclSuccess) return false;
  bool ok = true;
  for (int lr = 0; lr < local_size; ++lr) {
    if (lr == local_rank) continue;
    int r = rank_base + lr;
    if (sc[r] > 0 &&
        ncclSend(d_sb + sd[r], (size_t)sc[r], ncclInt32, lr, it->second.comm, st) != ncclSuccess) {
      ok = false;
    }
    if (rc[r] > 0 &&
        ncclRecv(d_rb + rd[r], (size_t)rc[r], ncclInt32, lr, it->second.comm, st) != ncclSuccess) {
      ok = false;
    }
  }
  if (ncclGroupEnd() != ncclSuccess || !ok) return false;
  return cudaStreamSynchronize(st) == cudaSuccess;
#else
  (void)comm_key;
  (void)local_rank;
  (void)local_size;
  (void)rank_base;
  (void)sc;
  (void)sd;
  (void)d_sb;
  (void)rc;
  (void)rd;
  (void)d_rb;
  return false;
#endif
}

void dist_cuda_nccl_destroy(uint64_t comm_key) {
#ifdef DIST_MPI_NCCL
  auto& mp = nccl_comms_map();
  auto it = mp.find(comm_key);
  if (it == mp.end()) return;
  if (it->second.comm) ncclCommDestroy(it->second.comm);
  if (it->second.stream) cudaStreamDestroy(it->second.stream);
  mp.erase(it);
#else
  (void)comm_key;
#endif
}

bool dist_cuda_sort_u64_u32(int count, uint64_t* keys_inout, uint32_t* vals_inout) {
  if (!dist_cuda_available() || count <= 1) return count >= 0;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
  PoolBuf<uint64_t> d_k0, d_k1;
  PoolBuf<uint32_t> d_v0, d_v1;
  PoolBuf<uint8_t> d_tmp;
  size_t tmp_bytes = 0;
  bool ok = d_k0.alloc((size_t)count, st) && d_k1.alloc((size_t)count, st) &&
            d_v0.alloc((size_t)count, st) && d_v1.alloc((size_t)count, st) &&
            cudaMemcpyAsync(d_k0.ptr, keys_inout, (size_t)count * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_v0.ptr, vals_inout, (size_t)count * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_k0.ptr, d_k1.ptr,
                                            d_v0.ptr, d_v1.ptr, count, 0, 64, st) == cudaSuccess &&
            d_tmp.alloc(std::max<size_t>(1, tmp_bytes), st) &&
            cub::DeviceRadixSort::SortPairs(d_tmp.ptr, tmp_bytes, d_k0.ptr, d_k1.ptr,
                                            d_v0.ptr, d_v1.ptr, count, 0, 64, st) == cudaSuccess &&
            cudaMemcpyAsync(keys_inout, d_k1.ptr, (size_t)count * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, st) == cudaSuccess &&
            cudaMemcpyAsync(vals_inout, d_v1.ptr, (size_t)count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, st) == cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess;
  d_tmp.free();
  d_v1.free();
  d_v0.free();
  d_k1.free();
  d_k0.free();
  cudaStreamDestroy(st);
  return ok;
}

bool dist_cuda_build_inc_from_pairs(int loc, int64_t npairs, const uint64_t* lv_e_pairs,
                                    std::vector<int64_t>& out_inc_ptr,
                                    std::vector<int>& out_inc_data) {
  if (!dist_cuda_available() || loc <= 0) return false;
  if (npairs <= 0) {
    out_inc_ptr.assign((size_t)loc + 1, 0);
    out_inc_data.clear();
    return true;
  }
  if (npairs > (int64_t)INT_MAX) return false;
  int np = (int)npairs;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
  PoolBuf<uint64_t> d_k0, d_k1, d_uniq;
  PoolBuf<int> d_nuniq, d_deg, d_data;
  PoolBuf<uint8_t> d_tmp;
  size_t b_sort = 0, b_uniq = 0;
  bool ok = d_k0.alloc((size_t)np, st) && d_k1.alloc((size_t)np, st) &&
            d_uniq.alloc((size_t)np, st) && d_nuniq.alloc(1, st) &&
            d_deg.alloc((size_t)loc, st) &&
            cudaMemcpyAsync(d_k0.ptr, lv_e_pairs, (size_t)np * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemsetAsync(d_deg.ptr, 0, (size_t)loc * sizeof(int), st) == cudaSuccess &&
            cub::DeviceRadixSort::SortKeys(nullptr, b_sort, d_k0.ptr, d_k1.ptr, np, 0, 64, st) == cudaSuccess &&
            cub::DeviceSelect::Unique(nullptr, b_uniq, d_k1.ptr, d_uniq.ptr, d_nuniq.ptr, np, st) == cudaSuccess &&
            d_tmp.alloc(std::max<size_t>(1, std::max(b_sort, b_uniq)), st) &&
            cub::DeviceRadixSort::SortKeys(d_tmp.ptr, b_sort, d_k0.ptr, d_k1.ptr, np, 0, 64, st) == cudaSuccess &&
            cub::DeviceSelect::Unique(d_tmp.ptr, b_uniq, d_k1.ptr, d_uniq.ptr, d_nuniq.ptr, np, st) == cudaSuccess;
  int n_uniq = 0;
  if (ok) {
    ok = cudaMemcpyAsync(&n_uniq, d_nuniq.ptr, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  std::vector<int> deg;
  if (ok && n_uniq > 0) {
    ok = d_data.alloc((size_t)n_uniq, st);
    if (ok) {
      int blocks = (n_uniq + 255) / 256;
      k_extract_inc_deg_and_data<<<blocks, 256, 0, st>>>(n_uniq, loc, d_uniq.ptr, d_deg.ptr, d_data.ptr);
      ok = cudaGetLastError() == cudaSuccess;
    }
    if (ok) {
      deg.resize((size_t)loc);
      out_inc_data.resize((size_t)n_uniq);
      ok = cudaMemcpyAsync(deg.data(), d_deg.ptr, (size_t)loc * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
           cudaMemcpyAsync(out_inc_data.data(), d_data.ptr, (size_t)n_uniq * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
    }
  } else if (ok) {
    deg.assign((size_t)loc, 0);
    out_inc_data.clear();
  }
  if (ok) {
    out_inc_ptr.resize((size_t)loc + 1);
    out_inc_ptr[0] = 0;
    for (int li = 0; li < loc; ++li) out_inc_ptr[(size_t)li + 1] = out_inc_ptr[(size_t)li] + deg[(size_t)li];
  }
  d_tmp.free();
  d_data.free();
  d_deg.free();
  d_nuniq.free();
  d_uniq.free();
  d_k1.free();
  d_k0.free();
  cudaStreamDestroy(st);
  return ok;
}

bool dist_cuda_remap_small_owned(
    int n, int n_new, int nranks, int rank, bool majority_owner,
    const int* v0_arr, const int* map_arr, int n_owned,
    const int64_t* owned_ptr, const int* owned_data,
    std::vector<int>& out_new_len, std::vector<uint64_t>& out_hash,
    std::vector<int>& out_dest, std::vector<int64_t>& out_off,
    std::vector<int>& out_pins) {
  (void)rank;
  if (!dist_cuda_available() || n <= 0 || n_owned <= 0) return false;
  int64_t tot_pins = owned_ptr[n_owned];
  if (tot_pins <= 0 || tot_pins > (int64_t)INT_MAX) return false;
  ensure_gpu_mempool();
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;

  PoolBuf<int> d_v0, d_map, d_odata, d_len, d_dest, d_pbuf, d_packed;
  PoolBuf<int64_t> d_optr, d_out_off;
  PoolBuf<uint64_t> d_hash;
  bool ok = d_v0.alloc((size_t)nranks + 1, st) &&
            d_map.alloc((size_t)n, st) &&
            d_optr.alloc((size_t)n_owned + 1, st) &&
            d_odata.alloc((size_t)tot_pins, st) &&
            d_len.alloc((size_t)n_owned, st) &&
            d_hash.alloc((size_t)n_owned, st) &&
            d_dest.alloc((size_t)n_owned, st) &&
            d_pbuf.alloc((size_t)tot_pins, st) &&
            cudaMemcpyAsync(d_v0.ptr, v0_arr, (size_t)(nranks + 1) * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_map.ptr, map_arr, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_optr.ptr, owned_ptr, (size_t)(n_owned + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_odata.ptr, owned_data, (size_t)tot_pins * sizeof(int), cudaMemcpyHostToDevice, st) == cudaSuccess;
  if (ok) {
    int blocks = (n_owned + 255) / 256;
    k_remap_small_owned<<<blocks, 256, 0, st>>>(
        n_owned, n, n_new, nranks, majority_owner, d_v0.ptr, d_map.ptr,
        d_optr.ptr, d_odata.ptr, d_len.ptr, d_hash.ptr, d_dest.ptr, d_pbuf.ptr);
    out_new_len.resize((size_t)n_owned);
    out_hash.resize((size_t)n_owned);
    out_dest.resize((size_t)n_owned);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaMemcpyAsync(out_new_len.data(), d_len.ptr, (size_t)n_owned * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_hash.data(), d_hash.ptr, (size_t)n_owned * sizeof(uint64_t), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaMemcpyAsync(out_dest.data(), d_dest.ptr, (size_t)n_owned * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
  }
  if (ok) {
    out_off.resize((size_t)n_owned + 1);
    out_off[0] = 0;
    for (int i = 0; i < n_owned; ++i) {
      int u = out_new_len[(size_t)i];
      out_off[(size_t)i + 1] = out_off[(size_t)i] + (u > 0 ? u : 0);
    }
    int64_t pack_cnt = out_off[(size_t)n_owned];
    out_pins.resize((size_t)pack_cnt);
    if (pack_cnt > 0) {
      ok = d_out_off.alloc((size_t)n_owned + 1, st) &&
           d_packed.alloc((size_t)pack_cnt, st) &&
           cudaMemcpyAsync(d_out_off.ptr, out_off.data(), (size_t)(n_owned + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, st) == cudaSuccess;
      if (ok) {
        int blocks = (n_owned + 255) / 256;
        k_pack_remapped_pins<<<blocks, 256, 0, st>>>(
            n_owned, d_optr.ptr, d_pbuf.ptr, d_len.ptr, d_out_off.ptr, d_packed.ptr);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(out_pins.data(), d_packed.ptr, (size_t)pack_cnt * sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
      }
    }
  }
  d_packed.free();
  d_out_off.free();
  d_pbuf.free();
  d_dest.free();
  d_hash.free();
  d_len.free();
  d_odata.free();
  d_optr.free();
  d_map.free();
  d_v0.free();
  cudaStreamDestroy(st);
  return ok;
}


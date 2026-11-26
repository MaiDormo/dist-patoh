#include "prototypes/refine_resident.hpp"

#include <cuda_runtime.h>
#ifdef RESIDENT_NCCL
#include <nccl.h>
#endif
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_trivially_copyable<Move>::value, "Move is copied to the device");
static_assert(sizeof(Move) == 16, "a frontier record is 16 bytes");

struct Dev {
  int begin = 0;
  int end = 0;
  int nloc = 0;
  int* d_ptr = nullptr;
  int* d_nets = nullptr;
  int* d_sigma = nullptr;
  int* d_ew = nullptr;
  int* d_part = nullptr;
  int* d_vw = nullptr;
  Move* d_cand = nullptr;
  Move* d_compact = nullptr;
  int* d_gmax = nullptr;
  int* d_mv = nullptr;
  int* d_mt = nullptr;
  int mv_cap = 0;
  Move* d_send = nullptr;
  Move* d_recv = nullptr;
  int topk_cap = 0;
#ifdef RESIDENT_NCCL
  ncclComm_t comm = nullptr;
#endif
  cudaStream_t stream = nullptr;
};

int g_nverts = 0;
int g_nnets = 0;
int g_k = 0;
int g_use = 0;
bool g_nccl = false;
int64_t g_gather_us = 0;
int64_t g_gather_bytes = 0;
int64_t g_bcast_us = 0;
int64_t g_bcast_bytes = 0;
std::vector<Dev> g_dev;

bool check(cudaError_t e, const char* what, int dev) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr, "[resident] %s device %d: %s\n", what, dev, cudaGetErrorString(e));
  return false;
}

void free_dev() {
  if (!g_dev.empty()) {
#ifdef RESIDENT_NCCL
    for (int i = 0; i < (int)g_dev.size(); ++i) {
      if (g_dev[i].comm) {
        ncclCommDestroy(g_dev[i].comm);
        g_dev[i].comm = nullptr;
      }
    }
#endif
    g_nccl = false;
    for (int i = 0; i < (int)g_dev.size(); ++i) {
      cudaSetDevice(i);
      cudaDeviceSynchronize();
      Dev& d = g_dev[i];
      cudaFree(d.d_send);
      cudaFree(d.d_recv);
      cudaFree(d.d_ptr);
      cudaFree(d.d_nets);
      cudaFree(d.d_sigma);
      cudaFree(d.d_ew);
      cudaFree(d.d_part);
      cudaFree(d.d_vw);
      cudaFree(d.d_cand);
      cudaFree(d.d_compact);
      cudaFree(d.d_gmax);
      cudaFree(d.d_mv);
      cudaFree(d.d_mt);
      if (d.stream) cudaStreamDestroy(d.stream);
    }
    cudaSetDevice(0);
  }
  g_dev.clear();
  g_nverts = 0;
  g_nnets = 0;
  g_k = 0;
  g_use = 0;
}

struct KeepMove {
  double keep;
  __host__ __device__ bool operator()(const Move& m) const {
    return m.v >= 0 && (double)m.gain >= keep;
  }
};

// Best destination for one owned vertex. The increment matches kway_gain:
// (lambda - 1) * w - (na - 1) * w, with na = lambda - from_single + to_empty.
__global__ void propose_kernel(int v0, int nloc, int k, int nnets, const int* v_ptr,
                               const int* v_nets, const int* sigma, const int* ew, const int* part,
                               const int* vw, Move* out, int* gmax) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nloc) return;
  int v = v0 + i;
  Move m;
  m.v = -1;
  m.to = -1;
  m.gain = INT_MIN;
  m.w = 0;
  int from = part[v];
  if (from >= 0 && from < k) {
    int acc[16];
    for (int t = 0; t < 16; ++t) acc[t] = 0;
    int boundary = 0;
    for (int t = v_ptr[v]; t < v_ptr[v + 1]; ++t) {
      int e = v_nets[t];
      if (e < 0 || e >= nnets) continue;
      const int* s = sigma + (size_t)e * (size_t)k;
      int lambda = 0;
      for (int p = 0; p < k; ++p)
        if (s[p] > 0) lambda++;
      if (lambda > 1) boundary = 1;
      int from_single = s[from] == 1;
      int w = ew[e];
      for (int dest = 0; dest < k; ++dest) {
        if (dest == from) continue;
        int to_empty = s[dest] == 0;
        int na = lambda - from_single + to_empty;
        acc[dest] += (lambda - 1) * w - (na - 1) * w;
      }
    }
    if (boundary) {
      int bt = -1;
      int bg = INT_MIN;
      for (int dest = 0; dest < k; ++dest) {
        if (dest == from) continue;
        if (acc[dest] > bg || (acc[dest] == bg && dest < bt)) {
          bg = acc[dest];
          bt = dest;
        }
      }
      if (bt >= 0) {
        m.v = v;
        m.to = bt;
        m.gain = bg;
        m.w = vw[v];
      }
    }
  }
  out[i] = m;
  if (m.v >= 0) atomicMax(gmax, m.gain);
}

__global__ void apply_kernel(int n, int nverts, int nnets, int k, const int* verts, const int* tos,
                             int* part, const int* ptr, const int* nets, int* sigma) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  int v = verts[i];
  int to = tos[i];
  if (v < 0 || v >= nverts) return;
  int from = part[v];
  if (from == to || from < 0 || to < 0 || from >= k || to >= k) return;
  for (int t = ptr[v]; t < ptr[v + 1]; ++t) {
    int e = nets[t];
    if (e < 0 || e >= nnets) continue;
    atomicAdd(sigma + (size_t)e * (size_t)k + from, -1);
    atomicAdd(sigma + (size_t)e * (size_t)k + to, 1);
  }
  part[v] = to;
}

#ifdef RESIDENT_NCCL
bool nccl_ok(ncclResult_t r, const char* what) {
  if (r == ncclSuccess) return true;
  std::fprintf(stderr, "[resident] %s: %s\n", what, ncclGetErrorString(r));
  return false;
}

bool ensure_exchange_bufs(int topk) {
  if (topk < 1) topk = 1;
  for (int d = 0; d < g_use; ++d) {
    Dev& dev = g_dev[d];
    if (dev.topk_cap >= topk && dev.d_send && dev.d_recv) continue;
    cudaSetDevice(d);
    cudaFree(dev.d_send);
    cudaFree(dev.d_recv);
    dev.d_send = dev.d_recv = nullptr;
    dev.topk_cap = 0;
    size_t send_b = (size_t)topk * sizeof(Move);
    size_t recv_b = send_b * (size_t)g_use;
    if (!check(cudaMalloc(&dev.d_send, send_b), "nccl send", d) ||
        !check(cudaMalloc(&dev.d_recv, recv_b), "nccl recv", d))
      return false;
    dev.topk_cap = topk;
  }
  return true;
}
#endif

}  // namespace

void resident_gpu_release() { free_dev(); }

int resident_gpu_bind(int ngpu, const KWayState& h, int* gpus_out, int64_t* initial_copy_out,
                      int64_t* topology_out) {
  resident_gpu_release();
  if (gpus_out) *gpus_out = 0;
  if (initial_copy_out) *initial_copy_out = 0;
  if (topology_out) *topology_out = 0;
  if (h.nverts <= 0 || h.k <= 1 || h.k > 16 || h.nnets < 0) return 0;
  if ((int)h.part.size() < h.nverts || (int)h.v_w.size() < h.nverts) return 0;
  if ((int)h.v_ptr.size() < h.nverts + 1 || (int)h.e_w.size() < h.nnets) return 0;
  if (h.sigma.size() < (size_t)h.nnets * (size_t)h.k) return 0;
  int npins = h.v_ptr[h.nverts];
  if (npins < 0 || (int)h.v_nets.size() < npins) return 0;

  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    std::fprintf(stderr, "[resident] no CUDA device\n");
    return 0;
  }
  int use = ndev;
  if (ngpu > 0 && ngpu < use) use = ngpu;
  if (use < 1) return 0;

  g_dev.resize(use);
  int64_t initial = 0;
  int64_t topology = 0;
  const size_t sigma_bytes = (size_t)h.nnets * (size_t)h.k * sizeof(int);

  for (int d = 0; d < use; ++d) {
    Dev& dev = g_dev[d];
    resident_vertex_slice(h.nverts, use, d, dev.begin, dev.end);
    dev.nloc = dev.end - dev.begin;
    cudaSetDevice(d);
    if (!check(cudaStreamCreate(&dev.stream), "stream", d)) {
      free_dev();
      return 0;
    }
    auto alloc = [&](void** ptr, size_t bytes) {
      if (bytes == 0) bytes = sizeof(int);
      return check(cudaMalloc(ptr, bytes), "alloc", d);
    };
    bool good = alloc((void**)&dev.d_ptr, (size_t)(h.nverts + 1) * sizeof(int)) &&
                alloc((void**)&dev.d_nets, (size_t)std::max(npins, 1) * sizeof(int)) &&
                alloc((void**)&dev.d_sigma, std::max(sigma_bytes, sizeof(int))) &&
                alloc((void**)&dev.d_ew, (size_t)std::max(h.nnets, 1) * sizeof(int)) &&
                alloc((void**)&dev.d_part, (size_t)h.nverts * sizeof(int)) &&
                alloc((void**)&dev.d_vw, (size_t)h.nverts * sizeof(int)) &&
                alloc((void**)&dev.d_cand, (size_t)std::max(dev.nloc, 1) * sizeof(Move)) &&
                alloc((void**)&dev.d_compact, (size_t)std::max(dev.nloc, 1) * sizeof(Move)) &&
                alloc((void**)&dev.d_gmax, sizeof(int));
    if (!good) {
      free_dev();
      return 0;
    }
    bool copied =
        check(cudaMemcpy(dev.d_ptr, h.v_ptr.data(), (size_t)(h.nverts + 1) * sizeof(int),
                         cudaMemcpyHostToDevice),
              "copy ptr", d) &&
        (npins == 0 || check(cudaMemcpy(dev.d_nets, h.v_nets.data(), (size_t)npins * sizeof(int),
                                         cudaMemcpyHostToDevice),
                             "copy nets", d)) &&
        (sigma_bytes == 0 || check(cudaMemcpy(dev.d_sigma, h.sigma.data(), sigma_bytes,
                                               cudaMemcpyHostToDevice),
                                    "copy sigma", d)) &&
        (h.nnets == 0 || check(cudaMemcpy(dev.d_ew, h.e_w.data(), (size_t)h.nnets * sizeof(int),
                                          cudaMemcpyHostToDevice),
                               "copy ew", d)) &&
        check(cudaMemcpy(dev.d_part, h.part.data(), (size_t)h.nverts * sizeof(int),
                         cudaMemcpyHostToDevice),
              "copy part", d) &&
        check(cudaMemcpy(dev.d_vw, h.v_w.data(), (size_t)h.nverts * sizeof(int),
                         cudaMemcpyHostToDevice),
              "copy vw", d);
    if (!copied) {
      free_dev();
      return 0;
    }
    initial += (int64_t)sigma_bytes;
    topology += (int64_t)(h.nverts + 1) * (int64_t)sizeof(int);
    topology += (int64_t)npins * (int64_t)sizeof(int);
    topology += (int64_t)h.nnets * (int64_t)sizeof(int);
    topology += (int64_t)h.nverts * (int64_t)sizeof(int) * 2;
  }

  g_nverts = h.nverts;
  g_nnets = h.nnets;
  g_k = h.k;
  g_use = use;
  if (gpus_out) *gpus_out = use;
  if (initial_copy_out) *initial_copy_out = initial;
  if (topology_out) *topology_out = topology;
  cudaSetDevice(0);
  return 1;
}

int resident_gpu_propose(int topk, double phi, double gain_floor,
                         std::vector<std::vector<Move>>& per_gpu, int64_t* frontier_bytes) {
  if (frontier_bytes) *frontier_bytes = 0;
  per_gpu.clear();
  g_gather_us = 0;
  g_gather_bytes = 0;
  if (g_use <= 0 || g_k > 16) return 0;
  if (topk < 1) topk = 1;
#ifdef RESIDENT_NCCL
  if (g_nccl && !ensure_exchange_bufs(topk)) return 0;
#endif
  per_gpu.resize(g_use);
  int64_t bytes = 0;
  int threads = 256;

  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    if (dev.nloc <= 0) continue;
    int init = INT_MIN;
    if (!check(cudaMemcpyAsync(dev.d_gmax, &init, sizeof(int), cudaMemcpyHostToDevice, dev.stream),
               "gmax init", d))
      return 0;
    int blocks = (dev.nloc + threads - 1) / threads;
    propose_kernel<<<blocks, threads, 0, dev.stream>>>(
        dev.begin, dev.nloc, g_k, g_nnets, dev.d_ptr, dev.d_nets, dev.d_sigma, dev.d_ew, dev.d_part,
        dev.d_vw, dev.d_cand, dev.d_gmax);
  }

  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    if (dev.nloc <= 0) continue;
    if (!check(cudaStreamSynchronize(dev.stream), "propose sync", d)) return 0;
    cudaError_t launch = cudaGetLastError();
    if (!check(launch, "propose kernel", d)) return 0;
    int gmax = INT_MIN;
    if (!check(cudaMemcpy(&gmax, dev.d_gmax, sizeof(int), cudaMemcpyDeviceToHost), "gmax read", d))
      return 0;
    // Reset of gmax and the read are the only control traffic beside the records.
    bytes += 8;
    int nkeep = 0;
    if (gmax != INT_MIN) {
      double keep = resident_gain_keep(gmax, phi, gain_floor);
      auto in = thrust::device_pointer_cast(dev.d_cand);
      auto out = thrust::device_pointer_cast(dev.d_compact);
      auto end = thrust::copy_if(thrust::cuda::par, in, in + dev.nloc, out, KeepMove{keep});
      int n = (int)(end - out);
      if (n > 1) thrust::sort(thrust::cuda::par, out, out + n, ResidentMoveOrder{});
      nkeep = n < topk ? n : topk;
      if (!g_nccl && nkeep > 0) {
        per_gpu[d].resize(nkeep);
        if (!check(cudaMemcpy(per_gpu[d].data(), dev.d_compact, (size_t)nkeep * sizeof(Move),
                              cudaMemcpyDeviceToHost),
                   "frontier read", d))
          return 0;
      }
    }
    bytes += (int64_t)nkeep * (int64_t)sizeof(Move);
    if (g_nccl) {
      if (!check(cudaMemset(dev.d_send, 0xFF, (size_t)topk * sizeof(Move)), "nccl pad", d))
        return 0;
      if (nkeep > 0 &&
          !check(cudaMemcpy(dev.d_send, dev.d_compact, (size_t)nkeep * sizeof(Move),
                            cudaMemcpyDeviceToDevice),
                 "nccl pack", d))
        return 0;
    }
  }

#ifdef RESIDENT_NCCL
  if (g_nccl) {
    for (int d = 0; d < g_use; ++d) {
      if (g_dev[d].nloc > 0) continue;
      cudaSetDevice(d);
      if (!check(cudaMemset(g_dev[d].d_send, 0xFF, (size_t)topk * sizeof(Move)), "nccl pad empty",
                 d))
        return 0;
    }
    for (int d = 0; d < g_use; ++d) {
      cudaSetDevice(d);
      if (!check(cudaDeviceSynchronize(), "nccl pre-sync", d)) return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool gather_ok = nccl_ok(ncclGroupStart(), "nccl group start");
    for (int d = 0; gather_ok && d < g_use; ++d) {
      cudaSetDevice(d);
      Dev& dev = g_dev[d];
      gather_ok = nccl_ok(ncclAllGather(dev.d_send, dev.d_recv, (size_t)topk * sizeof(Move), ncclInt8,
                                       dev.comm, dev.stream),
                          "nccl allgather");
    }
    if (gather_ok) gather_ok = nccl_ok(ncclGroupEnd(), "nccl group end");
    else ncclGroupEnd();
    if (!gather_ok) return 0;
    for (int d = 0; d < g_use; ++d) {
      cudaSetDevice(d);
      if (!check(cudaStreamSynchronize(g_dev[d].stream), "nccl gather sync", d)) return 0;
    }
    g_gather_us = (int64_t)std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    g_gather_bytes = (int64_t)g_use * (int64_t)topk * (int64_t)sizeof(Move);
    std::vector<Move> gathered((size_t)g_use * (size_t)topk);
    cudaSetDevice(0);
    if (!check(cudaMemcpy(gathered.data(), g_dev[0].d_recv, gathered.size() * sizeof(Move),
                          cudaMemcpyDeviceToHost),
               "nccl gather read", 0))
      return 0;
    for (int d = 0; d < g_use; ++d) {
      per_gpu[d].clear();
      const Move* slot = gathered.data() + (size_t)d * (size_t)topk;
      for (int i = 0; i < topk; ++i) {
        if (slot[i].v < 0) break;
        per_gpu[d].push_back(slot[i]);
      }
    }
  }
#endif

  if (frontier_bytes) *frontier_bytes = bytes;
  cudaSetDevice(0);
  return 1;
}

int64_t resident_gpu_apply(int nmoves, const int* verts, const int* tos) {
  g_bcast_us = 0;
  g_bcast_bytes = 0;
  if (g_use <= 0) return -1;
  if (nmoves <= 0) return 0;
  int64_t bytes = 0;
  int threads = 128;
  int blocks = (nmoves + threads - 1) / threads;
  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    if (nmoves > dev.mv_cap) {
      cudaFree(dev.d_mv);
      cudaFree(dev.d_mt);
      dev.d_mv = dev.d_mt = nullptr;
      dev.mv_cap = 0;
      if (!check(cudaMalloc(&dev.d_mv, (size_t)nmoves * sizeof(int)), "apply alloc", d) ||
          !check(cudaMalloc(&dev.d_mt, (size_t)nmoves * sizeof(int)), "apply alloc", d)) {
        cudaFree(dev.d_mv);
        cudaFree(dev.d_mt);
        dev.d_mv = dev.d_mt = nullptr;
        return -1;
      }
      dev.mv_cap = nmoves;
    }
  }
#ifdef RESIDENT_NCCL
  if (g_nccl) {
    cudaSetDevice(0);
    Dev& root = g_dev[0];
    if (!check(cudaMemcpy(root.d_mv, verts, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice),
               "apply root verts", 0) ||
        !check(cudaMemcpy(root.d_mt, tos, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice),
               "apply root tos", 0))
      return -1;
    auto t0 = std::chrono::steady_clock::now();
    bool started = nccl_ok(ncclGroupStart(), "bcast group");
    bool bcast_ok = started;
    for (int d = 0; bcast_ok && d < g_use; ++d) {
      cudaSetDevice(d);
      bcast_ok = nccl_ok(ncclBroadcast(g_dev[d].d_mv, g_dev[d].d_mv, (size_t)nmoves * sizeof(int),
                                       ncclInt8, 0, g_dev[d].comm, g_dev[d].stream),
                         "bcast verts");
    }
    if (started) bcast_ok = nccl_ok(ncclGroupEnd(), "bcast group end") && bcast_ok;
    started = bcast_ok && nccl_ok(ncclGroupStart(), "bcast group 2");
    bcast_ok = started;
    for (int d = 0; bcast_ok && d < g_use; ++d) {
      cudaSetDevice(d);
      bcast_ok = nccl_ok(ncclBroadcast(g_dev[d].d_mt, g_dev[d].d_mt, (size_t)nmoves * sizeof(int),
                                       ncclInt8, 0, g_dev[d].comm, g_dev[d].stream),
                         "bcast tos");
    }
    if (started) bcast_ok = nccl_ok(ncclGroupEnd(), "bcast group end 2") && bcast_ok;
    if (!bcast_ok) return -1;
    for (int d = 0; d < g_use; ++d) {
      cudaSetDevice(d);
      if (!check(cudaStreamSynchronize(g_dev[d].stream), "bcast sync", d)) return -1;
    }
    g_bcast_us = (int64_t)std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    g_bcast_bytes = (int64_t)nmoves * 2 * (int64_t)sizeof(int) * g_use;
  }
#endif
  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    if (!g_nccl) {
      if (!check(cudaMemcpyAsync(dev.d_mv, verts, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice,
                                 dev.stream),
                 "apply verts", d) ||
          !check(cudaMemcpyAsync(dev.d_mt, tos, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice,
                                 dev.stream),
                 "apply tos", d))
        return -1;
      bytes += (int64_t)nmoves * 2 * (int64_t)sizeof(int);
    }
    apply_kernel<<<blocks, threads, 0, dev.stream>>>(nmoves, g_nverts, g_nnets, g_k, dev.d_mv,
                                                     dev.d_mt, dev.d_part, dev.d_ptr, dev.d_nets,
                                                     dev.d_sigma);
    if (!check(cudaStreamSynchronize(dev.stream), "apply sync", d)) return -1;
    if (!check(cudaGetLastError(), "apply kernel", d)) return -1;
  }
  cudaSetDevice(0);
  if (g_nccl) return g_bcast_bytes;
  return bytes;
}

void resident_gpu_compare(const int* sigma, const int* part, int* sigma_bad, int* part_bad) {
  if (sigma_bad) *sigma_bad = 0;
  if (part_bad) *part_bad = 0;
  if (g_use <= 0 || !sigma || !part) return;
  std::vector<int> sig((size_t)g_nnets * (size_t)g_k);
  std::vector<int> par(g_nverts);
  int sb = 0, pb = 0;
  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    if (!sig.empty() &&
        !check(cudaMemcpy(sig.data(), dev.d_sigma, sig.size() * sizeof(int), cudaMemcpyDeviceToHost),
               "sigma check", d)) {
      sb += (int)sig.size();
      continue;
    }
    if (!par.empty() &&
        !check(cudaMemcpy(par.data(), dev.d_part, par.size() * sizeof(int), cudaMemcpyDeviceToHost),
               "part check", d)) {
      pb += g_nverts;
      continue;
    }
    for (size_t i = 0; i < sig.size(); ++i)
      if (sig[i] != sigma[i]) sb++;
    for (int v = 0; v < g_nverts; ++v)
      if (par[v] != part[v]) pb++;
  }
  if (sigma_bad) *sigma_bad = sb;
  if (part_bad) *part_bad = pb;
  cudaSetDevice(0);
}

int resident_gpu_set_nccl(int enable) {
#ifndef RESIDENT_NCCL
  (void)enable;
  g_nccl = false;
  return 0;
#else
  if (!enable || g_use < 2) {
    g_nccl = false;
    return 0;
  }
  for (int d = 0; d < g_use; ++d) {
    if (g_dev[d].comm) {
      ncclCommDestroy(g_dev[d].comm);
      g_dev[d].comm = nullptr;
    }
  }
  std::vector<int> devs((size_t)g_use);
  std::vector<ncclComm_t> comms((size_t)g_use, nullptr);
  for (int d = 0; d < g_use; ++d) devs[(size_t)d] = d;
  if (!nccl_ok(ncclCommInitAll(comms.data(), g_use, devs.data()), "nccl init")) {
    g_nccl = false;
    return 0;
  }
  for (int d = 0; d < g_use; ++d) g_dev[d].comm = comms[(size_t)d];
  g_nccl = true;
  std::fprintf(stderr, "[resident] NCCL all-gather on %d GPUs\n", g_use);
  return 1;
#endif
}

void resident_gpu_exchange_times(int64_t* gather_us, int64_t* gather_bytes, int64_t* bcast_us,
                                 int64_t* bcast_bytes) {
  if (gather_us) *gather_us = g_gather_us;
  if (gather_bytes) *gather_bytes = g_gather_bytes;
  if (bcast_us) *bcast_us = g_bcast_us;
  if (bcast_bytes) *bcast_bytes = g_bcast_bytes;
}

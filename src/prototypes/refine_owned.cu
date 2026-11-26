#include "prototypes/refine_owned.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct Dev {
  int begin = 0;
  int nloc = 0;
  int* d_ptr = nullptr;
  int* d_nets = nullptr;
  int* d_sigma = nullptr;
  int* d_ew = nullptr;
  int* d_part = nullptr;
  int* d_partial = nullptr;
  unsigned char* d_crit = nullptr;
  int* d_mv = nullptr;
  int* d_mt = nullptr;
  int mv_cap = 0;
  cudaStream_t stream = nullptr;
};

int g_nverts = 0;
int g_k = 0;
int g_use = 0;
std::vector<Dev> g_dev;
int* h_partial = nullptr;
unsigned char* h_crit = nullptr;

void free_dev() {
  for (Dev& d : g_dev) {
    cudaSetDevice(0);
    // allocations were made on device index equal to the vector index
  }
  for (int i = 0; i < (int)g_dev.size(); ++i) {
    cudaSetDevice(i);
    Dev& d = g_dev[i];
    cudaFree(d.d_ptr);
    cudaFree(d.d_nets);
    cudaFree(d.d_sigma);
    cudaFree(d.d_ew);
    cudaFree(d.d_part);
    cudaFree(d.d_partial);
    cudaFree(d.d_crit);
    cudaFree(d.d_mv);
    cudaFree(d.d_mt);
    if (d.stream) cudaStreamDestroy(d.stream);
  }
  g_dev.clear();
  if (h_partial) cudaFreeHost(h_partial);
  if (h_crit) cudaFreeHost(h_crit);
  h_partial = nullptr;
  h_crit = nullptr;
  g_nverts = 0;
  g_k = 0;
  g_use = 0;
  cudaSetDevice(0);
}

__global__ void partial_kernel(int nverts, int k, const int* ptr, const int* nets,
                               const int* sigma, const int* ew, const int* part,
                               int* partial, unsigned char* crit) {
  int v = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= nverts) return;
  int from = part[v];
  int acc[16];
  for (int t = 0; t < 16; ++t) acc[t] = 0;
  unsigned char c = 0;
  if (from >= 0 && from < k) {
    for (int t = ptr[v]; t < ptr[v + 1]; ++t) {
      int le = nets[t];
      const int* s = sigma + (size_t)le * k;
      int w = ew[le];
      if (s[from] == 1) c = 1;
      for (int to = 0; to < k; ++to) {
        if (to == from) continue;
        int from_single = s[from] == 1;
        int to_empty = s[to] == 0;
        acc[to] += (from_single - to_empty) * w;
      }
    }
  }
  crit[v] = c;
  for (int to = 0; to < k; ++to) partial[(size_t)v * k + to] = acc[to];
}

__global__ void apply_kernel(int n, const int* verts, const int* tos, int* part, const int* ptr,
                             const int* nets, int* sigma, int k) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  int v = verts[i];
  int to = tos[i];
  int from = part[v];
  if (from == to || from < 0 || to < 0 || from >= k || to >= k) return;
  for (int t = ptr[v]; t < ptr[v + 1]; ++t) {
    int le = nets[t];
    atomicAdd(sigma + (size_t)le * k + from, -1);
    atomicAdd(sigma + (size_t)le * k + to, 1);
  }
  part[v] = to;
}

}  // namespace

void owned_gpu_release();

int owned_gpu_bind(int ngpu, int nverts, int nnets, int k, const int* v_ptr, const int* v_nets,
                   const int* e_w, const int* sigma, const int* part, int* gpus_out,
                   int64_t* resident_out) {
  owned_gpu_release();
  if (gpus_out) *gpus_out = 0;
  if (resident_out) *resident_out = 0;
  if (nverts <= 0 || nnets < 0 || k <= 1 || k > 16) return 0;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) return 0;
  int use = ndev;
  if (ngpu > 0 && ngpu < use) use = ngpu;
  if ((size_t)nverts * (size_t)k > 400000000ull) return 0;

  g_dev.resize(use);
  if (cudaMallocHost(&h_partial, (size_t)nverts * k * sizeof(int)) != cudaSuccess) {
    free_dev();
    return 0;
  }
  if (cudaMallocHost(&h_crit, (size_t)nverts) != cudaSuccess) {
    free_dev();
    return 0;
  }

  int64_t resident = 0;
  for (int d = 0; d < use; ++d) {
    Dev& dev = g_dev[d];
    dev.begin = (int)((int64_t)d * nnets / use);
    int end = (int)((int64_t)(d + 1) * nnets / use);
    dev.nloc = end - dev.begin;
    cudaSetDevice(d);
    if (cudaStreamCreate(&dev.stream) != cudaSuccess) {
      std::fprintf(stderr, "[owned] stream create failed on device %d\n", d);
      free_dev();
      return 0;
    }
    std::vector<int> ptr(nverts + 1, 0);
    for (int v = 0; v < nverts; ++v) {
      int c = 0;
      for (int t = v_ptr[v]; t < v_ptr[v + 1]; ++t) {
        int e = v_nets[t];
        if (e >= dev.begin && e < end) c++;
      }
      ptr[v + 1] = ptr[v] + c;
    }
    std::vector<int> nets(ptr[nverts]);
    std::vector<int> cursor = ptr;
    for (int v = 0; v < nverts; ++v) {
      for (int t = v_ptr[v]; t < v_ptr[v + 1]; ++t) {
        int e = v_nets[t];
        if (e >= dev.begin && e < end) nets[cursor[v]++] = e - dev.begin;
      }
    }
    auto ok = [&](cudaError_t e) {
      if (e == cudaSuccess) return true;
      std::fprintf(stderr, "[owned] cuda error device %d: %s\n", d, cudaGetErrorString(e));
      return false;
    };
    bool good = ok(cudaMalloc(&dev.d_ptr, (size_t)(nverts + 1) * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_nets, (size_t)std::max(ptr[nverts], 1) * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_sigma,
                              (size_t)std::max(dev.nloc, 1) * k * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_ew, (size_t)std::max(dev.nloc, 1) * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_part, (size_t)nverts * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_partial, (size_t)nverts * k * sizeof(int))) &&
                ok(cudaMalloc(&dev.d_crit, (size_t)nverts));
    if (!good) {
      free_dev();
      return 0;
    }
    if (!ok(cudaMemcpy(dev.d_ptr, ptr.data(), (size_t)(nverts + 1) * sizeof(int),
                       cudaMemcpyHostToDevice)) ||
        (ptr[nverts] > 0 &&
         !ok(cudaMemcpy(dev.d_nets, nets.data(), (size_t)ptr[nverts] * sizeof(int),
                        cudaMemcpyHostToDevice))) ||
        (dev.nloc > 0 &&
         !ok(cudaMemcpy(dev.d_sigma, sigma + (size_t)dev.begin * k,
                        (size_t)dev.nloc * k * sizeof(int), cudaMemcpyHostToDevice))) ||
        (dev.nloc > 0 && !ok(cudaMemcpy(dev.d_ew, e_w + dev.begin, (size_t)dev.nloc * sizeof(int),
                                        cudaMemcpyHostToDevice))) ||
        !ok(cudaMemcpy(dev.d_part, part, (size_t)nverts * sizeof(int), cudaMemcpyHostToDevice))) {
      free_dev();
      return 0;
    }
    resident += (int64_t)dev.nloc * k * (int64_t)sizeof(int);
    resident += (int64_t)ptr[nverts] * (int64_t)sizeof(int);
    resident += (int64_t)nverts * (int64_t)sizeof(int);
  }
  g_nverts = nverts;
  g_k = k;
  g_use = use;
  if (gpus_out) *gpus_out = use;
  if (resident_out) *resident_out = resident;
  cudaSetDevice(0);
  return 1;
}

int64_t owned_gpu_snapshot(int* partial_sum, unsigned char* crit) {
  if (g_use <= 0) return 0;
  int64_t bytes = 0;
  int threads = 256;
  int blocks = (g_nverts + threads - 1) / threads;
  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    partial_kernel<<<blocks, threads, 0, dev.stream>>>(
        g_nverts, g_k, dev.d_ptr, dev.d_nets, dev.d_sigma, dev.d_ew, dev.d_part, dev.d_partial,
        dev.d_crit);
  }
  for (int d = 0; d < g_use; ++d) {
    cudaSetDevice(d);
    Dev& dev = g_dev[d];
    cudaMemcpyAsync(h_partial, dev.d_partial, (size_t)g_nverts * g_k * sizeof(int),
                    cudaMemcpyDeviceToHost, dev.stream);
    cudaMemcpyAsync(h_crit, dev.d_crit, (size_t)g_nverts, cudaMemcpyDeviceToHost, dev.stream);
    cudaStreamSynchronize(dev.stream);
    bytes += (int64_t)g_nverts * g_k * (int64_t)sizeof(int) + g_nverts;
    for (int i = 0; i < g_nverts * g_k; ++i) partial_sum[i] += h_partial[i];
    for (int v = 0; v < g_nverts; ++v) crit[v] = (unsigned char)(crit[v] | h_crit[v]);
  }
  cudaSetDevice(0);
  return bytes;
}

int64_t owned_gpu_apply(int nmoves, const int* verts, const int* tos) {
  if (g_use <= 0 || nmoves <= 0) return 0;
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
      if (cudaMalloc(&dev.d_mv, (size_t)nmoves * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&dev.d_mt, (size_t)nmoves * sizeof(int)) != cudaSuccess) {
        cudaFree(dev.d_mv);
        cudaFree(dev.d_mt);
        dev.d_mv = dev.d_mt = nullptr;
        std::fprintf(stderr, "[owned] apply alloc failed\n");
        continue;
      }
      dev.mv_cap = nmoves;
    }
    cudaMemcpyAsync(dev.d_mv, verts, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice,
                    dev.stream);
    cudaMemcpyAsync(dev.d_mt, tos, (size_t)nmoves * sizeof(int), cudaMemcpyHostToDevice,
                    dev.stream);
    apply_kernel<<<blocks, threads, 0, dev.stream>>>(nmoves, dev.d_mv, dev.d_mt, dev.d_part,
                                                     dev.d_ptr, dev.d_nets, dev.d_sigma, g_k);
    cudaStreamSynchronize(dev.stream);
    bytes += (int64_t)nmoves * 2 * (int64_t)sizeof(int);
  }
  cudaSetDevice(0);
  return bytes;
}

void owned_gpu_release() { free_dev(); }

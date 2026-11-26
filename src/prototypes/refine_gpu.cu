#include "prototypes/refine_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int state_of(const uint8_t* floor, const int* mobile, int k, int e, int p) {
  size_t i = (size_t)e * (size_t)k + (size_t)p;
  int f = floor[i];
  if (f >= 2) return 2;
  int s = f + mobile[i];
  return s > 2 ? 2 : s;
}

void best_on_host(int n_active, int k, int nnets, const int* v_ptr,
                  const int* v_nets, const int* part, const uint8_t* floor,
                  const int* mobile, const int* e_w, std::vector<int>& best_to,
                  std::vector<int>& best_gain) {
  best_to.assign(n_active, -1);
  best_gain.assign(n_active, 0);
  for (int i = 0; i < n_active; ++i) {
    int from = part[i];
    int bt = -1, bg = 0;
    bool any = false;
    for (int to = 0; to < k; ++to) {
      if (to == from) continue;
      int g = 0;
      for (int t = v_ptr[i]; t < v_ptr[i + 1]; ++t) {
        int e = v_nets[t];
        if (e < 0 || e >= nnets) continue;
        int nb = 0, s_from = 0, s_to = 0;
        for (int p = 0; p < k; ++p) {
          int s = state_of(floor, mobile, k, e, p);
          if (s > 0) nb++;
          if (p == from) s_from = s;
          if (p == to) s_to = s;
        }
        int na = nb;
        if (s_from == 1) na--;
        if (s_to == 0) na++;
        int w = e_w ? e_w[e] : 1;
        g += (nb - 1) * w - (na - 1) * w;
      }
      if (!any || g > bg || (g == bg && to < bt)) {
        any = true;
        bg = g;
        bt = to;
      }
    }
    best_to[i] = bt;
    best_gain[i] = bg;
  }
}

__device__ int d_state(const uint8_t* floor, const int* mobile, int k, int e,
                       int p) {
  size_t i = (size_t)e * (size_t)k + (size_t)p;
  int f = floor[i];
  if (f >= 2) return 2;
  int s = f + mobile[i];
  return s > 2 ? 2 : s;
}

__global__ void best_gain_kernel(int n_active, int k, int nnets, const int* v_ptr,
                                 const int* v_nets, const int* part,
                                 const uint8_t* floor, const int* mobile,
                                 const int* e_w, int* best_to, int* best_gain) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_active) return;
  int from = part[i];
  int bt = -1, bg = 0;
  bool any = false;
  for (int to = 0; to < k; ++to) {
    if (to == from) continue;
    int g = 0;
    for (int t = v_ptr[i]; t < v_ptr[i + 1]; ++t) {
      int e = v_nets[t];
      if (e < 0 || e >= nnets) continue;
      int nb = 0, s_from = 0, s_to = 0;
      for (int p = 0; p < k; ++p) {
        int s = d_state(floor, mobile, k, e, p);
        if (s > 0) nb++;
        if (p == from) s_from = s;
        if (p == to) s_to = s;
      }
      int na = nb;
      if (s_from == 1) na--;
      if (s_to == 0) na++;
      int w = e_w ? e_w[e] : 1;
      g += (nb - 1) * w - (na - 1) * w;
    }
    if (!any || g > bg || (g == bg && to < bt)) {
      any = true;
      bg = g;
      bt = to;
    }
  }
  best_to[i] = bt;
  best_gain[i] = bg;
}

}  // namespace

GpuGainReport gpu_match_gains(int n_active, int k, int nnets, const int* v_ptr,
                              const int* v_nets, const int* part,
                              const uint8_t* floor, const int* mobile,
                              const int* e_w, const int* cpu_to,
                              const int* cpu_gain) {
  GpuGainReport rep;
  rep.n_active = n_active;
  if (n_active <= 0 || k <= 1 || k > 16 || nnets < 0) {
    rep.note = "skipped";
    return rep;
  }
  int ndev = 0;
  cudaError_t err = cudaGetDeviceCount(&ndev);
  if (err != cudaSuccess || ndev < 1) {
    rep.note = err != cudaSuccess ? cudaGetErrorString(err) : "no device";
    return rep;
  }
  int use = ndev;
  if (const char* env = std::getenv("REFINE_NGPU")) {
    int req = std::atoi(env);
    if (req > 0 && req < use) use = req;
  }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) rep.device = prop.name;
  rep.available = use;

  struct Slot {
    int lo = 0, hi = 0, nloc = 0, npins = 0;
    int* d_ptr = nullptr;
    int* d_nets = nullptr;
    int* d_part = nullptr;
    int* d_mob = nullptr;
    int* d_ew = nullptr;
    int* d_to = nullptr;
    int* d_gain = nullptr;
    uint8_t* d_floor = nullptr;
    cudaStream_t stream = nullptr;
  };
  std::vector<Slot> slots(use);
  auto cleanup = [&]() {
    for (int d = 0; d < use; ++d) {
      cudaSetDevice(d);
      cudaFree(slots[d].d_ptr);
      cudaFree(slots[d].d_nets);
      cudaFree(slots[d].d_part);
      cudaFree(slots[d].d_mob);
      cudaFree(slots[d].d_ew);
      cudaFree(slots[d].d_floor);
      cudaFree(slots[d].d_to);
      cudaFree(slots[d].d_gain);
      if (slots[d].stream) cudaStreamDestroy(slots[d].stream);
    }
    cudaSetDevice(0);
  };

  size_t floor_n = (size_t)nnets * (size_t)k;
  std::vector<std::vector<int>> local_ptr(use);
  bool reg_floor = false, reg_mob = false;
  if (floor && floor_n &&
      cudaHostRegister(const_cast<uint8_t*>(floor), floor_n, cudaHostRegisterPortable) ==
          cudaSuccess)
    reg_floor = true;
  if (mobile && floor_n &&
      cudaHostRegister(const_cast<int*>(mobile), floor_n * sizeof(int),
                       cudaHostRegisterPortable) == cudaSuccess)
    reg_mob = true;
  auto unreg = [&]() {
    if (reg_floor) cudaHostUnregister(const_cast<uint8_t*>(floor));
    if (reg_mob) cudaHostUnregister(const_cast<int*>(mobile));
    reg_floor = false;
    reg_mob = false;
  };

  std::vector<int> got_to(n_active), got_gain(n_active);
  auto wall0 = std::chrono::steady_clock::now();
  for (int d = 0; d < use; ++d) {
    Slot& s = slots[d];
    s.lo = (int)((int64_t)n_active * d / use);
    s.hi = (int)((int64_t)n_active * (d + 1) / use);
    s.nloc = s.hi - s.lo;
    if (s.nloc <= 0) continue;
    int pin0 = v_ptr[s.lo];
    int pin1 = v_ptr[s.hi];
    s.npins = pin1 - pin0;
    local_ptr[d].resize(s.nloc + 1);
    for (int i = 0; i <= s.nloc; ++i) local_ptr[d][i] = v_ptr[s.lo + i] - pin0;
    cudaSetDevice(d);
    if (cudaStreamCreate(&s.stream) != cudaSuccess) {
      cleanup();
      unreg();
      rep.available = 0;
      rep.note = "stream create failed";
      return rep;
    }
    bool ok = cudaMalloc(&s.d_ptr, (size_t)(s.nloc + 1) * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_nets, (size_t)std::max(s.npins, 1) * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_part, (size_t)s.nloc * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_floor, floor_n * sizeof(uint8_t)) == cudaSuccess &&
              cudaMalloc(&s.d_mob, floor_n * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_ew, (size_t)std::max(nnets, 1) * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_to, (size_t)s.nloc * sizeof(int)) == cudaSuccess &&
              cudaMalloc(&s.d_gain, (size_t)s.nloc * sizeof(int)) == cudaSuccess;
    if (!ok) {
      err = cudaGetLastError();
      cleanup();
      unreg();
      rep.available = 0;
      rep.note = cudaGetErrorString(err);
      return rep;
    }
    cudaMemcpyAsync(s.d_ptr, local_ptr[d].data(), (size_t)(s.nloc + 1) * sizeof(int),
                    cudaMemcpyHostToDevice, s.stream);
    if (s.npins > 0)
      cudaMemcpyAsync(s.d_nets, v_nets + pin0, (size_t)s.npins * sizeof(int),
                      cudaMemcpyHostToDevice, s.stream);
    cudaMemcpyAsync(s.d_part, part + s.lo, (size_t)s.nloc * sizeof(int), cudaMemcpyHostToDevice,
                    s.stream);
    cudaMemcpyAsync(s.d_floor, floor, floor_n, cudaMemcpyHostToDevice, s.stream);
    cudaMemcpyAsync(s.d_mob, mobile, floor_n * sizeof(int), cudaMemcpyHostToDevice, s.stream);
    if (nnets > 0 && e_w)
      cudaMemcpyAsync(s.d_ew, e_w, (size_t)nnets * sizeof(int), cudaMemcpyHostToDevice, s.stream);
  }
  for (int d = 0; d < use; ++d) {
    Slot& s = slots[d];
    if (s.nloc <= 0) continue;
    cudaSetDevice(d);
    int blocks = (s.nloc + 127) / 128;
    best_gain_kernel<<<blocks, 128, 0, s.stream>>>(s.nloc, k, nnets, s.d_ptr, s.d_nets, s.d_part,
                                                   s.d_floor, s.d_mob, s.d_ew, s.d_to, s.d_gain);
  }
  for (int d = 0; d < use; ++d) {
    Slot& s = slots[d];
    if (s.nloc <= 0) continue;
    cudaSetDevice(d);
    cudaMemcpyAsync(got_to.data() + s.lo, s.d_to, (size_t)s.nloc * sizeof(int),
                    cudaMemcpyDeviceToHost, s.stream);
    cudaMemcpyAsync(got_gain.data() + s.lo, s.d_gain, (size_t)s.nloc * sizeof(int),
                    cudaMemcpyDeviceToHost, s.stream);
    err = cudaStreamSynchronize(s.stream);
    if (err != cudaSuccess) {
      cleanup();
      unreg();
      rep.available = 0;
      rep.note = cudaGetErrorString(err);
      return rep;
    }
  }
  rep.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                   .count();
  cleanup();
  unreg();
  cudaSetDevice(0);

  const int* ref_to = cpu_to;
  const int* ref_gain = cpu_gain;
  std::vector<int> local_to, local_gain;
  if (!ref_to || !ref_gain) {
    auto t0 = std::chrono::steady_clock::now();
    best_on_host(n_active, k, nnets, v_ptr, v_nets, part, floor, mobile, e_w, local_to,
                 local_gain);
    rep.cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                     .count();
    ref_to = local_to.data();
    ref_gain = local_gain.data();
  }
  for (int i = 0; i < n_active; ++i)
    if (got_to[i] != ref_to[i] || got_gain[i] != ref_gain[i]) rep.mismatches++;

  char buf[192];
  std::snprintf(buf, sizeof(buf), "%dx %s gpu %.1fms mismatches %d", use, rep.device.c_str(),
                rep.gpu_ms, rep.mismatches);
  rep.note = buf;
  return rep;
}

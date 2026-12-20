#pragma once
// Shared MPI + CUDA startup check ensuring distinct physical GPUs per local rank
// (returns 0 on success, 77 for CTest SKIP, or 1 on hard CUDA error).

#include <cuda_runtime.h>
#include <mpi.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/device_dist_graph.hpp"

namespace gpu {

inline int get_local_node_rank(MPI_Comm world, int* local_size = nullptr,
                               MPI_Comm* shm_out = nullptr) {
  MPI_Comm shm_comm = MPI_COMM_NULL;
  MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
  int local_rank = 0;
  MPI_Comm_rank(shm_comm, &local_rank);
  if (local_size) MPI_Comm_size(shm_comm, local_size);
  if (shm_out) {
    *shm_out = shm_comm;
  } else {
    MPI_Comm_free(&shm_comm);
  }
  return local_rank;
}

inline int bind_and_check_local_cuda_devices(MPI_Comm world, int rank, bool allow_shared_gpu) {
  int local_size = 1;
  MPI_Comm shm = MPI_COMM_NULL;
  const int local_rank = get_local_node_rank(world, &local_size, &shm);

  int skip = 0;
  int fail = 0;
  char detail[256] = {0};

  int dev_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&dev_count);
  int bound = 0;
  if (err == cudaSuccess && dev_count > 0) {
    bound = gpu::gpu_set_device_for_rank(local_rank) ? 1 : 0;
  }

  int all_bound = 0;
  MPI_Allreduce(&bound, &all_bound, 1, MPI_INT, MPI_MIN, shm);
  if (!all_bound) {
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
      skip = 1;
      std::snprintf(detail, sizeof(detail), "no usable CUDA device (%s)", cudaGetErrorString(err));
    } else if (err != cudaSuccess) {
      fail = 1;
      std::snprintf(detail, sizeof(detail), "cudaGetDeviceCount: %s", cudaGetErrorString(err));
    } else if (dev_count <= 0) {
      fail = 1;
      std::snprintf(detail, sizeof(detail), "cudaGetDeviceCount reported no devices");
    } else {
      fail = 1;
      std::snprintf(detail, sizeof(detail), "failed to bind CUDA device");
    }
  } else {
    int dev = 0;
    cudaDeviceProp prop{};
    const int props_ok = (cudaGetDevice(&dev) == cudaSuccess &&
                          cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
                             ? 1
                             : 0;
    int all_props = 0;
    MPI_Allreduce(&props_ok, &all_props, 1, MPI_INT, MPI_MIN, shm);
    if (!all_props) {
      if (!props_ok) {
        fail = 1;
        std::snprintf(detail, sizeof(detail), "cudaGetDeviceProperties failed");
      }
    } else {
      static constexpr int kSlot = 16;
      char uuid[kSlot];
      std::memcpy(uuid, prop.uuid.bytes, sizeof(uuid));
      int lsize = 1;
      MPI_Comm_size(shm, &lsize);
      std::vector<char> all((size_t)lsize * kSlot, 0);
      if (MPI_Allgather(uuid, kSlot, MPI_CHAR, all.data(), kSlot, MPI_CHAR, shm) != MPI_SUCCESS) {
        fail = 1;
        std::snprintf(detail, sizeof(detail), "MPI_Allgather of CUDA UUIDs failed");
      } else {
        for (int i = 0; i < lsize && !skip; ++i) {
          for (int j = i + 1; j < lsize; ++j) {
            if (!allow_shared_gpu &&
                std::memcmp(&all[(size_t)i * kSlot], &all[(size_t)j * kSlot], kSlot) == 0) {
              skip = 1;
              std::snprintf(detail, sizeof(detail),
                            "%d local MPI rank(s) bind the same CUDA device; use at most one "
                            "rank per GPU",
                            lsize);
              break;
            }
          }
        }
      }
    }
  }

  int loc_verdict[2] = {skip, fail};
  int shm_verdict[2] = {0, 0};
  MPI_Allreduce(loc_verdict, shm_verdict, 2, MPI_INT, MPI_MAX, shm);
  skip = shm_verdict[0];
  fail = shm_verdict[1];

  int shm_rank = 0;
  MPI_Comm_rank(shm, &shm_rank);
  if (skip && shm_rank == 0) {
    std::printf("[SKIP] %s\n",
                detail[0] ? detail : "local ranks cannot bind distinct CUDA devices");
    std::fflush(stdout);
  }
  if (fail) {
    std::fprintf(stderr, "[FAIL] rank %d: %s\n", rank,
                 detail[0] ? detail : "CUDA device setup failed on a peer rank");
  }
  int any_fail = 0, any_skip = 0;
  MPI_Allreduce(&fail, &any_fail, 1, MPI_INT, MPI_MAX, world);
  MPI_Allreduce(&skip, &any_skip, 1, MPI_INT, MPI_MAX, world);
  MPI_Comm_free(&shm);
  if (any_fail) {
    if (rank == 0) std::fprintf(stderr, "[FAIL] CUDA device setup failed on at least one rank\n");
    return 1;
  }
  if (any_skip) {
    if (rank == 0 && !skip) {
      std::printf(
          "[SKIP] at least one node cannot map local MPI ranks to distinct CUDA devices\n");
      std::fflush(stdout);
    }
    return 77;
  }
  return 0;
}

}  // namespace gpu

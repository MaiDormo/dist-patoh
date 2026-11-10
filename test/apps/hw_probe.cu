// One-node (and, with MPI, two-node) latency and bandwidth probe.
// Prints CSV rows: kind,bytes,us,note
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef HW_NCCL
#include <nccl.h>
#endif
#ifdef HW_MPI
#include <mpi.h>
#endif

__global__ void empty_kernel() {}

static float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0;
  cudaEventElapsedTime(&ms, a, b);
  return ms;
}

static int probe_device(int dev) {
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 1;
  std::printf("device,%d,%s,%d,%d,%.0f\n", dev, p.name, p.major, p.minor,
              (double)p.totalGlobalMem / (1024.0 * 1024.0));
  char bus[32] = {};
  cudaDeviceGetPCIBusId(bus, sizeof(bus), dev);
  std::printf("pci,%d,%s\n", dev, bus);
  return 0;
}

static int probe_p2p(int n) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int can = 0;
      cudaDeviceCanAccessPeer(&can, i, j);
      std::printf("peer,%d,%d,%d\n", i, j, can);
      if (!can) continue;
      cudaSetDevice(i);
      cudaError_t en = cudaDeviceEnablePeerAccess(j, 0);
      if (en != cudaSuccess && en != cudaErrorPeerAccessAlreadyEnabled)
        std::printf("peer_enable,%d,%d,%s\n", i, j, cudaGetErrorString(en));
      cudaGetLastError();
    }
  const size_t sizes[] = {8, 4096, 1 << 20, 64 << 20};
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      int can = 0;
      cudaDeviceCanAccessPeer(&can, i, j);
      cudaSetDevice(i);
      cudaStream_t stream;
      cudaStreamCreate(&stream);
      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      for (size_t bytes : sizes) {
        void *a = nullptr, *b = nullptr;
        cudaSetDevice(i);
        cudaMalloc(&a, bytes);
        cudaSetDevice(j);
        cudaMalloc(&b, bytes);
        cudaSetDevice(i);
        cudaMemset(a, 1, bytes);
        cudaDeviceSynchronize();
        int reps = bytes <= 4096 ? 200 : 10;
        for (int r = 0; r < 5; ++r) cudaMemcpyPeerAsync(b, j, a, i, bytes, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(ev0, stream);
        for (int r = 0; r < reps; ++r)
          cudaMemcpyPeerAsync(b, j, a, i, bytes, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        cudaError_t err = cudaGetLastError();
        float ms = elapsed_ms(ev0, ev1);
        double us = (ms * 1000.0) / reps;
        double gbps = ms > 0 ? ((double)bytes * reps) / (ms * 1e-3) / 1e9 : 0;
        std::printf("p2p,%zu,%.3f,dev%d-%d,peer=%d,gbps=%.3f,err=%s\n", bytes, us, i, j,
                    can, gbps, cudaGetErrorString(err));
        cudaSetDevice(i);
        cudaFree(a);
        cudaSetDevice(j);
        cudaFree(b);
      }
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      cudaStreamDestroy(stream);
    }
  }
  return 0;
}

static int probe_launch() {
  cudaSetDevice(0);
  for (int i = 0; i < 10; ++i) empty_kernel<<<1, 32>>>();
  cudaDeviceSynchronize();
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  const int reps = 200;
  cudaEventRecord(ev0);
  for (int i = 0; i < reps; ++i) empty_kernel<<<1, 32>>>();
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  std::printf("launch,0,%.3f,batched_empty\n", elapsed_ms(ev0, ev1) * 1000.0 / reps);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  empty_kernel<<<1, 32, 0, stream>>>();
  cudaGraph_t graph;
  cudaStreamEndCapture(stream, &graph);
  cudaGraphExec_t exec;
  if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess) {
    cudaEventRecord(ev0);
    for (int i = 0; i < reps; ++i) cudaGraphLaunch(exec, stream);
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    std::printf("graph,0,%.3f,empty\n", elapsed_ms(ev0, ev1) * 1000.0 / reps);
    cudaGraphExecDestroy(exec);
  } else {
    std::printf("graph,0,-1,instantiate_failed\n");
  }
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return 0;
}

#ifdef HW_NCCL
static int probe_nccl_local(int n) {
  std::vector<ncclComm_t> comms(n);
  std::vector<int> devs(n);
  for (int i = 0; i < n; ++i) devs[i] = i;
  ncclResult_t st = ncclCommInitAll(comms.data(), n, devs.data());
  if (st != ncclSuccess) {
    std::printf("nccl,0,-1,init_failed\n");
    return 0;
  }
  const size_t sizes[] = {8, 256, 4096, 1 << 16, 1 << 20, 8 << 20, 64 << 20};
  for (size_t bytes : sizes) {
    int count = (int)(bytes / sizeof(float));
    if (count < 1) count = 1;
    if ((size_t)count * (size_t)n * sizeof(float) > (size_t)256 << 20) continue;
    std::vector<float*> buf(n), gathered(n);
    for (int i = 0; i < n; ++i) {
      cudaSetDevice(i);
      cudaMalloc(&buf[i], (size_t)count * sizeof(float));
      cudaMalloc(&gathered[i], (size_t)count * (size_t)n * sizeof(float));
      cudaMemset(buf[i], 0, (size_t)count * sizeof(float));
    }
    // One process drives every GPU. Time the collective on device 0; the
    // group launch makes the others run in the same window.
    auto group = [&](int which) {
      ncclGroupStart();
      for (int i = 0; i < n; ++i) {
        if (which == 0)
          ncclAllReduce(buf[i], buf[i], count, ncclFloat, ncclSum, comms[i], 0);
        else if (which == 1)
          ncclBroadcast(buf[i], buf[i], count, ncclFloat, 0, comms[i], 0);
        else
          ncclAllGather(buf[i], gathered[i], count, ncclFloat, comms[i], 0);
      }
      ncclGroupEnd();
      for (int i = 0; i < n; ++i) {
        cudaSetDevice(i);
        cudaDeviceSynchronize();
      }
    };
    const char* names[] = {"nccl_allreduce", "nccl_broadcast", "nccl_allgather"};
    for (int which = 0; which < 3; ++which) {
      if (which == 2 && (size_t)count * (size_t)n * sizeof(float) > (64ull << 20))
        continue;
      group(which);
      cudaSetDevice(0);
      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      int reps = bytes <= 4096 ? 30 : 8;
      cudaEventRecord(ev0);
      for (int r = 0; r < reps; ++r) group(which);
      cudaSetDevice(0);
      cudaEventRecord(ev1);
      cudaEventSynchronize(ev1);
      std::printf("%s,%zu,%.3f,gpus=%d\n", names[which], (size_t)count * sizeof(float),
                  elapsed_ms(ev0, ev1) * 1000.0 / reps, n);
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }
    for (int i = 0; i < n; ++i) {
      cudaSetDevice(i);
      cudaFree(buf[i]);
      cudaFree(gathered[i]);
    }
  }
  for (int i = 0; i < n; ++i) ncclCommDestroy(comms[i]);
  return 0;
}

#ifdef HW_MPI
static int probe_nccl_ranks(int rank, int size) {
  int devs = 0;
  cudaGetDeviceCount(&devs);
  if (devs < 1) {
    if (rank == 0) std::printf("nccl,0,-1,no_device\n");
    return 0;
  }
  const char* local = getenv("SLURM_LOCALID");
  int dev = local ? std::atoi(local) % devs : rank % devs;
  cudaSetDevice(dev);
  ncclUniqueId id;
  if (rank == 0) ncclGetUniqueId(&id);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, size, id, rank) != ncclSuccess) {
    if (rank == 0) std::printf("nccl,0,-1,init_rank_failed\n");
    return 0;
  }
  const size_t sizes[] = {8, 256, 4096, 1 << 16, 1 << 20, 8 << 20};
  for (size_t bytes : sizes) {
    int count = (int)(bytes / sizeof(float));
    if (count < 1) count = 1;
    float* buf = nullptr;
    cudaMalloc(&buf, (size_t)count * sizeof(float));
    cudaMemset(buf, 0, (size_t)count * sizeof(float));
    float* extra = nullptr;
    cudaMalloc(&extra, (size_t)count * (size_t)size * sizeof(float));
    auto collective = [&](int which) {
      if (which == 0)
        ncclAllReduce(buf, buf, count, ncclFloat, ncclSum, comm, 0);
      else if (which == 1)
        ncclBroadcast(buf, buf, count, ncclFloat, 0, comm, 0);
      else
        ncclAllGather(buf, extra, count, ncclFloat, comm, 0);
    };
    const char* names[] = {"nccl_allreduce", "nccl_broadcast", "nccl_allgather"};
    for (int which = 0; which < 3; ++which) {
      collective(which);
      cudaDeviceSynchronize();
      MPI_Barrier(MPI_COMM_WORLD);
      cudaEvent_t ev0, ev1;
      cudaEventCreate(&ev0);
      cudaEventCreate(&ev1);
      int reps = bytes <= 4096 ? 30 : 8;
      cudaEventRecord(ev0);
      for (int r = 0; r < reps; ++r) collective(which);
      cudaEventRecord(ev1);
      cudaEventSynchronize(ev1);
      MPI_Barrier(MPI_COMM_WORLD);
      if (rank == 0)
        std::printf("%s,%zu,%.3f,ranks=%d\n", names[which],
                    (size_t)count * sizeof(float),
                    elapsed_ms(ev0, ev1) * 1000.0 / reps, size);
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
    }
    cudaFree(buf);
    cudaFree(extra);
  }
  ncclCommDestroy(comm);
  return 0;
}
#endif
#endif

#ifdef HW_MPI
static int probe_mpi() {
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    if (rank == 0) std::printf("mpi,0,-1,single_rank\n");
    return 0;
  }
  const int sizes[] = {8, 4096, 1 << 20, 8 << 20};
  std::vector<char> buf(8 << 20);
  for (int bytes : sizes) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    int reps = bytes <= 4096 ? 200 : 20;
    for (int r = 0; r < reps; ++r) {
      if (rank == 0) {
        MPI_Send(buf.data(), bytes, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
        MPI_Recv(buf.data(), bytes, MPI_CHAR, 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      } else if (rank == 1) {
        MPI_Recv(buf.data(), bytes, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Send(buf.data(), bytes, MPI_CHAR, 0, 1, MPI_COMM_WORLD);
      }
    }
    double us = (MPI_Wtime() - t0) * 1e6 / reps / 2.0;
    if (rank == 0) {
      double gbps = us > 0 ? ((double)bytes / 1e9) / (us * 1e-6) : 0;
      std::printf("mpi,%d,%.3f,pingpong,gbps=%.3f,ranks=%d\n", bytes, us, gbps, size);
    }
  }
  return 0;
}
#endif

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef HW_MPI
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
#else
  int rank = 0, size = 1;
  (void)argc;
  (void)argv;
#endif
  int n = 0;
  cudaGetDeviceCount(&n);
  if (rank == 0) {
    std::printf("kind,bytes,us,note\n");
    std::printf("ranks,%d,0,mpi_size\n", size);
    std::printf("devices,%d,0,visible\n", n);
    for (int d = 0; d < n; ++d) probe_device(d);
  }
#ifdef HW_MPI
  probe_mpi();
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  if (size == 1 && n > 0) {
    probe_p2p(n);
    probe_launch();
#ifdef HW_NCCL
    if (n > 1) probe_nccl_local(n);
#endif
  }
#if defined(HW_NCCL) && defined(HW_MPI)
  else if (size > 1) probe_nccl_ranks(rank, size);
#endif
#ifdef HW_MPI
  MPI_Finalize();
#endif
  return 0;
}

// NVSHMEM put latency. Ranks come from MPI. A failed init aborts inside
// nvshmemx_init_attr; the job records that exit code.
#include <mpi.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int devs = 0;
  cudaGetDeviceCount(&devs);
  if (devs > 0) cudaSetDevice(rank % devs);

  nvshmemx_uniqueid_t id = NVSHMEMX_UNIQUEID_INITIALIZER;
  if (rank == 0) nvshmemx_get_uniqueid(&id);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
  nvshmemx_set_attr_uniqueid_args(rank, size, &id, &attr);
  int st = nvshmemx_hostlib_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
  if (st != 0) {
    if (rank == 0) std::fprintf(stderr, "nvshmem init failed %d\n", st);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  int me = nvshmem_my_pe();
  int npes = nvshmem_n_pes();
  int peer = (me + 1) % npes;
  int* dest = (int*)nvshmem_malloc(sizeof(int));
  int* big = (int*)nvshmem_malloc(1 << 20);
  if (!dest || !big) {
    if (rank == 0) std::fprintf(stderr, "nvshmem_malloc failed\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  cudaMemset(dest, 0, sizeof(int));
  cudaMemset(big, 0, 1 << 20);
  nvshmem_barrier_all();
  const int reps = 200;
  cudaDeviceSynchronize();
  double t0 = MPI_Wtime();
  for (int i = 0; i < reps; ++i) {
    nvshmem_int_p(dest, i, peer);
    nvshmem_quiet();
  }
  cudaDeviceSynchronize();
  double us = (MPI_Wtime() - t0) * 1e6 / reps;
  nvshmem_barrier_all();
  t0 = MPI_Wtime();
  int big_reps = 20;
  for (int i = 0; i < big_reps; ++i) nvshmem_putmem(big, big, 1 << 20, peer);
  nvshmem_quiet();
  cudaDeviceSynchronize();
  double us_mb = (MPI_Wtime() - t0) * 1e6 / big_reps;
  if (me == 0) {
    std::printf("kind,bytes,us,note\n");
    std::printf("nvshmem_put,%d,%.3f,pes=%d\n", 4, us, npes);
    std::printf("nvshmem_put,%d,%.3f,pes=%d\n", 1 << 20, us_mb, npes);
  }
  nvshmem_free(dest);
  nvshmem_free(big);
  nvshmemx_hostlib_finalize();
  MPI_Finalize();
  return 0;
}

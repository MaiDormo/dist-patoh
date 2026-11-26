#!/usr/bin/env bash
# H0: peer-to-peer, launch, CUDA graph, NCCL, and (if it links) NVSHMEM.
# One node. Submit once per node with --nodelist.
#SBATCH --job-name=hw-probe
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/hw-probe-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/hw-probe-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
OUT=$ROOT/test/results_hw
mkdir -p "$OUT" "$ROOT/test/logs"
HOST=$(hostname -s)
echo "host $HOST cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
nvidia-smi -L || true
nvidia-smi topo -m || true
(command -v ibv_devinfo >/dev/null && ibv_devinfo) || echo "no ibv_devinfo"
ip -br link || true

BIN=$ROOT/test/build-scale-cuda/hw_probe
if [[ ! -x "$BIN" ]]; then
  echo "missing $BIN"
  exit 1
fi
timeout 150 "$BIN" | tee "$OUT/h0_${HOST}.csv" || echo "hw_probe exit $?"

NVSHMEM_ROOT=/opt/shares/NVHPC/nvhpc_24.7_cuda_12.5/Linux_x86_64/24.7/comm_libs/nvshmem
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
NVCC=$(command -v nvcc)
if [[ -x "$NVCC" && -d "$NVSHMEM_ROOT" && -x "$MPI_BIN/mpicxx" ]]; then
  echo "=== building hw_nvshmem"
  if "$NVCC" -O2 -std=c++17 -arch=sm_80 \
      -I"$NVSHMEM_ROOT/include" \
      -ccbin "$MPI_BIN/mpicxx" \
      "$ROOT/test/apps/hw_nvshmem.cu" \
      -L"$NVSHMEM_ROOT/lib" -lnvshmem_host -lcuda \
      -o "$ROOT/test/build-scale-cuda/hw_nvshmem"; then
    export LD_LIBRARY_PATH="$NVSHMEM_ROOT/lib:${LD_LIBRARY_PATH:-}"
    timeout 90 "$MPI_BIN/mpirun" --oversubscribe -np 4 "$ROOT/test/build-scale-cuda/hw_nvshmem" \
      | tee "$OUT/h0_nvshmem_${HOST}.csv" || echo "nvshmem run failed"
  else
    echo "nvshmem build failed"
  fi
else
  echo "nvshmem toolchain missing"
fi
echo "done"

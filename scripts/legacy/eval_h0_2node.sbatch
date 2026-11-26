#!/usr/bin/env bash
# H0 across edu01 and edu02: MPI ping-pong and, if NCCL was built with MPI, the
# same probe. NVSHMEM is attempted with 2 ranks.
#SBATCH --job-name=hw-probe-2n
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --time=00:40:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/hw-probe-2n-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/hw-probe-2n-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
OUT=$ROOT/test/results_hw
mkdir -p "$OUT" "$ROOT/test/logs"
echo "job ${SLURM_JOB_ID:-local} nodes ${SLURM_JOB_NODELIST:-?}"
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
export PATH="$MPI_BIN:$PATH"

BIN=$ROOT/test/build-scale-cuda/hw_probe
HOSTS=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -)
echo "hosts $HOSTS"
# This Open MPI has no SLURM PMI, so srun cannot launch it. mpirun uses its own starter.
timeout 180 "$MPI_BIN/mpirun" -np 2 --map-by ppr:1:node -host "$HOSTS" \
  -x LD_LIBRARY_PATH -x NCCL_IB_DISABLE -x NCCL_NET_GDR_DISABLE \
  "$BIN" | tee "$OUT/h0_2node.csv" || echo "hw_probe 2node failed"

NVSHMEM_ROOT=/opt/shares/NVHPC/nvhpc_24.7_cuda_12.5/Linux_x86_64/24.7/comm_libs/nvshmem
if [[ -x "$ROOT/test/build-scale-cuda/hw_nvshmem" ]]; then
  export LD_LIBRARY_PATH="$NVSHMEM_ROOT/lib:${LD_LIBRARY_PATH:-}"
  timeout 90 "$MPI_BIN/mpirun" -np 2 --map-by ppr:1:node -host "$HOSTS" \
    -x LD_LIBRARY_PATH \
    "$ROOT/test/build-scale-cuda/hw_nvshmem" \
    | tee "$OUT/h0_nvshmem_2node.csv" || echo "nvshmem 2node failed"
else
  echo "hw_nvshmem not built; single-node H0 builds it"
fi
echo "done"

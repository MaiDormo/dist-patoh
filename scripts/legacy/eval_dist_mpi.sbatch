#!/usr/bin/env bash
# Real MPI split. Gate: 4 ranks on edu01. Two-node: 8 ranks, 4 GPUs on each of
# edu01 and edu02. Open MPI here has no SLURM PMI, so the launch is mpirun.
#SBATCH --job-name=dist-mpi
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-mpi-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-mpi-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_dist_mpi
MAT=$ROOT/test/third_party/matrices
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
VARIANT="${VARIANT:-gate}"
NP=4
HOSTS=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | paste -sd, -)
HOSTARG="$HOSTS"
MAP="ppr:4:node"
EXTRA=()
MCA=()
if [[ "$VARIANT" == "two" ]]; then
  NP=8
  EXTRA=(--require-hosts 2)
  nh=$(echo "$HOSTS" | awk -F, '{print NF}')
  MAP="ppr:$((NP / nh)):node"
fi
if [[ "$VARIANT" == "cross" ]]; then
  # Four L40S cannot be taken on edu02: a standing reservation holds two of
  # them through 2026-12-31. A heterogeneous 4+2 step cannot start the second
  # node either, because this Open MPI has no SLURM PMI and compute nodes
  # refuse SSH. One allocation of two GPUs on each node is the shape that
  # actually places ranks on both machines.
  NP=4
  EXTRA=(--require-hosts 2)
  MAP="ppr:2:node"
fi
if [[ "$VARIANT" == "split" ]]; then
  # edu02 keeps two L40S inside a reservation through 2026-12-31, so four
  # GPUs there cannot be allocated. Four A30s on edu01 plus the two free L40S.
  # The batch step only sees edu01, so Open MPI must not take its host list
  # from SLURM. rsh/ssh launches the other two ranks on edu02.
  NP=6
  HOSTARG="edu01:4,edu02:2"
  MAP="slot"
  MCA=(--mca plm rsh --mca ras ^slurm)
  EXTRA=(--require-hosts 2)
fi
echo "variant=$VARIANT hosts=$HOSTS hostarg=$HOSTARG np=$NP map=$MAP job=${SLURM_JOB_ID:-local}"
env | grep -E '^SLURM_.*NODE' | sort

rc=0
for name in bcsstk13 consph; do
  echo "=== $name ==="
  "$MPI_BIN/mpirun" "${MCA[@]}" --oversubscribe -np "$NP" --map-by "$MAP" \
    --bind-to none --host "$HOSTARG" \
    -x OMP_NUM_THREADS -x LD_LIBRARY_PATH -x NCCL_IB_DISABLE -x NCCL_NET_GDR_DISABLE \
    "$BIN" --mtx "$MAT/${name}.mtx" "${EXTRA[@]}"
  one=$?
  if [[ $one -ne 0 ]]; then rc=$one; fi
done
exit "$rc"

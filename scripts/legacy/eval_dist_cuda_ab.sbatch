#!/bin/bash
#SBATCH --job-name=dist-cuda-ab
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-cuda-ab-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-cuda-ab-%j.err

set -euo pipefail
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
export PATH="$MPI_BIN:$PATH"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
MAT=$ROOT/test/third_party/matrices
BDIR=$ROOT/test/logs/build-$SLURM_JOB_ID
mkdir -p "$ROOT/test/logs" "$BDIR"

echo "HOST=$(hostname) JOB=$SLURM_JOB_ID"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cmake -S "$ROOT/test" -B "$BDIR" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build "$BDIR" --target check_dist_patoh eval_dist_mpi -j 8
BIN=$BDIR/eval_dist_mpi
"$BDIR/check_dist_patoh"

"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" --self-check
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 8 "$BIN" --self-check

COMMON=(
  --k 2 --eps 0.05 --seed 1
  --schema owner --coarsen agg --cmax-mode level
  --merge-frac 0.6 --tau-net 64 --hub-cap 64
  --hub-fallback 0 --node-size 4 --node-local-rounds 2
  --refine jet_par --twohop-dist 1 --hub-chunk 1 --deep-mgp 1
  --net-dedup 1 --topo-dedup 1 --vcycles 1 --flow-corridor 1
  --flow-corr-max-n 8000 --polish-max-n 25000 --jet-patience 2
  --jet-fine-rounds 6 --parallel-fold-seeds 1 --fold-flow-max-pins 25000
  --min-shrink-pct 0.04 --band-polish-max-v 10000 --skip-jet-on-polish 1
)

for name in consph torso1 web-Google webbase-1M shipsec1 cant com-youtube; do
  mtx="$MAT/$name.mtx"
  if [[ ! -f "$mtx" ]]; then
    echo "SKIP missing $mtx"
    continue
  fi
  for cu in 0 1; do
    echo "=== RUN name=$name cuda=$cu ==="
    "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
      --mtx "$mtx" --name "${name}_cu${cu}" "${COMMON[@]}" --cuda "$cu" \
      | grep -E "^RESULT"
  done
done

for cu in 0 1; do
  echo "=== RUN name=torso1_msp008 cuda=$cu ==="
  "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
    --mtx "$MAT/torso1.mtx" --name "torso1_msp008_cu${cu}" "${COMMON[@]}" \
    --min-shrink-pct 0.08 --cuda "$cu" \
    | grep -E "^RESULT"
done

QUAL=(
  --k 2 --eps 0.05 --seed 1
  --schema owner --coarsen agg --cmax-mode level
  --merge-frac 0.6 --tau-net 64 --hub-cap 64
  --hub-fallback 0 --node-size 4 --node-local-rounds 2
  --refine jet_par --twohop-dist 1 --hub-chunk 1 --deep-mgp 1
  --net-dedup 1 --topo-dedup 1 --vcycles 2 --flow-corridor 1
  --flow-corr-max-n 16000 --polish-max-n 25000 --jet-patience 3
  --jet-fine-rounds 8 --parallel-fold-seeds 1 --fold-flow-max-pins 50000
  --min-shrink-pct 0.03 --band-polish-max-v 20000 --skip-jet-on-polish 1
)

for cu in 0 1; do
  echo "=== RUN name=com-youtube_qual cuda=$cu ==="
  "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
    --mtx "$MAT/com-youtube.mtx" --name "com-youtube_qual_cu${cu}" "${QUAL[@]}" \
    --cuda "$cu" \
    | grep -E "^RESULT"
done

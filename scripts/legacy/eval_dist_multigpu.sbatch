#!/bin/bash
#SBATCH --job-name=dist-l40s-test
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-multigpu-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-multigpu-%j.err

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
BIN=$ROOT/test/logs/build-1541722/eval_dist_mpi
if [[ ! -x "$BIN" ]]; then
  BDIR=$ROOT/test/logs/build-$SLURM_JOB_ID
  mkdir -p "$BDIR"
  cmake -S "$ROOT/test" -B "$BDIR" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
  cmake --build "$BDIR" --target eval_dist_mpi -j 8
  BIN=$BDIR/eval_dist_mpi
fi

echo "HOST=$(hostname) JOB=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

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

echo "=== PART A: com-youtube CUDA A/B (np=4, L40S) ==="
for cu in 0 1; do
  "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
    --mtx "$MAT/com-youtube.mtx" --name "com-youtube_fast_cu${cu}" "${COMMON[@]}" --cuda "$cu" \
    | grep -E "^RESULT"
done
for cu in 0 1; do
  "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
    --mtx "$MAT/com-youtube.mtx" --name "com-youtube_qual_cu${cu}" \
    --k 2 --eps 0.05 --seed 1 --schema owner --coarsen agg --cmax-mode level \
    --merge-frac 0.6 --tau-net 64 --hub-cap 64 --hub-fallback 0 --node-size 4 --node-local-rounds 2 \
    --refine jet_par --twohop-dist 1 --hub-chunk 1 --deep-mgp 1 --net-dedup 1 --topo-dedup 1 \
    --vcycles 2 --flow-corridor 1 --flow-corr-max-n 16000 --polish-max-n 25000 --jet-patience 3 \
    --jet-fine-rounds 8 --parallel-fold-seeds 1 --fold-flow-max-pins 50000 \
    --min-shrink-pct 0.03 --band-polish-max-v 20000 --skip-jet-on-polish 1 --cuda "$cu" \
    | grep -E "^RESULT"
done

echo "=== PART B: np=1 vs np=2 vs np=4 on 1x L40S (cuda=1) ==="
for name in shipsec1 web-Google webbase-1M com-youtube; do
  mtx="$MAT/$name.mtx"
  for np in 1 2 4; do
    "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np "$np" "$BIN" \
      --mtx "$mtx" --name "${name}_np${np}_cu1" "${COMMON[@]}" --cuda 1 | grep -E "^RESULT"
  done
done

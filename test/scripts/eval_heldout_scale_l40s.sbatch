#!/bin/bash
#SBATCH --job-name=dist-heldout
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --time=00:25:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-heldout-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-heldout-%j.err

set -euo pipefail
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/lib:${LD_LIBRARY_PATH:-}"
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
export PATH="$MPI_BIN:$PATH"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
MAT=$ROOT/test/third_party/matrices
ZOLTAN_BIN=$ROOT/test/build/zoltan_part
SCORE_BIN=$ROOT/test/build/score_part
BDIR=$ROOT/test/logs/build-$SLURM_JOB_ID
TMPPART=$ROOT/test/logs/parts-$SLURM_JOB_ID
mkdir -p "$ROOT/test/logs" "$BDIR" "$TMPPART"

echo "HOST=$(hostname) JOB=$SLURM_JOB_ID"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cmake -S "$ROOT/test" -B "$BDIR" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build "$BDIR" --target eval_dist_mpi -j 8
BIN=$BDIR/eval_dist_mpi

COMMON=(
  --eps 0.05 --seed 1
  --schema owner --coarsen agg --cmax-mode level
  --merge-frac 0.6 --tau-net 64 --hub-cap 64
  --hub-fallback 0 --node-size 4 --node-local-rounds 2
  --refine jet_par --twohop-dist 1 --hub-chunk 1 --deep-mgp 1
  --net-dedup 1 --topo-dedup 1 --vcycles 1 --flow-corridor 1
  --flow-corr-max-n 8000 --polish-max-n 25000 --jet-patience 2
  --jet-fine-rounds 6 --parallel-fold-seeds 1 --fold-flow-max-pins 25000
  --min-shrink-pct 0.04 --band-polish-max-v 10000 --skip-jet-on-polish 1
)

run_zoltan() {
  local name="$1"
  local mtx="$2"
  local k="$3"
  local np="$4"
  local pfile="$TMPPART/${name}.k${k}.part"
  echo "=== ZOLTAN name=$name k=$k np=$np ==="
  if [[ -x "$ZOLTAN_BIN" ]]; then
    local zout
    zout=$("$MPI_BIN/mpirun" --oversubscribe --bind-to none -np "$np" \
      "$ZOLTAN_BIN" --mtx "$mtx" --k "$k" --part "$pfile" --eps 0.05 2>&1 || true)
    echo "$zout" | grep -E "RES:|zoltan" || echo "$zout" | tail -n 5
    if [[ -f "$pfile" && -x "$SCORE_BIN" ]]; then
      "$SCORE_BIN" --mtx "$mtx" --k "$k" --part "$pfile" || true
    fi
  else
    echo "SKIP missing zoltan_part"
  fi
}

echo "=== PART 1: HELD-OUT GENERALIZATION SUITE (k=2, np=4, 2x L40S) ==="
for name in ASIC_320ks scircuit mac_econ_fwd500 g7jac200 web-Stanford web-NotreDame coAuthorsDBLP usroads; do
  mtx="$MAT/$name.mtx"
  if [[ ! -f "$mtx" ]]; then
    echo "SKIP missing $mtx"
    continue
  fi
  run_zoltan "$name" "$mtx" 2 4
  for cu in 0 1; do
    echo "=== RUN name=$name k=2 np=4 cuda=$cu ==="
    "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
      --mtx "$mtx" --name "${name}_k2_np4_cu${cu}" --k 2 "${COMMON[@]}" --cuda "$cu" \
      | grep -E "^RESULT"
  done
done

echo "=== PART 2: MULTI-MILLION SCALE & DEDICATED 2-GPU SCALING ==="
for name in delaunay_n23 soc-LiveJournal1; do
  mtx="$MAT/$name.mtx"
  if [[ ! -f "$mtx" ]]; then
    echo "SKIP missing $mtx"
    continue
  fi
  run_zoltan "$name" "$mtx" 2 4
  echo "=== RUN name=$name k=2 np=2 cuda=1 ==="
  "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 2 "$BIN" \
    --mtx "$mtx" --name "${name}_k2_np2_cu1" --k 2 "${COMMON[@]}" --cuda 1 \
    | grep -E "^RESULT"
  for cu in 0 1; do
    echo "=== RUN name=$name k=2 np=4 cuda=$cu ==="
    "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
      --mtx "$mtx" --name "${name}_k2_np4_cu${cu}" --k 2 "${COMMON[@]}" --cuda "$cu" \
      | grep -E "^RESULT"
  done
done

echo "=== PART 3: MULTI-K GENERALIZATION (k=8, k=32, np=4, 2x L40S) ==="
for name in ASIC_320ks torso1 web-Google; do
  mtx="$MAT/$name.mtx"
  for k in 8 32; do
    run_zoltan "$name" "$mtx" "$k" 4
    echo "=== RUN name=$name k=$k np=4 cuda=1 ==="
    "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
      --mtx "$mtx" --name "${name}_k${k}_np4_cu1" --k "$k" "${COMMON[@]}" --cuda 1 \
      | grep -E "^RESULT"
  done
done

rm -rf "$TMPPART"
echo "HELDOUT_DONE"

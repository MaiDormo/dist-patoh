#!/usr/bin/env bash
# Phase 6: NCCL all-gather of the top-K frontier and broadcast of the move list
# on one node, 4 GPUs. The host still runs the Jet filter and the prefix commit.
# A run passes only when the GPU cut matches the CPU twin (exit status of
# eval_resident). Per-round lines report modeled frontier bytes next to the
# NCCL all-gather time and the broadcast time.
#
#SBATCH --job-name=nccl-p6
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/nccl-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/nccl-%j.err

set -uo pipefail
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/home/elia.gatti/dist-patoh/test/third_party/nccl/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_resident
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_resident
mkdir -p "$OUT" "$ROOT/test/logs"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
nvidia-smi -L || true

rc=0
run() {
  local name="$1"
  shift
  echo "=== $name $(date +%H:%M:%S)"
  if ! "$@"; then
    echo "FAIL $name exit=$?"
    rc=1
  fi
}

run bcspwr10 "$BIN" --mtx "$MAT/bcspwr10.mtx" --k 2 --gpus 4 --rounds 4 --topk 4096 \
  --nccl --require-gpu --seed 1 --csv "$OUT/nccl_bcspwr10_k2_g4.csv"
run web-Google "$BIN" --mtx "$MAT/web-Google.mtx" --k 2 --gpus 4 --rounds 4 --topk 4096 \
  --nccl --require-gpu --seed 1 --csv "$OUT/nccl_web-Google_k2_g4.csv"
run delaunay "$BIN" --mtx "$MAT/delaunay_n23.mtx" --k 2 --gpus 4 --rounds 4 --topk 4096 \
  --nccl --require-gpu --seed 1 --csv "$OUT/nccl_delaunay_n23_k2_g4.csv"

echo "done $(date +%H:%M:%S) rc=$rc"
exit "$rc"

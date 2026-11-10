#!/usr/bin/env bash
# Resident-counter refinement: GPU vs CPU on one edu node.
#
# CSV header written by eval_resident (round=-1 is the summary row):
# matrix,k,gpus,mode,round,frontier_n,frontier_bytes,jet_n,committed,
# move_list_bytes,changed_counter_bytes,round_bytes,initial_copy_bytes,
# topology_bytes,cpu_cut,gpu_cut,part_mismatches,frontier_mismatches,
# gain_mismatches,sigma_mismatches,device_part_mismatches
#
# round_bytes = frontier_bytes + move_list_bytes + changed_counter_bytes.
# initial_copy_bytes is the sigma replica copied once per refine call.
# topology_bytes is the one-time graph and label copy, not part of a round.

#SBATCH --job-name=resident-p4
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=01:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/resident-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/resident-%j.err

set -uo pipefail

module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32

ROOT=/home/elia.gatti/dist-patoh
BIN="$ROOT/test/build-scale-cuda/eval_resident"
MAT="$ROOT/test/third_party/matrices"
OUT="$ROOT/test/results_resident"
mkdir -p "$OUT" "$ROOT/test/logs"

echo "node=${SLURMD_NODENAME:-unknown} cpus=${SLURM_CPUS_ON_NODE:-32} gpus=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L || true

rc=0
run() {
  echo "CMD $*"
  if ! "$@"; then
    echo "FAIL exit=$?"
    rc=1
  fi
}

for g in 1 2 4; do
  run "$BIN" --mtx "$MAT/bcspwr10.mtx" --k 2 --gpus "$g" --rounds 8 --topk 4096 \
    --require-gpu --csv "$OUT/bcspwr10_k2_g${g}.csv"
  run "$BIN" --mtx "$MAT/cant.mtx" --k 2 --gpus "$g" --rounds 8 --topk 4096 \
    --require-gpu --csv "$OUT/cant_k2_g${g}.csv"
  run "$BIN" --mtx "$MAT/torso1.mtx" --k 2 --gpus "$g" --rounds 8 --topk 4096 \
    --require-gpu --csv "$OUT/torso1_k2_g${g}.csv"
done

# Large boundary sets: 1, 2 and 4 GPUs. Fewer rounds so the CPU twin still finishes.
for g in 1 2 4; do
  run "$BIN" --mtx "$MAT/web-Google.mtx" --k 2 --gpus "$g" --rounds 4 --topk 4096 \
    --require-gpu --csv "$OUT/web-Google_k2_g${g}.csv"
  run "$BIN" --mtx "$MAT/delaunay_n23.mtx" --k 2 --gpus "$g" --rounds 4 --topk 4096 \
    --require-gpu --csv "$OUT/delaunay_n23_k2_g${g}.csv"
done

# k>16 must say it is using the CPU and still match the CPU twin.
run "$BIN" --mtx "$MAT/bcspwr10.mtx" --k 32 --gpus 1 --rounds 2 --topk 256 \
  --csv "$OUT/bcspwr10_k32_cpu.csv"

exit "$rc"

#!/usr/bin/env bash
# Critical-set gain: 8/16/32 OpenMP threads and 1/2/4 GPUs.
# edu01 has 32 CPUs and 4x A30. 32/4 = 8 CPUs per GPU (under the 12 cap).
#SBATCH --job-name=refine-mgpu
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:45:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/refine-mgpu-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/refine-mgpu-%j.err

set -euo pipefail
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_refine_scale
MAT=$ROOT/test/third_party/matrices
echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset}"

for th in 8 16 32; do
  export OMP_NUM_THREADS=$th
  for ng in 1 2 4; do
    export REFINE_NGPU=$ng
    for m in torso1 web-Google delaunay_n23 soc-LiveJournal1; do
      echo "=== threads=$th ngpu=$ng $m"
      "$BIN" --gain-only --mtx "$MAT/$m.mtx" --k 8
    done
  done
done

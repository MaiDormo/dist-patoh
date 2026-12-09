#!/usr/bin/env bash
# Minimal Slurm job template for building and running eval_gpu (V2 pure-GPU engine).
# Submit from the repository root:
#   sbatch scripts/cluster/eval_gpu.sbatch

#SBATCH --job-name=dist-patoh-gpu
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2
#SBATCH --time=01:55:00
#SBATCH --output=logs/eval-gpu-%j.out
#SBATCH --error=logs/eval-gpu-%j.err

set -euo pipefail

module purge
module load CUDA/12.5.0
export PATH="/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin:/opt/shares/easybuild/software/GCCcore/13.3.0/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD="$ROOT/logs/build-${SLURM_JOB_ID:-local}"
mkdir -p "$BUILD"

cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build "$BUILD" -j 8

ctest --test-dir "$BUILD" --output-on-failure

# Example benchmark invocation via the unified launcher:
# BIN="$BUILD/eval_gpu" "$ROOT/scripts/run_gpu.sh" -n 2 /path/to/graph.mtx --k 2 --eps 0.05 --seed 1 --vcycles 2

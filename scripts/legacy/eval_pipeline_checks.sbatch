#!/usr/bin/env bash
# Correctness gates for the Phase 0/1 changes. No GPU work.
#SBATCH --job-name=pipeline-checks
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=00:45:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/pipeline-checks-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/pipeline-checks-%j.err

set -u
cd /home/elia.gatti/dist-patoh/test
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "host $(hostname) threads ${OMP_NUM_THREADS} job ${SLURM_JOB_ID:-local}"

BUILD=./build-scale-cuda
rc=0
echo "=== check_correctness ==="
"$BUILD/check_correctness"
c1=$?
echo "check_correctness exit ${c1}"

echo "=== check_dist_patoh ==="
"$BUILD/check_dist_patoh"
c2=$?
echo "check_dist_patoh exit ${c2}"

echo "=== eval_refine_scale --self-check ==="
"$BUILD/eval_refine_scale" --self-check
c3=$?
echo "eval_refine_scale exit ${c3}"

echo "done $(date)"
if [[ "$c1" -ne 0 || "$c2" -ne 0 || "$c3" -ne 0 ]]; then
  exit 1
fi
exit 0

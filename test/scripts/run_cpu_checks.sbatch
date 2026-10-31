#!/bin/bash
#SBATCH --job-name=dist_patoh_cpu
#SBATCH --partition=edu-medium
#SBATCH --account=vella.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=00:45:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist_patoh_cpu-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist_patoh_cpu-%j.err

# CPU reference only. CUDA is not in this tree (docs/04-implementation-roadmap.md).
# Without a GPU the submit plugin allows at most 8 CPUs.
set -u
cd /home/elia.gatti/dist-patoh/test
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "host $(hostname) start $(date)"
echo "threads ${OMP_NUM_THREADS}"

rc=0
echo "=== check_correctness ==="
./build/check_correctness
c1=$?
echo "check_correctness exit ${c1}"

echo "=== check_dist_patoh ==="
./build/check_dist_patoh
c2=$?
echo "check_dist_patoh exit ${c2}"

echo "=== architecture validation ==="
echo "SuiteSparse present under ../reorder/datasets: bcspwr10 only."
echo "Missing matrices are skipped by the script."
python3 scripts/run_architecture_validation.py
c3=$?
echo "architecture validation exit ${c3}"

echo "done $(date)"
if [ "$c1" -ne 0 ] || [ "$c2" -ne 0 ] || [ "$c3" -ne 0 ]; then
  exit 1
fi
exit 0

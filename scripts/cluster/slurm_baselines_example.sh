#!/usr/bin/env bash
# Example SLURM job for running the CPU/MPI baseline suite.
# Replace the placeholder account, partition, module names, and paths for your cluster.
#
# Submit from the repository root:
#   sbatch scripts/cluster/slurm_baselines_example.sh

#SBATCH --job-name=dist-patoh-baselines
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_CPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:0
#SBATCH --time=20:00:00
#SBATCH --output=logs/baselines-%j.out
#SBATCH --error=logs/baselines-%j.err

set -euo pipefail

module purge
module load gcc openmpi boost || true

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
TESTDIR="$ROOT"

export BOOST_ROOT="${EBROOTBOOST:-${BOOST_ROOT:-}}"
export CC=mpicc
export CXX=mpicxx
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
export ZOLTAN_NP=4
export PARKWAY_NP=4
export ZOLTAN_ROOT="$TESTDIR/third_party/zoltan/build/install"
export PARKWAY_DIR="$TESTDIR/third_party/parkway"
export GPMETIS="$TESTDIR/third_party/metis/build-local/bin/gpmetis"
export BASELINE_PYTHON="$TESTDIR/venv_baselines/bin/python"
export MATRIX_DIRS="$TESTDIR/third_party/matrices"

if [[ ! -x "$TESTDIR/build/score_part" || ! -x "$TESTDIR/build/zoltan_part" ]]; then
  "$TESTDIR/scripts/baselines/setup_baselines.sh"
fi

OUT="$TESTDIR/results_full_comparison/results_hpc_k${K:-2}.csv"
mkdir -p "$(dirname "$OUT")" "$TESTDIR/logs"

ONLY_ARGS=()
if [[ -n "${ONLY:-}" ]]; then
  ONLY_ARGS+=(--only "$ONLY")
fi

"$BASELINE_PYTHON" "$TESTDIR/scripts/baselines/run_full_comparison.py" \
  --k "${K:-2}" \
  --timeout "${TIMEOUT:-7200}" \
  --out "$OUT" \
  "${ONLY_ARGS[@]}"

echo "results: $OUT"

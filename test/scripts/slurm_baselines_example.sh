#!/usr/bin/env bash
# Example SLURM batch script for the distributed baseline suite.
#
# Adjust the module names, partition, node/task counts and paths to your
# cluster.  One MPI rank per task is the simplest mapping for Zoltan and
# Parkway; Mt-KaHyPar uses the threads available on each node.
#
# Submit from the repository root:
#   sbatch test/scripts/slurm_baselines_example.sh

#SBATCH --job-name=dist-patoh-baselines
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --partition=compute
#SBATCH --output=baselines-%j.log
#SBATCH --error=baselines-%j.log

set -euo pipefail

module load openmpi gcc boost python

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
TESTDIR="$ROOT/test"

export ZOLTAN_NP="${SLURM_NTASKS:-32}"
export PARKWAY_NP="${SLURM_NTASKS:-32}"
export BASELINE_PYTHON="$TESTDIR/venv_baselines/bin/python"
export MATRIX_DIRS="$TESTDIR/third_party/matrices:$ROOT/reorder/datasets"

# Build once (idempotent) if the binaries are not there yet.
if [[ ! -x "$TESTDIR/build/score_part" || ! -x "$TESTDIR/build/zoltan_part" ]]; then
  "$TESTDIR/setup_baselines.sh"
fi

OUT="$TESTDIR/results_full_comparison/results_hpc_k${K:-2}.csv"
mkdir -p "$(dirname "$OUT")"

"$BASELINE_PYTHON" "$TESTDIR/scripts/run_full_comparison.py" \
  --k "${K:-2}" \
  --timeout "${TIMEOUT:-7200}" \
  --out "$OUT"

echo "results: $OUT"

#!/usr/bin/env bash
# SLURM job for the baseline suite on this cluster (account vella.edu).
#
# The generic names in BASELINES_HPC.md (openmpi, gcc, boost, python,
# partition=compute, 2x16 tasks) are not valid here:
#   GCC/12.3.0 + OpenMPI/4.1.5-GCC-12.3.0 + Boost/1.82.0-GCC-12.3.0
#   Python/3.12.3-GCCcore-13.3.0 conflicts with GCCcore/12.3.0, so the
#   comparison uses the venv interpreter by absolute path.
#   edu-* partitions, no GPU: at most 8 CPUs. edu-long allows a 1-day wall time.
#
# Submit from the repository root:
#   sbatch scripts/cluster/slurm_baselines_example.sh

#SBATCH --job-name=dist-patoh-baselines
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:0
#SBATCH --time=20:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/logs/baselines-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/logs/baselines-%j.err

set -euo pipefail

module purge
module load GCC/12.3.0 OpenMPI/4.1.5-GCC-12.3.0 Boost/1.82.0-GCC-12.3.0

ROOT="${SLURM_SUBMIT_DIR:-/home/elia.gatti/dist-patoh}"
TESTDIR="$ROOT"

export BOOST_ROOT="${EBROOTBOOST:-$BOOST_ROOT}"
export CC=mpicc
export CXX=mpicxx
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
# Python 3.12 cannot be module-loaded next to GCCcore/12.3.0.
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"
export ZOLTAN_NP=4
export PARKWAY_NP=4
export ZOLTAN_ROOT="$TESTDIR/third_party/zoltan/build/install"
export PARKWAY_DIR="$TESTDIR/third_party/parkway"
export GPMETIS="$TESTDIR/third_party/metis/build-local/bin/gpmetis"
export BASELINE_PYTHON="$TESTDIR/venv_baselines/bin/python"
export MATRIX_DIRS="$TESTDIR/third_party/matrices:/home/elia.gatti/reorder/datasets"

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

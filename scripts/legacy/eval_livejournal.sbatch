#!/usr/bin/env bash
# Phase 3 profile: one classic k=2 run of soc-LiveJournal1.
# Each coarsening level prints a [coarsen] line (flushed) with sub-step times
# and net-size stats. The job limit is 1 hour. A timeout is a result: the
# lines already printed name the step that did not finish.
#
#SBATCH --job-name=lj-profile
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/lj-profile-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/lj-profile-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_pipeline
MAT=$ROOT/test/third_party/matrices/soc-LiveJournal1.mtx
OUTDIR=$ROOT/test/results_pipeline
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
echo "start $(date +%H:%M:%S)"
if [[ ! -f "$MAT" ]]; then
  echo "MISSING $MAT"
  exit 2
fi

set +e
"$BIN" --mtx "$MAT" --k 2 --seed 0 --mode classic --csv "$OUTDIR/livejournal_k2.csv"
rc=$?
set -e
echo "exit $rc $(date +%H:%M:%S)"
if [[ "$rc" -eq 0 ]]; then
  echo "FINISHED"
else
  echo "TIMEOUT_OR_FAIL exit=$rc"
fi
exit 0

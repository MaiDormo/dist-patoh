#!/usr/bin/env bash
# A1: what is left when coarsening stalls. classic and ref, seed 0,
# webbase-1M and web-Google. Census lines go to stderr and to census_web.txt.
#
#SBATCH --job-name=census-web
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=02:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/census-web-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/census-web-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ROOT=/home/elia.gatti/dist-patoh
BUILD=$ROOT/test/build-scale-cuda
OUTDIR=$ROOT/test/results_pipeline
BIN=$BUILD/eval_pipeline
mkdir -p "$OUTDIR/bin"
cp -f "$BIN" "$OUTDIR/bin/eval_pipeline.census"
BIN=$OUTDIR/bin/eval_pipeline.census
MAT=$ROOT/test/third_party/matrices
CENSUS=$OUTDIR/census_web.txt
mkdir -p "$ROOT/test/logs" "$OUTDIR"
: > "$CENSUS"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"

run_one() {
  local m="$1" label="$2"
  shift 2
  local f="$MAT/$m.mtx"
  echo "=== $m $label $(date +%H:%M:%S)"
  if [[ ! -f "$f" ]]; then
    echo "MISSING $m" | tee -a "$CENSUS"
    return
  fi
  local row="" rc=0
  row=$(timeout 3600 env DIST_PATOH_CENSUS="$m:$label" "$BIN" \
        --mtx "$f" --k 2 --seed 0 "$@" 2>>"$CENSUS") || rc=$?
  echo "rc=$rc $row"
}

run_one webbase-1M classic --mode classic
run_one webbase-1M ref     --mode ref --coarsen-to 320 --coarsen-frac 0
run_one web-Google classic --mode classic
run_one web-Google ref     --mode ref --coarsen-to 320 --coarsen-frac 0

echo "=== census file ==="
cat "$CENSUS"

echo "=== gates $(date +%H:%M:%S)"
cd "$ROOT/test"
"$BUILD/check_correctness"; g1=$?
echo "check_correctness exit $g1"
"$BUILD/check_dist_patoh"; g2=$?
echo "check_dist_patoh exit $g2"
"$BUILD/eval_refine_scale" --self-check; g3=$?
echo "eval_refine_scale exit $g3"
echo "done $(date +%H:%M:%S)"
if [[ "$g1" -ne 0 || "$g2" -ne 0 || "$g3" -ne 0 ]]; then exit 1; fi
exit 0

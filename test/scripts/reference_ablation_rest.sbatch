#!/usr/bin/env bash
# Finish the web-Google ablation variants that job 1538314 did not complete
# (cancelled during nocomm). Reuses the existing hMetis dump. Does not
# rewrite ablation_web.csv.
#
#SBATCH --job-name=ablation-rest
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=18:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/ablation-rest-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/ablation-rest-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ROOT=/home/elia.gatti/dist-patoh
BUILD=$ROOT/test/build-scale-cuda
OUTDIR=$ROOT/test/results_pipeline
PY=$ROOT/test/venv_baselines/bin/python
SCRIPT=$ROOT/test/scripts/reference_ablation.py
HGR=$OUTDIR/ablation_work/web-Google.hgr
WORK=$OUTDIR/ablation_work
OUT=$OUTDIR/ablation_web_rest.csv
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
echo "matrix,variant,tool,cut,imbalance,ms,status,seed" > "$OUT"

run_var() {
  local tool="$1" variant="$2" limit="$3"
  echo "=== web-Google $tool $variant $(date +%H:%M:%S)"
  local rc=0 line=""
  line=$(timeout "$limit" "$PY" "$SCRIPT" --worker "$tool" --variant "$variant" \
      --graph web-Google --hgr "$HGR" --work "$WORK" --seed 42 --timeout 7200 \
      --out "$OUT") || rc=$?
  if [[ $rc -eq 124 ]]; then
    echo "web-Google,${variant},${tool},-1,0,7200000,timeout,42" | tee -a "$OUT"
    return
  fi
  local row
  row=$(printf '%s\n' "$line" | awk -F, '$1=="web-Google" {print; exit}')
  if [[ -z "$row" ]]; then
    echo "web-Google,${variant},${tool},-1,0,0,error,42" | tee -a "$OUT"
    echo "no row rc=$rc" >&2
    printf '%s\n' "$line" | tail -n 5 >&2
    return
  fi
  echo "$row" | tee -a "$OUT"
}

run_var kahypar nocomm 7320
run_var kahypar nolarge 7320
run_var kahypar nosparse 7320
run_var mtkahypar default 1800
run_var mtkahypar quality 1800
run_var mtkahypar highest_quality 3600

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

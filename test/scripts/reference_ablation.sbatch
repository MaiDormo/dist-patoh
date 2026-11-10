#!/usr/bin/env bash
# KaHyPar INI ablations and Mt-KaHyPar presets on webbase-1M and web-Google.
# One CSV row per run, including timeouts. Gates run after the measurements.
#
#SBATCH --job-name=ablation-web
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=23:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/ablation-web-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/ablation-web-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ROOT=/home/elia.gatti/dist-patoh
BUILD=$ROOT/test/build-scale-cuda
OUTDIR=$ROOT/test/results_pipeline
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"

mkdir -p "$OUTDIR/bin"
cp -f "$BUILD/eval_pipeline" "$OUTDIR/bin/eval_pipeline.ablation"
"$ROOT/test/venv_baselines/bin/python" "$ROOT/test/scripts/reference_ablation.py" \
  --out "$OUTDIR/ablation_web.csv" \
  --work "$OUTDIR/ablation_work" \
  --pipeline "$OUTDIR/bin/eval_pipeline.ablation"
ab=$?
echo "ablation script exit $ab"

echo "=== gates $(date +%H:%M:%S)"
cd "$ROOT/test"
"$BUILD/check_correctness"; g1=$?
echo "check_correctness exit $g1"
"$BUILD/check_dist_patoh"; g2=$?
echo "check_dist_patoh exit $g2"
"$BUILD/eval_refine_scale" --self-check; g3=$?
echo "eval_refine_scale exit $g3"
echo "done $(date +%H:%M:%S)"
if [[ "$ab" -ne 0 || "$g1" -ne 0 || "$g2" -ne 0 || "$g3" -ne 0 ]]; then exit 1; fi
exit 0

#!/usr/bin/env bash
# Phase C2: KaHyPar and Mt-KaHyPar k=2 cuts on the broader SuiteSparse set only.
# epsilon is 0.05 inside run_kahypar_baseline.py (run_full_comparison.py).
# Per-tool timeout is 1800s. A timeout or failure is a cut=-1 row, not a skip.
#
#SBATCH --job-name=broad-k2-ref
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/broad-k2-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/broad-k2-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8

ROOT=/home/elia.gatti/dist-patoh
PY=$ROOT/test/venv_baselines/bin/python
OUTDIR=$ROOT/test/results_pipeline
RAW=$OUTDIR/reference_k2_broad_raw.csv
OUT=$OUTDIR/reference_k2_broad.csv
mkdir -p "$ROOT/test/logs" "$OUTDIR"

# Smallest graphs first so a long KaHyPar run cannot hide their rows.
export BASELINE_MATRICES="g7jac200,finan512,soc-Epinions1,circuit_4,luxembourg_osm,usroads-48,usroads,scircuit,cont-300,mac_econ_fwd500,coAuthorsCiteseer,web-Stanford,coAuthorsDBLP,ASIC_320ks,web-NotreDame"
export BASELINE_PYTHON="$PY"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} job ${SLURM_JOB_ID:-local} partition ${SLURM_JOB_PARTITION:-?}"
echo "start $(date --iso-8601=seconds)"

rc=0
"$PY" "$ROOT/test/scripts/run_full_comparison.py" \
    --k 2 \
    --tools kahypar,mtkahypar \
    --timeout 1800 \
    --only "$BASELINE_MATRICES" \
    --out "$RAW" || rc=$?

"$PY" "$ROOT/test/scripts/fetch_broad_matrices.py" --join --raw "$RAW" --out "$OUT" || rc=$?

echo "exit $rc $(date --iso-8601=seconds)"
echo "raw $RAW"
echo "csv $OUT"
exit "$rc"

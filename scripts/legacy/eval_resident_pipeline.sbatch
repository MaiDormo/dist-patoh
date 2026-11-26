#!/usr/bin/env bash
# Phase 4: five seeds, k=2, resident refinement on one GPU.
# One device is the cut-quality comparison. Extra devices change the
# candidate set (top-K is per device) and were already timed separately.
#
#SBATCH --job-name=resident-k2
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=01:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/resident-k2-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/resident-k2-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_pipeline
MAT=$ROOT/test/third_party/matrices
OUTDIR=$ROOT/test/results_pipeline
OUT=$OUTDIR/resident_k2.csv
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
echo "matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes" > "$OUT"

fail_row() {
  local m="$1" seed="$2"
  echo "${m},2,${seed},resident,-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >> "$OUT"
  echo "FAIL $m seed $seed" >&2
}

run_one() {
  local m="$1" seed="$2"
  local f="$MAT/$m.mtx"
  if [[ ! -f "$f" ]]; then
    fail_row "$m" "$seed"
    return
  fi
  echo "=== $m seed $seed $(date +%H:%M:%S)"
  local row=""
  if ! row=$(timeout 1800 "$BIN" --mtx "$f" --k 2 --seed "$seed" --mode resident --gpus 1 --csv "$OUT"); then
    if ! awk -F, -v m="$m" -v s="$seed" 'NR>1 && $1==m && $3==s {found=1} END{exit !found}' "$OUT"; then
      fail_row "$m" "$seed"
    fi
    echo "exit-nonzero $m seed $seed" >&2
    return
  fi
  echo "$row"
}

MATRICES=(bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 \
          cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google)
for seed in 0 1 2 3 4; do
  for m in "${MATRICES[@]}"; do
    run_one "$m" "$seed"
  done
done

echo "=== summary $(date +%H:%M:%S)"
python3 "$ROOT/test/scripts/summarize_pipeline.py" --csv "$OUT" --mode resident || true
echo "done $(date +%H:%M:%S)"

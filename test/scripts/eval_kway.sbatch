#!/usr/bin/env bash
# Phase 5: our partitioner at k=8 and k=32, five seeds.
# classic is the unchanged v3 path. nested is the Phase 2b initial
# partition, which is the best configuration from Phases 2-4:
# identical to classic except on webbase-1M, where the cut drops sharply.
# Resident refinement is not the default. It matched classic cuts and was
# slower on small graphs.
#
#SBATCH --job-name=ours-kway
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/ours-kway-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/ours-kway-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_pipeline
MAT=$ROOT/test/third_party/matrices
OUTDIR=$ROOT/test/results_pipeline
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"

HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"

fail_row() {
  local m="$1" k="$2" seed="$3" mode="$4" out="$5"
  echo "${m},${k},${seed},${mode},-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >> "$out"
  echo "FAIL $m k=$k seed $seed mode $mode" >&2
}

run_one() {
  local m="$1" k="$2" seed="$3" mode="$4" out="$5"
  local f="$MAT/$m.mtx"
  if [[ ! -f "$f" ]]; then
    fail_row "$m" "$k" "$seed" "$mode" "$out"
    return
  fi
  echo "=== $m k=$k seed $seed mode $mode $(date +%H:%M:%S)"
  local row=""
  if ! row=$(timeout 1800 "$BIN" --mtx "$f" --k "$k" --seed "$seed" --mode "$mode" --csv "$out"); then
    if ! awk -F, -v m="$m" -v k="$k" -v s="$seed" -v mode="$mode" \
        'NR>1 && $1==m && $2==k && $3==s && $4==mode {found=1} END{exit !found}' "$out"; then
      fail_row "$m" "$k" "$seed" "$mode" "$out"
    fi
    return
  fi
  echo "$row"
}

MATRICES=(bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 \
          cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google)

for k in 8 32; do
  for mode in classic nested; do
    OUT=$OUTDIR/ours_k${k}_${mode}.csv
    echo "$HEADER" > "$OUT"
    for seed in 0 1 2 3 4; do
      for m in "${MATRICES[@]}"; do
        run_one "$m" "$k" "$seed" "$mode" "$OUT"
      done
    done
  done
done

echo "done $(date +%H:%M:%S)"

#!/usr/bin/env bash
# Localized FM on the same hierarchies as yardstick job 1538317.
# DIST_PATOH_REF_TWOHOP=0 keeps the textbook ref coarsener (the FM column
# was measured before the two-hop prototype). Classic does not use it.
#
#SBATCH --job-name=yardstick-lfm
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=04:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/yardstick-lfm-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/yardstick-lfm-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export DIST_PATOH_REF_TWOHOP=0

ROOT=/home/elia.gatti/dist-patoh
BUILD=$ROOT/test/build-scale-cuda
OUTDIR=$ROOT/test/results_pipeline
BIN=$BUILD/eval_pipeline
mkdir -p "$OUTDIR/bin" "$ROOT/test/logs"
cp -f "$BIN" "$OUTDIR/bin/eval_pipeline.lfm"
BIN=$OUTDIR/bin/eval_pipeline.lfm
MAT=$ROOT/test/third_party/matrices
OUT=$OUTDIR/yardstick_lfm_k2.csv
BASE=$OUTDIR/yardstick_k2.csv

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
echo "matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes" > "$OUT"

fail_row() {
  local m="$1" seed="$2" label="$3" why="$4"
  echo "${m},2,${seed},${label},-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >> "$OUT"
  echo "FAIL($why) $m seed $seed $label" >&2
}

run_one() {
  local m="$1" seed="$2" label="$3"
  shift 3
  local f="$MAT/$m.mtx"
  if [[ ! -f "$f" ]]; then
    fail_row "$m" "$seed" "$label" missing
    return
  fi
  echo "=== $m seed $seed $label $(date +%H:%M:%S)"
  local rc=0
  timeout 3600 "$BIN" --mtx "$f" --k 2 --seed "$seed" "$@" --csv "$OUT" >/dev/null || rc=$?
  if [[ $rc -ne 0 ]]; then
    if [[ $rc -eq 124 ]]; then fail_row "$m" "$seed" "$label" timeout
    elif ! awk -F, -v m="$m" -v s="$seed" -v l="$label" \
        'NR>1 && $1==m && $3==s && $4==l {found=1} END{exit !found}' "$OUT"; then
      fail_row "$m" "$seed" "$label" "exit$rc"
    fi
  fi
}

# Textbook hierarchy: webbase ref seed 0 stalls at 113606 with cut 2089,
# and bcspwr10 classic / ref+fm stay 50 / 56.
echo "=== hierarchy check $(date +%H:%M:%S)"
run_one bcspwr10 0 classic    --mode classic
run_one bcspwr10 0 ref+fm     --mode ref --coarsen-to 320 --coarsen-frac 0 --refiner fm
run_one webbase-1M 0 ref      --mode ref --coarsen-to 320 --coarsen-frac 0
bc_cut=$(awk -F, '$1=="bcspwr10" && $4=="classic" {print $5}' "$OUT")
bf_cut=$(awk -F, '$1=="bcspwr10" && $4=="ref+fm" {print $5}' "$OUT")
wb_cut=$(awk -F, '$1=="webbase-1M" && $4=="ref" {print $5}' "$OUT")
wb_n=$(awk -F, '$1=="webbase-1M" && $4=="ref" {print $7}' "$OUT")
echo "check classic=$bc_cut ref+fm=$bf_cut webbase_cut=$wb_cut webbase_n=$wb_n"
if [[ "$bc_cut" != "50" || "$bf_cut" != "56" || "$wb_cut" != "2089" || "$wb_n" != "113606" ]]; then
  echo "hierarchy check failed; ref+lfm would not match the FM column" >&2
  exit 2
fi
# Drop the check rows. The loop records the measured runs.
header=$(head -1 "$OUT")
printf '%s\n' "$header" > "$OUT"

MATRICES=(bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 \
          cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google)
for seed in 0 1 2; do
  for m in "${MATRICES[@]}"; do
    run_one "$m" "$seed" classic+lfm --mode classic --refiner lfm
    run_one "$m" "$seed" ref+lfm     --mode ref --coarsen-to 320 --coarsen-frac 0 --refiner lfm
  done
done

echo "=== gates $(date +%H:%M:%S)"
cd "$ROOT/test"
"$BUILD/check_correctness"; g1=$?
echo "check_correctness exit $g1"
"$BUILD/check_dist_patoh"; g2=$?
echo "check_dist_patoh exit $g2"
"$BUILD/eval_refine_scale" --self-check; g3=$?
echo "eval_refine_scale exit $g3"

if [[ -f "$BASE" ]]; then
  COMB=$OUTDIR/yardstick_k2_with_lfm.csv
  head -1 "$BASE" > "$COMB"
  tail -n +2 "$BASE" >> "$COMB"
  tail -n +2 "$OUT" >> "$COMB"
  echo "=== summary $(date +%H:%M:%S)"
  python3 "$ROOT/test/scripts/summarize_yardstick.py" --csv "$COMB" || true
fi
echo "done $(date +%H:%M:%S)"
if [[ "$g1" -ne 0 || "$g2" -ne 0 || "$g3" -ne 0 ]]; then exit 1; fi
exit 0

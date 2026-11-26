#!/usr/bin/env bash
# Phase D: two-hop coarsening (on by default in ref mode) plus sequential FM.
# k=2, seeds 0 1 2, --mode ref --coarsen-to 320 --coarsen-frac 0 --refiner fm.
# Original 15 graphs plus every matrix in reference_k2_broad.csv.
# One job: correctness gates, then the 90 runs. Do not set DIST_PATOH_REF_TWOHOP=0.
#
# CSV header is eval_pipeline's row, plus a family column.
# Timeouts and crashes are rows with cut=-1.
#
#SBATCH --job-name=phase-d-verdict
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=06:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/phase-d-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/phase-d-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
unset DIST_PATOH_REF_TWOHOP

ROOT=/home/elia.gatti/dist-patoh
cd "$ROOT/test"
BUILD=$ROOT/test/build-scale-cuda
BIN=$BUILD/eval_pipeline
MAT=$ROOT/test/third_party/matrices
OUTDIR=$ROOT/test/results_pipeline
OUT=$OUTDIR/phase_d_ref_fm_k2.csv
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} threads ${OMP_NUM_THREADS} job ${SLURM_JOB_ID:-local} node ${SLURM_JOB_NODELIST:-local}"
echo "twohop default on (DIST_PATOH_REF_TWOHOP unset) refiner fm mode ref coarsen-to 320 coarsen-frac 0"
echo "start $(date --iso-8601=seconds)"

echo "=== check_correctness ==="
"$BUILD/check_correctness"
c1=$?
echo "check_correctness exit ${c1}"

echo "=== check_dist_patoh ==="
"$BUILD/check_dist_patoh"
c2=$?
echo "check_dist_patoh exit ${c2}"

echo "=== eval_refine_scale --self-check ==="
"$BUILD/eval_refine_scale" --self-check
c3=$?
echo "eval_refine_scale exit ${c3}"

if [[ "$c1" -ne 0 || "$c2" -ne 0 || "$c3" -ne 0 ]]; then
  echo "GATES FAILED correctness=${c1} dist_patoh=${c2} refine_scale=${c3}" >&2
  exit 1
fi
echo "GATES PASSED"

HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes,family"
echo "$HEADER" > "$OUT"

# 28 pipeline fields, then family. cut=-1, init_cut=-1, other numerics 0.
fail_row() {
  local m="$1" seed="$2" family="$3" why="$4"
  echo "${m},2,${seed},ref+fm,-1,0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,${family}" >> "$OUT"
  echo "FAIL $m seed $seed $why" >&2
}

run_one() {
  local m="$1" seed="$2" family="$3"
  local f="$MAT/$m.mtx"
  if [[ ! -f "$f" ]]; then
    fail_row "$m" "$seed" "$family" "missing matrix"
    return
  fi
  echo "=== $m seed $seed family $family $(date +%H:%M:%S)"
  local tmp rc=0 row
  tmp=$(mktemp)
  if ! timeout 1200 "$BIN" --mtx "$f" --k 2 --seed "$seed" --mode ref \
      --coarsen-to 320 --coarsen-frac 0 --refiner fm >"$tmp"; then
    rc=$?
  fi
  row=$(grep -E "^${m},2,${seed},ref\\+fm," "$tmp" | tail -n 1 || true)
  if [[ -n "$row" ]]; then
    printf '%s,%s\n' "$row" "$family" | tee -a "$OUT"
  else
    fail_row "$m" "$seed" "$family" "timeout or crash rc=${rc}"
  fi
  rm -f "$tmp"
}

# name family
GRAPHS=(
  bcspwr10 power
  sherman5 sherman5
  bcsstk13 structural
  bcsstk15 structural
  bcsstk16 structural
  bcsstk17 structural
  bcsstk25 structural
  bcsstk30 structural
  cant structural
  consph structural
  shipsec1 structural
  torso1 structural
  psmigr_1 psmigr_1
  webbase-1M web
  web-Google web
  circuit_4 circuit
  scircuit circuit
  ASIC_320ks circuit
  luxembourg_osm road
  usroads-48 road
  usroads road
  soc-Epinions1 social
  coAuthorsCiteseer co-authorship
  coAuthorsDBLP co-authorship
  web-Stanford web
  web-NotreDame web
  g7jac200 economics
  finan512 economics
  mac_econ_fwd500 economics
  cont-300 optimization
)

i=0
while [[ $i -lt ${#GRAPHS[@]} ]]; do
  m="${GRAPHS[$i]}"
  family="${GRAPHS[$((i + 1))]}"
  for seed in 0 1 2; do
    run_one "$m" "$seed" "$family"
  done
  i=$((i + 2))
done

echo "=== rows $(wc -l < "$OUT") $(date --iso-8601=seconds)"
echo "done $(date --iso-8601=seconds)"
exit 0

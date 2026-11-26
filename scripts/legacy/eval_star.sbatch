#!/usr/bin/env bash
# Star absorption, fast-fail. web-Google first. The rest of the suite runs
# only when that median is under both Zoltan and Parkway.
#SBATCH --job-name=star-gate
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/star-gate-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/star-gate-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"

ROOT=/home/elia.gatti/dist-patoh
BUILD=$ROOT/test/build-scale-cuda
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_pipeline
mkdir -p "$OUT" "$ROOT/test/logs"
export OMP_NUM_THREADS=8
echo "host=$(hostname -s) job=${SLURM_JOB_ID:-local} omp=$OMP_NUM_THREADS"

make -C "$BUILD" -j 8 eval_pipeline check_dist_patoh
"$BUILD/check_dist_patoh" || { echo "GATE FAIL check_dist_patoh"; exit 1; }

BIN=$OUT/bin_star_${SLURM_JOB_ID:-local}
mkdir -p "$BIN"
cp -p "$BUILD/eval_pipeline" "$BIN/eval_pipeline"

CSV=$OUT/star_k2.csv
ERR=$OUT/stderr_star.log
HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"
echo "$HEADER" >"$CSV"
SEEDS="0 1 2 3 4"

run_one() {
  local name="$1" timeout_s="$2"
  shift 2
  local mtx="$MAT/${name}.mtx"
  local tmp
  tmp=$(mktemp)
  if [[ ! -f "$mtx" ]]; then
    echo "$name,2,0,missing,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
    rm -f "$tmp"
    return
  fi
  timeout "$timeout_s" "$BIN/eval_pipeline" --mtx "$mtx" --k 2 --eps 0.05 \
    --seed "$SEED" --mode ref --refiner fm --coarsen-to 320 --coarsen-frac 0 \
    "$@" >"$tmp" 2>>"$ERR"
  local rc=$?
  if [[ $rc -eq 124 ]]; then
    echo "$name,2,$SEED,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
  elif [[ $rc -ne 0 ]]; then
    echo "$name,2,$SEED,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
    tail -n 5 "$tmp" >&2 || true
  else
    tail -n 1 "$tmp"
  fi
  rm -f "$tmp"
}

pair() {
  local name="$1" timeout_s="$2"
  for SEED in $SEEDS; do
    echo "  $name seed=$SEED baseline" >&2
    run_one "$name" "$timeout_s" >>"$CSV"
    echo "  $name seed=$SEED star" >&2
    run_one "$name" "$timeout_s" --star 1 >>"$CSV"
  done
}

pair web-Google 3600
python3 "$ROOT/test/scripts/summarize_star.py" --csv "$CSV" --gate web-Google
gate_rc=$?
if [[ $gate_rc -ne 0 ]]; then
  echo "web-Google missed Zoltan or Parkway. Suite not started."
  exit 0
fi

REST="bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph shipsec1 torso1 psmigr_1 webbase-1M circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
for name in $REST; do
  pair "$name" 3600
done
pair soc-LiveJournal1 14400

python3 "$ROOT/test/scripts/summarize_star.py" --csv "$CSV"
echo "results: $CSV"

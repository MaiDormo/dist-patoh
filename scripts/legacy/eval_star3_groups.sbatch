#!/usr/bin/env bash
# --star 3 on web-Google, then --star 3 --groups 8 on that graph, then
# one-sided --groups at P=8 and P=32 on the 30-graph set. One track missing
# a target does not skip the other. Zoltan, Parkway, and Mt-KaHyPar are not rerun.
#SBATCH --job-name=star3-groups
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/star3-groups-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/star3-groups-%j.err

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

BIN=$OUT/bin_star3_${SLURM_JOB_ID:-local}
mkdir -p "$BIN"
cp -p "$BUILD/eval_pipeline" "$BIN/eval_pipeline"

CSV=$OUT/star3_groups_k2.csv
ERR=$OUT/stderr_star3_groups.log
: >"$ERR"
HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"
echo "$HEADER" >"$CSV"
SEEDS="0 1 2 3 4"
BASE="bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google"
BROAD="circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
ALLG="$BASE $BROAD"

run_one() {
  local name="$1" timeout_s="$2" mode_tag="$3"
  shift 3
  local mtx="$MAT/${name}.mtx"
  local tmp
  tmp=$(mktemp)
  echo "BEGIN matrix=$name seed=$SEED mode=$mode_tag" >>"$ERR"
  if [[ ! -f "$mtx" ]]; then
    echo "$name,2,$SEED,missing,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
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

echo "=== track 1 web-Google baseline and star 3" >&2
for SEED in $SEEDS; do
  echo "  web-Google seed=$SEED baseline" >&2
  run_one web-Google 7200 base >>"$CSV"
  echo "  web-Google seed=$SEED star3" >&2
  run_one web-Google 7200 star3 --star 3 >>"$CSV"
done

echo "=== combined web-Google star 3 + groups 8" >&2
for SEED in $SEEDS; do
  echo "  web-Google seed=$SEED star3+groups8" >&2
  run_one web-Google 7200 star3groups --star 3 --groups 8 >>"$CSV"
done

echo "=== track 2 groups P=8 then P=32" >&2
for P in 8 32; do
  for name in $ALLG; do
    limit=1800
    case "$name" in
      web-Google|webbase-1M|web-Stanford|web-NotreDame|ASIC_320ks|cont-300|soc-Epinions1)
        limit=7200 ;;
    esac
    for SEED in $SEEDS; do
      echo "  $name seed=$SEED groups$P" >&2
      run_one "$name" "$limit" "groups$P" --groups "$P" >>"$CSV"
    done
  done
done

python3 "$ROOT/test/scripts/summarize_star3_groups.py" --csv "$CSV" --err "$ERR" \
  || echo "SUMMARY FAIL"
echo "results: $CSV"

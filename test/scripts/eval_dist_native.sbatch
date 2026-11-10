#!/usr/bin/env bash
# Distributed-native tests (Steps 2, 3, 5). Select one with --export=ALL,VARIANT=...
#   comm         b0-rerun + community-restricted coarsening, 30 graphs
#   diff         b0-rerun + diffusion rating weight R=4 and R=8, 30 graphs
#   ranks        b0-rerun + rank-local FM P=8 and P=32 (1D slices), 30 graphs
#   comm-ranks   b0-rerun + community coarsening with rank-local FM P=8 and
#                P=32 on community bins, 30 graphs
#   census       dist_census community layout vs 1D at P=8/32, 30 graphs + LJ
#   lj-comm lj-diff lj-ranks   the same on soc-LiveJournal1
# Every variant reruns B0 in the same job, interleaved run by run, so the
# speed rule compares runs made under the same load.
#SBATCH --job-name=dist-native
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-native-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-native-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"

ROOT=/home/elia.gatti/dist-patoh
SRC_BIN=$ROOT/test/build-scale-cuda
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_pipeline
mkdir -p "$OUT" "$ROOT/test/logs"
VARIANT="${VARIANT:-comm}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
echo "variant=$VARIANT host=$(hostname -s) cpus=${SLURM_CPUS_ON_NODE:-?} job=${SLURM_JOB_ID:-local} omp=$OMP_NUM_THREADS"

# A private copy, so a rebuild on the login node cannot swap binaries mid-job.
BIN=$OUT/bin_dn_${SLURM_JOB_ID:-local}
mkdir -p "$BIN"
for b in check_correctness check_dist_patoh eval_refine_scale eval_pipeline dist_census; do
  cp -p "$SRC_BIN/$b" "$BIN/$b" || { echo "GATE FAIL copy $b"; exit 1; }
done

echo "=== gates"
"$BIN/check_correctness" || { echo "GATE FAIL check_correctness"; exit 1; }
"$BIN/check_dist_patoh" || { echo "GATE FAIL check_dist_patoh"; exit 1; }
"$BIN/eval_refine_scale" --self-check || { echo "GATE FAIL eval_refine_scale"; exit 1; }
echo "=== gates passed"

BASE="bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google"
BROAD="circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
ALLG="$BASE $BROAD"
LJ="soc-LiveJournal1"
SEEDS="0 1 2 3 4"
HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"
ERR="$OUT/stderr_dn_${VARIANT}.log"

run_one() {
  local name="$1" k="$2" seed="$3" timeout_s="$4"
  shift 4
  local mtx="$MAT/${name}.mtx"
  local tmp
  tmp=$(mktemp)
  if [[ ! -f "$mtx" ]]; then
    echo "$name,$k,$seed,missing,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
    rm -f "$tmp"
    return
  fi
  timeout "$timeout_s" "$BIN/eval_pipeline" --mtx "$mtx" --k "$k" --eps 0.05 \
    --seed "$seed" --mode ref --refiner fm --coarsen-to 320 --coarsen-frac 0 \
    "$@" >"$tmp" 2>>"$ERR"
  local rc=$?
  if [[ $rc -eq 124 ]]; then
    echo "$name,$k,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
  elif [[ $rc -ne 0 ]]; then
    echo "$name,$k,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
    tail -n 5 "$tmp" >&2 || true
  else
    tail -n 1 "$tmp"
  fi
  rm -f "$tmp"
}

# interleave GRAPHS TIMEOUT "csv|args" ...
# For every graph and seed, runs each spec in turn, so B0 and the idea see
# the same node load.
interleave() {
  local graphs="$1" timeout_s="$2"
  shift 2
  local spec
  for spec in "$@"; do echo "$HEADER" >"${spec%%|*}"; done
  for name in $graphs; do
    for seed in $SEEDS; do
      for spec in "$@"; do
        local csv="${spec%%|*}" args="${spec#*|}"
        echo "  $name seed=$seed ${args:-b0}" >&2
        echo "[run] $name seed=$seed csv=$(basename "$csv")" >>"$ERR"
        # shellcheck disable=SC2086
        run_one "$name" 2 "$seed" "$timeout_s" $args >>"$csv"
      done
    done
  done
}

case "$VARIANT" in
  smoke)
    SEEDS="0"
    interleave "bcspwr10 bcsstk13 web-NotreDame" 900 \
      "$OUT/dn_smoke_b0.csv|" \
      "$OUT/dn_smoke_comm.csv|--domain-order community" \
      "$OUT/dn_smoke_diff4.csv|--diff 4" \
      "$OUT/dn_smoke_ranks8.csv|--fm-ranks 8" \
      "$OUT/dn_smoke_comm_ranks32.csv|--domain-order community --fm-ranks 32"
    timeout 600 "$BIN/dist_census" --mtx "$MAT/bcsstk13.mtx" --community 2>>"$ERR"
    ;;
  comm)
    interleave "$ALLG" 1800 \
      "$OUT/dn_comm_b0rerun.csv|" \
      "$OUT/dn_community.csv|--domain-order community"
    ;;
  diff)
    interleave "$ALLG" 1800 \
      "$OUT/dn_diff_b0rerun.csv|" \
      "$OUT/dn_diff4.csv|--diff 4" \
      "$OUT/dn_diff8.csv|--diff 8"
    ;;
  ranks)
    interleave "$ALLG" 3600 \
      "$OUT/dn_ranks_b0rerun.csv|" \
      "$OUT/dn_ranks8.csv|--fm-ranks 8" \
      "$OUT/dn_ranks32.csv|--fm-ranks 32"
    ;;
  comm-ranks)
    interleave "$ALLG" 3600 \
      "$OUT/dn_commranks_b0rerun.csv|" \
      "$OUT/dn_comm_ranks8.csv|--domain-order community --fm-ranks 8" \
      "$OUT/dn_comm_ranks32.csv|--domain-order community --fm-ranks 32"
    ;;
  census)
    echo "matrix,layout,parts,tau,max_local_pins,cross_pins,hub_pins,total_pins,max_over_avg" >"$OUT/dn_census.csv"
    for name in $ALLG $LJ; do
      timeout 3600 "$BIN/dist_census" --mtx "$MAT/${name}.mtx" --community 2>>"$ERR" \
        | tail -n +2 >>"$OUT/dn_census.csv" \
        || echo "$name,FAIL,0,0,-1,0,0,0,0" >>"$OUT/dn_census.csv"
    done
    ;;
  lj-comm)
    interleave "$LJ" 14400 \
      "$OUT/dn_lj_comm_b0rerun.csv|" \
      "$OUT/dn_lj_community.csv|--domain-order community"
    ;;
  lj-diff)
    interleave "$LJ" 14400 \
      "$OUT/dn_lj_diff_b0rerun.csv|" \
      "$OUT/dn_lj_diff4.csv|--diff 4"
    ;;
  lj-ranks)
    interleave "$LJ" 21600 \
      "$OUT/dn_lj_ranks8.csv|--fm-ranks 8" \
      "$OUT/dn_lj_ranks32.csv|--fm-ranks 32"
    ;;
  *)
    echo "unknown VARIANT=$VARIANT"
    exit 2
    ;;
esac
echo "variant $VARIANT done"

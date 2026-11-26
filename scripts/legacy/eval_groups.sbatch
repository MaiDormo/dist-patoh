#!/usr/bin/env bash
# Small-group net refinement. Serial FM stays on only at or below the
# relative core. P=1 is the cut. P=8 is the per-rank slack quota.
#SBATCH --job-name=group-gate
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/group-gate-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/group-gate-%j.err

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

make -C "$BUILD" -j 8 eval_pipeline
BIN=$OUT/bin_group_${SLURM_JOB_ID:-local}
mkdir -p "$BIN"
cp -p "$BUILD/eval_pipeline" "$BIN/eval_pipeline"

CSV=$OUT/group_k2.csv
ERR=$OUT/stderr_group.log
HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"
echo "$HEADER" >"$CSV"
: >"$ERR"
SEEDS="0 1 2 3 4"

run_one() {
  local name="$1" timeout_s="$2"
  shift 2
  local mtx="$MAT/${name}.mtx"
  local tmp
  tmp=$(mktemp)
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

# Zoltan/Parkway graphs. Both quotas, because the pass is the cut and the reject rate.
HPC="bcspwr10 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph psmigr_1 sherman5 shipsec1 torso1 web-Google webbase-1M"
for name in $HPC; do
  for SEED in $SEEDS; do
    echo "  $name seed=$SEED P=1" >&2
    run_one "$name" 7200 --groups 1 >>"$CSV"
    echo "  $name seed=$SEED P=8" >&2
    run_one "$name" 7200 --groups 8 >>"$CSV"
  done
done

# Remaining Mt-KaHyPar graphs, P=1 only. The ratio is reported, not a pass rule.
EXTRA="circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
for name in $EXTRA; do
  for SEED in $SEEDS; do
    echo "  $name seed=$SEED P=1" >&2
    run_one "$name" 3600 --groups 1 >>"$CSV"
  done
done
for SEED in $SEEDS; do
  echo "  soc-LiveJournal1 seed=$SEED P=1" >&2
  run_one soc-LiveJournal1 14400 --groups 1 >>"$CSV"
done

python3 "$ROOT/test/scripts/summarize_groups.py" --csv "$CSV" --err "$ERR"
echo "results: $CSV"

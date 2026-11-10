#!/usr/bin/env bash
# Step 4: FM vs one Lawler/Dinic/FlowCutter pass after FM.
# B0 is rerun in this job (flow_b0rerun.csv) because the S0 timer changed.
# Binaries are copied at start so a later rebuild cannot mix two refiners.
#SBATCH --job-name=flow-ref
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --nodelist=edu01
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/flow-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/flow-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1

ROOT=/home/elia.gatti/dist-patoh
SRC_BIN=$ROOT/test/build-scale-cuda
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_pipeline
mkdir -p "$OUT" "$ROOT/test/logs"
echo "host=$(hostname -s) node=${SLURM_JOB_NODELIST:-local} cpus=${SLURM_CPUS_ON_NODE:-?} job=${SLURM_JOB_ID:-local} omp=$OMP_NUM_THREADS"
echo "start $(date --iso-8601=seconds)"

BIN=$OUT/bin_flow_${SLURM_JOB_ID:-local}
mkdir -p "$BIN"
for b in check_correctness check_dist_patoh eval_refine_scale eval_pipeline; do
  cp -p "$SRC_BIN/$b" "$BIN/$b" || { echo "GATE FAIL copy $b"; exit 1; }
done

echo "=== gates"
"$BIN/check_correctness" || { echo "GATE FAIL check_correctness"; exit 1; }
"$BIN/check_dist_patoh" || { echo "GATE FAIL check_dist_patoh"; exit 1; }
"$BIN/eval_refine_scale" --self-check || { echo "GATE FAIL eval_refine_scale"; exit 1; }
echo "=== gates passed"

HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"
GRAPHS="bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
# 28 fields: name,k,seed,WHY,-1, then 23 zeros.
FAIL_TAIL=",0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"

run_one() {
  local name="$1" k="$2" seed="$3" timeout_s="$4"
  shift 4
  local mtx="$MAT/${name}.mtx"
  local tmp rc
  tmp=$(mktemp)
  if [[ ! -f "$mtx" ]]; then
    echo "$name,$k,$seed,missing,-1$FAIL_TAIL"
    rm -f "$tmp"
    return
  fi
  timeout "$timeout_s" "$BIN/eval_pipeline" --mtx "$mtx" --k "$k" --eps 0.05 \
    --seed "$seed" --mode ref --coarsen-to 320 --coarsen-frac 0 \
    "$@" >"$tmp" 2>>"$OUT/stderr_flow_fix.log"
  rc=$?
  if [[ $rc -eq 124 ]]; then
    echo "$name,$k,$seed,TIMEOUT,-1$FAIL_TAIL"
  elif [[ $rc -ne 0 ]]; then
    echo "$name,$k,$seed,FAIL,-1$FAIL_TAIL"
    tail -n 8 "$tmp" >&2 || true
  else
    tail -n 1 "$tmp"
  fi
  rm -f "$tmp"
}

# Stage names so a job still writing the canonical CSVs is not truncated.
B0CSV=$OUT/flow_b0rerun_fix.csv
FLOWCSV=$OUT/flow_fm_k2_fix.csv
K8CSV=$OUT/flow_scircuit_k8_fix.csv
echo "$HEADER" >"$B0CSV"
echo "$HEADER" >"$FLOWCSV"

for name in $GRAPHS; do
  for seed in 0 1 2 3 4; do
    echo "  $name k=2 seed=$seed b0 $(date +%H:%M:%S)" >&2
    run_one "$name" 2 "$seed" 2400 --refiner fm >>"$B0CSV"
    echo "  $name k=2 seed=$seed fm+flow $(date +%H:%M:%S)" >&2
    run_one "$name" 2 "$seed" 2400 --refiner fm+flow >>"$FLOWCSV"
  done
done

echo "=== b0-rerun vs s0_b0_k2.csv"
python3 - << PY
import csv
old = {}
with open("$OUT/s0_b0_k2.csv", newline="") as f:
    for r in csv.DictReader(f):
        old[(r["matrix"], r["seed"])] = r["cut"]
diff = []
with open("$B0CSV", newline="") as f:
    for r in csv.DictReader(f):
        key = (r["matrix"], r["seed"])
        if key in old and old[key] != r["cut"]:
            diff.append((r["matrix"], r["seed"], old[key], r["cut"]))
graphs = sorted({d[0] for d in diff})
print("b0-rerun graphs whose cut differs from s0_b0_k2:", graphs or "none")
for name, seed, a, b in diff:
    print(f"  {name} seed {seed}: s0={a} rerun={b}")
PY

echo "$HEADER" >"$K8CSV"
for refiner in fm fm+flow; do
  for seed in 0 1 2 3 4; do
    echo "  scircuit k=8 $refiner seed=$seed $(date +%H:%M:%S)" >&2
    run_one scircuit 8 "$seed" 3600 --refiner "$refiner" --kway rb >>"$K8CSV"
  done
done

cp -f "$B0CSV" "$OUT/flow_b0rerun.csv"
cp -f "$FLOWCSV" "$OUT/flow_fm_k2.csv"
cp -f "$K8CSV" "$OUT/flow_scircuit_k8.csv"

echo "=== scircuit"
python3 - << PY
import csv
def show(path):
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["matrix"] == "scircuit":
                print(f"  k={r['k']} seed={r['seed']} mode={r['mode']} cut={r['cut']} imb={r['imbalance']} ms={r['ms_total']}")
show("$FLOWCSV")
show("$B0CSV")
show("$K8CSV")
print("Mt-KaHyPar scircuit k=8 reference: 786")
PY
echo "done $(date --iso-8601=seconds)"

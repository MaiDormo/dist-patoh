#!/usr/bin/env bash
# Evidence-gated runs. Select one with --export=ALL,VARIANT=...
#   s0  s0-large  s0-mt  mt-presets
#   t6-peel t6-cc64 t6-cc256 t6-cc1000 t6-slash
#   t5-k8 t5-k32
#   r-sched r-diag
#   t3 t2 t1 t4
#   c-fold
#   phg-one phg-gate phg-suite phg-full phg-fm-gate phg-fm-suite
#SBATCH --job-name=ideas
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/ideas-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/ideas-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_pipeline
PY=$ROOT/test/venv_baselines/bin/python
mkdir -p "$OUT" "$ROOT/test/logs" "$ROOT/test/results_hw"
VARIANT="${VARIANT:-s0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
echo "variant=$VARIANT host=$(hostname -s) cpus=${SLURM_CPUS_ON_NODE:-?} job=${SLURM_JOB_ID:-local} omp=$OMP_NUM_THREADS"

echo "=== gates"
"$BIN/check_correctness" || { echo "GATE FAIL check_correctness"; exit 1; }
"$BIN/check_dist_patoh" || { echo "GATE FAIL check_dist_patoh"; exit 1; }
"$BIN/eval_refine_scale" --self-check || { echo "GATE FAIL eval_refine_scale"; exit 1; }
echo "=== gates passed"

BASE="bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google"
BROAD="circuit_4 scircuit ASIC_320ks luxembourg_osm usroads-48 usroads soc-Epinions1 coAuthorsCiteseer coAuthorsDBLP web-Stanford web-NotreDame g7jac200 finan512 mac_econ_fwd500 cont-300"
ALLG="$BASE $BROAD"
LARGE="soc-LiveJournal1 delaunay_n23"
HEADER="matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes"

run_one() {
  local name="$1" k="$2" seed="$3" timeout_s="$4"
  shift 4
  local mtx="$MAT/${name}.mtx"
  local tmp
  tmp=$(mktemp)
  local tag="${VARIANT}-${name}-k${k}-s${seed}"
  if [[ ! -f "$mtx" ]]; then
    echo "$name,$k,$seed,missing,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"
    rm -f "$tmp"
    return
  fi
  timeout "$timeout_s" "$BIN/eval_pipeline" --mtx "$mtx" --k "$k" --eps 0.05 \
    --seed "$seed" --mode ref --refiner fm --coarsen-to 320 --coarsen-frac 0 \
    --rb-log "$OUT/rb_${tag}.log" "$@" >"$tmp" 2>>"$OUT/stderr_${VARIANT}.log"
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

loop_graphs() {
  local graphs="$1" k="$2" seeds="$3" timeout_s="$4" csv="$5"
  shift 5
  echo "$HEADER" >"$csv"
  for name in $graphs; do
    for seed in $seeds; do
      echo "  $name k=$k seed=$seed" >&2
      run_one "$name" "$k" "$seed" "$timeout_s" "$@" >>"$csv"
    done
  done
}

case "$VARIANT" in
  s0)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/s0_b0_k2.csv" --level-csv "$OUT/s0_levels.csv"
    ;;
  s0-large)
    loop_graphs "$LARGE" 2 "0 1 2 3 4" 14400 "$OUT/s0_large_k2.csv" --level-csv "$OUT/s0_large_levels.csv"
    ;;
  s0-mt)
    export OMP_NUM_THREADS=8
    export BASELINE_MATRICES="${LARGE// /,}"
    "$PY" "$ROOT/test/scripts/run_full_comparison.py" --tools mtkahypar --k 2 \
      --timeout 14400 --no-ours --out "$OUT/s0_mt_k2_large.csv" || echo "mt large failed"
    export BASELINE_MATRICES="${BROAD// /,}"
    "$PY" "$ROOT/test/scripts/run_full_comparison.py" --tools mtkahypar --k 8 \
      --timeout 3600 --no-ours --out "$OUT/s0_mt_k8_broad.csv" || echo "mt k8 failed"
    "$PY" "$ROOT/test/scripts/run_full_comparison.py" --tools mtkahypar --k 32 \
      --timeout 7200 --no-ours --out "$OUT/s0_mt_k32_broad.csv" || echo "mt k32 failed"
    ;;
  mt-presets)
    # Flow gate: Mt-KaHyPar default vs quality (= default + flow refinement).
    export OMP_NUM_THREADS=8 TBB_NUM_THREADS=8
    # hwloc in this Mt-KaHyPar build reports 0 PUs inside the Slurm cgroup.
    export HWLOC_ALLOW=all HWLOC_COMPONENTS=x86,linux
    export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
    MT_GRAPHS="${MT_GRAPHS:-$ALLG soc-LiveJournal1}"
    MT_KS="${MT_KS:-2 8}"
    MT_PRESET_LIST="${MT_PRESET_LIST:-default quality}"
    PARTS=$(mktemp -d)
    mt_re='mtkahypar: cut=(-?[0-9]+) self=(-?[0-9]+) imb=([0-9.]+) ms=([0-9]+) part_ms=([0-9]+)'
    for k in $MT_KS; do
      for preset in $MT_PRESET_LIST; do
        echo "matrix,k,seed,preset,status,cut,imbalance,self_km1,ms_total,ms_part" >"$OUT/mt_${preset}_k${k}.csv"
      done
    done
    for k in $MT_KS; do
      for name in $MT_GRAPHS; do
        mtx="$MAT/${name}.mtx"
        for preset in $MT_PRESET_LIST; do
          csv="$OUT/mt_${preset}_k${k}.csv"
          for seed in 0 1 2 3 4; do
            echo "  $name k=$k $preset seed=$seed $(date +%H:%M:%S)" >&2
            if [[ ! -f "$mtx" ]]; then
              echo "$name,$k,$seed,$preset,missing,-1,0,-1,-1,-1" >>"$csv"
              continue
            fi
            part="$PARTS/${name}.${preset}.k${k}.s${seed}.part"
            res=$(MT_PRESET="$preset" timeout 3600 "$PY" "$ROOT/test/scripts/run_kahypar_baseline.py" \
              --mtx "$mtx" --k "$k" --tools mtkahypar --seed "$seed" --part "$part" \
              2>>"$OUT/stderr_mt_presets.log")
            rc=$?
            rm -f "$part"
            if [[ $rc -eq 124 ]]; then
              echo "$name,$k,$seed,$preset,TIMEOUT,-1,0,-1,-1,-1" >>"$csv"
            elif [[ $rc -ne 0 || ! $res =~ $mt_re ]]; then
              echo "$name,$k,$seed,$preset,FAIL,-1,0,-1,-1,-1" >>"$csv"
              echo "    FAIL rc=$rc ${res: -300}" >&2
            elif [[ ${BASH_REMATCH[1]} -lt 0 ]]; then
              echo "$name,$k,$seed,$preset,FAIL,-1,0,${BASH_REMATCH[2]},${BASH_REMATCH[4]},${BASH_REMATCH[5]}" >>"$csv"
            else
              echo "$name,$k,$seed,$preset,ok,${BASH_REMATCH[1]},${BASH_REMATCH[3]},${BASH_REMATCH[2]},${BASH_REMATCH[4]},${BASH_REMATCH[5]}" >>"$csv"
            fi
          done
        done
      done
    done
    rm -rf "$PARTS"
    ;;
  t6-peel)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t6_peel.csv" --peel 1 --level-csv "$OUT/t6_peel_levels.csv"
    ;;
  t6-cc64)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t6_cc64.csv" --cc-tau 64
    ;;
  t6-cc256)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t6_cc256.csv" --cc-tau 256
    ;;
  t6-cc1000)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t6_cc1000.csv" --cc-tau 1000
    ;;
  t6-slash)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t6_slash.csv" --slash 4
    ;;
  t5-k8)
    for style in direct rb rb+kfm; do
      loop_graphs "$ALLG" 8 "0 1 2 3 4" 2400 "$OUT/t5_k8_${style}.csv" --kway "$style"
    done
    ;;
  t5-k32)
    for style in direct rb rb+kfm; do
      loop_graphs "$ALLG" 32 "0 1 2 3 4" 3600 "$OUT/t5_k32_${style}.csv" --kway "$style"
    done
    ;;
  r-sched)
    for sched in fine coarse; do
      for lim in 10000 50000 200000 100000000; do
        loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/r_${sched}_${lim}.csv" \
          --fm-sched "$sched" --fm-limit "$lim"
      done
    done
    ;;
  r-diag)
    loop_graphs "$BASE" 2 "0" 1800 "$OUT/r_diag.csv" --refine-diag 1 --fm-sched fine --fm-limit 0
    ;;
  t3)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t3_sync.csv" --sync 1 --level-csv "$OUT/t3_levels.csv"
    ;;
  t2)
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t2_oracle.csv" --bf oracle
    loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t2_rating.csv" --bf rating
    ;;
  t1)
    for order in natural random slashburn prepart; do
      loop_graphs "$ALLG" 2 "0 1 2 3 4" 1800 "$OUT/t1_m8_${order}_l4.csv" \
        --domains 8 --domain-order "$order" --local-levels 4
    done
    loop_graphs "$ALLG" 2 "0" 1800 "$OUT/t1_m8_natural_l0.csv" \
      --domains 8 --domain-order natural --local-levels 0
    ;;
  t4)
    loop_graphs "$ALLG" 2 "0" 1800 "$OUT/t4_fm.csv" --count-trans 1
    ;;
  c-fold)
    export OMP_NUM_THREADS=8
    echo "$HEADER" >"$OUT/c_fold.csv"
    for gpus in 1 4; do
      for name in consph cant web-Google delaunay_n23 webbase-1M; do
        tmp=$(mktemp)
        timeout 3600 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
          --seed 0 --mode resident --gpus "$gpus" --coarsen-to 320 --coarsen-frac 0 \
          --level-csv "$OUT/c_fold_${name}_g${gpus}.csv" >"$tmp" 2>>"$OUT/stderr_cfold.log"
        rc=$?
        if [[ $rc -eq 0 ]]; then tail -n 1 "$tmp" >>"$OUT/c_fold.csv"
        else echo "$name,2,0,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,$gpus,0,0" >>"$OUT/c_fold.csv"
        fi
        rm -f "$tmp"
      done
    done
    ;;
  phg-one)
    name="${GRAPH:?set GRAPH}"
    echo "$HEADER" >"$OUT/phg_pilot_${name}.csv"
    echo "  $name k=2 seed=0 phg" >&2
    tmp=$(mktemp)
    timeout 7000 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
      --seed 0 --mode phg --refiner fm+flow --coarsen-frac 0 \
      >"$tmp" 2>>"$OUT/stderr_phg_pilot.log"
    rc=$?
    if [[ $rc -eq 124 ]]; then
      echo "$name,2,0,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_pilot_${name}.csv"
    elif [[ $rc -ne 0 ]]; then
      echo "$name,2,0,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_pilot_${name}.csv"
      tail -n 5 "$tmp" >&2 || true
    else
      echo "$HEADER" >"$OUT/phg_pilot_${name}.csv"
      tail -n 1 "$tmp" >>"$OUT/phg_pilot_${name}.csv"
    fi
    rm -f "$tmp"
    ;;
  phg-gate)
    echo "$HEADER" >"$OUT/phg_jet_gate_web-Google.csv"
    for seed in 0 1 2 3 4; do
      echo "  web-Google k=2 seed=$seed phg-jet $(date +%H:%M:%S)" >&2
      tmp=$(mktemp)
      timeout 1800 "$BIN/eval_pipeline" --mtx "$MAT/web-Google.mtx" --k 2 --eps 0.05 \
        --seed "$seed" --mode phg --refiner jet --coarsen-frac 0 \
        >"$tmp" 2>>"$OUT/stderr_phg_jet_gate.log"
      rc=$?
      if [[ $rc -eq 124 ]]; then
        echo "web-Google,2,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_jet_gate_web-Google.csv"
      elif [[ $rc -ne 0 ]]; then
        echo "web-Google,2,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_jet_gate_web-Google.csv"
        tail -n 5 "$tmp" >&2 || true
      else
        tail -n 1 "$tmp" >>"$OUT/phg_jet_gate_web-Google.csv"
      fi
      rm -f "$tmp"
    done
    ;;
  phg-suite)
    echo "$HEADER" >"$OUT/phg_jet_k2.csv"
    for name in $ALLG $LARGE; do
      for seed in 0 1 2 3 4; do
        echo "  $name k=2 seed=$seed phg-jet $(date +%H:%M:%S)" >&2
        tmp=$(mktemp)
        timeout 3600 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
          --seed "$seed" --mode phg --refiner jet --coarsen-frac 0 \
          >"$tmp" 2>>"$OUT/stderr_phg_jet.log"
        rc=$?
        if [[ $rc -eq 124 ]]; then
          echo "$name,2,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_jet_k2.csv"
        elif [[ $rc -ne 0 ]]; then
          echo "$name,2,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_jet_k2.csv"
          tail -n 5 "$tmp" >&2 || true
        else
          tail -n 1 "$tmp" >>"$OUT/phg_jet_k2.csv"
        fi
        rm -f "$tmp"
      done
    done
    ;;
  phg-full)
    echo "$HEADER" >"$OUT/phg_k2.csv"
    for name in $ALLG $LARGE; do
      for seed in 0 1 2 3 4; do
        echo "  $name k=2 seed=$seed phg $(date +%H:%M:%S)" >&2
        tmp=$(mktemp)
        timeout 3600 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
          --seed "$seed" --mode phg --refiner fm+flow --coarsen-frac 0 \
          >"$tmp" 2>>"$OUT/stderr_phg.log"
        rc=$?
        if [[ $rc -eq 124 ]]; then
          echo "$name,2,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_k2.csv"
        elif [[ $rc -ne 0 ]]; then
          echo "$name,2,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_k2.csv"
          tail -n 5 "$tmp" >&2 || true
        else
          tail -n 1 "$tmp" >>"$OUT/phg_k2.csv"
        fi
        rm -f "$tmp"
      done
    done
    ;;
  phg-fm-gate)
    echo "$HEADER" >"$OUT/phg_fm_gate.csv"
    for name in web-Google consph; do
      for seed in 0 1 2 3 4; do
        echo "  $name k=2 seed=$seed phg-fm $(date +%H:%M:%S)" >&2
        tmp=$(mktemp)
        timeout 1800 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
          --seed "$seed" --mode phg --refiner fm+flow --coarsen-frac 0 \
          >"$tmp" 2>>"$OUT/stderr_phg_fm_gate.log"
        rc=$?
        if [[ $rc -eq 124 ]]; then
          echo "$name,2,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_fm_gate.csv"
        elif [[ $rc -ne 0 ]]; then
          echo "$name,2,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_fm_gate.csv"
          tail -n 5 "$tmp" >&2 || true
        else
          tail -n 1 "$tmp" >>"$OUT/phg_fm_gate.csv"
        fi
        rm -f "$tmp"
      done
    done
    ;;
  phg-fm-suite)
    echo "$HEADER" >"$OUT/phg_fm_k2.csv"
    for name in $ALLG $LARGE; do
      for seed in 0 1 2 3 4; do
        echo "  $name k=2 seed=$seed phg-fm $(date +%H:%M:%S)" >&2
        tmp=$(mktemp)
        timeout 3600 "$BIN/eval_pipeline" --mtx "$MAT/${name}.mtx" --k 2 --eps 0.05 \
          --seed "$seed" --mode phg --refiner fm+flow --coarsen-frac 0 \
          >"$tmp" 2>>"$OUT/stderr_phg_fm.log"
        rc=$?
        if [[ $rc -eq 124 ]]; then
          echo "$name,2,$seed,TIMEOUT,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_fm_k2.csv"
        elif [[ $rc -ne 0 ]]; then
          echo "$name,2,$seed,FAIL,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0" >>"$OUT/phg_fm_k2.csv"
          tail -n 5 "$tmp" >&2 || true
        else
          tail -n 1 "$tmp" >>"$OUT/phg_fm_k2.csv"
        fi
        rm -f "$tmp"
      done
    done
    ;;
  census)
    echo "matrix,layout,parts,tau,max_local_pins,cross_pins,hub_pins,total_pins,max_over_avg" >"$OUT/dist_census.csv"
    for name in $ALLG $LARGE; do
      timeout 600 "$BIN/dist_census" --mtx "$MAT/${name}.mtx" | tail -n +2 >>"$OUT/dist_census.csv" \
        || echo "$name,FAIL,0,0,-1,0,0,0,0" >>"$OUT/dist_census.csv"
    done
    ;;
  *)
    echo "unknown VARIANT=$VARIANT"
    exit 2
    ;;
esac
echo "variant $VARIANT done"

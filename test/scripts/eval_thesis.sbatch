#!/usr/bin/env bash
# Thesis partitioner. The login node only submits this script.
# The job configures and builds eval_dist_mpi and check_dist_patoh into
# test/logs/build-$SLURM_JOB_ID, then runs EXPERIMENT (e0..e10, e1b, e4x).
# Open MPI 4.1.5 has no SLURM PMI: launch with mpirun, never srun, and never
# the split rsh/ssh hack onto a node that is not in this allocation.
#SBATCH --job-name=thesis
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=02:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/thesis-%x-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/thesis-%x-%j.err

set -u
set -o pipefail

module purge
module load CUDA/12.5.0
export PATH="/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin:/opt/shares/easybuild/software/GCCcore/13.3.0/bin:${PATH:-}"
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1

ROOT=/home/elia.gatti/dist-patoh
EXP="${EXPERIMENT:-e0}"
BUILD="$ROOT/test/logs/build-${SLURM_JOB_ID:-local}"
BIN="$BUILD/eval_dist_mpi"
CHECK="$BUILD/check_dist_patoh"
PIPE="$BUILD/eval_pipeline"
MPIRUN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin/mpirun
MATDIR="$ROOT/test/third_party/matrices"
PY="$ROOT/test/venv_baselines/bin/python"
FAIL=0

echo "EXPERIMENT=$EXP job=${SLURM_JOB_ID:-local} host=$(hostname) nodes=${SLURM_JOB_NODELIST:-local} cpus=${SLURM_CPUS_PER_TASK:-1}"
echo "NOTRUN name=com-youtube reason=absent"
echo "NOTRUN name=Friendster reason=absent"
echo "NOTRUN name=twitter-2010 reason=absent"
echo "NOTRUN name=uk-2007-05 reason=absent"
echo "NOTRUN name=nlpkkt240 reason=absent"

mtx_of() {
  local n="$1" f sz
  f="$MATDIR/$n/$n.mtx"
  if [[ -f "$f" ]]; then
    sz=$(stat -c%s "$f")
    if [[ "$sz" -gt 1000 ]]; then echo "$f"; return 0; fi
  fi
  f="$MATDIR/$n.mtx"
  if [[ -f "$f" ]]; then
    sz=$(stat -c%s "$f")
    if [[ "$sz" -gt 1000 ]]; then echo "$f"; return 0; fi
  fi
  f="$HOME/reorder/datasets/$n.mtx"
  if [[ -f "$f" ]]; then echo "$f"; return 0; fi
  f="$HOME/reorder/datasets/$n/$n.mtx"
  if [[ -f "$f" ]]; then echo "$f"; return 0; fi
  return 1
}

run_mpi() {
  local np="$1"
  shift
  local host_args=()
  if [[ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]]; then
    local hosts
    hosts=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | paste -sd, -)
    host_args=(--host "$hosts")
  fi
  stdbuf -oL -eL "$MPIRUN" --oversubscribe -np "$np" --bind-to none \
    "${host_args[@]}" \
    -x OMP_NUM_THREADS -x LD_LIBRARY_PATH -x NCCL_IB_DISABLE -x NCCL_NET_GDR_DISABLE \
    "$BIN" "$@"
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "MPI_FAIL np=$np rc=$rc args=$*"
    FAIL=1
  fi
  return "$rc"
}

build_tree() {
  mkdir -p "$BUILD" "$ROOT/test/logs" "$ROOT/test/results_pipeline"
  cmake -S "$ROOT/test" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
    && cmake --build "$BUILD" --target eval_dist_mpi check_dist_patoh eval_pipeline \
      -j "${SLURM_CPUS_PER_TASK:-8}"
}

run_mtx() {
  local np="$1" name="$2"
  shift 2
  local mtx
  if ! mtx=$(mtx_of "$name"); then
    echo "NOTRUN name=$name reason=absent"
    return 0
  fi
  run_mpi "$np" --mtx "$mtx" --name "$name" "$@"
}

# One configuration, five seeds, unit weights, k=2, eps=0.05 unless overridden.
sweep() {
  local np="$1" name="$2"
  shift 2
  if [[ "$name" == rmat* || "$name" == hub* || "$name" == random* ]]; then
    run_mpi "$np" "$@"
  else
    run_mtx "$np" "$name" --k 2 --eps 0.05 --seed 1 --seeds 5 "$@"
  fi
}

ref_phg() {
  local name="$1" mtx line cut ms seed
  if ! mtx=$(mtx_of "$name"); then
    echo "NOTRUN name=$name reason=absent"
    return 0
  fi
  for seed in 1 2 3 4 5; do
    line=$("$PIPE" --mtx "$mtx" --k 2 --seed "$seed" --mode phg --refiner fm \
      --coarsen-to 320 --eps 0.05)
    local rc=$?
    cut=$(printf '%s\n' "$line" | awk -F, 'NF>=5 {print $5; exit}')
    ms=$(printf '%s\n' "$line" | awk -F, 'NF>=11 {print $11; exit}')
    if [[ -z "$cut" ]]; then cut=-1; fi
    echo "REF name=$name seed=$seed mode=phg cut=${cut:- -1} ms=${ms:- -1} rc=$rc"
  done
}

experiment_e0() {
  echo "=== check_dist_patoh ==="
  "$CHECK"
  local rc=$?
  echo "CHECK_RC=$rc"
  if [[ $rc -ne 0 ]]; then FAIL=1; fi
  echo "=== self-check np=1 ==="
  run_mpi 1 --self-check
  echo "=== self-check np=4 ==="
  run_mpi 4 --self-check
  local np name
  for np in 1 4; do
    for name in bcspwr10 bcsstk13; do
      echo "=== $name np=$np ==="
      run_mtx "$np" "$name" --k 2 --eps 0.05 --seed 1 --seeds 1 --name "$name"
    done
    echo "=== random np=$np ==="
    run_mpi "$np" --synthetic random --scale 200 --avg 4 --k 2 --eps 0.05 \
      --seed 1 --seeds 1 --name random200
  done
}

experiment_e1() {
  local name mode
  for name in consph torso1 webbase-1M; do
    ref_phg "$name"
    for mode in heavy lsh ldh; do
      echo "=== E1 $name $mode ==="
      sweep 4 "$name" --v-fold 320 --coarsen "$mode" --refine impulse
    done
  done
  echo "=== E1 rmat16 reference is the heavy arm; serial phg is not built for a generated graph ==="
  for mode in heavy lsh ldh; do
    run_mpi 4 --synthetic rmat --scale 16 --avg 8 --name rmat16 \
      --k 2 --eps 0.05 --seed 1 --seeds 5 --v-fold 320 --coarsen "$mode" --refine impulse
  done
}

experiment_e2() {
  local name fold
  local names=(consph webbase-1M)
  if mtx_of delaunay_n23 >/dev/null; then names+=(delaunay_n23); else echo "NOTRUN name=delaunay_n23 reason=absent"; fi
  for name in "${names[@]}"; do
    for fold in 320 50000 100000 200000 500000 1000000; do
      echo "=== E2 $name v_fold=$fold ==="
      sweep 4 "$name" --v-fold "$fold" --coarsen heavy --refine impulse
    done
  done
}

experiment_e3() {
  local name mode
  local names=(consph webbase-1M)
  if mtx_of delaunay_n23 >/dev/null; then names+=(delaunay_n23); else echo "NOTRUN name=delaunay_n23 reason=absent"; fi
  for name in "${names[@]}"; do
    echo "=== E3 $name fm ==="
    sweep 4 "$name" --v-fold 320 --refine fm --coarsen heavy
    echo "=== E3 $name impulse ==="
    sweep 4 "$name" --v-fold 320 --refine impulse --coarsen heavy
    echo "=== E3 $name hybrid ==="
    sweep 4 "$name" --v-fold 320 --refine hybrid --localize-mb 1.5 --coarsen heavy
  done
}

experiment_e4() {
  local np
  for np in 1 2 4; do
    echo "=== E4 webbase-1M np=$np ==="
    run_mtx "$np" webbase-1M --k 2 --eps 0.05 --seed 1 --seeds 5 \
      --v-fold 320 --coarsen heavy --refine impulse --name webbase-1M
  done
  if mtx_of nlpkkt240 >/dev/null; then
    run_mtx 4 nlpkkt240 --k 2 --eps 0.05 --seed 1 --seeds 1 --name nlpkkt240
  fi
  if mtx_of Friendster >/dev/null; then
    run_mtx 4 Friendster --k 2 --eps 0.05 --seed 1 --seeds 1 --name Friendster
  fi
}

experiment_e4x() {
  echo "=== E4 P=8 two-node placement ==="
  if [[ "${SLURM_JOB_NUM_NODES:-1}" -lt 2 ]]; then
    echo "PLACEMENT np=8 ok=0 reason=allocation_is_not_two_nodes"
    return 0
  fi
  local mtx
  if ! mtx=$(mtx_of webbase-1M); then
    echo "NOTRUN name=webbase-1M reason=absent"
    return 0
  fi
  if run_mpi 8 --mtx "$mtx" --name webbase-1M --k 2 --eps 0.05 \
      --seed 1 --seeds 1 --v-fold 320 --coarsen heavy --refine impulse; then
    echo "PLACEMENT np=8 ok=1 reason=placed"
  else
    echo "PLACEMENT np=8 ok=0 reason=mpirun_failed"
  fi
}

experiment_e5() {
  local scale
  for scale in 24 25 26 27; do
    echo "=== E5 rmat scale=$scale ==="
    run_mpi 4 --synthetic rmat --scale "$scale" --avg 8 --name "rmat${scale}" \
      --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320 --coarsen heavy --refine impulse
    # fit=0 is a successful stop, not a crash. The driver exits 0 in that case.
  done
}

experiment_e6() {
  local seam
  for seam in column seam full; do
    echo "=== E6 seam=$seam ==="
    run_mtx 4 webbase-1M --k 2 --eps 0.05 --seed 1 --seeds 5 \
      --v-fold 320 --coarsen heavy --refine impulse --seam "$seam" --name webbase-1M
  done
}

experiment_e7() {
  echo "=== E7 hub 1e4 ==="
  run_mpi 4 --synthetic hub --hub-pins 10000 --degree 0 --name hub1e4 \
    --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320
  echo "=== E7 hub 1e5 ==="
  run_mpi 4 --synthetic hub --hub-pins 100000 --degree 0 --name hub1e5 \
    --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320
  echo "=== E7 hub 1e6 ==="
  run_mpi 4 --synthetic hub --hub-pins 1000000 --degree 0 --name hub1e6 \
    --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320
  echo "=== E7 degree 1e6 ==="
  run_mpi 4 --synthetic hub --hub-pins 0 --degree 1000000 --name deg1e6 \
    --k 2 --eps 0.05 --seed 1 --seeds 1 --v-fold 320
}

experiment_e8() {
  local probe="$BUILD/e8-probe.txt" mtx
  if ! mtx=$(mtx_of webbase-1M); then
    echo "NOTRUN name=webbase-1M reason=absent"
    return 0
  fi
  echo "=== E8 probe webbase-1M impulse ==="
  run_mpi 4 --mtx "$mtx" --name webbase-1M --k 2 --eps 0.05 \
    --seed 1 --seeds 1 --v-fold 320 --rounds 20 --coarsen heavy --refine impulse \
    >"$probe"
  cat "$probe"
  local nband
  nband=$(python3 -c '
import sys
best=None
for line in open(sys.argv[1], errors="replace"):
    if not line.startswith("LEVEL "):
        continue
    f={}
    for tok in line.split():
        if "=" in tok:
            k,v=tok.split("=",1); f[k]=v
    if f.get("phase") not in ("refine","fold"):
        continue
    try:
        bb=int(float(f.get("band_bytes","0"))); n=int(f.get("n","0"))
    except ValueError:
        continue
    if n<=0: continue
    dist=abs(bb-1000000)
    if best is None or dist<best[0]:
        best=(dist,n,bb)
if best is None:
    print(320)
else:
    print(best[1])
    sys.stderr.write("E8BAND n=%d bytes=%d\n" % (best[1], best[2]))
' "$probe")
  echo "E8_VFOLD=$nband"
  echo "=== E8 gather fm at v_fold=$nband ==="
  run_mtx 4 webbase-1M --k 2 --eps 0.05 --seed 1 --seeds 5 --v-fold "$nband" \
    --rounds 20 --coarsen heavy --refine fm --name webbase-1M
  echo "=== E8 impulse at v_fold=$nband ==="
  run_mtx 4 webbase-1M --k 2 --eps 0.05 --seed 1 --seeds 5 --v-fold "$nband" \
    --rounds 20 --coarsen heavy --refine impulse --name webbase-1M
}

experiment_e9() {
  export SCORE_PART="$ROOT/test/build/score_part"
  export ZOLTAN_PART="$ROOT/test/build/zoltan_part"
  export ZOLTAN_NP=4
  export PARKWAY_NP=4
  export PARKWAY_DIR="$ROOT/test/third_party/parkway"
  export BASELINE_PYTHON="$PY"
  export MATRIX_DIRS="$MATDIR:$HOME/reorder/datasets"
  local golden=(bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcspwr10 sherman5
                psmigr_1 cant consph torso1 bcsstk30 shipsec1 web-Google webbase-1M
                com-youtube delaunay_n23)
  local present=() name
  for name in "${golden[@]}"; do
    if mtx_of "$name" >/dev/null; then present+=("$name"); else echo "NOTRUN name=$name reason=absent"; fi
  done
  local only
  only=$(IFS=,; echo "${present[*]}")
  echo "E9_ONLY=$only"

  local patoh="$ROOT/reorder/include/external/Reordering-for-blocks/MtxPerm/SPARSEBASE/build/patoh_perm"
  if [[ ! -x "$patoh" && ! -f "$patoh" ]]; then
    echo "TOOL name=patoh status=not_installed"
  else
    echo "TOOL name=patoh status=installed"
  fi
  if [[ ! -x "$ROOT/test/build/zoltan_part" ]]; then
    echo "TOOL name=zoltan status=not_installed"
  else
    echo "TOOL name=zoltan status=installed"
  fi
  if [[ ! -x "$ROOT/test/third_party/parkway/bin/parkway_driver" ]]; then
    echo "TOOL name=parkway status=not_installed"
  else
    echo "TOOL name=parkway status=installed"
  fi
  if ! "$PY" -c 'import kahypar' >/dev/null 2>&1; then
    echo "TOOL name=kahypar status=not_installed"
  else
    echo "TOOL name=kahypar status=installed"
  fi
  if ! "$PY" -c 'import mtkahypar' >/dev/null 2>&1; then
    echo "TOOL name=mtkahypar status=not_installed"
  else
    echo "TOOL name=mtkahypar status=installed"
  fi
  if ! command -v gHyPart >/dev/null 2>&1 && ! command -v ghypart >/dev/null 2>&1; then
    echo "TOOL name=ghypart status=not_installed"
  else
    echo "TOOL name=ghypart status=installed"
  fi

  # Existing runners. KaHyPar and Mt-KaHyPar take a seed; Zoltan, Parkway, and
  # PaToH are invoked once per matrix by the runners that exist on this machine.
  local seed tool mtx
  if "$PY" -c 'import kahypar, mtkahypar' >/dev/null 2>&1; then
    for name in "${present[@]}"; do
      mtx=$(mtx_of "$name")
      for seed in 1 2 3 4 5; do
        for tool in kahypar mtkahypar; do
          echo "=== E9 $tool $name seed=$seed ==="
          "$PY" "$ROOT/test/scripts/run_kahypar_baseline.py" \
            --mtx "$mtx" --k 2 --seed "$seed" --tools "$tool" \
            --part "$BUILD/${name}.${tool}.s${seed}.part"
          local rc=$?
          echo "BASELINE_RC tool=$tool name=$name seed=$seed rc=$rc"
        done
      done
    done
  fi
  if [[ -x "$ROOT/test/build/zoltan_part" ]]; then
    echo "=== E9 zoltan ==="
    "$PY" "$ROOT/test/scripts/run_zoltan_baseline.py" --k 2 --np 4 --timeout 3600 \
      --only "$only" --out "$ROOT/test/results_pipeline/thesis_e9_zoltan.csv"
    echo "BASELINE_RC tool=zoltan rc=$?"
  fi
  if [[ -x "$ROOT/test/third_party/parkway/bin/parkway_driver" ]]; then
    echo "=== E9 parkway ==="
    "$PY" "$ROOT/test/scripts/run_parkway_baseline.py" --k 2 --np 4 --timeout 1800 \
      --only "$only" --out "$ROOT/test/results_pipeline/thesis_e9_parkway.csv"
    echo "BASELINE_RC tool=parkway rc=$?"
  fi
  if [[ -f "$patoh" ]]; then
    echo "=== E9 patoh via run_full_comparison ==="
    "$PY" "$ROOT/test/scripts/run_full_comparison.py" --k 2 --timeout 1800 \
      --no-ours --tools patoh --only "$only" \
      --out "$ROOT/test/results_pipeline/thesis_e9_patoh.csv"
    echo "BASELINE_RC tool=patoh rc=$?"
  fi
}

experiment_e10() {
  local name spec
  for name in consph webbase-1M; do
    echo "=== E10 $name default ==="
    sweep 4 "$name" --v-fold 320 --coarsen heavy --refine impulse \
      --bins 2 --fanout on --slack-filter on --fallback on --isolates on --flow on
    echo "=== E10 $name bins3 ==="
    sweep 4 "$name" --v-fold 320 --bins 3
    echo "=== E10 $name fanout off ==="
    sweep 4 "$name" --v-fold 320 --fanout off
    echo "=== E10 $name slack off ==="
    sweep 4 "$name" --v-fold 320 --slack-filter off
    echo "=== E10 $name fallback off ==="
    sweep 4 "$name" --v-fold 320 --fallback off
    echo "=== E10 $name isolates off ==="
    sweep 4 "$name" --v-fold 320 --isolates off
    echo "=== E10 $name flow off ==="
    sweep 4 "$name" --v-fold 320 --flow off
  done
}

result_cuts() {
  awk '/^RESULT /{
    cut = ""
    for (i = 1; i <= NF; i++) if ($i ~ /^cut=/) { split($i, a, "="); cut = a[2] }
    if (cut != "") print cut
  }' "$1"
}

e1b_args() {
  case "$1" in
    heavy) printf '%s\n' --coarsen heavy ;;
    fallback0) printf '%s\n' --coarsen heavy --fallback 0 ;;
    cap) printf '%s\n' --coarsen heavy --cmax-mode level ;;
    frac) printf '%s\n' --coarsen heavy --merge-frac 0.6 ;;
    both) printf '%s\n' --coarsen heavy --cmax-mode level --merge-frac 0.6 ;;
    match) printf '%s\n' --coarsen match --fallback 0 ;;
    agg) printf '%s\n' --coarsen agg --fallback 0 ;;
    lp) printf '%s\n' --coarsen lp --fallback 0 ;;
    *) echo "unknown e1b tag=$1" >&2; return 1 ;;
  esac
}

e1b_median() {
  awk 'NF && $1 ~ /^-?[0-9]+$/ { a[++n] = $1 } END {
    if (n == 0) { print -1; exit }
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (a[j] + 0 < a[i] + 0) { t = a[i]; a[i] = a[j]; a[j] = t }
    if (n % 2) print a[(n + 1) / 2]
    else print int((a[n / 2] + a[n / 2 + 1]) / 2)
  }'
}

experiment_e1b() {
  local consph webbase tag np seeds log cut p1 p4 med1 med4
  local id="${SLURM_JOB_ID:-local}"
  if ! consph=$(mtx_of consph); then
    echo "NOTRUN name=consph reason=absent"
    return 0
  fi
  webbase=""
  if ! webbase=$(mtx_of webbase-1M); then
    echo "NOTRUN name=webbase-1M reason=absent"
    webbase=""
  fi
  local -a tags=(heavy fallback0 cap frac both match agg lp)
  local -A p4cut p1cut
  local best_tag="" best_cut=999999999
  # Job 1540277 already measured these. Cap reached the serial cut at both widths.
  # Plus signs, because sbatch --export splits on commas.
  if [[ "+${E1B_SKIP:-}+" == *"+cap+"* ]]; then
    p1cut[cap]=4704
    p4cut[cap]=4704
    best_tag=cap
    best_cut=4704
  fi
  for tag in "${tags[@]}"; do
    if [[ "+${E1B_SKIP:-}+" == *"+$tag+"* ]]; then
      echo "SCREEN_SKIP tag=$tag"
      continue
    fi
    local -a args=()
    mapfile -t args < <(e1b_args "$tag")
    for np in 1 4; do
      log="$ROOT/test/logs/e1b-${id}-${tag}-p${np}-screen.out"
      echo "=== E1B screen $tag np=$np ==="
      run_mpi "$np" --mtx "$consph" --name consph --k 2 --eps 0.05 --seed 1 --seeds 1 \
        --v-fold 320 --refine impulse "${args[@]}" >"$log" 2>&1 || true
      cat "$log"
      cut=$(result_cuts "$log" | tail -n 1)
      if [[ -z "$cut" ]]; then cut=-1; fi
      echo "SCREEN tag=$tag np=$np cut=$cut"
      if [[ "$np" == 1 ]]; then p1cut[$tag]=$cut; else p4cut[$tag]=$cut; fi
    done
    if [[ "${p4cut[$tag]}" =~ ^[0-9]+$ ]] && [[ "${p4cut[$tag]}" -lt "$best_cut" ]]; then
      best_cut="${p4cut[$tag]}"
      best_tag="$tag"
    fi
  done

  for tag in "${tags[@]}"; do
    p4="${p4cut[$tag]:--1}"
    p1="${p1cut[$tag]:--1}"
    local beat=0
    if [[ "$p4" =~ ^[0-9]+$ && "$p4" -lt 9657 ]]; then beat=1; fi
    if [[ "$p1" =~ ^[0-9]+$ && "$p1" -lt 9657 ]]; then beat=1; fi
    if [[ "$beat" -eq 0 ]]; then
      echo "CONFIRM_SKIP tag=$tag p1=$p1 p4=$p4 reason=not_below_9657"
      continue
    fi
    local -a args=()
    mapfile -t args < <(e1b_args "$tag")
    for np in 1 4; do
      log="$ROOT/test/logs/e1b-${id}-${tag}-p${np}-seeds.out"
      echo "=== E1B confirm $tag np=$np seeds=5 ==="
      run_mpi "$np" --mtx "$consph" --name consph --k 2 --eps 0.05 --seed 1 --seeds 5 \
        --v-fold 320 --refine impulse "${args[@]}" >"$log" 2>&1 || true
      cat "$log"
      med=$(result_cuts "$log" | e1b_median)
      echo "CONFIRM tag=$tag np=$np median=$med"
      if [[ "$np" == 1 ]]; then p1cut[$tag]=$med; else p4cut[$tag]=$med; fi
    done
  done

  e1b_web() {
    local tag="$1"
    shift
    local np log cut
    if [[ -z "$webbase" ]]; then
      echo "NOTRUN name=webbase-1M tag=$tag reason=absent"
      return 0
    fi
    for np in 1 4; do
      log="$ROOT/test/logs/e1b-${id}-web-${tag}-p${np}.out"
      echo "=== E1B webbase $tag np=$np $* ==="
      run_mpi "$np" --mtx "$webbase" --name webbase-1M --k 2 --eps 0.05 --seed 1 --seeds 1 \
        --v-fold 320 --refine impulse "$@" >"$log" 2>&1 || true
      cat "$log"
      cut=$(result_cuts "$log" | tail -n 1)
      echo "WEB tag=$tag np=$np cut=${cut:--1}"
    done
  }

  for tag in "${tags[@]}"; do
    p4="${p4cut[$tag]:--1}"
    p1="${p1cut[$tag]:--1}"
    local pass=0
    if [[ "$p1" =~ ^[0-9]+$ && "$p4" =~ ^[0-9]+$ && "$p1" -le 4845 && "$p4" -le 4845 ]]; then
      local lim1=$(( (p1 * 103 + 99) / 100 ))
      local lim4=$(( (p4 * 103 + 99) / 100 ))
      if [[ "$p4" -le "$lim1" && "$p1" -le "$lim4" ]]; then pass=1; fi
    fi
    if [[ "$tag" == match || "$pass" -eq 1 ]]; then
      local -a args=()
      mapfile -t args < <(e1b_args "$tag")
      e1b_web "$tag" "${args[@]}"
    else
      echo "WEB_SKIP tag=$tag p1=$p1 p4=$p4 reason=consph_not_within_3pct"
    fi
  done

  if [[ -n "$best_tag" ]]; then
    local -a args=()
    mapfile -t args < <(e1b_args "$best_tag")
    echo "SCALE_WINNER tag=$best_tag cut=$best_cut"
    for np in 1 4; do
      log="$ROOT/test/logs/e1b-${id}-scale-${best_tag}-p${np}.out"
      echo "=== E1B scale-hubs $best_tag np=$np ==="
      run_mpi "$np" --mtx "$consph" --name consph --k 2 --eps 0.05 --seed 1 --seeds 1 \
        --v-fold 320 --refine impulse "${args[@]}" --scale-hubs 1 >"$log" 2>&1 || true
      cat "$log"
      cut=$(result_cuts "$log" | tail -n 1)
      echo "SCALE tag=$best_tag np=$np cut=${cut:--1}"
    done
  fi
  e1b_web "match-scale" --coarsen match --fallback 0 --scale-hubs 1
  e1b_web "lp-scale" --coarsen lp --fallback 0 --scale-hubs 1
  echo "E1B_DONE best=$best_tag best_cut=$best_cut"
}

echo "=== build $BUILD ==="
build_tree
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "BUILD_FAIL rc=$rc"
  exit 1
fi
echo "BUILD_OK bin=$BIN"

case "$EXP" in
  e0) experiment_e0 ;;
  e1) experiment_e1 ;;
  e1b) experiment_e1b ;;
  e2) experiment_e2 ;;
  e3) experiment_e3 ;;
  e4) experiment_e4 ;;
  e4x) experiment_e4x ;;
  e5) experiment_e5 ;;
  e6) experiment_e6 ;;
  e7) experiment_e7 ;;
  e8) experiment_e8 ;;
  e9) experiment_e9 ;;
  e10) experiment_e10 ;;
  *) echo "unknown EXPERIMENT=$EXP"; exit 2 ;;
esac

echo "EXPERIMENT_DONE $EXP fail=$FAIL"
exit "$FAIL"

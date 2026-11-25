#!/bin/bash
#SBATCH --job-name=dist-wave3
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodelist=edu01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=170G
#SBATCH --time=01:55:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-wave3-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-wave3-%j.err

set -uo pipefail
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/lib:${LD_LIBRARY_PATH:-}"
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
export PATH="$MPI_BIN:$PATH"
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_DISABLE=1
export HWLOC_ALLOW=all
export HWLOC_COMPONENTS=x86,linux
export OMPI_MCA_btl_vader_single_copy_mechanism=none

SRC=/home/elia.gatti/dist-patoh-louvain
GMAT=/home/elia.gatti/giant_matrices
BUILD="/home/elia.gatti/dist-patoh/test/logs/build-${SLURM_JOB_ID}"
mkdir -p "$BUILD"

cmake -S "$SRC/test" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON || exit 1
cmake --build "$BUILD" --target check_dist_patoh eval_dist_mpi eval_dist_mpi_bench -j 8 || exit 1
BIN="$BUILD/eval_dist_mpi_bench"
if [[ ! -x "$BIN" ]]; then
  echo "FATAL: missing binary $BIN" >&2
  exit 1
fi
echo "HOST=$(hostname) JOB=${SLURM_JOB_ID} GIT=$(git -C "$SRC" rev-parse --short HEAD) BIN=$BIN"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "=== SELF CHECKS ==="
"$BUILD/check_dist_patoh"
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BUILD/eval_dist_mpi" --self-check
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 8 "$BUILD/eval_dist_mpi" --self-check

echo "=== 5-SEC GPU WAVE3 SMOKE CHECK (loc>=2048, CUDA SHP k-way & local-net-ids & RMA) ==="
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BIN" \
  --synthetic rmat --scale 14 --avg 8 --k 16 --eps 0.05 --seed 1 --preset cluster-gpu \
  --dist-net-meta 1 --local-net-ids 1 --shp-kway 1 --rma-a2a 1 \
  --dedup-majority 1 --stack-stride 1.45 --rebal-exscan 1 --pfanout 1 \
  --name smoke_gpu_w3_np4_k16

export DIST_PATOH_MEM_AUDIT=1
export DIST_PATOH_PROFILE_FOLD=1

run_case() {
  local name="$1" np="$2" lim="$3"; shift 3
  echo ">>> START ${name} at $(date +%H:%M:%S)"
  echo ">>> START ${name} at $(date +%H:%M:%S)" >&2
  local t0
  t0=$(date +%s%3N)
  set +e
  timeout "$lim" "$MPI_BIN/mpirun" --oversubscribe --bind-to none -np "$np" "$BIN" --name "$name" "$@"
  local rc=$?
  set -e
  local t1
  t1=$(date +%s%3N)
  echo "<<< END ${name} rc=${rc} wall_ms=$((t1-t0)) at $(date +%H:%M:%S)"
}

ORKUT_MTX=$(find "$GMAT/aff-orkut-user2groups" -maxdepth 1 -name "*.mtx" | head -n 1)
PRESET="--preset cluster-gpu --dist-fold-exact 1 --eps 0.05 --seed 1"
BASE="--dedup-majority 1 --stack-stride 1.45 --rebal-exscan 1 --pfanout 1 --gpu-arb 1 --gpu-contract 1"

echo "=== PART 1: WS11 --local-net-ids 0 vs 1 under --dist-net-meta 1 ==="
run_case "arabic-2005__dnm1_loc0" 4 450 --mtx "$GMAT/arabic-2005/arabic-2005.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $BASE --dist-net-meta 1 --local-net-ids 0
run_case "arabic-2005__dnm1_loc1" 4 450 --mtx "$GMAT/arabic-2005/arabic-2005.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $BASE --dist-net-meta 1 --local-net-ids 1
run_case "uk-2002__dnm1_loc0_np8" 8 400 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 2 $PRESET --dist-fold-mode ml $BASE --dist-net-meta 1 --local-net-ids 0
run_case "uk-2002__dnm1_loc1_np8" 8 400 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 2 $PRESET --dist-fold-mode ml $BASE --dist-net-meta 1 --local-net-ids 1
run_case "nlpkkt240__dnm1_loc0" 4 800 --mtx "$GMAT/nlpkkt240/nlpkkt240.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $BASE --dist-net-meta 1 --local-net-ids 0
run_case "nlpkkt240__dnm1_loc1" 4 800 --mtx "$GMAT/nlpkkt240/nlpkkt240.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $BASE --dist-net-meta 1 --local-net-ids 1

echo "=== PART 2: WS12 --shp-kway 0 vs 1 (k=16 & k=64) ==="
run_case "uk-2002__k16_base"   4 500 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 16 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 0 --shp-kway 0
run_case "uk-2002__k16_polish" 4 500 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 16 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 1 --shp-kway 0
run_case "uk-2002__k16_shpk"   4 500 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 16 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 0 --shp-kway 1
run_case "uk-2002__k64_polish" 4 650 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 64 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 1 --shp-kway 0
run_case "uk-2002__k64_shpk"   4 650 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 64 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 0 --shp-kway 1
if [[ -n "$ORKUT_MTX" ]]; then
  run_case "aff-orkut__k64_polish" 4 650 --mtx "$ORKUT_MTX" --k 64 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 1 --shp-kway 0
  run_case "aff-orkut__k64_shpk"   4 650 --mtx "$ORKUT_MTX" --k 64 $PRESET $BASE --local-net-ids 1 --kway-vol-polish 0 --shp-kway 1
fi

echo "=== PART 3: WS13 --rma-a2a 0 vs 1 (np=8) ==="
run_case "uk-2002__rma0_np8_k16" 8 500 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 16 $PRESET $BASE --local-net-ids 1 --shp-kway 1 --rma-a2a 0
run_case "uk-2002__rma1_np8_k16" 8 500 --mtx "$GMAT/uk-2002/uk-2002.mtx" --k 16 $PRESET $BASE --local-net-ids 1 --shp-kway 1 --rma-a2a 1

rm -rf "$BUILD"
echo "=== DONE WAVE 3 ==="

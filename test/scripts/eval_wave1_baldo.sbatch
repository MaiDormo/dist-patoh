#!/bin/bash
#SBATCH --job-name=dist-wave1
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodelist=edu01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=170G
#SBATCH --time=01:55:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-wave1-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-wave1-%j.err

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

cmake -S "$SRC/test" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON
cmake --build "$BUILD" --target check_dist_patoh eval_dist_mpi eval_dist_mpi_bench -j 8
BIN="$BUILD/eval_dist_mpi_bench"
echo "HOST=$(hostname) JOB=${SLURM_JOB_ID} GIT=$(git -C "$SRC" rev-parse --short HEAD) BIN=$BIN"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

echo "=== SELF CHECKS ==="
"$BUILD/check_dist_patoh"
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 4 "$BUILD/eval_dist_mpi" --self-check
"$MPI_BIN/mpirun" --oversubscribe --bind-to none -np 8 "$BUILD/eval_dist_mpi" --self-check

export DIST_PATOH_MEM_AUDIT=1
export DIST_PATOH_PROFILE_COARSEN=1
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
W4="--dedup-majority 1 --dedup-skip-pct 0.05"
W45="--dedup-majority 1 --dedup-skip-pct 0.05 --stack-stride 1.8"
W1ALL="--dedup-majority 1 --dedup-skip-pct 0.05 --stack-stride 1.8 --rebal-exscan 1 --deg-owner 1 --pfanout 1"

echo "=== PART 1: nlpkkt240 (np=4, k=2, ml_diff) — ABLATION vs ws0 (685.9s / 17.41 GiB / cut=493,361) ==="
run_case "nlpkkt240__w4_np4_k2"    4 1100 --mtx "$GMAT/nlpkkt240/nlpkkt240.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $W4
run_case "nlpkkt240__w45_np4_k2"   4 1100 --mtx "$GMAT/nlpkkt240/nlpkkt240.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $W45
run_case "nlpkkt240__w1all_np4_k2" 4 1100 --mtx "$GMAT/nlpkkt240/nlpkkt240.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $W1ALL

echo "=== PART 2: uk-2002 (np=4 & np=8, k=2, ml + k=8) ==="
run_case "uk-2002__w45_np4_k2"     4 450  --mtx "$GMAT/uk-2002/uk-2002.mtx"     --k 2 $PRESET --dist-fold-mode ml $W45
run_case "uk-2002__w1all_np4_k2"   4 450  --mtx "$GMAT/uk-2002/uk-2002.mtx"     --k 2 $PRESET --dist-fold-mode ml $W1ALL
run_case "uk-2002__w1all_np8_k2"   8 400  --mtx "$GMAT/uk-2002/uk-2002.mtx"     --k 2 $PRESET --dist-fold-mode ml $W1ALL
run_case "uk-2002__w1all_np4_k8"   4 600  --mtx "$GMAT/uk-2002/uk-2002.mtx"     --k 8 $PRESET --dist-fold-mode ml $W1ALL

echo "=== PART 3: arabic-2005 & aff-orkut (np=4, k=2, ml_diff) ==="
run_case "arabic-2005__w45_np4_k2"   4 600 --mtx "$GMAT/arabic-2005/arabic-2005.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $W45
run_case "arabic-2005__w1all_np4_k2" 4 600 --mtx "$GMAT/arabic-2005/arabic-2005.mtx" --k 2 $PRESET --dist-fold-mode ml_diff $W1ALL
if [[ -n "$ORKUT_MTX" ]]; then
  run_case "aff-orkut__w45_np4_k2"   4 500 --mtx "$ORKUT_MTX" --k 2 $PRESET --dist-fold-mode ml_diff $W45
  run_case "aff-orkut__w1all_np4_k2" 4 500 --mtx "$ORKUT_MTX" --k 2 $PRESET --dist-fold-mode ml_diff $W1ALL
fi

echo "=== WAVE1_DONE ==="

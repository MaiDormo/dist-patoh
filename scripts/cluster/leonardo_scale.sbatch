#!/usr/bin/env bash
# CINECA Leonardo Booster (boost_usr_prod) multi-node scaling script for eval_gpu.
# Hardware per node: 4x custom NVIDIA A100 SXM4 (64 GB HBM2e, sm_80), 4x HDR100 IB (400 Gbps), 512 GB RAM.
#
# Submit one job per node count (np = 4, 16, 32, 64):
#   sbatch -A <YOUR_ACCOUNT> --nodes=1  scripts/cluster/leonardo_scale.sbatch
#   sbatch -A <YOUR_ACCOUNT> --nodes=4  scripts/cluster/leonardo_scale.sbatch
#   sbatch -A <YOUR_ACCOUNT> --nodes=8  scripts/cluster/leonardo_scale.sbatch
#   sbatch -A <YOUR_ACCOUNT> --nodes=16 scripts/cluster/leonardo_scale.sbatch
#
# Optional overrides (pass via --export=ALL,VAR=VAL):
#   MAT_ROOT=/path/to/matrices    Root containing <name>/<name>.mtx
#   CACHE_DIR=/path/to/cache      Shared CSR cache dir (empty disables; avoids re-parsing .mtx)
#   VCYCLES=2                     Controlled scaling (use 12 for adaptive best-cut runs)
#   TWO_TIERS="0 1"               Compare flat NCCL vs two-tier node-leader staging
#   NODE_COARSEST_MODES="0 1"     Compare world-wide vs capped-16 Node-0 coarsest/FM replication
#   SKIP_LARGE_ON_1NODE=1         Skip GAP-urand / MOLIERE_2016 / com-Friendster when np=4
#   BUILD_ONLY=0                  Set 1 on a 1-node debug job to build once before scaling

#SBATCH --job-name=dist-patoh-leo
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/leo-%x-n%N-%j.out
#SBATCH --error=logs/leo-%x-n%N-%j.err

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
NP="${SLURM_NTASKS:-$((SLURM_NNODES * 4))}"
MAT_ROOT="${MAT_ROOT:-${WORK:-$ROOT}/matrices}"
CACHE_DIR="${CACHE_DIR-${WORK:-$ROOT}/gladius_csr_cache}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-leo-sm80}"
OUT_DIR="${OUT_DIR:-$ROOT/logs/leo_np${NP}_${SLURM_JOB_ID:-local}}"
VCYCLES="${VCYCLES:-2}"
TWO_TIERS="${TWO_TIERS:-0 1}"
NODE_COARSEST_MODES="${NODE_COARSEST_MODES:-0 1}"
K="${K:-2}"
EPS="${EPS:-0.05}"
SEED="${SEED:-1}"
SKIP_LARGE_ON_1NODE="${SKIP_LARGE_ON_1NODE:-1}"
mkdir -p "$ROOT/logs" "$OUT_DIR"
if [[ -n "$CACHE_DIR" ]]; then
  mkdir -p "$CACHE_DIR"
  export DIST_PATOH_CSR_CACHE="$CACHE_DIR"
fi

# Load Leonardo modules (adjust versions if `module avail` differs on your allocation).
if command -v module >/dev/null 2>&1; then
  module purge
  module load profile/deeplrn || true
  module load cuda/12.3 || module load cuda/12.2 || module load cuda || true
  module load openmpi || true
  module load nccl || true
  module load cmake || true
fi

# Native InfiniBand + GPUDirect RDMA via NCCL.
export OMP_NUM_THREADS=1
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_DISABLE=0
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# Keep per-process CUDA mempool threshold at code default (~87.5% = ~56 GiB on A100-64GB).
unset DIST_PATOH_MEMPOOL_MB || true

# Build once for A100 (sm_80) if missing (or when BUILD_ONLY=1).
if [[ ! -x "$BUILD_DIR/eval_gpu" || "${BUILD_ONLY:-0}" -eq 1 ]]; then
  echo "=== Building eval_gpu + test_gpu for sm_80 in $BUILD_DIR ==="
  cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA=ON \
    -DDIST_PATOH_CUDA_ARCHES="80"
  cmake --build "$BUILD_DIR" -j 16 --target eval_gpu test_gpu
fi
if [[ "${BUILD_ONLY:-0}" -eq 1 ]]; then
  echo "BUILD_ONLY=1 done."
  exit 0
fi

# Quick pre-flight sanity check (pass NCCL_DEBUG=INFO manually once on 2 nodes to confirm NET/IB + GDR).
echo "=== Leonardo job: nodes=${SLURM_NNODES:-1} np=$NP k=$K eps=$EPS seed=$SEED vcycles=$VCYCLES ==="
echo "=== Hostlist: ${SLURM_JOB_NODELIST:-local} ==="
srun --mpi=pmix --ntasks="$NP" --ntasks-per-node=4 --cpus-per-task=8 \
  "$BUILD_DIR/test_gpu" --self-check > "$OUT_DIR/test_gpu.log" 2>&1 \
  && echo "[PASS] test_gpu (np=$NP)" \
  || { echo "[WARN] test_gpu returned nonzero (see $OUT_DIR/test_gpu.log)"; }

# Matrices to sweep (override MATRICES="sk-2005 mycielskian20" if desired).
DEFAULT_MATRICES=(soc-LiveJournal1 nlpkkt120 sk-2005 mycielskian20 GAP-twitter com-Friendster GAP-urand MOLIERE_2016)
read -r -a MAT_LIST <<< "${MATRICES:-${DEFAULT_MATRICES[*]}}"

SUMMARY="$OUT_DIR/summary.txt"
: > "$SUMMARY"

for mat in "${MAT_LIST[@]}"; do
  if [[ "$NP" -le 4 && "$SKIP_LARGE_ON_1NODE" -eq 1 ]]; then
    case "$mat" in
      com-Friendster|GAP-urand|MOLIERE_2016)
        echo "[SKIP] $mat on np=$NP (exceeds or crowds 64 GB/GPU on 1 Leonardo node)" | tee -a "$SUMMARY"
        continue
        ;;
    esac
  fi

  mtx="$MAT_ROOT/$mat/$mat.mtx"
  if [[ ! -f "$mtx" ]]; then
    mtx="$MAT_ROOT/billion/$mat/$mat.mtx"
  fi
  if [[ ! -f "$mtx" ]]; then
    echo "[MISS] $mat not found under $MAT_ROOT" | tee -a "$SUMMARY"
    continue
  fi

  for tt in $TWO_TIERS; do
    # At np=4 (1 node), two-tier has no inter-node hop; skip tt=1 unless requested explicitly.
    if [[ "$NP" -le 4 && "$tt" -eq 1 && -z "${TWO_TIERS_FORCE:-}" ]]; then
      continue
    fi
    for nc in $NODE_COARSEST_MODES; do
      # At np=4 (1 node), Node-0 replication is identical to world; skip nc=1 unless forced.
      if [[ "$NP" -le 4 && "$nc" -eq 1 && -z "${NODE_COARSEST_FORCE:-}" ]]; then
        continue
      fi
      log="$OUT_DIR/${mat}_np${NP}_tt${tt}_nc${nc}_vc${VCYCLES}.log"
      echo ">>> Running $mat np=$NP tt=$tt nc=$nc vc=$VCYCLES ($(date +%H:%M:%S))"
      if DIST_PATOH_NODE_COARSEST="$nc" srun --mpi=pmix --ntasks="$NP" --ntasks-per-node=4 --cpus-per-task=8 \
           "$BUILD_DIR/eval_gpu" \
             --mtx "$mtx" --name "$mat" \
             --k "$K" --eps "$EPS" --seed "$SEED" \
             --vcycles "$VCYCLES" --two-tier "$tt" --prof 1 \
           > "$log" 2>&1; then
        echo "--- $mat np=$NP tt=$tt nc=$nc vc=$VCYCLES ---" | tee -a "$SUMMARY"
        grep -E "^GPU_BENCH |^  GPU_PHASES |^  GPU_COMM \(max\)" "$log" | tee -a "$SUMMARY"
      else
        echo "[FAIL] $mat np=$NP tt=$tt nc=$nc vc=$VCYCLES (see $log)" | tee -a "$SUMMARY"
      fi
    done
  done
done

echo "=== Finished $(date +%H:%M:%S) -> $SUMMARY ==="

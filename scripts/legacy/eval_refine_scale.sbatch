#!/usr/bin/env bash
# Cut-band refinement study on one GPU node.
# Build first (login node is enough to compile):
#   module load CUDA/12.5.0
#   cmake -S test -B test/build-scale-cuda -DUSE_CUDA=ON
#   cmake --build test/build-scale-cuda --target eval_refine_scale -j 8
#SBATCH --job-name=refine-scale
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/refine-scale-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/refine-scale-%j.err

set -euo pipefail
module purge
module load CUDA/12.5.0
# The binary is linked against the GCCcore 13.3 OpenMP runtime.
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_refine_scale
MAT=$ROOT/test/third_party/matrices
OUT=$ROOT/test/results_refine_scale
mkdir -p "$OUT" "$ROOT/test/logs"
# Fresh CSV for the critical-pin comparison run.
: > "$OUT/scale.csv"

"$BIN" --self-check
"$BIN" --window 1 --csv "$OUT/scale.csv"

run() {
  local file=$1 k=$2 rounds=$3 prefix=$4
  if [[ ! -f $file ]]; then
    echo "missing $file"
    return 0
  fi
  "$BIN" --mtx "$file" --k "$k" --rounds "$rounds" --prefix "$prefix" --csv "$OUT/scale.csv"
}

run "$MAT/cant.mtx" 8 4 1200
run "$MAT/web-Google.mtx" 8 3 800
run "$MAT/torso1.mtx" 8 3 800
run "$MAT/delaunay_n23.mtx" 8 2 400
run "$MAT/soc-LiveJournal1.mtx" 8 2 300
echo "results: $OUT/scale.csv"

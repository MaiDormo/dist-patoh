#!/usr/bin/env bash
# v3 bisection vs critical-pin refinement with nets owned by 4 GPUs.
# edu01: 32 CPUs, 4x A30. 32/4 = 8 CPUs per GPU, under the 12 cap.
#SBATCH --job-name=owned-refine
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=01:50:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/owned-refine-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/owned-refine-%j.err

module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32
export DIST_PATOH_TIME=1

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_owned
MAT=$ROOT/test/third_party/matrices
REF=$ROOT/test/results_full_comparison/results_hpc_k2.csv
OUT=$ROOT/test/results_refine_scale/owned_k2.csv
mkdir -p "$ROOT/test/logs" "$ROOT/test/results_refine_scale"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset}"
echo "matrix,classic_cut,classic_imb,classic_ms,owned_cut,owned_imb,owned_ms,owned_moved,owned_gpus,owned_mismatches,resident_bytes,cross_bytes,kahypar_cut,mtkahypar_cut,metis_cut,zoltan_cut,parkway_cut,csv_v3_cut" > "$OUT"

for m in bcspwr10 sherman5 bcsstk13 bcsstk15 bcsstk16 bcsstk17 bcsstk25 bcsstk30 \
         cant consph shipsec1 torso1 psmigr_1 webbase-1M web-Google \
         delaunay_n23 soc-LiveJournal1; do
  f="$MAT/$m.mtx"
  if [[ ! -f "$f" ]]; then
    echo "missing $m" >&2
    continue
  fi
  echo "=== $m $(date +%H:%M:%S)"
  "$BIN" --mtx "$f" --gpus 4 --ref "$REF" | tail -n 1 | tee -a "$OUT"
done
echo "done $(date +%H:%M:%S)"

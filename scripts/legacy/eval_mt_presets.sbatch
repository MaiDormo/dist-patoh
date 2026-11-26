#!/usr/bin/env bash
# Mt-KaHyPar presets on the dumped full hypergraphs. The ablation job's
# webbase runs aborted because hwloc reported 0 PUs; this job retries them.
#
#SBATCH --job-name=mt-presets
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=01:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/mt-presets-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/mt-presets-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
# hwloc in this Mt-KaHyPar build reports 0 PUs inside the Slurm cgroup.
export HWLOC_ALLOW=all
export HWLOC_COMPONENTS=x86,linux
export TBB_NUM_THREADS=8

ROOT=/home/elia.gatti/dist-patoh
PY=$ROOT/test/venv_baselines/bin/python
SCR=$ROOT/test/scripts/reference_ablation.py
WORK=$ROOT/test/results_pipeline/ablation_work
OUT=$ROOT/test/results_pipeline/ablation_mt_sbatch.csv
mkdir -p "$ROOT/test/logs" "$WORK"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} job ${SLURM_JOB_ID:-local}"
echo "matrix,variant,tool,cut,imbalance,ms,status,seed" > "$OUT"

for graph in webbase-1M web-Google; do
  hgr=$WORK/$graph.hgr
  if [[ ! -s "$hgr" ]]; then
    echo "${graph},dump,mtkahypar,-1,0,0,error,42" >> "$OUT"
    echo "missing $hgr" >&2
    continue
  fi
  for variant in default quality highest_quality; do
    echo "=== $graph $variant $(date +%H:%M:%S)"
    if ! "$PY" "$SCR" --worker mtkahypar --variant "$variant" --graph "$graph" \
         --hgr "$hgr" --work "$WORK" --seed 42 --timeout 1800 --out "$OUT" \
         | tee -a "$OUT"; then
      echo "${graph},${variant},mtkahypar,-1,0,0,error,42" >> "$OUT"
    fi
  done
done

echo "=== gates $(date +%H:%M:%S)"
cd "$ROOT/test"
"$ROOT/test/build-scale-cuda/check_correctness"; g1=$?
echo "check_correctness exit $g1"
"$ROOT/test/build-scale-cuda/check_dist_patoh"; g2=$?
echo "check_dist_patoh exit $g2"
"$ROOT/test/build-scale-cuda/eval_refine_scale" --self-check; g3=$?
echo "eval_refine_scale exit $g3"
if [[ "$g1" -ne 0 || "$g2" -ne 0 || "$g3" -ne 0 ]]; then exit 1; fi
exit 0

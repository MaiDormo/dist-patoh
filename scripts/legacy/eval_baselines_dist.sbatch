#!/usr/bin/env bash
# Zoltan PHG and Parkway on the same graphs, rank count, and nodes as
# eval_dist_mpi. Both are CPU codes, so the allocation is CPUs only.
# VARIANT=gate  -> 4 ranks on edu01
# VARIANT=cross -> 2 ranks on edu01 and 2 ranks on edu02
#SBATCH --job-name=dist-base
#SBATCH --account=vella.edu
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:0
#SBATCH --time=00:30:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/dist-base-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/dist-base-%j.err

set -u
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1

ROOT=/home/elia.gatti/dist-patoh
MAT=$ROOT/test/third_party/matrices
MPI_BIN=/opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin
PY=$ROOT/test/scripts
OUT=$ROOT/test/results_pipeline/dist_baselines
mkdir -p "$OUT" "$ROOT/test/logs" "$OUT/tmp"
export TMPDIR=$OUT/tmp

VARIANT="${VARIANT:-gate}"
HOSTS=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | paste -sd, -)
NP=4
MAP="ppr:4:node"
if [[ "$VARIANT" == "cross" ]]; then
  MAP="ppr:2:node"
fi

WRAP=$(mktemp -d)
cat > "$WRAP/mpirun" <<EOF
#!/usr/bin/env bash
exec ${MPI_BIN}/mpirun --oversubscribe --bind-to none --map-by ${MAP} --host ${HOSTS} \\
  -x OMP_NUM_THREADS -x LD_LIBRARY_PATH "\$@"
EOF
chmod +x "$WRAP/mpirun"
export PATH="$WRAP:$MPI_BIN:$PATH"

echo "variant=$VARIANT hosts=$HOSTS np=$NP map=$MAP job=${SLURM_JOB_ID:-local}"
"$WRAP/mpirun" -np "$NP" hostname

for name in bcsstk13 consph; do
  if [[ "${BASE_ONLY:-both}" != "parkway" ]]; then
    echo "=== zoltan $name ==="
    python3 "$PY/run_zoltan_baseline.py" --mtx "$MAT/${name}.mtx" --k 2 --np "$NP" \
      --part "$OUT/${name}.${VARIANT}.zoltan.part"
  fi
  if [[ "${BASE_ONLY:-both}" != "zoltan" ]]; then
    echo "=== parkway $name ==="
    python3 "$PY/run_parkway_baseline.py" --mtx "$MAT/${name}.mtx" --k 2 --np "$NP" \
      --part "$OUT/${name}.${VARIANT}.parkway.part"
  fi
done

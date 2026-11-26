#!/usr/bin/env bash
# Phase 1: A/B/C/D on six matrices, three seeds.
# A = our initial cut on the coarsest graph
# B = KaHyPar on that graph (same INI and epsilon as the baseline)
# C = our final cut, refinement started from B's labels
# D = KaHyPar on the full graph (results_hpc_k2.csv)
# Seed 0 also reloads our own initial labels; the final cut must match A-run's cut.
#
# CSV header:
# matrix,seed,coarsest_n,A_init_cut,our_final,B_kahypar,B_metric,B_imb,
# C_final_from_B,C_init_cut,D_kahypar_full,roundtrip_cut,roundtrip_ok,
# ms_A,ms_B,ms_C
#
#SBATCH --job-name=oracle-coarse
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=/home/elia.gatti/dist-patoh/test/logs/oracle-coarse-%j.out
#SBATCH --error=/home/elia.gatti/dist-patoh/test/logs/oracle-coarse-%j.err

set -u
module purge
module load CUDA/12.5.0
export LD_LIBRARY_PATH="/opt/shares/easybuild/software/GCCcore/13.3.0/lib64:/opt/shares/easybuild/software/Python/3.12.3-GCCcore-13.3.0/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=32

ROOT=/home/elia.gatti/dist-patoh
BIN=$ROOT/test/build-scale-cuda/eval_pipeline
PY=$ROOT/test/venv_baselines/bin/python
MAT=$ROOT/test/third_party/matrices
REF=$ROOT/test/results_full_comparison/results_hpc_k2.csv
OUTDIR=$ROOT/test/results_oracle
PIPE=$OUTDIR/pipeline_rows.csv
OUT=$OUTDIR/oracle_abcd.csv
mkdir -p "$ROOT/test/logs" "$OUTDIR"

echo "host $(hostname) cpus ${SLURM_CPUS_ON_NODE:-?} gpus ${CUDA_VISIBLE_DEVICES:-unset} job ${SLURM_JOB_ID:-local}"
echo "matrix,k,seed,mode,cut,imbalance,coarsest_n,target,init_cut,init_n,ms_total,ms_coarsen,ms_contract,ms_init,ms_refine,refine_bytes,owned_gpus,owned_mismatches,ms_sketch,ms_lsh,ms_netmatch,ms_force_shrink,ms_dup_contract,nverts,nnets,resident_gpus,resident_mismatches,resident_round_bytes" > "$PIPE"
echo "matrix,seed,coarsest_n,A_init_cut,our_final,B_kahypar,B_metric,B_imb,C_final_from_B,C_init_cut,D_kahypar_full,roundtrip_cut,roundtrip_ok,ms_A,ms_B,ms_C" > "$OUT"

d_of() {
  awk -F, -v m="$1" 'NR>1 && $1==m {print $4; exit}' "$REF"
}

field() {
  # $1 row, $2 1-based column
  echo "$1" | awk -F, -v c="$2" '{print $c}'
}

# Small graphs first so a long KaHyPar run cannot hide their rows.
MATRICES=(cant consph shipsec1 torso1 webbase-1M web-Google)
for m in "${MATRICES[@]}"; do
  D=$(d_of "$m")
  if [[ -z "$D" ]]; then D=-1; fi
  f="$MAT/$m.mtx"
  for seed in 0 1 2; do
    work="$OUTDIR/${m}_s${seed}"
    mkdir -p "$work"
    hgr="$work/coarsest.hgr"
    initp="$work/our.init"
    kpart="$work/kahypar.part"
    echo "=== $m seed $seed A $(date +%H:%M:%S)"
    rowA=""
    if [[ ! -f "$f" ]]; then
      echo "$m,$seed,0,-1,-1,-1,-1,0,-1,-1,$D,,missing,0,0,0" >> "$OUT"
      continue
    fi
    if ! rowA=$(timeout 3600 env DIST_PATOH_DUMP_COARSEST="$hgr" DIST_PATOH_DUMP_INIT="$initp" \
        "$BIN" --mtx "$f" --k 2 --seed "$seed" --mode classic --csv "$PIPE"); then
      echo "$m,$seed,0,-1,-1,-1,-1,0,-1,-1,$D,,A-fail,0,0,0" >> "$OUT"
      echo "A failed $m seed $seed" >&2
      continue
    fi
    echo "$rowA"
    coarsest=$(field "$rowA" 7)
    A=$(field "$rowA" 9)
    our_final=$(field "$rowA" 5)
    msA=$(field "$rowA" 11)

    echo "=== $m seed $seed B $(date +%H:%M:%S)"
    blog="$work/kahypar.log"
    B=-1
    Bmetric=-1
    Bimb=0
    msB=0
    if timeout 7200 "$PY" "$ROOT/test/scripts/oracle_coarsest.py" \
        --hgr "$hgr" --part "$kpart" --k 2 --eps 0.05 --seed 42 > "$blog" 2>"$work/kahypar.err"; then
      line=$(grep '^kahypar:' "$blog" | tail -n 1)
      B=$(echo "$line" | sed -n 's/.*cut=\([-0-9]*\).*/\1/p')
      Bmetric=$(echo "$line" | sed -n 's/.*metric=\([-0-9]*\).*/\1/p')
      Bimb=$(echo "$line" | sed -n 's/.*imb=\([0-9.]*\).*/\1/p')
      msB=$(echo "$line" | sed -n 's/.*ms=\([0-9.]*\).*/\1/p')
    else
      echo "B failed $m seed $seed" >&2
      B=-1
    fi

    echo "=== $m seed $seed C $(date +%H:%M:%S)"
    rowC=""
    C=-1
    Cinit=-1
    msC=0
    if [[ "$B" != "-1" && -f "$kpart" ]]; then
      if rowC=$(timeout 3600 env DIST_PATOH_INIT_PART="$kpart" \
          "$BIN" --mtx "$f" --k 2 --seed "$seed" --mode classic --csv "$PIPE"); then
        echo "$rowC"
        C=$(field "$rowC" 5)
        Cinit=$(field "$rowC" 9)
        msC=$(field "$rowC" 11)
      else
        echo "C failed $m seed $seed" >&2
      fi
    fi

    rt_cut=""
    rt_ok=""
    if [[ "$seed" == "0" && -f "$initp" ]]; then
      echo "=== $m seed 0 round-trip $(date +%H:%M:%S)"
      rowR=""
      if rowR=$(timeout 3600 env DIST_PATOH_INIT_PART="$initp" \
          "$BIN" --mtx "$f" --k 2 --seed 0 --mode classic); then
        rt_cut=$(field "$rowR" 5)
        if [[ "$rt_cut" == "$our_final" ]]; then rt_ok=yes; else rt_ok=NO; fi
        echo "roundtrip $rt_cut vs $our_final $rt_ok"
      else
        rt_ok=fail
      fi
    fi
    echo "$m,$seed,$coarsest,$A,$our_final,$B,$Bmetric,$Bimb,$C,$Cinit,$D,$rt_cut,$rt_ok,$msA,$msB,$msC" >> "$OUT"
  done
done

echo "=== decision $(date +%H:%M:%S)"
"$PY" "$ROOT/test/scripts/summarize_oracle.py" --csv "$OUT" || true
echo "done $(date +%H:%M:%S)"

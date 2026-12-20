#!/usr/bin/env bash
# Clean launcher for the pure-GPU multi-GPU partitioner (eval_gpu).
#
# Usage:
#   scripts/run_gpu.sh -n 4 /path/to/graph.mtx --k 2 [--eps 0.05 --seed 1 --prof 1]
#   scripts/run_gpu.sh -n 4 --rmat 23 --avg 80 --k 2
#   scripts/run_gpu.sh -n 4 --test
#   scripts/run_gpu.sh -n 4 --determinism
#   scripts/run_gpu.sh --ctest
#
# Environment overrides:
#   BIN=...               Path to eval_gpu (default: auto-detected under build/)
#   MPIEXEC=...           Path to mpiexec/mpirun (default: NVHPC HPC-X -> OpenMPI -> PATH)
#   NCCL_IB_DISABLE=0     Enable InfiniBand/RoCE for multi-node runs (default: 1)
#   NCCL_NET_GDR_DISABLE=0 Enable GPUDirect RDMA for multi-node runs (default: 1)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

find_mpiexec() {
  if [[ -n "${MPIEXEC:-}" ]]; then
    echo "$MPIEXEC"
    return
  fi
  for cand in \
    /opt/nvidia/hpc_sdk/Linux_x86_64/26.1/comm_libs/13.1/hpcx/hpcx-2.25.1/ompi/bin/mpiexec \
    /opt/shares/easybuild/software/OpenMPI/4.1.5-GCC-12.3.0/bin/mpirun; do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
  command -v mpiexec || command -v mpirun || {
    echo "error: mpiexec/mpirun not found (set MPIEXEC=...)" >&2
    exit 1
  }
}

find_bin() {
  if [[ -n "${BIN:-}" ]]; then
    echo "$BIN"
    return
  fi
  for cand in "$ROOT/build/eval_gpu" "$ROOT/build/cluster-cuda/eval_gpu"; do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
  echo "error: eval_gpu binary not found under build/ (build with USE_CUDA=ON or set BIN=...)" >&2
  exit 1
}

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_NET_GDR_DISABLE="${NCCL_NET_GDR_DISABLE:-1}"

NP=1
RUN_CTEST=0
RUN_TEST=0
HAS_WORKLOAD=0
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|-np|--np)
      if [[ $# -lt 2 ]]; then
        echo "error: $1 requires an integer rank count" >&2
        exit 2
      fi
      NP="$2"
      shift 2
      ;;
    --ctest)
      RUN_CTEST=1
      shift
      ;;
    --test|--self-check)
      RUN_TEST=1
      shift
      ;;
    --determinism)
      RUN_TEST=1
      ARGS+=(--determinism)
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --mtx|--rmat)
      if [[ $# -lt 2 ]]; then
        echo "error: $1 requires an argument" >&2
        exit 2
      fi
      HAS_WORKLOAD=1
      ARGS+=("$1" "$2")
      shift 2
      ;;
    *.mtx)
      HAS_WORKLOAD=1
      ARGS+=(--mtx "$1")
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$RUN_TEST" -eq 1 && "$HAS_WORKLOAD" -eq 1 ]]; then
  echo "error: --test cannot be combined with --mtx or --rmat" >&2
  exit 2
fi

if [[ "$RUN_CTEST" -eq 1 ]]; then
  BDIR="${BUILD_DIR:-$ROOT/build}"
  [[ -d "$BDIR" ]] || BDIR="$ROOT/build/cluster-cuda"
  exec ctest --test-dir "$BDIR" --output-on-failure "${ARGS[@]}"
fi

MPI="$(find_mpiexec)"
EVAL_BIN="$(find_bin)"

MPI_FLAGS=()
if [[ "$MPI" == *openmpi* || "$MPI" == *ompi* || "$MPI" == *hpcx* ]]; then
  MPI_FLAGS=(--oversubscribe --bind-to none)
fi

if [[ "$RUN_TEST" -eq 1 ]]; then
  TEST_BIN="$(dirname "$EVAL_BIN")/test_gpu"
  if [[ ! -x "$TEST_BIN" ]]; then
    echo "error: test_gpu binary not found next to $EVAL_BIN" >&2
    exit 1
  fi
  exec "$MPI" "${MPI_FLAGS[@]}" -np "$NP" "$TEST_BIN" "${ARGS[@]}"
fi

exec "$MPI" "${MPI_FLAGS[@]}" -np "$NP" "$EVAL_BIN" "${ARGS[@]}"

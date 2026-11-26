#!/usr/bin/env bash
# Build every component needed by the partitioning baseline suite.
#
# Usage:
#   ./scripts/baselines/setup_baselines.sh [--with-zoltan] [--with-parkway] [--with-python]
#                                          [--with-metis] [--no-build] [--zoltan-root DIR]
#
# On a cluster, load the MPI and (for Parkway) Boost modules first, e.g.
#   module load openmpi gcc boost python
#   export BOOST_ROOT=$BOOST_DIR
#
# The script is idempotent: existing checkouts are updated in place and
# already-built binaries are reused.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THIRD="$ROOT/third_party"
BUILD="$ROOT/build"

WITH_ZOLTAN=1
WITH_PARKWAY=1
WITH_PYTHON=1
WITH_METIS=1
DO_BUILD=1
ZOLTAN_ROOT="${ZOLTAN_ROOT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-zoltan) WITH_ZOLTAN=1 ;;
    --without-zoltan) WITH_ZOLTAN=0 ;;
    --with-parkway) WITH_PARKWAY=1 ;;
    --without-parkway) WITH_PARKWAY=0 ;;
    --with-python) WITH_PYTHON=1 ;;
    --without-python) WITH_PYTHON=0 ;;
    --with-metis) WITH_METIS=1 ;;
    --without-metis) WITH_METIS=0 ;;
    --no-build) DO_BUILD=0 ;;
    --zoltan-root) ZOLTAN_ROOT="$2"; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: '$1' not found. Load the corresponding module first." >&2
    exit 1
  }
}

echo "== checking toolchain"
need cmake
need mpicc
need mpicxx
need mpirun
# EasyBuild binutils 2.40 `as` raises SIGILL on these Xeon Silver 4214 nodes.
# The system assembler is fine; gcc still finds it first on PATH.
if ! printf '.text\n' | as -o /tmp/as_probe.o >/dev/null 2>&1; then
  as_wrap="$(mktemp -d)"
  ln -sf /usr/bin/as "$as_wrap/as"
  export PATH="$as_wrap:$PATH"
  echo "   module assembler failed; using $(command -v as)"
fi
rm -f /tmp/as_probe.o
cmake --version | head -1
mpirun --version | head -1

# ---------------------------------------------------------------------------
# Zoltan
# ---------------------------------------------------------------------------
if [[ "$WITH_ZOLTAN" == 1 && -z "$ZOLTAN_ROOT" ]]; then
  if [[ -f "$THIRD/zoltan/build/install/lib/libzoltan.a" || \
        -f "$THIRD/zoltan/build/install/lib64/libzoltan.a" ]]; then
    ZOLTAN_ROOT="$THIRD/zoltan/build/install"
  else
    echo "== cloning Zoltan"
    if [[ ! -d "$THIRD/zoltan/.git" ]]; then
      git clone --depth 1 https://github.com/sandialabs/Zoltan.git "$THIRD/zoltan"
    fi
    echo "== configuring Zoltan (autotools, out of source)"
    (
      cd "$THIRD/zoltan"
      # Current Zoltan rejects ./configure in the source tree.
      rm -rf build
      mkdir -p build
      cd build
      ../configure --prefix="$PWD/install" \
        CC=mpicc CXX=mpicxx --enable-mpi
      make -j"${JOBS:-8}"
      make install
    )
    ZOLTAN_ROOT="$THIRD/zoltan/build/install"
  fi
  echo "   ZOLTAN_ROOT=$ZOLTAN_ROOT"
fi

# ---------------------------------------------------------------------------
# Parkway
#
# The last pre-dynamic_array-refactor commit (1c73375) is the one that still
# has consistent assign/reserve semantics.  Newer commits silently reinterpret
# those calls and produce degenerate partitions.
# ---------------------------------------------------------------------------
if [[ "$WITH_PARKWAY" == 1 ]]; then
  # Parkway needs Boost headers (log, thread, program_options, system) and
  # the corresponding shared libraries.
  BOOST_HDR="${BOOST_INCLUDEDIR:-${BOOST_ROOT:+$BOOST_ROOT/include}}"
  if [[ -n "$BOOST_HDR" && ! -f "$BOOST_HDR/boost/version.hpp" ]]; then
    echo "error: Boost headers not found under $BOOST_HDR" >&2
    echo "       load the Boost module or set BOOST_ROOT/BOOST_INCLUDEDIR" >&2
    exit 1
  fi
  if [[ -z "$BOOST_HDR" && ! -f /usr/include/boost/version.hpp && \
        ! -f /usr/local/include/boost/version.hpp ]]; then
    echo "error: Boost headers not found in /usr/include or /usr/local/include." >&2
    echo "       Load the Boost module (module load boost) or set BOOST_ROOT." >&2
    exit 1
  fi

  if [[ ! -d "$THIRD/parkway/.git" ]]; then
    echo "== cloning Parkway"
    git clone https://github.com/parkway-partitioner/parkway "$THIRD/parkway"
  fi
  (
    cd "$THIRD/parkway"
    git fetch --all --tags >/dev/null 2>&1 || true
    git checkout -q -f 1c73375
    # The driver passes a 29-entry options array to k_way_partition, but the
    # library declares a 26-entry scratch array and writes past it.  This is
    # why the stock build reports garbage refinement options and crashes.
    sed -i 's/int init_options\[26\];/int init_options[29];/' src/parkway.cpp
    echo "== building Parkway"
    rm -rf build
    ./configure \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      ${BOOST_ROOT:+-DBOOST_ROOT="$BOOST_ROOT"} \
      ${BOOST_INCLUDEDIR:+-DBOOST_INCLUDEDIR="$BOOST_INCLUDEDIR"} \
      ${BOOST_LIBRARYDIR:+-DBOOST_LIBRARYDIR="$BOOST_LIBRARYDIR"}
    cmake --build build -j"${JOBS:-8}"
  )
  if [[ ! -x "$THIRD/parkway/bin/parkway_driver" ]]; then
    echo "error: Parkway build did not produce bin/parkway_driver" >&2
    exit 1
  fi
  echo "   PARKWAY_DIR=$THIRD/parkway"
fi

# ---------------------------------------------------------------------------
# METIS (gpmetis baseline)
# ---------------------------------------------------------------------------
if [[ "$WITH_METIS" == 1 ]]; then
  if [[ ! -x "$THIRD/metis/build-local/programs/gpmetis" && \
        ! -x "$THIRD/metis/build-local/bin/gpmetis" ]]; then
    echo "== building METIS"
    bash "$ROOT/scripts/baselines/fetch_metis.sh"
  else
    echo "== METIS already built"
  fi
fi

# ---------------------------------------------------------------------------
# Python baseline packages
# ---------------------------------------------------------------------------
if [[ "$WITH_PYTHON" == 1 ]]; then
  VENV="${BASELINE_VENV:-$ROOT/venv_baselines}"
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "== creating Python venv at $VENV"
    python3 -m venv "$VENV"
  fi
  echo "== installing Python baseline packages"
  "$VENV/bin/python" -m pip install --upgrade pip >/dev/null
  "$VENV/bin/python" -m pip install -r "$ROOT/scripts/baselines/requirements-baselines.txt"
  echo "   BASELINE_PYTHON=$VENV/bin/python"
fi

# ---------------------------------------------------------------------------
# C++ utilities: score_part, zoltan_part, bench_dist_patoh
# ---------------------------------------------------------------------------
if [[ "$DO_BUILD" == 1 ]]; then
  echo "== configuring $BUILD"
  CMAKE_ARGS=(
    -S "$ROOT" -B "$BUILD"
    -DCMAKE_BUILD_TYPE=Release
  )
  if [[ "$WITH_ZOLTAN" == 1 && -n "$ZOLTAN_ROOT" ]]; then
    CMAKE_ARGS+=(-DUSE_ZOLTAN=ON -DZOLTAN_ROOT="$ZOLTAN_ROOT")
  fi
  cmake "${CMAKE_ARGS[@]}"
  TARGETS=(score_part bench_dist_patoh)
  if [[ "$WITH_ZOLTAN" == 1 && -n "$ZOLTAN_ROOT" ]]; then
    TARGETS+=(zoltan_part)
  fi
  cmake --build "$BUILD" -j"${JOBS:-8}" --target "${TARGETS[@]}"
fi

echo
echo "== done"
echo "Add the following to your environment (or a module file):"
[[ -n "$ZOLTAN_ROOT" ]] && echo "  export ZOLTAN_ROOT=$ZOLTAN_ROOT"
[[ "$WITH_PARKWAY" == 1 ]] && echo "  export PARKWAY_DIR=$THIRD/parkway"
[[ "$WITH_PYTHON" == 1 ]] && echo "  export BASELINE_PYTHON=$ROOT/venv_baselines/bin/python"
if [[ "$WITH_METIS" == 1 ]]; then
  if [[ -x "$THIRD/metis/build-local/bin/gpmetis" ]]; then
    echo "  export GPMETIS=$THIRD/metis/build-local/bin/gpmetis"
  else
    echo "  export GPMETIS=$THIRD/metis/build-local/programs/gpmetis"
  fi
fi
echo "  export MATRIX_DIRS=$THIRD/matrices:$ROOT/reorder/datasets"
echo
echo "Then run:"
echo "  \$BASELINE_PYTHON $ROOT/scripts/baselines/run_full_comparison.py --k 2"

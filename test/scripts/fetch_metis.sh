#!/bin/bash
# Build METIS locally into third_party/metis and print the cmake flag to use it.
# Usage: bash scripts/fetch_metis.sh
set -e
ROOT="$(dirname "$0")/../third_party"
mkdir -p "$ROOT"
cd "$ROOT"
if [ ! -d metis ]; then
  git clone https://github.com/KarypisLab/METIS.git metis
fi
cd metis
git submodule update --init --recursive
make config prefix="$PWD/build-local" 2>/dev/null || make config
make -j"$(nproc)"
make install || true
echo "---"
echo "Rebuild with: cmake -B build -DUSE_METIS=ON -DCMAKE_PREFIX_PATH=$ROOT/metis/build-local -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"

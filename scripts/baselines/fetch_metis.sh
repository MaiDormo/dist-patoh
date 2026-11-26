#!/bin/bash
# Build METIS locally into third_party/metis and print the cmake flag to use it.
# Usage: bash scripts/baselines/fetch_metis.sh
set -e
ROOT="$(dirname "$0")/../../third_party"
mkdir -p "$ROOT"
cd "$ROOT"
if [ ! -d metis ]; then
  git clone https://github.com/KarypisLab/METIS.git metis
fi
cd metis
git submodule update --init --recursive || true
if [ ! -f GKlib/include/GKlib.h ]; then
  rm -rf GKlib
  git clone --depth 1 https://github.com/KarypisLab/GKlib.git GKlib
fi
# Build GKlib first. METIS links -lGKlib and does not compile it itself.
# Use the system compiler: EasyBuild binutils `as` SIGILLs on these nodes.
(
  cd GKlib
  make config cc=/usr/bin/gcc prefix="$PWD/install"
  make -j"$(nproc)"
  make install
)
make config cc=/usr/bin/gcc prefix="$PWD/build-local" gklib_path="$PWD/GKlib/install"
make -j"$(nproc)"
make install || true
echo "---"
echo "Rebuild with: cmake -B build -DUSE_METIS=ON -DCMAKE_PREFIX_PATH=$ROOT/metis/build-local -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"

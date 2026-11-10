#!/usr/bin/env bash
set -u
echo "rank=${OMPI_COMM_WORLD_RANK:-unset} size=${OMPI_COMM_WORLD_SIZE:-unset} host=$(hostname)"
exec "$1" --mtx "$2" --k 2 --eps 0.05 --seed 0 --mode phg --refiner fm+flow --coarsen-frac 0

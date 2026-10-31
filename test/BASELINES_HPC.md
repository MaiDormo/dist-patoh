# Running the full baseline suite on an HPC cluster

This directory contains a self-contained harness for comparing
**Dist-GPU-PaToH** against the external partitioners:

| Tool | Kind | Runner |
| :--- | :--- | :--- |
| PaToH | serial | `run_full_comparison.py` |
| KaHyPar | serial | `run_kahypar_baseline.py` |
| Mt-KaHyPar | shared-memory parallel | `run_kahypar_baseline.py` |
| METIS | serial | `run_full_comparison.py` |
| **Zoltan PHG** | distributed MPI | `run_zoltan_baseline.py` |
| **Parkway** | distributed MPI | `run_parkway_baseline.py` |
| Dist-GPU-PaToH v1/v2/v3 | GPU-emulated profiles | `run_full_comparison.py` |

Every partitioner is scored by the **same** `score_part` binary on the same
symmetrized column-net hypergraph, so the connectivity numbers are directly
comparable.  Runtime is stored in the CSV but is not part of the quality
comparison.

## 1. Quick start

```bash
# This cluster has no modules named openmpi/gcc/boost/python.
# Python/3.12.3-GCCcore-13.3.0 conflicts with GCCcore/12.3.0, so build the
# venv with that Python module in a separate shell, then compile with:
module load GCC/12.3.0 OpenMPI/4.1.5-GCC-12.3.0 Boost/1.82.0-GCC-12.3.0
export BOOST_ROOT="$EBROOTBOOST"
export CC=mpicc CXX=mpicxx

# Build score_part, zoltan_part, bench_dist_patoh, Zoltan, Parkway, METIS,
# and the Python venv.
./test/setup_baselines.sh

# Optional: make the paths explicit (the setup script prints these).
export ZOLTAN_ROOT=$PWD/test/third_party/zoltan/build/install
export PARKWAY_DIR=$PWD/test/third_party/parkway
export BASELINE_PYTHON=$PWD/test/venv_baselines/bin/python
# reorder is checked out beside this repo, not inside it.
export MATRIX_DIRS=$PWD/test/third_party/matrices:$HOME/reorder/datasets

# Run everything at k=2.
$BASELINE_PYTHON test/scripts/run_full_comparison.py --k 2
```

Results land in `test/results_full_comparison/results_baselines_vs_dist_patoh.csv`.
The file is flushed after every matrix, so an interrupted batch keeps its
progress.

## 2. Matrices

The harness looks for `<name>.mtx` or `<name>/<name>.mtx` in each directory of
`MATRIX_DIRS` (colon-separated).  The default list is the 16 instances used in
the thesis.  If a matrix is missing, that row is skipped with a message.

`test/scripts/fetch_matrices.py` downloads a small subset.  For the full list,
download the matrices from [sparse.tamu.edu](https://sparse.tamu.edu/) and put
them in `test/third_party/matrices/`.  You can also restrict a run:

```bash
$BASELINE_PYTHON test/scripts/run_full_comparison.py \
    --k 2 --only bcsstk13,cant,consph,torso1
```

## 3. Distributed runs

Zoltan and Parkway are launched with `mpirun`; the rank count is controlled by
environment variables (default 4, matching the thesis):

```bash
export ZOLTAN_NP=8
export PARKWAY_NP=8
```

On a cluster use one rank per core (or per socket, depending on the queue) and
launch the script from a batch job, not from the login node.  Example SLURM
job:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=dist-patoh-baselines
#SBATCH --account=vella.edu
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --time=12:00:00

# Without a GPU the submit plugin allows at most 8 CPUs.
# The working script is test/scripts/slurm_baselines_example.sh.
module load GCC/12.3.0 OpenMPI/4.1.5-GCC-12.3.0 Boost/1.82.0-GCC-12.3.0
export ZOLTAN_NP=4
export PARKWAY_NP=4
export BASELINE_PYTHON=$PWD/test/venv_baselines/bin/python

$BASELINE_PYTHON test/scripts/run_full_comparison.py \
  --k 2 --timeout 7200 \
  --out test/results_full_comparison/results_hpc_k2.csv
```

`--timeout` is a per-tool wall-clock limit in seconds.  A timed-out tool is
recorded as `-1` instead of blocking the whole batch.

### Important: Parkway version

Parkway is pinned to commit `1c73375` (the last commit before the
`dynamic_array` refactor).  Newer `master` reinterpreted `assign`/`reserve`
and produces all-zero partitions.  The setup script checks out the pinned
commit and applies the one required fix (a 26-vs-29-element options array that
otherwise corrupts the stack).  Do not replace this checkout with `master`
without re-validating the partitions.

### Parkway coverage

Parkway's parallel coarsener does not finish within a reasonable time on the
three largest, highest-degree graphs (`web-Google`, `webbase-1M`,
`com-youtube`) and on `torso1`; on `com-youtube` it can also exceed memory.
Those cells are recorded as `-1` after the timeout.  This is a property of the
2004 Parkway implementation, not of the harness.  Zoltan, KaHyPar,
Mt-KaHyPar, PaToH and METIS cover all instances.

## 4. Individual tools

Each runner also works on a single matrix, which is handy for debugging:

```bash
$BASELINE_PYTHON test/scripts/run_zoltan_baseline.py \
    --mtx test/third_party/matrices/cant.mtx --k 2 --part /tmp/cant.zoltan.part

$BASELINE_PYTHON test/scripts/run_parkway_baseline.py \
    --mtx test/third_party/matrices/cant.mtx --k 2 --part /tmp/cant.parkway.part

$BASELINE_PYTHON test/scripts/run_kahypar_baseline.py \
    --mtx test/third_party/matrices/cant.mtx --k 2 --tools mtkahypar \
    --part /tmp/cant.mtk.part
```

To refresh one column of an existing CSV without re-running everything:

```bash
$BASELINE_PYTHON test/scripts/run_zoltan_baseline.py \
    --csv test/results_full_comparison/results_baselines_vs_dist_patoh.csv \
    --out test/results_full_comparison/results_baselines_vs_dist_patoh.csv \
    --k 2 --only cant,consph,torso1
```

## 5. Multi-way runs

`run_full_comparison.py` accepts `--k`; for `k != 2` it writes
`results_kway_k<k>.csv` by default:

```bash
for k in 4 8; do
  $BASELINE_PYTHON test/scripts/run_full_comparison.py --k $k \
    --out test/results_full_comparison/results_kway_k$k.csv
done
```

## 6. Plots and reports

The plotting/report scripts read the CSV and omit runtime by default:

```bash
$BASELINE_PYTHON test/scripts/plot_full_comparison.py
$BASELINE_PYTHON test/scripts/plot_kway_graphics.py
$BASELINE_PYTHON test/scripts/make_baseline_reports.py
```

Figures and Markdown reports are written next to the CSV in
`test/results_full_comparison/`.

## 7. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `score_part not found` | `cmake -S test -B test/build && cmake --build test/build --target score_part` |
| `zoltan_part not found` | Re-run setup with `USE_ZOLTAN=ON`; check `ZOLTAN_ROOT` points at the install prefix containing `include/zoltan.h` and `lib/libzoltan.a`. |
| `Parkway is not built` | Load Boost, then re-run `./test/setup_baselines.sh --with-parkway`. |
| `Boost ... not found` | `module load boost` or set `BOOST_ROOT`; the CMake configure line in `setup_baselines.sh` forwards it. |
| KaHyPar/Mt-KaHyPar import error | Use the venv: `$BASELINE_PYTHON script.py`, or `pip install kahypar mtkahypar`. |
| MPI refuses to run as root | Use a normal user, or add `--allow-run-as-root` to `mpirun` in the runner. |
| Parkway returns all zeros | You are on Parkway `master`; check out `1c73375` and re-apply the `init_options[29]` fix. |
| PaToH column is empty | PaToH's `patoh_perm` driver is not part of this repo. Build it or set `PATOH_PERM` to its path; otherwise the column stays empty. |
| METIS column is empty | Run `bash test/scripts/fetch_metis.sh` or set `GPMETIS` to the `gpmetis` binary. |

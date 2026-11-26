"""Shared path configuration for the partitioner baseline suite.

Everything is resolved relative to the repository root (``scripts/baselines`` -> root) or from the
environment, so the same scripts work locally and on the HPC cluster.

Environment overrides
---------------------
``SCORE_PART``        path to the ``score_part`` binary
``ZOLTAN_PART``       path to the ``zoltan_part`` binary
``BENCH_DIST_PATOH``  path to the ``bench_dist_patoh`` binary
``PATOH_PERM``        path to the ``patoh_perm`` executable
``GPMETIS``           path to ``gpmetis``
``PARKWAY_DIR``       Parkway source/build tree (contains ``bin/``)
``KAHYPAR_CONFIG``    KaHyPar ``.ini`` configuration
``MATRIX_DIRS``       colon-separated list of directories to search
``BASELINE_MATRICES`` comma-separated matrix names (default: the 16 below)
"""

import os
import signal
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTDIR = REPO_ROOT


def _env(name, default):
    value = os.environ.get(name)
    return value if value else default


def _default_bin(name):
    for d in ("build", "build/local-mpi", "build-local-mpi"):
        p = os.path.join(REPO_ROOT, d, name)
        if os.path.exists(p):
            return p
    return os.path.join(REPO_ROOT, "build", name)


SCORE = _env("SCORE_PART", _default_bin("score_part"))
ZOLTAN_PART = _env("ZOLTAN_PART", _default_bin("zoltan_part"))
BENCH_DIST_PATOH = _env("BENCH_DIST_PATOH", _default_bin("bench_dist_patoh"))
PATOH_PERM = _env(
    "PATOH_PERM",
    os.path.join(REPO_ROOT, "reorder", "include", "external",
                 "Reordering-for-blocks", "MtxPerm", "SPARSEBASE", "build",
                 "patoh_perm"))
_GPMETIS_BIN = os.path.join(REPO_ROOT, "third_party", "metis", "build-local",
                              "bin", "gpmetis")
_GPMETIS_PROG = os.path.join(REPO_ROOT, "third_party", "metis", "build-local",
                             "programs", "gpmetis")
GPMETIS = _env("GPMETIS", _GPMETIS_BIN if os.path.exists(_GPMETIS_BIN)
               else _GPMETIS_PROG)
PARKWAY_DIR = _env("PARKWAY_DIR", os.path.join(REPO_ROOT, "third_party",
                                               "parkway"))
PARKWAY_BIN = os.path.join(PARKWAY_DIR, "bin")
PARKWAY_DRIVER = os.path.join(PARKWAY_BIN, "parkway_driver")
PARKWAY_CONVERTER = os.path.join(PARKWAY_BIN, "parkway_hypergraph_converter")
KAHYPAR_CONFIG = _env(
    "KAHYPAR_CONFIG",
    os.path.join(REPO_ROOT, "third_party", "kahypar_config",
                 "km1_kKaHyPar_sea20.ini"))

# Directories are searched in order for <name>.mtx and <name>/<name>.mtx.
# reorder lives next to this repo on the cluster, not inside it.
_PARENT_REORDER = os.path.join(os.path.dirname(REPO_ROOT), "reorder", "datasets")
MATRIX_DIRS = _env(
    "MATRIX_DIRS",
    os.pathsep.join([
        os.path.join(REPO_ROOT, "third_party", "matrices"),
        os.path.join(REPO_ROOT, "reorder", "datasets"),
        _PARENT_REORDER,
    ])).split(os.pathsep)

MATRIX_NAMES = [
    "bcsstk13", "bcsstk15", "bcsstk16", "bcsstk17", "bcsstk25",
    "bcspwr10", "sherman5", "psmigr_1", "cant", "consph", "torso1",
    "bcsstk30", "shipsec1", "web-Google", "webbase-1M", "com-youtube",
]

_override = os.environ.get("BASELINE_MATRICES")
if _override:
    MATRIX_NAMES = [m.strip() for m in _override.split(",") if m.strip()]


def matrix_path(name):
    """Return the path to ``name.mtx`` or ``None`` if it cannot be found."""
    for directory in MATRIX_DIRS:
        candidate = os.path.join(directory, f"{name}.mtx")
        if os.path.exists(candidate):
            return candidate
        candidate = os.path.join(directory, name, f"{name}.mtx")
        if os.path.exists(candidate):
            return candidate
    return None


def matrix_paths():
    """Ordered ``name -> path`` mapping, skipping matrices that are absent."""
    return {name: matrix_path(name) for name in MATRIX_NAMES
            if matrix_path(name) is not None}


def require(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} not found at {path}. Build it first or set the "
            f"corresponding environment variable (see baseline_config.py).")
    return path


def run_command(cmd, timeout, cwd=None, env=None):
    """Run ``cmd`` in its own process group and kill the whole group on timeout.

    ``subprocess.run(timeout=...)`` only kills the direct child.  With MPI the
    direct child is ``mpirun``/``prterun``; its ranks are grandchildren and
    would keep running (and burning cores) after the timeout.  Starting a new
    session and signalling the process group avoids those orphans.
    """
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        return -1, out, err, True

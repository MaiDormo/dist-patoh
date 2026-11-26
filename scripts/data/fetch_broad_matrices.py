#!/usr/bin/env python3
"""Fetch the phase-C broader SuiteSparse set and join k=2 reference cuts.

The 15 graphs are families missing from the FEM-heavy yardstick: circuits,
road networks, social and co-authorship graphs, additional web graphs, and
optimization or economics matrices. Each one is square, mid-sized (well under
the 916k-vertex web-Google run), and absent from the current set.

Download path is ssget (``/tmp/ssget/ssget`` or ``PATH``), which extracts to
``~/.config/ssget/MM/<group>/<name>/<name>.mtx``. ``ssget -d`` is tried first.
As of Nov 2026 the SuiteSparse file host answers that request with HTTP 403,
so a non-index body is replaced with the University of Florida copy of
``ssstats.csv`` (same ids). A non-gzip archive from ssget is likewise replaced
from ``https://www.cise.ufl.edu/research/sparse/MM/<group>/<name>.tar.gz``
and then extracted with ssget.

Usage:
  fetch_broad_matrices.py [--dest third_party/matrices]
  fetch_broad_matrices.py --join --raw RAW.csv --out reference_k2_broad.csv
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
TESTDIR = os.path.dirname(os.path.dirname(SCRIPTDIR))

# id, group, name, family. Ids match ssstats.csv (and the live collection).
CANDIDATES = [
    (373, "Bomhof", "circuit_4", "circuit"),
    (544, "Hamm", "scircuit", "circuit"),
    (1418, "Sandia", "ASIC_320ks", "circuit"),
    (2515, "DIMACS10", "luxembourg_osm", "road"),
    (2332, "Gleich", "usroads-48", "road"),
    (2333, "Gleich", "usroads", "road"),
    (2284, "SNAP", "soc-Epinions1", "social"),
    (2461, "DIMACS10", "coAuthorsCiteseer", "co-authorship"),
    (2462, "DIMACS10", "coAuthorsDBLP", "co-authorship"),
    (2303, "SNAP", "web-Stanford", "web"),
    (2302, "SNAP", "web-NotreDame", "web"),
    (566, "Hollinger", "g7jac200", "economics"),
    (752, "Mulvey", "finan512", "economics"),
    (2376, "Williams", "mac_econ_fwd500", "economics"),
    (1301, "GHS_indef", "cont-300", "optimization"),
]

UF_INDEX = "https://www.cise.ufl.edu/research/sparse/files/ssstats.csv"
UF_MM = "https://www.cise.ufl.edu/research/sparse/MM"

ALREADY = {
    "bcspwr10", "sherman5", "bcsstk13", "bcsstk15", "bcsstk16", "bcsstk17",
    "bcsstk25", "bcsstk30", "cant", "consph", "shipsec1", "torso1",
    "psmigr_1", "webbase-1M", "web-Google", "delaunay_n23",
    "soc-LiveJournal1", "com-youtube",
}

NOTES_HEADER = (
    "matrix family suitesparse_kind rows cols nnz_header bytes group id"
)


def ssget_bin():
    found = shutil.which("ssget")
    if found:
        return found
    fallback = "/tmp/ssget/ssget"
    if os.path.exists(fallback):
        return fallback
    sys.exit("ssget not found on PATH or at /tmp/ssget/ssget")


def archive_root():
    return os.path.expanduser("~/.config/ssget")


def index_path():
    return os.path.join(archive_root(), "ssstats.csv")


def index_is_real(path):
    try:
        with open(path) as f:
            first = f.readline().strip()
    except OSError:
        return False
    return first.isdigit()


def ensure_index(ssget):
    os.makedirs(archive_root(), exist_ok=True)
    print("== ssget -d")
    subprocess.run([ssget, "-d"], check=False)
    path = index_path()
    if index_is_real(path):
        with open(path) as f:
            n = f.readline().strip()
            date = f.readline().strip()
        print(f"  index ok: {n} matrices, {date}")
        return
    print("  ssget -d did not write an index (file host returned a non-index body).")
    print(f"  installing {UF_INDEX}")
    tmp = path + ".download"
    subprocess.run(["curl", "-fsSL", "-o", tmp, UF_INDEX], check=True)
    if not index_is_real(tmp):
        sys.exit("UF ssstats.csv is not a usable index")
    os.replace(tmp, path)
    with open(path) as f:
        n = f.readline().strip()
        date = f.readline().strip()
    print(f"  index installed: {n} matrices, {date}")


def is_gzip(path):
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def archive_path(group, name):
    return os.path.join(archive_root(), "MM", group, f"{name}.tar.gz")


def extracted_mtx(group, name):
    return os.path.join(archive_root(), "MM", group, name, f"{name}.mtx")


def ensure_archive(ssget, mid, group, name):
    dest = archive_path(group, name)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not is_gzip(dest):
        if os.path.exists(dest):
            os.remove(dest)
        print(f"  ssget -f id={mid}")
        subprocess.run([ssget, "-f", "-i", str(mid), "-t", "MM"], check=False)
    if not is_gzip(dest):
        if os.path.exists(dest):
            os.remove(dest)
        url = f"{UF_MM}/{group}/{name}.tar.gz"
        print(f"  archive is not gzip; fetching {url}")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", dest, url],
                       check=True)
    if not is_gzip(dest):
        raise RuntimeError(f"{name}: archive is not gzip after UF fetch")
    return dest


def read_mtx_header(path):
    """Return (banner, rows, cols, nnz) from a Matrix Market coordinate file."""
    with open(path) as f:
        banner = ""
        for line in f:
            if line.startswith("%"):
                if not banner and "matrixmarket" in line.lower():
                    banner = line.strip()
                continue
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 3:
                raise RuntimeError(f"bad size line in {path}: {line!r}")
            rows, cols, nnz = int(parts[0]), int(parts[1]), int(parts[2])
            return banner, rows, cols, nnz
    raise RuntimeError(f"no size line in {path}")


def suitesparse_kind(mid):
    path = index_path()
    with open(path) as f:
        f.readline()
        f.readline()
        for i, line in enumerate(f, start=1):
            if i == mid:
                return next(csv.reader([line]))[11]
    return ""


def fetch_all(dest):
    os.makedirs(dest, exist_ok=True)
    ssget = ssget_bin()
    print(f"ssget: {ssget}")
    ensure_index(ssget)
    notes_dir = os.path.join(TESTDIR, "results_pipeline")
    os.makedirs(notes_dir, exist_ok=True)
    notes_path = os.path.join(notes_dir, "reference_k2_broad_notes.txt")
    lines = [NOTES_HEADER]
    failures = []
    for mid, group, name, family in CANDIDATES:
        if name in ALREADY:
            print(f"== {name}: refused, already in the current set")
            failures.append(name)
            continue
        print(f"== {group}/{name} id={mid} family={family}")
        try:
            ensure_archive(ssget, mid, group, name)
            src = extracted_mtx(group, name)
            if not os.path.exists(src):
                print("  ssget -e")
                subprocess.run([ssget, "-e", "-i", str(mid), "-t", "MM"],
                               check=True)
            if not os.path.exists(src):
                raise RuntimeError(f"expected {src} after ssget -e")
            banner, rows, cols, nnz = read_mtx_header(src)
            if "matrixmarket" not in banner.lower() or "coordinate" not in banner.lower():
                raise RuntimeError(f"not a coordinate Matrix Market file: {banner}")
            if rows != cols:
                raise RuntimeError(f"not square: {rows}x{cols}")
            dst = os.path.join(dest, f"{name}.mtx")
            shutil.copyfile(src, dst)
            nbytes = os.path.getsize(dst)
            kind = suitesparse_kind(mid)
            print(f"  {banner}")
            print(f"  {rows} x {cols}, nnz {nnz}, {nbytes} bytes -> {dst}")
            lines.append(
                f"{name} {family} {kind.replace(' ', '_')} {rows} {cols} "
                f"{nnz} {nbytes} {group} {mid}"
            )
        except Exception as exc:  # noqa: BLE001 - record and continue
            print(f"  FAILED: {exc}")
            failures.append(name)
    with open(notes_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nnotes: {notes_path}")
    if failures:
        print("failed:", ", ".join(failures))
        return 1
    print(f"fetched {len(CANDIDATES)} matrices into {dest}")
    return 0


def load_notes():
    path = os.path.join(TESTDIR, "results_pipeline", "reference_k2_broad_notes.txt")
    info = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("matrix "):
                continue
            parts = line.split()
            # name family kind rows cols nnz bytes group id
            info[parts[0]] = {
                "family": parts[1],
                "nverts": parts[3],
                "nnz": parts[5],
            }
    return info


def join_reference(raw_path, out_path):
    info = load_notes()
    raw = {}
    if os.path.exists(raw_path):
        with open(raw_path, newline="") as f:
            for row in csv.DictReader(f):
                raw[row["matrix"]] = row
    fields = [
        "matrix", "family", "nverts", "nnz",
        "kahypar_cut", "kahypar_imb", "kahypar_ms",
        "mtkahypar_cut", "mtkahypar_imb", "mtkahypar_ms",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    missing = []
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for _mid, _group, name, family in CANDIDATES:
            meta = info.get(name, {})
            src = raw.get(name, {})
            row = {
                "matrix": name,
                "family": meta.get("family", family),
                "nverts": meta.get("nverts", ""),
                "nnz": meta.get("nnz", ""),
            }
            for tool in ("kahypar", "mtkahypar"):
                cut = src.get(f"{tool}_cut", "")
                imb = src.get(f"{tool}_imb", "")
                ms = src.get(f"{tool}_ms", "")
                if cut in ("", None):
                    cut, imb, ms = "-1", "0", "-1"
                    missing.append(f"{name}/{tool}")
                row[f"{tool}_cut"] = cut
                row[f"{tool}_imb"] = imb if imb not in ("", None) else "0"
                row[f"{tool}_ms"] = ms if ms not in ("", None) else "-1"
            writer.writerow(row)
    print(f"wrote {out_path}")
    if missing:
        print("explicit failures:", ", ".join(missing))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(TESTDIR, "third_party",
                                                   "matrices"))
    ap.add_argument("--join", action="store_true",
                    help="build reference_k2_broad.csv from a comparison CSV")
    ap.add_argument("--raw", default=os.path.join(
        TESTDIR, "results_pipeline", "reference_k2_broad_raw.csv"))
    ap.add_argument("--out", default=os.path.join(
        TESTDIR, "results_pipeline", "reference_k2_broad.csv"))
    args = ap.parse_args()
    if args.join:
        return join_reference(args.raw, args.out)
    return fetch_all(args.dest)


if __name__ == "__main__":
    sys.exit(main())

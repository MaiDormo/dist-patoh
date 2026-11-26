#!/usr/bin/env python3
"""Fetch the 16 benchmark matrices from the SuiteSparse collection.

Requires ``ssgetpy`` (``pip install ssgetpy``).  If it is not available the
script prints the manual URLs instead; the matrices can also be copied into
``third_party/matrices`` by hand.

Usage:
  fetch_all_matrices.py [--dest third_party/matrices] [--only name,name]
"""

import argparse
import os
import shutil
import sys

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPTDIR), "baselines"))
from baseline_config import MATRIX_NAMES, TESTDIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(TESTDIR, "third_party",
                                                   "matrices"))
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    names = ([x.strip() for x in args.only.split(",")]
             if args.only else MATRIX_NAMES)
    os.makedirs(args.dest, exist_ok=True)

    try:
        import ssgetpy
    except ImportError:
        print("ssgetpy is not installed. Install it with:\n"
              "  pip install ssgetpy\n"
              "or download the matrices manually from "
              "https://sparse.tamu.edu/ and place them in "
              f"{args.dest}/<name>.mtx")
        return 1

    failures = []
    for name in names:
        target = os.path.join(args.dest, f"{name}.mtx")
        if os.path.exists(target):
            print(f"== {name}: already present")
            continue
        print(f"== {name}: searching")
        try:
            results = ssgetpy.search(name=name)
        except Exception as exc:  # noqa: BLE001
            print(f"   search failed: {exc}")
            failures.append(name)
            continue
        exact = [m for m in results if getattr(m, "name", "") == name]
        if not exact:
            print(f"   not found in SuiteSparse")
            failures.append(name)
            continue
        entry = exact[0]
        print(f"   downloading {entry.group}/{entry.name} "
              f"({entry.rows}x{entry.cols}, {entry.nnz} nnz)")
        try:
            entry.download(destpath=args.dest, extract=True)
        except Exception as exc:  # noqa: BLE001
            print(f"   download failed: {exc}")
            failures.append(name)
            continue
        # ssgetpy extracts to <dest>/<name>/<name>.mtx; flatten it.
        nested = os.path.join(args.dest, name, f"{name}.mtx")
        if os.path.exists(nested):
            shutil.move(nested, target)
            shutil.rmtree(os.path.join(args.dest, name), ignore_errors=True)
        if os.path.exists(target):
            print(f"   -> {target}")
        else:
            failures.append(name)

    if failures:
        print("\nMissing:", ", ".join(failures))
        print("Download them manually from https://sparse.tamu.edu/")
        return 1
    print("\nAll matrices are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

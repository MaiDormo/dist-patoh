#!/usr/bin/env python3
"""Download a small SuiteSparse subset as .mtx for the reorder lab.
Usage: python3 fetch_matrices.py [--dest third_party/matrices]
Uses ssget (https://github.com/ginkgo-project/ssget) which knows the
current sparse.tamu.edu download URLs. Falls back to manual links.

Verified IDs (ssstats.csv 31-Oct-2023):
  896  Norris/torso1   116k x 116k, 8.5M nnz, 2D/3D problem
  2374 Williams/consph  83k x  83k, 6.0M nnz, 2D/3D problem
"""
import argparse
import os
import shutil
import subprocess
import sys

CANDIDATES = [
    (896, "Norris", "torso1"),
    (2374, "Williams", "consph"),
]

MANUAL = "https://sparse.tamu.edu/ (search: torso1, consph)"


def have_ssget():
    return shutil.which("ssget") is not None or os.path.exists("/tmp/ssget/ssget")


def ssget_bin():
    p = shutil.which("ssget")
    if p:
        return p
    return "/tmp/ssget/ssget"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="third_party/matrices")
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    if not have_ssget():
        print("ssget not found; clone https://github.com/ginkgo-project/ssget")
        print("Manual source:", MANUAL)
        sys.exit(1)

    ssget = ssget_bin()
    # make sure the matrix index exists
    subprocess.run([ssget, "-d"], check=False)
    for mid, group, name in CANDIDATES:
        print(f"== {group}/{name} (id={mid})")
        r = subprocess.run([ssget, "-e", "-i", str(mid), "-t", "MM"])
        if r.returncode != 0:
            print(f"  ssget failed for {name}, try manually: {MANUAL}")
            continue
        # ssget extracts under ~/.config/ssget/MM/<group>/<name>/<name>.mtx
        src = os.path.expanduser(f"~/.config/ssget/MM/{group}/{name}/{name}.mtx")
        dst = os.path.join(args.dest, f"{name}.mtx")
        if os.path.exists(src):
            shutil.copyfile(src, dst)
            print(f"  copied -> {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")
        else:
            print(f"  expected {src} not found; check ~/.config/ssget/MM/")

    print("\nRun:")
    print("  ./build/bench_spmv --mtx third_party/matrices/torso1.mtx"
          " --matrices mesh --mesh 100,100 --out results_torso1.csv")


if __name__ == "__main__":
    main()

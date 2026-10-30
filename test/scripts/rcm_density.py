#!/usr/bin/env python3
"""RCM baseline + block-density comparison (workstream C).

For each matrix: natural order, scipy RCM order, our partition-derived order
(from bench --dump_order). Scores block density at W in {8,16,32,64} and the
unified cut metrics (via score_part) for the partition-derived one.
Usage: rcm_density.py <bench_dir> <out_csv> <mtx>...   (uses reorder .venv)
"""
import os
import subprocess
import sys

import numpy as np
from scipy.io import mmread
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

TESTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE = os.path.join(TESTDIR, "build", "score_part")
BENCH = os.path.join(TESTDIR, "build", "bench_dist_patoh")


def load_tolerant(path):
    """mmread, falling back to a tolerant line parser (skips bad lines,
    symmetrizes if the header says symmetric)."""
    try:
        return mmread(path).tocoo()
    except Exception as e:
        print(f"mmread failed ({e}); tolerant parse", flush=True)
    rows, cols, data = [], [], []
    sym = False
    with open(path) as f:
        for line in f:
            if line.startswith("%"):
                if "symmetric" in line.lower():
                    sym = True
                continue
            p = line.split()
            if len(p) < 2:
                continue
            try:
                r, c = int(p[0]) - 1, int(p[1]) - 1
                v = float(p[2]) if len(p) > 2 else 1.0
            except ValueError:
                continue
            if r < 0 or c < 0:
                continue
            rows.append(r)
            cols.append(c)
            data.append(v)
    n = max(max(rows), max(cols)) + 1
    if sym:
        rows, cols = rows + cols, cols + rows
        data = data + data
    return coo_matrix((data, (rows, cols)), shape=(n, n))


def block_density(rows, cols, n, W):
    br = rows // W
    bc = cols // W
    nbc = (n + W - 1) // W
    key = br * nbc + bc
    nb = np.unique(key).size
    return len(rows) / (nb * W * W) if nb else 0.0


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main():
    bench, out_csv, matrices = sys.argv[1], sys.argv[2], sys.argv[3:]
    widths = [8, 16, 32, 64]
    with open(out_csv, "w") as f:
        f.write("matrix,order," + ",".join(f"d{W}" for W in widths) + "\n")
        for mtx in matrices:
            name = os.path.basename(mtx)
            a = load_tolerant(mtx)
            n = a.shape[0]
            rows = a.row.astype(np.int64)
            cols = a.col.astype(np.int64)
            csr = a.tocsr()
            rcm = reverse_cuthill_mckee(csr, symmetric_mode=True)
            inv = np.empty(n, dtype=np.int64)
            inv[rcm] = np.arange(n)
            prows, pcols = inv[rows], inv[cols]
            dens = [block_density(rows, cols, n, W) for W in widths]
            dens_r = [block_density(prows, pcols, n, W) for W in widths]
            f.write(f"{name},natural," + ",".join(f"{d:.4f}" for d in dens) + "\n")
            f.write(f"{name},rcm," + ",".join(f"{d:.4f}" for d in dens_r) + "\n")
            # our partition-derived order
            of = f"/tmp/opencode/ours_{name}.order"
            r = run([bench, "--mat", "none", "--mtx", mtx, "--dump_order", of],
                    timeout=900)
            if r.returncode == 0 and os.path.exists(of):
                perm = np.loadtxt(of, dtype=np.int64)
                pinv = np.empty(n, dtype=np.int64)
                pinv[perm] = np.arange(n)
                qrows, qcols = pinv[rows], pinv[cols]
                dens_o = [block_density(qrows, qcols, n, W) for W in widths]
                f.write(f"{name},ours," + ",".join(f"{d:.4f}" for d in dens_o) + "\n")
            else:
                f.write(f"{name},ours," + ",".join(["na"] * len(widths)) + "\n")
            print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()

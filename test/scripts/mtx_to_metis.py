#!/usr/bin/env python3
"""Convert MatrixMarket (symmetric) to METIS graph format (unweighted).

Drops self-loops; each off-diagonal becomes one undirected edge.
Usage: mtx_to_metis.py in.mtx out.graph
"""
import sys

import numpy as np
from scipy.io import mmread


def main():
    src, dst = sys.argv[1], sys.argv[2]
    a = mmread(src).tocoo()
    n = a.shape[0]
    assert a.shape[0] == a.shape[1], "need square matrix for METIS graph"
    seen = set()
    adj = [[] for _ in range(n)]
    for r, c in zip(a.row.tolist(), a.col.tolist()):
        if r == c:
            continue
        if r > c:
            r, c = c, r
        if (r, c) in seen:
            continue
        seen.add((r, c))
        adj[r].append(c)
        adj[c].append(r)
    for lst in adj:
        lst.sort()
    m = sum(len(x) for x in adj) // 2
    with open(dst, "w") as f:
        f.write(f"{n} {m}\n")
        for lst in adj:
            f.write(" ".join(str(x + 1) for x in lst) + "\n")
    print(f"{src}: n={n} edges={m} -> {dst}")


if __name__ == "__main__":
    main()

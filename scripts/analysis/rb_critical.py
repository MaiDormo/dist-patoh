#!/usr/bin/env python3
"""Critical path of a recursive-bisection tree.

Each log line is: tag,depth,k,n,pins,ms,cut
Children of a node are the following records at depth+1, until depth
returns. With G workers the two subtrees run together, so the path is
this node's time plus the longer way to pack the children onto G workers.
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results_pipeline")


def parse(path):
    nodes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            try:
                nodes.append({
                    "tag": parts[0],
                    "depth": int(parts[1]),
                    "k": int(parts[2]),
                    "n": int(parts[3]),
                    "pins": int(parts[4]),
                    "ms": float(parts[5]),
                    "cut": int(parts[6]),
                })
            except ValueError:
                continue
    return nodes


def children_span(nodes, i):
    """Index range (start, end) of the subtree rooted at i, end exclusive."""
    depth = nodes[i]["depth"]
    j = i + 1
    while j < len(nodes) and nodes[j]["depth"] > depth:
        j += 1
    return i + 1, j


def critical(nodes, i, end, workers):
    kids = []
    j = i + 1
    while j < end:
        if nodes[j]["depth"] == nodes[i]["depth"] + 1:
            k0, k1 = children_span(nodes, j)
            kids.append(critical(nodes, j, k1, workers))
            j = k1
        else:
            j += 1
    kids.sort(reverse=True)
    if workers <= 1 or not kids:
        return nodes[i]["ms"] + sum(kids)
    # Greedy: assign each subtree to the worker that finishes first.
    load = [0.0] * workers
    for t in kids:
        slot = min(range(workers), key=lambda w: load[w])
        load[slot] += t
    return nodes[i]["ms"] + (max(load) if load else 0.0)


def main():
    paths = sorted(glob.glob(os.path.join(RES, "rb_*.log")))
    if not paths:
        print("no rb logs")
        return 1
    for path in paths:
        nodes = parse(path)
        if not nodes:
            continue
        roots = [i for i, n in enumerate(nodes) if n["depth"] == 0]
        for i in roots:
            _, end = children_span(nodes, i)
            serial = critical(nodes, i, end, 1)
            c4 = critical(nodes, i, end, 4)
            c8 = critical(nodes, i, end, 8)
            pins = sum(n["pins"] for n in nodes[i:end])
            print(f"{os.path.basename(path)} {nodes[i]['tag']} "
                  f"serial={serial:.0f} ms G4={c4:.0f} G8={c8:.0f} "
                  f"split_pins={pins}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

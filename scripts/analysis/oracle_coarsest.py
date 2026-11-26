#!/usr/bin/env python3
"""Partition one coarsest hypergraph with KaHyPar.

The file is hMetis format 11 (net weights and vertex weights, 1-based pins),
as written when DIST_PATOH_DUMP_COARSEST is set. The INI file and epsilon match
run_kahypar_baseline.py. KaHyPar's connectivity-1 is the weighted km1 metric,
which on a bisection is the weighted cut.

  oracle_coarsest.py --hgr coarse.hgr --part out.part [--k 2] [--eps 0.05] [--seed 42]
"""

import argparse
import os
import sys
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPTDIR), "baselines"))
import baseline_config as config  # noqa: E402

_VENV_SITE = os.path.join(
    config.TESTDIR, "venv_baselines", "lib",
    f"python{sys.version_info.major}.{sys.version_info.minor}",
    "site-packages")
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)


def load_hmetis(path):
    """Return n, m, indices, pins, edge_weights, node_weights.

    Pins are 0-based. Empty nets are rejected. Format 11 carries both weights.
    """
    with open(path) as f:
        line = f.readline()
        while line.startswith("%") or line.strip() == "":
            line = f.readline()
            if line == "":
                raise SystemExit(f"empty hMetis file {path}")
        head = line.split()
        if len(head) < 2:
            raise SystemExit(f"bad hMetis header in {path}")
        m = int(head[0])
        n = int(head[1])
        fmt = int(head[2]) if len(head) > 2 else 0
        has_ew = ((fmt // 10) % 10) == 1
        has_vw = (fmt % 10) == 1
        indices = [0]
        pins = []
        edge_weights = []
        for e in range(m):
            toks = f.readline().split()
            if not toks:
                raise SystemExit(f"short hMetis body at net {e} of {m}")
            if has_ew:
                edge_weights.append(int(toks[0]))
                pin_toks = toks[1:]
            else:
                edge_weights.append(1)
                pin_toks = toks
            if not pin_toks:
                raise SystemExit(f"empty net {e} in {path}")
            for t in pin_toks:
                v = int(t) - 1
                if v < 0 or v >= n:
                    raise SystemExit(f"pin {t} out of range in net {e}")
                pins.append(v)
            indices.append(len(pins))
        node_weights = []
        if has_vw:
            rest = f.read().split()
            if len(rest) != n:
                raise SystemExit(
                    f"vertex weights {len(rest)} != n {n} in {path}")
            node_weights = [int(x) for x in rest]
        else:
            node_weights = [1] * n
    return n, m, indices, pins, edge_weights, node_weights


def weighted_km1(indices, pins, edge_weights, labels, k):
    cut = 0
    m = len(edge_weights)
    for e in range(m):
        seen = set()
        for i in range(indices[e], indices[e + 1]):
            p = labels[pins[i]]
            if 0 <= p < k:
                seen.add(p)
        if len(seen) > 1:
            cut += edge_weights[e] * (len(seen) - 1)
    return cut


def weighted_imbalance(node_weights, labels, k):
    parts = [0] * k
    for v, p in enumerate(labels):
        if 0 <= p < k:
            parts[p] += node_weights[v]
    total = sum(parts)
    avg = total / float(k) if k else 0.0
    if avg <= 0.0:
        return 0.0
    return max(parts) / avg - 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hgr", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ini", default=config.KAHYPAR_CONFIG)
    args = ap.parse_args()
    if args.k < 2:
        raise SystemExit("--k must be >= 2")
    if not os.path.isfile(args.ini):
        raise SystemExit(f"KaHyPar INI not found: {args.ini}")

    import kahypar

    t0 = time.time()
    n, m, indices, pins, edge_weights, node_weights = load_hmetis(args.hgr)
    hg = kahypar.Hypergraph(
        n, m, indices, pins, args.k, edge_weights, node_weights)
    ctx = kahypar.Context()
    ctx.loadINIconfiguration(args.ini)
    ctx.setK(args.k)
    ctx.setEpsilon(args.eps)
    ctx.setSeed(args.seed)
    ctx.suppressOutput(True)
    kahypar.partition(hg, ctx)
    labels = [hg.blockID(v) for v in range(n)]
    self_conn = int(kahypar.connectivityMinusOne(hg))
    ms = (time.time() - t0) * 1000.0
    metric = weighted_km1(indices, pins, edge_weights, labels, args.k)
    imb = weighted_imbalance(node_weights, labels, args.k)
    with open(args.part, "w") as f:
        f.write("\n".join(str(x) for x in labels))
        f.write("\n")
    # One machine-readable line. cut is KaHyPar's own connectivity-1.
    print(
        f"kahypar: cut={self_conn} metric={metric} imb={imb:.6f} "
        f"ms={ms:.0f} n={n} nets={m} k={args.k} seed={args.seed}",
        flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

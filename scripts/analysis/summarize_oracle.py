#!/usr/bin/env python3
"""A/B/C/D table and the Phase 1 stage decision.

A is our initial cut on the coarsest graph.
B is KaHyPar's cut on that same graph.
C is our final cut when refinement starts from B's partition.
D is KaHyPar on the full graph (baseline CSV).

Decision, applied to the median over seeds:
  B within 1.5x of D, and B clearly below A: coarsening kept the structure,
  the initial partition is weak -> Phase 2b.
  B within 1.5x of A: coarsening already merged across the good cuts -> Phase 2a.
  C much worse than B (C > 1.5x B): refinement or projection is the problem.
KaHyPar on our weighted coarse hypergraph is strong evidence, not proof.
"""

import argparse
import csv
import os
import statistics
import sys

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPTDIR), "baselines"))
import baseline_config as config  # noqa: E402


def median(xs):
    return statistics.median(xs)


def ratio(a, b):
    if b is None or b <= 0:
        return None
    return a / float(b)


def close(a, b, factor=1.5):
    if a is None or b is None:
        return False
    if b <= 0:
        return a <= 0
    return a <= factor * b and b <= factor * a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument(
        "--ref",
        default=os.path.join(config.TESTDIR, "results_full_comparison",
                             "results_hpc_k2.csv"))
    args = ap.parse_args()
    groups = {}
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            groups.setdefault(row["matrix"], []).append(row)

    print("matrix,seeds,A,B,C,D,B/A,B/D,C/B,roundtrip")
    votes = {"2a": [], "2b": [], "refine": [], "mixed": [], "missing": []}
    for name in sorted(groups):
        rows = groups[name]
        def col(key):
            vals = []
            for r in rows:
                try:
                    v = int(float(r[key]))
                except (KeyError, TypeError, ValueError):
                    continue
                if v >= 0:
                    vals.append(v)
            return vals

        A = col("A_init_cut")
        B = col("B_kahypar")
        C = col("C_final_from_B")
        D = col("D_kahypar_full")
        a = median(A) if A else None
        b = median(B) if B else None
        c = median(C) if C else None
        d = median(D) if D else None
        rt = [r.get("roundtrip_ok", "") for r in rows if r.get("roundtrip_ok")]
        rt_s = ",".join(rt) if rt else ""

        def fmt(x):
            if x is None:
                return ""
            return f"{x:.1f}" if isinstance(x, float) else str(x)

        def fr(x, y):
            r = ratio(x, y) if x is not None else None
            return "" if r is None else f"{r:.2f}"

        print(f"{name},{len(rows)},{fmt(a)},{fmt(b)},{fmt(c)},{fmt(d)},"
              f"{fr(b, a)},{fr(b, d)},{fr(c, b)},{rt_s}")

        if a is None or b is None or c is None or d is None:
            votes["missing"].append(name)
            continue
        # C much worse than the coarse cut means refinement or projection.
        # A much worse than B means a better partition exists on our coarse
        # graph (Phase 2b), even when B is still about 2x D.
        # B stuck on A, and worse than D, means coarsening already merged
        # across the good cuts (Phase 2a).
        refine_bad = b > 0 and c > 1.5 * b
        init_weak = b > 0 and a > 1.5 * b
        b_near_d = d <= 0 or b <= 1.5 * d
        b_near_a = close(b, a, 1.25)
        if refine_bad:
            votes["refine"].append(name)
        elif init_weak:
            votes["2b"].append(name)
        elif b_near_d and b < a:
            votes["2b"].append(name)
        elif b_near_a and not b_near_d:
            votes["2a"].append(name)
        else:
            votes["mixed"].append(name)

    print()
    n2a, n2b = len(votes["2a"]), len(votes["2b"])
    print(f"Phase 2a (coarsening lost the cut): {votes['2a'] or 'none'}")
    print(f"Phase 2b (initial partition is weak): {votes['2b'] or 'none'}")
    print(f"refinement or projection: {votes['refine'] or 'none'}")
    print(f"mixed or outside both rules: {votes['mixed'] or 'none'}")
    print(f"missing a number: {votes['missing'] or 'none'}")
    if votes["missing"]:
        print("Decision: incomplete. Wait for the missing matrices.")
        return 2
    if votes["refine"] and len(votes["refine"]) >= max(n2a, n2b):
        print("Decision: report refinement or projection before choosing Phase 2. "
              "C is much worse than B on the graphs listed above.")
    elif n2b > n2a:
        print("Decision: Phase 2b. A better partition than ours exists on the "
              "same coarsest graph for the matrices listed above, and our "
              "refinement improves that partition (C is below B everywhere). "
              "This is strong evidence, not proof: KaHyPar's own coarsening "
              "may differ from ours. Matrices under Phase 2a still have B "
              "stuck on A and worse than D.")
    elif n2a > n2b:
        print("Decision: Phase 2a. On most matrices B is close to A, so coarsening "
              "already merged across the cuts KaHyPar finds on the full graph. "
              "Treat that as strong evidence, not proof.")
    else:
        print("Decision: split. Coarsening and the initial partition each explain "
              "part of the gap; do not pick a single Phase 2 until the per-matrix "
              "ratios above are read. Evidence, not proof.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

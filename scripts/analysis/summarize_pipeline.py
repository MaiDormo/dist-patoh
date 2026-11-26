#!/usr/bin/env python3
"""Median cut, spread, and stage-time share for a Phase 0 pipeline CSV.

Also checks that seed 0 matches the v3 column of the k=2 baseline table.
"""

import argparse
import csv
import os
import statistics
import sys

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPTDIR), "baselines"))
import baseline_config as config  # noqa: E402


def fnum(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def load_v3(path):
    out = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            name = row.get("matrix")
            if not name:
                continue
            try:
                out[name] = int(float(row["v3_cut"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def median(xs):
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument(
        "--ref",
        default=os.path.join(config.TESTDIR, "results_full_comparison",
                             "results_hpc_k2.csv"))
    ap.add_argument("--mode", default="classic")
    args = ap.parse_args()
    v3 = load_v3(args.ref)
    groups = {}
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            if args.mode and row.get("mode") != args.mode:
                continue
            groups.setdefault(row["matrix"], []).append(row)

    print("matrix,n,median_cut,min_cut,max_cut,spread,"
          "seed0_cut,v3_cut,seed0_match,"
          "pct_coarsen,pct_contract,pct_init,pct_refine,pct_other")
    mismatches = []
    for name in sorted(groups):
        rows = groups[name]
        cuts = [int(float(r["cut"])) for r in rows]
        seed0 = [int(float(r["cut"])) for r in rows if str(r.get("seed")) == "0"]
        s0 = seed0[0] if seed0 else None
        ref = v3.get(name)
        match = ""
        if s0 is not None and ref is not None:
            match = "yes" if s0 == ref else "NO"
            if s0 != ref:
                mismatches.append((name, s0, ref))

        def share(key):
            vals = []
            for r in rows:
                total = fnum(r, "ms_total")
                part = fnum(r, key)
                if total and part is not None and total > 0:
                    vals.append(100.0 * part / total)
            med = median(vals)
            return f"{med:.1f}" if med is not None else ""

        other = []
        for r in rows:
            total = fnum(r, "ms_total") or 0.0
            parts = sum((fnum(r, k) or 0.0) for k in
                        ("ms_coarsen", "ms_contract", "ms_init", "ms_refine"))
            if total > 0:
                other.append(100.0 * max(0.0, total - parts) / total)
        omed = median(other)
        print(
            f"{name},{len(rows)},{median(cuts):.1f},{min(cuts)},{max(cuts)},"
            f"{max(cuts) - min(cuts)},"
            f"{'' if s0 is None else s0},{'' if ref is None else ref},{match},"
            f"{share('ms_coarsen')},{share('ms_contract')},{share('ms_init')},"
            f"{share('ms_refine')},{'' if omed is None else f'{omed:.1f}'}")
    if mismatches:
        print("seed 0 mismatches:", file=sys.stderr)
        for name, got, ref in mismatches:
            print(f"  {name}: got {got} v3 {ref}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

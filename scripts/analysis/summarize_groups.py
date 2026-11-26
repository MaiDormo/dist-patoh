#!/usr/bin/env python3
"""Small-group refinement against the stored Zoltan, Parkway, and Mt-KaHyPar cuts.

The cut pass uses P=1 (mode contains groups1 and not groups8 or groups10).
The reject rate is parsed from [group-total] lines and is reported for every P.
A run with imbalance above 0.05 is left out. A non-positive reference cut is
left out of the mean.
"""
import argparse
import csv
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZOLTAN_PARKWAY = os.path.join(ROOT, "results_full_comparison", "results_hpc_k2.csv")
MT_QUALITY = os.path.join(ROOT, "results_pipeline", "mt_quality_k2.csv")


def geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def ref_cuts(path, col):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                c = int(float(r[col]))
            except (KeyError, ValueError):
                continue
            if c > 0:
                out[r["matrix"]] = c
    return out


def mt_medians(path):
    acc = {}
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status") not in (None, "", "ok"):
                continue
            try:
                c = int(float(r["cut"]))
                imb = float(r.get("imbalance", "0"))
            except (KeyError, ValueError):
                continue
            if c > 0 and imb <= 0.05:
                acc.setdefault(r["matrix"], []).append(c)
    return {k: statistics.median(v) for k, v in acc.items()}


def p_of(mode):
    m = re.search(r"groups(\d+)", mode)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--err", default="")
    args = ap.parse_args()
    rows = []
    if os.path.exists(args.csv):
        with open(args.csv, newline="") as f:
            rows = list(csv.DictReader(f))
    by = {}
    for r in rows:
        try:
            cut = int(float(r.get("cut", "-1")))
            imb = float(r.get("imbalance", "1"))
        except ValueError:
            continue
        if cut < 0 or imb > 0.05:
            continue
        p = p_of(r.get("mode", ""))
        if p <= 0:
            continue
        by.setdefault((r["matrix"], p), []).append(cut)

    zoltan = ref_cuts(ZOLTAN_PARKWAY, "zoltan_cut")
    parkway = ref_cuts(ZOLTAN_PARKWAY, "parkway_cut")
    mt = mt_medians(MT_QUALITY)
    print("matrix P seeds median zoltan parkway mt")
    rz, rp, rm = [], [], []
    names = sorted({k[0] for k in by if k[1] == 1})
    for name in names:
        cuts = by.get((name, 1), [])
        if not cuts:
            continue
        med = statistics.median(cuts)
        z, p, m = zoltan.get(name), parkway.get(name), mt.get(name)
        if z:
            rz.append(med / z)
        if p:
            rp.append(med / p)
        if m:
            rm.append(med / m)
        print(f"{name} P=1 n={len(cuts)} median={med:.0f} zoltan={z} parkway={p} mt={m}")
    print(f"P=1 geomean zoltan={geomean(rz):.3f} (bar 0.830) "
          f"parkway={geomean(rp):.3f} (bar 0.930) mt={geomean(rm):.3f} "
          f"n_z={len(rz)} n_p={len(rp)} n_m={len(rm)}")

    prop = kept = 0
    by_p = {}
    if args.err and os.path.exists(args.err):
        pat = re.compile(
            r"\[group-total\] matrix=(\S+) seed=\d+ P=(\d+) proposed=(\d+) kept=(\d+)")
        with open(args.err) as f:
            for line in f:
                m = pat.search(line)
                if not m:
                    continue
                p = int(m.group(2))
                pr, k = int(m.group(3)), int(m.group(4))
                by_p.setdefault(p, [0, 0])
                by_p[p][0] += pr
                by_p[p][1] += k
                prop += pr
                kept += k
    for p, (pr, k) in sorted(by_p.items()):
        rej = 1.0 - k / pr if pr else float("nan")
        print(f"P={p} proposed={pr} kept={k} reject={rej:.3f}")
    z_ok = geomean(rz) < 0.83 if rz else False
    p_ok = geomean(rp) < 0.93 if rp else False
    # The quota measurement is P=8.
    pr8, k8 = by_p.get(8, (0, 0))
    rej8 = 1.0 - k8 / pr8 if pr8 else 1.0
    r_ok = pr8 > 0 and rej8 < 0.25
    print(f"GATE {'PASS' if z_ok and p_ok and r_ok else 'FAIL'} "
          f"zoltan_ok={z_ok} parkway_ok={p_ok} reject8={rej8:.3f} reject_ok={r_ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

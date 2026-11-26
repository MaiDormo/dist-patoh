#!/usr/bin/env python3
"""Star-absorption gate.

Reads eval_pipeline rows. A row whose mode contains '+star' is the new
coarsener. The other rows in the same file are the same-job baseline.
Cuts with imbalance above 0.05 are left out. A zero reference cut is left
out of every mean.

  --gate web-Google   exit 1 unless that median beats Zoltan and Parkway
"""
import argparse
import csv
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZOLTAN_PARKWAY = os.path.join(ROOT, "results_full_comparison", "results_hpc_k2.csv")
MT_QUALITY = os.path.join(ROOT, "results_pipeline", "mt_quality_k2.csv")

# The serial FM reference row in docs/05-lettura-dei-risultati.md.
MT_BAR = 1.218


def geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def load_rows(paths):
    rows = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def medians(rows):
    """name -> (star_cuts, base_cuts, star_coarse_ms, base_coarse_ms)."""
    star_c, base_c, star_t, base_t = {}, {}, {}, {}
    for r in rows:
        try:
            cut = int(float(r.get("cut", "-1")))
            imb = float(r.get("imbalance", "1"))
        except ValueError:
            continue
        if cut < 0 or imb > 0.05:
            continue
        name = r["matrix"]
        mode = r.get("mode", "")
        try:
            ms = float(r.get("ms_coarsen", "nan"))
        except ValueError:
            ms = float("nan")
        if "+star" in mode:
            star_c.setdefault(name, []).append(cut)
            if ms == ms:
                star_t.setdefault(name, []).append(ms)
        else:
            base_c.setdefault(name, []).append(cut)
            if ms == ms:
                base_t.setdefault(name, []).append(ms)
    return star_c, base_c, star_t, base_t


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
            if c >= 0:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--gate", default="")
    args = ap.parse_args()
    rows = load_rows(args.csv)
    star_c, base_c, star_t, base_t = medians(rows)
    zoltan = ref_cuts(ZOLTAN_PARKWAY, "zoltan_cut")
    parkway = ref_cuts(ZOLTAN_PARKWAY, "parkway_cut")
    mt = mt_medians(MT_QUALITY)

    print("matrix seeds star base zoltan parkway mt star/base coarse_ratio")
    ratios_mt = []
    base_mt = []
    coarse = []
    for name in sorted(set(star_c) | set(base_c)):
        sc = star_c.get(name, [])
        bc = base_c.get(name, [])
        sm = statistics.median(sc) if sc else float("nan")
        bm = statistics.median(bc) if bc else float("nan")
        st = statistics.median(star_t[name]) if star_t.get(name) else float("nan")
        bt = statistics.median(base_t[name]) if base_t.get(name) else float("nan")
        cr = st / bt if bt and bt == bt and bt > 0 and st == st else float("nan")
        if cr == cr:
            coarse.append(cr)
        zm = zoltan.get(name)
        pm = parkway.get(name)
        mm = mt.get(name)
        if mm and sm == sm and sm > 0:
            ratios_mt.append(sm / mm)
        if mm and bm == bm and bm > 0:
            base_mt.append(bm / mm)
        sb = sm / bm if bm and bm == bm and bm > 0 and sm == sm else float("nan")
        print(f"{name} star_n={len(sc)} base_n={len(bc)} star={sm:.0f} base={bm:.0f} "
              f"zoltan={zm} parkway={pm} mt={mm} star/base={sb:.3f} coarse={cr:.3f}")

    print(f"graphs={len(star_c)} mt_geomean={geomean(ratios_mt):.3f} "
          f"baseline_mt_geomean={geomean(base_mt):.3f} bar={MT_BAR:.3f} "
          f"coarse_geomean={geomean(coarse):.3f}")

    if not args.gate:
        return 0
    name = args.gate
    sc = star_c.get(name, [])
    if len(sc) < 3:
        print(f"GATE FAIL {name}: {len(sc)} balanced seeds")
        return 1
    sm = statistics.median(sc)
    z = zoltan.get(name)
    p = parkway.get(name)
    ok = z is not None and p is not None and sm < z and sm < p
    print(f"GATE {'PASS' if ok else 'FAIL'} {name} median={sm:.0f} zoltan={z} parkway={p}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

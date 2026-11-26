#!/usr/bin/env python3
"""Medians for --star 2 and the separate --groups runs.

Imbalance above 0.05 is left out of a median. A non-positive reference cut
is left out of a geomean. Reject rate is the rollback field of [group-total].
"""
import argparse
import csv
import math
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZOLTAN_PARKWAY = os.path.join(ROOT, "results_full_comparison", "results_hpc_k2.csv")
MT_QUALITY = os.path.join(ROOT, "results_pipeline", "mt_quality_k2.csv")


def geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def median(xs):
    return statistics.median(xs) if xs else float("nan")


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


def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def balanced(rows, matrix, pred):
    out = []
    for r in rows:
        if r.get("matrix") != matrix or not pred(r.get("mode", "")):
            continue
        try:
            cut = int(float(r["cut"]))
            imb = float(r["imbalance"])
            coarse = int(float(r["coarsest_n"]))
            ms = float(r["ms_total"])
            mc = float(r["ms_coarsen"])
        except (KeyError, ValueError):
            continue
        if cut > 0 and imb <= 0.05:
            out.append((cut, coarse, ms, mc, r.get("seed", "")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--err", default="")
    args = ap.parse_args()
    rows = load_rows(args.csv)
    zoltan = ref_cuts(ZOLTAN_PARKWAY, "zoltan_cut")
    parkway = ref_cuts(ZOLTAN_PARKWAY, "parkway_cut")
    mt = mt_medians(MT_QUALITY)

    def show(label, pred, matrix="web-Google"):
        got = balanced(rows, matrix, pred)
        cuts = [t[0] for t in got]
        coarse = [t[1] for t in got]
        print(
            "%s n=%d median_cut=%s seeds=%s median_coarsest=%s median_ms=%.0f coarsen_ms=%.0f"
            % (
                label,
                len(got),
                "%.0f" % median(cuts) if cuts else "na",
                ",".join(str(t[0]) for t in got),
                "%.0f" % median(coarse) if coarse else "na",
                median([t[2] for t in got]) if got else float("nan"),
                median([t[3] for t in got]) if got else float("nan"),
            )
        )
        if cuts:
            med = median(cuts)
            z = zoltan.get(matrix)
            p = parkway.get(matrix)
            m = mt.get(matrix)
            if z:
                print("  vs zoltan %d  ratio %.3f" % (z, med / z))
            if p:
                print("  vs parkway %d  ratio %.3f" % (p, med / p))
            if m:
                print("  vs mt %.0f  ratio %.3f  gap %+.0f" % (m, med / m, med - m))

    print("== web-Google")
    show("baseline", lambda m: m == "ref+fm")
    show("star2", lambda m: m == "ref+fm+star2")
    show("star2+groups8", lambda m: "star2" in m and "groups8" in m)

    if args.err and os.path.exists(args.err):
        text = open(args.err).read().splitlines()
        cur = None
        coarse = []
        for line in text:
            b = re.match(r"BEGIN matrix=(\S+) seed=(\S+) mode=(\S+)", line)
            if b:
                cur = b.groups()
                continue
            c = re.search(r"\[star2-coarse\] n=(\d+) isolates=(\d+) hub_only=(\d+) active=(\d+)", line)
            if c and cur and cur[2] in ("star2", "star2groups"):
                coarse.append((cur[0], cur[1], cur[2],) + c.groups())
        print("== star2-coarse")
        for row in coarse:
            print("  %s seed=%s mode=%s n=%s isolates=%s hub_only=%s active=%s" % row)

    print("== groups")
    rejects = {}
    if args.err and os.path.exists(args.err):
        for line in open(args.err):
            m = re.search(
                r"\[group-total\] matrix=(\S+) seed=(\d+) P=(\d+) proposed=(\d+) kept=(\d+) rollback=([0-9.]+)",
                line,
            )
            if not m:
                continue
            rejects.setdefault((m.group(1), int(m.group(3))), []).append(float(m.group(6)))

    for P in (8, 32):
        ratios_z, ratios_p, ratios_m = [], [], []
        rej = []
        n_bal = 0
        print("-- P=%d" % P)
        mats = []
        for r in rows:
            if r.get("matrix") not in mats and ("groups%d" % P) in r.get("mode", ""):
                if "star2" in r.get("mode", ""):
                    continue
                mats.append(r["matrix"])
        for mat in mats:
            got = balanced(rows, mat, lambda m, P=P: ("groups%d" % P) in m and "star" not in m)
            n_bal += len(got)
            cuts = [t[0] for t in got]
            med = median(cuts) if cuts else float("nan")
            rr = rejects.get((mat, P), [])
            if rr:
                rej.extend(rr)
            z = zoltan.get(mat)
            p = parkway.get(mat)
            mcut = mt.get(mat)
            if cuts and z:
                ratios_z.append(med / z)
            if cuts and p:
                ratios_p.append(med / p)
            if cuts and mcut:
                ratios_m.append(med / mcut)
            print(
                "  %s n=%d median=%s rej=%s"
                % (
                    mat,
                    len(got),
                    "%.0f" % med if cuts else "na",
                    "%.3f" % median(rr) if rr else "na",
                )
            )
        print(
            "  P=%d balanced_rows=%d median_reject=%.3f geomean_z=%.3f geomean_p=%.3f geomean_mt=%.3f"
            % (P, n_bal, median(rej) if rej else float("nan"), geomean(ratios_z), geomean(ratios_p), geomean(ratios_m))
        )


if __name__ == "__main__":
    main()

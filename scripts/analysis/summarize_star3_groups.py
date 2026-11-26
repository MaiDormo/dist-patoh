#!/usr/bin/env python3
"""Medians for --star 3 and the one-sided --groups runs.

Imbalance above 0.05 is left out of a median. A non-positive reference cut
is left out of a geomean. Rollback is quota misses over disjoint survivors.
gain_conflict is the count from [group-total].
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


def parse_err(path):
    coarse = []
    groups = []
    if not path or not os.path.exists(path):
        return coarse, groups
    cur = None
    pat = re.compile(
        r"\[group-total\] matrix=(\S+) seed=(\d+) P=(\d+) proposed=(\d+) "
        r"kept=(\d+) rollback=([0-9.]+) gain_conflict=(\d+) lock_drop=(\d+)"
    )
    for line in open(path):
        b = re.match(r"BEGIN matrix=(\S+) seed=(\S+) mode=(\S+)", line)
        if b:
            cur = b.groups()
            continue
        c = re.search(
            r"\[star-coarse\] n=(\d+) isolates=(\d+) hub_only=(\d+) active=(\d+)", line
        )
        if c and cur:
            coarse.append((cur[0], cur[1], cur[2]) + c.groups())
            continue
        m = pat.search(line)
        if m and cur:
            groups.append(
                {
                    "mode": cur[2],
                    "matrix": m.group(1),
                    "P": int(m.group(3)),
                    "proposed": int(m.group(4)),
                    "kept": int(m.group(5)),
                    "rollback": float(m.group(6)),
                    "gain_conflict": int(m.group(7)),
                    "lock_drop": int(m.group(8)),
                }
            )
    return coarse, groups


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
    show("star3", lambda m: m == "ref+fm+star3")
    show("star3+groups8", lambda m: "star3" in m and "groups8" in m)

    coarse, groups = parse_err(args.err)
    print("== star-coarse")
    for row in coarse:
        print("  %s seed=%s mode=%s n=%s isolates=%s hub_only=%s active=%s" % row)

    print("== groups")
    for mode in ("star3groups", "groups8", "groups32"):
        xs = [g for g in groups if g["mode"] == mode]
        if not xs:
            print("-- %s n=0" % mode)
            continue
        print(
            "-- %s n=%d median_reject=%.3f gain_conflict=%d lock_drop=%d kept_sum=%d"
            % (
                mode,
                len(xs),
                median([g["rollback"] for g in xs]),
                sum(g["gain_conflict"] for g in xs),
                sum(g["lock_drop"] for g in xs),
                sum(g["kept"] for g in xs),
            )
        )
        by = {}
        for g in xs:
            by.setdefault(g["matrix"], []).append(g)
        for mat in by:
            gg = by[mat]
            print(
                "  %s n=%d rej=%.3f kept=%d gain_conflict=%d"
                % (
                    mat,
                    len(gg),
                    median([g["rollback"] for g in gg]),
                    sum(g["kept"] for g in gg),
                    sum(g["gain_conflict"] for g in gg),
                )
            )

    for P, mode in ((8, "groups8"), (32, "groups32")):
        ratios_z, ratios_p, ratios_m = [], [], []
        mats = []
        for r in rows:
            if "groups%d" % P in r.get("mode", "") and "star" not in r.get("mode", ""):
                if r["matrix"] not in mats:
                    mats.append(r["matrix"])
        n_bal = 0
        for mat in mats:
            got = balanced(rows, mat, lambda m, P=P: ("groups%d" % P) in m and "star" not in m)
            n_bal += len(got)
            cuts = [t[0] for t in got]
            if not cuts:
                continue
            med = median(cuts)
            if mat in zoltan:
                ratios_z.append(med / zoltan[mat])
            if mat in parkway:
                ratios_p.append(med / parkway[mat])
            if mat in mt:
                ratios_m.append(med / mt[mat])
        print(
            "  P=%d balanced_rows=%d geomean_z=%.3f geomean_p=%.3f geomean_mt=%.3f"
            % (P, n_bal, geomean(ratios_z), geomean(ratios_p), geomean(ratios_m))
        )


if __name__ == "__main__":
    main()

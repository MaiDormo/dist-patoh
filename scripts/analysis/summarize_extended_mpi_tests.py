#!/usr/bin/env python3
"""Summarize the extended local campaign."""
import csv
import os
import statistics
import sys

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.dirname(TESTDIR)
CSV = os.environ.get(
    "EXTENDED_CSV", os.path.join(REPO, "docs", "data", "extended_local_results.csv"))


def med(xs):
    xs = [x for x in xs if x != ""]
    return statistics.median(xs) if xs else None


def fmt(v, nd=0):
    if v is None:
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def main():
    rows = list(csv.DictReader(open(CSV)))
    for stage in "abcdefg":
        sr = [r for r in rows if r["stage"] == stage]
        if not sr:
            continue
        print(f"\n### stage {stage} ({len(sr)} runs)")
        if stage in ("a", "b", "d", "e"):
            groups = {}
            for r in sr:
                key = (r["name"], r["np"], r["k"], r["schema"], r["core"], r["extra"])
                groups.setdefault(key, []).append(r)
            print(f"{'case':28s} {'np':>2s} {'k':>2s} {'schema':9s} {'core':>4s} "
                  f"{'cut':>8s} {'range':>13s} {'imb':>7s} {'ms':>8s} {'ok':>3s}")
            for key, g in groups.items():
                cuts = [int(x["cut"]) for x in g if x["cut"]]
                imbs = [float(x["imb"]) for x in g if x["imb"]]
                mss = [int(x["ms_total"]) for x in g if x["ms_total"]]
                oks = sum(1 for x in g if x["ok"] == "1")
                rng = f"{min(cuts)}-{max(cuts)}" if cuts else "-"
                print(f"{key[0]:28s} {key[1]:>2s} {key[2]:>2s} {key[3]:9s} "
                      f"{key[4]:>4s} {fmt(med(cuts)):>8s} {rng:>13s} "
                      f"{fmt(med(imbs), 5):>7s} {fmt(med(mss)):>8s} "
                      f"{oks}/{len(g):<2d}")
        else:
            groups = {}
            for r in sr:
                key = (r["name"], r["np"])
                groups.setdefault(key, []).append(r)
            print(f"{'case':16s} {'np':>2s} {'n':>8s} {'cut':>8s} {'imb':>7s} "
                  f"{'ms':>8s} {'ms_coarsen':>10s} {'peak_MB':>8s} {'comm':>10s}")
            for key, g in groups.items():
                r = g[0]
                n = r["n"] or "-"
                cut = r["cut"] or "-"
                imb = r["imb"] or "-"
                ms = r["ms_total"] or "-"
                mc = r["ms_coarsen"] or "-"
                pb = int(r["peak_bytes"]) / 1e6 if r["peak_bytes"] else None
                ci = r["comm_ints"] or "-"
                print(f"{key[0]:16s} {key[1]:>2s} {n:>8s} {cut:>8s} {imb:>7s} "
                      f"{ms:>8s} {mc:>10s} {fmt(pb, 1):>8s} {ci:>10s}")


if __name__ == "__main__":
    main()

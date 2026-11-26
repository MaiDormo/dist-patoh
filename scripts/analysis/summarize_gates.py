#!/usr/bin/env python3
"""Tie bands from S0 and a per-idea gate verdict.

A family ratio uses the geometric mean of median(cut) / median(B0).
Graphs whose B0 median cut is 0 are printed and left out of the mean.
"""
import csv
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results_pipeline")

FAMILIES = {
    "structural": ["bcsstk13", "bcsstk15", "bcsstk16", "bcsstk17", "bcsstk25",
                   "bcsstk30", "cant", "consph", "shipsec1", "torso1"],
    "power": ["bcspwr10"],
    "circuit": ["circuit_4", "scircuit", "ASIC_320ks"],
    "road": ["luxembourg_osm", "usroads", "usroads-48"],
    "social": ["soc-Epinions1", "soc-LiveJournal1"],
    "coauthor": ["coAuthorsCiteseer", "coAuthorsDBLP"],
    "web": ["webbase-1M", "web-Google", "web-Stanford", "web-NotreDame"],
    "economics": ["g7jac200", "finan512", "mac_econ_fwd500"],
    "optimization": ["cont-300"],
    "other": ["sherman5", "psmigr_1"],
}
FAMILY_OF = {g: f for f, gs in FAMILIES.items() for g in gs}


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cuts(rows):
    out = {}
    times = {}
    for r in rows:
        try:
            c = int(float(r.get("cut", "-1")))
        except ValueError:
            continue
        if c < 0:
            continue
        name = r["matrix"]
        out.setdefault(name, []).append(c)
        try:
            times.setdefault(name, []).append(float(r.get("ms_total", "0")))
        except ValueError:
            pass
    return out, times


def geomean(xs):
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def bands(base_cuts):
    band = {}
    med = {}
    for name, cs in base_cuts.items():
        m = statistics.median(cs)
        med[name] = m
        if m <= 0 or len(cs) < 2:
            band[name] = 0.01
            continue
        q = statistics.quantiles(cs, n=4, method="inclusive")
        iqr = (q[2] - q[0]) / m
        band[name] = max(0.01, iqr)
    return med, band


def family_ratios(med_b, med_a):
    by = {}
    for name, b in med_b.items():
        if b <= 0 or name not in med_a:
            continue
        by.setdefault(FAMILY_OF.get(name, "other"), []).append(med_a[name] / b)
    return {f: geomean(v) for f, v in by.items()}


def quality(med_b, band, rows, label):
    ac, _ = cuts(rows)
    med_a = {n: statistics.median(v) for n, v in ac.items()}
    ratios = []
    worse = []
    for name, b in med_b.items():
        if b <= 0 or name not in med_a:
            continue
        r = med_a[name] / b
        ratios.append(r)
        if r > 1.0 + band.get(name, 0.01) + 1e-9:
            worse.append((FAMILY_OF.get(name, "other"), name, r))
    fam = family_ratios(med_b, med_a)
    fam_bad = [f for f, g in fam.items() if g > 1.0 + 0.01]
    # Family tie: a family fails only if its geomean is outside the loosest
    # member band. The quality rule uses "no family worse than the tie band",
    # so compare each family's geomean with the max band of its members.
    fam_band = {}
    for name, b in band.items():
        fam_band[FAMILY_OF.get(name, "other")] = max(
            fam_band.get(FAMILY_OF.get(name, "other"), 0.0), b)
    fam_fail = []
    for f, g in fam.items():
        if g > 1.0 + fam_band.get(f, 0.01) + 1e-9:
            fam_fail.append(f"{f}={g:.3f}")
    gm = geomean(ratios)
    print(f"\n{label}")
    print(f"  graphs={len(ratios)} geomean={gm:.4f} "
          f"family_outside_band={fam_fail or 'none'}")
    for f in sorted(fam):
        print(f"    {f:14s} {fam[f]:.4f}")
    if worse:
        worse.sort(key=lambda t: -t[2])
        print("  graphs outside their own band:")
        for fam_name, name, r in worse[:12]:
            print(f"    {name:20s} {fam_name:12s} {r:.3f}")
    return gm, fam_fail


def main():
    base_rows = load(os.path.join(RES, "s0_b0_k2.csv"))
    base_rows += load(os.path.join(RES, "s0_large_k2.csv"))
    if not base_rows:
        print("no S0 rows yet")
        return 1
    bc, bt = cuts(base_rows)
    med_b, band = bands(bc)
    print("tie bands (max of 1% and IQR/median):")
    for name in sorted(band):
        print(f"  {name:22s} median={med_b[name]:.1f} band={band[name]:.4f}")

    ideas = [
        ("t6_peel.csv", "T6a peel"),
        ("t6_cc64.csv", "T6b cc tau=64"),
        ("t6_cc256.csv", "T6b cc tau=256"),
        ("t6_cc1000.csv", "T6b cc tau=1000"),
        ("t6_slash.csv", "T6c slash"),
        ("t3_sync.csv", "T3 sync"),
        ("t2_oracle.csv", "T2 oracle (must match B0)"),
        ("t2_rating.csv", "T2 bloom rating"),
        ("t1_m8_natural_l4.csv", "T1 M8 natural L4"),
        ("t1_m8_random_l4.csv", "T1 M8 random L4"),
        ("t1_m8_slashburn_l4.csv", "T1 M8 slashburn L4"),
        ("t1_m8_prepart_l4.csv", "T1 M8 prepart L4"),
    ]
    for fn, label in ideas:
        rows = load(os.path.join(RES, fn))
        if rows:
            quality(med_b, band, rows, label)

    print("\nR schedule (geomean time ratio vs B0, cut geomean):")
    for sched in ("fine", "coarse"):
        for lim in (10000, 50000, 200000, 100000000):
            rows = load(os.path.join(RES, f"r_{sched}_{lim}.csv"))
            if not rows:
                continue
            ac, at = cuts(rows)
            med_a = {n: statistics.median(v) for n, v in ac.items()}
            ratios = [med_a[n] / med_b[n] for n in med_a if med_b.get(n, 0) > 0]
            tr = []
            for n, ts in at.items():
                if n in bt and bt[n]:
                    tr.append(statistics.median(ts) / statistics.median(bt[n]))
            print(f"  {sched:6s} {lim:10d} cut={geomean(ratios):.4f} "
                  f"time={geomean(tr):.3f}")

    print("\nT5 balance and cut vs direct:")
    for k in (8, 32):
        direct = load(os.path.join(RES, f"t5_k{k}_direct.csv"))
        if not direct:
            continue
        dc, _ = cuts(direct)
        dmed = {n: statistics.median(v) for n, v in dc.items()}
        for style in ("rb", "rb+kfm", "direct"):
            rows = load(os.path.join(RES, f"t5_k{k}_{style}.csv"))
            bad = 0
            total = 0
            ratios = []
            for r in rows:
                try:
                    imb = float(r.get("imbalance", "0"))
                    cut = int(float(r.get("cut", "-1")))
                except ValueError:
                    continue
                if cut < 0:
                    continue
                total += 1
                if imb > 0.05 + 1e-6:
                    bad += 1
                b = dmed.get(r["matrix"], 0)
                if style != "direct" and b > 0:
                    ratios.append(cut / b)
            print(f"  k={k} {style:8s} runs={total} unbalanced={bad} "
                  f"cut/direct={geomean(ratios):.4f}")
    dist_native(med_b, band, bc)
    return 0


# Distributed-native tests (eval_dist_native.sbatch). Each idea CSV is paired
# with the B0 rerun of the same job; the speed rule uses those times, the
# quality rule the S0 bands. "stage" is the column the idea replaces.
DN_IDEAS = [
    (["dn_community.csv", "dn_lj_community.csv"],
     ["dn_comm_b0rerun.csv", "dn_lj_comm_b0rerun.csv"],
     "S2 community coarsening", "ms_coarsen"),
    (["dn_diff4.csv", "dn_lj_diff4.csv"],
     ["dn_diff_b0rerun.csv", "dn_lj_diff_b0rerun.csv"],
     "S5 diffusion R=4", "ms_coarsen"),
    (["dn_diff8.csv"], ["dn_diff_b0rerun.csv"], "S5 diffusion R=8", "ms_coarsen"),
    (["dn_ranks8.csv", "dn_lj_ranks8.csv"],
     ["dn_ranks_b0rerun.csv", "dn_lj_comm_b0rerun.csv"],
     "S3 rank FM P=8 (1D)", "ms_refine"),
    (["dn_ranks32.csv", "dn_lj_ranks32.csv"],
     ["dn_ranks_b0rerun.csv", "dn_lj_comm_b0rerun.csv"],
     "S3 rank FM P=32 (1D)", "ms_refine"),
    (["dn_comm_ranks8.csv"], ["dn_commranks_b0rerun.csv"],
     "S3 rank FM P=8 (community)", "ms_refine"),
    (["dn_comm_ranks32.csv"], ["dn_commranks_b0rerun.csv"],
     "S3 rank FM P=32 (community)", "ms_refine"),
    (["flow_fm_k2.csv"], ["flow_b0rerun.csv"],
     "S4 flow after FM", "ms_refine"),
]
DN_RERUNS = ["dn_comm_b0rerun.csv", "dn_diff_b0rerun.csv", "dn_ranks_b0rerun.csv",
             "dn_commranks_b0rerun.csv", "dn_lj_comm_b0rerun.csv",
             "dn_lj_diff_b0rerun.csv", "flow_b0rerun.csv"]


def load_all(names):
    rows = []
    for fn in names:
        rows += load(os.path.join(RES, fn))
    return rows


def stage_medians(rows, col):
    out = {}
    for r in rows:
        try:
            if int(float(r.get("cut", "-1"))) < 0:
                continue
            out.setdefault(r["matrix"], []).append(float(r.get(col, "0")))
        except ValueError:
            continue
    return {n: statistics.median(v) for n, v in out.items()}


def speed(rows, base_rows, stage, med_b, band):
    """B0-rerun time / idea time, geomean over graphs with a positive B0 cut."""
    ac, _ = cuts(rows)
    med_a = {n: statistics.median(v) for n, v in ac.items()}
    tb = stage_medians(base_rows, "ms_total")
    ta = stage_medians(rows, "ms_total")
    sb = stage_medians(base_rows, stage)
    sa = stage_medians(rows, stage)
    whole, part = [], []
    for n in ta:
        if med_b.get(n, 0) <= 0 or n not in tb:
            continue
        if ta[n] > 0:
            whole.append(tb[n] / ta[n])
        if sa.get(n, 0) > 0 and sb.get(n, 0) > 0:
            part.append(sb[n] / sa[n])
    fam = family_ratios(med_b, med_a)
    fam_band = {}
    for name, b in band.items():
        f = FAMILY_OF.get(name, "other")
        fam_band[f] = max(fam_band.get(f, 0.0), b)
    in_band = all(g <= 1.0 + fam_band.get(f, 0.01) + 1e-9 for f, g in fam.items())
    gw, gp = geomean(whole), geomean(part)
    ok = in_band and gp >= 1.5 and gw >= 1.2
    print(f"  speed: whole={gw:.3f}x {stage}={gp:.3f}x families_in_band={in_band} "
          f"speed_rule={'PASS' if ok else 'FAIL'}")


def rank_fm_logs():
    tot = {}
    for fn in ("stderr_dn_ranks.log", "stderr_dn_comm-ranks.log",
               "stderr_dn_lj-ranks.log"):
        path = os.path.join(RES, fn)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                if not line.startswith("[rank-fm-total]"):
                    continue
                kv = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
                key = (fn, kv.get("P", "?"))
                a = tot.setdefault(key, [0, 0, 0, 0])
                a[0] += int(kv.get("proposed", 0))
                a[1] += int(kv.get("kept", 0))
                a[2] += int(kv.get("boundary", 0))
                a[3] += int(kv.get("frozen", 0))
    if not tot:
        return
    print("\nS3 rank FM rollback (1 - kept/proposed) and frozen boundary share:")
    for (fn, p), (prop, kept, bnd, frz) in sorted(tot.items()):
        rb = 1.0 - kept / prop if prop else 0.0
        fs = frz / bnd if bnd else 0.0
        print(f"  {fn:28s} P={p:3s} proposed={prop} kept={kept} "
              f"rollback={rb:.4f} frozen_share={fs:.4f}")


def census_summary():
    rows = load(os.path.join(RES, "dn_census.csv"))
    if not rows:
        return
    by = {}
    for r in rows:
        try:
            key = (r["matrix"], int(r["parts"]), int(r["tau"]))
            by.setdefault(key, {})[r["layout"]] = (
                int(r["cross_pins"]), float(r["max_over_avg"]))
        except (KeyError, ValueError):
            continue
    print("\nS2 census: community bins vs 1D (cross pins ratio geomean, "
          "graphs with community <= 1D, max/avg):")
    for parts in (8, 32):
        for tau in (16, 64, 512, 0):
            ratios, le, mo_c, mo_1 = [], 0, [], []
            n = 0
            for (m, p, t), lay in by.items():
                if p != parts or t != tau or "community" not in lay or "1d" not in lay:
                    continue
                n += 1
                c, mc = lay["community"]
                d, md = lay["1d"]
                if c <= d:
                    le += 1
                if c > 0 and d > 0:
                    ratios.append(c / d)
                mo_c.append(mc)
                mo_1.append(md)
            if n:
                print(f"  P={parts:2d} tau={tau:3d} graphs={n} cross_ratio={geomean(ratios):.3f} "
                      f"community<=1d={le}/{n} max/avg community={geomean(mo_c):.3f} "
                      f"1d={geomean(mo_1):.3f}")


def dist_native(med_b, band, bc):
    print("\nB0 reruns (cuts must equal S0 B0 seed by seed):")
    old = {}
    for r in load_all(["s0_b0_k2.csv", "s0_large_k2.csv"]):
        old[(r["matrix"], r["seed"])] = r["cut"]
    for fn in DN_RERUNS:
        rows = load(os.path.join(RES, fn))
        if not rows:
            continue
        diff = sorted({r["matrix"] for r in rows
                       if (r["matrix"], r["seed"]) in old
                       and old[(r["matrix"], r["seed"])] != r["cut"]})
        print(f"  {fn:28s} runs={len(rows)} differing={diff or 'none'}")
    for files, bases, label, stage in DN_IDEAS:
        rows = load_all(files)
        if not rows:
            continue
        quality(med_b, band, rows, label)
        base_rows = load_all(bases)
        if base_rows:
            speed(rows, base_rows, stage, med_b, band)
    rank_fm_logs()
    census_summary()


if __name__ == "__main__":
    sys.exit(main())

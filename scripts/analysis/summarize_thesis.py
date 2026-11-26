#!/usr/bin/env python3
"""Read thesis RESULT / LEVEL / SELFCHECK lines and print one decision per experiment."""

import csv
import glob
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOGDIR = os.path.join(ROOT, "test", "logs")
OUTDIR = os.path.join(ROOT, "test", "results_pipeline")

KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


def parse_kv(line):
    return {k: v for k, v in KV.findall(line)}


def num(row, key, default=None):
    raw = row.get(key)
    if raw is None or raw in ("", "-1"):
        return default
    try:
        if any(c in raw for c in ".eE"):
            return float(raw)
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return default


def experiment_of(path):
    base = os.path.basename(path)
    m = re.match(r"thesis-([a-z0-9]+)-\d+\.out$", base)
    return m.group(1) if m else "unknown"


def load():
    results, levels, checks, refs, tools, notes = [], [], [], [], [], []
    paths = sorted(glob.glob(os.path.join(LOGDIR, "thesis-*.out")))
    for path in paths:
        exp = experiment_of(path)
        with open(path, errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("RESULT "):
                    row = parse_kv(line)
                    row["experiment"] = exp
                    row["log"] = os.path.basename(path)
                    results.append(row)
                elif line.startswith("LEVEL "):
                    row = parse_kv(line)
                    row["experiment"] = exp
                    levels.append(row)
                elif line.startswith("SELFCHECK "):
                    row = parse_kv(line)
                    row["experiment"] = exp
                    checks.append(row)
                elif line.startswith("REF "):
                    row = parse_kv(line)
                    row["experiment"] = exp
                    refs.append(row)
                elif line.startswith("TOOL "):
                    row = parse_kv(line)
                    row["experiment"] = exp
                    tools.append(row)
                elif line.startswith(("NOTRUN ", "PLACEMENT ", "E8_VFOLD=", "E8BAND ",
                                      "CHECK_RC=", "MPI_FAIL", "BUILD_FAIL", "EXPERIMENT_DONE")):
                    notes.append((exp, line))
    return paths, results, levels, checks, refs, tools, notes


def write_csv(name, rows, fields):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, name)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def ok_rows(rows):
    return [r for r in rows if str(r.get("ok")) == "1" and str(r.get("balanced")) == "1"
            and str(r.get("fit", "1")) == "1"]


def median(xs):
    if not xs:
        return None
    return statistics.median(xs)


def iqr(xs):
    if len(xs) < 2:
        return 0
    s = sorted(xs)
    def q(p):
        i = (len(s) - 1) * p
        lo = int(math.floor(i))
        hi = int(math.ceil(i))
        return s[lo] if lo == hi else s[lo] * (hi - i) + s[hi] * (i - lo)
    return q(0.75) - q(0.25)


def geomean(xs):
    vals = [x for x in xs if x is not None and x > 0]
    if not vals:
        return None
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def group_median(rows, keyfn, field="cut"):
    buckets = {}
    for row in rows:
        buckets.setdefault(keyfn(row), []).append(row)
    out = {}
    for key, items in buckets.items():
        good = ok_rows(items)
        cuts = [num(r, field) for r in good]
        cuts = [c for c in cuts if c is not None and c >= 0]
        out[key] = {
            "n": len(items),
            "ok": len(good),
            "fail": len(items) - len(good),
            "median": median(cuts),
            "min": min(cuts) if cuts else None,
            "max": max(cuts) if cuts else None,
            "iqr": iqr(cuts) if cuts else None,
            "rows": good,
        }
    return out


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def decide_e0(checks, results, notes):
    e0_checks = [c for c in checks if c.get("experiment") == "e0"]
    e0_res = [r for r in results if r.get("experiment") == "e0"]
    bad_notes = [line for exp, line in notes if exp == "e0" and
                 (line.startswith("MPI_FAIL") or line.startswith("BUILD_FAIL")
                  or line.startswith("CHECK_RC=") and not line.endswith("=0"))]
    check_ok = bool(e0_checks) and all(str(c.get("ok")) == "1" for c in e0_checks)
    res_ok = bool(e0_res) and all(str(r.get("ok")) == "1" for r in e0_res)
    if check_ok and res_ok and not bad_notes:
        return ("E0: PASS self-check, projection, balance, and determinism; "
                f"{len(e0_res)} matrix runs balanced")
    why = []
    if not e0_checks:
        why.append("no SELFCHECK line")
    elif not check_ok:
        why.append("SELFCHECK failed " +
                   "; ".join(f"P={c.get('ranks')} ok={c.get('ok')} parity={c.get('parity')} "
                             f"impulse={c.get('impulse')} gain={c.get('gain')} "
                             f"project={c.get('project')} balance={c.get('balance')} "
                             f"det={c.get('determinism')}" for c in e0_checks))
    if not e0_res:
        why.append("no RESULT line")
    elif not res_ok:
        bad = [r for r in e0_res if str(r.get("ok")) != "1"]
        why.append("unbalanced or failed: " +
                   ", ".join(f"{r.get('name')}/P={r.get('ranks')}" for r in bad))
    if bad_notes:
        why.append("; ".join(bad_notes[:4]))
    return "E0: FAIL " + "; ".join(why)


def decide_e1(results, refs):
    rows = [r for r in results if r.get("experiment") == "e1"]
    rrefs = [r for r in refs if r.get("experiment") == "e1"]
    if not rows:
        return "E1: no results"
    by = group_median(rows, lambda r: (r.get("name"), r.get("coarsen")))
    ref_cuts = {}
    for row in rrefs:
        cut = num(row, "cut")
        if cut is None or cut < 0:
            continue
        ref_cuts.setdefault(row.get("name"), []).append(cut)
    ref_by = {name: {"median": median(cuts), "n": len(cuts)} for name, cuts in ref_cuts.items()}
    heavy_ratios, lsh_ratios, ldh_ratios = [], [], []
    bits = []
    names = sorted({k[0] for k in by})
    for name in names:
        href = ref_by.get(name, {}).get("median")
        heavy = by.get((name, "heavy"), {})
        lsh = by.get((name, "lsh"), {})
        ldh = by.get((name, "ldh"), {})
        def ratio(arm):
            if not arm or arm.get("median") is None or not href:
                return None
            return arm["median"] / href
        hr, lr, dr = ratio(heavy), ratio(lsh), ratio(ldh)
        if hr is not None:
            heavy_ratios.append(hr)
        if lr is not None:
            lsh_ratios.append(lr)
        if dr is not None:
            ldh_ratios.append(dr)
        bits.append(f"{name} heavy={fmt(heavy.get('median'), 1)}/{fmt(href, 1)}"
                    f"({fmt(hr)}) lsh={fmt(lsh.get('median'), 1)}({fmt(lr)}) "
                    f"ldh={fmt(ldh.get('median'), 1)}({fmt(dr)}) "
                    f"seeds={heavy.get('ok', 0)}/{lsh.get('ok', 0)}/{ldh.get('ok', 0)}")
    accept = heavy_ratios and max(heavy_ratios) <= 1.03
    if not heavy_ratios:
        heavy_line = "heavy-edge has no serial phg reference (generated graphs only)"
    elif accept:
        heavy_line = f"accept heavy-edge (max ratio {fmt(max(heavy_ratios))}, geomean {fmt(geomean(heavy_ratios))})"
    else:
        heavy_line = f"heavy-edge outside 3% (max ratio {fmt(max(heavy_ratios))}, geomean {fmt(geomean(heavy_ratios))})"
    if not lsh_ratios:
        lsh_line = "LSH not compared to phg"
    elif max(lsh_ratios) <= 1.03:
        lsh_line = f"keep LSH (max ratio {fmt(max(lsh_ratios))})"
    elif max(lsh_ratios) >= 1.10:
        lsh_line = f"drop LSH from the default (max ratio {fmt(max(lsh_ratios))} >= 1.10)"
    else:
        lsh_line = f"LSH between 3% and 10% (max ratio {fmt(max(lsh_ratios))}); not the default"
    return "E1: " + heavy_line + "; " + lsh_line + " | " + " ; ".join(bits)


def decide_e2(results):
    rows = [r for r in results if r.get("experiment") == "e2"]
    if not rows:
        return "E2: no results"
    by = group_median(rows, lambda r: (r.get("name"), num(r, "v_fold")))
    names = sorted({k[0] for k in by})
    bits = []
    for name in names:
        folds = sorted(k[1] for k in by if k[0] == name and k[1] is not None)
        series = [(f, by[(name, f)]) for f in folds if by[(name, f)].get("median") is not None]
        if not series:
            bits.append(f"{name}: no balanced cut")
            continue
        # Smallest fold at which every larger fold stays within 1% of this cut.
        chosen = series[-1][0]
        for i, (fold, info) in enumerate(series):
            base = info["median"]
            if base <= 0:
                continue
            if all(abs(series[j][1]["median"] - base) / base <= 0.01 for j in range(i, len(series))):
                chosen = fold
                break
        info = by[(name, chosen)]
        band = median([num(r, "band_bytes") for r in info["rows"] if num(r, "band_bytes") is not None])
        cross = "under 1.5 MB" if band is not None and band <= 1.5e6 else "above 1.5 MB"
        bits.append(f"{name}: smallest flat V_fold={chosen} cut={fmt(info['median'], 1)} "
                    f"band={fmt(band, 0)} ({cross})")
    return "E2: " + " ; ".join(bits)


def decide_e3(results):
    rows = [r for r in results if r.get("experiment") == "e3"]
    if not rows:
        return "E3: no results"
    by = group_median(rows, lambda r: (r.get("name"), r.get("refine")))
    # Time is not the cut field. Recompute from ok rows.
    bits = []
    for key in sorted(by):
        info = by[key]
        times = [num(r, "ms_total") for r in info["rows"] if num(r, "ms_total") is not None]
        bits.append(f"{key[0]}/{key[1]} cut={fmt(info['median'], 1)} "
                    f"ms={fmt(median(times), 0)} fail={info['fail']}")
    return "E3: " + " ; ".join(bits)


def decide_e4(results, notes):
    rows = [r for r in results if r.get("experiment") == "e4"]
    place = [line for exp, line in notes if exp == "e4x" and line.startswith("PLACEMENT")]
    if not rows and not place:
        return "E4: no results"
    by = group_median(rows, lambda r: num(r, "ranks"))
    bits = []
    for ranks in sorted(k for k in by if k is not None):
        info = by[ranks]
        times = [num(r, "ms_total") for r in info["rows"] if num(r, "ms_total") is not None]
        bits.append(f"P={ranks} cut={fmt(info['median'], 1)} ms={fmt(median(times), 0)} fail={info['fail']}")
    if place:
        bits.append(place[-1])
    else:
        bits.append("P=8 two-node placement was not run (no split/ssh retry)")
    return "E4: " + " ; ".join(bits)


def decide_e5(results):
    rows = [r for r in results if r.get("experiment") == "e5"]
    if not rows:
        return "E5: no results"
    by_name = {}
    for row in rows:
        by_name.setdefault(row.get("name"), row)
    bits = []
    stopped = None
    for name in sorted(by_name):
        row = by_name[name]
        bits.append(f"{name} fit={row.get('fit')} cut={row.get('cut')} "
                    f"ms={row.get('ms_total')} peak={row.get('peak_bytes')} ok={row.get('ok')}")
        if str(row.get("fit")) == "0" and stopped is None:
            stopped = name
    tail = f" stop at {stopped}" if stopped else " no scale was refused by the fit check"
    return "E5:" + tail + " | " + " ; ".join(bits)


def decide_e6(results):
    rows = [r for r in results if r.get("experiment") == "e6"]
    if not rows:
        return "E6: no results"
    by = group_median(rows, lambda r: r.get("seam"))
    full = by.get("full", {})
    bits = []
    for seam in ("full", "column", "seam"):
        info = by.get(seam)
        if not info:
            continue
        mig = median([num(r, "migrate") for r in info["rows"] if num(r, "migrate") is not None])
        frac = median([num(r, "seam_frac") for r in info["rows"] if num(r, "seam_frac") is not None])
        bits.append(f"{seam} cut={fmt(info['median'], 1)} seam_frac={fmt(frac, 3)} migrate={fmt(mig, 1)}")
    base = full.get("median")
    others = [by[s]["median"] for s in ("column", "seam") if s in by and by[s].get("median") is not None]
    if base is None or not others:
        verdict = "incomplete"
    elif base <= min(others):
        verdict = "1D wins, restriction stays off"
    else:
        verdict = "a 2x2 restriction cut is lower than 1D"
    return f"E6: {verdict} | " + " ; ".join(bits)


def decide_e7(results):
    rows = [r for r in results if r.get("experiment") == "e7"]
    if not rows:
        return "E7: no results"
    bits = []
    passed = True
    for row in rows:
        whole = str(row.get("hub_whole"))
        fit = str(row.get("fit"))
        good = whole == "0" and fit == "1" and str(row.get("ok")) == "1"
        if not good:
            passed = False
        bits.append(f"{row.get('name')} hub_whole={whole} max_net_stored={row.get('max_net_stored')} "
                    f"peak={row.get('peak_bytes')} ms={row.get('ms_total')} ok={row.get('ok')} fit={fit}")
    verdict = "PASS sharding (no rank stored a full hub)" if passed else "FAIL sharding"
    return f"E7: {verdict} | " + " ; ".join(bits)


def decide_e8(results, notes):
    rows = [r for r in results if r.get("experiment") == "e8"]
    vline = [line for exp, line in notes if exp == "e8" and line.startswith("E8_VFOLD=")]
    bline = [line for exp, line in notes if exp == "e8" and line.startswith("E8BAND")]
    if not rows:
        return "E8: no results"
    vfold = None
    if vline:
        vfold = num(parse_kv(vline[-1]), "E8_VFOLD")
    scoped = rows
    if vfold is not None:
        matched = [r for r in rows if num(r, "v_fold") == vfold]
        if matched:
            scoped = matched
    by = group_median(scoped, lambda r: r.get("refine"))
    def arm(name):
        info = by.get(name, {})
        times = [num(r, "ms_total") for r in info.get("rows", []) if num(r, "ms_total") is not None]
        bands = [num(r, "band_bytes") for r in info.get("rows", []) if num(r, "band_bytes") is not None]
        return info.get("median"), median(times), median(bands)
    fm_cut, fm_ms, fm_b = arm("fm")
    im_cut, im_ms, im_b = arm("impulse")
    band = fm_b or im_b
    if fm_ms and im_ms and band and fm_ms > 0:
        cross = band * (im_ms / fm_ms)
        cross_s = f"crossover band {cross:.0f} bytes if gather time scales linearly and impulse does not"
    else:
        cross_s = "crossover not computed"
    return (f"E8: v_fold={fmt(vfold, 0)} band={fmt(band, 0)} "
            f"fm cut={fmt(fm_cut, 1)} ms={fmt(fm_ms, 0)} "
            f"impulse cut={fmt(im_cut, 1)} ms={fmt(im_ms, 0)}; {cross_s}"
            + ((" | " + bline[-1]) if bline else ""))


def _csv_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def decide_e9(tools, notes):
    if not tools and not any(exp == "e9" for exp, _ in notes):
        return "E9: no results"
    installed = {}
    for row in tools:
        if row.get("experiment") != "e9":
            continue
        installed[row.get("name")] = row.get("status")
    bits = [f"{name}={status}" for name, status in sorted(installed.items())]
    for label, path, cut_key in (
        ("zoltan", "thesis_e9_zoltan.csv", "zoltan_cut"),
        ("parkway", "thesis_e9_parkway.csv", "parkway_cut"),
        ("patoh", "thesis_e9_patoh.csv", "patoh_cut"),
    ):
        data = _csv_rows(os.path.join(OUTDIR, path))
        cuts = []
        for row in data:
            try:
                c = int(float(row.get(cut_key, "-1")))
            except ValueError:
                c = -1
            if c >= 0:
                cuts.append(c)
        if data:
            bits.append(f"{label} matrices={len(data)} scored={len(cuts)} median_cut={fmt(median(cuts), 1)}")
    # KaHyPar lines are in the job log, not a CSV. Parse BASELINE is not the cut.
    return "E9: " + " ; ".join(bits)


def knob_of(row):
    bins = str(row.get("bins", "2"))
    fan = str(row.get("fanout", "1"))
    slack = str(row.get("slack", "1"))
    fb = str(row.get("fallback", "1"))
    iso = str(row.get("isolates", "1"))
    flow = str(row.get("flow", "1"))
    flags = {
        "bins": bins != "2",
        "fanout": fan != "1",
        "slack": slack != "1",
        "fallback": fb != "1",
        "isolates": iso != "1",
        "flow": flow != "1",
    }
    changed = [k for k, v in flags.items() if v]
    if not changed:
        return "default"
    if len(changed) == 1:
        return changed[0] + "-off" if changed[0] != "bins" else "bins3"
    return "other"


def decide_e10(results):
    rows = [r for r in results if r.get("experiment") == "e10"]
    if not rows:
        return "E10: no results"
    by = group_median(rows, lambda r: (r.get("name"), knob_of(r)))
    names = sorted({k[0] for k in by})
    drop, keep = [], []
    for name in names:
        base = by.get((name, "default"))
        if not base or base.get("median") is None:
            continue
        base_msg = median([num(r, "ghost_msgs") or 0 for r in base["rows"]])
        base_ints = median([num(r, "ints_sent") or 0 for r in base["rows"]])
        for key, info in by.items():
            if key[0] != name or key[1] == "default" or info.get("median") is None:
                continue
            msg = median([num(r, "ghost_msgs") or 0 for r in info["rows"]])
            ints = median([num(r, "ints_sent") or 0 for r in info["rows"]])
            same = (info["median"] == base["median"] and msg == base_msg and ints == base_ints)
            label = f"{name}:{key[1]}"
            (drop if same else keep).append(label)
    drop_s = ", ".join(drop) if drop else "none"
    keep_s = ", ".join(keep) if keep else "none"
    return f"E10: remove from default (no cut or message change): {drop_s}; keep: {keep_s}"


def main():
    paths, results, levels, checks, refs, tools, notes = load()
    os.makedirs(OUTDIR, exist_ok=True)
    result_fields = ["experiment", "log", "name", "k", "eps", "seed", "ranks", "cut", "imb",
                     "balanced", "n", "coarse_n", "v_fold", "coarsen", "refine", "seam",
                     "bins", "fanout", "slack", "fallback", "isolates", "flow", "rounds",
                     "ms_total", "ms_coarsen", "ms_fold", "ms_local", "ms_refine",
                     "max_pins", "max_net_stored", "peak_bytes", "band_bytes",
                     "ghost_msgs", "ints_sent", "migrate", "seam_frac", "hub_whole",
                     "fit", "hash", "ok"]
    level_fields = ["experiment", "name", "seed", "phase", "level", "n", "pins",
                    "cut_nets", "band_pins", "band_bytes", "cut", "ms"]
    write_csv("thesis_results.csv", results, result_fields)
    write_csv("thesis_levels.csv", levels, level_fields)
    write_csv("thesis_selfcheck.csv", checks,
              ["experiment", "ranks", "parity", "impulse", "gain", "project",
               "balance", "determinism", "ok"])
    write_csv("thesis_ref.csv", refs, ["experiment", "name", "seed", "mode", "cut", "ms", "rc"])
    lines = [
        decide_e0(checks, results, notes),
        decide_e1(results, refs),
        decide_e2(results),
        decide_e3(results),
        decide_e4(results, notes),
        decide_e5(results),
        decide_e6(results),
        decide_e7(results),
        decide_e8(results, notes),
        decide_e9(tools, notes),
        decide_e10(results),
    ]
    text = "\n".join(lines) + "\n"
    out = os.path.join(OUTDIR, "thesis_decisions.txt")
    with open(out, "w") as fh:
        fh.write(text)
    sys.stdout.write(text)
    print(f"logs={len(paths)} results={len(results)} wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()

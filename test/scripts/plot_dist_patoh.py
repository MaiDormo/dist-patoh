#!/usr/bin/env python3
"""Graphs for the distributed-PaToH CPU reference (test/apps/bench_dist_patoh).

Collects: end-to-end scaling (block/rmat x size), sketch thread scaling,
comm-byte breakdown, BFM activity trace, real-matrix points (consph/torso1).
Theta-sweep data is embedded (measured once via dbg_theta on block-4k).

Usage: python3 scripts/plot_dist_patoh.py [--outdir results_dist_patoh] [--skip-big]
Writes PNGs + results_dist_patoh.csv into <outdir>/ (default under test/).
"""
import csv
import os
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TESTDIR = os.path.dirname(HERE)
BIN = os.path.join(TESTDIR, "build", "bench_dist_patoh")

# Measured once on gen_block_diag(4000,8,10,0.01): LSH-only shrinkage + purity.
THETA_SWEEP = [
    # theta, shrink_r1, shrink_r2, purity_r1, purity_r2
    (1 / 16, 3.31, 1.08, 99.3, 99.4),
    (2 / 16, 2.07, 1.08, 99.5, 99.4),
    (3 / 16, 1.37, 1.06, 99.7, 99.3),
    (4 / 16, 1.13, 1.03, 99.7, 98.9),
    (6 / 16, 1.01, 1.00, 100.0, 100.0),
]

# T2 reconciler-candidacy counts on 400 J=0.5 pairs (F=8 sketches).
T2_FULL, T2_BAND, T2_VERIFIED = 3, 214, 204


def run(args, timeout=600, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    exe = [BIN] + args
    try:
        p = subprocess.run(exe, capture_output=True, text=True,
                           timeout=timeout, cwd=TESTDIR, env=env)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        print(f"WARN: {' '.join(exe)} exited {p.returncode}\n{p.stderr[-2000:]}",
              file=sys.stderr)
        return None
    return p.stdout + p.stderr


def parse_bench(out):
    """Yield dicts per matrix section."""
    secs, cur = [], None
    for line in out.splitlines():
        m = re.match(r"== (.+): \|V\|=(\d+) \|N\|=(\d+) pins=(\d+) ==", line)
        if m:
            cur = {"name": m.group(1), "n": int(m.group(2)),
                   "pins": int(m.group(4)), "sketch": {}, "phases": {}}
            secs.append(cur)
            continue
        m = re.match(r"\s+sketch th=(\d+)\s+[\d.]+ms Mpins/s=([\d.]+)", line)
        if m and cur is not None:
            cur["sketch"][int(m.group(1))] = float(m.group(2))
        m = re.match(r"\s+multilevel: cut=(\d+) imb=([\d.]+) bal=(\d) total=([\d.]+)ms",
                     line)
        if m and cur is not None:
            cur.update(cut=int(m.group(1)), imb=float(m.group(2)),
                       bal=int(m.group(3)), ms=float(m.group(4)))
        m = re.match(r"(distribute|shuffle|contract|init|frontier|reconcile|mirrors)"
                     r"\s+(\d+)", line)
        if m and cur is not None:
            cur["phases"][m.group(1)] = int(m.group(2))
        m = re.match(r"rounds=(\d+) per_move_msgs=(\d+) col_reduce=(\d+) "
                     r"mask_shipped=(\d+)", line)
        if m and cur is not None:
            cur.update(rounds=int(m.group(1)), pmove=int(m.group(2)),
                       colred=int(m.group(3)), maskship=int(m.group(4)))
    return secs


def parse_trace(out):
    lvls, bfms, inits = [], [], []
    for line in out.splitlines():
        m = re.match(r"\[lv\] n=(\d+)->(\d+)", line)
        if m:
            lvls.append((int(m.group(1)), int(m.group(2))))
        m = re.match(r"\[init\] n=(\d+) seeds=\d+ ([\d.]+)ms cut=(\d+)", line)
        if m:
            inits.append((int(m.group(1)), float(m.group(2)), int(m.group(3))))
        m = re.match(r"\[bfm\] lv=(\d+) n=(\d+) rounds=(\d+) moved=(\d+)", line)
        if m:
            bfms.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                         int(m.group(4))))
    return lvls, bfms, inits


def main():
    outdir = sys.argv[sys.argv.index("--outdir") + 1] \
        if "--outdir" in sys.argv else os.path.join(TESTDIR, "results_dist_patoh")
    skip_big = "--skip-big" in sys.argv
    reuse = sys.argv[sys.argv.index("--reuse") + 1] \
        if "--reuse" in sys.argv else None
    os.makedirs(outdir, exist_ok=True)
    all_secs = []

    if reuse:
        with open(os.path.join(reuse, "results_dist_patoh.csv")) as f:
            for r in csv.DictReader(f):
                try:
                    s = {"name": r["matrix"], "n": int(r["n"]),
                         "pins": int(r["pins"]),
                         "ms": float(r["total_ms"] or "nan"),
                         "cut": int(r["cut"] or -1),
                         "imb": float(r["imbalance"] or "nan"),
                         "rounds": int(r["rounds"] or 0),
                         "pmove": int(r["per_move_msgs"] or 0),
                         "colred": int(r["col_reduce"] or 0),
                         "maskship": int(r["mask_shipped"] or 0),
                         "sketch": {},
                         "phases": {k: int(r[k + "_B"] or 0) for k in
                                    ("shuffle", "contract", "init", "frontier",
                                     "reconcile", "mirrors")},
                         "sketch": {t: float(r[f"sk_th{t}"] or "nan")
                                    for t in (1, 2, 4, 8)
                                    if r.get(f"sk_th{t}")}}
                except (ValueError, KeyError):
                    continue
                all_secs.append(s)
        print(f"reused {len(all_secs)} rows from {reuse}")
    else:
        for n in (2000, 10000, 50000):
            out = run(["--mat", "block,rmat", "--n", str(n)], timeout=400)
            if out:
                all_secs.extend(parse_bench(out))
        out = run(["--mat", "block", "--n", "200000"], timeout=400)
        if out:
            all_secs.extend(parse_bench(out))
        if not skip_big:
            out = run(["--mat", "rmat", "--n", "200000"], timeout=480)
            if out:
                all_secs.extend(parse_bench(out))
            else:
                print("rmat-200k timed out; skipping that point")
        out = run(["--mat", "mesh,band,uniform", "--n", "50000"], timeout=400)
        if out:
            all_secs.extend(parse_bench(out))
        for mtx in ("third_party/matrices/consph.mtx",
                    "third_party/matrices/torso1.mtx"):
            out = run(["--mat", "none", "--mtx", mtx], timeout=400)
            if out:
                all_secs.extend(parse_bench(out))

    trace = run(["--mat", "rmat", "--n", "50000"], timeout=400,
                env_extra={"DIST_PATOH_TIME": "1"})
    lvls, bfms, inits = parse_trace(trace or "")

    # CSV
    with open(os.path.join(outdir, "results_dist_patoh.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "n", "pins", "total_ms", "cut", "imbalance",
                    "rounds", "per_move_msgs", "col_reduce", "mask_shipped",
                    "shuffle_B", "contract_B", "init_B", "frontier_B",
                    "reconcile_B", "mirrors_B",
                    "sk_th1", "sk_th2", "sk_th4", "sk_th8"])
        for s in all_secs:
            ph = s.get("phases", {})
            sk = s.get("sketch", {})
            w.writerow([s["name"], s["n"], s["pins"], s.get("ms", ""),
                        s.get("cut", ""), s.get("imb", ""), s.get("rounds", ""),
                        s.get("pmove", ""), s.get("colred", ""),
                        s.get("maskship", ""),
                        ph.get("shuffle", ""), ph.get("contract", ""),
                        ph.get("init", ""), ph.get("frontier", ""),
                        ph.get("reconcile", ""), ph.get("mirrors", ""),
                        sk.get(1, ""), sk.get(2, ""), sk.get(4, ""),
                        sk.get(8, "")])

    # 1. theta sweep
    th = [t[0] * 16 for t in THETA_SWEEP]
    fig, ax1 = plt.subplots()
    ax1.bar([x - 0.15 for x in th], [t[1] for t in THETA_SWEEP], width=0.3,
            label="shrink r=1")
    ax1.bar([x + 0.15 for x in th], [t[2] for t in THETA_SWEEP], width=0.3,
            label="shrink r=2")
    ax1.set_xlabel("theta (agreeing hashes of F=16)")
    ax1.set_ylabel("shrink factor per level")
    ax2 = ax1.twinx()
    ax2.plot(th, [t[3] for t in THETA_SWEEP], "o-", label="purity r=1")
    ax2.set_ylabel("block purity %")
    ax2.set_ylim(98, 100.5)
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    plt.title("LSH threshold sweep (block-4k): theta=2/16 is the knee")
    fig.savefig(os.path.join(outdir, "theta_sweep.png"), dpi=120)
    plt.close(fig)

    # 2. sketch thread scaling (largest runs carry the signal)
    fig, ax = plt.subplots()
    for s in all_secs:
        if s["n"] >= 50000 and len(s.get("sketch", {})) >= 3 and \
                "mtx" not in s["name"]:
            lab = f"{s['name']}-{s['n'] // 1000}k"
            xs = sorted(s["sketch"])
            ax.plot(xs, [s["sketch"][t] for t in xs], "o-", label=lab)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Mpins/s (pins x F)")
    ax.legend()
    plt.title("Weighted-sketch throughput vs threads")
    fig.savefig(os.path.join(outdir, "sketch_scaling.png"), dpi=120)
    plt.close(fig)

    # 3. end-to-end time vs n (log-log)
    fig, ax = plt.subplots()
    for name in ("block", "rmat"):
        pts = sorted((s["n"], s["ms"]) for s in all_secs
                     if s["name"] == name and "ms" in s)
        if pts:
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o-",
                      label=name)
    ax.set_xlabel("n verts")
    ax.set_ylabel("multilevel bisection ms")
    ax.legend()
    plt.title("End-to-end time vs size (8 threads)")
    fig.savefig(os.path.join(outdir, "time_vs_n.png"), dpi=120)
    plt.close(fig)

    # 4. comm bytes stacked bar (50k synthetics + real matrices)
    def short(s):
        if "consph" in s["name"]:
            return "consph"
        if "torso1" in s["name"]:
            return "torso1"
        return f"{s['name']}-{s['n'] // 1000}k"
    picked = [s for s in all_secs
              if (s["name"] in ("block", "rmat") and s["n"] == 50000) or
              "mtx" in s["name"]]
    if picked:
        labels = [short(s) for s in picked]
        keys = ["shuffle", "contract", "init", "frontier", "reconcile",
                "mirrors"]
        bottom = [0] * len(picked)
        fig, ax = plt.subplots()
        for k in keys:
            vals = [s.get("phases", {}).get(k, 0) / 1e6 for s in picked]
            ax.bar(labels, vals, bottom=bottom, label=k)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_ylabel("MB (bulk supersteps)")
        ax.legend(fontsize=8)
        plt.xticks(rotation=15)
        plt.title("Bytes per phase (per_move_msgs=0 everywhere)")
        fig.savefig(os.path.join(outdir, "comm_bytes.png"), dpi=120,
                    bbox_inches="tight")
        plt.close(fig)

    # 5. BFM activity per level (rmat-50k trace)
    if bfms:
        bfms_sorted = sorted(bfms)
        fig, ax = plt.subplots()
        ax.bar([f"lv{b[0]}" for b in bfms_sorted],
               [b[3] for b in bfms_sorted])
        ax.set_xlabel("level (0 = finest)")
        ax.set_ylabel("moved verts")
        plt.title("BFM commits per level (rmat-50k: fine levels do the work)")
        fig.savefig(os.path.join(outdir, "bfm_depths.png"), dpi=120,
                    bbox_inches="tight")
        plt.close(fig)

    # 6. T2 candidacy recall
    fig, ax = plt.subplots()
    ax.bar(["full-8 match", "band-1 candid.", "verified"],
           [T2_FULL, T2_BAND, T2_VERIFIED])
    ax.set_ylabel("pairs of 400 (J=0.5)")
    plt.title("Banding + verify vs full equality (theory: 1.6 / 200 / 188)")
    fig.savefig(os.path.join(outdir, "banding_recall.png"), dpi=120)
    plt.close(fig)

    print(f"wrote {len(all_secs)} rows + 6 PNGs to {outdir}")
    for s in all_secs:
        print(f"  {s['name'][:28]:28s} n={s['n']:>7} ms={s.get('ms', float('nan')):>9} "
              f"cut={s.get('cut', '-'):>7} bal={s.get('bal', '-')}")


if __name__ == "__main__":
    main()

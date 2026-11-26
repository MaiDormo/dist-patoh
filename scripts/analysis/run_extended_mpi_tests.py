#!/usr/bin/env python3
"""Extended local test campaign for the MPI partitioner.

Stages:
  a: P=8, k=2 confirmation on the main families
  b: k=4 / k=8 scaling on the main families
  c: synthetic rmat / random / hub scaling
  d: held-out structural matrices (bcsstk15/16/18)
  e: tight-balance and random-weight edge cases
  f: k=8 with the larger core on the unstable graphs
  g: denser RMAT (avg 32) for meaningful cut numbers

Resumable: rerunning a stage skips cases already present in the CSV.
Override paths with EVAL_DIST_MPI, MATRIX_DIR, REORDER_DIR, and
EXTENDED_OUT.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _first_dir(env, candidates):
    value = os.environ.get(env)
    if value:
        return value
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return candidates[0]


BIN = os.environ.get(
    "EVAL_DIST_MPI", os.path.join(TESTDIR, "build", "local-mpi", "eval_dist_mpi"))
MAT = _first_dir("MATRIX_DIR", [
    os.path.join(TESTDIR, "third_party", "matrices"),
    "/home/elia/university/thesis/test/third_party/matrices",
])
REORDER = _first_dir("REORDER_DIR", [
    os.path.join(os.path.dirname(TESTDIR), "reorder", "datasets"),
    "/home/elia/university/thesis/reorder/datasets",
])
OUT = os.environ.get("EXTENDED_OUT", "/tmp/opencode/extended_results.csv")

FIELDS = [
    "stage", "name", "np", "k", "eps", "seed", "schema", "core", "extra",
    "cut", "imb", "balanced", "ok", "n", "coarse_n", "ms_total",
    "ms_coarsen", "ms_refine", "peak_bytes", "comm_ints", "status",
]

BASE = [
    "--v-fold", "320", "--coarsen", "agg", "--refine", "fm", "--flow", "0",
    "--tau-net", "64", "--hub-cap", "64", "--cmax-mode", "level",
    "--merge-frac", "0.6", "--hub-fallback", "0", "--node-size", "4",
    "--node-local-rounds", "2",
]


def case(stage, name, np, k=2, eps=0.05, seeds=1, schema="owner",
         core=320, extra=(), mtx=None, synthetic=None, scale=16,
         hub_pins=0, degree=0, avg=8):
    return dict(stage=stage, name=name, np=np, k=k, eps=eps, seeds=seeds,
                schema=schema, core=core, extra=list(extra), mtx=mtx,
                synthetic=synthetic, scale=scale, hub_pins=hub_pins,
                degree=degree, avg=avg)


def build_cases(stage):
    wg = f"{MAT}/web-Google.mtx"
    t1 = f"{MAT}/torso1.mtx"
    cant = f"{REORDER}/cant/cant.mtx"
    b30 = f"{REORDER}/bcsstk30/bcsstk30.mtx"
    wb = f"{REORDER}/webbase-1M/webbase-1M.mtx"
    yt = f"{MAT}/com-youtube.mtx"

    if stage == "a":
        return [
            case("a", "web-Google", 8, seeds=3, mtx=wg),
            case("a", "web-Google-twostage", 8, seeds=3, schema="twostage", mtx=wg),
            case("a", "torso1", 8, seeds=3, mtx=t1),
            case("a", "torso1-twostage", 8, seeds=3, schema="twostage", mtx=t1),
            case("a", "bcsstk30-core640", 8, seeds=3, core=640, mtx=b30),
            case("a", "bcsstk30-core320", 8, seeds=3, core=320, mtx=b30),
            case("a", "bcsstk30-buckets8", 8, seeds=3, core=640,
                 extra=["--score-buckets", "8"], mtx=b30),
            case("a", "cant", 8, seeds=3, mtx=cant),
            case("a", "webbase-1M", 8, seeds=1, mtx=wb),
            case("a", "com-youtube-spoke", 8, seeds=1,
                 extra=["--spoke-contract", "1"], mtx=yt),
        ]
    if stage == "b":
        return [
            case("b", "web-Google-k4", 4, k=4, seeds=3, mtx=wg),
            case("b", "web-Google-k8", 4, k=8, seeds=2, mtx=wg),
            case("b", "cant-k4", 4, k=4, seeds=3, mtx=cant),
            case("b", "cant-k8", 4, k=8, seeds=2, mtx=cant),
            case("b", "bcsstk30-k4", 4, k=4, seeds=3, mtx=b30),
            case("b", "bcsstk30-k8", 4, k=8, seeds=2, mtx=b30),
            case("b", "torso1-k4", 4, k=4, seeds=3, mtx=t1),
            case("b", "torso1-k8", 4, k=8, seeds=2, mtx=t1),
            case("b", "cant-k8-p8", 8, k=8, seeds=1, mtx=cant),
            case("b", "web-Google-k4-p8", 8, k=4, seeds=1, mtx=wg),
        ]
    if stage == "c":
        cases = []
        for scale in (16, 18, 20):
            for np in (4, 8):
                cases.append(case("c", f"rmat{scale}", np, synthetic="rmat",
                                  scale=scale, seeds=1))
        for n, tag in ((100000, "100k"), (400000, "400k"), (1000000, "1M")):
            for np in (4, 8):
                cases.append(case("c", f"random{tag}", np, synthetic="random",
                                  scale=n, seeds=1))
        for hp, deg, tag in ((200000, 20000, "200k"), (1000000, 100000, "1M")):
            for np in (4, 8):
                cases.append(case("c", f"hub{tag}", np, synthetic="hub",
                                  hub_pins=hp, degree=deg, seeds=1))
        return cases
    if stage == "d":
        return [
            case("d", "bcsstk15", 4, seeds=3, mtx=f"{MAT}/bcsstk15.mtx"),
            case("d", "bcsstk16", 4, seeds=3, mtx=f"{MAT}/bcsstk16.mtx"),
            case("d", "bcsstk18", 4, seeds=3, mtx=f"{MAT}/bcsstk18.mtx"),
        ]
    if stage == "e":
        return [
            case("e", "cant-tight-random", 4, eps=0.001, seeds=1, mtx=cant,
                 extra=["--weights", "random"]),
            case("e", "cant-k8-random", 4, k=8, eps=0.10, seeds=1, mtx=cant,
                 extra=["--weights", "random"]),
            case("e", "hub-random", 4, synthetic="hub", hub_pins=20000,
                 degree=2000, seeds=1, extra=["--weights", "random"]),
            case("e", "rmat18-tight", 4, synthetic="rmat", scale=18,
                 eps=0.001, seeds=1),
        ]
    if stage == "g":
        return [
            case("g", "rmat18-avg32", 4, synthetic="rmat", scale=18,
                 avg=32, seeds=1),
            case("g", "rmat18-avg32-p8", 8, synthetic="rmat", scale=18,
                 avg=32, seeds=1),
            case("g", "rmat20-avg32", 4, synthetic="rmat", scale=20,
                 avg=32, seeds=1),
        ]
    if stage == "f":
        return [
            case("f", "torso1-k8-core640", 4, k=8, seeds=3, core=640, mtx=t1),
            case("f", "bcsstk30-k8-core640", 4, k=8, seeds=3, core=640, mtx=b30),
            case("f", "web-Google-k8-core640", 4, k=8, seeds=2, core=640, mtx=wg),
        ]
    raise SystemExit(f"unknown stage {stage}")


def load_done():
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for r in csv.DictReader(f):
                done.add((r["stage"], r["name"], r["np"], r["k"], r["seed"]))
    return done


def parse(line):
    d = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            d[k] = v
    return d


def run_one(c, seed):
    cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(c["np"]),
           BIN, "--name", c["name"], "--k", str(c["k"]), "--eps", str(c["eps"]),
           "--seed", str(seed), "--seeds", "1", "--core", str(c["core"]),
           "--schema", c["schema"]] + BASE + c["extra"]
    if c["synthetic"]:
        cmd += ["--synthetic", c["synthetic"], "--scale", str(c["scale"]),
                "--avg", str(c["avg"])]
        if c["synthetic"] == "hub":
            cmd += ["--hub-pins", str(c["hub_pins"]), "--degree", str(c["degree"])]
    else:
        cmd += ["--mtx", c["mtx"]]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, env=env)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, err, rc = e.stdout or "", e.stderr or "", 124
    wall = time.monotonic() - t0
    rec = {k: "" for k in FIELDS}
    rec.update(stage=c["stage"], name=c["name"], np=c["np"], k=c["k"],
               eps=c["eps"], seed=seed, schema=c["schema"], core=c["core"],
               extra=" ".join(c["extra"]), status=f"rc={rc}")
    for line in out.splitlines():
        if not line.startswith("RESULT "):
            continue
        d = parse(line)
        for key in ("cut", "imb", "balanced", "ok", "n", "coarse_n",
                    "ms_total", "ms_coarsen", "ms_refine", "peak_bytes",
                    "comm_ints"):
            rec[key] = d.get(key, "")
        rec["status"] = f"ok ({wall:.0f}s)" if rc == 0 else f"rc={rc} ({wall:.0f}s)"
    if rc != 0:
        tail = (err or "").strip().splitlines()[-2:]
        print(f"FAIL {c['name']} np={c['np']} k={c['k']} seed={seed} "
              f"rc={rc} {tail}", flush=True)
    else:
        print(f"{c['name']:24s} np={c['np']} k={c['k']} seed={seed} "
              f"cut={rec['cut']:>8s} imb={rec['imb']:>8s} "
              f"ms={rec['ms_total']:>7s} coarse={rec['coarse_n']:>7s}",
              flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list("abcdefg"))
    args = ap.parse_args()
    cases = build_cases(args.stage)
    done = load_done()
    new = not os.path.exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for c in cases:
            for seed in range(1, c["seeds"] + 1):
                key = (c["stage"], c["name"], str(c["np"]), str(c["k"]), str(seed))
                if key in done:
                    print(f"SKIP {c['name']} seed={seed}", flush=True)
                    continue
                rec = run_one(c, seed)
                w.writerow(rec)
                f.flush()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ablate KaHyPar and Mt-KaHyPar on the full web graphs.

Derives each KaHyPar INI from km1_kKaHyPar_sea20.ini and runs it through
oracle_coarsest.py on a hypergraph dumped by eval_pipeline (no coarsening).
Mt-KaHyPar presets are default, quality, and highest_quality.

One CSV row per run. Timeouts and crashes are rows, not exceptions that
abort the batch.

  reference_ablation.py --out results_pipeline/ablation_web.csv
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import time

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
TESTDIR = os.path.dirname(os.path.dirname(SCRIPTDIR))
ROOT = os.path.dirname(TESTDIR)
BASE_INI = os.path.join(TESTDIR, "third_party", "kahypar_config",
                        "km1_kKaHyPar_sea20.ini")
PYTHON = os.path.join(TESTDIR, "venv_baselines", "bin", "python")
ORACLE = os.path.join(SCRIPTDIR, "oracle_coarsest.py")
PIPELINE = os.path.join(TESTDIR, "build-scale-cuda", "eval_pipeline")
MATRICES = os.path.join(TESTDIR, "third_party", "matrices")

KAHYPAR_VARIANTS = ("full", "noref", "fmonly", "nocomm", "nolarge", "nosparse")
MT_PRESETS = ("default", "quality", "highest_quality")

# web-Google KaHyPar is about 71 min; the plan gives it 2 h. webbase-1M is
# about 103 s. One hour covers a slow variant without letting a hang consume
# the whole allocation.
TIMEOUT_S = {
    "web-Google": 2 * 3600,
    "webbase-1M": 3600,
}


def set_key(text, key, value):
    """Replace an exact key= line. Do not touch a longer key with this prefix."""
    prefix = key + "="
    found = False
    out = []
    for line in text.splitlines():
        body = line.split("#", 1)[0].strip()
        if body.startswith(prefix):
            out.append(f"{key}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{key}={value}")
    return "\n".join(out) + "\n"


def variant_ini(base_text, name):
    text = base_text
    if name == "full":
        return text
    if name == "noref":
        return set_key(text, "r-type", "do_nothing")
    if name == "fmonly":
        return set_key(text, "r-type", "kway_fm_km1")
    if name == "nocomm":
        for key in ("p-detect-communities", "p-detect-communities-in-ip",
                    "c-rating-use-communities", "i-c-rating-use-communities"):
            text = set_key(text, key, "false")
        return text
    if name == "nolarge":
        # Read the removal keys and turn every one of them off: nothing is
        # large, the graph is always "small enough" to skip removal, the pin
        # budget is zero, and coarsening has no cmaxnet cutoff.
        for key, value in (
            ("p-large-he-threshold", "2147483647"),
            ("p-smallest-maxnet-threshold", "2147483647"),
            ("p-maxnet-removal-factor", "0"),
            ("cmaxnet", "2147483647"),
        ):
            text = set_key(text, key, value)
        return text
    if name == "nosparse":
        return set_key(text, "p-use-sparsifier", "false")
    raise SystemExit(f"unknown variant {name}")


def run_captured(cmd, timeout, env=None):
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out or "", err or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        out, err = proc.communicate()
        return -1, out or "", err or "", True


def dump_hypergraph(pipeline, mtx, hgr, timeout):
    if os.path.isfile(hgr) and os.path.getsize(hgr) > 0:
        return True, "reused"
    env = os.environ.copy()
    env["DIST_PATOH_DUMP_COARSEST"] = hgr
    env["DIST_PATOH_DUMP_EXIT"] = "1"
    env.setdefault("OMP_NUM_THREADS", "8")
    # coarsen-to above |V| and frac 0: the dump is the original hypergraph.
    cmd = [pipeline, "--mtx", mtx, "--k", "2", "--seed", "0",
           "--mode", "classic", "--coarsen-to", "100000000",
           "--coarsen-frac", "0"]
    rc, out, err, timed = run_captured(cmd, timeout, env)
    ok = os.path.isfile(hgr) and os.path.getsize(hgr) > 0 and not timed and rc == 0
    tail = (err or out)[-400:]
    return ok, f"rc={rc} timeout={timed} {tail}"


def parse_oracle(text):
    m = re.search(
        r"kahypar: cut=(-?\d+) metric=(-?\d+) imb=([\d.eE+-]+) ms=([\d.]+)",
        text)
    if not m:
        return None
    return {
        "cut": int(m.group(1)),
        "imb": float(m.group(3)),
        "ms": float(m.group(4)),
    }


def worker_kahypar(args):
    with open(BASE_INI) as f:
        base = f.read()
    ini_path = os.path.join(args.work, f"{args.variant}.ini")
    os.makedirs(args.work, exist_ok=True)
    with open(ini_path, "w") as f:
        f.write(variant_ini(base, args.variant))
    part = os.path.join(args.work, f"{args.graph}.{args.variant}.part")
    cmd = [PYTHON, ORACLE, "--hgr", args.hgr, "--part", part,
           "--k", "2", "--eps", "0.05", "--seed", str(args.seed),
           "--ini", ini_path]
    t0 = time.time()
    rc, out, err, timed = run_captured(cmd, args.timeout)
    wall = (time.time() - t0) * 1000.0
    if timed:
        print(f"{args.graph},{args.variant},kahypar,-1,0,{wall:.0f},timeout,{args.seed}",
              flush=True)
        return 0
    parsed = parse_oracle(out + "\n" + err)
    if rc != 0 or parsed is None:
        tail = (err or out)[-300:].replace("\n", " ")
        print(f"{args.graph},{args.variant},kahypar,-1,0,{wall:.0f},error,{args.seed}",
              flush=True)
        print(f"error {args.graph} {args.variant}: {tail}", file=sys.stderr)
        return 0
    print(f"{args.graph},{args.variant},kahypar,{parsed['cut']},{parsed['imb']:.6f},"
          f"{parsed['ms']:.0f},ok,{args.seed}", flush=True)
    return 0


def worker_mt(args):
    # hwloc inside Mt-KaHyPar reports 0 PUs under this Slurm cgroup and then
    # clamps the thread count to 0, which aborts in TBB. Allow the full mask
    # before the extension is imported.
    os.environ["HWLOC_ALLOW"] = "all"
    os.environ["HWLOC_COMPONENTS"] = "x86,linux"
    threads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    os.environ["TBB_NUM_THREADS"] = str(threads)
    sys.path.insert(0, SCRIPTDIR)
    from oracle_coarsest import load_hmetis, weighted_imbalance
    import mtkahypar
    preset = {
        "default": mtkahypar.PresetType.DEFAULT,
        "quality": mtkahypar.PresetType.QUALITY,
        "highest_quality": mtkahypar.PresetType.HIGHEST_QUALITY,
    }[args.variant]
    t0 = time.time()
    try:
        n, m, indices, pins, edge_weights, node_weights = load_hmetis(args.hgr)
        nets = [pins[indices[e]:indices[e + 1]] for e in range(m)]
        init = mtkahypar.initialize(threads)
        mtkahypar.set_seed(args.seed)
        ctx = init.context_from_preset(preset)
        ctx.set_partitioning_parameters(2, 0.05, mtkahypar.Objective.KM1)
        hg = init.create_hypergraph(ctx, n, m, nets, node_weights, edge_weights)
        phg = hg.partition(ctx)
        labels = [phg.block_id(v) for v in range(n)]
        cut = int(phg.km1())
        imb = weighted_imbalance(node_weights, labels, 2)
        ms = (time.time() - t0) * 1000.0
        print(f"{args.graph},{args.variant},mtkahypar,{cut},{imb:.6f},{ms:.0f},ok,{args.seed}",
              flush=True)
    except Exception as exc:  # noqa: BLE001 - one failed preset must not kill the batch
        ms = (time.time() - t0) * 1000.0
        print(f"{args.graph},{args.variant},mtkahypar,-1,0,{ms:.0f},error,{args.seed}",
              flush=True)
        print(f"error {args.graph} {args.variant}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
    return 0


def emit_row(out_path, line):
    with open(out_path, "a") as f:
        f.write(line.rstrip() + "\n")
    print(line.rstrip(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="")
    ap.add_argument("--graphs", default="webbase-1M,web-Google")
    ap.add_argument("--pipeline", default=PIPELINE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worker", choices=("kahypar", "mtkahypar"))
    ap.add_argument("--variant", default="")
    ap.add_argument("--graph", default="")
    ap.add_argument("--hgr", default="")
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    if args.worker == "kahypar":
        return worker_kahypar(args)
    if args.worker == "mtkahypar":
        return worker_mt(args)

    work = args.work or os.path.join(os.path.dirname(args.out), "ablation_work")
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("matrix,variant,tool,cut,imbalance,ms,status,seed\n")

    graphs = [g.strip() for g in args.graphs.split(",") if g.strip()]
    for graph in graphs:
        mtx = os.path.join(MATRICES, graph + ".mtx")
        hgr = os.path.join(work, graph + ".hgr")
        timeout = TIMEOUT_S.get(graph, 3600)
        print(f"=== dump {graph}", flush=True)
        if not os.path.isfile(mtx):
            emit_row(args.out, f"{graph},dump,eval_pipeline,-1,0,0,error,{args.seed}")
            continue
        ok, info = dump_hypergraph(args.pipeline, mtx, hgr, timeout=1800)
        print(f"dump {graph}: {ok} {info}", flush=True)
        if not ok:
            emit_row(args.out, f"{graph},dump,eval_pipeline,-1,0,0,error,{args.seed}")
            continue
        runs = [("kahypar", v) for v in KAHYPAR_VARIANTS]
        runs += [("mtkahypar", v) for v in MT_PRESETS]
        for tool, variant in runs:
            print(f"=== {graph} {tool} {variant}", flush=True)
            cmd = [PYTHON, os.path.abspath(__file__),
                   "--worker", tool, "--variant", variant, "--graph", graph,
                   "--hgr", hgr, "--work", work, "--seed", str(args.seed),
                   "--timeout", str(timeout), "--out", args.out]
            rc, out, err, timed = run_captured(cmd, timeout + 120)
            line = ""
            for raw in (out or "").splitlines():
                if raw.startswith(graph + ","):
                    line = raw
            if timed or not line:
                status = "timeout" if timed else "error"
                line = f"{graph},{variant},{tool},-1,0,0,{status},{args.seed}"
                if err:
                    print(err[-500:], file=sys.stderr)
            emit_row(args.out, line)
            if rc not in (0, None) and not timed:
                print(f"worker exit {rc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

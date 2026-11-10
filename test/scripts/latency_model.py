#!/usr/bin/env python3
"""2-node communication model from H0 alpha/beta, S0 level sizes and T4 counts.

A transfer of B bytes costs alpha + B / beta. The fold point is the finest
level whose modelled all-gather of the boundary still exceeds 10% of the
measured refine time. NVSHMEM and CUDA-graph upper bounds are
rounds * (nccl_alpha - other_alpha). Nothing is built from this script.
"""
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HW = os.path.join(ROOT, "results_hw")
RES = os.path.join(ROOT, "results_pipeline")


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def alpha_beta(path):
    """Smallest-message latency (us) and large-message GB/s, per kind."""
    found = {}
    for r in rows(path):
        kind = r.get("kind") or r.get("Kind") or ""
        try:
            nbytes = float(r.get("bytes", "0"))
            us = float(r.get("us", "-1"))
        except ValueError:
            continue
        if us < 0:
            continue
        slot = found.setdefault(kind, {"small": None, "big": None})
        if slot["small"] is None or nbytes < slot["small"][0]:
            slot["small"] = (nbytes, us)
        if slot["big"] is None or nbytes > slot["big"][0]:
            gbps = 0.0
            note = r.get("note", "")
            if "gbps=" in note:
                try:
                    gbps = float(note.split("gbps=")[1].split(",")[0])
                except ValueError:
                    gbps = 0.0
            if gbps <= 0 and us > 0:
                gbps = (nbytes / 1e9) / (us * 1e-6)
            slot["big"] = (nbytes, us, gbps)
    return found


def main():
    probes = sorted(glob.glob(os.path.join(HW, "h0_*.csv")))
    if not probes:
        print("no H0 csv yet")
        return 1
    channels = {}
    for path in probes:
        print(os.path.basename(path))
        for kind, slot in alpha_beta(path).items():
            if not slot["small"]:
                continue
            alpha = slot["small"][1]
            beta = slot["big"][2] if slot["big"] else 0
            channels[f"{os.path.basename(path)}:{kind}"] = (alpha, beta)
            print(f"  {kind:16s} alpha={alpha:.2f} us  beta={beta:.3f} GB/s "
                  f"(small {slot['small'][0]:.0f} B)")

    levels = rows(os.path.join(RES, "s0_levels.csv"))
    if not levels:
        print("no S0 level csv")
        return 0
    # A resident round moves a fixed top-K. Use the measured boundary as an
    # upper bound on the payload: 8 bytes per boundary vertex.
    print("\nmodelled one-round time at the finest logged refine row")
    by_graph = {}
    for r in levels:
        if r.get("kind") not in ("1", "refine"):
            continue
        by_graph.setdefault(r["matrix"], []).append(r)
    nccl = next(((a, b) for k, (a, b) in channels.items() if "nccl" in k), None)
    p2p = next(((a, b) for k, (a, b) in channels.items() if "p2p" in k), None)
    for name, rs in sorted(by_graph.items()):
        fine = max(rs, key=lambda r: int(float(r.get("n", "0") or 0)))
        boundary = int(float(fine.get("boundary", "0") or 0))
        refine_ms = float(fine.get("refine_ms", "0") or 0)
        payload = max(8, boundary * 8)
        if not nccl or nccl[1] <= 0:
            continue
        us = nccl[0] + (payload / 1e9) / nccl[1] * 1e6
        share = (us / 1000.0) / refine_ms if refine_ms > 0 else float("inf")
        print(f"  {name:22s} boundary={boundary:8d} payload={payload/1e6:.2f} MB "
              f"nccl={us:.1f} us refine={refine_ms:.1f} ms share={share:.4f}")
    if nccl and p2p:
        delta = max(0.0, nccl[0] - p2p[0])
        print(f"\nNVSHMEM/P2P upper bound per round: {delta:.2f} us "
              f"(nccl alpha {nccl[0]:.2f} - p2p alpha {p2p[0]:.2f})")
        print("A round that still has a host step cannot be a CUDA graph. "
              "The bound is the same delta times the round count.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

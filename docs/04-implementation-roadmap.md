# Implementation roadmap

v2-first policy for the distributed GPU PaToH thesis path. Detail: [`03-distributed-gpu-patoh.md`](03-distributed-gpu-patoh.md), PDF handout.

## Done (CPU reference — this pass)

```text
Phase 0–2 on test/src/dist_patoh/
```

- **v2 defaults:** netmatch coarsen, stall_frac 0.77, jet keep-best, optional strict LSH duplicate pre-pass, balance-aware \(c_{\max}\) (`cap_alpha`).
- **v1 ablation:** `--profile v1` / `--coarsen lsh --jet-keepbest 0 --stall-frac 0.98`.
- **Oracle:** `check_dist_patoh` (incl. T33); CommLog accounting.
- **Layout:** 1D only (`px=1`). Host init unchanged.

## Next (not in this pass)

| Phase | Goal |
|---|---|
| 3 | Single-node multi-GPU bisection: CUDA kernels for gains / impulse / prefix / commit; same invariants vs CPU oracle |
| 4 | Latency metrics: collectives/round, GPU idle, event-routing fan-out |
| 5 | Direct k-way keep-best + sparse reconcile memory |
| 6 | Rank folding as \|V\| shrinks |
| 7 | Localized FM on finest levels |
| 8 | Multi-node fabric |
| 9 | 2D / \(P_x>1\) only after reconcile has row communication |

## Non-goals until Phase 3+

True 2D layout, shared-memory one-seed-per-SM init for large \(H_m\), per-move sync, distributed frontier sort, rewriting into a new top-level tree.

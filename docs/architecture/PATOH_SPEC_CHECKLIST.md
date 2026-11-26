# Dist-PaToH measured facts

Design: [`docs/03-distributed-gpu-patoh.md`](../docs/03-distributed-gpu-patoh.md). Roadmap: [`docs/04-implementation-roadmap.md`](../docs/04-implementation-roadmap.md).

## Defaults (adaptive)

| Knob | Default | Notes |
|---|---|---|
| `--profile` | `adaptive` | `v1` / `v2` (`v2-fixed`) ablations |
| probe | on for adaptive | `structured` if `dup_rate≥0.15` or (`avg_deg≥20` ∧ `dup_rate≥0.05`) |
| structured preset | LSH, stage≤1, stall 0.98, `cap_alpha=0.7` | |
| irregular preset | netmatch + staged shrink 1–3, stall 0.95 | |
| `--frontier-cap` | `0` (unlimited) | irregular plan-2048 + rerank hurt rmat; CLI still available |
| `--jet-rerank` | `0` | |
| `--force-shrink-stage` | 1–3 | staged: singleton → stall-match → aggressive |

## Quality: v1 vs v2 vs adaptive (k=2, ε=0.05, seeds=32)

Logs: `results_dist_patoh_adaptive/`.

| Graph | profile | cut | init_cut | refine_drop | Hm | class | prefix | ms |
|---|---|---:|---:|---:|---:|---|---:|---:|
| block-50k | v1 | 399 | 621 | 222 | 2284 | irreg | 1.00 | 5541 |
| block-50k | v2 | **397** | 528 | 131 | **1645** | irreg | 0.92 | 13519 |
| block-50k | **adaptive** | **397** | 528 | 131 | **1645** | irreg | 0.92 | 9515 |
| rmat-50k | v1 | 548 | 4945 | 4397 | 21244 | irreg | 0.05 | 7656 |
| rmat-50k | v2 | **449** | 4569 | 4120 | **19707** | irreg | 0.12 | 13975 |
| rmat-50k | **adaptive** | **449** | 4569 | 4120 | **19707** | irreg | 0.12 | 11307 |
| consph | **v1** | **5422** | 8672 | 3250 | 5549 | struct | 0.46 | 4575 |
| consph | v2 | 5486 | 9100 | 3614 | **3975** | struct | 0.56 | 4956 |
| consph | adaptive | 5530 | 9996 | 3846 | **4165** | struct | 0.45 | 1352 |
| torso1 | **v1** | **1302** | 1563 | 261 | 27673 | irreg | 0.18 | 2931 |
| torso1 | v2 | 1545 | 1911 | 366 | 28583 | irreg | 0.35 | 5284 |
| torso1 | adaptive | 1545 | 1911 | 366 | 28583 | irreg | 0.35 | 6264 |

### Success vs plan targets
- **Adaptive consph ≤ v1+~2%:** 5530 vs 5422 (+2.0%) — on the band; beats blind netmatch when it was worse.
- **Adaptive rmat ≤430 or ~5% of v2:** matches v2 **449**, Hm ≲ 25k.
- **torso1:** matches this-run v2 (1545); still behind v1 1302 (classifier marks irregular → netmatch path).
- Stats expose `class`, `init_cut`, `refine_drop`, `merges=nm/fb/st`.

### What adaptive changes vs fixed v2
- Probe correctly labels consph structured / rmat irregular.
- Structured avoids full netmatch+stage-3 (faster on consph; cut near v1).
- Irregular reuses improved-v2 coarsen; refine knobs optional via CLI.

## Tests

`check_dist_patoh`: ALL PASS (incl. T33).

## Not covered

CUDA; \(P_x>1\); localized fine FM; learned classifier beyond fixed thresholds.

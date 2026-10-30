# Distributed GPU PaToH (plain English)

Companion to [`distributed-patoh-gpu-pseudocode.pdf`](../distributed-patoh-gpu-pseudocode.pdf). Status and numbers: [`test/PATOH_SPEC_CHECKLIST.md`](../test/PATOH_SPEC_CHECKLIST.md).

## Status

**CPU reference defaults to adaptive coarsening.** CUDA / multi-node are not done ([`04-implementation-roadmap.md`](04-implementation-roadmap.md)).

```text
adaptive (default): cheap probe → structured vs irregular preset → staged shrink → refine
v2 / v2-fixed:      --profile v2   (netmatch + force-shrink, no probe)
v1:                 --profile v1   (LSH-first, descent-only, no force-shrink)
```

## Narrative (false win → Hm fix → adaptive)

1. **Broken early v2:** `stall_frac=0.77` stopped after one weak level → fat Hm (rmat ~36k, torso1 ~50k). Host init on a near-fine graph looked like a cut win; it was not.
2. **Hm fix:** force-shrink (fallback + stall-match if shrink &lt; 1.5×) + `stall_frac=0.95` + softened dup pre-pass. rmat Hm ≈ v1; init_cut→final (e.g. 1907→430) shows refine moves the cut when Hm is sane.
3. **Adaptive:** one probe (`avg_deg`, LSH `dup_rate`) picks structured (LSH + stage-1 shrink) vs irregular (netmatch + staged shrink 1–3). Keeps irregular cut quality while pulling structured graphs back toward v1.

## Pipeline

```mermaid
flowchart TB
  Probe[cheap probe: deg, LSH dup rate] --> Pick{structured?}
  Pick -->|yes| Struct[LSH + stage-1 shrink]
  Pick -->|no| Irreg[netmatch + staged force-shrink]
  Struct --> Init[host init / log init_cut]
  Irreg --> Init
  Init --> Ref[keep-best refine / optional frontier_cap]
```

## Tradeoff (honest)

| Class | Graphs | Adaptive role |
|---|---|---|
| Irregular | rmat, block, torso1 | Same path as fixed v2; cut tracks improved v2 |
| Structured | consph | LSH-heavy; cut within ~2% of v1, better than blind netmatch |

`--frontier-cap` / `--jet-rerank` exist for refine ablations; enabling both on irregular (plan table) destroyed rmat refine in practice, so adaptive defaults leave them off.

## Where to look

| Need | Open |
|---|---|
| Algorithms | PDF handout |
| Serial baselines | [02-hypergraph-partitioning.md](02-hypergraph-partitioning.md) |
| SpMM density | [01-spmm-reordering.md](01-spmm-reordering.md) |
| Flags + tables | checklist above |

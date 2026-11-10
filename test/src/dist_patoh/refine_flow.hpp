#pragma once

struct Hypergraph;

// One bisection flow pass: BFS region around the cut, Lawler expansion,
// Dinic, then FlowCutter piercing until the cut is balanced. The partition
// is replaced only when that cut is balanced and does not increase.
// Returns true when labels change. Sigma is recomputed in that case.
bool flow_refine(Hypergraph& h, double eps);

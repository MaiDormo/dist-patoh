#pragma once
#include <cstdint>
#include <algorithm>

struct Hypergraph;
struct KWayState;

// Net e lives on one device. Contiguous slabs, so device d owns
// [d*nnets/ngpu, (d+1)*nnets/ngpu).
inline int owned_net_gpu(int e, int nnets, int ngpu) {
  if (ngpu <= 1 || nnets <= 0) return 0;
  if (e < 0) return 0;
  int d = (int)((int64_t)e * ngpu / nnets);
  return d >= ngpu ? ngpu - 1 : d;
}

// Critical-pin FM. Each net's counters have one owner. A vertex is critical
// when it is the unique pin of its part on some net. Partial gains are summed
// across owners, then positive moves are re-checked and committed. With CUDA
// the counters stay on the device that owns the net; the host sees partial
// gains and the committed moves, not a fresh copy of every counter.
struct OwnedStats {
  int rounds = 0;
  int moved = 0;
  int proposed = 0;
  int gpus = 1;
  int mismatches = 0;  // GPU partial gain != exact gain
  int64_t resident_bytes = 0;
  int64_t cross_bytes = 0;
};

OwnedStats owned_refine(KWayState& h, double eps, int maxrounds, int ngpu);

// Bisection wrapper. Swaps the hypergraph arrays in, refines at k=2, swaps back.
OwnedStats owned_refine_bisection(Hypergraph& h, double eps, int maxrounds, int ngpu);

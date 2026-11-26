#include "serial/lsh_cluster.hpp"
#include "serial/comm.hpp"
#include "serial/experiments.hpp"
#include "serial/hypergraph.hpp"
#include "serial/sketch.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <parallel/algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

// Deterministic per-level visit order. PaToH randomises the vertex order
// precisely so that matching does not follow the input numbering; sorting a
// bucket by id makes the lowest id the seed of every subgroup and biases
// cluster composition towards CSR row order.
static inline uint64_t lsh_order_key(int v, uint64_t seed) {
  uint64_t x = (uint64_t)(uint32_t)v ^ (seed * 0x9e3779b97f4a7c15ull);
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Agreement over the F-band_r hashes outside the candidate band.  This is the
// only signal that can reject a band collision: the band itself already
// guarantees band_r/F agreements, so checking the full signature against
// theta <= band_r/F is a no-op.
int sketch_rest_agree(const Sketches& s, int a, int b, int off, int r) {
  if (a < 0 || b < 0 || a >= s.n || b >= s.n) return 0;
  if (s.empty[a] || s.empty[b]) return 0;
  int agree = 0;
  for (int f = 0; f < s.F; ++f) {
    if (f >= off && f < off + r) continue;
    if (s.fp[(size_t)a * s.F + f] == s.fp[(size_t)b * s.F + f]) agree++;
  }
  return agree;
}

// Ablation helper: the previous representative-based full-signature check.
static bool verify_group_overlap_full(const Sketches& s,
                                      const std::vector<int>& members, int rep,
                                      double theta) {
  for (int m : members) {
    if (m == rep) continue;
    if (sketch_overlap(s, rep, m) < theta) return false;
  }
  return true;
}

// Clique check: every pair must agree on the non-band remainder.  Checking
// only against a representative accepts star-shaped groups whose leaves
// disagree with each other.
bool verify_group_overlap(const Sketches& s, const std::vector<int>& members,
                          int off, int r, int min_agree) {
  for (size_t i = 0; i < members.size(); ++i)
    for (size_t j = i + 1; j < members.size(); ++j)
      if (sketch_rest_agree(s, members[i], members[j], off, r) < min_agree)
        return false;
  return true;
}

int level_cmax(const Hypergraph& h, int coarsen_to, double alpha) {
  int max_vw = 1;
  for (int w : h.v_w) max_vw = std::max(max_vw, w);
  int denom = std::max(h.nverts / 2, coarsen_to);
  if (denom < 1) denom = 1;
  int dyn = (int)(alpha * (double)h.total_weight() / (double)denom);
  if (dyn < max_vw + 1) dyn = max_vw + 1;
  return dyn;
}

int balance_cmax(int total_weight, double eps, int k, double alpha) {
  if (k < 1) k = 1;
  if (!(alpha > 0.0 && alpha <= 1.0)) alpha = 0.8;
  if (!(eps >= 0.0)) eps = 0.0;
  int W = std::max(total_weight, 1);
  int cap =
      (int)std::floor(alpha * (1.0 + eps) * (double)W / (double)k);
  return std::max(cap, 1);
}

int effective_cmax(const Hypergraph& h, int coarsen_to, int c_max_floor,
                   double eps, int k, double cap_alpha) {
  int dyn = std::max(level_cmax(h, coarsen_to, 2.0), c_max_floor);
  int hard = balance_cmax(h.total_weight(), eps, k, cap_alpha);
  // Never below the heaviest single vertex (otherwise matching is impossible).
  int max_vw = 1;
  for (int w : h.v_w) max_vw = std::max(max_vw, w);
  int cap = std::min(dyn, hard);
  if (cap < max_vw) cap = max_vw;
  return cap;
}

Clustering compose_clustering(const Clustering& fine_to_mid,
                              const Clustering& mid_to_coarse) {
  Clustering out;
  out.fine2coarse.resize(fine_to_mid.fine2coarse.size());
  for (size_t v = 0; v < fine_to_mid.fine2coarse.size(); ++v) {
    int mid = fine_to_mid.fine2coarse[v];
    out.fine2coarse[v] =
        (mid >= 0 && mid < (int)mid_to_coarse.fine2coarse.size())
            ? mid_to_coarse.fine2coarse[mid]
            : mid;
  }
  out.ncoarse = mid_to_coarse.ncoarse;
  return out;
}

#include "serial/dist.hpp"

Clustering lsh_cluster_level(const Hypergraph& h, const Sketches& s,
                             const SketchParams& p, int c_max,
                             const Dist* dist, bool intra_node_only) {
  Clustering c;
  c.fine2coarse.assign(h.nverts, -1);
  int nb = p.bands;
  if (p.band_r > 0) nb = std::min(nb, s.F / p.band_r);
  if (nb < 1) nb = 1;
  // Verification threshold on the non-band remainder (see sketch_rest_agree).
  int rest = s.F - p.band_r;
  if (rest < 1) rest = 1;
  int min_agree = p.verify_min_agree;
  if (min_agree < 1) min_agree = 1;
  if (min_agree > rest) min_agree = rest;
  int ncoarse = 0;
  // Multi-band passes: each band sees only still-unclustered vertices, so a
  // pair agreeing on ANY band gets a chance to meet (recall 1-(1-J^r)^b).
  // Inside each bucket pick the subgroup rep with max sketch overlap
  // (not first-in-ID-order) subject to theta + weight cap.
  for (int b = 0; b < nb; ++b) {
    int off = b * p.band_r;
    if (off + p.band_r > s.F) break;
    std::unordered_map<uint64_t, std::vector<int>> buckets;
    buckets.reserve(h.nverts * 2);
    for (int v = 0; v < h.nverts; ++v) {
      if (s.empty[v]) continue;
      if (c.fine2coarse[v] >= 0) continue;  // already clustered
      uint64_t k = band_key_at(s, v, off, p.band_r);
      if (dist && intra_node_only) {
        int nd = dist->node_of_vert(v);
        k ^= ((uint64_t)(uint32_t)nd * 0x9e3779b97f4a7c15ull + 0xbf58476d1ce4e5b9ull);
      }
      buckets[k].push_back(v);
    }
    for (auto& kv : buckets) {
      std::vector<int>& bk = kv.second;
      if (bk.size() < 2) continue;
      if (p.shuffle_order) {
        // Seeded shuffle instead of id order (see lsh_order_key).
        std::sort(bk.begin(), bk.end(), [&](int a, int b) {
          uint64_t ka = lsh_order_key(a, p.seed), kb = lsh_order_key(b, p.seed);
          if (ka != kb) return ka < kb;
          return a < b;
        });
      } else {
        std::sort(bk.begin(), bk.end());
      }
      // greedy split: join the subgroup whose rep agrees most on the
      // non-band remainder (the band only produced the candidate bucket).
      std::vector<std::vector<int>> subs;
      std::vector<int> subw;
      for (int v : bk) {
        if (c.fine2coarse[v] >= 0) continue;
        int best_sg = -1;
        int best_agree = -1;
        for (size_t si = 0; si < subs.size(); ++si) {
          if (si >= 1024) break;  // safety valve: bound the O(B^2) hub scan
          int rep = subs[si][0];
          if (subw[si] + h.v_w[v] > c_max) continue;
          int agree;
          if (p.verify_rest) {
            agree = sketch_rest_agree(s, rep, v, off, p.band_r);
          } else {
            // ablation: old full-signature check (inert when theta <= r/F)
            agree = (int)(sketch_overlap(s, rep, v) * s.F);
          }
          if (agree >= (p.verify_rest ? min_agree : (int)(p.theta * s.F)) &&
              agree > best_agree) {
            best_agree = agree;
            best_sg = (int)si;
          }
        }
        if (best_sg >= 0) {
          subs[best_sg].push_back(v);
          subw[best_sg] += h.v_w[v];
        } else {
          subs.push_back({v});
          subw.push_back(h.v_w[v]);
        }
      }
      for (auto& sg : subs) {
        bool ok_group = true;
        if (sg.size() > 1) {
          if (p.verify_rest) {
            ok_group = verify_group_overlap(s, sg, off, p.band_r, min_agree);
          } else {
            ok_group = verify_group_overlap_full(s, sg, sg[0], p.theta);
          }
        }
        if (sg.size() > 1 && !ok_group) {
          // defensive: verification failed => singletons (never merges blind)
          for (int v : sg) c.fine2coarse[v] = ncoarse++;
        } else if (sg.size() > 1) {
          for (int v : sg) c.fine2coarse[v] = ncoarse;
          ncoarse++;
        } else if (sg.size() == 1) {
          // Single-member subgroup: leave UNASSIGNED so a later band can
          // still cluster it. Only the final band materialises singletons.
          if (b == nb - 1) c.fine2coarse[sg[0]] = ncoarse++;
        }
      }
    }
  }
  // leftovers (empty sketch domain or never paired) -> singletons
  for (int v = 0; v < h.nverts; ++v)
    if (c.fine2coarse[v] < 0) c.fine2coarse[v] = ncoarse++;
  c.ncoarse = ncoarse;
  return c;
}

Hypergraph contract_hypergraph(const Hypergraph& h, const Clustering& c,
                               CommLog* comm, const Dist* dist) {
  (void)dist;
  Hypergraph g;
  g.nverts = c.ncoarse;
  g.v_w.assign(g.nverts, 0);
  for (int v = 0; v < h.nverts; ++v) g.v_w[c.fine2coarse[v]] += h.v_w[v];
  // union nets over coarse pins, drop size<=1, then DEDUP identical coarse
  // nets (PaToH/Zoltan standard): parallel nets merged, weights summed.
  std::vector<int> seen(g.nverts, -1);
  std::vector<std::vector<int>> newpins;
  std::vector<int> newew;
  newpins.reserve(h.nnets);
  for (int e = 0; e < h.nnets; ++e) {
    std::vector<int> pins;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int cv = c.fine2coarse[h.e_pins[t]];
      if (seen[cv] != e) {
        seen[cv] = e;
        pins.push_back(cv);
      }
    }
    if ((int)pins.size() <= 1) continue;  // size-1 nets can never be cut
    std::sort(pins.begin(), pins.end());
    newpins.push_back(std::move(pins));
    newew.push_back(h.e_w[e]);
  }
  // Dedup: sort net indices lexicographically by pin list, merge runs.
  std::vector<int> order(newpins.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const auto& A = newpins[a];
    const auto& B = newpins[b];
    if (A.size() != B.size()) return A.size() < B.size();
    for (size_t i = 0; i < A.size(); ++i)
      if (A[i] != B[i]) return A[i] < B[i];
    return false;
  });
  std::vector<std::vector<int>> dedup_pins;
  std::vector<int> dedup_ew;
  dedup_pins.reserve(newpins.size());
  dedup_ew.reserve(newew.size());
  for (size_t i = 0; i < order.size();) {
    size_t j = i + 1;
    int wsum = newew[order[i]];
    while (j < order.size() && newpins[order[j]] == newpins[order[i]]) {
      wsum += newew[order[j]];
      ++j;
    }
    dedup_pins.push_back(std::move(newpins[order[i]]));
    dedup_ew.push_back(wsum);
    i = j;
  }
  newpins.swap(dedup_pins);
  newew.swap(dedup_ew);
  int64_t moved_pins = 0;
  for (auto& pp : newpins) moved_pins += (int64_t)pp.size();
  g.nnets = (int)newpins.size();
  g.e_w = std::move(newew);
  g.e_ptr.assign(g.nnets + 1, 0);
  for (int e = 0; e < g.nnets; ++e) g.e_ptr[e + 1] = (int)newpins[e].size();
  for (int e = 0; e < g.nnets; ++e) g.e_ptr[e + 1] += g.e_ptr[e];
  g.e_pins.assign(g.e_ptr[g.nnets], -1);
  for (int e = 0; e < g.nnets; ++e)
    for (size_t i = 0; i < newpins[e].size(); ++i)
      g.e_pins[g.e_ptr[e] + i] = newpins[e][i];
  // invert to vertex->nets
  g.v_ptr.assign(g.nverts + 1, 0);
  for (int v : g.e_pins) g.v_ptr[v + 1]++;
  for (int v = 0; v < g.nverts; ++v) g.v_ptr[v + 1] += g.v_ptr[v];
  g.v_nets.assign(g.e_pins.size(), -1);
  std::vector<int> fill = g.v_ptr;
  for (int e = 0; e < g.nnets; ++e)
    for (int t = g.e_ptr[e]; t < g.e_ptr[e + 1]; ++t)
      g.v_nets[fill[g.e_pins[t]]++] = e;
  g.part.assign(g.nverts, 0);
  recompute_sigma(g);
  if (comm) comm->log_contract(moved_pins * 4, moved_pins);  // coarse pins to new owners
  return g;
}

void fallback_match_singletons(const Hypergraph& h, Clustering& c, int c_max,
                               CommLog* comm, int hub_cap) {
  int nc = c.ncoarse;
  std::vector<int> members(nc, 0), cw(nc, 0);
  for (int v = 0; v < h.nverts; ++v) {
    members[c.fine2coarse[v]]++;
    cw[c.fine2coarse[v]] += h.v_w[v];
  }
  struct Prop {
    double score;
    int v, tgt;
  };
  std::vector<Prop> props;
  props.reserve(h.nverts);
  std::vector<double> acc(nc, 0.0);
  std::vector<int> touched;
  // Hub truncation: nets with |e|>64 are SAMPLED (stride) to at most 64 pins
  // per scan. A 10k-pin net would otherwise cost |e|^2=1e8; sampling keeps
  // O(64*degree) while preserving hub-mediated signal for shrinkage
  // (down-weighted by 1/(|e|-1) as before; bad pairs repaired by BFM).
  // Pure skip (continue) starves skewed graphs and collapses quality.
  const int HUB_TRUNC = hub_cap > 0 ? hub_cap : 64;
  for (int v = 0; v < h.nverts; ++v) {
    int cv = c.fine2coarse[v];
    if (members[cv] != 1) continue;  // only singletons propose
    touched.clear();
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.e_ptr[e + 1] - h.e_ptr[e];
      if (esz <= 1) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);  // hub nets down-weighted
      int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
      if (esz > HUB_TRUNC) {
        int step = (esz + HUB_TRUNC - 1) / HUB_TRUNC;
        for (int s = e0; s < e1; s += step) {
          int u = h.e_pins[s];
          if (u == v) continue;
          int cu = c.fine2coarse[u];
          if (cu == cv) continue;
          if (acc[cu] == 0.0) touched.push_back(cu);
          acc[cu] += w;
        }
      } else {
        for (int s = e0; s < e1; ++s) {
          int u = h.e_pins[s];
          if (u == v) continue;
          int cu = c.fine2coarse[u];
          if (cu == cv) continue;
          if (acc[cu] == 0.0) touched.push_back(cu);
          acc[cu] += w;
        }
      }
    }
    double best = 0.0;
    int bt = -1;
    for (int cu : touched) {
      if (acc[cu] > best && cw[cu] + h.v_w[v] <= c_max) {
        best = acc[cu];
        bt = cu;
      }
      acc[cu] = 0.0;
    }
    if (bt >= 0 && best > 0.0) props.push_back({best, v, bt});
  }
  std::sort(props.begin(), props.end(), [](const Prop& a, const Prop& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.v < b.v;
  });
  for (auto& pr : props) {
    int cv = c.fine2coarse[pr.v];
    if (members[cv] != 1) continue;              // already attached
    if (cw[pr.tgt] + h.v_w[pr.v] > c_max) continue;  // cap (recheck)
    members[cv]--;
    c.fine2coarse[pr.v] = pr.tgt;
    members[pr.tgt]++;
    cw[pr.tgt] += h.v_w[pr.v];
  }
  // Phase B: pair still-leftover singletons among themselves (even via weak /
  // hub-mediated links). Guarantees shrinkage on skewed graphs; bad pairs are
  // repairable because BFM moves individual fine verts after projection.
  props.clear();
  for (int v = 0; v < h.nverts; ++v) {
    int cv = c.fine2coarse[v];
    if (members[cv] != 1) continue;
    touched.clear();
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.e_ptr[e + 1] - h.e_ptr[e];
      if (esz <= 1) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);
      int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
      if (esz > HUB_TRUNC) {
        int step = (esz + HUB_TRUNC - 1) / HUB_TRUNC;
        for (int s = e0; s < e1; s += step) {
          int u = h.e_pins[s];
          if (u == v || members[c.fine2coarse[u]] != 1) continue;
          int cu = c.fine2coarse[u];
          if (cu == cv) continue;
          if (acc[cu] == 0.0) touched.push_back(cu);
          acc[cu] += w;
        }
      } else {
        for (int s = e0; s < e1; ++s) {
          int u = h.e_pins[s];
          if (u == v || members[c.fine2coarse[u]] != 1) continue;
          int cu = c.fine2coarse[u];
          if (cu == cv) continue;
          if (acc[cu] == 0.0) touched.push_back(cu);
          acc[cu] += w;
        }
      }
    }
    double best = 0.0;
    int bt = -1;
    for (int cu : touched) {
      if (acc[cu] > best && cw[cu] + h.v_w[v] <= c_max) {
        best = acc[cu];
        bt = cu;
      }
      acc[cu] = 0.0;
    }
    if (bt >= 0 && best > 0.0) props.push_back({best, v, bt});
  }
  std::sort(props.begin(), props.end(), [](const Prop& a, const Prop& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.v < b.v;
  });
  for (auto& pr : props) {
    int cv = c.fine2coarse[pr.v];
    if (members[cv] != 1) continue;
    if (members[pr.tgt] != 1) continue;  // target already paired
    if (cw[pr.tgt] + h.v_w[pr.v] > c_max) continue;
    members[cv]--;
    c.fine2coarse[pr.v] = pr.tgt;
    members[pr.tgt]++;
    cw[pr.tgt] += h.v_w[pr.v];
  }
  // Compact ids (drop emptied singleton clusters).
  std::vector<int> remap(nc, -1);
  int nnc = 0;
  for (int v = 0; v < h.nverts; ++v) {
    int cv = c.fine2coarse[v];
    if (remap[cv] < 0) remap[cv] = nnc++;
    c.fine2coarse[v] = remap[cv];
  }
  c.ncoarse = nnc;
  if (comm) comm->log_shuffle((int64_t)h.nverts * 4, h.nverts);  // assignment broadcast
}

// Open-addressed pair scores. Additions happen in net order, so each pair's
// weight matches the unordered_map this replaced. The node-based map rehashed
// for tens of millions of pairs on LiveJournal level 3 and took 425 s.
struct FlatPairScore {
  struct Slot {
    uint64_t key = 0;
    double w = 0;
  };
  std::vector<Slot> tab;
  std::vector<unsigned char> occ;
  size_t mask = 0;
  size_t fill = 0;

  static uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
  }

  void clear(size_t cap) {
    size_t p = 16;
    while (p < cap) p <<= 1;
    tab.assign(p, {});
    occ.assign(p, 0);
    mask = p - 1;
    fill = 0;
  }

  void reset() {
    if (tab.empty()) clear(1u << 20);
    else {
      std::fill(occ.begin(), occ.end(), 0);
      fill = 0;
    }
  }

  void insert_new(uint64_t key, double w) {
    size_t i = mix(key) & mask;
    while (occ[i]) i = (i + 1) & mask;
    occ[i] = 1;
    tab[i].key = key;
    tab[i].w = w;
    fill++;
  }

  void grow() {
    std::vector<Slot> old = std::move(tab);
    std::vector<unsigned char> ooc = std::move(occ);
    clear(old.size() << 1);
    for (size_t i = 0; i < old.size(); ++i)
      if (ooc[i]) insert_new(old[i].key, old[i].w);
  }

  void add(uint64_t key, double w) {
    if (tab.empty()) clear(1u << 20);
    if ((fill + 1) * 10 >= tab.size() * 7) grow();
    size_t i = mix(key) & mask;
    while (occ[i]) {
      if (tab[i].key == key) {
        tab[i].w += w;
        return;
      }
      i = (i + 1) & mask;
    }
    occ[i] = 1;
    tab[i].key = key;
    tab[i].w = w;
    fill++;
  }
};

// Heavy-connectivity merge of existing clusters when LSH + fallback stall.
// Merging two clusters that share a net removes the duplicate coarse pin, so
// the projected cut never worsens; the cap keeps coarse vertices bounded.
bool match_clusters_at_stall(const Hypergraph& h, Clustering& c, int c_max,
                             int target, int max_rounds, CommLog* comm) {
  int nc = c.ncoarse;
  if (nc <= 1 || h.nverts == 0) return false;
  std::vector<int> cw(nc, 0);
  for (int v = 0; v < h.nverts; ++v) cw[c.fine2coarse[v]] += h.v_w[v];

  const int HUB_CLUSTERS = 32;  // stride-sample huge nets to <=32 clusters
  std::vector<int> cl, uf;
  std::vector<char> merged;
  FlatPairScore score;
  bool any = false;
  int cap = c_max;

  for (int round = 0; round < max_rounds; ++round) {
    if (nc <= target) break;
    // Score(cu,cv) = sum_e w(e)/(|e|-1) over shared nets (same down-weighting
    // as the singleton fallback, so hub nets cannot dominate the matching).
    // Emit pairs in net order, sort by key then that order, and sum. The sum
    // matches sequential +=. A parallel sort replaces the flat table, whose
    // random probes were still 112 s on LiveJournal level 3.
    struct Rec {
      uint64_t key;
      uint32_t ord;
      double w;
    };
    struct RecLess {
      bool operator()(const Rec& a, const Rec& b) const {
        if (a.key != b.key) return a.key < b.key;
        return a.ord < b.ord;
      }
    };
    std::vector<Rec> recs;
    recs.reserve(1u << 20);
    uint32_t ord = 0;
    bool overflow = false;
    for (int e = 0; e < h.nnets; ++e) {
      int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
      int esz = e1 - e0;
      if (esz <= 1) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);
      cl.clear();
      int step =
          esz > HUB_CLUSTERS ? (esz + HUB_CLUSTERS - 1) / HUB_CLUSTERS : 1;
      for (int s = e0; s < e1; s += step)
        cl.push_back(c.fine2coarse[h.e_pins[s]]);
      std::sort(cl.begin(), cl.end());
      cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
      for (size_t i = 0; i < cl.size(); ++i)
        for (size_t j = i + 1; j < cl.size(); ++j) {
          if (ord == 0xffffffffu) {
            overflow = true;
            break;
          }
          uint64_t key = ((uint64_t)(uint32_t)cl[i] << 32) | (uint32_t)cl[j];
          recs.push_back({key, ord++, w});
        }
      if (overflow) break;
    }
    std::vector<std::pair<double, std::pair<int, int>>> edges;
    if (overflow) {
      score.reset();
      for (int e = 0; e < h.nnets; ++e) {
        int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
        int esz = e1 - e0;
        if (esz <= 1) continue;
        double w = (double)h.e_w[e] / (double)(esz - 1);
        cl.clear();
        int step =
            esz > HUB_CLUSTERS ? (esz + HUB_CLUSTERS - 1) / HUB_CLUSTERS : 1;
        for (int s = e0; s < e1; s += step)
          cl.push_back(c.fine2coarse[h.e_pins[s]]);
        std::sort(cl.begin(), cl.end());
        cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
        for (size_t i = 0; i < cl.size(); ++i)
          for (size_t j = i + 1; j < cl.size(); ++j) {
            uint64_t key = ((uint64_t)(uint32_t)cl[i] << 32) | (uint32_t)cl[j];
            score.add(key, w);
          }
      }
      edges.reserve(score.fill);
      for (size_t si = 0; si < score.tab.size(); ++si) {
        if (!score.occ[si]) continue;
        int a = (int)(score.tab[si].key >> 32);
        int b = (int)(score.tab[si].key & 0xffffffffu);
        edges.push_back({score.tab[si].w, {a, b}});
      }
    } else if (!recs.empty()) {
      __gnu_parallel::sort(recs.begin(), recs.end(), RecLess{});
      size_t u = 0;
      for (size_t i = 1; i < recs.size(); ++i) {
        if (recs[i].key == recs[u].key) recs[u].w += recs[i].w;
        else recs[++u] = recs[i];
      }
      recs.resize(u + 1);
      edges.reserve(recs.size());
      for (const Rec& r : recs) {
        int a = (int)(r.key >> 32);
        int b = (int)(r.key & 0xffffffffu);
        edges.push_back({r.w, {a, b}});
      }
    }
    // Greedy maximal matching by score: mutual-best with an id tie-break
    // collapses when many pairs share the same weight (ties always pick the
    // lowest id), so sort the edge list instead.
    std::sort(edges.begin(), edges.end(),
              [](const std::pair<double, std::pair<int, int>>& x,
                 const std::pair<double, std::pair<int, int>>& y) {
                if (x.first != y.first) return x.first > y.first;
                if (x.second.first != y.second.first)
                  return x.second.first < y.second.first;
                return x.second.second < y.second.second;
              });
    merged.assign(nc, 0);
    uf.resize(nc);
    for (int i = 0; i < nc; ++i) uf[i] = i;
    int nmerged = 0, capblock = 0;
    int cwmax = 0;
    for (int x : cw) cwmax = std::max(cwmax, x);
    for (auto& e : edges) {
      int a = e.second.first, b = e.second.second;
      if (merged[a] || merged[b]) continue;
      if (cw[a] + cw[b] > cap) {
        capblock++;
        continue;
      }  // weight cap
      uf[b] = a;                            // b joins a (depth <= 2)
      cw[a] += cw[b];
      cw[b] = 0;
      merged[a] = merged[b] = 1;
      nmerged++;
    }
    if (nmerged == 0) break;  // everything mergeable already sits at the cap
    if (getenv("DIST_PATOH_STALL_DEBUG"))
      fprintf(stderr,
              "[stall-dbg] nc=%d nets=%d edges=%zu merged=%d capblock=%d "
              "cwmax=%d cap=%d\n",
              nc, h.nnets, edges.size(), nmerged, capblock, cwmax, cap);
    any = true;
    std::vector<int> remap(nc, -1);
    int nn = 0;
    for (int v = 0; v < h.nverts; ++v) {
      int r = c.fine2coarse[v];
      while (uf[r] != r) r = uf[r];
      if (remap[r] < 0) remap[r] = nn++;
      c.fine2coarse[v] = remap[r];
    }
    std::vector<int> cw2(nn, 0);
    for (int v = 0; v < h.nverts; ++v) cw2[c.fine2coarse[v]] += h.v_w[v];
    cw.swap(cw2);
    nc = nn;
    c.ncoarse = nc;
    if (nc <= 1) break;
  }
  if (any && comm) {
    // Pair aggregation across net owners (up to HUB_CLUSTERS^2 scores per
    // hub net) plus the assignment broadcast — previously undercounted as
    // one |V|*4 broadcast only.
    int64_t pair_bytes = (int64_t)h.nnets * HUB_CLUSTERS * HUB_CLUSTERS * 8;
    comm->log_shuffle(pair_bytes + (int64_t)h.nverts * 4, h.nverts);
  }
  return any;
}

// 0 off, 1 the first star pass, 2 adds the hub fallback, a second
// root-to-root pass, and level-wise pairing of vertices with no net of
// size at least 2.
static int ref_star_level() {
  const char* e = std::getenv("DIST_PATOH_REF_STAR");
  if (!e || e[0] == '\0') return 0;
  return std::atoi(e);
}

static bool ref_star_on() { return ref_star_level() >= 1; }

// Degree over nets that star absorption is allowed to see.
static std::vector<int> active_degree(const Hypergraph& h, int hub) {
  std::vector<int> d(h.nverts, 0);
  for (int v = 0; v < h.nverts; ++v) {
    int c = 0;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.net_size(e);
      if (esz >= 2 && esz <= hub) ++c;
    }
    d[v] = c;
  }
  return d;
}

// Several free vertices may enter one root. A vertex that already absorbed
// someone stays a root, so the cluster stays one hop.
static int commit_star_edges(
    const std::vector<std::pair<double, std::pair<int, int>>>& edges,
    const std::vector<int>& deg, std::vector<int>& uf, std::vector<int>& cw,
    int c_max) {
  const int n = (int)uf.size();
  std::vector<int> kids(n, 0);
  auto find = [&](int v) {
    while (uf[v] != v) v = uf[v];
    return v;
  };
  auto absorb = [&](int leaf, int into) -> bool {
    if (leaf < 0 || into < 0 || leaf >= n || into >= n) return false;
    if (uf[leaf] != leaf || kids[leaf] != 0) return false;
    int r = find(into);
    if (r == leaf) return false;
    if (cw[r] + cw[leaf] > c_max) return false;
    uf[leaf] = r;
    cw[r] += cw[leaf];
    kids[r]++;
    return true;
  };
  int nmerged = 0;
  for (const auto& e : edges) {
    int a = e.second.first, b = e.second.second;
    int hi, lo;
    int da = a >= 0 && a < n ? deg[a] : 0;
    int db = b >= 0 && b < n ? deg[b] : 0;
    if (da > db || (da == db && a < b)) {
      hi = a;
      lo = b;
    } else {
      hi = b;
      lo = a;
    }
    if (absorb(lo, hi) || absorb(hi, lo)) ++nmerged;
  }
  return nmerged;
}

Clustering net_match_cluster_level(const Hypergraph& h, int c_max,
                                   CommLog* comm, int hub_cap) {
  // Identity clustering, then one greedy ABS matching round (same scoring as
  // match_clusters_at_stall). Cap ties to balance slack when the caller passes
  // min(dyn, eps*W/(t*k)); here we only enforce c_max.
  Clustering c;
  c.ncoarse = h.nverts;
  c.fine2coarse.resize(h.nverts);
  for (int v = 0; v < h.nverts; ++v) c.fine2coarse[v] = v;
  if (h.nverts <= 1) return c;
  const int HUB = hub_cap > 0 ? hub_cap : 64;
  std::vector<int> cw = h.v_w;
  std::unordered_map<uint64_t, double> score;
  score.reserve(std::min<size_t>((size_t)h.nverts * 4, (size_t)1 << 20));
  std::vector<int> cl;
  for (int e = 0; e < h.nnets; ++e) {
    int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
    int esz = e1 - e0;
    if (esz <= 1) continue;
    double w = (double)h.e_w[e] / (double)(esz - 1);
    cl.clear();
    int step = esz > HUB ? (esz + HUB - 1) / HUB : 1;
    for (int s = e0; s < e1; s += step) cl.push_back(c.fine2coarse[h.e_pins[s]]);
    std::sort(cl.begin(), cl.end());
    cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
    for (size_t i = 0; i < cl.size(); ++i)
      for (size_t j = i + 1; j < cl.size(); ++j) {
        uint64_t key = ((uint64_t)(uint32_t)cl[i] << 32) | (uint32_t)cl[j];
        score[key] += w;
      }
  }
  std::vector<std::pair<double, std::pair<int, int>>> edges;
  edges.reserve(score.size());
  for (auto& kv : score)
    edges.push_back(
        {kv.second,
         {(int)(kv.first >> 32), (int)(kv.first & 0xffffffffu)}});
  std::sort(edges.begin(), edges.end(),
            [](const std::pair<double, std::pair<int, int>>& x,
               const std::pair<double, std::pair<int, int>>& y) {
              if (x.first != y.first) return x.first > y.first;
              if (x.second.first != y.second.first)
                return x.second.first < y.second.first;
              return x.second.second < y.second.second;
            });
  std::vector<int> uf(h.nverts);
  for (int i = 0; i < h.nverts; ++i) uf[i] = i;
  int nmerged = 0;
  if (ref_star_on()) {
    nmerged = commit_star_edges(edges, active_degree(h, HUB), uf, cw, c_max);
  } else {
    std::vector<char> used(h.nverts, 0);
    for (auto& e : edges) {
      int a = e.second.first, b = e.second.second;
      if (used[a] || used[b]) continue;
      if (cw[a] + cw[b] > c_max) continue;
      uf[b] = a;
      cw[a] += cw[b];
      used[a] = used[b] = 1;
      nmerged++;
    }
  }
  std::vector<int> remap(h.nverts, -1);
  int nn = 0;
  for (int v = 0; v < h.nverts; ++v) {
    int r = uf[v];
    while (uf[r] != r) r = uf[r];
    if (remap[r] < 0) remap[r] = nn++;
    c.fine2coarse[v] = remap[r];
  }
  c.ncoarse = nn;
  if (comm) {
    int64_t pair_bytes = (int64_t)h.nnets * HUB * HUB * 8;
    comm->log_shuffle(pair_bytes + (int64_t)h.nverts * 4, h.nverts);
  }
  (void)nmerged;
  return c;
}

// Pair clusters with no shared net.  In a star/forest quotient (common after
// the fallback has merged all similar vertices) no similarity-based matching
// can make progress; pairing isolated clusters is the only remaining step.
bool pair_isolated_clusters(const Hypergraph& h, Clustering& c, int c_max,
                            int target, CommLog* comm) {
  int nc = c.ncoarse;
  if (nc <= target || nc <= 1) return false;
  std::vector<char> linked(nc, 0);
  std::vector<int> cl;
  for (int e = 0; e < h.nnets; ++e) {
    cl.clear();
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t)
      cl.push_back(c.fine2coarse[h.e_pins[t]]);
    if (cl.size() < 2) continue;
    std::sort(cl.begin(), cl.end());
    cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
    if (cl.size() < 2) continue;
    for (int cu : cl) linked[cu] = 1;
  }
  std::vector<int> iso;
  for (int i = 0; i < nc; ++i)
    if (!linked[i]) iso.push_back(i);
  if (iso.size() < 2) return false;
  std::vector<int> cw(nc, 0);
  for (int v = 0; v < h.nverts; ++v) cw[c.fine2coarse[v]] += h.v_w[v];
  std::vector<int> uf(nc);
  for (int i = 0; i < nc; ++i) uf[i] = i;
  std::vector<char> used(nc, 0);
  int merged = 0;
  for (size_t i = 0; i < iso.size(); ++i) {
    int a = iso[i];
    if (used[a]) continue;
    for (size_t j = i + 1; j < iso.size(); ++j) {
      int b = iso[j];
      if (used[b]) continue;
      if (cw[a] + cw[b] > c_max) continue;
      uf[b] = a;
      cw[a] += cw[b];
      used[a] = used[b] = 1;
      merged++;
      break;
    }
  }
  if (merged == 0) return false;
  std::vector<int> remap(nc, -1);
  int nn = 0;
  for (int v = 0; v < h.nverts; ++v) {
    int r = c.fine2coarse[v];
    while (uf[r] != r) r = uf[r];
    if (remap[r] < 0) remap[r] = nn++;
    c.fine2coarse[v] = remap[r];
  }
  c.ncoarse = nn;
  if (comm) comm->log_shuffle((int64_t)h.nverts * 4, h.nverts);
  return true;
}

Clustering net_match_handshake_level(const Hypergraph& h, int c_max,
                                     CommLog* comm, const Dist* dist,
                                     double nvlink_boost, int hub_cap) {
  Clustering c;
  c.ncoarse = h.nverts;
  c.fine2coarse.resize(h.nverts);
  for (int v = 0; v < h.nverts; ++v) c.fine2coarse[v] = v;
  if (h.nverts <= 1) return c;

  const int HUB = hub_cap > 0 ? hub_cap : 64;
  std::vector<int> cw = h.v_w;
  std::vector<int> cl;

  std::unordered_map<uint64_t, double> score;
  score.reserve(std::min<size_t>((size_t)h.nverts * 4, (size_t)1 << 20));

  for (int e = 0; e < h.nnets; ++e) {
    int e0 = h.e_ptr[e], e1 = h.e_ptr[e + 1];
    int esz = e1 - e0;
    if (esz <= 1 || esz > HUB) continue;
    double w = (double)h.e_w[e] / (double)(esz - 1);
    cl.clear();
    for (int s = e0; s < e1; ++s) cl.push_back(h.e_pins[s]);
    std::sort(cl.begin(), cl.end());
    cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
    if (cl.size() < 2) continue;

    // Anchor pin = lightest vertex (smallest weight, tiebreak by id)
    int anchor = cl[0];
    for (int u : cl) {
      if (cw[u] < cw[anchor] || (cw[u] == cw[anchor] && u < anchor))
        anchor = u;
    }

    for (int v : cl) {
      if (v == anchor) continue;
      double sw = w;
      if (dist) {
        int g_v = dist->owner[v], g_a = dist->owner[anchor];
        if (g_v == g_a) {
          sw *= (1.0 + 2.0 * nvlink_boost);
        } else if (dist->node_of_gpu(g_v) == dist->node_of_gpu(g_a)) {
          sw *= (1.0 + nvlink_boost);
        }
      }
      uint64_t key = ((uint64_t)(uint32_t)std::min(v, anchor) << 32) |
                     (uint32_t)std::max(v, anchor);
      score[key] += sw;
    }
  }

  std::vector<int> uf(h.nverts);
  for (int i = 0; i < h.nverts; ++i) uf[i] = i;

  std::vector<std::pair<double, std::pair<int, int>>> edges;
  edges.reserve(score.size());
  for (auto& kv : score) {
    edges.push_back({kv.second, {(int)(kv.first >> 32), (int)(kv.first & 0xffffffffu)}});
  }
  std::sort(edges.begin(), edges.end(),
            [](const std::pair<double, std::pair<int, int>>& x,
               const std::pair<double, std::pair<int, int>>& y) {
              if (x.first != y.first) return x.first > y.first;
              if (x.second.first != y.second.first)
                return x.second.first < y.second.first;
              return x.second.second < y.second.second;
            });

  int64_t intra_gpu = 0, intra_node = 0, inter_node = 0;
  int nmerged = 0;
  if (ref_star_on()) {
    nmerged = commit_star_edges(edges, active_degree(h, HUB), uf, cw, c_max);
  } else {
    std::vector<char> used(h.nverts, 0);
    for (auto& e : edges) {
      int a = e.second.first, b = e.second.second;
      if (used[a] || used[b]) continue;
      if (cw[a] + cw[b] > c_max) continue;
      uf[b] = a;
      cw[a] += cw[b];
      used[a] = used[b] = 1;
      nmerged++;
      if (dist) {
        int ga = dist->owner[a], gb = dist->owner[b];
        if (ga == gb) intra_gpu++;
        else if (dist->node_of_gpu(ga) == dist->node_of_gpu(gb)) intra_node++;
        else inter_node++;
      }
    }
  }
  (void)nmerged;

  std::vector<int> remap(h.nverts, -1);
  int nn = 0;
  for (int v = 0; v < h.nverts; ++v) {
    int r = uf[v];
    while (uf[r] != r) r = uf[r];
    if (remap[r] < 0) remap[r] = nn++;
    c.fine2coarse[v] = remap[r];
  }
  c.ncoarse = nn;

  if (comm) {
    comm->merges_intra_gpu += intra_gpu;
    comm->merges_intra_node += intra_node;
    comm->merges_inter_node += inter_node;
    comm->nvlink_bytes += intra_node * 16;
    comm->fabric_bytes += inter_node * 16;
    int64_t pair_bytes = (int64_t)h.nnets * HUB * 8;
    comm->log_shuffle(pair_bytes + (int64_t)h.nverts * 4, h.nverts);
  }
  return c;
}

// First-touch accumulator. A running score of exactly 0 used to mean "not
// seen yet", so a zero-weight net pushed the same neighbour twice and the
// second visit saw a cleared score. That changes which neighbour wins a tie.
struct TouchAcc {
  std::vector<double> acc;
  std::vector<int> stamp;
  std::vector<int> touched;
  int gen = 0;
  explicit TouchAcc(int n) : acc(n, 0.0), stamp(n, 0) {}
  void begin() {
    if (++gen == INT_MAX) {
      std::fill(stamp.begin(), stamp.end(), 0);
      gen = 1;
    }
    touched.clear();
  }
  void add(int r, double w) {
    if (r < 0 || r >= (int)acc.size()) return;
    if (stamp[r] != gen) {
      stamp[r] = gen;
      touched.push_back(r);
      acc[r] = 0.0;
    }
    acc[r] += w;
  }
};

namespace {

struct BfTotals {
  int64_t agree[8] = {};
  int64_t total[8] = {};
  double kept[8] = {};
  double exact[8] = {};
};
BfTotals g_bf;

int degree_bucket(int d) {
  if (d <= 1) return 0;
  if (d <= 3) return 1;
  if (d <= 7) return 2;
  if (d <= 15) return 3;
  if (d <= 31) return 4;
  if (d <= 63) return 5;
  return 6;
}

int bf_overlap(const std::vector<uint64_t>& bits, int words, int u, int v) {
  int s = 0;
  const uint64_t* a = bits.data() + (size_t)u * words;
  const uint64_t* b = bits.data() + (size_t)v * words;
  for (int i = 0; i < words; ++i) s += __builtin_popcountll(a[i] & b[i]);
  return s;
}

void sync_match_rounds(const Hypergraph& h, int stop_at, int c_max, uint64_t seed,
                       int max_net, bool per_vertex, bool use_domain,
                       std::vector<int>& rep, std::vector<int>& cw,
                       std::vector<char>& matched, int& nclusters) {
  int rounds = 8;
  if (const char* e = getenv("DIST_PATOH_REF_SYNC_ROUNDS")) {
    int r = std::atoi(e);
    if (r > 0) rounds = r;
  }
  const int n = h.nverts;
  struct Prop {
    int v, anchor;
    double score;
    uint64_t key;
  };
  for (int round = 0; round < rounds && nclusters > stop_at; ++round) {
    std::vector<Prop> props;
    std::vector<int> indeg(n, 0);
    TouchAcc rate(n);
    int took = 0;
    for (int v = 0; v < n; ++v) {
      if (matched[v]) continue;
      rate.begin();
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int esz = h.e_ptr[e + 1] - h.e_ptr[e];
        if (esz <= 1 || esz > max_net) continue;
        double w = (double)h.e_w[e] / (double)(esz - 1);
        for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
          int u = h.e_pins[s];
          int r = per_vertex ? u : rep[u];
          if (r == v) continue;
          rate.add(r, w);
        }
      }
      int best = -1;
      double best_score = 0.0;
      uint64_t best_key = 0;
      uint64_t mykey = lsh_order_key(v, seed);
      for (int r : rate.touched) {
        double sc = rate.acc[r];
        rate.acc[r] = 0.0;
        int tr = rep[r];
        if (tr == v) continue;
        if (cw[tr] + h.v_w[v] > c_max) continue;
        uint64_t key = lsh_order_key(tr, seed);
        // Proposals only go to a smaller key, so the proposal graph is a DAG
        // and two vertices cannot block each other.
        if (key > mykey || (key == mykey && tr >= v)) continue;
        bool better = best < 0 || sc > best_score ||
                      (sc == best_score && key < best_key);
        if (better) {
          best = tr;
          best_score = sc;
          best_key = key;
        }
      }
      if (best < 0) continue;
      if (use_domain && experiment_reject_merge(v, best)) continue;
      props.push_back({v, best, best_score, mykey});
      indeg[best]++;
    }
    std::vector<Prop> kept;
    kept.reserve(props.size());
    for (const Prop& p : props)
      if (indeg[p.v] == 0) kept.push_back(p);
    std::sort(kept.begin(), kept.end(), [](const Prop& a, const Prop& b) {
      if (a.anchor != b.anchor) return a.anchor < b.anchor;
      if (a.score != b.score) return a.score > b.score;
      return a.key < b.key;
    });
    size_t i = 0;
    while (i < kept.size() && nclusters > stop_at) {
      int a = kept[i].anchor;
      int weight = cw[a];
      size_t j = i;
      while (j < kept.size() && kept[j].anchor == a) {
        int v = kept[j].v;
        // Same weight the sequential rating adds. Treating a zero weight as
        // 1 accepted a different set of vertices and moved the cut.
        int add = (v < (int)h.v_w.size()) ? h.v_w[v] : 1;
        if (matched[v] || weight + add > c_max) break;
        weight += add;
        rep[v] = a;
        cw[a] = weight;
        matched[v] = matched[a] = 1;
        --nclusters;
        ++took;
        ++j;
      }
      while (j < kept.size() && kept[j].anchor == a) ++j;
      i = j;
    }
    if (!took) break;
  }
}

}  // namespace

std::vector<float> diffusion_embedding(const Hypergraph& h, int R, uint64_t seed,
                                       int max_net, int steps) {
  const int n = h.nverts;
  if (R <= 0 || n <= 0) return {};
  std::vector<float> x((size_t)n * R), xe((size_t)h.nnets * R, 0.0f);
  std::mt19937_64 rng(seed ^ 0xd1ff05e5ull);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  for (float& a : x) a = uni(rng);
  std::vector<double> acc(R);
  for (int it = 0; it < steps; ++it) {
    for (int e = 0; e < h.nnets; ++e) {
      int esz = h.e_ptr[e + 1] - h.e_ptr[e];
      if (esz < 2 || esz > max_net) continue;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        const float* xv = &x[(size_t)h.e_pins[t] * R];
        for (int r = 0; r < R; ++r) acc[r] += xv[r];
      }
      for (int r = 0; r < R; ++r) xe[(size_t)e * R + r] = (float)(acc[r] / esz);
    }
    for (int v = 0; v < n; ++v) {
      int cnt = 0;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int esz = h.e_ptr[e + 1] - h.e_ptr[e];
        if (esz < 2 || esz > max_net) continue;
        ++cnt;
        for (int r = 0; r < R; ++r) acc[r] += xe[(size_t)e * R + r];
      }
      if (cnt == 0) continue;
      for (int r = 0; r < R; ++r) x[(size_t)v * R + r] = (float)(acc[r] / cnt);
    }
  }
  // One scale for all vectors: a vector whose smoothed values carry little
  // between-region spread stays small instead of being blown up to unit RMS.
  double sq = 0.0;
  for (int r = 0; r < R; ++r) {
    double mean = 0.0;
    for (int v = 0; v < n; ++v) mean += x[(size_t)v * R + r];
    mean /= n;
    for (int v = 0; v < n; ++v) {
      double d = x[(size_t)v * R + r] - mean;
      x[(size_t)v * R + r] = (float)d;
      sq += d * d;
    }
  }
  double rms = std::sqrt(sq / ((double)n * R));
  double s = rms > 0.0 ? 1.0 / rms : 1.0;
  for (float& a : x) a = (float)(a * s);
  return x;
}

// Bounded star absorption. Each vertex names one neighbour. Ties prefer the
// higher active degree, then the seeded key. A free vertex may enter a root
// that already holds other leaves. A vertex that has itself absorbed someone
// does not then join another root.
static void star_absorb_pass(const Hypergraph& h, int stop_at, int c_max,
                             uint64_t seed, int max_net, bool use_domain,
                             std::vector<int>& rep, std::vector<int>& cw,
                             std::vector<char>& matched, int& nclusters) {
  const int n = h.nverts;
  const int hub = std::min(64, max_net > 0 ? max_net : 64);
  std::vector<int> deg = active_degree(h, hub);
  std::vector<int> maxdeg(h.nnets, 0);
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.net_size(e);
    if (esz < 2 || esz > hub) continue;
    int m = 0;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t)
      m = std::max(m, deg[h.e_pins[t]]);
    maxdeg[e] = m;
  }
  // --star 3. A pin heavier than c_max/2 is not elected as a center. If every
  // pin is that heavy, the lightest pin is the only center.
  std::vector<int> only_center(h.nnets, -1);
  const bool star3 = ref_star_level() >= 3;
  if (star3) {
    const int half = c_max / 2;
    for (int e = 0; e < h.nnets; ++e) {
      int esz = h.net_size(e);
      if (esz <= 16) continue;
      bool any_light = false;
      int light_v = -1, light_w = 0, light_deg = -1;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        int w = cw[v];
        if (w <= half && deg[v] == maxdeg[e]) any_light = true;
        if (light_v < 0 || w < light_w || (w == light_w && deg[v] > light_deg)) {
          light_v = v;
          light_w = w;
          light_deg = deg[v];
        }
      }
      if (!any_light) only_center[e] = light_v;
    }
  }
  struct Prop {
    double score;
    uint64_t key;
    int u, v;
  };
  std::vector<Prop> props;
  props.reserve(n);
  auto score_one = [&](int u, TouchAcc& rate, std::vector<Prop>& out) {
    rate.begin();
    for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.net_size(e);
      if (esz < 2 || esz > hub) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);
      // Nets up to 16: every pin may be a root. Larger nets: only the
      // highest-degree pins, so a star's leaves name the hub.
      bool medium = esz > 16;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int v = h.e_pins[s];
        if (v == u) continue;
        if (medium && only_center[e] >= 0) {
          if (v != only_center[e]) continue;
        } else if (medium && deg[v] != maxdeg[e]) continue;
        else if (medium && star3 && cw[v] > c_max / 2) continue;
        rate.add(v, w);
      }
    }
    int best = -1;
    double best_score = 0.0;
    int best_deg = -1;
    uint64_t best_key = 0;
    for (int v : rate.touched) {
      double sc = rate.acc[v];
      rate.acc[v] = 0.0;
      if (sc <= 0.0) continue;
      int dv = deg[v];
      uint64_t key = lsh_order_key(v, seed);
      bool better = best < 0 || sc > best_score ||
                    (sc == best_score &&
                     (dv > best_deg || (dv == best_deg && key < best_key)));
      if (better) {
        best = v;
        best_score = sc;
        best_deg = dv;
        best_key = key;
      }
    }
    if (best >= 0) out.push_back({best_score, lsh_order_key(u, seed), u, best});
  };
#ifdef _OPENMP
#pragma omp parallel
  {
    TouchAcc rate(n);
    std::vector<Prop> mine;
    mine.reserve(64);
#pragma omp for schedule(static)
    for (int u = 0; u < n; ++u) score_one(u, rate, mine);
#pragma omp critical
    props.insert(props.end(), mine.begin(), mine.end());
  }
#else
  {
    TouchAcc rate(n);
    for (int u = 0; u < n; ++u) score_one(u, rate, props);
  }
#endif
  std::sort(props.begin(), props.end(), [](const Prop& a, const Prop& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.key != b.key) return a.key < b.key;
    return a.u < b.u;
  });
  std::vector<int> parent(n), kids(n, 0);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int v) {
    while (parent[v] != v) v = parent[v];
    return v;
  };
  for (const Prop& p : props) {
    if (nclusters <= stop_at) break;
    int u = p.u;
    if (parent[u] != u || kids[u] != 0) continue;
    int r = find(p.v);
    if (r == u) continue;
    if (cw[r] + cw[u] > c_max) continue;
    if (use_domain && experiment_reject_merge(u, r)) continue;
    parent[u] = r;
    cw[r] += cw[u];
    kids[r]++;
    --nclusters;
  }
  // --star 3. Leaves that named a full hub share that hub's net, so they are
  // packed with each other instead of staying single. This is past the 2.5x
  // stop: the pass above may already have spent it.
  auto pack_leftovers = [&](const std::vector<Prop>& named) {
    if (!star3) return;
    std::vector<std::pair<int, int>> over;
    for (const Prop& p : named) {
      int u = p.u;
      if (parent[u] != u || kids[u] != 0) continue;
      int r = find(p.v);
      if (r == u) continue;
      if (cw[r] + cw[u] <= c_max &&
          !(use_domain && experiment_reject_merge(u, r))) {
        parent[u] = r;
        cw[r] += cw[u];
        kids[r]++;
        --nclusters;
      } else {
        over.push_back({r, u});
      }
    }
    std::stable_sort(over.begin(), over.end(),
                     [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                       return a.first < b.first;
                     });
    int root = -1;
    int root_of = -1;
    for (const auto& item : over) {
      int u = item.second;
      if (parent[u] != u || kids[u] != 0) continue;
      if (root < 0 || item.first != root_of || cw[root] + cw[u] > c_max ||
          (use_domain && experiment_reject_merge(u, root))) {
        root = u;
        root_of = item.first;
        continue;
      }
      parent[u] = root;
      cw[root] += cw[u];
      kids[root]++;
      --nclusters;
    }
  };
  pack_leftovers(props);
  // --star 2. Pass 1 never sees a vertex whose nets are all larger than 64,
  // and it will not move a root that already absorbed someone. Both of those
  // still have to match. Isolated vertices are paired after that, past the
  // 2.5x shrink, because they are not part of the connected matching.
  if (ref_star_level() >= 2) {
    const int hub_hi = 500;
    auto commit_free = [&](std::vector<Prop>& extra) {
      std::sort(extra.begin(), extra.end(), [](const Prop& a, const Prop& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.key != b.key) return a.key < b.key;
        return a.u < b.u;
      });
      for (const Prop& p : extra) {
        int u = p.u;
        if (parent[u] != u || kids[u] != 0) continue;
        int r = find(p.v);
        if (r == u) continue;
        if (cw[r] + cw[u] > c_max) continue;
        if (use_domain && experiment_reject_merge(u, r)) continue;
        parent[u] = r;
        cw[r] += cw[u];
        kids[r]++;
        --nclusters;
      }
    };
    std::vector<Prop> hub_props;
#ifdef _OPENMP
#pragma omp parallel
    {
      TouchAcc rate(n);
      std::vector<Prop> mine;
#pragma omp for schedule(static)
      for (int u = 0; u < n; ++u) {
        if (deg[u] != 0 || parent[u] != u || kids[u] != 0) continue;
        rate.begin();
        if (star3) {
          int best_e = -1, best_sz = 0;
          for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
            int e = h.v_nets[t];
            int esz = h.net_size(e);
            if (esz < 2) continue;
            if (best_e < 0 || esz < best_sz) {
              best_e = e;
              best_sz = esz;
            }
          }
          if (best_e >= 0) {
            int step = best_sz > hub ? std::max(1, best_sz / hub) : 1;
            double w = (double)h.e_w[best_e] / (double)(best_sz - 1);
            for (int s = h.e_ptr[best_e]; s < h.e_ptr[best_e + 1]; s += step) {
              int v = h.e_pins[s];
              if (v == u) continue;
              rate.add(v, w);
            }
          }
        } else {
          for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
            int e = h.v_nets[t];
            int esz = h.net_size(e);
            if (esz <= hub || esz > hub_hi) continue;
            int step = std::max(1, esz / hub);
            double w = (double)h.e_w[e] / (double)(esz - 1);
            for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; s += step) {
              int v = h.e_pins[s];
              if (v == u) continue;
              rate.add(v, w);
            }
          }
        }
        int best = -1;
        double best_score = 0.0;
        int best_deg = -1;
        uint64_t best_key = 0;
        for (int v : rate.touched) {
          double sc = rate.acc[v];
          rate.acc[v] = 0.0;
          if (sc <= 0.0) continue;
          int dv = deg[v];
          uint64_t key = lsh_order_key(v, seed);
          bool better = best < 0 || sc > best_score ||
                        (sc == best_score &&
                         (dv > best_deg || (dv == best_deg && key < best_key)));
          if (better) {
            best = v;
            best_score = sc;
            best_deg = dv;
            best_key = key;
          }
        }
        if (best >= 0)
          mine.push_back({best_score, lsh_order_key(u, seed), u, best});
      }
#pragma omp critical
      hub_props.insert(hub_props.end(), mine.begin(), mine.end());
    }
#else
    {
      TouchAcc rate(n);
      for (int u = 0; u < n; ++u) {
        if (deg[u] != 0 || parent[u] != u || kids[u] != 0) continue;
        rate.begin();
        if (star3) {
          int best_e = -1, best_sz = 0;
          for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
            int e = h.v_nets[t];
            int esz = h.net_size(e);
            if (esz < 2) continue;
            if (best_e < 0 || esz < best_sz) {
              best_e = e;
              best_sz = esz;
            }
          }
          if (best_e >= 0) {
            int step = best_sz > hub ? std::max(1, best_sz / hub) : 1;
            double w = (double)h.e_w[best_e] / (double)(best_sz - 1);
            for (int s = h.e_ptr[best_e]; s < h.e_ptr[best_e + 1]; s += step) {
              int v = h.e_pins[s];
              if (v == u) continue;
              rate.add(v, w);
            }
          }
        } else {
          for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
            int e = h.v_nets[t];
            int esz = h.net_size(e);
            if (esz <= hub || esz > hub_hi) continue;
            int step = std::max(1, esz / hub);
            double w = (double)h.e_w[e] / (double)(esz - 1);
            for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; s += step) {
              int v = h.e_pins[s];
              if (v == u) continue;
              rate.add(v, w);
            }
          }
        }
        int best = -1;
        double best_score = 0.0;
        int best_deg = -1;
        uint64_t best_key = 0;
        for (int v : rate.touched) {
          double sc = rate.acc[v];
          rate.acc[v] = 0.0;
          if (sc <= 0.0) continue;
          int dv = deg[v];
          uint64_t key = lsh_order_key(v, seed);
          bool better = best < 0 || sc > best_score ||
                        (sc == best_score &&
                         (dv > best_deg || (dv == best_deg && key < best_key)));
          if (better) {
            best = v;
            best_score = sc;
            best_deg = dv;
            best_key = key;
          }
        }
        if (best >= 0)
          hub_props.push_back({best_score, lsh_order_key(u, seed), u, best});
      }
    }
#endif
    commit_free(hub_props);
    pack_leftovers(hub_props);

    // Pass 2 scores the current root. A net that sits inside one root adds
    // nothing, so a 2-pin pair can follow the hub once its own net is internal.
    struct RS {
      int R, S;
      double score;
    };
    std::vector<RS> edges;
    std::vector<int> pins_root;
    std::vector<std::pair<int, int>> counts;
    for (int e = 0; e < h.nnets; ++e) {
      int esz = h.net_size(e);
      if (esz < 2 || esz > hub_hi) continue;
      int step = esz > hub ? std::max(1, esz / hub) : 1;
      pins_root.clear();
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; s += step)
        pins_root.push_back(find(h.e_pins[s]));
      std::sort(pins_root.begin(), pins_root.end());
      counts.clear();
      for (int r : pins_root) {
        if (counts.empty() || counts.back().first != r) counts.push_back({r, 1});
        else counts.back().second++;
      }
      if (counts.size() < 2) continue;
      double unit = (double)h.e_w[e] / (double)(esz - 1);
      for (size_t i = 0; i < counts.size(); ++i) {
        int R = counts[i].first;
        if (cw[R] >= c_max) continue;
        for (size_t j = 0; j < counts.size(); ++j) {
          if (i == j) continue;
          edges.push_back({R, counts[j].first, counts[j].second * unit});
        }
      }
    }
    std::sort(edges.begin(), edges.end(), [](const RS& a, const RS& b) {
      if (a.R != b.R) return a.R < b.R;
      return a.S < b.S;
    });
    std::vector<Prop> pass2;
    for (size_t i = 0; i < edges.size();) {
      int R = edges[i].R;
      int bestS = -1;
      double bestSc = 0.0;
      uint64_t bestKey = 0;
      size_t j = i;
      while (j < edges.size() && edges[j].R == R) {
        int S = edges[j].S;
        double sc = 0.0;
        while (j < edges.size() && edges[j].R == R && edges[j].S == S) {
          sc += edges[j].score;
          ++j;
        }
        uint64_t key = lsh_order_key(S, seed);
        if (bestS < 0 || sc > bestSc || (sc == bestSc && key < bestKey)) {
          bestS = S;
          bestSc = sc;
          bestKey = key;
        }
      }
      if (bestS >= 0 && bestSc > 0.0)
        pass2.push_back({bestSc, lsh_order_key(R, seed), R, bestS});
      i = j;
    }
    std::sort(pass2.begin(), pass2.end(), [](const Prop& a, const Prop& b) {
      if (a.score != b.score) return a.score > b.score;
      if (a.key != b.key) return a.key < b.key;
      return a.u < b.u;
    });
    for (const Prop& p : pass2) {
      if (parent[p.u] != p.u) continue;
      int H = find(p.v);
      if (H == p.u) continue;
      if (cw[H] + cw[p.u] > c_max) continue;
      if (use_domain && experiment_reject_merge(p.u, H)) continue;
      parent[p.u] = H;
      cw[H] += cw[p.u];
      kids[H]++;
      --nclusters;
    }

    // Vertices with no incident net of size >= 2. Star 2 pairs them. Star 3
    // packs them up to the cap, so they shrink with the connected vertices.
    int prev = -1;
    for (int u = 0; u < n; ++u) {
      bool ge2 = false;
      for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
        if (h.net_size(h.v_nets[t]) >= 2) {
          ge2 = true;
          break;
        }
      }
      if (ge2) continue;
      if (parent[u] != u || kids[u] != 0) continue;
      if (prev < 0) {
        prev = u;
        continue;
      }
      if (cw[prev] + cw[u] <= c_max &&
          !(use_domain && experiment_reject_merge(u, prev))) {
        parent[u] = prev;
        cw[prev] += cw[u];
        kids[prev]++;
        --nclusters;
        if (!star3) prev = -1;
      } else {
        prev = u;
      }
    }
  }
  for (int v = 0; v < n; ++v) {
    int r = find(v);
    rep[v] = r;
    matched[v] = (r != v || kids[v] > 0) ? 1 : 0;
  }
}

Clustering ref_cluster_level(const Hypergraph& h, int stop_at, int c_max,
                             uint64_t seed, int max_net) {
  const int n = h.nverts;
  Clustering c;
  c.fine2coarse.assign(n, -1);
  c.ncoarse = n;
  if (n <= 1) {
    for (int v = 0; v < n; ++v) c.fine2coarse[v] = v;
    return c;
  }
  std::vector<int> rep(n), order(n);
  std::iota(rep.begin(), rep.end(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int> cw = h.v_w;
  // A vertex is matched once it joined a cluster or another vertex joined it.
  // Only unmatched vertices rate, so every member points straight at its rep.
  std::vector<char> matched(n, 0);
  TouchAcc rate(n);
  // Each neighbour vertex is rated on its own and v joins that vertex's
  // cluster (KaHyPar ml_style). DIST_PATOH_REF_RATING=cluster sums the rating
  // over every pin of a cluster instead (Mt-KaHyPar).
  const char* rv = getenv("DIST_PATOH_REF_RATING");
  const bool per_vertex = !(rv && std::string(rv) == "cluster");
  int nclusters = n;
  const bool use_domain = experiment_domain_on();
  const bool dom_filter = use_domain && experiment_domain_filter();
  const char* sync_env = getenv("DIST_PATOH_REF_SYNC");
  const bool sync = sync_env && sync_env[0] == '1';
  bool bf_rating = false, bf_oracle = false;
  int bf_words = 2;
  std::vector<uint64_t> bf_bits;
  if (const char* e = getenv("DIST_PATOH_BF_RATING")) bf_rating = e[0] == '1';
  if (const char* e = getenv("DIST_PATOH_BF_ORACLE")) bf_oracle = e[0] == '1';
  if (bf_rating || bf_oracle) {
    int bits = 128;
    if (const char* e = getenv("DIST_PATOH_BF_BITS")) {
      int b = std::atoi(e);
      if (b == 256) bits = 256;
    }
    bf_words = bits / 64;
    bf_bits.assign((size_t)n * bf_words, 0);
    for (int v = 0; v < n; ++v) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int esz = h.e_ptr[e + 1] - h.e_ptr[e];
        if (esz <= 1 || esz > max_net) continue;
        uint64_t hsh = (uint64_t)(uint32_t)e * 0x9e3779b97f4a7c15ull;
        hsh = (hsh ^ (hsh >> 30)) * 0xbf58476d1ce4e5b9ull;
        hsh ^= hsh >> 27;
        for (int kbit = 0; kbit < 4; ++kbit) {
          int bit = (int)((hsh >> (kbit * 8)) & (uint64_t)(bits - 1));
          bf_bits[(size_t)v * bf_words + (bit / 64)] |= 1ull << (bit % 64);
        }
      }
    }
  }
  int diff_r = 0;
  if (const char* e = getenv("DIST_PATOH_REF_DIFF")) diff_r = std::max(0, std::atoi(e));
  std::vector<float> diff_x;
  if (diff_r > 0) diff_x = diffusion_embedding(h, diff_r, seed);
  auto diff_scale = [&](int a, int b) {
    const float* xa = &diff_x[(size_t)a * diff_r];
    const float* xb = &diff_x[(size_t)b * diff_r];
    double s = 0.0;
    for (int r = 0; r < diff_r; ++r) {
      double d = (double)xa[r] - (double)xb[r];
      s += d * d;
    }
    return 1.0 / (1.0 + std::sqrt(s));
  };
  if (ref_star_on()) {
    star_absorb_pass(h, stop_at, c_max, seed, max_net, use_domain, rep, cw, matched,
                     nclusters);
  } else if (sync) {
    sync_match_rounds(h, stop_at, c_max, seed, max_net, per_vertex, use_domain, rep,
                      cw, matched, nclusters);
  } else
  for (int v : order) {
    if (nclusters <= stop_at) break;
    if (matched[v]) continue;
    rate.begin();
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.e_ptr[e + 1] - h.e_ptr[e];
      if (esz <= 1 || esz > max_net) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        int r = per_vertex ? u : rep[u];
        if (r == v) continue;
        rate.add(r, w);
      }
    }
    int best = -1;
    double best_score = 0.0;
    uint64_t best_key = 0;
    bool best_unmatched = false;
    int bf_best = -1, bf_ov = -1;
    uint64_t bf_key = 0;
    double bf_exact = 0.0;
    for (int r : rate.touched) {
      double sc = rate.acc[r];
      rate.acc[r] = 0.0;
      int tr = rep[r];
      if (tr == v) continue;
      if (cw[tr] + h.v_w[v] > c_max) continue;
      if (dom_filter && !experiment_same_domain(v, tr)) continue;
      if (diff_r > 0) sc *= diff_scale(v, r);
      // Ties prefer an unmatched target, then a seeded key: equal ratings are
      // common on unit-weight meshes and an id tie-break would follow the
      // input ordering.
      bool um = !matched[tr];
      uint64_t key = lsh_order_key(r, seed);
      double exact = sc;
      if ((bf_rating || bf_oracle) && r >= 0 && r < n) {
        int ov = bf_overlap(bf_bits, bf_words, v, r);
        if (bf_rating) sc = (double)ov;
        if (bf_oracle && (bf_best < 0 || ov > bf_ov || (ov == bf_ov && key < bf_key))) {
          bf_best = r;
          bf_ov = ov;
          bf_key = key;
          bf_exact = exact;
        }
      }
      bool better = best < 0 || sc > best_score ||
                    (sc == best_score &&
                     (um > best_unmatched ||
                      (um == best_unmatched && key < best_key)));
      if (better) {
        best = r;
        best_score = sc;
        best_key = key;
        best_unmatched = um;
      }
    }
    if (best < 0) continue;
    int tr = rep[best];
    if (use_domain && experiment_reject_merge(v, tr)) continue;
    if (bf_oracle && !bf_rating) {
      int b = degree_bucket(h.v_ptr[v + 1] - h.v_ptr[v]);
      g_bf.total[b]++;
      g_bf.exact[b] += best_score;
      g_bf.kept[b] += (bf_best == best) ? best_score : bf_exact;
      if (bf_best == best) g_bf.agree[b]++;
    }
    rep[v] = tr;
    cw[tr] += h.v_w[v];
    matched[v] = matched[tr] = 1;
    --nclusters;
  }
  // Two-hop clustering. The rating above ignores nets larger than max_net, so
  // a degree-1 vertex whose only net is large never sees a neighbour. Those
  // hub leaves share that net's other pins. Pack unmatched leaves of the same
  // net into clusters under c_max (KaMinPar / Mt-KaHyPar), including nets the
  // rating skipped. stop_at still limits the level's shrink.
  // DIST_PATOH_REF_TWOHOP=0 keeps the textbook rating pass.
  const char* twohop_env = getenv("DIST_PATOH_REF_TWOHOP");
  const bool twohop = !(twohop_env && twohop_env[0] == '0');
  if (twohop && nclusters > stop_at) {
    std::vector<int> only_net(n, -1);
    for (int v = 0; v < n; ++v) {
      if (matched[v]) continue;
      int seen = 0, which = -1;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int esz = h.e_ptr[e + 1] - h.e_ptr[e];
        if (esz < 2) continue;
        ++seen;
        which = e;
        if (seen > 1) break;
      }
      if (seen == 1) only_net[v] = which;
    }
    std::vector<int> leaf_n(h.nnets, 0);
    for (int v = 0; v < n; ++v)
      if (only_net[v] >= 0) ++leaf_n[only_net[v]];
    std::vector<int> slot(h.nnets, -1);
    for (int v : order) {
      if (nclusters <= stop_at) break;
      int e = only_net[v];
      if (e < 0 || leaf_n[e] < 2 || matched[v]) continue;
      int r = slot[e];
      if (r < 0) {
        slot[e] = v;
        continue;
      }
      int tr = rep[r];
      if (tr == v || cw[tr] + h.v_w[v] > c_max ||
          (use_domain && experiment_reject_merge(v, tr))) {
        slot[e] = v;
        continue;
      }
      rep[v] = tr;
      cw[tr] += h.v_w[v];
      matched[v] = matched[tr] = 1;
      --nclusters;
    }
  }
  if (const char* e = getenv("DIST_PATOH_REF_CC")) {
    int tau = std::atoi(e);
    if (tau > 1 && nclusters > stop_at)
      merge_components_into(h, rep, cw, matched, nclusters, c_max, tau, stop_at);
  }
  if (const char* e = getenv("DIST_PATOH_REF_SLASH")) {
    int hubs = std::atoi(e);
    if (hubs > 0 && nclusters > stop_at)
      slash_merge_into(h, rep, cw, matched, nclusters, c_max, hubs, stop_at);
  }
#ifndef DIST_BENCHMARK
  if (bf_oracle && !bf_rating) {
    int64_t ag = 0, tot = 0, ag32 = 0, tot32 = 0;
    double kept = 0, ex = 0, kept32 = 0, ex32 = 0;
    for (int b = 0; b < 8; ++b) {
      ag += g_bf.agree[b];
      tot += g_bf.total[b];
      kept += g_bf.kept[b];
      ex += g_bf.exact[b];
      if (b >= 5) {
        ag32 += g_bf.agree[b];
        tot32 += g_bf.total[b];
        kept32 += g_bf.kept[b];
        ex32 += g_bf.exact[b];
      }
    }
    std::fprintf(stderr,
                 "[bf] agree=%lld/%lld ge32=%lld/%lld kept=%.3f kept32=%.3f\n",
                 (long long)ag, (long long)tot, (long long)ag32, (long long)tot32,
                 ex > 0 ? kept / ex : 1.0, ex32 > 0 ? kept32 / ex32 : 1.0);
  }
#endif
  std::vector<int> remap(n, -1);
  int nn = 0;
  for (int v = 0; v < n; ++v) {
    int r = rep[v];
    if (remap[r] < 0) remap[r] = nn++;
    c.fine2coarse[v] = remap[r];
  }
  c.ncoarse = nn;
  return c;
}

Clustering phg_cluster_level(const Hypergraph& h, int stop_at, int c_max,
                             uint64_t seed, int max_exact_net, int lp_rounds,
                             int big_net_sample) {
  const int kExactMax = std::max(2, max_exact_net);
  const int n = h.nverts;
  Clustering c;
  c.fine2coarse.assign(n, -1);
  c.ncoarse = n;
  if (n <= 1) {
    for (int v = 0; v < n; ++v) c.fine2coarse[v] = v;
    return c;
  }
  std::vector<int> rep(n), order(n);
  std::iota(rep.begin(), rep.end(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int> cw = h.v_w;
  std::vector<char> matched(n, 0);
  std::vector<char> has_ge2(n, 0);
  int n_conn = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.e_ptr[e + 1] - h.e_ptr[e];
    if (esz < 2) continue;
    for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
      int u = h.e_pins[s];
      if (u >= 0 && u < n && !has_ge2[u]) {
        has_ge2[u] = 1;
        ++n_conn;
      }
    }
  }
  // 2.5x shrink of the connected vertices: n_conn / 2.5 remain, so 60% merge.
  const int m_max = (int)std::ceil(0.6 * (double)n_conn);
  int conn_merged = 0;
  TouchAcc rate(n);
  int nclusters = n;
  // floor(0.25*|V|). Nets in (kExactMax, lp_hi] are the LP band.
  const int lp_hi = (int)std::floor(0.25 * (double)n);

  auto best_partner = [&](int v, int min_esz, int max_esz) -> int {
    rate.begin();
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      int esz = h.e_ptr[e + 1] - h.e_ptr[e];
      if (esz < min_esz || esz > max_esz) continue;
      double w = (double)h.e_w[e] / (double)(esz - 1);
      int step = (big_net_sample > 0 && esz > 2048) ? std::max(1, esz / big_net_sample) : 1;
      int off = step > 1 ? (e % step) : 0;
      for (int s = h.e_ptr[e] + off; s < h.e_ptr[e + 1]; s += step) {
        int u = h.e_pins[s];
        // Exact pass rates each neighbour vertex. LP rates its cluster.
        int r = min_esz > kExactMax ? rep[u] : u;
        if (r == v) continue;
        rate.add(r, w);
      }
    }
    int best = -1;
    double best_score = 0.0;
    uint64_t best_key = 0;
    bool best_unmatched = false;
    for (int r : rate.touched) {
      double sc = rate.acc[r];
      rate.acc[r] = 0.0;
      int tr = rep[r];
      if (tr == v) continue;
      if (cw[tr] + h.v_w[v] > c_max) continue;
      bool um = !matched[tr];
      uint64_t key = lsh_order_key(r, seed);
      bool better = best < 0 || sc > best_score ||
                    (sc == best_score &&
                     (um > best_unmatched ||
                      (um == best_unmatched && key < best_key)));
      if (better) {
        best = r;
        best_score = sc;
        best_key = key;
        best_unmatched = um;
      }
    }
    return best;
  };

  auto take = [&](int v, int best) {
    int tr = rep[best];
    rep[v] = tr;
    cw[tr] += h.v_w[v];
    matched[v] = matched[tr] = 1;
    --nclusters;
  };

  for (int v : order) {
    if (nclusters <= stop_at || conn_merged >= m_max) break;
    if (matched[v] || !has_ge2[v]) continue;
    int best = best_partner(v, 2, kExactMax);
    if (best < 0) continue;
    take(v, best);
    ++conn_merged;
  }
  for (int round = 0; round < lp_rounds && nclusters > stop_at && conn_merged < m_max &&
                      lp_hi > kExactMax;
       ++round) {
    bool any = false;
    for (int v : order) {
      if (nclusters <= stop_at || conn_merged >= m_max) break;
      if (matched[v] || !has_ge2[v]) continue;
      int best = best_partner(v, kExactMax + 1, lp_hi);
      if (best < 0) continue;
      take(v, best);
      ++conn_merged;
      any = true;
    }
    if (!any) break;
  }
  // Isolates do not change the cut. Pack them so a level full of empty rows
  // still shrinks; fall back to pairwise packing up to c_max on total stall.
  auto pack_isolated_clusters = [&]() {
    int tw = std::max(1, h.total_weight());
    int iso_cap = std::max(2, (int)std::ceil(2.5 * (double)tw / (double)n));
    if (c_max < iso_cap) iso_cap = c_max;
    if (iso_cap < 1) iso_cap = 1;
    int cur = -1;
    for (int v : order) {
      if (nclusters <= stop_at) break;
      if (matched[v] || has_ge2[v]) continue;
      if (cur < 0 || cw[cur] + h.v_w[v] > iso_cap) {
        cur = v;
      } else {
        rep[v] = cur;
        cw[cur] += h.v_w[v];
        matched[v] = matched[cur] = 1;
        --nclusters;
      }
    }
    if (nclusters == n && nclusters > stop_at) {
      int cur2 = -1;
      for (int v : order) {
        if (nclusters <= stop_at) break;
        if (matched[v] || has_ge2[v]) continue;
        if (cur2 < 0 || cw[cur2] + h.v_w[v] > c_max) {
          cur2 = v;
        } else {
          rep[v] = cur2;
          cw[cur2] += h.v_w[v];
          matched[v] = matched[cur2] = 1;
          --nclusters;
          cur2 = -1;
        }
      }
    }
  };
  pack_isolated_clusters();
  std::vector<int> remap(n, -1);
  int nn = 0;
  for (int v = 0; v < n; ++v) {
    int r = rep[v];
    if (remap[r] < 0) remap[r] = nn++;
    c.fine2coarse[v] = remap[r];
  }
  c.ncoarse = nn;
  return c;
}

void coarse_census(const Hypergraph& h, int cap, int big_net) {
  const int n = h.nverts;
  const char* tag = getenv("DIST_PATOH_CENSUS");
  if (!tag || !tag[0]) tag = "1";
  if (big_net < 1) big_net = 1;
  if (cap < 1) cap = 1;

  std::vector<int> net_size(h.nnets, 0);
  int64_t pins = 0, large_pins = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.e_ptr[e + 1] - h.e_ptr[e];
    net_size[e] = esz;
    pins += esz;
    if (esz > big_net) large_pins += esz;
  }

  // 0 isolated, 1 only-large, 2 at-cap (tentative), 3 mergeable.
  std::vector<unsigned char> cls(n, 0);
  std::vector<int> degree(n, 0);
  int isolated = 0, only_large = 0, pending = 0;
  for (int v = 0; v < n; ++v) {
    degree[v] = h.v_ptr[v + 1] - h.v_ptr[v];
    bool ge2 = false, small = false;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int esz = net_size[h.v_nets[t]];
      if (esz < 2) continue;
      ge2 = true;
      if (esz <= big_net) small = true;
    }
    if (!ge2) {
      cls[v] = 0;
      ++isolated;
    } else if (!small) {
      cls[v] = 1;
      ++only_large;
    } else {
      cls[v] = 2;
      ++pending;
    }
  }

  int mergeable = 0;
  for (int e = 0; e < h.nnets; ++e) {
    int esz = net_size[e];
    if (esz < 2 || esz > big_net) continue;
    int min_w = INT_MAX, second = INT_MAX, min_count = 0;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int w = h.v_w[h.e_pins[t]];
      if (w < min_w) {
        second = min_w;
        min_w = w;
        min_count = 1;
      } else if (w == min_w) {
        ++min_count;
      } else if (w < second) {
        second = w;
      }
    }
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      if (cls[v] != 2) continue;
      int wv = h.v_w[v];
      int other = (wv == min_w && min_count == 1) ? second : min_w;
      if (other == INT_MAX) continue;
      if ((long long)wv + other <= cap) {
        cls[v] = 3;
        ++mergeable;
        --pending;
      }
    }
  }
  int at_cap = pending;

  std::vector<int> leaf_count(h.nnets, 0);
  int deg1 = 0;
  for (int v = 0; v < n; ++v) {
    if (degree[v] != 1) continue;
    ++deg1;
    int e = h.v_nets[h.v_ptr[v]];
    if (e >= 0 && e < h.nnets) ++leaf_count[e];
  }
  int hub_leaves = 0, hub_leaves_10 = 0, hub_only_large = 0, max_leaf_net = 0;
  for (int e = 0; e < h.nnets; ++e)
    if (leaf_count[e] > max_leaf_net) max_leaf_net = leaf_count[e];
  for (int v = 0; v < n; ++v) {
    if (degree[v] != 1) continue;
    int e = h.v_nets[h.v_ptr[v]];
    int lc = (e >= 0 && e < h.nnets) ? leaf_count[e] : 0;
    if (lc >= 2) {
      ++hub_leaves;
      if (cls[v] == 1) ++hub_only_large;
    }
    if (lc >= 10) ++hub_leaves_10;
  }

  double share = pins > 0 ? (double)large_pins / (double)pins : 0.0;
  fprintf(stderr,
          "[census] tag=%s n=%d nets=%d cap=%d big_net=%d isolated=%d "
          "only_large=%d at_cap=%d mergeable=%d pins=%lld large_pins=%lld "
          "pin_share_large=%.6f deg1=%d hub_leaves=%d hub_leaves_10=%d "
          "hub_only_large=%d max_leaf_net=%d\n",
          tag, n, h.nnets, cap, big_net, isolated, only_large, at_cap,
          mergeable, (long long)pins, (long long)large_pins, share, deg1,
          hub_leaves, hub_leaves_10, hub_only_large, max_leaf_net);
  fflush(stderr);
}

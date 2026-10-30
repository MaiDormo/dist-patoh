#include "lsh_cluster.hpp"
#include "comm.hpp"
#include "hypergraph.hpp"
#include "sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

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

#include "dist.hpp"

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
  std::unordered_map<uint64_t, double> score;
  bool any = false;
  int cap = c_max;

  for (int round = 0; round < max_rounds; ++round) {
    if (nc <= target) break;
    // Score(cu,cv) = sum_e w(e)/(|e|-1) over shared nets (same down-weighting
    // as the singleton fallback, so hub nets cannot dominate the matching).
    score.clear();
    score.reserve(std::min<size_t>((size_t)nc * 4, (size_t)1 << 20));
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
          score[key] += w;
        }
    }
    // Greedy maximal matching by score: mutual-best with an id tie-break
    // collapses when many pairs share the same weight (ties always pick the
    // lowest id), so sort the edge list instead.
    std::vector<std::pair<double, std::pair<int, int>>> edges;
    edges.reserve(score.size());
    for (auto& kv : score) {
      int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xffffffffu);
      edges.push_back({kv.second, {a, b}});
    }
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
  std::vector<char> used(h.nverts, 0);
  int nmerged = 0;
  for (auto& e : edges) {
    int a = e.second.first, b = e.second.second;
    if (used[a] || used[b]) continue;
    if (cw[a] + cw[b] > c_max) continue;
    uf[b] = a;
    cw[a] += cw[b];
    used[a] = used[b] = 1;
    nmerged++;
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
  std::vector<char> used(h.nverts, 0);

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

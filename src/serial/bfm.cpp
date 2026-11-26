#include "serial/bfm.hpp"
#include "serial/comm.hpp"
#include "serial/dist.hpp"
#include "serial/hypergraph.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

int exact_gain_from_ghost(const Hypergraph& h, int v) {
  int p = h.part[v];
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int s0 = std::min(2, h.sigma[(size_t)e * 2]);
    int s1 = std::min(2, h.sigma[(size_t)e * 2 + 1]);
    if (p == 0) {
      if (s0 == 1) g += h.e_w[e];
      if (s1 == 0) g -= h.e_w[e];
    } else {
      if (s1 == 1) g += h.e_w[e];
      if (s0 == 0) g -= h.e_w[e];
    }
  }
  return g;
}

// ---- Jet-style 2-stage conditional gain filter (afterburner) ----
// Stage 1 (caller): static-gain candidates C sorted by pi=(g,-w,v).
// Stage 2 (here): tilde{g}(v) = gain of v->to assuming ALL higher-priority
// candidates execute. On a 2-pin cut net e={u,v} with pi(u)>pi(v), u keeps
// +w(e) while v's conditional gain drops by 2w(e), so v is stripped and the
// pair never swaps sides. Returns F={v: tilde>0} sorted by tilde desc.
static Frontier jet_filter_bisect(const Hypergraph& h, Frontier C,
                                  double gain_floor, bool rerank,
                                  double afterburner_keep) {
  if (C.moves.empty()) return C;
  std::vector<int> cur_part = h.part;
  std::vector<int> cur_sigma = h.sigma;
  struct Scored {
    Move m;
    int cg;
  };
  std::vector<Scored> sc;
  sc.reserve(C.moves.size());
  for (auto& m : C.moves) {
    int v = m.v, to = m.to;
    int from = cur_part[v];
    int g = 0;
    if (from != to) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int s0 = cur_sigma[(size_t)e * 2], s1 = cur_sigma[(size_t)e * 2 + 1];
        int w = h.e_w[e];
        if (from == 0) {
          if (s0 == 1) g += w;
          if (s1 == 0) g -= w;
        } else {
          if (s1 == 1) g += w;
          if (s0 == 0) g -= w;
        }
      }
    }
    sc.push_back({m, g});
    // apply m tentatively (all higher-priority assumed executed)
    if (from != to) {
      cur_part[v] = to;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        cur_sigma[(size_t)e * 2 + from]--;
        cur_sigma[(size_t)e * 2 + to]++;
      }
    }
  }
  Frontier F;
  int maxcg = INT_MIN;
  for (auto& s : sc) maxcg = std::max(maxcg, s.cg);
  if (maxcg <= 0) return F;  // no productive conditional moves: stop
  double ak = afterburner_keep;
  if (!(ak > 0.0 && ak <= 1.0)) ak = 0.25;
  double keep = -std::max(gain_floor, ak * (double)maxcg);
  for (auto& s : sc)
    if ((double)s.cg >= keep) {
      Move m = s.m;
      m.gain = s.cg;  // re-rank by conditional gain
      F.moves.push_back(m);
    }
  if (rerank) {
    std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
      if (a.gain != b.gain) return a.gain > b.gain;
      if (a.w != b.w) return a.w < b.w;
      return a.v < b.v;
    });
  } else {
    // Filter-only mode: the frontier keeps the static-gain order, so it must
    // also carry the static gain.  Leaving the conditional gain here would
    // break the documented "sorted by gain" contract.
    for (size_t i = 0; i < F.moves.size(); ++i) {
      int v = F.moves[i].v;
      int from = h.part[v];
      int g = 0;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
        int w = h.e_w[e];
        if (from == 0) {
          if (s0 == 1) g += w;
          if (s1 == 0) g -= w;
        } else {
          if (s1 == 1) g += w;
          if (s0 == 0) g -= w;
        }
      }
      F.moves[i].gain = g;
    }
  }
  return F;
}

Frontier gain_filter_frontier(const Hypergraph& h, double phi, int nemu_gpus,
                              CommLog* comm, double gain_floor, int jet_mode,
                              double afterburner_keep, int frontier_cap) {
  // Per-emu-GPU 1D strips over vertices; local exact gains vs committed Pi.
  // One pass collects candidates and the strip max; the band filter then
  // compacts the candidate list instead of re-scanning the vertex range.
  std::vector<std::vector<Move>> local(nemu_gpus);
#pragma omp parallel for schedule(static)
  for (int g = 0; g < nemu_gpus; ++g) {
    int r0 = (int64_t)h.nverts * g / nemu_gpus;
    int r1 = (int64_t)h.nverts * (g + 1) / nemu_gpus;
    int gmax = INT_MIN;
    int nbound = 0;
    std::vector<Move>& out = local[g];
    for (int v = r0; v < r1; ++v) {
      if (!is_boundary(h, v)) continue;
      nbound++;
      int gv = exact_gain(h, v);
      if (gv > gmax) gmax = gv;
      out.push_back({v, h.part[v] ^ 1, gv, h.v_w[v]});
    }
    if (gmax == INT_MIN) {  // no boundary verts on this strip
      out.clear();
      continue;
    }
    // Absolute floor: with integer gains, -phi*gmax in (-1,0) means "g >= 0",
    // which strips every negative move whenever gmax <= 3.
    double keep = -std::max(gain_floor, phi * (double)gmax);
    size_t w = 0;
    for (size_t i = 0; i < out.size(); ++i)
      if ((double)out[i].gain >= keep) out[w++] = out[i];
    out.resize(w);
    if (getenv("DIST_PATOH_FILTER_DEBUG") && nbound > 0)
      fprintf(stderr, "[filter] strip=%d boundary=%d candidates=%zu gmax=%d\n",
              g, nbound, out.size(), gmax);
  }
  Frontier C;
  size_t n = 0;
  for (auto& l : local) n += l.size();
  C.moves.reserve(n);
  for (auto& l : local) C.moves.insert(C.moves.end(), l.begin(), l.end());
  // priority order: gain desc, lighter vertex, smaller id
  std::sort(C.moves.begin(), C.moves.end(), [](const Move& a, const Move& b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.w != b.w) return a.w < b.w;
    return a.v < b.v;
  });
  // Cap frontier to top-N by static gain before Jet (0 = unlimited).
  if (frontier_cap > 0 && (int)C.moves.size() > frontier_cap)
    C.moves.resize((size_t)frontier_cap);
  // Stage 2: Jet conditional filter strips destructive swaps before scan.
  size_t ncand = C.moves.size();
  Frontier F;
  if (jet_mode == 0)
    F = std::move(C);
  else
    F = jet_filter_bisect(h, std::move(C), gain_floor, jet_mode == 1,
                          afterburner_keep);
  if (getenv("DIST_PATOH_FILTER_DEBUG"))
    fprintf(stderr, "[filter] pre_jet=%zu post_jet=%zu\n", ncand,
            F.moves.size());
  if (comm && !F.moves.empty())
    comm->log_frontier((int64_t)F.moves.size() * 16,
                       (int64_t)F.moves.size());  // (v,to,g,c) records
  return F;
}

// Per-net impulse events on the owner (single-node: all nets local).
// Exact in all cases: each net is simulated along the prefix order at its own
// pins' positions, emitting -w(e) on uncut->cut and +w(e) on cut->uncut.
// Nets can transition several times per frontier (cut->uncut->cut); single-pin
// moves on large balanced nets never transition (slack => 0, no false
// conflicts on hubs). Work is parallel over touched nets only; one array
// reduction + one scan follow, exactly the doc's architecture.
//
// INVERTED (frontier-driven): iterate frontier in order and append (pos,from)
// to per-net event lists. Since i increases, each net's list is already sorted
// — no per-net std::sort. Cost O(sum_{v in F} |I(v)|), not O(total pins).
// Frontier-driven impulse with a reusable per-net event chain.  The previous
// version allocated vector<vector<pair>> of size |N| (and cleared a |N|-byte
// seen array) on every round, i.e. O(|N|) per reconcile instead of O(|F|).
namespace {
struct ImpulseScratch {
  std::vector<int> head;   // net -> first event in the chain (-1 = none)
  std::vector<int> next;   // event -> next event on the same net
  std::vector<int> pos;    // event -> 1-based frontier position
  std::vector<int> from;   // event -> source part
  std::vector<int> seen;   // net already touched in this call
  std::vector<int> touched;
  std::vector<int> chain;  // scratch for reversing a net's chain
};
}  // namespace

std::vector<int> compute_impulse(const Hypergraph& h, const Frontier& F,
                                 CommLog* comm) {
  int q = (int)F.moves.size();
  std::vector<int> D(q + 1, 0);
  if (q == 0) return D;
  if (h.nnets == 0) return D;
  static thread_local ImpulseScratch sc;
  if ((int)sc.head.size() < h.nnets) {
    sc.head.assign(h.nnets, -1);
    sc.seen.assign(h.nnets, 0);
  }
  sc.touched.clear();
  sc.next.clear();
  sc.pos.clear();
  sc.from.clear();
  // Build per-net chains in decreasing position order (prepend); a net's
  // chain is then reversed once when it is simulated.
  for (int i = 0; i < q; ++i) {
    int v = F.moves[i].v;
    int from = h.part[v];
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets) continue;
      if (!sc.seen[e]) {
        sc.seen[e] = 1;
        sc.head[e] = -1;
        sc.touched.push_back(e);
      }
      sc.next.push_back(sc.head[e]);
      sc.pos.push_back(i + 1);
      sc.from.push_back(from);
      sc.head[e] = (int)sc.next.size() - 1;
    }
  }
  for (int e : sc.touched) {
    int A = h.sigma[(size_t)e * 2], B = h.sigma[(size_t)e * 2 + 1];
    if (A > 0 || B > 0) {
      sc.chain.clear();
      for (int x = sc.head[e]; x >= 0; x = sc.next[x]) sc.chain.push_back(x);
      if (comm && h.net_size(e) >= 64) {
        comm->hub_impulse_events += (int64_t)sc.chain.size();
        comm->hub_impulse_pins += (int64_t)h.net_size(e);
      }
      int a = 0, b = 0;  // moved out of part 0 / part 1 so far
      bool cut = (A > 0 && B > 0);
      for (auto it = sc.chain.rbegin(); it != sc.chain.rend(); ++it) {
        int x = *it;
        if (sc.from[x] == 0)
          a++;
        else
          b++;
        int side0 = A - a + b, side1 = a + B - b;
        bool nowcut = (side0 > 0 && side1 > 0);
        if (nowcut != cut) {
          D[sc.pos[x]] += nowcut ? -h.e_w[e] : h.e_w[e];
          cut = nowcut;
        }
      }
    }
    sc.head[e] = -1;
    sc.seen[e] = 0;
  }
  return D;
}

ReconcileResult reconcile_frontier(const Hypergraph& h, const Frontier& F,
                                   double eps, CommLog* comm) {
  ReconcileResult r;
  int q = (int)F.moves.size();
  if (q == 0) return r;
  std::vector<int> D = compute_impulse(h, F, comm);
  int total = h.total_weight();
  int w0, w1;
  h.part_weights(w0, w1);
  // prefix scan: exact cut change + directional weights
  std::vector<int> Delta(q + 1, 0), into0(q + 1, 0), into1(q + 1, 0);
  for (int j = 1; j <= q; ++j) {
    Delta[j] = Delta[j - 1] + D[j];
    into0[j] = into0[j - 1] + (F.moves[j - 1].to == 0 ? F.moves[j - 1].w : 0);
    into1[j] = into1[j - 1] + (F.moves[j - 1].to == 1 ? F.moves[j - 1].w : 0);
  }
  auto bal = [&](int j) {
    int p0 = w0 - into1[j] + into0[j];
    int p1 = w1 - into0[j] + into1[j];
    return balanced_parts(p0, p1, total, eps);
  };
  int best = 0, bestd = 0;
  for (int j = 1; j <= q; ++j)
    if (Delta[j] > bestd && bal(j)) {
      bestd = Delta[j];
      best = j;
    }
  // direction-aware repair: argmax prefix may overload one part; drop only
  // lowest-priority moves INTO the overloaded part (never relieving moves).
  int argmax = 0, maxd = 0;
  for (int j = 1; j <= q; ++j)
    if (Delta[j] > maxd) {
      maxd = Delta[j];
      argmax = j;
    }
  std::vector<int> repaired;
  int repd = 0;
  if (argmax > 0 && !bal(argmax)) {
    int p0 = w0 - into1[argmax] + into0[argmax];
    int p1 = w1 - into0[argmax] + into1[argmax];
    double avg = total / 2.0;
    double cap = (1.0 + eps) * avg;
    int over = (p0 > cap) ? 0 : 1;  // the overloaded part
    std::vector<char> drop(q + 1, 0);
    // walk prefix from lowest priority (end) back, dropping moves INTO the
    // overloaded part only (relieving moves are never candidates).
    int cp0 = p0, cp1 = p1;
    for (int j = argmax; j >= 1; --j) {
      if ((over == 0 && cp0 <= cap) || (over == 1 && cp1 <= cap)) break;
      if (F.moves[j - 1].to == over) {
        drop[j] = 1;
        if (over == 0) {
          cp0 -= F.moves[j - 1].w;
          cp1 += F.moves[j - 1].w;
        } else {
          cp1 -= F.moves[j - 1].w;
          cp0 += F.moves[j - 1].w;
        }
      }
    }
    // Dropping moves INTO `over` returns their weight to the other part, which
    // may push that part over the cap instead.  A repaired prefix is only
    // admissible if BOTH sides end within eps (same rule as bal(j)).
    if (balanced_parts(cp0, cp1, total, eps)) {
      for (int j = 1; j <= argmax; ++j)
        if (!drop[j]) repaired.push_back(j - 1);
      // Fast exact re-evaluation: impulse scan on the kept sub-frontier
      // (strictly O(sum|I| kept)), no full-graph copy/recompute.
      Frontier Fk;
      Fk.moves.reserve(repaired.size());
      std::vector<int> rsorted = repaired;
      std::sort(rsorted.begin(), rsorted.end());
      for (int idx : rsorted) Fk.moves.push_back(F.moves[idx]);
      std::vector<int> Dk = compute_impulse(h, Fk, comm);
      repd = 0;
      for (size_t j = 1; j < Dk.size(); ++j) repd += Dk[j];
    }
  }
  if (!repaired.empty() && repd > bestd) {
    r.commit_idx = repaired;
    r.delta = repd;
    // `repaired` is a subset, not a prefix: report how many moves are
    // actually committed, otherwise j*/|F| is meaningless in the stats.
    r.jstar = (int)repaired.size();
    r.repaired = true;
  } else {
    r.commit_idx.resize(best);
    for (int j = 0; j < best; ++j) r.commit_idx[j] = j;
    r.delta = bestd;
    r.jstar = best;
  }
  if (comm)
    comm->log_reconcile(
        (int64_t)(q + 1) * 4 + 2 * 8);  // impulse array D + 2 scalars
  return r;
}

std::vector<int> brute_prefix_deltas(Hypergraph h, const Frontier& F) {
  std::vector<int> out;
  out.reserve(F.moves.size() + 1);
  int c0 = cut_size(h);
  out.push_back(0);
  for (auto& m : F.moves) {
    h.part[m.v] ^= 1;
    recompute_sigma(h);
    out.push_back(c0 - cut_size(h));
  }
  return out;
}

// Incremental sigma: only nets incident to committed verts are touched,
// O(sum|I(committed)|) instead of O(total pins).
static void incremental_apply(Hypergraph& h, int v, int to) {
  int from = h.part[v];
  if (from == to) return;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    h.sigma[(size_t)e * 2 + from]--;
    h.sigma[(size_t)e * 2 + to]++;
  }
  h.part[v] = to;
}

void commit_moves(Hypergraph& h, const Frontier& F, const ReconcileResult& r,
                  CommLog* comm, const Dist* dist) {
  int changed = 0;
  int64_t pin_touch = 0;

  std::vector<int> touched_nets;
  for (int idx : r.commit_idx) {
    int v = F.moves[idx].v;
    if (h.part[v] == F.moves[idx].to) continue;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      touched_nets.push_back(h.v_nets[t]);
    }
  }
  std::sort(touched_nets.begin(), touched_nets.end());
  touched_nets.erase(std::unique(touched_nets.begin(), touched_nets.end()), touched_nets.end());

  std::vector<int> s0_before(touched_nets.size()), s1_before(touched_nets.size());
  for (size_t i = 0; i < touched_nets.size(); ++i) {
    int e = touched_nets[i];
    s0_before[i] = h.sigma[(size_t)e * 2];
    s1_before[i] = h.sigma[(size_t)e * 2 + 1];
  }

  for (int idx : r.commit_idx) {
    int v = F.moves[idx].v;
    if (h.part[v] == F.moves[idx].to) continue;
    pin_touch += h.v_ptr[v + 1] - h.v_ptr[v];
    incremental_apply(h, v, F.moves[idx].to);
    changed++;
  }

  if (comm) {
    int64_t raw_updates = 0;
    int64_t slack_filtered = 0;
    for (size_t i = 0; i < touched_nets.size(); ++i) {
      int e = touched_nets[i];
      int s0_b = s0_before[i], s1_b = s1_before[i];
      int s0_a = h.sigma[(size_t)e * 2], s1_a = h.sigma[(size_t)e * 2 + 1];
      int receivers = 1;
      if (dist && e < (int)dist->net_gpu_mask.size()) {
        uint64_t mask = dist->net_gpu_mask[e];
        int pop = 0;
        while (mask) { pop += (mask & 1); mask >>= 1; }
        receivers = std::max(1, pop - 1);
      }
      raw_updates += (std::abs(s0_a - s0_b) + std::abs(s1_a - s1_b)) * receivers;
      bool c0 = (std::min(2, s0_b) != std::min(2, s0_a));
      bool c1 = (std::min(2, s1_b) != std::min(2, s1_a));
      if (c0 || c1) {
        slack_filtered += (c0 + c1) * receivers;
      }
    }
    comm->raw_mirror_updates += raw_updates;
    comm->slack_filtered_updates += slack_filtered;
    comm->log_mirrors((int64_t)changed * 8 + pin_touch * 4);
    comm->log_reconcile(2 * 8);  // all-reduce part weights
  }
}

// Balance-restoration frontier: only moves from overloaded -> underloaded,
// sorted by gain-per-weight, exact impulse scan, commit best balanced prefix
// even if Delta<=0 (repairs overload that cut-driven passes cannot fix).
static bool rebalance_once(Hypergraph& h, double eps, CommLog* comm,
                           int* moved_out, const Dist* dist = nullptr) {
  if (moved_out) *moved_out = 0;
  int total = h.total_weight();
  int w0, w1;
  h.part_weights(w0, w1);
  double avg = total / 2.0, cap = (1.0 + eps) * avg;
  if (w0 <= cap && w1 <= cap) return false;
  int over = (w0 > cap) ? 0 : 1;
  Frontier F;
  for (int v = 0; v < h.nverts; ++v) {
    if (h.part[v] != over) continue;
    if (!is_boundary(h, v)) continue;
    int g = exact_gain(h, v);
    F.moves.push_back({v, over ^ 1, g, h.v_w[v]});
  }
  if (F.moves.empty()) {
    // No boundary move helps (disconnected): allow interior overload moves.
    for (int v = 0; v < h.nverts; ++v) {
      if (h.part[v] != over) continue;
      int g = exact_gain(h, v);
      F.moves.push_back({v, over ^ 1, g, h.v_w[v]});
    }
  }
  if (F.moves.empty()) return false;
  std::sort(F.moves.begin(), F.moves.end(), [](const Move& a, const Move& b) {
    double ga = (double)a.gain / (double)std::max(1, a.w);
    double gb = (double)b.gain / (double)std::max(1, b.w);
    if (ga != gb) return ga > gb;
    if (a.gain != b.gain) return a.gain > b.gain;
    return a.v < b.v;
  });
  ReconcileResult r = reconcile_frontier(h, F, eps, comm);
  // reconcile only commits Delta>0; for repair accept best balanced prefix
  // even when non-positive, as long as it restores balance.
  if (!r.commit_idx.empty() && r.delta > 0) {
    commit_moves(h, F, r, comm, dist);
    if (moved_out) *moved_out = (int)r.commit_idx.size();
    return true;
  }
  // Fallback: shortest balanced prefix (even at cut cost).
  std::vector<int> D = compute_impulse(h, F);
  std::vector<int> Delta(F.moves.size() + 1, 0), into0(F.moves.size() + 1, 0),
      into1(F.moves.size() + 1, 0);
  for (size_t j = 1; j <= F.moves.size(); ++j) {
    Delta[j] = Delta[j - 1] + D[j];
    into0[j] = into0[j - 1] + (F.moves[j - 1].to == 0 ? F.moves[j - 1].w : 0);
    into1[j] = into1[j - 1] + (F.moves[j - 1].to == 1 ? F.moves[j - 1].w : 0);
  }
  // Shortest balanced prefix (even at cut cost): first j that restores balance.
  int best = -1, bestd = INT_MIN;
  for (size_t j = 1; j <= F.moves.size(); ++j) {
    int p0 = w0 - into1[j] + into0[j], p1 = w1 - into0[j] + into1[j];
    if (balanced_parts(p0, p1, total, eps)) {
      best = (int)j;
      bestd = Delta[j];
      break;
    }
  }
  if (best < 0) return false;
  ReconcileResult rr;
  rr.commit_idx.resize(best);
  for (int j = 0; j < best; ++j) rr.commit_idx[j] = j;
  rr.delta = bestd;
  rr.jstar = best;
  rr.repaired = true;
  commit_moves(h, F, rr, comm, dist);
  if (moved_out) *moved_out = best;
  return true;
}

BfmStats distributed_bfm(Hypergraph& h, double eps, double phi, int maxrounds,
                         int nemu_gpus, CommLog* comm, double gain_floor,
                         int jet_mode, bool jet_keepbest, int patience,
                         double afterburner_keep, int frontier_cap,
                         const Dist* dist) {
  BfmStats st;
  // If input is overloaded (init missed balance), repair first — otherwise
  // every cut-driven round exits at 0 without fixing overload.
  for (int i = 0; i < 4; ++i) {
    int w0, w1, nmoved = 0;
    h.part_weights(w0, w1);
    if (balanced_parts(w0, w1, h.total_weight(), eps)) break;
    if (!rebalance_once(h, eps, comm, &nmoved, dist)) break;
    st.rounds++;
    st.moved += nmoved;
  }
  // Jet keep-best: accept rounds even when Delta<=0, track best cut, stop after
  // `patience` non-improving rounds (doc §Efficient version). Default off =
  // descent-only (historical behaviour).
  std::vector<int> best_part = h.part;
  int best_cut = cut_size(h);
  int remain = patience;
  for (int rd = 0; rd < maxrounds; ++rd) {
    Frontier F = gain_filter_frontier(h, phi, nemu_gpus, comm, gain_floor,
                                      jet_mode, afterburner_keep, frontier_cap);
    // Gains are per-slice sums; one column ReduceScatter per round if Px > 1.
    if (comm) comm->note_column_reduce(h.nverts);
    st.sizes.push_back((int)F.moves.size());
    if (F.moves.empty()) {
      st.depths.push_back(0);
      break;
    }
    ReconcileResult r = reconcile_frontier(h, F, eps, comm);
    if (r.delta <= 0) {
      if (jet_keepbest) {
        // Accept the best balanced prefix even when Delta<=0 (Jet semantics).
        // reconcile_frontier only returns Delta>0; rebuild the best feasible
        // prefix here (same impulse scan, no sign filter).
        std::vector<int> D = compute_impulse(h, F);
        int q = (int)F.moves.size();
        int w0, w1, total = h.total_weight();
        h.part_weights(w0, w1);
        std::vector<int> Delta(q + 1, 0), into0(q + 1, 0), into1(q + 1, 0);
        for (int j = 1; j <= q; ++j) {
          Delta[j] = Delta[j - 1] + D[j];
          into0[j] =
              into0[j - 1] + (F.moves[j - 1].to == 0 ? F.moves[j - 1].w : 0);
          into1[j] =
              into1[j - 1] + (F.moves[j - 1].to == 1 ? F.moves[j - 1].w : 0);
        }
        int best = 0, bestd = INT_MIN;
        for (int j = 1; j <= q; ++j) {
          int p0 = w0 - into1[j] + into0[j], p1 = w1 - into0[j] + into1[j];
          if (balanced_parts(p0, p1, total, eps) && Delta[j] > bestd) {
            bestd = Delta[j];
            best = j;
          }
        }
        if (best > 0) {
          ReconcileResult rr;
          rr.commit_idx.resize(best);
          for (int j = 0; j < best; ++j) rr.commit_idx[j] = j;
          rr.delta = bestd;
          rr.jstar = best;
          commit_moves(h, F, rr, comm, dist);
          st.rounds++;
          st.moved += best;
          st.depths.push_back(best);
          int c = cut_size(h);
          if (c < best_cut) {
            best_cut = c;
            best_part = h.part;
            remain = patience;
          } else if (--remain <= 0) {
            h.part = best_part;
            recompute_sigma(h);
            break;
          }
          continue;
        }
      }
      // Descent-only: try one repair step before giving up.
      int w0, w1;
      h.part_weights(w0, w1);
      int nmoved = 0;
      if (!balanced_parts(w0, w1, h.total_weight(), eps) &&
          rebalance_once(h, eps, comm, &nmoved, dist)) {
        st.rounds++;
        st.moved += nmoved;
        st.depths.push_back(0);
        continue;
      }
      st.depths.push_back(0);
      break;
    }
    commit_moves(h, F, r, comm, dist);
    st.rounds++;
    st.moved += (int)r.commit_idx.size();
    st.depths.push_back(r.jstar);
    if (jet_keepbest) {
      int c = cut_size(h);
      if (c < best_cut) {
        best_cut = c;
        best_part = h.part;
        remain = patience;
      } else if (--remain <= 0) {
        h.part = best_part;
        recompute_sigma(h);
        break;
      }
    }
  }
  if (jet_keepbest) {
    h.part = best_part;
    recompute_sigma(h);
  }
  return st;
}

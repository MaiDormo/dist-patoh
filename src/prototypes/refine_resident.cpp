#include "prototypes/refine_resident.hpp"
#include "serial/experiments.hpp"

#include "serial/hypergraph.hpp"

#include <climits>
#include <cstdio>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef RESIDENT_CUDA
int resident_gpu_bind(int ngpu, const KWayState& h, int* gpus_out,
                      int64_t* initial_copy_out, int64_t* topology_out);
int resident_gpu_propose(int topk, double phi, double gain_floor,
                         std::vector<std::vector<Move>>& per_gpu, int64_t* frontier_bytes);
int resident_gpu_set_nccl(int enable);
void resident_gpu_exchange_times(int64_t* gather_us, int64_t* gather_bytes, int64_t* bcast_us,
                                 int64_t* bcast_bytes);
int64_t resident_gpu_apply(int nmoves, const int* verts, const int* tos);
void resident_gpu_compare(const int* sigma, const int* part, int* sigma_bad, int* part_bad);
void resident_gpu_release();
#endif

namespace {

struct ApplyList {
  std::vector<int> v, to;
  int64_t changed_bytes = 0;
};

int vertex_weight(const KWayState& h, int v) {
  if (v < 0 || v >= (int)h.v_w.size()) return 1;
  return h.v_w[v];
}

// One move per boundary vertex: best destination by kway_gain, then the
// slice threshold, then the top K. Mirrors the per-GPU proposal.
std::vector<Move> propose_slice(const KWayState& h, int r0, int r1, double phi,
                                double gain_floor, int topk) {
  std::vector<Move> out;
  if (r1 <= r0 || h.k <= 1) return out;
  int gmax = INT_MIN;
  out.reserve((size_t)(r1 - r0) / 8 + 1);
  for (int v = r0; v < r1; ++v) {
    int from = h.part[v];
    if (from < 0 || from >= h.k) continue;
    if (!kway_is_boundary(h, v)) continue;
    int bt = -1, bg = INT_MIN;
    for (int to = 0; to < h.k; ++to) {
      if (to == from) continue;
      int g = kway_gain(h, v, to);
      if (g > bg || (g == bg && to < bt)) {
        bg = g;
        bt = to;
      }
    }
    if (bt < 0) continue;
    if (bg > gmax) gmax = bg;
    out.push_back({v, bt, bg, vertex_weight(h, v)});
  }
  if (gmax == INT_MIN) {
    out.clear();
    return out;
  }
  double keep = resident_gain_keep(gmax, phi, gain_floor);
  size_t w = 0;
  for (size_t i = 0; i < out.size(); ++i)
    if ((double)out[i].gain >= keep) out[w++] = out[i];
  out.resize(w);
  std::sort(out.begin(), out.end(), ResidentMoveOrder{});
  if (topk > 0 && (int)out.size() > topk) out.resize((size_t)topk);
  return out;
}

std::vector<std::vector<Move>> propose_all(const KWayState& h, int ngpu, double phi,
                                           double gain_floor, int topk) {
  if (ngpu < 1) ngpu = 1;
  std::vector<std::vector<Move>> local(ngpu);
#pragma omp parallel for schedule(static)
  for (int d = 0; d < ngpu; ++d) {
    int r0 = 0, r1 = 0;
    resident_vertex_slice(h.nverts, ngpu, d, r0, r1);
    local[d] = propose_slice(h, r0, r1, phi, gain_floor, topk);
  }
  return local;
}

std::vector<Move> flatten(const std::vector<std::vector<Move>>& slices) {
  std::vector<Move> all;
  for (const auto& s : slices) all.insert(all.end(), s.begin(), s.end());
  std::sort(all.begin(), all.end(), ResidentMoveOrder{});
  return all;
}

bool same_move(const Move& a, const Move& b) {
  return a.v == b.v && a.to == b.to && a.gain == b.gain && a.w == b.w;
}

int count_move_diff(const std::vector<Move>& a_in, const std::vector<Move>& b_in, int round) {
  std::vector<Move> a = a_in, b = b_in;
  std::sort(a.begin(), a.end(), ResidentMoveOrder{});
  std::sort(b.begin(), b.end(), ResidentMoveOrder{});
  int diff = 0;
  int printed = 0;
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    if (i < a.size() && j < b.size() && same_move(a[i], b[j])) {
      ++i;
      ++j;
      continue;
    }
    ++diff;
    bool take_a = j >= b.size() || (i < a.size() && ResidentMoveOrder{}(a[i], b[j]));
    if (printed < 5) {
      const Move& m = take_a ? a[i] : b[j];
      std::fprintf(stderr,
                   "[resident] round %d frontier mismatch %s v=%d to=%d gain=%d w=%d\n", round,
                   take_a ? "gpu" : "cpu", m.v, m.to, m.gain, m.w);
      ++printed;
    }
    if (take_a) ++i;
    else ++j;
  }
  return diff;
}

// Jet conditional filter copied from kway_jet_filter. That helper is private
// to kway_fm.cpp; the arithmetic and the 0.25 band are unchanged.
Frontier resident_jet_filter(const KWayState& h, Frontier C, double gain_floor) {
  if (C.moves.empty()) return C;
  std::vector<int> cur_part = h.part;
  std::vector<int> cur_sigma = h.sigma;
  struct Scored {
    Move m;
    int cg;
  };
  std::vector<Scored> sc;
  sc.reserve(C.moves.size());
  int k = h.k;
  for (auto& m : C.moves) {
    int v = m.v, to = m.to;
    int from = cur_part[v];
    int g = 0;
    if (from != to && from >= 0 && from < k && to >= 0 && to < k) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        size_t base = (size_t)e * k;
        int lambda = 0;
        for (int p = 0; p < k; ++p)
          if (cur_sigma[base + p] > 0) lambda++;
        int na = lambda;
        if (cur_sigma[base + from] == 1) na--;
        if (cur_sigma[base + to] == 0) na++;
        g += (lambda - 1) * h.e_w[e] - (na - 1) * h.e_w[e];
      }
    }
    sc.push_back({m, g});
    if (from != to && from >= 0 && from < k && to >= 0 && to < k) {
      cur_part[v] = to;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        trans_observe(cur_sigma[(size_t)e * k + from], cur_sigma[(size_t)e * k + to],
                      h.e_ptr[e + 1] - h.e_ptr[e]);
        cur_sigma[(size_t)e * k + from]--;
        cur_sigma[(size_t)e * k + to]++;
      }
    }
  }
  Frontier F;
  int maxcg = INT_MIN;
  for (auto& s : sc) maxcg = std::max(maxcg, s.cg);
  if (maxcg <= 0) return F;
  double keep = -std::max(gain_floor, 0.25 * (double)maxcg);
  for (auto& s : sc)
    if ((double)s.cg >= keep) {
      Move m = s.m;
      m.gain = s.cg;
      F.moves.push_back(m);
    }
  std::sort(F.moves.begin(), F.moves.end(), ResidentMoveOrder{});
  return F;
}

ApplyList build_apply(const KWayState& h, const Frontier& F, const std::vector<int>& idx) {
  ApplyList a;
  std::vector<uint64_t> keys;
  a.v.reserve(idx.size());
  a.to.reserve(idx.size());
  for (int i : idx) {
    if (i < 0 || i >= (int)F.moves.size()) continue;
    const Move& m = F.moves[i];
    if (m.v < 0 || m.v >= h.nverts) continue;
    int from = h.part[m.v];
    if (from == m.to) continue;
    a.v.push_back(m.v);
    a.to.push_back(m.to);
    if (from < 0 || from >= h.k || m.to < 0 || m.to >= h.k) continue;
    for (int t = h.v_ptr[m.v]; t < h.v_ptr[m.v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets) continue;
      keys.push_back((uint64_t)(uint32_t)e << 32 | (uint32_t)from);
      keys.push_back((uint64_t)(uint32_t)e << 32 | (uint32_t)m.to);
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  a.changed_bytes = (int64_t)keys.size() * (int64_t)sizeof(int);
  return a;
}

int64_t model_frontier_bytes(const KWayState& h, int ngpu,
                            const std::vector<std::vector<Move>>& slices) {
  int64_t bytes = 0;
  for (int d = 0; d < ngpu; ++d) {
    int r0 = 0, r1 = 0;
    resident_vertex_slice(h.nverts, ngpu, d, r0, r1);
    if (r1 <= r0) continue;
    int n = d < (int)slices.size() ? (int)slices[d].size() : 0;
    // 4-byte gmax reset plus 4-byte gmax read, then one 16-byte record per move.
    bytes += 8 + (int64_t)n * (int64_t)sizeof(Move);
  }
  return bytes;
}

#ifdef RESIDENT_CUDA
struct GpuGuard {
  bool armed = false;
  ~GpuGuard() {
    if (armed) resident_gpu_release();
  }
};
#endif

ResidentStats run_resident(KWayState& h, const ResidentParams& p, bool want_gpu) {
  ResidentStats st;
  st.cut_before = (h.k > 1 && h.nnets > 0) ? kway_cut(h) : 0;
  st.cut_after = st.cut_before;
  int ngpu = p.ngpu < 1 ? 1 : p.ngpu;
  st.gpus = ngpu;
  int topk = p.topk < 1 ? 1 : p.topk;
  int maxrounds = p.maxrounds < 0 ? 0 : p.maxrounds;
  if (h.nverts <= 0 || h.k <= 1) {
    st.note = "empty";
    return st;
  }

#ifdef RESIDENT_CUDA
  GpuGuard guard;
  if (want_gpu) {
    int got = 0;
    int64_t init_b = 0, topo_b = 0;
    if (resident_gpu_bind(ngpu, h, &got, &init_b, &topo_b) != 1) {
      st.note = "GPU bind failed, falling back to CPU";
      st.used_gpu = false;
      return st;
    }
    guard.armed = true;
    st.used_gpu = true;
    st.gpus = got;
    ngpu = got;
    st.initial_copy_bytes = init_b;
    st.topology_bytes = topo_b;
    st.note = "gpu";
    if (p.exchange == 1) {
      if (ngpu < 2) {
        st.note = "gpu";
      } else if (resident_gpu_set_nccl(1) != 1) {
        st.note = "NCCL init failed, host merge";
        std::fprintf(stderr, "[resident] %s\n", st.note.c_str());
      } else {
        st.note = "gpu-nccl";
      }
    }
  }
#else
  (void)want_gpu;
#endif
  if (!st.used_gpu) {
    st.initial_copy_bytes = (int64_t)ngpu * (int64_t)h.nnets * h.k * (int64_t)sizeof(int);
    st.note = "cpu";
  }

  for (int rd = 0; rd < maxrounds; ++rd) {
    std::vector<std::vector<Move>> slices;
    int64_t fbytes = 0;
    bool verify = p.verify_rounds < 0 || rd < p.verify_rounds;
    if (st.used_gpu) {
#ifdef RESIDENT_CUDA
      if (resident_gpu_propose(topk, p.phi, p.gain_floor, slices, &fbytes) != 1) {
        st.note = "GPU propose failed";
        st.frontier_mismatches += 1;
        break;
      }
      if (verify) {
        std::vector<std::vector<Move>> cpu_slices =
            propose_all(h, ngpu, p.phi, p.gain_floor, topk);
        st.frontier_mismatches += count_move_diff(flatten(slices), flatten(cpu_slices), rd);
        for (const auto& s : slices) {
          for (const Move& m : s) {
            if (m.v < 0 || m.v >= h.nverts || m.to < 0 || m.to >= h.k) {
              st.gain_mismatches++;
              continue;
            }
            if (kway_gain(h, m.v, m.to) != m.gain) {
              if (st.gain_mismatches < 5)
                std::fprintf(stderr,
                             "[resident] round %d gain mismatch v=%d to=%d gpu=%d cpu=%d\n", rd,
                             m.v, m.to, m.gain, kway_gain(h, m.v, m.to));
              st.gain_mismatches++;
            }
          }
        }
      }
#else
      st.note = "GPU propose failed";
      st.frontier_mismatches += 1;
      break;
#endif
    } else {
      slices = propose_all(h, ngpu, p.phi, p.gain_floor, topk);
      fbytes = model_frontier_bytes(h, ngpu, slices);
    }

    int frontier_n = 0;
    for (const auto& s : slices) frontier_n += (int)s.size();
    Frontier C;
    C.moves = flatten(slices);
    Frontier F = resident_jet_filter(h, std::move(C), p.gain_floor);

    ResidentRoundLog log;
    log.frontier_n = frontier_n;
    log.jet_n = (int)F.moves.size();
    log.frontier_bytes = fbytes;
    if (st.used_gpu) {
#ifdef RESIDENT_CUDA
      resident_gpu_exchange_times(&log.nccl_gather_us, &log.nccl_gather_bytes, nullptr, nullptr);
#endif
    }

    if (!F.moves.empty()) {
      KWayReconcileResult rec = kway_reconcile(h, F, p.eps, nullptr);
      if (rec.delta > 0 && !rec.commit_idx.empty()) {
        ApplyList apply = build_apply(h, F, rec.commit_idx);
        log.committed = (int)apply.v.size();
        log.changed_counter_bytes = apply.changed_bytes;
        log.move_list_bytes = (int64_t)apply.v.size() * 2 * (int64_t)sizeof(int) * ngpu;
        kway_commit(h, F, rec, nullptr, nullptr);
        if (st.used_gpu && !apply.v.empty()) {
#ifdef RESIDENT_CUDA
          int64_t sent = resident_gpu_apply(log.committed, apply.v.data(), apply.to.data());
          if (sent < 0) {
            st.note = "GPU apply failed";
            st.sigma_mismatches += 1;
          } else {
            log.move_list_bytes = sent;
            resident_gpu_exchange_times(nullptr, nullptr, &log.nccl_bcast_us, &log.nccl_bcast_bytes);
          }
#endif
        }
        st.moved += log.committed;
      }
    }

    st.frontier_bytes += log.frontier_bytes;
    st.move_list_bytes += log.move_list_bytes;
    st.changed_counter_bytes += log.changed_counter_bytes;
    st.rounds_log.push_back(log);
    st.rounds++;
    if (log.committed == 0) break;
  }

#ifdef RESIDENT_CUDA
  if (guard.armed) {
    int sb = 0, pb = 0;
    resident_gpu_compare(h.sigma.data(), h.part.data(), &sb, &pb);
    st.sigma_mismatches += sb;
    st.device_part_mismatches += pb;
  }
#endif
  st.cut_after = kway_cut(h);
  return st;
}

}  // namespace

ResidentStats resident_refine_cpu(KWayState& h, const ResidentParams& p) {
  return run_resident(h, p, false);
}

ResidentStats resident_refine(KWayState& h, const ResidentParams& p) {
  if (h.k > 16) {
    std::fprintf(stderr, "[resident] k=%d > 16, falling back to CPU\n", h.k);
    ResidentStats st = resident_refine_cpu(h, p);
    st.used_gpu = false;
    st.note = "k>16 CPU fallback";
    return st;
  }
#ifdef RESIDENT_CUDA
  ResidentStats st = run_resident(h, p, true);
  if (st.used_gpu || st.note == "GPU propose failed" || st.note == "GPU apply failed") return st;
  if (st.note.empty()) st.note = "GPU unavailable, falling back to CPU";
  std::fprintf(stderr, "[resident] %s\n", st.note.c_str());
  ResidentStats cpu = resident_refine_cpu(h, p);
  cpu.used_gpu = false;
  cpu.note = st.note;
  return cpu;
#else
  std::fprintf(stderr, "[resident] CUDA not built, falling back to CPU\n");
  ResidentStats st = resident_refine_cpu(h, p);
  st.used_gpu = false;
  st.note = "no CUDA build, CPU fallback";
  return st;
#endif
}

ResidentStats resident_refine_bisection(Hypergraph& h, const ResidentParams& p) {
  KWayState ks;
  ks.nverts = h.nverts;
  ks.nnets = h.nnets;
  ks.k = 2;
  ks.v_w.swap(h.v_w);
  ks.e_w.swap(h.e_w);
  ks.v_ptr.swap(h.v_ptr);
  ks.v_nets.swap(h.v_nets);
  ks.e_ptr.swap(h.e_ptr);
  ks.e_pins.swap(h.e_pins);
  ks.part.swap(h.part);
  ks.sigma.swap(h.sigma);
  ResidentParams pk = p;
  ResidentStats st = resident_refine(ks, pk);
  h.v_w.swap(ks.v_w);
  h.e_w.swap(ks.e_w);
  h.v_ptr.swap(ks.v_ptr);
  h.v_nets.swap(ks.v_nets);
  h.e_ptr.swap(ks.e_ptr);
  h.e_pins.swap(ks.e_pins);
  h.part.swap(ks.part);
  h.sigma.swap(ks.sigma);
  return st;
}

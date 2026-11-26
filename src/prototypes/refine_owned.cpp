#include "prototypes/refine_owned.hpp"

#include "serial/hypergraph.hpp"
#include "serial/kway_fm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef OWNED_CUDA
int owned_gpu_bind(int ngpu, int nverts, int nnets, int k, const int* v_ptr,
                   const int* v_nets, const int* e_w, const int* sigma, const int* part,
                   int* gpus_out, int64_t* resident_out);
int64_t owned_gpu_snapshot(int* partial_sum, unsigned char* crit);
int64_t owned_gpu_apply(int nmoves, const int* verts, const int* tos);
void owned_gpu_release();
#endif

namespace {

struct Prop {
  int v, to, g;
};

void apply_move(KWayState& h, int v, int to) {
  int from = h.part[v];
  if (from == to) return;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    h.sigma[(size_t)e * h.k + from]--;
    h.sigma[(size_t)e * h.k + to]++;
  }
  h.part[v] = to;
}

bool under_cap(const std::vector<int>& w, int to, int vw, int total, int k, double eps) {
  double cap = (1.0 + eps) * (double)total / (double)std::max(k, 1);
  return (double)w[to] + vw <= cap + 1e-9;
}

void cpu_partials(const KWayState& h, int* partial, unsigned char* crit) {
  int k = h.k;
  int n = h.nverts;
#pragma omp parallel for schedule(static)
  for (int v = 0; v < n; ++v) {
    int from = h.part[v];
    unsigned char c = 0;
    if (from >= 0 && from < k) {
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        if (e < 0 || e >= h.nnets) continue;
        if (h.sigma[(size_t)e * k + from] == 1) {
          c = 1;
          break;
        }
      }
      if (c) {
        for (int to = 0; to < k; ++to) {
          if (to == from) continue;
          partial[(size_t)v * k + to] = kway_gain(h, v, to);
        }
      }
    }
    crit[v] = c;
  }
}

}  // namespace

OwnedStats owned_refine(KWayState& h, double eps, int maxrounds, int ngpu) {
  OwnedStats st;
  if (ngpu < 1) ngpu = 1;
  if (maxrounds < 1) maxrounds = 1;
  st.gpus = ngpu;
  if (h.nverts <= 0 || h.k <= 1) return st;

  bool gpu = false;
#ifdef OWNED_CUDA
  if (h.k <= 16) {
    int got = 0;
    int64_t resident = 0;
    if (owned_gpu_bind(ngpu, h.nverts, h.nnets, h.k, h.v_ptr.data(), h.v_nets.data(),
                       h.e_w.data(), h.sigma.data(), h.part.data(), &got, &resident) == 1) {
      gpu = true;
      st.gpus = got;
      st.resident_bytes = resident;
    }
  }
#endif
  if (!gpu) {
    st.gpus = ngpu;
    st.resident_bytes = (int64_t)h.nnets * h.k * (int64_t)sizeof(int);
  }

  std::vector<int> partial((size_t)h.nverts * h.k, 0);
  std::vector<unsigned char> crit(h.nverts, 0);
  std::vector<int> weight(h.k, 0);
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p >= 0 && p < h.k) weight[p] += h.v_w.empty() ? 1 : h.v_w[v];
  }
  int total = 0;
  for (int x : weight) total += x;

  for (int rd = 0; rd < maxrounds; ++rd) {
    std::fill(partial.begin(), partial.end(), 0);
    std::fill(crit.begin(), crit.end(), 0);
    bool used_gpu = false;
#ifdef OWNED_CUDA
    if (gpu) {
      st.cross_bytes += owned_gpu_snapshot(partial.data(), crit.data());
      int checked = 0, bad = 0;
      int marked = 0;
      for (unsigned char c : crit)
        if (c) marked++;
      int limit = h.nverts <= 80000 ? std::max(marked, 1) : 2000;
      int stride = marked > limit ? marked / limit : 1;
      int seen = 0;
      for (int v = 0; v < h.nverts && checked < limit * h.k; ++v) {
        if (!crit[v]) continue;
        if (seen++ % stride) continue;
        int from = h.part[v];
        for (int to = 0; to < h.k; ++to) {
          if (to == from) continue;
          if (partial[(size_t)v * h.k + to] != kway_gain(h, v, to)) bad++;
          checked++;
        }
      }
      if (bad) {
        st.mismatches += bad;
        std::fprintf(stderr, "[owned] round %d GPU/CPU gain mismatches %d / %d\n", rd, bad,
                     checked);
        std::fill(partial.begin(), partial.end(), 0);
        std::fill(crit.begin(), crit.end(), 0);
        cpu_partials(h, partial.data(), crit.data());
      } else {
        used_gpu = true;
      }
    }
#else
    (void)used_gpu;
#endif
    if (!used_gpu) cpu_partials(h, partial.data(), crit.data());

    std::vector<Prop> props;
    props.reserve(1024);
    for (int v = 0; v < h.nverts; ++v) {
      if (!crit[v]) continue;
      int from = h.part[v];
      if (from < 0 || from >= h.k) continue;
      int bt = -1, bg = 0;
      bool any = false;
      for (int to = 0; to < h.k; ++to) {
        if (to == from) continue;
        int g = partial[(size_t)v * h.k + to];
        if (!any || g > bg || (g == bg && to < bt)) {
          any = true;
          bg = g;
          bt = to;
        }
      }
      if (any && bg > 0) props.push_back({v, bt, bg});
    }
    std::sort(props.begin(), props.end(), [](const Prop& a, const Prop& b) {
      if (a.g != b.g) return a.g > b.g;
      return a.v < b.v;
    });
    st.proposed += (int)props.size();
    std::vector<int> mv, mt;
    int committed = 0;
    for (const Prop& p : props) {
      int from = h.part[p.v];
      if (from == p.to || from < 0 || from >= h.k) continue;
      int g = kway_gain(h, p.v, p.to);
      if (g <= 0) continue;
      int vw = h.v_w.empty() ? 1 : h.v_w[p.v];
      if (!under_cap(weight, p.to, vw, total, h.k, eps)) continue;
      apply_move(h, p.v, p.to);
      weight[from] -= vw;
      weight[p.to] += vw;
      mv.push_back(p.v);
      mt.push_back(p.to);
      committed++;
      st.moved++;
    }
    st.rounds++;
#ifdef OWNED_CUDA
    if (gpu && committed > 0)
      st.cross_bytes += owned_gpu_apply(committed, mv.data(), mt.data());
    else if (gpu)
      st.cross_bytes += 0;
#endif
    if (!gpu) {
      // One summed gain vector per critical vertex, plus the move list.
      st.cross_bytes += (int64_t)props.size() * h.k * (int64_t)sizeof(int);
      st.cross_bytes += (int64_t)committed * 8 * st.gpus;
    }
    if (committed == 0) break;
  }
#ifdef OWNED_CUDA
  if (gpu) owned_gpu_release();
#endif
  return st;
}

OwnedStats owned_refine_bisection(Hypergraph& h, double eps, int maxrounds, int ngpu) {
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
  OwnedStats st = owned_refine(ks, eps, maxrounds, ngpu);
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

static void apply_group_move(KWayState& h, int v, int to) {
  int from = h.part[v];
  if (from == to) return;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    h.sigma[(size_t)e * h.k + from]--;
    h.sigma[(size_t)e * h.k + to]++;
  }
  h.part[v] = to;
}

static int compound_gain(const KWayState& h, int e, int from, int to, const int* S, int ns) {
  int g = h.e_w.empty() ? 1 : h.e_w[e];
  std::vector<std::pair<int, int>> hits;
  for (int i = 0; i < ns; ++i) {
    int u = S[i];
    for (int t = h.v_ptr[u]; t < h.v_ptr[u + 1]; ++t) {
      int e2 = h.v_nets[t];
      if (e2 == e || e2 < 0 || e2 >= h.nnets) continue;
      hits.push_back({e2, 1});
    }
  }
  std::sort(hits.begin(), hits.end());
  for (size_t i = 0; i < hits.size();) {
    int e2 = hits[i].first;
    int m = 0;
    while (i < hits.size() && hits[i].first == e2) {
      m += hits[i].second;
      ++i;
    }
    int sA = h.sigma[(size_t)e2 * h.k + from];
    int sB = h.sigma[(size_t)e2 * h.k + to];
    int w = h.e_w.empty() ? 1 : h.e_w[e2];
    if (sA > 0 && sA == m) g += w;
    if (sB == 0 && m > 0) g -= w;
  }
  return g;
}

struct GProp {
  int net, from, to, gain, weight, rank, nv;
  int verts[3];
};

// One direction, A → B. Returns how many tuples were committed.
static int group_half_round(KWayState& h, int A, int B, double eps, int P, OwnedStats& st) {
  const int k = h.k;
  std::vector<GProp> props;
  props.reserve(256);
  for (int e = 0; e < h.nnets; ++e) {
    int esz = h.e_ptr[e + 1] - h.e_ptr[e];
    if (esz < 2 || esz > 64) continue;
    int we = h.e_w.empty() ? 1 : h.e_w[e];
    if (we == 0) continue;
    int sA = h.sigma[(size_t)e * k + A];
    int sB = h.sigma[(size_t)e * k + B];
    if (sA < 1 || sA > 3 || sB < 1) continue;
    GProp pr;
    pr.net = e;
    pr.from = A;
    pr.to = B;
    pr.nv = 0;
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1] && pr.nv < 3; ++t) {
      int v = h.e_pins[t];
      if (v < 0 || v >= h.nverts) continue;
      if (h.part[v] == A) pr.verts[pr.nv++] = v;
    }
    if (pr.nv != sA) continue;
    pr.gain = compound_gain(h, e, A, B, pr.verts, pr.nv);
    if (pr.gain <= 0) continue;
    pr.weight = 0;
    for (int i = 0; i < pr.nv; ++i) {
      int v = pr.verts[i];
      pr.weight += h.v_w.empty() ? 1 : h.v_w[v];
    }
    if (pr.weight <= 0) continue;
    pr.rank = owned_net_gpu(e, h.nnets, P);
    props.push_back(pr);
  }
  // Each vertex locks to its best tuple. A tuple survives only when every
  // member locked to it, so the survivors share no vertices.
  std::vector<int> lock(h.nverts, -1);
  std::vector<double> lock_score(h.nverts, 0.0);
  for (size_t i = 0; i < props.size(); ++i) {
    const GProp& pr = props[i];
    double ratio = (double)pr.gain / (double)pr.weight;
    for (int j = 0; j < pr.nv; ++j) {
      int v = pr.verts[j];
      int cur = lock[v];
      bool better = cur < 0 || ratio > lock_score[v] ||
                    (ratio == lock_score[v] && pr.net < props[cur].net);
      if (better) {
        lock[v] = (int)i;
        lock_score[v] = ratio;
      }
    }
  }
  std::vector<int> live;
  live.reserve(props.size());
  for (size_t i = 0; i < props.size(); ++i) {
    bool ok = true;
    for (int j = 0; j < props[i].nv; ++j)
      if (lock[props[i].verts[j]] != (int)i) ok = false;
    if (ok) live.push_back((int)i);
    else st.lock_drop++;
  }
  st.proposed += (int)live.size();
  std::sort(live.begin(), live.end(), [&](int ia, int ib) {
    const GProp& a = props[ia];
    const GProp& b = props[ib];
    double ra = (double)a.gain / (double)a.weight;
    double rb = (double)b.gain / (double)b.weight;
    if (ra != rb) return ra > rb;
    return a.net < b.net;
  });
  std::vector<long long> partw(k, 0);
  long long total = 0;
  for (int v = 0; v < h.nverts; ++v) {
    int p = h.part[v];
    if (p < 0 || p >= k) continue;
    int w = h.v_w.empty() ? 1 : h.v_w[v];
    partw[p] += w;
    total += w;
  }
  double cap = (1.0 + eps) * (double)total / (double)std::max(k, 1);
  std::vector<std::vector<int>> by_rank(P);
  for (int idx : live) by_rank[props[idx].rank].push_back(idx);
  int committed = 0;
  for (int p = 0; p < P; ++p) {
    double used = 0.0;
    for (int idx : by_rank[p]) {
      const GProp& pr = props[idx];
      bool stale = false;
      for (int j = 0; j < pr.nv; ++j)
        if (h.part[pr.verts[j]] != pr.from) stale = true;
      if (stale || h.sigma[(size_t)pr.net * k + pr.from] != pr.nv ||
          compound_gain(h, pr.net, pr.from, pr.to, pr.verts, pr.nv) <= 0) {
        st.gain_conflict++;
        continue;
      }
      double room = (cap - (double)partw[pr.to]) / (double)P;
      if (used + pr.weight > room + 1e-6) continue;
      used += pr.weight;
      for (int j = 0; j < pr.nv; ++j) apply_group_move(h, pr.verts[j], pr.to);
      ++committed;
      st.moved++;
    }
  }
  return committed;
}

OwnedStats group_refine(KWayState& h, double eps, int maxrounds, int nranks) {
  OwnedStats st;
  if (nranks < 1) nranks = 1;
  if (maxrounds < 1) maxrounds = 1;
  st.gpus = nranks;
  if (h.nverts <= 0 || h.k <= 1 || h.nnets <= 0) return st;
  const int P = nranks;
  const int k = h.k;
  for (int rd = 0; rd < maxrounds; ++rd) {
    std::vector<long long> partw(k, 0);
    for (int v = 0; v < h.nverts; ++v) {
      int p = h.part[v];
      if (p < 0 || p >= k) continue;
      partw[p] += h.v_w.empty() ? 1 : h.v_w[v];
    }
    int heavier = 0;
    for (int p = 1; p < k; ++p)
      if (partw[p] > partw[heavier]) heavier = p;
    int lighter = heavier == 0 ? 1 : 0;
    for (int p = 0; p < k; ++p)
      if (p != heavier && partw[p] < partw[lighter]) lighter = p;
    int committed = group_half_round(h, heavier, lighter, eps, P, st);
    committed += group_half_round(h, lighter, heavier, eps, P, st);
    st.rounds++;
    if (committed == 0) break;
  }
  return st;
}

OwnedStats group_refine_bisection(Hypergraph& h, double eps, int maxrounds, int nranks) {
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
  OwnedStats st = group_refine(ks, eps, maxrounds, nranks);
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

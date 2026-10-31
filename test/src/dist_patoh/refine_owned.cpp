#include "refine_owned.hpp"

#include "hypergraph.hpp"
#include "kway_fm.hpp"

#include <chrono>
#include <cstdio>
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

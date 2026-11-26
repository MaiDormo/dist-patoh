#include "serial/sketch.hpp"
#include "serial/hypergraph.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

Sketches compute_sketches(const Hypergraph& h, const SketchParams& p) {
  Sketches s;
  s.n = h.nverts;
  s.F = p.F;
  s.fp.assign((size_t)s.n * s.F, UINT32_MAX);
  s.empty.assign(s.n, 0);
#pragma omp parallel for schedule(static)
  for (int v = 0; v < h.nverts; ++v) {
    bool any = false;
    for (int f = 0; f < p.F; ++f) {
      uint64_t sf = p.seed ^ (uint64_t)(f + 1) * 0x9e3779b97f4a7c15ull;
      double best = std::numeric_limits<double>::infinity();
      uint32_t arg = UINT32_MAX;
      for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
        int e = h.v_nets[t];
        int esz = h.e_ptr[e + 1] - h.e_ptr[e];
        if (esz <= 1) continue;  // size-1 nets carry no cut signal
        uint64_t hh = splitmix64(((uint64_t)(uint32_t)e << 32) ^ sf);
        double u = (double)(hh >> 11) * (1.0 / 9007199254740992.0);
        if (u <= 0.0) u = 0.5 / 9007199254740992.0;
        double key;
        if (p.weighted) {
          double rate = (double)h.e_w[e] / (double)(esz - 1);  // w(e)/(|e|-1)
          key = -std::log(u) / rate;  // exponential race: small nets win
        } else {
          key = (double)(hh >> 11);  // classic MinHash
        }
        if (key < best) {
          best = key;
          arg = (uint32_t)e;
        }
      }
      s.fp[(size_t)v * s.F + f] = arg;
      if (arg != UINT32_MAX) any = true;
    }
    s.empty[v] = any ? 0 : 1;
  }
  return s;
}

uint64_t band_key_of(const Sketches& s, int v, int r) {
  return band_key_at(s, v, 0, r);
}

uint64_t band_key_at(const Sketches& s, int v, int off, int r) {
  uint64_t k = 1469598103934665603ull;  // FNV-1a over slice [off,off+r)
  for (int f = 0; f < r && off + f < s.F; ++f) {
    k ^= s.fp[(size_t)v * s.F + off + f] + 0x9e3779b97f4a7c15ull +
         (uint64_t)off * 0x9e3779b97f4a7c15ull;
    k *= 1099511628211ull;
  }
  return k;
}

double sketch_overlap(const Sketches& s, int a, int b) {
  if (a < 0 || b < 0 || a >= s.n || b >= s.n) return 0.0;
  // Two vertices with no usable nets would otherwise "agree" on all F entries
  // (all UINT32_MAX) and look perfectly similar.
  if (s.empty[a] || s.empty[b]) return 0.0;
  int agree = 0;
  for (int f = 0; f < s.F; ++f)
    if (s.fp[(size_t)a * s.F + f] == s.fp[(size_t)b * s.F + f]) agree++;
  return (double)agree / (double)s.F;
}

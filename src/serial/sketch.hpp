#pragma once
#include <cstdint>
#include <vector>

struct Hypergraph;

// Weighted MinHash sketches: net e scored by exponential race with rate
// w(e)/(|e|-1), so collision probability is proportional to shared
// small-net weight (PaToH heavy-connectivity signal). Unweighted mode =
// classic MinHash (for the ablation test).
struct SketchParams {
  int F = 16;
  int band_r = 2;  // band key width in hashes (candidate generator)
  int bands = 4;   // number of non-overlapping bands probed per level
  // Measured on sparse block-diagonal (4000v): theta=1/16 -> 3.3x shrink at
  // 99.3% block purity; 2/16 -> 2.1x at 99.5%; 6/16 -> 1.01x (stalls).
  // Sparse rows rarely share nets, so the bar must be low; the weight cap
  // and FM refinement absorb the few false merges.
  double theta = 2.0 / 16.0;  // sketch-overlap accept threshold
  // Verification must use the F-band_r hashes NOT used by the candidate band:
  // a band collision already gives band_r/F agreements, so checking the full
  // signature against theta <= band_r/F can never reject anything.
  int verify_min_agree = 3;        // agreements required on the non-band hashes
  bool verify_rest = false;        // ablation: verify on the non-band remainder
  uint64_t seed = 12345;
  bool weighted = true;
  // Visit order inside a band bucket. PaToH randomises it; id order
  // accidentally aligns with contiguous block structure. Measured: shuffle
  // helps consph k=2 (-7.3% cut) but costs the synthetic block case
  // (174 -> 185), so it stays off until coarsening quality is fixed.
  bool shuffle_order = false;
};

struct Sketches {
  int n = 0, F = 0;
  std::vector<uint32_t> fp;  // n*F argmin net ids (UINT32_MAX = empty domain)
  std::vector<char> empty;   // vertex has no usable nets (never clustered)
};

Sketches compute_sketches(const Hypergraph& h, const SketchParams& p);
uint64_t band_key_of(const Sketches& s, int v, int r);
uint64_t band_key_at(const Sketches& s, int v, int off, int r);
double sketch_overlap(const Sketches& s, int a, int b);  // fraction of F agreeing

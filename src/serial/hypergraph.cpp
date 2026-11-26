#include "serial/hypergraph.hpp"
#include "io/csr.hpp"

Hypergraph build_hypergraph(const CSR& a) {
  Hypergraph h;
  h.nverts = a.nrows;
  h.nnets = a.ncols;
  h.v_w.assign(h.nverts, 1);
  h.e_w.assign(h.nnets, 1);
  h.v_ptr = a.row_ptr;
  h.v_nets = a.col;
  h.part.assign(h.nverts, 0);
  // invert to net->pins
  h.e_ptr.assign(h.nnets + 1, 0);
  for (int c : a.col)
    if (c >= 0 && c < h.nnets) h.e_ptr[c + 1]++;
  for (int e = 0; e < h.nnets; ++e) h.e_ptr[e + 1] += h.e_ptr[e];
  h.e_pins.assign(h.e_ptr[h.nnets], -1);
  std::vector<int> fill = h.e_ptr;
  for (int v = 0; v < h.nverts; ++v)
    for (int t = a.row_ptr[v]; t < a.row_ptr[v + 1]; ++t) {
      int c = a.col[t];
      if (c >= 0 && c < h.nnets) h.e_pins[fill[c]++] = v;
    }
  recompute_sigma(h);
  return h;
}

void recompute_sigma(Hypergraph& h) {
  h.sigma.assign((size_t)h.nnets * 2, 0);
  for (int e = 0; e < h.nnets; ++e)
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      h.sigma[(size_t)e * 2 + h.part[v]]++;
    }
}

int Hypergraph::total_weight() const {
  int s = 0;
  for (int w : v_w) s += w;
  return s;
}

void Hypergraph::part_weights(int& w0, int& w1) const {
  w0 = w1 = 0;
  for (int v = 0; v < nverts; ++v)
    (part[v] == 0 ? w0 : w1) += v_w[v];
}

int cut_size(const Hypergraph& h) {
  int cut = 0;
  for (int e = 0; e < h.nnets; ++e)
    if (h.sigma[(size_t)e * 2] > 0 && h.sigma[(size_t)e * 2 + 1] > 0)
      cut += h.e_w[e];
  return cut;
}

int exact_gain(const Hypergraph& h, int v) {
  int p = h.part[v];
  int g = 0;
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    int s0 = h.sigma[(size_t)e * 2], s1 = h.sigma[(size_t)e * 2 + 1];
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

int brute_move_gain(const Hypergraph& h, int v) {
  Hypergraph c = h;  // independent path: flip + full cut recompute
  c.part[v] ^= 1;
  recompute_sigma(c);
  return cut_size(h) - cut_size(c);
}

bool is_boundary(const Hypergraph& h, int v) {
  for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
    int e = h.v_nets[t];
    if (h.sigma[(size_t)e * 2] > 0 && h.sigma[(size_t)e * 2 + 1] > 0) return true;
  }
  return false;
}

Hypergraph build_hypergraph_csr(int nverts, const std::vector<int>& vw,
                                const std::vector<std::vector<int>>& net_pins,
                                const std::vector<int>& net_w,
                                const std::vector<int>* init_part) {
  Hypergraph h;
  h.nverts = nverts;
  h.nnets = (int)net_pins.size();
  h.v_w = vw;
  h.e_w = net_w;
  h.e_ptr.assign(h.nnets + 1, 0);
  for (int e = 0; e < h.nnets; ++e) h.e_ptr[e + 1] = h.e_ptr[e] + (int)net_pins[e].size();
  h.e_pins.reserve((size_t)h.e_ptr.back());
  for (const auto& pins : net_pins) h.e_pins.insert(h.e_pins.end(), pins.begin(), pins.end());

  h.v_ptr.assign((size_t)h.nverts + 1, 0);
  for (int u : h.e_pins) {
    if (u >= 0 && u < h.nverts) h.v_ptr[u + 1]++;
  }
  for (int v = 0; v < h.nverts; ++v) h.v_ptr[v + 1] += h.v_ptr[v];
  h.v_nets.assign(h.e_pins.size(), 0);
  std::vector<int> fill = h.v_ptr;
  for (int e = 0; e < h.nnets; ++e) {
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int u = h.e_pins[t];
      if (u >= 0 && u < h.nverts) h.v_nets[fill[u]++] = e;
    }
  }
  if (init_part) {
    h.part = *init_part;
  } else {
    h.part.assign(h.nverts, 0);
  }
  recompute_sigma(h);
  return h;
}

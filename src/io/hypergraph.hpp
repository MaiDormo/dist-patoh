#pragma once
#include <vector>

struct CSR;  // fwd (csr.hpp)

// Bisection hypergraph: vertices = CSR rows, nets = CSR columns.
// Single-node CPU emulation (Px == 1): one process holds all pins, OpenMP
// threads stand in for GPUs/SMs. Column reduces are skipped (counter proves it).
struct Hypergraph {
  int nverts = 0;
  int nnets = 0;
  std::vector<int> v_w;    // vertex weights (unit unless contracted)
  std::vector<int> e_w;    // net weights
  std::vector<int> v_ptr;  // vertex -> incident nets (CSR over nets)
  std::vector<int> v_nets;
  std::vector<int> e_ptr;  // net -> pins (CSC over vertices)
  std::vector<int> e_pins;
  std::vector<int> part;   // {0,1} committed labels (owner-authoritative)
  std::vector<int> sigma;  // nnets*2 pin counts, sigma[e*2+k]

  int total_weight() const;
  void part_weights(int& w0, int& w1) const;
  int net_size(int e) const { return e_ptr[e + 1] - e_ptr[e]; }
};

Hypergraph build_hypergraph(const CSR& a);
/// Construct a Hypergraph and its dual v<->e CSR from explicit per-net pin lists.
Hypergraph build_hypergraph_csr(int nverts, const std::vector<int>& vw,
                                const std::vector<std::vector<int>>& net_pins,
                                const std::vector<int>& net_w,
                                const std::vector<int>* init_part = nullptr);
void recompute_sigma(Hypergraph& h);
int cut_size(const Hypergraph& h);  // connectivity cost (bisection: cut nets)
int brute_move_gain(const Hypergraph& h, int v);  // independent recompute
int exact_gain(const Hypergraph& h, int v);       // O(|I(v)|) vs sigma
bool is_boundary(const Hypergraph& h, int v);

inline bool balanced_parts(int w0, int w1, int total, double eps) {
  double avg = total / 2.0;
  return w0 <= (1.0 + eps) * avg && w1 <= (1.0 + eps) * avg;
}

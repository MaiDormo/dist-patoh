// Compare cut-band refinement strategies against the exact connectivity gain.
//   eval_refine_scale --self-check
//   eval_refine_scale --mtx graph.mtx --k 8 --rounds 3 --prefix 800 --csv out.csv
//   eval_refine_scale --window 1 --csv out.csv
#include <cstdio>
#include <string>

#include "csr.hpp"
#include "generators.hpp"
#include "mm_loader.hpp"
#include "../src/dist_patoh/hypergraph.hpp"
#include "../src/dist_patoh/kway_fm.hpp"
#include "../src/dist_patoh/refine_scale.hpp"

static int fail_exact(const std::vector<ScaleResult>& rows, bool gpu_required) {
  int bad = 0;
  const ScaleResult* boundary = nullptr;
  const ScaleResult* critical = nullptr;
  for (const auto& r : rows) {
    if (r.name == "boundary-d0") boundary = &r;
    if (r.name == "critical") critical = &r;
    bool must = r.name.rfind("terminal", 0) == 0 || r.name.rfind("band", 0) == 0 ||
                r.name.rfind("boundary", 0) == 0 || r.name == "critical" ||
                r.name == "boolean-floor" || r.name == "disjoint-nets" ||
                r.name == "quotient-locked";
    if (must && (r.gain_mismatches != 0 || !r.cut_ok)) {
      std::fprintf(stderr, "EXACTNESS %s mismatches=%d cut_ok=%d\n", r.name.c_str(),
                   r.gain_mismatches, r.cut_ok);
      bad++;
    }
    if (r.name == "gpu-gain" && gpu_required && r.gain_mismatches != 0) {
      std::fprintf(stderr, "EXACTNESS gpu mismatches=%d\n", r.gain_mismatches);
      bad++;
    }
  }
  if (boundary && critical) {
    if (critical->cut_after != boundary->cut_after) {
      std::fprintf(stderr, "EXACTNESS critical cut %d != boundary %d\n", critical->cut_after,
                   boundary->cut_after);
      bad++;
    }
    if (critical->full_bytes > 0 && critical->ship_bytes >= critical->full_bytes) {
      std::fprintf(stderr, "EXACTNESS critical ship %lld >= pins %lld\n",
                   (long long)critical->ship_bytes, (long long)critical->full_bytes);
      bad++;
    }
  } else if (!critical) {
    std::fprintf(stderr, "EXACTNESS missing critical row\n");
    bad++;
  }
  return bad;
}

int main(int argc, char** argv) {
  int self = 0, window = 0, gain_only = 0, k = 8, rounds = 3, prefix = 800;
  std::string mtx, csv;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--self-check") self = 1;
    else if (a == "--gain-only") gain_only = 1;
    else if (a == "--window" && i + 1 < argc) window = std::atoi(argv[++i]);
    else if (a == "--k" && i + 1 < argc) k = std::atoi(argv[++i]);
    else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
    else if (a == "--prefix" && i + 1 < argc) prefix = std::atoi(argv[++i]);
    else if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--csv" && i + 1 < argc) csv = argv[++i];
  }
  if (argc == 1) self = 1;

  if (self) {
    if (scale_self_check() != 0) return 1;
    if (mtx.empty() && !window) return 0;
  }

  EvalConfig cfg;
  cfg.k = k;
  cfg.rounds = rounds;
  cfg.prefix = prefix;

  int bad = 0;
  if (window) {
    auto rows = evaluate_window(cfg);
    print_scale_results("window", 2, rows);
    append_scale_csv(csv, "window", 2, rows);
  }
  if (!mtx.empty() && gain_only) {
    std::fprintf(stderr, "[load] %s\n", mtx.c_str());
    CSR csr = load_matrix_market(mtx);
    Hypergraph h = build_hypergraph(csr);
    KWayState st = kway_from_topology(h, grow_partition(h, k, 42), k);
    return print_gain_scale(st) ? 1 : 0;
  }
  if (!mtx.empty()) {
    std::fprintf(stderr, "[load] %s\n", mtx.c_str());
    CSR csr = load_matrix_market(mtx);
    Hypergraph h = build_hypergraph(csr);
    std::fprintf(stderr, "[load] verts=%d nets=%d pins=%zu\n", h.nverts, h.nnets,
                 h.e_pins.size());
    KWayState st = kway_from_topology(h, grow_partition(h, k, 42), k);
    GpuGainReport gpu;
    auto rows = evaluate_scale(st, cfg, &gpu);
    print_scale_results(mtx, k, rows);
    append_scale_csv(csv, mtx, k, rows);
    bad += fail_exact(rows, gpu.available != 0);
  }
  return bad ? 1 : 0;
}

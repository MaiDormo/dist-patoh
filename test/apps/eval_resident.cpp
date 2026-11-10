// Standalone driver for resident-counter refinement.
// Loads a matrix, grows or bisects a k-way state, and runs the CPU twin and
// the GPU path. Prints the cut, mismatch counts, and bytes per round.
//
// CSV columns (also documented in test/scripts/slurm_resident.sh):
// matrix,k,gpus,mode,round,frontier_n,frontier_bytes,jet_n,committed,
// move_list_bytes,changed_counter_bytes,round_bytes,initial_copy_bytes,
// topology_bytes,cpu_cut,gpu_cut,part_mismatches,frontier_mismatches,
// gain_mismatches,sigma_mismatches,device_part_mismatches
// round=-1 is the summary: component columns are sums, round_bytes is the max.
#include "csr.hpp"
#include "mm_loader.hpp"
#include "dist_patoh/hypergraph.hpp"
#include "dist_patoh/init_partition.hpp"
#include "dist_patoh/kway_fm.hpp"
#include "dist_patoh/refine_resident.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string stem(const std::string& path) {
  auto slash = path.find_last_of('/');
  std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
  auto dot = s.rfind('.');
  if (dot != std::string::npos) s = s.substr(0, dot);
  return s;
}

std::vector<int> grow_labels(const Hypergraph& h, int k, uint32_t seed) {
  std::vector<int> part(h.nverts, -1);
  if (h.nverts == 0 || k <= 0) return part;
  if (k > h.nverts) k = h.nverts;
  std::vector<int> load(k, 0);
  int cap = (h.nverts + k - 1) / k;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  std::vector<int> q;
  std::vector<char> used(h.nverts, 0);
  for (int p = 0; p < k; ++p) {
    int v = (int)(rnd() % (uint32_t)h.nverts);
    for (int t = 0; t < 16 && used[v]; ++t) v = (int)(rnd() % (uint32_t)h.nverts);
    used[v] = 1;
    part[v] = p;
    load[p] = 1;
    q.push_back(v);
  }
  std::vector<char> net_used(h.nnets, 0);
  for (size_t qi = 0; qi < q.size(); ++qi) {
    int v = q[qi];
    int p = part[v];
    if (p < 0) continue;
    for (int t = h.v_ptr[v]; t < h.v_ptr[v + 1]; ++t) {
      int e = h.v_nets[t];
      if (e < 0 || e >= h.nnets || net_used[e]) continue;
      net_used[e] = 1;
      for (int s = h.e_ptr[e]; s < h.e_ptr[e + 1]; ++s) {
        int u = h.e_pins[s];
        if (u < 0 || u >= h.nverts || part[u] >= 0) continue;
        if (load[p] >= cap) continue;
        part[u] = p;
        load[p]++;
        q.push_back(u);
      }
    }
  }
  for (int v = 0; v < h.nverts; ++v)
    if (part[v] < 0) {
      int p = 0;
      for (int i = 1; i < k; ++i)
        if (load[i] < load[p]) p = i;
      part[v] = p;
      load[p]++;
    }
  return part;
}

int64_t round_bytes(const ResidentRoundLog& r) {
  return r.frontier_bytes + r.move_list_bytes + r.changed_counter_bytes;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mtx, csv, init = "grow";
  int k = 2, gpus = 1, rounds = 8, topk = 4096, seed = 1, require_gpu = 0, nccl = 0;
  double eps = 0.05, phi = 0.25, gain_floor = 1.0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mtx" && i + 1 < argc) mtx = argv[++i];
    else if (a == "--csv" && i + 1 < argc) csv = argv[++i];
    else if (a == "--init" && i + 1 < argc) init = argv[++i];
    else if (a == "--k" && i + 1 < argc) k = std::atoi(argv[++i]);
    else if (a == "--gpus" && i + 1 < argc) gpus = std::atoi(argv[++i]);
    else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
    else if (a == "--topk" && i + 1 < argc) topk = std::atoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::atoi(argv[++i]);
    else if (a == "--eps" && i + 1 < argc) eps = std::atof(argv[++i]);
    else if (a == "--phi" && i + 1 < argc) phi = std::atof(argv[++i]);
    else if (a == "--gain-floor" && i + 1 < argc) gain_floor = std::atof(argv[++i]);
    else if (a == "--require-gpu") require_gpu = 1;
    else if (a == "--nccl") nccl = 1;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (mtx.empty() || k < 2) {
    std::fprintf(stderr,
                 "usage: eval_resident --mtx file.mtx [--k 2] [--gpus 1] [--rounds 8]\n"
                 "       [--topk 4096] [--seed 1] [--eps 0.05] [--phi 0.25]\n"
                 "       [--gain-floor 1] [--init grow|bisect] [--csv out.csv]\n"
                 "       [--require-gpu] [--nccl]\n");
    return 2;
  }

  std::fprintf(stderr, "[resident] load %s\n", mtx.c_str());
  CSR csr = load_matrix_market(mtx);
  Hypergraph hg = build_hypergraph(csr);
  std::vector<int> labels;
  if (init == "bisect") {
    if (k != 2) {
      std::fprintf(stderr, "[resident] bisect is k=2 only, using grow for k=%d\n", k);
      labels = grow_labels(hg, k, (uint32_t)seed);
      init = "grow";
    } else {
      BisectResult b = ghg_seed_bisect(hg, (uint64_t)seed, eps);
      labels = std::move(b.part);
    }
  } else {
    labels = grow_labels(hg, k, (uint32_t)seed);
    init = "grow";
  }
  KWayState base = kway_from_topology(hg, labels, k);
  int cut0 = kway_cut(base);
  std::string name = stem(mtx);

  ResidentParams p;
  p.eps = eps;
  p.phi = phi;
  p.gain_floor = gain_floor;
  p.maxrounds = rounds;
  p.ngpu = gpus;
  p.topk = topk;
  p.exchange = nccl ? 1 : 0;

  KWayState hgpu = base;
  auto t0 = std::chrono::steady_clock::now();
  ResidentStats gs = resident_refine(hgpu, p);
  double gpu_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  ResidentParams cp = p;
  cp.ngpu = gs.gpus;
  KWayState hcpu = base;
  auto t1 = std::chrono::steady_clock::now();
  ResidentStats cs = resident_refine_cpu(hcpu, cp);
  double cpu_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

  int part_mis = 0;
  if (hcpu.part.size() != hgpu.part.size()) part_mis = (int)std::max(hcpu.part.size(), hgpu.part.size());
  else
    for (size_t i = 0; i < hcpu.part.size(); ++i)
      if (hcpu.part[i] != hgpu.part[i]) part_mis++;

  int64_t sum_round = 0, max_round = 0;
  for (const ResidentRoundLog& r : gs.rounds_log) {
    int64_t b = round_bytes(r);
    sum_round += b;
    if (b > max_round) max_round = b;
  }

  std::printf("matrix %s init %s k %d seed %d gpus_requested %d gpus_used %d mode %s\n",
              name.c_str(), init.c_str(), k, seed, gpus, gs.gpus, gs.note.c_str());
  std::printf("cut_before %d cpu_cut %d gpu_cut %d cpu_ms %.1f gpu_ms %.1f\n", cut0, cs.cut_after,
              gs.cut_after, cpu_ms, gpu_ms);
  std::printf(
      "part_mismatches %d frontier_mismatches %d gain_mismatches %d sigma_mismatches %d "
      "device_part_mismatches %d\n",
      part_mis, gs.frontier_mismatches, gs.gain_mismatches, gs.sigma_mismatches,
      gs.device_part_mismatches);
  std::printf("initial_copy_bytes %lld topology_bytes %lld\n", (long long)gs.initial_copy_bytes,
              (long long)gs.topology_bytes);
  for (int i = 0; i < (int)gs.rounds_log.size(); ++i) {
    const ResidentRoundLog& r = gs.rounds_log[i];
    std::printf(
        "round %d frontier_n %d frontier_bytes %lld jet_n %d committed %d move_list_bytes %lld "
        "changed_counter_bytes %lld round_bytes %lld nccl_gather_us %lld nccl_gather_bytes %lld "
        "nccl_bcast_us %lld nccl_bcast_bytes %lld\n",
        i, r.frontier_n, (long long)r.frontier_bytes, r.jet_n, r.committed,
        (long long)r.move_list_bytes, (long long)r.changed_counter_bytes, (long long)round_bytes(r),
        (long long)r.nccl_gather_us, (long long)r.nccl_gather_bytes, (long long)r.nccl_bcast_us,
        (long long)r.nccl_bcast_bytes);
  }
  std::printf("bytes_per_round_max %lld bytes_per_round_sum %lld rounds %d moved %d\n",
              (long long)max_round, (long long)sum_round, gs.rounds, gs.moved);
  std::printf("RESULT matrix=%s k=%d gpus=%d mismatches=%d cpu_cut=%d gpu_cut=%d mode=%s\n",
              name.c_str(), k, gs.gpus, part_mis + gs.mismatches(), cs.cut_after, gs.cut_after,
              gs.note.c_str());
  std::fflush(stdout);

  if (!csv.empty()) {
    std::ofstream out(csv);
    if (!out) {
      std::fprintf(stderr, "[resident] cannot write %s\n", csv.c_str());
    } else {
      out << "matrix,k,gpus,mode,round,frontier_n,frontier_bytes,jet_n,committed,"
             "move_list_bytes,changed_counter_bytes,round_bytes,initial_copy_bytes,"
             "topology_bytes,cpu_cut,gpu_cut,part_mismatches,frontier_mismatches,"
             "gain_mismatches,sigma_mismatches,device_part_mismatches,"
             "nccl_gather_us,nccl_gather_bytes,nccl_bcast_us,nccl_bcast_bytes\n";
      auto row = [&](int round, int frontier_n, int64_t frontier_b, int jet_n, int committed,
                     int64_t move_b, int64_t changed_b, int64_t round_b) {
        int64_t g_us = 0, g_b = 0, b_us = 0, b_b = 0;
        if (round >= 0 && round < (int)gs.rounds_log.size()) {
          g_us = gs.rounds_log[round].nccl_gather_us;
          g_b = gs.rounds_log[round].nccl_gather_bytes;
          b_us = gs.rounds_log[round].nccl_bcast_us;
          b_b = gs.rounds_log[round].nccl_bcast_bytes;
        }
        out << name << ',' << k << ',' << gs.gpus << ',' << gs.note << ',' << round << ','
            << frontier_n << ',' << frontier_b << ',' << jet_n << ',' << committed << ',' << move_b
            << ',' << changed_b << ',' << round_b << ',' << gs.initial_copy_bytes << ','
            << gs.topology_bytes << ',' << cs.cut_after << ',' << gs.cut_after << ',' << part_mis
            << ',' << gs.frontier_mismatches << ',' << gs.gain_mismatches << ','
            << gs.sigma_mismatches << ',' << gs.device_part_mismatches << ',' << g_us << ',' << g_b
            << ',' << b_us << ',' << b_b << '\n';
      };
      for (int i = 0; i < (int)gs.rounds_log.size(); ++i) {
        const ResidentRoundLog& r = gs.rounds_log[i];
        row(i, r.frontier_n, r.frontier_bytes, r.jet_n, r.committed, r.move_list_bytes,
            r.changed_counter_bytes, round_bytes(r));
      }
      row(-1, 0, gs.frontier_bytes, 0, gs.moved, gs.move_list_bytes, gs.changed_counter_bytes,
          max_round);
    }
  }

  if (require_gpu && !gs.used_gpu) return 3;
  if (part_mis || gs.mismatches() || cs.cut_after != gs.cut_after) return 1;
  return 0;
}

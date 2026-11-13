#include "mpi_fold.hpp"

#include "bfm.hpp"
#include "csr.hpp"
#include "generators.hpp"
#include "mpi_coarsen.hpp"
#include "mpi_refine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace {

double ms_now(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct SidePlan {
  std::vector<int> map;
  std::vector<int> v0;
  std::vector<int> vw;
  int n_new = 0;
};

SidePlan plan_side(const DistGraph& g, const std::vector<int>& side, int bit) {
  SidePlan s;
  int nr = g.nranks;
  std::vector<int> cnt(nr, 0);
  for (int v = 0; v < g.n && v < (int)side.size(); ++v)
    if (side[v] == bit) cnt[block_owner(g, v)]++;
  s.v0.assign(nr + 1, 0);
  for (int r = 0; r < nr; ++r) s.v0[r + 1] = s.v0[r] + cnt[r];
  s.n_new = s.v0[nr];
  s.map.assign(g.n, -1);
  s.vw.assign(std::max(0, s.n_new), 1);
  std::vector<int> next = s.v0;
  for (int v = 0; v < g.n; ++v) {
    if (v >= (int)side.size() || side[v] != bit) continue;
    int id = next[block_owner(g, v)]++;
    s.map[v] = id;
    if (id >= 0 && id < s.n_new) s.vw[id] = std::max(1, g.vw[v]);
  }
  return s;
}

void track_storage(const DistGraph& g, RunResult& R) {
  int64_t pins = 0, longest = 0;
  int whole = 0;
  storage_stats(g, pins, longest, whole);
  if (pins > R.max_pins) R.max_pins = pins;
  if (longest > R.max_net_stored) R.max_net_stored = longest;
  if (whole) R.hub_whole = 1;
  int64_t peak = 0;
  MPI_Allreduce(&g.peak_bytes, &peak, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (peak > R.peak_bytes) R.peak_bytes = peak;
  R.ghost_msgs = g.ghost_msgs;
  R.ints_sent = std::max(R.ints_sent, g.ints_sent);
  R.comm_ints = std::max(R.comm_ints, g.comm_ints);
}

void bisect(DistGraph g, const RunOpts& opt, std::vector<int>& part, RunResult& R) {
  int fold_at = std::max(opt.core, opt.v_fold);
  struct Frame {
    DistGraph g;
    std::vector<int> up;
  };
  std::vector<Frame> stack;
  stack.push_back(Frame{std::move(g), {}});
  track_storage(stack.back().g, R);
  int level = 0;
  while (stack.back().g.n > fold_at && level < 40) {
    auto t0 = std::chrono::steady_clock::now();
    CoarsenInfo info;
    DistGraph nxt = coarsen_once(stack.back().g, opt, info);
    double ms = ms_now(t0);
    R.ms_coarsen += (int64_t)ms;
    DistLevelRow row;
    std::snprintf(row.phase, sizeof(row.phase), "coarsen");
    row.level = level;
    row.n = stack.back().g.n;
    row.n_out = info.ncoarse;
    row.max_cluster_w = info.max_cluster_w;
    row.heavy_root = info.heavy_root;
    row.rated_merges = info.rated_merges;
    row.fallback_merges = info.fallback_merges;
    row.hub_only = info.hub_only;
    row.unmatched_connected = info.unmatched_connected;
    row.intra_node_merges = info.intra_node_merges;
    row.inter_node_merges = info.inter_node_merges;
    row.pins = global_pins(stack.back().g);
    row.ms = ms;
    R.levels.push_back(row);
    R.migrate += info.migrate;
    R.seam_frac = info.seam_frac;
    R.ints_sent = std::max(R.ints_sent, nxt.ints_sent);
    R.comm_ints = std::max(R.comm_ints, nxt.comm_ints);
    if (!info.shrunk || info.ncoarse <= 0) break;
    stack.back().up = std::move(info.coarse_of);
    stack.push_back(Frame{std::move(nxt), {}});
    track_storage(stack.back().g, R);
    level++;
  }
  auto tfold = std::chrono::steady_clock::now();
  int coarse_n = stack.back().g.n;
  fold_solve(stack.back().g, opt, coarse_n);
  double mfold = ms_now(tfold);
  R.ms_local += (int64_t)mfold;
  if (R.coarse_n == 0 || coarse_n < R.coarse_n) R.coarse_n = coarse_n;
  int cut_nets = 0;
  int64_t bp = 0, bb = 0;
  band_of(stack.back().g, cut_nets, bp, bb);
  R.band_bytes = bb;
  DistLevelRow fold;
  std::snprintf(fold.phase, sizeof(fold.phase), "fold");
  fold.level = (int)stack.size() - 1;
  fold.n = stack.back().g.n;
  fold.pins = global_pins(stack.back().g);
  fold.cut_nets = cut_nets;
  fold.band_pins = bp;
  fold.band_bytes = bb;
  fold.cut = distributed_connectivity(stack.back().g, 2);
  fold.ms = mfold;
  R.levels.push_back(fold);

  for (int l = (int)stack.size() - 2; l >= 0; --l) {
    DistGraph& fine = stack[l].g;
    const DistGraph& coarse = stack[l + 1].g;
    fine.part.assign(fine.n, 0);
    for (int v = 0; v < fine.n && v < (int)stack[l].up.size(); ++v) {
      int c = stack[l].up[v];
      if (c >= 0 && c < (int)coarse.part.size()) fine.part[v] = coarse.part[c];
    }
    refresh_ghosts(fine, opt.bins, opt.slack_filter);
    int cn = 0;
    int64_t pins = 0, bytes = 0;
    band_of(fine, cn, pins, bytes);
    int proj_cut = distributed_connectivity(fine, 2);
    auto tr = std::chrono::steady_clock::now();
    bool polish = opt.refine == "fm" ||
                  (opt.refine == "hybrid" && opt.localize_mb >= 0 &&
                   (double)bytes <= opt.localize_mb * 1e6);
    if (opt.refine == "impulse" || opt.refine == "hybrid") impulse_refine(fine, opt);
    if (polish) serial_polish(fine, opt);
    // Project the polished labels back up so the next finer level sees them.
    // The coarse graph is not revisited; fine.part is what the next step reads
    // only through this frame. Copy the refined fine part into place.
    double mr = ms_now(tr);
    R.ms_refine += (int64_t)mr;
    DistLevelRow row;
    std::snprintf(row.phase, sizeof(row.phase), "refine");
    row.level = l;
    row.n = fine.n;
    row.pins = global_pins(fine);
    row.cut_nets = cn;
    row.band_pins = pins;
    row.band_bytes = bytes;
    row.proj_cut = proj_cut;
    row.cut = distributed_connectivity(fine, 2);
    row.ms = mr;
    R.levels.push_back(row);
    R.ghost_msgs = fine.ghost_msgs;
    R.ints_sent = std::max(R.ints_sent, fine.ints_sent);
    R.comm_ints = std::max(R.comm_ints, fine.comm_ints);
    (void)coarse;
  }
  part = stack.front().g.part;
  if ((int)part.size() != stack.front().g.n) part.assign(stack.front().g.n, 0);
}

void label_rec(const DistGraph& g, RunOpts opt, int k, int shift, std::vector<int>& labels,
               RunResult& R) {
  std::vector<int> side;
  RunOpts bopt = opt;
  bopt.k = 2;
  bisect(g, bopt, side, R);
  if (k <= 2) {
    labels.assign(g.n, 0);
    for (int v = 0; v < g.n && v < (int)side.size(); ++v) labels[v] = shift + (side[v] ? 1 : 0);
    return;
  }
  SidePlan left = plan_side(g, side, 0);
  SidePlan right = plan_side(g, side, 1);
  labels.assign(g.n, shift);
  if (left.n_new > 0) {
    DistGraph gl = remap_graph(g, left.map, left.n_new, left.v0, left.vw);
    std::vector<int> sub;
    RunOpts subo = opt;
    subo.seed += (uint64_t)shift + 1;
    label_rec(gl, subo, k / 2, shift, sub, R);
    for (int v = 0; v < g.n; ++v)
      if (v < (int)side.size() && side[v] == 0 && left.map[v] >= 0 &&
          left.map[v] < (int)sub.size())
        labels[v] = sub[left.map[v]];
  }
  if (right.n_new > 0) {
    DistGraph gr = remap_graph(g, right.map, right.n_new, right.v0, right.vw);
    std::vector<int> sub;
    RunOpts subo = opt;
    subo.seed += (uint64_t)shift + 1000003ull;
    label_rec(gr, subo, k / 2, shift + k / 2, sub, R);
    for (int v = 0; v < g.n; ++v)
      if (v < (int)side.size() && side[v] != 0 && right.map[v] >= 0 &&
          right.map[v] < (int)sub.size())
        labels[v] = sub[right.map[v]];
  }
}

std::vector<int> cluster_keys(const std::vector<int>& coarse) {
  int n = (int)coarse.size();
  int nc = 0;
  for (int c : coarse) nc = std::max(nc, c + 1);
  std::vector<int> rep(std::max(1, nc), n + 1);
  for (int v = 0; v < n; ++v)
    if (coarse[v] >= 0 && coarse[v] < (int)rep.size())
      rep[coarse[v]] = std::min(rep[coarse[v]], v);
  std::vector<int> key(n, -1);
  for (int v = 0; v < n; ++v)
    if (coarse[v] >= 0 && coarse[v] < (int)rep.size()) key[v] = rep[coarse[v]];
  return key;
}

}  // namespace

RunResult run_partition(DistGraph g, const RunOpts& opt) {
  RunResult R;
  R.n = g.n;
  R.fit = g.n > 0 ? 1 : 0;
  if (!R.fit) return R;
  auto wall = std::chrono::steady_clock::now();
  track_storage(g, R);
  RunOpts use = opt;
  if (use.k > 2) {
    int depth = 0;
    while ((1 << depth) < use.k && depth < 16) depth++;
    if (depth < 1) depth = 1;
    use.eps = std::pow(1.0 + opt.eps, 1.0 / (double)depth) - 1.0;
    if (!(use.eps > 0)) use.eps = opt.eps;
  }
  std::vector<int> labels;
  if (use.k <= 2) {
    std::vector<int> side;
    bisect(g, use, side, R);
    labels = std::move(side);
  } else {
    label_rec(g, use, use.k, 0, labels, R);
  }
  if ((int)labels.size() != g.n) labels.assign(g.n, 0);
  g.part = labels;
  refresh_ghosts(g, opt.bins, opt.slack_filter);
  R.part = labels;
  R.cut = distributed_connectivity(g, std::max(2, opt.k));
  std::vector<int64_t> w;
  part_weight_vec(g, w, std::max(2, opt.k));
  int64_t total = 0;
  int64_t mx = 0;
  for (int p = 0; p < opt.k && p < (int)w.size(); ++p) {
    total += w[p];
    mx = std::max(mx, w[p]);
  }
  R.balanced = weights_balanced(w, total_weight(g), opt.k, opt.eps) ? 1 : 0;
  double avg = total > 0 ? (double)total / (double)std::max(2, opt.k) : 1;
  R.imb = avg > 0 ? (double)mx / avg - 1.0 : 1;
  R.hash = hash_part(labels);
  R.ms_total = (int64_t)ms_now(wall);
  track_storage(g, R);
  R.ok = R.fit && R.balanced && R.cut >= 0;
  return R;
}

int mpi_self_check() {
  int rank = 0, nr = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nr);
  int parity = 1, impulse = 1, gain = 1, project = 1, balance = 1, determ = 1;

  CSR mesh = gen_mesh2d(4, 5);
  Hypergraph hm = build_hypergraph(mesh);
  DistGraph g = slice_hypergraph(hm, rank, nr, true, 64);
  RunOpts opt;
  opt.nseeds = 1;
  opt.rounds = 4;
  opt.v_fold = 1000;
  opt.core = 8;
  CoarsenInfo info;
  DistGraph coarse = coarsen_once(g, opt, info);
  std::vector<int> serial = serial_heavy_coarse(hm, c_max_of(hm.total_weight()), true, true);
  auto ks = cluster_keys(serial);
  auto kd = cluster_keys(info.coarse_of);
  if ((int)ks.size() != g.n || (int)kd.size() != g.n) parity = 0;
  for (int v = 0; v < g.n && parity; ++v)
    if (ks[v] != kd[v]) parity = 0;
  int parity_all = 0;
  MPI_Allreduce(&parity, &parity_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  parity = parity_all;

  // Owner-arbitrated agglomerative coarsening: valid mapping, weight
  // conservation, and cap on every cluster. This is a protocol check, not a
  // quality comparison.
  int owner = 1;
  {
    RunOpts own = opt;
    own.schema = "owner";
    own.coarsen = "agg";
    own.fallback = true;
    own.isolates = true;
    CoarsenInfo oi;
    DistGraph og = coarsen_once(g, own, oi);
    if ((int)oi.coarse_of.size() != g.n || oi.ncoarse <= 0) owner = 0;
    for (int v = 0; v < g.n && owner; ++v) {
      int c = oi.coarse_of[v];
      if (c < 0 || c >= oi.ncoarse) owner = 0;
    }
    if (total_weight(og) != total_weight(g)) owner = 0;
    int64_t tw = total_weight(g);
    for (int w : og.vw)
      if (w <= 0 || (int64_t)w > tw) owner = 0;
  }
  int owner_all = 0;
  MPI_Allreduce(&owner, &owner_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  owner = owner_all;

  // Projection: a coarse 0/1 labeling pushed through the contraction.
  if (info.shrunk && coarse.n > 0 && (int)info.coarse_of.size() == g.n) {
    coarse.part.assign(coarse.n, 0);
    for (int c = 0; c < coarse.n; ++c) coarse.part[c] = c & 1;
    refresh_ghosts(coarse, 2, true);
    g.part.assign(g.n, 0);
    for (int v = 0; v < g.n; ++v) {
      int c = info.coarse_of[v];
      if (c >= 0 && c < coarse.n) g.part[v] = coarse.part[c];
    }
    refresh_ghosts(g, 2, true);
    int cf = distributed_connectivity(g, 2);
    int cc = distributed_connectivity(coarse, 2);
    if (cf != cc) project = 0;
  }
  int project_all = 0;
  MPI_Allreduce(&project, &project_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  project = project_all;

  // Impulse: one 4-pin net goes cut -> uncut -> cut.
  std::vector<int> rows, cols;
  for (int v = 0; v < 4; ++v) {
    rows.push_back(v);
    cols.push_back(0);
  }
  CSR one = make_csr_from_triplets(8, 1, rows, cols);
  Hypergraph ht = build_hypergraph(one);
  ht.part = {0, 0, 1, 1, 0, 0, 1, 1};
  recompute_sigma(ht);
  DistGraph gt = slice_hypergraph(ht, rank, nr, true, 64);
  gt.part = ht.part;
  std::vector<int> order = {0, 1, 2};
  std::vector<int> got = impulse_prefix(gt, order);
  if (rank == 0) {
    Frontier F;
    F.moves.push_back({0, 1, 0, 1});
    F.moves.push_back({1, 1, 0, 1});
    F.moves.push_back({2, 0, 0, 1});
    std::vector<int> brute = brute_prefix_deltas(ht, F);
    if (brute.size() != got.size()) impulse = 0;
    for (size_t i = 0; i < brute.size() && i < got.size(); ++i)
      if (brute[i] != got[i]) impulse = 0;
    if (got.size() < 4 || got[2] <= 0 || got[3] != 0) impulse = 0;
  }
  int impulse_all = 0;
  MPI_Allreduce(&impulse, &impulse_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  impulse = impulse_all;

  refresh_ghosts(gt, 2, true);
  for (int v = 0; v < ht.nverts; ++v) {
    int local = 0, exact = 0;
    if (block_owner(gt, v) == rank) local = ghost_gain(gt, v);
    MPI_Allreduce(&local, &exact, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0 && exact != exact_gain(ht, v)) gain = 0;
  }
  int gain_all = 0;
  MPI_Allreduce(&gain, &gain_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  gain = gain_all;

  RunOpts bal = opt;
  bal.eps = 0.5;
  bal.rounds = 5;
  bal.frontier = 8;
  impulse_refine(gt, bal);
  std::vector<int64_t> w;
  part_weight_vec(gt, w, 2);
  if (!weights_balanced(w, total_weight(gt), 2, 0.5)) balance = 0;
  int balance_all = 0;
  MPI_Allreduce(&balance, &balance_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  balance = balance_all;

  RunOpts det = opt;
  det.nseeds = 1;
  det.v_fold = 1000;
  det.core = 8;
  det.rounds = 2;
  uint64_t h0 = 0;
  for (int i = 0; i < 100; ++i) {
    DistGraph gd = slice_hypergraph(hm, rank, nr, true, 64);
    RunResult rr = run_partition(gd, det);
    if (i == 0) h0 = rr.hash;
    else if (rr.hash != h0 || !rr.balanced) determ = 0;
  }
  int determ_all = 0;
  MPI_Allreduce(&determ, &determ_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  determ = determ_all;

  int ok = parity && impulse && gain && project && balance && determ && owner;
  if (rank == 0) {
    std::printf(
        "SELFCHECK ranks=%d parity=%d impulse=%d gain=%d project=%d balance=%d "
        "determinism=%d owner=%d ok=%d\n",
        nr, parity, impulse, gain, project, balance, determ, owner, ok);
    std::fflush(stdout);
  }
  return ok ? 0 : 1;
}

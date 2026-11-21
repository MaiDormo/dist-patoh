#include "mpi_spectral.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

double rademacher(int v, int d, uint64_t seed) {
  uint64_t h = splitmix64(seed ^ ((uint64_t)(v + 1) * 0x9e3779b97f4a7c15ull) ^
                          ((uint64_t)(d + 1) * 0xbf58476d1ce4e5b9ull));
  return (h & 1ull) ? 1.0 : -1.0;
}

}  // namespace

std::vector<double> compute_eff_res_multipliers(const DistGraph& g, int iters, double alpha,
                                                uint64_t seed) {
  std::vector<double> mult((size_t)std::max(0, g.nnets), 1.0);
  if (g.n <= 2 || g.nnets <= 0 || iters <= 0) return mult;

  constexpr int D = 4;  // 4 orthogonalized-free random probes
  const int rank = g.rank;
  const int nr = g.nranks;
  const int v_beg = g.v0[rank];
  const int v_end = g.v0[rank + 1];
  const int nloc = std::max(0, v_end - v_beg);

  if (alpha <= 0.0 || alpha >= 1.0) alpha = 0.5;

  // Replicated state vector x[v * D + d] updated identically across ranks via Allgatherv.
  std::vector<double> x((size_t)g.n * D, 0.0);
  for (int v = 0; v < g.n; ++v)
    for (int d = 0; d < D; ++d) x[(size_t)v * D + d] = rademacher(v, d, seed);

  // Precompute local vertex weighted degree for star/clique normalized operator.
  std::vector<double> deg((size_t)nloc, 0.0);
  for (int li = 0; li < nloc; ++li) {
    double s = 0.0;
    for (int e : g.inc_span(li)) {
      if (e >= 0 && e < g.nnets && g.net_sz(e) >= 2)
        s += (double)std::max(1, g.net_wt(e));
    }
    deg[li] = std::max(1.0, s);
  }

  std::vector<int> counts(nr, 0), displ(nr, 0);
  for (int r = 0; r < nr; ++r) {
    counts[r] = std::max(0, g.v0[r + 1] - g.v0[r]) * D;
    displ[r] = g.v0[r] * D;
  }

  std::vector<double> loc_upd((size_t)nloc * D, 0.0);
  std::vector<double> hub_sum((size_t)g.nnets * D, 0.0);
  std::vector<double> small_avg((size_t)g.nnets * D, 0.0);
  std::vector<int> small_cnt((size_t)g.nnets, 0);

  for (int it = 0; it < iters; ++it) {
    // Net aggregation step: compute average x on each net.
    std::fill(hub_sum.begin(), hub_sum.end(), 0.0);
    std::fill(small_avg.begin(), small_avg.end(), 0.0);
    std::fill(small_cnt.begin(), small_cnt.end(), 0);

    for (size_t i = 0; i < g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      if (e < 0 || e >= g.nnets) continue;
      for (int v : g.hub_pins[i]) {
        if (v < 0 || v >= g.n) continue;
        for (int d = 0; d < D; ++d) hub_sum[(size_t)e * D + d] += x[(size_t)v * D + d];
      }
    }
    if (!g.hub_ids.empty() || nr > 1) {
      // Only reduce if any hubs exist across ranks.
      int any_hub = g.hub_ids.empty() ? 0 : 1;
      MPI_Allreduce(MPI_IN_PLACE, &any_hub, 1, MPI_INT, MPI_MAX, g.comm);
      if (any_hub && g.nnets > 0)
        MPI_Allreduce(MPI_IN_PLACE, hub_sum.data(), g.nnets * D, MPI_DOUBLE, MPI_SUM, g.comm);
    }

    // Small nets on local owned_ids, or locally reachable from inc via owned pins:
    // Notice every rank needs net average for small nets incident to its local vertices!
    // Since x is already available across [0..g.n), each rank can accumulate net means
    // only for nets stored locally OR exchange one small net mean vector via alltoallv.
    std::vector<std::vector<double>> send_net(nr);
    std::vector<std::vector<int>> send_id(nr);
    std::vector<char> seen(nr, 0);
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
      auto op = g.owned_span(i);
      double avg[D] = {0, 0, 0, 0};
      int cnt = 0;
      for (int v : op) {
        if (v < 0 || v >= g.n) continue;
        cnt++;
        for (int d = 0; d < D; ++d) avg[d] += x[(size_t)v * D + d];
      }
      if (cnt <= 0) continue;
      for (int d = 0; d < D; ++d) {
        avg[d] /= (double)cnt;
        small_avg[(size_t)e * D + d] = avg[d];
      }
      small_cnt[e] = cnt;

      std::fill(seen.begin(), seen.end(), 0);
      for (int v : op) {
        if (v < 0 || v >= g.n) continue;
        int dest = block_owner(g, v);
        if (dest == rank || dest < 0 || dest >= nr || seen[dest]) continue;
        seen[dest] = 1;
        send_id[dest].push_back(e);
        for (int d = 0; d < D; ++d) send_net[dest].push_back(avg[d]);
      }
    }

    // Deliver small net averages to pin owners using existing alltoallv_ints for IDs and doubles.
    std::vector<std::vector<int>> recv_id;
    alltoallv_ints(const_cast<DistGraph&>(g), send_id, recv_id);
    if (nr > 1) {
      std::vector<int> sc(nr, 0), sd(nr, 0), rc(nr, 0), rd(nr, 0);
      for (int r = 0; r < nr; ++r) sc[r] = (int)send_net[r].size();
      MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, g.comm);
      int stot = 0, rtot = 0;
      for (int r = 0; r < nr; ++r) {
        sd[r] = stot;
        rd[r] = rtot;
        stot += sc[r];
        rtot += rc[r];
      }
      std::vector<double> sbuf(std::max(1, stot)), rbuf(std::max(1, rtot));
      for (int r = 0; r < nr; ++r)
        if (sc[r] > 0) std::copy(send_net[r].begin(), send_net[r].end(), sbuf.begin() + sd[r]);
      MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_DOUBLE,
                    rbuf.data(), rc.data(), rd.data(), MPI_DOUBLE, g.comm);
      for (int r = 0; r < nr; ++r) {
        int pos = rd[r];
        for (int e : recv_id[r]) {
          if (e >= 0 && e < g.nnets) {
            small_cnt[e] = g.net_sz(e);
            for (int d = 0; d < D; ++d) small_avg[(size_t)e * D + d] = rbuf[pos + d];
          }
          pos += D;
        }
      }
    }

    // Gather back to local vertices: smoothed Jacobi update
    for (int li = 0; li < nloc; ++li) {
      int v = v_beg + li;
      double acc[D] = {0, 0, 0, 0};
      for (int e : g.inc_span(li)) {
        if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
        double w = (double)std::max(1, g.net_wt(e));
        double sz = (double)g.net_sz(e);
        // Exclude v itself cleanly via (sum - x[v]) / (sz - 1) on hubs or star mean on small nets
        if (g.is_sharded(e)) {
          for (int d = 0; d < D; ++d) {
            double nb = (hub_sum[(size_t)e * D + d] - x[(size_t)v * D + d]) / std::max(1.0, sz - 1.0);
            acc[d] += w * nb;
          }
        } else if (small_cnt[e] >= 2) {
          double cs = (double)small_cnt[e];
          for (int d = 0; d < D; ++d) {
            double mean = small_avg[(size_t)e * D + d];
            double nb = (mean * cs - x[(size_t)v * D + d]) / std::max(1.0, cs - 1.0);
            acc[d] += w * nb;
          }
        }
      }
      for (int d = 0; d < D; ++d) {
        double nbr_avg = acc[d] / deg[li];
        loc_upd[(size_t)li * D + d] = (1.0 - alpha) * x[(size_t)v * D + d] + alpha * nbr_avg;
      }
    }

    if (nr > 1) {
      MPI_Allgatherv(loc_upd.empty() ? x.data() : loc_upd.data(), nloc * D, MPI_DOUBLE,
                     x.data(), counts.data(), displ.data(), MPI_DOUBLE, g.comm);
    } else if (nloc == g.n) {
      x.swap(loc_upd);
    }
  }

  // Normalize per-probe variance so stretch is scale-invariant across graphs.
  for (int d = 0; d < D; ++d) {
    double mean = 0.0, var = 0.0;
    for (int v = 0; v < g.n; ++v) mean += x[(size_t)v * D + d];
    mean /= (double)g.n;
    for (int v = 0; v < g.n; ++v) {
      double z = x[(size_t)v * D + d] - mean;
      x[(size_t)v * D + d] = z;
      var += z * z;
    }
    double sd = std::sqrt(std::max(1e-12, var / (double)g.n));
    for (int v = 0; v < g.n; ++v) x[(size_t)v * D + d] /= sd;
  }

  // Compute local spectral span per owned net and reduced span per sharded hub.
  std::vector<double> hub_min((size_t)g.nnets * D, 1e30);
  std::vector<double> hub_max((size_t)g.nnets * D, -1e30);
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (e < 0 || e >= g.nnets) continue;
    for (int v : g.hub_pins[i]) {
      if (v < 0 || v >= g.n) continue;
      for (int d = 0; d < D; ++d) {
        double val = x[(size_t)v * D + d];
        hub_min[(size_t)e * D + d] = std::min(hub_min[(size_t)e * D + d], val);
        hub_max[(size_t)e * D + d] = std::max(hub_max[(size_t)e * D + d], val);
      }
    }
  }
  if (!g.hub_ids.empty() || nr > 1) {
    int any_hub = g.hub_ids.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any_hub, 1, MPI_INT, MPI_MAX, g.comm);
    if (any_hub && g.nnets > 0) {
      MPI_Allreduce(MPI_IN_PLACE, hub_min.data(), g.nnets * D, MPI_DOUBLE, MPI_MIN, g.comm);
      MPI_Allreduce(MPI_IN_PLACE, hub_max.data(), g.nnets * D, MPI_DOUBLE, MPI_MAX, g.comm);
    }
  }

  std::vector<double> loc_mult((size_t)g.nnets, 0.0);
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    if (e < 0 || e >= g.nnets || g.net_sz(e) < 2) continue;
    double span2 = 0.0;
    for (int d = 0; d < D; ++d) {
      double lo = 1e30, hi = -1e30;
      for (int v : g.owned_span(i)) {
        if (v < 0 || v >= g.n) continue;
        double val = x[(size_t)v * D + d];
        lo = std::min(lo, val);
        hi = std::max(hi, val);
      }
      double sp = std::max(0.0, hi - lo);
      span2 += sp * sp;
    }
    span2 /= (double)D;
    // HyperEF/SHyPar stretch weight: penalize high-stretch cut bridges, boost tight cluster nets.
    loc_mult[e] = 1.0 / (0.15 + span2);
  }
  if (nr > 1 && g.nnets > 0) {
    MPI_Allreduce(loc_mult.data(), mult.data(), g.nnets, MPI_DOUBLE, MPI_MAX, g.comm);
  } else {
    mult = loc_mult;
  }
  for (int e = 0; e < g.nnets; ++e) {
    if (g.is_sharded(e)) {
      double span2 = 0.0;
      for (int d = 0; d < D; ++d) {
        double lo = hub_min[(size_t)e * D + d];
        double hi = hub_max[(size_t)e * D + d];
        double sp = (hi > lo) ? (hi - lo) : 0.0;
        span2 += sp * sp;
      }
      span2 /= (double)D;
      mult[e] = 1.0 / (0.15 + span2);
    } else if (mult[e] <= 0.0) {
      mult[e] = 1.0;
    }
    // Clamp multiplier cleanly to [0.25, 4.0] so weights stay numerically safe for int64 scoring.
    mult[e] = std::max(0.25, std::min(4.0, mult[e]));
  }
  return mult;
}

std::vector<int> compute_louvain_communities(const DistGraph& g, uint64_t seed, int max_sweeps) {
  const int n = g.n;
  const int m = g.nnets;
  if (n <= 4 || m <= 0 || max_sweeps <= 0) return {};

  const int rank = g.rank;
  const int nr = g.nranks;
  const int v_beg = g.v0[rank];
  const int v_end = g.v0[rank + 1];
  const int nloc = std::max(0, v_end - v_beg);
  const int N = n + m;

  // Star-graph edge weight w*(e) = w(e) / |e| on non-sharded nets (Heuer & Schlag SEA 2017).
  // Giant sharded hubs stay pinned in singleton net communities so they cannot fuse unrelated cores.
  const bool unit_w = g.unit_net_w || (g.net_dir.active && g.net_dir.unit_w);

  std::vector<double> loc_dv((size_t)nloc, 0.0);
  for (int li = 0; li < nloc; ++li) {
    double s = 0.0;
    for (int e : g.inc_span(li)) {
      if (e >= 0 && e < m && !g.is_sharded(e) && g.net_sz(e) >= 2)
        s += (double)std::max(1, g.net_wt(e)) / (double)g.net_sz(e);
    }
    loc_dv[li] = s;
  }

  std::vector<int> counts(nr, 0), displ(nr, 0);
  for (int r = 0; r < nr; ++r) {
    counts[r] = std::max(0, g.v0[r + 1] - g.v0[r]);
    displ[r] = g.v0[r];
  }
  std::vector<double> dv((size_t)n, 0.0);
  if (nr > 1) {
    MPI_Allgatherv(loc_dv.empty() ? dv.data() : loc_dv.data(), nloc, MPI_DOUBLE,
                   dv.data(), counts.data(), displ.data(), MPI_DOUBLE, g.comm);
  } else if (nloc == n) {
    dv.swap(loc_dv);
  }

  double sum_dv = 0.0, sum_dv2 = 0.0;
  for (int v = 0; v < n; ++v) {
    sum_dv += dv[v];
    sum_dv2 += dv[v] * dv[v];
  }
  double mean_dv = sum_dv / (double)n;
  double var_dv = std::max(0.0, sum_dv2 / (double)n - mean_dv * mean_dv);
  double cv_dv = (mean_dv > 1e-12) ? (std::sqrt(var_dv) / mean_dv) : 0.0;

  double loc_stats[4] = {0.0, 0.0, 0.0, 0.0};  // sum_nsz, sum_nsz2, active_nets, sum_de
  for (int e = rank; e < m; e += nr) {
    int sz = g.net_sz(e);
    if (sz >= 2) {
      double z = (double)sz;
      loc_stats[0] += z;
      loc_stats[1] += z * z;
      loc_stats[2] += 1.0;
      if (!g.is_sharded(e)) loc_stats[3] += (double)std::max(1, g.net_wt(e));
    }
  }
  double glob_stats[4] = {0.0, 0.0, 0.0, 0.0};
  if (nr > 1) MPI_Allreduce(loc_stats, glob_stats, 4, MPI_DOUBLE, MPI_SUM, g.comm);
  else std::copy(loc_stats, loc_stats + 4, glob_stats);

  double active_nets_d = glob_stats[2];
  double mean_nsz = active_nets_d > 0.0 ? glob_stats[0] / active_nets_d : 0.0;
  double var_nsz = active_nets_d > 0.0 ? std::max(0.0, glob_stats[1] / active_nets_d - mean_nsz * mean_nsz) : 0.0;
  double cv_nsz = (mean_nsz > 1e-12) ? (std::sqrt(var_nsz) / mean_nsz) : 0.0;

  int loc_outliers = 0;
  for (int e = rank; e < m; e += nr) {
    if (g.is_sharded(e) && (double)g.net_sz(e) > 6.0 * mean_nsz) loc_outliers++;
  }
  int outlier_hubs = loc_outliers;
  if (nr > 1) MPI_Allreduce(&loc_outliers, &outlier_hubs, 1, MPI_INT, MPI_SUM, g.comm);
  // Homogeneous meshes/lattices and 3D FEM stiffness matrices (e.g. shipsec1) lack outlier hubs
  // and heavy-tailed net sizes; standard heavy-edge agg already excels.
  if (outlier_hubs == 0 && (cv_dv < 0.60 || cv_nsz < 0.55)) return {};

  double two_m = sum_dv + glob_stats[3];
  if (two_m <= 1e-12) return {};
  const double inv_2m = 1.0 / two_m;

  std::vector<int> comm((size_t)n);
  std::vector<int> net_comm((size_t)m);
  std::vector<double> vol((size_t)N, unit_w ? 1.0 : 0.0);
  for (int v = 0; v < n; ++v) {
    comm[v] = v;
    vol[v] = dv[v];
  }
  for (int e = 0; e < m; ++e) {
    net_comm[e] = n + e;
  }
  if (!unit_w) {
    std::vector<int> loc_de(g.net_dir.active ? (size_t)((m - rank + nr - 1) / nr) : 0, 0);
    if (g.net_dir.active) {
      std::vector<int> loc_buf;
      loc_buf.reserve(loc_de.size());
      for (int e = rank; e < m; e += nr)
        loc_buf.push_back((!g.net_dir.sharded(e) && g.net_dir.size(e) >= 2) ? std::max(1, g.net_wt(e))
                                                                           : 0);
      std::vector<int> all_buf;
      allgatherv_ints_comm(g.comm, loc_buf, all_buf);
      size_t off = 0;
      for (int r = 0; r < nr; ++r) {
        for (int e = r; e < m && off < all_buf.size(); e += nr) vol[(size_t)n + e] = (double)all_buf[off++];
      }
    } else {
      for (int e = 0; e < m; ++e) {
        if (!g.is_sharded(e) && g.net_sz(e) >= 2) vol[(size_t)n + e] = (double)std::max(1, g.net_wt(e));
      }
    }
  }

  // Reusable O(deg) sparse community-weight accumulator.
  std::vector<double> acc((size_t)N, 0.0);
  std::vector<int> mark((size_t)N, 0);
  std::vector<int> touched;
  touched.reserve(256);
  int stamp = 0;

  auto pick_best_comm = [&](int old_c, double deg_self) -> int {
    double old_k = (mark[old_c] == stamp) ? acc[old_c] : 0.0;
    double old_vol = std::max(0.0, vol[old_c] - deg_self);
    double best_score = old_k - deg_self * old_vol * inv_2m;
    int best_c = old_c;
    uint64_t best_tie = splitmix64(seed ^ (uint64_t)old_c);
    for (int c : touched) {
      if (c == old_c) continue;
      double sc = acc[c] - deg_self * vol[c] * inv_2m;
      if (sc > best_score + 1e-12) {
        best_score = sc;
        best_c = c;
        best_tie = splitmix64(seed ^ (uint64_t)c);
      } else if (best_c != old_c && std::fabs(sc - best_score) <= 1e-12) {
        uint64_t kt = splitmix64(seed ^ (uint64_t)c);
        if (kt < best_tie || (kt == best_tie && c < best_c)) {
          best_c = c;
          best_tie = kt;
        }
      }
    }
    return best_c;
  };

  std::vector<int> net_upd, all_net_upd;
  std::vector<int> new_loc((size_t)nloc, 0), new_comm((size_t)n, 0);

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    // Half-step 1: update owned non-sharded net-nodes in parallel (no net-net edges).
    net_upd.clear();
    for (size_t i = 0; i < g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e < 0 || e >= m || g.is_sharded(e) || g.net_sz(e) < 2) continue;
      int de_e = std::max(1, g.net_wt(e));
      double ws = (double)de_e / (double)g.net_sz(e);
      ++stamp;
      touched.clear();
      for (int u : g.owned_span(i)) {
        if (u < 0 || u >= n) continue;
        int c = comm[u];
        if (mark[c] != stamp) {
          mark[c] = stamp;
          acc[c] = ws;
          touched.push_back(c);
        } else {
          acc[c] += ws;
        }
      }
      int old_c = net_comm[e];
      int best_c = pick_best_comm(old_c, (double)de_e);
      if (best_c != old_c) {
        net_upd.push_back(e);
        net_upd.push_back(best_c);
        net_upd.push_back(de_e);
      }
    }
    all_net_upd.clear();
    allgatherv_ints_comm(g.comm, net_upd, all_net_upd);
    for (size_t i = 0; i + 2 < all_net_upd.size(); i += 3) {
      int e = all_net_upd[i];
      int nc = all_net_upd[i + 1];
      double de_e = (double)all_net_upd[i + 2];
      if (e < 0 || e >= m || nc < 0 || nc >= N) continue;
      int oc = net_comm[e];
      if (nc != oc) {
        vol[oc] = std::max(0.0, vol[oc] - de_e);
        net_comm[e] = nc;
        vol[nc] += de_e;
      }
    }

    // Half-step 2: update local vertices in parallel (no vertex-vertex edges).
    for (int li = 0; li < nloc; ++li) {
      int v = v_beg + li;
      if (dv[v] <= 0.0) {
        new_loc[li] = comm[v];
        continue;
      }
      ++stamp;
      touched.clear();
      for (int e : g.inc_span(li)) {
        if (e < 0 || e >= m || g.is_sharded(e) || g.net_sz(e) < 2) continue;
        double ws = (double)std::max(1, g.net_wt(e)) / (double)g.net_sz(e);
        int c = net_comm[e];
        if (mark[c] != stamp) {
          mark[c] = stamp;
          acc[c] = ws;
          touched.push_back(c);
        } else {
          acc[c] += ws;
        }
      }
      new_loc[li] = pick_best_comm(comm[v], dv[v]);
    }
    if (nr > 1) {
      MPI_Allgatherv(new_loc.empty() ? new_comm.data() : new_loc.data(), nloc, MPI_INT,
                     new_comm.data(), counts.data(), displ.data(), MPI_INT, g.comm);
    } else if (nloc == n) {
      new_comm = new_loc;
    }

    int moved = 0;
    for (int v = 0; v < n; ++v) {
      int nc = new_comm[v];
      int oc = comm[v];
      if (nc >= 0 && nc < N && nc != oc) {
        vol[oc] = std::max(0.0, vol[oc] - dv[v]);
        comm[v] = nc;
        vol[nc] += dv[v];
        moved++;
      }
    }
    if (sweep >= 1 && (int64_t)moved * 100 < n) break;
  }

  // Degeneracy guard: drop community restriction if >80% singletons or >80% in one community.
  std::vector<int> csz((size_t)N, 0);
  int n_comms = 0, max_csz = 0;
  for (int v = 0; v < n; ++v) {
    int c = comm[v];
    if (csz[c] == 0) n_comms++;
    if (++csz[c] > max_csz) max_csz = csz[c];
  }
  if ((int64_t)n_comms * 5 > (int64_t)n * 4 || (int64_t)max_csz * 5 > (int64_t)n * 4) {
    return {};
  }
  return comm;
}

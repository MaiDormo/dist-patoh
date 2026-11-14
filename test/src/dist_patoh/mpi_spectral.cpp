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
    for (int e : g.inc[li]) {
      if (e >= 0 && e < g.nnets && g.net_size[e] >= 2)
        s += (double)std::max(1, g.net_w[e]);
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
      if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
      double avg[D] = {0, 0, 0, 0};
      int cnt = 0;
      for (int v : g.owned_pins[i]) {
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
      for (int v : g.owned_pins[i]) {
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
            small_cnt[e] = g.net_size[e];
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
      for (int e : g.inc[li]) {
        if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
        double w = (double)std::max(1, g.net_w[e]);
        double sz = (double)g.net_size[e];
        // Exclude v itself cleanly via (sum - x[v]) / (sz - 1) on hubs or star mean on small nets
        if (g.sharded[e]) {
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
    if (e < 0 || e >= g.nnets || g.net_size[e] < 2) continue;
    double span2 = 0.0;
    for (int d = 0; d < D; ++d) {
      double lo = 1e30, hi = -1e30;
      for (int v : g.owned_pins[i]) {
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
    if (g.sharded[e]) {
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

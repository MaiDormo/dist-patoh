#include "mpi/mpi_dist.hpp"
#include "mpi/mpi_dist_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

std::vector<int> block_starts(int n, int nranks) {
  std::vector<int> v0(nranks + 1, 0);
  v0[nranks] = n;
  for (int r = 1; r < nranks; ++r) {
    int lo = 0, hi = n;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if ((int)((int64_t)mid * nranks / std::max(1, n)) < r) lo = mid + 1;
      else hi = mid;
    }
    v0[r] = lo;
  }
  return v0;
}

int block_owner(const DistGraph& g, int v) {
  if (v < 0 || g.v0.empty()) return 0;
  int r = (int)(std::upper_bound(g.v0.begin(), g.v0.end(), v) - g.v0.begin()) - 1;
  if (r < 0) r = 0;
  if (r >= g.nranks) r = g.nranks - 1;
  return r;
}

namespace mpi_internal {

int64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return (int64_t)(x ^ (x >> 31));
}

constexpr int64_t kMaxMpiIntChunk = (1LL << 27);  // 134M ints (~512 MB) per MPI collective/P2P call

void send_ints_chunked(MPI_Comm comm, int dest, int tag, const int* data, int64_t count) {
  int64_t off = 0;
  while (off < count) {
    int chunk = (int)std::min<int64_t>(kMaxMpiIntChunk, count - off);
    MPI_Send(data + off, chunk, MPI_INT, dest, tag, comm);
    off += chunk;
  }
}

void recv_ints_chunked(MPI_Comm comm, int src, int tag, int* data, int64_t count) {
  int64_t off = 0;
  while (off < count) {
    int chunk = (int)std::min<int64_t>(kMaxMpiIntChunk, count - off);
    MPI_Recv(data + off, chunk, MPI_INT, src, tag, comm, MPI_STATUS_IGNORE);
    off += chunk;
  }
}

void bcast_ints_chunked(MPI_Comm comm, int root, int* data, int64_t count) {
  int64_t off = 0;
  while (off < count) {
    int chunk = (int)std::min<int64_t>(kMaxMpiIntChunk, count - off);
    MPI_Bcast(data + off, chunk, MPI_INT, root, comm);
    off += chunk;
  }
}

void adopt_small(DistGraph& g, int e, std::vector<int> pins) {
  std::sort(pins.begin(), pins.end());
  pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
  g.append_owned_net(e, pins.data(), (int)pins.size());
}

void adopt_hub(DistGraph& g, int e, std::vector<int> pins) {
  std::sort(pins.begin(), pins.end());
  pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
  if (pins.empty()) return;
  g.hub_ids.push_back(e);
  g.hub_pins.push_back(std::move(pins));
}

void finish_slice(DistGraph& g) {
  g.compress_net_w();
  rebuild_incidence_from_nets(g);
}

int v0_bin_of(int v, int n, int nbins) {
  return (int)(((int64_t)v * (int64_t)nbins) / (int64_t)n);
}

int v0_bin_start(int b, int n, int nbins) {
  return (int)(((int64_t)b * (int64_t)n) / (int64_t)nbins);
}

std::vector<int> pin_balanced_v0_from_bins(int n, int nranks, const std::vector<int64_t>& bin_pins) {
  if (nranks <= 1 || n <= 0) return block_starts(n, nranks);
  int nbins = (int)bin_pins.size();
  if (nbins <= 0) return block_starts(n, nranks);

  int64_t tot_pins = 0;
  for (int b = 0; b < nbins; ++b) tot_pins += bin_pins[(size_t)b];
  if (tot_pins <= 0) return block_starts(n, nranks);

  std::vector<int64_t> pref((size_t)nbins + 1, 0);
  for (int b = 0; b < nbins; ++b) {
    int64_t v_in_bin = (int64_t)(v0_bin_start(b + 1, n, nbins) - v0_bin_start(b, n, nbins));
    pref[(size_t)b + 1] = pref[(size_t)b] + bin_pins[(size_t)b] + std::max<int64_t>(1, v_in_bin);
  }
  int64_t tot_w = pref.back();
  std::vector<int> v0((size_t)nranks + 1, 0);
  v0[(size_t)nranks] = n;
  for (int r = 1; r < nranks; ++r) {
    int64_t target = (int64_t)(((__int128)tot_w * (int64_t)r) / nranks);
    auto it = std::lower_bound(pref.begin(), pref.end(), target);
    int b = (int)(it - pref.begin());
    if (b > 0 && b <= nbins && (pref[(size_t)b] - target) > (target - pref[(size_t)(b - 1)])) {
      --b;
    }
    int cut = v0_bin_start(std::min(b, nbins), n, nbins);
    if (n >= nranks) {
      cut = std::max(v0[(size_t)r - 1] + 1, std::min(n - (nranks - r), cut));
    } else {
      cut = std::max(v0[(size_t)r - 1], std::min(n, cut));
    }
    v0[(size_t)r] = cut;
  }
  return v0;
}

// Deterministic hash tie-breaking for net ownership across ranks with equal pin counts.
// Prevents cross-rank boundary/ordered nets from piling onto Rank 0.
int balanced_majority_owner_rank(const int* cnt, int nranks, int net_id) {
  if (nranks <= 1) return 0;
  auto rank_tie = [net_id](int r) -> uint64_t {
    uint64_t x = ((uint64_t)(uint32_t)net_id * 0x9e3779b97f4a7c15ull) ^
                 ((uint64_t)(uint32_t)r * 0xbf58476d1ce4e5b9ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  };
  int best = 0;
  int bestc = -1;
  uint64_t best_tie = ~0ULL;
  for (int r = 0; r < nranks; ++r) {
    int c = cnt[r];
    if (c > bestc) {
      bestc = c;
      best = r;
      best_tie = rank_tie(r);
    } else if (c == bestc) {
      uint64_t t = rank_tie(r);
      if (t < best_tie || (t == best_tie && r < best)) {
        best = r;
        best_tie = t;
      }
    }
  }
  return best;
}

/// Sort and deduplicate each column slice in-place using 64-bit offsets.
void dedup_csc_columns(int nnets, std::vector<int64_t>& e_ptr, std::vector<int>& e_pins) {
  int64_t w = 0;
  for (int e = 0; e < nnets; ++e) {
    int64_t beg = e_ptr[e], end = e_ptr[e + 1];
    e_ptr[e] = w;
    if (end - beg <= 1) {
      if (end > beg) e_pins[w++] = e_pins[beg];
      continue;
    }
    bool sorted_uniq = true;
    for (int64_t t = beg + 1; t < end; ++t) {
      if (e_pins[t - 1] >= e_pins[t]) {
        sorted_uniq = false;
        break;
      }
    }
    if (!sorted_uniq) {
      std::sort(e_pins.begin() + (ptrdiff_t)beg, e_pins.begin() + (ptrdiff_t)end);
      auto it = std::unique(e_pins.begin() + (ptrdiff_t)beg, e_pins.begin() + (ptrdiff_t)end);
      end = (int64_t)(it - e_pins.begin());
    }
    if (w != beg) std::memmove(&e_pins[w], &e_pins[beg], (size_t)(end - beg) * sizeof(int));
    w += end - beg;
  }
  e_ptr[nnets] = w;
  e_pins.resize((size_t)w);
}

void unpack_rank_slice(DistGraph& g, const std::vector<int>& recv_buf, bool compact_hub_meta) {
  size_t i = 0;
  while (i + 1 < recv_buf.size()) {
    int tag = recv_buf[i++];
    int len = recv_buf[i++];
    if (tag >= 0) {
      g.append_owned_net(tag, recv_buf.data() + i, len);
    } else {
      g.hub_ids.push_back(~tag);
      if (compact_hub_meta && i + 1 < recv_buf.size()) {
        int tot_esz = recv_buf[i++];
        int own = recv_buf[i++];
        g.hub_size_loc.push_back(tot_esz);
        g.hub_owner_loc.push_back(own);
      }
      g.hub_pins.emplace_back(recv_buf.begin() + (std::ptrdiff_t)i,
                              recv_buf.begin() + (std::ptrdiff_t)(i + (size_t)len));
    }
    i += (size_t)len;
  }
}

int owner_in_blocks(const std::vector<int>& b0, int nranks, int idx) {
  if (idx < 0 || b0.empty()) return 0;
  int r = (int)(std::upper_bound(b0.begin(), b0.end(), idx) - b0.begin()) - 1;
  if (r < 0) r = 0;
  if (r >= nranks) r = nranks - 1;
  return r;
}

/// Assemble a DistGraph from per-rank local CSC columns `loc_e_ptr[0..loc_c]` and `loc_e_pins`
/// where rank `r` owns net range `[c0[r], c0[r+1])`. Preserves exact net-ID ordering and tie-breaks.
void assemble_distributed_columns_to_dist_graph(DistGraph& g, const std::vector<int>& c0,
                                                std::vector<int64_t>& loc_e_ptr,
                                                std::vector<int>& loc_e_pins,
                                                bool compact_gpu_meta) {
  const int rank = g.rank;
  const int nranks = g.nranks;
  MPI_Comm c = g.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : g.comm;
  const int c_beg = c0[rank], c_end = c0[rank + 1];
  const int loc_c = std::max(0, c_end - c_beg);

  dedup_csc_columns(loc_c, loc_e_ptr, loc_e_pins);

  if (nranks > 1 && g.n > 0) {
    int nbins = std::min(g.n, 65536);
    std::vector<int64_t> bin_pins((size_t)nbins, 0);
    for (int le = 0; le < loc_c; ++le) {
      int64_t beg = loc_e_ptr[le], end = loc_e_ptr[le + 1];
      if (end - beg <= 1) continue;
      for (int64_t t = beg; t < end; ++t) {
        int v = loc_e_pins[(size_t)t];
        if (v >= 0 && v < g.n) bin_pins[(size_t)v0_bin_of(v, g.n, nbins)]++;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, bin_pins.data(), nbins, MPI_INT64_T, MPI_SUM, c);
    g.v0 = pin_balanced_v0_from_bins(g.n, nranks, bin_pins);
  }

  std::vector<int> loc_packed((size_t)loc_c, 0), loc_own((size_t)loc_c, 0);
  std::vector<int> cnt(nranks, 0);
  int64_t loc_pins_sum = 0;
  for (int le = 0; le < loc_c; ++le) {
    int64_t beg = loc_e_ptr[le], end = loc_e_ptr[le + 1];
    int64_t esz = end - beg;
    if (esz > 1) loc_pins_sum += esz;
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int64_t t = beg; t < end; ++t) {
      int v = loc_e_pins[(size_t)t];
      if (v >= 0 && v < g.n) cnt[block_owner(g, v)]++;
    }
    int best = balanced_majority_owner_rank(cnt.data(), nranks, c_beg + le);
    uint32_t pk = ((uint32_t)std::min<int64_t>(esz, INT_MAX) & 0x7fffffffu) |
                  ((g.fanout && esz > g.hub_cap) ? 0x80000000u : 0u);
    loc_packed[(size_t)le] = (int)pk;
    loc_own[(size_t)le] = best;
  }

  if (compact_gpu_meta) {
    g.unit_net_w = true;
    int64_t glob_pins_sum = loc_pins_sum;
    if (nranks > 1) {
      MPI_Allreduce(&loc_pins_sum, &glob_pins_sum, 1, MPI_INT64_T, MPI_SUM, c);
    }
    g.total_pins_cached = glob_pins_sum;
    int loc_v = (rank >= 0 && rank + 1 < (int)g.v0.size())
                    ? std::max(0, g.v0[(size_t)rank + 1] - g.v0[(size_t)rank])
                    : 0;
    g.vw.assign((size_t)loc_v, 1);
  } else {
    g.alloc_net_meta(g.nnets, nranks, true);
    std::vector<int> all_packed;
    allgatherv_ints_comm(c, loc_packed, all_packed);
    for (int e = 0; e < g.nnets && e < (int)all_packed.size(); ++e) {
      g.net_size_sharded[(size_t)e] = (uint32_t)all_packed[(size_t)e];
    }
    std::vector<int>().swap(all_packed);

    std::vector<int> all_own;
    allgatherv_ints_comm(c, loc_own, all_own);
    for (int e = 0; e < g.nnets && e < (int)all_own.size(); ++e) {
      g.set_net_own(e, all_own[(size_t)e]);
    }
    std::vector<int>().swap(all_own);
  }

  // Route owned nets and sharded hub fragments to their target ranks.
  std::vector<std::vector<int>> ship(nranks);
  for (int le = 0; le < loc_c; ++le) {
    int e = c_beg + le;
    int64_t beg = loc_e_ptr[le], end = loc_e_ptr[le + 1];
    int64_t esz = end - beg;
    if (esz <= 1) continue;
    bool sharded = (((uint32_t)loc_packed[(size_t)le] & 0x80000000u) != 0u);
    int owner = loc_own[(size_t)le];
    if (!sharded) {
      auto& out = ship[owner];
      out.push_back(e);
      out.push_back((int)esz);
      out.insert(out.end(), loc_e_pins.begin() + (ptrdiff_t)beg,
                 loc_e_pins.begin() + (ptrdiff_t)end);
      continue;
    }
    for (int64_t t = beg; t < end;) {
      int r = block_owner(g, loc_e_pins[(size_t)t]);
      int64_t t_end = t + 1;
      int v_hi = g.v0[r + 1];
      while (t_end < end && loc_e_pins[(size_t)t_end] < v_hi) ++t_end;
      auto& out = ship[r];
      out.push_back(~e);
      out.push_back((int)(t_end - t));
      if (compact_gpu_meta) {
        out.push_back((int)std::min<int64_t>(esz, INT_MAX));
        out.push_back(owner);
      }
      out.insert(out.end(), loc_e_pins.begin() + (ptrdiff_t)t,
                 loc_e_pins.begin() + (ptrdiff_t)t_end);
      t = t_end;
    }
  }
  std::vector<int>().swap(loc_packed);
  std::vector<int>().swap(loc_own);
  std::vector<int64_t>().swap(loc_e_ptr);
  std::vector<int>().swap(loc_e_pins);

  // Don't charge loader net-slice distribution to algorithm telemetry counters.
  int64_t saved_sent = g.ints_sent;
  int64_t saved_rounds = g.alltoall_rounds;
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  std::vector<std::vector<int>>().swap(ship);
  g.ints_sent = saved_sent;
  g.alltoall_rounds = saved_rounds;

  // Since sender rank `q` owns contiguous net IDs `[c0[q], c0[q+1])` in ascending order,
  // unpacking `q = 0 .. nranks - 1` produces owned_ids and hub_ids in strictly ascending net order.
  for (int q = 0; q < nranks; ++q) {
    unpack_rank_slice(g, recv[q], compact_gpu_meta);
    std::vector<int>().swap(recv[q]);
  }
  std::vector<std::vector<int>>().swap(recv);
  if (!compact_gpu_meta) finish_slice(g);
}

}  // namespace mpi_internal

void alltoallv_ints(DistGraph& g, const std::vector<std::vector<int>>& send,
                    std::vector<std::vector<int>>& recv) {
  int nr = g.nranks;
  MPI_Comm comm = g.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : g.comm;
  g.alltoall_rounds++;

  std::vector<int64_t> sc64(nr, 0), rc64(nr, 0);
  for (int r = 0; r < nr; ++r) {
    sc64[r] = (int64_t)send[r].size();
    g.ints_sent += sc64[r];
  }
  MPI_Alltoall(sc64.data(), 1, MPI_INT64_T, rc64.data(), 1, MPI_INT64_T, comm);
  int64_t st64 = 0, rt64 = 0;
  for (int r = 0; r < nr; ++r) {
    st64 += sc64[r];
    rt64 += rc64[r];
  }
  int loc_fits = (st64 <= (int64_t)INT_MAX && rt64 <= (int64_t)INT_MAX) ? 1 : 0;
  int all_fits = loc_fits;
  if (nr > 1) {
    MPI_Allreduce(&loc_fits, &all_fits, 1, MPI_INT, MPI_MIN, comm);
  }
  if (all_fits) {
    std::vector<int> sc(nr), rc(nr), sd(nr), rd(nr);
    int st = 0, rt = 0;
    for (int r = 0; r < nr; ++r) {
      sc[r] = (int)sc64[r];
      rc[r] = (int)rc64[r];
      sd[r] = st;
      rd[r] = rt;
      st += sc[r];
      rt += rc[r];
    }
    std::vector<int> sb((size_t)st), rb((size_t)rt);
    for (int r = 0; r < nr; ++r)
      std::copy(send[r].begin(), send[r].end(), sb.begin() + sd[r]);
    MPI_Alltoallv(sb.data(), sc.data(), sd.data(), MPI_INT, rb.data(), rc.data(), rd.data(),
                  MPI_INT, comm);
    std::vector<int>().swap(sb);
    recv.assign(nr, {});
    for (int r = 0; r < nr; ++r)
      recv[r].assign(rb.begin() + rd[r], rb.begin() + rd[r] + rc[r]);
    return;
  }

  // Large-volume 64-bit fallback: exchange directly in chunks without intermediate flat sb/rb.
  recv.assign(nr, {});
  for (int r = 0; r < nr; ++r) recv[r].resize((size_t)rc64[r]);
  if (g.rank >= 0 && g.rank < nr && rc64[g.rank] > 0) {
    std::copy(send[g.rank].begin(), send[g.rank].end(), recv[g.rank].begin());
  }
  for (int step = 1; step < nr; ++step) {
    int dst = (g.rank + step) % nr;
    int src = (g.rank - step + nr) % nr;
    int64_t soff = 0, roff = 0;
    int64_t scnt = sc64[dst], rcnt = rc64[src];
    while (soff < scnt || roff < rcnt) {
      int sch = soff < scnt ? (int)std::min<int64_t>(mpi_internal::kMaxMpiIntChunk, scnt - soff) : 0;
      int rch = roff < rcnt ? (int)std::min<int64_t>(mpi_internal::kMaxMpiIntChunk, rcnt - roff) : 0;
      const int* sptr = sch > 0 ? (send[dst].data() + soff) : nullptr;
      int* rptr = rch > 0 ? (recv[src].data() + roff) : nullptr;
      int sdst = sch > 0 ? dst : MPI_PROC_NULL;
      int rsrc = rch > 0 ? src : MPI_PROC_NULL;
      MPI_Sendrecv(sptr, sch, MPI_INT, sdst, 910 + step, rptr, rch, MPI_INT, rsrc, 910 + step,
                   comm, MPI_STATUS_IGNORE);
      soff += sch;
      roff += rch;
    }
  }
}

void allgatherv_ints_comm(MPI_Comm comm, const std::vector<int>& local, std::vector<int>& all) {
  MPI_Comm c = comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm;
  int nr = 1, rank = 0;
  MPI_Comm_size(c, &nr);
  MPI_Comm_rank(c, &rank);
  if (nr <= 1) {
    all = local;
    return;
  }
  int64_t lsz64 = (int64_t)local.size();
  std::vector<int64_t> cnts64(nr, 0), disp64(nr, 0);
  MPI_Allgather(&lsz64, 1, MPI_INT64_T, cnts64.data(), 1, MPI_INT64_T, c);
  int64_t tot64 = 0;
  for (int r = 0; r < nr; ++r) {
    disp64[r] = tot64;
    tot64 += cnts64[r];
  }
  all.resize((size_t)tot64);
  if (tot64 <= (int64_t)INT_MAX) {
    std::vector<int> cnts(nr, 0), disp(nr, 0);
    for (int r = 0; r < nr; ++r) {
      cnts[r] = (int)cnts64[r];
      disp[r] = (int)disp64[r];
    }
    MPI_Allgatherv(local.data(), (int)lsz64, MPI_INT, all.data(), cnts.data(), disp.data(),
                   MPI_INT, c);
    return;
  }
  for (int root = 0; root < nr; ++root) {
    if (cnts64[root] <= 0) continue;
    if (rank == root && !local.empty()) {
      std::copy(local.begin(), local.end(), all.begin() + (ptrdiff_t)disp64[root]);
    }
    mpi_internal::bcast_ints_chunked(c, root, all.data() + disp64[root], cnts64[root]);
  }
}

void apply_weights(DistGraph& g, uint64_t seed, bool random_weights) {
  if (!random_weights) return;
  for (int v = 0; v < g.n; ++v) {
    uint64_t x = (uint64_t)v * 0x9e3779b97f4a7c15ull ^ seed;
    g.vw[v] = 1 + (int)((mpi_internal::mix64(x) & 0x7fffffff) % 100);
  }
}

void rebuild_incidence_from_nets(DistGraph& g) {
  g.slot_idx.reset();
  int rank = g.rank;
  int loc = std::max(0, g.v0[rank + 1] - g.v0[rank]);
  int v_lo = g.v0[rank], v_hi = g.v0[rank + 1];
  std::vector<int> deg((size_t)loc, 0);
  std::vector<std::vector<int>> ship(g.nranks);
  auto count_or_ship = [&](int e, IntSpan pins) {
    for (int v : pins) {
      if (v < 0 || v >= g.n) continue;
      int dest = block_owner(g, v);
      if (dest == rank) {
        if (v >= v_lo && v < v_hi) deg[(size_t)(v - v_lo)]++;
      } else {
        ship[dest].push_back(v);
        ship[dest].push_back(e);
      }
    }
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) count_or_ship(g.owned_ids[i], g.owned_span(i));
  for (int i = 0; i < (int)g.hub_ids.size(); ++i)
    count_or_ship(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  std::vector<std::vector<int>>().swap(ship);

  for (int r = 0; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int v = buf[i];
      if (v >= v_lo && v < v_hi) deg[(size_t)(v - v_lo)]++;
    }
  }
  g.inc_ptr.assign((size_t)loc + 1, 0);
  for (int lv = 0; lv < loc; ++lv) g.inc_ptr[(size_t)lv + 1] = g.inc_ptr[(size_t)lv] + deg[(size_t)lv];
  std::vector<int>().swap(deg);
  {
    std::vector<int64_t> cur = g.inc_ptr;
    g.inc_data.resize((size_t)g.inc_ptr[(size_t)loc]);

    auto fill_local = [&](int e, IntSpan pins) {
      for (int v : pins) {
        if (v >= v_lo && v < v_hi) g.inc_data[(size_t)cur[(size_t)(v - v_lo)]++] = e;
      }
    };
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) fill_local(g.owned_ids[i], g.owned_span(i));
    for (int i = 0; i < (int)g.hub_ids.size(); ++i)
      fill_local(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});
    for (int r = 0; r < g.nranks; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 1 < buf.size(); i += 2) {
        int v = buf[i], e = buf[i + 1];
        if (v >= v_lo && v < v_hi) g.inc_data[(size_t)cur[(size_t)(v - v_lo)]++] = e;
      }
      std::vector<int>().swap(recv[r]);
    }
    std::vector<std::vector<int>>().swap(recv);
  }

  int64_t wpos = 0;
  int64_t prev_end = g.inc_ptr[0];
  g.inc_ptr[0] = 0;
  for (int lv = 0; lv < loc; ++lv) {
    int64_t b = prev_end;
    int64_t e = g.inc_ptr[(size_t)lv + 1];
    prev_end = e;
    if (e > b) {
      auto it_b = g.inc_data.begin() + (ptrdiff_t)b;
      auto it_e = g.inc_data.begin() + (ptrdiff_t)e;
      std::sort(it_b, it_e);
      auto it_u = std::unique(it_b, it_e);
      int64_t len = (int64_t)(it_u - it_b);
      if (wpos != b && len > 0) std::move(it_b, it_u, g.inc_data.begin() + (ptrdiff_t)wpos);
      wpos += len;
    }
    g.inc_ptr[(size_t)lv + 1] = wpos;
  }
  g.inc_data.resize((size_t)wpos);
  g.inc_data.shrink_to_fit();
}

int64_t global_pins(const DistGraph& g) {
  if (g.total_pins_cached >= 0) return g.total_pins_cached;
  int64_t s = 0;
  for (uint32_t pk : g.net_size_sharded) {
    int z = (int)(pk & 0x7fffffffu);
    if (z > 1) s += z;
  }
  return s;
}

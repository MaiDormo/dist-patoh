#include "mpi/mpi_host_oracle.hpp"
#include "mpi/mpi_dist_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace mpi_internal;

DistGraph slice_hypergraph(const Hypergraph& h, int rank, int nranks, bool fanout,
                           int hub_cap, MPI_Comm comm) {
  DistGraph g;
  g.comm = comm;
  g.n = h.nverts;
  g.nnets = h.nnets;
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.fanout = fanout;
  if (nranks > 1 && g.n > 0) {
    int nbins = std::min(g.n, 65536);
    std::vector<int64_t> bin_pins((size_t)nbins, 0);
    for (int e = 0; e < g.nnets; ++e) {
      if (h.net_size(e) <= 1) continue;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        if (v >= 0 && v < g.n) bin_pins[(size_t)v0_bin_of(v, g.n, nbins)]++;
      }
    }
    g.v0 = pin_balanced_v0_from_bins(g.n, nranks, bin_pins);
  } else {
    g.v0 = block_starts(g.n, nranks);
  }
  g.vw.assign(g.n, 1);
  for (int v = 0; v < g.n && v < (int)h.v_w.size(); ++v) g.vw[v] = std::max(1, h.v_w[v]);
  g.alloc_net_meta(g.nnets, nranks, false);
  for (int e = 0; e < g.nnets && e < (int)h.e_w.size(); ++e) g.set_net_wt(e, std::max(1, h.e_w[e]));
  std::vector<int> cnt(nranks, 0);
  for (int e = 0; e < g.nnets; ++e) {
    int esz = h.net_size(e);
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
      int v = h.e_pins[t];
      if (v >= 0 && v < g.n) cnt[block_owner(g, v)]++;
    }
    int best = balanced_majority_owner_rank(cnt.data(), nranks, e);
    g.set_net_own(e, best);
    bool shard = fanout && esz > hub_cap;
    g.set_net_sz_sharded(e, esz, shard);
    if (esz <= 1) continue;
    if (!shard) {
      if (best != rank) continue;
      std::vector<int> pins;
      pins.reserve(esz);
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) pins.push_back(h.e_pins[t]);
      adopt_small(g, e, std::move(pins));
    } else {
      std::vector<int> pins;
      for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) {
        int v = h.e_pins[t];
        if (block_owner(g, v) == rank) pins.push_back(v);
      }
      adopt_hub(g, e, std::move(pins));
    }
  }
  finish_slice(g);
  return g;
}

DistGraph make_hub(int hub_pins, int degree, int rank, int nranks, bool fanout, int hub_cap,
                   MPI_Comm comm) {
  int n = std::max(hub_pins, degree > 0 ? degree + 1 : 0);
  if (n < 1) n = 1;
  int nnets = 1 + std::max(0, degree);
  Hypergraph h;
  h.nverts = n;
  h.nnets = nnets;
  h.v_w.assign(n, 1);
  h.e_w.assign(nnets, 1);
  h.v_ptr.assign(n + 1, 0);
  h.e_ptr.assign(nnets + 1, 0);
  std::vector<std::vector<int>> pins(nnets);
  if (hub_pins > 0) {
    for (int v = 0; v < hub_pins && v < n; ++v) pins[0].push_back(v);
  } else {
    pins[0].push_back(0);
  }
  for (int i = 0; i < degree; ++i) {
    pins[i + 1].push_back(0);
    int u = i + 1;
    if (u < n && u != 0) pins[i + 1].push_back(u);
  }
  for (int e = 0; e < nnets; ++e) h.e_ptr[e + 1] = h.e_ptr[e] + (int)pins[e].size();
  h.e_pins.reserve(h.e_ptr.back());
  for (auto& p : pins) h.e_pins.insert(h.e_pins.end(), p.begin(), p.end());
  for (int v : h.e_pins)
    if (v >= 0 && v < n) h.v_ptr[v + 1]++;
  for (int v = 0; v < n; ++v) h.v_ptr[v + 1] += h.v_ptr[v];
  h.v_nets.assign(h.e_pins.size(), 0);
  std::vector<int> fill = h.v_ptr;
  for (int e = 0; e < nnets; ++e)
    for (int t = h.e_ptr[e]; t < h.e_ptr[e + 1]; ++t) h.v_nets[fill[h.e_pins[t]]++] = e;
  h.part.assign(n, 0);
  return slice_hypergraph(h, rank, nranks, fanout, hub_cap, comm);
}

namespace {

void unique_sorted(std::vector<int>& p) {
  std::sort(p.begin(), p.end());
  p.erase(std::unique(p.begin(), p.end()), p.end());
}

std::vector<int> rewrite_pin_list(IntSpan pins, const std::vector<int>& map, int n_new) {
  std::vector<int> out;
  out.reserve((size_t)pins.size());
  for (int v : pins) {
    if (v < 0 || v >= (int)map.size()) continue;
    int m = map[v];
    if (m >= 0 && m < n_new) out.push_back(m);
  }
  unique_sorted(out);
  return out;
}

void assemble_sharded_coarse_nets(DistGraph& o, std::vector<int>& local_size) {
  std::vector<std::vector<int>> ship(o.nranks);
  for (int i = 0; i < (int)o.hub_ids.size(); ++i) {
    int e = o.hub_ids[i];
    int dest = o.net_own(e);
    if (dest == o.rank) continue;
    ship[dest].push_back(e);
    ship[dest].push_back((int)o.hub_pins[i].size());
    ship[dest].insert(ship[dest].end(), o.hub_pins[i].begin(), o.hub_pins[i].end());
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(o, ship, recv);

  std::unordered_map<int, std::vector<int>> acc;
  for (int i = 0; i < (int)o.hub_ids.size(); ++i) {
    if (o.net_own(o.hub_ids[i]) == o.rank) acc[o.hub_ids[i]] = o.hub_pins[i];
  }
  for (int r = 0; r < o.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i < buf.size();) {
      int e = buf[i++];
      int len = buf[i++];
      if (i + (size_t)len > buf.size()) break;
      auto& a = acc[e];
      a.insert(a.end(), buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
      i += len;
    }
  }
  std::vector<std::vector<int>> reshard(o.nranks);
  for (auto& kv : acc) {
    int e = kv.first;
    unique_sorted(kv.second);
    int sz = (int)kv.second.size();
    bool shard = o.fanout && sz > o.hub_cap;
    o.set_net_sharded(e, shard);
    local_size[e] = sz;
    if (!shard && sz > 1) {
      // Assemble on the coordinator and drop the per-rank fragments.
      o.set_net_sz_sharded(e, sz, false);
      o.append_owned_net(e, kv.second.data(), sz);
    } else if (shard && sz > 1) {
      for (size_t t = 0; t < kv.second.size();) {
        int r = block_owner(o, kv.second[t]);
        size_t t_end = t + 1;
        int v_hi = o.v0[(size_t)r + 1];
        while (t_end < kv.second.size() && kv.second[t_end] < v_hi) ++t_end;
        auto& out = reshard[(size_t)r];
        out.push_back(e);
        out.push_back((int)(t_end - t));
        out.insert(out.end(), kv.second.begin() + (ptrdiff_t)t,
                   kv.second.begin() + (ptrdiff_t)t_end);
        t = t_end;
      }
    }
  }
  std::vector<std::vector<int>> recv_reshard;
  alltoallv_ints(o, reshard, recv_reshard);
  o.hub_ids.clear();
  o.hub_pins.clear();
  for (int r = 0; r < o.nranks; ++r) {
    const auto& buf = recv_reshard[(size_t)r];
    for (size_t i = 0; i < buf.size();) {
      int e = buf[i++];
      int len = buf[i++];
      if (i + (size_t)len > buf.size()) break;
      o.hub_ids.push_back(e);
      o.hub_pins.emplace_back(buf.begin() + (ptrdiff_t)i, buf.begin() + (ptrdiff_t)i + len);
      i += (size_t)len;
    }
  }
}

void prune_inactive_nets(DistGraph& o) {
  {
    std::vector<int> ids;
    std::vector<std::vector<int>> pins;
    for (int i = 0; i < (int)o.hub_ids.size(); ++i) {
      int e = o.hub_ids[i];
      if (e < 0 || e >= o.nnets || o.net_sz(e) <= 1 || !o.is_sharded(e) || o.hub_pins[i].empty())
        continue;
      ids.push_back(e);
      pins.push_back(std::move(o.hub_pins[i]));
    }
    o.hub_ids.swap(ids);
    o.hub_pins.swap(pins);
  }
  {
    std::vector<int> ids;
    std::vector<int64_t> ptr{0};
    std::vector<int> data;
    ids.reserve(o.owned_ids.size());
    data.reserve(o.owned_data.size());
    for (int i = 0; i < (int)o.owned_ids.size(); ++i) {
      int e = o.owned_ids[i];
      if (e < 0 || e >= o.nnets || o.net_sz(e) <= 1 || o.is_sharded(e)) continue;
      auto op = o.owned_span(i);
      ids.push_back(e);
      data.insert(data.end(), op.begin(), op.end());
      ptr.push_back((int64_t)data.size());
    }
    data.shrink_to_fit();
    o.owned_ids.swap(ids);
    o.owned_ptr.swap(ptr);
    o.owned_data.swap(data);
  }
}

uint64_t hash_sorted_pins(IntSpan pins) {
  uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)pins.size();
  for (int v : pins) {
    uint64_t x = (uint64_t)(uint32_t)v * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 30)) * 0x94d049bb133111ebull;
    h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  }
  return h ^ (h >> 31);
}

struct DedupSpan {
  uint64_t h;
  size_t off;
  int len;
  int64_t w;
};

struct DedupMerged {
  std::vector<DedupSpan> spans;
  std::vector<int> arena;
};

// Deterministic majority-owner rank for a sorted pin span.
// Because `pins` is sorted and `g.v0` is monotonic, pins on the same rank form a
// single contiguous run, so this runs in O(|pins|) time with O(1) stack space.
// Ties among equal-count majority ranks break deterministically using a hash of
// (pin_hash, rank) so cross-rank nets balance evenly across their incident ranks
// instead of piling onto rank 0, while identical pin sets always map identically.
int majority_owner_rank(const DistGraph& g, IntSpan pins, uint64_t pin_hash) {
  const int nr = g.nranks;
  if (nr <= 1 || pins.empty()) return 0;
  auto rank_tie = [pin_hash](int r) -> uint64_t {
    uint64_t x = pin_hash ^ ((uint64_t)(uint32_t)r * 0x9e3779b97f4a7c15ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  };
  int best_r = -1;
  int best_cnt = 0;
  uint64_t best_tie = ~0ull;
  int cur_r = -1;
  int cur_cnt = 0;
  auto consider = [&](int r, int cnt) {
    if (cnt <= 0) return;
    if (cnt > best_cnt) {
      best_cnt = cnt;
      best_r = r;
      best_tie = rank_tie(r);
    } else if (cnt == best_cnt) {
      uint64_t t = rank_tie(r);
      if (t < best_tie || (t == best_tie && r < best_r)) {
        best_r = r;
        best_tie = t;
      }
    }
  };
  for (int v : pins) {
    int r = block_owner(g, v);
    if (r == cur_r) {
      cur_cnt++;
    } else {
      consider(cur_r, cur_cnt);
      cur_r = r;
      cur_cnt = 1;
    }
  }
  consider(cur_r, cur_cnt);
  return (best_r >= 0 && best_r < nr) ? best_r : 0;
}

DedupMerged bucket_and_merge_owned_nets(DistGraph& g, bool majority_owner) {
  const int nr = g.nranks;
  const int rank = g.rank;
  std::vector<std::vector<int>> ship(nr);
  DedupMerged out;
  std::vector<DedupSpan> spans;
  if (majority_owner) {
    out.arena.reserve(g.owned_data.size());
    spans.reserve(g.owned_ids.size() + 16);
  }
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    auto op = g.owned_span((int)i);
    if (e < 0 || e >= g.nnets || op.size() <= 1) continue;
    uint64_t h = hash_sorted_pins(op);
    int dest = majority_owner ? majority_owner_rank(g, op, h) : (int)(h % (uint64_t)nr);
    int w = g.net_wt(e);
    if (majority_owner && dest == rank) {
      size_t off = out.arena.size();
      out.arena.insert(out.arena.end(), op.begin(), op.end());
      spans.push_back({h, off, (int)op.size(), std::max<int64_t>(1, (int64_t)w)});
      continue;
    }
    ship[dest].push_back((int)(h & 0xffffffffu));
    ship[dest].push_back((int)(h >> 32));
    ship[dest].push_back(w);
    ship[dest].push_back((int)op.size());
    ship[dest].insert(ship[dest].end(), op.begin(), op.end());
  }
  // Free pre-dedup owned nets and incidence caches before alltoallv allocates recv/merged arenas.
  g.clear_owned_nets();
  g.clear_inc_and_ghosts();
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  std::vector<std::vector<int>>().swap(ship);

  size_t total_pins_recv = 0;
  for (int r = 0; r < nr; ++r) total_pins_recv += recv[r].size();
  out.arena.reserve(out.arena.size() + total_pins_recv);
  spans.reserve(spans.size() + total_pins_recv / 6 + 16);
  for (int r = 0; r < nr; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 3 < buf.size();) {
      uint64_t h = ((uint64_t)(uint32_t)buf[i + 1] << 32) | (uint32_t)buf[i];
      int64_t w = buf[i + 2];
      int len = buf[i + 3];
      i += 4;
      if (len <= 1 || i + (size_t)len > buf.size()) break;
      size_t off = out.arena.size();
      out.arena.insert(out.arena.end(), buf.begin() + (ptrdiff_t)i,
                       buf.begin() + (ptrdiff_t)i + len);
      spans.push_back({h, off, len, std::max<int64_t>(1, w)});
      i += (size_t)len;
    }
    std::vector<int>().swap(recv[r]);
  }
  std::vector<std::vector<int>>().swap(recv);

  {
    const int* base = out.arena.data();
    std::sort(spans.begin(), spans.end(), [base](const DedupSpan& a, const DedupSpan& b) {
      if (a.len != b.len) return a.len < b.len;
      if (a.h != b.h) return a.h < b.h;
      return std::lexicographical_compare(base + a.off, base + a.off + a.len,
                                          base + b.off, base + b.off + b.len);
    });
  }

  const int* base = out.arena.data();
  out.spans.reserve(spans.size());
  for (size_t i = 0; i < spans.size();) {
    int64_t sum_w = spans[i].w;
    size_t j = i + 1;
    while (j < spans.size() && spans[j].len == spans[i].len && spans[j].h == spans[i].h &&
           std::equal(base + spans[i].off, base + spans[i].off + spans[i].len,
                      base + spans[j].off)) {
      sum_w = std::min<int64_t>(1000000000LL, sum_w + spans[j].w);
      j++;
    }
    spans[i].w = sum_w;
    out.spans.push_back(spans[i]);
    i = j;
  }
  return out;
}

}  // namespace

DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc) {
  DistGraph o;
  o.n = n_new;
  o.nnets = g.nnets;
  o.comm = g.comm;
  o.rank = g.rank;
  o.nranks = g.nranks;
  o.tau_net = g.tau_net;
  o.hub_cap = g.hub_cap;
  o.fanout = g.fanout;
  o.v0 = v0_new;
  o.vw = vw_new;
  const bool unit_w = g.unit_net_w;
  o.alloc_net_meta(g.nnets, o.nranks, unit_w);
  if (!unit_w) o.net_w = g.net_w;
  o.net_owner16 = g.net_owner16;
  o.net_owner32 = g.net_owner32;
  o.ints_sent = g.ints_sent;
  o.comm_ints = g.comm_ints;
  o.ghost_msgs = g.ghost_msgs;
  o.alltoall_rounds = g.alltoall_rounds;
  o.n_orig = g.n_orig > 0 ? g.n_orig : g.n;

  std::vector<int> local_size(g.nnets, 0);
  {
    std::vector<int> scratch;
    scratch.reserve(128);
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      scratch.clear();
      for (int v : g.owned_span(i)) {
        if (v < 0 || v >= (int)map.size()) continue;
        int m = map[v];
        if (m >= 0 && m < n_new) scratch.push_back(m);
      }
      if (scratch.size() <= 1) continue;
      unique_sorted(scratch);
      if ((int)scratch.size() <= 1) continue;
      local_size[e] = (int)scratch.size();
      o.set_net_sz_sharded(e, (int)scratch.size(), false);
      o.append_owned_net(e, scratch.data(), (int)scratch.size());
    }
  }

  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    auto pins = rewrite_pin_list(
        IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()}, map, n_new);
    o.hub_ids.push_back(e);
    o.hub_pins.push_back(std::move(pins));
  }

  assemble_sharded_coarse_nets(o, local_size);

  if (o.nnets > 0) {
    if (!build_inc) {
      // Caller will immediately run dedup_compact_nets, which rebuilds net_size_sharded
      // from scratch and only needs exact (size, sharded) on surviving sharded hub nets.
      int any_hub = o.hub_ids.empty() ? 0 : 1;
      if (o.nranks > 1) MPI_Allreduce(MPI_IN_PLACE, &any_hub, 1, MPI_INT, MPI_MAX, o.comm);
      if (any_hub) {
        std::vector<int> uniq_hubs;
        if (o.nranks > 1) allgatherv_ints_comm(o.comm, o.hub_ids, uniq_hubs);
        else uniq_hubs = o.hub_ids;
        std::sort(uniq_hubs.begin(), uniq_hubs.end());
        uniq_hubs.erase(std::unique(uniq_hubs.begin(), uniq_hubs.end()), uniq_hubs.end());
        const int S = (int)uniq_hubs.size();
        std::vector<uint32_t> hub_pk((size_t)S, 0u);
        for (int si = 0; si < S; ++si) {
          int e = uniq_hubs[(size_t)si];
          if (e >= 0 && e < o.nnets && o.net_own(e) == o.rank) {
            uint32_t sz = (uint32_t)std::max(0, local_size[(size_t)e]) & 0x7fffffffu;
            hub_pk[(size_t)si] = sz | (o.is_sharded(e) ? 0x80000000u : 0u);
          }
        }
        if (o.nranks > 1 && S > 0) {
          MPI_Allreduce(MPI_IN_PLACE, hub_pk.data(), S, MPI_UINT32_T, MPI_BOR, o.comm);
        }
        for (int si = 0; si < S; ++si) {
          int e = uniq_hubs[(size_t)si];
          if (e >= 0 && e < o.nnets) {
            o.set_net_sz_sharded(e, (int)(hub_pk[(size_t)si] & 0x7fffffffu),
                                 (hub_pk[(size_t)si] & 0x80000000u) != 0);
          }
        }
      }
    } else {
      // Every net's coarse size & sharded flag is computed by exactly one rank (its owner),
      // so a single packed uint32_t MPI_BOR Allreduce replaces two O(nnets) Allreduces.
      for (int e = 0; e < o.nnets; ++e) {
        uint32_t sz = (uint32_t)std::max(0, local_size[(size_t)e]) & 0x7fffffffu;
        o.net_size_sharded[(size_t)e] = sz | (o.is_sharded(e) ? 0x80000000u : 0u);
      }
      if (o.nranks > 1) {
        MPI_Allreduce(MPI_IN_PLACE, o.net_size_sharded.data(), o.nnets, MPI_UINT32_T, MPI_BOR,
                      o.comm);
      }
    }
  }
  std::vector<int>().swap(local_size);

  prune_inactive_nets(o);
  o.compress_net_w();
  if (build_inc) {
    rebuild_incidence_from_nets(o);
  }
  return o;
}

void dedup_compact_nets(DistGraph& g, bool majority_owner) {
  if (g.nnets <= 0 || g.n <= 0) {
    int loc = g.v0.empty() ? 0 : std::max(0, g.v0[g.rank + 1] - g.v0[g.rank]);
    if (g.inc_verts() != loc) {
      g.inc_ptr.assign((size_t)loc + 1, 0);
      g.inc_data.clear();
    }
    g.g_ptr.clear();
    g.g0_flat.clear();
    g.g1_flat.clear();
    return;
  }
  const int rank = g.rank;
  const int nr = std::max(1, g.nranks);

  DedupMerged merged = bucket_and_merge_owned_nets(g, majority_owner);
  int local_owned = (int)merged.spans.size();
  std::vector<int> rank_cnts(nr, local_owned);
  if (nr > 1) MPI_Allgather(&local_owned, 1, MPI_INT, rank_cnts.data(), 1, MPI_INT, g.comm);

  int owned_base = 0, total_owned = 0;
  for (int r = 0; r < nr; ++r) {
    if (r < rank) owned_base += rank_cnts[r];
    total_owned += rank_cnts[r];
  }

  // Compact surviving sharded hub nets consistently across all ranks.
  std::vector<int> hub_old_to_new(g.nnets, -1);
  int total_hubs = 0;
  std::vector<int> glob_hub_list;
  for (int e = 0; e < g.nnets; ++e) {
    if (g.is_sharded(e) && g.net_sz(e) > 1) {
      hub_old_to_new[e] = total_owned + total_hubs++;
      glob_hub_list.push_back(e);
    }
  }
  const int nnets_new = total_owned + total_hubs;

  std::vector<int> new_w(nnets_new, 1);
  std::vector<uint32_t> new_sz_sh(nnets_new, 0u);
  std::vector<uint16_t> new_own16(nr <= 65535 ? nnets_new : 0, 0u);
  std::vector<int> new_own32(nr > 65535 ? nnets_new : 0, 0);
  auto set_new_own = [&](int ne, int own) {
    if (!new_own16.empty()) new_own16[(size_t)ne] = (uint16_t)std::max(0, own);
    else new_own32[(size_t)ne] = own;
  };
  size_t owned_tot_pins = 0;
  for (int j = 0; j < local_owned; ++j) owned_tot_pins += (size_t)merged.spans[(size_t)j].len;
  g.owned_ids.resize((size_t)local_owned);
  g.owned_ptr.resize((size_t)local_owned + 1);
  g.owned_data.resize(owned_tot_pins);
  std::vector<int> loc_meta((size_t)local_owned * 2);
  int64_t opos = 0;
  g.owned_ptr[0] = 0;
  for (int j = 0; j < local_owned; ++j) {
    int ne = owned_base + j;
    const DedupSpan& sp = merged.spans[(size_t)j];
    g.owned_ids[(size_t)j] = ne;
    if (sp.len > 0) {
      std::copy(merged.arena.data() + sp.off, merged.arena.data() + sp.off + sp.len,
                g.owned_data.data() + opos);
    }
    opos += sp.len;
    g.owned_ptr[(size_t)j + 1] = opos;
    loc_meta[(size_t)j * 2] = (int)sp.w;
    loc_meta[(size_t)j * 2 + 1] = sp.len;
  }
  std::vector<DedupSpan>().swap(merged.spans);
  std::vector<int>().swap(merged.arena);

  // Sync owned-net weights/sizes via 1 compact Allgatherv (owner/sharded=0 are implicit by rank range).
  if (total_owned > 0) {
    if (nr <= 1) {
      for (int j = 0; j < local_owned; ++j) {
        new_w[j] = loc_meta[(size_t)j * 2];
        new_sz_sh[j] = (uint32_t)std::max(0, loc_meta[(size_t)j * 2 + 1]) & 0x7fffffffu;
        set_new_own(j, 0);
      }
    } else {
      std::vector<int> all_meta;
      allgatherv_ints_comm(g.comm, loc_meta, all_meta);
      std::vector<int>().swap(loc_meta);
      int pos = 0;
      for (int r = 0; r < nr; ++r) {
        for (int j = 0; j < rank_cnts[r]; ++j) {
          int ne = pos++;
          new_w[ne] = all_meta[(size_t)ne * 2];
          new_sz_sh[ne] = (uint32_t)std::max(0, all_meta[(size_t)ne * 2 + 1]) & 0x7fffffffu;
          set_new_own(ne, r);
        }
      }
    }
  }

  if (total_hubs > 0) {
    std::vector<int> hub_meta((size_t)total_hubs * 3);
    if (rank == 0) {
      int k = 0;
      for (int oe : glob_hub_list) {
        if (oe < 0 || oe >= g.nnets || hub_old_to_new[oe] < 0) continue;
        hub_meta[(size_t)k * 3] = g.net_wt(oe);
        hub_meta[(size_t)k * 3 + 1] = g.net_sz(oe);
        hub_meta[(size_t)k * 3 + 2] = g.net_own(oe);
        k++;
      }
    }
    if (nr > 1) MPI_Bcast(hub_meta.data(), total_hubs * 3, MPI_INT, 0, g.comm);
    for (int k = 0; k < total_hubs; ++k) {
      int ne = total_owned + k;
      new_w[ne] = hub_meta[(size_t)k * 3];
      new_sz_sh[ne] = ((uint32_t)std::max(0, hub_meta[(size_t)k * 3 + 1]) & 0x7fffffffu) | 0x80000000u;
      set_new_own(ne, hub_meta[(size_t)k * 3 + 2]);
    }
  }

  std::vector<int> nh_ids;
  std::vector<std::vector<int>> nh_pins;
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int oe = g.hub_ids[i];
    if (oe < 0 || oe >= g.nnets) continue;
    int ne = hub_old_to_new[oe];
    if (ne < 0) continue;
    nh_ids.push_back(ne);
    nh_pins.push_back(std::move(g.hub_pins[i]));
  }
  g.hub_ids.swap(nh_ids);
  g.hub_pins.swap(nh_pins);

  g.nnets = nnets_new;
  g.unit_net_w = false;
  g.net_w.swap(new_w);
  g.net_size_sharded.swap(new_sz_sh);
  g.net_owner16.swap(new_own16);
  g.net_owner32.swap(new_own32);
  g.compress_net_w();

  rebuild_incidence_from_nets(g);
  g.g_ptr.clear();
  g.g0_flat.clear();
  g.g1_flat.clear();
  g.owned_sig0.assign(g.owned_ids.size(), 0);
  g.owned_sig1.assign(g.owned_ids.size(), 0);
  g.hub_sig0.assign(g.hub_ids.size(), 0);
  g.hub_sig1.assign(g.hub_ids.size(), 0);
}

namespace {

LocalNetSlotIndex build_local_net_slot_index(const DistGraph& g, int loc) {
  LocalNetSlotIndex idx;
  idx.net_ptr.assign((size_t)g.nnets + 1, 0);
  for (int li = 0; li < loc; ++li) {
    for (int e : g.inc_span(li)) {
      if (e >= 0 && e < g.nnets) idx.net_ptr[(size_t)e + 1]++;
    }
  }
  for (int e = 0; e < g.nnets; ++e) idx.net_ptr[(size_t)e + 1] += idx.net_ptr[(size_t)e];
  int64_t total_slots = idx.net_ptr.empty() ? 0 : idx.net_ptr.back();
  idx.slot_li.resize((size_t)total_slots);
  idx.slot_j.resize((size_t)total_slots);
  std::vector<int64_t> cursor(idx.net_ptr.begin(), idx.net_ptr.end() - 1);
  for (int li = 0; li < loc; ++li) {
    auto sp = g.inc_span(li);
    for (int j = 0; j < (int)sp.size(); ++j) {
      int e = sp[j];
      if (e < 0 || e >= g.nnets) continue;
      int64_t p = cursor[(size_t)e]++;
      idx.slot_li[(size_t)p] = li;
      idx.slot_j[(size_t)p] = j;
    }
  }
  return idx;
}

void apply_slot_net(DistGraph& g, const LocalNetSlotIndex& idx, int e, uint8_t n0, uint8_t n1) {
  int slot_id = e;
  if (slot_id < 0 || slot_id + 1 >= (int)idx.net_ptr.size()) return;
  for (int64_t p = idx.net_ptr[(size_t)slot_id]; p < idx.net_ptr[(size_t)slot_id + 1]; ++p) {
    int li = idx.slot_li[(size_t)p];
    int j = idx.slot_j[(size_t)p];
    if (!g.has_ghost_slot(li, j)) continue;
    size_t pos = (size_t)g.g_ptr[li] + (size_t)j;
    g.g0_flat[pos] = n0;
    g.g1_flat[pos] = n1;
  }
}

void collect_unique_hub_ids(const DistGraph& g, std::vector<int>& uniq_hubs) {
  int any_hub = g.hub_ids.empty() ? 0 : 1;
  MPI_Allreduce(MPI_IN_PLACE, &any_hub, 1, MPI_INT, MPI_MAX, g.comm);
  uniq_hubs.clear();
  if (!any_hub || g.nnets <= 0) return;
  allgatherv_ints_comm(g.comm, g.hub_ids, uniq_hubs);
  std::sort(uniq_hubs.begin(), uniq_hubs.end());
  uniq_hubs.erase(std::unique(uniq_hubs.begin(), uniq_hubs.end()), uniq_hubs.end());
}

void reduce_sharded_hub_counts(DistGraph& g, std::vector<int>& uniq_hubs,
                               std::vector<int>& sum0, std::vector<int>& sum1) {
  collect_unique_hub_ids(g, uniq_hubs);
  const int nh = (int)g.hub_ids.size();
  g.hub_sig0.assign((size_t)nh, 0);
  g.hub_sig1.assign((size_t)nh, 0);
  const int S = (int)uniq_hubs.size();
  sum0.assign((size_t)S, 0);
  sum1.assign((size_t)S, 0);
  if (S == 0) return;

  std::vector<int> local_cnt((size_t)2 * S, 0), sum_cnt((size_t)2 * S, 0);
  for (int i = 0; i < nh; ++i) {
    int e = g.hub_ids[i];
    auto it = std::lower_bound(uniq_hubs.begin(), uniq_hubs.end(), e);
    if (it == uniq_hubs.end() || *it != e) continue;
    int si = (int)(it - uniq_hubs.begin());
    for (int v : g.hub_pins[i]) {
      if (v < 0 || v >= (int)g.part.size()) continue;
      if (g.part[v] == 0) local_cnt[(size_t)2 * si]++;
      else local_cnt[(size_t)2 * si + 1]++;
    }
  }
  MPI_Allreduce(local_cnt.data(), sum_cnt.data(), 2 * S, MPI_INT, MPI_SUM, g.comm);
  for (int si = 0; si < S; ++si) {
    sum0[si] = sum_cnt[(size_t)2 * si];
    sum1[si] = sum_cnt[(size_t)2 * si + 1];
  }
  for (int i = 0; i < nh; ++i) {
    int e = g.hub_ids[i];
    auto it = std::lower_bound(uniq_hubs.begin(), uniq_hubs.end(), e);
    if (it == uniq_hubs.end() || *it != e) continue;
    int si = (int)(it - uniq_hubs.begin());
    g.hub_sig0[i] = sum0[si];
    g.hub_sig1[i] = sum1[si];
  }
}

void pack_owned_ghost_updates(DistGraph& g, int cap, bool slack_filter,
                              std::vector<std::vector<int>>& ship) {
  auto sat = [&](int c) { return (uint8_t)std::min(cap, std::max(0, c)); };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    auto op = g.owned_span(i);
    int s0 = 0, s1 = 0;
    for (int v : op) {
      if (v < 0 || v >= (int)g.part.size()) continue;
      if (g.part[v] == 0) s0++;
      else s1++;
    }
    uint8_t n0 = sat(s0), n1 = sat(s1);
    uint8_t o0 = sat(g.owned_sig0[i]), o1 = sat(g.owned_sig1[i]);
    bool cross = (o0 != n0) || (o1 != n1) ||
                 (g.owned_sig0[i] == 0 && g.owned_sig1[i] == 0 && (s0 + s1) > 0);
    bool exact_changed = g.owned_sig0[i] != s0 || g.owned_sig1[i] != s1;
    g.owned_sig0[i] = s0;
    g.owned_sig1[i] = s1;
    if (slack_filter ? !cross : !exact_changed && !cross) continue;

    std::vector<char> seen(g.nranks, 0);
    for (int v : op) {
      int d = block_owner(g, v);
      if (d < 0 || d >= g.nranks || seen[d]) continue;
      seen[d] = 1;
      ship[d].push_back(e);
      ship[d].push_back(n0);
      ship[d].push_back(n1);
      g.ghost_msgs++;
    }
  }
}

}  // namespace

void refresh_ghosts(DistGraph& g, int bins, bool slack_filter) {
  int cap = std::max(2, bins);
  int loc = g.v0.empty() ? 0 : g.v0[g.rank + 1] - g.v0[g.rank];
  if (g.inc_verts() != loc) {
    g.inc_ptr.assign((size_t)loc + 1, 0);
    g.inc_data.clear();
  }
  bool need_ghost_alloc = ((int)g.g_ptr.size() != loc + 1);
  if (!need_ghost_alloc) {
    for (int i = 0; i < loc; ++i) {
      if ((g.g_ptr[i + 1] - g.g_ptr[i]) != (int)g.inc_span(i).size()) {
        need_ghost_alloc = true;
        break;
      }
    }
  }
  if (need_ghost_alloc || (int64_t)g.g0_flat.size() != (g.g_ptr.empty() ? 0 : g.g_ptr.back())) {
    g.g_ptr.assign((size_t)loc + 1, 0);
    for (int i = 0; i < loc; ++i) g.g_ptr[i + 1] = g.g_ptr[i] + (int64_t)g.inc_span(i).size();
    g.g0_flat.assign((size_t)g.g_ptr[loc], 255);
    g.g1_flat.assign((size_t)g.g_ptr[loc], 255);
  }
  if (g.owned_sig0.size() != g.owned_ids.size()) {
    g.owned_sig0.assign(g.owned_ids.size(), 0);
    g.owned_sig1.assign(g.owned_ids.size(), 0);
  }
  auto sat = [&](int c) { return (uint8_t)std::min(cap, std::max(0, c)); };

  if (!g.slot_idx) {
    g.slot_idx = std::make_shared<LocalNetSlotIndex>(build_local_net_slot_index(g, loc));
  }
  const LocalNetSlotIndex& idx = *g.slot_idx;
  std::vector<int> uniq_hubs, sum0, sum1;
  reduce_sharded_hub_counts(g, uniq_hubs, sum0, sum1);

  std::vector<std::vector<int>> ship(g.nranks);
  pack_owned_ghost_updates(g, cap, slack_filter, ship);

  // Sharded crossings: every rank already has the summed counts. Compare against first slot.
  const int nh = (int)g.hub_ids.size();
  for (int i = 0; i < nh; ++i) {
    int e = g.hub_ids[i];
    int slot_id = e;
    if (slot_id < 0 || slot_id + 1 >= (int)idx.net_ptr.size()) continue;
    uint8_t n0 = sat(g.hub_sig0[i]), n1 = sat(g.hub_sig1[i]);
    uint8_t o0 = 255, o1 = 255;
    bool have = false;
    if (idx.net_ptr[(size_t)slot_id] < idx.net_ptr[(size_t)slot_id + 1]) {
      int li = idx.slot_li[(size_t)idx.net_ptr[(size_t)slot_id]];
      int j = idx.slot_j[(size_t)idx.net_ptr[(size_t)slot_id]];
      if (g.has_ghost_slot(li, j) && g.ghost0(li, j) != 255) {
        o0 = g.ghost0(li, j);
        o1 = g.ghost1(li, j);
        have = true;
      }
    }
    bool cross = !have || o0 != n0 || o1 != n1;
    if (slack_filter && !cross) continue;
    if (!g.hub_pins[i].empty()) g.ghost_msgs++;
  }

  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  for (int r = 0; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 2 < buf.size(); i += 3)
      apply_slot_net(g, idx, buf[i], (uint8_t)buf[i + 1], (uint8_t)buf[i + 2]);
  }
  for (int i = 0; i < nh; ++i) {
    int e = g.hub_ids[i];
    if (e >= 0 && e < g.nnets)
      apply_slot_net(g, idx, e, sat(g.hub_sig0[i]), sat(g.hub_sig1[i]));
  }
}

namespace {

int64_t eval_cut_metric(const DistGraph& g, int k, bool soed, int label_div = 1) {
  int64_t local = 0;
  int eff_k = std::max(2, (k + label_div - 1) / std::max(1, label_div));
  std::vector<char> hit(eff_k > 64 ? eff_k : 0, 0);
  std::vector<int> touched;
  if (eff_k > 64) touched.reserve(64);
  auto cost = [&](int e, IntSpan pins, int sig0_e, int sig1_e, bool has_sig) {
    if (e < 0 || g.net_sz(e) <= 1) return;
    int parts = 0;
    if (k == 2 && label_div == 1 && has_sig && (sig0_e + sig1_e) == g.net_sz(e)) {
      if (sig0_e > 0) parts++;
      if (sig1_e > 0) parts++;
    } else if (eff_k <= 64) {
      uint64_t mask = 0;
      const int div = std::max(1, label_div);
      for (int v : pins) {
        if (v < 0 || v >= (int)g.part.size()) continue;
        int p = g.part[v] / div;
        if (p >= 0 && p < eff_k) mask |= (1ULL << p);
      }
      parts = __builtin_popcountll(mask);
    } else {
      const int div = std::max(1, label_div);
      for (int v : pins) {
        if (v < 0 || v >= (int)g.part.size()) continue;
        int p = g.part[v] / div;
        if (p < 0 || p >= eff_k || hit[p]) continue;
        hit[p] = 1;
        touched.push_back(p);
      }
      parts = (int)touched.size();
      for (int p : touched) hit[p] = 0;
      touched.clear();
    }
    int w = g.net_wt(e);
    if (parts > 1) local += (int64_t)(soed ? parts : (parts - 1)) * w;
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    bool has = i < (int)g.owned_sig0.size();
    cost(g.owned_ids[i], g.owned_span(i), has ? g.owned_sig0[i] : 0, has ? g.owned_sig1[i] : 0, has);
  }
  if (k == 2 && label_div == 1) {
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      if (g.net_own(e) != g.rank) continue;
      int s0 = i < (int)g.hub_sig0.size() ? g.hub_sig0[i] : 0;
      int s1 = i < (int)g.hub_sig1.size() ? g.hub_sig1[i] : 0;
      int parts = (s0 > 0) + (s1 > 0);
      int w = g.net_wt(e);
      if (parts > 1) local += (int64_t)(soed ? parts : (parts - 1)) * w;
    }
  } else {
    std::vector<int> uniq_hubs;
    collect_unique_hub_ids(g, uniq_hubs);
    const int S = (int)uniq_hubs.size();
    if (S > 0) {
      int words = (eff_k + 63) / 64;
      std::vector<unsigned long long> local_mask((size_t)S * words, 0ULL),
          all_mask((size_t)S * words, 0ULL);
      for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
        int e = g.hub_ids[i];
        auto it = std::lower_bound(uniq_hubs.begin(), uniq_hubs.end(), e);
        if (it == uniq_hubs.end() || *it != e) continue;
        int si = (int)(it - uniq_hubs.begin());
        for (int v : g.hub_pins[i]) {
          if (v < 0 || v >= (int)g.part.size()) continue;
          int p = g.part[v] / std::max(1, label_div);
          if (p >= 0 && p < eff_k) {
            local_mask[(size_t)si * words + (p >> 6)] |= (1ULL << (p & 63));
          }
        }
      }
      MPI_Allreduce(local_mask.data(), all_mask.data(), (int)((int64_t)S * words),
                    MPI_UNSIGNED_LONG_LONG, MPI_BOR, g.comm);
      for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
        int e = g.hub_ids[i];
        if (g.net_own(e) != g.rank) continue;
        auto it = std::lower_bound(uniq_hubs.begin(), uniq_hubs.end(), e);
        if (it == uniq_hubs.end() || *it != e) continue;
        int si = (int)(it - uniq_hubs.begin());
        int parts = 0;
        for (int w = 0; w < words; ++w) {
          parts += __builtin_popcountll(all_mask[(size_t)si * words + w]);
        }
        if (parts > 1) local += (int64_t)(soed ? parts : (parts - 1)) * g.net_wt(e);
      }
    }
  }
  long long loc = (long long)local, cut = 0;
  MPI_Allreduce(&loc, &cut, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
  return (int64_t)cut;
}

}  // namespace

int64_t distributed_connectivity(const DistGraph& g, int k) {
  return eval_cut_metric(g, k, false, 1);
}

void part_weight_vec(const DistGraph& g, std::vector<int64_t>& w, int k) {
  w.assign(std::max(2, k), 0);
  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1] && v < g.n; ++v) {
    int p = (v < (int)g.part.size()) ? g.part[v] : 0;
    if (p < 0 || p >= (int)w.size()) p = 0;
    w[p] += g.vw[v];
  }
  std::vector<long long> lw(w.size()), gw(w.size());
  for (size_t i = 0; i < w.size(); ++i) lw[i] = (long long)w[i];
  MPI_Allreduce(lw.data(), gw.data(), (int)w.size(), MPI_LONG_LONG, MPI_SUM, g.comm);
  for (size_t i = 0; i < w.size(); ++i) w[i] = (int64_t)gw[i];
}

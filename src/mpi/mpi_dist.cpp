#include "mpi/mpi_dist.hpp"

#include "mpi/mpi_cuda_kernels.hpp"

#include "io/csr.hpp"
#include "io/generators.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <unistd.h>
#ifdef __linux__
#include <malloc.h>
#endif
#if defined(__has_include)
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif

TopoComms::~TopoComms() {
  int fin = 0;
  MPI_Finalized(&fin);
  if (fin) return;
  if (nccl_key) {
    dist_cuda_nccl_destroy(nccl_key);
    nccl_key = 0;
  }
  if (bridge_comm != MPI_COMM_NULL) MPI_Comm_free(&bridge_comm);
  if (node_comm != MPI_COMM_NULL) MPI_Comm_free(&node_comm);
}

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

namespace {

int64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return (int64_t)(x ^ (x >> 31));
}

}  // namespace

void trim_host_heap() {
#ifdef __linux__
  malloc_trim(0);
#endif
}

void enable_dist_net_meta(DistGraph& g) {
  g.dist_net_meta = true;
  g.compress_net_w();
  if (g.net_dir.active || g.nranks <= 1 || g.nnets <= 0) return;
  const int rank = g.rank;
  const int nr = g.nranks;
  const int m = g.nnets;
  DistNetDir dir;
  dir.active = true;
  dir.unit_w = g.unit_net_w;
  dir.nnets = m;
  dir.rank = rank;
  dir.nranks = nr;
  size_t h_cnt = (m > rank) ? (size_t)((m - rank + nr - 1) / nr) : 0;
  dir.home_sz_sh.resize(h_cnt);
  if (nr <= 65535) dir.home_own16.resize(h_cnt);
  else dir.home_own32.resize(h_cnt);
  if (!dir.unit_w) dir.home_w.resize(h_cnt);
  for (size_t hi = 0; hi < h_cnt; ++hi) {
    int e = rank + (int)hi * nr;
    dir.home_sz_sh[hi] = g.net_size_sharded[(size_t)e];
    if (!dir.home_own16.empty()) dir.home_own16[hi] = g.net_owner16[(size_t)e];
    else dir.home_own32[hi] = g.net_owner32[(size_t)e];
    if (!dir.unit_w) dir.home_w[hi] = g.net_w[(size_t)e];
  }
  std::vector<int> touched;
  touched.reserve(g.owned_ids.size() + g.hub_ids.size() + g.inc_data.size());
  auto push_non_home = [&](int e) {
    if (e >= 0 && e < m && (e % nr) != rank) touched.push_back(e);
  };
  for (int e : g.owned_ids) push_non_home(e);
  for (int e : g.hub_ids) push_non_home(e);
  for (int e : g.inc_data) push_non_home(e);
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

  uint32_t cap = (uint32_t)std::max<size_t>(16ULL, (touched.size() * 10ULL) / 7ULL + 8ULL);
  dir.cap = cap;
  dir.c_key.assign((size_t)cap, -1);
  dir.c_sz_sh.assign((size_t)cap, 0u);
  if (nr <= 65535) dir.c_own16.assign((size_t)cap, 0u);
  else dir.c_own32.assign((size_t)cap, 0);
  if (!dir.unit_w) dir.c_w.assign((size_t)cap, 1);

  for (int e : touched) {
    uint32_t idx = (uint32_t)(((uint64_t)DistNetDir::mix32((uint32_t)e) * (uint64_t)cap) >> 32);
    while (dir.c_key[(size_t)idx] >= 0) {
      if (++idx == cap) idx = 0;
    }
    dir.c_key[(size_t)idx] = e;
    dir.c_sz_sh[(size_t)idx] = g.net_size_sharded[(size_t)e];
    if (!dir.c_own16.empty()) dir.c_own16[(size_t)idx] = g.net_owner16[(size_t)e];
    else dir.c_own32[(size_t)idx] = g.net_owner32[(size_t)e];
    if (!dir.unit_w) dir.c_w[(size_t)idx] = g.net_w[(size_t)e];
  }
  std::vector<int>().swap(touched);
  g.net_dir = std::move(dir);
  std::vector<uint32_t>().swap(g.net_size_sharded);
  std::vector<uint16_t>().swap(g.net_owner16);
  std::vector<int>().swap(g.net_owner32);
  std::vector<int>().swap(g.net_w);
  trim_host_heap();
}

static void rebuild_dist_net_dir_cache(DistGraph& g) {
  if (!g.net_dir.active || g.nranks <= 1 || g.nnets <= 0) return;
  auto& dir = g.net_dir;
  const int rank = g.rank;
  const int nr = g.nranks;
  const int m = g.nnets;
  std::vector<int> touched;
  touched.reserve(g.owned_ids.size() + g.hub_ids.size() + g.inc_data.size());
  auto push_non_home = [&](int e) {
    if (e >= 0 && e < m && (e % nr) != rank) touched.push_back(e);
  };
  for (int e : g.owned_ids) push_non_home(e);
  for (int e : g.hub_ids) push_non_home(e);
  for (int e : g.inc_data) push_non_home(e);
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

  std::vector<std::vector<int>> req(nr);
  for (int e : touched) req[e % nr].push_back(e);
  std::vector<std::vector<int>> rreq;
  alltoallv_ints(g, req, rreq);
  std::vector<std::vector<int>>().swap(req);

  std::vector<std::vector<int>> resp(nr);
  for (int src = 0; src < nr; ++src) {
    const auto& q = rreq[src];
    auto& out = resp[src];
    out.reserve(q.size() * 4);
    for (int e : q) {
      if (e < 0 || e >= m || (e % nr) != rank) continue;
      size_t hi = (size_t)(e / nr);
      out.push_back(e);
      out.push_back((int)dir.home_sz_sh[hi]);
      out.push_back(!dir.home_own16.empty() ? (int)dir.home_own16[hi] : dir.home_own32[hi]);
      out.push_back(dir.unit_w ? 1 : dir.home_w[hi]);
    }
  }
  std::vector<std::vector<int>>().swap(rreq);
  std::vector<std::vector<int>> rresp;
  alltoallv_ints(g, resp, rresp);
  std::vector<std::vector<int>>().swap(resp);

  uint32_t cap = (uint32_t)std::max<size_t>(16ULL, (touched.size() * 10ULL) / 7ULL + 8ULL);
  std::vector<int>().swap(touched);
  dir.cap = cap;
  dir.c_key.assign((size_t)cap, -1);
  dir.c_sz_sh.assign((size_t)cap, 0u);
  if (nr <= 65535) dir.c_own16.assign((size_t)cap, 0u);
  else dir.c_own32.assign((size_t)cap, 0);
  if (!dir.unit_w) dir.c_w.assign((size_t)cap, 1);

  for (int src = 0; src < nr; ++src) {
    const auto& buf = rresp[src];
    for (size_t i = 0; i + 3 < buf.size(); i += 4) {
      int e = buf[i];
      uint32_t idx = (uint32_t)(((uint64_t)DistNetDir::mix32((uint32_t)e) * (uint64_t)cap) >> 32);
      while (dir.c_key[(size_t)idx] >= 0 && dir.c_key[(size_t)idx] != e) {
        if (++idx == cap) idx = 0;
      }
      dir.c_key[(size_t)idx] = e;
      dir.c_sz_sh[(size_t)idx] = (uint32_t)buf[i + 1];
      if (!dir.c_own16.empty()) dir.c_own16[(size_t)idx] = (uint16_t)std::max(0, buf[i + 2]);
      else dir.c_own32[(size_t)idx] = buf[i + 2];
      if (!dir.unit_w) dir.c_w[(size_t)idx] = buf[i + 3];
    }
  }
}

void rebuild_local_net_meta(DistGraph& g) {
  g.slot_idx.reset();
  if (!g.local_net_ids || g.nnets <= 0) {
    g.loc_meta.clear();
    return;
  }
  const int m = g.nnets;
  const int nr = std::max(1, g.nranks);
  const bool unit_w = g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w;

  // Deduplicate touched non-owned nets (hub_ids union inc_data) via O(|pins_loc|) sort+unique.
  std::vector<int> touched;
  touched.reserve(g.hub_ids.size() + g.inc_data.size());
  for (int e : g.hub_ids) {
    if (e >= 0 && e < m) touched.push_back(e);
  }
  for (int e : g.inc_data) {
    if (e >= 0 && e < m) touched.push_back(e);
  }
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

  LocalNetMeta meta;
  meta.active = true;
  meta.unit_w = unit_w;
  meta.n_owned = (int)g.owned_ids.size();

  const size_t cap_est = (size_t)meta.n_owned + touched.size() + 8ULL;
  uint32_t cap = (uint32_t)std::max<size_t>(16ULL, (cap_est * 10ULL) / 7ULL + 8ULL);
  meta.cap = cap;
  meta.map_key.assign((size_t)cap, -1);
  meta.map_val.assign((size_t)cap, -1);
  auto insert_map = [&](int gid, int le) {
    uint32_t idx = (uint32_t)(((uint64_t)DistNetDir::mix32((uint32_t)gid) * (uint64_t)cap) >> 32);
    while (meta.map_key[(size_t)idx] >= 0) {
      if (meta.map_key[(size_t)idx] == gid) return;
      if (++idx == cap) idx = 0;
    }
    meta.map_key[(size_t)idx] = gid;
    meta.map_val[(size_t)idx] = le;
  };

  std::vector<int> rem_small;
  std::vector<int> loc_hubs;
  rem_small.reserve(touched.size());
  loc_hubs.reserve(g.hub_ids.size());

  meta.loc_gid.reserve((size_t)meta.n_owned + touched.size());
  for (int i = 0; i < meta.n_owned; ++i) {
    int e = g.owned_ids[(size_t)i];
    meta.loc_gid.push_back(e);
    if (e >= 0 && e < m) insert_map(e, i);
  }
  for (int e : touched) {
    if (meta.find_loc(e) >= 0) continue;
    if (g.is_sharded(e)) loc_hubs.push_back(e);
    else rem_small.push_back(e);
  }
  std::vector<int>().swap(touched);

  meta.n_rem_small = (int)rem_small.size();
  int base_rem = meta.n_owned;
  for (int i = 0; i < meta.n_rem_small; ++i) {
    int e = rem_small[(size_t)i];
    meta.loc_gid.push_back(e);
    insert_map(e, base_rem + i);
  }
  std::vector<int>().swap(rem_small);

  int base_hub = (int)meta.loc_gid.size();
  for (int i = 0; i < (int)loc_hubs.size(); ++i) {
    int e = loc_hubs[(size_t)i];
    meta.loc_gid.push_back(e);
    insert_map(e, base_hub + i);
  }
  std::vector<int>().swap(loc_hubs);

  const int n_loc = (int)meta.loc_gid.size();
  meta.n_loc = n_loc;
  meta.loc_sz_sh.resize((size_t)n_loc);
  if (nr <= 65535) meta.loc_own16.resize((size_t)n_loc);
  else meta.loc_own32.resize((size_t)n_loc);
  if (!unit_w) meta.loc_wt.resize((size_t)n_loc);

  for (int le = 0; le < n_loc; ++le) {
    int e = meta.loc_gid[(size_t)le];
    uint32_t sz = (uint32_t)std::max(0, g.net_sz(e)) & 0x7fffffffu;
    if (g.is_sharded(e)) sz |= 0x80000000u;
    meta.loc_sz_sh[(size_t)le] = sz;
    int own = g.net_own(e);
    if (!meta.loc_own16.empty()) meta.loc_own16[(size_t)le] = (uint16_t)std::max(0, own);
    else meta.loc_own32[(size_t)le] = own;
    if (!unit_w) meta.loc_wt[(size_t)le] = g.net_wt(e);
  }

  meta.hub_loc.resize(g.hub_ids.size());
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    meta.hub_loc[i] = meta.find_loc(g.hub_ids[i]);
  }
  meta.inc_loc.resize(g.inc_data.size());
  for (size_t p = 0; p < g.inc_data.size(); ++p) {
    meta.inc_loc[p] = meta.find_loc(g.inc_data[p]);
  }
  g.loc_meta = std::move(meta);
}

void enable_local_net_ids(DistGraph& g) {
  g.local_net_ids = true;
  rebuild_local_net_meta(g);
}

int detect_local_node_size(MPI_Comm comm) {
  MPI_Comm c = (comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : comm;
  int nr = 1;
  MPI_Comm_size(c, &nr);
  if (nr <= 1) return 1;
  MPI_Comm shared = MPI_COMM_NULL;
  MPI_Comm_split_type(c, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared);
  int lsz = 1;
  if (shared != MPI_COMM_NULL) {
    MPI_Comm_size(shared, &lsz);
    MPI_Comm_free(&shared);
  }
  int min_lsz = lsz;
  MPI_Allreduce(&lsz, &min_lsz, 1, MPI_INT, MPI_MIN, c);
  return std::max(1, min_lsz);
}

bool dist_mpi_cuda_aware() {
  if (const char* env = std::getenv("DIST_PATOH_CUDA_MPI")) {
    if (std::strcmp(env, "0") == 0) return false;
    if (std::strcmp(env, "1") == 0) return true;
  }
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
  return MPIX_Query_cuda_support() == 1;
#else
  return false;
#endif
}

bool resolve_cuda_mpi_mode(MPI_Comm comm, int cuda_mpi_opt, bool require_cuda) {
  MPI_Comm c = (comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : comm;
  int nr = 1;
  MPI_Comm_size(c, &nr);
  int local_ok = 0;
  if (require_cuda && dist_cuda_available() && cuda_mpi_opt != 0) {
    if (cuda_mpi_opt > 0) {
      local_ok = 1;
    } else {
      // Auto-gate: require full intra-node NVLink/P2P crossbar + CUDA-aware MPI.
      local_ok = (dist_cuda_p2p_nvlink_available() && dist_mpi_cuda_aware()) ? 1 : 0;
    }
  }
  int global_ok = local_ok;
  if (nr > 1) MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, c);
  return global_ok != 0;
}

bool resolve_gpu_persist_mode(MPI_Comm comm, int gpu_persist_opt, bool require_cuda) {
  MPI_Comm c = (comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : comm;
  int nr = 1;
  MPI_Comm_size(c, &nr);
  int local_ok = 0;
  if (require_cuda && dist_cuda_available() && gpu_persist_opt != 0) {
    if (gpu_persist_opt > 0) local_ok = 1;
    else local_ok = dist_cuda_p2p_nvlink_available() ? 1 : 0;
  }
  int global_ok = local_ok;
  if (nr > 1) MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, c);
  return global_ok != 0;
}

void collect_global_sharded_hubs(const DistGraph& g, std::vector<int>& shard_nets,
                                 std::vector<int>& net_to_sh) {
  shard_nets.clear();
  net_to_sh.assign((size_t)std::max(0, g.nnets), -1);
  if (g.nnets <= 0) return;
  if (!g.net_dir.active) {
    for (int e = 0; e < g.nnets; ++e) {
      if (g.is_sharded(e)) {
        net_to_sh[(size_t)e] = (int)shard_nets.size();
        shard_nets.push_back(e);
      }
    }
    return;
  }
  std::vector<int> loc;
  int nr = std::max(1, g.nranks);
  for (int e = g.rank; e < g.nnets; e += nr) {
    if (g.net_dir.sharded(e)) loc.push_back(e);
  }
  allgatherv_ints_comm(g.comm, loc, shard_nets);
  std::sort(shard_nets.begin(), shard_nets.end());
  for (int si = 0; si < (int)shard_nets.size(); ++si) net_to_sh[(size_t)shard_nets[(size_t)si]] = si;
}

int block_owner(const DistGraph& g, int v) {
  if (v < 0 || g.v0.empty()) return 0;
  int r = (int)(std::upper_bound(g.v0.begin(), g.v0.end(), v) - g.v0.begin()) - 1;
  if (r < 0) r = 0;
  if (r >= g.nranks) r = g.nranks - 1;
  return r;
}

int64_t pin_bytes(const DistGraph& g) {
  int64_t b = 0;
  b += (int64_t)g.owned_data.size() * 4 + (int64_t)g.owned_ptr.size() * 8;
  for (auto& p : g.hub_pins) b += (int64_t)p.size() * 4;
  b += (int64_t)g.inc_data.size() * 4 + (int64_t)g.inc_ptr.size() * 8;
  b += (int64_t)g.vw.size() * 4;
  b += g.net_dir.active
           ? g.net_dir.bytes()
           : ((int64_t)g.net_size_sharded.size() * 4 + (int64_t)g.net_owner16.size() * 2 +
              (int64_t)g.net_owner32.size() * 4 + (int64_t)g.net_w.size() * 4);
  if (g.loc_meta.active) b += g.loc_meta.bytes();
  return b;
}

int64_t device_level_bytes(const DistGraph& g) {
  int64_t b = 0;
  b += (int64_t)g.owned_data.size() * 4 + (int64_t)g.owned_ptr.size() * 8;
  for (auto& p : g.hub_pins) b += (int64_t)p.size() * 4;
  b += (int64_t)g.inc_data.size() * 4 + (int64_t)g.inc_ptr.size() * 8;
  int loc = (!g.v0.empty() && g.rank + 1 < (int)g.v0.size()) ? (g.v0[g.rank + 1] - g.v0[g.rank]) : 0;
  b += (int64_t)std::max(0, loc) * 16;  // local vw, part, inc_ptr, deg
  b += (int64_t)g.g0_flat.size() * 2 + (int64_t)g.g_ptr.size() * 4;
  b += (int64_t)g.owned_ids.size() * 24 + (int64_t)g.hub_ids.size() * 24;
  return b;
}

int64_t current_vmhwm_bytes() {
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  int64_t kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, "VmHWM:", 6) == 0) {
      long long v = 0;
      if (std::sscanf(line + 6, "%lld", &v) == 1) kb = (int64_t)v;
      break;
    }
  }
  std::fclose(f);
  return kb * 1024;
}

void print_dist_mem_audit(const DistGraph& g, const char* tag) {
  int64_t v_meta = ((int64_t)g.vw.size() + (int64_t)g.comm_id.size() + (int64_t)g.part.size()) * 4;
  int64_t e_meta = g.net_dir.active
                       ? g.net_dir.bytes()
                       : ((int64_t)g.net_w.size() * 4 + (int64_t)g.net_size_sharded.size() * 4 +
                          (int64_t)g.net_owner16.size() * 2 + (int64_t)g.net_owner32.size() * 4);
  int64_t sig_b = ((int64_t)g.owned_sig0.size() + (int64_t)g.owned_sig1.size() +
                   (int64_t)g.hub_sig0.size() + (int64_t)g.hub_sig1.size()) * 4;
  int64_t pins_pay = (int64_t)g.owned_data.capacity() * 4 + (int64_t)g.owned_ptr.capacity() * 8;
  for (const auto& p : g.hub_pins) pins_pay += (int64_t)p.capacity() * 4;
  int64_t pins_ovh = (int64_t)g.hub_pins.size() * 40;
  int64_t inc_pay = (int64_t)g.inc_data.capacity() * 4 + (int64_t)g.inc_ptr.capacity() * 8;
  int64_t inc_ovh = 0;
  int64_t ghost_b = (int64_t)g.g_ptr.size() * 4 + (int64_t)g.g0_flat.size() + (int64_t)g.g1_flat.size();
  int64_t touched_cnt = 0;
  if (g.nnets > 0) {
    std::vector<uint8_t> mark((size_t)g.nnets, 0);
    for (int e : g.owned_ids)
      if (e >= 0 && e < g.nnets) mark[(size_t)e] = 1;
    for (int e : g.hub_ids)
      if (e >= 0 && e < g.nnets) mark[(size_t)e] = 1;
    for (int e : g.inc_data)
      if (e >= 0 && e < g.nnets) mark[(size_t)e] = 1;
    for (uint8_t m : mark)
      if (m) touched_cnt++;
  }
  int64_t hwm = current_vmhwm_bytes();
  long long loc[9] = {v_meta, e_meta, sig_b, pins_pay + pins_ovh, inc_pay + inc_ovh, ghost_b, hwm,
                      pins_ovh + inc_ovh, touched_cnt};
  long long mx[9] = {};
  if (g.nranks > 1 && g.comm != MPI_COMM_NULL)
    MPI_Allreduce(loc, mx, 9, MPI_LONG_LONG, MPI_MAX, g.comm);
  else
    for (int i = 0; i < 9; ++i) mx[i] = loc[i];
  if (g.rank == 0) {
    double mb = 1024.0 * 1024.0;
    double touch_pct = g.nnets > 0 ? (100.0 * (double)mx[8] / (double)g.nnets) : 0.0;
    std::fprintf(stderr,
                 "[MEM_AUDIT] tag=%s n=%d nnets=%d ranks=%d max_MB(V=%.1f E=%.1f sig=%.1f "
                 "pins=%.1f inc=%.1f ghost=%.1f vec_ovh=%.1f HWM=%.1f) touch=%.1f%%\n",
                 tag ? tag : "-", g.n, g.nnets, g.nranks, mx[0] / mb, mx[1] / mb, mx[2] / mb,
                 mx[3] / mb, mx[4] / mb, mx[5] / mb, mx[7] / mb, mx[6] / mb, touch_pct);
  }
}

void note_peak(DistGraph& g) {
#ifdef DIST_BENCHMARK
  (void)g;
#else
  int64_t b = pin_bytes(g);
  if (b > g.peak_bytes) g.peak_bytes = b;
#endif
}

void init_topo_comms(DistGraph& g, int node_size, bool topo_agg, bool topo_dedup) {
  int ns = node_size <= 0 ? detect_local_node_size(g.comm) : node_size;
  g.node_size = std::max(1, ns);
  g.topo_agg = topo_agg || topo_dedup;
  g.topo_dedup = topo_dedup;
  if (g.nranks <= 1 || g.comm == MPI_COMM_NULL) return;
  if (g.topo && g.topo->parent == g.comm && g.topo->node_size == g.node_size) return;
  auto tc = std::make_shared<TopoComms>();
  tc->parent = g.comm;
  tc->node_size = g.node_size;
  tc->node_id = g.rank / g.node_size;
  tc->n_nodes = (g.nranks + g.node_size - 1) / g.node_size;
  int lrank_key = g.rank % g.node_size;
  MPI_Comm_split(g.comm, tc->node_id, lrank_key, &tc->node_comm);
  MPI_Comm_rank(tc->node_comm, &tc->local_rank);
  MPI_Comm_size(tc->node_comm, &tc->local_size);
  MPI_Comm_split(g.comm, tc->local_rank == 0 ? 0 : MPI_UNDEFINED, tc->node_id, &tc->bridge_comm);
  g.topo = std::move(tc);
}

namespace {

void encode_delta_varint(const std::vector<int>& src, std::vector<uint8_t>& out) {
  out.clear();
  uint32_t cnt = (uint32_t)src.size();
  for (int b = 0; b < 4; ++b) out.push_back((uint8_t)((cnt >> (b * 8)) & 0xffu));
  int64_t prev = 0;
  for (int v : src) {
    int64_t d = (int64_t)v - prev;
    prev = v;
    uint64_t zz = (uint64_t)((d << 1) ^ (d >> 63));
    while (zz >= 0x80u) {
      out.push_back((uint8_t)((zz & 0x7fu) | 0x80u));
      zz >>= 7;
    }
    out.push_back((uint8_t)zz);
  }
}

void decode_delta_varint(const uint8_t* ptr, size_t len, std::vector<int>& out) {
  out.clear();
  if (len < 4) return;
  uint32_t cnt = (uint32_t)ptr[0] | ((uint32_t)ptr[1] << 8) | ((uint32_t)ptr[2] << 16) |
                 ((uint32_t)ptr[3] << 24);
  out.reserve(cnt);
  size_t pos = 4;
  int64_t prev = 0;
  for (uint32_t i = 0; i < cnt && pos < len; ++i) {
    uint64_t zz = 0;
    int shift = 0;
    while (pos < len) {
      uint8_t b = ptr[pos++];
      zz |= (uint64_t)(b & 0x7fu) << shift;
      if (!(b & 0x80u)) break;
      shift += 7;
    }
    int64_t d = (int64_t)(zz >> 1) ^ -(int64_t)(zz & 1u);
    prev += d;
    out.push_back((int)prev);
  }
}

bool ensure_topo_nccl(const TopoComms& tc) {
  if (tc.nccl_state != 0) return tc.nccl_state > 0;
  if (!dist_cuda_nccl_available() || tc.local_size <= 1 || tc.node_comm == MPI_COMM_NULL) {
    tc.nccl_state = -1;
    return false;
  }
  uint8_t uid[128] = {};
  int ok = 1;
  if (tc.local_rank == 0) ok = dist_cuda_nccl_get_unique_id(uid) ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, tc.node_comm);
  if (!ok) {
    tc.nccl_state = -1;
    return false;
  }
  MPI_Bcast(uid, 128, MPI_BYTE, 0, tc.node_comm);
  static uint64_t next_nccl_key = 1;
  uint64_t key = next_nccl_key++;
  int loc_ok = dist_cuda_nccl_init_node(key, tc.local_rank, tc.local_size, uid) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &loc_ok, 1, MPI_INT, MPI_MIN, tc.node_comm);
  if (loc_ok) {
    tc.nccl_key = key;
    tc.nccl_state = 1;
    return true;
  }
  dist_cuda_nccl_destroy(key);
  tc.nccl_state = -1;
  return false;
}

void exchange_intra_node(DistGraph& g, const TopoComms& tc, int nr,
                         const std::vector<const std::vector<int>*>& local_send,
                         std::vector<std::vector<int>>& recv) {
  int ls = tc.local_size;
  int base = tc.node_id * std::max(1, g.node_size);
  std::vector<int> lsc(ls, 0), lrc(ls, 0);
  for (int lr = 0; lr < ls; ++lr) {
    int gr = base + lr;
    if (gr < nr && local_send[lr]) {
      lsc[lr] = (int)local_send[lr]->size();
      if (gr != g.rank && lsc[lr] > 0) {
        g.intra_node_ints += lsc[lr];
        g.intra_node_msgs++;
      }
    }
  }
  MPI_Alltoall(lsc.data(), 1, MPI_INT, lrc.data(), 1, MPI_INT, tc.node_comm);
  std::vector<int> lsd(ls), lrd(ls);
  int lst = 0, lrt = 0;
  for (int lr = 0; lr < ls; ++lr) {
    lsd[lr] = lst;
    lrd[lr] = lrt;
    lst += lsc[lr];
    lrt += lrc[lr];
  }
  std::vector<int> lsb(lst), lrb(lrt);
  for (int lr = 0; lr < ls; ++lr) {
    if (lsc[lr] > 0 && local_send[lr])
      std::copy(local_send[lr]->begin(), local_send[lr]->end(), lsb.begin() + lsd[lr]);
  }
  int use_dev = (g.cuda_mpi && ls > 1 && ((int64_t)lst + (int64_t)lrt >= 4096)) ? 1 : 0;
  if (g.cuda_mpi && ls > 1) {
    MPI_Allreduce(MPI_IN_PLACE, &use_dev, 1, MPI_INT, MPI_MAX, tc.node_comm);
  }
  bool done_dev = false;
  if (use_dev) {
    int *d_sb = nullptr, *d_rb = nullptr;
    int prep_ok = dist_cuda_stage_alltoallv_prep(lst, lsb.data(), lrt, &d_sb, &d_rb) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &prep_ok, 1, MPI_INT, MPI_MIN, tc.node_comm);
    if (prep_ok) {
      bool use_nccl = ensure_topo_nccl(tc);
      if (use_nccl &&
          dist_cuda_nccl_alltoallv(tc.nccl_key, tc.local_rank, ls, 0, lsc.data(), lsd.data(), d_sb,
                                   lrc.data(), lrd.data(), d_rb)) {
        done_dev = dist_cuda_stage_alltoallv_finish(lrt, lrb.data());
      } else {
        MPI_Alltoallv(d_sb, lsc.data(), lsd.data(), MPI_INT, d_rb, lrc.data(), lrd.data(), MPI_INT,
                      tc.node_comm);
        done_dev = dist_cuda_stage_alltoallv_finish(lrt, lrb.data());
      }
    }
  }
  if (!done_dev) {
    MPI_Alltoallv(lsb.data(), lsc.data(), lsd.data(), MPI_INT, lrb.data(), lrc.data(), lrd.data(),
                  MPI_INT, tc.node_comm);
  }
  for (int lr = 0; lr < ls; ++lr) {
    int gr = base + lr;
    if (gr < nr && lrc[lr] > 0)
      recv[gr].assign(lrb.begin() + lrd[lr], lrb.begin() + lrd[lr] + lrc[lr]);
  }
}

void gather_to_node_leader(DistGraph& g, const TopoComms& tc, const std::vector<int>& rem_pack,
                           std::vector<int>& gall) {
  int ls = tc.local_size;
  int rsz = (int)rem_pack.size();
  if (tc.local_rank != 0 && rsz > 0) {
    g.intra_node_ints += rsz;
    g.intra_node_msgs++;
  }
  std::vector<int> gcnts(tc.local_rank == 0 ? ls : 0);
  MPI_Gather(&rsz, 1, MPI_INT, gcnts.data(), 1, MPI_INT, 0, tc.node_comm);
  std::vector<int> gdisp(tc.local_rank == 0 ? ls : 0);
  int gtot = 0;
  if (tc.local_rank == 0) {
    for (int lr = 0; lr < ls; ++lr) {
      gdisp[lr] = gtot;
      gtot += gcnts[lr];
    }
  }
  gall.resize(gtot);
  MPI_Gatherv(rem_pack.data(), rsz, MPI_INT, gall.data(), gcnts.data(), gdisp.data(), MPI_INT, 0,
              tc.node_comm);
}

void bridge_exchange_varints(DistGraph& g, const TopoComms& tc,
                             const std::vector<std::vector<uint8_t>>& bsend,
                             std::vector<uint8_t>& brb, std::vector<int>& brc,
                             std::vector<int>& brd) {
  int nn = tc.n_nodes;
  std::vector<int> bsc(nn);
  brc.assign(nn, 0);
  for (int dn = 0; dn < nn; ++dn) {
    bsc[dn] = (int)bsend[dn].size();
    if (dn != tc.node_id && bsc[dn] > 0) {
      g.inter_node_bytes += bsc[dn];
      g.inter_node_ints += (bsc[dn] + 3) / 4;
      g.inter_node_msgs++;
    }
  }
  MPI_Alltoall(bsc.data(), 1, MPI_INT, brc.data(), 1, MPI_INT, tc.bridge_comm);
  std::vector<int> bsd(nn);
  brd.assign(nn, 0);
  int bst = 0, brt = 0;
  for (int dn = 0; dn < nn; ++dn) {
    bsd[dn] = bst;
    brd[dn] = brt;
    bst += bsc[dn];
    brt += brc[dn];
  }
  std::vector<uint8_t> bsb(bst);
  brb.resize(brt);
  for (int dn = 0; dn < nn; ++dn)
    if (bsc[dn] > 0) std::copy(bsend[dn].begin(), bsend[dn].end(), bsb.begin() + bsd[dn]);
  MPI_Alltoallv(bsb.data(), bsc.data(), bsd.data(), MPI_BYTE, brb.data(), brc.data(), brd.data(),
                MPI_BYTE, tc.bridge_comm);
}

void scatter_from_node_leader(DistGraph& g, const TopoComms& tc, int nr,
                              const std::vector<std::vector<int>>& scatter_buf,
                              std::vector<std::vector<int>>& recv) {
  int ls = tc.local_size;
  std::vector<int> scnt(tc.local_rank == 0 ? ls : 0), sdisp(tc.local_rank == 0 ? ls : 0);
  int stot = 0;
  if (tc.local_rank == 0) {
    for (int lr = 0; lr < ls; ++lr) {
      scnt[lr] = (int)scatter_buf[lr].size();
      if (lr != 0 && scnt[lr] > 0) {
        g.intra_node_ints += scnt[lr];
        g.intra_node_msgs++;
      }
      sdisp[lr] = stot;
      stot += scnt[lr];
    }
  }
  std::vector<int> sall(stot);
  if (tc.local_rank == 0) {
    for (int lr = 0; lr < ls; ++lr)
      if (scnt[lr] > 0) std::copy(scatter_buf[lr].begin(), scatter_buf[lr].end(), sall.begin() + sdisp[lr]);
  }
  int rcnt = 0;
  MPI_Scatter(scnt.data(), 1, MPI_INT, &rcnt, 1, MPI_INT, 0, tc.node_comm);
  std::vector<int> rlocal(rcnt);
  MPI_Scatterv(sall.data(), scnt.data(), sdisp.data(), MPI_INT, rlocal.data(), rcnt, MPI_INT, 0,
               tc.node_comm);
  for (size_t i = 0; i + 1 < rlocal.size();) {
    int sr = rlocal[i];
    int len = rlocal[i + 1];
    i += 2;
    if (i + (size_t)len > rlocal.size()) break;
    if (sr >= 0 && sr < nr)
      recv[sr].insert(recv[sr].end(), rlocal.begin() + (ptrdiff_t)i,
                      rlocal.begin() + (ptrdiff_t)i + len);
    i += (size_t)len;
  }
}

void exchange_bridge_raw(DistGraph& g, const TopoComms& tc,
                         const std::vector<std::vector<int>>& nsend, std::vector<int>& nrb) {
  int nn = tc.n_nodes;
  std::vector<int> nsc(nn), nrc(nn);
  for (int dn = 0; dn < nn; ++dn) {
    nsc[dn] = (int)nsend[dn].size();
    if (dn != tc.node_id && nsc[dn] > 0) {
      g.inter_node_ints += nsc[dn];
      g.inter_node_bytes += (int64_t)nsc[dn] * 4;
      g.inter_node_msgs++;
    }
  }
  MPI_Alltoall(nsc.data(), 1, MPI_INT, nrc.data(), 1, MPI_INT, tc.bridge_comm);
  std::vector<int> nsd(nn), nrd(nn);
  int nst = 0, nrt = 0;
  for (int dn = 0; dn < nn; ++dn) {
    nsd[dn] = nst;
    nrd[dn] = nrt;
    nst += nsc[dn];
    nrt += nrc[dn];
  }
  std::vector<int> nsb(nst);
  nrb.resize(nrt);
  for (int dn = 0; dn < nn; ++dn)
    if (nsc[dn] > 0) std::copy(nsend[dn].begin(), nsend[dn].end(), nsb.begin() + nsd[dn]);
  MPI_Alltoallv(nsb.data(), nsc.data(), nsd.data(), MPI_INT, nrb.data(), nrc.data(), nrd.data(),
                MPI_INT, tc.bridge_comm);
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

// WS13: Persistent MPI_Win host window cached on communicator for O(nnz) MPI_Put count exchange.
struct RmaCountWin {
  MPI_Win win = MPI_WIN_NULL;
  int64_t* buf = nullptr;
  int nranks = 0;
};

int rma_win_attr_delete(MPI_Comm, int, void* attr_val, void*) {
  auto* st = static_cast<RmaCountWin*>(attr_val);
  if (st) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
      if (st->win != MPI_WIN_NULL) MPI_Win_free(&st->win);
      if (st->buf) MPI_Free_mem(st->buf);
    }
    delete st;
  }
  return MPI_SUCCESS;
}

int rma_win_keyval() {
  static int key = MPI_KEYVAL_INVALID;
  if (key == MPI_KEYVAL_INVALID) {
    MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, rma_win_attr_delete, &key, nullptr);
  }
  return key;
}

inline bool should_use_rma_a2a(const DistGraph& g, int nr) {
  if (nr <= 1) return false;
  if (g.rma_a2a == 0) return false;
  if (g.rma_a2a > 0) return true;
  return nr >= 32;
}

void rma_exchange_counts_i64(MPI_Comm comm, int rank, int nr, const int64_t* sc, int64_t* rc) {
  int key = rma_win_keyval();
  void* attr_ptr = nullptr;
  int flag = 0;
  MPI_Comm_get_attr(comm, key, &attr_ptr, &flag);
  auto* st = flag ? static_cast<RmaCountWin*>(attr_ptr) : nullptr;
  if (!st || st->nranks != nr) {
    st = new RmaCountWin();
    st->nranks = nr;
    MPI_Alloc_mem((MPI_Aint)nr * (MPI_Aint)sizeof(int64_t), MPI_INFO_NULL, &st->buf);
    std::fill_n(st->buf, nr, (int64_t)0);
    MPI_Win_create(st->buf, (MPI_Aint)nr * (MPI_Aint)sizeof(int64_t), (int)sizeof(int64_t),
                   MPI_INFO_NULL, comm, &st->win);
    MPI_Comm_set_attr(comm, key, st);
  }
  std::fill_n(st->buf, nr, (int64_t)0);
  MPI_Win_fence(MPI_MODE_NOPRECEDE, st->win);
  for (int r = 0; r < nr; ++r) {
    if (r != rank && sc[r] != 0) {
      MPI_Put(&sc[r], 1, MPI_INT64_T, r, (MPI_Aint)rank, 1, MPI_INT64_T, st->win);
    }
  }
  MPI_Win_fence(MPI_MODE_NOSUCCEED, st->win);
  std::copy_n(st->buf, nr, rc);
  rc[rank] = sc[rank];
}

}  // namespace

void alltoallv_ints(DistGraph& g, const std::vector<std::vector<int>>& send,
                    std::vector<std::vector<int>>& recv) {
  int nr = g.nranks;
  MPI_Comm comm = g.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : g.comm;
  int ns = std::max(1, g.node_size);
  int my_node = g.rank / ns;
  g.alltoall_rounds++;
  bool use_agg = (g.topo_agg || g.topo_dedup) && ns > 1 && nr > ns;

  if (use_agg) {
    init_topo_comms(g, ns, g.topo_agg, g.topo_dedup);
  }
  if (use_agg && g.topo && g.topo->node_comm != MPI_COMM_NULL) {
    const auto& tc = *g.topo;
    recv.assign(nr, {});
    for (int r = 0; r < nr; ++r) g.ints_sent += (int)send[r].size();

    // 1. Direct intra-node exchange on node_comm.
    int ls = tc.local_size;
    int base = tc.node_id * ns;
    std::vector<const std::vector<int>*> local_ptrs(ls, nullptr);
    for (int lr = 0; lr < ls; ++lr) {
      int gr = base + lr;
      if (gr < nr) local_ptrs[lr] = &send[gr];
    }
    exchange_intra_node(g, tc, nr, local_ptrs, recv);

    // 2. Pack remote messages and gather to local node leader (local_rank == 0).
    std::vector<int> rem_pack;
    for (int r = 0; r < nr; ++r) {
      if (r / ns == tc.node_id || send[r].empty()) continue;
      rem_pack.push_back(r / ns);
      rem_pack.push_back(g.rank);
      rem_pack.push_back(r);
      rem_pack.push_back((int)send[r].size());
      rem_pack.insert(rem_pack.end(), send[r].begin(), send[r].end());
    }
    std::vector<int> gall;
    gather_to_node_leader(g, tc, rem_pack, gall);

    // 3. Leader-to-leader inter-node exchange on bridge_comm.
    std::vector<std::vector<int>> scatter_buf(tc.local_rank == 0 ? ls : 0);
    if (tc.local_rank == 0 && tc.bridge_comm != MPI_COMM_NULL) {
      int nn = tc.n_nodes;
      std::vector<std::vector<int>> nsend(nn);
      for (size_t i = 0; i + 3 < gall.size();) {
        int dn = gall[i];
        int sr = gall[i + 1];
        int dr = gall[i + 2];
        int len = gall[i + 3];
        i += 4;
        if (i + (size_t)len > gall.size()) break;
        if (dn >= 0 && dn < nn) {
          nsend[dn].push_back(sr);
          nsend[dn].push_back(dr);
          nsend[dn].push_back(len);
          nsend[dn].insert(nsend[dn].end(), gall.begin() + (ptrdiff_t)i,
                           gall.begin() + (ptrdiff_t)i + len);
        }
        i += (size_t)len;
      }
      std::vector<int> nrb;
      if (g.topo_dedup) {
        std::vector<std::vector<uint8_t>> bsend(nn);
        for (int dn = 0; dn < nn; ++dn) {
          if (!nsend[dn].empty()) encode_delta_varint(nsend[dn], bsend[dn]);
        }
        std::vector<uint8_t> brb;
        std::vector<int> brc, brd;
        bridge_exchange_varints(g, tc, bsend, brb, brc, brd);
        std::vector<int> tmp;
        for (int dn = 0; dn < nn; ++dn) {
          if (brc[dn] > 0) {
            decode_delta_varint(brb.data() + brd[dn], (size_t)brc[dn], tmp);
            nrb.insert(nrb.end(), tmp.begin(), tmp.end());
          }
        }
      } else {
        exchange_bridge_raw(g, tc, nsend, nrb);
      }
      for (size_t i = 0; i + 2 < nrb.size();) {
        int sr = nrb[i];
        int dr = nrb[i + 1];
        int len = nrb[i + 2];
        i += 3;
        if (i + (size_t)len > nrb.size()) break;
        int lr = dr % ns;
        if (lr >= 0 && lr < ls) {
          scatter_buf[lr].push_back(sr);
          scatter_buf[lr].push_back(len);
          scatter_buf[lr].insert(scatter_buf[lr].end(), nrb.begin() + (ptrdiff_t)i,
                                 nrb.begin() + (ptrdiff_t)i + len);
        }
        i += (size_t)len;
      }
    }

    // 4. Scatter unpacked payloads to local destination ranks on node_comm.
    scatter_from_node_leader(g, tc, nr, scatter_buf, recv);
    return;
  }

  std::vector<int64_t> sc64(nr, 0), rc64(nr, 0);
  for (int r = 0; r < nr; ++r) {
    sc64[r] = (int64_t)send[r].size();
    g.ints_sent += sc64[r];
    if (r != g.rank && sc64[r] > 0) {
      if ((r / ns) == my_node) {
        g.intra_node_ints += sc64[r];
        g.intra_node_msgs++;
      } else {
        g.inter_node_ints += sc64[r];
        g.inter_node_bytes += sc64[r] * 4;
        g.inter_node_msgs++;
      }
    }
  }
  const bool use_rma = should_use_rma_a2a(g, nr);
  if (use_rma) {
    rma_exchange_counts_i64(comm, g.rank, nr, sc64.data(), rc64.data());
  } else {
    MPI_Alltoall(sc64.data(), 1, MPI_INT64_T, rc64.data(), 1, MPI_INT64_T, comm);
  }
  int64_t st64 = 0, rt64 = 0;
  int nz_peers = 0;
  for (int r = 0; r < nr; ++r) {
    st64 += sc64[r];
    rt64 += rc64[r];
    if (r != g.rank && (sc64[r] > 0 || rc64[r] > 0)) nz_peers++;
  }
  if (use_rma && !g.cuda_mpi && st64 <= (int64_t)INT_MAX && rt64 <= (int64_t)INT_MAX) {
    recv.assign(nr, {});
    if (g.rank >= 0 && g.rank < nr && rc64[g.rank] > 0) recv[g.rank] = send[g.rank];
    std::vector<MPI_Request> reqs;
    reqs.reserve((size_t)nz_peers * 2);
    for (int r = 0; r < nr; ++r) {
      if (r != g.rank && rc64[r] > 0) {
        recv[r].resize((size_t)rc64[r]);
        reqs.emplace_back();
        MPI_Irecv(recv[r].data(), (int)rc64[r], MPI_INT, r, 911, comm, &reqs.back());
      }
    }
    for (int r = 0; r < nr; ++r) {
      if (r != g.rank && sc64[r] > 0) {
        reqs.emplace_back();
        MPI_Isend(send[r].data(), (int)sc64[r], MPI_INT, r, 911, comm, &reqs.back());
      }
    }
    if (!reqs.empty()) MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
    return;
  }
  if (st64 <= (int64_t)INT_MAX && rt64 <= (int64_t)INT_MAX) {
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
    int *d_sb = nullptr, *d_rb = nullptr;
    if (g.cuda_mpi && (int64_t)st + (int64_t)rt >= 4096 &&
        dist_cuda_stage_alltoallv_prep(st, sb.data(), rt, &d_sb, &d_rb)) {
      MPI_Alltoallv(d_sb, sc.data(), sd.data(), MPI_INT, d_rb, rc.data(), rd.data(), MPI_INT,
                    comm);
      dist_cuda_stage_alltoallv_finish(rt, rb.data());
    } else {
      MPI_Alltoallv(sb.data(), sc.data(), sd.data(), MPI_INT, rb.data(), rc.data(), rd.data(),
                    MPI_INT, comm);
    }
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
      int sch = soff < scnt ? (int)std::min<int64_t>(kMaxMpiIntChunk, scnt - soff) : 0;
      int rch = roff < rcnt ? (int)std::min<int64_t>(kMaxMpiIntChunk, rcnt - roff) : 0;
      const int* sptr = sch > 0 ? (send[dst].data() + soff) : nullptr;
      int* rptr = rch > 0 ? (recv[src].data() + roff) : nullptr;
      MPI_Sendrecv(sptr, sch, MPI_INT, dst, 910, rptr, rch, MPI_INT, src, 910, comm,
                   MPI_STATUS_IGNORE);
      soff += sch;
      roff += rch;
    }
  }
}

bool alltoallv_device_counts_and_exchange(
    DistGraph& g, const std::vector<int>& sc, const std::vector<int>& h_sb,
    bool send_on_device, std::vector<int>& out_rc, std::vector<int>& out_h_rb,
    bool want_recv_on_device, int** out_d_rb) {
  const int nr = std::max(1, g.nranks);
  const int ns = std::max(1, g.node_size);
  const int my_node = g.rank / ns;
  MPI_Comm comm = g.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : g.comm;
  g.alltoall_rounds++;
  out_rc.assign((size_t)nr, 0);
  for (int r = 0; r < nr; ++r) {
    g.ints_sent += sc[(size_t)r];
    if (r != g.rank && sc[(size_t)r] > 0) {
      if ((r / ns) == my_node) {
        g.intra_node_ints += sc[(size_t)r];
        g.intra_node_msgs++;
      } else {
        g.inter_node_ints += sc[(size_t)r];
        g.inter_node_bytes += (int64_t)sc[(size_t)r] * 4;
        g.inter_node_msgs++;
      }
    }
  }
  if (out_d_rb) *out_d_rb = nullptr;
  if (nr == 1) {
    out_rc[0] = sc[0];
    if (want_recv_on_device) {
      int *d_sb = nullptr, *d_rb = nullptr;
      if (!dist_cuda_comm_ensure(sc[0], sc[0], &d_sb, &d_rb)) return false;
      if (out_d_rb) *out_d_rb = d_rb;
    } else {
      out_h_rb = h_sb;
    }
    return true;
  }
  if (should_use_rma_a2a(g, nr)) {
    std::vector<int64_t> sc64((size_t)nr), rc64((size_t)nr, 0);
    for (int r = 0; r < nr; ++r) sc64[(size_t)r] = (int64_t)sc[(size_t)r];
    rma_exchange_counts_i64(comm, g.rank, nr, sc64.data(), rc64.data());
    for (int r = 0; r < nr; ++r) out_rc[(size_t)r] = (int)rc64[(size_t)r];
  } else {
    MPI_Alltoall(sc.data(), 1, MPI_INT, out_rc.data(), 1, MPI_INT, comm);
  }
  std::vector<int> sd((size_t)nr), rd((size_t)nr);
  int st = 0, rt = 0;
  for (int r = 0; r < nr; ++r) {
    sd[(size_t)r] = st;
    rd[(size_t)r] = rt;
    st += sc[(size_t)r];
    rt += out_rc[(size_t)r];
  }
  int *d_sb = nullptr, *d_rb = nullptr;
  if (send_on_device && want_recv_on_device && g.cuda_mpi) {
    int ok_dev = dist_cuda_comm_ensure(st, rt, &d_sb, &d_rb) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok_dev, 1, MPI_INT, MPI_MIN, comm);
    if (ok_dev) {
      dist_cuda_sync_device();
      const TopoComms* tc = g.topo.get();
      if (tc && ns > 1 && tc->node_comm != MPI_COMM_NULL && tc->node_size == ns) {
        std::vector<MPI_Request> reqs;
        reqs.reserve((size_t)nr * 2);
        // Post inter-node RDMA requests first so intra-node NVLink/NCCL overlaps cleanly.
        for (int r = 0; r < nr; ++r) {
          if ((r / ns) == my_node) continue;
          if (out_rc[(size_t)r] > 0) {
            reqs.emplace_back();
            MPI_Irecv(d_rb + rd[(size_t)r], out_rc[(size_t)r], MPI_INT, r, 913, comm, &reqs.back());
          }
          if (sc[(size_t)r] > 0) {
            reqs.emplace_back();
            MPI_Isend(d_sb + sd[(size_t)r], sc[(size_t)r], MPI_INT, r, 913, comm, &reqs.back());
          }
        }
        int base = tc->node_id * ns;
        int ls = tc->local_size;
        bool done_intra = false;
        if (ls == 1) {
          if (sc[(size_t)g.rank] > 0) {
            done_intra = dist_cuda_copy_d2d(d_rb + rd[(size_t)g.rank], d_sb + sd[(size_t)g.rank],
                                            sc[(size_t)g.rank]);
          } else {
            done_intra = true;
          }
        } else if (ensure_topo_nccl(*tc)) {
          done_intra = dist_cuda_nccl_alltoallv(tc->nccl_key, tc->local_rank, ls, base,
                                                sc.data(), sd.data(), d_sb, out_rc.data(),
                                                rd.data(), d_rb);
        }
        if (!done_intra) {
          if (sc[(size_t)g.rank] > 0) {
            dist_cuda_copy_d2d(d_rb + rd[(size_t)g.rank], d_sb + sd[(size_t)g.rank],
                               sc[(size_t)g.rank]);
          }
          for (int lr = 0; lr < ls; ++lr) {
            int r = base + lr;
            if (r >= nr || r == g.rank) continue;
            if (out_rc[(size_t)r] > 0) {
              reqs.emplace_back();
              MPI_Irecv(d_rb + rd[(size_t)r], out_rc[(size_t)r], MPI_INT, lr, 912,
                        tc->node_comm, &reqs.back());
            }
            if (sc[(size_t)r] > 0) {
              reqs.emplace_back();
              MPI_Isend(d_sb + sd[(size_t)r], sc[(size_t)r], MPI_INT, lr, 912,
                        tc->node_comm, &reqs.back());
            }
          }
        }
        if (!reqs.empty()) MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
        dist_cuda_sync_device();
      } else {
        MPI_Alltoallv(d_sb, sc.data(), sd.data(), MPI_INT, d_rb, out_rc.data(), rd.data(),
                      MPI_INT, comm);
      }
      if (out_d_rb) *out_d_rb = d_rb;
      out_h_rb.clear();
      return true;
    }
  }
  if (send_on_device) return false;
  out_h_rb.resize((size_t)rt);
  MPI_Alltoallv(h_sb.data(), sc.data(), sd.data(), MPI_INT,
                out_h_rb.data(), out_rc.data(), rd.data(), MPI_INT, comm);
  return true;
}

void alltoallv_net_multicast(DistGraph& g, const std::vector<NetMsg>& msgs,
                             std::vector<std::vector<int>>& recv) {
  int nr = g.nranks;
  int ns = std::max(1, g.node_size);
  if (!g.topo_dedup || ns <= 1 || nr <= ns) {
    std::vector<std::vector<int>> send(nr);
    for (const auto& m : msgs) {
      for (int d : m.dest_ranks) {
        if (d >= 0 && d < nr) send[d].insert(send[d].end(), m.payload.begin(), m.payload.end());
      }
    }
    alltoallv_ints(g, send, recv);
    return;
  }

  init_topo_comms(g, ns, true, true);
  if (!g.topo || g.topo->node_comm == MPI_COMM_NULL) {
    std::vector<std::vector<int>> send(nr);
    for (const auto& m : msgs) {
      for (int d : m.dest_ranks) {
        if (d >= 0 && d < nr) send[d].insert(send[d].end(), m.payload.begin(), m.payload.end());
      }
    }
    alltoallv_ints(g, send, recv);
    return;
  }

  g.alltoall_rounds++;
  const auto& tc = *g.topo;
  int ls = tc.local_size;
  int nn = tc.n_nodes;
  recv.assign(nr, {});

  // 1. Intra-node messages stay directly on node_comm (NVLink/PCIe domain).
  std::vector<std::vector<int>> local_send(ls);
  struct NodeRec {
    int dn, sr, key;
    uint32_t mask;
    std::vector<int> payload;
  };
  std::vector<int> rem_pack;
  for (const auto& m : msgs) {
    std::vector<uint32_t> node_masks(nn, 0);
    for (int d : m.dest_ranks) {
      if (d < 0 || d >= nr) continue;
      int dn = d / ns;
      if (dn == tc.node_id) {
        int lr = d % ns;
        if (lr >= 0 && lr < ls)
          local_send[lr].insert(local_send[lr].end(), m.payload.begin(), m.payload.end());
        g.ints_sent += (int64_t)m.payload.size();
      } else if (dn >= 0 && dn < nn) {
        node_masks[dn] |= (1u << (d % ns));
      }
    }
    for (int dn = 0; dn < nn; ++dn) {
      if (node_masks[dn] == 0) continue;
      // Emit ONCE per remote node (multicast mask avoids up to node_size x copies).
      rem_pack.push_back(dn);
      rem_pack.push_back(g.rank);
      rem_pack.push_back(m.key);
      rem_pack.push_back((int)node_masks[dn]);
      rem_pack.push_back((int)m.payload.size());
      rem_pack.insert(rem_pack.end(), m.payload.begin(), m.payload.end());
      g.ints_sent += (int64_t)m.payload.size();
    }
  }

  std::vector<const std::vector<int>*> local_ptrs(ls);
  for (int lr = 0; lr < ls; ++lr) local_ptrs[lr] = &local_send[lr];
  exchange_intra_node(g, tc, nr, local_ptrs, recv);

  // 2. Gather deduplicated per-node multicast payloads to local node leader.
  std::vector<int> gall;
  gather_to_node_leader(g, tc, rem_pack, gall);

  // 3. Leader deduplicates identical (key, payload) across local ranks, delta-varint compresses over MPI_BYTE.
  std::vector<std::vector<int>> scatter_buf(tc.local_rank == 0 ? ls : 0);
  if (tc.local_rank == 0 && tc.bridge_comm != MPI_COMM_NULL) {
    std::vector<std::vector<NodeRec>> per_dn(nn);
    for (size_t i = 0; i + 4 < gall.size();) {
      int dn = gall[i];
      int sr = gall[i + 1];
      int key = gall[i + 2];
      uint32_t mask = (uint32_t)gall[i + 3];
      int len = gall[i + 4];
      i += 5;
      if (i + (size_t)len > gall.size()) break;
      if (dn >= 0 && dn < nn) {
        NodeRec rec;
        rec.dn = dn;
        rec.sr = sr;
        rec.key = key;
        rec.mask = mask;
        rec.payload.assign(gall.begin() + (ptrdiff_t)i, gall.begin() + (ptrdiff_t)i + len);
        per_dn[dn].push_back(std::move(rec));
      }
      i += (size_t)len;
    }

    std::vector<std::vector<uint8_t>> bsend(nn);
    std::vector<int> flat_dn;
    for (int dn = 0; dn < nn; ++dn) {
      auto& vec = per_dn[dn];
      if (vec.empty()) continue;
      std::sort(vec.begin(), vec.end(), [](const NodeRec& a, const NodeRec& b) {
        if (a.key != b.key) return a.key < b.key;
        if (a.payload.size() != b.payload.size()) return a.payload.size() < b.payload.size();
        return a.payload < b.payload;
      });
      // Deduplicate identical (key, payload) records across source ranks in same node!
      flat_dn.clear();
      size_t k = 0;
      while (k < vec.size()) {
        uint32_t merged_mask = vec[k].mask;
        size_t j = k + 1;
        while (j < vec.size() && vec[j].key == vec[k].key && vec[j].payload == vec[k].payload) {
          merged_mask |= vec[j].mask;
          j++;
        }
        flat_dn.push_back(vec[k].sr);
        flat_dn.push_back((int)merged_mask);
        flat_dn.push_back((int)vec[k].payload.size());
        flat_dn.insert(flat_dn.end(), vec[k].payload.begin(), vec[k].payload.end());
        k = j;
      }
      encode_delta_varint(flat_dn, bsend[dn]);
    }

    std::vector<uint8_t> brb;
    std::vector<int> brc, brd;
    bridge_exchange_varints(g, tc, bsend, brb, brc, brd);

    std::vector<int> dec;
    for (int dn = 0; dn < nn; ++dn) {
      if (brc[dn] <= 0) continue;
      decode_delta_varint(brb.data() + brd[dn], (size_t)brc[dn], dec);
      for (size_t i = 0; i + 2 < dec.size();) {
        int sr = dec[i];
        uint32_t mask = (uint32_t)dec[i + 1];
        int len = dec[i + 2];
        i += 3;
        if (i + (size_t)len > dec.size()) break;
        for (int lr = 0; lr < ls; ++lr) {
          if (mask & (1u << lr)) {
            scatter_buf[lr].push_back(sr);
            scatter_buf[lr].push_back(len);
            scatter_buf[lr].insert(scatter_buf[lr].end(), dec.begin() + (ptrdiff_t)i,
                                   dec.begin() + (ptrdiff_t)i + len);
          }
        }
        i += (size_t)len;
      }
    }
  }

  // 4. Local scatter on receiving node_comm.
  scatter_from_node_leader(g, tc, nr, scatter_buf, recv);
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
    bcast_ints_chunked(c, root, all.data() + disp64[root], cnts64[root]);
  }
}

void allgatherv_ints(DistGraph& g, const std::vector<int>& local, std::vector<int>& all,
                     bool track_comm) {
  allgatherv_ints_comm(g.comm, local, all);
  if (track_comm) g.comm_ints += (int64_t)all.size();
}

void gatherv_ints_root(MPI_Comm comm, const std::vector<int>& local,
                       std::vector<int>& all_on_root) {
  MPI_Comm c = comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm;
  int rank = 0, nr = 1;
  MPI_Comm_rank(c, &rank);
  MPI_Comm_size(c, &nr);
  if (nr <= 1) {
    all_on_root = local;
    return;
  }
  int64_t lsz64 = (int64_t)local.size();
  std::vector<int64_t> cnts64(rank == 0 ? nr : 0, 0), disp64(rank == 0 ? nr : 0, 0);
  MPI_Gather(&lsz64, 1, MPI_INT64_T, cnts64.data(), 1, MPI_INT64_T, 0, c);
  int64_t tot64 = 0;
  if (rank == 0) {
    for (int r = 0; r < nr; ++r) {
      disp64[r] = tot64;
      tot64 += cnts64[r];
    }
    all_on_root.resize((size_t)tot64);
  } else {
    all_on_root.clear();
  }
  MPI_Bcast(&tot64, 1, MPI_INT64_T, 0, c);
  if (tot64 <= (int64_t)INT_MAX) {
    std::vector<int> cnts(rank == 0 ? nr : 0, 0), disp(rank == 0 ? nr : 0, 0);
    if (rank == 0) {
      for (int r = 0; r < nr; ++r) {
        cnts[r] = (int)cnts64[r];
        disp[r] = (int)disp64[r];
      }
    }
    MPI_Gatherv(local.data(), (int)lsz64, MPI_INT, all_on_root.data(), cnts.data(), disp.data(),
                MPI_INT, 0, c);
    return;
  }
  if (rank == 0) {
    if (cnts64[0] > 0) std::copy(local.begin(), local.end(), all_on_root.begin());
    for (int r = 1; r < nr; ++r) {
      if (cnts64[r] > 0) recv_ints_chunked(c, r, 911, all_on_root.data() + disp64[r], cnts64[r]);
    }
  } else if (lsz64 > 0) {
    send_ints_chunked(c, 0, 911, local.data(), lsz64);
  }
}

namespace {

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
  if (g.dist_net_meta) enable_dist_net_meta(g);
  if (g.local_net_ids) rebuild_local_net_meta(g);
  note_peak(g);
}

}  // namespace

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
  g.node_size = 4;
  g.fanout = fanout;
  g.v0 = block_starts(g.n, nranks);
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
    int best = 0, bestc = -1;
    for (int r = 0; r < nranks; ++r)
      if (cnt[r] > bestc) {
        bestc = cnt[r];
        best = r;
      }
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

namespace {

/// Buffered line reader over stdio FILE* without per-line stream allocation.
struct FastLineReader {
  std::FILE* f = nullptr;
  std::vector<char> buf;
  size_t pos = 0, len = 0;
  int64_t buf_file_off = 0;

  explicit FastLineReader(const std::string& path) : buf(1 << 20) {
    f = std::fopen(path.c_str(), "rb");
  }
  ~FastLineReader() {
    if (f) std::fclose(f);
  }
  bool ok() const { return f != nullptr; }
  bool rewind_file() {
    return seek_to(0);
  }
  bool seek_to(int64_t off) {
    if (!f) return false;
    pos = 0;
    len = 0;
    buf_file_off = off;
    return ::fseeko(f, (off_t)off, SEEK_SET) == 0;
  }
  int64_t byte_offset() const {
    return buf_file_off + (int64_t)pos;
  }
  int64_t file_size() const {
    if (!f) return 0;
    off_t cur = ::ftello(f);
    if (::fseeko(f, 0, SEEK_END) != 0) return 0;
    int64_t sz = (int64_t)::ftello(f);
    ::fseeko(f, cur, SEEK_SET);
    return sz;
  }

  bool next_line(std::string& out) {
    out.clear();
    while (true) {
      if (pos >= len) {
        buf_file_off += (int64_t)len;
        len = std::fread(buf.data(), 1, buf.size(), f);
        pos = 0;
        if (len == 0) return !out.empty();
      }
      const char* start = buf.data() + pos;
      const char* nl = (const char*)std::memchr(start, '\n', len - pos);
      if (nl) {
        size_t chunk = (size_t)(nl - start);
        out.append(start, chunk);
        pos += chunk + 1;
        if (!out.empty() && out.back() == '\r') out.pop_back();
        return true;
      }
      out.append(start, len - pos);
      pos = len;
    }
  }
};

/// Parse one signed 64-bit decimal integer token.
bool parse_next_i64(const char*& p, int64_t& val) {
  while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
  if (!*p) return false;
  bool neg = false;
  if (*p == '-') {
    neg = true;
    ++p;
  } else if (*p == '+') {
    ++p;
  }
  if (*p < '0' || *p > '9') return false;
  int64_t acc = 0;
  while (*p >= '0' && *p <= '9') {
    acc = acc * 10 + (*p - '0');
    ++p;
  }
  val = neg ? -acc : acc;
  return true;
}

/// Parse one signed decimal integer token, matching istream >> int semantics.
bool parse_next_int(const char*& p, int& val) {
  int64_t acc = 0;
  if (!parse_next_i64(p, acc)) return false;
  val = (int)acc;
  return true;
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

/// Two-pass streaming MatrixMarket reader on root directly into column-oriented CSC.
/// Avoids storing full-graph COO `(rows, cols)` arrays and supports >2^31 stored CSC pins.
bool parse_mtx_to_csc_root(const std::string& path, int& nrows, int& ncols,
                           std::vector<int64_t>& e_ptr, std::vector<int>& e_pins) {
  FastLineReader reader(path);
  if (!reader.ok()) return false;

  bool symmetric = false;
  std::string line;
  while (reader.next_line(line)) {
    std::string low = line;
    for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
    if (low.find("symmetric") != std::string::npos) symmetric = true;
    if (!line.empty() && line[0] != '%') break;
  }
  if (line.empty()) return false;

  const char* lp = line.c_str();
  int64_t nrows64 = 0, ncols64 = 0, nnz64 = 0;
  if (!parse_next_i64(lp, nrows64) || !parse_next_i64(lp, ncols64) || !parse_next_i64(lp, nnz64) ||
      nrows64 < 0 || ncols64 < 0 || nnz64 < 0 || nrows64 > (int64_t)INT_MAX ||
      ncols64 > (int64_t)INT_MAX) {
    return false;
  }
  nrows = (int)nrows64;
  ncols = (int)ncols64;

  // Pass 1: tally column counts directly into e_ptr without allocating rows/cols vectors.
  e_ptr.assign((size_t)ncols + 1, 0);
  while (reader.next_line(line)) {
    if (line.empty() || line[0] == '%') continue;
    const char* p = line.c_str();
    int r = 0, c = 0;
    if (!parse_next_int(p, r) || !parse_next_int(p, c)) continue;
    --r;
    --c;
    if (r < 0 || r >= nrows || c < 0 || c >= ncols) continue;
    e_ptr[c + 1]++;
    if (symmetric && r != c && r < ncols && c < nrows) {
      e_ptr[r + 1]++;
    }
  }

  for (int e = 0; e < ncols; ++e) e_ptr[e + 1] += e_ptr[e];
  e_pins.resize((size_t)e_ptr[ncols]);

  // Pass 2: stream edges directly into pre-sized CSC slots.
  if (!reader.rewind_file()) return false;
  while (reader.next_line(line)) {
    if (!line.empty() && line[0] != '%') break;
  }
  {
    std::vector<int64_t> fill = e_ptr;
    while (reader.next_line(line)) {
      if (line.empty() || line[0] == '%') continue;
      const char* p = line.c_str();
      int r = 0, c = 0;
      if (!parse_next_int(p, r) || !parse_next_int(p, c)) continue;
      --r;
      --c;
      if (r < 0 || r >= nrows || c < 0 || c >= ncols) continue;
      e_pins[(size_t)fill[c]++] = r;
      if (symmetric && r != c && r < ncols && c < nrows) {
        e_pins[(size_t)fill[r]++] = c;
      }
    }
  }

  dedup_csc_columns(ncols, e_ptr, e_pins);
  return true;
}

/// Tally packet buffer size per rank using 64-bit counts.
void count_root_csc_packets(const DistGraph& g, int nranks, const std::vector<int64_t>& e_ptr,
                            const std::vector<int>& e_pins, std::vector<int64_t>& send_cnts) {
  send_cnts.assign(nranks, 0);
  for (int e = 0; e < g.nnets; ++e) {
    int64_t beg = e_ptr[e], end = e_ptr[e + 1];
    int64_t esz = end - beg;
    if (esz <= 1) continue;
    if (!g.is_sharded(e)) {
      send_cnts[g.net_own(e)] += 2 + esz;
      continue;
    }
    for (int64_t t = beg; t < end;) {
      int r = block_owner(g, e_pins[(size_t)t]);
      int64_t t_end = t + 1;
      int v_hi = g.v0[r + 1];
      while (t_end < end && e_pins[(size_t)t_end] < v_hi) ++t_end;
      send_cnts[r] += 2 + (t_end - t);
      t = t_end;
    }
  }
}

/// Pack CSC slices destined for a single remote rank `target_r` (avoids nranks-sized buffer).
void pack_root_csc_for_rank(const DistGraph& g, int target_r, const std::vector<int64_t>& e_ptr,
                            const std::vector<int>& e_pins, int64_t expected_cnt,
                            std::vector<int>& out_buf) {
  out_buf.clear();
  out_buf.reserve((size_t)expected_cnt);
  for (int e = 0; e < g.nnets; ++e) {
    int64_t beg = e_ptr[e], end = e_ptr[e + 1];
    int64_t esz = end - beg;
    if (esz <= 1) continue;
    if (!g.is_sharded(e)) {
      if (g.net_own(e) == target_r) {
        out_buf.push_back(e);
        out_buf.push_back((int)esz);
        out_buf.insert(out_buf.end(), e_pins.begin() + (ptrdiff_t)beg,
                       e_pins.begin() + (ptrdiff_t)end);
      }
      continue;
    }
    for (int64_t t = beg; t < end;) {
      int r = block_owner(g, e_pins[(size_t)t]);
      int64_t t_end = t + 1;
      int v_hi = g.v0[r + 1];
      while (t_end < end && e_pins[(size_t)t_end] < v_hi) ++t_end;
      if (r == target_r) {
        out_buf.push_back(~e);
        out_buf.push_back((int)(t_end - t));
        out_buf.insert(out_buf.end(), e_pins.begin() + (ptrdiff_t)t,
                       e_pins.begin() + (ptrdiff_t)t_end);
      }
      t = t_end;
    }
  }
}

void adopt_root_csc_local(DistGraph& g, const std::vector<int64_t>& e_ptr,
                          const std::vector<int>& e_pins, bool all_local) {
  for (int e = 0; e < g.nnets; ++e) {
    int64_t beg = e_ptr[e], end = e_ptr[e + 1];
    int64_t esz = end - beg;
    if (esz <= 1) continue;
    if (!g.is_sharded(e)) {
      if (all_local || g.net_own(e) == 0) {
        g.append_owned_net(e, e_pins.data() + (ptrdiff_t)beg, (int)esz);
      }
      continue;
    }
    if (all_local) {
      g.hub_ids.push_back(e);
      g.hub_pins.emplace_back(e_pins.begin() + (ptrdiff_t)beg, e_pins.begin() + (ptrdiff_t)end);
      continue;
    }
    for (int64_t t = beg; t < end;) {
      int r = block_owner(g, e_pins[(size_t)t]);
      int64_t t_end = t + 1;
      int v_hi = g.v0[r + 1];
      while (t_end < end && e_pins[(size_t)t_end] < v_hi) ++t_end;
      if (r == 0) {
        g.hub_ids.push_back(e);
        g.hub_pins.emplace_back(e_pins.begin() + (ptrdiff_t)t,
                                e_pins.begin() + (ptrdiff_t)t_end);
      }
      t = t_end;
    }
  }
}

void unpack_rank_slice(DistGraph& g, const std::vector<int>& recv_buf) {
  size_t i = 0;
  while (i + 1 < recv_buf.size()) {
    int tag = recv_buf[i++];
    int len = recv_buf[i++];
    if (tag >= 0) {
      g.append_owned_net(tag, recv_buf.data() + i, len);
    } else {
      g.hub_ids.push_back(~tag);
      g.hub_pins.emplace_back(recv_buf.begin() + (std::ptrdiff_t)i,
                              recv_buf.begin() + (std::ptrdiff_t)(i + (size_t)len));
    }
    i += (size_t)len;
  }
}

}  // namespace

DistGraph load_and_slice_mtx(const std::string& path, int rank, int nranks, bool fanout,
                             int hub_cap, MPI_Comm comm) {
  if (nranks > 1) {
    return load_and_slice_mtx_parallel(path, rank, nranks, fanout, hub_cap, comm);
  }
  MPI_Comm c = comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm;
  std::vector<int64_t> e_ptr;
  std::vector<int> e_pins;
  int meta[3] = {1, 0, 0};  // ok, n, nnets
  if (rank == 0) {
    if (!parse_mtx_to_csc_root(path, meta[1], meta[2], e_ptr, e_pins)) {
      meta[0] = 0;
    }
  }
  MPI_Bcast(meta, 3, MPI_INT, 0, c);
  if (!meta[0]) throw std::runtime_error("cannot load mtx: " + path);

  DistGraph g;
  g.comm = comm;
  g.n = meta[1];
  g.nnets = meta[2];
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.node_size = 4;
  g.fanout = fanout;
  g.v0 = block_starts(g.n, nranks);
  g.vw.assign(g.n, 1);
  g.alloc_net_meta(g.nnets, nranks, true);

  if (rank == 0) {
    std::vector<int> cnt(nranks, 0);
    for (int e = 0; e < g.nnets; ++e) {
      int64_t beg = e_ptr[e], end = e_ptr[e + 1];
      int64_t esz = end - beg;
      std::fill(cnt.begin(), cnt.end(), 0);
      for (int64_t t = beg; t < end; ++t) {
        int v = e_pins[(size_t)t];
        if (v >= 0 && v < g.n) cnt[block_owner(g, v)]++;
      }
      int best = 0, bestc = -1;
      for (int r = 0; r < nranks; ++r) {
        if (cnt[r] > bestc) {
          bestc = cnt[r];
          best = r;
        }
      }
      g.set_net_own(e, best);
      g.set_net_sz_sharded(e, (int)std::min<int64_t>(esz, INT_MAX), fanout && esz > hub_cap);
    }
  }

  if (nranks > 1 && g.nnets > 0) {
    bcast_ints_chunked(c, 0, reinterpret_cast<int*>(g.net_size_sharded.data()), (int64_t)g.nnets);
    if (!g.net_owner16.empty()) {
      constexpr int64_t kChunk = 128LL * 1024LL * 1024LL;
      for (int64_t off = 0; off < (int64_t)g.nnets; off += kChunk) {
        int cnt = (int)std::min<int64_t>(kChunk, (int64_t)g.nnets - off);
        MPI_Bcast(g.net_owner16.data() + off, cnt, MPI_UINT16_T, 0, c);
      }
    } else {
      bcast_ints_chunked(c, 0, g.net_owner32.data(), (int64_t)g.nnets);
    }
  }

  if (nranks <= 1) {
    adopt_root_csc_local(g, e_ptr, e_pins, /*all_local=*/true);
    std::vector<int64_t>().swap(e_ptr);
    std::vector<int>().swap(e_pins);
  } else {
    std::vector<int64_t> send_cnts(nranks, 0);
    if (rank == 0) count_root_csc_packets(g, nranks, e_ptr, e_pins, send_cnts);
    int64_t recv_cnt = 0;
    MPI_Scatter(send_cnts.data(), 1, MPI_INT64_T, &recv_cnt, 1, MPI_INT64_T, 0, c);
    if (rank == 0) {
      std::vector<int> rbuf;
      for (int r = 1; r < nranks; ++r) {
        if (send_cnts[r] <= 0) continue;
        pack_root_csc_for_rank(g, r, e_ptr, e_pins, send_cnts[r], rbuf);
        send_ints_chunked(c, r, 912, rbuf.data(), (int64_t)rbuf.size());
        std::vector<int>().swap(rbuf);
      }
      adopt_root_csc_local(g, e_ptr, e_pins, /*all_local=*/false);
      std::vector<int64_t>().swap(e_ptr);
      std::vector<int>().swap(e_pins);
    } else if (recv_cnt > 0) {
      std::vector<int> recv_buf((size_t)recv_cnt);
      recv_ints_chunked(c, 0, 912, recv_buf.data(), recv_cnt);
      unpack_rank_slice(g, recv_buf);
      std::vector<int>().swap(recv_buf);
    }
  }

  finish_slice(g);
  return g;
}

namespace {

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
                                                std::vector<int>& loc_e_pins) {
  const int rank = g.rank;
  const int nranks = g.nranks;
  MPI_Comm c = g.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : g.comm;
  const int c_beg = c0[rank], c_end = c0[rank + 1];
  const int loc_c = std::max(0, c_end - c_beg);

  dedup_csc_columns(loc_c, loc_e_ptr, loc_e_pins);

  g.alloc_net_meta(g.nnets, nranks, true);
  std::vector<int> loc_packed((size_t)loc_c, 0), loc_own((size_t)loc_c, 0);
  std::vector<int> cnt(nranks, 0);
  for (int le = 0; le < loc_c; ++le) {
    int64_t beg = loc_e_ptr[le], end = loc_e_ptr[le + 1];
    int64_t esz = end - beg;
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int64_t t = beg; t < end; ++t) {
      int v = loc_e_pins[(size_t)t];
      if (v >= 0 && v < g.n) cnt[block_owner(g, v)]++;
    }
    int best = 0, bestc = -1;
    for (int r = 0; r < nranks; ++r) {
      if (cnt[r] > bestc) {
        bestc = cnt[r];
        best = r;
      }
    }
    uint32_t pk = ((uint32_t)std::min<int64_t>(esz, INT_MAX) & 0x7fffffffu) |
                  ((g.fanout && esz > g.hub_cap) ? 0x80000000u : 0u);
    loc_packed[(size_t)le] = (int)pk;
    loc_own[(size_t)le] = best;
  }

  std::vector<int> all_packed;
  allgatherv_ints_comm(c, loc_packed, all_packed);
  std::vector<int>().swap(loc_packed);
  for (int e = 0; e < g.nnets && e < (int)all_packed.size(); ++e) {
    g.net_size_sharded[(size_t)e] = (uint32_t)all_packed[(size_t)e];
  }
  std::vector<int>().swap(all_packed);

  std::vector<int> all_own;
  allgatherv_ints_comm(c, loc_own, all_own);
  std::vector<int>().swap(loc_own);
  for (int e = 0; e < g.nnets && e < (int)all_own.size(); ++e) {
    g.set_net_own(e, all_own[(size_t)e]);
  }
  std::vector<int>().swap(all_own);

  // Route owned nets and sharded hub fragments to their target ranks.
  std::vector<std::vector<int>> ship(nranks);
  for (int le = 0; le < loc_c; ++le) {
    int e = c_beg + le;
    int64_t beg = loc_e_ptr[le], end = loc_e_ptr[le + 1];
    int64_t esz = end - beg;
    if (esz <= 1) continue;
    if (!g.is_sharded(e)) {
      int dest = g.net_own(e);
      auto& out = ship[dest];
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
      out.insert(out.end(), loc_e_pins.begin() + (ptrdiff_t)t,
                 loc_e_pins.begin() + (ptrdiff_t)t_end);
      t = t_end;
    }
  }
  std::vector<int64_t>().swap(loc_e_ptr);
  std::vector<int>().swap(loc_e_pins);

  // Don't charge loader net-slice distribution to algorithm telemetry counters.
  int64_t saved_sent = g.ints_sent, saved_intra = g.intra_node_ints, saved_inter = g.inter_node_ints;
  int64_t saved_ibytes = g.inter_node_bytes, saved_im = g.intra_node_msgs, saved_em = g.inter_node_msgs;
  int64_t saved_rounds = g.alltoall_rounds;
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, ship, recv);
  std::vector<std::vector<int>>().swap(ship);
  g.ints_sent = saved_sent;
  g.intra_node_ints = saved_intra;
  g.inter_node_ints = saved_inter;
  g.inter_node_bytes = saved_ibytes;
  g.intra_node_msgs = saved_im;
  g.inter_node_msgs = saved_em;
  g.alltoall_rounds = saved_rounds;

  // Since sender rank `q` owns contiguous net IDs `[c0[q], c0[q+1])` in ascending order,
  // unpacking `q = 0 .. nranks - 1` produces owned_ids and hub_ids in strictly ascending net order.
  for (int q = 0; q < nranks; ++q) {
    unpack_rank_slice(g, recv[q]);
    std::vector<int>().swap(recv[q]);
  }
  std::vector<std::vector<int>>().swap(recv);
  finish_slice(g);
}

}  // namespace

DistGraph load_and_slice_mtx_parallel(const std::string& path, int rank, int nranks, bool fanout,
                                      int hub_cap, MPI_Comm comm) {
  if (nranks <= 1) return load_and_slice_mtx(path, rank, nranks, fanout, hub_cap, comm);
  MPI_Comm c = comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm;

  int64_t hdr[6] = {1, 0, 0, 0, 0, 0};  // ok, nrows, ncols, symmetric, data_off, file_sz
  if (rank == 0) {
    FastLineReader reader(path);
    if (!reader.ok()) {
      hdr[0] = 0;
    } else {
      bool symmetric = false;
      std::string line;
      while (reader.next_line(line)) {
        std::string low = line;
        for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
        if (low.find("symmetric") != std::string::npos) symmetric = true;
        if (!line.empty() && line[0] != '%') break;
      }
      int64_t nrows64 = 0, ncols64 = 0, nnz64 = 0;
      const char* lp = line.c_str();
      if (line.empty() || !parse_next_i64(lp, nrows64) || !parse_next_i64(lp, ncols64) ||
          !parse_next_i64(lp, nnz64) || nrows64 < 0 || ncols64 < 0 || nnz64 < 0 ||
          nrows64 > (int64_t)INT_MAX || ncols64 > (int64_t)INT_MAX) {
        hdr[0] = 0;
      } else {
        hdr[1] = nrows64;
        hdr[2] = ncols64;
        hdr[3] = symmetric ? 1 : 0;
        hdr[4] = reader.byte_offset();
        hdr[5] = reader.file_size();
      }
    }
  }
  MPI_Bcast(hdr, 6, MPI_INT64_T, 0, c);
  if (!hdr[0]) throw std::runtime_error("cannot load mtx: " + path);

  const int nrows = (int)hdr[1];
  const int ncols = (int)hdr[2];
  const bool symmetric = hdr[3] != 0;
  const int64_t data_off = hdr[4];
  const int64_t file_sz = hdr[5];

  DistGraph g;
  g.comm = comm;
  g.n = nrows;
  g.nnets = ncols;
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.node_size = 4;
  g.fanout = fanout;
  g.v0 = block_starts(g.n, nranks);
  g.vw.assign(g.n, 1);
  g.alloc_net_meta(g.nnets, nranks, true);

  const std::vector<int> c0 = block_starts(ncols, nranks);
  const int c_beg = c0[rank], c_end = c0[rank + 1];
  const int loc_c = std::max(0, c_end - c_beg);

  // Each rank parses its disjoint byte window [b_lo, b_hi) in two memory-bounded passes:
  // Pass 1 tallies column degrees on col_owner; Pass 2 fills pre-allocated local CSC pins.
  const int64_t span = std::max<int64_t>(0, file_sz - data_off);
  const int64_t b_lo = data_off + (span * rank) / nranks;
  const int64_t b_hi = data_off + (span * (rank + 1)) / nranks;
  constexpr int64_t kBatchThresholdInts = 16LL * 1024LL * 1024LL;  // ~64 MB per rank per batch

  auto open_window_reader = [&](FastLineReader& reader) -> bool {
    if (b_lo >= b_hi || !reader.ok()) return false;
    std::string dummy;
    if (b_lo > data_off) {
      if (!reader.seek_to(b_lo - 1)) return false;
      char prev_ch = '\0';
      if (std::fread(&prev_ch, 1, 1, reader.f) != 1) return false;
      reader.buf_file_off = b_lo;
      if (prev_ch != '\n' && !reader.next_line(dummy)) return false;
      return true;
    }
    return reader.seek_to(data_off);
  };

  std::vector<int64_t> loc_e_ptr((size_t)loc_c + 1, 0);
  {
    FastLineReader reader(path);
    bool active = open_window_reader(reader);
    std::string line;
    std::vector<std::vector<int>> send_cols(nranks);
    while (true) {
      int64_t buffered = 0;
      while (active && buffered < kBatchThresholdInts) {
        if (reader.byte_offset() >= b_hi || !reader.next_line(line)) {
          active = false;
          break;
        }
        if (line.empty() || line[0] == '%') continue;
        const char* p = line.c_str();
        int r = 0, col = 0;
        if (!parse_next_int(p, r) || !parse_next_int(p, col)) continue;
        --r;
        --col;
        if (r < 0 || r >= nrows || col < 0 || col >= ncols) continue;
        int dest = owner_in_blocks(c0, nranks, col);
        send_cols[dest].push_back(col);
        ++buffered;
        if (symmetric && r != col && r < ncols && col < nrows) {
          int sdest = owner_in_blocks(c0, nranks, r);
          send_cols[sdest].push_back(r);
          ++buffered;
        }
      }
      std::vector<std::vector<int>> recv_cols;
      alltoallv_ints(g, send_cols, recv_cols);
      for (int q = 0; q < nranks; ++q) {
        send_cols[q].clear();
        for (int col : recv_cols[q]) {
          if (col >= c_beg && col < c_end) loc_e_ptr[(size_t)(col - c_beg + 1)]++;
        }
      }
      int loc_done = active ? 0 : 1, all_done = 0;
      MPI_Allreduce(&loc_done, &all_done, 1, MPI_INT, MPI_MIN, c);
      if (all_done) break;
    }
  }

  for (int le = 0; le < loc_c; ++le) loc_e_ptr[(size_t)le + 1] += loc_e_ptr[(size_t)le];
  std::vector<int> loc_e_pins((size_t)loc_e_ptr[(size_t)loc_c]);
  {
    std::vector<int64_t> fill = loc_e_ptr;
    FastLineReader reader(path);
    bool active = open_window_reader(reader);
    std::string line;
    std::vector<std::vector<int>> send_pairs(nranks);
    while (true) {
      int64_t buffered = 0;
      while (active && buffered < kBatchThresholdInts) {
        if (reader.byte_offset() >= b_hi || !reader.next_line(line)) {
          active = false;
          break;
        }
        if (line.empty() || line[0] == '%') continue;
        const char* p = line.c_str();
        int r = 0, col = 0;
        if (!parse_next_int(p, r) || !parse_next_int(p, col)) continue;
        --r;
        --col;
        if (r < 0 || r >= nrows || col < 0 || col >= ncols) continue;
        int dest = owner_in_blocks(c0, nranks, col);
        send_pairs[dest].push_back(col);
        send_pairs[dest].push_back(r);
        buffered += 2;
        if (symmetric && r != col && r < ncols && col < nrows) {
          int sdest = owner_in_blocks(c0, nranks, r);
          send_pairs[sdest].push_back(r);
          send_pairs[sdest].push_back(col);
          buffered += 2;
        }
      }
      std::vector<std::vector<int>> recv_pairs;
      alltoallv_ints(g, send_pairs, recv_pairs);
      for (int q = 0; q < nranks; ++q) {
        send_pairs[q].clear();
        const auto& buf = recv_pairs[q];
        for (size_t i = 0; i + 1 < buf.size(); i += 2) {
          int col = buf[i], row = buf[i + 1];
          if (col >= c_beg && col < c_end) {
            loc_e_pins[(size_t)fill[(size_t)(col - c_beg)]++] = row;
          }
        }
      }
      int loc_done = active ? 0 : 1, all_done = 0;
      MPI_Allreduce(&loc_done, &all_done, 1, MPI_INT, MPI_MIN, c);
      if (all_done) break;
    }
  }
  g.ints_sent = 0;
  g.intra_node_ints = 0;
  g.inter_node_ints = 0;
  g.inter_node_bytes = 0;
  g.intra_node_msgs = 0;
  g.inter_node_msgs = 0;
  g.alltoall_rounds = 0;

  assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins);
  return g;
}

namespace {

void rmat_pair(std::mt19937_64& rng, int scale, int& u, int& v) {
  const double a = 0.57, b = 0.19, c = 0.19;
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  u = v = 0;
  for (int bit = scale - 1; bit >= 0; --bit) {
    double x = unif(rng);
    if (x < a) {
    } else if (x < a + b) {
      v |= 1 << bit;
    } else if (x < a + b + c) {
      u |= 1 << bit;
    } else {
      u |= 1 << bit;
      v |= 1 << bit;
    }
  }
}

int64_t per_rank_ram_budget_bytes(int nranks) {
  long pages = ::sysconf(_SC_PHYS_PAGES);
  long page_sz = ::sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_sz > 0) {
    int64_t node_ram = (int64_t)pages * (int64_t)page_sz;
    return std::max<int64_t>(2LL << 30, (node_ram * 3 / 4) / std::max(1, nranks));
  }
  return 2LL << 30;
}

}  // namespace

DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks, bool fanout,
                    int hub_cap, int* fit, MPI_Comm comm) {
  DistGraph g;
  g.comm = comm;
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.node_size = 4;
  g.fanout = fanout;
  if (scale < 1) scale = 1;
  if (scale > 28) scale = 28;
  int64_t n64 = 1LL << scale;
  int64_t est = n64 * 32 + (n64 / std::max(1, nranks)) * (int64_t)std::max(1, avg) * 24;
  int64_t budget = per_rank_ram_budget_bytes(nranks);
  if (n64 > (int64_t)INT_MAX || est > budget) {
    if (fit) *fit = 0;
    g.n = 0;
    g.v0.assign(nranks + 1, 0);
    return g;
  }
  if (fit) *fit = 1;
  int n = (int)n64;
  g.n = n;
  g.nnets = n;
  g.v0 = block_starts(n, nranks);
  g.vw.assign(n, 1);
  g.alloc_net_meta(n, nranks, true);

  const std::vector<int>& c0 = g.v0;
  const int c_beg = c0[rank], c_end = c0[rank + 1];
  const int loc_c = std::max(0, c_end - c_beg);

  int64_t each = std::max<int64_t>(1, n64 * std::max(1, avg) / nranks);
  std::mt19937_64 rng(seed + (uint64_t)rank * 0x9e3779b97f4a7c15ull);
  std::vector<std::vector<int>> send(nranks);
  for (int64_t i = 0; i < each; ++i) {
    int u, v;
    rmat_pair(rng, scale, u, v);
    if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
    int dest = owner_in_blocks(c0, nranks, v);
    send[dest].push_back(v);
    send[dest].push_back(u);
  }
  std::vector<std::vector<int>> recv;
  alltoallv_ints(g, send, recv);
  std::vector<std::vector<int>>().swap(send);

  std::vector<int64_t> loc_e_ptr((size_t)loc_c + 1, 0);
  for (int q = 0; q < nranks; ++q) {
    const auto& buf = recv[q];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int col = buf[i];
      if (col >= c_beg && col < c_end) loc_e_ptr[(size_t)(col - c_beg + 1)]++;
    }
  }
  for (int le = 0; le < loc_c; ++le) loc_e_ptr[(size_t)le + 1] += loc_e_ptr[(size_t)le];
  std::vector<int> loc_e_pins((size_t)loc_e_ptr[(size_t)loc_c]);
  {
    std::vector<int64_t> fill = loc_e_ptr;
    for (int q = 0; q < nranks; ++q) {
      const auto& buf = recv[q];
      for (size_t i = 0; i + 1 < buf.size(); i += 2) {
        int col = buf[i], row = buf[i + 1];
        if (col >= c_beg && col < c_end) {
          loc_e_pins[(size_t)fill[(size_t)(col - c_beg)]++] = row;
        }
      }
      std::vector<int>().swap(recv[q]);
    }
  }
  std::vector<std::vector<int>>().swap(recv);

  assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins);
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

DistGraph make_random(int n, int avg, uint64_t seed, int rank, int nranks, bool fanout,
                      int hub_cap, MPI_Comm comm) {
  CSR csr = gen_random_uniform(std::max(2, n), std::max(1, avg), (unsigned)seed);
  Hypergraph h = build_hypergraph(csr);
  return slice_hypergraph(h, rank, nranks, fanout, hub_cap, comm);
}

void apply_weights(DistGraph& g, uint64_t seed, bool random_weights) {
  if (!random_weights) return;
  for (int v = 0; v < g.n; ++v) {
    uint64_t x = (uint64_t)v * 0x9e3779b97f4a7c15ull ^ seed;
    g.vw[v] = 1 + (int)((mix64(x) & 0x7fffffff) % 100);
  }
}

int64_t total_weight(const DistGraph& g) {
  int64_t s = 0;
  for (int w : g.vw) s += w;
  return s;
}

int c_max_of(int64_t total_w) {
  int by_core = (int)(total_w / 320);
  int by_slack = (int)(0.02 * (double)total_w);
  return std::max(2, std::max(by_core, by_slack));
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
  trim_host_heap();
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

  if (g.gpu_contract && spans.size() > 4096) {
    const int nsp = (int)spans.size();
    std::vector<uint64_t> keys((size_t)nsp);
    std::vector<uint32_t> vals((size_t)nsp);
    for (int i = 0; i < nsp; ++i) {
      uint64_t lbits = (uint64_t)std::min(spans[(size_t)i].len, 65535);
      uint64_t hmix = (spans[(size_t)i].h ^ (spans[(size_t)i].h >> 16)) & 0xffffffffffffULL;
      keys[(size_t)i] = (lbits << 48) | hmix;
      vals[(size_t)i] = (uint32_t)i;
    }
    if (dist_cuda_sort_u64_u32(nsp, keys.data(), vals.data())) {
      std::vector<DedupSpan> sorted_spans((size_t)nsp);
      for (int i = 0; i < nsp; ++i) sorted_spans[(size_t)i] = spans[(size_t)vals[(size_t)i]];
      spans.swap(sorted_spans);
      const int* base = out.arena.data();
      for (int i = 0; i < nsp;) {
        int j = i + 1;
        while (j < nsp && keys[(size_t)j] == keys[(size_t)i]) j++;
        if (j - i > 1) {
          std::sort(spans.begin() + i, spans.begin() + j,
                    [base](const DedupSpan& a, const DedupSpan& b) {
                      if (a.len != b.len) return a.len < b.len;
                      if (a.h != b.h) return a.h < b.h;
                      return std::lexicographical_compare(base + a.off, base + a.off + a.len,
                                                          base + b.off, base + b.off + b.len);
                    });
        }
        i = j;
      }
      keys.clear();
      vals.clear();
      goto dedup_sorted_done;
    }
  }

  {
    const int* base = out.arena.data();
    std::sort(spans.begin(), spans.end(), [base](const DedupSpan& a, const DedupSpan& b) {
      if (a.len != b.len) return a.len < b.len;
      if (a.h != b.h) return a.h < b.h;
      return std::lexicographical_compare(base + a.off, base + a.off + a.len,
                                          base + b.off, base + b.off + b.len);
    });
  }

dedup_sorted_done:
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

void rebuild_incidence_from_nets(DistGraph& g) {
  g.slot_idx.reset();
  int rank = g.rank;
  int loc = std::max(0, g.v0[rank + 1] - g.v0[rank]);
  int v_lo = g.v0[rank], v_hi = g.v0[rank + 1];
  const bool try_gpu_inc = g.gpu_contract && loc >= 2048;
  std::vector<int> deg(try_gpu_inc ? 0 : (size_t)loc, 0);
  std::vector<std::vector<int>> ship(g.nranks);
  size_t loc_pairs_est = 0;
  auto count_or_ship = [&](int e, IntSpan pins) {
    for (int v : pins) {
      if (v < 0 || v >= g.n) continue;
      int dest = block_owner(g, v);
      if (dest == rank) {
        if (v >= v_lo && v < v_hi) {
          if (try_gpu_inc) loc_pairs_est++;
          else deg[(size_t)(v - v_lo)]++;
        }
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

  if (try_gpu_inc) {
    size_t rem_pairs = 0;
    for (int r = 0; r < g.nranks; ++r) rem_pairs += recv[r].size() / 2;
    std::vector<uint64_t> pairs;
    pairs.reserve(loc_pairs_est + rem_pairs);
    auto push_local = [&](int e, IntSpan pins) {
      for (int v : pins) {
        if (v >= v_lo && v < v_hi) {
          pairs.push_back(((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e);
        }
      }
    };
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) push_local(g.owned_ids[i], g.owned_span(i));
    for (int i = 0; i < (int)g.hub_ids.size(); ++i)
      push_local(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});
    for (int r = 0; r < g.nranks; ++r) {
      const auto& buf = recv[r];
      for (size_t i = 0; i + 1 < buf.size(); i += 2) {
        int v = buf[i], e = buf[i + 1];
        if (v >= v_lo && v < v_hi) {
          pairs.push_back(((uint64_t)(uint32_t)(v - v_lo) << 32) | (uint32_t)e);
        }
      }
      std::vector<int>().swap(recv[r]);
    }
    std::vector<std::vector<int>>().swap(recv);
    if (dist_cuda_build_inc_from_pairs(loc, (int64_t)pairs.size(), pairs.data(),
                                       g.inc_ptr, g.inc_data)) {
      return;
    }
    // Fallback to CPU CSR construction from `pairs` without extra alltoallv.
    deg.assign((size_t)loc, 0);
    for (uint64_t kv : pairs) deg[(size_t)(uint32_t)(kv >> 32)]++;
    g.inc_ptr.assign((size_t)loc + 1, 0);
    for (int lv = 0; lv < loc; ++lv) g.inc_ptr[(size_t)lv + 1] = g.inc_ptr[(size_t)lv] + deg[(size_t)lv];
    std::vector<int>().swap(deg);
    std::vector<int64_t> cur = g.inc_ptr;
    g.inc_data.resize((size_t)g.inc_ptr[(size_t)loc]);
    for (uint64_t kv : pairs) {
      uint32_t lv = (uint32_t)(kv >> 32);
      int e = (int)(uint32_t)(kv & 0xffffffffULL);
      g.inc_data[(size_t)cur[(size_t)lv]++] = e;
    }
    std::vector<uint64_t>().swap(pairs);
    std::vector<int64_t>().swap(cur);
    goto finish_cpu_inc_sort;
  }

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

finish_cpu_inc_sort:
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

DistGraph remap_graph(const DistGraph& g, const std::vector<int>& map, int n_new,
                      const std::vector<int>& v0_new, const std::vector<int>& vw_new,
                      bool build_inc) {
  DistGraph o;
  o.n = n_new;
  o.nnets = g.nnets;
  o.comm = g.comm;
  o.topo = g.topo;
  o.topo_agg = g.topo_agg;
  o.topo_dedup = g.topo_dedup;
  o.cuda_mpi = g.cuda_mpi;
  o.gpu_contract = g.gpu_contract;
  o.local_net_ids = g.local_net_ids;
  o.rma_a2a = g.rma_a2a;
  o.rank = g.rank;
  o.nranks = g.nranks;
  o.tau_net = g.tau_net;
  o.hub_cap = g.hub_cap;
  o.node_size = g.node_size;
  o.fanout = g.fanout;
  o.dist_net_meta = g.dist_net_meta;
  o.v0 = v0_new;
  o.vw = vw_new;
  const bool unit_w = g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w;
  o.alloc_net_meta(g.nnets, o.nranks, unit_w);
  if (!g.net_dir.active) {
    if (!unit_w) o.net_w = g.net_w;
    o.net_owner16 = g.net_owner16;
    o.net_owner32 = g.net_owner32;
  } else {
    int nr_g = std::max(1, g.nranks);
    for (int e = g.rank; e < g.nnets && e < o.nnets; e += nr_g) {
      o.set_net_own(e, g.net_dir.owner(e));
      o.set_net_wt(e, g.net_dir.weight(e));
    }
    for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
      int e = g.owned_ids[i];
      if (e >= 0 && e < o.nnets) {
        o.set_net_own(e, g.net_own(e));
        o.set_net_wt(e, g.net_wt(e));
      }
    }
    for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
      int e = g.hub_ids[i];
      if (e >= 0 && e < o.nnets) {
        o.set_net_own(e, g.net_own(e));
        o.set_net_wt(e, g.net_wt(e));
      }
    }
  }
  o.ints_sent = g.ints_sent;
  o.comm_ints = g.comm_ints;
  o.ghost_msgs = g.ghost_msgs;
  o.intra_node_ints = g.intra_node_ints;
  o.intra_node_msgs = g.intra_node_msgs;
  o.inter_node_ints = g.inter_node_ints;
  o.inter_node_bytes = g.inter_node_bytes;
  o.inter_node_msgs = g.inter_node_msgs;
  o.alltoall_rounds = g.alltoall_rounds;
  o.peak_bytes = g.peak_bytes;
  o.n_orig = g.n_orig > 0 ? g.n_orig : g.n;

  std::vector<int> local_size(g.nnets, 0);
  bool used_gpu_remap = false;
  if (g.gpu_contract && !g.owned_ids.empty()) {
    std::vector<int> new_len, tmp_dest, new_pins;
    std::vector<uint64_t> tmp_h;
    std::vector<int64_t> new_off;
    if (dist_cuda_remap_small_owned(
            g.n, n_new, g.nranks, g.rank, false, g.v0.data(), map.data(),
            (int)g.owned_ids.size(), g.owned_ptr.data(), g.owned_data.data(),
            new_len, tmp_h, tmp_dest, new_off, new_pins)) {
      used_gpu_remap = true;
      std::vector<int> fb;
      for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
        int e = g.owned_ids[(size_t)i];
        int nl = new_len[(size_t)i];
        if (nl == 0) continue;
        if (nl > 0) {
          local_size[(size_t)e] = nl;
          o.set_net_sz_sharded(e, nl, false);
          o.append_owned_net(e, new_pins.data() + new_off[(size_t)i], nl);
        } else {
          // Fallback for >64-pin owned nets using reusable scratch vector `fb`.
          fb.clear();
          for (int v : g.owned_span(i)) {
            if (v < 0 || v >= (int)map.size()) continue;
            int m = map[v];
            if (m >= 0 && m < n_new) fb.push_back(m);
          }
          unique_sorted(fb);
          if ((int)fb.size() <= 1) continue;
          local_size[(size_t)e] = (int)fb.size();
          o.set_net_sz_sharded(e, (int)fb.size(), false);
          o.append_owned_net(e, fb.data(), (int)fb.size());
        }
      }
    }
  }
  if (!used_gpu_remap) {
    // Reusable scratch buffer eliminates millions of per-net heap vector allocations on CPU.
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
    if (o.dist_net_meta) enable_dist_net_meta(o);
    if (o.local_net_ids) rebuild_local_net_meta(o);
  }
  note_peak(o);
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
  if (!g.net_dir.active) {
    for (int e = 0; e < g.nnets; ++e) {
      if (g.is_sharded(e) && g.net_sz(e) > 1) {
        hub_old_to_new[e] = total_owned + total_hubs++;
        glob_hub_list.push_back(e);
      }
    }
  } else {
    std::vector<int> loc_hubs;
    for (int e = rank; e < g.nnets; e += nr) {
      if (g.net_dir.sharded(e) && g.net_dir.size(e) > 1) loc_hubs.push_back(e);
    }
    allgatherv_ints_comm(g.comm, loc_hubs, glob_hub_list);
    std::sort(glob_hub_list.begin(), glob_hub_list.end());
    for (int e : glob_hub_list) {
      if (e >= 0 && e < g.nnets && hub_old_to_new[e] < 0) hub_old_to_new[e] = total_owned + total_hubs++;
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
  trim_host_heap();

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
    if (!g.dist_net_meta && !g.net_dir.active) {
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
    } else {
      std::vector<int> loc_hmeta;
      for (int oe : g.hub_ids) {
        if (oe >= 0 && oe < g.nnets && hub_old_to_new[oe] >= 0) {
          loc_hmeta.push_back(hub_old_to_new[oe]);
          loc_hmeta.push_back(g.net_wt(oe));
          loc_hmeta.push_back(g.net_sz(oe));
          loc_hmeta.push_back(g.net_own(oe));
        }
      }
      std::vector<int> all_hmeta;
      if (nr > 1) allgatherv_ints_comm(g.comm, loc_hmeta, all_hmeta);
      else all_hmeta.swap(loc_hmeta);
      for (size_t i = 0; i + 3 < all_hmeta.size(); i += 4) {
        int ne = all_hmeta[i];
        if (ne >= total_owned && ne < nnets_new) {
          new_w[ne] = all_hmeta[i + 1];
          new_sz_sh[ne] = ((uint32_t)std::max(0, all_hmeta[i + 2]) & 0x7fffffffu) | 0x80000000u;
          set_new_own(ne, all_hmeta[i + 3]);
        }
      }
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

  g.net_dir.clear();
  g.nnets = nnets_new;
  g.unit_net_w = false;
  g.net_w.swap(new_w);
  g.net_size_sharded.swap(new_sz_sh);
  g.net_owner16.swap(new_own16);
  g.net_owner32.swap(new_own32);
  g.compress_net_w();

  rebuild_incidence_from_nets(g);
  if (g.dist_net_meta) enable_dist_net_meta(g);
  if (g.local_net_ids) rebuild_local_net_meta(g);
  g.g_ptr.clear();
  g.g0_flat.clear();
  g.g1_flat.clear();
  g.owned_sig0.assign(g.owned_ids.size(), 0);
  g.owned_sig1.assign(g.owned_ids.size(), 0);
  g.hub_sig0.assign(g.hub_ids.size(), 0);
  g.hub_sig1.assign(g.hub_ids.size(), 0);
  note_peak(g);
}

namespace {

LocalNetSlotIndex build_local_net_slot_index(const DistGraph& g, int loc) {
  LocalNetSlotIndex idx;
  if (g.loc_meta.active) {
    idx.use_local = true;
    const int m = g.loc_meta.n_loc;
    idx.net_ptr.assign((size_t)m + 1, 0);
    for (int li = 0; li < loc; ++li) {
      for (int le : g.loc_span(li)) {
        if (le >= 0 && le < m) idx.net_ptr[(size_t)le + 1]++;
      }
    }
    for (int le = 0; le < m; ++le) idx.net_ptr[(size_t)le + 1] += idx.net_ptr[(size_t)le];
    int64_t total_slots = idx.net_ptr.empty() ? 0 : idx.net_ptr.back();
    idx.slot_li.resize((size_t)total_slots);
    idx.slot_j.resize((size_t)total_slots);
    std::vector<int> cursor(idx.net_ptr.begin(), idx.net_ptr.end() - 1);
    for (int li = 0; li < loc; ++li) {
      auto sp = g.loc_span(li);
      for (int j = 0; j < (int)sp.size(); ++j) {
        int le = sp[j];
        if (le < 0 || le >= m) continue;
        int p = cursor[(size_t)le]++;
        idx.slot_li[(size_t)p] = li;
        idx.slot_j[(size_t)p] = j;
      }
    }
    return idx;
  }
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
  std::vector<int> cursor(idx.net_ptr.begin(), idx.net_ptr.end() - 1);
  for (int li = 0; li < loc; ++li) {
    auto sp = g.inc_span(li);
    for (int j = 0; j < (int)sp.size(); ++j) {
      int e = sp[j];
      if (e < 0 || e >= g.nnets) continue;
      int p = cursor[(size_t)e]++;
      idx.slot_li[(size_t)p] = li;
      idx.slot_j[(size_t)p] = j;
    }
  }
  return idx;
}

void apply_slot_net(DistGraph& g, const LocalNetSlotIndex& idx, int e, uint8_t n0, uint8_t n1) {
  int slot_id = idx.use_local ? g.loc_meta.find_loc(e) : e;
  if (slot_id < 0 || slot_id + 1 >= (int)idx.net_ptr.size()) return;
  for (int p = idx.net_ptr[(size_t)slot_id]; p < idx.net_ptr[(size_t)slot_id + 1]; ++p) {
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
                              std::vector<std::vector<int>>& ship,
                              std::vector<NetMsg>& mcasts) {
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
    // sig starts at zero, so a first call on a nonempty net must count as a
    // crossing even when the saturated value is still zero.
    bool cross = (o0 != n0) || (o1 != n1) ||
                 (g.owned_sig0[i] == 0 && g.owned_sig1[i] == 0 && (s0 + s1) > 0);
    bool exact_changed = g.owned_sig0[i] != s0 || g.owned_sig1[i] != s1;
    g.owned_sig0[i] = s0;
    g.owned_sig1[i] = s1;
    if (slack_filter ? !cross : !exact_changed && !cross) continue;

    std::vector<char> seen(g.nranks, 0);
    if (g.topo_dedup) {
      NetMsg msg;
      msg.key = e;
      msg.payload = {e, (int)n0, (int)n1};
      for (int v : op) {
        int d = block_owner(g, v);
        if (d < 0 || d >= g.nranks || seen[d]) continue;
        seen[d] = 1;
        msg.dest_ranks.push_back(d);
        g.ghost_msgs++;
      }
      if (!msg.dest_ranks.empty()) mcasts.push_back(std::move(msg));
    } else {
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
  if (need_ghost_alloc || (int)g.g0_flat.size() != (g.g_ptr.empty() ? 0 : g.g_ptr.back())) {
    g.g_ptr.assign((size_t)loc + 1, 0);
    for (int i = 0; i < loc; ++i) g.g_ptr[i + 1] = g.g_ptr[i] + (int)g.inc_span(i).size();
    g.g0_flat.assign((size_t)g.g_ptr[loc], 255);
    g.g1_flat.assign((size_t)g.g_ptr[loc], 255);
  }
  if (g.owned_sig0.size() != g.owned_ids.size()) {
    g.owned_sig0.assign(g.owned_ids.size(), 0);
    g.owned_sig1.assign(g.owned_ids.size(), 0);
  }
  auto sat = [&](int c) { return (uint8_t)std::min(cap, std::max(0, c)); };

  if (!g.slot_idx || g.slot_idx->use_local != g.loc_meta.active) {
    g.slot_idx = std::make_shared<LocalNetSlotIndex>(build_local_net_slot_index(g, loc));
  }
  const LocalNetSlotIndex& idx = *g.slot_idx;
  std::vector<int> uniq_hubs, sum0, sum1;
  reduce_sharded_hub_counts(g, uniq_hubs, sum0, sum1);

  std::vector<std::vector<int>> ship(g.nranks);
  std::vector<NetMsg> mcasts;
  pack_owned_ghost_updates(g, cap, slack_filter, ship, mcasts);

  // Sharded crossings: every rank already has the summed counts. Compare against first slot.
  const int nh = (int)g.hub_ids.size();
  for (int i = 0; i < nh; ++i) {
    int e = g.hub_ids[i];
    int slot_id = idx.use_local ? g.loc_meta.hub_loc[(size_t)i] : e;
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
  if (g.topo_dedup) alltoallv_net_multicast(g, mcasts, recv);
  else alltoallv_ints(g, ship, recv);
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

int ghost_gain(const DistGraph& g, int v) {
  if (v < g.v0[g.rank] || v >= g.v0[g.rank + 1]) return 0;
  int li = v - g.v0[g.rank];
  int p = (v < (int)g.part.size() && g.part[v]) ? 1 : 0;
  int gain = 0;
  auto sp = g.loc_span(li);
  for (int j = 0; j < (int)sp.size(); ++j) {
    int le = sp[j];
    if (!g.has_ghost_slot(li, j)) continue;
    int s0 = g.ghost0(li, j), s1 = g.ghost1(li, j);
    if (s0 == 255 || s1 == 255) continue;
    int w = g.loc_net_wt(le);
    if (p == 0) {
      if (s0 == 1) gain += w;
      if (s1 == 0) gain -= w;
    } else {
      if (s1 == 1) gain += w;
      if (s0 == 0) gain -= w;
    }
  }
  return gain;
}

int64_t global_pins(const DistGraph& g) {
  int64_t s = 0;
  if (g.net_dir.active) {
    for (uint32_t pk : g.net_dir.home_sz_sh) {
      int z = (int)(pk & 0x7fffffffu);
      if (z > 1) s += z;
    }
    long long loc = (long long)s, tot = 0;
    if (g.nranks > 1) MPI_Allreduce(&loc, &tot, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
    else tot = loc;
    return (int64_t)tot;
  }
  for (uint32_t pk : g.net_size_sharded) {
    int z = (int)(pk & 0x7fffffffu);
    if (z > 1) s += z;
  }
  return s;
}

void band_of(const DistGraph& g, int& cut_nets, int64_t& band_pins, int64_t& band_bytes) {
  int local_cut = 0;
  int64_t local_pins = 0;
  auto acc = [&](int e, IntSpan pins, int sig0_e, int sig1_e, bool has_sig) {
    if (e < 0 || e >= g.nnets || g.net_sz(e) <= 1) return;
    int s0 = 0, s1 = 0;
    if (has_sig) {
      s0 = sig0_e;
      s1 = sig1_e;
    } else {
      for (int v : pins) {
        if (v < 0 || v >= (int)g.part.size()) continue;
        if (g.part[v]) s1++;
        else s0++;
      }
    }
    if (s0 > 0 && s1 > 0) {
      local_cut++;
      local_pins += g.net_sz(e);
    }
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    bool has = i < (int)g.owned_sig0.size();
    acc(g.owned_ids[i], g.owned_span(i), has ? g.owned_sig0[i] : 0, has ? g.owned_sig1[i] : 0, has);
  }
  // Sharded cut nets: hub_sig is global. Count the net once, on the coordinator.
  for (int i = 0; i < (int)g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    if (g.net_own(e) != g.rank) continue;
    bool has = i < (int)g.hub_sig0.size();
    acc(e, IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()},
        has ? g.hub_sig0[i] : 0, has ? g.hub_sig1[i] : 0, has);
  }
  int cut = 0;
  int64_t pins = 0;
  MPI_Allreduce(&local_cut, &cut, 1, MPI_INT, MPI_SUM, g.comm);
  MPI_Allreduce(&local_pins, &pins, 1, MPI_LONG_LONG, MPI_SUM, g.comm);
  int local_verts = 0;
  for (int v = g.v0[g.rank]; v < g.v0[g.rank + 1]; ++v) {
    int li = v - g.v0[g.rank];
    bool on = false;
    int deg = g.inc_span(li).size();
    for (int j = 0; j < deg; ++j) {
      if (!g.has_ghost_slot(li, j)) continue;
      if (g.ghost0(li, j) != 255 && g.ghost0(li, j) > 0 && g.ghost1(li, j) > 0) {
        on = true;
        break;
      }
    }
    if (on) local_verts++;
  }
  int verts = 0;
  MPI_Allreduce(&local_verts, &verts, 1, MPI_INT, MPI_SUM, g.comm);
  cut_nets = cut;
  band_pins = pins;
  band_bytes = 4 * (pins + (int64_t)verts);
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
      MPI_Allreduce(local_mask.data(), all_mask.data(), S * words, MPI_UNSIGNED_LONG_LONG,
                    MPI_BOR, g.comm);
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

int distributed_connectivity(const DistGraph& g, int k) {
  return (int)eval_cut_metric(g, k, false, 1);
}

int64_t distributed_comm_volume(const DistGraph& g, int k) {
  return eval_cut_metric(g, k, true, 1);
}

int64_t distributed_inter_node_volume(const DistGraph& g, int k, int node_size) {
  int ns = std::max(1, node_size);
  if (k <= ns) return 0;
  return eval_cut_metric(g, k, true, ns);
}

void bipartite_bin_stats(const DistGraph& g, int64_t& bins_thread, int64_t& bins_warp,
                         int64_t& bins_cta, int64_t& max_cta_pins) {
  long long loc[3] = {0, 0, 0};
  long long loc_max = 0;
  auto acc_sz = [&](long long sz) {
    if (sz <= 1) return;
    if (sz <= 8) loc[0]++;
    else if (sz <= 32) loc[1]++;
    else loc[2]++;
    if (sz > loc_max) loc_max = sz;
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) acc_sz((long long)g.owned_span(i).size());
  for (const auto& pins : g.hub_pins) acc_sz((long long)pins.size());
  long long glob[3] = {0, 0, 0};
  long long glob_max = 0;
  MPI_Allreduce(loc, glob, 3, MPI_LONG_LONG, MPI_SUM, g.comm);
  MPI_Allreduce(&loc_max, &glob_max, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  bins_thread = (int64_t)glob[0];
  bins_warp = (int64_t)glob[1];
  bins_cta = (int64_t)glob[2];
  max_cta_pins = (int64_t)glob_max;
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

bool weights_balanced(const std::vector<int64_t>& w, int64_t total, int k, double eps) {
  if (k < 2 || total <= 0) return false;
  double avg = (double)total / (double)k;
  double cap = (1.0 + eps) * avg;
  for (int p = 0; p < k && p < (int)w.size(); ++p)
    if ((double)w[p] > cap + 1e-6) return false;
  return true;
}

uint64_t hash_part(const std::vector<int>& part) {
  uint64_t h = 1469598103934665603ull;
  for (int x : part) {
    h ^= (uint64_t)(uint32_t)x;
    h *= 1099511628211ull;
  }
  h ^= (uint64_t)part.size();
  h *= 1099511628211ull;
  return h;
}

void storage_stats(const DistGraph& g, int64_t& max_pins, int64_t& max_net_stored, int& hub_whole) {
  int64_t pins = 0, longest = 0;
  int whole = 0;
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) {
    int64_t s = (int64_t)g.owned_span(i).size();
    pins += s;
    if (s > longest) longest = s;
    int e = g.owned_ids[i];
    if (g.nranks > 1 && e >= 0 && e < g.nnets && g.net_sz(e) > g.hub_cap &&
        s == g.net_sz(e))
      whole = 1;
  }
  for (int i = 0; i < (int)g.hub_ids.size() && i < (int)g.hub_pins.size(); ++i) {
    int64_t s = (int64_t)g.hub_pins[i].size();
    pins += s;
    if (s > longest) longest = s;
    int e = g.hub_ids[i];
    if (g.nranks > 1 && e >= 0 && e < g.nnets && g.net_sz(e) > g.hub_cap &&
        s == g.net_sz(e))
      whole = 1;
  }
  int64_t gp = 0, gl = 0;
  int gw = 0;
  MPI_Allreduce(&pins, &gp, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  MPI_Allreduce(&longest, &gl, 1, MPI_LONG_LONG, MPI_MAX, g.comm);
  MPI_Allreduce(&whole, &gw, 1, MPI_INT, MPI_MAX, g.comm);
  max_pins = gp;
  max_net_stored = gl;
  hub_whole = gw;
}

DistGraph extract_subhypergraph_comm(const DistGraph& g, MPI_Comm sub_comm,
                                     const std::vector<int>& side, int bit,
                                     std::vector<int>& out_sub_to_orig) {
  int sub_rank = 0, sub_nranks = 1;
  MPI_Comm_rank(sub_comm, &sub_rank);
  MPI_Comm_size(sub_comm, &sub_nranks);

  std::vector<int> rank_bit(g.nranks, 0);
  MPI_Allgather(&bit, 1, MPI_INT, rank_bit.data(), 1, MPI_INT, g.comm);
  std::vector<int> grp[2];
  std::vector<int> rank_to_sub(g.nranks, 0);
  for (int r = 0; r < g.nranks; ++r) {
    int b = rank_bit[r] ? 1 : 0;
    rank_to_sub[r] = (int)grp[b].size();
    grp[b].push_back(r);
  }

  std::vector<int> sub_to_orig[2];
  std::vector<int> orig_to_sub[2];
  for (int b = 0; b < 2; ++b) orig_to_sub[b].assign(g.n, -1);
  for (int v = 0; v < g.n; ++v) {
    int b = (v < (int)side.size() && side[v] != 0) ? 1 : 0;
    orig_to_sub[b][v] = (int)sub_to_orig[b].size();
    sub_to_orig[b].push_back(v);
  }
  int my_b = bit ? 1 : 0;
  out_sub_to_orig = sub_to_orig[my_b];

  // Count surviving pins per branch across all disjoint stored fragments on g.comm.
  std::vector<int> cnt[2];
  cnt[0].assign(g.nnets, 0);
  cnt[1].assign(g.nnets, 0);
  auto count_pins = [&](int e, IntSpan pins) {
    if (e < 0 || e >= g.nnets) return;
    for (int v : pins) {
      if (v < 0 || v >= g.n) continue;
      int b = (v < (int)side.size() && side[v] != 0) ? 1 : 0;
      cnt[b][e]++;
    }
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) count_pins(g.owned_ids[i], g.owned_span(i));
  for (int i = 0; i < (int)g.hub_ids.size(); ++i)
    count_pins(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});

  if (g.nnets > 0) {
    MPI_Allreduce(MPI_IN_PLACE, cnt[0].data(), g.nnets, MPI_INT, MPI_SUM, g.comm);
    MPI_Allreduce(MPI_IN_PLACE, cnt[1].data(), g.nnets, MPI_INT, MPI_SUM, g.comm);
  }

  std::vector<int> net_map[2];
  std::vector<int> rev_net[2];
  for (int b = 0; b < 2; ++b) {
    net_map[b].assign(g.nnets, -1);
    for (int e = 0; e < g.nnets; ++e) {
      if (cnt[b][e] >= 2) {
        net_map[b][e] = (int)rev_net[b].size();
        rev_net[b].push_back(e);
      }
    }
  }

  std::vector<int> v0_b[2];
  for (int b = 0; b < 2; ++b) {
    int nr = std::max(1, (int)grp[b].size());
    v0_b[b] = block_starts((int)sub_to_orig[b].size(), nr);
  }

  auto sub_block_owner = [&](int b, int u) -> int {
    int nr = (int)grp[b].size();
    if (nr <= 1) return 0;
    const auto& v0 = v0_b[b];
    int it = (int)(std::upper_bound(v0.begin(), v0.end(), u) - v0.begin()) - 1;
    return std::max(0, std::min(nr - 1, it));
  };

  std::vector<int> orig_w_vec, orig_own_vec;
  if (g.net_dir.active) {
    orig_w_vec.assign((size_t)g.nnets, 1);
    orig_own_vec.assign((size_t)g.nnets, 0);
    std::vector<int> loc_meta;
    int nr_g = std::max(1, g.nranks);
    for (int e = g.rank; e < g.nnets; e += nr_g) {
      if (cnt[0][(size_t)e] >= 2 || cnt[1][(size_t)e] >= 2) {
        loc_meta.push_back(e);
        loc_meta.push_back(g.net_dir.weight(e));
        loc_meta.push_back(g.net_dir.owner(e));
      }
    }
    std::vector<int> all_meta;
    allgatherv_ints_comm(g.comm, loc_meta, all_meta);
    for (size_t i = 0; i + 2 < all_meta.size(); i += 3) {
      int oe = all_meta[i];
      if (oe >= 0 && oe < g.nnets) {
        orig_w_vec[(size_t)oe] = all_meta[i + 1];
        orig_own_vec[(size_t)oe] = all_meta[i + 2];
      }
    }
  }

  auto net_coord_world = [&](int b, int orig_e, int sub_e) -> int {
    if (grp[b].empty()) return 0;
    int old_o = g.net_dir.active
                    ? ((orig_e >= 0 && orig_e < (int)orig_own_vec.size()) ? orig_own_vec[(size_t)orig_e] : 0)
                    : g.net_own(orig_e);
    if (old_o >= 0 && old_o < g.nranks && (rank_bit[old_o] ? 1 : 0) == b) return old_o;
    return grp[b][sub_e % (int)grp[b].size()];
  };

  std::vector<std::vector<int>> ship(g.nranks);
  auto emit_pins = [&](int orig_e, IntSpan pins) {
    if (orig_e < 0 || orig_e >= g.nnets) return;
    for (int v : pins) {
      if (v < 0 || v >= g.n) continue;
      int b = (v < (int)side.size() && side[v] != 0) ? 1 : 0;
      if (grp[b].empty()) continue;
      int sub_e = net_map[b][orig_e];
      if (sub_e < 0) continue;
      int u = orig_to_sub[b][v];
      bool shard = g.fanout && cnt[b][orig_e] > g.hub_cap;
      int dest = shard ? grp[b][sub_block_owner(b, u)] : net_coord_world(b, orig_e, sub_e);
      ship[dest].push_back(sub_e);
      ship[dest].push_back(u);
    }
  };
  for (int i = 0; i < (int)g.owned_ids.size(); ++i) emit_pins(g.owned_ids[i], g.owned_span(i));
  for (int i = 0; i < (int)g.hub_ids.size(); ++i)
    emit_pins(g.hub_ids[i], IntSpan{g.hub_pins[i].data(), g.hub_pins[i].size()});

  std::vector<std::vector<int>> recv;
  DistGraph tmp = g;
  alltoallv_ints(tmp, ship, recv);

  DistGraph o;
  o.comm = sub_comm;
  o.rank = sub_rank;
  o.nranks = sub_nranks;
  o.n = (int)sub_to_orig[my_b].size();
  o.nnets = (int)rev_net[my_b].size();
  o.tau_net = g.tau_net;
  o.hub_cap = g.hub_cap;
  o.node_size = g.node_size;
  o.fanout = g.fanout;
  o.dist_net_meta = g.dist_net_meta;
  o.topo = g.topo;
  o.topo_agg = g.topo_agg;
  o.topo_dedup = g.topo_dedup;
  o.gpu_contract = g.gpu_contract;
  o.ints_sent = tmp.ints_sent;
  o.comm_ints = tmp.comm_ints;
  o.ghost_msgs = tmp.ghost_msgs;
  o.intra_node_ints = tmp.intra_node_ints;
  o.intra_node_msgs = tmp.intra_node_msgs;
  o.inter_node_ints = tmp.inter_node_ints;
  o.inter_node_bytes = tmp.inter_node_bytes;
  o.inter_node_msgs = tmp.inter_node_msgs;
  o.alltoall_rounds = tmp.alltoall_rounds;
  o.peak_bytes = g.peak_bytes;
  if (o.nranks > 1) init_topo_comms(o, o.node_size, o.topo_agg, o.topo_dedup);

  o.v0 = block_starts(o.n, o.nranks);
  o.vw.resize(o.n);
  for (int u = 0; u < o.n; ++u) o.vw[u] = g.vw[sub_to_orig[my_b][u]];
  o.n_orig = g.n_orig > 0 ? g.n_orig : g.n;

  o.alloc_net_meta(o.nnets, o.nranks, g.net_dir.active ? g.net_dir.unit_w : g.unit_net_w);
  for (int sub_e = 0; sub_e < o.nnets; ++sub_e) {
    int orig_e = rev_net[my_b][sub_e];
    int ow = g.net_dir.active
                 ? ((orig_e >= 0 && orig_e < (int)orig_w_vec.size()) ? orig_w_vec[(size_t)orig_e] : 1)
                 : g.net_wt(orig_e);
    int osz = cnt[my_b][orig_e];
    int wc = net_coord_world(my_b, orig_e, sub_e);
    o.set_net_wt(sub_e, ow);
    o.set_net_own(sub_e, rank_to_sub[wc]);
    o.set_net_sz_sharded(sub_e, osz, o.fanout && osz > o.hub_cap);
  }
  o.compress_net_w();
  std::vector<int>().swap(orig_w_vec);
  std::vector<int>().swap(orig_own_vec);

  std::vector<std::unordered_map<int, int>> oix_unused;
  (void)oix_unused;
  std::unordered_map<int, int> oix, hix;
  std::vector<std::vector<int>> tmp_owned;
  for (int r = 0; r < g.nranks; ++r) {
    const auto& buf = recv[r];
    for (size_t i = 0; i + 1 < buf.size(); i += 2) {
      int sub_e = buf[i], u = buf[i + 1];
      if (sub_e < 0 || sub_e >= o.nnets || u < 0 || u >= o.n) continue;
      if (o.is_sharded(sub_e)) {
        auto it = hix.find(sub_e);
        if (it == hix.end()) {
          hix[sub_e] = (int)o.hub_ids.size();
          o.hub_ids.push_back(sub_e);
          o.hub_pins.push_back({u});
        } else {
          o.hub_pins[it->second].push_back(u);
        }
      } else {
        auto it = oix.find(sub_e);
        if (it == oix.end()) {
          oix[sub_e] = (int)o.owned_ids.size();
          o.owned_ids.push_back(sub_e);
          tmp_owned.push_back({u});
        } else {
          tmp_owned[it->second].push_back(u);
        }
      }
    }
  }
  o.owned_ptr.assign(1, 0);
  for (auto& p : tmp_owned) {
    unique_sorted(p);
    o.owned_data.insert(o.owned_data.end(), p.begin(), p.end());
    o.owned_ptr.push_back((int64_t)o.owned_data.size());
  }
  o.owned_data.shrink_to_fit();
  for (auto& p : o.hub_pins) unique_sorted(p);
  finish_slice(o);
  return o;
}

namespace {

void flatten_jagged_pins(std::vector<std::vector<int>>& src, std::vector<int64_t>& off,
                         std::vector<int>& data) {
  off.resize(src.size() + 1);
  int64_t tot = 0;
  for (size_t i = 0; i < src.size(); ++i) {
    off[i] = tot;
    tot += (int64_t)src[i].size();
  }
  off[src.size()] = tot;
  data.resize((size_t)tot);
  for (size_t i = 0; i < src.size(); ++i) {
    if (!src[i].empty()) {
      std::copy(src[i].begin(), src[i].end(), data.begin() + (ptrdiff_t)off[i]);
    }
  }
  std::vector<std::vector<int>>().swap(src);
}

void expand_jagged_pins(std::vector<int64_t>& off, std::vector<int>& data,
                        std::vector<std::vector<int>>& dst) {
  size_t m = off.empty() ? 0 : off.size() - 1;
  dst.assign(m, {});
  for (size_t i = 0; i < m; ++i) {
    int64_t b = off[i], e = off[i + 1];
    if (e > b) dst[i].assign(data.begin() + (ptrdiff_t)b, data.begin() + (ptrdiff_t)e);
  }
  std::vector<int64_t>().swap(off);
  std::vector<int>().swap(data);
}

bool all_unit_ints(const std::vector<int>& v, int expected_n) {
  if ((int)v.size() != expected_n) return false;
  for (int x : v) {
    if (x != 1) return false;
  }
  return true;
}

}  // namespace

CompactDistGraph compact_dist_graph(DistGraph&& g) {
  CompactDistGraph cg;
  cg.n = g.n;
  cg.n_orig = g.n_orig;
  cg.nnets = g.nnets;
  cg.rank = g.rank;
  cg.nranks = g.nranks;
  cg.comm = g.comm;
  cg.topo = std::move(g.topo);
  cg.tau_net = g.tau_net;
  cg.hub_cap = g.hub_cap;
  cg.node_size = g.node_size;
  cg.topo_agg = g.topo_agg;
  cg.topo_dedup = g.topo_dedup;
  cg.cuda_mpi = g.cuda_mpi;
  cg.gpu_contract = g.gpu_contract;
  cg.local_net_ids = g.local_net_ids;
  cg.rma_a2a = g.rma_a2a;
  cg.fanout = g.fanout;
  cg.dist_net_meta = g.dist_net_meta;
  cg.ints_sent = g.ints_sent;
  cg.comm_ints = g.comm_ints;
  cg.intra_node_ints = g.intra_node_ints;
  cg.inter_node_ints = g.inter_node_ints;
  cg.inter_node_bytes = g.inter_node_bytes;
  cg.intra_node_msgs = g.intra_node_msgs;
  cg.inter_node_msgs = g.inter_node_msgs;
  cg.alltoall_rounds = g.alltoall_rounds;
  cg.ghost_msgs = g.ghost_msgs;
  cg.peak_bytes = g.peak_bytes;

  cg.v0 = std::move(g.v0);
  if (all_unit_ints(g.vw, g.n)) {
    cg.unit_vw = true;
    std::vector<int>().swap(g.vw);
  } else {
    cg.vw = std::move(g.vw);
  }
  g.compress_net_w();
  cg.unit_net_w = g.unit_net_w;
  cg.net_w = std::move(g.net_w);
  cg.net_size_sharded = std::move(g.net_size_sharded);
  cg.net_owner16 = std::move(g.net_owner16);
  cg.net_owner32 = std::move(g.net_owner32);
  cg.net_dir = std::move(g.net_dir);
  if (cg.net_dir.active) cg.net_dir.clear_cache();

  bool contig_owned = !g.owned_ids.empty();
  int base_id = contig_owned ? g.owned_ids[0] : -1;
  for (size_t i = 1; contig_owned && i < g.owned_ids.size(); ++i) {
    if (g.owned_ids[i] != base_id + (int)i) contig_owned = false;
  }
  if (contig_owned) {
    cg.owned_id_base = base_id;
    cg.owned_id_count = (int)g.owned_ids.size();
    std::vector<int>().swap(g.owned_ids);
  } else {
    cg.owned_ids = std::move(g.owned_ids);
  }

  if (!g.owned_ptr.empty() && g.owned_ptr.back() <= (int64_t)UINT32_MAX) {
    cg.owned_off32.resize(g.owned_ptr.size());
    for (size_t i = 0; i < g.owned_ptr.size(); ++i) cg.owned_off32[i] = (uint32_t)g.owned_ptr[i];
    std::vector<int64_t>().swap(g.owned_ptr);
  } else {
    cg.owned_off = std::move(g.owned_ptr);
  }
  cg.owned_data = std::move(g.owned_data);
  cg.hub_ids = std::move(g.hub_ids);
  flatten_jagged_pins(g.hub_pins, cg.hub_off, cg.hub_data);
  if (!cg.hub_off.empty() && cg.hub_off.back() <= (int64_t)UINT32_MAX) {
    cg.hub_off32.resize(cg.hub_off.size());
    for (size_t i = 0; i < cg.hub_off.size(); ++i) cg.hub_off32[i] = (uint32_t)cg.hub_off[i];
    std::vector<int64_t>().swap(cg.hub_off);
  }

  // Release rebuildable host incidence, ghost, community, and partition caches.
  g.clear_inc_and_ghosts();
  std::vector<int>().swap(g.owned_sig0);
  std::vector<int>().swap(g.owned_sig1);
  std::vector<int>().swap(g.hub_sig0);
  std::vector<int>().swap(g.hub_sig1);
  std::vector<int>().swap(g.comm_id);
  std::vector<int>().swap(g.part);
  return cg;
}

DistGraph restore_dist_graph(CompactDistGraph&& cg) {
  DistGraph g;
  g.n = cg.n;
  g.n_orig = cg.n_orig;
  g.nnets = cg.nnets;
  g.rank = cg.rank;
  g.nranks = cg.nranks;
  g.comm = cg.comm;
  g.topo = std::move(cg.topo);
  g.tau_net = cg.tau_net;
  g.hub_cap = cg.hub_cap;
  g.node_size = cg.node_size;
  g.topo_agg = cg.topo_agg;
  g.topo_dedup = cg.topo_dedup;
  g.cuda_mpi = cg.cuda_mpi;
  g.gpu_contract = cg.gpu_contract;
  g.local_net_ids = cg.local_net_ids;
  g.rma_a2a = cg.rma_a2a;
  g.fanout = cg.fanout;
  g.dist_net_meta = cg.dist_net_meta;
  g.v0 = std::move(cg.v0);

  if (cg.unit_vw) g.vw.assign(g.n, 1);
  else g.vw = std::move(cg.vw);

  g.unit_net_w = cg.unit_net_w;
  g.net_w = std::move(cg.net_w);
  g.net_size_sharded = std::move(cg.net_size_sharded);
  g.net_owner16 = std::move(cg.net_owner16);
  g.net_owner32 = std::move(cg.net_owner32);
  g.net_dir = std::move(cg.net_dir);

  if (cg.owned_id_count > 0) {
    g.owned_ids.resize((size_t)cg.owned_id_count);
    for (int i = 0; i < cg.owned_id_count; ++i) g.owned_ids[(size_t)i] = cg.owned_id_base + i;
  } else {
    g.owned_ids = std::move(cg.owned_ids);
  }
  if (!cg.owned_off32.empty()) {
    g.owned_ptr.resize(cg.owned_off32.size());
    for (size_t i = 0; i < cg.owned_off32.size(); ++i) g.owned_ptr[i] = (int64_t)cg.owned_off32[i];
    std::vector<uint32_t>().swap(cg.owned_off32);
  } else {
    g.owned_ptr = std::move(cg.owned_off);
  }
  g.owned_data = std::move(cg.owned_data);
  if (g.owned_ptr.empty()) g.owned_ptr.push_back(0);
  g.hub_ids = std::move(cg.hub_ids);
  if (!cg.hub_off32.empty()) {
    cg.hub_off.resize(cg.hub_off32.size());
    for (size_t i = 0; i < cg.hub_off32.size(); ++i) cg.hub_off[i] = (int64_t)cg.hub_off32[i];
    std::vector<uint32_t>().swap(cg.hub_off32);
  }
  expand_jagged_pins(cg.hub_off, cg.hub_data, g.hub_pins);

  rebuild_incidence_from_nets(g);
  if (g.net_dir.active && g.net_dir.cap == 0) rebuild_dist_net_dir_cache(g);
  if (g.local_net_ids) rebuild_local_net_meta(g);
  // Preserve prior coarsening communication counters cleanly across stack thaw.
  g.ints_sent = cg.ints_sent;
  g.comm_ints = cg.comm_ints;
  g.intra_node_ints = cg.intra_node_ints;
  g.inter_node_ints = cg.inter_node_ints;
  g.inter_node_bytes = cg.inter_node_bytes;
  g.intra_node_msgs = cg.intra_node_msgs;
  g.inter_node_msgs = cg.inter_node_msgs;
  g.alltoall_rounds = cg.alltoall_rounds;
  g.ghost_msgs = cg.ghost_msgs;
  g.peak_bytes = cg.peak_bytes;
  return g;
}

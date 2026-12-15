#include "mpi/mpi_dist.hpp"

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

int block_owner(const DistGraph& g, int v) {
  if (v < 0 || g.v0.empty()) return 0;
  int r = (int)(std::upper_bound(g.v0.begin(), g.v0.end(), v) - g.v0.begin()) - 1;
  if (r < 0) r = 0;
  if (r >= g.nranks) r = g.nranks - 1;
  return r;
}

namespace {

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

}  // namespace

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
  bool first_banner = true;
  while (reader.next_line(line)) {
    if (first_banner && line.rfind("%%MatrixMarket", 0) == 0) {
      std::string low = line;
      for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
      if (low.find(" symmetric") != std::string::npos) symmetric = true;
    }
    first_banner = false;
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

void unpack_rank_slice(DistGraph& g, const std::vector<int>& recv_buf, bool compact_hub_meta = false) {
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

}  // namespace

DistGraph load_and_slice_mtx(const std::string& path, int rank, int nranks, bool fanout,
                             int hub_cap, MPI_Comm comm, bool compact_gpu_meta) {
  if (nranks > 1) {
    return load_and_slice_mtx_parallel(path, rank, nranks, fanout, hub_cap, comm, compact_gpu_meta);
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
  g.fanout = fanout;
  g.v0 = block_starts(g.n, nranks);
  if (compact_gpu_meta && nranks <= 1) {
    g.unit_net_w = true;
    g.vw.assign((size_t)std::max(0, g.n), 1);
    int64_t tot_p = 0;
    for (int e = 0; e < g.nnets; ++e) {
      int64_t beg = e_ptr[e], end = e_ptr[e + 1];
      int64_t esz = end - beg;
      if (esz <= 1) continue;
      tot_p += esz;
      if (fanout && esz > hub_cap) {
        g.hub_ids.push_back(e);
        g.hub_size_loc.push_back((int)std::min<int64_t>(esz, INT_MAX));
        g.hub_owner_loc.push_back(0);
        g.hub_pins.emplace_back(e_pins.begin() + (ptrdiff_t)beg, e_pins.begin() + (ptrdiff_t)end);
      } else {
        g.append_owned_net(e, e_pins.data() + (ptrdiff_t)beg, (size_t)esz);
      }
    }
    g.total_pins_cached = tot_p;
    return g;
  }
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
      int best = balanced_majority_owner_rank(cnt.data(), nranks, e);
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
                                                std::vector<int>& loc_e_pins,
                                                bool compact_gpu_meta = false) {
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

}  // namespace

DistGraph load_and_slice_mtx_parallel(const std::string& path, int rank, int nranks, bool fanout,
                                      int hub_cap, MPI_Comm comm, bool compact_gpu_meta) {
  if (nranks <= 1) {
    return load_and_slice_mtx(path, rank, nranks, fanout, hub_cap, comm, compact_gpu_meta);
  }
  MPI_Comm c = comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm;

  int64_t hdr[6] = {1, 0, 0, 0, 0, 0};  // ok, nrows, ncols, symmetric, data_off, file_sz
  if (rank == 0) {
    FastLineReader reader(path);
    if (!reader.ok()) {
      hdr[0] = 0;
    } else {
      bool symmetric = false;
      std::string line;
      bool first_banner = true;
      while (reader.next_line(line)) {
        if (first_banner && line.rfind("%%MatrixMarket", 0) == 0) {
          std::string low = line;
          for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
          if (low.find(" symmetric") != std::string::npos) symmetric = true;
        }
        first_banner = false;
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
  g.fanout = fanout;
  g.v0 = block_starts(g.n, nranks);
  if (!compact_gpu_meta) {
    g.vw.assign(g.n, 1);
    g.alloc_net_meta(g.nnets, nranks, true);
  } else {
    g.unit_net_w = true;
  }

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
    int open_ok = (b_lo >= b_hi || reader.ok()) ? 1 : 0;
    bool active = (b_lo < b_hi) && open_window_reader(reader);
    if (b_lo < b_hi && !active) open_ok = 0;
    int all_open_ok = open_ok;
    MPI_Allreduce(&open_ok, &all_open_ok, 1, MPI_INT, MPI_MIN, c);
    if (!all_open_ok) throw std::runtime_error("non-root rank failed to open mtx window: " + path);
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
    int open_ok = (b_lo >= b_hi || reader.ok()) ? 1 : 0;
    bool active = (b_lo < b_hi) && open_window_reader(reader);
    if (b_lo < b_hi && !active) open_ok = 0;
    int all_open_ok = open_ok;
    MPI_Allreduce(&open_ok, &all_open_ok, 1, MPI_INT, MPI_MIN, c);
    if (!all_open_ok) throw std::runtime_error("non-root rank failed to open mtx window (pass 2): " + path);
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
  g.alltoall_rounds = 0;

  assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins, compact_gpu_meta);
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

int64_t per_rank_ram_budget_bytes(int local_ranks) {
  long pages = ::sysconf(_SC_PHYS_PAGES);
  long page_sz = ::sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_sz > 0) {
    int64_t node_ram = (int64_t)pages * (int64_t)page_sz;
    return std::max<int64_t>(2LL << 30, (node_ram * 3 / 4) / std::max(1, local_ranks));
  }
  return 2LL << 30;
}

}  // namespace

DistGraph make_rmat(int scale, int avg, uint64_t seed, int rank, int nranks, bool fanout,
                    int hub_cap, int* fit, MPI_Comm comm, bool compact_gpu_meta) {
  DistGraph g;
  g.comm = comm;
  g.rank = rank;
  g.nranks = nranks;
  g.tau_net = hub_cap;
  g.hub_cap = hub_cap;
  g.fanout = fanout;
  if (scale < 1) scale = 1;
  if (scale > 28) scale = 28;
  int64_t n64 = 1LL << scale;
  int local_ranks = 1;
  MPI_Comm c = (comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : comm;
  if (nranks > 1) {
    MPI_Comm shm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(c, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm) == MPI_SUCCESS &&
        shm != MPI_COMM_NULL) {
      MPI_Comm_size(shm, &local_ranks);
      MPI_Comm_free(&shm);
    }
  }
  int64_t est = n64 * 32 + (n64 / std::max(1, nranks)) * (int64_t)std::max(1, avg) * 24;
  int64_t budget = per_rank_ram_budget_bytes(local_ranks);
  int loc_fit = (n64 <= (int64_t)INT_MAX && est <= budget) ? 1 : 0;
  int all_fit = loc_fit;
  if (nranks > 1) {
    MPI_Allreduce(&loc_fit, &all_fit, 1, MPI_INT, MPI_MIN, c);
  }
  if (!all_fit) {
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
  if (!compact_gpu_meta) {
    g.vw.assign(n, 1);
    g.alloc_net_meta(n, nranks, true);
  } else {
    g.unit_net_w = true;
  }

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

  assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins, compact_gpu_meta);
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

void apply_weights(DistGraph& g, uint64_t seed, bool random_weights) {
  if (!random_weights) return;
  for (int v = 0; v < g.n; ++v) {
    uint64_t x = (uint64_t)v * 0x9e3779b97f4a7c15ull ^ seed;
    g.vw[v] = 1 + (int)((mix64(x) & 0x7fffffff) % 100);
  }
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

int64_t global_pins(const DistGraph& g) {
  if (g.total_pins_cached >= 0) return g.total_pins_cached;
  int64_t s = 0;
  for (uint32_t pk : g.net_size_sharded) {
    int z = (int)(pk & 0x7fffffffu);
    if (z > 1) s += z;
  }
  return s;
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

namespace {

}  // namespace

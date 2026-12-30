#include "mpi/mpi_dist.hpp"
#include "mpi/mpi_dist_internal.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace mpi_internal;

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

}  // namespace

DistGraph load_and_slice_mtx(const std::string& path, int rank, int nranks, bool fanout,
                             int hub_cap, MPI_Comm comm, bool compact_gpu_meta, bool add_diag) {
  if (nranks > 1) {
    return load_and_slice_mtx_parallel(path, rank, nranks, fanout, hub_cap, comm, compact_gpu_meta,
                                       add_diag);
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
      int best = mpi_internal::balanced_majority_owner_rank(cnt.data(), nranks, e);
      g.set_net_own(e, best);
      g.set_net_sz_sharded(e, (int)std::min<int64_t>(esz, INT_MAX), fanout && esz > hub_cap);
    }
  }

  if (nranks > 1 && g.nnets > 0) {
    mpi_internal::bcast_ints_chunked(c, 0, reinterpret_cast<int*>(g.net_size_sharded.data()), (int64_t)g.nnets);
    if (!g.net_owner16.empty()) {
      constexpr int64_t kChunk = 128LL * 1024LL * 1024LL;
      for (int64_t off = 0; off < (int64_t)g.nnets; off += kChunk) {
        int cnt = (int)std::min<int64_t>(kChunk, (int64_t)g.nnets - off);
        MPI_Bcast(g.net_owner16.data() + off, cnt, MPI_UINT16_T, 0, c);
      }
    } else {
      mpi_internal::bcast_ints_chunked(c, 0, g.net_owner32.data(), (int64_t)g.nnets);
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
        mpi_internal::send_ints_chunked(c, r, 912, rbuf.data(), (int64_t)rbuf.size());
        std::vector<int>().swap(rbuf);
      }
      adopt_root_csc_local(g, e_ptr, e_pins, /*all_local=*/false);
      std::vector<int64_t>().swap(e_ptr);
      std::vector<int>().swap(e_pins);
    } else if (recv_cnt > 0) {
      std::vector<int> recv_buf((size_t)recv_cnt);
      mpi_internal::recv_ints_chunked(c, 0, 912, recv_buf.data(), recv_cnt);
      mpi_internal::unpack_rank_slice(g, recv_buf);
      std::vector<int>().swap(recv_buf);
    }
  }

  mpi_internal::finish_slice(g);
  return g;
}

DistGraph load_and_slice_mtx_parallel(const std::string& path, int rank, int nranks, bool fanout,
                                      int hub_cap, MPI_Comm comm, bool compact_gpu_meta,
                                      bool add_diag) {
  if (nranks <= 1) {
    return load_and_slice_mtx(path, rank, nranks, fanout, hub_cap, comm, compact_gpu_meta,
                              add_diag);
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
        int dest = mpi_internal::owner_in_blocks(c0, nranks, col);
        send_cols[dest].push_back(col);
        ++buffered;
        if (symmetric && r != col && r < ncols && col < nrows) {
          int sdest = mpi_internal::owner_in_blocks(c0, nranks, r);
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
        int dest = mpi_internal::owner_in_blocks(c0, nranks, col);
        send_pairs[dest].push_back(col);
        send_pairs[dest].push_back(r);
        buffered += 2;
        if (symmetric && r != col && r < ncols && col < nrows) {
          int sdest = mpi_internal::owner_in_blocks(c0, nranks, r);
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

  // Optional symmetric-owner SpMM mode: ensure self-pin (col, col) exists in column net `col`
  // so hypergraph km1 equals exact remote X[col] sends when X[v] lives on part[row v].
  if (add_diag && loc_c > 0) {
    std::vector<int64_t> diag_ptr((size_t)loc_c + 1, 0);
    std::vector<uint8_t> need_diag((size_t)loc_c, 0);
    int64_t extra = 0;
    for (int le = 0; le < loc_c; ++le) {
      int col = c_beg + le;
      int64_t b = loc_e_ptr[(size_t)le], e = loc_e_ptr[(size_t)le + 1];
      bool has_d = (col >= nrows);
      if (!has_d) {
        for (int64_t p = b; p < e; ++p) {
          if (loc_e_pins[(size_t)p] == col) {
            has_d = true;
            break;
          }
        }
      }
      if (!has_d) {
        need_diag[(size_t)le] = 1;
        ++extra;
      }
      diag_ptr[(size_t)le + 1] = diag_ptr[(size_t)le] + (e - b) + (has_d ? 0 : 1);
    }
    if (extra > 0) {
      std::vector<int> diag_pins((size_t)diag_ptr[(size_t)loc_c]);
      for (int le = 0; le < loc_c; ++le) {
        int col = c_beg + le;
        int64_t b = loc_e_ptr[(size_t)le], e = loc_e_ptr[(size_t)le + 1];
        int64_t dst = diag_ptr[(size_t)le];
        if (e > b) std::copy(loc_e_pins.begin() + b, loc_e_pins.begin() + e, diag_pins.begin() + dst);
        if (need_diag[(size_t)le]) diag_pins[(size_t)(dst + (e - b))] = col;
      }
      loc_e_ptr.swap(diag_ptr);
      loc_e_pins.swap(diag_pins);
    }
  }

  mpi_internal::assemble_distributed_columns_to_dist_graph(g, c0, loc_e_ptr, loc_e_pins, compact_gpu_meta);
  return g;
}

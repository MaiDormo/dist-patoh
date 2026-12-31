// Standalone distributed GPU SpMV / SpMM (GNN sparse aggregation) benchmark.
// Consumes any row partition (`block`, `random`, or `--part-file` written by
// `eval_gpu --part-out`) and measures REAL NCCL halo bytes, max-rank skew,
// GPU SpMM compute time, and break-even iteration count.
//
// Matrix model: row-net hypergraph H = (V, E) with row r owned by part[r] and
// column c owned by part[c] (square graphs: H^(l+1) = A * H^(l)). Each rank
// pulls remote X[c, 0..F-1] once per distinct remote column referenced by its
// owned rows, so cluster-wide bytes sent per iteration equals km1 * F * 4 B.

#include <cuda_runtime.h>
#include <cusparse.h>
#include <mpi.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "gpu/device_comm.hpp"
#include "gpu/device_contract.hpp"
#include "gpu/device_dist_graph.hpp"
#include "gpu/device_launch_env.hpp"
#include "mpi/mpi_dist.hpp"

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[bench_spmm_gpu] CUDA error (%s): %s\n", what, cudaGetErrorString(err));
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

inline void check_nccl(ncclResult_t res, const char* what) {
  if (res != ncclSuccess) {
    std::fprintf(stderr, "[bench_spmm_gpu] NCCL error (%s): %s\n", what, ncclGetErrorString(res));
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

inline void check_cusparse(cusparseStatus_t st, const char* what) {
  if (st != CUSPARSE_STATUS_SUCCESS) {
    std::fprintf(stderr, "[bench_spmm_gpu] cuSPARSE error (%s): %d\n", what, (int)st);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// ---------- Minimal CSR cache loader matching eval_gpu.cpp ----------
constexpr uint64_t kCsrCacheMagic = 0x474C41445F435352ULL;  // "GLAD_CSR"
constexpr uint32_t kCsrCacheVersion = 1;

struct CsrCacheHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t hub_cap;
  int32_t rank;
  int32_t nranks;
  int32_t n;
  int32_t n_orig;
  int32_t nnets;
  int32_t tau_net;
  int32_t flags;  // bit0=fanout, bit1=unit_net_w
  int32_t pad;
  int64_t src_size;
  int64_t src_mtime_ns;
  uint64_t path_hash;
  int64_t total_pins_cached;
};

static uint64_t fnv1a_str(const std::string& s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= (uint64_t)c;
    h *= 1099511628211ULL;
  }
  return h;
}

static std::string mtx_stem(const std::string& path) {
  return std::filesystem::path(path).stem().string();
}

static bool read_all(std::FILE* f, void* ptr, size_t bytes) {
  return bytes == 0 || std::fread(ptr, 1, bytes, f) == bytes;
}

template <typename T>
static bool read_vec(std::FILE* f, std::vector<T>* v) {
  uint64_t len = 0;
  if (!read_all(f, &len, sizeof(len))) return false;
  v->resize((size_t)len);
  return read_all(f, v->data(), (size_t)len * sizeof(T));
}

static bool try_load_csr_cache(const std::string& cache_dir, const std::string& mtx, int rank,
                               int nranks, MPI_Comm comm, DistGraph* g) {
  if (cache_dir.empty()) return false;
  std::error_code ec;
  auto canon = std::filesystem::weakly_canonical(mtx, ec);
  std::string pstr = ec ? mtx : canon.string();
  auto fsz = std::filesystem::file_size(pstr, ec);
  if (ec) return false;
  auto ft = std::filesystem::last_write_time(pstr, ec);
  if (ec) return false;
  int64_t mt =
      (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
  uint64_t ph = fnv1a_str(pstr);
  char fname[256];
  std::snprintf(fname, sizeof(fname), "%s_%016llx_np%d_r%d_h%d.glcsr", mtx_stem(pstr).c_str(),
                (unsigned long long)ph, nranks, rank, 64);
  std::string cpath = (std::filesystem::path(cache_dir) / fname).string();

  int loc_ok = 0;
  if (std::FILE* f = std::fopen(cpath.c_str(), "rb")) {
    CsrCacheHeader hdr{};
    bool ok = read_all(f, &hdr, sizeof(hdr)) && hdr.magic == kCsrCacheMagic &&
              hdr.version == kCsrCacheVersion && hdr.hub_cap == 64u && hdr.rank == rank &&
              hdr.nranks == nranks && hdr.src_size == (int64_t)fsz && hdr.src_mtime_ns == mt &&
              hdr.path_hash == ph;
    if (ok) {
      g->n = hdr.n;
      g->n_orig = hdr.n_orig;
      g->nnets = hdr.nnets;
      g->tau_net = hdr.tau_net;
      g->hub_cap = (int)hdr.hub_cap;
      g->rank = rank;
      g->nranks = nranks;
      g->comm = comm;
      g->fanout = (hdr.flags & 1) != 0;
      g->unit_net_w = (hdr.flags & 2) != 0;
      g->total_pins_cached = hdr.total_pins_cached;
      ok = read_vec(f, &g->v0) && read_vec(f, &g->vw) && read_vec(f, &g->comm_id) &&
           read_vec(f, &g->part) && read_vec(f, &g->net_w) &&
           read_vec(f, &g->net_size_sharded) && read_vec(f, &g->net_owner16) &&
           read_vec(f, &g->net_owner32) && read_vec(f, &g->owned_ids) &&
           read_vec(f, &g->owned_ptr) && read_vec(f, &g->owned_data) &&
           read_vec(f, &g->hub_ids) && read_vec(f, &g->hub_size_loc) &&
           read_vec(f, &g->hub_owner_loc) && read_vec(f, &g->inc_ptr) &&
           read_vec(f, &g->inc_data);
      if (ok) {
        std::vector<int64_t> hub_ptr;
        std::vector<int> hub_data;
        ok = read_vec(f, &hub_ptr) && read_vec(f, &hub_data);
        if (ok && !hub_ptr.empty()) {
          size_t nh = hub_ptr.size() - 1;
          if (nh != g->hub_ids.size() || hub_ptr.back() != (int64_t)hub_data.size()) {
            ok = false;
          } else {
            g->hub_pins.resize(nh);
            for (size_t i = 0; i < nh; ++i) {
              int64_t b = hub_ptr[i], e = hub_ptr[i + 1];
              g->hub_pins[i].assign(hub_data.begin() + b, hub_data.begin() + e);
            }
          }
        }
      }
    }
    std::fclose(f);
    loc_ok = ok ? 1 : 0;
  }
  int all_ok = loc_ok;
  if (nranks > 1) MPI_Allreduce(&loc_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
  if (!all_ok) *g = DistGraph{};
  return all_ok != 0;
}

// Chunked MPI_Alltoallv for int32 arrays (safe past INT_MAX on large graphs).
static void mpi_alltoallv_i32_chunked(const std::vector<int>& send_buf,
                                      const std::vector<int64_t>& sc,
                                      const std::vector<int64_t>& rc,
                                      std::vector<int>* recv_buf,
                                      MPI_Comm comm, int rank, int nranks) {
  std::vector<int64_t> sdisp((size_t)nranks, 0), rdisp((size_t)nranks, 0);
  int64_t tot_r = 0;
  for (int r = 0; r < nranks; ++r) {
    if (r > 0) {
      sdisp[(size_t)r] = sdisp[(size_t)r - 1] + sc[(size_t)r - 1];
      rdisp[(size_t)r] = rdisp[(size_t)r - 1] + rc[(size_t)r - 1];
    }
    tot_r += rc[(size_t)r];
  }
  recv_buf->assign((size_t)tot_r, 0);
  // Point-to-point chunked Isend/Irecv (handles arbitrary int64 counts).
  constexpr int64_t kMaxChunk = 1LL << 28;  // 1 GB per message
  std::vector<MPI_Request> reqs;
  for (int p = 0; p < nranks; ++p) {
    if (p == rank) {
      if (sc[(size_t)p] > 0) {
        std::copy_n(send_buf.data() + sdisp[(size_t)p], (size_t)sc[(size_t)p],
                    recv_buf->data() + rdisp[(size_t)p]);
      }
      continue;
    }
    int64_t rem = rc[(size_t)p];
    int64_t off = 0;
    int tag = 0;
    while (rem > 0) {
      int64_t ch = std::min(rem, kMaxChunk);
      MPI_Request rq;
      MPI_Irecv(recv_buf->data() + rdisp[(size_t)p] + off, (int)ch, MPI_INT, p, 100 + tag, comm,
                &rq);
      reqs.push_back(rq);
      off += ch;
      rem -= ch;
      ++tag;
    }
  }
  for (int p = 0; p < nranks; ++p) {
    if (p == rank) continue;
    int64_t rem = sc[(size_t)p];
    int64_t off = 0;
    int tag = 0;
    while (rem > 0) {
      int64_t ch = std::min(rem, kMaxChunk);
      MPI_Request rq;
      MPI_Isend(send_buf.data() + sdisp[(size_t)p] + off, (int)ch, MPI_INT, p, 100 + tag, comm,
                &rq);
      reqs.push_back(rq);
      off += ch;
      rem -= ch;
      ++tag;
    }
  }
  if (!reqs.empty()) MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
}

// ---------- GPU Kernels ----------

__global__ void k_pack_halo_f32(int n_send, int F, const int* __restrict__ send_idx,
                                const float* __restrict__ x_local, float* __restrict__ send_buf) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t tot = (int64_t)n_send * F;
  if (idx >= tot) return;
  int row_k = (int)(idx / F);
  int f = (int)(idx - (int64_t)row_k * F);
  send_buf[idx] = x_local[(int64_t)send_idx[row_k] * F + f];
}

__global__ void k_fill_val(int64_t n, float val, float* __restrict__ out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

__global__ void k_sum_f64(int64_t n, const float* __restrict__ x, double* __restrict__ out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  double v = (i < n) ? (double)x[i] : 0.0;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  __shared__ double sm[8];
  int tid = threadIdx.x;
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    double a = (tid < 8) ? sm[tid] : 0.0;
    for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
    if (tid == 0 && a != 0.0) atomicAdd(out, a);
  }
}

static bool load_partition_file(const std::string& path, int n, int nranks,
                                std::vector<int>* part, int rank, MPI_Comm comm) {
  int ok = 1;
  if (rank == 0) {
    part->assign((size_t)n, 0);
    std::ifstream in(path);
    if (!in) {
      std::fprintf(stderr, "[bench_spmm_gpu] cannot open --part-file '%s'\n", path.c_str());
      ok = 0;
    } else {
      for (int i = 0; i < n; ++i) {
        int p = 0;
        if (!(in >> p) || p < 0 || p >= nranks) {
          std::fprintf(stderr, "[bench_spmm_gpu] invalid label at line %d in '%s'\n", i,
                       path.c_str());
          ok = 0;
          break;
        }
        (*part)[(size_t)i] = p;
      }
    }
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
  if (!ok) return false;
  if (rank != 0) part->assign((size_t)n, 0);
  MPI_Bcast(part->data(), n, MPI_INT, 0, comm);
  return true;
}

static void print_usage() {
  std::printf(
      "Usage: bench_spmm_gpu --mtx <path> [--cache-dir <dir>] [--name <tag>]\n"
      "                      --mode block|random|file [--part-file <path>]\n"
      "                      [--f <width>] [--warmup <n>] [--iters <n>]\n"
      "                      [--node-size <S>] [--part-ms <ms>] [--base-iter-ms <ms>]\n"
      "Note: for SpMM/SpMV, generate --part-file with\n"
      "      eval_gpu --mode spmm\n"
      "      (enables degree weights, diagonal self-pins, and balanced block-order gate).\n");
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  std::string mtx, cache_dir, name, mode = "block", part_file;
  int F = 64, warmup = 15, iters = 100, node_size = 0;
  double part_ms = 0.0, base_iter_ms = 0.0;
  if (const char* cd = std::getenv("DIST_PATOH_CSR_CACHE"); cd && cd[0]) cache_dir = cd;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_s = [&](const char* fl) -> std::string {
      if (i + 1 >= argc) {
        if (rank == 0) std::fprintf(stderr, "error: %s requires a value\n", fl);
        MPI_Finalize();
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      if (rank == 0) print_usage();
      MPI_Finalize();
      return 0;
    } else if (a == "--mtx") mtx = next_s("--mtx");
    else if (a == "--cache-dir") cache_dir = next_s("--cache-dir");
    else if (a == "--name") name = next_s("--name");
    else if (a == "--mode") mode = next_s("--mode");
    else if (a == "--part-file") part_file = next_s("--part-file");
    else if (a == "--f") F = std::max(1, std::atoi(next_s("--f").c_str()));
    else if (a == "--warmup") warmup = std::max(0, std::atoi(next_s("--warmup").c_str()));
    else if (a == "--iters") iters = std::max(1, std::atoi(next_s("--iters").c_str()));
    else if (a == "--node-size") node_size = std::max(0, std::atoi(next_s("--node-size").c_str()));
    else if (a == "--part-ms") part_ms = std::atof(next_s("--part-ms").c_str());
    else if (a == "--base-iter-ms") base_iter_ms = std::atof(next_s("--base-iter-ms").c_str());
    else {
      if (rank == 0) std::fprintf(stderr, "error: unknown arg '%s'\n", a.c_str());
      MPI_Finalize();
      return 2;
    }
  }
  if (mtx.empty()) {
    if (rank == 0) print_usage();
    MPI_Finalize();
    return 2;
  }
  if (name.empty()) name = mtx_stem(mtx);

  int dev_rc = gpu::bind_and_check_local_cuda_devices(MPI_COMM_WORLD, rank, false);
  if (dev_rc != 0) {
    MPI_Finalize();
    return dev_rc;
  }

  // Initialize a standalone NCCL communicator for raw GPU halo pulls.
  ncclUniqueId uid;
  if (rank == 0) check_nccl(ncclGetUniqueId(&uid), "ncclGetUniqueId");
  MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t nccl_comm = nullptr;
  check_nccl(ncclCommInitRank(&nccl_comm, nranks, uid, rank), "ncclCommInitRank");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

  // 1. Load initial graph slice (reuses eval_gpu CSR cache when present).
  // Every pin (e, v) appears exactly once across owned_* + hub_pins across all ranks!
  DistGraph g;
  if (!try_load_csr_cache(cache_dir, mtx, rank, nranks, MPI_COMM_WORLD, &g)) {
    g = load_and_slice_mtx_parallel(mtx, rank, nranks, true, 64, MPI_COMM_WORLD,
                                    /*compact_gpu_meta=*/true);
  }
  const int n = g.n;
  const int m = g.nnets;
  if (m != n && rank == 0) {
    std::fprintf(stderr,
                 "[bench_spmm_gpu] WARN: non-square (%d x %d); col ownership uses col %% n\n", n,
                 m);
  }

  // 2. Build global partition label array part[0..n-1].
  std::vector<int> part;
  if (mode == "file") {
    if (part_file.empty() || !load_partition_file(part_file, n, nranks, &part, rank, MPI_COMM_WORLD)) {
      MPI_Finalize();
      return 1;
    }
  } else if (mode == "random") {
    part.resize((size_t)n);
    for (int v = 0; v < n; ++v) part[(size_t)v] = (int)(splitmix64((uint64_t)v) % (uint64_t)nranks);
  } else if (mode == "block") {
    part.resize((size_t)n);
    for (int r = 0; r < nranks; ++r) {
      int a = g.v0[(size_t)r], b = g.v0[(size_t)r + 1];
      for (int v = a; v < b; ++v) part[(size_t)v] = r;
    }
  } else {
    if (rank == 0) std::fprintf(stderr, "error: invalid --mode '%s'\n", mode.c_str());
    MPI_Finalize();
    return 2;
  }

  // Build dense local column/row ID map for every vertex v in [0..n-1].
  std::vector<int> rank_cnt((size_t)nranks, 0);
  std::vector<int> local_id((size_t)n, 0);
  for (int v = 0; v < n; ++v) {
    int p = part[(size_t)v];
    local_id[(size_t)v] = rank_cnt[(size_t)p]++;
  }
  const int loc_rows = rank_cnt[(size_t)rank];

  // 3. Ship every pin (row=v, col=e) directly from owned_* + hub_pins to part[v].
  std::vector<int64_t> sc_pin((size_t)nranks, 0), rc_pin((size_t)nranks, 0);
  auto count_pin = [&](int v) {
    if (v >= 0 && v < n) sc_pin[(size_t)part[(size_t)v]] += 2;
  };
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    for (int64_t p = g.owned_ptr[i]; p < g.owned_ptr[i + 1]; ++p) count_pin(g.owned_data[(size_t)p]);
  }
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    for (int v : g.hub_pins[i]) count_pin(v);
  }
  MPI_Alltoall(sc_pin.data(), 1, MPI_LONG_LONG, rc_pin.data(), 1, MPI_LONG_LONG, MPI_COMM_WORLD);

  std::vector<int64_t> spin_off((size_t)nranks, 0);
  int64_t tot_sp = 0;
  for (int p = 0; p < nranks; ++p) {
    spin_off[(size_t)p] = tot_sp;
    tot_sp += sc_pin[(size_t)p];
  }
  std::vector<int> spin_buf((size_t)tot_sp);
  std::vector<int64_t> cur_p = spin_off;
  auto emit_pin = [&](int e, int v) {
    if (v >= 0 && v < n) {
      int pr = part[(size_t)v];
      int64_t pos = cur_p[(size_t)pr];
      spin_buf[(size_t)pos] = v;
      spin_buf[(size_t)pos + 1] = e;
      cur_p[(size_t)pr] = pos + 2;
    }
  };
  for (size_t i = 0; i < g.owned_ids.size(); ++i) {
    int e = g.owned_ids[i];
    for (int64_t p = g.owned_ptr[i]; p < g.owned_ptr[i + 1]; ++p) emit_pin(e, g.owned_data[(size_t)p]);
  }
  for (size_t i = 0; i < g.hub_ids.size(); ++i) {
    int e = g.hub_ids[i];
    for (int v : g.hub_pins[i]) emit_pin(e, v);
  }
  // Drop original DistGraph before receiving redistributed pins.
  g = DistGraph{};

  std::vector<int> rpin_buf;
  mpi_alltoallv_i32_chunked(spin_buf, sc_pin, rc_pin, &rpin_buf, MPI_COMM_WORLD, rank, nranks);
  std::vector<int>().swap(spin_buf);

  // Assemble local CSR ordered by local_id[gv].
  const int64_t loc_nnz = (int64_t)(rpin_buf.size() / 2);
  std::vector<int64_t> row_ptr((size_t)loc_rows + 1, 0);
  for (int64_t i = 0; i < loc_nnz; ++i) {
    int gv = rpin_buf[(size_t)i * 2];
    row_ptr[(size_t)local_id[(size_t)gv] + 1]++;
  }
  for (int i = 0; i < loc_rows; ++i) row_ptr[(size_t)i + 1] += row_ptr[(size_t)i];
  std::vector<int64_t> fill_ptr = row_ptr;
  std::vector<int> col_gid((size_t)loc_nnz);
  for (int64_t i = 0; i < loc_nnz; ++i) {
    int gv = rpin_buf[(size_t)i * 2];
    int e = rpin_buf[(size_t)i * 2 + 1];
    col_gid[(size_t)fill_ptr[(size_t)local_id[(size_t)gv]]++] = e;
  }
  std::vector<int64_t>().swap(fill_ptr);
  std::vector<int>().swap(rpin_buf);

  // 4. Identify unique remote columns needed by this rank -> exact halo pull plan.
  std::vector<int> rem_gids;
  rem_gids.reserve((size_t)std::min<int64_t>(loc_nnz, (int64_t)n));
  for (int64_t p = 0; p < loc_nnz; ++p) {
    int c = col_gid[(size_t)p] % n;
    if (part[(size_t)c] != rank) rem_gids.push_back(c);
  }
  std::sort(rem_gids.begin(), rem_gids.end());
  rem_gids.erase(std::unique(rem_gids.begin(), rem_gids.end()), rem_gids.end());
  const int n_ghost = (int)rem_gids.size();

  // Group requested ghost gids by owner rank.
  std::vector<int64_t> recv_cnt((size_t)nranks, 0);
  std::vector<std::vector<int>> req_by_owner((size_t)nranks);
  for (int c : rem_gids) {
    int o = part[(size_t)c];
    req_by_owner[(size_t)o].push_back(c);
  }
  // Reorder rem_gids cleanly by owner rank so NCCL recv buffers are contiguous per peer!
  std::vector<int> recv_disp((size_t)nranks, 0);
  rem_gids.clear();
  for (int p = 0; p < nranks; ++p) {
    recv_disp[(size_t)p] = (int)rem_gids.size();
    recv_cnt[(size_t)p] = (int64_t)req_by_owner[(size_t)p].size();
    rem_gids.insert(rem_gids.end(), req_by_owner[(size_t)p].begin(), req_by_owner[(size_t)p].end());
    std::vector<int>().swap(req_by_owner[(size_t)p]);
  }

  // Exchange requested gids so owners know exactly which local columns to send to each peer.
  std::vector<int64_t> send_cnt((size_t)nranks, 0);
  MPI_Alltoall(recv_cnt.data(), 1, MPI_LONG_LONG, send_cnt.data(), 1, MPI_LONG_LONG,
               MPI_COMM_WORLD);
  std::vector<int> req_recv;
  mpi_alltoallv_i32_chunked(rem_gids, recv_cnt, send_cnt, &req_recv, MPI_COMM_WORLD, rank, nranks);
  std::vector<int> send_disp((size_t)nranks, 0);
  int n_send = 0;
  for (int p = 0; p < nranks; ++p) {
    send_disp[(size_t)p] = n_send;
    n_send += (int)send_cnt[(size_t)p];
  }
  std::vector<int> send_loc_idx((size_t)n_send);
  for (int i = 0; i < n_send; ++i) send_loc_idx[(size_t)i] = local_id[(size_t)req_recv[(size_t)i]];
  std::vector<int>().swap(req_recv);

  // Remap col_gid -> local [0..loc_rows-1] or ghost [loc_rows..loc_rows+n_ghost-1].
  // Build fast gid -> ghost slot map (only for remote gids).
  std::vector<int> gid_to_ghost((size_t)n, -1);
  for (int gi = 0; gi < n_ghost; ++gi) gid_to_ghost[(size_t)rem_gids[(size_t)gi]] = loc_rows + gi;
  std::vector<int>().swap(rem_gids);
  for (int64_t p = 0; p < loc_nnz; ++p) {
    int c = col_gid[(size_t)p] % n;
    col_gid[(size_t)p] =
        (part[(size_t)c] == rank) ? local_id[(size_t)c] : gid_to_ghost[(size_t)c];
  }
  std::vector<int>().swap(gid_to_ghost);
  std::vector<int>().swap(local_id);
  std::vector<int>().swap(part);

  // 5. Global diagnostics (exact km1 == total remote ghost entries == sum of sends).
  int eff_node_size = node_size;
  if (eff_node_size <= 0) {
    MPI_Comm shm_comm = MPI_COMM_NULL;
    if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                            &shm_comm) == MPI_SUCCESS &&
        shm_comm != MPI_COMM_NULL) {
      int shm_sz = 1, mn_sz = 1, mx_sz = 1;
      MPI_Comm_size(shm_comm, &shm_sz);
      MPI_Comm_free(&shm_comm);
      MPI_Allreduce(&shm_sz, &mn_sz, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(&shm_sz, &mx_sz, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      if (mn_sz == mx_sz && mn_sz >= 1) eff_node_size = mn_sz;
    }
  }
  if (eff_node_size <= 0) eff_node_size = nranks;
  int64_t loc_bytes_sent = (int64_t)n_send * (int64_t)F * (int64_t)sizeof(float);
  int64_t loc_sends = (int64_t)n_send;
  int64_t loc_intra_sends = 0, loc_inter_sends = 0;
  int my_node = rank / eff_node_size;
  for (int p = 0; p < nranks; ++p) {
    if (p == rank || send_cnt[(size_t)p] <= 0) continue;
    if ((p / eff_node_size) == my_node) {
      loc_intra_sends += send_cnt[(size_t)p];
    } else {
      loc_inter_sends += send_cnt[(size_t)p];
    }
  }
  long long s_in[2] = {(long long)loc_nnz, (long long)loc_bytes_sent};
  long long g_sum[2] = {}, g_max[2] = {}, g_min[2] = {};
  MPI_Allreduce(s_in, g_sum, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(s_in, g_max, 2, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(s_in, g_min, 2, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  long long t_in[3] = {(long long)loc_sends, (long long)loc_intra_sends,
                       (long long)loc_inter_sends};
  long long t_sum[3] = {};
  MPI_Allreduce(t_in, t_sum, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  int64_t tot_km1 = (int64_t)t_sum[0];
  int64_t intra_km1 = (int64_t)t_sum[1];
  int64_t inter_km1 = (int64_t)t_sum[2];
  int64_t intra_bytes = intra_km1 * (int64_t)F * (int64_t)sizeof(float);
  int64_t inter_bytes = inter_km1 * (int64_t)F * (int64_t)sizeof(float);
  double inter_pct = (tot_km1 > 0) ? (100.0 * (double)inter_km1 / (double)tot_km1) : 0.0;
  const int64_t glob_nnz = (int64_t)g_sum[0];
  const int64_t actual_bytes_sum = (int64_t)g_sum[1];
  const int64_t max_rank_bytes = (int64_t)g_max[1];
  const int64_t max_rank_nnz = (int64_t)g_max[0];
  const int64_t min_rank_nnz = (int64_t)g_min[0];
  const double avg_nnz = (double)glob_nnz / (double)nranks;
  const double nnz_skew = (avg_nnz > 0.0) ? ((double)max_rank_nnz / avg_nnz) : 1.0;
  const double avg_bytes = (double)actual_bytes_sum / (double)nranks;
  const double byte_skew = (avg_bytes > 0.0) ? ((double)max_rank_bytes / avg_bytes) : 1.0;
  const int64_t theo_bytes = tot_km1 * (int64_t)F * (int64_t)sizeof(float);

  // 6. Upload CSR, halo plan, and feature matrices to GPU.
  // Keep d_x_loc and d_x_ghost contiguous in d_x_all so cuSPARSE operates zero-copy.
  int64_t* d_row_ptr = nullptr;
  int32_t* d_row_ptr32 = nullptr;
  int* d_col_idx = nullptr;
  int64_t* d_col_idx64 = nullptr;
  int* d_send_idx = nullptr;
  float* d_vals = nullptr;
  float* d_x_all = nullptr;
  float* d_x_loc = nullptr;
  float* d_x_ghost = nullptr;
  float* d_send_buf = nullptr;
  float* d_y = nullptr;
  double* d_chk = nullptr;
  void* d_sp_buf = nullptr;

  const int64_t total_cols = (int64_t)loc_rows + (int64_t)n_ghost;
  const bool use_i32 = (loc_nnz <= INT32_MAX && total_cols <= INT32_MAX);

  if (loc_nnz > 0) {
    if (use_i32) {
      std::vector<int32_t> rp32((size_t)loc_rows + 1);
      for (int i = 0; i <= loc_rows; ++i) rp32[(size_t)i] = (int32_t)row_ptr[(size_t)i];
      check_cuda(cudaMalloc(&d_row_ptr32, (size_t)(loc_rows + 1) * sizeof(int32_t)), "d_row_ptr32");
      check_cuda(cudaMemcpy(d_row_ptr32, rp32.data(), (size_t)(loc_rows + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice),
                 "cpy row_ptr32");
      check_cuda(cudaMalloc(&d_col_idx, (size_t)loc_nnz * sizeof(int)), "d_col_idx");
      check_cuda(cudaMemcpy(d_col_idx, col_gid.data(), (size_t)loc_nnz * sizeof(int),
                            cudaMemcpyHostToDevice),
                 "cpy col_idx");
    } else {
      check_cuda(cudaMalloc(&d_row_ptr, (size_t)(loc_rows + 1) * sizeof(int64_t)), "d_row_ptr");
      check_cuda(cudaMemcpy(d_row_ptr, row_ptr.data(), (size_t)(loc_rows + 1) * sizeof(int64_t),
                            cudaMemcpyHostToDevice),
                 "cpy row_ptr");
      std::vector<int64_t> ci64((size_t)loc_nnz);
      for (int64_t i = 0; i < loc_nnz; ++i) ci64[(size_t)i] = (int64_t)col_gid[(size_t)i];
      check_cuda(cudaMalloc(&d_col_idx64, (size_t)loc_nnz * sizeof(int64_t)), "d_col_idx64");
      check_cuda(cudaMemcpy(d_col_idx64, ci64.data(), (size_t)loc_nnz * sizeof(int64_t),
                            cudaMemcpyHostToDevice),
                 "cpy col_idx64");
    }
    check_cuda(cudaMalloc(&d_vals, (size_t)loc_nnz * sizeof(float)), "d_vals");
    k_fill_val<<<(int)((loc_nnz + 255) / 256), 256, 0, stream>>>(loc_nnz, 1.0f, d_vals);
  }
  if (n_send > 0) {
    check_cuda(cudaMalloc(&d_send_idx, (size_t)n_send * sizeof(int)), "d_send_idx");
    check_cuda(cudaMemcpy(d_send_idx, send_loc_idx.data(), (size_t)n_send * sizeof(int),
                          cudaMemcpyHostToDevice),
               "cpy send_idx");
    check_cuda(cudaMalloc(&d_send_buf, (size_t)n_send * (size_t)F * sizeof(float)), "d_send_buf");
  }
  check_cuda(cudaMalloc(&d_x_all, (size_t)std::max<int64_t>(1, total_cols) * (size_t)F * sizeof(float)),
             "d_x_all");
  d_x_loc = d_x_all;
  d_x_ghost = (n_ghost > 0) ? (d_x_all + (int64_t)loc_rows * (int64_t)F) : nullptr;
  check_cuda(cudaMalloc(&d_y, (size_t)std::max(1, loc_rows) * (size_t)F * sizeof(float)), "d_y");
  check_cuda(cudaMalloc(&d_chk, sizeof(double)), "d_chk");

  int64_t x_elems = (int64_t)loc_rows * F;
  if (x_elems > 0) {
    k_fill_val<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(x_elems, 1.0f, d_x_loc);
  }

  cusparseHandle_t sp_handle = nullptr;
  cusparseSpMatDescr_t matA = nullptr;
  cusparseDnMatDescr_t matX = nullptr, matY = nullptr;
  cusparseDnVecDescr_t vecX = nullptr, vecY = nullptr;
  float sp_alpha = 1.0f, sp_beta = 0.0f;
  size_t sp_buf_sz = 0;

  if (loc_rows > 0 && loc_nnz > 0) {
    check_cusparse(cusparseCreate(&sp_handle), "cusparseCreate");
    check_cusparse(cusparseSetStream(sp_handle, stream), "cusparseSetStream");
    if (use_i32) {
      check_cusparse(cusparseCreateCsr(&matA, (int64_t)loc_rows, total_cols, loc_nnz, d_row_ptr32,
                                       d_col_idx, d_vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
                     "cusparseCreateCsr32");
    } else {
      check_cusparse(cusparseCreateCsr(&matA, (int64_t)loc_rows, total_cols, loc_nnz, d_row_ptr,
                                       d_col_idx64, d_vals, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I,
                                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
                     "cusparseCreateCsr64");
    }
    if (F == 1) {
      check_cusparse(cusparseCreateDnVec(&vecX, total_cols, d_x_all, CUDA_R_32F), "vecX");
      check_cusparse(cusparseCreateDnVec(&vecY, (int64_t)loc_rows, d_y, CUDA_R_32F), "vecY");
      check_cusparse(cusparseSpMV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                             &sp_alpha, matA, vecX, &sp_beta, vecY, CUDA_R_32F,
                                             CUSPARSE_SPMV_ALG_DEFAULT, &sp_buf_sz),
                     "spmv bufSz");
      if (sp_buf_sz > 0) check_cuda(cudaMalloc(&d_sp_buf, sp_buf_sz), "d_sp_buf");
    } else {
      check_cusparse(cusparseCreateDnMat(&matX, total_cols, (int64_t)F, (int64_t)F, d_x_all,
                                         CUDA_R_32F, CUSPARSE_ORDER_ROW),
                     "matX");
      check_cusparse(cusparseCreateDnMat(&matY, (int64_t)loc_rows, (int64_t)F, (int64_t)F, d_y,
                                         CUDA_R_32F, CUSPARSE_ORDER_ROW),
                     "matY");
      check_cusparse(cusparseSpMM_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                             CUSPARSE_OPERATION_NON_TRANSPOSE, &sp_alpha, matA,
                                             matX, &sp_beta, matY, CUDA_R_32F,
                                             CUSPARSE_SPMM_ALG_DEFAULT, &sp_buf_sz),
                     "spmm bufSz");
      if (sp_buf_sz > 0) check_cuda(cudaMalloc(&d_sp_buf, sp_buf_sz), "d_sp_buf");
      check_cusparse(cusparseSpMM_preprocess(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                             CUSPARSE_OPERATION_NON_TRANSPOSE, &sp_alpha, matA,
                                             matX, &sp_beta, matY, CUDA_R_32F,
                                             CUSPARSE_SPMM_ALG_DEFAULT, d_sp_buf),
                     "spmm preprocess");
    }
  }
  check_cuda(cudaStreamSynchronize(stream), "init sync");

  auto do_halo_comm = [&]() {
    if (n_send > 0) {
      int64_t se = (int64_t)n_send * F;
      k_pack_halo_f32<<<(int)((se + 255) / 256), 256, 0, stream>>>(n_send, F, d_send_idx, d_x_loc,
                                                                   d_send_buf);
    }
    if (nranks > 1) {
      check_nccl(ncclGroupStart(), "ncclGroupStart");
      for (int p = 0; p < nranks; ++p) {
        if (p == rank) continue;
        if (send_cnt[(size_t)p] > 0) {
          check_nccl(ncclSend(d_send_buf + (int64_t)send_disp[(size_t)p] * F,
                              (size_t)send_cnt[(size_t)p] * (size_t)F, ncclFloat32, p, nccl_comm,
                              stream),
                     "ncclSend");
        }
        if (recv_cnt[(size_t)p] > 0) {
          check_nccl(ncclRecv(d_x_ghost + (int64_t)recv_disp[(size_t)p] * F,
                              (size_t)recv_cnt[(size_t)p] * (size_t)F, ncclFloat32, p, nccl_comm,
                              stream),
                     "ncclRecv");
        }
      }
      check_nccl(ncclGroupEnd(), "ncclGroupEnd");
    }
  };

  auto do_spmm_comp = [&]() {
    if (loc_rows <= 0) return;
    if (loc_nnz <= 0) {
      check_cuda(cudaMemsetAsync(d_y, 0, (size_t)loc_rows * (size_t)F * sizeof(float), stream),
                 "zero y");
    } else if (F == 1) {
      check_cusparse(cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &sp_alpha, matA,
                                  vecX, &sp_beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                                  d_sp_buf),
                     "cusparseSpMV");
    } else {
      check_cusparse(cusparseSpMM(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                  CUSPARSE_OPERATION_NON_TRANSPOSE, &sp_alpha, matA, matX,
                                  &sp_beta, matY, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT,
                                  d_sp_buf),
                     "cusparseSpMM");
    }
  };

  // Correctness check: X = 1.0 => sum(Y) == glob_nnz * F.
  do_halo_comm();
  do_spmm_comp();
  check_cuda(cudaMemsetAsync(d_chk, 0, sizeof(double), stream), "zero chk");
  if (x_elems > 0) {
    k_sum_f64<<<(int)((x_elems + 255) / 256), 256, 0, stream>>>(x_elems, d_y, d_chk);
  }
  double loc_sum = 0.0, glob_sum = 0.0;
  check_cuda(cudaMemcpyAsync(&loc_sum, d_chk, sizeof(double), cudaMemcpyDeviceToHost, stream),
             "cpy chk");
  check_cuda(cudaStreamSynchronize(stream), "chk sync");
  MPI_Allreduce(&loc_sum, &glob_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double expect_sum = (double)glob_nnz * (double)F;
  bool chk_ok = (std::fabs(glob_sum - expect_sum) <= std::max(1.0, expect_sum * 1e-4));

  // Warmup
  for (int i = 0; i < warmup; ++i) {
    do_halo_comm();
    do_spmm_comp();
  }
  check_cuda(cudaStreamSynchronize(stream), "warmup sync");
  MPI_Barrier(MPI_COMM_WORLD);

  // Timed iterations (separate comm and comp GPU events).
  cudaEvent_t ev0, ev1, ev2;
  check_cuda(cudaEventCreate(&ev0), "ev0");
  check_cuda(cudaEventCreate(&ev1), "ev1");
  check_cuda(cudaEventCreate(&ev2), "ev2");

  double sum_comm_ms = 0.0, sum_comp_ms = 0.0;
  auto t_wall0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    check_cuda(cudaEventRecord(ev0, stream), "rec ev0");
    do_halo_comm();
    check_cuda(cudaEventRecord(ev1, stream), "rec ev1");
    do_spmm_comp();
    check_cuda(cudaEventRecord(ev2, stream), "rec ev2");
    check_cuda(cudaEventSynchronize(ev2), "sync ev2");
    float cm = 0.0f, cp = 0.0f;
    check_cuda(cudaEventElapsedTime(&cm, ev0, ev1), "el comm");
    check_cuda(cudaEventElapsedTime(&cp, ev1, ev2), "el comp");
    sum_comm_ms += cm;
    sum_comp_ms += cp;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();

  double avg_comm = sum_comm_ms / iters;
  double avg_comp = sum_comp_ms / iters;
  double max_comm = 0.0, max_comp = 0.0;
  MPI_Allreduce(&avg_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&avg_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  double iter_ms = wall_ms / iters;

  if (rank == 0) {
    double be_iters = -1.0;
    if (part_ms > 0.0 && base_iter_ms > iter_ms + 1e-9) {
      be_iters = part_ms / (base_iter_ms - iter_ms);
    }
    const double km1_per_nnz = (glob_nnz > 0) ? ((double)tot_km1 / (double)glob_nnz) : 0.0;
    const double km1_per_n = (n > 0) ? ((double)tot_km1 / (double)n) : 0.0;
    const bool block_cheap = (mode == "block" && km1_per_nnz < 0.005 && nnz_skew < 1.05);
    std::printf(
        "SPMM_BENCH name=%s mode=%s backend=cusparse ranks=%d F=%d n=%d nnz=%lld km1=%lld "
        "km1_per_nnz=%.5f km1_per_n=%.4f "
        "node_size=%d intra_km1=%lld inter_km1=%lld intra_bytes=%lld inter_bytes=%lld inter_pct=%.1f "
        "theo_bytes=%lld actual_bytes=%lld max_rank_bytes=%lld byte_skew=%.3f "
        "min_nnz=%lld max_nnz=%lld nnz_skew=%.3f "
        "comm_ms=%.4f comp_ms=%.4f iter_ms=%.4f chk=%d",
        name.c_str(), mode.c_str(), nranks, F, n, (long long)glob_nnz,
        (long long)tot_km1, km1_per_nnz, km1_per_n, eff_node_size, (long long)intra_km1,
        (long long)inter_km1, (long long)intra_bytes, (long long)inter_bytes, inter_pct,
        (long long)theo_bytes, (long long)actual_bytes_sum, (long long)max_rank_bytes, byte_skew,
        (long long)min_rank_nnz, (long long)max_rank_nnz, nnz_skew, max_comm, max_comp, iter_ms,
        chk_ok ? 1 : 0);
    if (block_cheap) std::printf(" block_cheap=1");
    if (be_iters >= 0.0) std::printf(" break_even_iters=%.1f", be_iters);
    std::printf("\n");
    std::fflush(stdout);
  }

  if (matA) cusparseDestroySpMat(matA);
  if (matX) cusparseDestroyDnMat(matX);
  if (matY) cusparseDestroyDnMat(matY);
  if (vecX) cusparseDestroyDnVec(vecX);
  if (vecY) cusparseDestroyDnVec(vecY);
  if (sp_handle) cusparseDestroy(sp_handle);
  if (d_sp_buf) cudaFree(d_sp_buf);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaEventDestroy(ev2);
  if (d_row_ptr) cudaFree(d_row_ptr);
  if (d_row_ptr32) cudaFree(d_row_ptr32);
  if (d_col_idx) cudaFree(d_col_idx);
  if (d_col_idx64) cudaFree(d_col_idx64);
  if (d_vals) cudaFree(d_vals);
  if (d_send_idx) cudaFree(d_send_idx);
  if (d_send_buf) cudaFree(d_send_buf);
  if (d_x_all) cudaFree(d_x_all);
  if (d_y) cudaFree(d_y);
  if (d_chk) cudaFree(d_chk);
  cudaStreamDestroy(stream);
  ncclCommDestroy(nccl_comm);
  MPI_Finalize();
  return chk_ok ? 0 : 1;
}

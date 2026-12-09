#include <mpi.h>
#include <zoltan.h>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "mpi/mpi_cuda_kernels.hpp"
#include "mpi/mpi_dist.hpp"

#ifndef DIST_MPI_CUDA
// CPU stubs so src/mpi/mpi_dist.cpp links in non-CUDA Zoltan builds.
bool dist_cuda_available() { return false; }
bool dist_cuda_p2p_nvlink_available() { return false; }
bool dist_cuda_stage_alltoallv_prep(int, const int*, int, int**, int**) { return false; }
bool dist_cuda_stage_alltoallv_finish(int, int*) { return false; }
bool dist_cuda_comm_ensure(int, int, int**, int**) { return false; }
bool dist_cuda_copy_d2d(int*, const int*, int) { return false; }
void dist_cuda_sync_device() {}
bool dist_cuda_nccl_available() { return false; }
bool dist_cuda_nccl_get_unique_id(uint8_t[128]) { return false; }
bool dist_cuda_nccl_init_node(uint64_t, int, int, const uint8_t[128]) { return false; }
bool dist_cuda_nccl_alltoallv(uint64_t, int, int, int, const int*, const int*, const int*,
                              const int*, const int*, int*) {
    return false;
}
void dist_cuda_nccl_destroy(uint64_t) {}
bool dist_cuda_sort_u64_u32(int, uint64_t*, uint32_t*) { return false; }
bool dist_cuda_build_inc_from_pairs(int, int64_t, const uint64_t*, std::vector<int64_t>&,
                                    std::vector<int>&) {
    return false;
}
bool dist_cuda_remap_small_owned(int, int, int, int, bool, const int*, const int*, int,
                                 const int64_t*, const int*, std::vector<int>&,
                                 std::vector<uint64_t>&, std::vector<int>&, std::vector<int64_t>&,
                                 std::vector<int>&) {
    return false;
}
#endif

struct HGContext {
    const DistGraph* g = nullptr;
    int v_start = 0;
    int my_v_count = 0;
};

static int get_num_vertices(void* data, int* ierr) {
    HGContext* ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    return ctx->my_v_count;
}

static void get_vertex_list(void* data, int sizeGID, int sizeLID, ZOLTAN_ID_PTR globalID,
                            ZOLTAN_ID_PTR localID, int wgt_dim, float* obj_wgts, int* ierr) {
    (void)sizeGID;
    (void)sizeLID;
    (void)wgt_dim;
    (void)obj_wgts;
    HGContext* ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    for (int i = 0; i < ctx->my_v_count; i++) {
        globalID[i] = (ZOLTAN_ID_TYPE)(ctx->v_start + i);
        localID[i] = (ZOLTAN_ID_TYPE)i;
    }
}

static void get_hg_size(void* data, int* num_lists, int* num_nonzeroes, int* format, int* ierr) {
    HGContext* ctx = (HGContext*)data;
    if (ctx->g->owned_data.size() > (size_t)INT_MAX || ctx->g->owned_ids.size() > (size_t)INT_MAX) {
        *ierr = ZOLTAN_FATAL;
        return;
    }
    *ierr = ZOLTAN_OK;
    *num_lists = (int)ctx->g->owned_ids.size();
    *num_nonzeroes = (int)ctx->g->owned_data.size();
    *format = ZOLTAN_COMPRESSED_EDGE;
}

static void get_hg(void* data, int sizeGID, int num_edges, int num_nonzeroes, int format,
                   ZOLTAN_ID_PTR edgeGID, int* edgePtr, ZOLTAN_ID_PTR pinGID, int* ierr) {
    (void)sizeGID;
    HGContext* ctx = (HGContext*)data;
    const DistGraph* g = ctx->g;
    if (format != ZOLTAN_COMPRESSED_EDGE || num_edges != (int)g->owned_ids.size() ||
        num_nonzeroes != (int)g->owned_data.size()) {
        *ierr = ZOLTAN_FATAL;
        return;
    }
    *ierr = ZOLTAN_OK;
    for (int i = 0; i < num_edges; i++) {
        edgeGID[i] = (ZOLTAN_ID_TYPE)g->owned_ids[(size_t)i];
        edgePtr[i] = (int)g->owned_ptr[(size_t)i];
    }
    for (int i = 0; i < num_nonzeroes; i++) {
        pinGID[i] = (ZOLTAN_ID_TYPE)g->owned_data[(size_t)i];
    }
}

int main(int argc, char** argv) {
    int rank, num_procs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    float ver;
    Zoltan_Initialize(argc, argv, &ver);

    std::string mtx_path = "";
    std::string out_part = "";
    int k = 2;
    float eps = 0.05f;
    int debug = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mtx") && i + 1 < argc)
            mtx_path = argv[++i];
        else if (!strcmp(argv[i], "--k") && i + 1 < argc)
            k = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--part") && i + 1 < argc)
            out_part = argv[++i];
        else if (!strcmp(argv[i], "--eps") && i + 1 < argc)
            eps = std::atof(argv[++i]);
        else if (!strcmp(argv[i], "--debug") && i + 1 < argc)
            debug = std::atoi(argv[++i]);
    }

    if (mtx_path.empty()) {
        if (rank == 0)
            std::cerr << "Usage: zoltan_part --mtx <file.mtx> [--k 2] [--eps 0.05] [--part out.part]\n";
        MPI_Finalize();
        return 1;
    }

    // Stream and distribute columns across MPI ranks without replicating full CSR on every rank.
    // fanout=false + high hub_cap keeps every net whole in g.owned_* on its owning rank.
    MPI_Barrier(MPI_COMM_WORLD);
    auto t_load0 = std::chrono::high_resolution_clock::now();
    DistGraph g = load_and_slice_mtx_parallel(mtx_path, rank, num_procs, false, 1000000000,
                                              MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    int nverts = g.n;
    int v_start = g.v0[rank];
    int my_v_count = g.v0[rank + 1] - g.v0[rank];

    HGContext ctx;
    ctx.g = &g;
    ctx.v_start = v_start;
    ctx.my_v_count = my_v_count;

    if (rank == 0 && debug > 0) {
        std::cout << "[zoltan_part] loaded n=" << nverts << " nnets=" << g.nnets
                  << " load_ms=" << load_ms << " procs=" << num_procs << std::endl;
    }

    struct Zoltan_Struct* zz = Zoltan_Create(MPI_COMM_WORLD);
    std::string dbg_s = std::to_string(debug);
    Zoltan_Set_Param(zz, "DEBUG_LEVEL", dbg_s.c_str());
    if (debug > 0) Zoltan_Set_Param(zz, "PHG_OUTPUT_LEVEL", "1");
    Zoltan_Set_Param(zz, "LB_METHOD", "HYPERGRAPH");
    Zoltan_Set_Param(zz, "HYPERGRAPH_PACKAGE", "PHG");
    Zoltan_Set_Param(zz, "LB_APPROACH", "PARTITION");
    Zoltan_Set_Param(zz, "NUM_GID_ENTRIES", "1");
    Zoltan_Set_Param(zz, "NUM_LID_ENTRIES", "1");
    Zoltan_Set_Param(zz, "RETURN_LISTS", "PART");
    Zoltan_Set_Param(zz, "OBJ_WEIGHT_DIM", "0");
    Zoltan_Set_Param(zz, "EDGE_WEIGHT_DIM", "0");
    Zoltan_Set_Param(zz, "NUM_GLOBAL_PARTS", std::to_string(k).c_str());
    Zoltan_Set_Param(zz, "IMBALANCE_TOL", std::to_string(1.0f + eps).c_str());
    Zoltan_Set_Param(zz, "PHG_CUT_OBJECTIVE", "HYPEREDGES");  // connectivity / km1

    Zoltan_Set_Num_Obj_Fn(zz, get_num_vertices, &ctx);
    Zoltan_Set_Obj_List_Fn(zz, get_vertex_list, &ctx);
    Zoltan_Set_HG_Size_CS_Fn(zz, get_hg_size, &ctx);
    Zoltan_Set_HG_CS_Fn(zz, get_hg, &ctx);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t0 = std::chrono::high_resolution_clock::now();

    int changes, numGidEntries, numLidEntries, numImport, numExport;
    ZOLTAN_ID_PTR importGlobalGids, importLocalGids, exportGlobalGids, exportLocalGids;
    int *importProcs, *importToPart, *exportProcs, *exportToPart;

    int rc = Zoltan_LB_Partition(zz, &changes, &numGidEntries, &numLidEntries, &numImport,
                                 &importGlobalGids, &importLocalGids, &importProcs, &importToPart,
                                 &numExport, &exportGlobalGids, &exportLocalGids, &exportProcs,
                                 &exportToPart);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (rc != ZOLTAN_OK) {
        if (rank == 0) std::cerr << "Zoltan_LB_Partition returned error: " << rc << "\n";
        Zoltan_Destroy(&zz);
        MPI_Finalize();
        return 1;
    }

    std::vector<int> my_parts(my_v_count, rank % k);
    for (int i = 0; i < numExport; i++) {
        my_parts[exportLocalGids[i]] = exportToPart[i];
    }

    Zoltan_LB_Free_Part(&importGlobalGids, &importLocalGids, &importProcs, &importToPart);
    Zoltan_LB_Free_Part(&exportGlobalGids, &exportLocalGids, &exportProcs, &exportToPart);
    Zoltan_Destroy(&zz);

    std::vector<int> recv_counts(num_procs);
    std::vector<int> displs(num_procs);
    for (int p = 0; p < num_procs; p++) {
        recv_counts[p] = g.v0[p + 1] - g.v0[p];
        displs[p] = g.v0[p];
    }

    std::vector<int> all_parts(nverts);
    MPI_Allgatherv(my_parts.data(), my_v_count, MPI_INT, all_parts.data(), recv_counts.data(),
                   displs.data(), MPI_INT, MPI_COMM_WORLD);

    long long loc_cut_net = 0;
    long long loc_km1 = 0;
    std::vector<int> seen(k, -1);
    for (size_t i = 0; i < g.owned_ids.size(); i++) {
        int tag = (int)i;
        int lambda = 0;
        for (int64_t t = g.owned_ptr[i]; t < g.owned_ptr[i + 1]; t++) {
            int v = g.owned_data[(size_t)t];
            if (v < 0 || v >= nverts) continue;
            int p = all_parts[(size_t)v];
            if (p >= 0 && p < k && seen[(size_t)p] != tag) {
                seen[(size_t)p] = tag;
                lambda++;
            }
        }
        if (lambda > 1) {
            loc_cut_net += 1;
            loc_km1 += (lambda - 1);
        }
    }

    long long cut_net = 0;
    long long cut_km1 = 0;
    MPI_Reduce(&loc_cut_net, &cut_net, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_km1, &cut_km1, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::vector<long long> part_sizes(k, 0);
        for (int v = 0; v < nverts; v++) {
            int p = all_parts[(size_t)v];
            if (p >= 0 && p < k) part_sizes[(size_t)p]++;
        }
        long long max_size = 0;
        for (int p = 0; p < k; p++) {
            if (part_sizes[(size_t)p] > max_size) max_size = part_sizes[(size_t)p];
        }
        double opt = (double)nverts / k;
        double imb = (opt > 0) ? ((double)max_size / opt - 1.0) : 0.0;

        std::cout << "RES: zoltan_cut=" << cut_net << " km1=" << cut_km1 << " imb=" << imb
                  << " ms=" << ms << " load_ms=" << load_ms << " procs=" << num_procs << "\n";

        if (!out_part.empty()) {
            std::ofstream f(out_part);
            for (int v = 0; v < nverts; v++) {
                f << all_parts[(size_t)v] << "\n";
            }
        }
    }

    MPI_Finalize();
    return 0;
}

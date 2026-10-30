#include <mpi.h>
#include <zoltan.h>
#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "../src/mm_loader.hpp"

struct HGContext {
    int my_v_count;
    std::vector<ZOLTAN_ID_TYPE> vtx_gids;
    std::vector<int> vtx_ptr;
    std::vector<ZOLTAN_ID_TYPE> edge_gids;
};

static int get_num_vertices(void *data, int *ierr) {
    HGContext *ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    return ctx->my_v_count;
}

static void get_vertex_list(void *data, int sizeGID, int sizeLID,
                            ZOLTAN_ID_PTR globalID, ZOLTAN_ID_PTR localID,
                            int wgt_dim, float *obj_wgts, int *ierr) {
    HGContext *ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    for (int i = 0; i < ctx->my_v_count; i++) {
        globalID[i] = ctx->vtx_gids[i];
        localID[i] = i;
    }
}

static void get_hg_size(void *data, int *num_lists, int *num_nonzeroes,
                        int *format, int *ierr) {
    HGContext *ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    *num_lists = ctx->my_v_count;
    *num_nonzeroes = (int)ctx->edge_gids.size();
    *format = ZOLTAN_COMPRESSED_VERTEX;
}

static void get_hg(void *data, int sizeGID, int num_vertices, int num_nonzeroes,
                   int format, ZOLTAN_ID_PTR vtxGID, int *edgePtr,
                   ZOLTAN_ID_PTR edgeGID, int *ierr) {
    HGContext *ctx = (HGContext*)data;
    *ierr = ZOLTAN_OK;
    if (format != ZOLTAN_COMPRESSED_VERTEX || num_vertices != ctx->my_v_count || num_nonzeroes != (int)ctx->edge_gids.size()) {
        *ierr = ZOLTAN_FATAL;
        return;
    }
    for (int i = 0; i < ctx->my_v_count; i++) {
        vtxGID[i] = ctx->vtx_gids[i];
        edgePtr[i] = ctx->vtx_ptr[i];
    }
    for (size_t i = 0; i < ctx->edge_gids.size(); i++) {
        edgeGID[i] = ctx->edge_gids[i];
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

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mtx") && i + 1 < argc) mtx_path = argv[++i];
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--part") && i + 1 < argc) out_part = argv[++i];
        else if (!strcmp(argv[i], "--eps") && i + 1 < argc) eps = std::atof(argv[++i]);
    }

    if (mtx_path.empty()) {
        if (rank == 0) std::cerr << "Usage: zoltan_part --mtx <file.mtx> [--k 2] [--part out.part]\n";
        MPI_Finalize();
        return 1;
    }

    // Load MTX
    CSR mat = load_matrix_market(mtx_path);
    int nverts = mat.nrows;
    int nnets = mat.ncols;

    int v_start = (int)((long long)rank * nverts / num_procs);
    int v_end = (int)((long long)(rank + 1) * nverts / num_procs);
    int my_v_count = v_end - v_start;

    HGContext ctx;
    ctx.my_v_count = my_v_count;
    ctx.vtx_gids.resize(my_v_count);
    ctx.vtx_ptr.resize(my_v_count);

    int pin_count = 0;
    for (int i = 0; i < my_v_count; i++) {
        int v = v_start + i;
        ctx.vtx_gids[i] = v;
        ctx.vtx_ptr[i] = pin_count;
        pin_count += (mat.row_ptr[v + 1] - mat.row_ptr[v]);
    }
    ctx.edge_gids.resize(pin_count);
    int idx = 0;
    for (int i = 0; i < my_v_count; i++) {
        int v = v_start + i;
        for (int p = mat.row_ptr[v]; p < mat.row_ptr[v + 1]; p++) {
            ctx.edge_gids[idx++] = mat.col[p];
        }
    }

    struct Zoltan_Struct *zz = Zoltan_Create(MPI_COMM_WORLD);
    Zoltan_Set_Param(zz, "DEBUG_LEVEL", "0");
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
    Zoltan_Set_Param(zz, "PHG_CUT_OBJECTIVE", "HYPEREDGES"); // connectivity / km1

    Zoltan_Set_Num_Obj_Fn(zz, get_num_vertices, &ctx);
    Zoltan_Set_Obj_List_Fn(zz, get_vertex_list, &ctx);
    Zoltan_Set_HG_Size_CS_Fn(zz, get_hg_size, &ctx);
    Zoltan_Set_HG_CS_Fn(zz, get_hg, &ctx);

    MPI_Barrier(MPI_COMM_WORLD);
    auto t0 = std::chrono::high_resolution_clock::now();

    int changes, numGidEntries, numLidEntries, numImport, numExport;
    ZOLTAN_ID_PTR importGlobalGids, importLocalGids, exportGlobalGids, exportLocalGids;
    int *importProcs, *importToPart, *exportProcs, *exportToPart;

    int rc = Zoltan_LB_Partition(zz, &changes, &numGidEntries, &numLidEntries,
                                 &numImport, &importGlobalGids, &importLocalGids, &importProcs, &importToPart,
                                 &numExport, &exportGlobalGids, &exportLocalGids, &exportProcs, &exportToPart);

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

    // Gather to rank 0
    std::vector<int> recv_counts(num_procs);
    std::vector<int> displs(num_procs);
    for (int p = 0; p < num_procs; p++) {
        int s = (int)((long long)p * nverts / num_procs);
        int e = (int)((long long)(p + 1) * nverts / num_procs);
        recv_counts[p] = e - s;
        displs[p] = s;
    }

    std::vector<int> all_parts;
    if (rank == 0) all_parts.resize(nverts);

    MPI_Gatherv(my_parts.data(), my_v_count, MPI_INT,
                all_parts.data(), recv_counts.data(), displs.data(), MPI_INT,
                0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Calculate hyperedge connectivity cut: sum (lambda(e) - 1)
        // mat has column indices as net IDs
        std::vector<std::vector<int>> net_pins(nnets);
        for (int v = 0; v < nverts; v++) {
            for (int p = mat.row_ptr[v]; p < mat.row_ptr[v + 1]; p++) {
                int net = mat.col[p];
                if (net >= 0 && net < nnets) {
                    net_pins[net].push_back(v);
                }
            }
        }

        long long cut_connectivity = 0;
        for (int net = 0; net < nnets; net++) {
            if (net_pins[net].empty()) continue;
            unsigned int mask = 0;
            for (int v : net_pins[net]) {
                int p = all_parts[v];
                if (p >= 0 && p < 32) mask |= (1u << p);
            }
            int lambda = __builtin_popcount(mask);
            if (lambda > 1) {
                cut_connectivity += (lambda - 1);
            }
        }

        // Calculate balance
        std::vector<long long> part_sizes(k, 0);
        for (int v = 0; v < nverts; v++) {
            int p = all_parts[v];
            if (p >= 0 && p < k) part_sizes[p]++;
        }
        long long max_size = 0;
        for (int p = 0; p < k; p++) {
            if (part_sizes[p] > max_size) max_size = part_sizes[p];
        }
        double opt = (double)nverts / k;
        double imb = (opt > 0) ? ((double)max_size / opt - 1.0) : 0.0;

        std::cout << "RES: zoltan_cut=" << cut_connectivity
                  << " imb=" << imb
                  << " ms=" << ms
                  << " procs=" << num_procs << "\n";

        if (!out_part.empty()) {
            std::ofstream f(out_part);
            for (int v = 0; v < nverts; v++) {
                f << all_parts[v] << "\n";
            }
        }
    }

    MPI_Finalize();
    return 0;
}

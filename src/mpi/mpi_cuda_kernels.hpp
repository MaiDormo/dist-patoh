#pragma once

#include <cstdint>
#include <vector>

// CUDA helpers still used by the host DistGraph loader / remap path that feeds
// the pure-GPU engine. V1 GpuClusterGraph / GpuJetGraph accelerators were removed
// with the host multilevel MPI partitioner.

// Returns true when built with CUDA support and at least one CUDA device is
// visible to the calling rank. Selects device via local rank env precedence:
// OMPI_COMM_WORLD_LOCAL_RANK > MPI_LOCALRANKID > SLURM_LOCALID.
bool dist_cuda_available();

// Hardware topology probe for capability gating (NVLink P2P).
bool dist_cuda_p2p_nvlink_available();

// Reusable GPU staging buffers for CUDA-aware MPI_Alltoallv / node_comm exchange.
bool dist_cuda_stage_alltoallv_prep(int st, const int* h_sb, int rt,
                                    int** out_d_sb, int** out_d_rb);
bool dist_cuda_stage_alltoallv_finish(int rt, int* h_rb);
bool dist_cuda_comm_ensure(int st, int rt, int** out_d_sb, int** out_d_rb);
bool dist_cuda_copy_d2d(int* dst, const int* src, int count);
void dist_cuda_sync_device();

// Optional intra-node NCCL P2P communicator helpers (enabled when DIST_MPI_NCCL is built).
bool dist_cuda_nccl_available();
bool dist_cuda_nccl_get_unique_id(uint8_t out_id[128]);
bool dist_cuda_nccl_init_node(uint64_t comm_key, int local_rank, int local_size,
                              const uint8_t id[128]);
bool dist_cuda_nccl_alltoallv(uint64_t comm_key, int local_rank, int local_size,
                              int rank_base, const int* sc, const int* sd,
                              const int* d_sb, const int* rc, const int* rd,
                              int* d_rb);
void dist_cuda_nccl_destroy(uint64_t comm_key);

bool dist_cuda_sort_u64_u32(int count, uint64_t* keys_inout, uint32_t* vals_inout);

// GPU incidence CSR builder: deduplicates & sorts (lv, e) keys using CUB + cudaMemPool_t.
bool dist_cuda_build_inc_from_pairs(int loc, int64_t npairs, const uint64_t* lv_e_pairs,
                                    std::vector<int64_t>& out_inc_ptr,
                                    std::vector<int>& out_inc_data);

// GPU small-net remap + sort/unique + hash64 + majority-owner routing (handles nets len <= 64).
bool dist_cuda_remap_small_owned(int n, int n_new, int nranks, int rank,
                                 bool majority_owner, const int* v0_arr,
                                 const int* map_arr, int n_owned,
                                 const int64_t* owned_ptr, const int* owned_data,
                                 std::vector<int>& out_new_len,
                                 std::vector<uint64_t>& out_hash,
                                 std::vector<int>& out_dest,
                                 std::vector<int64_t>& out_off,
                                 std::vector<int>& out_pins);

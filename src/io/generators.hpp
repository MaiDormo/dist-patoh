#pragma once
#include "io/csr.hpp"
#include <string>

// All generators keep columns sorted within each row.
CSR gen_band(int n, int half_bw, unsigned seed = 42);
CSR gen_mesh2d(int nx, int ny);                       // 5-point stencil, mesh-like
CSR gen_random_uniform(int n, int avg_nnz, unsigned seed = 42);
CSR gen_rmat(int n, int avg_nnz, unsigned seed = 42);  // skewed / power-law-ish
CSR gen_block_diag(int n, int nblocks, int avg_nnz, double noise = 0.001,
                   unsigned seed = 42);  // NLR-like clustered + a little noise

CSR make_csr_from_triplets(int nrows, int ncols,
                            std::vector<int>& rows, std::vector<int>& cols);

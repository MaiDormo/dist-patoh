#pragma once

#include <cstdint>

#include "gpu/device_comm.hpp"
#include "gpu/device_dist_graph.hpp"

namespace gpu {
namespace detail {

// 100% GPU-resident CTA-per-seed batched coarsest bisection solver (zero CPU graph transfers).
// Eligible for unified 1-rank graphs (`rep->nranks == 1`, `rep->hub_ids.len == 0`,
// `2 <= rep->n <= 2048`, `rep->owned_ids.len <= 2000000`).
// Runs batched GPU Spectral (Dipole + Fiedler) with parallel difference-array sweep cuts,
// CTA-batched sequential GGGP + exact 2-way FM in shared memory, and top-K 1-for-1 2-opt
// + relaxed-cap escape polish, writing the winning partition to `rep->part`.
bool solve_coarsest_batched_gpu(const DeviceComm& self_dc, DeviceDistGraph* rep, double eps,
                                uint64_t seed, bool locked_part, int64_t* out_w0, int64_t* out_w1,
                                int64_t* out_cut);

}  // namespace detail
}  // namespace gpu

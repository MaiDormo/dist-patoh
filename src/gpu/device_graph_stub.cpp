#include "gpu/device_dist_graph.hpp"

namespace gpu {

bool gpu_set_device_for_rank(int) { return false; }

bool gpu_alloc(void**, size_t) { return false; }

void gpu_free(void*) {}

bool gpu_h2d(void*, const void*, size_t) { return false; }

bool gpu_d2h(void*, const void*, size_t) { return false; }

bool upload_from_host(const DistGraph&, DeviceDistGraph*) { return false; }

bool download_to_host(const DeviceDistGraph&, DistGraph*) { return false; }

}  // namespace gpu

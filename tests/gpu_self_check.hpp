#pragma once

namespace gpu {
struct DeviceComm;
}

bool run_gpu_self_checks(const gpu::DeviceComm& dc, int rank, int nranks);
bool run_gpu_determinism_checks(const gpu::DeviceComm& dc, int rank, int nranks);

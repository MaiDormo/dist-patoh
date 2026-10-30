#pragma once
#include "csr.hpp"

// Real METIS wrapper when compiled with -DUSE_METIS, otherwise returns
// natural order and sets used_fallback=true so the CSV stays honest.
std::vector<int> reorder_metis(const CSR& a, int nparts, bool& used_fallback);

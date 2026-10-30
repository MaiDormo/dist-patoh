#pragma once
#include "csr.hpp"

// Reverse Cuthill-McKee on the symmetrized pattern. Self-contained, no deps.
std::vector<int> reorder_rcm(const CSR& a);

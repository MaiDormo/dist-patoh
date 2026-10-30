#pragma once
#include "csr.hpp"

// Cheap "Gray" ordering: sort rows by Gray code rank of their index.
// This is the fast-but-weak baseline the paper calls Gray (fastest reorder).
std::vector<int> reorder_gray(int n);

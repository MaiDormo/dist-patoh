#pragma once
#include "io/csr.hpp"
#include <string>

// Minimal Matrix Market coordinate reader (.mtx). Handles symmetric by
// expanding off-diagonals. Values default to 1.0 if pattern-only.
CSR load_matrix_market(const std::string& path);

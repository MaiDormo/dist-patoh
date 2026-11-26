#include "io/mm_loader.hpp"
#include "io/generators.hpp"
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

CSR load_matrix_market(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);

  bool symmetric = false;
  std::string line;
  // Banner: skip comment lines (the qualifier may carry `symmetric`).
  while (std::getline(f, line)) {
    std::string low = line;
    for (auto& ch : low) ch = (char)tolower((unsigned char)ch);
    if (low.find("symmetric") != std::string::npos) symmetric = true;
    if (!line.empty() && line[0] != '%') break;
  }
  int nrows = 0, ncols = 0, nnz = 0;
  {
    std::istringstream ss(line);
    if (!(ss >> nrows >> ncols >> nnz) || nrows < 0 || ncols < 0 || nnz < 0)
      throw std::runtime_error("bad mtx size line: " + path);
  }
  std::vector<int> rows, cols;
  rows.reserve((size_t)nnz * (symmetric ? 2 : 1));
  cols.reserve((size_t)nnz * (symmetric ? 2 : 1));
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '%') continue;
    std::istringstream ss(line);
    int r = 0, c = 0;
    if (!(ss >> r >> c)) continue;
    --r;
    --c;
    if (r < 0 || r >= nrows || c < 0 || c >= ncols) continue;
    rows.push_back(r);
    cols.push_back(c);
    if (symmetric && r != c) {
      rows.push_back(c);
      cols.push_back(r);
    }
  }
  return make_csr_from_triplets(nrows, ncols, rows, cols);
}

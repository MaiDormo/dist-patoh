# Round 2 Cluster CUDA+MPI Verification Report (`baldo` / `edu01`)

**Date:** 2026-11-15  
**Commit Tested:** `dfd9e6e` (`origin/main` on `/home/elia.gatti/dist-patoh`)  
**Hardware & Slurm Allocation:** Node `edu01` (`--partition=edu-medium --account=vella.edu --nodes=1 --ntasks=1 --cpus-per-task=16 --gres=gpu:2`), `2x NVIDIA A30 (24 GB)` HBM, `USE_CUDA=ON` (`CUDA/12.5.0`, OpenMPI `4.1.5-GCC-12.3.0`, GCCcore `13.3.0`, `OMP_NUM_THREADS=1`).  
**Result Summary:** **126/126** cluster runs passed (`ok=1`, `balanced=1`, zero failures) across Slurm jobs `1541608` (46 runs) and `1541620` (80 runs; `COMPLETED`, `01:53:25`, exit `0:0`, `CLUSTER_BC_DONE fail=0`).

---

## 1. Build & Self-Check Gates (`USE_CUDA=ON`)

- **CMake/CUDA Build (`cluster-cuda` preset, excluding broken `hw_probe` target missing MPI include path):** `BUILD_OK` on both `1541608` and `1541620` (`eval_dist_mpi`, `check_dist_patoh`, `eval_refine_scale`, `eval_owned`, `eval_resident` built cleanly with `DIST_MPI_CUDA`).
- **Correctness Gates (`1541608`):** `check_dist_patoh` passed (`CHECK_RC=0`), and `eval_dist_mpi --self-check` across `np=1, 2, 4, 8` completed cleanly before Suite A.

---

## 2. Suite A: Quality, `--net-dedup`, `--det-jet` + `--eject-chain`, and `--twin-contract` + `--minhash-chunk 4` ([round2_suite_a_cluster.csv](file:///home/elia/university/dist-patoh/docs/round2_suite_a_cluster.csv))

All **48/48** runs (`P=4, k=2, eps=0.05, seed=1`, `ok=1, balanced=1`) completed (`46` in `1541608`, plus `soc-LiveJournal1` `r2_det_jet` & `r2_combo` tail in `1541620`).

| Graph | $n$ | `r1_base` (cut / `ms_local` / wall) | `r1_best` (cut / `ms_local` / wall / dev) | `r2_net_dedup` (cut / `ms_local` / wall / dev) | `r2_det_jet` (cut $\Delta\%$ / `ms_local` / wall) | `r2_combo` (cut $\Delta\%$ / `ms_local` / wall) |
|---|---:|---:|---:|---:|---:|---:|
| `bcsstk30` | 28,924 | 812 / 774ms / 2.65s | 851 / 1873ms / 4.46s / 5.7 MB | **851** / **73ms** / **2.71s** / 5.7 MB | **833 (-2.1%)** / 56ms / 3.19s | **807 (-5.2%)** / 62ms / 3.34s |
| `cant` | 62,451 | 486 / 404ms / 2.61s | 486 / 762ms / 5.23s / 10.1 MB | **486** / **0ms** / **4.66s** / 10.1 MB | 486 (+0.0%) / 1ms / 4.11s | 486 (+0.0%) / 2ms / 7.63s |
| `consph` | 83,334 | 5018 / 3902ms / 4.34s | 5129 / 7577ms / 10.78s / 15.3 MB | **5129** / **160ms** / **3.54s** / 15.3 MB | **4916 (-4.2%)** / 160ms / 4.37s | **4850 (-5.4%)** / 361ms / 3.99s |
| `shipsec1` | 140,874 | 8946 / 4352ms / 5.11s | 8832 / 8539ms / 13.02s / 20.1 MB | **8832** / **53ms** / **4.67s** / 20.1 MB | **8304 (-6.0%)** / 55ms / 5.59s | **7830 (-11.3%)** / 183ms / 3.98s |
| `ASIC_320ks` | 321,671 | 6063 / 2082ms / 4.90s | 5971 / 3793ms / 11.94s / 6.8 MB | **5971** / **419ms** / **8.54s** / 6.8 MB | **5919 (-0.9%)** / 408ms / 10.80s | **5919 (-0.9%)** / 417ms / 11.30s |
| `torso1` | 116,158 | 8353 / 2580ms / 9.26s | 6899 / 3278ms / 20.76s / 28.0 MB | **6899** / **35ms** / **17.31s** / 28.0 MB | **6858 (-0.6%)** / 32ms / 25.74s | **2896 (-58.0%)** / 159ms / 16.08s |
| `web-Google` | 916,428 | 240011 / 37188ms / 42.22s | 104565 / 65342ms / 89.76s / 22.4 MB | **104565** / **25126ms** / **53.48s** / 18.6 MB | 173836 (+66.2%) / 23087ms / 68.20s | 130803 (+25.1%) / 23946ms / 64.67s |
| `webbase-1M` | 1,000,005 | 7226 / 5632ms / 8.00s | 8980 / 13530ms / 25.25s / 12.9 MB | **8980** / **7084ms** / **18.13s** / 12.7 MB | **7450 (-17.0%)** / 6726ms / 27.41s | 11441 (+27.4%) / 5429ms / 25.03s |
| `delaunay_n23` | 8,388,608 | — | 6178 / 347422ms / 596.85s / 219.8 MB | **6178** / **304ms** / **250.08s** / 197.0 MB | 6184 (+0.1%) / 303ms / 246.50s | 6184 (+0.1%) / 306ms / 252.58s |
| `soc-LiveJournal1` | 4,847,571 | — | 1729044 / 632714ms / 1256.03s / 549.9 MB | **1729044** / **420945ms** / **1064.23s** / 482.5 MB | **1601187 (-7.4%)** / 437847ms / 1440.18s | **1623060 (-6.1%)** / 389760ms / 1460.97s |

**Suite A Key Cluster Findings (`USE_CUDA=ON`, `2x A30`):**
- **`--net-dedup` gives 100% lossless cut parity across all 10 graphs (10/10 exact `cut` and exact `hash` match vs `r1_best`)** while dramatically accelerating `ms_local` and end-to-end runtime:
  - **`delaunay_n23` (`8,388,608` vertices):** `ms_local` drops **1,143x** (`347,422ms -> 304ms`), total wall drops **2.39x** (`596.85s -> 250.08s`), and per-rank `peak_device_bytes` drops **10.4%** (`219.8 MB -> 197.0 MB`) at identical `cut=6,178`.
  - **`shipsec1`:** `ms_local` **161x** faster (`8,539ms -> 53ms`), total **2.79x** faster (`13.02s -> 4.67s`).
  - **`torso1`:** `ms_local` **93.7x** faster (`3,278ms -> 35ms`); **`consph`:** **47.4x** (`7,577ms -> 160ms`), total **3.04x** (`10.78s -> 3.54s`).
  - **`soc-LiveJournal1` (`4,847,571` vertices):** `ms_local` **1.50x** faster (`632.7s -> 420.9s`), total saved `191.8s` (`1256.0s -> 1064.2s`), `peak_device_bytes` reduced **12.3%** (`549.9 MB -> 482.5 MB`).
- **Quality wins from `--det-jet` (`r2_det_jet`) & full `r2_combo`:**
  - **`torso1` (`r2_combo`):** **-58.0%** cut reduction (`6,899 -> 2,896`) with **1.29x** faster wall time (`20.76s -> 16.08s`).
  - **`shipsec1` (`r2_combo`):** **-11.3%** cut (`8,832 -> 7,830`) and **3.27x** faster wall (`13.02s -> 3.98s`).
  - **`soc-LiveJournal1`:** **`r2_det_jet` cuts `-7.4%` (`1,729,044 -> 1,601,187`)**; `r2_combo` cuts `-6.1%` (`1,623,060`).
  - **`webbase-1M` (`r2_det_jet`):** **-17.0%** (`8,980 -> 7,450`); **`consph` (`r2_combo`):** **-5.4%** (`5,129 -> 4,850`); **`bcsstk30` (`r2_combo`):** **-5.2%** (`851 -> 807`); **`ASIC_320ks` (`r2_det_jet` & `r2_combo`):** **-0.9%** (`5,971 -> 5,919`).
  - **`web-Google` caveat (`r2_det_jet +66.2%`, `r2_combo +25.1%`) & `webbase-1M r2_combo (+27.4%)`:** Matches local CPU behavior — strict sequential prefix filtering (`--det-jet`) / structural twin + MinHash on heterogeneous web crawl DAGs blocks correlated multi-vertex hub jumps, so `--det-jet` and `--twin-contract`/`--minhash-chunk` should remain workload-selectable rather than forced on web-crawl graphs.

---

## 3. Suite B: High-$k$ Topology Mapping, `--topo-alpha` & 2-Bit Bitplanes ([round2_suite_b_cluster.csv](file:///home/elia/university/dist-patoh/docs/round2_suite_b_cluster.csv))

All **54/54** runs (`P=8, node_size=4, eps=0.05, seed=1` across `k=8, 32, 64`, job `1541620`, `ok=1, balanced=1`) completed cleanly.

| Graph | $k$ | `kway_flat` (`cut` / `comm_vol` / `node_soed` / wall) | `kway_topo_map` (`node_soed`, $\Delta\%$ / wall) | `kway_topo_a4` (`cut` / `node_soed`, $\Delta\%$ / wall) | `peak_device_bytes` (`flat` -> `a4`) |
|---|---:|---:|---:|---:|---:|
| `bcsstk30` | 8 | 6,844 / 13,338 / 2,018 / 2.52s | 2,018 (+0.0%) / 2.27s | 6,844 / 2,018 (+0.0%) / 2.85s | `2.9 MB` -> `2.9 MB` |
| `bcsstk30` | 32 | 20,513 / 36,552 / 15,215 / 3.62s | **14,663 (-3.6%)** / 3.65s | 20,513 / **14,663 (-3.6%)** / 3.99s | `2.9 MB` -> `2.9 MB` |
| `bcsstk30` | 64 | 32,002 / 52,363 / 24,393 / 3.07s | **23,692 (-2.9%)** / 4.48s | 32,002 / **23,692 (-2.9%)** / 4.32s | `2.9 MB` -> `2.9 MB` |
| `cant` | 8 | 3,402 / 6,804 / 972 / 7.15s | 972 (+0.0%) / 5.77s | 3,402 / 972 (+0.0%) / 5.74s | `5.4 MB` -> `5.4 MB` |
| `cant` | 32 | 16,272 / 32,463 / 6,912 / 7.49s | 6,912 (+0.0%) / 9.18s | 16,272 / 6,912 (+0.0%) / 7.99s | `5.1 MB` -> `5.1 MB` |
| `cant` | 64 | 31,290 / 62,580 / 14,856 / 6.83s | 14,856 (+0.0%) / 9.26s | 31,290 / 14,856 (+0.0%) / 8.33s | `5.1 MB` -> `5.1 MB` |
| `ASIC_320ks` | 8 | 20,803 / 41,066 / 11,832 / 9.07s | 11,832 (+0.0%) / 10.16s | 20,814 / **11,820 (-0.1%)** / 8.95s | `4.5 MB` -> `4.5 MB` |
| `ASIC_320ks` | 32 | 45,835 / 88,803 / 44,584 / 10.00s | **42,180 (-5.4%)** / 11.59s | 45,864 / **41,645 (-6.6%)** / 9.35s | `4.5 MB` -> `4.5 MB` |
| `ASIC_320ks` | 64 | 61,125 / 117,697 / 65,363 / 13.87s | **64,936 (-0.7%)** / 13.37s | 61,203 / **64,735 (-1.0%)** / 11.61s | `4.5 MB` -> `4.5 MB` |
| `torso1` | 8 | 34,910 / 48,961 / 19,406 / 19.71s | **17,650 (-9.0%)** / 21.67s | 34,888 / **17,596 (-9.3%)** / 19.66s | `20.8 MB` -> `20.8 MB` |
| `torso1` | 32 | 29,983 / 46,965 / 35,080 / 55.27s | **24,071 (-31.4%)** / 62.55s | 29,951 / **24,039 (-31.5%)** / 49.87s | `29.5 MB` -> `29.5 MB` |
| `torso1` | 64 | 37,023 / 58,054 / 38,603 / 70.43s | **28,548 (-26.0%)** / 100.85s | 36,961 / **28,448 (-26.3%)** / 71.63s | `35.5 MB` -> `35.5 MB` |
| `web-Google` | 8 | 370,981 / 560,790 / 243,332 / 32.78s | 243,332 (+0.0%) / 33.33s | 371,450 / **242,788 (-0.2%)** / 32.01s | `11.9 MB` -> `11.9 MB` |
| `web-Google` | 32 | 556,359 / 765,219 / 558,599 / 50.95s | **555,820 (-0.5%)** / 48.96s | 558,641 / **552,905 (-1.0%)** / 67.97s | `11.9 MB` -> `11.9 MB` |
| `web-Google` | 64 | 619,799 / 833,148 / 690,082 / 52.84s | **676,836 (-1.9%)** / 69.17s | 622,006 / **674,079 (-2.3%)** / 56.19s | `11.9 MB` -> `11.9 MB` |
| `delaunay_n23` | 8 | 39,090 / 77,993 / 23,666 / 99.25s | 23,666 (+0.0%) / 79.27s | 39,076 / 23,666 (+0.0%) / 110.33s | `112.0 MB` -> `112.0 MB` |
| `delaunay_n23` | 32 | 94,000 / 187,262 / 76,253 / 205.46s | 76,253 (+0.0%) / 163.85s | 93,943 / **76,178 (-0.1%)** / 156.61s | `112.0 MB` -> `112.0 MB` |
| `delaunay_n23` | 64 | 140,291 / 279,179 / 162,969 / 213.61s | **137,916 (-15.4%)** / 255.19s | 140,235 / **137,663 (-15.5%)** / 267.53s | `112.0 MB` -> `112.0 MB` |

**Suite B Key Cluster Findings:**
- **Flat HBM Device Memory Across $k=8 \to 32 \to 64$:** Using 2-bit `(b1, b2)` bitplanes (`16 B/net` at $k=64$), `peak_device_bytes` stayed **completely constant** across `k=8, 32, 64` on 5 of 6 matrices (`delaunay_n23`: `112.0 MB` flat; `web-Google`: `11.9 MB` flat; `ASIC_320ks`: `4.5 MB` flat; `bcsstk30`: `2.9 MB` flat; `cant`: `5.1–5.4 MB`). Even `torso1` only grew `20.8 -> 35.5 MB`.
- **Inter-Node SOED Reductions with `--topo-map` + `--topo-alpha 4.0`:**
  - **`torso1`:** **-9.3%** (`k=8`), **-31.5%** (`k=32`: `35,080 -> 24,039`, also faster `55.27s -> 49.87s`), and **-26.3%** (`k=64`: `38,603 -> 28,448`) while *slightly improving* cut.
  - **`delaunay_n23` (`k=64`):** **-15.5%** (`162,969 -> 137,663`) while keeping `cut` improved (`140,291 -> 140,235`) and HBM flat at `112.0 MB`.
  - **`ASIC_320ks` (`k=32`):** **-6.6%** (`44,584 -> 41,645`, `10.00s -> 9.35s`); **`bcsstk30` (`k=32`/`64`):** **-3.6%** / **-2.9%**; **`web-Google` (`k=64`):** **-2.3%** (`690,082 -> 674,079`).

---

## 4. Suite C: Node-Multicast & Delta-Varint Wire Compression ([round2_suite_c_cluster.csv](file:///home/elia/university/dist-patoh/docs/round2_suite_c_cluster.csv))

All **24/24** runs (`P=8, node_size=4, eps=0.05, seed=1`, job `1541620`, `ok=1, balanced=1`) achieved **100% bit-identical `hash` and exact `cut`** across `comm_flat`, `comm_topo_agg`, and `comm_topo_dedup` for every `(graph, k)` pair.

| Graph ($P=8$) | $k$ | Exact Parity | `comm_flat` (`inter_node_bytes` / msgs / wall) | `comm_topo_agg` (`inter_node_bytes` / msgs / wall) | `comm_topo_dedup` (`inter_node_bytes` / msgs / wall) | Byte & Msg Reduction |
|---|---:|---|---:|---:|---:|---|
| `rmat19` | 2 | cut & hash exact (`cut=0`) | `47,514,404 B` / `338` / 20.33s | `47,517,308 B` / `114` / 19.94s | **`34,304,991 B`** / **`114`** / 20.14s | **-27.8% bytes**, **-66.3% msgs** |
| `cant` | 2 | cut & hash exact (`cut=486`) | `8,268,424 B` / `39` / 2.77s | `8,268,532 B` / `12` / 2.61s | **`2,309,764 B`** / **`12`** / 2.80s | **-72.1% bytes**, **-69.2% msgs** |
| `web-Google` | 2 | cut & hash exact (`cut=116,575`) | `85,331,876 B` / `2478` / 22.75s | `85,335,332 B` / `199` / 22.82s | **`44,001,531 B`** / **`199`** / 31.23s | **-48.4% bytes**, **-92.0% msgs** |
| `torso1` | 2 | cut & hash exact (`cut=7,159`) | `2,112,568 B` / `418` / 4.91s | `2,114,536 B` / `87` / 4.90s | **`1,347,347 B`** / **`87`** / 5.02s | **-36.2% bytes**, **-79.2% msgs** |
| `rmat19` | 8 | cut & hash exact (`cut=87,986`) | `64,074,024 B` / `3180` / 50.99s | `64,077,960 B` / `345` / 50.20s | **`43,735,096 B`** / **`345`** / 52.25s | **-31.7% bytes**, **-89.2% msgs** |
| `cant` | 8 | cut & hash exact (`cut=3,402`) | `8,329,836 B` / `47` / 10.66s | `8,329,956 B` / `20` / 9.13s | **`2,376,937 B`** / **`20`** / 8.29s | **-71.5% bytes**, **-57.4% msgs** |
| `web-Google` | 8 | cut & hash exact (`cut=365,930`) | `85,331,876 B` / `2778` / 53.98s | `85,335,332 B` / `216` / 43.21s | **`44,001,531 B`** / **`216`** / 45.12s | **-48.4% bytes**, **-92.2% msgs** |
| `torso1` | 8 | cut & hash exact (`cut=26,662`) | `23,576,956 B` / `466` / 35.09s | `23,579,632 B` / `142` / 28.72s | **`6,809,557 B`** / **`142`** / 28.18s | **-71.1% bytes**, **-69.5% msgs** |

**Suite C Key Cluster Findings:**
- **Zero-Loss Guarantees:** Every single `(graph, k)` test produced identical final partition `cut` and `hash` on real CUDA+OpenMPI (`8/8` configuration pairs exact).
- **Wire Bandwidth & Message Coalescing:** `comm_topo_dedup` cut inter-node message count by **`-57.4%` to `-92.2%`** (`web-Google k=8`: `2,778 -> 216`, `12.9x` fewer messages) and inter-node bytes by **`-27.8%` to `-72.1%`** (`cant k=2`: `8,268,424 B -> 2,309,764 B`; `torso1 k=8`: `23,576,956 B -> 6,809,557 B`, `-71.1%` bytes while speeding up runtime `35.09s -> 28.18s`).
- Notice `web-Google` (`k=2`) incurred `+8.4s` CPU encode/decode overhead on 8 ranks sharing 2 GPUs (`22.75s -> 31.23s`), whereas at `k=8` on `cant`, `web-Google`, and `torso1`, `comm_topo_dedup` was **faster in wall-clock time** than `comm_flat` (`10.66s -> 8.29s`, `53.98s -> 45.12s`, `35.09s -> 28.18s`).

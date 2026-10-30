cmake_minimum_required(VERSION 3.16)
project(spmv_reorder_lab CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Performance flags
add_compile_options(-O3 -march=native -funroll-loops -fopenmp)
add_link_options(-fopenmp)

find_package(OpenMP REQUIRED)

option(USE_METIS "Enable METIS-based ordering (requires libmetis)" OFF)
if(USE_METIS)
  find_path(METIS_INCLUDE_DIR metis.h HINTS ${CMAKE_PREFIX_PATH}/include /usr/include)
  find_library(METIS_LIB metis HINTS ${CMAKE_PREFIX_PATH}/lib /usr/lib)
  find_library(GKLIB_LIB GKlib HINTS ${CMAKE_PREFIX_PATH}/lib /usr/lib)
  if(METIS_INCLUDE_DIR AND METIS_LIB)
    add_compile_definitions(USE_METIS)
    include_directories(${METIS_INCLUDE_DIR})
  else()
    message(WARNING "USE_METIS=ON but metis.h/libmetis not found. Building without METIS.")
  endif()
endif()

include_directories(src)

set(COMMON_SOURCES
  src/csr.cpp
  src/generators.cpp
  src/mm_loader.cpp
  src/reorder_rcm.cpp
  src/reorder_gray.cpp
  src/reorder_misc.cpp
  src/reorder_greedy_gp.cpp
  src/reorder_metis.cpp
  src/spmv.cpp
  src/spmm.cpp
  src/csr_cluster.cpp
  src/jaccard.cpp
  src/var_cluster.cpp
  src/bench_common.cpp
  src/dist_patoh/comm.cpp
  src/dist_patoh/dist.cpp
  src/dist_patoh/hypergraph.cpp
  src/dist_patoh/sketch.cpp
  src/dist_patoh/lsh_cluster.cpp
  src/dist_patoh/init_partition.cpp
  src/dist_patoh/bfm.cpp
  src/dist_patoh/multilevel.cpp
  src/dist_patoh/kway_fm.cpp
  src/dist_patoh/score.cpp
)

add_executable(bench_cluster apps/bench_cluster.cpp ${COMMON_SOURCES})
target_link_libraries(bench_cluster OpenMP::OpenMP_CXX)
if(USE_METIS AND METIS_LIB)
  target_link_libraries(bench_cluster ${METIS_LIB} ${GKLIB_LIB} m)
endif()

add_executable(bench_spmv apps/bench_spmv.cpp ${COMMON_SOURCES})
target_link_libraries(bench_spmv OpenMP::OpenMP_CXX)
if(USE_METIS AND METIS_LIB)
  target_link_libraries(bench_spmv ${METIS_LIB} ${GKLIB_LIB} m)
endif()

add_executable(bench_spmm apps/bench_spmm.cpp ${COMMON_SOURCES})
target_link_libraries(bench_spmm OpenMP::OpenMP_CXX)
if(USE_METIS AND METIS_LIB)
  target_link_libraries(bench_spmm ${METIS_LIB} ${GKLIB_LIB} m)
endif()

add_executable(check_correctness apps/check_correctness.cpp ${COMMON_SOURCES})
target_link_libraries(check_correctness OpenMP::OpenMP_CXX)
if(USE_METIS AND METIS_LIB)
  target_link_libraries(check_correctness ${METIS_LIB} ${GKLIB_LIB} m)
endif()

add_executable(check_dist_patoh apps/check_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(check_dist_patoh OpenMP::OpenMP_CXX)

add_executable(bench_dist_patoh apps/bench_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(bench_dist_patoh OpenMP::OpenMP_CXX)

add_executable(score_part apps/score_part.cpp ${COMMON_SOURCES})
target_link_libraries(score_part OpenMP::OpenMP_CXX)

# ---------------------------------------------------------------------------
# Optional distributed baselines
# ---------------------------------------------------------------------------
option(USE_ZOLTAN "Build zoltan_part (requires Zoltan + MPI)" OFF)
if(USE_ZOLTAN)
  find_package(MPI REQUIRED COMPONENTS CXX)
  set(ZOLTAN_ROOT "" CACHE PATH "Zoltan installation prefix")
  find_path(ZOLTAN_INCLUDE_DIR zoltan.h
    HINTS ${ZOLTAN_ROOT}/include ${ZOLTAN_ROOT}/src/include
    PATHS /usr/include /usr/local/include)
  find_path(ZOLTAN_CONFIG_INCLUDE_DIR Zoltan_config.h
    HINTS ${ZOLTAN_ROOT}/include ${ZOLTAN_ROOT}/build/src/include
          ${ZOLTAN_ROOT}/src/include
    PATHS /usr/include /usr/local/include)
  find_library(ZOLTAN_LIBRARY NAMES zoltan
    HINTS ${ZOLTAN_ROOT}/lib ${ZOLTAN_ROOT}/lib64 ${ZOLTAN_ROOT}/build/src
    PATHS /usr/lib /usr/lib64 /usr/local/lib /usr/local/lib64)
  if(ZOLTAN_INCLUDE_DIR AND ZOLTAN_CONFIG_INCLUDE_DIR AND ZOLTAN_LIBRARY)
    add_executable(zoltan_part apps/zoltan_part.cpp ${COMMON_SOURCES})
    target_include_directories(zoltan_part PRIVATE
      ${ZOLTAN_INCLUDE_DIR} ${ZOLTAN_CONFIG_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
    target_link_libraries(zoltan_part OpenMP::OpenMP_CXX
      ${ZOLTAN_LIBRARY} MPI::MPI_CXX m)
    message(STATUS "zoltan_part enabled (${ZOLTAN_LIBRARY})")
  else()
    message(WARNING
      "USE_ZOLTAN=ON but Zoltan was not found. Set ZOLTAN_ROOT or "
      "ZOLTAN_INCLUDE_DIR/ZOLTAN_LIBRARY.")
  endif()
endif()

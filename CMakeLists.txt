cmake_minimum_required(VERSION 3.16)
project(dist_patoh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DIST_PATOH_MARCH_NATIVE "Enable -march=native on C++ sources" ON)

# Performance flags restricted to CXX/CUDA (gated for Debug builds).
add_compile_options(
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-O3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-funroll-loops>
  $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>
  $<$<COMPILE_LANGUAGE:CXX>:-include>
  $<$<COMPILE_LANGUAGE:CXX>:stddef.h>)
if(DIST_PATOH_MARCH_NATIVE)
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-march=native>)
endif()
add_link_options(-fopenmp)

find_package(OpenMP REQUIRED)

option(ENABLE_ASAN "Enable Address + UndefinedBehavior Sanitizer" OFF)
if(ENABLE_ASAN)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
                      $<$<COMPILE_LANGUAGE:CXX>:-g>)
  add_link_options(-fsanitize=address,undefined)
endif()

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

set(IO_SOURCES
  src/io/csr.cpp
  src/io/generators.cpp
  src/io/mm_loader.cpp
  src/io/bench_common.cpp
)

set(SERIAL_SOURCES
  src/serial/comm.cpp
  src/serial/dist.cpp
  src/serial/hypergraph.cpp
  src/serial/sketch.cpp
  src/serial/lsh_cluster.cpp
  src/serial/init_partition.cpp
  src/serial/bfm.cpp
  src/serial/refine_flow.cpp
  src/serial/multilevel.cpp
  src/serial/kway_fm.cpp
  src/serial/experiments.cpp
  src/serial/score.cpp
)

set(COMMON_SOURCES
  ${IO_SOURCES}
  ${SERIAL_SOURCES}
)

# ---------------------------------------------------------------------------
# Core Tests, Benchmarks & Pure-GPU Distributed Partitioner
# ---------------------------------------------------------------------------
add_executable(check_dist_patoh tests/check_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(check_dist_patoh OpenMP::OpenMP_CXX)
target_compile_options(check_dist_patoh PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_executable(bench_dist_patoh apps/bench_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(bench_dist_patoh OpenMP::OpenMP_CXX)

if(USE_METIS AND METIS_LIB)
  target_link_libraries(check_dist_patoh ${METIS_LIB} $<$<BOOL:${GKLIB_LIB}>:${GKLIB_LIB}>)
  target_link_libraries(bench_dist_patoh ${METIS_LIB} $<$<BOOL:${GKLIB_LIB}>:${GKLIB_LIB}>)
endif()

option(USE_CUDA "Build the pure-GPU NCCL engine (eval_gpu)" ON)
option(DIST_PATOH_USE_NCCL "Enable NCCL collectives when NCCL headers and library are found" ON)
set(DIST_PATOH_CUDA_ARCHES "80;89;90" CACHE STRING
    "CUDA SM architectures (Ampere 80, Ada 89, Hopper 90)")
set(DIST_PATOH_NCCL_FOUND FALSE)
if(USE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND AND DIST_PATOH_USE_NCCL)
    set(_nccl_local "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nccl")
    if(EXISTS "${_nccl_local}/include/nccl.h")
      find_library(DIST_PATOH_NCCL_LIBRARY NAMES nccl libnccl.so.2
        PATHS "${_nccl_local}/lib" "${_nccl_local}/lib64" NO_DEFAULT_PATH)
      if(DIST_PATOH_NCCL_LIBRARY)
        set(DIST_PATOH_NCCL_INCLUDE_DIR "${_nccl_local}/include" CACHE PATH "NCCL include directory" FORCE)
      endif()
    endif()
    if(NOT DIST_PATOH_NCCL_INCLUDE_DIR OR NOT DIST_PATOH_NCCL_LIBRARY)
      set(_nccl_hints "")
      foreach(_var NCCL_ROOT NCCL_HOME HPCX_NCCL_DIR)
        if(DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
          list(APPEND _nccl_hints "$ENV{${_var}}")
        endif()
      endforeach()
      set(_comp_bins "${CUDAToolkit_BIN_DIR}")
      if(CMAKE_CUDA_COMPILER)
        get_filename_component(_cuda_cc_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        list(APPEND _comp_bins "${_cuda_cc_bin}")
      endif()
      foreach(_comp_bin IN LISTS _comp_bins)
        if(_comp_bin)
          get_filename_component(_cuda_up1 "${_comp_bin}" DIRECTORY)
          get_filename_component(_cuda_up2 "${_cuda_up1}" DIRECTORY)
          get_filename_component(_cuda_up3 "${_cuda_up2}" DIRECTORY)
          list(APPEND _nccl_hints "${_cuda_up1}" "${_cuda_up2}" "${_cuda_up3}")
          foreach(_nv_base "${_cuda_up2}" "${_cuda_up3}")
            if(CUDAToolkit_VERSION_MAJOR)
              file(GLOB _nv_major LIST_DIRECTORIES true
                "${_nv_base}/comm_libs/${CUDAToolkit_VERSION_MAJOR}.*/nccl"
                "${_nv_base}/comm_libs/${CUDAToolkit_VERSION_MAJOR}.*/nccl-*")
              list(SORT _nv_major ORDER DESCENDING)
              list(APPEND _nccl_hints ${_nv_major})
            endif()
            file(GLOB _nv_all LIST_DIRECTORIES true
              "${_nv_base}/comm_libs/nccl"
              "${_nv_base}/comm_libs/*/nccl"
              "${_nv_base}/comm_libs/*/nccl-*")
            list(SORT _nv_all ORDER DESCENDING)
            list(APPEND _nccl_hints ${_nv_all})
          endforeach()
        endif()
      endforeach()
      find_path(DIST_PATOH_NCCL_INCLUDE_DIR NAMES nccl.h
        HINTS ${_nccl_hints} PATH_SUFFIXES include include/nccl)
      find_library(DIST_PATOH_NCCL_LIBRARY NAMES nccl libnccl.so.2
        HINTS ${_nccl_hints} PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu)
    endif()
    if(DIST_PATOH_NCCL_INCLUDE_DIR AND DIST_PATOH_NCCL_LIBRARY)
      set(DIST_PATOH_NCCL_FOUND TRUE)
      get_filename_component(DIST_PATOH_NCCL_LIB_DIR "${DIST_PATOH_NCCL_LIBRARY}" DIRECTORY)
      message(STATUS "NCCL enabled: include=${DIST_PATOH_NCCL_INCLUDE_DIR}, lib=${DIST_PATOH_NCCL_LIBRARY}")
    else()
      message(STATUS "NCCL not found (checked third_party/nccl, env, and CUDA/NVHPC paths)")
    endif()
  endif()
endif()

function(dist_patoh_attach_nccl tgt def_name)
  if(DIST_PATOH_NCCL_FOUND)
    target_include_directories(${tgt} PUBLIC "${DIST_PATOH_NCCL_INCLUDE_DIR}")
    target_link_libraries(${tgt} PUBLIC "${DIST_PATOH_NCCL_LIBRARY}")
    target_compile_definitions(${tgt} PUBLIC ${def_name})
    set_property(TARGET ${tgt} APPEND PROPERTY BUILD_RPATH "${DIST_PATOH_NCCL_LIB_DIR}")
  endif()
endfunction()

if(USE_CUDA OR USE_ZOLTAN)
  find_package(MPI REQUIRED COMPONENTS CXX)
else()
  find_package(MPI QUIET COMPONENTS CXX)
endif()

set(MPI_CORE_SOURCES
  src/mpi/mpi_dist.cpp
  src/mpi/mpi_io.cpp
  src/mpi/mpi_generators.cpp
)

set(MPI_ORACLE_SOURCES
  src/mpi/mpi_host_oracle.cpp
)

# Host DistGraph loader/slice helpers used only to ingest Level-0 onto the GPU.
# The multilevel V-cycle itself lives entirely in src/gpu/ (dist_patoh_gpu_core).
if(USE_CUDA AND CUDAToolkit_FOUND AND DIST_PATOH_NCCL_FOUND)
  add_library(dist_patoh_gpu_core STATIC
    ${MPI_CORE_SOURCES}
    src/gpu/device_dist_graph.cu
    src/gpu/device_comm.cu
    src/gpu/device_comm_twotier.cu
    src/gpu/device_comm_pool.cu
    src/gpu/device_util.cu
    src/gpu/device_halo.cu
    src/gpu/device_net_plan.cu
    src/gpu/device_contract.cu
    src/gpu/device_dedup.cu
    src/gpu/device_community.cu
    src/gpu/device_coarsen.cu
    src/gpu/device_coarsest_gpu.cu
    src/gpu/device_coarsest_bipartite.cu
    src/gpu/device_coarsest_polish.cu
    src/gpu/device_refine.cu
    src/gpu/device_refine_fm.cu
    src/gpu/device_refine_fm_kway.cu
    src/gpu/device_refine_lse.cu
    src/gpu/device_refine_kway.cu
    src/gpu/device_init_bisect.cu
    src/gpu/device_vcycle.cu
    src/gpu/device_vcycle_extract.cu
    src/gpu/device_vcycle_metrics.cu)
  set_property(TARGET dist_patoh_gpu_core PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_include_directories(dist_patoh_gpu_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(dist_patoh_gpu_core PUBLIC OpenMP::OpenMP_CXX MPI::MPI_CXX CUDA::cudart)
  target_compile_options(dist_patoh_gpu_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3 -Xcompiler=-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  target_compile_definitions(dist_patoh_gpu_core PUBLIC DIST_MPI_CUDA)
  dist_patoh_attach_nccl(dist_patoh_gpu_core DIST_MPI_NCCL)

  add_executable(eval_gpu apps/eval_gpu.cpp)
  target_link_libraries(eval_gpu PRIVATE dist_patoh_gpu_core)
  target_compile_options(eval_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
  dist_patoh_attach_nccl(eval_gpu DIST_MPI_NCCL)

  add_executable(test_gpu
    tests/gpu_self_check.cpp
    ${MPI_ORACLE_SOURCES}
    ${COMMON_SOURCES})
  target_link_libraries(test_gpu PRIVATE dist_patoh_gpu_core)
  target_compile_options(test_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
  dist_patoh_attach_nccl(test_gpu DIST_MPI_NCCL)

  message(STATUS "eval_gpu & test_gpu: pure-GPU NCCL engine (one rank per GPU)")
elseif(USE_CUDA)
  message(WARNING "USE_CUDA=ON but CUDAToolkit/NCCL not found; eval_gpu will not be built")
endif()

# ---------------------------------------------------------------------------
# Optional Distributed Baselines
# ---------------------------------------------------------------------------
option(USE_ZOLTAN "Build zoltan_part (requires Zoltan + MPI)" OFF)
if(USE_ZOLTAN)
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
    add_executable(zoltan_part apps/zoltan_part.cpp ${MPI_CORE_SOURCES} ${COMMON_SOURCES})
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

# ---------------------------------------------------------------------------
# Baseline Unified Scorer
# ---------------------------------------------------------------------------
add_executable(score_part apps/score_part.cpp ${COMMON_SOURCES})
target_link_libraries(score_part OpenMP::OpenMP_CXX)

# ---------------------------------------------------------------------------
# Testing (CTest)
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
  add_test(NAME serial_check_dist_patoh COMMAND check_dist_patoh)
  set_tests_properties(serial_check_dist_patoh PROPERTIES LABELS "serial;quick")
  add_test(NAME serial_selftest_wire COMMAND check_dist_patoh --selftest-wire)
  set_tests_properties(serial_selftest_wire PROPERTIES LABELS "serial;quick")
  if(TARGET test_gpu)
    if(USE_METIS AND METIS_LIB)
      target_link_libraries(test_gpu PRIVATE ${METIS_LIB} $<$<BOOL:${GKLIB_LIB}>:${GKLIB_LIB}>)
    endif()
    set(_gpu_ref_cache_dir "${CMAKE_CURRENT_BINARY_DIR}/Testing/serial_ref_cache")
    set(_mpi_np_flag "${MPIEXEC_NUMPROC_FLAG}")
    if(NOT _mpi_np_flag)
      set(_mpi_np_flag "-np")
    endif()
    set(DIST_PATOH_MPIEXEC_FLAGS "" CACHE STRING "Extra flags passed to mpiexec in CTest")
    set(_mpi_extra_flags ${DIST_PATOH_MPIEXEC_FLAGS})
    if(NOT _mpi_extra_flags AND MPIEXEC_EXECUTABLE MATCHES "(openmpi|ompi|hpcx)")
      set(_mpi_extra_flags --oversubscribe --bind-to none)
    endif()
    # The engine assumes one rank per GPU (device_dist_graph.cu binds
    # local_rank % device_count).  test_gpu returns 77 when the local ranks
    # cannot bind distinct physical devices (including per-rank
    # CUDA_VISIBLE_DEVICES layouts that alias one GPU), so CTest reports SKIP
    # instead of a bogus failure.
    foreach(NP 1 2 3 4 8)
      add_test(NAME gpu_self_check_np${NP}
        COMMAND ${MPIEXEC_EXECUTABLE} ${_mpi_extra_flags} ${_mpi_np_flag} ${NP}
                $<TARGET_FILE:test_gpu>)
      if(NP EQUAL 8)
        set(_lbl "gpu;multinode")
      elseif(NP EQUAL 3)
        set(_lbl "gpu;extended")
      else()
        set(_lbl "gpu;quick")
      endif()
      set_tests_properties(gpu_self_check_np${NP} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;DIST_PATOH_REF_CACHE_DIR=${_gpu_ref_cache_dir}"
        SKIP_RETURN_CODE 77
        LABELS "${_lbl}")
    endforeach()
    foreach(NP 1 2 4 8)
      add_test(NAME gpu_determinism_np${NP}
        COMMAND ${MPIEXEC_EXECUTABLE} ${_mpi_extra_flags} ${_mpi_np_flag} ${NP}
                $<TARGET_FILE:test_gpu> --determinism)
      if(NP EQUAL 8)
        set(_lbl "gpu;repeatability;multinode")
      else()
        set(_lbl "gpu;repeatability")
      endif()
      set_tests_properties(gpu_determinism_np${NP} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;DIST_PATOH_REF_CACHE_DIR=${_gpu_ref_cache_dir}"
        SKIP_RETURN_CODE 77
        LABELS "${_lbl}")
    endforeach()
  endif()
endif()

cmake_minimum_required(VERSION 3.16)
project(dist_patoh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Performance flags restricted to CXX so nvcc never receives GCC-only OpenMP/arch flags.
add_compile_options(
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-march=native>
  $<$<COMPILE_LANGUAGE:CXX>:-funroll-loops>
  $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>
  $<$<COMPILE_LANGUAGE:CXX>:-include>
  $<$<COMPILE_LANGUAGE:CXX>:stddef.h>)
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
  src/serial/refine_jet_ref.cpp
  src/serial/refine_flow.cpp
  src/serial/multilevel.cpp
  src/serial/kway_fm.cpp
  src/serial/experiments.cpp
  src/serial/score.cpp
)

set(PROTOTYPE_COMMON_SOURCES
  src/prototypes/refine_owned.cpp
  src/prototypes/refine_resident.cpp
)

set(COMMON_SOURCES
  ${IO_SOURCES}
  ${SERIAL_SOURCES}
  ${PROTOTYPE_COMMON_SOURCES}
)

# ---------------------------------------------------------------------------
# Core Tests, Benchmarks & Main Distributed MPI+CUDA Partitioner
# ---------------------------------------------------------------------------
add_executable(check_dist_patoh tests/check_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(check_dist_patoh OpenMP::OpenMP_CXX)
target_compile_options(check_dist_patoh PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_executable(bench_dist_patoh apps/bench_dist_patoh.cpp ${COMMON_SOURCES})
target_link_libraries(bench_dist_patoh OpenMP::OpenMP_CXX)

option(USE_CUDA "Build CUDA kernels for distributed and prototype targets" OFF)
option(DIST_PATOH_USE_NCCL "Enable NCCL collectives when NCCL headers and library are found" ON)
set(DIST_PATOH_CUDA_ARCHES "80;89;90" CACHE STRING
    "CUDA SM architectures (Ampere 80, Ada 89, Hopper 90)")
set(DIST_PATOH_NCCL_FOUND FALSE)
if(USE_CUDA)
  enable_language(CUDA)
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
    target_include_directories(${tgt} PRIVATE "${DIST_PATOH_NCCL_INCLUDE_DIR}")
    target_link_libraries(${tgt} "${DIST_PATOH_NCCL_LIBRARY}")
    target_compile_definitions(${tgt} PRIVATE ${def_name})
    set_property(TARGET ${tgt} APPEND PROPERTY BUILD_RPATH "${DIST_PATOH_NCCL_LIB_DIR}")
  endif()
endfunction()

find_package(MPI REQUIRED COMPONENTS CXX)
set(DIST_MPI_SOURCES
  apps/eval_dist_mpi.cpp
  ${COMMON_SOURCES}
  src/mpi/mpi_dist.cpp
  src/mpi/mpi_coarsen.cpp
  src/mpi/mpi_spectral.cpp
  src/mpi/mpi_jet_par.cpp
  src/mpi/mpi_whfc_flow.cpp
  src/mpi/mpi_refine.cpp
  src/mpi/mpi_fold.cpp
)

foreach(mpi_tgt IN ITEMS eval_dist_mpi eval_dist_mpi_bench)
  add_executable(${mpi_tgt} ${DIST_MPI_SOURCES})
  target_link_libraries(${mpi_tgt} OpenMP::OpenMP_CXX MPI::MPI_CXX)
  target_compile_options(${mpi_tgt} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  if(mpi_tgt STREQUAL "eval_dist_mpi_bench")
    target_compile_definitions(${mpi_tgt} PRIVATE DIST_BENCHMARK=1)
  endif()
  if(USE_CUDA AND CUDAToolkit_FOUND)
    set_property(TARGET ${mpi_tgt} PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
    target_sources(${mpi_tgt} PRIVATE src/mpi/mpi_cuda_kernels.cu)
    target_link_libraries(${mpi_tgt} CUDA::cudart)
    target_compile_definitions(${mpi_tgt} PRIVATE DIST_MPI_CUDA)
    dist_patoh_attach_nccl(${mpi_tgt} DIST_MPI_NCCL)
  else()
    target_sources(${mpi_tgt} PRIVATE src/mpi/mpi_cuda_kernels_stub.cpp)
  endif()
endforeach()
if(USE_CUDA AND CUDAToolkit_FOUND)
  message(STATUS "eval_dist_mpi binds one rank to one GPU")
elseif(USE_CUDA)
  message(WARNING "CUDAToolkit not found; eval_dist_mpi will not bind a GPU")
endif()

set(DIST_MPI_LIB_SOURCES ${DIST_MPI_SOURCES})
list(REMOVE_ITEM DIST_MPI_LIB_SOURCES apps/eval_dist_mpi.cpp)

add_executable(eval_gpu apps/prototypes/eval_gpu.cpp ${DIST_MPI_LIB_SOURCES})
target_link_libraries(eval_gpu OpenMP::OpenMP_CXX MPI::MPI_CXX)
target_compile_options(eval_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
if(USE_CUDA AND CUDAToolkit_FOUND)
  set_property(TARGET eval_gpu PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_sources(eval_gpu PRIVATE
    src/mpi/mpi_cuda_kernels.cu
    src/gpu/device_dist_graph.cu
    src/gpu/device_comm.cu)
  target_link_libraries(eval_gpu CUDA::cudart)
  target_compile_definitions(eval_gpu PRIVATE DIST_MPI_CUDA)
  dist_patoh_attach_nccl(eval_gpu DIST_MPI_NCCL)
else()
  target_sources(eval_gpu PRIVATE
    src/mpi/mpi_cuda_kernels_stub.cpp
    src/gpu/device_graph_stub.cpp
    src/gpu/device_comm_stub.cpp)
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

# ---------------------------------------------------------------------------
# Standalone Historical Prototypes (prunable via src/prototypes + apps/prototypes)
# ---------------------------------------------------------------------------
add_executable(score_part apps/prototypes/score_part.cpp ${COMMON_SOURCES})
target_link_libraries(score_part OpenMP::OpenMP_CXX)

add_executable(dist_census apps/prototypes/dist_census.cpp
  src/io/mm_loader.cpp src/io/csr.cpp src/io/generators.cpp
  src/serial/hypergraph.cpp src/serial/experiments.cpp)
target_link_libraries(dist_census OpenMP::OpenMP_CXX)

add_executable(eval_refine_scale
  apps/prototypes/eval_refine_scale.cpp
  src/prototypes/refine_scale.cpp
  ${COMMON_SOURCES})
target_link_libraries(eval_refine_scale OpenMP::OpenMP_CXX)
if(USE_CUDA)
  set_property(TARGET eval_refine_scale PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_sources(eval_refine_scale PRIVATE src/prototypes/refine_gpu.cu)
  target_compile_definitions(eval_refine_scale PRIVATE USE_CUDA)
else()
  target_sources(eval_refine_scale PRIVATE src/prototypes/refine_gpu_stub.cpp)
endif()

add_executable(eval_owned apps/prototypes/eval_owned.cpp ${COMMON_SOURCES})
target_link_libraries(eval_owned OpenMP::OpenMP_CXX)
if(USE_CUDA)
  set_property(TARGET eval_owned PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_sources(eval_owned PRIVATE src/prototypes/refine_owned.cu)
  target_compile_definitions(eval_owned PRIVATE OWNED_CUDA)
endif()

add_executable(eval_pipeline apps/prototypes/eval_pipeline.cpp ${COMMON_SOURCES})
target_link_libraries(eval_pipeline OpenMP::OpenMP_CXX)
if(USE_CUDA)
  set_property(TARGET eval_pipeline PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_sources(eval_pipeline PRIVATE
    src/prototypes/refine_owned.cu
    src/prototypes/refine_resident.cu)
  target_compile_definitions(eval_pipeline PRIVATE OWNED_CUDA RESIDENT_CUDA)
endif()

add_executable(eval_resident
  apps/prototypes/eval_resident.cpp
  src/prototypes/refine_resident.cpp
  src/io/mm_loader.cpp
  src/io/generators.cpp
  src/io/csr.cpp
  src/serial/hypergraph.cpp
  src/serial/kway_fm.cpp
  src/serial/comm.cpp
  src/serial/bfm.cpp
  src/serial/experiments.cpp
  src/serial/init_partition.cpp)
target_link_libraries(eval_resident OpenMP::OpenMP_CXX)
if(USE_CUDA)
  set_property(TARGET eval_resident PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  target_sources(eval_resident PRIVATE src/prototypes/refine_resident.cu)
  target_compile_definitions(eval_resident PRIVATE RESIDENT_CUDA)
  dist_patoh_attach_nccl(eval_resident RESIDENT_NCCL)
  if(NOT DIST_PATOH_NCCL_FOUND)
    message(STATUS "NCCL not found; eval_resident keeps host frontier copies")
  endif()
  add_executable(hw_probe apps/prototypes/hw_probe.cu)
  set_property(TARGET hw_probe PROPERTY CUDA_ARCHITECTURES ${DIST_PATOH_CUDA_ARCHES})
  dist_patoh_attach_nccl(hw_probe HW_NCCL)
  find_package(MPI QUIET COMPONENTS CXX)
  if(MPI_FOUND)
    target_link_libraries(hw_probe MPI::MPI_CXX)
    target_compile_definitions(hw_probe PRIVATE HW_MPI)
  endif()
endif()

# ---------------------------------------------------------------------------
# Testing (CTest)
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
  add_test(NAME serial_check_dist_patoh COMMAND check_dist_patoh)
  foreach(NP 1 2 4 8)
    add_test(NAME mpi_self_check_np${NP}
      COMMAND ${MPIEXEC_EXECUTABLE} --oversubscribe --bind-to none -np ${NP}
              $<TARGET_FILE:eval_dist_mpi> --self-check)
    if(ENABLE_ASAN)
      set_tests_properties(mpi_self_check_np${NP} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;ASAN_OPTIONS=detect_leaks=0;OMPI_MCA_memory=^patcher")
    else()
      set_tests_properties(mpi_self_check_np${NP} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    endif()
  endforeach()
endif()

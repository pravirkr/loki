# Layout (see docs/architecture.md):
#   lib/<domain>/*.cpp   facades and backend-neutral code, mirroring include/loki/<domain>/
#   lib/cpu/*_cpu.cpp    CPU engines and kernels
#   lib/cuda/*_cuda.cu   GPU engines and kernels, compiled only when a GPU backend is enabled
# Every *.cpp under lib/ is host code; *.cu files are only picked up from lib/cuda/.
file(GLOB_RECURSE LOKI_LIBRARY_CXX_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
if(LOKI_LIBRARY_CXX_SOURCES STREQUAL "")
  message(FATAL_ERROR "No C++ sources (*.cpp) found in ${CMAKE_CURRENT_SOURCE_DIR}.")
endif()
set(LOKI_LIBRARY_ALL_SOURCES ${LOKI_LIBRARY_CXX_SOURCES})

if(LOKI_USE_CUDA)
  file(GLOB LOKI_LIBRARY_CUDA_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cuda/*.cu)
  if(LOKI_LIBRARY_CUDA_SOURCES STREQUAL "")
    message(
      FATAL_ERROR
        "LOKI_CUDA enabled but no CUDA sources (*.cu) found in ${CMAKE_CURRENT_SOURCE_DIR}/cuda."
    )
  endif()
  list(APPEND LOKI_LIBRARY_ALL_SOURCES ${LOKI_LIBRARY_CUDA_SOURCES})
  set_source_files_properties(${LOKI_LIBRARY_CUDA_SOURCES} PROPERTIES LANGUAGE CUDA)
endif()

# LOKI_DEBUG_OPTIMIZATION covers the numerical code. The rest has no hot loop and
# stays at -O0 in Debug builds, to compile faster.
set(LOKI_LIBRARY_NUMERICAL_SOURCES ${LOKI_LIBRARY_CXX_SOURCES})
list(FILTER LOKI_LIBRARY_NUMERICAL_SOURCES EXCLUDE REGEX "/lib/(io|pipelines|search)/")
set_source_files_properties(
  ${LOKI_LIBRARY_NUMERICAL_SOURCES}
  PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Debug>:${LOKI_DEBUG_OPTIMIZATION}>"
)

add_library(${LOKI_LIBRARY_NAME} ${LOKI_LIBRARY_ALL_SOURCES})
add_library(${PROJECT_NAME}::${LOKI_LIBRARY_NAME} ALIAS ${LOKI_LIBRARY_NAME})

target_compile_features(${LOKI_LIBRARY_NAME} PUBLIC cxx_std_20)
# A 0.x minor release may change the ABI, so the soname holds both numbers.
set_target_properties(
  ${LOKI_LIBRARY_NAME}
  PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
)
# An installed shared library finds its own libraries (HDF5, OpenMP, CUDA): its
# users neither link nor look for them.
set_target_properties(${LOKI_LIBRARY_NAME} PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)

# The backend macros are PRIVATE: they only select which engines the facades
# can build. Installed headers are identical in every build; callers ask
# loki::available_backends() at run time. LOKI_ENABLE_GPU marks "a GPU backend
# is compiled in"; LOKI_ENABLE_CUDA names which one.
set(LOKI_BACKEND_DEFINITIONS "")
if(LOKI_USE_CUDA)
  list(APPEND LOKI_BACKEND_DEFINITIONS LOKI_ENABLE_CUDA LOKI_ENABLE_GPU)
endif()
set(LOKI_BACKEND_DEFINITIONS
    ${LOKI_BACKEND_DEFINITIONS}
    PARENT_SCOPE
)
target_compile_definitions(${LOKI_LIBRARY_NAME} PRIVATE ${LOKI_BACKEND_DEFINITIONS})

# loki::version(), and the release that writes a result file or a plan cache.
set_property(SOURCE algorithms/ep_regions.cpp common/build_info.cpp io/candidate_results.cpp
                    pipelines/ep_sweep_common.cpp search/cands.cpp search/provenance.cpp
             APPEND PROPERTY COMPILE_DEFINITIONS LOKI_PRODUCER_VERSION="${PROJECT_VERSION}")

# The git commit of the build, for loki::git_commit() (lib/common/build_info.cpp,
# the header's one user): regenerated at every build (written only when it
# changes) as "lib/generated/git_commit.hpp".
set(LOKI_GIT_COMMIT_HEADER ${PROJECT_BINARY_DIR}/lib/generated/git_commit.hpp)
execute_process(
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${LOKI_GIT_COMMIT_HEADER} -P
          ${PROJECT_SOURCE_DIR}/cmake/LokiGitCommit.cmake
)
add_custom_target(
  loki_git_commit
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${LOKI_GIT_COMMIT_HEADER} -P
          ${PROJECT_SOURCE_DIR}/cmake/LokiGitCommit.cmake
  BYPRODUCTS ${LOKI_GIT_COMMIT_HEADER}
  COMMENT "Recording the git commit"
  VERBATIM
)
add_dependencies(${LOKI_LIBRARY_NAME} loki_git_commit)
target_include_directories(${LOKI_LIBRARY_NAME} PRIVATE ${PROJECT_BINARY_DIR})

# Dependencies
include(${PROJECT_SOURCE_DIR}/cmake/LokiDependencies.cmake)
if(LOKI_USE_CUDA)
  include(${PROJECT_SOURCE_DIR}/cmake/LokiCUDADependencies.cmake)
endif()

if(LOKI_ENABLE_COVERAGE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${LOKI_LIBRARY_NAME} PRIVATE -O0 -g --coverage)
    target_link_options(${LOKI_LIBRARY_NAME} PRIVATE --coverage)
    message(STATUS "Code coverage enabled.")
  else()
    message(
      FATAL_ERROR "LOKI_ENABLE_COVERAGE=ON is not supported for compiler ${CMAKE_CXX_COMPILER_ID}."
    )
  endif()
endif()

# Include roots: public headers as "loki/...", private headers relative to the
# repository root as "lib/..." (see docs/architecture.md, rule 5).
target_include_directories(
  ${LOKI_LIBRARY_NAME}
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${PROJECT_SOURCE_DIR}
)

# CUDA headers are used by lib/cuda/ only; public headers never include them.
if(LOKI_USE_CUDA)
  set(LOKI_CUDA_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
    list(PREPEND LOKI_CUDA_INCLUDE_DIRS "${CUDAToolkit_INCLUDE_DIRS}/cccl")
  endif()
  target_include_directories(${LOKI_LIBRARY_NAME} PRIVATE ${LOKI_CUDA_INCLUDE_DIRS})
endif()

# Header-only internal deps: BUILD_INTERFACE only (never exported to consumers).
target_link_libraries(
  ${LOKI_LIBRARY_NAME}
  PRIVATE $<BUILD_INTERFACE:loki_fmt>
          $<BUILD_INTERFACE:loki_spdlog>
          $<BUILD_INTERFACE:${LOKI_COMPILE_OPTIONS}>
          $<BUILD_INTERFACE:xsimd>
          $<BUILD_INTERFACE:Boost::math>
          $<BUILD_INTERFACE:BS_thread_pool>
          $<BUILD_INTERFACE:tomlplusplus>
          $<BUILD_INTERFACE:HighFive::HighFive>
          $<BUILD_INTERFACE:psrio::psrio>
          $<BUILD_INTERFACE:pocketfft>
)
# The compiled fmt and spdlog (cmake/LokiDependencies.cmake) live in loki, so
# loki's own executables and an installed loki's consumers link nothing else.
if(TARGET loki_fmt_spdlog)
  target_sources(${LOKI_LIBRARY_NAME} PRIVATE $<TARGET_OBJECTS:loki_fmt_spdlog>)
endif()

# System/runtime deps. A static loki exports its PRIVATE ones as link-only, so
# consumers link the OpenMP runtime without inheriting -fopenmp.
target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE OpenMP::OpenMP_CXX Threads::Threads)
if(BUILD_SHARED_LIBS)
  target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE HDF5::HDF5)
else()
  target_link_libraries(${LOKI_LIBRARY_NAME} PUBLIC HDF5::HDF5)
endif()

if(LOKI_USE_CUDA)
  # cuRAND is used through its device headers only (lib/cuda/device_rng.cuh), so
  # libcurand is not linked.
  target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE $<BUILD_INTERFACE:${LOKI_CUDA_OPTIONS}>
                                                     CUDA::cuda_driver
  )
  if(LOKI_NEEDS_CURANDDX)
    target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE $<BUILD_INTERFACE:mathdx::curanddx>)
  endif()
  # The CUDA runtime is linked statically (no libcudart at run time). cuFFT runs
  # the whole-series preprocessing transforms and profiles too long for a block
  # (lib/cuda/fft_long_cuda.cu only) and is the shared libcufft, so a CUDA build
  # needs the driver's libcuda and libcufft at run time. PRIVATE for shared
  # loki, link-only PUBLIC for static loki.
  if(BUILD_SHARED_LIBS)
    target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE CUDA::cudart_static CUDA::cufft)
  else()
    target_link_libraries(
      ${LOKI_LIBRARY_NAME} PUBLIC $<LINK_ONLY:CUDA::cudart_static> $<LINK_ONLY:CUDA::cufft>
    )
  endif()
endif()

# Profiling ranges (lib/detail/nvtx.hpp): header-only NVTX from the CUDA
# toolkit, usable in CPU-only builds too.
if(LOKI_ENABLE_NVTX)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(${LOKI_LIBRARY_NAME} PRIVATE $<BUILD_INTERFACE:CUDA::nvtx3>)
  target_compile_definitions(${LOKI_LIBRARY_NAME} PRIVATE LOKI_NVTX)
  message(STATUS "NVTX ranges: ON")
endif()

# White-box access for in-tree tests and benchmarks: private headers (lib/),
# the backend macros, and the CUDA headers. Never installed or exported.
add_library(${LOKI_LIBRARY_NAME}_internal INTERFACE)
add_library(${PROJECT_NAME}::internal ALIAS ${LOKI_LIBRARY_NAME}_internal)
target_include_directories(${LOKI_LIBRARY_NAME}_internal INTERFACE ${PROJECT_SOURCE_DIR})
target_compile_definitions(${LOKI_LIBRARY_NAME}_internal INTERFACE ${LOKI_BACKEND_DEFINITIONS})
# Private headers include fmt and spdlog (lib/detail/progress.hpp, ...).
target_link_libraries(
  ${LOKI_LIBRARY_NAME}_internal INTERFACE loki_fmt loki_spdlog OpenMP::OpenMP_CXX
)
if(LOKI_USE_CUDA)
  target_include_directories(
    ${LOKI_LIBRARY_NAME}_internal SYSTEM INTERFACE ${LOKI_CUDA_INCLUDE_DIRS}
  )
  # lib/cuda/device_rng.cuh includes cuRANDDx (tests that launch the scorers).
  if(LOKI_NEEDS_CURANDDX)
    target_link_libraries(${LOKI_LIBRARY_NAME}_internal INTERFACE mathdx::curanddx)
  endif()
endif()

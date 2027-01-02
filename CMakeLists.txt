cmake_minimum_required(VERSION 3.25...3.31)

project(
  loki
  VERSION 0.1.0
  LANGUAGES CXX
  DESCRIPTION "A high-performance C++ Pulsar searching library"
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler cache: speeds up rebuilds (CUDA translation units especially).
option(LOKI_USE_CCACHE "Use ccache as the compiler launcher when it is found" ON)
if(LOKI_USE_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(LOKI_CCACHE_PROGRAM ccache)
  if(LOKI_CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER ${LOKI_CCACHE_PROGRAM})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${LOKI_CCACHE_PROGRAM})
  endif()
endif()

# Compiler version requirements
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11.0)
    message(
      FATAL_ERROR
        "GCC >= 11 required for C++20 support. Found: ${CMAKE_CXX_COMPILER_VERSION}"
    )
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17.0)
    message(
      FATAL_ERROR
        "Clang >= 17 required for C++20 support. Found: ${CMAKE_CXX_COMPILER_VERSION}"
    )
  endif()
else()
  message(
    WARNING
      "Compiler '${CMAKE_CXX_COMPILER_ID}' is not officially tested. Proceed at your own risk."
  )
endif()

# loki configuration options
option(LOKI_BUILD_PYTHON "Build Python bindings" ON)
option(LOKI_PYTHON_INPLACE "Copy the built Python module into src/loki/ (PYTHONPATH=src)" OFF)
option(LOKI_BUILD_TESTING "Build C++ tests" OFF)
option(LOKI_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(LOKI_BUILD_APPLICATIONS "Build command-line applications" ON)
option(LOKI_ENABLE_COVERAGE "Enable coverage reporting" OFF)
option(LOKI_ENABLE_IPO "Enable interprocedural optimization (LTO) on Release builds" OFF)
option(LOKI_ENABLE_NATIVE_ARCH "Use -march=native in Release builds" ON)
# A fixed CPU target instead of native, for binaries that run on other machines
# (containers, shared installs, login node vs compute node): x86-64-v2 runs on
# any x86-64 since ~2009, x86-64-v3 needs AVX2/FMA, x86-64-v4 AVX-512.
set(LOKI_CPU_ARCH
    ""
    CACHE STRING "Release -march value (e.g. x86-64-v2, x86-64-v3); overrides native when set"
)
option(LOKI_ENABLE_NVTX "NVTX ranges for nsys profiling (needs the CUDA toolkit headers)" OFF)
option(LOKI_WARNINGS_AS_ERRORS "Make compiler warnings errors in Loki's own C++ sources" OFF)
# Debug stays unoptimized. The asan preset sets -O1 for the library's numerical code
# (lib/CMakeLists.txt), where the tests spend their time.
set(LOKI_DEBUG_OPTIMIZATION
    "-O0"
    CACHE STRING "Optimization flag of numerical code in Debug builds (-O0, or -O1 for sanitizers)"
)
set(LOKI_TEST_OPTIMIZATION
    ""
    CACHE STRING "Optimization flag of the C++ test sources (e.g. -O1, to compile them faster)"
)
option(LOKI_USE_SYSTEM_DEPS "Prefer compatible system packages over pinned bundled dependencies"
       OFF
)
# BUILD_SHARED_LIBS is a standard CMake option (ON = shared loki, OFF = static loki).
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)

# Python extensions are installed as a single module file; embed loki statically
# instead of shipping a separate libloki.so plus loader search-path tweaks.
if(LOKI_BUILD_PYTHON AND BUILD_SHARED_LIBS)
  message(FATAL_ERROR "LOKI_BUILD_PYTHON=ON requires BUILD_SHARED_LIBS=OFF. "
                      "Python wheels should statically link loki into libloki.cpython-*.so."
  )
endif()

# CUDA tristate: AUTO / ON / OFF
set(LOKI_CUDA
    "AUTO"
    CACHE STRING
          "CUDA build mode: AUTO (use GPU if toolchain found), ON (require GPU), OFF (CPU only)"
)
set_property(CACHE LOKI_CUDA PROPERTY STRINGS "AUTO" "ON" "OFF")
if(NOT LOKI_CUDA MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "LOKI_CUDA must be AUTO, ON, or OFF. Got: '${LOKI_CUDA}'.")
endif()

# GPU architecture(s) for nvcc ("native" = detect from local GPU at build time).
set(LOKI_CUDA_ARCHITECTURES
    "native"
    CACHE STRING "CUDA architectures passed to CMAKE_CUDA_ARCHITECTURES (e.g. native, 80, 86;90)"
)

# Force stock cuRAND Philox device RNG on all GPU architectures (disables cuRANDDx).
set(LOKI_FORCE_CURAND_RNG
    OFF
    CACHE BOOL "Use stock cuRAND Philox device RNG on all GPUs instead of cuRANDDx on sm_70+"
)

# C++20 for the whole project.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Loki uses no C++20 modules. Skip the dependency scan: it slows every build
# and adds @modmap arguments that clang-tidy cannot read.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to Release when no build type is specified (packaging-friendly).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Choose the type of build: Debug, Release, MinSizeRel, RelWithDebInfo." FORCE
  )
  set_property(
    CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo"
  )
endif()

# Optional LTO for Release builds.
if(CMAKE_BUILD_TYPE MATCHES "Release" AND LOKI_ENABLE_IPO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT ipo_supported)
  if(ipo_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "IPO/LTO enabled for Release build.")
  else()
    message(FATAL_ERROR "LOKI_ENABLE_IPO=ON but IPO/LTO is not supported by this toolchain.")
  endif()
else()
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION FALSE)
endif()

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
include(GNUInstallDirs)

# Internal compile-option interface (build tree only — not exported on install).
# Interface target: link any library/executable to this to inherit these flags.
# Usage: target_link_libraries(my_target PRIVATE ${LOKI_COMPILE_OPTIONS})
set(LOKI_COMPILE_OPTIONS ${PROJECT_NAME}_compile_options)
if(LOKI_CPU_ARCH)
  set(LOKI_MARCH_FLAG "-march=${LOKI_CPU_ARCH}")
elseif(LOKI_ENABLE_NATIVE_ARCH)
  set(LOKI_MARCH_FLAG "-march=native")
else()
  set(LOKI_MARCH_FLAG "")
endif()
message(STATUS "CPU target (Release): ${LOKI_MARCH_FLAG}")
add_library(${LOKI_COMPILE_OPTIONS} INTERFACE)
target_compile_options(${LOKI_COMPILE_OPTIONS} INTERFACE -Wall -Wextra -Wpedantic)
# Loki's targets only: the fetched dependencies keep their own warning flags.
target_compile_options(
  ${LOKI_COMPILE_OPTIONS}
  INTERFACE $<$<AND:$<BOOL:${LOKI_WARNINGS_AS_ERRORS}>,$<COMPILE_LANGUAGE:CXX>>:-Werror>
)
# Clang < 18 cannot vectorize some `#pragma omp simd` loops for a baseline
# x86-64 target and reports it as -Wpass-failed. The loop is still correct, so
# keep that one a warning.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 18.0)
  target_compile_options(
    ${LOKI_COMPILE_OPTIONS} INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wno-error=pass-failed>
  )
endif()
target_compile_options(
  ${LOKI_COMPILE_OPTIONS}
  INTERFACE $<$<CONFIG:Release>:-O3;-DNDEBUG;-ffast-math>
            $<$<CONFIG:Release>:${LOKI_MARCH_FLAG}>
            $<$<CONFIG:RelWithDebInfo>:-O2;-DNDEBUG;-g> $<$<CONFIG:MinSizeRel>:-Os;-DNDEBUG>
)

# CUDA toolchain detection. LOKI_CUDA is the user option, LOKI_ENABLE_CUDA the C++ macro.
# LOKI_USE_CUDA is what the build files test: CMAKE_CUDA_COMPILER stays in the cache
# when a build directory is switched to LOKI_CUDA=OFF.
set(LOKI_USE_CUDA OFF)
if(LOKI_CUDA STREQUAL "ON" OR LOKI_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  # nvcc usually lives outside the default PATH; seed CUDACXX before check_language.
  if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    find_program(
      LOKI_NVCC_EXECUTABLE nvcc
      HINTS ENV
            CUDA_PATH
            ENV
            CUDA_HOME
            ENV
            CUDA_ROOT
            /usr/local/cuda
            /opt/cuda
      PATH_SUFFIXES bin
    )
    if(LOKI_NVCC_EXECUTABLE)
      set(ENV{CUDACXX} "${LOKI_NVCC_EXECUTABLE}")
    endif()
  endif()
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(LOKI_USE_CUDA ON)
  elseif(LOKI_CUDA STREQUAL "ON")
    message(FATAL_ERROR "LOKI_CUDA=ON but no CUDA compiler (nvcc) was found. "
                        "Install CUDA >= 12.2 or use LOKI_CUDA=AUTO/OFF."
    )
  else()
    message(STATUS "CUDA compiler not found. Building CPU-only (LOKI_CUDA=AUTO).")
  endif()
elseif(LOKI_CUDA STREQUAL "OFF")
  message(STATUS "CUDA disabled by user (LOKI_CUDA=OFF). Building CPU-only.")
endif()

if(LOKI_USE_CUDA)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.2.0)
    # CUDA 12.0/12.1 ship a CCCL without cuda::std::span.
    message(FATAL_ERROR "CUDA >= 12.2 required. Found: ${CMAKE_CUDA_COMPILER_VERSION}")
  endif()
  message(STATUS "Found CUDA ${CMAKE_CUDA_COMPILER_VERSION}.")

  # Find CUDA Toolkit for proper include dirs and linking
  find_package(CUDAToolkit REQUIRED)

  set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
  # Static CUDA runtime for every CUDA-linked target (see lib/CMakeLists.txt).
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  set(LOKI_CUDA_OPTIONS ${PROJECT_NAME}_cuda_options)
  add_library(${LOKI_CUDA_OPTIONS} INTERFACE)
  target_compile_options(
    ${LOKI_CUDA_OPTIONS}
    INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:
              -Wno-pedantic
              --expt-extended-lambda
              --expt-relaxed-constexpr
              -Xcompiler=-Wall,-Wextra
              $<$<CONFIG:Debug>:-G;-g;-O0>
              $<$<CONFIG:Release>:-O3;-use_fast_math;-DNDEBUG>
              $<$<CONFIG:RelWithDebInfo>:-O2;-g;-lineinfo;-DNDEBUG>
              $<$<CONFIG:MinSizeRel>:-O2;-DNDEBUG>
              >
  )
  if(LOKI_FORCE_CURAND_RNG)
    target_compile_definitions(${LOKI_CUDA_OPTIONS} INTERFACE LOKI_FORCE_CURAND_RNG)
  endif()

  include(${PROJECT_SOURCE_DIR}/cmake/LokiCUDAArch.cmake)
  loki_validate_cuda_architectures()

  set(CMAKE_CUDA_ARCHITECTURES "${LOKI_CUDA_ARCHITECTURES}")
  message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  # Disable response files for better IDE integration
  set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
endif()

# CPM: bundled deps by default; LOKI_USE_SYSTEM_DEPS=ON prefers find_package first.
include(cmake/CPM.cmake)
set(CPM_USE_LOCAL_PACKAGES
    ${LOKI_USE_SYSTEM_DEPS}
    CACHE BOOL "Try to find packages locally before downloading" FORCE
)
if(DEFINED ENV{CPM_SOURCE_CACHE})
  set(CPM_SOURCE_CACHE
      $ENV{CPM_SOURCE_CACHE}
      CACHE PATH "Directory to cache downloaded CPM sources"
  )
endif()

# Target naming: library target is `loki`, exported alias is `loki::loki`.
set(LOKI_LIBRARY_NAME ${PROJECT_NAME})
set(LOKI_CMAKE_PACKAGE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")

add_subdirectory(lib)
if(LOKI_BUILD_APPLICATIONS)
  add_subdirectory(applications)
endif()
if(LOKI_BUILD_PYTHON)
  add_subdirectory(src)
endif()
if(LOKI_BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
if(LOKI_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

# Install / export: find_package(loki) + target loki::loki. Not under pip: a
# wheel holds the Python module, which contains loki, and the applications.
if(NOT SKBUILD)
  include(CMakePackageConfigHelpers)

  install(
    TARGETS ${LOKI_LIBRARY_NAME}
    EXPORT lokiTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

  install(
    DIRECTORY ${PROJECT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    PATTERN ".DS_Store" EXCLUDE
  )

  install(
    EXPORT lokiTargets
    FILE lokiTargets.cmake
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION ${LOKI_CMAKE_PACKAGE_DIR}
  )

  configure_file(
    ${PROJECT_SOURCE_DIR}/cmake/LokiCUDAConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/lokiCUDAConfig.cmake @ONLY
  )

  configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/LokiConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/lokiConfig.cmake
    INSTALL_DESTINATION ${LOKI_CMAKE_PACKAGE_DIR}
  )

  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/lokiConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
  )

  install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/lokiConfig.cmake
          ${CMAKE_CURRENT_BINARY_DIR}/lokiConfigVersion.cmake
          ${CMAKE_CURRENT_BINARY_DIR}/lokiCUDAConfig.cmake
    DESTINATION ${LOKI_CMAKE_PACKAGE_DIR}
  )
endif()

include(FeatureSummary)
feature_summary(WHAT ALL)

if(LOKI_USE_CUDA)
  message(
    STATUS
      "loki build mode: CPU + CUDA (LOKI_CUDA=${LOKI_CUDA}; backends chosen at run time via Exec)"
  )
else()
  message(STATUS "loki build mode: CPU-only (LOKI_CUDA=${LOKI_CUDA})")
endif()

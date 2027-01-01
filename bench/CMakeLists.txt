# Google Benchmark: prefer system libbenchmark-dev when available; pin via CPM otherwise.
find_package(benchmark CONFIG QUIET)
if(TARGET benchmark::benchmark_main)
  message(STATUS "Using system Google Benchmark")
else()
  CPMAddPackage(
    NAME benchmark
    VERSION 1.9.2
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.2.tar.gz
    URL_HASH SHA256=409075176168dc46bbb81b74c1b4b6900385b5d16bfc181d678afb060d928bd3
    OPTIONS "BENCHMARK_ENABLE_WERROR OFF" "BENCHMARK_FORCE_WERROR OFF"
            "BENCHMARK_ENABLE_TESTING OFF"
  )
endif()
if(NOT TARGET benchmark::benchmark_main)
  message(
    FATAL_ERROR
      "google/benchmark is required for LOKI_BUILD_BENCHMARKS=ON but was not found or downloaded."
  )
endif()
# Clang 23 treats __COUNTER__ in benchmark 1.9.2 headers as an error under
# -pedantic-errors. The warning is unused on older Clang.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  foreach(bench_target benchmark benchmark_main)
    if(TARGET ${bench_target})
      target_compile_options(${bench_target} PRIVATE -Wno-c2y-extensions)
    endif()
  endforeach()
endif()

set(LOKI_BENCH_TARGET ${PROJECT_NAME}_benchmarks)
file(GLOB LOKI_BENCH_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
if(LOKI_BENCH_SOURCES STREQUAL "")
  message(FATAL_ERROR "No benchmark sources (*.cpp) found in ${CMAKE_CURRENT_SOURCE_DIR}.")
endif()

add_executable(${LOKI_BENCH_TARGET} ${LOKI_BENCH_SOURCES})
target_link_libraries(
  ${LOKI_BENCH_TARGET} PRIVATE loki_fmt loki_spdlog ${PROJECT_NAME}::${LOKI_LIBRARY_NAME}
                               ${PROJECT_NAME}::internal ${LOKI_COMPILE_OPTIONS}
                               Boost::math benchmark::benchmark_main
)

if(NOT TARGET loki_app)
  message(
    FATAL_ERROR "loki_app is required for LOKI_BUILD_BENCHMARKS=ON. Enable LOKI_BUILD_APPLICATIONS."
  )
endif()
add_dependencies(${LOKI_BENCH_TARGET} loki_app)
target_compile_definitions(${LOKI_BENCH_TARGET} PRIVATE LOKI_APP_PATH="$<TARGET_FILE:loki_app>")
# Keep this after LOKI_COMPILE_OPTIONS so -Wpedantic does not re-enable the warning.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_library(loki_bench_no_c2y INTERFACE)
  target_compile_options(loki_bench_no_c2y INTERFACE -Wno-c2y-extensions)
  target_link_libraries(${LOKI_BENCH_TARGET} PRIVATE loki_bench_no_c2y)
endif()

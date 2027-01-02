#include <cstddef>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>

#include "loki/common/backend.hpp"
#include "loki/detection/score.hpp"

namespace {

constexpr std::size_t kNwidths   = 15;
constexpr std::size_t kNbins2d   = 4096;
constexpr std::size_t kMinLength = 1 << 12;
constexpr std::size_t kMaxLength = 1 << 17;
constexpr unsigned kSeed         = 42;

std::vector<float> uniform_samples(std::size_t size) {
    std::mt19937 gen(kSeed);
    std::uniform_real_distribution<float> dis(0.0F, 1.0F);
    std::vector<float> vec(size);
    for (auto& v : vec) {
        v = dis(gen);
    }
    return vec;
}

std::vector<std::size_t> boxcar_widths() {
    std::vector<std::size_t> widths(kNwidths);
    std::iota(widths.begin(), widths.end(), 1);
    return widths;
}

void snr_1d(benchmark::State& state) {
    const auto arr    = uniform_samples(state.range(0));
    const auto widths = boxcar_widths();
    std::vector<float> out(widths.size());
    for (auto _ : state) {
        loki::detection::snr_boxcar_1d(arr, widths, out, 1.0F);
        benchmark::DoNotOptimize(out.data());
    }
}

/// Args: number of profiles, threads.
void snr_2d(benchmark::State& state) {
    const auto nprofiles = static_cast<std::size_t>(state.range(0));
    const auto arr       = uniform_samples(nprofiles * kNbins2d);
    const auto widths    = boxcar_widths();
    std::vector<float> out(nprofiles * widths.size());
    const auto exec = loki::Exec::cpu(static_cast<int>(state.range(1)));
    for (auto _ : state) {
        loki::detection::snr_boxcar_2d(arr, widths, out, nprofiles, kNbins2d,
                                       1.0F, exec);
        benchmark::DoNotOptimize(out.data());
    }
}

BENCHMARK(snr_1d)->RangeMultiplier(2)->Range(kMinLength, kMaxLength);
BENCHMARK(snr_2d)
    ->ArgNames({"profiles", "threads"})
    ->ArgsProduct({benchmark::CreateRange(kMinLength, kMaxLength, 8), {1, 8}})
    ->UseRealTime();

} // namespace

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "loki/common/types.hpp"

namespace loki::simulation {

void generate_folded_profile(std::span<float> profile,
                             SizeType nbins,
                             float ducy   = 0.1F,
                             float center = 0.5F);

std::vector<float> generate_folded_profile(SizeType nbins = 100,
                                           float ducy     = 0.1F,
                                           float center   = 0.5F);

/// @p nsamps draws of N(0, 1). The same @p seed gives the same samples with
/// every compiler and standard library, and a longer series starts with the
/// samples of a shorter one.
[[nodiscard]] std::vector<float> generate_white_noise(SizeType nsamps,
                                                      std::uint64_t seed);

} // namespace loki::simulation

#include "loki/simulation/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/keyed_rng.hpp"
#include "lib/detail/math.hpp"

namespace loki::simulation {
void generate_folded_profile(std::span<float> profile,
                             SizeType nbins,
                             float ducy,
                             float center) {
    error_check::check_greater_equal(
        profile.size(), nbins,
        "generate_folded_profile: profile size must be >= nbins");
    // Get subspan for the actual work area
    const auto output = profile.subspan(0, nbins);
    // Generate phase values from 0 to 1 (exclusive)
    std::vector<float> phase(nbins);
    std::iota(phase.begin(), phase.end(), 0);
    const float step = 1.0F / static_cast<float>(nbins);
    std::ranges::transform(phase, phase.begin(),
                           [step](float i) { return i * step; });

    // Calculate sigma
    const float sigma =
        ducy / (2.0F * std::sqrt(2.0F * std::numbers::ln10_v<float>));

    // Calculate profile using wrapped phases
    std::ranges::transform(phase, output.begin(), [sigma, center](float p) {
        float diff = p - center;
        diff -= std::round(diff);
        return std::exp(-(diff * diff) / (2.0F * sigma * sigma));
    });

    // Normalize by max value
    const float max_val = std::ranges::max(output);
    std::ranges::transform(output, output.begin(),
                           [max_val](float val) { return val / max_val; });

    // Calculate L2 norm and normalize
    const float sum_of_squares =
        std::inner_product(output.begin(), output.end(), output.begin(), 0.0F);
    const float norm_factor = std::sqrt(sum_of_squares);
    std::ranges::transform(output, output.begin(), [norm_factor](float val) {
        return val / norm_factor;
    });
}

std::vector<float>
generate_folded_profile(SizeType nbins, float ducy, float center) {
    std::vector<float> profile(nbins);
    generate_folded_profile(profile, nbins, ducy, center);
    return profile;
}
std::vector<float> generate_white_noise(SizeType nsamps, std::uint64_t seed) {
    constexpr std::uint32_t kPurpose = 0x574E; // apart from other streams
    constexpr SizeType kBlock        = SizeType{1} << 16U;
    std::vector<float> out(nsamps);
    for (SizeType start = 0; start < nsamps; start += kBlock) {
        const SizeType block = start / kBlock;
        auto rng             = math::make_keyed_pcg32(
            seed, kPurpose, static_cast<std::uint32_t>(block >> 32U),
            static_cast<std::uint32_t>(block), 0U, 0U);
        math::NormalSampler::generate(
            rng,
            std::span(out).subspan(start, std::min(kBlock, nsamps - start)),
            0.0F, 1.0F);
    }
    return out;
}

} // namespace loki::simulation

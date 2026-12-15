#pragma once

/**
 * @file score_variant.hpp
 * @brief Internal single-pulse benchmark arm selection and GLRT numerical
 * floor constants. Internal.
 */

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace loki::detection::detail {

/// Internal benchmark arm for single-boxcar (E, V) scoring.
enum class SingleBoxcarArm : std::uint8_t {
    kGlrt         = 0, // Centered-E + Centered-V heteroscedastic GLRT (default)
    kAlpha        = 1, // Legacy uncentered alpha (benchmark-only)
    kCentredAlpha = 2, // Pre-centered E into alpha (benchmark/fallback arm)
};

inline constexpr float kGlrtEpsAbs32  = 1.0e-12F;
inline constexpr float kGlrtEpsRel32  = 1.0e-6F;
inline constexpr double kGlrtEpsAbs64 = 1.0e-30;
inline constexpr double kGlrtEpsRel64 = 1.0e-12;

/// Active single-boxcar benchmark arm (overridable via LOKI_BENCH_SINGLE_ARM).
inline SingleBoxcarArm active_single_boxcar_arm() noexcept {
    const char* env = std::getenv("LOKI_BENCH_SINGLE_ARM");
    if (env != nullptr) {
        const std::string_view v(env);
        if (v == "alpha") {
            return SingleBoxcarArm::kAlpha;
        }
        if (v == "centred_alpha") {
            return SingleBoxcarArm::kCentredAlpha;
        }
    }
    return SingleBoxcarArm::kGlrt;
}

/// Active GLRT relative exposure floor eta_floor (overridable via
/// LOKI_BENCH_GLRT_ETA_FLOOR, default 0.0F).
inline float active_glrt_eta_floor() noexcept {
    const char* env = std::getenv("LOKI_BENCH_GLRT_ETA_FLOOR");
    if (env != nullptr && env[0] != '\0') {
        char* end       = nullptr;
        const float val = std::strtof(env, &end);
        if (end != env && val >= 0.0F && val < 1.0F) {
            return val;
        }
    }
    return 0.0F;
}

} // namespace loki::detection::detail

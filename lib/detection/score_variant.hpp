#pragma once

/**
 * @file score_variant.hpp
 * @brief Internal numerical floor constants for heteroscedastic GLRT boxcar
 * scoring. Internal.
 */

namespace loki::detection::detail {

inline constexpr float kGlrtEpsAbs32           = 1.0e-12F;
inline constexpr float kGlrtEpsRel32           = 1.0e-6F;
inline constexpr double kGlrtEpsAbs64          = 1.0e-30;
inline constexpr double kGlrtEpsRel64          = 1.0e-12;
inline constexpr float kGlrtDefaultEtaFloor    = 0.1F;
inline constexpr double kGlrtDefaultEtaFloor64 = 0.1;

} // namespace loki::detection::detail

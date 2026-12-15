#pragma once

/**
 * @file glrt_constants.hpp
 * @brief Numerical floor constants of the heteroscedastic GLRT boxcar
 * scorers (FP32 kernels and FP64 references). Internal.
 */

namespace loki::detection::detail {

inline constexpr float kGlrtEpsAbs32  = 1.0e-12F;
inline constexpr float kGlrtEpsRel32  = 1.0e-6F;
inline constexpr double kGlrtEpsRel64 = 1.0e-12;
/// Absolute variance floor of the FP64 references (V_tot and window floors).
inline constexpr double kGlrtFloorAbs64        = 1.0e-12;
inline constexpr float kGlrtDefaultEtaFloor    = 0.1F;
inline constexpr double kGlrtDefaultEtaFloor64 = 0.1;

} // namespace loki::detection::detail

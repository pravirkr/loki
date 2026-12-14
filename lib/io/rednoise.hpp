#pragma once

/**
 * @file rednoise.hpp
 * @brief Host-side steps of red-noise whitening in the robust preprocessing
 * (PreprocessOptions::red_noise). Internal.
 *
 * Everything here works on block-level or octave-level data in double on
 * the host, so it is the same code and the same bits for every backend:
 * the octave statistics of the white-noise gate and of the power-law fit,
 * the fit itself, the design of the zero-phase low-pass and its run over
 * the block series. No transform of the series is used here; listed
 * birdies and zap_periodic, if set, keep their whole-series FFT.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/io/preprocess.hpp"

#include "lib/detail/utils.hpp"

namespace loki::io::detail {

/// Octave statistics: dyadic scale b (samples), b * median(d^2) / K, and
/// the number n of valid second differences d at that scale.
struct OctaveStats {
    std::vector<double> scale;
    std::vector<double> var;
    std::vector<double> count;
};

/**
 * @brief Dyadic `[1, -2, 1]` median variances of the valid samples of @p z
 * (`mask != 0`), normalised by `sqrt(1/v_i + 4/v_{i+1} + 1/v_{i+2})` (exact
 * `sqrt(6)` on unmasked blocks), from the full rate up to @p max_scale
 * samples.
 *
 * Each coarser level holds validity-weighted pair means; a level value is
 * valid when more than half of it is. A scale is kept when at least 24
 * second differences of valid triples exist; the loop stops below 48 level
 * samples. Variances are not normalised.
 */
[[nodiscard]] OctaveStats octave_variances(std::span<const float> z,
                                           std::span<const std::uint8_t> mask,
                                           double max_scale);

/// Octave variance of scale @p b (a power of two, samples) from the median
/// @p med of the squared normalised second differences: b med / median of
/// chi^2_1. Written so that every evaluation order gives the same bits (b is
/// a power of two), which keeps the CPU and CUDA octaves identical under
/// fast-math.
[[nodiscard]] inline double octave_var_from_median(double b,
                                                   double med) noexcept {
    // 1 / median of chi^2_1 (median of d^2 for unit-variance Gaussian d).
    constexpr double kInvMedChi2 = 1.0 / 0.454936423119572;
    return b * (med * kInvMedChi2);
}

/// Levels shorter than this end octave_variances().
inline constexpr SizeType kOctaveMinLevel = 48;
/// Fewest valid second differences for an octave to be kept.
inline constexpr SizeType kOctaveMinTriples = 24;

/// Whether the triple at @p i of a level (validity weights @p valid) counts.
[[nodiscard]] inline bool octave_triple_valid(const double* valid,
                                              SizeType i) noexcept {
    return valid[i] > 0.5 && valid[i + 1] > 0.5 && valid[i + 2] > 0.5;
}

/// Squared normalised second difference of the triple at @p i of a level.
/// Written in the order GCC's fast-math reassociation emits; the CUDA octave
/// kernel evaluates exactly this order.
[[nodiscard]] inline double
octave_triple_d2(const double* cur, const double* valid, SizeType i) noexcept {
    const double denom = std::sqrt(
        ((4.0 / valid[i + 1]) + (1.0 / valid[i + 2])) + (1.0 / valid[i]));
    const double d = ((cur[i + 2] + cur[i]) - (2.0 * cur[i + 1])) / denom;
    return d * d;
}

/// Validity-weighted mean of the pair @p i of a level into the next level.
inline void octave_coarsen_pair(const double* cur,
                                const double* valid,
                                SizeType i,
                                double& c_out,
                                double& v_out) noexcept {
    const double va = valid[2 * i];
    const double vb = valid[(2 * i) + 1];
    const double vs = va + vb;
    c_out           = vs > 0.0 ? ((cur[2 * i] * va) + (cur[(2 * i) + 1] * vb)) /
                                     std::max(vs, 1e-12)
                               : 0.0;
    v_out           = 0.5 * vs;
}

/// Tail of octave_variances() starting from an already-coarsened dyadic level
/// (@p cur, @p valid) at scale @p start_scale (samples), appending to @p out.
void octave_variances_from_level(std::vector<double>& cur,
                                 std::vector<double>& valid,
                                 double start_scale,
                                 double max_scale,
                                 OctaveStats& out);

/// Scales an unmasked series of @p n samples keeps with @p max_scale.
[[nodiscard]] SizeType octave_count(SizeType n, double max_scale) noexcept;

/// Divides the variances by the median of the first three; false if fewer
/// than three scales.
bool normalise_octaves(OctaveStats& o);

/// sum over scales j >= 3 of n_j max(log y_j, 0)^2 / 8.
[[nodiscard]] double gate_statistic(const OctaveStats& o);

/// Version tag of the built-in white-noise gate table.
inline constexpr std::string_view kGateTableVersion = "v2-k-varnorm-2026-12-13";

/// Gate threshold calibrated offline on white noise for @p n samples and
/// @p k scales (asymptotic K-keyed 99th percentile for K in [12, 20] and
/// N in [max(2^18, 48 * 2^(K-1)), 2^27]); empty outside the validated domain.
[[nodiscard]] std::optional<double> gate_table_threshold(SizeType n,
                                                         SizeType k) noexcept;

/// Variance of the scale-b statistic of S = (f_knee / f)^alpha per
/// (f_knee b dt)^alpha.
[[nodiscard]] double power_law_kernel(double alpha);

/// Profiled power-law fit to normalised octave variances (log-knee bounds
/// [1e-3, 0.2 / dt] Hz, alpha in [0.5, 4.6], soft-L1).
[[nodiscard]] PsdModel fit_power_law(const OctaveStats& o, double dt);

/// Inside the open alpha interval where the fit is trusted.
[[nodiscard]] inline bool alpha_in_guard(double alpha) noexcept {
    return alpha > 0.52 && alpha < 4.58;
}

/// Coarse-band octave shape diagnostics for the red-noise gate.
struct ShapeMetrics {
    double z_drop{0.0};
    double z_slope{0.0};
};

inline constexpr double kGateShapeDropMax  = 2.0;
inline constexpr double kGateShapeSlopeMin = 2.5;
inline constexpr double kGateBenefitStdMin = 1.45;

/// Coarse post-peak collapse (z_drop) and inverse-variance weighted upward
/// log-octave slope t-statistic (z_slope) on normalised octaves @p o.
[[nodiscard]] ShapeMetrics gate_shape_metrics(const OctaveStats& o);

/// Predicted un-whitened folded boxcar null std at frequency @p f0 (Hz) for
/// S(f) = 1 + (f_knee / f)^alpha and duty cycle @p duty up to @p max_harm
/// harmonics below @p f_nyq.
[[nodiscard]] double predicted_boxcar_null_std(const PsdModel& m,
                                               double f0,
                                               double f_nyq,
                                               double duty       = 0.2,
                                               SizeType max_harm = 128);

/// True when the coarse-band octave shape is consistent with power-law red
/// noise (no post-peak collapse and a significant upward slope).
[[nodiscard]] inline bool gate_shape_passes(const ShapeMetrics& sm) noexcept {
    return utils::is_finite(sm.z_drop) && utils::is_finite(sm.z_slope) &&
           sm.z_drop < kGateShapeDropMax && sm.z_slope > kGateShapeSlopeMin;
}

/// True when whitening predicts a material slow-band null-std reduction.
[[nodiscard]] inline bool gate_benefit_passes(double pred_std) noexcept {
    return utils::is_finite(pred_std) && pred_std > kGateBenefitStdMin;
}

/// One biquad (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2).
struct Biquad {
    double b0{0}, b1{0}, b2{0}, a1{0}, a2{0};
};

/// The whitening filter W(f) ~ HP4(f) / sqrt(S(f)) as six biquads.
struct LowpassDesign {
    std::array<Biquad, 6> sos{};
    /// Largest |  |H|^2 (1 + (f_hp/f)^4) sqrt(S) - 1 | over [f_hp, Nyquist].
    double error{0.0};
    bool ok{false};
};

/**
 * @brief Fits twelve poles and zeros (free gain, conjugate pairs allowed)
 * to HP4 / sqrt(S) at block rate 1 / @p dtd and checks the actual
 * coefficients on a dense grid up to the Nyquist frequency: `ok` only for
 * stable poles and a two-way error below 2 %.
 */
[[nodiscard]] LowpassDesign
design_lowpass(double dtd, const PsdModel& m, double f_hp);

/// Runs the six biquads of @p d forward and back from steady state, in place.
void sosfiltfilt_steady(const LowpassDesign& d, std::span<double> x);

/**
 * @brief l = zb - W zb: the part of the block series @p zb that whitening
 * removes, with W run forward and back (zero phase) over an odd pad
 * pivoted on lines fitted to the last ~1 s at each end, from steady state.
 */
[[nodiscard]] std::vector<double> lowpass_remove(std::span<const double> zb,
                                                 double dtd,
                                                 double f_hp,
                                                 const LowpassDesign& d);

/// Fills blocks with `have == 0` between the means of up to 8 valid
/// neighbours on each side (searched over 32 blocks); valid blocks unchanged.
void anchored_fill(std::span<double> v, std::span<const std::uint8_t> have);

/// Samples per block of the low-pass grid: the largest power of two B with
/// 1 / (B tsamp) >= 244 Hz; 0 if even B = 1 is too slow.
[[nodiscard]] SizeType decimation_block(double tsamp) noexcept;

} // namespace loki::io::detail

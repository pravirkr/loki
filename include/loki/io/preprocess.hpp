#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

namespace loki::io {

/// Preprocessing method applied to a raw timeseries.
enum class PreprocessMethod : std::uint8_t {
    /// Robust dual-array sufficient statistics: `ts_e = (T - mu) g / sigma^2`
    /// and `ts_v = g^2 / sigma^2` with local baseline, local variance and RFI
    /// masking (masked samples have `ts_e = ts_v = 0`).
    kRobust,
    /// Legacy path kept for verification: running-median detrend, one global
    /// z-score, `ts_v = 1`.
    kZScore,
};

/// Instrumental response `g = mu^alpha` of the robust method.
enum class GainModel : std::uint8_t {
    kAdditive,       ///< alpha = 0: g = 1 (calibrated / search data)
    kMultiplicative, ///< alpha = 1: g = mu (uncalibrated total power)
};

/// How a zapped Fourier bin (birdie window or periodic threshold) is
/// replaced.
enum class ZapMode : std::uint8_t {
    /// Complex Gaussian noise of the local mean power: a hard zap that
    /// leaves no coherent residual.
    kNoise,
    /// Keep the phase and scale the amplitude down to the local mean power
    /// (bins already below it are left alone). A bright pulsar keeps a
    /// coherent residual.
    kPhaseKept,
    /// Set the bin to zero.
    kZero,
};

/// Known periodic RFI: zap Fourier bins with `|f - k * freq| <= w_k / 2`
/// for `k = 1 .. harmonics` (or all harmonics up to Nyquist when
/// `harmonics == 0`). When `width_grows` is true, `w_k = k * width`;
/// otherwise `w_k = width`.
struct Birdie {
    double freq{0.0};        ///< Fundamental frequency, Hz
    double width{0.0};       ///< Base width, Hz
    SizeType harmonics{1};   ///< Harmonic count (0 = all up to Nyquist)
    bool width_grows{false}; ///< Scale width linearly with harmonic k
};

/// Handling of integer-valued (quantised) input by the robust method.
enum class QuantisationMode : std::uint8_t {
    /// Detect a lattice of values (e.g. 8-bit counts) whose step is not
    /// small against the noise; if found, the statistics see the series with
    /// a keyed uniform dither of one step (the output does not), and the
    /// output variance loses the step's q^2 / 12. Continuous data are left
    /// as they are.
    kAuto,
    /// No detection: every series is treated as continuous.
    kOff,
};

/// Red-noise whitening of the robust method (experimental, opt-in).
enum class RedNoiseMode : std::uint8_t {
    /// The robust method as before, bit for bit.
    kOff,
    /// Power-law red noise: a first pass blind to slow wander, a frozen
    /// baseline, a fitted power law S(f) = 1 + (f_knee / f)^alpha in white
    /// units (with a white-noise gate) and a zero-phase low-pass on block
    /// means of the series, subtracted before the bad-block flags. No
    /// transform of the series. Listed birdies and zap_periodic, if set,
    /// still use their whole-series FFT on the whitened series.
    kPowerLaw,
};

/// Power-law noise model S(f) = 1 + (f_knee / f)^alpha, in white units.
struct PsdModel {
    double f_knee{0.0}; ///< Hz
    double alpha{0.0};
};

/**
 * @brief Read periodic RFI birdies from a whitespace-separated text file.
 *
 * Comments (`#` to end of line) and blank lines are ignored.
 * - `.zaplist` files (PRESTO format): `freq_hz width_hz` (centre and full
 *   width). Barycentric lines (`B` prefix) are skipped.
 * - Other files (peasoup / PRESTO `.birds` format): `freq_hz width_hz`,
 *   optionally followed by `n_harmonics` (at least 1), `grow` (`0`/`1` or
 *   `false`/`true`: width scales as `k * width_hz`) and `bary`. Barycentric
 *   lines (`bary` = 1) and pulsar lines (`P name n_harmonics`) are skipped.
 *
 * Skipped lines are counted in one warning: the series is searched at
 * topocentric frequencies.
 *
 * @throws std::runtime_error if @p path cannot be opened.
 * @throws std::invalid_argument on malformed lines or out-of-range values.
 */
[[nodiscard]] std::vector<Birdie>
read_birdies_file(const std::filesystem::path& path);

/**
 * @brief Options of preprocess().
 *
 * Windows and block scales are in seconds. See docs/preprocessing.md for the
 * algorithm and guidance on each value.
 */
struct PreprocessOptions {
    PreprocessMethod method{PreprocessMethod::kRobust};
    /// Baseline (running median) window, seconds. Both methods.
    double filter_window{1.0};

    // --- kRobust ---
    GainModel gain_model{GainModel::kAdditive};
    /// Local variance window, seconds; 0 uses the baseline window.
    double variance_window{0.0};
    /// Blocks per window: the baseline is a running median of block medians.
    SizeType window_blocks{101};
    /// Rounds of (statistics -> bad-block flags) before the final statistics.
    SizeType n_iter{2};
    /// Bad-block scales in seconds; empty disables bad-block masking.
    std::vector<double> block_scales{0.016, 0.065, 0.26, 1.05};
    /// Robust z-score above which a block mean or variance is flagged.
    double block_sigma{6.0};
    /// Blocks with fewer valid samples than this fraction are masked.
    double min_good_fraction{0.3};
    /// Samples with |T - mu| / sigma above this are zeroed; 0 disables.
    double clip_sigma{6.0};
    /// Zap Fourier bins whose whitened power exceeds zap_sigma.
    bool zap_periodic{false};
    /// Gaussian-equivalent significance of the periodic zap threshold.
    double zap_sigma{8.0};
    /// Running-median width (Fourier bins) used to whiten the power spectrum.
    SizeType zap_whiten_bins{1001};
    /// Known RFI frequencies, always zapped when non-empty.
    std::vector<Birdie> birdies;
    /// How zapped bins are replaced.
    ZapMode zap_mode{ZapMode::kNoise};
    /// Seed of the kNoise fill; empty derives it from the input samples, so
    /// different series (e.g. DM trials) get independent fills.
    std::optional<std::uint64_t> zap_seed;
    /// Red-noise whitening (experimental). Not combined with the
    /// multiplicative gain model yet.
    RedNoiseMode red_noise{RedNoiseMode::kOff};
    /// Use this model instead of the fit, with the gate skipped (diagnostic).
    std::optional<PsdModel> red_noise_model;
    /// White-noise gate threshold for a geometry without a calibrated entry;
    /// empty uses the built-in table, and a missing entry skips whitening.
    std::optional<double> red_noise_gate_threshold;
    /// Quantised (integer-valued) input; robust method only.
    QuantisationMode quantisation{QuantisationMode::kAuto};

    // --- kZScore ---
    LocMethod loc{LocMethod::kMean};
    ScaleMethod scale{ScaleMethod::kIqr};
    /// Block-averaged running median for long windows (false: exact filter).
    bool fast_median{true};
    SizeType fast_median_min_points{101};

    /// @brief Throws std::invalid_argument on an out-of-range value.
    void validate() const;
};

/**
 * @brief Summary of a preprocess() call.
 *
 * The block-level arrays describe the robust estimates (empty for kZScore):
 * block `b` covers samples `[b * block_size, min((b + 1) * block_size, n))`.
 */
struct PreprocessReport {
    PreprocessMethod method{PreprocessMethod::kRobust};
    SizeType nsamps{0};
    /// Effective baseline / variance windows in samples.
    SizeType baseline_window{0};
    SizeType variance_window{0};
    /// Samples per statistics block (kRobust).
    SizeType block_size{0};
    /// Samples zeroed by bad-block masking.
    SizeType n_masked{0};
    /// Samples zeroed by the per-sample clip (not counting masked ones).
    SizeType n_clipped{0};
    /// Fourier bins zapped (threshold and birdies).
    SizeType n_zapped{0};
    /// Self-check of the zap, per frequency band: the mean whitened power of
    /// the output's flagged bins (birdie windows and threshold bins) over
    /// that of its other bins. ZapMode::kNoise leaves about 1, kZero about 0
    /// and kPhaseKept about 1 - 1/e on noise; above that, power is left in
    /// the windows.
    struct ZapBand {
        double f_lo{0.0};      ///< Hz
        double f_hi{0.0};      ///< Hz
        SizeType n_zapped{0};  ///< Zapped bins in the band
        double power_ratio{0}; ///< In-window over out-of-window power
    };
    std::vector<ZapBand> zap_bands;
    /// Longest contiguous run of zero-weight samples.
    SizeType longest_masked_run{0};
    /// Global robust scale of the raw series.
    double global_scale{0.0};
    /// Step of the detected value lattice (QuantisationMode::kAuto); 0 when
    /// the series was treated as continuous.
    double quantisation_step{0.0};
    /// Output normalisation: `ts_e` and `ts_v` carry `c` and `c^2` so that
    /// the median nonzero `ts_v` is 1. S/N is independent of `c`.
    double norm{1.0};
    std::vector<float> block_mu;
    std::vector<float> block_sigma;
    /// Fraction of valid samples per block.
    std::vector<float> block_good_fraction;

    /// What red-noise whitening did (PreprocessOptions::red_noise).
    struct RedNoise {
        enum class Status : std::uint8_t {
            kWhitened,         ///< the low-pass was subtracted
            kGateClosed,       ///< the series reads as white
            kBoundGuard,       ///< fitted alpha on a bound: not a power law
            kGateUnavailable,  ///< no gate threshold for this geometry
            kInsufficientData, ///< too few octaves or valid samples
            kDesignFailed,     ///< the low-pass failed its accuracy check
        };
        Status status{Status::kGateUnavailable};
        double gate_stat{0.0};
        double gate_threshold{0.0}; ///< 0 when unavailable
        /// Built-in gate table version when the table supplied the threshold;
        /// empty for a manual threshold, explicit model or unavailable
        /// geometry.
        std::string gate_table_version;
        PsdModel model; ///< fitted or given; 0 when not fitted
        /// Samples per block of the low-pass grid; f_dec = 1 / (B tsamp).
        SizeType dec_block{0};
        double f_hp{0.0};         ///< high-pass corner, Hz
        double design_error{0.0}; ///< largest relative two-way error
        /// Samples excluded by the first pass (diagnostic only).
        SizeType n_first_pass{0};
        /// Octave scales (samples), normalised variances and counts.
        std::vector<double> octave_scale;
        std::vector<double> octave_var;
        std::vector<double> octave_count;
    };
    std::optional<RedNoise> red_noise;

    /// Fraction of samples with zero weight.
    [[nodiscard]] double zero_weight_fraction() const noexcept {
        return nsamps == 0 ? 0.0
                           : static_cast<double>(n_masked + n_clipped) /
                                 static_cast<double>(nsamps);
    }
};

/**
 * @brief Build the folding inputs `ts_e` and `ts_v` from a raw timeseries.
 *
 * Validation happens here, once, so the fold and score hot loops need none:
 * on return `ts_e` is finite, `ts_v` is finite and non-negative, `ts_v == 0`
 * only for masked or clipped samples (where `ts_e == 0` too), and at least one
 * sample has `ts_v > 0`.
 *
 * @param raw Raw samples (finite). May alias @p ts_e.
 * @param tsamp Sample interval in seconds.
 * @param ts_e Output weighted signal, same length as @p raw.
 * @param ts_v Output weights (statistical information), same length.
 * @param options Method and parameters.
 * @param exec Backend; GPU runs PreprocessMethod::kRobust, spectral zap
 * included (kZScore runs on the CPU). A GPU zap agrees with the CPU's at
 * float level, not bit for bit (docs/preprocessing.md).
 * @throws std::invalid_argument on bad sizes or options, non-finite input,
 * a constant series, or a fully masked series.
 */
PreprocessReport preprocess(std::span<const float> raw,
                            double tsamp,
                            std::span<float> ts_e,
                            std::span<float> ts_v,
                            const PreprocessOptions& options = {},
                            Exec exec                        = {});

} // namespace loki::io

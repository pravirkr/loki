#pragma once

/**
 * @file preprocess_robust.hpp
 * @brief Backend-neutral part of the robust preprocessing
 * (loki::io::preprocess, PreprocessMethod::kRobust). Internal.
 *
 * The method alternates per-sample passes (block medians and variances,
 * whitening, bad-block sums, the output pass) with steps on the block
 * statistics. The orchestration in preprocess_robust.cpp is the same for
 * every backend; RobustStages runs both kinds of step where the data lives
 * (block arrays are BlockArray handles), so on a GPU only scalars and the
 * final report cross to the host. Each block step is written so that every
 * backend gives the same bits: the CPU through the host functions below,
 * the GPU through kernels in the same operation order.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/io/preprocess.hpp"

#include "lib/detail/utils.hpp"
#include "lib/io/lowpass_scan.hpp"
#include "lib/io/rednoise.hpp"

namespace loki::io::detail {

/// Smallest statistics block; robust block estimates need a few samples.
inline constexpr SizeType kMinStatBlock = 32;
/// Shortest series the robust method accepts.
inline constexpr SizeType kMinRobustSamples = 16;
/// Smallest bad-block scale in samples and the fewest blocks per scale.
inline constexpr SizeType kMinFlagBlock  = 8;
inline constexpr SizeType kMinFlagBlocks = 8;
/// Variance floor relative to the median block variance.
inline constexpr double kRelVarFloor = 1e-6;

/// Contiguous blocks of `block` samples; the last one may be shorter.
struct BlockGrid {
    SizeType n{0};
    SizeType block{1};
    SizeType nblocks{0};

    BlockGrid(SizeType n_samples, SizeType block_size);

    [[nodiscard]] SizeType begin(SizeType b) const noexcept {
        return b * block;
    }
    [[nodiscard]] SizeType end(SizeType b) const noexcept {
        return b + 1 == nblocks ? n : (b + 1) * block;
    }
    [[nodiscard]] double center(SizeType b) const noexcept {
        return static_cast<double>(begin(b)) +
               (0.5 * static_cast<double>(end(b) - begin(b) - 1));
    }
};

/**
 * @brief Linear interpolation of block values to the samples of block @p b.
 *
 * Values sit at block centres; samples outside the first and last centre
 * take the end values. Writes `grid.end(b) - grid.begin(b)` values to @p out.
 */
void interpolate_block(const BlockGrid& grid,
                       std::span<const float> values,
                       SizeType b,
                       float* out) noexcept;

/// Window length in samples for @p window_sec, clamped to [1, n].
[[nodiscard]] SizeType
window_in_samples(double window_sec, double tsamp, SizeType n);

/// Nearest odd count of blocks covering @p window samples (>= 1).
[[nodiscard]] SizeType blocks_per_window(SizeType window, SizeType block);

/// Fewest valid samples a block of @p len on a grid of @p block needs:
/// max(min(block, 3), ceil(min_good * len)). The floor comes from the grid,
/// not from @p len, so a series' last block of one or two samples is not
/// usable on its own (too noisy to anchor the edge of a running median),
/// while a grid of one-bin blocks (the spectral zap path) still is.
[[nodiscard]] SizeType min_valid(double min_good, SizeType len, SizeType block);

/// Median of v[0, n) (mean of the two middle values for even n). Reorders v.
template <typename T> double median_inplace(T* v, SizeType n) noexcept {
    const SizeType h = n / 2;
    std::nth_element(v, v + h, v + n);
    const auto hi = static_cast<double>(v[h]);
    if (n % 2 == 1) {
        return hi;
    }
    const auto lo = static_cast<double>(*std::max_element(v, v + h));
    return 0.5 * (lo + hi);
}

/// Median of a small vector (copied).
[[nodiscard]] double median_of(std::vector<double> v);

/// Gaussian-consistent robust spread: 1.4826 * MAD about @p med.
[[nodiscard]] double robust_spread(const std::vector<double>& v, double med);

/// Running mean of the usable entries (see preprocess_kernels.hpp).
[[nodiscard]] std::vector<float> masked_running_mean(
    std::span<const float> v, std::span<const std::uint8_t> usable, SizeType k);

/// Centred running mean over @p k entries (odd), extending the series by
/// point reflection about its ends so that linear trends are unbiased.
[[nodiscard]] std::vector<float>
reflected_running_mean(std::span<const float> v, SizeType k);

/// Fills entries with `have == 0` by linear interpolation in place.
/// @throws std::invalid_argument if no entry has a value.
void fill_holes(std::span<float> v, std::span<const std::uint8_t> have);

/// Longest run of zeros in @p v.
[[nodiscard]] SizeType longest_zero_run(std::span<const float> v) noexcept;

/**
 * @brief Bad-block decisions of one flagging scale from the per-block sums.
 *
 * @p cnt, @p s1 and @p s2 are the count, sum and sum of squares of the valid
 * whitened residuals of each block of @p g. Blocks with too few valid
 * samples, or whose mean or mean-square statistic is beyond @p nsigma robust
 * spreads, get `bad = 1`; the others 0.
 */
void flag_decisions(const BlockGrid& g,
                    std::span<const SizeType> cnt,
                    std::span<const double> s1,
                    std::span<const double> s2,
                    double nsigma,
                    double min_good,
                    std::span<std::uint8_t> bad);

// --- Spectral zap: host helpers shared by the backends -------------------

/// make_keyed_pcg32 purpose of the noise drawn into zapped bins.
inline constexpr std::uint32_t kZapNoisePurpose = 1;
/// Default removal passes of a hard zap on data with gaps.
inline constexpr SizeType kZapGapPasses = 3;
/// Gap fraction from which a hard zap makes its extra passes.
inline constexpr double kZapMinGapFraction = 1e-4;
/// Samples per chunk of the input hash that seeds the noise fill.
inline constexpr SizeType kZapSeedChunk = SizeType{1} << 20U;

/// Power threshold in Exp(1) units with upper-tail probability equal to the
/// Gaussian upper tail at @p sigma.
[[nodiscard]] double exp_power_threshold(double sigma);

/// Inclusive range of spectral bins.
struct BinRange {
    SizeType lo{0};
    SizeType hi{0};
};

/// The bin ranges (of @p nf, DC excluded, possibly overlapping) inside
/// @p birdies over an observation of @p t_obs seconds; a birdie narrower
/// than a bin covers the nearest bin. Empty ranges are left out.
[[nodiscard]] std::vector<BinRange>
birdie_ranges(std::span<const Birdie> birdies, double t_obs, SizeType nf);

/// 1 for the bins of birdie_ranges(), 0 elsewhere (size @p nf).
[[nodiscard]] std::vector<std::uint8_t>
birdie_bins(std::span<const Birdie> birdies, double t_obs, SizeType nf);

/// The noise seed of a series of @p n samples from the FNV-1a hashes of its
/// kZapSeedChunk-sample chunks, in order.
[[nodiscard]] std::uint64_t
combine_chunk_hashes(SizeType n, std::span<const std::uint64_t> hashes);

/// Geometry of the local mean power of @p nf bins with a running-median
/// width of @p whiten_bins: blocks of `block` bins, `k` blocks per window.
struct PowerGrid {
    SizeType block{1};
    SizeType k{1};
};
[[nodiscard]] PowerGrid power_grid(SizeType whiten_bins, SizeType nf);

/// Samples per block of the valid-sample indicator that GapRetention
/// transforms (the tail shorter than a block is left out).
[[nodiscard]] inline SizeType gap_retention_block(SizeType n) noexcept {
    return std::max<SizeType>(n >> 20U, 1);
}

/**
 * In-window power that zeroing the gaps leaves of a fill that is white
 * over a run of W flagged bins:
 * sum_{|q| < W} |M(q)|^2 (1 - |q| / W) / n^2, with M the spectrum of the
 * valid-sample indicator. (1 - f)^2 for gaps much shorter than 1 / W (f the
 * gap fraction), 1 - f for much longer ones. M is taken from the indicator
 * averaged over blocks of gap_retention_block(n) samples, which is exact
 * enough at the low q that matter.
 */
class GapRetention {
public:
    /// @p fraction: the valid fraction of each whole block.
    explicit GapRetention(std::span<const float> fraction);

    /// Retention for a run of @p width bins.
    [[nodiscard]] double operator()(SizeType width) const;

private:
    std::vector<double> m_s0; // prefix sums of |M(q)|^2 / n^2
    std::vector<double> m_s1; // prefix sums of q |M(q)|^2 / n^2
    double m_dc{0.0};
    double m_total{0.0};
};

/// NormalSampler's half-normal table, for a device noise fill
/// (math::normal_from_lut).
[[nodiscard]] std::span<const float> zap_noise_lut();

/// Edges of the zap self-check bands, Hz: 0, 10, 20, 50, 100, ... up to
/// the Nyquist frequency @p f_nyq.
[[nodiscard]] std::vector<double> zap_band_edges(double f_nyq);

/// FFT length for whole-series spectral zapping of @p n samples: returns @p n
/// when @p n is already 7-smooth (factors in {2, 3, 5, 7}), otherwise the
/// smallest even 7-smooth integer >= @p n. Keeps cuFFT on native mixed-radix
/// kernels (avoiding 64-bit plan failures on large prime-factor lengths) and
/// keeps CPU and GPU on the same frequency grid.
[[nodiscard]] SizeType zap_fft_length(SizeType n) noexcept;

/**
 * @brief A block-level array (one value per block of a BlockGrid) held by a
 * RobustStages backend: host memory on the CPU, device memory on a GPU.
 * Only the backend that made it reads or writes it; run_robust() moves the
 * values to the host only for the report.
 */
template <typename T> class BlockArray {
public:
    BlockArray()                             = default;
    virtual ~BlockArray()                    = default;
    BlockArray(const BlockArray&)            = delete;
    BlockArray& operator=(const BlockArray&) = delete;
    BlockArray(BlockArray&&)                 = delete;
    BlockArray& operator=(BlockArray&&)      = delete;

    [[nodiscard]] virtual SizeType size() const noexcept = 0;
};

using BlocksF                        = BlockArray<float>;
using BlocksU8                       = BlockArray<std::uint8_t>;
using BlocksD                        = BlockArray<double>;
using BlocksN                        = BlockArray<SizeType>;
template <typename T> using BlockPtr = std::unique_ptr<BlockArray<T>>;

/// A BlockArray in host memory (the CPU backend's).
template <typename T> class HostBlocks final : public BlockArray<T> {
public:
    explicit HostBlocks(SizeType n) : v(n, T{}) {}
    [[nodiscard]] SizeType size() const noexcept override { return v.size(); }
    std::vector<T> v;
};

/// The values of a HostBlocks made by the CPU backend.
template <typename T> std::vector<T>& host_values(BlockArray<T>& a) {
    return static_cast<HostBlocks<T>&>(a).v;
}
template <typename T>
const std::vector<T>& host_values(const BlockArray<T>& a) {
    return static_cast<const HostBlocks<T>&>(a).v;
}

// --- Block-level steps on host memory. The CPU backend runs them as its
// block-level stages; a GPU backend's kernels give the same bits. ---

/// White level per block from the first-difference medians: med =
/// med * kMadScale / sqrt(2) (in double, rounded to float); a block stays
/// usable only with a positive level.
void white_level(std::span<float> med, std::span<std::uint8_t> usable);

/// v = max(v, floor), then v = v * v if @p square.
void floor_values(std::span<float> v, float floor, bool square);

/// Removes the rounding variance q2 = q^2 / 12 of a quantised input from
/// block variances, never below a quarter of a block's value.
void undither_variance(std::span<float> var, double q2);

/// Median of v[b] over the blocks with `usable[b] != 0` (every block when
/// @p usable is empty); nothing when there is none.
[[nodiscard]] std::optional<double>
median_where(std::span<const float> v, std::span<const std::uint8_t> usable);

/// Median over the blocks with `good > 0` of g^2 / var (g = mu if @p mult,
/// else 1); nothing when there is none.
[[nodiscard]] std::optional<double> norm_median(std::span<const float> mu,
                                                std::span<const float> var,
                                                std::span<const float> good,
                                                bool mult);

/// Seed of portable_cbrt(): about a third of the bits plus two thirds of the
/// exponent bias, within a few percent of the cube root.
inline constexpr std::uint64_t kCbrtSeed = 0x2A9F7893782DA1CEULL;

/**
 * @brief Cube root of @p x > 0 (0 for x <= 0) for the bad-block
 * statistics: an integer seed and five Newton steps y += (x - y^3) / y^2 / 3,
 * each operation one IEEE rounding or one explicit fused multiply-add (so
 * that no compiler can reorder it), so the CPU and the GPU give the same
 * bits; std::cbrt and CUDA's cbrt differ in the last bit. Within 4 ulp of
 * the root for normal @p x.
 */
LOKI_HD inline double portable_cbrt(double x) noexcept {
#ifdef __CUDA_ARCH__
    if (!isfinite(x) || x <= 0.0) {
        return 0.0;
    }
#else
    if (!utils::is_finite(x) || x <= 0.0) {
        return 0.0;
    }
#endif
    constexpr double kThird = 1.0 / 3.0;
#ifdef __CUDA_ARCH__
    const auto bits = static_cast<std::uint64_t>(__double_as_longlong(x));
    double y =
        __longlong_as_double(static_cast<long long>((bits / 3U) + kCbrtSeed));
    for (int k = 0; k < 5; ++k) {
        const double y2 = __dmul_rn(y, y);
        const double r  = __fma_rn(-y2, y, x);
        y               = __fma_rn(__ddiv_rn(r, y2), kThird, y);
    }
#else
    double y = std::bit_cast<double>((std::bit_cast<std::uint64_t>(x) / 3U) +
                                     kCbrtSeed);
    for (int k = 0; k < 5; ++k) {
        const double y2 = y * y;
        const double r  = std::fma(-y2, y, x);
        y               = std::fma(r / y2, kThird, y);
    }
#endif
    return y;
}

/// portable_cbrt() as the library's host code is compiled (for tests).
[[nodiscard]] double portable_cbrt_host(double x) noexcept;

/**
 * @brief Bad blocks from the central second moment only (no mean test):
 * blocks with too few valid samples, or whose Wilson-Hilferty variance
 * statistic is beyond @p nsigma robust spreads (floored at 1).
 */
void central_decisions(const BlockGrid& g,
                       std::span<const SizeType> cnt,
                       std::span<const double> s1,
                       std::span<const double> s2,
                       double nsigma,
                       double min_good,
                       std::span<std::uint8_t> bad);

/// The low-pass input of the red-noise whitening: the mean of the valid `z`
/// of each of the first @p nbk full blocks of @p block samples (from the
/// flag_sums() of those blocks: @p cnt, @p s1), with blocks of fewer than
/// block / 2 valid samples filled by anchored_fill().
void lowpass_input(std::span<const SizeType> cnt,
                   std::span<const double> s1,
                   SizeType block,
                   std::span<double> zb);

/**
 * @brief The passes of the robust method on one backend.
 *
 * The series lives in the implementation: the working copy `x` (the input,
 * later the output ts_e), a scratch row `z` (whitened residuals, later the
 * output ts_v) and a sample mask (1 = valid). Block-level arrays are
 * BlockArray handles of the same backend, so they stay where the series is;
 * only scalars (medians, counts, status) and the report cross to the host.
 */
class RobustStages {
public:
    RobustStages()                               = default;
    virtual ~RobustStages()                      = default;
    RobustStages(const RobustStages&)            = delete;
    RobustStages& operator=(const RobustStages&) = delete;
    RobustStages(RobustStages&&)                 = delete;
    RobustStages& operator=(RobustStages&&)      = delete;

    // --- Block arrays (zero-filled on creation) ---
    [[nodiscard]] virtual BlockPtr<float> blocks_f(SizeType n)         = 0;
    [[nodiscard]] virtual BlockPtr<std::uint8_t> blocks_u8(SizeType n) = 0;
    [[nodiscard]] virtual BlockPtr<double> blocks_d(SizeType n)        = 0;
    [[nodiscard]] virtual BlockPtr<SizeType> blocks_n(SizeType n)      = 0;
    [[nodiscard]] virtual std::vector<float> to_host(const BlocksF& a) = 0;
    [[nodiscard]] virtual std::vector<std::uint8_t>
    to_host(const BlocksU8& a)                                            = 0;
    [[nodiscard]] virtual std::vector<double> to_host(const BlocksD& a)   = 0;
    [[nodiscard]] virtual std::vector<SizeType> to_host(const BlocksN& a) = 0;
    virtual void from_host(std::span<const float> h, BlocksF& a)          = 0;
    virtual void from_host(std::span<const std::uint8_t> h, BlocksU8& a)  = 0;
    virtual void from_host(std::span<const double> h, BlocksD& a)         = 0;
    virtual void from_host(std::span<const SizeType> h, BlocksN& a)       = 0;

    // --- Per-sample passes ---

    /// @throws std::invalid_argument if `x` has a non-finite value.
    virtual void check_finite() = 0;
    /// Sets every sample of the mask to valid.
    virtual void reset_mask() = 0;
    /// Median of the valid samples of every block (see block_medians()).
    virtual void block_medians(const BlockGrid& grid,
                               double min_good,
                               BlocksF& med,
                               BlocksU8& usable,
                               BlocksF& good) = 0;
    /// Robust variance of `x - mu` per block (see block_variances()).
    virtual void block_variances(const BlockGrid& grid,
                                 const BlocksF& mu,
                                 double min_good,
                                 BlocksF& var,
                                 BlocksU8& usable) = 0;
    /// `z = (x - mu) / sigma` (see whiten()).
    virtual void
    whiten(const BlockGrid& grid, const BlocksF& mu, const BlocksF& var) = 0;
    /// Count, sum and sum of squares of the valid `z` of every block of
    /// @p g, ignoring `|z| > clip` (0 keeps all).
    virtual void flag_sums(const BlockGrid& g,
                           float clip,
                           BlocksN& cnt,
                           BlocksD& s1,
                           BlocksD& s2) = 0;
    /// Number of valid samples of the mask.
    [[nodiscard]] virtual SizeType count_valid() = 0;
    /// Masks every sample of the blocks of @p g with `bad != 0`.
    virtual void mask_blocks(const BlockGrid& g, const BlocksU8& bad) = 0;
    /**
     * @brief Zaps periodic RFI and birdies (PreprocessOptions::zap_periodic,
     * birdies) and updates `x`.
     * @return Number of zapped bins.
     */
    virtual SizeType zap(const BlockGrid& grid,
                         const BlocksF& mu,
                         const BlocksF& var,
                         double tsamp,
                         const PreprocessOptions& o) = 0;
    /// Self-check of the last zap() on ts_e (after output()); see
    /// zap_bands(). Backends that do not zap return nothing.
    [[nodiscard]] virtual std::vector<PreprocessReport::ZapBand>
    zap_check(double /*tsamp*/, const PreprocessOptions& /*o*/) {
        return {};
    }
    /// Output pass: ts_e into `x`, ts_v into `z`.
    /// @return The numbers of clipped and of masked samples.
    virtual std::pair<SizeType, SizeType> output(const BlockGrid& grid,
                                                 const BlocksF& mu,
                                                 const BlocksF& var,
                                                 float cf,
                                                 float clip2,
                                                 bool mult) = 0;

    // --- Block-level steps (see the host functions of the same names) ---

    /// fill_holes() of @p v where `have == 0`.
    virtual void fill_holes(BlocksF& v, const BlocksU8& have) = 0;
    /// Sets every entry of @p u to @p value.
    virtual void set_all(BlocksU8& u, std::uint8_t value) = 0;
    /// masked_running_median() of @p v into @p out, holes filled.
    virtual void running_median(const BlocksF& v,
                                const BlocksU8& usable,
                                SizeType k,
                                BlocksF& out) = 0;
    /// reflected_running_mean() of @p v into @p out.
    virtual void
    reflected_running_mean(const BlocksF& v, SizeType k, BlocksF& out) = 0;
    /// masked_running_mean() of @p v into @p out.
    virtual void masked_running_mean(const BlocksF& v,
                                     const BlocksU8& usable,
                                     SizeType k,
                                     BlocksF& out) = 0;
    /// median_where(); @p usable null for every block.
    [[nodiscard]] virtual std::optional<double>
    median_where(const BlocksF& v, const BlocksU8* usable) = 0;
    /// white_level().
    virtual void white_level(BlocksF& med, BlocksU8& usable) = 0;
    /// floor_values().
    virtual void floor_values(BlocksF& v, float floor, bool square) = 0;
    /// v *= w.
    virtual void multiply(BlocksF& v, const BlocksF& w) = 0;
    /// undither_variance().
    virtual void undither_variance(BlocksF& var, double q2) = 0;
    /// norm_median().
    [[nodiscard]] virtual std::optional<double> norm_median(const BlocksF& mu,
                                                            const BlocksF& var,
                                                            const BlocksF& good,
                                                            bool mult) = 0;
    /// Smallest entry of @p v.
    [[nodiscard]] virtual float min_value(const BlocksF& v) = 0;
    /// flag_decisions() of the sums of a flag_sums() pass over @p g.
    virtual void flag_decisions(const BlockGrid& g,
                                const BlocksN& cnt,
                                const BlocksD& s1,
                                const BlocksD& s2,
                                double nsigma,
                                double min_good,
                                BlocksU8& bad) = 0;
    /// central_decisions() of the sums of a flag_sums() pass over @p g.
    virtual void central_decisions(const BlockGrid& g,
                                   const BlocksN& cnt,
                                   const BlocksD& s1,
                                   const BlocksD& s2,
                                   double nsigma,
                                   double min_good,
                                   BlocksU8& bad) = 0;

    // --- Red-noise whitening (PreprocessOptions::red_noise) ---

    /// Median of `|x[i+1] - x[i]|` over the pairs of valid samples whose
    /// first sample lies in each block; `usable` where more than 8 pairs.
    virtual void diff_block_medians(const BlockGrid& grid,
                                    BlocksF& med,
                                    BlocksU8& usable) = 0;
    /// Masks the samples with `|z - m| > clip`, m the median of all `z` of
    /// their block of @p g (masked samples included).
    virtual void local_clip(const BlockGrid& g, float clip) = 0;
    /// octave_variances() (rednoise.hpp) of the valid `z`.
    [[nodiscard]] virtual OctaveStats octaves(double max_scale) = 0;
    /// lowpass_input() of the valid `z` on blocks of @p block samples, into
    /// @p zb (n / block entries).
    virtual void lowpass_input(SizeType block, BlocksD& zb) = 0;
    /// lowpass_remove() (rednoise.hpp) of @p zb as the scan @p sc
    /// (lowpass_scan.hpp), into @p lb.
    virtual void
    lowpass_remove(const LowpassScan& sc, const BlocksD& zb, BlocksD& lb) = 0;
    /**
     * @brief Subtracts the block-rate low-pass @p lb (block centres of the
     * full blocks of @p block samples, end values beyond) from `z`, and sets
     * `x = sqrt(var) * z` with @p var interpolated on @p grid: the
     * whitened residual in input units, about a zero baseline. A null
     * @p var stands for ones, a null @p lb for zero (then `x = sqrt(var) z`).
     */
    virtual void subtract_lowpass(const BlockGrid& grid,
                                  const BlocksF* var,
                                  SizeType block,
                                  const BlocksD* lb) = 0;

    /// Saves a copy of the raw input (if not already saved) and adds
    /// `q * keyed_dither(key, i)` to `x` for every sample i (one fused
    /// rounding, the same bits on every backend).
    virtual void apply_dither(float q, std::uint64_t key) = 0;
    /// Restores `x` to the exact raw input saved before apply_dither().
    /// Releases any backend backup when @p release_backup is true.
    virtual void restore_raw(bool release_backup) = 0;
    /// The input series in host memory, as given (before any pass).
    [[nodiscard]] virtual std::span<const float> host_input() const = 0;

    /// Number of samples of the series.
    [[nodiscard]] virtual SizeType nsamps() const = 0;
    /// Longest run of zero-weight samples of ts_v, after output().
    [[nodiscard]] virtual SizeType longest_zero_run() = 0;
};

/**
 * @brief The block-level steps of RobustStages on HostBlocks, by the host
 * functions of the same names: the CPU backend's, and the reference the
 * GPU kernels match bit for bit.
 */
class HostBlockSteps : public RobustStages {
public:
    BlockPtr<float> blocks_f(SizeType n) override;
    BlockPtr<std::uint8_t> blocks_u8(SizeType n) override;
    BlockPtr<double> blocks_d(SizeType n) override;
    BlockPtr<SizeType> blocks_n(SizeType n) override;
    std::vector<float> to_host(const BlocksF& a) override;
    std::vector<std::uint8_t> to_host(const BlocksU8& a) override;
    std::vector<double> to_host(const BlocksD& a) override;
    std::vector<SizeType> to_host(const BlocksN& a) override;
    void from_host(std::span<const float> h, BlocksF& a) override;
    void from_host(std::span<const std::uint8_t> h, BlocksU8& a) override;
    void from_host(std::span<const double> h, BlocksD& a) override;
    void from_host(std::span<const SizeType> h, BlocksN& a) override;

    void fill_holes(BlocksF& v, const BlocksU8& have) override;
    void set_all(BlocksU8& u, std::uint8_t value) override;
    void
    reflected_running_mean(const BlocksF& v, SizeType k, BlocksF& out) override;
    void masked_running_mean(const BlocksF& v,
                             const BlocksU8& usable,
                             SizeType k,
                             BlocksF& out) override;
    std::optional<double> median_where(const BlocksF& v,
                                       const BlocksU8* usable) override;
    void white_level(BlocksF& med, BlocksU8& usable) override;
    void floor_values(BlocksF& v, float floor, bool square) override;
    void multiply(BlocksF& v, const BlocksF& w) override;
    void undither_variance(BlocksF& var, double q2) override;
    std::optional<double> norm_median(const BlocksF& mu,
                                      const BlocksF& var,
                                      const BlocksF& good,
                                      bool mult) override;
    float min_value(const BlocksF& v) override;
    void flag_decisions(const BlockGrid& g,
                        const BlocksN& cnt,
                        const BlocksD& s1,
                        const BlocksD& s2,
                        double nsigma,
                        double min_good,
                        BlocksU8& bad) override;
    void central_decisions(const BlockGrid& g,
                           const BlocksN& cnt,
                           const BlocksD& s1,
                           const BlocksD& s2,
                           double nsigma,
                           double min_good,
                           BlocksU8& bad) override;
};

// --- Red-noise per-block passes on host memory, the CPU backend's steps of
// the RobustStages members of the same names. Each call reads and writes one
// block only (`scratch` holds a block), so the CPU runs the blocks in
// parallel with the same bits for every thread count.

/// diff_block_medians() for block @p b of @p grid.
void diff_block_median(std::span<const float> x,
                       std::span<const std::uint8_t> mask,
                       const BlockGrid& grid,
                       SizeType b,
                       float* scratch,
                       std::span<float> med,
                       std::span<std::uint8_t> usable);
/// local_clip() for block @p b of @p g.
void local_clip_block(std::span<const float> z,
                      std::span<std::uint8_t> mask,
                      const BlockGrid& g,
                      SizeType b,
                      float clip,
                      float* scratch);
/// subtract_lowpass() for block @p b of @p grid.
void subtract_lowpass_block(std::span<float> x,
                            std::span<float> z,
                            const BlockGrid& grid,
                            std::span<const float> var,
                            SizeType block,
                            std::span<const double> lb,
                            SizeType b,
                            float* scratch);

/**
 * @brief Step of the value lattice of @p x, or 0 for continuous data.
 *
 * On up to 2^20 evenly spread adjacent differences: q0 is the 1 % quantile
 * of the nonzero |differences|; the step is the first of q0 / k, k = 1..4,
 * that holds at least 99 % of the differences within 1e-3 q of a multiple.
 * The series counts as quantised when that step exists, is at least 64
 * float ulps of max |x| (a dither of one step survives float rounding),
 * and the noise is below 64 steps (sigma from the grouped median of
 * |difference|).
 */
[[nodiscard]] double detect_quantisation(std::span<const float> x);

/// The robust method over the series held by @p stages.
PreprocessReport
run_robust(RobustStages& stages, double tsamp, const PreprocessOptions& o);

} // namespace loki::io::detail

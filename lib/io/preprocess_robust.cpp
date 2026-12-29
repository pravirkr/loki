#include "lib/io/preprocess_robust.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/spdlog.h>

#include "loki/common/types.hpp"

#include "lib/detail/keyed_rng.hpp"
#include "lib/detail/math.hpp"
#include "lib/detail/utils.hpp"
#include "lib/utils/fft_impl.hpp"

namespace loki::io::detail {

namespace {

/// Block-level baseline and variance for the current mask.
struct BlockStats {
    BlockPtr<float> mu;
    BlockPtr<float> var;
    BlockPtr<float> good;
    double median_var{0.0};
};

BlockStats compute_stats(RobustStages& s,
                         const BlockGrid& grid,
                         SizeType k_mu,
                         SizeType k_var,
                         double min_good) {
    const SizeType nb = grid.nblocks;
    BlockStats st;
    st.good     = s.blocks_f(nb);
    auto med    = s.blocks_f(nb);
    auto usable = s.blocks_u8(nb);
    s.block_medians(grid, min_good, *med, *usable, *st.good);
    auto rm = s.blocks_f(nb);
    s.running_median(*med, *usable, k_mu, *rm);
    // Median then mean: the mean removes the staircase a running median
    // leaves on a trend with superposed wander.
    st.mu = s.blocks_f(nb);
    s.reflected_running_mean(*rm, blocks_per_window(k_mu, 2), *st.mu);

    auto var = s.blocks_f(nb);
    s.block_variances(grid, *st.mu, min_good, *var, *usable);
    const auto mv = s.median_where(*var, usable.get());
    if (!mv) {
        throw std::invalid_argument(
            "preprocess: no block has a usable variance (constant or fully "
            "masked series)");
    }
    st.median_var = *mv;
    st.var        = s.blocks_f(nb);
    s.masked_running_mean(*var, *usable, k_var, *st.var);
    s.floor_values(*st.var, static_cast<float>(kRelVarFloor * st.median_var),
                   false);
    return st;
}

/// Multi-scale bad-block mask from the whitened residuals (see
/// flag_bad_blocks() in preprocess_kernels.hpp).
void flag_bad_blocks(RobustStages& s,
                     SizeType n,
                     std::span<const SizeType> scales,
                     double nsigma,
                     double min_good,
                     double clip) {
    s.reset_mask();
    const auto cl = clip > 0.0 ? static_cast<float>(clip) : 0.0F;
    for (const SizeType scale : scales) {
        const BlockGrid g(n, scale);
        const SizeType nb = g.nblocks;
        auto cnt          = s.blocks_n(nb);
        auto s1           = s.blocks_d(nb);
        auto s2           = s.blocks_d(nb);
        auto bad          = s.blocks_u8(nb);
        s.flag_sums(g, cl, *cnt, *s1, *s2);
        s.flag_decisions(g, *cnt, *s1, *s2, nsigma, min_good, *bad);
        s.mask_blocks(g, *bad);
    }
}

// --- Red-noise whitening (PreprocessOptions::red_noise) ------------------

/// Baseline of the valid samples: running median of block medians, then a
/// running mean (as compute_stats()).
BlockPtr<float> baseline(RobustStages& s,
                         const BlockGrid& grid,
                         SizeType k_mu,
                         double min_good) {
    const SizeType nb = grid.nblocks;
    auto med          = s.blocks_f(nb);
    auto good         = s.blocks_f(nb);
    auto usable       = s.blocks_u8(nb);
    s.block_medians(grid, min_good, *med, *usable, *good);
    // Gaps (masked blocks) are filled linearly before the running median, so
    // a window never drops entries: under steep wander a median over a
    // window with holes jumps as blocks enter and leave it.
    s.fill_holes(*med, *usable);
    s.set_all(*usable, 1U);
    auto rm = s.blocks_f(nb);
    s.running_median(*med, *usable, k_mu, *rm);
    auto mu = s.blocks_f(nb);
    s.reflected_running_mean(*rm, blocks_per_window(k_mu, 2), *mu);
    return mu;
}

/// White-level variance per block from first differences (Gaussian
/// MAD of the differences / sqrt 2), running median over @p k blocks. Slow
/// wander barely moves it, unlike the block MAD of the residual.
BlockPtr<float>
diff_variance(RobustStages& s, const BlockGrid& grid, SizeType k) {
    const SizeType nb = grid.nblocks;
    auto med          = s.blocks_f(nb);
    auto usable       = s.blocks_u8(nb);
    s.diff_block_medians(grid, *med, *usable);
    s.white_level(*med, *usable);
    const auto m = s.median_where(*med, usable.get());
    if (!m) {
        throw std::invalid_argument(
            "preprocess: no block has a usable white level (constant or "
            "fully masked series)");
    }
    const auto floor_sd = static_cast<float>(std::sqrt(kRelVarFloor) * *m);
    s.fill_holes(*med, *usable);
    s.set_all(*usable, 1U);
    auto sd = s.blocks_f(nb);
    s.running_median(*med, *usable, k, *sd);
    s.floor_values(*sd, floor_sd, true);
    return sd;
}

/// First pass, blind to slow wander, on z: a fresh mask; clip on z minus
/// its 16 ms block median; bad blocks at 16, 65 and 260 ms from the central
/// second moment.
void first_pass_flags(RobustStages& s, SizeType n, double tsamp) {
    constexpr double kClip    = 6.0;
    constexpr double kSigma   = 6.0;
    constexpr double kMinFrac = 0.3;
    s.reset_mask();
    const auto l0 = std::max<SizeType>(
        static_cast<SizeType>(std::llround(0.016 / tsamp)), kMinFlagBlock);
    s.local_clip(BlockGrid(n, l0), static_cast<float>(kClip));
    for (const double sc : {0.016, 0.065, 0.26}) {
        const auto len = static_cast<SizeType>(std::llround(sc / tsamp));
        if (len < kMinFlagBlock || n / len < kMinFlagBlocks) {
            continue;
        }
        const BlockGrid g(n, len);
        const SizeType nb = g.nblocks;
        auto cnt          = s.blocks_n(nb);
        auto s1           = s.blocks_d(nb);
        auto s2           = s.blocks_d(nb);
        auto bad          = s.blocks_u8(nb);
        s.flag_sums(g, 0.0F, *cnt, *s1, *s2);
        s.central_decisions(g, *cnt, *s1, *s2, kSigma, kMinFrac, *bad);
        s.mask_blocks(g, *bad);
    }
}

using RedNoiseStatus = PreprocessReport::RedNoise::Status;

struct RedNoiseOutcome {
    PreprocessReport::RedNoise report;
    ShapeMetrics shape{};
    double pred_std{1.0};
    const char* gate_detail{nullptr};
    BlockPtr<double> lb; ///< kept when q > 0 so output uses undithered raw
};

OctaveStats slice_octaves(const OctaveStats& src, SizeType count) {
    OctaveStats dst;
    const auto n = static_cast<std::ptrdiff_t>(count);
    dst.scale.assign(src.scale.begin(), src.scale.begin() + n);
    dst.var.assign(src.var.begin(), src.var.begin() + n);
    dst.count.assign(src.count.begin(), src.count.begin() + n);
    return dst;
}

/// The whitening stages: first pass, frozen mu and first-difference sigma,
/// gated power-law fit and the low-pass. On return
/// `z` holds the (possibly whitened) standardised residual; when whitened,
/// `x` holds it in input units (sigma_d z_w).
RedNoiseOutcome red_noise_whiten(RobustStages& s,
                                 double tsamp,
                                 const PreprocessOptions& o,
                                 const BlockGrid& grid,
                                 SizeType k_mu,
                                 SizeType w_mu,
                                 double q,
                                 BlockPtr<float>& mu,
                                 BlockPtr<float>& var_d) {
    const SizeType n      = s.nsamps();
    const double min_good = o.min_good_fraction;
    constexpr int kRounds = 2;
    s.reset_mask();
    for (int r = 0; r < kRounds; ++r) {
        mu    = baseline(s, grid, k_mu, min_good);
        var_d = diff_variance(s, grid, k_mu);
        s.whiten(grid, *mu, *var_d);
        first_pass_flags(s, n, tsamp);
    }
    mu    = baseline(s, grid, k_mu, min_good);
    var_d = diff_variance(s, grid, k_mu);
    s.whiten(grid, *mu, *var_d);

    RedNoiseOutcome out;
    auto& rn                   = out.report;
    rn.n_first_pass            = n - s.count_valid();
    const double window        = static_cast<double>(w_mu) * tsamp;
    rn.f_hp                    = 3.0 / window;
    rn.dec_block               = decimation_block(tsamp);
    const double max_scale     = window / 8.0 / tsamp;
    const double max_scale_ext = window / 4.0 / tsamp;
    auto oc_ext                = s.octaves(max_scale_ext);
    const SizeType B           = rn.dec_block;
    const SizeType nbk         = B > 0 ? n / B : 0;
    if (B == 0 || nbk < 3 || !normalise_octaves(oc_ext)) {
        rn.status = RedNoiseStatus::kInsufficientData;
        return out;
    }
    SizeType k_fit = 0;
    while (k_fit < oc_ext.scale.size() && oc_ext.scale[k_fit] <= max_scale) {
        ++k_fit;
    }
    if (k_fit < 4) {
        rn.status = RedNoiseStatus::kInsufficientData;
        return out;
    }
    const OctaveStats oc_fit = slice_octaves(oc_ext, k_fit);
    const OctaveStats oc_shape =
        slice_octaves(oc_ext, std::min(oc_ext.var.size(), k_fit + 1));
    rn.octave_scale = oc_fit.scale;
    rn.octave_var   = oc_fit.var;
    rn.octave_count = oc_fit.count;
    rn.gate_stat    = gate_statistic(oc_fit);
    if (o.red_noise_model) {
        rn.model = *o.red_noise_model;
        if (!utils::is_finite(rn.model.f_knee) ||
            !utils::is_finite(rn.model.alpha)) {
            rn.status = RedNoiseStatus::kInsufficientData;
            return out;
        }
        if (!alpha_in_guard(rn.model.alpha)) {
            rn.status = RedNoiseStatus::kBoundGuard;
            return out;
        }
    } else {
        const auto thr =
            o.red_noise_gate_threshold
                ? o.red_noise_gate_threshold
                : gate_table_threshold(n, octave_count(n, max_scale));
        if (!thr) {
            rn.status = RedNoiseStatus::kGateUnavailable;
            return out;
        }
        if (!o.red_noise_gate_threshold) {
            rn.gate_table_version = std::string(kGateTableVersion);
        }
        rn.gate_threshold = *thr;
        if (!utils::is_finite(rn.gate_stat) || rn.gate_stat <= *thr) {
            rn.status = RedNoiseStatus::kGateClosed;
            return out;
        }
        rn.model = fit_power_law(oc_fit, tsamp);
        if (!utils::is_finite(rn.model.f_knee) ||
            !utils::is_finite(rn.model.alpha)) {
            rn.status = RedNoiseStatus::kInsufficientData;
            return out;
        }
        if (!alpha_in_guard(rn.model.alpha)) {
            rn.status = RedNoiseStatus::kBoundGuard;
            return out;
        }
        out.shape = gate_shape_metrics(oc_shape);
        out.pred_std =
            predicted_boxcar_null_std(rn.model, rn.f_hp, 0.5 / tsamp);
        if (!gate_shape_passes(out.shape)) {
            rn.status       = RedNoiseStatus::kGateClosed;
            out.gate_detail = "shape";
            return out;
        }
        if (!gate_benefit_passes(out.pred_std)) {
            rn.status       = RedNoiseStatus::kGateClosed;
            out.gate_detail = "benefit";
            return out;
        }
    }
    const double dtd  = static_cast<double>(B) * tsamp;
    const auto design = design_lowpass(dtd, rn.model, rn.f_hp);
    rn.design_error   = design.error;
    if (!design.ok) {
        rn.status = RedNoiseStatus::kDesignFailed;
        return out;
    }
    // Block means of the valid z on full blocks of B, anchored fill.
    // On quantised input (q > 0), compute the low-pass on the exact undithered
    // series so no low-pass filtered dither leaks into the whitened output.
    if (q > 0.0) {
        s.restore_raw(false);
        s.whiten(grid, *mu, *var_d);
    }
    auto zb = s.blocks_d(nbk);
    s.lowpass_input(B, *zb);
    auto lb = s.blocks_d(nbk);
    s.lowpass_remove(make_lowpass_scan(nbk, dtd, rn.f_hp, design), *zb, *lb);
    s.subtract_lowpass(grid, var_d.get(), B, lb.get());
    if (q > 0.0) {
        out.lb = std::move(lb);
    }
    rn.status = RedNoiseStatus::kWhitened;
    return out;
}

/// Key of the statistics dither of quantised input.
constexpr std::uint64_t kDitherKey = 0x5157a7e0d17e5eedULL;

/// Removes the rounding variance q^2 / 12 of the statistics dither from
/// the block variances (never below a quarter of a block's value).
void undither_stats(RobustStages& s, double q, BlockStats& st) {
    const double q2 = q * q / 12.0;
    s.undither_variance(*st.var, q2);
    st.median_var = std::max(st.median_var - q2, 0.25 * st.median_var);
}

/// Input-derived noise seed on the host, matching the backends' chunked
/// FNV-1a hash so CPU and CUDA share identical kNoise fills on z_w.
std::uint64_t host_data_seed(std::span<const float> x) {
    constexpr SizeType kChunk = kZapSeedChunk;
    const SizeType n          = x.size();
    const SizeType nchunks    = (n + kChunk - 1) / kChunk;
    std::vector<std::uint64_t> h(nchunks);
    for (SizeType c = 0; c < nchunks; ++c) {
        std::uint64_t v    = 0xcbf29ce484222325ULL;
        const SizeType end = std::min(n, (c + 1) * kChunk);
        for (SizeType i = c * kChunk; i < end; ++i) {
            v = (v ^ std::bit_cast<std::uint32_t>(x[i])) * 0x100000001b3ULL;
        }
        h[c] = v;
    }
    return combine_chunk_hashes(n, h);
}

/// Normalisation c = 1 / sqrt(median information) of the output pass.
double output_norm(RobustStages& s, const BlockStats& st, bool mult) {
    const auto m = s.norm_median(*st.mu, *st.var, *st.good, mult);
    if (!m) {
        throw std::invalid_argument("preprocess: every sample is masked");
    }
    return 1.0 / std::sqrt(*m);
}

/// The report's block arrays (host copies of the backend's).
/// @return The block variances on the host.
std::vector<float> report_blocks(RobustStages& s,
                                 const BlockStats& st,
                                 const BlocksF& mu,
                                 PreprocessReport& rep) {
    rep.block_mu = s.to_host(mu);
    auto vh      = s.to_host(*st.var);
    rep.block_sigma.resize(vh.size());
    std::ranges::transform(vh, rep.block_sigma.begin(),
                           [](float v) { return std::sqrt(v); });
    rep.block_good_fraction = s.to_host(*st.good);
    return vh;
}

/// The robust method with red-noise whitening: the stages above, then the
/// bad blocks and clip on the whitened residual, its sigma with mu frozen
/// and the output.
PreprocessReport run_robust_red_noise(RobustStages& s,
                                      double tsamp,
                                      const PreprocessOptions& o,
                                      const BlockGrid& grid,
                                      SizeType k_mu,
                                      SizeType k_var,
                                      SizeType w_mu,
                                      SizeType w_var,
                                      std::span<const SizeType> scales,
                                      double q,
                                      std::optional<std::uint64_t> zap_seed) {
    const SizeType n = s.nsamps();
    BlockPtr<float> mu;
    BlockPtr<float> var_d;
    auto outcome =
        red_noise_whiten(s, tsamp, o, grid, k_mu, w_mu, q, mu, var_d);
    auto zero_mu        = s.blocks_f(grid.nblocks);
    const bool want_zap = o.zap_periodic || !o.birdies.empty();
    SizeType n_zapped   = 0;
    if (want_zap) {
        if (q > 0.0 && !outcome.lb) {
            // Unwhitened quantised series: restore exact raw before zapping so
            // no (Z - I)d dither component enters the spectrum.
            s.restore_raw(false);
            s.whiten(grid, *mu, *var_d);
        }
        auto ones = s.blocks_f(grid.nblocks);
        s.floor_values(*ones, 1.0F, false);
        // Spectral zap directly on z_w (with the first-pass mask still active
        // for gap-aware alternating projection) while keeping mu frozen.
        s.subtract_lowpass(grid, nullptr, 1, nullptr);
        PreprocessOptions o_zap = o;
        if (!o_zap.zap_seed && zap_seed) {
            o_zap.zap_seed = zap_seed;
        }
        n_zapped = s.zap(grid, *zero_mu, *ones, tsamp, o_zap);
        // s.zap() zeros z at masked/outlier samples and leaves the zapped (or
        // original) z_w in x; copy x -> z before the bad-block flags and the
        // residual sigma.
        s.whiten(grid, *zero_mu, *ones);
    }
    const bool dither_p8_p9 = q > 0.0 && n_zapped == 0;
    if (dither_p8_p9 && (outcome.lb != nullptr || want_zap)) {
        // Re-apply dither to raw for unbiased bad-block flags and residual
        // variance on the quantised series, subtracting the exact undithered
        // lb.
        s.restore_raw(false);
        s.apply_dither(static_cast<float>(q), kDitherKey);
        s.whiten(grid, *mu, *var_d);
        if (outcome.lb != nullptr) {
            s.subtract_lowpass(grid, var_d.get(), outcome.report.dec_block,
                               outcome.lb.get());
        }
    }
    if (scales.empty()) {
        s.reset_mask();
    } else {
        flag_bad_blocks(s, n, scales, o.block_sigma, o.min_good_fraction,
                        o.clip_sigma);
    }
    // Sigma of z_w (x = z_w); its own baseline only serves the spread. The
    // output variance is sigma_d^2 sigma_w^2 about a zero baseline (mu stays
    // frozen) on x = sigma_d z_w.
    s.subtract_lowpass(grid, nullptr, 1, nullptr);
    BlockStats st = compute_stats(s, grid, k_mu, k_var, o.min_good_fraction);
    s.multiply(*st.var, *var_d);
    if (dither_p8_p9) {
        undither_stats(s, q, st);
        // Rebuild x from the exact undithered input and exact undithered lb
        // before output() so zero dither leaks into ts_e.
        s.restore_raw(true);
        s.whiten(grid, *mu, *var_d);
        s.subtract_lowpass(grid, var_d.get(),
                           outcome.lb != nullptr ? outcome.report.dec_block
                                                 : SizeType{1},
                           outcome.lb.get());
    } else {
        s.subtract_lowpass(grid, var_d.get(), 1, nullptr);
    }

    PreprocessReport rep;
    rep.quantisation_step = q;
    rep.method            = PreprocessMethod::kRobust;
    rep.nsamps            = n;
    rep.baseline_window   = w_mu;
    rep.variance_window   = w_var;
    rep.block_size        = grid.block;
    rep.n_zapped          = n_zapped;
    const double c        = output_norm(s, st, false);
    const auto clip2      = static_cast<float>(o.clip_sigma * o.clip_sigma);
    const auto [n_clip, n_mask] =
        s.output(grid, *zero_mu, *st.var, static_cast<float>(c), clip2, false);
    rep.n_clipped = n_clip;
    rep.n_masked  = n_mask;
    if (rep.n_masked + rep.n_clipped == n) {
        throw std::invalid_argument("preprocess: every sample is masked");
    }
    if (rep.n_zapped > 0) {
        rep.zap_bands = s.zap_check(tsamp, o);
    }
    rep.longest_masked_run = s.longest_zero_run();
    rep.norm               = c;
    const auto var_host    = report_blocks(s, st, *mu, rep);
    rep.global_scale = std::sqrt(median_of({var_host.begin(), var_host.end()}));
    rep.red_noise    = std::move(outcome.report);
    {
        static constexpr std::array<const char*, 6> kNames{
            "whitened",         "gate closed",       "bound guard",
            "gate unavailable", "insufficient data", "design failed"};
        const auto& r = *rep.red_noise;
        const std::string_view table =
            r.gate_table_version.empty()
                ? std::string_view{"-"}
                : std::string_view{r.gate_table_version};
        if (outcome.gate_detail != nullptr) {
            spdlog::info(
                "preprocess: red_noise {} [{}] (gate {:.2f} / {:.2f} [{}], "
                "f_knee {:.3g} Hz, alpha {:.2f}, z_drop {:.2f}, z_slope "
                "{:.2f}, pred_std {:.2f})",
                kNames.at(static_cast<SizeType>(r.status)), outcome.gate_detail,
                r.gate_stat, r.gate_threshold, table, r.model.f_knee,
                r.model.alpha, outcome.shape.z_drop, outcome.shape.z_slope,
                outcome.pred_std);
        } else {
            spdlog::info(
                "preprocess: red_noise {} (gate {:.2f} / {:.2f} [{}], f_knee "
                "{:.3g} Hz, alpha {:.2f}, design error {:.2g})",
                kNames.at(static_cast<SizeType>(r.status)), r.gate_stat,
                r.gate_threshold, table, r.model.f_knee, r.model.alpha,
                r.design_error);
        }
    }
    return rep;
}

} // namespace

double portable_cbrt_host(double x) noexcept { return portable_cbrt(x); }

// --- Block-level steps on host memory -----------------------------------

void white_level(std::span<float> med, std::span<std::uint8_t> usable) {
    constexpr double kScale = kMadScale / std::numbers::sqrt2;
    for (SizeType b = 0; b < med.size(); ++b) {
        med[b] = static_cast<float>(static_cast<double>(med[b]) * kScale);
        if (usable[b] == 0U || med[b] <= 0.0F) {
            usable[b] = 0U;
        }
    }
}

void floor_values(std::span<float> v, float floor, bool square) {
    for (auto& a : v) {
        a = std::max(a, floor);
        if (square) {
            a = a * a;
        }
    }
}

void undither_variance(std::span<float> var, double q2) {
    for (auto& v : var) {
        const auto vd = static_cast<double>(v);
        v             = static_cast<float>(std::max(vd - q2, 0.25 * vd));
    }
}

std::optional<double> median_where(std::span<const float> v,
                                   std::span<const std::uint8_t> usable) {
    std::vector<double> used;
    used.reserve(v.size());
    for (SizeType b = 0; b < v.size(); ++b) {
        if (usable.empty() || usable[b] != 0U) {
            used.push_back(v[b]);
        }
    }
    if (used.empty()) {
        return std::nullopt;
    }
    return median_of(std::move(used));
}

std::optional<double> norm_median(std::span<const float> mu,
                                  std::span<const float> var,
                                  std::span<const float> good,
                                  bool mult) {
    std::vector<double> info;
    info.reserve(var.size());
    for (SizeType b = 0; b < var.size(); ++b) {
        if (good[b] > 0.0F) {
            const double g = mult ? mu[b] : 1.0;
            info.push_back(g * g / var[b]);
        }
    }
    if (info.empty()) {
        return std::nullopt;
    }
    return median_of(std::move(info));
}

void central_decisions(const BlockGrid& g,
                       std::span<const SizeType> cnt,
                       std::span<const double> s1,
                       std::span<const double> s2,
                       double nsigma,
                       double min_good,
                       std::span<std::uint8_t> bad) {
    const SizeType nb = g.nblocks;
    std::vector<double> st(nb, 0.0);
    std::vector<std::uint8_t> good(nb, 0U);
    std::vector<double> v;
    v.reserve(nb);
    constexpr double kTwoNinths = 2.0 / 9.0;
    for (SizeType b = 0; b < nb; ++b) {
        const auto len  = static_cast<double>(g.end(b) - g.begin(b));
        const auto c    = static_cast<double>(cnt[b]);
        good[b]         = c >= min_good * len && cnt[b] > 0 ? 1U : 0U;
        const double c1 = std::max(c, 2.0);
        const double m2 =
            std::max(s2[b] - (s1[b] * s1[b] / c1), 0.0) / (c1 - 1.0);
        const double wh = kTwoNinths / c1;
        st[b]           = (portable_cbrt(m2) - (1.0 - wh)) / std::sqrt(wh);
        if (good[b] != 0U) {
            v.push_back(st[b]);
        }
    }
    if (v.empty()) {
        std::ranges::fill(bad, std::uint8_t{1});
        return;
    }
    const double med    = median_of(v);
    const double spread = std::max(robust_spread(v, med), 1.0);
    for (SizeType b = 0; b < nb; ++b) {
        bad[b] =
            good[b] == 0U || std::abs(st[b] - med) > nsigma * spread ? 1U : 0U;
    }
}

void lowpass_input(std::span<const SizeType> cnt,
                   std::span<const double> s1,
                   SizeType block,
                   std::span<double> zb) {
    const SizeType nbk  = zb.size();
    const SizeType need = std::max<SizeType>(block / 2, 1);
    std::vector<std::uint8_t> have(nbk);
    for (SizeType b = 0; b < nbk; ++b) {
        zb[b]   = s1[b] / static_cast<double>(std::max<SizeType>(cnt[b], 1));
        have[b] = cnt[b] >= need ? 1U : 0U;
    }
    anchored_fill(zb, have);
}

// --- HostBlockSteps -------------------------------------------------------

BlockPtr<float> HostBlockSteps::blocks_f(SizeType n) {
    return std::make_unique<HostBlocks<float>>(n);
}
BlockPtr<std::uint8_t> HostBlockSteps::blocks_u8(SizeType n) {
    return std::make_unique<HostBlocks<std::uint8_t>>(n);
}
BlockPtr<double> HostBlockSteps::blocks_d(SizeType n) {
    return std::make_unique<HostBlocks<double>>(n);
}
BlockPtr<SizeType> HostBlockSteps::blocks_n(SizeType n) {
    return std::make_unique<HostBlocks<SizeType>>(n);
}
std::vector<float> HostBlockSteps::to_host(const BlocksF& a) {
    return host_values(a);
}
std::vector<std::uint8_t> HostBlockSteps::to_host(const BlocksU8& a) {
    return host_values(a);
}
std::vector<double> HostBlockSteps::to_host(const BlocksD& a) {
    return host_values(a);
}
std::vector<SizeType> HostBlockSteps::to_host(const BlocksN& a) {
    return host_values(a);
}
void HostBlockSteps::from_host(std::span<const float> h, BlocksF& a) {
    host_values(a).assign(h.begin(), h.end());
}
void HostBlockSteps::from_host(std::span<const std::uint8_t> h, BlocksU8& a) {
    host_values(a).assign(h.begin(), h.end());
}
void HostBlockSteps::from_host(std::span<const double> h, BlocksD& a) {
    host_values(a).assign(h.begin(), h.end());
}
void HostBlockSteps::from_host(std::span<const SizeType> h, BlocksN& a) {
    host_values(a).assign(h.begin(), h.end());
}

void HostBlockSteps::fill_holes(BlocksF& v, const BlocksU8& have) {
    detail::fill_holes(host_values(v), host_values(have));
}
void HostBlockSteps::set_all(BlocksU8& u, std::uint8_t value) {
    std::ranges::fill(host_values(u), value);
}
void HostBlockSteps::reflected_running_mean(const BlocksF& v,
                                            SizeType k,
                                            BlocksF& out) {
    host_values(out) = detail::reflected_running_mean(host_values(v), k);
}
void HostBlockSteps::masked_running_mean(const BlocksF& v,
                                         const BlocksU8& usable,
                                         SizeType k,
                                         BlocksF& out) {
    host_values(out) =
        detail::masked_running_mean(host_values(v), host_values(usable), k);
}
std::optional<double> HostBlockSteps::median_where(const BlocksF& v,
                                                   const BlocksU8* usable) {
    return detail::median_where(
        host_values(v),
        usable != nullptr ? std::span<const std::uint8_t>(host_values(*usable))
                          : std::span<const std::uint8_t>{});
}
void HostBlockSteps::white_level(BlocksF& med, BlocksU8& usable) {
    detail::white_level(host_values(med), host_values(usable));
}
void HostBlockSteps::floor_values(BlocksF& v, float floor, bool square) {
    detail::floor_values(host_values(v), floor, square);
}
void HostBlockSteps::multiply(BlocksF& v, const BlocksF& w) {
    auto& a       = host_values(v);
    const auto& b = host_values(w);
    for (SizeType i = 0; i < a.size(); ++i) {
        a[i] *= b[i];
    }
}
void HostBlockSteps::undither_variance(BlocksF& var, double q2) {
    detail::undither_variance(host_values(var), q2);
}
std::optional<double> HostBlockSteps::norm_median(const BlocksF& mu,
                                                  const BlocksF& var,
                                                  const BlocksF& good,
                                                  bool mult) {
    return detail::norm_median(host_values(mu), host_values(var),
                               host_values(good), mult);
}
float HostBlockSteps::min_value(const BlocksF& v) {
    return *std::ranges::min_element(host_values(v));
}
void HostBlockSteps::flag_decisions(const BlockGrid& g,
                                    const BlocksN& cnt,
                                    const BlocksD& s1,
                                    const BlocksD& s2,
                                    double nsigma,
                                    double min_good,
                                    BlocksU8& bad) {
    detail::flag_decisions(g, host_values(cnt), host_values(s1),
                           host_values(s2), nsigma, min_good, host_values(bad));
}
void HostBlockSteps::central_decisions(const BlockGrid& g,
                                       const BlocksN& cnt,
                                       const BlocksD& s1,
                                       const BlocksD& s2,
                                       double nsigma,
                                       double min_good,
                                       BlocksU8& bad) {
    detail::central_decisions(g, host_values(cnt), host_values(s1),
                              host_values(s2), nsigma, min_good,
                              host_values(bad));
}

BlockGrid::BlockGrid(SizeType n_samples, SizeType block_size)
    : n(n_samples),
      block(std::max<SizeType>(block_size, 1)),
      nblocks((n_samples + block - 1) / block) {}

SizeType window_in_samples(double window_sec, double tsamp, SizeType n) {
    const double bins = window_sec / tsamp;
    if (bins >= static_cast<double>(n)) {
        return n;
    }
    return bins >= 1.0 ? static_cast<SizeType>(std::llround(bins)) : 1;
}

SizeType blocks_per_window(SizeType window, SizeType block) {
    auto k = static_cast<SizeType>(
        std::llround(static_cast<double>(window) / static_cast<double>(block)));
    k = std::max<SizeType>(k, 1);
    return k % 2 == 0 ? k + 1 : k;
}

SizeType min_valid(double min_good, SizeType len, SizeType block) {
    const auto need =
        static_cast<SizeType>(std::ceil(min_good * static_cast<double>(len)));
    return std::max(need, std::min<SizeType>(block, 3));
}

double median_of(std::vector<double> v) {
    return v.empty() ? 0.0 : median_inplace(v.data(), v.size());
}

double robust_spread(const std::vector<double>& v, double med) {
    std::vector<double> dev(v.size());
    std::ranges::transform(v, dev.begin(),
                           [med](double a) { return std::abs(a - med); });
    return kMadScale * median_of(std::move(dev));
}

void fill_holes(std::span<float> v, std::span<const std::uint8_t> have) {
    const SizeType n = v.size();
    SizeType prev    = n; // last index with a value, n = none yet
    for (SizeType i = 0; i < n; ++i) {
        if (have[i] == 0U) {
            continue;
        }
        if (prev == n) {
            std::fill(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(i),
                      v[i]);
        } else if (i > prev + 1) {
            const double a     = v[prev];
            const double d     = static_cast<double>(v[i]) - a;
            const double slope = d * (1.0 / static_cast<double>(i - prev));
            for (SizeType j = prev + 1; j < i; ++j) {
                v[j] = static_cast<float>(
                    std::fma(static_cast<double>(j - prev), slope, a));
            }
        }
        prev = i;
    }
    if (prev == n) {
        throw std::invalid_argument("preprocess: no usable block statistics");
    }
    std::fill(v.begin() + static_cast<std::ptrdiff_t>(prev) + 1, v.end(),
              v[prev]);
}

std::vector<float> masked_running_mean(std::span<const float> v,
                                       std::span<const std::uint8_t> usable,
                                       SizeType k) {
    const SizeType n    = v.size();
    const SizeType half = k / 2;
    std::vector<double> sum(n + 1, 0.0);
    std::vector<SizeType> cnt(n + 1, 0);
    for (SizeType i = 0; i < n; ++i) {
        const bool ok = usable[i] != 0U;
        sum[i + 1]    = sum[i] + (ok ? static_cast<double>(v[i]) : 0.0);
        cnt[i + 1]    = cnt[i] + (ok ? 1 : 0);
    }
    std::vector<float> out(n, 0.0F);
    std::vector<std::uint8_t> have(n, 0U);
    for (SizeType i = 0; i < n; ++i) {
        const SizeType lo = i >= half ? i - half : 0;
        const SizeType hi = std::min(n, i + half + 1);
        const SizeType c  = cnt[hi] - cnt[lo];
        if (c > 0) {
            have[i] = 1U;
            out[i]  = static_cast<float>((sum[hi] - sum[lo]) /
                                         static_cast<double>(c));
        }
    }
    fill_holes(out, have);
    return out;
}

std::vector<float> reflected_running_mean(std::span<const float> v,
                                          SizeType k) {
    const auto n    = static_cast<std::ptrdiff_t>(v.size());
    const auto half = static_cast<std::ptrdiff_t>(k / 2);
    if (half == 0 || n < 2) {
        return {v.begin(), v.end()};
    }
    // Extended series with point reflection about both ends.
    const auto at = [&](std::ptrdiff_t j) -> double {
        if (j < 0) {
            const std::ptrdiff_t m = std::min(-j, n - 1);
            return (2.0 * v[0]) - v[m];
        }
        if (j >= n) {
            const std::ptrdiff_t m =
                std::max((2 * (n - 1)) - j, std::ptrdiff_t{0});
            return (2.0 * v[n - 1]) - v[m];
        }
        return v[j];
    };
    std::vector<double> prefix(static_cast<SizeType>(n + (2 * half)) + 1, 0.0);
    for (std::ptrdiff_t j = -half; j < n + half; ++j) {
        prefix[j + half + 1] = prefix[j + half] + at(j);
    }
    std::vector<float> out(v.size());
    const double inv_k = 1.0 / static_cast<double>((2 * half) + 1);
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>((prefix[i + (2 * half) + 1] - prefix[i]) *
                                    inv_k);
    }
    return out;
}

SizeType longest_zero_run(std::span<const float> v) noexcept {
    SizeType best = 0;
    SizeType run  = 0;
    for (const float a : v) {
        run  = a == 0.0F ? run + 1 : 0;
        best = std::max(best, run);
    }
    return best;
}

void flag_decisions(const BlockGrid& g,
                    std::span<const SizeType> cnt,
                    std::span<const double> s1,
                    std::span<const double> s2,
                    double nsigma,
                    double min_good,
                    std::span<std::uint8_t> bad) {
    const SizeType nb = g.nblocks;
    std::vector<double> stat_m(nb, 0.0);
    std::vector<double> stat_v(nb, 0.0);
    for (SizeType b = 0; b < nb; ++b) {
        const SizeType len = g.end(b) - g.begin(b);
        if (cnt[b] == 0 ||
            static_cast<double>(cnt[b]) < min_good * static_cast<double>(len)) {
            bad[b] = 1U;
            continue;
        }
        bad[b]          = 0U;
        const auto c    = static_cast<double>(cnt[b]);
        const double ic = 1.0 / c;
        stat_m[b]       = (s1[b] * ic) * std::sqrt(c);
        // Wilson-Hilferty: cbrt(chi2_c / c) is close to normal, so the
        // variance statistic is not skewed by short blocks or red noise.
        constexpr double kTwoNinths = 2.0 / 9.0;
        const double wh             = kTwoNinths * ic;
        stat_v[b] = (portable_cbrt(std::max(s2[b] * ic, 0.0)) - (1.0 - wh)) /
                    std::sqrt(wh);
    }
    std::vector<double> vm;
    std::vector<double> vv;
    vm.reserve(nb);
    vv.reserve(nb);
    for (SizeType b = 0; b < nb; ++b) {
        if (bad[b] == 0U) {
            vm.push_back(stat_m[b]);
            vv.push_back(stat_v[b]);
        }
    }
    if (vm.empty()) {
        return;
    }
    const double cm = median_of(vm);
    const double cv = median_of(vv);
    const double sm = std::max(robust_spread(vm, cm), 1.0);
    const double sv = std::max(robust_spread(vv, cv), 1.0);
    for (SizeType b = 0; b < nb; ++b) {
        if (bad[b] == 0U && (std::abs(stat_m[b] - cm) > nsigma * sm ||
                             std::abs(stat_v[b] - cv) > nsigma * sv)) {
            bad[b] = 1U;
        }
    }
}

double exp_power_threshold(double sigma) {
    // P(p > t) = exp(-t) for Exp(1) power, so t = -ln Q(sigma).
    if (sigma < 30.0) {
        return -std::log(0.5 * std::erfc(sigma / std::numbers::sqrt2));
    }
    // Asymptotic Gaussian tail: ln Q ~ -s^2/2 - ln(s sqrt(2 pi)).
    return (0.5 * sigma * sigma) +
           std::log(sigma * std::sqrt(2.0 * std::numbers::pi));
}

std::vector<BinRange>
birdie_ranges(std::span<const Birdie> birdies, double t_obs, SizeType nf) {
    std::vector<BinRange> out;
    if (nf <= 1) {
        return out;
    }
    out.reserve(birdies.size());
    const double max_bin = static_cast<double>(nf - 1);
    for (const auto& bd : birdies) {
        // Otherwise the harmonics below would not end.
        if (!utils::is_finite(bd.freq) || !(bd.freq > 0.0) ||
            !utils::is_finite(bd.width) || bd.width < 0.0) {
            throw std::invalid_argument("birdies need freq > 0 and width >= 0");
        }
        const SizeType limit = bd.harmonics == 0
                                   ? std::numeric_limits<SizeType>::max()
                                   : bd.harmonics;
        for (SizeType k = 1; k <= limit; ++k) {
            const double fk = static_cast<double>(k) * bd.freq;
            const double wk =
                bd.width_grows ? static_cast<double>(k) * bd.width : bd.width;
            const double lo = (fk - (0.5 * wk)) * t_obs;
            const double hi = (fk + (0.5 * wk)) * t_obs;
            if (lo > max_bin) {
                break;
            }
            auto k_lo = static_cast<SizeType>(std::max(std::ceil(lo), 1.0));
            auto k_hi = static_cast<SizeType>(std::max(std::floor(hi), 0.0));
            if (k_lo > k_hi) { // narrower than a bin: the nearest bin
                const auto nearest = std::llround(fk * t_obs);
                if (nearest >= static_cast<long long>(nf)) {
                    break;
                }
                k_lo = k_hi = static_cast<SizeType>(std::max(nearest, 1LL));
            }
            k_hi = std::min(k_hi, nf - 1);
            if (k_lo <= k_hi) {
                out.push_back({.lo = k_lo, .hi = k_hi});
            }
            if (hi >= max_bin) {
                break;
            }
        }
    }
    if (out.size() > 1) {
        std::ranges::sort(out, {}, &BinRange::lo);
        std::vector<BinRange> merged;
        merged.reserve(out.size());
        for (const auto& r : out) {
            if (!merged.empty() && r.lo <= merged.back().hi + 1) {
                merged.back().hi = std::max(merged.back().hi, r.hi);
            } else {
                merged.push_back(r);
            }
        }
        out = std::move(merged);
    }
    return out;
}

std::vector<std::uint8_t>
birdie_bins(std::span<const Birdie> birdies, double t_obs, SizeType nf) {
    std::vector<std::uint8_t> in(nf, 0U);
    for (const auto& r : birdie_ranges(birdies, t_obs, nf)) {
        std::fill(in.begin() + static_cast<std::ptrdiff_t>(r.lo),
                  in.begin() + static_cast<std::ptrdiff_t>(r.hi) + 1,
                  std::uint8_t{1});
    }
    return in;
}

std::uint64_t combine_chunk_hashes(SizeType n,
                                   std::span<const std::uint64_t> hashes) {
    std::uint64_t seed = math::splitmix64(n);
    for (const auto v : hashes) {
        seed = math::splitmix64(seed ^ v);
    }
    return seed;
}

PowerGrid power_grid(SizeType whiten_bins, SizeType nf) {
    const SizeType w     = std::min(whiten_bins, nf);
    const SizeType block = std::max<SizeType>(w / 16, 1);
    return {.block = block, .k = blocks_per_window(w, block)};
}

GapRetention::GapRetention(std::span<const float> fraction) {
    const SizeType nd = fraction.size();
    std::vector<ComplexType> spec((nd / 2) + 1);
    math::rfft_batch(fraction, spec, 1, nd, 1);
    const double norm =
        1.0 / (static_cast<double>(nd) * static_cast<double>(nd));
    m_s0.resize(spec.size() + 1, 0.0);
    m_s1.resize(spec.size() + 1, 0.0);
    for (SizeType q = 0; q < spec.size(); ++q) {
        const double p = std::norm(spec[q]) * norm;
        m_s0[q + 1]    = m_s0[q] + p;
        m_s1[q + 1]    = m_s1[q] + (static_cast<double>(q) * p);
    }
    const double nyq = (nd % 2 == 0) ? (std::norm(spec.back()) * norm) : 0.0;
    m_dc             = m_s0[1];
    m_total = (2.0 * m_s0.back()) - m_dc - nyq; // Parseval: valid fraction
}

double GapRetention::operator()(SizeType width) const {
    const SizeType qmax = m_s0.size() - 1;
    if (width >= qmax) {
        return m_total;
    }
    const auto w = static_cast<double>(width);
    // q = 0 once, 0 < |q| < W twice.
    const double s0 = m_s0[width] - m_dc;
    const double s1 = m_s1[width];
    return m_dc + (2.0 * (s0 - (s1 / w)));
}

std::span<const float> zap_noise_lut() { return math::NormalSampler::lut(); }

std::vector<double> zap_band_edges(double f_nyq) {
    std::vector<double> edges{0.0};
    for (double decade = 10.0; edges.back() < f_nyq; decade *= 10.0) {
        for (const double m : {1.0, 2.0, 5.0}) {
            edges.push_back(std::min(m * decade, f_nyq));
            if (edges.back() >= f_nyq) {
                break;
            }
        }
    }
    return edges;
}

SizeType zap_fft_length(SizeType n) noexcept {
    if (n < 2) {
        return n;
    }
    auto rem = n;
    for (const SizeType p :
         {SizeType{2}, SizeType{3}, SizeType{5}, SizeType{7}}) {
        while (rem % p == 0) {
            rem /= p;
        }
    }
    if (rem == 1) {
        return n;
    }
    // Smallest even 7-smooth integer >= n.
    SizeType best = 2;
    while (best < n) {
        if (best > std::numeric_limits<SizeType>::max() / 2) {
            return n;
        }
        best *= 2;
    }
    for (SizeType p2 = 2; p2 < best;) {
        for (SizeType p3 = p2; p3 < best;) {
            for (SizeType p5 = p3; p5 < best;) {
                SizeType v = p5;
                while (v < n) {
                    if (v > (best - 1) / 7) {
                        v = best;
                        break;
                    }
                    v *= 7;
                }
                if (v >= n && v < best) {
                    best = v;
                }
                if (p5 > (best - 1) / 5) {
                    break;
                }
                p5 *= 5;
            }
            if (p3 > (best - 1) / 3) {
                break;
            }
            p3 *= 3;
        }
        if (p2 > (best - 1) / 2) {
            break;
        }
        p2 *= 2;
    }
    return best;
}

double detect_quantisation(std::span<const float> x) {
    const SizeType n = x.size();
    if (n < 1024) {
        return 0.0;
    }
    const SizeType m      = std::min<SizeType>(n - 1, SizeType{1} << 20U);
    const SizeType stride = (n - 1) / m;
    std::vector<double> d(m);
    std::vector<double> nz;
    std::vector<double> mags(m);
    nz.reserve(m);
    for (SizeType j = 0; j < m; ++j) {
        const auto a = static_cast<double>(x[j * stride]);
        const auto b = static_cast<double>(x[(j * stride) + 1]);
        d[j]         = b - a;
        mags[j]      = std::max(std::abs(a), std::abs(b));
        if (d[j] != 0.0) {
            nz.push_back(std::abs(d[j]));
        }
    }
    if (nz.size() < m / 8) {
        return 0.0; // mostly constant: nothing to estimate a step from
    }
    const auto rank = static_cast<std::ptrdiff_t>(nz.size() / 100);
    std::ranges::nth_element(nz, nz.begin() + rank);
    const double q0 = nz[static_cast<SizeType>(rank)];
    // Use the 99th-percentile magnitude so a single huge RFI spike does not
    // inflate the float ULP and disable quantisation detection on 8-bit data.
    const auto mag_rank = static_cast<std::ptrdiff_t>((99 * m) / 100);
    std::ranges::nth_element(mags, mags.begin() + mag_rank);
    const auto xf = static_cast<float>(mags[static_cast<SizeType>(mag_rank)]);
    if (!utils::is_finite(xf) || xf >= std::numeric_limits<float>::max()) {
        return 0.0;
    }
    const double ulp = static_cast<double>(std::nextafter(
                           xf, std::numeric_limits<float>::max())) -
                       static_cast<double>(xf);
    double q         = 0.0;
    for (int k = 1; k <= 4 && q == 0.0; ++k) {
        const double step = q0 / k;
        const double tol =
            (1e-3 * step) + (2.0 * ulp < 0.05 * step ? 2.0 * ulp : 0.0);
        SizeType on = 0;
        for (const double v : d) {
            on +=
                std::abs(v - (step * std::nearbyint(v / step))) <= tol ? 1 : 0;
        }
        if (static_cast<double>(on) >= 0.99 * static_cast<double>(m)) {
            q = step;
        }
    }
    if (q == 0.0 || q < 64.0 * ulp) {
        return 0.0;
    }
    // Grouped median of |d| / q: cell 0 is [0, 1/2], cell k is k -+ 1/2.
    static constexpr SizeType kCells = 256;
    std::vector<SizeType> cnt(kCells + 1, 0);
    for (const double v : d) {
        ++cnt[static_cast<SizeType>(
            std::min(std::nearbyint(std::abs(v) / q), double{kCells}))];
    }
    const double target = 0.5 * static_cast<double>(m);
    double below        = 0.0;
    SizeType c          = 0;
    while (c < kCells && below + static_cast<double>(cnt[c]) < target) {
        below += static_cast<double>(cnt[c]);
        ++c;
    }
    if (c == kCells) {
        return 0.0;
    }
    const double frac = (target - below) / static_cast<double>(cnt[c]);
    const double med =
        c == 0 ? 0.5 * frac : static_cast<double>(c) - 0.5 + frac;
    return kMadScale / std::numbers::sqrt2 * med < 64.0 ? q : 0.0;
}

PreprocessReport
run_robust(RobustStages& s, double tsamp, const PreprocessOptions& o) {
    const SizeType n = s.nsamps();
    if (n < kMinRobustSamples) {
        throw std::invalid_argument(
            "preprocess: the robust method needs at least 16 samples");
    }
    s.check_finite();

    // Quantised input: the statistics see a keyed dither of one step.
    const double q = o.quantisation == QuantisationMode::kAuto
                         ? detect_quantisation(s.host_input())
                         : 0.0;
    std::optional<std::uint64_t> rn_zap_seed;
    if (o.red_noise != RedNoiseMode::kOff &&
        (o.zap_periodic || !o.birdies.empty()) &&
        o.zap_mode == ZapMode::kNoise && !o.zap_seed) {
        rn_zap_seed = host_data_seed(s.host_input());
    }
    if (q > 0.0) {
        s.apply_dither(static_cast<float>(q), kDitherKey);
    }

    // Geometry. A zero baseline window means one baseline for the series.
    const SizeType w_mu  = o.filter_window > 0.0
                               ? window_in_samples(o.filter_window, tsamp, n)
                               : n;
    const SizeType w_var = o.variance_window > 0.0
                               ? window_in_samples(o.variance_window, tsamp, n)
                               : w_mu;
    const SizeType block =
        std::clamp(w_mu / o.window_blocks, std::min(kMinStatBlock, n), n);
    const BlockGrid grid(n, block);
    const SizeType k_mu  = blocks_per_window(w_mu, block);
    const SizeType k_var = blocks_per_window(w_var, block);

    std::vector<SizeType> scales;
    for (const double sc : o.block_scales) {
        const auto len = static_cast<SizeType>(std::llround(sc / tsamp));
        if (len >= kMinFlagBlock &&
            n / std::max<SizeType>(len, 1) >= kMinFlagBlocks) {
            scales.push_back(len);
        }
    }
    std::ranges::sort(scales);
    const auto dup = std::ranges::unique(scales);
    scales.erase(dup.begin(), dup.end());

    if (o.red_noise != RedNoiseMode::kOff) {
        return run_robust_red_noise(s, tsamp, o, grid, k_mu, k_var, w_mu, w_var,
                                    scales, q, rn_zap_seed);
    }

    s.reset_mask();
    BlockStats st = compute_stats(s, grid, k_mu, k_var, o.min_good_fraction);
    if (!scales.empty()) {
        for (SizeType it = 0; it < o.n_iter; ++it) {
            s.whiten(grid, *st.mu, *st.var);
            flag_bad_blocks(s, n, scales, o.block_sigma, o.min_good_fraction,
                            o.clip_sigma);
            st = compute_stats(s, grid, k_mu, k_var, o.min_good_fraction);
        }
    }

    if (q > 0.0) {
        // Restore the exact undithered input before zapping and output, and
        // remove the dither variance q^2 / 12 from the block variances.
        s.restore_raw(true);
        undither_stats(s, q, st);
    }

    PreprocessReport rep;
    rep.method            = PreprocessMethod::kRobust;
    rep.nsamps            = n;
    rep.baseline_window   = w_mu;
    rep.variance_window   = w_var;
    rep.block_size        = block;
    rep.quantisation_step = q;

    if (o.zap_periodic || !o.birdies.empty()) {
        rep.n_zapped = s.zap(grid, *st.mu, *st.var, tsamp, o);
        if (rep.n_zapped > 0) {
            st = compute_stats(s, grid, k_mu, k_var, o.min_good_fraction);
        }
    }

    // Normalisation and gain.
    const bool mult = o.gain_model == GainModel::kMultiplicative;
    if (mult && s.min_value(*st.mu) <= 0.0F) {
        throw std::invalid_argument(
            "preprocess: the multiplicative gain model needs a positive "
            "baseline (is the data already mean-subtracted?)");
    }
    const double c = output_norm(s, st, mult);

    // Output pass: x -> ts_e, z -> ts_v.
    const auto cf    = static_cast<float>(c);
    const auto clip2 = static_cast<float>(o.clip_sigma * o.clip_sigma);
    const auto [n_clip, n_mask] =
        s.output(grid, *st.mu, *st.var, cf, clip2, mult);
    rep.n_clipped = n_clip;
    rep.n_masked  = n_mask;
    if (rep.n_masked + rep.n_clipped == n) {
        throw std::invalid_argument("preprocess: every sample is masked");
    }
    if (rep.n_zapped > 0) {
        rep.zap_bands = s.zap_check(tsamp, o);
    }
    rep.longest_masked_run = s.longest_zero_run();
    rep.global_scale       = std::sqrt(st.median_var);
    rep.norm               = c;
    report_blocks(s, st, *st.mu, rep);
    return rep;
}

} // namespace loki::io::detail

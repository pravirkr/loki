#include "loki/detection/score.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

#include "lib/common/dispatch.hpp"
#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/score_engine.hpp"
#include "lib/detection/score_variant.hpp"
#include "lib/utils/fft_impl.hpp"

namespace loki::detection {

namespace {
void normalise_l2(std::span<float> arr) {
    if (arr.empty()) {
        return;
    }
    const float mean = std::reduce(arr.begin(), arr.end(), 0.0F) /
                       static_cast<float>(arr.size());
    std::ranges::transform(arr, arr.begin(),
                           [mean](float val) { return val - mean; });
    // Compute norm (L2)
    const float norm = std::sqrt(
        std::inner_product(arr.begin(), arr.end(), arr.begin(), 0.0F));
    // Normalize in-place if norm is non-zero
    if (norm > 0.0F) {
        const float scale = 1.0F / norm;
        std::ranges::transform(arr, arr.begin(),
                               [scale](float val) { return val * scale; });
    }
}

void generate_boxcar_templates(std::span<float> templates,
                               std::span<const SizeType> widths,
                               SizeType nbins) {
    const auto ntemplates = widths.size();
    error_check::check_equal(templates.size(), ntemplates * nbins,
                             "generate_boxcar_templates: templates size does "
                             "not match");
    for (SizeType iw = 0; iw < ntemplates; ++iw) {
        const auto width         = widths[iw];
        const auto template_span = templates.subspan(iw * nbins, nbins);
        // Fill the first 'width' bins with 1.0, rest remain 0.0
        std::fill_n(template_span.begin(), std::min(width, nbins), 1.0F);
        normalise_l2(template_span);
    }
}

void generate_gaussian_templates(std::span<float> templates,
                                 std::span<const SizeType> widths,
                                 SizeType nbins) {
    const auto ntemplates = widths.size();
    error_check::check_equal(templates.size(), ntemplates * nbins,
                             "generate_gaussian_templates: templates size does "
                             "not match");
    for (SizeType iw = 0; iw < ntemplates; ++iw) {
        const SizeType width     = widths[iw];
        const auto template_span = templates.subspan(iw * nbins, nbins);
        const auto sigma =
            static_cast<float>(width) /
            (2.0F * std::sqrt(2.0F * std::numbers::ln2_v<float>));
        const auto xmax = static_cast<SizeType>(std::ceil(3.5F * sigma));
        const auto gaussian_width = (2 * xmax) + 1;

        if (nbins >= gaussian_width) {
            // Template fits entirely within nbins - center it
            const auto start = (nbins / 2) - xmax;
            for (SizeType i = 0; i < gaussian_width; ++i) {
                const auto x = static_cast<float>(static_cast<int>(i) -
                                                  static_cast<int>(xmax));
                template_span[start + i] =
                    std::exp(-x * x / (2.0F * sigma * sigma));
            }
        } else {
            // Template is larger than nbins - truncate it
            const auto start_offset = xmax - (nbins / 2);
            for (SizeType i = 0; i < nbins; ++i) {
                const auto x =
                    static_cast<float>(static_cast<int>(start_offset + i) -
                                       static_cast<int>(xmax));
                template_span[i] = std::exp(-x * x / (2.0F * sigma * sigma));
            }
        }
        normalise_l2(template_span);
    }
}

SizeType
snr_boxcar_3d_max_with_cache_impl(const float* __restrict__ arr,
                                  SizeType nprofiles,
                                  SizeType nbins,
                                  float* __restrict__ out,
                                  SizeType* __restrict__ indices_filtered,
                                  float threshold,
                                  BoxcarWidthsCache& cache) {
    const auto arm                   = detail::active_single_boxcar_arm();
    const float eta_floor            = detail::active_glrt_eta_floor();
    const bool do_filter             = (indices_filtered != nullptr);
    const auto canon_wmax            = cache.canon_wmax;
    const auto ncanon                = cache.canon_widths.size();
    const auto* __restrict__ cwidths = cache.canon_widths.data();
    const auto* __restrict__ cflags  = cache.canon_flags.data();
    SizeType nprofiles_passing       = 0;

    if (arm == detail::SingleBoxcarArm::kGlrt) {
        const SizeType psum_len = nbins + canon_wmax;
        if (cache.psum_buffer.size() < 2 * psum_len) {
            cache.psum_buffer.resize(2 * psum_len);
        }
        float* __restrict__ pc = cache.psum_buffer.data();
        float* __restrict__ pd = pc + psum_len;

        std::vector<float> eta_frac_w(ncanon);
        std::vector<float> eta_frac_off(ncanon);
        for (SizeType ic = 0; ic < ncanon; ++ic) {
            const auto ef =
                detail::glrt_eta_frac(nbins, cwidths[ic], eta_floor);
            eta_frac_w[ic]   = ef.w;
            eta_frac_off[ic] = ef.off;
        }

        for (SizeType i = 0; i < nprofiles; ++i) {
            const SizeType base_idx            = i * 2 * nbins;
            const float* __restrict__ ts_e_ptr = arr + base_idx;
            const float* __restrict__ ts_v_ptr = arr + base_idx + nbins;
            const auto params = detail::ev_glrt_circular_prefix(
                ts_e_ptr, ts_v_ptr, pc, pd, nbins, psum_len);
            float max_snr = 0.0F;
            if (params.valid && ncanon > 0) {
                max_snr = std::numeric_limits<float>::lowest();
                for (SizeType ic = 0; ic < ncanon; ++ic) {
                    if ((cflags[ic] & detail::kCanonNeedNeg) != 0U) {
                        const auto [snr_pos, snr_neg] =
                            detail::glrt_scan_width<true>(
                                pc, pd, nbins, cwidths[ic], params,
                                eta_frac_w[ic], eta_frac_off[ic]);
                        if ((cflags[ic] & detail::kCanonNeedPos) != 0U) {
                            max_snr = std::max(max_snr, snr_pos);
                        }
                        max_snr = std::max(max_snr, snr_neg);
                    } else {
                        const auto [snr_pos, snr_neg] =
                            detail::glrt_scan_width<false>(
                                pc, pd, nbins, cwidths[ic], params,
                                eta_frac_w[ic], eta_frac_off[ic]);
                        (void)snr_neg;
                        max_snr = std::max(max_snr, snr_pos);
                    }
                }
            }
            out[i] = max_snr;
            if (do_filter && max_snr >= threshold) {
                indices_filtered[nprofiles_passing] = i;
                ++nprofiles_passing;
            }
        }
        return nprofiles_passing;
    }

    // Use precomputed values from cache (alpha / centred_alpha arms)
    const auto* __restrict__ widths  = cache.widths.data();
    const auto wmax                  = cache.wmax;
    const auto ntemplates            = cache.ntemplates;
    const auto* __restrict__ h_vals  = cache.h_vals.data();
    const auto* __restrict__ b_vals  = cache.b_vals.data();
    auto* __restrict__ psum          = cache.psum_buffer.data();
    const bool has_wide              = cache.has_wide;
    const auto* __restrict__ ch_vals = cache.canon_h_vals.data();
    const auto* __restrict__ cb_vals = cache.canon_b_vals.data();
    const bool centred      = (arm == detail::SingleBoxcarArm::kCentredAlpha);
    const SizeType psum_len = nbins + (has_wide ? canon_wmax : wmax);

    for (SizeType i = 0; i < nprofiles; ++i) {
        const SizeType base_idx            = i * 2 * nbins;
        const float* __restrict__ ts_e_ptr = arr + base_idx;
        const float* __restrict__ ts_v_ptr = arr + base_idx + nbins;
        if (centred) {
            if (!detail::ev_centred_circular_prefix(ts_e_ptr, ts_v_ptr, psum,
                                                    nbins, psum_len)) {
                out[i] = 0.0F;
                if (do_filter && 0.0F >= threshold) {
                    indices_filtered[nprofiles_passing] = i;
                    ++nprofiles_passing;
                }
                continue;
            }
        } else {
            detail::ev_circular_prefix(ts_e_ptr, ts_v_ptr, psum, nbins,
                                       psum_len);
        }
        const float sum = psum[nbins - 1];

        // Compute SNR for each width, find maximum
        float max_snr = std::numeric_limits<float>::lowest();
        if (!has_wide) {
            for (SizeType iw = 0; iw < ntemplates; ++iw) {
                const auto dmax =
                    utils::diff_max(psum + widths[iw], psum, nbins);
                const float snr =
                    ((h_vals[iw] + b_vals[iw]) * dmax) - (b_vals[iw] * sum);
                max_snr = std::max(max_snr, snr);
            }
        } else {
            for (SizeType ic = 0; ic < ncanon; ++ic) {
                const float hb    = ch_vals[ic] + cb_vals[ic];
                const float b_sum = cb_vals[ic] * sum;
                if ((cflags[ic] & detail::kCanonNeedNeg) != 0U) {
                    const auto [dmin, dmax] =
                        detail::diff_min_max(psum + cwidths[ic], psum, nbins);
                    if ((cflags[ic] & detail::kCanonNeedPos) != 0U) {
                        max_snr = std::max(max_snr, (hb * dmax) - b_sum);
                    }
                    max_snr = std::max(max_snr, b_sum - (hb * dmin));
                } else {
                    const auto dmax =
                        utils::diff_max(psum + cwidths[ic], psum, nbins);
                    max_snr = std::max(max_snr, (hb * dmax) - b_sum);
                }
            }
        }
        out[i] = max_snr;
        if (do_filter && max_snr >= threshold) {
            indices_filtered[nprofiles_passing] = i;
            ++nprofiles_passing;
        }
    }
    return nprofiles_passing;
} // End snr_boxcar_3d_max_with_cache_impl definition

} // namespace

std::string_view to_string(ScoreMode mode) noexcept {
    switch (mode) {
    case ScoreMode::kBoxcarGlrt:
        return "boxcar_glrt";
    case ScoreMode::kDoubleBoxcarGlrt:
        return "double_boxcar_glrt";
    }
    return "unknown";
}

ScoreMode parse_score_mode(std::string_view name) {
    for (const auto mode :
         {ScoreMode::kBoxcarGlrt, ScoreMode::kDoubleBoxcarGlrt}) {
        if (name == to_string(mode)) {
            return mode;
        }
    }
    throw std::invalid_argument(
        fmt::format("Unknown score_mode '{}'. Expected 'boxcar_glrt' or "
                    "'double_boxcar_glrt'",
                    name));
}

class MatchedFilter::Impl {
public:
    Impl(std::span<const SizeType> widths_arr,
         SizeType nprofiles,
         SizeType nbins,
         std::string_view shape)
        : m_widths_arr(widths_arr.begin(), widths_arr.end()),
          m_nprofiles(nprofiles),
          m_nbins(nbins),
          m_shape(shape),
          m_nbins_pow2(std::bit_ceil(m_nbins)),
          m_ntemplates(widths_arr.size()),
          m_convolver(m_nprofiles, m_ntemplates, m_nbins_pow2) {
        // Allocate memory for the templates
        m_templates.resize(m_ntemplates * m_nbins_pow2, 0.0F);
        m_arr_padded.resize(nprofiles * m_nbins_pow2, 0.0F);
        m_snr_arr.resize(nprofiles * m_ntemplates * m_nbins_pow2, 0.0F);
        initialise_templates();
    }
    ~Impl()                      = default;
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

    std::vector<float> get_templates() const { return m_templates; }
    SizeType get_ntemplates() const { return m_ntemplates; }
    SizeType get_nbins() const { return m_nbins_pow2; }
    void compute(std::span<const float> arr, std::span<float> out) {
        const SizeType arr_size = arr.size();
        if (arr_size != m_nprofiles * m_nbins) {
            throw std::invalid_argument("Input array size does not match");
        }
        const SizeType out_size = out.size();
        if (out_size != m_nprofiles * m_ntemplates) {
            throw std::invalid_argument("Output array size does not match");
        }
        // Zero-pad each profile to nbins_pow2 bins (the padding tail stays
        // zero from construction).
        for (SizeType i = 0; i < m_nprofiles; ++i) {
            std::ranges::copy(
                arr.subspan(i * m_nbins, m_nbins),
                m_arr_padded.begin() +
                    static_cast<std::ptrdiff_t>(i * m_nbins_pow2));
        }
        m_convolver.convolve(m_arr_padded, m_templates, m_snr_arr);
        // Maximum of each profile-template circular convolution.
        for (SizeType i = 0; i < m_nprofiles; ++i) {
            for (SizeType j = 0; j < m_ntemplates; ++j) {
                const auto idx         = (i * m_ntemplates) + j;
                const auto snr_subspan = std::span(m_snr_arr).subspan(
                    idx * m_nbins_pow2, m_nbins_pow2);
                out[idx] = *std::ranges::max_element(snr_subspan);
            }
        }
    }

private:
    std::vector<SizeType> m_widths_arr;
    SizeType m_nprofiles;
    SizeType m_nbins;
    std::string_view m_shape;

    SizeType m_nbins_pow2;
    SizeType m_ntemplates;
    std::vector<float> m_templates;
    std::vector<float> m_arr_padded;
    std::vector<float> m_snr_arr;

    math::CircularConvolver m_convolver;

    void initialise_templates() {
        if (m_shape == "gaussian") {
            generate_gaussian_templates(m_templates, m_widths_arr,
                                        m_nbins_pow2);
        } else if (m_shape == "boxcar") {
            generate_boxcar_templates(m_templates, m_widths_arr, m_nbins_pow2);
        } else {
            throw std::invalid_argument(
                fmt::format("Invalid template shape: {}", m_shape));
        }
    }
}; // End MatchedFilter::Impl definition

MatchedFilter::MatchedFilter(std::span<const SizeType> widths_arr,
                             SizeType nprofiles,
                             SizeType nbins,
                             std::string_view shape)
    : m_impl(std::make_unique<Impl>(widths_arr, nprofiles, nbins, shape)) {}
MatchedFilter::~MatchedFilter()                              = default;
MatchedFilter::MatchedFilter(MatchedFilter&& other) noexcept = default;
MatchedFilter&
MatchedFilter::operator=(MatchedFilter&& other) noexcept = default;
std::vector<float> MatchedFilter::get_templates() const {
    return m_impl->get_templates();
}
SizeType MatchedFilter::get_ntemplates() const noexcept {
    return m_impl->get_ntemplates();
}
SizeType MatchedFilter::get_nbins() const noexcept {
    return m_impl->get_nbins();
}
void MatchedFilter::compute(std::span<const float> arr, std::span<float> out) {
    m_impl->compute(arr, out);
}

// SnrBoxcarCache
BoxcarWidthsCache::BoxcarWidthsCache(std::span<const SizeType> widths,
                                     SizeType nbins)
    : widths(widths.begin(), widths.end()),
      wmax(*std::ranges::max_element(widths)),
      ntemplates(widths.size()),
      h_vals(widths.size()),
      b_vals(widths.size()),
      fold_norm_buffer(nbins),
      psum_buffer(nbins + wmax) {

    // Precompute h_vals and b_vals for all widths
    detail::boxcar_template_consts(nbins, this->widths.data(), ntemplates,
                                   h_vals.data(), b_vals.data());

    const auto plan = detail::build_canonical_widths(this->widths, nbins);
    canon_wmax      = plan.max_k;
    has_wide        = plan.has_wide;
    const SizeType glrt_psum_size = 2 * (nbins + canon_wmax);
    if (psum_buffer.size() < glrt_psum_size) {
        psum_buffer.resize(glrt_psum_size);
    }
    canon_widths.reserve(plan.entries.size());
    canon_flags.reserve(plan.entries.size());
    for (const auto& entry : plan.entries) {
        canon_widths.push_back(entry.k);
        canon_flags.push_back(entry.flags);
    }
    canon_h_vals.resize(canon_widths.size());
    canon_b_vals.resize(canon_widths.size());
    detail::boxcar_template_consts(nbins, canon_widths.data(),
                                   canon_widths.size(), canon_h_vals.data(),
                                   canon_b_vals.data());
}

std::vector<SizeType>
generate_box_width_trials(SizeType fold_bins, double ducy_max, double wtsp) {
    const char* env      = std::getenv("LOKI_BENCH_WIDTH_STEP");
    const bool use_round = env != nullptr && std::string_view(env) == "round";
    return detail::generate_box_width_trials_impl(fold_bins, ducy_max, wtsp,
                                                  !use_round);
}

void snr_boxcar_1d(std::span<const float> arr,
                   std::span<const SizeType> widths,
                   std::span<float> out,
                   float stdnoise) {
    const SizeType nbins      = arr.size();
    const SizeType ntemplates = widths.size();
    error_check::check_equal(out.size(), ntemplates,
                             "snr_boxcar_1d: out size does not match");
    const auto plan = detail::build_canonical_widths(widths, nbins);
    std::vector<float> psum(nbins + plan.max_k);
    utils::circular_prefix_sum(arr.data(), psum.data(), nbins,
                               nbins + plan.max_k);
    const float sum                    = psum[nbins - 1];
    const float* __restrict__ psum_ptr = psum.data();

    if (!plan.has_wide) {
        for (SizeType iw = 0; iw < ntemplates; ++iw) {
            const SizeType w  = widths[iw];
            const auto [h, b] = detail::boxcar_template(nbins, w);
            const float dmax  = utils::diff_max(psum_ptr + w, psum_ptr, nbins);
            out[iw]           = (((h + b) * dmax) - (b * sum)) / stdnoise;
        }
        return;
    }

    for (const auto& entry : plan.entries) {
        const auto [h, b] = detail::boxcar_template(nbins, entry.k);
        const float hb    = h + b;
        const float b_sum = b * sum;
        if (entry.neg_iw >= 0) {
            const auto [dmin, dmax] =
                detail::diff_min_max(psum_ptr + entry.k, psum_ptr, nbins);
            if (entry.pos_iw >= 0) {
                out[static_cast<SizeType>(entry.pos_iw)] =
                    ((hb * dmax) - b_sum) / stdnoise;
            }
            out[static_cast<SizeType>(entry.neg_iw)] =
                (b_sum - (hb * dmin)) / stdnoise;
        } else {
            const float dmax =
                utils::diff_max(psum_ptr + entry.k, psum_ptr, nbins);
            out[static_cast<SizeType>(entry.pos_iw)] =
                ((hb * dmax) - b_sum) / stdnoise;
        }
    }
}

bool snr_boxcar_threshold_with_cache(std::span<const float> arr,
                                     SizeType nbins,
                                     BoxcarWidthsCache& cache,
                                     float threshold,
                                     float stdnoise) noexcept {
    // Use precomputed values from cache
    const SizeType* __restrict__ widths = cache.widths.data();
    const SizeType wmax                 = cache.wmax;
    const SizeType ntemplates           = cache.ntemplates;
    const float* __restrict__ h_vals    = cache.h_vals.data();
    const float* __restrict__ b_vals    = cache.b_vals.data();
    float* __restrict__ psum            = cache.psum_buffer.data();
    const float* __restrict__ arr_ptr   = arr.data();

    const SizeType psum_len =
        nbins + (cache.has_wide ? cache.canon_wmax : wmax);
    utils::circular_prefix_sum(arr_ptr, psum, nbins, psum_len);
    const float sum = psum[nbins - 1];

    if (!cache.has_wide) {
        for (SizeType iw = 0; iw < ntemplates; ++iw) {
            const auto dmax = utils::diff_max(psum + widths[iw], psum, nbins);
            const float snr =
                (((h_vals[iw] + b_vals[iw]) * dmax) - (b_vals[iw] * sum)) /
                stdnoise;
            if (snr > threshold) {
                return true;
            }
        }
        return false;
    }

    const auto* __restrict__ cwidths = cache.canon_widths.data();
    const auto* __restrict__ ch_vals = cache.canon_h_vals.data();
    const auto* __restrict__ cb_vals = cache.canon_b_vals.data();
    const auto* __restrict__ cflags  = cache.canon_flags.data();
    const SizeType ncanon            = cache.canon_widths.size();
    for (SizeType ic = 0; ic < ncanon; ++ic) {
        const float hb    = ch_vals[ic] + cb_vals[ic];
        const float b_sum = cb_vals[ic] * sum;
        if ((cflags[ic] & detail::kCanonNeedNeg) != 0U) {
            const auto [dmin, dmax] =
                detail::diff_min_max(psum + cwidths[ic], psum, nbins);
            if ((cflags[ic] & detail::kCanonNeedPos) != 0U &&
                (((hb * dmax) - b_sum) / stdnoise) > threshold) {
                return true;
            }
            if (((b_sum - (hb * dmin)) / stdnoise) > threshold) {
                return true;
            }
        } else {
            const auto dmax = utils::diff_max(psum + cwidths[ic], psum, nbins);
            if ((((hb * dmax) - b_sum) / stdnoise) > threshold) {
                return true;
            }
        }
    }
    return false;
}

float snr_boxcar_max_with_cache(std::span<const float> arr,
                                SizeType nbins,
                                BoxcarWidthsCache& cache,
                                float stdnoise) noexcept {
    const SizeType* __restrict__ widths = cache.widths.data();
    const SizeType wmax                 = cache.wmax;
    const SizeType ntemplates           = cache.ntemplates;
    const float* __restrict__ h_vals    = cache.h_vals.data();
    const float* __restrict__ b_vals    = cache.b_vals.data();
    float* __restrict__ psum            = cache.psum_buffer.data();
    const float* __restrict__ arr_ptr   = arr.data();

    const SizeType psum_len =
        nbins + (cache.has_wide ? cache.canon_wmax : wmax);
    utils::circular_prefix_sum(arr_ptr, psum, nbins, psum_len);
    const float sum = psum[nbins - 1];

    float snr_max = std::numeric_limits<float>::lowest();
    if (!cache.has_wide) {
        for (SizeType iw = 0; iw < ntemplates; ++iw) {
            const auto dmax = utils::diff_max(psum + widths[iw], psum, nbins);
            const float snr =
                (((h_vals[iw] + b_vals[iw]) * dmax) - (b_vals[iw] * sum)) /
                stdnoise;
            snr_max = std::max(snr_max, snr);
        }
        return snr_max;
    }

    const auto* __restrict__ cwidths = cache.canon_widths.data();
    const auto* __restrict__ ch_vals = cache.canon_h_vals.data();
    const auto* __restrict__ cb_vals = cache.canon_b_vals.data();
    const auto* __restrict__ cflags  = cache.canon_flags.data();
    const SizeType ncanon            = cache.canon_widths.size();
    for (SizeType ic = 0; ic < ncanon; ++ic) {
        const float hb    = ch_vals[ic] + cb_vals[ic];
        const float b_sum = cb_vals[ic] * sum;
        if ((cflags[ic] & detail::kCanonNeedNeg) != 0U) {
            const auto [dmin, dmax] =
                detail::diff_min_max(psum + cwidths[ic], psum, nbins);
            if ((cflags[ic] & detail::kCanonNeedPos) != 0U) {
                snr_max = std::max(snr_max, ((hb * dmax) - b_sum) / stdnoise);
            }
            snr_max = std::max(snr_max, (b_sum - (hb * dmin)) / stdnoise);
        } else {
            const auto dmax = utils::diff_max(psum + cwidths[ic], psum, nbins);
            snr_max = std::max(snr_max, ((hb * dmax) - b_sum) / stdnoise);
        }
    }
    return snr_max;
}

void snr_boxcar_2d(std::span<const float> folds,
                   std::span<const SizeType> widths,
                   std::span<float> scores,
                   SizeType nprofiles,
                   SizeType nbins,
                   float stdnoise,
                   Exec exec) {
    if (exec.backend == Backend::kCPU) {
        detail::snr_boxcar_2d_cpu(folds, widths, scores, nprofiles, nbins,
                                  stdnoise, exec.nthreads);
        return;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        detail::snr_boxcar_2d_gpu(folds, widths, scores, nprofiles, nbins,
                                  stdnoise, exec.device);
        return;
    }
#endif
    loki::detail::throw_unavailable("snr_boxcar_2d", exec.backend);
}

void snr_boxcar_2d(DeviceSpan<const float> folds,
                   DeviceSpan<const uint32_t> widths,
                   DeviceSpan<float> scores,
                   SizeType nprofiles,
                   SizeType nbins,
                   float stdnoise,
                   Stream stream) {
    const Device device = loki::detail::common_device(
        {folds.device, widths.device, scores.device}, "snr_boxcar_2d");
#ifdef LOKI_ENABLE_GPU
    detail::snr_boxcar_2d_gpu(folds, widths, scores, nprofiles, nbins, stdnoise,
                              stream, device.id);
#else
    (void)nprofiles;
    (void)nbins;
    (void)stdnoise;
    (void)stream;
    (void)device;
    loki::detail::throw_unavailable("snr_boxcar_2d", Backend::kCUDA);
#endif
}

void snr_boxcar_2d_max(std::span<const float> folds,
                       std::span<const SizeType> widths,
                       std::span<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       float stdnoise,
                       Exec exec) {
    if (exec.backend == Backend::kCPU) {
        detail::snr_boxcar_2d_max_cpu(folds, widths, scores, nprofiles, nbins,
                                      stdnoise, exec.nthreads);
        return;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        detail::snr_boxcar_2d_max_gpu(folds, widths, scores, nprofiles, nbins,
                                      stdnoise, exec.device);
        return;
    }
#endif
    loki::detail::throw_unavailable("snr_boxcar_2d_max", exec.backend);
}

void snr_boxcar_2d_max(DeviceSpan<const float> folds,
                       DeviceSpan<const uint32_t> widths,
                       DeviceSpan<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       float stdnoise,
                       Stream stream) {
    const Device device = loki::detail::common_device(
        {folds.device, widths.device, scores.device}, "snr_boxcar_2d_max");
#ifdef LOKI_ENABLE_GPU
    detail::snr_boxcar_2d_max_gpu(folds, widths, scores, nprofiles, nbins,
                                  stdnoise, stream, device.id);
#else
    (void)nprofiles;
    (void)nbins;
    (void)stdnoise;
    (void)stream;
    (void)device;
    loki::detail::throw_unavailable("snr_boxcar_2d_max", Backend::kCUDA);
#endif
}

void snr_boxcar_3d(std::span<const float> folds,
                   std::span<const SizeType> widths,
                   std::span<float> scores,
                   SizeType nprofiles,
                   SizeType nbins,
                   Exec exec) {
    if (exec.backend == Backend::kCPU) {
        detail::snr_boxcar_3d_cpu(folds, widths, scores, nprofiles, nbins,
                                  exec.nthreads);
        return;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        detail::snr_boxcar_3d_gpu(folds, widths, scores, nprofiles, nbins,
                                  exec.device);
        return;
    }
#endif
    loki::detail::throw_unavailable("snr_boxcar_3d", exec.backend);
}

void snr_boxcar_3d(DeviceSpan<const float> folds,
                   DeviceSpan<const uint32_t> widths,
                   DeviceSpan<float> scores,
                   SizeType nprofiles,
                   SizeType nbins,
                   Stream stream) {
    const Device device = loki::detail::common_device(
        {folds.device, widths.device, scores.device}, "snr_boxcar_3d");
#ifdef LOKI_ENABLE_GPU
    detail::snr_boxcar_3d_gpu(folds, widths, scores, nprofiles, nbins, stream,
                              device.id);
#else
    (void)nprofiles;
    (void)nbins;
    (void)stream;
    (void)device;
    loki::detail::throw_unavailable("snr_boxcar_3d", Backend::kCUDA);
#endif
}

void append_snr_boxcar_3d_hits(const float* folds,
                               SizeType profile_base,
                               SizeType nprofiles,
                               SizeType nbins,
                               std::span<const SizeType> widths,
                               float threshold,
                               std::span<float> psum,
                               std::vector<SnrHit>& hits) {
    if (nprofiles == 0 || widths.empty() || nbins == 0) {
        return;
    }
    const SizeType wmax = *std::ranges::max_element(widths);
    error_check::check_greater_equal(
        psum.size(), nbins + wmax,
        "append_snr_boxcar_3d_hits: psum is shorter than nbins + max width");
    detail::BoxcarScorer3D scorer(nbins, widths.data(), widths.size());
    detail::append_boxcar_hits(scorer, folds, profile_base, nprofiles,
                               threshold, hits);
}

void snr_boxcar_3d_max(std::span<const float> folds,
                       std::span<const SizeType> widths,
                       std::span<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       Exec exec) {
    if (exec.backend == Backend::kCPU) {
        detail::snr_boxcar_3d_max_cpu(folds, widths, scores, nprofiles, nbins,
                                      exec.nthreads);
        return;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        detail::snr_boxcar_3d_max_gpu(folds, widths, scores, nprofiles, nbins,
                                      exec.device);
        return;
    }
#endif
    loki::detail::throw_unavailable("snr_boxcar_3d_max", exec.backend);
}

void snr_boxcar_3d_max(DeviceSpan<const float> folds,
                       DeviceSpan<const uint32_t> widths,
                       DeviceSpan<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       Stream stream) {
    const Device device = loki::detail::common_device(
        {folds.device, widths.device, scores.device}, "snr_boxcar_3d_max");
#ifdef LOKI_ENABLE_GPU
    detail::snr_boxcar_3d_max_gpu(folds, widths, scores, nprofiles, nbins,
                                  stream, device.id);
#else
    (void)nprofiles;
    (void)nbins;
    (void)stream;
    (void)device;
    loki::detail::throw_unavailable("snr_boxcar_3d_max", Backend::kCUDA);
#endif
}

void snr_boxcar_3d_max_with_cache(std::span<const float> folds,
                                  std::span<float> scores,
                                  SizeType nprofiles,
                                  SizeType nbins,
                                  BoxcarWidthsCache& cache) {
    error_check::check_greater_equal(
        scores.size(), nprofiles,
        "snr_boxcar_3d_max_with_cache: scores should be "
        "at least nprofiles");
    error_check::check_greater_equal(
        folds.size(), nprofiles * 2 * nbins,
        "snr_boxcar_3d_max_with_cache: folds should be "
        "at least nprofiles * 2 * nbins");
    snr_boxcar_3d_max_with_cache_impl(folds.data(), nprofiles, nbins,
                                      scores.data(), nullptr, 0.0F, cache);
}

SizeType score_and_filter_max_with_cache(std::span<const float> folds,
                                         std::span<float> scores,
                                         std::span<SizeType> indices_filtered,
                                         float threshold,
                                         SizeType nprofiles,
                                         SizeType nbins,
                                         BoxcarWidthsCache& cache) {
    error_check::check_greater_equal(
        scores.size(), nprofiles,
        "score_and_filter_max_with_cache: scores should be at least nprofiles");
    error_check::check_greater_equal(
        indices_filtered.size(), nprofiles,
        "score_and_filter_max_with_cache: indices_filtered should be at least "
        "nprofiles");
    error_check::check_greater_equal(
        folds.size(), nprofiles * 2 * nbins,
        "score_and_filter_max_with_cache: folds should be at least nprofiles * "
        "2 * nbins");
    return snr_boxcar_3d_max_with_cache_impl(
        folds.data(), nprofiles, nbins, scores.data(), indices_filtered.data(),
        threshold, cache);
}

} // namespace loki::detection

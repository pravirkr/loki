#include "lib/detection/scheme.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <omp.h>
#include <spdlog/spdlog.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/math.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/double_boxcar.hpp"
#include "lib/detection/glrt_ref.hpp"
#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection::detail {

uint64_t derive_seed(uint64_t seed, uint64_t salt) noexcept {
    // The seed is hashed before the salt goes in: with seed ^ salt alone, two
    // nearby seeds would swap the samples of two nearby salts.
    return math::splitmix64(math::splitmix64(seed) ^ salt);
}

void check_ntrials(SizeType ntrials, std::string_view who) {
    if (ntrials == 0 || ntrials > kMaxSchemeTrials) {
        throw std::invalid_argument(
            fmt::format("{}: ntrials must be in [1, 2^20]", who));
    }
}

void check_schedule(std::span<const float> thresholds,
                    SizeType nstages,
                    SizeType ntrials,
                    std::string_view who) {
    if (thresholds.size() != nstages) {
        throw std::invalid_argument(
            fmt::format("{}: need one threshold per stage", who));
    }
    check_ntrials(ntrials, who);
    if (!std::ranges::all_of(thresholds,
                             [](float x) { return utils::is_finite(x); })) {
        throw std::invalid_argument(
            fmt::format("{}: thresholds must be finite", who));
    }
}

HostSignalBank::HostSignalBank(std::vector<float> scores, SizeType n)
    : m_scores(std::move(scores)),
      m_n(n) {
    error_check::check(n > 0 && m_scores.size() % n == 0,
                       "HostSignalBank: scores must be nstages x n");
}

std::vector<float>
HostSignalBank::margins(std::span<const float> thresholds) const {
    error_check::check_equal(thresholds.size() * m_n, m_scores.size(),
                             "HostSignalBank: one threshold per stage");
    std::vector<float> margins(m_n, std::numeric_limits<float>::max());
    for (SizeType s = 0; s < thresholds.size(); ++s) {
        for (SizeType t = 0; t < m_n; ++t) {
            margins[t] =
                std::min(margins[t], m_scores[(s * m_n) + t] - thresholds[s]);
        }
    }
    return margins;
}

namespace {

void validate_signal(const ThresholdProblem& in) {
    const auto fail = [](const std::string& msg) {
        throw std::invalid_argument("DynamicThresholdScheme: " + msg);
    };
    for (const float x : {in.ref_ducy, in.ducy_max, in.wtsp, in.snr_final}) {
        if (!utils::is_finite(x)) {
            fail("float parameters must be finite");
        }
    }
    if (in.branching_pattern.empty()) {
        fail("branching_pattern is empty");
    }
    for (SizeType i = 0; i < in.branching_pattern.size(); ++i) {
        const float b = in.branching_pattern[i];
        if (!utils::is_finite(b) || b <= 0.0F) {
            fail(fmt::format("branching_pattern[{}] = {} must be finite and "
                             "positive",
                             i, b));
        }
    }
    if (in.nbins < 4 || in.nbins > 1024) {
        fail(fmt::format("nbins={} must be in [4, 1024]", in.nbins));
    }
    if (!(in.snr_final > 0.1F)) {
        fail("need a finite snr_final > 0.1");
    }
    if (!(in.ref_ducy > 0.0F && in.ref_ducy < 1.0F) ||
        !(in.ducy_max > 0.0F && in.ducy_max <= 1.0F)) {
        fail("ref_ducy must be in (0, 1) and ducy_max in (0, 1]");
    }
    if (!(in.wtsp >= 1.0F)) {
        fail("wtsp must be >= 1.0");
    }
    validate_wlse_mode_compat(
        in.score_mode, static_cast<double>(in.wlse_tau_scale), in.wlse_priors);
}

void warn_under_matched_boxcar(std::span<const SizeType> widths,
                               float ref_ducy,
                               SizeType nbins,
                               float s0) {
    const double fwhm_bins = static_cast<double>(ref_ducy) *
                             static_cast<double>(nbins) *
                             std::sqrt(std::numbers::ln2 / std::numbers::ln10);
    if (static_cast<double>(widths.back()) < 1.2 * fwhm_bins) {
        spdlog::warn(
            "DynamicThresholdScheme: max boxcar width {} is narrower than "
            "1.2 * FWHM ({:.2f} bins for ref_ducy={:.3g}, nbins={}); "
            "profile boxcar S/N s0={:.4f} may be under-matched "
            "(increase ducy_max)",
            widths.back(), 1.2 * fwhm_bins, ref_ducy, nbins, s0);
    }
}

/// Prefix sums of @p x minus its mean, continued @p max_k bins past the end:
/// pc[i + k] - pc[i] is the sum of the k bins from i, wrapped.
void centred_prefix_sum(std::span<const float> x,
                        SizeType max_k,
                        std::span<float> pc) noexcept {
    const SizeType nb = x.size();
    float sum         = 0.0F;
    for (SizeType b = 0; b < nb; ++b) {
        sum += x[b];
    }
    const float mean = sum / static_cast<float>(nb);
    pc[0]            = 0.0F;
    for (SizeType b = 0; b < nb; ++b) {
        pc[b + 1] = pc[b] + (x[b] - mean);
    }
    for (SizeType b = 0; b < max_k; ++b) {
        pc[nb + b + 1] = pc[nb + b] + (x[b] - mean);
    }
}

/// scores[p] = score(profile p of @p folds, a scratch of @p nscratch floats).
template <typename Score>
void score_profiles(std::span<const float> folds,
                    std::span<float> scores,
                    SizeType nprofiles,
                    SizeType nbins,
                    SizeType nscratch,
                    int nthreads,
                    const Score& score) {
    const auto n = static_cast<std::int64_t>(nprofiles);
    // NOLINTNEXTLINE(openmp-use-default-none): captures spans
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nprofiles >= 64)
    {
        std::vector<float> scratch(nscratch);
#pragma omp for schedule(static)
        for (std::int64_t p = 0; p < n; ++p) {
            const auto pu = static_cast<SizeType>(p);
            scores[pu]    = score(folds.subspan(pu * nbins, nbins), scratch);
        }
    }
}

} // namespace

float SignalModel::stage_tau(SizeType istage) const {
    return is_wlse_score_mode(score_mode)
               ? wlse_stage_tau(snr_final, istage, nstages, wlse_tau_scale)
               : 0.0F;
}

SignalModel make_signal_model(const ThresholdProblem& problem) {
    validate_signal(problem);
    SignalModel model;
    model.branching_pattern = problem.branching_pattern;
    model.nstages           = problem.branching_pattern.size();
    model.nbins             = problem.nbins;
    model.snr_final         = problem.snr_final;
    model.score_mode        = problem.score_mode;
    model.wlse_tau_scale    = problem.wlse_tau_scale;
    model.profile.assign(problem.nbins, 0.0F);
    if (problem.double_profile.has_value()) {
        generate_double_folded_profile(model.profile, problem.nbins,
                                       *problem.double_profile);
    } else {
        fill_erf_dts_profile(model.profile, problem.nbins, problem.ref_ducy);
    }
    model.box_score_widths = generate_box_width_trials(
        problem.nbins, problem.ducy_max, problem.wtsp);
    const float s0 =
        compute_dts_profile_s0(model.profile, model.box_score_widths);
    if (!problem.double_profile.has_value()) {
        warn_under_matched_boxcar(model.box_score_widths, problem.ref_ducy,
                                  problem.nbins, s0);
    }
    // The amplitude at which the score of the whole signal is snr_final.
    float amplitude = 0.0F;
    if (problem.score_mode == ScoreMode::kDoubleBoxcarGlrt) {
        model.double_c2 =
            lookup_double_c2(problem.nbins, model.box_score_widths,
                             /*multi_stage=*/true);
        amplitude =
            compute_dts_double_amplitude(model.profile, model.box_score_widths,
                                         problem.snr_final, model.double_c2);
    } else {
        amplitude = static_cast<float>(static_cast<double>(problem.snr_final) /
                                       static_cast<double>(s0));
    }
    if (is_wlse_score_mode(problem.score_mode)) {
        model.wlse_priors =
            compute_wlse_priors(problem.nbins, model.box_score_widths,
                                problem.score_mode, problem.wlse_priors);
    }
    model.bias_snr =
        amplitude / static_cast<float>(std::sqrt(model.nstages + 1));
    return model;
}

void generate_double_folded_profile(std::span<float> out,
                                    SizeType nbins,
                                    const DoubleProfileSpec& spec) {
    error_check::check_greater_equal(
        out.size(), nbins,
        "generate_double_folded_profile: output size must be >= nbins");
    error_check::check(nbins >= 4,
                       "generate_double_folded_profile: nbins must be >= 4");
    if (!utils::is_finite(spec.sep) || !(spec.sep > 0.0F && spec.sep < 1.0F)) {
        throw std::invalid_argument(
            "DoubleProfileSpec: sep must be finite and in (0, 1)");
    }
    if (!utils::is_finite(spec.amp_ratio) || !(spec.amp_ratio > 0.0F)) {
        throw std::invalid_argument(
            "DoubleProfileSpec: amp_ratio must be finite and > 0");
    }
    if (!utils::is_finite(spec.ducy1) ||
        !(spec.ducy1 > 0.0F && spec.ducy1 < 1.0F) ||
        !utils::is_finite(spec.ducy2) ||
        !(spec.ducy2 > 0.0F && spec.ducy2 < 1.0F)) {
        throw std::invalid_argument(
            "DoubleProfileSpec: ducy1 and ducy2 must be finite and in (0, 1)");
    }

    const double center1 = 0.25;
    const double center2 = std::fmod(0.25 + static_cast<double>(spec.sep), 1.0);
    const double fwtm_to_sigma =
        1.0 / (2.0 * std::sqrt(2.0 * std::numbers::ln10));
    const double sigma1  = static_cast<double>(spec.ducy1) * fwtm_to_sigma;
    const double sigma2  = static_cast<double>(spec.ducy2) * fwtm_to_sigma;
    const double inv_s12 = 1.0 / (sigma1 * std::sqrt(2.0));
    const double inv_s22 = 1.0 / (sigma2 * std::sqrt(2.0));
    const double amp2    = static_cast<double>(spec.amp_ratio);
    const double db      = 1.0 / static_cast<double>(nbins);

    std::vector<double> vals(nbins, 0.0);
    double norm2 = 0.0;
    for (SizeType i = 0; i < nbins; ++i) {
        const double lo = static_cast<double>(i) * db;
        const double hi = lo + db;
        double acc1     = 0.0;
        double acc2     = 0.0;
        for (int wrap = -1; wrap <= 1; ++wrap) {
            const double c1 = center1 + static_cast<double>(wrap);
            const double c2 = center2 + static_cast<double>(wrap);
            acc1 += 0.5 * (std::erf((hi - c1) * inv_s12) -
                           std::erf((lo - c1) * inv_s12));
            acc2 += 0.5 * (std::erf((hi - c2) * inv_s22) -
                           std::erf((lo - c2) * inv_s22));
        }
        // Integral of A_k * exp(-((phi - c_k)^2) / (2 * sigma_k^2)) over
        // [lo, hi] is sqrt(2 * pi) * A_k * sigma_k * acc_k; the common
        // sqrt(2 * pi) factor cancels on L2 normalization.
        const double v = (sigma1 * acc1) + (amp2 * sigma2 * acc2);
        vals[i]        = v;
        norm2 += v * v;
    }
    const double inv_norm = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 1.0;
    for (SizeType i = 0; i < nbins; ++i) {
        out[i] = static_cast<float>(vals[i] * inv_norm);
    }
}

DtsDoubleScorer::DtsDoubleScorer(SizeType nbins_in,
                                 std::span<const SizeType> widths,
                                 float double_c2)
    : nbins(nbins_in),
      c2(double_c2) {
    const auto plan = build_canonical_widths(widths, nbins_in);
    max_k           = plan.max_k;
    entries.reserve(plan.entries.size());
    const auto n = static_cast<double>(nbins_in);
    for (const auto& e : plan.entries) {
        const auto k = static_cast<double>(e.k);
        entries.push_back(Entry{
            .k  = e.k,
            .hb = static_cast<float>(std::sqrt(n / (k * (n - k)))),
            .sp = double_partner_stride(static_cast<uint32_t>(nbins_in), e.k),
            .flags = e.flags,
        });
    }
}

float DtsDoubleScorer::score_one(std::span<const float> x,
                                 float stdnoise,
                                 std::span<float> pc) const noexcept {
    const SizeType nb = nbins;
    centred_prefix_sum(x, max_k, pc);

    const float inv_std = 1.0F / stdnoise;
    const float inv_var = inv_std * inv_std;
    const SizeType half = nb / 2;
    float best_z1       = std::numeric_limits<float>::lowest();
    float best_s2       = 0.0F;

    for (const auto& entry : entries) {
        const SizeType k = entry.k;
        const float fk   = static_cast<float>(k);
        const float c0   = pc[k] - pc[0];
        float max_c      = c0;
        SizeType i_max   = 0;

        if ((entry.flags & kCanonNeedNeg) == 0U) {
            for (SizeType i = 1; i < nb; ++i) {
                const float cw = pc[i + k] - pc[i];
                if (cw > max_c) {
                    max_c = cw;
                    i_max = i;
                }
            }
        } else {
            float min_c = c0;
            for (SizeType i = 1; i < nb; ++i) {
                const float cw = pc[i + k] - pc[i];
                if (cw > max_c) {
                    max_c = cw;
                    i_max = i;
                }
                if (cw < min_c) {
                    min_c = cw;
                }
            }
            const float z_neg = (-min_c * inv_std) * entry.hb;
            best_z1           = std::max(best_z1, z_neg);
        }

        if ((entry.flags & kCanonNeedPos) != 0U) {
            const float z_pos = (max_c * inv_std) * entry.hb;
            best_z1           = std::max(best_z1, z_pos);
            if ((2 * k) <= half) {
                const SizeType sp  = entry.sp;
                const SizeType arc = nb - (2 * k) + 1;
                float c2_max       = std::numeric_limits<float>::lowest();
                const auto npart   = double_partner_count(
                    static_cast<uint32_t>(arc), static_cast<uint32_t>(sp));
                for (uint32_t t = 0; t < npart; ++t) {
                    SizeType j =
                        i_max + k +
                        double_partner_offset(t, static_cast<uint32_t>(sp),
                                              static_cast<uint32_t>(arc));
                    if (j >= nb) {
                        j -= nb;
                    }
                    c2_max = std::max(c2_max, pc[j + k] - pc[j]);
                }
                const float fv0  = static_cast<float>(nb - (2 * k));
                const float csum = max_c + c2_max;
                if (((max_c * fv0) + (csum * fk)) > 0.0F &&
                    ((c2_max * fv0) + (csum * fk)) > 0.0F) {
                    const float s2 =
                        ((((max_c * max_c) + (c2_max * c2_max)) / fk) +
                         ((csum * csum) / fv0)) *
                        inv_var;
                    best_s2 = std::max(best_s2, s2);
                }
            }
        }
    }

    const float z1_pos = std::max(0.0F, best_z1);
    const float z1_sq  = z1_pos * z1_pos;
    const float d2_pen = best_s2 - c2;
    return (d2_pen > z1_sq) ? std::sqrt(d2_pen) : z1_pos;
}

void DtsDoubleScorer::score_batch(std::span<const float> folds,
                                  std::span<float> scores,
                                  SizeType nprofiles,
                                  float stdnoise,
                                  int nthreads) const {
    score_profiles(folds, scores, nprofiles, nbins, nbins + max_k + 1, nthreads,
                   [&](std::span<const float> x, std::span<float> pc) {
                       return score_one(x, stdnoise, pc);
                   });
}

DtsWlseScorer::DtsWlseScorer(SizeType nbins_in,
                             std::span<const SizeType> widths,
                             std::span<const float> priors)
    : nbins(nbins_in),
      nwidths(widths.size()) {
    error_check::check_equal(priors.size(), widths.size(),
                             "DtsWlseScorer: priors length must match widths");
    const auto plan = build_canonical_widths(widths, nbins_in);
    max_k           = plan.max_k;
    entries.reserve(plan.entries.size());
    const auto n = static_cast<double>(nbins_in);
    for (const auto& e : plan.entries) {
        const auto k       = static_cast<double>(e.k);
        const float pi_pos = ((e.flags & kCanonNeedPos) != 0U && e.pos_iw >= 0)
                                 ? priors[static_cast<SizeType>(e.pos_iw)]
                                 : 0.0F;
        const float pi_neg = ((e.flags & kCanonNeedNeg) != 0U && e.neg_iw >= 0)
                                 ? priors[static_cast<SizeType>(e.neg_iw)]
                                 : 0.0F;
        entries.push_back(Entry{
            .k      = e.k,
            .hb     = static_cast<float>(std::sqrt(n / (k * (n - k)))),
            .pi_pos = pi_pos,
            .pi_neg = pi_neg,
            .flags  = e.flags,
        });
    }
}

float DtsWlseScorer::score_one(std::span<const float> x,
                               float stdnoise,
                               float wlse_tau,
                               std::span<float> pc) const noexcept {
    const SizeType nb = nbins;
    centred_prefix_sum(x, max_k, pc);

    const float inv_std = 1.0F / stdnoise;
    WlseAccumulator acc;
    for (const auto& entry : entries) {
        const SizeType k = entry.k;
        const float c0   = pc[k] - pc[0];
        if ((entry.flags & kCanonNeedNeg) == 0U) {
            float max_c = c0;
            for (SizeType i = 1; i < nb; ++i) {
                max_c = std::max(max_c, pc[i + k] - pc[i]);
            }
            const float z_pos = (max_c * inv_std) * entry.hb;
            acc.update(z_pos, entry.pi_pos, wlse_tau);
        } else {
            float max_c = c0;
            float min_c = c0;
            for (SizeType i = 1; i < nb; ++i) {
                const float cw = pc[i + k] - pc[i];
                max_c          = std::max(max_c, cw);
                min_c          = std::min(min_c, cw);
            }
            if ((entry.flags & kCanonNeedPos) != 0U) {
                const float z_pos = (max_c * inv_std) * entry.hb;
                acc.update(z_pos, entry.pi_pos, wlse_tau);
            }
            const float z_neg = (-min_c * inv_std) * entry.hb;
            acc.update(z_neg, entry.pi_neg, wlse_tau);
        }
    }
    return acc.finalize(wlse_tau, nwidths <= 1).prune;
}

void DtsWlseScorer::score_batch(std::span<const float> folds,
                                std::span<float> scores,
                                SizeType nprofiles,
                                float stdnoise,
                                float wlse_tau,
                                int nthreads) const {
    score_profiles(folds, scores, nprofiles, nbins, nbins + max_k + 1, nthreads,
                   [&](std::span<const float> x, std::span<float> pc) {
                       return score_one(x, stdnoise, wlse_tau, pc);
                   });
}

PairedAuditAccumulator::PairedAuditAccumulator(std::span<const float> branching,
                                               double r,
                                               double w_terminal,
                                               SizeType ntrials)
    : m_nstages(branching.size()),
      m_n(ntrials),
      m_n_d(static_cast<double>(ntrials)),
      m_r(r),
      m_w(w_terminal),
      m_c0(branching.empty() ? 1.0 : 1.0 + static_cast<double>(branching[0])),
      m_cumul_b(branching.size(), 1.0),
      m_x(ntrials, 0.0),
      m_w_acc(ntrials, 0.0),
      m_x_tot(ntrials, 0.0),
      m_c_s(ntrials > 1 ? m_n_d / (m_n_d - 1.0) : 1.0),
      m_c_base(m_c0),
      m_c_trial(m_c0) {
    error_check::check(!branching.empty(),
                       "paired_union_audit: branching pattern is empty");
    error_check::check(ntrials >= 1,
                       "paired_union_audit: ntrials must be >= 1");
    error_check::check(utils::is_finite(r) && r > 0.0,
                       "paired_union_audit: r must be finite and > 0");
    error_check::check(
        utils::is_finite(w_terminal) && w_terminal >= 0.0,
        "paired_union_audit: w_terminal must be finite and >= 0");
    for (SizeType s = 0; s < m_nstages; ++s) {
        m_cumul_b[s] = (s == 0 ? 1.0 : m_cumul_b[s - 1]) *
                       static_cast<double>(branching[s]);
    }
}

SizeType PairedAuditAccumulator::add_stage(SizeType istage,
                                           std::span<const uint8_t> alive_bits,
                                           std::span<const uint32_t> root) {
    const double a_s = (istage + 1 < m_nstages) ? m_cumul_b[istage + 1]
                                                : (m_w * m_cumul_b[istage]);
    const double w_u = (a_s * m_z) / m_n_d;

    std::ranges::fill(m_x, 0.0);
    SizeType k0 = 0;
    SizeType k1 = 0;
    SizeType k  = 0;
    for (SizeType i = 0; i < m_n; ++i) {
        const uint8_t bits = alive_bits[i];
        const uint8_t b0   = bits & 1U;
        const uint8_t b1   = (bits >> 1U) & 1U;
        k0 += b0;
        k1 += b1;
        if ((b0 | b1) != 0U) {
            ++k;
            const double u = w_u * (static_cast<double>(b1) -
                                    (m_r * static_cast<double>(b0)));
            m_x[root[i]] += u;
        }
    }
    m_c_base += w_u * static_cast<double>(k0);
    m_c_trial += w_u * static_cast<double>(k1);

    double d_s = 0.0;
    double xx  = 0.0;
    double xw  = 0.0;
    for (SizeType rt = 0; rt < m_n; ++rt) {
        const double xr = m_x[rt];
        d_s += xr;
        xx += xr * xr;
        xw += xr * m_w_acc[rt];
        m_x_tot[rt] += xr;
    }
    m_v_hat += (m_c_s * xx) - ((m_c_s - 1.0) * d_s * d_s) +
               (2.0 * (xw + (d_s * (m_u - m_w_plus))));
    for (SizeType rt = 0; rt < m_n; ++rt) {
        m_w_acc[rt] += m_c_s * m_x[rt];
    }
    m_u += d_s;
    m_w_plus += m_c_s * d_s;

    m_stages_run = istage + 1;
    m_final_k    = k;
    if (k > 0 && istage + 1 < m_nstages) {
        // Distinct-ancestor multiplier update for keep-one + refill-iid.
        if (k > 1 && k < m_n) {
            const double kd  = static_cast<double>(k);
            const double nu  = m_n_d / kd;
            const double v   = (nu - 1.0) * (1.0 - (1.0 / kd));
            const double b_s = (nu * nu) / ((nu * nu) - (v / (kd - 1.0)));
            m_c_s *= b_s;
        }
        m_z *= static_cast<double>(k) / m_n_d;
    }
    return k;
}

PairedAuditResult PairedAuditAccumulator::finish() const {
    double d_star  = 0.0;
    double sum_abs = 0.0;
    double sum_sq  = 0.0;
    double max_abs = 0.0;
    for (SizeType rt = 0; rt < m_n; ++rt) {
        const double xr  = m_x_tot[rt];
        const double axr = std::abs(xr);
        d_star += xr;
        sum_abs += axr;
        sum_sq += xr * xr;
        max_abs = std::max(max_abs, axr);
    }
    const double delta = ((1.0 - m_r) * m_c0) + d_star;
    const double v_root =
        m_n > 1 ? ((m_n_d * sum_sq) - (d_star * d_star)) / (m_n_d - 1.0) : 0.0;
    PairedAuditResult res;
    res.delta          = delta;
    res.c_base         = m_c_base;
    res.c_trial        = m_c_trial;
    res.v_hat          = m_v_hat;
    res.v_root         = v_root;
    res.eff_roots      = sum_sq > 0.0 ? (sum_abs * sum_abs) / sum_sq : 0.0;
    res.max_root_share = sum_abs > 0.0 ? max_abs / sum_abs : 0.0;
    res.stages_run     = m_stages_run;
    res.final_union_k  = m_final_k;
    return res;
}

} // namespace loki::detection::detail

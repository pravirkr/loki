#include "loki/detection/thresholds.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <omp.h>

#include "loki/common/interrupt.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/detail/math.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/score_engine.hpp"
#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection {

namespace {

/// The survivor, of @p nsurv, that a slot without one of its own continues:
/// a uniform draw from the stream of its stage, branch and trial.
uint32_t resampled_slot(uint64_t seed,
                        uint32_t stage,
                        uint32_t branch,
                        uint32_t trial,
                        uint32_t nsurv) noexcept {
    auto rng      = math::make_keyed_pcg32(seed, 3U, stage, 0U, branch, trial);
    const float u = static_cast<float>(rng() >> 8U) * (1.0F / 16777216.0F);
    return std::min(static_cast<uint32_t>(u * static_cast<float>(nsurv)),
                    nsurv - 1U);
}

// CPU-specific implementation
class ThresholdsCpuEngine final : public detail::ThresholdsEngine {
public:
    ThresholdsCpuEngine(const ThresholdProblem& problem,
                        uint64_t seed,
                        int nthreads)
        : ThresholdsEngine(detail::make_signal_model(problem), seed),
          m_nthreads(std::max(nthreads, 1)) {
        const auto& m = model();
        if (m.score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_double_scorer = detail::DtsDoubleScorer(
                m.nbins, m.box_score_widths, m.double_c2);
        } else if (is_wlse_score_mode(m.score_mode)) {
            m_wlse_scorer = detail::DtsWlseScorer(m.nbins, m.box_score_widths,
                                                  m.wlse_priors);
        }
    }

    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed,
                                bool h0_only) const override {
        return evaluate_impl(thresholds, ntrials, seed, h0_only);
    }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        detail::check_ntrials(ntrials,
                              "DynamicThresholdScheme::simulate_h1_scores");
        std::vector<float> h1_scores(model().nstages * ntrials, 0.0F);
        run_h1_trials(ntrials, seed, &h1_scores, {}, 0.0F, nullptr);
        return h1_scores;
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType n,
                                        uint64_t seed) const override {
        detail::check_schedule(thresholds, model().nstages, n,
                               "DynamicThresholdScheme::h1_margins_above");
        std::vector<float> margins(n, std::numeric_limits<float>::max());
        run_h1_trials(n, seed, nullptr, thresholds, min_margin, &margins);
        return margins;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType n,
                                uint64_t seed) const override {
        detail::check_schedule(thresholds, model().nstages, n,
                               "DynamicThresholdScheme::count_h1_survivors");
        return run_h1_trials(n, seed, nullptr, thresholds, 0.0F, nullptr);
    }

    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const override {
        detail::NoiseGenealogy genealogy;
        genealogy.ntrials = ntrials;
        genealogy.scores.assign(model().nstages * ntrials, 0.0F);
        genealogy.parent.assign(model().nstages * ntrials, 0U);
        genealogy.pass_rate.assign(model().nstages, 0.0);
        evaluate_impl(thresholds, ntrials, seed, true, &genealogy);
        return genealogy;
    }

    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const override {
        detail::check_schedule(base, model().nstages, ntrials,
                               "ThresholdsCpu::paired_union_audit");
        detail::check_schedule(trial, model().nstages, ntrials,
                               "ThresholdsCpu::paired_union_audit");
        detail::PairedAuditAccumulator acc(model().branching_pattern, r,
                                           w_terminal, ntrials);
        const auto n_u       = static_cast<uint32_t>(ntrials);
        const SizeType nbins = model().nbins;
        const int nthreads   = m_nthreads;
        std::vector<float> folds(ntrials * nbins, 0.0F);
        std::vector<float> generated(ntrials * nbins, 0.0F);
        std::vector<float> noise(ntrials * nbins, 0.0F);
        std::vector<float> scores(ntrials, 0.0F);

        std::vector<uint8_t> alive(ntrials, 3U);
        std::vector<uint32_t> root(ntrials);
        std::iota(root.begin(), root.end(), 0U);

        std::vector<float> next_folds(ntrials * nbins, 0.0F);
        std::vector<uint8_t> next_alive(ntrials, 0U);
        std::vector<uint32_t> next_root(ntrials, 0U);
        std::vector<uint32_t> surv_idx(ntrials, 0U);

        const auto n_items = static_cast<std::int64_t>(ntrials);
        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
        for (std::int64_t item = 0; item < n_items; ++item) {
            init_eval_fold(seed, 0U, static_cast<uint32_t>(item),
                           folds.data() +
                               (static_cast<SizeType>(item) * nbins));
        }

        float var_in = 1.0F;
        for (SizeType istage = 0; istage < model().nstages; ++istage) {
            loki::check_interrupt();
            const auto stage = static_cast<uint32_t>(istage);
            // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
            for (std::int64_t item = 0; item < n_items; ++item) {
                const auto trial_u = static_cast<uint32_t>(item);
                advance_eval_fold(
                    seed, stage, 0U, trial_u,
                    folds.data() + (static_cast<SizeType>(item) * nbins),
                    noise.data() + (static_cast<SizeType>(item) * nbins),
                    generated.data() + (static_cast<SizeType>(item) * nbins));
            }
            const float stdnoise = std::sqrt(var_in + 1.0F);
            score_folds(generated, scores, ntrials, stdnoise, istage, nthreads);

            const float th0 = base[istage];
            const float th1 = trial[istage];
            uint32_t k_u    = 0;
            for (SizeType i = 0; i < ntrials; ++i) {
                const float sc     = scores[i];
                const uint8_t pass = static_cast<uint8_t>((sc > th0 ? 1U : 0U) |
                                                          (sc > th1 ? 2U : 0U));
                const uint8_t bits = static_cast<uint8_t>(alive[i] & pass);
                alive[i]           = bits;
                if (bits != 0U) {
                    surv_idx[k_u++] = static_cast<uint32_t>(i);
                }
            }
            const SizeType k = acc.add_stage(istage, alive, root);
            if (k == 0 || istage + 1 == model().nstages) {
                break;
            }

            // Keep one copy of every union survivor in [0, k), refill [k, N)
            // i.i.d. with keyed streams matching evaluate_impl().
            for (uint32_t j = 0; j < k_u; ++j) {
                const uint32_t src = surv_idx[j];
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nbins),
                    nbins,
                    next_folds.data() + (static_cast<SizeType>(j) * nbins));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            for (uint32_t j = k_u; j < n_u; ++j) {
                const uint32_t src =
                    surv_idx[resampled_slot(seed, stage + 1U, 0U, j, k_u)];
                std::copy_n(
                    generated.data() + (static_cast<SizeType>(src) * nbins),
                    nbins,
                    next_folds.data() + (static_cast<SizeType>(j) * nbins));
                next_alive[j] = alive[src];
                next_root[j]  = root[src];
            }
            folds.swap(next_folds);
            alive.swap(next_alive);
            root.swap(next_root);
            var_in += 1.0F;
        }
        return acc.finish();
    }

    std::unique_ptr<detail::SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const override {
        return std::make_unique<detail::HostSignalBank>(
            simulate_h1_scores(n, seed), n);
    }

private:
    /// Initial fold for one evaluation trial (shared by evaluate_impl and
    /// run_h1_trials so RNG stream keys and signal bias live in one place).
    void init_eval_fold(uint64_t eval_seed,
                        uint32_t branch,
                        uint32_t trial,
                        float* dst) const {
        auto rng = math::make_keyed_pcg32(eval_seed, 0U, 0U, 0U, branch, trial);
        math::NormalSampler::generate(rng, std::span(dst, model().nbins), 0.0F,
                                      1.0F);
        if (branch == 1U) {
            for (SizeType j = 0; j < model().nbins; ++j) {
                dst[j] += model().profile[j] * model().bias_snr;
            }
        }
    }

    /// One evaluation stage update for one trial (shared by evaluate_impl and
    /// run_h1_trials).
    void advance_eval_fold(uint64_t eval_seed,
                           uint32_t stage,
                           uint32_t branch,
                           uint32_t trial,
                           const float* in,
                           float* noise_buf,
                           float* out) const {
        auto rng =
            math::make_keyed_pcg32(eval_seed, 2U, stage, 0U, branch, trial);
        math::NormalSampler::generate(rng, std::span(noise_buf, model().nbins),
                                      0.0F, 1.0F);
        const float scale = (branch == 1U) ? model().bias_snr : 0.0F;
        for (SizeType j = 0; j < model().nbins; ++j) {
            out[j] = in[j] + noise_buf[j] + (scale * model().profile[j]);
        }
    }

    /// Scores @p ntrials folds of stage @p istage.
    void score_folds(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType ntrials,
                     float stdnoise,
                     SizeType istage,
                     int nthreads) const {
        const auto& m = model();
        if (m.score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_double_scorer.score_batch(folds, scores, ntrials, stdnoise,
                                        nthreads);
        } else if (is_wlse_score_mode(m.score_mode)) {
            m_wlse_scorer.score_batch(folds, scores, ntrials, stdnoise,
                                      m.stage_tau(istage), nthreads);
        } else {
            detail::snr_boxcar_2d_max_cpu(folds, m.box_score_widths, scores,
                                          ntrials, m.nbins, stdnoise, nthreads);
        }
    }

    /// The signal trials of evaluate(), bit-identical, in small tiles that stay
    /// in the cache. Fills @p h1_scores and @p margins unless they are null.
    /// With @p thresholds a trial stops when its margin falls to @p min_margin;
    /// returns the trials whose margin is positive.
    SizeType run_h1_trials(SizeType ntrials,
                           uint64_t eval_seed,
                           std::vector<float>* h1_scores,
                           std::span<const float> thresholds,
                           float min_margin,
                           std::vector<float>* margins) const {
        loki::check_interrupt();
        constexpr SizeType kTile = 64;
        const SizeType nbins     = model().nbins;
        const SizeType nstages   = model().nstages;
        const bool prune         = !thresholds.empty();
        SizeType survivors       = 0;
        const SizeType ntiles    = (ntrials + kTile - 1) / kTile;
        const auto ntiles_s      = static_cast<std::int64_t>(ntiles);

        // NOLINTNEXTLINE(openmp-use-default-none): spans and members captured
#pragma omp parallel num_threads(m_nthreads) reduction(+ : survivors)
        {
            std::vector<float> folds(kTile * nbins);
            std::vector<float> generated(kTile * nbins);
            std::vector<float> noise(kTile * nbins);
            std::vector<float> scores(kTile);
            std::array<uint32_t, kTile> active_trial{};
            std::array<float, kTile> run_margin{};

#pragma omp for schedule(dynamic)
            for (std::int64_t tile_idx = 0; tile_idx < ntiles_s; ++tile_idx) {
                if (loki::interrupt_requested()) {
                    continue;
                }
                const SizeType base = static_cast<SizeType>(tile_idx) * kTile;
                SizeType n_act      = std::min(kTile, ntrials - base);
                for (SizeType k = 0; k < n_act; ++k) {
                    const auto trial_u = static_cast<uint32_t>(base + k);
                    active_trial[k]    = trial_u;
                    run_margin[k]      = std::numeric_limits<float>::max();
                    init_eval_fold(eval_seed, 1U, trial_u,
                                   folds.data() + (k * nbins));
                }

                float var_in = 1.0F;
                for (SizeType istage = 0; istage < nstages && n_act > 0;
                     ++istage) {
                    if (loki::interrupt_requested()) {
                        break;
                    }
                    const auto stage = static_cast<uint32_t>(istage);
                    for (SizeType k = 0; k < n_act; ++k) {
                        advance_eval_fold(eval_seed, stage, 1U, active_trial[k],
                                          folds.data() + (k * nbins),
                                          noise.data() + (k * nbins),
                                          generated.data() + (k * nbins));
                    }
                    const float stdnoise = std::sqrt(var_in + 1.0F);
                    score_folds(
                        std::span<const float>(generated).first(n_act * nbins),
                        std::span<float>(scores).first(n_act), n_act, stdnoise,
                        istage, /*nthreads=*/1);

                    if (h1_scores != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*h1_scores)[(istage * ntrials) + active_trial[k]] =
                                scores[k];
                        }
                    }
                    if (!prune) {
                        folds.swap(generated);
                    } else {
                        const float thr   = thresholds[istage];
                        SizeType next_act = 0;
                        for (SizeType k = 0; k < n_act; ++k) {
                            const float m =
                                std::min(run_margin[k], scores[k] - thr);
                            if (m <= min_margin) {
                                if (margins != nullptr) {
                                    (*margins)[active_trial[k]] = m;
                                }
                            } else {
                                active_trial[next_act] = active_trial[k];
                                run_margin[next_act]   = m;
                                std::copy_n(generated.data() + (k * nbins),
                                            nbins,
                                            folds.data() + (next_act * nbins));
                                ++next_act;
                            }
                        }
                        n_act = next_act;
                    }
                    var_in += 1.0F;
                }
                if (prune) {
                    if (margins != nullptr) {
                        for (SizeType k = 0; k < n_act; ++k) {
                            (*margins)[active_trial[k]] = run_margin[k];
                        }
                    }
                    for (SizeType k = 0; k < n_act; ++k) {
                        if (run_margin[k] > 0.0F) {
                            ++survivors;
                        }
                    }
                }
            }
        }
        loki::check_interrupt();
        return survivors;
    }

    /// evaluate(); @p h0_only skips the H1 branch (success_h1 = 1 in the
    /// states). With @p genealogy (and h0_only), the noise scores of every
    /// stage and the slot each trial continues are stored.
    std::vector<State>
    evaluate_impl(std::span<const float> thresholds,
                  SizeType ntrials,
                  uint64_t eval_seed,
                  bool h0_only,
                  detail::NoiseGenealogy* genealogy = nullptr) const {
        detail::check_schedule(thresholds, model().nstages, ntrials,
                               "DynamicThresholdScheme::evaluate");
        const auto ntrials_u     = static_cast<uint32_t>(ntrials);
        const SizeType nbins     = model().nbins;
        const uint32_t branch_hi = h0_only ? 1U : 2U;
        std::vector<float> folds(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> generated(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> noise(branch_hi * ntrials * nbins, 0.0F);
        std::vector<float> scores(branch_hi * ntrials, 0.0F);
        std::array<uint32_t, 2> n_in = {ntrials_u, ntrials_u};
        // Slot (of its stage) of every compacted H0 survivor.
        std::vector<uint32_t> order(genealogy != nullptr ? ntrials : 0);
        // Every draw comes from a stream keyed on (purpose, stage, branch,
        // trial), and the survivor compaction below stays serial, so the
        // states are identical for any thread count.
        const int nthreads = m_nthreads;
        const auto n_items = static_cast<std::int64_t>(branch_hi * ntrials);

        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
        for (std::int64_t item = 0; item < n_items; ++item) {
            const auto branch = static_cast<uint32_t>(item / ntrials_u);
            const auto trial  = static_cast<uint32_t>(item % ntrials_u);
            init_eval_fold(eval_seed, branch, trial,
                           folds.data() +
                               (static_cast<SizeType>(item) * nbins));
        }

        std::vector<State> states(model().nstages);
        State prev   = State::initial();
        float var_in = 1.0F;
        for (SizeType istage = 0; istage < model().nstages; ++istage) {
            loki::check_interrupt();
            const auto stage = static_cast<uint32_t>(istage);
            // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for num_threads(nthreads)
            for (std::int64_t item = 0; item < n_items; ++item) {
                const auto branch    = static_cast<uint32_t>(item / ntrials_u);
                const auto trial     = static_cast<uint32_t>(item % ntrials_u);
                const uint32_t nsurv = n_in[branch];
                uint32_t src         = trial;
                if (trial >= nsurv) {
                    src =
                        resampled_slot(eval_seed, stage, branch, trial, nsurv);
                }
                if (genealogy != nullptr && istage > 0) {
                    genealogy->parent[((istage - 1) * ntrials) + trial] =
                        order[src];
                }
                advance_eval_fold(
                    eval_seed, stage, branch, trial,
                    folds.data() + (((branch * ntrials) + src) * nbins),
                    noise.data() + (static_cast<SizeType>(item) * nbins),
                    generated.data() + (static_cast<SizeType>(item) * nbins));
            }
            const float stdnoise = std::sqrt(var_in + 1.0F);
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const auto branch_folds = std::span<const float>(
                    generated.data() + (branch * ntrials * nbins),
                    ntrials * nbins);
                const auto branch_scores = std::span<float>(
                    scores.data() + (branch * ntrials), ntrials);
                score_folds(branch_folds, branch_scores, ntrials, stdnoise,
                            istage, nthreads);
            }
            if (genealogy != nullptr) {
                std::copy_n(scores.data(), ntrials,
                            genealogy->scores.data() + (istage * ntrials));
            }
            std::array<uint32_t, 2> counts = {0, h0_only ? ntrials_u : 0U};
            for (uint32_t branch = 0; branch < branch_hi; ++branch) {
                const float* branch_scores = scores.data() + (branch * ntrials);
                uint32_t n                 = 0;
                for (uint32_t trial = 0; trial < ntrials_u; ++trial) {
                    if (branch_scores[trial] > thresholds[istage]) {
                        const float* src =
                            generated.data() +
                            (((branch * ntrials) + trial) * nbins);
                        float* dst =
                            folds.data() + (((branch * ntrials) + n) * nbins);
                        std::copy_n(src, nbins, dst);
                        if (genealogy != nullptr) {
                            order[n] = trial;
                        }
                        ++n;
                    }
                }
                // No H0 survivor: keep the best noise trial, counted as one
                if (branch == 0 && n == 0) {
                    const auto best = static_cast<uint32_t>(
                        std::max_element(branch_scores,
                                         branch_scores + ntrials) -
                        branch_scores);
                    std::copy_n(generated.data() + (best * nbins), nbins,
                                folds.data());
                    if (genealogy != nullptr) {
                        order[0] = best;
                    }
                    n = 1;
                }
                counts[branch] = n;
                n_in[branch]   = n;
            }
            const auto ntrials_f = static_cast<float>(ntrials);
            State const next     = prev.gen_next(
                thresholds[istage], static_cast<float>(counts[0]) / ntrials_f,
                static_cast<float>(counts[1]) / ntrials_f,
                model().branching_pattern[istage]);
            if (genealogy != nullptr) {
                genealogy->pass_rate[istage] = static_cast<double>(counts[0]) /
                                               static_cast<double>(ntrials);
            }
            states[istage] = next;
            prev           = next;
            var_in += 1.0F;
            if (counts[1] == 0) {
                break;
            }
        }
        return states;
    }

    int m_nthreads;
    detail::DtsDoubleScorer m_double_scorer;
    detail::DtsWlseScorer m_wlse_scorer;
};

} // namespace

namespace detail {
std::unique_ptr<ThresholdsEngine>
make_thresholds_cpu(const ThresholdProblem& problem,
                    std::optional<uint64_t> seed,
                    int nthreads) {
    return std::make_unique<ThresholdsCpuEngine>(
        problem, seed.value_or(std::random_device{}()), nthreads);
}
} // namespace detail

} // namespace loki::detection

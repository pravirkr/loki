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
#include "lib/detail/utils.hpp"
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
        Population noise = start_population(seed, 1, ntrials);
        // Bit 0: alive under base, bit 1: under trial. Both schedules follow
        // the survivors of either, so the draws are those of evaluate().
        std::vector<uint8_t> alive(ntrials, 3U);
        std::vector<uint32_t> root(ntrials);
        std::iota(root.begin(), root.end(), 0U);
        std::vector<uint8_t> next_alive(ntrials);
        std::vector<uint32_t> next_root(ntrials);
        std::vector<uint32_t> parent(ntrials);

        for (SizeType istage = 0; istage < model().nstages; ++istage) {
            advance_population(noise, seed, istage, parent.data());
            const float th0 = base[istage];
            const float th1 = trial[istage];
            uint32_t n      = 0;
            for (SizeType i = 0; i < ntrials; ++i) {
                const float sc     = noise.scores[i];
                const uint8_t pass = static_cast<uint8_t>((sc > th0 ? 1U : 0U) |
                                                          (sc > th1 ? 2U : 0U));
                next_alive[i] = static_cast<uint8_t>(alive[parent[i]] & pass);
                next_root[i]  = root[parent[i]];
                if (next_alive[i] != 0U) {
                    noise.survivors[n++] = static_cast<uint32_t>(i);
                }
            }
            alive.swap(next_alive);
            root.swap(next_root);
            noise.nsurvivors[0] = n;
            if (acc.add_stage(istage, alive, root) == 0) {
                break;
            }
        }
        return acc.finish();
    }

    std::unique_ptr<detail::SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const override {
        return std::make_unique<detail::HostSignalBank>(
            simulate_h1_scores(n, seed), n);
    }

private:
    /// Trials a thread simulates and scores together: few, so that their folds
    /// stay in its cache, but enough to repay the set-up of the scorer.
    SizeType tile_trials() const {
        return std::max<SizeType>(64, (SizeType{1} << 14U) / model().nbins);
    }

    /// The trials of evaluate(): those of the noise branch, then those of the
    /// signal branch.
    struct Population {
        SizeType ntrials;
        uint32_t nbranches;
        utils::UninitVector<float> folds; ///< after the last stage
        utils::UninitVector<float> next;  ///< written by the stage in progress
        std::vector<float> scores;
        /// The trials of every branch that go on, first in its row, and their
        /// number.
        std::vector<uint32_t> survivors;
        std::array<uint32_t, 2> nsurvivors;
    };

    /// Splits the trials of @p pop over the threads, always in the same way,
    /// and each share into tiles of one branch. Every thread calls
    /// @p make_body() once and the result with (branch, first trial, trials)
    /// for its tiles.
    template <typename MakeBody>
    void for_each_tile(const Population& pop, MakeBody&& make_body) const {
        const SizeType nrows = pop.nbranches * pop.ntrials;
        const SizeType tile  = tile_trials();
        // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel num_threads(m_nthreads)
        {
            auto body       = make_body();
            const auto tid  = static_cast<SizeType>(omp_get_thread_num());
            const auto nthr = static_cast<SizeType>(omp_get_num_threads());
            const auto end  = (nrows * (tid + 1)) / nthr;
            SizeType row    = (nrows * tid) / nthr;
            while (row < end && !loki::interrupt_requested()) {
                const SizeType first = row % pop.ntrials;
                const SizeType n =
                    std::min({tile, end - row, pop.ntrials - first});
                body(static_cast<uint32_t>(row / pop.ntrials), first, n);
                row += n;
            }
        }
        loki::check_interrupt();
    }

    /// @p ntrials trials per branch before the first stage: all go on.
    Population start_population(uint64_t eval_seed,
                                uint32_t nbranches,
                                SizeType ntrials) const {
        const SizeType nbins = model().nbins;
        const SizeType nrows = nbranches * ntrials;
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        Population pop{.ntrials    = ntrials,
                       .nbranches  = nbranches,
                       .folds      = utils::UninitVector<float>(nrows * nbins),
                       .next       = utils::UninitVector<float>(nrows * nbins),
                       .scores     = std::vector<float>(nrows),
                       .survivors  = std::vector<uint32_t>(nrows),
                       .nsurvivors = {ntrials_u, ntrials_u}};
        for (SizeType row = 0; row < nrows; ++row) {
            pop.survivors[row] = static_cast<uint32_t>(row % ntrials);
        }
        // Every thread touches first the pages it writes in every stage.
        for_each_tile(pop, [&] {
            return [&](uint32_t branch, SizeType first, SizeType n) {
                float* folds =
                    pop.folds.data() + (((branch * ntrials) + first) * nbins);
                for (SizeType k = 0; k < n; ++k) {
                    init_eval_fold(eval_seed, branch,
                                   static_cast<uint32_t>(first + k),
                                   folds + (k * nbins));
                }
            };
        });
        return pop;
    }

    /// Adds segment @p istage to every trial and scores it. The first trials
    /// of a branch continue its survivors in order, the others a random one;
    /// @p parent, unless null, receives the trial that every noise trial
    /// continues. Every draw comes from a stream keyed on (purpose, stage,
    /// branch, trial) and every row has one writer, so the result does not
    /// depend on the threads.
    void advance_population(Population& pop,
                            uint64_t eval_seed,
                            SizeType istage,
                            uint32_t* parent) const {
        const SizeType nbins = model().nbins;
        const SizeType tile  = tile_trials();
        const auto stage     = static_cast<uint32_t>(istage);
        const float stdnoise = std::sqrt(static_cast<float>(istage + 2));
        for_each_tile(pop, [&] {
            return [&, noise = std::vector<float>(nbins),
                    trials = std::vector<uint32_t>(tile),
                    rows   = std::vector<uint32_t>(tile)](
                       uint32_t branch, SizeType first, SizeType n) mutable {
                const SizeType base       = branch * pop.ntrials;
                const uint32_t nsurv      = pop.nsurvivors[branch];
                const uint32_t* survivors = pop.survivors.data() + base;
                for (SizeType k = 0; k < n; ++k) {
                    const auto trial = static_cast<uint32_t>(first + k);
                    const uint32_t slot =
                        trial < nsurv ? trial
                                      : resampled_slot(eval_seed, stage, branch,
                                                       trial, nsurv);
                    trials[k] = trial;
                    rows[k]   = survivors[slot];
                }
                if (parent != nullptr && branch == 0) {
                    std::copy_n(rows.data(), n, parent + first);
                }
                const std::span<float> out(
                    pop.next.data() + ((base + first) * nbins), n * nbins);
                advance_tile(
                    eval_seed, stage, branch, std::span(trials).first(n),
                    std::span(rows).first(n), pop.folds.data() + (base * nbins),
                    noise.data(), out.data());
                score_folds(out, std::span(pop.scores).subspan(base + first, n),
                            n, stdnoise, istage);
            };
        });
        pop.folds.swap(pop.next);
    }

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

    /// Adds segment @p stage to a tile: row k of @p out is trial @p trials[k],
    /// which continues row @p rows[k] of @p folds. Shared by evaluate_impl and
    /// run_h1_trials and compiled once, so that both get the same bits.
    [[gnu::noinline]] void advance_tile(uint64_t eval_seed,
                                        uint32_t stage,
                                        uint32_t branch,
                                        std::span<const uint32_t> trials,
                                        std::span<const uint32_t> rows,
                                        const float* folds,
                                        float* noise,
                                        float* out) const {
        const SizeType nbins = model().nbins;
        const float* profile = model().profile.data();
        const float scale    = (branch == 1U) ? model().bias_snr : 0.0F;
        for (SizeType k = 0; k < trials.size(); ++k) {
            auto rng = math::make_keyed_pcg32(eval_seed, 2U, stage, 0U, branch,
                                              trials[k]);
            math::NormalSampler::generate(rng, std::span(noise, nbins), 0.0F,
                                          1.0F);
            const float* in = folds + (rows[k] * nbins);
            float* dst      = out + (k * nbins);
            for (SizeType j = 0; j < nbins; ++j) {
                dst[j] = in[j] + noise[j] + (scale * profile[j]);
            }
        }
    }

    /// Scores @p ntrials folds of stage @p istage on the calling thread.
    void score_folds(std::span<const float> folds,
                     std::span<float> scores,
                     SizeType ntrials,
                     float stdnoise,
                     SizeType istage) const {
        const auto& m = model();
        if (m.score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_double_scorer.score_batch(folds, scores, ntrials, stdnoise,
                                        /*nthreads=*/1);
        } else if (is_wlse_score_mode(m.score_mode)) {
            m_wlse_scorer.score_batch(folds, scores, ntrials, stdnoise,
                                      m.stage_tau(istage), /*nthreads=*/1);
        } else {
            detail::snr_boxcar_2d_max_cpu(folds, m.box_score_widths, scores,
                                          ntrials, m.nbins, stdnoise,
                                          /*nthreads=*/1);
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
        const SizeType nbins   = model().nbins;
        const SizeType nstages = model().nstages;
        const bool prune       = !thresholds.empty();
        SizeType survivors     = 0;
        const SizeType tile    = tile_trials();
        const SizeType ntiles  = (ntrials + tile - 1) / tile;
        const auto ntiles_s    = static_cast<std::int64_t>(ntiles);

        // NOLINTNEXTLINE(openmp-use-default-none): spans and members captured
#pragma omp parallel num_threads(m_nthreads) reduction(+ : survivors)
        {
            std::vector<float> folds(tile * nbins);
            std::vector<float> generated(tile * nbins);
            std::vector<float> noise(nbins);
            std::vector<float> scores(tile);
            std::vector<uint32_t> active_trial(tile);
            std::vector<float> run_margin(tile);
            // Trial k of the tile continues in row k.
            std::vector<uint32_t> rows(tile);
            std::iota(rows.begin(), rows.end(), 0U);

#pragma omp for schedule(dynamic)
            for (std::int64_t tile_idx = 0; tile_idx < ntiles_s; ++tile_idx) {
                if (loki::interrupt_requested()) {
                    continue;
                }
                const SizeType base = static_cast<SizeType>(tile_idx) * tile;
                SizeType n_act      = std::min(tile, ntrials - base);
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
                    advance_tile(eval_seed, stage, 1U,
                                 std::span(active_trial).first(n_act), rows,
                                 folds.data(), noise.data(), generated.data());
                    const float stdnoise = std::sqrt(var_in + 1.0F);
                    score_folds(
                        std::span<const float>(generated).first(n_act * nbins),
                        std::span<float>(scores).first(n_act), n_act, stdnoise,
                        istage);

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
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        Population pop =
            start_population(eval_seed, h0_only ? 1U : 2U, ntrials);

        std::vector<State> states(model().nstages);
        State prev = State::initial();
        for (SizeType istage = 0; istage < model().nstages; ++istage) {
            advance_population(pop, eval_seed, istage,
                               genealogy != nullptr && istage > 0
                                   ? genealogy->parent.data() +
                                         ((istage - 1) * ntrials)
                                   : nullptr);
            if (genealogy != nullptr) {
                std::copy_n(pop.scores.data(), ntrials,
                            genealogy->scores.data() + (istage * ntrials));
            }
            for (uint32_t branch = 0; branch < pop.nbranches; ++branch) {
                const float* scores = pop.scores.data() + (branch * ntrials);
                uint32_t* survivors = pop.survivors.data() + (branch * ntrials);
                uint32_t n          = 0;
                for (uint32_t trial = 0; trial < ntrials_u; ++trial) {
                    if (scores[trial] > thresholds[istage]) {
                        survivors[n++] = trial;
                    }
                }
                // No H0 survivor: keep the best noise trial, counted as one
                if (branch == 0 && n == 0) {
                    survivors[0] = static_cast<uint32_t>(
                        std::max_element(scores, scores + ntrials) - scores);
                    n = 1;
                }
                pop.nsurvivors[branch] = n;
            }
            // Without the H1 branch its count stays ntrials.
            const std::array<uint32_t, 2> counts = pop.nsurvivors;
            const auto ntrials_f                 = static_cast<float>(ntrials);
            State const next                     = prev.gen_next(
                thresholds[istage], static_cast<float>(counts[0]) / ntrials_f,
                static_cast<float>(counts[1]) / ntrials_f,
                model().branching_pattern[istage]);
            if (genealogy != nullptr) {
                genealogy->pass_rate[istage] = static_cast<double>(counts[0]) /
                                               static_cast<double>(ntrials);
            }
            states[istage] = next;
            prev           = next;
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
        problem, seed ? *seed : std::random_device{}(), nthreads);
}
} // namespace detail

} // namespace loki::detection

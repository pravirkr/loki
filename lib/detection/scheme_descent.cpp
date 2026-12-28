#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/descent_samples.hpp"
#include "lib/detection/descent_starts.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"

// The design of DynamicThresholdScheme: see docs/dts.md for the method and
// its measured behaviour. Everything here is backend-neutral host code;
// the engine only simulates the samples.

namespace loki::detection::detail {

namespace {

// Salts of the samples, all derived from the engine's seed: independent of
// each other.
constexpr uint64_t kSignalDescent = 0xDE5C0001ULL;
constexpr uint64_t kNoiseDescent  = 0xDE5C1000ULL; // + pass index
constexpr uint64_t kBankPin       = 0xDE5C0002ULL;
constexpr uint64_t kBankReport    = 0xDE5C0003ULL;
constexpr uint64_t kNoiseReport   = 0xDE5C0004ULL;
constexpr uint64_t kNoiseStart    = 0xDE5C0005ULL;
constexpr uint64_t kNoiseAudit    = 0xDE5C0006ULL;
constexpr uint64_t kNoiseProp     = 0xDE5C0007ULL;
// Noise trials that compare starting schedules, and audit candidates.
constexpr SizeType kStartTrials = SizeType{1} << 12U;
// The audit accepts a challenger only with a one-sided 95 % margin, this many
// effective roots and no root with more than this share of the difference.
constexpr double kAuditKappa        = 1.645;
constexpr double kAuditMinEffRoots  = 32.0;
constexpr double kAuditMaxRootShare = 0.10;
// A move must keep every threshold this far above the genealogy's schedule.
constexpr float kMarginGuard = 0.02F;
// A set of moves is kept only if it lowers the objective by this factor.
constexpr double kAccept = 1.0 - 1e-4;

constexpr SizeType kAllBlocks = SizeType{1} << 20U;
// The default plan, coarse to fine (measured: docs/performance.md).
constexpr std::array<DescentPass, 3> kDefaultPasses = {{
    {SizeType{1} << 12U, 0.4F, 0.2F, kAllBlocks, 1},
    {SizeType{1} << 13U, 0.3F, 0.1F, 32, 1},
    {SizeType{1} << 13U, 0.2F, 0.05F, 8, 1},
}};
// Goes first when some thresholds may have to fall further than the margin of
// the first default pass lets them.
constexpr DescentPass kWidePass = {SizeType{1} << 12U, 0.8F, 0.4F, kAllBlocks,
                                   1};

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
}

/// Fraction of the trials that survive a schedule shifted by @p shift.
double fraction_above(std::span<const float> margins, float shift) {
    SizeType count = 0;
    for (const float m : margins) {
        count += m > shift ? 1 : 0;
    }
    return static_cast<double>(count) / static_cast<double>(margins.size());
}

/// Exact changes of the cost and of Pd when one block moves up or down.
struct BlockDeltas {
    std::vector<double> dc_up;
    std::vector<double> dc_dn;
    std::vector<double> dp_up;
    std::vector<double> dp_dn;
    std::vector<uint8_t> room; ///< the block can move down
};

/// Moves (+1, 0, -1 per block) chosen by the multiplier @p lam, the cost
/// paid per unit of Pd: a block rises if the cost it saves exceeds the price
/// of the Pd it loses, and falls if the Pd it gains is worth more than the
/// cost it adds. Returns the net change of Pd.
double
choose_moves(const BlockDeltas& deltas, double lam, std::vector<int>& moves) {
    double dp = 0.0;
    for (SizeType k = 0; k < moves.size(); ++k) {
        const double gain_up = -deltas.dc_up[k] + (lam * deltas.dp_up[k]);
        const double gain_dn = deltas.room[k] != 0
                                   ? (lam * deltas.dp_dn[k]) - deltas.dc_dn[k]
                                   : std::numeric_limits<double>::lowest();
        moves[k]             = 0;
        if (gain_up > 0.0 && gain_up >= gain_dn) {
            moves[k] = 1;
            dp += deltas.dp_up[k];
        } else if (gain_dn > 0.0) {
            moves[k] = -1;
            dp += deltas.dp_dn[k];
        }
    }
    return dp;
}

/// The moves at the smallest multiplier above @p lo whose net change of Pd
/// is at least @p need, by bisection from @p lam.
void bisect_moves(const BlockDeltas& deltas,
                  double lo,
                  double lam,
                  double need,
                  std::vector<int>& moves) {
    double hi = -1.0; // none found yet
    for (int i = 0; i < 60; ++i) {
        if (choose_moves(deltas, lam, moves) < need) {
            lo  = lam;
            lam = hi < 0.0 ? lam * 2.0 : 0.5 * (lo + hi);
        } else {
            hi  = lam;
            lam = 0.5 * (lo + hi);
        }
    }
    choose_moves(deltas, hi < 0.0 ? lam : hi, moves);
}

/// One design: run() goes through the steps in order, each working on the
/// current schedule m_g.
class Descent {
public:
    Descent(const ThresholdsEngine& engine,
            const ThresholdProblem& problem,
            const DescentOptions& options,
            const SolveBudget& budget,
            int nthreads)
        : m_engine(engine),
          m_options(options),
          m_budget(budget),
          m_nthreads(std::max(nthreads, 1)),
          m_branching(engine.model().branching_pattern),
          m_nstages(engine.model().nstages),
          m_free(options.pd_policy == PdPolicy::kFree),
          m_w_terminal(static_cast<double>(problem.w_terminal)),
          m_min_pd(static_cast<double>(problem.min_pd)),
          // The pin aims 2 binomial standard errors above min_pd.
          m_target(std::min(
              1.0,
              m_min_pd + (2.0 * std::sqrt(m_min_pd * (1.0 - m_min_pd) /
                                          static_cast<double>(budget.nbank))))),
          m_signal(engine.simulate_h1_scores(options.nsignal,
                                             salted(kSignalDescent)),
                   m_nstages,
                   options.nsignal) {
        // An interior Pd is one this far above the target.
        const double se = std::sqrt(m_target * (1.0 - m_target) /
                                    static_cast<double>(m_signal.size()));
        m_interior_pd =
            m_target +
            std::max(0.15 * std::min(m_target, 1.0 - m_target), 6.0 * se);
        // The last threshold never goes below the floor; the other stages
        // make up the Pd when it rests there.
        float floor = options.final_threshold;
        if (options.fap > 0.0) {
            const auto& model = engine.model();
            // Templates: every start bin of every box width.
            floor = std::max(
                floor,
                fap_threshold(options.fap, static_cast<double>(
                                               model.nbins *
                                               model.box_score_widths.size())));
        }
        m_has_floor = floor > 0.0F;
        if (m_has_floor) {
            m_floor = floor;
        }
        m_out.min_pd     = problem.min_pd;
        m_out.w_terminal = problem.w_terminal;
    }

    SchemeSolution run() {
        if (m_has_floor) {
            m_ceiling = m_signal.ceiling(m_floor);
            note("pd_ceiling", m_ceiling);
            if (m_ceiling < m_target) {
                // min_pd is above what the floor lets through.
                m_out.pd       = m_ceiling;
                m_out.delivery = Delivery::kShort;
                return std::move(m_out);
            }
        }
        if (m_options.start.empty()) {
            choose_start();
        } else {
            use_given_start();
        }
        descend();
        m_out.search_thresholds = m_g;
        m_out.search_pd         = m_signal.pd(m_g);
        m_interior              = m_free && m_out.search_pd > m_interior_pd;
        m_pinned                = pin_on_bank(m_g);
        audit_challenger();
        report();
        return std::move(m_out);
    }

private:
    enum class StartKind : uint8_t { kFlat, kSmooth, kAnalytical };

    /// A starting schedule with its cost on the start's noise sample.
    struct Start {
        std::vector<float> g;
        double cost{std::numeric_limits<double>::max()};
        double rank{std::numeric_limits<double>::max()};
        StartKind kind{StartKind::kFlat};
    };

    /// The shift that pinned a schedule on the fresh bank and its Pd there.
    struct Pinned {
        float shift{0.0F};
        double pd{0.0};
    };

    /// The state of one pass: the schedule stays above @p reference, the one
    /// its genealogy was simulated under.
    struct Pass {
        NoiseBank bank;
        std::vector<float> reference;
        float step;
        double cost; ///< of m_g on the genealogy
        double pd;   ///< of m_g on the signal sample
    };

    uint64_t salted(uint64_t salt) const {
        return derive_seed(m_engine.get_seed(), salt);
    }
    void note(const char* name, double value) {
        m_out.diagnostics.emplace_back(name, value);
    }
    /// The objective: C at the target Pd, or L = C / Pd under kFree.
    double rank(double cost, double pd) const {
        return m_free ? cost / std::max(pd, 1e-9) : cost;
    }
    double cost_on(std::span<const float> g, uint64_t salt) const {
        return total_cost(m_engine
                              .evaluate(g, kStartTrials, salted(salt),
                                        /*h0_only=*/true)
                              .back(),
                          m_w_terminal);
    }
    static bool above(std::span<const float> g, std::span<const float> ref) {
        return std::ranges::equal(g, ref, std::ranges::greater{});
    }

    /// Shifts @p g to Pd = @p pd on the signal sample. When the last
    /// threshold would go below the floor it stays there and the earlier
    /// stages shift.
    void pin(std::vector<float>& g, double pd) const {
        float& last = g.back();
        last        = std::max(last, m_floor);
        if (!m_has_floor || last > m_floor) {
            const float shift = m_signal.pin_shift(g, pd, m_nstages);
            if (last + shift >= m_floor) {
                add(g, shift, m_nstages);
                return;
            }
        }
        last = m_floor;
        add(g, m_signal.pin_shift(g, pd, m_nstages - 1), m_nstages - 1);
    }
    static void add(std::vector<float>& g, float shift, SizeType nstages) {
        for (SizeType s = 0; s < nstages; ++s) {
            g[s] += shift;
        }
    }

    // --- the start

    Start make_start(StartKind kind, double pd) const {
        Start start;
        start.kind = kind;
        switch (kind) {
        case StartKind::kFlat:
            start.g = flat_start(m_signal, pd);
            break;
        case StartKind::kSmooth:
            start.g = smooth_start(m_signal);
            break;
        case StartKind::kAnalytical:
            start.g = analytical_start(m_signal, m_branching, pd, m_w_terminal);
            if (start.g.empty()) {
                return start; // never chosen: its rank is max()
            }
            break;
        }
        pin(start.g, pd);
        start.cost = cost_on(start.g, kNoiseStart);
        start.rank = rank(start.cost, m_free ? m_signal.pd(start.g) : m_target);
        return start;
    }

    /// Starts from the cheapest of the built-in schedules.
    void choose_start() {
        Start best              = make_start(StartKind::kFlat, m_target);
        Start smooth            = make_start(StartKind::kSmooth, m_target);
        Start analytical        = make_start(StartKind::kAnalytical, m_target);
        const double cost_flat  = best.cost;
        const double rank_flat  = best.rank;
        const bool has_solution = !analytical.g.empty();
        m_analytical            = analytical.g;
        note("start_cost_ratio",
             std::min(smooth.cost, analytical.cost) / cost_flat);
        if (has_solution) {
            note("start_analytical_ratio", analytical.cost / cost_flat);
        }
        for (Start* other : {&smooth, &analytical}) {
            if (other->rank < best.rank) {
                best = std::move(*other);
            }
        }
        if (m_free) {
            raise_start(best, rank_flat);
        }
        m_g               = std::move(best.g);
        m_from_analytical = best.kind == StartKind::kAnalytical;
        m_wide_first      = best.kind == StartKind::kFlat ||
                            (m_free && m_signal.pd(m_g) > m_interior_pd);
        note("start_kind", static_cast<double>(best.kind));
    }

    /// Under kFree: replaces @p best by a start at a Pd above the target when
    /// that lowers L. Climbs a ladder of Pd values with flat schedules, refines
    /// around the best rung and tries the other shapes there. On deep,
    /// costly trees the first rung is already worse and the climb stops.
    void raise_start(Start& best, double rank_flat) const {
        const double p_max = std::min(0.995, m_ceiling);
        const double p_first =
            std::min(p_max, std::max(m_target * 1.4, m_target + 0.03));
        if (p_first <= m_target + 1e-4) {
            return;
        }
        double best_p   = p_first;
        const auto take = [&](Start&& start, double p) {
            if (start.rank >= best.rank) {
                return false;
            }
            best   = std::move(start);
            best_p = p;
            return true;
        };
        Start first = make_start(StartKind::kFlat, p_first);
        if (first.rank >= rank_flat) {
            return;
        }
        std::vector<std::pair<double, double>> rungs = {
            {m_target, rank_flat}, {p_first, first.rank}}; // (Pd, L)
        take(std::move(first), p_first);
        constexpr std::array<double, 9> kLadder = {0.14, 0.22, 0.35, 0.50, 0.65,
                                                   0.80, 0.90, 0.96, 0.995};
        for (const double rung : kLadder) {
            const double p = std::min(rung, p_max);
            if (p <= rungs.back().first + 0.01) {
                continue;
            }
            Start start = make_start(StartKind::kFlat, p);
            rungs.emplace_back(p, start.rank);
            if (!take(std::move(start), p) &&
                rungs.back().second > 1.02 * best.rank) {
                break;
            }
            if (p >= p_max - 1e-4) {
                break;
            }
        }
        // Three bisection probes between the neighbours of the best rung.
        const auto mid = std::ranges::min_element(
            rungs, {}, &std::pair<double, double>::second);
        double p_mid = mid->first;
        double p_lo  = mid != rungs.begin() ? std::prev(mid)->first : m_target;
        double p_hi =
            std::next(mid) != rungs.end() ? std::next(mid)->first : p_max;
        for (int i = 0; i < 3; ++i) {
            const double p = p_hi - p_mid > p_mid - p_lo ? 0.5 * (p_mid + p_hi)
                                                         : 0.5 * (p_lo + p_mid);
            if (std::abs(p - p_mid) < 0.005) {
                break;
            }
            if (take(make_start(StartKind::kFlat, p), p)) {
                (p < p_mid ? p_hi : p_lo) = p_mid;
                p_mid                     = p;
            } else {
                (p < p_mid ? p_lo : p_hi) = p;
            }
        }
        if (best_p > m_target + 1e-4) {
            take(make_start(StartKind::kSmooth, best_p), best_p);
            take(make_start(StartKind::kAnalytical, best_p), best_p);
        }
    }

    void use_given_start() {
        m_g = m_options.start;
        if (m_options.start_zscores) {
            for (SizeType s = 0; s < m_nstages; ++s) {
                m_g[s] = m_signal.mean()[s] - (m_g[s] * m_signal.sd()[s]);
            }
        }
        m_g.back() = std::max(m_g.back(), m_floor);
        check_start();
        // Under kFree a start above the target is a feasible interior point,
        // often the previous optimum.
        if (!m_free || m_signal.pd(m_g) < m_target) {
            pin(m_g, m_target);
            check_start();
        }
    }
    /// Finite start values can still overflow when scaled or shifted.
    void check_start() const {
        if (!std::ranges::all_of(m_g,
                                 [](float g) { return utils::is_finite(g); })) {
            throw std::invalid_argument("DynamicThresholdScheme: start gives "
                                        "thresholds that are not finite");
        }
    }

    // --- the passes

    /// Runs the given passes once each, or the default plan, whose passes run
    /// a second time when the first lowered the objective a lot.
    void descend() {
        if (!m_options.passes.empty()) {
            for (const DescentPass& pass : m_options.passes) {
                run_pass(pass);
            }
            return;
        }
        const double drop = m_free && m_wide_first ? 0.05
                            : m_from_analytical    ? 0.10
                                                   : 0.25;
        const auto run    = [&](const DescentPass& pass) {
            if (run_pass(pass) < 1.0 - drop) {
                run_pass(pass);
            }
        };
        if (m_wide_first) {
            run(kWidePass);
        }
        for (const DescentPass& pass : kDefaultPasses) {
            run(pass);
        }
    }

    /// One sweep over the block sizes of @p plan, large to small, on a new
    /// genealogy. Returns the objective after it relative to before.
    double run_pass(const DescentPass& plan) {
        auto t0                      = std::chrono::steady_clock::now();
        std::vector<float> reference = m_g;
        add(reference, -plan.margin, m_nstages);
        Pass pass{.bank      = NoiseBank(m_engine.simulate_h0_genealogy(
                                             reference, plan.ntrials,
                                             salted(kNoiseDescent + m_npasses)),
                                         m_branching, m_w_terminal),
                  .reference = std::move(reference),
                  .step      = plan.step,
                  .cost      = 0.0,
                  .pd        = m_target};
        m_seconds_noise += seconds_since(t0);
        t0 = std::chrono::steady_clock::now();
        m_signal.prepare_pass(pass.reference);
        pass.cost = pass.bank.evaluate(m_g, pass.step);
        pass.bank.accept(m_g);
        if (m_free) {
            pass.pd = m_signal.pd_active(m_g);
        }
        const double rank_begin = rank(pass.cost, pass.pd);
        if (m_free && m_nstages > 1) {
            move_blocks(pass, m_nstages); // the whole schedule: moves Pd
        }
        for (SizeType size =
                 std::bit_ceil(std::max<SizeType>(m_nstages, 2)) / 2;
             size >= 1; size /= 2) {
            if (size >= plan.min_block && size <= plan.max_block) {
                move_blocks(pass, size);
            }
        }
        m_seconds_moves += seconds_since(t0);
        ++m_npasses;
        m_out.search_c = pass.cost;
        return rank(pass.cost, pass.pd) / rank_begin;
    }

    /// Moves disjoint blocks of @p size stages by one step each, all at once,
    /// if that lowers the objective on the pass's samples.
    void move_blocks(Pass& pass, SizeType size) {
        const float d = pass.step;
        // Every other pass offsets the blocks by half a block.
        const bool offset = m_npasses % 2 == 1 && size < m_nstages;
        const auto blocks = make_blocks(m_nstages, size, offset ? size / 2 : 0);
        // The last stage moves down as far as the floor lets it.
        std::vector<float> down(m_nstages, d);
        if (m_has_floor) {
            down.back() = std::clamp(m_g.back() - m_floor, 0.0F, d);
        }
        BlockDeltas deltas;
        pass.bank.block_deltas(blocks, d, down, deltas.dc_up, deltas.dc_dn,
                               m_nthreads);
        m_signal.block_deltas(m_g, blocks, d, down, deltas.dp_up, deltas.dp_dn,
                              m_nthreads);
        double saved = 0.0;
        double lost  = 0.0;
        for (SizeType k = 0; k < blocks.size(); ++k) {
            bool room = true;
            for (SizeType s = blocks[k].a; s < blocks[k].b && room; ++s) {
                room = m_g[s] - down[s] > pass.reference[s] + kMarginGuard;
            }
            deltas.room.push_back(room ? 1 : 0);
            saved -= deltas.dc_up[k];
            lost -= deltas.dp_up[k];
        }

        // The multiplier: under kPin the one that holds Pd. Under kFree
        // C / Pd (Dinkelbach: such moves lower L), or a larger one when Pd
        // would fall below the target.
        std::vector<int> moves(blocks.size(), 0);
        const double lam_mean = saved / std::max(lost, 1e-12);
        bool pinned           = true;
        if (!m_free) {
            bisect_moves(deltas, 0.0, std::max(lam_mean, 1e-9), 0.0, moves);
        } else {
            const double lam = pass.cost / std::max(pass.pd, 1e-9);
            pinned = pass.pd + choose_moves(deltas, lam, moves) < m_target;
            if (pinned) {
                bisect_moves(deltas, lam,
                             std::max({lam * 2.0, lam_mean, lam + 1e-9}),
                             m_target - pass.pd, moves);
            }
        }
        if (std::ranges::all_of(moves, [](int move) { return move == 0; })) {
            return;
        }

        std::vector<float> candidate = m_g;
        for (SizeType k = 0; k < blocks.size(); ++k) {
            for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                candidate[s] +=
                    moves[k] > 0 ? d : (moves[k] < 0 ? -down[s] : 0.0F);
            }
        }
        candidate.back() = std::max(candidate.back(), m_floor);
        // The moves were counted one block at a time: pin what they do
        // together.
        if (!pinned) {
            pinned = above(candidate, pass.reference) &&
                     m_signal.pd_active(candidate) < m_target;
        }
        if (pinned) {
            pin(candidate, m_target);
        }
        if (!above(candidate, pass.reference)) {
            return;
        }
        const double pd   = m_free ? m_signal.pd_active(candidate) : m_target;
        const double cost = pass.bank.evaluate(candidate, d);
        if (rank(cost, pd) < kAccept * rank(pass.cost, pass.pd)) {
            pass.bank.accept(candidate);
            m_g       = std::move(candidate);
            pass.cost = cost;
            pass.pd   = pd;
            ++m_nmoves;
        } else {
            pass.bank.reject();
        }
    }

    // --- the fresh samples

    const SignalBank& pin_bank() {
        if (!m_pin_bank) {
            m_pin_bank =
                m_engine.make_signal_bank(m_budget.nbank, salted(kBankPin));
        }
        return *m_pin_bank;
    }

    /// Shifts @p g to the target on a fresh signal bank, only downwards when
    /// its Pd is interior. The floor holds as in pin().
    Pinned pin_on_bank(std::vector<float>& g) {
        const auto allowed = [&](float shift) {
            return m_interior ? std::min(0.0F, shift) : shift;
        };
        float& last = g.back();
        if (!m_has_floor || last > m_floor) {
            // Trials more than this below g rarely decide the pin, so the
            // engine may drop them early.
            constexpr float kPinCut = -0.5F;
            std::vector<float> margins =
                m_has_floor ? pin_bank().margins(g)
                            : m_engine.h1_margins_above(
                                  g, kPinCut, m_budget.nbank, salted(kBankPin));
            float shift = shift_to_target(margins, m_target);
            if (!m_has_floor && shift <= kPinCut) {
                margins = pin_bank().margins(g);
                shift   = shift_to_target(margins, m_target);
            }
            shift = allowed(shift);
            if (last + shift >= m_floor) {
                add(g, shift, m_nstages);
                return {shift, fraction_above(margins, shift)};
            }
        }
        last = m_floor;
        if (m_nstages == 1) {
            return {0.0F, fraction_above(pin_bank().margins(g), 0.0F)};
        }
        // The margins of the earlier stages, over the trials that pass the
        // floor.
        constexpr float kOpen      = std::numeric_limits<float>::lowest();
        std::vector<float> earlier = g;
        earlier.back()             = kOpen;
        std::vector<float> only_last(m_nstages, kOpen);
        only_last.back()    = m_floor;
        auto margins        = pin_bank().margins(earlier);
        const auto at_floor = pin_bank().margins(only_last);
        for (SizeType t = 0; t < margins.size(); ++t) {
            if (at_floor[t] <= 0.0F) {
                margins[t] = kOpen;
            }
        }
        float shift = allowed(shift_to_target(margins, m_target));
        if (!utils::is_finite(shift) || shift <= kOpen / 2) {
            shift = 0.0F; // too few trials pass the floor
        }
        add(g, shift, m_nstages - 1);
        return {shift, fraction_above(margins, shift)};
    }

    /// A schedule between the descent's and the analytical one (or that one
    /// itself) that is cheaper than the descent's on a small noise sample.
    /// Empty when there is none.
    std::vector<float> propose_challenger() const {
        const auto& descent           = m_out.search_thresholds;
        const double pd               = m_interior ? m_out.search_pd : m_target;
        std::vector<float> analytical = m_analytical;
        if (m_interior) {
            analytical =
                analytical_start(m_signal, m_branching, pd, m_w_terminal);
            if (analytical.empty()) {
                return {};
            }
            pin(analytical, pd);
        }
        std::vector<float> best;
        double best_rank = std::numeric_limits<double>::max();
        for (const float t : {0.25F, 0.5F, 1.0F}) {
            std::vector<float> g = analytical;
            if (t < 1.0F) {
                for (SizeType s = 0; s < m_nstages; ++s) {
                    g[s] = descent[s] + (t * (analytical[s] - descent[s]));
                }
                m_signal.pin_sd(g, pd);
                pin(g, pd);
            }
            const double r = rank(cost_on(g, kNoiseProp),
                                  m_free ? m_signal.pd(g) : m_target);
            if (!utils::is_finite(r)) {
                continue; // the cost overflowed: nothing to compare
            }
            if (r < best_rank) {
                best_rank = r;
                best      = std::move(g);
            }
        }
        if (best.empty()) {
            return {};
        }
        float max_diff = 0.0F;
        for (SizeType s = 0; s < m_nstages; ++s) {
            max_diff = std::max(max_diff, std::abs(best[s] - descent[s]));
        }
        const bool cheaper =
            best_rank < rank(cost_on(descent, kNoiseProp), m_out.search_pd);
        return max_diff >= 1e-3F && cheaper ? best : std::vector<float>{};
    }

    /// Guards against a descent that followed its own noise samples: replaces
    /// the pinned schedule by a challenger that is significantly cheaper in a
    /// paired comparison on independent noise.
    void audit_challenger() {
        if (m_analytical.empty() || m_budget.nnoise < 2) {
            return;
        }
        std::vector<float> challenger = propose_challenger();
        if (challenger.empty()) {
            return;
        }
        std::vector<float> g = challenger;
        const Pinned pinned  = pin_on_bank(g);
        if (m_interior && !(pinned.pd > 0.0 && m_pinned.pd > 0.0)) {
            return; // no ratio of Pd to weigh the costs with
        }
        const double r =
            m_interior ? pinned.pd / std::max(m_pinned.pd, 1e-9) : 1.0;
        m_audit = m_engine.paired_union_audit(
            m_g, g, r, m_w_terminal, m_budget.nnoise, salted(kNoiseAudit));
        m_audit_se =
            std::sqrt(std::max({0.0, m_audit->v_hat, m_audit->v_root}));
        m_audit_accepted = m_audit->delta + (kAuditKappa * m_audit_se) < 0.0 &&
                           m_audit->eff_roots >= kAuditMinEffRoots &&
                           m_audit->max_root_share <= kAuditMaxRootShare;
        if (m_audit_accepted) {
            m_g                     = std::move(g);
            m_pinned                = pinned;
            m_out.search_pd         = m_signal.pd(challenger);
            m_out.search_thresholds = std::move(challenger);
        }
    }

    /// Measures m_g on samples that chose nothing and fills the solution.
    void report() {
        const auto n      = static_cast<double>(m_budget.nbank);
        const double p    = static_cast<double>(m_engine.count_h1_survivors(
                                m_g, m_budget.nbank, salted(kBankReport))) /
                            n;
        m_out.pd          = p;
        m_out.pd_se       = std::sqrt(p * (1.0 - p) / n);
        m_out.pd_trials   = m_budget.nbank;
        m_out.delivery    = p >= m_min_pd         ? Delivery::kMet
                            : p >= 0.9 * m_min_pd ? Delivery::kWithinTolerance
                                                  : Delivery::kShort;
        m_out.eval_states = m_engine.evaluate(
            m_g, m_budget.nnoise, salted(kNoiseReport), /*h0_only=*/true);
        m_out.c    = total_cost(m_out.eval_states.back(), m_w_terminal);
        m_out.cost = p > 0.0 ? m_out.c / p : std::numeric_limits<double>::max();
        m_out.zscores.resize(m_nstages);
        for (SizeType s = 0; s < m_nstages; ++s) {
            m_out.zscores[s] = (m_signal.mean()[s] - m_g[s]) / m_signal.sd()[s];
        }
        if (!std::ranges::all_of(m_out.zscores,
                                 [](float z) { return utils::is_finite(z); })) {
            m_out.zscores.clear(); // nothing another design can start from
        }
        m_out.thresholds = std::move(m_g);
        note("descent_passes", static_cast<double>(m_npasses));
        note("descent_moves", static_cast<double>(m_nmoves));
        note("pin_shift", static_cast<double>(m_pinned.shift));
        note("audit_ran", m_audit ? 1.0 : 0.0);
        note("audit_accepted", m_audit_accepted ? 1.0 : 0.0);
        if (m_audit) {
            note("audit_delta", m_audit->delta);
            note("audit_se", m_audit_se);
            note("audit_eff_roots", m_audit->eff_roots);
        }
        note("seconds_noise", m_seconds_noise);
        note("seconds_moves", m_seconds_moves);
        note("seconds_total", seconds_since(m_t_start));
    }

    std::chrono::steady_clock::time_point m_t_start =
        std::chrono::steady_clock::now();
    const ThresholdsEngine& m_engine;
    const DescentOptions& m_options;
    SolveBudget m_budget;
    int m_nthreads;
    const std::vector<float>& m_branching;
    SizeType m_nstages;
    bool m_free;
    double m_w_terminal;
    double m_min_pd;
    double m_target; ///< Pd the design aims at
    double m_interior_pd{0.0};
    double m_ceiling{1.0}; ///< Pd the floor allows
    bool m_has_floor{false};
    float m_floor{std::numeric_limits<float>::lowest()};

    SignalSample m_signal;
    std::unique_ptr<SignalBank> m_pin_bank;

    std::vector<float> m_g;          ///< the current schedule
    std::vector<float> m_analytical; ///< analytical start at the target
    bool m_from_analytical{false};
    bool m_wide_first{false}; ///< the default plan begins with kWidePass
    bool m_interior{false};   ///< kFree settled well above the target
    Pinned m_pinned;

    SizeType m_npasses{0};
    SizeType m_nmoves{0};
    double m_seconds_noise{0.0};
    double m_seconds_moves{0.0};
    std::optional<PairedAuditResult> m_audit;
    double m_audit_se{0.0};
    bool m_audit_accepted{false};
    SchemeSolution m_out;
};

} // namespace

float fap_threshold(double fap, double ntemplates) {
    error_check::check(fap > 0.0 && fap < 1.0 && ntemplates >= 1.0,
                       "fap_threshold: fap must be in (0, 1)");
    // Q(x) = tail, by bisection
    const double tail = fap / ntemplates;
    double lo         = 0.0;
    double hi         = 40.0;
    for (int i = 0; i < 80; ++i) {
        const double x = 0.5 * (lo + hi);
        (0.5 * std::erfc(x / std::numbers::sqrt2) > tail ? lo : hi) = x;
    }
    return static_cast<float>(hi);
}

void validate_descent(const ThresholdProblem& problem,
                      const DescentOptions& options) {
    const auto fail = [](const std::string& what) {
        throw std::invalid_argument("DynamicThresholdScheme: " + what);
    };
    if (!utils::is_finite(problem.min_pd) || problem.min_pd <= 0.0F ||
        problem.min_pd >= 1.0F) {
        fail("min_pd must be in (0, 1)");
    }
    if (!utils::is_finite(problem.w_terminal) || problem.w_terminal < 0.0F) {
        fail("w_terminal must be finite and >= 0");
    }
    if (!utils::is_finite(options.fap) || options.fap < 0.0 ||
        options.fap >= 1.0) {
        fail("fap must be in [0, 1) (0: no floor)");
    }
    if (options.fap > 0.0 && problem.score_mode != ScoreMode::kBoxcarGlrt) {
        // fap_threshold() is the Gaussian tail of single boxcars; the other
        // scores have another noise distribution.
        fail("fap > 0 needs score_mode 'boxcar_glrt' (its noise tail is not "
             "that of '" +
             std::string(to_string(problem.score_mode)) +
             "'); set final_threshold instead");
    }
    if (!utils::is_finite(options.final_threshold) ||
        options.final_threshold < 0.0F) {
        fail("final_threshold must be finite and >= 0 (0: no floor)");
    }
    for (SizeType i = 0; i < options.passes.size(); ++i) {
        const auto& pass       = options.passes[i];
        const std::string name = "passes[" + std::to_string(i) + "]: ";
        if (pass.ntrials == 0 || pass.ntrials > kMaxSchemeTrials) {
            fail(name + "ntrials must be in [1, 2^20]");
        }
        if (!utils::is_finite(pass.margin) || pass.margin <= 0.0F) {
            fail(name + "margin must be finite and > 0");
        }
        if (!utils::is_finite(pass.step) || pass.step <= 0.0F) {
            fail(name + "step must be finite and > 0");
        }
        if (pass.step >= pass.margin) {
            fail(name + "step must be below margin");
        }
        if (pass.margin - pass.step <= kMarginGuard) {
            // A down move needs room above the reference plus the guard.
            fail(name + "margin - step must exceed 0.02 (no room for down "
                        "moves otherwise)");
        }
        if (pass.min_block == 0 || pass.min_block > pass.max_block) {
            fail(name + "need 1 <= min_block <= max_block");
        }
    }
    if (options.nsignal == 0 || options.nsignal > kMaxSchemeTrials) {
        fail("nsignal must be in [1, 2^20]");
    }
    if (!options.start.empty()) {
        const SizeType nstages = problem.branching_pattern.size();
        if (options.start.size() != nstages) {
            fail("start needs one value per stage: got " +
                 std::to_string(options.start.size()) + " for " +
                 std::to_string(nstages) + " stages");
        }
        if (!std::ranges::all_of(options.start,
                                 [](float v) { return utils::is_finite(v); })) {
            fail("start must be finite");
        }
    }
}

std::vector<float> resample_zscores(std::span<const float> zscores,
                                    SizeType nstages) {
    if (zscores.size() == nstages) {
        return {zscores.begin(), zscores.end()};
    }
    if (zscores.size() < 2 || nstages < 2) {
        return {};
    }
    std::vector<float> out(nstages);
    const double scale = static_cast<double>(zscores.size() - 1) /
                         static_cast<double>(nstages - 1);
    for (SizeType s = 0; s < nstages; ++s) {
        const double x = static_cast<double>(s) * scale;
        const auto k   = std::min(static_cast<SizeType>(x), zscores.size() - 2);
        const auto t   = static_cast<float>(x - static_cast<double>(k));
        out[s]         = zscores[k] + (t * (zscores[k + 1] - zscores[k]));
    }
    return out;
}

SchemeSolution descend_scheme(const ThresholdsEngine& engine,
                              const ThresholdProblem& problem,
                              const DescentOptions& options,
                              const SolveBudget& budget,
                              int nthreads) {
    validate_descent(problem, options);
    return Descent(engine, problem, options, budget, nthreads).run();
}

} // namespace loki::detection::detail

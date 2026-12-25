#include "loki/detection/thresholds.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/common/dispatch.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection {

namespace detail {

std::unique_ptr<ThresholdsEngine> make_thresholds_engine(
    const ThresholdProblem& problem, std::optional<uint64_t> seed, Exec exec) {
    if (exec.backend == Backend::kCPU) {
        return make_thresholds_cpu(problem, seed, exec.nthreads);
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        return make_thresholds_gpu(problem, seed, exec.device);
    }
#endif
    loki::detail::throw_unavailable("DynamicThresholdScheme", exec.backend);
}

} // namespace detail

class DynamicThresholdScheme::Impl {
public:
    Impl(const ThresholdProblem& problem,
         const DescentOptions& options,
         std::optional<uint64_t> seed,
         Exec exec)
        : m_problem(problem),
          m_options(options),
          m_nthreads(exec.nthreads) {
        // Before the engine: on a GPU it already allocates.
        detail::validate_descent(m_problem, m_options);
        m_engine = detail::make_thresholds_engine(m_problem, seed, exec);
    }

    ThresholdProblem m_problem;
    DescentOptions m_options;
    int m_nthreads; ///< host threads of the descent's bookkeeping
    std::unique_ptr<detail::ThresholdsEngine> m_engine;
    std::optional<SchemeSolution> m_solution;
};

DynamicThresholdScheme::DynamicThresholdScheme(const ThresholdProblem& problem,
                                               const DescentOptions& options,
                                               std::optional<uint64_t> seed,
                                               Exec exec)
    : m_impl(std::make_unique<Impl>(problem, options, seed, exec)) {}

DynamicThresholdScheme::~DynamicThresholdScheme() = default;
DynamicThresholdScheme::DynamicThresholdScheme(
    DynamicThresholdScheme&&) noexcept = default;
DynamicThresholdScheme&
DynamicThresholdScheme::operator=(DynamicThresholdScheme&&) noexcept = default;

SizeType DynamicThresholdScheme::get_nstages() const {
    return m_impl->m_engine->model().nstages;
}
std::vector<float> DynamicThresholdScheme::get_branching_pattern() const {
    return m_impl->m_engine->model().branching_pattern;
}
std::vector<float> DynamicThresholdScheme::get_profile() const {
    return m_impl->m_engine->model().profile;
}
std::vector<SizeType> DynamicThresholdScheme::get_box_score_widths() const {
    return m_impl->m_engine->model().box_score_widths;
}

SchemeSolution DynamicThresholdScheme::solve() {
    m_impl->m_solution = detail::descend_scheme(
        *m_impl->m_engine, m_impl->m_problem, m_impl->m_options,
        detail::SolveBudget{}, m_impl->m_nthreads);
    return *m_impl->m_solution;
}
const SchemeSolution* DynamicThresholdScheme::solution() const {
    return m_impl->m_solution ? &*m_impl->m_solution : nullptr;
}

std::vector<State>
DynamicThresholdScheme::evaluate(std::span<const float> thresholds,
                                 SizeType ntrials,
                                 std::optional<uint64_t> seed) const {
    return m_impl->m_engine->evaluate(thresholds, ntrials,
                                      seed.value_or(std::random_device{}()),
                                      /*h0_only=*/false);
}
std::vector<float>
DynamicThresholdScheme::simulate_h1_scores(SizeType ntrials,
                                           uint64_t seed) const {
    return m_impl->m_engine->simulate_h1_scores(ntrials, seed);
}

std::vector<State>
evaluate_scheme(std::span<const float> thresholds,
                std::span<const float> branching_pattern,
                float ref_ducy,
                SizeType nbins,
                SizeType ntrials,
                float snr_final,
                float ducy_max,
                float wtsp,
                std::optional<uint64_t> seed,
                ScoreMode score_mode,
                std::optional<DoubleProfileSpec> double_profile,
                float wlse_tau_scale,
                std::span<const float> wlse_priors) {
    const ThresholdProblem problem{
        .branching_pattern = {branching_pattern.begin(),
                              branching_pattern.end()},
        .ref_ducy          = ref_ducy,
        .nbins             = nbins,
        .snr_final         = snr_final,
        .ducy_max          = ducy_max,
        .wtsp              = wtsp,
        .score_mode        = score_mode,
        .double_profile    = double_profile,
        .wlse_tau_scale    = wlse_tau_scale,
        .wlse_priors       = {wlse_priors.begin(), wlse_priors.end()}};
    const auto engine =
        detail::make_thresholds_cpu(problem, seed, /*nthreads=*/1);
    return engine->evaluate(thresholds, ntrials, engine->get_seed(),
                            /*h0_only=*/false);
}

} // namespace loki::detection

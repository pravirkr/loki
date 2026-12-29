// Uses only the installed public headers, on the CPU backend: simulate and
// preprocess a series, read a TOML config, solve a threshold scheme, run the
// FFA from a shared workspace and FFT plan cache, and run an EP search.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "loki/loki.hpp"

#if defined(LOKI_ENABLE_GPU) || defined(LOKI_ENABLE_CUDA)
#error "the backend macros are private to loki"
#endif

namespace {

using namespace loki;

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

constexpr SizeType kNsamps = 1U << 14U;
constexpr double kDt       = 1.0e-3;

void run_ffa(const io::TimeSeries& series) {
    const std::vector<ParamLimit> limits = {{.min = 5.0, .max = 10.0}};
    const search::PulsarSearchConfig cfg(kNsamps, kDt, 32, 0.5, limits);
    const algorithms::FFA<float> owner(cfg, /*show_progress=*/false);
    memory::FFAWorkspace<float> workspace(owner.get_plan(), Exec::cpu());
    math::FFTManager fft_manager(Exec::cpu());
    for (int run = 0; run < 2; ++run) {
        algorithms::FFA<float> ffa(workspace, fft_manager, cfg,
                                   /*show_progress=*/false);
        std::vector<float> fold(ffa.get_plan().get_buffer_size());
        ffa.execute(series.get_ts_e(), series.get_ts_v(), fold);
        require(std::ranges::any_of(fold, [](float x) { return x != 0.0F; }),
                "the FFA fold is empty");
    }
}

void run_thresholds() {
    detection::ThresholdProblem problem;
    problem.branching_pattern = std::vector<float>(7, 1.5F);
    problem.ref_ducy          = 0.1F;
    problem.nbins             = 32;
    problem.score_mode        = detection::parse_score_mode("boxcar_glrt");
    require(problem.score_mode == detection::ScoreMode::kBoxcarGlrt,
            "unexpected score mode");
    detection::DescentOptions options;
    options.passes  = {{.ntrials = 1024}};
    options.nsignal = 1024;
    detection::DynamicThresholdScheme scheme(problem, options, 1);
    require(scheme.solve().thresholds.size() == scheme.get_nstages(),
            "the scheme has no threshold for some stage");
}

void run_ep(const io::TimeSeries& series, double freq) {
    const std::vector<ParamLimit> limits = {
        {.min = -1.0, .max = 1.0}, {.min = freq - 0.05, .max = freq + 0.05}};
    const search::EPSearchConfig cfg(
        search::FFASearchConfig(kNsamps, kDt, 32, 1.0, limits)
            .with_nsegments(8));
    const std::vector<float> thresholds(7, 1.0F);
    const auto outdir =
        std::filesystem::temp_directory_path() / "loki_consumer_ep";
    std::filesystem::remove_all(outdir);
    std::filesystem::create_directories(outdir);
    algorithms::EPMultiPassTime ep(cfg, thresholds, 1, std::nullopt, {},
                                   1U << 12U, 256, "taylor",
                                   /*show_progress=*/false);
    ep.execute(series.get_ts_e(), series.get_ts_v(), outdir, "consumer");
    require(!std::filesystem::is_empty(outdir), "the EP search wrote no file");
    std::filesystem::remove_all(outdir);
}

} // namespace

int main() {
    const auto toml = search::EPTomlConfig::from_string(
        search::EPTomlConfig::default_toml_string());
    require(toml.score_mode == detection::ScoreMode::kBoxcarGlrt,
            "unexpected default score mode");

    simulation::PulseSignalConfig signal(0.128, kDt, kNsamps, 50.0);
    auto series       = signal.generate();
    const auto report = series.preprocess({.filter_window = 1.0}, Exec::cpu());
    require(report.nsamps == kNsamps, "unexpected preprocessing report");

    run_ffa(series);
    run_thresholds();
    run_ep(series, signal.freq());

    std::printf("loki consumer OK; backends:");
    for (const auto backend : available_backends()) {
        const std::string_view name = to_string(backend);
        std::printf(" %.*s", static_cast<int>(name.size()), name.data());
    }
    std::printf("\n");
    return 0;
}

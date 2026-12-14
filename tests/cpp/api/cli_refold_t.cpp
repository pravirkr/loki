#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "loki/common/types.hpp"
#include "loki/io/preprocess.hpp"
#include "loki/io/timeseries.hpp"
#include "loki/search/provenance.hpp"
#include "loki/simulation/modulate.hpp"
#include "loki/simulation/pulse.hpp"

#include "temp_dir.hpp"

#ifndef LOKI_APP_PATH
#define LOKI_APP_PATH ""
#endif

namespace {

/// Runs the CLI with @p args; returns its exit status and output.
std::pair<int, std::string> run_cli(const std::string& args,
                                    const std::filesystem::path& log) {
    const std::string cmd = fmt::format(R"("{}" -q {} > "{}" 2>&1)",
                                        LOKI_APP_PATH, args, log.string());
    // NOLINTNEXTLINE(bugprone-command-processor): runs the built CLI on purpose
    const int status = std::system(cmd.c_str());
    std::ifstream in(log);
    return {status, std::string((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>())};
}

/// The text after `"key": ` in the first target of refold's JSON.
std::string json_field(const std::string& text, const std::string& key) {
    const auto at = text.find("\"" + key + "\": ");
    REQUIRE(at != std::string::npos);
    const auto start = at + key.size() + 4;
    return text.substr(start, text.find_first_of(",}", start) - start);
}

} // namespace

TEST_CASE("refold CLI folds parameters given as accel or fdot", "[cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir base("loki-cli-refold");
    // 2^14 samples of 1 ms, a 20 Hz pulse at 1e5 m/s^2.
    constexpr double kFreq  = 20.0;
    constexpr double kAccel = 1.0e5;
    loki::simulation::ModulatorParams mod;
    mod.acc           = kAccel;
    auto ts           = loki::simulation::PulseSignalConfig(
                            1.0 / kFreq, 1e-3, loki::SizeType{1} << 14U, 20.0, 0.1,
                            "derivative", mod, std::nullopt, 11)
                            .generate("gaussian");
    const auto series = base / "pulse.tim";
    ts.write(series);
    const auto log = base / "refold.log";

    const auto [acc_status, by_acc] =
        run_cli(fmt::format(R"(refold "{}" --f {} --acc {} -t 1 --json)",
                            series.string(), kFreq, kAccel),
                log);
    INFO(by_acc);
    REQUIRE(acc_status == 0);
    const double fd = -kFreq * kAccel / 299792458.0;
    const auto [fd_status, by_fd] =
        run_cli(fmt::format(R"(refold "{}" --f {} --fd {:.17g} -t 1 --json)",
                            series.string(), kFreq, fd),
                log);
    INFO(by_fd);
    REQUIRE(fd_status == 0);
    CHECK(json_field(by_acc, "model") == "\"taylor\"");
    CHECK(json_field(by_acc, "preprocessing").empty() == false);
    CHECK(json_field(by_fd, "snr") == json_field(by_acc, "snr"));
    CHECK(json_field(by_fd, "snr_in") == json_field(by_acc, "snr_in"));
    CHECK(std::stod(json_field(by_acc, "snr")) > 10.0);

    // Five parameters as an orbit: zero orbital terms stay a polynomial.
    const auto [circ_status, circ] = run_cli(
        fmt::format(R"(refold "{}" --f {} --acc {} --circular -t 1 --json)",
                    series.string(), kFreq, kAccel),
        log);
    INFO(circ);
    REQUIRE(circ_status == 0);
    CHECK(json_field(circ, "model") == "\"taylor\"");
    // ... and says so, which a Taylor request does not.
    CHECK(circ.find("--circular folded with the Taylor model") !=
          std::string::npos);
    CHECK(by_acc.find("--circular") == std::string::npos);

    // Candidates need a result file.
    const auto [bad_status, bad] =
        run_cli(fmt::format(R"(refold "{}" --id 3)", series.string()), log);
    CHECK(bad_status != 0);
    CHECK(bad.find("--id and --top need --result") != std::string::npos);
}

TEST_CASE("refold CLI keeps a slow pulse out of the baseline", "[cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir base("loki-cli-refold-slow");
    // A wide 0.25 Hz pulse (duty cycle 0.3, 1.2 s): the default 1 s baseline
    // window would subtract most of it (S/N 12 of 35); without a search
    // configuration the window is raised to 10 periods, as in the searches.
    auto ts           = loki::simulation::PulseSignalConfig(
                            4.0, 4e-3, loki::SizeType{1} << 16U, 30.0, 0.3, "derivative",
                            loki::simulation::ModulatorParams{}, std::nullopt, 5)
                            .generate("gaussian");
    const auto series = base / "slow.tim";
    ts.write(series);
    const auto log            = base / "refold.log";
    const auto [status, text] = run_cli(
        fmt::format(R"(refold "{}" --f 0.25 -t 1 --json)", series.string()),
        log);
    INFO(text);
    REQUIRE(status == 0);
    const auto [raw_status, raw] = run_cli(
        fmt::format(R"(refold "{}" --f 0.25 -t 1 --json --no-preprocess)",
                    series.string()),
        log);
    INFO(raw);
    REQUIRE(raw_status == 0);
    CHECK(std::stod(json_field(text, "snr")) >
          0.6 * std::stod(json_field(raw, "snr")));
}

TEST_CASE("search stores the red-noise report and refold checks it against "
          "its own fit",
          "[cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir base("loki-cli-rednoise");
    // 2^19 samples of 1 ms: white noise plus alpha = 2 red noise with a
    // 2 Hz knee (an integrated AR(1) process), which the gate whitens, and a
    // 10 Hz pulse for the search to find.
    constexpr loki::SizeType kN = loki::SizeType{1} << 19U;
    constexpr double kDt        = 1e-3;
    std::mt19937_64 rng(91);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double rho = std::exp(-2.0 * std::numbers::pi * 0.01 * kDt);
    const double w_k = 2.0 * std::numbers::pi * 2.0 * kDt;
    std::vector<float> x(kN);
    double y = 0.0;
    for (loki::SizeType i = 0; i < kN; ++i) {
        y             = (rho * y) + nd(rng);
        const bool on = (i % 100) < 5;
        x[i] =
            static_cast<float>(10.0 + nd(rng) + (w_k * y) + (on ? 0.5 : 0.0));
    }
    const auto series = base / "red.tim";
    loki::io::TimeSeries(x, std::vector<float>(kN, 1.0F), kDt).write(series);

    const auto config = [&](std::string_view name, std::string_view red) {
        const auto path = base / fmt::format("{}.toml", name);
        std::ofstream(path) << fmt::format(
            "[input]\ntimeseries = \"{}\"\n[preprocessing]\nfilter_window "
            "= 20.0\nred_noise = \"{}\"\n[search]\nf_min = 9.9\nf_max = "
            "10.1\nnbins = 64\n[performance]\nnthreads = 1\nbackend = "
            "\"cpu\"\n[output]\noutdir = \"{}\"\nprefix = \"{}\"\n",
            series.string(), red, base.path().string(), name);
        return path;
    };
    const auto on  = config("on", "power_law");
    const auto off = config("off", "off");
    const auto log = base / "run.log";
    REQUIRE(
        run_cli(fmt::format(R"(search ffa --config "{}")", on.string()), log)
            .first == 0);
    REQUIRE(
        run_cli(fmt::format(R"(search ffa --config "{}")", off.string()), log)
            .first == 0);

    const auto result = base / "on_ffa_results.h5";
    const auto stored = loki::search::read_red_noise_report(result);
    REQUIRE(stored.has_value());
    CHECK(stored->status ==
          loki::io::PreprocessReport::RedNoise::Status::kWhitened);
    CHECK(stored->model.f_knee > 0.0);
    CHECK(!stored->octave_var.empty());
    CHECK_FALSE(loki::search::read_red_noise_report(base / "off_ffa_results.h5")
                    .has_value());

    // The result file's own configuration refits the same model: no warning.
    const auto [same_status, same] =
        run_cli(fmt::format(R"(refold "{}" --result "{}" --top 1 -t 1 --json)",
                            series.string(), result.string()),
                log);
    INFO(same);
    REQUIRE(same_status == 0);
    CHECK(same.find("Red-noise whitening") == std::string::npos);
    CHECK(same.find("red noise") == std::string::npos);

    // A configuration without whitening does not see the searched series.
    const auto [diff_status, diff] = run_cli(
        fmt::format(R"(refold "{}" --result "{}" -c "{}" --top 1 -t 1 --json)",
                    series.string(), result.string(), off.string()),
        log);
    INFO(diff);
    REQUIRE(diff_status == 0);
    CHECK(diff.find("refold's preprocessing does not") != std::string::npos);
}

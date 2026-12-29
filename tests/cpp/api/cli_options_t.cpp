#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <fmt/format.h>

#include "temp_dir.hpp"

#ifndef LOKI_APP_PATH
#define LOKI_APP_PATH ""
#endif

using Catch::Matchers::ContainsSubstring;

TEST_CASE("The CLI reads its configuration and options in every form",
          "[cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir dir("loki-cli-options");
    const auto run = [&](const std::string& args) {
        const auto log = dir / "log.txt";
        // NOLINTNEXTLINE(bugprone-command-processor): runs the built CLI
        const int status = std::system(
            fmt::format(R"(cd "{}" && "{}" {} > "{}" 2>&1)",
                        dir.path().string(), LOKI_APP_PATH, args, log.string())
                .c_str());
        std::ifstream in(log);
        return std::pair{status,
                         std::string(std::istreambuf_iterator<char>(in), {})};
    };
    REQUIRE(run("simulate --period 0.007 --dt 1e-4 --nsamps 32768 --seed 1 "
                "-o sim.tim")
                .first == 0);
    std::ofstream(dir / "c.toml")
        << "[search]\nf_min = 140.0\nf_max = 141.0\nnbins = 32\n"
           "[output]\nprefix = \"from_file\"\n";

    // The attached short form, and an option value that names a subcommand.
    for (const std::string config : {"-cc.toml", "-qc c.toml"}) {
        const auto [status, text] =
            run("--log-file ep search ffa -i sim.tim " + config);
        INFO(config << "\n" << text);
        CHECK(status == 0);
        CHECK(std::filesystem::exists(dir / "from_file_ffa_results.h5"));
        std::filesystem::remove(dir / "from_file_ffa_results.h5");
    }

    // The EP template sets nsamps, tsamp and n_runs: the input's header and
    // --ref-segs replace them.
    REQUIRE(run("search ep -g ep.toml").first == 0);
    const std::string plan =
        "search ep --plan-only -c ep.toml -i sim.tim --fmin 140 --fmax 141 "
        "--acc-min -5 --acc-max 5 --nbins 32 --nsegments 8 "
        "--prune-poly-order 2 --min-pd 0.1 --ref-segs 0 --threads 1 ";
    const auto [planned, plan_text] = run(plan);
    INFO(plan_text);
    CHECK(planned == 0);
    CHECK_THAT(plan_text, ContainsSubstring("nsamps = 32768"));
    CHECK(run(plan + "--n-runs 2").first != 0);

    const auto [refolded, refold_text] = run("refold sim.tim --f 0");
    CHECK(refolded != 0);
    CHECK_THAT(refold_text, ContainsSubstring("--f must be positive"));
}

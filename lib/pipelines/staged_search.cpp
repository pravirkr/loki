#include "lib/pipelines/staged_search.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/common/interrupt.hpp"
#include "loki/pipelines/result_hooks.hpp"

namespace loki::pipelines::detail {

namespace {

/// A new directory `.loki-<algorithm>-*` in @p outdir.
std::filesystem::path
make_staging_directory(const std::filesystem::path& outdir,
                       const std::string& algorithm) {
    std::filesystem::create_directories(outdir);
    for (unsigned int attempt = 0; attempt < 100; ++attempt) {
        const auto ticks =
            std::chrono::steady_clock::now().time_since_epoch().count();
        auto staging =
            outdir / fmt::format(".loki-{}-{}-{}", algorithm, ticks, attempt);
        if (std::filesystem::create_directory(staging)) {
            return staging;
        }
    }
    throw std::runtime_error(fmt::format(
        "cannot create the staging directory of the {} search", algorithm));
}

} // namespace

void run_staged_search(
    const std::string& algorithm,
    const std::filesystem::path& outdir,
    std::string_view file_prefix,
    const ResultHooks& hooks,
    const std::function<void(const std::filesystem::path& staging)>& search,
    const std::function<void(const std::filesystem::path& spool,
                             const std::filesystem::path& output)>& publish) {
    const auto staging         = make_staging_directory(outdir, algorithm);
    const auto discard_staging = [&staging] {
        std::error_code error;
        std::filesystem::remove_all(staging, error);
    };
    try {
        search(staging);
    } catch (...) {
        // An incomplete search leaves nothing worth keeping.
        discard_staging();
        throw;
    }

    // The search finished. Name its spool and record how it was made before
    // the postprocessing, which can run out of memory or be killed.
    auto spool = staging / fmt::format("spool_{}_results.h5", algorithm);
    const auto named =
        outdir / fmt::format("{}_{}_spool.h5", file_prefix, algorithm);
    std::error_code error;
    if (std::filesystem::exists(named, error)) {
        spdlog::warn("Replacing '{}', the spool of an earlier search",
                     named.string());
    }
    std::filesystem::rename(spool, named, error);
    if (error) {
        spdlog::warn("Could not name the search spool '{}' ({}); it stays in "
                     "'{}' until it is published",
                     named.string(), error.message(), staging.string());
    } else {
        spool = named;
        discard_staging();
    }
    if (hooks.spool) {
        try {
            hooks.spool(spool);
        } catch (const std::exception& e) {
            spdlog::warn("Could not record the configuration in '{}': {}",
                         spool.string(), e.what());
        }
    }

    try {
        publish(spool, outdir / fmt::format("{}_{}_results.h5", file_prefix,
                                            algorithm));
    } catch (...) {
        const auto bytes = std::filesystem::file_size(spool, error);
        spdlog::error(
            "{} candidate postprocessing {}; the completed search is kept in "
            "'{}' ({:.1f} MB). Publish it with `loki publish '{}'` (Python: "
            "libloki.{}.publish_candidates)",
            algorithm == "ep" ? "EP" : "FFA",
            loki::interrupt_requested() ? "was interrupted" : "failed",
            spool.string(), error ? 0.0 : static_cast<double>(bytes) / 1.0e6,
            spool.string(),
            algorithm == "ep" ? "prune.EPFreqSweep" : "ffa.FFAFreqSweep");
        throw;
    }
    // Last: the result is in place.
    std::filesystem::remove(spool, error);
    discard_staging();
}

} // namespace loki::pipelines::detail

#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

#include "loki/pipelines/result_hooks.hpp"

namespace loki::pipelines::detail {

/// Runs a search that publishes candidates: @p search writes
/// `spool_<algorithm>_results.h5` in the staging directory it gets, the
/// finished file is named `<prefix>_<algorithm>_spool.h5` in @p outdir, and
/// @p publish turns it into `<prefix>_<algorithm>_results.h5`. The spool is
/// removed last, once the result is in place; if publishing fails it stays
/// for publish_candidates(). A search that fails leaves nothing behind.
/// @p algorithm is "ep" or "ffa".
void run_staged_search(
    const std::string& algorithm,
    const std::filesystem::path& outdir,
    std::string_view file_prefix,
    const ResultHooks& hooks,
    const std::function<void(const std::filesystem::path& staging)>& search,
    const std::function<void(const std::filesystem::path& spool,
                             const std::filesystem::path& output)>& publish);

} // namespace loki::pipelines::detail

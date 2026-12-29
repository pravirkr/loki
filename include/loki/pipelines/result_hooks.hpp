#pragma once

#include <filesystem>
#include <functional>

namespace loki::pipelines {

/// @brief Callbacks that add metadata (provenance, run statistics) to the
/// files of a search before it relies on them, so that a run killed at any
/// point leaves either a complete result or a spool `loki publish` accepts.
struct ResultHooks {
    /// Called with the completed search, already named
    /// `<prefix>_{ep,ffa}_spool.h5`, before its candidates are published. If
    /// it throws, the search logs a warning and publishes all the same.
    std::function<void(const std::filesystem::path&)> spool;
    /// Called with the finished result before it takes its final name. If it
    /// throws, the result is discarded and the spool is kept. Without
    /// candidate processing there is no staged file: it is called with the
    /// result in place.
    std::function<void(const std::filesystem::path&)> product;
};

} // namespace loki::pipelines

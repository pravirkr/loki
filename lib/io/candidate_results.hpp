#pragma once

#include <filesystem>
#include <functional>
#include <optional>

#include "loki/io/observation.hpp"
#include "loki/search/candidates.hpp"

namespace loki::io::detail {
/// Adds metadata to a complete result before it takes its final name.
using ResultFinalizer = std::function<void(const std::filesystem::path&)>;

/// Convert the internal FFA spool to the common schema. Publishes atomically.
/// With @p finalize, the run's provenance is the finalizer's to record: that
/// of the spool is not copied into `/search`.
void write_candidate_results(const std::filesystem::path& spool,
                             const std::filesystem::path& output,
                             const ObservationMetadata& observation,
                             const search::CandidateOptions& options,
                             const ResultFinalizer& finalize = {});

/// Read completed Taylor EP runs, then share sorting/grouping/publication.
void write_ep_candidate_results(const std::filesystem::path& spool,
                                const std::filesystem::path& output,
                                const ObservationMetadata& observation,
                                const search::CandidateOptions& options,
                                std::optional<double> snr_min   = std::nullopt,
                                const ResultFinalizer& finalize = {});
} // namespace loki::io::detail

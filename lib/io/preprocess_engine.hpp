#pragma once

/**
 * @file preprocess_engine.hpp
 * @brief Backend entry points of loki::io::preprocess. Internal.
 */

#include <memory>
#include <span>

#include "loki/io/preprocess.hpp"

namespace loki::io::detail {

/// CPU implementation, in lib/cpu/preprocess_cpu.cpp. Arguments are already
/// validated for size; @p raw may alias @p ts_e.
PreprocessReport preprocess_cpu(std::span<const float> raw,
                                double tsamp,
                                std::span<float> ts_e,
                                std::span<float> ts_v,
                                const PreprocessOptions& options,
                                int nthreads);

/// GPU implementation of the robust method, spectral zap included, in
/// lib/cuda/preprocess_cuda.cu (GPU builds only). The z-score method is
/// CPU-only; preprocess() runs it there.
PreprocessReport preprocess_gpu(std::span<const float> raw,
                                double tsamp,
                                std::span<float> ts_e,
                                std::span<float> ts_v,
                                const PreprocessOptions& options,
                                int device_id);

class RobustStages;

/// The CPU passes of the robust method on @p x (working copy, later ts_e)
/// and @p z (scratch, later ts_v), for tests of the stages.
std::unique_ptr<RobustStages> make_robust_stages_cpu(std::span<float> x,
                                                     std::span<float> z,
                                                     int nthreads,
                                                     bool exact_whiten);

/// The GPU passes of the robust method on a device copy of @p raw (kept
/// on the device), for tests of the stages. GPU builds only.
std::unique_ptr<RobustStages> make_robust_stages_gpu(std::span<const float> raw,
                                                     bool exact_whiten);

} // namespace loki::io::detail

#pragma once

#include <cstdint>

#include <cuda/std/span>
#include <cuda_runtime.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/workspace_cuda.cuh"

namespace loki::detection {

void snr_boxcar_2d_cuda_d(cuda::std::span<const float> folds,
                          cuda::std::span<const uint32_t> widths,
                          cuda::std::span<float> scores,
                          SizeType nprofiles,
                          SizeType nbins,
                          float stdnoise      = 1.0F,
                          cudaStream_t stream = nullptr);

void snr_boxcar_2d_max_cuda_d(cuda::std::span<const float> folds,
                              cuda::std::span<const uint32_t> widths,
                              cuda::std::span<float> scores,
                              SizeType nprofiles,
                              SizeType nbins,
                              float stdnoise      = 1.0F,
                              cudaStream_t stream = nullptr);

void snr_boxcar_3d_cuda_d(cuda::std::span<const float> folds,
                          cuda::std::span<const uint32_t> widths,
                          cuda::std::span<float> scores,
                          SizeType nprofiles,
                          SizeType nbins,
                          cudaStream_t stream  = nullptr,
                          ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                          float double_c2      = 0.0F);

void snr_boxcar_3d_max_cuda_d(cuda::std::span<const float> folds,
                              cuda::std::span<const uint32_t> widths,
                              cuda::std::span<float> scores,
                              SizeType nprofiles,
                              SizeType nbins,
                              cudaStream_t stream      = nullptr,
                              uint32_t* winning_widths = nullptr,
                              ScoreMode score_mode     = ScoreMode::kBoxcarGlrt,
                              float double_c2          = 0.0F);

SizeType score_and_filter_cuda_d(cuda::std::span<const float> folds,
                                 cuda::std::span<const uint32_t> widths,
                                 cuda::std::span<float> scores,
                                 cuda::std::span<uint32_t> indices_filtered,
                                 float threshold,
                                 SizeType nprofiles,
                                 SizeType nbins,
                                 cudaStream_t stream,
                                 memory::DeviceCounter& counter,
                                 float fold_scale     = 1.0F,
                                 ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                                 float double_c2      = 0.0F);

/**
 * Max boxcar S/N per profile, thresholded into @p filtered_mask; returns the
 * number passing. Every e and v value is multiplied by @p fold_scale as it is
 * loaded (the deferred 1/nbins of an unnormalized IRFFT).
 */
SizeType
score_and_filter_max_cuda_d(cuda::std::span<const float> folds,
                            cuda::std::span<const uint32_t> widths,
                            cuda::std::span<float> scores,
                            cuda::std::span<const uint8_t> validation_mask,
                            cuda::std::span<uint8_t> filtered_mask,
                            float threshold,
                            SizeType nprofiles,
                            SizeType nbins,
                            memory::CUBScratchArena& scratch_ws,
                            cudaStream_t stream,
                            float fold_scale     = 1.0F,
                            ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                            float double_c2      = 0.0F);

} // namespace loki::detection

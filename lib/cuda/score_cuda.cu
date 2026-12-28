#include "lib/cuda/score_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

#include <cub/cub.cuh>
#include <cuda/std/atomic>
#include <cuda/std/climits>
#include <cuda/std/limits>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

#include "lib/cuda/cub_helpers.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/workspace_cuda.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detail/index_limits.hpp"
#include "lib/detection/glrt_constants.hpp"
#include "lib/detection/score_engine.hpp"

namespace loki::detection {

namespace {

__device__ __forceinline__ double warp_allreduce_sum_f64(double val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFFU;
    val += __shfl_xor_sync(kFullMask, val, 16);
    val += __shfl_xor_sync(kFullMask, val, 8);
    val += __shfl_xor_sync(kFullMask, val, 4);
    val += __shfl_xor_sync(kFullMask, val, 2);
    val += __shfl_xor_sync(kFullMask, val, 1);
    return val;
}

// profile_idx * stride exceeds signed 32-bit once the fold is larger than
// 2 GiB (frequency-only FFA at nsamps 2^25). The 64-bit product matches the
// 32-bit one when the 32-bit one does not overflow.
__device__ __forceinline__ const float*
fold_profile(const float* folds, int profile_idx, int fold_stride) {
    return folds + (static_cast<size_t>(profile_idx) *
                    static_cast<size_t>(fold_stride));
}

// Flat (profile, width) index of a per-width score, formed in 64 bits:
// profile_idx * nwidths can exceed INT_MAX below the uint32 score limit.
__device__ __forceinline__ size_t width_score_index(int profile_idx,
                                                    int nwidths,
                                                    int iw) {
    return (static_cast<size_t>(profile_idx) * static_cast<size_t>(nwidths)) +
           static_cast<size_t>(iw);
}

enum class OutputMode : uint8_t {
    kMax          = 0, // Max SNR for each profile
    kMaxAndFilter = 1, // Max SNR for each profile passing the threshold and the
                       // index in unfiltered scores
    kPerWidth     = 2, // SNR for each width for each profile
    kPerWidthAndFilter = 3, // SNR for each width for each profile passing the
                            // threshold and the index in unfiltered scores
};

// Warp-level inclusive prefix sum, no shared memory (pure shuffles)
__device__ __forceinline__ float warp_inclusive_scan(float val) {
    constexpr int kWarpSize          = 32;
    constexpr unsigned int kFullMask = 0xFFFFFFFF;
    const int lane_id                = threadIdx.x & (kWarpSize - 1);
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        const float tmp =
            __shfl_up_sync(kFullMask, val, static_cast<unsigned int>(offset));
        if (lane_id >= offset)
            val += tmp;
    }
    return val;
}

// Warp-level max reduction, no shared memory
__device__ __forceinline__ float warp_reduce_max(float val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;

    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 16));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 8));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 4));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 2));
    val = fmaxf(val, __shfl_down_sync(kFullMask, val, 1));

    return val;
}

// Warp-level min reduction, no shared memory
__device__ __forceinline__ float warp_reduce_min(float val) {
    constexpr unsigned int kFullMask = 0xFFFFFFFF;

    val = fminf(val, __shfl_down_sync(kFullMask, val, 16));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 8));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 4));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 2));
    val = fminf(val, __shfl_down_sync(kFullMask, val, 1));

    return val;
}

template <OutputMode Mode>
__device__ __forceinline__ void
emit_zero_scores(int profile_idx,
                 const uint32_t* __restrict__ widths,
                 int nwidths,
                 float* __restrict__ scores,
                 uint32_t* __restrict__ indices_filtered,
                 uint32_t* nprofiles_passing,
                 float threshold,
                 uint32_t* winning_widths) {
    if constexpr (Mode == OutputMode::kMax) {
        scores[profile_idx] = 0.0F;
        if (winning_widths != nullptr) {
            winning_widths[profile_idx] = widths[0];
        }
    } else if constexpr (Mode == OutputMode::kMaxAndFilter) {
        if (0.0F >= threshold) {
            const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
            indices_filtered[idx] = static_cast<uint32_t>(profile_idx);
            scores[idx]           = 0.0F;
        }
    } else if constexpr (Mode == OutputMode::kPerWidth) {
        for (int iw = 0; iw < nwidths; ++iw) {
            scores[width_score_index(profile_idx, nwidths, iw)] = 0.0F;
        }
    } else {
        if (0.0F >= threshold) {
            for (int iw = 0; iw < nwidths; ++iw) {
                const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                indices_filtered[idx] = static_cast<uint32_t>(
                    width_score_index(profile_idx, nwidths, iw));
                scores[idx] = 0.0F;
            }
        }
    }
}

// Optimized kernel using warp strategy (Assigns one warp per profile)
template <bool Is3D, OutputMode Mode>
__global__ void
kernel_snr_boxcar_warp(const float* __restrict__ folds,
                       int nprofiles,
                       int nbins,
                       const uint32_t* __restrict__ widths,
                       int nwidths,
                       float* __restrict__ scores,
                       uint32_t* __restrict__ indices_filtered,
                       uint32_t* nprofiles_passing,
                       float threshold          = 0.0F,
                       float stdnoise           = 1.0F,
                       float fold_scale         = 1.0F,
                       uint32_t* winning_widths = nullptr,
                       float eta_floor = detail::kGlrtDefaultEtaFloor) {
    constexpr int kWarpSize   = 32;
    const int warps_per_block = static_cast<int>(blockDim.x) / kWarpSize;

    const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
    const int profile_idx =
        (static_cast<int>(blockIdx.x) * warps_per_block) + warp_id;

    if (profile_idx >= nprofiles) {
        return;
    }

    extern __shared__ float s_psum[]; // NOLINT

    const int fold_stride = (Is3D ? 2 : 1) * nbins;
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, fold_stride);
    const float* __restrict__ v_ptr = e_ptr + nbins; // only used in Is3D path

    const int num_chunks = (nbins + kWarpSize - 1) / kWarpSize;
    const int half       = nbins / 2;

    if constexpr (Is3D) {
        (void)stdnoise;
        constexpr float kInvalidLo = cuda::std::numeric_limits<float>::lowest();
        constexpr float kInvalidHi = cuda::std::numeric_limits<float>::max();
        constexpr float kValidLoThresh = kInvalidLo * 0.5F;
        constexpr float kValidHiThresh = kInvalidHi * 0.5F;

        double e_tot_lane = 0.0;
        double v_tot_lane = 0.0;
        for (int idx = lane_id; idx < nbins; idx += kWarpSize) {
            e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
            v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
        }
        const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
        const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
        if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
            if (lane_id == 0) {
                emit_zero_scores<Mode>(profile_idx, widths, nwidths, scores,
                                       indices_filtered, nprofiles_passing,
                                       threshold, winning_widths);
            }
            return;
        }
        const float mu_hat = static_cast<float>(e_tot / v_tot);
        const float vtot_f = static_cast<float>(v_tot);
        const float v_bar =
            static_cast<float>(v_tot / static_cast<double>(nbins));
        const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
        const float nb_f      = static_cast<float>(nbins);
        const float floor_base =
            fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
        const float eta_vbar = eta_floor * v_bar;

        float* s_pc     = s_psum + (warp_id * 2 * nbins);
        float* s_pd     = s_pc + nbins;
        float running_c = 0.0F;
        float running_d = 0.0F;
        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            const int idx = (chunk * kWarpSize) + lane_id;
            float c_val   = 0.0F;
            float d_val   = 0.0F;
            if (idx < nbins) {
                const float e_val = e_ptr[idx] * fold_scale;
                const float v_val = v_ptr[idx] * fold_scale;
                c_val             = fmaf(-mu_hat, v_val, e_val);
                d_val             = v_val - v_bar;
            }
            c_val = warp_inclusive_scan(c_val) + running_c;
            d_val = warp_inclusive_scan(d_val) + running_d;
            if (idx < nbins) {
                s_pc[idx] = c_val;
                s_pd[idx] = d_val;
            }
            running_c = __shfl_sync(0xFFFFFFFFU, c_val, kWarpSize - 1);
            running_d = __shfl_sync(0xFFFFFFFFU, d_val, kWarpSize - 1);
        }
        __syncwarp();

        const float tot_c  = running_c;
        const float tot_d  = running_d;
        float max_snr      = kInvalidLo;
        uint32_t max_width = widths[0];

        for (int iw = 0; iw < nwidths; ++iw) {
            const int w        = static_cast<int>(widths[iw]);
            const bool is_wide = w > half;
            const int k        = is_wide ? (nbins - w) : w;
            const float fk     = static_cast<float>(k);
            const float fnk    = nb_f - fk;
            const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
            const float fl_off = fmaxf(floor_base, fnk * eta_vbar);
            float snr          = 0.0F;
            if (!is_wide) {
                float thread_max_z = kInvalidLo;
                for (int j = lane_id; j < nbins; j += kWarpSize) {
                    const int end_idx = j + k - 1;
                    const float lo_c  = (j > 0) ? s_pc[j - 1] : 0.0F;
                    const float lo_d  = (j > 0) ? s_pd[j - 1] : 0.0F;
                    const bool wrap   = end_idx >= nbins;
                    const int hidx    = wrap ? (end_idx - nbins) : end_idx;
                    const float hi_c  = s_pc[hidx];
                    const float hi_d  = s_pd[hidx];
                    const float c_w =
                        wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                    const float d_w =
                        wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        thread_max_z  = fmaxf(thread_max_z, z);
                    }
                }
                thread_max_z = warp_reduce_max(thread_max_z);
                if (lane_id == 0) {
                    snr = (thread_max_z > kValidLoThresh) ? thread_max_z : 0.0F;
                }
            } else {
                float thread_min_z = kInvalidHi;
                for (int j = lane_id; j < nbins; j += kWarpSize) {
                    const int end_idx = j + k - 1;
                    const float lo_c  = (j > 0) ? s_pc[j - 1] : 0.0F;
                    const float lo_d  = (j > 0) ? s_pd[j - 1] : 0.0F;
                    const bool wrap   = end_idx >= nbins;
                    const int hidx    = wrap ? (end_idx - nbins) : end_idx;
                    const float hi_c  = s_pc[hidx];
                    const float hi_d  = s_pd[hidx];
                    const float c_w =
                        wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                    const float d_w =
                        wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        thread_min_z  = fminf(thread_min_z, z);
                    }
                }
                thread_min_z = warp_reduce_min(thread_min_z);
                if (lane_id == 0) {
                    snr = (thread_min_z < kValidHiThresh) ? (-thread_min_z)
                                                          : 0.0F;
                }
            }

            if (lane_id == 0) {
                if constexpr (Mode == OutputMode::kMax ||
                              Mode == OutputMode::kMaxAndFilter) {
                    if (snr > max_snr) {
                        max_width = widths[iw];
                    }
                    max_snr = fmaxf(max_snr, snr);
                } else {
                    if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                        if (snr >= threshold) {
                            const uint32_t idx =
                                atomicAdd(nprofiles_passing, 1U);
                            indices_filtered[idx] = static_cast<uint32_t>(
                                width_score_index(profile_idx, nwidths, iw));
                            scores[idx] = snr;
                        }
                    } else {
                        scores[width_score_index(profile_idx, nwidths, iw)] =
                            snr;
                    }
                }
            }
        }

        if constexpr (Mode == OutputMode::kMax ||
                      Mode == OutputMode::kMaxAndFilter) {
            if (lane_id == 0) {
                if constexpr (Mode == OutputMode::kMaxAndFilter) {
                    if (max_snr >= threshold) {
                        const uint32_t idx = atomicAdd(nprofiles_passing, 1U);
                        indices_filtered[idx] =
                            static_cast<uint32_t>(profile_idx);
                        scores[idx] = max_snr;
                    }
                } else {
                    scores[profile_idx] = max_snr;
                    if (winning_widths != nullptr) {
                        winning_widths[profile_idx] = max_width;
                    }
                }
            }
        }
    } else {
        (void)v_ptr;
        (void)fold_scale;
        (void)eta_floor;
        float* s_psum_warp       = s_psum + (warp_id * nbins);
        const float inv_stdnoise = 1.0F / stdnoise;

        // Perform warp-level inclusive prefix sum
        float running_sum = 0.0F;
        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            const int idx = (chunk * kWarpSize) + lane_id;
            // Zero-pad out-of-range lanes
            float val = (idx < nbins) ? e_ptr[idx] : 0.0F;
            // Warp-local inclusive scan
            val = warp_inclusive_scan(val);
            val += running_sum;
            if (idx < nbins) {
                s_psum_warp[idx] = val;
            }
            // Total sum up to this chunk
            running_sum = __shfl_sync(0xFFFFFFFF, val, kWarpSize - 1);
        }
        // Lanes read prefix sums that other lanes wrote: order the shared
        // stores.
        __syncwarp();

        // Find max SNR across all widths
        const float total_sum = running_sum;
        float max_snr         = cuda::std::numeric_limits<float>::lowest();
        uint32_t max_width    = widths[0];

        for (int iw = 0; iw < nwidths; ++iw) {
            const int w    = static_cast<int>(widths[iw]);
            float snr_base = 0.0F;
            if (w <= half) {
                const float h = sqrtf(static_cast<float>(nbins - w) /
                                      static_cast<float>(nbins * w));
                const float b =
                    static_cast<float>(w) * h / static_cast<float>(nbins - w);

                float thread_max_diff =
                    cuda::std::numeric_limits<float>::lowest();
                for (int j = lane_id; j < nbins; j += kWarpSize) {
                    const int end_idx    = j + w - 1;
                    const float psum_end = (j > 0) ? s_psum_warp[j - 1] : 0.0F;
                    const float psum_start =
                        (end_idx < nbins)
                            ? s_psum_warp[end_idx]
                            : total_sum + s_psum_warp[end_idx - nbins];
                    thread_max_diff =
                        fmaxf(thread_max_diff, psum_start - psum_end);
                }
                thread_max_diff = warp_reduce_max(thread_max_diff);
                if (lane_id == 0) {
                    snr_base = ((h + b) * thread_max_diff) - (b * total_sum);
                }
            } else {
                const int k   = nbins - w;
                const float h = sqrtf(static_cast<float>(nbins - k) /
                                      static_cast<float>(nbins * k));
                const float b =
                    static_cast<float>(k) * h / static_cast<float>(nbins - k);

                float thread_min_diff = cuda::std::numeric_limits<float>::max();
                for (int j = lane_id; j < nbins; j += kWarpSize) {
                    const int end_idx    = j + k - 1;
                    const float psum_end = (j > 0) ? s_psum_warp[j - 1] : 0.0F;
                    const float psum_start =
                        (end_idx < nbins)
                            ? s_psum_warp[end_idx]
                            : total_sum + s_psum_warp[end_idx - nbins];
                    thread_min_diff =
                        fminf(thread_min_diff, psum_start - psum_end);
                }
                thread_min_diff = warp_reduce_min(thread_min_diff);
                if (lane_id == 0) {
                    snr_base = (b * total_sum) - ((h + b) * thread_min_diff);
                }
            }

            if (lane_id == 0) {
                const float snr = snr_base * inv_stdnoise;
                if constexpr (Mode == OutputMode::kMax ||
                              Mode == OutputMode::kMaxAndFilter) {
                    if (snr > max_snr) {
                        max_width = widths[iw];
                    }
                    max_snr = fmaxf(max_snr, snr);
                } else {
                    if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                        if (snr >= threshold) {
                            const uint32_t idx =
                                atomicAdd(nprofiles_passing, 1U);
                            indices_filtered[idx] = static_cast<uint32_t>(
                                width_score_index(profile_idx, nwidths, iw));
                            scores[idx] = snr;
                        }
                    } else {
                        scores[width_score_index(profile_idx, nwidths, iw)] =
                            snr;
                    }
                }
            }
        }

        // Final reduction to get max SNR across all widths for this warp
        if constexpr (Mode == OutputMode::kMax ||
                      Mode == OutputMode::kMaxAndFilter) {
            if (lane_id == 0) {
                if constexpr (Mode == OutputMode::kMaxAndFilter) {
                    if (max_snr >= threshold) {
                        const uint32_t idx = atomicAdd(nprofiles_passing, 1U);
                        indices_filtered[idx] = profile_idx;
                        scores[idx]           = max_snr;
                    }
                } else {
                    scores[profile_idx] = max_snr;
                    if (winning_widths != nullptr) {
                        winning_widths[profile_idx] = max_width;
                    }
                }
            }
        }
    }
}

template <int MaxBins, int BlockThreads, bool Is3D, OutputMode Mode>
__launch_bounds__(256, 4) // Hint: Max 256 threads, min 4 blocks/SM
    __global__ void kernel_snr_boxcar_thread(
        const float* __restrict__ folds,
        int nprofiles,
        int nbins,
        const uint32_t* __restrict__ widths,
        int nwidths,
        float* __restrict__ scores,
        uint32_t* __restrict__ indices_filtered,
        uint32_t* nprofiles_passing,
        float threshold          = 0.0F,
        float stdnoise           = 1.0F,
        float fold_scale         = 1.0F,
        uint32_t* winning_widths = nullptr,
        float eta_floor          = detail::kGlrtDefaultEtaFloor) {
    const int profile_idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (profile_idx >= nprofiles) {
        return;
    }

    const int fold_stride = (Is3D ? 2 : 1) * nbins;
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, fold_stride);
    const float* __restrict__ v_ptr = e_ptr + nbins; // only used in Is3D path
    const int half                  = nbins / 2;

    if constexpr (Is3D) {
        (void)stdnoise;
        constexpr float kInvalidLo = cuda::std::numeric_limits<float>::lowest();
        constexpr float kInvalidHi = cuda::std::numeric_limits<float>::max();
        constexpr float kValidLoThresh = kInvalidLo * 0.5F;
        constexpr float kValidHiThresh = kInvalidHi * 0.5F;

        double e_tot = 0.0;
        double v_tot = 0.0;
#pragma unroll 8
        for (int i = 0; i < nbins; ++i) {
            e_tot += static_cast<double>(e_ptr[i] * fold_scale);
            v_tot += static_cast<double>(v_ptr[i] * fold_scale);
        }
        if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
            emit_zero_scores<Mode>(profile_idx, widths, nwidths, scores,
                                   indices_filtered, nprofiles_passing,
                                   threshold, winning_widths);
            return;
        }
        const float mu_hat = static_cast<float>(e_tot / v_tot);
        const float vtot_f = static_cast<float>(v_tot);
        const float v_bar =
            static_cast<float>(v_tot / static_cast<double>(nbins));
        const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
        const float nb_f      = static_cast<float>(nbins);
        const float floor_base =
            fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
        const float eta_vbar = eta_floor * v_bar;

        float pc[MaxBins + 1];
        float pd[MaxBins + 1];
        pc[0]           = 0.0F;
        pd[0]           = 0.0F;
        float running_c = 0.0F;
        float running_d = 0.0F;
#pragma unroll 8
        for (int i = 0; i < nbins; ++i) {
            const float e_val = e_ptr[i] * fold_scale;
            const float v_val = v_ptr[i] * fold_scale;
            running_c += fmaf(-mu_hat, v_val, e_val);
            running_d += v_val - v_bar;
            pc[i + 1] = running_c;
            pd[i + 1] = running_d;
        }
        const float tot_c  = running_c;
        const float tot_d  = running_d;
        float max_snr      = kInvalidLo;
        uint32_t max_width = widths[0];

#pragma unroll 1
        for (int iw = 0; iw < nwidths; ++iw) {
            const int w          = static_cast<int>(widths[iw]);
            const bool is_wide   = w > half;
            const int k          = is_wide ? (nbins - w) : w;
            const float fk       = static_cast<float>(k);
            const float fnk      = nb_f - fk;
            const float fl_w     = fmaxf(floor_base, fk * eta_vbar);
            const float fl_off   = fmaxf(floor_base, fnk * eta_vbar);
            const int wrap_start = nbins - k + 1;
            float snr;
            if (!is_wide) {
                float max_z = kInvalidLo;
                for (int j = 0; j < wrap_start; ++j) {
                    const float c_w   = pc[j + k] - pc[j];
                    const float d_w   = pd[j + k] - pd[j];
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        max_z = fmaxf(max_z,
                                      (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                    }
                }
                for (int j = wrap_start; j < nbins; ++j) {
                    const float c_w   = (tot_c - pc[j]) + pc[j + k - nbins];
                    const float d_w   = (tot_d - pd[j]) + pd[j + k - nbins];
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        max_z = fmaxf(max_z,
                                      (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                    }
                }
                snr = (max_z > kValidLoThresh) ? max_z : 0.0F;
            } else {
                float min_z = kInvalidHi;
                for (int j = 0; j < wrap_start; ++j) {
                    const float c_w   = pc[j + k] - pc[j];
                    const float d_w   = pd[j + k] - pd[j];
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        min_z = fminf(min_z,
                                      (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                    }
                }
                for (int j = wrap_start; j < nbins; ++j) {
                    const float c_w   = (tot_c - pc[j]) + pc[j + k - nbins];
                    const float d_w   = (tot_d - pd[j]) + pd[j + k - nbins];
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        min_z = fminf(min_z,
                                      (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                    }
                }
                snr = (min_z < kValidHiThresh) ? (-min_z) : 0.0F;
            }
            if constexpr (Mode == OutputMode::kMax ||
                          Mode == OutputMode::kMaxAndFilter) {
                if (snr > max_snr) {
                    max_width = widths[iw];
                }
                max_snr = fmaxf(max_snr, snr);
            } else {
                if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                    if (snr >= threshold) {
                        const uint32_t idx = atomicAdd(nprofiles_passing, 1U);
                        indices_filtered[idx] = static_cast<uint32_t>(
                            width_score_index(profile_idx, nwidths, iw));
                        scores[idx] = snr;
                    }
                } else {
                    scores[width_score_index(profile_idx, nwidths, iw)] = snr;
                }
            }
        }
        if constexpr (Mode == OutputMode::kMax ||
                      Mode == OutputMode::kMaxAndFilter) {
            if constexpr (Mode == OutputMode::kMaxAndFilter) {
                if (max_snr >= threshold) {
                    const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                    indices_filtered[idx] = static_cast<uint32_t>(profile_idx);
                    scores[idx]           = max_snr;
                }
            } else {
                scores[profile_idx] = max_snr;
                if (winning_widths != nullptr) {
                    winning_widths[profile_idx] = max_width;
                }
            }
        }
    } else {
        (void)v_ptr;
        (void)fold_scale;
        (void)eta_floor;
        // Stack allocation matches the template size exactly.
        // For MAX_BINS=64, this is just 256 bytes (likely registers).
        // Guard at index 0: window at j uses psum[j+w] - psum[j]
        float psum[MaxBins + 1];
        psum[0] = 0.0F;

        const float inv_stdnoise = 1.0F / stdnoise;

        float running = 0.0F;
#pragma unroll 8
        for (int i = 0; i < nbins; ++i) {
            running += e_ptr[i];
            psum[i + 1] = running;
        }
        const float total_sum = running;
        float max_snr         = cuda::std::numeric_limits<float>::lowest();
        uint32_t max_width    = widths[0];

// Loop over widths
#pragma unroll 1
        for (int iw = 0; iw < nwidths; ++iw) {
            const int w = static_cast<int>(widths[iw]);
            float snr_base;
            if (w <= half) {
                const float h = sqrtf(static_cast<float>(nbins - w) /
                                      static_cast<float>(nbins * w));
                const float b =
                    static_cast<float>(w) * h / static_cast<float>(nbins - w);

                float max_diff = cuda::std::numeric_limits<float>::lowest();

                // Split the sliding window loop to eliminate branch in hot path
                // wrap_start is the first j where (j + w - 1) >= nbins
                const int wrap_start = nbins - w + 1;

                // Non-wrapping part: j + w - 1 < nbins
                for (int j = 0; j < wrap_start; ++j) {
                    const float window_sum = psum[j + w] - psum[j];
                    max_diff               = fmaxf(max_diff, window_sum);
                }
                // Wrapping part: j + w - 1 >= nbins (circular wrap)
                for (int j = wrap_start; j < nbins; ++j) {
                    const float window_sum =
                        (total_sum - psum[j]) + psum[j + w - nbins];
                    max_diff = fmaxf(max_diff, window_sum);
                }
                snr_base = ((h + b) * max_diff) - (b * total_sum);
            } else {
                const int k   = nbins - w;
                const float h = sqrtf(static_cast<float>(nbins - k) /
                                      static_cast<float>(nbins * k));
                const float b =
                    static_cast<float>(k) * h / static_cast<float>(nbins - k);

                float min_diff = cuda::std::numeric_limits<float>::max();

                const int wrap_start = nbins - k + 1;
                for (int j = 0; j < wrap_start; ++j) {
                    const float window_sum = psum[j + k] - psum[j];
                    min_diff               = fminf(min_diff, window_sum);
                }
                for (int j = wrap_start; j < nbins; ++j) {
                    const float window_sum =
                        (total_sum - psum[j]) + psum[j + k - nbins];
                    min_diff = fminf(min_diff, window_sum);
                }
                snr_base = (b * total_sum) - ((h + b) * min_diff);
            }
            const float snr = snr_base * inv_stdnoise;
            if constexpr (Mode == OutputMode::kMax ||
                          Mode == OutputMode::kMaxAndFilter) {
                if (snr > max_snr) {
                    max_width = widths[iw];
                }
                max_snr = fmaxf(max_snr, snr);
            } else {
                if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                    if (snr >= threshold) {
                        const uint32_t idx = atomicAdd(nprofiles_passing, 1U);
                        indices_filtered[idx] = static_cast<uint32_t>(
                            width_score_index(profile_idx, nwidths, iw));
                        scores[idx] = snr;
                    }
                } else {
                    scores[width_score_index(profile_idx, nwidths, iw)] = snr;
                }
            }
        }
        if constexpr (Mode == OutputMode::kMax ||
                      Mode == OutputMode::kMaxAndFilter) {
            if constexpr (Mode == OutputMode::kMaxAndFilter) {
                if (max_snr >= threshold) {
                    const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                    indices_filtered[idx] = profile_idx;
                    scores[idx]           = max_snr;
                }
            } else {
                scores[profile_idx] = max_snr;
                if (winning_widths != nullptr) {
                    winning_widths[profile_idx] = max_width;
                }
            }
        }
    }
}

// Optimized kernel using warp strategy (Assigns one warp per profile)
__global__ void
kernel_snr_boxcar_filter_warp(const float* __restrict__ folds,
                              int nprofiles,
                              int nbins,
                              const uint32_t* __restrict__ widths,
                              int nwidths,
                              float* __restrict__ scores,
                              const uint8_t* __restrict__ validation_mask,
                              uint8_t* __restrict__ filtered_mask,
                              float threshold,
                              float fold_scale,
                              float eta_floor = detail::kGlrtDefaultEtaFloor) {
    constexpr int kWarpSize   = 32;
    const int warps_per_block = static_cast<int>(blockDim.x) / kWarpSize;

    const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
    const int profile_idx =
        (static_cast<int>(blockIdx.x) * warps_per_block) + warp_id;

    if (profile_idx >= nprofiles) {
        return;
    }
    if (validation_mask[profile_idx] == 0) {
        filtered_mask[profile_idx] = 0;
        return;
    }

    extern __shared__ float s_psum[]; // NOLINT

    const int fold_stride = 2 * nbins;
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, fold_stride);
    const float* __restrict__ v_ptr = e_ptr + nbins;

    const int num_chunks = (nbins + kWarpSize - 1) / kWarpSize;
    const int half       = nbins / 2;

    constexpr float kInvalidLo     = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi     = cuda::std::numeric_limits<float>::max();
    constexpr float kValidLoThresh = kInvalidLo * 0.5F;
    constexpr float kValidHiThresh = kInvalidHi * 0.5F;

    double e_tot_lane = 0.0;
    double v_tot_lane = 0.0;
    for (int idx = lane_id; idx < nbins; idx += kWarpSize) {
        e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
        v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
    }
    const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
    const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
    if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
        if (lane_id == 0) {
            scores[profile_idx]        = 0.0F;
            filtered_mask[profile_idx] = (0.0F >= threshold);
        }
        return;
    }
    const float mu_hat = static_cast<float>(e_tot / v_tot);
    const float vtot_f = static_cast<float>(v_tot);
    const float v_bar  = static_cast<float>(v_tot / static_cast<double>(nbins));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nbins);
    const float floor_base =
        fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float* s_pc     = s_psum + (warp_id * 2 * nbins);
    float* s_pd     = s_pc + nbins;
    float running_c = 0.0F;
    float running_d = 0.0F;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int idx = (chunk * kWarpSize) + lane_id;
        float c_val   = 0.0F;
        float d_val   = 0.0F;
        if (idx < nbins) {
            const float e_val = e_ptr[idx] * fold_scale;
            const float v_val = v_ptr[idx] * fold_scale;
            c_val             = fmaf(-mu_hat, v_val, e_val);
            d_val             = v_val - v_bar;
        }
        c_val = warp_inclusive_scan(c_val) + running_c;
        d_val = warp_inclusive_scan(d_val) + running_d;
        if (idx < nbins) {
            s_pc[idx] = c_val;
            s_pd[idx] = d_val;
        }
        running_c = __shfl_sync(0xFFFFFFFFU, c_val, kWarpSize - 1);
        running_d = __shfl_sync(0xFFFFFFFFU, d_val, kWarpSize - 1);
    }
    __syncwarp();

    const float tot_c = running_c;
    const float tot_d = running_d;
    float max_snr     = kInvalidLo;

    for (int iw = 0; iw < nwidths; ++iw) {
        const int w        = static_cast<int>(widths[iw]);
        const bool is_wide = w > half;
        const int k        = is_wide ? (nbins - w) : w;
        const float fk     = static_cast<float>(k);
        const float fnk    = nb_f - fk;
        const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off = fmaxf(floor_base, fnk * eta_vbar);
        if (!is_wide) {
            float thread_max_z = kInvalidLo;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                const int end_idx = j + k - 1;
                const float lo_c  = (j > 0) ? s_pc[j - 1] : 0.0F;
                const float lo_d  = (j > 0) ? s_pd[j - 1] : 0.0F;
                const bool wrap   = end_idx >= nbins;
                const int hidx    = wrap ? (end_idx - nbins) : end_idx;
                const float hi_c  = s_pc[hidx];
                const float hi_d  = s_pd[hidx];
                const float c_w =
                    wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                const float d_w =
                    wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    thread_max_z  = fmaxf(thread_max_z, z);
                }
            }
            thread_max_z = warp_reduce_max(thread_max_z);
            if (lane_id == 0) {
                const float snr =
                    (thread_max_z > kValidLoThresh) ? thread_max_z : 0.0F;
                max_snr = fmaxf(max_snr, snr);
            }
        } else {
            float thread_min_z = kInvalidHi;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                const int end_idx = j + k - 1;
                const float lo_c  = (j > 0) ? s_pc[j - 1] : 0.0F;
                const float lo_d  = (j > 0) ? s_pd[j - 1] : 0.0F;
                const bool wrap   = end_idx >= nbins;
                const int hidx    = wrap ? (end_idx - nbins) : end_idx;
                const float hi_c  = s_pc[hidx];
                const float hi_d  = s_pd[hidx];
                const float c_w =
                    wrap ? ((tot_c + hi_c) - lo_c) : (hi_c - lo_c);
                const float d_w =
                    wrap ? ((tot_d + hi_d) - lo_d) : (hi_d - lo_d);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    thread_min_z  = fminf(thread_min_z, z);
                }
            }
            thread_min_z = warp_reduce_min(thread_min_z);
            if (lane_id == 0) {
                const float snr =
                    (thread_min_z < kValidHiThresh) ? (-thread_min_z) : 0.0F;
                max_snr = fmaxf(max_snr, snr);
            }
        }
    }
    if (lane_id == 0) {
        scores[profile_idx]        = max_snr;
        filtered_mask[profile_idx] = (max_snr >= threshold);
    }
}

template <int MaxBins>
__launch_bounds__(256, 4) // Hint: Max 256 threads, min 4 blocks/SM
    __global__ void kernel_snr_boxcar_filter_thread(
        const float* __restrict__ folds,
        int nprofiles,
        int nbins,
        const uint32_t* __restrict__ widths,
        int nwidths,
        float* __restrict__ scores,
        const uint8_t* __restrict__ validation_mask,
        uint8_t* __restrict__ filtered_mask,
        float threshold,
        float fold_scale,
        float eta_floor = detail::kGlrtDefaultEtaFloor) {
    const int profile_idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (profile_idx >= nprofiles) {
        return;
    }
    if (validation_mask[profile_idx] == 0) {
        filtered_mask[profile_idx] = 0;
        return;
    }

    const int fold_stride = 2 * nbins;
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, fold_stride);
    const float* __restrict__ v_ptr = e_ptr + nbins;
    const int half                  = nbins / 2;

    constexpr float kInvalidLo     = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi     = cuda::std::numeric_limits<float>::max();
    constexpr float kValidLoThresh = kInvalidLo * 0.5F;
    constexpr float kValidHiThresh = kInvalidHi * 0.5F;

    double e_tot = 0.0;
    double v_tot = 0.0;
#pragma unroll 8
    for (int i = 0; i < nbins; ++i) {
        e_tot += static_cast<double>(e_ptr[i] * fold_scale);
        v_tot += static_cast<double>(v_ptr[i] * fold_scale);
    }
    if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
        scores[profile_idx]        = 0.0F;
        filtered_mask[profile_idx] = (0.0F >= threshold);
        return;
    }
    const float mu_hat = static_cast<float>(e_tot / v_tot);
    const float vtot_f = static_cast<float>(v_tot);
    const float v_bar  = static_cast<float>(v_tot / static_cast<double>(nbins));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nbins);
    const float floor_base =
        fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float pc[MaxBins + 1];
    float pd[MaxBins + 1];
    pc[0]           = 0.0F;
    pd[0]           = 0.0F;
    float running_c = 0.0F;
    float running_d = 0.0F;
#pragma unroll 8
    for (int i = 0; i < nbins; ++i) {
        const float e_val = e_ptr[i] * fold_scale;
        const float v_val = v_ptr[i] * fold_scale;
        running_c += fmaf(-mu_hat, v_val, e_val);
        running_d += v_val - v_bar;
        pc[i + 1] = running_c;
        pd[i + 1] = running_d;
    }
    const float tot_c = running_c;
    const float tot_d = running_d;
    float max_snr     = kInvalidLo;

#pragma unroll 1
    for (int iw = 0; iw < nwidths; ++iw) {
        const int w          = static_cast<int>(widths[iw]);
        const bool is_wide   = w > half;
        const int k          = is_wide ? (nbins - w) : w;
        const float fk       = static_cast<float>(k);
        const float fnk      = nb_f - fk;
        const float fl_w     = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off   = fmaxf(floor_base, fnk * eta_vbar);
        const int wrap_start = nbins - k + 1;
        float snr;
        if (!is_wide) {
            float max_z = kInvalidLo;
            for (int j = 0; j < wrap_start; ++j) {
                const float c_w   = pc[j + k] - pc[j];
                const float d_w   = pd[j + k] - pd[j];
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    max_z =
                        fmaxf(max_z, (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                }
            }
            for (int j = wrap_start; j < nbins; ++j) {
                const float c_w   = (tot_c - pc[j]) + pc[j + k - nbins];
                const float d_w   = (tot_d - pd[j]) + pd[j + k - nbins];
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    max_z =
                        fmaxf(max_z, (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                }
            }
            snr = (max_z > kValidLoThresh) ? max_z : 0.0F;
        } else {
            float min_z = kInvalidHi;
            for (int j = 0; j < wrap_start; ++j) {
                const float c_w   = pc[j + k] - pc[j];
                const float d_w   = pd[j + k] - pd[j];
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    min_z =
                        fminf(min_z, (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                }
            }
            for (int j = wrap_start; j < nbins; ++j) {
                const float c_w   = (tot_c - pc[j]) + pc[j + k - nbins];
                const float d_w   = (tot_d - pd[j]) + pd[j + k - nbins];
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    min_z =
                        fminf(min_z, (c_w * sqrt_vtot) * rsqrtf(v_w * v_off));
                }
            }
            snr = (min_z < kValidHiThresh) ? (-min_z) : 0.0F;
        }
        max_snr = fmaxf(max_snr, snr);
    }
    scores[profile_idx]        = max_snr;
    filtered_mask[profile_idx] = (max_snr >= threshold);
}

template <bool Is3D, OutputMode Mode>
void launch_snr_boxcar(const float* folds,
                       SizeType nprofiles,
                       SizeType nbins,
                       const uint32_t* widths,
                       SizeType nwidths,
                       float* scores,
                       uint32_t* indices_filtered,
                       uint32_t* nprofiles_passing,
                       float threshold,
                       float stdnoise,
                       float fold_scale,
                       uint32_t* winning_widths,
                       float eta_floor,
                       cudaStream_t stream) {
    error_check::check(nwidths > 0,
                       "launch_snr_boxcar: widths must not be empty");
    error_check::check(nbins > 0, "launch_snr_boxcar: nbins must be > 0");
    if (nprofiles == 0) {
        return;
    }
    constexpr SizeType kWarpSize                = 32;
    constexpr SizeType kThreadsPerBlock         = 256;
    constexpr SizeType kThreadRegimeMaxBins     = 64;
    constexpr SizeType kThreadRegimeMinProfiles = 1 << 16;

    const bool use_thread_regime = (nbins <= kThreadRegimeMaxBins) &&
                                   (nprofiles >= kThreadRegimeMinProfiles);

    if (use_thread_regime) {
        const SizeType blocks_per_grid =
            (nprofiles + kThreadsPerBlock - 1) / kThreadsPerBlock;
        const dim3 block_dim(kThreadsPerBlock);
        const dim3 grid_dim(blocks_per_grid);
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

        if (nbins <= 32) {
            kernel_snr_boxcar_thread<32, kThreadsPerBlock, Is3D, Mode>
                <<<grid_dim, block_dim, 0, stream>>>(
                    folds, static_cast<int>(nprofiles), static_cast<int>(nbins),
                    widths, static_cast<int>(nwidths), scores, indices_filtered,
                    nprofiles_passing, threshold, stdnoise, fold_scale,
                    winning_widths, eta_floor);
        } else if (nbins <= 64) {
            kernel_snr_boxcar_thread<64, kThreadsPerBlock, Is3D, Mode>
                <<<grid_dim, block_dim, 0, stream>>>(
                    folds, static_cast<int>(nprofiles), static_cast<int>(nbins),
                    widths, static_cast<int>(nwidths), scores, indices_filtered,
                    nprofiles_passing, threshold, stdnoise, fold_scale,
                    winning_widths, eta_floor);
        } else {
            throw std::runtime_error(
                "thread regime: nbins exceeds limit of 64");
        }
        cuda_utils::check_last_cuda_error(
            "kernel_snr_boxcar_thread launch failed");
        return;
    }

    constexpr SizeType kSmemFactor = Is3D ? 2U : 1U;
    const SizeType per_warp        = kSmemFactor * nbins * sizeof(float);
    const SizeType nwarps =
        std::clamp<SizeType>((48U * 1024U) / per_warp, 1, 8);
    const SizeType blocks_per_grid = (nprofiles + nwarps - 1) / nwarps;
    const SizeType shmem_size      = nwarps * per_warp;
    const dim3 block_dim(static_cast<uint32_t>(nwarps * kWarpSize));
    const dim3 grid_dim(blocks_per_grid);
    const auto kernel = kernel_snr_boxcar_warp<Is3D, Mode>;
    if (shmem_size > 48U * 1024U) {
        // Past the default limit: the opt-in limit is checked here.
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
        cuda_utils::set_kernel_dynamic_smem(kernel, shmem_size);
    } else {
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim, shmem_size);
    }
    kernel<<<grid_dim, block_dim, shmem_size, stream>>>(
        folds, static_cast<int>(nprofiles), static_cast<int>(nbins), widths,
        static_cast<int>(nwidths), scores, indices_filtered, nprofiles_passing,
        threshold, stdnoise, fold_scale, winning_widths, eta_floor);
    cuda_utils::check_last_cuda_error("kernel_snr_boxcar_warp launch failed");
}

void launch_snr_boxcar_filter(const float* folds,
                              SizeType nprofiles,
                              SizeType nbins,
                              const uint32_t* widths,
                              SizeType nwidths,
                              float* scores,
                              const uint8_t* validation_mask,
                              uint8_t* filtered_mask,
                              float threshold,
                              float fold_scale,
                              float eta_floor,
                              cudaStream_t stream) {
    error_check::check(nwidths > 0,
                       "launch_snr_boxcar_filter: widths must not be empty");
    error_check::check(nbins > 0,
                       "launch_snr_boxcar_filter: nbins must be > 0");
    if (nprofiles == 0) {
        return;
    }
    constexpr SizeType kWarpSize                = 32;
    constexpr SizeType kThreadsPerBlock         = 256;
    constexpr SizeType kThreadRegimeMaxBins     = 64;
    constexpr SizeType kThreadRegimeMinProfiles = 1 << 16;

    const bool use_thread_regime = (nbins <= kThreadRegimeMaxBins) &&
                                   (nprofiles >= kThreadRegimeMinProfiles);

    if (use_thread_regime) {
        const SizeType blocks_per_grid =
            (nprofiles + kThreadsPerBlock - 1) / kThreadsPerBlock;
        const dim3 block_dim(kThreadsPerBlock);
        const dim3 grid_dim(blocks_per_grid);
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);

        if (nbins <= 32) {
            kernel_snr_boxcar_filter_thread<32>
                <<<grid_dim, block_dim, 0, stream>>>(
                    folds, static_cast<int>(nprofiles), static_cast<int>(nbins),
                    widths, static_cast<int>(nwidths), scores, validation_mask,
                    filtered_mask, threshold, fold_scale, eta_floor);
        } else if (nbins <= 64) {
            kernel_snr_boxcar_filter_thread<64>
                <<<grid_dim, block_dim, 0, stream>>>(
                    folds, static_cast<int>(nprofiles), static_cast<int>(nbins),
                    widths, static_cast<int>(nwidths), scores, validation_mask,
                    filtered_mask, threshold, fold_scale, eta_floor);
        } else {
            throw std::runtime_error(
                "thread regime: nbins exceeds limit of 64");
        }
        cuda_utils::check_last_cuda_error(
            "kernel_snr_boxcar_filter_thread launch failed");
        return;
    }

    const SizeType per_warp = 2U * nbins * sizeof(float);
    const SizeType nwarps =
        std::clamp<SizeType>((48U * 1024U) / per_warp, 1, 8);
    const SizeType blocks_per_grid = (nprofiles + nwarps - 1) / nwarps;
    const SizeType shmem_size      = nwarps * per_warp;
    const dim3 block_dim(static_cast<uint32_t>(nwarps * kWarpSize));
    const dim3 grid_dim(blocks_per_grid);
    const auto kernel = kernel_snr_boxcar_filter_warp;
    if (shmem_size > 48U * 1024U) {
        // Past the default limit: the opt-in limit is checked here.
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
        cuda_utils::set_kernel_dynamic_smem(kernel, shmem_size);
    } else {
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim, shmem_size);
    }
    kernel<<<grid_dim, block_dim, shmem_size, stream>>>(
        folds, static_cast<int>(nprofiles), static_cast<int>(nbins), widths,
        static_cast<int>(nwidths), scores, validation_mask, filtered_mask,
        threshold, fold_scale, eta_floor);
    cuda_utils::check_last_cuda_error(
        "kernel_snr_boxcar_filter_warp launch failed");
}

__device__ __forceinline__ uint32_t double_partner_stride_device(uint32_t nbins,
                                                                 uint32_t w) {
    if (nbins < 256U) {
        return 1U;
    }
    const uint32_t a = w / 4U;
    const uint32_t b = nbins / 64U;
    const uint32_t m = (a < b) ? a : b;
    return (m > 1U) ? m : 1U;
}

__device__ __forceinline__ uint32_t double_partner_count_device(uint32_t arc,
                                                                uint32_t sp) {
    return ((arc - 1U + sp - 1U) / sp) + 1U;
}

__device__ __forceinline__ uint32_t double_partner_offset_device(uint32_t t,
                                                                 uint32_t sp,
                                                                 uint32_t arc) {
    const uint32_t o = t * sp;
    return (o < arc - 1U) ? o : (arc - 1U);
}

__device__ __forceinline__ bool
double_argmax_better(float z_a, int i_a, float z_b, int i_b) {
    if (i_a < 0) {
        return false;
    }
    if (i_b < 0) {
        return true;
    }
    return (z_a > z_b) || (z_a == z_b && i_a < i_b);
}

__device__ __forceinline__ void glrt_window_cd_warp(const float* pc,
                                                    const float* pd,
                                                    float tot_c,
                                                    float tot_d,
                                                    int nb,
                                                    int j,
                                                    int w,
                                                    float& c_w,
                                                    float& d_w) {
    const float lo_c = (j > 0) ? pc[j - 1] : 0.0F;
    const float lo_d = (j > 0) ? pd[j - 1] : 0.0F;
    const int idx    = j + w - 1;
    if (idx < nb) {
        c_w = pc[idx] - lo_c;
        d_w = pd[idx] - lo_d;
    } else {
        const int hidx = idx - nb;
        c_w            = (tot_c + pc[hidx]) - lo_c;
        d_w            = (tot_d + pd[hidx]) - lo_d;
    }
}

__device__ __forceinline__ uint32_t map_double_width_to_iw(
    const uint32_t* widths, uint32_t nwidths, uint32_t best_double_w) {
    for (uint32_t iw = 0; iw < nwidths; ++iw) {
        if (widths[iw] >= best_double_w) {
            return iw;
        }
    }
    return nwidths - 1U;
}

// Double-boxcar heteroscedastic GLRT warp scorer (one warp per profile,
// reusing 2 * nbins floats of shared memory for P_c and P_d, 0 extra smem).
template <OutputMode Mode>
__global__ void
kernel_snr_boxcar_double_warp(const float* __restrict__ folds,
                              int nprofiles,
                              int nbins,
                              const uint32_t* __restrict__ widths,
                              int nwidths,
                              float* __restrict__ scores,
                              uint32_t* __restrict__ indices_filtered,
                              uint32_t* nprofiles_passing,
                              float threshold,
                              float fold_scale,
                              uint32_t* winning_widths,
                              float double_c2,
                              float eta_floor = detail::kGlrtDefaultEtaFloor) {
    constexpr int kWarpSize     = 32;
    constexpr float kInvalidLo  = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi  = cuda::std::numeric_limits<float>::max();
    constexpr uint32_t kMaskCap = 64U;
    (void)indices_filtered;
    (void)nprofiles_passing;
    (void)threshold;
    (void)winning_widths;
    const int warps_per_block = static_cast<int>(blockDim.x) / kWarpSize;
    const int warp_id         = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id         = static_cast<int>(threadIdx.x) % kWarpSize;
    const int profile_idx =
        (static_cast<int>(blockIdx.x) * warps_per_block) + warp_id;
    if (profile_idx >= nprofiles) {
        return;
    }

    extern __shared__ float s_psum[]; // NOLINT
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, 2 * nbins);
    const float* __restrict__ v_ptr = e_ptr + nbins;

    double e_tot_lane = 0.0;
    double v_tot_lane = 0.0;
    for (int idx = lane_id; idx < nbins; idx += kWarpSize) {
        e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
        v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
    }
    const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
    const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
    if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
        if (lane_id == 0) {
            emit_zero_scores<Mode>(profile_idx, widths, nwidths, scores,
                                   indices_filtered, nprofiles_passing,
                                   threshold, winning_widths);
        }
        return;
    }

    const float mu_hat = static_cast<float>(e_tot / v_tot);
    const float vtot_f = static_cast<float>(v_tot);
    const float v_bar  = static_cast<float>(v_tot / static_cast<double>(nbins));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nbins);
    const float floor_base =
        fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float* s_pc          = s_psum + (warp_id * 2 * nbins);
    float* s_pd          = s_pc + nbins;
    const int num_chunks = (nbins + kWarpSize - 1) / kWarpSize;
    float running_c      = 0.0F;
    float running_d      = 0.0F;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int idx = (chunk * kWarpSize) + lane_id;
        float c_val   = 0.0F;
        float d_val   = 0.0F;
        if (idx < nbins) {
            const float e_val = e_ptr[idx] * fold_scale;
            const float v_val = v_ptr[idx] * fold_scale;
            c_val             = fmaf(-mu_hat, v_val, e_val);
            d_val             = v_val - v_bar;
        }
        c_val = warp_inclusive_scan(c_val) + running_c;
        d_val = warp_inclusive_scan(d_val) + running_d;
        if (idx < nbins) {
            s_pc[idx] = c_val;
            s_pd[idx] = d_val;
        }
        running_c = __shfl_sync(0xFFFFFFFFU, c_val, kWarpSize - 1);
        running_d = __shfl_sync(0xFFFFFFFFU, d_val, kWarpSize - 1);
    }
    __syncwarp();

    const float tot_c      = running_c;
    const float tot_d      = running_d;
    const int half         = nbins / 2;
    const uint32_t def_w   = widths[0];
    float best_z1          = kInvalidLo;
    uint32_t w_best1       = def_w;
    bool has_z1            = false;
    float best_s2          = 0.0F;
    uint32_t best_double_w = def_w;

    [[maybe_unused]] uint64_t pass_mask = 0ULL;
    [[maybe_unused]] int any_high_pass  = 0;
    [[maybe_unused]] float
        single_snr[Mode == OutputMode::kPerWidthAndFilter ? kMaskCap : 1U];

    for (int iw = 0; iw < nwidths; ++iw) {
        const int w        = static_cast<int>(widths[iw]);
        const bool is_wide = w > half;
        const int k        = is_wide ? (nbins - w) : w;
        const float fk     = static_cast<float>(k);
        const float fnk    = nb_f - fk;
        const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off = fmaxf(floor_base, fnk * eta_vbar);

        if (!is_wide) {
            float lane_max_z = kInvalidLo;
            int lane_best_i  = -1;
            float lane_c     = 0.0F;
            float lane_v     = 0.0F;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                float c_w;
                float d_w;
                glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k, c_w,
                                    d_w);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    if (lane_best_i < 0 || z > lane_max_z) {
                        lane_max_z  = z;
                        lane_best_i = j;
                        lane_c      = c_w;
                        lane_v      = v_w;
                    }
                }
            }
            float max_z = lane_max_z;
            int best_i  = lane_best_i;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float oz = __shfl_xor_sync(0xFFFFFFFFU, max_z, offset);
                const int oi   = __shfl_xor_sync(0xFFFFFFFFU, best_i, offset);
                if (double_argmax_better(oz, oi, max_z, best_i)) {
                    max_z  = oz;
                    best_i = oi;
                }
            }
            if (best_i < 0) {
                if (lane_id == 0) {
                    if constexpr (Mode == OutputMode::kPerWidth) {
                        scores[(static_cast<size_t>(profile_idx) *
                                static_cast<size_t>(nwidths)) +
                               static_cast<size_t>(iw)] = 0.0F;
                    } else if constexpr (Mode ==
                                         OutputMode::kPerWidthAndFilter) {
                        if (0.0F >= threshold) {
                            if (static_cast<uint32_t>(iw) < kMaskCap) {
                                pass_mask |=
                                    (1ULL << static_cast<uint32_t>(iw));
                                single_snr[iw] = 0.0F;
                            } else {
                                any_high_pass = 1;
                            }
                        }
                    }
                }
                continue;
            }
            const int win_lane = best_i & 31;
            const float c1     = __shfl_sync(0xFFFFFFFFU, lane_c, win_lane);
            const float v1     = __shfl_sync(0xFFFFFFFFU, lane_v, win_lane);
            if (lane_id == 0) {
                if (!has_z1 || max_z > best_z1) {
                    best_z1 = max_z;
                    w_best1 = widths[iw];
                    has_z1  = true;
                }
                if constexpr (Mode == OutputMode::kPerWidth) {
                    scores[(static_cast<size_t>(profile_idx) *
                            static_cast<size_t>(nwidths)) +
                           static_cast<size_t>(iw)] = max_z;
                } else if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                    if (max_z >= threshold) {
                        if (static_cast<uint32_t>(iw) < kMaskCap) {
                            pass_mask |= (1ULL << static_cast<uint32_t>(iw));
                            single_snr[iw] = max_z;
                        } else {
                            any_high_pass = 1;
                        }
                    }
                }
            }
            if ((2 * k) <= half && v1 > fl_w) {
                const uint32_t sp = double_partner_stride_device(
                    static_cast<uint32_t>(nbins), static_cast<uint32_t>(k));
                const int arc = nbins - (2 * k) + 1;
                const float fl_0 =
                    fmaxf(floor_base, (nb_f - (2.0F * fk)) * eta_vbar);
                const float c1_term = (c1 * c1) / v1;
                const uint32_t npart =
                    double_partner_count_device(static_cast<uint32_t>(arc), sp);
                float lane_best_s2 = 0.0F;
                for (uint32_t t = static_cast<uint32_t>(lane_id); t < npart;
                     t += static_cast<uint32_t>(kWarpSize)) {
                    const int offs =
                        static_cast<int>(double_partner_offset_device(
                            t, sp, static_cast<uint32_t>(arc)));
                    int j = best_i + k + offs;
                    if (j >= nbins) {
                        j -= nbins;
                    }
                    if (j >= nbins) {
                        j -= nbins;
                    }
                    float c2_sum;
                    float d2;
                    glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k,
                                        c2_sum, d2);
                    const float v2 = fmaf(fk, v_bar, d2);
                    const float v0 = (vtot_f - v1) - v2;
                    if (v2 > fl_w && v0 > fl_0) {
                        const float csum = c1 + c2_sum;
                        if (fmaf(c1, v0, csum * v1) > 0.0F &&
                            fmaf(c2_sum, v0, csum * v2) > 0.0F) {
                            const float s2 = c1_term +
                                             ((c2_sum * c2_sum) / v2) +
                                             ((csum * csum) / v0);
                            lane_best_s2   = fmaxf(lane_best_s2, s2);
                        }
                    }
                }
                const float w_s2 = warp_reduce_max(lane_best_s2);
                if (lane_id == 0 && w_s2 > best_s2) {
                    best_s2       = w_s2;
                    best_double_w = static_cast<uint32_t>(2 * k);
                }
            }
        } else {
            float lane_min_z = kInvalidHi;
            int lane_any     = 0;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                float c_w;
                float d_w;
                glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k, c_w,
                                    d_w);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    lane_min_z    = fminf(lane_min_z, z);
                    lane_any      = 1;
                }
            }
            const bool valid_any = (__any_sync(0xFFFFFFFFU, lane_any) != 0);
            if (!valid_any) {
                if (lane_id == 0) {
                    if constexpr (Mode == OutputMode::kPerWidth) {
                        scores[(static_cast<size_t>(profile_idx) *
                                static_cast<size_t>(nwidths)) +
                               static_cast<size_t>(iw)] = 0.0F;
                    } else if constexpr (Mode ==
                                         OutputMode::kPerWidthAndFilter) {
                        if (0.0F >= threshold) {
                            if (static_cast<uint32_t>(iw) < kMaskCap) {
                                pass_mask |=
                                    (1ULL << static_cast<uint32_t>(iw));
                                single_snr[iw] = 0.0F;
                            } else {
                                any_high_pass = 1;
                            }
                        }
                    }
                }
                continue;
            }
            const float min_z = warp_reduce_min(lane_min_z);
            if (lane_id == 0) {
                const float z_neg = -min_z;
                if (!has_z1 || z_neg > best_z1) {
                    best_z1 = z_neg;
                    w_best1 = widths[iw];
                    has_z1  = true;
                }
                if constexpr (Mode == OutputMode::kPerWidth) {
                    scores[(static_cast<size_t>(profile_idx) *
                            static_cast<size_t>(nwidths)) +
                           static_cast<size_t>(iw)] = z_neg;
                } else if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
                    if (z_neg >= threshold) {
                        if (static_cast<uint32_t>(iw) < kMaskCap) {
                            pass_mask |= (1ULL << static_cast<uint32_t>(iw));
                            single_snr[iw] = z_neg;
                        } else {
                            any_high_pass = 1;
                        }
                    }
                }
            }
        }
    }

    uint32_t skip_iw = UINT32_MAX;
    if (lane_id == 0) {
        const float z1_pos = fmaxf(0.0F, has_z1 ? best_z1 : 0.0F);
        const float d2_pen = best_s2 - double_c2;
        float combined     = z1_pos;
        uint32_t win_w     = w_best1;
        bool double_won    = false;
        if (d2_pen > (z1_pos * z1_pos)) {
            combined   = sqrtf(d2_pen);
            win_w      = best_double_w;
            double_won = true;
        }
        if constexpr (Mode == OutputMode::kMax) {
            scores[profile_idx] = combined;
            if (winning_widths != nullptr) {
                winning_widths[profile_idx] = win_w;
            }
        } else if constexpr (Mode == OutputMode::kMaxAndFilter) {
            if (combined >= threshold) {
                const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                indices_filtered[idx] = static_cast<uint32_t>(profile_idx);
                scores[idx]           = combined;
            }
        } else if constexpr (Mode == OutputMode::kPerWidth) {
            if (double_won) {
                const uint32_t iw_map = map_double_width_to_iw(
                    widths, static_cast<uint32_t>(nwidths), best_double_w);
                scores[(static_cast<size_t>(profile_idx) *
                        static_cast<size_t>(nwidths)) +
                       static_cast<size_t>(iw_map)] = combined;
            }
        } else {
            if (double_won && combined >= threshold) {
                const uint32_t iw_map = map_double_width_to_iw(
                    widths, static_cast<uint32_t>(nwidths), best_double_w);
                skip_iw = iw_map;
                if (iw_map < kMaskCap) {
                    pass_mask &= ~(1ULL << iw_map);
                }
                const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                indices_filtered[idx] = static_cast<uint32_t>(width_score_index(
                    profile_idx, nwidths, static_cast<int>(iw_map)));
                scores[idx]           = combined;
            }
            while (pass_mask != 0ULL) {
                const uint32_t iw = static_cast<uint32_t>(
                    __ffsll(static_cast<long long>(pass_mask)) - 1);
                pass_mask &= (pass_mask - 1ULL);
                const uint32_t idx    = atomicAdd(nprofiles_passing, 1U);
                indices_filtered[idx] = static_cast<uint32_t>(width_score_index(
                    profile_idx, nwidths, static_cast<int>(iw)));
                scores[idx]           = single_snr[iw];
            }
        }
    }

    if constexpr (Mode == OutputMode::kPerWidthAndFilter) {
        const int need_high = __shfl_sync(0xFFFFFFFFU, any_high_pass, 0);
        if (need_high != 0) {
            const uint32_t skip = __shfl_sync(0xFFFFFFFFU, skip_iw, 0);
            for (int iw = static_cast<int>(kMaskCap); iw < nwidths; ++iw) {
                if (static_cast<uint32_t>(iw) == skip) {
                    continue;
                }
                const int w        = static_cast<int>(widths[iw]);
                const bool is_wide = w > half;
                const int k        = is_wide ? (nbins - w) : w;
                const float fk     = static_cast<float>(k);
                const float fnk    = nb_f - fk;
                const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
                const float fl_off = fmaxf(floor_base, fnk * eta_vbar);
                float lane_ext     = is_wide ? kInvalidHi : kInvalidLo;
                int lane_any       = 0;
                for (int j = lane_id; j < nbins; j += kWarpSize) {
                    float c_w;
                    float d_w;
                    glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k,
                                        c_w, d_w);
                    const float v_w   = fmaf(fk, v_bar, d_w);
                    const float v_off = fmaf(fnk, v_bar, -d_w);
                    if (v_w > fl_w && v_off > fl_off) {
                        const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                        lane_ext =
                            is_wide ? fminf(lane_ext, z) : fmaxf(lane_ext, z);
                        lane_any = 1;
                    }
                }
                const bool valid_any = (__any_sync(0xFFFFFFFFU, lane_any) != 0);
                const float ext      = is_wide ? warp_reduce_min(lane_ext)
                                               : warp_reduce_max(lane_ext);
                if (lane_id == 0) {
                    const float snr =
                        valid_any ? (is_wide ? (-ext) : ext) : 0.0F;
                    if (snr >= threshold) {
                        const uint32_t idx = atomicAdd(nprofiles_passing, 1U);
                        indices_filtered[idx] = static_cast<uint32_t>(
                            width_score_index(profile_idx, nwidths, iw));
                        scores[idx] = snr;
                    }
                }
            }
        }
    }
}

__global__ void kernel_snr_boxcar_double_filter_warp(
    const float* __restrict__ folds,
    int nprofiles,
    int nbins,
    const uint32_t* __restrict__ widths,
    int nwidths,
    float* __restrict__ scores,
    const uint8_t* __restrict__ validation_mask,
    uint8_t* __restrict__ filtered_mask,
    float threshold,
    float fold_scale,
    float double_c2,
    float eta_floor = detail::kGlrtDefaultEtaFloor) {
    constexpr int kWarpSize    = 32;
    constexpr float kInvalidLo = cuda::std::numeric_limits<float>::lowest();
    constexpr float kInvalidHi = cuda::std::numeric_limits<float>::max();
    const int warps_per_block  = static_cast<int>(blockDim.x) / kWarpSize;
    const int warp_id          = static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane_id          = static_cast<int>(threadIdx.x) % kWarpSize;
    const int profile_idx =
        (static_cast<int>(blockIdx.x) * warps_per_block) + warp_id;
    if (profile_idx >= nprofiles) {
        return;
    }
    if (validation_mask[profile_idx] == 0) {
        filtered_mask[profile_idx] = 0;
        return;
    }

    extern __shared__ float s_psum[]; // NOLINT
    const float* __restrict__ e_ptr =
        fold_profile(folds, profile_idx, 2 * nbins);
    const float* __restrict__ v_ptr = e_ptr + nbins;

    double e_tot_lane = 0.0;
    double v_tot_lane = 0.0;
    for (int idx = lane_id; idx < nbins; idx += kWarpSize) {
        e_tot_lane += static_cast<double>(e_ptr[idx] * fold_scale);
        v_tot_lane += static_cast<double>(v_ptr[idx] * fold_scale);
    }
    const double e_tot = warp_allreduce_sum_f64(e_tot_lane);
    const double v_tot = warp_allreduce_sum_f64(v_tot_lane);
    if (!(v_tot > static_cast<double>(detail::kGlrtEpsAbs32))) {
        if (lane_id == 0) {
            scores[profile_idx]        = 0.0F;
            filtered_mask[profile_idx] = (0.0F >= threshold);
        }
        return;
    }

    const float mu_hat = static_cast<float>(e_tot / v_tot);
    const float vtot_f = static_cast<float>(v_tot);
    const float v_bar  = static_cast<float>(v_tot / static_cast<double>(nbins));
    const float sqrt_vtot = static_cast<float>(sqrt(v_tot));
    const float nb_f      = static_cast<float>(nbins);
    const float floor_base =
        fmaxf(detail::kGlrtEpsAbs32, detail::kGlrtEpsRel32 * vtot_f);
    const float eta_vbar = eta_floor * v_bar;

    float* s_pc          = s_psum + (warp_id * 2 * nbins);
    float* s_pd          = s_pc + nbins;
    const int num_chunks = (nbins + kWarpSize - 1) / kWarpSize;
    float running_c      = 0.0F;
    float running_d      = 0.0F;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int idx = (chunk * kWarpSize) + lane_id;
        float c_val   = 0.0F;
        float d_val   = 0.0F;
        if (idx < nbins) {
            const float e_val = e_ptr[idx] * fold_scale;
            const float v_val = v_ptr[idx] * fold_scale;
            c_val             = fmaf(-mu_hat, v_val, e_val);
            d_val             = v_val - v_bar;
        }
        c_val = warp_inclusive_scan(c_val) + running_c;
        d_val = warp_inclusive_scan(d_val) + running_d;
        if (idx < nbins) {
            s_pc[idx] = c_val;
            s_pd[idx] = d_val;
        }
        running_c = __shfl_sync(0xFFFFFFFFU, c_val, kWarpSize - 1);
        running_d = __shfl_sync(0xFFFFFFFFU, d_val, kWarpSize - 1);
    }
    __syncwarp();

    const float tot_c = running_c;
    const float tot_d = running_d;
    const int half    = nbins / 2;
    float best_z1     = kInvalidLo;
    bool has_z1       = false;
    float best_s2     = 0.0F;

    for (int iw = 0; iw < nwidths; ++iw) {
        const int w        = static_cast<int>(widths[iw]);
        const bool is_wide = w > half;
        const int k        = is_wide ? (nbins - w) : w;
        const float fk     = static_cast<float>(k);
        const float fnk    = nb_f - fk;
        const float fl_w   = fmaxf(floor_base, fk * eta_vbar);
        const float fl_off = fmaxf(floor_base, fnk * eta_vbar);

        if (!is_wide) {
            float lane_max_z = kInvalidLo;
            int lane_best_i  = -1;
            float lane_c     = 0.0F;
            float lane_v     = 0.0F;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                float c_w;
                float d_w;
                glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k, c_w,
                                    d_w);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    if (lane_best_i < 0 || z > lane_max_z) {
                        lane_max_z  = z;
                        lane_best_i = j;
                        lane_c      = c_w;
                        lane_v      = v_w;
                    }
                }
            }
            float max_z = lane_max_z;
            int best_i  = lane_best_i;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float oz = __shfl_xor_sync(0xFFFFFFFFU, max_z, offset);
                const int oi   = __shfl_xor_sync(0xFFFFFFFFU, best_i, offset);
                if (double_argmax_better(oz, oi, max_z, best_i)) {
                    max_z  = oz;
                    best_i = oi;
                }
            }
            if (best_i < 0) {
                continue;
            }
            const int win_lane = best_i & 31;
            const float c1     = __shfl_sync(0xFFFFFFFFU, lane_c, win_lane);
            const float v1     = __shfl_sync(0xFFFFFFFFU, lane_v, win_lane);
            if (lane_id == 0 && (!has_z1 || max_z > best_z1)) {
                best_z1 = max_z;
                has_z1  = true;
            }
            if ((2 * k) <= half && v1 > fl_w) {
                const uint32_t sp = double_partner_stride_device(
                    static_cast<uint32_t>(nbins), static_cast<uint32_t>(k));
                const int arc = nbins - (2 * k) + 1;
                const float fl_0 =
                    fmaxf(floor_base, (nb_f - (2.0F * fk)) * eta_vbar);
                const float c1_term = (c1 * c1) / v1;
                const uint32_t npart =
                    double_partner_count_device(static_cast<uint32_t>(arc), sp);
                float lane_best_s2 = 0.0F;
                for (uint32_t t = static_cast<uint32_t>(lane_id); t < npart;
                     t += static_cast<uint32_t>(kWarpSize)) {
                    const int offs =
                        static_cast<int>(double_partner_offset_device(
                            t, sp, static_cast<uint32_t>(arc)));
                    int j = best_i + k + offs;
                    if (j >= nbins) {
                        j -= nbins;
                    }
                    if (j >= nbins) {
                        j -= nbins;
                    }
                    float c2_sum;
                    float d2;
                    glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k,
                                        c2_sum, d2);
                    const float v2 = fmaf(fk, v_bar, d2);
                    const float v0 = (vtot_f - v1) - v2;
                    if (v2 > fl_w && v0 > fl_0) {
                        const float csum = c1 + c2_sum;
                        if (fmaf(c1, v0, csum * v1) > 0.0F &&
                            fmaf(c2_sum, v0, csum * v2) > 0.0F) {
                            const float s2 = c1_term +
                                             ((c2_sum * c2_sum) / v2) +
                                             ((csum * csum) / v0);
                            lane_best_s2   = fmaxf(lane_best_s2, s2);
                        }
                    }
                }
                const float w_s2 = warp_reduce_max(lane_best_s2);
                if (lane_id == 0 && w_s2 > best_s2) {
                    best_s2 = w_s2;
                }
            }
        } else {
            float lane_min_z = kInvalidHi;
            int lane_any     = 0;
            for (int j = lane_id; j < nbins; j += kWarpSize) {
                float c_w;
                float d_w;
                glrt_window_cd_warp(s_pc, s_pd, tot_c, tot_d, nbins, j, k, c_w,
                                    d_w);
                const float v_w   = fmaf(fk, v_bar, d_w);
                const float v_off = fmaf(fnk, v_bar, -d_w);
                if (v_w > fl_w && v_off > fl_off) {
                    const float z = (c_w * sqrt_vtot) * rsqrtf(v_w * v_off);
                    lane_min_z    = fminf(lane_min_z, z);
                    lane_any      = 1;
                }
            }
            if (__any_sync(0xFFFFFFFFU, lane_any) == 0) {
                continue;
            }
            const float min_z = warp_reduce_min(lane_min_z);
            if (lane_id == 0) {
                const float z_neg = -min_z;
                if (!has_z1 || z_neg > best_z1) {
                    best_z1 = z_neg;
                    has_z1  = true;
                }
            }
        }
    }

    if (lane_id == 0) {
        const float z1_pos = fmaxf(0.0F, has_z1 ? best_z1 : 0.0F);
        const float d2_pen = best_s2 - double_c2;
        const float combined =
            (d2_pen > (z1_pos * z1_pos)) ? sqrtf(d2_pen) : z1_pos;
        scores[profile_idx]        = combined;
        filtered_mask[profile_idx] = (combined >= threshold);
    }
}

template <OutputMode Mode>
void launch_snr_boxcar_double(const float* folds,
                              SizeType nprofiles,
                              SizeType nbins,
                              const uint32_t* widths,
                              SizeType nwidths,
                              float* scores,
                              uint32_t* indices_filtered,
                              uint32_t* nprofiles_passing,
                              float threshold,
                              float fold_scale,
                              uint32_t* winning_widths,
                              float double_c2,
                              float eta_floor,
                              cudaStream_t stream) {
    error_check::check(nwidths > 0,
                       "launch_snr_boxcar_double: widths must not be empty");
    error_check::check(nbins > 0,
                       "launch_snr_boxcar_double: nbins must be > 0");
    if (nprofiles == 0) {
        return;
    }
    constexpr SizeType kWarpSize = 32;
    const SizeType per_warp      = 2U * nbins * sizeof(float);
    const SizeType nwarps =
        std::clamp<SizeType>((48U * 1024U) / per_warp, 1, 8);
    const SizeType blocks_per_grid = (nprofiles + nwarps - 1) / nwarps;
    const SizeType shmem_size      = nwarps * per_warp;
    const dim3 block_dim(static_cast<uint32_t>(nwarps * kWarpSize));
    const dim3 grid_dim(blocks_per_grid);
    const auto kernel = kernel_snr_boxcar_double_warp<Mode>;
    if (shmem_size > 48U * 1024U) {
        // Past the default limit: the opt-in limit is checked here.
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
        cuda_utils::set_kernel_dynamic_smem(kernel, shmem_size);
    } else {
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim, shmem_size);
    }
    kernel<<<grid_dim, block_dim, shmem_size, stream>>>(
        folds, static_cast<int>(nprofiles), static_cast<int>(nbins), widths,
        static_cast<int>(nwidths), scores, indices_filtered, nprofiles_passing,
        threshold, fold_scale, winning_widths, double_c2, eta_floor);
    cuda_utils::check_last_cuda_error(
        "kernel_snr_boxcar_double_warp launch failed");
}

void launch_snr_boxcar_double_filter(const float* folds,
                                     SizeType nprofiles,
                                     SizeType nbins,
                                     const uint32_t* widths,
                                     SizeType nwidths,
                                     float* scores,
                                     const uint8_t* validation_mask,
                                     uint8_t* filtered_mask,
                                     float threshold,
                                     float fold_scale,
                                     float double_c2,
                                     float eta_floor,
                                     cudaStream_t stream) {
    error_check::check(
        nwidths > 0,
        "launch_snr_boxcar_double_filter: widths must not be empty");
    error_check::check(nbins > 0,
                       "launch_snr_boxcar_double_filter: nbins must be > 0");
    if (nprofiles == 0) {
        return;
    }
    constexpr SizeType kWarpSize = 32;
    const SizeType per_warp      = 2U * nbins * sizeof(float);
    const SizeType nwarps =
        std::clamp<SizeType>((48U * 1024U) / per_warp, 1, 8);
    const SizeType blocks_per_grid = (nprofiles + nwarps - 1) / nwarps;
    const SizeType shmem_size      = nwarps * per_warp;
    const dim3 block_dim(static_cast<uint32_t>(nwarps * kWarpSize));
    const dim3 grid_dim(blocks_per_grid);
    const auto kernel = kernel_snr_boxcar_double_filter_warp;
    if (shmem_size > 48U * 1024U) {
        // Past the default limit: the opt-in limit is checked here.
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
        cuda_utils::set_kernel_dynamic_smem(kernel, shmem_size);
    } else {
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim, shmem_size);
    }
    kernel<<<grid_dim, block_dim, shmem_size, stream>>>(
        folds, static_cast<int>(nprofiles), static_cast<int>(nbins), widths,
        static_cast<int>(nwidths), scores, validation_mask, filtered_mask,
        threshold, fold_scale, double_c2, eta_floor);
    cuda_utils::check_last_cuda_error(
        "kernel_snr_boxcar_double_filter_warp launch failed");
}

// Unified launch function template
template <bool Is3D, OutputMode Mode>
void snr_boxcar_cuda_impl_device(cuda::std::span<const float> folds,
                                 cuda::std::span<const uint32_t> widths,
                                 cuda::std::span<float> scores,
                                 SizeType nprofiles,
                                 SizeType nbins,
                                 float stdnoise,
                                 cudaStream_t stream,
                                 uint32_t* winning_widths = nullptr,
                                 ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                                 float double_c2      = 0.0F) {
    static_assert(Mode == OutputMode::kMax || Mode == OutputMode::kPerWidth,
                  "Filter Mode not allowed");
    const auto nwidths = widths.size();
    if constexpr (Mode == OutputMode::kMax) {
        error_check::check_equal(
            scores.size(), nprofiles,
            "snr_boxcar_cuda_impl_device: out size does not match");
    } else {
        error_check::check_equal(
            scores.size(), nprofiles * nwidths,
            "snr_boxcar_cuda_impl_device: out size does not match");
    }
    if constexpr (!Is3D) {
        (void)score_mode;
        (void)double_c2;
        launch_snr_boxcar<false, Mode>(folds.data(), nprofiles, nbins,
                                       widths.data(), nwidths, scores.data(),
                                       nullptr, nullptr, 0.0F, stdnoise, 1.0F,
                                       winning_widths, 0.0F, stream);
    } else if (score_mode == ScoreMode::kDoubleBoxcarGlrt) {
        launch_snr_boxcar_double<Mode>(
            folds.data(), nprofiles, nbins, widths.data(), nwidths,
            scores.data(), nullptr, nullptr, 0.0F, 1.0F, winning_widths,
            double_c2, detail::kGlrtDefaultEtaFloor, stream);
    } else {
        launch_snr_boxcar<true, Mode>(
            folds.data(), nprofiles, nbins, widths.data(), nwidths,
            scores.data(), nullptr, nullptr, 0.0F, stdnoise, 1.0F,
            winning_widths, detail::kGlrtDefaultEtaFloor, stream);
    }
    cuda_utils::check_cuda_call(
        cudaStreamSynchronize(stream),
        "snr_boxcar_cuda_impl_device synchronization failed");
}

// Unified host wrapper template
template <bool Is3D, OutputMode Mode>
void snr_boxcar_cuda_impl(std::span<const float> folds,
                          std::span<const SizeType> widths,
                          std::span<float> scores,
                          SizeType nprofiles,
                          SizeType nbins,
                          float stdnoise,
                          int device_id,
                          ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
                          float double_c2      = 0.0F) {
    static_assert(Mode == OutputMode::kMax || Mode == OutputMode::kPerWidth,
                  "Filter Mode not allowed");
    cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    thrust::device_vector<float> folds_d(folds.begin(), folds.end());
    thrust::device_vector<uint32_t> widths_d(widths.begin(), widths.end());
    thrust::device_vector<float> scores_d(scores.size());

    cudaStream_t stream = nullptr;
    snr_boxcar_cuda_impl_device<Is3D, Mode>(
        cuda_utils::as_span(folds_d), cuda_utils::as_span(widths_d),
        cuda_utils::as_span(scores_d), nprofiles, nbins, stdnoise, stream,
        nullptr, score_mode, double_c2);

    thrust::copy(scores_d.begin(), scores_d.end(), scores.begin());
}

} // namespace

void snr_boxcar_2d_cuda_d(cuda::std::span<const float> folds,
                          cuda::std::span<const uint32_t> widths,
                          cuda::std::span<float> scores,
                          SizeType nprofiles,
                          SizeType nbins,
                          float stdnoise,
                          cudaStream_t stream) {
    snr_boxcar_cuda_impl_device<false, OutputMode::kPerWidth>(
        folds, widths, scores, nprofiles, nbins, stdnoise, stream);
}

void snr_boxcar_2d_max_cuda_d(cuda::std::span<const float> folds,
                              cuda::std::span<const uint32_t> widths,
                              cuda::std::span<float> scores,
                              SizeType nprofiles,
                              SizeType nbins,
                              float stdnoise,
                              cudaStream_t stream) {
    snr_boxcar_cuda_impl_device<false, OutputMode::kMax>(
        folds, widths, scores, nprofiles, nbins, stdnoise, stream);
}

void snr_boxcar_3d_cuda_d(cuda::std::span<const float> folds,
                          cuda::std::span<const uint32_t> widths,
                          cuda::std::span<float> scores,
                          SizeType nprofiles,
                          SizeType nbins,
                          cudaStream_t stream,
                          ScoreMode score_mode,
                          float double_c2) {
    snr_boxcar_cuda_impl_device<true, OutputMode::kPerWidth>(
        folds, widths, scores, nprofiles, nbins, 1.0F, stream, nullptr,
        score_mode, double_c2);
}

void snr_boxcar_3d_max_cuda_d(cuda::std::span<const float> folds,
                              cuda::std::span<const uint32_t> widths,
                              cuda::std::span<float> scores,
                              SizeType nprofiles,
                              SizeType nbins,
                              cudaStream_t stream,
                              uint32_t* winning_widths,
                              ScoreMode score_mode,
                              float double_c2) {
    snr_boxcar_cuda_impl_device<true, OutputMode::kMax>(
        folds, widths, scores, nprofiles, nbins, 1.0F, stream, winning_widths,
        score_mode, double_c2);
}

namespace detail {

void snr_boxcar_2d_gpu(std::span<const float> folds,
                       std::span<const SizeType> widths,
                       std::span<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       float stdnoise,
                       int device_id) {
    snr_boxcar_cuda_impl<false, OutputMode::kPerWidth>(
        folds, widths, scores, nprofiles, nbins, stdnoise, device_id);
}

void snr_boxcar_2d_max_gpu(std::span<const float> folds,
                           std::span<const SizeType> widths,
                           std::span<float> scores,
                           SizeType nprofiles,
                           SizeType nbins,
                           float stdnoise,
                           int device_id) {
    snr_boxcar_cuda_impl<false, OutputMode::kMax>(
        folds, widths, scores, nprofiles, nbins, stdnoise, device_id);
}

void snr_boxcar_3d_gpu(std::span<const float> folds,
                       std::span<const SizeType> widths,
                       std::span<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       int device_id) {
    snr_boxcar_cuda_impl<true, OutputMode::kPerWidth>(
        folds, widths, scores, nprofiles, nbins, 1.0F, device_id);
}

void snr_boxcar_3d_max_gpu(std::span<const float> folds,
                           std::span<const SizeType> widths,
                           std::span<float> scores,
                           SizeType nprofiles,
                           SizeType nbins,
                           int device_id,
                           ScoreMode score_mode,
                           float double_c2) {
    snr_boxcar_cuda_impl<true, OutputMode::kMax>(
        folds, widths, scores, nprofiles, nbins, 1.0F, device_id, score_mode,
        double_c2);
}

void snr_boxcar_2d_gpu(DeviceSpan<const float> folds,
                       DeviceSpan<const uint32_t> widths,
                       DeviceSpan<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       float stdnoise,
                       Stream stream,
                       int device_id) {
    std::optional<cuda_utils::CudaSetDeviceGuard> device_guard;
    if (device_id >= 0) {
        device_guard.emplace(device_id);
    }
    cuda::std::span<const float> folds_span(folds.data(), folds.size());
    cuda::std::span<const uint32_t> widths_span(widths.data(), widths.size());
    cuda::std::span<float> scores_span(scores.data(), scores.size());
    snr_boxcar_2d_cuda_d(folds_span, widths_span, scores_span, nprofiles, nbins,
                         stdnoise, static_cast<cudaStream_t>(stream.native));
}

void snr_boxcar_2d_max_gpu(DeviceSpan<const float> folds,
                           DeviceSpan<const uint32_t> widths,
                           DeviceSpan<float> scores,
                           SizeType nprofiles,
                           SizeType nbins,
                           float stdnoise,
                           Stream stream,
                           int device_id) {
    std::optional<cuda_utils::CudaSetDeviceGuard> device_guard;
    if (device_id >= 0) {
        device_guard.emplace(device_id);
    }
    cuda::std::span<const float> folds_span(folds.data(), folds.size());
    cuda::std::span<const uint32_t> widths_span(widths.data(), widths.size());
    cuda::std::span<float> scores_span(scores.data(), scores.size());
    snr_boxcar_2d_max_cuda_d(folds_span, widths_span, scores_span, nprofiles,
                             nbins, stdnoise,
                             static_cast<cudaStream_t>(stream.native));
}

void snr_boxcar_3d_gpu(DeviceSpan<const float> folds,
                       DeviceSpan<const uint32_t> widths,
                       DeviceSpan<float> scores,
                       SizeType nprofiles,
                       SizeType nbins,
                       Stream stream,
                       int device_id) {
    std::optional<cuda_utils::CudaSetDeviceGuard> device_guard;
    if (device_id >= 0) {
        device_guard.emplace(device_id);
    }
    cuda::std::span<const float> folds_span(folds.data(), folds.size());
    cuda::std::span<const uint32_t> widths_span(widths.data(), widths.size());
    cuda::std::span<float> scores_span(scores.data(), scores.size());
    snr_boxcar_3d_cuda_d(folds_span, widths_span, scores_span, nprofiles, nbins,
                         static_cast<cudaStream_t>(stream.native));
}

void snr_boxcar_3d_max_gpu(DeviceSpan<const float> folds,
                           DeviceSpan<const uint32_t> widths,
                           DeviceSpan<float> scores,
                           SizeType nprofiles,
                           SizeType nbins,
                           Stream stream,
                           int device_id) {
    std::optional<cuda_utils::CudaSetDeviceGuard> device_guard;
    if (device_id >= 0) {
        device_guard.emplace(device_id);
    }
    cuda::std::span<const float> folds_span(folds.data(), folds.size());
    cuda::std::span<const uint32_t> widths_span(widths.data(), widths.size());
    cuda::std::span<float> scores_span(scores.data(), scores.size());
    snr_boxcar_3d_max_cuda_d(folds_span, widths_span, scores_span, nprofiles,
                             nbins, static_cast<cudaStream_t>(stream.native));
}

} // namespace detail

SizeType score_and_filter_cuda_d(cuda::std::span<const float> folds,
                                 cuda::std::span<const uint32_t> widths,
                                 cuda::std::span<float> scores,
                                 cuda::std::span<uint32_t> indices_filtered,
                                 float threshold,
                                 SizeType nprofiles,
                                 SizeType nbins,
                                 cudaStream_t stream,
                                 memory::DeviceCounter& counter,
                                 float fold_scale,
                                 ScoreMode score_mode,
                                 float double_c2) {
    index_limits::validate_chunk_cuda_index_limits(
        {folds.size(), nprofiles, nbins, widths.size(), 1, 1});
    counter.reset(stream);

    constexpr float kEtaFloor = detail::kGlrtDefaultEtaFloor;
    if (score_mode == ScoreMode::kDoubleBoxcarGlrt) {
        launch_snr_boxcar_double<OutputMode::kPerWidthAndFilter>(
            folds.data(), nprofiles, nbins, widths.data(), widths.size(),
            scores.data(), indices_filtered.data(), counter.d_ptr, threshold,
            fold_scale, nullptr, double_c2, kEtaFloor, stream);
        return counter.value_sync(stream);
    }
    launch_snr_boxcar<true, OutputMode::kPerWidthAndFilter>(
        folds.data(), nprofiles, nbins, widths.data(), widths.size(),
        scores.data(), indices_filtered.data(), counter.d_ptr, threshold, 1.0F,
        fold_scale, nullptr, kEtaFloor, stream);
    return counter.value_sync(stream);
}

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
                            float fold_scale,
                            ScoreMode score_mode,
                            float double_c2) {
    constexpr float kEtaFloor = detail::kGlrtDefaultEtaFloor;
    if (score_mode == ScoreMode::kDoubleBoxcarGlrt) {
        launch_snr_boxcar_double_filter(
            folds.data(), nprofiles, nbins, widths.data(), widths.size(),
            scores.data(), validation_mask.data(), filtered_mask.data(),
            threshold, fold_scale, double_c2, kEtaFloor, stream);
    } else {
        launch_snr_boxcar_filter(folds.data(), nprofiles, nbins, widths.data(),
                                 widths.size(), scores.data(),
                                 validation_mask.data(), filtered_mask.data(),
                                 threshold, fold_scale, kEtaFloor, stream);
    }
    if (nprofiles == 0) {
        return 0;
    }
    // Count number of passing profiles

    auto transform_it = thrust::make_transform_iterator(
        filtered_mask.data(), cub_helpers::Uint8ToUint32{});
    cuda_utils::check_cuda_call(
        cub::DeviceReduce::Sum(scratch_ws.cub_temp_storage,
                               scratch_ws.cub_temp_bytes, transform_it,
                               scratch_ws.d_reduce_out, nprofiles, stream),
        "cub::DeviceReduce::Sum failed");

    // Copy result back
    uint32_t* const nprofiles_passing =
        scratch_ws.h_scalars + memory::CUBScratchArena::kReduceOut;
    cuda_utils::check_cuda_call(
        cudaMemcpyAsync(nprofiles_passing, scratch_ws.d_reduce_out,
                        sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync failed");

    // You already sync elsewhere usually, but if needed:
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "stream sync failed");

    return *nprofiles_passing;
}

} // namespace loki::detection

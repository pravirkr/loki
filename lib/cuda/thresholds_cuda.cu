#include "loki/detection/thresholds.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <fmt/format.h>
#include <highfive/highfive.hpp>
#include <spdlog/spdlog.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/cub_helpers.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/device_rng.cuh"
#include "lib/cuda/thresholds_kernels_cuda.cuh"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/double_boxcar.hpp"
#include "lib/detection/glrt_ref.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection {

// Scorers, device helpers and the scorer-templated kernels live in
// cuda/thresholds_kernels_cuda.cuh.
using namespace detail; // NOLINT(google-build-using-namespace)

namespace {

__device__ int find_bin_index_device(const float* __restrict__ probs,
                                     int nprobs,
                                     float value) {
    // value below first bin
    if (value < probs[0]) {
        return -1;
    }
    // scan for the first bin > value
    for (int i = 1; i < nprobs; ++i) {
        if (value < probs[i]) {
            return i - 1;
        }
    }
    // value >= last edge
    return nprobs - 1;
}

__global__ void simulate_folds_init_kernel(float* __restrict__ folds_sim,
                                           const float* __restrict__ profile,
                                           uint32_t nbins_padded,
                                           float bias_snr,
                                           float var_add,
                                           uint64_t seed,
                                           uint64_t rng_offset,
                                           uint32_t ntrials) {
    const uint32_t tid          = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t total_trials = 2 * ntrials;
    if (tid >= total_trials) {
        return;
    }

    const uint32_t branch = tid / ntrials; // 0=H0, 1=H1
    // Row tid = branch * ntrials + trial_id; 64-bit, as 2 * ntrials *
    // nbins_padded can exceed 2^32.
    const uint64_t out_offset =
        static_cast<uint64_t>(tid) * static_cast<uint64_t>(nbins_padded);
    const float branch_scale = (branch == 1) ? bias_snr : 0.0F;

    const uint64_t global_tid = rng_offset + tid;
    const uint64_t noise_base = (2 * global_tid) + 1;
    const float noise_stddev  = __fsqrt_rn(var_add);
    auto rng_noise            = make_rng(seed, noise_base);
    typename RNG::NormalFloat dist_noise(0.0F, noise_stddev);

    // all pointers are 16-byte aligned for safe float4 access
    const uint32_t vec_count = nbins_padded / 4;
    float4* __restrict__ out_ptr4 =
        reinterpret_cast<float4*>(folds_sim + out_offset);
    const float4* __restrict__ prof_ptr4 =
        reinterpret_cast<const float4*>(profile);

#pragma unroll 4
    for (uint32_t j = 0; j < vec_count; ++j) {
        const float4 prof  = prof_ptr4[j];
        const float4 noise = dist_noise.generate4(rng_noise);
        out_ptr4[j]        = make_float4(fmaf(prof.x, branch_scale, noise.x),
                                         fmaf(prof.y, branch_scale, noise.y),
                                         fmaf(prof.z, branch_scale, noise.z),
                                         fmaf(prof.w, branch_scale, noise.w));
    }
}

static_assert(kBoxNeedPos == kCanonNeedPos && kBoxNeedNeg == kCanonNeedNeg);

std::vector<BoxWidth>
make_box_widths(std::span<const SizeType> widths,
                SizeType nbins,
                SizeType& max_k,
                std::span<const float> logical_priors = {},
                std::vector<float2>* canon_priors_out = nullptr) {
    const auto plan = detail::build_canonical_widths(widths, nbins);
    max_k           = plan.max_k;
    std::vector<BoxWidth> out;
    out.reserve(plan.entries.size());
    if (canon_priors_out != nullptr) {
        canon_priors_out->clear();
        canon_priors_out->reserve(plan.entries.size());
    }
    const auto n = static_cast<float>(nbins);
    for (const auto& entry : plan.entries) {
        const auto k  = static_cast<float>(entry.k);
        const float h = std::sqrt((n - k) / (n * k));
        const float b = k * h / (n - k);
        out.push_back(
            BoxWidth{entry.k, h + b, b, static_cast<uint32_t>(entry.flags)});
        if (canon_priors_out != nullptr && !logical_priors.empty()) {
            const float pi_pos =
                ((entry.flags & kCanonNeedPos) != 0U && entry.pos_iw >= 0)
                    ? logical_priors[static_cast<SizeType>(entry.pos_iw)]
                    : 0.0F;
            const float pi_neg =
                ((entry.flags & kCanonNeedNeg) != 0U && entry.neg_iw >= 0)
                    ? logical_priors[static_cast<SizeType>(entry.neg_iw)]
                    : 0.0F;
            canon_priors_out->push_back(make_float2(pi_pos, pi_neg));
        }
    }
    return out;
}

// Seed salt of the pilot simulation of the "pilot" beam guess.
constexpr uint64_t kPilotSalt = 0x9110CA11ULL;
// Seed salt of the shared H1 simulation of the "shared" mode, and its size
// in units of ntrials.
constexpr uint64_t kSharedSalt       = 0x5BA7ED11ULL;
constexpr SizeType kSharedH1PerTrial = 16;
// Fold buffers of one chunk of the H1 simulation (simulate_h1_scores).
constexpr SizeType kH1ChunkBytes = SizeType{64} << 20U;

struct ModuloFunctor {
    uint32_t mod;
    __device__ uint32_t operator()(uint32_t i) const { return i % mod; }
};

// Index of the highest score among scores[0..n) (lowest index on ties, as
// std::max_element), broadcast to the whole block.
template <uint32_t kBlock>
__device__ uint32_t block_argmax(const float* __restrict__ scores, uint32_t n) {
    using BlockReduce = cub::BlockReduce<unsigned long long, kBlock>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    __shared__ unsigned long long best_s;
    unsigned long long best = 0;
    for (uint32_t t = threadIdx.x; t < n; t += kBlock) {
        best = max(best, score_trial_key(scores[t], t));
    }
    best = BlockReduce(temp_storage)
               .Reduce(best, cub_helpers::CubMaxOp<unsigned long long>{});
    if (threadIdx.x == 0) {
        best_s = best;
    }
    __syncthreads();
    return trial_of_key(best_s);
}

// ----------------------------- improved mode -------------------------------

template <uint32_t kBlock>
__global__ __launch_bounds__(kBlock) void compact_parents_kernel(
    const uint32_t* __restrict__ beam_prev,
    uint32_t n_beam_prev,
    uint32_t nprobs,
    const State* __restrict__ prev_states,
    const uint32_t* __restrict__ ntrials_par,
    ParentCandidate* __restrict__ parents,
    uint32_t* __restrict__ n_parents,
    unsigned long long* __restrict__ rng_state,
    uint32_t rng_round_to,
    uint32_t ntrials) {
    using BlockScan = cub::BlockScan<uint32_t, kBlock>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    uint32_t running            = 0;
    const uint32_t n_candidates = n_beam_prev * nprobs;
    for (uint32_t base = 0; base < n_candidates; base += kBlock) {
        const uint32_t icand = base + threadIdx.x;
        uint32_t valid       = 0;
        ParentCandidate cand{};
        if (icand < n_candidates) {
            const uint32_t jslot = icand / nprobs;
            const uint32_t kprob = icand % nprobs;
            cand  = ParentCandidate{jslot, beam_prev[jslot], kprob};
            valid = parent_is_valid(prev_states, ntrials_par, cand.jthres_abs,
                                    icand, nprobs, kprob)
                        ? 1U
                        : 0U;
        }
        uint32_t pos   = 0;
        uint32_t total = 0;
        BlockScan(temp_storage).ExclusiveSum(valid, pos, total);
        if (valid != 0) {
            parents[running + pos] = cand;
        }
        running += total;
        __syncthreads(); // temp_storage reuse
    }
    if (threadIdx.x == 0) {
        *n_parents = running;
        advance_rng(rng_state, running, rng_round_to, ntrials);
    }
}

template <uint32_t kBlock>
__global__ __launch_bounds__(kBlock) void decide_parents_kernel(
    const ThresholdPairItem* __restrict__ pairs,
    const State* __restrict__ prev_states,
    const uint32_t* __restrict__ ntrials_par,
    const float* __restrict__ scores_cur,
    const float* __restrict__ thresholds,
    const float* __restrict__ probs,
    uint2* __restrict__ counts,
    State* __restrict__ cand_states,
    unsigned long long* __restrict__ cell_keys,
    uint32_t ntrials,
    uint32_t nprobs,
    float nbranches,
    const uint32_t* __restrict__ h1_mask_par,
    const uint32_t* __restrict__ h1_pass,
    uint32_t h1_words,
    float cost_to_go,
    uint32_t min_support) {
    // Shared mode (h1_mask_par set): H1 survivors are the parent's shared
    // trials that also pass this threshold, counted from bitmasks.
    const uint32_t item          = blockIdx.x;
    const ThresholdPairItem pair = pairs[item / nprobs];
    const uint32_t kprob         = item % nprobs;
    const uint32_t cell          = (pair.jslot_prev * nprobs) + kprob;
    if (!parent_is_valid(prev_states, ntrials_par, pair.jthres_abs, cell,
                         nprobs, kprob)) {
        return; // uniform across the block
    }
    const float threshold = thresholds[pair.ithres_abs];
    // Pool rows per cell: H0 and H1, or H0 only in shared mode
    const uint64_t rows                 = h1_mask_par == nullptr ? 2ULL : 1ULL;
    const float* __restrict__ scores_h0 = scores_cur + (rows * cell * ntrials);
    const float* __restrict__ scores_h1 = scores_h0 + ntrials;
    // Both counts in one 64-bit sum: low = H0, high = H1.
    unsigned long long packed = 0;
    if (h1_mask_par == nullptr) {
        for (uint32_t t = threadIdx.x; t < ntrials; t += kBlock) {
            packed += (scores_h0[t] > threshold ? 1ULL : 0ULL) +
                      (scores_h1[t] > threshold ? (1ULL << 32U) : 0ULL);
        }
    } else {
        for (uint32_t t = threadIdx.x; t < ntrials; t += kBlock) {
            packed += scores_h0[t] > threshold ? 1ULL : 0ULL;
        }
        const uint32_t* mask =
            h1_mask_par + (static_cast<uint64_t>(cell) * h1_words);
        const uint32_t* pass =
            h1_pass + (static_cast<uint64_t>(pair.islot_cur) * h1_words);
        for (uint32_t w = threadIdx.x; w < h1_words; w += kBlock) {
            packed += static_cast<unsigned long long>(__popc(mask[w] & pass[w]))
                      << 32U;
        }
    }
    using BlockReduce = cub::BlockReduce<unsigned long long, kBlock>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    packed = BlockReduce(temp_storage).Sum(packed);
    if (threadIdx.x != 0) {
        return;
    }
    // No H0 survivor: the best H0 trial stands in, counted as one (the
    // commit keeps it).
    const auto count_h0 =
        max(static_cast<uint32_t>(packed & 0xFFFFFFFFULL), 1U);
    const auto count_h1   = static_cast<uint32_t>(packed >> 32U);
    counts[item]          = make_uint2(count_h0, count_h1);
    const float ntrials_f = static_cast<float>(ntrials);
    // H1 survival is conditional on the parent's survivors: all ntrials
    // resampled trials, or the parent's shared trials in shared mode.
    const float ntrials_h1 =
        h1_mask_par == nullptr
            ? ntrials_f
            : static_cast<float>(ntrials_par[(2 * cell) + 1]);
    // The committed state carries the noise survival with a floor of
    // min_support survivors (a regularised search model: a transition that
    // few of the noise trials survive is mostly luck, and a deep search
    // would exploit it). counts[] and the survivor maps keep the actual
    // observations. min_support is 1 outside mode shared, where it has no
    // effect.
    const auto state_next =
        prev_states[(pair.jthres_abs * nprobs) + kprob].gen_next(
            threshold,
            __fdiv_rn(static_cast<float>(max(count_h0, min_support)),
                      ntrials_f),
            __fdiv_rn(static_cast<float>(count_h1), ntrials_h1), nbranches);
    cand_states[item] = state_next;
    const int iprob =
        find_bin_index_device(probs, nprobs, state_next.success_h1_cumul);
    if (iprob >= 0 && iprob < static_cast<int>(nprobs)) {
        // Rank by cost so far, plus the estimated cost to go of the noise
        // survivors in the second pass of the "window" beam. Shared mode
        // ranks the cost per detection: ranking by cost alone favours
        // candidates at the bottom of their Pd bin.
        const float predicted =
            cost_to_go > 0.0F
                ? __fadd_rn(state_next.complexity_cumul,
                            __fmul_rn(cost_to_go, state_next.complexity))
                : state_next.complexity_cumul;
        const float rank =
            h1_mask_par != nullptr
                ? __fdiv_rn(predicted, state_next.success_h1_cumul)
                : predicted;
        atomicMin(&cell_keys[(pair.ithres_abs * nprobs) + iprob],
                  transition_key(rank, item));
    }
}

template <uint32_t kBlock>
__global__ __launch_bounds__(kBlock) void commit_parents_kernel(
    const uint32_t* __restrict__ beam_cur,
    const ThresholdPairItem* __restrict__ pairs,
    const uint2* __restrict__ counts,
    const State* __restrict__ cand_states,
    State* __restrict__ states_cur,
    unsigned long long* __restrict__ cell_keys,
    const float* __restrict__ scores_cur,
    const float* __restrict__ thresholds,
    uint32_t* __restrict__ ntrials_next,
    uint32_t* __restrict__ src_next,
    uint32_t* __restrict__ idx_next,
    uint32_t ntrials,
    uint32_t nprobs,
    const uint32_t* __restrict__ h1_mask_par,
    const uint32_t* __restrict__ h1_pass,
    uint32_t* __restrict__ h1_mask_next,
    uint32_t h1_words) {
    const uint32_t out_cell      = blockIdx.x; // islot * nprobs + iprob
    const uint32_t ithres        = beam_cur[out_cell / nprobs];
    const uint32_t key_idx       = (ithres * nprobs) + (out_cell % nprobs);
    const unsigned long long key = take_cell_key(cell_keys, key_idx);
    if (key == kEmptyKey) {
        if (threadIdx.x == 0) {
            ntrials_next[2 * out_cell]       = 0;
            ntrials_next[(2 * out_cell) + 1] = 0;
        }
        return;
    }
    const auto item              = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
    const ThresholdPairItem pair = pairs[item / nprobs];
    const uint32_t par_cell      = (pair.jslot_prev * nprobs) + (item % nprobs);
    const float threshold        = thresholds[ithres];
    if (threadIdx.x == 0) {
        const uint2 cnt                  = counts[item];
        states_cur[key_idx]              = cand_states[item];
        ntrials_next[2 * out_cell]       = cnt.x;
        ntrials_next[(2 * out_cell) + 1] = cnt.y;
        src_next[out_cell]               = par_cell;
    }

    // Shared mode: the surviving shared H1 trials, as a bitmask
    const bool shared = h1_mask_par != nullptr;
    if (shared) {
        const uint32_t* mask =
            h1_mask_par + (static_cast<uint64_t>(par_cell) * h1_words);
        const uint32_t* pass =
            h1_pass + (static_cast<uint64_t>(out_cell / nprobs) * h1_words);
        uint32_t* out =
            h1_mask_next + (static_cast<uint64_t>(out_cell) * h1_words);
        for (uint32_t w = threadIdx.x; w < h1_words; w += kBlock) {
            out[w] = mask[w] & pass[w];
        }
    }

    // Ordered compaction of the surviving trial indices.
    using BlockScan = cub::BlockScan<uint32_t, kBlock>;
    __shared__ typename BlockScan::TempStorage temp_storage;
    for (uint32_t branch = 0; branch < (shared ? 1U : 2U); ++branch) {
        // Pool rows per cell: H0 and H1, or H0 only in shared mode
        const uint64_t rows = shared ? 1ULL : 2ULL;
        const float* __restrict__ scores =
            scores_cur + (((rows * par_cell) + branch) * ntrials);
        uint32_t* __restrict__ idx_out =
            idx_next + (((rows * out_cell) + branch) * ntrials);
        uint32_t running = 0;
        for (uint32_t base = 0; base < ntrials; base += kBlock) {
            const uint32_t t = base + threadIdx.x;
            const uint32_t flag =
                (t < ntrials && scores[t] > threshold) ? 1U : 0U;
            uint32_t pos   = 0;
            uint32_t total = 0;
            BlockScan(temp_storage).ExclusiveSum(flag, pos, total);
            if (flag != 0) {
                idx_out[running + pos] = t;
            }
            running += total;
            __syncthreads(); // temp_storage reuse
        }
        if (branch == 0 && running == 0) {
            const uint32_t best = block_argmax<kBlock>(scores, ntrials);
            if (threadIdx.x == 0) {
                idx_out[0] = best;
            }
        }
    }
}

// Shared mode: bit t of word w of row islot is set when shared H1 trial
// 32 * w + t scores above the threshold of beam slot islot at this stage.
// Padding trials (beyond nh1) never pass.
__global__ void h1_pass_kernel(const float* __restrict__ h1_scores_stage,
                               const uint32_t* __restrict__ beam_cur,
                               uint32_t n_beam_cur,
                               const float* __restrict__ thresholds,
                               uint32_t nh1,
                               uint32_t h1_words,
                               uint32_t* __restrict__ h1_pass) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= n_beam_cur * h1_words) {
        return;
    }
    const uint32_t islot  = tid / h1_words;
    const uint32_t w      = tid % h1_words;
    const float threshold = thresholds[beam_cur[islot]];
    uint32_t bits         = 0;
    for (uint32_t b = 0; b < 32; ++b) {
        const uint32_t t = (w * 32) + b;
        if (t < nh1 && h1_scores_stage[t] > threshold) {
            bits |= 1U << b;
        }
    }
    h1_pass[tid] = bits;
}

// Initial folds for evaluate(): one non-overlapping subsequence per
// (branch, trial). Same arithmetic as simulate_folds_init_kernel.
__global__ void
simulate_folds_init_eval_kernel(float* __restrict__ folds_sim,
                                const float* __restrict__ profile,
                                uint32_t nbins_padded,
                                float bias_snr,
                                float var_add,
                                uint64_t seed,
                                uint32_t ntrials,
                                uint32_t trial_offset,
                                uint32_t nbranches,
                                uint32_t branch_offset = 0U) {
    const uint32_t tid          = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t total_trials = nbranches * ntrials;
    if (tid >= total_trials) {
        return;
    }
    const uint32_t branch   = branch_offset + (tid / ntrials);
    const uint32_t trial_id = tid % ntrials;
    const uint64_t out_offset =
        static_cast<uint64_t>(tid) * static_cast<uint64_t>(nbins_padded);
    const float branch_scale = (branch == 1) ? bias_snr : 0.0F;
    const float noise_stddev = __fsqrt_rn(var_add);
    auto rng_noise           = typename RNG::Generator(
        seed, eval_subseq(0U, 0U, 0U, branch, trial_id + trial_offset), 0);
    typename RNG::NormalFloat dist_noise(0.0F, noise_stddev);
    const uint32_t vec_count = nbins_padded / 4;
    float4* __restrict__ out_ptr4 =
        reinterpret_cast<float4*>(folds_sim + out_offset);
    const float4* __restrict__ prof_ptr4 =
        reinterpret_cast<const float4*>(profile);
#pragma unroll 4
    for (uint32_t j = 0; j < vec_count; ++j) {
        const float4 prof  = prof_ptr4[j];
        const float4 noise = dist_noise.generate4(rng_noise);
        out_ptr4[j]        = make_float4(fmaf(prof.x, branch_scale, noise.x),
                                         fmaf(prof.y, branch_scale, noise.y),
                                         fmaf(prof.z, branch_scale, noise.z),
                                         fmaf(prof.w, branch_scale, noise.w));
    }
}

// evaluate()'s survivor compaction, device-wide and ordered: survivor indices
// come from cub::DeviceSelect::If, the kernels below gather the folds and
// apply the H0 floor, and the counts stay on the device until the last stage.
// Bit-identical to a one-block compaction with a host sync per stage (which
// took 8.5 s per 2^20-trial path at the production pattern, 0.32 s here).
struct AboveThreshold {
    const float* __restrict__ scores;
    float threshold;
    __device__ bool operator()(uint32_t t) const {
        return scores[t] > threshold;
    }
};

__global__ void gather_u32_kernel(const uint32_t* __restrict__ src,
                                  const uint32_t* __restrict__ sel,
                                  const uint32_t* __restrict__ n_sel,
                                  uint32_t* __restrict__ dst,
                                  uint32_t bound) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= bound || i >= *n_sel) {
        return;
    }
    dst[i] = src[sel[i]];
}

struct PositiveFloat {
    __device__ bool operator()(float x) const { return x > 0.0F; }
};

struct NonZeroByte {
    const uint8_t* flags;
    __device__ bool operator()(uint32_t i) const { return flags[i] != 0U; }
};

// One thread per (branch, output row): copies survivor idx[branch][i] to
// row i of the branch.
__global__ void evaluate_gather_kernel(const float* __restrict__ folds,
                                       const uint32_t* __restrict__ idx,
                                       const uint32_t* __restrict__ n_sel,
                                       float* __restrict__ compacted,
                                       uint32_t ntrials,
                                       uint32_t nbins_padded,
                                       uint32_t nbranches) {
    const uint32_t tid    = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t branch = tid / ntrials;
    const uint32_t i      = tid % ntrials;
    if (branch >= nbranches || i >= n_sel[branch]) {
        return;
    }
    const uint64_t base = static_cast<uint64_t>(branch) * ntrials;
    const auto* src     = reinterpret_cast<const float4*>(
        folds + ((base + idx[base + i]) * nbins_padded));
    auto* dst =
        reinterpret_cast<float4*>(compacted + ((base + i) * nbins_padded));
    for (uint32_t j = 0; j < nbins_padded / 4; ++j) {
        dst[j] = src[j];
    }
}

// Block = branch; n_sel[branch] survivors were selected. No H0 survivor: the
// best noise trial is kept in row 0, counted as one.
template <uint32_t kBlock>
__global__ void evaluate_finalize_kernel(const float* __restrict__ folds,
                                         const float* __restrict__ scores,
                                         const uint32_t* __restrict__ n_sel,
                                         float* __restrict__ compacted,
                                         uint32_t* __restrict__ n_out,
                                         uint32_t ntrials,
                                         uint32_t nbins_padded) {
    const uint32_t branch = blockIdx.x;
    uint32_t n            = n_sel[branch];
    if (branch == 0 && n == 0) {
        const uint32_t best = block_argmax<kBlock>(scores, ntrials);
        const float* src = folds + (static_cast<uint64_t>(best) * nbins_padded);
        for (uint32_t j = threadIdx.x; j < nbins_padded; j += kBlock) {
            compacted[j] = src[j];
        }
        n = 1;
    }
    if (threadIdx.x == 0) {
        n_out[branch] = n;
    }
}

// simulate_h0_genealogy(): the slot of the previous stage that every slot of
// the next stage continues. Mirrors evaluate_stage_kernel's choice of the
// source row (H0 branch): slot t < nsurv continues survivor t, the others a
// uniformly drawn survivor. kInvalidIndex when no trial survived (the host
// substitutes the best trial, as the floor does).
__global__ void genealogy_parent_kernel(const uint32_t* __restrict__ idx,
                                        const uint32_t* __restrict__ n_sel,
                                        uint32_t* __restrict__ parent,
                                        uint64_t seed,
                                        uint32_t next_stage,
                                        uint32_t ntrials) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    const uint32_t nsurv = n_sel[0];
    if (nsurv == 0) {
        parent[t] = kInvalidIndex;
        return;
    }
    uint32_t src = t;
    if (t >= nsurv) {
        const float u =
            eval_uniform(seed, eval_subseq(3U, next_stage, 0U, 0U, t));
        src = min(static_cast<uint32_t>(u * static_cast<float>(nsurv)),
                  nsurv - 1U);
    }
    parent[t] = idx[src];
}

__global__ void union_audit_init_kernel(uint8_t* __restrict__ alive_in,
                                        uint32_t* __restrict__ root_in,
                                        uint32_t ntrials) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    alive_in[t] = 3U;
    root_in[t]  = t;
}

// Updates 2-bit survival (bit 0: base, bit 1: trial) and root ancestor for
// every slot using the exact same keep-one + refill-iid parent draw as
// evaluate_stage_kernel() / evaluate_stage_warp_kernel().
__global__ void union_audit_mark_kernel(const float* __restrict__ scores,
                                        const uint8_t* __restrict__ alive_in,
                                        const uint32_t* __restrict__ root_in,
                                        const uint32_t* __restrict__ n_in,
                                        uint8_t* __restrict__ alive_out,
                                        uint32_t* __restrict__ root_out,
                                        float th0,
                                        float th1,
                                        uint64_t seed,
                                        uint32_t stage,
                                        uint32_t ntrials) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= ntrials) {
        return;
    }
    const uint32_t nsurv = n_in[0];
    uint32_t src         = t;
    if (t >= nsurv) {
        const float u = eval_uniform(seed, eval_subseq(3U, stage, 0U, 0U, t));
        src = min(static_cast<uint32_t>(u * static_cast<float>(nsurv)),
                  nsurv - 1U);
    }
    const uint8_t prev = alive_in[src];
    const float sc     = scores[t];
    const uint8_t pass =
        static_cast<uint8_t>((sc > th0 ? 1U : 0U) | (sc > th1 ? 2U : 0U));
    alive_out[t] = static_cast<uint8_t>(prev & pass);
    root_out[t]  = root_in[src];
}

// Compacts union-survivor metadata into [0, k) and writes n_in[0] = max(k, 1).
// When k == 0, sets alive_in[0] = 0 so later stages stay extinct without a
// host-device sync inside the stage loop.
__global__ void
union_audit_compact_meta_kernel(const uint8_t* __restrict__ alive_out,
                                const uint32_t* __restrict__ root_out,
                                const uint32_t* __restrict__ idx,
                                const uint32_t* __restrict__ n_sel,
                                uint8_t* __restrict__ alive_in,
                                uint32_t* __restrict__ root_in,
                                uint32_t* __restrict__ n_in,
                                uint32_t ntrials) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t k = n_sel[0];
    if (i == 0U) {
        n_in[0] = (k > 0U) ? k : 1U;
        if (k == 0U) {
            alive_in[0] = 0U;
            root_in[0]  = 0U;
        }
    }
    if (i < k && i < ntrials) {
        const uint32_t src = idx[i];
        alive_in[i]        = alive_out[src];
        root_in[i]         = root_out[src];
    }
}

// Owning wrapper for a CUDA stream.
class CudaStream {
public:
    CudaStream() {
        cuda_utils::check_cuda_call(cudaStreamCreate(&m_stream),
                                    "cudaStreamCreate failed");
    }
    ~CudaStream() { cudaStreamDestroy(m_stream); }
    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&&)                 = delete;
    CudaStream& operator=(CudaStream&&)      = delete;
    operator cudaStream_t() const noexcept { return m_stream; } // NOLINT

private:
    cudaStream_t m_stream{nullptr};
};

// Signal bank of solve(): per trial, min over stages of (score - threshold),
// the same float arithmetic as detail::HostSignalBank.
__global__ void bank_margins_kernel(const float* __restrict__ scores,
                                    const float* __restrict__ thresholds,
                                    uint32_t nstages,
                                    uint32_t n,
                                    float* __restrict__ margins) {
    const uint32_t t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= n) {
        return;
    }
    float m = FLT_MAX;
    for (uint32_t s = 0; s < nstages; ++s) {
        m = fminf(m,
                  scores[(static_cast<SizeType>(s) * n) + t] - thresholds[s]);
    }
    margins[t] = m;
}

struct FloatMin {
    __device__ float operator()(float a, float b) const { return fminf(a, b); }
};

// Order-preserving map of floats to ints (an involution), for atomicMin.
__device__ __forceinline__ int ordered_float_key(int bits) {
    return bits >= 0 ? bits : bits ^ 0x7FFFFFFF;
}

// Per stage (blockIdx.y), the lowest score of the trials with margin > 0.
template <uint32_t kBlock>
__global__ __launch_bounds__(kBlock) void bank_minima_kernel(
    const float* __restrict__ scores,
    const float* __restrict__ margins,
    uint32_t n,
    int* __restrict__ minima_keys) {
    using BlockReduce = cub::BlockReduce<float, kBlock>;
    __shared__ typename BlockReduce::TempStorage temp;
    const uint32_t s = blockIdx.y;
    float m          = FLT_MAX;
    for (uint32_t t = (blockIdx.x * kBlock) + threadIdx.x; t < n;
         t += gridDim.x * kBlock) {
        if (margins[t] > 0.0F) {
            m = fminf(m, scores[(static_cast<SizeType>(s) * n) + t]);
        }
    }
    const float block_min = BlockReduce(temp).Reduce(m, FloatMin{});
    if (threadIdx.x == 0) {
        atomicMin(&minima_keys[s],
                  ordered_float_key(__float_as_int(block_min)));
    }
}

// SignalBank kept on the device: only margins (n floats) and minima
// (nstages floats) go to the host.
class DeviceSignalBank final : public detail::SignalBank {
public:
    DeviceSignalBank(int device_id, SizeType nstages, SizeType n)
        : m_device_id(device_id),
          m_nstages(nstages),
          m_n(n) {}

    SizeType size() const override { return m_n; }

    std::vector<float>
    margins(std::span<const float> thresholds) const override {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        compute_margins(thresholds, stream);
        std::vector<float> out(m_n);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(
                out.data(), thrust::raw_pointer_cast(m_margins_d.data()),
                m_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        return out;
    }

    std::vector<float>
    survivor_minima(std::span<const float> thresholds) const override {
        constexpr uint32_t kBlock = 256;
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        compute_margins(thresholds, stream);
        thrust::device_vector<int> keys(
            m_nstages, std::bit_cast<int>(std::numeric_limits<float>::max()));
        const auto blocks = static_cast<uint32_t>(
            std::min<SizeType>((m_n + kBlock - 1) / kBlock, 64));
        const dim3 grid(blocks, static_cast<uint32_t>(m_nstages));
        bank_minima_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
            scores(), thrust::raw_pointer_cast(m_margins_d.data()),
            static_cast<uint32_t>(m_n), thrust::raw_pointer_cast(keys.data()));
        cuda_utils::check_last_cuda_error("bank_minima_kernel");
        std::vector<int> host(m_nstages);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(host.data(), thrust::raw_pointer_cast(keys.data()),
                            m_nstages * sizeof(int), cudaMemcpyDeviceToHost,
                            stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        std::vector<float> out(m_nstages);
        std::ranges::transform(host, out.begin(), [](int key) {
            return std::bit_cast<float>(key >= 0 ? key : key ^ 0x7FFFFFFF);
        });
        return out;
    }

    /// The score matrix of simulate_h1_scores_device (one leading padding
    /// row: stage s at (s + 1) * n).
    thrust::device_vector<float>& matrix() { return m_matrix; }

private:
    const float* scores() const {
        return thrust::raw_pointer_cast(m_matrix.data()) + m_n;
    }

    void compute_margins(std::span<const float> thresholds,
                         cudaStream_t stream) const {
        if (thresholds.size() != m_nstages) {
            throw std::invalid_argument(
                "DeviceSignalBank: one threshold per stage");
        }
        constexpr uint32_t kBlock = 256;
        m_thresholds_d.assign(thresholds.begin(), thresholds.end());
        m_margins_d.resize(m_n);
        const auto blocks = static_cast<uint32_t>((m_n + kBlock - 1) / kBlock);
        bank_margins_kernel<<<blocks, kBlock, 0, stream>>>(
            scores(), thrust::raw_pointer_cast(m_thresholds_d.data()),
            static_cast<uint32_t>(m_nstages), static_cast<uint32_t>(m_n),
            thrust::raw_pointer_cast(m_margins_d.data()));
        cuda_utils::check_last_cuda_error("bank_margins_kernel");
    }

    int m_device_id;
    SizeType m_nstages;
    SizeType m_n;
    thrust::device_vector<float> m_matrix;
    mutable thrust::device_vector<float> m_thresholds_d;
    mutable thrust::device_vector<float> m_margins_d;
};

// Create a compound type for State
HighFive::CompoundType create_compound_state() {
    return {{"success_h0", HighFive::create_datatype<float>()},
            {"success_h1", HighFive::create_datatype<float>()},
            {"complexity", HighFive::create_datatype<float>()},
            {"complexity_cumul", HighFive::create_datatype<float>()},
            {"success_h1_cumul", HighFive::create_datatype<float>()},
            {"nbranches", HighFive::create_datatype<float>()},
            {"threshold", HighFive::create_datatype<float>()},
            {"cost", HighFive::create_datatype<float>()},
            {"threshold_prev", HighFive::create_datatype<float>()},
            {"success_h1_cumul_prev", HighFive::create_datatype<float>()},
            {"is_empty", HighFive::create_datatype<bool>()}};
}

void warn_threshold_saturation(std::span<const float> path,
                               std::span<const float> thresholds,
                               std::string_view who) {
    if (path.empty() || thresholds.empty()) {
        return;
    }
    const float ceiling = thresholds.back();
    for (SizeType s = 0; s < path.size(); ++s) {
        if (path[s] >= ceiling - 1e-5F) {
            spdlog::warn(
                "{}: selected threshold at stage {} ({:.4f}) saturates the "
                "threshold grid ceiling ({:.4f})",
                who, s, path[s], ceiling);
            return;
        }
    }
}

void warn_under_matched_boxcar(std::span<const SizeType> widths,
                               float ref_ducy,
                               SizeType nbins,
                               float s0) {
    if (widths.empty()) {
        return;
    }
    const double fwhm_bins = static_cast<double>(ref_ducy) *
                             static_cast<double>(nbins) *
                             std::sqrt(std::numbers::ln2 / std::numbers::ln10);
    if (static_cast<double>(widths.back()) < 1.2 * fwhm_bins) {
        spdlog::warn(
            "DynamicThresholdScheme: max boxcar width {} is narrower than "
            "1.2 * FWHM ({:.2f} bins for ref_ducy={:.3g}, nbins={}); "
            "profile boxcar S/N s0={:.4f} may be under-matched "
            "(increase ducy_max)",
            widths.back(), 1.2 * fwhm_bins, ref_ducy, nbins, s0);
    }
}

float compute_bias_snr(float snr_final, float profile_s0, SizeType nstages) {
    const float eff_snr =
        (profile_s0 == 1.0F)
            ? snr_final
            : static_cast<float>(static_cast<double>(snr_final) /
                                 static_cast<double>(profile_s0));
    return eff_snr / static_cast<float>(std::sqrt(nstages + 1));
}

} // namespace

// CUDA-specific implementation
class ThresholdsCudaCore {
public:
    ThresholdsCudaCore(
        std::span<const float> branching_pattern,
        float ref_ducy,
        SizeType nbins,
        SizeType ntrials,
        SizeType nprobs,
        float prob_min,
        float snr_final,
        SizeType nthresholds,
        float ducy_max,
        float wtsp,
        float beam_width,
        SizeType trials_start,
        std::string_view mode,
        SizeType batch_size,
        int device_id,
        std::optional<uint64_t> seed,
        bool simulate,
        std::string_view guess,
        float min_pd,
        float w_terminal,
        float beam_sigma,
        float reach_sigma,
        ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
        std::optional<DoubleProfileSpec> double_profile = std::nullopt,
        float wlse_tau_scale                            = 1.0F,
        std::span<const float> wlse_priors              = {})
        : m_branching_pattern(branching_pattern.begin(),
                              branching_pattern.end()),
          m_ref_ducy(ref_ducy),
          m_snr_final(snr_final),
          m_ntrials(ntrials),
          m_ducy_max(ducy_max),
          m_wtsp(wtsp),
          m_beam_width(beam_width),
          m_trials_start(trials_start),
          m_mode(dynamic_threshold_mode_from_string(mode)),
          m_score_mode(score_mode),
          m_wlse_tau_scale(wlse_tau_scale),
          m_batch_size(batch_size),
          m_device_id(device_id),
          m_seed(seed.value_or(std::random_device{}())),
          m_nbins(nbins),
          m_guess(guess),
          m_simulate(simulate) {
        detail::validate_wlse_mode_compat(
            m_score_mode, static_cast<double>(wlse_tau_scale), wlse_priors);
        const auto beam_guess = detail::beam_guess_from_string(guess);
        const bool shared     = is_shared_family(m_mode);
        if (m_simulate) {
            validate_inputs(nprobs, shared ? 0.5F : prob_min, snr_final,
                            nthresholds);
        } else {
            // Evaluation only (mode "descent" and the EP planner): any grid
            // and one stage are allowed, but the simulated signal and noise
            // must still be well defined.
            if (m_mode != DynamicThresholdMode::kImproved) {
                throw std::logic_error(
                    "ThresholdsCuda: an evaluation-only engine is mode "
                    "'improved'");
            }
            detail::validate_signal_inputs(
                {.branching_pattern = m_branching_pattern,
                 .ref_ducy          = m_ref_ducy,
                 .ducy_max          = m_ducy_max,
                 .wtsp              = m_wtsp,
                 .beam_width        = m_beam_width,
                 .prob_min          = prob_min,
                 .snr_final         = snr_final,
                 .nbins             = m_nbins,
                 .ntrials           = m_ntrials,
                 .nprobs            = nprobs,
                 .nthresholds       = nthresholds,
                 .batch_size        = m_batch_size},
                1, "ThresholdsCuda");
        }
        if (shared) {
            // The grid is anchored at the target: nprobs is the number of
            // bins from min_pd to 1 (prob_min is unused). The terminal
            // weight is a property of this mode only.
            if (!(min_pd > 0.0F && min_pd < 1.0F)) {
                throw std::invalid_argument(fmt::format(
                    "ThresholdsCuda: min_pd={} must be in (0, 1)", min_pd));
            }
            if (nprobs < 2) {
                throw std::invalid_argument(
                    "ThresholdsCuda: shared mode needs nprobs >= 2");
            }
            if (!(w_terminal >= 0.0F) || !is_finite(w_terminal)) {
                throw std::invalid_argument(
                    "ThresholdsCuda: w_terminal must be finite and >= 0");
            }
            m_min_pd = min_pd;
            m_w      = static_cast<double>(w_terminal);
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);

        // Host-side setup
        m_nbins_padded = (m_nbins + 3) & ~SizeType{3}; // multiple of 4
        m_profile.assign(m_nbins_padded, 0.0F);
        if (double_profile.has_value()) {
            detail::generate_double_folded_profile(
                std::span<float>(m_profile).first(m_nbins), m_nbins,
                *double_profile);
        } else {
            detail::fill_erf_dts_profile(
                std::span<float>(m_profile).first(m_nbins), m_nbins,
                m_ref_ducy);
        }
        m_probs   = shared ? detail::shared_probability_grid(min_pd, nprobs)
                           : detail::compute_probs(nprobs, prob_min);
        m_nprobs  = m_probs.size();
        m_nstages = m_branching_pattern.size();
        m_box_score_widths =
            detection::generate_box_width_trials(m_nbins, m_ducy_max, m_wtsp);
        if (*std::ranges::max_element(m_box_score_widths) >= m_nbins) {
            throw std::invalid_argument(
                fmt::format("ducy_max={} gives a box width >= nbins={}",
                            m_ducy_max, m_nbins));
        }
        m_profile_s0 = detail::compute_dts_profile_s0(
            std::span<const float>(m_profile).first(m_nbins),
            m_box_score_widths);
        if (!double_profile.has_value()) {
            warn_under_matched_boxcar(m_box_score_widths, m_ref_ducy, m_nbins,
                                      m_profile_s0);
        }
        if (m_score_mode == ScoreMode::kDoubleBoxcarGlrt) {
            m_double_c2  = detail::lookup_double_c2(m_nbins, m_box_score_widths,
                                                    /*multi_stage=*/true);
            m_use_double = 1U;
            const float amp = detail::compute_dts_double_amplitude(
                std::span<const float>(m_profile).first(m_nbins),
                m_box_score_widths, snr_final, m_double_c2);
            m_bias_snr = amp / static_cast<float>(std::sqrt(m_nstages + 1));
        } else {
            if (is_wlse_score_mode(m_score_mode)) {
                m_wlse_priors = detail::compute_wlse_priors(
                    m_nbins, m_box_score_widths, m_score_mode, wlse_priors);
            }
            m_bias_snr = compute_bias_snr(snr_final, m_profile_s0, m_nstages);
        }
        m_nh1      = std::min<SizeType>(kSharedH1PerTrial * m_ntrials,
                                        SizeType{1} << 20U);
        m_h1_words = (m_nh1 + 31) / 32;

        // Device constants (m_thresholds_d is uploaded once the grid ceiling
        // is finalized below; pilot H1 scores do not depend on m_thresholds_d).
        m_profile_d = m_profile;
        m_probs_d   = m_probs;
        std::vector<float2> wlse_priors_canon;
        const auto boxes = make_box_widths(
            m_box_score_widths, m_nbins, m_max_canon_width, m_wlse_priors,
            is_wlse_score_mode(m_score_mode) ? &wlse_priors_canon : nullptr);
        m_box_score_widths_d = boxes;
        if (is_wlse_score_mode(m_score_mode)) {
            m_wlse_priors_d = wlse_priors_canon;
        }
        std::vector<BoxWidth> by_len(m_nbins + 1, BoxWidth{0, 0.0F, 0.0F, 0U});
        for (const auto& box : boxes) {
            by_len[box.w] = box;
        }
        m_box_by_len_d = by_len;

        if (beam_guess == detail::BeamGuess::kWindow || shared) {
            // Data-driven beam from an unpruned signal simulation: the
            // feasibility window (improved "window": the whole window and
            // every transition), or in the shared modes the guided beam
            // around the pilot guess with reach-limited transitions.
            const auto pilot_sorted = simulate_h1_scores_sorted(
                detail::kWindowTrials, detail::derive_seed(m_seed, kPilotSalt));
            const SizeType p99_idx = std::min(
                static_cast<SizeType>(std::floor(
                    0.99 * static_cast<double>(detail::kWindowTrials))),
                detail::kWindowTrials - 1);
            const float pilot_h1_p99 =
                pilot_sorted[((m_nstages - 1) * detail::kWindowTrials) +
                             p99_idx];
            m_thresholds = detail::compute_thresholds(
                0.1F, std::max(snr_final + 5.0F, pilot_h1_p99), nthresholds);
            m_nthresholds  = m_thresholds.size();
            m_thresholds_d = m_thresholds;

            const auto stats = detail::pilot_stats(
                pilot_sorted, detail::kWindowTrials, m_branching_pattern,
                m_trials_start, m_probs.front());
            m_window          = stats.window;
            m_all_transitions = true;
            if (shared) {
                if (!(beam_sigma > 0.0F) || !(reach_sigma > 0.0F)) {
                    throw std::invalid_argument(
                        "ThresholdsCuda: beam_sigma and reach_sigma must be "
                        "positive");
                }
                m_guide_width = beam_sigma;
                m_guide_reach = reach_sigma;
            }
            if (m_guide_width > 0.0F) {
                m_score_sigma = stats.sigma;
                m_guess_pilot = stats.guess;
                m_guess_path  = m_guess_pilot;
                m_beam = detail::guided_beam(m_window, m_guess_path,
                                             m_score_sigma, m_guide_width);
            } else {
                m_beam = m_window;
                m_guess_path.resize(m_nstages);
                std::ranges::transform(
                    m_beam.lo, m_beam.hi, m_guess_path.begin(),
                    [](float lo, float hi) { return 0.5F * (lo + hi); });
            }
        } else {
            // The pilot's signal scores do not depend on the threshold grid,
            // so they come first and lift its ceiling as in the window beam.
            std::vector<float> pilot;
            float grid_max = snr_final + 5.0F;
            if (beam_guess == detail::BeamGuess::kPilot) {
                pilot =
                    simulate_h1_scores(detail::kPilotGuessTrials,
                                       detail::derive_seed(m_seed, kPilotSalt));
                grid_max = std::max(
                    grid_max, detail::last_stage_h1_p99(
                                  pilot, detail::kPilotGuessTrials, m_nstages));
            }
            m_thresholds =
                detail::compute_thresholds(0.1F, grid_max, nthresholds);
            m_nthresholds  = m_thresholds.size();
            m_thresholds_d = m_thresholds;
            if (beam_guess == detail::BeamGuess::kPilot) {
                m_guess_path = detail::pilot_guess_scheme(
                    pilot, detail::kPilotGuessTrials, m_branching_pattern,
                    m_trials_start);
            } else {
                m_guess_path = detail::guess_scheme(
                    m_nstages, snr_final, m_branching_pattern, m_trials_start);
            }
            m_beam = detail::centred_beam(m_guess_path, m_beam_width,
                                          m_thresholds.back());
        }
        // An evaluation-only engine needs neither the beam's pools nor the
        // search states.
        if (!m_simulate) {
            return;
        }
        SizeType max_beam = 0;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto beam_size = get_current_thresholds_idx(istage).size();
            if (beam_size == 0) {
                throw std::invalid_argument(fmt::format(
                    "Threshold beam of stage {} is empty (guess {:.3f}, "
                    "beam_width {}); increase beam_width or nthresholds",
                    istage, m_guess_path[istage], m_beam_width));
            }
            max_beam = std::max(max_beam, beam_size);
        }

        // Fold pools: one cell per (beam slot, prob bin), H0 + H1 rows each.
        // Only run() needs them, so they are allocated there: evaluate() and
        // a scheme that is never run hold no pools.
        m_max_beam           = max_beam;
        const SizeType cells = max_beam * m_nprobs;
        if (cells * 2 > std::numeric_limits<uint32_t>::max() ||
            m_ntrials > std::numeric_limits<uint32_t>::max() / 2 ||
            m_nthresholds * m_nprobs > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument(
                "ThresholdsCuda: problem size exceeds 32-bit "
                "cell indexing");
        }
        m_states.resize(m_nstages * m_nthresholds * m_nprobs, State{});
    }
    ~ThresholdsCudaCore()                                    = default;
    ThresholdsCudaCore(const ThresholdsCudaCore&)            = delete;
    ThresholdsCudaCore& operator=(const ThresholdsCudaCore&) = delete;
    ThresholdsCudaCore(ThresholdsCudaCore&&)                 = delete;
    ThresholdsCudaCore& operator=(ThresholdsCudaCore&&)      = delete;

    void run(SizeType thres_neigh) {
        check_simulate("run");
        if (thres_neigh == 0) {
            throw std::invalid_argument("thres_neigh must be positive");
        }
        timing::ScopeTimer timer("ThresholdsCuda::run");
        spdlog::debug("Running dynamic threshold scheme on CUDA ({} mode)",
                      mode_to_string(m_mode));
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        allocate_pools();
        const CudaStream stream;
        constexpr float kVarInit = 1.0F;
        constexpr float kVarAdd  = 1.0F;

        const SizeType neigh = m_all_transitions ? m_nthresholds : thres_neigh;
        // "window" beam: a first pass ranks cell candidates by cost so far;
        // in mode improved a second ranks them by cost so far plus the first
        // pass's cost to go of their noise survivors
        // (detail::cost_to_go_scheme).
        m_cost_to_go.clear();
        m_h1_bank_valid = false;
        if (!m_score_sigma.empty()) {
            m_guess_path = m_guess_pilot;
            m_beam = detail::guided_beam(m_window, m_guess_path, m_score_sigma,
                                         m_guide_width);
        }
        run_pass(neigh, kVarInit, kVarAdd, stream);
        // Mode shared stops after one pass.
        if (m_all_transitions && m_mode == DynamicThresholdMode::kImproved) {
            m_cost_to_go = detail::cost_to_go_scheme(
                m_states, m_thresholds, m_probs, m_nstages, m_nthresholds,
                m_nprobs, 8.0F, 4, m_w);
            if (!m_cost_to_go.empty()) {
                run_pass(neigh, kVarInit, kVarAdd, stream);
            }
        }
        if (is_shared_family(m_mode)) {
            detail::store_terminal_cost(m_states, m_nstages, m_nthresholds,
                                        m_nprobs, m_w);
        }
        m_thres_neigh = thres_neigh;
        warn_empty_stages();
        if (is_shared_family(m_mode)) {
            warn_threshold_saturation(
                selected_path(m_states, m_min_pd).thresholds, m_thresholds,
                "ThresholdsCuda");
        }
    }

    // One forward pass into m_states, from a fresh grid.
    void run_pass(SizeType neigh,
                  float var_init,
                  float var_add,
                  cudaStream_t stream) {
        thrust::fill(thrust::cuda::par.on(stream), m_states_d.begin(),
                     m_states_d.end(), State{});
        thrust::fill(thrust::cuda::par.on(stream), m_cell_keys_d.begin(),
                     m_cell_keys_d.end(), kEmptyKey);
        for (auto& v : m_ntrials_d) {
            thrust::fill(thrust::cuda::par.on(stream), v.begin(), v.end(), 0U);
        }
        run_improved(neigh, var_init, var_add, stream);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(m_states.data(),
                            thrust::raw_pointer_cast(m_states_d.data()),
                            m_states.size() * sizeof(State),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    /// Fold rows of each pool: H0 and H1 per (beam slot, prob bin) cell, or
    /// H0 only in shared mode (its H1 lives in bitmasks). At least the two
    /// rows of the initial virtual parent.
    SizeType pool_rows_count() const {
        const SizeType rows_per_cell = is_shared_family(m_mode) ? 1 : 2;
        return std::max<SizeType>(m_max_beam * m_nprobs * rows_per_cell, 2) *
               m_ntrials;
    }

    /// Device bytes of the pools and state grid that run() allocates.
    SizeType run_memory_bytes() const {
        const SizeType pool_rows = pool_rows_count();
        // Shared mode: the H1 score matrix, its chunked simulation's fold
        // buffers, and the survivor and pass bitmasks.
        const SizeType shared_bytes =
            is_shared_family(m_mode)
                ? ((m_nstages + 1) * m_nh1 * sizeof(float)) +
                      (2 * h1_chunk_trials(m_nh1) * m_nbins_padded *
                       sizeof(float)) +
                      (((2 * m_max_beam * m_nprobs) + m_max_beam) * m_h1_words *
                       sizeof(uint32_t))
                : 0;
        return (2 * pool_rows * m_nbins_padded * sizeof(float)) +
               (pool_rows * (2 * sizeof(uint32_t) + sizeof(float))) +
               (m_states.size() * sizeof(State)) + shared_bytes;
    }

    std::vector<State> get_states() const {
        check_simulate("get_states");
        return m_states;
    }
    std::vector<float> get_thresholds() const { return m_thresholds; }
    std::vector<float> get_probs() const { return m_probs; }

    std::vector<SizeType> get_current_thresholds_idx(SizeType istage) const {
        return detail::beam_indices(m_thresholds, m_beam.lo[istage],
                                    m_beam.hi[istage]);
    }

    std::vector<float> get_branching_pattern() const {
        return m_branching_pattern;
    }
    std::vector<float> get_profile() const { return m_profile; }
    SizeType get_nstages() const { return m_nstages; }
    SizeType get_nthresholds() const { return m_nthresholds; }
    SizeType get_nprobs() const { return m_nprobs; }
    std::vector<SizeType> get_box_score_widths() const {
        return m_box_score_widths;
    }

    // Static per-stage layout of the search. Stage s reads the
    // beam of stage s-1 (stage 0 reads a virtual one-threshold beam holding
    // the initial state); its transitions are pairs x nprobs items.
    struct StagePlan {
        uint32_t beam_prev_offset;
        uint32_t n_beam_prev;
        uint32_t beam_cur_offset;
        uint32_t n_beam_cur;
        uint32_t pair_offset; // also the offset of the item order / nprobs
        uint32_t n_pairs;
    };

    struct StagePlans {
        std::vector<StagePlan> stages;
        thrust::device_vector<uint32_t> beams_d;
        thrust::device_vector<ThresholdPairItem> pairs_d;
        SizeType max_items{1};
        SizeType max_parents{1};
    };

    /// Guided beam: a transition may change the offset from the guess by at
    /// most m_guide_reach sigma_s (0: any transition).
    bool within_reach(SizeType istage, SizeType ithres, SizeType jthres) const {
        if (m_score_sigma.empty() || m_guide_reach <= 0.0F) {
            return true;
        }
        return detail::within_reach(
            m_thresholds[ithres], m_guess_path[istage], m_thresholds[jthres],
            m_guess_path[istage - 1], m_score_sigma[istage], m_guide_reach);
    }

    StagePlans build_stage_plans(SizeType thres_neigh) const {
        StagePlans plans;
        plans.stages.resize(m_nstages);
        std::vector<uint32_t> beams_flat = {0U}; // virtual beam before stage 0
        std::vector<ThresholdPairItem> pairs_flat;
        std::vector<SizeType> beam_prev_idx = {0};
        uint32_t beam_prev_offset           = 0;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto beam_cur_idx = get_current_thresholds_idx(istage);
            auto& plan              = plans.stages[istage];
            plan.beam_prev_offset   = beam_prev_offset;
            plan.n_beam_prev     = static_cast<uint32_t>(beam_prev_idx.size());
            plan.beam_cur_offset = static_cast<uint32_t>(beams_flat.size());
            plan.n_beam_cur      = static_cast<uint32_t>(beam_cur_idx.size());
            plan.pair_offset     = static_cast<uint32_t>(pairs_flat.size());
            for (const auto ithres : beam_cur_idx) {
                beams_flat.push_back(static_cast<uint32_t>(ithres));
            }
            if (istage == 0) {
                for (SizeType islot = 0; islot < beam_cur_idx.size(); ++islot) {
                    pairs_flat.push_back(ThresholdPairItem{
                        static_cast<uint32_t>(beam_cur_idx[islot]),
                        static_cast<uint32_t>(islot), 0U, 0U});
                }
            } else {
                std::vector<int32_t> prev_slot_of_thresh(m_nthresholds, -1);
                for (uint32_t slot = 0; slot < beam_prev_idx.size(); ++slot) {
                    prev_slot_of_thresh[beam_prev_idx[slot]] =
                        static_cast<int32_t>(slot);
                }
                for (SizeType islot = 0; islot < beam_cur_idx.size(); ++islot) {
                    const auto ithres = beam_cur_idx[islot];
                    for (const SizeType jthres :
                         utils::find_neighbouring_indices(beam_prev_idx, ithres,
                                                          thres_neigh)) {
                        const int32_t jslot = prev_slot_of_thresh[jthres];
                        if (jslot < 0 ||
                            !within_reach(istage, ithres, jthres)) {
                            continue;
                        }
                        pairs_flat.push_back(
                            ThresholdPairItem{static_cast<uint32_t>(ithres),
                                              static_cast<uint32_t>(islot),
                                              static_cast<uint32_t>(jthres),
                                              static_cast<uint32_t>(jslot)});
                    }
                }
            }
            plan.n_pairs =
                static_cast<uint32_t>(pairs_flat.size()) - plan.pair_offset;
            const SizeType n_items =
                static_cast<SizeType>(plan.n_pairs) * m_nprobs;
            plans.max_items = std::max(plans.max_items, n_items);
            plans.max_parents =
                std::max(plans.max_parents,
                         static_cast<SizeType>(plan.n_beam_prev) * m_nprobs);
            beam_prev_offset = plan.beam_cur_offset;
            beam_prev_idx    = beam_cur_idx;
        }
        plans.beams_d = beams_flat;
        plans.pairs_d = pairs_flat;
        return plans;
    }

    TrialSimParams
    trial_sim_params(float var_in, float var_add, SizeType stage) const {
        const float wlse_tau =
            is_wlse_score_mode(m_score_mode)
                ? detail::wlse_stage_tau(m_snr_final, stage, m_nstages,
                                         m_wlse_tau_scale)
                : 0.0F;
        return TrialSimParams{
            .profile    = thrust::raw_pointer_cast(m_profile_d.data()),
            .widths     = thrust::raw_pointer_cast(m_box_score_widths_d.data()),
            .box_by_len = thrust::raw_pointer_cast(m_box_by_len_d.data()),
            .nwidths    = static_cast<uint32_t>(m_box_score_widths_d.size()),
            .nbins      = static_cast<uint32_t>(m_nbins),
            .nbins_padded = static_cast<uint32_t>(m_nbins_padded),
            .bias_snr     = m_bias_snr,
            .var_in       = var_in,
            .var_add      = var_add,
            .seed         = m_seed,
            .double_c2    = m_double_c2,
            .use_double   = m_use_double,
            .wlse_priors =
                m_wlse_priors_d.empty()
                    ? nullptr
                    : thrust::raw_pointer_cast(m_wlse_priors_d.data()),
            .wlse_tau     = wlse_tau,
            .wlse_nwidths = static_cast<uint32_t>(m_box_score_widths.size())};
    }

    template <typename F> void with_scorer(F&& f) const {
        dispatch_scorer(m_nbins, m_nbins_padded, m_max_canon_width,
                        /*allow_reg=*/m_score_mode == ScoreMode::kBoxcarGlrt,
                        /*use_wlse=*/is_wlse_score_mode(m_score_mode),
                        std::forward<F>(f));
    }

    // Writes the initial folds as the single parent cell 0 of `folds` and
    // sets up the RNG offsets that follow them.
    void simulate_initial_folds(float* folds,
                                uint32_t* ntrials_desc,
                                unsigned long long* rng_state,
                                float var_init,
                                cudaStream_t stream) const {
        const auto ntrials                  = static_cast<uint32_t>(m_ntrials);
        constexpr SizeType kThreadsPerBlock = 256;
        const dim3 block_dim(kThreadsPerBlock);
        const dim3 grid_dim((2 * m_ntrials + kThreadsPerBlock - 1) /
                            kThreadsPerBlock);
        cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
        simulate_folds_init_kernel<<<grid_dim, block_dim, 0, stream>>>(
            folds, thrust::raw_pointer_cast(m_profile_d.data()), m_nbins_padded,
            m_bias_snr, var_init, m_seed, 0, ntrials);
        cuda_utils::check_last_cuda_error("simulate_folds_init_kernel");
        const uint32_t init_desc[2]          = {ntrials, ntrials};
        const unsigned long long rng_init[2] = {2ULL * ntrials, 0ULL};
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(ntrials_desc, init_desc, sizeof(init_desc),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(rng_state, rng_init, sizeof(rng_init),
                            cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync failed");
    }

    /// Noise survivors a transition must show to count at full weight in the
    /// ranking surrogate: 8 of 1024 trials, the same fraction at any ntrials.
    static uint32_t shared_min_support(uint32_t ntrials) {
        return std::clamp<uint32_t>((ntrials + 64U) / 128U, 1U, ntrials);
    }

    /// Weight of a candidate's noise survivors in its rank at stage @p istage:
    /// the first pass's cost to go; in mode shared the last stage always
    /// weighs w (its survivors go on to the next processing step).
    float rank_weight(SizeType istage) const {
        if (is_shared_family(m_mode) && istage + 1 == m_nstages) {
            return static_cast<float>(m_w);
        }
        return m_cost_to_go.empty() ? 0.0F : m_cost_to_go[istage];
    }

    void run_improved(SizeType thres_neigh,
                      float var_init,
                      float var_add,
                      cudaStream_t stream) {
        constexpr uint32_t kCompactBlock = 1024;
        constexpr uint32_t kSimBlock     = 256;
        constexpr uint32_t kDecideBlock  = 256;
        constexpr uint32_t kCommitBlock  = 256;
        const auto ntrials               = static_cast<uint32_t>(m_ntrials);
        const auto nprobs                = static_cast<uint32_t>(m_nprobs);
        const auto grid_stride =
            static_cast<SizeType>(m_nthresholds) * m_nprobs;

        const auto plans = build_stage_plans(thres_neigh);
        thrust::device_vector<uint2> counts_d(plans.max_items);
        thrust::device_vector<State> cand_states_d(plans.max_items);
        thrust::device_vector<ParentCandidate> parents_d(plans.max_parents);
        thrust::device_vector<uint32_t> n_parents_d(1, 0U);
        thrust::device_vector<unsigned long long> rng_state_d(2);
        thrust::device_vector<State> init_states_d(m_nprobs, State{});
        init_states_d[0] = State::initial();

        // Shared mode: one unpruned H1 simulation scores every stage; cells
        // carry bitmasks of the shared trials they keep.
        const bool shared      = is_shared_family(m_mode);
        const auto nh1         = static_cast<uint32_t>(m_nh1);
        const auto h1_words    = static_cast<uint32_t>(m_h1_words);
        const uint32_t nbranch = shared ? 1U : 2U;
        uint32_t* h1_mask[2]   = {nullptr, nullptr};
        uint32_t* h1_pass      = nullptr;
        if (shared) {
            // One simulation per run(): every stage counts on the same
            // trials.
            if (!m_h1_bank_valid) {
                simulate_h1_scores_device(
                    m_nh1, detail::derive_seed(m_seed, kSharedSalt), stream,
                    m_h1_scores_d, m_h1_folds_d);
                m_h1_bank_valid = true;
            }
            h1_mask[0] = thrust::raw_pointer_cast(m_h1_mask_d[0].data());
            h1_mask[1] = thrust::raw_pointer_cast(m_h1_mask_d[1].data());
            h1_pass    = thrust::raw_pointer_cast(m_h1_pass_d.data());
            // The virtual parent (cell 0 of the odd buffer) keeps them all
            std::vector<uint32_t> all(m_h1_words, 0xFFFFFFFFU);
            if (const uint32_t tail = nh1 % 32U; tail != 0) {
                all.back() = (1U << tail) - 1U;
            }
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(h1_mask[1], all.data(),
                                all.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync failed");
        }

        // Ping-pong buffers: index (s & 1) is written at stage s.
        float* sim[2] = {thrust::raw_pointer_cast(m_folds_d[0].data()),
                         thrust::raw_pointer_cast(m_folds_d[1].data())};
        uint32_t* ntrials_desc[2] = {
            thrust::raw_pointer_cast(m_ntrials_d[0].data()),
            thrust::raw_pointer_cast(m_ntrials_d[1].data())};
        uint32_t* src_desc[2] = {thrust::raw_pointer_cast(m_src_d[0].data()),
                                 thrust::raw_pointer_cast(m_src_d[1].data())};
        uint32_t* idx_desc[2] = {thrust::raw_pointer_cast(m_idx_d[0].data()),
                                 thrust::raw_pointer_cast(m_idx_d[1].data())};
        float* scores         = thrust::raw_pointer_cast(m_scores_d.data());

        // Initial folds: the single virtual parent cell 0 of the odd
        // buffers, with an identity survivor map.
        cuda_utils::check_cuda_call(
            cudaMemsetAsync(src_desc[1], 0, sizeof(uint32_t), stream),
            "cudaMemsetAsync failed");
        thrust::transform(thrust::cuda::par.on(stream),
                          thrust::counting_iterator<uint32_t>(0),
                          thrust::counting_iterator<uint32_t>(2 * ntrials),
                          m_idx_d[1].begin(), ModuloFunctor{ntrials});
        simulate_initial_folds(sim[1], ntrials_desc[1],
                               thrust::raw_pointer_cast(rng_state_d.data()),
                               var_init, stream);
        if (shared) {
            // H1 count of the virtual parent: every shared trial
            cuda_utils::check_cuda_call(
                cudaMemcpyAsync(ntrials_desc[1] + 1, &nh1, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync failed");
        }

        // Minimum noise support of a transition in the ranking surrogate
        // (shared mode): see decide_parents_kernel. 1 elsewhere (no effect:
        // a transition always has one noise survivor).
        const uint32_t min_support = shared ? shared_min_support(ntrials) : 1U;

        float var_in = var_init;
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const auto& plan     = plans.stages[istage];
            const uint32_t cur   = istage & 1U;
            const uint32_t prev  = cur ^ 1U;
            const auto nbranches = m_branching_pattern[istage];
            const State* prev_states =
                istage == 0 ? thrust::raw_pointer_cast(init_states_d.data())
                            : thrust::raw_pointer_cast(m_states_d.data()) +
                                  ((istage - 1) * grid_stride);
            State* cur_states = thrust::raw_pointer_cast(m_states_d.data()) +
                                (istage * grid_stride);
            const uint32_t* beams =
                thrust::raw_pointer_cast(plans.beams_d.data());
            const ThresholdPairItem* pairs =
                thrust::raw_pointer_cast(plans.pairs_d.data()) +
                plan.pair_offset;

            compact_parents_kernel<kCompactBlock>
                <<<1, kCompactBlock, 0, stream>>>(
                    beams + plan.beam_prev_offset, plan.n_beam_prev, nprobs,
                    prev_states, ntrials_desc[prev],
                    thrust::raw_pointer_cast(parents_d.data()),
                    thrust::raw_pointer_cast(n_parents_d.data()),
                    thrust::raw_pointer_cast(rng_state_d.data()),
                    istage == 0 ? 1U : static_cast<uint32_t>(m_batch_size),
                    ntrials);
            cuda_utils::check_last_cuda_error("compact_parents_kernel");

            if (shared && plan.n_beam_cur > 0) {
                const SizeType n_words =
                    static_cast<SizeType>(plan.n_beam_cur) * h1_words;
                const dim3 grid_dim((n_words + kSimBlock - 1) / kSimBlock);
                cuda_utils::check_kernel_launch_params(grid_dim,
                                                       dim3(kSimBlock));
                h1_pass_kernel<<<grid_dim, kSimBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(m_h1_scores_d.data()) +
                        ((istage + 1) * m_nh1),
                    beams + plan.beam_cur_offset, plan.n_beam_cur,
                    thrust::raw_pointer_cast(m_thresholds_d.data()), nh1,
                    h1_words, h1_pass);
                cuda_utils::check_last_cuda_error("h1_pass_kernel");
            }
            const SizeType sim_threads =
                static_cast<SizeType>(plan.n_beam_prev) * m_nprobs * nbranch *
                m_ntrials;
            if (sim_threads > 0) {
                const dim3 grid_dim((sim_threads + kSimBlock - 1) / kSimBlock);
                const dim3 block_dim(kSimBlock);
                cuda_utils::check_kernel_launch_params(grid_dim, block_dim);
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::simulate_score_parents(
                        grid_dim, block_dim, stream,
                        thrust::raw_pointer_cast(parents_d.data()),
                        thrust::raw_pointer_cast(n_parents_d.data()),
                        thrust::raw_pointer_cast(rng_state_d.data()), sim[prev],
                        ntrials_desc[prev], src_desc[prev], idx_desc[prev],
                        sim[cur], scores,
                        trial_sim_params(var_in, var_add, istage), ntrials,
                        nprobs, nbranch);
                });
                cuda_utils::check_last_cuda_error(
                    "simulate_score_parents_kernel");
            }

            const SizeType n_items =
                static_cast<SizeType>(plan.n_pairs) * m_nprobs;
            if (n_items > 0) {
                decide_parents_kernel<kDecideBlock>
                    <<<n_items, kDecideBlock, 0, stream>>>(
                        pairs, prev_states, ntrials_desc[prev], scores,
                        thrust::raw_pointer_cast(m_thresholds_d.data()),
                        thrust::raw_pointer_cast(m_probs_d.data()),
                        thrust::raw_pointer_cast(counts_d.data()),
                        thrust::raw_pointer_cast(cand_states_d.data()),
                        thrust::raw_pointer_cast(m_cell_keys_d.data()), ntrials,
                        nprobs, nbranches, h1_mask[prev], h1_pass, h1_words,
                        rank_weight(istage), min_support);
                cuda_utils::check_last_cuda_error("decide_parents_kernel");
            }
            const SizeType n_out_cells =
                static_cast<SizeType>(plan.n_beam_cur) * m_nprobs;
            if (n_out_cells > 0) {
                commit_parents_kernel<kCommitBlock>
                    <<<n_out_cells, kCommitBlock, 0, stream>>>(
                        beams + plan.beam_cur_offset, pairs,
                        thrust::raw_pointer_cast(counts_d.data()),
                        thrust::raw_pointer_cast(cand_states_d.data()),
                        cur_states,
                        thrust::raw_pointer_cast(m_cell_keys_d.data()), scores,
                        thrust::raw_pointer_cast(m_thresholds_d.data()),
                        ntrials_desc[cur], src_desc[cur], idx_desc[cur],
                        ntrials, nprobs, h1_mask[prev], h1_pass, h1_mask[cur],
                        h1_words);
                cuda_utils::check_last_cuda_error("commit_parents_kernel");
            }
            var_in += var_add;
        }
    }

    std::string save(const std::string& outdir = "./") const {
        check_simulate("save");
        const std::filesystem::path filebase = fmt::format(
            "dynscheme_{}_nstages_{:03d}_nthresh_{:03d}_nprobs_{:03d}_"
            "ntrials_{:04d}_snr_{:04.1f}_ducy_{:04.2f}_beam_{:03.1f}.h5",
            mode_to_string(m_mode), m_nstages, m_nthresholds, m_nprobs,
            m_ntrials, m_snr_final, m_ref_ducy, m_beam_width);
        std::filesystem::create_directories(outdir);
        const std::filesystem::path filepath =
            std::filesystem::path(outdir) / filebase;
        HighFive::File file(filepath, HighFive::File::Overwrite);
        // Save simple attributes
        file.createAttribute("ntrials", m_ntrials);
        file.createAttribute("snr_final", m_snr_final);
        file.createAttribute("profile_boxcar_s0", m_profile_s0);
        file.createAttribute("ref_ducy", m_ref_ducy);
        file.createAttribute("ducy_max", m_ducy_max);
        file.createAttribute("wtsp", m_wtsp);
        file.createAttribute("beam_width", m_beam_width);
        file.createAttribute("mode", mode_to_string(m_mode));
        file.createAttribute("score_mode",
                             std::string(detection::to_string(m_score_mode)));
        file.createAttribute("double_c2", m_double_c2);
        if (is_wlse_score_mode(m_score_mode)) {
            file.createAttribute("wlse_tau_scale", m_wlse_tau_scale);
            file.createDataSet("wlse_priors", m_wlse_priors);
        }
        file.createAttribute("guess", m_guess);
        file.createAttribute("seed", m_seed);
        file.createAttribute("batch_size", m_batch_size);
        file.createAttribute("thres_neigh", m_thres_neigh);
        if (is_shared_family(m_mode)) {
            file.createAttribute("min_pd", m_min_pd);
            file.createAttribute("w_terminal", m_w);
            file.createAttribute("beam_sigma", m_guide_width);
            file.createAttribute("reach_sigma", m_guide_reach);
        }

        // Create dataset creation property list and enable compression
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1024}));
        props.add(HighFive::Deflate(9));

        // Save arrays
        file.createDataSet("branching_pattern", m_branching_pattern);
        file.createDataSet("profile", m_profile);
        file.createDataSet("thresholds", m_thresholds);
        file.createDataSet("probs", m_probs);
        file.createDataSet("guess_path", m_guess_path);
        file.createDataSet("beam_lo", m_beam.lo);
        file.createDataSet("beam_hi", m_beam.hi);
        if (!m_guess_pilot.empty()) {
            file.createDataSet("guess_path_pilot", m_guess_pilot);
        }
        // Define the 3D dataspace for states
        std::vector<SizeType> dims = {m_nstages, m_nthresholds, m_nprobs};
        HighFive::DataSetCreateProps props_states;
        std::vector<hsize_t> chunk_dims(dims.begin(), dims.end());
        props_states.add(HighFive::Chunking(chunk_dims));
        auto dataset =
            file.createDataSet("states", HighFive::DataSpace(dims),
                               create_compound_state(), props_states);
        dataset.write_raw(m_states.data());
        spdlog::info("Saved dynamic threshold scheme to {}", filepath.string());
        return filepath.string();
    }

    uint64_t get_seed() const { return m_seed; }

    /// Mode shared: the path of the lowest C / Pd (w included) among the
    /// final cells that meet min_pd.
    detail::SearchPath selected_path(std::span<const State> states,
                                     float min_pd) const {
        return detail::search_path(
            states, m_thresholds, m_probs, m_nstages, m_nthresholds, m_nprobs,
            detail::best_terminal_cell(states, m_nstages, m_nthresholds,
                                       m_nprobs, min_pd, m_w),
            m_w);
    }

    /// The shared H1 trials of the last run(), stage-major (nstages x nh1).
    std::vector<float> shared_h1_bank() const {
        if (!is_shared_family(m_mode) || !m_h1_bank_valid) {
            throw std::logic_error(
                "ThresholdsCuda::shared_h1_bank: needs run() in mode "
                "'shared'");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        std::vector<float> out(m_nstages * m_nh1);
        // One leading padding row, then stage s at (s + 1) * nh1.
        cuda_utils::check_cuda_call(
            cudaMemcpy(out.data(),
                       thrust::raw_pointer_cast(m_h1_scores_d.data()) + m_nh1,
                       out.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy failed");
        return out;
    }

    /// Frees the pools allocate_pools() made; run() allocates them again.
    void release_search_memory() {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto drop = [](auto& v) {
            using V = std::remove_reference_t<decltype(v)>;
            V().swap(v);
        };
        for (auto& v : m_folds_d) {
            drop(v);
        }
        for (auto& v : m_ntrials_d) {
            drop(v);
        }
        for (auto& v : m_src_d) {
            drop(v);
        }
        for (auto& v : m_idx_d) {
            drop(v);
        }
        for (auto& v : m_h1_mask_d) {
            drop(v);
        }
        for (auto& v : m_h1_folds_d) {
            drop(v);
        }
        drop(m_scores_d);
        drop(m_h1_pass_d);
        drop(m_h1_scores_d);
        drop(m_cell_keys_d);
        drop(m_states_d);
        m_h1_bank_valid = false;
    }

    std::vector<float> get_best_path_thresholds(float min_pd) const {
        check_simulate("get_best_path_thresholds");
        if (is_shared_family(m_mode)) {
            auto path = selected_path(m_states, min_pd);
            if (!path.thresholds.empty()) {
                warn_threshold_saturation(path.thresholds, m_thresholds,
                                          "ThresholdsCuda");
                return std::move(path.thresholds);
            }
        }
        auto fallback = detail::get_best_path_thresholds(
            std::span<const State>(m_states.data(), m_states.size()),
            m_thresholds, m_probs, m_nstages, m_nthresholds, m_nprobs, min_pd);
        warn_threshold_saturation(fallback, m_thresholds, "ThresholdsCuda");
        return fallback;
    }

    /// Fresh sequential Monte Carlo of one fixed schedule. With @p h0_only the
    /// H1 branch is skipped (success_h1 = 1 in the states); the H0 states are
    /// identical to the full evaluation's, whose branches use independent
    /// streams.
    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                std::optional<uint64_t> seed,
                                bool h0_only) const {
        detail::check_schedule(thresholds, m_nstages, ntrials,
                               "ThresholdsCuda::evaluate");
        const uint64_t eval_seed = seed.value_or(std::random_device{}());
        const auto ntrials_u     = static_cast<uint32_t>(ntrials);
        const auto padded        = static_cast<uint32_t>(m_nbins_padded);
        const uint32_t nbr       = h0_only ? 1U : 2U;
        const SizeType rows      = nbr * ntrials * m_nbins_padded;

        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> scores(nbr * ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(nbr * ntrials);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        // counts[2 * (s + 1) + branch]: survivors after stage s; [0, 1]: start
        thrust::device_vector<uint32_t> counts(2 * (m_nstages + 1), ntrials_u);
        size_t temp_bytes = 0;
        cuda_utils::check_cuda_call(
            cub::DeviceSelect::If(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                AboveThreshold{thrust::raw_pointer_cast(scores.data()), 0.0F},
                stream),
            "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);

        constexpr uint32_t kBlock = 256;
        {
            const dim3 grid((nbr * ntrials + kBlock - 1) / kBlock);
            cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
            // Row 0..ntrials-1 is H0; with h0_only the H1 rows are not made.
            simulate_folds_init_eval_kernel<<<grid, kBlock, 0, stream>>>(
                thrust::raw_pointer_cast(buf_a.data()),
                thrust::raw_pointer_cast(m_profile_d.data()), padded,
                m_bias_snr, 1.0F, eval_seed, ntrials_u, 0U, nbr);
            cuda_utils::check_last_cuda_error(
                "simulate_folds_init_eval_kernel");
        }

        float var_in            = 1.0F;
        constexpr float kVarAdd = 1.0F;
        float* cur_in           = thrust::raw_pointer_cast(buf_a.data());
        float* cur_out          = thrust::raw_pointer_cast(buf_b.data());
        const uint32_t nthreads = nbr * ntrials_u;
        const dim3 grid((nthreads + kBlock - 1) / kBlock);
        cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = trial_sim_params(var_in, kVarAdd, istage);
            params.seed           = eval_seed;
            uint32_t* n_in =
                thrust::raw_pointer_cast(counts.data()) + (2 * istage);
            uint32_t* n_out =
                thrust::raw_pointer_cast(counts.data()) + (2 * (istage + 1));
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream, cur_in, n_in, cur_out,
                    thrust::raw_pointer_cast(scores.data()), params, ntrials_u,
                    static_cast<uint32_t>(istage), 0U, 0U, nthreads);
            });
            cuda_utils::check_last_cuda_error("evaluate_stage_kernel");
            for (uint32_t b = 0; b < nbr; ++b) {
                cuda_utils::check_cuda_call(
                    cub::DeviceSelect::If(
                        thrust::raw_pointer_cast(temp.data()), temp_bytes,
                        thrust::counting_iterator<uint32_t>(0),
                        thrust::raw_pointer_cast(idx.data()) + (b * ntrials),
                        thrust::raw_pointer_cast(n_sel.data()) + b, ntrials_u,
                        AboveThreshold{thrust::raw_pointer_cast(scores.data()) +
                                           (b * ntrials),
                                       thresholds[istage]},
                        stream),
                    "cub::DeviceSelect::If failed");
            }
            evaluate_gather_kernel<<<grid, kBlock, 0, stream>>>(
                cur_out, thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), cur_in, ntrials_u,
                padded, nbr);
            cuda_utils::check_last_cuda_error("evaluate_gather_kernel");
            evaluate_finalize_kernel<kBlock><<<nbr, kBlock, 0, stream>>>(
                cur_out, thrust::raw_pointer_cast(scores.data()),
                thrust::raw_pointer_cast(n_sel.data()), cur_in, n_out,
                ntrials_u, padded);
            cuda_utils::check_last_cuda_error("evaluate_finalize_kernel");
            var_in += kVarAdd;
            // Compacted survivors were written into cur_in. The next stage
            // reads cur_in and writes cur_out, so the pointers stay as they
            // are.
        }
        std::vector<uint32_t> counts_h(counts.size());
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(counts_h.data(),
                            thrust::raw_pointer_cast(counts.data()),
                            counts_h.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");

        std::vector<State> states(m_nstages);
        State prev            = State::initial();
        const float ntrials_f = static_cast<float>(ntrials);
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const uint32_t c0 = counts_h[2 * (istage + 1)];
            const uint32_t c1 =
                h0_only ? ntrials_u : counts_h[(2 * (istage + 1)) + 1];
            const float success_h0 = static_cast<float>(c0) / ntrials_f;
            const float success_h1 = static_cast<float>(c1) / ntrials_f;
            State next = prev.gen_next(thresholds[istage], success_h0,
                                       success_h1, m_branching_pattern[istage]);
            states[istage] = next;
            prev           = next;
            if (c1 == 0) {
                break; // later stages stay empty
            }
        }
        return states;
    }

    /// One noise (H0) evaluation of @p thresholds that keeps, per stage,
    /// every trial's score and the slot of the previous stage it continues
    /// (evaluate()'s streams and arithmetic for @p seed, H0 branch only).
    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const {
        detail::check_schedule(thresholds, m_nstages, ntrials,
                               "ThresholdsCuda::simulate_h0_genealogy");
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = ntrials * m_nbins_padded;

        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> scores(m_nstages * ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> parent(m_nstages * ntrials, 0U);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        thrust::device_vector<uint32_t> counts(2 * (m_nstages + 1), ntrials_u);
        size_t temp_bytes = 0;
        cuda_utils::check_cuda_call(
            cub::DeviceSelect::If(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                AboveThreshold{thrust::raw_pointer_cast(scores.data()), 0.0F},
                stream),
            "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);

        constexpr uint32_t kBlock = 256;
        const dim3 grid((ntrials_u + kBlock - 1) / kBlock);
        cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
        simulate_folds_init_eval_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(buf_a.data()),
            thrust::raw_pointer_cast(m_profile_d.data()), padded, m_bias_snr,
            1.0F, seed, ntrials_u, 0U, 1U);
        cuda_utils::check_last_cuda_error("simulate_folds_init_eval_kernel");

        float var_in            = 1.0F;
        constexpr float kVarAdd = 1.0F;
        float* cur_in           = thrust::raw_pointer_cast(buf_a.data());
        float* cur_out          = thrust::raw_pointer_cast(buf_b.data());
        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = trial_sim_params(var_in, kVarAdd, istage);
            params.seed           = seed;
            uint32_t* n_in =
                thrust::raw_pointer_cast(counts.data()) + (2 * istage);
            uint32_t* n_out =
                thrust::raw_pointer_cast(counts.data()) + (2 * (istage + 1));
            float* stage_scores =
                thrust::raw_pointer_cast(scores.data()) + (istage * ntrials);
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream, cur_in, n_in, cur_out, stage_scores,
                    params, ntrials_u, static_cast<uint32_t>(istage), 0U, 0U,
                    ntrials_u);
            });
            cuda_utils::check_last_cuda_error("evaluate_stage_kernel");
            cuda_utils::check_cuda_call(
                cub::DeviceSelect::If(
                    thrust::raw_pointer_cast(temp.data()), temp_bytes,
                    thrust::counting_iterator<uint32_t>(0),
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                    AboveThreshold{stage_scores, thresholds[istage]}, stream),
                "cub::DeviceSelect::If failed");
            if (istage + 1 < m_nstages) {
                genealogy_parent_kernel<<<grid, kBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(idx.data()),
                    thrust::raw_pointer_cast(n_sel.data()),
                    thrust::raw_pointer_cast(parent.data()) +
                        (istage * ntrials),
                    seed, static_cast<uint32_t>(istage + 1), ntrials_u);
                cuda_utils::check_last_cuda_error("genealogy_parent_kernel");
            }
            evaluate_gather_kernel<<<grid, kBlock, 0, stream>>>(
                cur_out, thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), cur_in, ntrials_u,
                padded, 1U);
            cuda_utils::check_last_cuda_error("evaluate_gather_kernel");
            evaluate_finalize_kernel<kBlock><<<1, kBlock, 0, stream>>>(
                cur_out, stage_scores, thrust::raw_pointer_cast(n_sel.data()),
                cur_in, n_out, ntrials_u, padded);
            cuda_utils::check_last_cuda_error("evaluate_finalize_kernel");
            var_in += kVarAdd;
        }
        detail::NoiseGenealogy out;
        out.ntrials = ntrials;
        out.scores.resize(m_nstages * ntrials);
        out.parent.resize(m_nstages * ntrials);
        out.pass_rate.resize(m_nstages);
        std::vector<uint32_t> counts_h(counts.size());
        const auto download = [&](void* dst, const void* src, size_t bytes) {
            cuda_utils::check_cuda_call(cudaMemcpyAsync(dst, src, bytes,
                                                        cudaMemcpyDeviceToHost,
                                                        stream),
                                        "cudaMemcpyAsync failed");
        };
        download(out.scores.data(), thrust::raw_pointer_cast(scores.data()),
                 out.scores.size() * sizeof(float));
        download(out.parent.data(), thrust::raw_pointer_cast(parent.data()),
                 out.parent.size() * sizeof(uint32_t));
        download(counts_h.data(), thrust::raw_pointer_cast(counts.data()),
                 counts_h.size() * sizeof(uint32_t));
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        for (SizeType s = 0; s < m_nstages; ++s) {
            out.pass_rate[s] = static_cast<double>(counts_h[2 * (s + 1)]) /
                               static_cast<double>(ntrials);
            // The floor kept the best trial of a stage without survivors.
            uint32_t* row = out.parent.data() + (s * ntrials);
            if (s + 1 < m_nstages && row[0] == kInvalidIndex) {
                const float* sc = out.scores.data() + (s * ntrials);
                const auto best = static_cast<uint32_t>(
                    std::max_element(sc, sc + ntrials) - sc);
                std::fill_n(row, ntrials, best);
            }
        }
        return out;
    }

    /// Paired 2-bit union-reference H0 audit of @p base vs @p trial on the
    /// GPU. Reuses evaluate_stage() and evaluate_gather_kernel() without
    /// mid-loop host syncs, then runs the shared Lee-Whiteley accumulator on
    /// the downloaded 2-bit survival and root arrays.
    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const {
        detail::check_schedule(base, m_nstages, ntrials,
                               "ThresholdsCuda::paired_union_audit");
        detail::check_schedule(trial, m_nstages, ntrials,
                               "ThresholdsCuda::paired_union_audit");
        detail::PairedAuditAccumulator acc(m_branching_pattern, r, w_terminal,
                                           ntrials);
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = ntrials * m_nbins_padded;

        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> buf_a(rows, 0.0F);
        thrust::device_vector<float> buf_b(rows, 0.0F);
        thrust::device_vector<float> stage_scores(ntrials, 0.0F);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        thrust::device_vector<uint32_t> n_in(2, ntrials_u);
        thrust::device_vector<uint8_t> alive_in(ntrials, 3U);
        thrust::device_vector<uint32_t> root_in(ntrials, 0U);
        thrust::device_vector<uint8_t> all_alive(m_nstages * ntrials, 0U);
        thrust::device_vector<uint32_t> all_root(m_nstages * ntrials, 0U);

        size_t temp_bytes = 0;
        cuda_utils::check_cuda_call(
            cub::DeviceSelect::If(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(idx.data()),
                thrust::raw_pointer_cast(n_sel.data()), ntrials_u,
                NonZeroByte{thrust::raw_pointer_cast(all_alive.data())},
                stream),
            "cub::DeviceSelect::If size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);

        constexpr uint32_t kBlock = 256;
        const dim3 grid((ntrials_u + kBlock - 1) / kBlock);
        cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
        simulate_folds_init_eval_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(buf_a.data()),
            thrust::raw_pointer_cast(m_profile_d.data()), padded, m_bias_snr,
            1.0F, seed, ntrials_u, 0U, 1U);
        cuda_utils::check_last_cuda_error("simulate_folds_init_eval_kernel");
        union_audit_init_kernel<<<grid, kBlock, 0, stream>>>(
            thrust::raw_pointer_cast(alive_in.data()),
            thrust::raw_pointer_cast(root_in.data()), ntrials_u);
        cuda_utils::check_last_cuda_error("union_audit_init_kernel");

        float var_in            = 1.0F;
        constexpr float kVarAdd = 1.0F;
        float* cur_in           = thrust::raw_pointer_cast(buf_a.data());
        float* cur_out          = thrust::raw_pointer_cast(buf_b.data());
        float* scores_ptr       = thrust::raw_pointer_cast(stage_scores.data());
        uint32_t* n_in_ptr      = thrust::raw_pointer_cast(n_in.data());
        uint32_t* n_sel_ptr     = thrust::raw_pointer_cast(n_sel.data());
        uint32_t* idx_ptr       = thrust::raw_pointer_cast(idx.data());
        uint8_t* alive_in_ptr   = thrust::raw_pointer_cast(alive_in.data());
        uint32_t* root_in_ptr   = thrust::raw_pointer_cast(root_in.data());

        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            TrialSimParams params = trial_sim_params(var_in, kVarAdd, istage);
            params.seed           = seed;
            const auto stage_u    = static_cast<uint32_t>(istage);
            with_scorer([&]<typename Scorer>() {
                ScorerLaunch<Scorer>::evaluate_stage(
                    grid, kBlock, stream, cur_in, n_in_ptr, cur_out, scores_ptr,
                    params, ntrials_u, stage_u, 0U, 0U, ntrials_u);
            });
            cuda_utils::check_last_cuda_error("evaluate_stage_kernel");

            uint8_t* stage_alive =
                thrust::raw_pointer_cast(all_alive.data()) + (istage * ntrials);
            uint32_t* stage_root =
                thrust::raw_pointer_cast(all_root.data()) + (istage * ntrials);
            union_audit_mark_kernel<<<grid, kBlock, 0, stream>>>(
                scores_ptr, alive_in_ptr, root_in_ptr, n_in_ptr, stage_alive,
                stage_root, base[istage], trial[istage], seed, stage_u,
                ntrials_u);
            cuda_utils::check_last_cuda_error("union_audit_mark_kernel");

            if (istage + 1 < m_nstages) {
                cuda_utils::check_cuda_call(
                    cub::DeviceSelect::If(
                        thrust::raw_pointer_cast(temp.data()), temp_bytes,
                        thrust::counting_iterator<uint32_t>(0), idx_ptr,
                        n_sel_ptr, ntrials_u, NonZeroByte{stage_alive}, stream),
                    "cub::DeviceSelect::If failed");
                evaluate_gather_kernel<<<grid, kBlock, 0, stream>>>(
                    cur_out, idx_ptr, n_sel_ptr, cur_in, ntrials_u, padded, 1U);
                cuda_utils::check_last_cuda_error("evaluate_gather_kernel");
                union_audit_compact_meta_kernel<<<grid, kBlock, 0, stream>>>(
                    stage_alive, stage_root, idx_ptr, n_sel_ptr, alive_in_ptr,
                    root_in_ptr, n_in_ptr, ntrials_u);
                cuda_utils::check_last_cuda_error(
                    "union_audit_compact_meta_kernel");
            }
            var_in += kVarAdd;
        }

        std::vector<uint8_t> all_alive_h(m_nstages * ntrials);
        std::vector<uint32_t> all_root_h(m_nstages * ntrials);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(all_alive_h.data(),
                            thrust::raw_pointer_cast(all_alive.data()),
                            all_alive_h.size() * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(all_root_h.data(),
                            thrust::raw_pointer_cast(all_root.data()),
                            all_root_h.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");

        for (SizeType istage = 0; istage < m_nstages; ++istage) {
            const SizeType k = acc.add_stage(
                istage,
                std::span<const uint8_t>(
                    all_alive_h.data() + (istage * ntrials), ntrials),
                std::span<const uint32_t>(
                    all_root_h.data() + (istage * ntrials), ntrials));
            if (k == 0) {
                break;
            }
        }
        return acc.finish();
    }

    /// evaluate()'s H1 trials for @p seed with nothing pruned: the same
    /// streams and arithmetic, H1 branch only, no compaction and no host
    /// syncs between stages. Stage-major (nstages x ntrials).
    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const {
        if (ntrials == 0 || ntrials > (1U << 20U)) {
            throw std::invalid_argument(
                "ThresholdsCuda::simulate_h1_scores: ntrials must be in "
                "[1, 2^20]");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> matrix;
        std::array<thrust::device_vector<float>, 2> folds;
        simulate_h1_scores_device(ntrials, seed, stream, matrix, folds);
        std::vector<float> h1_scores(m_nstages * ntrials);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(h1_scores.data(),
                            thrust::raw_pointer_cast(matrix.data()) + ntrials,
                            h1_scores.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        return h1_scores;
    }

    /// A signal bank of simulate_h1_scores(n, seed), kept on the device.
    std::unique_ptr<detail::SignalBank> make_signal_bank(SizeType n,
                                                         uint64_t seed) const {
        if (n == 0 || n > (1U << 20U)) {
            throw std::invalid_argument(
                "ThresholdsCuda::make_signal_bank: n must be in [1, 2^20]");
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        auto bank =
            std::make_unique<DeviceSignalBank>(m_device_id, m_nstages, n);
        const CudaStream stream;
        std::array<thrust::device_vector<float>, 2> folds;
        simulate_h1_scores_device(n, seed, stream, bank->matrix(), folds);
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        return bank;
    }

    /// simulate_h1_scores with every stage's row sorted ascending (on the
    /// device).
    std::vector<float> simulate_h1_scores_sorted(SizeType ntrials,
                                                 uint64_t seed) const {
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> matrix;
        std::array<thrust::device_vector<float>, 2> folds;
        simulate_h1_scores_device(ntrials, seed, stream, matrix, folds);
        const auto items = static_cast<int64_t>(m_nstages * ntrials);
        thrust::device_vector<float> sorted(m_nstages * ntrials);
        thrust::device_vector<int64_t> offsets(m_nstages + 1);
        thrust::sequence(thrust::cuda::par.on(stream), offsets.begin(),
                         offsets.end(), int64_t{0},
                         static_cast<int64_t>(ntrials));
        const float* keys_in =
            thrust::raw_pointer_cast(matrix.data()) + ntrials;
        float* keys_out    = thrust::raw_pointer_cast(sorted.data());
        const int64_t* off = thrust::raw_pointer_cast(offsets.data());
        const auto nseg    = static_cast<int64_t>(m_nstages);
        size_t temp_bytes  = 0;
        cuda_utils::check_cuda_call(
            cub::DeviceSegmentedRadixSort::SortKeys(
                nullptr, temp_bytes, keys_in, keys_out, items, nseg, off,
                off + 1, 0, static_cast<int>(sizeof(float) * 8), stream),
            "SegmentedRadixSort failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);
        cuda_utils::check_cuda_call(
            cub::DeviceSegmentedRadixSort::SortKeys(
                thrust::raw_pointer_cast(temp.data()), temp_bytes, keys_in,
                keys_out, items, nseg, off, off + 1, 0,
                static_cast<int>(sizeof(float) * 8), stream),
            "SegmentedRadixSort failed");
        std::vector<float> h1_scores(m_nstages * ntrials);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(h1_scores.data(), keys_out,
                            h1_scores.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        return h1_scores;
    }

    /// Trials per chunk of the H1 simulation: its two H1 fold buffers stay
    /// within kH1ChunkBytes.
    SizeType h1_chunk_trials(SizeType ntrials) const {
        const SizeType per_trial = 2 * m_nbins_padded * sizeof(float);
        const SizeType fit =
            std::bit_floor(std::max<SizeType>(kH1ChunkBytes / per_trial, 256));
        return std::min(ntrials, fit);
    }

    /// Stage-pruned H1 margin evaluation on the device: drops trials whose
    /// running margin falls to or below @p min_margin, keeping exact global
    /// RNG streams and bit-identical margins for every trial above @p
    /// min_margin.
    void simulate_h1_margins_above_device(
        std::span<const float> thresholds,
        float min_margin,
        SizeType ntrials,
        uint64_t seed,
        cudaStream_t stream,
        thrust::device_vector<float>& margins) const {
        const SizeType chunk = h1_chunk_trials(ntrials);
        const auto chunk_u   = static_cast<uint32_t>(chunk);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = chunk * m_nbins_padded;
        thrust::device_vector<float> folds_a;
        thrust::device_vector<float> folds_b;
        folds_a.resize(rows);
        folds_b.resize(rows);
        thrust::device_vector<uint32_t> active_trial(chunk);
        thrust::device_vector<uint32_t> next_slot(chunk);
        thrust::device_vector<uint32_t> next_trial(chunk);
        thrust::device_vector<uint8_t> keep(chunk);
        thrust::device_vector<uint32_t> n_sel(1, 0U);
        // The initial value is written on @p stream, in order with the
        // stages that read it.
        margins.resize(ntrials);
        thrust::fill(thrust::cuda::par.on(stream), margins.begin(),
                     margins.end(), std::numeric_limits<float>::max());

        size_t temp_bytes = 0;
        cuda_utils::check_cuda_call(
            cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, thrust::counting_iterator<uint32_t>(0),
                thrust::raw_pointer_cast(keep.data()),
                thrust::raw_pointer_cast(next_slot.data()),
                thrust::raw_pointer_cast(n_sel.data()), chunk_u, stream),
            "cub::DeviceSelect::Flagged size query failed");
        thrust::device_vector<uint8_t> temp(temp_bytes);

        constexpr uint32_t kBlock         = 256;
        constexpr SizeType kCompactPeriod = 8;
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const auto offset_u = static_cast<uint32_t>(offset);
            const auto live_u =
                static_cast<uint32_t>(std::min(chunk, ntrials - offset));
            {
                const dim3 grid((live_u + kBlock - 1U) / kBlock);
                cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
                simulate_folds_init_eval_kernel<<<grid, kBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(folds_a.data()),
                    thrust::raw_pointer_cast(m_profile_d.data()), padded,
                    m_bias_snr, 1.0F, seed, live_u, offset_u, 1U, 1U);
                cuda_utils::check_last_cuda_error(
                    "simulate_folds_init_eval_kernel");
            }
            thrust::sequence(thrust::cuda::par.on(stream), active_trial.begin(),
                             active_trial.begin() + live_u, 0U);

            float var_in            = 1.0F;
            constexpr float kVarAdd = 1.0F;
            float* cur_in           = thrust::raw_pointer_cast(folds_a.data());
            float* cur_out          = thrust::raw_pointer_cast(folds_b.data());
            uint32_t* trial_in  = thrust::raw_pointer_cast(active_trial.data());
            uint32_t* slot_out  = thrust::raw_pointer_cast(next_slot.data());
            uint32_t* trial_out = thrust::raw_pointer_cast(next_trial.data());
            uint32_t n_active   = live_u;
            bool use_slot_map   = false;

            for (SizeType istage = 0; istage < m_nstages && n_active > 0U;
                 ++istage) {
                TrialSimParams params =
                    trial_sim_params(var_in, kVarAdd, istage);
                params.seed              = seed;
                const uint32_t* slot_ptr = use_slot_map ? slot_out : nullptr;
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::h1_pruned_stage(
                        stream, cur_in, cur_out, slot_ptr, trial_in,
                        thrust::raw_pointer_cast(margins.data()),
                        thrust::raw_pointer_cast(keep.data()), params, n_active,
                        static_cast<uint32_t>(istage), offset_u,
                        thresholds[istage], min_margin);
                });
                cuda_utils::check_last_cuda_error("h1_pruned_stage");
                use_slot_map = false;
                std::swap(cur_in, cur_out);

                if ((istage + 1) % kCompactPeriod == 0 &&
                    istage + 1 < m_nstages) {
                    cuda_utils::check_cuda_call(
                        cub::DeviceSelect::Flagged(
                            thrust::raw_pointer_cast(temp.data()), temp_bytes,
                            thrust::counting_iterator<uint32_t>(0),
                            thrust::raw_pointer_cast(keep.data()), slot_out,
                            thrust::raw_pointer_cast(n_sel.data()), n_active,
                            stream),
                        "cub::DeviceSelect::Flagged failed");
                    const dim3 ggrid((n_active + kBlock - 1U) / kBlock);
                    gather_u32_kernel<<<ggrid, kBlock, 0, stream>>>(
                        trial_in, slot_out,
                        thrust::raw_pointer_cast(n_sel.data()), trial_out,
                        n_active);
                    cuda_utils::check_last_cuda_error("gather_u32_kernel");
                    std::swap(trial_in, trial_out);
                    cuda_utils::check_cuda_call(
                        cudaMemcpyAsync(
                            &n_active, thrust::raw_pointer_cast(n_sel.data()),
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync failed");
                    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                                "cudaStreamSynchronize failed");
                    use_slot_map = true;
                }
                var_in += kVarAdd;
            }
        }
        // The local buffers are freed on return: the last stages must have
        // finished with them.
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const {
        detail::check_schedule(thresholds, m_nstages, ntrials,
                               "ThresholdsCuda::h1_margins_above");
        if (m_nbins <= 128) {
            return make_signal_bank(ntrials, seed)->margins(thresholds);
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> margins_d;
        simulate_h1_margins_above_device(thresholds, min_margin, ntrials, seed,
                                         stream, margins_d);
        std::vector<float> out(ntrials);
        cuda_utils::check_cuda_call(
            cudaMemcpyAsync(
                out.data(), thrust::raw_pointer_cast(margins_d.data()),
                ntrials * sizeof(float), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync failed");
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
        return out;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const {
        detail::check_schedule(thresholds, m_nstages, ntrials,
                               "ThresholdsCuda::count_h1_survivors");
        if (m_nbins <= 128) {
            const auto margins =
                make_signal_bank(ntrials, seed)->margins(thresholds);
            SizeType count = 0;
            for (const float m : margins) {
                count += m > 0.0F ? 1 : 0;
            }
            return count;
        }
        cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const CudaStream stream;
        thrust::device_vector<float> margins_d;
        simulate_h1_margins_above_device(thresholds, 0.0F, ntrials, seed,
                                         stream, margins_d);
        const auto count =
            thrust::count_if(thrust::cuda::par.on(stream), margins_d.begin(),
                             margins_d.end(), PositiveFloat{});
        return static_cast<SizeType>(count);
    }

    /// Device H1 score matrix of simulate_h1_scores, with one leading row of
    /// padding: stage s is at (s + 1) * ntrials. Enqueued on @p stream.
    /// @p matrix and @p folds are resized as needed and reused.
    void simulate_h1_scores_device(
        SizeType ntrials,
        uint64_t seed,
        cudaStream_t stream,
        thrust::device_vector<float>& matrix,
        std::array<thrust::device_vector<float>, 2>& folds) const {
        // Chunks of trials bound the fold buffers; every trial keeps the
        // random streams of its global index, so the chunk size does not
        // change the scores. Only H1 rows are allocated and simulated.
        const SizeType chunk = h1_chunk_trials(ntrials);
        const auto chunk_u   = static_cast<uint32_t>(chunk);
        const auto padded    = static_cast<uint32_t>(m_nbins_padded);
        const SizeType rows  = chunk * m_nbins_padded;
        for (auto& buf : folds) {
            if (buf.size() < rows) {
                buf.resize(rows);
            }
        }
        // One leading row of padding: stage s is at (s + 1) * ntrials.
        if (matrix.size() < (m_nstages + 1) * ntrials) {
            matrix.resize((m_nstages + 1) * ntrials);
        }
        const thrust::device_vector<uint32_t> n_in(2, chunk_u);

        constexpr uint32_t kBlock = 256;
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const auto offset_u = static_cast<uint32_t>(offset);
            // The last chunk may be partial: only its trials write scores.
            const auto live_u =
                static_cast<uint32_t>(std::min(chunk, ntrials - offset));
            {
                const dim3 grid((live_u + kBlock - 1U) / kBlock);
                cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
                simulate_folds_init_eval_kernel<<<grid, kBlock, 0, stream>>>(
                    thrust::raw_pointer_cast(folds[0].data()),
                    thrust::raw_pointer_cast(m_profile_d.data()), padded,
                    m_bias_snr, 1.0F, seed, live_u, offset_u, 1U, 1U);
                cuda_utils::check_last_cuda_error(
                    "simulate_folds_init_eval_kernel");
            }
            float var_in            = 1.0F;
            constexpr float kVarAdd = 1.0F;
            float* cur_in           = thrust::raw_pointer_cast(folds[0].data());
            float* cur_out          = thrust::raw_pointer_cast(folds[1].data());
            for (SizeType istage = 0; istage < m_nstages; ++istage) {
                TrialSimParams params =
                    trial_sim_params(var_in, kVarAdd, istage);
                params.seed = seed;
                const dim3 grid((live_u + kBlock - 1U) / kBlock);
                cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
                float* scores = thrust::raw_pointer_cast(matrix.data()) +
                                ((istage + 1) * ntrials) + offset;
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::evaluate_stage(
                        grid, kBlock, stream, cur_in,
                        thrust::raw_pointer_cast(n_in.data()), cur_out, scores,
                        params, chunk_u, static_cast<uint32_t>(istage), chunk_u,
                        offset_u, chunk_u + live_u, chunk_u);
                });
                cuda_utils::check_last_cuda_error("evaluate_stage_kernel");
                std::swap(cur_in, cur_out);
                var_in += kVarAdd;
            }
        }
        // n_in is freed on return: finish with it first.
        cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                    "cudaStreamSynchronize failed");
    }

private:
    // Host-side parameters and metadata
    std::vector<float> m_branching_pattern;
    float m_ref_ducy;
    float m_snr_final;
    SizeType m_ntrials;
    float m_ducy_max;
    float m_wtsp;
    float m_beam_width;
    SizeType m_trials_start;
    DynamicThresholdMode m_mode;
    ScoreMode m_score_mode{ScoreMode::kBoxcarGlrt};
    float m_double_c2{0.0F};
    uint32_t m_use_double{0U};
    float m_wlse_tau_scale{1.0F};
    std::vector<float> m_wlse_priors;
    SizeType m_batch_size;
    int m_device_id;
    uint64_t m_seed;
    SizeType m_nbins;
    std::string m_guess;
    // False: an evaluation-only engine (no beam pools, no search states).
    bool m_simulate;
    SizeType m_nbins_padded{};
    // Shared mode: shared H1 trials (8 x ntrials) and their 32-bit words
    SizeType m_nh1{};
    SizeType m_h1_words{};
    SizeType m_nprobs{};
    SizeType m_nstages{};
    SizeType m_nthresholds{};
    // Shared mode: target Pd of the grid and weight of the last stage's
    // survivors in the cost (0 in every other mode).
    float m_min_pd{0.0F};
    double m_w{0.0};
    SizeType m_thres_neigh{0}; // of the last run
    float m_profile_s0{1.0F};
    float m_bias_snr{};

    std::vector<float> m_profile;
    std::vector<float> m_thresholds;
    std::vector<float> m_probs;
    std::vector<SizeType> m_box_score_widths;
    SizeType m_max_canon_width{1};
    std::vector<float> m_guess_path;
    detail::BeamBounds m_beam;
    // "window" and guided beams: run() ignores thres_neigh (the guided beam
    // then limits transitions by within_reach()).
    bool m_all_transitions{false};
    // "window" beam guided by a guess (empty m_score_sigma: the whole
    // window): feasibility window, pilot guess, signal score std per stage,
    // beam half-width and transition reach (both in sigma).
    detail::BeamBounds m_window;
    std::vector<float> m_guess_pilot;
    std::vector<float> m_score_sigma;
    float m_guide_width{0.0F};
    float m_guide_reach{0.0F};
    // "window" beam: cost to go per stage of the second pass (empty: rank
    // cell candidates by complexity_cumul).
    std::vector<float> m_cost_to_go;
    std::vector<State> m_states;
    // Shared mode: the H1 matrix of this run() is simulated.
    bool m_h1_bank_valid{false};

    // Device constants
    thrust::device_vector<float> m_thresholds_d;
    thrust::device_vector<float> m_profile_d;
    thrust::device_vector<float> m_probs_d;
    thrust::device_vector<BoxWidth> m_box_score_widths_d;
    // Box widths indexed by length (w == 0: not a width), size nbins + 1.
    thrust::device_vector<BoxWidth> m_box_by_len_d;
    thrust::device_vector<float2> m_wlse_priors_d;

    // State grid [nstages x nthresholds x nprobs] and the per-cell winner
    // keys of the stage being processed (kEmptyKey between stages).
    thrust::device_vector<State> m_states_d;
    thrust::device_vector<unsigned long long> m_cell_keys_d;

    // Ping-pong fold pools, index (s & 1) written at stage s. A cell is
    // (beam slot, prob bin) with [H0 | H1] x ntrials rows of nbins_padded.
    // The simulated folds of the stage's parent cells.
    std::array<thrust::device_vector<float>, 2> m_folds_d;
    // Per cell survivor counts [H0, H1].
    std::array<thrust::device_vector<uint32_t>, 2> m_ntrials_d;
    // Improved mode: per-cell survivor map into the previous stage's
    // simulated folds (src: sim cell; idx: [cell][branch][trial]) and the
    // scores of the current parent simulation.
    std::array<thrust::device_vector<uint32_t>, 2> m_src_d;
    std::array<thrust::device_vector<uint32_t>, 2> m_idx_d;
    thrust::device_vector<float> m_scores_d;
    // Shared mode: survivor bitmasks per cell (ping-pong) and the pass masks
    // of the current beam.
    std::array<thrust::device_vector<uint32_t>, 2> m_h1_mask_d;
    thrust::device_vector<uint32_t> m_h1_pass_d;
    // Shared mode: the H1 score matrix and its simulation's fold buffers,
    // allocated by the first run() and reused.
    thrust::device_vector<float> m_h1_scores_d;
    std::array<thrust::device_vector<float>, 2> m_h1_folds_d;
    SizeType m_max_beam{};

    // Allocated on the first run() and kept for later runs.
    void allocate_pools() {
        if (!m_states_d.empty()) {
            return;
        }
        const SizeType cells     = m_max_beam * m_nprobs;
        const SizeType pool_rows = pool_rows_count();
        for (auto& v : m_folds_d) {
            v.resize(pool_rows * m_nbins_padded);
        }
        for (auto& v : m_ntrials_d) {
            v.resize(cells * 2);
        }
        for (auto& v : m_src_d) {
            v.resize(cells);
        }
        for (auto& v : m_idx_d) {
            v.resize(pool_rows);
        }
        m_scores_d.resize(pool_rows);
        if (is_shared_family(m_mode)) {
            for (auto& v : m_h1_mask_d) {
                v.resize(cells * m_h1_words);
            }
            m_h1_pass_d.resize(m_max_beam * m_h1_words);
        }
        m_cell_keys_d.resize(m_nthresholds * m_nprobs);
        m_states_d.resize(m_states.size());
        spdlog::debug("ThresholdsCuda ({} mode): {} max beam "
                      "thresholds x {} prob bins, {:.2f} GiB of device memory",
                      mode_to_string(m_mode), m_max_beam, m_nprobs,
                      utils::to_gib(run_memory_bytes()));
    }

    // Bit-level check: host code is built with -ffast-math, under which
    // std::isfinite (and NaN comparisons) may be folded away.
    static bool is_finite(float x) noexcept {
        return (std::bit_cast<uint32_t>(x) & 0x7F800000U) != 0x7F800000U;
    }

    void check_simulate(std::string_view what) const {
        if (!m_simulate) {
            throw std::logic_error(
                fmt::format("DynamicThresholdScheme::{}: engine was built for "
                            "evaluate only",
                            what));
        }
    }

    void validate_inputs(SizeType nprobs,
                         float prob_min,
                         float snr_final,
                         SizeType nthresholds) const {
        detail::validate_scheme_inputs(
            {.branching_pattern = m_branching_pattern,
             .ref_ducy          = m_ref_ducy,
             .ducy_max          = m_ducy_max,
             .wtsp              = m_wtsp,
             .beam_width        = m_beam_width,
             .prob_min          = prob_min,
             .snr_final         = snr_final,
             .nbins             = m_nbins,
             .ntrials           = m_ntrials,
             .nprobs            = nprobs,
             .nthresholds       = nthresholds,
             .batch_size        = m_batch_size},
            "ThresholdsCuda");
    }

    void warn_empty_stages() const {
        detail::warn_empty_stages(m_states, m_nstages, m_nthresholds, m_nprobs,
                                  "ThresholdsCuda");
    }
};

class ThresholdsCudaEngine final : public detail::ThresholdsEngine {
public:
    ThresholdsCudaEngine(
        std::span<const float> branching_pattern,
        float ref_ducy,
        SizeType nbins,
        SizeType ntrials,
        SizeType nprobs,
        float prob_min,
        float snr_final,
        SizeType nthresholds,
        float ducy_max,
        float wtsp,
        float beam_width,
        SizeType trials_start,
        std::string_view mode,
        SizeType batch_size,
        int device_id,
        std::optional<uint64_t> seed,
        bool simulate,
        std::string_view guess,
        float min_pd,
        float w_terminal,
        float beam_sigma,
        float reach_sigma,
        ScoreMode score_mode = ScoreMode::kBoxcarGlrt,
        std::optional<DoubleProfileSpec> double_profile = std::nullopt,
        float wlse_tau_scale                            = 1.0F,
        std::span<const float> wlse_priors              = {})
        : m_impl(branching_pattern,
                 ref_ducy,
                 nbins,
                 ntrials,
                 nprobs,
                 prob_min,
                 snr_final,
                 nthresholds,
                 ducy_max,
                 wtsp,
                 beam_width,
                 trials_start,
                 mode,
                 batch_size,
                 device_id,
                 seed,
                 simulate,
                 guess,
                 min_pd,
                 w_terminal,
                 beam_sigma,
                 reach_sigma,
                 score_mode,
                 double_profile,
                 wlse_tau_scale,
                 wlse_priors) {}

    std::vector<SizeType>
    get_current_thresholds_idx(SizeType istage) const override {
        return m_impl.get_current_thresholds_idx(istage);
    }
    std::vector<float> get_branching_pattern() const override {
        return m_impl.get_branching_pattern();
    }
    std::vector<float> get_profile() const override {
        return m_impl.get_profile();
    }
    std::vector<float> get_thresholds() const override {
        return m_impl.get_thresholds();
    }
    std::vector<float> get_probs() const override { return m_impl.get_probs(); }
    SizeType get_nstages() const override { return m_impl.get_nstages(); }
    SizeType get_nthresholds() const override {
        return m_impl.get_nthresholds();
    }
    SizeType get_nprobs() const override { return m_impl.get_nprobs(); }
    std::vector<SizeType> get_box_score_widths() const override {
        return m_impl.get_box_score_widths();
    }
    std::vector<State> get_states() const override {
        return m_impl.get_states();
    }
    SizeType run_memory_bytes() const override {
        return m_impl.run_memory_bytes();
    }
    uint64_t get_seed() const override { return m_impl.get_seed(); }
    std::vector<float> shared_h1_bank() const override {
        return m_impl.shared_h1_bank();
    }
    void release_search_memory() override { m_impl.release_search_memory(); }
    // The CUDA search draws no progress bar.
    void run(SizeType thres_neigh, bool /*show_progress*/) override {
        m_impl.run(thres_neigh);
    }
    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                std::optional<uint64_t> seed,
                                bool h0_only) const override {
        return m_impl.evaluate(thresholds, ntrials, seed, h0_only);
    }
    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        return m_impl.simulate_h1_scores(ntrials, seed);
    }
    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const override {
        return m_impl.simulate_h0_genealogy(thresholds, ntrials, seed);
    }
    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const override {
        return m_impl.paired_union_audit(base, trial, r, w_terminal, ntrials,
                                         seed);
    }
    std::unique_ptr<detail::SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const override {
        return m_impl.make_signal_bank(n, seed);
    }
    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType n,
                                        uint64_t seed) const override {
        return m_impl.h1_margins_above(thresholds, min_margin, n, seed);
    }
    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType n,
                                uint64_t seed) const override {
        return m_impl.count_h1_survivors(thresholds, n, seed);
    }
    std::string save(const std::string& outdir) const override {
        return m_impl.save(outdir);
    }
    std::vector<float>
    get_best_path_thresholds(float min_pd = 0.1F) const override {
        return m_impl.get_best_path_thresholds(min_pd);
    }

private:
    ThresholdsCudaCore m_impl;
};

namespace detail {
std::unique_ptr<ThresholdsEngine>
make_thresholds_gpu(std::span<const float> branching_pattern,
                    float ref_ducy,
                    SizeType nbins,
                    SizeType ntrials,
                    SizeType nprobs,
                    float prob_min,
                    float snr_final,
                    SizeType nthresholds,
                    float ducy_max,
                    float wtsp,
                    float beam_width,
                    SizeType trials_start,
                    std::string_view mode,
                    SizeType batch_size,
                    int device_id,
                    std::optional<uint64_t> seed,
                    bool simulate,
                    std::string_view guess,
                    float min_pd,
                    float w_terminal,
                    float beam_sigma,
                    float reach_sigma,
                    ScoreMode score_mode,
                    std::optional<DoubleProfileSpec> double_profile,
                    float wlse_tau_scale,
                    std::span<const float> wlse_priors) {
    return std::make_unique<ThresholdsCudaEngine>(
        branching_pattern, ref_ducy, nbins, ntrials, nprobs, prob_min,
        snr_final, nthresholds, ducy_max, wtsp, beam_width, trials_start, mode,
        batch_size, device_id, seed, simulate, guess, min_pd, w_terminal,
        beam_sigma, reach_sigma, score_mode, double_profile, wlse_tau_scale,
        wlse_priors);
}
} // namespace detail

} // namespace loki::detection

HIGHFIVE_REGISTER_TYPE(loki::detection::State,
                       loki::detection::create_compound_state)

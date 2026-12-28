#include "loki/detection/thresholds.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"

#include "lib/cuda/cub_helpers.cuh"
#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/device_rng.cuh"
#include "lib/cuda/interrupt_cuda.cuh"
#include "lib/cuda/thresholds_kernels_cuda.cuh"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection {

// Scorers, device helpers and the scorer-templated kernels live in
// cuda/thresholds_kernels_cuda.cuh.
using namespace detail; // NOLINT(google-build-using-namespace)

namespace {

/// The canonical boxes of @p widths, and in @p canon_priors their WLSE priors
/// (left empty without @p logical_priors).
std::vector<BoxWidth> make_box_widths(std::span<const SizeType> widths,
                                      SizeType nbins,
                                      SizeType& max_k,
                                      std::span<const float> logical_priors,
                                      std::vector<float2>& canon_priors) {
    const auto plan = detail::build_canonical_widths(widths, nbins);
    max_k           = plan.max_k;
    std::vector<BoxWidth> out;
    out.reserve(plan.entries.size());
    const auto n = static_cast<float>(nbins);
    for (const auto& entry : plan.entries) {
        const auto k  = static_cast<float>(entry.k);
        const float h = std::sqrt((n - k) / (n * k));
        const float b = k * h / (n - k);
        out.push_back(
            BoxWidth{entry.k, h + b, b, static_cast<uint32_t>(entry.flags)});
        if (!logical_priors.empty()) {
            canon_priors.push_back(
                make_float2(entry.prior_pos(logical_priors),
                            entry.prior_neg(logical_priors)));
        }
    }
    return out;
}

// Fold buffers of one chunk of the H1 simulation (simulate_h1_scores).
constexpr SizeType kH1ChunkBytes = SizeType{64} << 20U;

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

// Initial folds for evaluate(): one non-overlapping subsequence per
// (branch, trial).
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
// apply the H0 floor, and the counts stay on the device until the last stage
// (a host sync per stage took 8.5 s instead of 0.32 s at 2^20 trials).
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
        src = survivor_slot(u, nsurv);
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
// evaluate_stage_kernel().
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
        src           = survivor_slot(u, nsurv);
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

template <typename T> T* raw(thrust::device_vector<T>& v) {
    return thrust::raw_pointer_cast(v.data());
}
template <typename T> const T* raw(const thrust::device_vector<T>& v) {
    return thrust::raw_pointer_cast(v.data());
}

void synchronize(cudaStream_t stream) {
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "cudaStreamSynchronize failed");
}

/// Copies @p n values to the host; complete after synchronize(stream).
template <typename T>
void download(T* dst, const T* src, SizeType n, cudaStream_t stream) {
    cuda_utils::check_cuda_call(cudaMemcpyAsync(dst, src, n * sizeof(T),
                                                cudaMemcpyDeviceToHost, stream),
                                "cudaMemcpyAsync failed");
}

/// Threads of every kernel launched here, and the grid of @p n of them.
constexpr uint32_t kBlock = 256;
dim3 grid_of(uint32_t n) {
    const dim3 grid((n + kBlock - 1U) / kBlock);
    cuda_utils::check_kernel_launch_params(grid, dim3(kBlock));
    return grid;
}

/// Ordered device-wide selection of the indices in [0, n), n <= max_n, that
/// satisfy a predicate. Must outlive the work it enqueued.
template <typename Pred> class IndexSelector {
public:
    IndexSelector(uint32_t max_n, cudaStream_t stream) : m_stream(stream) {
        size_t bytes = 0;
        run(nullptr, bytes, max_n, Pred{}, nullptr, nullptr); // sizes it
        // Never empty: a null pointer would only query the size again.
        m_temp.resize(std::max<size_t>(bytes, 1));
    }

    void select(uint32_t n, Pred pred, uint32_t* idx, uint32_t* n_sel) {
        size_t bytes = m_temp.size();
        run(raw(m_temp), bytes, n, pred, idx, n_sel);
    }

private:
    void run(void* temp,
             size_t& bytes,
             uint32_t n,
             Pred pred,
             uint32_t* idx,
             uint32_t* n_sel) const {
        cuda_utils::check_cuda_call(
            cub::DeviceSelect::If(temp, bytes,
                                  thrust::counting_iterator<uint32_t>(0), idx,
                                  n_sel, n, pred, m_stream),
            "cub::DeviceSelect::If failed");
    }

    cudaStream_t m_stream;
    thrust::device_vector<uint8_t> m_temp;
};

// Signal bank: per trial, min over stages of (score - threshold),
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

// SignalBank kept on the device: only the margins go to the host.
class DeviceSignalBank final : public detail::SignalBank {
public:
    DeviceSignalBank(int device_id, SizeType nstages, SizeType n)
        : m_device_id(device_id),
          m_nstages(nstages),
          m_n(n) {}

    ~DeviceSignalBank() override {
        cuda_utils::free_on_device(m_device_id, [this] {
            thrust::device_vector<float>().swap(m_matrix);
            thrust::device_vector<float>().swap(m_thresholds_d);
            thrust::device_vector<float>().swap(m_margins_d);
        });
    }
    DeviceSignalBank(const DeviceSignalBank&)            = delete;
    DeviceSignalBank& operator=(const DeviceSignalBank&) = delete;
    DeviceSignalBank(DeviceSignalBank&&)                 = delete;
    DeviceSignalBank& operator=(DeviceSignalBank&&)      = delete;

    std::vector<float>
    margins(std::span<const float> thresholds) const override {
        if (thresholds.size() != m_nstages) {
            throw std::invalid_argument(
                "DeviceSignalBank: one threshold per stage");
        }
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        const auto n              = static_cast<uint32_t>(m_n);
        m_thresholds_d.assign(thresholds.begin(), thresholds.end());
        m_margins_d.resize(m_n);
        bank_margins_kernel<<<grid_of(n), kBlock, 0, stream>>>(
            raw(m_matrix), raw(m_thresholds_d),
            static_cast<uint32_t>(m_nstages), n, raw(m_margins_d));
        cuda_utils::check_last_cuda_error("bank_margins_kernel");
        std::vector<float> out(m_n);
        download(out.data(), raw(m_margins_d), m_n, stream);
        synchronize(stream);
        return out;
    }

    /// Stage-major scores, filled by simulate_h1_scores_device().
    thrust::device_vector<float>& matrix() { return m_matrix; }

private:
    int m_device_id;
    SizeType m_nstages;
    SizeType m_n;
    thrust::device_vector<float> m_matrix;
    mutable thrust::device_vector<float> m_thresholds_d;
    mutable thrust::device_vector<float> m_margins_d;
};

} // namespace

// CUDA-specific implementation
class ThresholdsCudaEngine final : public detail::ThresholdsEngine {
public:
    ThresholdsCudaEngine(const ThresholdProblem& problem,
                         uint64_t seed,
                         int device_id)
        : ThresholdsEngine(detail::make_signal_model(problem), seed),
          m_device_id(device_id),
          m_nbins_padded((model().nbins + 3) & ~SizeType{3}) {
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto& m = model();
        m_device      = std::make_unique<DeviceData>();
        // The kernels read the profile as float4, zero beyond nbins.
        std::vector<float> profile = m.profile;
        profile.resize(m_nbins_padded, 0.0F);
        m_device->profile = profile;
        std::vector<float2> priors;
        const auto boxes =
            make_box_widths(m.box_score_widths, m.nbins, m_max_canon_width,
                            m.wlse_priors, priors);
        m_device->box_widths  = boxes;
        m_device->wlse_priors = priors;
        std::vector<BoxWidth> by_len(m.nbins + 1, BoxWidth{0, 0.0F, 0.0F, 0U});
        for (const auto& box : boxes) {
            by_len[box.w] = box;
        }
        m_device->box_by_len = by_len;
    }
    ~ThresholdsCudaEngine() override {
        cuda_utils::free_on_device(m_device_id, [this] { m_device.reset(); });
    }
    ThresholdsCudaEngine(const ThresholdsCudaEngine&)            = delete;
    ThresholdsCudaEngine& operator=(const ThresholdsCudaEngine&) = delete;
    ThresholdsCudaEngine(ThresholdsCudaEngine&&)                 = delete;
    ThresholdsCudaEngine& operator=(ThresholdsCudaEngine&&)      = delete;

    std::vector<State> evaluate(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed,
                                bool h0_only) const override {
        const SizeType nstages = model().nstages;
        detail::check_schedule(thresholds, nstages, ntrials,
                               "ThresholdsCuda::evaluate");
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const uint32_t nbr   = h0_only ? 1U : 2U;
        const TrialBlock trials{.ntrials = ntrials_u, .nbranches = nbr};

        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> folds(trials.rows() * m_nbins_padded);
        thrust::device_vector<float> next(trials.rows() * m_nbins_padded);
        thrust::device_vector<float> scores(trials.rows());
        thrust::device_vector<uint32_t> idx(trials.rows());
        thrust::device_vector<uint32_t> n_sel(2, 0U);
        // counts[2 * (s + 1) + branch]: survivors after stage s; [0, 1]: start
        thrust::device_vector<uint32_t> counts(2 * (nstages + 1), ntrials_u);
        IndexSelector<AboveThreshold> selector(ntrials_u, stream);
        const cuda_utils::DrainOnUnwind drain(stream);

        init_folds(trials, seed, raw(folds), stream);
        for (SizeType istage = 0; istage < nstages; ++istage) {
            interrupt::check(stream);
            uint32_t* n_in = raw(counts) + (2 * istage);
            score_stage(trials, istage, seed, raw(folds), n_in, raw(next),
                        raw(scores), stream);
            for (uint32_t b = 0; b < nbr; ++b) {
                selector.select(ntrials_u,
                                AboveThreshold{raw(scores) + (b * ntrials),
                                               thresholds[istage]},
                                raw(idx) + (b * ntrials), raw(n_sel) + b);
            }
            compact_survivors(trials, raw(next), raw(scores), raw(idx),
                              raw(n_sel), raw(folds), n_in + 2, stream);
        }
        std::vector<uint32_t> counts_h(counts.size());
        download(counts_h.data(), raw(counts), counts_h.size(), stream);
        synchronize(stream);

        std::vector<State> states(nstages);
        State prev            = State::initial();
        const float ntrials_f = static_cast<float>(ntrials);
        for (SizeType istage = 0; istage < nstages; ++istage) {
            const uint32_t c0 = counts_h[2 * (istage + 1)];
            const uint32_t c1 =
                h0_only ? ntrials_u : counts_h[(2 * (istage + 1)) + 1];
            prev           = prev.gen_next(thresholds[istage],
                                           static_cast<float>(c0) / ntrials_f,
                                           static_cast<float>(c1) / ntrials_f,
                                           model().branching_pattern[istage]);
            states[istage] = prev;
            if (c1 == 0) {
                break; // later stages stay empty
            }
        }
        return states;
    }

    detail::NoiseGenealogy
    simulate_h0_genealogy(std::span<const float> thresholds,
                          SizeType ntrials,
                          uint64_t seed) const override {
        const SizeType nstages = model().nstages;
        detail::check_schedule(thresholds, nstages, ntrials,
                               "ThresholdsCuda::simulate_h0_genealogy");
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const TrialBlock trials{.ntrials = ntrials_u};

        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> folds(ntrials * m_nbins_padded);
        thrust::device_vector<float> next(ntrials * m_nbins_padded);
        thrust::device_vector<float> scores(nstages * ntrials);
        thrust::device_vector<uint32_t> parent(nstages * ntrials);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> n_sel(1, 0U);
        // counts[s + 1]: survivors after stage s
        thrust::device_vector<uint32_t> counts(nstages + 1, ntrials_u);
        IndexSelector<AboveThreshold> selector(ntrials_u, stream);
        const cuda_utils::DrainOnUnwind drain(stream);

        init_folds(trials, seed, raw(folds), stream);
        for (SizeType istage = 0; istage < nstages; ++istage) {
            interrupt::check(stream);
            uint32_t* n_in      = raw(counts) + istage;
            float* stage_scores = raw(scores) + (istage * ntrials);
            score_stage(trials, istage, seed, raw(folds), n_in, raw(next),
                        stage_scores, stream);
            selector.select(ntrials_u,
                            AboveThreshold{stage_scores, thresholds[istage]},
                            raw(idx), raw(n_sel));
            if (istage + 1 < nstages) {
                genealogy_parent_kernel<<<grid_of(ntrials_u), kBlock, 0,
                                          stream>>>(
                    raw(idx), raw(n_sel), raw(parent) + (istage * ntrials),
                    seed, static_cast<uint32_t>(istage + 1), ntrials_u);
                cuda_utils::check_last_cuda_error("genealogy_parent_kernel");
            }
            compact_survivors(trials, raw(next), stage_scores, raw(idx),
                              raw(n_sel), raw(folds), n_in + 1, stream);
        }
        detail::NoiseGenealogy out;
        out.ntrials = ntrials;
        out.scores.resize(nstages * ntrials);
        out.parent.resize(nstages * ntrials);
        out.pass_rate.resize(nstages);
        std::vector<uint32_t> counts_h(counts.size());
        download(out.scores.data(), raw(scores), out.scores.size(), stream);
        download(out.parent.data(), raw(parent), out.parent.size(), stream);
        download(counts_h.data(), raw(counts), counts_h.size(), stream);
        synchronize(stream);
        for (SizeType s = 0; s < nstages; ++s) {
            out.pass_rate[s] = static_cast<double>(counts_h[s + 1]) /
                               static_cast<double>(ntrials);
            // The floor kept the best trial of a stage without survivors.
            uint32_t* row = out.parent.data() + (s * ntrials);
            if (s + 1 < nstages && row[0] == kInvalidIndex) {
                const float* sc = out.scores.data() + (s * ntrials);
                const auto best = static_cast<uint32_t>(
                    std::max_element(sc, sc + ntrials) - sc);
                std::fill_n(row, ntrials, best);
            }
        }
        return out;
    }

    /// Keeps every stage's survival bits and roots on the device, without host
    /// syncs between stages, and runs the shared accumulator on the host.
    detail::PairedAuditResult paired_union_audit(std::span<const float> base,
                                                 std::span<const float> trial,
                                                 double r,
                                                 double w_terminal,
                                                 SizeType ntrials,
                                                 uint64_t seed) const override {
        const SizeType nstages = model().nstages;
        detail::check_schedule(base, nstages, ntrials,
                               "ThresholdsCuda::paired_union_audit");
        detail::check_schedule(trial, nstages, ntrials,
                               "ThresholdsCuda::paired_union_audit");
        detail::PairedAuditAccumulator acc(model().branching_pattern, r,
                                           w_terminal, ntrials);
        const auto ntrials_u = static_cast<uint32_t>(ntrials);
        const TrialBlock trials{.ntrials = ntrials_u};

        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> folds(ntrials * m_nbins_padded);
        thrust::device_vector<float> next(ntrials * m_nbins_padded);
        thrust::device_vector<float> scores(ntrials);
        thrust::device_vector<uint32_t> idx(ntrials);
        thrust::device_vector<uint32_t> n_sel(1, 0U);
        thrust::device_vector<uint32_t> n_in(1, ntrials_u);
        thrust::device_vector<uint8_t> alive_in(ntrials);
        thrust::device_vector<uint32_t> root_in(ntrials);
        thrust::device_vector<uint8_t> alive(nstages * ntrials);
        thrust::device_vector<uint32_t> root(nstages * ntrials);
        IndexSelector<NonZeroByte> selector(ntrials_u, stream);
        const cuda_utils::DrainOnUnwind drain(stream);

        const dim3 grid = grid_of(ntrials_u);
        init_folds(trials, seed, raw(folds), stream);
        union_audit_init_kernel<<<grid, kBlock, 0, stream>>>(
            raw(alive_in), raw(root_in), ntrials_u);
        cuda_utils::check_last_cuda_error("union_audit_init_kernel");
        for (SizeType istage = 0; istage < nstages; ++istage) {
            interrupt::check(stream);
            score_stage(trials, istage, seed, raw(folds), raw(n_in), raw(next),
                        raw(scores), stream);
            uint8_t* stage_alive = raw(alive) + (istage * ntrials);
            uint32_t* stage_root = raw(root) + (istage * ntrials);
            union_audit_mark_kernel<<<grid, kBlock, 0, stream>>>(
                raw(scores), raw(alive_in), raw(root_in), raw(n_in),
                stage_alive, stage_root, base[istage], trial[istage], seed,
                static_cast<uint32_t>(istage), ntrials_u);
            cuda_utils::check_last_cuda_error("union_audit_mark_kernel");
            if (istage + 1 == nstages) {
                break;
            }
            selector.select(ntrials_u, NonZeroByte{stage_alive}, raw(idx),
                            raw(n_sel));
            gather_survivors(trials, raw(next), raw(idx), raw(n_sel),
                             raw(folds), stream);
            union_audit_compact_meta_kernel<<<grid, kBlock, 0, stream>>>(
                stage_alive, stage_root, raw(idx), raw(n_sel), raw(alive_in),
                raw(root_in), raw(n_in), ntrials_u);
            cuda_utils::check_last_cuda_error(
                "union_audit_compact_meta_kernel");
        }

        std::vector<uint8_t> alive_h(nstages * ntrials);
        std::vector<uint32_t> root_h(nstages * ntrials);
        download(alive_h.data(), raw(alive), alive_h.size(), stream);
        download(root_h.data(), raw(root), root_h.size(), stream);
        synchronize(stream);
        for (SizeType istage = 0; istage < nstages; ++istage) {
            const SizeType row = istage * ntrials;
            if (acc.add_stage(istage, std::span(alive_h).subspan(row, ntrials),
                              std::span(root_h).subspan(row, ntrials)) == 0) {
                break;
            }
        }
        return acc.finish();
    }

    std::vector<float> simulate_h1_scores(SizeType ntrials,
                                          uint64_t seed) const override {
        detail::check_ntrials(ntrials, "ThresholdsCuda::simulate_h1_scores");
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> matrix;
        simulate_h1_scores_device(ntrials, seed, stream, matrix);
        std::vector<float> h1_scores(matrix.size());
        download(h1_scores.data(), raw(matrix), h1_scores.size(), stream);
        synchronize(stream);
        return h1_scores;
    }

    /// Kept on the device.
    std::unique_ptr<detail::SignalBank>
    make_signal_bank(SizeType n, uint64_t seed) const override {
        detail::check_ntrials(n, "ThresholdsCuda::make_signal_bank");
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        auto bank =
            std::make_unique<DeviceSignalBank>(m_device_id, model().nstages, n);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        simulate_h1_scores_device(n, seed, stream, bank->matrix());
        return bank;
    }

    std::vector<float> h1_margins_above(std::span<const float> thresholds,
                                        float min_margin,
                                        SizeType ntrials,
                                        uint64_t seed) const override {
        detail::check_schedule(thresholds, model().nstages, ntrials,
                               "ThresholdsCuda::h1_margins_above");
        if (model().nbins <= kMaxUnprunedBins) {
            return make_signal_bank(ntrials, seed)->margins(thresholds);
        }
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> margins;
        const cuda_utils::DrainOnUnwind drain(stream);
        simulate_h1_margins_above_device(thresholds, min_margin, ntrials, seed,
                                         stream, margins);
        std::vector<float> out(ntrials);
        download(out.data(), raw(margins), ntrials, stream);
        synchronize(stream);
        return out;
    }

    SizeType count_h1_survivors(std::span<const float> thresholds,
                                SizeType ntrials,
                                uint64_t seed) const override {
        detail::check_schedule(thresholds, model().nstages, ntrials,
                               "ThresholdsCuda::count_h1_survivors");
        if (model().nbins <= kMaxUnprunedBins) {
            const auto margins =
                make_signal_bank(ntrials, seed)->margins(thresholds);
            return static_cast<SizeType>(std::ranges::count_if(
                margins, [](float m) { return m > 0.0F; }));
        }
        const cuda_utils::CudaSetDeviceGuard device_guard(m_device_id);
        const auto owned_stream = cuda_utils::ScopedStream::create(m_device_id);
        const cudaStream_t stream = owned_stream.get();
        thrust::device_vector<float> margins;
        const cuda_utils::DrainOnUnwind drain(stream);
        simulate_h1_margins_above_device(thresholds, 0.0F, ntrials, seed,
                                         stream, margins);
        return static_cast<SizeType>(
            thrust::count_if(thrust::cuda::par.on(stream), margins.begin(),
                             margins.end(), PositiveFloat{}));
    }

private:
    /// Up to this many bins an unpruned bank is faster than dropping trials.
    static constexpr SizeType kMaxUnprunedBins = 128;

    /// The trials a buffer of folds holds, one row each: first_trial +
    /// [0, ntrials) of the branches from first_branch (0: noise, 1: signal).
    /// The random streams are those of the branch and trial, wherever the row
    /// is.
    struct TrialBlock {
        uint32_t ntrials;
        uint32_t nbranches{1};
        uint32_t first_branch{0};
        uint32_t first_trial{0};
        uint32_t rows() const { return nbranches * ntrials; }
    };

    /// Device constants of every simulation.
    struct DeviceData {
        thrust::device_vector<float> profile; ///< nbins_padded values
        thrust::device_vector<BoxWidth> box_widths;
        /// Box widths indexed by length (w == 0: not a width), nbins + 1.
        thrust::device_vector<BoxWidth> box_by_len;
        thrust::device_vector<float2> wlse_priors; ///< WLSE modes only
    };

    TrialSimParams trial_sim_params(SizeType stage, uint64_t seed) const {
        const auto& m = model();
        const auto& d = *m_device;
        return TrialSimParams{
            .profile      = raw(d.profile),
            .widths       = raw(d.box_widths),
            .box_by_len   = raw(d.box_by_len),
            .nwidths      = static_cast<uint32_t>(d.box_widths.size()),
            .nbins        = static_cast<uint32_t>(m.nbins),
            .nbins_padded = static_cast<uint32_t>(m_nbins_padded),
            .bias_snr     = m.bias_snr,
            .var_in       = static_cast<float>(stage + 1),
            .var_add      = 1.0F,
            .seed         = seed,
            .double_c2    = m.double_c2,
            .use_double =
                m.score_mode == ScoreMode::kDoubleBoxcarGlrt ? 1U : 0U,
            .wlse_priors = d.wlse_priors.empty() ? nullptr : raw(d.wlse_priors),
            .wlse_tau    = m.stage_tau(stage),
            .wlse_nwidths = static_cast<uint32_t>(m.box_score_widths.size())};
    }

    template <typename F> void with_scorer(F&& f) const {
        const ScoreMode mode = model().score_mode;
        dispatch_scorer(model().nbins, m_nbins_padded, m_max_canon_width,
                        /*allow_reg=*/mode == ScoreMode::kBoxcarGlrt,
                        /*use_wlse=*/is_wlse_score_mode(mode),
                        std::forward<F>(f));
    }

    /// The folds before the first stage: one segment.
    void init_folds(const TrialBlock& trials,
                    uint64_t seed,
                    float* folds,
                    cudaStream_t stream) const {
        simulate_folds_init_eval_kernel<<<grid_of(trials.rows()), kBlock, 0,
                                          stream>>>(
            folds, raw(m_device->profile),
            static_cast<uint32_t>(m_nbins_padded), model().bias_snr, 1.0F, seed,
            trials.ntrials, trials.first_trial, trials.nbranches,
            trials.first_branch);
        cuda_utils::check_last_cuda_error("simulate_folds_init_eval_kernel");
    }

    /// Adds a segment to every trial and scores it. The first n_in[branch]
    /// rows of @p in survived the last stage; the others are resampled from
    /// them.
    void score_stage(const TrialBlock& trials,
                     SizeType stage,
                     uint64_t seed,
                     const float* in,
                     const uint32_t* n_in,
                     float* out,
                     float* scores,
                     cudaStream_t stream) const {
        const uint32_t offset = trials.first_branch * trials.ntrials;
        const auto params     = trial_sim_params(stage, seed);
        with_scorer([&]<typename Scorer>() {
            ScorerLaunch<Scorer>::evaluate_stage(
                stream, in, n_in, out, scores, params, trials.ntrials,
                static_cast<uint32_t>(stage), offset, trials.first_trial,
                offset + trials.rows(), offset);
        });
        cuda_utils::check_last_cuda_error("evaluate_stage_kernel");
    }

    /// Moves the selected rows of every branch to its front.
    void gather_survivors(const TrialBlock& trials,
                          const float* folds,
                          const uint32_t* idx,
                          const uint32_t* n_sel,
                          float* compacted,
                          cudaStream_t stream) const {
        evaluate_gather_kernel<<<grid_of(trials.rows()), kBlock, 0, stream>>>(
            folds, idx, n_sel, compacted, trials.ntrials,
            static_cast<uint32_t>(m_nbins_padded), trials.nbranches);
        cuda_utils::check_last_cuda_error("evaluate_gather_kernel");
    }

    /// gather_survivors() with the survivor counts in @p n_out. Without a
    /// noise survivor the best noise trial is kept, counted as one.
    void compact_survivors(const TrialBlock& trials,
                           const float* folds,
                           const float* scores,
                           const uint32_t* idx,
                           const uint32_t* n_sel,
                           float* compacted,
                           uint32_t* n_out,
                           cudaStream_t stream) const {
        gather_survivors(trials, folds, idx, n_sel, compacted, stream);
        evaluate_finalize_kernel<kBlock>
            <<<trials.nbranches, kBlock, 0, stream>>>(
                folds, scores, n_sel, compacted, n_out, trials.ntrials,
                static_cast<uint32_t>(m_nbins_padded));
        cuda_utils::check_last_cuda_error("evaluate_finalize_kernel");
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
        const SizeType nstages = model().nstages;
        const SizeType chunk   = h1_chunk_trials(ntrials);
        thrust::device_vector<float> folds_a(chunk * m_nbins_padded);
        thrust::device_vector<float> folds_b(chunk * m_nbins_padded);
        thrust::device_vector<uint32_t> active_trial(chunk);
        thrust::device_vector<uint32_t> next_trial(chunk);
        thrust::device_vector<uint32_t> next_slot(chunk);
        thrust::device_vector<uint8_t> keep(chunk);
        thrust::device_vector<uint32_t> n_sel(1, 0U);
        // The initial value is written on @p stream, in order with the
        // stages that read it.
        margins.resize(ntrials);
        thrust::fill(thrust::cuda::par.on(stream), margins.begin(),
                     margins.end(), std::numeric_limits<float>::max());

        IndexSelector<NonZeroByte> selector(static_cast<uint32_t>(chunk),
                                            stream);
        const cuda_utils::DrainOnUnwind drain(stream);

        constexpr SizeType kCompactPeriod = 8;
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const TrialBlock trials{
                .ntrials =
                    static_cast<uint32_t>(std::min(chunk, ntrials - offset)),
                .first_branch = 1,
                .first_trial  = static_cast<uint32_t>(offset)};
            float* in           = raw(folds_a);
            float* out          = raw(folds_b);
            uint32_t* trial_in  = raw(active_trial);
            uint32_t* trial_out = raw(next_trial);
            uint32_t n_active   = trials.ntrials;
            // The fold of each active trial, after a compaction (nullptr: its
            // own slot).
            const uint32_t* slots = nullptr;
            init_folds(trials, seed, in, stream);
            thrust::sequence(thrust::cuda::par.on(stream), active_trial.begin(),
                             active_trial.begin() + n_active, 0U);
            for (SizeType istage = 0; istage < nstages && n_active > 0U;
                 ++istage) {
                interrupt::check(stream);
                const auto params = trial_sim_params(istage, seed);
                with_scorer([&]<typename Scorer>() {
                    ScorerLaunch<Scorer>::h1_pruned_stage(
                        stream, in, out, slots, trial_in, raw(margins),
                        raw(keep), params, n_active,
                        static_cast<uint32_t>(istage), trials.first_trial,
                        thresholds[istage], min_margin);
                });
                cuda_utils::check_last_cuda_error("h1_pruned_stage");
                std::swap(in, out);
                slots = nullptr;
                if ((istage + 1) % kCompactPeriod == 0 &&
                    istage + 1 < nstages) {
                    selector.select(n_active, NonZeroByte{raw(keep)},
                                    raw(next_slot), raw(n_sel));
                    gather_u32_kernel<<<grid_of(n_active), kBlock, 0, stream>>>(
                        trial_in, raw(next_slot), raw(n_sel), trial_out,
                        n_active);
                    cuda_utils::check_last_cuda_error("gather_u32_kernel");
                    std::swap(trial_in, trial_out);
                    download(&n_active, raw(n_sel), 1, stream);
                    synchronize(stream);
                    slots = raw(next_slot);
                }
            }
        }
        // The local buffers are freed on return: the last stages must have
        // finished with them.
        synchronize(stream);
    }

    /// The scores of simulate_h1_scores() in @p matrix, complete on return.
    void simulate_h1_scores_device(SizeType ntrials,
                                   uint64_t seed,
                                   cudaStream_t stream,
                                   thrust::device_vector<float>& matrix) const {
        // Chunks of trials bound the fold buffers and do not change the
        // scores.
        const SizeType nstages = model().nstages;
        const SizeType chunk   = h1_chunk_trials(ntrials);
        thrust::device_vector<float> folds_a(chunk * m_nbins_padded);
        thrust::device_vector<float> folds_b(chunk * m_nbins_padded);
        matrix.resize(nstages * ntrials);
        // Nothing is pruned: every row survives.
        const thrust::device_vector<uint32_t> n_in(
            2, static_cast<uint32_t>(chunk));
        const cuda_utils::DrainOnUnwind drain(stream);
        for (SizeType offset = 0; offset < ntrials; offset += chunk) {
            const TrialBlock trials{
                .ntrials =
                    static_cast<uint32_t>(std::min(chunk, ntrials - offset)),
                .first_branch = 1,
                .first_trial  = static_cast<uint32_t>(offset)};
            float* in  = raw(folds_a);
            float* out = raw(folds_b);
            init_folds(trials, seed, in, stream);
            for (SizeType istage = 0; istage < nstages; ++istage) {
                interrupt::check(stream);
                score_stage(trials, istage, seed, in, raw(n_in), out,
                            raw(matrix) + (istage * ntrials) + offset, stream);
                std::swap(in, out);
            }
        }
        synchronize(stream);
    }

    int m_device_id;
    SizeType m_nbins_padded; ///< nbins rounded up to a multiple of 4
    SizeType m_max_canon_width{1};
    std::unique_ptr<DeviceData> m_device;
};

namespace detail {
std::unique_ptr<ThresholdsEngine>
make_thresholds_gpu(const ThresholdProblem& problem,
                    std::optional<uint64_t> seed,
                    int device_id) {
    // Held around the whole construction: when it throws, the members already
    // built are freed on their own device.
    const cuda_utils::CudaSetDeviceGuard device_guard(device_id);
    return std::make_unique<ThresholdsCudaEngine>(
        problem, seed ? *seed : std::random_device{}(), device_id);
}
} // namespace detail

} // namespace loki::detection

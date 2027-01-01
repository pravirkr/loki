#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_level_window.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/cuda/kernel_utils.cuh"
#include "lib/cuda/kernels_cuda.cuh"
#include "lib/detail/error_check.hpp"

namespace loki::core {

namespace {

using namespace detail; // NOLINT(google-build-using-namespace): device helpers

// One complex merge level of the frequency sweep. A thread owns one
// (coordinate, harmonic) and a run of segments, so its two phasors are
// computed once and reused for every segment (they do not depend on the
// segment). Harmonics are the fastest index, so loads and stores coalesce.
template <class Parents>
__global__ void
kernel_ffa_complex_iter_sweep(const ComplexTypeCUDA* __restrict__ fold_in,
                              ComplexTypeCUDA* __restrict__ fold_out,
                              Parents parents,
                              uint32_t ncoords_cur,
                              uint32_t ncoords_prev,
                              uint32_t nsegments,
                              uint32_t segs_per_thread,
                              uint32_t nbins_f,
                              float nbins,
                              float inv_nbins) {
    const size_t tid =
        (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const size_t per_group = static_cast<size_t>(ncoords_cur) * nbins_f;
    const size_t group     = tid / per_group;
    const size_t rem       = tid - (group * per_group);
    const auto icoord      = static_cast<uint32_t>(rem / nbins_f);
    const auto k =
        static_cast<uint32_t>(rem - (static_cast<size_t>(icoord) * nbins_f));
    const size_t seg_begin = group * segs_per_thread;
    if (seg_begin >= nsegments) {
        return;
    }
    const auto seg_end = static_cast<uint32_t>(
        min(static_cast<size_t>(nsegments), seg_begin + segs_per_thread));

    const TailHeadF th = parents.get(icoord);
    const Phasor ph    = fourier_phasor(k, th.shift_head, nbins, inv_nbins);
    Phasor pt{1.0F, 0.0F};
    if constexpr (Parents::kTailShift) {
        pt = fourier_phasor(k, th.shift_tail, nbins, inv_nbins);
    }
    const uint32_t stride = 2 * nbins_f;
    for (auto iseg = static_cast<uint32_t>(seg_begin); iseg < seg_end; ++iseg) {
        const ComplexTypeCUDA* tail =
            fold_in +
            profile_offset(2 * iseg, ncoords_prev, th.i_tail, stride) + k;
        const ComplexTypeCUDA* head =
            fold_in +
            profile_offset((2 * iseg) + 1, ncoords_prev, th.i_head, stride) + k;
        ComplexTypeCUDA* out =
            fold_out + profile_offset(iseg, ncoords_cur, icoord, stride) + k;
        out[0] = merge_c<Parents::kTailShift>(tail[0], head[0], pt, ph);
        out[nbins_f] =
            merge_c<Parents::kTailShift>(tail[nbins_f], head[nbins_f], pt, ph);
    }
}

// Parents of a merge of several segments at once (FFAMergeRow).
__global__ void kernel_ffa_merge_resolve(const FFAMergeRow* __restrict__ rows,
                                         FFAAccelResolveLevel lvl,
                                         uint32_t ways,
                                         FFAMergeCoords coords) {
    const uint32_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid >= lvl.n_accel_cur * lvl.n_freq_cur) {
        return;
    }
    const uint32_t accel   = tid / lvl.n_freq_cur;
    const FFAMergeRow& row = rows[accel];
    const double f         = lvl.cols[tid - (accel * lvl.n_freq_cur)];
    uint32_t col[FFAMergeRow::kMaxWays]  = {};
    uint32_t turn[FFAMergeRow::kMaxWays] = {};
    for (uint32_t q = 0; q < ways; ++q) {
        col[q] = utils::get_nearest_idx_analytical_device(
            f * row.w[q], lvl.f_min, lvl.f_max, lvl.n_freq_prev);
        const double turns = row.u[q] * f;
        turn[q]            = static_cast<uint32_t>(
            static_cast<uint64_t>((turns - floor(turns)) * 0x1p32));
    }
    for (uint32_t i = 0; i < ways / 2; ++i) {
        coords.cols[i][tid]  = {col[2 * i], col[(2 * i) + 1]};
        coords.turns[i][tid] = {turn[2 * i], turn[(2 * i) + 1]};
    }
}

// exp(-2 pi i k turn), turn in units of 2^-32 turns: k * turn wraps exactly.
__device__ __forceinline__ Phasor turn_phasor(uint32_t k, uint32_t turn) {
    Phasor p;
    sincospif(static_cast<float>(static_cast<int32_t>(k * turn)) * -0x1p-31F,
              &p.s, &p.c);
    return p;
}

// One complex accel merge of WAYS segments at once. A thread owns one harmonic
// and a run of neighbouring frequencies of one output (segment, accel row).
// Its phasors advance by a constant factor from one frequency to the next, and
// a parent that the next frequency shares is not loaded again.
template <int WAYS>
__global__ void
kernel_ffa_complex_merge(const ComplexTypeCUDA* __restrict__ fold_in,
                         ComplexTypeCUDA* __restrict__ fold_out,
                         const FFAMergeRow* __restrict__ rows,
                         FFAMergeCoords coords,
                         FFALevelWindow in,
                         FFALevelWindow out,
                         uint32_t run,
                         uint32_t nsegments,
                         uint32_t nbins_f) {
    const size_t tid =
        (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const uint32_t runs  = (out.width + run - 1) / run;
    const size_t item    = tid / nbins_f;
    const auto k         = static_cast<uint32_t>(tid - (item * nbins_f));
    const auto seg_row   = static_cast<uint32_t>(item / runs);
    const uint32_t begin = static_cast<uint32_t>(item % runs) * run;
    const uint32_t iseg  = seg_row / out.rows;
    const uint32_t row   = seg_row - (iseg * out.rows);
    if (iseg >= nsegments || (out.first != nullptr &&
                              out.first[seg_row] == FFALevelWindow::kUnused)) {
        return;
    }
    const uint32_t first  = out.first == nullptr ? 0U : out.first[seg_row];
    const uint32_t end    = min(begin + run, out.width);
    const size_t stride   = 2 * nbins_f;
    const uint32_t icoord = (row * out.cols) + first;
    const FFAMergeRow& r  = rows[row];

    Phasor p[WAYS];
    Phasor step[WAYS];
    uint32_t in_first[WAYS];
    uint32_t loaded[WAYS];
    const ComplexTypeCUDA* src[WAYS];
    ComplexTypeCUDA e[WAYS];
    ComplexTypeCUDA v[WAYS];
#pragma unroll
    for (int q = 0; q < WAYS; ++q) {
        const uint2 turn      = coords.turns[q / 2][icoord + begin];
        p[q]                  = turn_phasor(k, q % 2 == 0 ? turn.x : turn.y);
        step[q]               = turn_phasor(k, r.step[q]);
        const uint32_t parent = (((WAYS * iseg) + q) * in.rows) + r.parent;
        in_first[q]           = in.first == nullptr ? 0U : in.first[parent];
        src[q] =
            fold_in + (static_cast<size_t>(parent) * in.width * stride) + k;
        loaded[q] = UINT32_MAX;
    }
    auto* dst =
        fold_out +
        (((static_cast<size_t>(seg_row) * out.width) + begin) * stride) + k;
    for (uint32_t i = begin; i < end; ++i, dst += stride) {
        uint2 cols[WAYS / 2];
#pragma unroll
        for (int q = 0; q < WAYS / 2; ++q) {
            cols[q] = coords.cols[q][icoord + i];
        }
        ComplexTypeCUDA se{0.0F, 0.0F};
        ComplexTypeCUDA sv{0.0F, 0.0F};
#pragma unroll
        for (int q = 0; q < WAYS; ++q) {
            const uint32_t col = q % 2 == 0 ? cols[q / 2].x : cols[q / 2].y;
            if (col != loaded[q]) {
                loaded[q] = col;
                // Columns outside the window belong to unread output.
                const auto* from =
                    src[q] + (min(col - in_first[q], in.width - 1U) * stride);
                e[q] = from[0];
                v[q] = from[nbins_f];
            }
            se   = merge_c<false>(se, e[q], p[q], p[q]);
            sv   = merge_c<false>(sv, v[q], p[q], p[q]);
            p[q] = phasor_mul(p[q], step[q]);
        }
        dst[0]       = se;
        dst[nbins_f] = sv;
    }
}

// One accel merge of WAYS segments at once in the time domain: every parent is
// rotated by whole bins. A thread owns one bin.
template <int WAYS>
__global__ void kernel_ffa_merge(const float* __restrict__ fold_in,
                                 float* __restrict__ fold_out,
                                 const FFAMergeRow* __restrict__ rows,
                                 FFAMergeCoords coords,
                                 FFALevelWindow in,
                                 FFALevelWindow out,
                                 uint32_t nsegments,
                                 uint32_t nbins) {
    const size_t tid =
        (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const auto item        = static_cast<uint32_t>(tid / nbins);
    const auto bin         = static_cast<uint32_t>(tid % nbins);
    const uint32_t seg_row = item / out.width;
    const uint32_t i       = item - (seg_row * out.width);
    const uint32_t iseg    = seg_row / out.rows;
    const uint32_t row     = seg_row - (iseg * out.rows);
    if (iseg >= nsegments || (out.first != nullptr &&
                              out.first[seg_row] == FFALevelWindow::kUnused)) {
        return;
    }
    const uint32_t icoord =
        (row * out.cols) + i + (out.first == nullptr ? 0U : out.first[seg_row]);
    const size_t stride  = 2 * nbins;
    const uint32_t above = rows[row].parent;
    float e[WAYS];
    float v[WAYS];
#pragma unroll
    for (int q = 0; q < WAYS; ++q) {
        const uint2 cols     = coords.cols[q / 2][icoord];
        const uint2 turns    = coords.turns[q / 2][icoord];
        const uint32_t col   = q % 2 == 0 ? cols.x : cols.y;
        const uint32_t shift = turn_bins(q % 2 == 0 ? turns.x : turns.y, nbins);
        const uint32_t parent = (((WAYS * iseg) + q) * in.rows) + above;
        // Columns outside the window belong to unread output.
        const uint32_t at = in.first == nullptr
                                ? col
                                : min(col - in.first[parent], in.width - 1U);
        const float* from =
            fold_in +
            (((static_cast<size_t>(parent) * in.width) + at) * stride) +
            (bin < shift ? bin + nbins - shift : bin - shift);
        e[q] = from[0];
        v[q] = from[nbins];
    }
    float* dst = fold_out + (static_cast<size_t>(item) * stride) + bin;
    if constexpr (WAYS == 2) {
        dst[0]     = e[0] + e[1];
        dst[nbins] = v[0] + v[1];
    } else {
        dst[0]     = (e[0] + e[1]) + (e[2] + e[3]);
        dst[nbins] = (v[0] + v[1]) + (v[2] + v[3]);
    }
}

template <class Parents>
void launch_complex_iter_sweep(const ComplexTypeCUDA* fold_in,
                               ComplexTypeCUDA* fold_out,
                               const Parents& parents,
                               SizeType ncoords_cur,
                               SizeType ncoords_prev,
                               SizeType nsegments,
                               SizeType nbins_f,
                               SizeType nbins,
                               cudaStream_t stream) {
    const SizeType per_group = ncoords_cur * nbins_f;
    if (per_group == 0 || nsegments == 0) {
        return;
    }
    // Enough threads to fill the GPU; the rest of the work is a segment loop.
    constexpr SizeType kTargetThreads = SizeType{1} << 20U;
    const SizeType total              = per_group * nsegments;
    const SizeType segs_per_thread    = std::clamp<SizeType>(
        total / kTargetThreads, 1, std::min<SizeType>(nsegments, 64));
    const SizeType groups = (nsegments + segs_per_thread - 1) / segs_per_thread;
    constexpr SizeType kThreads = 256;
    const SizeType blocks = ((groups * per_group) + kThreads - 1) / kThreads;
    // The kernel takes 32-bit sizes and forms 2 * nsegments and 2 * nbins_f.
    error_check::check_less_equal(
        std::max(
            {ncoords_cur, ncoords_prev, 2 * nsegments, 2 * nbins_f, blocks}),
        SizeType{UINT32_MAX},
        "ffa_complex_iter_sweep_cuda: a size exceeds 32 bits");
    const dim3 grid(static_cast<uint32_t>(blocks));
    cuda_utils::check_kernel_launch_params(grid, dim3(kThreads));
    kernel_ffa_complex_iter_sweep<Parents><<<grid, kThreads, 0, stream>>>(
        fold_in, fold_out, parents, static_cast<uint32_t>(ncoords_cur),
        static_cast<uint32_t>(ncoords_prev), static_cast<uint32_t>(nsegments),
        static_cast<uint32_t>(segs_per_thread), static_cast<uint32_t>(nbins_f),
        static_cast<float>(nbins), 1.0F / static_cast<float>(nbins));
    cuda_utils::check_last_cuda_error(
        "kernel_ffa_complex_iter_sweep launch failed");
}

// Phase-bin map of the time-domain brute fold, as ComputePhase
// (fold_cuda.cu) computes it.
__global__ void kernel_brute_fold_phase_map(const double* __restrict__ freqs,
                                            uint32_t nfreqs,
                                            uint32_t segment_len,
                                            uint32_t nbins,
                                            double tsamp,
                                            double t_ref,
                                            uint32_t* __restrict__ phase_map) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx >= static_cast<size_t>(nfreqs) * segment_len) {
        return;
    }
    const auto ifreq = static_cast<uint32_t>(idx / segment_len);
    const auto isamp =
        static_cast<uint32_t>(idx - (static_cast<size_t>(ifreq) * segment_len));
    const double proper_time = (static_cast<double>(isamp) * tsamp) - t_ref;
    const float phase =
        utils::get_phase_idx_device(proper_time, freqs[ifreq], nbins, 0.0);
    const uint32_t shift = __float2uint_rz(phase + 0.5F);
    phase_map[idx]       = (shift == nbins) ? 0 : shift;
}

struct FreqLvlC {
    const uint32_t* idx;
    const float* shift;
    uint32_t ncoords;
};

template <int K> struct FreqLvlsC {
    FreqLvlC level[K];
};

__device__ __forceinline__ uint32_t lower_bound_idx(const uint32_t* data,
                                                    uint32_t n,
                                                    uint32_t key) {
    uint32_t lo = 0;
    uint32_t hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1U);
        if (data[mid] < key) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// K frequency-only complex merge levels for one ancestor coordinate and a
// tile of 2^K segments, intermediates in shared memory (the complex
// counterpart of kernel_ffa_freq_fuse). Each child's phasor of harmonic k is
// computed once per level and reused for all of its segments.
template <int K>
__global__ void
kernel_ffa_complex_freq_fuse(const ComplexTypeCUDA* __restrict__ fold_in,
                             ComplexTypeCUDA* __restrict__ fold_out,
                             FreqLvlsC<K> levels,
                             uint32_t ncoords_in,
                             uint32_t ncoords_out,
                             uint32_t nbins_f,
                             float nbins,
                             float inv_nbins) {
    constexpr int kCap      = 1 << K;
    const uint32_t stride   = 2U * nbins_f;
    const uint32_t tid      = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    const size_t block_id   = blockIdx.x;
    const auto ancestor     = static_cast<uint32_t>(block_id % ncoords_in);
    const auto tile         = static_cast<uint32_t>(block_id / ncoords_in);
    const uint32_t seg0     = tile << K;

    extern __shared__ __align__(16) unsigned char fuse_smem_raw[]; // NOLINT
    auto* fuse_smem = reinterpret_cast<ComplexTypeCUDA*>(fuse_smem_raw);
    ComplexTypeCUDA* bufs[2] = {fuse_smem, fuse_smem + (kCap * stride)};

    for (uint32_t i = tid; i < kCap * stride; i += nthreads) {
        const uint32_t prof = i / stride;
        const uint32_t elem = i - (prof * stride);
        bufs[0][i] =
            fold_in[profile_offset(seg0 + prof, ncoords_in, ancestor, stride) +
                    elem];
    }
    __shared__ uint32_t s_lo;
    __shared__ uint32_t s_nout;
    __shared__ float s_shift[kCap];
    __shared__ uint32_t s_local[kCap];

    uint32_t parent_lo = ancestor;
    uint32_t nparents  = 1;
    uint32_t nseg      = static_cast<uint32_t>(kCap);
    int cur_buf        = 0;
    for (int step = 0; step < K; ++step) {
        __syncthreads();
        if (tid == 0) {
            const FreqLvlC lvl = levels.level[step];
            const uint32_t lo =
                lower_bound_idx(lvl.idx, lvl.ncoords, parent_lo);
            const uint32_t hi =
                lower_bound_idx(lvl.idx, lvl.ncoords, parent_lo + nparents);
            s_lo   = lo;
            s_nout = hi - lo;
        }
        __syncthreads();
        const uint32_t lo   = s_lo;
        const uint32_t nout = s_nout;
        for (uint32_t child = tid; child < nout; child += nthreads) {
            s_shift[child] = levels.level[step].shift[lo + child];
            s_local[child] = levels.level[step].idx[lo + child] - parent_lo;
        }
        __syncthreads();

        const uint32_t nseg_out    = nseg >> 1U;
        ComplexTypeCUDA* nxt       = bufs[1 - cur_buf];
        const ComplexTypeCUDA* src = bufs[cur_buf];
        for (uint32_t item = tid; item < nout * nbins_f; item += nthreads) {
            const uint32_t child = item / nbins_f;
            const uint32_t k     = item - (child * nbins_f);
            const uint32_t local = s_local[child];
            const Phasor ph =
                fourier_phasor(k, s_shift[child], nbins, inv_nbins);
            const Phasor one{1.0F, 0.0F};
            for (uint32_t seg = 0; seg < nseg_out; ++seg) {
                const ComplexTypeCUDA* tail =
                    src + ((((seg * 2U) * nparents) + local) * stride) + k;
                const ComplexTypeCUDA* head =
                    src + (((((seg * 2U) + 1U) * nparents) + local) * stride) +
                    k;
                ComplexTypeCUDA* dst =
                    nxt + (((seg * nout) + child) * stride) + k;
                dst[0] = merge_c<false>(tail[0], head[0], one, ph);
                dst[nbins_f] =
                    merge_c<false>(tail[nbins_f], head[nbins_f], one, ph);
            }
        }
        parent_lo = lo;
        nparents  = nout;
        nseg      = nseg_out;
        cur_buf ^= 1;
    }
    __syncthreads();
    const ComplexTypeCUDA* src = bufs[cur_buf];
    for (uint32_t i = tid; i < nparents * stride; i += nthreads) {
        const uint32_t child = i / stride;
        const uint32_t elem  = i - (child * stride);
        fold_out[profile_offset(tile, ncoords_out, parent_lo + child, stride) +
                 elem]       = src[i];
    }
}

template <int K> SizeType complex_freq_fuse_static_smem() {
    static const SizeType bytes = [] {
        cudaFuncAttributes attr{};
        cuda_utils::check_cuda_call(
            cudaFuncGetAttributes(&attr, kernel_ffa_complex_freq_fuse<K>),
            "cudaFuncGetAttributes kernel_ffa_complex_freq_fuse failed");
        return static_cast<SizeType>(attr.sharedSizeBytes);
    }();
    return bytes;
}

SizeType complex_freq_fuse_dynamic_smem(int k, SizeType nbins_f) {
    return 2ULL * (SizeType{1} << k) * 2ULL * nbins_f * sizeof(ComplexTypeCUDA);
}

template <int K>
void launch_complex_freq_fuse(const ComplexTypeCUDA* fold_in,
                              ComplexTypeCUDA* fold_out,
                              const uint32_t* const* level_idx,
                              const float* const* level_shift,
                              const uint32_t* level_ncoords,
                              uint32_t ncoords_in,
                              uint32_t ncoords_out,
                              uint32_t nsegments_in,
                              uint32_t nbins_f,
                              uint32_t nbins,
                              cudaStream_t stream) {
    FreqLvlsC<K> levels{};
    for (int step = 0; step < K; ++step) {
        levels.level[step] = FreqLvlC{.idx     = level_idx[step],
                                      .shift   = level_shift[step],
                                      .ncoords = level_ncoords[step]};
    }
    const size_t nblocks = static_cast<size_t>(nsegments_in >> K) * ncoords_in;
    const SizeType smem  = complex_freq_fuse_dynamic_smem(K, nbins_f);
    const SizeType total_smem = smem + complex_freq_fuse_static_smem<K>();
    error_check::check_less_equal(
        total_smem, cuda_utils::get_max_shared_memory_optin(),
        "launch_complex_freq_fuse: tile exceeds the shared memory per block");
    if (total_smem > cuda_utils::get_max_shared_memory()) {
        cuda_utils::check_cuda_call(
            cudaFuncSetAttribute(kernel_ffa_complex_freq_fuse<K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)),
            "cudaFuncSetAttribute kernel_ffa_complex_freq_fuse failed");
    }
    constexpr uint32_t kThreads = 256;
    cuda_utils::check_kernel_launch_params(dim3(static_cast<unsigned>(nblocks)),
                                           dim3(kThreads));
    kernel_ffa_complex_freq_fuse<K>
        <<<static_cast<unsigned>(nblocks), kThreads, smem, stream>>>(
            fold_in, fold_out, levels, ncoords_in, ncoords_out, nbins_f,
            static_cast<float>(nbins), 1.0F / static_cast<float>(nbins));
    cuda_utils::check_last_cuda_error(
        "kernel_ffa_complex_freq_fuse launch failed");
}

} // namespace

bool ffa_complex_freq_fuse_fits_smem(int k, SizeType nbins_f) {
    SizeType static_bytes = 0;
    switch (k) {
    case 2:
        static_bytes = complex_freq_fuse_static_smem<2>();
        break;
    case 3:
        static_bytes = complex_freq_fuse_static_smem<3>();
        break;
    case 4:
        static_bytes = complex_freq_fuse_static_smem<4>();
        break;
    case 5:
        static_bytes = complex_freq_fuse_static_smem<5>();
        break;
    default:
        return false;
    }
    return complex_freq_fuse_dynamic_smem(k, nbins_f) + static_bytes <=
           cuda_utils::get_max_shared_memory_optin();
}

void ffa_complex_freq_fused_sweep_cuda(const ComplexTypeCUDA* fold_in,
                                       ComplexTypeCUDA* fold_out,
                                       const uint32_t* const* level_idx,
                                       const float* const* level_shift,
                                       const uint32_t* level_ncoords,
                                       uint32_t ncoords_in,
                                       uint32_t ncoords_out,
                                       uint32_t nsegments_in,
                                       uint32_t nbins_f,
                                       uint32_t nbins,
                                       int k,
                                       cudaStream_t stream) {
    switch (k) {
    case 2:
        launch_complex_freq_fuse<2>(fold_in, fold_out, level_idx, level_shift,
                                    level_ncoords, ncoords_in, ncoords_out,
                                    nsegments_in, nbins_f, nbins, stream);
        break;
    case 3:
        launch_complex_freq_fuse<3>(fold_in, fold_out, level_idx, level_shift,
                                    level_ncoords, ncoords_in, ncoords_out,
                                    nsegments_in, nbins_f, nbins, stream);
        break;
    case 4:
        launch_complex_freq_fuse<4>(fold_in, fold_out, level_idx, level_shift,
                                    level_ncoords, ncoords_in, ncoords_out,
                                    nsegments_in, nbins_f, nbins, stream);
        break;
    case 5:
        launch_complex_freq_fuse<5>(fold_in, fold_out, level_idx, level_shift,
                                    level_ncoords, ncoords_in, ncoords_out,
                                    nsegments_in, nbins_f, nbins, stream);
        break;
    default:
        throw std::invalid_argument(
            "ffa_complex_freq_fused_sweep_cuda: k must be 2 to 5");
    }
}

void brute_fold_phase_map_cuda(const double* freqs,
                               SizeType nfreqs,
                               SizeType segment_len,
                               SizeType nbins,
                               double tsamp,
                               double t_ref,
                               uint32_t* phase_map,
                               cudaStream_t stream) {
    const SizeType total = nfreqs * segment_len;
    if (total == 0) {
        return;
    }
    constexpr SizeType kThreads = 256;
    const dim3 grid((total + kThreads - 1) / kThreads);
    cuda_utils::check_kernel_launch_params(grid, dim3(kThreads));
    kernel_brute_fold_phase_map<<<grid, kThreads, 0, stream>>>(
        freqs, static_cast<uint32_t>(nfreqs),
        static_cast<uint32_t>(segment_len), static_cast<uint32_t>(nbins), tsamp,
        t_ref, phase_map);
    cuda_utils::check_last_cuda_error(
        "kernel_brute_fold_phase_map launch failed");
}

void brute_fold_segment_cuda(const float* ts_e,
                             const float* ts_v,
                             const uint32_t* phase_map,
                             float* fold,
                             SizeType nsegments,
                             SizeType nfreqs,
                             SizeType segment_len,
                             SizeType nbins,
                             cudaStream_t stream,
                             SizeType nsamps) {
    // No split: the searches' memory plan has no room for partial folds.
    brute_fold_ts_cuda(ts_e, ts_v, fold, phase_map, nsegments, nfreqs,
                       segment_len, nbins, stream, nsamps,
                       /*split_long_segments=*/false);
}

void ffa_complex_iter_sweep_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                                 ComplexTypeCUDA* __restrict__ fold_out,
                                 coord::FFACoordDPtrs coords,
                                 SizeType ncoords_cur,
                                 SizeType ncoords_prev,
                                 SizeType nsegments,
                                 SizeType nbins_f,
                                 SizeType nbins,
                                 cudaStream_t stream) {
    launch_complex_iter_sweep(fold_in, fold_out, detail::AccelParentsC{coords},
                              ncoords_cur, ncoords_prev, nsegments, nbins_f,
                              nbins, stream);
}

void ffa_merge_resolve_cuda(const FFAMergeRow* rows,
                            const FFAAccelResolveLevel& level,
                            SizeType ways,
                            const FFAMergeCoords& coords,
                            cudaStream_t stream) {
    constexpr SizeType kThreads = 256;
    const SizeType n = SizeType{level.n_accel_cur} * level.n_freq_cur;
    const dim3 grid((n + kThreads - 1) / kThreads);
    cuda_utils::check_kernel_launch_params(grid, dim3(kThreads));
    kernel_ffa_merge_resolve<<<grid, kThreads, 0, stream>>>(
        rows, level, static_cast<uint32_t>(ways), coords);
    cuda_utils::check_last_cuda_error("kernel_ffa_merge_resolve launch failed");
}

void ffa_merge_cuda(const float* __restrict__ fold_in,
                    float* __restrict__ fold_out,
                    const FFAMergeRow* rows,
                    const FFAMergeCoords& coords,
                    const FFALevelWindow& in,
                    const FFALevelWindow& out,
                    SizeType ways,
                    SizeType nsegments,
                    SizeType nbins,
                    cudaStream_t stream) {
    constexpr SizeType kThreads = 256;
    const SizeType profiles     = nsegments * out.per_segment();
    const SizeType blocks = ((profiles * nbins) + kThreads - 1) / kThreads;
    error_check::check_less_equal(
        std::max({profiles, ways * nsegments * in.per_segment(), blocks}),
        SizeType{UINT32_MAX}, "ffa_merge_cuda: a size exceeds 32 bits");
    const dim3 grid(static_cast<uint32_t>(blocks));
    cuda_utils::check_kernel_launch_params(grid, dim3(kThreads));
    const auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            fold_in, fold_out, rows, coords, in, out,
            static_cast<uint32_t>(nsegments), static_cast<uint32_t>(nbins));
    };
    if (ways == 4) {
        launch(kernel_ffa_merge<4>);
    } else {
        launch(kernel_ffa_merge<2>);
    }
    cuda_utils::check_last_cuda_error("kernel_ffa_merge launch failed");
}

void ffa_complex_merge_cuda(const ComplexTypeCUDA* __restrict__ fold_in,
                            ComplexTypeCUDA* __restrict__ fold_out,
                            const FFAMergeRow* rows,
                            const FFAMergeCoords& coords,
                            const FFALevelWindow& in,
                            const FFALevelWindow& out,
                            SizeType ways,
                            SizeType nsegments,
                            SizeType nbins_f,
                            cudaStream_t stream) {
    // Enough threads to fill the GPU; the rest of the work is the run loop.
    constexpr SizeType kTargetThreads = SizeType{1} << 20U;
    constexpr SizeType kMaxRun        = 16;
    constexpr SizeType kThreads       = 256;
    const SizeType seg_rows           = nsegments * out.rows;
    const SizeType run                = std::clamp<SizeType>(
        seg_rows * out.width * nbins_f / kTargetThreads, 1, kMaxRun);
    const SizeType threads = seg_rows * ((out.width + run - 1) / run) * nbins_f;
    const SizeType blocks  = (threads + kThreads - 1) / kThreads;
    error_check::check_less_equal(
        std::max({seg_rows * out.width, ways * nsegments * in.per_segment(),
                  blocks}),
        SizeType{UINT32_MAX}, "ffa_complex_merge_cuda: a size exceeds 32 bits");
    const dim3 grid(static_cast<uint32_t>(blocks));
    cuda_utils::check_kernel_launch_params(grid, dim3(kThreads));
    const auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            fold_in, fold_out, rows, coords, in, out,
            static_cast<uint32_t>(run), static_cast<uint32_t>(nsegments),
            static_cast<uint32_t>(nbins_f));
    };
    if (ways == 4) {
        launch(kernel_ffa_complex_merge<4>);
    } else {
        launch(kernel_ffa_complex_merge<2>);
    }
    cuda_utils::check_last_cuda_error("kernel_ffa_complex_merge launch failed");
}

void ffa_complex_iter_freq_sweep_cuda(
    const ComplexTypeCUDA* __restrict__ fold_in,
    ComplexTypeCUDA* __restrict__ fold_out,
    coord::FFACoordFreqDPtrs coords,
    SizeType ncoords_cur,
    SizeType ncoords_prev,
    SizeType nsegments,
    SizeType nbins_f,
    SizeType nbins,
    cudaStream_t stream) {
    launch_complex_iter_sweep(fold_in, fold_out, detail::FreqParentsC{coords},
                              ncoords_cur, ncoords_prev, nsegments, nbins_f,
                              nbins, stream);
}

} // namespace loki::core

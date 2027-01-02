#include "lib/cuda/ffa_score_cuda.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_score_device.cuh"
#include "lib/detail/error_check.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::core {

namespace {

using namespace detail; // NOLINT(google-build-using-namespace): device helpers

// Where the bins of one final-level profile come from. Depth 1: the final
// level is merged from its parent level (two segments). Depth 2: the last
// two levels are merged from the grandparent level (four segments), in the
// same float-add order as two kernel_ffa_iter levels:
// (G_tt + G_th) + (G_ht + G_hh). Rows are profile indices into the source
// level; shifts are the rounded integer bin shifts.
template <class FinalParents, class PrevParents, int kDepth>
struct FinalSource {
    static constexpr int kRows = 1 << kDepth;
    FinalParents final_parents; // coordinates of the final level
    PrevParents prev_parents;   // coordinates of the level below (depth 2)
    uint32_t ncoords_prev;      // coordinates of the level below the final one
    uint32_t ncoords_src;       // coordinates of the source level
    uint32_t bin_mask;          // nbins - 1 for a power-of-two nbins, else 0
    FFALevelWindow source;      // columns stored of the source level (depth 2)

    // The source profiles (their elements may need 64-bit offsets) and their
    // total bin shifts: two nested rotations by s1 then s2 are one rotation by
    // (s1 + s2) mod nbins.
    struct Rows {
        uint32_t row[kRows];
        uint32_t shift[kRows];
    };

    __device__ __forceinline__ static uint32_t
    add_shift(uint32_t a, uint32_t b, uint32_t nbins) {
        const uint32_t s = a + b;
        return (s >= nbins) ? s - nbins : s;
    }

    __device__ __forceinline__ Rows get_from_th(const TailHead& th,
                                                uint32_t nbins) const {
        Rows r{};
        if constexpr (kDepth == 1) {
            r.row[0]   = th.i_tail;
            r.row[1]   = ncoords_src + th.i_head;
            r.shift[0] = th.shift_tail;
            r.shift[1] = th.shift_head;
        } else {
            const TailHead pt = prev_parents.get(th.i_tail, nbins);
            const TailHead ph = prev_parents.get(th.i_head, nbins);
            const auto stored = [&](uint32_t segment, uint32_t i) {
                return source.first != nullptr ? source.at(segment, i)
                                               : (segment * ncoords_src) + i;
            };
            r.row[0]   = stored(0, pt.i_tail);
            r.row[1]   = stored(1, pt.i_head);
            r.row[2]   = stored(2, ph.i_tail);
            r.row[3]   = stored(3, ph.i_head);
            r.shift[0] = add_shift(th.shift_tail, pt.shift_tail, nbins);
            r.shift[1] = add_shift(th.shift_tail, pt.shift_head, nbins);
            r.shift[2] = add_shift(th.shift_head, ph.shift_tail, nbins);
            r.shift[3] = add_shift(th.shift_head, ph.shift_head, nbins);
        }
        return r;
    }

    __device__ __forceinline__ Rows get(uint32_t icoord, uint32_t nbins) const {
        return get_from_th(final_parents.get(icoord, nbins), nbins);
    }

    __device__ __forceinline__ static Rows bcast(const Rows& mine, int src) {
        Rows r;
#pragma unroll
        for (int i = 0; i < kRows; ++i) {
            r.row[i]   = __shfl_sync(0xFFFFFFFF, mine.row[i], src);
            r.shift[i] = __shfl_sync(0xFFFFFFFF, mine.shift[i], src);
        }
        return r;
    }

    // (n - shift) mod nbins.
    __device__ __forceinline__ static uint32_t
    rot(uint32_t n, uint32_t shift, uint32_t nbins, uint32_t mask) {
        if (mask != 0) {
            return (n - shift) & mask;
        }
        return (n < shift) ? (n + nbins - shift) : (n - shift);
    }

    // e and v of bin n, in the float-add order of the unfused levels.
    __device__ __forceinline__ void eval(const float* __restrict__ fold,
                                         const Rows& r,
                                         uint32_t n,
                                         uint32_t nbins,
                                         float& e,
                                         float& v) const {
        const size_t stride = 2 * static_cast<size_t>(nbins);
        const auto at       = [&](int i) {
            return fold + (r.row[i] * stride) +
                   rot(n, r.shift[i], nbins, bin_mask);
        };
        const float* a = at(0);
        const float* b = at(1);
        if constexpr (kDepth == 1) {
            e = a[0] + b[0];
            v = a[nbins] + b[nbins];
        } else {
            const float* c = at(2);
            const float* d = at(3);
            e              = (a[0] + b[0]) + (c[0] + d[0]);
            v              = (a[nbins] + b[nbins]) + (c[nbins] + d[nbins]);
        }
    }
};

// Most profiles of a block in the warp regime, and the shared memory their
// source rows take.
constexpr uint32_t kMaxBlockProfiles = 8;
constexpr SizeType kBlockRowsBytes   = kMaxBlockProfiles * 8 * sizeof(uint32_t);

// Warp-regime variant: one warp per profile (blocks hold a few large profiles),
// lanes over bins, e and v rows.
template <class Src>
__device__ __forceinline__ void
merge_final_to_smem_warp(const float* __restrict__ fold,
                         const Src& src,
                         const FFAFinalScoreArgs& args,
                         uint32_t p0,
                         uint32_t nprof,
                         uint32_t nbins,
                         float* __restrict__ s_e,
                         float* __restrict__ s_v,
                         uint32_t pitch) {
    // The block's profiles resolve their rows in parallel (thread i takes
    // profile i), then each warp reads its profile's rows.
    static_assert(kMaxBlockProfiles * sizeof(typename Src::Rows) <=
                  kBlockRowsBytes);
    __shared__ typename Src::Rows s_rows[kMaxBlockProfiles];
    if (threadIdx.x < nprof) {
        s_rows[threadIdx.x] =
            src.get(tile_order(p0 + threadIdx.x, args), nbins);
    }
    __syncthreads();
    const uint32_t warp_id = threadIdx.x / kWarpSize;
    const uint32_t lane_id = threadIdx.x % kWarpSize;
    const uint32_t nwarps  = blockDim.x / kWarpSize;
    for (uint32_t p = warp_id; p < nprof; p += nwarps) {
        const typename Src::Rows rows = s_rows[p];
        constexpr uint32_t kUnroll    = 4;
        for (uint32_t base = 0; base < nbins; base += kWarpSize * kUnroll) {
            float e[kUnroll];
            float v[kUnroll];
#pragma unroll
            for (uint32_t u = 0; u < kUnroll; ++u) {
                const uint32_t ibin = base + (u * kWarpSize) + lane_id;
                src.eval(fold, rows, min(ibin, nbins - 1), nbins, e[u], v[u]);
            }
#pragma unroll
            for (uint32_t u = 0; u < kUnroll; ++u) {
                const uint32_t ibin = base + (u * kWarpSize) + lane_id;
                if (ibin < nbins) {
                    s_e[(p * pitch) + ibin] = e[u];
                    s_v[(p * pitch) + ibin] = v[u];
                }
            }
        }
    }
}

// Thread-per-profile scoring (kernel_snr_boxcar_thread). Each thread scores
// its own profile from shared-memory (e, v) rows; an odd row pitch keeps the
// lanes of a warp on distinct banks.
constexpr uint32_t kSerialProfiles = 64;

template <class Src, uint32_t NW, bool kDouble = false>
__global__ __launch_bounds__(kSerialProfiles) void kernel_final_score_serial(
    const float* __restrict__ fold_in,
    Src src,
    uint32_t ncoords_cur,
    uint32_t nbins,
    FFAFinalScoreArgs args,
    float eta_floor,
    GateParams gate) {
    extern __shared__ float smem[]; // NOLINT
    __shared__ WidthConsts s_wc;
    const uint32_t pitch = nbins | 1U;
    float* s_x           = smem;

    load_width_consts(args, static_cast<int>(nbins), s_wc);
    __syncthreads();

    const uint32_t p0    = args.profile_begin + (blockIdx.x * kSerialProfiles);
    const uint32_t nprof = min(kSerialProfiles, ncoords_cur - p0);
    const uint32_t warp_id = threadIdx.x / kWarpSize;
    const uint32_t lane_id = threadIdx.x % kWarpSize;
    const uint32_t base    = warp_id * kWarpSize;
    if (base >= nprof) {
        return;
    }
    const uint32_t n        = min(kWarpSize, nprof - base);
    float* s_warp           = s_x + (base * 2 * pitch);
    float* s_v_warp         = s_warp + (kWarpSize * pitch);
    const uint32_t my_coord = (lane_id < n)
                                  ? tile_order(p0 + base + lane_id, args)
                                  : tile_order(p0 + base, args);

    constexpr uint32_t kUnroll = 16;
    typename Src::Rows mine{};
    if (lane_id < n) {
        mine = src.get(my_coord, nbins);
    }
    for (uint32_t q = 0; q < n; q += kUnroll) {
        typename Src::Rows rows[kUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
            rows[u] = Src::bcast(mine, static_cast<int>(min(q + u, n - 1)));
        }
        for (uint32_t ibin = lane_id; ibin < nbins; ibin += kWarpSize) {
            float e[kUnroll];
            float v[kUnroll];
#pragma unroll
            for (uint32_t u = 0; u < kUnroll; ++u) {
                src.eval(fold_in, rows[u], ibin, nbins, e[u], v[u]);
            }
#pragma unroll
            for (uint32_t u = 0; u < kUnroll; ++u) {
                if (q + u < n) {
                    s_warp[((q + u) * pitch) + ibin]   = e[u] * args.fold_scale;
                    s_v_warp[((q + u) * pitch) + ibin] = v[u] * args.fold_scale;
                }
            }
        }
    }
    __syncwarp();
    if (lane_id >= n) {
        return;
    }

    if constexpr (kDouble) {
        score_ev_double_glrt_serial_ffa(
            s_warp + (lane_id * pitch), s_v_warp + (lane_id * pitch), 1.0F,
            static_cast<int>(nbins), s_wc, score_base(my_coord, args), args,
            eta_floor);
    } else if (!gate.on ||
               gate_lane(s_warp + (lane_id * pitch),
                         s_v_warp + (lane_id * pitch), nbins, gate)) {
        score_ev_serial<NW>(s_warp + (lane_id * pitch),
                            s_v_warp + (lane_id * pitch), 1.0F,
                            static_cast<int>(nbins), s_wc,
                            score_base(my_coord, args), args, eta_floor);
    }
}

// Warp-per-profile scoring (kernel_snr_boxcar_warp): a warp scan in chunks of
// 32 bins, prefix sums written in place over s_e and s_v.
template <class Src, uint32_t NW, bool kDouble = false>
__global__ void kernel_final_score_warp(const float* __restrict__ fold_in,
                                        Src src,
                                        uint32_t ncoords_cur,
                                        uint32_t nbins,
                                        FFAFinalScoreArgs args,
                                        float eta_floor,
                                        GateParams gate) {
    extern __shared__ float smem[]; // NOLINT
    __shared__ WidthConsts s_wc;
    const uint32_t nwarps = blockDim.x / kWarpSize;
    float* s_e            = smem;
    float* s_v            = s_e + (nwarps * nbins);

    const uint32_t p0    = args.profile_begin + (blockIdx.x * nwarps);
    const uint32_t nprof = min(nwarps, ncoords_cur - p0);
    merge_final_to_smem_warp(fold_in, src, args, p0, nprof, nbins, s_e, s_v,
                             nbins);
    load_width_consts(args, static_cast<int>(nbins), s_wc);
    __syncthreads();

    const uint32_t warp_id = threadIdx.x / kWarpSize;
    const int lane_id      = static_cast<int>(threadIdx.x % kWarpSize);
    if (warp_id >= nprof) {
        return;
    }
    if constexpr (kDouble) {
        score_ev_double_glrt_warp_ffa(
            s_e + (warp_id * nbins), s_v + (warp_id * nbins), args.fold_scale,
            static_cast<int>(nbins), s_wc,
            score_base(tile_order(p0 + warp_id, args), args), args, lane_id,
            eta_floor);
    } else if (!gate.on ||
               gate_warp(s_e + (warp_id * nbins), s_v + (warp_id * nbins),
                         nbins, lane_id, gate)) {
        score_ev_warp<NW>(s_e + (warp_id * nbins), s_v + (warp_id * nbins),
                          args.fold_scale, static_cast<int>(nbins), s_wc,
                          score_base(tile_order(p0 + warp_id, args), args),
                          args, lane_id, eta_floor);
    }
}

// Merges profiles into rows of device memory, a warp each.
template <class Src>
__global__ void kernel_final_rows(const float* __restrict__ fold_in,
                                  Src src,
                                  uint32_t begin,
                                  uint32_t nprof,
                                  uint32_t nbins,
                                  FFAFinalScoreArgs args,
                                  float* __restrict__ rows) {
    const uint32_t p =
        (blockIdx.x * (blockDim.x / kWarpSize)) + (threadIdx.x / kWarpSize);
    if (p >= nprof) {
        return;
    }
    const typename Src::Rows r = src.get(tile_order(begin + p, args), nbins);
    float* e                   = rows + (static_cast<size_t>(p) * 2 * nbins);
    for (uint32_t i = threadIdx.x % kWarpSize; i < nbins; i += kWarpSize) {
        src.eval(fold_in, r, i, nbins, e[i], e[nbins + i]);
    }
}

// kernel_final_score_warp for merged rows in device memory.
template <bool kDouble>
__global__ void kernel_score_rows(float* __restrict__ rows,
                                  uint32_t begin,
                                  uint32_t nprof,
                                  uint32_t nbins,
                                  FFAFinalScoreArgs args,
                                  float eta_floor,
                                  GateParams gate) {
    __shared__ WidthConsts s_wc;
    load_width_consts(args, static_cast<int>(nbins), s_wc);
    __syncthreads();
    const uint32_t p =
        (blockIdx.x * (blockDim.x / kWarpSize)) + (threadIdx.x / kWarpSize);
    if (p >= nprof) {
        return;
    }
    const auto lane     = static_cast<int>(threadIdx.x % kWarpSize);
    const uint32_t base = score_base(tile_order(begin + p, args), args);
    float* e            = rows + (static_cast<size_t>(p) * 2 * nbins);
    float* v            = e + nbins;
    if constexpr (kDouble) {
        score_ev_double_glrt_warp_ffa(e, v, args.fold_scale,
                                      static_cast<int>(nbins), s_wc, base, args,
                                      lane, eta_floor);
    } else if (!gate.on || gate_warp(e, v, nbins, lane, gate)) {
        score_ev_warp<8>(e, v, args.fold_scale, static_cast<int>(nbins), s_wc,
                         base, args, lane, eta_floor);
    }
}

// Shared memory of a profile, and that of a block next to the width table and
// the source rows: every architecture has 48 KiB. The rows start at a multiple
// of 16 bytes.
constexpr SizeType row_bytes(SizeType nbins) {
    return 2 * nbins * sizeof(float);
}
constexpr SizeType kRowsBudget =
    ((48U * 1024U) - sizeof(WidthConsts) - kBlockRowsBytes) / 16 * 16;

// Blocks of 4 profiles.
constexpr uint32_t kRowsBlock = 4 * kWarpSize;

template <class Src, uint32_t NW, bool kDouble = false>
void launch_final_score_nw(const float* fold_in,
                           const Src& src,
                           SizeType ncoords_cur,
                           SizeType nbins,
                           const FFAFinalScoreArgs& args,
                           float eta_floor,
                           cudaStream_t stream) {
    // Kernels see the end of the profile range as their level size.
    const SizeType end    = std::min<SizeType>(ncoords_cur, args.profile_end);
    const SizeType nrange = end - args.profile_begin;
    const auto ncur       = static_cast<uint32_t>(end);
    const auto nb         = static_cast<uint32_t>(nbins);
    // Same regime choice as score_and_filter_cuda_d.
    constexpr SizeType kThreadRegimeMaxBins     = 64;
    constexpr SizeType kThreadRegimeMinProfiles = 1U << 16U;
    if (nbins <= kThreadRegimeMaxBins &&
        ncoords_cur >= kThreadRegimeMinProfiles) {
        const SizeType smem =
            kSerialProfiles * 2 * (nbins | 1U) * sizeof(float);
        const dim3 grid((nrange + kSerialProfiles - 1) / kSerialProfiles);
        const dim3 block(static_cast<uint32_t>(kSerialProfiles));
        cuda_utils::check_kernel_launch_params(grid, block, smem);
        // Occupancy is bound by shared memory: prefer the largest carveout.
        cuda_utils::prefer_max_shared_carveout(
            kernel_final_score_serial<Src, NW, kDouble>);
        kernel_final_score_serial<Src, NW, kDouble>
            <<<grid, block, smem, stream>>>(
                fold_in, src, ncur, nb, args, eta_floor,
                gate_params(args, 1.0F, nb, eta_floor));
        cuda_utils::check_last_cuda_error(
            "kernel_final_score_serial launch failed");
        return;
    }
    // As many warps (profiles) per block as fit 48 KiB with the static
    // tables.
    const SizeType per_profile = row_bytes(nbins);
    if (!ffa_final_score_time_on_chip(nbins)) {
        ffa_score_through_rows(
            end, nbins, per_profile, args, stream,
            [&](SizeType begin, SizeType count, float* rows) {
                kernel_final_rows<Src>
                    <<<(count + 3) / 4, kRowsBlock, 0, stream>>>(
                        fold_in, src, static_cast<uint32_t>(begin),
                        static_cast<uint32_t>(count), nb, args, rows);
                cuda_utils::check_last_cuda_error(
                    "kernel_final_rows launch failed");
            });
        return;
    }
    const SizeType nwarps =
        std::clamp<SizeType>(kRowsBudget / per_profile, 1, kMaxBlockProfiles);
    const SizeType smem = nwarps * per_profile;
    const dim3 grid((nrange + nwarps - 1) / nwarps);
    const dim3 block(static_cast<uint32_t>(nwarps * kWarpSize));
    cuda_utils::check_kernel_launch_params(grid, block, smem);
    cuda_utils::prefer_max_shared_carveout(
        kernel_final_score_warp<Src, NW, kDouble>);
    kernel_final_score_warp<Src, NW, kDouble><<<grid, block, smem, stream>>>(
        fold_in, src, ncur, nb, args, eta_floor,
        gate_params(args, args.fold_scale, nb, eta_floor));
    cuda_utils::check_last_cuda_error("kernel_final_score_warp launch failed");
}

template <class Src>
void launch_final_score(const float* fold_in,
                        const Src& src,
                        SizeType ncoords_cur,
                        SizeType nbins,
                        const FFAFinalScoreArgs& args,
                        cudaStream_t stream) {
    if (std::min<SizeType>(ncoords_cur, args.profile_end) <=
        args.profile_begin) {
        return;
    }
    error_check::check_less_equal(
        SizeType{args.nwidths}, SizeType{kMaxWidths},
        "ffa_final_score_cuda: too many boxcar widths");
    error_check::check_less_equal(
        final_score_indices(ncoords_cur, args), SizeType{UINT32_MAX},
        "ffa_final_score_cuda: score index exceeds 32 bits");
    constexpr float kEtaFloor = loki::detection::detail::kGlrtDefaultEtaFloor;
    if (args.score_mode == loki::detection::ScoreMode::kDoubleBoxcarGlrt) {
        launch_final_score_nw<Src, 8, true>(fold_in, src, ncoords_cur, nbins,
                                            args, kEtaFloor, stream);
        return;
    }
    // Width buckets: the per-width maxima live in registers, and slots past
    // nwidths are predicated off.
    if (args.nwidths <= 8) {
        launch_final_score_nw<Src, 8>(fold_in, src, ncoords_cur, nbins, args,
                                      kEtaFloor, stream);
    } else if (args.nwidths <= 12) {
        launch_final_score_nw<Src, 12>(fold_in, src, ncoords_cur, nbins, args,
                                       kEtaFloor, stream);
    } else if (args.nwidths <= 16) {
        launch_final_score_nw<Src, 16>(fold_in, src, ncoords_cur, nbins, args,
                                       kEtaFloor, stream);
    } else if (args.nwidths <= 24) {
        launch_final_score_nw<Src, 24>(fold_in, src, ncoords_cur, nbins, args,
                                       kEtaFloor, stream);
    } else {
        launch_final_score_nw<Src, kMaxWidthGroup>(
            fold_in, src, ncoords_cur, nbins, args, kEtaFloor, stream);
    }
}

template <class FinalParents, class Parents>
void dispatch_final_score(const float* fold_in,
                          const FinalParents& final_parents,
                          const Parents& prev_parents,
                          SizeType ncoords_cur,
                          SizeType ncoords_prev,
                          SizeType ncoords_src,
                          int depth,
                          SizeType nbins,
                          const FFAFinalScoreArgs& args,
                          cudaStream_t stream) {
    // Source rows are 32-bit.
    const SizeType nseg_src = depth == 2 ? 4 : 2;
    const SizeType stored   = args.source.first != nullptr
                                  ? SizeType{args.source.per_segment()}
                                  : ncoords_src;
    error_check::check_less_equal(
        nseg_src * stored, SizeType{UINT32_MAX},
        "ffa_final_score_cuda: source rows exceed 32 bits");
    const auto bin_mask =
        static_cast<uint32_t>((nbins & (nbins - 1)) == 0 ? nbins - 1 : 0);
    if (depth == 1) {
        const FinalSource<FinalParents, Parents, 1> src{
            .final_parents = final_parents,
            .prev_parents  = prev_parents,
            .ncoords_prev  = static_cast<uint32_t>(ncoords_prev),
            .ncoords_src   = static_cast<uint32_t>(ncoords_prev),
            .bin_mask      = bin_mask,
            .source        = args.source};
        launch_final_score(fold_in, src, ncoords_cur, nbins, args, stream);
    } else if (depth == 2) {
        const FinalSource<FinalParents, Parents, 2> src{
            .final_parents = final_parents,
            .prev_parents  = prev_parents,
            .ncoords_prev  = static_cast<uint32_t>(ncoords_prev),
            .ncoords_src   = static_cast<uint32_t>(ncoords_src),
            .bin_mask      = bin_mask,
            .source        = args.source};
        launch_final_score(fold_in, src, ncoords_cur, nbins, args, stream);
    } else {
        throw std::invalid_argument("ffa_final_score_cuda: depth must be 1 "
                                    "or 2");
    }
}

} // namespace

bool ffa_final_score_time_on_chip(SizeType nbins) noexcept {
    return row_bytes(nbins) <= kRowsBudget;
}

void ffa_score_rows_cuda(float* rows,
                         SizeType begin,
                         SizeType nprofiles,
                         SizeType nbins,
                         const FFAFinalScoreArgs& args,
                         cudaStream_t stream) {
    constexpr float kEtaFloor = loki::detection::detail::kGlrtDefaultEtaFloor;
    const bool two =
        args.score_mode == loki::detection::ScoreMode::kDoubleBoxcarGlrt;
    const auto nb = static_cast<uint32_t>(nbins);
    const auto kernel =
        two ? kernel_score_rows<true> : kernel_score_rows<false>;
    kernel<<<(nprofiles + 3) / 4, kRowsBlock, 0, stream>>>(
        rows, static_cast<uint32_t>(begin), static_cast<uint32_t>(nprofiles),
        nb, args, kEtaFloor, gate_params(args, args.fold_scale, nb, kEtaFloor));
    cuda_utils::check_last_cuda_error("kernel_score_rows launch failed");
}

void ffa_final_score_cuda(const float* __restrict__ fold_in,
                          coord::FFACoordDPtrs coords_final,
                          coord::FFACoordDPtrs coords_prev,
                          SizeType ncoords_cur,
                          SizeType ncoords_prev,
                          SizeType ncoords_src,
                          int depth,
                          SizeType nbins,
                          const FFAFinalScoreArgs& args,
                          cudaStream_t stream) {
    dispatch_final_score(fold_in, detail::AccelParents{coords_final},
                         detail::AccelParents{coords_prev}, ncoords_cur,
                         ncoords_prev, ncoords_src, depth, nbins, args, stream);
}

void ffa_final_score_cuda(const float* __restrict__ fold_in,
                          const FFAAccelResolveLevel& final_level,
                          const FFAAccelResolveLevel& prev_level,
                          SizeType ncoords_cur,
                          SizeType ncoords_prev,
                          SizeType ncoords_src,
                          int depth,
                          SizeType nbins,
                          const FFAFinalScoreArgs& args,
                          cudaStream_t stream) {
    dispatch_final_score(fold_in, detail::AccelParentsComputed{final_level},
                         detail::AccelParentsComputed{prev_level}, ncoords_cur,
                         ncoords_prev, ncoords_src, depth, nbins, args, stream);
}

void ffa_freq_final_score_cuda(const float* __restrict__ fold_in,
                               coord::FFACoordFreqDPtrs coords_final,
                               coord::FFACoordFreqDPtrs coords_prev,
                               SizeType ncoords_cur,
                               SizeType ncoords_prev,
                               SizeType ncoords_src,
                               int depth,
                               SizeType nbins,
                               const FFAFinalScoreArgs& args,
                               cudaStream_t stream) {
    dispatch_final_score(fold_in, detail::FreqParents{coords_final},
                         detail::FreqParents{coords_prev}, ncoords_cur,
                         ncoords_prev, ncoords_src, depth, nbins, args, stream);
}

} // namespace loki::core

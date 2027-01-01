#pragma once

/**
 * @file ffa_parent_bound_cuda.cuh
 * @brief Skips final FFA profiles whose two parents rule out a score at the
 * threshold, before they are merged.
 *
 * A final profile is the sum of two profiles of the level below, each at its
 * own shift. For a constant kappa, the largest circular arc sum of
 * e - mean(e) - kappa over all shifts of a parent bounds its part of every
 * window of the sum, so one float per parent decides: a final profile whose
 * two floats add up to less than zero has no window at the threshold. Three
 * kappas cover the widths; the spread of the variances and the rounding of
 * the scorer are part of the float. In the Fourier domain shifts are
 * fractional: the arcs are taken on a grid of 1/2 or 1/4 bin, and the
 * spectrum bounds the excess in between. The scores of the profiles that
 * remain do not change.
 */

#include <cstdint>

#include <cuda_runtime.h>

#include "loki/common/types.hpp"

#include "lib/cuda/coord_cuda.cuh"
#include "lib/cuda/ffa_level_window.cuh"
#include "lib/cuda/ffa_score_cuda.cuh"
#include "lib/cuda/taylor_ffa_cuda.cuh"

namespace loki::core {

/// The final level and its source, as in ffa_final_score_cuda.
struct FFAParentLevels {
    const void* fold_in;                     ///< source level
    bool fourier;                            ///< complex half spectra
    const FFAAccelResolveLevel* final_level; ///< or null: coords_final
    coord::FFACoordDPtrs coords_final;
    const FFAAccelResolveLevel* prev_level; ///< or null: coords_prev
    coord::FFACoordDPtrs coords_prev;
    uint32_t ncoords_cur;  ///< final profiles to score
    uint32_t ncoords_prev; ///< parents per segment (of `prev`)
    uint32_t ncoords_src;  ///< source rows per segment (of args.source)
    uint32_t nbins;
    FFALevelWindow prev; ///< columns that the parents are taken from
};

/// Final profiles left by the bound, listed in pieces.
class FFAParentBound {
public:
    /// @p scratch: device memory that nothing else uses until the final level
    /// is scored (the free fold buffer).
    FFAParentBound(const FFAParentLevels& levels,
                   const FFAFinalScoreArgs& args,
                   void* scratch,
                   SizeType scratch_bytes,
                   cudaStream_t stream);
    /// False if the bound does not apply or would leave too many profiles.
    [[nodiscard]] bool active() const noexcept { return m_active; }
    /// Positions of the traversal, some without a profile, and how many of
    /// them make a piece.
    [[nodiscard]] uint32_t positions() const noexcept { return m_positions; }
    [[nodiscard]] uint32_t piece() const noexcept { return m_piece; }
    /// Lists the profiles at positions [begin, begin + piece()) that remain;
    /// waits for the count.
    [[nodiscard]] uint32_t select(uint32_t begin);
    [[nodiscard]] const uint32_t* list() const noexcept { return m_list; }

private:
    void compute(const uint32_t* parents, uint32_t nparents, float* bound);

    FFAParentLevels m_levels;
    FFAFinalScoreArgs m_args;
    cudaStream_t m_stream;
    bool m_active{false};
    uint32_t m_grid{1};
    uint32_t m_piece{0};
    uint32_t m_positions{0};
    void* m_consts{nullptr};
    uint32_t m_parts{0};
    float* m_totals{nullptr};
    float* m_rows{nullptr};
    float* m_bound{nullptr};
    uint32_t* m_list{nullptr};
    uint32_t* m_count{nullptr};
};

} // namespace loki::core

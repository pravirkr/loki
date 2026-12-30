#pragma once

/**
 * @file lane_scorer.hpp
 * @brief The boxcar GLRT of the CPU searches on up to 16 profiles in lane
 * layout: the scores of BoxcarScorer3D bit for bit, in less time. Internal.
 */

#include <algorithm>
#include <array>
#include <span>
#include <utility>

#include "loki/common/types.hpp"

#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/cpu/lane_simd.hpp"
#include "lib/cpu/score_gate.hpp"
#include "lib/cpu/screened_bank.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/glrt_constants.hpp"

namespace loki::detection::detail {

/// One per thread. ScoreMode::kBoxcarGlrt only. @p plain is a BoxcarScorer3D
/// of the same widths, for groups the screened bank cannot take.
class LaneScorer {
public:
    LaneScorer(SizeType nbins,
               std::span<const SizeType> widths,
               float eta = kGlrtDefaultEtaFloor)
        : m_nbins(nbins),
          m_wmax(widths.empty() ? 1 : std::ranges::max(widths)),
          m_eta(eta),
          m_bank(nbins, widths, eta),
          m_e(nbins * kLaneGroup),
          m_v(nbins * kLaneGroup) {}

    /// Calls emit(lane, width index, S/N) for every score at or above
    /// @p thresh, in (lane, width) order. With @p gate a Kadane scan first
    /// rejects profiles that cannot reach the threshold; same result.
    template <typename Emit>
    void hits(const float* e,
              const float* v,
              SizeType nvalid,
              float thresh,
              bool gate,
              BoxcarScorer3D& plain,
              Emit&& emit) {
        // Below 1 the bounds have no meaning, and nearly all profiles pass.
        if (kScreenedBankExact && thresh >= 1.0F) {
            LanePrep prep;
            if (gate) {
                prep.valid =
                    gate_pass(e, v, m_nbins, m_wmax, prep, thresh, m_eta);
                if (prep.valid == 0U) {
                    return;
                }
            } else {
                lane_prep(e, v, m_nbins, prep);
            }
            if (m_bank.lanes_hits(e, v, prep, nvalid, thresh, emit)) {
                return;
            }
        }
        plain.score_lanes(e, v, nvalid,
                          [&](SizeType lane, SizeType iw, float snr) {
                              if (snr >= thresh) {
                                  emit(lane, iw, snr);
                              }
                          });
    }

    /// hits() of nvalid <= 16 folds [nvalid][e, v][nbins].
    template <typename Emit>
    void hits_folds(const float* folds,
                    SizeType nvalid,
                    float thresh,
                    bool gate,
                    BoxcarScorer3D& plain,
                    Emit&& emit) {
        rows_to_lanes(folds, m_nbins, nvalid, m_e.data(), m_v.data());
        hits(m_e.data(), m_v.data(), nvalid, thresh, gate, plain,
             std::forward<Emit>(emit));
    }

    /// Largest score of each of the first @p nvalid lanes.
    void maxima(const float* e,
                const float* v,
                SizeType nvalid,
                BoxcarScorer3D& plain,
                float* out) {
        if (kScreenedBankExact && m_nbins >= kMinBinsForMaxima) {
            alignas(64) std::array<float, kLaneGroup> snr;
            LanePrep prep;
            lane_prep(e, v, m_nbins, prep);
            if (m_bank.lanes_max(e, v, prep, snr.data())) {
                std::copy_n(snr.begin(), nvalid, out);
                return;
            }
        }
        plain.score_lanes_max(e, v, nvalid, out);
    }

private:
    /// With fewer bins nearly every width has a window that can still win.
    static constexpr SizeType kMinBinsForMaxima = 64;

    SizeType m_nbins;
    SizeType m_wmax;
    float m_eta;
    ScreenedBank m_bank;
    utils::UninitVector<float> m_e;
    utils::UninitVector<float> m_v;
};

} // namespace loki::detection::detail

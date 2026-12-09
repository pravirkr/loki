#pragma once

/**
 * @file injection_truth.hpp
 * @brief Truth ephemeris and per-level tracking record for EP injection
 * recovery. Host/public (GPU-free).
 */

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "loki/common/types.hpp"

namespace loki::algorithms {

/// Truth ephemeris of an injected pulse, used to track the surviving leaf
/// nearest the truth across EP pruning levels (CPU and CUDA).
struct InjectionTruth {
    /// Rest/reference frequency (Hz), equal to 1 / period.
    double freq{0.0};
    /// Reference epoch of the ephemeris (s), on the series clock (sample i at
    /// i * dt).
    double t_ref{0.0};
    /// Nominal signal-only folded S/N injected into the series.
    double snr{0.0};
    /// Injected pulse duty cycle (FWTM, 0 < ducy < 1).
    double ducy{0.1};

    /// Taylor kinematic derivatives at t_ref (m/s^k), used when !circular.
    double vel{0.0};
    double acc{0.0};
    double jerk{0.0};
    double snap{0.0};
    double crackle{0.0};

    /// Circular orbit parameters, used when circular == true.
    bool circular{false};
    double p_orb{0.0}; ///< Orbital period (s).
    double x_orb{0.0}; ///< Projected semi-major axis (lt-s).
    double psi{0.0};   ///< Orbital phase at t_ref (rad).

    /// Normalized cell-width tolerance for counting a leaf as matching the
    /// truth (0.5 = inside the leaf's own cell; 1.5 includes immediate
    /// neighbours).
    double cell_tol{1.5};

    /// Projected semi-major axis (lt-s) from orbital parameters, matching
    /// simulation::CircularModulator.
    [[nodiscard]] static double circular_x_orb(double p_orb_s,
                                               double m_c,
                                               double m_p   = 1.4,
                                               double sin_i = 1.0) {
        const double total = m_p + m_c;
        if (!(p_orb_s > 0.0) || !(total > 0.0)) {
            throw std::invalid_argument(
                "InjectionTruth::circular_x_orb: p_orb and total mass must be "
                "positive");
        }
        const double semi_major =
            0.005 * std::pow(total * p_orb_s * p_orb_s, 1.0 / 3.0);
        return semi_major * (m_c / total) * sin_i;
    }

    /// Evaluates gauge-transformed physical truth parameters at epoch @p t_mid
    /// in leaf row order (highest kinematic derivative first down to accel,
    /// then observed frequency). Writes @p n_params values into @p out
    /// (1 <= n_params <= 5).
    void eval_at(double t_mid, SizeType n_params, double* out) const {
        constexpr double kCval = 299792458.0;
        if (n_params < 1 || n_params > 5) {
            throw std::invalid_argument(
                "InjectionTruth::eval_at: n_params must be in [1, 5]");
        }
        const double dt = t_mid - t_ref;
        double vel_t    = 0.0;
        double acc_t    = 0.0;
        double jerk_t   = 0.0;
        double snap_t   = 0.0;
        double crack_t  = 0.0;
        if (circular) {
            if (!(p_orb > 0.0)) {
                throw std::invalid_argument(
                    "InjectionTruth::eval_at: circular p_orb must be positive");
            }
            const double omega = (2.0 * std::numbers::pi) / p_orb;
            const double ph    = psi + (omega * dt);
            const double s_ph  = std::sin(ph);
            const double c_ph  = std::cos(ph);
            const double cx    = kCval * x_orb;
            const double w2    = omega * omega;
            const double w3    = w2 * omega;
            const double w4    = w2 * w2;
            const double w5    = w4 * omega;
            vel_t              = cx * omega * c_ph;
            acc_t              = -cx * w2 * s_ph;
            jerk_t             = -cx * w3 * c_ph;
            snap_t             = cx * w4 * s_ph;
            crack_t            = cx * w5 * c_ph;
        } else {
            vel_t =
                vel + (dt * (acc + (dt * ((0.5 * jerk) +
                                          (dt * ((snap / 6.0) +
                                                 (dt * (crackle / 24.0))))))));
            acc_t =
                acc +
                (dt * (jerk + (dt * ((0.5 * snap) + (dt * (crackle / 6.0))))));
            jerk_t  = jerk + (dt * (snap + (dt * (0.5 * crackle))));
            snap_t  = snap + (dt * crackle);
            crack_t = crackle;
        }
        const double scale = 1.0 - (vel_t / kCval);
        if (!(scale > 0.0)) {
            throw std::runtime_error(
                "InjectionTruth::eval_at: non-positive Doppler gauge scale");
        }
        const double f_t = scale * freq;
        const double inv = 1.0 / scale;
        switch (n_params) {
        case 1:
            out[0] = f_t;
            break;
        case 2:
            out[0] = acc_t * inv;
            out[1] = f_t;
            break;
        case 3:
            out[0] = jerk_t * inv;
            out[1] = acc_t * inv;
            out[2] = f_t;
            break;
        case 4:
            out[0] = snap_t * inv;
            out[1] = jerk_t * inv;
            out[2] = acc_t * inv;
            out[3] = f_t;
            break;
        case 5:
            out[0] = crack_t * inv;
            out[1] = snap_t * inv;
            out[2] = jerk_t * inv;
            out[3] = acc_t * inv;
            out[4] = f_t;
            break;
        default:
            break;
        }
    }
};

/// Per-level truth-tracking record inside one EP pruning run.
/// Fields are ordered by alignment (8-byte then 4-byte) for zero padding in
/// HDF5 compound datasets.
struct InjectionLevelTrace {
    SizeType level{0};     ///< Pruning level (0 = seed, M-1 = final).
    SizeType seg_idx{0};   ///< Segment added at this level.
    SizeType n_in_box{0};  ///< Surviving leaves with dist <= cell_tol.
    double t_mid{0.0};     ///< Epoch of the merged span at this level (s).
    float threshold{0.0F}; ///< Pruning threshold applied at this level.
    float dist_min{0.0F};  ///< Minimum normalized box distance (cell widths).
    float nearest_score{0.0F}; ///< Score of the leaf achieving dist_min.
    float in_box_score{
        0.0F}; ///< Best score among leaves with dist <= cell_tol.
};
static_assert(sizeof(InjectionLevelTrace) == 48);

} // namespace loki::algorithms

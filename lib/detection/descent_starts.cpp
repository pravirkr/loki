#include "lib/detection/descent_starts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detail/utils.hpp"
#include "lib/detection/descent_samples.hpp"

namespace loki::detection::detail {

namespace {

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double log_normal_cdf(double x) {
    if (x >= -25.0) {
        return std::log(normal_cdf(x));
    }
    const double u = -x / std::numbers::sqrt2;
    return (-u * u) - (0.5 * std::log(4.0 * std::numbers::pi)) - std::log(u) +
           std::log1p(-0.5 / (u * u));
}

double log_add_exp(double a, double b) {
    const double hi = std::max(a, b);
    return hi + std::log1p(std::exp(-std::abs(a - b)));
}

/// Log likelihood-ratio transfer from the 1D scalar projection recursion to
/// the maximum of @p k_eff templates at signal drift @p d and threshold @p m.
double log_m_transfer(double d, double m, double k_eff) {
    const double l2 = (d * m) - (0.5 * d * d) - std::log(k_eff);
    if (k_eff <= 1.0 + 1e-12) {
        return l2;
    }
    const double l1 = std::log(1.0 - (1.0 / k_eff)) + log_normal_cdf(m - d) -
                      log_normal_cdf(m);
    return log_add_exp(l1, l2);
}

/// Infers the effective independent template count K >= 1 whose expected
/// maximum with one signal template N(d0, 1) matches @p mu0.
double infer_effective_templates(double mu0, double d0) {
    double lo = 0.0;
    double hi = std::log(1e6);
    for (int iter = 0; iter < 22; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double km1 = std::expm1(mid);
        double v         = d0;
        for (int j = 0; j < 90; ++j) {
            const double x = -5.0 + ((static_cast<double>(j) + 0.5) / 6.0);
            const double log_phi_x = x >= 0.0 ? std::log1p(-normal_cdf(-x))
                                              : std::log(normal_cdf(x));
            v -= normal_cdf(x - d0) * std::expm1(km1 * log_phi_x) / 6.0;
        }
        (v < mu0 ? lo : hi) = mid;
    }
    return std::exp(lo);
}

/// Backward recursion of the one-template model: the log likelihood-ratio bound
/// of every stage, for the branching factors @p branching and the cumulative
/// signal drifts @p d. A last stage that costs nothing (@p w_terminal 0) has
/// no bound and is left out.
std::vector<double> solve_scalar_backward(std::span<const float> branching,
                                          std::span<const double> d,
                                          double w_terminal) {
    constexpr int kBins = 160;
    constexpr int kQuad = 40;
    const SizeType m    = branching.size();
    std::vector<double> b(m, 0.0);
    std::vector<double> p_dist(kBins + 1, 0.0);
    std::vector<double> q_dist(kBins + 1, 0.0);
    std::vector<double> j_mom(kBins + 1, 0.0);
    std::vector<double> grid_exp(kBins + 1, 0.0);
    const double dx = 10.0 / static_cast<double>(kBins);
    for (int j = 0; j <= kBins; ++j) {
        grid_exp[j] = std::exp(dx * static_cast<double>(j));
    }
    std::array<double, kQuad> r_pts{};
    std::array<double, kQuad> t_pts{};
    std::array<double, kQuad> weight{};
    double w_sum = 0.0;
    for (int i = 0; i < kQuad; ++i) {
        r_pts[i]  = (14.0 * (static_cast<double>(i) + 0.5) /
                     static_cast<double>(kQuad)) -
                    7.0;
        weight[i] = std::exp(-0.5 * r_pts[i] * r_pts[i]);
        w_sum += weight[i];
    }
    for (double& w : weight) {
        w /= w_sum;
    }

    double log_a_cumul       = 0.0;
    const auto log_branching = [&](SizeType s) {
        return std::log(std::max(static_cast<double>(branching[s]), 1e-12));
    };
    for (SizeType s = 0; s < m; ++s) {
        log_a_cumul += log_branching(s);
    }
    p_dist[0]     = 1.0;
    SizeType last = m - 1;
    if (w_terminal > 0.0) {
        b[last] = log_a_cumul + std::log(w_terminal);
    } else {
        b.pop_back();
        --last;
        b[last] = log_a_cumul;
        log_a_cumul -= log_branching(last + 1);
    }
    for (SizeType s = last; s-- > 0;) {
        const double dt  = std::max(0.0, (d[s + 1] * d[s + 1]) - (d[s] * d[s]));
        const double sig = std::sqrt(dt);
        double t_max     = std::numeric_limits<double>::lowest();
        for (int i = 0; i < kQuad; ++i) {
            t_pts[i] = sig * r_pts[i];
            t_max    = std::max(t_max, t_pts[i]);
        }
        double sw = 0.0;
        for (int i = 0; i < kQuad; ++i) {
            sw += std::exp(t_pts[i] - t_max) * weight[i];
        }
        const double shift = t_max + std::log(sw);

        double mass = 0.0;
        double mom  = 0.0;
        for (int j = 0; j <= kBins; ++j) {
            mass += p_dist[j];
            mom += p_dist[j] * grid_exp[j];
            q_dist[j] = mass;
            j_mom[j]  = mom;
        }
        const double a = std::exp(std::min(log_a_cumul - b[s + 1], 500.0));
        double y       = std::log(a + mom);
        for (int it = 0; it < 32; ++it) {
            double u_sum = 0.0;
            double v_sum = 0.0;
            for (int i = 0; i < kQuad; ++i) {
                // Clamped before the cast: a cell far off the grid does not
                // fit an int.
                const int j = static_cast<int>(
                    std::clamp(std::floor((y - t_pts[i] + shift) / dx), -1.0,
                               static_cast<double>(kBins)));
                if (j >= 0) {
                    u_sum += weight[i] * q_dist[j];
                    v_sum += weight[i] * j_mom[j] * std::exp(t_pts[i] - shift);
                }
            }
            if (u_sum <= 1e-300) {
                break;
            }
            const double z = std::log((a + v_sum) / u_sum);
            if (std::abs(y - z) < 1e-10) {
                y = z;
                break;
            }
            y = z;
        }
        b[s] = b[s + 1] + y;
        std::ranges::fill(q_dist, 0.0);
        const double expm1_dx = std::expm1(dx);
        for (int i = 0; i < kQuad; ++i) {
            const double u    = (t_pts[i] - shift - y) / dx;
            const double cell = std::floor(u);
            // Past either bound all the mass is on the edge, whatever k is.
            const int k = static_cast<int>(
                std::clamp(cell, -static_cast<double>(kBins + 1),
                           static_cast<double>(kBins)));
            const double f   = std::expm1((u - cell) * dx) / expm1_dx;
            const double c   = weight[i] * (1.0 - f);
            const double e   = weight[i] * f;
            const int start  = std::clamp(-k, 0, kBins + 1);
            const int finish = std::clamp(kBins - k, 0, kBins + 1);
            // Mass moved beyond either end of the grid stays on the edge.
            if (start > 0) {
                double head = 0.0;
                for (int j = 0; j < start; ++j) {
                    head += p_dist[j];
                }
                q_dist[0] += weight[i] * head;
            }
            for (int j = start; j < finish; ++j) {
                q_dist[j + k] += p_dist[j] * c;
                q_dist[j + k + 1] += p_dist[j] * e;
            }
            if (finish <= kBins) {
                double tail = 0.0;
                for (int j = finish; j <= kBins; ++j) {
                    tail += p_dist[j];
                }
                q_dist[kBins] += weight[i] * tail;
            }
        }
        p_dist.swap(q_dist);
        log_a_cumul -= log_branching(s + 1);
    }
    return b;
}

} // namespace

std::vector<float> flat_start(const SignalSample& signal, double target) {
    const auto& mean       = signal.mean();
    const auto& sd         = signal.sd();
    const SizeType nstages = mean.size();
    const SizeType ntrials = std::min<SizeType>(signal.size(), 4096);
    std::vector<float> g(nstages);
    double lo = -2.0; // Pd(lo) < target < Pd(hi)
    double hi = 8.0;
    for (int i = 0; i < 24; ++i) {
        const double z = 0.5 * (lo + hi);
        for (SizeType s = 0; s < nstages; ++s) {
            g[s] = mean[s] - (static_cast<float>(z) * sd[s]);
        }
        (signal.pd(g, ntrials) < target ? lo : hi) = z;
    }
    for (SizeType s = 0; s < nstages; ++s) {
        g[s] = mean[s] - (static_cast<float>(hi) * sd[s]);
    }
    return g;
}

std::vector<float> smooth_start(const SignalSample& signal) {
    const auto& mean                  = signal.mean();
    const auto& sd                    = signal.sd();
    constexpr std::array<float, 4> kX = {0.0F, 0.04F, 0.16F, 1.0F};
    constexpr std::array<float, 4> kZ = {2.0F, 0.0F, -0.1F, 1.7F};
    const SizeType nstages            = mean.size();
    std::vector<float> g(nstages);
    for (SizeType s = 0; s < nstages; ++s) {
        const float x = nstages > 1 ? static_cast<float>(s) /
                                          static_cast<float>(nstages - 1)
                                    : 0.0F;
        SizeType k    = 1;
        while (k + 1 < kX.size() && x > kX[k]) {
            ++k;
        }
        const float t = (x - kX[k - 1]) / (kX[k] - kX[k - 1]);
        const float z = kZ[k - 1] + (t * (kZ[k] - kZ[k - 1]));
        g[s]          = mean[s] - (z * sd[s]);
    }
    return g;
}

std::vector<float> analytical_start(const SignalSample& signal,
                                    std::span<const float> branching,
                                    double target,
                                    double w_terminal) {
    const auto& mean = signal.mean();
    const auto& sd   = signal.sd();
    const SizeType m = mean.size();
    if (m < 2 || signal.size() < 2) {
        return {};
    }
    const double mu_last = std::max(static_cast<double>(mean[m - 1]), 1e-6);
    std::vector<double> d(m);
    for (SizeType s = 0; s < m; ++s) {
        d[s] = mu_last * std::sqrt(static_cast<double>(s + 2) /
                                   static_cast<double>(m + 1));
    }
    const std::vector<double> b =
        solve_scalar_backward(branching, d, w_terminal);
    // Per pilot trial, the constant at which it just survives every stage.
    const double k_eff =
        infer_effective_templates(static_cast<double>(mean[0]), d[0]);
    const SizeType pilot = std::min<SizeType>(256, signal.size());
    std::vector<double> a(pilot, std::numeric_limits<double>::lowest());
    constexpr int kGrid = 80;
    std::array<double, kGrid + 1> tab{};
    for (SizeType s = 0; s < b.size(); ++s) {
        const double x_lo =
            mean[s] > 16.0F
                ? std::max(0.0, static_cast<double>(mean[s]) -
                                    (6.0 * static_cast<double>(sd[s])))
                : 0.0;
        const double x_hi =
            std::max(16.0, static_cast<double>(mean[s]) +
                               (6.0 * static_cast<double>(sd[s])));
        const double span     = std::max(x_hi - x_lo, 1.0);
        const double step     = span / static_cast<double>(kGrid);
        const double inv_step = static_cast<double>(kGrid) / span;
        for (int j = 0; j <= kGrid; ++j) {
            tab[j] = b[s] - log_m_transfer(d[s], x_lo + (j * step), k_eff);
        }
        const double hi_clamp = static_cast<double>(kGrid) - 1e-4;
        for (SizeType i = 0; i < pilot; ++i) {
            const double u = std::clamp(
                (static_cast<double>(signal.score(i, s)) - x_lo) * inv_step,
                0.0, hi_clamp);
            const auto j = static_cast<int>(u);
            const double v =
                tab[j] + ((u - static_cast<double>(j)) * (tab[j + 1] - tab[j]));
            a[i] = std::max(a[i], v);
        }
    }
    const SizeType k_idx = std::min<SizeType>(
        static_cast<SizeType>(target * static_cast<double>(pilot)), pilot - 1);
    std::ranges::nth_element(a, a.begin() + static_cast<std::ptrdiff_t>(k_idx));
    const double ell = a[k_idx];
    if (!utils::is_finite(ell)) {
        return {};
    }
    std::vector<float> g(m, 0.0F);
    for (SizeType s = 0; s < m; ++s) {
        if (s >= b.size()) {
            g[s] = mean[s] - (4.0F * sd[s]);
            continue;
        }
        double lo = 0.0;
        double hi = std::max(20.0, static_cast<double>(mean[s]) +
                                       (8.0 * static_cast<double>(sd[s])));
        const double rhs = b[s] - ell;
        while (log_m_transfer(d[s], hi, k_eff) < rhs && hi < 1e4) {
            hi *= 2.0;
        }
        for (int it = 0; it < 32; ++it) {
            const double mid = 0.5 * (lo + hi);
            (log_m_transfer(d[s], mid, k_eff) > rhs ? hi : lo) = mid;
        }
        const double floor_z =
            static_cast<double>(mean[s]) - (2.5 * static_cast<double>(sd[s]));
        g[s] = static_cast<float>(std::max(hi, floor_z));
    }
    signal.pin_sd(g, target);
    return std::ranges::all_of(g, [](float v) { return utils::is_finite(v); })
               ? g
               : std::vector<float>{};
}

} // namespace loki::detection::detail

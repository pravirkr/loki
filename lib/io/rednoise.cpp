#include "lib/io/rednoise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "loki/common/types.hpp"

#include "lib/detail/utils.hpp"
#include "lib/io/lowpass_scan.hpp"
#include "lib/io/preprocess_robust.hpp"

namespace loki::io::detail {

namespace {

/// Median of v (mean of the two middle values for even sizes). Reorders v.
double median_d(std::vector<double>& v) {
    const SizeType n = v.size();
    const SizeType h = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h),
                     v.end());
    const double hi = v[h];
    if (n % 2 == 1) {
        return hi;
    }
    const double lo = *std::max_element(
        v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h));
    return 0.5 * (lo + hi);
}

constexpr double kAlphaLo = 0.5;
constexpr double kAlphaHi = 4.6;

std::vector<double> geomspace(double a, double b, SizeType n) {
    std::vector<double> v(n);
    const double la = std::log(a);
    const double lb = std::log(b);
    for (SizeType i = 0; i < n; ++i) {
        v[i] = std::exp(la + ((lb - la) * static_cast<double>(i) /
                              static_cast<double>(n - 1)));
    }
    v.front() = a;
    v.back()  = b;
    return v;
}

std::vector<double> linspace(double a, double b, SizeType n) {
    std::vector<double> v(n);
    for (SizeType i = 0; i < n; ++i) {
        v[i] =
            a + ((b - a) * static_cast<double>(i) / static_cast<double>(n - 1));
    }
    v.back() = b;
    return v;
}

/// Continuous kernel of block mean + [1, -2, 1] / sqrt(6) on a log grid.
struct Kernel {
    std::vector<double> xm;
    std::vector<double> wdx; // normalised kernel times dx

    Kernel() {
        const auto xg = geomspace(1e-4, 50.0, 3000);
        xm.resize(xg.size() - 1);
        wdx.resize(xg.size() - 1);
        double norm = 0.0;
        for (SizeType i = 0; i + 1 < xg.size(); ++i) {
            xm[i]           = std::sqrt(xg[i] * xg[i + 1]);
            const double s  = std::sin(std::numbers::pi * xm[i]);
            const double s3 = s * s * s;
            const double px = std::numbers::pi * xm[i];
            wdx[i] = (16.0 / 6.0) * s3 * s3 / (px * px) * (xg[i + 1] - xg[i]);
            norm += wdx[i];
        }
        for (auto& w : wdx) {
            w /= norm;
        }
    }
};

const Kernel& kernel() {
    static const Kernel k;
    return k;
}

/// Minimum of fun over [lo, hi]: a grid of @p num points, then golden
/// section between the neighbours of the best grid point. Returns
/// (value, argument).
template <typename F>
std::pair<double, double> bounded(F&& fun, double lo, double hi, SizeType num) {
    const auto grid = linspace(lo, hi, num);
    SizeType best   = 0;
    std::vector<double> vals(num);
    for (SizeType i = 0; i < num; ++i) {
        vals[i] = fun(grid[i]);
        if (vals[i] < vals[best]) {
            best = i;
        }
    }
    double l         = grid[best > 0 ? best - 1 : 0];
    double r         = grid[std::min(num - 1, best + 1)];
    const double tau = (std::sqrt(5.0) - 1.0) / 2.0;
    double u         = r - (tau * (r - l));
    double v         = l + (tau * (r - l));
    double a         = fun(u);
    double b         = fun(v);
    for (int it = 0; it < 34; ++it) {
        if (a < b) {
            r = v;
            v = u;
            b = a;
            u = r - (tau * (r - l));
            a = fun(u);
        } else {
            l = u;
            u = v;
            a = b;
            v = l + (tau * (r - l));
            b = fun(v);
        }
    }
    std::pair<double, double> out{a, u};
    if (std::pair{b, v} < out) {
        out = {b, v};
    }
    if (std::pair{vals[best], grid[best]} < out) {
        out = {vals[best], grid[best]};
    }
    return out;
}

/// Profiled log-knee at fixed alpha: (cost, log f_knee).
std::pair<double, double>
profile(const OctaveStats& o, double dt, double alpha) {
    const SizeType m = o.scale.size();
    std::vector<double> w(m);
    std::vector<double> base(m);
    std::vector<double> obs(m);
    const double lc = std::log(power_law_kernel(alpha));
    for (SizeType j = 0; j < m; ++j) {
        w[j]    = 1.0 / std::sqrt((8.0 / o.count[j]) + (0.05 * 0.05));
        base[j] = lc + (alpha * std::log(o.scale[j] * dt));
        obs[j]  = std::log(std::max(o.var[j], 0.1));
    }
    auto fun = [&](double k) {
        double c = 0.0;
        for (SizeType j = 0; j < m; ++j) {
            const double t = base[j] + (alpha * k);
            // logaddexp(0, t)
            const double la = t > 0.0 ? t + std::log1p(std::exp(-t))
                                      : std::log1p(std::exp(t));
            const double e  = (la - obs[j]) * w[j];
            c += std::sqrt(1.0 + (0.25 * e * e)) - 1.0;
        }
        return c;
    };
    return bounded(fun, std::log(0.001), std::log(0.2 / dt), 49);
}

// ---- low-pass design: fit of 12 poles and zeros (see design_lowpass) ----

constexpr SizeType kNp = 21;

struct FitGrid {
    std::vector<double> x;
    std::vector<double> y;
};

FitGrid
fit_grid(std::span<const double> f, double k, double a, double h, double D) {
    FitGrid g;
    g.x.resize(f.size());
    g.y.resize(f.size());
    for (SizeType i = 0; i < f.size(); ++i) {
        const double s =
            std::sin(std::numbers::pi * f[i] / D) * D / (std::numbers::pi * h);
        g.x[i] = s * s;
        g.y[i] = (-0.5 * std::log1p(std::pow(k / f[i], a))) -
                 std::log1p(std::pow(h / f[i], 4.0)) +
                 std::log1p(1.0 / (g.x[i] * g.x[i]));
    }
    return g;
}

/// Residuals (and the Jacobian when @p jac is non-null, row-major m x kNp).
void fit_eval(const std::array<double, kNp>& p,
              const FitGrid& g,
              std::vector<double>& r,
              std::vector<double>* jac) {
    const SizeType m = g.x.size();
    r.resize(m);
    if (jac != nullptr) {
        jac->resize(m * kNp);
    }
    std::array<double, 16> ep{};
    for (SizeType j = 0; j < 16; ++j) {
        ep[j] = std::exp(p[j]);
    }
    const std::array<double, 2> eq{std::exp(-p[16]), std::exp(-p[17])};
    for (SizeType i = 0; i < m; ++i) {
        const double x = g.x[i];
        double acc     = p[20] - g.y[i];
        for (SizeType j = 0; j < 16; ++j) {
            const double v   = ep[j] + x;
            const double sgn = j < 8 ? 1.0 : -1.0;
            acc += sgn * std::log(v);
            if (jac != nullptr) {
                (*jac)[(i * kNp) + j] = sgn * ep[j] / v;
            }
        }
        for (SizeType s = 0; s < 2; ++s) {
            const double q   = x * eq[s];
            const double c   = p[18 + s];
            const double u   = 1.0 + (q * ((2.0 * c) + q));
            const double sgn = s == 0 ? 1.0 : -1.0;
            acc += sgn * std::log(u);
            if (jac != nullptr) {
                (*jac)[(i * kNp) + 16 + s] = -sgn * 2.0 * q * (q + c) / u;
                (*jac)[(i * kNp) + 18 + s] = sgn * 2.0 * q / u;
            }
        }
        if (jac != nullptr) {
            (*jac)[(i * kNp) + 20] = 1.0;
        }
        r[i] = acc;
    }
}

/// Solves A x = b (n x n, row-major) by Gaussian elimination with partial
/// pivoting. False if singular.
bool solve_dense(std::vector<double> A, std::vector<double>& b, SizeType n) {
    for (SizeType c = 0; c < n; ++c) {
        SizeType piv = c;
        for (SizeType r = c + 1; r < n; ++r) {
            if (std::abs(A[(r * n) + c]) > std::abs(A[(piv * n) + c])) {
                piv = r;
            }
        }
        if (A[(piv * n) + c] == 0.0) {
            return false;
        }
        if (piv != c) {
            for (SizeType k = 0; k < n; ++k) {
                std::swap(A[(c * n) + k], A[(piv * n) + k]);
            }
            std::swap(b[c], b[piv]);
        }
        for (SizeType r = c + 1; r < n; ++r) {
            const double f = A[(r * n) + c] / A[(c * n) + c];
            for (SizeType k = c; k < n; ++k) {
                A[(r * n) + k] -= f * A[(c * n) + k];
            }
            b[r] -= f * b[c];
        }
    }
    for (SizeType c = n; c-- > 0;) {
        double s = b[c];
        for (SizeType k = c + 1; k < n; ++k) {
            s -= A[(c * n) + k] * b[k];
        }
        b[c] = s / A[(c * n) + c];
    }
    return true;
}

/// Damped Gauss-Newton (Levenberg-Marquardt) fit of the 21 parameters;
/// returns the largest |expm1(residual)| on a dense grid.
double fit_poles_zeros(
    double k, double a, double h, double D, std::array<double, kNp>& p) {
    const auto f1 = geomspace(h, D / 2.0, 192);
    const auto f2 = geomspace(h, 2.0 * h, 16);
    const auto f3 = linspace(0.35 * D, 0.5 * D, 24);
    std::vector<double> f(f1.size() + f2.size() + f3.size());
    auto it = std::ranges::copy(f1, f.begin()).out;
    it      = std::ranges::copy(f2, it).out;
    std::ranges::copy(f3, it);
    const FitGrid g = fit_grid(f, k, a, h, D);

    const double l = std::log((k / h) * (k / h));
    const double hi =
        std::log((D / (std::numbers::pi * h)) * (D / (std::numbers::pi * h)));
    const auto t = linspace(-2.0, std::min(std::max(5.0, l + 6.0), hi), 8);
    for (SizeType j = 0; j < 8; ++j) {
        p[j]     = t[j] - 0.1;
        p[8 + j] = t[j] + 0.1;
    }
    p[16] = l;
    p[17] = l;
    p[18] = p[19] = p[20] = 0.0;

    double lam = 0.01;
    std::vector<double> r;
    std::vector<double> e;
    std::vector<double> J;
    const SizeType m = g.x.size();
    for (int it = 0; it < 80; ++it) {
        fit_eval(p, g, r, &J);
        double rmax = 0.0;
        double rr   = 0.0;
        for (const double v : r) {
            if (!utils::is_finite(v)) {
                return std::numeric_limits<double>::max();
            }
            rmax = std::max(rmax, std::abs(v));
            rr += v * v;
        }
        if (rmax < 0.006) {
            break;
        }
        std::vector<double> A(kNp * kNp, 0.0);
        std::vector<double> rhs(kNp, 0.0);
        for (SizeType i = 0; i < m; ++i) {
            const double* row = &J[i * kNp];
            for (SizeType a1 = 0; a1 < kNp; ++a1) {
                rhs[a1] += row[a1] * r[i];
                for (SizeType a2 = 0; a2 < kNp; ++a2) {
                    A[(a1 * kNp) + a2] += row[a1] * row[a2];
                }
            }
        }
        for (SizeType a1 = 0; a1 < kNp; ++a1) {
            A[(a1 * kNp) + a1] += lam;
        }
        if (!solve_dense(std::move(A), rhs, kNp)) {
            lam *= 5.0;
            continue;
        }
        double dmax = 0.0;
        for (const double v : rhs) {
            dmax = std::max(dmax, std::abs(v));
        }
        const double div = std::max(1.0, dmax / 1.5);
        std::array<double, kNp> z{};
        for (SizeType j = 0; j < kNp; ++j) {
            z[j] = p[j] - (rhs[j] / div);
        }
        z[18] = std::clamp(z[18], -0.85, 1.5);
        z[19] = std::clamp(z[19], -0.85, 1.5);
        fit_eval(z, g, e, nullptr);
        double ee     = 0.0;
        bool e_finite = true;
        for (const double v : e) {
            if (!utils::is_finite(v)) {
                e_finite = false;
                break;
            }
            ee += v * v;
        }
        if (e_finite && utils::is_finite(ee) && ee < rr) {
            p   = z;
            lam = std::max(lam * 0.4, 1e-10);
        } else {
            lam *= 5.0;
        }
    }
    const auto fd = geomspace(h, D / 2.0, 4097);
    fit_eval(p, fit_grid(fd, k, a, h, D), r, nullptr);
    double err = 0.0;
    for (const double v : r) {
        if (!utils::is_finite(v)) {
            return std::numeric_limits<double>::max();
        }
        const double ev = std::expm1(v);
        if (!utils::is_finite(ev)) {
            return std::numeric_limits<double>::max();
        }
        err = std::max(err, std::abs(ev));
    }
    return err;
}

using Cd = std::complex<double>;

/// Bilinear-like map of the 12 s-plane roots of one side to the z plane.
std::array<Cd, 12>
side_roots(const std::array<double, kNp>& p, SizeType i, double scale) {
    const double c = p[18 + i];
    const Cd q     = -c + std::sqrt(Cd(c * c - 1.0, 0.0));
    std::array<Cd, 12> rs{};
    for (SizeType j = 0; j < 8; ++j) {
        rs[j] = Cd(-std::exp(p[(i * 8) + j]), 0.0);
    }
    rs[8]  = std::exp(p[16 + i]) * q;
    rs[9]  = std::exp(p[16 + i]) / q;
    rs[10] = i == 0 ? Cd(0.0, 0.0) : Cd(0.0, 1.0);
    rs[11] = i == 0 ? Cd(0.0, 0.0) : Cd(0.0, -1.0);
    for (auto& v : rs) {
        v *= scale;
        const Cd s = std::sqrt(Cd(1.0, 0.0) - v) + std::sqrt(-v);
        v          = Cd(1.0, 0.0) / (s * s);
    }
    return rs;
}

/// |H(f)|^2 (1 + (h/f)^4) sqrt(S(f)) - 1, largest magnitude over a dense
/// grid of [h, D/2]; numeric_limits<double>::max() if a pole is not inside
/// the unit circle or evaluation is non-finite.
double sos_error(
    const std::array<Biquad, 6>& sos, double k, double a, double h, double D) {
    for (const auto& s : sos) {
        const Cd disc = std::sqrt(Cd((s.a1 * s.a1) - (4.0 * s.a2), 0.0));
        const Cd p1   = (-s.a1 + disc) / 2.0;
        const Cd p2   = (-s.a1 - disc) / 2.0;
        if (!utils::is_finite(std::abs(p1)) ||
            !utils::is_finite(std::abs(p2)) || std::abs(p1) >= 1.0 ||
            std::abs(p2) >= 1.0) {
            return std::numeric_limits<double>::max();
        }
    }
    double err    = 0.0;
    const auto fg = geomspace(h, D / 2.0, 8193);
    for (const double f : fg) {
        const Cd w = std::exp(Cd(0.0, -2.0 * std::numbers::pi * f / D));
        Cd H(1.0, 0.0);
        for (const auto& s : sos) {
            H *= (s.b0 + ((s.b1 + (s.b2 * w)) * w)) /
                 (1.0 + ((s.a1 + (s.a2 * w)) * w));
        }
        const double v = (std::norm(H) * (1.0 + std::pow(h / f, 4.0)) *
                          std::sqrt(1.0 + std::pow(k / f, a))) -
                         1.0;
        if (!utils::is_finite(v)) {
            return std::numeric_limits<double>::max();
        }
        err = std::max(err, std::abs(v));
    }
    return err;
}

/// One biquad run from steady state at the first input value, in place.
void biquad_steady(const Biquad& s, std::span<double> x) {
    const double anchor = x[0];
    const double dc     = anchor * (s.b0 + s.b1 + s.b2) / (1.0 + s.a1 + s.a2);
    double z1           = 0.0; // z[n-1]
    double z2           = 0.0; // z[n-2]
    double y1           = 0.0;
    double y2           = 0.0;
    for (auto& v : x) {
        const double zn = v - anchor;
        const double yn =
            (s.b0 * zn) + (s.b1 * z1) + (s.b2 * z2) - (s.a1 * y1) - (s.a2 * y2);
        z2 = z1;
        z1 = zn;
        y2 = y1;
        y1 = yn;
        v  = yn + dc;
    }
}

/// Block values at the samples of block @p b, linear between block centres
/// (the same arithmetic as interpolate_block() of the CPU kernels).
void interpolate_variance(const BlockGrid& grid,
                          std::span<const float> values,
                          SizeType b,
                          float* out) noexcept {
    const SizeType i0  = grid.begin(b);
    const SizeType len = grid.end(b) - i0;
    const double cb    = grid.center(b);
    const SizeType nb  = grid.nblocks;
    const auto lerp = [&](SizeType j0, SizeType j1, SizeType lo, SizeType hi) {
        const double cl = grid.center(lo);
        const double dc = grid.center(hi) - cl;
        const auto vl   = static_cast<double>(values[lo]);
        const double dv = static_cast<double>(values[hi]) - vl;
        for (SizeType j = j0; j < j1; ++j) {
            const double t = (static_cast<double>(i0 + j) - cl) / dc;
            out[j]         = static_cast<float>(vl + (t * dv));
        }
    };
    const auto j_mid = static_cast<SizeType>(std::ceil(cb)) - i0;
    const auto j_hi  = static_cast<SizeType>(std::floor(cb)) + 1 - i0;
    if (b > 0) {
        lerp(0, j_mid, b - 1, b);
    } else {
        std::fill(out, out + j_mid, values[b]);
    }
    std::fill(out + j_mid, out + j_hi, values[b]);
    if (b + 1 < nb) {
        lerp(j_hi, len, b, b + 1);
    } else {
        std::fill(out + j_hi, out + len, values[b]);
    }
}

} // namespace

void octave_variances_from_level(std::vector<double>& cur,
                                 std::vector<double>& valid,
                                 double start_scale,
                                 double max_scale,
                                 OctaveStats& out) {
    std::vector<double> d2;
    double b = start_scale;
    while (cur.size() >= kOctaveMinLevel && b <= max_scale) {
        const SizeType m = cur.size();
        d2.clear();
        for (SizeType i = 0; i + 2 < m; ++i) {
            if (octave_triple_valid(valid.data(), i)) {
                d2.push_back(octave_triple_d2(cur.data(), valid.data(), i));
            }
        }
        if (d2.size() >= kOctaveMinTriples) {
            const auto cnt = static_cast<double>(d2.size());
            out.scale.push_back(b);
            out.var.push_back(octave_var_from_median(b, median_d(d2)));
            out.count.push_back(cnt);
        }
        const SizeType h = m / 2;
        for (SizeType i = 0; i < h; ++i) {
            // In place: pair i reads 2i, 2i + 1 >= i, not yet overwritten.
            double c = 0.0;
            double v = 0.0;
            octave_coarsen_pair(cur.data(), valid.data(), i, c, v);
            cur[i]   = c;
            valid[i] = v;
        }
        cur.resize(h);
        valid.resize(h);
        b *= 2.0;
    }
}

OctaveStats octave_variances(std::span<const float> z,
                             std::span<const std::uint8_t> mask,
                             double max_scale) {
    const SizeType n = z.size();
    std::vector<double> cur(n);
    std::vector<double> valid(n);
    for (SizeType i = 0; i < n; ++i) {
        const bool ok = mask[i] != 0U;
        cur[i]        = ok ? static_cast<double>(z[i]) : 0.0;
        valid[i]      = ok ? 1.0 : 0.0;
    }
    OctaveStats o;
    octave_variances_from_level(cur, valid, 1.0, max_scale, o);
    return o;
}

SizeType octave_count(SizeType n, double max_scale) noexcept {
    SizeType k = 0;
    double b   = 1.0;
    while (n >= kOctaveMinLevel && b <= max_scale) {
        ++k;
        n /= 2;
        b *= 2.0;
    }
    return k;
}

bool normalise_octaves(OctaveStats& o) {
    if (o.var.size() < 3) {
        return false;
    }
    std::vector<double> first(o.var.begin(), o.var.begin() + 3);
    const double med = median_d(first);
    if (!utils::is_finite(med) || med <= 0.0) {
        return false;
    }
    for (auto& v : o.var) {
        v /= med;
    }
    return true;
}

double gate_statistic(const OctaveStats& o) {
    double s = 0.0;
    for (SizeType j = 3; j < o.var.size(); ++j) {
        const double l = std::max(std::log(o.var[j]), 0.0);
        s += o.count[j] * l * l / 8.0;
    }
    return s;
}

std::optional<double> gate_table_threshold(SizeType n, SizeType k) noexcept {
    // Version v2-k-varnorm-2026-12-13: 1D asymptotic K-keyed 99th percentiles
    // pooled over N in [2^18, 2^26] with n_last >= 126 (54000..2000 unmasked
    // white-noise draws per K). Accepted down to n_last >= kOctaveMinLevel
    // (48) so short W = 100 s series (e.g. N = 2^19 at 1 ms, n_last = 64) stay
    // covered. Independent white-noise table closure: pooled 0.989-0.990 (each
    // N >= 0.986) over [2^18, 2^26], 0.988-0.991 at 2^27 (6000 draws),
    // 0.988-0.992 at N = 1e8 (3000 draws); full gate (with bound guard, shape
    // and benefit checks) opened 0 / 12672 across all geometries and 0 / 768
    // at 2^27. K = 11 and below (e.g. W = 10 s at 1 ms) has no entry.
    constexpr SizeType kMinK = 12;
    constexpr SizeType kMaxK = 20;
    constexpr SizeType kMinN = SizeType{1} << 18U;
    constexpr SizeType kMaxN = SizeType{1} << 27U;
    static constexpr std::array<double, (kMaxK - kMinK) + 1> kTableByK{
        16.6153, // K = 12
        17.4514, // K = 13
        18.4748, // K = 14
        19.4806, // K = 15
        20.3559, // K = 16
        21.1694, // K = 17
        22.2218, // K = 18
        22.5265, // K = 19
        23.0164, // K = 20
    };
    if (k < kMinK || k > kMaxK) {
        return std::nullopt;
    }
    const SizeType n_min_for_k = kOctaveMinLevel << (k - 1U);
    if (n < kMinN || n < n_min_for_k || n > kMaxN) {
        return std::nullopt;
    }
    return kTableByK[k - kMinK];
}

ShapeMetrics gate_shape_metrics(const OctaveStats& o) {
    ShapeMetrics sm;
    const SizeType k_ext = o.var.size();
    if (k_ext <= 3 || o.count.size() != k_ext) {
        return sm;
    }
    std::vector<double> u(k_ext);
    std::vector<double> sig2(k_ext);
    for (SizeType j = 0; j < k_ext; ++j) {
        u[j]    = std::log(std::max(o.var[j], 1e-6));
        sig2[j] = o.count[j] > 0.0 ? 8.0 / o.count[j] : 0.0;
    }
    // A1a: post-peak collapse in the coarse band [max(3, k_ext - 6), k_ext).
    const SizeType j0 = std::max<SizeType>(3, k_ext > 6 ? k_ext - 6 : 0);
    SizeType j_peak   = j0;
    for (SizeType j = j0 + 1; j < k_ext; ++j) {
        if (u[j] > u[j_peak]) {
            j_peak = j;
        }
    }
    if (j_peak + 1 < k_ext) {
        double best = 0.0;
        for (SizeType j = j_peak + 1; j < k_ext; ++j) {
            const double denom = std::sqrt(sig2[j_peak] + sig2[j]);
            if (denom > 0.0) {
                best = std::max(best, (u[j_peak] - u[j]) / denom);
            }
        }
        sm.z_drop = best;
    }
    // A1b: inverse-variance WLS slope t-stat over [max(3, k_ext - 4), k_ext).
    const SizeType i0 = std::max<SizeType>(3, k_ext > 4 ? k_ext - 4 : 0);
    if (k_ext - i0 >= 2) {
        double ws = 0.0;
        double wx = 0.0;
        double wu = 0.0;
        for (SizeType j = i0; j < k_ext; ++j) {
            const double w = o.count[j] / 8.0;
            const auto x   = static_cast<double>(j);
            ws += w;
            wx += w * x;
            wu += w * u[j];
        }
        if (ws > 0.0) {
            const double xm = wx / ws;
            const double um = wu / ws;
            double sxx      = 0.0;
            double sxy      = 0.0;
            for (SizeType j = i0; j < k_ext; ++j) {
                const double w  = o.count[j] / 8.0;
                const double dx = static_cast<double>(j) - xm;
                sxx += w * dx * dx;
                sxy += w * dx * (u[j] - um);
            }
            if (sxx > 0.0) {
                sm.z_slope = sxy / std::sqrt(sxx);
            }
        }
    }
    return sm;
}

double predicted_boxcar_null_std(const PsdModel& m,
                                 double f0,
                                 double f_nyq,
                                 double duty,
                                 SizeType max_harm) {
    if (!utils::is_finite(m.f_knee) || !utils::is_finite(m.alpha) ||
        !utils::is_finite(f0) || !utils::is_finite(f_nyq) ||
        !utils::is_finite(duty) || m.f_knee <= 0.0 || f0 <= 0.0 ||
        f_nyq <= f0 || duty <= 0.0 || duty >= 1.0 || max_harm == 0) {
        return 1.0;
    }
    const double ratio = std::floor(f_nyq / f0);
    if (!utils::is_finite(ratio) || ratio < 1.0) {
        return 1.0;
    }
    const SizeType m_max = ratio >= static_cast<double>(max_harm)
                               ? max_harm
                               : static_cast<SizeType>(ratio);
    const double denom_d = duty * (1.0 - duty);
    double sum           = 0.0;
    for (SizeType k = 1; k <= m_max; ++k) {
        const auto kd        = static_cast<double>(k);
        const double pm      = std::numbers::pi * kd;
        const double s       = std::sin(pm * duty);
        const double w_k     = (2.0 * s * s) / (pm * pm * denom_d);
        const double delta_k = std::pow(m.f_knee / (kd * f0), m.alpha);
        sum += w_k * delta_k;
    }
    return std::sqrt(1.0 + sum);
}

double power_law_kernel(double alpha) {
    const auto& k = kernel();
    double s      = 0.0;
    for (SizeType i = 0; i < k.xm.size(); ++i) {
        s += k.wdx[i] * std::pow(k.xm[i], -alpha);
    }
    return s;
}

PsdModel fit_power_law(const OctaveStats& o, double dt) {
    auto cost             = [&](double a) { return profile(o, dt, a).first; };
    const auto [c, alpha] = bounded(cost, kAlphaLo, kAlphaHi, 18);
    static_cast<void>(c);
    return {.f_knee = std::exp(profile(o, dt, alpha).second), .alpha = alpha};
}

LowpassDesign design_lowpass(double dtd, const PsdModel& m, double f_hp) {
    LowpassDesign d;
    const double D = 1.0 / dtd;
    const double k = m.f_knee;
    const double a = m.alpha;
    const double h = f_hp;
    std::array<double, kNp> p{};
    const double fit_err = fit_poles_zeros(k, a, h, D, p);
    if (!utils::is_finite(fit_err) || fit_err >= 0.02) {
        d.error = fit_err;
        return d;
    }
    const double scale =
        (std::numbers::pi * h / D) * (std::numbers::pi * h / D);
    const auto zr = side_roots(p, 0, scale);
    const auto pr = side_roots(p, 1, scale);
    Cd pz(1.0, 0.0);
    Cd pp(1.0, 0.0);
    for (SizeType j = 0; j < 12; ++j) {
        pz *= zr[j];
        pp *= pr[j];
    }
    const double gain =
        std::exp(p[20] + (2.0 * (p[17] - p[16]))) * std::abs(pp / pz);
    const double g12 = std::pow(gain, 1.0 / 12.0);
    for (SizeType s = 0; s < 6; ++s) {
        const Cd z1 = zr[2 * s];
        const Cd z2 = zr[(2 * s) + 1];
        const Cd p1 = pr[2 * s];
        const Cd p2 = pr[(2 * s) + 1];
        d.sos[s]    = {.b0 = g12,
                       .b1 = -(z1 + z2).real() * g12,
                       .b2 = (z1 * z2).real() * g12,
                       .a1 = -(p1 + p2).real(),
                       .a2 = (p1 * p2).real()};
    }
    d.error = sos_error(d.sos, k, a, h, D);
    d.ok    = utils::is_finite(d.error) && d.error < 0.02;
    return d;
}

void sosfiltfilt_steady(const LowpassDesign& d, std::span<double> x) {
    if (x.empty()) {
        return;
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& s : d.sos) {
            biquad_steady(s, x);
        }
        std::ranges::reverse(x);
    }
}

std::vector<double> lowpass_remove(std::span<const double> zb,
                                   double dtd,
                                   double f_hp,
                                   const LowpassDesign& d) {
    const SizeType n = zb.size();
    if (n == 0) {
        return {};
    }
    const auto np_ideal =
        static_cast<SizeType>(3 * std::llround(1.0 / (f_hp * dtd)));
    const SizeType npad = std::min(n - 1, np_ideal);
    const SizeType k    = std::min(
        n,
        std::max<SizeType>(static_cast<SizeType>(std::llround(1.0 / dtd)), 2));
    // Line fitted to k blocks at each end, evaluated at the end block.
    auto pivot = [&](SizeType i0, bool right) {
        double mean = 0.0;
        for (SizeType j = 0; j < k; ++j) {
            mean += zb[i0 + j];
        }
        mean /= static_cast<double>(k);
        double num     = 0.0;
        double den     = 0.0;
        const double c = (static_cast<double>(k) - 1.0) / 2.0;
        for (SizeType j = 0; j < k; ++j) {
            const double t = static_cast<double>(j) - c;
            num += t * zb[i0 + j];
            den += t * t;
        }
        const double t_end = right ? c : -c;
        return den > 0.0 ? mean + (num / den * t_end) : mean;
    };
    const double a = pivot(0, false);
    const double b = pivot(n - k, true);
    std::vector<double> ext;
    ext.reserve(n + (2 * npad));
    for (SizeType j = npad; j >= 1; --j) {
        ext.push_back((2.0 * a) - zb[j]);
    }
    ext.insert(ext.end(), zb.begin(), zb.end());
    for (SizeType j = 1; j <= npad; ++j) {
        ext.push_back((2.0 * b) - zb[n - 1 - j]);
    }
    std::vector<double> y = ext;
    sosfiltfilt_steady(d, y);
    std::vector<double> out(n);
    for (SizeType i = 0; i < n; ++i) {
        out[i] = ext[npad + i] - y[npad + i];
    }
    return out;
}

LowpassScan
make_lowpass_scan(SizeType n, double dtd, double f_hp, const LowpassDesign& d) {
    LowpassScan sc;
    sc.n = n;
    if (n == 0) {
        return sc;
    }
    const auto np_ideal =
        static_cast<SizeType>(3 * std::llround(1.0 / (f_hp * dtd)));
    sc.npad = std::min(n - 1, np_ideal);
    sc.k = std::min(n, std::max<SizeType>(
                           static_cast<SizeType>(std::llround(1.0 / dtd)), 2));
    const auto kd = static_cast<double>(sc.k);
    sc.inv_k      = 1.0 / kd;
    sc.c_mid      = (kd - 1.0) / 2.0;
    if (sc.k >= 2) {
        // sum_j (j - c)^2 = (k - 1) k (k + 1) / 12.
        sc.w_end = sc.c_mid / ((kd - 1.0) * kd * (kd + 1.0) / 12.0);
    }
    for (SizeType i = 0; i < sc.sec.size(); ++i) {
        const Biquad& q = d.sos[i];
        ScanSection& s  = sc.sec[i];
        s.b0            = q.b0;
        s.b1            = q.b1;
        s.b2            = q.b2;
        s.na1           = -q.a1;
        s.na2           = -q.a2;
        s.gain          = (q.b0 + q.b1 + q.b2) / (1.0 + q.a1 + q.a2);
        // Column j of P = A^kScanChunk: kScanChunk zero-input steps from
        // the unit state e_j.
        for (SizeType j = 0; j < 2; ++j) {
            double s1 = j == 0 ? 1.0 : 0.0;
            double s2 = j == 0 ? 0.0 : 1.0;
            for (SizeType t = 0; t < kScanChunk; ++t) {
                (void)scan_step(s, 0.0, s1, s2);
            }
            s.p[j]     = s1;
            s.p[2 + j] = s2;
        }
    }
    return sc;
}

void anchored_fill(std::span<double> v, std::span<const std::uint8_t> have) {
    constexpr SizeType kAnchors = 8;
    constexpr SizeType kReach   = 4 * kAnchors;
    const SizeType n            = v.size();
    const std::vector<double> src(v.begin(), v.end());
    SizeType i = 0;
    while (i < n) {
        if (have[i] != 0U) {
            ++i;
            continue;
        }
        const SizeType a = i;
        while (i < n && have[i] == 0U) {
            ++i;
        }
        const SizeType b = i - 1; // run [a, b]
        double lsum = 0.0, lpos = 0.0, rsum = 0.0, rpos = 0.0;
        SizeType nl = 0, nr = 0;
        for (SizeType j = a; j-- > 0 && a - j <= kReach && nl < kAnchors;) {
            if (have[j] != 0U) {
                lsum += src[j];
                lpos += static_cast<double>(j);
                ++nl;
            }
        }
        for (SizeType j = b + 1; j < n && j - b <= kReach && nr < kAnchors;
             ++j) {
            if (have[j] != 0U) {
                rsum += src[j];
                rpos += static_cast<double>(j);
                ++nr;
            }
        }
        if (nl == 0 && nr == 0) {
            continue;
        }
        if (nl == 0 || nr == 0) {
            const double fill = nl == 0 ? rsum / static_cast<double>(nr)
                                        : lsum / static_cast<double>(nl);
            for (SizeType j = a; j <= b; ++j) {
                v[j] = fill;
            }
            continue;
        }
        // The line through the anchor means, with its reciprocal and fused
        // multiply-add written out, so that every target (with or without
        // FMA) and the GPU round alike.
        const double x0    = lpos / static_cast<double>(nl);
        const double x1    = rpos / static_cast<double>(nr);
        const double y0    = lsum / static_cast<double>(nl);
        const double y1    = rsum / static_cast<double>(nr);
        const double inv   = 1.0 / (x1 - x0);
        const double slope = (y1 - y0) * inv;
        for (SizeType j = a; j <= b; ++j) {
            v[j] = std::fma(static_cast<double>(j) - x0, slope, y0);
        }
    }
}

SizeType decimation_block(double tsamp) noexcept {
    constexpr double kMinRate = 244.0;
    if (!utils::is_finite(tsamp) || tsamp <= 0.0 || 1.0 / tsamp < kMinRate) {
        return 0;
    }
    SizeType b = 1;
    while (1.0 / (static_cast<double>(2 * b) * tsamp) >= kMinRate) {
        b *= 2;
    }
    return b;
}

void diff_block_median(std::span<const float> x,
                       std::span<const std::uint8_t> mask,
                       const BlockGrid& grid,
                       SizeType b,
                       float* scratch,
                       std::span<float> med,
                       std::span<std::uint8_t> usable) {
    constexpr SizeType kMinPairs = 8;
    const SizeType n             = x.size();
    SizeType c                   = 0;
    for (SizeType i = grid.begin(b); i < grid.end(b); ++i) {
        if (i + 1 < n && mask[i] != 0U && mask[i + 1] != 0U) {
            scratch[c++] = std::abs(x[i + 1] - x[i]);
        }
    }
    const bool ok = c > kMinPairs;
    usable[b]     = ok ? 1U : 0U;
    med[b]        = ok ? static_cast<float>(median_inplace(scratch, c)) : 0.0F;
}

void local_clip_block(std::span<const float> z,
                      std::span<std::uint8_t> mask,
                      const BlockGrid& g,
                      SizeType b,
                      float clip,
                      float* scratch) {
    const SizeType i0  = g.begin(b);
    const SizeType len = g.end(b) - i0;
    std::copy(z.begin() + static_cast<std::ptrdiff_t>(i0),
              z.begin() + static_cast<std::ptrdiff_t>(i0 + len), scratch);
    const auto m = static_cast<float>(median_inplace(scratch, len));
    for (SizeType i = i0; i < i0 + len; ++i) {
        if (std::abs(z[i] - m) > clip) {
            mask[i] = 0U;
        }
    }
}

void subtract_lowpass_block(std::span<float> x,
                            std::span<float> z,
                            const BlockGrid& grid,
                            std::span<const float> var,
                            SizeType block,
                            std::span<const double> lb,
                            SizeType b,
                            float* scratch) {
    const SizeType nl    = lb.size();
    const auto bd        = static_cast<double>(block);
    const double c_first = (0.5 * bd) - 0.5;
    const double c_last  = ((static_cast<double>(nl) - 0.5) * bd) - 0.5;
    const SizeType i0    = grid.begin(b);
    const SizeType len   = grid.end(b) - i0;
    // Linear interpolation between block centres, as interpolate_block().
    for (SizeType j = 0; j < len; ++j) {
        const SizeType i = i0 + j;
        const auto t     = static_cast<double>(i);
        double l         = 0.0;
        if (t <= c_first) {
            l = lb[0];
        } else if (t >= c_last) {
            l = lb[nl - 1];
        } else {
            const double u = (t - c_first) / bd;
            const auto k   = static_cast<SizeType>(u);
            const double f = u - static_cast<double>(k);
            l = (k + 1 >= nl) ? lb[nl - 1]
                              : (lb[k] + (f * (lb[k + 1] - lb[k])));
        }
        z[i] -= static_cast<float>(l);
    }
    interpolate_variance(grid, var, b, scratch);
    for (SizeType j = 0; j < len; ++j) {
        x[i0 + j] =
            static_cast<float>(std::sqrt(static_cast<double>(scratch[j])) *
                               static_cast<double>(z[i0 + j]));
    }
}

} // namespace loki::io::detail

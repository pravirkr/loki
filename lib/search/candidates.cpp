#include "loki/search/candidates.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/common/interrupt.hpp"

#include "lib/detail/utils.hpp"
#include "lib/search/candidate_processing.hpp"

namespace loki::search {
namespace {
/// Formats a required host memory_gb recommendation, rounded up so rerunning
/// with the printed value satisfies the guard.
std::string format_memory_gb(double gb) {
    if (gb >= 1.0) {
        return fmt::format("{:.1f}", std::ceil(gb * 10.0) / 10.0);
    }
    return fmt::format("{:.3f}",
                       std::max(std::ceil(gb * 1000.0) / 1000.0, 0.001));
}

/// Degree of the phase-difference polynomial: one per frequency derivative.
constexpr std::size_t kPhaseDegree =
    std::tuple_size_v<decltype(Candidate::derivatives)>;

/// Dense polynomial of degree at most kPhaseDegree: c[0] + c[1] x + ...,
/// with n coefficients (n = 0 is the zero polynomial). Fixed storage: this
/// runs once per candidate pair, and a bright source brings thousands of
/// pairs per detection.
struct Polynomial {
    std::array<double, kPhaseDegree + 1> c{};
    std::size_t n{};
};

/// Most points roots() collects for a polynomial of degree @p degree: the
/// points of its derivative, plus at most one root per interval between
/// them, plus the endpoints, R(d) = 2 R(d - 1) + 3 with R(1) = 1 (exact
/// duplicates are stored once). Rounding can add sign changes beyond a
/// polynomial's real roots, so the bound counts intervals, not roots.
constexpr std::size_t max_points(std::size_t degree) {
    return degree <= 1 ? 1 : (2 * max_points(degree - 1)) + 3;
}

/// Points of [-1, 1] collected by roots(): the derivative's points, zeros at
/// the bounds and one bisection root per sign change. They only bound the
/// polynomial's range, so an exact duplicate is stored once (a zero at a
/// bound is met from both sides, at every derivative level).
struct Points {
    // Only [0, n) is read: no zero fill, which would write 1 KB per
    // recursion level of roots() on the clustering hot path.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): see above
    std::array<double, max_points(kPhaseDegree)> x;
    std::size_t n{};
    void push(double value) {
        if (std::find(x.begin(), x.begin() + n, value) == x.begin() + n) {
            x.at(n++) = value;
        }
    }
    [[nodiscard]] double* begin() { return x.data(); }
    [[nodiscard]] double* end() { return x.data() + n; }
};

void positive(double value, const char* label) {
    if (!utils::is_finite(value) || value <= 0) {
        throw std::invalid_argument(label);
    }
}

double evaluate(const Polynomial& p, double x) {
    double y = 0;
    for (std::size_t i = p.n; i > 0; --i) {
        y = std::fma(y, x, p.c[i - 1]);
    }
    return y;
}

Polynomial derivative(const Polynomial& p) {
    Polynomial result;
    for (std::size_t i = 1; i < p.n; ++i) {
        result.c[i - 1] = p.c[i] * static_cast<double>(i);
    }
    result.n = p.n > 0 ? p.n - 1 : 0;
    return result;
}

// Isolate roots on monotone intervals bounded by roots of the derivative.
// Degree <= 6. Repeated roots are included at stationary points; redundant
// points are harmless when calculating the enclosing phase range.
Points roots(Polynomial p) {
    while (p.n > 0 && p.c[p.n - 1] == 0) {
        --p.n;
    }
    Points result;
    if (p.n <= 1) {
        return result;
    }
    if (p.n == 2) {
        const double x = -p.c[0] / p.c[1];
        if (x >= -1 && x <= 1) {
            result.push(x);
        }
        return result;
    }
    const auto critical = roots(derivative(p));
    Points bounds;
    bounds.push(-1);
    for (std::size_t i = 0; i < critical.n; ++i) {
        bounds.push(critical.x[i]);
    }
    bounds.push(1);
    std::ranges::sort(bounds);
    std::copy_n(critical.x.begin(), critical.n, result.x.begin());
    result.n = critical.n;
    for (std::size_t i = 1; i < bounds.n; ++i) {
        double lo        = bounds.x[i - 1];
        double hi        = bounds.x[i];
        const double flo = evaluate(p, lo);
        const double fhi = evaluate(p, hi);
        if (flo == 0) {
            result.push(lo);
        }
        if (fhi == 0) {
            result.push(hi);
        }
        if ((flo < 0 && fhi > 0) || (flo > 0 && fhi < 0)) {
            for (int iteration = 0; iteration < 64; ++iteration) {
                const double mid = std::midpoint(lo, hi);
                const double fm  = evaluate(p, mid);
                if ((fm < 0) == (flo < 0)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            result.push(std::midpoint(lo, hi));
        }
    }
    std::ranges::sort(result);
    return result;
}

/// Time samples of a phase-difference track over the observation, for the
/// dominance test and for the span between tracks of which one is an orbit.
constexpr std::size_t kTrackSamples = 129;
/// Widest pulse, in duty cycle, the dominance test considers, and the step
/// between the widths it tries.
constexpr double kDominanceMaxDuty   = 0.3;
constexpr double kDominanceWidthStep = 1.5;

/// Fraction of the S/N of a pulse of duty @p w that a trial recovers when its
/// phase differs from the pulse's track by @p dphi (cycles, sampled uniformly
/// over the observation, ascending). A boxcar of width W >= w that holds a
/// fraction q of the samples recovers about q sqrt(w / W) of it; the best W
/// wins.
double dominance_ratio(std::span<const double> dphi, double w) {
    const auto n = dphi.size();
    double best  = 0;
    double width = w;
    while (true) {
        std::size_t most = 0;
        std::size_t j    = 0;
        for (std::size_t i = 0; i < n; ++i) {
            while (j < n && dphi[j] <= dphi[i] + width) {
                ++j;
            }
            most = std::max(most, j - i);
        }
        best =
            std::max(best, static_cast<double>(most) / static_cast<double>(n) *
                               std::sqrt(w / width));
        if (width >= kDominanceMaxDuty) {
            break;
        }
        width = std::min(width * kDominanceWidthStep, kDominanceMaxDuty);
    }
    return best;
}

/// Sorts samples of a phase track, which is often monotone already.
void sort_track(std::span<double> dphi) {
    std::size_t rises = 0;
    std::size_t falls = 0;
    for (std::size_t i = 1; i < dphi.size(); ++i) {
        rises += dphi[i - 1] <= dphi[i] ? 1 : 0;
        falls += dphi[i - 1] >= dphi[i] ? 1 : 0;
    }
    if (falls + 1 == dphi.size()) {
        std::ranges::reverse(dphi);
    } else if (rises + 1 != dphi.size()) {
        std::ranges::sort(dphi);
    }
}

/// Whether snr <= scale * dominance_ratio(dphi, w), without the ratio. A
/// width passes if it holds enough samples, a count that only grows with it:
/// the widths end once even all samples are too few. A count within rounding
/// of a whole number is left to dominance_ratio, so the answer is the same.
bool within_dominance(std::span<double> dphi,
                      double w,
                      double scale,
                      double snr) {
    constexpr double kSlack = 1e-9;
    sort_track(dphi);
    const auto n = static_cast<double>(dphi.size());
    double width = w;
    while (scale > 0) {
        const double need  = n * snr / (scale * std::sqrt(w / width));
        const double whole = std::round(need);
        if (std::abs(need - whole) <= kSlack * n) {
            break;
        }
        if (need > n) {
            return false;
        }
        const auto span    = static_cast<std::size_t>(std::max(need, 0.0));
        std::size_t enough = 0;
        for (std::size_t i = 0; i + span < dphi.size(); ++i) {
            enough += dphi[i + span] <= dphi[i] + width ? 1 : 0;
        }
        if (enough != 0) {
            return true;
        }
        if (width >= kDominanceMaxDuty) {
            return false;
        }
        width = std::min(width * kDominanceWidthStep, kDominanceMaxDuty);
    }
    return snr <= scale * dominance_ratio(dphi, w);
}

using TrackPhases = std::array<double, kPhaseDegree>;
/// Times at which tracks are sampled, in units of tobs / 2 from the midpoint of
/// the observation. With its start at -1 they bound every term of a track.
constexpr TrackPhases kTrackTimes{1, 0, -0.5, 0.5, -0.875, 0.875};

/// Phase, in cycles, that the track of @p c gains from the midpoint of the
/// observation to time @p t after it: along its orbit where it has one, else
/// along the polynomial of its derivatives.
double phase_at(const Candidate& c, double t) {
    if (c.p_orb > 0) {
        const double omega = 2 * std::numbers::pi / c.p_orb;
        const double sine  = std::sin(omega * t / 2);
        return (c.derivatives[0] * t) +
               (((c.derivatives[1] * 2 * sine * sine) +
                 (c.derivatives[2] * (t - (std::sin(omega * t) / omega)))) /
                (omega * omega));
    }
    double phase = 0;
    for (std::size_t k = c.derivatives.size(); k > 0; --k) {
        phase = (phase + c.derivatives[k - 1]) * t / static_cast<double>(k);
    }
    return phase;
}

/// Phase that the track of @p c gains from the start of the observation to
/// each of kTrackTimes; the first is the end. The difference of two tracks
/// gains no more than its span, whatever the shape of the tracks.
TrackPhases phase_advances(const Candidate& c, double tobs) {
    auto advances = kTrackTimes;
    for (double& x : advances) {
        x = phase_at(c, x * tobs / 2) - phase_at(c, -tobs / 2);
        if (!utils::is_finite(x)) {
            throw std::invalid_argument("phase-track coefficients overflow");
        }
    }
    return advances;
}

/// Largest difference in phase advance, for advances up to @p largest, of
/// tracks whose phase difference spans at most @p span, with room for the
/// rounding of both.
double advance_reach(double span, double largest) {
    return (1.01 * span) + (1e-12 * std::abs(largest));
}

/// Uniform steps over the observation that resolve the phase difference of two
/// tracks: at least 16 per orbit. The samples include kTrackTimes.
std::size_t track_steps(const Candidate& a, const Candidate& b, double tobs) {
    double steps = kTrackSamples - 1;
    for (const double p_orb : {a.p_orb, b.p_orb}) {
        if (p_orb > 0) {
            steps = std::max(steps, 16 * std::ceil(tobs / p_orb));
        }
    }
    return static_cast<std::size_t>(steps);
}

/// phase_span() where at least one track is an orbit.
double orbit_span(const Candidate& a,
                  const Candidate& b,
                  double tobs,
                  double scale_a,
                  double reject_above) {
    const std::size_t steps = track_steps(a, b, tobs);
    double low              = 0;
    double high             = 0;
    for (std::size_t i = 0; i <= steps && high - low <= reject_above; ++i) {
        const double t =
            tobs *
            ((static_cast<double>(i) / static_cast<double>(steps)) - 0.5);
        const double phase = (scale_a * phase_at(a, t)) - phase_at(b, t);
        low                = std::min(low, phase);
        high               = std::max(high, phase);
    }
    return high - low;
}

/// Span (max - min) over [-1, 1] of the phase difference between the tracks
/// of @p a (scaled by @p scale_a) and @p b. With @p reject_above set, a pair
/// whose span provably exceeds it returns early with a value above
/// @p reject_above that is a lower bound on the span, not the span itself;
/// the caller's comparison against @p reject_above is unchanged either way.
double phase_span(const Candidate& a,
                  const Candidate& b,
                  double tobs,
                  double scale_a      = 1.0,
                  double reject_above = std::numeric_limits<double>::max()) {
    if (a.p_orb > 0 || b.p_orb > 0) {
        return orbit_span(a, b, tobs, scale_a, reject_above);
    }
    Polynomial p;
    double factor = 1;
    for (std::size_t k = 0; k < a.derivatives.size(); ++k) {
        factor *= (tobs / 2) / static_cast<double>(k + 1);
        p.c[k + 1] = ((scale_a * a.derivatives[k]) - b.derivatives[k]) * factor;
        if (!utils::is_finite(p.c[k + 1])) {
            throw std::invalid_argument("phase-track coefficients overflow");
        }
    }
    // Horner over leading zero coefficients returns the same value, so the
    // trimmed polynomial evaluates bit for bit as the full one.
    p.n = kPhaseDegree + 1;
    while (p.n > 0 && p.c[p.n - 1] == 0) {
        --p.n;
    }
    const double at_hi = evaluate(p, 1);
    const double at_lo = evaluate(p, -1);
    double low         = std::min(at_hi, at_lo);
    double high        = std::max(at_hi, at_lo);
    if (reject_above < std::numeric_limits<double>::max()) {
        // The span is at least the spread of the endpoint values, and, since
        // p(0) = 0 lies between the extrema, at least each endpoint's
        // magnitude. Rounding in the extremum evaluation can put the computed
        // span below the second bound by a few ulp at most; the factor
        // keeps this a strict lower bound of the computed span, so a pair
        // rejected here is one the full computation would reject. Pairs
        // inside the margin take the exact path.
        const double bound =
            std::max({high - low, std::abs(at_hi), std::abs(at_lo)}) *
            (1 - 1e-6);
        if (bound > reject_above) {
            return bound;
        }
    }
    const auto critical = roots(derivative(p));
    for (std::size_t i = 0; i < critical.n; ++i) {
        const double y = evaluate(p, critical.x[i]);
        low            = std::min(low, y);
        high           = std::max(high, y);
    }
    return high - low;
}

/// Whether the pulse of @p strong explains the trial @p weak (see
/// DominanceReducer).
bool explains(const Candidate& strong,
              const Candidate& weak,
              double tobs,
              const CandidateOptions& options) {
    if (weak.snr > options.dominance_kappa * strong.snr) {
        return false; // the ratio never exceeds one
    }
    // The narrower duty cycle, also in the boxcar model below: the stronger
    // trial's own absorbs more per-run detections of the same source
    // (docs/candidates.md, "Absorbing trials a stronger trial explains").
    const double w     = std::min(strong.duty_cycle(), weak.duty_cycle());
    const double limit = std::max(options.phase_radius, options.radius * w);
    if (phase_span(weak, strong, tobs, 1.0, limit) <= limit) {
        return true;
    }
    const double scale = options.dominance_kappa * strong.snr;
    // Sample j of n, in units of tobs / 2 from the midpoint.
    const auto sample = [](std::size_t j, std::size_t n) {
        return -1 + (2.0 * static_cast<double>(j) / static_cast<double>(n - 1));
    };
    if (weak.p_orb > 0 || strong.p_orb > 0) {
        std::vector<double> dphi(track_steps(weak, strong, tobs) + 1);
        for (std::size_t j = 0; j < dphi.size(); ++j) {
            const double t = sample(j, dphi.size()) * tobs / 2;
            dphi[j]        = phase_at(weak, t) - phase_at(strong, t);
        }
        return within_dominance(dphi, w, scale, weak.snr);
    }
    Polynomial p;
    double factor = 1;
    for (std::size_t k = 0; k < weak.derivatives.size(); ++k) {
        factor *= (tobs / 2) / static_cast<double>(k + 1);
        p.c[k + 1] = (weak.derivatives[k] - strong.derivatives[k]) * factor;
    }
    p.n = kPhaseDegree + 1;
    std::array<double, kTrackSamples> dphi{};
    for (std::size_t j = 0; j < dphi.size(); ++j) {
        dphi[j] = evaluate(p, sample(j, dphi.size()));
    }
    return within_dominance(dphi, w, scale, weak.snr);
}
} // namespace

CandidateOptions CandidateOptions::ep_defaults() {
    CandidateOptions options;
    options.max_per_cell    = 32;
    options.cell_bins       = 64;
    options.dominance_kappa = 1.5;
    return options;
}

void CandidateOptions::validate() const {
    if (grouping != "transitive" && grouping != "anchored") {
        throw std::invalid_argument(
            "candidate grouping must be transitive or anchored");
    }
    positive(radius, "candidate radius must be finite and positive");
    if (!utils::is_finite(phase_radius) || phase_radius < 0) {
        throw std::invalid_argument(
            "candidate phase_radius must be finite and nonnegative");
    }
    if (!utils::is_finite(cell_log_width) || cell_log_width < 0) {
        throw std::invalid_argument(
            "candidate cell_log_width must be finite and nonnegative");
    }
    if (!utils::is_finite(cell_bins) || cell_bins < 0) {
        throw std::invalid_argument(
            "candidate cell_bins must be finite and nonnegative");
    }
    if (!utils::is_finite(dominance_kappa) || dominance_kappa < 0) {
        throw std::invalid_argument(
            "candidate dominance_kappa must be finite and nonnegative");
    }
    if (max_per_cell != 0 && (cell_bins > 0) == (cell_log_width > 0)) {
        throw std::invalid_argument(
            "candidate max_per_cell requires exactly one positive cell width, "
            "cell_bins or cell_log_width");
    }
    positive(memory_gb, "candidate memory_gb must be finite and positive");
    if (memory_gb < 0.0001 || memory_gb > 1.0e6) {
        throw std::invalid_argument(
            "candidate memory_gb must be in [0.0001, 1e6]");
    }
    if (remove_harmonics && !flag_harmonics) {
        throw std::invalid_argument("remove_harmonics requires flag_harmonics");
    }
    if (harmonic_denominator_max == 0 || harmonic_denominator_max > 10000) {
        throw std::invalid_argument(
            "harmonic denominator must be in [1, 10000]");
    }
    if (!utils::is_finite(harmonic_doppler_tolerance) ||
        harmonic_doppler_tolerance < 0 || harmonic_doppler_tolerance >= 0.1) {
        throw std::invalid_argument(
            "harmonic Doppler tolerance must be in [0, 0.1)");
    }
    if (!utils::is_finite(harmonic_doppler_min_snr) ||
        harmonic_doppler_min_snr < 0) {
        throw std::invalid_argument(
            "harmonic Doppler minimum S/N must be finite and non-negative");
    }
    for (const auto& w : zap_windows) {
        if (!utils::is_finite(w.lo) || !utils::is_finite(w.hi) || w.lo < 0 ||
            w.hi < w.lo) {
            throw std::invalid_argument(
                "candidate zap windows must be finite with 0 <= lo <= hi");
        }
    }
    positive(harmonic_phase_distance,
             "harmonic phase distance must be positive");
    positive(harmonic_snr_distance, "harmonic S/N distance must be positive");
}

double Candidate::duty_cycle() const {
    return static_cast<double>(width) / static_cast<double>(nbins);
}

void Candidate::validate() const {
    if (has_parameter_errors &&
        !std::ranges::all_of(parameter_errors, [](double x) {
            return utils::is_finite(x) && x >= 0;
        })) {
        throw std::invalid_argument(
            "candidate uncertainties must be finite and nonnegative");
    }
    if (!is_known_leaf_basis(static_cast<std::uint8_t>(leaf_basis)) ||
        !utils::is_finite(p_orb) || p_orb < 0) {
        throw std::invalid_argument("invalid candidate leaf basis or p_orb");
    }
    if (width == 0 || nbins == 0 || width > nbins || !utils::is_finite(snr) ||
        !std::ranges::all_of(derivatives,
                             [](double x) { return utils::is_finite(x); }) ||
        !std::ranges::all_of(parameters,
                             [](double x) { return utils::is_finite(x); }) ||
        derivatives[0] <= 0) {
        throw std::invalid_argument(
            "invalid candidate parameters, score or width");
    }
}

double
phase_track_distance(const Candidate& a, const Candidate& b, double tobs) {
    a.validate();
    b.validate();
    positive(tobs, "candidate tobs must be finite and positive");
    return phase_span(a, b, tobs) / std::min(a.duty_cycle(), b.duty_cycle());
}

namespace detail {
bool candidate_brighter(const Candidate& a, const Candidate& b) {
    if (a.snr != b.snr) {
        return a.snr > b.snr;
    }
    if (a.derivatives != b.derivatives) {
        return a.derivatives < b.derivatives;
    }
    if (a.duty_cycle() != b.duty_cycle()) {
        return a.duty_cycle() < b.duty_cycle();
    }
    if (a.nbins != b.nbins) {
        return a.nbins > b.nbins;
    }
    return a.id < b.id;
}

CellCap::CellCap(const CandidateOptions& options,
                 double tobs,
                 std::size_t reserved_bytes)
    : m_max(options.max_per_cell),
      m_cap(options.max_per_cell),
      m_log(options.cell_log_width > 0) {
    // Validate before dividing by the cell width or the observation length.
    options.validate();
    if (m_max == 0) {
        throw std::invalid_argument("candidate cell cap needs max_per_cell");
    }
    if (!m_log && (!utils::is_finite(tobs) || tobs <= 0)) {
        throw std::invalid_argument(
            "candidate cell_bins needs a positive observation length");
    }
    m_scale = m_log ? 1 / options.cell_log_width : tobs / options.cell_bins;
    m_total_memory_gb = options.memory_gb;
    m_reserved_bytes  = reserved_bytes;
    m_memory_gb = options.memory_gb -
                  (static_cast<double>(reserved_bytes) / utils::kBytesPerGB);
    if (m_memory_gb <= 0) {
        const double reserved_gb =
            static_cast<double>(reserved_bytes) / utils::kBytesPerGB;
        throw std::runtime_error(fmt::format(
            "candidate source index ({} GB) exhausts the host memory budget "
            "({:.3g} GB); increase candidate memory_gb",
            format_memory_gb(reserved_gb), options.memory_gb));
    }
}

CellCap::Key CellCap::key_of(std::uint32_t region, double f0) const {
    const double cell = std::floor((m_log ? std::log(f0) : f0) * m_scale);
    if (!(std::abs(cell) <
          static_cast<double>(std::numeric_limits<std::int64_t>::max()))) {
        throw std::invalid_argument(
            "candidate frequency cell exceeds the cell index range");
    }
    return {region, static_cast<std::int64_t>(cell)};
}

float CellCap::floor_snr(std::uint32_t region, double f0) const {
    const auto it = m_cells.find(key_of(region, f0));
    return it == m_cells.end() || it->second.size() < m_cap
               ? std::numeric_limits<float>::lowest()
               : it->second.front().snr;
}

void CellCap::add(const Candidate& c) {
    c.validate();
    auto& kept = m_cells[key_of(c.source_region, c.derivatives[0])];
    if (kept.size() < m_cap) {
        const auto required = [&] {
            const std::size_t extra = kept.size() < m_cap ? 1U : 0U;
            return (static_cast<double>(m_kept + extra) * kBytesPerTrial) +
                   (static_cast<double>(m_cells.size()) * kBytesPerCell);
        };
        // Over budget, every cell keeps fewer trials: halving the cap of all
        // cells keeps the same trials whatever the arrival order, since the
        // kept count only grows and the strongest m/2 of a cell's strongest
        // m are its strongest m/2.
        while (required() > m_memory_gb * utils::kBytesPerGB / 2) {
            if (m_cap == 1) {
                const double need_gb = ((2.0 * required()) +
                                        static_cast<double>(m_reserved_bytes)) /
                                       utils::kBytesPerGB;
                throw std::runtime_error(fmt::format(
                    "candidate cells exceed host memory budget ({:.3g} GB) "
                    "with {} cells at one trial each; increase candidate "
                    "memory_gb (need > {} GB) or the cell width",
                    m_total_memory_gb, m_cells.size(),
                    format_memory_gb(need_gb)));
            }
            m_cap /= 2;
            for (auto& [key, trials] : m_cells) {
                while (trials.size() > m_cap) {
                    std::ranges::pop_heap(trials, candidate_brighter);
                    m_max_dropped_snr =
                        std::max(m_max_dropped_snr, trials.back().snr);
                    trials.pop_back();
                    --m_kept;
                    ++m_dropped;
                }
            }
        }
        if (kept.size() >= m_cap) {
            add_to_full(kept, c);
            return;
        }
        kept.push_back(c);
        std::ranges::push_heap(kept, candidate_brighter);
        ++m_kept;
        return;
    }
    add_to_full(kept, c);
}

void CellCap::add_to_full(std::vector<Candidate>& kept, const Candidate& c) {
    ++m_dropped;
    if (candidate_brighter(c, kept.front())) {
        std::ranges::pop_heap(kept, candidate_brighter);
        m_max_dropped_snr = std::max(m_max_dropped_snr, kept.back().snr);
        kept.back()       = c;
        std::ranges::push_heap(kept, candidate_brighter);
    } else {
        m_max_dropped_snr = std::max(m_max_dropped_snr, c.snr);
    }
}

DominanceReducer::DominanceReducer(double tobs, const CandidateOptions& options)
    : m_tobs(tobs),
      m_options(options),
      m_bins(options.cell_bins > 0) {
    // Validate before dividing by the observation length.
    options.validate();
    if (options.dominance_kappa <= 0 || options.max_per_cell == 0) {
        throw std::invalid_argument(
            "candidate dominance needs a kappa and the cell cap");
    }
    if (!utils::is_finite(tobs) || tobs <= 0) {
        throw std::invalid_argument(
            "candidate dominance needs a positive observation length");
    }
    m_reach =
        m_bins ? 2 * options.cell_bins / tobs : 2 * options.cell_log_width;
}

std::uint64_t DominanceReducer::reduce(std::vector<Candidate>& trials) const {
    std::ranges::sort(trials, [](const Candidate& a, const Candidate& b) {
        if (a.source_region != b.source_region) {
            return a.source_region < b.source_region;
        }
        return candidate_brighter(a, b);
    });
    std::vector<Candidate> kept;
    kept.reserve(trials.size());
    // Kept trials of the current region by frequency.
    std::multimap<double, std::size_t> by_freq;
    std::uint64_t absorbed = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        if (i % 1024 == 0) {
            loki::check_interrupt();
        }
        const auto& c = trials[i];
        if (i > 0 && c.source_region != trials[i - 1].source_region) {
            by_freq.clear();
        }
        const double f = c.derivatives[0];
        // Two cells either side: in Fourier bins, or in ln(f) for log cells.
        const double lo = m_bins ? f - m_reach : f * std::exp(-m_reach);
        const double hi = m_bins ? f + m_reach : f * std::exp(m_reach);
        bool explained  = false;
        for (auto it = by_freq.lower_bound(lo);
             it != by_freq.end() && it->first <= hi; ++it) {
            if (explains(kept[it->second], c, m_tobs, m_options)) {
                explained = true;
                break;
            }
        }
        if (explained) {
            ++absorbed;
            continue;
        }
        by_freq.emplace(f, kept.size());
        kept.push_back(c);
    }
    trials = std::move(kept);
    return absorbed;
}

Candidate ffa_candidate(std::span<const double> params,
                        std::uint64_t id,
                        float snr,
                        std::uint32_t width,
                        std::uint32_t nbins) {
    Candidate c;
    c.id            = id;
    c.source_region = static_cast<std::uint32_t>(id >> 32U);
    c.source_index  = static_cast<std::uint32_t>(id);
    c.snr           = snr;
    c.width         = width;
    c.nbins         = nbins;
    std::ranges::copy(params, c.parameters.begin());
    c.derivatives[0] = params.back();
    for (std::size_t k = 1; k < params.size(); ++k) {
        c.derivatives[k] =
            -c.derivatives[0] * params[params.size() - 1 - k] * utils::kInvCval;
    }
    return c;
}

Candidate ep_leaf_candidate(std::span<const double> leaf,
                            std::size_t nparams,
                            float score,
                            std::uint32_t width,
                            std::uint32_t nbins,
                            std::uint32_t run,
                            std::uint32_t index) {
    Candidate c;
    c.id            = (static_cast<std::uint64_t>(run) << 32U) | index;
    c.source_region = run;
    c.source_index  = index;
    c.width         = width;
    c.nbins         = nbins;
    c.snr           = score;
    // Each parameter's uncertainty is the width of the leaf's cell (its
    // grid step in that parameter).
    for (std::size_t k = 0; k < nparams; ++k) {
        c.parameters[k]       = leaf[2 * k];
        c.parameter_errors[k] = std::abs(leaf[(2 * k) + 1]);
    }
    c.has_parameter_errors = true;
    c.derivatives[0]       = c.parameters[nparams - 1];
    for (std::size_t k = 1; k < nparams; ++k) {
        c.derivatives[k] =
            -c.derivatives[0] * c.parameters[nparams - 1 - k] * utils::kInvCval;
    }
    // Only circular-orbit searches (five parameters, Taylor basis) write the
    // basis slot (after f0); other layouts may use that position otherwise.
    // Circular parameters are [crackle, snap, jerk, acceleration, frequency].
    if (nparams == 5) {
        const double basis_value = leaf[(2 * (nparams + 1)) + 1];
        if (!(basis_value >= 0.0 && basis_value <= 255.0) ||
            basis_value != std::floor(basis_value) ||
            !is_known_leaf_basis(static_cast<std::uint8_t>(basis_value))) {
            throw std::invalid_argument("unknown EP leaf basis code");
        }
        c.leaf_basis = static_cast<LeafBasis>(basis_value);
    }
    if (c.leaf_basis != LeafBasis::kPolynomial) {
        // The report rotated the orbit to the reference epoch and set both
        // snap = -omega^2 * accel and crackle = -omega^2 * jerk. Where the
        // basis pair's denominator is exactly zero there, the other pair
        // still holds omega^2.
        bool from_snap = c.leaf_basis == LeafBasis::kCircularSnap;
        if ((from_snap ? c.parameters[3] : c.parameters[2]) == 0.0) {
            from_snap = !from_snap;
        }
        const double num      = from_snap ? c.parameters[1] : c.parameters[0];
        const double den      = from_snap ? c.parameters[3] : c.parameters[2];
        const double omega_sq = den != 0.0 ? -num / den : 0.0;
        if (omega_sq > 0.0 && utils::is_finite(omega_sq)) {
            c.p_orb = static_cast<float>(2.0 * std::numbers::pi /
                                         std::sqrt(omega_sq));
        }
    }
    c.validate();
    return c;
}

// The search's cap reserves nothing from memory_gb: it holds no source index,
// which publication's cap sets aside from the same budget. When the budget
// binds, publication can therefore keep fewer leaves per cell than the search
// did, never more; below it both keep the same leaves. The search reduces one
// run at a time (PruneResultWriter), so one memory_gb covers every worker.
RunLeafReducer::RunLeafReducer(const LeafReductionSpec& spec,
                               std::size_t nparams)
    : m_spec(&spec),
      m_nparams(nparams),
      m_cap(spec.options, spec.tobs) {}

void RunLeafReducer::add(std::size_t index,
                         std::span<const double> leaf,
                         float score,
                         std::uint32_t width) {
    if (index > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "EP leaf index exceeds detection identity capacity");
    }
    if (m_added++ % 65536 == 0) {
        loki::check_interrupt();
    }
    if (!utils::is_finite(score)) {
        throw std::invalid_argument("non-finite final EP score");
    }
    if (score < m_spec->snr_min) {
        return;
    }
    ++m_above;
    m_cap.add(ep_leaf_candidate(leaf, m_nparams, score, width, m_spec->nbins, 0,
                                static_cast<std::uint32_t>(index)));
}

RunLeafReduction RunLeafReducer::finish(std::size_t n_leaves) {
    RunLeafReduction out;
    out.final_leaves         = n_leaves;
    out.above_snr_min        = m_above;
    out.max_cell_dropped_snr = m_cap.max_dropped_snr();
    out.cell_dropped         = m_cap.dropped();
    out.max_per_cell_used    = m_cap.max_per_cell_used();
    if (out.max_per_cell_used < m_spec->options.max_per_cell) {
        spdlog::warn("EP run cells kept {} leaves each instead of {} to fit "
                     "candidate memory_gb",
                     out.max_per_cell_used, m_spec->options.max_per_cell);
    }
    auto kept = m_cap.take();
    if (m_spec->options.dominance_kappa > 0) {
        out.dominated =
            DominanceReducer(m_spec->tobs, m_spec->options).reduce(kept);
    }
    out.retained.reserve(kept.size());
    for (const auto& c : kept) {
        out.retained.push_back(c.source_index);
    }
    std::ranges::sort(out.retained);
    return out;
}

RunLeafReduction reduce_run_leaves(
    const LeafReductionSpec& spec,
    std::size_t n_leaves,
    std::size_t nparams,
    const std::function<std::span<const double>(std::size_t)>& leaf,
    const std::function<float(std::size_t)>& score,
    std::span<const std::uint32_t> widths) {
    if (widths.size() != n_leaves) {
        throw std::invalid_argument("leaf reduction needs one width per leaf");
    }
    if (n_leaves > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error(
            "EP leaf index exceeds detection identity capacity");
    }
    RunLeafReducer reducer(spec, nparams);
    for (std::size_t i = 0; i < n_leaves; ++i) {
        reducer.add(i, leaf(i), score(i), widths[i]);
    }
    return reducer.finish(n_leaves);
}

std::vector<Candidate> CellCap::take() {
    std::vector<Candidate> out;
    out.reserve(m_kept);
    for (auto it = m_cells.begin(); it != m_cells.end();
         it      = m_cells.erase(it)) {
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    m_kept            = 0;
    m_max_dropped_snr = 0;
    m_cap             = m_max;
    return out;
}

CandidateClusterer::CandidateClusterer(double tobs,
                                       const CandidateOptions& options,
                                       std::size_t reserved_bytes)
    : m_tobs(tobs),
      m_options(options),
      m_memory_gb(options.memory_gb -
                  static_cast<double>(reserved_bytes) / utils::kBytesPerGB),
      m_reserved_bytes(reserved_bytes) {
    positive(tobs, "candidate tobs must be finite and positive");
    options.validate();
    if (m_memory_gb <= 0) {
        const double reserved_gb =
            static_cast<double>(reserved_bytes) / utils::kBytesPerGB;
        throw std::runtime_error(fmt::format(
            "candidate source index ({} GB) exhausts the host memory budget "
            "({:.3g} GB); increase candidate memory_gb",
            format_memory_gb(reserved_gb), options.memory_gb));
    }
}

double
CandidateClusterer::needed_memory_gb(double required_bytes) const noexcept {
    return ((2.0 * required_bytes) + static_cast<double>(m_reserved_bytes)) /
           utils::kBytesPerGB;
}

double CandidateClusterer::worst_case_memory_gb(
    std::size_t detections) const noexcept {
    const auto bytes = m_options.cluster && m_options.grouping == "transitive"
                           ? kBytesPerNode
                           : kBytesPerCluster;
    return needed_memory_gb(static_cast<double>(detections) *
                            static_cast<double>(bytes));
}

std::uint64_t CandidateClusterer::append(const Candidate& c) {
    c.validate();
    ++m_appended;
    if (m_options.cluster && m_options.grouping == "transitive") {
        return append_transitive(c);
    }
    std::uint64_t match = std::numeric_limits<std::uint64_t>::max();
    if (m_options.cluster) {
        // min(duty_a,duty_b) <= duty_c, including the phase-cycle floor,
        // making this a conservative prefilter.
        const double advance = phase_advances(c, m_tobs)[0];
        const double reach   = advance_reach(
            std::max(m_options.radius * c.duty_cycle(), m_options.phase_radius),
            advance);
        const auto end = m_index.upper_bound(advance + reach);
        for (auto it = m_index.lower_bound(advance - reach); it != end; ++it) {
            if (it->second >= match) {
                continue;
            }
            const double limit = std::max(
                m_options.phase_radius,
                m_options.radius *
                    std::min(clusters[it->second].representative.duty_cycle(),
                             c.duty_cycle()));
            if (phase_span(clusters[it->second].representative, c, m_tobs, 1.0,
                           limit) <= limit) {
                match = it->second;
            }
        }
    }
    if (match != std::numeric_limits<std::uint64_t>::max()) {
        clusters[match].phase_extent =
            std::max(clusters[match].phase_extent,
                     phase_span(clusters[match].representative, c, m_tobs));
        ++clusters[match].member_count;
        return match;
    }
    const double required = static_cast<double>(clusters.size() + 1) *
                            static_cast<double>(kBytesPerCluster);
    if (required > m_memory_gb * utils::kBytesPerGB / 2) {
        const double need_now = needed_memory_gb(required);
        if (m_expected_detections > 0) {
            const std::size_t worst =
                std::max(clusters.size() + 1, m_expected_detections);
            const double need_max =
                needed_memory_gb(static_cast<double>(worst) *
                                 static_cast<double>(kBytesPerCluster));
            throw std::runtime_error(fmt::format(
                "candidate representative index exceeds host memory budget "
                "({:.3g} GB) at {} clusters ({} of {} detections); increase "
                "candidate memory_gb (need > {} GB, up to {} GB for all "
                "detections)",
                m_options.memory_gb, clusters.size() + 1, m_appended,
                m_expected_detections, format_memory_gb(need_now),
                format_memory_gb(need_max)));
        }
        throw std::runtime_error(fmt::format(
            "candidate representative index exceeds host memory budget "
            "({:.3g} GB) at {} clusters; increase candidate memory_gb (need > "
            "{} GB)",
            m_options.memory_gb, clusters.size() + 1,
            format_memory_gb(need_now)));
    }
    const auto id = static_cast<std::uint64_t>(clusters.size());
    clusters.push_back(CandidateCluster{.representative = c});
    if (m_options.cluster) {
        m_index.emplace(phase_advances(c, m_tobs)[0], id);
    }
    return id;
}

std::uint64_t CandidateClusterer::append_transitive(const Candidate& c) {
    const auto found = m_tracks.find({c.derivatives, c.p_orb});
    if (found == m_tracks.end()) {
        const double required = static_cast<double>(m_nodes.size() + 1) *
                                static_cast<double>(kBytesPerNode);
        if (required > m_memory_gb * utils::kBytesPerGB / 2) {
            const double need_now = needed_memory_gb(required);
            if (m_expected_detections > 0) {
                const std::size_t worst =
                    std::max(m_nodes.size() + 1, m_expected_detections);
                const double need_max =
                    needed_memory_gb(static_cast<double>(worst) *
                                     static_cast<double>(kBytesPerNode));
                throw std::runtime_error(fmt::format(
                    "candidate transitive track index exceeds host memory "
                    "budget ({:.3g} GB) at {} tracks ({} of {} detections); "
                    "increase candidate memory_gb (need > {} GB, up to {} GB "
                    "for all detections)",
                    m_options.memory_gb, m_nodes.size() + 1, m_appended,
                    m_expected_detections, format_memory_gb(need_now),
                    format_memory_gb(need_max)));
            }
            throw std::runtime_error(fmt::format(
                "candidate transitive track index exceeds host memory budget "
                "({:.3g} GB) at {} tracks; increase candidate memory_gb (need "
                "> {} GB)",
                m_options.memory_gb, m_nodes.size() + 1,
                format_memory_gb(need_now)));
        }
        const auto node = static_cast<std::uint64_t>(m_nodes.size());
        m_nodes.push_back(Node{.representative = c, .duty = c.duty_cycle()});
        m_tracks.emplace(std::pair{c.derivatives, c.p_orb}, node);
        return node;
    }
    // Identical tracks are a clique. Their widest trial covers the union of
    // their neighbor sets under the narrower-duty link rule.
    auto& node = m_nodes[found->second];
    ++node.member_count;
    node.duty = std::max(node.duty, c.duty_cycle());
    return found->second;
}

void CandidateClusterer::finish_transitive() {
    m_tracks.clear();
    // In cells as wide as the phase advances of linked tracks can differ, the
    // neighbors of a track are in its own cell or an adjacent one.
    std::vector<TrackPhases> phases(m_nodes.size());
    double duty    = 0;
    double largest = 0; // phase advance, in cycles
    for (std::size_t i = 0; i < m_nodes.size(); ++i) {
        phases[i] = phase_advances(m_nodes[i].representative, m_tobs);
        duty      = std::max(duty, m_nodes[i].duty);
        for (const double advance : phases[i]) {
            largest = std::max(largest, std::abs(advance));
        }
    }
    const double width = advance_reach(
        std::max(m_options.phase_radius, m_options.radius * duty), largest);
    if (!utils::is_finite(width)) {
        throw std::invalid_argument("phase-track coefficients overflow");
    }
    using Cell         = TrackPhases; // in whole widths
    const auto cell_of = [&](std::size_t node) {
        Cell cell = phases[node];
        for (double& x : cell) {
            x = std::floor(x / width);
        }
        return cell;
    };
    std::map<Cell, std::vector<std::uint64_t>> cells;
    for (std::size_t i = 0; i < m_nodes.size(); ++i) {
        cells[cell_of(i)].push_back(i);
    }
    // Flood fill from each track not yet in a cluster. Inputs are globally
    // sorted, so that track is the strongest original trial of its cluster,
    // including deterministic tie breakers. Tracks leave their cell as they
    // join, so none is compared again.
    std::vector<std::uint64_t> pending;
    // An orbit also joins only a cluster whose representative explains it: a
    // chain of links along its many terms can reach a second pulsar.
    std::vector<std::uint64_t> refused_by(m_nodes.size(), kNoCluster);
    const auto refused = [&](std::uint64_t id, std::uint64_t other) {
        const auto& strong = clusters[id].representative;
        const auto& weak   = m_nodes[other].representative;
        if (m_options.dominance_kappa > 0 &&
            (strong.p_orb > 0 || weak.p_orb > 0) &&
            !explains(strong, weak, m_tobs, m_options)) {
            refused_by[other] = id;
        }
        return refused_by[other] == id;
    };
    std::size_t visited = 0;
    for (std::size_t first = 0; first < m_nodes.size(); ++first) {
        if (m_nodes[first].cluster != kNoCluster) {
            continue;
        }
        const auto id          = static_cast<std::uint64_t>(clusters.size());
        m_nodes[first].cluster = id;
        clusters.push_back(
            CandidateCluster{.representative = m_nodes[first].representative,
                             .member_count   = 0});
        pending.push_back(first);
        while (!pending.empty()) {
            if (visited++ % 1024 == 0) {
                loki::check_interrupt();
            }
            const auto node = pending.back();
            pending.pop_back();
            const auto& a = m_nodes[node];
            clusters[id].member_count += a.member_count;
            clusters[id].phase_extent =
                std::max(clusters[id].phase_extent,
                         phase_span(clusters[id].representative,
                                    a.representative, m_tobs));
            const Cell center = cell_of(node);
            const auto linked = [&](std::uint64_t other) {
                const auto& weak   = m_nodes[std::max(node, other)];
                const auto& strong = m_nodes[std::min(node, other)];
                const double limit = std::max(
                    m_options.phase_radius,
                    m_options.radius * std::min(weak.duty, strong.duty));
                double low  = 0;
                double high = 0;
                for (std::size_t k = 0; k < center.size(); ++k) {
                    const double x = phases[node][k] - phases[other][k];
                    low            = std::min(low, x);
                    high           = std::max(high, x);
                }
                return high - low <= advance_reach(limit, largest) &&
                       phase_span(weak.representative, strong.representative,
                                  m_tobs, 1.0, limit) <= limit;
            };
            Cell corner = center;
            for (double& x : corner) {
                x -= 1;
            }
            // Cells in key order, skipping to the next one in reach.
            for (auto it = cells.lower_bound(corner); it != cells.end();) {
                const Cell& key = it->first;
                std::size_t k   = 0;
                while (k < key.size() && std::abs(key[k] - center[k]) <= 1) {
                    ++k;
                }
                if (k < key.size()) {
                    if (k == 0 && key[k] > center[k]) {
                        break;
                    }
                    Cell next = corner;
                    std::copy_n(key.begin(), k, next.begin());
                    if (key[k] > center[k]) {
                        next[k - 1] += 1;
                    }
                    it = cells.lower_bound(next);
                    continue;
                }
                std::erase_if(it->second, [&](std::uint64_t other) {
                    if (m_nodes[other].cluster != kNoCluster) {
                        return true;
                    }
                    if (refused_by[other] == id || !linked(other) ||
                        refused(id, other)) {
                        return false;
                    }
                    m_nodes[other].cluster = id;
                    pending.push_back(other);
                    return true;
                });
                it = it->second.empty() ? cells.erase(it) : std::next(it);
            }
        }
    }
}

std::uint64_t CandidateClusterer::cluster_id(std::uint64_t provisional) const {
    return m_options.cluster && m_options.grouping == "transitive"
               ? m_nodes.at(provisional).cluster
               : provisional;
}

void CandidateClusterer::flag_harmonic_families() {
    if (clusters.size() <= 1) {
        return;
    }
    const auto max_order     = m_options.harmonic_denominator_max;
    const double doppler_tol = m_options.harmonic_doppler_tolerance;
    const double n_grid =
        static_cast<double>(max_order) * static_cast<double>(max_order);
    const double est_pairs =
        std::min(n_grid, (0.65 * n_grid) + static_cast<double>(max_order));
    const std::size_t bytes_per_entry =
        sizeof(std::uint32_t) * 2 + sizeof(double) +
        (doppler_tol > 0.0 ? sizeof(double) : std::size_t{0});
    const double req = est_pairs * static_cast<double>(bytes_per_entry);
    if (req > m_memory_gb * utils::kBytesPerGB / 2.0) {
        const double need_gb = needed_memory_gb(req);
        throw std::runtime_error(fmt::format(
            "harmonic ratio table exceeds host memory budget ({:.3g} GB) for "
            "harmonic_denominator_max = {}; lower harmonic_denominator_max or "
            "increase candidate memory_gb (need >= {} GB)",
            m_options.memory_gb, max_order, format_memory_gb(need_gb)));
    }

    // The reduced ratios p/q, simplest (smallest p * q) first.
    struct Ratio {
        std::uint32_t p;
        std::uint32_t q;
        double value;
    };
    std::vector<Ratio> ratios;
    ratios.reserve(static_cast<std::size_t>(est_pairs));
    for (std::uint32_t p = 1; p <= max_order; ++p) {
        if (p % 64U == 0U) {
            loki::check_interrupt();
        }
        for (std::uint32_t q = 1; q <= max_order; ++q) {
            if (std::gcd(p, q) == 1) {
                ratios.push_back({p, q, static_cast<double>(p) / q});
            }
        }
    }
    std::ranges::sort(ratios, [](const Ratio& a, const Ratio& b) {
        const auto oa = static_cast<std::uint64_t>(a.p) * a.q;
        const auto ob = static_cast<std::uint64_t>(b.p) * b.q;
        return oa != ob ? oa < ob : a.value < b.value;
    });
    std::vector<double> values;
    if (doppler_tol > 0.0) {
        values.reserve(ratios.size());
        for (const auto& r : ratios) {
            values.push_back(r.value);
        }
        std::ranges::sort(values);
    }
    // Roots so far (index into clusters) by the phase they gain over the
    // observation, and by frequency for the Doppler test.
    std::multimap<double, std::size_t> roots;
    std::multimap<double, std::size_t> roots_by_freq;
    for (std::size_t h = 0; h < clusters.size(); ++h) {
        loki::check_interrupt();
        auto& child              = clusters[h];
        const auto& hc           = child.representative;
        const double fh          = hc.derivatives[0];
        std::uint64_t best_order = 0;
        std::size_t best_parent  = 0;
        const Ratio* best_ratio  = nullptr;
        // The limit of the track test is at most harmonic_phase_distance (duty
        // cycles are at most 1).
        const double advance = phase_advances(hc, m_tobs)[0];
        const double reach =
            advance_reach(m_options.harmonic_phase_distance, advance);
        for (const auto& r : ratios) {
            const auto order = static_cast<std::uint64_t>(r.p) * r.q;
            if (best_ratio != nullptr && order > best_order) {
                break;
            }
            const auto eligible = [&](std::size_t f) {
                // A harmonic is not stronger than its parent.
                return (best_ratio == nullptr || f < best_parent) &&
                       hc.snr <= clusters[f].representative.snr +
                                     m_options.harmonic_snr_distance;
            };
            const auto adopt = [&](std::size_t f) {
                best_order  = order;
                best_parent = f;
                best_ratio  = &r;
            };
            const auto end = roots.upper_bound((advance + reach) / r.value);
            for (auto it = roots.lower_bound((advance - reach) / r.value);
                 it != end; ++it) {
                if (!eligible(it->second)) {
                    continue;
                }
                const auto& fc = clusters[it->second].representative;
                const double duty =
                    fh >= fc.derivatives[0] ? hc.duty_cycle() : fc.duty_cycle();
                const double limit = m_options.harmonic_phase_distance * duty;
                if (phase_span(fc, hc, m_tobs, r.value, limit) <= limit) {
                    adopt(it->second);
                }
            }
            if (doppler_tol <= 0.0) {
                continue;
            }
            const double target_c = fh / r.value;
            const auto end_freq   = roots_by_freq.upper_bound(
                (target_c / (1.0 - doppler_tol)) * (1.0 + 1.0e-12));
            for (auto it = roots_by_freq.lower_bound(
                     (target_c / (1.0 + doppler_tol)) * (1.0 - 1.0e-12));
                 it != end_freq; ++it) {
                if (!eligible(it->second)) {
                    continue;
                }
                const auto& fc        = clusters[it->second].representative;
                const double fc_freq  = fc.derivatives[0];
                const double target_f = r.value * fc_freq;
                if (fc.snr >= m_options.harmonic_doppler_min_snr &&
                    std::abs(fh - target_f) <=
                        doppler_tol * target_f * (1.0 + 1.0e-12)) {
                    // Only an unambiguous ratio: with large orders some p/q
                    // lies within the window of almost any frequency.
                    const double ratio = fh / fc_freq;
                    const double v_lo =
                        (ratio / (1.0 + doppler_tol)) * (1.0 - 1.0e-12);
                    const double v_hi =
                        (ratio / (1.0 - doppler_tol)) * (1.0 + 1.0e-12);
                    std::uint32_t in_window = 0;
                    for (auto vit = std::ranges::lower_bound(values, v_lo);
                         vit != values.end() && *vit <= v_hi; ++vit) {
                        const double vf = (*vit) * fc_freq;
                        if (std::abs(fh - vf) <=
                            doppler_tol * vf * (1.0 + 1.0e-12)) {
                            ++in_window;
                            if (in_window > 1) {
                                break;
                            }
                        }
                    }
                    if (in_window == 1) {
                        adopt(it->second);
                    }
                }
            }
        }
        if (best_ratio != nullptr) {
            child.parent_cluster_id    = static_cast<std::int64_t>(best_parent);
            child.harmonic_numerator   = best_ratio->p;
            child.harmonic_denominator = best_ratio->q;
        } else {
            roots.emplace(advance, h);
            if (doppler_tol > 0.0) {
                roots_by_freq.emplace(fh, h);
            }
        }
    }
}

void CandidateClusterer::finish() {
    if (m_options.cluster && m_options.grouping == "transitive") {
        finish_transitive();
    }
    if (m_options.flag_harmonics) {
        flag_harmonic_families();
    }
    std::uint64_t selected = 0;
    for (auto& cluster : clusters) {
        cluster.selected =
            !(m_options.remove_harmonics && cluster.parent_cluster_id >= 0);
        if (cluster.selected && m_options.max_candidates != 0 &&
            selected >= m_options.max_candidates) {
            cluster.selected = false;
        }
        selected += cluster.selected ? 1 : 0;
    }
}
} // namespace detail

CandidateClustering cluster_candidates(std::span<const Candidate> candidates,
                                       double tobs,
                                       const CandidateOptions& options) {
    detail::CandidateClusterer processor(tobs, options);
    processor.set_expected_detections(candidates.size());
    // The convenience API's input and index are charged separately from the
    // representative budget reserved inside the processor.
    const double input_bytes =
        static_cast<double>(candidates.size()) * sizeof(std::size_t);
    if (input_bytes > options.memory_gb * utils::kBytesPerGB / 4) {
        const double need_gb = (4.0 * input_bytes) / utils::kBytesPerGB;
        throw std::runtime_error(fmt::format(
            "candidate input index exceeds host memory budget ({:.3g} GB) for "
            "{} detections; increase candidate memory_gb (need >= {} GB)",
            options.memory_gb, candidates.size(), format_memory_gb(need_gb)));
    }
    std::vector<std::size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);
    for (const auto& c : candidates) {
        c.validate();
    }
    std::ranges::sort(order, [&](auto a, auto b) {
        return detail::candidate_brighter(candidates[a], candidates[b]);
    });
    CandidateClustering result;
    result.membership.resize(candidates.size());
    for (auto i : order) {
        result.membership[i] = processor.append(candidates[i]);
    }
    processor.finish();
    for (auto& id : result.membership) {
        id = processor.cluster_id(id);
    }
    result.clusters = std::move(processor.clusters);
    return result;
}
} // namespace loki::search

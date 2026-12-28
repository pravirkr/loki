#include "loki/io/preprocess.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/io/timeseries.hpp"
#include "loki/search/configs.hpp"

#include "temp_dir.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using loki::SizeType;
using loki::io::GainModel;
using loki::io::PreprocessMethod;
using loki::io::PreprocessOptions;
using loki::io::PreprocessReport;

namespace {

constexpr double kTsamp = 1e-3;

std::vector<float> white(SizeType n, unsigned seed, double sigma = 1.0) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, sigma);
    std::vector<float> x(n);
    for (auto& v : x) {
        v = static_cast<float>(nd(rng));
    }
    return x;
}

struct Out {
    std::vector<float> e;
    std::vector<float> v;
    PreprocessReport rep;
};

Out run(const std::vector<float>& raw,
        const PreprocessOptions& o = {},
        int nthreads               = 4,
        double tsamp               = kTsamp) {
    Out out{std::vector<float>(raw.size()), std::vector<float>(raw.size()), {}};
    out.rep = loki::io::preprocess(raw, tsamp, out.e, out.v, o,
                                   loki::Exec::cpu(nthreads));
    return out;
}

double median(std::vector<float> v) {
    std::ranges::sort(v);
    return v[v.size() / 2];
}

/// Mean of ts_v over [lo, hi), counting only weighted samples.
double mean_weight(const Out& o, SizeType lo, SizeType hi) {
    double s   = 0.0;
    SizeType c = 0;
    for (SizeType i = lo; i < hi; ++i) {
        if (o.v[i] > 0.0F) {
            s += o.v[i];
            ++c;
        }
    }
    return c == 0 ? 0.0 : s / static_cast<double>(c);
}

SizeType count_zero(const Out& o, SizeType lo, SizeType hi) {
    SizeType c = 0;
    for (SizeType i = lo; i < hi; ++i) {
        c += o.v[i] == 0.0F ? 1 : 0;
    }
    return c;
}

/// Profile of ts_e / ts_v folded at @p period samples into @p nbins.
void fold(const Out& o,
          double period,
          SizeType nbins,
          std::vector<double>& pe,
          std::vector<double>& pv) {
    pe.assign(nbins, 0.0);
    pv.assign(nbins, 0.0);
    for (SizeType i = 0; i < o.e.size(); ++i) {
        const double ph = std::fmod(static_cast<double>(i) / period, 1.0);
        const auto b = std::min(static_cast<SizeType>(ph * nbins), nbins - 1);
        pe[b] += o.e[i];
        pv[b] += o.v[i];
    }
}

/// S/N of the on-pulse bins [0, width) against the off-pulse baseline.
double pulse_snr(const Out& o, double period, SizeType nbins, SizeType width) {
    std::vector<double> pe;
    std::vector<double> pv;
    fold(o, period, nbins, pe, pv);
    double e_on  = 0.0;
    double v_on  = 0.0;
    double e_off = 0.0;
    double v_off = 0.0;
    for (SizeType b = 0; b < nbins; ++b) {
        (b < width ? e_on : e_off) += pe[b];
        (b < width ? v_on : v_off) += pv[b];
    }
    const double r = v_on / v_off;
    return (e_on - (r * e_off)) / std::sqrt(v_on * (1.0 + r));
}

/// pulse_snr() in units of its own noise, measured by folding at wrong
/// periods. Fair across methods even when `ts_v` misstates the noise.
double
calibrated_snr(const Out& o, double period, SizeType nbins, SizeType width) {
    constexpr int kTrials = 128;
    double s2             = 0.0;
    for (int j = 1; j <= kTrials; ++j) {
        const double s =
            pulse_snr(o, period * (1.0 + (0.0137 * j)), nbins, width);
        s2 += s * s;
    }
    return pulse_snr(o, period, nbins, width) / std::sqrt(s2 / kTrials);
}

/// Amplitude of the DFT of @p x at @p freq (Hz).
double tone_amplitude(const std::vector<float>& x, double freq) {
    std::complex<double> acc{0.0, 0.0};
    const double w = 2.0 * std::numbers::pi * freq * kTsamp;
    for (SizeType i = 0; i < x.size(); ++i) {
        acc += static_cast<double>(x[i]) *
               std::polar(1.0, -w * static_cast<double>(i));
    }
    return std::abs(acc) / static_cast<double>(x.size());
}

/// Finite from the bits: std::isfinite folds to true under -ffast-math. The
/// volatile keeps the compiler from folding the bit test as well.
bool is_finite(float x) {
    const volatile auto bits = std::bit_cast<std::uint32_t>(x);
    return (bits & 0x7F800000U) != 0x7F800000U;
}

void require_contract(const Out& o) {
    bool any = false;
    for (SizeType i = 0; i < o.e.size(); ++i) {
        REQUIRE(is_finite(o.e[i]));
        REQUIRE(is_finite(o.v[i]));
        REQUIRE(o.v[i] >= 0.0F);
        if (o.v[i] == 0.0F) {
            REQUIRE(o.e[i] == 0.0F);
        }
        any = any || o.v[i] > 0.0F;
    }
    REQUIRE(any);
}

} // namespace

TEST_CASE("preprocess: stationary white noise is untouched and N(0,1)",
          "[io][preprocess]") {
    const SizeType n = 1U << 20U;
    auto raw         = white(n, 1, 3.0);
    for (auto& v : raw) {
        v += 50.0F;
    }
    const auto o = run(raw);
    require_contract(o);
    REQUIRE(o.rep.method == PreprocessMethod::kRobust);
    REQUIRE(o.rep.n_masked < n / 200);
    REQUIRE(o.rep.n_clipped < 20);
    REQUIRE_THAT(median(o.v), WithinAbs(1.0, 0.02));
    REQUIRE_THAT(o.rep.global_scale, WithinRel(3.0, 0.03));

    // Folded bin statistics are unit normal.
    std::vector<double> pe;
    std::vector<double> pv;
    fold(o, 1234.567, 512, pe, pv);
    double s1 = 0.0;
    double s2 = 0.0;
    for (SizeType b = 0; b < pe.size(); ++b) {
        const double z = pe[b] / std::sqrt(pv[b]);
        s1 += z;
        s2 += z * z;
    }
    const auto nb   = static_cast<double>(pe.size());
    const double mu = s1 / nb;
    REQUIRE_THAT(mu, WithinAbs(0.0, 0.2));
    REQUIRE_THAT(std::sqrt((s2 / nb) - (mu * mu)), WithinAbs(1.0, 0.1));
}

TEST_CASE("preprocess: weights follow a variance step", "[io][preprocess]") {
    const SizeType n = 1U << 19U;
    auto raw         = white(n, 2);
    for (SizeType i = n / 2; i < n; ++i) {
        raw[i] *= 3.0F;
    }
    const auto o = run(raw);
    require_contract(o);
    const double w1 = mean_weight(o, 0, (n / 2) - 5000);
    const double w2 = mean_weight(o, (n / 2) + 5000, n);
    REQUIRE_THAT(w2 / w1, WithinRel(1.0 / 9.0, 0.1));
    REQUIRE(o.rep.n_masked < n / 100);
}

TEST_CASE("preprocess: red noise, drift and baseline wander are not masked",
          "[io][preprocess]") {
    const SizeType n = 1U << 20U;
    auto raw         = white(n, 3);
    // Red noise: AR(1) with a 10 s correlation time and 2 sigma rms, plus a
    // linear drift and a 30 s sinusoid of 20 sigma.
    std::mt19937_64 rng(33);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double a = std::exp(-kTsamp / 10.0);
    double red     = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        red            = (a * red) + (std::sqrt(1.0 - (a * a)) * 2.0 * nd(rng));
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            red + (10.0 * t / (static_cast<double>(n) * kTsamp)) +
            (20.0 * std::sin(2.0 * std::numbers::pi * t / 30.0)));
    }
    const auto o = run(raw);
    require_contract(o);
    REQUIRE(o.rep.n_masked < n / 1000);
}

TEST_CASE("preprocess: RFI bursts are masked, spikes are clipped",
          "[io][preprocess]") {
    const SizeType n = 1U << 20U;
    auto raw         = white(n, 4);
    // Offset burst (0.5 s, +3 sigma) and variance explosion (0.3 s, x5).
    const SizeType b0 = 200'000;
    const SizeType b1 = b0 + 500;
    const SizeType v0 = 600'000;
    const SizeType v1 = v0 + 300;
    for (SizeType i = b0; i < b1; ++i) {
        raw[i] += 3.0F;
    }
    for (SizeType i = v0; i < v1; ++i) {
        raw[i] *= 5.0F;
    }
    // Isolated 50 sigma spikes.
    for (SizeType k = 0; k < 100; ++k) {
        raw[(k * 9973) + 1500] += 50.0F;
    }
    const auto o = run(raw);
    require_contract(o);
    REQUIRE(count_zero(o, b0, b1) >= 450);
    REQUIRE(count_zero(o, v0, v1) >= 270);
    REQUIRE(o.rep.n_clipped >= 100);
    REQUIRE(o.rep.n_masked < n / 50);
    REQUIRE(o.rep.longest_masked_run >= 300);
    for (SizeType k = 0; k < 100; ++k) {
        REQUIRE(o.v[(k * 9973) + 1500] == 0.0F);
    }
}

TEST_CASE("preprocess: masked blocks keep their neighbours unbiased",
          "[io][preprocess]") {
    const SizeType n = 1U << 19U;
    auto raw         = white(n, 5);
    for (SizeType i = 100'000; i < 101'000; ++i) {
        raw[i] += 20.0F;
    }
    const auto o = run(raw);
    // Weight next to the masked region matches the rest of the series.
    REQUIRE_THAT(mean_weight(o, 101'000, 103'000) / mean_weight(o, 0, n),
                 WithinRel(1.0, 0.1));
}

TEST_CASE("preprocess: multiplicative gain", "[io][preprocess]") {
    const SizeType n = 1U << 19U;
    auto raw         = white(n, 6);
    // Baseline 50 -> 150, noise 1% of the baseline.
    for (SizeType i = 0; i < n; ++i) {
        const double mu =
            50.0 + (100.0 * static_cast<double>(i) / static_cast<double>(n));
        raw[i] = static_cast<float>(mu + (0.01 * mu * raw[i]));
    }
    PreprocessOptions opt;
    opt.gain_model = GainModel::kMultiplicative;
    const auto om  = run(raw, opt);
    require_contract(om);
    const double head = mean_weight(om, 5000, 50'000);
    const double tail = mean_weight(om, n - 50'000, n - 5000);
    REQUIRE_THAT(tail / head, WithinRel(1.0, 0.05));
    const auto oa = run(raw);
    REQUIRE(mean_weight(oa, n - 50'000, n - 5000) /
                mean_weight(oa, 5000, 50'000) <
            0.2);

    // Mean-subtracted data has no positive baseline.
    REQUIRE_THROWS_AS(run(white(n, 7), opt), std::invalid_argument);
}

TEST_CASE("preprocess: periodic zap and birdies", "[io][preprocess]") {
    const SizeType n    = 1U << 20U;
    auto raw            = white(n, 8);
    const double f_zap  = 50.0;
    const double f_bird = 37.0;
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            (0.5 * std::sin(2.0 * std::numbers::pi * f_zap * t)) +
            (0.006 * std::sin(2.0 * std::numbers::pi * f_bird * t)));
    }
    const auto off = run(raw);
    REQUIRE(off.rep.n_zapped == 0);
    REQUIRE(tone_amplitude(off.e, f_zap) > 0.2);
    const double weak = tone_amplitude(off.e, f_bird);
    REQUIRE(weak > 0.0015);

    PreprocessOptions opt;
    opt.zap_periodic = true;
    const auto on    = run(raw, opt);
    require_contract(on);
    REQUIRE(on.rep.n_zapped >= 1);
    REQUIRE(tone_amplitude(on.e, f_zap) < 0.01);
    // The weak tone is below threshold and survives.
    REQUIRE_THAT(tone_amplitude(on.e, f_bird), WithinRel(weak, 0.25));

    opt.zap_periodic = false;
    opt.birdies      = {{.freq = f_bird, .width = 0.01}};
    opt.zap_mode     = loki::io::ZapMode::kZero;
    const auto bird  = run(raw, opt);
    REQUIRE(bird.rep.n_zapped >= 1);
    REQUIRE(tone_amplitude(bird.e, f_bird) < 0.4 * weak);
    REQUIRE(tone_amplitude(bird.e, f_zap) > 0.2);

    PreprocessOptions noise_bird;
    noise_bird.birdies = {{.freq = f_bird, .width = 0.01}};
    const auto nb      = run(raw, noise_bird);
    REQUIRE(nb.rep.n_zapped >= 1);
    REQUIRE(tone_amplitude(nb.e, f_zap) > 0.2);
}

TEST_CASE("preprocess: results do not depend on the thread count",
          "[io][preprocess]") {
    const SizeType n = (1U << 19U) + 12'345;
    auto raw         = white(n, 9);
    for (SizeType i = 10'000; i < 10'400; ++i) {
        raw[i] += 4.0F;
    }
    PreprocessOptions opt;
    opt.zap_periodic = true;
    opt.birdies      = {{.freq = 37.0, .width = 0.5}};
    for (const auto mode :
         {loki::io::ZapMode::kNoise, loki::io::ZapMode::kPhaseKept,
          loki::io::ZapMode::kZero}) {
        opt.zap_mode = mode;
        const auto a = run(raw, opt, 1);
        const auto b = run(raw, opt, 8);
        REQUIRE(a.e == b.e);
        REQUIRE(a.v == b.v);
        REQUIRE(a.rep.n_masked == b.rep.n_masked);
    }
}

TEST_CASE("preprocess: the noise zap seed follows the data",
          "[io][preprocess]") {
    const SizeType n = 1U << 18U;
    auto raw         = white(n, 12);
    PreprocessOptions opt;
    opt.birdies  = {{.freq = 37.0, .width = 2.0}};
    const auto a = run(raw, opt);
    REQUIRE(a.rep.n_zapped > 0);
    REQUIRE(run(raw, opt).e == a.e);
    // The self-check reports the band of the window, near 1.
    REQUIRE(a.rep.zap_bands.size() == 1);
    REQUIRE(a.rep.zap_bands[0].f_lo == 20.0);
    REQUIRE_THAT(a.rep.zap_bands[0].power_ratio, WithinAbs(1.0, 0.25));
    // An explicit seed overrides the data hash.
    opt.zap_seed  = 7;
    const auto s7 = run(raw, opt);
    REQUIRE(s7.e != a.e);
    REQUIRE(run(raw, opt).e == s7.e);
    // Other data, another fill.
    raw[0] += 1.0F;
    opt.zap_seed.reset();
    const auto c     = run(raw, opt);
    std::size_t same = 0;
    for (SizeType i = 1000; i < 2000; ++i) {
        same += c.e[i] == a.e[i] ? 1U : 0U;
    }
    REQUIRE(same < 100);
}

TEST_CASE("preprocess: robust beats z-score under non-stationary noise",
          "[io][preprocess][slow]") {
    const SizeType n      = 1U << 20U;
    const double period   = 731.3;
    const SizeType nbins  = 64;
    const SizeType width  = 4;
    const auto add_pulsar = [&](std::vector<float>& x, double amp) {
        for (SizeType i = 0; i < n; ++i) {
            const double ph = std::fmod(static_cast<double>(i) / period, 1.0);
            x[i] += ph < static_cast<double>(width) / nbins
                        ? static_cast<float>(amp)
                        : 0.0F;
        }
    };
    PreprocessOptions zs;
    zs.method = PreprocessMethod::kZScore;

    SECTION("stationary noise: no loss") {
        for (const unsigned seed : {10U, 20U}) {
            auto raw = white(n, seed);
            add_pulsar(raw, 0.05);
            const double r = calibrated_snr(run(raw), period, nbins, width);
            const double z = calibrated_snr(run(raw, zs), period, nbins, width);
            REQUIRE(r > 0.93 * z);
        }
    }
    SECTION("variance changes and RFI: gain") {
        auto raw = white(n, 11);
        for (SizeType i = 0; i < n; ++i) {
            raw[i] *= (i / 50'000) % 2 == 0 ? 1.0F : 4.0F;
        }
        for (SizeType i = 300'000; i < 302'000; ++i) {
            raw[i] += 30.0F;
        }
        add_pulsar(raw, 0.05);
        const double r = calibrated_snr(run(raw), period, nbins, width);
        const double z = calibrated_snr(run(raw, zs), period, nbins, width);
        REQUIRE(r > 1.3 * z);
    }
}

TEST_CASE("preprocess: z-score method keeps the legacy output",
          "[io][preprocess]") {
    auto raw = white(4096, 12);
    PreprocessOptions opt;
    opt.method        = PreprocessMethod::kZScore;
    opt.filter_window = 0.0;
    opt.loc           = loki::LocMethod::kMedian;
    opt.scale         = loki::ScaleMethod::kStd;
    const auto o      = run(raw, opt);
    REQUIRE(o.rep.method == PreprocessMethod::kZScore);
    REQUIRE(std::ranges::all_of(o.v, [](float v) { return v == 1.0F; }));
    std::vector<float> s = raw;
    std::ranges::sort(s);
    const double med = 0.5 * (s[2047] + s[2048]);
    double m2        = 0.0;
    double mean      = 0.0;
    for (const float v : raw) {
        mean += v;
    }
    mean /= 4096.0;
    for (const float v : raw) {
        m2 += (v - mean) * (v - mean);
    }
    const double sd = std::sqrt(m2 / 4096.0);
    for (SizeType i = 0; i < raw.size(); i += 97) {
        REQUIRE_THAT(o.e[i], WithinAbs((raw[i] - med) / sd, 1e-4));
    }
}

TEST_CASE("preprocess: edge cases", "[io][preprocess]") {
    SECTION("series shorter than a block") {
        const auto o = run(white(20, 13));
        require_contract(o);
        REQUIRE(o.rep.block_size == 20);
    }
    SECTION("length not a multiple of the block") {
        const auto o = run(white(100'003, 14));
        require_contract(o);
        REQUIRE(o.rep.block_mu.size() ==
                (100'003 + o.rep.block_size - 1) / o.rep.block_size);
    }
    SECTION("in place") {
        const auto raw       = white(50'000, 15);
        const auto ref       = run(raw);
        std::vector<float> e = raw;
        std::vector<float> v(raw.size());
        loki::io::preprocess(e, kTsamp, e, v);
        REQUIRE(e == ref.e);
        REQUIRE(v == ref.v);
    }
    SECTION("invalid input") {
        REQUIRE_THROWS_AS(run(white(10, 16)), std::invalid_argument);
        REQUIRE_THROWS_AS(run(std::vector<float>(10'000, 3.0F)),
                          std::invalid_argument);
        auto bad = white(10'000, 17);
        // Write the NaN bits directly: -ffast-math may fold a NaN constant.
        const std::uint32_t nan_bits = 0x7FC00000U;
        std::memcpy(&bad[17], &nan_bits, sizeof(nan_bits));
        REQUIRE_THROWS_AS(run(bad), std::invalid_argument);
        std::vector<float> e(100);
        std::vector<float> v(99);
        REQUIRE_THROWS_AS(loki::io::preprocess(white(100, 18), kTsamp, e, v),
                          std::invalid_argument);
        std::vector<float> buf(200);
        REQUIRE_THROWS_AS(
            loki::io::preprocess(std::span<const float>(buf).first(100), kTsamp,
                                 std::span<float>(buf).subspan(50, 100),
                                 std::span<float>(e)),
            std::invalid_argument);
    }
    SECTION("invalid options") {
        const auto raw = white(1000, 19);
        PreprocessOptions opt;
        opt.min_good_fraction = 1.5;
        REQUIRE_THROWS_AS(run(raw, opt), std::invalid_argument);
        opt               = {};
        opt.window_blocks = 0;
        REQUIRE_THROWS_AS(run(raw, opt), std::invalid_argument);
        opt              = {};
        opt.block_scales = {-1.0};
        REQUIRE_THROWS_AS(run(raw, opt), std::invalid_argument);
    }
}

namespace {

Out run_cuda(const std::vector<float>& raw,
             const PreprocessOptions& o = {},
             double tsamp               = kTsamp) {
    Out out{std::vector<float>(raw.size()), std::vector<float>(raw.size()), {}};
    out.rep =
        loki::io::preprocess(raw, tsamp, out.e, out.v, o, loki::Exec::cuda(0));
    return out;
}

/// The CUDA engine against the CPU. On the reference build they are
/// bit-identical; the tolerance only allows for host compilers that lower
/// the CPU's divisions differently under -ffast-math. The sample mask and
/// the counts must agree exactly.
void require_same(const Out& cpu, const Out& gpu) {
    REQUIRE(cpu.rep.n_masked == gpu.rep.n_masked);
    REQUIRE(cpu.rep.n_clipped == gpu.rep.n_clipped);
    REQUIRE(cpu.rep.n_zapped == gpu.rep.n_zapped);
    REQUIRE(cpu.rep.longest_masked_run == gpu.rep.longest_masked_run);
    REQUIRE(cpu.rep.block_size == gpu.rep.block_size);
    REQUIRE(cpu.rep.block_mu.size() == gpu.rep.block_mu.size());
    REQUIRE_THAT(gpu.rep.norm, WithinRel(cpu.rep.norm, 1e-6));
    REQUIRE_THAT(gpu.rep.global_scale, WithinRel(cpu.rep.global_scale, 1e-6));
    for (SizeType b = 0; b < cpu.rep.block_mu.size(); ++b) {
        REQUIRE(cpu.rep.block_mu[b] == gpu.rep.block_mu[b]);
        REQUIRE(cpu.rep.block_sigma[b] == gpu.rep.block_sigma[b]);
    }
    SizeType ndiff = 0;
    for (SizeType i = 0; i < cpu.e.size(); ++i) {
        REQUIRE((cpu.v[i] == 0.0F) == (gpu.v[i] == 0.0F));
        const bool same = cpu.e[i] == gpu.e[i] && cpu.v[i] == gpu.v[i];
        if (!same) {
            ++ndiff;
            REQUIRE_THAT(gpu.e[i], WithinRel(cpu.e[i], 1e-5F));
            REQUIRE_THAT(gpu.v[i], WithinRel(cpu.v[i], 1e-5F));
        }
    }
    UNSCOPED_INFO("samples differing from the CPU: " << ndiff);
}

} // namespace

TEST_CASE("preprocess: CUDA matches the CPU", "[io][preprocess][cuda]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    SECTION("RFI bursts and spikes") {
        const SizeType n = (1U << 20U) + 777;
        auto raw         = white(n, 30);
        for (SizeType i = 200'000; i < 200'500; ++i) {
            raw[i] += 3.0F;
        }
        for (SizeType i = 600'000; i < 600'300; ++i) {
            raw[i] *= 5.0F;
        }
        for (SizeType k = 0; k < 100; ++k) {
            raw[(k * 9973) + 1500] += 50.0F;
        }
        const auto gpu = run_cuda(raw);
        REQUIRE(gpu.rep.n_masked > 0);
        REQUIRE(gpu.rep.n_clipped >= 100);
        require_same(run(raw, {}, 1), gpu);
    }
    SECTION("quantised data with a dropout, variance window") {
        auto raw = white(1U << 19U, 31, 4.0);
        for (auto& v : raw) {
            v = std::clamp(std::round(v + 64.0F), 0.0F, 255.0F);
        }
        std::fill(raw.begin() + 100'000, raw.begin() + 140'000, 0.0F);
        PreprocessOptions opt;
        opt.variance_window = 0.3;
        require_same(run(raw, opt, 1), run_cuda(raw, opt));
    }
    SECTION("multiplicative gain, one iteration, no clip") {
        auto raw = white(300'001, 32);
        for (SizeType i = 0; i < raw.size(); ++i) {
            raw[i] = 100.0F + (10.0F * std::sin(static_cast<float>(i) / 5e4F)) +
                     (10.0F * raw[i]);
        }
        PreprocessOptions opt;
        opt.gain_model = GainModel::kMultiplicative;
        opt.n_iter     = 1;
        opt.clip_sigma = 0.0;
        require_same(run(raw, opt, 1), run_cuda(raw, opt));
    }
    SECTION("blocks longer than the on-chip rows") {
        PreprocessOptions opt;
        opt.filter_window = 600.0; // block 5940 samples
        const auto raw    = white(1U << 20U, 33);
        require_same(run(raw, opt, 1), run_cuda(raw, opt));
    }
    SECTION("short series") {
        const auto raw = white(20, 34);
        require_same(run(raw, {}, 1), run_cuda(raw));
    }
    SECTION("the z-score method runs on the CPU") {
        const auto raw = white(50'000, 35);
        PreprocessOptions z;
        z.method = PreprocessMethod::kZScore;
        REQUIRE(run(raw, z, 1).e == run_cuda(raw, z).e);
    }
    SECTION("invalid input") {
        auto bad = white(10'000, 36);
        // Write the NaN bits directly: -ffast-math may fold a NaN constant.
        const std::uint32_t nan_bits = 0x7FC00000U;
        std::memcpy(&bad[17], &nan_bits, sizeof(nan_bits));
        REQUIRE_THROWS_AS(run_cuda(bad), std::invalid_argument);
        // Constant data has no usable variance.
        REQUIRE_THROWS_AS(run_cuda(std::vector<float>(10'000, 3.0F)),
                          std::invalid_argument);
    }
}

namespace {

/// A GPU zap against the CPU's: cuFFT and pocketfft round differently, so
/// the series agree to float level, not bit for bit; the zapped bins, the
/// sample mask and the counts agree exactly on these well-separated cases.
void require_close_zap(const Out& cpu, const Out& gpu) {
    REQUIRE(cpu.rep.n_zapped == gpu.rep.n_zapped);
    REQUIRE(cpu.rep.n_masked == gpu.rep.n_masked);
    REQUIRE(cpu.rep.n_clipped == gpu.rep.n_clipped);
    REQUIRE(cpu.rep.longest_masked_run == gpu.rep.longest_masked_run);
    REQUIRE(cpu.rep.zap_bands.size() == gpu.rep.zap_bands.size());
    for (SizeType i = 0; i < cpu.rep.zap_bands.size(); ++i) {
        const auto& c = cpu.rep.zap_bands[i];
        const auto& g = gpu.rep.zap_bands[i];
        REQUIRE(c.f_lo == g.f_lo);
        REQUIRE(c.n_zapped == g.n_zapped);
        REQUIRE_THAT(g.power_ratio, WithinAbs(c.power_ratio, 2e-3));
    }
    double d2 = 0.0;
    double s2 = 0.0;
    for (SizeType i = 0; i < cpu.e.size(); ++i) {
        REQUIRE((cpu.v[i] == 0.0F) == (gpu.v[i] == 0.0F));
        const double d = static_cast<double>(gpu.e[i]) - cpu.e[i];
        d2 += d * d;
        s2 += static_cast<double>(cpu.e[i]) * cpu.e[i];
    }
    REQUIRE(std::sqrt(d2 / s2) < 1e-4);
}

/// White noise with lines at 37.1 and 211.3 Hz and bursts that bad-block
/// masking removes (gaps), when @p gaps.
std::vector<float> lines_and_gaps(SizeType n, unsigned seed, bool gaps) {
    auto raw = white(n, seed);
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            (0.3 * std::sin(2.0 * std::numbers::pi * 37.1 * t)) +
            (0.2 * std::sin(2.0 * std::numbers::pi * 211.3 * t)));
    }
    if (gaps) {
        for (SizeType i = n / 3; i < (n / 3) + 4000; ++i) {
            raw[i] *= 6.0F;
        }
        for (SizeType i = (2 * n) / 3; i < ((2 * n) / 3) + 9000; ++i) {
            raw[i] += 4.0F;
        }
    }
    return raw;
}

} // namespace

TEST_CASE("preprocess: the CUDA spectral zap matches the CPU's",
          "[io][preprocess][cuda][zap]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    using loki::io::ZapMode;
    const auto mode =
        GENERATE(ZapMode::kNoise, ZapMode::kZero, ZapMode::kPhaseKept);
    const bool gaps = GENERATE(true, false);
    // Power-of-two, odd 7-smooth (real Nyquist only for even n), and
    // non-7-smooth (padded to an even 7-smooth FFT length on both CPU and GPU).
    const SizeType n = GENERATE(SizeType{1} << 19U, SizeType{531'441},
                                (SizeType{1} << 19U) + 101);
    const auto raw   = lines_and_gaps(n, 51, gaps);
    PreprocessOptions opt;
    opt.zap_mode     = mode;
    opt.zap_periodic = true;
    opt.zap_sigma    = 7.0;
    opt.birdies      = {{.freq = 37.1, .width = 0.5},
                        {.freq = 300.0, .width = 2.0},
                        {.freq = 444.4, .width = 0.0}};
    const auto cpu   = run(raw, opt, 2);
    const auto gpu   = run_cuda(raw, opt);
    REQUIRE(cpu.rep.n_zapped > 0);
    REQUIRE((cpu.rep.n_masked > 0) == gaps);
    require_close_zap(cpu, gpu);
    REQUIRE(tone_amplitude(gpu.e, 211.3) < 0.02);
    // Deterministic: a second GPU run gives the same bits.
    const auto again = run_cuda(raw, opt);
    REQUIRE(again.e == gpu.e);
    REQUIRE(again.v == gpu.v);
}

TEST_CASE("preprocess: CUDA zap variants", "[io][preprocess][cuda][zap]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("CUDA backend not available");
    }
    const auto raw = lines_and_gaps(1U << 18U, 52, true);
    SECTION("birdies only, seeded fill") {
        PreprocessOptions opt;
        opt.birdies  = {{.freq = 211.3, .width = 1.0}};
        opt.zap_seed = 99;
        require_close_zap(run(raw, opt, 2), run_cuda(raw, opt));
    }
    SECTION("threshold only, narrow whitening (one-bin blocks)") {
        PreprocessOptions opt;
        opt.zap_periodic    = true;
        opt.zap_whiten_bins = 8;
        const auto gpu      = run_cuda(raw, opt);
        require_close_zap(run(raw, opt, 2), gpu);
        REQUIRE(tone_amplitude(gpu.e, 211.3) < 0.02);
    }
    SECTION("nothing above the threshold") {
        const auto noise = white(1U << 18U, 53);
        PreprocessOptions opt;
        opt.zap_periodic = true;
        const auto gpu   = run_cuda(noise, opt);
        REQUIRE(gpu.rep.n_zapped == 0);
        // No zap: the robust passes alone, as bit-identical as without it.
        require_same(run(noise, opt, 1), gpu);
    }
}

TEST_CASE("preprocess: a one-sample last block does not set the edge baseline",
          "[io][preprocess]") {
    // 2^16 + 1 samples leave a last block of one sample. On its own it is
    // too noisy to anchor the reflection of the running median at the edge,
    // so the baseline must not depend on it.
    for (unsigned seed = 37; seed < 45; ++seed) {
        auto raw     = white((1U << 16U) + 1, seed);
        raw.back()   = 3.0F;
        const auto a = run(raw);
        raw.back()   = -3.0F;
        const auto b = run(raw);
        REQUIRE(a.rep.block_mu == b.rep.block_mu);
    }
}

TEST_CASE("timeseries preprocess runs in place", "[io][preprocess]") {
    const auto raw = white(50'000, 21);
    loki::io::TimeSeries ts(raw, std::vector<float>(raw.size(), 1.0F), kTsamp);
    const auto rep = ts.preprocess({}, loki::Exec::cpu(2));
    const auto ref = run(raw);
    REQUIRE(rep.n_masked == ref.rep.n_masked);
    REQUIRE(std::ranges::equal(ts.get_ts_e(), ref.e));
    REQUIRE(std::ranges::equal(ts.get_ts_v(), ref.v));
}

TEST_CASE("preprocess: small zap_whiten_bins whitens and zaps periodic RFI",
          "[io][preprocess]") {
    const SizeType n   = 1U << 18U;
    auto raw           = white(n, 41);
    const double f_zap = 13107.0 / (static_cast<double>(n) * kTsamp);
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            0.5 * std::sin(2.0 * std::numbers::pi * f_zap * t));
    }
    REQUIRE(tone_amplitude(run(raw).e, f_zap) > 0.2);
    PreprocessOptions opt;
    opt.zap_periodic    = true;
    opt.zap_whiten_bins = 8;
    for (const auto mode : {loki::io::ZapMode::kZero, loki::io::ZapMode::kNoise,
                            loki::io::ZapMode::kPhaseKept}) {
        opt.zap_mode = mode;
        const auto o = run(raw, opt, 2);
        require_contract(o);
        REQUIRE(o.rep.n_zapped >= 1);
        REQUIRE(tone_amplitude(o.e, f_zap) < 0.02);
        REQUIRE_FALSE(o.rep.zap_bands.empty());
    }
}

TEST_CASE("preprocess: read_birdies_file parses peasoup, PRESTO .birds, and "
          ".zaplist",
          "[io][preprocess]") {
    const loki::test::TempDir dir("loki-birdies-file");
    const auto birds = dir.path() / "lines.birds";
    {
        std::ofstream out(birds);
        out << "# freq width n_harmonics grow bary\n"
            << "\n"
            << "50.0 1e-3            # mains single\n"
            << "12.5 0.01 4 1        # growing width\n"
            << "30.0 0.005 2 false\n"
            << "28.76 0.1 2 0 0      # five columns, topocentric\n"
            << "60.0 0.05 2 1 1      # barycentric: skipped\n"
            << "P J0000+0000 5       # pulsar line: skipped\n";
    }
    const auto parsed = loki::io::read_birdies_file(birds);
    REQUIRE(parsed.size() == 4);
    CHECK(parsed[0].freq == 50.0);
    CHECK(parsed[0].width == 1e-3);
    CHECK(parsed[0].harmonics == 1);
    CHECK_FALSE(parsed[0].width_grows);
    CHECK(parsed[1].harmonics == 4);
    CHECK(parsed[1].width_grows);
    CHECK(parsed[2].harmonics == 2);
    CHECK_FALSE(parsed[2].width_grows);
    CHECK(parsed[3].freq == 28.76);
    CHECK(parsed[3].harmonics == 2);
    CHECK_FALSE(parsed[3].width_grows);

    // PRESTO .zaplist: centre and full width; "B" lines are barycentric.
    const auto zaplist = dir.path() / "obs.zaplist";
    {
        std::ofstream out(zaplist);
        out << "# freq width\n"
            << "50.0 0.2\n"
            << "100.0 1.0\n"
            << "B 123.4 0.1\n"
            << "B60.0 0.05\n";
    }
    const auto zapped = loki::io::read_birdies_file(zaplist);
    REQUIRE(zapped.size() == 2);
    CHECK_THAT(zapped[0].freq, WithinAbs(50.0, 1e-12));
    CHECK_THAT(zapped[0].width, WithinAbs(0.2, 1e-12));
    CHECK(zapped[0].harmonics == 1);
    CHECK_THAT(zapped[1].freq, WithinAbs(100.0, 1e-12));
    CHECK_THAT(zapped[1].width, WithinAbs(1.0, 1e-12));

    const auto empty = dir.path() / "empty.txt";
    {
        std::ofstream out(empty);
        out << "# empty birdies file\n\n";
    }
    REQUIRE(loki::io::read_birdies_file(empty).empty());

    REQUIRE_THROWS_AS(loki::io::read_birdies_file(dir.path() / "missing.txt"),
                      std::runtime_error);
    const auto require_bad = [&](const std::string& name,
                                 const std::string& text) {
        const auto bad = dir.path() / name;
        {
            std::ofstream out(bad);
            out << text;
        }
        REQUIRE_THROWS_AS(loki::io::read_birdies_file(bad),
                          std::invalid_argument);
    };
    require_bad("negative.txt", "50.0 -0.1\n");
    // PRESTO zaps nothing for 0 harmonics; up to Nyquist is a config setting.
    require_bad("zero_harmonics.birds", "54.1667 0.002 0\n");
    require_bad("extra.zaplist", "50.0 0.2 3\n");
    require_bad("six.birds", "50.0 0.2 3 0 0 1\n");
}

TEST_CASE("preprocess: a relative birdies_file is read beside its "
          "configuration file",
          "[io][preprocess][config]") {
    const loki::test::TempDir dir("loki-birdies-relative");
    const auto cfg_dir = dir.path() / "cfg";
    std::filesystem::create_directories(cfg_dir);
    {
        std::ofstream out(cfg_dir / "lines.birds");
        out << "50.0 0.1 2\n";
    }
    const auto toml_path = cfg_dir / "search.toml";
    {
        std::ofstream out(toml_path);
        out << "[search]\n"
            << "f_min = 100.0\n"
            << "f_max = 200.0\n"
            << "[preprocessing]\n"
            << "birdies_file = \"lines.birds\"\n";
    }
    const auto cfg = loki::search::FFATomlConfig::load(toml_path);
    REQUIRE(cfg.birdies_file.has_value());
    CHECK(std::filesystem::path(*cfg.birdies_file) == cfg_dir / "lines.birds");
    const auto opts = cfg.to_preprocess_options();
    REQUIRE(opts.birdies.size() == 1);
    CHECK(opts.birdies[0].harmonics == 2);
}

TEST_CASE("preprocess: harmonic birdies zap all requested harmonics on CPU and "
          "CUDA",
          "[io][preprocess][zap]") {
    const SizeType n = 1U << 17U;
    auto raw         = white(n, 77);
    const double f0  = 60.0; // Nyquist = 500 Hz -> 8 harmonics up to 480 Hz
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        for (int k = 1; k <= 4; ++k) {
            raw[i] += static_cast<float>(
                0.35 * std::sin(2.0 * std::numbers::pi * (k * f0) * t));
        }
    }
    PreprocessOptions opt;
    opt.zap_mode = loki::io::ZapMode::kZero;
    opt.birdies  = {{.freq = f0, .width = 0.05, .harmonics = 0}};

    const auto cpu = run(raw, opt, 1);
    require_contract(cpu);
    for (int k = 1; k <= 4; ++k) {
        CHECK(tone_amplitude(cpu.e, k * f0) < 0.02);
    }
    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto gpu = run_cuda(raw, opt);
        require_close_zap(cpu, gpu);
        for (int k = 1; k <= 4; ++k) {
            CHECK(tone_amplitude(gpu.e, k * f0) < 0.02);
        }
    }
}

namespace {

/// White noise plus a random walk (red noise with alpha = 2) of step @p step.
std::vector<float> walk(SizeType n, unsigned seed, double step) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<float> x(n);
    double w = 0.0;
    for (auto& v : x) {
        w += step * nd(rng);
        v = static_cast<float>(nd(rng) + w);
    }
    return x;
}

PreprocessOptions red_noise_options() {
    PreprocessOptions o;
    o.filter_window = 100.0;
    o.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
    return o;
}

} // namespace

TEST_CASE("preprocess: red_noise is off by default", "[io][preprocess]") {
    const auto raw = walk(1U << 16U, 3, 0.05);
    PreprocessOptions o;
    o.filter_window = 100.0;
    const auto a    = run(raw, o, 1);
    REQUIRE_FALSE(a.rep.red_noise.has_value());
    o.red_noise_gate_threshold = 3.0; // inert while red_noise is off
    const auto b               = run(raw, o, 1);
    REQUIRE(a.e == b.e);
    REQUIRE(a.v == b.v);
}

TEST_CASE("preprocess: red_noise leaves white noise alone",
          "[io][preprocess][rednoise]") {
    using Status   = PreprocessReport::RedNoise::Status;
    const auto raw = white(1U << 18U, 41);
    const auto out = run(raw, red_noise_options(), 1);
    require_contract(out);
    REQUIRE(out.rep.red_noise.has_value());
    const auto& rn = *out.rep.red_noise;
    CHECK(rn.status == Status::kGateClosed);
    CHECK(rn.gate_threshold > 0.0);
    CHECK(rn.gate_stat < rn.gate_threshold);
    CHECK(rn.dec_block == 4);
    // Unit weights and few samples lost on clean white noise.
    CHECK_THAT(median(out.v), WithinRel(1.0, 1e-2));
    CHECK(out.rep.zero_weight_fraction() < 0.01);
}

TEST_CASE("preprocess: red_noise whitens power-law red noise",
          "[io][preprocess][rednoise]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 18U;
    const auto raw   = walk(n, 42, 0.05);
    const auto off   = run(
        raw,
        [] {
            PreprocessOptions o;
            o.filter_window = 100.0;
            return o;
        }(),
        1);
    const auto on = run(raw, red_noise_options(), 1);
    require_contract(on);
    const auto& rn = *on.rep.red_noise;
    REQUIRE(rn.status == Status::kWhitened);
    CHECK_THAT(rn.model.alpha, WithinAbs(2.0, 0.3));
    CHECK(rn.design_error < 0.02);
    // The red wander no longer trips the bad-block flags.
    CHECK(on.rep.zero_weight_fraction() < 0.02);
    CHECK(on.rep.zero_weight_fraction() <= off.rep.zero_weight_fraction());
    // A fold at a slow trial period is back to unit noise.
    double s2             = 0.0;
    constexpr int kTrials = 32;
    for (int j = 0; j < kTrials; ++j) {
        const double s = pulse_snr(on, 3000.0 * (1.0 + (0.011 * j)), 64, 8);
        s2 += s * s;
    }
    CHECK(std::sqrt(s2 / kTrials) < 1.5);
}

TEST_CASE("preprocess: red_noise options are validated", "[io][preprocess]") {
    const auto raw = white(4096, 5);
    auto o         = red_noise_options();
    o.zap_periodic = true;
    o.birdies      = {{.freq = 50.0, .width = 0.2, .harmonics = 0}};
    REQUIRE_NOTHROW(o.validate());
    o            = red_noise_options();
    o.gain_model = GainModel::kMultiplicative;
    REQUIRE_THROWS_AS(run(raw, o, 1), std::invalid_argument);
    o                 = red_noise_options();
    o.red_noise_model = loki::io::PsdModel{.f_knee = -1.0, .alpha = 2.0};
    REQUIRE_THROWS_AS(run(raw, o, 1), std::invalid_argument);
    o                          = red_noise_options();
    o.red_noise_gate_threshold = 0.0;
    REQUIRE_THROWS_AS(run(raw, o, 1), std::invalid_argument);
}

TEST_CASE("preprocess: red_noise geometry without a gate entry is reported",
          "[io][preprocess][rednoise]") {
    using Status   = PreprocessReport::RedNoise::Status;
    const auto raw = walk(100000, 7, 0.05);
    const auto out = run(raw, red_noise_options(), 1);
    require_contract(out);
    CHECK(out.rep.red_noise->status == Status::kGateUnavailable);
    // With an explicit threshold the same series is whitened.
    auto o                     = red_noise_options();
    o.red_noise_gate_threshold = 20.0;
    CHECK(run(raw, o, 1).rep.red_noise->status == Status::kWhitened);
}

TEST_CASE("preprocess: red_noise agrees on CPU and CUDA",
          "[io][preprocess][rednoise]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("no CUDA backend");
    }
    auto raw = walk(1U << 18U, 12, 0.05);
    // An RFI burst and spikes for the first pass and the flags.
    for (SizeType i = 100000; i < 100300; ++i) {
        raw[i] += 20.0F * static_cast<float>((i % 7) - 3);
    }
    for (SizeType i = 5000; i < raw.size(); i += 9973) {
        raw[i] += 15.0F;
    }
    for (const bool red : {true, false}) {
        using Status   = PreprocessReport::RedNoise::Status;
        const auto x   = red ? raw : white(1U << 18U, 13);
        const auto cpu = run(x, red_noise_options(), 1);
        const auto gpu = run_cuda(x, red_noise_options());
        const auto& rc = *cpu.rep.red_noise;
        const auto& rg = *gpu.rep.red_noise;
        REQUIRE(rc.status == (red ? Status::kWhitened : Status::kGateClosed));
        REQUIRE(rc.status == rg.status);
        CHECK_THAT(rg.model.alpha, WithinAbs(rc.model.alpha, 1e-5));
        CHECK_THAT(rg.model.f_knee, WithinRel(rc.model.f_knee, 1e-5));
        // Both backends run the same device/host block stages and chunked scan.
        double d2      = 0.0;
        double n2      = 0.0;
        SizeType flips = 0;
        for (SizeType i = 0; i < x.size(); ++i) {
            flips += (cpu.v[i] == 0.0F) != (gpu.v[i] == 0.0F) ? 1 : 0;
            const double d = static_cast<double>(gpu.e[i]) - cpu.e[i];
            d2 += d * d;
            n2 += static_cast<double>(cpu.e[i]) * cpu.e[i];
        }
        UNSCOPED_INFO("red " << red << " rel rms " << std::sqrt(d2 / n2)
                             << " mask flips " << flips);
        CHECK(flips == 0);
        CHECK(std::sqrt(d2 / n2) < 1e-6);
    }
}

namespace {

/// White noise of @p sigma counts about @p mean, rounded to whole counts.
std::vector<float>
counts(SizeType n, unsigned seed, double sigma, double mean) {
    auto x = white(n, seed, sigma);
    for (auto& v : x) {
        v = std::nearbyint(v + static_cast<float>(mean));
    }
    return x;
}

double std_u(const Out& o) {
    double s2  = 0.0;
    SizeType c = 0;
    for (SizeType i = 0; i < o.e.size(); ++i) {
        if (o.v[i] > 0.0F) {
            const double u = o.e[i] / std::sqrt(static_cast<double>(o.v[i]));
            s2 += u * u;
            ++c;
        }
    }
    return std::sqrt(s2 / static_cast<double>(c));
}

} // namespace

TEST_CASE("preprocess: quantised input is detected and calibrated",
          "[io][preprocess][quantisation]") {
    const auto raw = counts(1U << 18U, 51, 1.8, 100.5);
    PreprocessOptions o;
    o.filter_window = 20.0;
    const auto aut  = run(raw, o, 1);
    CHECK(aut.rep.quantisation_step == 1.0);
    CHECK_THAT(std_u(aut), WithinAbs(1.0, 0.03));
    CHECK(aut.rep.zero_weight_fraction() < 0.01);
    CHECK_THAT(aut.rep.global_scale, WithinRel(1.8, 0.03));
    // Without it the whole-count medians mis-scale the series.
    o.quantisation = loki::io::QuantisationMode::kOff;
    const auto off = run(raw, o, 1);
    CHECK(off.rep.quantisation_step == 0.0);
    CHECK(std::abs(std_u(off) - 1.0) > 0.1);
}

TEST_CASE("preprocess: quantised white noise keeps the red-noise gate closed",
          "[io][preprocess][quantisation][rednoise]") {
    using Status               = PreprocessReport::RedNoise::Status;
    const auto raw             = counts(1U << 18U, 52, 1.8, 40.0);
    auto o                     = red_noise_options();
    o.red_noise_gate_threshold = 18.0;
    const auto out             = run(raw, o, 1);
    CHECK(out.rep.quantisation_step == 1.0);
    CHECK(out.rep.red_noise->status == Status::kGateClosed);
    CHECK_THAT(std_u(out), WithinAbs(1.0, 0.03));
}

TEST_CASE("preprocess: continuous input ignores quantisation handling",
          "[io][preprocess][quantisation]") {
    PreprocessOptions o;
    o.filter_window  = 20.0;
    auto off         = o;
    off.quantisation = loki::io::QuantisationMode::kOff;
    // Continuous noise, and a fine lattice (1/64 against sigma 836).
    auto fine = white(1U << 17U, 54, 836.0);
    for (auto& v : fine) {
        v = std::nearbyint(v * 64.0F) / 64.0F;
    }
    for (const auto& raw : {white(1U << 17U, 53, 1.8), fine}) {
        const auto a = run(raw, o, 1);
        const auto b = run(raw, off, 1);
        CHECK(a.rep.quantisation_step == 0.0);
        REQUIRE(a.e == b.e);
        REQUIRE(a.v == b.v);
    }
    // A half-count lattice is found with its step.
    auto half = white(1U << 17U, 55, 0.9);
    for (auto& v : half) {
        v = std::nearbyint(2.0F * (v + 10.1F)) / 2.0F;
    }
    CHECK(run(half, o, 1).rep.quantisation_step == 0.5);
}

TEST_CASE("preprocess: quantised input agrees on CPU and CUDA",
          "[io][preprocess][quantisation]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("no CUDA backend");
    }
    const auto raw = counts(1U << 18U, 56, 1.4, 100.5);
    PreprocessOptions o;
    o.filter_window = 20.0;
    const auto cpu  = run(raw, o, 1);
    const auto gpu  = run_cuda(raw, o);
    REQUIRE(gpu.rep.quantisation_step == cpu.rep.quantisation_step);
    require_same(cpu, gpu);
}

TEST_CASE("preprocess: quantised output has no dither residual and survives "
          "large spikes",
          "[io][preprocess][quantisation]") {
    auto raw = counts(1U << 16U, 57, 1.4, 100.5);
    // Single-block baseline/variance: identical integer inputs must map to
    // identical output bits (zero dither leakage or round-trip roundoff).
    PreprocessOptions o;
    o.filter_window = 0.0;
    o.window_blocks = 1;
    o.block_scales.clear();
    const auto out = run(raw, o, 1);
    REQUIRE(out.rep.quantisation_step == 1.0);
    std::optional<std::uint32_t> ref_bits;
    SizeType checked = 0;
    for (SizeType i = 0; i < raw.size(); ++i) {
        if (raw[i] == 100.0F && out.v[i] > 0.0F) {
            const auto bits = std::bit_cast<std::uint32_t>(out.e[i]);
            if (!ref_bits) {
                ref_bits = bits;
            } else {
                REQUIRE(bits == *ref_bits);
            }
            ++checked;
        }
    }
    CHECK(checked > 1000);

    // A single huge RFI spike must not blind 8-bit lattice detection.
    raw[1024] = 1e6F;
    PreprocessOptions spk_opt;
    spk_opt.filter_window = 20.0;
    const auto spk        = run(raw, spk_opt, 1);
    CHECK(spk.rep.quantisation_step == 1.0);
}

TEST_CASE("preprocess: red_noise gate rejects slow wide pulsar on CPU and CUDA",
          "[io][preprocess][rednoise]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 19U;
    auto raw         = white(n, 71);
    const double f0  = 0.2;
    const double d   = 0.15;
    const double sig = d / 4.29193;
    std::vector<double> pulse(n);
    double p2 = 0.0;
    for (SizeType i = 0; i < n; ++i) {
        const double ph =
            std::fmod((static_cast<double>(i) * kTsamp * f0) + 0.3, 1.0);
        const double dp = std::fmod(ph, 1.0) - 0.5;
        pulse[i]        = std::exp(-0.5 * (dp / sig) * (dp / sig));
        p2 += pulse[i] * pulse[i];
    }
    const double scale = 40.0 / std::sqrt(p2);
    for (SizeType i = 0; i < n; ++i) {
        raw[i] += static_cast<float>(scale * pulse[i]);
    }
    const auto opt = red_noise_options();
    const auto cpu = run(raw, opt, 1);
    require_contract(cpu);
    REQUIRE(cpu.rep.red_noise.has_value());
    CHECK(cpu.rep.red_noise->gate_stat > cpu.rep.red_noise->gate_threshold);
    CHECK(cpu.rep.red_noise->status == Status::kGateClosed);
    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto gpu = run_cuda(raw, opt);
        REQUIRE(gpu.rep.red_noise.has_value());
        CHECK(gpu.rep.red_noise->gate_stat > gpu.rep.red_noise->gate_threshold);
        CHECK(gpu.rep.red_noise->status == Status::kGateClosed);
        double d2      = 0.0;
        double n2      = 0.0;
        SizeType flips = 0;
        for (SizeType i = 0; i < n; ++i) {
            flips += (cpu.v[i] == 0.0F) != (gpu.v[i] == 0.0F) ? 1 : 0;
            const double diff = static_cast<double>(gpu.e[i]) - cpu.e[i];
            d2 += diff * diff;
            n2 += static_cast<double>(cpu.e[i]) * cpu.e[i];
        }
        CHECK(flips == 0);
        CHECK(std::sqrt(d2 / n2) < 1e-6);
    }
}

TEST_CASE("preprocess: red_noise gate rejects shallow spectral tilt",
          "[io][preprocess][rednoise]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 19U;
    const auto w     = white(n + 1, 81);
    std::vector<float> raw(n);
    // Shallow low-to-high spectral tilt that exceeds G0 but has no red slope.
    for (SizeType i = 0; i < n; ++i) {
        raw[i] = w[i + 1] + (0.025F * w[i]);
    }
    const auto out = run(raw, red_noise_options(), 1);
    require_contract(out);
    REQUIRE(out.rep.red_noise.has_value());
    CHECK(out.rep.red_noise->gate_stat > out.rep.red_noise->gate_threshold);
    CHECK(out.rep.red_noise->status != Status::kWhitened);
}

TEST_CASE("preprocess: red_noise gate_table_version reflects threshold source",
          "[io][preprocess][rednoise]") {
    using Status = PreprocessReport::RedNoise::Status;
    const auto w = white(1U << 18U, 91);
    const auto r = walk(1U << 18U, 92, 0.05);

    const auto out_w = run(w, red_noise_options(), 1);
    REQUIRE(out_w.rep.red_noise.has_value());
    CHECK(out_w.rep.red_noise->status == Status::kGateClosed);
    CHECK_FALSE(out_w.rep.red_noise->gate_table_version.empty());

    const auto out_r = run(r, red_noise_options(), 1);
    REQUIRE(out_r.rep.red_noise.has_value());
    CHECK(out_r.rep.red_noise->status == Status::kWhitened);
    CHECK(out_r.rep.red_noise->gate_table_version ==
          out_w.rep.red_noise->gate_table_version);

    auto o_manual                     = red_noise_options();
    o_manual.red_noise_gate_threshold = 20.0;
    const auto out_m                  = run(w, o_manual, 1);
    REQUIRE(out_m.rep.red_noise.has_value());
    CHECK(out_m.rep.red_noise->gate_table_version.empty());

    auto o_model            = red_noise_options();
    o_model.red_noise_model = loki::io::PsdModel{.f_knee = 1.0, .alpha = 2.0};
    const auto out_mod      = run(w, o_model, 1);
    REQUIRE(out_mod.rep.red_noise.has_value());
    CHECK(out_mod.rep.red_noise->gate_table_version.empty());

    const auto out_unavail =
        run(walk(100000, 93, 0.05), red_noise_options(), 1);
    REQUIRE(out_unavail.rep.red_noise.has_value());
    CHECK(out_unavail.rep.red_noise->status == Status::kGateUnavailable);
    CHECK(out_unavail.rep.red_noise->gate_table_version.empty());
}

TEST_CASE("preprocess: red_noise stays closed on white noise with scattered "
          "clips on CPU and CUDA",
          "[io][preprocess][rednoise]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 19U;
    auto raw         = white(n, 97);
    std::mt19937_64 rng(98);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    for (SizeType i = 0; i < n; ++i) {
        if (ud(rng) < 0.03) {
            raw[i] += (ud(rng) < 0.5 ? 12.0F : -12.0F);
        }
    }
    const auto opt = red_noise_options();
    const auto cpu = run(raw, opt, 1);
    require_contract(cpu);
    REQUIRE(cpu.rep.red_noise.has_value());
    CHECK(cpu.rep.red_noise->n_first_pass > 10000);
    CHECK_FALSE(cpu.rep.red_noise->gate_table_version.empty());
    CHECK(cpu.rep.red_noise->status == Status::kGateClosed);
    CHECK(cpu.rep.red_noise->gate_stat < cpu.rep.red_noise->gate_threshold);
    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto gpu = run_cuda(raw, opt);
        REQUIRE(gpu.rep.red_noise.has_value());
        CHECK(gpu.rep.red_noise->status == Status::kGateClosed);
        CHECK(gpu.rep.red_noise->gate_table_version ==
              cpu.rep.red_noise->gate_table_version);
        CHECK_THAT(gpu.rep.red_noise->gate_stat,
                   WithinAbs(cpu.rep.red_noise->gate_stat, 1e-2));
    }
}

TEST_CASE("preprocess: red_noise combines with birdies on CPU and CUDA",
          "[io][preprocess][rednoise][zap]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 18U;
    auto raw         = walk(n, 101, 0.05);
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            0.8 * std::sin(2.0 * std::numbers::pi * 50.0 * t));
    }
    // Include a short RFI burst so gap-aware zapping on the first-pass mask
    // runs.
    for (SizeType i = 90000; i < 90400; ++i) {
        raw[i] += 20.0F * static_cast<float>((i % 7) - 3);
    }
    auto opt    = red_noise_options();
    opt.birdies = {{.freq = 50.0, .width = 0.2, .harmonics = 0}};

    const auto cpu = run(raw, opt, 1);
    require_contract(cpu);
    REQUIRE(cpu.rep.red_noise.has_value());
    REQUIRE(cpu.rep.red_noise->status == Status::kWhitened);
    REQUIRE(cpu.rep.n_zapped > 0);
    REQUIRE_FALSE(cpu.rep.zap_bands.empty());
    CHECK(tone_amplitude(cpu.e, 50.0) < 0.02);

    // Baseline stays frozen: slow-band fold null std stays near 1 (no 5-9x
    // blowup).
    double s2             = 0.0;
    constexpr int kTrials = 24;
    for (int j = 0; j < kTrials; ++j) {
        const double s = pulse_snr(cpu, 3000.0 * (1.0 + (0.011 * j)), 64, 8);
        s2 += s * s;
    }
    const double rms_fold = std::sqrt(s2 / kTrials);
    CHECK(rms_fold > 0.5);
    CHECK(rms_fold < 1.5);

    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto gpu = run_cuda(raw, opt);
        REQUIRE(gpu.rep.red_noise.has_value());
        REQUIRE(gpu.rep.red_noise->status == Status::kWhitened);
        CHECK(tone_amplitude(gpu.e, 50.0) < 0.02);
        require_close_zap(cpu, gpu);
    }
}

TEST_CASE("preprocess: red_noise combines with zap_periodic on CPU and CUDA",
          "[io][preprocess][rednoise][zap]") {
    using Status     = PreprocessReport::RedNoise::Status;
    const SizeType n = 1U << 18U;
    auto raw         = walk(n, 102, 0.05);
    for (SizeType i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTsamp;
        raw[i] += static_cast<float>(
            0.5 * std::sin(2.0 * std::numbers::pi * 123.4 * t));
    }
    auto opt         = red_noise_options();
    opt.zap_periodic = true;
    opt.zap_sigma    = 7.0;

    const auto cpu = run(raw, opt, 1);
    require_contract(cpu);
    REQUIRE(cpu.rep.red_noise.has_value());
    REQUIRE(cpu.rep.red_noise->status == Status::kWhitened);
    REQUIRE(cpu.rep.n_zapped > 0);
    REQUIRE_FALSE(cpu.rep.zap_bands.empty());
    CHECK(tone_amplitude(cpu.e, 123.4) < 0.02);

    double s2             = 0.0;
    constexpr int kTrials = 24;
    for (int j = 0; j < kTrials; ++j) {
        const double s = pulse_snr(cpu, 3000.0 * (1.0 + (0.011 * j)), 64, 8);
        s2 += s * s;
    }
    const double rms_fold = std::sqrt(s2 / kTrials);
    CHECK(rms_fold > 0.5);
    CHECK(rms_fold < 1.5);

    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto gpu = run_cuda(raw, opt);
        REQUIRE(gpu.rep.red_noise.has_value());
        REQUIRE(gpu.rep.red_noise->status == Status::kWhitened);
        CHECK(tone_amplitude(gpu.e, 123.4) < 0.02);
        require_close_zap(cpu, gpu);
    }

    // No bins above threshold: z_w (including burst samples) is restored
    // intact.
    auto clean = walk(n, 103, 0.05);
    for (SizeType i = 60000; i < 60300; ++i) {
        clean[i] += 20.0F * static_cast<float>((i % 7) - 3);
    }
    auto opt_nozap          = red_noise_options();
    auto opt_per_hi         = red_noise_options();
    opt_per_hi.zap_periodic = true;
    opt_per_hi.zap_sigma    = 12.0;
    const auto a            = run(clean, opt_nozap, 1);
    const auto b            = run(clean, opt_per_hi, 1);
    REQUIRE(b.rep.n_zapped == 0);
    REQUIRE(a.e == b.e);
    REQUIRE(a.v == b.v);
}

namespace {

/// Synthetic white + power-law red noise (alpha = 2, 3, or 4; f_knee = 2 Hz at
/// dt = 1 ms) with an RFI burst, isolated spikes, and a gap.
std::vector<float>
red_stress_series(SizeType n, unsigned seed, int alpha_kind) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double rho = std::exp(-2.0 * std::numbers::pi * 0.01 * kTsamp);
    const double w_k = 2.0 * std::numbers::pi * 2.0 * kTsamp; // f_knee = 2 Hz
    std::vector<float> x(n);
    double y1 = 0.0;
    double y2 = 0.0;
    // 6-pole pink filter approximation (1/f^0.5 amplitude) for alpha = 3.
    constexpr int kPoles = 6;
    std::array<double, kPoles> poles{};
    std::array<double, kPoles> state{};
    for (int p = 0; p < kPoles; ++p) {
        const double fp = 0.01 * std::pow(4.0, static_cast<double>(p));
        poles[p]        = std::exp(-2.0 * std::numbers::pi * fp * kTsamp);
    }
    for (SizeType i = 0; i < n; ++i) {
        const double w = nd(rng);
        const double g = nd(rng);
        y1             = (rho * y1) + g;
        y2             = (rho * y2) + y1;
        double red     = 0.0;
        if (alpha_kind == 2) {
            red = w_k * y1;
        } else if (alpha_kind == 4) {
            red = w_k * w_k * y2;
        } else {
            double pink = 0.0;
            for (int p = 0; p < kPoles; ++p) {
                state[p] = (poles[p] * state[p]) + y1;
                pink += state[p] * std::pow(2.0, static_cast<double>(p));
            }
            red = 2e-5 * pink;
        }
        x[i] = static_cast<float>(w + red);
    }
    // RFI burst, isolated spikes, and a constant gap for validity-weighted
    // octaves and local_clip / diff_block_medians parity.
    for (SizeType i = n / 4; i < (n / 4) + 400 && i < n; ++i) {
        x[i] += 25.0F * static_cast<float>((i % 7) - 3);
    }
    for (SizeType i = 4096; i < n; i += 8191) {
        x[i] += 18.0F;
    }
    for (SizeType i = n / 2; i < (n / 2) + 350 && i < n; ++i) {
        x[i] = 0.0F;
    }
    return x;
}

/// The red-noise reports of two runs, field by field, bit for bit.
void require_same_red_noise(const PreprocessReport& a,
                            const PreprocessReport& b) {
    REQUIRE(a.red_noise.has_value());
    REQUIRE(b.red_noise.has_value());
    const auto& ra = *a.red_noise;
    const auto& rb = *b.red_noise;
    REQUIRE(ra.status == rb.status);
    CHECK(ra.gate_stat == rb.gate_stat);
    CHECK(ra.gate_threshold == rb.gate_threshold);
    CHECK(ra.gate_table_version == rb.gate_table_version);
    CHECK(ra.model.f_knee == rb.model.f_knee);
    CHECK(ra.model.alpha == rb.model.alpha);
    CHECK(ra.dec_block == rb.dec_block);
    CHECK(ra.f_hp == rb.f_hp);
    CHECK(ra.design_error == rb.design_error);
    CHECK(ra.n_first_pass == rb.n_first_pass);
    CHECK(ra.octave_scale == rb.octave_scale);
    CHECK(ra.octave_var == rb.octave_var);
    CHECK(ra.octave_count == rb.octave_count);
}

/// Red-noise output of the CPU and CUDA engines: identical bits (no zap).
void require_bit_exact(const Out& cpu, const Out& gpu) {
    require_same_red_noise(cpu.rep, gpu.rep);
    REQUIRE(cpu.rep.n_masked == gpu.rep.n_masked);
    REQUIRE(cpu.rep.n_clipped == gpu.rep.n_clipped);
    CHECK(cpu.rep.norm == gpu.rep.norm);
    CHECK(cpu.rep.block_mu == gpu.rep.block_mu);
    CHECK(cpu.rep.block_sigma == gpu.rep.block_sigma);
    SizeType ndiff = 0;
    for (SizeType i = 0; i < cpu.e.size(); ++i) {
        const bool same_e = std::bit_cast<std::uint32_t>(cpu.e[i]) ==
                            std::bit_cast<std::uint32_t>(gpu.e[i]);
        const bool same_v = std::bit_cast<std::uint32_t>(cpu.v[i]) ==
                            std::bit_cast<std::uint32_t>(gpu.v[i]);
        ndiff += same_e && same_v ? 0 : 1;
    }
    CHECK(ndiff == 0);
}

} // namespace

TEST_CASE("preprocess: red_noise CUDA is bit-identical to CPU across alpha "
          "2..4 and "
          "non-power-of-two lengths",
          "[io][preprocess][rednoise]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("no CUDA backend");
    }
    using Status = PreprocessReport::RedNoise::Status;
    struct Case {
        SizeType n;
        double window;
        int alpha;
        unsigned seed;
    };
    const std::array<Case, 5> cases{{
        {.n = 1U << 19U, .window = 20.0, .alpha = 2, .seed = 201},
        {.n = 1U << 19U, .window = 100.0, .alpha = 2, .seed = 202},
        {.n = 1U << 19U, .window = 100.0, .alpha = 3, .seed = 203},
        {.n = 1U << 19U, .window = 100.0, .alpha = 4, .seed = 204},
        {.n = 300003, .window = 20.0, .alpha = 2, .seed = 205},
    }};
    for (const auto& c : cases) {
        const auto raw = red_stress_series(c.n, c.seed, c.alpha);
        PreprocessOptions opt;
        opt.filter_window = c.window;
        opt.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
        const auto cpu    = run(raw, opt, 1);
        const auto gpu    = run_cuda(raw, opt);
        REQUIRE(cpu.rep.red_noise.has_value());
        REQUIRE(gpu.rep.red_noise.has_value());
        const auto& rc = *cpu.rep.red_noise;
        REQUIRE(rc.status == Status::kWhitened);
        UNSCOPED_INFO("n=" << c.n << " W=" << c.window << " alpha=" << c.alpha);
        require_bit_exact(cpu, gpu);
    }
}

TEST_CASE("preprocess: red_noise CUDA is bit-identical to CPU at 2^23 through "
          "the chunked device paths",
          "[io][preprocess][rednoise]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("no CUDA backend");
    }
    using Status = PreprocessReport::RedNoise::Status;
    // At 1 ms the low-pass block is 4 samples: 2^21 blocks exercise large
    // device grids across flag_sums, lowpass_remove and subtract_lowpass.
    const SizeType n = SizeType{1} << 23U;
    const auto raw   = red_stress_series(n, 231, 2);
    PreprocessOptions opt;
    opt.filter_window = 100.0;
    opt.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
    SECTION("red noise only: identical bits") {
        const auto cpu = run(raw, opt, 1);
        const auto gpu = run_cuda(raw, opt);
        REQUIRE(cpu.rep.red_noise.has_value());
        REQUIRE(cpu.rep.red_noise->status == Status::kWhitened);
        REQUIRE(cpu.rep.red_noise->dec_block == 4);
        require_bit_exact(cpu, gpu);
    }
    SECTION("with zap_periodic: identical fit, float-level output (cuFFT)") {
        opt.zap_periodic = true;
        const auto cpu   = run(raw, opt, 1);
        const auto gpu   = run_cuda(raw, opt);
        require_same_red_noise(cpu.rep, gpu.rep);
        require_same(cpu, gpu);
    }
}

TEST_CASE("preprocess: red_noise results do not depend on the thread count",
          "[io][preprocess][rednoise]") {
    using Status = PreprocessReport::RedNoise::Status;
    // An even and an odd length (both median parities) with the burst,
    // spikes and gap of red_stress_series(): every threaded whitening step.
    for (const SizeType n :
         {SizeType{1} << 19U, (SizeType{1} << 19U) + 12'345}) {
        const auto raw = red_stress_series(n, 241, 3);
        PreprocessOptions opt;
        opt.filter_window = 100.0;
        opt.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
        const auto a      = run(raw, opt, 1);
        const auto b      = run(raw, opt, 8);
        REQUIRE(a.rep.red_noise.has_value());
        REQUIRE(a.rep.red_noise->status == Status::kWhitened);
        UNSCOPED_INFO("n=" << n);
        require_bit_exact(a, b);
    }
}

TEST_CASE("preprocess: red_noise reports each bypass status on CPU and CUDA",
          "[io][preprocess][rednoise]") {
    using Status      = PreprocessReport::RedNoise::Status;
    const auto raw    = white(SizeType{1} << 18U, 77);
    const bool cuda   = loki::is_available(loki::Backend::kCUDA);
    const auto expect = [&](const PreprocessOptions& o, double tsamp,
                            SizeType n, Status want) {
        const std::vector<float> x(
            raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(n));
        const auto cpu = run(x, o, 1, tsamp);
        REQUIRE(cpu.rep.red_noise.has_value());
        CHECK(cpu.rep.red_noise->status == want);
        if (cuda) {
            const auto gpu = run_cuda(x, o, tsamp);
            require_same_red_noise(cpu.rep, gpu.rep);
        }
    };
    PreprocessOptions opt;
    opt.filter_window = 20.0;
    opt.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
    const SizeType n  = raw.size();
    SECTION("sample rate below the low-pass grid: insufficient data") {
        expect(opt, 0.01, n, Status::kInsufficientData);
    }
    SECTION("11 octaves (W = 10 s at 1 ms): no gate threshold") {
        auto o          = opt;
        o.filter_window = 10.0;
        expect(o, kTsamp, n, Status::kGateUnavailable);
    }
    SECTION("series shorter than the gate table: no gate threshold") {
        expect(opt, kTsamp, 5000, Status::kGateUnavailable);
    }
    SECTION("model slope outside the guard: bound guard") {
        auto o            = opt;
        o.red_noise_model = loki::io::PsdModel{.f_knee = 2.0, .alpha = 0.4};
        expect(o, kTsamp, n, Status::kBoundGuard);
    }
    SECTION("knee next to the block Nyquist: low-pass design fails") {
        auto o            = opt;
        o.red_noise_model = loki::io::PsdModel{.f_knee = 120.0, .alpha = 3.0};
        expect(o, kTsamp, n, Status::kDesignFailed);
    }
}

TEST_CASE("preprocess: quantised red_noise matches bit for bit on CPU and CUDA",
          "[io][preprocess][rednoise][quantisation]") {
    if (!loki::is_available(loki::Backend::kCUDA)) {
        SKIP("no CUDA backend");
    }
    auto red = red_stress_series(SizeType{1} << 19U, 58, 2);
    for (auto& v : red) {
        v = std::nearbyint(v);
    }
    PreprocessOptions ro;
    ro.filter_window = 20.0;
    ro.red_noise     = loki::io::RedNoiseMode::kPowerLaw;
    const auto cpu   = run(red, ro, 1);
    const auto gpu   = run_cuda(red, ro);
    REQUIRE(cpu.rep.quantisation_step == 1.0);
    REQUIRE(gpu.rep.quantisation_step == 1.0);
    REQUIRE(cpu.rep.red_noise.has_value());
    REQUIRE(cpu.rep.red_noise->status ==
            PreprocessReport::RedNoise::Status::kWhitened);
    require_bit_exact(cpu, gpu);
}

// CPU / GPU parity of the block-level steps of the robust preprocessing
// (RobustStages, lib/io/preprocess_robust.hpp): every step must give the
// same bits on both backends, holes and edges included.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"

#include "lib/io/lowpass_scan.hpp"
#include "lib/io/preprocess_engine.hpp"
#include "lib/io/preprocess_robust.hpp"
#include "lib/io/rednoise.hpp"

using loki::Backend;
using loki::SizeType;
using namespace loki::io::
    detail; // NOLINT(google-build-using-namespace): internal test helpers

namespace {

/// Hole patterns of a usable mask of nb blocks.
std::vector<std::uint8_t>
holes(SizeType nb, int pattern, std::mt19937_64& rng) {
    std::vector<std::uint8_t> u(nb, 1U);
    std::bernoulli_distribution miss(0.3);
    switch (pattern) {
    case 0: // all usable
        break;
    case 1: // scattered
        for (auto& v : u) {
            v = miss(rng) ? 0U : 1U;
        }
        break;
    case 2: // long gaps, leading and trailing
        for (SizeType b = 0; b < nb; ++b) {
            const bool gap =
                b < nb / 7 || (b > nb / 3 && b < nb / 2) || b + (nb / 9) >= nb;
            u[b] = gap ? 0U : 1U;
        }
        break;
    default: // a single usable block
        std::ranges::fill(u, 0U);
        u[nb / 2] = 1U;
        break;
    }
    if (std::ranges::none_of(u, [](std::uint8_t v) { return v != 0U; })) {
        u[0] = 1U;
    }
    return u;
}

std::vector<float>
normal(SizeType n, float mean, float sd, std::mt19937_64& rng) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (auto& a : v) {
        a = d(rng);
    }
    return v;
}

template <typename T> std::vector<std::uint8_t> bytes(const std::vector<T>& v) {
    std::vector<std::uint8_t> b(v.size() * sizeof(T));
    if (!v.empty()) {
        std::memcpy(b.data(), v.data(), b.size());
    }
    return b;
}

std::vector<std::uint8_t> bytes(std::optional<double> v) {
    return v ? bytes(std::vector<double>{*v}) : std::vector<std::uint8_t>{};
}

struct Pair {
    std::vector<float> series;
    std::vector<float> x;
    std::vector<float> z;
    std::unique_ptr<RobustStages> cpu;
    std::unique_ptr<RobustStages> gpu;
};

Pair make_pair_stages(SizeType n = 64) {
    Pair p;
    p.series.assign(n, 1.0F);
    p.x = p.series;
    p.z.assign(n, 0.0F);
    p.cpu = make_robust_stages_cpu(p.x, p.z, 1, true);
#ifdef LOKI_ENABLE_GPU
    p.gpu = make_robust_stages_gpu(p.series, true);
#endif
    return p;
}

template <typename T> BlockPtr<T> put(RobustStages& s, const std::vector<T>& h);
template <> BlockPtr<float> put(RobustStages& s, const std::vector<float>& h) {
    auto a = s.blocks_f(h.size());
    s.from_host(std::span<const float>(h), *a);
    return a;
}
template <>
BlockPtr<std::uint8_t> put(RobustStages& s,
                           const std::vector<std::uint8_t>& h) {
    auto a = s.blocks_u8(h.size());
    s.from_host(std::span<const std::uint8_t>(h), *a);
    return a;
}
template <>
BlockPtr<double> put(RobustStages& s, const std::vector<double>& h) {
    auto a = s.blocks_d(h.size());
    s.from_host(std::span<const double>(h), *a);
    return a;
}
template <>
BlockPtr<SizeType> put(RobustStages& s, const std::vector<SizeType>& h) {
    auto a = s.blocks_n(h.size());
    s.from_host(std::span<const SizeType>(h), *a);
    return a;
}

/// Runs @p step on both backends and requires the same bytes.
void parity(
    const std::string& what,
    const std::function<std::vector<std::uint8_t>(RobustStages&)>& step) {
    auto p        = make_pair_stages();
    const auto c  = step(*p.cpu);
    const auto g  = step(*p.gpu);
    const bool eq = c == g;
    if (!eq) {
        UNSCOPED_INFO(what);
    }
    CHECK(eq);
}

constexpr std::array<SizeType, 7> kSizes{1, 2, 3, 7, 64, 1001, 40001};

bool gpu_available() { return loki::is_available(Backend::kCUDA); }

} // namespace

TEST_CASE("preprocess stages: element-wise block steps, CPU == GPU",
          "[io][preprocess][stages]") {
    if (!gpu_available()) {
        SKIP("no CUDA device");
    }
    std::mt19937_64 rng(11);
    for (const SizeType nb : kSizes) {
        for (int pat = 0; pat < 4; ++pat) {
            const auto u   = holes(nb, pat, rng);
            auto v         = normal(nb, 0.0F, 1.0F, rng);
            auto var       = normal(nb, 3.0F, 1.0F, rng);
            const auto w   = normal(nb, 1.0F, 0.3F, rng);
            const auto tag = std::to_string(nb) + "/" + std::to_string(pat);
            for (auto& a : var) {
                a = std::abs(a) + 1e-3F;
            }
            v[0] = 0.0F; // a zero white level drops the block
            parity("white_level " + tag, [&](RobustStages& s) {
                auto m  = put(s, v);
                auto uu = put(s, u);
                s.white_level(*m, *uu);
                auto out     = bytes(s.to_host(*m));
                const auto b = bytes(s.to_host(*uu));
                out.insert(out.end(), b.begin(), b.end());
                return out;
            });
            for (const bool sq : {false, true}) {
                parity("floor_values " + tag, [&](RobustStages& s) {
                    auto m = put(s, v);
                    s.floor_values(*m, 0.25F, sq);
                    return bytes(s.to_host(*m));
                });
            }
            parity("multiply " + tag, [&](RobustStages& s) {
                auto a = put(s, var);
                auto b = put(s, w);
                s.multiply(*a, *b);
                return bytes(s.to_host(*a));
            });
            parity("undither_variance " + tag, [&](RobustStages& s) {
                auto a = put(s, var);
                s.undither_variance(*a, 1.7 / 12.0);
                return bytes(s.to_host(*a));
            });
            parity("set_all " + tag, [&](RobustStages& s) {
                auto a = put(s, u);
                s.set_all(*a, 1U);
                return bytes(s.to_host(*a));
            });
            parity("min_value " + tag, [&](RobustStages& s) {
                auto a = put(s, v);
                return bytes(std::vector<float>{s.min_value(*a)});
            });
        }
    }
}

TEST_CASE("preprocess stages: block medians and running means, CPU == GPU",
          "[io][preprocess][stages]") {
    if (!gpu_available()) {
        SKIP("no CUDA device");
    }
    std::mt19937_64 rng(12);
    for (const SizeType nb : kSizes) {
        for (int pat = 0; pat < 4; ++pat) {
            const auto u   = holes(nb, pat, rng);
            const auto v   = normal(nb, 5.0F, 2.0F, rng);
            auto var       = normal(nb, 3.0F, 1.0F, rng);
            const auto mu  = normal(nb, 100.0F, 3.0F, rng);
            const auto tag = std::to_string(nb) + "/" + std::to_string(pat);
            for (auto& a : var) {
                a = std::abs(a) + 1e-3F;
            }
            parity("fill_holes " + tag, [&](RobustStages& s) {
                auto a  = put(s, v);
                auto uu = put(s, u);
                s.fill_holes(*a, *uu);
                return bytes(s.to_host(*a));
            });
            parity("median_where " + tag, [&](RobustStages& s) {
                auto a         = put(s, v);
                auto uu        = put(s, u);
                auto out       = bytes(s.median_where(*a, uu.get()));
                const auto all = bytes(s.median_where(*a, nullptr));
                out.insert(out.end(), all.begin(), all.end());
                return out;
            });
            for (const bool mult : {false, true}) {
                parity("norm_median " + tag, [&](RobustStages& s) {
                    std::vector<float> good(nb);
                    for (SizeType b = 0; b < nb; ++b) {
                        good[b] = u[b] != 0U ? 0.5F : 0.0F;
                    }
                    auto m  = put(s, mu);
                    auto vv = put(s, var);
                    auto g  = put(s, good);
                    return bytes(s.norm_median(*m, *vv, *g, mult));
                });
            }
            // Windows past both ends only on the shorter arrays (the CPU
            // running median costs n k).
            const SizeType k_wide = nb <= 1001 ? (2 * nb) + 1 : 1001;
            for (const SizeType k : {SizeType{1}, SizeType{3}, SizeType{11},
                                     SizeType{101}, k_wide}) {
                const auto kt = tag + " k " + std::to_string(k);
                parity("reflected_running_mean " + kt, [&](RobustStages& s) {
                    auto a   = put(s, v);
                    auto out = s.blocks_f(nb);
                    s.reflected_running_mean(*a, k, *out);
                    return bytes(s.to_host(*out));
                });
                parity("masked_running_mean " + kt, [&](RobustStages& s) {
                    auto a   = put(s, v);
                    auto uu  = put(s, u);
                    auto out = s.blocks_f(nb);
                    s.masked_running_mean(*a, *uu, k, *out);
                    return bytes(s.to_host(*out));
                });
                parity("running_median " + kt, [&](RobustStages& s) {
                    auto a   = put(s, v);
                    auto uu  = put(s, u);
                    auto out = s.blocks_f(nb);
                    s.running_median(*a, *uu, k, *out);
                    return bytes(s.to_host(*out));
                });
            }
        }
    }
}

TEST_CASE("preprocess stages: bad-block decisions, CPU == GPU",
          "[io][preprocess][stages]") {
    if (!gpu_available()) {
        SKIP("no CUDA device");
    }
    std::mt19937_64 rng(13);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (const SizeType nb : kSizes) {
        for (int pat = 0; pat < 4; ++pat) {
            for (const SizeType len : {SizeType{8}, SizeType{326}}) {
                const SizeType n = (nb * len) - (len / 3);
                const BlockGrid g(std::max<SizeType>(n, 1), len);
                const auto u = holes(g.nblocks, pat, rng);
                std::vector<SizeType> cnt(g.nblocks);
                std::vector<double> s1(g.nblocks);
                std::vector<double> s2(g.nblocks);
                for (SizeType b = 0; b < g.nblocks; ++b) {
                    const SizeType l = g.end(b) - g.begin(b);
                    cnt[b]       = u[b] != 0U ? l - (b % 3) : (b % 2) * (l / 4);
                    const auto c = static_cast<double>(cnt[b]);
                    s1[b] = nd(rng) * std::sqrt(c) * (b % 17 == 0 ? 9.0 : 1.0);
                    s2[b] =
                        c * (1.0 + (0.1 * nd(rng))) * (b % 23 == 0 ? 4.0 : 1.0);
                }
                const auto tag = std::to_string(nb) + "/" +
                                 std::to_string(pat) + "/" +
                                 std::to_string(len);
                for (const bool central : {false, true}) {
                    parity(
                        (central ? "central_decisions " : "flag_decisions ") +
                            tag,
                        [&](RobustStages& s) {
                            auto c   = put(s, cnt);
                            auto a   = put(s, s1);
                            auto b   = put(s, s2);
                            auto bad = s.blocks_u8(g.nblocks);
                            if (central) {
                                s.central_decisions(g, *c, *a, *b, 6.0, 0.3,
                                                    *bad);
                            } else {
                                s.flag_decisions(g, *c, *a, *b, 6.0, 0.6, *bad);
                            }
                            return bytes(s.to_host(*bad));
                        });
                }
            }
        }
    }
}

TEST_CASE("preprocess stages: low-pass input with masked runs, CPU == GPU",
          "[io][preprocess][stages]") {
    if (!gpu_available()) {
        SKIP("no CUDA device");
    }
    std::mt19937_64 rng(14);
    constexpr SizeType kB = 64;
    for (const SizeType nbk : {SizeType{3}, SizeType{40}, SizeType{5000}}) {
        for (int pat = 0; pat < 4; ++pat) {
            const SizeType n = (nbk * kB) + 17;
            auto series      = normal(n, 0.0F, 1.0F, rng);
            // Bad half-blocks (scale kB / 2) make runs of blocks without a
            // mean, of every length and at both ends.
            const BlockGrid gm(n, kB / 2);
            const auto keep = holes(gm.nblocks, pat, rng);
            std::vector<std::uint8_t> bad(gm.nblocks);
            for (SizeType b = 0; b < gm.nblocks; ++b) {
                bad[b] = keep[b] != 0U ? 0U : 1U;
            }
            std::vector<float> x_cpu = series;
            std::vector<float> z_cpu(n, 0.0F);
            auto cpu = make_robust_stages_cpu(x_cpu, z_cpu, 1, true);
            std::unique_ptr<RobustStages> gpu;
#ifdef LOKI_ENABLE_GPU
            gpu = make_robust_stages_gpu(series, true);
#endif
            REQUIRE(gpu != nullptr);
            std::vector<std::vector<std::uint8_t>> res;
            for (RobustStages* s : {cpu.get(), gpu.get()}) {
                const BlockGrid grid(n, n);
                auto mu  = s->blocks_f(1);
                auto var = s->blocks_f(1);
                s->floor_values(*var, 1.0F, false);
                s->reset_mask();
                s->whiten(grid, *mu, *var); // z = x
                auto b = put(*s, bad);
                s->mask_blocks(gm, *b);
                auto zb = s->blocks_d(n / kB);
                s->lowpass_input(kB, *zb);
                res.push_back(bytes(s->to_host(*zb)));
            }
            UNSCOPED_INFO("lowpass_input " << nbk << "/" << pat);
            CHECK(res[0] == res[1]);
        }
    }
}

namespace {

/// Block means of a red series: a random walk plus white noise.
std::vector<double> red_blocks(SizeType n, std::mt19937_64& rng) {
    std::normal_distribution<double> d(0.0, 1.0);
    std::vector<double> v(n);
    double walk = 0.0;
    for (auto& a : v) {
        walk += 0.05 * d(rng);
        a = walk + d(rng);
    }
    return v;
}

/// The scan of @p zb on one backend, as bytes.
std::vector<double>
scan_lb(RobustStages& s, const LowpassScan& sc, const std::vector<double>& zb) {
    auto z  = put(s, zb);
    auto lb = s.blocks_d(zb.size());
    s.lowpass_remove(sc, *z, *lb);
    return s.to_host(*lb);
}

/// Block length 64 x 49.152 us, a red power law, the high-pass of a W s
/// window.
struct ScanSetup {
    double dtd{64 * 49.152e-6};
    double f_hp;
    LowpassDesign design;
};

ScanSetup scan_setup(double window) {
    ScanSetup st{.f_hp = 3.0 / window, .design = {}};
    st.design = design_lowpass(st.dtd, {.f_knee = 0.5, .alpha = 3.0}, st.f_hp);
    return st;
}

} // namespace

TEST_CASE("preprocess stages: low-pass scan, CPU == GPU, any thread count",
          "[io][preprocess][stages]") {
    std::mt19937_64 rng(23);
    const auto st = scan_setup(20.0);
    REQUIRE(st.design.ok);
    std::vector<float> x(64, 0.0F);
    std::vector<float> z(64, 0.0F);
    for (const SizeType nbk :
         {SizeType{0}, SizeType{1}, SizeType{2}, SizeType{3}, SizeType{7},
          SizeType{1023}, SizeType{1024}, SizeType{1025}, SizeType{40001},
          SizeType{300000}}) {
        const auto zb = red_blocks(nbk, rng);
        const auto sc = make_lowpass_scan(nbk, st.dtd, st.f_hp, st.design);
        const auto c1 = scan_lb(*make_robust_stages_cpu(x, z, 1, true), sc, zb);
        if (nbk >= 40001) {
            const auto c2 =
                scan_lb(*make_robust_stages_cpu(x, z, 2, true), sc, zb);
            UNSCOPED_INFO("threads 2 nbk " << nbk);
            CHECK(bytes(c2) == bytes(c1));
        }
        if (gpu_available()) {
            auto p       = make_pair_stages();
            const auto g = scan_lb(*p.gpu, sc, zb);
            UNSCOPED_INFO("gpu nbk " << nbk);
            CHECK(bytes(g) == bytes(c1));
        }
    }
    if (gpu_available()) {
        const SizeType nbk = SizeType{1} << 23U;
        const auto zb      = red_blocks(nbk, rng);
        const auto sc      = make_lowpass_scan(nbk, st.dtd, st.f_hp, st.design);
        auto p             = make_pair_stages();
        CHECK(bytes(scan_lb(*p.cpu, sc, zb)) == bytes(scan_lb(*p.gpu, sc, zb)));
    }
}

TEST_CASE("preprocess stages: low-pass scan against the sequential IIR",
          "[io][preprocess][stages]") {
    std::mt19937_64 rng(29);
    std::vector<float> x(64, 0.0F);
    std::vector<float> z(64, 0.0F);
    const SizeType nbk = SizeType{1} << 21U;
    for (const double window : {20.0, 100.0}) {
        const auto st = scan_setup(window);
        REQUIRE(st.design.ok);
        const auto zb = red_blocks(nbk, rng);
        const auto sc = make_lowpass_scan(nbk, st.dtd, st.f_hp, st.design);
        const auto lb = scan_lb(*make_robust_stages_cpu(x, z, 1, true), sc, zb);
        const auto ref = lowpass_remove(zb, st.dtd, st.f_hp, st.design);
        REQUIRE(ref.size() == lb.size());
        double worst = 0.0;
        double rms   = 0.0;
        for (SizeType i = 0; i < nbk; ++i) {
            worst = std::max(worst, std::abs(lb[i] - ref[i]));
            rms += ref[i] * ref[i];
        }
        rms = std::sqrt(rms / static_cast<double>(nbk));
        WARN("W " << window << " s: max |scan - sequential| " << worst
                  << ", rms of the low-pass " << rms);
        CHECK(worst <= 1e-9 * rms);
    }
}

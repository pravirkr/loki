#include "lib/detection/descent_samples.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <omp.h>

#include "loki/common/types.hpp"

#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection::detail {

namespace {

// Floor of a stage's signal score deviation (about 1 for every score), so that
// a z-score stays finite and means the same on another pattern.
constexpr double kMinScoreSd = 0.05;

} // namespace

std::vector<Block>
make_blocks(SizeType nstages, SizeType size, SizeType offset) {
    std::vector<Block> out;
    SizeType lo = 0;
    SizeType hi = size - offset;
    while (lo < nstages) {
        out.push_back({lo, std::min(hi, nstages)});
        lo = hi;
        hi += size;
    }
    return out;
}

SizeType required_trials(double target, SizeType n) {
    return std::clamp<SizeType>(
        static_cast<SizeType>(std::ceil(target * static_cast<double>(n))), 1,
        n);
}

float shift_to_target(std::vector<float>& margins, double target) {
    const SizeType n = margins.size();
    const auto rank  = margins.begin() + static_cast<std::ptrdiff_t>(
                                             n - required_trials(target, n));
    std::ranges::nth_element(margins, rank);
    return std::nextafter(*rank, std::numeric_limits<float>::lowest());
}

SignalSample::SignalSample(const std::vector<float>& stage_major,
                           SizeType nstages,
                           SizeType n)
    : m_nstages(nstages),
      m_n(n),
      m_scores(nstages * n),
      m_mean(nstages),
      m_sd(nstages) {
    // Moments from contiguous stage rows (same summation order over t as a
    // trial-major scan, so bit-identical).
    const auto n_d = static_cast<double>(n);
    for (SizeType s = 0; s < nstages; ++s) {
        const float* src = stage_major.data() + (s * n);
        double sum       = 0.0;
        double sq        = 0.0;
        for (SizeType t = 0; t < n; ++t) {
            const double v = src[t];
            sum += v;
            sq += v * v;
        }
        const double mu = sum / n_d;
        m_mean[s]       = static_cast<float>(mu);
        m_sd[s]         = static_cast<float>(std::sqrt(
            std::max((sq / n_d) - (mu * mu), kMinScoreSd * kMinScoreSd)));
    }
    // Cache-blocked stage-major -> trial-major transpose through an L1
    // tile: avoids power-of-2 cache-set aliasing at n = 2^15.
    constexpr SizeType kTileS = 32;
    constexpr SizeType kTileT = 64;
    std::array<std::array<float, kTileS + 1>, kTileT> tile{};
    for (SizeType s0 = 0; s0 < nstages; s0 += kTileS) {
        const SizeType ds = std::min(kTileS, nstages - s0);
        for (SizeType t0 = 0; t0 < n; t0 += kTileT) {
            const SizeType dt = std::min(kTileT, n - t0);
            for (SizeType ks = 0; ks < ds; ++ks) {
                const float* src = stage_major.data() + ((s0 + ks) * n) + t0;
                for (SizeType kt = 0; kt < dt; ++kt) {
                    tile[kt][ks] = src[kt];
                }
            }
            for (SizeType kt = 0; kt < dt; ++kt) {
                float* dst = m_scores.data() + ((t0 + kt) * nstages) + s0;
                std::copy_n(tile[kt].data(), ds, dst);
            }
        }
    }
}

void SignalSample::prepare_pass(std::span<const float> g_ref) {
    m_g_ref.assign(g_ref.begin(), g_ref.end());
    m_active.clear();
    const SizeType nstages = m_nstages;
    const float* scores    = m_scores.data();
    for (SizeType t = 0; t < m_n; ++t) {
        const float* row = scores + (t * nstages);
        bool ok          = true;
        for (SizeType s = 0; s < nstages && ok; ++s) {
            ok = row[s] > g_ref[s];
        }
        if (ok) {
            m_active.push_back(t);
        }
    }
}

void SignalSample::pin_sd(std::vector<float>& g, double target) const {
    std::vector<double> inv_sd(m_nstages);
    for (SizeType s = 0; s < m_nstages; ++s) {
        inv_sd[s] = 1.0 / static_cast<double>(m_sd[s]);
    }
    std::vector<double> u(m_n);
    for (SizeType t = 0; t < m_n; ++t) {
        const float* row = m_scores.data() + (t * m_nstages);
        double m         = std::numeric_limits<double>::max();
        for (SizeType s = 0; s < m_nstages; ++s) {
            m = std::min(
                m, (static_cast<double>(row[s]) - static_cast<double>(g[s])) *
                       inv_sd[s]);
        }
        u[t] = m;
    }
    const auto rank = u.begin() + static_cast<std::ptrdiff_t>(
                                      m_n - required_trials(target, m_n));
    std::ranges::nth_element(u, rank);
    const double shift =
        std::nextafter(*rank, std::numeric_limits<double>::lowest());
    for (SizeType s = 0; s < m_nstages; ++s) {
        g[s] = static_cast<float>(static_cast<double>(g[s]) +
                                  (shift * static_cast<double>(m_sd[s])));
    }
}

double SignalSample::pd(std::span<const float> g, SizeType ntrials) const {
    SizeType count = 0;
    for (SizeType t = 0; t < ntrials; ++t) {
        const float* row = m_scores.data() + (t * m_nstages);
        bool alive       = true;
        for (SizeType s = 0; s < m_nstages && alive; ++s) {
            alive = row[s] > g[s];
        }
        count += alive ? 1 : 0;
    }
    return static_cast<double>(count) / static_cast<double>(ntrials);
}

double SignalSample::pd_active(std::span<const float> g) const {
    if (m_active.empty()) {
        return pd(g);
    }
    SizeType count = 0;
    for (const SizeType t : m_active) {
        const float* row = m_scores.data() + (t * m_nstages);
        bool alive       = true;
        for (SizeType s = 0; s < m_nstages && alive; ++s) {
            alive = row[s] > g[s];
        }
        count += alive ? 1 : 0;
    }
    return static_cast<double>(count) / static_cast<double>(m_n);
}

double SignalSample::ceiling(float threshold) const {
    SizeType count = 0;
    for (SizeType t = 0; t < m_n; ++t) {
        count += m_scores[(t * m_nstages) + m_nstages - 1] > threshold ? 1 : 0;
    }
    return static_cast<double>(count) / static_cast<double>(m_n);
}

float SignalSample::margin(const float* row,
                           std::span<const float> g,
                           SizeType nfree) const {
    // No early exit: the loops vectorize.
    float m = std::numeric_limits<float>::max();
    for (SizeType s = 0; s < nfree; ++s) {
        m = std::min(m, row[s] - g[s]);
    }
    for (SizeType s = nfree; s < m_nstages; ++s) {
        if (row[s] <= g[s]) {
            m = std::numeric_limits<float>::lowest();
        }
    }
    return m;
}

float SignalSample::pin_shift(std::span<const float> g,
                              double target,
                              SizeType nfree) const {
    constexpr float kNoShift = std::numeric_limits<float>::lowest() / 2.0F;
    const auto above_ref     = [&](SizeType lo, SizeType hi, float shift) {
        for (SizeType s = lo; s < hi; ++s) {
            if (g[s] + shift <= m_g_ref[s]) {
                return false;
            }
        }
        return true;
    };
    // The active trials decide if the shifted schedule stays above
    // prepare_pass()'s: no other trial can survive it.
    const SizeType required = required_trials(target, m_n);
    if (!m_g_ref.empty() && m_active.size() >= required &&
        above_ref(nfree, m_nstages, 0.0F)) {
        const SizeType nact = m_active.size();
        m_margin.resize(nact);
        for (SizeType k = 0; k < nact; ++k) {
            m_margin[k] =
                margin(m_scores.data() + (m_active[k] * m_nstages), g, nfree);
        }
        const auto rank =
            m_margin.begin() + static_cast<std::ptrdiff_t>(nact - required);
        std::ranges::nth_element(m_margin, rank);
        const float shift =
            std::nextafter(*rank, std::numeric_limits<float>::lowest());
        if (*rank > kNoShift && above_ref(0, nfree, shift)) {
            return shift;
        }
    }
    m_margin.resize(m_n);
    for (SizeType t = 0; t < m_n; ++t) {
        m_margin[t] = margin(m_scores.data() + (t * m_nstages), g, nfree);
    }
    const float shift = shift_to_target(m_margin, target);
    return shift > kNoShift ? shift : 0.0F;
}

void SignalSample::block_deltas(std::span<const float> g,
                                std::span<const Block> blocks,
                                float d,
                                std::span<const float> down,
                                std::vector<double>& up,
                                std::vector<double>& dn,
                                int nthreads) const {
    std::vector<SizeType> n_up(blocks.size(), 0);
    std::vector<SizeType> n_dn(blocks.size(), 0);
    // Block of every stage (blocks.size(): none).
    std::vector<SizeType> block_of(m_nstages, blocks.size());
    for (SizeType k = 0; k < blocks.size(); ++k) {
        for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
            block_of[s] = k;
        }
    }
    const SizeType nblocks   = blocks.size();
    const SizeType nstages   = m_nstages;
    const float* scores      = m_scores.data();
    const bool use_active    = !m_active.empty();
    const SizeType* active_p = m_active.data();
    const auto nwork =
        static_cast<std::int64_t>(use_active ? m_active.size() : m_n);
    // NOLINTNEXTLINE(openmp-use-default-none): spans are not listable
#pragma omp parallel if (nthreads > 1 && nwork >= 4096) num_threads(nthreads)
    {
        std::vector<SizeType> t_up(nblocks, 0);
        std::vector<SizeType> t_dn(nblocks, 0);
        std::vector<float> m(nstages);
#pragma omp for schedule(static) nowait
        for (std::int64_t idx = 0; idx < nwork; ++idx) {
            const SizeType trial =
                use_active ? active_p[idx] : static_cast<SizeType>(idx);
            const float* row = scores + (trial * nstages);
            SizeType first   = nstages;
            bool lost        = false; // cannot be revived by one block
            for (SizeType s = 0; s < nstages; ++s) {
                const float v = row[s] - g[s];
                m[s]          = v;
                if (v <= 0.0F) {
                    if (v <= -down[s] || block_of[s] == nblocks ||
                        (first != nstages && block_of[first] != block_of[s])) {
                        lost = true;
                        break;
                    }
                    first = std::min(first, s);
                }
            }
            if (lost) {
                continue;
            }
            if (first != nstages) {
                ++t_dn[block_of[first]];
                continue;
            }
            for (SizeType k = 0; k < nblocks; ++k) {
                float inside = std::numeric_limits<float>::max();
                for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                    inside = std::min(inside, m[s]);
                }
                t_up[k] += inside <= d ? 1 : 0;
            }
        }
#pragma omp critical
        for (SizeType k = 0; k < nblocks; ++k) {
            n_up[k] += t_up[k];
            n_dn[k] += t_dn[k];
        }
    }
    up.resize(blocks.size());
    dn.resize(blocks.size());
    const auto n = static_cast<double>(m_n);
    for (SizeType k = 0; k < blocks.size(); ++k) {
        up[k] = -static_cast<double>(n_up[k]) / n;
        dn[k] = static_cast<double>(n_dn[k]) / n;
    }
}

NoiseBank::NoiseBank(NoiseGenealogy genealogy,
                     std::span<const float> branching,
                     double w_terminal)
    : m_g(std::move(genealogy)),
      m_nstages(branching.size()),
      m_n(m_g.ntrials),
      m_w(w_terminal),
      m_bp(branching.begin(), branching.end()),
      m_unit(m_nstages),
      m_subtree(m_nstages * m_n, 0.0) {
    for (Caches* c : {&m_cur, &m_spare}) {
        c->pre.assign(m_nstages * m_n, 0);
        c->alive.assign(m_nstages * m_n, 0);
        // One more slot: the list loop writes before it advances.
        c->list.assign((m_nstages * m_n) + 1, 0);
        c->list_size.assign(m_nstages, 0);
    }
    // prod_{j <= s} B_j * prod_{j < s} pass_rate_j / n
    double scale = 1.0 / static_cast<double>(m_n);
    for (SizeType s = 0; s < m_nstages; ++s) {
        scale *= m_bp[s];
        m_unit[s] = scale;
        scale *= m_g.pass_rate[s];
    }
}

double NoiseBank::evaluate(std::span<const float> g, float d) {
    std::swap(m_cur, m_spare);
    double c = 1.0 + m_bp[0];
    for (SizeType s = 0; s < m_nstages; ++s) {
        const float threshold = g[s];
        const float low       = threshold - d;
        const float* score    = m_g.scores.data() + (s * m_n);
        uint8_t* pre          = m_cur.pre.data() + (s * m_n);
        // Bit 0: the ancestry passes g, bit 1: it passes g - d.
        uint8_t* alive = m_cur.alive.data() + (s * m_n);
        uint32_t* list = m_cur.list.data() + (s * m_n);
        SizeType count = 0;
        SizeType k     = 0;
        const auto add = [&](SizeType i, uint8_t p) {
            const auto above = static_cast<uint8_t>(score[i] > threshold);
            const auto a     = static_cast<uint8_t>(p & above);
            const auto r     = static_cast<uint8_t>(
                (p & 2U) & (static_cast<uint8_t>(score[i] > low) << 1U));
            pre[i]   = p & 1U;
            alive[i] = a | r;
            count += a;
            list[k] = static_cast<uint32_t>(i);
            k += (p >> 1U) & above;
        };
        if (s == 0) {
            for (SizeType i = 0; i < m_n; ++i) {
                add(i, 3U);
            }
        } else {
            const uint8_t* prev    = alive - m_n;
            const uint32_t* parent = parents_of(s);
            for (SizeType i = 0; i < m_n; ++i) {
                add(i, prev[parent[i]]);
            }
        }
        m_cur.list_size[s] = k;
        const double pop   = m_unit[s] * static_cast<double>(count);
        c += s + 1 < m_nstages ? m_bp[s + 1] * pop : m_w * pop;
    }
    return c;
}

void NoiseBank::accept(std::span<const float> g) {
    m_schedule.assign(g.begin(), g.end());
    const SizeType last = m_nstages - 1;
    std::fill_n(m_subtree.data() + (last * m_n), m_n, m_w * m_unit[last]);
    // Only the listed trials pass a subtree on: no move of block_deltas()
    // reads the subtree of another trial's parent.
    for (SizeType s = last; s-- > 0;) {
        double* e = m_subtree.data() + (s * m_n);
        std::fill_n(e, m_n, m_bp[s + 1] * m_unit[s]);
        const double* child    = e + m_n;
        const uint32_t* list   = m_cur.list.data() + ((s + 1) * m_n);
        const uint32_t* parent = parents_of(s + 1);
        for (SizeType j = 0; j < m_cur.list_size[s + 1]; ++j) {
            e[parent[list[j]]] += child[list[j]];
        }
    }
}

void NoiseBank::block_deltas(std::span<const Block> blocks,
                             float d,
                             std::span<const float> down,
                             std::vector<double>& up,
                             std::vector<double>& dn,
                             int nthreads) {
    up.assign(blocks.size(), 0.0);
    dn.assign(blocks.size(), 0.0);
    // Bit 0: the prepared schedule, bit 1: block + d, bit 2: block - d.
    // The blocks are disjoint, and each writes m_cur.alive at its own stages.
    const float* score = m_g.scores.data();
    const auto nblocks = static_cast<std::int64_t>(blocks.size());
    // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for if (nthreads > 1 && nblocks > 1)                      \
    num_threads(nthreads) schedule(dynamic)
    for (std::int64_t kb = 0; kb < nblocks; ++kb) {
        const auto k    = static_cast<SizeType>(kb);
        const Block blk = blocks[k];
        double c[3]     = {0.0, 0.0, 0.0};
        for (SizeType s = blk.a; s < blk.b; ++s) {
            const SizeType lo = s * m_n;
            const SizeType hi = (s + 1) * m_n;
            const float g0    = m_schedule[s];
            const float gu    = g0 + d;
            const float gd    = g0 - down[s];
            const bool first  = s == blk.a;
            const uint8_t* prv =
                m_cur.alive.data() + (first ? 0 : ((s - 1) * m_n));
            const uint32_t* parent = first ? nullptr : parents_of(s);
            if (s + 1 == blk.b) {
                double e0 = 0.0;
                double e1 = 0.0;
                double e2 = 0.0;
                for (SizeType i = lo; i < hi; ++i) {
                    const uint8_t p =
                        first ? (m_cur.pre[i] != 0 ? uint8_t{7} : uint8_t{0})
                              : prv[parent[i - lo]];
                    const float v  = score[i];
                    const double x = m_subtree[i];
                    e0 +=
                        static_cast<double>((p & 1U) & (v > g0 ? 1U : 0U)) * x;
                    e1 += static_cast<double>(((p >> 1U) & 1U) &
                                              (v > gu ? 1U : 0U)) *
                          x;
                    e2 += static_cast<double>(((p >> 2U) & 1U) &
                                              (v > gd ? 1U : 0U)) *
                          x;
                }
                c[0] += e0;
                c[1] += e1;
                c[2] += e2;
                break;
            }
            SizeType count[3] = {0, 0, 0};
            for (SizeType i = lo; i < hi; ++i) {
                const uint8_t p =
                    first ? (m_cur.pre[i] != 0 ? uint8_t{7} : uint8_t{0})
                          : prv[parent[i - lo]];
                const float v   = score[i];
                const auto bits = static_cast<uint8_t>(
                    p & ((v > g0 ? 1U : 0U) | (v > gu ? 2U : 0U) |
                         (v > gd ? 4U : 0U)));
                m_cur.alive[i] = bits;
                count[0] += bits & 1U;
                count[1] += (bits >> 1U) & 1U;
                count[2] += (bits >> 2U) & 1U;
            }
            const double scored = m_bp[s + 1] * m_unit[s];
            for (int j = 0; j < 3; ++j) {
                c[j] += scored * static_cast<double>(count[j]);
            }
        }
        up[k] = c[1] - c[0];
        dn[k] = c[2] - c[0];
    }
}

} // namespace loki::detection::detail

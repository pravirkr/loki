#include "lib/detection/descent_samples.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <omp.h>

#ifdef __x86_64__
#include <immintrin.h>
#endif

#include "loki/common/types.hpp"

#include "lib/detection/thresholds_engine.hpp"

namespace loki::detection::detail {

namespace {

// Floor of a stage's signal score deviation (about 1 for every score), so that
// a z-score stays finite and means the same on another pattern.
constexpr double kMinScoreSd = 0.05;

// NoiseBank goes through a stage in tiles: the table lookups of the parents'
// bits fill a small buffer, and the loops over it vectorize.
constexpr SizeType kTile = 256;
using TileBits           = std::array<uint8_t, kTile>;

/// The bits that slots [i0, i0 + m) inherit from their parents.
void inherit_bits(const uint8_t* parent_bits,
                  const uint32_t* parent,
                  SizeType i0,
                  SizeType m,
                  TileBits& bits) {
    for (SizeType j = 0; j < m; ++j) {
        bits[j] = parent_bits[parent[i0 + j]];
    }
}

/// One stage of NoiseBank::evaluate().
struct StageMarks {
    const float* __restrict__ score;
    float threshold;
    float low;
    uint8_t* __restrict__ pre;
    uint8_t* __restrict__ alive;
    uint32_t* __restrict__ list;
    SizeType listed{0};
    SizeType count{0}; ///< slots above the threshold with their ancestry

    /// Slots [i0, i0 + m), which inherit @p bits.
    void add(const TileBits& bits, SizeType i0, SizeType m) {
        SizeType j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m128i one  = _mm_set1_epi8(1);
        const __m128i two  = _mm_set1_epi8(2);
        const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                               11, 12, 13, 14, 15);
        for (; j + 16 <= m; j += 16) {
            const SizeType i = i0 + j;
            const __m128i p  = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(bits.data() + j));
            const __mmask16 p0 = _mm_test_epi8_mask(p, one);
            const __mmask16 p1 = _mm_test_epi8_mask(p, two);
            const __m512 v     = _mm512_loadu_ps(score + i);
            const __mmask16 above =
                _mm512_cmp_ps_mask(v, _mm512_set1_ps(threshold), _CMP_GT_OQ);
            const __mmask16 above_low =
                _mm512_cmp_ps_mask(v, _mm512_set1_ps(low), _CMP_GT_OQ);
            const __m128i marks =
                _mm_or_si128(_mm_maskz_mov_epi8(p0 & above, one),
                             _mm_maskz_mov_epi8(p1 & above_low, two));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(pre + i),
                             _mm_maskz_mov_epi8(p0, one));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(alive + i), marks);
            count += std::popcount(static_cast<uint32_t>(p0 & above));
            // Compress in the register: to memory it is slow on some CPUs.
            const uint32_t hits = p1 & above;
            const int nhits     = std::popcount(hits);
            const __m512i slots = _mm512_add_epi32(
                iota, _mm512_set1_epi32(static_cast<int32_t>(i)));
            _mm512_mask_storeu_epi32(list + listed,
                                     static_cast<__mmask16>((1U << nhits) - 1U),
                                     _mm512_maskz_compress_epi32(
                                         static_cast<__mmask16>(hits), slots));
            listed += static_cast<SizeType>(nhits);
        }
#endif
        TileBits hit;
        uint32_t n = 0;
        for (SizeType k = j; k < m; ++k) {
            const uint8_t p     = bits[k];
            const uint8_t above = score[i0 + k] > threshold ? 1U : 0U;
            const uint8_t r     = score[i0 + k] > low ? 2U : 0U;
            pre[i0 + k]         = p & 1U;
            alive[i0 + k]       = (p & above) | (p & r);
            hit[k]              = (p >> 1U) & above;
            n += p & above;
        }
        count += n;
        for (SizeType k = j; k < m; ++k) {
            list[listed] = static_cast<uint32_t>(i0 + k);
            listed += hit[k];
        }
    }
};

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
        StageMarks marks{.score     = m_g.scores.data() + (s * m_n),
                         .threshold = g[s],
                         .low       = g[s] - d,
                         .pre       = m_cur.pre.data() + (s * m_n),
                         // Bit 0: the ancestry passes g, bit 1: g - d.
                         .alive = m_cur.alive.data() + (s * m_n),
                         .list  = m_cur.list.data() + (s * m_n)};
        TileBits bits;
        bits.fill(3U); // before the first stage
        for (SizeType i0 = 0; i0 < m_n; i0 += kTile) {
            const SizeType m = std::min(kTile, m_n - i0);
            if (s > 0) {
                inherit_bits(marks.alive - m_n, parents_of(s), i0, m, bits);
            }
            marks.add(bits, i0, m);
        }
        m_cur.list_size[s] = marks.listed;
        const double pop   = m_unit[s] * static_cast<double>(marks.count);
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
    const auto nblocks = static_cast<std::int64_t>(blocks.size());
    // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for if (nthreads > 1 && nblocks > 1)                      \
    num_threads(nthreads) schedule(dynamic)
    for (std::int64_t kb = 0; kb < nblocks; ++kb) {
        const auto k    = static_cast<SizeType>(kb);
        const Block blk = blocks[k];
        std::array<double, 3> c{};
        TileBits bits;
        for (SizeType s = blk.a; s < blk.b; ++s) {
            const float g0        = m_schedule[s];
            const float gu        = g0 + d;
            const float gd        = g0 - down[s];
            const bool last       = s + 1 == blk.b;
            const float* v        = m_g.scores.data() + (s * m_n);
            const double* subtree = m_subtree.data() + (s * m_n);
            const uint8_t* pre    = m_cur.pre.data() + (s * m_n);
            uint8_t* alive        = m_cur.alive.data() + (s * m_n);
            std::array<SizeType, 3> count{};
            for (SizeType i0 = 0; i0 < m_n; i0 += kTile) {
                const SizeType m = std::min(kTile, m_n - i0);
                if (s == blk.a) {
                    for (SizeType j = 0; j < m; ++j) {
                        bits[j] = pre[i0 + j] != 0 ? 7U : 0U;
                    }
                } else {
                    inherit_bits(alive - m_n, parents_of(s), i0, m, bits);
                }
                for (SizeType j = 0; j < m; ++j) {
                    bits[j] &= (v[i0 + j] > g0 ? 1U : 0U) |
                               (v[i0 + j] > gu ? 2U : 0U) |
                               (v[i0 + j] > gd ? 4U : 0U);
                }
                if (last) {
                    double e0 = 0.0;
                    double e1 = 0.0;
                    double e2 = 0.0;
                    for (SizeType j = 0; j < m; ++j) {
                        const double x = subtree[i0 + j];
                        e0 += (bits[j] & 1U) != 0 ? x : 0.0;
                        e1 += (bits[j] & 2U) != 0 ? x : 0.0;
                        e2 += (bits[j] & 4U) != 0 ? x : 0.0;
                    }
                    c[0] += e0;
                    c[1] += e1;
                    c[2] += e2;
                } else {
                    std::array<uint32_t, 3> n{};
                    for (SizeType j = 0; j < m; ++j) {
                        alive[i0 + j] = bits[j];
                        n[0] += bits[j] & 1U;
                        n[1] += (bits[j] >> 1U) & 1U;
                        n[2] += (bits[j] >> 2U) & 1U;
                    }
                    for (SizeType q = 0; q < 3; ++q) {
                        count[q] += n[q];
                    }
                }
            }
            if (!last) {
                const double scored = m_bp[s + 1] * m_unit[s];
                for (SizeType q = 0; q < 3; ++q) {
                    c[q] += scored * static_cast<double>(count[q]);
                }
            }
        }
        up[k] = c[1] - c[0];
        dn[k] = c[2] - c[0];
    }
}

} // namespace loki::detection::detail

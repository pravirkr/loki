#include "lib/cuda/ffa_parent_bound_cuda.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_mixed_fft.cuh"
#include "lib/cuda/ffa_score_device.cuh"

namespace loki::core {

namespace {

using namespace detail; // NOLINT(google-build-using-namespace): device helpers

constexpr float kUlp = 0x1p-24F; // half an ulp of 1
// Width ranges [1, L^(1/3)], [L^(1/3), L^(2/3)], [L^(2/3), L], one kappa each.
constexpr uint32_t kSlopes = 3;
// The bound assumes bins of V within this fraction of their mean, which costs
// at most about 1 % of the threshold. A parent with a row outside (a period
// near a simple multiple of the sampling time, about 1 in 1000, or gaps)
// keeps all its profiles.
constexpr float kEvenV = 0.02F;
// Stored for such a parent: more than any bound can take away.
constexpr float kKeep = 1.0e37F;
// Final profiles sampled to decide whether the bound is worth its cost.
constexpr uint32_t kSample = 4096;

// A final profile is the sum of kParts(i) rows: its two
// parents, or the four rows of the source level that make them.
__host__ __device__ constexpr uint32_t kParts(uint32_t i) { return 2U << i; }

struct BoundConsts {
    // Per part of a final profile, for both of kParts.
    float kappa[2][kSlopes];
    float half[2][kSlopes]; // share of the least T g(V_W) - sum of kappa w
    // Sum of e over the sum of v of the series. The same for every profile:
    // each folds the same samples. The bound relies on it, and has no term for
    // profiles whose own ratio differs, which only invented folds have.
    float mean;
    // Rounding of the merges and transforms, in units of kUlp of a row's l1.
    float err;
    // Smallest and largest total of V of the rows of each source segment
    // (floats >= 0, which order as integers).
    int t_min[4], t_max[4];
    // Behind it, for Fourier folds (kernel_secant): per grid of 1/2 and 1/4
    // bin [kSlopes][nbins / 2 + 1], times the moduli of the spectrum.
    __device__ __forceinline__ float* secant() {
        return reinterpret_cast<float*>(this + 1);
    }
    __device__ __forceinline__ const float* secant() const {
        return reinterpret_cast<const float*>(this + 1);
    }
};

// Coordinates of the parents' level, resolved here or stored.
struct ParentCoords {
    FFAAccelResolveLevel level; // without rows: stored
    coord::FFACoordDPtrs stored;
    __device__ __forceinline__ TailHeadF get(uint32_t icoord) const {
        return level.rows != nullptr ? AccelParentsCComputed{level}.get(icoord)
                                     : AccelParentsC{stored}.get(icoord);
    }
};
ParentCoords parent_coords(const FFAParentLevels& lv) {
    return {.level  = lv.prev_level != nullptr ? *lv.prev_level
                                               : FFAAccelResolveLevel{},
            .stored = lv.coords_prev};
}

struct ParentPlan {
    const void* fold;
    ParentCoords coords; // of the parents' level
    const BoundConsts* consts;
    const float* totals;     // per source row, see kernel_v_total
    uint32_t parts;          // argument of kParts; 1: `parents` are source rows
    const uint32_t* parents; // (segment, coordinate) indices, or null: all
    float* bound;            // [nparents]
    uint32_t nparents, nprev, nsrc, nbins;
    float fold_scale;
    FFAFinalScoreArgs order; // traversal of a parent segment
    FFALevelWindow prev, source;
};

// Total of V of every source row, or -kKeep if a bin of V is uneven at some
// shift. 8 rows in flight per warp.
template <bool kFourier>
__global__ void kernel_v_total(const float* __restrict__ fold,
                               uint32_t nsrc,
                               uint32_t nbins,
                               FFALevelWindow source,
                               BoundConsts* __restrict__ out,
                               float* __restrict__ totals) {
    constexpr uint32_t R    = 8;
    constexpr uint32_t kRun = 4 * R;
    const uint32_t lane     = threadIdx.x % kWarpSize;
    const uint32_t warp =
        (blockIdx.x * (blockDim.x / kWarpSize)) + (threadIdx.x / kWarpSize);
    const uint32_t runs = (nsrc + kRun - 1) / kRun;
    const uint32_t seg  = warp / runs;
    if (seg >= 4) {
        return;
    }
    const uint32_t r0 = (warp - (seg * runs)) * kRun;
    const uint32_t nc = kFourier ? (nbins / 2) + 1 : nbins;
    // Floats of one row of e or v.
    const size_t len = kFourier ? 2 * nc : nc;
    const float* v =
        fold + (((static_cast<size_t>(seg) * nsrc) + r0) * 2 * len) + len;
    const auto n_f = static_cast<float>(nbins);
    float t_min = 1.0e38F, t_max = 0.0F;
    for (uint32_t row = 0; row < kRun && r0 + row < nsrc; row += R) {
        float lo[R], hi[R], tot[R];
#pragma unroll
        for (uint32_t u = 0; u < R; ++u) {
            lo[u]  = 1.0e38F;
            hi[u]  = 0.0F;
            tot[u] = 0.0F;
        }
        const uint32_t last = nsrc - r0 - 1;
        for (uint32_t k = lane; k < nc; k += kWarpSize) {
            float2 x[R];
#pragma unroll
            for (uint32_t u = 0; u < R; ++u) {
                const float* at = v + (min(row + u, last) * 2 * len);
                x[u] = kFourier ? reinterpret_cast<const float2*>(at)[k]
                                : float2{at[k], 0.0F};
            }
#pragma unroll
            for (uint32_t u = 0; u < R; ++u) {
                if constexpr (kFourier) {
                    // hi: moduli of the harmonics above 0, both signs.
                    const float a =
                        sqrtf(fmaf(x[u].x, x[u].x, x[u].y * x[u].y));
                    hi[u] += k == 0 ? 0.0F : (2 * k == nbins ? a : 2.0F * a);
                    tot[u] += k == 0 ? x[u].x : 0.0F;
                } else {
                    lo[u] = fminf(lo[u], x[u].x);
                    hi[u] = fmaxf(hi[u], x[u].x);
                    tot[u] += x[u].x;
                }
            }
        }
#pragma unroll
        for (uint32_t u = 0; u < R; ++u) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                // Every lane gets the result: lane u writes row u.
                tot[u] += __shfl_xor_sync(0xFFFFFFFFU, tot[u], o);
                const float h = __shfl_xor_sync(0xFFFFFFFFU, hi[u], o);
                hi[u]         = kFourier ? hi[u] + h : fmaxf(hi[u], h);
                lo[u] = fminf(lo[u], __shfl_xor_sync(0xFFFFFFFFU, lo[u], o));
            }
            if constexpr (kFourier) {
                lo[u] = (tot[u] - hi[u]) / n_f;
                hi[u] = (tot[u] + hi[u]) / n_f;
            }
            // Rounding of the merges, the transforms and these sums.
            constexpr float kErr = 1.0e-5F;
            const float t0       = tot[u] * (1.0F - kErr);
            const float t1       = tot[u] * (1.0F + kErr);
            const bool used =
                row + u <= last &&
                (source.first == nullptr ||
                 source.first[((seg * nsrc) + r0 + row + u) / source.width] !=
                     FFALevelWindow::kUnused);
            const bool even =
                used && t0 > 0.0F &&
                hi[u] * n_f * (1.0F + kErr) <= (1.0F + kEvenV) * t0 &&
                (lo[u] - (kErr * hi[u])) * n_f >= (1.0F - kEvenV) * t1;
            if (even) {
                t_min = fminf(t_min, t0);
                t_max = fmaxf(t_max, t1);
            }
            if (lane == u && row + u <= last) {
                totals[(static_cast<size_t>(seg) * nsrc) + r0 + row + u] =
                    even ? t0 : -kKeep;
            }
        }
    }
    if (lane == 0) {
        atomicMin(&out->t_min[seg], __float_as_int(t_min));
        atomicMax(&out->t_max[seg], __float_as_int(t_max));
    }
}

// Ends of the width ranges for the largest width @p l.
__device__ __forceinline__ void range_ends(double l, double (&e)[kSlopes + 1]) {
    e[0] = 1.0;
    e[1] = cbrt(l);
    e[2] = e[1] * e[1];
    e[3] = l;
}

// The constants of the width ranges, on one thread.
__global__ void kernel_bound_consts(const float* __restrict__ fold,
                                    bool fourier,
                                    uint32_t nsrc,
                                    uint32_t nbins,
                                    uint32_t wmax,
                                    float threshold,
                                    double fft_steps,
                                    const float* __restrict__ totals,
                                    BoundConsts* __restrict__ c) {
    const auto n = static_cast<double>(nbins);
    const auto u = static_cast<double>(kUlp);
    double t_lo  = 0.0;
    double t_hi  = 0.0;
    for (int s = 0; s < 4; ++s) {
        t_lo += static_cast<double>(__int_as_float(c->t_min[s]));
        t_hi += static_cast<double>(__int_as_float(c->t_max[s]));
    }
    // The first even row of each segment gives the sums of e and v.
    double sum_e = 0.0;
    double sum_v = 0.0;
    for (uint32_t s = 0; s < 4; ++s) {
        uint32_t row = s * nsrc;
        while (row < (s + 1) * nsrc && !(totals[row] > 0.0F)) {
            ++row;
        }
        if (row == (s + 1) * nsrc) {
            continue; // no even row: the bound is off (valid, below)
        }
        const size_t len = fourier ? 2 * ((nbins / 2) + 1) : nbins;
        const float* at  = fold + (static_cast<size_t>(row) * 2 * len);
        for (uint32_t j = 0; j < (fourier ? 1U : nbins); ++j) {
            sum_e += static_cast<double>(at[j]);
            sum_v += static_cast<double>(at[len + j]);
        }
    }
    c->mean            = sum_v > 0.0 ? static_cast<float>(sum_e / sum_v) : 0.0F;
    const double mean  = t_hi / n;
    const double t_cut = static_cast<double>(threshold) * (1.0 - 0x1p-16);
    const double r     = 1.0001 * static_cast<double>(kEvenV);
    const double v0    = t_lo / n * (1.0 - r);
    const double v1    = mean * (1.0 + r);
    // Rounding of the scorer's window sums of V - mean(V).
    const double ev = 4.0 * n * u * ((n * (v1 - v0)) + (4.0 * mean));
    // Rounding of v, less its mean, that reaches e in their common complex
    // transform.
    const double leak = 16.0 * fft_steps * u * sqrt(n) * r * v1;
    // Two transforms (this bound's and the scorer's) and the merges.
    c->err = static_cast<float>(fmax((2.0 * 16.0 * fft_steps) + 60.0, 400.0));
    double e[kSlopes + 1];
    range_ends(static_cast<double>(wmax), e);
    for (uint32_t i = 0; i < kSlopes; ++i) {
        const double w1 = e[i], w2 = e[i + 1];
        const double g1 = sqrt(w1 * (1.0 - (w1 / n)));
        const double g2 = sqrt(w2 * (1.0 - (w2 / n)));
        // The slope of T g over the range; any value gives a valid bound.
        const double b     = (w2 - w1) > 1.0e-3
                                 ? (g2 - g1) / (w2 - w1)
                                 : (1.0 - (2.0 * w1 / n)) / (2.0 * g1);
        const double kappa = t_cut * fmax(b, 0.0) * sqrt(mean); // all parts
        double least       = 1.0e300;
        for (int k = 0; k < 4; ++k) {
            const double w = k < 2 ? w1 : w2;
            const double x =
                fmax((k % 2) == 0 ? (w * v0) - ev : (w * v1) + ev, 0.0);
            const double g = sqrt(fmax(x * (t_lo - x) / t_lo, 0.0));
            least          = fmin(least, (t_cut * g) - (kappa * w));
        }
        least -= leak * sqrt(w2);
        // t_lo > t_hi: a segment without an even row.
        const bool valid = t_lo <= t_hi && v0 > 2.0 * ev;
        for (int p = 0; p < 2; ++p) {
            c->kappa[p][i] = static_cast<float>(kappa / kParts(p));
            c->half[p][i] =
                valid ? static_cast<float>(least / kParts(p)) : -kKeep;
        }
    }
}

// The most a window sum between two points of the grid exceeds the larger of
// the two, per modulus of harmonic k: the largest over the widths of a range.
__global__ void kernel_secant(const uint32_t* __restrict__ widths,
                              uint32_t nwidths,
                              uint32_t wmax,
                              uint32_t nbins,
                              BoundConsts* __restrict__ c) {
    const uint32_t nf = (nbins / 2) + 1;
    const uint32_t t  = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= kSlopes * nf) {
        return;
    }
    const uint32_t i = t / nf;
    const uint32_t k = t % nf;
    double e[kSlopes + 1];
    range_ends(static_cast<double>(wmax), e);
    float most = 0.0F;
    if (k > 0) {
        const float a = static_cast<float>(k) / static_cast<float>(nbins);
        for (uint32_t iw = 0; iw < nwidths; ++iw) {
            const auto w = static_cast<double>(widths[iw]);
            if (w >= e[i] - 1.0e-3 && w <= e[i + 1] + 1.0e-3) {
                // |sinpi(k w / nbins)|, its argument folded to [0, 1/2]: near 1
                // the rounding of the fraction would exceed the margin below.
                const uint32_t m = (k * widths[iw]) % nbins;
                const float s = sinpif(static_cast<float>(min(m, nbins - m)) /
                                       static_cast<float>(nbins));
                most          = fmaxf(most, s / sinpif(a));
            }
        }
        most = (most + 1.0e-5F) * 1.0001F * (2 * k == nbins ? 1.0F : 2.0F) /
               static_cast<float>(nbins);
        for (int g = 0; g < 2; ++g) {
            const float x = sinpif(a / (g == 0 ? 4.0F : 8.0F));
            c->secant()[(g * kSlopes * nf) + t] =
                most * 2.0F * x * x; // 1 - cos
        }
    } else {
        c->secant()[t]                  = 0.0F;
        c->secant()[(kSlopes * nf) + t] = 0.0F;
    }
}

// Shared arrays of a block of kP parents, G rows of e at sub-bin shifts each.
template <uint32_t kThreads> struct ParentShared {
    float* seg;  // [4][kThreads]
    float* slot; // [kSlopes][kP G]
    float* sec;  // [kP][kSlopes]
    float* tot;  // [kP]
    float* l1;   // [kP], of the row less its mean
    float* rows; // [kP G][pitch], the last array, on 8 bytes
    uint32_t pitch;

    __device__ __forceinline__
    ParentShared(unsigned char* smem, uint32_t kP, uint32_t G, uint32_t nbins)
        : seg(reinterpret_cast<float*>(smem)),
          slot(seg + (4 * kThreads)),
          sec(slot + (kSlopes * kP * G)),
          tot(sec + (kP * kSlopes)),
          l1(tot + kP),
          rows(reinterpret_cast<float*>(smem + rows_at(kP, G))),
          pitch(nbins | 1U) {}
    __host__ __device__ static constexpr uint32_t rows_at(uint32_t kP,
                                                          uint32_t G) {
        return (((4 * kThreads) + (kSlopes * kP * G) + (kP * (kSlopes + 2)) +
                 1U) /
                2U) *
               8U;
    }
};

// Source rows and shifts of a parent, its place in the output, and the total
// of its V (negative: uneven).
struct ParentRows {
    TailHeadF th;
    uint32_t out;
    float total;
};
static_assert(sizeof(ParentRows) % 8 == 0); // in front of complex values
__device__ __forceinline__ ParentRows load_parent(const ParentPlan& pl,
                                                  uint32_t s) {
    if (pl.parts == 1) {
        const uint32_t row = pl.parents != nullptr ? pl.parents[s] : s;
        ParentRows r{};
        r.th.i_tail = row;
        r.out       = s;
        r.total     = pl.totals[row];
        return r;
    }
    const bool listed  = pl.parents != nullptr;
    const uint32_t at  = listed ? pl.parents[s] : s;
    const uint32_t seg = at / pl.nprev;
    const uint32_t row = at - (seg * pl.nprev);
    const uint32_t id  = listed ? row : tile_order(row, pl.order);
    ParentRows r{};
    r.out                 = listed ? s : (seg * pl.nprev) + id;
    const uint32_t icoord = pl.prev.coord(seg, id);
    if (icoord == FFALevelWindow::kUnused) {
        r.total = -kKeep;
        return r;
    }
    r.th             = pl.coords.get(icoord);
    r.th.i_tail      = pl.source.at(2 * seg, r.th.i_tail);
    r.th.i_head      = pl.source.at((2 * seg) + 1, r.th.i_head);
    const float tail = pl.totals[r.th.i_tail];
    const float head = pl.totals[r.th.i_head];
    r.total          = fminf(tail, head) > 0.0F ? tail + head : -kKeep;
    return r;
}

// Largest arc sums of the rows and the bounds of the parents from them. Tr
// lanes share a (row, kappa), a run of S bins each, joined over two laps; if
// there are more of these tasks than threads, they take turns.
template <uint32_t kThreads>
__device__ __forceinline__ void finish_parents(const ParentPlan& pl,
                                               const ParentShared<kThreads>& s,
                                               const ParentRows* s_par,
                                               uint32_t kP,
                                               uint32_t np,
                                               uint32_t G,
                                               uint32_t tid) {
    const BoundConsts& c = *pl.consts;
    const float* kappa   = c.kappa[pl.parts];
    const float* half    = c.half[pl.parts];
    const uint32_t n     = pl.nbins;
    const auto n_f       = static_cast<float>(n);
    const uint32_t nrows = kP * G;
    const uint32_t tasks = nrows * kSlopes;
    const uint32_t Tr    = max(1U, kThreads / tasks);
    const uint32_t S     = (n + Tr - 1) / Tr;
    const uint32_t l     = tid % Tr;
    for (uint32_t t0 = 0; t0 < tasks; t0 += kThreads / Tr) {
        const uint32_t t = t0 + (tid / Tr);
        if (t < tasks) {
            const uint32_t r = t % nrows;
            const float* row = s.rows + (r * s.pitch);
            const float sub  = kappa[t / nrows];
            float run = 0.0F, best = 0.0F, sum = 0.0F, hi = 0.0F, lo = 0.0F;
            for (uint32_t j = l * S; j < min((l + 1) * S, n); ++j) {
                const float x = row[j] - sub;
                run           = fmaxf(run, 0.0F) + x;
                best          = fmaxf(best, run);
                sum += x;
                hi = fmaxf(hi, sum);
                lo = fminf(lo, sum);
            }
            s.seg[tid]                  = sum;
            s.seg[kThreads + tid]       = hi;
            s.seg[(2 * kThreads) + tid] = sum - lo;
            s.seg[(3 * kThreads) + tid] = best;
        }
        __syncthreads();
        if (t < tasks && l == 0) {
            float cur = 0.0F, best = 0.0F;
            for (uint32_t q = 0; q < 2 * Tr; ++q) {
                const float* g = s.seg + tid + (q % Tr);
                best = fmaxf(best, fmaxf(g[3 * kThreads], cur + g[kThreads]));
                cur  = fmaxf(g[2 * kThreads], cur + g[0]);
            }
            s.slot[t] = best;
        }
        __syncthreads();
    }
    // Rounding, in units of l1 (at least the sum of |e - mean(e)| at any
    // shift): three of the scorer's prefix sums, which a lane adds up (up to 64
    // bins) or a warp 32 bins at a time; the runs above, S bins at a time and
    // 2 Tr of those; the merges and transforms. Rows less their mean are
    // summed: `base`, their sum before the series mean was taken off, counts
    // only for the merges and transforms. The runs also add up to n times
    // kappa.
    const auto runs     = static_cast<float>((3 * S) + (6 * Tr) + 3);
    const float prefix  = n <= 64 ? n_f + 2.0F : (n_f / 32.0F) + 8.0F;
    const float err     = ((3.0F * prefix) + runs + c.err) * kUlp;
    const float err_run = n_f * runs * kUlp;
    const float err0    = 2.0F * 200.0F * kUlp;
    for (uint32_t p = tid; p < np; p += kThreads) {
        if (!(s_par[p].total > 0.0F)) { // uneven, or no such parent
            pl.bound[s_par[p].out] = kKeep;
            continue;
        }
        float bound      = -kKeep;
        const float base = fabsf(s.tot[p]) + (fabsf(c.mean) * s_par[p].total);
        for (uint32_t i = 0; i < kSlopes; ++i) {
            float m = 0.0F;
            for (uint32_t g = 0; g < G; ++g) {
                m = fmaxf(m, s.slot[(((i * kP) + p) * G) + g]);
            }
            m += s.sec[(p * kSlopes) + i] + (err * s.l1[p]) + (err0 * base) +
                 (err_run * kappa[i]);
            bound =
                fmaxf(bound, (m - half[i]) + (1.0e-6F * (m + fabsf(half[i]))));
        }
        // The rounding of V is not in the margin: it counts only where E is
        // large against V, and there the parent keeps all its profiles.
        pl.bound[s_par[p].out] =
            4.0F * (s.l1[p] + base) <= s_par[p].total ? bound : kKeep;
    }
}

// Parents per block: as many as their transforms (G / 2 each) finish at once.
__host__ __device__ constexpr uint32_t fourier_parents(const MixedFFT& fft,
                                                       uint32_t G) {
    return std::max(1U, fft.fit / (G / 2));
}

// Fourier: G / 2 complex transforms of a parent's e give its rows at G
// shifts of 1 / G bin. kThreads: fft.threads.
template <uint32_t kThreads>
__global__ __launch_bounds__(kThreads) void kernel_parent_bound_fourier(
    ParentPlan pl, MixedFFT fft, uint32_t G) {
    extern __shared__ __align__(16) unsigned char smem[]; // NOLINT
    const uint32_t n     = fft.n;
    const uint32_t nf    = (n / 2) + 1;
    const uint32_t pairs = G / 2;
    const uint32_t kP    = fourier_parents(fft, G);
    auto* s_par          = reinterpret_cast<ParentRows*>(smem);
    const ParentShared<kThreads> s(smem + (kP * sizeof(ParentRows)), kP, G, n);
    auto* buf          = reinterpret_cast<float2*>(s.rows);
    const uint32_t tid = threadIdx.x;
    const uint32_t p0  = blockIdx.x * kP;
    const uint32_t np  = min(kP, pl.nparents - p0);
    const auto n_f     = static_cast<float>(n);
    const float inv_n  = 1.0F / n_f;

    if (tid < np) {
        s_par[tid] = load_parent(pl, p0 + tid);
    }
    __syncthreads();
    // Harmonics lane + i lanes of the parent p are this thread's: merged,
    // rotated to the shifts and put into the transforms. The sums give the
    // excess between grid points per range, and the norm.
    const uint32_t lanes   = kThreads / kP;
    const uint32_t p       = tid / lanes;
    const uint32_t lane    = tid - (p * lanes);
    float acc[kSlopes + 1] = {};
    if (p < np) {
        const TailHeadF th = s_par[p].th;
        const auto* fold   = static_cast<const ComplexTypeCUDA*>(pl.fold);
        const auto* tail   = fold + (static_cast<size_t>(th.i_tail) * 2 * nf);
        const auto* head   = fold + (static_cast<size_t>(th.i_head) * 2 * nf);
        // e less the series mean times v: no window of the profile changes,
        // and an offset of the series drops out.
        const auto less_mean = [&](const ComplexTypeCUDA* at) {
            return ComplexTypeCUDA{
                fmaf(-pl.consts->mean, at[nf].real(), at[0].real()),
                fmaf(-pl.consts->mean, at[nf].imag(), at[0].imag())};
        };
        const float* sec = pl.consts->secant() + ((G / 4) * kSlopes * nf);
        for (uint32_t k = lane; k < nf; k += lanes) {
            auto m = less_mean(tail + k);
            if (pl.parts == 0) {
                m = merge_c<true>(m, less_mean(head + k),
                                  fourier_phasor(k, th.shift_tail, n_f, inv_n),
                                  fourier_phasor(k, th.shift_head, n_f, inv_n));
            }
            if (k == 0) {
                s.tot[p] = m.real();
                m        = {0.0F, 0.0F}; // rows less their mean
            }
            const float sq  = fmaf(m.real(), m.real(), m.imag() * m.imag());
            const float mag = sqrtf(sq);
#pragma unroll
            for (uint32_t i = 0; i < kSlopes; ++i) {
                acc[i] += mag * sec[(i * nf) + k];
            }
            acc[kSlopes] += 2 * k == n ? sq : 2.0F * sq;
            // Transform p pairs + j: shifts j / G (real part) and
            // j / G + 1 / 2 (imaginary part).
            const float ang = static_cast<float>(k) * inv_n;
            float2 w;
            sincospif(ang, &w.y, &w.x);
            for (uint32_t j = 0; j < pairs; ++j) {
                float2 x{m.real(), m.imag()};
                if (j != 0) {
                    float2 r;
                    sincospif(ang * static_cast<float>(2 * j) /
                                  static_cast<float>(G),
                              &r.y, &r.x);
                    x = mixed_mul(x, r);
                }
                mixed_put(fft, buf + (((p * pairs) + j) * fft.size), k, x,
                          mixed_mul(x, w));
            }
        }
    }
#pragma unroll
    for (uint32_t i = 0; i <= kSlopes; ++i) {
        s.seg[(i * kThreads) + tid] = acc[i];
    }
    __syncthreads();
    for (uint32_t t = tid; t < np * (kSlopes + 1); t += kThreads) {
        const uint32_t q = t / (kSlopes + 1);
        const uint32_t i = t % (kSlopes + 1);
        float sum        = 0.0F;
        for (uint32_t l = 0; l < lanes; ++l) {
            sum += s.seg[(i * kThreads) + (q * lanes) + l];
        }
        if (i < kSlopes) {
            s.sec[(q * kSlopes) + i] = sum;
        } else {
            s.l1[q] = sqrtf(sum);
        }
    }
    for (uint32_t r = 0; r < np * pairs; r += fft.fit) {
        mixed_inverse<kThreads>(
            fft, buf + (r * fft.size), s.rows + (2 * r * s.pitch), s.pitch,
            pl.fold_scale, min(fft.fit, (np * pairs) - r), tid);
        __syncthreads();
    }
    finish_parents(pl, s, s_par, kP, np, G, tid);
}

// Time domain: whole-bin shifts, one row per parent.
constexpr uint32_t kThreadsTime = kMixedThreads;
__host__ __device__ constexpr uint32_t time_parents(uint32_t nbins) {
    uint32_t p = 32;
    while (p > 1 && p * (nbins | 1U) * 4U > 12U * 1024U) {
        p /= 2;
    }
    return p;
}

__global__
__launch_bounds__(kThreadsTime) void kernel_parent_bound_time(ParentPlan pl) {
    extern __shared__ __align__(16) unsigned char smem[]; // NOLINT
    __shared__ ParentRows s_par[32];
    const uint32_t n   = pl.nbins;
    const uint32_t kP  = time_parents(n);
    const uint32_t tid = threadIdx.x;
    const uint32_t p0  = blockIdx.x * kP;
    const uint32_t np  = min(kP, pl.nparents - p0);
    const auto* fold   = static_cast<const float*>(pl.fold);
    const ParentShared<kThreadsTime> s(smem, kP, 1, n);
    if (tid < np) {
        s_par[tid] = load_parent(pl, p0 + tid);
    }
    __syncthreads();
    for (uint32_t t = tid; t < np * n; t += kThreadsTime) {
        const uint32_t p   = t / n;
        const uint32_t j   = t - (p * n);
        const TailHeadF th = s_par[p].th;
        const auto at      = [&](uint32_t row, float shift) {
            const float* at = fold + (static_cast<size_t>(row) * 2 * n) +
                              rotate_idx(j, round_shift(shift, n), n);
            return fmaf(-pl.consts->mean, at[n], at[0]);
        };
        const float e = at(th.i_tail, th.shift_tail);
        s.rows[(p * s.pitch) + j] =
            (pl.parts == 1 ? e : e + at(th.i_head, th.shift_head)) *
            pl.fold_scale;
    }
    __syncthreads();
    if (tid < np) {
        float tot = 0.0F;
        float l1  = 0.0F;
        for (uint32_t j = 0; j < n; ++j) {
            const float e = s.rows[(tid * s.pitch) + j];
            tot += e;
        }
        for (uint32_t j = 0; j < n; ++j) {
            float& e = s.rows[(tid * s.pitch) + j];
            e -= tot / static_cast<float>(n);
            l1 += fabsf(e);
        }
        s.tot[tid] = tot;
        s.l1[tid]  = l1;
        s_par[tid].total *= pl.fold_scale;
        for (uint32_t i = 0; i < kSlopes; ++i) {
            s.sec[(tid * kSlopes) + i] = 0.0F;
        }
    }
    __syncthreads();
    finish_parents(pl, s, s_par, kP, np, 1, tid);
}

// The profiles at positions [begin, end) that remain, in order within 128.
__global__ void kernel_select(AccelParentsC parents,
                              const float* __restrict__ bound,
                              uint32_t begin,
                              uint32_t end,
                              FFALevelWindow prev,
                              FFAFinalScoreArgs args,
                              uint32_t* __restrict__ list,
                              uint32_t* __restrict__ count) {
    constexpr uint32_t R = 4;
    const uint32_t lane  = threadIdx.x % kWarpSize;
    const uint32_t s0 =
        begin + (((blockIdx.x * blockDim.x) + threadIdx.x - lane) * R);
    uint32_t id[R];
    uint32_t mask[R];
    uint32_t total = 0;
#pragma unroll
    for (uint32_t i = 0; i < R; ++i) {
        const uint32_t s = s0 + (i * kWarpSize) + lane;
        bool keep        = false;
        id[i]            = 0;
        if (s < end) {
            id[i]              = tile_order(s, args);
            const TailHeadF th = parents.get(id[i]);
            keep =
                bound[prev.at(0, th.i_tail)] + bound[prev.at(1, th.i_head)] >=
                0.0F;
        }
        mask[i] = __ballot_sync(0xFFFFFFFFU, keep);
        total += __popc(mask[i]);
    }
    if (total == 0) {
        return;
    }
    uint32_t slot = 0;
    if (lane == 0) {
        slot = atomicAdd(count, total);
    }
    slot = __shfl_sync(0xFFFFFFFFU, slot, 0);
#pragma unroll
    for (uint32_t i = 0; i < R; ++i) {
        if (((mask[i] >> lane) & 1U) != 0) {
            list[slot + __popc(mask[i] & ((1U << lane) - 1U))] = id[i];
        }
        slot += __popc(mask[i]);
    }
}

// Values of the level below along the frequencies of an accel level whose
// coordinates are not stored. The index of a parent grows by a constant step
// per frequency, so FP64 finds only the first; the next few follow in FP32.
// Where one lies so close to the edge of a cell that FP32 may be wrong, the
// larger of both cells counts.
struct ParentValues {
    const float* row; // the stored columns of the parent's accel row
    int base, shift, last_index, last_col;
    float frac, step;

    // Half @p h of the parents of row @p a from column @p col on; @p seg:
    // segment of the level below.
    __device__ __forceinline__ ParentValues(const FFAAccelResolveLevel& lvl,
                                            const FFALevelWindow& below,
                                            const float* values,
                                            uint32_t seg,
                                            uint32_t a,
                                            uint32_t col,
                                            uint32_t h) {
        const FFAAccelResolveRow r = lvl.rows[a];
        const uint32_t w = (seg * below.rows) + (r.idx_a_base / below.cols);
        const double x   = ((((lvl.cols[col] * r.w[h]) - lvl.f_min) *
                             static_cast<double>(lvl.n_freq_prev)) *
                            r.inv_range) +
                           utils::kFloatEps;
        const double x0  = floor(x);
        row              = values + (static_cast<size_t>(w) * below.width);
        shift = below.first != nullptr ? static_cast<int>(below.first[w]) : 0;
        base  = static_cast<int>(x0);
        last_index = static_cast<int>(lvl.n_freq_prev) - 1;
        last_col   = static_cast<int>(below.width) - 1;
        frac       = static_cast<float>(x - x0);
        step =
            static_cast<float>(r.w[h]) * (static_cast<float>(lvl.n_freq_prev) /
                                          static_cast<float>(lvl.n_freq_cur));
    }
    __device__ __forceinline__ float at(int index) const {
        const int col = max(0, min(index, last_index)) - shift;
        return row[max(0, min(col, last_col))];
    }
    // For the j-th frequency from the first, j < 16.
    __device__ __forceinline__ float operator[](uint32_t j) const {
        constexpr float kEdge = 1.0e-4F;
        const float x         = frac + (step * static_cast<float>(j));
        const float cell      = floorf(x);
        const float off       = x - cell;
        const int i           = base + static_cast<int>(cell);
        const float v         = at(i);
        if (off < kEdge) {
            return fmaxf(v, at(i - 1));
        }
        return off > 1.0F - kEdge ? fmaxf(v, at(i + 1)) : v;
    }
};

// Units of the accel traversal: kSelRows accel rows by kSelCols frequencies.
constexpr uint32_t kSelRows = 16;
constexpr uint32_t kSelCols = 16;

// kernel_select for an accel level whose coordinates are not stored, for the
// units [begin, end). A profile more in the list changes nothing: the scorer
// resolves it exactly.
__global__ void kernel_select_accel(FFAAccelResolveLevel lvl,
                                    const float* __restrict__ bound,
                                    uint32_t begin,
                                    uint32_t end,
                                    FFALevelWindow prev,
                                    FFAFinalScoreArgs args,
                                    uint32_t* __restrict__ list,
                                    uint32_t* __restrict__ count) {
    constexpr uint32_t kRun = kSelRows * kSelCols / kWarpSize;
    const uint32_t lane     = threadIdx.x % kWarpSize;
    const uint32_t unit =
        begin + (((blockIdx.x * blockDim.x) + threadIdx.x) / kWarpSize);
    if (unit >= end) {
        return;
    }
    const uint32_t per_group = (args.grid_cols + kSelCols - 1) / kSelCols;
    const uint32_t group     = unit / per_group;
    const uint32_t a         = (group * kSelRows) + (lane % kSelRows);
    const uint32_t c0 =
        ((unit - (group * per_group)) * kSelCols) + ((lane / kSelRows) * kRun);
    const uint32_t cols = a < args.grid_rows && c0 < args.grid_cols
                              ? min(kRun, args.grid_cols - c0)
                              : 0U;
    const uint32_t stride =
        args.col_stride != 0 ? args.col_stride : args.grid_cols;
    // Lanes past the grid read what the first profile does.
    const uint32_t a_at = cols > 0 ? a : 0U;
    const uint32_t c_at = args.col_first + (cols > 0 ? c0 : 0U);
    const ParentValues tail(lvl, prev, bound, 0, a_at, c_at, 0);
    const ParentValues head(lvl, prev, bound, 1, a_at, c_at, 1);
    uint32_t mask[kRun];
    uint32_t total = 0;
#pragma unroll
    for (uint32_t j = 0; j < kRun; ++j) {
        const bool keep = j < cols && tail[j] + head[j] >= 0.0F;
        mask[j]         = __ballot_sync(0xFFFFFFFFU, keep);
        total += __popc(mask[j]);
    }
    if (total == 0) {
        return;
    }
    uint32_t slot = 0;
    if (lane == 0) {
        slot = atomicAdd(count, total);
    }
    slot = __shfl_sync(0xFFFFFFFFU, slot, 0);
#pragma unroll
    for (uint32_t j = 0; j < kRun; ++j) {
        if (((mask[j] >> lane) & 1U) != 0) {
            list[slot + __popc(mask[j] & ((1U << lane) - 1U))] =
                (a * stride) + args.col_first + c0 + j;
        }
        slot += __popc(mask[j]);
    }
}

// The parents of kSample final profiles spread over the level.
template <class FinalParents>
__global__ void kernel_sample_parents(FinalParents parents,
                                      uint32_t ncur,
                                      FFALevelWindow prev,
                                      FFAFinalScoreArgs args,
                                      uint32_t* __restrict__ out) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    // Fractional parts of i times the golden ratio.
    const uint32_t s = static_cast<uint32_t>(
        (static_cast<uint64_t>(i * 2654435769U) * ncur) >> 32U);
    const TailHeadF th = parents.get(tile_order(s, args));
    out[2 * i]         = prev.at(0, th.i_tail);
    out[(2 * i) + 1]   = prev.at(1, th.i_head);
}

// kernel_add_sources for a parents' level whose coordinates are not stored.
__global__ void kernel_add_sources_accel(FFAAccelResolveLevel lvl,
                                         FFALevelWindow prev,
                                         FFALevelWindow source,
                                         const float* __restrict__ rows,
                                         float* __restrict__ bound) {
    constexpr uint32_t kRun = 8;
    const uint32_t runs     = (prev.width + kRun - 1) / kRun;
    const uint32_t i        = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t r        = i / runs; // (segment, accel row)
    const uint32_t c0       = (i - (r * runs)) * kRun;
    if (r >= 2 * prev.rows) {
        return;
    }
    const uint32_t seg   = r / prev.rows;
    const uint32_t first = prev.first != nullptr ? prev.first[r] : 0U;
    float* out           = bound + (static_cast<size_t>(r) * prev.width) + c0;
    const uint32_t cols  = min(kRun, prev.width - c0);
    if (first == FFALevelWindow::kUnused) {
        for (uint32_t j = 0; j < cols; ++j) {
            out[j] = -kKeep;
        }
        return;
    }
    const uint32_t a = r - (seg * prev.rows);
    const ParentValues tail(lvl, source, rows, 2 * seg, a, first + c0, 0);
    const ParentValues head(lvl, source, rows, (2 * seg) + 1, a, first + c0, 1);
    for (uint32_t j = 0; j < cols; ++j) {
        out[j] = tail[j] + head[j];
    }
}

__global__ void kernel_sample_count(const float* __restrict__ bound,
                                    uint32_t parts,
                                    uint32_t* __restrict__ count) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    float sum        = 0.0F;
    for (uint32_t p = 0; p < parts; ++p) {
        sum += bound[(parts * i) + p];
    }
    if (sum >= 0.0F) {
        atomicAdd(count, 1U);
    }
}

// The four source rows of the sampled profiles, from their two parents.
__global__ void kernel_sample_sources(ParentCoords coords,
                                      FFALevelWindow prev,
                                      FFALevelWindow source,
                                      uint32_t nprev,
                                      const uint32_t* __restrict__ parents,
                                      uint32_t* __restrict__ out) {
    const uint32_t i   = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint32_t seg = parents[i] / nprev;
    const TailHeadF th = coords.get(prev.coord(seg, parents[i] % nprev));
    out[2 * i]         = source.at(2 * seg, th.i_tail);
    out[(2 * i) + 1]   = source.at((2 * seg) + 1, th.i_head);
}

// Bounds of the parents: the sums of those of their two source rows.
__global__ void kernel_add_sources(ParentCoords coords,
                                   FFALevelWindow prev,
                                   FFALevelWindow source,
                                   uint32_t nprev,
                                   const float* __restrict__ rows,
                                   float* __restrict__ bound) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= 2 * nprev) {
        return;
    }
    const uint32_t seg    = i / nprev;
    const uint32_t icoord = prev.coord(seg, i - (seg * nprev));
    if (icoord == FFALevelWindow::kUnused) {
        bound[i] = -kKeep;
        return;
    }
    const TailHeadF th = coords.get(icoord);
    bound[i]           = rows[source.at(2 * seg, th.i_tail)] +
                         rows[source.at((2 * seg) + 1, th.i_head)];
}

// Shared memory of a block of kernel_parent_bound_fourier.
SizeType fourier_smem(const MixedFFT& fft, uint32_t grid) {
    const uint32_t kp = fourier_parents(fft, grid);
    const uint32_t at =
        fft.threads == kMixedThreads
            ? ParentShared<kMixedThreads>::rows_at(kp, grid)
            : ParentShared<kMixedThreadsMany>::rows_at(kp, grid);
    return (kp * sizeof(ParentRows)) + at +
           (SizeType{kp} * (grid / 2) * fft.size * sizeof(float2));
}

void launch_parents(const ParentPlan& pl,
                    const ComplexTypeCUDA* fft_table,
                    uint32_t grid,
                    cudaStream_t stream) {
    if (fft_table == nullptr) {
        const uint32_t kp   = time_parents(pl.nbins);
        const uint32_t smem = ParentShared<kThreadsTime>::rows_at(kp, 1) +
                              (kp * (pl.nbins | 1U) * sizeof(float));
        const auto kernel   = kernel_parent_bound_time;
        cuda_utils::set_kernel_dynamic_smem(kernel, smem);
        kernel<<<(pl.nparents + kp - 1) / kp, kThreadsTime, smem, stream>>>(pl);
        return;
    }
    MixedFFT fft      = make_mixed_fft(pl.nbins);
    fft.table         = reinterpret_cast<const float2*>(fft_table);
    const uint32_t kp = fourier_parents(fft, grid);
    const auto smem   = static_cast<uint32_t>(fourier_smem(fft, grid));
    const auto launch = [&]<uint32_t T>() {
        const auto kernel = kernel_parent_bound_fourier<T>;
        cuda_utils::set_kernel_dynamic_smem(kernel, smem);
        kernel<<<(pl.nparents + kp - 1) / kp, T, smem, stream>>>(pl, fft, grid);
    };
    fft.threads == kMixedThreads
        ? launch.template operator()<kMixedThreads>()
        : launch.template operator()<kMixedThreadsMany>();
}

template <class Run>
void with_final_parents(const FFAParentLevels& lv, const Run& run) {
    if (lv.final_level != nullptr) {
        run(AccelParentsCComputed{*lv.final_level});
    } else {
        run(AccelParentsC{lv.coords_final});
    }
}

// Arithmetic operations of a final profile (two levels merged, one transform
// of e and v), of a parent and of a source row (e only, on 2 and 4 points per
// bin; in the time domain one).
struct OperationCounts {
    double profile;
    double parent[2];
    double source[2];
};
OperationCounts operation_counts(uint32_t nbins, bool fourier) {
    const auto n = static_cast<double>(nbins);
    // Scans: 4 per bin and slope for a bound, about as many for a profile.
    const double scan = 4.0 * kSlopes * n;
    if (!fourier) {
        // A merge of e or v is a load and an addition per bin.
        return {.profile = (6.0 * 2.0 * n) + scan,
                .parent  = {(2.0 * n) + scan, (2.0 * n) + scan},
                .source  = {scan, scan}};
    }
    // Merges: two phasors of about 30 per harmonic, 14 for each of e and v.
    const double nf    = (n / 2.0) + 1.0;
    const double merge = 60.0 * nf;
    const double each  = 14.0 * nf;
    double transform   = 5.0 * n * std::log2(n);
    const MixedFFT fft = make_mixed_fft(nbins);
    if (fft.chirp()) {
        const auto m = static_cast<double>(fft.m);
        transform    = 2.0 * 5.0 * m * std::log2(m);
    }
    OperationCounts c{};
    c.profile = (3.0 * (merge + (2.0 * each))) + transform + scan;
    for (int g = 0; g < 2; ++g) {
        const double pairs = 1 << g; // of shifted copies, one transform each
        c.source[g]        = pairs * (transform + (2.0 * scan));
        c.parent[g]        = merge + each + c.source[g];
    }
    return c;
}

void read_back(uint32_t* out,
               const uint32_t* in,
               SizeType n,
               cudaStream_t stream) {
    cuda_utils::check_cuda_call(cudaMemcpyAsync(out, in, n * sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream),
                                "FFAParentBound: count copy failed");
    cuda_utils::check_cuda_call(cudaStreamSynchronize(stream),
                                "FFAParentBound: synchronize failed");
}

} // namespace

FFAParentBound::FFAParentBound(const FFAParentLevels& levels,
                               const FFAFinalScoreArgs& args,
                               void* scratch,
                               SizeType scratch_bytes,
                               cudaStream_t stream)
    : m_levels(levels),
      m_args(args),
      m_stream(stream) {
    const uint32_t nbins = levels.nbins;
    // The bound holds for the boxcar GLRT, for windows of 1 to nbins - 1 bins,
    // only above the score of a profile without a valid window (0), and for
    // rows in the units of the source folds.
    const float unit = levels.fourier ? 1.0F / static_cast<float>(nbins) : 1.0F;
    if (args.fold_scale != unit ||
        args.score_mode != detection::ScoreMode::kBoxcarGlrt ||
        args.threshold < 4.0F || args.wmax == 0 || args.wmax >= nbins ||
        (levels.fourier ? args.fft_table == nullptr
                        : !ffa_final_score_time_on_chip(nbins))) {
        return;
    }
    // constants | totals of V | bounds | list of the profiles that remain
    auto* at        = static_cast<std::byte*>(scratch);
    const auto take = [&](SizeType bytes) {
        std::byte* p = at;
        at += ((bytes + 255) / 256) * 256;
        return p;
    };
    m_consts = take(sizeof(BoundConsts) +
                    (levels.fourier ? 2 * kSlopes * ((nbins / 2) + 1) : 0U) *
                        sizeof(float));
    m_count  = reinterpret_cast<uint32_t*>(take(4 * sizeof(uint32_t)));
    m_totals = reinterpret_cast<float*>(
        take(SizeType{4} * levels.ncoords_src * sizeof(float)));
    m_rows = reinterpret_cast<float*>(
        take(SizeType{4} * levels.ncoords_src * sizeof(float)));
    m_bound = reinterpret_cast<float*>(
        take(SizeType{2} * levels.ncoords_prev * sizeof(float)));
    m_list = reinterpret_cast<uint32_t*>(at);
    const auto used =
        static_cast<SizeType>(at - static_cast<std::byte*>(scratch));
    if (scratch_bytes < used + (6 * kSample * sizeof(uint32_t)) ||
        levels.ncoords_cur < 16 * kSample ||
        levels.ncoords_prev < 2 * kSample) {
        return;
    }
    // 64 bits: units at the edges of a narrow grid are mostly empty.
    SizeType positions = levels.ncoords_cur;
    m_piece            = static_cast<uint32_t>(std::min<SizeType>(
        (scratch_bytes - used) / sizeof(uint32_t), levels.ncoords_cur));
    if (levels.final_level != nullptr) {
        constexpr uint32_t kUnit = kSelRows * kSelCols;
        positions = SizeType{(args.grid_rows + kSelRows - 1) / kSelRows} *
                    ((args.grid_cols + kSelCols - 1) / kSelCols) * kUnit;
        m_piece   = (m_piece / kUnit) * kUnit;
    }
    if (positions > UINT32_MAX) {
        return; // select() counts in 32 bits
    }
    m_positions = static_cast<uint32_t>(positions);

    BoundConsts init{};
    std::fill_n(init.t_min, 4, 0x7f000000);
    cuda_utils::check_cuda_call(cudaMemcpyAsync(m_consts, &init,
                                                sizeof(BoundConsts),
                                                cudaMemcpyHostToDevice, stream),
                                "FFAParentBound: constants copy failed");
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(m_count, 0, 4 * sizeof(uint32_t), stream),
        "FFAParentBound: count reset failed");
    auto* consts        = static_cast<BoundConsts*>(m_consts);
    const auto* fold    = static_cast<const float*>(levels.fold_in);
    const uint32_t runs = 4 * ((levels.ncoords_src + 31) / 32);
    if (levels.fourier) {
        kernel_v_total<true><<<(runs + 3) / 4, 128, 0, stream>>>(
            fold, levels.ncoords_src, nbins, args.source, consts, m_totals);
        const uint32_t terms = kSlopes * ((nbins / 2) + 1);
        kernel_secant<<<(terms + 127) / 128, 128, 0, stream>>>(
            args.widths, args.nwidths, args.wmax, nbins, consts);
    } else {
        kernel_v_total<false><<<(runs + 3) / 4, 128, 0, stream>>>(
            fold, levels.ncoords_src, nbins, args.source, consts, m_totals);
    }
    // Radix-2 steps of the scorer's inverse transform. Bluestein's algorithm:
    // two transforms and 7 for the products and the gain of its kernel, which
    // covers the worst case of every length (docs/fft.md).
    double fft_steps = 0.0;
    int ngrids       = 1;
    if (levels.fourier) {
        const MixedFFT fft = make_mixed_fft(nbins);
        fft_steps          = std::log2(static_cast<double>(fft.m));
        if (fft.chirp()) {
            fft_steps = (2.0 * fft_steps) + 7.0;
        }
        // The finer grid needs more shared memory: above 1024 bins more than
        // some devices have.
        ngrids =
            fourier_smem(fft, 4) <= cuda_utils::get_max_shared_memory_optin()
                ? 2
                : 1;
    }
    kernel_bound_consts<<<1, 1, 0, stream>>>(
        fold, levels.fourier, levels.ncoords_src, nbins, args.wmax,
        args.threshold, fft_steps, m_totals, consts);

    // Worth it, from which rows, and on which grid? A sample of final profiles
    // tells how many remain, operation_counts what each choice costs.
    auto* rows_l = m_list + (2 * kSample);
    with_final_parents(levels, [&](const auto& parents) {
        kernel_sample_parents<<<kSample / 256, 256, 0, stream>>>(
            parents, levels.ncoords_cur, levels.prev, args, m_list);
    });
    kernel_sample_sources<<<2 * kSample / 256, 256, 0, stream>>>(
        parent_coords(levels), levels.prev, args.source, levels.ncoords_prev,
        m_list, rows_l);
    for (int p = 0; p < 2; ++p) {
        for (int g = 0; g < ngrids; ++g) {
            m_parts = static_cast<uint32_t>(p);
            m_grid  = 2U << static_cast<uint32_t>(g);
            compute(p == 0 ? m_list : rows_l, kParts(p) * kSample, m_bound);
            kernel_sample_count<<<kSample / 256, 256, 0, stream>>>(
                m_bound, kParts(p), m_count + (2 * p) + g);
        }
    }
    cuda_utils::check_last_cuda_error("FFAParentBound launch failed");
    std::array<uint32_t, 4> left{};
    read_back(left.data(), m_count, left.size(), stream);
    constexpr double kWorth   = 0.9;
    double least              = kWorth;
    const OperationCounts ops = operation_counts(nbins, levels.fourier);
    for (int p = 0; p < 2; ++p) {
        for (int g = 0; g < ngrids; ++g) {
            const double per_row = p == 0 ? ops.parent[g] / ops.profile
                                          : ops.source[g] / ops.profile;
            const double rows =
                kParts(p) * static_cast<double>(p == 0 ? levels.ncoords_prev
                                                       : levels.ncoords_src);
            const double work =
                (static_cast<double>(left[(2 * p) + g]) / kSample) +
                (per_row * rows / static_cast<double>(levels.ncoords_cur));
            if (work < least) {
                least    = work;
                m_parts  = static_cast<uint32_t>(p);
                m_grid   = 2U << static_cast<uint32_t>(g);
                m_active = true;
            }
        }
    }
    if (!m_active) {
        return;
    }
    if (m_parts == 0) {
        compute(nullptr, 2 * levels.ncoords_prev, m_bound);
        return;
    }
    compute(nullptr, 4 * levels.ncoords_src, m_rows);
    if (levels.prev_level != nullptr) {
        const uint32_t runs =
            2 * levels.prev.rows * ((levels.prev.width + 7) / 8);
        kernel_add_sources_accel<<<(runs + 127) / 128, 128, 0, stream>>>(
            *levels.prev_level, levels.prev, args.source, m_rows, m_bound);
    } else {
        kernel_add_sources<<<((2 * levels.ncoords_prev) + 255) / 256, 256, 0,
                             stream>>>(parent_coords(levels), levels.prev,
                                       args.source, levels.ncoords_prev, m_rows,
                                       m_bound);
    }
    cuda_utils::check_last_cuda_error("kernel_add_sources launch failed");
}

void FFAParentBound::compute(const uint32_t* parents,
                             uint32_t nparents,
                             float* bound) {
    // Rows of the parents' level that share source rows run together.
    FFAFinalScoreArgs order{};
    order.grid_cols = m_levels.prev.width;
    order.grid_rows = m_levels.prev.rows;
    order.tile_rows = 4;
    const ParentPlan pl{.fold       = m_levels.fold_in,
                        .coords     = parent_coords(m_levels),
                        .consts     = static_cast<BoundConsts*>(m_consts),
                        .totals     = m_totals,
                        .parts      = m_parts,
                        .parents    = parents,
                        .bound      = bound,
                        .nparents   = nparents,
                        .nprev      = m_levels.ncoords_prev,
                        .nsrc       = m_levels.ncoords_src,
                        .nbins      = m_levels.nbins,
                        .fold_scale = m_args.fold_scale,
                        .order      = order,
                        .prev       = m_levels.prev,
                        .source     = m_args.source};
    launch_parents(pl, m_levels.fourier ? m_args.fft_table : nullptr, m_grid,
                   m_stream);
    cuda_utils::check_last_cuda_error("FFAParentBound launch failed");
}

uint32_t FFAParentBound::select(uint32_t begin) {
    const uint32_t end = static_cast<uint32_t>(
        std::min<uint64_t>(uint64_t{begin} + m_piece, m_positions));
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(m_count, 0, sizeof(uint32_t), m_stream),
        "FFAParentBound: count reset failed");
    if (m_levels.final_level != nullptr) {
        constexpr uint32_t kUnit = kSelRows * kSelCols;
        const uint32_t units     = (end - begin) / kUnit;
        kernel_select_accel<<<(units + 3) / 4, 128, 0, m_stream>>>(
            *m_levels.final_level, m_bound, begin / kUnit, end / kUnit,
            m_levels.prev, m_args, m_list, m_count);
    } else {
        kernel_select<<<((end - begin) + 511) / 512, 128, 0, m_stream>>>(
            AccelParentsC{m_levels.coords_final}, m_bound, begin, end,
            m_levels.prev, m_args, m_list, m_count);
    }
    cuda_utils::check_last_cuda_error("kernel_select launch failed");
    uint32_t n = 0;
    read_back(&n, m_count, 1, m_stream);
    return n;
}

} // namespace loki::core

#include "lib/cuda/ffa_parent_bound_cuda.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <cuda_runtime.h>

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/ffa_portable_fft.cuh"
#include "lib/cuda/ffa_score_device.cuh"

namespace loki::core {

namespace {

using namespace detail; // NOLINT(google-build-using-namespace): device helpers

constexpr uint32_t kThreads = 128;
constexpr float kUlp        = 0x1p-24F; // half an ulp of 1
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

struct BoundConsts {
    float kappa[kSlopes];
    float half[kSlopes]; // half of the least T g(V_W) - 2 kappa w
    float dev[kSlopes];  // unevenness of V, times |sum of e| of the parent
    // Smallest and largest total of V of the rows of each source segment
    // (floats >= 0, which order as integers).
    int t_min[4], t_max[4];
    // Per grid of 1/2 and 1/4 bin: [kSlopes][nbins / 2 + 1], times the moduli
    // of the spectrum.
    float secant[2][kSlopes * 513];
};

struct ParentPlan {
    const void* fold;
    coord::FFACoordDPtrs coords; // of the parents' level
    const BoundConsts* consts;
    const float* totals;     // per source row, see kernel_v_total
    const uint32_t* parents; // (segment, coordinate) indices, or null: all
    float* bound;            // [nparents]
    uint32_t nparents, nprev, nsrc, nbins;
    float fold_scale;
    FFAFinalScoreArgs order; // traversal of a parent segment
};

// Total of V of every source row, or -kKeep if a bin of V is uneven at some
// shift. 8 rows in flight per warp.
template <bool kFourier>
__global__ void kernel_v_total(const float* __restrict__ fold,
                               uint32_t nsrc,
                               uint32_t nbins,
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
            const bool even =
                t0 > 0.0F &&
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
__global__ void kernel_bound_consts(uint32_t nbins,
                                    uint32_t wmax,
                                    float threshold,
                                    double fft_steps,
                                    BoundConsts* __restrict__ c) {
    const auto n = static_cast<double>(nbins);
    const auto u = static_cast<double>(kUlp);
    double t_lo  = 0.0;
    double t_hi  = 0.0;
    for (int s = 0; s < 4; ++s) {
        t_lo += static_cast<double>(__int_as_float(c->t_min[s]));
        t_hi += static_cast<double>(__int_as_float(c->t_max[s]));
    }
    const double mean  = t_hi / n;
    const double t_cut = static_cast<double>(threshold) * (1.0 - 0x1p-16);
    const double r     = 1.0001 * static_cast<double>(kEvenV);
    const double v0    = t_lo / n * (1.0 - r);
    const double v1    = mean * (1.0 + r);
    // Rounding of the scorer's window sums of V - mean(V).
    const double ev = 4.0 * n * u * ((n * (v1 - v0)) + (4.0 * mean));
    // Rounding of v that reaches e in their common complex transform.
    const double leak = 16.0 * fft_steps * u * sqrt(n) * v1;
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
        const double kappa = 0.5 * t_cut * fmax(b, 0.0) * sqrt(mean);
        double least       = 1.0e300;
        for (int k = 0; k < 4; ++k) {
            const double w = k < 2 ? w1 : w2;
            const double x =
                fmax((k % 2) == 0 ? (w * v0) - ev : (w * v1) + ev, 0.0);
            const double g = sqrt(fmax(x * (t_lo - x) / t_lo, 0.0));
            least          = fmin(least, (t_cut * g) - (2.0 * kappa * w));
        }
        least -= (leak * sqrt(w2)) + (32.0 * n * n * u * kappa);
        c->kappa[i] = static_cast<float>(kappa);
        // t_lo > t_hi: a segment without an even row.
        c->half[i] = t_lo <= t_hi && v0 > 2.0 * ev
                         ? static_cast<float>(0.5 * least)
                         : -kKeep;
        c->dev[i]  = static_cast<float>(3.003 * r * w2 / n);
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
                // k w mod 2 nbins: sinpi of the exact fraction
                const uint32_t m = (k * widths[iw]) % (2 * nbins);
                const float s    = fabsf(
                    sinpif(static_cast<float>(m) / static_cast<float>(nbins)));
                most = fmaxf(most, s / sinpif(a));
            }
        }
        most = (most + 1.0e-5F) * 1.0001F * (2 * k == nbins ? 1.0F : 2.0F) /
               static_cast<float>(nbins);
        for (int g = 0; g < 2; ++g) {
            const float x   = sinpif(a / (g == 0 ? 4.0F : 8.0F));
            c->secant[g][t] = most * 2.0F * x * x; // 1 - cos
        }
    } else {
        c->secant[0][t] = 0.0F;
        c->secant[1][t] = 0.0F;
    }
}

// Shared arrays of a block of kP parents, G rows of e at sub-bin shifts each.
// seg and slot are written after the transforms, whose buffers they reuse.
struct ParentShared {
    float* seg;  // [4][kThreads]
    float* slot; // [kSlopes][kP G]
    float* rows; // [kP G][pitch]
    float* sec;  // [kP][kSlopes]
    float* tot;  // [kP]
    float* l1;   // [kP]
    uint32_t pitch;

    __device__ __forceinline__ ParentShared(unsigned char* reused,
                                            unsigned char* own,
                                            uint32_t kP,
                                            uint32_t G,
                                            uint32_t nbins)
        : seg(reinterpret_cast<float*>(reused)),
          slot(seg + (4 * kThreads)),
          rows(reinterpret_cast<float*>(own)),
          sec(rows + (kP * G * (nbins | 1U))),
          tot(sec + (kP * kSlopes)),
          l1(tot + kP),
          pitch(nbins | 1U) {}
    __host__ __device__ static constexpr uint32_t reused_bytes(uint32_t kP,
                                                               uint32_t G) {
        return ((4 * kThreads) + (kSlopes * kP * G)) * 4;
    }
    static constexpr uint32_t
    own_bytes(uint32_t kP, uint32_t G, uint32_t nbins) {
        return ((kP * G * (nbins | 1U)) + (kP * (kSlopes + 2))) * 4;
    }
};

// Source rows and shifts of a parent, its place in the output, and the total
// of its V (negative: uneven).
struct ParentRows {
    TailHeadF th;
    uint32_t out;
    float total;
};
__device__ __forceinline__ ParentRows load_parent(const ParentPlan& pl,
                                                  uint32_t s) {
    const bool listed  = pl.parents != nullptr;
    const uint32_t at  = listed ? pl.parents[s] : s;
    const uint32_t seg = at / pl.nprev;
    const uint32_t row = at - (seg * pl.nprev);
    const uint32_t id  = listed ? row : tile_order(row, pl.order);
    ParentRows r{};
    r.th = AccelParentsC{pl.coords}.get(id);
    r.th.i_tail += 2 * seg * pl.nsrc;
    r.th.i_head += ((2 * seg) + 1) * pl.nsrc;
    r.out            = listed ? s : (seg * pl.nprev) + id;
    const float tail = pl.totals[r.th.i_tail];
    const float head = pl.totals[r.th.i_head];
    r.total          = fminf(tail, head) > 0.0F ? tail + head : -kKeep;
    return r;
}

// Largest arc sums of the rows and the bounds of the parents from them. Tr
// lanes share a (row, kappa), a run of S bins each, joined over two laps.
__device__ __forceinline__ void finish_parents(const ParentPlan& pl,
                                               const ParentShared& s,
                                               const ParentRows* s_par,
                                               uint32_t kP,
                                               uint32_t np,
                                               uint32_t G,
                                               uint32_t tid) {
    const BoundConsts& c = *pl.consts;
    const uint32_t n     = pl.nbins;
    const auto n_f       = static_cast<float>(n);
    const uint32_t nrows = kP * G;
    const uint32_t tasks = nrows * kSlopes;
    const uint32_t Tr    = max(1U, kThreads / tasks);
    const uint32_t S     = (n + Tr - 1) / Tr;
    const uint32_t t     = tid / Tr;
    const uint32_t l     = tid % Tr;
    if (t < tasks) {
        const uint32_t r = t % nrows;
        const float* row = s.rows + (r * s.pitch);
        const float sub  = (s.tot[r / G] / n_f) + c.kappa[t / nrows];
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
    // Rounding of the scorer's sums, of the merges and transforms, and of the
    // sums here, in units of l1 (at least the sum of |e| at any shift).
    const float err = 2.0F * ((8.0F * n_f) + 200.0F) * kUlp;
    for (uint32_t p = tid; p < np; p += kThreads) {
        float bound = -kKeep;
        for (uint32_t i = 0; i < kSlopes; ++i) {
            float m = 0.0F;
            for (uint32_t g = 0; g < G; ++g) {
                m = fmaxf(m, s.slot[(((i * kP) + p) * G) + g]);
            }
            m += s.sec[(p * kSlopes) + i] + (err * s.l1[p]) +
                 (c.dev[i] * fabsf(s.tot[p]));
            bound = fmaxf(bound,
                          (m - c.half[i]) + (1.0e-6F * (m + fabsf(c.half[i]))));
        }
        // The rounding of V is not in the margin: it counts only where E is
        // large against V, and there the parent keeps all its profiles.
        pl.bound[s_par[p].out] =
            4.0F * s.l1[p] <= s_par[p].total ? bound : kKeep;
    }
}

template <uint32_t M>
using ParentFFT =
    PortableFFT<M, (M <= 128 ? 4 : 8), kThreads / (M / (M <= 128 ? 4 : 8))>;

template <uint32_t M, uint32_t G> struct ParentLayout {
    static constexpr uint32_t kNF = (M / 2) + 1;
    // Parents whose transforms fill whole rounds; rows as small as in the
    // fused scorer (RowLayout::kMaxRowBytes), so that blocks share an SM.
    static constexpr uint32_t kUnit =
        std::max(1U, (2 * ParentFFT<M>::ffts_per_block) / G);
    static constexpr uint32_t kWant =
        std::min(8U, (12U * 1024U) / (G * (M + 1) * 4U));
    // At least one lane per row and kappa.
    static constexpr uint32_t kP =
        std::min(std::max(kUnit, (kWant / kUnit) * kUnit),
                 std::bit_floor(kThreads / (G * kSlopes)));
    // The transforms' buffers, the spectra and their moduli; then the maxima.
    static constexpr uint32_t kReused =
        std::max(ParentFFT<M>::shared_memory_size + (kP * kNF * 12),
                 ParentShared::reused_bytes(kP, G));
    static constexpr uint32_t kBytes =
        kReused + ParentShared::own_bytes(kP, G, M);
};

// Fourier: G / 2 complex transforms of a parent's e give its rows at G
// shifts of 1 / G bin.
template <uint32_t M, uint32_t G>
__global__
__launch_bounds__(kThreads) void kernel_parent_bound_fourier(ParentPlan pl) {
    using FFT               = ParentFFT<M>;
    using L                 = ParentLayout<M, G>;
    constexpr uint32_t kP   = L::kP;
    constexpr uint32_t kNF  = L::kNF;
    constexpr uint32_t F    = FFT::ffts_per_block;
    constexpr uint32_t kEpt = FFT::elements_per_thread;
    extern __shared__ __align__(16) unsigned char smem[]; // NOLINT
    __shared__ ParentRows s_par[kP];
    auto* fft_smem = reinterpret_cast<float2*>(smem);
    auto* half     = fft_smem + (F * M);
    auto* mag      = reinterpret_cast<float*>(half + (kP * kNF));
    const ParentShared s(smem, smem + L::kReused, kP, G, M);
    const uint32_t tid = (threadIdx.y * blockDim.x) + threadIdx.x;
    const uint32_t p0  = blockIdx.x * kP;
    const uint32_t np  = min(kP, pl.nparents - p0);
    const auto n_f     = static_cast<float>(M);
    const float inv_n  = 1.0F / n_f;
    const auto* fold   = static_cast<const ComplexTypeCUDA*>(pl.fold);

    if (tid < np) {
        s_par[tid] = load_parent(pl, p0 + tid);
    }
    __syncthreads();
    for (uint32_t t = tid; t < np * kNF; t += kThreads) {
        const uint32_t k   = t % kNF;
        const TailHeadF th = s_par[t / kNF].th;
        const auto m =
            merge_c<true>(fold[(static_cast<size_t>(th.i_tail) * 2 * kNF) + k],
                          fold[(static_cast<size_t>(th.i_head) * 2 * kNF) + k],
                          fourier_phasor(k, th.shift_tail, n_f, inv_n),
                          fourier_phasor(k, th.shift_head, n_f, inv_n));
        half[t] = {m.real(), m.imag()};
        mag[t]  = sqrtf(fmaf(m.real(), m.real(), m.imag() * m.imag()));
    }
    __syncthreads();
    // Excess between grid points per range, and the norm (task kSlopes). Ts
    // lanes per task; the rows are not in use yet and take the parts.
    {
        constexpr uint32_t kTasks = kP * (kSlopes + 1);
        constexpr uint32_t Ts     = std::max(1U, kThreads / kTasks);
        for (uint32_t t = tid; t < kTasks * Ts; t += kThreads) {
            const uint32_t p = (t / Ts) % kP;
            const uint32_t i = (t / Ts) / kP;
            const float* x   = mag + (p * kNF);
            float acc        = 0.0F;
            for (uint32_t k = t % Ts; p < np && k < kNF; k += Ts) {
                const float two = (k == 0 || 2 * k == M) ? 1.0F : 2.0F;
                acc += x[k] * (i < kSlopes
                                   ? pl.consts->secant[G / 4][(i * kNF) + k]
                                   : two * x[k]);
            }
            s.rows[t] = acc;
        }
        __syncthreads();
        for (uint32_t t = tid; t < np * (kSlopes + 1); t += kThreads) {
            const uint32_t p = t / (kSlopes + 1);
            const uint32_t i = t % (kSlopes + 1);
            float acc        = 0.0F;
            for (uint32_t q = 0; q < Ts; ++q) {
                acc += s.rows[(((i * kP) + p) * Ts) + q];
            }
            if (i < kSlopes) {
                s.sec[(p * kSlopes) + i] = acc;
            } else {
                s.l1[p]  = sqrtf(acc);
                s.tot[p] = half[p * kNF].x;
            }
        }
        __syncthreads();
    }
    // Transform q = parent * (G / 2) + pair: shifts pair / G (real part) and
    // pair / G + 1 / 2 (imaginary part).
    constexpr uint32_t kTasks = kP * (G / 2);
    for (uint32_t r = 0; r < kTasks; r += F) {
        const uint32_t q    = r + threadIdx.y;
        const uint32_t p    = q / (G / 2);
        const uint32_t pair = q % (G / 2);
        const bool active   = q < kTasks && p < np;
        float2 a[kEpt];
#pragma unroll
        for (uint32_t i = 0; i < kEpt; ++i) {
            const uint32_t j = threadIdx.x + (i * FFT::stride);
            a[i]             = {0.0F, 0.0F};
            if (active) {
                const uint32_t k = j < kNF ? j : M - j;
                const auto ang   = static_cast<float>(k) * inv_n;
                float2 x         = half[(p * kNF) + k];
                float2 w;
                if (G > 2 && pair != 0) {
                    sincospif(ang * static_cast<float>(2 * pair) /
                                  static_cast<float>(G),
                              &w.y, &w.x);
                    x = pfft_mul(x, w);
                }
                sincospif(ang, &w.y, &w.x);
                float2 y = pfft_mul(x, w);
                if (j == 0 || 2 * j == M) {
                    x.y = 0.0F;
                    y.y = 0.0F;
                } else if (j >= kNF) {
                    x.y = -x.y;
                    y.y = -y.y;
                }
                a[i] = {x.x - y.y, -(x.y + y.x)}; // conj(x + i y)
            }
        }
        FFT().execute(a, fft_smem);
        if (active) {
            float* row = s.rows + (((p * G) + (2 * pair)) * s.pitch);
#pragma unroll
            for (uint32_t i = 0; i < kEpt; ++i) {
                const uint32_t j = threadIdx.x + (i * FFT::stride);
                row[j]           = a[i].x * pl.fold_scale;
                row[s.pitch + j] = -a[i].y * pl.fold_scale;
            }
        }
        FFT::sync();
    }
    __syncthreads();
    finish_parents(pl, s, s_par, kP, np, G, tid);
}

// Time domain: whole-bin shifts, one row per parent.
__host__ __device__ constexpr uint32_t time_parents(uint32_t nbins) {
    uint32_t p = 32;
    while (p > 1 && p * (nbins | 1U) * 4U > 12U * 1024U) {
        p /= 2;
    }
    return p;
}

__global__
__launch_bounds__(kThreads) void kernel_parent_bound_time(ParentPlan pl) {
    extern __shared__ __align__(16) unsigned char smem[]; // NOLINT
    __shared__ ParentRows s_par[32];
    const uint32_t n   = pl.nbins;
    const uint32_t kP  = time_parents(n);
    const uint32_t tid = threadIdx.x;
    const uint32_t p0  = blockIdx.x * kP;
    const uint32_t np  = min(kP, pl.nparents - p0);
    const auto* fold   = static_cast<const float*>(pl.fold);
    const ParentShared s(smem, smem + ParentShared::reused_bytes(kP, 1), kP, 1,
                         n);
    if (tid < np) {
        s_par[tid] = load_parent(pl, p0 + tid);
    }
    __syncthreads();
    for (uint32_t t = tid; t < np * n; t += kThreads) {
        const uint32_t p   = t / n;
        const uint32_t j   = t - (p * n);
        const TailHeadF th = s_par[p].th;
        const auto at      = [&](uint32_t row, float shift) {
            return fold[(static_cast<size_t>(row) * 2 * n) +
                        rotate_idx(j, round_shift(shift, n), n)];
        };
        s.rows[(p * s.pitch) + j] =
            (at(th.i_tail, th.shift_tail) + at(th.i_head, th.shift_head)) *
            pl.fold_scale;
    }
    __syncthreads();
    if (tid < np) {
        float tot = 0.0F;
        float l1  = 0.0F;
        for (uint32_t j = 0; j < n; ++j) {
            const float e = s.rows[(tid * s.pitch) + j];
            tot += e;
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
template <class FinalParents>
__global__ void kernel_select(FinalParents parents,
                              const float* __restrict__ bound,
                              uint32_t begin,
                              uint32_t end,
                              uint32_t nprev,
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
            keep = bound[th.i_tail] + bound[nprev + th.i_head] >= 0.0F;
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

// The parents of kSample final profiles spread over the level.
template <class FinalParents>
__global__ void kernel_sample_parents(FinalParents parents,
                                      uint32_t ncur,
                                      uint32_t nprev,
                                      uint32_t* __restrict__ out) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    // Fractional parts of i times the golden ratio.
    const uint32_t id = static_cast<uint32_t>(
        (static_cast<uint64_t>(i * 2654435769U) * ncur) >> 32U);
    const TailHeadF th = parents.get(id);
    out[2 * i]         = th.i_tail;
    out[(2 * i) + 1]   = nprev + th.i_head;
}

__global__ void kernel_sample_count(const float* __restrict__ bound,
                                    uint32_t* __restrict__ count) {
    const uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (bound[2 * i] + bound[(2 * i) + 1] >= 0.0F) {
        atomicAdd(count, 1U);
    }
}

template <uint32_t M, uint32_t G>
void launch_fourier(const ParentPlan& pl, cudaStream_t stream) {
    using L           = ParentLayout<M, G>;
    const auto kernel = kernel_parent_bound_fourier<M, G>;
    cuda_utils::set_kernel_dynamic_smem(kernel, L::kBytes);
    kernel<<<(pl.nparents + L::kP - 1) / L::kP, ParentFFT<M>::block_dim,
             L::kBytes, stream>>>(pl);
}

void launch_parents(const ParentPlan& pl,
                    bool fourier,
                    uint32_t grid,
                    cudaStream_t stream) {
    if (!fourier) {
        const uint32_t kp   = time_parents(pl.nbins);
        const uint32_t smem = ParentShared::reused_bytes(kp, 1) +
                              ParentShared::own_bytes(kp, 1, pl.nbins);
        const auto kernel   = kernel_parent_bound_time;
        cuda_utils::set_kernel_dynamic_smem(kernel, smem);
        kernel<<<(pl.nparents + kp - 1) / kp, kThreads, smem, stream>>>(pl);
        return;
    }
    const auto run = [&]<uint32_t M>() {
        if (pl.nbins == M) {
            grid == 2 ? launch_fourier<M, 2>(pl, stream)
                      : launch_fourier<M, 4>(pl, stream);
        }
    };
    [&]<uint32_t... M>(std::integer_sequence<uint32_t, M...>) {
        (run.template operator()<M>(), ...);
    }(std::integer_sequence<uint32_t, 16, 32, 64, 128, 256, 512, 1024>{});
}

template <class Run>
void with_final_parents(const FFAParentLevels& lv, const Run& run) {
    if (lv.final_level != nullptr) {
        run(AccelParentsCComputed{*lv.final_level});
    } else {
        run(AccelParentsC{lv.coords_final});
    }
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
        nbins > 1024 ||
        (levels.fourier && (nbins < 16 || !std::has_single_bit(nbins)))) {
        return;
    }
    // constants | totals of V | bounds | list of the profiles that remain
    auto* at        = static_cast<std::byte*>(scratch);
    const auto take = [&](SizeType bytes) {
        std::byte* p = at;
        at += ((bytes + 255) / 256) * 256;
        return p;
    };
    m_consts = take(sizeof(BoundConsts));
    m_count  = reinterpret_cast<uint32_t*>(take(2 * sizeof(uint32_t)));
    m_totals = reinterpret_cast<float*>(
        take(SizeType{4} * levels.ncoords_src * sizeof(float)));
    m_bound = reinterpret_cast<float*>(
        take(SizeType{2} * levels.ncoords_prev * sizeof(float)));
    m_list = reinterpret_cast<uint32_t*>(at);
    const auto used =
        static_cast<SizeType>(at - static_cast<std::byte*>(scratch));
    if (scratch_bytes < used + (2 * kSample * sizeof(uint32_t)) ||
        levels.ncoords_cur < 16 * kSample ||
        levels.ncoords_prev < 2 * kSample) {
        return;
    }
    m_piece = static_cast<uint32_t>(std::min<SizeType>(
        (scratch_bytes - used) / sizeof(uint32_t), levels.ncoords_cur));

    BoundConsts init{};
    std::fill_n(init.t_min, 4, 0x7f000000);
    cuda_utils::check_cuda_call(cudaMemcpyAsync(m_consts, &init,
                                                offsetof(BoundConsts, secant),
                                                cudaMemcpyHostToDevice, stream),
                                "FFAParentBound: constants copy failed");
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(m_count, 0, 2 * sizeof(uint32_t), stream),
        "FFAParentBound: count reset failed");
    auto* consts        = static_cast<BoundConsts*>(m_consts);
    const auto* fold    = static_cast<const float*>(levels.fold_in);
    const uint32_t runs = 4 * ((levels.ncoords_src + 31) / 32);
    if (levels.fourier) {
        kernel_v_total<true><<<(runs + 3) / 4, 128, 0, stream>>>(
            fold, levels.ncoords_src, nbins, consts, m_totals);
        const uint32_t terms = kSlopes * ((nbins / 2) + 1);
        kernel_secant<<<(terms + 127) / 128, 128, 0, stream>>>(
            args.widths, args.nwidths, args.wmax, nbins, consts);
    } else {
        kernel_v_total<false><<<(runs + 3) / 4, 128, 0, stream>>>(
            fold, levels.ncoords_src, nbins, consts, m_totals);
    }
    // Radix-2 steps of the scorer's inverse transform (16 bins take the
    // Bluestein path: three chirps and two transforms of twice the length).
    const double steps = std::log2(static_cast<double>(nbins));
    const double fft_steps =
        !levels.fourier
            ? 0.0
            : (ffa_fourier_needs_bluestein(nbins) ? (2.0 * (steps + 1.0)) + 3.0
                                                  : steps);
    kernel_bound_consts<<<1, 1, 0, stream>>>(nbins, args.wmax, args.threshold,
                                             fft_steps, consts);

    // Worth it, and on which grid? A sample of final profiles tells how many
    // remain. Work in units of a merge or a transform: a final profile takes
    // one of each, a parent a merge and a transform per two shifts (about a
    // transform's worth of scans in the time domain).
    with_final_parents(levels, [&](const auto& parents) {
        kernel_sample_parents<<<kSample / 256, 256, 0, stream>>>(
            parents, levels.ncoords_cur, levels.ncoords_prev, m_list);
    });
    const int ngrids = levels.fourier ? 2 : 1;
    for (int g = 0; g < ngrids; ++g) {
        m_grid = 2U << static_cast<uint32_t>(g);
        compute(m_list, 2 * kSample, m_bound);
        kernel_sample_count<<<kSample / 256, 256, 0, stream>>>(m_bound,
                                                               m_count + g);
    }
    cuda_utils::check_last_cuda_error("FFAParentBound launch failed");
    std::array<uint32_t, 2> left{};
    read_back(left.data(), m_count, left.size(), stream);
    constexpr double kWorth = 0.9;
    double least            = kWorth;
    for (int g = 0; g < ngrids; ++g) {
        const uint32_t grid = 2U << static_cast<uint32_t>(g);
        const double work   = (static_cast<double>(left[g]) / kSample) +
                              ((levels.fourier ? 1.0 + (0.5 * grid) : 2.0) *
                               static_cast<double>(levels.ncoords_prev) /
                               static_cast<double>(levels.ncoords_cur));
        if (work < least) {
            least    = work;
            m_grid   = grid;
            m_active = true;
        }
    }
    if (!m_active) {
        return;
    }
    compute(nullptr, 2 * levels.ncoords_prev, m_bound);
}

void FFAParentBound::compute(const uint32_t* parents,
                             uint32_t nparents,
                             float* bound) {
    // Rows of the parents' level that share source rows run together.
    FFAFinalScoreArgs order{};
    order.grid_cols = m_levels.prev_cols;
    order.grid_rows = m_levels.ncoords_prev / m_levels.prev_cols;
    order.tile_rows = 4;
    const ParentPlan pl{.fold       = m_levels.fold_in,
                        .coords     = m_levels.coords_prev,
                        .consts     = static_cast<BoundConsts*>(m_consts),
                        .totals     = m_totals,
                        .parents    = parents,
                        .bound      = bound,
                        .nparents   = nparents,
                        .nprev      = m_levels.ncoords_prev,
                        .nsrc       = m_levels.ncoords_src,
                        .nbins      = m_levels.nbins,
                        .fold_scale = m_args.fold_scale,
                        .order      = order};
    launch_parents(pl, m_levels.fourier, m_grid, m_stream);
    cuda_utils::check_last_cuda_error("FFAParentBound launch failed");
}

uint32_t FFAParentBound::select(uint32_t begin) {
    const uint32_t end = static_cast<uint32_t>(
        std::min<uint64_t>(uint64_t{begin} + m_piece, m_levels.ncoords_cur));
    cuda_utils::check_cuda_call(
        cudaMemsetAsync(m_count, 0, sizeof(uint32_t), m_stream),
        "FFAParentBound: count reset failed");
    with_final_parents(m_levels, [&](const auto& parents) {
        kernel_select<<<((end - begin) + 511) / 512, 128, 0, m_stream>>>(
            parents, m_bound, begin, end, m_levels.ncoords_prev, m_args, m_list,
            m_count);
    });
    cuda_utils::check_last_cuda_error("kernel_select launch failed");
    uint32_t n = 0;
    read_back(&n, m_count, 1, m_stream);
    return n;
}

} // namespace loki::core

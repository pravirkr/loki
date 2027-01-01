#pragma once

/**
 * @file ffa_mixed_fft.cuh
 * @brief Inverse FFT of the fused FFA and EP kernels, any length from 2 to 2048
 * (and those up to 4096 that are a product of three radices) at run time: up
 * to three passes of radix 2 to 16 over transforms in shared memory, or
 * Bluestein's algorithm for a length with another factor. Plain CUDA (no
 * library). See docs/fft.md. CUDA only.
 *
 * A length m = r0 r1 r2 is the array [r0][r1][r2] in shared memory, with odd
 * pitches so that the lanes of a warp reach distinct banks. The passes go
 * over one axis each, in place; the last one holds a butterfly per thread in
 * registers and writes the rows over the transforms. The threads of a block
 * share the butterflies of all its transforms.
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numbers>

#include <cuda_runtime.h>

#include "lib/cuda/types_cuda.cuh"

namespace loki::core::detail {

inline constexpr uint32_t kMixedMaxRadix = 16;
/// Threads of the blocks that use it: the second where a transform has more
/// butterflies in its last pass than the first has threads.
inline constexpr uint32_t kMixedThreads     = 128;
inline constexpr uint32_t kMixedThreadsMany = 256;

/// b / d as (2 b * magic) >> 32, exact for b < 2^31 / d.
struct FastDiv {
    uint32_t magic{0};
    static constexpr FastDiv by(uint32_t d) {
        return {static_cast<uint32_t>(((uint64_t{1} << 31U) + d - 1U) / d)};
    }
    __device__ __forceinline__ uint32_t operator()(uint32_t b) const {
        return __umulhi(2U * b, magic);
    }
};

/**
 * Lengths and layout of a transform. The table holds the roots
 * exp(-2 pi i k / m), k < m; for Bluestein's algorithm also the chirp
 * exp(i pi j^2 / n), j < n, and the m values of its kernel (see
 * ffa_fourier_fft_table).
 */
struct MixedFFT {
    // Butterflies along the axis 0 or 1: number b of a transform starts at
    // q outer + i with q = b / r2, i = b % r2.
    struct Axis {
        uint32_t radix{1};
        uint32_t count{0};
        uint32_t outer{0};
        uint32_t pitch{0}; // between the elements of a butterfly
        uint32_t tw_q{0};  // twiddle of element r: root
        uint32_t tw_i{0};  // r (q tw_q + i tw_i)
        FastDiv by_count{};
    };
    uint32_t n{0}; // points of a row
    uint32_t m{0}; // points of the transform: n or >= 2 n - 1, 0: none fits
    uint32_t threads{kMixedThreads};
    uint32_t r0{1}, r1{1}, r2{1};
    uint32_t p0{0}, p1{0}; // pitches of the axes 0 and 1
    uint32_t size{0};      // complex values stored per transform
    uint32_t fit{0};       // transforms that a block can finish at once
    Axis axis0{}, axis1{};
    FastDiv by_r12{}, by_r2{}, by_r0{}, by_r01{};
    const float2* table{nullptr};

    [[nodiscard]] __host__ __device__ constexpr bool chirp() const {
        return m != n;
    }
};

/// The transform of rows of @p n >= 2 points, without one (m = 0) where @p n
/// is too long.
constexpr MixedFFT make_mixed_fft(uint32_t n) {
    MixedFFT f;
    f.n               = n;
    const auto stored = [](uint32_t a, uint32_t b, uint32_t c) {
        return a * (b | 1U) * (c | 1U);
    };
    // The fewest passes, then the fewest points and the least memory per
    // transform finished at once. The last pass takes the largest radix (axis
    // 2, or axis 0 on the way back of Bluestein's algorithm).
    constexpr uint32_t kScale = 1U << 16U;
    std::array<uint32_t, 3> least{UINT32_MAX};
    const auto search = [&](uint32_t m, bool chirp) {
        for (uint32_t c = std::min(m, kMixedMaxRadix); c >= 2; --c) {
            const uint32_t fit = f.threads * c / m;
            for (uint32_t b = 1; b <= c && m % c == 0 && fit > 0; ++b) {
                const uint32_t a = m / c / b;
                if (m / c % b != 0 || a > c || (a == 1 && b > 1)) {
                    continue;
                }
                const uint32_t p    = 1U + static_cast<uint32_t>(a > 1) +
                                      static_cast<uint32_t>(b > 1);
                const uint32_t size = chirp ? stored(c, b, a) : stored(a, b, c);
                const std::array<uint32_t, 3> cost{p, m * kScale / fit,
                                                   size * kScale / fit};
                if (cost < least) {
                    least  = cost;
                    f.m    = m;
                    f.fit  = fit;
                    f.size = size;
                    f.r0   = chirp ? c : a;
                    f.r1   = b;
                    f.r2   = chirp ? a : c;
                }
            }
        }
    };
    constexpr std::array<uint32_t, 2> kThreadCounts{kMixedThreads,
                                                    kMixedThreadsMany};
    for (const uint32_t threads : kThreadCounts) {
        f.threads = threads;
        search(n, false);
        const uint32_t most =
            std::min(std::bit_ceil((2 * n) - 1), threads * kMixedMaxRadix);
        for (uint32_t m = (2 * n) - 1; f.m != n && m <= most; ++m) {
            search(m, true);
        }
        if (f.m != 0) {
            break;
        }
    }
    if (f.m == 0) {
        return f;
    }
    f.p1     = f.r2 | 1U;
    f.p0     = (f.r1 | 1U) * f.p1;
    f.size   = std::max(f.size, n | 1U);
    f.axis0  = {.radix    = f.r0,
                .count    = f.r1 * f.r2,
                .outer    = f.p1,
                .pitch    = f.p0,
                .tw_q     = f.r2,
                .tw_i     = 1,
                .by_count = FastDiv::by(f.r1 * f.r2)};
    f.axis1  = {.radix    = f.r1,
                .count    = f.r0 * f.r2,
                .outer    = f.p0,
                .pitch    = f.p1,
                .tw_q     = 0,
                .tw_i     = f.r0,
                .by_count = FastDiv::by(f.r0 * f.r2)};
    f.by_r12 = FastDiv::by(f.r1 * f.r2);
    f.by_r2  = FastDiv::by(f.r2);
    f.by_r0  = FastDiv::by(f.r0);
    f.by_r01 = FastDiv::by(f.r0 * f.r1);
    return f;
}

// --- DFTs in registers ------------------------------------------------------

/// exp(-2 pi i k / r), at compile time.
constexpr std::array<double, 2> dft_root(uint32_t k, uint32_t r) {
    k %= r;
    const uint32_t quarter = ((8U * k) + r) / (2U * r); // the nearest one
    const double x         = 2.0 * std::numbers::pi *
                             ((static_cast<double>(k) / r) - (0.25 * quarter));
    double c = 1.0, s = x, tc = 1.0, ts = x;
    for (int i = 1; i < 12; ++i) {
        tc *= -x * x / (2.0 * i * ((2.0 * i) - 1.0));
        ts *= -x * x / (2.0 * i * ((2.0 * i) + 1.0));
        c += tc;
        s += ts;
    }
    switch (quarter % 4U) {
    case 0:
        return {c, -s};
    case 1:
        return {-s, -c};
    case 2:
        return {-c, s};
    default:
        return {s, c};
    }
}

__device__ __forceinline__ float2 mixed_mul(float2 a, float2 b) {
    return {fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x)};
}

// a exp(-2 pi i K / R).
template <uint32_t K, uint32_t R>
__device__ __forceinline__ float2 dft_rotate(float2 a) {
    if constexpr (K == 0) {
        return a;
    } else if constexpr (4 * K == R) {
        return {a.y, -a.x};
    } else if constexpr (2 * K == R) {
        return {-a.x, -a.y};
    } else {
        constexpr auto w = dft_root(K, R);
        constexpr auto c = static_cast<float>(w[0]);
        constexpr auto s = static_cast<float>(w[1]);
        if constexpr (8 * K == R) {
            return {c * (a.x + a.y), c * (a.y - a.x)};
        } else if constexpr (8 * K == 3 * R) {
            return {s * (a.x - a.y), s * (a.x + a.y)};
        } else {
            return mixed_mul(a, {c, s});
        }
    }
}

// f<I>() for I in [I, N): loops whose index is a constant.
template <uint32_t I, uint32_t N, class F>
__device__ __forceinline__ void static_for(const F& f) {
    if constexpr (I < N) {
        f.template operator()<I>();
        static_for<I + 1, N>(f);
    }
}

// Forward DFT of v[0, R): R = 2, 4 and odd primes, or R = A B from those.
template <uint32_t R> __device__ __forceinline__ void mixed_dft(float2* v) {
    constexpr uint32_t A =
        R % 4 == 0 ? 4 : (R % 2 == 0 ? 2 : (R % 3 == 0 ? 3 : R));
    if constexpr (R == 2) {
        const float2 a = v[0];
        const float2 b = v[1];
        v[0]           = {a.x + b.x, a.y + b.y};
        v[1]           = {a.x - b.x, a.y - b.y};
    } else if constexpr (R == 4) {
        const float2 a = {v[0].x + v[2].x, v[0].y + v[2].y};
        const float2 b = {v[0].x - v[2].x, v[0].y - v[2].y};
        const float2 c = {v[1].x + v[3].x, v[1].y + v[3].y};
        const float2 d = {v[1].x - v[3].x, v[1].y - v[3].y};
        v[0]           = {a.x + c.x, a.y + c.y};
        v[1]           = {b.x + d.y, b.y - d.x};
        v[2]           = {a.x - c.x, a.y - c.y};
        v[3]           = {b.x - d.y, b.y + d.x};
    } else if constexpr (A == R) {
        constexpr uint32_t H = (R - 1) / 2;
        float2 s[H];
        float2 d[H];
        const float2 x0 = v[0];
        static_for<0, H>([&]<uint32_t J>() {
            const float2 a = v[J + 1];
            const float2 b = v[R - 1 - J];
            s[J]           = {a.x + b.x, a.y + b.y};
            d[J]           = {a.x - b.x, a.y - b.y};
            v[0]           = {v[0].x + s[J].x, v[0].y + s[J].y};
        });
        static_for<0, H>([&]<uint32_t K>() {
            float2 p = x0;
            float2 q = {0.0F, 0.0F};
            static_for<0, H>([&]<uint32_t J>() {
                constexpr auto w = dft_root((J + 1) * (K + 1), R);
                constexpr auto c = static_cast<float>(w[0]);
                constexpr auto t = static_cast<float>(-w[1]);
                p                = {fmaf(c, s[J].x, p.x), fmaf(c, s[J].y, p.y)};
                q                = {fmaf(t, d[J].x, q.x), fmaf(t, d[J].y, q.y)};
            });
            v[K + 1]     = {p.x + q.y, p.y - q.x};
            v[R - 1 - K] = {p.x - q.y, p.y + q.x};
        });
    } else {
        constexpr uint32_t B = R / A;
        float2 w[R];
        static_for<0, B>([&]<uint32_t J>() {
            float2 u[A];
            static_for<0, A>([&]<uint32_t I>() { u[I] = v[(I * B) + J]; });
            mixed_dft<A>(u);
            static_for<0, A>([&]<uint32_t I>() {
                w[(I * B) + J] = dft_rotate<I * J, R>(u[I]);
            });
        });
        static_for<0, A>([&]<uint32_t I>() {
            mixed_dft<B>(w + (I * B));
            static_for<0, B>(
                [&]<uint32_t J>() { v[I + (A * J)] = w[(I * B) + J]; });
        });
    }
}

template <class F>
__device__ __forceinline__ void with_radix(uint32_t radix, const F& f) {
#define LOKI_RADIX(R)                                                          \
    case R:                                                                    \
        f.template operator()<R>();                                            \
        break
    switch (radix) {
        LOKI_RADIX(2);
        LOKI_RADIX(3);
        LOKI_RADIX(4);
        LOKI_RADIX(5);
        LOKI_RADIX(6);
        LOKI_RADIX(7);
        LOKI_RADIX(8);
        LOKI_RADIX(9);
        LOKI_RADIX(10);
        LOKI_RADIX(11);
        LOKI_RADIX(12);
        LOKI_RADIX(13);
        LOKI_RADIX(14);
        LOKI_RADIX(15);
        LOKI_RADIX(16);
    default:
        break;
    }
#undef LOKI_RADIX
}

// --- Passes -----------------------------------------------------------------

// Butterfly t of an axis, counted over the transforms: its transform and
// number there, first element, and the twiddle of element 1.
struct Butterfly {
    uint32_t q, b, at, w;
    __device__ __forceinline__ Butterfly(const MixedFFT& f,
                                         const MixedFFT::Axis& x,
                                         uint32_t t)
        : q(x.by_count(t)),
          b(t - (q * x.count)) {
        const uint32_t o = f.by_r2(b);
        const uint32_t i = b - (o * f.r2);
        at               = (q * f.size) + (o * x.outer) + i;
        w                = (o * x.tw_q) + (i * x.tw_i);
    }
};

// Butterfly t of the axis 2 (axis 0 runs fastest); k: its place in the kernel.
struct LastButterfly {
    uint32_t q, b, at, k;
    __device__ __forceinline__ LastButterfly(const MixedFFT& f, uint32_t t)
        : q(f.by_r01(t)),
          b(t - (q * f.r0 * f.r1)) {
        const uint32_t i1 = f.by_r0(b);
        const uint32_t i0 = b - (i1 * f.r0);
        at                = (q * f.size) + (i0 * f.p0) + (i1 * f.p1);
        k                 = ((i0 * f.r1) + i1) * f.r2;
    }
};

// DFTs along an axis, then the twiddles; elements from @p live on are zero.
template <uint32_t T>
__device__ __forceinline__ void mixed_pass_down(const MixedFFT& f,
                                                const MixedFFT::Axis& x,
                                                float2* buf,
                                                uint32_t count,
                                                uint32_t live,
                                                uint32_t tid) {
    with_radix(x.radix, [&]<uint32_t R>() {
        for (uint32_t t = tid; t < count * x.count; t += T) {
            const Butterfly s(f, x, t);
            float2* at = buf + s.at;
            float2 v[R];
            static_for<0, R>([&]<uint32_t J>() {
                v[J] = s.b + (J * x.count) < live ? at[J * x.pitch]
                                                  : float2{0.0F, 0.0F};
            });
            mixed_dft<R>(v);
            at[0] = v[0];
            static_for<1, R>([&]<uint32_t J>() {
                at[J * x.pitch] = mixed_mul(v[J], f.table[J * s.w]);
            });
        }
    });
    __syncthreads();
}

// Harmonic k <= n / 2 of the rows of a transform (spectra e and v) into the
// buffer of mixed_inverse: the conjugate of e + i v at k and n - k, times the
// chirp for Bluestein's algorithm. The imaginary parts of the harmonics 0 and
// n / 2 are dropped, as in a C2R transform.
__device__ __forceinline__ void
mixed_put(const MixedFFT& f, float2* at, uint32_t k, float2 e, float2 v) {
    const uint32_t k2 = f.n - k;
    const bool single = k == 0 || k2 == k;
    if (single) {
        e.y = 0.0F;
        v.y = 0.0F;
    }
    const auto store = [&](uint32_t j, float2 z) {
        if (f.chirp()) {
            z = mixed_mul(z, f.table[f.m + j]);
        } else {
            z.y = -z.y;
        }
        const uint32_t j0  = f.by_r12(j);
        const uint32_t j12 = j - (j0 * f.r1 * f.r2);
        const uint32_t j1  = f.by_r2(j12);
        at[(j0 * f.p0) + (j1 * f.p1) + j12 - (j1 * f.r2)] = z;
    };
    store(k, {e.x - v.y, e.y + v.x});
    if (!single) {
        store(k2, {e.x + v.y, v.x - e.y});
    }
}

__device__ __forceinline__ float2 row_offsets(const float* offset, uint32_t q) {
    return offset == nullptr ? float2{0.0F, 0.0F}
                             : float2{offset[2 * q], offset[(2 * q) + 1]};
}

/**
 * Inverse DFT (unnormalized, times @p scale) of @p count <= f.fit transforms
 * filled by mixed_put, f.size values each from @p buf on. Transform q gives
 * rows 2 q (spectrum e) and 2 q + 1 (v), @p pitch floats apart. The rows may
 * overlap the buffer. @p offset, if given, holds a value per row to add: a
 * mean left out of the transform, whose rounding it would dominate. Every
 * thread of the block (T = f.threads) calls it, after a barrier; the rows are
 * complete after the next one.
 */
template <uint32_t T>
__device__ __forceinline__ void mixed_inverse(const MixedFFT& f,
                                              float2* buf,
                                              float* rows,
                                              uint32_t pitch,
                                              float scale,
                                              uint32_t count,
                                              uint32_t tid,
                                              const float* offset = nullptr) {
    const uint32_t r01 = f.r0 * f.r1;
    if (f.r0 > 1) {
        mixed_pass_down<T>(f, f.axis0, buf, count, f.n, tid);
    }
    if (f.r1 > 1) {
        mixed_pass_down<T>(f, f.axis1, buf, count, UINT32_MAX, tid);
    }
    if (!f.chirp()) {
        with_radix(f.r2, [&]<uint32_t R>() {
            // An idle thread repeats the last butterfly: values that only one
            // side of a branch defines would take registers through all the
            // passes before.
            const LastButterfly s(f, min(tid, (count * r01) - 1U));
            const float2* at = buf + s.at;
            float2 v[R];
            static_for<0, R>([&]<uint32_t J>() { v[J] = at[J]; });
            mixed_dft<R>(v);
            __syncthreads();
            if (tid < count * r01) {
                float* row        = rows + (2 * s.q * pitch) + s.b;
                const float2 mean = row_offsets(offset, s.q);
                static_for<0, R>([&]<uint32_t J>() {
                    row[J * r01]           = fmaf(v[J].x, scale, mean.x);
                    row[(J * r01) + pitch] = fmaf(-v[J].y, scale, mean.y);
                });
            }
        });
        return;
    }
    // Bluestein: the convolution with the kernel. Its transform stays in the
    // order of the passes, which run backwards for the way back.
    with_radix(f.r2, [&]<uint32_t R>() {
        for (uint32_t t = tid; t < count * r01; t += T) {
            const LastButterfly s(f, t);
            float2* at         = buf + s.at;
            const float2* kern = f.table + f.m + f.n + s.k;
            float2 v[R];
            static_for<0, R>([&]<uint32_t J>() { v[J] = at[J]; });
            mixed_dft<R>(v);
            static_for<0, R>([&]<uint32_t J>() {
                v[J]   = mixed_mul(v[J], kern[J]);
                v[J].y = -v[J].y;
            });
            mixed_dft<R>(v);
            static_for<0, R>([&]<uint32_t J>() { at[J] = v[J]; });
        }
    });
    __syncthreads();
    const auto pass_up = [&]<uint32_t R>(const MixedFFT::Axis& x,
                                         const Butterfly& s, float2(&v)[R]) {
        const float2* at = buf + s.at;
        v[0]             = at[0];
        static_for<1, R>([&]<uint32_t J>() {
            v[J] = mixed_mul(at[J * x.pitch], f.table[J * s.w]);
        });
        mixed_dft<R>(v);
    };
    if (f.r1 > 1) {
        with_radix(f.r1, [&]<uint32_t R>() {
            for (uint32_t t = tid; t < count * f.axis1.count; t += T) {
                const Butterfly s(f, f.axis1, t);
                float2 v[R];
                pass_up(f.axis1, s, v);
                static_for<0, R>([&]<uint32_t J>() {
                    buf[s.at + (J * f.axis1.pitch)] = v[J];
                });
            }
        });
        __syncthreads();
    }
    const uint32_t r12 = f.axis0.count;
    with_radix(f.r0, [&]<uint32_t R>() {
        const Butterfly s(f, f.axis0, min(tid, (count * r12) - 1U));
        float2 v[R];
        pass_up(f.axis0, s, v);
        __syncthreads();
        if (tid < count * r12) {
            float* row        = rows + (2 * s.q * pitch) + s.b;
            const float2 mean = row_offsets(offset, s.q);
            static_for<0, R>([&]<uint32_t J>() {
                const uint32_t j = J * r12;
                if (s.b + j < f.n) {
                    const float2 z =
                        mixed_mul({v[J].x, -v[J].y}, f.table[f.m + s.b + j]);
                    row[j]         = fmaf(z.x, scale, mean.x);
                    row[j + pitch] = fmaf(z.y, scale, mean.y);
                }
            });
        }
    });
}

} // namespace loki::core::detail

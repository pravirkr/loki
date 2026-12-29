#pragma once

#include "loki/common/types.hpp"

namespace loki::detail {

inline constexpr SizeType kUnrollFactor = 8;

} // namespace loki::detail

// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#define LOKI_STRINGIFY(x) LOKI_STRINGIFY_IMPL(x)
#define LOKI_STRINGIFY_IMPL(x) #x

// LOKI_UNROLL_VECTORIZE_N is not supported for gcc < 14.0
#if defined(__clang__)
#define LOKI_UNROLL_VECTORIZE_N(N)                                             \
    _Pragma(LOKI_STRINGIFY(clang loop unroll_count(N) vectorize(enable)))
#elif defined(__GNUC__)
#define LOKI_UNROLL_VECTORIZE_N(N)                                             \
    _Pragma(LOKI_STRINGIFY(GCC unroll N)) _Pragma("GCC ivdep")
#else
#define LOKI_UNROLL_VECTORIZE_N(N)
#endif

#define LOKI_UNROLL_VECTORIZE                                                  \
    LOKI_UNROLL_VECTORIZE_N(::loki::detail::kUnrollFactor)
// NOLINTEND(cppcoreguidelines-macro-usage)

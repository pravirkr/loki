#!/usr/bin/env bash
# Mechanical checks for the rules in docs/architecture.md.
#
# Usage: scripts/check_architecture.sh
#   CXX=<compiler>   compiler for the standalone public-header check (default c++)
#   SKIP_COMPILE=1   skip the standalone public-header check
#   FAST_MATH_REPORT=1   print the current uses for scripts/fast_math_allowlist.txt
#                        and exit
#
# Exits non-zero and prints every violation found.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

status=0
fail() {
    printf '  %s\n' "$@"
    status=1
}
section() { printf '%s\n' "$1"; }

# All C++/CUDA sources under the given directories.
sources() { find "$@" -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh' \) 2>/dev/null; }

# The given files as file:line:code, without // and /* */ comments.
code() {
    awk '
        FNR == 1 { block = 0 }
        {
            rest = $0
            out = ""
            while (length(rest) > 0) {
                if (block) {
                    end = index(rest, "*/")
                    if (end == 0) break
                    rest = substr(rest, end + 2)
                    block = 0
                    continue
                }
                open = index(rest, "/*")
                line = index(rest, "//")
                if (line > 0 && (open == 0 || line < open)) {
                    out = out substr(rest, 1, line - 1)
                    break
                }
                if (open == 0) {
                    out = out rest
                    break
                }
                out = out substr(rest, 1, open - 1)
                rest = substr(rest, open + 2)
                block = 1
            }
            print FILENAME ":" FNR ":" out
        }' "$@"
}

# Uses of IEEE classification, infinity and std::bit_cast (which the compiler
# can fold away under -ffast-math) as "file token count".
fast_math_uses() {
    code $(sources lib src include | grep -v '^lib/detail/utils\.hpp$' | sort) |
        grep -oE '^[^:]+:[0-9]+:|\b(isfinite|isnan|isinf|bit_cast)\b|\binfinity\(\)' |
        awk '/:$/ { split($0, f, ":"); file = f[1]; next } { n[file " " $0]++ }
             END { for (k in n) print k, n[k] }' | LC_ALL=C sort
}
if [[ "${FAST_MATH_REPORT:-0}" == 1 ]]; then
    fast_math_uses
    exit 0
fi

# 1. Public headers carry no GPU code and no backend macro (rule 1, rule 4).
section "public headers are GPU-free"
while IFS= read -r line; do fail "$line"; done < <(
    grep -rnE 'cuda_runtime|thrust/|cuda/std|cub/|LOKI_ENABLE_' include/)

# 2. Include prefixes (rule 5). Repo headers are "loki/..." (public) or
#    "lib/..." (private). A bare "file.hpp" is a same-directory include. The
#    Python module also has "bindings/...", its own directory in src/.
section "include prefixes are loki/ or lib/"
while IFS= read -r line; do fail "$line"; done < <(
    sources include lib tests/cpp bench applications |
        xargs grep -nE '#include "[^"]*/' |
        grep -vE '#include "(loki|lib)/'
    sources src |
        xargs grep -nE '#include "[^"]*/' |
        grep -vE '#include "(loki|lib|bindings)/')

section "private lib/ headers stay out of public code"
while IFS= read -r line; do fail "$line"; done < <(
    sources include src applications tests/cpp/api |
        xargs grep -nE '#include "lib/')

# 3. Backend macros only where rule 4 allows them.
section "LOKI_ENABLE_* only in dispatch code, lib/cuda and internal tests"
while IFS= read -r line; do fail "$line"; done < <(
    sources include lib src applications bench tests/cpp |
        grep -vE '^lib/cuda/|^tests/cpp/internal/|^lib/common/(backend\.cpp|dispatch\.hpp)$' |
        grep -vE '^lib/(algorithms|detection|pipelines|search|utils|io|simulation)/[a-z_]+\.cpp$' |
        xargs grep -nE 'LOKI_ENABLE_(GPU|CUDA|HIP)')

# A facade asks for "any GPU backend" and dispatches through dispatch.hpp; it
# never names one, and reaches the backends only through its engine header.
section "facades test LOKI_ENABLE_GPU only and include no backend header"
facades() { sources lib/algorithms lib/detection lib/pipelines lib/search lib/utils lib/io lib/simulation; }
while IFS= read -r line; do fail "$line"; done < <(
    facades | xargs grep -nE 'LOKI_ENABLE_(CUDA|HIP)|Backend::kHIP'
    facades | xargs grep -lE 'LOKI_ENABLE_GPU' |
        xargs grep -L '#include "lib/common/dispatch.hpp"' |
        sed 's/$/: tests LOKI_ENABLE_GPU without lib\/common\/dispatch.hpp/'
    # score.cpp also defines the CPU-only free functions (rule 3).
    facades | xargs grep -nE '#include "lib/(cpu|cuda)/' |
        grep -v '^lib/detection/score\.cpp:[0-9]*:#include "lib/cpu/boxcar_kernels\.hpp"')

# 3b. fmt::format, never std::format: libstdc++ < 13 has no <format>
#     (Portability, "Toolchain floor").
section "no std::format or <format> (use fmt::format)"
while IFS= read -r line; do fail "$line"; done < <(
    sources include lib src applications bench tests/cpp |
        xargs grep -nE 'std::(v?format|format_to|format_string|formatter)\b|#include <format>')

# 3c. cuFFT stays in the FFT module: only the whole-series transforms
#     (lib/cuda/fft_long_cuda.cu) use it; the search kernels use PortableFFT
#     (docs/fft.md, "Whole-series transforms").
section "cuFFT only in lib/cuda/fft_long_cuda.cu"
while IFS= read -r line; do fail "$line"; done < <(
    sources include lib src applications bench tests/cpp |
        grep -v '^lib/cuda/fft_long_cuda\.cu$' |
        xargs grep -nE '#include <cufft|\bcufft[A-Z][A-Za-z0-9]*\(')

# 3d. xsimd only through lib/cpu/xsimd.hpp, which closes the pragma region
#     xsimd leaves open under -ffast-math on GCC 16 (Portability).
section "xsimd only through lib/cpu/xsimd.hpp"
while IFS= read -r line; do fail "$line"; done < <(
    sources include lib src applications bench tests/cpp |
        grep -v '^lib/cpu/xsimd\.hpp$' |
        xargs grep -nE '#include <xsimd/')

# 3e. The build uses -ffast-math (Numerics): utils::is_finite and
#     utils::is_nan, never the IEEE classification functions or infinity. The
#     uses reviewed so far are listed in scripts/fast_math_allowlist.txt; only
#     a use beyond that list fails.
section "no new isfinite, isnan, infinity() or bit_cast under -ffast-math"
while IFS= read -r line; do fail "$line"; done < <(
    awk 'NR == FNR { if ($0 !~ /^#/ && NF == 3) allowed[$1 " " $2] = $3; next }
         $3 > allowed[$1 " " $2] + 0 {
             printf "%s: %d use(s) of %s, %d allowed\n", $1, $3, $2, allowed[$1 " " $2]
         }' scripts/fast_math_allowlist.txt <(fast_math_uses))

# 3f. The Kadane kernels have no production caller, but they are kept.
section "the Kadane kernels are present"
for f in lib/cpu/kadane_cpu.cpp lib/cuda/kadane_cuda.cu lib/cuda/kadane_cuda.cuh \
    lib/cuda/kadane_device.cuh lib/detection/kadane.hpp; do
    [[ -s $f ]] || fail "$f: missing"
done

# 4. Public headers open only the namespaces rule 7 allows: no other name, and
#    no inline, nested (indented) or anonymous namespace.
section "public namespaces follow the directory"
for h in $(find include/loki -mindepth 2 -name '*.hpp'); do
    d=$(basename "$(dirname "$h")")
    case $d in
        common) ok='loki|loki::plans|loki::coord' ;;
        utils) ok='loki::math|loki::memory|loki::psr_utils|loki::detail' ;;
        *) ok="loki::$d" ;;
    esac
    while IFS= read -r ns; do fail "$h: $ns"; done < <(
        code "$h" | cut -d: -f3- |
            grep -E '^[[:space:]]*(inline[[:space:]]+)?namespace\b' |
            grep -vxE "namespace ($ok) \{.*")
done

# 4b. loki.hpp exports every public header but handle_access.hpp, which only
#     the library's own tests and tools use.
section "loki.hpp includes every public header"
for h in $(cd include && find loki -mindepth 2 -name '*.hpp' | sort); do
    [[ $h == loki/utils/handle_access.hpp ]] && continue
    grep -qF "#include \"$h\"" include/loki/loki.hpp || fail "$h: not in loki.hpp"
done

# 5. Every public header compiles on its own (rule 1).
if [[ "${SKIP_COMPILE:-0}" != 1 ]]; then
    section "public headers compile standalone"
    cxx=${CXX:-c++}
    for h in $(cd include && find loki -name '*.hpp' | sort); do
        if ! out=$(echo "#include \"$h\"" |
            "$cxx" -std=c++20 -fsyntax-only -Iinclude -x c++ - 2>&1); then
            fail "$h: $(echo "$out" | grep -m1 error)"
        fi
    done
fi

if [[ $status -eq 0 ]]; then
    echo "architecture checks passed"
else
    echo "architecture checks FAILED (see docs/architecture.md)"
fi
exit $status

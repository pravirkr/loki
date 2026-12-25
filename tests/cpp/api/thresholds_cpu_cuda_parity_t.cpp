#include <cmath>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/thresholds.hpp"

namespace loki {

// The backends use different generators: they agree within sampling noise.
TEST_CASE("DynamicThresholdScheme CPU and CUDA agree on every stage",
          "[thresholds][cuda][parity]") {
    if (!is_available(Backend::kCUDA)) {
        SKIP("needs a CUDA build");
    }
    const SizeType nbins = GENERATE(SizeType{50}, SizeType{64}, SizeType{256});
    CAPTURE(nbins);
    const detection::ThresholdProblem problem{
        .branching_pattern = {4.0F, 9.0F, 1.0F, 2.25575101F, 3.98980204F, 3.0F,
                              2.80514208F, 3.20839363F},
        .ref_ducy          = 0.1F,
        .nbins             = nbins,
        .snr_final         = 5.0F,
        .wtsp              = 1.2F};
    const std::vector<float> thresholds = {1.8F, 2.6F, 2.8F, 3.2F,
                                           3.7F, 4.2F, 4.6F, 5.0F};
    constexpr SizeType kNtrials         = SizeType{1} << 16U;
    // Five standard errors of a difference at survival 1/2, doubled for the
    // correlation that the refill from survivors leaves between trials.
    const double tol =
        2.0 * 5.0 * std::sqrt(0.5 / static_cast<double>(kNtrials));

    const detection::DynamicThresholdScheme cpu(problem, {}, 1, Exec::cpu(1));
    const detection::DynamicThresholdScheme gpu(problem, {}, 1, Exec::cuda());
    const auto a = cpu.evaluate(thresholds, kNtrials, 11);
    const auto b = gpu.evaluate(thresholds, kNtrials, 12);
    REQUIRE(a.size() == thresholds.size());
    REQUIRE(b.size() == thresholds.size());
    for (SizeType s = 0; s < a.size(); ++s) {
        CAPTURE(s);
        REQUIRE_FALSE(a[s].is_empty);
        REQUIRE_FALSE(b[s].is_empty);
        CHECK(std::abs(static_cast<double>(a[s].success_h0) -
                       static_cast<double>(b[s].success_h0)) <= tol);
        CHECK(std::abs(static_cast<double>(a[s].success_h1) -
                       static_cast<double>(b[s].success_h1)) <= tol);
    }
}

} // namespace loki

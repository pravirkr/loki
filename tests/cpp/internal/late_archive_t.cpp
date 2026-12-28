#include "lib/search/late_archive.hpp"

#include <array>
#include <cmath>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/common/types.hpp"

#include "lib/detail/utils.hpp"

using Catch::Approx;
using loki::SizeType;
using loki::search::detail::pre_report_leaf_distance;
using loki::search::detail::trace_rescued_leaves;

namespace {

constexpr double kTmid = 40.0;
constexpr double kVel  = 3.0e5; // a leaf's own velocity: 1 - v / c = 0.999

loki::algorithms::InjectionTruth make_truth(double cell_tol) {
    loki::algorithms::InjectionTruth truth;
    truth.freq     = 120.0;
    truth.vel      = 50.0;
    truth.acc      = 4.0;
    truth.jerk     = 0.03;
    truth.snap     = 2.0e-4;
    truth.crackle  = 1.0e-6;
    truth.cell_tol = cell_tol;
    return truth;
}

/// A leaf whose reported parameters lie @p cells of their half-widths above
/// the truth, in the pre-report gauge: velocity kVel, every parameter still to
/// be divided by s = 1 - v / c, which also takes v into the frequency.
std::vector<double> make_leaf(const loki::algorithms::InjectionTruth& truth,
                              SizeType n_params,
                              std::span<const double> cells) {
    std::array<double, 5> at{};
    truth.eval_at(kTmid, n_params, at.data());
    const double s  = 1.0 - (kVel * loki::utils::kInvCval);
    const double dv = 20.0;
    std::vector<double> leaf((n_params + 2) * 2, 0.0);
    for (SizeType j = 0; j + 1 < n_params; ++j) {
        // The error of the velocity is far below that of the parameter.
        const double err  = 0.1 * std::abs(at[j]);
        leaf[2 * j]       = (at[j] + (cells[j] * err / s)) * s;
        leaf[(2 * j) + 1] = err;
    }
    leaf[(n_params - 1) * 2]       = kVel;
    leaf[((n_params - 1) * 2) + 1] = dv;
    // f0 s = f + cells f0 dv / c
    leaf[(n_params + 1) * 2] =
        at[n_params - 1] /
        (s - (cells[n_params - 1] * dv * loki::utils::kInvCval));
    return leaf;
}

} // namespace

TEST_CASE("A rescued leaf is measured in the gauge of the report",
          "[late_archive][injection]") {
    const auto n_params =
        GENERATE(SizeType{2}, SizeType{3}, SizeType{4}, SizeType{5});
    CAPTURE(n_params);
    const auto truth = make_truth(1.0);
    std::array<double, 5> at{};
    truth.eval_at(kTmid, n_params, at.data());
    const std::vector<double> centre(n_params, 0.0);
    CHECK(pre_report_leaf_distance(make_leaf(truth, n_params, centre).data(),
                                   n_params, at) == Approx(0.0).margin(1e-3));
    // The largest offset counts, whichever parameter has it.
    for (SizeType j = 0; j < n_params; ++j) {
        std::vector<double> cells(n_params, 0.5);
        cells[j] = 0.9;
        CHECK(pre_report_leaf_distance(make_leaf(truth, n_params, cells).data(),
                                       n_params,
                                       at) == Approx(0.9).epsilon(0.01));
    }
}

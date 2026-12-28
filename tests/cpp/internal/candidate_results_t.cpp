#include "lib/io/candidate_results.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <highfive/highfive.hpp>

#include "loki/io/observation.hpp"
#include "loki/search/candidates.hpp"
#include "loki/search/leaf_basis.hpp"

#include "lib/detail/utils.hpp"
#include "lib/search/candidate_processing.hpp"
#include "lib/search/cands.hpp"

#include "temp_dir.hpp"

namespace {
void spool(const std::filesystem::path& path, std::size_t count) {
    loki::search::FFAResultWriter writer(path);
    loki::search::FFAResultMetadata meta;
    meta.param_names = {"accel", "freq"};
    meta.tobs        = 10;
    meta.tsamp       = 0.01;
    meta.nsamps      = 1000;
    writer.write_metadata(meta);
    std::vector<double> params;
    std::vector<float> snr;
    std::vector<std::uint16_t> widths(count, 1);
    std::vector<std::uint16_t> bins(count, 10);
    for (std::size_t i = 0; i < count; ++i) {
        params.push_back(0);
        params.push_back(10 + static_cast<double>(i % 4));
        snr.push_back(static_cast<float>(i + 6));
    }
    writer.write_results(params, snr, widths, bins, count, 2);
    writer.finalize();
}
template <typename T>
std::vector<T> column(const HighFive::File& file, const std::string& path) {
    std::vector<T> values;
    file.getDataSet(path).read(values);
    return values;
}
} // namespace

TEST_CASE("Candidate external sorting is independent of batch size",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 120);
    loki::io::ObservationMetadata obs;
    obs.dm              = 42;
    obs.start_mjd       = 60000;
    obs.barycentric     = false;
    obs.ra              = "12:34:56.78";
    obs.dec             = "-12:34:56.70";
    obs.telescope       = "Effelsberg";
    obs.original_nsamps = 1234;
    loki::search::CandidateOptions small;
    small.memory_gb  = 0.0001;
    const auto first = dir / "first.h5";
    loki::io::detail::write_candidate_results(raw, first, obs, small);
    auto large        = small;
    large.memory_gb   = 0.01;
    const auto second = dir / "second.h5";
    loki::io::detail::write_candidate_results(raw, second, obs, large);
    const HighFive::File a(first.string(), HighFive::File::ReadOnly);
    const HighFive::File b(second.string(), HighFive::File::ReadOnly);
    REQUIRE(column<float>(a, "candidates/snr") ==
            column<float>(b, "candidates/snr"));
    REQUIRE(column<std::uint64_t>(a, "detections/cluster_id") ==
            column<std::uint64_t>(b, "detections/cluster_id"));
    REQUIRE(column<std::uint64_t>(a, "clusters/member_count") ==
            std::vector<std::uint64_t>(4, 30));
    REQUIRE(a.getDataSet("candidates/snr").getDimensions()[0] == 4);
    int complete = 0;
    a.getAttribute("complete").read(complete);
    REQUIRE(complete == 1);
    double epoch = 0;
    a.getGroup("observation").getAttribute("reference_mjd").read(epoch);
    REQUIRE(epoch > 60000);
    std::string ra;
    std::string dec;
    std::string telescope;
    a.getGroup("observation").getAttribute("ra").read(ra);
    a.getGroup("observation").getAttribute("dec").read(dec);
    a.getGroup("observation").getAttribute("telescope").read(telescope);
    REQUIRE(ra == "12:34:56.78");
    REQUIRE(dec == "-12:34:56.70");
    REQUIRE(telescope == "Effelsberg");
    REQUIRE(a.getGroup("search").hasAttribute("config_toml"));
    double phase_radius = 0;
    a.getGroup("processing").getAttribute("phase_radius").read(phase_radius);
    REQUIRE(phase_radius == small.phase_radius);
}

TEST_CASE("Candidate retention selection and failed publication",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 120);
    loki::search::CandidateOptions options;
    options.retain_detections = false;
    options.max_candidates    = 2;
    const auto output         = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, output, {}, options);
    {
        const HighFive::File file(output.string(), HighFive::File::ReadOnly);
        REQUIRE_FALSE(file.exist("detections"));
        REQUIRE(file.getDataSet("clusters/snr").getDimensions()[0] == 4);
        REQUIRE(file.getDataSet("candidates/snr").getDimensions()[0] == 2);
        REQUIRE_FALSE(file.getGroup("observation").hasAttribute("dm"));
        REQUIRE_FALSE(file.getGroup("observation").hasAttribute("ra"));
        REQUIRE_FALSE(file.getGroup("observation").hasAttribute("dec"));
        REQUIRE_FALSE(file.getGroup("observation").hasAttribute("telescope"));
    }
    options.cluster        = false;
    options.flag_harmonics = true;
    options.memory_gb      = 0.0001;
    REQUIRE_THROWS(
        loki::io::detail::write_candidate_results(raw, output, {}, options));
    const HighFive::File preserved(output.string(), HighFive::File::ReadOnly);
    REQUIRE(preserved.getDataSet("candidates/snr").getDimensions()[0] == 2);
    // The partial file lives in a scratch directory beside the output; a failed
    // publication removes it.
    for (const auto& entry : std::filesystem::directory_iterator(dir.path())) {
        CAPTURE(entry.path().string());
        REQUIRE_FALSE(
            entry.path().filename().string().starts_with("loki-candidates-"));
    }
}

TEST_CASE("Abandoned raw writers do not publish", "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto path = dir / "aborted.h5";
    {
        loki::search::FFAResultWriter writer(path);
        loki::search::FFAResultMetadata meta;
        meta.param_names = {"freq"};
        writer.write_metadata(meta);
    }
    REQUIRE_FALSE(std::filesystem::exists(path));
    REQUIRE_FALSE(std::filesystem::exists(path.string() + ".tmp"));
}

TEST_CASE("Incomplete search spools are not published", "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 4);
    {
        HighFive::File file(raw.string(), HighFive::File::ReadWrite);
        file.getAttribute("complete").write(0);
    }
    const auto out = dir / "out.h5";
    REQUIRE_THROWS_WITH(
        loki::io::detail::write_candidate_results(raw, out, {}, {}),
        "search spool is incomplete");
    REQUIRE_FALSE(std::filesystem::exists(out));
}

TEST_CASE("Spools outside the kinematic Taylor convention are rejected",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 4);
    {
        HighFive::File file(raw.string(), HighFive::File::ReadWrite);
        file.getAttribute("param_names")
            .write(std::vector<std::string>{"freq", "accel"});
    }
    const auto out = dir / "out.h5";
    REQUIRE_THROWS_WITH(
        loki::io::detail::write_candidate_results(raw, out, {}, {}),
        "unsupported native parameter convention");
}

TEST_CASE("Empty common candidate files have valid zero-row tables",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 0);
    const auto out = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, {});
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    REQUIRE(file.getDataSet("candidates/snr").getDimensions()[0] == 0);
    REQUIRE(file.getDataSet("detections/snr").getDimensions()[0] == 0);
}

TEST_CASE("Candidate products preserve optional EP-style native uncertainties",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 1);
    {
        HighFive::File file(raw.string(), HighFive::File::ReadWrite);
        file.createDataSet("param_errors",
                           std::vector<std::vector<double>>{{0.5, 0.001}});
        file.createDataSet("has_parameter_errors",
                           std::vector<std::uint8_t>{1});
    }
    const auto out = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, {});
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    REQUIRE(column<std::uint8_t>(file, "candidates/has_parameter_errors") ==
            std::vector<std::uint8_t>{1});
    std::vector<std::vector<double>> errors;
    file.getDataSet("candidates/param_errors").read(errors);
    REQUIRE(errors == std::vector<std::vector<double>>{{0.5, 0.001}});
}

TEST_CASE("An EP leaf gives its cell widths, basis and orbital period",
          "[candidates]") {
    using loki::search::leaf_basis_value;
    using loki::search::LeafBasis;
    // A circular leaf, [crackle, snap, jerk, accel, freq] then (d0, 0) and
    // (f0, basis): omega^2 = 1e-6 from snap / accel and 4e-6 from
    // crackle / jerk, so the period shows which pair was used.
    std::vector<double> leaf = {-4e-8, 1e-9,  -1e-5, 2e-7, 1e-2, 3e-4,  10.0,
                                0.5,   280.0, -1e-5, 0.0,  0.0,  280.0, 0.0};
    const auto period        = [](double omega_sq) {
        return static_cast<float>(2.0 * std::numbers::pi / std::sqrt(omega_sq));
    };
    const auto make = [&](LeafBasis basis) {
        leaf.back() = leaf_basis_value(basis);
        return loki::search::detail::ep_leaf_candidate(leaf, 5, 9.0F, 2, 16, 3,
                                                       7);
    };
    const auto taylor = make(LeafBasis::kPolynomial);
    CHECK(taylor.leaf_basis == LeafBasis::kPolynomial);
    CHECK(taylor.p_orb == 0.0F);
    CHECK(taylor.has_parameter_errors);
    CHECK(taylor.parameter_errors[0] == 1e-9);
    CHECK(taylor.parameter_errors[4] == 1e-5); // the absolute width
    const auto snap = make(LeafBasis::kCircularSnap);
    CHECK(snap.leaf_basis == LeafBasis::kCircularSnap);
    CHECK_THAT(snap.p_orb, Catch::Matchers::WithinRel(period(1e-6), 1e-6F));
    const auto crackle = make(LeafBasis::kCircularCrackle);
    CHECK(crackle.leaf_basis == LeafBasis::kCircularCrackle);
    CHECK_THAT(crackle.p_orb, Catch::Matchers::WithinRel(period(4e-6), 1e-6F));
    // A basis pair whose denominator is exactly zero falls back to the
    // other pair: acceleration 0 (snap 0) uses crackle / jerk ...
    const std::array<double, 2> accel = {leaf[6], leaf[2]};
    leaf[6]                           = 0.0;
    leaf[2]                           = 0.0;
    CHECK_THAT(make(LeafBasis::kCircularSnap).p_orb,
               Catch::Matchers::WithinRel(period(4e-6), 1e-6F));
    leaf[6] = accel[0];
    leaf[2] = accel[1];
    // ... and jerk 0 (crackle 0) uses snap / acceleration.
    const std::array<double, 2> jerk = {leaf[4], leaf[0]};
    leaf[4]                          = 0.0;
    leaf[0]                          = 0.0;
    CHECK_THAT(make(LeafBasis::kCircularCrackle).p_orb,
               Catch::Matchers::WithinRel(period(1e-6), 1e-6F));
    leaf[4] = jerk[0];
    leaf[0] = jerk[1];
    // Codes outside the documented set are rejected, never guessed.
    leaf.back() = 3.0;
    CHECK_THROWS_AS(
        loki::search::detail::ep_leaf_candidate(leaf, 5, 9.0F, 2, 16, 3, 7),
        std::invalid_argument);
    leaf.back() = 0.5;
    CHECK_THROWS_AS(
        loki::search::detail::ep_leaf_candidate(leaf, 5, 9.0F, 2, 16, 3, 7),
        std::invalid_argument); // Polynomial layouts never read the slot.
    const std::vector<double> jerk_leaf = {1e-2, 3e-4, 10.0, 0.5,   280.0,
                                           1e-5, 0.0,  0.0,  280.0, 0.75};
    const auto poly = loki::search::detail::ep_leaf_candidate(
        jerk_leaf, 3, 9.0F, 2, 16, 3, 7);
    CHECK(poly.leaf_basis == LeafBasis::kPolynomial);
    CHECK(poly.p_orb == 0.0F);
}

TEST_CASE("Candidate products carry the leaf basis and orbital period",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 1);
    {
        HighFive::File file(raw.string(), HighFive::File::ReadWrite);
        file.createDataSet("leaf_basis", std::vector<std::uint8_t>{2});
        file.createDataSet("p_orb", std::vector<float>{3600.0F});
    }
    const auto out = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, {});
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    REQUIRE(column<std::uint8_t>(file, "candidates/leaf_basis") ==
            std::vector<std::uint8_t>{2});
    REQUIRE(column<float>(file, "candidates/p_orb") ==
            std::vector<float>{3600.0F});
}

TEST_CASE("Unclustered non-harmonic results stream beyond the index budget",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 120);
    loki::search::CandidateOptions options;
    options.cluster        = false;
    options.memory_gb      = 0.0001;
    options.max_candidates = 3;
    const auto out         = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, options);
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    REQUIRE(file.getDataSet("clusters/snr").getDimensions()[0] == 120);
    REQUIRE(file.getDataSet("candidates/snr").getDimensions()[0] == 3);
    REQUIRE(column<std::uint64_t>(file, "clusters/member_count") ==
            std::vector<std::uint64_t>(120, 1));
}

TEST_CASE(
    "Disk candidate publication remaps provisional IDs after a late bridge",
    "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "bridge.h5";
    {
        loki::search::FFAResultWriter writer(raw);
        loki::search::FFAResultMetadata meta;
        meta.param_names = {"freq"};
        meta.tobs        = 1;
        writer.write_metadata(meta);
        const std::vector<double> params{10, 10.18, 10.09};
        const std::vector<float> snr{20, 19, 10};
        const std::vector<std::uint16_t> widths(3, 1), bins(3, 10);
        writer.write_results(params, snr, widths, bins, 3, 1);
        writer.finalize();
    }
    loki::search::CandidateOptions options;
    options.memory_gb = .0001; // one record per sort and serialization batch
    for (const bool retain : {true, false}) {
        options.retain_detections = retain;
        const auto out = dir / (retain ? "bridge-out.h5" : "bridge-no-raw.h5");
        loki::io::detail::write_candidate_results(raw, out, {}, options);
        const HighFive::File file(out.string(), HighFive::File::ReadOnly);
        REQUIRE(column<float>(file, "candidates/snr") ==
                std::vector<float>{20});
        REQUIRE(column<std::uint64_t>(file, "clusters/member_count") ==
                std::vector<std::uint64_t>{3});
        REQUIRE(column<double>(file, "clusters/phase_extent")[0] > .17);
        std::string grouping;
        file.getGroup("processing").getAttribute("grouping").read(grouping);
        REQUIRE(grouping == "transitive");
        if (retain) {
            REQUIRE(column<std::uint64_t>(file, "detections/cluster_id") ==
                    std::vector<std::uint64_t>{0, 0, 0});
            REQUIRE(column<float>(file, "detections/snr") ==
                    std::vector<float>{20, 19, 10});
        } else {
            REQUIRE_FALSE(file.exist("detections"));
        }
    }
}

TEST_CASE("A cell cap keeps the strongest trials of each frequency cell",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    // Frequencies 10, 11, 12 and 13 Hz in turn, S/N 6 to 125.
    spool(raw, 120);
    loki::search::CandidateOptions options;
    options.max_per_cell   = 2;
    options.cell_log_width = 1e-3; // one frequency per cell
    std::vector<float> first_snr;
    for (const double memory_gb : {0.0001, 0.01}) {
        CAPTURE(memory_gb);
        options.memory_gb = memory_gb;
        const auto out    = dir / "out.h5";
        loki::io::detail::write_candidate_results(raw, out, {}, options);
        const HighFive::File file(out.string(), HighFive::File::ReadOnly);
        std::uint64_t kept    = 0;
        std::uint64_t dropped = 0;
        file.getAttribute("n_detections").read(kept);
        file.getAttribute("n_cell_dropped").read(dropped);
        REQUIRE(kept == 8);
        REQUIRE(dropped == 112);
        const auto snr = column<float>(file, "detections/snr");
        REQUIRE(snr ==
                std::vector<float>{125, 124, 123, 122, 121, 120, 119, 118});
        REQUIRE(column<std::uint64_t>(file, "clusters/member_count") ==
                std::vector<std::uint64_t>(4, 2));
        std::uint64_t max_per_cell = 0;
        double width               = 0;
        file.getGroup("processing")
            .getAttribute("max_per_cell")
            .read(max_per_cell);
        file.getGroup("processing").getAttribute("cell_log_width").read(width);
        REQUIRE(max_per_cell == 2);
        REQUIRE(width == options.cell_log_width);
        std::filesystem::remove(out);
    }
    // One cell holds every frequency: only the three strongest trials stay.
    options.max_per_cell   = 3;
    options.cell_log_width = 1;
    options.memory_gb      = 0.01;
    const auto wide        = dir / "wide.h5";
    loki::io::detail::write_candidate_results(raw, wide, {}, options);
    const HighFive::File file(wide.string(), HighFive::File::ReadOnly);
    REQUIRE(column<float>(file, "detections/snr") ==
            std::vector<float>{125, 124, 123});
}

TEST_CASE("A cell cap keeps the same trials in any arrival order",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.max_per_cell   = 3;
    options.cell_log_width = 0.05;
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> freq(10, 12);
    std::uniform_int_distribution<int> snr(7, 12); // ties are common
    std::vector<loki::search::Candidate> trials(500);
    for (std::size_t i = 0; i < trials.size(); ++i) {
        auto& c          = trials[i];
        c.derivatives[0] = freq(rng);
        c.parameters[0]  = c.derivatives[0];
        c.snr            = static_cast<float>(snr(rng));
        c.width          = 1;
        c.nbins          = 10;
        c.id             = i;
    }
    const auto kept = [&](const std::vector<loki::search::Candidate>& in) {
        loki::search::detail::CellCap cap(options, 10);
        for (const auto& c : in) {
            cap.add(c);
        }
        REQUIRE(cap.dropped() > 0);
        auto out = cap.take();
        std::vector<std::uint64_t> ids;
        for (const auto& c : out) {
            ids.push_back(c.id);
        }
        std::ranges::sort(ids);
        return ids;
    };
    const auto reference = kept(trials);
    // ln(f) from 10 to 12 Hz spans four cells of width 0.05.
    REQUIRE(reference.size() == 12);
    for (int shuffle = 0; shuffle < 5; ++shuffle) {
        std::ranges::shuffle(trials, rng);
        REQUIRE(kept(trials) == reference);
    }
}

TEST_CASE("Cell cap cells belong to one source region", "[candidates]") {
    loki::search::CandidateOptions options;
    options.max_per_cell = 2;
    options.cell_bins    = 4; // 0.4 Hz cells over tobs = 10 s
    std::vector<loki::search::Candidate> trials;
    // Two regions see the same source near 100 Hz; the strong region would
    // fill a shared cell with its own trials.
    for (std::uint32_t region = 0; region < 2; ++region) {
        for (std::uint32_t k = 0; k < 5; ++k) {
            loki::search::Candidate c;
            c.derivatives[0] = 100.0 + 0.01 * k;
            c.parameters[0]  = c.derivatives[0];
            c.snr           = static_cast<float>(region == 0 ? 50 - k : 10 - k);
            c.width         = 1;
            c.nbins         = 10;
            c.source_region = region;
            c.source_index  = k;
            c.id            = (static_cast<std::uint64_t>(region) << 32U) | k;
            trials.push_back(c);
        }
    }
    loki::search::detail::CellCap cap(options, 10);
    for (const auto& c : trials) {
        cap.add(c);
    }
    auto kept = cap.take();
    std::ranges::sort(kept, loki::search::detail::candidate_brighter);
    std::vector<float> snr;
    for (const auto& c : kept) {
        snr.push_back(c.snr);
    }
    REQUIRE(snr == std::vector<float>{50, 49, 10, 9});
    REQUIRE(cap.dropped() == 6);
    // A cell of 4 bins is 0.4 Hz wide, [100, 100.4) Hz here: a weak trial at
    // 100.39 Hz is dropped from the full cell, one at 100.41 Hz is not.
    for (const double f : {100.39, 100.41}) {
        CAPTURE(f);
        loki::search::Candidate edge = trials[0];
        edge.derivatives[0]          = f;
        edge.parameters[0]           = f;
        edge.snr                     = 1;
        edge.id                      = 99;
        cap.add(trials[0]);
        cap.add(trials[1]);
        cap.add(edge);
        REQUIRE(cap.take().size() == (f < 100.4 ? 2U : 3U));
    }
    // cell_bins needs the observation length, and exactly one width is set.
    REQUIRE_THROWS_AS(loki::search::detail::CellCap(options, 0),
                      std::invalid_argument);
    options.cell_log_width = 1e-3;
    REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
}

namespace {
loki::search::Candidate
trial(double f, double fdot, float snr, std::uint32_t region, std::uint32_t k) {
    loki::search::Candidate c;
    c.derivatives[0] = f;
    c.derivatives[1] = fdot;
    c.parameters[0]  = f;
    c.snr            = snr;
    c.width          = 1;
    c.nbins          = 20; // duty cycle 0.05
    c.source_region  = region;
    c.source_index   = k;
    c.id             = (static_cast<std::uint64_t>(region) << 32U) | k;
    return c;
}
std::vector<float> snrs(const std::vector<loki::search::Candidate>& trials) {
    std::vector<float> out;
    for (const auto& c : trials) {
        out.push_back(c.snr);
    }
    return out;
}
} // namespace

TEST_CASE("Dominance absorbs trials a stronger trial of the run explains",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.max_per_cell    = 32;
    options.cell_bins       = 64;
    options.dominance_kappa = 1.5;
    const double tobs       = 100;
    const loki::search::detail::DominanceReducer reducer(tobs, options);
    // A bright pulse at 50 Hz (S/N 100) and, in the same run:
    // - its own track at S/N 90: within the suppression radius;
    // - a track 10 cycles away (0.1 Hz): the pulse gives it about 1.2 % of
    //   its S/N, so S/N 1.5 is explained and S/N 10 is a second source;
    // - a track 0.02 cycles away in a later run: never compared.
    std::vector<loki::search::Candidate> trials{
        trial(50.0, 0, 100, 0, 0),       trial(50.0, 0, 90, 0, 1),
        trial(50.1, 0, 1.5F, 0, 2),      trial(50.1 + 1e-6, 0, 10, 0, 3),
        trial(50.0 + 2e-4, 0, 20, 1, 0),
    };
    std::mt19937_64 rng(3);
    std::vector<float> reference;
    for (int shuffle = 0; shuffle < 4; ++shuffle) {
        auto in = trials;
        std::ranges::shuffle(in, rng);
        REQUIRE(reducer.reduce(in) == 2);
        // Region, then detection order.
        REQUIRE(snrs(in) == std::vector<float>{100, 10, 20});
    }
    // A weaker trial is never absorbed by one it outshines by more than
    // kappa, even on the same track.
    std::vector<loki::search::Candidate> twins{trial(50, 0, 10, 0, 0),
                                               trial(50, 0, 6, 0, 1)};
    options.dominance_kappa = 0.5;
    REQUIRE(
        loki::search::detail::DominanceReducer(tobs, options).reduce(twins) ==
        0);
    // Tracks further apart in frequency than two cells are not compared.
    options.dominance_kappa = 1.5;
    options.cell_bins       = 1; // reach 0.02 Hz: 50.1 Hz is out of reach
    std::vector<loki::search::Candidate> far{trial(50.0, 0, 100, 0, 0),
                                             trial(50.1, 0, 1.5F, 0, 1)};
    REQUIRE(loki::search::detail::DominanceReducer(tobs, options).reduce(far) ==
            0);
    // Log cells reach two cells either side in ln(f): 50.1 Hz is within
    // 50 exp(2w) for 2w = 0.001999, although beyond the linearised
    // 50 (1 + 2w); with 2w = 0.0019 it is out of reach.
    options.cell_bins      = 0;
    options.cell_log_width = 0.001999 / 2;
    std::vector<loki::search::Candidate> log_near{trial(50.0, 0, 100, 0, 0),
                                                  trial(50.1, 0, 1.5F, 0, 1)};
    REQUIRE(loki::search::detail::DominanceReducer(tobs, options)
                .reduce(log_near) == 1);
    options.cell_log_width = 0.0019 / 2;
    std::vector<loki::search::Candidate> log_far{trial(50.0, 0, 100, 0, 0),
                                                 trial(50.1, 0, 1.5F, 0, 1)};
    REQUIRE(
        loki::search::detail::DominanceReducer(tobs, options).reduce(log_far) ==
        0);
    options.cell_log_width = 0;
    options.cell_bins      = 1;
    // Dominance runs only within the cell cap: without it, kappa is valid
    // but has no effect.
    options.max_per_cell = 0;
    REQUIRE_NOTHROW(options.validate());
    REQUIRE_THROWS_AS(loki::search::detail::DominanceReducer(tobs, options),
                      std::invalid_argument);
    // The observation length is checked before the reach divides by it.
    options.max_per_cell = 4;
    REQUIRE_THROWS_AS(loki::search::detail::DominanceReducer(0.0, options),
                      std::invalid_argument);
}

TEST_CASE("Dominance publishes one detection per explained group",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    // Frequencies 10, 11, 12 and 13 Hz in turn, S/N 6 to 125.
    spool(raw, 120);
    loki::search::CandidateOptions options;
    options.max_per_cell    = 2;
    options.cell_log_width  = 1e-3; // one frequency per cell
    options.dominance_kappa = 1.5;
    const auto out          = dir / "out.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, options);
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    std::uint64_t kept      = 0;
    std::uint64_t dropped   = 0;
    std::uint64_t dominated = 0;
    file.getAttribute("n_detections").read(kept);
    file.getAttribute("n_cell_dropped").read(dropped);
    file.getAttribute("n_dominated").read(dominated);
    // Each cell keeps two trials of the same track; the weaker is absorbed.
    REQUIRE(dropped == 112);
    REQUIRE(dominated == 4);
    REQUIRE(kept == 4);
    REQUIRE(column<float>(file, "detections/snr") ==
            std::vector<float>{125, 124, 123, 122});
    double kappa = 0;
    file.getGroup("processing").getAttribute("dominance_kappa").read(kappa);
    REQUIRE(kappa == 1.5);
}

TEST_CASE("A cell cap is bounded by the candidate memory budget",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-results");
    const auto raw = dir / "raw.h5";
    spool(raw, 120);
    loki::search::CandidateOptions options;
    options.max_per_cell   = 120;
    options.cell_log_width = 1; // one cell holds every trial
    options.memory_gb      = 0.0001;
    // 120 trials do not fit the budget: the cell keeps 60, its strongest.
    const auto out = dir / "o.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, options);
    {
        const HighFive::File file(out.string(), HighFive::File::ReadOnly);
        const auto snr = column<float>(file, "detections/snr");
        REQUIRE(snr.size() == 60);
        REQUIRE(snr.front() == 125);
        REQUIRE(snr.back() == 66);
    }
    options.cell_log_width = 0;
    REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("Over the memory budget, every cell keeps fewer trials in any order",
          "[candidates]") {
    loki::search::CandidateOptions options;
    options.max_per_cell = 64;
    options.cell_bins    = 1; // 0.1 Hz cells over tobs = 10 s
    options.memory_gb    = 0.0001;
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> freq(10, 11); // ten cells
    std::uniform_int_distribution<int> snr(7, 40);
    std::vector<loki::search::Candidate> trials(2000);
    for (std::size_t i = 0; i < trials.size(); ++i) {
        auto& c          = trials[i];
        c.derivatives[0] = freq(rng);
        c.parameters[0]  = c.derivatives[0];
        c.snr            = static_cast<float>(snr(rng));
        c.width          = 1;
        c.nbins          = 10;
        c.id             = i;
    }
    std::uint64_t used = 0;
    const auto kept    = [&](const std::vector<loki::search::Candidate>& in) {
        loki::search::detail::CellCap cap(options, 10);
        for (const auto& c : in) {
            cap.add(c);
        }
        used     = cap.max_per_cell_used();
        auto out = cap.take();
        REQUIRE(cap.max_per_cell_used() == options.max_per_cell); // reset
        std::vector<std::uint64_t> ids;
        for (const auto& c : out) {
            ids.push_back(c.id);
        }
        std::ranges::sort(ids);
        return ids;
    };
    const auto reference = kept(trials);
    // Ten cells of 64 do not fit about 96 trials: the keep is halved to 8.
    REQUIRE(used == 8);
    REQUIRE(reference.size() == 80);
    for (int shuffle = 0; shuffle < 5; ++shuffle) {
        std::ranges::shuffle(trials, rng);
        REQUIRE(kept(trials) == reference);
        REQUIRE(used == 8);
    }
    // The same as a cap of 8 from the start.
    options.max_per_cell = 8;
    options.memory_gb    = 1;
    REQUIRE(kept(trials) == reference);
    // With one trial per cell still over budget, the cap gives up.
    options.max_per_cell = 64;
    options.memory_gb    = 0.0001;
    std::uniform_real_distribution<double> wide(10, 100); // 900 cells
    for (auto& c : trials) {
        c.derivatives[0] = wide(rng);
        c.parameters[0]  = c.derivatives[0];
    }
    loki::search::detail::CellCap cap(options, 10);
    REQUIRE_THROWS_WITH(
        [&] {
            for (const auto& c : trials) {
                cap.add(c);
            }
        }(),
        Catch::Matchers::ContainsSubstring("one trial each"));
}

TEST_CASE("CellCap halving at budget boundary does not double-halve full cell",
          "[candidates]") {
    constexpr std::size_t kBytesPerTrial = 3 * sizeof(loki::search::Candidate);
    constexpr std::size_t kBytesPerCell =
        sizeof(std::vector<loki::search::Candidate>) + 128;

    loki::search::CandidateOptions options;
    options.cell_bins   = 4; // 0.4 Hz cells over tobs = 10 s
    options.memory_gb   = 0.0001;
    const double budget = options.memory_gb * loki::utils::kBytesPerGB / 2.0;
    const auto n_fit    = static_cast<std::size_t>(
        std::floor((budget - (2.0 * static_cast<double>(kBytesPerCell))) /
                   static_cast<double>(kBytesPerTrial)));
    REQUIRE(n_fit >= 4);
    const std::size_t half_cap = std::bit_floor(n_fit - 1);
    const std::size_t c0_count = n_fit - half_cap;
    REQUIRE(c0_count >= 1);
    REQUIRE(c0_count <= half_cap);
    options.max_per_cell = 2 * half_cap;

    auto make_trial = [](double f, float snr, std::uint64_t id) {
        loki::search::Candidate c;
        c.derivatives[0] = f;
        c.parameters[0]  = f;
        c.snr            = snr;
        c.width          = 1;
        c.nbins          = 10;
        c.id             = id;
        return c;
    };

    std::vector<loki::search::Candidate> cell0;
    for (std::size_t k = 0; k < c0_count; ++k) {
        cell0.push_back(make_trial(100.0 + (0.0001 * static_cast<double>(k)),
                                   static_cast<float>(500 - k), k));
    }
    std::vector<loki::search::Candidate> cell1;
    for (std::size_t k = 0; k < half_cap + 1; ++k) {
        cell1.push_back(make_trial(100.5 + (0.0001 * static_cast<double>(k)),
                                   static_cast<float>(1000 - k), 10000 + k));
    }

    const auto run_order = [&](const std::vector<loki::search::Candidate>& in) {
        loki::search::detail::CellCap cap(options, 10);
        for (const auto& c : in) {
            cap.add(c);
        }
        REQUIRE(cap.max_per_cell_used() == half_cap);
        auto out = cap.take();
        std::vector<std::uint64_t> ids;
        for (const auto& c : out) {
            ids.push_back(c.id);
        }
        std::ranges::sort(ids);
        return ids;
    };

    std::vector<loki::search::Candidate> order_a;
    order_a.insert(order_a.end(), cell0.begin(), cell0.end());
    order_a.insert(order_a.end(), cell1.begin(), cell1.end());

    std::vector<loki::search::Candidate> order_b;
    order_b.insert(order_b.end(), cell1.begin(), cell1.end());
    order_b.insert(order_b.end(), cell0.begin(), cell0.end());

    const auto ids_a = run_order(order_a);
    const auto ids_b = run_order(order_b);
    REQUIRE(ids_a.size() == n_fit);
    REQUIRE(ids_a == ids_b);
}

TEST_CASE("Rows at a ratio p/q <= 4 of a zapped window are flagged",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-zap-window");
    const auto raw = dir / "raw.h5";
    spool(raw, 40); // frequencies 10, 11, 12 and 13 Hz
    loki::search::CandidateOptions options;
    // 10 Hz at 2/1, 13 Hz at 1/2. 11 and 12 Hz are at no ratio p/q <= 4 of
    // either window (12 * 5/3 = 20 needs p = 5).
    options.zap_windows = {{.lo = 19.9, .hi = 20.1}, {.lo = 6.45, .hi = 6.55}};
    const auto out      = dir / "flagged.h5";
    loki::io::detail::write_candidate_results(raw, out, {}, options);
    const HighFive::File file(out.string(), HighFive::File::ReadOnly);
    for (const auto* table : {"detections", "clusters", "candidates"}) {
        INFO(table);
        const auto f0 = column<double>(file, std::string(table) + "/f0");
        const auto flag =
            column<std::uint8_t>(file, std::string(table) + "/in_zap_window");
        REQUIRE(f0.size() == flag.size());
        REQUIRE_FALSE(f0.empty());
        for (std::size_t i = 0; i < f0.size(); ++i) {
            const bool expected =
                std::abs(f0[i] - 10) < 1e-9 || std::abs(f0[i] - 13) < 1e-9;
            CHECK(flag[i] == (expected ? 1 : 0));
        }
    }
    std::vector<std::vector<double>> windows;
    file.getDataSet("processing/zap_windows").read(windows);
    REQUIRE(windows.size() == 2);
    CHECK(windows[0] == std::vector<double>{19.9, 20.1});
    std::uint32_t ratio_max = 0;
    file.getGroup("processing")
        .getAttribute("zap_window_ratio_max")
        .read(ratio_max);
    CHECK(ratio_max == 4);

    // No windows: the column is all zero and the window table empty.
    const auto plain = dir / "plain.h5";
    loki::io::detail::write_candidate_results(raw, plain, {}, {});
    const HighFive::File none(plain.string(), HighFive::File::ReadOnly);
    for (const auto v :
         column<std::uint8_t>(none, "candidates/in_zap_window")) {
        CHECK(v == 0);
    }
    CHECK(none.getDataSet("processing/zap_windows").getDimensions() ==
          std::vector<std::size_t>{0, 2});

    options.zap_windows = {{.lo = 2.0, .hi = 1.0}};
    CHECK_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("Candidate publication reports needed memory_gb on budget overflow",
          "[candidates][hdf5]") {
    const loki::test::TempDir dir("loki-candidate-mem-msg");
    const auto raw = dir / "raw.h5";
    {
        loki::search::FFAResultWriter writer(raw);
        loki::search::FFAResultMetadata meta;
        meta.param_names = {"accel", "freq"};
        meta.tobs        = 10;
        meta.tsamp       = 0.01;
        meta.nsamps      = 1000;
        writer.write_metadata(meta);
        constexpr std::size_t kCount = 200;
        std::vector<double> params;
        std::vector<float> snr;
        std::vector<std::uint16_t> widths(kCount, 1);
        std::vector<std::uint16_t> bins(kCount, 10);
        for (std::size_t i = 0; i < kCount; ++i) {
            params.push_back(0);
            params.push_back(10.0 + static_cast<double>(i));
            snr.push_back(static_cast<float>(i + 6));
        }
        writer.write_results(params, snr, widths, bins, kCount, 2);
        writer.finalize();
    }
    loki::search::CandidateOptions tight;
    tight.memory_gb = 0.0001;
    const auto out  = dir / "published.h5";
    std::string msg;
    try {
        loki::io::detail::write_candidate_results(raw, out, {}, tight);
    } catch (const std::runtime_error& e) {
        msg = e.what();
    }
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("of 200 detections"));
    REQUIRE_THAT(msg, Catch::Matchers::ContainsSubstring("up to "));
    // Extract the worst-case GB recommendation ("up to X GB") and verify
    // retrying with that budget succeeds.
    const auto pos = msg.find("up to ");
    REQUIRE(pos != std::string::npos);
    const double suggested_gb = std::stod(msg.substr(pos + 6));
    REQUIRE(suggested_gb > tight.memory_gb);
    tight.memory_gb = suggested_gb;
    REQUIRE_NOTHROW(
        loki::io::detail::write_candidate_results(raw, out, {}, tight));
}

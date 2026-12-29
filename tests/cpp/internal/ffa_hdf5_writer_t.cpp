#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <highfive/highfive.hpp>

#include "loki/search/candidates.hpp"

#include "lib/io/candidate_results.hpp"
#include "lib/search/cands.hpp"

#include "temp_dir.hpp"

using loki::search::FFAResultMetadata;
using loki::search::FFAResultWriter;

TEST_CASE("FFAResultWriter creates datasets and completes atomically",
          "[ffa][hdf5]") {
    const loki::test::TempDir dir("loki-ffa-writer");
    const auto path = dir / "loki_ffa_writer_zero.h5";
    const auto tmp  = std::filesystem::path(path.string() + ".tmp");

    FFAResultWriter writer(path, FFAResultWriter::Mode::kWrite);
    FFAResultMetadata meta;
    meta.param_names          = {"freq"};
    meta.config_toml          = "# test";
    meta.tsamp                = 1.0e-4;
    meta.nsamps               = 1024;
    meta.tobs                 = 0.1024;
    meta.f_min                = 1.0;
    meta.f_max                = 100.0;
    meta.snr_min              = 5.0;
    meta.ducy_max             = 0.2;
    meta.wtsp                 = 1.5;
    meta.nbins_min            = 64;
    meta.nbins_max            = 64;
    meta.region_growth_factor = 2.0;
    meta.eta                  = 1.0;
    meta.use_fourier          = true;
    writer.write_metadata(meta);
    writer.finalize();

    REQUIRE(std::filesystem::exists(path));
    REQUIRE_FALSE(std::filesystem::exists(tmp));

    const HighFive::File file(path.string(), HighFive::File::ReadOnly);
    REQUIRE(file.exist("snr"));
    REQUIRE(file.exist("param_sets"));
    REQUIRE(file.exist("width"));
    REQUIRE(file.exist("nbins"));
    REQUIRE(file.hasAttribute("ffa_version"));
    REQUIRE(file.hasAttribute("complete"));
    int complete = 0;
    file.getAttribute("complete").read(complete);
    REQUIRE(complete == 1);
}

TEST_CASE("Widths and bin counts above 65535 survive publication",
          "[ffa][hdf5]") {
    const loki::test::TempDir dir("loki-ffa-writer-wide");
    const std::vector<std::uint32_t> nbins{65535, 65536, 65537};
    const std::vector<std::uint32_t> widths{65535, 65536, 65536};
    const std::vector<double> freqs{1.0, 2.0, 3.0};
    const std::vector<float> scores{12.0F, 11.0F, 10.0F};
    FFAResultMetadata meta;
    meta.param_names = {"freq"};
    meta.backend     = "cpu";
    meta.tsamp       = 1.0e-4;
    meta.nsamps      = 1U << 20U;
    meta.tobs        = 104.8576;
    {
        FFAResultWriter writer(dir / "spool.h5", FFAResultWriter::Mode::kWrite);
        writer.write_metadata(meta);
        writer.write_results(freqs, scores, widths, nbins, 3, 1);
        writer.finalize();
    }
    loki::search::CandidateOptions options;
    options.memory_gb = 0.01;
    loki::io::detail::write_candidate_results(dir / "spool.h5", dir / "out.h5",
                                              {}, options);
    const HighFive::File file((dir / "out.h5").string(),
                              HighFive::File::ReadOnly);
    CHECK(file.getDataSet("detections/width")
              .read<std::vector<std::uint32_t>>() == widths);
    CHECK(file.getDataSet("detections/nbins")
              .read<std::vector<std::uint32_t>>() == nbins);
    CHECK(file.getAttribute("backend").read<std::string>() == "cpu");
}

#include "loki/io/timeseries.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "loki/common/types.hpp"

#include "temp_dir.hpp"

using Catch::Matchers::WithinAbs;
using loki::test::TempDir;

TEST_CASE("timeseries rejects invalid weights", "[io]") {
    const std::vector<float> intensity{1.0F, 2.0F};
    // Negative or non-finite weights.
    REQUIRE_THROWS_AS((loki::io::TimeSeries(intensity, {1.0F, -1.0F}, 0.1)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (loki::io::TimeSeries(
            intensity, {1.0F, std::numeric_limits<float>::quiet_NaN()}, 0.1)),
        std::invalid_argument);
    // Zero weight needs zero signal.
    REQUIRE_THROWS_AS((loki::io::TimeSeries(intensity, {1.0F, 0.0F}, 0.1)),
                      std::invalid_argument);
    // At least one sample must carry weight.
    REQUIRE_THROWS_AS((loki::io::TimeSeries({0.0F, 0.0F}, {0.0F, 0.0F}, 0.1)),
                      std::invalid_argument);
}

TEST_CASE("timeseries accepts masked samples", "[io]") {
    const loki::io::TimeSeries series({1.0F, 0.0F, 2.0F}, {1.0F, 0.0F, 0.5F},
                                      0.1);
    REQUIRE(series.get_ts_v()[1] == 0.0F);
}

TEST_CASE("timeseries stores intensity, variance, and sample interval",
          "[io]") {
    const std::vector<float> intensity{1.0F, 2.0F, 4.0F};
    const std::vector<float> variance{0.5F, 0.5F, 0.5F};
    const loki::io::TimeSeries series(intensity, variance, 0.25);

    REQUIRE(series.get_nsamps() == 3);
    REQUIRE_THAT(series.get_dt(), WithinAbs(0.25, 0.0));
    REQUIRE_THAT(series.get_tobs(), WithinAbs(0.75, 0.0));
    REQUIRE(series.get_ts_e()[2] == 4.0F);
    REQUIRE(series.get_ts_v()[0] == 0.5F);
}

TEST_CASE("timeseries leaves the payload unchanged when preprocessing is off",
          "[io]") {
    const TempDir dir("loki-io-tests");
    std::vector<float> samples{1.5F, -2.0F, 3.25F, 0.0F};
    const std::vector<float> variance(samples.size(), 4.0F);
    const loki::io::TimeSeries series(samples, variance, 6.4e-5);
    const auto path = dir.path() / "raw.tim";
    series.write(path);

    loki::io::ReadOptions options;
    options.preprocess = false;
    const auto loaded  = loki::io::TimeSeries::read(path, options);
    REQUIRE(loaded.get_nsamps() == samples.size());
    REQUIRE_THAT(loaded.get_dt(), WithinAbs(6.4e-5, 0.0));
    for (std::size_t i = 0; i < samples.size(); ++i) {
        REQUIRE(loaded.get_ts_e()[i] == samples[i]);
        REQUIRE(loaded.get_ts_v()[i] == 1.0F);
    }
}

TEST_CASE("timeseries preprocessing removes a constant offset", "[io]") {
    const TempDir dir("loki-io-tests");
    const std::vector<float> samples(64, 7.0F);
    const std::vector<float> variance(samples.size(), 1.0F);
    const loki::io::TimeSeries series(samples, variance, 0.05);
    const auto path = dir.path() / "offset.tim";
    series.write(path);

    loki::io::ReadOptions options;
    options.preprocess                  = true;
    options.preprocessing.method        = loki::io::PreprocessMethod::kZScore;
    options.preprocessing.filter_window = 1.0;
    const auto loaded = loki::io::TimeSeries::read(path, options);
    double mean       = 0.0;
    for (loki::SizeType i = 0; i < loaded.get_nsamps(); ++i) {
        mean += static_cast<double>(loaded.get_ts_e()[i]);
        REQUIRE(loaded.get_ts_v()[i] == 1.0F);
    }
    mean /= static_cast<double>(loaded.get_nsamps());
    REQUIRE_THAT(mean, WithinAbs(0.0, 1e-5));
}

TEST_CASE("timeseries z-score scales a varying series", "[io]") {
    const TempDir dir("loki-io-tests");
    std::vector<float> samples(32);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<float>(i);
    }
    const std::vector<float> variance(samples.size(), 1.0F);
    const loki::io::TimeSeries series(samples, variance, 1.0);
    const auto path = dir.path() / "ramp.tim";
    series.write(path);

    loki::io::ReadOptions options;
    options.preprocess                  = true;
    options.preprocessing.method        = loki::io::PreprocessMethod::kZScore;
    options.preprocessing.filter_window = 100.0;
    options.preprocessing.loc           = loki::LocMethod::kMean;
    options.preprocessing.scale         = loki::ScaleMethod::kStd;
    const auto loaded = loki::io::TimeSeries::read(path, options);

    double mean  = 0.0;
    double accum = 0.0;
    for (const float sample : loaded.get_ts_e()) {
        mean += static_cast<double>(sample);
    }
    mean /= static_cast<double>(loaded.get_nsamps());
    for (const float sample : loaded.get_ts_e()) {
        const double delta = static_cast<double>(sample) - mean;
        accum += delta * delta;
    }
    const double stddev =
        std::sqrt(accum / static_cast<double>(loaded.get_nsamps()));
    REQUIRE_THAT(mean, WithinAbs(0.0, 1e-4));
    REQUIRE_THAT(stddev, WithinAbs(1.0, 1e-3));
    REQUIRE(loaded.get_ts_v()[0] == 1.0F);
}

TEST_CASE("timeseries read_info returns the header without the samples",
          "[io]") {
    const TempDir dir("loki-io-tests");
    const std::vector<float> samples(1000, 0.5F);
    const std::vector<float> variance(samples.size(), 1.0F);
    const loki::io::TimeSeries series(samples, variance, 1.28e-4);
    const auto path = dir.path() / "info.tim";
    series.write(path);

    const auto info = loki::io::TimeSeries::read_info(path);
    REQUIRE(info.nsamps == samples.size());
    REQUIRE_THAT(info.dt, WithinAbs(1.28e-4, 0.0));
    // The observation metadata matches what read() reports.
    const auto full = loki::io::TimeSeries::read(
        path, {.preprocess = false, .preprocessing = {}});
    const auto& obs = full.get_observation();
    CHECK(info.observation.input_path == obs.input_path);
    CHECK(info.observation.source == obs.source);
    CHECK(info.observation.dm == obs.dm);
    CHECK(info.observation.start_mjd == obs.start_mjd);
    CHECK(info.observation.barycentric == obs.barycentric);
    CHECK(info.observation.ra == obs.ra);
    CHECK(info.observation.dec == obs.dec);
    CHECK(info.observation.telescope == obs.telescope);
    CHECK_FALSE(info.observation.ra.has_value());
    CHECK_FALSE(info.observation.dec.has_value());
    CHECK_FALSE(info.observation.telescope.has_value());
    CHECK(info.observation.original_nsamps == samples.size());
    REQUIRE_THROWS(loki::io::TimeSeries::read_info(dir.path() / "none.tim"));
}

TEST_CASE("timeseries reads RA, Dec, and telescope from PRESTO .inf", "[io]") {
    const TempDir dir("loki-io-inf-tests");
    const auto dat_path = dir.path() / "obs.dat";
    const auto inf_path = dir.path() / "obs.inf";
    {
        std::ofstream dat(dat_path, std::ios::binary);
        const std::vector<float> payload(64, 1.0F);
        dat.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }
    {
        std::ofstream inf(inf_path);
        inf << " Data file name without suffix          =  obs\n"
            << " Telescope used                         =  64\n"
            << " Object being observed                  =  J0524-2431\n"
            << " J2000 Right Ascension (hh:mm:ss.ssss)  =  05:24:11.09\n"
            << " J2000 Declination     (dd:mm:ss.ssss)  =  -24:31:29.00\n"
            << " Epoch of observation (MJD)             =  61343.125\n"
            << " Barycentered?           (1=yes, 0=no)  =  0\n"
            << " Number of bins in the time series      =  64\n"
            << " Width of each time series bin (sec)    =  0.001\n"
            << " Dispersion measure (cm-3 pc)           =  62.25\n";
    }
    const auto info = loki::io::TimeSeries::read_info(dat_path);
    REQUIRE(info.observation.ra == "05:24:11.09");
    REQUIRE(info.observation.dec == "-24:31:29.00");
    REQUIRE(info.observation.telescope == "MeerKAT");

    // Synthetic sentinel values ("Fake" and 00:00:00/+00:00:00) stay unknown.
    {
        std::ofstream inf(inf_path);
        inf << " Data file name without suffix          =  obs\n"
            << " Telescope used                         =  Fake\n"
            << " J2000 Right Ascension (hh:mm:ss.ssss)  =  00:00:00.0000\n"
            << " J2000 Declination     (dd:mm:ss.ssss)  =  +00:00:00.0000\n"
            << " Number of bins in the time series      =  64\n"
            << " Width of each time series bin (sec)    =  0.001\n";
    }
    const auto fake_info = loki::io::TimeSeries::read_info(dat_path);
    CHECK_FALSE(fake_info.observation.ra.has_value());
    CHECK_FALSE(fake_info.observation.dec.has_value());
    CHECK_FALSE(fake_info.observation.telescope.has_value());

    // Malformed coordinates warn and stay unknown rather than failing read.
    {
        std::ofstream inf(inf_path);
        inf << " Data file name without suffix          =  obs\n"
            << " Telescope used                         =  Effelsberg\n"
            << " J2000 Right Ascension (hh:mm:ss.ssss)  =  not-a-coord\n"
            << " J2000 Declination     (dd:mm:ss.ssss)  =  99:00:00\n"
            << " Number of bins in the time series      =  64\n"
            << " Width of each time series bin (sec)    =  0.001\n";
    }
    const auto bad_info = loki::io::TimeSeries::read_info(dat_path);
    CHECK_FALSE(bad_info.observation.ra.has_value());
    CHECK_FALSE(bad_info.observation.dec.has_value());
    REQUIRE(bad_info.observation.telescope == "Effelsberg");
}

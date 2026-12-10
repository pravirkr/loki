#include "loki/io/timeseries.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <psrio/psrio.hpp>
#include <spdlog/spdlog.h>

#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/io/preprocess.hpp"

#include "lib/detail/error_check.hpp"
#include "lib/detail/utils.hpp"

namespace loki::io {
namespace {

void validate_ingress_arrays(std::span<const float> ts_e,
                             std::span<const float> ts_v) {
    // Bulk finiteness first; the per-sample scan names the bad index.
    const bool finite = utils::all_finite(ts_e) && utils::all_finite(ts_v);
    bool any_weight   = false;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        if (!finite && !utils::is_finite(ts_e[i])) {
            throw std::invalid_argument(
                fmt::format("ts_e[{}] is not finite", i));
        }
        if ((!finite && !utils::is_finite(ts_v[i])) || ts_v[i] < 0.0F) {
            throw std::invalid_argument(fmt::format(
                "ts_v[{}] must be finite and >= 0 (got {})", i, ts_v[i]));
        }
        if (ts_v[i] == 0.0F && ts_e[i] != 0.0F) {
            throw std::invalid_argument(fmt::format(
                "ts_e[{}] must be 0 where ts_v is 0 (got {})", i, ts_e[i]));
        }
        any_weight = any_weight || ts_v[i] > 0.0F;
    }
    if (!any_weight) {
        throw std::invalid_argument("ts_v is zero on every sample");
    }
}

[[nodiscard]] std::string lower_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

enum class FileKind : std::uint8_t { kTim, kDat };

[[nodiscard]] FileKind kind_from_path(const std::filesystem::path& path) {
    const std::string ext = lower_ext(path);
    if (ext == ".tim") {
        return FileKind::kTim;
    }
    if (ext == ".dat") {
        return FileKind::kDat;
    }
    throw error_check::DetailedException(
        "timeseries path must end in .tim or .dat: " + path.string());
}

template <typename F> auto call_psrio(F&& fn) -> decltype(fn()) {
    try {
        return std::forward<F>(fn)();
    } catch (const psrio::Error& ex) {
        throw error_check::DetailedException(ex.what());
    }
}

[[nodiscard]] psrio::TimeSeriesReader
open_reader(const std::filesystem::path& path) {
    switch (kind_from_path(path)) {
    case FileKind::kTim:
        return call_psrio([&] { return psrio::TimeSeriesReader(path); });
    case FileKind::kDat: {
        auto inf = path;
        inf.replace_extension(".inf");
        return call_psrio([&] { return psrio::TimeSeriesReader(path, inf); });
    }
    }
    throw error_check::DetailedException("unhandled timeseries path");
}

[[nodiscard]] bool iequals(std::string_view a, std::string_view b) noexcept {
    return std::ranges::equal(a, b, [](char c1, char c2) {
        const auto lower = [](char c) {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                          : c;
        };
        return lower(c1) == lower(c2);
    });
}

[[nodiscard]] std::optional<std::string>
normalize_telescope(std::string_view raw) {
    const auto first = raw.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return std::nullopt;
    }
    const auto last = raw.find_last_not_of(" \t\r\n");
    const std::string trimmed(raw.substr(first, last - first + 1));
    std::int32_t id = 0;
    const auto [ptr, ec] =
        std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), id);
    std::string resolved;
    if (ec == std::errc{} && ptr == trimmed.data() + trimmed.size()) {
        const auto name = psrio::formats::sigproc::telescope_name(id);
        resolved        = (name != "unknown") ? std::string(name) : trimmed;
    } else {
        resolved = trimmed;
    }
    if (iequals(resolved, "fake") || iequals(resolved, "unknown")) {
        return std::nullopt;
    }
    return resolved;
}

/// The observation metadata of @p path from its parsed @p header: the
/// fields the header actually holds (psrio's unified header uses zero for a
/// missing value).
ObservationMetadata observation_from_header(const std::filesystem::path& path,
                                            const psrio::Header& header,
                                            SizeType nsamps) {
    ObservationMetadata obs;
    obs.input_path      = path.string();
    obs.source          = header.source;
    obs.original_nsamps = nsamps;
    if (kind_from_path(path) == FileKind::kTim) {
        const psrio::detail::MappedFile mapped(path);
        const auto h = psrio::formats::sigproc::FilterbankHeader::parse(
            mapped.bytes(), path.string());
        obs.dm        = h.refdm;
        obs.start_mjd = h.tstart;
        if (h.barycentric) {
            obs.barycentric = *h.barycentric != 0;
        }
        if (h.src_raj && utils::is_finite(*h.src_raj)) {
            obs.ra = h.ra_string();
        }
        if (h.src_dej && utils::is_finite(*h.src_dej)) {
            obs.dec = h.dec_string();
        }
        if (h.telescope_id) {
            const auto name           = h.telescope_name();
            const std::string raw_tel = (name != "unknown")
                                            ? std::string(name)
                                            : std::to_string(*h.telescope_id);
            obs.telescope             = normalize_telescope(raw_tel);
        }
    } else {
        auto inf = path;
        inf.replace_extension(".inf");
        std::ifstream input(inf);
        std::string line;
        // psrio's unified Header uses zero for missing optional metadata.
        // Inspect presence only; numerical parsing stays owned by psrio.
        while (std::getline(input, line)) {
            const auto eq = line.rfind('=');
            if (eq == std::string::npos ||
                line.find_first_not_of(" \t", eq + 1) == std::string::npos) {
                continue;
            }
            auto key = line.substr(0, eq);
            std::ranges::transform(key, key.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            key.erase(0, key.find_first_not_of(" \t"));
            if (key.starts_with("dispersion measure")) {
                obs.dm = header.dm;
            }
            if (key.starts_with("epoch of observation")) {
                obs.start_mjd = header.tstart;
            }
            if (key.starts_with("barycentered?")) {
                obs.barycentric = header.barycentric != 0;
            }
            if (key.starts_with("j2000 right ascension") &&
                !header.ra.empty()) {
                obs.ra = header.ra;
            }
            if (key.starts_with("j2000 declination") && !header.dec.empty()) {
                obs.dec = header.dec;
            }
            if (key.starts_with("telescope used")) {
                obs.telescope = normalize_telescope(header.telescope);
            }
        }
    }
    // psrio serializes its absent unified start time as zero on synthetic
    // data. It is a sentinel, not a usable observational reference MJD.
    if (obs.start_mjd && *obs.start_mjd == 0) {
        obs.start_mjd.reset();
    }
    std::optional<double> ra_rad;
    if (obs.ra) {
        try {
            ra_rad = psrio::astro::ra_to_rad(*obs.ra);
        } catch (const std::invalid_argument&) {
            spdlog::warn("'{}': ignoring header RA '{}'; it is unknown",
                         path.string(), *obs.ra);
            obs.ra.reset();
        }
    }
    std::optional<double> dec_rad;
    if (obs.dec) {
        try {
            dec_rad = psrio::astro::dec_to_rad(*obs.dec);
        } catch (const std::invalid_argument&) {
            spdlog::warn("'{}': ignoring header Dec '{}'; it is unknown",
                         path.string(), *obs.dec);
            obs.dec.reset();
        }
    }
    // psrio writes (00:00:00.0000, +00:00:00.0000) for unset synthetic coords.
    if (ra_rad && dec_rad && *ra_rad == 0.0 && *dec_rad == 0.0) {
        obs.ra.reset();
        obs.dec.reset();
    }
    // A header value the metadata cannot hold (a negative reference DM, say)
    // makes that field unknown rather than the file unreadable.
    if (obs.dm && (!utils::is_finite(*obs.dm) || *obs.dm < 0)) {
        spdlog::warn("'{}': ignoring header DM {} (not a finite, nonnegative "
                     "value); the DM is unknown",
                     path.string(), *obs.dm);
        obs.dm.reset();
    }
    if (obs.start_mjd &&
        (!utils::is_finite(*obs.start_mjd) || *obs.start_mjd <= 0)) {
        spdlog::warn("'{}': ignoring header start MJD {}; it is unknown",
                     path.string(), *obs.start_mjd);
        obs.start_mjd.reset();
    }
    obs.validate();
    return obs;
}

} // namespace

class TimeSeries::Impl {
public:
    std::vector<float> ts_e;
    std::vector<float> ts_v;
    psrio::Header header;
    ObservationMetadata observation;
};

TimeSeries::TimeSeries(std::vector<float> ts_e,
                       std::vector<float> ts_v,
                       double dt)
    : m_impl(std::make_unique<Impl>()) {
    error_check::check(ts_e.size() == ts_v.size(),
                       "ts_e and ts_v must have the same length");
    error_check::check(!ts_e.empty(), "timeseries is empty");
    error_check::check(utils::is_finite(dt) && dt > 0.0, "dt must be positive");
    validate_ingress_arrays(ts_e, ts_v);
    m_impl->header.tsamp     = dt;
    m_impl->header.nsamples  = ts_e.size();
    m_impl->header.nbits     = 32;
    m_impl->header.nchans    = 1;
    m_impl->header.nifs      = 1;
    m_impl->header.data_type = "time series";
    m_impl->ts_e             = std::move(ts_e);
    m_impl->ts_v             = std::move(ts_v);
}

TimeSeries::~TimeSeries() = default;

TimeSeries::TimeSeries(const TimeSeries& other)
    : m_impl(std::make_unique<Impl>(*other.m_impl)) {}

TimeSeries& TimeSeries::operator=(const TimeSeries& other) {
    if (this != &other) {
        m_impl = std::make_unique<Impl>(*other.m_impl);
    }
    return *this;
}

TimeSeries::TimeSeries(TimeSeries&&) noexcept = default;

TimeSeries& TimeSeries::operator=(TimeSeries&&) noexcept = default;

std::span<float> TimeSeries::get_ts_e() noexcept { return m_impl->ts_e; }

std::span<const float> TimeSeries::get_ts_e() const noexcept {
    return m_impl->ts_e;
}

std::span<float> TimeSeries::get_ts_v() noexcept { return m_impl->ts_v; }

std::span<const float> TimeSeries::get_ts_v() const noexcept {
    return m_impl->ts_v;
}

const ObservationMetadata& TimeSeries::get_observation() const noexcept {
    return m_impl->observation;
}

double TimeSeries::get_dt() const noexcept { return m_impl->header.tsamp; }

SizeType TimeSeries::get_nsamps() const noexcept { return m_impl->ts_e.size(); }

double TimeSeries::get_tobs() const noexcept {
    return static_cast<double>(get_nsamps()) * get_dt();
}

TimeSeries TimeSeries::read(const std::filesystem::path& path,
                            const ReadOptions& options) {
    // Read straight into the series' own buffer: a psrio::TimeSeries would
    // hold a second copy of the samples while they are copied out. The
    // reader maps the file, and the pages it touched count as resident until
    // it closes, so it closes before the variance is allocated.
    psrio::Header header;
    std::vector<float> samples;
    {
        psrio::TimeSeriesReader reader = open_reader(path);
        header                         = reader.header();
        samples.resize(header.nsamples);
        call_psrio([&] { return reader.read_data(std::span<float>(samples)); });
    }
    std::vector<float> variance(samples.size(), 1.0F);
    if (options.preprocess) {
        io::preprocess(samples, header.tsamp, samples, variance,
                       options.preprocessing,
                       Exec::cpu(std::max(options.nthreads, 1)));
    }
    TimeSeries series(std::move(samples), std::move(variance), header.tsamp);
    const double tsamp             = header.tsamp;
    series.m_impl->header          = std::move(header);
    series.m_impl->header.tsamp    = tsamp;
    series.m_impl->header.nsamples = series.get_nsamps();
    series.m_impl->observation     = observation_from_header(
        path, series.m_impl->header, series.get_nsamps());
    return series;
}

TimeSeriesInfo TimeSeries::read_info(const std::filesystem::path& path) {
    const psrio::TimeSeriesReader reader = open_reader(path);
    return {.nsamps      = reader.nsamples(),
            .dt          = reader.dt(),
            .observation = observation_from_header(path, reader.header(),
                                                   reader.nsamples())};
}

PreprocessReport TimeSeries::preprocess(const PreprocessOptions& options,
                                        Exec exec) {
    // Fresh outputs keep the series valid if preprocessing throws.
    std::vector<float> ts_e(m_impl->ts_e.size());
    std::vector<float> ts_v(m_impl->ts_v.size());
    auto report = io::preprocess(m_impl->ts_e, m_impl->header.tsamp, ts_e, ts_v,
                                 options, exec);
    m_impl->ts_e = std::move(ts_e);
    m_impl->ts_v = std::move(ts_v);
    return report;
}

void TimeSeries::write(const std::filesystem::path& path) const {
    error_check::check(utils::is_finite(m_impl->header.tsamp) &&
                           m_impl->header.tsamp > 0.0,
                       "tsamp must be positive");
    psrio::Header header = m_impl->header;
    header.nsamples      = m_impl->ts_e.size();
    header.nbits         = 32;
    if (header.raj != 0.0) {
        header.ra = psrio::astro::ra_to_string(header.raj);
    }
    if (header.dej != 0.0) {
        header.dec = psrio::astro::dec_to_string(header.dej);
    }
    psrio::TimeSeries series(
        std::vector<float>(m_impl->ts_e.begin(), m_impl->ts_e.end()), header);
    switch (kind_from_path(path)) {
    case FileKind::kTim:
        call_psrio([&] { return series.to_tim(path); });
        break;
    case FileKind::kDat: {
        const auto stem = path.parent_path() / path.stem();
        call_psrio([&] { return series.to_dat(stem); });
        break;
    }
    }
}

} // namespace loki::io

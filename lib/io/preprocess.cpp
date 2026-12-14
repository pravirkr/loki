#include "loki/io/preprocess.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "loki/common/backend.hpp"

#include "lib/common/dispatch.hpp"
#include "lib/detail/nvtx.hpp"
#include "lib/detail/utils.hpp"
#include "lib/io/preprocess_engine.hpp"

namespace loki::io {
namespace {

[[nodiscard]] bool parse_double_token(const std::string& token, double& out) {
    errno          = 0;
    char* end      = nullptr;
    const double v = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size() || errno == ERANGE ||
        !utils::is_finite(v)) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] bool parse_size_token(const std::string& token, SizeType& out) {
    const auto [ptr, ec] =
        std::from_chars(token.data(), token.data() + token.size(), out);
    return ec == std::errc{} && ptr == token.data() + token.size();
}

[[nodiscard]] bool parse_grow_token(const std::string& token, bool& out) {
    std::string lower = token;
    std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower == "0" || lower == "false") {
        out = false;
        return true;
    }
    if (lower == "1" || lower == "true") {
        out = true;
        return true;
    }
    return false;
}

} // namespace

std::vector<Birdie> read_birdies_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error(
            fmt::format("cannot open birdies file '{}'", path.string()));
    }
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    const bool zaplist = (ext == ".zaplist");

    std::vector<Birdie> out;
    std::string line;
    SizeType line_no   = 0;
    SizeType n_skipped = 0; // barycentric and pulsar lines
    while (std::getline(in, line)) {
        ++line_no;
        if (const auto hash = line.find('#'); hash != std::string::npos) {
            line.erase(hash);
        }
        std::istringstream iss(line);
        std::vector<std::string> tokens;
        for (std::string tok; iss >> tok;) {
            tokens.push_back(std::move(tok));
        }
        if (tokens.empty()) {
            continue;
        }
        // A series is searched at topocentric frequencies, so a barycentric
        // line ("B" in a .zaplist, bary = 1 in a .birds file) or a pulsar
        // line ("P name n_harmonics") cannot be zapped where it lies.
        if ((zaplist && tokens[0].front() == 'B') ||
            (!zaplist && tokens[0].front() == 'P')) {
            ++n_skipped;
            continue;
        }
        const auto max_tokens = zaplist ? SizeType{2} : SizeType{5};
        if (tokens.size() < 2 || tokens.size() > max_tokens) {
            throw std::invalid_argument(fmt::format(
                "{}:{}: expected {}", path.string(), line_no,
                zaplist ? "'freq_hz width_hz'"
                        : "'freq_hz width_hz [n_harmonics [grow [bary]]]'"));
        }
        double freq        = 0.0;
        double width       = 0.0;
        SizeType harmonics = 1;
        bool width_grows   = false;
        bool barycentric   = false;
        if (!parse_double_token(tokens[0], freq) ||
            !parse_double_token(tokens[1], width) || freq <= 0.0 ||
            width < 0.0) {
            throw std::invalid_argument(fmt::format(
                "{}:{}: birdie needs finite freq_hz > 0 and width_hz >= 0",
                path.string(), line_no));
        }
        if (tokens.size() >= 3 &&
            (!parse_size_token(tokens[2], harmonics) || harmonics == 0)) {
            throw std::invalid_argument(fmt::format(
                "{}:{}: n_harmonics must be a positive integer in a birdies "
                "file (to zap up to Nyquist, use n_harmonics = 0 in the "
                "birdies list of the configuration)",
                path.string(), line_no));
        }
        if (tokens.size() >= 4 && !parse_grow_token(tokens[3], width_grows)) {
            throw std::invalid_argument(
                fmt::format("{}:{}: grow must be 0, 1, false, or true",
                            path.string(), line_no));
        }
        if (tokens.size() == 5 && !parse_grow_token(tokens[4], barycentric)) {
            throw std::invalid_argument(
                fmt::format("{}:{}: bary must be 0, 1, false, or true",
                            path.string(), line_no));
        }
        if (barycentric) {
            ++n_skipped;
            continue;
        }
        out.push_back(Birdie{.freq        = freq,
                             .width       = width,
                             .harmonics   = harmonics,
                             .width_grows = width_grows});
    }
    if (n_skipped > 0) {
        spdlog::warn("'{}': skipped {} barycentric or pulsar line(s); only "
                     "topocentric birdies are zapped",
                     path.string(), n_skipped);
    }
    return out;
}

void PreprocessOptions::validate() const {
    const PreprocessOptions& o = *this;
    const auto require         = [](bool ok, const char* what) {
        if (!ok) {
            throw std::invalid_argument(fmt::format("preprocess: {}", what));
        }
    };
    require(utils::is_finite(o.filter_window) && o.filter_window >= 0.0,
            "filter_window must be finite and >= 0");
    require(utils::is_finite(o.variance_window) && o.variance_window >= 0.0,
            "variance_window must be finite and >= 0");
    require(o.window_blocks >= 1, "window_blocks must be >= 1");
    for (const double s : o.block_scales) {
        require(utils::is_finite(s) && s > 0.0,
                "block_scales must be finite and > 0");
    }
    require(utils::is_finite(o.block_sigma) && o.block_sigma > 0.0,
            "block_sigma must be > 0");
    require(utils::is_finite(o.min_good_fraction) &&
                o.min_good_fraction >= 0.0 && o.min_good_fraction <= 1.0,
            "min_good_fraction must be in [0, 1]");
    require(utils::is_finite(o.clip_sigma) && o.clip_sigma >= 0.0,
            "clip_sigma must be >= 0 (0 disables)");
    require(utils::is_finite(o.zap_sigma) && o.zap_sigma > 0.0,
            "zap_sigma must be > 0");
    require(o.zap_whiten_bins >= 3, "zap_whiten_bins must be >= 3");
    for (const auto& b : o.birdies) {
        require(utils::is_finite(b.freq) && b.freq > 0.0 &&
                    utils::is_finite(b.width) && b.width >= 0.0,
                "birdies need freq > 0 and width >= 0");
    }
    require(o.fast_median_min_points >= 1,
            "fast_median_min_points must be >= 1");
    if (o.red_noise != RedNoiseMode::kOff) {
        require(o.method == PreprocessMethod::kRobust,
                "red_noise needs the robust method");
        require(o.gain_model == GainModel::kAdditive,
                "red_noise needs gain_model \"additive\": the whitening "
                "models red noise added to the signal, not a gain that "
                "scales it");
    }
    if (o.red_noise_model) {
        const auto& m = *o.red_noise_model;
        require(utils::is_finite(m.f_knee) && m.f_knee > 0.0 &&
                    utils::is_finite(m.alpha) && m.alpha > 0.0,
                "red_noise_model needs f_knee > 0 and alpha > 0");
    }
    if (o.red_noise_gate_threshold) {
        require(utils::is_finite(*o.red_noise_gate_threshold) &&
                    *o.red_noise_gate_threshold > 0.0,
                "red_noise_gate_threshold must be > 0");
    }
}

PreprocessReport preprocess(std::span<const float> raw,
                            double tsamp,
                            std::span<float> ts_e,
                            std::span<float> ts_v,
                            const PreprocessOptions& options,
                            Exec exec) {
    if (raw.empty()) {
        throw std::invalid_argument("preprocess: input is empty");
    }
    if (ts_e.size() != raw.size() || ts_v.size() != raw.size()) {
        throw std::invalid_argument(
            "preprocess: ts_e and ts_v must have the input length");
    }
    if (!utils::is_finite(tsamp) || tsamp <= 0.0) {
        throw std::invalid_argument("preprocess: tsamp must be positive");
    }
    options.validate();
    const nvtx::Range range("preprocess");
    const auto* rb       = raw.data();
    const auto* re       = rb + raw.size();
    const auto* eb       = ts_e.data();
    const auto* vb       = ts_v.data();
    const bool e_partial = rb != eb && std::less<>{}(eb, re) &&
                           std::less<>{}(rb, eb + ts_e.size());
    const bool v_overlap =
        std::less<>{}(vb, re) && std::less<>{}(rb, vb + ts_v.size());
    if (e_partial || v_overlap ||
        (std::less<>{}(vb, eb + ts_e.size()) &&
         std::less<>{}(eb, vb + ts_v.size()))) {
        throw std::invalid_argument(
            "preprocess: buffers overlap (only raw == ts_e is allowed)");
    }
    if (exec.backend == Backend::kCPU) {
        return detail::preprocess_cpu(raw, tsamp, ts_e, ts_v, options,
                                      exec.nthreads);
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        // The GPU runs the robust method, spectral zap included; the
        // z-score method (legacy, verification) has no GPU kernels and
        // runs on the CPU.
        if (options.method != PreprocessMethod::kRobust) {
            return detail::preprocess_cpu(raw, tsamp, ts_e, ts_v, options,
                                          exec.nthreads);
        }
        return detail::preprocess_gpu(raw, tsamp, ts_e, ts_v, options,
                                      exec.device);
    }
#endif
    loki::detail::throw_unavailable("preprocess", exec.backend);
}

} // namespace loki::io

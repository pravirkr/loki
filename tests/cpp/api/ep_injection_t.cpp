#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>
#include <highfive/highfive.hpp>

#include "loki/algorithms/injection_truth.hpp"
#include "loki/algorithms/prune.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/pipelines/ep_freq_sweep.hpp"
#include "loki/search/configs.hpp"
#include "loki/search/refold.hpp"
#include "loki/simulation/modulate.hpp"
#include "loki/simulation/pulse.hpp"

#include "temp_dir.hpp"

#ifndef LOKI_APP_PATH
#define LOKI_APP_PATH ""
#endif

using loki::SizeType;
using loki::algorithms::InjectionLevelTrace;
using loki::algorithms::InjectionTruth;
using loki::pipelines::EPFreqSweep;
using loki::search::PulsarSearchConfig;
using loki::simulation::CircularModulator;
using loki::simulation::ModulatorParams;
using loki::simulation::PulseSignalConfig;

namespace {

HighFive::CompoundType trace_compound_type() {
    return {
        {"level", HighFive::create_datatype<SizeType>()},
        {"seg_idx", HighFive::create_datatype<SizeType>()},
        {"n_in_box", HighFive::create_datatype<SizeType>()},
        {"t_mid", HighFive::create_datatype<double>()},
        {"threshold", HighFive::create_datatype<float>()},
        {"dist_min", HighFive::create_datatype<float>()},
        {"nearest_score", HighFive::create_datatype<float>()},
        {"in_box_score", HighFive::create_datatype<float>()},
    };
}

std::vector<InjectionLevelTrace> read_run_trace(const std::filesystem::path& h5,
                                                const std::string& run_name) {
    const HighFive::File file(h5.string(), HighFive::File::ReadOnly);
    const auto run = file.getGroup("chunks/chunk_0000/runs/" + run_name);
    REQUIRE(run.exist("injection_trace"));
    const auto ds    = run.getDataSet("injection_trace");
    const auto dims  = ds.getDimensions();
    const SizeType n = dims.empty() ? 0UL : dims[0];
    std::vector<InjectionLevelTrace> out(n);
    if (n > 0) {
        ds.read_raw(out.data(), trace_compound_type());
    }
    return out;
}

std::pair<int, std::string> run_cli(const std::string& args,
                                    const std::filesystem::path& log) {
    const std::string cmd = fmt::format(R"("{}" -q {} > "{}" 2>&1)",
                                        LOKI_APP_PATH, args, log.string());
    // NOLINTNEXTLINE(bugprone-command-processor): runs the built CLI on purpose
    const int status = std::system(cmd.c_str());
    std::ifstream in(log);
    return {status, std::string((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>())};
}

} // namespace

TEST_CASE("PulseSignalConfig::inject is linear in S/N and respects weights "
          "and masks",
          "[injection][simulation]") {
    constexpr SizeType kNsamps = 1U << 16U;
    constexpr double kDt       = 1e-3;
    constexpr double kFreq     = 12.5;
    constexpr SizeType kBins   = 32;
    constexpr double kTref     = 0.5 * static_cast<double>(kNsamps) * kDt;

    // Heteroscedastic weights with a masked block in the middle.
    std::vector<float> ts_v(kNsamps, 1.0F);
    for (SizeType i = 0; i < kNsamps; ++i) {
        ts_v[i] = (i >= 10000 && i < 15000)
                      ? 0.0F
                      : static_cast<float>(0.5 + (0.5 * ((i / 1024U) % 4U)));
    }
    std::vector<float> e10(kNsamps, 0.0F);
    std::vector<float> e20(kNsamps, 0.0F);

    ModulatorParams mod;
    mod.acc = 1.5e4;
    const PulseSignalConfig cfg10(1.0 / kFreq, kDt, kNsamps, 10.0, 0.15,
                                  "derivative", mod, kTref, 7);
    const PulseSignalConfig cfg20(1.0 / kFreq, kDt, kNsamps, 20.0, 0.15,
                                  "derivative", mod, kTref, 7);
    const double s10 = cfg10.inject(e10, ts_v, kBins, "gaussian", 0.4);
    const double s20 = cfg20.inject(e20, ts_v, kBins, "gaussian", 0.4);

    // Exact linearity in requested S/N.
    CHECK(s20 == Catch::Approx(2.0 * s10).epsilon(1e-6));
    for (SizeType i = 0; i < kNsamps; ++i) {
        if (ts_v[i] == 0.0F) {
            CHECK(e10[i] == 0.0F);
            CHECK(e20[i] == 0.0F);
        } else {
            CHECK(e20[i] == Catch::Approx(2.0F * e10[i]).margin(1e-5));
        }
    }

    // Signal-only refold at the exact ephemeris matches requested S/N.
    loki::search::RefoldOptions opts;
    opts.nbins    = kBins;
    opts.nsub     = 32;
    opts.df_steps = 1;
    const auto tgt =
        loki::search::refold_taylor_target(kFreq, std::array{mod.acc});
    const auto r10 = loki::search::refold(e10, ts_v, kDt, kTref, tgt, opts);
    const auto r20 = loki::search::refold(e20, ts_v, kDt, kTref, tgt, opts);
    CHECK(r10.snr_in == Catch::Approx(10.0).epsilon(2e-2));
    CHECK(r20.snr_in == Catch::Approx(20.0).epsilon(2e-2));
}

TEST_CASE("InjectionTruth::eval_at matches CircularModulator gauge derivatives",
          "[injection]") {
    constexpr double kFreq = 640.3;
    constexpr double kPorb = 9000.0;
    constexpr double kMc   = 0.2;
    constexpr double kPsi  = 0.3;
    constexpr double kTref = 2000.0;
    constexpr double kTmid = 2750.0;

    const double x_orb = InjectionTruth::circular_x_orb(kPorb, kMc, 1.4, 1.0);
    const double omega = (2.0 * std::numbers::pi) / kPorb;
    const CircularModulator at_mid(kPorb, kPsi + (omega * (kTmid - kTref)),
                                   x_orb, std::nullopt, 1.4, 1.0);
    const auto gauge = at_mid.to_derivatives_gauge(kFreq);

    InjectionTruth truth;
    truth.freq     = kFreq;
    truth.t_ref    = kTref;
    truth.circular = true;
    truth.p_orb    = kPorb;
    truth.x_orb    = x_orb;
    truth.psi      = kPsi;

    std::array<double, 5> p{};
    truth.eval_at(kTmid, 5, p.data());
    CHECK(p[0] == Catch::Approx(gauge.crackle).epsilon(1e-12));
    CHECK(p[1] == Catch::Approx(gauge.snap).epsilon(1e-12));
    CHECK(p[2] == Catch::Approx(gauge.jerk).epsilon(1e-12));
    CHECK(p[3] == Catch::Approx(gauge.acc).epsilon(1e-12));
    CHECK(p[4] == Catch::Approx(gauge.freq).epsilon(1e-12));
}

TEST_CASE("EPFreqSweep per-level injection tracking matches on CPU and CUDA",
          "[injection][ep]") {
    constexpr SizeType kNsamps = 1U << 16U;
    constexpr double kDt       = 64e-6;
    constexpr double kFreq     = 142.3;
    constexpr double kAcc      = 5.0;
    constexpr double kSnr      = 16.0;
    constexpr double kTref     = 0.5 * static_cast<double>(kNsamps) * kDt;

    std::mt19937_64 rng(9);
    std::normal_distribution<float> norm(0.0F, 1.0F);
    std::vector<float> ts_e(kNsamps);
    std::vector<float> ts_v(kNsamps, 1.0F);
    for (float& x : ts_e) {
        x = norm(rng);
    }
    ModulatorParams mod;
    mod.acc = kAcc;
    const PulseSignalConfig pcfg(1.0 / kFreq, kDt, kNsamps, kSnr, 0.1,
                                 "derivative", mod, kTref, 9);
    pcfg.inject(ts_e, ts_v, 32, "gaussian", 0.5);

    InjectionTruth truth;
    truth.freq     = kFreq;
    truth.t_ref    = kTref;
    truth.snr      = kSnr;
    truth.ducy     = 0.1;
    truth.acc      = kAcc;
    truth.cell_tol = 1.5;

    const std::vector<loki::ParamLimit> limits = {{-10.0, 10.0},
                                                  {140.0, 145.0}};
    const PulsarSearchConfig cfg(kNsamps, kDt, /*nbins=*/32, /*eta=*/1.0,
                                 limits, /*ducy_max=*/0.3, /*wtsp=*/1.5,
                                 /*use_fourier=*/false, /*nthreads=*/1,
                                 /*max_process_memory_gb=*/4.0,
                                 /*region_growth_factor=*/2.0,
                                 /*nbins_max=*/1024, /*nbins_min_lossy_bf=*/64,
                                 /*bseg_brute=*/1024, /*nsegments=*/8,
                                 /*snr_min=*/5.0,
                                 /*max_passing_candidates=*/1U << 22U,
                                 /*prune_poly_order=*/2);

    const loki::test::TempDir dir("loki-ep-injection");
    const std::vector<SizeType> ref_segs = {4};

    // Normal search without truth writes no injection_trace.
    {
        EPFreqSweep plain(cfg, /*show_progress=*/false, /*min_pd=*/0.5F,
                          "taylor", /*ref_ducy=*/0.1F, {}, std::nullopt,
                          std::nullopt, ref_segs, loki::Exec::cpu(1));
        plain.execute(ts_e, ts_v, dir.path(), "plain");
        const HighFive::File f((dir / "plain_ep_results.h5").string(),
                               HighFive::File::ReadOnly);
        const auto run = f.getGroup("chunks/chunk_0000/runs/004_00");
        CHECK_FALSE(run.exist("injection_trace"));
    }

    // Tracked CPU run.
    EPFreqSweep cpu_sweep(cfg, /*show_progress=*/false, /*min_pd=*/0.5F,
                          "taylor", /*ref_ducy=*/0.1F, {}, std::nullopt,
                          std::nullopt, ref_segs, loki::Exec::cpu(1));
    cpu_sweep.set_injection_truth(truth);
    cpu_sweep.execute(ts_e, ts_v, dir.path(), "cpu");
    const auto cpu_trace = read_run_trace(dir / "cpu_ep_results.h5", "004_00");
    REQUIRE(cpu_trace.size() == 8);
    CHECK(cpu_trace.front().level == 0);
    CHECK(cpu_trace.back().level == 7);
    CHECK(cpu_trace.back().n_in_box >= 1);
    CHECK(cpu_trace.back().dist_min <= 1.0F);
    CHECK(cpu_trace.back().in_box_score > 10.0F);

    if (loki::is_available(loki::Backend::kCUDA)) {
        EPFreqSweep gpu_sweep(cfg, /*show_progress=*/false, /*min_pd=*/0.5F,
                              "taylor", /*ref_ducy=*/0.1F, {}, std::nullopt,
                              std::nullopt, ref_segs, loki::Exec::cuda(0));
        gpu_sweep.set_injection_truth(truth);
        gpu_sweep.execute(ts_e, ts_v, dir.path(), "gpu");
        const auto gpu_trace =
            read_run_trace(dir / "gpu_ep_results.h5", "004_00");
        REQUIRE(gpu_trace.size() == cpu_trace.size());
        for (SizeType l = 0; l < cpu_trace.size(); ++l) {
            CHECK(gpu_trace[l].level == cpu_trace[l].level);
            CHECK(gpu_trace[l].seg_idx == cpu_trace[l].seg_idx);
            CHECK(gpu_trace[l].t_mid ==
                  Catch::Approx(cpu_trace[l].t_mid).margin(1e-9));
            CHECK(gpu_trace[l].dist_min ==
                  Catch::Approx(cpu_trace[l].dist_min).margin(1e-3));
            // Time-domain folds vary at float level on the GPU
            // (docs/architecture.md, rule 6): a leaf at the threshold can be
            // kept on one backend only.
            const auto n_cpu = static_cast<double>(cpu_trace[l].n_in_box);
            const auto n_gpu = static_cast<double>(gpu_trace[l].n_in_box);
            CHECK(std::abs(n_gpu - n_cpu) <= std::max(1.0, 0.05 * n_cpu));
            CHECK(gpu_trace[l].in_box_score ==
                  Catch::Approx(cpu_trace[l].in_box_score).margin(1e-2));
        }
    }
}

TEST_CASE("Injection traces of seed slices merge into the unsliced trace",
          "[injection][ep]") {
    constexpr SizeType kNsamps = 1U << 16U;
    constexpr double kDt       = 64e-6;
    constexpr double kFreq     = 142.3;
    constexpr double kAcc      = 5.0;
    constexpr double kSnr      = 16.0;
    constexpr double kTref     = 0.5 * static_cast<double>(kNsamps) * kDt;

    std::mt19937_64 rng(9);
    std::normal_distribution<float> norm(0.0F, 1.0F);
    std::vector<float> ts_e(kNsamps);
    std::vector<float> ts_v(kNsamps, 1.0F);
    for (float& x : ts_e) {
        x = norm(rng);
    }
    ModulatorParams mod;
    mod.acc = kAcc;
    const PulseSignalConfig pcfg(1.0 / kFreq, kDt, kNsamps, kSnr, 0.1,
                                 "derivative", mod, kTref, 9);
    pcfg.inject(ts_e, ts_v, 32, "gaussian", 0.5);

    InjectionTruth truth;
    truth.freq     = kFreq;
    truth.t_ref    = kTref;
    truth.snr      = kSnr;
    truth.ducy     = 0.1;
    truth.acc      = kAcc;
    truth.cell_tol = 1.5;

    const std::vector<loki::ParamLimit> limits = {{-10.0, 10.0},
                                                  {140.0, 145.0}};
    // With the archive on, its exact top-K across slices rescues the same
    // leaves as the unsliced run, so the traces still agree.
    const SizeType top_k = GENERATE(SizeType{0}, SizeType{64});
    CAPTURE(top_k);
    const auto cfg =
        PulsarSearchConfig(kNsamps, kDt, /*nbins=*/32, /*eta=*/1.0, limits,
                           /*ducy_max=*/0.3, /*wtsp=*/1.5,
                           /*use_fourier=*/false, /*nthreads=*/1,
                           /*max_process_memory_gb=*/4.0,
                           /*region_growth_factor=*/2.0,
                           /*nbins_max=*/1024, /*nbins_min_lossy_bf=*/64,
                           /*bseg_brute=*/1024, /*nsegments=*/8,
                           /*snr_min=*/5.0,
                           /*max_passing_candidates=*/1U << 22U,
                           /*prune_poly_order=*/2)
            .with_late_archive_top_k(top_k);

    const loki::test::TempDir dir(
        fmt::format("loki-ep-injection-slices-{}", top_k));
    const std::vector<SizeType> ref_segs = {4};
    const auto whole_cache               = dir / "whole.h5";
    const auto sliced_cache              = dir / "sliced.h5";
    {
        EPFreqSweep whole(cfg, /*show_progress=*/false, /*min_pd=*/0.5F,
                          "taylor", /*ref_ducy=*/0.1F, {}, whole_cache,
                          std::nullopt, ref_segs, loki::Exec::cpu(1));
        whole.set_injection_truth(truth);
        whole.execute(ts_e, ts_v, dir.path(), "whole");
    }
    // The same plan with three seed slices, as the planner sets them under a
    // tight limit.
    std::filesystem::copy_file(whole_cache, sliced_cache);
    {
        const HighFive::File f(sliced_cache.string(),
                               HighFive::File::ReadWrite);
        REQUIRE(f.getAttribute("nchunks").read<SizeType>() == 1);
        auto chunk = f.getGroup("chunks").getGroup("chunk_0000");
        const loki::plans::FFAPlan<float> plan(cfg.get_updated_ep_config(
            chunk.getAttribute("nbins").read<SizeType>(),
            chunk.getAttribute("eta").read<double>(),
            chunk.getAttribute("actual_f_start").read<double>(),
            chunk.getAttribute("actual_f_end").read<double>()));
        const auto n_freq = plan.get_param_counts().back().back();
        REQUIRE(n_freq >= 3);
        chunk.unlink("seed_slice_edges");
        chunk.createDataSet("seed_slice_edges",
                            std::vector<SizeType>{0, 1, n_freq / 2, n_freq});
    }
    {
        EPFreqSweep sliced(cfg, /*show_progress=*/false, /*min_pd=*/0.5F,
                           "taylor", /*ref_ducy=*/0.1F, {}, sliced_cache,
                           std::nullopt, ref_segs, loki::Exec::cpu(1));
        sliced.set_injection_truth(truth);
        sliced.execute(ts_e, ts_v, dir.path(), "sliced");
    }
    const auto whole_trace =
        read_run_trace(dir / "whole_ep_results.h5", "004_00");
    const auto sliced_trace =
        read_run_trace(dir / "sliced_ep_results.h5", "004_00");
    REQUIRE(whole_trace.size() == 8);
    REQUIRE(sliced_trace.size() == whole_trace.size());
    // Every leaf is pruned on its own, so the slices' trees at a level are
    // the unsliced tree at that level: counts add, minima and maxima agree.
    for (SizeType l = 0; l < whole_trace.size(); ++l) {
        CAPTURE(l);
        CHECK(sliced_trace[l].level == whole_trace[l].level);
        CHECK(sliced_trace[l].seg_idx == whole_trace[l].seg_idx);
        CHECK(sliced_trace[l].n_in_box == whole_trace[l].n_in_box);
        CHECK(sliced_trace[l].dist_min == whole_trace[l].dist_min);
        CHECK(sliced_trace[l].nearest_score == whole_trace[l].nearest_score);
        CHECK(sliced_trace[l].in_box_score == whole_trace[l].in_box_score);
    }
}

TEST_CASE("loki inject CLI reports recovery JSON and writes injection_trace",
          "[injection][cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir dir("loki-cli-inject");
    const auto log           = dir / "inject.log";
    const auto [status, out] = run_cli(
        fmt::format(
            R"(inject --white-noise --nsamps 65536 --tsamp 64e-6 --fmin 140 --fmax 145 --acc-min -10 --acc-max 10 --nbins 32 --eta 1.0 --nsegments 8 --bseg-brute 1024 --prune-poly-order 2 --min-pd 0.5 --ref-segs 4 --f 142.3 --acc 5.0 --snr 16.0 --backend cpu -t 1 -o "{}" -p cli --json)",
            dir.path().string()),
        log);
    INFO(out);
    REQUIRE(status == 0);
    CHECK(out.find("\"pd\": 1.000000") != std::string::npos);
    CHECK(out.find("\"recovered\": true") != std::string::npos);
    const auto trace = read_run_trace(dir / "cli_ep_results.h5", "004_00");
    REQUIRE(trace.size() == 8);
    CHECK(trace.back().n_in_box >= 1);
}

TEST_CASE("loki inject with a search config leaves the search's results file",
          "[injection][cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir dir("loki-cli-inject-config");
    const auto search_h5 = dir / "loki_ep_results.h5";
    {
        std::ofstream out(search_h5);
        out << "search product";
    }
    const auto cfg = dir / "search.toml";
    {
        std::ofstream out(cfg);
        out << fmt::format("[input]\n"
                           "nsamps = 65536\n"
                           "tsamp = 0.000064\n"
                           "[search]\n"
                           "f_min = 140.0\n"
                           "f_max = 145.0\n"
                           "acc_min = -10.0\n"
                           "acc_max = 10.0\n"
                           "nbins = 32\n"
                           "[ep]\n"
                           "nsegments = 8\n"
                           "[output]\n"
                           "outdir = \"{}\"\n"
                           "prefix = \"loki\"\n",
                           dir.path().generic_string());
    }
    const auto log           = dir / "inject.log";
    const auto [status, out] = run_cli(
        fmt::format(
            R"(inject -c "{}" --white-noise --nsamps 65536 --tsamp 64e-6 --fmin 140 --fmax 145 --acc-min -10 --acc-max 10 --nbins 32 --eta 1.0 --nsegments 8 --bseg-brute 1024 --prune-poly-order 2 --min-pd 0.5 --ref-segs 4 --f 142.3 --acc 5.0 --snr 16.0 --backend cpu -t 1 --json)",
            cfg.string()),
        log);
    INFO(out);
    REQUIRE(status == 0);
    std::ifstream in(search_h5);
    CHECK(std::string((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>()) == "search product");
    CHECK(std::filesystem::exists(dir / "inject_ep_results.h5"));
}

TEST_CASE("Greedy top-K late archive rescues late-pruned signals on CPU and "
          "CUDA and turns off cleanly at 0",
          "[ep][late_archive]") {
    constexpr SizeType kNsamps = 65536;
    constexpr double kTsamp    = 64e-6;
    constexpr double kTref     = 0.5 * static_cast<double>(kNsamps) * kTsamp;
    constexpr double kFreq     = 142.3;
    constexpr double kAcc      = 4.0;
    constexpr double kSnr      = 18.0;

    std::mt19937 rng(77);
    std::normal_distribution<float> norm(0.0F, 1.0F);
    std::vector<float> ts_e(kNsamps);
    std::vector<float> ts_v(kNsamps, 1.0F);
    for (float& x : ts_e) {
        x = norm(rng);
    }
    loki::simulation::ModulatorParams mod;
    mod.acc = kAcc;
    loki::simulation::PulseSignalConfig pcfg(1.0 / kFreq, kTsamp, kNsamps, kSnr,
                                             0.1, "derivative", mod, kTref, 77);
    (void)pcfg.inject(ts_e, ts_v, 32);

    const std::vector<loki::ParamLimit> limits{{.min = -10.0, .max = 10.0},
                                               {.min = 140.0, .max = 145.0}};
    const loki::search::PulsarSearchConfig base_cfg(
        kNsamps, kTsamp, 32, 1.0, limits, 0.3, 1.5, false, 1, 4.0, 1.5, 1024,
        64, SizeType{1024}, SizeType{8}, 7.0, 1U << 20U, 2);

    // Threshold spike at level 6 (after L_start = 4) prunes EVERY leaf in the
    // main tree, while the final level threshold (level 7) is normal (7.0).
    const std::vector<float> spike_thresh{1.0F, 1.0F,  1.0F, 1.0F,
                                          1.0F, 99.0F, 7.0F};
    const std::vector<SizeType> ref_segs{4U};

    auto run_one = [&](SizeType top_k, loki::Exec exec) {
        const auto cfg = base_cfg.with_late_archive_top_k(top_k);
        const loki::test::TempDir dir("loki-late-archive");
        loki::algorithms::EPMultiPass<float> ep(cfg, spike_thresh, std::nullopt,
                                                ref_segs, {}, 1U << 14U, 1024,
                                                "taylor", false, {}, exec);
        ep.execute(ts_e, ts_v, dir.path(), "la");
        const auto h5_path = dir / "la_pruning_nstages_8_results.h5";
        const HighFive::File file(h5_path.string(), HighFive::File::ReadOnly);
        const auto run = file.getGroup("runs/004_00");
        std::vector<float> scores;
        run.getDataSet("scores").read(scores);
        float max_s = 0.0F;
        for (float s : scores) {
            max_s = std::max(max_s, s);
        }
        return std::pair{scores.size(), max_s};
    };

    // Disabled (0): spike kills everything -> 0 final leaves.
    const auto [n_off_cpu, max_off_cpu] = run_one(0, loki::Exec::cpu());
    CHECK(n_off_cpu == 0);
    CHECK(max_off_cpu == 0.0F);

    // Enabled (16): late archive extends top-16 from levels 4..5 across the
    // spike and rescues the injected pulsar cleanly.
    const auto [n_on_cpu, max_on_cpu] = run_one(16, loki::Exec::cpu());
    CHECK(n_on_cpu > 0);
    CHECK(max_on_cpu > 12.0F);

    if (loki::is_available(loki::Backend::kCUDA)) {
        const auto [n_off_gpu, max_off_gpu] = run_one(0, loki::Exec::cuda(0));
        CHECK(n_off_gpu == 0);
        CHECK(max_off_gpu == 0.0F);

        const auto [n_on_gpu, max_on_gpu] = run_one(16, loki::Exec::cuda(0));
        CHECK(n_on_gpu == n_on_cpu);
        CHECK(max_on_gpu == Catch::Approx(max_on_cpu).margin(1e-3));
    }
}

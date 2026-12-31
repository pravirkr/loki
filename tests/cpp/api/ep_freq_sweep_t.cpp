#include "loki/pipelines/ep_freq_sweep.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <fmt/format.h>
#include <highfive/highfive.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/io/candidate_file.hpp"
#include "loki/search/configs.hpp"

#include "temp_dir.hpp"

using Catch::Matchers::ContainsSubstring;
using loki::Backend;
using loki::Exec;
using loki::ParamLimit;
using loki::SizeType;
using loki::algorithms::EPRegionPlanner;
using loki::pipelines::EPFreqSweep;
using loki::search::PulsarSearchConfig;
using loki::test::TempDir;

namespace {

PulsarSearchConfig make_test_cfg(double max_memory_gb = 4.0,
                                 double f_min         = 140.0,
                                 double f_max         = 145.0,
                                 int n_threads        = 0,
                                 bool use_fourier     = false,
                                 bool use_kadane      = false) {
    constexpr SizeType kNsamps = 1U << 16U;
    constexpr double kTsamp    = 64e-6;
    const std::vector<ParamLimit> limits{
        ParamLimit{.min = -10.0, .max = 10.0},
        ParamLimit{.min = f_min, .max = f_max},
    };
    const int nthreads =
        n_threads > 0
            ? n_threads
            : std::clamp(static_cast<int>(std::thread::hardware_concurrency()),
                         1, 8);
    return {kNsamps,
            kTsamp,
            /*nbins=*/32,
            /*eta=*/1.0,
            limits,
            /*ducy_max=*/0.3,
            /*wtsp=*/1.5,
            /*use_fourier=*/use_fourier,
            nthreads,
            max_memory_gb,
            /*region_growth_factor=*/2.0,
            /*nbins_max=*/1024,
            /*nbins_min_lossy_bf=*/64,
            /*bseg_brute=*/1024,
            /*nsegments=*/8,
            /*snr_min=*/5.0,
            /*max_passing_candidates=*/1U << 22U,
            /*prune_poly_order=*/2,
            /*p_orb_min=*/1e-5,
            /*m_c_max=*/10.0,
            /*m_p_min=*/1.4,
            /*propagator_significance=*/2.0,
            /*validation_significance=*/5.0,
            /*use_conservative_tile=*/false,
            /*use_boxcar_kadane=*/use_kadane};
}

std::pair<std::vector<float>, std::vector<float>>
make_noise_series(SizeType nsamps, unsigned seed = 42) {
    std::vector<float> ts_e(nsamps);
    std::vector<float> ts_v(nsamps, 1.0F);
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0F, 1.0F);
    for (auto& x : ts_e) {
        x = noise(rng);
    }
    return {std::move(ts_e), std::move(ts_v)};
}

void check_memory_bounded_chunks(const PulsarSearchConfig& cfg,
                                 const EPRegionPlanner<float>& planner) {
    REQUIRE(planner.get_nchunks() > 0);
    const auto& chunks = planner.get_chunk_cfgs();
    const auto& stats  = planner.get_stats();

    REQUIRE(stats.get_nchunks() == chunks.size());
    CHECK(stats.get_max_memory_gb() <= cfg.get_max_process_memory_gb());
    CHECK(stats.get_max_sugg() >= 1024U);

    for (const auto& chunk : chunks) {
        CHECK(chunk.nominal_f_start < chunk.nominal_f_end);
        CHECK(chunk.actual_f_start <= chunk.nominal_f_start);
        CHECK(chunk.actual_f_end >= chunk.nominal_f_end);
        CHECK(chunk.chunk_memory_gb <= cfg.get_max_process_memory_gb());
        CHECK(chunk.max_sugg >= 1024U);
        CHECK(chunk.branch_max >= 1U);
        CHECK(!chunk.threshold_scheme.empty());
        CHECK(!chunk.branching_pattern.empty());
        CHECK(chunk.peak_complexity >= 1.0);
    }
}

} // namespace

TEST_CASE("EPRegionPlanner wide band covers two regions and reports maxima",
          "[ep_freq_sweep]") {
    // 70-145 Hz spans two period octaves: 32 bins above 72.5 Hz, 64 below.
    // One planner serves the region, stats, memory and branch_max checks.
    const auto cfg = make_test_cfg(4.0, 70.0, 145.0);
    const EPRegionPlanner<float> planner(cfg, /*min_pd=*/0.1F, "taylor",
                                         /*ref_ducy=*/0.1F);
    check_memory_bounded_chunks(cfg, planner);
    const auto& chunks = planner.get_chunk_cfgs();
    const auto& stats  = planner.get_stats();

    std::set<SizeType> region_nbins;
    for (const auto& chunk : chunks) {
        region_nbins.insert(chunk.cfg.get_nbins());
        CHECK(!chunk.threshold_scheme.empty());
    }
    CHECK(region_nbins == std::set<SizeType>{32U, 64U});

    REQUIRE(stats.get_chunk_stats().size() == planner.get_nchunks());
    SizeType branch_max = 0;
    double memory_gb    = 0.0;
    for (const auto& chunk : stats.get_chunk_stats()) {
        branch_max = std::max(branch_max, chunk.branch_max);
        memory_gb  = std::max(memory_gb, chunk.memory_gb);
    }
    REQUIRE(branch_max > 0);
    REQUIRE(memory_gb > 0.0);
    CHECK(stats.get_max_branch_max() == branch_max);
    // The sweep peak (per-thread workspaces of the largest nbins run plus the
    // shared FFA buffers) is at least any single chunk and within the limit.
    CHECK(stats.get_max_memory_gb() >= static_cast<float>(memory_gb));
    CHECK(stats.get_max_memory_gb() <= cfg.get_max_process_memory_gb());

    const auto& chunk_stats = stats.get_chunk_stats();
    REQUIRE(chunk_stats.size() == chunks.size());
    for (SizeType i = 0; i < chunks.size(); ++i) {
        const loki::plans::FFAPlan<float> plan(chunks[i].cfg);
        const auto forecast = plan.forecast_branching("taylor");
        const auto needed   = std::max(forecast.max_children, SizeType{1});
        CHECK(chunks[i].branch_max >= needed);
        CHECK(chunk_stats[i].branch_max == chunks[i].branch_max);
    }
}

TEST_CASE("EPRegionPlanner rejects a stale plan cache version",
          "[ep_freq_sweep]") {
    const TempDir dir("loki-ep-plan-stale");
    const auto cache_file = dir / "ep_plan_stale.h5";

    const auto cfg = make_test_cfg(4.0, 140.0, 145.0);
    {
        const EPRegionPlanner<float> planner(cfg, 0.1F, "taylor", 0.1F,
                                             cache_file);
    }
    {
        HighFive::File file(cache_file.string(), HighFive::File::ReadWrite);
        file.getAttribute("ep_plan_cache_version").write(std::string("1.0.0"));
    }
    CHECK_THROWS_AS(
        EPRegionPlanner<float>(cfg, 0.1F, "taylor", 0.1F, cache_file),
        std::invalid_argument);
}

TEST_CASE("A plan cache made for other resources is not replaced",
          "[ep_freq_sweep]") {
    const TempDir dir("loki-ep-plan-owner");
    const auto cache_file = dir / "plan.h5";
    const auto bytes      = [&] {
        std::ifstream in(cache_file, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    const EPRegionPlanner<float> planner(make_test_cfg(4.0, 140.0, 145.0), 0.1F,
                                         "taylor", 0.1F, cache_file);
    // The same resources: replaced, whatever was planned.
    REQUIRE_NOTHROW(planner.save_cache(cache_file));
    const auto original = bytes();
    const EPRegionPlanner<float> other(make_test_cfg(3.0, 140.0, 145.0), 0.1F,
                                       "taylor", 0.1F);
    CHECK_THROWS_WITH(other.save_cache(cache_file),
                      ContainsSubstring("max_process_memory_gb 4"));
    CHECK(bytes() == original);
    REQUIRE_NOTHROW(other.save_cache(cache_file, /*replace=*/true));
    CHECK(bytes() != original);
    REQUIRE_NOTHROW(planner.save_cache(cache_file, /*replace=*/true));
    // A cache that does not record its resources is replaced.
    {
        HighFive::File file(cache_file.string(), HighFive::File::ReadWrite);
        file.deleteAttribute("ep_backend");
    }
    REQUIRE_NOTHROW(other.save_cache(cache_file));
    // So is a damaged one, but not a file that never was one.
    std::filesystem::resize_file(cache_file, 1000);
    REQUIRE_NOTHROW(other.save_cache(cache_file));
    std::ofstream(cache_file) << "[search]\n";
    CHECK_THROWS_WITH(other.save_cache(cache_file),
                      ContainsSubstring("not an HDF5 file"));
    CHECK(bytes() == "[search]\n");
    CHECK(std::distance(std::filesystem::directory_iterator(dir.path()), {}) ==
          1);
}

TEST_CASE("EPRegionPlanner HDF5 cache round-trip and validation",
          "[ep_freq_sweep]") {
    const TempDir outdir("loki-ep-plan-cache");
    const auto cache_file = outdir / "loki_test_ep_plan_cache_fast.h5";

    const auto cfg = make_test_cfg(4.0, 140.0, 145.0);
    const EPRegionPlanner<float> planner(cfg, /*min_pd=*/0.1F, "taylor",
                                         /*ref_ducy=*/0.1F, cache_file);

    REQUIRE(std::filesystem::exists(cache_file));
    const auto& orig_chunks = planner.get_chunk_cfgs();

    // Reload from cache into a new planner
    EPRegionPlanner<float> reloaded(cfg, /*min_pd=*/0.1F, "taylor",
                                    /*ref_ducy=*/0.1F, cache_file);

    REQUIRE(reloaded.get_nchunks() == planner.get_nchunks());
    CHECK(reloaded.get_stats().get_max_memory_gb() ==
          planner.get_stats().get_max_memory_gb());
    CHECK(planner.get_stats().get_total_forecast_leaves() > 0.0);
    CHECK(planner.get_stats().get_estimated_search_s() > 0.0);
    CHECK(std::abs(reloaded.get_stats().get_total_forecast_leaves() -
                   planner.get_stats().get_total_forecast_leaves()) <= 1e-6);
    CHECK(std::abs(reloaded.get_stats().get_estimated_search_s() -
                   planner.get_stats().get_estimated_search_s()) <= 1e-9);
    const auto& loaded_chunks = reloaded.get_chunk_cfgs();

    for (SizeType i = 0; i < orig_chunks.size(); ++i) {
        CHECK(std::abs(orig_chunks[i].nominal_f_start -
                       loaded_chunks[i].nominal_f_start) < 1e-9);
        CHECK(std::abs(orig_chunks[i].nominal_f_end -
                       loaded_chunks[i].nominal_f_end) < 1e-9);
        CHECK(std::abs(orig_chunks[i].actual_f_start -
                       loaded_chunks[i].actual_f_start) < 1e-9);
        CHECK(std::abs(orig_chunks[i].actual_f_end -
                       loaded_chunks[i].actual_f_end) < 1e-9);
        CHECK(orig_chunks[i].max_sugg == loaded_chunks[i].max_sugg);
        CHECK(orig_chunks[i].ncoords == loaded_chunks[i].ncoords);
        CHECK(orig_chunks[i].branch_max == loaded_chunks[i].branch_max);
        CHECK(orig_chunks[i].threshold_scheme ==
              loaded_chunks[i].threshold_scheme);
        CHECK(orig_chunks[i].branching_pattern ==
              loaded_chunks[i].branching_pattern);
    }

    // Direct cache mismatch tests by modifying copy of cache file
    const auto make_modified_cache =
        [&](const std::string& filename, const std::string& attr,
            const auto& val) -> std::filesystem::path {
        const auto mod_path = outdir / filename;
        std::filesystem::copy_file(
            cache_file, mod_path,
            std::filesystem::copy_options::overwrite_existing);
        const HighFive::File f(mod_path.string(), HighFive::File::ReadWrite);
        f.getAttribute(attr).write(val);
        return mod_path;
    };

    // 1. Mismatched max_process_memory_gb
    {
        const auto bad = make_modified_cache("cache_bad_mem.h5",
                                             "max_process_memory_gb", 8.0);
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }

    // 2. Mismatched frequency range
    {
        const auto bad =
            make_modified_cache("cache_bad_fmin.h5", "f_min", 130.0);
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }

    // 3. Mismatched min_pd
    {
        const auto bad =
            make_modified_cache("cache_bad_minpd.h5", "min_pd", 0.5F);
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }

    // 4. Mismatched poly_basis
    {
        const auto bad = make_modified_cache("cache_bad_poly.h5", "poly_basis",
                                             std::string("chebyshev"));
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }

    // 4b. Mismatched propagator_significance and validation_significance
    {
        const auto bad_prop = make_modified_cache(
            "cache_bad_prop_sig.h5", "propagator_significance", 3.5);
        CHECK_THROWS_AS(reloaded.load_cache(bad_prop), std::invalid_argument);

        const auto bad_val = make_modified_cache(
            "cache_bad_val_sig.h5", "validation_significance", 7.0);
        CHECK_THROWS_AS(reloaded.load_cache(bad_val), std::invalid_argument);
    }

    // 4c. Seeds of a chunk other than this plan's
    {
        const auto bad = outdir / "cache_bad_ncoords.h5";
        std::filesystem::copy_file(cache_file, bad);
        {
            const HighFive::File f(bad.string(), HighFive::File::ReadWrite);
            f.getGroup("chunks/chunk_0000")
                .getAttribute("ncoords")
                .write(orig_chunks[0].ncoords + 1);
        }
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }

    // 5. Non-existent file
    CHECK_THROWS_AS(reloaded.load_cache(outdir / "does_not_exist_xyz.h5"),
                    std::runtime_error);

    // 6. Memory model inputs: workers, harvest store
    {
        // The memory-model kind is informational: a plan from the other
        // backend loads, and its peak is rechecked with this backend's policy.
        const auto other = make_modified_cache(
            "cache_other_kind.h5", "ep_memory_model_kind", std::string("cuda"));
        CHECK_NOTHROW(reloaded.load_cache(other));
    }
    {
        const auto bad = make_modified_cache(
            "cache_bad_workers.h5", "n_workers", cfg.get_nthreads() + 1);
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::invalid_argument);
    }
    {
        loki::algorithms::PruneRFIConfig harvest_rfi;
        harvest_rfi.harvest_scheme = {5.0F};
        CHECK_THROWS_AS(EPRegionPlanner<float>(cfg, 0.1F, "taylor", 0.1F,
                                               cache_file, harvest_rfi),
                        std::invalid_argument);
        // A disabled harvest is normalised: its cap does not matter.
        loki::algorithms::PruneRFIConfig no_harvest_rfi;
        no_harvest_rfi.max_harvests = 7;
        CHECK_NOTHROW(EPRegionPlanner<float>(cfg, 0.1F, "taylor", 0.1F,
                                             cache_file, no_harvest_rfi));
    }
    if (cfg.get_nthreads() > 1) {
        CHECK_THROWS_AS(EPRegionPlanner<float>(cfg, 0.1F, "taylor", 0.1F,
                                               cache_file, {}, SizeType{1}),
                        std::invalid_argument);
    }

    // 7. A plan that no longer fits the limit is rejected on load
    {
        const auto bad = outdir / "cache_bad_peak.h5";
        std::filesystem::copy_file(
            cache_file, bad, std::filesystem::copy_options::overwrite_existing);
        {
            const HighFive::File f(bad.string(), HighFive::File::ReadWrite);
            f.getGroup("chunks")
                .getGroup("chunk_0000")
                .getAttribute("max_sugg")
                .write(SizeType{1} << 30U);
        }
        CHECK_THROWS_AS(reloaded.load_cache(bad), std::runtime_error);
    }

    // 8. Seed slices: a run's frequency cells in slices round-trip, and edges
    // that do not split the chunk's cells are rejected.
    {
        CHECK(orig_chunks[0].seed_slice_edges.empty());
        CHECK(planner.get_stats().get_chunk_stats()[0].n_seed_slices == 1);
        const loki::plans::FFAPlan<float> plan(orig_chunks[0].cfg);
        const SizeType n_freq = plan.get_param_counts().back().back();
        REQUIRE(n_freq >= 3);
        const auto with_edges = [&](const std::string& filename,
                                    const std::vector<SizeType>& edges) {
            const auto path = outdir / filename;
            std::filesystem::copy_file(
                cache_file, path,
                std::filesystem::copy_options::overwrite_existing);
            const HighFive::File f(path.string(), HighFive::File::ReadWrite);
            auto chunk = f.getGroup("chunks").getGroup("chunk_0000");
            chunk.unlink("seed_slice_edges");
            chunk.createDataSet("seed_slice_edges", edges);
            return path;
        };
        const std::vector<SizeType> edges{0, n_freq / 3, n_freq};
        reloaded.load_cache(with_edges("cache_slices.h5", edges));
        CHECK(reloaded.get_chunk_cfgs()[0].seed_slice_edges == edges);
        CHECK(reloaded.get_stats().get_chunk_stats()[0].n_seed_slices == 2);
        CHECK_THROWS_AS(
            reloaded.load_cache(
                with_edges("cache_bad_slices.h5", {0, n_freq / 3, n_freq + 1})),
            std::invalid_argument);
    }
}

TEST_CASE("EPRegionPlanner pads five-parameter chunks by the orbit drift",
          "[ep_freq_sweep]") {
    // A circular search is bounded by its orbit limits, not by the box: the
    // velocity change over half the observation of an orbit with
    // P_orb >= p_orb_min, v_amp <= x_mass_const omega^(1/3).
    constexpr SizeType kNsamps = 1U << 16U;
    constexpr double kTsamp    = 64e-6;
    const double tobs          = static_cast<double>(kNsamps) * kTsamp;
    const std::vector<ParamLimit> limits{
        ParamLimit{.min = -0.2, .max = 0.2},
        ParamLimit{.min = -0.5, .max = 0.5},
        ParamLimit{.min = -1.0, .max = 1.0},
        ParamLimit{.min = -10.0, .max = 10.0},
        ParamLimit{.min = 140.0, .max = 145.0},
    };
    const auto make_cfg = [&](double p_orb_min) {
        return PulsarSearchConfig(kNsamps, kTsamp, /*nbins=*/32, /*eta=*/1.0,
                                  limits, /*ducy_max=*/0.3, /*wtsp=*/1.5,
                                  /*use_fourier=*/false, /*nthreads=*/1,
                                  /*max_process_memory_gb=*/4.0,
                                  /*region_growth_factor=*/2.0,
                                  /*nbins_max=*/1024,
                                  /*nbins_min_lossy_bf=*/64,
                                  /*bseg_brute=*/1024,
                                  /*nsegments=*/8, /*snr_min=*/5.0,
                                  /*max_passing_candidates=*/1U << 22U,
                                  /*prune_poly_order=*/2, p_orb_min,
                                  /*m_c_max=*/1.0, /*m_p_min=*/1.4);
    };
    const auto cfg     = make_cfg(10.0 * tobs);
    const double omega = 2.0 * std::numbers::pi / cfg.get_p_orb_min();
    const double v_amp = cfg.get_x_mass_const() * std::cbrt(omega);
    // omega * tobs / 4 < pi / 2 here, so the sine is not capped.
    const double drift =
        2.0 * v_amp * std::sin(omega * tobs / 4.0) / 299792458.0;
    const TempDir dir("loki-ep-plan-five-params");
    const auto cache_file = dir / "ep_plan_five_params.h5";
    EPRegionPlanner<float> planner(cfg, /*min_pd=*/0.1F, "taylor",
                                   /*ref_ducy=*/0.1F, cache_file);
    REQUIRE(planner.get_nchunks() > 0);
    for (const auto& chunk : planner.get_chunk_cfgs()) {
        CHECK(1.0 - (chunk.actual_f_start / chunk.nominal_f_start) ==
              Catch::Approx(drift));
        CHECK((chunk.actual_f_end / chunk.nominal_f_end) - 1.0 ==
              Catch::Approx(drift));
    }

    // The orbit limits are part of a five-parameter plan.
    {
        const HighFive::File f(cache_file.string(), HighFive::File::ReadWrite);
        f.getAttribute("p_orb_min").write(20.0 * tobs);
    }
    CHECK_THROWS_AS(planner.load_cache(cache_file), std::invalid_argument);

    // The default p_orb_min allows orbits faster than light.
    CHECK_THROWS_AS(EPRegionPlanner<float>(make_cfg(1e-5), /*min_pd=*/0.1F,
                                           "taylor", /*ref_ducy=*/0.1F),
                    std::runtime_error);
}

TEST_CASE("EPFreqSweep executes sweep and writes unified results file",
          "[ep_freq_sweep]") {
    const TempDir outdir("loki-ep-sweep-test");
    const auto* const file_prefix = "test_sweep";

    // One FFA region. The two-region split is checked on the planner above.
    constexpr double kFMin  = 140.0;
    constexpr double kFMax  = 142.0;
    const auto cfg          = make_test_cfg(4.0, kFMin, kFMax);
    const auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());

    // Run only 1 reference segment for fast test execution
    std::vector<SizeType> test_ref_segs{4U};

    EPFreqSweep sweep(cfg, /*show_progress=*/false, /*min_pd=*/0.1F, "taylor",
                      /*ref_ducy=*/0.1F, /*rfi_config=*/{},
                      /*plan_cache_file=*/std::nullopt,
                      /*n_runs=*/std::nullopt, test_ref_segs);

    sweep.execute(ts_e, ts_v, outdir.path(), file_prefix);

    const auto result_file =
        outdir / fmt::format("{}_ep_results.h5", file_prefix);
    REQUIRE(std::filesystem::exists(result_file));

    // Inspect unified HDF5 file
    const HighFive::File h5(result_file.string(), HighFive::File::ReadOnly);
    REQUIRE(h5.hasAttribute("ep_sweep_version"));
    REQUIRE(h5.hasAttribute("backend"));
    CHECK(h5.getAttribute("backend").read<std::string>() == "cpu");
    REQUIRE(h5.hasAttribute("nchunks"));
    REQUIRE(h5.hasAttribute("target_snr"));
    CHECK(h5.getAttribute("target_snr").read<double>() ==
          Catch::Approx(cfg.get_target_snr()));
    REQUIRE(h5.hasAttribute("total_runtime"));
    REQUIRE(h5.hasAttribute("total_pruning_gflops"));

    SizeType nchunks{};
    h5.getAttribute("nchunks").read(nchunks);
    REQUIRE(nchunks >= 1);

    REQUIRE(h5.exist("chunks"));
    const auto chunks_grp = h5.getGroup("chunks");

    std::set<SizeType> region_nbins;
    for (SizeType i = 0; i < nchunks; ++i) {
        const auto chunk_name = fmt::format("chunk_{:04d}", i);
        REQUIRE(chunks_grp.exist(chunk_name));
        const auto chunk_grp = chunks_grp.getGroup(chunk_name);

        CHECK(chunk_grp.hasAttribute("nominal_f_start"));
        CHECK(chunk_grp.hasAttribute("nominal_f_end"));
        CHECK(chunk_grp.hasAttribute("max_sugg"));
        CHECK(chunk_grp.hasAttribute("pd"));
        CHECK(chunk_grp.hasAttribute("pd_se"));
        CHECK(chunk_grp.getAttribute("pd").read<double>() > 0.0);
        CHECK(chunk_grp.exist("threshold_scheme"));
        CHECK(chunk_grp.exist("branching_pattern"));
        CHECK(chunk_grp.exist("runs"));

        SizeType nbins{};
        chunk_grp.getAttribute("nbins").read(nbins);
        region_nbins.insert(nbins);
    }
    CHECK(region_nbins.size() == 1);

    // A leaf of the raw file is found again by its identity (run << 32 |
    // leaf), with its (value, error) pairs.
    const auto summary = loki::io::read_candidate_file_summary(result_file, 1);
    CHECK(summary.reference_time == Catch::Approx(summary.tobs / 2.0));
    if (!summary.top.empty()) {
        const auto& best = summary.top.front();
        REQUIRE(best.leaf.size() == (summary.param_names.size() + 2) * 2);
        const auto again = loki::io::read_candidate_by_id(result_file, best.id);
        CHECK(again.leaf == best.leaf);
        CHECK(again.params == best.params);
        CHECK(again.snr == best.snr);
    }
    CHECK_THROWS_AS(loki::io::read_candidate_by_id(result_file, ~0ULL),
                    std::invalid_argument);

    // Verify temporary per-chunk directory was cleaned up
    const auto tmp_dir = outdir / fmt::format(".tmp_{}_ep_chunks", file_prefix);
    CHECK(!std::filesystem::exists(tmp_dir));
}

// ---------------------------------------------------------------------------
// CUDA backend
// ---------------------------------------------------------------------------

namespace {

bool cuda_available() { return loki::is_available(Backend::kCUDA); }

/// Names of the groups and datasets below @p grp, recursively, as paths.
void collect_names(const HighFive::Group& grp,
                   const std::string& prefix,
                   std::set<std::string>& out) {
    for (const auto& name : grp.listObjectNames()) {
        const auto path = prefix + "/" + name;
        out.insert(path);
        if (grp.getObjectType(name) == HighFive::ObjectType::Group) {
            collect_names(grp.getGroup(name), path, out);
        }
    }
}

} // namespace

TEST_CASE("EPFreqSweep CUDA executes a sweep and writes the unified file",
          "[ep_freq_sweep][cuda]") {
    if (!cuda_available()) {
        SKIP("needs a CUDA build");
    }
    const TempDir outdir("loki-ep-sweep-cuda-test");
    const auto cache_file    = outdir / "plan_cuda.h5";
    const auto* const prefix = "cuda_sweep";

    const auto cfg          = make_test_cfg(4.0, 140.0, 142.0);
    const auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    const std::vector<SizeType> ref_segs{4U};

    EPFreqSweep sweep(cfg, false, 0.1F, "taylor", 0.1F, {}, cache_file,
                      std::nullopt, ref_segs, Exec::cuda(0));
    sweep.execute(ts_e, ts_v, outdir.path(), prefix);

    const auto result_file = outdir / fmt::format("{}_ep_results.h5", prefix);
    REQUIRE(std::filesystem::exists(result_file));
    {
        const HighFive::File h5(result_file.string(), HighFive::File::ReadOnly);
        REQUIRE(h5.hasAttribute("ep_sweep_version"));
        REQUIRE(h5.hasAttribute("backend"));
        CHECK(h5.getAttribute("backend").read<std::string>() == "cuda");
        REQUIRE(h5.hasAttribute("total_pruning_gflops"));
        SizeType nchunks{};
        h5.getAttribute("nchunks").read(nchunks);
        REQUIRE(nchunks >= 1);
        const auto chunks_grp = h5.getGroup("chunks");
        for (SizeType i = 0; i < nchunks; ++i) {
            const auto grp =
                chunks_grp.getGroup(fmt::format("chunk_{:04d}", i));
            CHECK(grp.exist("runs"));
            CHECK(grp.exist("threshold_scheme"));
            CHECK(grp.exist("branching_pattern"));
        }
    }
    CHECK(!std::filesystem::exists(outdir /
                                   fmt::format(".tmp_{}_ep_chunks", prefix)));

    SECTION("the plan cache loads on CUDA and on the CPU") {
        REQUIRE(std::filesystem::exists(cache_file));
        // Same backend: the plan is reused, so the sweep runs without a
        // threshold simulation.
        EPFreqSweep again(cfg, false, 0.1F, "taylor", 0.1F, {}, cache_file,
                          std::nullopt, ref_segs, Exec::cuda(0));
        again.execute(ts_e, ts_v, outdir.path(), "cuda_sweep_again");
        CHECK(
            std::filesystem::exists(outdir / "cuda_sweep_again_ep_results.h5"));

        // The other backend: the CUDA plan has one worker, which this CPU
        // sweep also uses, and its peak is rechecked on the CPU.
        CHECK_NOTHROW(EPFreqSweep(cfg, false, 0.1F, "taylor", 0.1F, {},
                                  cache_file, std::nullopt, ref_segs));
    }
}

TEST_CASE("EPFreqSweep CUDA rejects the impulsive veto",
          "[ep_freq_sweep][cuda]") {
    if (!cuda_available()) {
        SKIP("needs a CUDA build");
    }
    const auto cfg = make_test_cfg(4.0, 140.0, 142.0);
    loki::algorithms::PruneRFIConfig rfi;
    rfi.impulsive_veto = true;
    CHECK_THROWS_AS(EPFreqSweep(cfg, false, 0.1F, "taylor", 0.1F, rfi,
                                std::nullopt, std::nullopt, std::nullopt,
                                Exec::cuda(0)),
                    std::invalid_argument);
}

TEST_CASE("EPFreqSweep CUDA runs both bin groups within the device budget",
          "[ep_freq_sweep][cuda]") {
    if (!cuda_available()) {
        SKIP("needs a CUDA build");
    }
    const TempDir outdir("loki-ep-sweep-cuda-groups");
    const auto cache_file = outdir / "plan.h5";

    // 70-145 Hz: 32 and 64 bins, so two chunk groups. The plan is cached so
    // the sweep below does not simulate the thresholds again.
    const auto cfg = make_test_cfg(4.0, 70.0, 145.0);
    const EPRegionPlanner<float> planner(cfg, 0.1F, "taylor", 0.1F, cache_file,
                                         {}, std::nullopt, Exec::cuda(0));
    std::set<SizeType> region_nbins;
    for (const auto& chunk : planner.get_chunk_cfgs()) {
        region_nbins.insert(chunk.cfg.get_nbins());
        CHECK(chunk.chunk_memory_gb <= cfg.get_max_process_memory_gb());
        CHECK(chunk.ffa_transient_bytes > 0);
        CHECK(!chunk.threshold_scheme.empty());
    }
    CHECK(region_nbins == std::set<SizeType>{32U, 64U});
    const auto& stats = planner.get_stats();
    // The modelled device peak, which the sweep's tripwires enforce again
    // as it allocates, stays inside the device budget.
    CHECK(stats.get_max_memory_gb() <= stats.get_memory_limit_gb());
    CHECK(stats.get_memory_limit_gb() <= cfg.get_max_process_memory_gb());
    {
        const HighFive::File cache(cache_file.string(),
                                   HighFive::File::ReadOnly);
        std::string arch;
        std::string kind;
        cache.getAttribute("device_arch").read(arch);
        cache.getAttribute("ep_memory_model_kind").read(kind);
        CHECK(arch.starts_with("sm_"));
        CHECK(kind == "cuda");
    }

    const auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    const std::vector<SizeType> ref_segs{4U};
    EPFreqSweep sweep(cfg, false, 0.1F, "taylor", 0.1F, {}, cache_file,
                      std::nullopt, ref_segs, Exec::cuda(0));
    sweep.execute(ts_e, ts_v, outdir.path(), "groups");

    const HighFive::File h5((outdir / "groups_ep_results.h5").string(),
                            HighFive::File::ReadOnly);
    SizeType nchunks{};
    h5.getAttribute("nchunks").read(nchunks);
    std::set<SizeType> written;
    const auto chunks_grp = h5.getGroup("chunks");
    for (SizeType i = 0; i < nchunks; ++i) {
        const auto grp = chunks_grp.getGroup(fmt::format("chunk_{:04d}", i));
        SizeType nbins{};
        grp.getAttribute("nbins").read(nbins);
        written.insert(nbins);
        CHECK(grp.exist("runs"));
    }
    CHECK(written == std::set<SizeType>{32U, 64U});
}

TEST_CASE("EPFreqSweep CUDA matches the CPU sweep on the same plan",
          "[ep_freq_sweep][cuda]") {
    if (!cuda_available()) {
        SKIP("needs a CUDA build");
    }
    const TempDir outdir("loki-ep-sweep-parity-test");

    const auto cfg    = make_test_cfg(4.0, 140.0, 142.0, /*n_threads=*/1);
    auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    // A strong pulse train, so that the pruning has survivors to compare.
    constexpr double kFSignal = 141.0;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        const double phase =
            std::fmod(static_cast<double>(i) * cfg.get_tsamp() * kFSignal, 1.0);
        if (phase < 0.05) {
            ts_e[i] += 4.0F;
        }
    }
    const std::vector<SizeType> ref_segs{4U};

    // The CPU plan, with one worker, is loaded as it is by the GPU sweep: a
    // plan from the other backend, rechecked with the GPU policy. Both
    // backends then prune the same chunks and thresholds.
    const auto cache_file = outdir / "plan.h5";
    {
        EPFreqSweep cpu(cfg, false, 0.1F, "taylor", 0.1F, {}, cache_file,
                        std::nullopt, ref_segs);
        cpu.execute(ts_e, ts_v, outdir.path(), "cpu");
    }
    {
        EPFreqSweep gpu(cfg, false, 0.1F, "taylor", 0.1F, {}, cache_file,
                        std::nullopt, ref_segs, Exec::cuda(0));
        gpu.execute(ts_e, ts_v, outdir.path(), "gpu");
    }

    const HighFive::File cpu_h5((outdir / "cpu_ep_results.h5").string(),
                                HighFive::File::ReadOnly);
    const HighFive::File gpu_h5((outdir / "gpu_ep_results.h5").string(),
                                HighFive::File::ReadOnly);
    std::set<std::string> cpu_names;
    std::set<std::string> gpu_names;
    collect_names(cpu_h5.getGroup("/"), "", cpu_names);
    collect_names(gpu_h5.getGroup("/"), "", gpu_names);
    // Same layout: every group and dataset, in every chunk and run. The CUDA
    // pruning kernels do not time their stages, so a run has no timer_stats
    // dataset there (a diagnostic only).
    std::erase_if(cpu_names, [](const std::string& n) {
        return n.ends_with("/timer_stats");
    });
    CHECK(cpu_names == gpu_names);

    SizeType cpu_nchunks{};
    SizeType gpu_nchunks{};
    cpu_h5.getAttribute("nchunks").read(cpu_nchunks);
    gpu_h5.getAttribute("nchunks").read(gpu_nchunks);
    CHECK(cpu_nchunks == gpu_nchunks);

    // The survivors agree: the GPU brute fold accumulates with atomics, so
    // the scores are compared to a tolerance, not bit for bit.
    const auto run_path = std::string("/chunks/chunk_0000/runs/004_00");
    const auto cpu_scores =
        cpu_h5.getDataSet(run_path + "/scores").read<std::vector<float>>();
    const auto gpu_scores =
        gpu_h5.getDataSet(run_path + "/scores").read<std::vector<float>>();
    REQUIRE(!cpu_scores.empty());
    REQUIRE(!gpu_scores.empty());
    const auto cpu_max = *std::ranges::max_element(cpu_scores);
    const auto gpu_max = *std::ranges::max_element(gpu_scores);
    CHECK(gpu_max == Catch::Approx(cpu_max).epsilon(0.05));
    CHECK(cpu_max > 8.0F);
}

TEST_CASE("EPFreqSweep with the Kadane score runs on the plan of the boxcars",
          "[ep_freq_sweep][kadane]") {
    const TempDir outdir("loki-ep-sweep-kadane-test");
    const auto make = [](bool kadane) {
        return make_test_cfg(4.0, 140.0, 142.0, /*n_threads=*/1,
                             /*use_fourier=*/true, kadane);
    };
    // Clang 17 cannot capture a structured binding with OpenMP on.
    auto series      = make_noise_series(make(true).get_nsamps());
    auto& ts_e       = series.first;
    const auto& ts_v = series.second;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        if (std::fmod(static_cast<double>(i) * 64e-6 * 141.0, 1.0) < 0.05) {
            ts_e[i] += 0.4F;
        }
    }
    // The scores of the final leaves: reported, and of the last pruning level.
    const auto search = [&](bool kadane, const std::string& name, Exec exec) {
        // The first search writes the plan, the others load it.
        EPFreqSweep sweep(make(kadane), false, 0.1F, "taylor", 0.1F, {},
                          outdir / "plan.h5", std::nullopt,
                          std::vector<SizeType>{4U}, exec);
        sweep.execute(ts_e, ts_v, outdir.path(), name);
        const HighFive::File h5((outdir / (name + "_ep_results.h5")).string(),
                                HighFive::File::ReadOnly);
        const auto run = h5.getGroup("/chunks/chunk_0000/runs/004_00");
        auto scores    = run.getDataSet("scores").read<std::vector<float>>();
        auto pruned    = run.getDataSet("scores_ep").read<std::vector<float>>();
        REQUIRE(!scores.empty());
        return std::pair{std::move(scores), std::move(pruned)};
    };
    const auto [boxcar, boxcar_ep] = search(false, "boxcar", Exec::cpu());
    const auto [cpu, cpu_ep]       = search(true, "cpu", Exec::cpu());
    // The final S/N is the boxcar's either way; the pruning score is not.
    CHECK(std::ranges::max(boxcar) > 8.0F);
    CHECK(std::ranges::max(cpu) == std::ranges::max(boxcar));
    CHECK(cpu_ep != boxcar_ep);
    if (cuda_available()) {
        const auto [gpu, gpu_ep] = search(true, "gpu", Exec::cuda(0));
        CHECK(std::ranges::max(gpu) ==
              Catch::Approx(std::ranges::max(cpu)).epsilon(1e-4));
        CHECK(std::ranges::max(gpu_ep) ==
              Catch::Approx(std::ranges::max(cpu_ep)).epsilon(1e-4));
    }
}

TEST_CASE("EPFreqSweep CUDA sweeps with Fourier folds",
          "[ep_freq_sweep][cuda]") {
    if (!cuda_available()) {
        SKIP("needs a CUDA build");
    }
    const TempDir outdir("loki-ep-sweep-cuda-fourier");

    const auto cfg          = make_test_cfg(4.0, 140.0, 142.0, /*n_threads=*/0,
                                            /*use_fourier=*/true);
    const auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    // The tripwires of the engine (workspace and shared buffers against the
    // model) throw on a drift, so a clean sweep checks the Fourier model.
    EPFreqSweep sweep(cfg, false, 0.1F, "taylor", 0.1F, {}, std::nullopt,
                      std::nullopt, std::vector<SizeType>{4U}, Exec::cuda(0));
    CHECK_NOTHROW(sweep.execute(ts_e, ts_v, outdir.path(), "fourier"));
    CHECK(std::filesystem::exists(outdir / "fourier_ep_results.h5"));
}

namespace {

/// A run's final leaves as sorted rows of (score, parameters), order-free.
std::vector<std::vector<double>> sorted_leaves(const HighFive::File& h5,
                                               const std::string& run) {
    const auto scores =
        h5.getDataSet(run + "/scores").read<std::vector<float>>();
    const auto params =
        h5.getDataSet(run + "/param_sets")
            .read<std::vector<std::vector<std::vector<double>>>>();
    REQUIRE(params.size() == scores.size());
    std::vector<std::vector<double>> rows;
    for (SizeType i = 0; i < scores.size(); ++i) {
        std::vector<double> row{static_cast<double>(scores[i])};
        for (const auto& p : params[i]) {
            row.insert(row.end(), p.begin(), p.end());
        }
        rows.push_back(std::move(row));
    }
    std::ranges::sort(rows);
    return rows;
}

} // namespace

TEST_CASE("EPFreqSweep prunes a planned chunk in seed slices exactly",
          "[ep_freq_sweep]") {
    // A plan whose chunk carries seed slices (as the planner sets them under
    // a tight limit): the CPU sweep must give the final leaves of the same
    // chunk pruned with every seed at once. In the Taylor basis the floor
    // around the bright pulsar would stop at the edge of a slice.
    const TempDir outdir("loki-ep-sweep-slices");
    const auto cfg    = make_test_cfg(4.0, 140.0, 142.0, /*n_threads=*/2);
    auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    constexpr double kFSignal = 141.0;
    for (SizeType i = 0; i < ts_e.size(); ++i) {
        const double phase =
            std::fmod(static_cast<double>(i) * cfg.get_tsamp() * kFSignal, 1.0);
        if (phase < 0.05) {
            ts_e[i] += 4.0F;
        }
    }
    const std::vector<SizeType> ref_segs{2U, 4U};
    const auto whole_cache  = outdir / "whole.h5";
    const auto sliced_cache = outdir / "sliced.h5";
    {
        EPFreqSweep whole(cfg, false, 0.1F, "chebyshev", 0.1F, {}, whole_cache,
                          std::nullopt, ref_segs);
        whole.execute(ts_e, ts_v, outdir.path(), "whole");
    }
    std::filesystem::copy_file(whole_cache, sliced_cache);
    {
        const HighFive::File f(sliced_cache.string(),
                               HighFive::File::ReadWrite);
        REQUIRE(f.getAttribute("nchunks").read<SizeType>() == 1);
        auto chunk = f.getGroup("chunks").getGroup("chunk_0000");
        // The chunk's frequency cells, as the plan cache loader sees them.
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
        EPFreqSweep sliced(cfg, false, 0.1F, "chebyshev", 0.1F, {},
                           sliced_cache, std::nullopt, ref_segs);
        sliced.execute(ts_e, ts_v, outdir.path(), "sliced");
    }
    const HighFive::File whole_h5((outdir / "whole_ep_results.h5").string(),
                                  HighFive::File::ReadOnly);
    const HighFive::File sliced_h5((outdir / "sliced_ep_results.h5").string(),
                                   HighFive::File::ReadOnly);
    const auto runs = whole_h5.getGroup("/chunks/chunk_0000/runs");
    REQUIRE(runs.listObjectNames().size() == ref_segs.size());
    for (const auto& name : runs.listObjectNames()) {
        CAPTURE(name);
        const auto path     = "/chunks/chunk_0000/runs/" + name;
        const auto expected = sorted_leaves(whole_h5, path);
        REQUIRE(!expected.empty());
        CHECK(sorted_leaves(sliced_h5, path) == expected);
    }
}

TEST_CASE("EPFreqSweep handles non-power-of-two nsamps without empty segments",
          "[ep_freq_sweep]") {
    const TempDir outdir("loki-ep-non-pow2");

    const std::vector<ParamLimit> limits{
        {.min = -10.0, .max = 10.0},
        {.min = 140.0, .max = 142.0},
    };
    const PulsarSearchConfig cfg(
        /*nsamps=*/40000, /*tsamp=*/64e-6, /*nbins=*/32, /*eta=*/1.0, limits,
        /*ducy_max=*/0.3, /*wtsp=*/1.5, /*use_fourier=*/false, /*nthreads=*/1,
        /*max_process_memory_gb=*/4.0, /*region_growth_factor=*/2.0,
        /*nbins_max=*/1024,
        /*nbins_min_lossy_bf=*/64, /*bseg_brute=*/1024, /*nsegments=*/8,
        /*snr_min=*/5.0, /*max_passing_candidates=*/1U << 22U,
        /*prune_poly_order=*/2);

    // 40000 samples are 32 brute segments of 1250, so all 8 EP segments of
    // 5000 samples hold data. A reference segment past them is rejected.
    REQUIRE(cfg.get_bseg_ffa() == 5000U);
    CHECK_THROWS_AS(EPFreqSweep(cfg, false, 0.1F, "taylor", 0.1F, {},
                                std::nullopt, std::nullopt,
                                std::vector<SizeType>{8U}),
                    std::invalid_argument);

    const auto [ts_e, ts_v] = make_noise_series(cfg.get_nsamps());
    EPFreqSweep sweep(cfg, false, 0.1F, "taylor", 0.1F, {}, std::nullopt,
                      /*n_runs=*/2U);
    CHECK_NOTHROW(sweep.execute(ts_e, ts_v, outdir.path(), "np2"));
    CHECK(std::filesystem::exists(outdir / "np2_ep_results.h5"));
}

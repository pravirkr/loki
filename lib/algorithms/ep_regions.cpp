#include "loki/algorithms/ep_regions.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <H5Fpublic.h>
#include <fmt/format.h>
#include <highfive/H5File.hpp>
#include <spdlog/spdlog.h>

#include "loki/algorithms/regions.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/coord.hpp"
#include "loki/common/interrupt.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/detection/thresholds.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ep_chunking.hpp"
#include "lib/algorithms/ep_memory.hpp"
#include "lib/algorithms/ep_memory_cuda.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/algorithms/prune_engine.hpp"
#include "lib/common/dispatch.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/canonical_widths.hpp"
#include "lib/detection/double_boxcar.hpp"
#include "lib/detection/glrt_ref.hpp"
#include "lib/detection/scheme.hpp"
#include "lib/detection/thresholds_engine.hpp"
#include "lib/search/ep_support.hpp"
#include "lib/search/prune_mask.hpp"
#include "lib/search/slice_scratch.hpp"

namespace loki::algorithms {

namespace {

/// The sweep peak as a float that is never below it (EPRegionStats keeps a
/// float; a chunk's double memory must not exceed it by a rounding).
[[nodiscard]] float peak_gb_float(double gb) noexcept {
    auto f = static_cast<float>(gb);
    if (static_cast<double>(f) < gb) {
        f = std::nextafter(f, std::numeric_limits<float>::max());
    }
    return f;
}

/// The loki release and a revision, compared whole: a plan of any other build
/// is replanned. Raise the revision with every change between releases to the
/// file, the thresholds, the forecast or the memory model.
constexpr std::string_view kCacheVersion = LOKI_PRODUCER_VERSION "-r1";

/// Threshold design of the planner: DynamicThresholdScheme's descent
/// (docs/dts.md) at the true nbins of every region. The seed is fixed: the
/// scheme sets the chunking, so plans of one configuration must not change
/// from run to run.
constexpr uint64_t kDtsSeed = 0x10C1;
// Constant attributes of the plan file, which existing caches are matched on.
constexpr std::string_view kDtsMode = "descent";
constexpr SizeType kDtsBatchSize    = 256;
// A schedule whose measured Pd is below this fraction of min_pd is warned
// about.
constexpr float kDtsPdTolerance = 0.9F;
// Largest Pd the threshold design can aim at.
constexpr float kDtsMaxTarget = 0.999F;
// Weight of the survivors of the last stage in the cost: they go on to the
// next processing step.
constexpr float kDtsWTerminal = 1.0F;
// The regions are designed in order, and every design but the first starts
// from the previous region's schedule in signal z-scores (it carries over to
// another branching pattern and bin count) and runs these two passes only:
// {noise trials, margin, step, largest block, smallest block}. Along the
// regions of real plans this costs 1-2 % less than the default solve from its
// own start and takes 0.10-0.17 s up to 128 bins (docs/performance.md).
constexpr std::array<detection::DescentPass, 2> kDtsWarmPasses = {
    {{SizeType{1} << 13U, 0.3F, 0.1F, 32, 1},
     {SizeType{1} << 13U, 0.2F, 0.05F, 8, 1}}};
// Memory of a design: its samples (signal samples of the pin and the report,
// the final noise evaluation) may use this fraction of the memory limit, at
// most kDtsSampleMemoryMaxGB, and are never smaller than the minima. The
// descent's own samples are smaller than these. The design is run once per
// plan (the plan cache keeps it).
constexpr double kDtsSampleMemoryFraction = 0.25;
constexpr double kDtsSampleMemoryMaxGB    = 4.0;
constexpr SizeType kDtsBankMin            = SizeType{1} << 13U;
constexpr SizeType kDtsNoiseMin           = SizeType{1} << 11U;
// Threads of the descent's host passes: more do not help (only the block
// deltas run in parallel) and the result does not depend on the count.
constexpr int kDtsMaxThreads = 4;
// Bumped when old plans must be invalidated.
constexpr std::string_view kDtsAlgorithm = "descent-chained-v2";
constexpr auto kDtsPdPolicy              = detection::PdPolicy::kPin;

double calculate_max_drift(const search::PulsarSearchConfig& cfg) {
    if (cfg.get_nparams() <= 1) {
        return 0.0;
    }
    const auto param_limits = cfg.get_param_limits();
    const SizeType bseg_ffa = cfg.get_bseg_ffa();
    const SizeType n_segs_active =
        bseg_ffa > 0 ? (cfg.get_nsamps() + bseg_ffa - 1) / bseg_ffa : 0;
    const auto t_half =
        std::max(cfg.get_tobs(),
                 static_cast<double>(n_segs_active) * cfg.get_tseg_ffa()) /
        2.0;
    if (cfg.get_nparams() == 2) {
        const auto max_accel = std::max(std::abs(param_limits[0].min),
                                        std::abs(param_limits[0].max));
        const auto drift     = max_accel * t_half;
        return drift / utils::kCval;
    }
    if (cfg.get_nparams() == 3) {
        const auto max_jerk  = std::max(std::abs(param_limits[0].min),
                                        std::abs(param_limits[0].max));
        const auto max_accel = std::max(std::abs(param_limits[1].min),
                                        std::abs(param_limits[1].max));
        const auto drift =
            (max_accel * t_half) + (max_jerk * t_half * t_half / 2.0);
        return drift / utils::kCval;
    }
    if (cfg.get_nparams() == 4) {
        const auto max_snap  = std::max(std::abs(param_limits[0].min),
                                        std::abs(param_limits[0].max));
        const auto max_jerk  = std::max(std::abs(param_limits[1].min),
                                        std::abs(param_limits[1].max));
        const auto max_accel = std::max(std::abs(param_limits[2].min),
                                        std::abs(param_limits[2].max));
        const auto drift     = (max_accel * t_half) +
                               (max_jerk * t_half * t_half / 2.0) +
                               (max_snap * t_half * t_half * t_half / 6.0);
        return drift / utils::kCval;
    }
    if (cfg.get_nparams() == 5) {
        // Circular search: the box only spans the grid, the orbit limits
        // bound the signal. v(t) = v_amp sin(omega t + phi) with
        // v_amp <= x_mass_const omega^(1/3) (the pruner's mass limit), so
        // |v(t_half) - v(0)| <= 2 v_amp |sin(omega t_half / 2)|, largest at
        // omega_max = 2 pi / p_orb_min.
        const auto omega_max = 2.0 * std::numbers::pi / cfg.get_p_orb_min();
        const auto v_amp     = cfg.get_x_mass_const() * std::cbrt(omega_max);
        const auto phase =
            std::min(omega_max * t_half / 2.0, std::numbers::pi / 2.0);
        return 2.0 * v_amp * std::sin(phase) / utils::kCval;
    }
    throw std::runtime_error(
        "Unsupported number of parameters for drift calculation");
}

int resolve_n_workers(int nthreads, std::optional<SizeType> n_workers) {
    const int max_workers = std::max(1, nthreads);
    if (!n_workers) {
        return max_workers;
    }
    return static_cast<int>(std::clamp<SizeType>(
        *n_workers, 1, static_cast<SizeType>(max_workers)));
}

/// The memory policy of @p exec (docs/memory.md): host memory with
/// n_workers pruning threads on the CPU, device memory with one serial worker
/// on the GPU.
detail::EPMemoryContext
make_memory_context(const search::PulsarSearchConfig& cfg,
                    const PruneRFIConfig& rfi_config,
                    std::optional<SizeType> n_workers,
                    const Exec& exec) {
    search::detail::check_ep_supported(cfg, "EPRegionPlanner");
    detail::EPMemoryContext ctx{
        .nparams     = cfg.get_nparams(),
        .nsamps      = cfg.get_nsamps(),
        .n_workers   = resolve_n_workers(cfg.get_nthreads(), n_workers),
        .harvest     = detail::EPHarvestBound::from(rfi_config),
        .rfi_active  = rfi_config.is_active(),
        .wlse_active = detection::is_wlse_score_mode(cfg.get_score_mode()),
    };
    if (exec.backend == Backend::kCPU) {
        return ctx;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        if (rfi_config.impulsive_veto) {
            loki::detail::throw_unimplemented(
                "EPRegionPlanner (rfi_config.impulsive_veto)", exec.backend);
        }
        ctx.n_workers         = 1;
        ctx.batch_size        = detail::kEPBatchSizeCuda;
        ctx.kind              = detail::EPMemoryKind::kCuda;
        ctx.device            = exec.device;
        ctx.cub_scratch_bytes = &detail::ep_cuda_cub_scratch_bytes;
        ctx.share_ffa_fold    = true;
        return ctx;
    }
#endif
    loki::detail::throw_unavailable("EPRegionPlanner", exec.backend);
}

/// Memory the plan is fitted to. The CPU uses max_process_memory_gb. A GPU
/// sweep follows the FFA GPU sweep: the smaller of that and the free device
/// memory less detail::kDeviceReserveGB, and host memory is never checked.
double resolve_memory_limit_gb(const search::PulsarSearchConfig& cfg,
                               const Exec& exec) {
    const double user_limit = cfg.get_max_process_memory_gb();
    if (exec.backend == Backend::kCPU) {
        return user_limit;
    }
#ifdef LOKI_ENABLE_GPU
    if (exec.backend == loki::detail::kGPUBackend) {
        const double free_gb   = detail::ep_cuda_free_memory_gb(exec.device);
        const double usable_gb = free_gb - detail::kDeviceReserveGB;
        spdlog::info("EPRegionPlanner: GPU {} has {:.2f} GB free, {:.2f} GB "
                     "usable for the sweep (user limit {:.2f} GB)",
                     exec.device, free_gb, usable_gb, user_limit);
        if (usable_gb < 1.0) {
            throw std::runtime_error(fmt::format(
                "EPRegionPlanner: insufficient GPU memory: {:.2f} GB free, "
                "need at least {:.2f} GB",
                free_gb, 1.0 + detail::kDeviceReserveGB));
        }
        return std::min(user_limit, usable_gb);
    }
#endif
    loki::detail::throw_unavailable("EPRegionPlanner", exec.backend);
}

} // namespace

SizeType
ep_sweep_n_workers(int nthreads,
                   std::optional<SizeType> n_runs,
                   const std::optional<std::vector<SizeType>>& ref_segs) {
    return detail::compute_ep_n_workers(nthreads, n_runs, ref_segs);
}

EPCudaHostMemory ep_cuda_host_memory(SizeType nparams) {
    // A leaf row is (nparams + 2) pairs of doubles; scores, scores_ep and
    // the width are 4 bytes each.
    return {.leaf_bytes     = ((nparams + 2) * 2 * sizeof(double)) +
                              (2 * sizeof(float)) + sizeof(std::uint32_t),
            .spill_leaves   = search::detail::slice_spill_rows(),
            .runs_in_flight = 3};
}

template <SupportedFoldType FoldType> class EPRegionPlanner<FoldType>::Impl {
public:
    Impl(search::PulsarSearchConfig cfg,
         float min_pd,
         std::string_view poly_basis,
         float ref_ducy,
         const std::optional<std::filesystem::path>& plan_cache_file,
         const PruneRFIConfig& rfi_config,
         std::optional<SizeType> n_workers,
         std::optional<SizeType> n_runs,
         const std::optional<std::vector<SizeType>>& ref_segs,
         const Exec& exec)
        : m_base_cfg(cfg.has_explicit_nsegments()
                         ? std::move(cfg)
                         : cfg.with_ep_default_nsegments()),
          m_min_pd(min_pd),
          m_poly_basis(poly_basis),
          m_ref_ducy(ref_ducy),
          m_exec(exec),
          m_n_runs(n_runs),
          m_ref_segs(ref_segs),
          m_memory(
              make_memory_context(m_base_cfg, rfi_config, n_workers, exec)),
          m_memory_limit_gb(resolve_memory_limit_gb(m_base_cfg, exec)) {
        if (!utils::is_finite(m_min_pd) || m_min_pd <= 0.0F ||
            m_min_pd > 1.0F) {
            throw std::invalid_argument(
                "EPRegionPlanner: min_pd must be in (0, 1]");
        }
        if (m_min_pd >= 1.0F) {
            spdlog::warn("EPRegionPlanner: min_pd=1 cannot be met; the "
                         "thresholds are designed for Pd={:.4g} (min_pd is "
                         "kept as configured).",
                         kDtsMaxTarget);
        }
        // Checked here, before any engine is built.
        if (!utils::is_finite(m_ref_ducy) || m_ref_ducy <= 0.0F ||
            m_ref_ducy >= 1.0F) {
            throw std::invalid_argument(
                "EPRegionPlanner: ref_ducy must be in (0, 1)");
        }
        // Every coarse region uses the same FFA segmentation for this cfg.
        const plans::FFAPlan<FoldType> initial_plan(m_base_cfg);
        if (!m_n_runs && !m_ref_segs) {
            m_n_runs = initial_plan.get_nsegments_ref_pool();
        }
        (void)utils::determine_ref_segs(initial_plan.get_nsegments_ref_pool(
                                            m_n_runs, m_ref_segs.has_value()),
                                        m_n_runs, m_ref_segs);
        if (plan_cache_file && std::filesystem::exists(*plan_cache_file)) {
            load_cache(*plan_cache_file);
        } else {
            plan_regions();
            if (plan_cache_file) {
                save_cache(*plan_cache_file, /*replace=*/false);
            }
        }
    }

    [[nodiscard]] const std::vector<EPChunkConfig>&
    get_chunk_cfgs() const noexcept {
        return m_chunk_cfgs;
    }
    [[nodiscard]] SizeType get_nchunks() const noexcept {
        return m_chunk_cfgs.size();
    }
    [[nodiscard]] const EPRegionStats& get_stats() const noexcept {
        return m_stats;
    }

    void save_cache(const std::filesystem::path& filepath, bool replace) const {
        if (filepath.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(filepath.parent_path(), ec);
        }
        check_ep_plan_cache_owner(filepath, m_base_cfg, m_exec, replace);
        // Unique, so that jobs which share a cache do not write one file.
        const auto partial = std::filesystem::path(filepath) +=
            fmt::format(".{:08x}.partial", std::random_device{}());
        try {
            write_cache(partial);
            std::filesystem::rename(partial, filepath);
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove(partial, ec);
            throw;
        }
        spdlog::info("EPRegionPlanner: saved {} chunks to plan cache '{}'",
                     m_chunk_cfgs.size(), filepath.string());
    }

    void write_cache(const std::filesystem::path& filepath) const {
        HighFive::File file(filepath.string(), HighFive::File::Overwrite);

        // Header attributes for configuration validation
        file.createAttribute("ep_plan_cache_version",
                             std::string(kCacheVersion));
        file.createAttribute("ep_backend",
                             std::string(to_string(m_exec.backend)));
        file.createAttribute(
            "ep_memory_model_kind",
            std::string(m_memory.kind == detail::EPMemoryKind::kCuda ? "cuda"
                                                                     : "cpu"));
        // Recorded so a plan can be traced to the GPU it was measured on.
        // Loading does not compare it: the model does not depend on it.
        std::string device_arch = "host";
#ifdef LOKI_ENABLE_GPU
        if (m_exec.backend == loki::detail::kGPUBackend) {
            device_arch = detail::ep_cuda_device_arch(m_exec.device);
        }
#endif
        file.createAttribute("device_arch", device_arch);
        file.createAttribute("dts_batch_size", kDtsBatchSize);
        file.createAttribute("dts_algorithm", std::string(kDtsAlgorithm));
        file.createAttribute("dts_pd_policy",
                             detection::pd_policy_to_string(kDtsPdPolicy));
        file.createAttribute("dts_w_terminal", kDtsWTerminal);
        file.createAttribute("dts_mode", std::string(kDtsMode));
        file.createAttribute("score_mode", std::string(detection::to_string(
                                               m_base_cfg.get_score_mode())));
        if (m_base_cfg.get_score_mode() ==
            detection::ScoreMode::kDoubleBoxcarGlrt) {
            const auto base_widths = detection::generate_box_width_trials(
                m_base_cfg.get_nbins(), m_base_cfg.get_ducy_max(),
                m_base_cfg.get_wtsp());
            const float base_c2 = detection::detail::lookup_double_c2(
                m_base_cfg.get_nbins(), base_widths, /*multi_stage=*/true);
            file.createAttribute("double_c2", base_c2);
        } else if (detection::is_wlse_score_mode(m_base_cfg.get_score_mode())) {
            file.createAttribute("wlse_tau_scale",
                                 m_base_cfg.get_wlse_tau_scale());
            file.createAttribute("nsegments", m_base_cfg.get_nsegments());
            file.createAttribute(
                "has_custom_wlse_priors",
                static_cast<uint8_t>(!m_base_cfg.get_wlse_priors().empty()));
        }
        // use_boxcar_kadane is not recorded: the thresholds are those of the
        // boxcars and the plan is the same with either pruning score.
        file.createAttribute("ring_margin_z", detail::kEPRingMarginZ);
        const plans::FFAPlan<FoldType> run_plan(m_base_cfg);
        file.createDataSet(
            "ref_segs",
            utils::determine_ref_segs(run_plan.get_nsegments_ref_pool(
                                          m_n_runs, m_ref_segs.has_value()),
                                      m_n_runs, m_ref_segs));
        file.createAttribute("nsamps", m_base_cfg.get_nsamps());
        file.createAttribute("tsamp", m_base_cfg.get_tsamp());
        file.createAttribute("f_min", m_base_cfg.get_f_min());
        file.createAttribute("f_max", m_base_cfg.get_f_max());
        file.createAttribute("nbins", m_base_cfg.get_nbins());
        file.createAttribute("eta", m_base_cfg.get_eta());
        if (!m_base_cfg.get_eta_schedule().empty()) {
            file.createAttribute("ffa_eta_schedule",
                                 m_base_cfg.get_eta_schedule());
        }
        file.createAttribute("nparams", m_base_cfg.get_nparams());
        file.createAttribute("ducy_max", m_base_cfg.get_ducy_max());
        file.createAttribute("wtsp", m_base_cfg.get_wtsp());
        file.createAttribute(
            "use_fourier", static_cast<uint8_t>(m_base_cfg.get_use_fourier()));
        file.createAttribute("max_process_memory_gb",
                             m_base_cfg.get_max_process_memory_gb());
        file.createAttribute("region_growth_factor",
                             m_base_cfg.get_region_growth_factor());
        file.createAttribute("nbins_max", m_base_cfg.get_nbins_max());
        file.createAttribute("nbins_min_lossy_bf",
                             m_base_cfg.get_nbins_min_lossy_bf());
        file.createAttribute("bseg_brute", m_base_cfg.get_bseg_brute());
        file.createAttribute("bseg_ffa", m_base_cfg.get_bseg_ffa());
        file.createAttribute("prune_poly_order",
                             m_base_cfg.get_prune_poly_order());
        // The circular orbit limits: five parameters plan and prune by them.
        // p_orb_max is not recorded: it only removes leaves, so a plan made
        // without it bounds a search with it.
        file.createAttribute("p_orb_min", m_base_cfg.get_p_orb_min());
        file.createAttribute("m_c_max", m_base_cfg.get_m_c_max());
        file.createAttribute("m_p_min", m_base_cfg.get_m_p_min());
        file.createAttribute("propagator_significance",
                             m_base_cfg.get_propagator_significance());
        file.createAttribute("validation_significance",
                             m_base_cfg.get_validation_significance());
        file.createAttribute(
            "use_conservative_tile",
            static_cast<uint8_t>(m_base_cfg.get_use_conservative_tile()));
        file.createAttribute("min_pd", m_min_pd);
        file.createAttribute("poly_basis", std::string(m_poly_basis));
        file.createAttribute("ref_ducy", m_ref_ducy);
        file.createAttribute("target_snr", m_base_cfg.get_target_snr());
        file.createAttribute("tree_capacity_factor",
                             m_base_cfg.get_tree_capacity_factor());
        file.createAttribute("nthreads", m_base_cfg.get_nthreads());
        file.createAttribute("batch_size", m_memory.batch_size);
        file.createAttribute("n_workers", m_memory.n_workers);
        file.createAttribute("rfi_active",
                             static_cast<uint8_t>(m_memory.rfi_active));
        file.createAttribute("harvest_enabled",
                             static_cast<uint8_t>(m_memory.harvest.enabled));
        file.createAttribute("max_harvests", m_memory.harvest.max_harvests);
        file.createAttribute(
            "harvest_store_folds",
            static_cast<uint8_t>(m_memory.harvest.store_folds));
        file.createAttribute("nchunks", m_chunk_cfgs.size());

        std::vector<double> limits_min;
        std::vector<double> limits_max;
        limits_min.reserve(m_base_cfg.get_nparams());
        limits_max.reserve(m_base_cfg.get_nparams());
        for (const auto& lim : m_base_cfg.get_param_limits()) {
            limits_min.push_back(lim.min);
            limits_max.push_back(lim.max);
        }
        file.createAttribute("param_limits_min", limits_min);
        file.createAttribute("param_limits_max", limits_max);

        auto chunks_grp = file.createGroup("chunks");
        for (SizeType i = 0; i < m_chunk_cfgs.size(); ++i) {
            const auto& chunk = m_chunk_cfgs[i];
            auto chunk_grp =
                chunks_grp.createGroup(fmt::format("chunk_{:04d}", i));
            chunk_grp.createAttribute("nominal_f_start", chunk.nominal_f_start);
            chunk_grp.createAttribute("nominal_f_end", chunk.nominal_f_end);
            chunk_grp.createAttribute("actual_f_start", chunk.actual_f_start);
            chunk_grp.createAttribute("actual_f_end", chunk.actual_f_end);
            chunk_grp.createAttribute("nbins", chunk.cfg.get_nbins());
            chunk_grp.createAttribute("eta", chunk.cfg.get_eta());
            {
                const SizeType chunk_nbins = chunk.cfg.get_nbins();
                std::vector<float> chunk_profile(chunk_nbins, 0.0F);
                detection::detail::fill_erf_dts_profile(
                    chunk_profile, chunk_nbins, m_ref_ducy);
                const auto chunk_widths = detection::generate_box_width_trials(
                    chunk_nbins, static_cast<float>(m_base_cfg.get_ducy_max()),
                    static_cast<float>(m_base_cfg.get_wtsp()));
                const float chunk_s0 =
                    detection::detail::compute_dts_profile_s0(chunk_profile,
                                                              chunk_widths);
                chunk_grp.createAttribute("profile_boxcar_s0", chunk_s0);
                if (m_base_cfg.get_score_mode() ==
                    detection::ScoreMode::kDoubleBoxcarGlrt) {
                    const float chunk_c2 = detection::detail::lookup_double_c2(
                        chunk_nbins, chunk_widths, /*multi_stage=*/true);
                    chunk_grp.createAttribute("double_c2", chunk_c2);
                } else if (detection::is_wlse_score_mode(
                               m_base_cfg.get_score_mode())) {
                    const auto chunk_priors =
                        detection::detail::compute_wlse_priors(
                            chunk_nbins, chunk_widths,
                            m_base_cfg.get_score_mode(),
                            m_base_cfg.get_wlse_priors());
                    chunk_grp.createDataSet("wlse_widths", chunk_widths);
                    chunk_grp.createDataSet("wlse_priors", chunk_priors);
                }
            }
            chunk_grp.createAttribute("max_sugg", chunk.max_sugg);
            chunk_grp.createAttribute("branch_max", chunk.branch_max);
            chunk_grp.createAttribute("batch_size", chunk.batch_size);
            chunk_grp.createAttribute("predicted_peak", chunk.predicted_peak);
            chunk_grp.createAttribute("predicted_live", chunk.predicted_live);
            chunk_grp.createAttribute("peak_complexity", chunk.peak_complexity);
            chunk_grp.createAttribute("pd", chunk.pd);
            chunk_grp.createAttribute("pd_se", chunk.pd_se);
            chunk_grp.createAttribute("chunk_memory_gb", chunk.chunk_memory_gb);
            chunk_grp.createAttribute("nsegments", chunk.nsegments);
            chunk_grp.createAttribute("ncoords", chunk.ncoords);
            chunk_grp.createAttribute("buffer_size", chunk.buffer_size);
            chunk_grp.createAttribute("coord_size", chunk.coord_size);
            chunk_grp.createAttribute("fold_size", chunk.fold_size);
            chunk_grp.createAttribute("held_final_leaves",
                                      chunk.held_final_leaves);
            if (i < m_stats.get_chunk_stats().size()) {
                chunk_grp.createAttribute(
                    "forecast_leaves",
                    m_stats.get_chunk_stats()[i].forecast_leaves);
                chunk_grp.createAttribute(
                    "estimated_search_s",
                    m_stats.get_chunk_stats()[i].estimated_search_s);
            }
            // Empty for one slice.
            chunk_grp.createDataSet("seed_slice_edges", chunk.seed_slice_edges);

            chunk_grp.createDataSet("threshold_scheme", chunk.threshold_scheme);
            chunk_grp.createDataSet("branching_pattern",
                                    chunk.branching_pattern);
        }
        file.flush(); // closing the file does not report a failed write
    }

    void load_cache(const std::filesystem::path& filepath) {
        if (!std::filesystem::exists(filepath)) {
            throw std::runtime_error(
                fmt::format("EPRegionPlanner: cache file '{}' does not exist",
                            filepath.string()));
        }
        const HighFive::File file(filepath.string(), HighFive::File::ReadOnly);
        if (!file.hasAttribute("ep_plan_cache_version")) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: file '{}' is not a valid EP plan cache",
                filepath.string()));
        }
        std::string file_version;
        file.getAttribute("ep_plan_cache_version").read(file_version);
        if (file_version != kCacheVersion) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache file '{}' has version {}, expected {} "
                "(a plan from another loki version; re-plan)",
                filepath.string(), file_version, kCacheVersion));
        }

        // A plan from the other backend is accepted. Its threshold scheme is
        // statistically equivalent, and the peak is recomputed below with this
        // backend's memory policy, so a plan that does not fit is still
        // rejected.
        std::string file_backend;
        file.getAttribute("ep_backend").read(file_backend);
        // The worker and thread counts are part of a plan from this backend
        // only. A plan from the other backend (a CUDA plan has one worker) is
        // accepted with any counts, because its peak is rechecked below.
        const bool same_backend = file_backend == to_string(m_exec.backend);
        if (!same_backend) {
            spdlog::info("EPRegionPlanner: plan cache '{}' was planned for the "
                         "{} backend and is used on {}; its peak is rechecked",
                         filepath.string(), file_backend,
                         to_string(m_exec.backend));
        }

        const auto check_attr_double = [&](const std::string& name,
                                           double val) {
            double file_val{};
            file.getAttribute(name).read(file_val);
            if (std::abs(val - file_val) >
                1e-6 * std::max(1.0, std::abs(val))) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache file '{}' mismatch for attribute "
                    "'{}': expected {:.8f}, found {:.8f}",
                    filepath.string(), name, val, file_val));
            }
        };

        const auto check_attr_size = [&](const std::string& name,
                                         SizeType val) {
            SizeType file_val{};
            file.getAttribute(name).read(file_val);
            if (val != file_val) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache file '{}' mismatch for attribute "
                    "'{}': expected {}, found {}",
                    filepath.string(), name, val, file_val));
            }
        };

        check_attr_size("nsamps", m_base_cfg.get_nsamps());
        check_attr_double("tsamp", m_base_cfg.get_tsamp());
        check_attr_double("f_min", m_base_cfg.get_f_min());
        check_attr_double("f_max", m_base_cfg.get_f_max());
        check_attr_size("nbins", m_base_cfg.get_nbins());
        check_attr_double("eta", m_base_cfg.get_eta());
        check_attr_size("nparams", m_base_cfg.get_nparams());
        check_attr_double("ducy_max", m_base_cfg.get_ducy_max());
        check_attr_double("wtsp", m_base_cfg.get_wtsp());
        // The limit is part of a plan from this backend. On the other backend
        // it means other memory (device vs process), so a plan from there is
        // accepted under this run's limit and its peak is rechecked below.
        if (same_backend) {
            check_attr_double("max_process_memory_gb",
                              m_base_cfg.get_max_process_memory_gb());
        }
        check_attr_double("region_growth_factor",
                          m_base_cfg.get_region_growth_factor());
        check_attr_size("nbins_max", m_base_cfg.get_nbins_max());
        // The FFA segmentation sets every chunk's coordinates and buffers.
        check_attr_size("nbins_min_lossy_bf",
                        m_base_cfg.get_nbins_min_lossy_bf());
        check_attr_size("bseg_brute", m_base_cfg.get_bseg_brute());
        check_attr_size("bseg_ffa", m_base_cfg.get_bseg_ffa());
        check_attr_size("prune_poly_order", m_base_cfg.get_prune_poly_order());
        // Only five parameters use the orbit limits, and a five-parameter
        // cache always records them.
        if (m_base_cfg.get_nparams() == 5 ||
            m_poly_basis == "circular_taylor") {
            check_attr_double("p_orb_min", m_base_cfg.get_p_orb_min());
            check_attr_double("m_c_max", m_base_cfg.get_m_c_max());
            check_attr_double("m_p_min", m_base_cfg.get_m_p_min());
        }
        check_attr_double("propagator_significance",
                          m_base_cfg.get_propagator_significance());
        check_attr_double("validation_significance",
                          m_base_cfg.get_validation_significance());

        uint8_t file_use_fourier{};
        file.getAttribute("use_fourier").read(file_use_fourier);
        if (static_cast<bool>(file_use_fourier) !=
            m_base_cfg.get_use_fourier()) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache mismatch for 'use_fourier'"));
        }

        uint8_t file_cons_tile{};
        file.getAttribute("use_conservative_tile").read(file_cons_tile);
        if (static_cast<bool>(file_cons_tile) !=
            m_base_cfg.get_use_conservative_tile()) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache mismatch for 'use_conservative_tile'"));
        }

        check_attr_double("min_pd", m_min_pd);
        check_attr_double("ref_ducy", m_ref_ducy);
        check_attr_double("target_snr", m_base_cfg.get_target_snr());
        // Every chunk's capacity scales with the factor. A cache written
        // before it existed was planned at 1.
        if (file.hasAttribute("tree_capacity_factor")) {
            check_attr_double("tree_capacity_factor",
                              m_base_cfg.get_tree_capacity_factor());
        } else if (m_base_cfg.get_tree_capacity_factor() != 1.0) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache file '{}' was planned with "
                "tree_capacity_factor 1, not {}",
                filepath.string(), m_base_cfg.get_tree_capacity_factor()));
        }
        const auto expected_schedule = m_base_cfg.get_eta_schedule();
        if (file.hasAttribute("ffa_eta_schedule")) {
            std::vector<double> file_schedule;
            file.getAttribute("ffa_eta_schedule").read(file_schedule);
            if (file_schedule != expected_schedule) {
                throw std::invalid_argument(
                    "EPRegionPlanner: cache mismatch for 'ffa_eta_schedule'");
            }
        } else if (!expected_schedule.empty()) {
            throw std::invalid_argument(
                "EPRegionPlanner: cache file was planned with a uniform FFA "
                "eta, not a non-empty ffa_eta_schedule");
        }
        int file_nthreads{};
        file.getAttribute("nthreads").read(file_nthreads);
        // The CPU thread count is part of a CPU plan (the workers and the
        // threshold simulation). It plays no role on the GPU, and a plan from
        // the other backend is accepted whatever its count.
        if (same_backend && m_exec.backend == Backend::kCPU &&
            file_nthreads != m_base_cfg.get_nthreads()) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache mismatch for 'nthreads': expected {}, "
                "found {}",
                m_base_cfg.get_nthreads(), file_nthreads));
        }

        const auto check_attr_u64 = [&](const std::string& name,
                                        std::uint64_t val) {
            std::uint64_t file_val{};
            file.getAttribute(name).read(file_val);
            if (val != file_val) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for '{}': expected {}, "
                    "found {}",
                    name, val, file_val));
            }
        };
        // The batch sets the memory of a plan from this backend. A plan from
        // the other backend is rechecked with this backend's batch (see above).
        if (same_backend) {
            check_attr_u64("batch_size", m_memory.batch_size);
        }
        check_attr_u64("dts_batch_size", kDtsBatchSize);
        {
            // The scheme sets the chunking: the algorithm and everything that
            // changes its thresholds are part of the plan.
            std::string file_algorithm;
            file.getAttribute("dts_algorithm").read(file_algorithm);
            if (file_algorithm != kDtsAlgorithm) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for 'dts_algorithm': "
                    "expected '{}', found '{}'",
                    kDtsAlgorithm, file_algorithm));
            }
            const auto expected_policy =
                detection::pd_policy_to_string(kDtsPdPolicy);
            std::string file_policy;
            file.getAttribute("dts_pd_policy").read(file_policy);
            if (file_policy != expected_policy) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for 'dts_pd_policy': "
                    "expected '{}', found '{}'",
                    expected_policy, file_policy));
            }
            check_attr_double("dts_w_terminal", kDtsWTerminal);
            check_attr_double("ring_margin_z", detail::kEPRingMarginZ);
            std::string file_mode;
            file.getAttribute("dts_mode").read(file_mode);
            if (file_mode != kDtsMode) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for 'dts_mode': "
                    "expected '{}', found '{}'",
                    kDtsMode, file_mode));
            }
            const auto expected_score_mode =
                detection::to_string(m_base_cfg.get_score_mode());
            if (!file.hasAttribute("score_mode")) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache file '{}' is missing attribute "
                    "'score_mode'",
                    filepath.string()));
            }
            std::string file_score_mode;
            file.getAttribute("score_mode").read(file_score_mode);
            if (file_score_mode != expected_score_mode) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for 'score_mode': "
                    "expected '{}', found '{}'",
                    expected_score_mode, file_score_mode));
            }
            if (m_base_cfg.get_score_mode() ==
                    detection::ScoreMode::kDoubleBoxcarGlrt &&
                file.hasAttribute("double_c2")) {
                const auto base_widths = detection::generate_box_width_trials(
                    m_base_cfg.get_nbins(), m_base_cfg.get_ducy_max(),
                    m_base_cfg.get_wtsp());
                const float expected_c2 = detection::detail::lookup_double_c2(
                    m_base_cfg.get_nbins(), base_widths, /*multi_stage=*/true);
                check_attr_double("double_c2",
                                  static_cast<double>(expected_c2));
            } else if (detection::is_wlse_score_mode(
                           m_base_cfg.get_score_mode())) {
                if (!file.hasAttribute("wlse_tau_scale") ||
                    !file.hasAttribute("nsegments") ||
                    !file.hasAttribute("has_custom_wlse_priors")) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cache file '{}' is missing WLSE "
                        "metadata attributes",
                        filepath.string()));
                }
                double file_tau_scale{};
                file.getAttribute("wlse_tau_scale").read(file_tau_scale);
                if (std::bit_cast<uint64_t>(file_tau_scale) !=
                    std::bit_cast<uint64_t>(m_base_cfg.get_wlse_tau_scale())) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cache mismatch for 'wlse_tau_scale': "
                        "expected {:.8f}, found {:.8f}",
                        m_base_cfg.get_wlse_tau_scale(), file_tau_scale));
                }
                check_attr_size("nsegments", m_base_cfg.get_nsegments());
                uint8_t file_custom{};
                file.getAttribute("has_custom_wlse_priors").read(file_custom);
                const bool expected_custom =
                    !m_base_cfg.get_wlse_priors().empty();
                if (static_cast<bool>(file_custom) != expected_custom) {
                    throw std::invalid_argument(
                        "EPRegionPlanner: cache mismatch for "
                        "'has_custom_wlse_priors'");
                }
            }
        }
        std::vector<SizeType> cached_runs;
        file.getDataSet("ref_segs").read(cached_runs);
        const plans::FFAPlan<FoldType> run_plan(m_base_cfg);
        const auto requested_runs = utils::determine_ref_segs(
            run_plan.get_nsegments_ref_pool(m_n_runs, m_ref_segs.has_value()),
            m_n_runs, m_ref_segs);
        for (const auto ref_seg : requested_runs) {
            if (std::ranges::find(cached_runs, ref_seg) == cached_runs.end()) {
                throw std::invalid_argument(
                    "EPRegionPlanner: cache mismatch for ref_segs");
            }
        }
        if (same_backend) {
            check_attr_u64("n_workers",
                           static_cast<std::uint64_t>(m_memory.n_workers));
        }
        // RFI control adds device buffers to a CUDA plan; a CPU plan does
        // not count them, and a plan from the other backend is rechecked.
        if (same_backend && m_memory.kind == detail::EPMemoryKind::kCuda) {
            check_attr_u64("rfi_active", m_memory.rfi_active ? 1U : 0U);
        }
        check_attr_u64("harvest_enabled", m_memory.harvest.enabled ? 1U : 0U);
        check_attr_u64("max_harvests", m_memory.harvest.max_harvests);
        check_attr_u64("harvest_store_folds",
                       m_memory.harvest.store_folds ? 1U : 0U);

        std::string file_poly_basis;
        file.getAttribute("poly_basis").read(file_poly_basis);
        if (file_poly_basis != m_poly_basis) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: cache mismatch for 'poly_basis': expected "
                "'{}', found '{}'",
                m_poly_basis, file_poly_basis));
        }

        std::vector<double> file_lim_min;
        std::vector<double> file_lim_max;
        file.getAttribute("param_limits_min").read(file_lim_min);
        file.getAttribute("param_limits_max").read(file_lim_max);
        const auto cur_limits = m_base_cfg.get_param_limits();
        if (file_lim_min.size() != cur_limits.size()) {
            throw std::invalid_argument(
                "EPRegionPlanner: cache mismatch for param_limits size");
        }
        // Relative: snap limits are ~1e-7, below any absolute tolerance.
        const auto differs = [](double a, double b) {
            return std::abs(a - b) > 1e-6 * std::max(std::abs(a), std::abs(b));
        };
        for (SizeType i = 0; i < cur_limits.size(); ++i) {
            if (differs(cur_limits[i].min, file_lim_min[i]) ||
                differs(cur_limits[i].max, file_lim_max[i])) {
                throw std::invalid_argument(fmt::format(
                    "EPRegionPlanner: cache mismatch for param_limits[{}]", i));
            }
        }

        SizeType nchunks{};
        file.getAttribute("nchunks").read(nchunks);

        m_chunk_cfgs.clear();
        m_chunk_cfgs.reserve(nchunks);
        std::vector<EPChunkStats> chunk_stats;
        chunk_stats.reserve(nchunks);

        SizeType max_sugg_all        = 0;
        SizeType max_ncoords_all     = 0;
        SizeType max_branch_max_all  = 0;
        SizeType max_buffer_size_all = 0;
        SizeType max_coord_size_all  = 0;
        SizeType max_fold_size_all   = 0;

        const auto chunks_grp = file.getGroup("chunks");
        for (SizeType i = 0; i < nchunks; ++i) {
            const auto chunk_grp =
                chunks_grp.getGroup(fmt::format("chunk_{:04d}", i));
            double nominal_f_start{};
            double nominal_f_end{};
            double actual_f_start{};
            double actual_f_end{};
            SizeType nbins{};
            double eta{};
            SizeType max_sugg{};
            SizeType branch_max{};
            SizeType batch_size{};
            SizeType predicted_peak{};
            SizeType predicted_live{};
            double peak_complexity{};
            double pd{};
            double pd_se{};
            double chunk_memory_gb{};
            SizeType nsegments{};

            chunk_grp.getAttribute("nominal_f_start").read(nominal_f_start);
            chunk_grp.getAttribute("nominal_f_end").read(nominal_f_end);
            chunk_grp.getAttribute("actual_f_start").read(actual_f_start);
            chunk_grp.getAttribute("actual_f_end").read(actual_f_end);
            chunk_grp.getAttribute("nbins").read(nbins);
            chunk_grp.getAttribute("eta").read(eta);
            chunk_grp.getAttribute("max_sugg").read(max_sugg);
            chunk_grp.getAttribute("branch_max").read(branch_max);
            chunk_grp.getAttribute("batch_size").read(batch_size);
            chunk_grp.getAttribute("predicted_peak").read(predicted_peak);
            chunk_grp.getAttribute("predicted_live").read(predicted_live);
            if (!same_backend) {
                batch_size = m_memory.kind == detail::EPMemoryKind::kCuda
                                 ? detail::ep_cuda_batch_for_nbins(
                                       nbins, m_memory.batch_size)
                                 : m_memory.batch_size;
            }
            if (batch_size == 0 || batch_size > m_memory.batch_size ||
                !std::has_single_bit(batch_size)) {
                throw std::invalid_argument(
                    "EPRegionPlanner: invalid cached batch size");
            }
            const auto required = detail::ep_tree_capacity(
                detail::ep_capacity_live(predicted_live,
                                         m_base_cfg.get_tree_capacity_factor(),
                                         m_memory.kind),
                batch_size, branch_max, m_memory.kind);
            if (same_backend && max_sugg < required) {
                throw std::invalid_argument(
                    "EPRegionPlanner: cached capacity below forecast");
            }
            // A backend change also changes the batch allowance. Preserve
            // the forecast, rather than the other backend's capacity floor.
            max_sugg = same_backend ? std::max(max_sugg, required) : required;
            chunk_grp.getAttribute("peak_complexity").read(peak_complexity);
            chunk_grp.getAttribute("pd").read(pd);
            chunk_grp.getAttribute("pd_se").read(pd_se);
            chunk_grp.getAttribute("chunk_memory_gb").read(chunk_memory_gb);
            chunk_grp.getAttribute("nsegments").read(nsegments);
            SizeType held_final_leaves{};
            chunk_grp.getAttribute("held_final_leaves").read(held_final_leaves);
            std::vector<SizeType> seed_slice_edges;
            chunk_grp.getDataSet("seed_slice_edges").read(seed_slice_edges);

            std::vector<float> threshold_scheme;
            std::vector<float> branching_pattern;
            chunk_grp.getDataSet("threshold_scheme").read(threshold_scheme);
            chunk_grp.getDataSet("branching_pattern").read(branching_pattern);
            if (detection::is_wlse_score_mode(m_base_cfg.get_score_mode())) {
                if (!chunk_grp.exist("wlse_widths") ||
                    !chunk_grp.exist("wlse_priors")) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cached chunk_{:04d} is missing WLSE "
                        "prior datasets",
                        i));
                }
                std::vector<SizeType> file_widths;
                std::vector<float> file_priors;
                chunk_grp.getDataSet("wlse_widths").read(file_widths);
                chunk_grp.getDataSet("wlse_priors").read(file_priors);
                const auto expected_widths =
                    detection::generate_box_width_trials(
                        nbins, static_cast<float>(m_base_cfg.get_ducy_max()),
                        static_cast<float>(m_base_cfg.get_wtsp()));
                const auto expected_priors =
                    detection::detail::compute_wlse_priors(
                        nbins, expected_widths, m_base_cfg.get_score_mode(),
                        m_base_cfg.get_wlse_priors());
                if (file_widths != expected_widths) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cache mismatch for chunk_{:04d} "
                        "'wlse_widths'",
                        i));
                }
                if (file_priors.size() != expected_priors.size()) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cache mismatch for chunk_{:04d} "
                        "'wlse_priors' length",
                        i));
                }
                for (SizeType k = 0; k < expected_priors.size(); ++k) {
                    if (std::bit_cast<uint32_t>(file_priors[k]) !=
                        std::bit_cast<uint32_t>(expected_priors[k])) {
                        throw std::invalid_argument(fmt::format(
                            "EPRegionPlanner: cache mismatch for chunk_{:04d} "
                            "'wlse_priors'[{}]",
                            i, k));
                    }
                }
            }

            auto chunk_cfg = m_base_cfg.get_updated_ep_config(
                nbins, eta, actual_f_start, actual_f_end);
            const plans::FFAPlan<FoldType> plan(chunk_cfg);
            // branch_max is trusted as cached: every input of the branching
            // forecast is part of the cache key, and a forecast change bumps
            // kCacheVersion. Replaying the forecast here cost ~0.4 s
            // per load.
            const SizeType ncoords = plan.get_ncoords().back();
            if (chunk_grp.hasAttribute("ncoords")) {
                SizeType cached_ncoords{};
                chunk_grp.getAttribute("ncoords").read(cached_ncoords);
                if (cached_ncoords != ncoords) {
                    throw std::invalid_argument(fmt::format(
                        "EPRegionPlanner: cache mismatch for chunk_{:04d} "
                        "'ncoords' ({} in the file, {} in this plan)",
                        i, cached_ncoords, ncoords));
                }
            }
            search::check_seed_slice_edges(
                seed_slice_edges, plan.get_param_counts().back().back());
            const SizeType n_seed_slices =
                seed_slice_edges.empty() ? 1 : seed_slice_edges.size() - 1;
            const SizeType buffer_size = plan.get_buffer_size();
            const SizeType coord_size  = plan.get_coord_size();
            const SizeType fold_size   = plan.get_fold_size();
            const SizeType transient =
                detail::ep_ffa_transient_bytes<FoldType>(m_memory, plan);

            m_chunk_cfgs.push_back(EPChunkConfig{
                .cfg                 = std::move(chunk_cfg),
                .threshold_scheme    = std::move(threshold_scheme),
                .branching_pattern   = std::move(branching_pattern),
                .max_sugg            = max_sugg,
                .branch_max          = branch_max,
                .batch_size          = batch_size,
                .predicted_peak      = predicted_peak,
                .predicted_live      = predicted_live,
                .nominal_f_start     = nominal_f_start,
                .nominal_f_end       = nominal_f_end,
                .actual_f_start      = actual_f_start,
                .actual_f_end        = actual_f_end,
                .peak_complexity     = peak_complexity,
                .pd                  = pd,
                .pd_se               = pd_se,
                .chunk_memory_gb     = chunk_memory_gb,
                .nsegments           = nsegments,
                .ncoords             = ncoords,
                .buffer_size         = buffer_size,
                .coord_size          = coord_size,
                .fold_size           = fold_size,
                .ffa_transient_bytes = transient,
                .seed_slice_edges    = std::move(seed_slice_edges),
                .held_final_leaves   = held_final_leaves,
            });
            if (!same_backend) {
                // The cached value is the other backend's memory: the
                // chunk's own on this one, as the planner computes it.
                auto& added           = m_chunk_cfgs.back();
                added.chunk_memory_gb = detail::ep_sweep_peak_gb<FoldType>(
                    std::span(&added, 1), m_memory);
                chunk_memory_gb = added.chunk_memory_gb;
            }

            const double nominal_width = nominal_f_end - nominal_f_start;
            const double actual_width  = actual_f_end - actual_f_start;
            const double overlap_fraction =
                (actual_width - nominal_width) / actual_width;

            double forecast_leaves    = 0.0;
            double estimated_search_s = 0.0;
            if (chunk_grp.hasAttribute("forecast_leaves")) {
                chunk_grp.getAttribute("forecast_leaves").read(forecast_leaves);
            }
            if (chunk_grp.hasAttribute("estimated_search_s")) {
                chunk_grp.getAttribute("estimated_search_s")
                    .read(estimated_search_s);
            }

            chunk_stats.push_back(EPChunkStats{
                .chunk_id           = i,
                .nominal_f_start    = nominal_f_start,
                .nominal_f_end      = nominal_f_end,
                .actual_f_start     = actual_f_start,
                .actual_f_end       = actual_f_end,
                .nominal_width      = nominal_width,
                .actual_width       = actual_width,
                .nbins              = nbins,
                .eta                = eta,
                .ncoords            = ncoords,
                .max_sugg           = max_sugg,
                .branch_max         = branch_max,
                .batch_size         = batch_size,
                .predicted_peak     = predicted_peak,
                .predicted_live     = predicted_live,
                .peak_complexity    = peak_complexity,
                .pd                 = pd,
                .pd_se              = pd_se,
                .memory_gb          = chunk_memory_gb,
                .overlap_fraction   = overlap_fraction,
                .n_seed_slices      = n_seed_slices,
                .forecast_leaves    = forecast_leaves,
                .estimated_search_s = estimated_search_s,
            });

            max_sugg_all        = std::max(max_sugg_all, max_sugg);
            max_ncoords_all     = std::max(max_ncoords_all, ncoords);
            max_branch_max_all  = std::max(max_branch_max_all, branch_max);
            max_buffer_size_all = std::max(max_buffer_size_all, buffer_size);
            max_coord_size_all  = std::max(max_coord_size_all, coord_size);
            max_fold_size_all   = std::max(max_fold_size_all, fold_size);
        }

        const double peak_memory_gb =
            m_chunk_cfgs.empty()
                ? 0.0
                : detail::ep_sweep_peak_gb<FoldType>(m_chunk_cfgs, m_memory);
        const double limit_gb =
            m_memory_limit_gb -
            detail::ep_memory_reserve_gb(m_base_cfg, m_memory.kind);
        if (peak_memory_gb > limit_gb) {
            throw std::runtime_error(fmt::format(
                "EPRegionPlanner: plan cache '{}' ({} plan) needs {:.2f} GB "
                "with {} worker(s) on {}, more than the limit {:.2f} GB; use "
                "fewer workers, raise max_process_memory_gb, or delete it and "
                "re-plan",
                filepath.string(), file_backend, peak_memory_gb,
                m_memory.n_workers, to_string(m_exec.backend), limit_gb));
        }
        m_stats = EPRegionStats(
            max_sugg_all, max_ncoords_all, max_branch_max_all,
            peak_gb_float(peak_memory_gb), max_buffer_size_all,
            max_coord_size_all, max_fold_size_all, std::move(chunk_stats));
        m_stats.set_memory_limit_gb(m_memory_limit_gb);
        spdlog::info("EPRegionPlanner: loaded {} chunks from plan cache '{}'",
                     m_chunk_cfgs.size(), filepath.string());
        // A cached plan warns about a short Pd as a fresh one does.
        report_chunks();
    }

private:
    search::PulsarSearchConfig m_base_cfg;
    float m_min_pd;
    std::string m_poly_basis;
    float m_ref_ducy;
    Exec m_exec;
    std::optional<SizeType> m_n_runs;
    std::optional<std::vector<SizeType>> m_ref_segs;
    detail::EPMemoryContext m_memory;
    /// Memory the plan is fitted to (see resolve_memory_limit_gb).
    double m_memory_limit_gb;

    std::vector<EPChunkConfig> m_chunk_cfgs;
    EPRegionStats m_stats;

    void plan_regions() {
        m_chunk_cfgs.clear();

        const double f_min = m_base_cfg.get_f_min();
        const double f_max = m_base_cfg.get_f_max();
        const double p_min = 1.0 / f_max;
        const double p_max = 1.0 / f_min;

        const auto ffa_regions = generate_ffa_regions(
            p_min, p_max, m_base_cfg.get_tsamp(), m_base_cfg.get_nbins(),
            m_base_cfg.get_eta(), m_base_cfg.get_region_growth_factor(),
            m_base_cfg.get_nbins_max());

        spdlog::info("EPRegionPlanner: planned {} coarse FFA regions (growth "
                     "factor {:g}, phase tolerance {:.4g} turns in every "
                     "region)",
                     ffa_regions.size(), m_base_cfg.get_region_growth_factor(),
                     m_base_cfg.get_eta() /
                         static_cast<double>(m_base_cfg.get_nbins()));

        const auto max_drift = calculate_max_drift(m_base_cfg);
        if (max_drift < 0.0 || max_drift >= 1.0) {
            throw std::runtime_error(fmt::format(
                "EPRegionPlanner: max_drift must be in [0, 1); got {:.6f}.{}",
                max_drift,
                m_base_cfg.get_nparams() == 5
                    ? " Five parameters bound it by the circular orbit: "
                      "raise p_orb_min or lower m_c_max."
                    : ""));
        }

        const auto max_memory_gb = m_memory_limit_gb;
        const auto reserve_gb =
            detail::ep_memory_reserve_gb(m_base_cfg, m_memory.kind);
        const auto effective_limit = max_memory_gb - reserve_gb;
        if (effective_limit <= 0.0) {
            throw std::runtime_error(fmt::format(
                "EPRegionPlanner: the memory limit ({:.2f} GB) must "
                "exceed the safety margin ({:.2f} GB)",
                max_memory_gb, reserve_gb));
        }

        // Design every region upfront in strict region order, chaining signal
        // z-scores from one region to the next without mutable callback state.
        // Simulation pools live only inside each design call, so none remains
        // when the EP search allocates.
        std::vector<detail::RegionDesign> designs;
        designs.reserve(ffa_regions.size());
        std::vector<float> chain_zscores;
        for (const auto& region : ffa_regions) {
            loki::check_interrupt();
            if (region.f_end <= region.f_start) {
                continue;
            }
            designs.push_back(make_region_designer(
                region.f_start, region.f_end, region.nbins, region.eta,
                max_drift, effective_limit, chain_zscores));
        }

        auto plan =
            detail::plan_chunks<FoldType>(m_base_cfg, m_poly_basis, designs,
                                          max_drift, effective_limit, m_memory);
        if (plan.replanned) {
            spdlog::info("EPRegionPlanner: replanned with fixed shared FFA "
                         "buffers (buffer_size={}, coord_size={})",
                         plan.buffer_size, plan.coord_size);
        }

        m_chunk_cfgs = std::move(plan.chunk_cfgs);
        report_chunks();
        const auto max_branch_max_all =
            plan.chunk_stats.empty()
                ? SizeType{0}
                : std::ranges::max_element(plan.chunk_stats, {},
                                           &EPChunkStats::branch_max)
                      ->branch_max;
        m_stats = EPRegionStats(
            plan.max_sugg, plan.max_ncoords, max_branch_max_all,
            peak_gb_float(plan.peak_memory_gb), plan.buffer_size,
            plan.coord_size, plan.fold_size, std::move(plan.chunk_stats));
        m_stats.set_memory_limit_gb(m_memory_limit_gb);

        spdlog::info(
            "EPRegionPlanner complete: {} chunks planned, target_snr={:.2f}, "
            "min_pd={:.3f}, max_sugg={}, max_mem={:.2f} GB (limit: {:.2f} GB, "
            "n_workers={})",
            m_chunk_cfgs.size(), m_base_cfg.get_target_snr(), m_min_pd,
            utils::format_pow2(m_stats.get_max_sugg()),
            m_stats.get_max_memory_gb(), max_memory_gb, m_memory.n_workers);
    }

    /// One line per accepted chunk, and a warning for a chunk whose own
    /// thresholds measure a Pd below the delivery tolerance of min_pd (the
    /// schedule is kept; min_pd is not changed).
    void report_chunks() const {
        for (SizeType i = 0; i < m_chunk_cfgs.size(); ++i) {
            const auto& c = m_chunk_cfgs[i];
            spdlog::debug("EPRegionPlanner: chunk {} f=[{:.6g}, {:.6g}] Hz "
                          "(nbins={}): Pd {:.4f} +/- {:.4f}, max_sugg={}, "
                          "peak complexity {:.4g}",
                          i, c.nominal_f_start, c.nominal_f_end,
                          c.cfg.get_nbins(), c.pd, c.pd_se,
                          utils::format_pow2(c.max_sugg), c.peak_complexity);
            if (c.pd < kDtsPdTolerance * m_min_pd) {
                spdlog::warn(
                    "EPRegionPlanner: the thresholds of chunk {} (f=[{:.6g}, "
                    "{:.6g}] Hz) reach Pd={:.4f} +/- {:.4f}, below {:.0f} % "
                    "of min_pd={:.6g}; accepting them; configured min_pd is "
                    "unchanged.",
                    i, c.nominal_f_start, c.nominal_f_end, c.pd, c.pd_se,
                    100.0 * kDtsPdTolerance, m_min_pd);
            }
        }
    }

    /// Pd the threshold design aims at. min_pd = 1 cannot be met: it aims at
    /// kDtsMaxTarget instead (the constructor warns).
    float scheme_target() const {
        return m_min_pd >= 1.0F ? kDtsMaxTarget : m_min_pd;
    }

    /// The threshold problem of a branching pattern at @p nbins.
    detection::ThresholdProblem
    threshold_problem(std::span<const float> branching_pattern,
                      SizeType nbins) const {
        const auto priors = m_base_cfg.get_wlse_priors();
        return {.branching_pattern = {branching_pattern.begin(),
                                      branching_pattern.end()},
                .ref_ducy          = m_ref_ducy,
                .nbins             = nbins,
                .snr_final  = static_cast<float>(m_base_cfg.get_target_snr()),
                .ducy_max   = static_cast<float>(m_base_cfg.get_ducy_max()),
                .wtsp       = static_cast<float>(m_base_cfg.get_wtsp()),
                .min_pd     = scheme_target(),
                .w_terminal = kDtsWTerminal,
                .score_mode = m_base_cfg.get_score_mode(),
                .wlse_tau_scale =
                    static_cast<float>(m_base_cfg.get_wlse_tau_scale()),
                .wlse_priors = {priors.begin(), priors.end()}};
    }

    /// Samples of a design, sized to the memory budget: the host or device
    /// buffers of a simulation are about 24 B per trial and bin (a signal
    /// sample) and 16 B (a CPU paired-audit / noise evaluation).
    static detection::detail::SolveBudget
    sample_budget(SizeType nbins, double memory_limit_gb) {
        const double bytes =
            std::min(kDtsSampleMemoryFraction * memory_limit_gb,
                     kDtsSampleMemoryMaxGB) *
            utils::kBytesPerGB;
        const auto floor_pow2 = [](double x, SizeType lo, SizeType hi) {
            const auto v = static_cast<SizeType>(std::max(x, 1.0));
            return std::clamp(std::bit_floor(v), lo, hi);
        };
        const double per_bin = static_cast<double>(nbins);
        return {.nbank  = floor_pow2(bytes / (24.0 * per_bin), kDtsBankMin,
                                     SizeType{1} << 17U),
                .nnoise = floor_pow2(bytes / (16.0 * per_bin), kDtsNoiseMin,
                                     SizeType{1} << 15U)};
    }

    /// The thresholds of a branching pattern @p bp at the true @p nbins.
    /// Starts from @p prior_zscores when non-empty and writes its own solved
    /// z-scores to @p out_zscores when provided. The last threshold is chosen
    /// freely by cost (w_terminal = 1): snr_min is applied strictly to the
    /// post-ascend scores when writing candidates, so marginal leaves whose
    /// reintegrated score clears snr_min are kept and cached plans do not
    /// depend on snr_min.
    detail::ChunkDesign
    design_thresholds(std::span<const float> bp,
                      double f_start,
                      double f_end,
                      SizeType nbins,
                      double memory_limit_gb,
                      std::span<const float> prior_zscores,
                      std::vector<float>* out_zscores = nullptr) const {
        const auto t_design = std::chrono::steady_clock::now();
        const auto problem  = threshold_problem(bp, nbins);
        const auto budget   = sample_budget(nbins, memory_limit_gb);
        detection::DescentOptions options;
        options.pd_policy = kDtsPdPolicy;
        options.nsignal   = std::min(options.nsignal, budget.nbank);
        options.start =
            detection::detail::resample_zscores(prior_zscores, bp.size());
        const bool warm = !options.start.empty();
        if (warm) {
            options.start_zscores = true;
            options.passes.assign(kDtsWarmPasses.begin(), kDtsWarmPasses.end());
        }
        Exec exec = m_exec;
        if (exec.backend == Backend::kCPU) {
            exec.nthreads = m_base_cfg.get_nthreads();
        }
        const auto engine =
            detection::detail::make_thresholds_engine(problem, kDtsSeed, exec);
        auto sol = detection::detail::descend_scheme(
            *engine, problem, options, budget,
            std::clamp(m_base_cfg.get_nthreads(), 1, kDtsMaxThreads));
        if (sol.thresholds.empty()) {
            throw std::runtime_error(fmt::format(
                "EPRegionPlanner: the threshold design has no schedule in "
                "f=[{:.6g}, {:.6g}] Hz (nbins={}, target_snr={:.6g})",
                f_start, f_end, nbins, m_base_cfg.get_target_snr()));
        }
        if (out_zscores != nullptr) {
            *out_zscores = sol.zscores;
        }
        spdlog::debug(
            "EPRegionPlanner: f=[{:.6g}, {:.6g}] Hz (nbins={}), thresholds "
            "({} start, {} signal / {} noise trials): Pd {:.4f} +/- {:.4f} "
            "(min_pd {:.4g}), last threshold {:.3f}, cost per detection "
            "{:.4g}, designed in {:.3f} s",
            f_start, f_end, nbins, warm ? "chained" : "own", budget.nbank,
            budget.nnoise, sol.pd, sol.pd_se, m_min_pd, sol.thresholds.back(),
            sol.cost,
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          t_design)
                .count());
        return detail::ChunkDesign{
            .thresholds = std::move(sol.thresholds),
            .pd         = sol.pd,
            .pd_se      = sol.pd_se,
            .forecast   = population_forecast(sol.eval_states, budget.nnoise)};
    }

    /// The noise population of an evaluation of @p ntrials trials.
    static detail::EPPopulationForecast
    population_forecast(std::span<const detection::State> states,
                        SizeType ntrials) {
        detail::EPPopulationForecast forecast{.ntrials = ntrials};
        forecast.complexity.reserve(states.size());
        forecast.pass_rate.reserve(states.size());
        for (const auto& state : states) {
            forecast.complexity.push_back(state.is_empty ? 0.0
                                                         : state.complexity);
            forecast.pass_rate.push_back(state.is_empty ? 0.0
                                                        : state.success_h0);
        }
        return forecast;
    }

    /// Builds and pre-solves one coarse region's threshold design in region
    /// order, updating @p chain_zscores for the next region. Any subsequent
    /// lookup for the region's branching pattern hits the pre-populated cache
    /// directly; any other pattern warm-starts immutably from this region's
    /// solved z-scores.
    detail::RegionDesign
    make_region_designer(double f_start,
                         double f_end,
                         SizeType nbins,
                         double eta,
                         double max_drift,
                         double memory_limit_gb,
                         std::vector<float>& chain_zscores) const {
        // Every chunk of a region has the FFA segmentation of the region.
        const auto rep_cfg = m_base_cfg.get_updated_ep_config(
            nbins, eta, f_start * (1.0 - max_drift), f_end * (1.0 + max_drift));
        const plans::FFAPlan<FoldType> rep_plan(rep_cfg);
        search::detail::check_ep_seed_grid(rep_plan.get_param_counts().back(),
                                           "EPRegionPlanner");
        const auto forecast = rep_plan.forecast_branching(m_poly_basis);
        std::vector<float> region_bp(forecast.mean.begin(),
                                     forecast.mean.end());

        std::vector<float> region_zscores;
        auto region_design_val =
            design_thresholds(region_bp, f_start, f_end, nbins, memory_limit_gb,
                              chain_zscores, &region_zscores);
        chain_zscores = region_zscores;

        using DesignCache = std::map<std::vector<float>, detail::ChunkDesign>;
        auto cache        = std::make_shared<DesignCache>();
        cache->emplace(std::move(region_bp), std::move(region_design_val));

        auto design = [this, nbins, memory_limit_gb, cache,
                       region_zscores = std::move(region_zscores)](
                          std::span<const float> bp, double start, double end) {
            std::vector<float> key(bp.begin(), bp.end());
            if (const auto it = cache->find(key); it != cache->end()) {
                return it->second;
            }
            auto d = design_thresholds(bp, start, end, nbins, memory_limit_gb,
                                       region_zscores);
            cache->emplace(std::move(key), d);
            return d;
        };
        return detail::RegionDesign{
            .f_start   = f_start,
            .f_end     = f_end,
            .nbins     = nbins,
            .eta       = eta,
            .nsegments = rep_plan.get_nsegments_active(),
            .design    = std::move(design),
        };
    }
};

// --- EPRegionPlanner Template Definitions ---

template <SupportedFoldType FoldType>
EPRegionPlanner<FoldType>::EPRegionPlanner(
    const search::PulsarSearchConfig& cfg,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    const std::optional<std::filesystem::path>& plan_cache_file,
    const PruneRFIConfig& rfi_config,
    std::optional<SizeType> n_workers,
    Exec exec)
    : m_impl(std::make_unique<Impl>(cfg,
                                    min_pd,
                                    poly_basis,
                                    ref_ducy,
                                    plan_cache_file,
                                    rfi_config,
                                    n_workers,
                                    std::nullopt,
                                    std::nullopt,
                                    exec)) {}

template <SupportedFoldType FoldType>
EPRegionPlanner<FoldType>::EPRegionPlanner(
    const search::PulsarSearchConfig& cfg,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    const std::optional<std::filesystem::path>& plan_cache_file,
    const PruneRFIConfig& rfi_config,
    std::optional<SizeType> n_workers,
    std::optional<SizeType> n_runs,
    const std::optional<std::vector<SizeType>>& ref_segs,
    Exec exec)
    : m_impl(std::make_unique<Impl>(cfg,
                                    min_pd,
                                    poly_basis,
                                    ref_ducy,
                                    plan_cache_file,
                                    rfi_config,
                                    n_workers,
                                    n_runs,
                                    ref_segs,
                                    exec)) {}

template <SupportedFoldType FoldType>
EPRegionPlanner<FoldType>::~EPRegionPlanner() = default;

template <SupportedFoldType FoldType>
EPRegionPlanner<FoldType>::EPRegionPlanner(EPRegionPlanner&&) noexcept =
    default;

template <SupportedFoldType FoldType>
EPRegionPlanner<FoldType>&
EPRegionPlanner<FoldType>::operator=(EPRegionPlanner&&) noexcept = default;

template <SupportedFoldType FoldType>
const std::vector<EPChunkConfig>&
EPRegionPlanner<FoldType>::get_chunk_cfgs() const noexcept {
    return m_impl->get_chunk_cfgs();
}

template <SupportedFoldType FoldType>
SizeType EPRegionPlanner<FoldType>::get_nchunks() const noexcept {
    return m_impl->get_nchunks();
}

template <SupportedFoldType FoldType>
const EPRegionStats& EPRegionPlanner<FoldType>::get_stats() const noexcept {
    return m_impl->get_stats();
}

template <SupportedFoldType FoldType>
void EPRegionPlanner<FoldType>::save_cache(
    const std::filesystem::path& filepath, bool replace) const {
    m_impl->save_cache(filepath, replace);
}

template <SupportedFoldType FoldType>
void EPRegionPlanner<FoldType>::load_cache(
    const std::filesystem::path& filepath) {
    m_impl->load_cache(filepath);
}

void check_ep_plan_cache_owner(const std::filesystem::path& filepath,
                               const search::PulsarSearchConfig& cfg,
                               Exec exec,
                               bool replace) {
    if (!std::filesystem::exists(filepath)) {
        return;
    }
    std::string owner;
    try {
        const HighFive::SilenceHDF5 silence;
        // A damaged cache keeps its HDF5 signature; a file without one is not
        // a cache, say a configuration named by mistake.
        std::error_code ec;
        if (!replace && std::filesystem::file_size(filepath, ec) != 0 &&
            H5Fis_hdf5(filepath.c_str()) <= 0) {
            throw std::invalid_argument(fmt::format(
                "EPRegionPlanner: '{}' is not an HDF5 file and is not replaced "
                "by a plan cache. Use another plan cache path.",
                filepath.string()));
        }
        const HighFive::File file(filepath.string(), HighFive::File::ReadOnly);
        if (!file.hasAttribute("ep_plan_cache_version")) {
            owner = "is an HDF5 file but not an EP plan cache";
        } else if (!replace && file.hasAttribute("ep_backend") &&
                   file.hasAttribute("max_process_memory_gb") &&
                   file.hasAttribute("nthreads")) {
            const auto backend =
                file.getAttribute("ep_backend").read<std::string>();
            const auto memory_gb =
                file.getAttribute("max_process_memory_gb").read<double>();
            const auto nthreads  = file.getAttribute("nthreads").read<int>();
            const double want_gb = cfg.get_max_process_memory_gb();
            const bool same_memory =
                std::abs(memory_gb - want_gb) <= 1e-6 * std::max(1.0, want_gb);
            const bool same_threads =
                exec.backend != Backend::kCPU || nthreads == cfg.get_nthreads();
            if (backend != to_string(exec.backend) || !same_memory ||
                !same_threads) {
                owner = fmt::format(
                    "holds a plan for backend {}, max_process_memory_gb {:g} "
                    "(on the CPU, less the candidate budget) and {} threads "
                    "(this run: {}, {:g}, {})",
                    backend, memory_gb, nthreads, to_string(exec.backend),
                    want_gb, cfg.get_nthreads());
            }
        }
    } catch (const HighFive::Exception& e) {
        spdlog::warn("EPRegionPlanner: '{}' is not readable as a plan cache "
                     "and can be replaced: {}",
                     filepath.string(), e.what());
        return;
    }
    if (!owner.empty()) {
        throw std::invalid_argument(fmt::format(
            "EPRegionPlanner: '{}' {} and is not replaced. Use another plan "
            "cache path, run without a plan cache, or delete the file.",
            filepath.string(), owner));
    }
}

// Explicit template instantiations
template class EPRegionPlanner<float>;
template class EPRegionPlanner<ComplexType>;

} // namespace loki::algorithms

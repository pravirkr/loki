#include "lib/pipelines/ep_sweep_common.hpp"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <hdf5.h>
#include <highfive/highfive.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/common/types.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ep_memory.hpp"
#include "lib/io/h5_layout.hpp"
#include "lib/search/harvested.hpp"
#include "lib/search/slice_scratch.hpp"

namespace loki::pipelines::detail {

namespace {
void initialize_ep_results(
    const std::filesystem::path& result_file,
    const std::vector<algorithms::EPChunkConfig>& chunk_cfgs,
    const search::PulsarSearchConfig& base_cfg,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    float total_runtime,
    std::string_view backend) {
    HighFive::File main_h5 = io::detail::open_result_file(
        result_file.string(), HighFive::File::Overwrite);
    main_h5.createAttribute("ep_sweep_version",
                            std::string(LOKI_PRODUCER_VERSION));
    main_h5.createAttribute("backend", std::string(backend));
    main_h5.createAttribute("complete", 0);
    main_h5.createAttribute("param_names", base_cfg.get_param_names());
    main_h5.createAttribute("nchunks", chunk_cfgs.size());
    main_h5.createAttribute("f_min", base_cfg.get_f_min());
    main_h5.createAttribute("f_max", base_cfg.get_f_max());
    main_h5.createAttribute("tobs", base_cfg.get_tobs());
    main_h5.createAttribute("tsamp", base_cfg.get_tsamp());
    main_h5.createAttribute("nsamps", base_cfg.get_nsamps());
    main_h5.createAttribute("snr_min", base_cfg.get_snr_min());
    main_h5.createAttribute("target_snr", base_cfg.get_target_snr());
    main_h5.createAttribute("min_pd", min_pd);
    main_h5.createAttribute("poly_basis", std::string(poly_basis));
    main_h5.createAttribute("ref_ducy", ref_ducy);
    main_h5.createAttribute("total_runtime", total_runtime);
    main_h5.createAttribute("region_growth_factor",
                            base_cfg.get_region_growth_factor());
    // Duty-cycle resolution of the grid: eta / nbins turns in every region.
    main_h5.createAttribute("phase_tolerance",
                            base_cfg.get_eta() /
                                static_cast<double>(base_cfg.get_nbins()));

    auto main_chunks_group = main_h5.createGroup("chunks");
    const SizeType nchunks = chunk_cfgs.size();
    double total_trials    = 0.0;

    for (SizeType i = 0; i < nchunks; ++i) {
        const auto& chunk              = chunk_cfgs[i];
        const std::string chunk_prefix = fmt::format("chunk_{:04d}", i);
        auto chunk_group    = main_chunks_group.createGroup(chunk_prefix);
        const auto widths   = chunk.cfg.get_scoring_widths();
        double chunk_leaves = static_cast<double>(chunk.ncoords);
        for (const float b : chunk.branching_pattern) {
            chunk_leaves *= static_cast<double>(b);
        }
        const double chunk_trials = chunk_leaves *
                                    static_cast<double>(chunk.cfg.get_nbins()) *
                                    static_cast<double>(widths.size());
        total_trials += chunk_trials;

        chunk_group.createAttribute("chunk_id", i);
        chunk_group.createAttribute("nominal_f_start", chunk.nominal_f_start);
        chunk_group.createAttribute("nominal_f_end", chunk.nominal_f_end);
        chunk_group.createAttribute("actual_f_start", chunk.actual_f_start);
        chunk_group.createAttribute("actual_f_end", chunk.actual_f_end);
        chunk_group.createAttribute("nbins", chunk.cfg.get_nbins());
        chunk_group.createAttribute("eta", chunk.cfg.get_eta());
        chunk_group.createAttribute("max_sugg", chunk.max_sugg);
        chunk_group.createAttribute("branch_max", chunk.branch_max);
        chunk_group.createAttribute("peak_complexity", chunk.peak_complexity);
        chunk_group.createAttribute("pd", chunk.pd);
        chunk_group.createAttribute("pd_se", chunk.pd_se);
        chunk_group.createAttribute("chunk_memory_gb", chunk.chunk_memory_gb);
        chunk_group.createAttribute("nsegments", chunk.nsegments);
        chunk_group.createAttribute("n_trials", chunk_trials);

        chunk_group.createDataSet("threshold_scheme", chunk.threshold_scheme);
        chunk_group.createDataSet("scoring_widths", widths);
        chunk_group.createDataSet("branching_pattern", chunk.branching_pattern);
        // The parameter box of the chunk, in param_names order, [min, max]
        // per parameter. It applies at the pruning's reference segment, so a
        // leaf reported at the midpoint can lie outside it (outside_prior).
        std::vector<double> limits;
        for (const auto& limit : chunk.cfg.get_param_limits()) {
            limits.push_back(limit.min);
            limits.push_back(limit.max);
        }
        chunk_group
            .createDataSet("param_limits",
                           HighFive::DataSpace({limits.size() / 2, 2}),
                           HighFive::create_datatype<double>())
            .write_raw(limits.data());
    }
    main_h5.createAttribute("n_trials", total_trials);
    main_h5.createAttribute("total_pruning_gflops", 0.0);
}

/// The merged file of merge_ep_sweep_results(), written in place.
double merge_chunks(const std::filesystem::path& tmp_dir,
                    const std::filesystem::path& result_file,
                    const std::vector<algorithms::EPChunkConfig>& chunk_cfgs,
                    const search::PulsarSearchConfig& base_cfg,
                    float min_pd,
                    std::string_view poly_basis,
                    float ref_ducy,
                    float total_runtime,
                    bool copy_rfi_config) {
    initialize_ep_results(result_file, chunk_cfgs, base_cfg, min_pd, poly_basis,
                          ref_ducy, total_runtime, "cpu");
    HighFive::File main_h5 = io::detail::open_result_file(
        result_file.string(), HighFive::File::ReadWrite);
    double accumulated_flops = 0.0;
    for (SizeType i = 0; i < chunk_cfgs.size(); ++i) {
        const auto& chunk              = chunk_cfgs[i];
        const std::string chunk_prefix = fmt::format("chunk_{:04d}", i);
        auto chunk_group = main_h5.getGroup("chunks/" + chunk_prefix);
        const auto chunk_result_file =
            tmp_dir / fmt::format("{}_pruning_nstages_{}_results.h5",
                                  chunk_prefix, chunk.nsegments);

        if (std::filesystem::exists(chunk_result_file)) {
            HighFive::File const chunk_h5(chunk_result_file.string(),
                                          HighFive::File::ReadOnly);
            // The chunk's RFI control, with its own harvest scheme.
            if (copy_rfi_config && chunk_h5.exist("rfi_config")) {
                if (H5Ocopy(chunk_h5.getId(), "rfi_config", chunk_group.getId(),
                            "rfi_config", H5P_DEFAULT, H5P_DEFAULT) < 0) {
                    throw std::runtime_error(fmt::format(
                        "EPFreqSweep: failed to copy rfi_config for chunk {}",
                        i));
                }
            }
            if (chunk_h5.exist("runs")) {
                HighFive::Group const chunk_runs = chunk_h5.getGroup("runs");
                HighFive::Group const dst_runs =
                    chunk_group.createGroup("runs");
                for (const auto& run_name : chunk_runs.listObjectNames()) {
                    auto const run_grp = chunk_runs.getGroup(run_name);
                    if (run_grp.hasAttribute("total_pruning_gflops")) {
                        double run_gflops{};
                        run_grp.getAttribute("total_pruning_gflops")
                            .read(run_gflops);
                        accumulated_flops += run_gflops;
                    }
                    herr_t const status = H5Ocopy(
                        chunk_runs.getId(), run_name.c_str(), dst_runs.getId(),
                        run_name.c_str(), H5P_DEFAULT, H5P_DEFAULT);
                    if (status < 0) {
                        throw std::runtime_error(fmt::format(
                            "EPFreqSweep: failed to copy run '{}' for chunk {}",
                            run_name, i));
                    }
                }
            }
        }
    }

    if (copy_rfi_config) {
        search::write_harvested(main_h5);
    }
    main_h5.getAttribute("total_pruning_gflops").write(accumulated_flops);
    main_h5.getAttribute("complete").write(1);
    main_h5.flush(); // closing the file does not report a failed write
    return accumulated_flops;
}
} // namespace

double
merge_ep_sweep_results(const std::filesystem::path& tmp_dir,
                       const std::filesystem::path& result_file,
                       const std::vector<algorithms::EPChunkConfig>& chunk_cfgs,
                       const search::PulsarSearchConfig& base_cfg,
                       float min_pd,
                       std::string_view poly_basis,
                       float ref_ducy,
                       float total_runtime,
                       bool copy_rfi_config) {
    // Merged under another name, so that @p result_file is always complete.
    const auto partial = std::filesystem::path(result_file) += ".partial";
    try {
        const double flops =
            merge_chunks(tmp_dir, partial, chunk_cfgs, base_cfg, min_pd,
                         poly_basis, ref_ducy, total_runtime, copy_rfi_config);
        std::filesystem::rename(partial, result_file);
        return flops;
    } catch (...) {
        std::error_code error;
        std::filesystem::remove(partial, error);
        throw;
    }
}

EPSweepWriter::EPSweepWriter(
    const std::filesystem::path& result_file,
    const std::vector<algorithms::EPChunkConfig>& chunks,
    const search::PulsarSearchConfig& cfg,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy,
    std::optional<search::detail::LeafReductionSpec> reduction,
    std::span<const algorithms::PruneRFIConfig> rfi_configs)
    : m_file(result_file),
      m_partial_file(std::filesystem::path(result_file) += ".partial"),
      m_nchunks(chunks.size()) {
    if (reduction) {
        for (const auto& chunk : chunks) {
            auto spec  = *reduction;
            spec.nbins = static_cast<std::uint32_t>(chunk.cfg.get_nbins());
            m_reductions.push_back(spec);
        }
    }
    initialize_ep_results(m_partial_file, chunks, cfg, min_pd, poly_basis,
                          ref_ducy, 0.0F, "cuda");
    if (!rfi_configs.empty()) {
        if (rfi_configs.size() != chunks.size()) {
            throw std::invalid_argument(
                "EP writer: one RFI configuration per chunk is required");
        }
        m_rfi_active = rfi_configs.front().is_active();
    }
    if (m_rfi_active) {
        // The chunk's RFI control, with its own harvest scheme, as the CPU
        // sweep's merge copies it.
        HighFive::File file = io::detail::open_result_file(
            m_partial_file.string(), HighFive::File::ReadWrite);
        for (SizeType i = 0; i < chunks.size(); ++i) {
            auto rfi = file.createGroup(
                fmt::format("chunks/chunk_{:04d}/rfi_config", i));
            search::write_rfi_config(rfi, rfi_configs[i]);
        }
    }
    m_thread = std::thread([this] { run(); });
}

EPSweepWriter::EPSweepWriter(
    const std::filesystem::path& result_file,
    const std::vector<algorithms::EPChunkConfig>& chunks,
    const search::PulsarSearchConfig& cfg,
    float min_pd,
    std::string_view poly_basis,
    float ref_ducy)
    : EPSweepWriter(result_file,
                    chunks,
                    cfg,
                    min_pd,
                    poly_basis,
                    ref_ducy,
                    std::nullopt) {}

EPSweepWriter::~EPSweepWriter() {
    {
        const std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_ready.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
    if (!m_published) {
        std::error_code error;
        std::filesystem::remove(m_partial_file, error);
    }
}

void EPSweepWriter::submit(EPResultPayload payload) {
    std::unique_lock lock(m_mutex);
    m_ready.wait(lock, [this] { return !m_pending || m_error || m_stopping; });
    if (m_error) {
        std::rethrow_exception(m_error);
    }
    if (m_stopping) {
        throw std::logic_error("EP writer already finished");
    }
    m_pending = std::move(payload);
    m_ready.notify_all();
}

void EPSweepWriter::run() {
    try {
        while (true) {
            EPResultPayload payload;
            {
                std::unique_lock lock(m_mutex);
                m_ready.wait(lock, [this] { return m_pending || m_stopping; });
                if (!m_pending) {
                    return;
                }
                payload = std::move(*m_pending);
                m_pending.reset();
            }
            m_ready.notify_all();
            if (payload.chunk_id >= m_nchunks) {
                throw std::invalid_argument("EP writer: invalid chunk id");
            }
            search::PruneResultWriter writer(
                m_partial_file, search::PruneResultWriter::Mode::kAppend,
                fmt::format("chunks/chunk_{:04d}", payload.chunk_id));
            const auto* reduction = m_reductions.empty()
                                        ? nullptr
                                        : &m_reductions[payload.chunk_id];
            if (payload.scratch) {
                search::detail::log_scratch_volume(*payload.scratch,
                                                   payload.run_name);
                writer.write_run_results(
                    payload.run_name, payload.snail_scheme, *payload.scratch,
                    payload.gflops, payload.nparams, payload.stats, reduction);
            } else {
                writer.write_run_results(
                    payload.run_name, payload.snail_scheme,
                    {std::span<double>(payload.leaves), {}},
                    {std::span<float>(payload.scores), {}},
                    {std::span<float>(payload.scores_ep), {}}, payload.gflops,
                    payload.scores.size(), payload.nparams, payload.stats,
                    payload.widths, reduction);
            }
            std::visit(
                [&]<typename H>(const H& harvest) {
                    if constexpr (!std::is_same_v<H, std::monostate>) {
                        writer.write_run_harvest(payload.run_name, harvest,
                                                 payload.nparams,
                                                 payload.n_harvested_total);
                    }
                },
                payload.harvest);
            m_gflops += payload.gflops;
        }
    } catch (...) {
        {
            const std::lock_guard lock(m_mutex);
            m_error = std::current_exception();
        }
        m_ready.notify_all();
    }
}

double EPSweepWriter::finish(float runtime) {
    if (m_finished) {
        throw std::logic_error("EP writer already finished");
    }
    m_finished = true;
    {
        const std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_ready.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
    if (m_error) {
        std::rethrow_exception(m_error);
    }
    {
        HighFive::File file = io::detail::open_result_file(
            m_partial_file.string(), HighFive::File::ReadWrite);
        file.getAttribute("total_runtime").write(runtime);
        file.getAttribute("total_pruning_gflops").write(m_gflops);
        if (m_rfi_active) {
            search::write_harvested(file);
        }
        file.getAttribute("complete").write(1);
        file.flush(); // closing the file does not report a failed write
    }
    std::filesystem::rename(m_partial_file, m_file);
    m_published = true;
    return m_gflops;
}

void check_ep_group_budget(const algorithms::detail::EPChunkGroup& group,
                           double total_gb,
                           double limit_gb,
                           int n_workers) {
    if (total_gb > limit_gb) {
        throw std::runtime_error(fmt::format(
            "EPFreqSweep: chunks {}..{} need {:.2f} GB ({} workers), more "
            "than the limit {:.2f} GB. Re-plan (stale plan cache?).",
            group.begin, group.end - 1, total_gb, n_workers, limit_gb));
    }
}

void check_ep_workspace_vs_model(const algorithms::detail::EPChunkGroup& group,
                                 double actual_bytes,
                                 double model_bytes) {
    // get_memory_usage_gib() is a float: allow its rounding.
    constexpr double kRelTol = 1.0e-5;
    if (actual_bytes > model_bytes * (1.0 + kRelTol)) {
        throw std::logic_error(fmt::format(
            "EPFreqSweep: workspace for chunks {}..{} uses {:.0f} bytes, "
            "more than the memory model's {:.0f} (model drift)",
            group.begin, group.end - 1, actual_bytes, model_bytes));
    }
}

void check_ep_shared_vs_model(SizeType actual_bytes, SizeType model_bytes) {
    if (actual_bytes > model_bytes) {
        throw std::logic_error(fmt::format(
            "EPFreqSweep: shared FFA buffers use {} bytes, more than the "
            "memory model's {} (model drift)",
            actual_bytes, model_bytes));
    }
}

} // namespace loki::pipelines::detail

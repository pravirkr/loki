#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "loki/algorithms/prune_rfi.hpp"
#include "loki/loki.hpp"

#include "bindings/bind.hpp"
#include "loki_templates.hpp"
#include "pybind_utils.hpp"

namespace loki {
using algorithms::EPChunkConfig;
using algorithms::EPChunkStats;
using algorithms::EPRegionStats;
using pipelines::EPFreqSweep;
using search::PulsarSearchConfig;

namespace py = pybind11;

void bind_prune(py::module_& m) {
    auto m_prune = m.def_submodule("prune", "Pruning submodule");

    // EP submodule
    py::class_<algorithms::InjectionTruth>(
        m_prune, "InjectionTruth",
        "Truth ephemeris for per-level EP injection tracking.")
        .def(py::init<>())
        .def_readwrite("freq", &algorithms::InjectionTruth::freq)
        .def_readwrite("t_ref", &algorithms::InjectionTruth::t_ref)
        .def_readwrite("snr", &algorithms::InjectionTruth::snr)
        .def_readwrite("ducy", &algorithms::InjectionTruth::ducy)
        .def_readwrite("vel", &algorithms::InjectionTruth::vel)
        .def_readwrite("acc", &algorithms::InjectionTruth::acc)
        .def_readwrite("jerk", &algorithms::InjectionTruth::jerk)
        .def_readwrite("snap", &algorithms::InjectionTruth::snap)
        .def_readwrite("crackle", &algorithms::InjectionTruth::crackle)
        .def_readwrite("circular", &algorithms::InjectionTruth::circular)
        .def_readwrite("p_orb", &algorithms::InjectionTruth::p_orb)
        .def_readwrite("x_orb", &algorithms::InjectionTruth::x_orb)
        .def_readwrite("psi", &algorithms::InjectionTruth::psi)
        .def_readwrite("cell_tol", &algorithms::InjectionTruth::cell_tol)
        .def_static("circular_x_orb",
                    &algorithms::InjectionTruth::circular_x_orb,
                    py::arg("p_orb"), py::arg("m_c"), py::arg("m_p") = 1.4,
                    py::arg("sin_i") = 1.0);

    bind_prune_rfi(m_prune);
    bind_ep_multi_pass<float>(m_prune, "EPMultiPassTime");
    bind_ep_multi_pass<ComplexType>(m_prune, "EPMultiPassFourier");

    py::class_<EPChunkConfig>(m_prune, "EPChunkConfig")
        .def_readonly("cfg", &EPChunkConfig::cfg)
        .def_readonly("threshold_scheme", &EPChunkConfig::threshold_scheme)
        .def_readonly("branching_pattern", &EPChunkConfig::branching_pattern)
        .def_readonly("max_sugg", &EPChunkConfig::max_sugg)
        .def_readonly("branch_max", &EPChunkConfig::branch_max)
        .def_readonly("batch_size", &EPChunkConfig::batch_size)
        .def_readonly("predicted_peak", &EPChunkConfig::predicted_peak)
        .def_readonly("predicted_live", &EPChunkConfig::predicted_live)
        .def_readonly("nominal_f_start", &EPChunkConfig::nominal_f_start)
        .def_readonly("nominal_f_end", &EPChunkConfig::nominal_f_end)
        .def_readonly("actual_f_start", &EPChunkConfig::actual_f_start)
        .def_readonly("actual_f_end", &EPChunkConfig::actual_f_end)
        .def_readonly("peak_complexity", &EPChunkConfig::peak_complexity)
        .def_readonly("pd", &EPChunkConfig::pd)
        .def_readonly("pd_se", &EPChunkConfig::pd_se)
        .def_readonly("chunk_memory_gb", &EPChunkConfig::chunk_memory_gb,
                      "Memory (GB) of this chunk run alone. The sweep peak, "
                      "with the shared FFA buffers grown across chunks, is "
                      "EPRegionStats.max_memory_gb.")
        .def_readonly("nsegments", &EPChunkConfig::nsegments)
        .def_readonly("ncoords", &EPChunkConfig::ncoords)
        .def_readonly("buffer_size", &EPChunkConfig::buffer_size)
        .def_readonly("coord_size", &EPChunkConfig::coord_size)
        .def_readonly("fold_size", &EPChunkConfig::fold_size)
        .def_readonly("ffa_transient_bytes",
                      &EPChunkConfig::ffa_transient_bytes,
                      "Transient FFA scratch of this chunk (bytes): the "
                      "brute-fold tables on CUDA, the Fourier phase-step "
                      "table on the CPU. Counted in the sweep peak.")
        .def_readonly("seed_slice_edges", &EPChunkConfig::seed_slice_edges,
                      "Frequency-cell edges of the seed slices each run "
                      "prunes in turn; empty for one slice.")
        .def_readonly("held_final_leaves", &EPChunkConfig::held_final_leaves,
                      "Forecast final leaves a CPU worker holds between a "
                      "run's seed slices (zero for one slice).");

    py::class_<EPChunkStats>(m_prune, "EPChunkStats")
        .def_readonly("chunk_id", &EPChunkStats::chunk_id)
        .def_readonly("nominal_f_start", &EPChunkStats::nominal_f_start)
        .def_readonly("nominal_f_end", &EPChunkStats::nominal_f_end)
        .def_readonly("actual_f_start", &EPChunkStats::actual_f_start)
        .def_readonly("actual_f_end", &EPChunkStats::actual_f_end)
        .def_readonly("nominal_width", &EPChunkStats::nominal_width)
        .def_readonly("actual_width", &EPChunkStats::actual_width)
        .def_readonly("nbins", &EPChunkStats::nbins)
        .def_readonly("eta", &EPChunkStats::eta)
        .def_readonly("ncoords", &EPChunkStats::ncoords)
        .def_readonly("max_sugg", &EPChunkStats::max_sugg)
        .def_readonly("branch_max", &EPChunkStats::branch_max)
        .def_readonly("batch_size", &EPChunkStats::batch_size)
        .def_readonly("predicted_peak", &EPChunkStats::predicted_peak)
        .def_readonly("predicted_live", &EPChunkStats::predicted_live)
        .def_readonly("peak_complexity", &EPChunkStats::peak_complexity)
        .def_readonly("pd", &EPChunkStats::pd)
        .def_readonly("pd_se", &EPChunkStats::pd_se)
        .def_readonly("memory_gb", &EPChunkStats::memory_gb,
                      "Memory (GB) of this chunk run alone: its workers, its "
                      "own shared FFA buffers and the input series.")
        .def_readonly("overlap_fraction", &EPChunkStats::overlap_fraction)
        .def_readonly("n_seed_slices", &EPChunkStats::n_seed_slices)
        .def_readonly("forecast_leaves", &EPChunkStats::forecast_leaves)
        .def_readonly("estimated_search_s", &EPChunkStats::estimated_search_s);

    py::class_<EPRegionStats>(m_prune, "EPRegionStats")
        .def_property_readonly("max_sugg", &EPRegionStats::get_max_sugg)
        .def_property_readonly("max_ncoords", &EPRegionStats::get_max_ncoords)
        .def_property_readonly("max_branch_max",
                               &EPRegionStats::get_max_branch_max)
        .def_property_readonly("max_memory_gb",
                               &EPRegionStats::get_max_memory_gb,
                               "Peak memory (GB) of the whole sweep, with the "
                               "shared FFA buffers grown to their largest "
                               "size. This is the value checked against the "
                               "memory limit.")
        .def_property_readonly(
            "memory_limit_gb", &EPRegionStats::get_memory_limit_gb,
            "Limit the plan was fitted to, before the unmodelled reserve. "
            "On CUDA this is the smaller of max_process_memory_gb and the "
            "free device memory less a fixed reserve.")
        .def_property_readonly("max_buffer_size",
                               &EPRegionStats::get_max_buffer_size)
        .def_property_readonly("max_coord_size",
                               &EPRegionStats::get_max_coord_size)
        .def_property_readonly("max_fold_size",
                               &EPRegionStats::get_max_fold_size)
        .def_property_readonly("nchunks", &EPRegionStats::get_nchunks)
        .def_property_readonly("chunk_stats", &EPRegionStats::get_chunk_stats)
        .def_property_readonly("total_forecast_leaves",
                               &EPRegionStats::get_total_forecast_leaves)
        .def_property_readonly("estimated_search_s",
                               &EPRegionStats::get_estimated_search_s);

    bind_ep_region_planner<float>(m_prune, "EPRegionPlannerTime");
    bind_ep_region_planner<ComplexType>(m_prune, "EPRegionPlannerFourier");

    py::class_<EPFreqSweep>(m_prune, "EPFreqSweep")
        .def(py::init(
                 [](const PulsarSearchConfig& cfg, bool show_progress,
                    float min_pd, std::string_view poly_basis, float ref_ducy,
                    const algorithms::PruneRFIConfig& rfi_config,
                    const std::optional<std::filesystem::path>& plan_cache_file,
                    std::optional<SizeType> n_runs,
                    const std::optional<std::vector<SizeType>>& ref_segs,
                    std::string_view backend, int device,
                    const std::optional<search::CandidateOptions>& candidates) {
                     const auto exec = make_exec(backend, device);
                     // Planning runs a threshold search per region.
                     return long_call([&] {
                         if (candidates) {
                             return std::make_unique<EPFreqSweep>(
                                 cfg, *candidates, show_progress, min_pd,
                                 poly_basis, ref_ducy, rfi_config,
                                 plan_cache_file, n_runs, ref_segs, exec);
                         }
                         return std::make_unique<EPFreqSweep>(
                             cfg, show_progress, min_pd, poly_basis, ref_ducy,
                             rfi_config, plan_cache_file, n_runs, ref_segs,
                             exec);
                     });
                 }),
             py::arg("cfg"), py::arg("show_progress") = true,
             py::arg("min_pd") = 0.1F, py::arg("poly_basis") = "taylor",
             py::arg("ref_ducy")        = 0.1F,
             py::arg("rfi_config")      = algorithms::PruneRFIConfig(),
             py::arg("plan_cache_file") = std::nullopt,
             py::arg("n_runs")          = std::nullopt,
             py::arg("ref_segs")        = std::nullopt, py::kw_only(),
             py::arg("backend") = "cpu", py::arg("device") = 0,
             py::arg("candidates") = std::nullopt)
        .def(py::init(
                 [](const PulsarSearchConfig& cfg,
                    const search::CandidateOptions& candidates,
                    bool show_progress, float min_pd,
                    std::string_view poly_basis, float ref_ducy,
                    const algorithms::PruneRFIConfig& rfi_config,
                    const std::optional<std::filesystem::path>& plan_cache_file,
                    std::optional<SizeType> n_runs,
                    const std::optional<std::vector<SizeType>>& ref_segs,
                    std::string_view backend, int device) {
                     const auto exec = make_exec(backend, device);
                     return long_call([&] {
                         return std::make_unique<EPFreqSweep>(
                             cfg, candidates, show_progress, min_pd, poly_basis,
                             ref_ducy, rfi_config, plan_cache_file, n_runs,
                             ref_segs, exec);
                     });
                 }),
             py::arg("cfg"), py::arg("candidates"),
             py::arg("show_progress") = true, py::arg("min_pd") = 0.1F,
             py::arg("poly_basis") = "taylor", py::arg("ref_ducy") = 0.1F,
             py::arg("rfi_config")      = algorithms::PruneRFIConfig(),
             py::arg("plan_cache_file") = std::nullopt,
             py::arg("n_runs")          = std::nullopt,
             py::arg("ref_segs")        = std::nullopt, py::kw_only(),
             py::arg("backend") = "cpu", py::arg("device") = 0)
        .def(
            "execute",
            [](EPFreqSweep& self, const PyArrayT<float>& ts_e,
               const PyArrayT<float>& ts_v, const std::string& outdir,
               const std::string& file_prefix,
               const io::ObservationMetadata& observation) {
                const auto ts_e_span = to_span<const float>(ts_e);
                const auto ts_v_span = to_span<const float>(ts_v);
                long_call([&] {
                    self.execute(ts_e_span, ts_v_span, outdir, file_prefix,
                                 observation);
                });
            },
            py::arg("ts_e"), py::arg("ts_v"), py::arg("outdir") = "./",
            py::arg("file_prefix") = "test", py::kw_only(),
            py::arg("observation") = io::ObservationMetadata{})
        .def(
            "execute",
            [](EPFreqSweep& self, const io::SearchSeries& series,
               const std::string& outdir, const std::string& file_prefix,
               const io::ObservationMetadata& observation) {
                long_call([&] {
                    self.execute(series, outdir, file_prefix, observation);
                });
            },
            py::arg("series"), py::arg("outdir") = "./",
            py::arg("file_prefix") = "test", py::kw_only(),
            py::arg("observation") = io::ObservationMetadata{})
        .def("set_injection_truth", &EPFreqSweep::set_injection_truth,
             py::arg("truth"))
        .def_static(
            "publish_candidates", &EPFreqSweep::publish_candidates,
            py::arg("spool"), py::arg("output"), py::kw_only(),
            py::arg("candidates")  = search::CandidateOptions::ep_defaults(),
            py::arg("observation") = io::ObservationMetadata{},
            py::arg("snr_min")     = std::nullopt, py::call_guard<LongCall>());
}

} // namespace loki

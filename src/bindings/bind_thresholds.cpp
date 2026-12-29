#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "loki/loki.hpp"

#include "bindings/bind.hpp"
#include "pybind_utils.hpp"

namespace loki {

namespace py = pybind11;

namespace {

py::dict solution_to_dict(detection::SchemeSolution sol) {
    py::dict out;
    out["thresholds"]        = as_pyarray(std::move(sol.thresholds));
    out["pd"]                = sol.pd;
    out["pd_se"]             = sol.pd_se;
    out["pd_trials"]         = sol.pd_trials;
    out["c"]                 = sol.c;
    out["cost"]              = sol.cost;
    out["eval_states"]       = as_pyarray(std::move(sol.eval_states));
    out["zscores"]           = as_pyarray(std::move(sol.zscores));
    out["search_thresholds"] = as_pyarray(std::move(sol.search_thresholds));
    out["search_pd"]         = sol.search_pd;
    out["search_c"]          = sol.search_c;
    py::dict diag;
    for (const auto& [name, value] : sol.diagnostics) {
        diag[py::str(name)] = value;
    }
    out["diagnostics"] = std::move(diag);
    out["delivery"]    = detection::delivery_to_string(sol.delivery);
    out["min_pd"]      = sol.min_pd;
    out["w_terminal"]  = sol.w_terminal;
    return out;
}

std::optional<detection::DoubleProfileSpec>
parse_double_profile(const py::object& obj) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    if (py::isinstance<py::dict>(obj)) {
        const auto d = obj.cast<py::dict>();
        detection::DoubleProfileSpec spec{};
        for (const auto& item : d) {
            const auto key = item.first.cast<std::string>();
            const auto val = item.second.cast<float>();
            if (key == "sep") {
                spec.sep = val;
            } else if (key == "amp_ratio") {
                spec.amp_ratio = val;
            } else if (key == "ducy1") {
                spec.ducy1 = val;
            } else if (key == "ducy2") {
                spec.ducy2 = val;
            } else {
                throw py::value_error(
                    "double_profile: unknown key '" + key +
                    "' (expected sep, amp_ratio, ducy1, ducy2)");
            }
        }
        return spec;
    }
    if (py::isinstance<py::sequence>(obj) && !py::isinstance<py::str>(obj) &&
        !py::isinstance<py::bytes>(obj)) {
        const auto seq = obj.cast<py::sequence>();
        if (py::len(seq) != 4) {
            throw py::value_error(
                "double_profile sequence must have 4 elements "
                "(sep, amp_ratio, ducy1, ducy2)");
        }
        return detection::DoubleProfileSpec{
            .sep       = seq[0].cast<float>(),
            .amp_ratio = seq[1].cast<float>(),
            .ducy1     = seq[2].cast<float>(),
            .ducy2     = seq[3].cast<float>(),
        };
    }
    throw py::type_error(
        "double_profile must be None, a 4-tuple (sep, amp_ratio, ducy1, "
        "ducy2), or a dict");
}

/// One value per stage. A 2-D array would be read as a longer schedule.
std::span<const float> stage_span(const PyArrayT<float>& arr,
                                  const char* name) {
    if (arr.ndim() != 1) {
        throw py::value_error(std::string(name) + " must be one-dimensional");
    }
    return to_span<const float>(arr);
}

/// (ntrials, margin, step, max_block, min_block)
using PassTuple = std::tuple<SizeType, float, float, SizeType, SizeType>;

detection::DescentOptions
make_descent_options(std::string_view pd_policy,
                     double fap,
                     float final_threshold,
                     const std::vector<PassTuple>& passes,
                     SizeType nsignal,
                     std::vector<float> start,
                     bool start_zscores) {
    detection::DescentOptions options{
        .pd_policy       = detection::pd_policy_from_string(pd_policy),
        .fap             = fap,
        .final_threshold = final_threshold,
        .nsignal         = nsignal,
        .start           = std::move(start),
        .start_zscores   = start_zscores};
    options.passes.reserve(passes.size());
    for (const auto& [n, margin, step, max_block, min_block] : passes) {
        options.passes.push_back({n, margin, step, max_block, min_block});
    }
    return options;
}

} // namespace

void bind_thresholds(py::module_& m) {
    auto m_thresholds = m.def_submodule("thresholds", "Thresholds submodule");
    using detection::DescentOptions;
    using detection::DynamicThresholdScheme;

    PYBIND11_NUMPY_DTYPE(detection::State, success_h0, success_h1, complexity,
                         complexity_cumul, success_h1_cumul, nbranches,
                         threshold, cost, is_empty);
    py::class_<DescentOptions>(
        m_thresholds, "DescentOptions",
        "Settings of DynamicThresholdScheme's descent.\n\n"
        "pd_policy: 'pin' holds Pd at min_pd, 'free' lets it settle above.\n"
        "fap, final_threshold: floor of the last threshold, as a false-alarm "
        "probability per final trial or as an S/N (0: none).\n"
        "passes: (ntrials, margin, step, max_block, min_block) per pass; "
        "empty for the default plan.\n"
        "nsignal: trials of the signal sample the moves count Pd on.\n"
        "start: the schedule to start from, or with start_zscores the "
        "'zscores' of another solution.")
        .def(py::init(&make_descent_options), py::kw_only(),
             py::arg("pd_policy") = "pin", py::arg("fap") = 0.0,
             py::arg("final_threshold") = 0.0F,
             py::arg("passes")          = std::vector<PassTuple>{},
             py::arg("nsignal")         = DescentOptions{}.nsignal,
             py::arg("start")           = std::vector<float>{},
             py::arg("start_zscores")   = false)
        .def_property_readonly("pd_policy",
                               [](const DescentOptions& self) {
                                   return detection::pd_policy_to_string(
                                       self.pd_policy);
                               })
        .def_readonly("fap", &DescentOptions::fap)
        .def_readonly("final_threshold", &DescentOptions::final_threshold)
        .def_property_readonly("passes",
                               [](const DescentOptions& self) {
                                   std::vector<PassTuple> out;
                                   out.reserve(self.passes.size());
                                   for (const auto& p : self.passes) {
                                       out.emplace_back(p.ntrials, p.margin,
                                                        p.step, p.max_block,
                                                        p.min_block);
                                   }
                                   return out;
                               })
        .def_readonly("nsignal", &DescentOptions::nsignal)
        .def_readonly("start", &DescentOptions::start)
        .def_readonly("start_zscores", &DescentOptions::start_zscores);

    py::class_<DynamicThresholdScheme>(m_thresholds, "DynamicThresholdScheme")
        .def(py::init([](const PyArrayT<float>& branching_pattern,
                         float ref_ducy, SizeType nbins, float snr_final,
                         float ducy_max, float wtsp, float min_pd,
                         float w_terminal, const ScoreModeArg& score_mode,
                         const py::object& double_profile, float wlse_tau_scale,
                         std::vector<float> wlse_priors,
                         const DescentOptions& options,
                         std::optional<uint64_t> seed, std::string_view backend,
                         int device, int nthreads) {
                 const auto pattern =
                     stage_span(branching_pattern, "branching_pattern");
                 const detection::ThresholdProblem problem{
                     .branching_pattern = {pattern.begin(), pattern.end()},
                     .ref_ducy          = ref_ducy,
                     .nbins             = nbins,
                     .snr_final         = snr_final,
                     .ducy_max          = ducy_max,
                     .wtsp              = wtsp,
                     .min_pd            = min_pd,
                     .w_terminal        = w_terminal,
                     .score_mode        = resolve_score_mode(score_mode),
                     .double_profile    = parse_double_profile(double_profile),
                     .wlse_tau_scale    = wlse_tau_scale,
                     .wlse_priors       = std::move(wlse_priors)};
                 const auto exec = make_exec(backend, device, nthreads);
                 return long_call([&] {
                     return std::make_unique<DynamicThresholdScheme>(
                         problem, options, seed, exec);
                 });
             }),
             py::arg("branching_pattern"), py::arg("ref_ducy"), py::kw_only(),
             py::arg("nbins") = 64, py::arg("snr_final") = 8.0F,
             py::arg("ducy_max") = 0.3F, py::arg("wtsp") = 1.0F,
             py::arg("min_pd") = 0.1F, py::arg("w_terminal") = 1.0F,
             py::arg("score_mode")     = ScoreModeArg{"boxcar_glrt"},
             py::arg("double_profile") = py::none(),
             py::arg("wlse_tau_scale") = 1.0F,
             py::arg("wlse_priors")    = std::vector<float>{},
             py::arg("options")        = DescentOptions{},
             py::arg("seed") = py::none(), py::arg("backend") = "cpu",
             py::arg("device") = 0, py::arg("nthreads") = 1,
             "ref_ducy is the reference pulse's full width at a tenth of "
             "maximum (FWTM), in turns: a Gaussian of rms width ref_ducy / "
             "(2 sqrt(2 ln 10)). A pulse of FWHM duty d needs ref_ducy = "
             "sqrt(ln 10 / ln 2) d ~ 1.82 d.")
        .def(
            "solve",
            [](DynamicThresholdScheme& self) {
                auto sol = long_call([&] { return self.solve(); });
                return solution_to_dict(std::move(sol));
            },
            "Designs the schedule: a dict with its thresholds and the Pd and "
            "cost of exactly those thresholds, measured on samples that "
            "influenced no choice.")
        .def(
            "solution",
            [](const DynamicThresholdScheme& self) -> py::object {
                const auto* sol = self.solution();
                if (sol == nullptr) {
                    return py::none();
                }
                return solution_to_dict(*sol);
            },
            "The result of the last solve() (same keys), or None.")
        .def_property_readonly("nstages", &DynamicThresholdScheme::get_nstages)
        .def_property_readonly("branching_pattern",
                               [](const DynamicThresholdScheme& self) {
                                   return as_pyarray(
                                       self.get_branching_pattern());
                               })
        .def_property_readonly("profile",
                               [](const DynamicThresholdScheme& self) {
                                   return as_pyarray(self.get_profile());
                               })
        .def_property_readonly(
            "box_score_widths",
            [](const DynamicThresholdScheme& self) {
                return as_pyarray(self.get_box_score_widths());
            },
            "Boxcar widths of the score, in bins.")
        .def(
            "evaluate",
            [](const DynamicThresholdScheme& self,
               const PyArrayT<float>& thresholds, SizeType ntrials,
               std::optional<uint64_t> seed) {
                const auto span = stage_span(thresholds, "thresholds");
                return as_pyarray(long_call(
                    [&] { return self.evaluate(span, ntrials, seed); }));
            },
            py::arg("thresholds"), py::arg("ntrials"),
            py::arg("seed") = py::none(),
            "Stage states of a fresh simulation of any schedule.")
        .def(
            "simulate_h1_scores",
            [](const DynamicThresholdScheme& self, SizeType ntrials,
               uint64_t seed) {
                const auto nstages =
                    static_cast<py::ssize_t>(self.get_nstages());
                return as_pyarray(long_call([&] {
                           return self.simulate_h1_scores(ntrials, seed);
                       }))
                    .reshape({nstages, static_cast<py::ssize_t>(ntrials)});
            },
            py::arg("ntrials"), py::arg("seed"),
            "Unpruned signal scores of every stage, shape (nstages, ntrials).");

    m_thresholds.def(
        "evaluate_scheme",
        [](const PyArrayT<float>& thresholds,
           const PyArrayT<float>& branching_pattern, float ref_ducy,
           SizeType nbins, SizeType ntrials, float snr_final, float ducy_max,
           float wtsp, std::optional<uint64_t> seed,
           const ScoreModeArg& score_mode, const py::object& double_profile,
           float wlse_tau_scale, const std::vector<float>& wlse_priors) {
            const auto thresholds_span = stage_span(thresholds, "thresholds");
            const auto pattern_span =
                stage_span(branching_pattern, "branching_pattern");
            const auto parsed_mode = resolve_score_mode(score_mode);
            const auto parsed_prof = parse_double_profile(double_profile);
            return as_pyarray(long_call([&] {
                return detection::evaluate_scheme(
                    thresholds_span, pattern_span, ref_ducy, nbins, ntrials,
                    snr_final, ducy_max, wtsp, seed, parsed_mode, parsed_prof,
                    wlse_tau_scale, wlse_priors);
            }));
        },
        py::arg("thresholds"), py::arg("branching_pattern"),
        py::arg("ref_ducy"), py::arg("nbins") = 64, py::arg("ntrials") = 1024,
        py::arg("snr_final") = 8.0F, py::arg("ducy_max") = 0.3F,
        py::arg("wtsp") = 1.0F, py::arg("seed") = py::none(),
        py::arg("score_mode")     = ScoreModeArg{"boxcar_glrt"},
        py::arg("double_profile") = py::none(),
        py::arg("wlse_tau_scale") = 1.0F,
        py::arg("wlse_priors")    = std::vector<float>{},
        R"doc(Monte Carlo of one fixed threshold per stage.

As DynamicThresholdScheme.evaluate, without a scheme: ``thresholds`` and
``branching_pattern`` have one entry per stage, and ``ntrials`` is the number
of trials per stage. Returns one state (a structured array row) per stage.
``seed=None`` draws a random one; a given seed gives the same result for the
same thresholds and ntrials.)doc");
}

} // namespace loki

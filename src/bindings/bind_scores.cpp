#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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
using detection::MatchedFilter;

namespace py = pybind11;

void bind_scores(py::module_& m) {
    auto m_scores = m.def_submodule("scores", "Scores submodule");
    py::enum_<detection::ScoreMode>(
        m_scores, "ScoreMode",
        "Scoring statistic used by FFA, EP, DTS, and refold.")
        .value("BoxcarGlrt", detection::ScoreMode::kBoxcarGlrt)
        .value("DoubleBoxcarGlrt", detection::ScoreMode::kDoubleBoxcarGlrt)
        .value("BoxcarWlseOup4", detection::ScoreMode::kBoxcarWlseOup4)
        .value("BoxcarWlseUsh6", detection::ScoreMode::kBoxcarWlseUsh6);
    m_scores.def(
        "parse_score_mode", &detection::parse_score_mode, py::arg("name"),
        "Parse a score mode name: 'boxcar_glrt', 'double_boxcar_glrt', "
        "'boxcar_wlse_oup4', or 'boxcar_wlse_ush6'.");
    m_scores.def("is_wlse_score_mode", &detection::is_wlse_score_mode,
                 py::arg("mode"),
                 "Return True if mode is a WLSE EP pruning statistic.");
    m_scores.def(
        "score_mode_to_string",
        [](detection::ScoreMode mode) {
            return std::string(detection::to_string(mode));
        },
        py::arg("mode"), "Canonical string name of a ScoreMode.");
    py::class_<MatchedFilter>(m_scores, "MatchedFilter")
        .def(py::init(
                 [](const py::array_t<size_t, py::array::c_style>& widths_arr,
                    size_t nprofiles, size_t nbins, const std::string& shape) {
                     auto widths = widths_arr.cast<std::vector<size_t>>();
                     return MatchedFilter(widths, nprofiles, nbins, shape);
                 }),
             py::arg("widths_arr"), py::arg("nprofiles"), py::arg("nbins"),
             py::arg("shape") = "boxcar")
        .def_property_readonly("ntemplates", &MatchedFilter::get_ntemplates)
        .def_property_readonly("nbins", &MatchedFilter::get_nbins)
        .def_property_readonly(
            "templates",
            [](MatchedFilter& mf) {
                return as_pyarray(mf.get_templates())
                    .reshape({mf.get_ntemplates(), mf.get_nbins()});
            })
        .def(
            "compute",
            [](MatchedFilter& self, const PyArrayT<float>& arr) {
                if (arr.ndim() != 1 && arr.ndim() != 2) {
                    throw std::runtime_error(
                        "Input array must be (nprofiles, nbins), or (nbins,) "
                        "for one profile");
                }
                const auto nprofiles =
                    arr.ndim() == 2 ? arr.shape(0) : py::ssize_t{1};
                PyArrayT<float> snr({nprofiles, static_cast<py::ssize_t>(
                                                    self.get_ntemplates())});
                const auto in  = to_span<const float>(arr);
                const auto out = to_span<float>(snr);
                long_call([&] { self.compute(in, out); });
                return snr;
            },
            py::arg("arr"),
            "Maximum over phase of each profile's circular convolution with "
            "each template, shape (nprofiles, ntemplates). arr holds the "
            "profiles the filter was built for, (nprofiles, nbins).");
    m_scores.def(
        "generate_box_width_trials",
        [](SizeType nbins, double ducy_max, double wtsp) {
            const auto trials =
                detection::generate_box_width_trials(nbins, ducy_max, wtsp);
            return as_pyarray_ref(trials);
        },
        py::arg("nbins"), py::arg("ducy_max") = 0.2, py::arg("wtsp") = 1.5);

    m_scores.def(
        "snr_boxcar_1d",
        [](const PyArrayT<float>& arr, const PyArrayT<SizeType>& widths,
           float stdnoise) {
            if (arr.ndim() != 1 || widths.ndim() != 1) {
                throw std::runtime_error(
                    "Input array and widths must be 1-dimensional");
            }
            if (arr.size() == 0 || widths.size() == 0) {
                throw std::runtime_error("Input arrays cannot be empty");
            }
            auto out            = PyArrayT<float>(widths.size());
            const auto arr_s    = to_span<const float>(arr);
            const auto widths_s = to_span<const SizeType>(widths);
            const auto out_s    = to_span<float>(out);
            long_call([&] {
                detection::snr_boxcar_1d(arr_s, widths_s, out_s, stdnoise);
            });
            return out;
        },
        py::arg("arr"), py::arg("widths"), py::arg("stdnoise") = 1.0F);
    m_scores.def(
        "snr_boxcar_2d",
        [](const PyArrayT<float>& arr, const PyArrayT<SizeType>& widths,
           float stdnoise, int nthreads, std::string_view backend, int device) {
            if (arr.ndim() != 2 || widths.ndim() != 1) {
                throw std::runtime_error("Input array must be 2-dimensional, "
                                         "widths must be 1-dimensional");
            }
            if (arr.size() == 0 || widths.size() == 0) {
                throw std::runtime_error("Input arrays cannot be empty");
            }
            const auto nprofiles = arr.shape(0);
            const auto nbins     = arr.shape(1);

            auto out            = PyArrayT<float>({nprofiles, widths.size()});
            const auto arr_s    = to_span<const float>(arr);
            const auto widths_s = to_span<const SizeType>(widths);
            const auto out_s    = to_span<float>(out);
            const auto exec     = make_exec(backend, device, nthreads);
            long_call([&] {
                detection::snr_boxcar_2d(arr_s, widths_s, out_s, nprofiles,
                                         nbins, stdnoise, exec);
            });
            return out;
        },
        py::arg("arr"), py::arg("widths"), py::arg("stdnoise") = 1.0F,
        py::arg("nthreads") = 1, py::kw_only(), py::arg("backend") = "cpu",
        py::arg("device") = 0);
    m_scores.def(
        "snr_boxcar_2d_max",
        [](const PyArrayT<float>& arr, const PyArrayT<SizeType>& widths,
           float stdnoise, int nthreads, std::string_view backend, int device) {
            if (arr.ndim() != 2 || widths.ndim() != 1) {
                throw std::runtime_error("Input array must be 2-dimensional, "
                                         "widths must be 1-dimensional");
            }
            if (arr.size() == 0 || widths.size() == 0) {
                throw std::runtime_error("Input arrays cannot be empty");
            }
            const auto nprofiles = arr.shape(0);
            const auto nbins     = arr.shape(1);

            auto out            = PyArrayT<float>(nprofiles);
            const auto arr_s    = to_span<const float>(arr);
            const auto widths_s = to_span<const SizeType>(widths);
            const auto out_s    = to_span<float>(out);
            const auto exec     = make_exec(backend, device, nthreads);
            long_call([&] {
                detection::snr_boxcar_2d_max(arr_s, widths_s, out_s, nprofiles,
                                             nbins, stdnoise, exec);
            });
            return out;
        },
        py::arg("arr"), py::arg("widths"), py::arg("stdnoise") = 1.0F,
        py::arg("nthreads") = 1, py::kw_only(), py::arg("backend") = "cpu",
        py::arg("device") = 0);
    m_scores.def(
        "snr_boxcar_3d",
        [](const PyArrayT<float>& arr, const PyArrayT<SizeType>& widths,
           int nthreads, std::string_view backend, int device) {
            if (arr.ndim() != 3 || arr.shape(1) != 2 || widths.ndim() != 1) {
                throw std::runtime_error(
                    "Input array must have shape (nprofiles, 2, nbins), "
                    "widths must be 1-dimensional");
            }
            if (arr.size() == 0 || widths.size() == 0) {
                throw std::runtime_error("Input arrays cannot be empty");
            }
            const auto nprofiles = arr.shape(0);
            const auto nbins     = arr.shape(2);

            auto out            = PyArrayT<float>({nprofiles, widths.size()});
            const auto arr_s    = to_span<const float>(arr);
            const auto widths_s = to_span<const SizeType>(widths);
            const auto out_s    = to_span<float>(out);
            const auto exec     = make_exec(backend, device, nthreads);
            long_call([&] {
                detection::snr_boxcar_3d(arr_s, widths_s, out_s, nprofiles,
                                         nbins, exec);
            });
            return out;
        },
        py::arg("arr"), py::arg("widths"), py::arg("nthreads") = 1,
        py::kw_only(), py::arg("backend") = "cpu", py::arg("device") = 0);
    m_scores.def(
        "snr_boxcar_3d_max",
        [](const PyArrayT<float>& arr, const PyArrayT<SizeType>& widths,
           int nthreads, std::string_view backend, int device,
           const ScoreModeArg& score_mode, float double_c2) {
            if (arr.ndim() != 3 || arr.shape(1) != 2 || widths.ndim() != 1) {
                throw std::runtime_error(
                    "Input array must have shape (nprofiles, 2, nbins), "
                    "widths must be 1-dimensional");
            }
            if (arr.size() == 0 || widths.size() == 0) {
                throw std::runtime_error("Input arrays cannot be empty");
            }
            const auto nprofiles = arr.shape(0);
            const auto nbins     = arr.shape(2);

            auto out            = PyArrayT<float>(nprofiles);
            const auto mode     = resolve_score_mode(score_mode);
            const auto exec     = make_exec(backend, device, nthreads);
            const auto arr_s    = to_span<const float>(arr);
            const auto widths_s = to_span<const SizeType>(widths);
            const auto out_s    = to_span<float>(out);
            long_call([&] {
                if (mode == detection::ScoreMode::kBoxcarGlrt) {
                    detection::snr_boxcar_3d_max(arr_s, widths_s, out_s,
                                                 nprofiles, nbins, exec);
                } else {
                    detection::snr_boxcar_3d_max(arr_s, widths_s, out_s,
                                                 nprofiles, nbins, mode,
                                                 double_c2, exec);
                }
            });
            return out;
        },
        py::arg("arr"), py::arg("widths"), py::arg("nthreads") = 1,
        py::kw_only(), py::arg("backend") = "cpu", py::arg("device") = 0,
        py::arg("score_mode") = ScoreModeArg{detection::ScoreMode::kBoxcarGlrt},
        py::arg("double_c2")  = 0.0F,
        "Max-over-widths GLRT S/N of (n, 2, nbins) folds. score_mode = "
        "\"double_boxcar_glrt\" adds the double-boxcar branch with penalty "
        "double_c2 (0: none).");
}

} // namespace loki

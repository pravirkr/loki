#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "loki/common/types.hpp"
#include "loki/io/timeseries.hpp"
#include "loki/simulation/modulate.hpp"

namespace loki::simulation {

/**
 * @brief Inject a periodic pulse into Gaussian noise at a target folded SNR.
 *
 * `generate` builds a wrapped pulse CDF, modulates the time axis, and scales
 * the template so the folded boxcar SNR matches `snr`. The returned
 * timeseries stores the sum in `ts_e` and a constant noise variance in `ts_v`.
 */
class PulseSignalConfig {
public:
    PulseSignalConfig(double period,
                      double dt,
                      SizeType nsamps                   = (SizeType{1} << 21U),
                      double snr                        = 100.0,
                      double ducy                       = 0.1,
                      const std::string& mod_type       = "derivative",
                      const ModulatorParams& mod        = {},
                      std::optional<double> mod_tref    = std::nullopt,
                      std::optional<std::uint64_t> seed = std::nullopt);

    ~PulseSignalConfig();
    PulseSignalConfig(const PulseSignalConfig& other);
    PulseSignalConfig& operator=(const PulseSignalConfig& other);
    PulseSignalConfig(PulseSignalConfig&&) noexcept;
    PulseSignalConfig& operator=(PulseSignalConfig&&) noexcept;

    /**
     * @brief Draw one noisy realisation.
     *
     * @param shape One of "boxcar", "gaussian", "von_mises". Width is the FWTM.
     * @param phi0 Pulse centre in phase, wrapped into [0, 1).
     * @param max_iter Damped SNR iterations.
     * @param tol Stop when the folded SNR is within this of the target.
     * @param ducy_max Maximum boxcar duty cycle in (0, 1] for calibration
     * (<= 0 uses all integer widths up to max(0.5, ducy)).
     * @param wtsp Boxcar width spacing factor (>= 1, used when ducy_max > 0).
     */
    [[nodiscard]] io::TimeSeries generate(std::string_view shape = "gaussian",
                                          double phi0            = 0.5,
                                          int max_iter           = 5,
                                          double tol             = 1e-2,
                                          double ducy_max        = 0.0,
                                          double wtsp            = 1.5);

    /// Noise only, with the closed-form standard deviation used by pyloki.
    [[nodiscard]] io::TimeSeries generate_noise();

    /**
     * @brief Inject a clean signal-only pulse into an existing weighted series
     * (@p ts_e, @p ts_v) in place, strictly linear in `snr()`.
     *
     * Adds `scale * template[i] * ts_v[i]` where `ts_v[i] > 0`, calibrated so
     * that the signal-only heteroscedastic GLRT boxcar S/N folded at the exact
     * ephemeris into @p nbins phase bins equals `snr()`. Masked samples
     * (`ts_v[i] == 0`) remain zero. When @p nbins is 0, uses
     * clamp(floor(period / dt), 4, 64). When @p ducy_max <= 0, uses all
     * integer widths up to max(0.5, ducy); otherwise uses
     * generate_box_width_trials(nbins, ducy_max, wtsp).
     *
     * @return The applied amplitude scale per unit template.
     */
    double inject(std::span<float> ts_e,
                  std::span<const float> ts_v,
                  SizeType nbins         = 0,
                  std::string_view shape = "gaussian",
                  double phi0            = 0.5,
                  double ducy_max        = 0.0,
                  double wtsp            = 1.5) const;

    [[nodiscard]] double period() const noexcept;
    [[nodiscard]] double dt() const noexcept;
    [[nodiscard]] SizeType nsamps() const noexcept;
    [[nodiscard]] double snr() const noexcept;
    [[nodiscard]] double ducy() const noexcept;
    [[nodiscard]] double tobs() const noexcept;
    [[nodiscard]] double freq() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace loki::simulation

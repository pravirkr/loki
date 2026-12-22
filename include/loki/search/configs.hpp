#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "loki/algorithms/prune_rfi.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/io/observation.hpp"
#include "loki/io/preprocess.hpp"
#include "loki/search/candidates.hpp"

namespace loki::search {

class FFASearchConfig;

/**
 * @brief Plain struct representation of an FFA TOML configuration file.
 */
struct FFATomlConfig {
    // [input]
    std::string timeseries_path;
    io::ObservationMetadata observation;
    CandidateOptions candidates;

    // [preprocessing] (see docs/preprocessing.md)
    bool preprocess{true};
    /// Every option of loki::io::preprocess(). `preprocessing.filter_window`
    /// is the requested baseline window; see to_preprocess_options().
    io::PreprocessOptions preprocessing;
    /// Optional path to a whitespace-separated birdies file (peasoup / PRESTO
    /// .birds / .zaplist), merged with inline `preprocessing.birdies`. load()
    /// resolves a relative path against the configuration file's directory.
    std::optional<std::string> birdies_file;
    /// The effective baseline window is at least this many periods of f_min,
    /// so a slow pulsar is not subtracted with the baseline. 0 disables.
    double min_window_periods{10.0};

    // [search]
    double f_min{0.5};
    double f_max{100.0};
    std::optional<double> acc_min;
    std::optional<double> acc_max;
    std::optional<double> jerk_min;
    std::optional<double> jerk_max;
    /// [search.orbit]: the parameter limits from physical circular-orbit
    /// limits (search::circular_param_limits) instead of acc_* and jerk_*.
    /// f_min and f_max are then intrinsic spin frequencies.
    struct OrbitLimits {
        std::string order; ///< "accel" | "jerk" | "snap" | "crackle"
        std::optional<double> p_orb_min;      ///< seconds
        std::optional<double> p_orb_min_tobs; ///< in units of T_obs
        double m_c_max{10.0};
        double m_p_min{1.2};
    };
    std::optional<OrbitLimits> orbit;

    SizeType nbins{64};
    double eta{1.0};
    /// Enable the default finer lower FFA levels (Fourier acceleration FFA and
    /// Fourier multi-parameter EP); false = uniform eta.
    bool eta_ladder{true};
    /// Maximum pulse duty cycle in (0, 1] (mirrored log-odds widths up to
    /// nbins - 1).
    double ducy_max{0.2};
    double wtsp{1.5};
    /// Minimum candidate SNR written to final FFA/EP HDF5. Candidate-enabled
    /// Taylor EP applies it to the final (post-ascend) scores; diagnostic-only
    /// EP output keeps every final leaf. EP threshold design does not use it.
    double snr_min{7.0};
    bool use_fourier{true};
    /// Rejected under calibrated GLRT scoring; kept false for schema
    /// compatibility.
    bool use_boxcar_kadane{false};
    /// Scoring statistic used by FFA, EP, DTS, and refold:
    /// "boxcar_glrt" (default heteroscedastic GLRT with relative exposure floor
    /// eta_floor = 0.1) or "double_boxcar_glrt" (opt-in anchored same-width
    /// double-peak GLRT).
    detection::ScoreMode score_mode{detection::ScoreMode::kBoxcarGlrt};

    // [performance]
    std::optional<SizeType> nsamps;
    std::optional<double> tsamp;
    int nthreads{0};                // 0 = hardware concurrency
    Backend backend{Backend::kCPU}; // "cpu" | "cuda"
    int device{0};                  // GPU ordinal, used by GPU backends
    double max_process_memory_gb{8.0};
    /// Host memory cap in GB (2^30) of a CUDA EP search, where
    /// max_process_memory_gb caps device memory; unset = no cap. The search
    /// stops before it loads the series when its forecast is above it.
    std::optional<double> max_host_memory_gb;
    double region_growth_factor{1.5};
    SizeType nbins_max{1024};
    SizeType nbins_min_lossy_bf{64};
    /// Minimum brute-fold segment length; empty = chosen by the planner.
    std::optional<SizeType> bseg_brute;
    SizeType max_passing_candidates{1U << 22U}; // 4M

    // [output]
    std::string outdir{"./"};
    std::string prefix{"loki"};

    /// @brief Preprocessing options with the effective baseline window
    /// `max(filter_window, min_window_periods / f_min)`.
    [[nodiscard]] io::PreprocessOptions to_preprocess_options() const;

    /// `candidates` with the zapped windows the preprocessing applies (the
    /// birdies of a robust preprocessing, freq -+ width / 2) in
    /// `zap_windows`, so the tables flag rows in them.
    [[nodiscard]] CandidateOptions candidate_options() const;

    /// @brief Convert parsed TOML parameters into an FFASearchConfig.
    [[nodiscard]] FFASearchConfig
    to_search_config(std::optional<SizeType> override_nsamps = std::nullopt,
                     std::optional<double> override_tsamp = std::nullopt) const;

    /// @brief Load from a TOML file.
    static FFATomlConfig load(const std::filesystem::path& path);

    /// @brief Parse from a TOML string.
    static FFATomlConfig from_string(std::string_view toml_content);

    /// @brief The configuration as TOML text, with the keys the reader
    /// takes: from_string() of it gives back this config. Unset optional
    /// settings are left out. A run records it as its effective config.
    [[nodiscard]] std::string to_toml_string() const;

    /// @brief Write a documented default TOML configuration to disk.
    static void write_default(const std::filesystem::path& path);

    /// @brief Get the documented default TOML configuration text.
    static std::string_view default_toml_string();
};

/**
 * @brief Configuration for Fast Folding Algorithm (FFA) searches.
 *
 * Contains only parameters required for FFA frequency sweeps and single-region
 * searches.
 */
class FFASearchConfig {
public:
    FFASearchConfig() = delete;
    FFASearchConfig(
        SizeType nsamps,
        double tsamp,
        SizeType nbins,
        double eta,
        std::span<const ParamLimit> param_limits,
        double ducy_max                    = 0.2,
        double wtsp                        = 1.5,
        bool use_fourier                   = true,
        int nthreads                       = 1,
        double max_process_memory_gb       = 8.0,
        double region_growth_factor        = 1.5,
        SizeType nbins_max                 = 1024,
        SizeType nbins_min_lossy_bf        = 64,
        std::optional<SizeType> bseg_brute = std::nullopt,
        std::optional<SizeType> nsegments  = std::nullopt,
        double snr_min                     = 7.0,
        SizeType max_passing_candidates    = 1U << 22U, // 4M
        bool use_boxcar_kadane             = false,
        detection::ScoreMode score_mode    = detection::ScoreMode::kBoxcarGlrt);

    virtual ~FFASearchConfig();
    FFASearchConfig(FFASearchConfig&&) noexcept;
    FFASearchConfig& operator=(FFASearchConfig&&) noexcept;
    FFASearchConfig(const FFASearchConfig& other);
    FFASearchConfig& operator=(const FFASearchConfig& other);

    // --- Getters ---
    /// Samples analysed. An EP config (nsegments > 1) keeps only the leading
    /// whole segments, 2^L * bseg_brute samples, so it can be shorter than
    /// the series; an FFA search analyses all of it.
    SizeType get_nsamps() const noexcept;
    /// The series length the config was built for.
    SizeType get_nsamps_input() const noexcept;
    double get_tsamp() const noexcept;
    SizeType get_nbins() const noexcept;
    double get_tobs() const noexcept;
    SizeType get_nbins_f() const noexcept;
    double get_eta() const noexcept;
    std::span<const ParamLimit> get_param_limits() const noexcept;
    /// Maximum pulse duty cycle in (0, 1] (mirrored log-odds widths up to
    /// nbins - 1).
    double get_ducy_max() const noexcept;
    double get_wtsp() const noexcept;
    bool get_use_fourier() const noexcept;
    int get_nthreads() const noexcept;
    double get_max_process_memory_gb() const noexcept;
    double get_region_growth_factor() const noexcept;
    SizeType get_nbins_max() const noexcept;
    SizeType get_nbins_min_lossy_bf() const noexcept;
    /// Brute-fold segment length: ceil(nsamps / 2^L) for the 2^L brute
    /// segments, at least the requested (minimum) bseg_brute.
    SizeType get_bseg_brute() const noexcept;
    /// Segments the FFA merges the brute segments down to (a power of 2):
    /// 1 for an FFA search, the starting segments of an EP search.
    SizeType get_nsegments() const noexcept;
    /// Length of those segments: bseg_brute * 2^niters_ffa.
    SizeType get_bseg_ffa() const noexcept;
    bool has_explicit_nsegments() const noexcept;
    /// Minimum candidate SNR written to final FFA/EP HDF5 (default 7).
    /// Candidate-enabled Taylor EP applies it to the final (post-ascend)
    /// scores; diagnostic-only EP output keeps every final leaf. EP threshold
    /// design does not use it.
    double get_snr_min() const noexcept;
    SizeType get_max_passing_candidates() const noexcept;
    /// Deprecated flag; always false. Passing true throws
    /// std::invalid_argument under calibrated GLRT scoring.
    bool get_use_boxcar_kadane() const noexcept;
    /// Scoring statistic used by FFA, EP, DTS, and refold ("boxcar_glrt" or
    /// "double_boxcar_glrt").
    detection::ScoreMode get_score_mode() const noexcept;
    virtual bool get_use_conservative_tile() const noexcept { return false; }
    double get_tseg_brute() const noexcept;
    double get_tseg_ffa() const noexcept;
    SizeType get_niters_ffa() const noexcept;
    SizeType get_nparams() const noexcept;
    [[nodiscard]] std::vector<std::string> get_param_names() const;
    double get_f_min() const noexcept;
    double get_f_max() const noexcept;
    [[nodiscard]] std::vector<SizeType> get_scoring_widths() const;
    SizeType get_n_scoring_widths() const noexcept;
    [[nodiscard]] std::vector<float> get_boxcar_kadane_biases() const;
    SizeType get_n_boxcar_kadane_biases() const noexcept;

    // --- Setters ---
    void set_max_process_memory_gb(double max_process_memory_gb);

    // --- Methods ---
    [[nodiscard]] std::vector<double>
    get_dparams_f(double tseg_cur) const noexcept;
    [[nodiscard]] std::vector<double>
    get_dparams(double tseg_cur) const noexcept;
    [[nodiscard]] std::vector<double> get_dparams_actual(double tseg_cur) const;
    [[nodiscard]] std::vector<SizeType>
    get_param_grid_count(double tseg_cur) const;

    [[nodiscard]] FFASearchConfig
    get_updated_config(SizeType nbins,
                       double eta,
                       std::span<const ParamLimit> param_limits) const;
    [[nodiscard]] FFASearchConfig get_updated_config(SizeType nbins,
                                                     double eta,
                                                     double f_min,
                                                     double f_max) const;

    /// The same config with @p target_n_segs FFA output segments (clamped to
    /// the brute segments an explicit bseg_brute gives), unless nsegments
    /// was set explicitly.
    [[nodiscard]] FFASearchConfig
    with_ep_default_nsegments(SizeType target_n_segs = 128) const;

    /// The same config with @p nsegments FFA output segments.
    [[nodiscard]] FFASearchConfig with_nsegments(SizeType nsegments) const;

    /// The same config with @p mode as the scoring statistic.
    [[nodiscard]] FFASearchConfig
    with_score_mode(detection::ScoreMode mode) const;

    /// FFA searches only: the same config with a tolerance per FFA level
    /// below the top. `ratios[k]` scales eta on the level k + 1 below the
    /// top; levels past the end repeat the last entry; the top level (the
    /// final grid) keeps eta. Each level may be at most 2x finer than the
    /// level above it. Empty = uniform eta. Unset, Fourier acceleration
    /// searches (two parameters) use {1, 1, 2^-1/2, 1/2, 2^-3/2, 1/4} and
    /// every other FFA search a uniform eta. Wrapping a non-empty schedule in
    /// EPSearchConfig throws; use EPSearchConfig::with_ffa_eta_schedule for EP.
    [[nodiscard]] FFASearchConfig
    with_eta_schedule(std::vector<double> ratios) const;
    /// The schedule in use (set, else the default); empty = uniform eta.
    [[nodiscard]] std::vector<double> get_eta_schedule() const;

    // --- TOML Helpers ---
    static FFASearchConfig
    from_toml(const std::filesystem::path& path,
              std::optional<SizeType> nsamps = std::nullopt,
              std::optional<double> tsamp    = std::nullopt);

    static FFASearchConfig
    from_toml_string(std::string_view toml_content,
                     std::optional<SizeType> nsamps = std::nullopt,
                     std::optional<double> tsamp    = std::nullopt);

    static void write_default_toml(const std::filesystem::path& path);
    static std::string_view default_toml_string();

protected:
    class Impl;
    explicit FFASearchConfig(std::unique_ptr<Impl> impl);
    /// For EP: rejects a non-empty schedule set via with_eta_schedule and
    /// switches an implicit FFA schedule to the EP-aware default policy.
    void use_ep_eta_default();
    std::unique_ptr<Impl> m_impl;
};

/**
 * @brief Configuration for Extreme Pruning (EP) searches.
 *
 * Superset of FFASearchConfig, adding EP-specific pruning, orbit, and threshold
 * configuration. It also configures FFA searches, so it accepts any FFA
 * search space; the EP entry points reject frequency-only searches and
 * nbins_max > 1024 before they allocate storage.
 */
class EPSearchConfig : public FFASearchConfig {
public:
    static constexpr SizeType kDefaultEPSegments = 128;

    EPSearchConfig() = delete;
    EPSearchConfig(
        SizeType nsamps,
        double tsamp,
        SizeType nbins,
        double eta,
        std::span<const ParamLimit> param_limits,
        double ducy_max                    = 0.2,
        double wtsp                        = 1.5,
        bool use_fourier                   = true,
        int nthreads                       = 1,
        double max_process_memory_gb       = 8.0,
        double region_growth_factor        = 1.5,
        SizeType nbins_max                 = 1024,
        SizeType nbins_min_lossy_bf        = 64,
        std::optional<SizeType> bseg_brute = std::nullopt,
        std::optional<SizeType> nsegments  = std::nullopt,
        double snr_min                     = 7.0,
        SizeType max_passing_candidates    = 1U << 22U, // 4M
        SizeType prune_poly_order          = 3,
        double p_orb_min                   = 1e-5,
        double m_c_max                     = 10.0,
        double m_p_min                     = 1.4,
        double propagator_significance     = 2.0,
        double validation_significance     = 5.0,
        bool use_conservative_tile         = false,
        bool use_boxcar_kadane             = false,
        std::optional<double> target_snr   = std::nullopt,
        double overflow_keep_fraction      = 0.5,
        detection::ScoreMode score_mode    = detection::ScoreMode::kBoxcarGlrt);

    explicit EPSearchConfig(FFASearchConfig ffa_cfg,
                            SizeType prune_poly_order        = 3,
                            double p_orb_min                 = 1e-5,
                            double m_c_max                   = 10.0,
                            double m_p_min                   = 1.4,
                            double propagator_significance   = 2.0,
                            double validation_significance   = 5.0,
                            bool use_conservative_tile       = false,
                            std::optional<double> target_snr = std::nullopt,
                            double overflow_keep_fraction    = 0.5);

    ~EPSearchConfig() override;
    EPSearchConfig(EPSearchConfig&&) noexcept;
    EPSearchConfig& operator=(EPSearchConfig&&) noexcept;
    EPSearchConfig(const EPSearchConfig& other);
    EPSearchConfig& operator=(const EPSearchConfig& other);

    // EP-only Getters
    /// Entropic information limit for EP multipass/pipeline threshold design,
    /// in calibrated boxcar S/N units (the noise-free boxcar S/N of the
    /// bin-integrated reference pulse). An omitted target uses parameter count:
    /// 1/2 -> 8.5, 3 -> 9.2, 4 -> 9.8, 5 (circular) -> 10.0. Independent of
    /// snr_min.
    double get_target_snr() const noexcept;
    SizeType get_prune_poly_order() const noexcept;
    double get_p_orb_min() const noexcept;
    /// Longest orbital period a circular-orbit search keeps, in seconds;
    /// empty (the default) keeps every period. See with_p_orb_max().
    std::optional<double> get_p_orb_max() const noexcept;
    double get_m_c_max() const noexcept;
    double get_m_p_min() const noexcept;
    double get_propagator_significance() const noexcept;
    double get_validation_significance() const noexcept;
    bool get_use_conservative_tile() const noexcept override;
    double get_x_mass_const() const noexcept;
    /// Fraction of the pool (the stage's survivors so far and the batch) that
    /// the world tree keeps when a batch overflows it, in (0, 1]. 0.5 keeps
    /// the upper half; 1 keeps every leaf that fits, at the cost of a trim
    /// for nearly every later batch of the stage.
    double get_overflow_keep_fraction() const noexcept;
    /// Factor, at least 1, on the forecast population the world tree is sized
    /// for (EPRegionPlanner). 1, the default, sizes the tree for the noise
    /// forecast and its margin. A larger factor leaves room for data that
    /// departs from the noise model (RFI, a bright source); the planner then
    /// narrows the chunks so that the memory limit still holds. See
    /// with_tree_capacity_factor().
    double get_tree_capacity_factor() const noexcept;
    /// Per-level top-K leaves archived from level nsegments / 2 onward and
    /// extended greedily (best child per parent, no threshold pruning) at the
    /// end of each run. Zero disables the archive completely.
    SizeType get_late_archive_top_k() const noexcept;
    /// WLSE temperature multiplier (> 0, default 1.0); used only when
    /// is_wlse_score_mode(get_score_mode()).
    double get_wlse_tau_scale() const noexcept;
    /// Optional custom WLSE width priors aligned with get_scoring_widths();
    /// empty selects the analytic prior of get_score_mode().
    std::span<const float> get_wlse_priors() const noexcept;

    /// Same as FFASearchConfig::get_updated_config, but keeps the EP fields.
    /// A distinct name, so it never hides the base overloads: through an
    /// FFASearchConfig the FFA version runs and returns the FFA type.
    [[nodiscard]] EPSearchConfig
    get_updated_ep_config(SizeType nbins,
                          double eta,
                          std::span<const ParamLimit> param_limits) const;

    [[nodiscard]] EPSearchConfig get_updated_ep_config(SizeType nbins,
                                                       double eta,
                                                       double f_min,
                                                       double f_max) const;

    /// Same as FFASearchConfig::with_ep_default_nsegments, keeping the EP
    /// fields.
    [[nodiscard]] EPSearchConfig with_ep_default_nsegments(
        SizeType target_n_segs = kDefaultEPSegments) const;

    /// Per-level tolerance ratio for the EP FFA stage below the top segment
    /// level (`ratios[k]` scales eta on level k + 1 below the top; levels past
    /// the end repeat the last entry; the top level and pruning keep nominal
    /// eta). Fourier multi-parameter EP defaults to {2^-0.5, 0.5}; empty =
    /// uniform eta.
    [[nodiscard]] EPSearchConfig
    with_ffa_eta_schedule(std::vector<double> ratios) const;

    /// This configuration with the longest orbital period a circular-orbit
    /// (five-parameter) search keeps, in seconds; empty keeps every period.
    /// The validation kills a leaf whose cell, widened by
    /// validation_significance cell widths, holds only orbits slower than
    /// 2 pi / p_orb_max (|snap| < omega_min^2 |accel|). Leaves whose
    /// acceleration is not significant, such as those near the orbit's nodes,
    /// are always kept. Throws std::invalid_argument for another search or a
    /// period not above p_orb_min.
    [[nodiscard]] EPSearchConfig
    with_p_orb_max(std::optional<double> p_orb_max) const;

    /// This configuration with get_tree_capacity_factor() = @p factor. Throws
    /// std::invalid_argument unless @p factor is finite and at least 1.
    [[nodiscard]] EPSearchConfig with_tree_capacity_factor(double factor) const;

    /// This configuration with get_late_archive_top_k() = @p top_k. Zero
    /// disables the late-level greedy archive completely.
    [[nodiscard]] EPSearchConfig with_late_archive_top_k(SizeType top_k) const;

    /// This configuration with get_score_mode() = @p mode, keeping the EP
    /// fields.
    [[nodiscard]] EPSearchConfig
    with_score_mode(detection::ScoreMode mode) const;

    /// This configuration with get_wlse_tau_scale() = @p scale (> 0, finite).
    /// Throws std::invalid_argument if get_score_mode() is not a WLSE mode and
    /// @p scale != 1.0.
    [[nodiscard]] EPSearchConfig with_wlse_tau_scale(double scale) const;

    /// This configuration with custom WLSE width priors (empty = analytic
    /// prior for get_score_mode()). Every entry must be finite and strictly
    /// positive. Throws std::invalid_argument if non-empty for a non-WLSE mode.
    [[nodiscard]] EPSearchConfig
    with_wlse_priors(std::vector<float> priors) const;

    // --- TOML Helpers ---
    static EPSearchConfig
    from_toml(const std::filesystem::path& path,
              std::optional<SizeType> nsamps = std::nullopt,
              std::optional<double> tsamp    = std::nullopt);

    static EPSearchConfig
    from_toml_string(std::string_view toml_content,
                     std::optional<SizeType> nsamps = std::nullopt,
                     std::optional<double> tsamp    = std::nullopt);

    static void write_default_toml(const std::filesystem::path& path);
    static std::string_view default_toml_string();

private:
    class EPImpl;
    EPSearchConfig(FFASearchConfig ffa_cfg, const EPImpl& ep_impl);
    std::unique_ptr<EPImpl> m_ep_impl;
};

/**
 * @brief The [ep.rfi] table: RFI control of the EP pruning (pulsar mask,
 * early harvesting, impulsive-segment veto). See algorithms::PruneRFIConfig.
 *
 * @details The impulsive veto is CPU only; the mask and the harvest run on
 * both backends. The harvest thresholds follow each chunk's pruning
 * threshold scheme (make_default_harvest_scheme with harvest_min_level,
 * harvest_offset and harvest_min_snr). Options of a mechanism that is off are
 * kept but unused.
 */
struct EPRFIOptions {
    /// Frequency windows [f_lo, f_hi] in Hz, masked at every acceleration.
    std::vector<std::array<double, 2>> pulsar_mask;
    /// Also mask every window (pulsar_mask and harvest windows) at f*k and
    /// f/k for k in [2, n_harmonics].
    SizeType n_harmonics{0};
    /// Mask every reduced p/q != 1 with p, q <= n_harmonics instead
    /// (fractional harmonics; n_harmonics <= 32).
    bool fractional_harmonics{false};
    bool harvest{false};
    SizeType harvest_min_level{10};
    float harvest_offset{10.0F};
    float harvest_min_snr{40.0F};
    double harvest_mask_ntiles{4.0};
    SizeType max_harvests{4096};
    bool harvest_store_folds{true};
    bool impulsive_veto{false};
    double impulsive_kappa{6.0};
    SizeType impulsive_min_level{6};
    float impulsive_min_snr{8.0F};

    /// @brief True if a mask, harvesting or the veto is on.
    [[nodiscard]] bool is_active() const noexcept {
        return !pulsar_mask.empty() || harvest || impulsive_veto;
    }
    /// @brief Range checks; messages name the key as ep.rfi.<key>.
    void validate() const;
    /// @brief The library configuration (harvest_defaults when harvesting).
    [[nodiscard]] algorithms::PruneRFIConfig to_prune_rfi_config() const;
};

/**
 * @brief Plain struct representation of an EP TOML configuration file.
 *
 * Accepts every FFA table and key with the same meaning, plus the [ep] table
 * and output.plan_cache. It inherits the FFA fields, so one file can drive
 * the FFA and the EP searches. Unknown and removed keys are rejected.
 */
struct EPTomlConfig : FFATomlConfig {
    /// EP searches reduce their final leaves per run by default
    /// (CandidateOptions::ep_defaults()); FFA searches keep every trial.
    EPTomlConfig() { candidates = CandidateOptions::ep_defaults(); }

    // [ep]
    /// Entropic information limit (calibrated boxcar S/N units) for EP only;
    /// empty selects the search default.
    std::optional<double> target_snr;
    std::string poly_basis{"taylor"}; ///< "taylor" or "chebyshev"
    float min_pd{0.1F};   ///< Requested Pd cutoff, in (0, 1]; shortfalls warn
    float ref_ducy{0.1F}; ///< Reference duty cycle, in (0, 1]
    SizeType prune_poly_order{3};   ///< Polynomial order of the pruning
    std::optional<SizeType> n_runs; ///< Runs to prune; empty = all
    std::optional<std::vector<SizeType>> ref_segs; ///< Explicit runs
    /// Segments the pruning starts from (power of 2); empty = 128.
    std::optional<SizeType> nsegments;
    double p_orb_min{1e-5};
    /// Longest orbital period a circular-orbit search keeps, in seconds;
    /// empty keeps every period (EPSearchConfig::with_p_orb_max).
    std::optional<double> p_orb_max;
    double m_c_max{10.0};
    double m_p_min{1.4};
    double propagator_significance{2.0};
    double validation_significance{5.0};
    bool use_conservative_tile{false};
    /// Share of the pool a full world tree keeps on overflow, in (0, 1]
    double overflow_keep_fraction{0.5};
    /// Factor (>= 1) on the forecast population the world tree is sized for
    double tree_capacity_factor{1.0};
    /// Per-level top-K leaves archived from level nsegments / 2 for greedy
    /// extension at the end of each run; 0 disables.
    SizeType late_archive_top_k{64};
    /// [ep.rfi]; absent = no RFI control.
    std::optional<EPRFIOptions> rfi;

    /// @brief The pruning's RFI control: inactive without [ep.rfi].
    [[nodiscard]] algorithms::PruneRFIConfig prune_rfi_config() const;
    /// @brief Throws std::invalid_argument if [ep.rfi] enables the impulsive
    /// veto (CPU only) with a non-CPU backend. Call after command-line
    /// overrides; to_ep_search_config() calls it.
    void check_rfi_backend() const;

    // [output]
    /// Plan cache file. Used by `search ep --plan-only` and by a search that
    /// names it.
    std::optional<std::filesystem::path> plan_cache;
    /// CLI searches cache plans by default; false disables automatic caching.
    bool use_plan_cache{true};

    /// @brief Convert parsed TOML parameters into an EPSearchConfig.
    [[nodiscard]] EPSearchConfig to_ep_search_config(
        std::optional<SizeType> override_nsamps = std::nullopt,
        std::optional<double> override_tsamp    = std::nullopt) const;

    /// @brief Load from a TOML file.
    static EPTomlConfig load(const std::filesystem::path& path);

    /// @brief Parse from a TOML string.
    static EPTomlConfig from_string(std::string_view toml_content);

    /// @brief The configuration as TOML text, with the [ep] table: see
    /// FFATomlConfig::to_toml_string().
    [[nodiscard]] std::string to_toml_string() const;

    /// @brief Write a documented default TOML configuration to disk.
    static void write_default(const std::filesystem::path& path);

    /// @brief Get the documented default TOML configuration text.
    static std::string_view default_toml_string();
};

/// Backward-compatibility alias: PulsarSearchConfig is identical to
/// EPSearchConfig
using PulsarSearchConfig = EPSearchConfig;

} // namespace loki::search

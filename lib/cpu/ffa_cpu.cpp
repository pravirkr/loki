#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <omp.h>
#include <spdlog/spdlog.h>

#include "loki/algorithms/fold.hpp"
#include "loki/common/backend.hpp"
#include "loki/common/coord.hpp"
#include "loki/common/interrupt.hpp"
#include "loki/common/plans.hpp"
#include "loki/common/types.hpp"
#include "loki/detection/score.hpp"
#include "loki/search/configs.hpp"

#include "lib/algorithms/ffa_engine.hpp"
#include "lib/algorithms/ffa_windows.hpp"
#include "lib/algorithms/planner_memory.hpp"
#include "lib/common/dispatch.hpp"
#include "lib/core/kernels.hpp"
#include "lib/core/taylor_ffa.hpp"
#include "lib/cpu/boxcar_kernels.hpp"
#include "lib/cpu/lane_fft.hpp"
#include "lib/cpu/lane_scorer.hpp"
#include "lib/detail/error_check.hpp"
#include "lib/detail/progress.hpp"
#include "lib/detail/psr_utils.hpp"
#include "lib/detail/timing.hpp"
#include "lib/detail/utils.hpp"
#include "lib/detection/score_engine.hpp"
#include "lib/utils/workspace_impl.hpp"

namespace loki::algorithms {

namespace {

struct ConeScoreCtx {
    std::span<const SizeType> widths;
    float threshold{0.0F};
    // One scorer per thread, built on its first tile.
    std::vector<std::optional<detection::detail::BoxcarScorer3D>> scorers;
    // ScoreMode::kBoxcarGlrt only: the fast form of the same scores.
    std::vector<std::optional<detection::detail::LaneScorer>> lane_scorers;
    std::vector<std::vector<detection::SnrHit>> hits;
    // Per-thread scoring seconds, kept only when `timed` is set.
    std::vector<double> seconds;
    bool timed{false};
    detection::ScoreMode score_mode{detection::ScoreMode::kBoxcarGlrt};
    /// Reject profiles with a Kadane scan first (same detections). Not used
    /// for thresholds below 1 and for the double boxcar.
    bool gate{true};
    /// Accel plans: the scored columns of each final row, and the row length.
    /// Hits count scored profiles until drain_sorted numbers them by @p row.
    detail::FinalColumns columns;
    SizeType row_len{0};

    ConeScoreCtx() = default;
    ConeScoreCtx(
        std::span<const SizeType> widths_in,
        float threshold_in,
        int nthreads,
        bool timed_in,
        detection::ScoreMode score_mode_in = detection::ScoreMode::kBoxcarGlrt)
        : widths(widths_in),
          threshold(threshold_in),
          scorers(static_cast<SizeType>(std::max(nthreads, 1))),
          lane_scorers(static_cast<SizeType>(std::max(nthreads, 1))),
          hits(static_cast<SizeType>(std::max(nthreads, 1))),
          seconds(static_cast<SizeType>(std::max(nthreads, 1)), 0.0),
          timed(timed_in),
          score_mode(score_mode_in) {}

    /// The lane scorer of thread @p tid, or null in other score modes.
    detection::detail::LaneScorer* lane_scorer(SizeType tid, SizeType nbins) {
        if (score_mode != detection::ScoreMode::kBoxcarGlrt) {
            return nullptr;
        }
        auto& scorer = lane_scorers[tid];
        if (!scorer.has_value()) {
            scorer.emplace(nbins, widths);
        }
        return &*scorer;
    }

    /// Hand the hits of every thread to `sink` in thread order (coordinate
    /// order for static contiguous partitions) and free them, so at most one
    /// batch of hits is held.
    void drain(const detail::HitSink& sink) {
        for (auto& part : hits) {
            if (!part.empty()) {
                sink(part);
            }
            std::vector<detection::SnrHit>().swap(part);
        }
    }
    /// As drain, in score-index order (tiles visited out of coordinate
    /// order, e.g. accel row groups): each thread's hits are sorted in place
    /// and merged through a small fixed buffer, so no copy of them is made.
    void drain_sorted(const detail::HitSink& sink) {
        constexpr SizeType kStage = 4096;
        for (auto& part : hits) {
            if (columns.count != row_len) {
                for (auto& hit : part) {
                    const SizeType coord = hit.score_index / widths.size();
                    const SizeType row   = coord / columns.count;
                    const SizeType shift =
                        (row * (row_len - columns.count)) + columns.first;
                    hit.score_index +=
                        static_cast<uint32_t>(shift * widths.size());
                }
            }
            std::ranges::sort(part, {}, &detection::SnrHit::score_index);
        }
        std::vector<SizeType> next(hits.size(), 0);
        std::vector<detection::SnrHit> stage;
        stage.reserve(kStage);
        while (true) {
            SizeType best = hits.size();
            for (SizeType t = 0; t < hits.size(); ++t) {
                if (next[t] < hits[t].size() &&
                    (best == hits.size() ||
                     hits[t][next[t]].score_index <
                         hits[best][next[best]].score_index)) {
                    best = t;
                }
            }
            if (best == hits.size()) {
                break;
            }
            stage.push_back(hits[best][next[best]++]);
            if (stage.size() == kStage) {
                sink(stage);
                stage.clear();
            }
        }
        if (!stage.empty()) {
            sink(stage);
        }
        for (auto& part : hits) {
            std::vector<detection::SnrHit>().swap(part);
        }
    }
    [[nodiscard]] double max_seconds() const {
        return seconds.empty() ? 0.0 : *std::ranges::max_element(seconds);
    }
};

/**
 * @brief Drains a ConeScoreCtx after each batch of a cone band
 * (core::ConeBatchFn). It runs inside the band's parallel region, so an
 * exception from the sink is kept, the later batches' hits are dropped, and
 * rethrow() raises it after the band.
 */
struct HitDrain {
    ConeScoreCtx* score;
    const detail::HitSink* sink;
    std::exception_ptr error;

    void rethrow() const {
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

void drain_batch(void* ctx) noexcept {
    auto& state = *static_cast<HitDrain*>(ctx);
    if (state.error) {
        for (auto& part : state.score->hits) {
            std::vector<detection::SnrHit>().swap(part);
        }
        return;
    }
    try {
        state.score->drain(*state.sink);
    } catch (...) {
        state.error = std::current_exception();
    }
}

/// Appends the (profile, width index, S/N) hits of a group to @p hits; its
/// first profile has coordinate @p base.
auto hit_appender(std::vector<detection::SnrHit>& hits,
                  SizeType base,
                  SizeType nwidths) {
    return [&hits, base, nwidths](SizeType p, SizeType iw, float snr) {
        hits.push_back(detection::SnrHit{
            .score_index = static_cast<uint32_t>(((base + p) * nwidths) + iw),
            .snr         = snr,
        });
    };
}

void cone_score_tile(const float* profiles,
                     SizeType coord_begin,
                     SizeType nprofiles,
                     SizeType nbins,
                     void* ctx) {
    auto* state    = static_cast<ConeScoreCtx*>(ctx);
    const auto tid = static_cast<SizeType>(omp_get_thread_num());
    timing::SimpleTimer timer;
    if (state->timed) {
        timer.start();
    }
    auto& scorer = state->scorers[tid];
    if (!scorer.has_value()) {
        scorer.emplace(nbins, state->widths.data(), state->widths.size(),
                       state->score_mode, /*multi_stage=*/false);
    }
    if (auto* lanes = state->lane_scorer(tid, nbins); lanes != nullptr) {
        constexpr SizeType kGroup = detection::detail::kLaneGroup;
        for (SizeType p0 = 0; p0 < nprofiles; p0 += kGroup) {
            lanes->hits_folds(profiles + (p0 * 2 * nbins),
                              std::min(kGroup, nprofiles - p0),
                              state->threshold, state->gate, *scorer,
                              hit_appender(state->hits[tid], coord_begin + p0,
                                           state->widths.size()));
        }
    } else {
        detection::detail::append_boxcar_hits(*scorer, profiles, coord_begin,
                                              nprofiles, state->threshold,
                                              state->hits[tid]);
    }
    if (state->timed) {
        state->seconds[tid] += static_cast<double>(timer.stop());
    }
}

/// A score callback whose coordinates start at `first` of the level (a batch
/// of final-level rows resolved on the fly).
struct OffsetScoreCtx {
    core::ConeScoreFn fn;
    void* ctx;
    SizeType first;
};

void offset_score_tile(const float* profiles,
                       SizeType coord_begin,
                       SizeType nprofiles,
                       SizeType nbins,
                       void* ctx) {
    const auto& state = *static_cast<const OffsetScoreCtx*>(ctx);
    state.fn(profiles, state.first + coord_begin, nprofiles, nbins, state.ctx);
}

struct OffsetTileCtx {
    core::ComplexTileFn fn;
    void* ctx;
    SizeType first;
};

void offset_tile(ComplexType* tile,
                 SizeType coord_begin,
                 SizeType count,
                 void* ctx) {
    const auto& state = *static_cast<const OffsetTileCtx*>(ctx);
    state.fn(tile, state.first + coord_begin, count, state.ctx);
}

/// Inverse-FFT stage of the fused Fourier final level: the lane FFT, whose
/// output the shared boxcar scorer of ConeScoreCtx reads in place.
struct FourierScoreCtx {
    ConeScoreCtx* score;
    SizeType nbins;
    SizeType nbins_f;
    std::vector<std::optional<lane_fft::EVTransform>> lanes;

    FourierScoreCtx(ConeScoreCtx* score_in,
                    SizeType nbins_in,
                    SizeType nbins_f_in,
                    int nthreads)
        : score(score_in),
          nbins(nbins_in),
          nbins_f(nbins_f_in),
          lanes(static_cast<SizeType>(std::max(nthreads, 1))) {}
};

void fourier_score_tile(ComplexType* tile,
                        SizeType coord_begin,
                        SizeType count,
                        void* ctx) {
    auto& state         = *static_cast<FourierScoreCtx*>(ctx);
    ConeScoreCtx& score = *state.score;
    const auto tid      = static_cast<SizeType>(omp_get_thread_num());
    timing::SimpleTimer timer;
    if (score.timed) {
        timer.start();
    }
    auto& transform = state.lanes[tid];
    if (!transform.has_value()) {
        transform.emplace(state.nbins);
    }
    auto& scorer = score.scorers[tid];
    if (!scorer.has_value()) {
        scorer.emplace(state.nbins, score.widths.data(), score.widths.size(),
                       score.score_mode, /*multi_stage=*/false);
    }
    auto& hits             = score.hits[tid];
    const float threshold  = score.threshold;
    const SizeType nwidths = scorer->nwidths();
    auto* lanes            = score.lane_scorer(tid, state.nbins);
    for (SizeType p0 = 0; p0 < count; p0 += lane_fft::kLanes) {
        const SizeType nvalid = std::min(lane_fft::kLanes, count - p0);
        transform->inverse(tile + (p0 * 2 * state.nbins_f), nvalid);
        const SizeType base = coord_begin + p0;
        const auto append   = hit_appender(hits, base, nwidths);
        if (lanes != nullptr) {
            lanes->hits(transform->e_lanes(), transform->v_lanes(), nvalid,
                        threshold, score.gate, *scorer, append);
            continue;
        }
        scorer->score_lanes(transform->e_lanes(), transform->v_lanes(), nvalid,
                            [&](SizeType p, SizeType iw, float snr) {
                                if (snr >= threshold) {
                                    append(p, iw, snr);
                                }
                            });
    }
    if (score.timed) {
        score.seconds[tid] += static_cast<double>(timer.stop());
    }
}

// FFACpuEngine implementation
template <SupportedFoldType FoldType>
class FFACpuEngine : public detail::FFAEngine<FoldType> {
public:
    explicit FFACpuEngine(search::FFASearchConfig cfg, bool show_progress)
        : detail::FFAEngine<FoldType>(Backend::kCPU),
          m_cfg(std::move(cfg)),
          m_show_progress(show_progress),
          m_ffa_plan(m_cfg),
          m_nthreads(m_cfg.get_nthreads()),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_storage(m_ffa_plan),
          m_workspace_ptr(&m_workspace_storage) {
        // Validate workspace
        const auto& ws = get_workspace();
        ws.validate(m_ffa_plan);
        // Initialize BruteFold (table build time is tracked separately)
        timing::SimpleTimer init_timer;
        init_timer.start();
        initialize_brute_fold();
        m_brutefold_init_time = init_timer.stop();
        apply_fuse_levels_env();
        apply_level_timing_env();
        apply_batch_envs();
        get_workspace().ensure_phase_steps(
            detail::cpu_phase_step_table_bytes(m_ffa_plan));
        log_info(/*scored=*/false);
    }

    explicit FFACpuEngine(memory::FFAWorkspaceCPU<FoldType>& workspace,
                          search::FFASearchConfig cfg,
                          bool show_progress)
        : detail::FFAEngine<FoldType>(Backend::kCPU),
          m_cfg(std::move(cfg)),
          m_show_progress(show_progress),
          m_ffa_plan(m_cfg),
          m_nthreads(m_cfg.get_nthreads()),
          m_is_freq_only(m_cfg.get_nparams() == 1),
          m_workspace_storage(),
          m_workspace_ptr(&workspace) {
        // A shared (sweep) workspace may be sized for scored execution only;
        // each execute path checks the fold buffer it needs.
        const auto& ws = get_workspace();
        ws.validate_coords(m_ffa_plan,
                           detail::cpu_sweep_coord_size(m_ffa_plan));
        // Initialize BruteFold (table build time is tracked separately)
        timing::SimpleTimer init_timer;
        init_timer.start();
        initialize_brute_fold();
        m_brutefold_init_time = init_timer.stop();
        apply_fuse_levels_env();
        apply_level_timing_env();
        apply_batch_envs();
        // A sweep allocates the table with the workspace; a shared
        // workspace built elsewhere (EP) gets it on first use.
        get_workspace().ensure_phase_steps(
            detail::cpu_phase_step_table_bytes(m_ffa_plan));
        log_info(/*scored=*/true);
    }

    ~FFACpuEngine() override                     = default;
    FFACpuEngine(const FFACpuEngine&)            = delete;
    FFACpuEngine& operator=(const FFACpuEngine&) = delete;
    FFACpuEngine(FFACpuEngine&&)                 = delete;
    FFACpuEngine& operator=(FFACpuEngine&&)      = delete;

    const plans::FFAPlan<FoldType>& get_plan() const noexcept override {
        return m_ffa_plan;
    }

    [[nodiscard]] plans::FFAPlan<FoldType> extract_plan() && noexcept override {
        return std::move(m_ffa_plan);
    }

    /// Brute-fold time: table construction plus all execute() calls.
    float get_brute_fold_timing() const noexcept override {
        return m_brutefold_init_time + m_brutefold_time;
    }
    /// Time spent building the brute-fold lookup tables at construction.
    float get_brute_fold_init_timing() const noexcept override {
        return m_brutefold_init_time;
    }
    void
    set_fuse_levels(std::optional<SizeType> fuse_levels) noexcept override {
        m_fuse_levels_override = fuse_levels;
    }
    /// Levels fused on the most recent execute() (0 if fusion did not run).
    SizeType get_last_fuse_levels() const noexcept override {
        return m_last_fuse_levels;
    }
    /// Boxcar time folded into the most recent scored execute, in seconds.
    float get_last_score_timing() const noexcept override {
        return m_last_score_time;
    }

    void execute(std::span<const float> ts_e,
                 std::span<const float> ts_v,
                 std::span<FoldType> fold) override {
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFACpuEngine::execute: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFACpuEngine::execute: ts_v must have size nsamps");
        error_check::check_equal(
            fold.size(), m_ffa_plan.get_buffer_size(),
            "FFACpuEngine::execute: fold must have size buffer_size");

        auto& ws = get_workspace();
        ws.validate_buffer(m_ffa_plan.get_buffer_size());
        // Resolve the coordinates into the workspace for the FFA plan
        if (m_is_freq_only) {
            m_ffa_plan.resolve_coordinates_freq(ws.coords_freq);
        } else {
            m_ffa_plan.resolve_coordinates(ws.coords);
        }

        if constexpr (std::is_same_v<FoldType, float>) {
            if (m_is_freq_only && run_cone_bands(ts_e, ts_v, fold.data(), {},
                                                 nullptr, 0.0F, {})) {
                return;
            }
        } else if (run_cone_bands_fourier(ts_e, ts_v, fold, fold.data(),
                                          nullptr, 0.0F, {})) {
            return;
        }

        // Execute the FFA plan
        execute_unified(ts_e, ts_v, fold);
    }

    void execute(DeviceSpan<const float> /*ts_e*/,
                 DeviceSpan<const float> /*ts_v*/,
                 DeviceSpan<FoldType> /*fold*/,
                 Stream /*stream*/) override {
        loki::detail::throw_no_device_memory("FFA", Backend::kCPU);
    }

    void execute_return_to_time(std::span<const float> ts_e,
                                std::span<const float> ts_v,
                                std::span<float> fold) override {
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            execute_return_to_time_impl(ts_e, ts_v, fold);
        } else {
            (void)ts_e;
            (void)ts_v;
            (void)fold;
            throw std::logic_error(
                "execute_return_to_time only valid for Fourier domain");
        }
    }

    void execute_return_to_time(DeviceSpan<const float> /*ts_e*/,
                                DeviceSpan<const float> /*ts_v*/,
                                DeviceSpan<float> /*fold*/,
                                Stream /*stream*/) override {
        loki::detail::throw_no_device_memory("FFA", Backend::kCPU);
    }

    /// Standalone scored execution: collects every hit, and allocates the
    /// second ping-pong buffer itself (not part of any memory plan).
    void execute_scored(std::span<const float> ts_e,
                        std::span<const float> ts_v,
                        float threshold,
                        std::span<const SizeType> widths,
                        std::vector<detection::SnrHit>& hits) override {
        hits.clear();
        utils::UninitVector<FoldType> owned(scored_scratch_size());
        execute_scored(
            ts_e, ts_v, threshold, widths,
            [&hits](std::span<const detection::SnrHit> batch) {
                hits.insert(hits.end(), batch.begin(), batch.end());
            },
            owned, std::nullopt);
    }

    void execute_scored(std::span<const float> ts_e,
                        std::span<const float> ts_v,
                        float threshold,
                        std::span<const SizeType> widths,
                        const detail::HitSink& sink,
                        std::span<FoldType> scratch,
                        std::optional<ParamLimit> band) override {
        error_check::check_equal(
            ts_e.size(), m_cfg.get_nsamps(),
            "FFA::execute_scored: ts_e must have size nsamps");
        error_check::check_equal(
            ts_v.size(), ts_e.size(),
            "FFA::execute_scored: ts_v must have size nsamps");
        error_check::check(!widths.empty(),
                           "FFA::execute_scored: widths must be non-empty");
        const auto nsegments = m_ffa_plan.get_nsegments().back();
        error_check::check_equal(
            nsegments, SizeType{1},
            "FFA::execute_scored: the top level must be one segment");
        // Hits carry a 32-bit score index (coord * nwidths + iw).
        error_check::check_less_equal(
            static_cast<std::uint64_t>(m_ffa_plan.get_ncoords().back()) *
                widths.size(),
            static_cast<std::uint64_t>(std::numeric_limits<uint32_t>::max()),
            "FFA::execute_scored: ncoords * nwidths exceeds the 32-bit "
            "score index");
        // The second ping-pong buffer is the caller's (the sweep plans it):
        // no fold-sized allocation here. The LOKI_FUSE_LEVELS=0 benchmark
        // hook stores the final level, which needs the full buffer.
        utils::UninitVector<FoldType> hook_owned;
        m_windows.reset();
        if (band && !fusion_off() && detail::sweep_merges_four(m_ffa_plan)) {
            m_windows = detail::plan_level_windows(m_ffa_plan, *band);
        }
        const SizeType buffer_size =
            m_windows ? detail::sweep_buffer_size(m_ffa_plan, *m_windows)
                      : scored_scratch_size();
        if (scratch.size() < buffer_size && fusion_off()) {
            spdlog::warn("LOKI_FUSE_LEVELS=0: allocating an unplanned {} "
                         "element fold buffer",
                         buffer_size);
            hook_owned.resize(buffer_size);
            scratch = std::span<FoldType>(hook_owned);
        }
        error_check::check_greater_equal(
            scratch.size(), buffer_size,
            "FFA::execute_scored: scratch is smaller than the fold buffer");
        scratch          = scratch.first(buffer_size);
        const bool fused = m_cfg.get_niters_ffa() >= 1 && !fusion_off();
        auto& ws         = get_workspace();
        if (m_is_freq_only) {
            m_ffa_plan.resolve_coordinates_freq(ws.coords_freq);
        } else if (m_windows) {
            // run_final_scored resolves the last two levels batch by batch;
            // merges of four segments find their parents themselves.
        } else if (fused && detail::cpu_final_coords_on_the_fly(m_ffa_plan)) {
            // run_final_scored resolves the final level batch by batch.
            resolve_coordinates_but_final(ws.coords);
        } else {
            ws.validate_coords(m_ffa_plan);
            m_ffa_plan.resolve_coordinates(ws.coords);
        }
        m_last_score_time = 0.0F;
        if constexpr (std::is_same_v<FoldType, float>) {
            if (m_is_freq_only && run_cone_bands(ts_e, ts_v, nullptr, scratch,
                                                 &sink, threshold, widths)) {
                return;
            }
        }
        // Fused: the final level is never stored (detail::
        // cpu_scored_buffer_size, which the sweep planner also uses).
        ws.validate_buffer(buffer_size);
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            if (run_cone_bands_fourier(ts_e, ts_v, scratch, nullptr, &sink,
                                       threshold, widths)) {
                return;
            }
        }
        if (fused) {
            run_final_scored(ts_e, ts_v, scratch, threshold, widths, sink,
                             band);
            return;
        }
        // Store the final fold and scan it (the reference path).
        const auto ncoords = m_ffa_plan.get_ncoords().back();
        const auto nbins   = m_cfg.get_nbins();
        const float* fold  = nullptr;
        if constexpr (std::is_same_v<FoldType, float>) {
            execute_unified(ts_e, ts_v, scratch);
            fold = scratch.data();
        } else {
            // The time-domain fold goes to the caller's buffer (as many
            // floats as two complex buffers' elements).
            const std::span<float> fold_time(
                reinterpret_cast<float*>(scratch.data()), 2 * buffer_size);
            execute_return_to_time_impl(ts_e, ts_v, fold_time);
            fold = fold_time.data();
        }
        score_stored_fold(fold, ncoords, nbins, threshold, widths, sink);
    }

    /// Fold elements the second ping-pong buffer of execute_scored needs:
    /// cpu_scored_buffer_size, or the full buffer when the final level is
    /// stored (LOKI_FUSE_LEVELS=0, single-level plans).
    [[nodiscard]] SizeType scored_scratch_size() const {
        const bool stores_final = fusion_off() || m_cfg.get_niters_ffa() < 1;
        return stores_final ? m_ffa_plan.get_buffer_size()
                            : detail::cpu_scored_buffer_size(m_ffa_plan);
    }

    [[nodiscard]] bool fusion_off() const noexcept {
        return m_fuse_levels_override.has_value() &&
               *m_fuse_levels_override == 0;
    }

    /**
     * @brief Score a stored final fold (`[ncoords, 2, nbins]` floats) tile
     * by tile with the scorer of snr_boxcar_3d (bit-identical scores), and
     * hand the hits to `sink` batch by batch: no dense score array.
     */
    void score_stored_fold(const float* fold,
                           SizeType ncoords,
                           SizeType nbins,
                           float threshold,
                           std::span<const SizeType> widths,
                           const detail::HitSink& sink) {
        ConeScoreCtx score_ctx(widths, threshold, m_nthreads,
                               /*timed=*/false, m_cfg.get_score_mode());
        const SizeType tile  = detail::cpu_final_tile_coords(nbins, false);
        const SizeType batch = hit_batch_coords();
        timing::SimpleTimer timer;
        timer.start();
        for (SizeType c0 = 0; c0 < ncoords; c0 += batch) {
            const SizeType c1     = std::min(c0 + batch, ncoords);
            const SizeType ntiles = (c1 - c0 + tile - 1) / tile;
            // NOLINTNEXTLINE(openmp-use-default-none): clauses cannot name members
#pragma omp parallel for schedule(static) num_threads(m_nthreads)
            for (SizeType itile = 0; itile < ntiles; ++itile) {
                const SizeType p0 = c0 + (itile * tile);
                cone_score_tile(fold + (p0 * 2 * nbins), p0,
                                std::min(tile, c1 - p0), nbins, &score_ctx);
            }
            score_ctx.drain(sink);
        }
        m_last_score_time += timer.stop();
    }

    /// Final-level coordinates per hit batch (detail::cpu_hit_batch_coords),
    /// or fewer with LOKI_HIT_BATCH_COORDS (test hook for the batch edges).
    [[nodiscard]] SizeType hit_batch_coords() const {
        return detail::cpu_hit_batch_coords(
            m_ffa_plan,
            m_hit_batch_override.value_or(detail::kCpuHitBatchCoords));
    }

    /**
     * @brief Merge every level but the last, then merge the final level tile
     * by tile into scratch and score it there; the final fold is never
     * stored.
     *
     * Time domain (accel): the same sums and scorer as execute() +
     * snr_boxcar_3d, so the hits are bit-identical to a threshold scan of the
     * stored fold. Fourier domain (accel and frequency-only): each tile is
     * inverted with the lane FFT and scored straight from its lane layout.
     */
    void run_final_scored(std::span<const float> ts_e,
                          std::span<const float> ts_v,
                          std::span<FoldType> scratch,
                          float threshold,
                          std::span<const SizeType> widths,
                          const detail::HitSink& sink,
                          std::optional<ParamLimit> band) {
        const SizeType levels = m_cfg.get_niters_ffa() + 1;
        const SizeType final  = levels - 1;
        // Accel: levels L-1 and L both merged in scratch (two_levels).
        const bool two_levels =
            detail::cpu_scored_fused_levels(m_ffa_plan) == 2;
        // Levels merged in scratch and never stored (reported per chunk).
        m_last_fuse_levels = two_levels ? 2 : 1;
        const FoldType* src =
            m_windows
                ? execute_merges(ts_e, ts_v, scratch)
                : execute_unified(ts_e, ts_v, scratch, false,
                                  /*end_level=*/two_levels ? final - 1 : final);
        const auto nbins       = m_cfg.get_nbins();
        const auto ncoords_cur = m_ffa_plan.get_ncoords()[final];
        const auto offset =
            m_windows ? 0 : m_ffa_plan.get_ncoords_offsets()[final];
        auto& ws = get_workspace();
        // Final coordinates are rows of frequencies (one per accel or jerk
        // trial); the kernels tile rows that share parent rows together.
        // Frequency-only plans are one row.
        const auto row_len = m_is_freq_only
                                 ? ncoords_cur
                                 : m_ffa_plan.get_param_counts()[final].back();
        const auto row_len_prev =
            m_ffa_plan.get_param_counts()[final - 1].back();
        // The level runs in batches whose hits go to the sink before the
        // next (detail::cpu_hit_batch_coords): whole tiles of the one row
        // (frequency-only), or whole row groups (accel: rows that share
        // parent rows, tiled together), so the merges' tiles and step blocks
        // are those of one pass. Accel plans resolve their rows a coordinate
        // batch at a time into the slot after the stored levels
        // (detail::cpu_scored_coord_size); others read the stored level.
        const bool on_the_fly = detail::cpu_final_coords_on_the_fly(m_ffa_plan);
        const SizeType hit_coords =
            m_hit_batch_override.value_or(detail::kCpuHitBatchCoords);
        ConeScoreCtx score_ctx(widths, threshold, m_nthreads,
                               /*timed=*/true, m_cfg.get_score_mode());
        // The lane FFTs of the Fourier scorer, built once per thread.
        std::optional<FourierScoreCtx> fourier_ctx;
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            fourier_ctx.emplace(&score_ctx, nbins, m_cfg.get_nbins_f(),
                                m_nthreads);
        }
        FourierScoreCtx* const fctx = fourier_ctx ? &*fourier_ctx : nullptr;
        timing::SimpleTimer timer;
        timer.start();
        m_source_sums = {};
        if (m_is_freq_only) {
            const SizeType tile  = final_tile_coords();
            const SizeType batch = std::max(tile, (hit_coords / tile) * tile);
            for (SizeType first = 0; first < ncoords_cur; first += batch) {
                run_final_batch(
                    src, {}, nullptr, std::min(batch, ncoords_cur - first),
                    first, two_levels, row_len, row_len_prev, score_ctx, fctx);
                score_ctx.drain(sink);
            }
        } else {
            const SizeType nrows = ncoords_cur / row_len;
            // Scored columns of every row: those of the band, or all.
            const detail::FinalColumns columns =
                band && m_ffa_plan.get_n_params() == 2
                    ? detail::final_columns(m_ffa_plan, *band)
                    : detail::FinalColumns{.first = 0, .count = row_len};
            const SizeType ncols = columns.count;
            score_ctx.columns    = columns;
            score_ctx.row_len    = row_len;
            const SizeType coord_rows =
                on_the_fly ? final_coord_batch_rows() : nrows;
            const SizeType group_rows =
                detail::cpu_final_row_group_rows(m_ffa_plan);
            for (SizeType row0 = 0; row0 < nrows; row0 += coord_rows) {
                const SizeType row1     = std::min(nrows, row0 + coord_rows);
                coord::FFACoord* coords = ws.coords.data() + offset;
                core::AccelBlock block{.row_begin = row0,
                                       .row_end   = row1,
                                       .col_begin = columns.first,
                                       .col_end   = columns.first + ncols};
                std::span<const coord::FFACoord> parents;
                if (m_windows) {
                    const auto first = nearest_parent(row0);
                    const auto end   = nearest_parent(row1 - 1) + 1;
                    const auto buffer =
                        std::span(ws.coords).subspan(coord_rows * row_len);
                    error_check::check_greater_equal(
                        buffer.size(), (end - first) * row_len_prev,
                        "FFA::execute_scored: coordinates not allocated for "
                        "the parents of the final level");
                    resolve_block(buffer, final - 1,
                                  {.row_begin = first,
                                   .row_end   = end,
                                   .col_begin = 0,
                                   .col_end   = row_len_prev});
                    parents = buffer.first((end - first) * row_len_prev);
                    block.parent_row = first;
                } else if (two_levels) {
                    parents = std::span(ws.coords).subspan(
                        m_ffa_plan.get_ncoords_offsets()[final - 1],
                        m_ffa_plan.get_ncoords()[final - 1]);
                }
                if (on_the_fly) {
                    resolve_block(std::span(coords, (row1 - row0) * ncols),
                                  final, block);
                } else {
                    coords += row0 * row_len;
                }
                if (two_levels && row0 == 0) {
                    set_source_sums(src, scratch,
                                    {.coords_prev  = parents.data(),
                                     .coords       = coords,
                                     .ncoords      = row1 * ncols,
                                     .row_len      = ncols,
                                     .row_len_prev = row_len_prev,
                                     .tile_coords  = final_tile_coords()},
                                    row_len, score_ctx);
                }
                // Rows [r, end) of this coordinate batch: whole row groups,
                // up to hit_coords coordinates (at least one group).
                const auto group_end = [&](SizeType r) {
                    const auto key = [&](SizeType row) {
                        const auto& c = coords[(row - row0) * ncols];
                        return std::pair<SizeType, SizeType>{
                            c.i_tail / row_len_prev, c.i_head / row_len_prev};
                    };
                    SizeType end = r + 1;
                    while (end < row1 && key(end) == key(r)) {
                        ++end;
                    }
                    return end;
                };
                for (SizeType r = row0; r < row1;) {
                    SizeType end = group_end(r);
                    if (end - r > group_rows) {
                        warn_row_group(end - r, group_rows);
                    }
                    while (end < row1) {
                        const SizeType next = group_end(end);
                        if ((next - r) * ncols > hit_coords) {
                            break;
                        }
                        end = next;
                    }
                    run_final_batch(src, parents, coords + ((r - row0) * ncols),
                                    (end - r) * ncols, r * ncols, two_levels,
                                    ncols, row_len_prev, score_ctx, fctx);
                    // Accel tiles are visited row group by row group.
                    score_ctx.drain_sorted(sink);
                    r = end;
                }
            }
        }
        const auto wall = static_cast<double>(timer.stop());
        log_level_timing("final+score", final,
                         static_cast<double>(ncoords_cur) * 2.0 *
                             static_cast<double>(nbins),
                         wall);
        m_last_score_time =
            static_cast<float>(std::min(wall, score_ctx.max_seconds()));
    }

    /// The brute fold and the merges of 2 or 4 segments of a sweep
    /// (detail::sweep_merges), up to the level the final one is merged from.
    /// Only what the final profiles in @p band need is computed.
    const FoldType* execute_merges(std::span<const float> ts_e,
                                   std::span<const float> ts_v,
                                   std::span<FoldType> scratch) {
        FoldType* in  = get_workspace().fold_internal.data();
        FoldType* out = scratch.data();
        initialize(ts_e, ts_v, in, out);
        const auto merges = detail::sweep_merges(m_ffa_plan);
        progress::ProgressTracker bar("Computing FFA", merges.size(),
                                      m_show_progress,
                                      progress::ProgressBar::Kind::kFFA);
        SizeType done = 0;
        for (const auto& merge : merges) {
            loki::check_interrupt();
            timing::SimpleTimer timer;
            timer.start();
            const SizeType nsegments = m_ffa_plan.get_nsegments()[merge.level];
            const auto& window       = m_windows->levels[merge.level];
            core::FFAMergeLevel level{.rows      = merge.rows,
                                      .ways      = merge.ways,
                                      .nsegments = nsegments,
                                      .freq      = m_cfg.get_param_limits()[1],
                                      .in        = stored_level(merge.below),
                                      .out       = stored_level(merge.level),
                                      .wanted    = {}};
            if (window.width > 0) {
                level.wanted =
                    std::span(m_windows->wanted)
                        .subspan(window.offset, nsegments * merge.rows.size());
            }
            if constexpr (std::is_same_v<FoldType, float>) {
                core::ffa_merge(in, out, level, m_cfg.get_nbins(), m_nthreads);
            } else {
                core::ffa_complex_merge(in, out, level, m_cfg.get_nbins_f(),
                                        m_cfg.get_nbins(), m_nthreads);
            }
            log_level_timing(
                "merge", merge.level,
                static_cast<double>(nsegments) *
                    static_cast<double>(m_ffa_plan.get_ncoords()[merge.level]) *
                    2.0 * static_cast<double>(m_cfg.get_nbins()),
                static_cast<double>(timer.stop()));
            std::swap(in, out);
            if (m_show_progress) {
                bar.set_leaves(m_ffa_plan.get_ncoords_lb()[merge.level]);
                bar.set_progress(++done);
            }
        }
        bar.mark_as_completed();
        return in;
    }

    /// The window sums of level L-2 (core::FFASourceSums), in the fold buffer
    /// that is free while the last two levels are scored, if they save more
    /// parents than they cost: a sample of the tiles of @p grid tells.
    void set_source_sums(const FoldType* src,
                         std::span<FoldType> scratch,
                         const core::FFAFinalGrid& grid,
                         SizeType ncols_all,
                         const ConeScoreCtx& score_ctx) {
        auto& ws          = get_workspace();
        const auto nbins  = m_cfg.get_nbins();
        const auto widths = score_ctx.widths;
        if (score_ctx.score_mode != detection::ScoreMode::kBoxcarGlrt ||
            !core::can_bound_scores(score_ctx.threshold, widths, nbins)) {
            return;
        }
        const SizeType level       = m_ffa_plan.get_n_levels() - 3;
        const auto stored          = stored_level(level);
        const SizeType per_segment = stored.rows * stored.width;
        const SizeType stride = widths.size() + core::FFASourceSums::kExtra;
        const SizeType size   = 4 * per_segment * stride;
        if (size * sizeof(float) > scratch.size() * sizeof(FoldType)) {
            return;
        }
        FoldType* const free =
            src == scratch.data() ? ws.fold_internal.data() : scratch.data();
        const core::FFASourceSums sums{
            .rows   = std::span(reinterpret_cast<float*>(free), size),
            .level  = stored,
            .stride = stride};
        constexpr bool kFourier = std::is_same_v<FoldType, ComplexType>;
        double share            = 0.0;
        if constexpr (kFourier) {
            share = core::ffa_complex_source_share(src, sums, grid, nbins,
                                                   score_ctx.threshold, widths);
        } else {
            share = core::ffa_source_share(src, sums, grid, nbins,
                                           score_ctx.threshold, widths);
        }
        // Rows of level L-2 to sum (on two grids of shifts in the Fourier
        // domain), and parents that the tiles of the scored columns merge.
        std::span<const core::FFAColumnSpan> wanted;
        if (!sums.level.first.empty()) {
            wanted = std::span(m_windows->wanted)
                         .subspan(m_windows->levels[level].offset,
                                  4 * sums.level.rows);
        }
        double rows = static_cast<double>(4 * per_segment);
        if (!wanted.empty()) {
            rows = 0.0;
            for (const auto& span : wanted) {
                rows += span.lo > span.hi ? 0.0 : span.hi - span.lo + 1.0;
            }
        }
        rows *= kFourier ? 2.0 : 1.0;
        const double parents =
            2.0 * static_cast<double>(m_ffa_plan.get_ncoords()[level + 1]) *
            static_cast<double>(grid.row_len) / static_cast<double>(ncols_all);
        if (share * parents < rows) {
            return;
        }
        m_source_sums = sums;
        if constexpr (kFourier) {
            core::ffa_complex_source_sums(src, sums, wanted, nbins, widths,
                                          m_nthreads);
        } else {
            core::ffa_source_sums(src, sums, wanted, nbins, widths, m_nthreads);
        }
    }
    core::FFASourceSums m_source_sums;
    /// Set while only the final profiles of a band are wanted and four
    /// segments are merged at once: the levels hold no more than they need.
    std::optional<detail::LevelWindows> m_windows;

    /// A final-level row group larger than the planner's bound
    /// (detail::cpu_final_row_group_rows) holds more hits than planned.
    void warn_row_group(SizeType rows, SizeType bound) {
        if (!m_row_group_warned) {
            spdlog::warn("FFA: a final-level row group of {} rows exceeds "
                         "the planned {} rows; its hits are not in the "
                         "memory plan",
                         rows, bound);
            m_row_group_warned = true;
        }
    }

    /// Profiles per tile of the fused final level.
    [[nodiscard]] SizeType final_tile_coords() const {
        return detail::cpu_final_tile_coords(
            m_cfg.get_nbins(), std::is_same_v<FoldType, ComplexType>);
    }

    /// Final-level rows per on-the-fly batch: the planned batch, or fewer
    /// with LOKI_FINAL_COORD_BATCH_KB (test hook for the batch edges).
    [[nodiscard]] SizeType final_coord_batch_rows() const {
        const SizeType planned = detail::cpu_final_coord_batch_rows(m_ffa_plan);
        // NOLINTNEXTLINE(concurrency-mt-unsafe): serial setup, no setenv
        const char* env = std::getenv("LOKI_FINAL_COORD_BATCH_KB");
        if (env == nullptr || env[0] == '\0') {
            return planned;
        }
        char* end = nullptr;
        // NOLINTNEXTLINE(google-runtime-int): std::strtoul return type
        const unsigned long kb = std::strtoul(env, &end, 10);
        if (end == env || *end != '\0' || kb == 0) {
            spdlog::warn("Ignoring invalid LOKI_FINAL_COORD_BATCH_KB='{}'",
                         env);
            return planned;
        }
        return std::min(planned,
                        detail::cpu_final_coord_batch_rows(
                            m_ffa_plan, static_cast<SizeType>(kb) << 10U));
    }

    /// Resolve the coordinates of every level except the final one (accel
    /// plans that resolve the final level on the fly).
    void resolve_coordinates_but_final(std::span<coord::FFACoord> coords) {
        const SizeType final = m_ffa_plan.get_n_levels() - 1;
        error_check::check_greater_equal(
            coords.size(), detail::cpu_scored_coord_size(m_ffa_plan),
            "FFA::execute_scored: coordinates not allocated for enough "
            "levels");
        const auto& counts  = m_ffa_plan.get_param_counts();
        const auto ncoords  = m_ffa_plan.get_ncoords();
        const auto offsets  = m_ffa_plan.get_ncoords_offsets();
        const auto n_params = m_ffa_plan.get_n_params();
        for (SizeType i_level = 1; i_level < final; ++i_level) {
            const auto level_coords =
                coords.subspan(offsets[i_level], ncoords[i_level]);
            core::ffa_taylor_resolve_poly_batch(
                counts[i_level], counts[i_level - 1], m_cfg.get_param_limits(),
                level_coords, i_level, m_cfg.get_tseg_brute(),
                m_cfg.get_nbins(), n_params, m_nthreads);
        }
    }

    /// The accel trial of level L-1 that row @p row of the final level reads.
    [[nodiscard]] SizeType nearest_parent(SizeType row) const {
        const auto& counts = m_ffa_plan.get_param_counts();
        const auto& accel  = m_cfg.get_param_limits()[0];
        const SizeType top = m_ffa_plan.get_n_levels() - 1;
        return psr_utils::get_nearest_idx_analytical(
            psr_utils::get_param_val_at_idx(accel, counts[top][0], row), accel,
            counts[top - 1][0]);
    }

    /// Where the profiles of a level lie in the fold buffers.
    [[nodiscard]] core::FFAStoredLevel stored_level(SizeType level) const {
        const SizeType cols = m_ffa_plan.get_param_counts()[level].back();
        const SizeType rows = m_ffa_plan.get_ncoords()[level] / cols;
        auto stored         = core::FFAStoredLevel::whole(rows, cols);
        if (m_windows && m_windows->levels[level].width > 0) {
            const auto& window = m_windows->levels[level];
            stored.width       = window.width;
            stored.first =
                std::span(m_windows->first)
                    .subspan(window.offset,
                             m_ffa_plan.get_nsegments()[level] * rows);
        }
        return stored;
    }

    /// Resolve a block of a level into `coords`.
    void resolve_block(std::span<coord::FFACoord> coords,
                       SizeType level,
                       const core::AccelBlock& block) const {
        const auto& counts = m_ffa_plan.get_param_counts();
        core::ffa_taylor_resolve_accel_rows(
            counts[level], counts[level - 1], m_cfg.get_param_limits(), coords,
            level, m_cfg.get_tseg_brute(), m_cfg.get_nbins(), block,
            m_nthreads);
    }

    /**
     * @brief Merge (and score) `nbatch` final-level coordinates, starting at
     * coordinate `first` of the level; `coords` holds exactly those, and
     * index @p parents when the level before is merged in scratch too.
     */
    void run_final_batch(const FoldType* src,
                         std::span<const coord::FFACoord> parents,
                         const coord::FFACoord* coords,
                         SizeType nbatch,
                         SizeType first,
                         bool two_levels,
                         SizeType row_len,
                         SizeType row_len_prev,
                         ConeScoreCtx& score_ctx,
                         FourierScoreCtx* fourier_ctx) {
        const SizeType final    = m_cfg.get_niters_ffa();
        const auto nbins        = m_cfg.get_nbins();
        const auto ncoords_cur  = nbatch;
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[final - 1];
        // The bound that skips tiles holds for the single-boxcar score only.
        const float prune_threshold =
            score_ctx.score_mode == detection::ScoreMode::kBoxcarGlrt
                ? score_ctx.threshold
                : 0.0F;
        if constexpr (std::is_same_v<FoldType, float>) {
            error_check::check(!m_is_freq_only,
                               "FFA::run_final_scored: no fused final level "
                               "for time-domain frequency-only plans");
            OffsetScoreCtx shifted{
                .fn = &cone_score_tile, .ctx = &score_ctx, .first = first};
            // About 64 KiB of profiles per tile: L2-resident while scored.
            const SizeType tile = final_tile_coords();
            if (two_levels) {
                core::ffa_final2_scored(
                    src, parents.data(), coords, ncoords_cur,
                    stored_level(final - 2), nbins, row_len, row_len_prev, tile,
                    &offset_score_tile, &shifted, m_nthreads, prune_threshold,
                    score_ctx.widths, m_source_sums);
            } else {
                core::ffa_final_scored(src, coords, ncoords_cur, ncoords_prev,
                                       nbins, row_len, row_len_prev, tile,
                                       &offset_score_tile, &shifted, m_nthreads,
                                       score_ctx.threshold, score_ctx.widths);
            }
        } else {
            // A multiple of the merge step block and of the lane FFT width;
            // about 128 KiB of real profiles.
            const SizeType tile = final_tile_coords();
            OffsetTileCtx shifted{
                .fn = &fourier_score_tile, .ctx = fourier_ctx, .first = first};
            if (m_is_freq_only) {
                const auto offset = m_ffa_plan.get_ncoords_offsets()[final];
                core::ffa_complex_final_tiles_freq(
                    src, get_workspace().coords_freq.data() + offset + first,
                    ncoords_cur, ncoords_prev, m_cfg.get_nbins_f(), nbins, tile,
                    &offset_tile, &shifted, m_nthreads);
            } else if (two_levels) {
                core::ffa_complex_final2_tiles(
                    src, parents.data(), coords, ncoords_cur, parents.size(),
                    stored_level(final - 2), m_cfg.get_nbins_f(), nbins,
                    row_len, row_len_prev, tile, &offset_tile, &shifted,
                    m_nthreads, prune_threshold, score_ctx.widths,
                    m_source_sums);
            } else {
                core::ffa_complex_final_tiles(
                    src, coords, ncoords_cur, ncoords_prev, m_cfg.get_nbins_f(),
                    nbins, row_len, row_len_prev, tile, &offset_tile, &shifted,
                    m_nthreads, score_ctx.threshold, score_ctx.widths);
            }
        }
    }

    void execute_return_to_time_impl(std::span<const float> ts_e,
                                     std::span<const float> ts_v,
                                     std::span<float> fold) {
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            const auto fold_size_time      = m_ffa_plan.get_fold_size_time();
            const auto buffer_size_fourier = m_ffa_plan.get_buffer_size();

            error_check::check_equal(
                ts_e.size(), m_cfg.get_nsamps(),
                "FFACpuEngine::execute: ts_e must have size nsamps");
            error_check::check_equal(
                ts_v.size(), ts_e.size(),
                "FFACpuEngine::execute: ts_v must have size nsamps");
            error_check::check_equal(fold.size(), 2 * buffer_size_fourier,
                                     "FFACpuEngine::execute: fold must have "
                                     "size 2*buffer_size_fourier");

            auto& ws = get_workspace();
            ws.validate_buffer(buffer_size_fourier);
            // Resolve the coordinates for the FFA plan
            if (m_is_freq_only) {
                m_ffa_plan.resolve_coordinates_freq(ws.coords_freq);
            } else {
                m_ffa_plan.resolve_coordinates(ws.coords);
            }

            auto const fold_complex = std::span<ComplexType>(
                reinterpret_cast<ComplexType*>(fold.data()),
                buffer_size_fourier);
            // Execute the FFA plan
            if (!run_cone_bands_fourier(ts_e, ts_v, fold_complex,
                                        ws.fold_internal.data(), nullptr, 0.0F,
                                        {})) {
                execute_unified(ts_e, ts_v, fold_complex,
                                /*output_in_internal_buffer=*/true);
            }
            // IRFFT
            timing::SimpleTimer irfft_timer;
            irfft_timer.start();
            const auto nfft = fold_size_time / m_cfg.get_nbins();
            // The fused final level's transform, so its scores match a scan
            // of this fold bit for bit.
            lane_fft::inverse_batch(ws.fold_internal.data(), fold.data(), nfft,
                                    m_cfg.get_nbins(), m_nthreads);
            log_level_timing("irfft", m_cfg.get_niters_ffa(),
                             static_cast<double>(fold_size_time),
                             static_cast<double>(irfft_timer.stop()));
        }
    }

private:
    search::FFASearchConfig m_cfg;
    bool m_show_progress;
    plans::FFAPlan<FoldType> m_ffa_plan;
    int m_nthreads;
    bool m_is_freq_only;

    // Brute fold for the initial time-domain folding
    std::unique_ptr<BruteFold<FoldType>> m_the_bf;
    std::unique_ptr<BruteFold<float>> m_the_bf_float; // For lossy init
    bool m_use_lossy_init{false};
    std::optional<SizeType> m_fuse_levels_override;
    // Test hooks: smaller hit batches and phase-step table (batch edges).
    std::optional<SizeType> m_hit_batch_override;
    std::optional<SizeType> m_phase_table_override;
    bool m_row_group_warned{false};
    SizeType m_last_fuse_levels{0};
    bool m_level_timing{false};
    float m_last_score_time{0.0F};
    float m_brutefold_time{0.0F};      // Accumulated execute() time
    float m_brutefold_init_time{0.0F}; // Table-build time (constructor)

    // FFA workspace ownership
    memory::FFAWorkspaceCPU<FoldType> m_workspace_storage;
    // The observer pointer that always points to the active workspace.
    memory::FFAWorkspaceCPU<FoldType>* m_workspace_ptr{nullptr};

    [[nodiscard]] memory::FFAWorkspaceCPU<FoldType>& get_workspace() noexcept {
        return *m_workspace_ptr;
    }
    [[nodiscard]] const memory::FFAWorkspaceCPU<FoldType>&
    get_workspace() const noexcept {
        return *m_workspace_ptr;
    }

    /// Benchmark hook: LOKI_FUSE_LEVELS=<n> forces the fusion depth (0
    /// disables).
    void apply_fuse_levels_env() {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): serial setup, no setenv
        const char* env = std::getenv("LOKI_FUSE_LEVELS");
        if (env == nullptr || env[0] == '\0') {
            return;
        }
        char* end = nullptr;
        // NOLINTNEXTLINE(google-runtime-int): std::strtoul return type
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end == env || *end != '\0') {
            spdlog::warn("Ignoring invalid LOKI_FUSE_LEVELS='{}'", env);
            return;
        }
        m_fuse_levels_override = static_cast<SizeType>(v);
        spdlog::info("LOKI_FUSE_LEVELS override: {}", v);
    }

    /// Test hooks for the batch edges: LOKI_HIT_BATCH_COORDS=<n> hands hits
    /// over every n final-level coordinates (whole tiles or rows, at least
    /// one); LOKI_PHASE_TABLE_KB=<n> uses n KiB of the phase-step table.
    /// Both only shrink the planned batches.
    void apply_batch_envs() {
        const auto read = [](const char* name) -> std::optional<SizeType> {
            // NOLINTNEXTLINE(concurrency-mt-unsafe): serial setup, no setenv
            const char* env = std::getenv(name);
            if (env == nullptr || env[0] == '\0') {
                return std::nullopt;
            }
            char* end = nullptr;
            // NOLINTNEXTLINE(google-runtime-int): std::strtoul return type
            const unsigned long v = std::strtoul(env, &end, 10);
            if (end == env || *end != '\0' || v == 0) {
                spdlog::warn("Ignoring invalid {}='{}'", name, env);
                return std::nullopt;
            }
            return static_cast<SizeType>(v);
        };
        if (const auto v = read("LOKI_HIT_BATCH_COORDS")) {
            m_hit_batch_override = std::min(*v, detail::kCpuHitBatchCoords);
        }
        if (const auto v = read("LOKI_PHASE_TABLE_KB")) {
            m_phase_table_override = *v << 10U;
        }
    }

    /// The workspace's phase-step table (complex merges), or the part of it
    /// LOKI_PHASE_TABLE_KB allows.
    [[nodiscard]] std::span<std::byte> phase_step_table() {
        auto& table = get_workspace().phase_steps;
        return std::span<std::byte>(table).first(std::min(
            table.size(), m_phase_table_override.value_or(table.size())));
    }

    /// Benchmark hook: LOKI_FFA_LEVEL_TIMING=1 logs per-level Gfloat/s.
    void apply_level_timing_env() {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): serial setup, no setenv
        const char* env = std::getenv("LOKI_FFA_LEVEL_TIMING");
        m_level_timing  = env != nullptr && env[0] != '\0' && env[0] != '0';
        if (m_level_timing) {
            spdlog::info("LOKI_FFA_LEVEL_TIMING enabled");
        }
    }

    void log_level_timing(std::string_view kind,
                          SizeType level,
                          double floats,
                          double seconds) const {
        if (!m_level_timing) {
            return;
        }
        const double gflops = seconds > 0.0 ? (floats / seconds / 1.0e9) : 0.0;
        spdlog::info(
            "FFA level timing: kind={} level={} floats={:.3e} time_s={:.4f} "
            "Gfloat/s={:.2f}",
            kind, level, floats, seconds, gflops);
    }

    void account_cone_band(float wall_s,
                           const core::ConeBandThreadSeconds& stats) {
        const double thread_sum = stats.brute + stats.merge + stats.score;
        const auto wall         = static_cast<double>(wall_s);
        const double prefix     = stats.prefix_wall;
        const double rest       = std::max(0.0, wall - prefix);
        const double scale      = thread_sum > 0.0 ? rest / thread_sum : 0.0;
        double brute            = prefix + (stats.brute * scale);
        double score            = stats.score * scale;
        if (brute + score > wall && wall > 0.0) {
            const double renorm = wall / (brute + score);
            brute *= renorm;
            score *= renorm;
        }
        m_brutefold_time += static_cast<float>(brute);
        m_last_score_time += static_cast<float>(score);
    }

    /**
     * @brief Run the frequency-only time-domain FFA as cache-resident cone
     * bands.
     *
     * Each band keeps one frequency tile's dependency cone in per-thread
     * scratch for K merge levels. `coords[i].idx` must be monotone; otherwise
     * the band falls back to a plain level. Base segments too long for the
     * scratch of a band are folded first (fused with the first merges where
     * those fit, get_fuse_levels), and the bands start from that stored level.
     * Returns false when fusion is off or there is no merge.
     * A null `fold_result` with a non-null `sink` scores the top tile in
     * scratch, hands the hits to `sink` batch by batch, and stores the
     * levels below in the workspace and `secondary` (at least the full
     * buffer when there are three bands or more).
     */
    [[nodiscard]] bool run_cone_bands(std::span<const float> ts_e,
                                      std::span<const float> ts_v,
                                      FoldType* fold_result,
                                      std::span<FoldType> secondary_buf,
                                      const detail::HitSink* sink,
                                      float threshold,
                                      std::span<const SizeType> widths) {
        if constexpr (!std::is_same_v<FoldType, float>) {
            return false;
        } else {
            if (!m_is_freq_only || m_use_lossy_init || !m_the_bf) {
                return false;
            }
            if (m_fuse_levels_override.has_value() &&
                *m_fuse_levels_override == 0) {
                return false;
            }
            const SizeType levels  = m_cfg.get_niters_ffa() + 1;
            const SizeType n_merge = levels - 1;
            if (n_merge < 1) {
                return false;
            }
            const auto ncoords     = m_ffa_plan.get_ncoords();
            const auto offsets     = m_ffa_plan.get_ncoords_offsets();
            const auto& shapes     = m_ffa_plan.get_fold_shapes_time();
            const SizeType nbins   = m_cfg.get_nbins();
            const SizeType seg_len = m_ffa_plan.get_segment_lens().front();
            const SizeType budget  = detail::cpu_cone_scratch_budget_bytes();
            const SizeType tile_forced = cone_tile_override();
            auto& ws                   = get_workspace();

            std::vector<ConeChoice> steps;
            SizeType done = 0;
            while (done < n_merge) {
                ConeChoice step = choose_cone_step(
                    done, n_merge - done, ncoords, offsets, shapes, nbins,
                    steps.empty() ? seg_len : 0, budget, tile_forced,
                    ws.coords_freq.data());
                if (!step.cone && steps.empty()) {
                    step.k = get_fuse_levels(levels);
                }
                steps.push_back(step);
                done += step.k;
            }
            m_last_fuse_levels = steps.front().k;

            const bool scoring     = sink != nullptr;
            const SizeType n_steps = steps.size();
            auto* internal =
                static_cast<float*>(get_workspace().fold_internal.data());
            auto* user       = static_cast<float*>(fold_result);
            float* secondary = user;
            // Scored: the stored bands alternate between the workspace (even
            // steps) and `secondary_buf` (odd steps); the top band scores in
            // scratch when it is a cone.
            bool odd_stored = false;
            for (SizeType istep = 1; istep < n_steps; istep += 2) {
                odd_stored =
                    odd_stored || !(istep + 1 == n_steps && steps[istep].cone);
            }
            if (scoring && odd_stored) {
                error_check::check_greater_equal(
                    secondary_buf.size(), m_ffa_plan.get_buffer_size(),
                    "FFA::run_cone_bands: secondary buffer too small");
                secondary = secondary_buf.data();
            }

            ConeScoreCtx score_ctx;
            HitDrain drain{.score = &score_ctx, .sink = sink, .error = {}};
            if (scoring) {
                score_ctx =
                    ConeScoreCtx(widths, threshold, m_nthreads,
                                 /*timed=*/false, m_cfg.get_score_mode());
            }

            progress::ProgressTracker bar("Computing FFA", n_merge,
                                          m_show_progress,
                                          progress::ProgressBar::Kind::kFFA);
            const auto run_span    = m_the_bf->runs();
            const auto offset_span = m_the_bf->run_offsets();
            float const* current   = nullptr;
            SizeType progressed    = 0;
            for (SizeType istep = 0; istep < n_steps; ++istep) {
                loki::check_interrupt();
                const ConeChoice& step   = steps[istep];
                const bool last          = istep + 1 == n_steps;
                float* dest              = nullptr;
                const bool score_in_band = scoring && last && step.cone;
                if (!score_in_band) {
                    if (!scoring) {
                        const bool to_user = ((n_steps - 1 - istep) % 2) == 0;
                        dest               = to_user ? user : internal;
                    } else {
                        dest = (istep % 2 == 0) ? internal : secondary;
                    }
                }
                const float brute_before = m_brutefold_time;
                const float score_before = m_last_score_time;
                timing::SimpleTimer step_timer;
                step_timer.start();
                if (step.cone) {
                    std::array<const coord::FFACoordFreq*, 17> coords{};
                    std::array<SizeType, 17> counts{};
                    counts[0] = ncoords[step.done];
                    for (SizeType j = 1; j <= step.k; ++j) {
                        counts[j] = ncoords[step.done + j];
                        coords[j] =
                            ws.coords_freq.data() + offsets[step.done + j];
                    }
                    const bool bottom = istep == 0;
                    core::ConeBandThreadSeconds stats;
                    core::ffa_cone_band_freq(
                        bottom ? nullptr : current, ts_e.data(), ts_v.data(),
                        run_span.data(), offset_span.data(), seg_len, dest,
                        coords.data(), counts.data(), shapes[step.done][0],
                        nbins, step.k, step.tile,
                        score_in_band ? &cone_score_tile : nullptr,
                        score_in_band ? &score_ctx : nullptr, &stats,
                        score_in_band ? hit_batch_coords() : 0,
                        score_in_band ? &drain_batch : nullptr,
                        score_in_band ? &drain : nullptr, m_nthreads,
                        m_cfg.get_nsamps());
                    drain.rethrow();
                    account_cone_band(step_timer.stop(), stats);
                } else if (istep == 0) {
                    if (step.k > 0) {
                        initialize_fused(ts_e, ts_v, dest, step.k);
                    } else {
                        initialize(ts_e, ts_v, dest, nullptr);
                    }
                } else {
                    execute_iter_freq(current, dest, step.done + 1);
                    (void)step_timer.stop();
                }
                if (m_level_timing) {
                    double floats = 0.0;
                    for (SizeType j = 1; j <= step.k; ++j) {
                        const SizeType level = step.done + j;
                        floats += static_cast<double>(shapes[level][0]) *
                                  static_cast<double>(ncoords[level]) * 2.0 *
                                  static_cast<double>(nbins);
                    }
                    log_level_timing(step.cone ? "cone" : "merge", step.done,
                                     floats,
                                     static_cast<double>(step_timer.stop()));
                    if (istep == 0) {
                        const double brute_floats =
                            static_cast<double>(shapes[0][0]) *
                            static_cast<double>(ncoords[0]) * 2.0 *
                            static_cast<double>(nbins);
                        log_level_timing("brute", 0, brute_floats,
                                         static_cast<double>(m_brutefold_time -
                                                             brute_before));
                    }
                    if (score_in_band) {
                        log_level_timing("score", step.done + step.k, floats,
                                         static_cast<double>(m_last_score_time -
                                                             score_before));
                    }
                }
                if (dest != nullptr) {
                    current = dest;
                }
                progressed += step.k;
                if (m_show_progress) {
                    bar.set_leaves(m_ffa_plan.get_ncoords_lb()[progressed]);
                    bar.set_progress(progressed);
                }
            }
            if (scoring && !steps.back().cone) {
                score_stored_fold(current, ncoords.back(), nbins, threshold,
                                  widths, *sink);
            }
            bar.mark_as_completed();
            return true;
        }
    }

    [[nodiscard]] static SizeType cone_tile_override() {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): serial setup, no setenv
        const char* env = std::getenv("LOKI_CONE_TILE");
        if (env == nullptr || env[0] == '\0') {
            return 0;
        }
        char* end = nullptr;
        // NOLINTNEXTLINE(google-runtime-int): std::strtoul return type
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end == env || *end != '\0' || v == 0) {
            return 0;
        }
        return static_cast<SizeType>(v);
    }

    struct ConeChoice {
        SizeType k{1};
        SizeType tile{0};
        bool cone{false};
        SizeType done{0};
    };

    /// The next band, from level @p done. @p seg_len is the length of the base
    /// segments when it starts from the time series, 0 from a stored level.
    [[nodiscard]] ConeChoice
    choose_cone_step(SizeType done,
                     SizeType remain,
                     std::span<const SizeType> ncoords,
                     std::span<const uint32_t> offsets,
                     const std::vector<std::vector<SizeType>>& shapes,
                     SizeType nbins,
                     SizeType seg_len,
                     SizeType budget,
                     SizeType tile_forced,
                     const coord::FFACoordFreq* coords_base) const {
        ConeChoice plain{.k = 1, .tile = 0, .cone = false, .done = done};
        SizeType k_cap      = std::min(remain, SizeType{16});
        const SizeType nseg = shapes[done][0];
        while (k_cap > 0 && (SizeType{1} << k_cap) > nseg) {
            --k_cap;
        }
        if (m_fuse_levels_override.has_value() && *m_fuse_levels_override > 0) {
            k_cap = std::min(k_cap, *m_fuse_levels_override);
        }
        if (k_cap == 0) {
            return plain;
        }
        const bool bottom = seg_len > 0;
        constexpr std::array<SizeType, 5> kTiles{512, 256, 128, 64, 32};
        const SizeType ntiles = tile_forced == 0 ? kTiles.size() : 1;
        for (SizeType k = k_cap; k >= 1; --k) {
            std::array<const coord::FFACoordFreq*, 17> coords{};
            std::array<SizeType, 17> counts{};
            counts[0]      = ncoords[done];
            bool coords_ok = true;
            for (SizeType j = 1; j <= k; ++j) {
                counts[j] = ncoords[done + j];
                if (counts[j] == 0) {
                    coords_ok = false;
                    break;
                }
                coords[j] = coords_base + offsets[done + j];
            }
            if (!coords_ok) {
                continue;
            }
            for (SizeType itile = 0; itile < ntiles; ++itile) {
                const SizeType tile =
                    tile_forced == 0 ? kTiles[itile] : tile_forced;
                const SizeType floats = core::cone_band_working_floats(
                    coords.data(), counts.data(), k, tile, nbins);
                if (floats == 0) {
                    continue;
                }
                SizeType bytes = 2 * floats * sizeof(float);
                if (bottom) {
                    bytes +=
                        (SizeType{1} << k) * (seg_len + 1) * 2 * sizeof(double);
                }
                if (bytes <= budget) {
                    return ConeChoice{
                        .k    = k,
                        .tile = tile,
                        .cone = true,
                        .done = done,
                    };
                }
            }
        }
        return plain;
    }

    /**
     * @brief Fourier frequency-only execution by cone bands (temporal tiling):
     * the brute fold is stored, then groups of levels are merged tile by tile
     * in cache. Same merges and phase steps as the level-by-level path
     * (bit-identical). The final level goes to @p result (the workspace buffer
     * or `scratch`), or with a @p sink the top band is scored in place. Returns
     * false (nothing done) when no band fits the scratch budget or the scoring
     * band would not reach the final level.
     */
    [[nodiscard]] bool
    run_cone_bands_fourier(std::span<const float> ts_e,
                           std::span<const float> ts_v,
                           std::span<FoldType> scratch,
                           FoldType* result,
                           const detail::HitSink* sink,
                           float threshold,
                           std::span<const SizeType> widths) {
        if constexpr (!std::is_same_v<FoldType, ComplexType>) {
            return false;
        } else {
            if (!m_is_freq_only) {
                return false;
            }
            if (m_fuse_levels_override.has_value() &&
                *m_fuse_levels_override == 0) {
                return false;
            }
            const SizeType levels  = m_cfg.get_niters_ffa() + 1;
            const SizeType n_merge = levels - 1;
            if (n_merge < 1) {
                return false;
            }
            const auto ncoords     = m_ffa_plan.get_ncoords();
            const auto offsets     = m_ffa_plan.get_ncoords_offsets();
            const auto& shapes     = m_ffa_plan.get_fold_shapes_time();
            const SizeType nbins   = m_cfg.get_nbins();
            const SizeType nbins_f = m_cfg.get_nbins_f();
            const SizeType seg_len = m_ffa_plan.get_segment_lens().front();
            const SizeType budget  = detail::cpu_cone_scratch_budget_bytes();
            const SizeType tile_forced            = cone_tile_override();
            auto& ws                              = get_workspace();
            const std::span<std::byte> step_table = phase_step_table();

            std::vector<ConeChoice> steps;
            // Whether the first band starts from the time series.
            bool fuse_lossy_bottom = m_use_lossy_init;
            SizeType done          = 0;
            while (done < n_merge) {
                const auto choose = [&](bool from_series) {
                    return choose_cone_step_complex(
                        done, n_merge - done, ncoords, offsets, shapes, nbins_f,
                        from_series ? seg_len : 0, budget, step_table.size(),
                        tile_forced, ws.coords_freq.data());
                };
                ConeChoice step = choose(fuse_lossy_bottom && steps.empty());
                if (fuse_lossy_bottom && steps.empty() && !step.cone) {
                    fuse_lossy_bottom = false;
                    step              = choose(false);
                }
                steps.push_back(step);
                done += step.k;
            }
            // A scoring top band has the final level in cache.
            const bool scoring = sink != nullptr;
            if ((scoring && !steps.back().cone) ||
                std::ranges::none_of(steps, &ConeChoice::cone)) {
                return false;
            }
            m_last_fuse_levels = steps.front().cone ? steps.front().k : 0;

            ConeScoreCtx score_ctx(widths, threshold, m_nthreads,
                                   /*timed=*/true, m_cfg.get_score_mode());
            FourierScoreCtx ctx(&score_ctx, nbins, nbins_f, m_nthreads);
            HitDrain drain{.score = &score_ctx, .sink = sink, .error = {}};
            // Each step writes the buffer its next one reads, the last one
            // `result`.
            std::array<ComplexType*, 2> bufs{ws.fold_internal.data(),
                                             scratch.data()};
            if (result == bufs[1]) {
                std::swap(bufs[0], bufs[1]);
            }
            const SizeType first = steps.size() % 2;
            if (!fuse_lossy_bottom) {
                initialize(ts_e, ts_v, bufs[first], bufs[1 - first]);
            }
            const ComplexType* current =
                fuse_lossy_bottom ? nullptr : bufs[first];
            progress::ProgressTracker bar("Computing FFA", n_merge,
                                          m_show_progress,
                                          progress::ProgressBar::Kind::kFFA);
            for (SizeType istep = 0; istep < steps.size(); ++istep) {
                loki::check_interrupt();
                const ConeChoice& step = steps[istep];
                const bool last        = istep + 1 == steps.size();
                const bool score_last  = last && scoring;
                ComplexType* dest =
                    score_last ? nullptr : bufs[(steps.size() - 1 - istep) % 2];
                timing::SimpleTimer step_timer;
                step_timer.start();
                if (step.cone) {
                    std::array<const coord::FFACoordFreq*, 17> coords{};
                    std::array<SizeType, 17> counts{};
                    counts[0] = ncoords[step.done];
                    for (SizeType j = 1; j <= step.k; ++j) {
                        counts[j] = ncoords[step.done + j];
                        coords[j] =
                            ws.coords_freq.data() + offsets[step.done + j];
                    }
                    const bool bottom_lossy = (istep == 0) && fuse_lossy_bottom;
                    core::ConeBandThreadSeconds stats;
                    core::ffa_complex_cone_band_freq(
                        bottom_lossy ? nullptr : current, dest, coords.data(),
                        counts.data(), shapes[step.done][0], nbins_f, nbins,
                        step.k, step.tile,
                        score_last ? &fourier_score_tile : nullptr,
                        score_last ? &ctx : nullptr, step_table,
                        score_last ? hit_batch_coords() : 0,
                        score_last ? &drain_batch : nullptr,
                        score_last ? &drain : nullptr, m_nthreads,
                        bottom_lossy ? ts_e.data() : nullptr,
                        bottom_lossy ? ts_v.data() : nullptr,
                        bottom_lossy ? m_the_bf_float->runs().data() : nullptr,
                        bottom_lossy ? m_the_bf_float->run_offsets().data()
                                     : nullptr,
                        bottom_lossy ? seg_len : 0,
                        bottom_lossy ? &stats : nullptr, m_cfg.get_nsamps());
                    drain.rethrow();
                    if (bottom_lossy) {
                        const auto wall =
                            static_cast<double>(step_timer.stop());
                        const double prefix     = stats.prefix_wall;
                        const double rest       = std::max(0.0, wall - prefix);
                        const double thread_sum = stats.brute + stats.merge;
                        const double brute_s =
                            prefix + (thread_sum > 0.0
                                          ? rest * (stats.brute / thread_sum)
                                          : 0.0);
                        m_brutefold_time +=
                            static_cast<float>(std::min(wall, brute_s));
                    }
                } else {
                    execute_iter_freq(current, dest, step.done + 1);
                }
                if (m_level_timing) {
                    double floats = 0.0;
                    for (SizeType j = 1; j <= step.k; ++j) {
                        const SizeType level = step.done + j;
                        floats += static_cast<double>(shapes[level][0]) *
                                  static_cast<double>(ncoords[level]) * 2.0 *
                                  static_cast<double>(nbins);
                    }
                    log_level_timing(step.cone ? "cone" : "merge", step.done,
                                     floats,
                                     static_cast<double>(step_timer.stop()));
                }
                current = dest;
                if (m_show_progress) {
                    const SizeType level = step.done + step.k;
                    bar.set_leaves(m_ffa_plan.get_ncoords_lb()[level]);
                    bar.set_progress(level);
                }
            }
            bar.mark_as_completed();
            m_last_score_time = static_cast<float>(score_ctx.max_seconds());
            return true;
        }
    }

    /// choose_cone_step for complex folds: the phase steps of one tile must
    /// also fit the step table.
    [[nodiscard]] ConeChoice
    choose_cone_step_complex(SizeType done,
                             SizeType remain,
                             std::span<const SizeType> ncoords,
                             std::span<const uint32_t> offsets,
                             const std::vector<std::vector<SizeType>>& shapes,
                             SizeType nbins_f,
                             SizeType seg_len,
                             SizeType budget,
                             SizeType table_bytes,
                             SizeType tile_forced,
                             const coord::FFACoordFreq* coords_base) const {
        ConeChoice plain{.k = 1, .tile = 0, .cone = false, .done = done};
        SizeType k_cap      = std::min(remain, SizeType{16});
        const SizeType nseg = shapes[done][0];
        while (k_cap > 0 && (SizeType{1} << k_cap) > nseg) {
            --k_cap;
        }
        if (m_fuse_levels_override.has_value() && *m_fuse_levels_override > 0) {
            k_cap = std::min(k_cap, *m_fuse_levels_override);
        }
        constexpr std::array<SizeType, 5> kTiles{512, 256, 128, 64, 32};
        const SizeType ntiles = tile_forced == 0 ? kTiles.size() : 1;
        for (SizeType k = k_cap; k >= 1; --k) {
            std::array<const coord::FFACoordFreq*, 17> coords{};
            std::array<SizeType, 17> counts{};
            counts[0] = ncoords[done];
            for (SizeType j = 1; j <= k; ++j) {
                counts[j] = ncoords[done + j];
                coords[j] = coords_base + offsets[done + j];
            }
            for (SizeType itile = 0; itile < ntiles; ++itile) {
                const SizeType tile =
                    tile_forced == 0 ? kTiles[itile] : tile_forced;
                const SizeType elems = core::cone_band_working_floats(
                    coords.data(), counts.data(), k, tile, nbins_f);
                if (elems == 0) {
                    continue;
                }
                SizeType bytes    = 2 * elems * sizeof(ComplexType);
                SizeType step_cap = tile;
                if (seg_len > 0) {
                    if ((tile >> k) < 4) {
                        continue;
                    }
                    bytes +=
                        (SizeType{1} << k) * (seg_len + 1) * 2 * sizeof(double);
                    step_cap = counts[k];
                }
                if (bytes <= budget && core::cone_band_tile_step_bytes(
                                           coords.data(), counts.data(), k,
                                           step_cap) <= table_bytes) {
                    return ConeChoice{
                        .k = k, .tile = tile, .cone = true, .done = done};
                }
            }
        }
        return plain;
    }

    /**
     * @brief Log the fold shapes and the memory this engine's path uses.
     *
     * A standalone engine (`scored` false) serves execute(): its workspace
     * and the caller's fold, each the plan's full buffer. A sweep engine on a
     * shared workspace (`scored` true) runs execute_scored() only, whose
     * ping-pong buffers exclude the levels merged in scratch (and hold less
     * for a band) and whose accel coordinates are resolved in batches
     * (detail::cpu_scored_buffer_size and cpu_sweep_coord_size).
     */
    void log_info(bool scored) {
        if (timing::quiet()) {
            return;
        }
        const auto& fold_shapes = m_ffa_plan.get_fold_shapes();
        spdlog::debug("P-FFA [{}] -> [{}]",
                      fmt::join(fold_shapes.front(), ", "),
                      fmt::join(fold_shapes.back(), ", "));
        const SizeType buffer_size =
            scored ? detail::cpu_scored_buffer_size(m_ffa_plan)
                   : m_ffa_plan.get_buffer_size();
        const auto memory_buffer_gb =
            static_cast<float>(2 * buffer_size * sizeof(FoldType)) /
            static_cast<float>(utils::kBytesPerGB);
        const SizeType coord_size =
            scored ? detail::cpu_sweep_coord_size(m_ffa_plan)
                   : m_ffa_plan.get_coord_size();
        const auto memory_coord_gb =
            m_ffa_plan.get_coord_size() == 0
                ? 0.0F
                : m_ffa_plan.get_coord_memory_usage() *
                      static_cast<float>(coord_size) /
                      static_cast<float>(m_ffa_plan.get_coord_size());
        spdlog::debug("FFA Memory Usage{}: {:.2f} GB + {:.2f} GB (coords)",
                      scored ? " (scored)" : "", memory_buffer_gb,
                      memory_coord_gb);
    }

    void initialize_brute_fold() {
        const auto t_ref =
            m_is_freq_only ? 0.0 : m_ffa_plan.get_tsegments()[0] / 2.0;
        const auto freqs_arr = m_ffa_plan.compute_param_grid(0).back();

        // Check if we need lossy initialization (ComplexType with large nbins)
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            if (m_cfg.get_nbins() > m_cfg.get_nbins_min_lossy_bf()) {
                m_use_lossy_init = true;
                m_the_bf_float   = std::make_unique<BruteFold<float>>(
                    freqs_arr, m_ffa_plan.get_segment_lens()[0],
                    m_cfg.get_nbins(), m_cfg.get_nsamps(), m_cfg.get_tsamp(),
                    t_ref, Exec::cpu(m_nthreads));
                spdlog::debug(
                    "Using lossy initialization (time->freq) for nbins={}",
                    m_cfg.get_nbins());
                return;
            }
        }

        // Normal initialization
        m_the_bf = std::make_unique<BruteFold<FoldType>>(
            freqs_arr, m_ffa_plan.get_segment_lens()[0], m_cfg.get_nbins(),
            m_cfg.get_nsamps(), m_cfg.get_tsamp(), t_ref,
            Exec::cpu(m_nthreads));
    }

    void initialize(std::span<const float> ts_e,
                    std::span<const float> ts_v,
                    FoldType* init_buffer,
                    FoldType* temp_buffer) {
        timing::SimpleTimer timer;
        timer.start();
        const SizeType level0_fold_size =
            m_ffa_plan.get_fold_shapes()[0][0] * m_ffa_plan.get_ncoords()[0] *
            2 *
            (std::is_same_v<FoldType, float> ? m_cfg.get_nbins()
                                             : m_cfg.get_nbins_f());
        if constexpr (std::is_same_v<FoldType, ComplexType>) {
            if (m_use_lossy_init) {
                // Lossy path: use time-domain BruteFold, then RFFT to frequency
                // domain
                const auto brute_fold_size_time =
                    m_the_bf_float->get_fold_size();

                // Use temp_buffer for time-domain output
                // temp_buffer is ComplexType*, reinterpret as float* for
                // time-domain data
                auto const real_temp_view =
                    std::span<float>(reinterpret_cast<float*>(temp_buffer),
                                     brute_fold_size_time);
                m_the_bf_float->execute(ts_e, ts_v, real_temp_view);

                // Forward transform from temp_buffer (real) to init_buffer
                // (complex)
                const auto nfft = brute_fold_size_time / m_cfg.get_nbins();
                const auto bf_complex_size = nfft * m_cfg.get_nbins_f();
                lane_fft::forward_batch(real_temp_view.data(), init_buffer,
                                        nfft, m_cfg.get_nbins(), m_nthreads);
                if (level0_fold_size > bf_complex_size) {
                    std::fill(init_buffer + bf_complex_size,
                              init_buffer + level0_fold_size,
                              ComplexType(0.0F, 0.0F));
                }
                m_brutefold_time += timer.stop();
                return;
            }
        }
        // Normal path (float or ComplexType with nbins <= 64)
        const auto bf_fold_size = m_the_bf->get_fold_size();
        m_the_bf->execute(ts_e, ts_v, std::span(init_buffer, bf_fold_size));
        if (level0_fold_size > bf_fold_size) {
            std::fill(init_buffer + bf_fold_size,
                      init_buffer + level0_fold_size, FoldType{});
        }
        m_brutefold_time += timer.stop();
    }

    /**
     * @brief Number of FFA merge levels to fuse into the brute fold.
     *
     * Fusion processes tiles of 2^k adjacent brute-fold segments entirely in
     * a per-thread cache-resident scratch (see
     * core::brute_fold_ffa_fused_freq), saving the DRAM round trips of the
     * first k merge levels. It is limited to the time-domain, frequency-only
     * path; k is detail::cpu_fuse_levels (the planner counts its scratch), or
     * the LOKI_FUSE_LEVELS benchmark override.
     *
     * @return 0 when fusion does not apply.
     */
    [[nodiscard]] SizeType get_fuse_levels(SizeType levels) const {
        if constexpr (!std::is_same_v<FoldType, float>) {
            return 0;
        } else {
            if (!m_is_freq_only || levels < 2 || m_use_lossy_init ||
                !m_the_bf) {
                return 0;
            }
            if (m_fuse_levels_override.has_value()) {
                const SizeType nseg0 = m_ffa_plan.get_fold_shapes_time()[0][0];
                SizeType forced = std::min(*m_fuse_levels_override, levels - 1);
                while (forced > 0 && (nseg0 % (SizeType{1} << forced)) != 0) {
                    --forced;
                }
                return forced;
            }
            return detail::cpu_fuse_levels(m_ffa_plan);
        }
    }

    /// Fused brute fold + first `fuse_levels` merges (time domain, freq-only).
    void initialize_fused(std::span<const float> ts_e,
                          std::span<const float> ts_v,
                          FoldType* level_out,
                          SizeType fuse_levels) {
        if constexpr (std::is_same_v<FoldType, float>) {
            timing::SimpleTimer timer;
            timer.start();
            const auto& ws = get_workspace();
            std::vector<const coord::FFACoordFreq*> coords_levels(fuse_levels +
                                                                  1);
            const auto ncoords         = m_ffa_plan.get_ncoords();
            const auto ncoords_offsets = m_ffa_plan.get_ncoords_offsets();
            for (SizeType j = 1; j <= fuse_levels; ++j) {
                coords_levels[j] = ws.coords_freq.data() + ncoords_offsets[j];
            }
            core::brute_fold_ffa_fused_freq(
                ts_e.data(), ts_v.data(), level_out, m_the_bf->runs().data(),
                m_the_bf->run_offsets().data(), coords_levels.data(),
                ncoords.data(), m_ffa_plan.get_fold_shapes_time()[0][0],
                ncoords[0], m_ffa_plan.get_segment_lens()[0], m_cfg.get_nbins(),
                fuse_levels, m_nthreads, ts_e.size());
            // Reported as brute-fold time: it covers the brute fold plus the
            // first `fuse_levels` merges.
            m_brutefold_time += timer.stop();
        }
    }

    /**
     * @brief Brute fold and merge levels [1, end_level) by ping-pong between
     * the workspace and `fold`; returns the buffer holding the last level.
     *
     * end_level = 0 runs every level. The ping-pong parity puts the full
     * result in `fold` (or in the workspace with output_in_internal_buffer).
     */
    FoldType* execute_unified(std::span<const float> ts_e,
                              std::span<const float> ts_v,
                              std::span<FoldType> fold,
                              bool output_in_internal_buffer = false,
                              SizeType end_level             = 0) {
        const auto levels = m_cfg.get_niters_ffa() + 1;
        if (end_level == 0) {
            end_level = levels;
        }
        error_check::check_greater_equal(
            levels, 2,
            "FFA::execute_unified: levels must be greater than or equal "
            "to 2");

        auto& ws = get_workspace();
        // Use fold_internal from workspace and output fold for ping-pong
        FoldType* fold_internal_ptr = ws.fold_internal.data();
        FoldType* fold_result_ptr   = fold.data();

        FoldType* current_in_ptr  = nullptr;
        FoldType* current_out_ptr = nullptr;

        // Number of internal ping-pong iterations (excluding the final write)
        const SizeType internal_iters = levels - 2;
        // Determine starting configuration to ensure final result lands in the
        // correct side of the ping-pong table
        const bool odd_swaps        = (internal_iters % 2) == 1;
        const bool init_in_internal = (odd_swaps == output_in_internal_buffer);
        if (init_in_internal) {
            // init -> internal,
            // odd swaps -> ends in result, even swaps -> ends in internal
            current_in_ptr  = fold_internal_ptr;
            current_out_ptr = fold_result_ptr;
        } else {
            // init -> result,
            // even swaps -> ends in result, odd swaps -> ends in internal
            current_in_ptr  = fold_result_ptr;
            current_out_ptr = fold_internal_ptr;
        }

        m_last_fuse_levels = 0;
        // Initialize in the current buffer (using optional temp buffer)
        const float brute_before = m_brutefold_time;
        initialize(ts_e, ts_v, current_in_ptr, current_out_ptr);
        if (m_level_timing) {
            const auto nseg0   = m_ffa_plan.get_fold_shapes_time()[0][0];
            const auto ncoord0 = m_ffa_plan.get_ncoords().front();
            const double floats =
                static_cast<double>(nseg0) * ncoord0 * 2.0 * m_cfg.get_nbins();
            log_level_timing(
                "brute", 0, floats,
                static_cast<double>(m_brutefold_time - brute_before));
        }

        progress::ProgressTracker bar("Computing FFA", levels - 1,
                                      m_show_progress,
                                      progress::ProgressBar::Kind::kFFA);

        FoldType* last_written = current_in_ptr;
        for (SizeType i_level = 1; i_level < end_level; ++i_level) {
            loki::check_interrupt();
            timing::SimpleTimer level_timer;
            level_timer.start();
            if (m_is_freq_only) {
                execute_iter_freq(current_in_ptr, current_out_ptr, i_level);
            } else {
                execute_iter(current_in_ptr, current_out_ptr, i_level);
            }
            if (m_level_timing) {
                const auto nseg = m_ffa_plan.get_fold_shapes_time()[i_level][0];
                const auto ncoord   = m_ffa_plan.get_ncoords()[i_level];
                const double floats = static_cast<double>(nseg) * ncoord * 2.0 *
                                      m_cfg.get_nbins();
                log_level_timing("merge", i_level, floats,
                                 static_cast<double>(level_timer.stop()));
            }
            last_written = current_out_ptr;
            // Ping-pong buffers (unless it's the final iteration)
            if (i_level < levels - 1) {
                std::swap(current_in_ptr, current_out_ptr);
            }
            if (m_show_progress) {
                bar.set_leaves(m_ffa_plan.get_ncoords_lb()[i_level]);
                bar.set_progress(i_level);
            }
        }
        bar.mark_as_completed();
        return last_written;
    }

    void execute_iter_freq(const FoldType* __restrict__ fold_in,
                           FoldType* __restrict__ fold_out,
                           SizeType i_level) {
        const auto nbins        = m_cfg.get_nbins();
        const auto nbins_f      = m_cfg.get_nbins_f();
        const auto nsegments    = m_ffa_plan.get_fold_shapes_time()[i_level][0];
        const auto ncoords_cur  = m_ffa_plan.get_ncoords()[i_level];
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[i_level - 1];
        const auto ncoords_offset = m_ffa_plan.get_ncoords_offsets()[i_level];
        // Get the coordinates for the current level
        const auto& ws = get_workspace();
        auto const coords_cur_span =
            std::span(ws.coords_freq).subspan(ncoords_offset, ncoords_cur);
        if constexpr (std::is_same_v<FoldType, float>) {
            core::ffa_iter_freq(fold_in, fold_out, coords_cur_span.data(),
                                ncoords_cur, ncoords_prev, nsegments, nbins,
                                m_nthreads);
        } else {
            core::ffa_complex_iter_freq(fold_in, fold_out,
                                        coords_cur_span.data(), ncoords_cur,
                                        ncoords_prev, nsegments, nbins_f, nbins,
                                        phase_step_table(), m_nthreads);
        }
    }

    void execute_iter(const FoldType* __restrict__ fold_in,
                      FoldType* __restrict__ fold_out,
                      SizeType i_level) {
        const auto nbins        = m_cfg.get_nbins();
        const auto nbins_f      = m_cfg.get_nbins_f();
        const auto nsegments    = m_ffa_plan.get_fold_shapes_time()[i_level][0];
        const auto ncoords_cur  = m_ffa_plan.get_ncoords()[i_level];
        const auto ncoords_prev = m_ffa_plan.get_ncoords()[i_level - 1];
        const auto ncoords_offset = m_ffa_plan.get_ncoords_offsets()[i_level];
        // Get the coordinates for the current level
        const auto& ws = get_workspace();
        auto const coords_cur_span =
            std::span(ws.coords).subspan(ncoords_offset, ncoords_cur);

        if constexpr (std::is_same_v<FoldType, float>) {
            core::ffa_iter(fold_in, fold_out, coords_cur_span.data(),
                           ncoords_cur, ncoords_prev, nsegments, nbins,
                           m_nthreads);

        } else {
            core::ffa_complex_iter(fold_in, fold_out, coords_cur_span.data(),
                                   ncoords_cur, ncoords_prev, nsegments,
                                   nbins_f, nbins, phase_step_table(),
                                   m_nthreads);
        }
    }
}; // End FFACpuEngine definition

} // namespace

namespace detail {

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>>
make_ffa_cpu(const search::FFASearchConfig& cfg, bool show_progress) {
    return std::make_unique<FFACpuEngine<FoldType>>(cfg, show_progress);
}

template <SupportedFoldType FoldType>
std::unique_ptr<FFAEngine<FoldType>>
make_ffa_cpu(memory::FFAWorkspaceCPU<FoldType>& workspace,
             const search::FFASearchConfig& cfg,
             bool show_progress) {
    return std::make_unique<FFACpuEngine<FoldType>>(workspace, cfg,
                                                    show_progress);
}

template std::unique_ptr<FFAEngine<float>>
make_ffa_cpu<float>(const search::FFASearchConfig&, bool);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_cpu<ComplexType>(const search::FFASearchConfig&, bool);

template std::unique_ptr<FFAEngine<float>> make_ffa_cpu<float>(
    memory::FFAWorkspaceCPU<float>&, const search::FFASearchConfig&, bool);
template std::unique_ptr<FFAEngine<ComplexType>>
make_ffa_cpu<ComplexType>(memory::FFAWorkspaceCPU<ComplexType>&,
                          const search::FFASearchConfig&,
                          bool);

} // namespace detail

} // namespace loki::algorithms

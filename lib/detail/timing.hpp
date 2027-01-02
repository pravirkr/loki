#pragma once

#include <chrono>

namespace loki::timing {

/**
 * @brief High-resolution timer for measuring code sections.
 *
 * Uses std::chrono::steady_clock for monotonic, high-resolution timing.
 * Not thread-safe - each thread should have its own instance.
 */
class SimpleTimer {
    using Clock     = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

public:
    SimpleTimer() = default;

    /**
     * @brief Starts the timer.
     */
    void start() noexcept { m_start = Clock::now(); }

    /**
     * @brief Stops the timer and returns elapsed time in seconds.
     * @return Elapsed time in seconds since start()
     */
    [[nodiscard]] float stop() const {
        const auto end = Clock::now();
        return std::chrono::duration<float>(end - m_start).count();
    }

private:
    TimePoint m_start{Clock::now()};
};

namespace detail {
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): per-thread state
inline thread_local int t_quiet_depth = 0;
} // namespace detail

// QuietScope marks the calling thread quiet while it lives (the `quiet`
// argument of the compute_ffa functions): engine detail lines that check
// quiet() stay silent. Thread-local, so the log level, the sinks and other
// threads' logging are untouched, and concurrent calls cannot leave the
// level changed. Scopes nest.
class QuietScope {
public:
    explicit QuietScope(bool quiet) : m_quiet(quiet) {
        if (m_quiet) {
            ++detail::t_quiet_depth;
        }
    }
    ~QuietScope() noexcept {
        if (m_quiet) {
            --detail::t_quiet_depth;
        }
    }

    QuietScope(const QuietScope&)            = delete;
    QuietScope& operator=(const QuietScope&) = delete;
    QuietScope(QuietScope&&)                 = delete;
    QuietScope& operator=(QuietScope&&)      = delete;

private:
    bool m_quiet;
};

// Whether a QuietScope is alive on this thread.
[[nodiscard]] inline bool quiet() noexcept { return detail::t_quiet_depth > 0; }

} // namespace loki::timing

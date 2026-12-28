#include "lib/detail/progress.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <sys/wait.h>
#include <unistd.h>

#include "loki/common/progress.hpp"
#include "loki/common/types.hpp"

namespace {

using loki::ProgressMode;
using loki::SizeType;
using loki::progress::MultiprocessProgressTracker;
using loki::progress::ProgressBar;
using loki::progress::ProgressTracker;

// Everything written to stdout (the C stream) while fn runs.
template <typename Fn> std::string capture_stdout(Fn&& fn) {
    std::fflush(stdout);
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): closed below
    std::FILE* tmp = std::tmpfile();
    REQUIRE(tmp != nullptr);
    const int saved = dup(STDOUT_FILENO);
    REQUIRE(saved >= 0);
    dup2(fileno(tmp), STDOUT_FILENO); // NOLINT(misc-include-cleaner): POSIX
    std::forward<Fn>(fn)();
    std::fflush(stdout);
    dup2(saved, STDOUT_FILENO);
    close(saved);
    std::string out;
    REQUIRE(std::fseek(tmp, 0, SEEK_SET) == 0);
    for (int c = std::fgetc(tmp); c != EOF; c = std::fgetc(tmp)) {
        out += static_cast<char>(c);
    }
    std::fclose(tmp); // NOLINT(cppcoreguidelines-owning-memory): see above
    return out;
}

// Restores the process-wide mode at the end of a test.
struct ModeScope {
    explicit ModeScope(ProgressMode mode) : m_prev(loki::get_progress_mode()) {
        loki::set_progress_mode(mode);
    }
    ~ModeScope() { loki::set_progress_mode(m_prev); }
    ModeScope(const ModeScope&)            = delete;
    ModeScope& operator=(const ModeScope&) = delete;
    ModeScope(ModeScope&&)                 = delete;
    ModeScope& operator=(ModeScope&&)      = delete;

private:
    ProgressMode m_prev;
};

void run_bar(bool show, SizeType n = 8) {
    ProgressTracker bar("Computing scheme", n, show);
    for (SizeType i = 1; i <= n; ++i) {
        bar.set_progress(i);
    }
    bar.mark_as_completed();
}

} // namespace

TEST_CASE("progress mode names", "[progress]") {
    for (const auto m : {ProgressMode::kAuto, ProgressMode::kRich,
                         ProgressMode::kPlain, ProgressMode::kOff}) {
        REQUIRE(loki::parse_progress_mode(loki::to_string(m)) == m);
    }
    REQUIRE_THROWS_AS(loki::parse_progress_mode("fancy"),
                      std::invalid_argument);
}

TEST_CASE("show_progress=false writes nothing in any mode", "[progress]") {
    for (const auto m : {ProgressMode::kAuto, ProgressMode::kRich,
                         ProgressMode::kPlain, ProgressMode::kOff}) {
        const ModeScope scope(m);
        REQUIRE(capture_stdout([] { run_bar(/*show=*/false); }).empty());
        // A bar destroyed without an explicit completion, too.
        REQUIRE(capture_stdout([] {
                    const ProgressTracker bar("x", 4, /*show=*/false);
                }).empty());
    }
}

TEST_CASE("off mode writes nothing", "[progress]") {
    const ModeScope scope(ProgressMode::kOff);
    REQUIRE(capture_stdout([] { run_bar(/*show=*/true); }).empty());
}

TEST_CASE("plain mode prints quarters and a final line", "[progress]") {
    const ModeScope scope(ProgressMode::kPlain);
    const auto out = capture_stdout([] { run_bar(/*show=*/true, 8); });
    REQUIRE(out.find('\033') == std::string::npos);
    REQUIRE(out.find('\r') == std::string::npos);
    // 25 %, 50 %, 75 % and the completed line.
    REQUIRE(std::ranges::count(out, '\n') == 4);
    REQUIRE(out.find(" 25%") != std::string::npos);
    REQUIRE(out.find("100%") != std::string::npos);
    REQUIRE(out.starts_with("Computing scheme"));
}

TEST_CASE("plain mode with several tasks prints the overall count",
          "[progress]") {
    const ModeScope scope(ProgressMode::kPlain);
    const auto out = capture_stdout([] {
        MultiprocessProgressTracker tracker("Pruning tree");
        tracker.start();
        for (int t = 0; t < 4; ++t) {
            const int id = tracker.add_task("Pruning segment", 10);
            ProgressTracker task(&tracker, id);
            task.set_progress(5);
            task.set_progress(10);
        }
        tracker.stop();
    });
    REQUIRE(out.find('\033') == std::string::npos);
    REQUIRE(out.find("Pruning segment") == std::string::npos);
    REQUIRE(out.find("4/4") != std::string::npos);
}

TEST_CASE("rich mode leaves the terminal as it found it", "[progress]") {
    const ModeScope scope(ProgressMode::kRich);
    const auto out = capture_stdout([] { run_bar(/*show=*/true); });
    // Cursor hidden and line wrapping off while live, both restored last;
    // a transient bar leaves nothing behind it.
    REQUIRE(out.starts_with("\033[?25l\033[?7l"));
    REQUIRE(out.ends_with("\033[?7h\033[?25h"));
}

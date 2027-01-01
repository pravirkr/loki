#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <highfive/highfive.hpp>

#include "loki/algorithms/ep_regions.hpp"
#include "loki/search/configs.hpp"

#include "lib/pipelines/ep_sweep_common.hpp"
#include "lib/search/cands.hpp"

#include "temp_dir.hpp"

namespace {

loki::search::PulsarSearchConfig writer_cfg() {
    return {1U << 16U,
            64e-6,
            32,
            1.0,
            std::vector<loki::ParamLimit>{{.min = 140.0, .max = 145.0}},
            0.3,
            1.5,
            false,
            1};
}

loki::pipelines::detail::EPResultPayload payload(std::string name,
                                                 loki::SizeType n) {
    loki::pipelines::detail::EPResultPayload result;
    result.run_name     = std::move(name);
    result.nparams      = 1;
    result.snail_scheme = {0, 1, 2};
    result.leaves.resize(n * 6, 142.0);
    result.scores.resize(n, 5.0F);
    result.scores_ep.resize(n, 4.0F);
    result.gflops = 2.0;
    return result;
}

} // namespace

TEST_CASE("EP sweep writer and direct appends write the same runs",
          "[ep_writer]") {
    const loki::test::TempDir dir("loki-ep-writer-layout");
    const auto cfg = writer_cfg();
    const std::vector<loki::algorithms::EPChunkConfig> chunks{
        {.cfg               = cfg,
         .threshold_scheme  = {1.0F},
         .branching_pattern = {2.0F},
         .nsegments         = 3}};
    using loki::pipelines::detail::EPSweepFile;
    EPSweepFile appended(dir / "appended.h5", chunks, cfg, 0.1F, "taylor", 0.1F,
                         "cpu", {});
    loki::pipelines::detail::EPSweepWriter writer(dir / "direct.h5", chunks,
                                                  cfg, 0.1F, "taylor", 0.1F);
    for (loki::SizeType i = 0; i < 16; ++i) {
        auto run = payload(fmt::format("run_{:03d}", i), i == 0 ? 0 : 100);
        loki::search::PruneResultWriter append(
            appended.path(), loki::search::PruneResultWriter::Mode::kAppend,
            EPSweepFile::group(0));
        append.write_run_results(
            run.run_name, run.snail_scheme, {std::span<double>(run.leaves), {}},
            {std::span<float>(run.scores), {}},
            {std::span<float>(run.scores_ep), {}}, run.gflops,
            run.scores.size(), run.nparams, run.stats);
        writer.submit(std::move(run));
    }
    CHECK(writer.finish(1.0F) == 32.0);
    CHECK_FALSE(std::filesystem::exists(dir / "appended.h5"));
    CHECK(appended.finish(1.0F) == 32.0);
    const HighFive::File direct((dir / "direct.h5").string(),
                                HighFive::File::ReadOnly);
    const HighFive::File reference((dir / "appended.h5").string(),
                                   HighFive::File::ReadOnly);
    // Root-group attributes: HDF5 1.10 cannot list them on a file handle.
    CHECK(direct.getGroup("/").listAttributeNames() ==
          reference.getGroup("/").listAttributeNames());
    for (loki::SizeType i = 0; i < 16; ++i) {
        const auto path = fmt::format("chunks/chunk_0000/runs/run_{:03d}", i);
        CHECK(direct.getGroup(path).listObjectNames() ==
              reference.getGroup(path).listObjectNames());
        CHECK(direct.getDataSet(path + "/param_sets").getDimensions() ==
              reference.getDataSet(path + "/param_sets").getDimensions());
        std::vector<float> a, b;
        direct.getDataSet(path + "/scores").read(a);
        reference.getDataSet(path + "/scores").read(b);
        CHECK(a == b);
    }
}

TEST_CASE("EP sweep writer propagates asynchronous write failures",
          "[ep_writer]") {
    const loki::test::TempDir dir("loki-ep-writer-error");
    const auto path = dir / "ep_writer_error.h5";
    const auto cfg  = writer_cfg();
    const std::vector<loki::algorithms::EPChunkConfig> chunks{
        {.cfg = cfg, .threshold_scheme = {}, .branching_pattern = {}}};
    loki::pipelines::detail::EPSweepWriter writer(path, chunks, cfg, 0.1F,
                                                  "taylor", 0.1F);
    writer.submit(payload("duplicate", 0));
    try {
        writer.submit(payload("duplicate", 0));
    } catch (const std::exception&) {
    }
    CHECK_THROWS(writer.finish(0.0F));
    // A failed sweep leaves only the partial file, never a complete-looking
    // one.
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK_THROWS_AS(writer.finish(0.0F), std::logic_error);
}

TEST_CASE("EP sweep file leaves no product behind when it cannot be complete",
          "[ep_writer]") {
    const loki::test::TempDir dir("loki-ep-writer-incomplete");
    const auto cfg = writer_cfg();
    const std::vector<loki::algorithms::EPChunkConfig> chunks{
        {.cfg = cfg, .threshold_scheme = {}, .branching_pattern = {}}};
    using loki::pipelines::detail::EPSweepFile;
    {
        EPSweepFile file(dir / "no_runs.h5", chunks, cfg, 0.1F, "taylor", 0.1F,
                         "cpu", {});
        CHECK_THROWS(file.finish(1.0F)); // no run was written
    }
    CHECK(std::filesystem::is_empty(dir.path()));
}

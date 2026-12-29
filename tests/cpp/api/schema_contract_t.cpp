// The published result file is a frozen format, candidate schema 1.0
// (docs/candidates.md). tests/data/schema_1_0_{ffa,ep}.txt list every object
// and attribute with its type; tests/data/schema_1_0_{ffa,ep}.h5 are results
// that later versions must still read. A difference here is a schema change:
// it needs a new schema version, not a new manifest.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <fmt/format.h>
#include <hdf5.h>
#include <highfive/highfive.hpp>

#include "loki/io/candidate_file.hpp"
#include "loki/io/sift.hpp"

#include "temp_dir.hpp"

#ifndef LOKI_APP_PATH
#define LOKI_APP_PATH ""
#endif

using Catch::Matchers::ContainsSubstring;

namespace {

using Files = std::vector<std::filesystem::path>;

const std::filesystem::path kData = LOKI_TEST_DATA_DIR;

std::string type_name(const HighFive::DataType& type) {
    const auto id = type.getId();
    switch (type.getClass()) {
    case HighFive::DataTypeClass::Integer:
        return fmt::format("{}{}", H5Tget_sign(id) == H5T_SGN_NONE ? "u" : "i",
                           8 * type.getSize());
    case HighFive::DataTypeClass::Float:
        return fmt::format("f{}", 8 * type.getSize());
    case HighFive::DataTypeClass::String:
        return "string";
    case HighFive::DataTypeClass::Enum:
        return "enum";
    case HighFive::DataTypeClass::Compound: {
        std::string text;
        const HighFive::CompoundType compound{HighFive::DataType(type)};
        for (const auto& m : compound.getMembers()) {
            text += fmt::format("{}{}:{}", text.empty() ? "" : ",", m.name,
                                type_name(m.base_type));
        }
        return fmt::format("{{{}}}", text);
    }
    default:
        return "other";
    }
}

template <typename Node>
void list_attributes(const Node& node,
                     const std::string& path,
                     std::set<std::string>& out) {
    for (const auto& name : node.listAttributeNames()) {
        const auto a = node.getAttribute(name);
        out.insert(fmt::format("{}@{} {} rank {}", path, name,
                               type_name(a.getDataType()),
                               a.getSpace().getNumberDimensions()));
    }
}

/// Every object and attribute under @p group: "path type rank n".
void list_schema(const HighFive::Group& group,
                 const std::string& path,
                 std::set<std::string>& out) {
    list_attributes(group, path.empty() ? "/" : path, out);
    for (const auto& name : group.listObjectNames()) {
        const auto child = path + "/" + name;
        if (group.getObjectType(name) == HighFive::ObjectType::Group) {
            out.insert(child + " group");
            list_schema(group.getGroup(name), child, out);
            continue;
        }
        const auto ds = group.getDataSet(name);
        out.insert(fmt::format("{} {} rank {}", child,
                               type_name(ds.getDataType()),
                               ds.getSpace().getNumberDimensions()));
        list_attributes(ds, child, out);
    }
}

void check_schema(const std::filesystem::path& file, const std::string& kind) {
    INFO(file.string());
    std::set<std::string> found;
    list_schema(
        HighFive::File(file.string(), HighFive::File::ReadOnly).getGroup("/"),
        "", found);
    std::ifstream in(kData / fmt::format("schema_1_0_{}.txt", kind));
    REQUIRE(in);
    std::set<std::string> frozen;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.front() != '#') {
            frozen.insert(line);
        }
    }
    std::vector<std::string> missing;
    std::vector<std::string> extra;
    std::ranges::set_difference(frozen, found, std::back_inserter(missing));
    std::ranges::set_difference(found, frozen, std::back_inserter(extra));
    CHECK(missing == std::vector<std::string>{});
    CHECK(extra == std::vector<std::string>{});
}

} // namespace

TEST_CASE("Searches write candidate schema 1.0", "[schema][cli]") {
    if (std::string(LOKI_APP_PATH).empty()) {
        SKIP("loki_app was not built (LOKI_APP_PATH undefined)");
    }
    const loki::test::TempDir dir("loki-schema");
    const auto run = [&](const std::string& args) {
        const auto log = dir / "log.txt";
        // NOLINTNEXTLINE(bugprone-command-processor): runs the built CLI
        const int status = std::system(
            fmt::format(R"(cd "{}" && "{}" -q {} > "{}" 2>&1)",
                        dir.path().string(), LOKI_APP_PATH, args, log.string())
                .c_str());
        std::ifstream in(log);
        const std::string text(std::istreambuf_iterator<char>(in), {});
        INFO(args << "\n" << text);
        REQUIRE(status == 0);
        return text;
    };
    std::ofstream(dir / "c.toml")
        << "[input]\ntimeseries = \"sim.tim\"\n"
           "[preprocessing]\npreprocess = false\n"
           "[search]\nf_min = 140.9\nf_max = 141.1\nacc_min = -10.0\n"
           "acc_max = 10.0\nnbins = 32\n"
           "[performance]\nnthreads = 1\nmax_process_memory_gb = 4.0\n"
           "[output]\nprefix = \"run\"\n";
    run("simulate --period 0.0070921985815602835 --dt 0.000064 --nsamps 32768 "
        "--snr 30 --seed 1 -o sim.tim");
    run("search ffa -c c.toml --dm 10 --start-mjd 60000");
    run("search ep -c c.toml --n-runs 1 --min-pd 0.1 --prune-poly-order 2 "
        "--nsegments 8 --no-plan-cache --dm 10 --start-mjd 60000");
    for (const std::string kind : {"ffa", "ep"}) {
        const auto file = fmt::format("run_{}_results.h5", kind);
        check_schema(dir / file, kind);
        CHECK_THAT(run("inspect " + file),
                   ContainsSubstring("candidate schema 1.0"));
        CHECK_THAT(run("refold sim.tim --top 1 --json --result " + file),
                   ContainsSubstring("\"snr\""));
    }
}

TEST_CASE("Frozen schema 1.0 results are readable", "[schema]") {
    const loki::test::TempDir dir("loki-schema-frozen");
    for (const std::string kind : {"ffa", "ep"}) {
        const auto frozen = kData / fmt::format("schema_1_0_{}.h5", kind);
        check_schema(frozen, kind);
        const auto summary = loki::io::read_candidate_file_summary(frozen, 1);
        CHECK(summary.complete);
        CHECK(summary.algorithm == kind);
        CHECK(summary.backend == "cpu");
        REQUIRE(summary.top.size() == 1);
        CHECK(std::abs(summary.top[0].params.back() - 141.0) < 0.1);
        CHECK(loki::io::sift(Files{frozen}).groups.size() >= 1);
    }
    // Unfinished files and other major versions are refused.
    const auto broken = [&](const char* name, const auto& value) {
        const auto path = dir / "broken.h5";
        std::filesystem::copy_file(
            kData / "schema_1_0_ffa.h5", path,
            std::filesystem::copy_options::overwrite_existing);
        std::filesystem::permissions(path, std::filesystem::perms::owner_all);
        HighFive::File file(path.string(), HighFive::File::ReadWrite);
        file.deleteAttribute(name);
        file.createAttribute(name, value);
        return path;
    };
    CHECK_THROWS_WITH(loki::io::sift(Files{broken("complete", 0)}),
                      ContainsSubstring("incomplete"));
    CHECK_THROWS_WITH(
        loki::io::sift(Files{broken("schema_version", std::string("2.0"))}),
        ContainsSubstring("schema version '2.0'"));
}

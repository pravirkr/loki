#pragma once

#include <cstddef>
#include <string>

#include <H5Fpublic.h>
#include <H5Zpublic.h>
#include <H5public.h>
#include <highfive/highfive.hpp>

namespace loki::io::detail {

/// Access properties of every handle that writes search results, spools or
/// their run groups. Objects are written in the HDF5 1.10 format: with it a
/// compressed dataset of one chunk needs no chunk B-tree, and groups of many
/// small objects take less metadata. Readers need HDF5 1.10 or newer (the
/// build's minimum). Bounds act per open handle, so a reopen for writing
/// takes them too.
inline HighFive::FileAccessProps result_file_access() {
    HighFive::FileAccessProps fapl;
#if H5_VERSION_GE(1, 10, 2)
    fapl.add(HighFive::FileVersionBounds(H5F_LIBVER_V110, H5F_LIBVER_V110));
#else
    // 1.10.0 and 1.10.1 have no H5F_LIBVER_V110; their latest is 1.10.
    fapl.add(HighFive::FileVersionBounds(H5F_LIBVER_LATEST, H5F_LIBVER_LATEST));
#endif
    // Without buffers a write that fails (a full disk) fails at once. Left to
    // the closing of a dataset, it makes HDF5 crash when the file closes.
    H5Pset_sieve_buf_size(fapl.getId(), 0);
    H5Pset_cache(fapl.getId(), 0, 0, 0, 0.0);
    return fapl;
}

/// Opens a result, spool or run-group file with result_file_access().
inline HighFive::File open_result_file(const std::string& path,
                                       HighFive::File::AccessMode mode) {
    return HighFive::File(path, mode, result_file_access());
}

/// Creation properties of a small per-run table @p rows (level_stats, say):
/// one chunk, byte shuffle and deflate. Mostly small integers and zeros, it
/// compresses about sevenfold. Contiguous when this HDF5 cannot compress
/// (some builds only decompress), the table is empty, or it is larger than
/// a chunk can be (4 GiB).
template <typename Rows>
HighFive::DataSetCreateProps small_table_props(const Rows& rows) {
    constexpr std::size_t kMaxChunkRows =
        ((std::size_t{1} << 32U) - 1) / sizeof(typename Rows::value_type);
    HighFive::DataSetCreateProps props;
    if (rows.empty() || rows.size() > kMaxChunkRows) {
        return props;
    }
    unsigned int filter = 0;
    if (H5Zfilter_avail(H5Z_FILTER_DEFLATE) <= 0 ||
        H5Zget_filter_info(H5Z_FILTER_DEFLATE, &filter) < 0 ||
        (filter & H5Z_FILTER_CONFIG_ENCODE_ENABLED) == 0) {
        return props;
    }
    props.add(HighFive::Chunking({static_cast<hsize_t>(rows.size())}));
    props.add(HighFive::Shuffle());
    props.add(HighFive::Deflate(4));
    return props;
}

/// Creation properties of the group of one EP run, which H5Ocopy copies from
/// file to file. Its attributes stay in the object header: HDF5 1.10.7 (Ubuntu
/// 22.04) crashes on copying a group that keeps them in a heap, its default
/// for more than eight, when one is a variable-length string.
inline HighFive::GroupCreateProps run_group_props() {
    HighFive::GroupCreateProps props;
    props.add(HighFive::AttributePhaseChange(64, 0));
    return props;
}

} // namespace loki::io::detail

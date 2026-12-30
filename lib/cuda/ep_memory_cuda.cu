#include "lib/algorithms/ep_memory_cuda.hpp"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "loki/common/types.hpp"

#include "lib/cuda/cuda_utils.cuh"
#include "lib/cuda/workspace_cuda.cuh"

namespace loki::algorithms::detail {

SizeType ep_cuda_cub_scratch_bytes(SizeType max_n_leaves, int device) {
    static std::mutex mutex;
    static std::map<std::pair<int, SizeType>, SizeType> memo;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::pair{device, max_n_leaves};
    if (const auto it = memo.find(key); it != memo.end()) {
        return it->second;
    }
    cuda_utils::CudaSetDeviceGuard device_guard(device);
    const SizeType bytes =
        memory::CUBScratchArena::temp_bytes_for(max_n_leaves);
    memo.emplace(key, bytes);
    return bytes;
}

void check_cuda_has_room(std::string_view sweep, int device, double need_gb) {
    cuda_utils::CudaSetDeviceGuard device_guard(device);
    const double free_gb = cuda_utils::get_cuda_memory_usage().first;
    if (free_gb < need_gb) {
        throw std::runtime_error(fmt::format(
            "{}: GPU {} has {:.2f} GB free, but the sweep needs {:.2f} GB "
            "more. Free device memory or lower max_process_memory_gb.",
            sweep, device, free_gb, need_gb));
    }
}

std::string ep_cuda_device_arch(int device) {
    cuda_utils::CudaSetDeviceGuard device_guard(device);
    cudaDeviceProp prop{};
    cuda_utils::check_cuda_call(
        cudaGetDeviceProperties(&prop, device),
        "EPRegionPlanner: cudaGetDeviceProperties failed");
    return fmt::format("sm_{}{}", prop.major, prop.minor);
}

} // namespace loki::algorithms::detail

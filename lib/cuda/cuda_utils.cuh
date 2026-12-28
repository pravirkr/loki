#pragma once

#include <cassert>
#include <exception>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <cuda/std/span>
#include <cuda_runtime.h>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <thrust/device_vector.h>

#include "loki/common/types.hpp"

#include "lib/detail/utils.hpp"

namespace loki::cuda_utils {

namespace detail {

/// A failed CUDA runtime call, with its error string and call site.
class CudaException : public std::runtime_error {
public:
    explicit CudaException(
        cudaError_t code,
        std::string_view user_msg       = "",
        const std::source_location& loc = std::source_location::current())
        : std::runtime_error(format_error(code, user_msg, loc)),
          m_error_code(code) {}

    [[nodiscard]] cudaError_t code() const noexcept { return m_error_code; }

private:
    cudaError_t m_error_code;

    static std::string format_error(cudaError_t code,
                                    std::string_view user_msg,
                                    const std::source_location& loc) {
        auto message =
            fmt::format("CUDA Error [{}]: {} in {} ({}:{})",
                        static_cast<int>(code), cudaGetErrorString(code),
                        loc.function_name(), loc.file_name(), loc.line());
        if (!user_msg.empty()) {
            message += fmt::format(": {}", user_msg);
        }
        return message;
    }
};

inline thread_local int tls_current_device = -1;

} // namespace detail

// Generic error checking function
inline void
check_cuda_call(cudaError_t result,
                std::string_view msg     = "",
                std::source_location loc = std::source_location::current()) {
    if (result != cudaSuccess) {
        throw detail::CudaException(result, msg, loc);
    }
}

// Specialized checks
inline void check_last_cuda_error(
    std::string_view msg     = "",
    std::source_location loc = std::source_location::current()) {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw detail::CudaException(error, msg, loc);
    }
}

/**
 * @brief Thread-local cached device properties for zero-overhead access.
 * Automatically invalidated on device switches.
 */
class CudaDeviceContext {
public:
    ~CudaDeviceContext()                                   = default;
    CudaDeviceContext(const CudaDeviceContext&)            = delete;
    CudaDeviceContext& operator=(const CudaDeviceContext&) = delete;
    CudaDeviceContext(CudaDeviceContext&&)                 = delete;
    CudaDeviceContext& operator=(CudaDeviceContext&&)      = delete;

    // Get thread-local instance for current device
    [[nodiscard]] static const CudaDeviceContext& get() {
        assert(detail::tls_current_device >= 0 &&
               "CUDA device guard not active");
        thread_local CudaDeviceContext instance;
        instance.refresh_if_needed();
        return instance;
    }

    [[nodiscard]] SizeType get_max_shared_memory() const noexcept {
        return m_props.sharedMemPerBlock;
    }

    /// Per-block shared memory a kernel can opt in to
    /// (cudaFuncAttributeMaxDynamicSharedMemorySize).
    [[nodiscard]] SizeType get_max_shared_memory_optin() const noexcept {
        return m_props.sharedMemPerBlockOptin;
    }

    /**
     * @brief Checks kernel launch parameters against device limits before
     * launching. Throws std::runtime_error on failure.
     * @param grid_dim Grid dimensions.
     * @param block_dim Block dimensions.
     * @param location Source location information (automatically captured).
     * @throws std::runtime_error if dimensions exceed device limits.
     */
    void check_kernel_launch_params(dim3 grid_dim,
                                    dim3 block_dim,
                                    size_t shmem_size = 0,
                                    const std::source_location loc =
                                        std::source_location::current()) const {

        auto check_limit = [&](auto val, auto max, std::string_view dim) {
            if (val > static_cast<unsigned>(max)) {
                throw std::runtime_error(fmt::format(
                    "{} dimension {} exceeds device limit {} at {}:{}", dim,
                    val, max, loc.file_name(), loc.line()));
            }
        };

        check_limit(block_dim.x, m_props.maxThreadsDim[0], "Block X");
        check_limit(block_dim.y, m_props.maxThreadsDim[1], "Block Y");
        check_limit(block_dim.z, m_props.maxThreadsDim[2], "Block Z");
        check_limit(block_dim.x * block_dim.y * block_dim.z,
                    m_props.maxThreadsPerBlock, "Total threads");
        check_limit(grid_dim.x, m_props.maxGridSize[0], "Grid X");
        check_limit(grid_dim.y, m_props.maxGridSize[1], "Grid Y");
        check_limit(grid_dim.z, m_props.maxGridSize[2], "Grid Z");
        check_limit(shmem_size, m_props.sharedMemPerBlock, "Shared memory");
    }

private:
    int m_device_id{-1};
    cudaDeviceProp m_props{};

    CudaDeviceContext() { refresh(); }

    void refresh() {
        check_cuda_call(cudaGetDevice(&m_device_id), "Failed to get device");
        check_cuda_call(cudaGetDeviceProperties(&m_props, m_device_id),
                        "Failed to get device properties");
    }

    void refresh_from_known_device(int device_id) {
        m_device_id = device_id;
        check_cuda_call(cudaGetDeviceProperties(&m_props, device_id),
                        "Failed to get device properties");
    }

    void refresh_if_needed() {
        const int current = detail::tls_current_device;
        if (current != m_device_id) {
            refresh_from_known_device(current);
        }
    }
};

// Cached device count (global, not per-thread)
[[nodiscard]] inline int get_device_count() {
    static int count = [] {
        int device_count;
        check_cuda_call(cudaGetDeviceCount(&device_count),
                        "Failed to get device count");
        return device_count;
    }();
    return count;
}

// Optimized set_device with validation
inline void set_device(int device_id) {
    const int device_count = get_device_count();
    if (device_id < 0 || device_id >= device_count) {
        throw detail::CudaException(
            cudaErrorInvalidDevice,
            fmt::format("Invalid device_id {} (must be 0..{})", device_id,
                        device_count - 1));
    }

    int& current = detail::tls_current_device;
    if (current == device_id) {
        return; // Already on correct device
    }

    check_cuda_call(cudaSetDevice(device_id),
                    fmt::format("cudaSetDevice({}) failed", device_id));

    // CudaDeviceContext::get() refreshes itself when this changes.
    current = device_id;
}

/**
 * @brief RAII guard for setting and restoring the CUDA device.
 * Provides access to cached device context for the guarded device.
 */
class CudaSetDeviceGuard {
public:
    explicit CudaSetDeviceGuard(int device_id) {
        int& current = detail::tls_current_device;
        // Initialize TLS once per thread from actual CUDA state.
        if (current < 0) {
            check_cuda_call(cudaGetDevice(&current),
                            "cudaGetDevice failed during guard init");
        }
        m_prev_device = current;

        if (current != device_id) {
            set_device(device_id);
            m_device_changed = true;
        }
    }

    ~CudaSetDeviceGuard() {
        // Keep the thread-local device in step with the restore, or a later
        // guard for this device would skip its cudaSetDevice.
        if (m_device_changed && m_prev_device >= 0 &&
            cudaSetDevice(m_prev_device) == cudaSuccess) {
            detail::tls_current_device = m_prev_device;
        }
    }

    // Provide access to cached context for current device
    [[nodiscard]] static const CudaDeviceContext& context() {
        assert(detail::tls_current_device >= 0 &&
               "CUDA device guard not active");
        return CudaDeviceContext::get();
    }

    CudaSetDeviceGuard(const CudaSetDeviceGuard&)            = delete;
    CudaSetDeviceGuard& operator=(const CudaSetDeviceGuard&) = delete;
    CudaSetDeviceGuard(CudaSetDeviceGuard&&)                 = delete;
    CudaSetDeviceGuard& operator=(CudaSetDeviceGuard&&)      = delete;

private:
    int m_prev_device{-1};
    bool m_device_changed{false};
};

/// Runs @p release (which frees device memory) with @p device_id current, for
/// destructors: a failure to select the device is not thrown, and the
/// members' own destructors then free the memory.
template <typename F> void free_on_device(int device_id, F&& release) noexcept {
    try {
        const CudaSetDeviceGuard device_guard(device_id);
        std::forward<F>(release)();
    } catch (const std::exception& e) {
        spdlog::warn("Could not free the memory of CUDA device {}: {}",
                     device_id, e.what());
    }
}

/// Frees the device memory held by @p members, with @p device_id current: each
/// is moved from and left empty. For the destructors of their owners, which
/// must first wait for the work that uses them.
template <typename... Ts>
void release_on_device(int device_id, Ts&... members) noexcept {
    free_on_device(device_id,
                   [&] { (static_cast<void>(Ts(std::move(members))), ...); });
}

/**
 * @brief Waits for a stream while an exception unwinds; on a normal exit the
 * caller has synchronized. Declare it after the buffers the queued work uses,
 * so that they outlive that work.
 */
class DrainOnUnwind {
public:
    explicit DrainOnUnwind(cudaStream_t stream) noexcept
        : m_stream(stream),
          m_exceptions(std::uncaught_exceptions()) {}
    ~DrainOnUnwind() {
        if (std::uncaught_exceptions() > m_exceptions) {
            (void)cudaStreamSynchronize(m_stream);
            (void)cudaGetLastError();
        }
    }
    DrainOnUnwind(const DrainOnUnwind&)            = delete;
    DrainOnUnwind& operator=(const DrainOnUnwind&) = delete;
    DrainOnUnwind(DrainOnUnwind&&)                 = delete;
    DrainOnUnwind& operator=(DrainOnUnwind&&)      = delete;

private:
    cudaStream_t m_stream;
    int m_exceptions;
};

/// Owner of a CUDA event.
struct EventDestroy {
    void operator()(cudaEvent_t event) const noexcept {
        (void)cudaEventDestroy(event);
    }
};
using UniqueEvent =
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventDestroy>;

/// A new event without timing, on the current device.
[[nodiscard]] inline UniqueEvent
create_event(std::string_view what    = "cudaEventCreate failed",
             std::source_location loc = std::source_location::current()) {
    cudaEvent_t event = nullptr;
    check_cuda_call(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                    what, loc);
    return UniqueEvent(event);
}

/**
 * @brief Move-only holder of a CUDA stream: an owned one (create), or one that
 * belongs to the caller (borrow). An owned stream is drained and destroyed on
 * its own device, so work it still runs finishes before buffers declared
 * earlier are freed.
 */
class ScopedStream {
public:
    ScopedStream() = default;

    /// A new stream on @p device_id. @p what names the caller in the error.
    [[nodiscard]] static ScopedStream
    create(int device_id,
           unsigned flags           = cudaStreamDefault,
           std::string_view what    = "cudaStreamCreate failed",
           std::source_location loc = std::source_location::current()) {
        const CudaSetDeviceGuard device_guard(device_id);
        ScopedStream out;
        check_cuda_call(cudaStreamCreateWithFlags(&out.m_stream, flags), what,
                        loc);
        out.m_device_id = device_id;
        out.m_owned     = true;
        return out;
    }

    /// The caller's @p stream, which must not be null and must outlive this.
    /// @p what is the error of a null one.
    [[nodiscard]] static ScopedStream borrow(cudaStream_t stream,
                                             std::string_view what) {
        if (stream == nullptr) {
            throw std::invalid_argument(std::string(what));
        }
        ScopedStream out;
        out.m_stream = stream;
        return out;
    }

    ~ScopedStream() { reset(); }
    ScopedStream(const ScopedStream&)            = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
    ScopedStream(ScopedStream&& other) noexcept
        : m_stream(std::exchange(other.m_stream, nullptr)),
          m_device_id(other.m_device_id),
          m_owned(std::exchange(other.m_owned, false)) {}
    ScopedStream& operator=(ScopedStream&& other) noexcept {
        if (this != &other) {
            reset();
            m_stream    = std::exchange(other.m_stream, nullptr);
            m_device_id = other.m_device_id;
            m_owned     = std::exchange(other.m_owned, false);
        }
        return *this;
    }

    [[nodiscard]] cudaStream_t get() const noexcept {
        assert(m_stream != nullptr && "ScopedStream holds no stream");
        return m_stream;
    }

    /// Drains and destroys an owned stream; never throws, since it runs while
    /// an exception unwinds.
    void reset() noexcept {
        if (m_owned && m_stream != nullptr) {
            std::optional<CudaSetDeviceGuard> device_guard;
            try {
                device_guard.emplace(m_device_id);
            } catch (const std::exception& e) {
                spdlog::warn("Could not select CUDA device {} to destroy a "
                             "stream: {}",
                             m_device_id, e.what());
            }
            (void)cudaStreamSynchronize(m_stream);
            (void)cudaStreamDestroy(m_stream);
            (void)cudaGetLastError();
        }
        m_stream = nullptr;
        m_owned  = false;
    }

private:
    cudaStream_t m_stream{nullptr};
    int m_device_id{0};
    bool m_owned{false};
};

// Standalone utility functions that use cached context
[[nodiscard]] inline SizeType get_max_shared_memory() {
    return CudaDeviceContext::get().get_max_shared_memory();
}

[[nodiscard]] inline SizeType get_max_shared_memory_optin() {
    return CudaDeviceContext::get().get_max_shared_memory_optin();
}

/// Prefer the largest shared-memory carveout for @p kernel. The carveout is
/// a hint; a device that cannot honour it (before sm_70) keeps its default.
template <class Kernel> void prefer_max_shared_carveout(Kernel kernel) {
    if (cudaFuncSetAttribute(kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError(); // not sticky; drop it
    }
}

/// Allow @p kernel @p bytes of dynamic shared memory (above 48 KiB needs the
/// opt-in, sm_70+) and prefer the largest carveout.
template <class Kernel>
void set_kernel_dynamic_smem(Kernel kernel, SizeType bytes) {
    if (bytes > get_max_shared_memory_optin()) {
        throw std::invalid_argument(fmt::format(
            "set_kernel_dynamic_smem: {} bytes of shared memory, the device "
            "allows {}",
            bytes, get_max_shared_memory_optin()));
    }
    check_cuda_call(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(bytes)),
                    "cudaFuncSetAttribute max dynamic smem failed");
    prefer_max_shared_carveout(kernel);
}

[[nodiscard]] inline std::pair<double, double> get_cuda_memory_usage() {
    SizeType free_mem, total_mem;
    check_cuda_call(cudaMemGetInfo(&free_mem, &total_mem),
                    "Failed to get CUDA memory usage");
    return {static_cast<double>(free_mem) / utils::kBytesPerGB,
            static_cast<double>(total_mem) / utils::kBytesPerGB};
}

// Standalone check function - delegates to context
inline void check_kernel_launch_params(
    dim3 grid_dim,
    dim3 block_dim,
    size_t shmem_size              = 0,
    const std::source_location loc = std::source_location::current()) {
    CudaDeviceContext::get().check_kernel_launch_params(grid_dim, block_dim,
                                                        shmem_size, loc);
}

/// Device allocator that leaves elements uninitialised: resize() runs no
/// fill. For buffers that are always written before they are read.
template <typename T> struct NoInitAllocator : thrust::device_allocator<T> {
    NoInitAllocator() = default;
    template <typename U>
    NoInitAllocator(const NoInitAllocator<U>& /*other*/) noexcept {} // NOLINT
    template <typename U> struct rebind {
        using other = NoInitAllocator<U>;
    };
    __host__ __device__ void construct(T* /*p*/) noexcept {}
};

template <typename T>
using DeviceVectorNoInit = thrust::device_vector<T, NoInitAllocator<T>>;

// Span helpers for Thrust device vectors
template <typename T, typename Alloc>
[[nodiscard]] inline cuda::std::span<T>
as_span(thrust::device_vector<T, Alloc>& v) noexcept {
    return {thrust::raw_pointer_cast(v.data()),
            static_cast<cuda::std::span<T>::size_type>(v.size())};
}

template <typename T, typename Alloc>
[[nodiscard]] inline cuda::std::span<const T>
as_span(const thrust::device_vector<T, Alloc>& v) noexcept {
    return {thrust::raw_pointer_cast(v.data()),
            static_cast<cuda::std::span<const T>::size_type>(v.size())};
}

// Overload for smaller given size
template <typename T, typename Alloc>
[[nodiscard]] inline cuda::std::span<T>
as_span(thrust::device_vector<T, Alloc>& v, SizeType size) noexcept {
    return {thrust::raw_pointer_cast(v.data()),
            static_cast<cuda::std::span<T>::size_type>(size)};
}

template <typename T, typename Alloc>
[[nodiscard]] inline cuda::std::span<const T>
as_span(const thrust::device_vector<T, Alloc>& v, SizeType size) noexcept {
    return {thrust::raw_pointer_cast(v.data()),
            static_cast<cuda::std::span<const T>::size_type>(size)};
}

// Lifetime safety: forbid temporaries
template <typename T, typename Alloc>
cuda::std::span<T> as_span(thrust::device_vector<T, Alloc>&&) = delete;

template <typename T, typename Alloc>
cuda::std::span<const T>
as_span(const thrust::device_vector<T, Alloc>&&) = delete;

} // namespace loki::cuda_utils

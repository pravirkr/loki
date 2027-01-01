#include "lib/cuda/fft_long_cuda.cuh"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <cuda_runtime.h>
#include <cufft.h>
#include <fmt/format.h>

#include "lib/cuda/cuda_utils.cuh"

namespace loki::math {

namespace {

constexpr std::string_view cufft_error_string(cufftResult error) noexcept {
    switch (error) {
    case CUFFT_SUCCESS:
        return "CUFFT_SUCCESS";
    case CUFFT_INVALID_PLAN:
        return "CUFFT_INVALID_PLAN: invalid plan handle";
    case CUFFT_ALLOC_FAILED:
        return "CUFFT_ALLOC_FAILED: cuFFT failed to allocate GPU or CPU memory";
    case CUFFT_INVALID_TYPE:
        return "CUFFT_INVALID_TYPE: unsupported transform type";
    case CUFFT_INVALID_VALUE:
        return "CUFFT_INVALID_VALUE: invalid pointer or parameter";
    case CUFFT_INTERNAL_ERROR:
        return "CUFFT_INTERNAL_ERROR: driver or internal cuFFT library error";
    case CUFFT_EXEC_FAILED:
        return "CUFFT_EXEC_FAILED: failed to execute an FFT on the GPU";
    case CUFFT_SETUP_FAILED:
        return "CUFFT_SETUP_FAILED: the cuFFT library failed to initialize";
    case CUFFT_INVALID_SIZE:
        return "CUFFT_INVALID_SIZE: invalid transform size";
    case CUFFT_UNALIGNED_DATA:
        return "CUFFT_UNALIGNED_DATA";
    case CUFFT_INVALID_DEVICE:
        return "CUFFT_INVALID_DEVICE: plan used on another GPU";
    case CUFFT_NO_WORKSPACE:
        return "CUFFT_NO_WORKSPACE: no work area set before execution";
    case CUFFT_NOT_IMPLEMENTED:
        return "CUFFT_NOT_IMPLEMENTED: feature not implemented";
    case CUFFT_NOT_SUPPORTED:
        return "CUFFT_NOT_SUPPORTED: operation not supported for these "
               "parameters";
    default:
        return "unknown cuFFT error";
    }
}

void check_cufft(cufftResult result, std::string_view what) {
    if (result != CUFFT_SUCCESS) {
        throw std::runtime_error(fmt::format("LongRealFFT: {} failed: {} ({})",
                                             what, cufft_error_string(result),
                                             static_cast<int>(result)));
    }
}

/// A cuFFT handle with manual work-area allocation.
class Plan {
public:
    Plan() { check_cufft(cufftCreate(&m_handle), "cufftCreate"); }
    ~Plan() {
        if (m_valid) {
            cufftDestroy(m_handle);
        }
    }
    Plan(Plan&& o) noexcept
        : m_handle(o.m_handle),
          m_valid(std::exchange(o.m_valid, false)) {}
    Plan& operator=(Plan&&)      = delete;
    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;

    [[nodiscard]] cufftHandle get() const noexcept { return m_handle; }

    /// Makes a 1-D plan of @p type for length @p n; returns its work area in
    /// bytes. With @p rows > 1: in place, rows 2 (n / 2 + 1) floats apart.
    SizeType make(SizeType n, cufftType type, SizeType rows = 1) {
        check_cufft(cufftSetAutoAllocation(m_handle, 0),
                    "cufftSetAutoAllocation");
        auto len         = static_cast<long long>(n);
        long long cplx   = (len / 2) + 1;
        long long real   = 2 * cplx;
        long long* in    = type == CUFFT_R2C ? &real : &cplx;
        long long* out   = type == CUFFT_R2C ? &cplx : &real;
        std::size_t work = 0;
        check_cufft(cufftMakePlanMany64(m_handle, 1, &len,
                                        rows > 1 ? in : nullptr, 1, *in,
                                        rows > 1 ? out : nullptr, 1, *out, type,
                                        static_cast<long long>(rows), &work),
                    fmt::format("cufftMakePlanMany64 (n = {})", n));
        return static_cast<SizeType>(work);
    }

    /// Work area a plan of @p type for length @p n would need, without
    /// making it.
    SizeType work_size(SizeType n, cufftType type) {
        auto len         = static_cast<long long>(n);
        std::size_t work = 0;
        check_cufft(cufftGetSizeMany64(m_handle, 1, &len, nullptr, 1, 0,
                                       nullptr, 1, 0, type, 1, &work),
                    fmt::format("cufftGetSizeMany64 (n = {})", n));
        return static_cast<SizeType>(work);
    }

private:
    cufftHandle m_handle{};
    bool m_valid{true};
};

__global__ void kernel_scale(float* __restrict__ x, SizeType n, float s) {
    const SizeType stride = static_cast<SizeType>(gridDim.x) * blockDim.x;
    for (SizeType i =
             (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < n; i += stride) {
        x[i] = __fmul_rn(x[i], s);
    }
}

/// Blocks of 256 threads that share @p n values, 32 per multiprocessor.
unsigned int blocks_for(SizeType n) {
    int dev = 0;
    int sms = 1;
    cuda_utils::check_cuda_call(cudaGetDevice(&dev));
    cuda_utils::check_cuda_call(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return static_cast<unsigned int>(std::clamp<SizeType>(
        (n + 255) / 256, 1, static_cast<SizeType>(32 * sms)));
}

// Copies rows of @p len floats, times @p scale. @p n: with half spectra of
// that real length, the imaginary parts of DC and Nyquist become 0.
__global__ void kernel_copy_rows(const float* __restrict__ in,
                                 SizeType in_pitch,
                                 float* __restrict__ out,
                                 SizeType out_pitch,
                                 SizeType len,
                                 SizeType nrows,
                                 SizeType n,
                                 float s) {
    const SizeType stride = static_cast<SizeType>(gridDim.x) * blockDim.x;
    for (SizeType i =
             (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < len * nrows; i += stride) {
        const SizeType r         = i / len;
        const SizeType j         = i - (r * len);
        const bool zero          = n != 0 && (j == 1 || j == n + 1);
        const float x            = in[(r * in_pitch) + j];
        out[(r * out_pitch) + j] = zero ? 0.0F : __fmul_rn(x, s);
    }
}

} // namespace

class LongRealFFT::Impl {
public:
    Impl(SizeType n, int device_id, cudaStream_t stream)
        : m_n(n),
          m_device(device_id),
          m_stream(stream) {
        if (n < 2) {
            throw std::invalid_argument(
                fmt::format("LongRealFFT: length must be >= 2 (got {})", n));
        }
        // The handles, plans and work area all live on m_device; a setup
        // that throws releases what it made before the guard ends.
        const cuda_utils::CudaSetDeviceGuard guard(m_device);
        try {
            m_r2c.emplace();
            m_c2r.emplace();
            const SizeType w_r2c = m_r2c->make(n, CUFFT_R2C);
            const SizeType w_c2r = m_c2r->make(n, CUFFT_C2R);
            const SizeType work  = std::max(w_r2c, w_c2r);
            if (work > 0) {
                cuda_utils::check_cuda_call(
                    cudaMalloc(&m_work, work),
                    "LongRealFFT: work area allocation");
            }
            check_cufft(cufftSetWorkArea(m_r2c->get(), m_work),
                        "cufftSetWorkArea");
            check_cufft(cufftSetWorkArea(m_c2r->get(), m_work),
                        "cufftSetWorkArea");
            check_cufft(cufftSetStream(m_r2c->get(), m_stream),
                        "cufftSetStream");
            check_cufft(cufftSetStream(m_c2r->get(), m_stream),
                        "cufftSetStream");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() {
        cuda_utils::free_on_device(m_device, [this] { release(); });
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

    void rfft(const float* x_d, ComplexTypeCUDA* spec_d) {
        const cuda_utils::CudaSetDeviceGuard guard(m_device);
        // Out of place, R2C leaves its input unchanged.
        check_cufft(cufftExecR2C(m_r2c->get(),
                                 const_cast<cufftReal*>( // NOLINT
                                     reinterpret_cast<const cufftReal*>(x_d)),
                                 reinterpret_cast<cufftComplex*>(spec_d)),
                    "cufftExecR2C");
    }

    void irfft(ComplexTypeCUDA* spec_d, float* x_d) {
        const cuda_utils::CudaSetDeviceGuard guard(m_device);
        check_cufft(cufftExecC2R(m_c2r->get(),
                                 reinterpret_cast<cufftComplex*>(spec_d),
                                 reinterpret_cast<cufftReal*>(x_d)),
                    "cufftExecC2R");
        const float s = 1.0F / static_cast<float>(m_n);
        kernel_scale<<<blocks_for(m_n), 256, 0, m_stream>>>(x_d, m_n, s);
        cuda_utils::check_last_cuda_error("LongRealFFT: scale");
    }

private:
    /// Destroys the plans, then the work area they use (on m_device).
    void release() noexcept {
        m_c2r.reset();
        m_r2c.reset();
        if (m_work != nullptr) {
            cudaFree(m_work);
            m_work = nullptr;
        }
    }

    SizeType m_n;
    int m_device;
    cudaStream_t m_stream;
    std::optional<Plan> m_r2c;
    std::optional<Plan> m_c2r;
    void* m_work{nullptr};
};

LongRealFFT::LongRealFFT(SizeType n, int device_id, cudaStream_t stream)
    : m_impl(std::make_unique<Impl>(n, device_id, stream)) {}

LongRealFFT::~LongRealFFT()                                 = default;
LongRealFFT::LongRealFFT(LongRealFFT&&) noexcept            = default;
LongRealFFT& LongRealFFT::operator=(LongRealFFT&&) noexcept = default;

SizeType LongRealFFT::workspace_bytes(SizeType n) {
    if (n < 2) {
        return 0;
    }
    Plan plan;
    return std::max(plan.work_size(n, CUFFT_R2C), plan.work_size(n, CUFFT_C2R));
}

void LongRealFFT::rfft(const float* x_d, ComplexTypeCUDA* spec_d) {
    m_impl->rfft(x_d, spec_d);
}

void LongRealFFT::irfft(ComplexTypeCUDA* spec_d, float* x_d) {
    m_impl->irfft(spec_d, x_d);
}

class RowsRealFFT::Impl {
public:
    Impl(SizeType n, int device_id)
        : m_n(n),
          m_pitch(2 * ((n / 2) + 1)),
          m_rows(
              std::max<SizeType>(1, kBufferBytes / (m_pitch * sizeof(float)))),
          m_device(device_id) {
        const cuda_utils::CudaSetDeviceGuard guard(m_device);
        try {
            m_r2c.emplace();
            m_c2r.emplace();
            const SizeType work = std::max(m_r2c->make(n, CUFFT_R2C, m_rows),
                                           m_c2r->make(n, CUFFT_C2R, m_rows));
            // The work area starts as aligned as an allocation.
            const SizeType rows_bytes =
                ((m_rows * m_pitch * sizeof(float)) + 255) / 256 * 256;
            cuda_utils::check_cuda_call(
                cudaMalloc(&m_work, rows_bytes + std::max<SizeType>(work, 1)),
                "RowsRealFFT: work area allocation");
            m_buf      = static_cast<float*>(m_work);
            void* area = static_cast<std::byte*>(m_work) + rows_bytes;
            check_cufft(cufftSetWorkArea(m_r2c->get(), area),
                        "cufftSetWorkArea");
            check_cufft(cufftSetWorkArea(m_c2r->get(), area),
                        "cufftSetWorkArea");
            m_last = cuda_utils::create_event();
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() {
        cuda_utils::free_on_device(m_device, [this] { release(); });
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&)                 = delete;
    Impl& operator=(Impl&&)      = delete;

    void rfft(const float* real,
              ComplexTypeCUDA* spec,
              SizeType nrows,
              cudaStream_t stream) {
        run(*m_r2c, real, m_n, reinterpret_cast<float*>(spec), m_pitch, nrows,
            1.0F, stream, [&] {
                check_cufft(
                    cufftExecR2C(m_r2c->get(), m_buf,
                                 reinterpret_cast<cufftComplex*>(m_buf)),
                    "cufftExecR2C");
            });
    }
    void irfft(const ComplexTypeCUDA* spec,
               float* real,
               SizeType nrows,
               float scale,
               cudaStream_t stream) {
        run(*m_c2r, reinterpret_cast<const float*>(spec), m_pitch, real, m_n,
            nrows, scale, stream, [&] {
                check_cufft(cufftExecC2R(m_c2r->get(),
                                         reinterpret_cast<cufftComplex*>(m_buf),
                                         m_buf),
                            "cufftExecC2R");
            });
    }

private:
    static constexpr SizeType kBufferBytes = SizeType{8} << 20U;

    /// Rows of @p in_len floats into the buffer, transformed by @p exec, and
    /// out as rows of @p out_len.
    template <class Exec>
    void run(const Plan& plan,
             const float* in,
             SizeType in_len,
             float* out,
             SizeType out_len,
             SizeType nrows,
             float scale,
             cudaStream_t stream,
             const Exec& exec) {
        const cuda_utils::CudaSetDeviceGuard guard(m_device);
        cuda_utils::check_cuda_call(
            cudaStreamWaitEvent(stream, m_last.get(), 0),
            "RowsRealFFT: cudaStreamWaitEvent failed");
        check_cufft(cufftSetStream(plan.get(), stream), "cufftSetStream");
        const auto half = [&](SizeType len) { return len == m_n ? 0 : m_n; };
        for (SizeType r = 0; r < nrows; r += m_rows) {
            const SizeType count = std::min(m_rows, nrows - r);
            kernel_copy_rows<<<blocks_for(count * in_len), 256, 0, stream>>>(
                in + (r * in_len), in_len, m_buf, m_pitch, in_len, count,
                half(in_len), 1.0F);
            if (count < m_rows) { // the plan transforms them all
                cuda_utils::check_cuda_call(
                    cudaMemsetAsync(m_buf + (count * m_pitch), 0,
                                    (m_rows - count) * m_pitch * sizeof(float),
                                    stream),
                    "RowsRealFFT: cudaMemsetAsync failed");
            }
            exec();
            kernel_copy_rows<<<blocks_for(count * out_len), 256, 0, stream>>>(
                m_buf, m_pitch, out + (r * out_len), out_len, out_len, count,
                half(out_len), scale);
        }
        cuda_utils::check_last_cuda_error("RowsRealFFT: launch failed");
        cuda_utils::check_cuda_call(cudaEventRecord(m_last.get(), stream),
                                    "RowsRealFFT: cudaEventRecord failed");
    }

    void release() noexcept {
        m_c2r.reset();
        m_r2c.reset();
        m_last.reset();
        if (m_work != nullptr) {
            cudaFree(m_work);
            m_work = nullptr;
        }
    }

    SizeType m_n;
    SizeType m_pitch; // floats of a row in the buffer
    SizeType m_rows;  // rows of a batch
    int m_device;
    std::optional<Plan> m_r2c;
    std::optional<Plan> m_c2r;
    void* m_work{nullptr}; // the buffer, then the work area of the plans
    float* m_buf{nullptr};
    cuda_utils::UniqueEvent m_last; // end of the last call
};

RowsRealFFT::RowsRealFFT(SizeType n, int device_id)
    : m_impl(std::make_unique<Impl>(n, device_id)) {}

RowsRealFFT::~RowsRealFFT()                                 = default;
RowsRealFFT::RowsRealFFT(RowsRealFFT&&) noexcept            = default;
RowsRealFFT& RowsRealFFT::operator=(RowsRealFFT&&) noexcept = default;

void RowsRealFFT::rfft(const float* real,
                       ComplexTypeCUDA* spec,
                       SizeType nrows,
                       cudaStream_t stream) {
    m_impl->rfft(real, spec, nrows, stream);
}

void RowsRealFFT::irfft(const ComplexTypeCUDA* spec,
                        float* real,
                        SizeType nrows,
                        float scale,
                        cudaStream_t stream) {
    m_impl->irfft(spec, real, nrows, scale, stream);
}

} // namespace loki::math

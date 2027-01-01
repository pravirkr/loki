#include "lib/cuda/coord_cuda.cuh"

#include <thrust/device_ptr.h>

namespace loki::coord {

__host__ __device__ FFACoordDPtrs
FFACoordDPtrs::offset(SizeType offset) const noexcept {
    return {.i_tail     = i_tail + offset,
            .shift_tail = shift_tail + offset,
            .i_head     = i_head + offset,
            .shift_head = shift_head + offset,
            .size       = size - offset};
}

__host__ __device__ FFACoordFreqDPtrs
FFACoordFreqDPtrs::offset(SizeType offset) const noexcept {
    return {
        .idx = idx + offset, .shift = shift + offset, .size = size - offset};
}

FFACoordDPtrs FFACoordD::get_raw_ptrs() noexcept {
    const SizeType n = i_tail.size();
    return {.i_tail     = thrust::raw_pointer_cast(i_tail.data()),
            .shift_tail = thrust::raw_pointer_cast(shift_tail.data()),
            .i_head     = thrust::raw_pointer_cast(i_head.data()),
            .shift_head = thrust::raw_pointer_cast(shift_head.data()),
            .size       = n};
}

void FFACoordD::resize(SizeType n_coords) {
    i_tail.resize(n_coords);
    shift_tail.resize(n_coords);
    i_head.resize(n_coords);
    shift_head.resize(n_coords);
}

FFACoordFreqDPtrs FFACoordFreqD::get_raw_ptrs() noexcept {
    const SizeType n = idx.size();
    return {.idx   = thrust::raw_pointer_cast(idx.data()),
            .shift = thrust::raw_pointer_cast(shift.data()),
            .size  = n};
}

void FFACoordFreqD::resize(SizeType n_coords) {
    idx.resize(n_coords);
    shift.resize(n_coords);
}
} // namespace loki::coord

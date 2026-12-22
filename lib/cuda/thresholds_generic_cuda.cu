// Explicit instantiations of the GenericScorer kernels of the CUDA
// DynamicThresholdScheme; see cuda/thresholds_kernels_cuda.cuh.

#include "lib/cuda/thresholds_kernels_cuda.cuh"

namespace loki::detection::detail {

template struct ScorerLaunch<GenericScorer<32>>;
template struct ScorerLaunch<GenericScorer<64>>;
template struct ScorerLaunch<GenericScorer<128>>;
template struct ScorerLaunch<GenericScorer<256>>;
template struct ScorerLaunch<GenericScorer<512>>;
template struct ScorerLaunch<GenericScorer<1024>>;
template struct ScorerLaunch<GenericScorer<32, true>>;
template struct ScorerLaunch<GenericScorer<64, true>>;
template struct ScorerLaunch<GenericScorer<128, true>>;
template struct ScorerLaunch<GenericScorer<256, true>>;
template struct ScorerLaunch<GenericScorer<512, true>>;
template struct ScorerLaunch<GenericScorer<1024, true>>;

} // namespace loki::detection::detail

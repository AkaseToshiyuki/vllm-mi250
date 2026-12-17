// SPDX-License-Identifier: Apache-2.0
// Production gfx90a mHC rescaling, compiled without fast math.
#include <hip/hip_runtime.h>
#include <cmath>

namespace {
__global__ void rescale24(const float* __restrict__ z,
                          const float* __restrict__ means, float* __restrict__ out,
                          int rows, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * 24) {
        // Round the epsilon addition and the reciprocal root separately.
        // A raw gfx90a rsqrtf differed from torch.rsqrt on the test inputs.
        float norm = means[i / 24] + eps;
        float factor = static_cast<float>(1.0 / sqrt(static_cast<double>(norm)));
        out[i] = z[i] * factor;
    }
}
}  // namespace

extern "C" int norm63(hipStream_t stream, const float* z, const float* means,
                      float* out, int rows, float eps) {
    if (!z || !means || !out || rows < 1 || rows > 2048) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    rescale24<<<(rows * 24 + 63) / 64, 64, 0, stream>>>(z, means, out, rows, eps);
    return static_cast<int>(hipGetLastError());
}

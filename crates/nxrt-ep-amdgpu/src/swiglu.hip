extern "C" __device__ float __ocml_exp_f32(float);

extern "C" __global__ void swish_mul(
    const float* gate, const float* up, float* out, unsigned long long count) {
#pragma clang fp contract(off)
    const auto stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const float x = gate[i];
        const bool nonnegative = x >= 0.0f;
        const float e = __ocml_exp_f32(nonnegative ? -x : x);
        const float sigmoid = (nonnegative ? 1.0f : e) / (1.0f + e);
        const float swish = x * sigmoid;
        out[i] = swish * up[i];
    }
}

extern "C" __global__ void add_fp32(
    const float* lhs, const float* rhs, float* output, unsigned long long elements) {
    using U = unsigned long long;
    const U stride = static_cast<U>(blockDim.x) * gridDim.x;
    for (U i = static_cast<U>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += stride)
        output[i] = lhs[i] + rhs[i];
}

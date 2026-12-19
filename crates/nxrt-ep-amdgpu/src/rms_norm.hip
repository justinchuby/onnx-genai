#ifdef NXRT_RESIDUAL_RMS
extern "C" __global__ void residual_rms(
    const float* lhs, const float* rhs, const float* scale, float* residual,
    float* output, unsigned long long width, float epsilon) {
#else
extern "C" __global__ void rms_norm(
    const float* input, const float* scale, float* output,
    unsigned long long width, float epsilon) {
#endif
    // FLOAT stash materializes each FP32 square before the reduction.
#pragma clang fp contract(off)
    using U = unsigned long long;
    const U lane = threadIdx.x;
    const U base = static_cast<U>(blockIdx.x) * width;
    extern __shared__ float sum[];
    float local = 0.0f;
    for (U i = lane; i < width; i += blockDim.x) {
#ifdef NXRT_RESIDUAL_RMS
        const float x = lhs[base + i] + rhs[base + i];
        residual[base + i] = x;
#else
        const float x = input[base + i];
#endif
        local += x * x;
    }
    sum[lane] = local;
    __syncthreads();
    for (U step = blockDim.x / 2; step != 0; step /= 2) {
        if (lane < step) sum[lane] += sum[lane + step];
        __syncthreads();
    }
    const float rms = __builtin_sqrtf(sum[0] / static_cast<float>(width) + epsilon);
    for (U i = lane; i < width; i += blockDim.x) {
#ifdef NXRT_RESIDUAL_RMS
        const float x = residual[base + i];
#else
        const float x = input[base + i];
#endif
        output[base + i] = (x / rms) * scale[i];
    }
}

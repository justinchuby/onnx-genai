extern "C" __global__ void rms_norm(
    const float* input, const float* scale, float* output,
    unsigned long long width, float epsilon) {
    // FLOAT stash materializes each FP32 square before the reduction.
#pragma clang fp contract(off)
    using U = unsigned long long;
    const U lane = threadIdx.x;
    const U base = static_cast<U>(blockIdx.x) * width;
    extern __shared__ float sum[];
    float local = 0.0f;
    for (U i = lane; i < width; i += blockDim.x) {
        const float x = input[base + i];
        local += x * x;
    }
    sum[lane] = local;
    __syncthreads();
    for (U step = blockDim.x / 2; step != 0; step /= 2) {
        if (lane < step) sum[lane] += sum[lane + step];
        __syncthreads();
    }
    const float rms = __builtin_sqrtf(sum[0] / static_cast<float>(width) + epsilon);
    for (U i = lane; i < width; i += blockDim.x)
        output[base + i] = (input[base + i] / rms) * scale[i];
}

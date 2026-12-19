extern "C" __global__ void packed_projection(
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs) {
#if defined(NXRT_PACKED_Q4_K)
    constexpr unsigned int block_width = 256;
    constexpr unsigned int block_bytes = 144;
#elif defined(NXRT_PACKED_Q6_K)
    constexpr unsigned int block_width = 256;
    constexpr unsigned int block_bytes = 210;
#elif defined(NXRT_PACKED_Q5_0)
    constexpr unsigned int block_width = 32;
    constexpr unsigned int block_bytes = 22;
#else
    constexpr unsigned int block_width = 32;
    constexpr unsigned int block_bytes = 34;
#endif
    // Each logical 32-lane tile reduces one output on wave32 and wave64.
    const unsigned int lane = threadIdx.x % 32;
    const unsigned long long i =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= outputs) return;

    const unsigned long long blocks_per_row = depth / block_width;
    const float* x = activation + (i / width) * depth;
    const unsigned char* row = weights + (i % width) * blocks_per_row * block_bytes;
    float sum = 0.0f;
    for (unsigned long long block = 0; block < blocks_per_row; ++block) {
        const unsigned char* q = row + block * block_bytes;
        for (unsigned int j = lane; j < block_width; j += 32) {
#if defined(NXRT_PACKED_Q4_K)
            const float value = q4_k_value(q, j);
#elif defined(NXRT_PACKED_Q6_K)
            const float value = q6_k_value(q, j);
#elif defined(NXRT_PACKED_Q5_0)
            const float value = packed_block32_value<true>(q, j);
#else
            const float value = packed_block32_value<false>(q, j);
#endif
            sum = __builtin_fmaf(x[block * block_width + j], value, sum);
        }
    }
    for (int step = 16; step != 0; step /= 2) sum += __shfl_down(sum, step, 32);
    if (lane == 0) output[i] = sum;
}

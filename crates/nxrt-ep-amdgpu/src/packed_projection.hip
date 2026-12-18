extern "C" __global__ void packed_projection(
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs) {
#ifdef NXRT_PACKED_Q5_0
    constexpr bool q5 = true;
    constexpr unsigned int block_bytes = 22;
#else
    constexpr bool q5 = false;
    constexpr unsigned int block_bytes = 34;
#endif
    // A logical 32-lane tile corresponds to one block in K, on both
    // wave32 and wave64 devices. Each tile reduces one output independently.
    const unsigned int lane = threadIdx.x % 32;
    const unsigned long long i =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= outputs) return;

    const unsigned long long blocks_per_row = depth / 32;
    const float* x = activation + (i / width) * depth;
    const unsigned char* row = weights + (i % width) * blocks_per_row * block_bytes;
    float sum = 0.0f;
    for (unsigned long long block = 0; block < blocks_per_row; ++block) {
        const unsigned char* q = row + block * block_bytes;
        const float value = packed_block32_value<q5>(q, lane);
        sum = __builtin_fmaf(x[block * 32 + lane], value, sum);
    }
    for (int step = 16; step != 0; step /= 2) sum += __shfl_down(sum, step, 32);
    if (lane == 0) output[i] = sum;
}

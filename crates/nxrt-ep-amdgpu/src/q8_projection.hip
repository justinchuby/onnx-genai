extern "C" __global__ void q8_projection(
    const float* activation, const unsigned char* weights, float* output,
    unsigned long long depth, unsigned long long width, unsigned long long outputs) {
    // A logical 32-lane tile corresponds to one Q8_0 block in K, on both
    // wave32 and wave64 devices. Each tile reduces one output independently.
    const unsigned int lane = threadIdx.x % 32;
    const unsigned long long i =
        (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (i >= outputs) return;

    const unsigned long long blocks_per_row = depth / 32;
    const float* x = activation + (i / width) * depth;
    const unsigned char* row = weights + (i % width) * blocks_per_row * 34;
    float sum = 0.0f;
    for (unsigned long long block = 0; block < blocks_per_row; ++block) {
        const unsigned char* q = row + block * 34;
        const unsigned short scale_bits = q[0] | (static_cast<unsigned short>(q[1]) << 8);
        const float scale = static_cast<float>(__builtin_bit_cast(_Float16, scale_bits));
        const float value = scale * static_cast<float>(static_cast<signed char>(q[2 + lane]));
        sum = __builtin_fmaf(x[block * 32 + lane], value, sum);
    }
    for (int step = 16; step != 0; step /= 2) sum += __shfl_down(sum, step, 32);
    if (lane == 0) output[i] = sum;
}

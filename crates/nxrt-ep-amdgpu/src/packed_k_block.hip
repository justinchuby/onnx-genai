__device__ __forceinline__ float q4_k_value(const unsigned char* block, unsigned int element) {
    // Keep the decoded FP32 weight boundary before the dot product.
#pragma clang fp contract(off)
    const unsigned int group = element / 32;
    const unsigned char* sc = block + 4;
    const unsigned int scale = group < 4 ? sc[group] & 63
        : (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4);
    const unsigned int minimum = group < 4 ? sc[group + 4] & 63
        : (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4);
    const unsigned int q = (block[16 + (group / 2) * 32 + element % 32] >> (4 * (group % 2))) & 15;
    return (packed_half_scale(block) * scale) * q - packed_half_scale(block + 2) * minimum;
}

__device__ __forceinline__ float q6_k_value(const unsigned char* block, unsigned int element) {
    const unsigned int half = element / 128;
    const unsigned int quarter = (element % 128) / 32;
    const unsigned int lane = element % 32;
    const unsigned int lo = block[64 * half + 32 * (quarter % 2) + lane];
    const unsigned int hi = block[128 + 32 * half + lane];
    const unsigned int quant = ((lo >> (4 * (quarter / 2))) & 15)
        | (((hi >> (2 * quarter)) & 3) << 4);
    const int scale = static_cast<signed char>(block[192 + element / 16]);
    return (packed_half_scale(block + 208) * scale) * (static_cast<int>(quant) - 32);
}

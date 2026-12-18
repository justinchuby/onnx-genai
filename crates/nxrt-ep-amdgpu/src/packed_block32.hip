__device__ __forceinline__ float packed_half_scale(const unsigned char* block) {
    const unsigned short bits = block[0] | (static_cast<unsigned short>(block[1]) << 8);
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

template<bool Q5>
__device__ __forceinline__ float packed_block32_value(const unsigned char* block, unsigned int lane) {
    const float scale = packed_half_scale(block);
    if (Q5) {
        const unsigned int low = (block[6 + lane % 16] >> (4 * (lane / 16))) & 15;
        const unsigned int high = (block[2 + lane / 8] >> (lane % 8)) & 1;
        return scale * static_cast<float>(static_cast<int>(low | (high << 4)) - 16);
    }
    return scale * static_cast<float>(static_cast<signed char>(block[2 + lane]));
}

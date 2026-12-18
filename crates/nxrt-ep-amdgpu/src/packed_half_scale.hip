__device__ __forceinline__ float packed_half_scale(const unsigned char* block) {
    const unsigned short bits = block[0] | (static_cast<unsigned short>(block[1]) << 8);
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

extern "C" __global__ void packed_get_rows(
    const unsigned char* packed, const void* ids, float* output,
    unsigned long long lanes, unsigned long long width, long long rows,
    unsigned int block_width, unsigned int block_bytes,
    int table_is_q5, int ids_are_i64, unsigned int* invalid) {
    const unsigned long long stride = static_cast<unsigned long long>(blockDim.x) * gridDim.x;
    for (unsigned long long lane = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         lane < lanes; lane += stride) {
        const unsigned long long selected = lane / width;
        const long long raw = ids_are_i64 ? static_cast<const long long*>(ids)[selected]
                                          : static_cast<const int*>(ids)[selected];
        const long long row = raw < 0 ? raw + rows : raw;
        if (row < 0 || row >= rows) {
            if (lane % width == 0) atomicOr(invalid, 1u);
            continue;
        }
        const unsigned long long source = static_cast<unsigned long long>(row) * width + lane % width;
        const unsigned char* block = packed + source / block_width * block_bytes;
        const unsigned int element = source % block_width;
        int quant;
        if (table_is_q5) {
            const unsigned int low = (block[6 + element % 16] >> (4 * (element / 16))) & 15;
            const unsigned int high = (block[2 + element / 8] >> (element % 8)) & 1;
            quant = static_cast<int>(low | (high << 4)) - 16;
        } else {
            quant = static_cast<signed char>(block[2 + element]);
        }
        output[lane] = packed_half_scale(block) * static_cast<float>(quant);
    }
}

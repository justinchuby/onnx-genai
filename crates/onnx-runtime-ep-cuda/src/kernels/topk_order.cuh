__device__ bool before(float a, float b, long long ia, long long ib, int largest) {
    int ka = __float_as_int(a);
    int kb = __float_as_int(b);
    ka ^= (int)(((unsigned int)(ka >> 31)) >> 1);
    kb ^= (int)(((unsigned int)(kb >> 31)) >> 1);
    if (ka == kb) return ia < ib;
    return largest ? ka > kb : ka < kb;
}

template <typename F>
__device__ bool before_float_onnx(F a, F b, long long ia, long long ib, int largest) {
    const bool na = isnan(a);
    const bool nb = isnan(b);
    if (na && nb) return ia < ib;
    if (na != nb) return largest ? na : nb;
    if (a == b) return ia < ib;
    return largest ? (a > b) : (a < b);
}

template <typename Int>
__device__ bool before_int(Int a, Int b, long long ia, long long ib, int largest) {
    if (a == b) return ia < ib;
    return largest ? (a > b) : (a < b);
}

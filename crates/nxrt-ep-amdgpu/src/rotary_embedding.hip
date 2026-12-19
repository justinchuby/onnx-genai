extern "C" __global__ void rotary_embedding(
    const float* x, const float* cosine, const float* sine, float* y,
    unsigned long long count, unsigned long long hidden, unsigned long long head,
    unsigned long long rotary, unsigned int interleaved) {
#pragma clang fp contract(off)
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto channel = i % head;
    if (channel >= rotary) {
        y[i] = x[i];
        return;
    }
    const auto half = rotary / 2;
    const bool second = interleaved ? (channel % 2 != 0) : (channel >= half);
    const auto distance = interleaved ? 1 : half;
    const auto mate = second ? i - distance : i + distance;
    const auto pair = interleaved ? channel / 2 : channel % half;
    const auto phase = (i / hidden) * half + pair;
    const float straight = x[i] * cosine[phase];
    const float rotated = x[mate] * sine[phase];
    y[i] = second ? straight + rotated : straight - rotated;
}

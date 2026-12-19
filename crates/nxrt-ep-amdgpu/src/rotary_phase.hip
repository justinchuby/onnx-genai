// Use OCML's full argument reduction rather than the hardware sine/cosine
// intrinsics, which do not preserve ONNX semantics for large FP32 phases.
extern "C" __device__ float __ocml_cos_f32(float);
extern "C" __device__ float __ocml_sin_f32(float);

extern "C" __global__ void rotary_phase(
    const long long* positions, const float* frequency, float* cosine, float* sine,
    unsigned long long count, unsigned long long width) {
    const auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float phase = static_cast<float>(positions[i / width]) * frequency[i % width];
        cosine[i] = __ocml_cos_f32(phase);
        sine[i] = __ocml_sin_f32(phase);
    }
}

extern "C" __global__ void causal_attention(
    const float* query, const float* key, const float* value,
    const float* past_key, const float* past_value,
    float* output, float* present_key, float* present_value,
    unsigned long long seq, unsigned long long past,
    unsigned long long q_heads, unsigned long long kv_heads,
    unsigned long long key_width, unsigned long long value_width,
    unsigned long long key_elements, unsigned long long value_elements,
    unsigned int copy_blocks, float root_scale) {
    using U = unsigned long long;
    const U lane = threadIdx.x;
    const U total = past + seq;
    if (blockIdx.x < copy_blocks) {
        U i = static_cast<U>(blockIdx.x) * blockDim.x + lane;
        if (i >= key_elements + value_elements) return;
        const bool copy_key = i < key_elements;
        if (!copy_key) i -= key_elements;
        const U width = copy_key ? key_width : value_width;
        const U row = i / width;
        const U token = row % total;
        const U group = row / total;
        const U d = i % width;
        const float* prior = copy_key ? past_key : past_value;
        const float* current = copy_key ? key : value;
        float* cache = copy_key ? present_key : present_value;
        cache[i] = token < past
            ? prior[(group * past + token) * width + d]
            : current[((group / kv_heads * seq + token - past) * kv_heads + group % kv_heads) * width + d];
        return;
    }

    const U tiles = (value_width + blockDim.x - 1) / blockDim.x;
    const U block = blockIdx.x - copy_blocks;
    const U d = block % tiles * blockDim.x + lane;
    const U row = block / tiles;
    const U head = row % q_heads;
    const U position = row / q_heads;
    const U batch = position / seq;
    const U q_token = position % seq;
    const U kv_head = head / (q_heads / kv_heads);
    const U group = batch * kv_heads + kv_head;
    const float* q = query + row * key_width;
    extern __shared__ float sum[];
    const float neg_inf = -__builtin_inff();
    float max_score = neg_inf;
    double denominator = 0.0;
    // The unnormalized sum may exceed FP32 even when the final mean is finite.
    double result = 0.0;
    for (U token = 0; token < total; ++token) {
        const bool cached = token < past;
        const U kv_row = cached ? group * past + token
                                : (batch * seq + token - past) * kv_heads + kv_head;
        const float* k = (cached ? past_key : key) + kv_row * key_width;
        float local = 0.0f;
        for (U i = lane; i < key_width; i += blockDim.x)
            local = __builtin_fmaf(q[i] * root_scale, k[i] * root_scale, local);
        sum[lane] = local;
        __syncthreads();
        for (U step = blockDim.x / 2; step != 0; step /= 2) {
            if (lane < step) sum[lane] += sum[lane + step];
            __syncthreads();
        }
        // Causality adds a bias to the dot product. Replacing future scores
        // with -inf would drop NaNs from the dot or from +inf + -inf.
        const float score = sum[0] + (token > past + q_token ? neg_inf : 0.0f);
        // All lanes must read this score before the next iteration reuses sum.
        __syncthreads();
        // A zero-weight score changes neither accumulator; -inf - -inf is NaN.
        if (score == neg_inf) continue;
        const float next_max = __builtin_fmaxf(max_score, score);
        const float old = __builtin_expf(max_score - next_max);
        const float weight = __builtin_expf(score - next_max);
        denominator = denominator * old + weight;
        if (d < value_width) {
            const float* v = cached ? past_value : value;
            result = result * old + static_cast<double>(weight) * v[kv_row * value_width + d];
        }
        max_score = next_max;
    }
    if (d < value_width) {
        // Guard fully masked rows by their maximum, not by denominator or NaN.
        output[row * value_width + d] = max_score == neg_inf
            ? 0.0f : static_cast<float>(result / denominator);
    }
}

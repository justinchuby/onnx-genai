#include "llama.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--dequantize") == 0) {
        struct llama_model_quantize_params params = llama_model_quantize_default_params();
        params.ftype = LLAMA_FTYPE_ALL_F32;
        params.allow_requantize = true;
        return llama_model_quantize(argv[2], argv[3], &params) != 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL.gguf LOGITS.f32\n", argv[0]);
        fprintf(stderr, "       %s --dequantize MODEL.gguf FLOAT.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    struct llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // Keep packed tensors in their original layout so a GGML Cast can read them.
    model_params.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) return 1;
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = 64;
    params.n_batch = 64;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = GGML_TYPE_F32;
    params.type_v = GGML_TYPE_F32;
    struct llama_context *ctx = llama_init_from_model(model, params);
    FILE *out = fopen(argv[2], "wb");
    if (!ctx || !out) return 1;
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_token tokens[] = {1, 100, 200, 300, 400};
    const int32_t lengths[] = {3, 1, 1};
    int32_t offset = 0;
    for (size_t step = 0; step < sizeof(lengths) / sizeof(lengths[0]); ++step) {
        int32_t count = lengths[step];
        if (llama_decode(ctx, llama_batch_get_one(tokens + offset, count)) != 0) return 1;
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits || fwrite(logits, sizeof(*logits), vocab, out) != (size_t)vocab) return 1;
        offset += count;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fclose(out) != 0;
}

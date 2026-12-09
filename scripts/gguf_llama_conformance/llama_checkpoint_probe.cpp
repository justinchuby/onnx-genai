#include "llama.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
struct llama_backend {
    llama_backend() { llama_backend_init(); }
    ~llama_backend() { llama_backend_free(); }
};

int parse_int(std::string_view text, const char *name, int min) {
    int value = 0;
    const auto end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || ptr != end || value < min) {
        throw std::runtime_error(std::string(name) + " must be an integer >= " +
                                 std::to_string(min) + ", got " + std::string(text));
    }
    return value;
}

void write_row(std::ostream &out, const float *row, int width) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    for (int i = 0; i < width; ++i) {
        uint32_t bits;
        std::memcpy(&bits, row + i, sizeof(bits));
        const unsigned char bytes[] = {
            static_cast<unsigned char>(bits), static_cast<unsigned char>(bits >> 8),
            static_cast<unsigned char>(bits >> 16), static_cast<unsigned char>(bits >> 24),
        };
        out.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 6) {
        throw std::runtime_error("usage: llama_checkpoint_probe MODEL LOGITS_F32 CONTEXT THREADS TOKEN_ID [TOKEN_ID ...]");
    }
    const int max_context = parse_int(argv[3], "CONTEXT", 2);
    const int threads = parse_int(argv[4], "THREADS", 1);
    const int prompt_len = argc - 5;
    if (prompt_len >= max_context) {
        throw std::runtime_error("CONTEXT must leave one position after the prompt for cached decode");
    }

    const llama_backend backend;
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t cpu_only_devices[] = {nullptr};
    model_params.devices = cpu_only_devices;
    model_params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error(std::string("cannot load GGUF ") + argv[1] +
                                 "; check llama.cpp model support and preceding diagnostics");
    }
    const int width = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::vector<llama_token> prompt;
    for (int i = 5; i < argc; ++i) {
        const int token = parse_int(argv[i], "TOKEN_ID", 0);
        if (token >= width) {
            throw std::runtime_error("token ID " + std::to_string(token) +
                                     " is outside vocabulary width " + std::to_string(width));
        }
        prompt.push_back(token);
    }

    auto params = llama_context_default_params();
    params.n_ctx = max_context;
    params.n_batch = params.n_ubatch = prompt_len;
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = threads;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv = params.op_offload = false;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx || llama_n_ctx_seq(ctx.get()) < static_cast<uint32_t>(max_context)) {
        throw std::runtime_error("cannot initialize llama.cpp CPU context at requested capacity with F32 KV");
    }
    if (llama_n_threads(ctx.get()) != threads || llama_n_threads_batch(ctx.get()) != threads) {
        throw std::runtime_error("llama.cpp CPU context did not retain the requested thread settings");
    }
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    const auto memory = llama_get_memory(ctx.get());
    if (!batch || !memory) {
        throw std::runtime_error("comparison requires a llama.cpp decoder with sequence memory");
    }

    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[2], std::ios::binary);
    auto forward = [&](const llama_token *tokens, int count, int past, const char *phase) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            const llama_pos pos = past + i;
            const int index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (index != i || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), index, i == count - 1)) {
                throw std::runtime_error(std::string(phase) + ": cannot enqueue requested token/position");
            }
        }
        const int status = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (status != 0) {
            throw std::runtime_error(std::string(phase) + ": llama.cpp decode returned " +
                                     std::to_string(status) + "; see preceding diagnostics");
        }
        const int position = llama_memory_seq_pos_max(memory, 0);
        if (position != past + count - 1) {
            throw std::runtime_error(std::string(phase) + ": llama.cpp sequence memory position " +
                                     std::to_string(position) + " does not match the requested history");
        }
        const float *row = llama_get_logits_ith(ctx.get(), count - 1);
        if (!row || !std::all_of(row, row + width, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error(std::string(phase) + ": llama.cpp did not produce complete finite logits");
        }
        write_row(out, row, width);
        return std::pair{position, std::max_element(row, row + width) - row};
    };
    const auto prefill = forward(prompt.data(), prompt_len, 0, "prefill");
    const auto decode = forward(&prompt.back(), 1, prompt_len, "cached decode");
    out.close();
    std::cout << "{\"width\":" << width << ",\"context_capacity\":" << llama_n_ctx_seq(ctx.get())
              << ",\"positions\":[" << prefill.first << ',' << decode.first
              << "],\"argmax\":[" << prefill.second << ',' << decode.second
              << "],\"consumed_ids\":[[";
    for (int i = 0; i < prompt_len; ++i) {
        if (i != 0) {
            std::cout << ',';
        }
        std::cout << prompt[i];
    }
    std::cout << "],[" << prompt.back() << "]]}\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << "llama_checkpoint_probe: " << error.what() << '\n';
    return 1;
}

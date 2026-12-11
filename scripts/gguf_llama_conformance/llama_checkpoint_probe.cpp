#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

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

void write_peak_rss(std::ostream &out) {
#if defined(__APPLE__) || defined(__linux__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss >= 0) {
        uint64_t bytes = static_cast<uint64_t>(usage.ru_maxrss);
#ifdef __linux__
        bytes *= 1024; // Linux reports KiB; Darwin reports bytes.
#endif
        out << bytes;
        return;
    }
#endif
    out << "null";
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
    const auto load_begin = std::chrono::steady_clock::now();
    int warmups = 0, runs = 0, steps = 1, gpu_layers = 0, ubatch_size = 0;
    std::string_view kv_storage;
    while (argc > 1) {
        const std::string_view option = argv[1];
        if (option == "--benchmark" && argc >= 5 && runs == 0) {
            warmups = parse_int(argv[2], "WARMUPS", 1);
            runs = parse_int(argv[3], "RUNS", 1);
            steps = parse_int(argv[4], "DECODE_STEPS", 1);
            if (warmups > std::numeric_limits<int>::max() - runs) {
                throw std::runtime_error("WARMUPS + RUNS exceeds the run-count limit");
            }
            argv += 4;
            argc -= 4;
        } else if (option == "--gpu-layers" && argc >= 3 && gpu_layers == 0) {
            gpu_layers = parse_int(argv[2], "GPU_LAYERS", 1);
            argv += 2;
            argc -= 2;
        } else if (option == "--kv-storage" && argc >= 3 && kv_storage.empty()) {
            kv_storage = argv[2];
            if (kv_storage != "float32" && kv_storage != "float16") {
                throw std::runtime_error("--kv-storage requires float32 or float16");
            }
            argv += 2;
            argc -= 2;
        } else if (option == "--ubatch-size" && argc >= 3 && ubatch_size == 0) {
            ubatch_size = parse_int(argv[2], "UBATCH_SIZE", 1);
            argv += 2;
            argc -= 2;
        } else if (!option.empty() && option.front() != '-') {
            break;
        } else {
            throw std::runtime_error("invalid or duplicate option " + std::string(option) +
                "; see --benchmark, --gpu-layers, --kv-storage, and --ubatch-size");
        }
    }
    if (argc < 6 || (gpu_layers != 0 && runs == 0)) {
        throw std::runtime_error("usage: llama_checkpoint_probe [--benchmark WARMUPS RUNS DECODE_STEPS] [--gpu-layers GPU_LAYERS] [--ubatch-size UBATCH_SIZE] [--kv-storage float32|float16] MODEL OUTPUT CONTEXT THREADS TOKEN_ID [TOKEN_ID ...]");
    }
    const int max_context = parse_int(argv[3], "CONTEXT", 2);
    const int threads = parse_int(argv[4], "THREADS", 1);
    const int prompt_len = argc - 5;
    if (steps > max_context - prompt_len) {
        throw std::runtime_error("CONTEXT must fit the prompt and all cached decode steps");
    }

    const llama_backend backend;
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t cpu_only_devices[] = {nullptr};
    if (gpu_layers == 0) {
        model_params.devices = cpu_only_devices;
    } else if (!llama_supports_gpu_offload()) {
        throw std::runtime_error("--gpu-layers needs a llama.cpp build and device with GPU offload");
    }
    model_params.n_gpu_layers = gpu_layers;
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
    params.n_batch = prompt_len;
    params.n_ubatch = ubatch_size == 0 ? prompt_len : std::min(ubatch_size, prompt_len);
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = threads;
    if (kv_storage.empty()) kv_storage = "float32";
    params.type_k = params.type_v = kv_storage == "float16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv = params.op_offload = gpu_layers > 0;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx || llama_n_ctx_seq(ctx.get()) < static_cast<uint32_t>(max_context)) {
        throw std::runtime_error("cannot initialize llama.cpp context at requested capacity and selected KV storage");
    }
    if (llama_n_threads(ctx.get()) != threads || llama_n_threads_batch(ctx.get()) != threads) {
        throw std::runtime_error("llama.cpp context did not retain the requested thread settings");
    }
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    const auto memory = llama_get_memory(ctx.get());
    if (!batch || !memory) {
        throw std::runtime_error("comparison requires a llama.cpp decoder with sequence memory");
    }

    const auto load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_begin).count();
    struct Forward {
        int position;
        std::ptrdiff_t greedy;
        const float *row;
        double wall_s;
    };
    auto forward = [&](const llama_token *tokens, int count, int past, const char *phase) {
        const auto begin = std::chrono::steady_clock::now();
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
        // Fetching the last logits row synchronizes device work. Stop the
        // clock at host logits, before checking or copying the vocabulary row.
        const float *row = llama_get_logits_ith(ctx.get(), count - 1);
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const int position = llama_memory_seq_pos_max(memory, 0);
        if (position != past + count - 1) {
            throw std::runtime_error(std::string(phase) + ": llama.cpp sequence memory position " +
                                     std::to_string(position) + " does not match the requested history");
        }
        if (!row || !std::all_of(row, row + width, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error(std::string(phase) + ": llama.cpp did not produce complete finite logits");
        }
        return Forward{position, std::max_element(row, row + width) - row, row, wall_s};
    };
    auto open_row_file = [](const std::string &path) {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path, std::ios::binary);
        return out;
    };
    if (runs > 0) {
        std::cout << std::setprecision(17);
        std::cout << "{\"scope\":\"llama_cpp_checkpoint_benchmark\",\"width\":" << width
                  << ",\"context_capacity\":" << llama_n_ctx_seq(ctx.get())
                  << ",\"ubatch_size\":" << llama_n_ubatch(ctx.get())
                  << ",\"kv_storage\":\"" << kv_storage << "\""
                  << ",\"gpu_layers_requested\":" << gpu_layers << ",\"threads\":" << threads
                  << ",\"load_wall_s\":" << load_s << ",\"teacher_forced_id\":" << prompt.back()
                  << ",\"prompt_ids\":[";
        for (int i = 0; i < prompt_len; ++i) {
            if (i != 0) std::cout << ',';
            std::cout << prompt[i];
        }
        std::cout << "]}\n";
        for (int run = 0; run < warmups + runs; ++run) {
            llama_memory_clear(memory, true);
            for (int step = 0; step <= steps; ++step) {
                const bool prefill = step == 0;
                const char *phase = prefill ? "prefill" : "decode";
                const int count = prefill ? prompt_len : 1;
                const int past = prefill ? 0 : prompt_len + step - 1;
                const auto row = forward(prefill ? prompt.data() : &prompt.back(), count, past, phase);
                const std::string path = std::string(argv[2]) + ".run" + std::to_string(run) +
                                         ".step" + std::to_string(step) + ".f32";
                if (std::filesystem::exists(path)) {
                    throw std::runtime_error("benchmark logits path already exists: " + path + "; use a fresh output prefix");
                }
                auto out = open_row_file(path);
                write_row(out, row.row, width);
                out.close();
                std::cout << "{\"phase\":\"" << phase << "\",\"warmup\":" << (run < warmups ? "true" : "false")
                          << ",\"run\":" << run << ",\"step\":" << step << ",\"wall_s\":" << row.wall_s
                          << ",\"past\":" << past + count << ",\"input_tokens\":" << count
                          << ",\"vocab\":" << width << ",\"greedy\":" << row.greedy
                          << ",\"peak_rss_bytes\":";
                write_peak_rss(std::cout);
                std::cout << "}\n";
            }
        }
        return 0;
    }
    auto out = open_row_file(argv[2]);
    const auto prefill = forward(prompt.data(), prompt_len, 0, "prefill");
    write_row(out, prefill.row, width);
    const auto decode = forward(&prompt.back(), 1, prompt_len, "cached decode");
    write_row(out, decode.row, width);
    out.close();
    std::cout << "{\"width\":" << width << ",\"context_capacity\":" << llama_n_ctx_seq(ctx.get())
              << ",\"positions\":[" << prefill.position << ',' << decode.position
              << "],\"argmax\":[" << prefill.greedy << ',' << decode.greedy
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

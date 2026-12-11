/* Emit a direct ggml Metal MUL_MAT_ID reference for the packed Qwen4 bank. */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <float.h>
#include <math.h>
#include <string.h>

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void require(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static FILE *open_file(const char *name, const char *mode) {
    FILE *file = fopen(name, mode);
    if (!file) {
        perror(name);
        exit(EXIT_FAILURE);
    }
    return file;
}

static void write_all(const char *name, const void *data, size_t bytes) {
    FILE *file = open_file(name, "wb");
    require(fwrite(data, 1, bytes, file) == bytes, "write incomplete");
    require(fclose(file) == 0, "close failed");
}

static int compare_double(const void *a, const void *b) {
    double left = *(const double *)a;
    double right = *(const double *)b;
    return (left > right) - (left < right);
}

static void load_bank(struct ggml_tensor *bank, const char *path, int cpu) {
    const size_t packed_bytes = ggml_row_size(GGML_TYPE_Q4_K, bank->ne[0])
        * bank->ne[1] * bank->ne[2];
    unsigned char *packed = malloc(packed_bytes);
    require(packed != NULL, "cannot allocate packed weight input");
    FILE *file = open_file(path, "rb");
    require(fread(packed, 1, packed_bytes, file) == packed_bytes && fgetc(file) == EOF,
            "bank file must contain exactly one Qwen4 expert bank");
    fclose(file);
    if (cpu) {
        float *decoded = malloc(ggml_nbytes(bank));
        require(decoded != NULL, "cannot allocate decoded CPU reference weights");
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(packed, decoded, ggml_nelements(bank));
        ggml_backend_tensor_set(bank, decoded, 0, ggml_nbytes(bank));
        free(decoded);
    } else {
        ggml_backend_tensor_set(bank, packed, 0, packed_bytes);
    }
    free(packed);
}

static void set_rows_reference(void) {
    enum { width = 256 };
    for (int capacity = 256; capacity <= 2048; capacity *= 8) {
        struct ggml_context *ctx = ggml_init((struct ggml_init_params) {
            .mem_size = 1 << 20, .no_alloc = true,
        });
        require(ctx != NULL, "cannot initialize SetRows graph");
        struct ggml_tensor *cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, capacity);
        struct ggml_tensor *row = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
        struct ggml_tensor *index = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        struct ggml_tensor *present = ggml_set_rows(ctx, cache, row, index);
        require(present->view_src == cache, "ggml SetRows must alias its destination tensor");
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, present);
        ggml_backend_t backend = ggml_backend_metal_init();
        require(backend != NULL && ggml_backend_supports_op(backend, present),
                "ggml Metal rejected SetRows");
        ggml_backend_buffer_t buffers = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buffers != NULL && cache->data == present->data,
                "ggml SetRows must reuse the physical buffer");
        const size_t bytes = ggml_nbytes(cache);
        float *data = malloc(bytes);
        require(data != NULL, "cannot allocate SetRows fixture");
        for (int i = 0; i < width * capacity; ++i) data[i] = (float)(i % 251);
        float update[width];
        for (int i = 0; i < width; ++i) update[i] = -1.f;
        const int64_t selected = capacity / 2;
        ggml_backend_tensor_set(cache, data, 0, bytes);
        ggml_backend_tensor_set(row, update, 0, sizeof(update));
        ggml_backend_tensor_set(index, &selected, 0, sizeof(selected));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "ggml Metal SetRows compute failed");
        ggml_backend_tensor_get(cache, data, 0, bytes);
        for (int i = 0; i < width * capacity; ++i) {
            require(data[i] == (i / width == selected ? -1.f : (float)(i % 251)),
                    "SetRows altered a non-selected row or did not update the selected row");
        }
        printf("SetRows rows=%d same_buffer=yes updated_row_bytes=%zu cache_bytes=%zu\n",
               capacity, sizeof(update), bytes);
        free(data);
        ggml_backend_buffer_free(buffers);
        ggml_backend_free(backend);
        ggml_free(ctx);
    }
}

// Q8_1 is an intermediate dot-product format with no ggml to_float entry.
static void q8_1_reference(const block_q8_1 *packed, float *decoded) {
    const struct ggml_type_traits_cpu *q4 = ggml_get_type_traits_cpu(GGML_TYPE_Q4_1);
    require(q4->vec_dot_type == GGML_TYPE_Q8_1 && q4->vec_dot,
            "ggml Q4_1 must provide a CPU dot product with Q8_1");
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < QK8_1; ++lane) {
            block_q4_1 basis = {0};
            // d=1 and m=0 make the dot product a one-lane probe.
            basis.d = ggml_fp32_to_fp16(1.0f);
            basis.qs[lane % (QK4_1 / 2)] = lane < QK4_1 / 2 ? 1 : 16;
            q4->vec_dot(QK8_1, &decoded[row * QK8_1 + lane], 0,
                        &basis, 0, &packed[row], 0, 1);
        }
    }
}

static void quantized_reference(void) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != NULL, "cannot initialize ggml CPU decoder reference");
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(type);
        if ((!traits->is_quantized && type != GGML_TYPE_F8_E4M3) ||
            (!traits->to_float && type != GGML_TYPE_Q8_K && type != GGML_TYPE_Q8_1)) continue;
        const size_t bytes = traits->type_size;
        const int64_t width = traits->blck_size;
        unsigned char *packed = malloc(2 * bytes);
        float *decoded = malloc(2 * width * sizeof(float));
        require(packed && decoded, "cannot allocate packed decoder fixture");
        for (size_t i = 0; i < 2 * bytes; ++i) {
            packed[i] = 0x20 + ((17 * i + i / bytes) % 31);
        }
        if (type == GGML_TYPE_Q8_K) {
            dequantize_row_q8_K((const block_q8_K *) packed, decoded, 2 * width);
        } else if (type == GGML_TYPE_Q8_1) {
            q8_1_reference((const block_q8_1 *) packed, decoded);
        } else {
            traits->to_float(packed, decoded, 2 * width);
        }
        char filename[64];
        snprintf(filename, sizeof(filename), "ggml-quant-%d.f32", type);
        write_all(filename, decoded, 2 * width * sizeof(float));
        free(decoded);
        free(packed);
    }
    ggml_backend_free(cpu);
}

static void solve_tri_reference(void) {
    enum { rows = 3, columns = 2, batch_axis = 2, batches = batch_axis * batch_axis };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize SolveTri graph");
    struct ggml_tensor *a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rows, rows, batch_axis, batch_axis);
    struct ggml_tensor *b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, columns, rows, batch_axis, batch_axis);
    float expected[batches * rows * columns];
    float *rhs = b->data;
    for (int batch = 0; batch < batches; ++batch) {
        const float matrix[] = { 2, NAN, NAN, batch + 1, -3, NAN, -1, 2, 4 };
        const float solution[] = { batch + 1, 1 - batch, -2, 3, 4, batch - 1 };
        memcpy((float *) a->data + batch * rows * rows, matrix, sizeof(matrix));
        memcpy(expected + batch * rows * columns, solution, sizeof(solution));
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                float sum = 0;
                for (int k = 0; k <= row; ++k) {
                    sum += matrix[row * rows + k] * solution[k * columns + column];
                }
                rhs[(batch * rows + row) * columns + column] = sum;
            }
        }
    }

    struct ggml_tensor *x = ggml_solve_tri(ctx, a, b, true, true, false);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU SolveTri failed");
    for (int i = 0; i < batches * rows * columns; ++i) {
        const float actual = ((const float *) x->data)[i];
        if (actual != expected[i]) {
            fprintf(stderr, "ggml CPU SolveTri output %d: expected %g, got %g\n",
                    i, expected[i], actual);
            exit(EXIT_FAILURE);
        }
    }
    puts("ggml SolveTri matched four batches and both RHS columns");
    ggml_free(ctx);
}

static void im2col_reference(void) {
    const float expected_1d[] = { 0, 2, 0, 7, 2, 4, 7, 9, 4, 0, 9, 0 };
    const float expected_2d[] = { 0, 1, 0, 4, 1, 2, 4, 5, 2, 3, 5, 6, 3, 0, 6, 0 };

    for (int spatial_rank = 1; spatial_rank <= 2; ++spatial_rank) {
        const bool is_2d = spatial_rank == 2;
        struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
        require(ctx != NULL, "cannot initialize Im2Col graph");
        struct ggml_tensor *kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, 1);
        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, is_2d ? 3 : 5, 2, 1, 1);
        float *data = input->data;
        for (int i = 0; i < ggml_nelements(input); ++i) {
            data[i] = (float) (i + 1);
        }
        const float *expected = is_2d ? expected_2d : expected_1d;
        const size_t count = is_2d ? sizeof(expected_2d) / sizeof(float)
                                   : sizeof(expected_1d) / sizeof(float);
        struct ggml_tensor *output = ggml_im2col(
            ctx, kernel, input, is_2d ? 1 : 2, 1, 1, 0, is_2d ? 1 : 2, 1,
            is_2d, GGML_TYPE_F32);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU Im2Col failed");
        require(ggml_nelements(output) == (int64_t) count, "ggml Im2Col output size mismatch");
        require(memcmp(output->data, expected, count * sizeof(float)) == 0,
                "ggml Im2Col patch order or values differed from expected");
        ggml_free(ctx);
    }
    puts("ggml Im2Col matched all 28 patch values");
}

static void packed_out_prod_reference(void) {
    enum { batches = 4, contraction = 3, columns = 2 };
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(type);
        if ((!traits->is_quantized && type != GGML_TYPE_F8_E4M3) ||
            !traits->to_float || type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K) continue;
        struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
        require(ctx != NULL, "cannot initialize packed OutProd graph");
        const int64_t width = 2 * traits->blck_size;
        struct ggml_tensor *a = ggml_new_tensor_4d(ctx, type, width, contraction, 2, 2);
        struct ggml_tensor *b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, columns, contraction, 2, 2);
        uint8_t *packed = a->data;
        for (size_t i = 0; i < ggml_nbytes(a); ++i) {
            packed[i] = 0x20 + ((17 * i + i / traits->type_size) % 31);
        }
        float *rhs = b->data;
        for (int i = 0; i < batches * contraction * columns; ++i) {
            rhs[i] = (float)(i % 11 - 5) / 8.f;
        }
        struct ggml_tensor *out = ggml_out_prod(ctx, a, b);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU packed OutProd failed");
        char filename[64];
        snprintf(filename, sizeof(filename), "ggml-out-prod-%d.f32", type);
        write_all(filename, out->data, ggml_nbytes(out));
        ggml_free(ctx);
    }
}

static void out_prod_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize OutProd graph");
    struct ggml_tensor *a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 2, 1);
    struct ggml_tensor *b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 2, 4, 2);
    const float banks[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    memcpy(a->data, banks, sizeof(banks));
    for (int i = 0; i < 16; ++i) {
        ((float *) b->data)[i] = (float) (i + 1);
    }

    struct ggml_tensor *packed = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
    const uint8_t nibble[] = { 0x99, 0xaa };
    for (int row = 0; row < 2; ++row) {
        uint8_t *block = (uint8_t *) packed->data + row * ggml_row_size(GGML_TYPE_Q4_0, 32);
        block[0] = 0;
        block[1] = 0x3c;
        memset(block + 2, nibble[row], 16);
    }
    struct ggml_tensor *half = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, 2);
    ((ggml_fp16_t *) half->data)[0] = ggml_fp32_to_fp16(1.f);
    ((ggml_fp16_t *) half->data)[1] = ggml_fp32_to_fp16(2.f);
    struct ggml_tensor *rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    const float rhs_values[] = { 1, 2, 3, 4 };
    memcpy(rhs->data, rhs_values, sizeof(rhs_values));

    struct ggml_tensor *grouped_y = ggml_out_prod(ctx, a, b);
    struct ggml_tensor *packed_y = ggml_out_prod(ctx, packed, rhs);
    struct ggml_tensor *half_y = ggml_out_prod(ctx, half, rhs);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, grouped_y);
    ggml_build_forward_expand(graph, packed_y);
    ggml_build_forward_expand(graph, half_y);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU OutProd failed");
    for (int i = 0; i < 8; ++i) {
        const float *bank = banks + (i % 4 / 2) * 4;
        for (int column = 0; column < 2; ++column) {
            const float expected = (2 * i + 1) * bank[column] + (2 * i + 2) * bank[2 + column];
            require(((const float *) grouped_y->data)[2 * i + column] == expected,
                    "ggml OutProd FP32 batch grouping differed");
        }
    }
    for (int i = 0; i < 64; ++i) {
        require(((const float *) packed_y->data)[i] == (i < 32 ? 7.f : 10.f),
                "ggml OutProd Q4_0 values differed");
    }
    require(((const float *) half_y->data)[0] == 7.f && ((const float *) half_y->data)[1] == 10.f,
            "ggml OutProd FP16 values differed");
    puts("ggml OutProd matched all 82 grouped FP32, Q4_0, and FP16 values");
    ggml_free(ctx);
}

static void conv2d_reference(void) {
    const float coefficients[] = { 1, -1, 2, 1 };
    const float expected[][4] = { { 6, 24, 6, 33 }, { -2, -2, 53, 56 } };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 64 << 20 });
    require(ctx != NULL, "cannot initialize Conv2d graph");
    for (int depthwise = 0; depthwise <= 1; ++depthwise) {
        const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
        for (int precision = 0; precision < 2 + depthwise; ++precision) {
            const enum ggml_type type = types[precision];
            struct ggml_tensor *w = ggml_new_tensor_4d(ctx, type, 2, 1, depthwise ? 1 : 2,
                                                       depthwise ? 2 : 1);
            struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, depthwise ? 4 : 3,
                                                       depthwise ? 3 : 2, 2, 1);
            for (int i = 0; i < ggml_nelements(x); ++i) {
                ((float *) x->data)[i] = (float) (i + 1);
            }
            for (int i = 0; i < 4; ++i) {
                if (type == GGML_TYPE_F32) ((float *) w->data)[i] = coefficients[i];
                if (type == GGML_TYPE_F16) ((ggml_fp16_t *) w->data)[i] = ggml_fp32_to_fp16(coefficients[i]);
                if (type == GGML_TYPE_BF16) ((ggml_bf16_t *) w->data)[i] = ggml_fp32_to_bf16(coefficients[i]);
            }
            struct ggml_tensor *y = depthwise
                ? ggml_conv_2d_dw_direct(ctx, w, x, 1, 1, 0, -1, 2, 1)
                : ggml_conv_2d_direct(ctx, w, x, 2, 1, 1, 0, 1, 1);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU direct convolution failed");
            require(ggml_nelements(y) == 4, "ggml direct convolution output size mismatch");
            require(memcmp(y->data, expected[depthwise], sizeof(expected[depthwise])) == 0,
                    "ggml direct convolution values differed from expected");
        }
    }
    puts("ggml Conv2d and Conv2dDw matched all 20 output values");
    ggml_free(ctx);
}

static void conv_transpose_reference(void) {
    const float weights_1d[] = { 1, 2, 3, 4, -1, 1, 2, -2 };
    const float weights_2d[] = { 1, -1, 2, 1 };
    const float expected_1d[] = { -2, 3, 8, 9, 12, 0 };
    const float expected_2d[] = {
        1, -1, 2, -2, 0, 0, 0, 0, 3, -3, 4, -4,
        2, 1, 4, 2, 0, 0, 0, 0, 6, 3, 8, 4,
    };
    const float input[] = { 1, 2, 3, 4 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize transposed convolution graph");
    for (int spatial_rank = 1; spatial_rank <= 2; ++spatial_rank) {
        const bool one_dimensional = spatial_rank == 1;
        const float *weights = one_dimensional ? weights_1d : weights_2d;
        const float *expected = one_dimensional ? expected_1d : expected_2d;
        const size_t count = one_dimensional ? 6 : 24;
        for (int half = 0; half <= 1; ++half) {
            const enum ggml_type type = half ? GGML_TYPE_F16 : GGML_TYPE_F32;
            struct ggml_tensor *w = one_dimensional
                ? ggml_new_tensor_3d(ctx, type, 2, 2, 2)
                : ggml_new_tensor_4d(ctx, type, 2, 1, 2, 1);
            struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
            memcpy(x->data, input, sizeof(input));
            for (int i = 0; i < ggml_nelements(w); ++i) {
                if (half) ((ggml_fp16_t *) w->data)[i] = ggml_fp32_to_fp16(weights[i]);
                else ((float *) w->data)[i] = weights[i];
            }
            struct ggml_tensor *y = one_dimensional
                ? ggml_conv_transpose_1d(ctx, w, x, 1, 0, 1)
                : ggml_conv_transpose_2d_p0(ctx, w, x, 2);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU transposed convolution failed");
            require(ggml_nelements(y) == (int64_t) count,
                    "ggml transposed convolution output size mismatch");
            for (size_t i = 0; i < count; ++i) {
                require(((const float *) y->data)[i] == expected[i],
                        "ggml transposed convolution values differed from expected");
            }
        }
    }
    puts("ggml ConvTranspose1d and ConvTranspose2d matched all 60 output values");
    ggml_free(ctx);
}

static void col2im_reference(void) {
    const float overlap_expected[] = { 2, 10, 8, 22, 14, 5, 16, 11, 28, 17 };
    const float gaps_expected[] = { 1, 2, 0, 0, 3, 4 };
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize Col2Im1d graph");
    for (int overlap = 0; overlap <= 1; ++overlap) {
        const int count = overlap ? 10 : 6;
        const float *expected = overlap ? overlap_expected : gaps_expected;
        for (size_t d = 0; d < sizeof(types) / sizeof(types[0]); ++d) {
            const enum ggml_type type = types[d];
            struct ggml_tensor *x = ggml_new_tensor_2d(ctx, type, overlap ? 6 : 2, overlap ? 3 : 2);
            for (int i = 0; i < ggml_nelements(x); ++i) {
                const float value = (float) (i + 1);
                if (type == GGML_TYPE_F32) ((float *) x->data)[i] = value;
                if (type == GGML_TYPE_F16) ((ggml_fp16_t *) x->data)[i] = ggml_fp32_to_fp16(value);
                if (type == GGML_TYPE_BF16) ((ggml_bf16_t *) x->data)[i] = ggml_fp32_to_bf16(value);
            }
            struct ggml_tensor *y = ggml_col2im_1d(ctx, x, overlap ? 2 : 4, overlap ? 2 : 1,
                                                   overlap ? 1 : 0);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU Col2Im1d failed");
            require(ggml_nelements(y) == count, "ggml Col2Im1d output size mismatch");
            for (int i = 0; i < count; ++i) {
                float value;
                if (type == GGML_TYPE_F32) value = ((const float *) y->data)[i];
                else if (type == GGML_TYPE_F16) value = ggml_fp16_to_fp32(((const ggml_fp16_t *) y->data)[i]);
                else value = ggml_bf16_to_fp32(((const ggml_bf16_t *) y->data)[i]);
                require(value == expected[i], "ggml Col2Im1d values differed from expected");
            }
        }
    }
    puts("ggml Col2Im1d matched all 48 output values");
    ggml_free(ctx);
}

static void pooling_reference(void) {
    const struct {
        bool two_dimensional;
        enum ggml_op_pool mode;
        int width, height, kernel, padding, output;
        float data[4], expected[9];
    } cases[] = {
        { false, GGML_OP_POOL_AVG, 3, 1, 2, 2, 6,
          { 2, 4, 6 }, { 0, 2, 3, 5, 6, 0 } },
        { false, GGML_OP_POOL_MAX, 2, 1, 1, 1, 4,
          { -INFINITY, -2 }, { -FLT_MAX, -FLT_MAX, -2, -FLT_MAX } },
        { true, GGML_OP_POOL_AVG, 2, 2, 2, 1, 9,
          { 1, 2, 3, 4 }, { .25f, .75f, .5f, 1, 2.5f, 1.5f, .75f, 1.75f, 1 } },
        { true, GGML_OP_POOL_MAX, 2, 2, 2, 1, 9,
          { -1, -2, -3, -4 }, { -1, -1, -2, -1, -1, -2, -3, -3, -4 } },
    };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize pooling graph");
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        for (int half = 0; half <= 1; ++half) {
            struct ggml_tensor *x = ggml_new_tensor_2d(ctx,
                half ? GGML_TYPE_F16 : GGML_TYPE_F32, cases[c].width, cases[c].height);
            for (int i = 0; i < ggml_nelements(x); ++i) {
                if (half) ((ggml_fp16_t *) x->data)[i] = ggml_fp32_to_fp16(cases[c].data[i]);
                else ((float *) x->data)[i] = cases[c].data[i];
            }
            const int k = cases[c].kernel;
            const int p = cases[c].padding;
            struct ggml_tensor *y = cases[c].two_dimensional
                ? ggml_pool_2d(ctx, x, cases[c].mode, k, k, 1, 1, p, p)
                : ggml_pool_1d(ctx, x, cases[c].mode, k, 1, p);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU pooling failed");
            require(ggml_nelements(y) == cases[c].output, "ggml pooling output size mismatch");
            for (int i = 0; i < cases[c].output; ++i) {
                require(((const float *) y->data)[i] == cases[c].expected[i],
                        "ggml pooling values differed from expected");
            }
        }
    }
    puts("ggml Pool1d and Pool2d matched all 56 output values");
    ggml_free(ctx);
}

static void layout_reference(void) {
    const float input[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const float reflected[] = { 3, 2, 1, 2, 3, 4, 3, 7, 6, 5, 6, 7, 8, 7 };
    const float rolled[] = { 8, 5, 6, 7, 4, 1, 2, 3 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize layout graph");
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    memcpy(x->data, input, sizeof(input));
    struct ggml_tensor *pad = ggml_pad_reflect_1d(ctx, x, 2, 1);
    struct ggml_tensor *roll = ggml_roll(ctx, x, 1, -1, 0, 0);
    struct ggml_tensor *identity = ggml_roll(ctx, x, 0, 0, 0, 0);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, pad);
    ggml_build_forward_expand(graph, roll);
    ggml_build_forward_expand(graph, identity);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU layout graph failed");
    require(ggml_nbytes(pad) == sizeof(reflected) && memcmp(pad->data, reflected, sizeof(reflected)) == 0,
            "ggml PadReflect1d row order or values differed");
    require(ggml_nbytes(roll) == sizeof(rolled) && memcmp(roll->data, rolled, sizeof(rolled)) == 0,
            "ggml Roll axis order or values differed");
    require(ggml_nbytes(identity) == sizeof(input) && memcmp(identity->data, input, sizeof(input)) == 0,
            "ggml Roll with zero shifts changed input");
    puts("ggml PadReflect1d and Roll matched all 30 output values");
    ggml_free(ctx);
}

static void signal_reference(void) {
    const float times[] = { 0, 1, -2 };
    const float matrix[] = { 1, -0.f, 3, 4, -5, 6, 7, INFINITY };
    const bool masks[][4] = {
        { true, true, false, true }, { false, true, false, false },
        { true, false, true, true }, { false, false, true, false },
    };
    const enum ggml_tri_type modes[] = {
        GGML_TRI_TYPE_UPPER_DIAG, GGML_TRI_TYPE_UPPER,
        GGML_TRI_TYPE_LOWER_DIAG, GGML_TRI_TYPE_LOWER,
    };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 4 << 20 });
    require(ctx != NULL, "cannot initialize signal graph");
    struct ggml_tensor *steps = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    memcpy(steps->data, times, sizeof(times));
    const int widths[] = { 5, 4, 1 };
    for (int k = 0; k < 3; ++k) {
        const int dim = widths[k];
        struct ggml_tensor *y = ggml_timestep_embedding(ctx, steps, dim, 4);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU TimestepEmbedding failed");
        for (int t = 0; t < 3; ++t) {
            const float expected[] = { cosf(times[t]), cosf(times[t] * .5f),
                                       sinf(times[t]), sinf(times[t] * .5f), 0 };
            for (int j = 0; j < dim; ++j) {
                float actual = ((const float *) y->data)[t * dim + j];
                require(fabsf(actual - expected[dim == 1 ? 4 : j]) < 2e-6f,
                        "ggml TimestepEmbedding frequency or layout differed");
            }
        }
    }
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    for (int type = 0; type < 3; ++type) {
        struct ggml_tensor *x = ggml_new_tensor_3d(ctx, types[type], 2, 2, 2);
        for (int j = 0; j < 8; ++j) {
            if (type == 0) ((float *) x->data)[j] = matrix[j];
            else if (type == 1) ((ggml_fp16_t *) x->data)[j] = ggml_fp32_to_fp16(matrix[j]);
            else ((ggml_bf16_t *) x->data)[j] = ggml_fp32_to_bf16(matrix[j]);
        }
        for (int mode = 0; mode < 4; ++mode) {
            struct ggml_tensor *y = ggml_tri(ctx, x, modes[mode]);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU Tri failed");
            const size_t bytes = ggml_type_size(types[type]);
            const uint32_t zero = 0;
            for (int j = 0; j < 8; ++j) {
                const char *source = (const char *) x->data + j * bytes;
                const void *expected = masks[mode][j % 4] ? (const void *) source : &zero;
                require(memcmp((const char *) y->data + j * bytes, expected, bytes) == 0,
                        "ggml Tri mask or copied bits differed");
            }
        }
    }
    puts("ggml TimestepEmbedding and Tri matched all 126 output values");
    ggml_free(ctx);
}

static void add_id_reference(void) {
    const uint32_t payload = 0x7fc00180;
    float nan;
    memcpy(&nan, &payload, sizeof(nan));
    const float values[] = {
        -0.f, nan, 3, 4, 5, 6, 7, 8, -0.f, nan, 11, 12, 13, 14, 15, 16,
    };
    const float bank[] = { 1, 2, 10, 20 };
    const int32_t routes[] = { -1, 1, 0, 1 };
    const float expected[] = {
        -0.f, nan, 13, 24, 6, 8, 17, 28, -0.f, nan, 21, 32, 14, 16, 25, 36,
    };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize AddId graph");
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 2, 2);
    struct ggml_tensor *bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
    memcpy(x->data, values, sizeof(values));
    memcpy(bias->data, bank, sizeof(bank));
    memcpy(ids->data, routes, sizeof(routes));
    struct ggml_tensor *y = ggml_add_id(ctx, x, bias, ids);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU AddId failed");
    require(ggml_nbytes(y) == sizeof(expected) && memcmp(y->data, expected, sizeof(expected)) == 0,
            "ggml AddId output or skipped-route bits differed");
    puts("ggml AddId matched all 16 outputs, including skipped-route bits");
    ggml_free(ctx);
}

static void strided_update_reference(void) {
    const int indices[] = { 1, 2, 7, 8, 3, 4, 9, 10 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize strided update graph");
    for (int mode = 0; mode < 3; ++mode) {
        const bool integer = mode == 2;
        const enum ggml_type type = integer ? GGML_TYPE_I32 : GGML_TYPE_F32;
        struct ggml_tensor *base = ggml_new_tensor_2d(ctx, type, 4, 4);
        struct ggml_tensor *patch = ggml_new_tensor_3d(ctx, type, 2, 2, 2);
        const size_t bytes = ggml_type_size(type);
        unsigned char expected[16 * sizeof(float)];
        for (int j = 0; j < 16; ++j) {
            if (integer) ((int32_t *) base->data)[j] = j;
            else ((float *) base->data)[j] = (float) j;
        }
        memcpy(expected, base->data, sizeof(expected));
        for (int j = 0; j < 8; ++j) {
            const int index = indices[j];
            if (integer) {
                const int32_t value = (1 << 26) + j;
                ((int32_t *) patch->data)[j] = value;
                memcpy(expected + index * bytes, &value, bytes);
            } else {
                ((float *) patch->data)[j] = (float) (100 + j);
                const float value = (float) (100 + j + (mode == 0 ? index : 0));
                memcpy(expected + index * bytes, &value, bytes);
            }
        }
        struct ggml_tensor *y = mode == 0
            ? ggml_acc(ctx, base, patch, 6 * bytes, 2 * bytes, 0, bytes)
            : ggml_set(ctx, base, patch, 6 * bytes, 2 * bytes, 0, bytes);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU strided update failed");
        require(ggml_nbytes(y) == sizeof(expected) && memcmp(y->data, expected, sizeof(expected)) == 0,
                "ggml strided update addresses or values differed");
    }
    puts("ggml Acc and Set matched all 48 output values");
    ggml_free(ctx);
}

static void volume_reference(void) {
    const float columns[] = {
        0, 1, 0, 5, 0, 2, 0, 6, 3, 0, 7, 0, 4, 0, 8, 0,
        0, 9, 0, 13, 0, 10, 0, 14, 11, 0, 15, 0, 12, 0, 16, 0,
    };
    const float convolved[] = { 22, 28, 24, 28, -4, -4, 4, 4, 70, 76, 56, 60, -4, -4, 4, 4 };
    const float weight_data[] = { 1, 2, 3, 4, -1, 1, 1, -1 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 64 << 20 });
    require(ctx != NULL, "cannot initialize volumetric graph");
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 1, 2, 4);
    for (int i = 0; i < 16; ++i) {
        ((float *) x->data)[i] = (float) (i + 1);
    }
    for (int half = 0; half <= 1; ++half) {
        const enum ggml_type type = half ? GGML_TYPE_F16 : GGML_TYPE_F32;
        struct ggml_tensor *w = ggml_new_tensor_4d(ctx, type, 1, 1, 2, 4);
        for (int i = 0; i < 8; ++i) {
            if (half) ((ggml_fp16_t *) w->data)[i] = ggml_fp32_to_fp16(weight_data[i]);
            else ((float *) w->data)[i] = weight_data[i];
        }
        struct ggml_tensor *patch = ggml_im2col_3d(ctx, w, x, 2, 1, 1, 2, 0, 0, 1, 1, 1, 1, type);
        struct ggml_tensor *y = ggml_conv_3d_direct(ctx, w, x, 1, 1, 2, 0, 0, 1, 1, 1, 1, 2, 2, 2);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, patch);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU volumetric graph failed");
        require(ggml_nelements(patch) == 32 && ggml_nelements(y) == 16,
                "ggml volumetric output size mismatch");
        for (int i = 0; i < 32; ++i) {
            const float value = half ? ggml_fp16_to_fp32(((const ggml_fp16_t *) patch->data)[i])
                                     : ((const float *) patch->data)[i];
            require(value == columns[i], "ggml Im2Col3d output order or value differed");
        }
        require(memcmp(y->data, convolved, sizeof(convolved)) == 0,
                "ggml Conv3d output order or value differed");
    }
    puts("ggml Im2Col3d and Conv3d matched all 96 output values");
    ggml_free(ctx);
}

static void windows_reference(void) {
    const int sizes[][2] = { { 3, 5 }, { 2, 4 } };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize window graph");
    for (int k = 0; k < 2; ++k) {
        const int h = sizes[k][0], w = sizes[k][1];
        const int columns = (w + 1) / 2;
        struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, w, h);
        for (int i = 0; i < h * w * 2; ++i) {
            ((float *) x->data)[i] = (float) (i + 1);
        }
        struct ggml_tensor *part = ggml_win_part(ctx, x, 2);
        struct ggml_tensor *y = ggml_win_unpart(ctx, part, w, h, 2);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU window graph failed");
        float expected[48] = { 0 };
        for (int row = 0; row < h; ++row) {
            for (int col = 0; col < w; ++col) {
                const int tile = row / 2 * columns + col / 2;
                const int location = tile * 8 + row % 2 * 4 + col % 2 * 2;
                memcpy(expected + location, (const float *) x->data + (row * w + col) * 2,
                       2 * sizeof(float));
            }
        }
        const size_t extent = (size_t) ((h + 1) / 2 * columns * 8) * sizeof(float);
        require(ggml_nbytes(part) == extent && memcmp(part->data, expected, extent) == 0,
                "ggml WinPart padding or order differed");
        require(ggml_nbytes(y) == ggml_nbytes(x) && memcmp(y->data, x->data, ggml_nbytes(x)) == 0,
                "ggml WinUnpart round trip differed");
    }
    puts("ggml WinPart and WinUnpart matched all 110 window and reconstruction values");
    ggml_free(ctx);
}

static void relative_position_reference(void) {
    const uint16_t entries[] = {
        0x8000, 0x7c00, 0x7d15, 0x0001, 0x7fff, 0xfc00, 0x3c00, 0xfe07, 0x4000,
        0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
    };
    const int rows[] = { 2, 1, 0, 3, 2, 1, 4, 3, 2 };
    const float large = 16777216.f;
    const float wx[] = { -large, 1, 2, 4, 6, 8, 10, 12 };
    const float hy[] = { 1, 1, 6, 8, 10, 12, 14, 16 };
    const float expected[] = {
        0, large, 1, large,
        large + 8, large + 10, large + 10, large + 12,
        large + 16, large + 18, large + 18, large + 20,
        large + 24, large + 26, large + 26, large + 28,
    };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize relative-position graph");
    struct ggml_tensor *table = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 3, 5);
    memcpy(table->data, entries, sizeof(entries));
    struct ggml_tensor *scores = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
    for (int i = 0; i < 16; ++i) {
        ((float *) scores->data)[i] = large;
    }
    struct ggml_tensor *width = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, 2);
    struct ggml_tensor *height = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, 2);
    memcpy(width->data, wx, sizeof(wx));
    memcpy(height->data, hy, sizeof(hy));
    struct ggml_tensor *lookup = ggml_get_rel_pos(ctx, table, 3, 3);
    struct ggml_tensor *biased = ggml_add_rel_pos(ctx, scores, width, height);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, lookup);
    ggml_build_forward_expand(graph, biased);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU relative-position graph failed");
    const ggml_fp16_t *data = table->data;
    const ggml_fp16_t *actual = lookup->data;
    for (int row = 0; row < 9; ++row) {
        require(memcmp(actual + row * 3, data + rows[row] * 3, 3 * sizeof(*actual)) == 0,
                "ggml relative position indexing or values differed");
    }
    require(memcmp(biased->data, expected, sizeof(expected)) == 0,
            "ggml relative position bias or accumulation order differed");
    puts("ggml GetRelPos and AddRelPos matched all 43 output values");
    ggml_free(ctx);
}

static void softmax_reference(void) {
    const float mask_values[] = {
        -1, 0, -INFINITY, 0, -2, 0, 10, 20, 30,
        -2, 0, -1, -INFINITY, -1, -2, 60, 50, 40,
    };
    const float sink_values[] = { 0, .25f, .5f, 1, 1.5f, 2 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize softmax graph");
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 2, 6, 2);
    struct ggml_tensor *sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 6);
    memcpy(sinks->data, sink_values, sizeof(sink_values));
    for (int i = 0; i < 72; ++i) ((float *) x->data)[i] = (float) (2 * (i % 3));
    for (int half = 0; half <= 1; ++half) {
        struct ggml_tensor *mask = ggml_new_tensor_4d(ctx, half ? GGML_TYPE_F16 : GGML_TYPE_F32, 3, 3, 2, 1);
        for (int i = 0; i < 18; ++i) {
            if (half) ((ggml_fp16_t *) mask->data)[i] = ggml_fp32_to_fp16(mask_values[i]);
            else ((float *) mask->data)[i] = mask_values[i];
        }
        struct ggml_tensor *y = ggml_soft_max_ext(ctx, x, mask, .5f, 4.f);
        ggml_soft_max_add_sinks(y, sinks);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU standalone SoftMax failed");
        for (int row = 0; row < 24; ++row) {
            const int h = row / 2 % 6;
            const float slope = h < 4 ? powf(.5f, h + 1) : powf(sqrtf(.5f), 2 * (h - 4) + 1);
            const int offset = (h % 2 * 3 + row % 2) * 3;
            float mass[3], denominator = expf(sink_values[h]);
            for (int j = 0; j < 3; ++j) {
                mass[j] = expf((float) j + slope * mask_values[offset + j]);
                denominator += mass[j];
            }
            for (int j = 0; j < 3; ++j) {
                const float actual = ((const float *) y->data)[row * 3 + j];
                require(fabsf(actual - mass[j] / denominator) < 2e-6f,
                        "ggml SoftMax mask, head slope, or sink normalization differed");
            }
        }
    }
    puts("ggml SoftMax matched all 144 outputs with repeated masks and sinks");
    ggml_free(ctx);
}

static void rope_reference(void) {
    const float expected[][12] = {
        { 1, 2, 6.23348808f, -.454004526f, 7.91123199f, 5.72056818f,
          7, 8, -11.6728935f, 12.1060333f, 7.30039072f, 18.9938602f },
        { 1, 2, 4.40831232f, 7.69839048f, -6.42741919f, 5.79989767f,
          7, 8, -13.9843006f, 3.92370009f, -12.8582926f, 20.5070438f },
    };
    const int32_t positions[] = { -2, 3 };
    const float factors[] = { 1, 2, 3 };
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize Rope graph");
    struct ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    struct ggml_tensor *freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    memcpy(pos->data, positions, sizeof(positions));
    memcpy(freq->data, factors, sizeof(factors));
    for (int precision = 0; precision < 3; ++precision) {
        struct ggml_tensor *x = ggml_new_tensor_3d(ctx, types[precision], 6, 1, 2);
        for (int i = 0; i < 12; ++i) {
            const float v = (float) (i + 1);
            if (precision == 0) ((float *) x->data)[i] = v;
            else if (precision == 1) ((ggml_fp16_t *) x->data)[i] = ggml_fp32_to_fp16(v);
            else ((ggml_bf16_t *) x->data)[i] = ggml_fp32_to_bf16(v);
        }
        for (int mode = 0; mode < 2; ++mode) {
            struct ggml_tensor *y = ggml_rope_ext(ctx, x, pos, freq, 4,
                mode ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL,
                16, 4.f, .5f, mode ? 1.f : 0.f, 1.25f, 2.f, 1.f);
            ggml_rope_set_offset(y, 2);
            ggml_rope_set_truncate(y, false);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                    "ggml CPU scalar-position Rope failed");
            for (int i = 0; i < 12; ++i) {
                const float want = expected[mode][i];
                if (precision == 0)
                    require(fabsf(((const float *) y->data)[i] - want) < 8e-6f, "ggml FP32 Rope differed");
                else if (precision == 1)
                    require(((const ggml_fp16_t *) y->data)[i] == ggml_fp32_to_fp16(want), "ggml FP16 Rope differed");
                else
                    require(((const ggml_bf16_t *) y->data)[i].bits == ggml_fp32_to_bf16(want).bits, "ggml BF16 Rope differed");
            }
        }
    }
    puts("ggml Rope matched all 72 outputs for scalar-position layouts and YaRN");
    ggml_free(ctx);
}

static void multistream_rope_reference(void) {
    const float expected[][16] = {
        {-3.66705227f, -2.37733221f, -6.7702527f, -8.62810898f, 3.54298234f, 5.86074162f, 3.4876461f, 2.35705996f, -15.5661879f, -12.2692871f, -18.2170753f, -19.9136143f, 2.77376795f, 12.0608721f, 3.76007128f, 1.85686588f},
        {-3.66705227f, -6.15977097f, -6.59273577f, 0.982724905f, 3.54298234f, -1.43430185f, -3.81258869f, 8.89012051f, -15.5661879f, -13.8266354f, -13.0067205f, -1.27125382f, 2.77376795f, -10.2383652f, -13.2975645f, 19.9595566f},
        {-3.66705227f, -2.82670498f, -4.26939011f, -5.08893013f, 3.54298234f, -5.65771484f, 6.30652905f, -7.35546017f, -15.5661879f, 4.05879879f, -18.2170773f, 4.26511669f, 2.77376795f, -16.7190361f, 3.76006866f, -19.5399284f},
        {4.74765682f, 5.41831064f, 7.19467688f, 7.06251335f, 1.86004043f, 3.26219368f, -2.49732375f, -5.48825121f, 8.07554531f, 15.3881607f, 9.06184769f, 7.35840321f, -13.593585f, -7.69444752f, -16.2444725f, -18.5971489f},
    };
    const int32_t ids[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    int sections[] = { 2, 1, 1, 0 }, vision_sections[] = { 1, 1, 0, 0 };
    const int modes[] = { GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize multistream Rope graph");
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 1, 2);
    struct ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    memcpy(pos->data, ids, sizeof(ids));
    for (int i = 0; i < 16; ++i) ((float *) x->data)[i] = (float) (i + 1);
    for (int test = 0; test < 4; ++test) {
        struct ggml_tensor *y = test == 3
            ? ggml_rope_multi_back(ctx, x, pos, NULL, 8, sections, GGML_ROPE_TYPE_MROPE,
                                   0, 4.f, 1.f, 0.f, 1.f, 0.f, 0.f)
            : ggml_rope_multi(ctx, x, pos, NULL, test == 2 ? 4 : 8,
                              test == 2 ? vision_sections : sections, modes[test],
                              0, 4.f, 1.f, 0.f, 1.f, 0.f, 0.f);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "ggml CPU multistream Rope failed");
        for (int i = 0; i < 16; ++i) {
            require(fabsf(((const float *) y->data)[i] - expected[test][i]) < 2e-5f,
                    "ggml multistream Rope or RopeBack differed");
        }
    }
    puts("ggml multistream Rope and RopeBack matched all 64 outputs");
    ggml_free(ctx);
}

static struct ggml_tensor *read_expert_prefix(struct ggml_context *ctx, const char *file,
                                               int width, int depth) {
    const int experts = 3;
    struct ggml_tensor *weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, depth, width, experts);
    const size_t bytes = ggml_row_size(GGML_TYPE_Q4_K, depth) * width * experts;
    unsigned char *packed = malloc(bytes);
    require(packed != NULL, "cannot allocate Q4_K expert prefix");
    FILE *bank = open_file(file, "rb");
    require(fread(packed, 1, bytes, bank) == bytes, "Q4_K expert prefix is incomplete");
    require(fclose(bank) == 0, "close Q4_K bank failed");
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(packed, weights->data, ggml_nelements(weights));
    free(packed);
    return weights;
}

static struct ggml_tensor *expert_bias(struct ggml_context *ctx, int width, int salt) {
    struct ggml_tensor *bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 3);
    float *data = bias->data;
    for (int expert = 0; expert < 3; ++expert) {
        for (int channel = 0; channel < width; ++channel) {
            data[expert * width + channel] =
                (float) ((17 * expert + 5 * channel + salt) % 23 - 11) / 128.f;
        }
    }
    return bias;
}

static void biased_expert_reference(void) {
    const int32_t routes[] = { 2, -1, 0, 2 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 64 << 20 });
    require(ctx != NULL, "cannot initialize biased expert graph");
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 1);
    FILE *activation = open_file("activation.f32", "rb");
    require(fread(x->data, 1, ggml_nbytes(x), activation) == ggml_nbytes(x)
                && fgetc(activation) == EOF,
            "activation fixture must contain exactly 2048 FLOAT values");
    require(fclose(activation) == 0, "close activation failed");
    memcpy(ids->data, routes, sizeof(routes));

    struct ggml_tensor *gate = ggml_mul_mat_id(ctx, read_expert_prefix(ctx, "bank.q4k", 512, 2048), x, ids);
    struct ggml_tensor *up = ggml_mul_mat_id(ctx, read_expert_prefix(ctx, "up.q4k", 512, 2048), x, ids);
    gate = ggml_add_id(ctx, gate, expert_bias(ctx, 512, 1), ids);
    up = ggml_add_id(ctx, up, expert_bias(ctx, 512, 7), ids);
    struct ggml_tensor *hidden = ggml_swiglu_split(ctx, gate, up);
    ggml_set_output(hidden);
    struct ggml_tensor *down = ggml_mul_mat_id(ctx, read_expert_prefix(ctx, "down.q4k", 2048, 512), hidden, ids);
    struct ggml_tensor *y = ggml_add_id(ctx, down, expert_bias(ctx, 2048, 13), ids);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU biased expert graph failed");
    write_all("ggml_biased_hidden.f32", hidden->data, ggml_nbytes(hidden));
    write_all("ggml_biased_output.f32", y->data, ggml_nbytes(y));
    puts("wrote ggml reference for three decoded Qwen4 expert banks with synthetic indexed biases");
    ggml_free(ctx);
}

static void periodic_broadcast_reference(void) {
    const float right[] = { 1, 2, 4, 8, 1, 2 };
    const uint16_t bits[] = { 0x8000, 0x7d21, 0x0001 };
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize periodic broadcast graph");
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6, 4);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    struct ggml_tensor *half = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 3);
    for (int i = 0; i < 24; ++i) ((float *) a->data)[i] = 8.f * (float) (i + 1);
    memcpy(b->data, right, sizeof(right));
    memcpy(half->data, bits, sizeof(bits));
    struct ggml_tensor *outputs[] = { ggml_add(ctx, a, b), ggml_sub(ctx, a, b),
                                     ggml_mul(ctx, a, b), ggml_div(ctx, a, b) };
    struct ggml_tensor *repeated = ggml_repeat_4d(ctx, half, 3, 3, 1, 1);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int i = 0; i < 4; ++i) ggml_build_forward_expand(graph, outputs[i]);
    ggml_build_forward_expand(graph, repeated);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU periodic broadcasting failed");
    for (int i = 0; i < 24; ++i) {
        const float l = ((const float *) a->data)[i];
        const float r = right[i / 6 % 2 * 3 + i % 3];
        const float expected[] = { l + r, l - r, l * r, l / r };
        for (int op = 0; op < 4; ++op) {
            require(((const float *) outputs[op]->data)[i] == expected[op],
                    "ggml periodic arithmetic order or result differed");
        }
    }
    for (int row = 0; row < 3; ++row) {
        require(memcmp((const uint16_t *) repeated->data + row * 3, bits, sizeof(bits)) == 0,
                "ggml half Repeat did not preserve the input bits");
    }
    puts("ggml periodic broadcast and Repeat matched all 105 outputs");
    ggml_free(ctx);
}

static void mixed_arithmetic_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize mixed arithmetic graph");
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 32, 2);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 2);
    struct ggml_tensor *packed = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
    for (int i = 0; i < 64; ++i) {
        ((uint16_t *) a->data)[i] = 0x3c00;
        ((float *) b->data)[i] = 1.f / 2048.f;
    }
    for (int row = 0; row < 2; ++row) {
        uint8_t *block = (uint8_t *) packed->data + 18 * row;
        block[0] = 0;
        block[1] = 0x3c;
        memset(block + 2, row == 0 ? 0x99 : 0xaa, 16);
    }
    struct ggml_tensor *narrow = ggml_add(ctx, a, b);
    struct ggml_tensor *wide = ggml_add_cast(ctx, a, b, GGML_TYPE_F32);
    struct ggml_tensor *sum = ggml_add_cast(ctx, packed, b, GGML_TYPE_F32);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, narrow);
    ggml_build_forward_expand(graph, wide);
    ggml_build_forward_expand(graph, sum);
    require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
            "ggml CPU mixed arithmetic failed");
    for (int i = 0; i < 64; ++i) {
        require(((const uint16_t *) narrow->data)[i] == 0x3c00,
                "ggml FP16 midpoint did not round to even");
        require(((const float *) wide->data)[i] == 1.f + 1.f / 2048.f,
                "ggml AddCast did not preserve FP32 sum");
        require(((const float *) sum->data)[i] == 1.f + (float) (i / 32) + 1.f / 2048.f,
                "ggml packed AddCast did not decode and add in FP32");
    }
    puts("ggml mixed arithmetic matched all 192 outputs");
    ggml_free(ctx);
}

static void packed_add_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize packed Add graph");
    const enum ggml_type formats[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0
    };
    const float values[][4] = {
        { -8, 8, .5f, -.5f }, { -3, 12, -2.5f, .5f }, { -16, 16, .5f, -.5f },
        { -3, 28, -2.5f, .5f }, { -127, 127, .75f, -.75f },
    };
    for (int f = 0; f < 5; ++f) {
        struct ggml_tensor *a = ggml_new_tensor_2d(ctx, formats[f], 32, 2);
        struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 2);
        const size_t bytes = ggml_type_size(formats[f]);
        for (int row = 0; row < 2; ++row) {
            uint8_t *block = (uint8_t *) a->data + bytes * row;
            memset(block, 0, bytes);
            block[1] = 0x3c;
            switch (formats[f]) {
                case GGML_TYPE_Q4_0: memset(block + 2, 0x99, 16); break;
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_1: block[3] = 0x3c; break;
                case GGML_TYPE_Q5_0:
                    memset(block + 2, 0xff, 4);
                    memset(block + 6, 0x11, 16);
                    break;
                case GGML_TYPE_Q8_0: memset(block + 2, 1, 32); break;
                default: require(false, "unexpected packed reference format");
            }
        }
        float *rhs = b->data;
        for (int i = 0; i < 64; ++i) rhs[i] = -1.f;
        for (int i = 0; i < 4; ++i) rhs[i] = values[f][i] - 1.f;
        struct ggml_tensor *sum = ggml_add(ctx, a, b);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU packed Add failed");
        uint8_t expected[68] = {0};
        float dense[64] = {0};
        memcpy(dense, values[f], sizeof(values[f]));
        ggml_get_type_traits(formats[f])->from_float_ref(dense, expected, 64);
        require(memcmp(sum->data, expected, ggml_nbytes(sum)) == 0,
                "ggml packed Add bytes differed from the scalar codec");
    }
    // The portable reference uses roundf. Optimized Q8_0 kernels can round
    // exact ties to even, so the graph fixture above uses non-tie Q8_0 lanes.
    float tie[32] = { -127.f, 127.f, .5f, -.5f };
    uint8_t encoded[34];
    ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(tie, encoded, 32);
    require(encoded[4] == 1 && encoded[5] == 255, "ggml scalar Q8_0 ties differed");
    puts("ggml packed Add matched all 236 output bytes and scalar Q8_0 ties");
    ggml_free(ctx);
}

static void low_bit_packed_add_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize low-bit packed Add graph");
    const enum ggml_type formats[] = {
        GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
    };
    for (int f = 0; f < 4; ++f) {
        const int width = ggml_blck_size(formats[f]);
        struct ggml_tensor *a = ggml_new_tensor_1d(ctx, formats[f], width);
        struct ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        memset(a->data, 0, ggml_nbytes(a));
        memset(b->data, 0, ggml_nbytes(b));
        ((float *) b->data)[0] = -1.f;
        ((float *) b->data)[width - 1] = 1.f;
        struct ggml_tensor *sum = ggml_add(ctx, a, b);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU low-bit packed Add failed");
        uint8_t expected[66] = {0};
        switch (formats[f]) {
            case GGML_TYPE_Q1_0:
                expected[1] = 0x24;
                memset(expected + 2, 0xff, 16);
                expected[2] = 0xfe;
                break;
            case GGML_TYPE_Q2_0:
                expected[1] = 0x3c;
                memset(expected + 2, 0x55, 16);
                expected[2] = 0x54;
                expected[17] = 0x95;
                break;
            case GGML_TYPE_TQ1_0:
                memset(expected, 128, 48);
                memset(expected + 48, 127, 4);
                expected[0] = 43;
                expected[51] = 130;
                expected[53] = 0x3c;
                break;
            case GGML_TYPE_TQ2_0:
                memset(expected, 0x55, 64);
                expected[0] = 0x54;
                expected[63] = 0x95;
                expected[65] = 0x3c;
                break;
            default: require(false, "unexpected low-bit packed reference format");
        }
        require(memcmp(sum->data, expected, ggml_nbytes(sum)) == 0,
                "ggml low-bit packed Add bytes differed");
    }
    puts("ggml low-bit packed Add matched all 156 output bytes");
    ggml_free(ctx);
}

static void fp4_packed_add_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize FP4 packed Add graph");
    const enum ggml_type formats[] = { GGML_TYPE_MXFP4, GGML_TYPE_NVFP4 };
    for (int f = 0; f < 2; ++f) {
        const int width = ggml_blck_size(formats[f]);
        struct ggml_tensor *a = ggml_new_tensor_1d(ctx, formats[f], width);
        struct ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        memset(a->data, 0, ggml_nbytes(a));
        memset(b->data, 0, ggml_nbytes(b));
        float *rhs = b->data;
        uint8_t expected[36] = {0};
        rhs[0] = 6.f;
        if (f == 0) {
            rhs[1] = .75f;
            rhs[16] = -6.f;
            expected[0] = 127;
            expected[1] = 0xf7;
            expected[2] = 1;
        } else {
            rhs[8] = -6.f;
            rhs[16] = 3.f;
            rhs[32] = 6.f / 1024.f;
            rhs[48] = 1920.f;
            const uint8_t header[] = { 0x38, 0x30, 1, 0x7e, 0xf7 };
            memcpy(expected, header, sizeof(header));
            expected[12] = 7;
            expected[20] = 5;
            expected[28] = 6;
        }
        struct ggml_tensor *sum = ggml_add(ctx, a, b);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU FP4 packed Add failed");
        require(memcmp(sum->data, expected, ggml_nbytes(sum)) == 0,
                "ggml FP4 packed Add bytes differed");
    }
    puts("ggml FP4 packed Add matched all 53 output bytes");
    ggml_free(ctx);
}

static void k_packed_add_reference(enum ggml_type format) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize K-quant packed Add graph");
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, format, 256, 3);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 3);
    memset(a->data, 0, ggml_nbytes(a));
    uint8_t *packed = a->data;
    if (format == GGML_TYPE_Q6_K) {
        memset(packed + 192, 1, 16);
        packed[209] = 0x3c;
    } else if (format == GGML_TYPE_Q3_K) {
        packed[109] = 0xb4;
    } else if (format == GGML_TYPE_Q2_K) {
        memset(packed, 0x80, 16);
        packed[83] = 0x44;
    } else {
        memset(packed + 8, 0xa0, 4);
        packed[3] = 0x3c;
    }
    float *rhs = b->data;
    for (int lane = 0; lane < 256; ++lane) {
        const float value = (float) ((lane * 17 % 43) - 21) * (float) (1 + lane / 16);
        rhs[lane] = 32.f + value * .125f;
        rhs[256 + lane] = 0.f;
        rhs[512 + lane] = value / 1073741824.f;
    }
    struct ggml_tensor *sum = ggml_add(ctx, a, b);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU K-quant packed Add failed");
    const uint8_t *result = sum->data;
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < ggml_nbytes(sum); ++i) {
        hash = (hash ^ result[i]) * UINT64_C(1099511628211);
    }
    printf("ggml %s packed Add %zu bytes, FNV-1a %016llx\n",
           ggml_type_name(format),
           ggml_nbytes(sum), (unsigned long long) hash);
    ggml_free(ctx);
}

static void iq4_packed_add_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize IQ4 packed Add graph");
    const enum ggml_type formats[] = { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS };
    for (int f = 0; f < 2; ++f) {
        const int width = ggml_blck_size(formats[f]);
        struct ggml_tensor *a = ggml_new_tensor_2d(ctx, formats[f], width, 2);
        struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 2);
        memset(a->data, 0, ggml_nbytes(a));
        memset(b->data, 0, ggml_nbytes(b));
        uint8_t *packed = a->data;
        packed[1] = 0x3c;
        if (f == 0) {
            memset(packed + 2, 0x88, 16);
        } else {
            packed[2] = packed[3] = 0xaa;
            memset(packed + 4, 0x11, 4);
            memset(packed + 8, 0x88, 128);
        }
        float *rhs = b->data;
        for (int lane = 0; lane < width; ++lane) {
            const float value = (float) ((lane * 17 % 43) - 21) * (float) (1 + lane / 16);
            rhs[lane] = value * .125f - 1.f;
        }
        struct ggml_tensor *sum = ggml_add(ctx, a, b);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU IQ4 packed Add failed");
        const uint8_t *result = sum->data;
        // The scalar IQ4_NL reference leaves the zero block's lane codes
        // unspecified. Compare its scale but omit the lane payload.
        const size_t count = f == 0 ? 20 : ggml_nbytes(sum);
        uint64_t hash = UINT64_C(14695981039346656037);
        for (size_t i = 0; i < count; ++i) {
            hash = (hash ^ result[i]) * UINT64_C(1099511628211);
        }
        printf("ggml %s packed Add %zu bytes, FNV-1a %016llx\n",
               ggml_type_name(formats[f]), count, (unsigned long long) hash);
    }
    ggml_free(ctx);
}

static void fp8_packed_add_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize FP8 packed Add graph");
    const uint8_t input[] = { 0x38, 0x38, 0, 0, 0x80, 0, 0, 0x7f, 0, 0, 0, 0 };
    const float rhs[] = { 1.f / 16.f, 3.f / 16.f, .5f / 512.f, 7.5f / 512.f,
                          -0.f, INFINITY, -INFINITY, 0.f, NAN, 432.f, 464.f, -1.f / 1024.f };
    const uint8_t expected[] = { 0x38, 0x3a, 0, 8, 0x80, 0x7e, 0xfe, 0x7f, 0x7f, 0x7e, 0x7e, 0x80 };
    struct ggml_tensor *a = ggml_new_tensor_1d(ctx, GGML_TYPE_F8_E4M3, 12);
    struct ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 12);
    memcpy(a->data, input, sizeof(input));
    memcpy(b->data, rhs, sizeof(rhs));
    struct ggml_tensor *sum = ggml_add(ctx, a, b);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU FP8 packed Add failed");
    require(memcmp(sum->data, expected, sizeof(expected)) == 0,
            "ggml FP8 packed Add bytes differed");
    puts("ggml FP8 packed Add matched all 12 output bytes");
    ggml_free(ctx);
}

static void scalar_arithmetic_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize scalar arithmetic graph");
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    const float x[] = { 0, -0.f, 1, -2, 2, NAN, INFINITY, -INFINITY };
    const float expected[][8] = {
        { .5f, .5f, 2.5f, -3.5f, 4.5f, NAN, INFINITY, -INFINITY },
        { -0.f, -0.f, 1, -0.f, 1, 1, 1, -0.f },
        { 2, 2, 2, 2, 2, 2, 2, 2 },
    };
    for (int t = 0; t < 3; ++t) {
        struct ggml_tensor *input = ggml_new_tensor_1d(ctx, types[t], 8);
        if (types[t] == GGML_TYPE_F32) {
            memcpy(input->data, x, sizeof(x));
        } else if (types[t] == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(x, input->data, 8);
        } else {
            ggml_fp32_to_bf16_row(x, input->data, 8);
        }
        struct ggml_tensor *outputs[] = {
            ggml_scale_bias(ctx, input, 2.f, .5f),
            ggml_clamp(ctx, input, -0.f, 1.f),
            ggml_clamp(ctx, input, 2.f, 1.f),
        };
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (int op = 0; op < 3; ++op) ggml_build_forward_expand(graph, outputs[op]);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU scalar arithmetic failed");
        for (int op = 0; op < 3; ++op) {
            float got[8];
            if (types[t] == GGML_TYPE_F32) {
                memcpy(got, outputs[op]->data, sizeof(got));
            } else if (types[t] == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(outputs[op]->data, got, 8);
            } else {
                ggml_bf16_to_fp32_row(outputs[op]->data, got, 8);
            }
            for (int lane = 0; lane < 8; ++lane) {
                float want = expected[op][lane];
                require(isnan(want) ? isnan(got[lane]) : memcmp(&got[lane], &want, sizeof(float)) == 0,
                        "ggml Scale or Clamp output differed");
            }
        }
    }
    puts("ggml Scale and Clamp matched all 72 outputs");
    ggml_free(ctx);
}

static void elementwise_math_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize elementwise math graph");
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    const float x[] = { -2, -0.f, 0, 1, 4, NAN, INFINITY, -INFINITY };
    for (int t = 0; t < 3; ++t) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(types[t]);
        struct ggml_tensor *input = ggml_new_tensor_1d(ctx, types[t], 8);
        if (t == 0) memcpy(input->data, x, sizeof(x));
        else traits->from_float_ref(x, input->data, 8);
        struct ggml_tensor *outputs[] = {
            ggml_sqr(ctx, input), ggml_sqrt(ctx, input), ggml_log(ctx, input),
            ggml_sin(ctx, input), ggml_cos(ctx, input), ggml_leaky_relu(ctx, input, .25f, false),
        };
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (int op = 0; op < 6; ++op) ggml_build_forward_expand(graph, outputs[op]);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU elementwise math failed");
        for (int op = 0; op < 6; ++op) {
            float got[8], want[8];
            if (t == 0) memcpy(got, outputs[op]->data, sizeof(got));
            else traits->to_float(outputs[op]->data, got, 8);
            for (int lane = 0; lane < 8; ++lane) {
                const float v = x[lane];
                const float expected[] = {
                    v*v, sqrtf(v), logf(v), sinf(v), cosf(v),
                    (v > 0.f ? v : 0.f) + .25f * (v < 0.f ? v : 0.f),
                };
                want[lane] = expected[op];
            }
            if (t != 0) {
                uint16_t narrow[8];
                traits->from_float_ref(want, narrow, 8);
                traits->to_float(narrow, want, 8);
            }
            for (int lane = 0; lane < 8; ++lane) {
                require(isnan(want[lane]) ? isnan(got[lane])
                                          : memcmp(&got[lane], &want[lane], sizeof(float)) == 0,
                        "ggml elementwise math output differed");
            }
        }
    }
    puts("ggml elementwise math matched all 144 outputs");
    ggml_free(ctx);
}

static void reductions_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize ggml reduction graph");
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    struct ggml_tensor *m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
    struct ggml_tensor *h = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 1);
    struct ggml_tensor *bf = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4, 1);
    const float values[] = { 16777216.f, 1.f, -16777216.f, 0.f, -0.f, -0.f, -0.f, -0.f, 2.f, 2.f, 1.f, 2.f };
    const float arg_values[] = { 100.f, NAN, 2.f, 2.f, 4.f, 3.f, NAN, NAN };
    const int32_t lhs[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t rhs[] = { 1, 0, 3, 0, 5, 6, 0, 8 };
    const float half_values[] = { 2048.f, 1.f, -2048.f, 0.f };
    memcpy(x->data, values, sizeof(values));
    memcpy(m->data, arg_values, sizeof(arg_values));
    memcpy(a->data, lhs, sizeof(lhs));
    memcpy(b->data, rhs, sizeof(rhs));
    ggml_fp32_to_fp16_row(half_values, h->data, 4);
    ggml_fp32_to_bf16_row(values, bf->data, 4);
    struct ggml_tensor *outputs[] = {
        ggml_sum(ctx, x), ggml_sum_rows(ctx, x), ggml_mean(ctx, x), ggml_cumsum(ctx, x),
        ggml_argmax(ctx, m), ggml_count_equal(ctx, a, b), ggml_sum(ctx, h), ggml_sum(ctx, bf),
    };
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int op = 0; op < 8; ++op) ggml_build_forward_expand(graph, outputs[op]);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU reductions failed");
    const float sum[] = { 8.f };
    const float rows[] = { 1.f, 0.f, 7.f };
    const float mean[] = { .25f, 0.f, 1.75f };
    const float prefix[] = { 16777216.f, 16777216.f, 0.f, 0.f, -0.f, -0.f, -0.f, -0.f, 2.f, 4.f, 5.f, 7.f };
    const int32_t indices[] = { 3, 0 };
    const int64_t count[] = { 5 };
    const uint16_t half_sum[] = { 0x3c00 };
    const uint16_t bf_sum[] = { 0 };
    const void *expected[] = { sum, rows, mean, prefix, indices, count, half_sum, bf_sum };
    for (int op = 0; op < 8; ++op) {
        require(memcmp(outputs[op]->data, expected[op], ggml_nbytes(outputs[op])) == 0,
                "ggml reduction bytes differed");
    }
    puts("ggml reductions matched all 24 outputs");
    ggml_free(ctx);
}

static void row_selection_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize row selection graph");
    const float values[] = { 4, 1, 7, -3, 2, 2, 2, 1, 2, 0 };
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, 2);
    memcpy(x->data, values, sizeof(values));
    struct ggml_tensor *asc = ggml_argsort(ctx, x, GGML_SORT_ORDER_ASC);
    struct ggml_tensor *desc = ggml_argsort(ctx, x, GGML_SORT_ORDER_DESC);
    struct ggml_tensor *top = ggml_top_k(ctx, x, 2);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, asc);
    ggml_build_forward_expand(graph, desc);
    ggml_build_forward_expand(graph, top);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU row selection failed");

    const int32_t asc_first[] = { 3, 1, 4, 0, 2 };
    const int32_t desc_first[] = { 2, 0, 4, 1, 3 };
    require(memcmp(asc->data, asc_first, sizeof(asc_first)) == 0, "ascending unique row differed");
    require(memcmp(desc->data, desc_first, sizeof(desc_first)) == 0, "descending unique row differed");
    const int32_t *a = (const int32_t *) asc->data + 5;
    const int32_t *d = (const int32_t *) desc->data + 5;
    for (int i = 0; i < 5; ++i) {
        require(a[i] >= 0 && a[i] < 5 && d[i] >= 0 && d[i] < 5, "row-relative index out of range");
    }
    require(a[0] == 4 && a[1] == 2 && d[3] == 2 && d[4] == 4, "equal-value sort groups differed");
    const int32_t *k = top->data;
    require((k[0] == 0 && k[1] == 2) || (k[0] == 2 && k[1] == 0), "TopK membership differed");
    require(k[2] >= 0 && k[2] < 5 && k[3] >= 0 && k[3] < 5 && k[2] != k[3],
            "TopK equal-value indices invalid");
    require(values[5 + k[2]] == 2 && values[5 + k[3]] == 2, "TopK equal-value membership differed");
    puts("ggml ArgSort order and TopK membership matched both rows");
    ggml_free(ctx);
}

static void geometry_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize geometry graph");
    struct ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    struct ggml_tensor *h = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 1, 2);
    const uint32_t x_bits[] = { 0x80000000, 0x7fc00123, 0x40000000 };
    const uint16_t h_bits[] = { 0x8000, 0x7d21, 1, 0x3c00, 0xfc00, 0x7e04 };
    memcpy(x->data, x_bits, sizeof(x_bits));
    memcpy(h->data, h_bits, sizeof(h_bits));
    struct ggml_tensor *diag = ggml_diag(ctx, x);
    struct ggml_tensor *half_diag = ggml_diag(ctx, h);
    struct ggml_tensor *fill = ggml_fill(ctx, h, -0.f);
    struct ggml_tensor *range = ggml_arange(ctx, -1.25f, .5f, .375f);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, diag);
    ggml_build_forward_expand(graph, half_diag);
    ggml_build_forward_expand(graph, fill);
    ggml_build_forward_expand(graph, range);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU geometry failed");
    uint32_t diag_bits[9] = {0};
    uint16_t half_diag_bits[18] = {0};
    uint16_t fill_bits[6];
    for (int i = 0; i < 3; ++i) diag_bits[i * 4] = x_bits[i];
    for (int i = 0; i < 6; ++i) {
        half_diag_bits[(i / 3) * 9 + (i % 3) * 4] = h_bits[i];
        fill_bits[i] = 0x8000;
    }
    const float values[] = { -1.25f, -.875f, -.5f, -.125f, .25f };
    require(memcmp(diag->data, diag_bits, sizeof(diag_bits)) == 0, "ggml FLOAT Diag differed");
    require(memcmp(half_diag->data, half_diag_bits, sizeof(half_diag_bits)) == 0, "ggml FLOAT16 Diag differed");
    require(memcmp(fill->data, fill_bits, sizeof(fill_bits)) == 0, "ggml FLOAT16 Fill differed");
    require(ggml_nelements(range) == 5 && memcmp(range->data, values, sizeof(values)) == 0,
            "ggml Arange differed");
    puts("ggml Diag, Fill and Arange matched all 38 outputs");
    ggml_free(ctx);
}

static void pad_upscale_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize Pad and Upscale graph");
    struct ggml_tensor *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    const float values[] = {1, 2, 3, 4, 5, 6};
    memcpy(input->data, values, sizeof(values));
    struct ggml_tensor *outputs[] = {
        ggml_pad_ext(ctx, input, -1, 2, 1, 0, 0, 0, 0, 0),
        ggml_pad_ext_circular(ctx, input, 3, 0, 1, 0, 0, 0, 0, 0),
        ggml_interpolate(ctx, input, 5, 3, 1, 1, GGML_SCALE_MODE_NEAREST),
        ggml_interpolate(ctx, input, 6, 3, 1, 1, GGML_SCALE_MODE_NEAREST | GGML_SCALE_FLAG_ALIGN_CORNERS),
        ggml_interpolate(ctx, input, 5, 3, 1, 1, GGML_SCALE_MODE_BILINEAR),
        ggml_interpolate(ctx, input, 5, 3, 1, 1, GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS),
        ggml_interpolate(ctx, input, 2, 1, 1, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS),
    };
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int op = 0; op < 7; ++op) ggml_build_forward_expand(graph, outputs[op]);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU Pad and Upscale failed");
    const float expected[][18] = {
        {0, 0, 0, 0, 2, 3, 0, 0, 5, 6, 0, 0},
        {4, 5, 6, 4, 5, 6, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6},
        {1, 1, 2, 2, 3, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6},
        {1, 1, 1, 2, 2, 3, 1, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 6},
        {1, 1.4f, 2, 2.6f, 3, 2.5f, 2.9f, 3.5f, 4.1f, 4.5f, 4, 4.4f, 5, 5.6f, 6},
        {1, 1.40625f, 2, 2.59375f, 3, 2.5f, 2.90625f, 3.5f, 4.09375f, 4.5f, 4, 4.40625f, 5, 5.59375f, 6},
        {2.875f, 4.125f},
    };
    const int counts[] = {12, 18, 15, 18, 15, 15, 2};
    for (int op = 0; op < 7; ++op) {
        require(ggml_nelements(outputs[op]) == counts[op], "ggml Pad or Upscale output shape differed");
        const float *row = outputs[op]->data;
        for (int i = 0; i < counts[op]; ++i) {
            require(fabsf(row[i] - expected[op][i]) <= 2e-6f, "ggml Pad or Upscale result differed");
        }
    }
    puts("ggml Pad and Upscale matched all 95 outputs");
    ggml_free(ctx);
}

static void normalization_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize normalization graph");
    struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 4, 3, 1);
    struct ggml_tensor *weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    struct ggml_tensor *bf = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2, 2);
    const float weights[] = {2, -1, .5f, 3};
    const float bf_values[] = {1, 2, 3, 4};
    for (int i = 0; i < 24; ++i) ((float *) input->data)[i] = (float) i;
    memcpy(weight->data, weights, sizeof(weights));
    ggml_fp32_to_bf16_row(bf_values, bf->data, 4);
    struct ggml_tensor *rms = ggml_rms_norm(ctx, input, .25f);
    struct ggml_tensor *outputs[] = {
        ggml_norm(ctx, input, .25f), ggml_rms_norm(ctx, input, .25f), ggml_mul(ctx, rms, weight),
        ggml_group_norm(ctx, input, 2, .25f), ggml_l2_norm(ctx, input, 5.f),
        ggml_rms_norm(ctx, bf, .25f),
    };
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int op = 0; op < 6; ++op) ggml_build_forward_expand(graph, outputs[op]);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU normalization failed");
    for (int i = 0; i < 24; ++i) {
        const float x = (float) i;
        const float row = (float) (i / 2 * 2);
        const float energy = row * row + (row + 1.f) * (row + 1.f);
        const float rms = x / sqrtf(energy / 2.f + .25f);
        const float group_mean = i < 16 ? 7.5f : 19.5f;
        const float group_var = i < 16 ? 21.25f : 5.25f;
        const float expected[] = {
            (x - (row + .5f)) / sqrtf(.5f), rms, rms * weights[i % 4],
            (x - group_mean) / sqrtf(group_var + .25f), x / fmaxf(sqrtf(energy), 5.f),
        };
        for (int op = 0; op < 5; ++op) {
            require(fabsf(((float *) outputs[op]->data)[i] - expected[op]) <= 2e-6f,
                    "ggml FLOAT normalization result differed");
        }
    }
    float bf_expected[4];
    for (int i = 0; i < 4; ++i) {
        const int row = i / 2 * 2;
        const float a = bf_values[row], b = bf_values[row + 1];
        bf_expected[i] = bf_values[i] * (1.f / sqrtf((a*a + b*b) / 2.f + .25f));
    }
    uint16_t rounded[4];
    ggml_fp32_to_bf16_row(bf_expected, (ggml_bf16_t *) rounded, 4);
    require(memcmp(outputs[5]->data, rounded, sizeof(rounded)) == 0, "ggml BFLOAT16 RMS output differed");
    puts("ggml normalization matched all 124 outputs");
    ggml_free(ctx);
}

static void movement_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize movement graph");
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 2, 3, 2);
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 2);
    const uint16_t bits[] = {0x8000, 0x7d21, 1, 0x3c00, 0x3c01, 0xfc00, 0x7e04, 0x7bff, 0x4500, 0x0500, 0x7700, 0x4800};
    memcpy(x->data, bits, sizeof(bits));
    for (int i = 0; i < 36; ++i) ((uint8_t *) a->data)[i] = (uint8_t) i;
    for (int i = 0; i < 72; ++i) ((uint8_t *) b->data)[i] = (uint8_t) (100 + i);
    struct ggml_tensor *perm = ggml_permute(ctx, x, 2, 0, 1, 3);
    struct ggml_tensor *dup = ggml_dup(ctx, perm);
    struct ggml_tensor *cont = ggml_cont_2d(ctx, perm, 3, 4);
    struct ggml_tensor *reshape = ggml_reshape_2d(ctx, x, 4, 3);
    struct ggml_tensor *transpose = ggml_cont(ctx, ggml_transpose(ctx, x));
    struct ggml_tensor *concat = ggml_concat(ctx, x, x, 1);
    struct ggml_tensor *packed_reshape = ggml_reshape_2d(ctx, a, 64, 1);
    struct ggml_tensor *packed_concat = ggml_concat(ctx, a, b, 0);
    struct ggml_tensor *outputs[] = {dup, cont, reshape, transpose, concat, packed_reshape, packed_concat};
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int i = 0; i < 7; ++i) ggml_build_forward_expand(graph, outputs[i]);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU movement failed");

    const int pi[] = {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11};
    const int ti[] = {0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11};
    uint16_t p[12], tr[12], c[24];
    for (int i = 0; i < 12; ++i) {
        p[i] = bits[pi[i]];
        tr[i] = bits[ti[i]];
    }
    for (int i = 0; i < 24; ++i) c[i] = bits[i / 12 * 6 + i % 6];
    uint8_t joined[108];
    for (int r = 0; r < 2; ++r) {
        memcpy(joined + r*54, (const uint8_t *) a->data + r*18, 18);
        memcpy(joined + r*54 + 18, (const uint8_t *) b->data + r*36, 36);
    }
    const void *expected[] = {p, p, bits, tr, c, a->data, joined};
    for (int i = 0; i < 7; ++i) {
        require(memcmp(outputs[i]->data, expected[i], ggml_nbytes(outputs[i])) == 0,
                "ggml movement output bytes differed");
    }
    puts("ggml dense movement and Q4_0 block movement matched 288 output bytes");
    ggml_free(ctx);
}

static void view_copy_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize View and Cpy graph");
    struct ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4);
    struct ggml_tensor *packed = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 4);
    const uint16_t input[] = {0x8000, 1, 0x3c00, 0xc000};
    memcpy(x->data, input, sizeof(input));
    uint8_t *storage = packed->data;
    for (int block = 0; block < 4; ++block) {
        storage[block * 18] = 0;
        storage[block * 18 + 1] = 0x3c;
        memset(storage + block * 18 + 2, 0x99 + block * 0x11, 16);
    }
    struct ggml_tensor *view = ggml_cont(ctx, ggml_view_2d(ctx, x, 2, 2, 2, 2));
    struct ggml_tensor *copy = ggml_cpy(ctx, x, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2));
    struct ggml_tensor *packed_view = ggml_cont(ctx, ggml_view_2d(ctx, packed, 32, 2, 36, 18));
    struct ggml_tensor *packed_copy = ggml_cpy(ctx, packed, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 2));
    struct ggml_tensor *unpacked = ggml_cpy(ctx, packed, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 4));
    struct ggml_tensor *outputs[] = {view, copy, packed_view, packed_copy, unpacked};
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    for (int i = 0; i < 5; ++i) ggml_build_forward_expand(graph, outputs[i]);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU View and Cpy failed");
    const uint16_t expected_view[] = {1, 0x3c00, 0x3c00, 0xc000};
    const float expected_copy[] = {-0.f, 1.f / 16777216.f, 1.f, -2.f};
    uint8_t picked[36];
    memcpy(picked, storage + 18, 18);
    memcpy(picked + 18, storage + 54, 18);
    float expected_unpacked[128];
    for (int i = 0; i < 128; ++i) expected_unpacked[i] = (float) (1 + i / 32);
    const void *expected[] = {expected_view, expected_copy, picked, storage, expected_unpacked};
    for (int i = 0; i < 5; ++i) {
        require(memcmp(outputs[i]->data, expected[i], ggml_nbytes(outputs[i])) == 0,
                "ggml View or Cpy output bytes differed");
    }
    puts("ggml View and Cpy matched all 644 output bytes");
    ggml_free(ctx);
}

static void quantizing_copy_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize quantizing Cpy graph");
    const enum ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
    const float values[64] = {-8, 8, .5f, -.5f};
    uint8_t expected[36] = {0};
    expected[1] = 0x3c;
    memset(expected + 2, 0x88, 16);
    expected[2] = 0x80;
    expected[3] = 0x8f;
    expected[4] = 0x89;
    expected[19] = 0x80;
    memset(expected + 20, 0x88, 16);
    for (int t = 0; t < 3; ++t) {
        struct ggml_tensor *x = ggml_new_tensor_2d(ctx, types[t], 32, 2);
        struct ggml_tensor *dest = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 64);
        if (t == 0) memcpy(x->data, values, sizeof(values));
        else ggml_get_type_traits(types[t])->from_float_ref(values, x->data, 64);
        struct ggml_tensor *copy = ggml_cpy(ctx, x, dest);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, copy);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU quantizing Cpy failed");
        require(memcmp(copy->data, expected, sizeof(expected)) == 0,
                "ggml quantizing Cpy bytes differed");
    }
    puts("ggml quantizing Cpy matched all 108 output bytes");
    ggml_free(ctx);
}

static void unary_family_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize unary graph");
    const float samples[] = {-4, -.5f, -0.f, .5f, 2.5f, 22};
    const enum ggml_unary_op ops[] = {
        GGML_UNARY_OP_ABS, GGML_UNARY_OP_SGN, GGML_UNARY_OP_NEG, GGML_UNARY_OP_STEP,
        GGML_UNARY_OP_TANH, GGML_UNARY_OP_ELU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID,
        GGML_UNARY_OP_GELU, GGML_UNARY_OP_GELU_QUICK, GGML_UNARY_OP_SILU,
        GGML_UNARY_OP_HARDSWISH, GGML_UNARY_OP_HARDSIGMOID, GGML_UNARY_OP_EXP,
        GGML_UNARY_OP_EXPM1, GGML_UNARY_OP_SOFTPLUS, GGML_UNARY_OP_GELU_ERF,
        GGML_UNARY_OP_XIELU, GGML_UNARY_OP_FLOOR, GGML_UNARY_OP_CEIL, GGML_UNARY_OP_ROUND, GGML_UNARY_OP_TRUNC,
    };
    const enum ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
    for (int t = 0; t < 3; ++t) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(types[t]);
        struct ggml_tensor *input = ggml_new_tensor_1d(ctx, types[t], 6);
        if (t == 0) memcpy(input->data, samples, sizeof(samples));
        else traits->from_float_ref(samples, input->data, 6);
        struct ggml_tensor *outputs[sizeof(ops) / sizeof(ops[0])];
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); ++i) {
            outputs[i] = ops[i] == GGML_UNARY_OP_XIELU
                ? ggml_xielu(ctx, input, -.5f, .25f, .5f, -.01f)
                : ggml_unary(ctx, input, ops[i]);
            ggml_build_forward_expand(graph, outputs[i]);
        }
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU unary graph failed");
        for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); ++i) {
            float values[6];
            uint32_t bits[6];
            if (t == 0) memcpy(values, outputs[i]->data, sizeof(values));
            else traits->to_float(outputs[i]->data, values, 6);
            memcpy(bits, values, sizeof(bits));
            printf("[");
            for (int lane = 0; lane < 6; ++lane) printf("%s0x%08x", lane == 0 ? "" : ", ", bits[lane]);
            puts("],");
        }
    }
    ggml_free(ctx);
}

static void activation_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize activation gradient graph");
    const float x[] = {-4, -.5f, 0, .5f, 2.5f, 22};
    const float dy[] = {2, -3, .5f, -.25f, 1.5f, -2};
    for (int t = 0; t < 2; ++t) {
        const enum ggml_type type = t == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;
        struct ggml_tensor *input = ggml_new_tensor_1d(ctx, type, 6);
        struct ggml_tensor *grad = ggml_dup_tensor(ctx, input);
        if (t == 0) {
            memcpy(input->data, x, sizeof(x));
            memcpy(grad->data, dy, sizeof(dy));
        } else {
            ggml_fp32_to_fp16_row(x, input->data, 6);
            ggml_fp32_to_fp16_row(dy, grad->data, 6);
        }
        struct ggml_tensor *outputs[] = {
            ggml_silu_back(ctx, grad, input), ggml_sigmoid_back(ctx, grad, input),
        };
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (int i = 0; i < 2; ++i) ggml_build_forward_expand(graph, outputs[i]);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU activation gradient graph failed");
        for (int i = 0; i < 2; ++i) {
            float values[6];
            if (t == 0) memcpy(values, outputs[i]->data, sizeof(values));
            else ggml_fp16_to_fp32_row(outputs[i]->data, values, 6);
            for (int j = 0; j < 6; ++j) printf("%.9g, ", values[j]);
            puts("");
        }
    }
    ggml_free(ctx);
}

static void repeat_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize RepeatBack graph");
    struct ggml_tensor *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 6, 4, 2);
    struct ggml_tensor *target = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    float *values = input->data;
    for (int i = 0; i < 48; ++i) values[i] = i - 20;
    values[0] = 1e20f;
    values[3] = 1.f;
    values[12] = -1e20f;
    values[15] = 3.f;
    struct ggml_tensor *out = ggml_repeat_back(ctx, input, target);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU RepeatBack graph failed");
    for (int i = 0; i < 6; ++i) printf("%.9g, ", ((const float *)out->data)[i]);
    puts("");
    ggml_free(ctx);
}

static void softmax_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize SoftMaxBack graph");
    const float dy[] = {2, -4, 6, -1, 3, 7};
    const float y[] = {.25f, .5f, .25f, .125f, .125f, .75f};
    struct ggml_tensor *grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    struct ggml_tensor *prob = ggml_dup_tensor(ctx, grad);
    memcpy(grad->data, dy, sizeof(dy));
    memcpy(prob->data, y, sizeof(y));
    struct ggml_tensor *out = ggml_soft_max_ext_back(ctx, grad, prob, .625f, 0.f);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU SoftMaxBack graph failed");
    const float *dx = out->data;
    for (int row = 0; row < 2; ++row) {
        printf("%.9g, %.9g, %.9g\n", dx[3*row], dx[3*row + 1], dx[3*row + 2]);
    }
    ggml_free(ctx);
}

static void rms_norm_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize RmsNormBack graph");
    const float dy[] = {1e8f, 1.f, -1e8f, 3.f, 2.f, -1.f, .5f, 5.f};
    const float x[] = {1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    struct ggml_tensor *grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
    struct ggml_tensor *input = ggml_dup_tensor(ctx, grad);
    memcpy(grad->data, dy, sizeof(dy));
    memcpy(input->data, x, sizeof(x));
    struct ggml_tensor *out = ggml_rms_norm_back(ctx, grad, input, .25f);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU RmsNormBack graph failed");
    const float *dx = out->data;
    for (int i = 0; i < 8; ++i) printf("%.9g, ", dx[i]);
    puts("");
    ggml_free(ctx);
}

static void get_rows_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize GetRowsBack graph");
    const int32_t rows[] = {2, 2, 2, 0};
    struct ggml_tensor *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    struct ggml_tensor *target = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
    memcpy(ids->data, rows, sizeof(rows));
    for (int t = 0; t < 2; ++t) {
        const float large = t == 0 ? 1e8f : 32768.f;
        const float values[] = {large, 2, 1, 3, -large, -1, -2, 4};
        struct ggml_tensor *dy = ggml_new_tensor_2d(ctx, t == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16, 2, 4);
        if (t == 0) memcpy(dy->data, values, sizeof(values));
        else ggml_fp32_to_fp16_row(values, dy->data, 8);
        struct ggml_tensor *out = ggml_get_rows_back(ctx, dy, ids, target);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU GetRowsBack failed");
        const float *dx = out->data;
        for (int i = 0; i < 6; ++i) printf("%.9g, ", dx[i]);
        puts("");
    }
    ggml_free(ctx);
}

static void cross_entropy_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize cross entropy graph");
    const float x[] = {1000, 1001, 1003, 0, 0, 0, -4, -2, 3, -1000, -1001, -1002};
    const float l[] = {.125f, .375f, .5f, 1.f, 0, 0, 0, .75f, .25f, .5f, 0, .5f};
    struct ggml_tensor *logits = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 2);
    struct ggml_tensor *labels = ggml_dup_tensor(ctx, logits);
    struct ggml_tensor *dy = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    memcpy(logits->data, x, sizeof(x));
    memcpy(labels->data, l, sizeof(l));
    *(float *)dy->data = -1.5f;
    struct ggml_tensor *loss = ggml_cross_entropy_loss(ctx, logits, labels);
    struct ggml_tensor *dx = ggml_cross_entropy_loss_back(ctx, dy, logits, labels);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, loss);
    ggml_build_forward_expand(graph, dx);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU cross entropy failed");
    printf("%.9g\n", *(float *)loss->data);
    for (int i = 0; i < 12; ++i) printf("%.9g, ", ((const float *)dx->data)[i]);
    puts("");
    ggml_free(ctx);
}

static void pool_2d_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize Pool2dBack graph");
    const float x[] = {3, 3, 0, 3, 2, 1, -1, -1, -3, -2, -1, -3};
    const float dy[] = {4, 8, 12, 16, -4, -8, -12, -16};
    struct ggml_tensor *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 2);
    struct ggml_tensor *grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 2);
    memcpy(input->data, x, sizeof(x));
    memcpy(grad->data, dy, sizeof(dy));
    const enum ggml_op_pool modes[] = {GGML_OP_POOL_MAX, GGML_OP_POOL_AVG};
    for (int i = 0; i < 2; ++i) {
        struct ggml_tensor *out = ggml_pool_2d_back(ctx, grad, input, modes[i], 2, 2, 1, 1, 1, 0);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU Pool2dBack failed");
        for (int j = 0; j < 12; ++j) printf("%.9g, ", ((const float *)out->data)[j]);
        puts("");
    }
    ggml_free(ctx);
}

static void im2col_back_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize Im2ColBack graph");
    for (int mode = 0; mode < 2; ++mode) {
        const bool two_dimensional = mode == 1;
        int64_t dx_shape[] = {two_dimensional ? 4 : 6, two_dimensional ? 3 : 2, 2, two_dimensional ? 2 : 1};
        struct ggml_tensor *kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, two_dimensional ? 2 : 1, 1);
        struct ggml_tensor *dy = two_dimensional
            ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 2, 2, 2)
            : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 3, 2);
        for (int64_t i = 0; i < ggml_nelements(dy); ++i) {
            ((float *)dy->data)[i] = (float)((i % 17) - 8);
        }
        struct ggml_tensor *out = ggml_im2col_back(ctx, dy, kernel, dx_shape, 2, 1, 1, 0, 2, 1, two_dimensional);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU Im2ColBack failed");
        for (int64_t i = 0; i < ggml_nelements(out); ++i) printf("%.9g, ", ((const float *)out->data)[i]);
        puts("");
    }
    ggml_free(ctx);
}

static void optimizer_step_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize optimizer graph");
    for (int adam = 0; adam < 2; ++adam) {
        struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
        struct ggml_tensor *g = ggml_dup_tensor(ctx, w);
        struct ggml_tensor *m = ggml_dup_tensor(ctx, w);
        struct ggml_tensor *v = ggml_dup_tensor(ctx, w);
        struct ggml_tensor *params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, adam ? 7 : 2);
        const float weights[] = {2, -1, 0, 3};
        const float moments[] = {.5f, -.25f, 0, .75f};
        const float variances[] = {1, .25f, 0, .5f};
        const float gradient[2][4] = {{1, -2, .5f, 0}, {-1.5f, .25f, 2, -1}};
        memcpy(w->data, weights, sizeof(weights));
        memcpy(m->data, moments, sizeof(moments));
        memcpy(v->data, variances, sizeof(variances));
        ggml_set_param(w);
        struct ggml_tensor *updated = adam
            ? ggml_opt_step_adamw(ctx, w, g, m, v, params)
            : ggml_opt_step_sgd(ctx, w, g, params);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, updated);
        for (int step = 0; step < 2; ++step) {
            memcpy(g->data, gradient[step], sizeof(gradient[step]));
            const float p[] = {
                step == 0 ? .125f : .0625f, .5f, .75f, .03125f, .25f,
                step == 0 ? 2.f : 4.f/3.f, step == 0 ? 4.f : 16.f/7.f,
            };
            if (adam) memcpy(params->data, p, sizeof(p));
            else {
                ((float *)params->data)[0] = p[0];
                ((float *)params->data)[1] = p[4];
            }
            require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                    "ggml CPU optimizer step failed");
            struct ggml_tensor *states[] = {updated, m, v};
            for (int state = 0; state < (adam ? 3 : 1); ++state) {
                for (int i = 0; i < 4; ++i) printf("%.9g, ", ((const float *)states[state]->data)[i]);
                puts("");
            }
        }
    }
    ggml_free(ctx);
}

static void dense_get_rows_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize dense GetRows graph");
    const int32_t selections[] = {2, 0, 1, 1, 0, 2, 2, 1};
    struct ggml_tensor *ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 2, 2, 2);
    memcpy(ids->data, selections, sizeof(selections));
    const enum ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32};
    for (int t = 0; t < 4; ++t) {
        struct ggml_tensor *bank = ggml_new_tensor_4d(ctx, types[t], 2, 3, 2, 2);
        if (t == 3) {
            for (int i = 0; i < 24; ++i) ((int32_t *)bank->data)[i] = 16777216 + i;
        } else {
            float values[24];
            for (int i = 0; i < 24; ++i) values[i] = (i - 11) * .125f;
            if (t == 0) memcpy(bank->data, values, sizeof(values));
            else ggml_get_type_traits(types[t])->from_float_ref(values, bank->data, 24);
        }
        struct ggml_tensor *out = ggml_get_rows(ctx, bank, ids);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU dense GetRows failed");
        for (int i = 0; i < 16; ++i) {
            if (t == 3) printf("%d, ", ((const int32_t *)out->data)[i]);
            else printf("%.9g, ", ((const float *)out->data)[i]);
        }
        puts("");
    }
    ggml_free(ctx);
}

static void packed_get_rows_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize packed GetRows graph");
    struct ggml_tensor *bank = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, 32, 3, 2, 2);
    struct ggml_tensor *ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 2, 2, 2);
    const int32_t selected[] = {2, 0, 1, 1, 0, 2, 2, 1};
    memcpy(ids->data, selected, sizeof(selected));
    for (int row = 0; row < 12; ++row) {
        block_q4_0 *block = (block_q4_0 *)bank->data + row;
        block->d = ggml_fp32_to_fp16(1.f);
        memset(block->qs, (row + 1) * 17, sizeof(block->qs));
    }
    struct ggml_tensor *out = ggml_get_rows(ctx, bank, ids);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
            "ggml CPU packed GetRows failed");
    const float *values = out->data;
    for (int row = 0; row < 8; ++row) {
        for (int i = 1; i < 32; ++i)
            require(values[row * 32 + i] == values[row * 32], "expected a constant test row");
        printf("%.9g, ", values[row * 32]);
    }
    puts("");
    ggml_free(ctx);
}

static void packed_get_rows_codec_reference(void) {
    enum { batches = 4, rows = 3, choices = 3, blocks_per_row = 2 };
    const int32_t selected[] = {2, 0, 2, 1, 1, 0, 0, 2, 0, 2, 1, 2};
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != NULL, "cannot initialize ggml CPU packed GetRows references");
    for (int type = 0; type < GGML_TYPE_COUNT; ++type) {
        const struct ggml_type_traits *traits = ggml_get_type_traits(type);
        if ((!traits->is_quantized && type != GGML_TYPE_F8_E4M3) ||
            (!traits->to_float && type != GGML_TYPE_Q8_1 && type != GGML_TYPE_Q8_K)) continue;
        struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
        require(ctx != NULL, "cannot initialize codec GetRows graph");
        const int64_t width = blocks_per_row * traits->blck_size;
        struct ggml_tensor *bank = ggml_new_tensor_4d(ctx, type, width, rows, 2, 2);
        unsigned char *packed = bank->data;
        for (size_t i = 0; i < ggml_nbytes(bank); ++i) {
            packed[i] = 0x20 + ((17 * i + i / traits->type_size) % 31);
        }
        const size_t lanes = batches * choices * width;
        float *reference = malloc(lanes * sizeof(float));
        require(reference != NULL, "cannot allocate packed GetRows reference");
        if (type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K) {
            // These internal dot encodings lack a runnable upstream GetRows path.
            const size_t row_bytes = blocks_per_row * traits->type_size;
            for (int i = 0; i < batches * choices; ++i) {
                const unsigned char *row = packed + (i / choices * rows + selected[i]) * row_bytes;
                if (type == GGML_TYPE_Q8_1) {
                    q8_1_reference((const block_q8_1 *)row, reference + i * width);
                } else {
                    dequantize_row_q8_K((const block_q8_K *)row, reference + i * width, width);
                }
            }
        } else {
            struct ggml_tensor *ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, choices, 2, 2);
            memcpy(ids->data, selected, sizeof(selected));
            struct ggml_tensor *out = ggml_get_rows(ctx, bank, ids);
            struct ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                    "ggml CPU codec GetRows failed");
            memcpy(reference, out->data, lanes * sizeof(float));
        }
        char filename[64];
        snprintf(filename, sizeof(filename), "ggml-batched-get-rows-%d.f32", type);
        write_all(filename, reference, lanes * sizeof(float));
        free(reference);
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
}

static void dense_mul_mat_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize dense MulMat graph");
    const float weights[] = {1, 2, -1, -3, 1, .5f, 2, 0, 1, .5f, -2, 3};
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 1, 2, 4);
    for (int i = 0; i < 24; ++i) ((float *)x->data)[i] = (i - 10) * .137f;
    const enum ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
    for (int t = 0; t < 3; ++t) {
        struct ggml_tensor *w = ggml_new_tensor_4d(ctx, types[t], 3, 2, 1, 2);
        if (t == 0) memcpy(w->data, weights, sizeof(weights));
        else ggml_get_type_traits(types[t])->from_float_ref(weights, w->data, 12);
        struct ggml_tensor *out = ggml_mul_mat(ctx, w, x);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU dense MulMat failed");
        for (int i = 0; i < 16; ++i) printf("%.9g, ", ((const float *)out->data)[i]);
        puts("");
    }
    ggml_free(ctx);
}

static void dense_mul_mat_id_reference(void) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params) { .mem_size = 1 << 20 });
    require(ctx != NULL, "cannot initialize dense MulMatId graph");
    const float weights[] = {1, 2, -1, -3, 1, .5f, 2, 0, 1, .5f, -2, 3};
    const int32_t routes[] = {1, 0, -1, 1, 0, -1, 1, 0};
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 2);
    memcpy(ids->data, routes, sizeof(routes));
    for (int i = 0; i < 12; ++i) ((float *)x->data)[i] = (i - 5) * .137f;
    const enum ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
    for (int t = 0; t < 3; ++t) {
        struct ggml_tensor *w = ggml_new_tensor_3d(ctx, types[t], 3, 2, 2);
        if (t == 0) memcpy(w->data, weights, sizeof(weights));
        else ggml_get_type_traits(types[t])->from_float_ref(weights, w->data, 12);
        struct ggml_tensor *out = ggml_mul_mat_id(ctx, w, x, ids);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS,
                "ggml CPU dense MulMatId failed");
        for (int i = 0; i < 16; ++i) printf("%.9g, ", ((const float *)out->data)[i]);
        puts("");
    }
    ggml_free(ctx);
}

static int flash_attn_back_reference(void) {
    struct ggml_init_params params = { .mem_size = 8 * 1024 * 1024 };
    struct ggml_context *ctx = ggml_init(params);
    require(ctx != NULL, "allocate legacy attention fixture");
    struct ggml_tensor *q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 2, 4, 1);
    struct ggml_tensor *k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 4, 2, 1);
    struct ggml_tensor *v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 3, 2, 1);
    struct ggml_tensor *dy = ggml_dup_tensor(ctx, q);
    struct ggml_tensor *inputs[] = { q, k, v, dy };
    for (int input = 0; input < 4; ++input) {
        for (int i = 0; i < ggml_nelements(inputs[input]); ++i) {
            ((float *) inputs[input]->data)[i] = ((i * (input + 3) + input) % 19 - 9) / 16.0f;
        }
    }
    // Construct the layout of the disabled public constructor and execute
    // the retained CPU kernel. Each 24-float segment already meets alignment.
    require(24 * sizeof(float) % GGML_MEM_ALIGN == 0, "legacy gradient alignment");
    for (int masked = 0; masked < 2; ++masked) {
        struct ggml_tensor *out = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 72);
        out->op = GGML_OP_FLASH_ATTN_BACK;
        for (int i = 0; i < 4; ++i) {
            out->src[i] = inputs[i];
        }
        out->op_params[0] = masked;
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "compute legacy attention gradient");
        for (int i = 0; i < 72; ++i) {
            printf("%.9ef, ", ((float *) out->data)[i]);
            if ((i + 1) % 6 == 0) putchar('\n');
        }
    }
    ggml_free(ctx);
    return 0;
}

static int split_glu_low_precision_reference(void) {
    const float gate[] = { -3.25f, -1.75f, -0.3125f, 0.625f, 1.375f, 3.75f };
    const float up[] = { 1.75f, -0.9375f, -3.125f, 1.625f, -2.75f, 0.3125f };
    const enum ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_BF16 };
    struct ggml_init_params params = { .mem_size = 2 * 1024 * 1024 };
    struct ggml_context *ctx = ggml_init(params);
    require(ctx != NULL, "allocate GLU fixture");
    for (int dtype = 0; dtype < 2; ++dtype) {
        struct ggml_tensor *x = ggml_new_tensor_2d(ctx, types[dtype], 3, 2);
        struct ggml_tensor *g = ggml_dup_tensor(ctx, x);
        if (types[dtype] == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(gate, x->data, 6);
            ggml_fp32_to_fp16_row(up, g->data, 6);
        } else {
            ggml_fp32_to_bf16_row(gate, x->data, 6);
            ggml_fp32_to_bf16_row(up, g->data, 6);
        }
        struct ggml_tensor *outputs[] = {
            ggml_reglu_split(ctx, x, g),
            ggml_geglu_split(ctx, x, g),
            ggml_swiglu_split(ctx, x, g),
            ggml_geglu_erf_split(ctx, x, g),
            ggml_geglu_quick_split(ctx, x, g),
            ggml_swiglu_oai(ctx, x, g, 1.702f, 0.5f),
            ggml_swiglu_clamp(ctx, x, g, 0.5f),
        };
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        for (int op = 0; op < 7; ++op) {
            ggml_build_forward_expand(graph, outputs[op]);
        }
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "compute split GLU");
        for (int op = 0; op < 7; ++op) {
            for (int i = 0; i < 6; ++i) {
                uint16_t bits;
                memcpy(&bits, (const uint8_t *) outputs[op]->data + i * sizeof(bits), sizeof(bits));
                printf("0x%04x, ", (unsigned) bits);
            }
            putchar('\n');
        }
    }
    ggml_free(ctx);
    return 0;
}

static int q8_activation_matmul_reference(void) {
    struct ggml_init_params params = { .mem_size = 2 * 1024 * 1024 };
    struct ggml_context *ctx = ggml_init(params);
    require(ctx != NULL, "allocate Q8 activation fixture");
    struct ggml_tensor *x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 2, 2, 1);
    for (int i = 0; i < 256; ++i) {
        ((float *) x->data)[i] = ((i * 7 + i / 32 * 3) % 31 - 15) / 19.0f;
    }
    const enum ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
    for (int format = 0; format < 2; ++format) {
        struct ggml_tensor *w = ggml_new_tensor_2d(ctx, types[format], 64, 2);
        const size_t block_size = ggml_type_size(types[format]);
        uint8_t *bytes = w->data;
        for (int block = 0; block < 4; ++block) {
            uint8_t *data = bytes + block * block_size;
            data[0] = 0;
            data[1] = (uint8_t) (52 + block);
            for (size_t j = 0; j < block_size - 2; ++j) {
                data[2 + j] = (uint8_t) (j * 19 + block * 37 + 11);
            }
        }
        struct ggml_tensor *out = ggml_mul_mat(ctx, w, x);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "compute ggml Q8 activation projection");
        for (int i = 0; i < 8; ++i) {
            printf("%.9g, ", ((float *) out->data)[i]);
        }
        putchar('\n');
    }
    ggml_free(ctx);
    return 0;
}

static int q8_activation_mul_mat_id_reference(void) {
    struct ggml_init_params params = { .mem_size = 2 * 1024 * 1024 };
    struct ggml_context *ctx = ggml_init(params);
    require(ctx != NULL, "allocate Q8 routed activation fixture");
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 2);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 2);
    const int32_t routes[] = { 1, 0, 1, 0, 0, 1, 1, 0 };
    memcpy(ids->data, routes, sizeof(routes));
    for (int i = 0; i < 256; ++i) {
        ((float *) x->data)[i] = ((i * 7 + i / 32 * 3) % 31 - 15) / 19.0f;
    }
    const enum ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
    for (int format = 0; format < 2; ++format) {
        struct ggml_tensor *w = ggml_new_tensor_3d(ctx, types[format], 64, 2, 2);
        const size_t block_size = ggml_type_size(types[format]);
        uint8_t *bytes = w->data;
        for (int block = 0; block < 8; ++block) {
            uint8_t *data = bytes + block * block_size;
            data[0] = 0;
            data[1] = (uint8_t) (52 + block);
            for (size_t j = 0; j < block_size - 2; ++j) {
                data[2 + j] = (uint8_t) (j * 19 + block * 37 + 11);
            }
        }
        struct ggml_tensor *out = ggml_mul_mat_id(ctx, w, x, ids);
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        require(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS,
                "compute ggml Q8 activation routed projection");
        for (int i = 0; i < 16; ++i) {
            printf("%.9g, ", ((float *) out->data)[i]);
        }
        putchar('\n');
    }
    ggml_free(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--q8-activation-mul-mat-id") == 0) {
        return q8_activation_mul_mat_id_reference();
    }
    if (argc == 2 && strcmp(argv[1], "--q8-activation-matmul") == 0) {
        return q8_activation_matmul_reference();
    }
    if (argc == 2 && strcmp(argv[1], "--split-glu-low-precision") == 0) {
        return split_glu_low_precision_reference();
    }
    if (argc == 2 && strcmp(argv[1], "--flash-attn-back") == 0) {
        return flash_attn_back_reference();
    }
    if (argc == 2 && strcmp(argv[1], "--dense-mul-mat-id") == 0) {
        dense_mul_mat_id_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--dense-mul-mat") == 0) {
        dense_mul_mat_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--packed-get-rows-codecs") == 0) {
        packed_get_rows_codec_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--packed-get-rows") == 0) {
        packed_get_rows_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--dense-get-rows") == 0) {
        dense_get_rows_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--optimizer-step") == 0) {
        optimizer_step_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--im2col-back") == 0) {
        im2col_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--pool-2d-back") == 0) {
        pool_2d_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--cross-entropy") == 0) {
        cross_entropy_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--get-rows-back") == 0) {
        get_rows_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--rms-norm-back") == 0) {
        rms_norm_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--softmax-back") == 0) {
        softmax_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--repeat-back") == 0) {
        repeat_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--activation-back") == 0) {
        activation_back_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--unary-family") == 0) {
        unary_family_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--quantizing-copy") == 0) {
        quantizing_copy_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--view-copy") == 0) {
        view_copy_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--movement") == 0) {
        movement_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--normalization") == 0) {
        normalization_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--pad-upscale") == 0) {
        pad_upscale_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--geometry") == 0) {
        geometry_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--row-selection") == 0) {
        row_selection_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--reductions") == 0) {
        reductions_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--elementwise-math") == 0) {
        elementwise_math_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--scalar-arithmetic") == 0) {
        scalar_arithmetic_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--fp8-packed-add") == 0) {
        fp8_packed_add_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--iq4-packed-add") == 0) {
        iq4_packed_add_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--affine-k-packed-add") == 0) {
        k_packed_add_reference(GGML_TYPE_Q2_K);
        k_packed_add_reference(GGML_TYPE_Q4_K);
        k_packed_add_reference(GGML_TYPE_Q5_K);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--q3-k-packed-add") == 0) {
        k_packed_add_reference(GGML_TYPE_Q3_K);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--q6-k-packed-add") == 0) {
        k_packed_add_reference(GGML_TYPE_Q6_K);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--fp4-packed-add") == 0) {
        fp4_packed_add_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--low-bit-packed-add") == 0) {
        low_bit_packed_add_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--packed-add") == 0) {
        packed_add_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--mixed-arithmetic") == 0) {
        mixed_arithmetic_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--periodic-broadcast") == 0) {
        periodic_broadcast_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--biased-expert-mlp") == 0) {
        biased_expert_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--multistream-rope") == 0) {
        multistream_rope_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--rope") == 0) {
        rope_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--softmax") == 0) {
        softmax_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--relative-position") == 0) {
        relative_position_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--windows") == 0) {
        windows_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--volume") == 0) {
        volume_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--strided-update") == 0) {
        strided_update_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--add-id") == 0) {
        add_id_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--signal") == 0) {
        signal_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--layout") == 0) {
        layout_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--pool") == 0) {
        pooling_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--col2im") == 0) {
        col2im_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--conv-transpose") == 0) {
        conv_transpose_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--conv2d") == 0) {
        conv2d_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--packed-out-prod") == 0) {
        packed_out_prod_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--out-prod") == 0) {
        out_prod_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--im2col") == 0) {
        im2col_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--solve-tri") == 0) {
        solve_tri_reference();
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--quantized-reference") == 0) {
        quantized_reference();
        return EXIT_SUCCESS;
    }
    if (argc == 2 && strcmp(argv[1], "--set-rows") == 0) {
        set_rows_reference();
        return EXIT_SUCCESS;
    }
    int cpu = 0, mlp = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu-f32") == 0) cpu = 1;
        else if (strcmp(argv[i], "--expert-mlp") == 0) mlp = 1;
        else require(0, "usage: ggml_projection [--cpu-f32] [--expert-mlp] or ggml_projection [--set-rows | --quantized-reference]");
    }
    enum { depth = 2048, width = 512, experts = 256, selections = 8, repeats = 20 };
    struct ggml_init_params params = { .mem_size = 1 << 20, .no_alloc = true };
    struct ggml_context *ctx = ggml_init(params);
    require(ctx != NULL, "cannot initialize ggml graph");
    struct ggml_tensor *bank = ggml_new_tensor_3d(ctx, cpu ? GGML_TYPE_F32 : GGML_TYPE_Q4_K, depth, width, experts);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, depth, 1, 1);
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selections, 1);
    struct ggml_tensor *y = ggml_mul_mat_id(ctx, bank, x, ids);
    struct ggml_tensor *up = NULL, *down = NULL, *gate_up = NULL;
    if (mlp) {
        up = ggml_new_tensor_3d(ctx, bank->type, depth, width, experts);
        down = ggml_new_tensor_3d(ctx, bank->type, width, depth, experts);
        gate_up = ggml_swiglu_split(ctx, y, ggml_mul_mat_id(ctx, up, x, ids));
        ggml_set_output(gate_up);
        y = ggml_mul_mat_id(ctx, down, gate_up, ids);
    }
    ggml_set_name(y, mlp ? "qwen4_expert_mlp" : "qwen4_ffn_gate_projection");
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t backend = cpu ? ggml_backend_cpu_init() : ggml_backend_metal_init();
    require(backend != NULL, "cannot open ggml backend");
    require(ggml_backend_supports_op(backend, y), "selected ggml backend rejected MUL_MAT_ID");
    ggml_backend_buffer_t buffers = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffers != NULL, "cannot allocate ggml Metal buffers");

    load_bank(bank, "bank.q4k", cpu);
    if (mlp) {
        load_bank(up, "up.q4k", cpu);
        load_bank(down, "down.q4k", cpu);
    }

    float activation[depth];
    for (int i = 0; i < depth; ++i) {
        activation[i] = (float)((101 * i + 13) % 251 - 125) / 128.0f;
    }
    const int32_t routes[selections] = { 0, 7, 31, 63, 127, 155, 201, 255 };
    ggml_backend_tensor_set(x, activation, 0, sizeof(activation));
    ggml_backend_tensor_set(ids, routes, 0, sizeof(routes));
    double ms[repeats];
    for (int i = 0; i <= repeats; ++i) {
        uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "ggml graph compute failed");
        if (i > 0) ms[i - 1] = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6;
    }
    qsort(ms, repeats, sizeof(*ms), compare_double);
    printf("ggml %s graph_nodes=%d warm compute median_ms=%.6f\n",
           cpu ? "CPU F32 reference" : "Metal",
           ggml_graph_n_nodes(graph), (ms[9] + ms[10]) / 2.0);

    float result[selections * depth];
    const size_t result_bytes = ggml_nbytes(y);
    ggml_backend_tensor_get(y, result, 0, result_bytes);
    write_all("activation.f32", activation, sizeof(activation));
    write_all("routes.i32", routes, sizeof(routes));
    write_all(mlp ? "ggml_mlp.f32" : "ggml.f32", result, result_bytes);
    if (mlp) {
        const size_t gate_bytes = ggml_nbytes(gate_up);
        ggml_backend_tensor_get(gate_up, result, 0, gate_bytes);
        write_all("ggml_swiglu.f32", result, gate_bytes);
    }
    ggml_backend_buffer_free(buffers);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

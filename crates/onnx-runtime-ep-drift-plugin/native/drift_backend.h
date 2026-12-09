#ifndef NXRT_ML_DRIFT_BACKEND_H_
#define NXRT_ML_DRIFT_BACKEND_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(NXRT_DRIFT_BUILD_BACKEND)
#define NXRT_DRIFT_EXPORT __declspec(dllexport)
#else
#define NXRT_DRIFT_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NxrtDriftGraph NxrtDriftGraph;
typedef struct NxrtDriftSharedTensor NxrtDriftSharedTensor;

// The caller owns the returned handle and lends its dense, host-accessible
// base address to Session bindings. Do not read while a run writes the
// allocation or write while any run accesses it. Release only after all
// borrowing bindings and runs finish.
NXRT_DRIFT_EXPORT NxrtDriftSharedTensor *
nxrt_drift_allocate_shared_tensor(size_t bytes, void **data, char *error,
                                  size_t error_size);
NXRT_DRIFT_EXPORT void
nxrt_drift_release_shared_tensor(NxrtDriftSharedTensor *tensor);
NXRT_DRIFT_EXPORT void
nxrt_drift_shared_tensor_transfers(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes);

// Process-lifetime name of the backend implemented by this shared library.
NXRT_DRIFT_EXPORT const char *nxrt_drift_backend_name(void);

enum NxrtDriftOp {
  NXRT_DRIFT_ADD = 0,
  NXRT_DRIFT_MUL = 1,
  NXRT_DRIFT_DIV = 2,
  NXRT_DRIFT_POW = 3,
  NXRT_DRIFT_COS = 4,
  NXRT_DRIFT_SIN = 5,
  NXRT_DRIFT_NEG = 6,
  NXRT_DRIFT_SIGMOID = 7,
  NXRT_DRIFT_SQRT = 8,
  NXRT_DRIFT_ABS = 20,
  NXRT_DRIFT_EXP = 21,
  NXRT_DRIFT_LOG = 22,
  NXRT_DRIFT_TANH = 23,
  NXRT_DRIFT_CEIL = 24,
  NXRT_DRIFT_FLOOR = 25,
  NXRT_DRIFT_RELU = 26,
  NXRT_DRIFT_HARD_SWISH = 27,
  NXRT_DRIFT_SIGN = 28,
  NXRT_DRIFT_SUB = 29,
  NXRT_DRIFT_MISH = 30,
  NXRT_DRIFT_RECIPROCAL = 31,
  NXRT_DRIFT_SOFTSIGN = 32,
  NXRT_DRIFT_TAN = 33,
  NXRT_DRIFT_SINH = 34,
  NXRT_DRIFT_COSH = 35,
  NXRT_DRIFT_ATAN = 36,
  NXRT_DRIFT_ASINH = 37,
  NXRT_DRIFT_GELU = 38,
  NXRT_DRIFT_GELU_TANH = 39,
  NXRT_DRIFT_MAXIMUM = 40,
  NXRT_DRIFT_MINIMUM = 41,
  NXRT_DRIFT_ROUND_EVEN = 50,
  NXRT_DRIFT_SOFTPLUS = 51,
  NXRT_DRIFT_ASIN = 64,
  NXRT_DRIFT_ACOS = 65,
  NXRT_DRIFT_ACOSH = 66,
  NXRT_DRIFT_ATANH = 67,
  NXRT_DRIFT_ERF = 68,
  NXRT_DRIFT_EXPM1 = 71,
  NXRT_DRIFT_LOG1P = 72,
};

typedef struct NxrtDriftNode {
  uint32_t op;
  uint32_t left;
  uint32_t right;
} NxrtDriftNode;

// Values 0 through input_count - 1 are inputs, followed by the output of each
// node. Every value has the same dense FP32 shape, represented as a flat
// vector. Returns null on failure and writes a diagnostic if error is non-null.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile(const int32_t *shape, size_t rank, uint32_t input_count,
                   const NxrtDriftNode *nodes, size_t node_count,
                   const uint32_t *outputs, size_t output_count, char *error,
                   size_t error_size);

// Region shapes use BHWC. Nonnull constant inputs are copied during compile
// and omitted from the run argument array.
enum {
  NXRT_DRIFT_REGION_MATMUL = 9,
  NXRT_DRIFT_REGION_RESHAPE = 10,
  NXRT_DRIFT_REGION_TRANSPOSE = 11,
  NXRT_DRIFT_REGION_SOFTMAX = 12,
  NXRT_DRIFT_REGION_MEAN = 13,
  NXRT_DRIFT_REGION_EXPAND = 14,
  NXRT_DRIFT_REGION_CONCAT = 15,
  NXRT_DRIFT_REGION_SLICE = 16,
  NXRT_DRIFT_REGION_RMS = 17,
  NXRT_DRIFT_REGION_SMALL_ATTENTION = 18,
  NXRT_DRIFT_REGION_COMPARE_SELECT = 19,
  NXRT_DRIFT_REGION_CONV2D = 42,
  NXRT_DRIFT_REGION_MAX_POOL = 43,
  NXRT_DRIFT_REGION_AVG_POOL = 44,
  NXRT_DRIFT_REGION_AVG_POOL_INCLUDE_PAD = 45,
  NXRT_DRIFT_REGION_LEAKY_RELU = 46,
  NXRT_DRIFT_REGION_ELU = 47,
  NXRT_DRIFT_REGION_CELU = 48,
  NXRT_DRIFT_REGION_THRESHOLD_RELU = 49,
  NXRT_DRIFT_REGION_PAD_CONSTANT = 52,
  NXRT_DRIFT_REGION_PAD_REFLECT = 53,
  NXRT_DRIFT_REGION_PAD_EDGE = 54,
  NXRT_DRIFT_REGION_PAD_WRAP = 55,
  NXRT_DRIFT_REGION_CONV_TRANSPOSE_2D = 56,
  NXRT_DRIFT_REGION_LOG_SOFTMAX = 57,
  NXRT_DRIFT_REGION_HARDMAX = 58,
  NXRT_DRIFT_REGION_LP_NORMALIZATION = 59,
  NXRT_DRIFT_REGION_LRN_HEIGHT = 60,
  NXRT_DRIFT_REGION_LRN_WIDTH = 61,
  NXRT_DRIFT_REGION_LRN_CHANNELS = 62,
  NXRT_DRIFT_REGION_MEAN_VARIANCE_NORMALIZATION = 63,
  NXRT_DRIFT_REGION_SHRINK = 69,
  NXRT_DRIFT_REGION_LP_POOL = 70,
};
enum NxrtDriftRegionInputStorage {
  NXRT_DRIFT_REGION_INPUT_FP32 = 0,
  NXRT_DRIFT_REGION_INPUT_I64_TO_F32 = 1,
};

typedef struct NxrtDriftRegionInput {
  // Logical FP32 shape used by the region. An INT64 wire import stores
  // the same number of elements, each in two INT32 words.
  int32_t shape[4];
  uint32_t storage;
} NxrtDriftRegionInput;

typedef struct NxrtDriftRegionNode {
  NxrtDriftNode node;
  int32_t output[4];
  int32_t geometry[8];
} NxrtDriftRegionNode;

typedef struct NxrtDriftLoweringBuilder NxrtDriftLoweringBuilder;
typedef struct NxrtDriftLoweringValue NxrtDriftLoweringValue;

enum NxrtDriftElementwisePrimitive {
  NXRT_DRIFT_ELEMENTWISE_ADD = 0,
  NXRT_DRIFT_ELEMENTWISE_MUL = 1,
  NXRT_DRIFT_ELEMENTWISE_DIV = 2,
  NXRT_DRIFT_ELEMENTWISE_SUB = 3,
};

// The builder and value handles are borrowed only for the lowering callback.
// Primitives return builder-owned values valid until that callback returns.
// A primitive returns null and writes a diagnostic on failure.
typedef struct NxrtDriftLoweringApi {
  const NxrtDriftLoweringValue *(*tile)(
      NxrtDriftLoweringBuilder *, const NxrtDriftLoweringValue *,
      const int32_t shape[4], char *, size_t);
  const NxrtDriftLoweringValue *(*elementwise)(
      NxrtDriftLoweringBuilder *, uint32_t primitive, const NxrtDriftLoweringValue *,
      const NxrtDriftLoweringValue *, char *, size_t);
  // Copies the shader from the supplied byte span. The shader uses tensors
  // named left, right and output. Output has the same FP32 shape as left.
  const NxrtDriftLoweringValue *(*add_gpu_operation)(
      NxrtDriftLoweringBuilder *, const NxrtDriftLoweringValue *,
      const NxrtDriftLoweringValue *, const char *code, size_t code_len,
      char *, size_t);
} NxrtDriftLoweringApi;

// Return zero and publish the result from elementwise or add_gpu_operation on
// success. Otherwise return nonzero and write a diagnostic to the error buffer.
typedef int32_t (*NxrtDriftLowerRegionBinary)(
    const NxrtDriftLoweringApi *, NxrtDriftLoweringBuilder *, uint32_t op,
    const NxrtDriftLoweringValue *, const NxrtDriftLoweringValue *,
    const int32_t left[4], const int32_t right[4], const int32_t output[4],
    const NxrtDriftLoweringValue **result, char *error, size_t error_size);

// The Rust planner supplies one value-plan byte per input and instruction.
// An unused input may be omitted only when it is constant. A packed projection
// flag belongs to a MatMul instruction with shared immutable right weights.
// All arrays are borrowed only for compilation.
enum NxrtDriftRegionValuePlan {
  NXRT_DRIFT_VALUE_UNUSED = 0,
  NXRT_DRIFT_VALUE_LIVE = 1,
  NXRT_DRIFT_VALUE_PACKED_PROJECTION = 2,
};

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_typed_region_v6(
    const NxrtDriftRegionInput *inputs, size_t input_count,
    const float *const *constant_data, const NxrtDriftRegionNode *nodes,
    size_t node_count, const uint8_t *value_plan, const uint32_t *outputs,
    size_t output_count,
    NxrtDriftLowerRegionBinary lower_binary, char *error, size_t error_size);

// The v6 region symbol above identifies the backend ABI for both compile entry
// points. The Rust callback verifies the output shape and lowers broadcasting.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_broadcast(uint32_t op, const int32_t left[4],
                            const int32_t right[4], const int32_t output[4],
                            NxrtDriftLowerRegionBinary lower_binary, char *error,
                            size_t error_size);

typedef struct NxrtDriftBuilderOutput {
  uint32_t id;
  int32_t shape[4];
} NxrtDriftBuilderOutput;

typedef struct NxrtDriftShaderInput {
  uint32_t id;
  // A NUL-terminated shader identifier borrowed during the call.
  const char *name;
} NxrtDriftShaderInput;

// Direct Drift unary primitives. Callers choose portable shaders separately
// when an operator needs stronger numeric semantics than the built-in primitive.
enum NxrtDriftUnaryPrimitive {
  NXRT_DRIFT_UNARY_COS = 0,
  NXRT_DRIFT_UNARY_SIN = 1,
  NXRT_DRIFT_UNARY_NEG = 2,
  NXRT_DRIFT_UNARY_SIGMOID = 3,
  NXRT_DRIFT_UNARY_SQRT = 4,
  NXRT_DRIFT_UNARY_ABS = 5,
  NXRT_DRIFT_UNARY_EXP = 6,
  NXRT_DRIFT_UNARY_LOG = 7,
  NXRT_DRIFT_UNARY_TANH = 8,
  NXRT_DRIFT_UNARY_CEIL = 9,
  NXRT_DRIFT_UNARY_FLOOR = 10,
  NXRT_DRIFT_UNARY_HARD_SWISH = 11,
  NXRT_DRIFT_UNARY_SIGN = 12,
  NXRT_DRIFT_UNARY_MISH = 13,
  NXRT_DRIFT_UNARY_GELU = 14,
  NXRT_DRIFT_UNARY_GELU_TANH = 15,
};

// Fill the temporary dense FP32 OHWI weight storage synchronously. Return zero
// on success. The callback must not retain the storage or unwind.
typedef int32_t (*NxrtDriftFillWeights)(void *context, float *ohwi,
                                        size_t weight_count);

// The builder is an owned, single-threaded handle. Release it exactly once,
// including after a failed call or successful finalize. Values belong to one
// builder. UINT32_MAX signals an error and invalidates further builder calls
// except release. Shapes and axes are in BHWC order.
typedef struct NxrtDriftBuilderApiV4 {
  void *(*create)(char *error, size_t error_size);
  void (*release)(void *builder);
  uint32_t (*input)(void *builder, const int32_t shape[4], char *, size_t);
  // Copies the dense FP32 data during the call.
  uint32_t (*constant)(void *builder, const int32_t shape[4], const float *data,
                       char *, size_t);
  uint32_t (*tile)(void *builder, uint32_t value, const int32_t shape[4],
                   char *, size_t);
  uint32_t (*reshape)(void *builder, uint32_t value, const int32_t shape[4],
                      char *, size_t);
  uint32_t (*transpose)(void *builder, uint32_t value, const int32_t perm[4],
                        char *, size_t);
  uint32_t (*elementwise)(void *builder, uint32_t primitive, uint32_t left,
                          uint32_t right, char *, size_t);
  // Copies the shader byte span. The shader binds FP32 tensors left, right,
  // and output, with output having the same shape as left.
  uint32_t (*add_gpu_operation)(void *builder, uint32_t left, uint32_t right,
                                 const char *code, size_t code_len, char *,
                                 size_t);
  // Transfers the compiled graph to the caller. Release the graph separately
  // with nxrt_drift_release. Output shapes must match the caller's buffers.
  // Output order and duplicate bindings are preserved.
  NxrtDriftGraph *(*finalize)(void *builder, const NxrtDriftBuilderOutput *outputs,
                              size_t output_count, char *, size_t);
  uint32_t (*concat)(void *builder, uint32_t left, uint32_t right,
                      uint32_t axis, char *, size_t);
  uint32_t (*softmax)(void *builder, uint32_t value, char *, size_t);
  uint32_t (*reduce_mean)(void *builder, uint32_t value, uint32_t axis,
                           char *, size_t);
  uint32_t (*rms_normalization)(void *builder, uint32_t value, float epsilon,
                                 char *, size_t);
  uint32_t (*input_i32)(void *builder, const int32_t shape[4], char *, size_t);
  // A pair of INT32 words stores the low and high bits of each INT64 operand.
  uint32_t (*cast_i64_words_to_f32)(void *builder, uint32_t value, char *, size_t);
  uint32_t (*batched_matmul)(void *builder, uint32_t left, uint32_t right,
                             char *, size_t);
  uint32_t (*fully_connected)(void *builder, uint32_t input,
                               uint32_t output_channels, void *weights_context,
                               NxrtDriftFillWeights fill, char *, size_t);
  // Like add_gpu_operation with an independently declared FP32 output shape.
  uint32_t (*add_shaped_gpu_operation)(void *builder, uint32_t left,
                                       uint32_t right, const int32_t output[4],
                                       const char *code, size_t code_len,
                                       char *, size_t);
  // Copies the shader and source names. Sources retain their tensor types.
  // The FP32 destination is named output.
  uint32_t (*add_shader)(void *builder, const NxrtDriftShaderInput *inputs,
                         size_t input_count, const int32_t output[4],
                         const char *code, size_t code_len, char *, size_t);
  uint32_t (*unary)(void *builder, uint32_t primitive, uint32_t value,
                     char *, size_t);
  // Starts, ends and steps use Drift's native slice coordinates.
  uint32_t (*strided_slice)(void *builder, uint32_t input,
                             const int32_t starts[4], const int32_t ends[4],
                             const int32_t steps[4], const int32_t output[4],
                             char *, size_t);
  uint32_t (*padding)(void *builder, uint32_t input, const int32_t before[4],
                        const int32_t after[4], uint32_t reflect, float constant,
                        char *, size_t);
} NxrtDriftBuilderApiV4;

// The function table remains valid while the backend library is loaded.
NXRT_DRIFT_EXPORT const NxrtDriftBuilderApiV4 *nxrt_drift_builder_api_v4(void);

// Optional 32-wide subgroup shader primitive with an explicit global grid.
typedef uint32_t (*NxrtDriftAddSubgroupShader)(
    void *builder, const NxrtDriftShaderInput *inputs, size_t input_count,
    const int32_t output[4], const int32_t grid[3], const char *code,
    size_t code_len, char *error, size_t error_size);
NXRT_DRIFT_EXPORT NxrtDriftAddSubgroupShader nxrt_drift_builder_subgroup_shader_v1(void);

typedef struct NxrtDriftShaderOutput {
  const char *name;
  int32_t shape[4];
} NxrtDriftShaderOutput;

typedef uint32_t (*NxrtDriftAddMultiOutputShader)(
    void *builder, const NxrtDriftShaderInput *inputs, size_t input_count,
    const NxrtDriftShaderOutput *outputs, size_t output_count,
    const int32_t grid[3], const char *code, size_t code_len,
    char *error, size_t error_size);
NXRT_DRIFT_EXPORT NxrtDriftAddMultiOutputShader nxrt_drift_builder_multi_output_shader_v1(void);

// Convert flat packed FP16 (format 1) or BF16 (format 2) words to and from
// FP32. The direction is 0 for pack or 1 for unpack.
NXRT_DRIFT_EXPORT uint32_t nxrt_drift_builder_cast_float16_words_v1(
    void *builder, uint32_t input, int32_t elements, uint32_t format,
    uint32_t unpack, char *error, size_t error_size);

enum NxrtDriftLayoutOp {
  NXRT_DRIFT_TRANSPOSE = 0,
  NXRT_DRIFT_SOFTMAX_LAST = 1,
  NXRT_DRIFT_MEAN_LAST = 2,
  NXRT_DRIFT_REDUCE_SUM = 3,
  NXRT_DRIFT_REDUCE_PRODUCT = 4,
  NXRT_DRIFT_REDUCE_MAX = 5,
  NXRT_DRIFT_REDUCE_MIN = 6,
  NXRT_DRIFT_REDUCE_MEAN = 7,
  NXRT_DRIFT_REDUCE_L1 = 8,
  NXRT_DRIFT_REDUCE_L2 = 9,
  NXRT_DRIFT_REDUCE_SUM_SQUARE = 10,
  NXRT_DRIFT_REDUCE_LOG_SUM = 11,
  NXRT_DRIFT_REDUCE_LOG_SUM_EXP = 12,
  NXRT_DRIFT_CUMSUM = 13,
  NXRT_DRIFT_TILE = 14,
  NXRT_DRIFT_LOG_SOFTMAX = 16,
  NXRT_DRIFT_HARDMAX = 17,
  NXRT_DRIFT_ARG_REDUCTION = 18,
  NXRT_DRIFT_CUMPROD = 19,
  NXRT_DRIFT_TOP_K = 20,
  NXRT_DRIFT_LP_NORMALIZATION = 21,
  NXRT_DRIFT_LRN_HEIGHT = 22,
  NXRT_DRIFT_LRN_WIDTH = 23,
  NXRT_DRIFT_LRN_CHANNELS = 24,
  NXRT_DRIFT_DYNAMIC_QUANTIZE = 25,
  NXRT_DRIFT_MEAN_VARIANCE_NORMALIZATION = 26,
  NXRT_DRIFT_SHRINK = 27,
};

// TopK parameters are axis, K, largest and storage:
// 0 = FP32, 1 = FP16, 2 = BF16, 3 = INT32, 4 = UINT32, 5 = INT64,
// 6 = UINT64, 7 = INT16, 8 = UINT16, 9 = INT8, 10 = UINT8, 11 = FP64.
// Narrow values pack into INT32 ports; 64-bit values use low/high words.
// Indices on the wire are INT32 and widen to INT64.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_layout(uint32_t op, const int32_t input[4],
                         const int32_t permutation[4], char *error,
                         size_t error_size);

// Gather from a row-major FP32 matrix along the row axis. Indices use
// contiguous int32 storage and must already be normalized into [0, rows).
// When immutable_data is supplied, the compiled graph owns the table and
// takes only the indices as a runtime input.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_gather_rows(int32_t rows, int32_t columns, int32_t count,
                              const float *immutable_data, char *error,
                              size_t error_size);

// GatherElements indices are normalized INT32 values in the given BHWC shape.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_gather_elements(int32_t axis, int32_t words, const int32_t *data,
                                  const int32_t *indices, char *error,
                                  size_t error_size);

// Comparisons take two FP32 inputs. Logical operators take INT32 predicate
// lanes. Both write INT32 lanes. Where takes one predicate and two FP32 inputs.
// Integer operations and FP32 remainders take and write raw INT32 words. Select bits 8 and 9
// mark 64-bit pairs and signed arithmetic, and bits 10-11 encode log2(byte width)
// for shifts and remainders. All shapes are positive BHWC in wire words.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_select(uint32_t select, const int32_t *shapes,
                         const int32_t *output, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_reverse_sequence(int32_t batch, int32_t time, int32_t words,
                                    uint32_t batch_first, char *error,
                                    size_t error_size);

// Integer codes and optional zero points use signed INT32 wire lanes.
// lower < upper selects quantization and specifies its saturation bounds.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_affine_quantization(const int32_t input[4], const int32_t scale[4],
                             int32_t axis, int32_t block, int32_t zero,
                                      int32_t lower, int32_t upper,
                             char *error, size_t error_size);

// MatMulInteger takes widened INT32 codes and zero points and emits INT32 accumulators.
// The batch map pairs left and right batch indices for each output batch.
// Nonzero output bounds select QLinearMatMul with three scales and an output zero point.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_matmul_integer(const int32_t dimensions[8],
                                 const int32_t *batch_map, int32_t lower, int32_t upper,
                                 char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_quantized_conv(const int32_t dimensions[9], const int32_t *axes,
                                 size_t bias, int32_t lower, int32_t upper,
                                 char *error, size_t error_size);

// Geometry is table rows, subrows per index, index count, logical width,
// scale groups, block size, bit width, words per row, and optional zero words.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_resident_gather_block_quantized(
    const int32_t geometry[9], const int32_t *immutable_data,
    const float *immutable_scales, const int32_t *immutable_zeros,
    char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_dequantize_packed(const int32_t *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_grouped_matmul(const int32_t geometry[8], char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_packing(const int32_t *geometry, char *error, size_t error_size);

// QMoE routes tokens and projects selected symmetric packed integer experts.
// Non-null entries bake FC1 packed weights, FC1 scales, FC2 packed weights, and
// FC2 scales into the graph, in that order. Null entries remain runtime ports.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_qmoe(const int32_t *dims, const float *activation,
                       const void *const immutable_banks[4], char *error, size_t error_size);

// Block FP8 MatMul accepts packed 16-bit activations, raw E4M3FN weight words,
// FP32 block scales, optional FP32 activation scale and optional packed bias.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_block_fp8_matmul(const int32_t geometry[5], char *error,
                                   size_t error_size);

// MatMulNBits consumes packed little-endian words, FP32 scales, and optional
// packed zero points, INT32 group indices and FP32 bias in that order.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_matmul_nbits(const int32_t geometry[6], char *error,
                               size_t error_size);

// RotaryEmbedding receives FP32 activation and caches, followed by optional
// INT32 position indices already validated against the cache length.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_rotary(const int32_t geometry[8], char *error,
                          size_t error_size);

// Multimodal rotary binds FP32 activation and caches followed by three
// stream-major planes of validated cache indices.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_mrotary(const int32_t geometry[12], char *error, size_t error_size);

// The extra entry gives the packed storage (1: FP16, 2: BF16).
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_mrotary_packed(const int32_t geometry[13], char *error, size_t error_size);

// FP32 attention wires bind Q, K, V, an optional additive mask, and optional
// nonempty past K/V or a vector of INT32 valid lengths for external caches.
// Cache outputs, when requested, use B,H,S,D layout.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_attention(const int32_t geometry[16], const int32_t mask_shape[4],
                            char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_multi_head_attention(const int32_t geometry[16], const int32_t mask_shape[4],
                                       char *error, size_t error_size);

// One score matrix per active sequence; optional bias uses padded only as
// its source shape. Inputs and output remain in packed token order.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_packed_attention(const int32_t geometry[9], const int32_t *segments,
                                   const int32_t mask_shape[4], char *error, size_t error_size);

// Computes context and complete replacement cache images in private storage.
// The caller publishes the cache images only after successful GPU completion.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_paged_attention_stage(const int32_t geometry[19],
                                        const int32_t *sequence_lengths,
                                        const int32_t *prior_lengths,
                                        char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_expand(const int32_t *input, const int32_t *output,
                         char *error, size_t error_size);

// Positive BHWC input and output sizes with resolved first indices and strides.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_slice(const int32_t *input, const int32_t *starts,
                        const int32_t *strides, const int32_t *counts,
                        char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_i64_to_f32(int32_t elements, char *error,
                             size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_numeric_cast(int32_t elements, int32_t from, int32_t to,
                                char *error, size_t error_size);

// Compile concatenation of positive-size FP32 BHWC inputs.
// Shape-preserving preprocessing over a flattened feature matrix. Storage is
// FP32, INT32, or little-endian INT64; only Binarizer preserves integer output.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_ml_preprocess(const int32_t geometry[9], const float *offset,
                               const float *scale, const int32_t *imputation,
                               char *error, size_t error_size);

// Dictionary rows contain key-low, key-high, value-low, value-high raw words.
// Sorted keys precede the final row carrying the default value.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_label_encoder(int32_t elements, int32_t key_words,
                                int32_t value_words, int32_t table_rows,
                                int32_t canonical_float, const int32_t *table,
                                char *error, size_t error_size);

// Numeric OneHotEncoder uses the same sorted dictionary representation, with
// the category column in value-low and a final unknown row carrying -1.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_one_hot_encoder(int32_t elements, int32_t storage,
                                  int32_t categories, int32_t table_rows,
                                  const int32_t *table, char *error,
                                  size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_linear_regressor(int32_t rows, int32_t features, int32_t targets,
                                    int32_t storage, int32_t transform,
                                    const float *coefficients, const float *intercepts,
                                    char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_linear_classifier(int32_t rows, int32_t features, int32_t targets,
                                     int32_t storage, int32_t transform,
                                     const float *coefficients, const float *intercepts,
                                     const int64_t *labels, char *error, size_t error_size);

// Geometry order: rows, features, supports, storage, transform, kernel, one_class.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_svm_regressor(const int32_t geometry[7], const float *coefficients,
                                 const float *vectors, const float *parameters,
                                 float rho, char *error, size_t error_size);

// Geometry: rows, features, classes, supports, storage, transform, kernel.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_svm_classifier(
    const int32_t geometry[7], const float *coefficients, const float *vectors,
    const float *rho, const int32_t *counts, const int64_t *labels,
    const float *parameters, const float *probability, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_feature_vectorizer(int32_t rows, int32_t storage, const int32_t *widths,
                                     const int32_t *capacities, size_t count,
                                     char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_concat(const int32_t *shapes, size_t input_count,
                          int32_t axis, char *error, size_t error_size);

// Trilu preserves fixed-width element bits. The second input is an INT32
// scalar diagonal normalized to [-rows, columns] before submission.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_trilu_v2(int32_t matrices, int32_t rows, int32_t columns,
                            uint32_t element_bytes, uint32_t upper, char *error,
                            size_t error_size);

// Compile a bit-preserving GPU copy of contiguous 32-bit words.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_copy_words(int32_t words, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_dropout(int32_t words, int32_t mask_elements,
                           char *error, size_t error_size);

// Input pointers address full dense tensors in the compiled input types.
// Outputs use the compiled dense output types.
// Input and output arrays have the counts supplied to compile.
// A single compiled graph can be reused. Runs on that graph are serialized.
// Permute flat 1-, 2-, 4-, or 8-byte elements through raw INT32 word buffers.
// Describe output extents and input strides in output axis order, omitting
// singleton axes. The final port word may contain zero padding.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_word_permutation(const int32_t *extents, const int32_t *steps,
                                   size_t rank, int32_t elements, int32_t element_bytes,
                                   char *error, size_t error_size);

// Range mode: 0 = FP32, 1 = INT32, 2 = INT64.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_range(int32_t count, int32_t mode, char *error,
                         size_t error_size);


NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_fourier(const int32_t geometry[8], const int32_t framing[3],
                           int32_t inverse,
                       int32_t real_inverse, const float *twiddles,
                       const float *chirp, const float *spectrum,
                       char *error, size_t error_size);

typedef struct NxrtDriftRecurrentActivation {
  int32_t kind;
  float alpha, beta;
} NxrtDriftRecurrentActivation;

typedef struct NxrtDriftRecurrent {
  int32_t cell, time, batch, input, hidden, directions;
  int32_t batch_first, reverse_first, linear_before_reset, input_forget;
  float clip;
  uint32_t inputs, outputs;
  NxrtDriftRecurrentActivation activations[2][3];
} NxrtDriftRecurrent;

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_recurrent(const NxrtDriftRecurrent *plan, char *error,
                            size_t error_size);

// Maps a dense target to the source using element strides, including stride
// zero for broadcast and combined strides for repeated labels.
typedef struct NxrtDriftEinsumMap {
  const int32_t *dimensions;
  const int32_t *strides;
  size_t rank;
} NxrtDriftEinsumMap;

typedef struct NxrtDriftEinsumGemm {
  int32_t batch, rows, inner, columns;
  NxrtDriftEinsumMap left, right, output;
} NxrtDriftEinsumGemm;

typedef struct NxrtDriftEinsum {
  const int32_t *elements;
  size_t operand_count;
  const int32_t *dimensions;
  size_t rank;
  size_t output_rank;
  const int32_t *strides;
  int32_t output_elements;
  int32_t reduction_elements;
  const NxrtDriftEinsumGemm *gemm;
} NxrtDriftEinsum;

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_einsum(const NxrtDriftEinsum *plan, char *error,
                         size_t error_size);

typedef struct NxrtDriftFusedMatMul {
  int32_t input_elements[2];
  int32_t output_elements;
  int32_t batch;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  int32_t storage;
  float alpha;
  NxrtDriftEinsumMap left;
  NxrtDriftEinsumMap right;
} NxrtDriftFusedMatMul;

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_fused_matmul(const NxrtDriftFusedMatMul *plan, char *error,
                              size_t error_size);

// Stable unary storage: 0 = FP32, 1 = packed FP16, 2 = packed BF16.
typedef struct NxrtDriftNormalization {
  int32_t input[4];
  int32_t scale[4];
  int32_t bias[4];
  int32_t rows;
  int32_t columns;
  int32_t storage;
  int32_t flags;
  uint32_t epsilon_bits;
  int32_t stash;
  int32_t scale_storage;
  int32_t stat_storage;
} NxrtDriftNormalization;

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_simplified_rms_normalization(
    const NxrtDriftNormalization *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_rms_normalization(
    const NxrtDriftNormalization *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_layer_normalization(
    const NxrtDriftNormalization *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_instance_normalization(
    const NxrtDriftNormalization *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_group_normalization(
    const NxrtDriftNormalization *geometry, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_lp_normalization(
    int32_t count, int32_t length, int32_t inner, int32_t storage, int32_t power,
    char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_softmax(
    int32_t count, int32_t length, int32_t inner, int32_t storage, int32_t logarithmic,
    char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_log_cum_sum_exp(int32_t count, int32_t length, int32_t inner,
                                  int32_t storage, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_stable_unary(int32_t count, uint32_t op, int32_t storage,
                               char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_block_fp4_matmul(const int32_t geometry[5], char *error,
                                   size_t error_size);

// AttentionVJP geometry[8] uses bit 0 for causality and bit 1 for verified
// exporter dV arithmetic.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_attention_vjp(const int32_t geometry[16], char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_sum_to_shape(const int32_t geometry[3], const int32_t *stages,
                               size_t stage_count, char *error, size_t error_size);

// Packed row-major matrices, or one zero INT32 word for order zero.
// Det storage: 0 = FP32, 1 = two FP16 values packed into each INT32 word.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_cdist(const int32_t geometry[4], char *error, size_t error_size);
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_inverse(const int32_t geometry[4], char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_determinant(int32_t batch, int32_t order, int32_t storage,
                              char *error, size_t error_size);

// Input: four INT32 words containing low/high halves of key and counter.
// Mode 0 writes uniform samples; mode 1 writes normal samples.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_random(int32_t count, int32_t mode, float offset,
                         float endpoint, char *error, size_t error_size);
// Loss geometry is [batch, classes, flattened spatial length]. Reduction is
// 0 = none, 1 = sum, 2 = mean. Flags enable weights, log-softmax, and log_prob.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_loss(const int32_t geometry[3], int32_t reduction,
                       uint32_t flags, char *error, size_t error_size);

// Mode 0 draws FP32 Bernoulli values; mode 1 draws multinomial class indices
// as one INT32 word or two little-endian words for each INT64 result.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_sampler(int32_t mode, int32_t rows, int32_t classes,
                          int32_t samples, int32_t result_words,
                          char *error, size_t error_size);

// geometry: batch, row size, output width, token words (1 or 2), maximum
// stride, groups, grams, and pool words. Each group and gram uses four words.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_tfidf(const int32_t geometry[8], int32_t mode,
                        const int32_t *groups, const int32_t *grams,
                        const int32_t *pool, char *error, size_t error_size);

typedef struct NxrtDriftDeformConv {
  int32_t batch, input_channels, output_channels, groups, offset_groups;
  int32_t input[2], output[2], kernel[2], strides[2], dilations[2], pads[2];
  int32_t has_bias, has_mask, storage;
} NxrtDriftDeformConv;

// Flat row-major ONNX ports: X, W, offsets, then any present B and mask.
// Storage 0 is FP32. Storage 1 (FP16) and 2 (BF16) pack pairs into INT32
// words. Empty inputs bind a single dummy word in place of their data.
// B, C, L, kernel width, history, dilation, bias/past/present flags,
// storage (F32/F16/BF16), and activation (none/fused/round-before-SiLU).
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_varlen_conv(const int32_t *geometry, float scale, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_gated_delta(const int32_t *geometry, float scale, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_causal_conv(const int32_t geometry[11], char *error,
                              size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_deform_convolution(const NxrtDriftDeformConv *descriptor,
                                     char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_nms(int32_t count, int32_t rows, char *error,
                       size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_nonzero(int32_t rank, int32_t count, char *error,
                           size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_word_gather(const int32_t shape[3], int32_t selected_rows,
                               int32_t bytes_per_element, char *error,
                               size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_roi_pool(const int32_t shape[5], int32_t output_height,
                             int32_t output_width, int32_t pool_kind,
                             int32_t output_elements, char *error, size_t error_size);

// Resize flags use bit 0 for nearest sampling, bits 1–2 for FP32/FP16/BF16
// storage (0/1/2), and bits 16–31 for the packed nearest extrapolation value.
NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_resize(int32_t inputs, int32_t outputs, int32_t words,
                         int32_t rank, int32_t flags, float extrapolation,
                         char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_grid_sample(const int32_t shape[5], int32_t points,
                              int32_t rank, int32_t mode, int32_t padding,
                              int32_t align_corners, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_col2im(int32_t inputs, int32_t outputs, int32_t rank,
                         char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_affine_grid(int32_t batch, int32_t rank, int32_t depth,
                              int32_t height, int32_t width, int32_t align_corners,
                              char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_mel_weight_matrix(int32_t rows, int32_t bins, char *error,
                                     size_t error_size);

NxrtDriftGraph *
nxrt_drift_compile_window(int32_t count, int32_t kind, char *error,
                          size_t error_size);

NxrtDriftGraph *
nxrt_drift_compile_one_hot(const int32_t geometry[4], char *error,
                          size_t error_size);

NxrtDriftGraph *
nxrt_drift_compile_eye_like(const int32_t geometry[4], uint32_t one_low,
                            uint32_t one_high, char *error, size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_indexed_copy(const int32_t geometry[4], char *error,
                           size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *
nxrt_drift_compile_scatter_elements(int32_t count, int32_t updates,
                                   int32_t reduction, char *error,
                                   size_t error_size);

NXRT_DRIFT_EXPORT NxrtDriftGraph *nxrt_drift_compile_elementary_contrib(
    const int32_t config[5], const int32_t *sizes, size_t arity,
    char *error, size_t error_size);

NXRT_DRIFT_EXPORT int nxrt_drift_run(NxrtDriftGraph *graph,
                                     const void *const *inputs,
                                     void *const *outputs, char *error,
                                     size_t error_size);
// One immutable input may borrow a live mapped extent for this synchronous run.
// The port's input pointer and byte range must lie inside that extent.
typedef struct NxrtDriftInputMapping {
  size_t input_index;
  const void *base;
  size_t bytes;
} NxrtDriftInputMapping;
NXRT_DRIFT_EXPORT int nxrt_drift_run_mapped(
    NxrtDriftGraph *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, char *error, size_t error_size);
// Invoked once under the graph's run lock. Fill the complete input span and
// return zero on success. The callback must not retain the span or reenter the graph.
typedef int (*NxrtDriftFillInput)(void *context, void *data, size_t bytes);
// The input slot is supplied by the callback. Returns 2 if direct filling is
// unsupported for the slot, without calling fill or executing the graph.
NXRT_DRIFT_EXPORT int nxrt_drift_run_filled(
    NxrtDriftGraph *graph, const void *const *inputs, void *const *outputs,
    size_t input_index, NxrtDriftFillInput fill, void *context, char *error,
    size_t error_size);
NXRT_DRIFT_EXPORT void nxrt_drift_release(NxrtDriftGraph *graph);

#ifdef __cplusplus
}
#endif
#undef NXRT_DRIFT_EXPORT
#endif

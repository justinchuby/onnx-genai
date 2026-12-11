// SPDX-License-Identifier: MIT
#ifndef NXRT_DRIFT_FFI_H_
#define NXRT_DRIFT_FFI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One table per ABI version. Handles and values are local to the table that
// created them. The table stays valid while its shared library is loaded.
// Every table entry is non-null. An unavailable capability returns UNSUPPORTED.
// On failure, output handles and values are unspecified and ownership stays
// with the callee. Release functions accept null.
typedef struct NxrtDriftDevice NxrtDriftDevice;
typedef struct NxrtDriftBuffer NxrtDriftBuffer;
typedef struct NxrtDriftBuilder NxrtDriftBuilder;
typedef struct NxrtDriftExecutable NxrtDriftExecutable;

typedef uint32_t NxrtDriftValue;
typedef int32_t NxrtDriftStatus;
enum {
  NXRT_DRIFT_FFI_OK = 0,
  NXRT_DRIFT_FFI_INVALID_ARGUMENT = 1,
  NXRT_DRIFT_FFI_UNSUPPORTED = 2,
  NXRT_DRIFT_FFI_OUT_OF_MEMORY = 3,
  NXRT_DRIFT_FFI_DEVICE_ERROR = 4,
};

// Optional caller-owned storage. A failure writes a NUL-terminated diagnostic
// when capacity is nonzero. Successful calls leave the diagnostic unspecified.
typedef struct NxrtDriftError {
  char *data;
  size_t capacity;
} NxrtDriftError;

typedef uint32_t NxrtDriftScalar;
enum {
  NXRT_DRIFT_FFI_F32 = 0,
  NXRT_DRIFT_FFI_I32 = 1,
  NXRT_DRIFT_FFI_F16 = 2,
};

typedef struct NxrtDriftTensorDesc {
  int32_t bhwc[4];
  NxrtDriftScalar scalar;
} NxrtDriftTensorDesc;

typedef uint64_t NxrtDriftCapabilities;
enum {
  NXRT_DRIFT_FFI_HOST_VISIBLE = 1u << 0,
  NXRT_DRIFT_FFI_IMPORT_HOST = 1u << 1,
  NXRT_DRIFT_FFI_ORDERED_BATCH = 1u << 2,
  NXRT_DRIFT_FFI_TYPED_F16 = 1u << 3,
  // The entire device and all its children can move together between threads.
  // Calls still require exclusive, synchronous access.
  NXRT_DRIFT_FFI_THREAD_TRANSFER = 1u << 4,
  NXRT_DRIFT_FFI_SUBGROUP_32 = 1u << 5,
  NXRT_DRIFT_FFI_SIMDGROUP_MATRIX = 1u << 6,
};

// A zero limit means the backend did not report it.
typedef struct NxrtDriftDeviceInfo {
  NxrtDriftCapabilities capabilities;
  uint32_t subgroup_width;
  uint32_t max_threads_per_group;
  uint32_t max_group_size[3];
  uint32_t max_buffer_arguments;
  uint32_t max_workgroup_bytes;
} NxrtDriftDeviceInfo;

// The same representation binds resident, host-visible, and imported buffers.
// A bound span must cover the exact dense byte extent of its graph port.
typedef struct NxrtDriftBufferSpan {
  NxrtDriftBuffer *buffer;
  size_t offset;
  size_t bytes;
} NxrtDriftBufferSpan;

typedef struct NxrtDriftShaderInputV1 {
  const char *name;
  NxrtDriftValue value;
} NxrtDriftShaderInputV1;

typedef struct NxrtDriftShaderOutputV1 {
  const char *name;
  NxrtDriftTensorDesc tensor;
} NxrtDriftShaderOutputV1;

typedef struct NxrtDriftShaderV1 {
  const char *source;
  size_t source_bytes;
  const NxrtDriftShaderInputV1 *inputs;
  size_t input_count;
  const NxrtDriftShaderOutputV1 *outputs;
  size_t output_count;
  // All zeros derive the grid from the first output. All nonzero specifies it.
  uint32_t grid[3];
  // All zeros delegate workgroup selection to Drift.
  uint32_t group[3];
} NxrtDriftShaderV1;

typedef struct NxrtDriftDispatch {
  NxrtDriftExecutable *executable;
  const NxrtDriftBufferSpan *inputs;
  size_t input_count;
  const NxrtDriftBufferSpan *outputs;
  size_t output_count;
} NxrtDriftDispatch;

typedef uint32_t NxrtDriftUnary;
enum {
  NXRT_DRIFT_FFI_COS, NXRT_DRIFT_FFI_SIN, NXRT_DRIFT_FFI_NEG, NXRT_DRIFT_FFI_SIGMOID,
  NXRT_DRIFT_FFI_SQRT, NXRT_DRIFT_FFI_ABS, NXRT_DRIFT_FFI_EXP, NXRT_DRIFT_FFI_LOG,
  NXRT_DRIFT_FFI_TANH, NXRT_DRIFT_FFI_CEIL, NXRT_DRIFT_FFI_FLOOR, NXRT_DRIFT_FFI_HARD_SWISH,
  NXRT_DRIFT_FFI_SIGN, NXRT_DRIFT_FFI_MISH, NXRT_DRIFT_FFI_GELU, NXRT_DRIFT_FFI_GELU_TANH,
  NXRT_DRIFT_FFI_SQUARE,
};

typedef uint32_t NxrtDriftBinary;
enum {
  NXRT_DRIFT_FFI_ADD, NXRT_DRIFT_FFI_SUB, NXRT_DRIFT_FFI_MUL, NXRT_DRIFT_FFI_DIV,
  NXRT_DRIFT_FFI_MIN, NXRT_DRIFT_FFI_MAX, NXRT_DRIFT_FFI_POW,
};

typedef uint32_t NxrtDriftReduction;
enum {
  NXRT_DRIFT_FFI_REDUCE_SUM_V1, NXRT_DRIFT_FFI_REDUCE_PRODUCT_V1,
  NXRT_DRIFT_FFI_REDUCE_MAX_V1, NXRT_DRIFT_FFI_REDUCE_MIN_V1, NXRT_DRIFT_FFI_REDUCE_MEAN_V1,
};

// A device and its children stay on the caller thread unless THREAD_TRANSFER
// is advertised. A builder owns its graph
// until compilation. A failed
// mutation poisons the builder. Release each successfully created handle once.
// Child handles retain their device. No function retains caller-owned arrays,
// names, or shader text after returning. Execution is synchronous at this ABI.
typedef int32_t (*NxrtDriftFillWeightsV1)(void *context, float *ohwi,
                                          size_t elements);

typedef struct NxrtDriftSharedTensor NxrtDriftSharedTensor;

// One immutable input may borrow a live mapped extent for this synchronous run.
// The port's input pointer and byte range must lie inside that extent.
typedef struct NxrtDriftInputMapping {
  size_t input_index;
  const void *base;
  size_t bytes;
} NxrtDriftInputMapping;
// Invoked once under the graph's run lock. Fill the complete input span and
// return zero on success. The callback must not retain the span or reenter the graph.
typedef int (*NxrtDriftFillInput)(void *context, void *data, size_t bytes);

// Host runs are synchronous. Each pointer array must contain the compiled
// number of ports, and each pointer must cover its full compiled port extent.
// Filled runs return UNSUPPORTED without invoking the callback if the backend
// cannot lend a writable input span.
typedef int (*NxrtDriftRunHost)(NxrtDriftExecutable *graph,
                                     const void *const *inputs,
                                     void *const *outputs, char *error,
                                     size_t error_size);
typedef int (*NxrtDriftRunHostMapped)(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    const NxrtDriftInputMapping *mapping, char *error, size_t error_size);
typedef int (*NxrtDriftRunHostFilled)(
    NxrtDriftExecutable *graph, const void *const *inputs, void *const *outputs,
    size_t input_index, NxrtDriftFillInput fill, void *context, char *error,
    size_t error_size);

typedef struct NxrtDriftApiV5 {
  const char *(*backend_name)(void);
  NxrtDriftStatus (*open_device)(uint32_t ordinal, NxrtDriftDevice **out, NxrtDriftError);
  void (*release_device)(NxrtDriftDevice *);
  NxrtDriftStatus (*device_info)(const NxrtDriftDevice *, NxrtDriftDeviceInfo *out, NxrtDriftError);

  NxrtDriftStatus (*allocate_buffer)(NxrtDriftDevice *, size_t bytes, uint32_t host_visible,
                                    NxrtDriftBuffer **out, NxrtDriftError);
  // The caller keeps immutable storage alive until buffer release.
  NxrtDriftStatus (*import_host_buffer)(NxrtDriftDevice *, const void *data, size_t bytes,
                                       NxrtDriftBuffer **out, NxrtDriftError);
  void (*release_buffer)(NxrtDriftBuffer *);
  // An owned host-visible buffer yields its full initialized byte extent.
  // The address stays valid until release. Host and device access must not overlap.
  NxrtDriftStatus (*buffer_host_address)(NxrtDriftBuffer *, void **out, NxrtDriftError);
  NxrtDriftStatus (*write_buffer)(NxrtDriftBufferSpan, const void *src, NxrtDriftError);
  NxrtDriftStatus (*read_buffer)(NxrtDriftBufferSpan, void *dst, NxrtDriftError);

  NxrtDriftStatus (*create_builder)(NxrtDriftDevice *, NxrtDriftBuilder **out, NxrtDriftError);
  void (*release_builder)(NxrtDriftBuilder *);
  NxrtDriftStatus (*input)(NxrtDriftBuilder *, const NxrtDriftTensorDesc *,
                           NxrtDriftValue *out, NxrtDriftError);
  // Constant data is copied during the call.
  NxrtDriftStatus (*constant)(NxrtDriftBuilder *, const NxrtDriftTensorDesc *,
                              const void *data, size_t bytes, NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*reshape)(NxrtDriftBuilder *, NxrtDriftValue, const int32_t bhwc[4],
                             NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*transpose)(NxrtDriftBuilder *, NxrtDriftValue, const uint32_t axes[4],
                               NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*tile)(NxrtDriftBuilder *, NxrtDriftValue, const int32_t bhwc[4],
                          NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*concat)(NxrtDriftBuilder *, const NxrtDriftValue *, size_t count,
                            uint32_t axis, NxrtDriftValue *out, NxrtDriftError);
  // Normalized, nonempty half-open ranges. Reverse ranges may end at -1.
  // For a reversed partial channel vector, transpose channels to a spatial axis.
  NxrtDriftStatus (*slice)(NxrtDriftBuilder *, NxrtDriftValue, const int32_t starts[4],
                           const int32_t ends[4], const int32_t steps[4],
                           NxrtDriftValue *out, NxrtDriftError);
  // Nonnegative extents. Mode 0 is zero padding and mode 1 is reflection.
  NxrtDriftStatus (*pad)(NxrtDriftBuilder *, NxrtDriftValue, const int32_t before[4],
                          const int32_t after[4], uint32_t reflect,
                          NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*unary)(NxrtDriftBuilder *, NxrtDriftUnary, NxrtDriftValue,
                           NxrtDriftValue *out, NxrtDriftError);
  // The right operand broadcasts to the left; input and output storage match.
  NxrtDriftStatus (*binary)(NxrtDriftBuilder *, NxrtDriftBinary, NxrtDriftValue left,
                            NxrtDriftValue right, NxrtDriftValue *out, NxrtDriftError);
  // Bit n selects BHWC axis n. Reduced axes retain extent one.
  NxrtDriftStatus (*reduce)(NxrtDriftBuilder *, NxrtDriftReduction, NxrtDriftValue,
                            uint32_t axes, NxrtDriftValue *out, NxrtDriftError);
  // Softmax reduces the channels axis.
  NxrtDriftStatus (*softmax)(NxrtDriftBuilder *, NxrtDriftValue, NxrtDriftValue *out,
                             NxrtDriftError);
  // [1,batch,rows,K] × [1,batch-or-one,K,cols] -> [1,batch,rows,cols].
  NxrtDriftStatus (*matmul)(NxrtDriftBuilder *, NxrtDriftValue left, NxrtDriftValue right,
                            NxrtDriftValue *out, NxrtDriftError);
  NxrtDriftStatus (*rms_normalization)(NxrtDriftBuilder *, NxrtDriftValue, float epsilon,
                                       NxrtDriftValue *out, NxrtDriftError);
  // The callback fills dense FP32 OHWI storage during the call and returns zero on success.
  NxrtDriftStatus (*fully_connected)(NxrtDriftBuilder *, NxrtDriftValue,
                                     uint32_t output_channels, void *context,
                                     NxrtDriftFillWeightsV1 fill, NxrtDriftValue *out,
                                     NxrtDriftError);
  NxrtDriftStatus (*value_desc)(NxrtDriftBuilder *, NxrtDriftValue, NxrtDriftTensorDesc *out,
                                NxrtDriftError);
  NxrtDriftStatus (*shader)(NxrtDriftBuilder *, const NxrtDriftShaderV1 *,
                            NxrtDriftValue *out_values, NxrtDriftError);

  // Compilation preserves caller output order and consumes the builder graph.
  // The builder handle still requires release.
  NxrtDriftStatus (*compile)(NxrtDriftBuilder *, const NxrtDriftValue *outputs,
                             size_t output_count, NxrtDriftExecutable **out, NxrtDriftError);
  void (*release_executable)(NxrtDriftExecutable *);
  // Executes the commands in order and waits for their results. Input spans are
  // read-only, and pairs of spans must not overlap if either span is written
  // by the same dispatch. Distinct dispatches may reuse spans in order.
  // A device may submit several commands together when ORDERED_BATCH is set.
  // A failed batch may already have executed some commands.
  NxrtDriftStatus (*execute)(NxrtDriftDevice *, const NxrtDriftDispatch *, size_t count,
                             NxrtDriftError);
  NxrtDriftRunHost run_host;
  NxrtDriftRunHostMapped run_host_mapped;
  NxrtDriftRunHostFilled run_host_filled;
  // The returned owner keeps the aligned host address live until release.
  // Release only after all bindings and synchronous runs finish using it.
  NxrtDriftSharedTensor *
(*allocate_shared_tensor)(size_t bytes, void **data, char *error,
                                  size_t error_size);
  void
(*release_shared_tensor)(NxrtDriftSharedTensor *tensor);
  void
(*shared_tensor_transfers)(const NxrtDriftSharedTensor *tensor,
                                   uint64_t *device_reads,
                                   uint64_t *device_writes);
} NxrtDriftApiV5;

#if defined(_WIN32)
#if defined(NXRT_DRIFT_BUILD_BACKEND)
#define NXRT_DRIFT_FFI_EXPORT __declspec(dllexport)
#else
#define NXRT_DRIFT_FFI_EXPORT
#endif
#else
#define NXRT_DRIFT_FFI_EXPORT __attribute__((visibility("default")))
#endif
NXRT_DRIFT_FFI_EXPORT const NxrtDriftApiV5 *nxrt_drift_api_v5(void);
// Borrow a host range without importing it as a certified immutable mapping.
// writable=0 requires initialized, immutable storage; writable=1 requires
// exclusive output storage. The caller keeps the memory live through release.
NXRT_DRIFT_FFI_EXPORT NxrtDriftStatus nxrt_drift_borrow_host_buffer_v1(
    NxrtDriftDevice *, void *data, size_t bytes, uint32_t writable, NxrtDriftBuffer **out,
    NxrtDriftError);

#undef NXRT_DRIFT_FFI_EXPORT

#ifdef __cplusplus
}
#endif

#endif
